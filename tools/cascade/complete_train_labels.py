"""用多个独立模型的共识，补全训练集里被漏标的目标，产出可用于重训的 labels 目录。

动机
----
Pest24 官方标注只覆盖约 78% 的可见实例（见 results/audit/PEST24_AUDIT_REPORT.md）。
这不只污染评测，也污染训练：同一类昆虫在某些图里是正样本、在另一些图里被当作背景压制，
模型因此学到互相矛盾的监督信号（高置信召回上限仅 82.5%）。

做法
----
对训练集每张图，用 N 个独立训练的模型（不同种子）推理：
  1. 只保留 conf >= --conf 的框；
  2. 跨模型按 IoU 贪心聚类，要求至少 --min-support 个模型给出该目标；
  3. 类别取支持模型中的多数票；
  4. 丢弃与现有官方标注 IoU > --iou-dup 的框（已标过）；
  5. 其余框追加到官方 labels 的副本中。
验证/测试集**绝不改动**——评测始终用官方 GT，保证结果可信。

用法
----
python tools/cascade/complete_train_labels.py \
  --weights runs/stage1_4090/stage1_4090_yolo11_s0/weights/best.pt \
            runs/stage1_4090/stage1_4090_yolo11_s1/weights/best.pt \
            runs/stage1_4090/stage1_4090_yolo11_s2/weights/best.pt \
  --data-root "$PWD/Pest24" \
  --train-list configs/data/splits/segment_v1/train.txt \
  --out-labels Pest24/labels_completed \
  --conf 0.25 --min-support 2
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def xywh2xyxy(b):
    x, y, w, h = b
    return np.array([x, y, x + w, y + h], dtype=np.float32)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: (N,4) xyxy, b: (M,4) xyxy -> (N,M) IoU。"""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    iw = np.clip(ix2 - ix1, 0, None)
    ih = np.clip(iy2 - iy1, 0, None)
    inter = iw * ih
    area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0).astype(np.float32)


def read_label(path: Path, width: float, height: float):
    """读 YOLO txt -> (N,4) xyxy 像素 + (N,) int 类别。"""
    if not path.exists():
        return np.zeros((0, 4), np.float32), np.zeros((0,), int)
    boxes, classes = [], []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        c = int(parts[0])
        cx, cy, bw, bh = map(float, parts[1:5])
        boxes.append(
            [
                (cx - bw / 2) * width,
                (cy - bh / 2) * height,
                (cx + bw / 2) * width,
                (cy + bh / 2) * height,
            ]
        )
        classes.append(c)
    return np.array(boxes, np.float32).reshape(-1, 4), np.array(classes, int)


def predict_all(weights, images, imgsz, conf, batch, device):
    """对每张图返回 {stem: [ (xyxy, cls, score), ... ]}，逐模型调用。"""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    names = model.names
    out = defaultdict(list)
    for i in range(0, len(images), batch):
        chunk = [str(p) for p in images[i : i + batch]]
        results = model.predict(
            chunk, imgsz=imgsz, conf=conf, max_det=300, device=device, verbose=False
        )
        for path, r in zip(images[i : i + batch], results):
            b = r.boxes
            if b is None or len(b) == 0:
                continue
            xyxy = b.xyxy.cpu().numpy()
            cf = b.conf.cpu().numpy()
            cl = b.cls.cpu().numpy().astype(int)
            for box, score, c in zip(xyxy, cf, cl):
                out[path.stem].append((box, int(c), float(score)))
    del model
    return out, names


def cluster_consensus(per_model, n_models, iou_thr, min_support):
    """把多模型的框按 IoU 贪心聚类，返回多数票通过的 (xyxy, class)。

    per_model: list[n_models] of list[(xyxy, cls, score)]
    """
    flat = []
    for mi, dets in enumerate(per_model):
        for box, cls, score in dets:
            flat.append((box, cls, score, mi))
    if not flat:
        return []
    boxes = np.stack([f[0] for f in flat])
    order = np.argsort([-f[2] for f in flat])
    used = np.zeros(len(flat), bool)
    clusters = []
    for idx in order:
        if used[idx]:
            continue
        sim = iou_matrix(boxes[idx : idx + 1], boxes)[0]
        members = np.where((sim >= iou_thr) & (~used))[0]
        used[members] = True
        models = {flat[m][3] for m in members}
        if len(models) < min_support:
            continue
        # 每个模型只贡献一票，取该模型里分数最高的成员
        best_per_model = {}
        for m in members:
            _, cls, score, mi = flat[m]
            if mi not in best_per_model or score > best_per_model[mi][1]:
                best_per_model[mi] = (cls, score)
        votes = Counter(v[0] for v in best_per_model.values())
        cls = votes.most_common(1)[0][0]
        # 代表框：取投票给该类的模型里分数最高的那个
        cand = [flat[m][0] for m in members if flat[m][1] == cls]
        rep = np.mean(np.stack(cand), axis=0) if cand else boxes[idx]
        support = len(models)
        conf_mean = float(np.mean([v[1] for v in best_per_model.values()]))
        clusters.append((rep, cls, support, conf_mean))
    return clusters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="+", required=True, help="多个独立模型（不同种子）")
    ap.add_argument("--data-root", default=str(ROOT / "Pest24"))
    ap.add_argument("--train-list", default=str(ROOT / "configs/data/splits/segment_v1/train.txt"))
    ap.add_argument("--label-dir", default=None, help="官方 labels 目录（默认 <data-root>/labels）")
    ap.add_argument("--out-labels", required=True, help="补全后的 labels 输出目录")
    ap.add_argument("--img-dir", default=None)
    ap.add_argument("--num", type=int, default=0, help="只用前 N 张（0=全部）")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--iou-cluster", type=float, default=0.5)
    ap.add_argument("--iou-dup", type=float, default=0.3, help="与官方标注 IoU 超过此值视为已标注")
    ap.add_argument("--min-support", type=int, default=2)
    ap.add_argument("--min-area", type=float, default=0.0, help="最小框面积（像素²），过滤噪声")
    ap.add_argument("--stats-out", default=None)
    args = ap.parse_args()

    from PIL import Image

    d = Path(args.data_root)
    img_dir = Path(args.img_dir or d / "images")
    label_dir = Path(args.label_dir or d / "labels")
    out_dir = Path(args.out_labels)
    out_dir.mkdir(parents=True, exist_ok=True)

    def _resolve(line: str) -> Path:
        """划分文件里可能是绝对路径，也可能只是文件名。"""
        p = Path(line)
        if p.suffix in (".jpg", ".jpeg", ".png"):
            return p if p.is_absolute() else (d / "images" / p.name)
        return img_dir / f"{p.stem}.jpg"

    lines = [ln.strip() for ln in Path(args.train_list).read_text().splitlines() if ln.strip()]
    images = [_resolve(ln) for ln in lines]
    missing = sum(1 for p in images if not p.exists())
    if missing:
        print(f"[warn] {missing} 张图不存在，已跳过")
    images = [p for p in images if p.exists()]
    if args.num:
        images = images[: args.num]
    n_models = len(args.weights)
    print(f"[info] 训练图 {len(images)} 张，模型 {n_models} 个，min_support={args.min_support}")

    per_model_all = []
    class_names = None
    for w in args.weights:
        print(f"[pred] {w}")
        res, class_names = predict_all(w, images, args.imgsz, args.conf, args.batch, args.device)
        per_model_all.append(res)
        print(f"       得到 {sum(len(v) for v in res.values())} 个框")

    added_boxes = 0
    added_images = 0
    support_hist = Counter()
    class_added = Counter()
    per_image_added = {}

    for idx, path in enumerate(images, start=1):
        w_img, h_img = Image.open(path).size
        gt_boxes, gt_classes = read_label(label_dir / f"{path.stem}.txt", w_img, h_img)
        per_model = [m.get(path.stem, []) for m in per_model_all]
        clusters = cluster_consensus(per_model, n_models, args.iou_cluster, args.min_support)

        kept = []
        for box, cls, support, conf_mean in clusters:
            area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
            if area < args.min_area:
                continue
            # 与官方标注重叠则跳过（同一目标）
            if len(gt_boxes):
                ov = iou_matrix(box[None, :], gt_boxes)[0]
                if ov.max() >= args.iou_dup:
                    continue
            # 裁剪到图像内
            x1 = float(np.clip(box[0], 0, w_img - 1))
            y1 = float(np.clip(box[1], 0, h_img - 1))
            x2 = float(np.clip(box[2], 0, w_img))
            y2 = float(np.clip(box[3], 0, h_img))
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            kept.append((x1, y1, x2, y2, cls, support))
            support_hist[support] += 1
            class_added[cls] += 1

        lines = []
        for b, c in zip(gt_boxes, gt_classes):
            cx = (b[0] + b[2]) / 2 / w_img
            cy = (b[1] + b[3]) / 2 / h_img
            bw = (b[2] - b[0]) / w_img
            bh = (b[3] - b[1]) / h_img
            lines.append(f"{c} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        for x1, y1, x2, y2, cls, support in kept:
            cx = (x1 + x2) / 2 / w_img
            cy = (y1 + y2) / 2 / h_img
            bw = (x2 - x1) / w_img
            bh = (y2 - y1) / h_img
            lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        (out_dir / f"{path.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        if kept:
            added_images += 1
            added_boxes += len(kept)
            per_image_added[path.stem] = len(kept)

    total_gt = sum(
        len(read_label(label_dir / f"{p.stem}.txt", *Image.open(p).size)[0]) for p in images
    )
    print()
    print(f"[done] 原标注 {total_gt} 框 -> 补入 {added_boxes} 框 (+{100 * added_boxes / max(1, total_gt):.1f}%)")
    print(f"[done] 涉及图像 {added_images}/{len(images)} 张")
    print("[support] 每框被几个模型支持: " + ", ".join(f"{k}模型={v}" for k, v in sorted(support_hist.items())))
    top = ", ".join(f"{class_names[c]}={n}" for c, n in class_added.most_common(6))
    print(f"[class] 补入最多的类: {top}")
    print(f"[out] {out_dir}")

    stats = {
        "images": len(images),
        "total_gt": int(total_gt),
        "added": int(added_boxes),
        "added_ratio": added_boxes / max(1, total_gt),
        "added_images": added_images,
        "support_hist": dict(support_hist),
        "class_added": {str(k): int(v) for k, v in class_added.items()},
        "config": vars(args),
    }
    if args.stats_out:
        Path(args.stats_out).write_text(json.dumps(stats, indent=2, ensure_ascii=False))
        print(f"[stats] {args.stats_out}")


if __name__ == "__main__":
    main()