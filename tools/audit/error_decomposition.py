"""把每类误差拆成「漏检 / 定位到但分错类」，用于决定该改分辨率还是改分类。

输入是 eval_size_ap.py 写下的 dets 缓存（size_ap_cache/*.json），不重新推理。

用法：
    python tools/audit/error_decomposition.py \
        --dets size_ap_cache/stage1_4090_yolo11_s0_weights_549c241cdfdf.json \
        --data-root "$PWD/Pest24" \
        --val-list configs/data/splits/segment_v1/val.txt \
        --num 3911
"""

import argparse
import importlib.util
import json
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ultralytics"))

_spec = importlib.util.spec_from_file_location("esap", ROOT / "tools" / "eval_size_ap.py")
_esap = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_esap)


def xywh_to_xyxy(boxes):
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    out = np.empty_like(boxes)
    out[:, 0] = boxes[:, 0]
    out[:, 1] = boxes[:, 1]
    out[:, 2] = boxes[:, 0] + boxes[:, 2]
    out[:, 3] = boxes[:, 1] + boxes[:, 3]
    return out


def iou_matrix(dets, gts):
    if len(dets) == 0 or len(gts) == 0:
        return np.zeros((len(dets), len(gts)))
    d, g = xywh_to_xyxy(dets), xywh_to_xyxy(gts)
    lt = np.maximum(d[:, None, :2], g[None, :, :2])
    rb = np.minimum(d[:, None, 2:], g[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_d = (d[:, 2] - d[:, 0]) * (d[:, 3] - d[:, 1])
    area_g = (g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1])
    union = area_d[:, None] + area_g[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=None, help="权重路径；脚本自行定位 dets 缓存（推荐）")
    parser.add_argument("--dets", default=None, help="也可以直接给缓存 JSON")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--val-list", required=True)
    parser.add_argument("--num", type=int, default=3911)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--top-confusions", type=int, default=2)
    args = parser.parse_args()
    if not args.weights and not args.dets:
        parser.error("需要 --weights 或 --dets 之一")

    data_root = Path(args.data_root)
    data = yaml.safe_load(open(data_root / "data.yaml")) if (data_root / "data.yaml").is_file() else None
    if data is None:
        names = yaml.safe_load(open(ROOT / "configs/data/splits/segment_v1/data_local.yaml"))["names"]
    else:
        names = data["names"]

    images = _esap.build_subset(args.num, args.val_list, str(data_root / "images"))
    gt = _esap.build_gt(images, str(data_root / "labels"), names)

    if args.weights:
        dets_file = _esap.cache_path(args.weights, images, args.imgsz, args.conf)
        if not dets_file.is_file():
            raise SystemExit(
                f"找不到缓存 {dets_file.name}；请先用相同 --num/--imgsz/--conf 跑一次 eval_size_ap.py"
            )
        print(f"[cache] {dets_file.name}")
    else:
        dets_file = Path(args.dets)

    raw = json.loads(dets_file.read_text())
    if isinstance(raw, dict) or (raw and "AP" in raw[0]):
        candidates = [item for item in raw if item.get("detections")]
        if not candidates:
            raise SystemExit("该 JSON 不含 detections，请传 size_ap_cache/*.json 缓存文件")
        dets = candidates[0]["detections"]
    else:
        dets = raw

    by_image_gt, by_image_det = defaultdict(list), defaultdict(list)
    for ann in gt["annotations"]:
        by_image_gt[ann["image_id"]].append(ann)
    for det in dets:
        by_image_det[det["image_id"]].append(det)

    stats = defaultdict(lambda: {"gt": 0, "correct": 0, "wrong": 0, "miss": 0, "confusion": Counter()})
    missed_sizes, correct_sizes = defaultdict(list), defaultdict(list)

    for image_id, anns in by_image_gt.items():
        image_dets = sorted(by_image_det.get(image_id, []), key=lambda d: -d["score"])
        gts = [a["bbox"] for a in anns]
        dts = [d["bbox"] for d in image_dets]
        ious = iou_matrix(dts, gts)
        taken = set()
        for row, det in enumerate(image_dets):
            if not len(gts):
                break
            order = np.argsort(-ious[row])
            for col in order:
                if ious[row, col] < args.iou:
                    break
                if col in taken:
                    continue
                taken.add(col)
                gt_cls = anns[col]["category_id"]
                det_cls = det["category_id"]
                entry = stats[gt_cls]
                entry["gt"] += 1
                size = float(np.sqrt(max(anns[col]["area"], 0.0)))
                if gt_cls == det_cls:
                    entry["correct"] += 1
                    correct_sizes[gt_cls].append(size)
                else:
                    entry["wrong"] += 1
                    entry["confusion"][det_cls] += 1
                    missed_sizes[gt_cls].append(size)
                break

    for image_id, anns in by_image_gt.items():
        image_dets = by_image_det.get(image_id, [])
        gts = [a["bbox"] for a in anns]
        ious = iou_matrix([d["bbox"] for d in image_dets], gts)
        matched = set()
        for row in range(len(image_dets)):
            if not len(gts):
                break
            order = np.argsort(-ious[row])
            for col in order:
                if ious[row, col] < args.iou:
                    break
                if col in matched:
                    continue
                matched.add(col)
                break
        for col, ann in enumerate(anns):
            if col in matched:
                continue
            cls = ann["category_id"]
            stats[cls]["gt"] += 1
            stats[cls]["miss"] += 1
            missed_sizes[cls].append(float(np.sqrt(max(ann["area"], 0.0))))

    rows = []
    for cls, entry in stats.items():
        total = entry["gt"]
        if not total:
            continue
        top = ", ".join(
            f"{names.get(k, k)}({v})" for k, v in entry["confusion"].most_common(args.top_confusions)
        )
        rows.append(
            {
                "class": names.get(cls, str(cls)),
                "gt": total,
                "correct": entry["correct"],
                "wrong": entry["wrong"],
                "miss": entry["miss"],
                "correct_pct": 100 * entry["correct"] / total,
                "wrong_pct": 100 * entry["wrong"] / total,
                "miss_pct": 100 * entry["miss"] / total,
                "confusions": top or "-",
                "median_size": st.median(correct_sizes[cls]) if correct_sizes[cls] else float("nan"),
                "median_missed_size": st.median(missed_sizes[cls]) if missed_sizes[cls] else float("nan"),
            }
        )

    rows.sort(key=lambda r: r["correct_pct"])
    header = (
        f"{'class':<26}{'GT':>7}{'正确%':>8}{'分错%':>8}{'漏检%':>8}"
        f"{'正确框√area':>12}{'未命中√area':>13}  主要混淆"
    )
    print(header)
    print("-" * (len(header) + 10))
    for r in rows:
        print(
            f"{r['class']:<26}{r['gt']:>7}{r['correct_pct']:>8.1f}{r['wrong_pct']:>8.1f}{r['miss_pct']:>8.1f}"
            f"{r['median_size']:>12.1f}{r['median_missed_size']:>13.1f}  {r['confusions']}"
        )

    tot = sum(r["gt"] for r in rows)
    print()
    print(
        f"总计 {tot} 个 GT：正确 {sum(r['correct'] for r in rows)}，"
        f"定位到但分错 {sum(r['wrong'] for r in rows)}，"
        f"完全漏检 {sum(r['miss'] for r in rows)}"
    )


if __name__ == "__main__":
    main()