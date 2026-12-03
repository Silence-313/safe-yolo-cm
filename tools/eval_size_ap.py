"""按 COCO 面积区间 (small/medium/large) 评估已有权重，回答"模块是否真的帮到小目标"。

Ultralytics 的 DetMetrics 只输出 P/R/mAP50/mAP50-95，不含 size bucket，
因此此前 `metrics/mAP50-95(B)_small` 恒为 0，从未被真正测量过。

本脚本：
  1) 从 val.txt 抽样 N 张图；
  2) 自建 COCO 格式 GT；
  3) 逐图 predict 得到检测框；
  4) 用 pycocotools COCOeval 在 all / small / medium / large 四个面积区间上评估。

用法:
  python eval_size_ap.py --weights a.pt b.pt --num 800 --imgsz 640 --device mps
"""

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent      # 仓库根
sys.path.insert(0, str(ROOT / "ultralytics"))
sys.path.insert(0, str(ROOT))

import ultralytics.nn.tasks as _tasks  # noqa: E402

# 把自定义模块注册进 parse_model 的 globals()，否则加载 .pt 后重建会 KeyError
from ultralytics.nn.modules.acsf import ACSF, ACSF3  # noqa: E402
from ultralytics.nn.modules.detect_p2p5 import DetectP2P5  # noqa: E402

_tasks.ACSF, _tasks.ACSF3, _tasks.DetectP2P5 = ACSF, ACSF3, DetectP2P5

from ultralytics import YOLO  # noqa: E402

AREA_RNG = {
    "all": [0**2, 1e5**2],
    "small": [0**2, 32**2],
    "medium": [32**2, 96**2],
    "large": [96**2, 1e5**2],
}


def build_subset(num, val_list, img_dir):
    lines = [ln.strip() for ln in open(val_list) if ln.strip()]
    step = max(1, len(lines) // num)
    picked = lines[::step][:num]
    out = []
    for rel in picked:
        p = Path(img_dir) / Path(rel).name
        if p.exists():
            out.append(p)
    return out


def build_gt(images, label_dir, class_names, ignore_dir=None):
    """构建 COCO GT。

    ignore_dir：若给定，其中的框作为 iscrowd=1 的「忽略区域」加入。
    VisDrone 的 ignore_regions 就是这种语义：落在区域内的检测既不算 TP 也不算 FP。
    由于忽略区域是与类别无关的，这里对每个类别各复制一份（COCOeval 按类别匹配）。
    """
    coco = {
        "images": [],
        "annotations": [],
        "categories": [{"id": i, "name": n} for i, n in class_names.items()],
    }
    ann_id = 1
    for img_id, p in enumerate(images, start=1):
        w, h = Image.open(p).size
        coco["images"].append({"id": img_id, "file_name": p.name, "width": w, "height": h})
        lab = Path(label_dir) / f"{p.stem}.txt"
        if not lab.exists():
            continue
        for line in open(lab):
            parts = line.split()
            if len(parts) < 5:
                continue
            c, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:5])
            x, y = (cx - bw / 2) * w, (cy - bh / 2) * h
            bw_px, bh_px = bw * w, bh * h
            coco["annotations"].append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": c,
                    "bbox": [x, y, bw_px, bh_px],
                    "area": bw_px * bh_px,
                    "iscrowd": 0,
                }
            )
            ann_id += 1

        if ignore_dir is not None:
            ign = Path(ignore_dir) / f"{p.stem}.txt"
            if ign.exists():
                for line in ign.read_text().splitlines():
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    _, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:5])
                    x, y = (cx - bw / 2) * w, (cy - bh / 2) * h
                    bw_px, bh_px = bw * w, bh * h
                    for c in class_names:  # 与类别无关，逐类复制
                        coco["annotations"].append(
                            {
                                "id": ann_id,
                                "image_id": img_id,
                                "category_id": c,
                                "bbox": [x, y, bw_px, bh_px],
                                "area": bw_px * bh_px,
                                "iscrowd": 1,
                            }
                        )
                        ann_id += 1
    return coco


def tile_spans(size, n, overlap):
    """把一条边切成 n 段，段间保留 overlap 比例的重叠。"""
    if n <= 1:
        return [(0, size)]
    length = min(size, int(round(size / n * (1 + overlap))))
    step = (size - length) / (n - 1)
    return [(int(round(i * step)), int(round(i * step)) + length) for i in range(n)]


def merge_dets(boxes, scores, classes, iou=0.55, max_det=300):
    """按类别做 NMS 后合并切片结果。"""
    import torch
    from torchvision.ops import batched_nms

    if not boxes:
        return [], [], []
    b = torch.tensor(boxes, dtype=torch.float32)
    s = torch.tensor(scores, dtype=torch.float32)
    c = torch.tensor(classes, dtype=torch.int64)
    keep = batched_nms(b, s, c, iou)[:max_det]
    return b[keep].tolist(), s[keep].tolist(), c[keep].tolist()


def predict_to_coco(model, images, imgsz, conf, batch, device, tile=1, overlap=0.2):
    if tile > 1:
        return _predict_tiled(model, images, imgsz, conf, batch, device, tile, overlap)

    dets = []
    for i in range(0, len(images), batch):
        chunk = [str(p) for p in images[i : i + batch]]
        results = model.predict(chunk, imgsz=imgsz, conf=conf, max_det=300, device=device, verbose=False)
        for j, r in enumerate(results):
            img_id = i + j + 1
            b = r.boxes
            if b is None or len(b) == 0:
                continue
            xyxy = b.xyxy.cpu().numpy()
            confs = b.conf.cpu().numpy()
            clss = b.cls.cpu().numpy().astype(int)
            for (x1, y1, x2, y2), cf, cl in zip(xyxy, confs, clss):
                dets.append(
                    {
                        "image_id": img_id,
                        "category_id": int(cl),
                        "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                        "score": float(cf),
                    }
                )
    return dets


def _predict_tiled(model, images, imgsz, conf, batch, device, tile, overlap):
    """把每张图切成 tile x tile 块分别推理，再映射回原图坐标做 NMS。

    原图 800x600、目标中位 10px 时，全图缩放到 640 会让目标小于一个 P3 格；
    切片相当于在局部保持原始像素密度，是纯推理侧、无需重训的分辨率补偿。
    """
    from PIL import Image

    dets = []
    for img_id, path in enumerate(images, start=1):
        image = Image.open(path).convert("RGB")
        width, height = image.size
        crops, origins = [], []
        for y0, y1 in tile_spans(height, tile, overlap):
            for x0, x1 in tile_spans(width, tile, overlap):
                crops.append(image.crop((x0, y0, x1, y1)))
                origins.append((x0, y0))
        boxes, scores, classes = [], [], []
        for start in range(0, len(crops), batch):
            chunk = crops[start : start + batch]
            results = model.predict(chunk, imgsz=imgsz, conf=conf, max_det=300, device=device, verbose=False)
            for offset, result in zip(origins[start : start + batch], results):
                b = result.boxes
                if b is None or len(b) == 0:
                    continue
                ox, oy = offset
                for (x1, y1, x2, y2), cf, cl in zip(
                    b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)
                ):
                    boxes.append([float(x1) + ox, float(y1) + oy, float(x2) + ox, float(y2) + oy])
                    scores.append(float(cf))
                    classes.append(int(cl))
        boxes, scores, classes = merge_dets(boxes, scores, classes)
        for (x1, y1, x2, y2), cf, cl in zip(boxes, scores, classes):
            dets.append(
                {
                    "image_id": img_id,
                    "category_id": int(cl),
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": cf,
                }
            )
    return dets


def coco_eval(gt, dets):
    """旧版汇总：只返回 area 分档 AP（maxDets=100）。"""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    coco_gt = COCO()
    coco_gt.dataset = gt
    coco_gt.createIndex()
    if not dets:
        return dict.fromkeys(["all", "small", "medium", "large"], 0.0)

    coco_dt = coco_gt.loadRes(dets)
    E = COCOeval(coco_gt, coco_dt, iouType="bbox")
    E.evaluate()
    E.accumulate()
    E.summarize()
    s = E.stats
    return {"all": float(s[0]), "small": float(s[3]),
            "medium": float(s[4]), "large": float(s[5])}


def coco_eval_full(gt, dets, class_names, max_dets=100):
    """返回 (AP 汇总, 每类 AP)。

    max_dets 默认 100（COCO 标准）。VisDrone 平均 53 目标/图、单图最多 902，
    用 100 会截断召回，应调成 500。

    汇总直接从 E.eval 计算，不使用 E.summarize()：pycocotools 的 summarize 按
    maxDets==100 查找索引，改成 500 后会找不到而返回 -1。
    """
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    coco_gt = COCO()
    coco_gt.dataset = gt
    coco_gt.createIndex()

    if not dets:
        empty = {str(name): float("nan") for name in class_names.values()}
        return dict.fromkeys(["all", "AP50", "small", "medium", "large"], 0.0), empty

    coco_dt = coco_gt.loadRes(dets)
    E = COCOeval(coco_gt, coco_dt, iouType="bbox")
    if max_dets != 100:
        E.params.maxDets = [1, 10, max_dets]
    E.evaluate()
    E.accumulate()

    prec = E.eval["precision"]  # [T, R, K, A, M]，无效项为 -1
    mind = E.params.maxDets.index(max_dets)
    area_idx = {"all": 0, "small": 1, "medium": 2, "large": 3}

    def _mean(t_idx, a_idx):
        block = prec[:, :, :, a_idx, mind] if t_idx is None else prec[t_idx, :, :, a_idx, mind]
        values = block[block >= 0]
        return float(values.mean()) if values.size else 0.0

    ap = {
        "all": _mean(None, area_idx["all"]),
        "AP50": _mean(0, area_idx["all"]),
        "small": _mean(None, area_idx["small"]),
        "medium": _mean(None, area_idx["medium"]),
        "large": _mean(None, area_idx["large"]),
    }

    per_class, per_class_50 = {}, {}
    for index, name in class_names.items():
        if index >= prec.shape[2]:
            continue
        values = prec[:, :, index, 0, mind]
        values = values[values >= 0]
        per_class[str(name)] = float(values.mean()) if values.size else float("nan")
        at50 = prec[0, :, index, 0, mind]
        at50 = at50[at50 >= 0]
        per_class_50[str(name)] = float(at50.mean()) if at50.size else float("nan")
    return ap, {"AP": per_class, "AP50": per_class_50}


def cache_path(weights, images, imgsz, conf, tile=1, overlap=0.2):
    """dets 缓存路径：由权重文件（含 size/mtime）、图像子集与评测参数共同决定。"""
    resolved = Path(weights).expanduser().resolve()
    tag = re.sub(r"[^A-Za-z0-9_.+-]+", "_", "_".join(resolved.parts[-3:-1])) or resolved.stem
    signature = {
        "weights": str(resolved),
        "weight_size": resolved.stat().st_size,
        "weight_mtime_ns": resolved.stat().st_mtime_ns,
        "images": [p.name for p in images],
        "imgsz": imgsz,
        "conf": conf,
        "tile": tile,
        "tile_overlap": overlap,
    }
    digest = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:12]
    return ROOT / "size_ap_cache" / f"{tag}_{digest}.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", action="store_true", help="额外输出每类 AP（复用 dets 缓存）")
    ap.add_argument("--tile", type=int, default=1, help="切片推理：每边切几块（1=整图）")
    ap.add_argument("--tile-overlap", type=float, default=0.2, help="相邻切片的重叠比例")
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--data-root", default=str(ROOT / "Pest24"), help="Pest24 数据集根目录")
    ap.add_argument("--val-list", default=None)
    ap.add_argument("--img-dir", default=None)
    ap.add_argument("--label-dir", default=None)
    ap.add_argument("--ignore-dir", default=None,
                    help="忽略区域目录（每图一个 txt，YOLO 归一化 xywh）；按 iscrowd=1 注入 GT")
    ap.add_argument("--num", type=int, default=800)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--max-dets", type=int, default=100, help="COCO maxDets；VisDrone 建议 500")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--names-yaml", default=str(ROOT / "configs" / "data" / "Pest24.yaml"),
                    help="提供 names 的数据配置；换成 VisDrone 时指向它的 data_local.yaml")
    ap.add_argument("--out", default=str(ROOT / "size_ap_results.json"))
    args = ap.parse_args()
    d = Path(args.data_root)
    args.val_list = args.val_list or str(d / "val.txt")
    args.img_dir = args.img_dir or str(d / "images")
    args.label_dir = args.label_dir or str(d / "labels")

    import yaml

    data = yaml.safe_load(open(args.names_yaml))
    class_names = data["names"]
    print(f"[info] 类别数 {len(class_names)}（来自 {args.names_yaml}）")

    images = build_subset(args.num, args.val_list, args.img_dir)
    print(f"[info] 使用 {len(images)} 张验证图")
    gt = build_gt(images, args.label_dir, class_names, ignore_dir=args.ignore_dir)
    areas = np.array([a["area"] for a in gt["annotations"]])
    for k, rng in AREA_RNG.items():
        n = int(((areas >= rng[0]) & (areas < rng[1])).sum())
        print(f"[info] GT {k:7s}: {n:6d} boxes ({100 * n / len(areas):.1f}%)")

    results = []
    for w in args.weights:
        print(f"\n[eval] {w}")
        resolved = Path(w).expanduser().resolve()
        cache = cache_path(resolved, images, args.imgsz, args.conf, args.tile, args.tile_overlap)
        cache.parent.mkdir(exist_ok=True)
        model = YOLO(str(resolved))
        if cache.exists():
            dets = json.load(open(cache))
            print(f"  [cache] {len(dets)} dets <- {cache.name}")
        else:
            dets = predict_to_coco(
                model, images, args.imgsz, args.conf, args.batch, args.device,
                tile=args.tile, overlap=args.tile_overlap,
            )
            json.dump(dets, open(cache, "w"))
        # 始终走 coco_eval_full：它支持 maxDets 且有 AP50；
        # 旧的 coco_eval 硬编码 maxDets=100 且不含 AP50，之前默认走它导致参数被静默忽略。
        ap, per_class = coco_eval_full(gt, dets, class_names, max_dets=args.max_dets)
        if not args.per_class:
            per_class = {}
        n_par = sum(p.numel() for p in model.model.parameters())
        results.append(
            {
                "weights": str(resolved),
                "params_M": n_par / 1e6,
                "imgsz": args.imgsz,
                "tile": args.tile,
                "device": args.device,
                "num": len(images),
                "AP": ap,
                **(
                    {"AP_per_class": per_class.get("AP"), "AP50_per_class": per_class.get("AP50")}
                    if args.per_class
                    else {}
                ),
            }
        )
        print(
            f"  AP(all)={ap['all']:.4f}  AP_S={ap['small']:.4f}  "
            f"AP_M={ap['medium']:.4f}  AP_L={ap['large']:.4f}  params={n_par / 1e6:.2f}M"
        )

    output = Path(args.out).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(output, "w"), indent=2)
    print(f"\n[done] saved -> {output}")


if __name__ == "__main__":
    main()