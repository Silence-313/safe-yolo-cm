"""把高置信背景误报裁成一张拼图，用于人工判断「模型乱出框」还是「标注漏标」。

背景误报（与任何 GT 的 IoU < 0.1）有两种来源，指标层面无法区分：
  1. 模型在无目标区域凭空出框；
  2. 该处确实有虫，但数据集中未标注。
第 2 种情况下，精度被 GT 低估，任何架构改动都不会提升 AP。

    python tools/audit/bg_fp_probe.py \
        --weights runs/stage1_4090/stage1_4090_yolo11_s0/weights/best.pt \
        --data-root "$PWD/Pest24" \
        --val-list configs/data/splits/segment_v1/val.txt --num 3911 \
        --out-crops results/audit/bg_fp_sheet.png --dump 40

跑完把 png 拷回本机查看。
"""

import argparse
import importlib.util
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ultralytics"))

_spec = importlib.util.spec_from_file_location("esap", ROOT / "tools" / "eval_size_ap.py")
_esap = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_esap)

_fspec = importlib.util.spec_from_file_location("fpa", ROOT / "tools" / "audit" / "fp_analysis.py")
_fpa = importlib.util.module_from_spec(_fspec)
_fspec.loader.exec_module(_fpa)


def collect_background(dets, gt, iou_thr=0.5, conf_thr=0.25):
    """返回与任何 GT 的 IoU 都 < 0.1 的高置信框。"""
    gts_by_image = defaultdict(list)
    for ann in gt["annotations"]:
        gts_by_image[ann["image_id"]].append(ann)
    picked = []
    for det in dets:
        if det["score"] < conf_thr:
            continue
        gs = gts_by_image.get(det["image_id"], [])
        if gs:
            dbox = np.array([det["bbox"]], dtype=np.float32)
            gbox = np.array([g["bbox"] for g in gs], dtype=np.float32)
            if _fpa.iou_matrix(dbox, gbox).max() >= 0.1:
                continue
        picked.append(det)
    return picked


def sheet(items, images_by_id, names, out_path, cell=320, cols=5):
    from PIL import Image, ImageDraw

    rows = (len(items) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * cell, rows * cell), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    for index, item in enumerate(items):
        path = images_by_id.get(item["image_id"])
        if path is None:
            continue
        image = Image.open(path).convert("RGB")
        x, y, w, h = item["bbox"]
        pad_x, pad_y = w * 1.2 + 6, h * 1.2 + 6
        box = (int(x - pad_x), int(y - pad_y), int(x + w + pad_x), int(y + h + pad_y))
        crop = image.crop(box).resize((cell, cell), Image.BICUBIC)
        cell_draw = ImageDraw.Draw(crop)
        # 框在裁剪图中的位置（考虑 padding），线宽随尺寸放大，便于判读
        sx = cell / max(1e-6, (box[2] - box[0]))
        sy = cell / max(1e-6, (box[3] - box[1]))
        cell_draw.rectangle(
            [(x - box[0]) * sx, (y - box[1]) * sy, (x + w - box[0]) * sx, (y + h - box[1]) * sy],
            outline=(0, 255, 0),
            width=3,
        )
        canvas.paste(crop, ((index % cols) * cell, (index // cols) * cell))
        label = f"{names.get(item['category_id'], '?')[:14]} {item['score']:.2f}"
        draw.text(((index % cols) * cell + 2, (index // cols) * cell + 2), label, fill=(255, 220, 0))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"[done] {len(items)} 个样例 -> {out_path}")


def size_stats(boxes, label):
    if not boxes:
        print(f"{label}: 无")
        return
    areas = np.array([max(b[2], 1) * max(b[3], 1) for b in boxes])
    roots = np.sqrt(areas)
    print(
        f"{label}: n={len(boxes)} 中位√area={np.median(roots):.1f}px "
        f"<16px={np.mean(roots < 16):.0%} <32px={np.mean(roots < 32):.0%}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--val-list", required=True)
    parser.add_argument("--num", type=int, default=3911)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--conf-thr", type=float, default=0.25, help="只看这个分数以上的背景误报")
    parser.add_argument("--dump", type=int, default=40, help="拼图里放多少个样例")
    parser.add_argument("--out-crops", default="results/audit/bg_fp_sheet.png")
    parser.add_argument("--cell", type=int, default=320, help="每格像素；调大可看清细节")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    data_root = Path(args.data_root)
    names = yaml.safe_load(open(ROOT / "configs/data/splits/segment_v1/data_local.yaml"))["names"]
    images = _esap.build_subset(args.num, args.val_list, str(data_root / "images"))
    gt = _esap.build_gt(images, str(data_root / "labels"), names)

    cache = _esap.cache_path(args.weights, images, args.imgsz, args.conf)
    if not cache.is_file():
        raise SystemExit(f"缺缓存 {cache.name}；先跑一次 eval_size_ap.py")
    dets = json.loads(cache.read_text())

    background = collect_background(dets, gt, conf_thr=args.conf_thr)
    print(f"[cache] {len(dets)} dets；置信度>={args.conf_thr} 的背景误报 {len(background)} 个\n")

    # 尺寸对比：如果背景误报和 GT 的尺寸分布接近，说明是同类目标（多半是漏标）
    size_stats([d["bbox"] for d in background], "背景误报")
    tp_like = [d["bbox"] for d in dets if d["score"] >= args.conf_thr]
    size_stats(tp_like, f"全部>={args.conf_thr} 的框")
    size_stats([a["bbox"] for a in gt["annotations"]], "GT")

    per_class = defaultdict(int)
    for det in background:
        per_class[names[det["category_id"]]] += 1
    top = sorted(per_class.items(), key=lambda kv: -kv[1])[:8]
    print("\n背景误报最多的类别：" + "，".join(f"{k}({v})" for k, v in top))

    # 每图 GT 密度：密集图里更可能是漏标
    gt_per_image = defaultdict(int)
    for ann in gt["annotations"]:
        gt_per_image[ann["image_id"]] += 1
    density = [gt_per_image.get(d["image_id"], 0) for d in background]
    if density:
        print(f"误报所在图的 GT 数：中位 {np.median(density):.0f}（全库中位 "
              f"{np.median(list(gt_per_image.values())):.0f}）")

    random.Random(args.seed).shuffle(background)
    sample = sorted(background, key=lambda d: -d["score"])[: args.dump]
    images_by_id = {img["id"]: str(data_root / "images" / img["file_name"]) for img in gt["images"]}
    sheet(sample, images_by_id, names, args.out_crops, cell=args.cell, cols=5)


if __name__ == "__main__":
    main()