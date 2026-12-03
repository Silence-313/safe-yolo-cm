"""把 AI-TOD (wo_xview 版) 转成 YOLO 检测格式。

AI-TOD 的标注是 COCO 格式（8 类、bbox 为绝对像素 xywh、图像 800x800）。
wo_xview 发行版只包含部分图像：标注 JSON 里的条目数明显多于图像文件数
（test: 14018 条标注 vs 9352 个文件），因为其余图像由 xView 训练集合成，
不在这个包里。因此本脚本按**标注 ∩ 实际存在的图像**取交集，并打印丢弃统计。

用法：
    python tools/datasets/prepare_aitod.py \
        --ann-dir ~/Downloads/aitod/AI-TOD_wo_xview/complete_annotations \
        --img-dir ~/Downloads/aitod/AI-TOD_wo_xview/images_wo_xview/images \
        --out data/aitod
"""

import argparse
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path

CLASSES = [
    "airplane", "bridge", "storage-tank", "ship",
    "swimming-pool", "vehicle", "person", "wind-mill",
]


def convert_split(ann_path, img_dir, out_img_dir, out_lbl_dir, split_name):
    d = json.load(open(ann_path))
    cats = {c["id"]: c["name"] for c in d["categories"]}
    name2idx = {n: i for i, n in enumerate(CLASSES)}

    by_img = defaultdict(list)
    for a in d["annotations"]:
        w, h = a["bbox"][2], a["bbox"][3]
        if w <= 0 or h <= 0:
            continue
        by_img[a["image_id"]].append((cats[a["category_id"]], a["bbox"]))

    kept, dropped = [], 0
    box_count = 0
    per_class = Counter()
    for im in d["images"]:
        src = Path(img_dir) / im["file_name"]
        if not src.exists():
            dropped += 1
            continue
        W, H = im["width"], im["height"]
        lines = []
        for cname, (x, y, w, h) in by_img.get(im["id"], []):
            # 源标注存在越界框（如 x=-7），先裁剪到图像内再归一化
            x1, y1 = max(0.0, x), max(0.0, y)
            x2, y2 = min(float(W), x + w), min(float(H), y + h)
            if x2 - x1 <= 0 or y2 - y1 <= 0:
                continue
            cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
            bw, bh = (x2 - x1) / W, (y2 - y1) / H
            lines.append("%d %.6f %.6f %.6f %.6f" % (name2idx[cname], cx, cy, bw, bh))
            per_class[cname] += 1
        if not lines:
            continue
        dst_img = Path(out_img_dir) / im["file_name"]
        if not dst_img.exists():
            shutil.copy2(src, dst_img)
        (Path(out_lbl_dir) / (Path(im["file_name"]).stem + ".txt")).write_text("\n".join(lines) + "\n")
        kept.append(dst_img)
        box_count += len(lines)

    print("[%s] 标注条目 %d，实际图像 %d，保留 %d，丢弃(无图) %d，框 %d"
          % (split_name, len(d["images"]), len(d["images"]) - dropped, len(kept), dropped, box_count))
    print("     类别分布:", dict(per_class))
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann-dir", required=True)
    ap.add_argument("--img-dir", required=True, help="解压后的 images 目录")
    ap.add_argument("--out", default="data/aitod")
    a = ap.parse_args()

    out = Path(a.out)
    img_out = out / "images"
    lbl_out = out / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    splits = {}
    for split, fn in (("train", "aitod_train.json"), ("val", "aitod_val.json")):
        p = Path(a.ann_dir) / fn
        if not p.exists():
            print("缺少", p)
            continue
        imgs = convert_split(p, a.img_dir, img_out, lbl_out, split)
        splits[split] = imgs

    for split, imgs in splits.items():
        txt = out / f"{split}.txt"
        txt.write_text("\n".join(str(p.resolve()) for p in imgs) + "\n")
        print("写入", txt, len(imgs), "条")

    yaml = out / "data_local.yaml"
    lines = ["path: %s" % out.resolve(), "train: train.txt", "val: val.txt", "names:"]
    lines += ["  %d: %s" % (i, n) for i, n in enumerate(CLASSES)]
    yaml.write_text("\n".join(lines) + "\n")
    print("写入", yaml)


if __name__ == "__main__":
    main()
