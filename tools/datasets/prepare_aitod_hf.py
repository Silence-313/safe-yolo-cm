"""AI-TOD（HuggingFace 版 jwwangchn/AI-TOD）转标准 YOLO 格式。

与 `prepare_aitod.py` 的区别：那一版处理官方 COCO JSON，并按"标注 ∩ 实际文件"
取交集（wo_xview 发行版只含部分图像）。HuggingFace 上的官方镜像给的是**完整图像**
且标注已经是逐图 txt，格式为：

    x1 y1 x2 y2 class_name        # 绝对像素坐标，空格分隔

本脚本把它转成 YOLO 的 `<cls_idx> <cx> <cy> <w> <h>`（归一化），并生成 split 清单。

用法：
    python tools/datasets/prepare_aitod_hf.py \
        --src ~/Downloads/aitod_hf \
        --out data/aitod
"""

import argparse
import shutil
from collections import Counter
from pathlib import Path

CLASSES = [
    "airplane", "bridge", "storage-tank", "ship",
    "swimming-pool", "vehicle", "person", "wind-mill",
]
NAME2IDX = {n: i for i, n in enumerate(CLASSES)}
IMG_EXT = {".png", ".jpg", ".jpeg"}


def convert_split(src_root, split, img_out, lbl_out):
    """返回 (保留的图像列表, 统计)"""
    img_dir = src_root / split / "images"
    lbl_dir = src_root / split / "labels"
    if not img_dir.exists():
        print("[跳过] %s: 没有 %s" % (split, img_dir))
        return [], Counter(), Counter()

    from PIL import Image

    kept, per_class = [], Counter()
    n_box, n_bad = 0, 0
    skipped_empty = 0
    for img in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT):
        lf = lbl_dir / (img.stem + ".txt")
        lines = []
        if lf.exists():
            W, H = Image.open(img).size
            for line in open(lf, errors="ignore"):
                parts = line.split()
                if len(parts) < 5:
                    continue
                try:
                    x1, y1, x2, y2 = (float(v) for v in parts[:4])
                except ValueError:
                    continue
                name = parts[4]
                if name not in NAME2IDX:
                    n_bad += 1
                    continue
                # 裁剪到图像范围（源标注存在越界框）
                x1, y1 = max(0.0, x1), max(0.0, y1)
                x2, y2 = min(float(W), x2), min(float(H), y2)
                if x2 - x1 <= 1 or y2 - y1 <= 1:
                    n_bad += 1
                    continue
                lines.append("%d %.6f %.6f %.6f %.6f" % (
                    NAME2IDX[name],
                    (x1 + x2) / 2 / W, (y1 + y2) / 2 / H,
                    (x2 - x1) / W, (y2 - y1) / H,
                ))
                per_class[name] += 1
                n_box += 1
        if not lines:
            skipped_empty += 1
            continue
        dst = img_out / (img.stem + img.suffix)
        if not dst.exists():
            shutil.copy2(img, dst)
        (lbl_out / (img.stem + ".txt")).write_text("\n".join(lines) + "\n")
        kept.append(dst)

    print("[%s] 图像 %d，保留 %d，无框跳过 %d，坏框 %d，框数 %d"
          % (split, len(list(img_dir.glob('*'))), len(kept), skipped_empty, n_bad, n_box))
    print("     类别:", dict(per_class))
    return kept, per_class, Counter()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="解压后的根目录（含 train/ val/）")
    ap.add_argument("--out", default="data/aitod")
    a = ap.parse_args()

    src, out = Path(a.src).expanduser(), Path(a.out)
    img_out, lbl_out = out / "images", out / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    for split in ("train", "val"):
        kept, _, _ = convert_split(src, split, img_out, lbl_out)
        (out / f"{split}.txt").write_text("\n".join(str(p.resolve()) for p in kept) + "\n")
        print("写入 %s.txt  %d 条" % (split, len(kept)))

    y = ["path: %s" % out.resolve(), "train: train.txt", "val: val.txt", "names:"]
    y += ["  %d: %s" % (i, n) for i, n in enumerate(CLASSES)]
    (out / "data_local.yaml").write_text("\n".join(y) + "\n")
    print("写入", out / "data_local.yaml")


if __name__ == "__main__":
    main()
