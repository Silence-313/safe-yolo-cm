"""UAVDT 转 YOLO 检测格式。

## 数据组织（官方 MOTD 发行版）

    UAV-benchmark-M/M0101/img000001.jpg ...         # 图像，50 个序列各一目录
    UAV-benchmark-MOTD_v1.0/GT/
        M0101_gt_whole.txt                          # 检测标注（本脚本用这个）
        M0101_gt.txt                                # 跟踪标注（不用）
        M0101_gt_ignore.txt                         # 忽略区域

## 标注格式（README 与实测一致）

`*_gt_whole.txt`，逗号分隔 9 列：

    frame_index, target_id, bbox_left, bbox_top, bbox_width, bbox_height,
    out-of-view, occlusion, object_category

`out-of-view` 取等级 1/2/3（1=完全可见，3=大部分出画），实测只有 1 占多数；转换时保留 1、2，丢弃 3。
类别：1=car, 2=truck, 3=bus。

## 官方划分（来自 toolkit 的 CalculateDetectionPR_overall.m）

50 个序列中 20 个是测试集，其余 30 个为训练集。脚本里直接硬编码这份名单，
避免"自己切分"导致与文献不可比。

    python tools/datasets/prepare_uavdt.py \
        --img-root <...>/UAV-benchmark-M \
        --gt-dir   <...>/UAV-benchmark-MOTD_v1.0/GT \
        --out data/uavdt
"""

import argparse
import shutil
from collections import Counter, defaultdict
from pathlib import Path

# 官方测试序列（20 个），来自 CalculateDetectionPR_overall.m 的 seqDirs
TEST_SEQS = {
    "M0203", "M0205", "M0208", "M0209", "M0403",
    "M0601", "M0602", "M0606", "M0701", "M0801", "M0802",
    "M1001", "M1004", "M1007", "M1009", "M1101",
    "M1301", "M1302", "M1303", "M1401",
}
CATS = {1: 0, 2: 1, 3: 2}  # car, truck, bus
CLASSES = ["car", "truck", "bus"]
IMG_EXT = {".jpg", ".jpeg", ".png"}


def read_gt(path):
    """返回 {frame: [(cls, x, y, w, h), ...]}"""
    out = defaultdict(list)
    for line in open(path, errors="ignore"):
        parts = line.strip().replace(" ", "").split(",")
        if len(parts) < 9:
            continue
        try:
            frame = int(float(parts[0]))
            x, y = float(parts[2]), float(parts[3])
            w, h = float(parts[4]), float(parts[5])
            oov = int(float(parts[6]))
            cat = int(float(parts[8]))
        except ValueError:
            continue
        # out-of-view 不是 0/1 而是等级：1=完全可见(725k)、2=部分(37k)、3=大部分出画(37k)。
        # 保留 1 和 2，丢弃 3（几乎看不见，训练有害）。
        if cat not in CATS or oov >= 3:
            continue
        out[frame].append((CATS[cat], x, y, w, h))
    return out


def read_ignore(path):
    """忽略区域：沿用同类 9 列格式，取 bbox。返回 {frame: [(x,y,w,h)...]}"""
    out = defaultdict(list)
    if not path.exists():
        return out
    for line in open(path, errors="ignore"):
        parts = line.strip().replace(" ", "").split(",")
        if len(parts) < 6:
            continue
        try:
            frame = int(float(parts[0]))
            out[frame].append(tuple(float(v) for v in parts[2:6]))
        except ValueError:
            continue
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-root", required=True, help="UAV-benchmark-M 目录")
    ap.add_argument("--gt-dir", required=True, help="GT 目录")
    ap.add_argument("--out", default="data/uavdt")
    a = ap.parse_args()

    root, gt_dir, out = Path(a.img_root), Path(a.gt_dir), Path(a.out)
    img_out, lbl_out, ign_out = out / "images", out / "labels", out / "ignore"
    for d in (img_out, lbl_out, ign_out):
        d.mkdir(parents=True, exist_ok=True)

    from PIL import Image

    seqs = sorted(p.name for p in root.iterdir() if p.is_dir())
    print("图像序列 %d 个" % len(seqs))
    stats = Counter()
    per_class = Counter()

    for seq in seqs:
        gtf = gt_dir / f"{seq}_gt_whole.txt"
        if not gtf.exists():
            print("  [跳过] 缺标注", seq)
            continue
        gt = read_gt(gtf)
        ign = read_ignore(gt_dir / f"{seq}_gt_ignore.txt")
        split = "val" if seq in TEST_SEQS else "train"
        frames = sorted(p for p in (root / seq).iterdir() if p.suffix.lower() in IMG_EXT)
        for p in frames:
            fidx = int("".join(c for c in p.stem if c.isdigit()) or -1)
            boxes = gt.get(fidx, [])
            if not boxes:
                continue
            W, H = Image.open(p).size
            lines = []
            for cls, x, y, w, h in boxes:
                x1, y1 = max(0.0, x), max(0.0, y)
                x2, y2 = min(float(W), x + w), min(float(H), y + h)
                if x2 - x1 <= 1 or y2 - y1 <= 1:
                    continue
                lines.append("%d %.6f %.6f %.6f %.6f" % (
                    cls, (x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H))
                per_class[CLASSES[cls]] += 1
            if not lines:
                continue
            name = f"{seq}_{p.stem}"
            dst = img_out / (name + p.suffix)
            if not dst.exists():
                shutil.copy2(p, dst)
            (lbl_out / (name + ".txt")).write_text("\n".join(lines) + "\n")
            if fidx in ign:
                ig = []
                for x, y, w, h in ign[fidx]:
                    ig.append("%.6f %.6f %.6f %.6f" % ((x + w / 2) / W, (y + h / 2) / H, w / W, h / H))
                (ign_out / (name + ".txt")).write_text("\n".join(ig) + "\n")
            stats[split] += 1

    for split in ("train", "val"):
        imgs = sorted(img_out.glob(f"*"))
        keep = [p for p in imgs if (p.stem.split("_")[0] in TEST_SEQS) == (split == "val")]
        (out / f"{split}.txt").write_text("\n".join(str(p.resolve()) for p in keep) + "\n")
        print("%s: %d 张" % (split, len(keep)))
    print("类别分布:", dict(per_class))

    y = ["path: %s" % out.resolve(), "train: train.txt", "val: val.txt", "names:"]
    y += ["  %d: %s" % (i, n) for i, n in enumerate(CLASSES)]
    (out / "data_local.yaml").write_text("\n".join(y) + "\n")
    print("写入", out / "data_local.yaml")


if __name__ == "__main__":
    main()
