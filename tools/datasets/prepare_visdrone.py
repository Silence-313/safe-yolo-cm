"""把 VisDrone2019-DET 转成 YOLO 检测格式，按视频序列整组划分，并保留 ignore 区域。

三个关键设计（都是针对 Pest24 那次教训）：

1. **按序列整组划分**。文件名形如 `0000002_00005_d_0000014.jpg`，前缀是视频序列号。
   同一序列的相邻帧高度相似，随机划分会让同一场景同时出现在训练和验证两侧，AP 虚高。
   本工具把整个序列作为一个不可拆分的单元分配。

2. **ignore_regions 单独处理**。VisDrone 里标为 `ignore_regions` 的框表示
   「这块区域有目标但不确定类别/不计入评测」。Pest24 的病根正是没有这种机制：
   没标的昆虫被当成背景，模型检出它们反而被记为假阳性。
   这里把它写成独立的 `ignore` 类别并单独输出清单，评测时用 COCO 的 iscrowd 处理，
   训练时从正样本中排除。

3. **输出绝对路径 txt 列表**，与本仓库既有的 data_local.yaml 约定一致。

用法：
    python tools/datasets/prepare_visdrone.py \
        --src ~/Downloads/pest_alt/visdrone \
        --out data/visdrone \
        --val-ratio 0.15 --test-ratio 0.15
"""
import argparse
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

# VisDrone2019-DET 官方 10 类（'others' 与 ignore 保留）
CLASSES = [
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
]
LABEL_ALIASES = {
    "pedestrian": "pedestrian",
    "pedestrians": "pedestrian",
    "people": "people",
    "bicycle": "bicycle",
    "car": "car",
    "van": "van",
    "truck": "truck",
    "tricycle": "tricycle",
    "awning_tricycle": "awning-tricycle",
    "awning-tricycle": "awning-tricycle",
    "bus": "bus",
    "motor": "motor",
}


def yolo_line(cid, x, y, w, h):
    """输入是归一化 xywh（FiftyOne 约定），输出 YOLO 行。"""
    x, y, w, h = max(0.0, x), max(0.0, y), min(1.0 - x, w), min(1.0 - y, h)
    if w <= 0 or h <= 0:
        return None
    return f"{cid} {x + w / 2:.6f} {y + h / 2:.6f} {w:.6f} {h:.6f}"


def seq_of(path):
    m = re.match(r"data/(\d+)_", path)
    return m.group(1) if m else "NA"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="含 samples.json 与 data/ 的目录")
    ap.add_argument("--out", default="data/visdrone")
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--test-ratio", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    src = Path(args.src).expanduser()
    samples_path = src / "samples.json"
    img_root = src / "full"
    if not images_exist(img_root):
        img_root = src
    assert samples_path.is_file(), f"缺 samples.json: {samples_path}"
    assert (img_root / "data").is_dir(), f"缺图像目录: {img_root / 'data'}"

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    (out / "labels").mkdir(parents=True)
    (out / "images").mkdir(parents=True)
    (out / "ignore").mkdir(parents=True)

    samples = json.load(open(samples_path))["samples"]
    print(f"[info] 图像 {len(samples)} 张")

    seq_of_img, nbox, nignore = {}, {}, {}
    cls_cnt = Counter()
    for s in samples:
        fp = s["filepath"]
        stem = Path(fp).stem
        dets = (s.get("ground_truth") or {}).get("detections") or []
        lines, ign_lines = [], []
        for d in dets:
            lab = d["label"]
            x, y, w, h = d["bounding_box"]
            if lab == "ignore_regions":
                ln = yolo_line(0, x, y, w, h)  # 类别占位，评测时只当 iscrowd 区域
                if ln:
                    ign_lines.append(ln)
                continue
            name = LABEL_ALIASES.get(lab)
            if name is None:
                continue  # 'others' 等未在 10 类内的忽略
            ln = yolo_line(CLASSES.index(name), x, y, w, h)
            if ln:
                lines.append(ln)
                cls_cnt[name] += 1
        (out / "labels" / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        (out / "ignore" / f"{stem}.txt").write_text("\n".join(ign_lines) + ("\n" if ign_lines else ""))
        nbox[stem] = len(lines)
        nignore[stem] = len(ign_lines)
        seq_of_img[stem] = seq_of(fp)

    # 按序列整组划分
    groups = defaultdict(list)
    for stem, sq in seq_of_img.items():
        groups[sq].append(stem)
    print(f"[info] 序列 {len(groups)} 个，最大序列 {max(len(v) for v in groups.values())} 张")

    rng = random.Random(args.seed)
    keys = sorted(groups)
    rng.shuffle(keys)
    n_total = len(samples)
    tgt = {"train": 1 - args.val_ratio - args.test_ratio,
           "val": args.val_ratio, "test": args.test_ratio}
    splits = {"train": [], "val": [], "test": []}
    cnt = {"train": 0, "val": 0, "test": 0}
    for k in keys:
        g = groups[k]
        name = max(tgt, key=lambda nm: tgt[nm] * n_total - cnt[nm])
        splits[name].extend(g)
        cnt[name] += len(g)

    for sp in splits:
        for stem in splits[sp]:
            shutil.copy2(img_root / "data" / f"{stem}.jpg", out / "images" / f"{stem}.jpg")
        (out / f"{sp}.txt").write_text(
            "\n".join(str((out / "images" / f"{s}.jpg").resolve()) for s in sorted(splits[sp])) + "\n"
        )

    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASSES))
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: train.txt\nval: val.txt\ntest: test.txt\nnames:\n{names}\n"
    )

    print()
    print(f"{'split':<6}{'图像':>7}{'框数':>9}{'ignore':>8}{'序列':>6}")
    for sp, mem in splits.items():
        nb = sum(nbox[s] for s in mem)
        ni = sum(nignore[s] for s in mem)
        ns = len({seq_of_img[s] for s in mem})
        print(f"{sp:<6}{len(mem):>7}{nb:>9}{ni:>8}{ns:>6}")
    over = set(splits["train"]) & (set(splits["val"]) | set(splits["test"]))
    print(f"\n泄漏检查: 训练与 val/test 重叠图像 = {len(over)}（必须为 0）")
    seq_over = ({seq_of_img[s] for s in splits["train"]}
                & ({seq_of_img[s] for s in splits["val"]} | {seq_of_img[s] for s in splits["test"]}))
    print(f"序列泄漏检查: 跨 split 的序列 = {len(seq_over)}（必须为 0）")
    print(f"输出: {out.resolve()}")


def images_exist(root):
    return (Path(root) / "data").is_dir()


if __name__ == "__main__":
    main()