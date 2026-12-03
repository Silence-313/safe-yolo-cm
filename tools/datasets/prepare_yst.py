"""把 Yellow Sticky Traps（重标注版）转成 YOLO 检测格式，并按拍摄日期做无泄漏划分。

为什么要按日期划分：该数据集 284 张图跨 40 个拍摄日期、67 个小时，
同一日期/同一小时的多张图基本是同一块黄板的连续观测，随机划分会造成
「同一场景出现在训练与验证两侧」的泄漏，使 AP 虚高。

用法：
    python tools/datasets/prepare_yst.py \
        --src ~/Downloads/pest_alt/yst \
        --out data/yst \
        --val-ratio 0.15 --test-ratio 0.15
"""
import argparse
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ExifTags

# README 中的类别缩写 -> 可读名
CLASS_MAP = {
    "MR": "Macrolophus_pygmaeus",
    "NC": "Nesidiocoris_tenuis",
    "WF": "Trialeurodes_vaporariorum",
}


def exif_datetime(path):
    try:
        ex = Image.open(path).getexif()
    except Exception:
        return None
    for k, v in ex.items():
        if ExifTags.TAGS.get(k, "") in ("DateTimeOriginal", "DateTime"):
            return str(v)[:10]  # 只取日期
    return None


def parse_voc(xml_path):
    """返回 [(cls_name, x1, y1, x2, y2)] 与图像尺寸。"""
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    w = int(size.find("width").text)
    h = int(size.find("height").text)
    boxes = []
    for obj in root.findall("object"):
        name = obj.find("name").text.strip()
        bb = obj.find("bndbox")
        x1 = float(bb.find("xmin").text)
        y1 = float(bb.find("ymin").text)
        x2 = float(bb.find("xmax").text)
        y2 = float(bb.find("ymax").text)
        boxes.append((name, x1, y1, x2, y2))
    return boxes, w, h


def yolo_line(cid, x1, y1, x2, y2, w, h, clip=True):
    if clip:
        x1, x2 = max(0.0, x1), min(float(w), x2)
        y1, y2 = max(0.0, y1), min(float(h), y2)
    bw, bh = x2 - x1, y2 - y1
    if bw <= 0 or bh <= 0:
        return None
    return f"{cid} {((x1 + x2) / 2) / w:.6f} {((y1 + y2) / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="data/yst")
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--test-ratio", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    src = Path(args.src).expanduser()
    img_dir, ann_dir = src / "images", src / "annotations"
    assert img_dir.is_dir() and ann_dir.is_dir(), f"目录结构不符: {src}"

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    (out / "labels").mkdir(parents=True)
    (out / "images").mkdir(parents=True)

    stems = sorted(p.stem for p in img_dir.glob("*.jpg"))
    print(f"[info] 图像 {len(stems)} 张")

    # 1) 解析标签 + 记录日期
    date_of, nbox_of = {}, {}
    for s in stems:
        boxes, w, h = parse_voc(ann_dir / f"{s}.xml")
        lines = []
        for name, x1, y1, x2, y2 in boxes:
            cid = list(CLASS_MAP).index(name)
            ln = yolo_line(cid, x1, y1, x2, y2, w, h)
            if ln:
                lines.append(ln)
        (out / "labels" / f"{s}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        nbox_of[s] = len(lines)
        date_of[s] = exif_datetime(img_dir / f"{s}.jpg")

    missing = [s for s in stems if date_of[s] is None]
    if missing:
        print(f"[warn] {len(missing)} 张无 EXIF 日期，归入单独组")
        for s in missing:
            date_of[s] = "UNKNOWN"

    # 2) 按日期分组，整组进同一个 split（无泄漏的关键）
    groups = defaultdict(list)
    for s in stems:
        groups[date_of[s]].append(s)
    biggest = max(len(v) for v in groups.values())
    print(f"[info] 拍摄日期组 {len(groups)} 个，单组最大 {biggest} 张")

    import random

    # 3) 分层划分：整组进同一个 split（无泄漏），同时让各 split 的类别构成接近全局。
    #    单纯随机分会导致某个 split 完全没有稀有类（实测 test 曾出现 0 个 NC），
    #    因此用随机搜索在「组不可拆」的约束下最小化类别分布散度。
    def composition(members):
        c = [0] * len(CLASS_MAP)
        for s in members:
            for ln in (out / "labels" / f"{s}.txt").read_text().splitlines():
                if ln.strip():
                    c[int(ln.split()[0])] += 1
        return c

    group_comp = {k: composition(v) for k, v in groups.items()}
    global_comp = composition(stems)
    global_tot = sum(global_comp) or 1
    global_prop = [x / global_tot for x in global_comp]

    n_total = len(stems)
    tgt = {"train": 1 - args.val_ratio - args.test_ratio,
           "val": args.val_ratio, "test": args.test_ratio}

    best, best_score = None, None
    keys = sorted(groups)
    for _ in range(4000):
        rng = random.Random(random.randrange(1 << 30))
        order = keys[:]
        rng.shuffle(order)
        assign = {k: None for k in order}
        cnt = {"train": 0, "val": 0, "test": 0}
        for k in order:
            g = len(groups[k])
            # 放进「还差得最多」的 split
            name = max(tgt, key=lambda nm: tgt[nm] * n_total - cnt[nm])
            assign[k] = name
            cnt[name] += g
        # 打分：图片数偏离 + 类别分布散度 + 缺类重罚
        score = sum(abs(cnt[nm] - tgt[nm] * n_total) for nm in cnt) / n_total
        for nm in ("val", "test"):
            mem = [s for k in order if assign[k] == nm for s in groups[k]]
            comp = composition(mem)
            tot = sum(comp) or 1
            score += sum(abs(c / tot - g) for c, g in zip(comp, global_prop)) * 2
            score += 5.0 * sum(1 for c in comp if c == 0)  # 缺类重罚
        if best_score is None or score < best_score:
            best_score, best = score, assign

    splits = {"train": [], "val": [], "test": []}
    for k, nm in best.items():
        splits[nm].extend(groups[k])

    # 3) 复制图像（软链更省空间，但跨机器上传时用复制更稳）
    for s in stems:
        for name, members in splits.items():
            if s in members:
                shutil.copy2(img_dir / f"{s}.jpg", out / "images" / f"{s}.jpg")
                break

    for name, members in splits.items():
        (out / f"{name}.txt").write_text(
            "\n".join(str((out / "images" / f"{s}.jpg").resolve()) for s in sorted(members)) + "\n"
        )

    # 4) data.yaml —— 相对路径写法，便于整体搬迁
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASS_MAP.values()))
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: train.txt\nval: val.txt\ntest: test.txt\nnames:\n{names}\n"
    )

    # 5) 报告
    print()
    print(f"{'split':<6}{'图像':>6}{'框数':>8}{'日期组':>8}")
    for name, members in splits.items():
        nb = sum(nbox_of[s] for s in members)
        nd = len({date_of[s] for s in members})
        print(f"{name:<6}{len(members):>6}{nb:>8}{nd:>8}")
    over = set(splits['train']) & (set(splits['val']) | set(splits['test']))
    print(f"\n泄漏检查: 训练与 val/test 重叠图像 = {len(over)}（必须为 0）")
    print(f"输出目录: {out.resolve()}")


if __name__ == "__main__":
    main()