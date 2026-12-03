"""统计每个类别的实例数、目标尺寸与同图共现，用于判断弱类成因。

只需标签与图像尺寸，不需要模型。
"""

import argparse
import random
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=str(ROOT / "Pest24"))
    parser.add_argument("--list", default=str(ROOT / "configs/data/splits/segment_v1/train.txt"))
    parser.add_argument("--data-yaml", default=str(ROOT / "configs/data/splits/segment_v1/data_local.yaml"))
    parser.add_argument("--size-sample", type=int, default=30, help="用多少张图估计尺寸分布")
    parser.add_argument("--focus", nargs="*", default=None, help="只报告这些类别的共现")
    args = parser.parse_args()

    names = yaml.safe_load(open(args.data_yaml))["names"]
    data_root = Path(args.data_root)
    images = [Path(p) for p in open(args.list).read().split() if p.strip()]
    if not images:
        raise SystemExit("空图像列表")

    # 图像尺寸基本一致时用一次采样，否则逐张读取
    sample = random.Random(0).sample(images, min(args.size_sample, len(images)))
    sizes = {Image.open(p).size for p in sample}
    uniform = len(sizes) == 1
    default_wh = next(iter(sizes)) if uniform else None
    print(f"图像 {len(images)} 张，尺寸{'统一 ' + str(default_wh) if uniform else '不统一（逐张读取）'}")

    counts = Counter()
    areas = defaultdict(list)
    image_classes = defaultdict(set)
    per_image = defaultdict(Counter)

    for path in images:
        label = data_root / "labels" / f"{path.stem}.txt"
        if not label.is_file():
            continue
        w, h = default_wh if uniform else Image.open(path).size
        present = set()
        for line in open(label):
            parts = line.split()
            if len(parts) < 5:
                continue
            cls = int(parts[0])
            bw, bh = float(parts[3]) * w, float(parts[4]) * h
            counts[cls] += 1
            areas[cls].append((bw * bh) ** 0.5)
            present.add(cls)
            per_image[cls][path.stem] += 1
        for cls in present:
            image_classes[cls].add(path.stem)

    order = sorted(counts, key=lambda c: counts[c])
    print(f"\n{'class':<26}{'实例':>8}{'图像':>8}{'中位√area':>11}{'<32px%':>8}")
    print("-" * 62)
    for cls in order:
        values = areas[cls]
        small = 100 * sum(1 for v in values if v < 32) / len(values)
        print(
            f"{names.get(cls, cls):<26}{counts[cls]:>8}{len(image_classes[cls]):>8}"
            f"{st.median(values):>11.1f}{small:>8.1f}"
        )

    focus = args.focus or [names[c] for c in order[:4]]
    focus_ids = {c for c in counts if names.get(c) in set(focus)}
    if focus_ids:
        print("\n同图共现（在含该类别的图像中，同时出现另一类别的比例）:")
        for cls in sorted(focus_ids, key=lambda c: counts[c]):
            base = len(image_classes[cls])
            if not base:
                continue
            partners = Counter()
            for other in counts:
                if other == cls:
                    continue
                shared = len(image_classes[cls] & image_classes[other])
                if shared:
                    partners[names.get(other, other)] = 100 * shared / base
            top = ", ".join(f"{k} {v:.0f}%" for k, v in partners.most_common(4))
            print(f"  {names.get(cls, cls):<26} 图像 {base:>5} | {top}")


if __name__ == "__main__":
    main()