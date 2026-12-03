"""数据泄漏核查：文件名交集 / 字节级重复 / 视频近邻帧。

用法（仓库根目录）：
    python tools/audit/leak_check.py --data-root /path/to/Pest24
    python tools/audit/leak_check.py --data-root /path/to/Pest24 --write-clean

``--write-clean`` 是旧的逐帧剔除方案，仅用于量化代价；正式实验应使用按视频段
整体划分的 split，避免删掉大部分训练集。
"""

import argparse
import bisect
import collections
import hashlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ("train", "val", "test")


def img_id(path: str) -> int:
    return int(Path(path).stem)


def resolve_image(data_root: Path, entry: str) -> Path:
    """兼容绝对路径、Pest24/images/...、images/... 和纯文件名。"""
    p = Path(entry).expanduser()
    candidates = [p] if p.is_absolute() else [data_root / p, data_root.parent / p, data_root / "images" / p.name]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Cannot resolve image entry {entry!r}; tried: {candidates}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT / "Pest24")
    parser.add_argument("--write-clean", action="store_true", help="额外生成逐帧剔除后的 train_clean.txt")
    args = parser.parse_args()
    data_root = args.data_root.expanduser().resolve()

    splits = {
        split: [line.strip() for line in (data_root / f"{split}.txt").read_text().splitlines() if line.strip()]
        for split in SPLITS
    }
    for split in SPLITS:
        print(f"{split:5s}: {len(splits[split]):5d} 张  ({len(set(splits[split]))} unique)")

    names = {split: {Path(path).name for path in splits[split]} for split in SPLITS}
    print("\n[1] 文件名交集")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        print(f"  {a} ∩ {b} = {len(names[a] & names[b])}")

    print("\n[2] 字节级重复（md5）")
    paths = {entry: resolve_image(data_root, entry) for split in SPLITS for entry in splits[split]}
    md5 = {entry: hashlib.md5(path.read_bytes()).hexdigest() for entry, path in paths.items()}
    reverse = collections.defaultdict(list)
    for entry, digest in md5.items():
        reverse[digest].append(entry)
    groups = {digest: entries for digest, entries in reverse.items() if len(entries) > 1}
    split_of = {entry: split for split in SPLITS for entry in splits[split]}
    cross = [entries for entries in groups.values() if len({split_of[entry] for entry in entries}) > 1]
    print(f"  文件 {len(md5)}，唯一内容 {len(reverse)}，重复组 {len(groups)}（跨 split {len(cross)} 组）")
    train_hashes = {md5[entry] for entry in splits["train"]}
    for split in ("val", "test"):
        count = sum(md5[entry] in train_hashes for entry in splits[split])
        print(f"  {split} 中与 train 字节完全相同的图片: {count}/{len(splits[split])} = {100 * count / len(splits[split]):.2f}%")

    print("\n[3] 视频近邻帧（以连续帧号作为同场景代理）")
    train_ids = sorted(img_id(entry) for entry in splits["train"])
    val_ids = np.array([img_id(entry) for entry in splits["val"]])

    def nearest(frame_id: int) -> int:
        index = bisect.bisect_left(train_ids, frame_id)
        candidates = [train_ids[j] for j in (index - 1, index) if 0 <= j < len(train_ids)]
        return min(candidates, key=lambda value: abs(value - frame_id))

    distances = np.array([abs(value - nearest(value)) for value in val_ids])
    for k in (1, 2, 5):
        print(f"  val 中在 train 有 ±{k} 帧号内近邻的比例: {100 * np.mean(distances <= k):5.1f}%")

    if args.write_clean:
        k = 2
        drop_hashes = {md5[entry] for split in ("val", "test") for entry in splits[split]}
        protected = sorted(img_id(entry) for split in ("val", "test") for entry in splits[split])
        keep, dropped = [], 0
        for entry in splits["train"]:
            frame_id = img_id(entry)
            index = bisect.bisect_left(protected, frame_id)
            near_eval = any(
                0 <= j < len(protected) and abs(frame_id - protected[j]) <= k for j in (index - 1, index)
            )
            if md5[entry] in drop_hashes or near_eval:
                dropped += 1
            else:
                keep.append(entry)
        output = data_root / "train_clean.txt"
        output.write_text("\n".join(keep) + "\n")
        print(
            f"\n[4] 已写出 {output}: 保留 {len(keep)} / {len(splits['train'])}，"
            f"剔除 {dropped} 张（{100 * dropped / len(splits['train']):.1f}%）"
        )


if __name__ == "__main__":
    main()
