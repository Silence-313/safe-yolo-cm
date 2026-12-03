"""按连续帧段重划 Pest24，避免同源视频的交错帧泄漏。

默认写出到 configs/data/splits/segment_v1，不修改原始 train/val/test.txt。
保证：整段归属、跨 split 无 ±guard 帧近邻、跨 split 无字节级重复。
"""

import argparse
import bisect
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ("train", "val", "test")


def frame_id(entry: str) -> int:
    return int(Path(entry).stem)


def resolve_image(data_root: Path, entry: str) -> Path:
    path = Path(entry).expanduser()
    candidates = [path] if path.is_absolute() else [data_root / path, data_root.parent / path, data_root / "images" / path.name]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(entry)


def load_records(data_root: Path, block_size: int):
    records = []
    for split in SPLITS:
        for line in (data_root / f"{split}.txt").read_text().splitlines():
            entry = line.strip()
            if entry:
                fid = frame_id(entry)
                records.append({"entry": entry, "id": fid, "block": (fid - 1) // block_size})
    records.sort(key=lambda item: item["id"])
    if len({item["entry"] for item in records}) != len(records):
        raise ValueError("Duplicate entries in source split lists")
    return records


def load_class_matrix(data_root: Path, records, blocks):
    block_index = {block: index for index, block in enumerate(blocks)}
    matrix = np.zeros((len(blocks), 24), dtype=np.float64)
    for item in records:
        label = data_root / "labels" / f"{Path(item['entry']).stem}.txt"
        for line in label.read_text().splitlines():
            parts = line.split()
            if parts:
                matrix[block_index[item["block"]], int(parts[0])] += 1
    return matrix


def optimize_assignment(blocks, sizes, class_matrix, ratios, seed, restarts):
    """Multi-start local search over whole-block assignments."""
    rng = np.random.default_rng(seed)
    n_blocks = len(blocks)
    sizes = np.asarray(sizes, dtype=np.float64)
    totals = class_matrix.sum(axis=0)
    target_sizes = sizes.sum() * ratios
    target_classes = np.outer(ratios, totals)
    present = class_matrix > 0
    # If a class occurs in only one segment, that segment must remain in train.
    fixed_train = np.any(present & (present.sum(axis=0) == 1)[None, :], axis=1)

    def score(assignment):
        split_sizes = np.array([sizes[assignment == s].sum() for s in range(3)])
        split_classes = np.array([class_matrix[assignment == s].sum(axis=0) for s in range(3)])
        size_cost = (((split_sizes - target_sizes) / sizes.sum()) ** 2).sum()
        class_cost = ((((split_classes - target_classes) / np.maximum(totals, 1)) ** 2).sum())
        train_missing = ((split_classes[0] == 0) & (totals > 0)).sum()
        eval_missing = ((split_classes[1:] == 0) & (totals > 0)).sum()
        return 20 * size_cost + class_cost + 1000 * train_missing + 0.01 * eval_missing

    best_assignment, best_score = None, float("inf")
    for _ in range(restarts):
        assignment = rng.choice(3, size=n_blocks, p=ratios)
        assignment[fixed_train] = 0
        current = score(assignment)
        for _ in range(100):
            best_move, move_score = None, current
            for index in range(n_blocks):
                if fixed_train[index]:
                    continue
                old = assignment[index]
                for new in range(3):
                    if new == old:
                        continue
                    assignment[index] = new
                    candidate = score(assignment)
                    if candidate < move_score - 1e-12:
                        best_move, move_score = ("move", index, old, new), candidate
                assignment[index] = old
            for left in range(n_blocks):
                if fixed_train[left]:
                    continue
                for right in range(left + 1, n_blocks):
                    if fixed_train[right] or assignment[left] == assignment[right]:
                        continue
                    assignment[left], assignment[right] = assignment[right], assignment[left]
                    candidate = score(assignment)
                    if candidate < move_score - 1e-12:
                        best_move, move_score = ("swap", left, right), candidate
                    assignment[left], assignment[right] = assignment[right], assignment[left]
            if best_move is None:
                break
            if best_move[0] == "move":
                _, index, _, new = best_move
                assignment[index] = new
            else:
                _, left, right = best_move
                assignment[left], assignment[right] = assignment[right], assignment[left]
            current = move_score
        if current < best_score:
            best_assignment, best_score = assignment.copy(), current
    return {block: int(best_assignment[index]) for index, block in enumerate(blocks)}, best_score


def nearest_distance(source_ids, query_ids):
    source = sorted(source_ids)
    result = []
    for value in query_ids:
        index = bisect.bisect_left(source, value)
        candidates = [source[j] for j in (index - 1, index) if 0 <= j < len(source)]
        result.append(min(abs(value - candidate) for candidate in candidates))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "configs/data/splits/segment_v1")
    parser.add_argument("--block-size", type=int, default=1000)
    parser.add_argument("--guard", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--restarts", type=int, default=30)
    parser.add_argument("--ratios", type=float, nargs=3, default=(0.70, 0.15, 0.15), metavar=("TRAIN", "VAL", "TEST"))
    args = parser.parse_args()
    data_root = args.data_root.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    ratios = np.asarray(args.ratios, dtype=np.float64)
    ratios /= ratios.sum()
    if (output / "train.txt").exists():
        raise FileExistsError(f"Refusing to overwrite existing split: {output}; choose a new --output-dir")

    records = load_records(data_root, args.block_size)
    blocks = sorted({item["block"] for item in records})
    sizes = [sum(item["block"] == block for item in records) for block in blocks]
    class_matrix = load_class_matrix(data_root, records, blocks)
    assignment, objective = optimize_assignment(blocks, sizes, class_matrix, ratios, args.seed, args.restarts)
    split_of = {item["entry"]: assignment[item["block"]] for item in records}

    # Remove both sides of cross-split boundaries within the guard radius.
    guard_dropped = set()
    for index, item in enumerate(records):
        for other in records[max(0, index - args.guard) : index + args.guard + 1]:
            if abs(item["id"] - other["id"]) <= args.guard and split_of[item["entry"]] != split_of[other["entry"]]:
                guard_dropped.add(item["entry"])
                break

    # Keep each byte-identical group in one split only: train > val > test.
    hashes = {}
    for item in records:
        if item["entry"] not in guard_dropped:
            hashes[item["entry"]] = hashlib.md5(resolve_image(data_root, item["entry"]).read_bytes()).hexdigest()
    duplicate_groups = defaultdict(list)
    for item in records:
        if item["entry"] in hashes:
            duplicate_groups[hashes[item["entry"]]].append(item)
    duplicate_dropped = set()
    for group in duplicate_groups.values():
        present_splits = {split_of[item["entry"]] for item in group}
        if len(present_splits) > 1:
            keep_split = min(present_splits)
            duplicate_dropped.update(item["entry"] for item in group if split_of[item["entry"]] != keep_split)

    dropped = guard_dropped | duplicate_dropped
    kept = [item for item in records if item["entry"] not in dropped]
    output.mkdir(parents=True, exist_ok=True)
    for split_index, split in enumerate(SPLITS):
        entries = [str(resolve_image(data_root, item["entry"])) for item in kept if split_of[item["entry"]] == split_index]
        (output / f"{split}.txt").write_text("\n".join(entries) + "\n")

    # Independent post-write audits.
    post_hashes = defaultdict(set)
    for item in kept:
        post_hashes[hashes[item["entry"]]].add(split_of[item["entry"]])
    assert all(len(splits) == 1 for splits in post_hashes.values()), "cross-split byte duplicate remains"
    for first, second in ((0, 1), (0, 2), (1, 2)):
        first_ids = [item["id"] for item in kept if split_of[item["entry"]] == first]
        second_ids = [item["id"] for item in kept if split_of[item["entry"]] == second]
        distances = nearest_distance(first_ids, second_ids)
        assert all(distance > args.guard for distance in distances), f"near-frame leakage {first}/{second}"

    names = yaml.safe_load((ROOT / "configs/data/Pest24.yaml").read_text())["names"]
    data_yaml = {
        "path": str(data_root.parent),
        "train": str(output / "train.txt"),
        "val": str(output / "val.txt"),
        "test": str(output / "test.txt"),
        "names": names,
    }
    (output / "data_local.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True))

    split_classes = {
        split: [0] * class_matrix.shape[1] for split in SPLITS
    }
    for item in kept:
        label = data_root / "labels" / f"{Path(item['entry']).stem}.txt"
        for line in label.read_text().splitlines():
            if line.split():
                split_classes[SPLITS[split_of[item["entry"]]]][int(line.split()[0])] += 1
    manifest = {
        "source_data_root": str(data_root),
        "image_paths": "absolute",
        "block_size": args.block_size,
        "guard": args.guard,
        "seed": args.seed,
        "restarts": args.restarts,
        "ratios": ratios.tolist(),
        "objective": objective,
        "assignment": {str(block): SPLITS[assignment[block]] for block in blocks},
        "source_images": len(records),
        "guard_dropped": len(guard_dropped),
        "duplicate_dropped": len(duplicate_dropped),
        "kept_images": len(kept),
        "counts": {split: sum(split_of[item["entry"]] == index for item in kept) for index, split in enumerate(SPLITS)},
        "class_objects": split_classes,
        "split_sha256": {
            split: hashlib.sha256((output / f"{split}.txt").read_bytes()).hexdigest() for split in SPLITS
        },
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    (output / "dropped.txt").write_text(
        "".join(f"{item['entry']}\t{'guard' if item['entry'] in guard_dropped else 'duplicate'}\n" for item in records if item["entry"] in dropped)
    )
    print(json.dumps({key: manifest[key] for key in ("source_images", "guard_dropped", "duplicate_dropped", "kept_images", "counts", "split_sha256")}, indent=2))
    print("class objects:", split_classes)
    print(f"saved -> {output}")


if __name__ == "__main__":
    main()
