"""用多个独立训练模型的检测一致性，估计「标注遗漏率」。

思路：把模型 A 的高置信背景误报（与任何 GT 的 IoU < 0.1）当作候选，
检查其他独立训练的模型是否在同位置也检出目标。
独立模型在同一位置的一致输出，基本可以判定该处确实存在目标而非幻觉。

    python tools/audit/annotation_omission.py \
        --audit-dir results/audit/stage1_4090 \
        --data-root "$PWD/Pest24" \
        --val-list configs/data/splits/segment_v1/val.txt --num 3911

需要各模型先跑过 eval_size_ap.py 生成 dets 缓存。
"""

import argparse
import importlib.util
import json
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


def load_cache(weights, images, imgsz, conf):
    path = _esap.cache_path(weights, images, imgsz, conf)
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def group_by_image(dets):
    out = defaultdict(list)
    for det in dets:
        out[det["image_id"]].append(det)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-dir", required=True, help="含各模型 dets 缓存的目录")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--val-list", required=True)
    parser.add_argument("--num", type=int, default=3911)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--conf-thr", type=float, default=0.25, help="目标检测框的分数下限")
    parser.add_argument("--support", type=float, default=0.1, help="判定一致所需的 IoU")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    names = yaml.safe_load(open(ROOT / "configs/data/splits/segment_v1/data_local.yaml"))["names"]
    images = _esap.build_subset(args.num, args.val_list, str(data_root / "images"))
    gt = _esap.build_gt(images, str(data_root / "labels"), names)

    weights_files = sorted(Path(args.audit_dir).glob("*/weights/best.pt"))
    caches = {}
    for path in weights_files:
        dets = load_cache(str(path), images, args.imgsz, args.conf)
        if dets is not None:
            caches[path.parent.parent.name] = dets
    if len(caches) < 2:
        raise SystemExit(f"可用缓存只有 {len(caches)} 个，至少需要 2 个模型")
    print(f"模型数 {len(caches)}: {', '.join(sorted(caches))}\n")

    gts_by_image = defaultdict(list)
    for ann in gt["annotations"]:
        gts_by_image[ann["image_id"]].append(ann)

    summary = []
    for target_name in sorted(caches):
        target = caches[target_name]
        others = {k: group_by_image(v) for k, v in caches.items() if k != target_name}

        # 候选：高置信、且与任何 GT 的 IoU 都 < 0.1
        cands = []
        for det in target:
            if det["score"] < args.conf_thr:
                continue
            gs = gts_by_image.get(det["image_id"], [])
            if gs:
                dbox = np.array([det["bbox"]], dtype=np.float32)
                gbox = np.array([g["bbox"] for g in gs], dtype=np.float32)
                if _fpa.iou_matrix(dbox, gbox).max() >= 0.1:
                    continue
            cands.append(det)
        if not cands:
            continue

        hits = []
        for det in cands:
            box = np.array([det["bbox"]], dtype=np.float32)
            agreed = 0
            for dets_of_model in others.values():
                boxes = [
                    d["bbox"]
                    for d in dets_of_model.get(det["image_id"], [])
                    if d["score"] >= args.conf_thr
                ]
                if not boxes:
                    continue
                ious = _fpa.iou_matrix(box, np.array(boxes, dtype=np.float32))[0]
                if ious.max() >= args.support:
                    agreed += 1
            hits.append(agreed)

        hits = np.array(hits)
        summary.append(
            {
                "model": target_name,
                "candidates": len(cands),
                "agree1": float((hits >= 1).mean()),
                "agree2": float((hits >= 2).mean()),
                "agree_most": float((hits >= (len(others) + 1) // 2).mean()),
                "mean_support": float(hits.mean()),
                "others": len(others),
            }
        )

    head = (
        f"{'模型':<28}{'候选':>8}{'≥1支持':>10}{'≥2支持':>10}"
        f"{'过半数':>10}{'平均支持数':>12}"
    )
    print(head)
    print("-" * len(head))
    for row in summary:
        print(
            f"{row['model']:<28}{row['candidates']:>8}{row['agree1']:>9.0%}"
            f"{row['agree2']:>10.0%}{row['agree_most']:>10.0%}"
            f"{row['mean_support']:>12.2f}"
        )

    if summary:
        mean_all = float(np.mean([r["agree1"] for r in summary]))
        print(
            f"\n平均：{mean_all:.0%} 的「背景误报」至少被另一个独立模型支持。"
            "\n该比例越高，说明这些框越可能是标注遗漏的真实目标，而非模型幻觉。"
        )


if __name__ == "__main__":
    main()