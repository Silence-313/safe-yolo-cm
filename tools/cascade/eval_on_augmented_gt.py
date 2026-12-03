"""在「官方 GT」与「共识补全 GT」两套标注上，同时评测多个模型。

目的
----
只报告官方 GT 上的 AP 有歧义：模型可能只是更贴合稀疏标注，而不是真的更能检测昆虫。
用固定的一套外部共识框把 val GT 补全一次（补入框只来自 stage1_4090 的 9 个模型，
不包含任何被评测模型），然后在两套 GT 上分别算 AP：

  * 两套都上升  -> 模型真的更好
  * 只在补全 GT 上升 -> 只是在补被漏标的目标，官方口径未获益
  * 只在官方 GT 上升 -> 更贴合官方标注习惯

用法
----
python tools/cascade/eval_on_augmented_gt.py \
  --audit-dir runs/stage1_4090 \
  --weights runs/stage1_4090/stage1_4090_yolo11_s0/weights/best.pt \
            runs/stage4_completed/stage4_completed_yolo11_s0/weights/best.pt \
  --data-root "$PWD/Pest24" --val-list configs/data/splits/segment_v1/val.txt --num 3911 \
  --min-support 5 --device 0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # tools/
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "audit"))  # tools/audit/

import eval_size_ap as esap  # noqa: E402
from clean_gt_estimate import consensus_boxes  # noqa: E402


def load_audit_caches(audit_dir: Path, images, imgsz, conf):
    """读 --audit-dir 下各 run 的 dets 缓存（不重新推理）。"""
    caches = {}
    for run in sorted(audit_dir.iterdir()):
        best = run / "weights" / "best.pt"
        if not best.exists():
            continue
        p = esap.cache_path(best.resolve(), images, imgsz, conf, 1, 0.2)
        if p.exists():
            caches[run.name] = json.load(open(p))
    return caches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-dir", required=True, help="提供共识框的模型集合（不含被评测模型）")
    parser.add_argument("--weights", nargs="+", required=True)
    parser.add_argument("--data-root", default=str(ROOT / "Pest24"))
    parser.add_argument("--val-list", default=str(ROOT / "configs/data/splits/segment_v1/val.txt"))
    parser.add_argument("--num", type=int, default=3911)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--conf-thr", type=float, default=0.25)
    parser.add_argument("--min-support", type=int, default=5)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--out", default=str(ROOT / "results/audit/augmented_gt_eval.json"))
    args = parser.parse_args()

    import yaml

    d = Path(args.data_root)
    img_dir = d / "images"
    label_dir = d / "labels"
    names = yaml.safe_load(open(ROOT / "configs/data/Pest24.yaml"))["names"]

    images = esap.build_subset(args.num, args.val_list, img_dir)
    gt_official = esap.build_gt(images, label_dir, names)
    print(f"[info] 验证图 {len(images)}，官方 GT {len(gt_official['annotations'])} 框")

    audit = load_audit_caches(Path(args.audit_dir), images, args.imgsz, args.conf)
    print(f"[info] 共识来源模型 {len(audit)} 个: {', '.join(sorted(audit))}")

    # 逐图共识：只保留与官方 GT 不重叠的新实例
    gts_by_image = {}
    for ann in gt_official["annotations"]:
        gts_by_image.setdefault(ann["image_id"], []).append(ann)
    per_model = {k: {} for k in audit}
    for name, dets in audit.items():
        for det in dets:
            if det["score"] < args.conf_thr:
                continue
            per_model[name].setdefault(det["image_id"], []).append(det)

    added = []
    next_id = len(gt_official["annotations"]) + 1
    for image_id in range(1, len(images) + 1):
        dets_by_model = {n: per_model[n].get(image_id, []) for n in audit}
        for box, cls, support in consensus_boxes(dets_by_model, 0.5, args.min_support):
            x1, y1, x2, y2 = box
            bw, bh = x2 - x1, y2 - y1
            # 与官方标注重叠的不算新实例
            dup = False
            for ann in gts_by_image.get(image_id, []):
                ax, ay, aw, ah = ann["bbox"]
                ix = max(0.0, min(x2, ax + aw) - max(x1, ax))
                iy = max(0.0, min(y2, ay + ah) - max(y1, ay))
                inter = ix * iy
                if inter / max(1e-9, bw * bh + aw * ah - inter) > 0.3:
                    dup = True
                    break
            if dup:
                continue
            added.append(
                {
                    "id": next_id,
                    "image_id": image_id,
                    "category_id": int(cls),
                    "bbox": [float(x1), float(y1), float(bw), float(bh)],
                    "area": float(bw * bh),
                    "iscrowd": 0,
                    "score": float(args.conf_thr),
                    "support": int(support),
                }
            )
            next_id += 1

    gt_aug = {
        "images": gt_official["images"],
        "categories": gt_official["categories"],
        "annotations": gt_official["annotations"] + added,
    }
    print(
        f"[info] 共识补入 {len(added)} 框 "
        f"(+{100 * len(added) / max(1, len(gt_official['annotations'])):.1f}%)"
    )

    from ultralytics import YOLO

    rows = []
    for w in args.weights:
        resolved = Path(w).expanduser().resolve()
        cache = esap.cache_path(resolved, images, args.imgsz, args.conf, 1, 0.2)
        if cache.exists():
            dets = json.load(open(cache))
            print(f"[cache] {resolved.name}: {len(dets)} dets")
        else:
            model = YOLO(str(resolved))
            dets = esap.predict_to_coco(
                model, images, args.imgsz, args.conf, args.batch, args.device
            )
            json.dump(dets, open(cache, "w"))
            print(f"[det] {resolved.name}: {len(dets)} dets（已缓存）")

        a_off, _ = esap.coco_eval_full(gt_official, dets, names)
        a_aug, _ = esap.coco_eval_full(gt_aug, dets, names)
        rows.append(
            {
                "weights": str(resolved),
                "official": a_off,
                "augmented": a_aug,
            }
        )
        print(
            f"[{resolved.parent.parent.name}] 官方 AP={a_off['AP']:.4f} | "
            f"补全 AP={a_aug['all']:.4f}"
        )

    print()
    print(f"{'模型':<34}{'官方AP':>9}{'补全AP':>9}")
    for r in rows:
        tag = Path(r["weights"]).parent.parent.name
        print(f"{tag:<34}{r['official']['all']:>9.4f}{r['augmented']['all']:>9.4f}")
    if len(rows) == 2:
        d_off = rows[1]["official"]["AP"] - rows[0]["official"]["AP"]
        d_aug = rows[1]["augmented"]["AP"] - rows[0]["augmented"]["AP"]
        print(f"\nΔ官方={d_off:+.4f}   Δ补全={d_aug:+.4f}")
        print("同向为正 -> 真实改进；仅补全为正 -> 只是在补漏标")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(
        json.dumps({"added": len(added), "min_support": args.min_support, "rows": rows},
                   indent=2, ensure_ascii=False)
    )
    print(f"\n[done] {args.out}")


if __name__ == "__main__":
    main()