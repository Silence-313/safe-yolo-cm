"""用「其余模型的共识框」补全 GT，估计标注完整时 AP 能到多少（留一法）。

背景：Pest24 的实例标注不完整。9 个独立模型对 96% 的「背景误报」互相印证，
说明这些框落在真实但未标注的目标上。这会把检测结果判为假阳性，压低 AP。

做法（对每个被评测模型 A）：
  1. 只用其他模型的高置信检测，聚类成共识簇，保留被 >=K 个模型支持的簇；
  2. 剔除与现有 GT 重叠的簇，其余作为新增标注补进 GT；
  3. 用补全后的 GT 重新评测 A。

由于补进去的框不来自 A 本身，A 的 AP 提升不能被指责为自我实现。

    python tools/audit/clean_gt_estimate.py \
        --audit-dir runs/stage1_4090 \
        --data-root "$PWD/Pest24" \
        --val-list configs/data/splits/segment_v1/val.txt --num 3911 \
        --targets stage1_4090_yolo11_s0
"""

import argparse
import importlib.util
import json
import sys
from collections import Counter, defaultdict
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


def consensus_boxes(per_model_dets, iou_thr=0.5, min_support=5):
    """把多个模型在同一图上的检测聚成簇，返回被 >=min_support 个模型支持的簇。"""
    boxes, model_ids, scores, classes = [], [], [], []
    for model_index, dets in enumerate(per_model_dets):
        for det in dets:
            boxes.append(det["bbox"])
            model_ids.append(model_index)
            scores.append(det["score"])
            classes.append(det["category_id"])
    if not boxes:
        return []
    boxes = np.array(boxes, dtype=np.float32)
    ious = _fpa.iou_matrix(boxes, boxes)

    parent = list(range(len(boxes)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if ious[i, j] >= iou_thr:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri

    clusters = defaultdict(list)
    for index in range(len(boxes)):
        clusters[find(index)].append(index)

    out = []
    for members in clusters.values():
        models = {model_ids[i] for i in members}
        if len(models) < min_support:
            continue
        best = max(members, key=lambda i: scores[i])
        weight = Counter()
        for i in members:
            weight[classes[i]] += scores[i]
        out.append(
            {
                "bbox": [float(v) for v in boxes[best]],
                "category_id": int(weight.most_common(1)[0][0]),
                "support": len(models),
                "score": float(scores[best]),
            }
        )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-dir", required=True, help="含各模型 run 目录的上级目录")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--val-list", required=True)
    parser.add_argument("--num", type=int, default=3911)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--conf-thr", type=float, default=0.25, help="构建共识框的分数下限")
    parser.add_argument("--min-support", type=int, default=5, help="至少多少个模型支持")
    parser.add_argument("--targets", nargs="*", default=None, help="指定被评测的 run 名；缺省全部")
    parser.add_argument("--dump", type=int, default=0, help="把补入的框拼成图人工抽检，指定数量")
    parser.add_argument("--out-crops", default="results/audit/clean_gt_sheet.png")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    names = yaml.safe_load(open(ROOT / "configs/data/splits/segment_v1/data_local.yaml"))["names"]
    images = _esap.build_subset(args.num, args.val_list, str(data_root / "images"))
    gt = _esap.build_gt(images, str(data_root / "labels"), names)

    caches = {}
    for path in sorted(Path(args.audit_dir).glob("*/weights/best.pt")):
        cache = _esap.cache_path(str(path), images, args.imgsz, args.conf)
        if cache.is_file():
            caches[path.parent.parent.name] = json.loads(cache.read_text())
    if len(caches) < 3:
        raise SystemExit(f"可用缓存只有 {len(caches)} 个，至少需要 3 个")

    targets = args.targets or sorted(caches)
    print(f"模型 {len(caches)} 个，被评测 {len(targets)} 个\n")

    by_image = {
        name: defaultdict(list)
        for name in caches
    }
    for name, dets in caches.items():
        for det in dets:
            if det["score"] >= args.conf_thr:
                by_image[name][det["image_id"]].append(det)

    gts_by_image = defaultdict(list)
    for ann in gt["annotations"]:
        gts_by_image[ann["image_id"]].append(ann)

    dumped = []
    head = f"{'模型':<28}{'补入':>7}{'原 AP':>9}{'新 AP':>9}{'ΔAP':>8}{'原 AP_S':>9}{'新 AP_S':>9}"
    print(head)
    print("-" * len(head))
    for target in targets:
        others = [n for n in sorted(caches) if n != target]
        added = []
        next_id = max((a["id"] for a in gt["annotations"]), default=0) + 1
        for image_id, gs in ((i, gts_by_image.get(i, [])) for i in by_image[target]):
            per_model = [by_image[n].get(image_id, []) for n in others]
            clusters = consensus_boxes(per_model, min_support=args.min_support)
            if not clusters:
                continue
            gbox = np.array([g["bbox"] for g in gs], dtype=np.float32) if gs else np.zeros((0, 4))
            for cluster in clusters:
                if len(gbox):
                    ious = _fpa.iou_matrix(np.array([cluster["bbox"]], dtype=np.float32), gbox)[0]
                    if ious.max() >= 0.5:
                        continue
                x, y, w, h = cluster["bbox"]
                added.append(
                    {
                        "id": next_id,
                        "image_id": image_id,
                        "category_id": cluster["category_id"],
                        "bbox": cluster["bbox"],
                        "area": float(w * h),
                        "iscrowd": 0,
                        "score": float(cluster["score"]),
                        "support": int(cluster["support"]),
                    }
                )
                next_id += 1

        dumped.extend(added)
        cleaned = {
            "images": gt["images"],
            "categories": gt["categories"],
            "annotations": gt["annotations"] + added,
        }
        before = _esap.coco_eval_full(gt, caches[target], names)[0]
        after = _esap.coco_eval_full(cleaned, caches[target], names)[0]
        print(
            f"{target:<28}{len(added):>7}{before['all']:>9.4f}{after['all']:>9.4f}"
            f"{after['all'] - before['all']:>+8.4f}{before['small']:>9.4f}{after['small']:>9.4f}"
        )

    if args.dump and dumped:
        import importlib.util as _ilu

        spec = _ilu.spec_from_file_location("bgp", ROOT / "tools" / "audit" / "bg_fp_probe.py")
        bgp = _ilu.module_from_spec(spec)
        spec.loader.exec_module(bgp)
        import random as _random

        _random.Random(0).shuffle(dumped)
        sample = dumped[: args.dump]
        images_by_id = {im["id"]: str(data_root / "images" / im["file_name"]) for im in gt["images"]}
        bgp.sheet(sample, images_by_id, names, args.out_crops)

    print(
        "\n说明：补入的是「被 >=%d 个独立模型共同检出、且与现有 GT 不重叠」的框。"
        "\n新 AP 是标注完整时的上界估计；差值即标注遗漏对指标造成的低估。" % args.min_support
    )


if __name__ == "__main__":
    main()