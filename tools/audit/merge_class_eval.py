"""把近缘类别合并成超类后重算 COCO AP，用于量化“标签粒度”对指标的贡献。

用法：
    # 先看有哪些混淆对，再定义分组（同组内的类被合并）
    python tools/audit/merge_class_eval.py \
        --weights runs/stage1_4090/stage1_4090_yolo11_s0/weights/best.pt \
        --data-root "$PWD/Pest24" \
        --val-list configs/data/splits/segment_v1/val.txt \
        --num 3911 \
        --groups "brown plant hopper|white backed plant hopper|small brown plant hopper" \
                 "Rice Stemfly|rice leafhopper"

每组用 | 分隔，未列出的类各自独立。dets 缓存与 eval_size_ap.py 共用，不重复推理。
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ultralytics"))

_spec = importlib.util.spec_from_file_location("esap", ROOT / "tools" / "eval_size_ap.py")
_esap = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_esap)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--val-list", required=True)
    parser.add_argument("--num", type=int, default=3911)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--groups", nargs="*", default=[], help='每组的类名用 | 分隔，例如 "A|B|C"')
    args = parser.parse_args()

    data_root = Path(args.data_root)
    names = yaml.safe_load(open(ROOT / "configs/data/splits/segment_v1/data_local.yaml"))["names"]
    name_to_id = {v: k for k, v in names.items()}

    images = _esap.build_subset(args.num, args.val_list, str(data_root / "images"))
    gt = _esap.build_gt(images, str(data_root / "labels"), names)

    cache = _esap.cache_path(args.weights, images, args.imgsz, args.conf)
    if not cache.is_file():
        raise SystemExit(f"缺缓存 {cache.name}；先用相同参数跑一次 eval_size_ap.py")
    dets = json.loads(cache.read_text())
    print(f"[cache] {len(dets)} dets <- {cache.name}")

    # 构造 旧id -> 新id 映射；合并后类别重新编号
    group_of = {}
    for group in args.groups:
        members = [m.strip() for m in group.split("|") if m.strip()]
        missing = [m for m in members if m not in name_to_id]
        if missing:
            raise SystemExit(f"未知类名: {missing}")
        for member in members:
            group_of[name_to_id[member]] = "|".join(sorted(members))

    merged_names, old_to_new = {}, {}
    for old_id, name in names.items():
        key = group_of.get(old_id, name)
        if key not in merged_names.values():
            merged_names[len(merged_names)] = key
        new_id = [k for k, v in merged_names.items() if v == key][0]
        old_to_new[old_id] = new_id

    gt["categories"] = [{"id": i, "name": n} for i, n in merged_names.items()]
    for ann in gt["annotations"]:
        ann["category_id"] = old_to_new[ann["category_id"]]
    for det in dets:
        det["category_id"] = old_to_new[det["category_id"]]

    ap, _ = _esap.coco_eval_full(gt, dets, merged_names)
    merge_pairs = sum(1 for old, new in old_to_new.items() if list(old_to_new.values()).count(new) > 1)
    print(f"\n类别数: {len(names)} -> {len(merged_names)}（被合并的原始类别 {merge_pairs} 个）")
    for index, name in merged_names.items():
        members = [names[o] for o, n in old_to_new.items() if n == index]
        if len(members) > 1:
            print(f"  超类 {name}: {members}")
    print(
        f"\nAP(0.5:0.95)={ap['all']:.4f}  AP50 未单列  AP_S={ap['small']:.4f} "
        f"AP_M={ap['medium']:.4f}  AP_L={ap['large']:.4f}"
    )


if __name__ == "__main__":
    main()