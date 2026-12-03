"""拆解检测框的构成：真正例 / 近重复框 / 类别错误 / 背景误报。

AP 低有三种完全不同的原因，光看误差拆解（只统计 GT 覆盖）分不开：
  1. 漏检        -> GT 没有框覆盖
  2. 类别混淆    -> 框对了但类别错
  3. 近重复/背景 -> 同一个目标出多个框，或在没有目标的地方出框

本脚本按置信度阈值统计第 2、3 类占比，用来判断 AP 的损失在哪一侧。

    python tools/audit/fp_analysis.py \
        --weights runs/stage1_4090/stage1_4090_yolo11_s0/weights/best.pt \
        --data-root "$PWD/Pest24" \
        --val-list configs/data/splits/segment_v1/val.txt --num 3911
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


def iou_matrix(a, b):
    """a:(N,4) b:(M,4) 左上角 xywh（COCO 约定）-> (N,M) IoU。

    注意：本仓库所有 dets 与 GT 的 bbox 都来自 predict_to_coco / build_gt，
    格式是「左上角 x, 左上角 y, 宽, 高」的 COCO 约定，不是中心点 xywh。
    早期版本按中心点解释，同尺寸框等价，但尺寸差异大时会算错（实测最大偏差 0.13）。
    """
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    ax1, ay1 = a[:, 0], a[:, 1]
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx1, by1 = b[:, 0], b[:, 1]
    bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    inter = (
        np.minimum(ax2[:, None], bx2[None, :]) - np.maximum(ax1[:, None], bx1[None, :])
    ).clip(0) * (
        np.minimum(ay2[:, None], by2[None, :]) - np.maximum(ay1[:, None], by1[None, :])
    ).clip(0)
    area_a = (ax2 - ax1).clip(0) * (ay2 - ay1).clip(0)
    area_b = (bx2 - bx1).clip(0) * (by2 - by1).clip(0)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def classify(dets, gts, iou_thr=0.5, hi_thr=0.25):
    """按置信度两遍独立匹配：高置信一侧看精确率，全量一侧看召回上限。"""
    by_image = defaultdict(lambda: {"d": [], "g": []})
    for det in dets:
        by_image[det["image_id"]]["d"].append(det)
    for ann in gts["annotations"]:
        by_image[ann["image_id"]]["g"].append(ann)

    counts = {bucket: defaultdict(int) for bucket in ("hi_conf", "lo_conf")}
    for bucket, thr in (("hi_conf", hi_thr), ("lo_conf", 0.0)):
        c = counts[bucket]
        for entry in by_image.values():
            ds = sorted((d for d in entry["d"] if d["score"] >= thr), key=lambda x: -x["score"])
            gs = entry["g"]
            c["gt"] += len(gs)
            c["total"] += len(ds)
            if not ds:
                c["missed"] += len(gs)
                continue
            dbox = np.array([d["bbox"] for d in ds], dtype=np.float32)
            if gs:
                gbox = np.array([g["bbox"] for g in gs], dtype=np.float32)
                gcls = np.array([g["category_id"] for g in gs])
                ious = iou_matrix(dbox, gbox)
            else:
                ious, gcls = np.zeros((len(ds), 0), dtype=np.float32), np.array([])
            matched = set()
            for index, det in enumerate(ds):
                if ious.shape[1] == 0:
                    c["background"] += 1
                    continue
                row = ious[index]
                best = int(row.argmax())
                if row[best] >= iou_thr:
                    if gcls[best] == det["category_id"]:
                        if best in matched:
                            c["duplicate"] += 1
                        else:
                            matched.add(best)
                            c["true_positive"] += 1
                    else:
                        c["wrong_class"] += 1
                elif row[best] > 0.1:
                    c["localization"] += 1  # 框到同一物体但 IoU 不够
                else:
                    c["background"] += 1
            c["missed"] += max(0, len(gs) - len(matched))
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--val-list", required=True)
    parser.add_argument("--num", type=int, default=3911)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.5)
    args = parser.parse_args()

    data_root = Path(args.data_root)
    names = yaml.safe_load(open(ROOT / "configs/data/splits/segment_v1/data_local.yaml"))["names"]
    images = _esap.build_subset(args.num, args.val_list, str(data_root / "images"))
    gt = _esap.build_gt(images, str(data_root / "labels"), names)

    cache = _esap.cache_path(args.weights, images, args.imgsz, args.conf)
    if not cache.is_file():
        raise SystemExit(f"缺缓存 {cache.name}；先跑一次 eval_size_ap.py")
    dets = json.loads(cache.read_text())
    print(f"[cache] {len(dets)} dets <- {cache.name}\n")

    counts = classify(dets, gt, args.iou)
    order = ["total", "true_positive", "duplicate", "wrong_class", "localization", "background"]
    head = f"{'置信度':<10}{'框数':>10}" + "".join(f"{k:>14}" for k in order[1:])
    print(head)
    print("-" * len(head))
    for bucket, label in (("hi_conf", ">=0.25"), ("lo_conf", "<0.25")):
        c = counts[bucket]
        total = max(c.get("total", 0), 1)
        row = f"{label:<10}{c.get('total', 0):>10}"
        row += "".join(f"{c.get(k, 0):>9}({c.get(k, 0) / total:>3.0%})" for k in order[1:])
        print(row)

    print()
    hi, lo = counts["hi_conf"], counts["lo_conf"]
    hi_total = max(hi.get("total", 0), 1)
    print(f"高置信框里：正确 {hi.get('true_positive', 0) / hi_total:.1%}，"
          f"近重复 {hi.get('duplicate', 0) / hi_total:.1%}，"
          f"类别错 {hi.get('wrong_class', 0) / hi_total:.1%}，"
          f"背景误报 {hi.get('background', 0) / hi_total:.1%}，"
          f"定位不足 {hi.get('localization', 0) / hi_total:.1%}")
    print(f"GT 总数 {hi.get('gt', 0)}，高置信召回上限 {hi.get('gt', 0) and (hi.get('gt', 0) - hi.get('missed', 0)) / hi['gt']:.1%}")


if __name__ == "__main__":
    main()