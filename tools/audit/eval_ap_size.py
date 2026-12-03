"""COCO 口径的 AP / AP50 / AP75 / AP_S / AP_M / AP_L（Ultralytics 本身不提供面积分层指标）。

依赖: pip install pycocotools
用法:
    python audit/eval_ap_size.py <weights.pt> [split] [data.yaml]

为什么不能直接用 metrics.results_dict：
    ultralytics/utils/metrics.py:1100-1102  keys = [precision, recall, mAP50, mAP50-95]
    ultralytics/utils/metrics.py:1128-1132  results_dict = dict(zip(keys + ['fitness'], ...))
    => 不存在任何 *_small / *_medium / *_large 键，.get(k, 0) 恒返回 0。
    Metric 类只有 p / r / f1 / all_ap(nc,10) / ap_class_index，也没有 area 维度。
"""
import json
import os
import sys

from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO

ROOT, NC = "Pest24", 24
w = sys.argv[1] if len(sys.argv) > 1 else "Pest24_Ablation_Study-server-new/yolo11/weights/best.pt"
split = sys.argv[2] if len(sys.argv) > 2 else "val"
data_yaml = sys.argv[3] if len(sys.argv) > 3 else "YAML/Pest24.yaml"
gt_json = f"/tmp/gt_{split}.json"

# 1) YOLO txt -> COCO GT；category_id = label + 1（对齐 val.py:412 的 class_map = 1..nc）
imgs, anns = [], []
for line in (x.strip() for x in open(f"{ROOT}/{split}.txt")):
    if not line:
        continue
    iid = int(os.path.splitext(os.path.basename(line))[0])  # val.py:404 image_id = int(stem)
    W, H = Image.open(line).size
    imgs.append({"id": iid, "file_name": line, "width": W, "height": H})
    lp = line.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
    for c, x, y, bw, bh in (ln.split() for ln in open(lp)):
        anns.append({"id": len(anns) + 1, "image_id": iid, "category_id": int(c) + 1, "iscrowd": 0,
                     "bbox": [(float(x) - float(bw) / 2) * W, (float(y) - float(bh) / 2) * H,
                              float(bw) * W, float(bh) * H],
                     "area": float(bw) * W * float(bh) * H})
json.dump({"images": imgs, "annotations": anns,
           "categories": [{"id": i + 1, "name": str(i)} for i in range(NC)]}, open(gt_json, "w"))

# 2) 预测：Ultralytics 已能写 COCO 格式（xywh + category_id 1..nc）
m = YOLO(w).val(data=data_yaml, split=split, save_json=True, plots=False, verbose=False)
pred = json.load(open(os.path.join(str(m.save_dir), "predictions.json")))

# 3) COCOeval 默认 areaRng = [all, <32^2, 32^2..96^2, >96^2]；stats[3:6] 即 AP_S/AP_M/AP_L
coco = COCO(gt_json)
dt = coco.loadRes(pred)
E = COCOeval(coco, dt, "bbox")
E.params.imgIds = sorted({p["image_id"] for p in pred})
E.evaluate()
E.accumulate()
E.summarize()          # 打印 12 个 COCO 指标
s = E.stats            # [AP, AP50, AP75, AP_S, AP_M, AP_L, AR..., ]
print(f"\nAP={s[0]:.4f} AP50={s[1]:.4f} AP75={s[2]:.4f} AP_S={s[3]:.4f} AP_M={s[4]:.4f} AP_L={s[5]:.4f}")
print("注意: AP_L = -1 表示验证集中没有 >96^2 的目标（Pest24 全库仅 1 个），该列不可报告。")