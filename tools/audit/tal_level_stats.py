"""统计每个检测尺度分到的正样本数量，用来解释“AP_S↑ / AP_M↓”这类尺度间迁移。

用法（集群）：
    python tools/audit/tal_level_stats.py \
      --weights runs/stage1_segment/stage1_segment_ACSFv2_s0/weights/best.pt \
      --data configs/data/splits/segment_v1/data_local.yaml \
      --num-batches 16 --batch 16 --imgsz 640 --device 0

输出每个预测层（P3/P4/P5 或 P2–P5）的 anchor 数、正样本数和占比。
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ultralytics"))

from ultralytics import YOLO  # noqa: E402
from ultralytics.cfg import get_cfg  # noqa: E402
from ultralytics.data.build import build_dataloader, build_yolo_dataset  # noqa: E402
from ultralytics.utils import DEFAULT_CFG  # noqa: E402
from ultralytics.utils.loss import v8DetectionLoss  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--num-batches", type=int, default=16)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    device = torch.device("cuda:0" if args.device.isdigit() else args.device)
    model = YOLO(args.weights, verbose=False).model.to(device)
    model.args = get_cfg(DEFAULT_CFG)
    model.train()

    data = yaml.safe_load(open(args.data))
    cfg = get_cfg(DEFAULT_CFG)
    cfg.imgsz, cfg.batch, cfg.task, cfg.rect, cfg.cache = args.imgsz, args.batch, "detect", False, None
    cfg.fraction, cfg.single_cls, cfg.classes = 1.0, False, None

    dataset = build_yolo_dataset(cfg, data[args.split], args.batch, data, mode="val", rect=False, stride=32)
    loader = build_dataloader(dataset, args.batch, workers=0, shuffle=False, rank=-1)

    criterion = v8DetectionLoss(model)
    strides = [float(s) for s in model.model[-1].stride]
    positives = [0] * len(strides)
    anchors = [0] * len(strides)
    images = 0
    batches = 0

    for batch in loader:
        if batches >= args.num_batches:
            break
        batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        # 验证集不做增强，图像保持 uint8；训练路径在这里是 float/255
        if batch["img"].dtype == torch.uint8:
            batch["img"] = batch["img"].float() / 255
        with torch.no_grad():
            preds = model(batch["img"])
            (fg_mask, *_), _, _ = criterion.get_assigned_targets_and_loss(preds, batch)
        counts = [int(f.shape[2] * f.shape[3]) for f in preds["feats"]]
        offset = 0
        for level, count in enumerate(counts):
            anchors[level] += count * fg_mask.shape[0]
            positives[level] += int(fg_mask[:, offset : offset + count].sum())
            offset += count
        images += fg_mask.shape[0]
        batches += 1

    total_pos = sum(positives) or 1
    rows = []
    for level, (stride, pos, anc) in enumerate(zip(strides, positives, anchors)):
        rows.append(
            {
                "level": f"P{int(level) + 3}" if len(strides) == 3 else f"P{int(level) + 2}",
                "stride": stride,
                "anchors": anc,
                "positives": pos,
                "pos_share": pos / total_pos,
                "pos_per_image": pos / max(images, 1),
            }
        )
    report = {
        "weights": str(Path(args.weights).resolve()),
        "split": args.split,
        "images": images,
        "batches": batches,
        "total_positives": total_pos,
        "levels": rows,
    }
    print(f"weights: {args.weights}")
    print(f"images={images}  batches={batches}  positives={total_pos}")
    print(f"{'level':>6} {'stride':>7} {'anchors':>12} {'positives':>10} {'share':>8} {'pos/img':>8}")
    for row in rows:
        print(
            f"{row['level']:>6} {row['stride']:>7.0f} {row['anchors']:>12} "
            f"{row['positives']:>10} {100 * row['pos_share']:>7.1f}% {row['pos_per_image']:>8.1f}"
        )
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()