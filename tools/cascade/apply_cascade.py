"""用裁剪分类器修正检测框的类别，并在官方 GT 上重算 AP。

只改「框的类别标签」，不改分数、不增删框。因此：
  * 修好一个错分 = 多一个 TP，AP 上升；
  * 判错一个原本正确的 = 少一个 TP，AP 下降；
不存在「新增假阳性」的退化路径，结果方向清晰、可解释。

两种融合方式（--mode）：
  gate  : 仅当分类器置信度 >= --tau 且与检测类别不同时才改类，分数保持不变（推荐，无尺度副作用）
  blend : 按 --w 混合检测器 one-hot 与分类器概率后取 argmax，分数保持不变

用法
----
python tools/cascade/apply_cascade.py \
  --cls runs/cls24/resnet18_best.pt \
  --baseline-weights runs/stage1_4090/stage1_4090_yolo11_s0/weights/best.pt \
  --data-root "$PWD/Pest24" --val-list configs/data/splits/segment_v1/val.txt --num 3911 \
  --device 0 --modes gate --taus 0.3 0.4 0.5 0.6
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # tools/
sys.path.insert(0, str(Path(__file__).resolve().parent))  # tools/cascade/

from crops import crop_box  # noqa: E402
from eval_size_ap import (  # noqa: E402
    build_gt,
    build_subset,
    cache_path,
    coco_eval,
    coco_eval_full,
    predict_to_coco,
)


def load_classifier(path, device):
    from torchvision.models import resnet18

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, ckpt["num_classes"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval().to(device)
    return model, ckpt["size"], ckpt["pad"], ckpt.get("hold_acc")


def classify_dets(model, size, pad, dets, images, device, batch=256):
    """对所有 det 裁剪并分类，返回 probs (N,24) float32。"""
    from PIL import Image

    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    probs = np.zeros((len(dets), 24), np.float32)

    order = sorted(range(len(dets)), key=lambda i: dets[i]["image_id"])
    cache_img, cur_id = None, None
    buf, buf_idx = [], []

    def flush():
        nonlocal buf, buf_idx
        if not buf:
            return
        x = torch.from_numpy(np.stack(buf)).to(device)
        with torch.no_grad():
            out = torch.softmax(model(x), dim=1).cpu().numpy()
        probs[buf_idx] = out
        buf, buf_idx = [], []

    for n, i in enumerate(order):
        det = dets[i]
        img_id = det["image_id"]
        if img_id != cur_id:
            cache_img = Image.open(images[img_id - 1]).convert("RGB")
            cur_id = img_id
        x, y, w, h = det["bbox"]
        crop = crop_box(cache_img, [x, y, x + w, y + h], pad=pad, size=size)
        arr = np.asarray(crop, np.float32) / 255.0
        arr = (arr - mean) / std
        buf.append(arr.transpose(2, 0, 1))
        buf_idx.append(i)
        if len(buf) >= batch:
            flush()
        if (n + 1) % 20000 == 0:
            print(f"  [cls] {n + 1}/{len(dets)}")
    flush()
    return probs


def apply_gate(dets, probs, tau, apply_above=0.0, margin=0.0):
    """只改类别、不改分数。

    apply_above: 只对检测分数 >= 该阈值的框改类。低分框绝大多数是背景，
                 分类器对它们没有信息，改类等于随机扰动（实测一致性仅 55%）。
    margin:      要求分类器给新类的概率比原类高出至少该幅度，抑制边缘改判。
    """
    out = []
    switched = 0
    for det, p in zip(dets, probs):
        new = int(p.argmax())
        cur = det["category_id"]
        d = dict(det)
        if (
            new != cur
            and det["score"] >= apply_above
            and p[new] >= tau
            and (p[new] - p[cur]) >= margin
        ):
            d["category_id"] = new
            switched += 1
        out.append(d)
    return out, switched


def apply_blend(dets, probs, w):
    out = []
    switched = 0
    for det, p in zip(dets, probs):
        c = det["category_id"]
        combined = w * p.copy()
        combined[c] += 1.0 - w
        new = int(combined.argmax())
        d = dict(det)
        if new != c:
            d["category_id"] = new
            switched += 1
        out.append(d)
    return out, switched


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cls", required=True)
    ap.add_argument("--baseline-weights", required=True)
    ap.add_argument("--data-root", default=str(ROOT / "Pest24"))
    ap.add_argument("--val-list", default=str(ROOT / "configs/data/splits/segment_v1/val.txt"))
    ap.add_argument("--img-dir", default=None)
    ap.add_argument("--label-dir", default=None)
    ap.add_argument("--num", type=int, default=3911)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--modes", nargs="+", default=["gate"])
    ap.add_argument("--taus", nargs="+", type=float, default=[0.4, 0.5, 0.6])
    ap.add_argument("--ws", nargs="+", type=float, default=[0.7, 0.85])
    ap.add_argument("--apply-aboves", nargs="+", type=float, default=[0.25],
                    help="只对检测分数 >= 该值的框改类；低分背景框不改（可给多个）")
    ap.add_argument("--margins", nargs="+", type=float, default=[0.0],
                    help="分类器新类概率需比原类高出该幅度才改判（可给多个）")
    ap.add_argument("--out", default=str(ROOT / "results/audit/cascade_results.json"))
    args = ap.parse_args()

    d = Path(args.data_root)
    img_dir = Path(args.img_dir or d / "images")
    label_dir = Path(args.label_dir or d / "labels")

    import yaml

    data = yaml.safe_load(open(ROOT / "configs/data/Pest24.yaml"))
    class_names = data["names"]

    images = build_subset(args.num, args.val_list, img_dir)
    print(f"[info] 验证图 {len(images)} 张")
    gt = build_gt(images, label_dir, class_names)

    # 复用 dets 缓存，避免重复推理
    resolved = Path(args.baseline_weights).expanduser().resolve()
    cache = cache_path(resolved, images, args.imgsz, args.conf, 1, 0.2)
    if cache.exists():
        dets = json.load(open(cache))
        print(f"[cache] {len(dets)} dets <- {cache.name}")
    else:
        from ultralytics import YOLO

        model = YOLO(str(resolved))
        dets = predict_to_coco(model, images, args.imgsz, args.conf, args.batch, args.device)
        json.dump(dets, open(cache, "w"))
        print(f"[det] {len(dets)} dets（已缓存）")

    base_ap, base_pc = coco_eval_full(gt, dets, class_names)
    print(f"\n[baseline] AP={base_ap['all']:.4f}  AP50={base_ap['AP50']:.4f}  AP_S={base_ap['small']:.4f}")

    device = f"cuda:{args.device}" if args.device != "cpu" else "cpu"
    model, size, pad, hold_acc = load_classifier(args.cls, device)
    print(f"[cls] 裁剪 {size}px pad={pad} 留出准确率={hold_acc:.4f}")

    probs = classify_dets(model, size, pad, dets, images, device)
    np.save(Path(args.out).with_suffix(".probs.npy"), probs)
    crop_acc = float(
        np.mean([probs[i].argmax() == dets[i]["category_id"] for i in range(len(dets))])
    )
    print(f"[cls] 在检测框上与检测器类别一致率 {crop_acc:.4f}")

    results = {
        "baseline": {"AP": base_ap["all"], "AP50": base_ap["AP50"], "AP_S": base_ap["small"], "per_class": base_pc},
        "cls_hold_acc": hold_acc,
        "cls_agree_with_detector": crop_acc,
        "variants": {},
    }

    grids = []
    for mode in args.modes:
        if mode == "gate":
            for a in args.apply_aboves:
                for m in args.margins:
                    for tau in args.taus:
                        grids.append(("gate", a, m, tau))
        else:
            for w in args.ws:
                grids.append(("blend", None, None, w))
    for mode, apply_above, margin, value in grids:
        if True:
            if mode == "gate":
                new_dets, switched = apply_gate(dets, probs, value, apply_above, margin)
                tag = f"gate_tau{value}_above{apply_above}_m{margin}"
            else:
                new_dets, switched = apply_blend(dets, probs, value)
                tag = f"blend_w{value}"
            ap_res, pc = coco_eval_full(gt, new_dets, class_names)
            d_ap = ap_res["all"] - base_ap["all"]
            d_50 = ap_res["AP50"] - base_ap["AP50"]
            results["variants"][tag] = {
                "AP": ap_res["all"],
                "AP50": ap_res["AP50"],
                "AP_S": ap_res["small"],
                "dAP": d_ap,
                "dAP50": d_50,
                "switched": switched,
                "switch_ratio": switched / max(1, len(dets)),
                "per_class": pc,
            }
            print(
                f"[{tag}] 改类 {switched} ({100 * switched / max(1, len(dets)):.2f}%)  "
                f"AP={ap_res['all']:.4f} (Δ{d_ap:+.4f})  AP50={ap_res['AP50']:.4f} (Δ{d_50:+.4f})"
            )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\n[done] {out}")


if __name__ == "__main__":
    main()