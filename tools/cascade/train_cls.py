"""在原生分辨率裁剪上训练 24 类物种分类器（ResNet18，ImageNet 预训练）。

为什么需要它
------------
对基线的误差拆解显示：GT 的 98.2% 已被某个检测框覆盖（漏检仅 1.8%），
但其中 8.2% 被判成了错误的类别，且集中在近缘种之间
（Rice Stemfly <-> rice leafhopper 等）。
检测器在 640 缩放下看到的目标中位仅约 25px，难以分辨物种；
把目标按原图分辨率裁出来单独分类，可以在不新增检测框的前提下修正类别。

数据划分
--------
训练集按**图像**切 90/10：90% 训练分类器，10% 留作早停与超参选择。
val/test 完全不参与——最终指标是检测 AP，在官方 GT 上评测。
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crops import crop_box, read_yolo_label, resolve_split  # noqa: E402


class CropDataset(Dataset):
    """每个样本 = 一个 GT 框在原生分辨率上的裁剪。"""

    def __init__(self, items, img_dir, label_dir, size, train, pad):
        self.items = items  # list[(stem, box, cls)]
        self.img_dir = Path(img_dir)
        self.label_dir = Path(label_dir)
        self.size = size
        self.train = train
        self.pad = pad

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        stem, box, cls = self.items[index]
        image = Image.open(self.img_dir / f"{stem}.jpg").convert("RGB")
        crop = crop_box(image, box, pad=self.pad, size=self.size)
        if self.train:
            if random.random() < 0.5:
                crop = crop.transpose(Image.FLIP_LEFT_RIGHT)
            # 轻微颜色扰动：不同光照条件下的成像差异比形状差异更大
            if random.random() < 0.5:
                from PIL import ImageEnhance

                crop = ImageEnhance.Brightness(crop).enhance(random.uniform(0.8, 1.2))
                crop = ImageEnhance.Contrast(crop).enhance(random.uniform(0.8, 1.2))
                crop = ImageEnhance.Color(crop).enhance(random.uniform(0.8, 1.2))
        arr = np.asarray(crop, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], np.float32)
        std = np.array([0.229, 0.224, 0.225], np.float32)
        arr = (arr - mean) / std
        return torch.from_numpy(arr.transpose(2, 0, 1)), int(cls)


def _iou_xyxy(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def build_items_from_dets(images, label_dir, weights, conf, imgsz, batch, device, min_side=2.0):
    """用检测器自己给出的框做裁剪、用 GT 的类别做标签。

    动机：分类器若在 GT 框上训练、却作用在检测框上，会存在分布错配——
    检测框可能偏移、可能含背景，而 GT 框永远居中且干净。
    用「检测框 + GT 类别」训练，可让训练与推理的输入分布一致。
    """
    from ultralytics import YOLO

    model = YOLO(str(weights))
    items = []
    n_matched = 0
    for i in range(0, len(images), batch):
        chunk = [str(p) for p in images[i : i + batch]]
        results = model.predict(chunk, imgsz=imgsz, conf=conf, max_det=300, device=device, verbose=False)
        for path, r in zip(images[i : i + batch], results):
            with Image.open(path) as im:
                W, H = im.size
            boxes, classes = read_yolo_label(Path(label_dir) / f"{path.stem}.txt", W, H)
            # read_yolo_label 已返回 xyxy 像素框
            gt_boxes = [tuple(map(float, b)) for b in boxes]
            b = r.boxes
            if b is None or len(b) == 0:
                continue
            xyxy = b.xyxy.cpu().numpy()
            confs = b.conf.cpu().numpy()
            used = set()
            for box, _ in zip(xyxy, confs):
                box = tuple(map(float, box))
                if min(box[2] - box[0], box[3] - box[1]) < min_side:
                    continue
                best_i, best_iou = -1, 0.5
                for j, g in enumerate(gt_boxes):
                    if j in used:
                        continue
                    v = _iou_xyxy(box, g)
                    if v >= best_iou:
                        best_i, best_iou = j, v
                if best_i >= 0:
                    used.add(best_i)
                    items.append((path.stem, box, int(classes[best_i])))
                    n_matched += 1
    print(f"[info] 检测框-标注匹配 {n_matched} 个（IoU>=0.5）")
    return items


def build_items(images, label_dir, min_side=2.0):
    items = []
    for p in images:
        with Image.open(p) as im:
            W, H = im.size
        boxes, classes = read_yolo_label(Path(label_dir) / f"{p.stem}.txt", W, H)
        for b, c in zip(boxes, classes):
            if min(b[2] - b[0], b[3] - b[1]) < min_side:
                continue
            items.append((p.stem, b, int(c)))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(ROOT / "Pest24"))
    ap.add_argument("--train-list", default=str(ROOT / "configs/data/splits/segment_v1/train.txt"))
    ap.add_argument("--img-dir", default=None)
    ap.add_argument("--label-dir", default=None)
    ap.add_argument("--out", required=True, help="输出 .pt 分类器权重")
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--pad", type=float, default=0.25)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="0")
    ap.add_argument("--num-classes", type=int, default=24)
    ap.add_argument("--holdout", type=float, default=0.1, help="按图像留出的比例")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--boxes-from-dets", default=None,
                    help="用该检测权重的框建样本（类别仍取 GT），消除训练/推理的分布错配")
    ap.add_argument("--det-conf", type=float, default=0.25)
    ap.add_argument("--det-imgsz", type=int, default=640)
    args = ap.parse_args()

    from torchvision.models import ResNet18_Weights, resnet18

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    d = Path(args.data_root)
    img_dir = Path(args.img_dir or d / "images")
    label_dir = Path(args.label_dir or d / "labels")
    images = resolve_split(Path(args.train_list), img_dir)
    images = [p for p in images if p.exists()]

    # 按图像切分，避免同一张图的框同时出现在训练与留出集
    rng = random.Random(args.seed)
    rng.shuffle(images)
    n_hold = max(1, int(len(images) * args.holdout))
    hold_imgs, train_imgs = images[:n_hold], images[n_hold:]

    print(f"[info] 训练图 {len(train_imgs)}，留出图 {len(hold_imgs)}")
    if args.boxes_from_dets:
        print(f"[info] 用检测框建样本: {args.boxes_from_dets}")
        train_items = build_items_from_dets(
            train_imgs, label_dir, args.boxes_from_dets, args.det_conf,
            args.det_imgsz, args.batch, args.device,
        )
        hold_items = build_items_from_dets(
            hold_imgs, label_dir, args.boxes_from_dets, args.det_conf,
            args.det_imgsz, args.batch, args.device,
        )
    else:
        train_items = build_items(train_imgs, label_dir)
        hold_items = build_items(hold_imgs, label_dir)
    print(f"[info] 裁剪样本：训练 {len(train_items)}，留出 {len(hold_items)}")

    counts = np.bincount([c for _, _, c in train_items], minlength=args.num_classes)
    print("[info] 类别分布 min/max:", int(counts.min()), int(counts.max()))

    train_ds = CropDataset(train_items, img_dir, label_dir, args.size, True, args.pad)
    hold_ds = CropDataset(hold_items, img_dir, label_dir, args.size, False, args.pad)
    train_dl = DataLoader(
        train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
        pin_memory=True, drop_last=True, persistent_workers=args.workers > 0,
    )
    hold_dl = DataLoader(hold_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers)

    device = f"cuda:{args.device}" if args.device not in ("cpu",) else "cpu"
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, args.num_classes)
    model.to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = max(1, len(train_dl) * args.epochs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.2)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    best_acc = -1.0
    best_state = None
    history = []
    for epoch in range(args.epochs):
        model.train()
        total = correct = 0
        running = 0.0
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            sched.step()
            running += loss.item() * y.numel()
            correct += (logits.argmax(1) == y).sum().item()
            total += y.numel()
        tr_loss, tr_acc = running / max(1, total), correct / max(1, total)

        model.eval()
        v_total = v_correct = 0
        with torch.no_grad():
            for x, y in hold_dl:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                pred = model(x).argmax(1)
                v_correct += (pred == y).sum().item()
                v_total += y.numel()
        v_acc = v_correct / max(1, v_total)
        history.append({"epoch": epoch + 1, "train_loss": tr_loss, "train_acc": tr_acc, "hold_acc": v_acc})
        print(f"[ep {epoch + 1}/{args.epochs}] loss={tr_loss:.4f} train_acc={tr_acc:.4f} hold_acc={v_acc:.4f}")
        if v_acc > best_acc:
            best_acc = v_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "num_classes": args.num_classes,
            "size": args.size,
            "pad": args.pad,
            "hold_acc": best_acc,
            "history": history,
            "arch": "resnet18",
        },
        out,
    )
    print(f"[done] 最佳留出准确率 {best_acc:.4f} -> {out}")


if __name__ == "__main__":
    main()