"""裁剪工具：从原图按检测框/标注框裁出目标，供分类器使用。

关键点：裁剪在**原图原生分辨率**（800×600）上进行，而不是检测器看到的 640 缩放图。
这样分类器比检测器多拿到约 1.25 倍线性分辨率，同时可以控制上下文padding。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def crop_box(image: Image.Image, box_xyxy, pad: float = 0.25, size: int = 96) -> Image.Image:
    """按 xyxy 像素框裁剪，四周各扩 pad 倍边长，再缩放到 size×size。

    pad>0 时把背景/相邻目标也带进来，有助于利用「体型与周边纹理」判断物种；
    但过大会让目标变小。实测 0.25 在 8-40px 目标上较平衡。
    """
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    w = x2 - x1
    h = y2 - y1
    if w <= 0 or h <= 0:
        w = h = 1.0
    bw = w * pad
    bh = h * pad
    W, H = image.size
    left = max(0, int(round(x1 - bw)))
    top = max(0, int(round(y1 - bh)))
    right = min(W, int(round(x2 + bw)))
    bottom = min(H, int(round(y2 + bh)))
    if right - left < 2 or bottom - top < 2:
        left, top = max(0, int(x1)), max(0, int(y1))
        right, bottom = min(W, max(left + 2, int(x2))), min(H, max(top + 2, int(y2)))
    return image.crop((left, top, right, bottom)).resize((size, size), Image.BICUBIC)


def read_yolo_label(path: Path, width: float, height: float):
    """YOLO txt -> (N,4) xyxy 像素框, (N,) 类别。"""
    boxes, classes = [], []
    if not path.exists():
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.int64)
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        c = int(parts[0])
        cx, cy, bw, bh = map(float, parts[1:5])
        boxes.append(
            [
                (cx - bw / 2) * width,
                (cy - bh / 2) * height,
                (cx + bw / 2) * width,
                (cy + bh / 2) * height,
            ]
        )
        classes.append(c)
    return (
        np.array(boxes, np.float32).reshape(-1, 4),
        np.array(classes, np.int64),
    )


def resolve_split(list_file: Path, img_dir: Path):
    """划分文件里可能是绝对路径，也可能只是文件名。返回图像路径列表。"""
    out = []
    for line in Path(list_file).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        p = Path(line)
        out.append(p if p.suffix else img_dir / f"{p.name}.jpg")
    return out