"""实测推理延迟：FLOPs 不等于速度，尤其深度可分离卷积与高分辨率特征图。

用法: python tools/audit/latency.py <weights.pt> [--iters 50] [--warmup 10] [--imgsz 640]
"""

import argparse
import time
import warnings

import torch

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--batch", type=int, default=1)
    a = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(a.weights).model
    device = torch.device(f"cuda:{a.device}" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    x = torch.rand(a.batch, 3, a.imgsz, a.imgsz, device=device)

    with torch.no_grad():
        for _ in range(a.warmup):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(a.iters):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / a.iters

    mem = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0
    print("%-46s batch=%d  %.2f ms/批  %.2f ms/张  峰值 %.0f MiB"
          % (a.weights.split("visdrone/")[-1].split("/")[0], a.batch, dt * 1000, dt * 1000 / a.batch, mem))


if __name__ == "__main__":
    main()
