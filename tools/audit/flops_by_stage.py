"""按阶段统计 GFLOPs 与参数量（hook 方式，使用真实特征图尺寸）。

Ultralytics 的 get_flops 只给总数；get_flops(layer,...) 会强制用 640x640 输入，
对小特征图完全失真。本脚本 hook 所有 Conv2d/Linear，用运行时真实 shape 统计。

用法: python tools/audit/flops_by_stage.py <config.yaml 或 weights.pt> [--imgsz 640] [--nc 10]
"""
import argparse, warnings
from collections import defaultdict
import torch, torch.nn as nn

warnings.filterwarnings("ignore")


def count(model, imgsz=640):
    stats = defaultdict(lambda: {"flops": 0, "params": 0})
    owner = {}

    # 每个参数归属到最外层的有名字的模块（model.model[i]）
    for i, layer in enumerate(model.model):
        for name, mod in layer.named_modules():
            owner[id(mod)] = i

    def conv_hook(mod, inp, out):
        i = owner.get(id(mod), -1)
        flops = out.numel() * mod.in_channels // mod.groups * mod.kernel_size[0] * mod.kernel_size[1]
        stats[i]["flops"] += flops
        stats[i]["params"] += sum(p.numel() for p in mod.parameters())

    def lin_hook(mod, inp, out):
        i = owner.get(id(mod), -1)
        stats[i]["flops"] += out.numel() * mod.in_features
        stats[i]["params"] += sum(p.numel() for p in mod.parameters())

    hs = []
    for mod in model.modules():
        if isinstance(mod, nn.Conv2d):
            hs.append(mod.register_forward_hook(conv_hook))
        elif isinstance(mod, nn.Linear):
            hs.append(mod.register_forward_hook(lin_hook))
    with torch.no_grad():
        model(torch.zeros(1, 3, imgsz, imgsz))
    for h in hs:
        h.remove()
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--nc", type=int, default=10)
    a = ap.parse_args()

    if a.model.endswith(".pt"):
        from ultralytics import YOLO
        model = YOLO(a.model).model.eval()
    else:
        from ultralytics.nn.tasks import DetectionModel
        model = DetectionModel(a.model, nc=a.nc, verbose=False).eval()

    st = count(model, a.imgsz)
    # Ultralytics 的 "GFLOPs" 是 MACs x 2，这里对齐该口径
    for v in st.values():
        v["flops"] *= 2
    tot_f = sum(v["flops"] for v in st.values())
    tot_p = sum(v["params"] for v in st.values())
    print("%s  总计 %.2f GF, %.3f M params" % (a.model, tot_f / 1e9, tot_p / 1e6))
    print("%4s %-16s %10s %8s %7s" % ("idx", "layer", "GFLOPs", "%占比", "params"))
    for i in sorted(st):
        v = st[i]
        if v["flops"] / 1e9 < 0.05:
            continue
        print("%4d %-16s %10.3f %7.1f%% %8.3fM" % (
            i, type(model.model[i]).__name__, v["flops"] / 1e9,
            100 * v["flops"] / tot_f, v["params"] / 1e6))


if __name__ == "__main__":
    main()
