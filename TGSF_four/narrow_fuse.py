"""窄带解耦融合（Narrow-band Decoupled Fusion, NDF）。

## 为什么需要它

对 GSF4 做逐层 FLOPs 统计发现：它 28.8 GF 里有 **77.2%（22.2 GF）花在 Detect 头上**，
融合模块本身只占 2.5%。根因是融合把 P2/P3/P4/P5 四个尺度**统一投影到 256 通道**，
而检测头的开销 ∝ H × W × C²：

    P2 (160x160, 256ch) 的头部开销是 P2 (160x160, 64ch) 的 16 倍。

标准 YOLO 本来就是逐级递减（64/128/256），多尺度融合把这个好性质破坏了。
所以"加 P2 尺度必然 4.5 倍开销"是个实现假象，不是原理必然。

## 设计

把"跨尺度信息交换"和"检测头宽度"解耦：

1. 每个尺度先用 1x1 侧向卷积投影到**窄带** B（默认 32 通道）；
2. 在窄带上做跨尺度门控聚合（自身 + 相邻尺度上/下采样）；
3. 再投影到**各自的检测宽度** d_i（默认沿用 YOLO 逐级递减的 64/128/256/256）。

跨尺度信息只经过低维载体传输，因此高分辨率尺度的检测头不必背着宽通道。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class NarrowBandFuse(nn.Module):
    """窄带跨尺度融合，输出各尺度独立的检测宽度。

    Args:
        in_channels: 各尺度输入通道，按分辨率从高到低（P2..P5）。
        band: 跨尺度交换用的窄带宽度。
        out_widths: 各尺度输出宽度；长度须与 in_channels 一致。
    """

    def __init__(self, in_channels, band=32, out_widths=None, alpha=0.25, epsilon=1e-4):
        super().__init__()
        n = len(in_channels)
        assert n >= 2, "NarrowBandFuse 至少需要 2 个尺度"
        out_widths = out_widths or in_channels
        assert len(out_widths) == n, f"out_widths 长度为 {len(out_widths)}，需要 {n}"

        self.n_scales = n
        self.band = band
        self.out_channels = list(out_widths)
        self.alpha = alpha
        self.epsilon = epsilon

        # 1) 侧向投影到窄带
        self.lat = nn.ModuleList(
            nn.Conv2d(c, band, 1, bias=False) if c != band else nn.Identity() for c in in_channels
        )
        # 窄带上的归一化，避免各尺度幅值差异主导加权和
        self.bn = nn.ModuleList(nn.BatchNorm2d(band) for _ in range(n))
        # 2) 可学习的跨尺度门控权重（ReLU 后归一化，与 GSF 一致）
        self.w = nn.Parameter(torch.ones(n))
        # 3) 投影到各尺度的检测宽度
        self.proj = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(band, ow, 1, bias=False),
                nn.BatchNorm2d(ow),
                nn.SiLU(inplace=True),
            )
            for ow in out_widths
        )

    def forward(self, features):
        proj = [bn(lat(f)) for lat, bn, f in zip(self.lat, self.bn, features)]

        g = F.relu(self.w)
        weights = g / (g.sum() + self.epsilon)

        fused = []
        for i, feat in enumerate(proj):
            size = feat.shape[-2:]
            acc = weights[i] * feat
            if i - 1 >= 0:
                acc = acc + weights[i - 1] * F.adaptive_avg_pool2d(proj[i - 1], output_size=size)
            if i + 1 < self.n_scales:
                acc = acc + weights[i + 1] * F.interpolate(proj[i + 1], size=size, mode="nearest")
            # 残差保留本尺度信息
            acc = (1 - self.alpha) * acc + self.alpha * feat
            fused.append(self.proj[i](acc))
        return fused
