"""
C3k2_KW_RIMSC 模块 - 融合 RIMSCConv_KW 的增强版
基于论文 "YOLOv11n-KL: A Lightweight Tomato Pest and Disease Detection Model"
和 "CRRE-YOLO: An Enhanced YOLOv11 Model with Efficient Local Attention and Multiscale Convolution"
实现融合 RIMSCConv_KW 多尺度动态卷积的 C3k2_KW 模块
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple, List, Dict


# ==================== Conv_KW 模块 ====================

class Conv_KW(nn.Module):
    """
    Accelerated Conv_KW
    - Attention cache (per-forward)
    - Single einsum path
    - Grouped conv fusion
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        padding=None,
        dilation=1,
        groups=1,
        bias=True,
        warehouse_size=4,
        reduction=4,
        temperature=1.0,
        use_bn_in_attention=False,
    ):
        super().__init__()

        if padding is None:
            padding = kernel_size // 2

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.warehouse_size = warehouse_size
        self.temperature = temperature

        assert in_channels % groups == 0
        assert out_channels % groups == 0

        # -------- Kernel Warehouse --------
        self.weight_warehouse = nn.Parameter(
            torch.empty(
                warehouse_size,
                out_channels,
                in_channels // groups,
                kernel_size,
                kernel_size,
            )
        )

        if bias:
            self.bias_warehouse = nn.Parameter(
                torch.empty(warehouse_size, out_channels)
            )
        else:
            self.register_parameter("bias_warehouse", None)

        # -------- Attention --------
        reduced = max(1, in_channels // reduction)
        self.fc1 = nn.Linear(in_channels, reduced)
        self.fc2 = nn.Linear(reduced, warehouse_size)
        self.bn = nn.BatchNorm1d(reduced) if use_bn_in_attention else None

        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight_warehouse, a=math.sqrt(5))
        nn.init.normal_(self.fc1.weight, 0, 0.01)
        nn.init.normal_(self.fc2.weight, 0, 0.01)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)

        if self.bias_warehouse is not None:
            fan_in = (
                self.in_channels // self.groups
                * self.kernel_size
                * self.kernel_size
            )
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias_warehouse, -bound, bound)

    # -------- Attention (cached) --------
    def _get_alpha(self, x):
        if hasattr(x, "_kw_alpha"):
            return x._kw_alpha

        z = F.adaptive_avg_pool2d(x, 1).flatten(1)
        a = self.fc1(z)
        if self.bn is not None:
            a = self.bn(a)
        a = self.fc2(a)
        a = F.softmax(a / self.temperature, dim=-1)

        x._kw_alpha = a
        return a

    def forward(self, x):
        B, C, H, W = x.shape
        alpha = self._get_alpha(x)  # [B, N]

        # -------- Dynamic weights --------
        # [B, Cout, Cin/g, K, K]
        weight = torch.einsum(
            "bn,nocij->bocij", alpha, self.weight_warehouse
        )

        weight = weight.reshape(
            B * self.out_channels,
            self.in_channels // self.groups,
            self.kernel_size,
            self.kernel_size,
        )

        if self.bias_warehouse is not None:
            bias = torch.einsum("bn,nc->bc", alpha, self.bias_warehouse).reshape(-1)
        else:
            bias = None

        x = x.reshape(1, B * C, H, W)

        out = F.conv2d(
            x,
            weight,
            bias=bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=B * self.groups,
        )

        return out.reshape(B, self.out_channels, out.shape[-2], out.shape[-1])

# ==================== RIMSCConv_KW 模块 ====================
class RIMSCConv_KW(nn.Module):
    """
    Accelerated RIMSCConv_KW
    - Training: small kernels only (fast-path)
    - Inference: full multi-kernel path
    """

    def __init__(
        self,
        c,
        kernels=(3, 5, 7, 11, 15, 17),
        reduction=4,
        act=True,
    ):
        super().__init__()
        self.c = c
        self.kernels_full = kernels
        self.kernels_train = [k for k in kernels if k <= 9]  # ⭐ 训练态限制
        self.use_act = act

        hidden = max(c // reduction, 8)

        # attention
        self.attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, len(kernels), 1, bias=True),
        )

        # depthwise conv bank
        self.dw_convs = nn.ModuleDict()
        for k in kernels:
            self.dw_convs[str(k)] = nn.Conv2d(
                c, c, k, padding=k // 2, groups=c, bias=False
            )

        self.pw = nn.Conv2d(c, c, 1, bias=False)
        self.bn = nn.BatchNorm2d(c)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    # --------------------------------------------------
    # training fast-path
    # --------------------------------------------------
    def _forward_fast(self, x):
        feats = []
        for k in self.kernels_train:
            feats.append(self.dw_convs[str(k)](x))

        # simple average (no softmax, no large-kernel cost)
        out = torch.stack(feats, dim=0).mean(0)
        out = self.pw(out)
        out = self.bn(out)
        return self.act(out)

    # --------------------------------------------------
    # inference full-path
    # --------------------------------------------------
    def _forward_full(self, x):
        w = self.attn(x).flatten(1)
        w = F.softmax(w, dim=1)

        out = 0
        for i, k in enumerate(self.kernels_full):
            out = out + w[:, i].view(-1, 1, 1, 1) * self.dw_convs[str(k)](x)

        out = self.pw(out)
        out = self.bn(out)
        return self.act(out)

    def forward(self, x):
        if self.training:
            return self._forward_fast(x)
        else:
            return self._forward_full(x)


# ==================== Bottleneck_RIMSC_KW ====================
class Bottleneck_RIMSC_KW(nn.Module):
    def __init__(self, c1, c2, shortcut=True, expansion=0.5):
        super().__init__()
        hidden = int(c2 * expansion)

        self.cv1 = nn.Conv2d(c1, hidden, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden)

        self.rimsc = RIMSCConv_KW(hidden)

        self.cv2 = nn.Conv2d(hidden, c2, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c2)

        self.act = nn.SiLU(inplace=True)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        y = self.act(self.bn1(self.cv1(x)))
        y = self.rimsc(y)
        y = self.bn2(self.cv2(y))
        if self.add:
            y = y + x
        return self.act(y)


# ==================== C3k2_RIMSC_KW ====================
class C3k2_RIMSC_KW(nn.Module):
    """
    Accelerated C3k2_RIMSC_KW
    Compatible with YOLOv11 YAML
    """

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        super().__init__()
        hidden = int(c2 * e)

        self.cv1 = nn.Conv2d(c1, hidden, 1, bias=False)
        self.cv2 = nn.Conv2d(c1, hidden, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden)
        self.bn2 = nn.BatchNorm2d(hidden)

        self.m = nn.Sequential(
            *[
                Bottleneck_RIMSC_KW(hidden, hidden, shortcut)
                for _ in range(n)
            ]
        )

        self.cv3 = nn.Conv2d(hidden * 2, c2, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(c2)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        y1 = self.m(self.act(self.bn1(self.cv1(x))))
        y2 = self.act(self.bn2(self.cv2(x)))
        return self.act(self.bn3(self.cv3(torch.cat((y1, y2), dim=1))))
