"""恒等初始化的残差注意力（诊断版修正）。

背景：先前 10 个注意力臂在 VisDrone 上全部掉约 0.014 AP，实测查明：

1. 这些模块初始化时**不是恒等映射**——sigmoid 门控的 bias 零初始化给出 0.5，
   实测输出/输入幅值比从 0.036（SDMDA_S）到 1.00 不等；
2. 但训练后这个初始损伤被完全抹平（差距 30 倍，最终 AP 却只差 0.0017）；
3. 真正的问题在训练后：门控塌缩成**近似常数**（跨图像 std 仅 0.0004~0.02），
   均值卡在 0.5 附近。常数缩放等价于对 Detect 输入做仿射变换，可被 Detect
   自身权重吸收——收益为零，却仍要付 4 层额外模块的优化代价。

因此本文件的模块做两件事：

1. **严格恒等初始化**：`gate = 2 * sigmoid(g)`，末层零初始化 → g=0 → gate=1.0，
   网络在 step 0 与基线完全一致，且梯度为 0.5（不是 0，避免残差门控常见的
   "α=0 导致支路拿不到梯度"陷阱）。
2. **非饱和形式**：2*sigmoid 在原点附近斜率 0.5、无饱和，不易在一开始就退化成常数。

配合"只插 P3 一处"（而非原先的 4 处），把深度代价压到 1/4。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResSEGate(nn.Module):
    """通道注意力的恒等初始化残差版。

    gate = 2 * sigmoid(fc2(silu(fc1(gap(x)))))
    末层零初始化 → 初始 gate ≡ 1，输出严格等于输入。
    """

    def __init__(self, channels, reduction=16):
        super().__init__()
        self.out_channels = channels
        hidden = max(channels // reduction, 8)
        self.fc1 = nn.Conv2d(channels, hidden, 1, bias=True)
        self.act = nn.SiLU(inplace=True)
        self.fc2 = nn.Conv2d(hidden, channels, 1, bias=True)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        self.gate_scale = 2.0

    def forward(self, x):
        g = self.fc1(F.adaptive_avg_pool2d(x, 1))
        g = self.fc2(self.act(g))
        return x * (self.gate_scale * torch.sigmoid(g))


class ResDualGate(nn.Module):
    """通道 + 空间双分支的恒等初始化残差版（SD-MDA 的"共享决策"简化形态）。

    两个分支各自输出一个以 0 为中心的门控扰动，合并后再 2*sigmoid，
    因此初始时两条支路同时为 1，输出严格等于输入。

    gate_c: 通道门控（GAP → MLP，末层零初始化）
    gate_s: 空间门控（7×7 深度卷积，零初始化）
    融合权重 omega 由可学习标量决定，初始 0.5（两条支路此刻都 ≡ 1，故不影响恒等性）。
    """

    def __init__(self, channels, reduction=16, spatial_kernel=7):
        super().__init__()
        self.out_channels = channels
        hidden = max(channels // reduction, 8)
        self.fc1 = nn.Conv2d(channels, hidden, 1, bias=True)
        self.act = nn.SiLU(inplace=True)
        self.fc_c = nn.Conv2d(hidden, channels, 1, bias=True)
        self.conv_s = nn.Conv2d(1, 1, spatial_kernel, padding=spatial_kernel // 2, bias=True)
        for layer in (self.fc_c, self.conv_s):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.omega = nn.Parameter(torch.zeros(1))
        self.gate_scale = 2.0

    def forward(self, x):
        g = self.fc_c(self.act(self.fc1(F.adaptive_avg_pool2d(x, 1))))
        s = self.conv_s(x.mean(1, keepdim=True))
        w = torch.sigmoid(self.omega)
        return x * (self.gate_scale * torch.sigmoid(w * g + (1.0 - w) * s))