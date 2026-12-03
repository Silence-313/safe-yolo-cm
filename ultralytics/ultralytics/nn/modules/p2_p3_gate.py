import torch
import torch.nn as nn
import torch.nn.functional as F


class P2toP3ObjGate(nn.Module):
    """
    Dynamic P2→P3 Objectness Gate

    创新点：输入自适应的融合权重（替代固定alpha）
    """

    def __init__(self, c1, hidden=64):
        super().__init__()
        self.c = c1 // 2

        # 特征提取器
        self.p2_conv = nn.Conv2d(self.c, hidden, 1, bias=False)
        self.p3_conv = nn.Conv2d(self.c, hidden, 1, bias=False)

        # 融合模块
        self.fuse = nn.Sequential(
            nn.Conv2d(hidden * 2, hidden * 2, 3, padding=1, groups=hidden * 2, bias=False),
            nn.BatchNorm2d(hidden * 2),
            nn.SiLU(),
            nn.Conv2d(hidden * 2, self.c, 1, bias=False),
            nn.BatchNorm2d(self.c),
        )

        # 🔥 关键创新：动态权重生成器
        self.weight_gen = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # 全局上下文
            nn.Conv2d(self.c, self.c // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.c // 4, 1, 1),
            nn.Sigmoid()  # 输出 [0, 1] 的权重
        )

        # 可学习的基础权重（作为补充）
        self.base_weight = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        p2, p3 = torch.chunk(x, 2, dim=1)

        # 上采样对齐
        if p2.shape[-2:] != p3.shape[-2:]:
            p2 = F.interpolate(p2, size=p3.shape[-2:], mode="nearest")

        # 提取特征
        f2 = self.p2_conv(p2)
        f3 = self.p3_conv(p3)

        # 融合
        fused = self.fuse(torch.cat([f2, f3], dim=1))

        # 🔥 动态计算融合权重
        dynamic_weight = self.weight_gen(p3)  # [B, 1, 1, 1]
        total_weight = (self.base_weight.clamp(0.0, 0.3) * dynamic_weight).clamp(0.0, 0.3)

        return p3 + total_weight * fused
