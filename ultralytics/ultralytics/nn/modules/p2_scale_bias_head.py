import torch
import torch.nn as nn
import torch.nn.functional as F


class P2ScaleBiasHead(nn.Module):
    """
    Dynamic Multi-Scale Feature Fusion Head

    创新点：
    1. P2引导所有尺度（而非只有P3）
    2. 每个尺度有独立的动态权重
    3. 轻量化设计（depthwise卷积）
    """

    def __init__(self, in_channels, hidden_dim=128, epsilon=1e-4):
        super().__init__()

        if not isinstance(in_channels, (list, tuple)) or len(in_channels) != 4:
            raise ValueError(f"Expected 4 input channels, got {len(in_channels)}")

        self.epsilon = epsilon
        self.in_channels = in_channels
        self.hidden_dim = hidden_dim

        # 通道对齐
        self.align = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c, hidden_dim, 1, bias=False),
                nn.BatchNorm2d(hidden_dim),
            ) for c in in_channels
        ])

        # P2的全局特征提取器
        self.p2_global = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(hidden_dim, hidden_dim // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim // 4, hidden_dim, 1),
        )

        # 🔥 关键创新：每个尺度独立的融合权重生成器
        self.weight_gens = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(hidden_dim, hidden_dim // 8, 1),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden_dim // 8, 2, 1),  # 2个权重: [原始特征, P2引导]
                nn.Softmax(dim=1)
            ) for _ in range(4)
        ])

        # 轻量级特征增强模块
        self.refine = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, groups=hidden_dim, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.SiLU(),
                nn.Conv2d(hidden_dim, hidden_dim, 1, bias=False),
                nn.BatchNorm2d(hidden_dim),
            ) for _ in range(4)
        ])

        # 可学习的尺度衰减因子
        self.scale_decay = nn.Parameter(torch.tensor([1.0, 0.8, 0.6, 0.4]))

    def forward(self, x):
        if not isinstance(x, (list, tuple)) or len(x) != 4:
            raise ValueError("Expected 4 feature maps")

        # 通道对齐
        features = [align(f) for align, f in zip(self.align, x)]
        p2, p3, p4, p5 = features

        # 提取P2的全局语义
        p2_global = self.p2_global(p2)  # [B, C, 1, 1]

        # 🔥 对每个尺度动态融合
        outputs = []
        for i, (feat, weight_gen, refine) in enumerate(zip(features, self.weight_gens, self.refine)):
            # 将P2全局特征上采样到当前尺度
            if i > 0:  # P3, P4, P5
                p2_guide = F.interpolate(p2_global, size=feat.shape[-2:], mode='nearest')
                p2_guide = p2_guide.expand_as(feat)  # 广播到空间维度
            else:  # P2自己
                p2_guide = p2_global.expand_as(feat)

            # 计算动态融合权重
            weights = weight_gen(feat)  # [B, 2, 1, 1]
            w_orig = weights[:, 0:1, :, :]  # 原始特征权重
            w_guide = weights[:, 1:2, :, :]  # P2引导权重

            # 应用尺度衰减
            decay = self.scale_decay[i].clamp(0.1, 1.0)
            w_guide = w_guide * decay

            # 加权融合
            fused = w_orig * feat + w_guide * p2_guide

            # 特征增强
            enhanced = refine(fused)
            outputs.append(enhanced)

        return tuple(outputs)
