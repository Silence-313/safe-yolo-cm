"""可学习的 P2 分支注入：让模型自己决定要不要用高分辨率尺度。

## 动机（来自三个数据集的实测）

- VisDrone（<16px 占 56%）：加 P2 分支 **+0.0118**
- AI-TOD（<16px 占 78%）：加 P2 分支 **+0.0090**
- UAVDT（<16px 占 48%）：加 P2 分支 **−0.0122（显著有害）**

也就是说，同一个结构在不同数据上一个赚一个赔。硬编码"总是加 P2"会在 UAVDT 这类
中等目标占近半的数据集上净亏。

## 设计

把 P2 分支做成**零初始化的残差注入**：

    P2' = up_proj(P2_backbone) + alpha * refine(proj(up(P3) ⊕ P2_backbone))

`alpha` 初始化为 0，因此：

1. 训练开始时，P2' 只由骨干 P2 线性投影得到，**不含上采样的 P3 噪声**；
2. 如果数据需要高分辨率上下文（VisDrone / AI-TOD），梯度会把 alpha 推大；
3. 如果不需要（UAVDT），alpha 保持在 0 附近，模型自动退回"只有骨干 P2"的形态，
   不会像现在这样硬吃一个有害分支。

与之前失败的注意力门控不同，这里的门控作用于**跨尺度的一条支路**，
而且是标量、零初始化、不经过 sigmoid（无饱和、无塌缩到 0.5 的问题）。
"""

import torch
import torch.nn as nn


def _conv(cin, cout, k):
    """本地实现的 Conv-BN-SiLU，避免与 ultralytics 的导入形成环。"""
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, 1, k // 2, bias=False),
        nn.BatchNorm2d(cout),
        nn.SiLU(inplace=True),
    )


class ResP2Gate(nn.Module):
    """输入 [fused, p2]，输出 64 通道的 P2 尺度特征。

    Args:
        c_fused: 融合支路通道数（up(P3) 与骨干 P2 拼接后的通道数）
        c_p2:    骨干 P2 通道数
        c_out:   输出通道数（给 Detect 用）
    """

    def __init__(self, c_fused, c_p2=32, c_out=64):
        super().__init__()
        self.out_channels = c_out
        # 骨干 P2 的线性投影（决定 alpha=0 时的初始形态）
        self.up_proj = _conv(c_p2, c_out, 1)
        # 可学习的跨尺度修正支路
        self.proj = _conv(c_fused, c_out, 1)
        self.refine = _conv(c_out, c_out, 3)
        # 零初始化的标量门：初始时刻该支路贡献为 0
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        fused, p2 = x[0], x[1]
        base = self.up_proj(p2)
        return base + self.alpha * self.refine(self.proj(fused))
