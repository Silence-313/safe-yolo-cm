"""参数对照用的空分支：加参数但不改功能、不破坏权重继承。

## 用途

SBFE 比基线多 0.67M 参数，且继承了 75.1% 的 COCO 权重（GSF4 系列只有 49.5%）。
要判断 SBFE 的 +0.0035 是"结构有效"还是"参数更多"，需要一个**只加参数、其余不变**的对照。

本模块用零初始化残差分支实现：
    y = x + branch(x)
末层零初始化 ⇒ 训练开始时严格恒等，网络行为与基线完全一致；
参数确实存在（参与优化），但不改变初始函数。
"""

import torch.nn as nn

from ultralytics.nn.modules.conv import Conv


class NullBranch(nn.Module):
    """零初始化的残差卷积分支，输出与输入同通道。"""

    def __init__(self, channels, hidden=None):
        super().__init__()
        hidden = hidden or channels
        self.out_channels = channels
        self.branch = nn.Sequential(
            Conv(channels, hidden, 3),
            Conv(hidden, channels, 1),
        )
        last = self.branch[-1].conv
        nn.init.zeros_(last.weight)
        if last.bias is not None:
            nn.init.zeros_(last.bias)

    def forward(self, x):
        return x + self.branch(x)
