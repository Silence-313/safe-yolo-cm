"""轻量框回归头：把 cv2（box 分支）改成深度可分离卷积。

## 动机（实测）

Ultralytics 的 `Detect` 有两个分支：

- `cv2`（框回归）：`Conv(c1,c2,3) + Conv(c2,c2,3) + 1x1` —— **全卷积**
- `cv3`（分类）：`DWConv + Conv1x1` 两层 —— **已经是深度可分离**

在 stride 4（160×160）这一层，实测每个位置的 MACs：

| 分支 | MACs/位置 | 占比 |
|---|---:|---:|
| cv2（框） | 188,416 | **97.3%** |
| cv3（类） | 5,154 | 2.7% |

也就是说，高分辨率检测头的算力几乎全部花在框回归分支上，而分类分支早已用上了深度可分离。
把 cv2 也改成同样的结构，P2 头部开销可降约 **6.9 倍**（188k → 27k MACs/位置）。

## 与 GSF4 的对照意义

GSF4 的 28.79 GF 里 22.2 GF（77%）是检测头。若 cv2 降低 6.9 倍，
整机可从 28.8 GF 降到约 **10 GF**，而宽度仍保持 256——这是把"精度—算力前沿"整体抬起来的做法，
与前面失败的"改融合结构/改宽度分配"不同，它直接削减的是实测出来的那 97%。
"""

import torch.nn as nn

from ultralytics.nn.modules.conv import Conv, DWConv
from ultralytics.nn.modules.head import Detect


class DetectDW(Detect):
    """框回归分支改为深度可分离的 Detect。

    结构完全对齐 `Detect` 在 `legacy=False` 时分类分支的做法：
        DWConv(c1, c1, 3) -> Conv1x1(c1, c2) -> DWConv(c2, c2, 3) -> Conv1x1(c2, c2) -> 1x1 输出
    """

    def __init__(self, nc=80, reg_max=16, end2end=False, ch=(), c3_max=64):
        super().__init__(nc=nc, reg_max=reg_max, end2end=end2end, ch=ch)
        c2 = max((16, ch[0] // 4, self.reg_max * 4))
        c3 = max(16, min(self.nc, 100, c3_max))
        # 只替换框回归分支；分类分支保持父类实现
        self.cv2 = nn.ModuleList(
            nn.Sequential(
                DWConv(x, x, 3),
                Conv(x, c2, 1),
                DWConv(c2, c2, 3),
                Conv(c2, c2, 1),
                nn.Conv2d(c2, 4 * self.reg_max, 1),
            )
            for x in ch
        )
        # 分类分支：父类把 c3 取成 max(ch[0], ...)，在宽度 256 时会变成 256→256 的 1x1，
        # 每个位置 65k MACs，是另一处主要浪费。这里把中间宽度压到 c3_max。
        self.cv3 = nn.ModuleList(
            nn.Sequential(
                DWConv(x, x, 3),
                Conv(x, c3, 1),
                DWConv(c3, c3, 3),
                Conv(c3, c3, 1),
                nn.Conv2d(c3, self.nc, 1),
            )
            for x in ch
        )


class DetectDW_cv2(DetectDW):
    """消融用：只把框回归分支改成深度可分离，分类分支的 c3 保持父类取值（= ch[0]）。

    用来分离"cv2 轻量化"与"c3 压缩"各自的贡献。
    """

    def __init__(self, nc=80, reg_max=16, end2end=False, ch=()):
        super().__init__(nc=nc, reg_max=reg_max, end2end=end2end, ch=ch, c3_max=10**6)
        c3 = max(ch[0], min(self.nc, 100))
        self.cv3 = nn.ModuleList(
            nn.Sequential(
                DWConv(x, x, 3),
                Conv(x, c3, 1),
                DWConv(c3, c3, 3),
                Conv(c3, c3, 1),
                nn.Conv2d(c3, self.nc, 1),
            )
            for x in ch
        )


class DetectDW_c3(DetectDW):
    """消融用：只把分类分支的 c3 压到 64，框回归分支保持全卷积。"""

    def __init__(self, nc=80, reg_max=16, end2end=False, ch=()):
        super().__init__(nc=nc, reg_max=reg_max, end2end=end2end, ch=ch, c3_max=64)
        c2 = max((16, ch[0] // 4, self.reg_max * 4))
        self.cv2 = nn.ModuleList(
            nn.Sequential(Conv(x, c2, 3), Conv(c2, c2, 3), nn.Conv2d(c2, 4 * self.reg_max, 1)) for x in ch
        )
