from ultralytics.nn.modules import Detect
import torch.nn.functional as F


class P2ScaleBiasDetect(Detect):
    """
    P2 Scale Bias Detection Head
    继承自 Detect，但接受来自 P2ScaleBiasHead 的 tuple 输入
    """

    def __init__(self, nc=80, reg_max=16, end2end=False, ch=()):
        """
        Args:
            nc: 类别数
            reg_max: DFL 最大值
            end2end: 是否端到端
            ch: 输入通道 tuple，应该是 4 个相同的值（来自 P2ScaleBiasHead 的 hidden_dim）
        """
        super().__init__(nc=nc, reg_max=reg_max, end2end=end2end, ch=ch)
        self.alpha = 0.25

    def forward(self, x):
        """
        Args:
            x: tuple/list of [P2*, P3*, P4*, P5*] from P2ScaleBiasHead

        Returns:
            Detection outputs
        """
        # 🔥 关键：将 tuple 转为 list
        if isinstance(x, tuple):
            x = list(x)

        # 调用父类的 forward
        return super().forward(x)
