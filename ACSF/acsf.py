import torch
import torch.nn as nn
import torch.nn.functional as F


class ACSF(nn.Module):
    """
    Adaptive Cross-Scale Fusion (ACSF)
    """

    def __init__(self, scales=4, alpha=0.25):
        super().__init__()
        self.alpha = alpha

        # learnable fusion weights
        self.w = nn.Parameter(torch.ones(scales))

    def get_weights(self):
        w = F.relu(self.w)
        return w / (w.sum() + 1e-6)

    def forward(self, x):
        """
        x: [P2, P3, P4, P5]
        """
        assert len(x) == 4

        w = self.get_weights()
        out = []

        for i in range(4):
            _, _, h, w_h = x[i].shape

            agg = 0
            for j in range(4):
                if j == i:
                    continue

                xi = F.interpolate(x[j], size=(h, w_h), mode="nearest")
                agg = agg + w[j] * xi

            y = (1 - self.alpha) * (x[i] + agg) + self.alpha * x[i]
            out.append(y)

        return out

class ACSF3(nn.Module):
    """
    ACSF for P3-P5 (YOLO11 ablation)
    """

    def __init__(self, alpha=0.25):
        super().__init__()
        self.alpha = alpha
        self.w = nn.Parameter(torch.ones(3))

    def forward(self, x):
        # x: [P3, P4, P5]
        w = torch.relu(self.w)
        w = w / (w.sum() + 1e-6)

        out = []
        for i in range(3):
            _, _, h, w_h = x[i].shape

            agg = 0
            for j in range(3):
                if j == i:
                    continue
                xi = F.interpolate(x[j], size=(h, w_h), mode="nearest")
                agg += w[j] * xi

            y = (1 - self.alpha) * (x[i] + agg) + self.alpha * x[i]
            out.append(y)

        return out