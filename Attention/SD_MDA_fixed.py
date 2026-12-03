import torch
import torch.nn as nn
import torch.nn.functional as F


class SDMDA_Full(nn.Module):
    """SD-MDA v2: channel-preserving dual-branch attention (drop-in for v1).

    Fix vs v1: (1) gamma=1 so the attention branch has gradient at step 0;
    (2) per-channel fusion gate + channel mask no longer averaged away -> A is [B,C,H,W];
    (3) eps=1e-4 on L2 / unbiased=False on std (fp16-safe, pooling-consistent).
    """

    def __init__(self, channels, reduction=16, spatial_kernel=7, dilation=2):
        super().__init__()
        self.out_channels = channels
        hidden = max(channels // reduction, 8)
        self.fc_shared = nn.Sequential(
            nn.Conv2d(channels * 3, hidden, 1, bias=False), nn.SiLU(inplace=True)
        )
        self.fc_channel = nn.Conv2d(hidden, channels, 1, bias=True)      # channel mask
        self.fc_spatial = nn.Conv2d(hidden, 1, 1, bias=True)             # scalar s
        self.conv_spatial = nn.Conv2d(
            1, 1, spatial_kernel, padding=spatial_kernel // 2, bias=False
        )
        # per-channel gate: w_c = sigmoid(b_c + u_c*a_c + v_c*a_s), 3C params (was 2)
        self.gate_b = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.gate_u = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.gate_v = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.context = nn.Conv2d(
            channels, channels, 3, padding=dilation, dilation=dilation,
            groups=channels, bias=False,
        )
        self.gamma = nn.Parameter(torch.ones(1))                         # was torch.zeros(1)

    def forward(self, x):
        gap = F.adaptive_avg_pool2d(x, 1)
        l2 = torch.sqrt(torch.mean(x * x, dim=(2, 3), keepdim=True) + 1e-4)
        std = torch.std(x, dim=(2, 3), keepdim=True, unbiased=False)
        g = self.fc_shared(torch.cat([gap, l2, std], dim=1))

        a_c = torch.sigmoid(self.fc_channel(g))                          # [B,C,1,1]
        s = torch.sigmoid(self.fc_spatial(g))                            # [B,1,1,1]
        a_s = torch.sigmoid(self.conv_spatial(torch.mean(x, 1, keepdim=True) * s))

        omega = torch.sigmoid(self.gate_b + self.gate_u * a_c + self.gate_v * a_s)
        a = omega * a_s + (1.0 - omega) * a_c                            # [B,C,H,W]

        y = x * a
        return y + self.gamma * self.context(y)