import torch
import torch.nn as nn
import torch.nn.functional as F


class SDMDA_Full(nn.Module):
    """
    SDMDA-Full: Shared-Decision Multi-Domain Attention

    特点：
      1. GAP + GMP + STD 共享统计描述
      2. Channel / Spatial 并行注意力
      3. Learnable fusion gate
      4. Context-aware (depthwise dilated conv)
      5. Residual + learnable scale γ（训练稳定）

    Input:
      x: [B, C, H, W]
    Output:
      out: [B, C, H, W]
    """

    def __init__(
        self,
        channels,
        reduction=16,
        spatial_kernel=7,
        dilation=2
    ):
        super().__init__()
        hidden = max(channels // reduction, 8)

        # ===== Shared Global Descriptor =====
        self.fc_shared = nn.Sequential(
            nn.Conv1d(channels * 3, hidden, 1, bias=False),
            nn.ReLU(inplace=True)
        )

        # ===== Channel Branch =====
        self.fc_channel = nn.Conv1d(hidden, channels, 1, bias=False)

        # ===== Spatial Branch =====
        self.fc_spatial = nn.Conv1d(hidden, 1, 1, bias=False)
        self.conv_spatial = nn.Conv2d(
            1, 1,
            kernel_size=spatial_kernel,
            padding=spatial_kernel // 2,
            bias=False
        )

        # ===== Fusion Gate =====
        self.fusion_gate = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

        # ===== Context-aware Refinement =====
        self.context = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
            groups=channels,
            bias=False
        )

        # ===== Residual Scale =====
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        b, c, h, w = x.shape

        # ---------- Shared Descriptor ----------
        gap = F.adaptive_avg_pool2d(x, 1).view(b, c)
        gmp = F.adaptive_max_pool2d(x, 1).view(b, c)
        std = torch.std(x.view(b, c, -1), dim=2)

        g = torch.cat([gap, gmp, std], dim=1).unsqueeze(-1)  # [B, 3C, 1]
        g = self.fc_shared(g)  # [B, hidden, 1]

        # ---------- Channel Attention ----------
        a_c = torch.sigmoid(self.fc_channel(g)).view(b, c, 1, 1)
        x_c = x * a_c

        # ---------- Spatial Attention ----------
        s = torch.sigmoid(self.fc_spatial(g)).view(b, 1, 1, 1)
        s_map = torch.mean(x, dim=1, keepdim=True) * s
        a_s = torch.sigmoid(self.conv_spatial(s_map))

        # ---------- Fusion ----------
        attn = torch.cat([a_c.mean(dim=1, keepdim=True), a_s], dim=1)
        w = self.fusion_gate(attn)

        a = w * a_s + (1 - w) * a_c.mean(dim=1, keepdim=True)

        # ---------- Context Refinement ----------
        out = x * a
        out = self.context(out)

        # ---------- Residual ----------
        return x + self.gamma * out

class SDMDA_C(nn.Module):
    """
    SDMDA Channel Attention
    """
    def __init__(self, c, reduction=16):
        super().__init__()
        hidden = max(c // reduction, 8)

        self.conv1 = nn.Conv2d(c, hidden, 1, bias=False)
        self.act = nn.SiLU()
        self.conv2 = nn.Conv2d(hidden, c, 1, bias=False)

    def forward(self, x):
        avg = F.adaptive_avg_pool2d(x, 1)
        maxp = F.adaptive_max_pool2d(x, 1)

        y = self.conv2(self.act(self.conv1(avg + maxp)))
        return x * torch.sigmoid(y)

class SDMDA_S(nn.Module):
    """
    SDMDA Spatial Attention
    """
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=1, bias=False)

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        maxp, _ = torch.max(x, dim=1, keepdim=True)
        attn = self.conv(torch.cat([avg, maxp], dim=1))
        return x * torch.sigmoid(attn)

class SDMDA_CBAMLike(nn.Module):
    """
    CBAM-like Attention (Channel -> Spatial)
    """
    def __init__(self, c, reduction=16):
        super().__init__()
        self.ca = SDMDA_C(c, reduction)
        self.sa = SDMDA_S()

    def forward(self, x):
        x = self.ca(x)
        x = self.sa(x)
        return x

class SDMDA_NoSTD(nn.Module):
    """
    SDMDA without Scale-Dependent / Context Branch
    (Channel + Spatial only)
    """
    def __init__(self, c, reduction=16):
        super().__init__()
        self.ca = SDMDA_C(c, reduction)
        self.sa = SDMDA_S()

    def forward(self, x):
        x = self.ca(x)
        x = self.sa(x)
        return x
