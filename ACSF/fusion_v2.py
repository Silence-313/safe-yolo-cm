"""Input-conditioned fusion V2; legacy ACSF/SBFE classes remain untouched.

SBFEv2 is the audited one-way low-to-high replacement. ACSFv2 additionally sends
bottleneck context only to the adjacent finer level. No scale receives a direct
P5->P2 nearest-neighbour copy, and every output keeps its native channel count.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ACSF.l2h_fuse import L2HFuse


class SBFEv2(L2HFuse):
    """Scale-biased one-way detail injection; the finest level is donor-only."""


class ACSFv2(nn.Module):
    """Adjacent bidirectional fusion with input-conditioned channel/spatial gates."""

    def __init__(self, in_channels, width=16):
        super().__init__()
        if len(in_channels) < 2:
            raise ValueError("ACSFv2 needs at least two feature levels")
        self.n = len(in_channels)
        w = width
        self.low_to_high = L2HFuse(in_channels, width=w)
        # Only i+1 -> i context is added. The donor is always the original feature,
        # preventing repeated all-to-all fusion and long-range P5->P2 contamination.
        self.up_proj = nn.ModuleList([nn.Conv2d(c, w, 1, bias=False) for c in in_channels[1:]])
        self.up_norm = nn.ModuleList([nn.BatchNorm2d(w) for _ in in_channels[1:]])
        self.up_refine = nn.ModuleList([nn.Conv2d(w, w, 3, 1, 1, groups=w, bias=True) for _ in in_channels[1:]])
        r = max(4, w // 4)
        self.up_cgate = nn.ModuleList(
            [
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(1),
                    nn.Conv2d(w, r, 1),
                    nn.SiLU(),
                    nn.Conv2d(r, w, 1),
                    nn.Sigmoid(),
                )
                for _ in in_channels[1:]
            ]
        )
        self.up_sgate = nn.ModuleList([nn.Conv2d(1, 1, 3, 1, 1) for _ in in_channels[:-1]])
        self.up_expand = nn.ModuleList([nn.Conv2d(w, c, 1, bias=False) for c in in_channels[:-1]])
        for expand in self.up_expand:
            nn.init.normal_(expand.weight, std=0.02)
        for gate in self.up_sgate:
            nn.init.zeros_(gate.weight)
            nn.init.zeros_(gate.bias)

    @staticmethod
    def _match(tensor, reference):
        if tensor.shape[-2:] == reference.shape[-2:]:
            return tensor
        return F.interpolate(tensor, size=reference.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, features):
        if len(features) != self.n:
            raise ValueError(f"ACSFv2 expected {self.n} levels, got {len(features)}")
        outputs = self.low_to_high(features)
        refined = []
        for index in range(self.n - 1):
            receiver = outputs[index]
            donor = self.up_proj[index](features[index + 1])
            donor = self.up_refine[index](self.up_norm[index](donor))
            donor = donor * self.up_cgate[index](donor)
            spatial_gate = torch.sigmoid(self.up_sgate[index](receiver.mean(1, keepdim=True)))
            context = self._match(donor, receiver) * spatial_gate
            refined.append(receiver + self.up_expand[index](context))
        refined.append(outputs[-1])
        return refined


__all__ = ["ACSFv2", "SBFEv2"]
