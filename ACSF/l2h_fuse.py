"""L2HFuse: one-way low->high detail injection.

Drop-in replacement for ACSF / SBFE (same I/O contract: list[Tensor] -> list[Tensor]),
but:
  * P2 only *donates*; it never receives anything from P3/P4/P5  -> no block pollution
    of the finest map;
  * every gate is input-conditioned (SE on the donor + spatial gate from the
    receiver), there is no global learnable scalar;
  * cross-level resize is a learned depthwise stride-2 conv (anti-aliased), bilinear
    is only a safety fallback for odd sizes (never nearest);
  * outputs keep the native channel count of each level, so the 4x 1x1 "align"
    convs (6.25 GMAC) and the 4x Index unpacks in the YAML can be deleted.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class L2HFuse(nn.Module):
    """x = [P2, P3, P4, P5] -> [P2, P3, P4, P5] with identical channel counts."""

    def __init__(self, in_channels, width=16):
        super().__init__()
        self.n = len(in_channels)
        assert self.n >= 2, "need at least two levels"
        w = width
        self.down = nn.ModuleList([nn.Conv2d(c, c, 3, 2, 1, groups=c, bias=False) for c in in_channels[:-1]])
        self.proj = nn.ModuleList([nn.Conv2d(c, w, 1, bias=False) for c in in_channels[:-1]])
        self.norm = nn.ModuleList([nn.BatchNorm2d(w) for _ in in_channels[:-1]])
        self.refine = nn.ModuleList([nn.Conv2d(w, w, 3, 1, 1, groups=w, bias=True) for _ in in_channels[:-1]])
        r = max(4, w // 4)
        self.cgate = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(w, r, 1, bias=True), nn.SiLU(),
                nn.Conv2d(r, w, 1, bias=True), nn.Sigmoid(),
            )
            for _ in in_channels[:-1]
        ])
        self.sgate = nn.ModuleList([nn.Conv2d(1, 1, 3, 1, 1) for _ in in_channels[1:]])
        self.expand = nn.ModuleList([nn.Conv2d(w, c, 1, bias=False) for c in in_channels[1:]])
        for e in self.expand:  # small init: the module starts close to identity
            nn.init.normal_(e.weight, std=0.02)
        for g in self.sgate:
            nn.init.zeros_(g.weight)
            nn.init.zeros_(g.bias)

    @staticmethod
    def _match(t, ref):
        if t.shape[-2:] == ref.shape[-2:]:
            return t
        return F.interpolate(t, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x):
        outs = [x[0]]                                    # P2: donate only, never polluted
        for i in range(1, self.n):
            d = self.proj[i - 1](self.down[i - 1](x[i - 1]))   # stride halved, width ch
            d = self.refine[i - 1](self.norm[i - 1](d))        # local detail (depthwise)
            d = d * self.cgate[i - 1](d)                       # channel gate: donor statistics
            s = torch.sigmoid(self.sgate[i - 1](x[i].mean(1, keepdim=True)))  # spatial gate: receiver
            outs.append(x[i] + self.expand[i - 1](self._match(d, x[i]) * s))
        return outs


if __name__ == "__main__":
    from torch.utils.flop_counter import FlopCounterMode

    chans, sizes = [128, 256, 512, 1024], [160, 80, 40, 20]
    net = L2HFuse(chans, width=16)
    x = [torch.randn(1, c, s, s, requires_grad=True) for c, s in zip(chans, sizes)]

    with FlopCounterMode(display=False) as fc:
        y = net(x)
    flops = fc.get_total_flops()
    print(f"out shapes  : {[tuple(t.shape) for t in y]}")
    print(f"params      : {sum(p.numel() for p in net.parameters()):,}")
    print(f"FLOPs @640  : {flops / 1e9:.4f} G  ({flops / 2 / 1e9:.4f} GMAC)")
    print(f"  vs yolo11n neck (0.636 GMAC): {100 * flops / 2 / 1e9 / 0.636:.1f}%")
    print(f"  vs yolo11n total (3.168 GMAC): {100 * flops / 2 / 1e9 / 3.168:.1f}%")

    sum(t.float().sum() for t in y).backward()
    dead = [n for n, p in net.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
    print(f"no-grad params: {dead if dead else 'none'}")
    print(f"|y-x|/|x| at init (P2, P5): "
          f"{float((y[0]-x[0]).norm()/x[0].norm()):.3f}, {float((y[3]-x[3]).norm()/x[3].norm()):.3f}")