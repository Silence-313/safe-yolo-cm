import torch
import torch.nn as nn
import torch.nn.functional as F


class SBFE(nn.Module):
    """
    Scale-Biased Feature Enhancement (SBFE)
    YOLO11-compatible version

    Input : [P2, P3, P4, P5]
    Output: [P2, P3, P4, P5] enhanced
    """

    def __init__(self, in_channels, hidden=256, alpha=0.25):
        super().__init__()
        self.alpha = alpha

        self.align = nn.ModuleList([
            nn.Conv2d(c, hidden, 1, bias=False)
            for c in in_channels
        ])

        self.bias = nn.Parameter(torch.tensor([1.5, 1.0, 0.5, 0.2]))

        self.refine = nn.ModuleList([
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
            for _ in range(4)
        ])

    def get_weights(self):
        w = F.relu(self.bias)
        return w / (w.sum() + 1e-6)

    def forward(self, x):
        assert len(x) == 4

        x = [conv(f) for conv, f in zip(self.align, x)]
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

            refined = self.refine[i](x[i])
            y = (1 - self.alpha) * (refined + agg) + self.alpha * x[i]

            out.append(y)

        return out


class SBFE3(nn.Module):
    """
    Scale-Biased Feature Enhancement for 3 scales (P3, P4, P5).

    parse_model calls this as: m(c1, c2, *args[1:])
    where c1 = ch[f[0]], c2 = args[0] from yaml (hidden dim).
    But because f is a list of 3 indices, parse_model builds:
        args = [in_channels_list, hidden]
    and calls m(*args) → SBFE3([256,512,1024], 256).

    We handle all realistic call signatures here.
    """

    def __init__(self, *args):
        """
        Supported call signatures (all produced by parse_model variants):

        1. SBFE3([256, 512, 1024], 256)
           → args = ([256, 512, 1024], 256)
           The SBFE branch in parse_model correctly wired.

        2. SBFE3(256, 512, 1024, 256)
           → args = (256, 512, 1024, 256)
           Fallback if parse_model treats f-channels as positional.

        3. SBFE3(256)
           → args = (256,) — raw yaml arg, in_channels unknown yet.
           We defer align creation; it will be built on first forward.
        """
        super().__init__()

        if len(args) == 2 and isinstance(args[0], (list, tuple)):
            # Signature 1: (in_channels_list, hidden)
            in_channels, hidden = args[0], args[1]
        elif len(args) >= 2 and all(isinstance(a, int) for a in args):
            # Signature 2: (*in_channels, hidden) — last int is hidden
            in_channels = list(args[:-1])
            hidden = args[-1]
        elif len(args) == 1 and isinstance(args[0], int):
            # Signature 3: (hidden,) — deferred init
            in_channels = None
            hidden = args[0]
        else:
            raise ValueError(
                f"SBFE3: unrecognised argument pattern: {args}\n"
                "Expected (in_channels_list, hidden), (*in_channels, hidden), or (hidden,)"
            )

        self.hidden = hidden
        self._in_channels = in_channels  # may be None until first forward

        if in_channels is not None:
            self._build(in_channels)

    # ------------------------------------------------------------------
    def _build(self, in_channels):
        self._in_channels = in_channels
        self.n = len(in_channels)
        self.align = nn.ModuleList([
            nn.Conv2d(c, self.hidden, 1, bias=False)
            for c in in_channels
        ])
        self.bias = nn.Parameter(torch.ones(self.n))

    # ------------------------------------------------------------------
    def forward(self, x):
        # ── input normalisation ──────────────────────────────────────
        if torch.is_tensor(x):
            x = [x]
            p2, p3, p4, p5 = x
        # Unwrap single-element list-of-list  (YOLO sometimes wraps multi-out)
        if isinstance(x, (list, tuple)) and len(x) == 1 and isinstance(x[0], (list, tuple)):
            x = list(x[0])

        # ── deferred build (Signature 3) ─────────────────────────────
        if not hasattr(self, 'align'):
            in_channels = [xi.shape[1] for xi in x]
            self._build(in_channels)
            # Move newly created params to the same device as input
            device = x[0].device
            self.align = self.align.to(device)
            self.bias = nn.Parameter(self.bias.to(device))

        assert len(x) == self.n, (
            f"SBFE3 expected {self.n} inputs, got {len(x)}. "
            "Check that the 'from' indices in the YAML match the number of scales."
        )

        # ── channel alignment ────────────────────────────────────────
        x = [conv(xi) for conv, xi in zip(self.align, x)]

        w = torch.relu(self.bias)
        w = w / (w.sum() + 1e-6)

        # ── cross-scale aggregation ──────────────────────────────────
        out = []
        for i in range(self.n):
            _, _, h, w2 = x[i].shape
            agg = torch.zeros_like(x[i])
            for j in range(self.n):
                if j == i:
                    continue
                xj = F.interpolate(x[j], size=(h, w2), mode="nearest")
                agg = agg + w[j] * xj
            out.append(x[i] + agg)

        return out  # list of 3 tensors, each shape (B, hidden, H_i, W_i)