"""核心插图：分辨率 vs 架构，两种花算力的方式。

(a) AP 对 GFLOPs
(b) AP 对单张延迟
(c) AP_S（小目标）对 GFLOPs

数据来源：results/audit/{visdrone_eval,visdrone_eval800,visdrone_eval960,visdrone_eval1152}
"""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIGDIR = ROOT / "figures"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.size": 7, "axes.linewidth": 0.6,
    "axes.spines.right": False, "axes.spines.top": False,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.2, "ytick.major.size": 2.2,
    "legend.frameon": False, "figure.dpi": 200,
})

C_RES = "#2f7f9e"      # 分辨率：蓝绿
C_ARCH = "#b4736f"     # 架构：赭红
C_OURS = "#3f7f68"

# 分辨率扫描（VisDrone，三种子；800 为两种子）
RES = [
    # imgsz, GFLOPs, AP, AP_S, b1 latency, b8 latency
    (640,  6.32, 0.1458, 0.0534, 4.02, 0.55),
    (800,  9.88, 0.1790, 0.0780, 4.06, 0.84),
    (960, 14.22, 0.2060, 0.1036, 4.06, 1.28),
    (1152, 20.48, 0.2331, 0.1319, 4.07, 2.00),
]

# 架构设计（VisDrone @640）
ARCH = [
    ("baseline",        6.32, 0.1458, 0.0534, C_OURS, "o"),
    ("Append-Fuse 64",  11.14, 0.1576, 0.0688, C_ARCH, "s"),
    ("Append-Fuse 128", 15.63, 0.1585, 0.0712, C_ARCH, "s"),
    ("Insert w=256",    28.79, 0.1599, 0.0737, C_ARCH, "^"),
]


def save(fig, name):
    for ext in ("pdf", "png", "svg"):
        fig.savefig(FIGDIR / f"{name}.{ext}", bbox_inches="tight", dpi=400)
    print("[saved]", name)


def fig_resolution():
    fig = plt.figure(figsize=(5.4, 2.05))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.30)

    rx = [r[1] for r in RES]
    ra = [r[2] for r in RES]
    rs = [r[3] for r in RES]
    rl = [r[4] for r in RES]

    # (a) AP vs GFLOPs
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(rx, ra, "-o", color=C_RES, ms=4.2, lw=1.2, mfc="white", mew=1.0,
            label="input resolution", zorder=4)
    for i, (im, g, a, *_ ) in enumerate(RES):
        dy = 7 if im == 640 else -9
        ax.annotate(f"{im}", (g, a), xytext=(5, dy), textcoords="offset points",
                    fontsize=5.2, color=C_RES)
    for lab, g, a, _, col, mk in ARCH[1:]:
        ax.scatter(g, a, s=26, marker=mk, color=col, zorder=3, edgecolor="white", lw=0.5)
    ax.scatter(ARCH[0][1], ARCH[0][2], s=26, marker=ARCH[0][5], color=ARCH[0][4],
               zorder=3, edgecolor="white", lw=0.5)
    ax.annotate("architectural designs\n(all at 640)", (13.0, 0.1385), fontsize=5.0,
                color=C_ARCH, ha="left", va="bottom")
    ax.set_xlabel("GFLOPs")
    ax.set_ylabel("AP")
    ax.set_xlim(2, 32)
    ax.set_ylim(0.140, 0.242)
    ax.legend(loc="upper left", fontsize=5.2, handlelength=1.5)
    ax.text(-0.26, 1.06, "a", transform=ax.transAxes, fontsize=9, fontweight="bold", va="top")

    # (b) AP vs 单张延迟
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(rl, ra, "-o", color=C_RES, ms=4.2, lw=1.2, mfc="white", mew=1.0, zorder=4)
    for lab, g, a, _, col, mk in ARCH[1:]:
        # 架构设计的单张延迟来自表 5
        lat = {"Append-Fuse 64": 4.88, "Append-Fuse 128": 4.93, "Insert w=256": 5.22}[lab]
        ax.scatter(lat, a, s=26, marker=mk, color=col, zorder=3, edgecolor="white", lw=0.5)
    ax.scatter(4.04, ARCH[0][2], s=26, marker=ARCH[0][5], color=ARCH[0][4],
               zorder=3, edgecolor="white", lw=0.5)
    ax.annotate("architectural\ndesigns", (5.32, 0.1415), fontsize=5.0, color=C_ARCH,
                ha="right", va="bottom")
    ax.text(4.10, 0.192, "all four\nresolutions", fontsize=5.0, color=C_RES, ha="left")

    ax.set_xlabel("Latency per image, batch 1 (ms)")
    ax.set_ylabel("AP")
    ax.set_xlim(3.6, 5.5)
    ax.set_ylim(0.140, 0.242)
    ax.text(-0.26, 1.06, "b", transform=ax.transAxes, fontsize=9, fontweight="bold", va="top")

    save(fig, "fig_resolution")
    plt.close(fig)


def fig_res_ap_s():
    """AP_S 单独一张：小目标收益随分辨率单调上升。"""
    fig, ax = plt.subplots(figsize=(2.6, 1.9))
    rx = [r[1] for r in RES]
    rs = [r[3] for r in RES]
    ax.plot(rx, rs, "-o", color=C_RES, ms=4.2, lw=1.2, mfc="white", mew=1.0)
    for im, g, a, s, *_ in RES:
        ax.annotate(f"{im}", (g, s), xytext=(4, -8), textcoords="offset points",
                    fontsize=5.2, color=C_RES)
    for lab, g, a, s, col, mk in ARCH[1:]:
        ax.scatter(g, s, s=26, marker=mk, color=col, zorder=3, edgecolor="white", lw=0.5)
    ax.set_xlabel("GFLOPs")
    ax.set_ylabel("AP$_S$")
    ax.set_xlim(2, 32)
    save(fig, "fig_resolution_aps")
    plt.close(fig)


if __name__ == "__main__":
    fig_resolution()
    fig_res_ap_s()
