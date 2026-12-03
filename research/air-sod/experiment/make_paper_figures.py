"""论文插图：三张图各自承载一个论点。

数据来源：figures/data/figdata.json

图 1  fig_generalization  何时值得引入高分辨率尺度 —— 跨数据集 ΔAP + 目标尺度分布
图 2  fig_adaptive_gate   自适应门控消除损害      —— 硬编码 vs 自适应 + 学到的 α + 结构
图 3  fig_mechanism       机制：正样本分配塌缩     —— 每层占比 + 屏蔽该层的消融
"""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent      # research/air-sod
FIGDIR = ROOT / "figures"
DAT = json.loads((FIGDIR / "data" / "figdata.json").read_text())

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 7,
    "axes.linewidth": 0.6,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
    "legend.frameon": False,
    "figure.dpi": 200,
})

C = dict(base="#9a9a9a", append="#9fc7ae", ours="#3f7f68", insert64="#e0c2c2",
         insert="#b4736f", up="#2f8f5b", down="#b4433f",
         ds={"visdrone": "#4a7fa5", "aitod": "#3f8f7a", "uavdt": "#b4736f"})
DSLAB = {"visdrone": "VisDrone", "aitod": "AI-TOD", "uavdt": "UAVDT"}
ORDER = ["visdrone", "aitod", "uavdt"]
THR = {"visdrone": 0.0020, "aitod": 0.0026, "uavdt": 0.0095}


def save(fig, name):
    FIGDIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(FIGDIR / f"{name}.{ext}", bbox_inches="tight", dpi=400)
    print("[saved]", FIGDIR / f"{name}.pdf")


def tag(ax, s, dx=-0.26, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="top")


def delta(ds, model):
    b = DAT["ap"][ds]["yolo11"]["mean"]
    d = DAT["ap"][ds].get(model)
    return (d["mean"] - b, d["std"], d["n"]) if d else (np.nan, 0.0, 0)


# ============================================================ 图 1
def fig1():
    fig = plt.figure(figsize=(5.4, 1.91))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 1.0], wspace=0.34)

    # (a) 跨数据集 ΔAP
    ax = fig.add_subplot(gs[0, 0])
    variants = [("append_fuse64", "Append-Fuse", C["append"]),
                ("append_resp2", "Append-Gate (ours)", C["ours"]),
                ("GSF4_W64", "Insert $w$=64", C["insert64"]),
                ("yolo11_GSF4", "Insert $w$=256", C["insert"])]
    w, x = 0.2, np.arange(len(ORDER))
    for i, (key, lab, col) in enumerate(variants):
        vals, errs, ns = zip(*[delta(ds, key) for ds in ORDER])
        pos = x + (i - 1.5) * w
        ax.bar(pos, vals, w * 0.9, yerr=errs, capsize=1.5, color=col, edgecolor="none",
               label=lab, error_kw=dict(lw=0.55))
        for xi, v, e, n, ds in zip(pos, vals, errs, ns, ORDER):
            if abs(v) > THR[ds] and n >= 3:
                ax.text(xi, v + np.sign(v) * (e + 0.0008), "*", ha="center",
                        va="bottom" if v > 0 else "top", fontsize=8, color="#222")
    ax.axhline(0, color="#333", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([DSLAB[d] for d in ORDER])
    ax.set_ylabel(r"$\Delta$AP vs. baseline (COCO AP)")
    ax.set_ylim(-0.028, 0.026)
    ax.legend(loc="lower left", ncol=2, fontsize=5.0, columnspacing=0.9,
              bbox_to_anchor=(-0.01, -0.02), handlelength=0.9, handletextpad=0.5)
    tag(ax, "a", dx=-0.24, dy=1.08)

    # (b) 目标尺度分布
    ax = fig.add_subplot(gs[0, 1])
    for ds in ORDER:
        s = DAT["sizes"].get(ds)
        if not s:
            continue
        ax.plot(np.array(s["edges"])[:-1], np.array(s["cdf"]) * 100, lw=1.35,
                color=C["ds"][ds], label=f'{DSLAB[ds]} ({s["median"]:.0f} px)')
    ax.axvspan(0, 16, color="#000000", alpha=0.05, lw=0)
    ax.text(8, 95, "< 16 px", ha="center", va="top", fontsize=5.6, color="#666")
    ax.set_xlim(0, 80)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Object size at 640 input (px)")
    ax.set_ylabel("Cumulative share (%)")
    ax.legend(loc="lower right", fontsize=5.0, title="median size", title_fontsize=5.0,
              handlelength=1.1, borderaxespad=0.2)
    tag(ax, "b", dx=-0.26, dy=1.08)

    save(fig, "fig_generalization")
    plt.close(fig)


# ============================================================ 图 2
def fig2():
    fig = plt.figure(figsize=(5.4, 1.74))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.95, 0.62, 2.15], wspace=0.40)

    # (a) 硬编码 vs 自适应
    ax = fig.add_subplot(gs[0, 0])
    x = np.arange(len(ORDER))
    hard = [delta(d, "append_fuse64")[0] for d in ORDER]
    ours = [delta(d, "append_resp2")[0] for d in ORDER]
    he = [delta(d, "append_fuse64")[1] / np.sqrt(3) for d in ORDER]
    oe = [delta(d, "append_resp2")[1] / np.sqrt(3) for d in ORDER]
    ax.bar(x - 0.19, hard, 0.34, yerr=he, capsize=1.5, color=C["append"], edgecolor="none",
           label="hard-coded", error_kw=dict(lw=0.55))
    ax.bar(x + 0.19, ours, 0.34, yerr=oe, capsize=1.5, color=C["ours"], edgecolor="none",
           label="adaptive", error_kw=dict(lw=0.55))
    ax.axhline(0, color="#333", lw=0.7)
    ax.annotate("", xy=(2 + 0.19, ours[2]), xytext=(2 - 0.19, hard[2]),
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color=C["up"],
                                connectionstyle="arc3,rad=0.35"))
    ax.text(2.0, -0.0205, "harm removed", fontsize=5.2, color=C["up"], ha="center")
    ax.set_xticks(x)
    ax.set_xticklabels([DSLAB[d] for d in ORDER], fontsize=5.8, rotation=18, ha="right")
    ax.set_ylabel(r"$\Delta$AP")
    ax.set_ylim(-0.024, 0.017)
    ax.legend(loc="upper right", fontsize=5.2, handlelength=1.0)
    tag(ax, "a", dx=-0.30, dy=1.10)

    # (b) 学到的门控
    ax = fig.add_subplot(gs[0, 1])
    ks = ["visdrone", "aitod", "uavdt"]
    vals = [DAT["alpha_value"].get(k, 0.0) for k in ks]
    ax.bar(np.arange(len(ks)), vals, 0.5,
           color=[C["up"] if v >= 0 else C["down"] for v in vals], alpha=0.72, edgecolor="none")
    ax.axhline(0, color="#333", lw=0.7)
    for i, v in enumerate(vals):
        ax.text(i, v + np.sign(v) * 0.03, f"{v:.2f}", ha="center",
                va="bottom" if v >= 0 else "top", fontsize=5.8)
    ax.set_xticks(np.arange(len(ks)))
    ax.set_xticklabels([DSLAB[k] for k in ks], fontsize=5.4, rotation=22, ha="right")
    ax.set_ylim(-0.52, 0.52)
    ax.set_ylabel(r"learned gate $\alpha$")
    ax.text(1.0, -0.46, r"$|\alpha|\!\approx\!0.2$–$0.3$", ha="center", fontsize=4.9,
            color="#555", style="italic")
    tag(ax, "b", dx=-0.40, dy=1.10)

    # (c) 结构示意
    ax = fig.add_subplot(gs[0, 2])
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    def box(cx, cy, w, h, txt, fc="#f2f2f2", ec="#5c5c5c", fs=5.6):
        ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                    boxstyle="round,pad=0.05,rounding_size=0.1",
                                    fc=fc, ec=ec, lw=0.65, zorder=2))
        ax.text(cx, cy, txt, ha="center", va="center", fontsize=fs, zorder=3)

    def arr(p1, p2, col="#555", ls="-"):
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=5.5,
                                     lw=0.65, color=col, ls=ls, shrinkA=1.5, shrinkB=1.5, zorder=1))

    box(0.95, 4.9, 1.55, 0.85, "P2\n32ch", fc="#e9eef3")
    box(0.95, 1.55, 1.55, 0.85, "P3\n64ch", fc="#e9eef3")
    box(3.35, 2.6, 1.90, 0.85, "up + cat", fc="#f4f1e6", fs=5.4)
    box(5.35, 2.6, 1.35, 0.85, "refine", fc="#f4f1e6")
    box(7.00, 2.6, 1.05, 0.85, r"$\times\,\alpha$", fc="#f8ecec", fs=6.4)
    box(8.55, 2.6, 0.85, 0.85, r"$\oplus$", fc="#f8ecec", fs=7.0)
    box(10.45, 2.6, 1.60, 0.85, "P2$'$\n64ch", fc="#e6f0ea")

    arr((1.73, 4.55), (2.85, 3.1))
    arr((1.73, 1.9), (2.85, 2.25))
    arr((4.30, 2.6), (4.68, 2.6))
    arr((6.03, 2.6), (6.48, 2.6))
    arr((7.53, 2.6), (8.13, 2.6))
    arr((8.98, 2.6), (9.65, 2.6))
    ax.plot([1.75, 8.55], [4.9, 4.9], color=C["up"], lw=0.75, ls="--", zorder=1)
    arr((8.55, 4.9), (8.55, 3.05), col=C["up"], ls="--")
    ax.text(5.2, 5.10, r"identity path: $\mathrm{up}(P2)$", fontsize=5.0,
            color=C["up"], ha="center")

    ax.text(6.0, 0.42, r"$P2' = \mathrm{up}(P2) + \alpha\, f(\mathrm{up}(P3)\,\Vert\,P2)$,   $\alpha_{\mathrm{init}}=0$",
            ha="center", fontsize=5.5, color="#333")
    tag(ax, "c", dx=-0.04, dy=1.02)

    save(fig, "fig_adaptive_gate")
    plt.close(fig)


# ============================================================ 图 3
def fig3():
    fig = plt.figure(figsize=(5.4, 1.60))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.3, 1.0], wspace=0.42)

    # (a) 每层正样本占比
    ax = fig.add_subplot(gs[0, 0])
    strides = ["stride 4", "stride 8", "stride 16"]
    cols = ["#3f7f68", "#8fbfae", "#cfe0d8"]
    keys = ["visdrone", "uavdt"]
    left = np.zeros(len(keys))
    for j, st in enumerate(strides):
        vals = np.array([DAT["assign"][k][j] for k in keys])
        ax.barh(np.arange(len(keys)), vals, 0.46, left=left, color=cols[j],
                edgecolor="white", lw=0.5, label=st)
        for i, (v, l) in enumerate(zip(vals, left)):
            if v > 7:
                ax.text(l + v / 2, i, f"{v:.0f}", ha="center", va="center",
                        fontsize=5.6, color="white" if j == 0 else "#333")
        left += vals
    ax.set_yticks(np.arange(len(keys)))
    ax.set_yticklabels([DSLAB[k] for k in keys])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_ylim(1.38, -0.38)
    ax.set_xlabel("Share of positive assignments (%)")
    ax.legend(ncol=3, loc="center", bbox_to_anchor=(0.5, 0.50), fontsize=5.6,
              columnspacing=1.4, handlelength=1.0, framealpha=1.0, facecolor="white",
              edgecolor="none")
    tag(ax, "a", dx=-0.32, dy=1.16)

    # (b) 屏蔽 stride-4
    ax = fig.add_subplot(gs[0, 1])
    for i, k in enumerate(keys):
        a4 = DAT["drop_p2"][k]["all4"]
        no4 = DAT["drop_p2"][k]["no4"]
        ax.plot([i, i], [no4, a4], color="#c4c4c4", lw=1.8, zorder=1, solid_capstyle="round")
        ax.scatter([i], [a4], s=46, color=C["ds"][k], zorder=3, edgecolor="white", lw=0.6)
        ax.scatter([i], [no4], s=46, facecolor="white", edgecolor=C["ds"][k], lw=1.0, zorder=3)
        ax.text(i + 0.10, a4, f"{a4:.3f}", va="center", fontsize=5.8)
        ax.text(i + 0.10, no4, f"{no4:.3f}", va="center", fontsize=5.8, color="#777")
        ax.text(i - 0.10, (a4 + no4) / 2, f"−{100*(a4-no4)/a4:.0f}%", fontsize=6.0,
                color=C["down"], va="center", ha="right")
    ax.set_xticks([0, 1])
    ax.set_xticklabels([DSLAB[k] for k in keys])
    ax.set_xlim(-0.62, 1.55)
    ax.set_ylim(0.045, 0.185)
    ax.set_ylabel("AP")
    ax.text(0.5, 0.052, "filled: 4 levels    hollow: stride-4 removed",
            ha="center", fontsize=5.0, color="#666")
    tag(ax, "b", dx=-0.38, dy=1.16)

    save(fig, "fig_mechanism")
    plt.close(fig)


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
