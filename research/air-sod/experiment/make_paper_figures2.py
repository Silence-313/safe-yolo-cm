"""补充插图：延迟–算力关系 与 定性对比。

图 5  fig_latency      FLOPs 只预测吞吐，不预测单张延迟
图 6  fig_qualitative  GT / baseline / 本文 在密集小目标场景下的检测对比（含放大细节）
"""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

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

C = dict(ours="#3f7f68", base="#9a9a9a", mid="#7fb3a0", ins="#b4736f")


def save(fig, name):
    for ext in ("pdf", "png", "svg"):
        fig.savefig(FIGDIR / f"{name}.{ext}", bbox_inches="tight", dpi=400)
    print("[saved]", name)


# ------------------------------------------------------------ 图 5 延迟
def fig_latency():
    """归一化：FLOPs 相对基线的倍数 vs 延迟相对基线的倍数。"""
    models = [("YOLO11n", 6.32, 4.04, 0.55),
              ("Append-Fuse", 11.14, 4.88, 1.19),
              ("Insert $w$=64", 12.20, 5.16, 1.24),
              ("Append-Fuse128", 15.63, 4.93, 1.92),
              ("Insert $w$=256", 28.79, 5.22, 3.23)]
    g0, b10, b80 = models[0][1], models[0][2], models[0][3]
    gr = np.array([m[1] / g0 for m in models])
    r1 = np.array([m[2] / b10 for m in models])
    r8 = np.array([m[3] / b80 for m in models])

    fig = plt.figure(figsize=(5.4, 2.15))
    ax = fig.add_subplot(111)
    lim = [0.9, 7.2]
    ax.plot(lim, lim, ls=":", color="#999", lw=0.9, zorder=1)
    ax.text(3.1, 3.35, "proportional", fontsize=5.4, color="#888", rotation=31,
            ha="center", va="center")

    ax.plot(gr, r8, "o-", ms=4.2, lw=1.0, color=C["ins"], mfc="white", mew=1.0,
            label="throughput (batch 8)", zorder=3)
    ax.plot(gr, r1, "s-", ms=4.2, lw=1.0, color=C["ours"], mfc="white", mew=1.0,
            label="single image (batch 1)", zorder=3)

    ax.annotate("YOLO11n", (gr[0], r1[0]), xytext=(8, -2), textcoords="offset points",
                fontsize=5.4, color="#555")
    ax.annotate("Insert $w$=256", (gr[4], r8[4]), xytext=(-4, 8), textcoords="offset points",
                fontsize=5.4, color=C["ins"], ha="right")
    ax.annotate("Append-Fuse128", (gr[3], r8[3]), xytext=(-4, 8), textcoords="offset points",
                fontsize=5.4, color=C["ins"], ha="right")

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lim); ax.set_ylim(lim)
    from matplotlib.ticker import NullLocator, NullFormatter, FixedLocator
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(FixedLocator([1, 2, 3, 5]))
        axis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_locator(NullLocator())
        axis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("GFLOPs relative to the baseline")
    ax.set_ylabel("Latency relative\nto the baseline")
    ax.legend(loc="upper left", fontsize=5.6, handlelength=1.6)
    ax.text(0.985, 0.03, "4.6$\\times$ FLOPs $\\rightarrow$ 1.3$\\times$ latency (batch 1), 5.9$\\times$ (batch 8)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=5.4, color="#444")

    save(fig, "fig_latency")
    plt.close(fig)


# ------------------------------------------------------------ 图 6 定性
def pick_crop(gt, W, H, cw, ch):
    """找 GT 最密集的裁剪窗口。"""
    arr = np.zeros((H // 20 + 1, W // 20 + 1))
    for g in gt:
        cx, cy = (g[1] + g[3]) / 2, (g[2] + g[4]) / 2
        arr[min(int(cy / 20), arr.shape[0] - 1), min(int(cx / 20), arr.shape[1] - 1)] += 1
    k = max(1, int(cw / 20))
    best, bestv = (0, 0), -1
    for y in range(arr.shape[0] - k):
        for x in range(arr.shape[1] - k):
            v = arr[y:y + k, x:x + k].sum()
            if v > bestv:
                bestv, best = v, (x * 20, y * 20)
    return best[0], best[1], min(best[0] + cw, W), min(best[1] + ch, H)


def fig_qualitative():
    d = json.loads(Path("/tmp/qual.json").read_text())
    img = Image.open("/tmp/qual_img.jpg").convert("RGB")
    W, H = d["size"]
    gt = np.array(d["gt"], dtype=float)
    pred = d["preds"]

    x0, y0, x1, y1 = pick_crop(gt, W, H, 460, 340)

    fig = plt.figure(figsize=(5.4, 2.95))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.88],
                          hspace=0.06, wspace=0.025,
                          left=0.035, right=0.995, top=0.93, bottom=0.055)
    cols = [("Ground truth", None, "#2f8f5b"),
            ("YOLO11n baseline", "yolo11", "#8a8a8a"),
            ("Append-Fuse (ours)", "append_fuse64", "#3f7f68")]

    for j, (title, key, col) in enumerate(cols):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(img)
        # GT 是 [cls,x1,y1,x2,y2]；预测是 [x1,y1,x2,y2,conf]，需补一个占位列对齐
        boxes = gt if key is None else np.array([[0.0] + list(b[:4]) for b in pred[key]])
        for b in boxes:
            ax.add_patch(Rectangle((b[1], b[2]), b[3] - b[1], b[4] - b[2],
                                   fill=False, ec=col, lw=0.4))
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                               ec="#e0a800", lw=0.8, ls="--"))
        ax.set_title(title, fontsize=6.2, pad=3)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        lab = f"{len(boxes)} GT" if key is None else f"{len(boxes)} det"
        ax.text(0.012, 0.03, lab, transform=ax.transAxes, fontsize=5.2, color="white",
                bbox=dict(fc=col, ec="none", alpha=0.9, pad=1.6))
        if j == 0:
            ax.text(-0.06, 1.02, "a", transform=ax.transAxes, fontsize=9,
                    fontweight="bold", va="bottom", ha="right")

        ax = fig.add_subplot(gs[1, j])
        ax.imshow(img.crop((x0, y0, x1, y1)))
        for b in boxes:
            ax.add_patch(Rectangle((b[1] - x0, b[2] - y0), b[3] - b[1], b[4] - b[2],
                                   fill=False, ec=col, lw=0.55))
        ax.set_xlim(0, x1 - x0); ax.set_ylim(y1 - y0, 0)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        if j == 0:
            ax.text(-0.06, 1.02, "b", transform=ax.transAxes, fontsize=9,
                    fontweight="bold", va="bottom", ha="right")

    fig.text(0.5, 0.012, "bottom row: the region marked by the dashed box, same crop and scale in all columns",
             ha="center", fontsize=5.0, color="#666", style="italic")

    save(fig, "fig_qualitative")
    plt.close(fig)




# ------------------------------------------------------------ 图 7 三数据集 Pareto
def fig_pareto3():
    """每个数据集一张 AP–GFLOPs 图，直观看效率优势是否普适。"""
    GF = {"yolo11": 6.32, "append_P2": 10.16, "append_fuse64": 11.14,
          "GSF4_W64": 12.20, "append_resp2": 13.31, "append_fuse128": 15.63,
          "GSF4_W128": 16.46, "yolo11_GSF4": 28.79}
    STYLE = {  # 名称, 颜色, 标记
        "yolo11":        ("baseline",            "#8a8a8a", "o"),
        "append_fuse64": ("Append-Fuse",         C["ours"], "s"),
        "append_resp2":  ("Append-Gate",         "#2b5f4d", "D"),
        "GSF4_W64":      ("Insert $w$=64",       C["mid"],  "^"),
        "GSF4_W128":     ("Insert $w$=128",      "#c8a06a", "P"),
        "yolo11_GSF4":   ("Insert $w$=256",      C["ins"],  "v"),
    }
    apd = json.loads((FIGDIR / "data" / "figdata.json").read_text())["ap"]

    fig = plt.figure(figsize=(5.4, 2.20))
    gs = fig.add_gridspec(1, 3, wspace=0.30, bottom=0.26, top=0.90)
    for k, ds in enumerate(["visdrone", "aitod", "uavdt"]):
        ax = fig.add_subplot(gs[0, k])
        pts = []
        for key, (lab, col, mk) in STYLE.items():
            d = apd.get(ds, {}).get(key)
            if not d:
                continue
            pts.append((GF[key], d["mean"], d["std"], lab, col, mk))
        pts.sort()
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, "-", color="#dddddd", lw=0.8, zorder=1)
        for x, y, sd, lab, col, mk in pts:
            ax.errorbar(x, y, yerr=sd, fmt=mk, ms=4.0, color=col, mfc="white",
                        mew=0.9, capsize=1.4, elinewidth=0.6, zorder=3)
        base = [p for p in pts if p[3] == "baseline"][0][1]
        ax.axhline(base, color="#bbb", lw=0.6, ls=":")
        ax.set_title(["VisDrone", "AI-TOD", "UAVDT"][k], fontsize=6.4, pad=3)
        ax.set_xlabel("GFLOPs")
        if k == 0:
            ax.set_ylabel("AP")
        ax.set_xlim(3, 33)
        lo = min(p[1] for p in pts)
        hi = max(p[1] for p in pts)
        pad = (hi - lo) * 0.35 + 0.004
        ax.set_ylim(lo - pad, hi + pad)
        ax.text(-0.28, 1.10, "abc"[k], transform=ax.transAxes, fontsize=9,
                fontweight="bold", va="top")

    handles = [plt.Line2D([], [], marker=mk, color=col, ls="", ms=4, mfc="white",
                          mew=0.9, label=lab) for lab, col, mk in STYLE.values()]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=5.4,
               bbox_to_anchor=(0.5, 0.005), columnspacing=1.0, handletextpad=0.4)
    save(fig, "fig_pareto3")
    plt.close(fig)


if __name__ == "__main__":
    fig_latency()
    fig_qualitative()
    fig_pareto3()
