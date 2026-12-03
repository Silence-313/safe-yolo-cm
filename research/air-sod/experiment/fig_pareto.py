"""画 Pareto 曲线：AP / AP_S vs GFLOPs。

读 `results/audit/visdrone_eval/vsd_<模型>_s<种子>.json`（3 种子），
配一张模型→GFLOPs 的表，输出 PDF + PNG。

用法（集群或本地均可，需要 results/audit 目录）:
    python research/air-sod/experiment/fig_pareto.py --out figures/pareto
"""

import argparse
import glob
import json
import re
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 实测 GFLOPs（2xMACs，与 Ultralytics model.info 同口径），由 tools/audit/flops_by_stage.py 得到
GFLOPs = {
    "yolo11": 6.32,
    "W64_rm8": 8.62,
    "GSF4_LH": 8.92,
    "append_P2": 10.16,
    "GSF4_W32": 10.33,
    "append_fuse64": 11.14,
    "append_fuse128": 15.63,
    "SBFE": 10.65,
    "NDF_native": 10.78,
    "yolo11_4scale": 10.84,
    "W128_rm8": 11.86,
    "GSF4_W64": 12.20,
    "NDF_yolo11": 13.08,
    "GSF4_W128": 16.46,
    "yolo11_GSF4": 28.79,
    "SBFE4": 29.61,
}

# 家族：均匀宽度融合 vs 窄带解耦融合 vs 无融合
FAMILY = {
    "yolo11": "baseline",
    "yolo11_4scale": "no-fusion",
    "append_P2": "append",
    "append_fuse64": "append",
    "append_fuse128": "append",
    "GSF4_W32": "uniform",
    "SBFE": "sbafe",
    "W64_rm8": "regmax",
    "W128_rm8": "regmax",
    "GSF4_LH": "lighthead",
    "GSF4_W64": "uniform",
    "GSF4_W128": "uniform",
    "yolo11_GSF4": "uniform",
    "NDF_native": "decoupled",
    "NDF_yolo11": "decoupled",
    "NDF_wide": "decoupled",
    "SBFE4": "uniform",
}

STYLE = {
    "uniform": dict(marker="s", color="#c0392b", label="uniform-width fusion"),
    "decoupled": dict(marker="o", color="#2471a3", label="narrow-band decoupled (ours)"),
    "regmax": dict(marker="D", color="#8e44ad", label="width + reg_max=8"),
    "lighthead": dict(marker="v", color="#e67e22", label="lightweight head (depthwise)"),
    "sbafe": dict(marker="P", color="#16a085", label="SBFE (best at low cost)"),
    "append": dict(marker="h", color="#d35400", label="append-and-fuse (ours)"),
    "no-fusion": dict(marker="^", color="#7f8c8d", label="no fusion"),
    "baseline": dict(marker="*", color="#27ae60", label="baseline"),
}


def load(eval_dir, metric):
    out = {}
    for f in glob.glob(str(Path(eval_dir) / "vsd_*.json")):
        name = Path(f).stem
        m = re.match(r"vsd_(.+)_s(\d+)$", name)
        if not m:
            continue
        model, _ = m.group(1), int(m.group(2))
        ap = json.load(open(f))[0]["AP"]
        out.setdefault(model, []).append(ap[metric])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", default="results/audit/visdrone_eval")
    ap.add_argument("--out", default="research/air-sod/figures/pareto")
    ap.add_argument("--stacked", action="store_true", help="上下两栏，给论文用")
    a = ap.parse_args()

    stacked = a.stacked
    if stacked:
        fig, axes = plt.subplots(2, 1, figsize=(7.0, 6.2))
    else:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    plt.rcParams.update({"font.size": 11 if stacked else 9})
    for ax, metric, title in zip(axes, ["all", "small"], ["AP", "AP$_S$"]):
        data = load(a.eval_dir, metric)
        for model, vals in sorted(data.items()):
            if model not in GFLOPs:
                continue
            fam = FAMILY.get(model, "uniform")
            xs, ys = GFLOPs[model], st.mean(vals)
            ax.errorbar(
                xs, ys, yerr=(st.stdev(vals) if len(vals) > 1 else 0),
                fmt=STYLE[fam]["marker"], color=STYLE[fam]["color"],
                ms=8, capsize=3, lw=1.2,
                label=STYLE[fam]["label"] if model not in [k for k in data if k != model] else None,
            )
            ax.annotate(model.replace("yolo11_", "").replace("_yolo11", ""),
                        (xs, ys), textcoords="offset points", xytext=(7, 5), fontsize=(9 if stacked else 7))
        ax.set_xlabel("GFLOPs @ 640×640")
        ax.set_ylabel(title)
        ax.grid(alpha=0.3, ls=":")
        ax.set_title(title)

    handles, labels = axes[0].get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    axes[0].legend(uniq.values(), uniq.keys(), fontsize=(9 if stacked else 8), loc="lower right")
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{a.out}.{ext}", dpi=200, bbox_inches="tight")
    print(f"已输出 {a.out}.pdf / .png")


if __name__ == "__main__":
    main()
