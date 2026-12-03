"""汇总 VisDrone 模块普查结果。

两个数据源：

1. `runs/visdrone/vsd_<model>_s<seed>/results.csv`
   —— Ultralytics 自带的 mAP50-95 / mAP50，所有臂同口径，用于快速横向比较。
2. `results/audit/visdrone_eval/vsd_<model>_s<seed>.json`
   —— tools/eval_size_ap.py 的完整 COCO 评测：ignore_regions 按 iscrowd 处理、
      maxDets=500，额外给出 AP50 / AP_S / AP_M / AP_L。

用法：
    python tools/audit/aggregate_visdrone.py \
        --runs runs/visdrone \
        --eval-dir results/audit/visdrone_eval \
        --json results/audit/visdrone_summary.json
"""
import argparse
import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

BASELINE = "yolo11"
RUN_RE = re.compile(r"^vsd_(?P<model>.+)_s(?P<seed>\d+)$")


def read_final(csv_path, epochs):
    try:
        lines = [l for l in Path(csv_path).read_text().splitlines() if l.strip()]
    except OSError:
        return None
    if len(lines) < 2:
        return None
    header = [h.strip() for h in lines[0].split(",")]
    rows = len(lines) - 1
    if epochs and rows < epochs:
        return None
    vals = [v.strip() for v in lines[-1].split(",")]

    def get(key):
        try:
            return float(vals[header.index(key)])
        except (ValueError, IndexError):
            return None

    return {"epochs": rows,
            "mAP50-95": get("metrics/mAP50-95(B)"),
            "mAP50": get("metrics/mAP50(B)")}


def read_eval(json_path):
    try:
        payload = json.loads(Path(json_path).read_text())
        return payload[0]["AP"]
    except (OSError, ValueError, KeyError, IndexError):
        return None


def agg(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    return st.mean(values), (st.stdev(values) if len(values) > 1 else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/visdrone")
    ap.add_argument("--eval-dir", default="results/audit/visdrone_eval")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--json", default=None)
    ap.add_argument("--include-partial", action="store_true")
    args = ap.parse_args()

    root = Path(args.runs)
    if not root.is_dir():
        raise SystemExit(f"目录不存在: {root}")

    train = defaultdict(dict)   # model -> seed -> metrics
    evalu = defaultdict(dict)   # model -> seed -> AP dict
    skipped = []

    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        m = RUN_RE.match(d.name)
        if not m:
            continue
        model, seed = m.group("model"), int(m.group("seed"))
        info = read_final(d / "results.csv", 0 if args.include_partial else args.epochs)
        if info is None or info["mAP50-95"] is None:
            skipped.append(d.name)
            continue
        train[model][seed] = info
        ev = read_eval(Path(args.eval_dir) / f"{d.name}.json")
        if ev:
            evalu[model][seed] = ev

    if skipped:
        print(f"[skip] {len(skipped)} 个未完成: {', '.join(sorted(skipped)[:6])}"
              + (" ..." if len(skipped) > 6 else ""))
        print()

    if not train:
        raise SystemExit("没有找到任何完成的 run")

    def base_of(mm, key):
        v = [train[mm][s]["mAP50-95"] for s in train[mm]]
        return (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0) if v else (None, None)

    base_mean, base_std = base_of(BASELINE, "mAP50-95") if BASELINE in train else (None, None)
    base_ap = [evalu[BASELINE][s]["all"] for s in evalu.get(BASELINE, {})]
    base_ap_mean = st.mean(base_ap) if base_ap else None
    base_aps = [evalu[BASELINE][s]["small"] for s in evalu.get(BASELINE, {})]
    base_aps_mean = st.mean(base_aps) if base_aps else None

    rows = []
    for model, seeds in train.items():
        mp, mps = agg([seeds[s]["mAP50-95"] for s in seeds])
        m50, _ = agg([seeds[s]["mAP50"] for s in seeds])
        ev = evalu.get(model, {})
        ap_all, ap_all_std = agg([ev[s]["all"] for s in ev])
        ap50, _ = agg([ev[s].get("AP50") for s in ev])
        ap_s, ap_s_std = agg([ev[s]["small"] for s in ev])
        rows.append({
            "model": model, "n_train": len(seeds), "n_eval": len(ev),
            "mAP50-95": mp, "mAP50-95_std": mps, "mAP50": m50,
            "AP": ap_all, "AP_std": ap_all_std, "AP50": ap50,
            "AP_S": ap_s, "AP_S_std": ap_s_std,
            "seeds": {str(k): seeds[k]["mAP50-95"] for k in sorted(seeds)},
        })

    rows.sort(key=lambda r: -(r["mAP50-95"] or 0))

    print(f"{'模型':<22}{'n':>3}{'mAP50-95':>18}{'Δ':>9}{'AP':>18}{'ΔAP':>9}{'AP_S':>8}{'ΔAP_S':>9}")
    print("-" * 100)
    for r in rows:
        d1 = f"{r['mAP50-95'] - base_mean:+.4f}" if base_mean is not None and r["model"] != BASELINE else ""
        d2 = f"{r['AP'] - base_ap_mean:+.4f}" if base_ap_mean is not None and r["AP"] and r["model"] != BASELINE else ""
        d3 = f"{r['AP_S'] - base_aps_mean:+.4f}" if base_aps_mean is not None and r["AP_S"] is not None and r["model"] != BASELINE else ""
        aps = f"{r['AP']:.4f}±{r['AP_std']:.4f}" if r["AP"] is not None else "—"
        aps_s = f"{r['AP_S']:.4f}" if r["AP_S"] is not None else "—"
        print(f"{r['model']:<22}{r['n_train']:>3}{r['mAP50-95']:>11.4f}±{r['mAP50-95_std']:<6.4f}"
              f"{d1:>9}{aps:>18}{d2:>9}{aps_s:>8}{d3:>9}")

    print()
    if base_mean is not None:
        print(f"基线 {BASELINE}: mAP50-95 {base_mean:.4f}±{base_std:.4f}")
    if base_ap_mean is not None:
        print(f"基线 {BASELINE}: AP {base_ap_mean:.4f}，AP_S {base_aps_mean:.4f}"
              if base_aps_mean is not None else f"基线 {BASELINE}: AP {base_ap_mean:.4f}")
    if base_std:
        print(f"判定门槛：|Δ| ≥ 2×种子标准差 = {2 * base_std:.4f} 才可认为非噪声。")

    if args.json:
        Path(args.json).write_text(json.dumps({
            "baseline": BASELINE, "baseline_mAP50-95": base_mean,
            "baseline_std": base_std, "baseline_AP": base_ap_mean,
            "baseline_AP_S": base_aps_mean, "models": rows, "skipped": skipped,
        }, indent=2, ensure_ascii=False))
        print(f"\n[out] {args.json}")


if __name__ == "__main__":
    main()