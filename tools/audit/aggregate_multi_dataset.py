"""跨数据集汇总：VisDrone / UAVDT / AI-TOD 的 AP / AP_S 对比与显著性判定。

用法：
    python tools/audit/aggregate_multi_dataset.py [--root results/audit]

约定目录：
    <root>/visdrone_eval/vsd_<模型>_s<种子>.json
    <root>/uavdt_eval/uavdt_<模型>_s<种子>.json
    <root>/aitod_eval/aitod_<模型>_s<种子>.json

每个 JSON 是 [{..., "AP": {"all","AP50","small","medium","large"}}]（评测脚本的输出格式）。

显著性用每个数据集**自己的**基线种子标准差算 2σ 门槛，不同数据集的噪声水平不同
（实测 UAVDT 的 σ 约为 VisDrone 的 5 倍），不能用统一门槛。
"""

import argparse
import glob
import json
import re
import statistics as st
from pathlib import Path

DATASETS = [
    ("VisDrone", "visdrone_eval", "vsd_"),
    ("UAVDT", "uavdt_eval", "uavdt_"),
    ("AI-TOD", "aitod_eval", "aitod_"),
]


def load(eval_dir, prefix):
    out = {}
    for f in glob.glob(str(Path(eval_dir) / "*.json")):
        name = Path(f).stem
        m = re.match(re.escape(prefix) + r"(.+)_s(\d+)$", name)
        if not m:
            continue
        model, seed = m.group(1), int(m.group(2))
        try:
            ap = json.load(open(f))[0]["AP"]
        except Exception:
            continue
        out.setdefault(model, {})[seed] = ap
    return out


def summarize(per_seed):
    a = [v["all"] for v in per_seed.values()]
    s = [v["small"] for v in per_seed.values()]
    return dict(n=len(a), AP=st.mean(a), AP_std=st.stdev(a) if len(a) > 1 else 0.0,
                AP50=st.mean([v["AP50"] for v in per_seed.values()]),
                AP_S=st.mean(s), AP_S_std=st.stdev(s) if len(s) > 1 else 0.0,
                seeds=sorted(per_seed))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/audit")
    ap.add_argument("--models", default="yolo11,append_fuse64,yolo11_GSF4")
    a = ap.parse_args()

    want = [m.strip() for m in a.models.split(",") if m.strip()]
    root = Path(a.root)
    data = {}
    for disp, sub, prefix in DATASETS:
        d = root / sub
        if not d.exists():
            continue
        got = load(d, prefix)
        if got:
            data[disp] = got

    if not data:
        print("还没有任何评测结果")
        return

    for disp, got in data.items():
        base = got.get("yolo11", {})
        if not base:
            print("%s: 缺基线，跳过" % disp)
            continue
        b = summarize(base)
        thr_ap, thr_s = 2 * b["AP_std"], 2 * b["AP_S_std"]
        print("=" * 78)
        print("%s   基线 AP %.4f±%.4f  AP_S %.4f±%.4f   2σ门槛 AP %.4f / AP_S %.4f  (n=%d)"
              % (disp, b["AP"], b["AP_std"], b["AP_S"], b["AP_S_std"], thr_ap, thr_s, b["n"]))
        print("-" * 78)
        print("%-16s %8s %9s %9s %9s %6s" % ("模型", "AP", "ΔAP", "AP_S", "ΔAP_S", "n"))
        for m in want:
            if m not in got:
                continue
            s = summarize(got[m])
            dap, ds = s["AP"] - b["AP"], s["AP_S"] - b["AP_S"]
            mark = "***" if abs(dap) > thr_ap else ("*" if abs(dap) > b["AP_std"] else "")
            print("%-16s %8.4f %+9.4f %9.4f %+9.4f %6d %s"
                  % (m, s["AP"], dap, s["AP_S"], ds, s["n"], mark))
        print()

    # 跨数据集：append 相对同算力插入式的优势是否随目标变小而扩大
    print("=" * 78)
    print("跨数据集对照（append_fuse64 − yolo11_GSF4，均为 3 种子均值）")
    for disp, got in data.items():
        if "append_fuse64" in got and "yolo11_GSF4" in got:
            sa, sg = summarize(got["append_fuse64"]), summarize(got["yolo11_GSF4"])
            print("  %-10s ΔAP %+.4f   ΔAP_S %+.4f" % (disp, sa["AP"] - sg["AP"], sa["AP_S"] - sg["AP_S"]))
        else:
            print("  %-10s 数据未齐" % disp)


if __name__ == "__main__":
    main()
