"""从各实验的 results.csv 计算：收敛性（末 10 epoch 斜率 / std）、成对重跑差（环境漂移）。

用法:
    python audit/protocol_stats.py
"""
import csv
import glob
import os
import statistics as st

K = "metrics/mAP50-95(B)"


def load(f):
    rd = csv.DictReader(open(f))
    rd.fieldnames = [h.strip() for h in rd.fieldnames]
    return [{k.strip(): v for k, v in r.items()} for r in rd if r]


def curve(f):
    return [float(r[K]) for r in load(f)]


def plateau(ys, n=10):
    t = ys[-n:]
    xs = list(range(len(t)))
    mx, my = st.mean(xs), st.mean(t)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, t)) / sum((x - mx) ** 2 for x in xs)
    return my, st.stdev(t), slope


def main():
    print(f"{'run':60s}{'ep':>4s}{'last10_mean':>13s}{'std':>9s}{'slope/ep':>10s}")
    for f in sorted(glob.glob("Pest24_Ablation_Study*/**/results.csv", recursive=True)):
        ys = curve(f)
        if len(ys) < 12:
            continue
        m, s, sl = plateau(ys)
        print(f"{f.replace('/results.csv',''):60s}{len(ys):4d}{m:13.5f}{s:9.5f}{sl:+10.5f}")

    print("\n成对重跑（server vs server-new，args.yaml 除路径外完全相同，seed 均为 0）")
    ds = []
    for n in sorted(os.listdir("Pest24_Ablation_Study-server-new")):
        a = f"Pest24_Ablation_Study-server-new/{n}/results.csv"
        b = f"Pest24_Ablation_Study-server/{n}/results.csv"
        if not (os.path.exists(a) and os.path.exists(b)) or n == "yolo11":
            continue
        ma, mb = max(curve(a)), max(curve(b))
        flag = "  (指标列完全相同=复制件)" if abs(ma - mb) < 1e-9 else ""
        if not flag:
            ds.append(ma - mb)
        print(f"  {n:18s} new={ma:.5f} old={mb:.5f}  delta={ma-mb:+.5f}{flag}")
    print(f"\n  真实重跑 n={len(ds)}: mean={st.mean(ds):+.5f} sd={st.stdev(ds):.5f} "
          f"min={min(ds):+.5f} max={max(ds):+.5f} 全正={all(d > 0 for d in ds)}")
    print("\n  MDE(80% power) = 2.8 * sd * sqrt(2/n_seeds)")
    for sd in (0.005, 0.012):
        print(f"    sd={sd}: " + "  ".join(f"n={n}:{2.8*sd*(2/n)**0.5:.4f}" for n in (1, 3, 6, 8)))


if __name__ == "__main__":
    main()