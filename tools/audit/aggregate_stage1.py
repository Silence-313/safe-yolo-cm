"""汇总 stage1 三臂 × 多种子的训练与尺寸分层指标，输出 mean±std。

用法：
    python tools/audit/aggregate_stage1.py --runs runs/stage1_segment \
        --audit-dir results/audit --markdown

训练指标取自各 run 的 results.csv（best epoch），尺寸指标取自
results/audit/*size_ap*.json（同一个权重的记录以最后一次为准）。
"""

import argparse
import csv
import json
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

RUN_RE = re.compile(r"^(?P<arm>.+)_s(?P<seed>\d+)$")


def read_train_metrics(run_dir: Path):
    rows = list(csv.DictReader(open(run_dir / "results.csv")))
    if not rows:
        return None
    rows = [{k.strip(): v for k, v in r.items()} for r in rows]
    k95 = next(k for k in rows[0] if "mAP50-95" in k)
    k50 = next(k for k in rows[0] if "mAP50" in k and "95" not in k)
    best = max(rows, key=lambda r: float(r[k95]))
    return {
        "mAP50-95": float(best[k95]),
        "mAP50": float(best[k50]),
        "epoch": int(float(best["epoch"])),
        "final": float(rows[-1][k95]),
    }


def read_size_ap(audit_dir: Path, prefix: str = ""):
    found = {}
    for path in sorted(audit_dir.glob("*.json")):
        data = json.loads(path.read_text())
        if isinstance(data, dict):
            data = [data]
        for item in data:
            weights = str(item.get("weights", ""))
            match = re.search(r"(?P<run>[^/]+_s\d+)/weights/", weights)
            if not match or "/_" in weights.replace("/weights/", "/") and "_FAILED" in weights:
                continue
            if "AP" not in item:
                continue
            ap = item.get("AP") or {}
            run_name = match.group("run")
            if prefix and run_name.startswith(prefix):
                run_name = run_name[len(prefix):]
            found.setdefault(run_name, {})[int(item.get("num", 0))] = {
                "imgsz": item.get("imgsz"),
                "AP": ap.get("all", float("nan")),
                "AP_S": ap.get("small", float("nan")),
                "AP_M": ap.get("medium", float("nan")),
            }
    # 同一权重可能被 800 张子集和完整 val 各评过一次；只保留图片数最多的一份，
    # 丢弃小样本结论，避免静默混用两种口径。
    picked, conflicts = {}, []
    for run_name, per_num in found.items():
        best_num = max(per_num)
        picked[run_name] = dict(per_num[best_num], num=best_num)
        if len(per_num) > 1:
            conflicts.append((run_name, sorted(per_num), best_num))
    return picked, conflicts


def agg(values):
    values = [v for v in values if v == v]
    if not values:
        return float("nan"), float("nan"), 0
    if len(values) == 1:
        return values[0], 0.0, 1
    return st.mean(values), st.stdev(values), len(values)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", default=["runs/stage1_segment"],
                        help="可给多个目录，例如 SBFE4 的 seed0 与 seed1/2 在不同 stage 下")
    parser.add_argument("--audit-dir", default="results/audit")
    parser.add_argument("--markdown", action="store_true")
    parser.add_argument("--allow-partial", action="store_true",
                        help="把未跑满 epochs 的 run 也算进来（默认跳过，避免把中途结果当成最终值）")
    args = parser.parse_args()

    runs, names = {}, {}
    run_dirs = []
    for root in args.runs:
        prefix = f"{Path(root).name}_"
        run_dirs.extend((prefix, d) for d in sorted(Path(root).glob("*_s*")))
    for prefix, run_dir in run_dirs:
        name = run_dir.name
        if name.startswith(prefix):
            name = name[len(prefix):]
        match = RUN_RE.match(name)
        if not match or not (run_dir / "results.csv").is_file():
            continue
        # 完成度检查：results.csv 行数必须达到 args.yaml 里的 epochs，
        # 否则是仍在训练的 run，其指标不能参与最终均值
        if not args.allow_partial:
            import csv as _csv
            import yaml as _yaml

            try:
                n_ep = int(_yaml.safe_load(open(run_dir / "args.yaml"))["epochs"])
            except Exception:
                n_ep = None
            n_done = sum(1 for _ in _csv.DictReader(open(run_dir / "results.csv")))
            if n_ep and n_done < n_ep:
                print(f"[skip] {run_dir.name}: 仅完成 {n_done}/{n_ep} 轮（训练中）", file=sys.stderr)
                continue
        if run_dir.name.startswith("_") or "FAILED" in run_dir.name.upper():
            print(f"[info] 跳过归档/失败目录: {run_dir.name}", file=sys.stderr)
            continue
        key = (match.group("arm"), int(match.group("seed")))
        if key in runs:
            # Ultralytics 在目录已存在时会写 _s02 之类的后缀，会被解析成和 _s2 相同的种子。
            # 这里不猜是哪一次，显式告警并要求手动改名。
            print(
                f"[warn] 两个目录解析为同一 (arm, seed)={key}: "
                f"{names[key]} 与 {run_dir.name}；已保留前者，后者被忽略。"
                "请把目录改成唯一的 *_s<seed> 后重跑。",
                file=sys.stderr,
            )
            continue
        runs[key] = read_train_metrics(run_dir)
        names[key] = run_dir.name

    # 失败的 run（训练中断、发散）会严重污染均值，必须在统计前剔除。
    by_arm = defaultdict(list)
    for (arm, seed), metrics in runs.items():
        by_arm[arm].append((seed, metrics))
    failed = []
    for arm, items in by_arm.items():
        med = st.median(m["mAP50-95"] for _, m in items)
        for seed, m in items:
            if m["mAP50-95"] < 0.5 * med:
                failed.append((arm, seed, m["mAP50-95"], med))
    for arm, seed, value, med in failed:
        print(
            f"[warn] 剔除失败 run: {arm}_s{seed} mAP50-95={value:.4f} < 50% 中位数 {med:.4f}",
            file=sys.stderr,
        )
        runs.pop((arm, seed), None)

    seeds_seen = defaultdict(list)
    for arm, seed in runs:
        seeds_seen[(arm, seed)].append(seed)
    size_ap, conflicts = read_size_ap(Path(args.audit_dir), prefix)
    for run_name, nums, best in conflicts:
        print(
            f"[warn] {run_name}: 发现多份不同规模的评测 {nums}，采用 num={best}",
            file=sys.stderr,
        )
    legacy = [k for k, v in size_ap.items() if v.get("num", 0) == 0]
    if legacy:
        print(
            f"[warn] {len(legacy)} 条记录缺少 num 字段（旧版 eval 产物），"
            "无法判断其验证集规模，请用新版 eval_size_ap.py 重跑："
            + ", ".join(sorted(legacy)[:4]),
            file=sys.stderr,
        )
    arms = sorted({arm for arm, _ in runs})
    seeds = sorted({seed for _, seed in runs})

    header = (
        f"{'arm':<10}{'seed':>5}{'mAP50':>9}{'mAP50-95':>10}{'best_ep':>9}"
        f"{'AP':>8}{'AP_S':>8}{'AP_M':>8}{'imgsz':>7}"
    )
    print(header)
    print("-" * len(header))
    for arm in arms:
        for seed in seeds:
            metrics = runs.get((arm, seed))
            if not metrics:
                continue
            size = size_ap.get(f"{arm}_s{seed}", {})
            print(
                f"{arm:<10}{seed:>5}{metrics['mAP50']:>9.4f}{metrics['mAP50-95']:>10.4f}"
                f"{metrics['epoch']:>9}{size.get('AP', float('nan')):>8.4f}"
                f"{size.get('AP_S', float('nan')):>8.4f}{size.get('AP_M', float('nan')):>8.4f}"
                f"{(size.get('imgsz') or '-'):>7}"
            )

    imgs = {v.get("imgsz") for v in size_ap.values() if v.get("imgsz")}
    if imgs:
        print(f"\n[note] AP/AP_S/AP_M 的评测 imgsz={sorted(imgs)}；"
              f"mAP50/mAP50-95 取自 results.csv（训练期在训练 imgsz 上验证），两者不可混引。", file=sys.stderr)

    print()
    summary = {}
    for arm in arms:
        per_seed = [runs[(arm, s)] for s in seeds if (arm, s) in runs]
        if not per_seed:
            continue
        row = {}
        for key in ("mAP50", "mAP50-95"):
            row[key] = agg([m[key] for m in per_seed])
        row["AP"] = agg([size_ap[f"{arm}_s{s}"]["AP"] for s in seeds if f"{arm}_s{s}" in size_ap])
        row["AP_S"] = agg([size_ap[f"{arm}_s{s}"]["AP_S"] for s in seeds if f"{arm}_s{s}" in size_ap])
        row["AP_M"] = agg([size_ap[f"{arm}_s{s}"]["AP_M"] for s in seeds if f"{arm}_s{s}" in size_ap])
        summary[arm] = row
        parts = [f"{arm:<10} n={len(per_seed)}"]
        for key, label in (("mAP50-95", "mAP50-95"), ("AP", "AP"), ("AP_S", "AP_S"), ("AP_M", "AP_M")):
            mean, std, _ = row[key]
            parts.append(f"{label}={mean:.4f}±{std:.4f}" if mean == mean else f"{label}=n/a")
        print("  ".join(parts))

    if len(summary) > 1 and "yolo11" in summary:
        print("\n相对基线（yolo11 均值）:")
        for arm, row in summary.items():
            if arm == "yolo11":
                continue
            deltas = []
            for key in ("mAP50-95", "AP", "AP_S", "AP_M"):
                base_mean = summary["yolo11"][key][0]
                mean = row[key][0]
                if mean == mean and base_mean == base_mean:
                    deltas.append(f"Δ{key}={mean - base_mean:+.4f}")
            print(f"  {arm:<10} " + "  ".join(deltas))

    if args.markdown:
        print("\n| arm | seeds | mAP50-95 | AP | AP_S | AP_M |")
        print("|---|---:|---:|---:|---:|---:|")
        for arm, row in summary.items():
            cells = []
            for key in ("mAP50-95", "AP", "AP_S", "AP_M"):
                mean, std, n = row[key]
                cells.append(f"{mean:.4f}±{std:.4f}" if n > 1 else (f"{mean:.4f}" if mean == mean else "—"))
            print(f"| {arm} | {len([s for s in seeds if (arm, s) in runs])} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()