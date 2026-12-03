"""按类别汇总 AP（跨种子取均值），支持多个评测目录与可选基线对照。

先跑评测（--per-class 才会写 AP_per_class）：
    python tools/eval_size_ap.py --weights ... --num 3911 --imgsz 640 --per-class \
        --out results/audit/stage2_screen/4scale.json

再汇总（可以给多个目录，把基线和新模型放在一起）：
    python tools/audit/per_class_report.py \
        --audit-dir results/audit results/audit/stage2_screen \
        --baseline yolo11

没有基线时就只打印各类 AP 绝对值。
"""

import argparse
import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

RUN_RE = re.compile(r"(?P<run>[^/]+)/weights/")
SEED_RE = re.compile(r"_s\d+$")
# stage<数字>_<项目名>_<模型名>；模型名本身可能带下划线（yolo11_4scale、SBFE+ACSF-4）
PREFIX_RE = re.compile(r"^stage\d+_[^_]+_(?P<arm>.+)$")


def arm_of(weights_path):
    match = RUN_RE.search(str(weights_path))
    if not match:
        return None
    run = SEED_RE.sub("", match.group("run"))
    if run.startswith("_") or "FAILED" in run.upper():
        return None
    prefixed = PREFIX_RE.match(run)
    return prefixed.group("arm") if prefixed else run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-dir", nargs="+", default=["results/audit"])
    parser.add_argument("--audit-file", nargs="*", default=None, help="只读这些文件名；缺省读目录下全部 json")
    parser.add_argument("--baseline", default="yolo11")
    parser.add_argument("--metric", default="AP", choices=["AP", "AP50"], help="IoU=0.5:0.95 或仅 0.5")
    args = parser.parse_args()

    key = "AP_per_class" if args.metric == "AP" else "AP50_per_class"
    files = []
    for directory in args.audit_dir:
        directory = Path(directory)
        if not directory.is_dir():
            continue
        if args.audit_file:
            files += [directory / name for name in args.audit_file if (directory / name).is_file()]
        else:
            files += sorted(directory.glob("*.json"))

    table = defaultdict(lambda: defaultdict(list))
    for path in files:
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        for item in data if isinstance(data, list) else [data]:
            per_class = item.get(key)
            if not per_class:
                continue
            arm = arm_of(item.get("weights", ""))
            if not arm:
                continue
            for name, value in per_class.items():
                if value is not None and value == value and value >= 0:
                    table[arm][name].append(value)

    if not table:
        raise SystemExit(f"没有找到含 {key} 的记录：请用 --per-class 重新评测，并确认目录/文件名")

    arms = sorted(table, key=lambda a: (a != args.baseline, a))
    classes = sorted({c for arm in table for c in table[arm]})
    has_base = args.baseline in table
    others = [a for a in arms if a != args.baseline]

    def mean_sd(arm, cls):
        values = table[arm].get(cls, [])
        if not values:
            return None, None, 0
        return st.mean(values), (st.stdev(values) if len(values) > 1 else 0.0), len(values)

    header = f"{'class':<28}{'base':>8}{'n':>3}"
    for arm in others:
        header += f"{(arm + ' Δ'):>20}"
    print(header)
    print("-" * len(header))

    rows = []
    for cls in classes:
        if has_base:
            base_mean, _, base_n = mean_sd(args.baseline, cls)
            if base_mean is None:
                continue
        else:
            ref = others[0] if others else None
            values = table[ref].get(cls, []) if ref else []
            if not values:
                continue
            base_mean, base_n = st.mean(values), len(values)
        row = {"class": cls, "base": base_mean, "base_n": base_n, "cells": []}
        for arm in others:
            m, sd, _ = mean_sd(arm, cls)
            if m is None:
                row["cells"].append("n/a")
            elif has_base:
                row["cells"].append(f"{m - base_mean:+.4f}±{sd:.4f}")
            else:
                row["cells"].append(f"{m:.4f}")
        rows.append(row)

    rows.sort(key=lambda r: (r["base"] if r["base"] == r["base"] else 9))
    for row in rows:
        line = f"{row['class']:<28}{row['base']:>8.4f}{row['base_n']:>3}"
        for cell in row["cells"]:
            line += f"{cell:>20}"
        print(line)

    print()
    if not has_base:
        label = "AP(0.5:0.95)" if args.metric == "AP" else "AP50"
        print(f"[info] 未找到基线 '{args.baseline}'，上表为各类 {label} 绝对值")
        return

    for arm in others:
        deltas = [st.mean(table[arm][row["class"]]) - row["base"] for row in rows if table[arm].get(row["class"])]
        if not deltas:
            print(f"{arm}: 无可比类别")
            continue
        gains = sum(1 for d in deltas if d > 0)
        print(
            f"{arm}: 相对 {args.baseline} 有提升的类别 {gains}/{len(deltas)}，"
            f"平均 Δ={st.mean(deltas):+.4f}，最好 {max(deltas):+.4f}，最差 {min(deltas):+.4f}"
        )


if __name__ == "__main__":
    main()