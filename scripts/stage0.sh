#!/usr/bin/env bash
# ============================================================================
# Stage 0：容量对照实验
#
# 目的：在完全相同的协议下比较 YOLO11n 与 YOLO11x。
#       若 x 追平/超过此前 ACSF4 的分数，说明此前"模块涨点"实为容量效应。
#
# 用法：
#   bash scripts/stage0.sh                 # 默认 1 个种子，n 和 x 各一次
#   SEEDS="0 1 2" bash scripts/stage0.sh   # 3 个种子（耗时 ×3）
#   SKIP_X=1 bash scripts/stage0.sh        # 只跑小模型，先看协议是否正常
#
# 可覆盖：DATA / EPOCHS / IMGSZ / BATCH / WORKERS / CACHE / DEVICE
# ============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source "$ROOT/env/activate_cluster.sh"

DATA="${DATA:-$(python -c "import yaml;print(yaml.safe_load(open('$ROOT/configs/data/Pest24.yaml'))['path'])")}"
EPOCHS="${EPOCHS:-30}"
IMGSZ="${IMGSZ:-800}"
BATCH="${BATCH:-32}"
WORKERS="${WORKERS:-8}"
CACHE="${CACHE:-ram}"
DEVICE="${DEVICE:-0}"
SEEDS="${SEEDS:-0}"
SKIP_X="${SKIP_X:-0}"

echo "=============================================================="
echo " Stage 0   epochs=$EPOCHS imgsz=$IMGSZ batch=$BATCH workers=$WORKERS"
echo "           cache=$CACHE seeds='$SEEDS' device=$DEVICE"
echo "=============================================================="

run_model() {
    local cfg="$1" tag="$2"
    for s in $SEEDS; do
        local name="${tag}_s${s}"
        echo
        echo ">>> [$name] $(date '+%F %T')"
        python train.py \
            --model "$cfg" \
            --data "$ROOT/configs/data/Pest24.yaml" \
            --name "$name" --seed "$s" \
            --epochs "$EPOCHS" --imgsz "$IMGSZ" --batch "$BATCH" \
            --workers "$WORKERS" --cache "$CACHE" --device "$DEVICE" \
            --project "$ROOT/runs"

        echo ">>> [$name] 尺寸分层评测"
        python tools/eval_size_ap.py \
            --weights "$ROOT/runs/$name/weights/best.pt" \
            --data-root "$DATA" --num 800 --device "$DEVICE" \
            || echo "[!] 评测失败，训练结果保留在 runs/$name"
    done
}

# 小模型：协议基线
run_model "configs/models/yolo11.yaml" "n800"

# 大模型：容量对照
if [ "$SKIP_X" != "1" ]; then
    run_model "yolo11x.yaml" "x800"
fi

echo
echo "=============================================================="
echo " 完成。结果汇总："
python - "$ROOT" <<'PYEOF'
import csv, sys, pathlib
root = pathlib.Path(sys.argv[1])
for d in sorted(root.glob("runs/*_s*/results.csv")):
    rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(open(d))]
    if not rows:
        continue
    k95 = next(k for k in rows[0] if "mAP50-95" in k)
    k50 = next(k for k in rows[0] if "mAP50" in k and "95" not in k)
    best = max(rows, key=lambda r: float(r[k95]))
    print(f"  {d.parent.name:10s} best mAP50-95={float(best[k95]):.4f} @ep{best['epoch'].strip():>3s} "
          f"| mAP50={float(best[k50]):.4f} | last={float(rows[-1][k95]):.4f}")
PYEOF
echo "=============================================================="