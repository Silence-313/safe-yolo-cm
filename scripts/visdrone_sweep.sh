#!/usr/bin/env bash
# VisDrone2019-DET 模块普查：同一协议下跑所有创新模块，3 种子。
#
# 与 Pest24 时期的关键差别：
#   1. 数据换成 VisDrone（8,629 图 / 457k 框 / 10 类），标注带 ignore_regions，
#      评测时按 iscrowd 处理，消除「漏标被当假阳性」这个病根。
#   2. 目标更小（64% 目标边长 <32px），模块若真有效，差异应先在 AP_S 上出现。
#   3. cache=none：VisDrone 原图 1400x1050，解码后约 37GB，ram 缓存会打爆小内存机器。
#
# 用法（在 tmux 里跑）：
#   MODELS="yolo11" SEEDS="0 1 2" DEVICE=0 ./scripts/visdrone_sweep.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PATH="$HOME/envs/SAFE-yolo-env/bin:$PATH"
export PYTHONPATH="$PWD/ultralytics:$PWD${PYTHONPATH:+:$PYTHONPATH}"
PY="${PYTHON:-$HOME/envs/SAFE-yolo-env/bin/python}"

DATA="${DATA:-$ROOT/configs/data/splits/visdrone/data_local.yaml}"
DEVICE="${DEVICE:-0}"
SEEDS="${SEEDS:-0 1 2}"
MODELS="${MODELS:-yolo11}"
EPOCHS="${EPOCHS:-50}"
IMGSZ="${IMGSZ:-640}"
MODEL_SCALE="${MODEL_SCALE:-}"   # 容量对照用（如 s），需与 INIT_FROM 的 .pt 尺度一致
BATCH="${BATCH:-16}"
WORKERS="${WORKERS:-4}"
CACHE="${CACHE:-none}"
INIT_FROM="${INIT_FROM:-$ROOT/weights/yolo11n.pt}"
PREFIX="${PREFIX:-vsd}"
PROJECT="${PROJECT:-$ROOT/runs/visdrone}"

[[ -f "$DATA" ]] || { echo "缺数据配置: $DATA" >&2; exit 1; }
[[ -f "$INIT_FROM" ]] || { echo "缺预训练权重: $INIT_FROM" >&2; exit 1; }
mkdir -p "$PROJECT"

echo "=== 配置 ==="
echo "GPU=$DEVICE  模型=$MODELS  种子=$SEEDS  epochs=$EPOCHS  imgsz=$IMGSZ  batch=$BATCH"
echo "初始化=$INIT_FROM"
echo "输出=$PROJECT"

for MODEL in $MODELS; do
  for SEED in $SEEDS; do
    NAME="${PREFIX}_${MODEL}_s${SEED}"
    if [[ -f "$PROJECT/$NAME/results.csv" ]]; then
      ROWS=$(($(wc -l < "$PROJECT/$NAME/results.csv") - 1))
      if [[ "$ROWS" -ge "$EPOCHS" ]]; then
        echo "[skip] $NAME 已完成 $ROWS 轮"
        continue
      fi
    fi
    echo "[run ] $NAME  $(date '+%H:%M:%S')"
    "$PY" train.py \
      --model "configs/models/${MODEL}.yaml" \
      --data "$DATA" \
      --name "$NAME" \
      --project "$PROJECT" \
      --seed "$SEED" --epochs "$EPOCHS" --imgsz "$IMGSZ" \
      --batch "$BATCH" --workers "$WORKERS" --cache "$CACHE" \
      --device "$DEVICE" --optimizer AdamW --lr0 0.0003 \
      --init-from "$INIT_FROM" \
      ${MODEL_SCALE:+--model-scale "$MODEL_SCALE"} \
      > "$PROJECT/${NAME}.log" 2>&1 \
      && echo "[done] $NAME  $(date '+%H:%M:%S')" \
      || echo "[FAIL] $NAME 见 $PROJECT/${NAME}.log"
  done
done
echo "=== 本机任务结束 $(date '+%H:%M:%S') ==="