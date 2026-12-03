#!/usr/bin/env bash
# 对 VisDrone 上训练好的每个 run 做带 ignore_regions(iscrowd) 的完整 COCO 评测。
#
# 与 results.csv 里的 mAP50-95 的区别：
#   - 走 tools/eval_size_ap.py，GT 里把 ignore_regions 注入为 iscrowd=1，
#     落在忽略区域的检测既不算 TP 也不算 FP（results.csv 的 Ultralytics 指标做不到这点）
#   - maxDets=500（VisDrone 单图最多 902 个目标，COCO 默认 100 会截断召回）
#   - 额外给出 AP_S / AP_M / AP_L，小目标模块的效果应优先体现在 AP_S
#
# 用法：
#   DEVICE=0 ./scripts/visdrone_eval_all.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PATH="$HOME/envs/SAFE-yolo-env/bin:$PATH"
export PYTHONPATH="$PWD/ultralytics:$PWD${PYTHONPATH:+:$PYTHONPATH}"
PY="${PYTHON:-$HOME/envs/SAFE-yolo-env/bin/python}"

DEVICE="${DEVICE:-0}"
RUNS="${RUNS:-$ROOT/runs/visdrone}"
OUT="${OUT:-$ROOT/results/audit/visdrone_eval}"
SPLIT="${SPLIT:-val}"
DATA="${DATA:-$ROOT/data/visdrone}"
NUM="${NUM:-0}"          # 0 = 该 split 全部
EPOCHS="${EPOCHS:-50}"
IMGSZ="${IMGSZ:-640}"    # 评测分辨率，需与训练一致
SHARD_INDEX="${SHARD_INDEX:-0}"
SHARD_TOTAL="${SHARD_TOTAL:-1}"
ONLY_RUNS="${ONLY_RUNS:-}"   # 空格分隔的 run 名；设置后只评这些（用于补齐漏评）
# 数据集相关（默认 VisDrone；换数据集时显式传）
NAMES_YAML="${NAMES_YAML:-$ROOT/configs/data/splits/visdrone/data_local.yaml}"
IGNORE_DIR="${IGNORE_DIR:-$DATA/ignore}"

mkdir -p "$OUT"
LIST="$DATA/${SPLIT}.txt"
[[ -f "$LIST" ]] || { echo "缺 $LIST" >&2; exit 1; }
[[ "$NUM" -eq 0 ]] && NUM=$(grep -c . "$LIST")

echo "评测 split=$SPLIT  图像数=$NUM  输出=$OUT"

IGNORE_ARG=()
[[ -d "$IGNORE_DIR" ]] && IGNORE_ARG=(--ignore-dir "$IGNORE_DIR") \
  || echo "[info] 无忽略区目录 $IGNORE_DIR，按无 iscrowd 评测"

shopt -s nullglob
# 分片：按 run 名排序后取模，训练结束后三台机器可并行评测同一批结果
mapfile -t ALL < <(ls -d "$RUNS"/*/ 2>/dev/null | sort)
idx=0
for d in "${ALL[@]}"; do
  if [[ -n "$ONLY_RUNS" ]] && ! grep -qw "$(basename "$d")" <<< "$ONLY_RUNS"; then
    idx=$((idx + 1)); continue
  fi
  if [[ -z "$ONLY_RUNS" ]] && [[ $((idx % SHARD_TOTAL)) -ne "$SHARD_INDEX" ]]; then
    idx=$((idx + 1))
    continue
  fi
  idx=$((idx + 1))
  name="$(basename "$d")"
  w="$d/weights/best.pt"
  [[ -f "$w" ]] || { echo "[skip] $name 无 best.pt"; continue; }

  # 只评跑满的 run
  rows=$(($(wc -l < "$d/results.csv" 2>/dev/null || echo 1) - 1))
  if [[ "$rows" -lt "$EPOCHS" ]]; then
    echo "[skip] $name 仅 $rows/$EPOCHS 轮"
    continue
  fi

  dst="$OUT/${name}.json"
  if [[ -f "$dst" ]]; then
    echo "[skip] $name 已评测"
    continue
  fi

  echo "[eval] $name  $(date '+%H:%M:%S')"
  "$PY" tools/eval_size_ap.py \
    --weights "$w" \
    --val-list "$LIST" \
    --img-dir "$DATA/images" \
    --label-dir "$DATA/labels" \
    ${IGNORE_ARG[@]+"${IGNORE_ARG[@]}"} \
    --num "$NUM" --imgsz "${IMGSZ:-640}" --batch 16 --device "$DEVICE" \
    --max-dets 500 \
    --names-yaml "$NAMES_YAML" \
    --out "$dst" \
    > "$OUT/${name}.log" 2>&1 \
    && echo "[done] $name" \
    || echo "[FAIL] $name 见 $OUT/${name}.log"
done
echo "=== 评测完成 $(date '+%H:%M:%S') ==="