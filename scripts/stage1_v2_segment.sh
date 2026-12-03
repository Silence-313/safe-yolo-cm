#!/usr/bin/env bash
# Stage 1: same-capacity V2 ablation on segment-disjoint Pest24.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-python}"
DEVICE="${DEVICE:-0}"
DEFAULT_DATA="$ROOT/configs/data/splits/segment_v1/data_local.yaml"
DATA="${DATA:-$DEFAULT_DATA}"
SEEDS="${SEEDS:-0 1 2}"
MODELS="${MODELS:-yolo11 SBFEv2 ACSFv2}"
EPOCHS="${EPOCHS:-50}"
IMGSZ="${IMGSZ:-640}"  # Pest24 原图 800x600；用 800 可避免下采样
BATCH="${BATCH:-16}"
WORKERS="${WORKERS:-4}"  # 6 核机器留 2 核给主进程与验证
CACHE="${CACHE:-none}"
# 换卡重跑时用 PREFIX/PROJECT 与旧结果隔离，避免同名目录被自动加数字后缀
INIT_FROM="${INIT_FROM:-}"  # 例如 $ROOT/weights/yolo11n.pt；留空则从头训练
PREFIX="${PREFIX:-stage1_segment}"
PROJECT="${PROJECT:-$ROOT/runs/stage1_segment}"

if [[ ! -f "$DATA" ]]; then
  if [[ "$DATA" != "$DEFAULT_DATA" ]]; then
    echo "Custom DATA does not exist: $DATA" >&2
    exit 1
  fi
  "$PY" tools/audit/split_by_segment.py \
    --data-root "$ROOT/Pest24" \
    --output-dir "$ROOT/configs/data/splits/segment_v1" \
    --seed 0 --restarts 30
fi

# Fail before training if a split copied from another machine still contains
# local absolute paths, or if any image is missing.
"$PY" - "$DATA" <<'PY'
from pathlib import Path
import sys
import yaml

config = yaml.safe_load(Path(sys.argv[1]).read_text())
for split in ("train", "val", "test"):
    list_path = Path(config[split])
    if not list_path.is_absolute():
        list_path = Path(config["path"]) / list_path
    lines = [line.strip() for line in list_path.read_text().splitlines() if line.strip()]
    missing = []
    for line in lines:
        image = Path(line)
        if not image.is_absolute() or not image.is_file():
            missing.append(line)
            if len(missing) == 5:
                break
    if missing:
        raise SystemExit(f"{split}: missing/non-absolute image paths, examples: {missing}")
    print(f"preflight {split}: {len(lines)} images OK")
PY

INIT_ARGS=()
if [[ -n "$INIT_FROM" ]]; then
  [[ -f "$INIT_FROM" ]] || { echo "INIT_FROM not found: $INIT_FROM" >&2; exit 1; }
  INIT_ARGS=(--init-from "$INIT_FROM")
  echo "preflight: 预训练初始化 $INIT_FROM"
fi

for SEED in $SEEDS; do
  for MODEL in $MODELS; do
    "$PY" train.py \
      --model "configs/models/${MODEL}.yaml" \
      --data "$DATA" \
      --name "${PREFIX}_${MODEL}_s${SEED}" \
      --project "$PROJECT" \
      --seed "$SEED" --epochs "$EPOCHS" --imgsz "$IMGSZ" \
      --batch "$BATCH" --workers "$WORKERS" --cache "$CACHE" \
      --device "$DEVICE" --optimizer AdamW --lr0 0.0003 \
      ${INIT_ARGS[@]+"${INIT_ARGS[@]}"}
  done
done

# Report mAP50 / mAP50-95 / AP_S / AP_M with the same 640 input for every arm.
