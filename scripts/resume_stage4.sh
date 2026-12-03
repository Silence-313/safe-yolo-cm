#!/usr/bin/env bash
# 在 L20 上从「重训」这一步恢复 stage4。
# 前置产物已存在（Pest24/labels_completed 17,438 个标签、Pest24_train_c、data_completed.yaml），
# 因此跳过共识补全与数据组装，只做重训 + 官方 GT 评测。
set -uo pipefail
cd "$(dirname "$0")/.."

ENV_PREFIX="${ENV_PREFIX:-$HOME/envs/SAFE-yolo-env}"
[ -x "$ENV_PREFIX/bin/python" ] || { echo "[x] 找不到 $ENV_PREFIX/bin/python"; exit 1; }
export PATH="$ENV_PREFIX/bin:$PATH"
export CONDA_PREFIX="$ENV_PREFIX"
export PYTHONPATH="$PWD/ultralytics:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export YOLO_LABEL_CACHE_READONLY=1

LOG=runs/stage4_chain.log
say() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

# 前置检查：缺任何一项都不要往下跑
for need in Pest24/labels_completed Pest24_train_c/images Pest24_train_c/labels \
            Pest24_train_c/train.txt configs/data/splits/segment_v1/data_completed.yaml; do
  [ -e "$need" ] || { say "[x] 缺少前置产物: $need"; exit 1; }
done
n_lab=$(ls Pest24/labels_completed | wc -l)
say "前置产物齐全，补全标签 $n_lab 个"

python - <<'PY' || { say "[x] CUDA 不可用"; exit 1; }
import torch
assert torch.cuda.is_available(), "CUDA 不可用"
print("[env] cuda ok", torch.__version__)
PY

# 清掉重启时留下的空 run 目录，避免与 --name 冲突
rm -rf runs/stage4_completed/stage4_completed_yolo11_s0

say "恢复：用补全标签重训（seed 0，同架构同超参）"
python train.py \
  --model configs/models/yolo11.yaml \
  --data configs/data/splits/segment_v1/data_completed.yaml \
  --name stage4_completed_yolo11_s0 \
  --project "$PWD/runs/stage4_completed" \
  --seed 0 --epochs 50 --imgsz 640 --batch 16 --workers 4 \
  --cache ram --device 0 --optimizer AdamW --lr0 0.0003 \
  --init-from "$PWD/weights/yolo11n.pt" 2>&1 | tee -a "$LOG"
say "重训完成"

say "官方 val GT 评测（基线 vs 补全）"
python tools/eval_size_ap.py \
  --weights runs/stage1_4090/stage1_4090_yolo11_s0/weights/best.pt \
            runs/stage4_completed/stage4_completed_yolo11_s0/weights/best.pt \
  --data-root "$PWD/Pest24" \
  --val-list configs/data/splits/segment_v1/val.txt --num 3911 \
  --imgsz 640 --device 0 --batch 8 --per-class \
  --out results/audit/stage4_vs_baseline.json 2>&1 | tee -a "$LOG"

say "全流程结束"