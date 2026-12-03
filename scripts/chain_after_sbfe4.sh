#!/usr/bin/env bash
# 等 SBFE4 三组种子的训练全部结束后，自动接力：
#   1. 用 3 个独立种子模型在训练集上做共识，补全被漏标的实例
#   2. 组装「补全训练标签 + 官方 val/test」的数据根
#   3. 用补全标签重训同架构、同超参、同种子
#   4. 在官方 val GT 上评测新模型与基线，给出对比
# 评测始终使用官方标注，绝不改动 val/test，保证结果可信。
set -uo pipefail
cd "$(dirname "$0")/.."

ENV_PREFIX="${ENV_PREFIX:-$HOME/envs/SAFE-yolo-env}"
[ -x "$ENV_PREFIX/bin/python" ] || { echo "[x] 找不到 $ENV_PREFIX/bin/python"; exit 1; }
# 注意：绝不在这里跑 conda-unpack。它会重写环境里的所有文件，
# 而 home 目录被 4090 与 L20 两个容器共享，正在训练的任务会读到被改写的文件。
# 环境已解包，无需再执行。
export PATH="$ENV_PREFIX/bin:$PATH"
export CONDA_PREFIX="$ENV_PREFIX"
export PYTHONPATH="$PWD/ultralytics:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export YOLO_LABEL_CACHE_READONLY=1

LOG=runs/stage4_chain.log
mkdir -p runs
say() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

say "等待 SBFE4 训练结束..."
while pgrep -f "train.py --model" >/dev/null 2>&1; do sleep 60; done
say "SBFE4 已结束，GPU 释放"

python - <<'PY' || { echo "[x] 环境异常，终止"; exit 1; }
import torch
assert torch.cuda.is_available(), "CUDA 不可用"
print("[env] cuda ok", torch.__version__)
PY

# ---------- 1. 训练集共识补全 ----------
say "步骤 1/4：训练集共识补全（3 个种子模型，min-support=2）"
python tools/cascade/complete_train_labels.py \
  --weights runs/stage1_4090/stage1_4090_yolo11_s0/weights/best.pt \
            runs/stage1_4090/stage1_4090_yolo11_s1/weights/best.pt \
            runs/stage1_4090/stage1_4090_yolo11_s2/weights/best.pt \
  --data-root "$PWD/Pest24" \
  --train-list configs/data/splits/segment_v1/train.txt \
  --out-labels "$PWD/Pest24/labels_completed" \
  --conf 0.25 --min-support 2 --iou-dup 0.3 \
  --device 0 --batch 16 \
  --stats-out results/audit/label_completion_stats.json 2>&1 | tee -a "$LOG"
say "步骤 1 完成"

# ---------- 2. 组装数据根 ----------
say "步骤 2/4：组装数据根（val/test 保持官方）"
python tools/cascade/make_completed_dataset.py \
  --data-root "$PWD/Pest24" \
  --train-list configs/data/splits/segment_v1/train.txt \
  --completed-labels "$PWD/Pest24/labels_completed" \
  --out-root "$PWD/Pest24_train_c" \
  --out-yaml configs/data/splits/segment_v1/data_completed.yaml 2>&1 | tee -a "$LOG"
say "步骤 2 完成"

# ---------- 3. 重训 ----------
say "步骤 3/4：用补全标签重训（seed 0，同架构同超参）"
python train.py \
  --model configs/models/yolo11.yaml \
  --data configs/data/splits/segment_v1/data_completed.yaml \
  --name stage4_completed_yolo11_s0 \
  --project "$PWD/runs/stage4_completed" \
  --seed 0 --epochs 50 --imgsz 640 --batch 16 --workers 4 \
  --cache ram --device 0 --optimizer AdamW --lr0 0.0003 \
  --init-from "$PWD/weights/yolo11n.pt" 2>&1 | tee -a "$LOG"
say "步骤 3 完成"

# ---------- 4. 官方 GT 评测 ----------
say "步骤 4/4：官方 val GT 评测（基线 vs 补全）"
python tools/eval_size_ap.py \
  --weights runs/stage1_4090/stage1_4090_yolo11_s0/weights/best.pt \
            runs/stage4_completed/stage4_completed_yolo11_s0/weights/best.pt \
  --data-root "$PWD/Pest24" \
  --val-list configs/data/splits/segment_v1/val.txt --num 3911 \
  --imgsz 640 --device 0 --batch 8 --per-class \
  --out results/audit/stage4_vs_baseline.json 2>&1 | tee -a "$LOG"

say "全流程结束"
say "结果：results/audit/stage4_vs_baseline.json"
say "统计：results/audit/label_completion_stats.json"