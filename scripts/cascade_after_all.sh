#!/usr/bin/env bash
# 等主链（stage4）彻底空闲后，接力训练裁剪分类器并做级联重打分评测。
# 之所以要等：GPU 只有一张，主链正在做共识补全与重训。
# 用「连续 5 分钟没有相关 python 进程」判断空闲，无论主链成功还是崩溃都会触发。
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

LOG=runs/cascade_chain.log
say() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

say "等待 GPU 空闲（主链结束）..."
idle=0
while [ "$idle" -lt 5 ]; do
  if pgrep -f "train.py --model|complete_train_labels.py|make_completed_dataset.py|eval_size_ap.py" >/dev/null 2>&1; then
    idle=0
  else
    idle=$((idle + 1))
    say "空闲计数 $idle/5"
  fi
  sleep 60
done
say "GPU 空闲，开始级联实验"

# ---------- 1. 训练物种分类器 ----------
say "步骤 1/2：训练 24 类裁剪分类器（ResNet18 / ImageNet 初始化）"
python tools/cascade/train_cls.py \
  --data-root "$PWD/Pest24" \
  --train-list configs/data/splits/segment_v1/train.txt \
  --out runs/cls24/resnet18_best.pt \
  --size 96 --pad 0.25 --epochs 8 --batch 256 --workers 4 \
  --lr 0.001 --device 0 --seed 0 2>&1 | tee -a "$LOG"
say "步骤 1 完成"

# ---------- 2. 级联重打分 + 官方 GT 评测 ----------
say "步骤 2/2：级联重打分，在官方 val GT 上评测"
python tools/cascade/apply_cascade.py \
  --cls runs/cls24/resnet18_best.pt \
  --baseline-weights runs/stage1_4090/stage1_4090_yolo11_s0/weights/best.pt \
  --data-root "$PWD/Pest24" \
  --val-list configs/data/splits/segment_v1/val.txt --num 3911 \
  --imgsz 640 --device 0 --batch 8 \
  --modes gate blend --taus 0.3 0.4 0.5 0.6 --ws 0.7 0.85 \
  --out results/audit/cascade_results.json 2>&1 | tee -a "$LOG"

say "全流程结束"
say "结果：results/audit/cascade_results.json"