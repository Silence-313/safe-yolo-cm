#!/usr/bin/env bash
# ============================================================================
# 在集群上批量提交消融实验（Slurm 数组或顺序执行两种模式）
#
# 用法:
#   bash scripts/submit_array.sh                 # 顺序跑 EXPERIMENTS 里全部
#   MODE=slurm bash scripts/submit_array.sh      # 生成 sbatch 脚本并提交
#
# 编辑下面两个数组即可增删实验。每个实验 = 1 个 model 配置 + 1 个名字 + 1 个种子。
# ============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

DATA="${DATA:-/public/home/zhaozhiyao/SAFE-yolo/Pest24}"
IMGSZ="${IMGSZ:-800}"
EPOCHS="${EPOCHS:-50}"
BATCH="${BATCH:-16}"
DEVICE="${DEVICE:-0}"
SEEDS="${SEEDS:-0 1 2}"
MODE="${MODE:-local}"

# 名字|配置（相对 ROOT）
EXPERIMENTS=(
  "base_yolo11n|configs/models/yolo11.yaml"
  # "acsf4|configs/models/ACSF4.yaml"
  # "acsf3|configs/models/ACSF3_only.yaml"
  # "p2p5_4scale|configs/models/P2P5_4scale.yaml"
)

run_one() {
    local name="$1" cfg="$2" seed="$3"
    echo ">>> [$name] seed=$seed cfg=$cfg"
    python train.py \
        --model "$cfg" \
        --data "$ROOT/configs/data/Pest24.yaml" \
        --name "${name}_s${seed}" \
        --seed "$seed" \
        --epochs "$EPOCHS" \
        --imgsz "$IMGSZ" \
        --batch "$BATCH" \
        --device "$DEVICE" \
        --project "$ROOT/runs"
}

for item in "${EXPERIMENTS[@]}"; do
    name="${item%%|*}"; cfg="${item##*|}"
    for s in $SEEDS; do
        if [ "$MODE" = "slurm" ]; then
            sbatch --job-name="${name}_s${s}" \
                   --gres=gpu:1 --cpus-per-task=8 --mem=32G \
                   --wrap="cd $ROOT && source env/activate_cluster.sh && bash -lc 'python train.py --model $cfg --name ${name}_s${s} --seed $s --epochs $EPOCHS --imgsz $IMGSZ --batch $BATCH --device 0 --project $ROOT/runs'"
        else
            run_one "$name" "$cfg" "$s"
        fi
    done
done

echo "[done] DATA=$DATA  (数据集根目录只用于提示，实际路径由 configs/data/Pest24.yaml 决定)"