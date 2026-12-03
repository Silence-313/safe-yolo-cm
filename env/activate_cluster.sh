#!/usr/bin/env bash
# 集群侧激活 SAFE-YOLO 环境（conda-pack 产物）
# 用法：source env/activate_cluster.sh [env_prefix]
#   默认 env_prefix=${HOME}/envs/SAFE-yolo-env
#
# 除了激活 conda 环境，还会设置 PYTHONPATH，使
#   * `import ultralytics` 命中本仓库的 fork（不是 ultralytics/ 这层命名空间包）
#   * `import SBFE / ACSF / TGSF_four` 等顶层包可用
set -u

ENV_PREFIX="${1:-$HOME/envs/SAFE-yolo-env}"

# 仓库根 = 本脚本所在目录的上一级
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [ ! -d "$ENV_PREFIX" ]; then
    echo "[x] 找不到环境目录: $ENV_PREFIX"
    echo "    先解包: mkdir -p \"$ENV_PREFIX\" && tar -xzf SAFE-yolo-env.tar.gz -C \"$ENV_PREFIX\""
    return 1 2>/dev/null || exit 1
fi

# conda-pack 出来的环境，首次使用必须 conda-unpack 改写硬编码前缀
if [ -f "$ENV_PREFIX/bin/conda-unpack" ]; then
    "$ENV_PREFIX/bin/conda-unpack"
fi

# shellcheck disable=SC1091
source "$ENV_PREFIX/bin/activate"

# 顺序很重要：REPO_ROOT/ultralytics 必须在 REPO_ROOT 之前
export PYTHONPATH="$REPO_ROOT/ultralytics:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

echo "[OK] SAFE-YOLO env -> $ENV_PREFIX"
echo "[OK] PYTHONPATH   -> $REPO_ROOT/ultralytics:$REPO_ROOT"
python -c "import torch,sys;print('python',sys.version.split()[0],'| torch',torch.__version__,'| cuda',torch.version.cuda,'| avail',torch.cuda.is_available())"