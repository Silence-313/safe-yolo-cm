#!/usr/bin/env bash
# ============================================================================
# 在 UTM 虚拟机（x86_64 / Ubuntu 20.04 / glibc 2.31）里构建 SAFE-YOLO 运行环境
#
# 关键约束：
#   * /mnt/share 是 9p（mapped-xattr），conda 在上面解包 ncurses terminfo 会触发
#     "Too many levels of symbolic links"，所以 **env 必须建在本地磁盘**，
#     只把 conda-pack 的 tar.gz 产物写到 /mnt/share。
#   * 根盘 60G，清理后约 21G 可用，够 env(~10G)+pkgs(~3G)+tar.gz 临时。
#
# 用法（VM 内）：bash /mnt/share/build_env.sh
# 日志：/mnt/share/_build/build.log
# 产物：/mnt/share/SAFE-yolo-env.tar.gz
# ============================================================================
set -euo pipefail

export PATH="$HOME/miniconda3/bin:$PATH"
ENV_PREFIX="$HOME/safe-yolo-env"
export CONDA_PKGS_DIRS="$HOME/.conda-pkgs-build"
export TMPDIR="$HOME/tmp-build"
export PIP_CACHE_DIR="$HOME/.pipcache"
REQ=/mnt/share/requirements.txt
OUT=/mnt/share/SAFE-yolo-env.tar.gz
MIRROR_PIP=https://pypi.tuna.tsinghua.edu.cn/simple
MIRROR_CONDA=https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main

mkdir -p "$CONDA_PKGS_DIRS" "$TMPDIR" "$PIP_CACHE_DIR"
rm -rf "$ENV_PREFIX"

echo "== [1/6] conda create python=3.10 -> $ENV_PREFIX =="
conda create -y -p "$ENV_PREFIX" --override-channels -c "$MIRROR_CONDA" python=3.10 pip

PY="$ENV_PREFIX/bin/python"
echo "== [2/6] 升级 pip/setuptools/wheel =="
"$PY" -m pip install -q -U pip setuptools wheel -i "$MIRROR_PIP"

echo "== [3/6] 安装 torch 2.5.1 + torchvision 0.20.1 (cu124) =="
"$PY" -m pip install --no-cache-dir -i "$MIRROR_PIP" torch==2.5.1 torchvision==0.20.1

echo "== [4/6] 安装其余依赖 =="
"$PY" -m pip install --no-cache-dir -i "$MIRROR_PIP" -r "$REQ"

echo "== [5/6] 自检 =="
"$PY" - <<'PYEOF'
import torch, torchvision, numpy, cv2, yaml, scipy, psutil, polars, pycocotools, pandas
print("python      :", __import__("sys").version.split()[0])
print("torch       :", torch.__version__, "| built cuda:", torch.version.cuda)
print("torchvision :", torchvision.__version__)
print("numpy       :", numpy.__version__)
print("opencv      :", cv2.__version__)
print("pandas      :", pandas.__version__)
print("cuda avail. :", torch.cuda.is_available(), "(VM 无 GPU，False 正常)")
PYEOF

echo "== [6/6] conda-pack -> $OUT =="
"$HOME/miniconda3/bin/conda" install -y -n base --override-channels \
    -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge conda-pack >/dev/null
rm -f "$OUT"
"$HOME/miniconda3/bin/conda-pack" -p "$ENV_PREFIX" -o "$OUT" --n-threads 2 --ignore-missing-files
ls -lh "$OUT"
echo "== DONE =="
du -sh "$ENV_PREFIX"