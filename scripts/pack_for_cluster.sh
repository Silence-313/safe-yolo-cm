#!/usr/bin/env bash
# ============================================================================
# 打包上传集群用的两个产物 + 校验清单
#
# 用法：bash scripts/pack_for_cluster.sh
# 产物：../SAFE-yolo-dist/
#         SAFE-yolo-code-<日期>.tar.gz
#         SAFE-yolo-env.tar.gz          （从 VM 共享目录复制）
#         MANIFEST.sha256
#
# 环境 tarball 由 env/build_env.sh 在 VM 里生成，默认在
#   ~/Desktop/vscode/VLA_learning/SAFE-yolo-env.tar.gz
# 可用环境变量覆盖：ENV_TGZ=/path/to/SAFE-yolo-env.tar.gz
# ============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST="$(cd "$ROOT/.." && pwd)/SAFE-yolo-dist"
STAMP="$(date +%Y%m%d)"
ENV_TGZ="${ENV_TGZ:-$HOME/Desktop/vscode/VLA_learning/SAFE-yolo-env.tar.gz}"

mkdir -p "$DIST"

echo "== [1/3] 打包代码 =="
CODE_TGZ="$DIST/SAFE-yolo-code-$STAMP.tar.gz"
# macOS 的 bsdtar 默认会把 com.apple.provenance 等扩展属性写进 pax 头，
# Linux 的 GNU tar 解包时会刷屏 "Ignoring unknown extended header keyword"。
# 加 --no-xattrs + COPYFILE_DISABLE 关掉，产物与 Linux 上打的一致。
COPYFILE_DISABLE=1 tar --no-xattrs -czf "$CODE_TGZ" \
    -C "$(dirname "$ROOT")" \
    --exclude='__pycache__' --exclude='*.pyc' --exclude='.DS_Store' \
    --exclude='runs' --exclude='Pest24' --exclude='*.pt' --exclude='*.tar.gz' \
    "$(basename "$ROOT")"
ls -lh "$CODE_TGZ"

echo "== [2/3] 复制环境包 =="
if [ -f "$ENV_TGZ" ]; then
    cp -f "$ENV_TGZ" "$DIST/SAFE-yolo-env.tar.gz"
    ls -lh "$DIST/SAFE-yolo-env.tar.gz"
else
    echo "[!] 找不到 $ENV_TGZ —— 环境包请手动拷贝到 $DIST/"
fi

echo "== [3/3] 生成校验清单 =="
cd "$DIST"
: > MANIFEST.sha256
for f in SAFE-yolo-code-*.tar.gz SAFE-yolo-env.tar.gz; do
    [ -f "$f" ] && sha256sum "$f" >> MANIFEST.sha256
done
cat MANIFEST.sha256

echo
echo "== 完成 =="
echo "目录: $DIST"
du -sh "$DIST"