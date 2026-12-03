# 运行环境说明（SAFE-yolo-env）

## 产物

| 项 | 值 |
|---|---|
| 文件 | `/mnt/share/SAFE-yolo-env.tar.gz`（= 宿主机 `~/Desktop/vscode/VLA_learning/SAFE-yolo-env.tar.gz`） |
| 大小 | 3.1 GB（解包后 5.9 GB） |
| sha256 | `a80131064001058b41dd8e1244ba295e6d879caf98e61f9b6f5edd79c9e2197d` |
| 构建时间 | 2026-11-25 00:25 |
| 构建机 | UTM 虚拟机 `Linux`（x86_64 / Ubuntu 20.04.6 / glibc 2.31 / 4 核 8 G） |
| 构建脚本 | `env/build_env.sh`（可原样重跑） |

## 版本清单

| 组件 | 版本 |
|---|---|
| Python | 3.10.22 |
| torch | 2.5.1+cu124（`torch.version.cuda == 12.4`） |
| torchvision | 0.20.1+cu124 |
| numpy | 1.26.4 |
| opencv | 4.10.0（headless） |
| pandas / scipy / matplotlib | 2.3.3 / 1.15.3 / 3.9.4 |
| pycocotools | 2.0.11 |
| ultralytics (fork) | 8.4.9（源码在 `ultralytics/`，不走 pip） |

## 集群侧使用

```bash
mkdir -p ~/envs/SAFE-yolo-env
tar -xzf SAFE-yolo-env.tar.gz -C ~/envs/SAFE-yolo-env
source env/activate_cluster.sh          # 内部会先执行一次 conda-unpack
```

`conda-unpack` 只需在解包后跑一次（`activate_cluster.sh` 已包含，重复执行无害）。
它把环境里写死的构建机前缀 `$HOME/safe-yolo-env` 改写成实际路径。

## ⚠️ 唯一的兼容性前提：集群 glibc ≥ 2.31

环境是在 **Ubuntu 20.04（glibc 2.31）** 上构建的，`torch` 的 `.so` 依赖
`GLIBC_2.29` ~ `GLIBC_2.31` 的符号。

- 集群若 ≥ Ubuntu 20.04 / Debian 11 / RHEL 8+（glibc 2.28+）→ **可用**
- 集群若是 **CentOS 7 / glibc 2.17** → **不可用**，会报
  `version 'GLIBC_2.29' not found`，需要在更老的镜像里重建

上集群后第一条命令就先验证：

```bash
ldd --version | head -1        # 需要 >= 2.31（至少 >= 2.28）
~/envs/SAFE-yolo-env/bin/python -c "import torch;print(torch.__version__, torch.version.cuda)"
```

## GPU 兼容性

torch 是 cu124 构建（自带 CUDA 运行时，不依赖集群的 CUDA toolkit）。
集群驱动 **570.124.06** 支持 CUDA 12.8，对 12.4 的 wheel **向下兼容**，无需降级。
L20 是 Ada 架构（sm_89），cu124 wheel 已包含该架构的 kernel。

## 构建过程中踩到的坑（下次重建注意）

1. **不能把 conda 的 pkgs 目录或 env 放在 `/mnt/share`（9p）上**：
   ncurses 的 terminfo 里全是交叉符号链接，解包会报
   `OSError: [Errno 40] Too many levels of symbolic links`。
   正确做法：env 建在本地盘，只把 `conda-pack` 的 tar.gz 写到 `/mnt/share`。
2. 构建前清了 VM 上已打包的 `supermimic` 环境 + `conda clean -a`，
   根盘可用空间从 11 G 提到 21 G（env 5.9 G + pkgs ~2.5 G + 解包验证 5.9 G 够用）。
3. pip/conda 都走清华源（VM 内 tuna 延迟 0.09 s，官方源 0.8 s）。
4. 整个构建在 TCG 全模拟下耗时约 **25 分钟**（下载 12 min + 安装 8 min + pack 4.5 min）。