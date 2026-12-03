# SAFE-YOLO（Pest24 · YOLO11 fork）

集群实验用的**纯代码**工作区：不含数据集、权重、训练产物、图片、论文。约 4 MB。

- 目标机器：`/public/home/zhaozhiyao/SAFE-yolo`（L20 ×1，驱动 570.124.06 / CUDA 12.8）
- 数据集：`/public/home/zhaozhiyao/SAFE-yolo/Pest24`
- 运行环境：Python 3.10 + torch 2.5.1 (cu124)，已在 VM 里 conda-pack 成 `SAFE-yolo-env.tar.gz`

---

## 目录

```
SAFE-yolo/
├── train.py                  # 统一训练入口（单配置 / 单次调用）
├── configs/
│   ├── data/Pest24.yaml      # 数据集路径（已指向集群绝对路径）
│   └── models/*.yaml         # 20 个模型配置 + README.md（逐个标注状态）
├── ultralytics/              # YOLO11 fork（8.4.9），自定义模块已内部导入
├── ACSF/                     # acsf.py (ACSF/ACSF3) · l2h_fuse.py (候选替代)
├── SBFE/                     # sbfe.py (SBFE/SBFE3) · detect_p2p5.py
├── Attention/                # SD_MDA.py · SD_MDA_fixed.py · SE_Attention.py 等
├── TGSF_four/                # ShapeIoU 等（被 nn/modules/__init__.py 引用）
├── Bottleneck_RIMSC_KW/      # C3k2_RIMSC_KW 系列
├── C3k2_KW/
├── tools/
│   ├── eval_size_ap.py       # 尺寸分层 AP（AP_S / AP_M / AP_L，pycocotools）
│   └── audit/                # 泄漏体检 / 协议统计 / STIoU 单元探针
├── env/                      # 环境构建 / 激活 / 版本说明（ENV_INFO.md）
├── MODIFICATION_PLAN.md      # 结构改造审计与三阶段修改方案
├── Loss_and_Protocol_诊断报告.md
├── Pest24_YOLO11_小目标方案调研.md
└── PENDING_FIXES.md          # 已知缺陷清单（动手改之前先看这个）
```

---

## 集群侧快速开始

```bash
cd /public/home/zhaozhiyao/SAFE-yolo

# 1) 解包环境（一次性）
mkdir -p ~/envs && tar -xzf SAFE-yolo-env.tar.gz -C ~/envs/SAFE-yolo-env
source env/activate_cluster.sh          # conda-unpack + 激活

# 2) 冒烟测试（30 秒）
#    注意：activate_cluster.sh 会设好 PYTHONPATH，必须在它之后再跑 python
python -c "import torch;print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
python -c "from ultralytics import YOLO;YOLO('configs/models/yolo11.yaml').model.info()"

# 手动设置时（没 source 脚本的情况），两个路径的顺序不能反：
#   export PYTHONPATH=$PWD/ultralytics:$PWD
# 只写 $PWD 会命中 ultralytics/ 这层命名空间包 → ImportError: cannot import name 'YOLO'

# 3) 训练
python train.py --model configs/models/yolo11.yaml --name base_s0 --seed 0 \
                --epochs 50 --imgsz 800 --batch 16 --device 0

# 4) 尺寸分层评测
python tools/eval_size_ap.py --weights runs/base_s0/weights/best.pt \
       --data-root /public/home/zhaozhiyao/SAFE-yolo/Pest24 --num 800 --device 0
```

批量提交见 `scripts/submit_array.sh`。

---

## 一定要先知道的四件事

1. **旧实验的自定义 YAML 缺 `scales` 键**，曾让模型宽度回落到 1.0，比 YOLO11n 大约 **20 倍参数**。
   当前 YAML 已补齐 n 档缩放并完成前向验证；历史结果仍不可直接用于判断模块贡献。详见 `PENDING_FIXES.md` §1。
2. **`imgsz=640` 对 Pest24 是下采样**：原图 800×600，640 会丢掉 36% 面积。
3. **val 与 train 是同源视频的交错帧**（6.0% 字节级重复，66% 有 ±2 帧近邻），
   绝对指标偏高，且**系统性优待大容量模型**。见 `PENDING_FIXES.md` §2。
4. **`AP_small` 之前从未真正测量**（`DetMetrics` 没有 size 键，导出脚本静默返回 0）。

---

## 版本

| 组件 | 版本 |
|---|---|
| ultralytics (fork) | 8.4.9 |
| Python | 3.10 |
| torch / torchvision | 2.5.1+cu124 / 0.20.1+cu124 |
| numpy | 1.26.4 |
| opencv | 4.10.0 (headless) |