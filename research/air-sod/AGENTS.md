# NDF-YOLO：高分辨率检测尺度中"融合宽度"与"检测宽度"的解耦

研究小目标检测中高分辨率检测尺度（stride 4 / P2）的**算力归属**问题：现有多尺度融合把各尺度统一到同一通道宽度，导致检测头开销在最高分辨率处爆炸；本项目主张把"跨尺度信息交换的宽度"与"检测头宽度"解耦。

**核心主张：加 P2 尺度的收益来自跨尺度融合（单独加尺度反而有害），而这类融合约 77% 的算力花在检测头上、不是花在融合模块或高分辨率特征上；把两者解耦即可在约 1.7 倍基线算力下拿到同等精度。**

目标：SCI 二区（Neurocomputing / Applied Soft Computing / Engineering Applications of AI 量级），时间充裕。

---

## 你（Agent）每次进来先读什么

1. **本文件** —— 知道我们在做什么、每个目录是干什么的
2. **[handoff.md](handoff.md)** —— 上一个窗口做到哪了、下一步是什么
3. 要动实验就再读 [experiment/results.md](experiment/results.md) 和 [experiment/evaluation.md](experiment/evaluation.md)

**不要读完整个仓库再开始。** 上下文很贵，按需读。

---

## 目录

| 路径 | 是什么 | 什么时候看 |
|---|---|---|
| `related_work/` | 文献笔记（摘要 + 与我们的差异） | 要引用、要对比方法时 |
| `复现/` | baseline 复现记录 | 要确认 baseline 数字时 |
| `brainstorm.md` | 问题和假设是怎么聊出来的 | 想不通为什么这么设计时 |
| `experiment/` | 实验记录 + 标准化测评 | 跑实验 |
| `dataset.md` | VisDrone 数据处理说明 | 要动数据时 |
| `handoff.md` | 进度交接 | **每次都读** |

---

## 硬规矩

1. **代码在 `SAFE-yolo` 仓库里，不在本目录。** 本目录只放文档与结果记录。
   - 配置：`configs/models/*.yaml`
   - 自定义模块：`TGSF_four/`、`Attention/`
   - 训练：`scripts/visdrone_sweep.sh`（tmux 内跑，三台机器并行）
   - 评测：`scripts/visdrone_eval_all.sh` → `results/audit/visdrone_eval/*.json`
   - 汇总：`tools/audit/aggregate_visdrone.py`
2. **所有数字必须走 [experiment/evaluation.md](experiment/evaluation.md) 的固定流程**，不允许临时换口径。
3. **每个配置都要 3 个种子**，单种子不下结论。
4. **判显著用 2σ 门槛**，并优先看种子区间是否重叠（比 n=3 的 t 检验可靠）。
5. **作废的实验也留着**，写在 results.md 的作废区，标明原因。
6. **不造术语。**用领域已有的词：feature pyramid、detection head、stride、GFLOPs、AP_S、P2 scale。

---

## 算力事实（别再重复踩）

- 三台机器共享 `/public/home/zhaozhiyao`：`suanli-4090`（4090）、`suanli-l20-yolo`、`suanli-l20`（L20）。同仓库、同数据、同环境。
- 环境：`~/envs/SAFE-yolo-env/bin/python`，`PYTHONPATH=$PWD/ultralytics:$PWD`。
- 单次训练 50 轮：基线约 22 分钟，四尺度模型约 50 分钟。
- 三台机器同时启动会抢 `labels.cache`，必须错开 90 秒以上。
- **不要跑 `conda-unpack`**，会破坏共享环境。
