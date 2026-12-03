# Evaluation

> **标准化测评流程。**跑完任何一版说一句「用标准化测评测一下 vN」，照这份执行。
> 这份文档存在的意义是防止 cherry-pick——写死了就不会只报好看的那个指标。

## 一句话触发

```
用标准化测评测一下 <版本名>
```

## 1. 用什么数据

| 用途 | 数据集 | 说明 |
|---|---|---|
| 训练 | VisDrone2019-DET train（6,034 张） | 按视频序列分组，序列级泄漏 0 |
| 测试 · 主 | VisDrone2019-DET val（1,285 张） | 主结果表用这个 |
| 测试 · 副 | AI-TOD（待定） | 泛化性验证 |

**split 按视频序列分，不按图像分。** 理由见 [dataset.md](../dataset.md)。

## 2. 训练协议（写死，不许改）

```
imgsz 640 · batch 16 · workers 4 · cache none
AdamW lr0 3e-4 · 50 epochs · mosaic 0.4 · close_mosaic 20 · scale 0.3 · degrees 0
初始化：COCO 预训练 weights/yolo11n.pt
种子：0 / 1 / 2，每个配置必须跑满 3 个
```

## 3. 报哪些指标

**全部列出，包括表现不好的。**

| 指标 | 口径 |
|---|---|
| AP | COCO AP@[.5:.95]，主指标 |
| AP50 | COCO AP@0.5 |
| AP_S / AP_M / AP_L | COCO 面积分区（<32² / 32²–96² / >96²） |
| params (M) | |
| GFLOPs | 输入 640×640，按 **2×MACs** 计（与 Ultralytics `model.info()` 同口径） |

**必须同时报的参照系：**

| 参照 | 是什么 |
|---|---|
| yolo11 基线 | 2.59M / 6.32 GF，AP 0.1458 |
| GSF4 | 现有多尺度融合代表，3.81M / 28.79 GF，AP 0.1599 |
| 同算力对照 | 同等 GFLOPs 下的最强基线，防止"赢了低算力基线" |

## 4. 评测命令（不许临时换口径）

```bash
# 单次评测（集群，tmux 内）
ONLY_RUNS="vsd_<模型>_s<种子>" DEVICE=0 ./scripts/visdrone_eval_all.sh

# 批量汇总（本地或集群）
python tools/audit/aggregate_visdrone.py --eval-dir results/audit/visdrone_eval --epochs 50
```

评测器内部固定：`ignore_regions` → `iscrowd=1`，`maxDets=500`（单图最多 902 个目标，
COCO 默认 100 会截断召回），AP 从 `E.eval["precision"]` 取，不用 results.csv 的 mAP50-95
（两者绝对差约 0.02，排序一致但绝对值不可混用）。

## 5. 必须出的可视化

1. **Pareto 图**：AP_S vs GFLOPs，每个配置一个点，3 种子的误差棒。
2. **分层贡献图**：各 stride 的检出占比（`tools/audit/level_contribution.py`）。
3. **固定 5–10 条失败样例**：固定住才能跨版本对比。量化指标说好不好，失败样例说为什么。

## 6. 判显著的规则

- 用 **2σ 门槛**：|Δ| > 2×σ_基线 才算显著。
  基线噪声：AP σ=0.0010、AP_S σ=0.0015 → 门槛 0.0020 / 0.0030。
- **优先看种子区间是否重叠**。三种子完全分离比 n=3 的 t 检验可靠。
- 单种子结果一律不下结论。

## 不要做的

- ❌ 只报 AP 不报 AP_S（本项目核心就是小目标）
- ❌ 只报 GFLOPs 不报 params（两者都要）
- ❌ 效果不好就跳过可视化
- ❌ 每次换一批失败样例
- ❌ 用 results.csv 的 mAP50-95 冒充 COCO AP
