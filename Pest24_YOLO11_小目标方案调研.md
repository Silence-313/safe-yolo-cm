# YOLO11n + Pest24 小目标检测：结构 / 训练侧方案调研与优先级

> 基线：YOLO11n，2.62 M 参数 / 6.6 GFLOPs @640，Pest24 24 类，25k 训练图，~190k 框（7.6 框/图）。
> 目标尺寸（640 实测）：3.6% <16px，57.4% 16–32px，37.4% 32–64px，1.7% 64–96px，无 >96px；中位 29 px（sqrt area）。
> 预算：单卡，30–50 epoch，batch 8，imgsz 640。
> 本报告中的 FLOPs/参数为本机 `ultralytics` 代码（`nc=24, reg_max=16, width=0.25`）手算，标注“≈”。

---

## 0. 结论先行（TL;DR）

1. **层数判定：P2–P4，删掉 P5 检测头。** P5 的实际正样本份额约 1.2%（上限 3.8%），却吃掉 10% 的参数；而 64–96 px 的 1.7% 目标由 P4（stride 16，24.6 个候选/GT）已经完全覆盖。保留 P5 是纯浪费。
2. **但“去掉 P5”省不下多少算力（−0.26 GFLOPs），真正的成本大头是 P2 头**：160×160 的检测头要 +3.2 GFLOPs（+48%）。所以如果加 P2，必须用**轻量 P2 头**（DW 分离卷积），总代价可压到 +0.4 GFLOPs 量级。这几乎可以肯定就是你们“四尺度 P2–P5”失败的主因之一：算力 +48%、`target_scores_sum` 归一化项改变、epoch 数不变 → 每个正样本分到的有效梯度被稀释。
3. **最高 ROI 的三个动作都不是“加模块”**：① imgsz 640→800（**原图只有 800×600**，640 是 0.8× 下采样，这是一次纯粹的信息损失）；② mosaic 协议改造（4 图 mosaic 把中位目标从 29 px 压到 ~14.5 px，正好把它从 16–32 px 箱推进 <16 px 箱）；③ 删 P5。三项合计预期 +2.5~4.5 mAP50-95，成本几乎为零。
4. **SAHI 在本项目上限很低，不推荐**：SAHI 的收益来自“原图远大于推理分辨率”（VisDrone 4000 px → 640，6×），而这里是 800→640（0.8×），天花板只有 1.25× 线性恢复，却要付 6–9× 推理成本。
5. **30–50 epoch 的预算决定了方向**：应“减参数 + 改数据协议”，而不是“加融合模块”。凡是需要长训才能收敛的结构（Gold-YOLO GD、DyHead、RepGFPN）在本预算下大概率复现不出论文数字。

---

## 1. 层数判定：P2–P4 还是 P2–P5

### 1.1 先纠正一个被忽略的事实：原图是 800×600

`Pest24/images` 全部为 **800×600**。imgsz=640 时 letterbox 缩放 0.8×，所以：

- 报告中“中位 29 px”对应**原生 36 px**；最大 96 px 对应原生 120 px。
- 640 训练本身就是一次 0.8× 降采样，等于主动丢掉 36% 的像素面积。这是后面所有“结构方案”都补不回来的。

### 1.2 每层有效正样本估算方法

Ultralytics 的 TAL（`ultralytics/utils/tal.py`，本机版本默认 `topk=13, alpha=1.0, beta=6.0`）分配规则是：
`mask_pos = topk(align_metric, 13) ∧ (anchor 中心落在 GT 内) ∧ mask_gt`。
所以“某层能不能拿到正样本”由两个几何量决定：

- **λ = 中心落入 GT 的候选 anchor 数 ≈ (w/s)·(h/s)**（s 为该层 stride）；
- **P(≥1) = 1 − e^(−λ)**（泊松近似，GT 中心在图上均匀分布）。

按四个尺寸箱做对数均匀采样（4000 点/箱）积分得到：

| GT 尺寸箱 | 占比 | P2/4（160²）E[n] / P(≥1) | P3/8（80²） | P4/16（40²） | P5/32（20²） |
|---|---|---|---|---|---|
| <16 px | 3.6% | 8.7 / 99.7% | 2.2 / 84.6% | 0.54 / **40.7%** | 0.14 / **12.6%** |
| 16–32 px | 57.4% | 34.6 / 100% | 8.7 / 99.7% | 2.2 / 84.5% | 0.54 / **40.5%** |
| 32–64 px | 37.4% | 137 / 100% | 34.3 / 100% | 8.6 / 99.7% | 2.1 / 84.3% |
| 64–96 px | 1.7% | 394 / 100% | 98.6 / 100% | 24.6 / 100% | 6.2 / 99.5% |
| **加权 E[n]（候选 anchor/GT）** | | **78.1** | **19.5** | **4.9** | **1.2** |
| **候选质量份额（≈正样本份额上限）** | | 75.3% | 18.8% | 4.7% | **1.2%** |

把 topk=13 的截断也算进去（`min(E[n],13)` 归一化）：P2 40.5% / P3 40.5% / P4 15.3% / **P5 3.7%**。这是 P5 的**理论上界**。

### 1.3 为什么 P5 的真实份额远低于上界（三重论证）

1. **几何覆盖**：61% 的 GT（<32 px）比一个 P5 cell（32×32 px）还小。对这些目标，P5 的 1.2 个候选 anchor 对应的特征是“一只虫 + 周围背景”的混合，IoU 必然很低。
2. **topk 竞争**：`align_metric = cls^1.0 · IoU^6.0`。β=6 意味着 IoU 差距被 6 次方放大——P5 候选的 IoU 只要比 P4 低 0.1，metric 就差 ~0.53 倍，直接掉出 top-13。对 16–32 px 目标，P4 每 GT 有 2.2 个候选、P3 有 8.7 个，P5 永远排不上。
3. **P5 的“独有优势区”只有 1.7%**：只有 64–96 px 箱的 GT 是 P5 可能主责的，而同一箱 P4 有 24.6 个候选、分辨率高一倍。所以 **P5 的净贡献 ≈ 0.5–2% 的正样本，且这些样本 P4 也能训**。

**结论：P5 检测头不是“稀疏可用”，而是“几乎不被分配正样本”。** “96/32=3 个格子仍可用”这句话在 anchor 中心判据下成立（P(≥1)=99.5%），但在 IoU^6 竞争下不成立——**有候选 ≠ 被选中**，这是本判定最关键的一点。

### 1.4 代价核算（本机代码手算）

| 配置 | 检测头层 | 头 FLOPs | 总 FLOPs | 头参数 | 模型参数 |
|---|---|---|---|---|---|
| **P3–P5（基线）** | 3 | 1.9 G | **6.6 G** | 482 k | 2.62 M |
| P2–P5（你们的四尺度） | 4 | 5.1 G | **9.8 G (+48%)** | 550 k | 2.69 M |
| P2–P4（标准 P2 头） | 3 | 4.8 G | **9.5 G (+44%)** | 288 k | 2.43 M |
| **P2–P4（轻量 P2 头）** | 3 | 2.3 G | **≈7.0 G (+6%)** | ≈320 k | ≈2.47 M |
| P3–P4（两尺度） | 2 | 1.6 G | **6.3 G (−5%)** | 219 k | 2.36 M |

单层成本明细（证明“贵在分辨率不在层数”）：

| 层 | 通道 | 位置数 | 头 FLOPs | 头参数 |
|---|---|---|---|---|
| P2 | 32 | 25 600 | **3.21 G** | 68 k |
| P3 | 64 | 6 400 | 1.14 G | 89 k |
| P4 | 128 | 1 600 | 0.49 G | 130 k |
| P5 | 256 | 400 | **0.26 G** | **262 k** |

> 注：P5 头参数 262 k 是 P2 头（68 k）的近 4 倍，因为它 `c3 = max(ch, nc) = 256`，分类支路在 256 通道上做两个 3×3。**P5 用 10% 的参数换 1.2% 的正样本。**

### 1.5 明确结论

> **用 P2–P4 三层，删除 P5 检测头（保留 backbone 的 P5/32 阶段 + SPPF + C2PSA，它提供全局感受野，是 P4 语义的来源，不能删）。**
> **但 P2 头必须做轻量化**：把标准 `Conv(c2,3×3)+Conv(c2,3×3)` 换成 `DW3×3 + 1×1`，可把 P2 的代价从 +3.2 G 压到 +0.4~0.5 G。
> 若显存/时间连这个都吃不下，退一步用 **P3–P4 两尺度**（6.3 G，比基线还省）；此时 3.6% 的 <16 px 目标只由 P3（84.6% 覆盖）承担，是唯一损失。

**为什么不是 P2–P5**：P5 分支在 30–50 epoch 内拿不到足够梯度（1.2% 正样本），只会带来三样东西——+0.26 G 算力、+262 k 参数、以及 400 个额外的干扰 anchor 参与 NMS。它不会“帮忙兜底大目标”，因为大目标不存在。

### 1.6 你们“四尺度 + ACSF + SBFE”失败的根因（代码取证）

| 现象 | 代码依据 | 解释 |
|---|---|---|
| 四尺度变慢且不涨 | 头 FLOPs 1.9→5.1 G | 30–50 ep 不变 → 每单位算力看到的样本数下降 48%，等效“欠训” |
| ACSF 无效果 | `ACSF/acsf.py`：`y = (1-α)(x_i+agg) + α·x_i` 恒等于 `x_i + (1-α)·agg` | **α 在代数上被消掉**，模块只剩一个 4 维全局标量混合；全图、全 batch、全通道共享 4 个参数 → 与输入无关，不可能“自适应” |
| SBFE 无效果 | `SBFE/sbfe.py`：`refine` 是 `groups=hidden` 的 3×3，**后面没有 BN 也没有激活** | 整条 SBFE 路径是**纯线性算子**；与 ACSF 串联 = 两个线性算子复合 = 仍是一个线性算子，参数量翻倍、函数类不变（见 §4.2） |
| P2ScaleBiasHead 单独用掉 16 个点 | `Ablation_Study_Size_Metrics.csv`：Exp3 mAP50 0.390 vs 0.552 | 头侧 `align(128→256)` + 单调偏置把 identity 通路破坏；更常见的是 **4 层时 stride 注册 / make_anchors 与 yaml 层序不一致**，导致分配全错。请先打印 `model.model[-1].stride`，必须严格是 `tensor([4.,8.,16.,32.])` |

---

## 2. 方案表

> 涨点均为 **ΔmAP50-95**（相对 YOLO11n/Pest24 基线）的估计区间；“额外代价”指推理侧 FLOPs / 延迟 / 参数量。

| 方案 | 类别 | 论文/来源 | 机制一句话 | 预期涨点 | 额外代价 | 判决 |
|---|---|---|---|---|---|---|
| **imgsz 640→800（原生分辨率）** | 分辨率 | 通用实践；[SODA 基准](https://arxiv.org/abs/2207.14096) 给出“分辨率 vs 小目标”的定量关系 | 取消 0.8× 下采样，目标像素数 +56% | **+1.5~3.0** | 1.56× FLOPs（6.6→10.3 G） | **强烈推荐** |
| **Mosaic 降频 + 提前 close_mosaic** | 数据 | [YOLOv4](https://arxiv.org/abs/2004.10934) 提出；[YOLOX](https://arxiv.org/abs/2107.08430) 用 close_mosaic | 4 图拼图使线性尺度 ×0.5，中位 29→14.5 px，把 57% 的样本推入 <16 px 箱 | **+0.8~1.8** | 0 | **强烈推荐** |
| **收紧几何增强（scale 0.5→0.3, degrees→0）** | 数据 | Ultralytics 默认配方 | 避免 29 px 目标被缩到 <8 px | +0.3~1.0 | 0 | **强烈推荐** |
| **删除 P5 检测头 → P2–P4** | 结构 | 本文 §1 | P5 只拿 1.2% 正样本却占 10% 参数 | +0.2~1.0（含省下的算力再投入） | −0.26 G / −262 k | **强烈推荐** |
| **轻量 P2 头（DW 3×3）** | 结构 | [TPH-YOLOv5](https://openaccess.thecvf.com/content/ICCV2021W/VisDrone/papers/Zhu_TPH-YOLOv5_Improved_YOLOv5_Based_on_Transformer_Prediction_Head_for_Object_ICCVW_2021_paper.pdf)（VisDrone 上加 P2） | 160×160 上给 16–32 px 目标一个 4 px 精度的定位网格 | +0.5~1.5 | **+0.4~0.5 G**（标准头是 +3.2 G） | **值得一试** |
| **DySample 替换 nearest** | 上采样 | [DySample, ICCV'23](https://arxiv.org/abs/2308.15085) | 内容感知的**点采样**（不是核重组），offset 由特征预测 | +0.3~0.8 | +0.03~0.06 G，几乎为 0 | **值得一试** |
| **AFPN 渐近融合** | 颈融合 | [AFPN, SMC'23](https://arxiv.org/abs/2306.15988) | 先邻层两两融合、再逐级并入高层，避免跨层 semantic gap | +0.5~1.2 | +0.5~0.8 G | **值得一试**（Stage 3） |
| **HS-FPN（仅用于 P2/P3）** | 颈融合 | [HS-FPN, AAAI'25](https://arxiv.org/abs/2412.10116) | 高频分支 + 空间感知，专门补 tiny 的边缘细节 | +0.5~1.2 | +0.3~0.6 G | **值得一试** |
| **BiFPN per-channel 加权融合** | 颈融合 | [EfficientDet, CVPR'20](https://arxiv.org/abs/1911.09070) | 每通道、每层的 fast-normalized 权重（**ACSF 的正确替代**） | +0.2~0.6 | 极小 | **值得一试** |
| **Gold-YOLO GD 机制** | 颈融合 | [Gold-YOLO, NeurIPS'23](https://arxiv.org/abs/2309.11331) | 全局 gather + 分发，一次注入全尺度语义 | +1.0~2.0（论文 COCO） | +10~20% | **不推荐**（需长训/大 batch，本预算大概率复现不出） |
| **RepGFPN** | 颈融合 | [DAMO-YOLO](https://arxiv.org/abs/2211.15444) | 重参数化 CSP 融合 + 通道规划 | +0.4~1.0 | +10~15% | **不推荐**（收益依赖大模型/大 batch） |
| **NWD 损失（辅助项）** | 损失 | [NWD](https://arxiv.org/abs/2110.13389) | 用高斯 Wasserstein 距离替代 IoU，对微小位移不敏感 | +0.5~1.5（对 <16 px 箱更强） | 0 | **值得一试** |
| **Wise-IoU v3** | 损失 | [WIoU, arXiv'23](https://arxiv.org/abs/2301.10051) | 动态非单调聚焦，梯度增益有界 | +0.2~0.6 | 0 | **值得一试**（复现分歧大） |
| **Inner-IoU** | 损失 | [Inner-IoU, arXiv'23](https://arxiv.org/abs/2311.02877) | 用缩放辅助框（比例 0.5–1.5，有界）控制梯度尺度 | +0.2~0.6 | 0 | **值得一试** |
| **TAL 超参：topk 13→20，beta 6→8** | 分配 | [TOOD, ICCV'21](https://arxiv.org/abs/2108.07755) | 密集小目标需要更多正样本锚点 | +0.2~0.8 | 0 | **值得一试** |
| **含小目标图像过采样（2×）** | 数据 | 采样策略，无单一论文 | 提升 <16 px 目标在每 epoch 的出现频次 | +0.2~0.7 | 0 | **值得一试** |
| **Copy-Paste（小目标粘贴）** | 数据 | [Copy-Paste, CVPR'21](https://arxiv.org/abs/2012.07177) | 在不缩小目标的前提下提升密度 | +0.5~1.5 | 0 | **值得一试**（⚠ 需 mask，见 §2.9） |
| **SAHI 切片推理** | 推理 | [SAHI, ICIP'22](https://arxiv.org/abs/2202.06934) | 切块后放大到 640 推理，等效 2× 放大 | +0.3~1.2（**本项目上限低**） | **6–9×** | **不推荐**（只作诊断） |
| **DyHead** | 检测头 | [DyHead, CVPR'21](https://arxiv.org/abs/2106.08322) | 尺度/空间/任务三注意力统一头 | +1.0~2.0（COCO） | +30~60% 参数 | **不推荐**（预算） |
| **QueryDet** | 检测头 | [QueryDet, CVPR'22](https://arxiv.org/abs/2103.09136) | 低层稀疏查询，只为高分位置算高分辨率特征 | +1.0~2.0（tiny 数据集） | 推理 speedup（非 cost） | **不推荐**（改训练/推理管线，风险高） |
| **SimOTA / OTA** | 分配 | [YOLOX](https://arxiv.org/abs/2107.08430) | 动态 k 的全局最优分配 | — | — | **不推荐**（YOLO11 已是 TAL，替换会破坏 one-to-many 结构） |
| **Rank-DETR 式分配** | 分配 | [Rank-DETR, NeurIPS'23](https://arxiv.org/abs/2310.08854) | rank-adaptive 分类头 + rank-oriented NMS | — | — | **不推荐**（依赖 DETR one-to-one，不能移植到 TAL） |
| **PIoU** | 损失 | [PIoU, ECCV'20](https://arxiv.org/abs/2007.09584) | 面向**旋转框**的惩罚 IoU（含角度） | — | — | **不推荐**（Pest24 是水平框） |
| **ESRT-Detr 类** | — | **未能核实该论文存在** | — | — | — | **不推荐**（疑与 [ERS-DETR](https://link.springer.com/article/10.1007/s11227-026-08308-9) 混淆，且属遥感域） |

### 2.1 SAHI：为什么在本项目不适用

SAHI 的收益来自 **pixel-per-object 的提升**，其大小等于“原图长边 / 推理分辨率”：

- VisDrone（4000×3000 → 640）：6.25× → 论文报告 +5~7 AP_50 量级；
- Pest24（800×600 → 640）：**0.8×**，切成 320×320 两块重叠再放大 2× 到 640，等效只恢复 **1.25×** 线性。

而且 96 px 的目标在 320 px 瓦片里占 30% 面积，切边风险高，需要 25%+ 重叠，成本 ×6~9。
**判决：不推荐。** 唯一用途是当诊断：如果 SAHI 相对 640 基线没有 +1 以上，说明瓶颈不在推理分辨率，而在训练侧/标签——这个 1 小时实验很值。

### 2.2 高分辨率训练：本案的甜点区是 800，不是 1280

| imgsz | 相对原生 | 中位目标像素 | 相对 640 线性 | FLOPs | 增量信息来源 |
|---|---|---|---|---|---|
| 640 | 0.8× | 29 px | 1.0 | 6.6 G | 丢 36% 面积 |
| **800** | **1.0×** | **36 px** | **1.25×** | **10.3 G** | **零损失，全部信息** |
| 960 | 1.2× | 43 px | 1.5× | 15.0 G | 插值，无新信息 |
| 1280 | 1.6× | 58 px | 2.0× | 26.4 G | 只有插值，性价比崩塌 |

关键判断：**800×600 的原图意味着 800 是“信息上限”**。超过 800 只有 bicubic 插值带来的“相对 stride 变大”收益（确有，但小，且可以通过把 stride 变小获得同样效果——这正是 P2 头的作用）。**所以正确顺序是：先 800（免费），再 P2 头（等价于给 16–32 px 目标再放大一层），而不是直接上 1280。**
另注：imgsz=800 时 4:3 内容 letterbox 到 800×800，25% 算力浪费在 padding 上；`rect=True` 可省掉，但与 mosaic 的方形画布冲突，需实测（待核实你的 ultralytics 版本行为）。

### 2.3 AFPN / Gold-YOLO / HS-FPN / RepGFPN / BiFPN vs 你们失败的 ACSF

**核心区别只有一个：权重是否被“输入”条件化。**

| 方法 | 权重形状 | 是否随输入变化 | 融合范围 |
|---|---|---|---|
| ACSF（你们） | `w ∈ R^4`（全局 4 个标量） | **否**（常数） | 全尺度两两混合（含 P5→P2 的 32× 上采样） |
| BiFPN | `w ∈ R^{C}`（每层每通道） | 否（但通道级粒度） | 邻层 |
| ASFF | `w ∈ R^{3×C×H×W}`（空间+通道） | **是** | 邻层 |
| AFPN | 逐级两两融合，权重由 conv 产生 | 是 | **只邻接**，避免 semantic gap |
| Gold-YOLO GD | attention 产生的全局向量 | 是 | 全局 gather→distribute |

三条硬结论：
1. **4 个标量的线性混合可以被人手写死**（等价于一个固定的 4×4 混合矩阵），它连“通道级”都不做，比 BiFPN 低了两个粒度；比 ASFF 低三个。文献上从未有“全局静态标量融合”在同类任务上被验证有效——ASFF/BiFPN 之所以有效，正是因为权重随位置/通道/输入变化。
2. **ACSF 把 P5 上采样 32× 混合进 P2**，这是 AFPN 明确批评的 semantic gap：AFPN 的动机段就是“非相邻层直接融合导致语义不一致”，因此改用“渐近式”逐级融合。HS-FPN 则是用高频/空间感知分支来补偿融合后的细节丢失。
3. **Gold-YOLO 用一次 gather-and-distribute 取代多层堆叠**，说明“融合次数”不是收益来源，“语义对齐 + 全局信息注入”才是。

### 2.4 DySample / CARAFE vs nearest

- **CARAFE**（[1905.02188](https://arxiv.org/abs/1905.02188)）：内容感知**核重组**（先预测 k×k 核再 reassemble），ICCV'19 时 +1 AP 量级；代价 +5~10% FLOPs，且 `unfold` 类算子部署不友好。后续在 YOLO 上基本被 DySample 取代，复现增益常缩到 +0.2~0.4。
- **DySample**（[2308.15085](https://arxiv.org/abs/2308.15085)）：**不做核重组，直接学采样点 offset**（grid_sample），因此是“零额外算力”的上采样；官方在 YOLOv8/YOLOv5 上 +0.3~0.6 AP。**极少出现负增益**，是结构类里最安全的一个。
- 与 nearest 的差别在小目标上体现为：nearest 的 2× 上采样是“复制像素”，等效把 P3 的高频细节抹平；DySample 的 offset 可以学到“往哪个方向取点”，对 4 px 级的定位误差有补偿。**但注意：它不能创造 P3 里不存在的信息**——所以 DySample 的收益上限就是 P3 特征的高频保真度，这也解释了为什么它总是 +0.3 而非 +2。

### 2.5 损失函数：NWD / WIoU v3 / PIoU / Inner-IoU

先说结论：**这四个里只有 NWD 与你的尺寸分布真正对症。**

- **NWD**（[2110.13389](https://arxiv.org/abs/2110.13389)）：把框建模为 2D 高斯，用 `W₂²` 归一化后作为相似度。论文的核心论据正是“IoU 对微小位置偏差极度敏感”：对 8 px 目标，1 px 平移就让 IoU 从 0.9 掉到 0.6 以下，而 NWD 仍平滑。AI-TOD 上 +6~7 AP（tiny 占 90%）。**本项目 <16 px 只有 3.6%，所以预期收益应打折到 +0.5~1.5，且最好做成 λ·(1−NWD) 的辅助项（λ≈0.5），只对 area<1024 的正样本生效**，避免拖累 32–64 px 箱。风险：直接用 NWD 完全替换 IoU 有报告会降低中大目标 AP——**这正是你们 STIoU 想解决但方向错了的问题**。
- **Wise-IoU v3**（[2301.10051](https://arxiv.org/abs/2301.10051)）：用离群度 β 构造非单调聚焦系数，梯度增益有界（这是它比“乘面积系数”安全的根本原因）。官方 +0.5~1.0 AP；社区复现分歧较大（+0.1~0.3 甚至负），标为“值得一试但别指望”。
- **Inner-IoU**（[2311.02877](https://arxiv.org/abs/2311.02877)）：用缩放因子 ratio∈[0.5,1.5] 生成辅助框，等效调节梯度尺度；**ratio 有界**，这是它与 STIoU 的本质差别。+0.5 AP 量级。
- **PIoU**（[2007.09584](https://arxiv.org/abs/2007.09584)）：为**旋转框**设计（含角度惩罚与 PIOU-Gaussian 映射）。Pest24 是水平框，**不适用**；若将来做朝向估计再考虑 PIoU v2。

### 2.6 标签分配：不要换，只调参

- **SimOTA/OTA**（YOLOX）已被 TAL 取代：TAL 用 `cls^α·IoU^β` 把分类与定位对齐，是 YOLO11 的原生逻辑；换成 SimOTA 要重写 one-to-many 分支，收益为负。
- **Rank-DETR**（[2310.08854](https://arxiv.org/abs/2310.08854)）的 rank-adaptive 分类头是为 DETR 的 one-to-one + NMS 排序设计的，不能移植到 TAL。
- **真正可行的是 TAL 的三个旋钮**（本机 `tal.py` 默认 `topk=13, alpha=1.0, beta=6.0`）：
  - `topk 13 → 20`：给密集小目标更多正样本。**这是最便宜的一行改动**（改 `tal.py` 里 `topk=13`）。
  - `beta 6 → 8`：进一步强化 IoU 在分配中的权重，让小目标被分到分辨率更高的层（对 P2 头有协同作用）。
  - `alpha 1.0` 不建议动（降 alpha 会让低置信但高 IoU 的 anchor 上位，短训易震荡）。
  - ⚠ 注意本机版本多了一个 `topk2`（二次筛选），改 `topk` 时确认 `topk2` 不被同步放大，否则正样本翻倍、`target_scores_sum` 变化会改变有效学习率。

### 2.7 P2 检测头的正确做法

文献上 P2 真正涨点的条件（三条同时满足）：
1. **数据集 tiny 占比高**：VisDrone（>60% <32 px）、AI-TOD（>80% <16 px）、DOTA。**Pest24 只有 3.6% <16 px，条件只算“半个满足”** → 预期收益应显著低于文献里的 +2~3。
2. **P2 头必须轻量**：标准 Detect 的 160×160 双 3×3 要 +3.2 GFLOPs（+48%）。TPH-YOLOv5 这类工作之所以敢加，是因为它们本来就在 2000×1500 上推理、且 backbone 更大。**你们必须用 DW 分离版**。
3. **stride 注册与分配必须对齐**：4 层时 `make_anchors` / `self.stride` 必须严格 `[4,8,16,32]`，否则 TAL 全错——你们的 `Exp3_P2ScaleBiasHead_Only` 掉到 0.39 极大可能就是这里（先打印 stride 确认）。
4. 反向证据：**没有 >96 px 目标时，加 P2 而保留 P5 是纯粹的算力浪费**（P2–P5 = 9.8 G，其中 3.2 G 花在 P2，0.26 G 花在一个拿不到正样本的 P5 上）。

### 2.8 检测头侧：DyHead / QueryDet / ESRT-Detr 类

- **DyHead**（[2106.08322](https://arxiv.org/abs/2106.08322)）：三注意力（scale/spatial/task）统一头，COCO +1.5~2.4 AP，但参数量 +30~60%，且需要更长训练。**单卡 30–50 ep 下，它涨的参数来不及收敛**。
- **QueryDet**（[2103.09136](https://arxiv.org/abs/2103.09136)）：低分辨率层预测粗定位，只对高分位置算高分辨率特征——这是“P2 的稀疏化实现”，在 VisDrone/AI-TOD 上 +1.5~2 AP 且**加速**。逻辑上非常适合 Pest24，但需要两级训练流程 + 自定义推理，**风险/工程量不匹配当前预算**。
- **ESRT-Detr**：**检索不到该论文**（[arXiv 检索与 Springer 检索](https://link.springer.com/article/10.1007/s11227-026-08308-9)均无匹配）。最接近的是 **ERS-DETR**（遥感小目标，轻量实时 transformer）。二者都不是 Pest24 域内的验证工作，**不建议作为依据**。

### 2.9 数据侧：Mosaic 的负面影响（务必处理）

**机制（可算）**：4 图 mosaic 把每张子图缩到 320×320 画布再拼到 640，线性尺度 ×0.5。叠加 `scale=0.5` 的随机缩放后最坏 ×0.25。
- 中位目标 29 px → **14.5 px**（落进 <16 px 箱）；
- 3.6% 的 <16 px → **7.3 px**（低于 P3 的 8 px stride，基本不可学）；
- 结果：**训练分布与验证分布系统性错位 2×**。这解释了一个常见现象——最后一轮 `close_mosaic` 之后 mAP 突然跳一台阶。YOLOX 的 `close_mosaic=15` 就是这个原因。

**建议配方（50 ep）**：`mosaic=0.4, close_mosaic=20`（即 40% 的训练在无 mosaic 下进行）、`scale=0.3, degrees=0.0, translate=0.1, shear=0, perspective=0`、`mixup=0`、`copy_paste=0`（见下）。
**Copy-Paste 的坑**：Ultralytics 的 `CopyPaste` 依赖 `instances.segments`（多边形）。Pest24 只有 bbox，`segments` 为空 → 该增强是 **no-op**（静默失效）。要么先把 bbox 转成矩形 mask 生成 segments，要么自己写 box-level paste。

---

## 3. 三阶段落地路线

### Stage 1（≤1 天，零结构改动，纯配置 + 1 行代码）

| # | 改什么 | 具体值 |
|---|---|---|
| 1.1 | 分辨率 | `imgsz=800`（首选）；显存不足退 768 |
| 1.2 | Mosaic 协议 | `mosaic=0.4, close_mosaic=20` |
| 1.3 | 几何增强 | `scale=0.3, degrees=0, translate=0.1, shear=0, perspective=0, mixup=0` |
| 1.4 | TAL | `tal.py: topk=13 → 20`（确认 `topk2` 不跟着变） |
| 1.5 | 基线纪律 | 固定 `seed`，跑 2–3 个 seed 得到 ±0.3 的噪声底；所有后续对比只用同一 val 集 |

**诊断实验（1 小时，强烈建议先做）**：不重训，直接 `val` 时把 imgsz 从 640 提到 800/960，看 mAP 变化。若 +1.5 以上 → 分辨率是主瓶颈，Stage 2 的 P2 优先级下调，优先把 imgsz 做上去。

**预期**：**+2.0~4.5 mAP50-95**（其中 imgsz 800 贡献 +1.5~3.0，mosaic 协议 +0.8~1.8，两者部分重叠）。
**验证**：① 总 mAP50-95；② **自定义尺寸分箱 AP**（<16 / 16–32 / 32–64 / 64–96，四箱分别报 AP 与 Recall@0.5）；③ 训练曲线中 `close_mosaic` 触发点的台阶高度（台阶越大 → mosaic 伤害越重，可据此再调）。

> ⚠ **不要用 COCO 的 AP_small 做主指标**：COCO 定义 small 为 area<32²=1024 px²，本项目 **61% 的 GT 都落在这个区间**，AP_small 会退化成“几乎等于总 mAP”，看不出任何区分度。必须用上面四箱。

### Stage 2（≤1 周，小改结构）

| # | 改什么 | 做法 |
|---|---|---|
| 2.1 | 删 P5 头 | yaml 里 head 的 Detect `from` 改为 `[P2, P3, P4]`，删掉 P5 那一路 `Conv s2 + Concat + C3k2`；**backbone 的 P5/SPPF/C2PSA 保留** |
| 2.2 | 轻量 P2 头 | 自定义 `DetectLite`：`DW3×3 + 1×1` 取代两个 `Conv3×3`，把 P2 从 +3.2 G 压到 +0.4 G |
| 2.3 | DySample | 替换 neck 里两处 `nn.Upsample` |
| 2.4 | NWD 辅助项 | `loss += 0.5 * (1 - NWD(pred,target))[area<1024].mean()`，不动 TAL 的 IoU |
| 2.5 | 小目标过采样 | 自定义 sampler：含 <16 px 目标的图像重复 2×（约 3.6% 的框，覆盖的图像数待统计） |

**预期**：**+1.0~2.5**（2.1+2.2 合计 +0.7~2.0；2.3 +0.3~0.8；2.4 +0.5~1.5；2.5 +0.2~0.7，有重叠）。
**验证**：单模块消融表（每个模块单独开/关，共 5 组 + 全开 1 组），同时记录 参数量 / GFLOPs / T4 延迟；特别看 `<16 px` 箱的 AP 是否单独提升（这是 P2+N WD 是否生效的判据）。若 2.1+2.2 后 32–64 px 箱掉点 → P5 的必要性被低估，回退。

### Stage 3（2–4 周，重结构，仅在 Stage 1+2 已稳定 +3 以上时启动）

| # | 改什么 | 说明 |
|---|---|---|
| 3.1 | AFPN 渐近融合（优先）| 只改 neck 融合顺序，不引入 attention；比 Gold-YOLO 轻 |
| 3.2 | Gold-YOLO GD（备选）| 需要更长训练；建议先确认 Stage 1 的超参在 100 ep 下还在涨 |
| 3.3 | QueryDet 式稀疏高分辨率 | 仅当分箱诊断显示 16–24 px 仍有大量漏检时考虑 |

**预期**：**+0.5~1.5**，方差大。
**验证**：必须做“等 FLOPs 对比”（把 baseline 的通道数调大以匹配 FLOPs），否则涨点可能只来自算力。同时报 latency，不只报 mAP。

---

## 4. 三个反模式

### 4.1 反模式一：用全局静态标量做“自适应”跨尺度融合

**你们做的**：`ACSF/acsf.py` 里 `self.w = nn.Parameter(torch.ones(scales))`，4 个标量，softmax 归一化后对所有位置、所有通道、整个 batch 共享。

**为什么无效（可代数证明）**：
```
y = (1-α)(x_i + agg) + α·x_i = x_i + (1-α)·agg
```
**α 被完全消掉**，模块等价于 `x_i + (1-α)·Σ_{j≠i} w_j·upsample(x_j)`。展开后是一个**固定的、通道无关的 4×4 混合矩阵**，与输入内容无关。可学习自由度 = 3（归一化后），函数类几乎不扩张。它还同时做 P5→P2 的 32× 上采样混合，把最粗的语义灌进最细的层。

**文献依据**：
- **ASFF**（[1911.09516](https://arxiv.org/abs/1911.09516)）的有效性来自权重是 `R^{3×C×H×W}`——**空间、通道、层三个维度都条件化**。静态标量连最低粒度都不到。
- **BiFPN**（[1911.09070](https://arxiv.org/abs/1911.09070)）至少做到 per-channel 的 fast normalized fusion，并明确说“不同尺度特征贡献不等，需要学习权重”——但它学的是**每通道**权重，不是 4 个标量。
- **AFPN**（[2306.15988](https://arxiv.org/abs/2306.15988)）的动机段直接批评“非相邻层直接融合造成 semantic gap”，主张逐级渐近融合。ACSF 的全尺度两两混合正是它批评的对象。
- **Gold-YOLO**（[2309.11331](https://arxiv.org/abs/2309.11331)）指出局部加权和缺乏全局语义对齐，改用 gather-and-distribute。

**正确替代**：若只想极低成本地改进融合，把 `w` 扩展成 `R^{C}`（per-channel，即 BiFPN 的 fast fusion），或做 `R^{1×C×H×W}` 的 softmax 门控（ASFF-lite）。**从 4 个标量到 C 个通道权重，是唯一有文献支撑的最小改动。**

### 4.2 反模式二：在 neck 末端串联两个功能重复的融合模块

**你们做的**：`SBFE → ACSF`（`YAML/SBFE+ACSF-4.yaml`），两个模块都在做“多尺度上采样 + 加权求和 + 残差”。

**为什么有害（这次是严格的）**：`SBFE/sbfe.py` 的 `refine` 是
```python
nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)   # 无 BN、无激活
```
因此 **SBFE 是纯线性映射**；ACSF 也是纯线性映射（插值 + 加权和 + 残差）。**两个线性算子的复合仍是一个线性算子**——串联不增加函数类，只增加参数和一次额外的双线性重采样。而重采样会**低通滤波**，恰好抹掉小目标最依赖的高频。这就是“加了两个模块、参数量 +30%、mAP 不动”的机理。

**文献依据**：
- **EfficientDet**（[1911.09070](https://arxiv.org/abs/1911.09070)）的 repeated-BiFPN 消融：层数 3→7 只换来不到 1 AP 的提升，计算却显著上升（具体数值待核实）。这是“融合模块堆叠收益递减”的经典证据。
- **Gold-YOLO**（[2309.11331](https://arxiv.org/abs/2309.11331)）用**单次** gather-and-distribute 取代多层堆叠，明确以“减少重复融合”为设计目标。
- **RepGFPN**（[2211.15444](https://arxiv.org/abs/2211.15444)）的结论是：neck 的收益来自**融合算子本身**（重参数化 CSP + 通道规划），不是模块数量。

**正确替代**：二选一，不要串。若一定要两个，第二个必须引入**非线性**（BN + SiLU）或**空间条件化**，否则它只是第一个模块的线性重参数化。

### 4.3 反模式三：用面积感知系数放大 IoU 惩罚项 → 梯度爆炸

**你们做的**：`Loss/LSTIoU.py`：
```python
alpha = torch.exp(-s_gt / 1024.0)          # 小目标 alpha→1
loss  = (1 - iou) + alpha*(t_center + t_shape) + t_aspect
```
其中 `t_center` 含 `dx²/(w²+h²)`，`t_shape` 含 `(1-exp(-w_w))^4` 与 `(w1-w2)²/enc_w²`。

**为什么爆炸（三个独立原因）**：
1. **量纲无界**：`dx²/(w_gt²+h_gt²)`。对 26×34 的 GT 分母 ≈ 1800；训练早期预测框中心偏离 200 px 时该项 ≈ 22，乘 α≈0.42 后 loss ≈ 9（正常 IoU loss ≤2）。小目标分母更小 → 同样的偏移产生更大 loss，**恰好放大了本已病态的那一部分梯度**。
2. **`t_aspect` 的 0/0**：`alpha_ciou = v/(1-iou+v)`。当 `iou→1, v→0`（即收敛区），分母 → eps，`∂alpha_ciou/∂iou = v/(1-iou+v)²`。**Ultralytics 官方实现（`utils/metrics.py:144-145`）把整个 `alpha` 放在 `torch.no_grad()` 里**——正是为了切断这条梯度路径；你们只 detach 了 `v` 的计算，`iou` 仍带梯度且出现在分母，于是收敛区的梯度被 `1/eps²` 放大。这是与参考实现的一处关键偏离。
3. **返回值越界**：`stiou = 1 - loss` 可以是负数或 >1。若按常见教程直接替换 `metrics.bbox_iou`，这个返回值会同时流入 ① `BboxLoss` ② `tal.py` 的 `overlaps`（`align_metric = cls^1.0 · overlaps^6.0`）。**负 overlap 取 6 次方后变成正数，会凭空制造高 metric 的假正样本，直接毁掉 topk 分配**；同时 `target_scores_sum` 失真，等效学习率漂移。即使只改 `BboxLoss`，负 loss 也会让 box 支路的梯度符号反转。

**文献依据**：
- **NWD**（[2110.13389](https://arxiv.org/abs/2110.13389)）的核心论点：小目标上 IoU 对微小位移极度敏感，**正确做法是换一个平滑度量（Wasserstein），而不是在 IoU 上再加系数**——加系数只会放大本已病态的梯度。这正是你们做反的地方。
- **Wise-IoU v3**（[2301.10051](https://arxiv.org/abs/2301.10051)）的“动态非单调聚焦”其梯度增益 `r` 由构造**有界**；论文明确指出静态加权（fixed focusing）在训练后期有害。
- **Inner-IoU**（[2311.02877](https://arxiv.org/abs/2311.02877)）调节梯度尺度用的是**有界的辅助框比例** `ratio∈[0.5,1.5]`，而不是乘在 loss 上的无界系数。三个工作都把“调梯度尺度”做成有界/动态的——这是本领域的共识做法。

**正确替代**：把面积信息放进**分配**（谁当正样本）或**有界的辅助框缩放**（Inner-IoU 式），绝不放进**无界的 loss 乘子**。

---

## 5. 参考文献

**数据集 / 基准**
1. *Pest24: A large-scale very small object data set of agricultural pests for multi-target detection*. Computers and Electronics in Agriculture, 175:105585, **2020**. DOI: 10.1016/j.compag.2020.105585（无 arXiv；作者列表待核实）
2. *Towards Large-Scale Small Object Detection: Survey and Benchmarks*（SODA）. **TPAMI 2023**. arXiv:2207.14096

**切片推理 / 分辨率**
3. *Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection*（SAHI）. **ICIP 2022**. arXiv:2202.06934
4. *Fixing the Train-Test Resolution Discrepancy*（FixRes）. **NeurIPS 2019**. arXiv:1906.06423
5. *TPH-YOLOv5: Improved YOLOv5 Based on Transformer Prediction Head for Object Detection on Drone-captured Scenarios*（P2 头实践）. **ICCVW 2021**. arXiv:2109.08472

**颈 / 融合**
6. *AFPN: Asymptotic Feature Pyramid Network for Object Detection*. **SMC 2023**. arXiv:2306.15988
7. *Gold-YOLO: Efficient Object Detector via Gather-and-Distribute Mechanism*. **NeurIPS 2023**. arXiv:2309.11331
8. *HS-FPN: High Frequency and Spatial Perception FPN for Tiny Object Detection*. **AAAI 2025**. arXiv:2412.10116（DOI 10.1609/aaai.v39i7.32740）
9. *DAMO-YOLO: A Report on Real-Time Object Detection Design*（RepGFPN）. **arXiv 2022**. arXiv:2211.15444
10. *EfficientDet: Scalable and Efficient Object Detection*（BiFPN）. **CVPR 2020**. arXiv:1911.09070
11. *Learning Spatial Fusion for Single-Shot Object Detection*（ASFF）. **arXiv 2019**. arXiv:1911.09516

**上采样**
12. *DySample: Learning to Upsample by Learning to Sample*. **ICCV 2023**. arXiv:2308.15085
13. *CARAFE: Content-Aware ReAssembly of FEatures*. **ICCV 2019**. arXiv:1905.02188

**损失**
14. *A Normalized Gaussian Wasserstein Distance for Tiny Object Detection*（NWD）. **arXiv 2021**. arXiv:2110.13389
15. *Wise-IoU: Bounding Box Regression Loss with Dynamic Focusing Mechanism*. **arXiv 2023**. arXiv:2301.10051
16. *Inner-IoU: More Effective Intersection over Union Loss with Auxiliary Bounding Box*. **arXiv 2023**. arXiv:2311.02877
17. *PIoU Loss: Towards Accurate Oriented Object Detection in Complex Environments*. **ECCV 2020**. arXiv:2007.09584

**标签分配 / 检测头**
18. *TOOD: Task-aligned One-stage Object Detection*（TAL 来源）. **ICCV 2021**. arXiv:2108.07755
19. *YOLOX: Exceeding YOLO Series in 2021*（SimOTA / close_mosaic）. **arXiv 2021**. arXiv:2107.08430
20. *Rank-DETR for High Quality Object Detection*. **NeurIPS 2023**. arXiv:2310.08854
21. *Dynamic Head: Unifying Object Detection Heads with Attentions*. **CVPR 2021**. arXiv:2106.08322
22. *QueryDet: Cascaded Sparse Query for Accelerating High-Resolution Small Object Detection*. **CVPR 2022**. arXiv:2103.09136

**数据增强**
23. *YOLOv4: Optimal Speed and Accuracy of Object Detection*（Mosaic 来源）. **arXiv 2020**. arXiv:2004.10934
24. *Simple Copy-Paste is a Strong Data Augmentation Method for Instance Segmentation*. **CVPR 2021**. arXiv:2012.07177

**待核实 / 存疑**
25. *ESRT-Detr* — **未能检索到该论文**。最接近的是 *ERS-DETR: a lightweight real-time transformer for remote sensing small target detection with enhanced feature fusion and dual-frequency encoding*（J. Supercomputing, 2026, DOI 10.1007/s11227-026-08308-9），属遥感域，不构成对本项目的依据。
26. EfficientDet 中 repeated-BiFPN（3 层 vs 7 层）的具体 AP 差值与参数增量 — 建议引用前核对原文 Table。
27. Pest24 论文的完整作者列表与 mAP 基线数值 — 正文未核实。