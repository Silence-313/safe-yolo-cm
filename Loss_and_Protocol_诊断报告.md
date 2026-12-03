# Loss 与评测协议诊断报告（Pest24 / YOLO11 fork）

> 审计对象：`/Users/xuejingchen/Desktop/vscode/yolo-cm-new`
> 结论一句话：**"所有模块对小目标无正向贡献"这一结论不可采信**，但根因不是"模块无效"，而是 **损失函数形状契约 bug + 面积门控单位错配 + 参数量/协议三重错配 + AP_S 从未被测量 + 帧级数据泄漏**。其中 STIoU 的 box_loss 爆炸是**确定性代码 bug**，可以用一行复现。

---

## 0. 判决摘要

| 指控 | 判决 | 关键证据 |
|---|---|---|
| STIoU 使 box_loss 爆到 900+ | **成立**，但机制不是几何项发散 | `(N,)` vs `(N,1)` 广播，实测放大 ×419 |
| STIoU "满足 bbox_iou 接口契约" | **不成立**（形状违规，符号合规） | `LSTIoU.py:146` vs `metrics.py bbox_iou` |
| AP_small/medium/large 曾被测出 | **不成立**，三列恒为 0 | `metrics.py:1100-1102,1128-1132` |
| train/val 存在同名图片 | **不成立**（交集 0） | §2.1 |
| 存在数据泄漏 | **成立**（字节级 6.0% + 帧级 66%） | §2.1 |
| 三个 0.3505/0.3367/0.3297 是种子噪声 | **两者都不是**：是**环境批量漂移 + 协议差异**的混合 | §3 |
| 30 epoch 预算不足 | **成立**，末 10 epoch 仍在上升 +0.001/epoch | §3.4 |
| Exp24 是"最终 SAFE-YOLO" | **不成立**，mAP50-95=0.165，比 Exp1 低 0.185 | `Exp24/results.csv:31` |

---

## 1. STIoU 的完整机制链

### 1.1 契约链：一条 `squeeze(-1)` 导致损失被乘以正样本数

| 环节 | 代码 | 张量形状 |
|---|---|---|
| 官方 IoU | `metrics.py: bbox_iou(..., CIoU=True)` | `(N,1)` |
| 本 fork | `LSTIoU.py:146` `return stiou.squeeze(-1)` | **`(N,)`** |
| 权重 | `loss.py:132` `weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)` | `(N,1)` |
| 逐样本损失 | `loss.py:149` `((1.0 - iou) * weight)` | **`(N,N)` 外积** |
| 归一化 | 同上 `/ target_scores_sum` | 标量 |

于是

```
loss_iou = Σ_i Σ_j (1-iou_i)·w_j / Σw   =   Σ_i (1-iou_i)   ≈ n_pos · mean(1-iou)
```

**放大倍数 = 每个 batch 的正样本数 n_pos（≈200–400，随 batch size 线性增长）。**

**实测（真实 8 图 batch，`server-new/yolo11/best.pt`，380 个正样本）：**

| 量 | CIoU 路径 | STIoU 路径 |
|---|---|---|
| 返回值形状 | `(380,1)` | `(380,)` |
| mean(返回值) | 0.8336 | 0.8264 |
| mean(1−返回值) | 0.1664 | 0.1736 |
| `loss_iou` | **0.1574** | **65.9625** |
| 记录值 `train/box_loss = 7.5×loss_iou`（`loss.py:54`） | **1.18** | **494.7** |
| 放大 | — | **×419** |

对照 `results.csv`：Exp21/22/23/24 的 `train/box_loss` 从 **epoch1 就是 1882 / 1680 / 1693 / 1664**（`Exp21/results.csv:2`），到 epoch30 仍有 **999 / 937 / 927 / 925**（各 `results.csv:31`），且 `val/box_loss` 同步 1575–1605 —— 说明不是日志假象，是**训练一开始就错**。

> 精确校验：`999.011 / 7.5 / 380 ≈ 0.350`，与一个初期 mAP≈8% 的模型的 mean(1−IoU) 完全吻合。放大倍数就是 n_pos，不是数值溢出。

### 1.2 后果：box : cls 权重比从 1.5:1 变成 679:1

| 分项（`results.csv` 末行） | Exp1（50 ep, CIoU） | Exp24（30 ep, STIoU） |
|---|---|---|
| `train/box_loss`（已 ×7.5） | 1.319 | **924.505** |
| `train/cls_loss`（已 ×0.5） | 0.856 | 1.362 |
| `train/dfl_loss`（已 ×1.5） | 0.949 | 2.334 |
| **box : cls** | 1.54 : 1 | **679 : 1** |

分类头在梯度上被彻底淹没，于是 mAP 崩塌。**成对 A/B（同环境、同 30 epoch、同 48–52M 架构，只差 STIoU）：**

| 对照 | CIoU | STIoU | Δ |
|---|---|---|---|
| Exp18 SBFE4 → Exp22 STIoU+SBFE4 | 0.39514 | 0.20663 | **−0.1885** |
| Exp19 ACSF4 → Exp23 STIoU+ACSF4 | 0.40989 | 0.18852 | **−0.2214** |
| Exp20 SBFE4+ACSF4 → Exp24 "SAFE-YOLO" | 0.39555 | 0.16526 | **−0.2303** |

效应量 0.19–0.23，远超任何噪声尺度（§3），**这三组是本次审计中唯一可以直接采信的因果结论**：STIoU 的**当前实现**有害。但**不能**由此推出"STIoU 思想对小目标无效"——因为 AP_S 从未被测出来过（§4）。

### 1.3 α 面积门控：单位错配，机制从未生效

- 文档与默认值按**像素面积**标定：`LSTIoU.py:27,63,178` `small_area_ref = 1024 = 32² px`。
- 但 `BboxLoss` 收到的 `target_bboxes` 已按 stride 归一化：`loss.py:446` `target_bboxes / stride_tensor`；`pred_bboxes` 也是网格单位（`bbox_decode(anchor_points, ...)`）。
- 所以 `LSTIoU.py:95-96` 的 `s_gt = w2*h2` 是**网格单位²**，比像素² 小 stride²∈[64,1024] 倍。

**实测（真实 batch，380 个正样本）：**

| 量 | 实测（网格单位） | 若按 px²（作者本意） |
|---|---|---|
| `S_gt` | 中位 ~40 | 中位 ~920 |
| **α = exp(−S/S_ref)** | **mean 0.9615 / p50 0.9657 / min 0.8696** | **mean 0.0801** |
| `c² = w²+h²` | **p50 73.3 / p90 149.8 / min 10.66** | 20×30 目标 c² = 1300 |

后果有三层：

1. **"小目标权重拉满、大目标退化为 IoU"从未发生**——α 恒在 0.87–0.97，等价于所有目标一律施加满额几何惩罚。论文第 1 条创新（面积感知因子）在集成层面是**空操作**。
2. 反过来，若真按 px² 生效，大目标 α→0.08 会**削弱**大目标的几何约束，这本身也需要消融验证。
3. 作者用 "20×30 px 目标 c²≈1300" 做量级论证（`LSTIoU.py:27`）在集成层面**不成立**：进到函数里的 c² 是 20.3（stride 8）而不是 1300。

### 1.4 T4（长宽比项）梯度恒为 0

`LSTIoU.py:129-136` 整段包在 `with torch.no_grad():` 里：

```python
with torch.no_grad():
    v = (4/π²)(atan(w2/h2) − atan(w1/h1))²
    alpha_ciou = v / (1 − iou + v + eps)
t_aspect = alpha_ciou * v      # ← 完全脱离计算图
```

实测：`t_aspect.requires_grad == False`，`grad_fn is None`，`backward()` 直接抛 `RuntimeError`。

后果：`LSTIoU.py:16` 宣称的"防止小目标宽高比漂移"**不可能实现**；T4 只是一个常数偏移，同时把 loss 数值抬高（在广播 bug 下还被 ×n_pos 放大）。CIoU 原论文的做法是 detach **系数** `alpha`，而不是 detach `v`。

### 1.5 三个"爆炸假设"的实测校正

原假设 (a)(b)(c) 我都逐条代入算了，**三条都不成立**——它们都不可能产生 900 量级：

| 假设 | 代码位置 | 实测 | 判决 |
|---|---|---|---|
| (a) c²=1300 与 S_ref 同量级、分母小 | `LSTIoU.py:106,111` | 真实数据 c² p50=73、min=10.7；`T2=(dx²+dy²)/c²` 实测 **mean 0.0000 / p99 0.0004 / max 0.0009**（340 个正样本，max|dx|=1.51 网格） | **否**（c² 是网格单位²，不是 1300；T2 比它该有的量级还小 3 个数量级） |
| (b) `w_e/h_e` 极小 → 除零放大 | `LSTIoU.py:114-122` | `enc_w = max(b2x2,b1x2)−min(b1x1,b2x1) ≥ max(w1,w2)`，`.clamp(min=eps)`；`w_diff=(w1−w2)²/enc_w² ≤ 1`；实测 T3 ≤ 0.92 | **否**（只有两框都退化到 0 才可能，数据集无 0 面积标注：192,423 框 0 个 w/h≤0） |
| (c) `Ω=(1−e^{−w_w})⁴` 梯度爆炸 | `LSTIoU.py:118-125` | `w_w = hh·|w1−w2|/max(|w1|,|w2|) ≤ 1` 恒成立 ⇒ `Ω ≤ 2·(1−e^{−1})⁴ = 0.80`，梯度有界 | **否**（是"梯度偏小"而非爆炸） |

解析代入（GT 20×30 @ (320,300)，px 单位）：

| 预测框 | IoU | T2 | T3 | T4 | α(T2+T3) | **L** |
|---|---|---|---|---|---|---|
| 完美 20×30 | 1.000 | 0.000 | 0.000 | 0 | 0.000 | **0.000** |
| 24×36 偏移(2,2) | 0.694 | 0.003 | 0.028 | 0 | 0.017 | **0.323** |
| 40×60 偏移(10,10) | 0.250 | 0.077 | 0.252 | 0 | 0.183 | **0.933** |
| 120×120 偏移(4,4) | 0.042 | 0.012 | 0.641 | 0 | 0.364 | **1.322** |
| 480×480 偏移(80,80) | 0.003 | 4.923 | 0.920 | 0 | 3.252 | **4.250** |

**最坏情况也只有 4.25。** 要凑到 900，需要 `α(T2+T3)=899` ⇒ `dx = √(1634×1300) ≈ 1457 px`（图宽 640），即预测框中心跑到图外两倍处——而 TAL assigner 把正样本锚点限制在 `2.5×stride` 内，物理上不可能。

**真实 batch 的定量分解**（340 个正样本）：`mean(1−stiou)=0.1713`，CIoU 的 `mean(1−返回值)=1.026/7.5=0.1368` ⇒ **几何项合计只贡献 ≈0.035**；而记录值 `train/box_loss = 7.5 × 0.1713 × 380 ≈ 488`。**即 900+ 里 99.7% 来自形状广播，0.3% 来自几何项。**

**唯一真实的无界路径**（潜伏风险，本次未触发）：极小 GT 使 c²→0。

| GT 尺寸 | c² | 预测 60×60 中心偏 80px 时的 T2 | L |
|---|---|---|---|
| 2×4 | 20 | 320.0 | **318.8** |
| 4×6 | 52 | 123.1 | 121.5 |
| 8×10 | 164 | 39.0 | 37.3 |
| 16×18 | 580 | 11.0 | 9.4 |

⇒ **修复时必须同时把 T2 的分母从"GT 对角线"改成"外接矩形对角线"**（见 §5），否则一旦数据集里出现 <4px 的目标（Pest24 最小边中位数 30px，但存在 2–3px 样本），loss 会真的炸。

### 1.6 复现命令

```bash
# 纯解析用例 + T4 梯度检查（无需数据集/权重）
python audit/stiou_unit_probe.py

# 追加真实 batch 的 CIoU vs STIoU A/B（需 ultralytics 可导入）
python audit/stiou_unit_probe.py --real-batch
# 期望输出: train/box_loss  CIoU=1.18   STIoU=494.7   x419
```

> 环境备注：本机 `torchvision` 缺失导致 `import ultralytics` 失败，审计时用最小 stub 绕过（不影响 loss 数值）。stub 的正确性已用 Ultralytics 自身指标校验：同一 60 图子集，本仓库 COCOeval 得 AP=0.4555 / AP50=0.6946，Ultralytics `results_dict` 得 0.4585 / 0.6941，差异仅来自积分方式。用户环境 `pip install torchvision` 后可直接跑。

---

## 2. 数据泄漏：不是同名图片，而是"同一段视频的相邻帧"

### 2.1 统计结果（`python audit/leak_check.py`）

| 项目 | train | val | test |
|---|---|---|---|
| 图片数 | 12,700 | 5,077 | 7,599 |
| 标注框数 | 102,471 | 31,753 | 58,197 |
| 框/图 | 8.07 | 6.25 | 7.66 |
| 框面积中位数（px²） | 1,015 | 920 | 975 |
| <32²（S）占比 | 50.7% | **56.8%** | 52.9% |
| 32²–96²（M）占比 | 49.3% | 43.2% | 47.1% |
| >96²（L）占比 | **0.0%** | **0.0%（仅 1 个）** | 0.0% |

| 泄漏指标 | 结果 |
|---|---|
| 文件名交集 train∩val / train∩test / val∩test | **0 / 0 / 0**（原假设不成立） |
| 全库 md5 唯一内容 / 重复组 | 24,236 / 25,376 → **1,140 组重复**（752 组跨 split） |
| **val 中与 train 字节级完全相同** | **304 / 5,077 = 5.99%** |
| test 中与 train 字节级完全相同 | 214 / 7,599 = 2.82% |
| val 在 train 有 ±1 帧号近邻 | 42.6% |
| val 在 train 有 ±2 帧号近邻 | **66.1%** |
| val 在 train 有 ±5 帧号近邻 | 91.4% |

**关键结构性事实**：按 250 / 500 / 1000 帧连续段分块，**纯块比例 = 1% / 0% / 0%**，即 100% 的帧都落在跨 split 的连续段里。Pest24 是田间视频抽帧，当前 split 是对连续帧的**均匀随机切分**——val 与 train 是同一批视频流的交错帧。

**为什么"同名/同 md5"会低估泄漏**：像素 MAE 校准显示，相邻帧（|Δid|≤2）的灰度 MAE 中位数 18.1，随机配对 42.6 → 是同场景不同瞬间（虫子在动），不是同一张图。所以按 hash 去重只能抓到 6%，抓不到另外 60%。

**顺带纠正一个易犯的错误**：dHash 64-bit 的 `Hamming==0` 命中率高达 71%，但其中只有 14.7% 的真实像素 MAE≤10 —— 低纹理背景导致大量 hash 碰撞。**不能只用感知 hash 判定重复，必须用像素 MAE 或 md5 复核。**

### 2.2 后果

- 所有绝对指标（0.330–0.415）都是**插值帧精度**，不是泛化精度，系统性高估；论文中任何与文献的横向比较都不可用。
- 更危险的是**排序失真**：容量大的模型（48–52M）更容易记住相邻帧，在泄漏 val 上被系统性优待，导致"模块效应"与"容量/记忆效应"完全混淆——这正是本仓库出现"48M 模块模型 mAP 高于 2.6M 基线、却被解读为模块无贡献"的机制。
- 有效 val 规模远小于 5,077：去重后独立场景数按 1,000 帧段估计约 42 段。

### 2.3 建议的去重方案（三层，按代价递增）

**L1（必做，0 成本）**：md5 去重，并从 **train** 侧删除与 val/test 重复的文件（保留 val/test 不动，保证榜单可比）。
→ 删除 304 + 214 对应的 train 文件。

**L2（必做）**：**不要**逐帧删除。实测按"md5 + ±2 帧"从 train 删除会剔掉 **9,444 / 12,700 = 74.4%**，训练集直接废掉，且剩余帧仍是交错帧。

**L3（唯一正确解）**：**按视频段整体重划 split**。以 1,000 帧为最小段（42 段），按段做 70/15/15 或 5-fold 分组划分，保证同一段只出现在一个 split。
命令骨架（已内置在 `audit/leak_check.py` 的 `--write-clean` 分支，改成按段分组即可）：

```bash
# 现状体检
python audit/leak_check.py
# 产出：0 交集、304 张字节重复、66.1% ±2 帧近邻、纯段比例 0%
```

**报告时必须写明的三句话**：
1. split 是帧级随机划分，val 与 train 同源视频；
2. val 内 6.0% 与 train 字节相同、66.1% 有 ±2 帧近邻；
3. 因此本文数值不可与"按视频段划分"的文献结果直接比较。

---

## 3. 环境漂移：同一配置、同一种子，差 0.015–0.058

### 3.1 原始数据：`server` vs `server-new`（`python audit/protocol_stats.py`）

两组实验的 `args.yaml` **除路径外逐字节相同**（同 seed=0、同 epochs、同 batch=8、同 lr0=3e-4、同 mosaic=0、同 deterministic=true），是同配置独立重跑：

| 实验 | server-new (best) | server (best) | Δ |
|---|---|---|---|
| ACSF3_only | 0.41777 | 0.35963 | **+0.05814** |
| CoordAtt | 0.40399 | 0.35123 | **+0.05276** |
| CBAM | 0.39684 | 0.35026 | **+0.04658** |
| P2P5_4scale | 0.40588 | 0.36027 | **+0.04561** |
| ACSF4 | 0.41392 | 0.36944 | **+0.04448** |
| SBFE_ACSF_4 | 0.39528 | 0.35192 | **+0.04336** |
| SE | 0.39936 | 0.35679 | **+0.04257** |
| ECA | 0.39340 | 0.35520 | **+0.03820** |
| SBFE4 | 0.40360 | 0.37112 | **+0.03248** |
| C3k2_RIMSC_KW | 0.32836 | 0.31331 | **+0.01505** |
| **统计** | mean **+0.04192** | sd **0.01178** | min +0.01505 / max +0.05814，**10/10 全正** |

10/10 全正（符号检验 p = 2⁻¹⁰ ≈ 0.001）⇒ 这不是随机种子噪声，而是**批次级系统偏移**（不同 GPU / CUDA / 数据缓存 / 代码版本）。**任何跨批次比较都自带 +0.04 的偏置。**

另有 **6 组是复制件**（指标列逐位相同，仅 time 列不同）：`CBAM_style / Channel_Only / SD_MDA / Shared_Decision / Spatial_Only / P2P5_3scale`。更严重的是：

```
server/yolo11/results.csv  ==  server/P2P5_3scale/results.csv   （除 time 列逐位相同）
```

而两者的 `args.yaml` 里 `model:` 一个是 `yolo11.yaml`、一个是 `P2P5.yaml`。⇒ **被引用的"30 epoch YOLO11 基线 = 0.2255"是复制文件，不是一次真实测量。**

### 3.2 三个 0.3505 / 0.3367 / 0.3297 的归属

| run | model 源 | 有效预训练 | ep | bs | lr0 | mosaic | mAP50-95 last/best |
|---|---|---|---|---|---|---|---|
| Exp1 | `yolo11n.pt` | **是** | 50 | 16 | 1e-3 | 1.0（`close_mosaic:0`，全程带 mosaic） | 0.35047 / 0.35047 |
| Exp1.5 | `yolo11n.pt` | **是**（`pretrained:false` 被忽略） | 50 | 16 | 3e-4 | 0 | 0.33669 / 0.34060 |
| server-new/yolo11 | `yolo11n.pt` | **是** | 50 | 8 | 3e-4 | 0 | 0.32965 / 0.33116 |
| server/yolo11 | `YAML/yolo11.yaml` | 否 | 30 | 8 | 3e-4 | 0 | 0.22552（**复制件**） |

**`pretrained:false` 对 `.pt` 模型是空操作**：`trainer.py:682-684`

```python
if str(self.model).endswith(".pt"):
    weights, ckpt = load_checkpoint(self.model)   # 无条件加载
    cfg = weights.yaml
```

所以 Exp1.5 与 server-new/yolo11 实际都是**微调**，`args.yaml` 的 `pretrained:false` 是误导性记录。

三者 best-to-best 跨度 0.0193，**小于**同配置重跑的均值偏移 0.0419 与最大偏移 0.0581 ⇒ **无法把差异归因于 pretrained / batch / lr0 中的任何一项**；只能说明"换了环境或换了 batch+lr 组合"。若要归因，必须做**单因子扫描**（固定其余项、各跑 3 seed）。

### 3.3 噪声的三个来源与合成

| 来源 | 估计 | 依据 |
|---|---|---|
| ① 同配置重跑（含环境） | **sd = 0.0118** | §3.1 十组 Δ |
| ② 单次运行内收敛平台抖动 | sd = 0.0004–0.0008（50 ep）/ 0.0032–0.0040（30 ep） | 末 10 epoch std |
| ③ val 集抽样（二项，24 类，n_c 见下） | **SE = 0.0130** @ mAP 0.33 ⇒ 95% CI **±0.0255** | Σ p(1−p)/n_c / 24²，n_c = {6116,1745,1655,556,1183,14,3874,951,1786,583,6669,1975,114,2058,25,387,117,22,21,500,507,425,465,5} |
| 合成（用于"绝对泛化精度"） | √(0.0118²+0.0130²) ≈ **0.0176** | ③ 是 val 集固有噪声，配对比较时可抵消；用于对外泛化时必须计入 |

> 注意：6 个稀有类（n_c = 5, 14, 21, 22, 25, 114）贡献了 ③ 的 80%。**24 类里 6 类样本 <120 个**，这是 mAP 置信区间宽的主因，与训练无关。

### 3.4 "≥6 种子"的推导

配对比较的最小可检测效应（80% power, α=0.05，双侧）：

```
MDE(n) = 2.8 · σ · √(2/n)
```

| σ | n=1 | n=3 | n=6 | n=8 |
|---|---|---|---|---|
| 0.005（乐观：纯种子噪声） | 0.0198 | 0.0114 | 0.0081 | 0.0070 |
| **0.012（实测同配置重跑）** | **0.0475** | **0.0274** | **0.0194** | 0.0168 |
| 0.029（保守上界：17 组配对，含协议错配的那一组） | 0.1148 | 0.0663 | 0.0469 | 0.0406 |

**结论：在 σ=0.012 下，3 个种子只能分辨 ≥0.027 的效应，"+0.02 的模块增益"不显著。要分辨 +0.02 需要 n ≥ 2(2.8×0.012/0.02)² = 5.6 → 6 个种子**（若 σ 能压到 0.0087，3 个种子即可）。

**并且**：由于存在 §3.1 的 +0.042 批次偏移，**同一实验必须与基线在同一批次内重跑**——跨批次比 baseline 时，任何种子数都救不了。

### 3.5 30 epoch 预算核查（`audit/protocol_stats.py` 上半部）

- 12,700 图 / batch 8 / `nbs:64` ⇒ 8 步梯度累积，**1,587 iter/epoch**；30 epoch = **47,610 优化步 = 381,000 图样本（30 遍）**。COCO 上从头训练 YOLO11n 通常 300–500 epoch 量级。
- **末 10 epoch 斜率**：30-epoch 运行 **+0.00093 ~ +0.00113 mAP/epoch**（即每 10 epoch 还在涨 +0.009~0.011）；50-epoch 运行 **−0.00002 ~ +0.00022**（已收敛）。
- 末 10 epoch std：30 ep 组 **0.0032–0.0040**，50 ep 组 **0.0004–0.0008**（差 5–8 倍）。
- ⇒ **30 epoch + from scratch + lr 3e-4 + mosaic 0 + scale 0 明显欠拟合**。所有 30-epoch 模块结论都是"训练中途快照"的排序，不是收敛性能排序；而 `scale:0.0`（无尺度抖动）+ `mosaic:0.0` 对**小目标**研究更是关键增强的缺失。

---

## 4. 评测协议 checklist（可直接执行）

### 4.1 训练前（数据与配置）

- [ ] **D1** 运行 `python audit/leak_check.py`，把"0 交集 / 304 字节重复 / 66.1% ±2 帧近邻 / 纯段 0%"写进实验记录。
- [ ] **D2** 若沿用当前 split，至少在 train 侧删除与 val/test 字节相同的文件；**若要做泛化结论，必须按视频段重划 split**（±2 帧删除会损失 74% 训练集，不可取）。
- [ ] **D3** 对齐三个轴并写进表：**参数量 / 预训练与否 / epoch×batch×lr**。当前 2.6M vs 48–52M 的比较一票否决。
- [ ] **D4** 记录**有效**预训练状态（`.pt` 模型即使写 `pretrained:false` 也会加载权重，见 `trainer.py:682`）。
- [ ] **D5** `seed` 固定 0/1/2（≥3），`deterministic:true`，同一物理机同一批次跑完全部对照组。

### 4.2 训练中（自动熔断，建议加进回调）

- [ ] **G1** `epoch 1 的 train/box_loss ≤ 5`（正常 1.7–2.5）。>50 立刻中止 —— 本次 4 个 STIoU 实验都满足 1664–1882。
- [ ] **G2** `loss` 的 box:cls 比值在 0.3–3 之间；超出说明分项权重失衡（本次 679:1）。
- [ ] **G3** 末 10 epoch `|slope| < 3e-4 /epoch` 且 `best − last < 0.01`，否则判"未收敛"，不得参与排名。
- [ ] **G4** `|loss_iou|` 与 `mean(1−iou)` 数量级一致（差 >10× 说明形状/归一化有问题）。

### 4.3 评测（指标口径）

- [ ] **E1** 面积分层指标**只能**用 COCOeval 得到：
      `python audit/eval_ap_size.py <weights.pt> val YAML/Pest24.yaml`
      禁止 `results_dict.get('..._small', 0)`（键不存在，`metrics.py:1100-1102`）。
- [ ] **E2** AP_L 若 GT 数 <100 写 **n/a**，不得写 0（Pest24 全库仅 1 个 >96² 目标）。
- [ ] **E3** 所有 val 参数（`imgsz=640, conf=0.001, iou=0.7, max_det=300, split=val`）写死在报告里；仓库里 `YAML/Pest24.yaml` 的 `path: /workspace/Pest24` 是绝对路径，换机必须改。
- [ ] **E4** 报告 `mean ± sd (n=3)`，并列给出**配对 bootstrap 95% CI**（同一 val 集，按图重采样 1000 次）。
- [ ] **E5** 结论单位必须是 **AP_S**。用 mAP50-95 论证"小目标"无效。
- [ ] **E6** 任何 `results.csv` 在引用前先查重（md5 或逐位比对）：本次发现 6 组复制件 + 1 组错标（`server/yolo11` ≡ `P2P5_3scale`）。

### 4.4 一票否决项（出现任一则该结论作废）

1. `train/box_loss` 量级 >10；2. `AP_small` 来自 `.get(...,0)`；3. 对照组参数量差 >1.5×；4. 单种子且声称 <0.03 的增益；5. 跨批次（不同机器/不同 ultralytics 版本）比 baseline；6. split 未做泄漏体检。

### 4.5 报告表格模板

| Exp | 参数量 | 预训练 | ep | seed | AP | AP50 | **AP_S** | AP_M | box_loss(末) | 收敛? |
|---|---|---|---|---|---|---|---|---|---|---|
| | M | Y/N | | 0/1/2 | mean±sd | | **mean±sd** | | | | |

---

## 5. STIoU 修复 diff（改 4 处，共 ~12 行）

```diff
--- a/ultralytics/ultralytics/nn/modules/LSTIoU.py
+++ b/ultralytics/ultralytics/nn/modules/LSTIoU.py
@@ -103,8 +103,10 @@ def bbox_stiou(
-    # ---- 4. GT 框对角线（用于中心距离归一化，参考 ShapeIoU） ----
-    c_diag   = (w2 ** 2 + h2 ** 2).clamp(min=eps)               # c²
+    # ---- 4. 外接矩形对角线（与 CIoU/EIoU 一致；用 GT 对角线会让 T2 对极小目标无界） ----
+    c_diag   = ((torch.max(b1_x2, b2_x2) - torch.min(b1_x1, b2_x1)) ** 2
+                + (torch.max(b1_y2, b2_y2) - torch.min(b1_y1, b2_y1)) ** 2).clamp(min=eps)
@@ -126,12 +128,11 @@ def bbox_stiou(
-    # ---- 8. 长宽比一致性项 T4 (来自 CIoU) ----
-    with torch.no_grad():
-        ar_factor = (4 / (math.pi ** 2))
-        v         = ar_factor * (torch.atan(w2 / h2.clamp(min=eps))
-                                 - torch.atan(w1 / h1.clamp(min=eps))) ** 2
-        alpha_ciou = v / (1 - iou + v + eps)
-    t_aspect = alpha_ciou * v
+    # ---- 8. 长宽比一致性项 T4：只 detach 系数（CIoU 原做法），v 必须在图内 ----
+    v = (4 / (math.pi ** 2)) * (torch.atan(w2 / h2.clamp(min=eps))
+                                - torch.atan(w1 / h1.clamp(min=eps))) ** 2
+    alpha_ciou = (v / (1 - iou + v + eps)).detach()
+    t_aspect = alpha_ciou * v
@@ -139,11 +140,12 @@ def bbox_stiou(
-    loss = (1 - iou) + alpha * (t_center + t_shape) + t_aspect
+    loss = ((1 - iou) + alpha * (t_center + t_shape) + t_aspect).clamp(0.0, 10.0)
@@ -143,4 +145,4 @@ def bbox_stiou(
-    stiou = 1 - loss
-    return stiou.squeeze(-1)                                     # (N,)
+    stiou = 1 - loss
+    return stiou.view(-1, 1)      # 必须与 bbox_iou 一致返回 (N,1)，否则 (N,N) 广播
```

```diff
--- a/ultralytics/ultralytics/utils/loss.py
+++ b/ultralytics/ultralytics/utils/loss.py
@@ -132,6 +132,10 @@ class BboxLoss(nn.Module):
         weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
+        # stride 是 (n_anchors,1)，fg_mask 是 (b,n_anchors)；先对齐到 (b,n_anchors,1) 再取正样本。
+        # 把两个框同时乘回像素：IoU / T2 / T3 都是比例量，不受影响；只有 alpha 的 S_ref=1024 px² 语义被恢复。
+        s = stride.view(1, -1, 1).expand(fg_mask.shape[0], -1, 1)[fg_mask]
         iou = bbox_stiou(
-            pred_bboxes[fg_mask],
-            target_bboxes[fg_mask],
+            pred_bboxes[fg_mask] * s,
+            target_bboxes[fg_mask] * s,
             xywh=False,  # ⚠️ YOLO内部是xyxy
             scale=0.5,
             small_area_ref=1024.0
         )
```

**验收断言（必须加，防回归）**

```python
st = bbox_stiou(pb, tb, xywh=False)                     # pb,tb: (N,4) xyxy
assert st.shape == (pb.shape[0], 1), st.shape           # ① 形状契约
assert st.le(1.0).all() and st.ge(-9.0).all()           # ② 值域
w = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
assert ((1.0 - st) * w).shape == w.shape                # ③ 不得广播
loss = ((1.0 - st) * w).sum() / max(target_scores.sum(), 1)
assert loss.item() < 5.0, loss.item()                   # ④ 与 CIoU 同量级
perfect = bbox_stiou(pb, pb, xywh=False)
assert (1 - perfect).abs().max() < 1e-6                 # ⑤ 完全重合 ⇒ loss 0
```

**修复后必须重跑的最小矩阵**（不是"修好即有效"）：

| 代号 | 配置 | epochs | seeds | 估计 |
|---|---|---|---|---|
| R0 | `yolo11n.pt`，b16，lr1e-3，mosaic1.0，预训练 | 50 | 0/1/2 | 3×1.3 h |
| R1 | `YAML/yolo11n.yaml`（2.6M，从头），b8，lr3e-4，mosaic0.5，scale0.5 | 100 | 0/1/2 | 3×2.6 h |
| R2 | R1 + **修复版** STIoU | 100 | 0/1/2 | 7.8 h |
| R3 | R1 + 一个代表性模块（SBFE4，**缩放到 2.6M**） | 100 | 0/1/2 | 7.8 h |
| R4（可选） | R1 + **原版** STIoU（量化 bug 的纯效应） | 100 | 0/1/2 | 7.8 h |

合计约 **27 GPU·h**。判定：只有 `AP_S(R2) − AP_S(R1) > MDE(n=3) ≈ 0.027`（或 n=6 时 >0.019）才可宣称"STIoU 对小目标有效"。

---

## 6. 现有结论的取舍清单

**可直接采信（无需重跑）**

1. STIoU 的**当前实现**有害：三组成对 A/B 一致 −0.19~−0.23，效应量 ≫ 噪声。
2. 数据集事实：12,700 / 5,077 / 7,599 图；192,423 框；0 个非法标注；0 文件名交集；56.8% val 目标 <32²；>96² 目标仅 1 个。
3. 泄漏事实：304/5,077 字节重复、66.1% ±2 帧近邻、纯段比例 0%。
4. `results.csv` 作为**运行记录**可信（loss 曲线、mAP 曲线是真实发生过的），但**不可跨协议比较**。
5. "Exp1（0.3505）是仓库中唯一收敛且最高的 2.6M 基线"。

**必须重跑才能下结论**

1. 任何关于"模块对小目标无贡献"的论断（AP_S 从未被测过；参数量差 18–20×；30 epoch 未收敛；单种子）。
2. 三个 YOLO11 基线数值差异的归因（预训练/批大小/lr 的效应被 +0.042 环境偏移淹没）。
3. Exp24 作为"SAFE-YOLO 最终模型"（mAP50-95 = 0.165，box_loss = 924）。
4. Exp15（仅 1 epoch）、Exp3（16 epoch 早停）、Exp13/14（43 epoch 中断）的任何排名。
5. 与文献的绝对数值比较（泄漏未处理）。

---

## 附录 A：证据索引

| 编号 | 文件:行 | 内容 |
|---|---|---|
| A1 | `ultralytics/ultralytics/nn/modules/LSTIoU.py:146` | `return stiou.squeeze(-1)` → (N,) |
| A2 | `LSTIoU.py:95-96` | `s_gt=w2*h2` / `alpha=exp(-s_gt/1024)` 单位错配 |
| A3 | `LSTIoU.py:106,111` | `c_diag=w2²+h2²`，T2 分母仅 GT 对角线 |
| A4 | `LSTIoU.py:129-136` | `with torch.no_grad()` 包住 T4 ⇒ 梯度 0 |
| A5 | `LSTIoU.py:114-122` | `enc_w/enc_h`（外接矩形）+ `w_diff`（有界） |
| A6 | `LSTIoU.py:118-125` | `w_w ≤ 1` ⇒ `Ω ≤ 0.80`（有界） |
| A7 | `ultralytics/ultralytics/utils/loss.py:132,149` | `weight=(N,1)`、`((1-iou)*weight).sum()` |
| A8 | `loss.py:446` | `target_bboxes / stride_tensor`（网格单位） |
| A9 | `loss.py:54` | `loss[0] *= self.hyp.box`（×7.5） |
| A10 | `ultralytics/.../utils/metrics.py:1100-1102` | `keys` 只有 4 个，无 `_small` |
| A11 | `metrics.py:1128-1132` | `results_dict` 由 keys+fitness 构成 |
| A12 | `AP_small_export.py:36-38` | `.get('..._small', 0)` ⇒ 恒 0 |
| A13 | `Ablation_Study_Size_Metrics.csv:2-4` | 三列全 0 |
| A14 | `ultralytics/.../engine/trainer.py:682-684` | `.pt` 无条件加载权重 ⇒ `pretrained:false` 无效 |
| A15 | `Pest24_Ablation_Study/Exp21_YOLO11n+STIoU/results.csv:2,31` | box_loss 1882 → 999 |
| A16 | `Exp24_YOLO_SAFE/results.csv:2,31` | box_loss 1664 → 924.5；mAP50-95 0.165 |
| A17 | `Exp1_YOLOv11_Original/results.csv:51` | 0.35047（50 ep 收敛） |
| A18 | `Pest24_Ablation_Study-server/yolo11/results.csv` ≡ `-server/P2P5_3scale/results.csv` | 复制件 |
| A19 | `YAML/SE.yaml`（无 `scales:` 段） | 建模 48.538M，而非 2.6M |
| A20 | `nn/modules/__init__.py:215`、`nn/tasks.py:83` | `SDMDA_Full` 被注释 ⇒ 配置不可构建 |
| A21 | `YAML/ACSF3_only.yaml` | 文件缺失（但存在对应 checkpoint） |

## 附录 B：本次审计新增文件

| 文件 | 用途 |
|---|---|
| `audit/stiou_unit_probe.py` | 解析用例、T4 梯度检查、形状契约、真实 batch A/B |
| `audit/eval_ap_size.py` | COCOeval 口径 AP/AP_S/AP_M/AP_L |
| `audit/leak_check.py` | 交集/md5/帧近邻体检 + 去重列表生成 |
| `audit/protocol_stats.py` | 收敛斜率、末 10 std、成对重跑 Δ、MDE |