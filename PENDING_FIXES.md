# PENDING_FIXES — 动手改之前先看这个

> **2026-11-25 状态更新**：P0-1、P0-3、P0-4、P1-6、P1-7、P1-8 已落地。
> P0-2 已用真实 Pest24 生成 `configs/data/splits/segment_v1/`（42 段、±2 帧 guard、跨 split 无字节重复）。
> P2-9 已新增 `ACSFv2` / `SBFEv2`，原生通道、输入条件门控和完整损失反传均通过；正式精度仍需多种子训练。
> 另修复空 `scale=""` 误触发 M/L/X C3k 分支的解析问题，以及 MPS 下 TAL 重复布尔索引问题。
> STIoU 的形状、面积单位和 T4 梯度回归测试全部通过；默认训练仍使用 CIoU。
> **待处理：P0-5（需对照实验）及 V2 的同协议正式训练。** 下文保留原始诊断，便于追溯。

按优先级排列。每条都给 **文件:行 → 现象 → 改法**。
背景与证据见 `MODIFICATION_PLAN.md`。

---

## P0-1 自定义 YAML 全部缺 `scales` 键 → 模型大 20 倍

**现象**：`configs/models/*.yaml`（除 `yolo11.yaml`）没有 `scales:` / `scale:` /
`depth_multiple` / `width_multiple`。`ultralytics/nn/tasks.py:1588` 回落
`depth=width=1.0`，于是 `Conv, [64, 3, 2]` 保持 64 而不是 n 档的 16。

**实测代价**：`ACSF4` = 53.96M / 163.7 GFLOPs，而基线 YOLO11n = 2.59M / 6.5 GFLOPs。
补上 `width_multiple: 0.25 / depth_multiple: 0.50` 后 `ACSF4` 变成 **2.91M / 13.3 GFLOPs**。

**改法**（每个自定义 YAML 顶部加三行，或改用 `yolo11.yaml` 派生）：

```yaml
depth_multiple: 0.50
width_multiple: 0.25
max_channels: 1024
```

⚠ 改完会撞 P0-4，两个必须一起改。

**2026-11-25 追加修复**：自定义文件名会让 `guess_model_scale()` 返回 `""`，而 `"" in "mlx"` 为真，
导致 C3k2 被错误切到 C3k。`tasks.py` 已改成 `if scale and scale in "mlx"`（A2C2f 同理）；
`tools/audit/fusion_v2_unit_probe.py` 会逐层断言 V2 前 23 层参数量与原生 n/24 类完全一致。

---

## P0-2 val 与 train 是同源视频的交错帧

**现象**：文件名交集为 0，但按内容比对：val 中 **304/5077 (6.0%)** 与 train 字节级相同；
**66.1%** 的 val 图在 train 里有 ±2 帧近邻；按 1000 帧分块，**纯块比例 0%**。

**后果**：所有绝对指标偏高，且**大容量模型被系统性优待**，直接把"容量效应"伪装成"模块效应"。

**改法**：按**视频段**整体重划 split（不要逐帧删 —— 实测会剔掉 74.4% 训练集）。
用 `tools/audit/leak_check.py` 先体检：

```bash
python tools/audit/leak_check.py --data-root /public/home/zhaozhiyao/SAFE-yolo/Pest24
```

产出 `train/val/test.txt` 的三个新列表，保持 `train ∩ val = ∅` 且**无同段**。

---

## P0-3 STIoU 的形状契约违规（当前已禁用，恢复前必须修）

**现象**：`ultralytics/nn/modules/LSTIoU.py:146` `return stiou.squeeze(-1)` → `(N,)`，
而 `bbox_iou` 返回 `(N,1)`。`utils/loss.py:149` 的
`((1.0 - iou) * weight)`（weight 是 `(N,1)`）广播成 `(N,N)` 外积，
损失被放大 ≈ 正样本数倍（实测 ×419，box_loss 1.18 → 494.7，`box:cls` 从 1.54:1 变 679:1）。

**改法**（三处一起）：
1. `LSTIoU.py:146`：`return stiou`（不 squeeze），保证 `(N,1)`。
2. α 面积门控：`small_area_ref=1024` 是 px²，但传入的是**网格单位**（`loss.py:446` 已除 stride）。
   要么把两框乘回 stride，要么把阈值改成按 stride 归一。
3. `LSTIoU.py:129-136` 的 T4 整段在 `torch.no_grad()` 里 → 梯度恒 0，"抑制宽高比漂移"从未生效。

**本次实现**：`bbox_stiou(..., stride=...)` 新增可选逐样本步长，面积门控换算到 px²；
返回 `(N,1)`，且仅 `alpha_ciou` 在 `no_grad` 中，`v` 保留梯度。`utils/LSTIoU.py` 与
`nn/modules/LSTIoU.py` 已同步，回归探针为 `tools/audit/stiou_unit_probe.py`。

`utils/loss.py` 现在仍是 `bbox_iou(CIoU=True)`，**保持这样**，别急着切回去。

---

## P0-4 `parse_model` 没给注意力模块注入真实通道 → 缩放到 n 档必崩

**现象**：`configs/models/SE.yaml` 等把通道数硬编码成 `512`，`parse_model` 走到 `else` 分支
直接用 YAML 里的数字。`width=1.0` 时凑巧对上，`width=0.25` 时报
`mat1 and mat2 shapes cannot be multiplied (1x128 and 512x32)`。

**改法**：`ultralytics/nn/tasks.py` 的 `parse_model` 里，SBFE 分支旁加：

```python
elif m in {SE, ECA, CBAM, CoordAtt, SDMDA_C, SDMDA_S, SDMDA_CBAMLike, SDMDA_NoSTD, SDMDA_Full}:
    f = _norm_f(f)
    if len(f) != 1:
        raise ValueError(f"{m.__name__} expects one input layer, got {f}")
    c1 = ch[f[0]]
    args = [c1, *args[1:]]  # 用真实输入通道覆盖 YAML 里的硬编码值
    c2 = c1
```

（需要先把这些类 import 进 `tasks.py`。）

---

## P0-5 四尺度下 P4/P5 正样本恒为 0

**现象**：`tal_topk` 是**全局 10**（`utils/loss.py:353`，不是 `tal.py:33` 的 13），
`align_metric = s^0.5·IoU^6`。实测四尺度模型的 TAL 正样本分布：
P2 **75.4%** / P3 24.6% / P4 **0.0%** / P5 **0.0%**，P4/P5 的回归梯度精确为 `0.000e+00`。

**后果**：四尺度头自我剪枝成两尺度；P2 头独占 8.45 GMAC（2.7× 整个 YOLO11n）。

**可选改法**（三选一，需实验定）：
- **A（推荐）**：删 P2 检测层，回 P3–P5 三尺度。实测同容量下分数更高且快 1.9×。
- **B**：给 TAL 加每尺度配额（`tal.py` `get_pos_mask` 内约 9 行 + 构造 assigner 处 3 行）。
- **C**：P2 只做辅助监督（独立子头 + 独立 assigner，推理丢弃）。

---

## P1-6 YAML 层索引差一：检测头吃的是未融合的 Concat

**现象**：`configs/models/ACSF4.yaml:54-57` 与 `SBFE4.yaml:54` 写 `[19,22,25,28]`，
但那是 **Concat 层**；C3k2 融合输出在 `[20,23,26,29]`。
从 ckpt 实测四条对齐卷积的 `in_ch = 512/1280/1536/1536`（应为 128/256/512/1024），
与 Concat 的通道数逐一对上。

**改法**：`[19,22,25,28]` → `[20,23,26,29]`（`SBFE+ACSF-4.yaml:57` 已经是对的）。
顺带省 5.5 GMAC。

---

## P1-7 SBFE 多输出未解包导致嵌套通道列表（已修）

**原始现象**：`configs/models/SBFE.yaml` 把同一个多输出层写成 `[23,23,23]` 直接喂给
Detect，使检测头拿到嵌套 list，实测 `TypeError: list // int`。

**实际修复**：SBFE 的每个输出确实是 `hidden` 通道，因此 `parse_model` 保留
`c2 = [hidden] * len(in_channels)`；YAML 改为三个显式 `Index` 解包后再接 Detect。
不能改成 `c2 = list(in_channels)`，否则元数据会与 SBFE 的真实输出通道不一致。
同时修掉了根目录 `SBFE/sbfe.py` 中 `SBFE3.forward` 对不存在的 `self.fuse` 的调用。

---

## P1-8 `SDMDA_Full` 导出被注释掉

**现象**：`ultralytics/nn/modules/__init__.py:117` 与 `nn/tasks.py:83` 都是 `# SDMDA_Full`。
直接用 `YAML/SD_MDA.yaml` 建模型会 `KeyError: 'SDMDA_Full'`。

**改法**：取消注释，并把 `SD_MDA.py` 里的五个类一起 import 到 `tasks.py`，
再套用 P0-4 的通道注入分支。

---

## P2-9 ACSF / SBFE 的"自适应"是假的（设计层面，不是 bug）

- `ACSF.acsf` 里 `y=(1-α)(x+agg)+α·x` 代数上严格等于 `x + 0.75·agg`，α 被消掉。
- 权重是 4 个**与输入无关**的全局标量；30 epoch 后实测仍在 init 附近
  （`[0.235,0.274,0.256,0.235]`）；SBFE 更糟，塌缩到 `[0.094,0.906,0,0]`（P4/P5 进 ReLU 死区）。
- SBFE 与 ACSF 数学恒等（`max|Δ| = 0.0`），只差一个 depthwise refine 和初值。

**改法**：二选一，或换成 `ACSF/l2h_fuse.py`（单向往上注入、输入条件化门控、
无 nearest、0.083 GMAC）。不要串联。

---

## 附：已被本轮改动修掉的（无需再处理）

- `ultralytics/nn/tasks.py` 现在**正常导入** `ACSF/ACSF3/DetectP2P5/L2HFuse`，
  不再依赖训练脚本往 `parse_model.__globals__` 注入 → `YOLO(yaml).val()/predict()` 可直接调用。
- `train.py` 去掉硬编码 `/workspace`，所有路径从文件位置推导。