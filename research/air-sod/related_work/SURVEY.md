# 文献调研：小目标检测中的高分辨率尺度与多尺度融合

> 检索时间 2026-11-29。来源 arXiv / OpenAlex / IEEE / Elsevier。
> 目的不是罗列，而是回答一个问题：**我们的"融合宽度与检测宽度解耦"在现有工作里有没有被做过？**

---

## 1. 领域现状：被"改进 YOLO"淹没

以 `"small object detection"` 检索 2024 年以后的文献，绝大多数是"在 YOLOv5/v7/v8/v10/v11 上换一个注意力模块 + 换一个 neck 融合 + 在 VisDrone 上报 +1~2 mAP50"这一形态：

- HIC-YOLOv5 (2024, 311 cites)、MASF-YOLO (2025, 53)、FO-YOLO (2025)、AMFE-YOLO (2025)、MYOLO-Drone (2025)、RDDR-YOLO、HSM-YOLO、ESGN-YOLO、CMD-YOLO…

这类工作的共同问题：**对照基线往往没有调平**（训练轮数、增强、初始化不同），增益多是 1 mAP50 量级，且很少给算力账。

**对我们的意义**：这个赛道是红海，但也说明 SCI 二区接受"方法 + 充分消融 + VisDrone"这一形态。关键是把**归因**做扎实——这正是我们的强项（69 次受控训练 + 2σ 判据 + 零重叠种子）。

## 2. 真正需要正面对比的几条线

### 2.1 高分辨率尺度 / P2 分支

| 工作 | 做法 | 与我们的差异 |
|---|---|---|
| **SPNet** (2026) | 统计发现 VisDrone 上 P5 只贡献 6.76% 检出，于是剪掉深层、把预算转到 P3–P4，1.48M 参数，mAP50 44.6 | 他们**转向 P3–P4**；我们实测**收益在 stride 4**，且 P2 单独加入有害（−0.0053），必须配融合。我们复现了他们的 P5 观察（我们测到 1.2%，比他们更极端） |
| **QueryDet** (CVPR 2022) | 稀疏查询：只在可能含小目标的区域做高分辨率计算 | 需要额外的前景预测分支与两阶段推理；我们是单阶段、结构层面的宽度分配 |
| **SAHI** (ICIP 2022, 919 cites) | 切图推理 + 微调，VisDrone 上 AP +6.8%，**不需重训** | **最强的"廉价替代"**，必须在对比里出现。它的代价在推理端（多切图），我们的代价在训练端（一次性）。论文里要给出同延迟下的对比 |

### 2.2 多尺度融合

| 工作 | 做法 | 与我们的差异 |
|---|---|---|
| **FFCA-YOLO** (TGRS 2024, 752) | FEM/FFM/SCAM 三个轻量模块，强调"尽量不增加复杂度" | 仍是"加模块"路线；我们指出**复杂度不在模块而在检测头宽度** |
| **CFPT** (2025, 149) | 跨层特征金字塔 Transformer，免上采样，线性复杂度 | 用注意力做跨层交互，参数量与实现都更重；且我们的实验显示注意力门控在此设定下会塌缩 |
| **Gold-YOLO** (NeurIPS 2023, 977) | Gather-and-Distribute 融合，卷积 + 自注意力 | GD 在 neck 内做全宽融合；我们关注的是**融合宽度如何传递到检测头**，与之正交、可叠加 |
| **GSF4**（本仓库，我们的对照） | 四尺度标量门控融合，统一投影到 256 | 本文的直接对手：AP 0.1599 但 28.79 GF，其中 **77.2% 是检测头** |

### 2.3 上采样

- **DySample** (ICCV 2023, 1245 cites)：把上采样表述为点采样，极轻量，优于 CARAFE 系。
- 我们的 NDF 目前用 nearest + adaptive_avg_pool 做跨尺度对齐。**DySample 是可以替换进去的组件**，应作为消融项（换更高保真的上采样能否进一步缩小窄带宽度）。

## 3. 缺口在哪（本文的立足点）

现有工作都在优化"**融合什么、怎么融合**"，没有人算过"**融合产生的表示以多宽送进检测头**"这笔账。

我们的实测事实：

1. 检测头开销 ∝ H·W·C²。在 stride 4（160×160）上把宽度从 64 提到 256，头部开销涨 16 倍。
2. GSF4 的 28.79 GF 里 22.2 GF（77.2%）是检测头，融合模块本身只有 0.73 GF（2.5%）。
3. 标准 YOLO 本来就是逐级递减宽度（64/128/256），**多尺度融合把这个好性质破坏了**——为了让四个尺度能相加，先把它们统一成同一宽度 256。
4. 因此"加 P2 必然 4.5 倍开销"是实现假象，不是原理必然。

**→ 本文主张：把"跨尺度交换的宽度"与"检测头宽度"解耦。跨尺度信息只需经过低维载体；检测头宽度应按分辨率逐级递减。**

这是"算力归属"层面的贡献，不是又一个模块堆叠，与上面所有工作都不重复。

## 4. 次要观察（可作为讨论/附录）

- 我们在同一协议下测了 10 个注意力变体（SE/ECA/CBAM/CoordAtt/SD-MDA 及其消融），**全部劣化 0.013–0.014 AP**，且彼此差异（0.0017）小于噪声。查证发现门控塌缩成输入无关的常数缩放。
  这与大量"注意力涨点"的文献结论相反，原因是我们的协议固定了 COCO 初始化、通道数与训练预算。
  **可作为一节讨论**，但不能作为主要卖点（审稿人会觉得是在否定别人）。
- RIMSC 类"轻量化模块"若同时削掉 SPPF/C2PSA，测出来的就不是模块本身（我们复测：−0.0563 → −0.0053）。

---

## 引用清单（待补 PDF）

1. SPNet: Rethinking Feature Pyramids for Aerial Small Object Detection, 2026
2. FFCA-YOLO for Small Object Detection in Remote Sensing Images, IEEE TGRS 2024
3. Cross-Layer Feature Pyramid Transformer for Small Object Detection in Aerial Images, 2025
4. Gold-YOLO: Efficient Object Detector via Gather-and-Distribute Mechanism, NeurIPS 2023
5. QueryDet: Accelerating Sparse High-Resolution Detector for Small Object Detection, CVPR 2022
6. Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection, ICIP 2022
7. DySample: Learning to Upsample by Learning to Sample, ICCV 2023
8. Drone-DETR: Efficient Small Object Detection for Remote Sensing Image, 2024
9. VisDrone 数据集原始论文 (Zhu et al.)
10. Ultralytics YOLO11 技术报告
