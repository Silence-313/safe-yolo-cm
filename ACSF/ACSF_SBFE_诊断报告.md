# ACSF / SBFE 根因诊断报告（Pest24 · YOLO11 fork）

所有数字均为本机实测（`/opt/miniconda3/envs/YOLOv8/bin/python`，torch 2.10.0，CPU 推理；训练耗时取 `results.csv` 的 `time` 列）。

---

## 0. 先纠正三个被写进"已知事实"的前提（否则根因会被判错）

| 前提 | 实测 | 证据 |
|---|---|---|
| "原生 2.6M vs ACSF4" 是同一容量对比 | **否**。所有自建 YAML 都没有 `scales:`/`scale:`，`parse_model` 落到 `depth,width=1.0`，即宽度 1.0 的模型 | `tasks.py:1588-1593`；`ACSF4.yaml` 建出 `Conv [3,64,3,2]` 而非 `[3,16,3,2]`，53.96M/163.7 GFLOPs |
| "ACSF 前 4 路为 128/256/512/1024" | **实际是 512/1280/1536/1536**（Concat 层）。YAML 索引差 1，取到了 C3k2 **之前**的 concat | `ACSF4.yaml:54-57` 写 `[19,22,25,28]`；实测 layer19=Concat(512@160²)、22=Concat(1280@80²)、25=Concat(1536@40²)、28=Concat(1536@20²)；C3k2 输出在 20/23/26/29 |
| "ACSF 让训练慢 7 倍" | 7× 主要来自 4 尺度 + 宽度 1.0；ACSF 本体只占 **+17.6%** | ACSF4 286.5 s/ep vs 同构 4 尺度无融合基线 243.7 s/ep（两者 FLOPs 完全相同：81.19 GMAC）；yolo11n 68.8 s/ep |

容量对比表（实测）：

| 模型 | Params | GMAC@640 | s/epoch | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| yolo11n (2.6M) | 2.59M | 3.17 | 68.8 | 0.5396 | 0.3296 |
| **P2P5_4scale（4 尺度，无融合，正确对照）** | **53.96M** | **81.19** | **243.7** | **0.6247** | **0.4049** |
| ACSF4 | 53.96M | 81.19 | 286.5 | 0.6361 | 0.4135 |
| SBFE4 | 53.97M | 81.27 | 285.4 | 0.6209 | 0.4030 |
| SBFE+ACSF-4 | 52.64M | 75.21 | 292.9 | 0.6149 | 0.3953 |
| ACSF3_only（从 ckpt 反解） | 47.93M | – | 154.2 | 0.6434 | 0.4154 |
| SE / ECA / CBAM / CoordAtt（3 尺度同容量） | 48.3–48.5M | – | 147–155 | 0.6214 / 0.6194 / 0.6163 / 0.6261 | – |

**结论：ACSF 的真实边际收益 = 对匹配基线的 +1.14 mAP50 / +0.86 mAP50-95；SBFE 与串联 = 负收益（比"什么都不加"更差）。"比原生 +10 mAP"是 20 倍参数容量的假象。**

运行间方差：同一配置在两台服务器上差 0.036–0.064 mAP50（ACSF4: 0.5906 vs 0.6361；ACSF3: 0.5796 vs 0.6434），且 **ACSF3/ACSF4 的排序在两组里翻转**。所以"ACSF3 最好"不成立（见 §1.6）；"串联最差"在两组里都成立。

---

## 1. 机制清单

### M1 α=0.25 的"残差保护"是错误叙事
- **代码**：`acsf.py:42` `y = (1-α)*(x[i]+agg) + α*x[i]`，α=0.25。
- **代数**：`0.75(x+agg)+0.25x = x + 0.75·agg`。x 的系数**恰好为 1.0**，没有任何衰减（数值验证 max err 9.5e-7）。
- **后果**：不存在"保护原特征"——原特征本来就 100% 直通；真正被"加权"的是**其它尺度**，且系数固定 0.75，不随 x 变化。
- **对 P2**：`Σ_{j≠0} 0.75·w_j = 0.75(1-w_0) = 0.57`。trained 权重下实测 `‖0.75·agg‖/‖x_P2‖ = 0.377`，`cos = 0.46` → P2 输出能量被抬高 1.22×，其中 38% 的模长来自 P3/P4/P5 的上采样。P2 的对比度/信噪比被稀释到 82%。

### M2 nearest 上采样：只能给"块"，不能给"语义"，还会造假边缘
- **代码**：`acsf.py:39`、`sbfe.py:49`、`sbfe.py:161` 全部 `mode="nearest"`。
- **张量后果（实测，4 张真实图 + trained 权重）**：
  - P5 20×20 → P2 160×160：一个 P5 像素复制成 8×8=64 份；每通道空间自由度 400/25600 = **1.56%**；P3/P4 分支 25%/6.25%；三者合计上界 32.8%。
  - 分支内 8×8 / 4×4 / 2×2 块内方差 = **恰好 0.00e+00**（严格分块常数）。
  - 合并后的注入项：水平差分能量 **100% 落在 2 px 块边界列**（自然特征约 50%）。即注入项唯一的高频成分是 8/16/32 输入像素周期的**正交网格边**。
  - P2 输出高频能量 out/in = **1.173**；SBFE 侧 = **0.575**。
- **对 Pest24**：P5 一个 cell = 32×32 输入像素 ≥ 中位目标（本机复算 25.2 px / 用户口径 29 px）；**74.8% 的框 < 32 px**，66.7% 落在 16–32 px。目标比一个 P5 像素还小 → P5 最多给"这块区域有东西"的 1 个标量，无法定位、无法分离相邻虫体。P2 上中位目标仅 29/4 ≈ 7.3 px（本机 6.3 px），而注入项最细只能表达 2 个 P2 像素（=8 输入像素）的结构 → 比目标边界细节粗 2–4 倍。结论：**语义补不了细节，只加了块状偏置与 32 px 周期假边缘**。
- **反方向同样坏**：`i=3`（P5）时 `F.interpolate` 是**下采样**，nearest 下采样 = 每 8 像素点采样 → 混叠。实测 P5 高频能量 out/in = **1.78×**，即顶层语义被 P2/P3/P4 的点采样混叠污染。模块是**双向污染**，不只是"P5 污染 P2"。

### M3 "自适应"是假的：4 个输入无关标量，且实测没学到东西
- **代码**：`acsf.py:16,18-20,28`；`sbfe.py:24,31-33`。`w = ReLU(θ)/ΣReLU(θ)`，θ 与输入无关。
- **checkpoint 实测**（trained 30 ep）：
  | run | 参数 | 归一化权重 | 与 init 偏差 |
  |---|---|---|---|
  | ACSF3_only (0.6434) | [1.035,0.985,0.985] | [0.344,0.328,0.328] | max 1.1 pp |
  | ACSF4 Exp19 | [0.930,1.083,1.013,0.928] | [0.235,0.274,0.256,0.235] | max 2.4 pp |
  | ACSF4 Exp23 | [0.934,1.081,0.963,0.959] | [0.237,0.275,0.245,0.243] | max 2.5 pp |
  | SBFE4 Exp22 | [0.697,**6.738**,**−0.673**,**−0.739**] | [0.094,**0.906**,**0.0**,**0.0**] | 先验 [0.469,0.313,0.156,0.063] 被完全摧毁 |
- **结论**：ACSF 的"adaptive routing"在 30 epoch 后仍是**均匀静态平均**（偏差 <2.5 pp，远小于尺度间差异）；SBFE 则塌缩成"给所有尺度无条件加 0.906×P3"，P4/P5 权重**恰好为 0**——ReLU 的吸收态：一旦 θ≤0，`∂w/∂θ = 0`，该尺度**永久死亡**，梯度再也回不来。所谓"尺度偏置先验 [1.5,1.0,0.5,0.2]"在训练后完全不存在。
- **机理**：`ReLU` 无下界 + 无温度 softmax + 分母 `+1e-6`。当所有 θ≤0 时输出恒等于 0 → 模块退化为恒等映射且**无梯度**（静默失效）。四个标量共享一个和归一化，梯度 ∝ `0.75·⟨∂L/∂y, up(x_j)⟩`，尺度间量纲差异（P2 方差 >> P5）会让早期梯度把 P5 直接推负。
- **什么叫真自适应**：SE 式通道门控 `σ(W·GAP(x))`、空间门控 `σ(Conv(cat(donor,receiver)))`、DySample 的 offset 学习——都必须以**输入张量**为条件。

### M4 通道压到 256：不是 7× 的主因，但它是 P2 头部爆炸的引信
- **代码/YAML**：`SBFE+ACSF-4.yaml:66-69` 4 个 `Conv [256,1,1]`；`SBFE4.yaml:54` 的 hidden=256。
- **实测 FLOPs 归因（ACSF4，81.19 GMAC @640）**：
  | 项 | GMAC | 占比 |
  |---|---|---|
  | 4 个对齐 1×1（512/1280/1536/1536→256） | 3.36+2.10+0.63+0.16 = **6.25** | 7.7% |
  | 其中仅 P2 那一个（512→256@160²） | 3.36 | 4.1%，**> 整个 yolo11n（3.17）** |
  | 若按"本意"128→256@160² | 0.84 | 1.0% |
  | DetectP2P5 头部 | 11.23 | 13.8% |
  | 其中仅 P2 层（256ch@160²） | **8.45**（cv2 4.82 + cv3 3.63） | 10.4%，**2.7× 整个 yolo11n** |
- **结论**：1×1 卷积本身只占 7.7%，不是 7× 的来源；真正被"统一到 256"放大的是 **P2 检测头**（8.45 GMAC）与整条 160×160 通路。把 P2 通路按原生 128 通道算，P2 头可降到约 4.2 GMAC。128→256 的扩张是**零信息增益**（rank ≤128）的纯浪费。

### M5 串联 = 同一操作做两遍，且第二遍输入已被抹平
- **代码**：`SBFE+ACSF-4.yaml:57,74`；`SBFE/sbfe.py`（训练脚本实际 import 的副本）。
- **实测**：SBFE4 0.6209 / 串联 0.6149（匹配基线 P2P5_4scale 0.6247）→ **两者都低于"不融合"**；服务器 B 同样：SBFE4 0.5851 / 串联 0.5600 / 基线(4 尺度) 0.5734。
- **机理**：(a) 两个模块都在做 `Σ_j w_j·up(x_j)`，串联只是迭代两次线性平滑，第二次的输入 `y_i = x_i + 0.75·agg` 已含 38% 的跨尺度成分，"尺度差异"正是被第一次抹掉的东西 → 第二次聚合的边际信息 ≈ 0；(b) SBFE 的 depthwise refine 在 4 尺度上再滤一次，P2 高频被二次衰减（实测单次 SBFE 已把 P2 高频能量压到 0.575×）；(c) 两套标量权重互相抵消：ACSF 均匀 0.25/0.75，SBFE 偏置塌缩成 P3 单点 0.906 → 串联后的等效核 ≈ 0.75·(0.906·up(P3)) + …，P4/P5 通道被双重压制；(d) 参数预算不变但有效深度增加，30 epoch/scratch 下收敛更差。

### M6 SBFE 与 ACSF 是同一个算子
- **证明（实测）**：令 SBFE 的 `align=I`、`refine=I`、`bias=ones`，与 ACSF 在同一输入上 `max|Δ| = 0.0`（逐位相等）。
- 差异只有两项：**depthwise refine**、**权重初值先验**。详见 §2。

### M7 SBFE 在 init 时是"随机重表征"，不是残差
- **代码**：`sbfe.py:26-29` depthwise 3×3（bias=True，无 BN），`sbfe.py:53`。
- **实测（init，同一输入）**：`‖y−x‖/‖x‖`：ACSF 0.325（= 纯注入），**SBFE 1.06**；`cos(y,x) = 0.003`（几乎正交）。`cos(0.25x, y) = 0.003` → 那个"0.25 保护项"在输出里几乎不存在。
- **后果**：SBFE 一上来就把 P2–P5 特征替换成"随机 9-tap 滤波后的版本"，neck→head 的信息通道在 init 就被打断，必须靠训练重新学出 identity。trained 权重下 P2 高频能量仍只有输入的 **0.575×**，自相关 lag1 0.491→0.706（变糊）→ **小目标赖以定位的细节被系统性低通**。这是 SBFE < ACSF、串联最差的直接原因之一。

### M8 `c2 = [hidden]*len(in_channels)` 会毒化 ch 图
- **代码**：`tasks.py:1860`；配合 `conv.py:644-663` 的 `Index`。
- **后果**：`ch[30]` 变成 list。任何按 int 消费 `ch[f]` 的下游都会炸：`YAML/SBFE.yaml:79` `[[23,23,23],1,Detect,[nc]]` 实测 `TypeError: unsupported operand type(s) for //: 'list' and 'int'`（`head.py:94`）。作者用 `Index` 分支（`tasks.py:1763-1773`）打补丁，但 `Index` 吃到 tensor 时**不报错**，静默返回 `x[0]`（丢掉 batch 维）——这是静默错误源。

### M9 3 尺度 YAML 全部不可运行 / 配置丢失
- `YAML/ACSF.yaml:49` `[[16,19,22],1,ACSF3,[]]`：三路通道 256/512/1024 未对齐 → 实测 `RuntimeError: size of tensor a (512) must match tensor b (1024)`。**仓库里的 3 尺度配置跑不起来**；`ACSF3_only` 用的是 `/public/home/.../YAML/ACSF3_only.yaml`，该文件**已不在仓库中**（从 ckpt 反解：3 个 256 对齐 Conv + ACSF3 + 3 个 Index，47.93M）。`YAML/P2P5_4scale.yaml` 同样缺失。
- 因此"ACSF3 最好"这一结论目前**不可复现**。

### M10 两处 `SBFE` 类身份分裂
- `tasks.py:113` 用根目录 `SBFE/sbfe.py`；`modules/__init__.py:120` 用 `ultralytics/.../modules/sbfe.py`。实测两者 `is` 为 False（不同类对象）→ `m in {SBFE, SBFE3}` 的身份判断在别的 import 路径下会失效，静默落进 else 分支（不传 in_channels）。

---

## 2. ACSF vs SBFE 逐项对照

| 环节 | ACSF (`acsf.py:22-45`) | SBFE (`sbfe.py:35-57`) | 实质差异？ |
|---|---|---|---|
| 通道对齐 | 无，依赖 YAML 外部 4 个 1×1 | 内置 `align` 1×1 → hidden (`19-22`) | 仅位置不同 |
| 权重来源 | θ init=1 → 均匀 0.25 (`16,18-20`) | θ init=[1.5,1,0.5,0.2] → [0.469,0.313,0.156,0.063] (`24,31-33`) | **仅初值** |
| 归一化 | `ReLU/Σ+1e-6` | 同式 | 相同 |
| 输入条件性 | 无 | 无 | 相同 |
| 重采样 | `interpolate(nearest)` (`39`) | 同 (`49`) | 相同 |
| 聚合 | `Σ_{j≠i} w_j·up(x_j)` (`35-40`) | 同 (`46-50`) | 相同 |
| refine | 无 | depthwise 3×3 per level (`26-29,52`) | **差异 1** |
| 残差式 | `(1-α)(x+agg)+αx` (`42`) | `(1-α)(refined+agg)+αx` (`53`) | 同式，x→refined |
| 输出 | list，4×256ch | list，4×hidden | 相同 |
| 3 尺度版本 | `ACSF3`：同构，无 get_weights (`47-76`) | `SBFE3`：**算子都不一样**（`sbfe.py:163` 无 α、无 refine）且 forward 直接崩 | 不一致 |
| 等价性 | — | `align=I, refine=I, prior=1` 时 **max\|Δ\|=0.0** | **同一算子** |

**差异只有 2 项：是否有 depthwise refine、是否有权重初值先验。** 作为两个"创新点"不可辩护：第二个是第一个的超集，且两者数学上恒等（在唯一差异项被置为恒等映射时逐位相等）。

---

## 3. 判决

| 模块 | 判决 | 依据 |
|---|---|---|
| **ACSF / ACSF3** | **删除（重写替换）** | 权重实测未学习（Δ<2.5 pp）→ 静态平均；P2 被 0.75 强度块状污染；P5 被 8× 点采样混叠；唯一正确的东西是"identity + 注入"的骨架，保留在重写里。对匹配基线 +1.14，落在噪声带内 |
| **SBFE / SBFE3** | **删除（不保留）** | 对匹配基线 **−0.38**（0.6209 vs 0.6247），两组服务器都是负；init 时 `cos(y,x)=0.003`（随机重表征）；refine 把 P2 高频压到 0.575×；先验在训练中塌缩为 P3 单点、两路权重死 0；3 尺度副本 forward 必崩 |
| **ACSF + SBFE 串联** | **删除** | 两组服务器均为全表最差（0.5600 / 0.6149）；同一线性算子做两遍，第二遍输入已被抹平 |
| **ACSF4 的 4 尺度 + P2 检测头** | **保留但降本** | 4 尺度本身有效（0.6247 vs 3 尺度 ~0.62 同容量），但 256 通道在 160² 上把头部撑到 8.45 GMAC；P2 头应用 128 通道，融合模块用 16 通道瓶颈 |
| **YAML 索引 19/22/25/28** | **修 bug** | 取到了 Concat 而非 C3k2 输出，检测头吃的是未 refine 的拼接特征；应改 20/23/26/29（`SBFE+ACSF-4.yaml` 已是正确写法） |
| **`c2=[hidden]*n` + Index 拆分** | **改** | 改为 `c2 = list(in_channels)`（每级原生通道），Index 分支已能处理 |
| **所有自建 YAML** | **补 `scale`** | 现在全是 width=1.0（53.96M），与 yolo11n 基线不可比；论文里必须报同容量基线 |

---

## 4. 重写方案：`L2HFuse`（单向往上注细节，输入条件门控）

设计约束与达成情况（实测）：

| 约束 | 达成 |
|---|---|
| 不用全局标量 | 门控 = SE 通道门（donor 统计）+ 空间门（receiver 均值图），全部以输入为条件 |
| 上采样不用 nearest | 跨层是**学习式 depthwise stride-2 下采样**（抗混叠）；奇数尺寸用 `bilinear` 兜底；全程无 nearest、无 8× 复制 |
| P2 只做"低层→高层"单向，不被污染 | P2 输出 = 恒等（实测 `‖y−x‖/‖x‖ = 0.000`），只作为 donor |
| FLOPs ≤ 原生 neck 15% | **0.083 GMAC = 13.1%**（yolo11n neck 0.636 GMAC），占整网 2.6%；52,122 参数 |
| 可直接替换 ACSF | 同 I/O 约定：`list[Tensor] → list[Tensor]`；输出**保持原生通道**，因此还能删掉 4 个对齐 1×1（−6.25 GMAC）与 4 个 Index |

文件：`ACSF/l2h_fuse.py`（自测已跑通：所有参数都有梯度，`no-grad params: none`）。

```python
class L2HFuse(nn.Module):
    """x = [P2, P3, P4, P5] -> [P2, P3, P4, P5] with identical channel counts."""

    def __init__(self, in_channels, width=16):
        super().__init__()
        self.n = len(in_channels)
        assert self.n >= 2, "need at least two levels"
        w = width
        self.down = nn.ModuleList([nn.Conv2d(c, c, 3, 2, 1, groups=c, bias=False) for c in in_channels[:-1]])
        self.proj = nn.ModuleList([nn.Conv2d(c, w, 1, bias=False) for c in in_channels[:-1]])
        self.norm = nn.ModuleList([nn.BatchNorm2d(w) for _ in in_channels[:-1]])
        self.refine = nn.ModuleList([nn.Conv2d(w, w, 3, 1, 1, groups=w, bias=True) for _ in in_channels[:-1]])
        r = max(4, w // 4)
        self.cgate = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(w, r, 1, bias=True), nn.SiLU(),
                nn.Conv2d(r, w, 1, bias=True), nn.Sigmoid(),
            )
            for _ in in_channels[:-1]
        ])
        self.sgate = nn.ModuleList([nn.Conv2d(1, 1, 3, 1, 1) for _ in in_channels[1:]])
        self.expand = nn.ModuleList([nn.Conv2d(w, c, 1, bias=False) for c in in_channels[1:]])
        for e in self.expand:  # small init: the module starts close to identity
            nn.init.normal_(e.weight, std=0.02)
        for g in self.sgate:
            nn.init.zeros_(g.weight)
            nn.init.zeros_(g.bias)

    @staticmethod
    def _match(t, ref):
        if t.shape[-2:] == ref.shape[-2:]:
            return t
        return F.interpolate(t, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x):
        outs = [x[0]]                                            # P2: donate only
        for i in range(1, self.n):
            d = self.proj[i - 1](self.down[i - 1](x[i - 1]))     # stride halved, width ch
            d = self.refine[i - 1](self.norm[i - 1](d))          # local detail (depthwise)
            d = d * self.cgate[i - 1](d)                         # channel gate: donor statistics
            s = torch.sigmoid(self.sgate[i - 1](x[i].mean(1, keepdim=True)))  # spatial gate: receiver
            outs.append(x[i] + self.expand[i - 1](self._match(d, x[i]) * s))
        return outs
```

配套改动：

```yaml
# 删掉 4 个 [*, 1, Conv, [256,1,1]]，直接：
- [[20, 23, 26, 29], 1, L2HFuse, [16]]   # 30，注意用 C3k2 输出而非 Concat
- [30, 1, Index, [0]]                    # 31 P2 128ch
- [30, 1, Index, [1]]                    # 32 P3 256ch
- [30, 1, Index, [2]]                    # 33 P4 512ch
- [30, 1, Index, [3]]                    # 34 P5 1024ch
- [[31, 32, 33, 34], 1, DetectP2P5, [nc]]
```

```python
# tasks.py parse_model 新增分支（放在 SBFE 分支旁）
elif m is L2HFuse:
    f = _norm_f(f)
    in_channels = [ch[x] for x in f]
    args = [in_channels]
    c2 = list(in_channels)      # 逐级原生通道；Index 分支已能处理 list
    save.extend(x % i for x in f if i != -1)
    save.append(i)
```

预期开销（实测+推导）：整网 81.19 → **≈70.8 GMAC（−12.8%）**、53.96M → ≈52.6M；其中 4 尺度本身仍占大头，但融合模块从"+6.25 GMAC 的对齐卷积 + 8.45 GMAC 的 256ch P2 头"降到"0.083 GMAC 融合 + 4.2 GMAC 的 128ch P2 头"。

---

## 5. 复现命令

```bash
PYTHONPATH="$PWD/ultralytics:$PWD" /opt/miniconda3/envs/YOLOv8/bin/python ACSF/l2h_fuse.py
```