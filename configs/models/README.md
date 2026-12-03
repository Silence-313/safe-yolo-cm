# 模型配置状态

> 2026-11-25：n 档缩放、注意力通道注入、融合索引与多输出解包已修复。
> 同日修复空字符串 `scale=""` 被误判为 M/L/X 的问题；自定义配置前 23 层现与原生 n 一致。
> “已测”表示构建及 256×256 前向通过；V2 另通过完整检测损失反传。结构可运行不代表精度结论。
> 下表参数量统一为 **24 类**；旧原生 80 类的 2.624M 不再与 24 类自定义模型混用。

| YAML | 结构 | 当前状态 | 参数量 / 备注 |
|---|---|---|---|
| `yolo11.yaml` | YOLO11 原生 (n/s/m/l/x) | ✅ 基线·已测 | n/24类 2.595M；带完整 `scales:` |
| `SBFEv2.yaml` | 3 尺度 + 单向门控 | ✅ 新·反传已测 | 2.606M；仅比同基线 +0.45%，最高分辨率层只作 donor |
| `ACSFv2.yaml` | 3 尺度 + 相邻双向门控 | ✅ 新·反传已测 | 2.616M；仅比同基线 +0.83%，无 P5→P3 直接复制 |
| `ACSF.yaml` | 3 尺度 + 旧 ACSF3 | ✅ 可运行·保留旧复现 | 2.457M；补 n 档、3 个 1×1 对齐与 `Index` 解包 |
| `ACSF4.yaml` | 4 尺度 + 旧 ACSF | ✅ 可运行·保留旧复现 | 2.837M；融合源为 C3k2 `[20,23,26,29]` |
| `SBFE4.yaml` | 4 尺度 + 旧 SBFE | ✅ 可运行·保留旧复现 | 3.912M；输出为 4×256ch |
| `SBFE+ACSF-4.yaml` | 4 尺度 + 旧串联 | ⚠️ 可运行·不推荐 | 2.877M；历史对照中串联最差 |
| `SBFE.yaml` | 3 尺度 + 旧 SBFE3 | ✅ 可运行·保留旧复现 | 3.272M；3×256ch，显式 `Index` 后接 Detect |
| `P2P5.yaml` | P3–P5 检测头 | ⚠️ 注意·已测 | 只写 3 个输入，实际等同原生三尺度 |
| `SE.yaml` `ECA.yaml` `CBAM.yaml` `CoordAtt.yaml` | 3 尺度 + 注意力 | ✅ 已修·已测 | 2.595–2.610M；真实通道由 `parse_model` 注入 |
| `SD_MDA.yaml` | 3 尺度 + SD-MDA | ✅ 已修·已测 | 2.627M；恢复 `SDMDA_Full` 导出并注入真实通道 |
| `Channel_Only.yaml` `Spatial_Only.yaml` `CBAM_style.yaml` `Shared_Decision.yaml` | SD-MDA 消融臂 | ⚠️ 可运行·设计待审 | 2.595–2.608M；命名/实现问题见诊断报告 §D7 |
| `yolo11_C3k2_RIMSC_KW.yaml` | RIMSC 复现件 | 📦 归档·已测 | 2.569M；旧实验 50ep 0.3223 < 原生 |
| `yolo11_p2_to_p3_safe.yaml` | P2→P3 门控原型 | 📦 归档 | 历史 Exp3 掉 16 点，本轮未测 |
| `yolo11_TGSF_four.yaml` | TGSP 四尺度 | 📦 归档 | 无有效结果，本轮未测 |
| `yolo11-cm.yaml` | 旧实验配置 | 📦 归档 | 被 `yolo11.yaml` 取代，本轮未测 |

原始诊断见 `../../PENDING_FIXES.md`；真实数据审计与 V2 复测见 `../../results/audit/`。
