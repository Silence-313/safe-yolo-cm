# Handoff

> 每个窗口结束前更新这份。**下一个 Agent 只读 AGENTS.md + 这份就能接上。**
> 最后更新：2026-11-29 · 第 1 个窗口

---

## 一句话现状

**append-and-fuse 已验证：11.14 GF 得 +0.0118 AP（GSF4 的 84%，算力 39%）；15.63 GF 得 +0.0127（GSF4 的 90%，算力 54%）。
每一档算力都优于插入式：11.14 vs 12.20 GF 高 +0.0069；15.63 vs 16.46 GF 高 +0.0040。
机制已控制：插入式让权重继承 89.8%→49.5%，代价约 0.013 AP；纯加参数只值 +0.0006。**
主文见 [REPORT.md](REPORT.md)。

## 已完成

- ✅ 文献调研（[related_work/SURVEY.md](related_work/SURVEY.md)）
- ✅ 受控评测协议 + 20 个配置 × 3 种子
- ✅ 四个自研机制的证伪 + 两个对照实验（参数对照、接线对照）
- ✅ **正结果：append-and-fuse**，机制已定位为权重继承率
- ✅ 延迟实测、分层检出统计、逐层算力归属

## 还没做

- ✅ `append_fuse128`（15.63 GF，+0.0127）已完成，append 曲线闭合
- ⬜ 第二个数据集验证（AI-TOD 之前下载失败，可考虑 UAVDT）
- ⬜ 投稿稿：REPORT.md 扩成 full paper
详见 [STAGE_FINDINGS.md](STAGE_FINDINGS.md)。

---

## 已经确定不用再动的

- ✅ **评测协议固化**：COCO 口径、`ignore_regions` 注入為 iscrowd、`maxDets=500`、3 种子、2σ 判据。
  基线 yolo11n：AP 0.1458±0.0010、AP_S 0.0534±0.0015。
- ✅ **2×2 消融已完成**：融合单独用 +0.0004（空转），P2 单独用 −0.0053（有害），合起来 +0.0141。
  即增益来自交互，不是任何单一设计。
- ✅ **算力归属已查清**：GSF4 的 28.79 GF 里 22.2 GF（77.2%）是检测头，融合模块只占 2.5%。
  根因是融合把四尺度统一成 256 通道，破坏了 YOLO 默认的 1/√面积 等算力分配。
- ✅ **注意力方向已关闭**：10 个变体全线 −0.014，修复后中性（−0.0016），修不出增益。门控塌缩成常数。
- ✅ **各层检出贡献已测**：stride 4 占 78.7%、stride 8 占 19.8%、stride 16 占 1.5%、stride 32 占 0%。
  SPNet(2026) 的 "P5 无用" 观察在本机复现且更极端。

## 正在做

- ✅ 全部训练与评测已完成：宽度扫描（32/64/128/256）、NDF/NDF_native、W128_rm8/W64_rm8，
  共 13 个配置 × 3 种子。Pareto 图已出（`figures/pareto.png`）。
- ⬜ **卡在"缺少一个有实证支撑的创新点"**：四个结构化候选全部被证伪。
- ✅ 延迟实测已完成（batch1 / batch8），见 [STAGE_FINDINGS.md](STAGE_FINDINGS.md) 第 1.7 节。

## 下一步（需要用户拍板，见 STAGE_FINDINGS 第 3 节）

- 路 A：按"受控研究 + 工程准则"成文（材料已有 70%，补第二数据集与延迟即可）。
- 路 B：攻检测头算力利用率（stride4 只有 9.3% 位置有目标，90.7% 算力花在背景）。
  这是目前唯一可能真正抬高前沿的方向，但要和 QueryDet/CEASC 正面比较。

## 下一步（按顺序）

1. 宽度消融评测 → 写入 [experiment/results.md](experiment/results.md)
2. 训练 **NDF**（13.08 GF）与 **NDF_native**（10.78 GF），各 3 种子
   ```bash
   DATA=.../data_local.yaml MODELS="NDF_yolo11 NDF_native" SEEDS="0 1 2" ...
   ```
3. 判定：NDF 是否在 ≤45% 算力下达到 GSF4 的 AP 0.1599
4. 若成功 → 补消融（窄带宽度 B、检测宽度 d_i）+ SAHI 对比 + 第二个数据集
5. 若失败 → 说明宽度不是主要自由度，回到 brainstorm 重新提假设

## 还没动

- ⬜ SAHI 切图推理对比（训练免，推理端多切图；审稿人一定会问）
- ⬜ AI-TOD 泛化验证
- ⬜ 推理延迟实测（FLOPs ≠ 延迟，160×160 头对访存不友好）
- ⬜ DySample 替换跨尺度对齐算子

---

## 踩过的坑，别再踩

1. **`get_flops(layer, 640)` 不能用来做逐层统计** —— 它会强制 640×640 输入，对 20×20 的特征图高估 1000 倍。
   用 `tools/audit/flops_by_stage.py`（hook + 真实 shape）。
2. **`Detect` 输出是 `cx cy w h`，不是 `xyxy`** —— 评测/统计脚本里两边都要转，否则 IoU 恒为 0（本次调试花了 4 轮）。
3. **`model.predict()` 会 deepcopy + fuse 模型**，在模块上挂的 forward hook 不会触发。要做模块级诊断必须直接 `model(x)`。
4. **训练管线要 `/255`** —— 直接喂 uint8 给 `DetectionModel` 会得到全零预测。
5. **val 用 `rect=False`** —— rect 批处理改变几何（384×672 而非 640×640），与评测口径不一致。
6. **三台机器同时启动抢 `labels.cache`** —— 错开 90 秒。
7. **改通道数会破坏 COCO 权重继承**（`yolo11_ctrl` 只继承 31.7%，等于从零训练）——
   任何宽度对比前先量 `297/600` 这个数，确认公平。

---

## 给下一个窗口的第一句话

> 先读 [AGENTS.md](AGENTS.md) 和本文件。当前在等 `runs/visdrone/vsd_GSF4_W{32,64,128}_s{0,1,2}` 的训练，
> 跑完用 `scripts/visdrone_eval_all.sh` 逐批评测，然后训练 `NDF_yolo11` 与 `NDF_native`
> 各 3 个种子。代码在 `SAFE-yolo` 仓库，配置在 `configs/models/`，新模块在 `TGSF_four/narrow_fuse.py`。
> **不要碰** `configs/data/splits/segment_v1/*.txt` 和已归档的 runs。
