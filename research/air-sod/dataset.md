# DataSet

## 总览

| 数据集 | 用途 | 状态 | 大小 |
|---|---|---|---|
| VisDrone2019-DET | 主实验 | ✅ 就绪 | 1.9 GB，8,629 张 |
| AI-TOD (wo_xview) | 泛化验证 | 🔄 图像下载中 | 标注 640 MB，图像 ~7.9 GB/包 |
| UAVDT | 可选第三数据集 | 🔄 用户下载中 | — |

## VisDrone2019-DET

**目录结构**（集群 `data/visdrone/`）：

```
data/visdrone/
├── images/            # 8,629 张，平铺（不是 train/val 子目录）
├── labels/            # 同名 .txt，class cx cy w h（归一化）
├── ignore/            # 12,371 个 ignore_regions 矩形，评测时注入为 iscrowd=1
├── train.txt / val.txt / test.txt   # 绝对路径清单
└── labels.cache
```

**处理过程**：`tools/datasets/prepare_visdrone.py` 把原始 VisDrone 转成上述结构，
并把 ignore 区标注单独导出。

**⚠️ 坑**

1. **图像分辨率不统一**：1400×1050、1400×788、1360×765、2000×1500、1916×1078 五种。
   任何"固定 resize"的预处理都会改变小目标的像素尺度，必须用 letterbox。
2. **ignore_regions 必须注入评测**，否则未标注目标的检出被记成假阳，AP 被系统性低估。
3. 三台机器同时启动会抢 `labels.cache` 写入权（`FileNotFoundError`），**必须错开 90 秒**。
4. 标注文件是 `cx cy w h` 归一化，不是 `xyxy`；`Detect` 的输出也是 `cx cy w h`，
   写评测脚本时两边都要转，否则 IoU 恒为 0（踩过）。

## split

```
train: 6,034 张
val:   1,285 张
test:  1,310 张
```

**按视频序列分组划分，不按图像随机划分。** 图像级泄漏 0，序列级泄漏 0。
理由：同一条视频连续帧几乎相同，随机划分会让验证集"见过"训练帧。

## 统计（实测）

- 457,065 个框，53.2 框/图（中位数 42，最多 902）
- 10 类：car 42%、pedestrian 24%、motor 9%
- 目标边长：p10 = 9.2 px，中位数 24.4 px，**63.9% 小于 32 px**

## 下载

集群无外网，需本地下载后 scp 或经跳板机转发。

## AI-TOD（wo_xview 版）

**来源**：<https://github.com/jwwangchn/AI-TOD>，图像在 Google Drive 上分三个 zip。

**⚠️ 关键坑：这个发行版只含部分图像。** 官方说明要求用 xView 训练集 + `AI-TOD_wo_xview`
走它的 `aitodtoolkit` 合成完整数据集。我们只用 `wo_xview` 这一部分，
所以标注 JSON 里的条目数**明显多于**图像文件数：

| split | 标注条目 | zip 内图像 | 交集 | 交集上的框 |
|---|---:|---:|---:|---:|
| test | 14,018 | 9,351 | **9,351** | 125,878 |

包内图像 **100% 都有标注**（"仅在 zip" 为 0），多出的 4,667 条是 xView 派生图像。
因此按"标注 ∩ 实际文件"取交集是安全的，不丢失有效监督。

**目录结构**（解压后）：

```
AI-TOD_wo_xview/
├── complete_annotations/     # aitod_train.json / aitod_val.json / aitod_test_v1_1.0.json / aitod_trainval_v1_1.0.json
└── images_wo_xview/images/   # 9351 张 800x800 PNG（test）
```

**标注格式**：标准 COCO。`bbox` 是绝对像素 `[x, y, w, h]`，图像统一 **800×800**。
8 类：airplane / bridge / storage-tank / ship / swimming-pool / vehicle / person / wind-mill。

**⚠️ 源标注有越界框**（实测有 `x = -7` 这种），转换时必须裁剪到 `[0, W] × [0, H]`。

**转换**：

```bash
python tools/datasets/prepare_aitod.py \
    --ann-dir <...>/complete_annotations \
    --img-dir <...>/images_wo_xview/images \
    --out data/aitod
```

**尺度统计（test 交集，实测）**：目标边长中位 **14.0 px**、p10 10.0 px、
**53.1% 小于 16 px**。比 VisDrone（中位 24.4 px）极端得多，正好用来检验
"append-and-fuse 在更小目标上是否更强"。

## UAVDT

**格式与上面两个都不同**：MOT 风格逐行 csv，图像按序列目录组织（`M0101/img000001.jpg`）。
不同版本的列顺序有出入，**不要假设列索引**——先用 `probe` 子命令打印列数与取值范围：

```bash
python tools/datasets/prepare_uavdt.py probe --gt <...>/GT/xxx.txt
```

确认后再用 `convert` 并显式指定 `--col-frame / --col-x / --col-y / --col-w / --col-h / --col-cls`。
