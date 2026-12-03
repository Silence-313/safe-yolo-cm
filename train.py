#!/usr/bin/env python
"""SAFE-YOLO / Pest24 统一训练入口。

设计原则
--------
1. 一次调用只跑一个配置（集群上按 job 数组提交最省心），不做 in-process 的 for 循环。
2. 所有路径从本文件位置推导，不再硬编码 /workspace。
3. 自定义模块（ACSF/SBFE/DetectP2P5）已由 ``ultralytics/nn/tasks.py`` 正常导入，
   这里**不再**做 ``parse_model.__globals__`` 注入。

用法
----
    python train.py --model configs/models/yolo11.yaml --name baseline_s0 --seed 0
    python train.py --model models/yolo11n.pt          --name baseline_pt_s0 --seed 0
    python train.py --model configs/models/ACSF4.yaml  --name acsf4_s0 --seed 0 --epochs 30

注意
----
* ``--model`` 传 ``.pt`` 时 Ultralytics 会**无视** ``--pretrained`` 直接加载权重。
  做消融时要么全用 .pt 热启动，要么全用 .yaml 从零训，不要混。
* 自定义 YAML 若没有 ``scales``/``scale`` 键，``parse_model`` 会回落
  ``width=depth=1.0``，模型会比 YOLO11n 大约 20 倍。见 PENDING_FIXES.md 第 1 条。
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# 让 `import ultralytics` 命中本仓库的 fork，同时让 `import SBFE / ACSF` 可用
sys.path.insert(0, str(ROOT))              # configs/ ACSF/ SBFE/
sys.path.insert(0, str(ROOT / "ultralytics"))  # ultralytics 包本体

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("SAFE-YOLO train", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    # 模型与数据
    p.add_argument("--model", required=True, help="模型 YAML 或 .pt 权重")
    p.add_argument(
        "--model-scale",
        dest="model_scale",
        default=None,
        choices=["n", "s", "m", "l", "x"],
        help="覆盖 YAML 里的 scales 选择（容量对照，如 n -> s）；注意与增强参数 --scale 无关",
    )
    p.add_argument("--data", default=str(ROOT / "configs/data/Pest24.yaml"))
    # 训练规模
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--fraction", type=float, default=1.0, help="训练集使用比例；仅用于短训冒烟，验证集不抽样")
    p.add_argument("--val", dest="val", action="store_true", default=True)
    p.add_argument("--no-val", dest="val", action="store_false", help="短训时关闭逐 epoch 验证")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", default="0", help="'0' / '0,1' / 'cpu'")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--patience", type=int, default=100)
    p.add_argument("--optimizer", default="auto")
    # 输出
    p.add_argument("--project", default=str(ROOT / "runs"))
    p.add_argument("--name", required=True)
    p.add_argument("--exist-ok", action="store_true", help="允许覆盖同名 run 目录")
    # 复现性开关
    p.add_argument("--deterministic", action="store_true", default=True)
    p.add_argument("--amp", dest="amp", action="store_true", default=True)
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.add_argument(
        "--init-from",
        default=None,
        help="用外部 .pt（如 yolo11n.pt）初始化；名称/形状不匹配的层（融合模块）保持随机初始化",
    )
    p.add_argument("--pretrained", dest="pretrained", action="store_true", default=False)
    p.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    # 增强（默认给 Pest24 小目标的保守配方，覆盖 Ultralytics 默认值）
    p.add_argument("--mosaic", type=float, default=0.4)
    p.add_argument("--close-mosaic", type=int, default=20)
    p.add_argument("--scale", type=float, default=0.3)
    p.add_argument("--degrees", type=float, default=0.0)
    p.add_argument("--shear", type=float, default=0.0)
    p.add_argument("--perspective", type=float, default=0.0)
    p.add_argument("--mixup", type=float, default=0.0)
    p.add_argument("--fliplr", type=float, default=0.5)
    p.add_argument("--hsv-h", type=float, default=0.015)
    p.add_argument("--hsv-s", type=float, default=0.7)
    p.add_argument("--hsv-v", type=float, default=0.4)
    p.add_argument("--lr0", type=float, default=1e-3)
    # 数据集只有 1.25 GB，100 GB 内存机器上 cache=ram 可完全消掉 dataloader 瓶颈
    p.add_argument("--cache", default="none", choices=["none", "ram", "disk"],
                   help="'ram' 把整份训练/验证图像常驻内存（Pest24 约 1.25 GB）")
    return p


def main() -> None:
    args = build_parser().parse_args()

    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer

    trainer_cls = None
    if args.init_from:
        from ultralytics.nn.tasks import load_checkpoint
        from ultralytics.utils.torch_utils import intersect_dicts

        class _PretrainedTrainer(DetectionTrainer):
            """按数据集类别重建模型后再载入预训练权重。

            trainer 会用 data 的 nc 重建模型（YAML 里的 nc 不生效），若在 train() 之前
            载入，权重会在重建时丢失；因此必须挂在 get_model 上。融合臂的 Detect 序号
            后移（23 -> 27）无法按名字匹配，这里再按“最后一个模块”对齐一次，保证三臂
            的检测头初始化完全一致。
            """

            init_from = args.init_from

            def get_model(self, cfg=None, weights=None, verbose=True):
                if weights is None:
                    weights = load_checkpoint(self.init_from)[0]
                model = super().get_model(cfg, weights, verbose)
                src = load_checkpoint(self.init_from)[0].model[-1]
                dst = model.model[-1]
                if type(src) is type(dst):
                    sd = intersect_dicts(src.state_dict(), dst.state_dict())
                    dst.load_state_dict(sd, strict=False)
                    print(
                        f"检测头对齐: 转入 {len(sd)}/{len(dst.state_dict())} 项"
                        "（形状不符的分类分支保持随机初始化）"
                    )
                return model

        trainer_cls = _PretrainedTrainer

    if args.model_scale:
        # YOLO() 只接受路径，无法直接传 dict；把覆盖了 scale 的配置写成临时 YAML 再加载。
        import tempfile

        import yaml as _yaml

        with open(args.model) as _f:
            cfg = _yaml.safe_load(_f)
        cfg["scale"] = args.model_scale
        # 文件名必须匹配 tasks.guess_model_scale 的 yolo\d+[nslmx]，否则 scale 会被忽略
        tmp = Path(tempfile.mkdtemp()) / f"yolo11{args.model_scale}_{Path(args.model).stem}.yaml"
        tmp.write_text(_yaml.safe_dump(cfg, sort_keys=False))
        print(f"容量覆盖: scale={args.model_scale} <- {tmp}")
        model = YOLO(str(tmp))
    else:
        model = YOLO(args.model)
    model.train(
        trainer=trainer_cls,
        data=args.data,
        epochs=args.epochs,
        fraction=args.fraction,
        val=args.val,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        seed=args.seed,
        deterministic=args.deterministic,
        amp=args.amp,
        pretrained=args.pretrained,
        patience=args.patience,
        optimizer=args.optimizer,
        lr0=args.lr0,
        cos_lr=True,
        cache=False if args.cache == "none" else args.cache,
        project=args.project,
        name=args.name,
        exist_ok=args.exist_ok,
        # 增强配方
        mosaic=args.mosaic,
        close_mosaic=args.close_mosaic,
        scale=args.scale,
        degrees=args.degrees,
        shear=args.shear,
        perspective=args.perspective,
        mixup=args.mixup,
        fliplr=args.fliplr,
        hsv_h=args.hsv_h,
        hsv_s=args.hsv_s,
        hsv_v=args.hsv_v,
    )


if __name__ == "__main__":
    main()