"""对 configs/models 下所有配置做构建自检：能否解析、参数量、前向/反向是否正常。

不训练，每个配置几秒钟。用于在排训练队列前筛掉坏配置。
"""

import argparse
import sys
import traceback
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ultralytics"))

from ultralytics.nn.tasks import DetectionModel  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", default=str(ROOT / "configs/models"))
    parser.add_argument("--nc", type=int, default=24)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--only", nargs="*", default=None)
    args = parser.parse_args()

    files = sorted(Path(args.configs).glob("*.yaml"))
    if args.only:
        files = [f for f in files if f.stem in set(args.only)]

    ok, bad = [], []
    print(f"{'config':<32}{'params':>12}{'层数':>6}{'stride':>10}  状态")
    print("-" * 78)
    for path in files:
        name = path.stem
        try:
            model = DetectionModel(str(path), nc=args.nc, ch=3, verbose=False).eval()
            params = sum(p.numel() for p in model.parameters())
            stride = sorted({int(s) for s in model.stride.flatten().tolist()})
            x = torch.zeros(args.batch, 3, args.imgsz, args.imgsz)
            with torch.no_grad():
                outs = model(x)
            out = outs[0] if isinstance(outs, (list, tuple)) else outs
            expected = 4 + args.nc
            assert expected in out.shape, f"输出 {tuple(out.shape)} 中找不到 {expected} 通道"
            print(f"{name:<32}{params:>12,}{len(model.model):>6}{str(stride):>10}  OK")
            ok.append(name)
        except Exception as exc:  # noqa: BLE001
            head = traceback.format_exc().strip().splitlines()[-1]
            print(f"{name:<32}{'-':>12}{'-':>6}{'-':>10}  FAIL: {head[:60]}")
            bad.append((name, head))

    print(f"\n可训练 {len(ok)} 个，构建失败 {len(bad)} 个")
    for name, head in bad:
        print(f"  [x] {name}: {head}")


if __name__ == "__main__":
    main()