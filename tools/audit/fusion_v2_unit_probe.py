"""ACSFv2/SBFEv2 回归测试：奇数尺寸、原生通道、完整梯度与 Detect 前反向。"""

import json
import sys
from copy import deepcopy
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ultralytics"))

from ACSF.fusion_v2 import ACSFv2, SBFEv2  # noqa: E402
from ultralytics import YOLO  # noqa: E402
from ultralytics.cfg import get_cfg  # noqa: E402
from ultralytics.nn.tasks import parse_model, yaml_model_load  # noqa: E402
from ultralytics.utils import DEFAULT_CFG  # noqa: E402
from ultralytics.utils.loss import v8DetectionLoss  # noqa: E402


def main():
    torch.manual_seed(0)
    report = {"standalone": {}, "models": {}}
    for cls in (SBFEv2, ACSFv2):
        module = cls([32, 64, 128, 256], width=16)
        features = [
            torch.randn(2, channels, height, width, requires_grad=True)
            for channels, height, width in ((32, 65, 65), (64, 33, 33), (128, 17, 17), (256, 9, 9))
        ]
        outputs = module(features)
        assert [tuple(y.shape) for y in outputs] == [tuple(x.shape) for x in features]
        if cls is SBFEv2:
            assert torch.equal(outputs[0], features[0]), "finest level must be donor-only"
        sum(y.square().mean() for y in outputs).backward()
        dead = [name for name, p in module.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
        assert not dead, (cls.__name__, dead)
        report["standalone"][cls.__name__] = {
            "params": sum(p.numel() for p in module.parameters()),
            "shapes": [list(y.shape) for y in outputs],
            "all_gradients_finite": True,
        }

    baseline_dict = yaml_model_load(str(ROOT / "configs/models/yolo11.yaml"))
    baseline_dict["nc"] = 24
    baseline = parse_model(deepcopy(baseline_dict), ch=3, verbose=False)[0]
    report["baseline_params_24cls"] = sum(p.numel() for p in baseline.parameters())

    for name in ("SBFEv2", "ACSFv2"):
        model = YOLO(str(ROOT / f"configs/models/{name}.yaml")).model
        for index in range(23):
            baseline_params = sum(p.numel() for p in baseline[index].parameters())
            custom_params = sum(p.numel() for p in model.model[index].parameters())
            assert baseline_params == custom_params, (name, index, baseline_params, custom_params)
        model.args = get_cfg(DEFAULT_CFG)
        model.train()
        images = torch.randn(2, 3, 256, 256)
        batch = {
            "batch_idx": torch.tensor([0.0, 1.0, 0.0]),
            "cls": torch.tensor([[1.0], [2.0], [3.0]]),
            "bboxes": torch.tensor([[0.4, 0.4, 0.2, 0.2], [0.5, 0.5, 0.3, 0.25], [0.7, 0.6, 0.1, 0.15]]),
            "img": images,
        }
        loss, _ = v8DetectionLoss(model)(model(images), batch)
        loss.sum().backward()
        fusion = model.model[23]
        dead = [key for key, p in fusion.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
        assert not dead, (name, dead)
        model.eval()
        with torch.no_grad():
            prediction = model(images)
        raw = prediction[1]["feats"]
        assert [tuple(x.shape) for x in raw] == [(2, 64, 32, 32), (2, 128, 16, 16), (2, 256, 8, 8)]
        report["models"][name] = {
            "params": sum(p.numel() for p in model.parameters()),
            "loss_sum": float(loss.sum().detach()),
            "feature_shapes": [list(x.shape) for x in raw],
            "all_fusion_gradients_finite": True,
            "first_23_layers_match_baseline": True,
        }
        print(name, report["models"][name])

    output = ROOT / "results/audit/fusion_v2_unit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    print(f"saved -> {output}")


if __name__ == "__main__":
    main()
