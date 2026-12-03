"""STIoU 回归探针：形状契约、面积单位和 T4 梯度。

跑法（仓库根目录）：
    python tools/audit/stiou_unit_probe.py

无需数据集或权重。默认训练路径仍使用 CIoU；本脚本只验证可选的 STIoU 实现。
"""

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ultralytics"))

from ultralytics.nn.modules.LSTIoU import bbox_stiou as module_bbox_stiou  # noqa: E402
from ultralytics.utils.LSTIoU import STIoULoss, bbox_stiou  # noqa: E402
from ultralytics.utils.metrics import bbox_iou  # noqa: E402


def xywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    result = boxes.clone()
    result[..., :2] = boxes[..., :2] - boxes[..., 2:] / 2
    result[..., 2:] = boxes[..., :2] + boxes[..., 2:] / 2
    return result


def test_shape_contract() -> None:
    """(N,1) * (N,1) 必须逐样本相乘，不能广播成 (N,N) 外积。"""
    torch.manual_seed(42)
    n = 380
    pred_xywh = torch.rand(n, 4) * 600
    pred_xywh[:, 2:] = pred_xywh[:, 2:] * 0.08 + 2
    target_xywh = pred_xywh + torch.randn(n, 4) * 2
    target_xywh[:, 2:] = target_xywh[:, 2:].clamp(min=1)
    pred, target = xywh_to_xyxy(pred_xywh), xywh_to_xyxy(target_xywh)

    ciou = bbox_iou(pred, target, xywh=False, CIoU=True)
    stiou = bbox_stiou(pred, target, xywh=False)
    module_stiou = module_bbox_stiou(pred, target, xywh=False)
    torch.testing.assert_close(module_stiou, stiou)
    weight = torch.rand(n, 1)
    weighted = (1 - stiou) * weight
    standalone = STIoULoss(reduction="none")(pred_xywh, target_xywh, weight[:, 0])

    assert ciou.shape == (n, 1)
    assert stiou.shape == (n, 1), stiou.shape
    assert weighted.shape == (n, 1), weighted.shape
    assert standalone.shape == (n, 1), standalone.shape
    assert torch.isfinite(stiou).all()
    print(f"PASS shape: bbox_iou={tuple(ciou.shape)}, bbox_stiou={tuple(stiou.shape)}, weighted={tuple(weighted.shape)}")


def test_area_units() -> None:
    """同一批框在像素坐标和网格坐标下应得到相同的 STIoU。"""
    pred = torch.tensor(
        [[32.0, 32.0, 16.0, 8.0], [80.0, 64.0, 32.0, 24.0], [160.0, 128.0, 48.0, 40.0]],
        dtype=torch.float64,
    )
    target = torch.tensor(
        [[34.0, 31.0, 12.0, 12.0], [76.0, 68.0, 40.0, 20.0], [150.0, 130.0, 64.0, 48.0]],
        dtype=torch.float64,
    )
    stride = torch.tensor([[4.0], [8.0], [16.0]], dtype=torch.float64)

    pixels = bbox_stiou(pred, target, xywh=True, small_area_ref=1024.0)
    grid = bbox_stiou(pred / stride, target / stride, xywh=True, small_area_ref=1024.0, stride=stride)
    grid_flat_stride = bbox_stiou(
        pred / stride, target / stride, xywh=True, small_area_ref=1024.0, stride=stride[:, 0]
    )

    # A fixed eps is added in the input coordinate units, so allow sub-micro rounding drift.
    torch.testing.assert_close(grid, pixels, rtol=1e-7, atol=1e-7)
    torch.testing.assert_close(grid_flat_stride, pixels, rtol=1e-7, atol=1e-7)
    print(f"PASS area: pixel/grid max diff={(pixels - grid).abs().max().item():.3e}")


def test_aspect_gradient() -> None:
    """非重叠框且面积门控归零时，非零梯度只能来自 T4 宽高比项。"""
    pred = torch.tensor([[0.0, 0.0, 4.0, 1.0]], requires_grad=True)
    target = torch.tensor([[100.0, 100.0, 2.0, 2.0]])
    stiou = bbox_stiou(pred, target, xywh=True, small_area_ref=1e-12)
    loss = (1 - stiou).sum()
    loss.backward()

    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()
    assert abs(pred.grad[0, 2].item()) > 1e-6, pred.grad
    assert abs(pred.grad[0, 3].item()) > 1e-6, pred.grad
    print(f"PASS T4 gradient: dw={pred.grad[0, 2].item():.6f}, dh={pred.grad[0, 3].item():.6f}")


if __name__ == "__main__":
    test_shape_contract()
    test_area_units()
    test_aspect_gradient()
    print("All STIoU regression checks passed.")
