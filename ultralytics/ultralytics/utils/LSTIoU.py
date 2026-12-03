"""
SmallTargetIoU Loss (STIoU)
============================
面向小目标检测的改进 IoU 损失函数，融合 EloU 与 ShapeIoU 的设计思路，
新增面积感知因子 α，使损失对小目标施加更强的几何约束。

核心创新:
    1. 面积感知因子 α = exp(−S_gt / S_ref)
       - 小目标 α → 1，几何惩罚项权重拉满
       - 大目标 α → 0，退化为接近标准 IoU，防止大目标训练不稳定
    2. 形状加权中心距离 (来自 ShapeIoU)
       - 用 ww/hh 对 x/y 方向差异分别加权，适配非正方形目标
    3. EloU 式宽高惩罚 × ShapeIoU 指数衰减
       - 结合两者优点，梯度更平滑，惩罚不过激
    4. 长宽比一致性项 (来自 CIoU)
       - 防止小目标宽高比漂移

YOLO11 (Ultralytics) 集成方法:
    1. 将此文件放到 ultralytics/utils/loss.py 同级目录，或直接追加到该文件末尾
    2. 在 BboxLoss.__init__ 或 v8DetectionLoss 中替换 IoU 计算:
         from .small_target_iou_loss import bbox_stiou
         iou = bbox_stiou(pred_bboxes[fg_mask], target_bboxes[fg_mask], ...)
    3. 也可以作为独立 nn.Module 单独使用（见 STIoULoss 类）

超参数建议:
    scale          = 0.5     平衡大小目标的形状权重敏感度
    small_area_ref = 1024.0  参考面积阈值，对应 32×32 像素目标
    eps            = 1e-7    数值稳定项
"""

import math
import torch
import torch.nn as nn
from typing import Optional


# ---------------------------------------------------------------------------
# 核心函数 —— 返回 IoU 值（非损失），对齐 Ultralytics bbox_iou 接口
# ---------------------------------------------------------------------------

def bbox_stiou(
    box1: torch.Tensor,
    box2: torch.Tensor,
    xywh: bool = True,
    scale: float = 0.5,
    small_area_ref: float = 1024.0,
    eps: float = 1e-7,
    stride: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    SmallTargetIoU: 返回 IoU 值 (0~1)，供 Ultralytics 框架的 BboxLoss 直接使用。
    损失 = 1 - bbox_stiou(...)

    与 Ultralytics 官方 bbox_iou 接口保持一致:
        box1, box2: (N, 4)
        xywh=True  表示输入格式为 [x_center, y_center, w, h]
        xywh=False 表示输入格式为 [x1, y1, x2, y2]

    Args:
        box1          (Tensor): 预测框，形状 (N, 4)
        box2          (Tensor): 真实框，形状 (N, 4)
        xywh          (bool):   坐标格式，True=cxcywh，False=xyxy
        scale         (float):  ShapeIoU 形状权重的缩放因子（推荐 0.5）
        small_area_ref(float):  小目标参考面积（px²），默认 32²=1024
        eps           (float):  数值稳定项
        stride        (Tensor): 可选，每个框对应的特征图步长，标量或 (N,)/(N,1)。
                                网格坐标输入时必须传入，以把 GT 面积换算成 px²。

    Returns:
        stiou (Tensor): 形状 (N, 1)，与 Ultralytics bbox_iou 的形状契约一致
    """
    # ---- 统一转为 xyxy ----
    if xywh:
        (x1, y1, w1, h1), (x2, y2, w2, h2) = box1.chunk(4, -1), box2.chunk(4, -1)
        b1_x1 = x1 - w1 / 2;  b1_y1 = y1 - h1 / 2
        b1_x2 = x1 + w1 / 2;  b1_y2 = y1 + h1 / 2
        b2_x1 = x2 - w2 / 2;  b2_y1 = y2 - h2 / 2
        b2_x2 = x2 + w2 / 2;  b2_y2 = y2 + h2 / 2
    else:
        b1_x1, b1_y1, b1_x2, b1_y2 = box1.chunk(4, -1)
        b2_x1, b2_y1, b2_x2, b2_y2 = box2.chunk(4, -1)
        w1 = b1_x2 - b1_x1;  h1 = b1_y2 - b1_y1
        w2 = b2_x2 - b2_x1;  h2 = b2_y2 - b2_y1
        x1 = (b1_x1 + b1_x2) / 2;  y1 = (b1_y1 + b1_y2) / 2
        x2 = (b2_x1 + b2_x2) / 2;  y2 = (b2_y1 + b2_y2) / 2

    # ---- 1. 基础 IoU ----
    inter_x1 = torch.max(b1_x1, b2_x1)
    inter_y1 = torch.max(b1_y1, b2_y1)
    inter_x2 = torch.min(b1_x2, b2_x2)
    inter_y2 = torch.min(b1_y2, b2_y2)
    inter    = (inter_x2 - inter_x1).clamp(0) * (inter_y2 - inter_y1).clamp(0)
    union    = w1 * h1 + w2 * h2 - inter + eps
    iou      = inter / union                                     # (N, 1)

    # ---- 2. 面积感知因子 α ----
    # α → 1 时小目标几何惩罚全力介入；α → 0 时大目标退化为纯 IoU
    s_gt     = (w2 * h2).clamp(min=eps)
    if stride is not None:
        # BboxLoss receives grid-unit boxes. Only the area gate needs pixels;
        # all other geometric terms are scale-invariant.
        stride = torch.as_tensor(stride, device=s_gt.device, dtype=s_gt.dtype)
        if stride.ndim == 0:
            stride = stride.reshape(1, 1)
        elif stride.ndim == 1:
            stride = stride.unsqueeze(-1)
        s_gt = s_gt * stride.square()
    alpha    = torch.exp(-s_gt / small_area_ref)                 # (N, 1)

    # ---- 3. GT 框形状权重 ww / hh (来自 ShapeIoU) ----
    w2s      = w2.abs().pow(scale)
    h2s      = h2.abs().pow(scale)
    denom    = w2s + h2s + eps
    ww       = w2s / denom                                       # 宽方向权重
    hh       = h2s / denom                                       # 高方向权重

    # ---- 4. GT 框对角线（用于中心距离归一化，参考 ShapeIoU） ----
    c_diag   = (w2 ** 2 + h2 ** 2).clamp(min=eps)               # c²

    # ---- 5. 形状加权中心距离项 T2 ----
    dx2      = (x1 - x2) ** 2
    dy2      = (y1 - y2) ** 2
    t_center = hh * (dx2 / (c_diag + eps)) + ww * (dy2 / (c_diag + eps))

    # ---- 6. EloU 式外接矩形宽高（用于宽高差归一化） ----
    enc_w    = (torch.max(b1_x2, b2_x2) - torch.min(b1_x1, b2_x1)).clamp(min=eps)
    enc_h    = (torch.max(b1_y2, b2_y2) - torch.min(b1_y1, b2_y1)).clamp(min=eps)

    # ---- 7. 加权形状惩罚项 T3 (EloU 归一化 × ShapeIoU 指数衰减) ----
    w_w      = hh * torch.abs(w1 - w2) / torch.max(w1.abs(), w2.abs()).clamp(min=eps)
    w_h      = ww * torch.abs(h1 - h2) / torch.max(h1.abs(), h2.abs()).clamp(min=eps)
    # EloU 宽高差项（按外接矩形边长归一化）
    w_diff   = (w1 - w2) ** 2 / (enc_w ** 2 + eps)
    h_diff   = (h1 - h2) ** 2 / (enc_h ** 2 + eps)
    # ShapeIoU 指数衰减调制 (θ=4)
    theta    = 4
    omega    = (1 - torch.exp(-w_w)) ** theta + (1 - torch.exp(-w_h)) ** theta
    t_shape  = 0.5 * (w_diff + h_diff) + 0.5 * omega             # 融合两种惩罚

    # ---- 8. 长宽比一致性项 T4 (来自 CIoU) ----
    ar_factor = (4 / (math.pi ** 2))
    v         = ar_factor * (torch.atan(w2 / h2.clamp(min=eps))
                             - torch.atan(w1 / h1.clamp(min=eps))) ** 2
    with torch.no_grad():
        # CIoU detaches only the coefficient, never v itself; otherwise T4 has zero gradient.
        alpha_ciou = v / (1 - iou + v + eps)
    t_aspect = alpha_ciou * v

    # ---- 9. 汇总损失，α 作为小目标权重门控几何项 ----
    # 最终: STIoU = 1 - IoU + α*(T2 + T3) + T4
    # 说明: T4（长宽比）对所有目标生效；T2/T3 通过 α 对小目标加强
    loss = (1 - iou) + alpha * (t_center + t_shape) + t_aspect

    # 返回等价 "IoU"（使 BboxLoss 中 iou_loss = 1 - stiou 等价于 loss）
    # 即: stiou = 1 - loss，但为保持语义一致，直接返回 loss 的补集
    stiou = 1 - loss
    return stiou                                                  # (N, 1)


# ---------------------------------------------------------------------------
# nn.Module 封装 —— 独立使用或自定义训练循环
# ---------------------------------------------------------------------------

class STIoULoss(nn.Module):
    """
    SmallTargetIoU Loss (STIoU) —— nn.Module 封装

    示例:
        criterion = STIoULoss(scale=0.5, small_area_ref=1024.0)
        loss = criterion(pred_boxes, target_boxes)  # (N,4) xywh 格式

    与 YOLO11 BboxLoss 集成:
        在 ultralytics/utils/loss.py 的 BboxLoss.forward() 中:
            iou = bbox_stiou(pred_bboxes[fg_mask], target_bboxes[fg_mask],
                             xywh=False, scale=0.5, small_area_ref=1024.0)
            iou_loss = ((1.0 - iou) * weight).sum() / target_scores_sum
    """

    def __init__(
        self,
        scale: float = 0.5,
        small_area_ref: float = 1024.0,
        eps: float = 1e-7,
        reduction: str = "mean",
    ):
        """
        Args:
            scale          (float): ShapeIoU 形状权重缩放因子
            small_area_ref (float): 小目标参考面积阈值（默认 32²=1024）
                                    VisDrone 等小目标数据集可调低至 256（16×16）
            eps            (float): 数值稳定项
            reduction      (str):   'mean' | 'sum' | 'none'
        """
        super().__init__()
        self.scale          = scale
        self.small_area_ref = small_area_ref
        self.eps            = eps
        self.reduction      = reduction

    def forward(
        self,
        pred_boxes:   torch.Tensor,
        target_boxes: torch.Tensor,
        weight:       Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            pred_boxes   (Tensor): (N, 4) [x_center, y_center, w, h]
            target_boxes (Tensor): (N, 4) [x_center, y_center, w, h]
            weight       (Tensor): (N,) 或 (N,1) 可选样本权重

        Returns:
            loss (Tensor): 标量（reduction='mean'/'sum'）或 (N,1) 向量
        """
        stiou = bbox_stiou(
            pred_boxes,
            target_boxes,
            xywh=True,
            scale=self.scale,
            small_area_ref=self.small_area_ref,
            eps=self.eps,
        )
        loss = 1.0 - stiou                                       # (N, 1)

        if weight is not None:
            if weight.ndim == 1:
                weight = weight.unsqueeze(-1)
            loss = loss * weight

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss                                               # 'none'

    def extra_repr(self) -> str:
        return (
            f"scale={self.scale}, "
            f"small_area_ref={self.small_area_ref}, "
            f"eps={self.eps}, "
            f"reduction={self.reduction!r}"
        )


# ---------------------------------------------------------------------------
# YOLO11 BboxLoss 集成示例（伪代码注释，非完整文件）
# ---------------------------------------------------------------------------
"""
# 在 ultralytics/utils/loss.py 中，找到 BboxLoss.forward():

from .small_target_iou_loss import bbox_stiou   # ← 添加此行

class BboxLoss(nn.Module):
    def forward(self, pred_dist, pred_bboxes, anchor_points,
                target_bboxes, target_scores, target_scores_sum, fg_mask):

        weight = target_scores.sum(-1)[fg_mask]

        # 将原有的 iou = bbox_iou(...) 替换为:
        iou = bbox_stiou(
            pred_bboxes[fg_mask],
            target_bboxes[fg_mask],
            xywh=False,           # YOLO11 内部使用 xyxy 格式
            scale=0.5,
            small_area_ref=1024.0,
        )
        loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum

        # DFL 损失部分保持不变 ...
        return loss_iou, loss_dfl
"""


# ---------------------------------------------------------------------------
# 简单测试
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    torch.manual_seed(42)

    pred = torch.tensor([
        [10.0, 10.0,  8.0,  6.0],   # 中等目标
        [20.0, 25.0, 10.0, 12.0],
        [30.0, 30.0,  5.0,  5.0],   # 较小目标
        [ 5.0,  5.0,  2.0,  2.0],   # 小目标
        [40.0, 40.0, 15.0, 10.0],   # 大目标
    ])
    target = torch.tensor([
        [10.5,  9.5,  7.5,  6.5],
        [21.0, 24.5,  9.0, 11.0],
        [31.0, 31.0,  4.0,  4.5],
        [ 5.5,  4.5,  1.8,  2.2],
        [39.0, 41.0, 14.0, 11.0],
    ])

    # ---- 独立模块测试 ----
    criterion = STIoULoss(scale=0.5, small_area_ref=1024.0)
    loss_mean = criterion(pred, target)

    # ---- 函数接口测试（YOLO11 BboxLoss 使用方式） ----
    stiou_vals = bbox_stiou(pred, target, xywh=True, scale=0.5, small_area_ref=1024.0)

    print("=" * 52)
    print(f"  STIoULoss (mean)       : {loss_mean.item():.6f}")
    print(f"  per-sample STIoU vals  : {stiou_vals.detach().numpy()}")
    print(f"  per-sample loss (1−IoU): {(1 - stiou_vals).detach().numpy()}")
    print("=" * 52)

    # ---- 对比面积感知因子的实际值 ----
    areas = target[:, 2] * target[:, 3]
    alpha_vals = torch.exp(-areas / 1024.0)
    print("\n  目标面积 vs α (小目标感知因子):")
    for i, (a, al) in enumerate(zip(areas.tolist(), alpha_vals.tolist())):
        label = "← 小目标" if a < 100 else ("← 大目标" if a > 100 else "")
        print(f"  样本 {i+1}: 面积={a:6.1f}  α={al:.4f}  {label}")

    # ---- 梯度检查 ----
    pred_grad = pred.clone().requires_grad_(True)
    loss_g = STIoULoss()(pred_grad, target)
    loss_g.backward()
    print(f"\n  梯度范数: {pred_grad.grad.norm().item():.6f}  (有梯度 ✓)")