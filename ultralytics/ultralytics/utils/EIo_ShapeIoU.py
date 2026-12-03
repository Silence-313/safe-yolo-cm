import torch
import torch.nn as nn
import torch.nn.functional as F


def _iou_loss(pred_boxes, target_boxes, eps=1e-7):
    """
    计算 IoU 损失的基础部分：1 - IoU
    Args:
        pred_boxes: (N, 4) [x_center, y_center, width, height]
        target_boxes: (N, 4) [x_center, y_center, width, height]
    Returns:
        iou_loss: (N,) IoU 损失值 (1 - IoU)
    """
    # 转换为 [x1, y1, x2, y2] 格式
    px1 = pred_boxes[:, 0] - pred_boxes[:, 2] / 2
    py1 = pred_boxes[:, 1] - pred_boxes[:, 3] / 2
    px2 = pred_boxes[:, 0] + pred_boxes[:, 2] / 2
    py2 = pred_boxes[:, 1] + pred_boxes[:, 3] / 2

    tx1 = target_boxes[:, 0] - target_boxes[:, 2] / 2
    ty1 = target_boxes[:, 1] - target_boxes[:, 3] / 2
    tx2 = target_boxes[:, 0] + target_boxes[:, 2] / 2
    ty2 = target_boxes[:, 1] + target_boxes[:, 3] / 2

    # 交集
    inter_x1 = torch.max(px1, tx1)
    inter_y1 = torch.max(py1, ty1)
    inter_x2 = torch.min(px2, tx2)
    inter_y2 = torch.min(py2, ty2)
    inter_area = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)

    # 各自面积
    area_pred = (px2 - px1) * (py2 - py1)
    area_target = (tx2 - tx1) * (ty2 - ty1)
    union = area_pred + area_target - inter_area + eps

    iou = inter_area / union
    return 1.0 - iou


class EloULoss(nn.Module):
    """
    EloU Loss (Efficient IoU Loss)
    出自 CRRE-YOLO 论文，公式 (1):
    L_EloU = 1 - IoU + ρ²(b, b^{gt})/(w^c + h^c)² + ρ²(w, w^{gt})/(w^c)² + ρ²(h, h^{gt})/(h^c)²
    其中:
        b, b^{gt} : 预测框和真实框的中心点坐标
        w^c, h^c : 预测框和真实框的最小外接矩形的宽和高
        ρ²(·) : 欧氏距离平方
    """

    def __init__(self, eps=1e-7):
        super().__init__()
        self.eps = eps

    def forward(self, pred_boxes, target_boxes):
        """
        Args:
            pred_boxes: (N, 4) [x_center, y_center, width, height]
            target_boxes: (N, 4) [x_center, y_center, width, height]
        Returns:
            loss: 标量损失值
        """
        # 1. IoU 损失
        iou_loss_val = _iou_loss(pred_boxes, target_boxes, self.eps)  # (N,)

        # 2. 中心点距离项
        # 预测框中心
        pred_ctr_x = pred_boxes[:, 0]
        pred_ctr_y = pred_boxes[:, 1]
        # 真实框中心
        target_ctr_x = target_boxes[:, 0]
        target_ctr_y = target_boxes[:, 1]

        # 最小外接矩形的宽高 (w^c, h^c)
        x1 = torch.min(pred_boxes[:, 0] - pred_boxes[:, 2] / 2,
                       target_boxes[:, 0] - target_boxes[:, 2] / 2)
        y1 = torch.min(pred_boxes[:, 1] - pred_boxes[:, 3] / 2,
                       target_boxes[:, 1] - target_boxes[:, 3] / 2)
        x2 = torch.max(pred_boxes[:, 0] + pred_boxes[:, 2] / 2,
                       target_boxes[:, 0] + target_boxes[:, 2] / 2)
        y2 = torch.max(pred_boxes[:, 1] + pred_boxes[:, 3] / 2,
                       target_boxes[:, 1] + target_boxes[:, 3] / 2)
        w_c = (x2 - x1).clamp(min=self.eps)
        h_c = (y2 - y1).clamp(min=self.eps)

        # 中心点距离平方
        center_dist2 = (pred_ctr_x - target_ctr_x) ** 2 + (pred_ctr_y - target_ctr_y) ** 2
        center_term = center_dist2 / ((w_c + h_c) ** 2 + self.eps)

        # 3. 宽高差项
        w_pred = pred_boxes[:, 2]
        h_pred = pred_boxes[:, 3]
        w_tar = target_boxes[:, 2]
        h_tar = target_boxes[:, 3]

        w_diff2 = (w_pred - w_tar) ** 2
        h_diff2 = (h_pred - h_tar) ** 2

        w_term = w_diff2 / (w_c ** 2 + self.eps)
        h_term = h_diff2 / (h_c ** 2 + self.eps)

        # 最终损失
        loss = iou_loss_val + center_term + w_term + h_term
        return loss.mean()


class ShapeIoULoss(nn.Module):
    """
    ShapeIoU Loss
    出自 TGSP-YOLO11 论文，引用自原始 ShapeIoU [arXiv:2312.17663]
    论文公式 (10)-(17):
        L_ShapeIoU = 1 - IoU + distance^{shape} + 0.5 * Ω^{shape}
        distance^{shape} = hh * ( (xc - xc_gt)^2 / c^2 ) + ww * ( (yc - yc_gt)^2 / c^2 )
        Ω^{shape} = sum_{t ∈ {w,h}} (1 - e^{-w_t})^θ,  θ=4
        w_w = hh * |w - w_gt| / max(w, w_gt)
        w_h = ww * |h - h_gt| / max(h, h_gt)
        ww = (w_gt ** scale) / (w_gt ** scale + h_gt ** scale + eps)
        hh = (h_gt ** scale) / (w_gt ** scale + h_gt ** scale + eps)
    其中 scale 是与小目标比例相关的收缩因子，c 为真实框的对角线长度。
    """

    def __init__(self, scale=1.0, eps=1e-7):
        """
        Args:
            scale: 缩放因子，控制形状权重对目标尺寸的敏感度
            eps: 数值稳定项
        """
        super().__init__()
        self.scale = scale
        self.eps = eps

    def forward(self, pred_boxes, target_boxes):
        """
        Args:
            pred_boxes: (N, 4) [x_center, y_center, width, height]
            target_boxes: (N, 4) [x_center, y_center, width, height]
        Returns:
            loss: 标量损失值
        """
        # 1. 基础 IoU 损失
        iou_loss_val = _iou_loss(pred_boxes, target_boxes, self.eps)  # (N,)

        # 2. 获取宽高
        w_pred = pred_boxes[:, 2].clamp(min=self.eps)
        h_pred = pred_boxes[:, 3].clamp(min=self.eps)
        w_gt = target_boxes[:, 2].clamp(min=self.eps)
        h_gt = target_boxes[:, 3].clamp(min=self.eps)

        # 3. 计算 ww 和 hh (公式 11,12)
        w_gt_scaled = w_gt ** self.scale
        h_gt_scaled = h_gt ** self.scale
        ww = w_gt_scaled / (w_gt_scaled + h_gt_scaled + self.eps)
        hh = h_gt_scaled / (w_gt_scaled + h_gt_scaled + self.eps)

        # 4. 中心点坐标
        pred_ctr_x = pred_boxes[:, 0]
        pred_ctr_y = pred_boxes[:, 1]
        gt_ctr_x = target_boxes[:, 0]
        gt_ctr_y = target_boxes[:, 1]

        # 真实框对角线长度 c
        c = torch.sqrt(w_gt ** 2 + h_gt ** 2) + self.eps

        # 5. distance^{shape} (公式 13)
        dx2 = (pred_ctr_x - gt_ctr_x) ** 2
        dy2 = (pred_ctr_y - gt_ctr_y) ** 2
        distance_shape = hh * (dx2 / (c ** 2 + self.eps)) + ww * (dy2 / (c ** 2 + self.eps))

        # 6. Ω^{shape} 形状惩罚项 (公式 14-16)
        # 计算 w_w 和 w_h
        w_w = hh * torch.abs(w_pred - w_gt) / torch.max(w_pred, w_gt)
        w_h = ww * torch.abs(h_pred - h_gt) / torch.max(h_pred, h_gt)

        # θ=4
        theta = 4
        omega_shape = (1 - torch.exp(-w_w)) ** theta + (1 - torch.exp(-w_h)) ** theta

        # 7. 最终损失
        loss = iou_loss_val + distance_shape + 0.5 * omega_shape
        return loss.mean()


# ======================= 简单测试 =======================
if __name__ == "__main__":
    torch.manual_seed(42)

    # 模拟预测框和真实框 (N=4, 格式 [x, y, w, h])
    pred = torch.tensor([
        [10.0, 10.0, 8.0, 6.0],
        [20.0, 25.0, 10.0, 12.0],
        [30.0, 30.0, 5.0, 5.0],
        [40.0, 40.0, 15.0, 10.0]
    ])
    target = torch.tensor([
        [10.5, 9.5, 7.5, 6.5],
        [21.0, 24.5, 9.0, 11.0],
        [31.0, 31.0, 4.0, 4.5],
        [39.0, 41.0, 14.0, 11.0]
    ])

    elou_loss = EloULoss()
    shape_iou_loss = ShapeIoULoss(scale=1.0)

    loss_elou = elou_loss(pred, target)
    loss_shape = shape_iou_loss(pred, target)

    print(f"EloU Loss: {loss_elou.item():.6f}")
    print(f"ShapeIoU Loss: {loss_shape.item():.6f}")