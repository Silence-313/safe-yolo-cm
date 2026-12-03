import torch
import torch.nn as nn
import math

class ShapeIoU(nn.Module):
    """
    ShapeIoU损失函数
    参考论文: ShapeIoU: More Accurate Metric Considering Bounding Box Shape and Scale
    针对微小目标的边界框回归优化
    """
    def __init__(self, scale=0.5, theta=4):
        super().__init__()
        self.scale = scale
        self.theta = theta
        
    def forward(self, pred, target):
        """
        计算ShapeIoU损失
        
        Args:
            pred: 预测边界框 [x, y, w, h]
            target: 真实边界框 [x, y, w, h]
        
        Returns:
            ShapeIoU损失值
        """
        # 计算交并比
        inter = self._intersection(pred, target)
        union = self._union(pred, target)
        iou = inter / (union + 1e-7)
        
        # 提取坐标
        px, py, pw, ph = pred[..., 0], pred[..., 1], pred[..., 2], pred[..., 3]
        tx, ty, tw, th = target[..., 0], target[..., 1], target[..., 2], target[..., 3]
        
        # 计算中心点距离
        c = torch.sqrt(tw**2 + th**2)  # 对角线长度
        
        # 计算纵横比权重
        ww = (2 * tw**self.scale) / (tw**self.scale + th**self.scale + 1e-7)
        hh = (2 * th**self.scale) / (tw**self.scale + th**self.scale + 1e-7)
        
        # 形状距离项
        distance_shape = hh * ((px - tx)**2) / (c**2 + 1e-7) + \
                         ww * ((py - ty)**2) / (c**2 + 1e-7)
        
        # 尺寸差异权重
        w_w = ww * torch.abs(pw - tw) / torch.max(pw, tw)
        w_h = hh * torch.abs(ph - th) / torch.max(ph, th)
        
        # 形状惩罚项
        omega_shape = (1 - torch.exp(-w_w))**self.theta + \
                      (1 - torch.exp(-w_h))**self.theta
        
        # 最终损失
        loss = 1.0 - iou + distance_shape + 0.5 * omega_shape
        
        return loss.mean()
    
    def _intersection(self, pred, target):
        """计算交集面积"""
        pred_left = pred[..., 0] - pred[..., 2] / 2
        pred_right = pred[..., 0] + pred[..., 2] / 2
        pred_top = pred[..., 1] - pred[..., 3] / 2
        pred_bottom = pred[..., 1] + pred[..., 3] / 2
        
        target_left = target[..., 0] - target[..., 2] / 2
        target_right = target[..., 0] + target[..., 2] / 2
        target_top = target[..., 1] - target[..., 3] / 2
        target_bottom = target[..., 1] + target[..., 3] / 2
        
        inter_left = torch.max(pred_left, target_left)
        inter_right = torch.min(pred_right, target_right)
        inter_top = torch.max(pred_top, target_top)
        inter_bottom = torch.min(pred_bottom, target_bottom)
        
        inter_width = torch.clamp(inter_right - inter_left, min=0)
        inter_height = torch.clamp(inter_bottom - inter_top, min=0)
        
        return inter_width * inter_height
    
    def _union(self, pred, target):
        """计算并集面积"""
        pred_area = pred[..., 2] * pred[..., 3]
        target_area = target[..., 2] * target[..., 3]
        
        union = pred_area + target_area - self._intersection(pred, target)
        
        return union