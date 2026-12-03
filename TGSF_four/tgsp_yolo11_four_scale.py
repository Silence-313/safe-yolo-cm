# four_scale_head_model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from gsf_four_scale import FourScaleGSF
from four_scale_head import FourScaleDetectionHead

class TGSPYOLO11FourScale(nn.Module):
    """
    TGSP-YOLO11四尺度Head模块
    """
    def __init__(self, backbone_channels=(128, 256, 512, 1024), nc=1):
        """
        Args:
            backbone_channels: 骨干网络各层通道数 [P2, P3, P4, P5]
            nc: 类别数
        """
        super().__init__()
        
        # 通道对齐（统一为256通道方便处理）
        self.align_convs = nn.ModuleList([
            nn.Conv2d(ch, 256, 1) for ch in backbone_channels
        ])
        
        # GSF四尺度融合
        self.gsf = FourScaleGSF(alpha=0.25)
        
        # 四尺度检测头
        self.detect_head = FourScaleDetectionHead(
            nc=nc,
            channels=(256, 256, 256, 256)
        )
        
        # 损失权重（可学习）
        self.loss_weights = nn.Parameter(torch.ones(4, dtype=torch.float32))
    
    def forward(self, features):
        """
        Args:
            features: 骨干网络输出特征 [p2, p3, p4, p5]
        Returns:
            四个尺度的检测结果
        """
        # 1. 通道对齐
        aligned = [conv(feat) for conv, feat in zip(self.align_convs, features)]
        
        # 2. GSF融合
        fused = self.gsf(aligned)
        
        # 3. 四尺度检测
        outputs = self.detect_head(fused)
        
        return outputs
    
    def fuse_predictions(self, predictions, conf_thresh=0.5):
        """
        融合四个尺度的预测结果
        Args:
            predictions: 四个尺度的预测 [p2_pred, p3_pred, p4_pred, p5_pred]
            conf_thresh: 置信度阈值
        Returns:
            融合后的检测结果列表
        """
        all_detections = []
        
        # 获取尺度权重
        scale_weights = torch.softmax(self.detect_head.scale_weights, dim=0)
        
        for scale_idx, pred in enumerate(predictions):
            batch, anchors, height, width, _ = pred.shape
            stride = self.detect_head.strides[scale_idx]
            
            # 重塑并计算置信度
            pred = pred.view(batch, anchors * height * width, -1)
            
            # 对象置信度和类别置信度
            obj_conf = torch.sigmoid(pred[..., 4:5])
            cls_conf = torch.sigmoid(pred[..., 5:])
            
            # 综合置信度 = 对象置信度 × 最大类别置信度
            conf = obj_conf * cls_conf.max(dim=-1, keepdim=True)[0]
            
            # 筛选高置信度检测
            conf_mask = conf.squeeze(-1) > conf_thresh
            
            if conf_mask.any():
                detections = pred[conf_mask]
                scores = conf[conf_mask]
                classes = detections[..., 5:].argmax(dim=-1)
                
                # 应用尺度权重
                scores = scores * scale_weights[scale_idx]
                
                # 获取锚框坐标（简化版本，实际需要更完整的解码）
                for i in range(len(scores)):
                    detection = {
                        'bbox': detections[i, :4].cpu().detach().numpy(),
                        'confidence': scores[i].item(),
                        'class_id': classes[i].item(),
                        'scale': scale_idx,
                        'stride': stride.item()
                    }
                    all_detections.append(detection)
        
        # 按置信度排序
        all_detections.sort(key=lambda x: x['confidence'], reverse=True)
        
        return all_detections
    
    def get_scale_contributions(self):
        """获取各尺度的贡献度"""
        with torch.no_grad():
            gsf_weights = self.gsf.get_weights()
            detect_weights = self.detect_head.get_detection_weights()
            loss_weights = torch.softmax(self.loss_weights, dim=0).cpu().detach().numpy()
            
            return {
                'gsf_weights': gsf_weights,
                'detect_weights': detect_weights,
                'loss_weights': loss_weights
            }
        
        