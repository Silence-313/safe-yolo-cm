# gsf_four_scale.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class FourScaleGSF(nn.Module):
    """
    修复版本的四尺度GSF模块
    添加了自适应上采样/下采样以确保尺寸匹配
    """
    def __init__(self, scales=4, alpha=0.25, epsilon=1e-4):
        super().__init__()
        self.scales = scales
        self.alpha = alpha
        self.epsilon = epsilon
        
        # 四个可学习的标量权重
        self.w = nn.Parameter(torch.ones(scales, dtype=torch.float32))
        
    def forward(self, features):
        """
        修复版本：使用自适应调整确保尺寸匹配
        """
        # features: [p2, p3, p4, p5]
        # ReLU保证权重非负
        g = F.relu(self.w)
        S = g.sum() + self.epsilon
        weights = g / S  # 归一化权重
        
        fused_features = []
        for i, feat in enumerate(features):
            # 获取当前特征的尺寸
            batch, channels, height, width = feat.shape
            
            if i == 0:  # P2: 融合P2和P3
                if len(features) > 1:
                    # P3上采样到P2的尺寸
                    p3_target_size = (height, width)
                    p3_up = F.interpolate(features[1], size=p3_target_size, 
                                          mode='nearest')
                    fused = weights[0] * feat + weights[1] * p3_up
                else:
                    fused = feat
                    
            elif i == 1:  # P3: 融合P2下采样和P4上采样
                # P2下采样到P3的尺寸
                p2_target_size = (height, width)
                p2_down = F.adaptive_avg_pool2d(features[0], output_size=p2_target_size)
                
                # P4上采样到P3的尺寸
                p4_up = F.interpolate(features[2], size=p2_target_size, 
                                      mode='nearest')
                
                # 加权融合
                fused = weights[0] * p2_down + weights[1] * feat + weights[2] * p4_up
                
            elif i == 2:  # P4: 融合P3下采样和P5上采样
                # P3下采样到P4的尺寸
                p3_target_size = (height, width)
                p3_down = F.adaptive_avg_pool2d(features[1], output_size=p3_target_size)
                
                # P5上采样到P4的尺寸
                p5_up = F.interpolate(features[3], size=p3_target_size, 
                                      mode='nearest')
                
                # 加权融合
                fused = weights[1] * p3_down + weights[2] * feat + weights[3] * p5_up
                
            else:  # P5: 融合P4下采样
                # P4下采样到P5的尺寸
                p4_target_size = (height, width)
                p4_down = F.adaptive_avg_pool2d(features[2], output_size=p4_target_size)
                
                # 加权融合
                fused = weights[2] * p4_down + weights[3] * feat
            
            # 残差连接
            fused_features.append((1 - self.alpha) * fused + self.alpha * feat)
        
        return fused_features
    
    def get_weights(self):
        """获取当前权重"""
        with torch.no_grad():
            g = F.relu(self.w)
            S = g.sum() + self.epsilon
            return (g / S).cpu().numpy()
        

class GSF4Fuse(nn.Module):
    """四尺度 GSF 的可用封装。

    原 FourScaleGSF 假设四个尺度通道数相同，但 YOLO11 的 P2/P3/P4/P5 通道数是
    32/64/128/256（n 档），直接融合会报通道不匹配。这里先用 1x1 侧向卷积把每个
    尺度投影到统一宽度，再做标量门控融合，最后输出 4 个同宽特征给 Detect。
    """

    def __init__(self, in_channels, out_channels=None):
        super().__init__()
        out_channels = out_channels or max(in_channels)
        self.out_channels = out_channels
        self.lat = nn.ModuleList(
            nn.Conv2d(c, out_channels, 1) if c != out_channels else nn.Identity()
            for c in in_channels
        )
        self.gsf = FourScaleGSF(scales=len(in_channels))

    def forward(self, features):
        proj = [lat(f) for lat, f in zip(self.lat, features)]
        return self.gsf(proj)


class MultiScaleGSF(nn.Module):
    """N 尺度版 GSF 门控融合。

    每个尺度聚合自身与相邻尺度：fused_i = w_i*f_i + w_{i-1}*down(f_{i-1}) + w_{i+1}*up(f_{i+1})，
    权重经 ReLU + 归一化，最后做 alpha 残差。4 尺度时与 FourScaleGSF 数值等价
    （FourScaleGSF 保持原样不动，已训练的 GSF4 结果不受影响）。
    """

    def __init__(self, scales=4, alpha=0.25, epsilon=1e-4):
        super().__init__()
        self.scales = scales
        self.alpha = alpha
        self.epsilon = epsilon
        self.w = nn.Parameter(torch.ones(scales, dtype=torch.float32))

    def forward(self, features):
        g = F.relu(self.w)
        weights = g / (g.sum() + self.epsilon)
        n = len(features)
        fused_features = []
        for i, feat in enumerate(features):
            size = feat.shape[-2:]
            fused = weights[i] * feat
            if i - 1 >= 0:
                fused = fused + weights[i - 1] * F.adaptive_avg_pool2d(features[i - 1], output_size=size)
            if i + 1 < n:
                fused = fused + weights[i + 1] * F.interpolate(features[i + 1], size=size, mode="nearest")
            fused_features.append((1 - self.alpha) * fused + self.alpha * feat)
        return fused_features


class GSFNFuse(nn.Module):
    """N 尺度 GSF 的可用封装：1x1 侧向投影统一通道后做 MultiScaleGSF。"""

    def __init__(self, in_channels, out_channels=None):
        super().__init__()
        out_channels = out_channels or max(in_channels)
        self.out_channels = out_channels
        self.lat = nn.ModuleList(
            nn.Conv2d(c, out_channels, 1) if c != out_channels else nn.Identity() for c in in_channels
        )
        self.gsf = MultiScaleGSF(scales=len(in_channels))

    def forward(self, features):
        proj = [layer(f) for layer, f in zip(self.lat, features)]
        return self.gsf(proj)
