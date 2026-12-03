import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class RIMSCConv(nn.Module):
    """
    RIMSCConv: Rice Insect MultiScale Convolution Module
    完整实现，严格遵循论文描述
    
    设计特点:
    1. 多尺度感知 (5x5, 9x9, 17x17)
    2. 深度可分离卷积降低计算量
    3. 通道压缩减少参数
    4. SiLU激活函数提升非线性能力
    
    论文公式:
    X_s = f_{1×1}(X)  [通道压缩]
    F_{k×k} = f_{k×k}^{dw}(X_s)  [多尺度深度可分离卷积]
    F_cat = [F_{5×5}; F_{9×9}; F_{17×17}]  [特征拼接]
    Y = σ(BN(f_{1×1}^{pw}(F_cat)))  [特征融合]
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: Optional[int] = None,
        reduction_ratio: int = 4,
        use_bn: bool = True,
        activation: str = "silu"
    ):
        """
        参数初始化
        
        Args:
            in_channels: 输入通道数
            out_channels: 输出通道数（默认与输入相同）
            reduction_ratio: 通道压缩比例 r
            use_bn: 是否使用批归一化
            activation: 激活函数类型 ('silu' 或 'relu')
        """
        super(RIMSCConv, self).__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels if out_channels is not None else in_channels
        self.reduction_ratio = reduction_ratio
        self.use_bn = use_bn
        self.activation_type = activation
        
        # 验证参数有效性
        assert reduction_ratio >= 1, f"压缩比例必须≥1, 当前为{reduction_ratio}"
        compressed_channels = max(in_channels // reduction_ratio, 1)
        
        print(f"[RIMSCConv初始化]")
        print(f"  输入通道: {in_channels}")
        print(f"  输出通道: {self.out_channels}")
        print(f"  压缩比例: {reduction_ratio}")
        print(f"  压缩后通道: {compressed_channels}")
        
        # ========== 1. 通道压缩层 ==========
        self.channel_compress = nn.Sequential(
            nn.Conv2d(in_channels, compressed_channels, 
                     kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(compressed_channels) if use_bn else nn.Identity(),
            self._get_activation(activation)
        )
        
        # ========== 2. 多尺度深度可分离卷积 ==========
        # 注意：论文中深度可分离卷积包括深度卷积和逐点卷积
        # 深度卷积: groups=in_channels
        # 逐点卷积: 1x1卷积调整通道数
        
        # 5x5 深度可分离卷积
        self.dw_conv5 = self._build_depthwise_separable(
            compressed_channels, 5, activation=activation
        )
        
        # 9x9 深度可分离卷积
        self.dw_conv9 = self._build_depthwise_separable(
            compressed_channels, 9, activation=activation
        )
        
        # 17x17 深度可分离卷积
        self.dw_conv17 = self._build_depthwise_separable(
            compressed_channels, 17, activation=activation
        )
        
        # ========== 3. 特征融合层 ==========
        fused_channels = compressed_channels * 3  # 三个尺度的特征拼接
        
        self.feature_fusion = nn.Sequential(
            nn.Conv2d(fused_channels, self.out_channels, 
                     kernel_size=1, stride=1, padding=0, bias=not use_bn),
            nn.BatchNorm2d(self.out_channels) if use_bn else nn.Identity(),
            self._get_activation(activation)
        )
        
        # 初始化权重
        self._initialize_weights()
        
        # 计算参数统计
        self._calculate_statistics(compressed_channels)
    
    def _build_depthwise_separable(self, channels: int, kernel_size: int, activation: str):
        """
        构建深度可分离卷积模块
        
        深度可分离卷积 = 深度卷积 + 逐点卷积
        深度卷积: 每个输入通道独立卷积
        逐点卷积: 1x1卷积组合通道
        """
        # 计算填充以保持特征图尺寸
        padding = kernel_size // 2
        
        return nn.Sequential(
            # 深度卷积 (depthwise)
            nn.Conv2d(channels, channels, 
                     kernel_size=kernel_size, stride=1, padding=padding,
                     groups=channels, bias=False),
            nn.BatchNorm2d(channels) if self.use_bn else nn.Identity(),
            self._get_activation(activation),
            
            # 逐点卷积 (pointwise)
            nn.Conv2d(channels, channels, 
                     kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(channels) if self.use_bn else nn.Identity(),
            self._get_activation(activation)
        )
    
    def _get_activation(self, activation: str):
        """获取激活函数"""
        if activation.lower() == "silu":
            return nn.SiLU(inplace=True)
        elif activation.lower() == "relu":
            return nn.ReLU(inplace=True)
        elif activation.lower() == "leakyrelu":
            return nn.LeakyReLU(0.1, inplace=True)
        else:
            raise ValueError(f"不支持的激活函数: {activation}")
    
    def _initialize_weights(self):
        """Kaiming初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def _calculate_statistics(self, compressed_channels: int):
        """计算和打印模块统计信息"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        print(f"[RIMSCConv统计]")
        print(f"  总参数: {total_params:,}")
        print(f"  可训练参数: {trainable_params:,}")
        print(f"  压缩后通道: {compressed_channels}")
        print(f"  融合前通道: {compressed_channels * 3}")
        print(f"  输出通道: {self.out_channels}")
        print("-" * 50)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入特征图 [B, C, H, W]
            
        Returns:
            y: 输出特征图 [B, C_out, H, W]
        """
        batch_size, channels, height, width = x.shape
        
        # 验证输入尺寸
        if channels != self.in_channels:
            raise ValueError(f"输入通道数不匹配: 期望 {self.in_channels}, 实际 {channels}")
        
        # ========== 1. 通道压缩 ==========
        x_compressed = self.channel_compress(x)
        
        # ========== 2. 多尺度深度可分离卷积 ==========
        # 并行处理三个尺度
        f5 = self.dw_conv5(x_compressed)
        f9 = self.dw_conv9(x_compressed)
        f17 = self.dw_conv17(x_compressed)
        
        # ========== 3. 特征拼接 ==========
        # 沿通道维度拼接
        f_cat = torch.cat([f5, f9, f17], dim=1)
        
        # ========== 4. 特征融合 ==========
        y = self.feature_fusion(f_cat)
        
        # 验证输出尺寸
        assert y.shape == (batch_size, self.out_channels, height, width), \
            f"输出尺寸不匹配: 期望 {(batch_size, self.out_channels, height, width)}, " \
            f"实际 {y.shape}"
        
        return y
    
    def get_module_info(self) -> dict:
        """获取模块信息"""
        return {
            "module_name": "RIMSCConv",
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "reduction_ratio": self.reduction_ratio,
            "total_params": sum(p.numel() for p in self.parameters()),
            "compressed_channels": max(self.in_channels // self.reduction_ratio, 1)
        }


class RIMSCConvVariant(nn.Module):
    """
    RIMSCConv 变体：简化版本
    直接使用三个不同尺度的标准卷积，然后拼接融合
    """
    
    def __init__(self, in_channels: int, out_channels: Optional[int] = None, reduction_ratio: int = 4):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels if out_channels else in_channels
        self.reduction_ratio = reduction_ratio
        self.compressed_channels = max(in_channels // reduction_ratio, 1)
        
        # 通道压缩
        self.compress = nn.Conv2d(in_channels, self.compressed_channels, 1)
        
        # 三个尺度的卷积
        self.conv5 = nn.Conv2d(self.compressed_channels, self.compressed_channels, 5, padding=2)
        self.conv9 = nn.Conv2d(self.compressed_channels, self.compressed_channels, 9, padding=4)
        self.conv17 = nn.Conv2d(self.compressed_channels, self.compressed_channels, 17, padding=8)
        
        # 特征融合
        self.fusion = nn.Sequential(
            nn.Conv2d(self.compressed_channels * 3, self.out_channels, 1),
            nn.BatchNorm2d(self.out_channels),
            nn.SiLU()
        )
    
    def forward(self, x):
        x_compressed = self.compress(x)
        
        f5 = self.conv5(x_compressed)
        f9 = self.conv9(x_compressed)
        f17 = self.conv17(x_compressed)
        
        f_cat = torch.cat([f5, f9, f17], dim=1)
        return self.fusion(f_cat)
    