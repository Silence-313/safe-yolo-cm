"""
C3k2_KW_RIMSC 模块 - 融合 RIMSCConv_KW 的增强版
基于论文 "YOLOv11n-KL: A Lightweight Tomato Pest and Disease Detection Model"
和 "CRRE-YOLO: An Enhanced YOLOv11 Model with Efficient Local Attention and Multiscale Convolution"
实现融合 RIMSCConv_KW 多尺度动态卷积的 C3k2_KW 模块
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple, List, Dict


# ==================== Conv_KW 模块 ====================

class Conv_KW(nn.Module):
    """
    Conv_KW: Dynamic Convolution with Kernel Warehouse
    完全修复版，符合论文 Section 2.2.2 和 Algorithm 1
    """
    
    def __init__(self, 
                 in_channels: int,
                 out_channels: int,
                 kernel_size: int = 3,
                 stride: int = 1,
                 padding: Optional[int] = None,
                 dilation: int = 1,
                 groups: int = 1,
                 bias: bool = True,
                 warehouse_size: int = 4,
                 reduction: int = 4,
                 temperature: float = 1.0,
                 use_bn_in_attention: bool = False):
        """
        参数:
            in_channels: 输入通道数
            out_channels: 输出通道数
            kernel_size: 卷积核大小
            stride: 步长
            padding: 填充，默认 kernel_size//2
            dilation: 膨胀率
            groups: 分组卷积组数
            bias: 是否使用偏置
            warehouse_size: 核仓库大小（论文中的N）
            reduction: 注意力降维比例
            temperature: 温度参数T（论文公式2）
            use_bn_in_attention: 是否在注意力机制中使用BatchNorm（论文中可能使用）
        """
        super().__init__()
        
        # 参数验证
        assert warehouse_size > 0, "warehouse_size must be positive"
        assert reduction > 0, "reduction must be positive"
        assert temperature > 0, "temperature must be positive"
        
        if padding is None:
            padding = kernel_size // 2
            
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.bias = bias
        self.warehouse_size = warehouse_size
        self.reduction = max(reduction, 1)
        self.temperature = temperature
        self.use_bn_in_attention = use_bn_in_attention
        
        # 检查参数兼容性
        assert in_channels % groups == 0, f"in_channels must be divisible by groups"
        assert out_channels % groups == 0, f"out_channels must be divisible by groups"
        
        # 1. 初始化核仓库 (Algorithm 1, Lines 1-3)
        # 形状: [N, C_out, C_in//groups, K, K]
        self.weight_warehouse = nn.Parameter(
            torch.empty(warehouse_size, out_channels, in_channels // groups, kernel_size, kernel_size)
        )
        
        if bias:
            self.bias_warehouse = nn.Parameter(torch.empty(warehouse_size, out_channels))
        else:
            self.register_parameter('bias_warehouse', None)
        
        # 2. 注意力机制网络 (Algorithm 1, Lines 7-15)
        # 根据论文公式(2): α = σ(FC2(BN(FC1(z)))/T)
        
        # Global Average Pooling 将在前向传播中实现
        reduced_channels = max(1, int(in_channels // reduction))
        
        # FC1 + BN + FC2 结构
        self.fc1 = nn.Linear(in_channels, reduced_channels)
        
        if use_bn_in_attention:
            self.bn = nn.BatchNorm1d(reduced_channels)
        else:
            self.bn = None
        
        self.fc2 = nn.Linear(reduced_channels, warehouse_size)
        
        # 注意：论文公式(2)使用Sigmoid，不是Softmax
        self.sigmoid = nn.Sigmoid()
        
        # 初始化参数
        self._reset_parameters()
        
        # 性能优化选项
        self._use_efficient_implementation = True
        
    def _reset_parameters(self):
        """初始化参数"""
        # 初始化核仓库权重
        nn.init.kaiming_uniform_(self.weight_warehouse, a=math.sqrt(5))
        
        # 初始化核仓库偏置
        if self.bias_warehouse is not None:
            fan_in = self.in_channels // self.groups * self.kernel_size * self.kernel_size
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias_warehouse, -bound, bound)
        
        # 初始化注意力网络权重
        nn.init.normal_(self.fc1.weight, 0, 0.01)
        nn.init.normal_(self.fc2.weight, 0, 0.01)
        if self.fc1.bias is not None:
            nn.init.constant_(self.fc1.bias, 0)
        if self.fc2.bias is not None:
            nn.init.constant_(self.fc2.bias, 0)
    
    def _compute_attention_weights(self, x: torch.Tensor) -> torch.Tensor:
        """
        计算注意力权重
        对应论文公式(2): α = σ(FC2(BN(FC1(z)))/T)
        """
        batch_size, _, height, width = x.shape

        # 1. 计算全局特征描述符 (GAP)
        # z = GAP(x) [B, C_in]
        z = F.adaptive_avg_pool2d(x, 1).squeeze(-1).squeeze(-1)

        # 验证通道数
        if z.shape[1] != self.in_channels:
            raise ValueError(f"输入通道数不匹配: 期望 {self.in_channels}, 实际 {z.shape[1]}")

        # 2. 计算注意力权重
        # FC1(z)
        theta = self.fc1(z)

        # BN(FC1(z)) - 根据论文Algorithm 1第11行
        if self.bn is not None:
            theta = self.bn(theta)

        # FC2(BN(FC1(z)))
        theta = self.fc2(theta)

        # σ(FC2(BN(FC1(z)))/T)
        # 论文使用Sigmoid，但Algorithm 1第15行提到Softmax
        # 根据上下文，这里使用Softmax确保权重和为1
        alpha = F.softmax(theta / self.temperature, dim=-1)

        return alpha  # [B, N]

    def _forward_standard(self, x: torch.Tensor) -> torch.Tensor:
        """
        标准前向传播实现
        使用分组卷积技巧实现批量动态卷积
        """
        batch_size, in_channels, height, width = x.shape

        # 验证输入通道数
        if in_channels != self.in_channels:
            raise ValueError(f"Conv_KW输入通道数不匹配: 期望 {self.in_channels}, 实际 {in_channels}")

        # 1. 计算注意力权重
        alpha = self._compute_attention_weights(x)  # [B, N]

        # 2. 动态生成卷积核
        # 调整alpha形状: [B, N, 1, 1, 1, 1]
        alpha_expanded = alpha.view(batch_size, self.warehouse_size, 1, 1, 1, 1)

        # 计算动态权重: Σ(α_i * W_i)
        # weights: [1, N, C_out, C_in//g, K, K]
        weights_expanded = self.weight_warehouse.unsqueeze(0)

        # 加权求和: [B, C_out, C_in//g, K, K]
        dynamic_weights = (alpha_expanded * weights_expanded).sum(dim=1)

        # 3. 处理偏置
        if self.bias_warehouse is not None:
            # bias: [1, N, C_out]
            bias_expanded = self.bias_warehouse.unsqueeze(0)
            # alpha_bias: [B, N, 1]
            alpha_bias = alpha.view(batch_size, self.warehouse_size, 1)
            # 动态偏置: [B, C_out]
            dynamic_bias = (alpha_bias * bias_expanded).sum(dim=1)
            dynamic_bias = dynamic_bias.view(-1)
        else:
            dynamic_bias = None

        # 4. 执行动态卷积
        # 重新组织输入和权重以使用分组卷积

        # 输入形状: [1, B*C_in, H, W]
        x_reshaped = x.view(1, batch_size * in_channels, height, width)

        # 权重形状: [B*C_out, C_in//g, K, K]
        weights_reshaped = dynamic_weights.view(
            batch_size * self.out_channels,
            in_channels // self.groups,
            self.kernel_size,
            self.kernel_size
        )

        # 使用分组卷积，组数 = batch_size * groups
        output = F.conv2d(
            x_reshaped,
            weights_reshaped,
            bias=dynamic_bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=batch_size * self.groups
        )

        # 5. 恢复输出形状
        output_height = output.shape[2]
        output_width = output.shape[3]
        output = output.view(batch_size, self.out_channels, output_height, output_width)

        return output

    def _forward_efficient(self, x: torch.Tensor) -> torch.Tensor:
        B, C_in, H, W = x.shape
        alpha = self._compute_attention_weights(x)  # [B, N]

        # 生成动态权重 [B, C_out, C_in/g, K, K]
        dynamic_weights = torch.einsum('bn,nocij->bocij', alpha, self.weight_warehouse)
        
        # 核心优化：将 Batch 维度并入权重，利用分组卷积一次性并行
        # 形状变为 [B*C_out, C_in/g, K, K]
        weights_reshaped = dynamic_weights.reshape(B * self.out_channels, -1, self.kernel_size, self.kernel_size)
        x_reshaped = x.reshape(1, B * C_in, H, W) # 变更为 1 个巨大的 batch

        if self.bias_warehouse is not None:
            dynamic_bias = torch.einsum('bn,nc->bc', alpha, self.bias_warehouse).reshape(-1)
        else:
            dynamic_bias = None

        # 调用一次 conv2d，groups 设置为 B * self.groups
        out = F.conv2d(
            x_reshaped,
            weight=weights_reshaped,
            bias=dynamic_bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=B * self.groups
        )
        return out.reshape(B, self.out_channels, out.shape[2], out.shape[3])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        根据训练/推理模式选择不同的实现
        """
        if self.training and self._use_efficient_implementation:
            return self._forward_efficient(x)
        else:
            return self._forward_standard(x)

    def extra_repr(self) -> str:
        """模块信息字符串"""
        return (f'in_channels={self.in_channels}, out_channels={self.out_channels}, '
                f'kernel_size={self.kernel_size}, stride={self.stride}, '
                f'padding={self.padding}, warehouse_size={self.warehouse_size}, '
                f'temperature={self.temperature}')


# ==================== RIMSCConv_KW 模块 ====================
class RIMSCConv_KW(nn.Module):
    """
    RIMSCConv_KW: Rice Insect MultiScale Convolution Module with Kernel Warehouse
    使用动态核仓库的多尺度卷积模块
    在原RIMSCConv基础上，将所有普通卷积替换为Conv_KW

    设计特点:
    1. 多尺度感知 (5x5, 9x9, 17x17) 使用动态核仓库
    2. 深度可分离卷积降低计算量
    3. 通道压缩减少参数
    4. SiLU激活函数提升非线性能力
    5. 所有卷积层都使用动态核仓库

    论文公式:
    X_s = f_{1×1}^{KW}(X)  [通道压缩，使用Conv_KW]
    F_{k×k} = f_{k×k}^{dw,KW}(X_s)  [多尺度深度可分离卷积，使用Conv_KW]
    F_cat = [F_{5×5}; F_{9×9}; F_{17×17}]  [特征拼接]
    Y = σ(BN(f_{1×1}^{pw,KW}(F_cat)))  [特征融合，使用Conv_KW]
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: Optional[int] = None,
        reduction_ratio: int = 4,
        warehouse_size: int = 4,
        use_bn: bool = True,
        activation: str = "silu"
    ):
        """
        参数初始化

        Args:
            in_channels: 输入通道数
            out_channels: 输出通道数（默认与输入相同）
            reduction_ratio: 通道压缩比例 r
            warehouse_size: 核仓库大小
            use_bn: 是否使用批归一化
            activation: 激活函数类型 ('silu' 或 'relu')
        """
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels if out_channels is not None else in_channels
        self.reduction_ratio = reduction_ratio
        self.warehouse_size = warehouse_size
        self.use_bn = use_bn
        self.activation_type = activation

        # 验证参数有效性
        assert reduction_ratio >= 1, f"压缩比例必须≥1, 当前为{reduction_ratio}"
        self.compressed_channels = max(in_channels // reduction_ratio, 1)

        # 确保压缩后通道数至少为1
        if self.compressed_channels < 1:
            self.compressed_channels = 1

        print(f"[RIMSCConv_KW初始化]")
        print(f"  输入通道: {in_channels}")
        print(f"  输出通道: {self.out_channels}")
        print(f"  压缩比例: {reduction_ratio}")
        print(f"  压缩后通道: {self.compressed_channels}")
        print(f"  核仓库大小: {warehouse_size}")

        # ========== 1. 通道压缩层 ==========
        # 使用Conv_KW替代普通卷积
        self.channel_compress = nn.Sequential(
            Conv_KW(
                in_channels,
                self.compressed_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                warehouse_size=warehouse_size,
                reduction=max(4, reduction_ratio * 2)
            ),
            nn.BatchNorm2d(self.compressed_channels) if use_bn else nn.Identity(),
            self._get_activation(activation)
        )

        # ========== 2. 多尺度深度可分离卷积 ==========
        # 深度卷积: groups=in_channels
        # 逐点卷积: 1x1卷积调整通道数

        # 确保压缩后通道数适合深度可分离卷积
        if self.compressed_channels < 1:
            self.compressed_channels = 1

        # 5x5 深度可分离卷积，使用Conv_KW
        self.dw_conv5 = self._build_depthwise_separable_kw(
            self.compressed_channels, 5, activation=activation
        )

        # 9x9 深度可分离卷积，使用Conv_KW
        self.dw_conv9 = self._build_depthwise_separable_kw(
            self.compressed_channels, 9, activation=activation
        )

        # 17x17 深度可分离卷积，使用Conv_KW
        self.dw_conv17 = self._build_depthwise_separable_kw(
            self.compressed_channels, 17, activation=activation
        )

        # ========== 3. 特征融合层 ==========
        fused_channels = self.compressed_channels * 3  # 三个尺度的特征拼接

        self.feature_fusion = nn.Sequential(
            Conv_KW(
                fused_channels,
                self.out_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                warehouse_size=warehouse_size,
                reduction=max(4, reduction_ratio)
            ),
            nn.BatchNorm2d(self.out_channels) if use_bn else nn.Identity(),
            self._get_activation(activation)
        )

        # 初始化权重
        self._initialize_weights()

        # 计算参数统计
        self._calculate_statistics()

    def _build_depthwise_separable_kw(self, channels: int, kernel_size: int, activation: str):
        """
        构建使用Conv_KW的深度可分离卷积模块

        深度可分离卷积 = 深度卷积 + 逐点卷积
        深度卷积: 每个输入通道独立卷积，使用Conv_KW
        逐点卷积: 1x1卷积组合通道，使用Conv_KW
        """
        # 计算填充以保持特征图尺寸
        padding = kernel_size // 2

        # 确保通道数至少为1
        if channels < 1:
            channels = 1

        return nn.Sequential(
            # 深度卷积 (depthwise) 使用Conv_KW
            Conv_KW(
                channels,
                channels,
                kernel_size=kernel_size,
                stride=1,
                padding=padding,
                groups=channels,  # 深度卷积，每个通道独立
                warehouse_size=self.warehouse_size,
                reduction=max(4, self.reduction_ratio)
            ),
            nn.BatchNorm2d(channels) if self.use_bn else nn.Identity(),
            self._get_activation(activation),

            # 逐点卷积 (pointwise) 使用Conv_KW
            Conv_KW(
                channels,
                channels,
                kernel_size=1,
                stride=1,
                padding=0,
                warehouse_size=self.warehouse_size,
                reduction=max(4, self.reduction_ratio)
            ),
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
        """初始化权重"""
        # Conv_KW有自己的初始化，这里只初始化其他层
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _calculate_statistics(self):
        """计算和打印模块统计信息"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        print(f"[RIMSCConv_KW统计]")
        print(f"  总参数: {total_params:,}")
        print(f"  可训练参数: {trainable_params:,}")
        print(f"  压缩后通道: {self.compressed_channels}")
        print(f"  融合前通道: {self.compressed_channels * 3}")
        print(f"  输出通道: {self.out_channels}")
        print(f"  核仓库大小: {self.warehouse_size}")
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
            "module_name": "RIMSCConv_KW",
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "reduction_ratio": self.reduction_ratio,
            "warehouse_size": self.warehouse_size,
            "total_params": sum(p.numel() for p in self.parameters()),
            "compressed_channels": self.compressed_channels
        }


# ==================== 原RIMSCConv简化版（用于对比）====================
class RIMSCConv_Original(nn.Module):
    """
    RIMSCConv: Rice Insect MultiScale Convolution Module
    原始版本，使用普通卷积
    保留用于对比测试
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
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels if out_channels is not None else in_channels
        self.reduction_ratio = reduction_ratio
        self.use_bn = use_bn
        self.activation_type = activation

        # 验证参数有效性
        assert reduction_ratio >= 1, f"压缩比例必须≥1, 当前为{reduction_ratio}"
        self.compressed_channels = max(in_channels // reduction_ratio, 1)

        # ========== 1. 通道压缩层 ==========
        self.channel_compress = nn.Sequential(
            nn.Conv2d(in_channels, self.compressed_channels,
                     kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(self.compressed_channels) if use_bn else nn.Identity(),
            self._get_activation(activation)
        )

        # ========== 2. 多尺度深度可分离卷积 ==========
        self.dw_conv5 = self._build_depthwise_separable(
            self.compressed_channels, 5, activation=activation
        )

        self.dw_conv9 = self._build_depthwise_separable(
            self.compressed_channels, 9, activation=activation
        )

        self.dw_conv17 = self._build_depthwise_separable(
            self.compressed_channels, 17, activation=activation
        )

        # ========== 3. 特征融合层 ==========
        fused_channels = self.compressed_channels * 3

        self.feature_fusion = nn.Sequential(
            nn.Conv2d(fused_channels, self.out_channels,
                     kernel_size=1, stride=1, padding=0, bias=not use_bn),
            nn.BatchNorm2d(self.out_channels) if use_bn else nn.Identity(),
            self._get_activation(activation)
        )

        # 初始化权重
        self._initialize_weights()

    def _build_depthwise_separable(self, channels: int, kernel_size: int, activation: str):
        """构建深度可分离卷积模块（原始版本）"""
        padding = kernel_size // 2

        return nn.Sequential(
            nn.Conv2d(channels, channels,
                     kernel_size=kernel_size, stride=1, padding=padding,
                     groups=channels, bias=False),
            nn.BatchNorm2d(channels) if self.use_bn else nn.Identity(),
            self._get_activation(activation),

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
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        # 通道压缩
        x_compressed = self.channel_compress(x)

        # 多尺度深度可分离卷积
        f5 = self.dw_conv5(x_compressed)
        f9 = self.dw_conv9(x_compressed)
        f17 = self.dw_conv17(x_compressed)

        # 特征拼接
        f_cat = torch.cat([f5, f9, f17], dim=1)

        # 特征融合
        y = self.feature_fusion(f_cat)

        return y


# ==================== Bottleneck_RIMSC_KW ====================
class Bottleneck_RIMSC_KW(nn.Module):
    """
    Bottleneck_RIMSC_KW: 融合RIMSCConv_KW多尺度动态卷积的瓶颈结构
    结合了Conv_KW的注意力机制和RIMSCConv_KW的多尺度动态特征提取能力

    设计理念:
    1. 第一个卷积使用Conv_KW进行通道压缩和注意力加权
    2. 第二个卷积使用RIMSCConv_KW进行多尺度动态特征提取
    3. 保持残差连接以促进梯度流动
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        shortcut: bool = True,
        groups: int = 1,
        expansion: float = 0.5,
        warehouse_size: int = 4,
        reduction: int = 4,
        rimsc_reduction_ratio: int = 4,
        use_original_rimsc: bool = False
    ):
        """
        参数:
            in_channels: 输入通道数
            out_channels: 输出通道数
            shortcut: 是否使用残差连接
            groups: 分组卷积组数
            expansion: 扩张比例
            warehouse_size: Conv_KW的核仓库大小
            reduction: Conv_KW的降维比例
            rimsc_reduction_ratio: RIMSCConv_KW的通道压缩比例
            use_original_rimsc: 是否使用原始RIMSCConv（用于对比实验）
        """
        super().__init__()

        # 计算隐藏层通道数
        hidden_channels = max(int(out_channels * expansion), 1)

        self.shortcut = shortcut and in_channels == out_channels

        # 第一个卷积: 使用Conv_KW进行通道压缩
        self.cv1 = nn.Sequential(
            Conv_KW(
                in_channels=in_channels,
                out_channels=hidden_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                warehouse_size=warehouse_size,
                reduction=reduction
            ),
            nn.BatchNorm2d(hidden_channels),
            nn.SiLU(inplace=True)
        )

        # 第二个卷积: 使用RIMSCConv_KW进行多尺度动态特征提取
        if use_original_rimsc:
            self.cv2 = RIMSCConv_Original(
                in_channels=hidden_channels,
                out_channels=out_channels,
                reduction_ratio=rimsc_reduction_ratio,
                use_bn=True,
                activation="silu"
            )
        else:
            self.cv2 = RIMSCConv_KW(
                in_channels=hidden_channels,
                out_channels=out_channels,
                reduction_ratio=rimsc_reduction_ratio,
                warehouse_size=warehouse_size,
                use_bn=True,
                activation="silu"
            )

        # 如果使用残差连接但通道数不匹配，需要1x1卷积调整
        if self.shortcut and in_channels != out_channels:
            self.shortcut_conv = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, 1, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut_conv = None

        # 模块信息
        self.module_info = {
            "name": "Bottleneck_RIMSC_KW",
            "in_channels": in_channels,
            "out_channels": out_channels,
            "hidden_channels": hidden_channels,
            "expansion": expansion,
            "warehouse_size": warehouse_size,
            "rimsc_reduction_ratio": rimsc_reduction_ratio,
            "use_original_rimsc": use_original_rimsc
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        流程:
        1. 通过Conv_KW进行通道压缩和注意力加权
        2. 通过RIMSCConv_KW进行多尺度动态特征提取
        3. 残差连接（如果启用）
        """
        identity = x

        out = self.cv1(x)
        out = self.cv2(out)

        if self.shortcut:
            if self.shortcut_conv is not None:
                identity = self.shortcut_conv(identity)
            return out + identity

        return out

    def get_config_summary(self) -> str:
        """获取配置摘要"""
        info = self.module_info
        summary = [
            f"Bottleneck_RIMSC_KW 配置摘要:",
            f"  输入通道: {info['in_channels']}",
            f"  输出通道: {info['out_channels']}",
            f"  隐藏通道: {info['hidden_channels']}",
            f"  扩张比例: {info['expansion']}",
            f"  Conv_KW仓库大小: {info['warehouse_size']}",
            f"  RIMSCConv压缩比例: {info['rimsc_reduction_ratio']}",
        ]
        return "\n".join(summary)


# ==================== 双RIMSCConv_KW版本的Bottleneck ====================
class Bottleneck_Double_RIMSC_KW(nn.Module):
    """
    Bottleneck_Double_RIMSC_KW: 双RIMSCConv_KW瓶颈结构
    两个卷积都使用RIMSCConv_KW进行多尺度动态特征提取

    设计特点:
    1. 第一个RIMSCConv_KW进行通道压缩
    2. 第二个RIMSCConv_KW进行特征提取
    3. 结合了RIMSCConv_KW的多尺度动态感知优势
    """

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 shortcut: bool = True,
                 groups: int = 1,
                 expansion: float = 0.5,
                 warehouse_size: int = 4,
                 rimsc_reduction_ratio: int = 4):
        """
        参数:
            in_channels: 输入通道数
            out_channels: 输出通道数
            shortcut: 是否使用残差连接
            groups: 分组卷积组数
            expansion: 扩张比例
            warehouse_size: RIMSCConv_KW的核仓库大小
            rimsc_reduction_ratio: RIMSCConv_KW的通道压缩比例
        """
        super().__init__()

        # 计算隐藏层通道数
        hidden_channels = max(int(out_channels * expansion), 1)
        self.shortcut = shortcut and in_channels == out_channels

        # 第一个RIMSCConv_KW: 进行通道压缩
        self.conv1_rimsc = RIMSCConv_KW(
            in_channels=in_channels,
            out_channels=hidden_channels,
            reduction_ratio=rimsc_reduction_ratio,
            warehouse_size=warehouse_size,
            use_bn=True,
            activation="silu"
        )

        # 第二个RIMSCConv_KW: 进行特征提取
        self.conv2_rimsc = RIMSCConv_KW(
            in_channels=hidden_channels,
            out_channels=out_channels,
            reduction_ratio=rimsc_reduction_ratio,
            warehouse_size=warehouse_size,
            use_bn=True,
            activation="silu"
        )

        # 如果使用残差连接但通道数不匹配，需要1x1卷积调整
        if self.shortcut and in_channels != out_channels:
            self.shortcut_conv = nn.Conv2d(in_channels, out_channels, 1, 1, bias=False)
            self.shortcut_bn = nn.BatchNorm2d(out_channels)
        else:
            self.shortcut_conv = None

        # 模块信息
        self.module_info = {
            "name": "Bottleneck_Double_RIMSC_KW",
            "in_channels": in_channels,
            "out_channels": out_channels,
            "hidden_channels": hidden_channels,
            "expansion": expansion,
            "warehouse_size": warehouse_size,
            "rimsc_reduction_ratio": rimsc_reduction_ratio
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        流程:
        1. 通过第一个RIMSCConv_KW进行通道压缩
        2. 通过第二个RIMSCConv_KW进行特征提取
        3. 残差连接（如果启用）
        """
        identity = x

        # 主路径
        out = self.conv1_rimsc(x)
        out = self.conv2_rimsc(out)

        # 残差连接
        if self.shortcut:
            if self.shortcut_conv is not None:
                identity = self.shortcut_conv(identity)
                identity = self.shortcut_bn(identity)
            return out + identity

        return out


# ==================== 混合版本Bottleneck ====================
class Bottleneck_Hybrid_KW(nn.Module):
    """
    Bottleneck_Hybrid_KW: 混合版本瓶颈结构
    结合了Conv_KW的注意力机制和RIMSCConv_KW的多尺度动态特征提取

    设计特点:
    1. 第一个卷积可选择使用Conv_KW或RIMSCConv_KW
    2. 第二个卷积可选择使用Conv_KW或RIMSCConv_KW
    3. 可灵活配置不同的卷积组合
    """

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 shortcut: bool = True,
                 groups: int = 1,
                 expansion: float = 0.5,
                 first_conv_type: str = "KW",  # "KW" 或 "RIMSC_KW"
                 second_conv_type: str = "RIMSC_KW",  # "KW" 或 "RIMSC_KW"
                 warehouse_size: int = 4,
                 reduction: int = 4,
                 rimsc_reduction_ratio: int = 4):
        """
        参数:
            in_channels: 输入通道数
            out_channels: 输出通道数
            shortcut: 是否使用残差连接
            groups: 分组卷积组数
            expansion: 扩张比例
            first_conv_type: 第一个卷积类型 ("KW" 或 "RIMSC_KW")
            second_conv_type: 第二个卷积类型 ("KW" 或 "RIMSC_KW")
            warehouse_size: Conv_KW/RIMSCConv_KW的核仓库大小
            reduction: Conv_KW的降维比例
            rimsc_reduction_ratio: RIMSCConv_KW的通道压缩比例
        """
        super().__init__()

        # 计算隐藏层通道数
        hidden_channels = max(int(out_channels * expansion), 1)
        self.shortcut = shortcut and in_channels == out_channels

        # 第一个卷积
        if first_conv_type == "KW":
            self.conv1 = Conv_KW(
                in_channels=in_channels,
                out_channels=hidden_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                groups=1,
                warehouse_size=warehouse_size,
                reduction=reduction
            )
            # Conv_KW没有内置BN和激活函数，需要额外添加
            self.bn1 = nn.BatchNorm2d(hidden_channels)
            self.act1 = nn.SiLU(inplace=True)
            self.has_bn_act1 = True
        else:  # RIMSC_KW
            self.conv1 = RIMSCConv_KW(
                in_channels=in_channels,
                out_channels=hidden_channels,
                reduction_ratio=rimsc_reduction_ratio,
                warehouse_size=warehouse_size,
                use_bn=True,
                activation="silu"
            )
            # RIMSCConv_KW内部已经有BN和激活函数
            self.bn1 = nn.Identity()
            self.act1 = nn.Identity()
            self.has_bn_act1 = False

        # 第二个卷积
        if second_conv_type == "KW":
            self.conv2 = Conv_KW(
                in_channels=hidden_channels,
                out_channels=out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                groups=groups,
                warehouse_size=warehouse_size,
                reduction=reduction
            )
            self.bn2 = nn.BatchNorm2d(out_channels)
            self.act2 = nn.SiLU(inplace=True)
            self.has_bn_act2 = True
        else:  # RIMSC_KW
            self.conv2 = RIMSCConv_KW(
                in_channels=hidden_channels,
                out_channels=out_channels,
                reduction_ratio=rimsc_reduction_ratio,
                warehouse_size=warehouse_size,
                use_bn=True,
                activation="silu"
            )
            self.bn2 = nn.Identity()
            self.act2 = nn.Identity()
            self.has_bn_act2 = False

        # 如果使用残差连接但通道数不匹配，需要1x1卷积调整
        if self.shortcut and in_channels != out_channels:
            self.shortcut_conv = nn.Conv2d(in_channels, out_channels, 1, 1, bias=False)
            self.shortcut_bn = nn.BatchNorm2d(out_channels)
        else:
            self.shortcut_conv = None

        # 模块信息
        self.module_info = {
            "name": "Bottleneck_Hybrid_KW",
            "in_channels": in_channels,
            "out_channels": out_channels,
            "hidden_channels": hidden_channels,
            "expansion": expansion,
            "first_conv_type": first_conv_type,
            "second_conv_type": second_conv_type,
            "warehouse_size": warehouse_size,
            "rimsc_reduction_ratio": rimsc_reduction_ratio
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        流程:
        1. 通过第一个卷积
        2. 通过第二个卷积
        3. 残差连接（如果启用）
        """
        identity = x

        # 主路径
        out = self.conv1(x)
        if self.has_bn_act1:
            out = self.bn1(out)
            out = self.act1(out)

        out = self.conv2(out)
        if self.has_bn_act2:
            out = self.bn2(out)
            out = self.act2(out)

        # 残差连接
        if self.shortcut:
            if self.shortcut_conv is not None:
                identity = self.shortcut_conv(identity)
                identity = self.shortcut_bn(identity)
            return out + identity

        return out


# ==================== C3k2_RIMSC_KW ====================
class C3k2_RIMSC_KW(nn.Module):
    """
    C3k2_RIMSC_KW: 融合RIMSCConv_KW多尺度动态卷积的增强版C3k2_KW
    YOLO兼容版 - 修复参数传递问题
    """

    def __init__(
            self,
            c1,
            c2,
            n=1,
            shortcut=True,
            g=1,
            e=0.5,
            **kwargs
    ):
        """
        与YOLO完全兼容的构造函数
        注意：YOLO的parse_model将所有参数都作为字符串传递
        """
        super().__init__()

        # ========== 参数调试 ==========
        print(f"=== C3k2_RIMSC_KW参数调试 ===")
        print(f"原始参数: c1={c1}, c2={c2}, n={n}, shortcut={shortcut}, g={g}, e={e}")
        print(f"kwargs: {kwargs}")

        # ========== 参数解析 ==========
        # YOLO会将所有参数转为字符串，需要正确解析

        # 保存原始参数用于调试
        original_params = {
            'c1': c1, 'c2': c2, 'n': n,
            'shortcut': shortcut, 'g': g, 'e': e
        }

        # 基础参数 - 强制类型转换
        self.c1 = int(c1) if not isinstance(c1, int) else c1
        self.c2 = int(c2) if not isinstance(c2, int) else c2
        self.n = int(n) if not isinstance(n, int) else n

        # 处理布尔值
        if isinstance(shortcut, str):
            self.shortcut = shortcut.lower() in ['true', '1', 'yes', 't', 'y']
        else:
            self.shortcut = bool(int(shortcut)) if not isinstance(shortcut, bool) else shortcut

        # 处理组数
        if isinstance(g, str):
            self.g = int(g)
        else:
            self.g = int(g) if not isinstance(g, int) else g

        # 处理扩张比例
        if isinstance(e, str):
            self.e = float(e)
        else:
            self.e = float(e) if not isinstance(e, float) else e

        # ========== 参数验证 ==========
        # 确保重复次数至少为1
        self.n = max(1, self.n)

        # 确保组数至少为1
        self.g = max(1, self.g)

        # 确保扩张比例合理
        self.e = max(0.125, min(1.0, self.e))

        # ========== 动态卷积参数 ==========
        # 从kwargs中获取或使用默认值
        self.warehouse_size = int(kwargs.get('warehouse_size', 4))
        self.reduction = int(kwargs.get('reduction', 4))
        self.rimsc_reduction_ratio = int(kwargs.get('rimsc_reduction_ratio', 4))
        self.use_original_rimsc = bool(kwargs.get('use_original_rimsc', False))

        # 计算隐藏通道 - 确保至少为1
        hidden_channels = max(1, int(self.c2 * self.e))

        # 确保隐藏通道不超过输入通道
        hidden_channels = min(hidden_channels, self.c1)

        # ========== 打印调试信息 ==========
        print(f"[C3k2_RIMSC_KW初始化]")
        print(f"  输入通道: {self.c1}")
        print(f"  输出通道: {self.c2}")
        print(f"  重复次数: {self.n}")
        print(f"  隐藏通道: {hidden_channels}")
        print(f"  shortcut: {self.shortcut}")
        print(f"  groups: {self.g}")
        print(f"  扩张比例: {self.e}")
        print(f"  核仓库大小: {self.warehouse_size}")

        # ========== 构建模块 ==========

        # 1. 第一个分支 - 使用Conv_KW
        self.cv1 = nn.Sequential(
            Conv_KW(
                in_channels=self.c1,
                out_channels=hidden_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                warehouse_size=self.warehouse_size,
                reduction=self.reduction
            ),
            nn.BatchNorm2d(hidden_channels),
            nn.SiLU(inplace=True)
        )

        # 2. 第二个分支 - Bottleneck_RIMSC_KW堆叠
        if self.n > 0:
            self.m = nn.Sequential(*[
                Bottleneck_RIMSC_KW(
                    in_channels=hidden_channels,
                    out_channels=hidden_channels,
                    shortcut=self.shortcut,
                    groups=self.g,
                    expansion=self.e,
                    warehouse_size=self.warehouse_size,
                    reduction=self.reduction,
                    rimsc_reduction_ratio=self.rimsc_reduction_ratio,
                    use_original_rimsc=self.use_original_rimsc
                ) for _ in range(self.n)
            ])
        else:
            # 如果n=0，使用恒等映射
            self.m = nn.Identity()

        # 3. 输出卷积
        self.cv3 = nn.Sequential(
            Conv_KW(
                in_channels=hidden_channels * 2,  # 两个分支拼接
                out_channels=self.c2,
                kernel_size=1,
                stride=1,
                padding=0,
                warehouse_size=self.warehouse_size,
                reduction=self.reduction
            ),
            nn.BatchNorm2d(self.c2),
            nn.SiLU(inplace=True)
        )

        # 存储模块信息
        self.module_info = {
            "name": "C3k2_RIMSC_KW",
            "in_channels": self.c1,
            "out_channels": self.c2,
            "num_blocks": self.n,
            "hidden_channels": hidden_channels,
            "expansion": self.e,
            "warehouse_size": self.warehouse_size
        }

    def forward(self, x):
        """
        标准C3前向传播
        """
        # 分支1: 经过cv1
        y1 = self.cv1(x)

        # 分支2: 经过m (bottleneck堆叠)
        y2 = self.m(y1)

        # 拼接两个分支
        y = torch.cat([y1, y2], dim=1)

        # 输出卷积
        return self.cv3(y)
