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
    Accelerated Conv_KW
    - Attention cache (per-forward)
    - Single einsum path
    - Grouped conv fusion
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        padding=None,
        dilation=1,
        groups=1,
        bias=True,
        warehouse_size=4,
        reduction=4,
        temperature=1.0,
        use_bn_in_attention=False,
    ):
        super().__init__()

        if padding is None:
            padding = kernel_size // 2

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.warehouse_size = warehouse_size
        self.temperature = temperature

        assert in_channels % groups == 0
        assert out_channels % groups == 0

        # -------- Kernel Warehouse --------
        self.weight_warehouse = nn.Parameter(
            torch.empty(
                warehouse_size,
                out_channels,
                in_channels // groups,
                kernel_size,
                kernel_size,
            )
        )

        if bias:
            self.bias_warehouse = nn.Parameter(
                torch.empty(warehouse_size, out_channels)
            )
        else:
            self.register_parameter("bias_warehouse", None)

        # -------- Attention --------
        reduced = max(1, in_channels // reduction)
        self.fc1 = nn.Linear(in_channels, reduced)
        self.fc2 = nn.Linear(reduced, warehouse_size)
        self.bn = nn.BatchNorm1d(reduced) if use_bn_in_attention else None

        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight_warehouse, a=math.sqrt(5))
        nn.init.normal_(self.fc1.weight, 0, 0.01)
        nn.init.normal_(self.fc2.weight, 0, 0.01)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)

        if self.bias_warehouse is not None:
            fan_in = (
                self.in_channels // self.groups
                * self.kernel_size
                * self.kernel_size
            )
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias_warehouse, -bound, bound)

    # -------- Attention (cached) --------
    def _get_alpha(self, x):
        if hasattr(x, "_kw_alpha"):
            return x._kw_alpha

        z = F.adaptive_avg_pool2d(x, 1).flatten(1)
        a = self.fc1(z)
        if self.bn is not None:
            a = self.bn(a)
        a = self.fc2(a)
        a = F.softmax(a / self.temperature, dim=-1)

        x._kw_alpha = a
        return a

    def forward(self, x):
        B, C, H, W = x.shape
        alpha = self._get_alpha(x)  # [B, N]

        # -------- Dynamic weights --------
        # [B, Cout, Cin/g, K, K]
        weight = torch.einsum(
            "bn,nocij->bocij", alpha, self.weight_warehouse
        )

        weight = weight.reshape(
            B * self.out_channels,
            self.in_channels // self.groups,
            self.kernel_size,
            self.kernel_size,
        )

        if self.bias_warehouse is not None:
            bias = torch.einsum("bn,nc->bc", alpha, self.bias_warehouse).reshape(-1)
        else:
            bias = None

        x = x.reshape(1, B * C, H, W)

        out = F.conv2d(
            x,
            weight,
            bias=bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=B * self.groups,
        )

        return out.reshape(B, self.out_channels, out.shape[-2], out.shape[-1])

# ==================== RIMSCConv_KW 模块 ====================
class RIMSCConv_KW(nn.Module):
    """
    Accelerated RIMSCConv_KW
    - Shared attention
    - Optional 17x17 warmup skip
    """

    def __init__(
        self,
        in_channels,
        out_channels=None,
        reduction_ratio=4,
        warehouse_size=4,
        use_bn=True,
        activation="silu",
        warmup_epochs=0,  # <<< 新增
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels or in_channels
        self.warmup_epochs = warmup_epochs
        self.current_epoch = 0

        c_mid = max(1, in_channels // reduction_ratio)

        act = nn.SiLU if activation == "silu" else nn.ReLU

        # ---- channel compress ----
        self.compress = nn.Sequential(
            Conv_KW(
                in_channels,
                c_mid,
                kernel_size=1,
                padding=0,
                warehouse_size=warehouse_size,
            ),
            nn.BatchNorm2d(c_mid) if use_bn else nn.Identity(),
            act(inplace=True),
        )

        # ---- multiscale ----
        self.dw5 = self._dw_block(c_mid, 5, warehouse_size, act, use_bn)
        self.dw9 = self._dw_block(c_mid, 9, warehouse_size, act, use_bn)
        self.dw17 = self._dw_block(c_mid, 17, warehouse_size, act, use_bn)

        self.fuse = nn.Sequential(
            Conv_KW(
                c_mid * 3,
                self.out_channels,
                kernel_size=1,
                padding=0,
                warehouse_size=warehouse_size,
            ),
            nn.BatchNorm2d(self.out_channels) if use_bn else nn.Identity(),
            act(inplace=True),
        )

    def _dw_block(self, c, k, ws, act, use_bn):
        return nn.Sequential(
            Conv_KW(
                c,
                c,
                kernel_size=k,
                padding=k // 2,
                groups=c,
                warehouse_size=ws,
            ),
            nn.BatchNorm2d(c) if use_bn else nn.Identity(),
            act(inplace=True),
            Conv_KW(c, c, kernel_size=1, padding=0, warehouse_size=ws),
            nn.BatchNorm2d(c) if use_bn else nn.Identity(),
            act(inplace=True),
        )

    def forward(self, x):
        x = self.compress(x)

        f5 = self.dw5(x)
        f9 = self.dw9(x)

        if self.training and self.current_epoch < self.warmup_epochs:
            f17 = torch.zeros_like(f5)
        else:
            f17 = self.dw17(x)

        out = torch.cat([f5, f9, f17], dim=1)
        return self.fuse(out)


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
    Accelerated C3k2_RIMSC_KW
    - Attention cache shared across entire C3 block
    - Lightweight bottleneck loop
    - Fully YOLOv11 compatible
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
        super().__init__()

        # -------- 参数解析（YOLO parse_model 兼容）--------
        self.c1 = int(c1)
        self.c2 = int(c2)
        self.n = max(1, int(n))
        self.g = max(1, int(g))
        self.e = float(e)

        if isinstance(shortcut, str):
            self.shortcut = shortcut.lower() in ("true", "1", "yes", "y")
        else:
            self.shortcut = bool(shortcut)

        # -------- 动态卷积参数 --------
        self.warehouse_size = int(kwargs.get("warehouse_size", 4))
        self.reduction = int(kwargs.get("reduction", 4))
        self.rimsc_reduction_ratio = int(kwargs.get("rimsc_reduction_ratio", 4))
        self.warmup_epochs = int(kwargs.get("warmup_epochs", 0))

        # -------- hidden channels --------
        hidden = max(1, int(self.c2 * self.e))
        hidden = min(hidden, self.c1)

        # -------- branch 1 --------
        self.cv1 = nn.Sequential(
            Conv_KW(
                self.c1,
                hidden,
                kernel_size=1,
                padding=0,
                warehouse_size=self.warehouse_size,
                reduction=self.reduction,
            ),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
        )

        # -------- bottlenecks --------
        self.m = nn.ModuleList(
            [
                Bottleneck_RIMSC_KW(
                    in_channels=hidden,
                    out_channels=hidden,
                    shortcut=self.shortcut,
                    groups=self.g,
                    expansion=1.0,  # ❗C3 内部保持通道
                    warehouse_size=self.warehouse_size,
                    reduction=self.reduction,
                    rimsc_reduction_ratio=self.rimsc_reduction_ratio,
                )
                for _ in range(self.n)
            ]
        )

        # -------- branch 2 fuse --------
        self.cv3 = nn.Sequential(
            Conv_KW(
                hidden * 2,
                self.c2,
                kernel_size=1,
                padding=0,
                warehouse_size=self.warehouse_size,
                reduction=self.reduction,
            ),
            nn.BatchNorm2d(self.c2),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        """
        Forward with shared attention cache
        """
        # ⚠️ 清空旧 cache（只影响本 forward）
        if hasattr(x, "_kw_alpha"):
            delattr(x, "_kw_alpha")

        y1 = self.cv1(x)
        y2 = y1

        # 透传 epoch（用于 RIMSCConv_KW warmup）
        for block in self.m:
            if hasattr(block.cv2, "current_epoch"):
                block.cv2.current_epoch = getattr(self, "current_epoch", 0)
            y2 = block(y2)

        # concat
        out = torch.cat((y1, y2), dim=1)
        return self.cv3(out)
