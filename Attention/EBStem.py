import torch
import torch.nn as nn
import torch.nn.functional as F


class EBStem(nn.Module):
    """
    Edge Boost Stem (EBStem) module - COMPLETE REPRODUCTION from paper
    According to CAFE-YOLO paper pages 5-6
    """

    def __init__(self, in_channels=3, out_channels=64):
        super(EBStem, self).__init__()

        # STAGE 1: Initial downsampling with 3x3 convolution
        # Paper: "first, it performs downsampling with a 3×3 convolutional kernel"
        self.downsample_conv = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=3, stride=2, padding=1, bias=False
        )

        # Batch Normalization after downsampling (implied in YOLO architecture)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU()  # YOLOv11 uses SiLU activation

        # STAGE 2: Dual-path feature extraction
        # Path 1: Edge feature branch with Scharr operator
        # Paper: "edge-enhanced convolution with the Scharr operator"
        self.scharr_x = nn.Conv2d(
            out_channels, out_channels,
            kernel_size=3, padding=1, groups=out_channels, bias=False
        )
        self.scharr_y = nn.Conv2d(
            out_channels, out_channels,
            kernel_size=3, padding=1, groups=out_channels, bias=False
        )

        # Initialize Scharr kernels as FIXED (non-trainable)
        self._init_scharr_kernels()

        # Path 2: Global feature branch
        # Paper: "zero padding to preserve boundary information, followed by max pooling"
        self.zero_pad = nn.ZeroPad2d((0, 1, 0, 1))  # Zero pad right and bottom by 1
        self.max_pool = nn.MaxPool2d(kernel_size=3, stride=1, padding=0)

        # STAGE 3: Post-processing convolutions
        # Paper: "passed through 3×3 and 1×1 convolutional layers"
        self.conv_3x3 = nn.Conv2d(
            out_channels * 3, out_channels,  # *3 because: [edge_x, edge_y, global]
            kernel_size=3, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.conv_1x1 = nn.Conv2d(
            out_channels, out_channels,
            kernel_size=1, bias=False
        )
        self.bn3 = nn.BatchNorm2d(out_channels)

    def _init_scharr_kernels(self):
        """Initialize fixed Scharr operator kernels"""
        # Scharr horizontal kernel (Gx)
        scharr_x_kernel = torch.tensor([
            [-3, 0, +3],
            [-10, 0, +10],
            [-3, 0, +3]
        ], dtype=torch.float32).reshape(1, 1, 3, 3)

        # Scharr vertical kernel (Gy)
        scharr_y_kernel = torch.tensor([
            [-3, -10, -3],
            [0, 0, 0],
            [+3, +10, +3]
        ], dtype=torch.float32).reshape(1, 1, 3, 3)

        # Expand for all channels (depthwise convolution)
        scharr_x_kernel = scharr_x_kernel.repeat(self.scharr_x.out_channels, 1, 1, 1)
        scharr_y_kernel = scharr_y_kernel.repeat(self.scharr_y.out_channels, 1, 1, 1)

        # Set as fixed parameters (requires_grad=False)
        self.scharr_x.weight = nn.Parameter(scharr_x_kernel, requires_grad=False)
        self.scharr_y.weight = nn.Parameter(scharr_y_kernel, requires_grad=False)

    def forward(self, x):
        """
        Forward pass of EBStem module
        Input: x (B, C_in, H, W)
        Output: (B, C_out, H/2, W/2)
        """
        # STAGE 1: Initial downsampling
        x = self.downsample_conv(x)  # (B, C_out, H/2, W/2)
        x = self.bn1(x)
        x = self.act(x)

        # Save input for skip connection if needed
        identity = x

        # STAGE 2: Dual-path processing
        # Path 1: Edge feature branch
        edge_x = self.scharr_x(x)  # Horizontal edges
        edge_y = self.scharr_y(x)  # Vertical edges

        # Path 2: Global feature branch
        # Paper: "zero padding to preserve boundary information"
        global_feat = self.zero_pad(x)
        # Paper: "followed by max pooling to retain local extrema"
        global_feat = self.max_pool(global_feat)

        # STAGE 3: Concatenation and post-processing
        # Paper: "The outputs from both branches are then concatenated"
        concat_features = torch.cat([edge_x, edge_y, global_feat], dim=1)

        # Paper: "passed through 3×3 and 1×1 convolutional layers"
        out = self.conv_3x3(concat_features)
        out = self.bn2(out)
        out = self.act(out)

        out = self.conv_1x1(out)
        out = self.bn3(out)

        # Add skip connection (common in YOLO architectures)
        out = out + identity
        out = self.act(out)

        return out


# 测试模块功能
def test_ebstem():
    print("=== Testing EBStem Module (Complete Reproduction) ===")

    # 创建测试输入：batch_size=2, RGB通道=3, 图像大小=640x640
    # 这与论文中图像大小一致
    test_input = torch.randn(2, 3, 640, 640)
    print(f"输入形状: {test_input.shape}")

    # 初始化EBStem模块
    # 论文中使用的通道数通常是64（YOLO骨干网的第一层）
    ebstem = EBStem(in_channels=3, out_channels=64)

    # 前向传播
    with torch.no_grad():
        output = ebstem(test_input)

    print(f"输出形状: {output.shape}")
    print(f"下采样因子: {640 / output.shape[-1]} (应为2)")

    # 计算参数数量
    total_params = sum(p.numel() for p in ebstem.parameters())
    trainable_params = sum(p.numel() for p in ebstem.parameters() if p.requires_grad)

    print(f"\n参数统计:")
    print(f"总参数: {total_params:,}")
    print(f"可训练参数: {trainable_params:,}")
    print(f"固定参数(Scharr): {total_params - trainable_params:,}")

    # 验证Scharr核是否正确
    print(f"\nScharr核验证:")
    print(f"水平核形状: {ebstem.scharr_x.weight.shape}")
    print(f"垂直核形状: {ebstem.scharr_y.weight.shape}")
    print(f"Scharr核是否可训练: {ebstem.scharr_x.weight.requires_grad}")

    # 验证零填充操作
    print(f"\n零填充验证:")
    print(f"零填充模式: padding (0, 1, 0, 1) = (left, right, top, bottom)")

    return ebstem, output


if __name__ == "__main__":
    model, output = test_ebstem()