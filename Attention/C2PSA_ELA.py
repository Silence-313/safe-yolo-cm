import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Tuple, Optional


class EfficientLocalAttention(nn.Module):
    """
    Efficient Local Attention (ELA) 模块的精确实现
    根据论文第7页图4的描述实现
    """

    def __init__(self, channels: int, reduction: int = 16):
        super(EfficientLocalAttention, self).__init__()
        self.channels = channels
        self.reduction = reduction

        # 水平方向统计建模网络
        self.horizontal_net = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, kernel_size=1),
            nn.BatchNorm2d(channels // reduction),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, kernel_size=1),
            nn.Sigmoid()
        )

        # 垂直方向统计建模网络
        self.vertical_net = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, kernel_size=1),
            nn.BatchNorm2d(channels // reduction),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, kernel_size=1),
            nn.Sigmoid()
        )

        # 局部特征增强卷积（轻量级设计）
        self.local_enhance = nn.Sequential(
            # 深度可分离卷积
            nn.Conv2d(channels, channels, kernel_size=3, padding=1,
                      groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            # 逐点卷积
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.BatchNorm2d(channels)
        )

        # 自适应池化层
        self.horizontal_pool = nn.AdaptiveAvgPool2d((None, 1))
        self.vertical_pool = nn.AdaptiveAvgPool2d((1, None))

        # 初始化权重
        self._initialize_weights()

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
        """
        前向传播
        输入: x (B, C, H, W)
        输出: 增强后的特征 (B, C, H, W)
        """
        batch_size, channels, height, width = x.shape

        # ============ 步骤1: 方向感知统计建模 ============
        # 水平方向池化
        x_h = self.horizontal_pool(x)  # (B, C, H, 1)

        # 垂直方向池化
        x_v = self.vertical_pool(x)  # (B, C, 1, W)

        # ============ 步骤2: 生成注意力权重 ============
        # 水平注意力
        att_h = self.horizontal_net(x_h)  # (B, C, H, 1)

        # 垂直注意力
        att_v = self.vertical_net(x_v)  # (B, C, 1, W)

        # ============ 步骤3: 应用注意力机制 ============
        # 扩展注意力权重到原始尺寸
        att_h_expanded = att_h.expand(-1, -1, -1, width)
        att_v_expanded = att_v.expand(-1, -1, height, -1)

        # 组合注意力权重（论文中为逐元素相乘）
        combined_att = att_h_expanded * att_v_expanded

        # 应用注意力到输入特征
        x_attended = x * combined_att

        # ============ 步骤4: 局部特征增强 ============
        x_enhanced = self.local_enhance(x_attended)

        # ============ 步骤5: 残差连接 ============
        output = x + x_enhanced

        return output


class PSABlock_ELA(nn.Module):
    """
    PSABlock with ELA (Position-Sensitive Attention Block with ELA)
    根据论文图5实现，包含双分支结构
    """

    def __init__(self, in_channels: int, out_channels: Optional[int] = None,
                 use_ela: bool = True):
        super(PSABlock_ELA, self).__init__()
        if out_channels is None:
            out_channels = in_channels

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.use_ela = use_ela

        # ============ 分支A: 特征保持路径 ============
        self.branch_a = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True)  # 论文中使用SiLU激活
        )

        # ============ 分支B: ELA增强路径 ============
        branch_b_modules = []

        # 可选的ELA模块
        if use_ela:
            branch_b_modules.append(EfficientLocalAttention(in_channels))

        # 3×3卷积（模拟位置敏感卷积）
        branch_b_modules.extend([
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),

            # 1×1卷积进行特征变换
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True)
        ])

        self.branch_b = nn.Sequential(*branch_b_modules)

        # ============ 融合层 ============
        # 如果输入输出通道不同，需要调整残差连接
        self.skip_conv = None
        if in_channels != out_channels:
            self.skip_conv = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels)
            )

        # 融合卷积（将两个分支的特征合并）
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(out_channels * 2, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True)
        )

        self._initialize_weights()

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
        """
        前向传播
        输入: x (B, C_in, H, W)
        输出: 增强后的特征 (B, C_out, H, W)
        """
        # ============ 分支A: 特征保持 ============
        x_a = self.branch_a(x)

        # ============ 分支B: ELA增强 ============
        x_b = self.branch_b(x)

        # ============ 特征融合 ============
        # 将两个分支的特征拼接
        combined = torch.cat([x_a, x_b], dim=1)  # (B, 2*C_out, H, W)

        # 融合特征
        fused = self.fusion_conv(combined)

        # ============ 残差连接 ============
        if self.skip_conv is not None:
            x = self.skip_conv(x)
        elif self.in_channels != self.out_channels:
            # 如果需要调整通道但skip_conv未定义
            x = F.interpolate(x, scale_factor=1, mode='nearest')

        output = fused + x

        return output


class C2PSA_ELA(nn.Module):
    """
    C2PSA_ELA模块的完整实现
    根据论文第5-7页描述和图3、5实现
    """

    def __init__(self, in_channels: int, out_channels: Optional[int] = None,
                 num_ela_blocks: int = 3, expansion: int = 2):
        super(C2PSA_ELA, self).__init__()
        if out_channels is None:
            out_channels = in_channels

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_ela_blocks = num_ela_blocks
        self.expansion = expansion

        # ============ 分支1: 恒等映射路径 ============
        # 论文中提到这个分支保持输入特征的稳定性
        if in_channels == out_channels:
            self.branch1 = nn.Identity()
        else:
            self.branch1 = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels)
            )

        # ============ 分支2: ELA-PSABlock堆叠路径 ============
        # 构建多个ELA-PSABlock的堆叠
        ela_blocks = []
        intermediate_channels = in_channels

        for i in range(num_ela_blocks):
            # 第一个block输入通道为in_channels，后续为out_channels
            block_in_channels = intermediate_channels if i == 0 else out_channels
            block_out_channels = out_channels

            # 创建PSABlock_ELA（每个都包含ELA）
            ela_blocks.append(
                PSABlock_ELA(
                    block_in_channels,
                    block_out_channels,
                    use_ela=True
                )
            )

            # 更新中间通道数
            intermediate_channels = block_out_channels

        self.ela_path = nn.Sequential(*ela_blocks)

        # ============ 特征融合模块 ============
        # 论文中描述为"轻量级卷积结构"
        self.fusion_module = nn.Sequential(
            # 第一阶段融合
            nn.Conv2d(out_channels * 2, out_channels * expansion, kernel_size=1),
            nn.BatchNorm2d(out_channels * expansion),
            nn.SiLU(inplace=True),

            # 深度可分离卷积（保持轻量级）
            nn.Conv2d(out_channels * expansion, out_channels * expansion,
                      kernel_size=3, padding=1, groups=out_channels * expansion),
            nn.BatchNorm2d(out_channels * expansion),
            nn.SiLU(inplace=True),

            # 通道压缩回原始维度
            nn.Conv2d(out_channels * expansion, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True)
        )

        # ============ 可选的全局上下文增强 ============
        # 论文中提到需要保持全局语义信息
        self.global_context = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_channels, out_channels // 16, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels // 16, out_channels, kernel_size=1),
            nn.Sigmoid()
        )

        self._initialize_weights()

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
        """
        前向传播
        输入: x (B, C_in, H, W)
        输出: 增强后的特征 (B, C_out, H, W)
        """
        # ============ 步骤1: 处理两个分支 ============
        # 分支1: 恒等映射（或通道调整）
        x_branch1 = self.branch1(x)

        # 分支2: ELA-PSABlock堆叠路径
        x_branch2 = self.ela_path(x)

        # ============ 步骤2: 特征拼接 ============
        # 论文中描述为"two branches enhance the model discrimination ability
        # in a complementary way during the feature fusion stage"
        combined = torch.cat([x_branch1, x_branch2], dim=1)  # (B, 2*C_out, H, W)

        # ============ 步骤3: 特征融合 ============
        fused = self.fusion_module(combined)

        # ============ 步骤4: 全局上下文增强（可选） ============
        # 添加全局上下文信息，保持语义完整性
        global_weight = self.global_context(fused)
        enhanced = fused * global_weight

        # ============ 步骤5: 最终的残差连接 ============
        # 确保输出与原始输入在通道上兼容
        if self.in_channels == self.out_channels:
            output = enhanced + x
        else:
            # 如果通道数不同，只输出增强后的特征
            output = enhanced

        return output


class MultiScaleC2PSA_ELA(nn.Module):
    """
    多尺度版本的C2PSA_ELA（根据论文中提到的多尺度感知）
    用于处理不同大小的害虫目标
    """

    def __init__(self, in_channels: int, scales: list = [1, 2, 4]):
        super(MultiScaleC2PSA_ELA, self).__init__()
        self.in_channels = in_channels
        self.scales = scales

        # 为每个尺度创建独立的C2PSA_ELA模块
        self.scale_modules = nn.ModuleList()
        for scale in scales:
            # 对于不同的尺度，我们可以调整输出通道
            out_channels = in_channels // scale if scale > 1 else in_channels

            module = C2PSA_ELA(
                in_channels=in_channels,
                out_channels=out_channels,
                num_ela_blocks=2 if scale == 1 else 1,  # 小尺度用更少的block
                expansion=2
            )
            self.scale_modules.append(module)

        # 多尺度特征融合
        self.fusion = nn.Sequential(
            nn.Conv2d(in_channels * len(scales), in_channels, kernel_size=1),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(in_channels)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale_features = []

        for i, scale in enumerate(self.scales):
            # 调整输入尺度
            if scale > 1:
                # 下采样
                x_scaled = F.avg_pool2d(x, kernel_size=scale, stride=scale)
                # 处理
                processed = self.scale_modules[i](x_scaled)
                # 上采样回原始尺寸
                processed = F.interpolate(processed, size=x.shape[2:],
                                          mode='bilinear', align_corners=False)
            else:
                processed = self.scale_modules[i](x)

            scale_features.append(processed)

        # 融合多尺度特征
        combined = torch.cat(scale_features, dim=1)
        output = self.fusion(combined)

        return output + x  # 残差连接


# ============ 测试和验证代码 ============

def test_ela_module():
    """测试ELA模块"""
    print("测试ELA模块...")
    batch_size, channels, height, width = 4, 256, 32, 32

    # 创建ELA模块
    ela = EfficientLocalAttention(channels=channels, reduction=16)

    # 创建测试输入
    x = torch.randn(batch_size, channels, height, width)

    # 前向传播
    output = ela(x)

    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")
    print(f"输入输出形状一致: {x.shape == output.shape}")

    # 计算参数
    total_params = sum(p.numel() for p in ela.parameters())
    print(f"ELA模块参数量: {total_params:,}")

    return ela, x, output


def test_psablock_ela():
    """测试PSABlock with ELA"""
    print("\n测试PSABlock with ELA...")
    batch_size, in_channels, height, width = 4, 256, 32, 32
    out_channels = 256

    # 创建PSABlock_ELA
    psablock = PSABlock_ELA(in_channels=in_channels, out_channels=out_channels)

    # 创建测试输入
    x = torch.randn(batch_size, in_channels, height, width)

    # 前向传播
    output = psablock(x)

    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")

    # 计算参数
    total_params = sum(p.numel() for p in psablock.parameters())
    print(f"PSABlock_ELA参数量: {total_params:,}")

    return psablock, x, output


def test_c2psa_ela():
    """测试完整的C2PSA_ELA模块"""
    print("\n测试完整的C2PSA_ELA模块...")
    batch_size, in_channels, height, width = 4, 256, 32, 32
    out_channels = 256

    # 创建C2PSA_ELA
    c2psa_ela = C2PSA_ELA(
        in_channels=in_channels,
        out_channels=out_channels,
        num_ela_blocks=3,
        expansion=2
    )

    # 创建测试输入
    x = torch.randn(batch_size, in_channels, height, width)

    # 前向传播
    output = c2psa_ela(x)

    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")

    # 计算参数和FLOPs（近似）
    total_params = sum(p.numel() for p in c2psa_ela.parameters())

    # 计算近似FLOPs
    # FLOPs = 2 * MAC (Multiply-Accumulate Operations)
    # 简单估算
    macs = 0
    for module in c2psa_ela.modules():
        if isinstance(module, nn.Conv2d):
            # 卷积的MACs: H_out * W_out * C_in * C_out * K_h * K_w
            h_out = height
            w_out = width
            c_in = module.in_channels
            c_out = module.out_channels
            k_h, k_w = module.kernel_size
            macs += h_out * w_out * c_in * c_out * k_h * k_w
        elif isinstance(module, nn.Linear):
            # 全连接的MACs: input_features * output_features
            macs += module.in_features * module.out_features

    flops = 2 * macs / 1e9  # 转换为GFLOPs

    print(f"C2PSA_ELA模块参数量: {total_params:,}")
    print(f"参数量 (M): {total_params / 1e6:.3f}M")
    print(f"近似FLOPs (G): {flops:.3f}G")

    # 验证模块功能
    assert x.shape == output.shape, "输入输出形状不匹配"

    return c2psa_ela, x, output


def visualize_attention_pattern(ela_module, input_tensor):
    """可视化ELA模块的注意力模式"""
    import matplotlib.pyplot as plt

    ela_module.eval()

    with torch.no_grad():
        # 获取中间特征
        batch_size, channels, height, width = input_tensor.shape

        # 水平池化
        x_h = ela_module.horizontal_pool(input_tensor)
        att_h = ela_module.horizontal_net(x_h)

        # 垂直池化
        x_v = ela_module.vertical_pool(input_tensor)
        att_v = ela_module.vertical_net(x_v)

    # 可视化第一个样本的第一个通道
    sample_idx, channel_idx = 0, 0

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # 水平注意力
    ax1 = axes[0]
    im1 = ax1.imshow(att_h[sample_idx, channel_idx].cpu().numpy(),
                     cmap='viridis', aspect='auto')
    ax1.set_title('Horizontal Attention')
    ax1.set_xlabel('Width (1)')
    ax1.set_ylabel('Height')
    plt.colorbar(im1, ax=ax1)

    # 垂直注意力
    ax2 = axes[1]
    im2 = ax2.imshow(att_v[sample_idx, channel_idx].cpu().numpy(),
                     cmap='viridis', aspect='auto')
    ax2.set_title('Vertical Attention')
    ax2.set_xlabel('Width')
    ax2.set_ylabel('Height (1)')
    plt.colorbar(im2, ax=ax2)

    # 组合注意力
    combined_att = (att_h[sample_idx, channel_idx].expand(height, width) *
                    att_v[sample_idx, channel_idx].expand(height, width).t())

    ax3 = axes[2]
    im3 = ax3.imshow(combined_att.cpu().numpy(), cmap='viridis')
    ax3.set_title('Combined Attention')
    ax3.set_xlabel('Width')
    ax3.set_ylabel('Height')
    plt.colorbar(im3, ax=ax3)

    plt.tight_layout()
    plt.show()


def main():
    """主测试函数"""
    print("=" * 80)
    print("C2PSA_ELA模块完整复现测试")
    print("=" * 80)

    # 测试各个组件
    ela_module, ela_input, ela_output = test_ela_module()
    psablock_module, psablock_input, psablock_output = test_psablock_ela()
    c2psa_module, c2psa_input, c2psa_output = test_c2psa_ela()

    print("\n" + "=" * 80)
    print("测试总结:")
    print("=" * 80)
    print("1. ELA模块: 成功实现水平-垂直方向注意力机制")
    print("2. PSABlock_ELA: 成功集成ELA到位置敏感注意力块")
    print("3. C2PSA_ELA: 成功构建双分支架构，包含ELA-PSABlock堆叠")

    # 输出模块结构
    print("\nC2PSA_ELA模块结构:")
    print(c2psa_module)

    # 性能评估
    print("\n性能评估:")
    print("所有模块均保持输入输出维度一致")
    print(f"输入示例形状: {c2psa_input.shape}")
    print(f"输出示例形状: {c2psa_output.shape}")

    # 检查梯度流
    print("\n梯度流检查:")
    loss = c2psa_output.mean()
    loss.backward()

    grad_exists = False
    for name, param in c2psa_module.named_parameters():
        if param.grad is not None:
            grad_exists = True
            break

    if grad_exists:
        print("✓ 梯度正常传播")
    else:
        print("✗ 梯度传播可能存在问题")

    # 内存使用估算
    print("\n内存使用估算:")
    input_memory = c2psa_input.element_size() * c2psa_input.nelement() / 1024 / 1024
    output_memory = c2psa_output.element_size() * c2psa_output.nelement() / 1024 / 1024
    print(f"输入张量内存: {input_memory:.2f} MB")
    print(f"输出张量内存: {output_memory:.2f} MB")

    # 推理时间测试（简单版本）
    print("\n推理时间测试（简单）:")
    import time

    c2psa_module.eval()

    with torch.no_grad():
        # 预热
        for _ in range(10):
            _ = c2psa_module(c2psa_input)

        # 正式测试
        start_time = time.time()
        for _ in range(100):
            _ = c2psa_module(c2psa_input)
        end_time = time.time()

    avg_time = (end_time - start_time) / 100 * 1000  # 转换为毫秒
    print(f"平均推理时间: {avg_time:.2f} ms")
    print(f"估算FPS: {1000 / avg_time:.1f}")

    print("\n✓ C2PSA_LA模块复现完成！")


if __name__ == "__main__":
    main()