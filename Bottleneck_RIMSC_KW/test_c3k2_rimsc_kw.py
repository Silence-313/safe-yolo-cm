# test_c3k2_rimsc_kw.py
"""
测试脚本，验证C3k2_RIMSC_KW模块
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
from Bottleneck_RIMSC_KW import C3k2_RIMSC_KW, Conv_KW, RIMSCConv_KW, Bottleneck_RIMSC_KW


def test_module():
    """测试C3k2_RIMSC_KW模块"""
    print("=" * 50)
    print("测试 C3k2_RIMSC_KW 模块")
    print("=" * 50)

    # 测试1: 标准配置
    print("\n测试1: 标准配置")
    model = C3k2_RIMSC_KW(
        c1=128,  # 输入通道
        c2=256,  # 输出通道
        n=2,  # 重复次数
        shortcut=True,
        g=1,
        e=0.5
    )

    # 创建测试输入
    x = torch.randn(1, 128, 64, 64)
    print(f"输入形状: {x.shape}")

    # 前向传播
    y = model(x)
    print(f"输出形状: {y.shape}")

    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数: {total_params:,}")
    print(f"可训练参数: {trainable_params:,}")

    # 测试2: 与YAML兼容的字符串参数
    print("\n测试2: 字符串参数（模拟YOLO传递）")
    model2 = C3k2_RIMSC_KW(
        c1="128",
        c2="256",
        n="2",
        shortcut="1",
        g="1",
        e="0.5"
    )

    y2 = model2(x)
    print(f"输出形状: {y2.shape}")

    # 测试3: 验证隐藏通道计算
    print("\n测试3: 验证不同配置")
    configs = [
        (64, 128, 1, 0.25),  # 小模型
        (256, 512, 3, 0.5),  # 中等模型
        (512, 1024, 1, 1.0)  # 大模型
    ]

    for c1, c2, n, e in configs:
        model = C3k2_RIMSC_KW(c1=c1, c2=c2, n=n, e=e)
        x_test = torch.randn(1, c1, 32, 32)
        y_test = model(x_test)
        print(f"配置: c1={c1}, c2={c2}, n={n}, e={e}")
        print(f"  输入: {x_test.shape} -> 输出: {y_test.shape}")

    print("\n✅ 所有测试通过!")


def test_individual_modules():
    """测试各个子模块"""
    print("\n" + "=" * 50)
    print("测试子模块")
    print("=" * 50)

    # 测试Conv_KW
    print("\n测试 Conv_KW:")
    conv_kw = Conv_KW(64, 128, kernel_size=3, warehouse_size=4)
    x = torch.randn(2, 64, 32, 32)
    y = conv_kw(x)
    print(f"  Conv_KW: {x.shape} -> {y.shape}")

    # 测试RIMSCConv_KW
    print("\n测试 RIMSCConv_KW:")
    rimsc = RIMSCConv_KW(128, 256, reduction_ratio=4, warehouse_size=4)
    x = torch.randn(2, 128, 32, 32)
    y = rimsc(x)
    print(f"  RIMSCConv_KW: {x.shape} -> {y.shape}")

    # 测试Bottleneck_RIMSC_KW
    print("\n测试 Bottleneck_RIMSC_KW:")
    bottleneck = Bottleneck_RIMSC_KW(256, 512, warehouse_size=4)
    x = torch.randn(2, 256, 32, 32)
    y = bottleneck(x)
    print(f"  Bottleneck_RIMSC_KW: {x.shape} -> {y.shape}")


if __name__ == "__main__":
    test_module()
    test_individual_modules()