#!/usr/bin/env python3
import torch
import torch.nn as nn
from gsf_four_scale import FourScaleGSF

def test_gsf():
    print("=" * 50)
    print("测试 FourScaleGSF 模块")
    print("=" * 50)
    
    # 1. 创建模块实例
    gsf = FourScaleGSF(alpha=0.25)
    print(f"✓ 模块创建成功")
    print(f"  参数数量: {sum(p.numel() for p in gsf.parameters())}")
    print(f"  可学习参数: {[name for name, _ in gsf.named_parameters()]}")
    
    # 2. 创建模拟输入
    batch_size = 2
    channels = 256
    
    # 模拟四个尺度的特征
    p2 = torch.randn(batch_size, channels, 240, 240)  # stride=4
    p3 = torch.randn(batch_size, channels, 120, 120)  # stride=8
    p4 = torch.randn(batch_size, channels, 60, 60)    # stride=16
    p5 = torch.randn(batch_size, channels, 30, 30)    # stride=32
    
    features = [p2, p3, p4, p5]
    print(f"✓ 创建模拟输入:")
    for i, feat in enumerate(features):
        print(f"  P{i+2}: {feat.shape}")
    
    # 3. 前向传播
    try:
        output_features = gsf(features)
        print(f"✓ 前向传播成功")
        
        # 检查输出数量
        assert len(output_features) == 4, f"期望4个输出，得到{len(output_features)}个"
        print(f"✓ 输出数量正确: {len(output_features)}")
        
        # 检查每个输出的形状
        expected_shapes = [(2, 256, 240, 240), (2, 256, 120, 120),
                          (2, 256, 60, 60), (2, 256, 30, 30)]
        
        for i, (out, expected) in enumerate(zip(output_features, expected_shapes)):
            assert out.shape == expected, f"P{i+2} 期望形状{expected}，得到{out.shape}"
            print(f"✓ P{i+2} 输出形状正确: {out.shape}")
        
        # 4. 测试反向传播
        loss = sum([torch.sum(feat) for feat in output_features])
        loss.backward()
        
        # 检查梯度
        has_gradients = all(p.grad is not None for p in gsf.parameters())
        if has_gradients:
            print(f"✓ 梯度计算正常")
            for name, param in gsf.named_parameters():
                if param.grad is not None:
                    grad_norm = param.grad.norm().item()
                    print(f"  {name} 梯度范数: {grad_norm:.6f}")
        else:
            print("✗ 梯度未计算")
            
        # 5. 测试权重获取
        weights = gsf.get_weights()
        print(f"✓ GSF权重获取成功:")
        print(f"  权重值: {weights}")
        print(f"  权重和: {weights.sum():.6f} (应接近1.0)")
        assert abs(weights.sum() - 1.0) < 0.01, "权重和应接近1.0"
        
        # 6. 测试不同配置
        print(f"\n测试不同alpha值:")
        for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
            gsf2 = FourScaleGSF(alpha=alpha)
            output = gsf2(features)
            print(f"  alpha={alpha}: 前向传播成功")
        
        print(f"\n✅ GSF模块测试通过！")
        
    except Exception as e:
        print(f"✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True

if __name__ == "__main__":
    success = test_gsf()
    if success:
        print("\n🎉 所有测试通过！")
    else:
        print("\n❌ 测试失败")