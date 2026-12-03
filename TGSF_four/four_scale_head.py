# four_scale_head.py
import torch
import torch.nn as nn

class FourScaleDetectionHead(nn.Module):
    """
    四尺度检测头 (P2 + P3 + P4 + P5)
    """
    def __init__(self, nc=1, channels=(256, 256, 256, 256)):
        """
        Args:
            nc: 类别数
            channels: 各尺度通道数 [P2, P3, P4, P5]
        """
        super().__init__()
        
        self.nc = nc
        self.channels = channels
        
        # 四个尺度的检测头
        self.heads = nn.ModuleList([
            # P2头 (高分辨率，更强特征提取)
            nn.Sequential(
                nn.Conv2d(channels[0], channels[0], 3, padding=1),
                nn.BatchNorm2d(channels[0]),
                nn.SiLU(),
                nn.Conv2d(channels[0], (5 + nc) * 3, 1)
            ),
            # P3头
            nn.Sequential(
                nn.Conv2d(channels[1], channels[1], 3, padding=1),
                nn.BatchNorm2d(channels[1]),
                nn.SiLU(),
                nn.Conv2d(channels[1], (5 + nc) * 3, 1)
            ),
            # P4头 (简化)
            nn.Sequential(
                nn.Conv2d(channels[2], channels[2]//2, 1),
                nn.BatchNorm2d(channels[2]//2),
                nn.SiLU(),
                nn.Conv2d(channels[2]//2, (5 + nc) * 3, 1)
            ),
            # P5头 (最简化)
            nn.Sequential(
                nn.Conv2d(channels[3], channels[3]//4, 1),
                nn.BatchNorm2d(channels[3]//4),
                nn.SiLU(),
                nn.Conv2d(channels[3]//4, (5 + nc) * 3, 1)
            )
        ])
        
        # 各尺度的锚框（单位：特征图像素）
        # 960x960输入下：P2(240x240), P3(120x120), P4(60x60), P5(30x30)
        self.register_buffer('anchors', torch.tensor([
            # P2锚框 (stride=4) - 极小目标
            [[4, 6], [6, 8], [8, 12]],
            # P3锚框 (stride=8) - 小目标
            [[12, 16], [16, 20], [20, 28]],
            # P4锚框 (stride=16) - 中等目标
            [[28, 36], [36, 48], [48, 64]],
            # P5锚框 (stride=32) - 较大目标
            [[64, 80], [80, 96], [96, 128]]
        ], dtype=torch.float32))
        
        self.strides = torch.tensor([4, 8, 16, 32])
        
        # 可学习的尺度权重（用于推理时加权）
        self.scale_weights = nn.Parameter(torch.ones(4, dtype=torch.float32))
    
    def forward(self, features):
        """
        Args:
            features: 四个尺度的特征 [p2, p3, p4, p5]
        Returns:
            四个尺度的检测结果
        """
        outputs = []
        for i, (head, feat) in enumerate(zip(self.heads, features)):
            out = head(feat)
            batch, _, height, width = out.shape
            
            # 重塑为 [batch, anchors, height, width, 5+nc]
            out = out.view(batch, 3, self.nc + 5, height, width)
            out = out.permute(0, 1, 3, 4, 2).contiguous()
            outputs.append(out)
        
        return outputs
    
    def get_detection_weights(self):
        """获取当前各尺度的检测权重"""
        with torch.no_grad():
            return torch.softmax(self.scale_weights, dim=0).cpu().numpy()
        