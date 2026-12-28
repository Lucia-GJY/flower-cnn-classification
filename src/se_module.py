# -*- coding: utf-8 -*-
"""
SE 通道注意力模块（改进模型 第 1 步）
=====================================
SE（Squeeze-and-Excitation，压缩-激励）让网络自己学习“每个特征通道有多重要”。

可以把一个通道理解成一张专门检测某种特征的小图（例如边缘、颜色、纹理）。
SE 做三件事：
1. Squeeze 压缩：全局平均池化，把每张 H×W 特征图压成一个数，得到通道整体信息；
2. Excitation 激励：用两个小全连接层学习通道之间的关系，输出每个通道 0~1 的权重；
3. Scale 加权：把权重乘回原特征图，重要通道放大、不重要通道抑制。

输入和输出形状相同，都是 [B, C, H, W]，因此可以直接插到任意卷积块后面。

直接运行本文件可做最小自检：
    python src/se_module.py
"""

import torch
import torch.nn as nn


class SEBlock(nn.Module):
    """Squeeze-and-Excitation 通道注意力模块。"""

    def __init__(self, channels: int, reduction: int = 16):
        """
        参数：
            channels: 输入特征图的通道数 C（例如 32、64、128、256）；
            reduction: 降维比例 r，瓶颈层先把 C 压缩到 C//r 再升回来，
                       用来减少参数量，SE 原论文常用 16。
        """
        super().__init__()

        # 1) Squeeze：全局平均池化，[B, C, H, W] -> [B, C, 1, 1]
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        # 2) Excitation：两个全连接层组成的小瓶颈（降维 -> ReLU -> 升维 -> Sigmoid）
        hidden = max(channels // reduction, 4)  # 通道很小时也至少保留 4 个神经元
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden),   # 降维：C -> C/r
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),   # 升维：C/r -> C
            nn.Sigmoid(),                  # 把每个通道的权重压缩到 0~1
        )

    def forward(self, x):
        # x 的形状：[B, C, H, W]
        b, c, h, w = x.shape

        # Squeeze：[B,C,H,W] -> [B,C,1,1] -> [B,C]
        y = self.global_pool(x).view(b, c)

        # Excitation：得到每个通道的权重 [B,C]，再变成 [B,C,1,1] 以便广播相乘
        y = self.fc(y).view(b, c, 1, 1)

        # Scale：原特征图每个通道乘以对应的权重，形状保持不变
        return x * y


if __name__ == "__main__":
    # 最小自检：模拟一个批次的特征图，验证输出形状不变、参数可训练、反向传播正常
    torch.manual_seed(42)

    block = SEBlock(channels=64, reduction=16)
    dummy = torch.randn(2, 64, 28, 28)  # 2 张图、64 通道、28×28

    out = block(dummy)

    print("输入形状:", tuple(dummy.shape))
    print("输出形状:", tuple(out.shape), " # 期望与输入完全相同 (2, 64, 28, 28)")
    print("SEBlock 参数量:", sum(p.numel() for p in block.parameters()))

    # 验证反向传播：能算出梯度，说明模块可以接入训练
    loss = out.sum()
    loss.backward()
    grad_ok = all(p.grad is not None for p in block.parameters())
    print("反向传播梯度正常:", grad_ok)
    print("[OK] SEBlock 自检通过")
