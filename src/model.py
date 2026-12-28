# -*- coding: utf-8 -*-
"""
轻量 CNN 基线模型（第 4 步）
==========================
这是一个结构朴素、参数量小的卷积神经网络，作为后续“改进模型”的对比基线。

整体分为两部分：
1. 特征提取器 self.features：5 个卷积块，每块 = 卷积 Conv2d + 批归一化 BatchNorm2d
   + ReLU 激活 + 最大池化 MaxPool2d，负责从图片中提取边缘、纹理、形状等特征；
2. 分类头 self.classifier：全局平均池化 + 两层全连接，把特征变成 5 个类别的分数。

输入形状: [B, 3, 224, 224]    （B 是批大小，3 是 RGB 三个颜色通道）
输出形状: [B, 5]              （5 个类别各自的未归一化分数 logits）

直接运行本文件可做前向自检：
    python src/model.py
"""

import torch
import torch.nn as nn


class BaselineCNN(nn.Module):
    """轻量卷积神经网络基线（5 类花卉分类）。"""

    def __init__(self, num_classes: int = 5, dropout: float = 0.5):
        super().__init__()

        # ---------- 特征提取器 ----------
        # 每个卷积块：Conv 提取特征 -> BN 稳定训练 -> ReLU 引入非线性 -> Pool 缩小尺寸。
        # 通道数逐步增加：3 -> 32 -> 64 -> 128 -> 256 -> 256；
        # 越靠后的层感受野越大，提取的特征越抽象（从边缘到花朵形状）。
        self.features = nn.Sequential(
            # 块1：224×224 -> 112×112，通道 3 -> 32
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # 块2：112×112 -> 56×56，通道 32 -> 64
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # 块3：56×56 -> 28×28，通道 64 -> 128
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # 块4：28×28 -> 14×14，通道 128 -> 256
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # 块5：14×14 -> 7×7，通道 256 -> 256
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # 全局平均池化：把每张 7×7 的特征图平均成一个数，
        # 输出 [B, 256, 1, 1]，既大幅减少全连接层参数量，又对特征位置不敏感。
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # ---------- 分类头 ----------
        self.classifier = nn.Sequential(
            nn.Flatten(),                    # [B,256,1,1] -> [B,256]
            nn.Dropout(dropout),             # 训练时随机丢弃部分神经元，缓解过拟合
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),     # 输出 5 个类别的 logits（未归一化分数）
        )

    def forward(self, x):
        """前向传播：定义数据如何从输入一步步走到输出。"""
        x = self.features(x)
        x = self.global_pool(x)
        x = self.classifier(x)
        return x


def count_parameters(model: nn.Module) -> int:
    """统计模型中需要训练的参数总数。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # 用随机张量模拟一个批次（2 张 224×224 的 RGB 图片），不需要真实数据集
    model = BaselineCNN(num_classes=5)
    dummy_input = torch.randn(2, 3, 224, 224)

    model.eval()  # 切到评估模式：关闭 Dropout 等随机行为，自检更稳定
    with torch.no_grad():  # 自检不需要反向传播，关掉梯度计算以节省内存
        output = model(dummy_input)

    total = count_parameters(model)
    print("输入形状:", tuple(dummy_input.shape))
    print("输出形状:", tuple(output.shape), " # 期望 (2, 5)：2 张图，每张 5 个类别分数")
    print("可训练参数总数:", f"{total:,}", f"（约 {total / 1e6:.2f} M）")
    print("\n模型结构：")
    print(model)
