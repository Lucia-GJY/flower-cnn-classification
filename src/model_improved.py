# -*- coding: utf-8 -*-
"""
改进模型：BaselineCNN + SE 通道注意力（改进模型 第 2 步）
==========================================================
在基线网络 5 个卷积块的 ReLU 之后、最大池化之前，各插入一个 SEBlock，
让网络自动学习每个特征通道的重要程度（重要通道放大、次要通道抑制）。

除新增的 SE 模块外，其余结构（卷积通道数、全局平均池化、分类头、
Dropout、输入尺寸）与 BaselineCNN 完全一致；训练时也使用相同的数据
划分、数据增强、超参数和随机种子，保证对比实验中“唯一变量是 SE”。

直接运行本文件可做自检：
    python src/model_improved.py
"""

import torch
import torch.nn as nn

from se_module import SEBlock
from model import BaselineCNN, count_parameters


class ImprovedCNN(nn.Module):
    """在 BaselineCNN 的每个卷积块后加入 SE 通道注意力的改进模型。"""

    def __init__(self, num_classes: int = 5, dropout: float = 0.5, reduction: int = 16):
        super().__init__()

        # ---------- 特征提取器（与基线相同，仅在每个块中插入 SEBlock）----------
        self.features = nn.Sequential(
            # 块1：224×224 -> 112×112，通道 3 -> 32
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            SEBlock(32, reduction),          # 注意力：对 32 个通道加权
            nn.MaxPool2d(kernel_size=2, stride=2),

            # 块2：112×112 -> 56×56，通道 32 -> 64
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            SEBlock(64, reduction),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # 块3：56×56 -> 28×28，通道 64 -> 128
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            SEBlock(128, reduction),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # 块4：28×28 -> 14×14，通道 128 -> 256
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            SEBlock(256, reduction),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # 块5：14×14 -> 7×7，通道 256 -> 256
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            SEBlock(256, reduction),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # 全局平均池化（与基线相同）
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # ---------- 分类头（与基线完全相同）----------
        self.classifier = nn.Sequential(
            nn.Flatten(),                    # [B,256,1,1] -> [B,256]
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),     # 输出 5 个类别的 logits
        )

    def forward(self, x):
        """前向传播：特征提取（含 SE 加权）-> 全局池化 -> 分类头。"""
        x = self.features(x)
        x = self.global_pool(x)
        x = self.classifier(x)
        return x


if __name__ == "__main__":
    torch.manual_seed(42)

    # 同时实例化基线和改进版，直接对比参数量
    baseline = BaselineCNN(num_classes=5)
    improved = ImprovedCNN(num_classes=5)

    dummy_input = torch.randn(2, 3, 224, 224)
    improved.eval()
    with torch.no_grad():
        output = improved(dummy_input)

    p_base = count_parameters(baseline)
    p_improved = count_parameters(improved)
    p_se = p_improved - p_base

    print("改进模型输出形状:", tuple(output.shape), " # 期望 (2, 5)")
    print(f"基线参数量:   {p_base:,}")
    print(f"改进版参数量: {p_improved:,}")
    print(f"SE 新增参数:  {p_se:,}（约 {p_se / 1e4:.2f} 万，占基线 {p_se / p_base * 100:.2f}%）")
    print("\n改进版网络结构（可看到 5 个 SEBlock）：")
    print(improved)
