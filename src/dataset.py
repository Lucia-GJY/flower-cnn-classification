# -*- coding: utf-8 -*-
"""
数据加载模块（第 3 步）
======================
用 torchvision 的 ImageFolder 读取 data/split 下已经划分好的
train / val / test 图片文件夹，并完成：

1. 统一图像尺寸、转成张量（Tensor）、按 ImageNet 的均值和标准差归一化；
2. 只对训练集做随机数据增强（随机裁剪、水平翻转、旋转、颜色抖动），
   用来增加样本多样性、缓解过拟合；验证集和测试集不做随机增强，
   保证评估结果公平；
3. 用 DataLoader 按批次（batch）加载数据，训练集每轮打乱顺序。

直接运行本文件可以做一次自检：
    python src/dataset.py
它会打印类别、各子集图片数和一个批次的张量形状，
并把一个训练批次的样例图保存到 outputs/sample_batch.png，
方便肉眼确认数据加载和增强是否正确。
"""

from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# ---------- 路径配置 ----------
# 本文件在 src/ 目录下，parent.parent 就是项目根目录
ROOT_DIR = Path(__file__).resolve().parent.parent
SPLIT_DIR = ROOT_DIR / "data" / "split"
OUTPUT_DIR = ROOT_DIR / "outputs"

# ---------- 超参数 ----------
IMG_SIZE = 224          # 统一输入尺寸（ImageNet 预训练模型的标准尺寸）
RESIZE_SIZE = 256       # 先把短边缩放到 256，再裁剪出 224×224
BATCH_SIZE = 32         # 每批加载多少张图片
NUM_WORKERS = 0         # Windows 下设为 0 最稳，避免多进程报错

# ImageNet 数据集的均值和标准差，迁移学习时直接沿用这套数值
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# ---------- 训练集变换：包含随机数据增强 ----------
# transforms.Compose 会按顺序对每张图片依次执行这些操作
train_transform = transforms.Compose([
    transforms.Resize(RESIZE_SIZE),                 # 短边缩放到 256
    transforms.RandomCrop(IMG_SIZE),               # 随机裁剪 224×224（位置随机，相当于扩充样本）
    transforms.RandomHorizontalFlip(p=0.5),       # 50% 概率水平翻转
    transforms.RandomRotation(degrees=15),        # 随机旋转 -15°~15°
    transforms.ColorJitter(brightness=0.2,          # 随机调整亮度
                          contrast=0.2,            # 对比度
                          saturation=0.2),         # 饱和度
    transforms.ToTensor(),                         # PIL 图片 -> [0,1] 的张量，形状 C×H×W
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),  # 按均值标准差归一化
])

# ---------- 验证集 / 测试集变换：不做随机增强 ----------
# 评估时必须使用确定的处理方式，否则每次结果会随机变化、无法公平比较
eval_transform = transforms.Compose([
    transforms.Resize(RESIZE_SIZE),
    transforms.CenterCrop(IMG_SIZE),               # 从中心裁剪，位置固定
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def build_dataloaders(batch_size: int = BATCH_SIZE):
    """
    构建 train / val / test 三个 DataLoader。

    ImageFolder 会自动把“每个子文件夹”当成一个类别，
    并按文件夹名字母顺序生成类别编号：
        0=daisy, 1=dandelion, 2=roses, 3=sunflowers, 4=tulips
    （恰好与 prepare_data.py 中的编号一致）

    返回一个字典，包含三个 DataLoader 和类别名列表。
    """
    train_dataset = datasets.ImageFolder(
        SPLIT_DIR / "train", transform=train_transform
    )
    val_dataset = datasets.ImageFolder(
        SPLIT_DIR / "val", transform=eval_transform
    )
    test_dataset = datasets.ImageFolder(
        SPLIT_DIR / "test", transform=eval_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,          # 训练集每轮打乱，防止模型记住图片顺序
        num_workers=NUM_WORKERS,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,          # 验证/测试不需要打乱
        num_workers=NUM_WORKERS,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )

    return {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
        "class_names": train_dataset.classes,
    }


def _denormalize(image: torch.Tensor) -> torch.Tensor:
    """
    把归一化后的张量还原成可显示的图片（仅用于可视化）。
    image 形状为 [3, H, W]。
    """
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    image = image * std + mean          # 归一化的逆运算
    return image.clamp(0, 1)            # 截断到合法像素范围 [0,1]


def main():
    """自检：加载一个批次，打印信息并保存样例图。"""
    loaders = build_dataloaders()
    train_loader = loaders["train"]
    val_loader = loaders["val"]
    test_loader = loaders["test"]
    class_names = loaders["class_names"]

    print("类别（按文件夹字母序）:", class_names)
    print("训练集图片数:", len(train_loader.dataset))
    print("验证集图片数:", len(val_loader.dataset))
    print("测试集图片数:", len(test_loader.dataset))
    print("训练集批次数:", len(train_loader), " 每批大小:", BATCH_SIZE)

    # 取出第一个训练批次：images 形状 [B,3,224,224]，labels 形状 [B]
    images, labels = next(iter(train_loader))
    print("一个批次图像张量形状:", tuple(images.shape))
    print("一个批次标签形状:", tuple(labels.shape))

    # ---------- 画前 16 张图片，4×4 网格 ----------
    import matplotlib
    matplotlib.use("Agg")  # 使用非交互后端，只保存文件、不弹窗，避免脚本卡住
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    for i, ax in enumerate(axes.flat):
        img = _denormalize(images[i]).permute(1, 2, 0).numpy()  # [3,H,W]->[H,W,3]
        ax.imshow(img)
        ax.set_title(class_names[int(labels[i])], fontsize=10)
        ax.axis("off")

    plt.suptitle("Training batch samples (with data augmentation)", fontsize=14)
    plt.tight_layout()

    OUTPUT_DIR.mkdir(exist_ok=True)
    save_path = OUTPUT_DIR / "sample_batch.png"
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)

    print("样例批次图已保存到:", save_path)
    print("[OK] 数据加载自检通过")


if __name__ == "__main__":
    main()
