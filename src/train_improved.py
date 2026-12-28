# -*- coding: utf-8 -*-
"""
改进模型训练脚本（改进版 第 3 步）
==================================
训练“BaselineCNN + SE 通道注意力”改进模型 ImprovedCNN。

训练流程、超参数、数据划分、数据增强、随机种子都与 src/train.py 保持一致，
唯一的区别是模型结构中加入了 SEBlock，从而保证对比实验公平。

与基线脚本相比，本文件只改动了以下 4 处（其余逻辑完全相同）：
1. 模型：BaselineCNN -> ImprovedCNN；
2. 最佳权重：outputs/best_baseline.pt -> outputs/best_improved.pt；
3. 训练历史：history_baseline.csv -> history_improved.csv；
4. 曲线图：training_curves.png -> training_curves_improved.png。

常用运行方式（在项目根目录下）：
    python src/train_improved.py --epochs 15
    python src/train_improved.py --epochs 1 --limit-batches 3   # 快速冒烟测试
"""

import argparse
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from dataset import build_dataloaders
from model_improved import ImprovedCNN

# ---------- 路径（改进版单独命名，避免覆盖基线产物）----------
ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT_DIR / "outputs"
BEST_MODEL_PATH = OUTPUT_DIR / "best_improved.pt"
HISTORY_CSV_PATH = OUTPUT_DIR / "history_improved.csv"
CURVE_PATH = OUTPUT_DIR / "training_curves_improved.png"


def set_seed(seed: int = 42):
    """固定随机种子，保证结果可复现（与基线相同）。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser(description="训练改进版花卉分类 CNN（BaselineCNN + SE）")
    parser.add_argument("--epochs", type=int, default=15, help="训练轮数（正式实验用 15）")
    parser.add_argument("--batch-size", type=int, default=32, help="每批图片数（默认 32）")
    parser.add_argument("--lr", type=float, default=1e-3, help="学习率（与基线一致，默认 0.001）")
    # 调试用：每个 epoch 最多跑多少个训练/验证 batch，0 表示不限制
    parser.add_argument("--limit-batches", type=int, default=0,
                        help="仅用于快速测速/冒烟测试：限制每个 epoch 的 batch 数，正式训练不要传")
    return parser.parse_args()


def run_train_epoch(model, loader, criterion, optimizer, device, limit_batches=0):
    """训练一个 epoch，返回平均损失和准确率。"""
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(loader, start=1):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        batch_size = images.size(0)
        running_loss += loss.item() * batch_size
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += batch_size

        if batch_idx % 20 == 0:
            print(f"    训练 batch {batch_idx}/{len(loader)}，当前 loss={loss.item():.4f}")

        if limit_batches and batch_idx >= limit_batches:
            break

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device, limit_batches=0):
    """在验证集/测试集上评估，返回平均损失和准确率。"""
    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(loader, start=1):
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        batch_size = images.size(0)
        running_loss += loss.item() * batch_size
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += batch_size

        if limit_batches and batch_idx >= limit_batches:
            break

    return running_loss / total, correct / total


def plot_curves(history, save_path: Path):
    """根据训练历史绘制 loss 和 accuracy 曲线并保存。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, [r["train_loss"] for r in history], "-o", label="Train Loss")
    axes[0].plot(epochs, [r["val_loss"] for r in history], "-o", label="Val Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss Curve (Improved CNN + SE)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [r["train_acc"] for r in history], "-o", label="Train Acc")
    axes[1].plot(epochs, [r["val_acc"] for r in history], "-o", label="Val Acc")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy Curve (Improved CNN + SE)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=130)
    plt.close(fig)


def main():
    args = parse_args()
    set_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("使用设备:", device)
    print("模型: ImprovedCNN（BaselineCNN + SE 通道注意力）")
    print(f"训练轮数 epochs={args.epochs}，批大小 batch_size={args.batch_size}，学习率 lr={args.lr}")
    if args.limit_batches:
        print(f"[调试模式] 每个 epoch 最多跑 {args.limit_batches} 个 batch")

    # ---------- 数据（与基线完全相同的划分和增强）----------
    loaders = build_dataloaders(batch_size=args.batch_size)
    train_loader = loaders["train"]
    val_loader = loaders["val"]
    test_loader = loaders["test"]
    class_names = loaders["class_names"]
    print("类别:", class_names)

    # ---------- 模型 / 损失 / 优化器（超参与基线一致）----------
    model = ImprovedCNN(num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    OUTPUT_DIR.mkdir(exist_ok=True)

    # ---------- 训练循环 ----------
    history = []
    # 初始设为 -1.0 而不是 0.0：保证第一个 epoch 即使验证准确率为 0 也会保存权重，
    # 避免调试模式（如 --limit-batches）下因没有保存文件、最后加载权重而报错。
    best_val_acc = -1.0

    for epoch in range(1, args.epochs + 1):
        start_time = time.time()

        train_loss, train_acc = run_train_epoch(
            model, train_loader, criterion, optimizer, device, args.limit_batches
        )
        val_loss, val_acc = evaluate(
            model, val_loader, criterion, device, args.limit_batches
        )

        elapsed = time.time() - start_time
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
            f"耗时 {elapsed:.1f}s"
        )

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 4),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 4),
            "time_sec": round(elapsed, 1),
        })

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "model_name": "improved_cnn_se",
                "state_dict": model.state_dict(),
                "class_names": class_names,
                "best_val_acc": best_val_acc,
                "epoch": epoch,
            }, BEST_MODEL_PATH)
            print(f"    [保存] 验证准确率创新高 {best_val_acc:.4f}，模型已保存到 {BEST_MODEL_PATH.name}")

    # ---------- 保存训练历史和曲线 ----------
    history_df = pd.DataFrame(history)
    history_df.to_csv(HISTORY_CSV_PATH, index=False, encoding="utf-8-sig")
    plot_curves(history, CURVE_PATH)
    print("\n训练历史已保存:", HISTORY_CSV_PATH)
    print("曲线图已保存:", CURVE_PATH)

    # ---------- 加载最佳模型，在测试集上最终评估 ----------
    checkpoint = torch.load(BEST_MODEL_PATH, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)

    print("\n========== 改进模型最终结果（+SE）==========")
    print(f"最佳验证集准确率: {best_val_acc:.4f}")
    print(f"测试集 loss={test_loss:.4f}，准确率={test_acc:.4f}")
    print("============================================")


if __name__ == "__main__":
    main()
