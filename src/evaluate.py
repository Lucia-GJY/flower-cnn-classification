# -*- coding: utf-8 -*-
"""
测试集评估脚本（第 6 步）
========================
加载训练好的最佳模型 outputs/best_baseline.pt，在从未参与训练的测试集上：

1. 计算整体准确率；
2. 生成混淆矩阵（左：样本计数；右：按真实类别归一化的比例），
   保存到 outputs/confusion_matrix.png；
3. 输出每一类的精确率 / 召回率 / F1 / 支持样本数，
   保存到 outputs/classification_report.csv；
4. 额外保存混淆矩阵数值 confusion_matrix.csv 和每张图片的预测明细
   test_predictions.csv，方便写实验报告时做错误案例分析。

运行方式（在项目根目录或 src 目录下均可）：
    python src/evaluate.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import matplotlib
matplotlib.use("Agg")  # 只保存图片、不弹窗，避免脚本卡住
import matplotlib.pyplot as plt

from dataset import build_dataloaders
from model import BaselineCNN

# ---------- 路径 ----------
ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT_DIR / "outputs"
BEST_MODEL_PATH = OUTPUT_DIR / "best_baseline.pt"

# 类别英文 -> 中文，仅用于终端打印，方便写报告；图中仍用英文避免中文字体乱码
CLASS_CN = {
    "daisy": "雏菊",
    "dandelion": "蒲公英",
    "roses": "玫瑰",
    "sunflowers": "向日葵",
    "tulips": "郁金香",
}


def load_model(device):
    """加载最佳权重并重建 BaselineCNN。"""
    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"找不到模型文件 {BEST_MODEL_PATH}，请先运行 src/train.py 完成训练。"
        )

    # weights_only=False：checkpoint 里除了权重还存了类别名等信息
    checkpoint = torch.load(BEST_MODEL_PATH, map_location=device, weights_only=False)
    class_names = checkpoint.get("class_names")

    model = BaselineCNN(num_classes=len(class_names)).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    print("已加载最佳模型:", BEST_MODEL_PATH.name)
    print(f"  训练轮次 epoch={checkpoint.get('epoch')}，"
          f"最佳验证准确率={checkpoint.get('best_val_acc'):.4f}")
    return model, class_names


@torch.no_grad()
def collect_predictions(model, loader, device):
    """遍历测试集，收集真实标签、预测标签、置信度和图片路径。"""
    y_true, y_pred, confidences, paths = [], [], [], []

    # ImageFolder 的 samples 是 [(图片路径, 类别编号), ...]；
    # 测试集 DataLoader 设了 shuffle=False，批次顺序与 samples 完全一致。
    samples = loader.dataset.samples
    done = 0

    for images, labels in loader:
        images = images.to(device)
        logits = model(images)
        probs = F.softmax(logits, dim=1)          # 转成概率，用于取置信度
        conf, preds = probs.max(dim=1)

        y_true.extend(labels.tolist())
        y_pred.extend(preds.cpu().tolist())
        confidences.extend(conf.cpu().tolist())

        for j in range(len(labels)):
            paths.append(samples[done + j][0])
        done += len(labels)

    return y_true, y_pred, confidences, paths


def plot_confusion_matrix(cm, class_names, save_path):
    """画两张子图：左为样本计数，右为按真实类别归一化的比例。"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # ---------- 左图：计数 ----------
    ax = axes[0]
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title("Confusion Matrix (Counts)")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=10,
                    color="white" if cm[i, j] > thresh else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # ---------- 右图：按行归一化（每一类内部的预测分布）----------
    row_sum = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sum, out=np.zeros_like(cm, dtype=float),
                        where=row_sum != 0)

    ax2 = axes[1]
    im2 = ax2.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax2.set_title("Confusion Matrix (Row-normalized)")
    ax2.set_xlabel("Predicted label")
    ax2.set_ylabel("True label")
    ax2.set_xticks(range(len(class_names)))
    ax2.set_yticks(range(len(class_names)))
    ax2.set_xticklabels(class_names, rotation=45, ha="right")
    ax2.set_yticklabels(class_names)

    for i in range(cm_norm.shape[0]):
        for j in range(cm_norm.shape[1]):
            ax2.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center", fontsize=9,
                     color="white" if cm_norm[i, j] > 0.5 else "black")
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(save_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("使用设备:", device)

    # ---------- 数据与模型 ----------
    loaders = build_dataloaders(batch_size=32)
    test_loader = loaders["test"]
    loader_class_names = loaders["class_names"]

    model, class_names = load_model(device)
    if class_names is None:
        class_names = loader_class_names

    # ---------- 推理 ----------
    y_true, y_pred, confidences, paths = collect_predictions(model, test_loader, device)

    # ---------- 整体准确率 ----------
    acc = accuracy_score(y_true, y_pred)
    print(f"\n测试集样本数: {len(y_true)}")
    print(f"测试集准确率: {acc:.4f}（{acc * 100:.2f}%）")

    # ---------- 分类报告（终端打印 + CSV）----------
    report_text = classification_report(
        y_true, y_pred, target_names=class_names, digits=4, zero_division=0
    )
    print("\n===== 分类报告（precision / recall / f1 / support）=====")
    print(report_text)

    report_dict = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )
    report_csv = OUTPUT_DIR / "classification_report.csv"
    pd.DataFrame(report_dict).T.to_csv(report_csv, encoding="utf-8-sig")

    # ---------- 混淆矩阵（CSV + PNG）----------
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    cm_csv = OUTPUT_DIR / "confusion_matrix.csv"
    pd.DataFrame(
        cm,
        index=[f"true_{c}" for c in class_names],
        columns=[f"pred_{c}" for c in class_names],
    ).to_csv(cm_csv, encoding="utf-8-sig")

    cm_png = OUTPUT_DIR / "confusion_matrix.png"
    plot_confusion_matrix(cm, class_names, cm_png)

    # ---------- 每张图片的预测明细 ----------
    pred_df = pd.DataFrame({
        "file": [Path(p).name for p in paths],
        "path": paths,
        "true_label": [class_names[i] for i in y_true],
        "pred_label": [class_names[i] for i in y_pred],
        "confidence": [round(c, 4) for c in confidences],
        "correct": [int(t == p) for t, p in zip(y_true, y_pred)],
    })
    pred_csv = OUTPUT_DIR / "test_predictions.csv"
    pred_df.to_csv(pred_csv, index=False, encoding="utf-8-sig")

    # ---------- 最容易混淆的类别对（写报告时直接引用）----------
    print("\n===== 主要混淆（非对角线上最大的 3 对）=====")
    pairs = []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if i != j and cm[i, j] > 0:
                pairs.append((int(cm[i, j]), i, j))
    pairs.sort(reverse=True)

    for count, i, j in pairs[:3]:
        total_true = int(cm[i, :].sum())
        ratio = count / total_true if total_true else 0.0
        print(
            f"真实【{class_names[i]} {CLASS_CN.get(class_names[i], '')}】"
            f"被误判为【{class_names[j]} {CLASS_CN.get(class_names[j], '')}】："
            f"{count} 张，占该类 {ratio * 100:.1f}%"
        )

    print("\n已保存以下文件：")
    print(" -", cm_png)
    print(" -", report_csv)
    print(" -", cm_csv)
    print(" -", pred_csv)
    print("[OK] 测试集评估完成")


if __name__ == "__main__":
    main()
