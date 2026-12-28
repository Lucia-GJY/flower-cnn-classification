# -*- coding: utf-8 -*-
"""
基线模型 vs 改进模型 对比汇总（改进版 第 5 步）
================================================
读取两个模型的 checkpoint、分类报告 CSV 和训练历史 CSV，自动汇总：
参数量、最佳验证准确率、测试集准确率、Macro/Weighted-F1、训练耗时，
并生成：
  - outputs/model_comparison.csv   （对比表，方便写报告）
  - outputs/model_comparison.png   （四项指标柱状图，方便放 PPT/README）

直接运行：
    python src/compare_models.py
"""

from pathlib import Path

import pandas as pd
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import BaselineCNN, count_parameters
from model_improved import ImprovedCNN

ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT_DIR / "outputs"

# 两个模型的产物与配色（基线蓝、改进绿，和混淆矩阵图保持一致）
MODELS = [
    {
        "name": "BaselineCNN",
        "ckpt": "best_baseline.pt",
        "report": "classification_report.csv",
        "history": "history_baseline.csv",
        "color": "#4C78A8",
        "model_cls": BaselineCNN,
    },
    {
        "name": "ImprovedCNN+SE",
        "ckpt": "best_improved.pt",
        "report": "classification_report_improved.csv",
        "history": "history_improved.csv",
        "color": "#54A24B",
        "model_cls": ImprovedCNN,
    },
]


def load_row(cfg: dict) -> dict:
    """从 checkpoint / 分类报告 / 训练历史中汇总一个模型的指标。"""
    checkpoint = torch.load(OUTPUT_DIR / cfg["ckpt"], map_location="cpu",
                            weights_only=False)
    report = pd.read_csv(OUTPUT_DIR / cfg["report"], index_col=0)
    history = pd.read_csv(OUTPUT_DIR / cfg["history"])

    # 参数量直接由模型结构统计，避免硬编码
    params = count_parameters(cfg["model_cls"](num_classes=5))

    return {
        "model": cfg["name"],
        "params": params,
        "params_M": round(params / 1e6, 3),
        "best_epoch": checkpoint.get("epoch"),
        "best_val_acc": round(float(checkpoint.get("best_val_acc")), 4),
        # classification_report 中 accuracy 行的 f1-score 列就是整体准确率
        "test_acc": round(float(report.loc["accuracy", "f1-score"]), 4),
        "macro_f1": round(float(report.loc["macro avg", "f1-score"]), 4),
        "weighted_f1": round(float(report.loc["weighted avg", "f1-score"]), 4),
        "train_time_min": round(float(history["time_sec"].sum()) / 60, 1),
    }


def main():
    rows = [load_row(cfg) for cfg in MODELS]
    df = pd.DataFrame(rows)

    csv_path = OUTPUT_DIR / "model_comparison.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    print("===== 模型对比表 =====")
    print(df.to_string(index=False))
    print("\n已保存:", csv_path)

    # ---------- 画 2×2 柱状图 ----------
    metrics = [
        ("test_acc", "Test Accuracy", "{:.2%}"),
        ("macro_f1", "Macro-F1", "{:.2%}"),
        ("params_M", "Parameters (M)", "{:.2f} M"),
        ("train_time_min", "Train Time (min)", "{:.1f} min"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    names = [r["model"] for r in rows]
    colors = [cfg["color"] for cfg in MODELS]

    for ax, (col, title, fmt) in zip(axes.flat, metrics):
        values = [r[col] for r in rows]
        bars = ax.bar(names, values, color=colors, width=0.55)
        ax.set_title(title, fontsize=12)
        ax.set_ylim(0, max(values) * 1.20)
        ax.grid(axis="y", alpha=0.3)
        ax.tick_params(axis="x", labelsize=9)

        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    fmt.format(value), ha="center", va="bottom", fontsize=10)

    plt.tight_layout()
    png_path = OUTPUT_DIR / "model_comparison.png"
    plt.savefig(png_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("已保存:", png_path)


if __name__ == "__main__":
    main()
