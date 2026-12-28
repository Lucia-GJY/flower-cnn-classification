# -*- coding: utf-8 -*-
"""
数据准备脚本：
把 flower_photos.parquet 转换成 ImageFolder 目录结构，
并按 8:1:1 划分训练集 / 验证集 / 测试集。

输入: data/flower_photos.parquet   （两列: image, label）
输出: data/split/{train,val,test}/{类别英文名}/*.jpg
      outputs/dataset_split.csv    （各子集各类别数量统计表，供写报告使用）

说明:
- 固定随机种子 RANDOM_STATE，保证每次运行划分结果一致，方便复现；
- 文件夹用英文类别名，避免中文路径在某些库中出现编码问题。
"""

from pathlib import Path
import io
import shutil

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

# ---------- 路径配置 ----------
ROOT = Path(__file__).resolve().parent.parent          # 项目根目录
DATA_FILE = ROOT / "data" / "flower_photos.parquet"    # 原始 parquet
SPLIT_DIR = ROOT / "data" / "split"                    # 转换后的图片目录
OUTPUT_DIR = ROOT / "outputs"                          # 统计表输出目录

# ---------- 类别映射 ----------
# parquet 里 label 是数字 0~4，这里对应成英文文件夹名
CLASS_NAMES = {
    0: "daisy",
    1: "dandelion",
    2: "roses",
    3: "sunflowers",
    4: "tulips",
}
# 中文名仅用于打印和统计表
CLASS_CN = {
    0: "雏菊",
    1: "蒲公英",
    2: "玫瑰",
    3: "向日葵",
    4: "郁金香",
}

RANDOM_STATE = 42  # 随机种子：固定后划分结果可复现


def save_image(image_field, save_path: Path):
    """从 parquet 的 image 字段取出图片，统一转成 RGB 的 JPEG 保存。"""
    # HuggingFace 的 image 列是 {'bytes': 图片二进制, 'path': 文件名}
    if isinstance(image_field, dict):
        raw_bytes = image_field["bytes"]
    else:
        raw_bytes = image_field

    # BytesIO 把二进制字节包装成文件对象，PIL 才能打开
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    img.save(save_path, format="JPEG", quality=95)


def main():
    print("正在读取 parquet ...")
    df = pd.read_parquet(DATA_FILE)
    print("共读取 %d 张图片" % len(df))

    # ---------- 第一步：按 10% 切出测试集 ----------
    # stratify=label 表示分层抽样，保证每个类别在各子集中比例一致
    train_val, test = train_test_split(
        df,
        test_size=0.10,
        random_state=RANDOM_STATE,
        stratify=df["label"],
    )

    # ---------- 第二步：从剩余 90% 中再切 10% 作为验证集 ----------
    # test_size=0.10/0.90 ≈ 0.1111，即验证集占 train_val 的 1/9，
    # 换算到全部数据约为 10%；最终 train/val/test ≈ 80%/10%/10%
    train, val = train_test_split(
        train_val,
        test_size=0.10 / 0.90,
        random_state=RANDOM_STATE,
        stratify=train_val["label"],
    )

    splits = {"train": train, "val": val, "test": test}

    # ---------- 重建输出目录，避免重复运行时旧文件残留 ----------
    if SPLIT_DIR.exists():
        shutil.rmtree(SPLIT_DIR)
    for split_name in splits:
        for en_name in CLASS_NAMES.values():
            (SPLIT_DIR / split_name / en_name).mkdir(parents=True, exist_ok=True)

    # ---------- 逐张保存图片并统计数量 ----------
    summary_rows = []
    for split_name, part in splits.items():
        counts = {en_name: 0 for en_name in CLASS_NAMES.values()}

        # iterrows 遍历每一行；idx 是原始行号，用来给图片起唯一文件名
        for idx, row in part.iterrows():
            label = int(row["label"])
            en_name = CLASS_NAMES[label]
            file_name = f"{en_name}_{idx:05d}.jpg"
            save_path = SPLIT_DIR / split_name / en_name / file_name
            save_image(row["image"], save_path)
            counts[en_name] += 1

        total = sum(counts.values())
        print(f"\n[{split_name}] 共 {total} 张")
        for label, en_name in CLASS_NAMES.items():
            cn_name = CLASS_CN[label]
            print(f"    {en_name:<11s}({cn_name}): {counts[en_name]} 张")
            summary_rows.append({
                "split": split_name,
                "class_en": en_name,
                "class_cn": cn_name,
                "count": counts[en_name],
            })

    # ---------- 保存划分统计表（写报告可直接用） ----------
    OUTPUT_DIR.mkdir(exist_ok=True)
    summary_df = pd.DataFrame(summary_rows)
    csv_path = OUTPUT_DIR / "dataset_split.csv"
    # utf-8-sig 让 Excel 打开中文不乱码
    summary_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    print("\n划分统计表已保存:", csv_path)
    print("图片目录:", SPLIT_DIR)


if __name__ == "__main__":
    main()
