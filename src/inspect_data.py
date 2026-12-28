# -*- coding: utf-8 -*-
"""
数据检查脚本：查看 flower_photos.parquet 的结构。
作用：
1. 看有哪些列、每列是什么类型；
2. 看一共有多少张图片、每个类别有多少张；
3. 看第一张图片的格式、尺寸等基本信息。
"""

from pathlib import Path
import io

import pandas as pd
from PIL import Image

# 项目根目录 = 本文件(src/)的上一级
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "flower_photos.parquet"

# 数据集官方类别编号（来自 HuggingFace 数据集说明）
CLASS_NAMES = {
    0: "daisy(雏菊)",
    1: "dandelion(蒲公英)",
    2: "roses(玫瑰)",
    3: "sunflowers(向日葵)",
    4: "tulips(郁金香)",
}


def main():
    print("数据文件:", DATA_PATH)
    print("文件大小: %.1f MB" % (DATA_PATH.stat().st_size / 1024 / 1024))

    # 读取 parquet（pandas 底层调用 pyarrow 引擎）
    df = pd.read_parquet(DATA_PATH)

    print("\n========== 1. 表格基本信息 ==========")
    print("图片总数(行数):", len(df))
    print("列名:", list(df.columns))
    print("\n每列数据类型:")
    print(df.dtypes)

    print("\n========== 2. 类别分布 ==========")
    if "label" in df.columns:
        counts = df["label"].value_counts().sort_index()
        for label, num in counts.items():
            name = CLASS_NAMES.get(int(label), str(label))
            print(f"  类别 {label} {name}: {num} 张")

    print("\n========== 3. 第一张图片的存储形式 ==========")
    first = df.iloc[0]
    print("该行的列:", list(first.index))
    img_field = first["image"]
    print("image 字段的 Python 类型:", type(img_field))

    # HuggingFace 的 image 列常见两种形式：
    #   形式A: {'bytes': b'...', 'path': '...'}（字典）
    #   形式B: 直接是图片二进制 bytes
    raw_bytes = None
    if isinstance(img_field, dict):
        print("字典包含的键:", list(img_field.keys()))
        raw_bytes = img_field.get("bytes")
    elif isinstance(img_field, (bytes, bytearray)):
        raw_bytes = img_field
    else:
        # 兼容 pyarrow 结构体等情况，尝试转成字典
        try:
            img_dict = dict(img_field)
            print("转换为字典后的键:", list(img_dict.keys()))
            raw_bytes = img_dict.get("bytes")
        except Exception as e:
            print("无法解析 image 字段:", e)

    if raw_bytes is not None:
        img = Image.open(io.BytesIO(raw_bytes))
        print("图片格式:", img.format)
        print("图片尺寸(宽, 高):", img.size)
        print("颜色模式:", img.mode)
        print("二进制大小: %.1f KB" % (len(raw_bytes) / 1024))


if __name__ == "__main__":
    main()
