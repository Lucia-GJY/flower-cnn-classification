# 基于改进 CNN 的花卉图像分类系统

使用 PyTorch 实现的 5 类花卉图像分类项目，覆盖**数据处理 → 数据增强 → CNN 建模 → 训练评估 → 结果可视化**完整流程，并在无独立显卡的 CPU 笔记本上即可运行。后续将在基线模型基础上进行改进并对比。

## 一、项目简介

- **数据集**：[Falah/Flowers_Classification](https://huggingface.co/datasets/Falah/Flowers_Classification)，共 3670 张花卉图片，5 个类别：

  | 编号 | 英文类别 | 中文 |
  | --- | --- | --- |
  | 0 | daisy | 雏菊 |
  | 1 | dandelion | 蒲公英 |
  | 2 | roses | 玫瑰 |
  | 3 | sunflowers | 向日葵 |
  | 4 | tulips | 郁金香 |

- **数据划分**：按 8:1:1 分层抽样（`random_state=42`，可复现），训练集 2936 张、验证集 367 张、测试集 367 张。
- **模型**：
  - **基线模型 BaselineCNN**：5 个卷积块（Conv + BatchNorm + ReLU + MaxPool）+ 全局平均池化 + 两层全连接，约 **1.01M** 参数。
  - **改进模型**：进行中，计划采用迁移学习（MobileNetV3）或注意力机制（SE/CBAM），并与基线对比准确率、参数量和训练时间。
- **数据增强**（仅训练集）：随机裁剪、水平翻转、随机旋转、颜色抖动；验证集和测试集只做固定缩放与中心裁剪。

## 二、目录结构

```
flower-cnn-classification/
├── data/                     # 数据集（体积大，不入库，按下方步骤自行生成）
│   ├── flower_photos.parquet # 原始数据
│   └── split/{train,val,test}/<类别>/*.jpg
├── outputs/                  # 训练结果（csv/png 入库；*.pt 模型权重不入库）
├── src/
│   ├── inspect_data.py       # 检查 parquet 的数据结构与类别分布
│   ├── prepare_data.py       # parquet 转图片并按 8:1:1 划分
│   ├── dataset.py            # ImageFolder、数据增强、DataLoader 与可视化自检
│   ├── model.py              # BaselineCNN 基线模型
│   └── train.py              # 训练 / 验证 / 测试、保存模型、绘制曲线
├── .gitignore
├── requirements.txt
└── README.md
```

## 三、环境搭建

建议使用 Python 3.10 ~ 3.13。

```bash
# 1. 创建并激活虚拟环境
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1
# 若提示无法执行脚本，可先执行一次：
# Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

# 2. 安装 CPU 版 PyTorch（官方源）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 国内网络若官方源不通，可使用阿里云镜像（以 Windows + Python 3.13 为例）：
# pip install https://mirrors.aliyun.com/pytorch-wheels/cpu/torch-2.14.1%2Bcpu-cp313-cp313-win_amd64.whl
# pip install https://mirrors.aliyun.com/pytorch-wheels/cpu/torchvision-0.29.1%2Bcpu-cp313-cp313-win_amd64.whl

# 3. 安装其余依赖
pip install -r requirements.txt
```

## 四、数据准备

1. 下载数据集文件 `train-00000-of-00001-f7ada82a732cce2c.parquet`，重命名为 `flower_photos.parquet` 放到 `data/` 目录。

   下载地址（HuggingFace 国内镜像，可匿名访问）：

   ```text
   https://hf-mirror.com/datasets/Falah/Flowers_Classification/resolve/main/data/train-00000-of-00001-f7ada82a732cce2c.parquet
   ```

2. 检查数据并生成图片目录：

   ```bash
   python src/inspect_data.py
   python src/prepare_data.py
   ```

   运行后会在 `data/split/` 下生成 `train/val/test` 图片文件夹，并在 `outputs/dataset_split.csv` 输出各类别数量统计表。

## 五、快速开始

```bash
# 1. 数据加载自检：打印张量形状，并生成 outputs/sample_batch.png
python src/dataset.py

# 2. 模型自检：打印网络结构、输出形状和参数量
python src/model.py

# 3. 训练（默认 20 个 epoch，可指定轮数）
python src/train.py --epochs 15
```

训练过程中会：

- 每个 epoch 打印训练/验证的 loss 与准确率；
- 验证准确率创新高时保存权重到 `outputs/best_baseline.pt`；
- 训练结束后在测试集上做最终评估；
- 生成 `outputs/history_baseline.csv`（逐轮指标）和 `outputs/training_curves.png`（loss/准确率曲线）。

## 六、实验结果

> 以下结果在基线训练完成后补充。

| 模型 | 参数量 | 验证集准确率 | 测试集准确率 | 训练耗时 |
| --- | --- | --- | --- | --- |
| BaselineCNN | 约 1.01M | 待补充 | 待补充 | 待补充 |
| 改进模型 | 待补充 | 待补充 | 待补充 | 待补充 |

- 训练曲线：`outputs/training_curves.png`
- 混淆矩阵：待补充
- 分类报告（precision / recall / F1）：待补充

## 七、协作说明

本项目为两人合作作业，使用 GitHub 协作：

- `main` 分支保持可运行，功能开发建议在各自分支进行，完成后合并；
- 每次开始工作前先 `git pull`，完成一个小步骤就 `git commit` 并 `git push`；
- `data/`、`.venv/`、`outputs/*.pt` 已在 `.gitignore` 中排除，不要强行提交；
- 搭档克隆仓库后，按第三、四节自行搭建环境并准备数据。

## 八、参考资料

- 数据集：[Falah/Flowers_Classification - Hugging Face](https://huggingface.co/datasets/Falah/Flowers_Classification)
- [PyTorch 官方文档](https://pytorch.org/docs/stable/index.html)
- [torchvision.transforms 文档](https://pytorch.org/vision/stable/transforms.html)
- 后续改进参考：MobileNetV3、Squeeze-and-Excitation（SE）注意力机制
