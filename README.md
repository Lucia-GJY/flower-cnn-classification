# 基于改进 CNN 的花卉图像分类系统设计与实现

使用 PyTorch 实现的 5 类花卉图像分类项目，覆盖**数据处理 → 数据增强 → CNN 建模 → 训练评估 → 结果可视化 → 误差分析 → 模型改进对比**完整流程，在无独立显卡的 CPU 笔记本上即可运行。项目包含一个轻量基线模型 BaselineCNN，以及在其基础上加入 SE 通道注意力的改进模型 ImprovedCNN+SE，二者在完全相同的数据划分与训练设置下进行对比。

## 一、项目简介

- **数据集**：[Falah/Flowers_Classification](https://huggingface.co/datasets/Falah/Flowers_Classification)，共 3670 张花卉图片，5 个类别：

  | 编号  | 英文类别       | 中文  |
  | --- | ---------- | --- |
  | 0   | daisy      | 雏菊  |
  | 1   | dandelion  | 蒲公英 |
  | 2   | roses      | 玫瑰  |
  | 3   | sunflowers | 向日葵 |
  | 4   | tulips     | 郁金香 |

- **数据划分**：按 8:1:1 分层抽样（`random_state=42`，可复现），训练集 2936 张、验证集 367 张、测试集 367 张。

- **模型**：

  - **基线模型 BaselineCNN**：5 个卷积块（Conv + BatchNorm + ReLU + MaxPool）+ 全局平均池化 + 两层全连接，约 **1.01M**（1,013,509）个参数，测试集准确率 **74.11%**。
  - **改进模型 ImprovedCNN+SE**：在基线每个卷积块后加入 **SE 通道注意力模块**（Squeeze-and-Excitation），让网络自动学习各特征通道的重要程度；参数量仅增加约 2%（1,033,493），测试集准确率提升到 **79.56%**（+5.45 个百分点）。

- **数据增强**（仅训练集）：随机裁剪、水平翻转、随机旋转、颜色抖动；验证集和测试集只做固定缩放与中心裁剪。

## 二、目录结构

```
flower-cnn-classification/
├── data/                          # 数据集（体积大，不入库，按下方步骤自行生成）
│   ├── flower_photos.parquet      # 原始数据
│   └── split/{train,val,test}/<类别>/*.jpg
├── outputs/                      # 结果产物（csv/png 入库；*.pt 权重不入库）
│   ├── dataset_split.csv              # 各子集类别数量统计
│   ├── sample_batch.png               # 训练批次样例（数据增强自检）
│   ├── history_baseline.csv           # 基线逐轮训练指标
│   ├── training_curves.png            # 基线 loss / 准确率曲线
│   ├── best_baseline.pt               # 基线最佳权重（不入库，需自行训练生成）
│   ├── confusion_matrix.png           # 基线测试集混淆矩阵
│   ├── confusion_matrix.csv           # 基线混淆矩阵数值
│   ├── classification_report.csv      # 基线每类 precision / recall / F1
│   ├── test_predictions.csv           # 基线逐图预测明细
│   ├── history_improved.csv           # 改进模型逐轮训练指标
│   ├── training_curves_improved.png   # 改进模型 loss / 准确率曲线
│   ├── best_improved.pt               # 改进模型最佳权重（不入库）
│   ├── confusion_matrix_improved.png  # 改进模型混淆矩阵
│   ├── confusion_matrix_improved.csv
│   ├── classification_report_improved.csv
│   ├── test_predictions_improved.csv
│   ├── model_comparison.csv           # 基线 vs 改进 汇总对比表
│   └── model_comparison.png           # 基线 vs 改进 对比柱状图
├── src/
│   ├── inspect_data.py             # 检查 parquet 的数据结构与类别分布
│   ├── prepare_data.py             # parquet 转图片并按 8:1:1 划分
│   ├── dataset.py                  # ImageFolder、数据增强、DataLoader 与可视化自检
│   ├── model.py                    # BaselineCNN 基线模型
│   ├── train.py                    # 基线训练 / 验证 / 测试、保存模型、绘制曲线
│   ├── evaluate.py                 # 基线测试集评估（混淆矩阵 + 分类报告）
│   ├── se_module.py                # SE 通道注意力模块
│   ├── model_improved.py           # ImprovedCNN（基线 + SE）
│   ├── train_improved.py           # 改进模型训练（超参与基线一致）
│   ├── evaluate_improved.py        # 改进模型测试集评估
│   └── compare_models.py           # 汇总两个模型的对比表与对比图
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
python src/model_improved.py

# 3. 训练基线模型（正式实验 15 个 epoch）
python src/train.py --epochs 15

# 4. 评估基线模型：混淆矩阵、分类报告、逐图预测
python src/evaluate.py

# 5. 训练改进模型（BaselineCNN + SE，超参与基线完全一致）
python src/train_improved.py --epochs 15

# 6. 评估改进模型
python src/evaluate_improved.py

# 7. 生成基线 vs 改进的对比表和对比图
python src/compare_models.py
```

两个训练脚本都会在验证准确率创新高时保存权重，并在训练结束后加载最佳模型在测试集上评估；所有结果分别以 `baseline` / `improved` 命名，互不覆盖。

## 六、实验结果

### 6.1 总体对比

两个模型均在无独立显卡的 CPU 环境（16GB 内存）训练 15 个 epoch，使用相同的数据划分、数据增强、优化器（Adam，lr=1e-3）、批大小（32）和随机种子（42），**唯一区别是改进模型加入了 SE 注意力模块**，以保证对比公平。

| 模型             | 参数量              | 最佳验证准确率              | 测试集准确率       | Macro-F1     | Weighted-F1 | 训练耗时    |
| -------------- | ----------------:| --------------------:| ------------:| ------------:| -----------:| -------:|
| BaselineCNN    | 1.01M（1,013,509） | 79.56%（epoch 12）     | 74.11%       | 73.03%       | 73.80%      | 22.6 分钟 |
| ImprovedCNN+SE | 1.03M（1,033,493） | **80.38%（epoch 13）** | **79.56%**   | **79.26%**   | **79.49%**  | 27.0 分钟 |
| 变化             | +1.97%           | +0.82 pt             | **+5.45 pt** | **+6.23 pt** | +5.69 pt    | +4.4 分钟 |

> 验证集用于选择最佳权重；测试集 367 张图片全程未参与训练和调参，仅用于最终评估。完整数据见 `outputs/model_comparison.csv`。

![基线与改进模型对比柱状图](outputs/model_comparison.png)

### 6.2 训练曲线

**基线模型：**

![基线训练曲线](outputs/training_curves.png)

基线训练损失平稳下降；验证准确率在 epoch 12 达到峰值 79.56% 后小幅回落，存在轻微过拟合。由于训练集开启了随机数据增强，训练集准确率略低于验证集准确率属于正常现象。

**改进模型（+SE）：**

![改进模型训练曲线](outputs/training_curves_improved.png)

改进模型验证损失在 epoch 13 降至最低约 0.496，验证准确率达到峰值 80.38%；之后同样有小幅回落，但整体验证损失低于基线，训练准确率也更高（末轮 75.6% vs 基线 72.4%）。

### 6.3 混淆矩阵

**基线模型：**

![基线混淆矩阵](outputs/confusion_matrix.png)

**改进模型（+SE）：**

![改进模型混淆矩阵](outputs/confusion_matrix_improved.png)

左图为样本计数，右图为按真实类别归一化的比例（每一行之和为 1）。

### 6.4 分类报告

**基线模型：**

| 类别               | Precision | Recall | F1-score  | 测试样本数 |
| ---------------- | ---------:| ------:| ---------:| -----:|
| daisy 雏菊         | 60.5%     | 82.5%  | 69.8%     | 63    |
| dandelion 蒲公英    | 78.9%     | 83.3%  | **81.1%** | 90    |
| roses 玫瑰         | 80.0%     | 50.0%  | 61.5%     | 64    |
| sunflowers 向日葵   | 73.7%     | 80.0%  | 76.7%     | 70    |
| tulips 郁金香       | 81.4%     | 71.3%  | 76.0%     | 80    |
| **macro avg**    | 74.9%     | 73.4%  | 73.0%     | 367   |
| **weighted avg** | 75.5%     | 74.1%  | 73.8%     | 367   |

基线整体测试集准确率为 **74.11%（272/367）**。

**改进模型（+SE）：**

| 类别               | Precision | Recall    | F1-score  | 测试样本数 |
| ---------------- | ---------:| ---------:| ---------:| -----:|
| daisy 雏菊         | 87.3%     | 76.2%     | 81.4%     | 63    |
| dandelion 蒲公英    | 72.8%     | **92.2%** | 81.4%     | 90    |
| roses 玫瑰         | 73.3%     | 68.8%     | 71.0%     | 64    |
| sunflowers 向日葵   | 83.8%     | 81.4%     | **82.6%** | 70    |
| tulips 郁金香       | 85.7%     | 75.0%     | 80.0%     | 80    |
| **macro avg**    | 80.6%     | 78.7%     | 79.3%     | 367   |
| **weighted avg** | 80.3%     | 79.6%     | 79.5%     | 367   |

改进模型整体测试集准确率为 **79.56%（292/367）**。

### 6.5 结果分析

- **改进有效且代价很小**：加入 SE 后测试集准确率从 74.11% 提升到 79.56%（**+5.45 个百分点**），Macro-F1 提升 6.23 个百分点，而参数量仅增加 1.97%、训练时间增加约 4.4 分钟。
- **薄弱类别改善最明显**：基线最难的玫瑰 F1 从 61.5% 提升到 71.0%（召回率 50.0%→68.8%），雏菊 F1 从 69.8% 提升到 81.4%，说明注意力模块帮助模型更好地区分了颜色、花形相近的花朵。
- **泛化更稳定**：基线验证集准确率（79.56%）与测试集（74.11%）相差约 5.45 个百分点；改进模型两者分别为 80.38% 与 79.56%，仅相差约 0.82 个百分点。在本次实验中，SE 通道加权增强了有效特征、抑制了无关特征，模型在未见过的测试图片上表现更稳定。
- **仍存在的问题**：改进模型对蒲公英（dandelion）的召回率高达 92.2%，但精确率降到 72.8%，有 12 张玫瑰、10 张雏菊被误判为蒲公英，呈现一定的“过度预测蒲公英”倾向；玫瑰与蒲公英、郁金香之间的混淆仍需进一步处理。
- 逐张图片的预测类别、置信度与对错分别见 `outputs/test_predictions.csv` 与 `outputs/test_predictions_improved.csv`，混淆矩阵数值见对应的 `confusion_matrix*.csv`。

### 6.6 可继续优化的方向

1. **迁移学习**：使用 ImageNet 预训练的 MobileNetV3-small 作为特征提取器，在小样本数据集上通常收敛更快、准确率更高（需额外下载预训练权重）；
2. **更强的注意力**：在 SE（仅通道注意力）基础上尝试 CBAM（通道 + 空间注意力）；
3. **训练策略**：引入类别加权损失、标签平滑、学习率余弦退火，缓解类别间混淆与轻微过拟合；
4. **演示界面**：增加单张图片推理脚本，或用 Gradio 做一个可交互的花卉识别小页面。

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
- [scikit-learn 模型评估文档](https://scikit-learn.org/stable/modules/model_evaluation.html)
- Hu et al., *Squeeze-and-Excitation Networks*（SE 注意力原始论文，CVPR 2018）：https://arxiv.org/abs/1709.01507
- 后续改进参考：MobileNetV3、CBAM 注意力模块
