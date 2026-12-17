# DABMatch

DABMatch 是一个面向自定义数据集的**半监督多标签图像分类**项目。它利用少量有标签图像和其余无标签图像训练 ResNet + ML-GCN 分类器。仓库提供训练、评估、基准与消融实验，以及 Grad-CAM 可视化。

## 快速开始

### 安装依赖

建议使用 Python 3.12 和独立的虚拟环境。在仓库根目录执行以下命令。

```bash
python -m pip install -r requirements.txt
```

训练支持 CPU 和 CUDA。使用 GPU 训练时，请安装支持 CUDA 的 PyTorch 和与之匹配的 torchvision。

### 准备数据

请自行准备图像与标注，并将数据集放在默认目录 `dataset/custom_multi_grouped/`，或修改 [主配置](configs/dabmatch.yaml) 中的 `data_dir`。仓库通过 [`.gitignore`](.gitignore) 忽略 `dataset/` 和 `outputs/`，模型权重由训练生成。

```text
dataset/custom_multi_grouped/
└── data/
    ├── train/
    ├── val/
    ├── test/
    ├── category.json
    ├── train_anno.json
    ├── val_anno.json
    └── test_anno.json
```

`category.json` 将类别名映射到从 `0` 开始的连续 ID。

```json
{
  "cat": 0,
  "dog": 1
}
```

三个 `*_anno.json` 文件使用同一种格式。`file_name` 相对于对应的图像子目录，`labels` 列出图像包含的类别 ID。

```json
[
  {"file_name": "sceneA-0001.jpg", "labels": [0, 1]},
  {"file_name": "sceneA-0002.jpg", "labels": [1]}
]
```

`train_anno.json` 包含全部训练图像及其标注。程序按 `labeled_ratio` 划分训练集，并在读取无标签子集时隐藏其标签。默认 `split_mode: by_prefix` 按文件名第一个 `-` 之前的前缀分组，每组至少保留一张有标签图像。文件名缺少共享前缀时，可设置 `split_mode: random`，在整个训练集上随机划分。

使用 GloVe 时，将按类别 ID 排列的 `[类别数, 300]` 嵌入矩阵保存为数据集根目录下的 `custom_glove_word2vec.pkl`，并在配置中更新 `inp_file`。也可设置 `embedding: random` 使用随机类别嵌入。

### 训练

主配置使用 ResNet-101、448 × 448 输入、BCE 监督损失和 `labeled_ratio: 0.2`。使用自己的数据时，将 `num_classes` 改为 `category.json` 中的类别数。训练按完整批次读取数据，小规模半监督实验可调低 `batch_size` 和 `uratio`，使有标签子集至少有 `batch_size` 张图像，无标签子集至少有 `batch_size * uratio` 张图像。

```bash
python train.py --c configs/dabmatch.yaml
```

默认运行目录为 `outputs/freematch_mlgcn/`，由配置中的 `save_dir` 和 `save_name` 决定。

| 文件 | 内容 |
| --- | --- |
| `best.pth` | 周期验证中按验证集 mAP 选出的最佳检查点 |
| `final.pth` | 训练结束时保存的权重和验证、测试指标。存在 `best.pth` 时使用其权重 |
| `train.log` | 训练与验证日志 |
| `reproducibility.json` | 软件与硬件环境、随机种子、确定性设置和数据划分指纹 |

### 评估

评估脚本从检查点恢复模型设置与数据路径，默认使用 EMA 权重。请确保训练时的数据路径仍可访问。

```bash
python evaluate.py --checkpoint outputs/freematch_mlgcn/final.pth --phase val
python evaluate.py --checkpoint outputs/freematch_mlgcn/final.pth --phase test
```

结果写入检查点同目录下的 `metrics_val.csv` 和 `metrics_test.csv`，包含 mAP、Macro-F1、Micro-F1、Hamming loss 和逐类指标。离散预测默认使用 `0.5` 的概率阈值，可通过 `--threshold` 调整。

## 方法概览

- ResNet 提取图像特征，ML-GCN 用**标签共现图**和类别嵌入生成分类权重。每次训练仅以本次有标签子集重建标签图，并在数据集根目录写入 `custom_adj.pkl`、`labeled_anno.json` 和 `labeled_adj_manifest.json`。独立评估从检查点恢复对应的标签图。
- 默认的 `cap` 模式受 CAP 启发，根据有标签子集的类别频率和近期教师预测的分位数，为各类计算**正、负阈值**。达到或超过正阈值时选为正伪标签，达到或低于负阈值时选为负伪标签，中间区域忽略。配置 `pseudo_threshold_mode: fixed` 可使用固定双阈值。
- 有标签图像使用 BCE 或 ASL。**指数滑动平均（EMA）教师**从无标签图像的弱增强视图生成伪标签，学生模型对强增强视图进行预测。无标签损失由置信度加权的逐类 BCE 一致性损失和基于 FreeMatch 的熵正则项组成，默认采用软伪标签。

## 实验与对照

### 基准与消融

`run_experiments.py` 提供全监督、部分标签监督、DABMatch、分类头消融和标注比例实验。先查看实验列表，再选择要运行的组合。

```bash
python run_experiments.py --dry
python run_experiments.py --only A_sup_mlgcn_bce,C_ssl_mlgcn,D_ssl_mlgcn --out_csv outputs/experiments_summary.csv
```

上述组合在默认主配置下比较全监督 ML-GCN + BCE、DABMatch + BCE 和 DABMatch + ASL。主配置启用 `deterministic` 并设置 `seed: 42`。复现实验时请保留数据及标注顺序、配置、权重初始化和依赖版本，使用不同的 `save_name` 保留各次运行记录。

### 半监督方法对照

多标签对照包含 FixMatch、CAP、DiCaP、D2L+MAT、BBAM、PCLP、Mean Teacher 和 FreeMatch，默认继承 DABMatch 的主配置。方法差异和运行选项详见 [多标签对照文档](ssl_baselines/README.md)。

```bash
python -m ssl_baselines.run --methods fixmatch cap mean_teacher
```

独立的单标签 FreeMatch 使用 [单标签配置](configs/freematch_single_label.yaml)。该入口使用单标签数据，标注中同时包含整数 `label` 和只含该类别 ID 的 `labels`。

```bash
python -m single_label.train_single_label --config configs/freematch_single_label.yaml
```

## Grad-CAM 可视化

`visualize_gradcam.py` 可在验证集上生成真阳性、假阳性和假阴性的热图，也可解释单张图像。`--classes` 接受 `category.json` 中的类别名或类别 ID，示例使用类别 `0`。

```bash
python visualize_gradcam.py --checkpoint outputs/freematch_mlgcn/final.pth --phase val --classes 0 --auto-compare --max-events-per-type 5
python visualize_gradcam.py path/to/image.jpg --checkpoint outputs/freematch_mlgcn/final.pth --mode class --classes 0 --auto-compare
```

`--auto-compare` 选择目标类别之外得分最高的类别，生成对比类别和两者 logit 差值的热图。结果默认保存在检查点目录下的 `gradcam_<phase>/`，也可用 `--output-dir` 指定新目录或空目录。产物包含热图、运行摘要 `summary.json` 和逐样本记录 `samples.csv`。数据集评估模式另存逐类难度排名 `class_ranking.csv`。

## 仓库结构

| 路径 | 用途 |
| --- | --- |
| [`configs/`](configs/) | DABMatch 和单标签 FreeMatch 配置 |
| [`data/`](data/) | 多标签数据加载与尾类选择 |
| [`mlgcn/`](mlgcn/) | DABMatch、ML-GCN、损失函数、评估指标与 Grad-CAM |
| [`train.py`](train.py)、[`evaluate.py`](evaluate.py) | 多标签训练与独立评估 |
| [`run_experiments.py`](run_experiments.py) | 基准、消融实验与汇总 |
| [`visualize_gradcam.py`](visualize_gradcam.py) | 分类 Grad-CAM |
| [`ssl_baselines/`](ssl_baselines/) | 多标签半监督对照实现 |
| [`single_label/`](single_label/) | 独立的单标签 FreeMatch 实现 |

## 参考实现

- FreeMatch 半监督框架与熵正则。[Semi-supervised-learning](https://github.com/microsoft/Semi-supervised-learning)
- ML-GCN 多标签分类模型与标签关系图。[ML-GCN](https://github.com/megvii-research/ML-GCN)
- ASL 多标签非对称损失。[ASL](https://github.com/Alibaba-MIIL/ASL)
- CAP 类别先验与伪标签选择。[SSMLL-CAP](https://github.com/xiemk/SSMLL-CAP)
