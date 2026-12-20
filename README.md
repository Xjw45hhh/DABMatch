# DABMatch

DABMatch 是一个面向地下矿井场景的**半监督多标签图像分类**项目。模型采用 ResNet 提取图像特征，通过 ML-GCN 建模类别之间的关联，并结合类别自适应正负双阈值、EMA 教师、置信度加权一致性损失和熵正则化，利用少量有标签图像与大量无标签图像进行训练。

## 1. 准备环境

建议使用 Python 3.12 和独立的虚拟环境。在仓库根目录安装依赖。

```bash
python -m pip install -r requirements.txt
```

主要依赖包括 PyTorch（`torch>=2.0`）、torchvision（`>=0.15`）、NumPy、Pillow、scikit-learn、SciPy、PyYAML 和 pandas。训练支持 CPU 和 CUDA，推荐使用 CUDA GPU。使用 GPU 时请根据 CUDA 环境安装匹配的 PyTorch 和 torchvision。

## 2. 数据准备

### 2.1 数据集下载

数据集通过百度网盘提供，下载链接如下。

| 数据集                                                                           | 说明              |
|:-----------------------------------------------------------------------------:|:---------------:|
| [DABMatch 多标签分类数据集](https://pan.baidu.com/s/1RZW8cwJUyB7iHOCKh3WOoQ?pwd=9pvs) | 本项目训练、验证和测试所用数据 |
| 参考数据集（[MUSeg](https://pan.baidu.com/s/1DMEgVCwo8WreIzVoVSq1SA?pwd=b2qr)）      | 参考数据            |

项目默认使用 `custom_multi_grouped` 数据集，共包含 15 个类别和 3,160 张图像，其中训练集 2,212 张、验证集 632 张、测试集 316 张。图像及多标签标注依据 MUSeg 的 RGB 图像与语义标注整理，原始数据公开于 [Figshare](https://doi.org/10.6084/m9.figshare.28749098.v2)。

### 2.2 数据结构

将本项目数据集解压至仓库根目录下的 `dataset/`，目录结构如下。

```text
dataset/
└── custom_multi_grouped/
    ├── custom_glove_word2vec.pkl
    └── data/
        ├── train/              # 训练图像
        ├── val/                # 验证图像
        ├── test/               # 测试图像
        ├── category.json       # 类别映射
        ├── train_anno.json     # 训练集标注
        ├── val_anno.json       # 验证集标注
        └── test_anno.json      # 测试集标注
```

如需使用其他多标签数据集，请修改 [`configs/dabmatch.yaml`](configs/dabmatch.yaml) 中的 `data_dir`、`inp_file` 和 `num_classes`。

### 2.3 标注格式

`category.json` 将类别名映射为从 `0` 开始的连续类别 ID，例如以下格式。

```json
{
  "anchoring equipment": 0,
  "cable": 1,
}
```

各数据划分的 `*_anno.json` 采用相同的多标签标注格式，`file_name` 为相对于对应图像子目录的文件名，`labels` 为图像包含的类别 ID 列表。

```json
[
  {"file_name": "sceneA-0001.jpg", "labels": [0, 1]},
  {"file_name": "sceneA-0002.jpg", "labels": [1]}
]
```

`train_anno.json` 包含全部训练图像的标注。程序根据 `labeled_ratio` 自动划分有标签和无标签子集，并在训练时隐藏无标签子集的标注。默认设置为 `labeled_ratio: 0.2`、`split_mode: by_prefix`，按文件名第一个 `-` 之前的前缀分组抽样，每组至少保留一张有标签图像。

`custom_glove_word2vec.pkl` 保存按类别 ID 排列的 `[类别数, 300]` GloVe 嵌入矩阵。训练时程序依据有标签子集重新构建类别共现图，并自动生成 `custom_adj.pkl`、`labeled_anno.json` 以及 `labeled_adj_manifest.json`。

## 3. 仓库结构

```text
DABMatch/
├── configs/                         # DABMatch 及单标签 FreeMatch 配置
│   └── dabmatch.yaml                # DABMatch 主配置文件
├── data/                            # 多标签数据加载和尾类选择
├── dataset/                         # 数据集存放目录
├── mlgcn/
│   ├── dabmatch.py                  # DABMatch 半监督训练算法
│   ├── models.py                    # ResNet 与 ML-GCN 分类模型
│   ├── pseudo_label.py              # 类别自适应正负伪标签选择
│   ├── losses.py                    # 损失函数
│   ├── metrics.py                   # 多标签评价指标
│   ├── gradcam.py                   # Grad-CAM 可视化实现
│   └── analysis.py                  # 模型及数据分析
├── outputs/                         # 训练权重、日志与可视化结果
├── single_label/                    # 单标签 FreeMatch 实现
├── ssl_baselines/                   # 多标签半监督对照方法
├── train.py                         # 模型训练入口
├── evaluate.py                      # 独立评估入口
├── visualize_gradcam.py             # Grad-CAM 可视化入口
├── run_experiments.py               # 实验管理与结果汇总
├── requirements.txt                # Python 依赖列表
└── README.md
```

`dataset/` 和 `outputs/` 由 [`.gitignore`](.gitignore) 忽略，请按数据准备及训练权重章节创建对应目录。

## 4. 训练模型

以下命令均在仓库根目录执行。

### 4.1 模型训练

使用默认配置训练 DABMatch，监督损失为 BCE，有标签训练数据比例为 20%。

```bash
python train.py --c configs/dabmatch.yaml
```

也可通过命令行指定 GPU、学习率及运行目录，命令行参数优先于 YAML 中的对应配置。

```bash
python train.py --c configs/dabmatch.yaml --gpu 0 --lr 0.005 --save_name dabmatch_run
```

默认输出目录为 `outputs/freematch_mlgcn/`，由 `save_dir` 和 `save_name` 决定。

| 文件                     | 内容                                 |
| ---------------------- | ---------------------------------- |
| `best.pth`             | 根据验证集 mAP 保存的最佳模型检查点               |
| `final.pth`            | 训练结束时保存的模型权重及验证、测试指标，存在最佳检查点时使用其权重 |
| `train.log`            | 训练与验证日志                            |
| `reproducibility.json` | 随机种子、软件与硬件环境及数据划分指纹                |

训练小规模数据集时，可适当减小 `batch_size` 和 `uratio`，确保有标签子集至少能组成一个 `batch_size` 的批次，半监督训练中的无标签子集至少能组成一个 `batch_size * uratio` 的批次。

### 4.2 模型评估

分别在验证集和测试集上评估训练好的模型。

```bash
python evaluate.py --checkpoint outputs/freematch_mlgcn/final.pth --phase val
python evaluate.py --checkpoint outputs/freematch_mlgcn/final.pth --phase test
```

评估脚本从检查点恢复模型配置和数据路径，默认使用 EMA 权重。使用下载的权重时，请准备相同类别顺序及目录结构的数据集，并将 `--checkpoint` 替换为对应的权重路径。可通过 `--threshold` 调整多标签预测的概率阈值（默认 `0.5`）。

评估结果包含 mAP、Macro-F1、Micro-F1、Hamming loss、尾类指标及逐类指标，默认保存为检查点所在目录的 `metrics_val.csv` 和 `metrics_test.csv`。

### 4.3 Grad-CAM 可视化

对验证集中的目标类别生成 Grad-CAM 热图，分析真阳性（TP）、假阳性（FP）及假阴性（FN）样本。

```bash
python visualize_gradcam.py --checkpoint outputs/freematch_mlgcn/final.pth --phase val --classes 0 --auto-compare --max-events-per-type 5
```

也可对单张图像进行可视化（将 `path/to/image.jpg` 替换为实际图像路径）。

```bash
python visualize_gradcam.py path/to/image.jpg --checkpoint outputs/freematch_mlgcn/final.pth --mode class --classes 0 --auto-compare
```

常用可视化参数如下。

| 参数                      | 说明                                   |
| ----------------------- | ------------------------------------ |
| `--phase`               | 数据划分，可选 `train`、`val` 或 `test`       |
| `--classes`             | 目标类别，可使用类别名称或 ID                     |
| `--auto-compare`        | 选择目标类别之外得分最高的类别，同时生成对比类别和 logit 差值热图 |
| `--max-events-per-type` | 限制每个类别、每种预测结果的可视化样本数量                |
| `--target-layer`        | 目标卷积层，可选 `layer3` 或 `layer4`（默认）     |
| `--data-dir`            | 指定数据集根目录，单图模式也需要原类别映射文件              |
| `--output-dir`          | 指定一个新目录或空目录保存结果                      |

默认结果保存在检查点目录的 `gradcam_<phase>/` 下，包括热图、`summary.json`、`samples.csv` 和数据集评估模式下的逐类难度排名 `class_ranking.csv`。

## 5. 训练权重

本项目典型训练权重采用 ResNet-101 + ML-GCN，计划在百度网盘提供下载。权重对应的训练方式和存放路径如下。

| 编号     | 模型                            | 有标签数据比例 | 模型权重                                                                               |
|:------:|:-----------------------------:|:-------:|:----------------------------------------------------------------------------------:|
| A      | 全监督 ML-GCN + BCE              | 100%    | [A_sup_mlgcn_bce](https://pan.baidu.com/s/1sCdmf_b7JAX-aypy0a4PCg?pwd=fnbc)        |
| C      | DABMatch + BCE                | 20%     | [C_ssl_baseline_bce](https://pan.baidu.com/s/1sCdmf_b7JAX-aypy0a4PCg?pwd=fnbc)     |
| H      | 仅有标签子集训练的 ML-GCN + BCE        | 20%     | [H_weak_sup_grouped_bce](https://pan.baidu.com/s/1sCdmf_b7JAX-aypy0a4PCg?pwd=fnbc) |
| C_tail | DABMatch + BCE + tail_control | 20%     | [C_ssl_tail_control](https://pan.baidu.com/s/1sCdmf_b7JAX-aypy0a4PCg?pwd=fnbc)     |

下载后将各组 `best.pth` 或 `final.pth` 放入对应目录。以 C 组为例，权重可直接用于测试。

```bash
python evaluate.py --checkpoint outputs/C_ssl_baseline_bce/final.pth --phase test
```

## 6. 超参数

DABMatch 的主要超参数均可在 [`configs/dabmatch.yaml`](configs/dabmatch.yaml) 中修改。以下为当前默认配置的核心参数。

| 参数              | 默认值         | 说明                 |
|:---------------:|:-----------:|:------------------:|
| `img_size`      | 448         | 输入图像分辨率（448 × 448） |
| `backbone`      | `resnet101` | 特征提取网络             |
| `pretrained`    | `True`      | 使用 ImageNet 预训练权重  |
| `epochs`        | 120         | 最大训练轮数             |
| `batch_size`    | 8           | 有标签批次大小            |
| `uratio`        | 3           | 无标签批次大小为有标签批次的 3 倍 |
| `lr`            | 0.005       | 基础学习率              |
| `num_eval_iter` | 500         | 验证间隔（迭代步数）         |

## 7. 参考文献

1. Li, S., et al. (2025). [MUSeg: A multimodal semantic segmentation dataset for complex underground mine scenes](https://www.nature.com/articles/s41597-025-05493-9). *Scientific Data*.
2. He, K., Zhang, X., Ren, S., & Sun, J. (2016). [Deep Residual Learning for Image Recognition](https://openaccess.thecvf.com/content_cvpr_2016/papers/He_Deep_Residual_Learning_CVPR_2016_paper.pdf). CVPR.
3. Chen, Z.-M., Wei, X.-S., Wang, P., & Guo, Y. (2019). [Multi-Label Image Recognition With Graph Convolutional Networks](https://openaccess.thecvf.com/content_CVPR_2019/papers/Chen_Multi-Label_Image_Recognition_With_Graph_Convolutional_Networks_CVPR_2019_paper.pdf). CVPR. [ML-GCN 代码](https://github.com/megvii-research/ML-GCN)
4. Wang, Y., et al. (2023). [FreeMatch: Self-adaptive Thresholding for Semi-supervised Learning](https://openreview.net/pdf?id=PDrUPTXJI_A). ICLR. [FreeMatch 代码](https://github.com/microsoft/Semi-supervised-learning)
5. Xie, M.-K., et al. (2023). [Class-Distribution-Aware Pseudo-Labeling for Semi-Supervised Multi-Label Learning](https://proceedings.neurips.cc/paper_files/paper/2023/hash/5195825ee60d7efc1e42b7f3f3137040-Abstract.html). NeurIPS. [CAP 代码](https://github.com/xiemk/SSMLL-CAP)
6. Ridnik, T., et al. (2021). [Asymmetric Loss for Multi-Label Classification](https://openaccess.thecvf.com/content/ICCV2021/papers/Ridnik_Asymmetric_Loss_for_Multi-Label_Classification_ICCV_2021_paper.pdf). ICCV. [ASL 代码](https://github.com/Alibaba-MIIL/ASL)
7. Pennington, J., Socher, R., & Manning, C. D. (2014). [GloVe: Global Vectors for Word Representation](https://aclanthology.org/D14-1162/). EMNLP.
8. Selvaraju, R. R., et al. (2017). [Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization](https://openaccess.thecvf.com/content_ICCV_2017/papers/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.pdf). ICCV.
