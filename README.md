# FreeMatch + ML-GCN + ASL —— 半监督多标签图像分类

本项目将三个开源工作整合为一个**可运行的半监督多标签分类流水线**，用于您的私有数据集
`D:\CV\custom_muti`：

| 组件 | 来源 | 在本项目中的角色 |
|------|------|------------------|
| **FreeMatch** | [microsoft/Semi-supervised-learning](https://github.com/microsoft/Semi-supervised-learning.git) | 半监督训练算法（自适应每类阈值 + EMA teacher + 熵正则） |
| **ML-GCN** | [megvii-research/ML-GCN](https://github.com/megvii-research/ML-GCN.git) | 多标签分类模型（ResNet + 标签相关性图 GCN 头） |
| **ASL** | [Alibaba-MIIL/ASL](https://github.com/Alibaba-MIIL/ASL.git) | 多标签损失函数（不对称聚焦 + 硬裁剪） |

三个开源库没有直接提供"半监督多标签"的组合，因此本项目**提取它们各自的核心逻辑**，
在一个独立、自包含的代码框架（不依赖庞大的 semilearn 运行环境）中完成集成，并在 4 GB 显存的
RTX 3050 Laptop 上做了适配。

---

## 1. 快速开始

```bash
# 1) 安装依赖（建议 Python 3.12 与 CUDA 版 PyTorch）
pip install -r requirements.txt

# 2) 确认数据集位于 dataset/custom_muti（含 data/train、data/val、data/test 及对应标注）

# 3) 训练（默认 ResNet-50、ASL、FreeMatch，labeled_ratio=0.2）
python train.py --c configs/freematch_mlgcn.yaml

# 4) 在验证集评估已保存的模型
python evaluate.py --checkpoint outputs/freematch_mlgcn/best.pth --phase val

# 5) 在独立测试集评估
python evaluate.py --checkpoint outputs/freematch_mlgcn/best.pth --phase test
```

> 若使用更高分辨率（`configs/freematch_mlgcn_resnet50_384.yaml`，384×384）请配合小 batch。
> 更多调参见 [docs/04_训练与验证.md](docs/04_训练与验证.md)。

---

## 2. 目录结构

```
free_mlgcn/
├── README.md                     # 本文件
├── requirements.txt
├── train.py                      # 统一训练脚本（加载/模型/损失/FreeMatch/验证/早停）
├── evaluate.py                   # 统一评估脚本（mAP / F1 等，输出 CSV）
├── visualize_gradcam.py          # 分类 TP/FP/FN 与单图 Grad-CAM 可视化
├── analyze_classification_errors.py # 多标签分类错误分析与逐图报告
├── run_experiments.py            # 一键跑基准 + 消融矩阵并汇总
├── mlgcn/                        # 核心库
│   ├── models.py                 #   ML-GCN + ResNet GAP/GMP 基线（可配置 backbone）
│   ├── losses.py                 #   ASL / ASL-Soft / BCE
│   ├── freematch.py              #   FreeMatch 多标签核心 + EMA teacher
│   ├── gradcam.py                #   多标签 Grad-CAM 与难例选择工具
│   ├── analysis.py               #   可视化/错误分析共享的严格加载与判定工具
│   └── metrics.py                #   mAP / macro-micro F1 / hamming
├── data/
│   ├── custom_dataset.py         # MultiLabelDataset（含 SSL 标签隐藏）+ collate_fn
│   └── rare_class_selection.py  # 按原始有标签训练集选择稀有类
├── configs/                      # 训练配置（YAML）
│   ├── freematch_mlgcn_resnet50.yaml
│   ├── freematch_mlgcn_resnet50_384.yaml
│   └── ablation/                 #  基准 / 消融配置
└── docs/                         # 说明文档
    ├── 01_可行性分析.md
    ├── 02_数据准备与数据加载器.md
    ├── 03_模型与算法集成.md
    ├── 04_训练与验证.md
    └── 05_消融实验与基准.md
```

---

## 3. 核心机制（一句话版）

1. **数据**：实体训练/验证/测试集约按 7:2:1 划分；训练集再按 `labeled_ratio` 隐藏部分标签，其余作为`无标签`子集。
2. **模型**：ML-GCN 用 ResNet 提取特征，每次训练都由本次 labeled 子集重新构造标签图，再结合 GloVe 词向量（`custom_glove_word2vec.pkl`）经 GCN 生成分类权重。
3. **损失**：有标签可选 ASL/BCE；无标签统一用弱增强伪标签与强增强预测之间的 soft BCE（float32、逐元素计算），并叠加 FreeMatch 熵正则。固定教师软目标时，soft BCE 与逐类 Bernoulli KL 对学生的梯度相同。
4. **阈值**：训练默认使用 CAP 启发的逐类正/负双阈值。只从 labeled 子集估计类别频率，用最近 2048 条无标签教师预测计算逐类分位数；`p >= tau_pos[c]` 选正标签，`p <= tau_neg[c]` 选负标签，中间区域忽略。默认另限制 `tau_pos >= 0.95`、`tau_neg <= 0.05`，支持 `pseudo_threshold_mode: fixed` 做固定双阈值对照。
5. **教师**：训练迭代中 EMA teacher 使用 `train()`；周期验证时临时切换为 `eval()`，结束后恢复学生和教师各自原来的模式，使本轮剩余迭代继续使用训练状态。验证异常时也会恢复模式。

默认 `hard_label: False`，软伪标签为 `sigmoid(teacher_logits / T)`，选择掩码使用未加温度的概率；设为 `True` 时正目标为 1、负目标为 0。无监督损失对正、负两侧分别归一化后求平均；负侧用 `(1-p)^conf_pow` 加权，类别平衡只应用于正侧。旧 `asl_soft_gamma_neg/pos` 仅兼容读取，旧单侧阈值参数不再控制伪标签选择。训练双阈值不改变验证/测试的决策阈值。

阈值公式、参数解释、论文来源和复现实验命令见 [双阈值伪标签说明](docs/09_双阈值伪标签.md)。这是结合现有 FreeMatch 训练框架的 CAP 启发适配，包含在线分布估计和保守边界，并非原版 CAP 的完整复现。

GCN 每次训练都直接使用 `lb_loader.dataset.img_list` 重建标签图，只统计本次 labeled 子集；无论配置中的 `adj_file` 是否存在，都不读取旧图。新图覆盖保存在当前数据集根目录（`data_dir`）的 `custom_adj.pkl`，同时更新 `labeled_anno.json` 和 `labeled_adj_manifest.json`，并将运行时 `args.adj_file` 指向新图。改变标注比例、随机种子或切分方式后，生成的图和来源记录会随实际 labeled 子集更新。程序不修改 YAML 配置。

图矩阵及参数的指纹随 checkpoint 保存，续训和加载最佳模型时核对实际图以及 student/EMA 的 `A`、`adj`。上一版 checkpoint 可继续使用其 labeled 来源指纹和图矩阵校验；缺少两种来源信息的旧 GCN checkpoint 需要重新训练。独立评估仍从 checkpoint 还原其历史图。

训练默认启用 `deterministic: True`：关闭 cuDNN 算法测速，要求 PyTorch 使用确定性算子，
并在 CUDA 初始化前设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8`（已有环境值优先）。
ML-GCN/GMP 的全局最大池化使用空间最大值归约，保留有限输入下首个最大值的梯度规则，
避开 `adaptive_max_pool2d_backward_cuda` 的确定性限制；输出形状和 checkpoint 参数键保持兼容。
有标签、无标签、验证、测试加载器各自使用独立生成器；数据 worker 同步设置 Python、
NumPy 种子，稀有类过采样也有独立的采样生成器。数据增强仍随批次变化，相同环境与
相同执行过程下的重复运行会复用同一随机序列。

每次训练在运行目录写入 `reproducibility.json`，记录软件/硬件环境、随机种子、确定性
设置，以及各子集的成员和顺序指纹。比较两次实验时请使用不同 `save_name` 保留各自记录。
固定种子时，还需保持数据内容及标注顺序、模型与预训练权重、batch、worker 数量、AMP
和软件版本一致；跨硬件/版本不保证逐位相同，当前断点续训也不保证与不间断训练逐步一致。
独立生成器会改变旧版的批次随机序列，因此同一个 seed 的新版结果可能不同于旧版；
比较不同方法时应统一使用修改后的训练实现。

严格模式可能降低运行速度，遇到没有确定性实现的算子会报错。需要速度优先时可显式关闭：

```bash
python train.py --c configs/freematch_mlgcn.yaml --deterministic false
```

---

## 4. 支持的实验与配置

`configs/` 内已提供的 YAML 配置；`run_experiments.py --dry` 可列出全部实验：

| 实验 | 含义 |
|------|------|
| A / B | 全监督 ML-GCN + BCE / ASL（**基线**，用 100% 标签） |
| H | **弱监督基线**：ML-GCN + ASL，只用 `labeled_ratio=0.2` 的标签、**不用无标签**（对比 D 可得半监督增益） |
| C | FreeMatch + ML-GCN，损失换为 **BCE**（验证 ASL 的作用） |
| D | **完整方法**：FreeMatch + ML-GCN + ASL |
| E / F | **无图**（GAP）/ **无 GCN 头**（GMP）+ ASL（验证 ML-GCN 的作用） |
| G_ratio_* | `labeled_ratio` = 0.05 / 0.1 / 0.2 / 0.5（探究无标签数据量收益） |
| I | 稀有类采样基线 |

```bash
# 跑全部实验并汇总到 CSV
python run_experiments.py --base configs/freematch_mlgcn.yaml --out_csv results_summary.csv

# 只跑 A、B、D
python run_experiments.py --only A_sup_mlgcn_bce,B_sup_mlgcn_asl,D_ssl_mlgcn

# 稀有类采样基线
python run_experiments.py --only D_ssl_mlgcn,I_tail_sampler --out_csv tail_sampler_results.csv
```

---

## 5. 依赖与说明

- **PyTorch ≥ 2.0、torchvision ≥ 0.15**（图 / 嵌入加载、RandAugment 均依赖）。
- 图像归一化 mean/std 取私有数据集统计值（`DEFAULT_MEAN/STD`）。
- 代码在 `mlgcn/` 与 `data/` 中各自独立（`models/losses/freematch` 均不依赖 semilearn 框架），便于单独测试与二次开发。

---

## 6. 分类 Grad-CAM

`visualize_gradcam.py` 支持与检测分析工具相同的两种工作方式，但判定单位改为
“图像 × 目标类别”，适用于本项目的多标签分类输出。

数据集默认进入 `evaluation` 模式，逐类生成 TP、FP、FN 的 Grad-CAM：

```bash
python visualize_gradcam.py \
  --checkpoint outputs/freematch_mlgcn/best.pth \
  --phase val --classes container person \
  --result-types TP FP FN --auto-compare
```

省略 `--classes` 时，仍可按逐类 AP 自动选择 `--top-k` 个难分类别。默认输出全部所选
事件；调试时可用 `--max-images` 限制推理图像数，或用 `--max-events-per-type` 限制每类
每种结果的热图数量。`--compare-class` 会同时生成目标类别、对比类别以及
“目标 logit − 对比 logit”的 margin 热图；`--auto-compare` 则为每张图自动选择除目标外
logit 最高的类别。多标签类别可能真实共现，因此 margin 仅用于诊断，不代表二者互斥。

单张外部图片或普通类别解释使用 `class` 模式：

```bash
python visualize_gradcam.py path/to/image.jpg \
  --checkpoint outputs/freematch_mlgcn/best.pth \
  --mode class --classes container --auto-compare
```

默认解释与模型选择一致的 EMA 权重，并将 Grad-CAM 挂在 ResNet `layer4` 的最后一个
残差块；`--target-layer layer3` 可获得更高空间分辨率。指定 `--output-dir` 时目录必须为
新目录或空目录。主要产物为：

- `summary.json`：运行参数、各类 TP/FP/FN/TN 数量及逐事件生成状态。
- `class_ranking.csv`：当前分析数据上的逐类 AP、Precision、Recall 和难度排名。
- `samples.csv`：每个可视化事件的类别、概率、结果类型、panel 和 metadata 路径。
- `<类别>/tp|fp|fn/<图像>/`：目标、对比、margin 三联图，合并 panel 与逐事件 metadata。

自动难类应优先在验证集上选择；测试集只用于最终报告，避免用测试结果反向挑选类别。

---

## 7. 分类错误分析

`analyze_classification_errors.py` 是检测错误分析脚本的分类版。它对指定类别执行完整
数据集推理，以统一阈值将每个标签判定为 TP、FP、FN 或 TN；分类任务没有检测框、IoU
或定位错误。

```bash
python analyze_classification_errors.py \
  --checkpoint outputs/freematch_mlgcn/best.pth \
  --phase test --classes container person \
  --out-dir outputs/classification_errors
```

输出目录必须为新目录或空目录，包含：

- `details.csv`：逐图逐类的真值、预测、logit、概率、阈值边距和输出路径。
- `summary.json`：完整四格统计、每类 AP/Precision/Recall/F1 与整体数据集指标。
- `<类别>/tp|fp|fn/`：带分类信息条的完整原图；可用 `--result-types` 调整保存类型。
- `<类别>/meta/*.json|*.txt`：包括 TN 在内的每个图像-类别判定说明。
- `README.txt`：本次报告的阈值规则和目录含义。
