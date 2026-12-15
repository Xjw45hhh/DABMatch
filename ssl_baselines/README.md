# DABMatch 多标签半监督方法对照

全部对比实现位于本文件夹，原 `train.py`、`mlgcn/`、`data/` 和主配置不做修改。训练适配器在当前进程中接入方法专用模型和损失，继续调用原训练循环，因此沿用数据增强、优化器、EMA 验证、评估表与检查点字段；方法专用监督损失在下文单独说明。八个实验分别在独立子进程顺序运行，释放上一个实验占用的模型和显存。

## 一条命令运行实验

只运行新增的三个原生半监督多标签方法：

```powershell
python -m ssl_baselines.run --methods d2l_mat bbam pclp --output_root ssl_baselines/outputs_native
```

运行本次新增的全部五种方法：

```powershell
python -m ssl_baselines.run --methods d2l_mat bbam pclp mean_teacher freematch --output_root ssl_baselines/outputs_new
```

在项目根目录 `D:\DABMatch` 执行：

```powershell
python -m ssl_baselines.run --all
```

先检查配置而不训练、不下载权重、不创建结果：

```powershell
python -m ssl_baselines.run --all --dry_run
```

`--all` 现在运行八种方法：FixMatch、CAP、DiCaP、D2L+MAT、BBAM、PCLP、Mean Teacher 和 FreeMatch。默认继承 DABMatch 主配置 `configs/dabmatch.yaml`：多标签数据 `dataset/custom_multi_grouped`、20% 有标签、原 `by_prefix` 抽样、随机种子 42、ResNet-101 / 448。各方法均在每个类别独立预测，使用 sigmoid 多标签判断；不是之前的单标签实验。D2L+MAT 使用四头结构，BBAM 使用余弦分类和专用损失，具体差异见下文。

原配置需要较大显存；可以对选中的方法采用同一组较小配置：

```powershell
python -m ssl_baselines.run --all --output_root ssl_baselines/outputs_resnet18 --set backbone=resnet18 --set img_size=224 --set batch_size=4 --set num_workers=0
```

使用已有预训练权重；若本地未缓存，torchvision 可能下载 ImageNet 权重。`--set pretrained=false` 可从随机初始化开始，但正式对比需记录初始化设置。

只运行部分方法：

```powershell
python -m ssl_baselines.run --methods fixmatch
python -m ssl_baselines.run --methods cap dicap --output_root ssl_baselines/outputs_extra
```

`--set` 可重复指定原训练器已有的参数，例如 `--set num_eval_iter=100`。默认保持原验证频率；短训练的间隔会限制在阶段/总预算以内，保证至少验证并保存一次最佳模型。每次验证都会打印 mAP、tail-mAP 和所有类别的 AP/P/R。`--set num_eval_iter=1` 表示每个训练步验证。

## 已有三个算法的区别

| 实验名 | 实现 | 弱预测来源 | 学习过程 |
|---|---|---|---|
| `fixmatch` | FixMatch 多标签适配 | 当前学生，停止弱分支梯度 | 固定置信阈值 0.95；选择高置信正硬标签和负硬标签，中间条目忽略 |
| `cap` | 原 CAP 核心机制的 MUSeg 移植 | EMA 模型 | 监督预热；以有标签先验从完整无标签池确定 CAT 阈值及可靠区间，冻结每张图的伪标签和掩码，到下一轮全池刷新 |
| `dicap` | DiCaP 核心机制的 MUSeg / ML-GCN 移植 | EMA 模型 | 标注内部拆分、对比预热、后验校准加权伪标签与模糊元素对比学习、最后微调 |

### FixMatch 多标签适配

FixMatch 原论文针对单标签任务。这里对每个图像－类别独立采用 sigmoid 二分类：概率达到 0.95 时选择正硬标签 1，概率不超过 0.05 时选择负硬标签 0，中间条目忽略；一张图可以预测多个类别。无监督 BCE 使用整个无标签批次的图像－类别条目数作为分母。

### 共同实验设置

共享数据与骨干设置来自原配置。额外的按类别正样本监督倍数、监督困难负样本倍数、阈值覆盖和置信度软权重在新对照配置中统一关闭，避免夹带当前改进方法的专用模块。无监督尾类重加权和过采样功能已移除。原监督类别平衡设置继续继承并写入检查点。

评估使用当前多标签指标实现：AP 根据连续 logits 排序，预测以 sigmoid 的 0.5 阈值独立判断各类别。尾类固定为 container、door、person、rescue equipment（IDs 2、3、9、11），汇总方式与当前多标签方法一致。模型参数 EMA 用于验证、选择最佳检查点与最终测试。

“共享训练设置”不等于三个方法内部流程完全相同：阶段划分、弱预测来源、DiCaP 的内部标注校准划分都是相应算法的一部分。论文表格应报告这些差别。

### CAP 的原方法核心与损失约定

CAP 使用有标签先验 `pi_c` 决定整池每类正标签配额，再以 `eta_pos*pi_c` 和 `eta_neg*(1-pi_c)` 确定可靠区间。伪标签、掩码都按每张图冻结，训练批次通过图像索引查询，不用近期预测队列代替完整池。没有添加 0.95/0.05 置信边界、额外置信权重或熵正则。`eta_neg` 的 0.998 上限遵循公开代码；零配额直接不选择，避免公开实现负索引的边界问题。全池刷新采用确定性的 Resize/Normalize 视图，以固定校准推理过程；这与公开实现使用随机弱增强的设置存在差别。

默认 `config.yaml` 的 CAP 使用 **BCE + mean**，便于和本项目其它 BCE 方法控制损失尺度。CAP 论文使用 ASL 并按样本平均；公开代码支持 BCE，但默认采用 ASL 和未归一化的 sum。若需公开代码的无监督损失约定，将新配置的 CAP 选项设为：

```yaml
cap:
  warmup_ratio: 0.3
  unsup_loss: asl
  reduction: sum
```

该设置仅切换 CAP 无监督损失。监督损失、骨干和优化器仍按共同 MUSeg 配置设置，不能据此称为原论文完整实验复现。

### DiCaP 的三阶段与数据使用

1. 从同一 20% 标注训练集内部保留 20% 作为 `D_est`，其余为 `D_sup`；不是从验证集或测试集抽校准样本。保存 `dicap_split.json` 以追溯成员。
2. 预热阶段只对 `D_sup` 使用监督标签，并对标注及无标签图像的类条件特征进行单向 InfoNCE，权重 0.1。`D_est` 图像并入无标签池，其标签不返回给半监督训练批次。
3. 主阶段定期用 `D_est` 估计 20-bin 后验正确率，用 `D_sup` 生成逐类双阈值；可靠伪标签按后验加权，模糊元素参与双向 InfoNCE，默认权重 1.0。校准和阈值计算仅访问相应的有标签训练子集。
4. 微调阶段从上一阶段最佳模型开始，冻结图像骨干参数与 BatchNorm 状态，只在 `D_est` 真实标签上训练分类头。

ML-GCN 没有原 DiCaP 的 ML-Decoder 类特征，因此这里使用“池化视觉特征 × GCN 生成的类别权重”得到类条件通道贡献，再做 L2 归一化；没有把同一个图像特征简单复制成各类别特征。图结构从 `D_sup` 构建，在三阶段中固定。直方图平滑默认沿用官方 non-VOC 设置；无正/负支持的类别保留原阈值。原论文和官方源码在阈值估计集等细节存在差别，本实现采用论文的 `D_sup` 口径，详见 `dicap.py` 模块说明。

因此建议论文中写作 **“DiCaP（共同 ML-GCN / BCE 设置）”**，并交代分类头、损失和增强的移植选择，不能把结果当作原 ResNet-50 / ML-Decoder / ASL 基准的精确复现。

## 训练预算与阶段选择

默认总预算为原配置的 `epochs × len(labeled_loader)`，也可用 `--set num_train_iter=...` 指定。CAP 的两阶段按 12:28 分配；DiCaP 的三阶段按官方示例有效的 12:28:20 分配，总步数包括预热和微调，整数分配保证各阶段至少一步。可在新配置中调整 `warmup_ratio` 或 `phase_ratios`。

分阶段方法在阶段切换时加载前一阶段最佳学生权重，并重新初始化模型 EMA、优化器与调度器。每阶段只用原验证集选择模型；中间阶段不运行测试集，最后阶段才最终测试。阶段训练关闭早停以保证每阶段都执行；非分阶段方法沿用共同配置的早停上限。计划预算记录于 `phase_plan.json`，实际进度查看各阶段 `train.log`。原训练器会在最终评估前载入最佳检查点，因此 `final.pth` 中的 `algorithm.it` 是所载最佳模型的步数，可能小于实际已执行步数。

## 日志和保存文件

默认目录：

```text
ssl_baselines/outputs/
  fixmatch/
  cap/
  dicap/
  jobs/
  comparison_summary.csv
  comparison_summary.json
```

每个方法保留与当前训练相同的 `train.log`、`best.pth`、`final.pth`、`reproducibility.json`。日志包含监督/无监督/正则损失、正负标签利用率、阈值、学习率和全部分类报告。为保持原日志格式，正则损失列仍名为 `ent`：DiCaP 中表示该阶段原始 InfoNCE，实际权重另在阶段说明中打印，FixMatch / CAP 中为零。检查点保留 `algorithm`、`optimizer`、`scheduler`、`args`、`best_metric`，最终检查点还包含 `val_metrics`、`test_metrics`；算法状态增加相应策略的可恢复统计量与方法标识。

CAP / DiCaP 额外保存 `stages/`，各阶段拥有完整原格式日志和检查点；方法根目录提供最后阶段的 `best.pth`、`final.pth`、`reproducibility.json` 和合并训练日志。图文件与标注图来源清单保存在实验目录内，不写回原数据集。

`comparison_result.json` 与批量汇总 CSV / JSON 包含验证、测试的 mAP、tail-mAP、所有逐类 AP 和其它指标。汇总在每个方法完成后更新，使用配置签名避免混用不同设置。

已有非空方法目录会拒绝覆盖。`--skip_completed` 可跳过配置签名一致的已完成实验；未完成目录不会自动覆盖，需使用新的 `--output_root` 或自行整理。批量入口不承诺逐阶段中断续训；它没有更改原训练器的恢复逻辑。

## 离线流程检查

```powershell
python -m ssl_baselines.run --all --smoke --output_root ssl_baselines/smoke_outputs
```

这是每个方法总共三步、ResNet-18 / 32、无预训练下载的真实数据流程检查，覆盖 CAP 两阶段与 DiCaP 三阶段。它仍完整评估数据划分并扫描所需训练池；结果不能用于论文性能比较。正常研究训练请去掉 `--smoke`。

## 论文和官方实现

- FixMatch：[论文](https://arxiv.org/abs/2001.07685)，[官方仓库](https://github.com/google-research/fixmatch)。
- CAP，NeurIPS 2023：[论文](https://arxiv.org/abs/2305.02795)，[官方实现](https://github.com/xiemk/SSMLL-CAP)。
- DiCaP，AAAI 2026：[论文](https://arxiv.org/abs/2511.20225)，[官方实现](https://github.com/hb-studying/DiCaP/tree/main1)。

## 新增的五种多标签方法

这些实现是 MUSeg 上的方法移植。数据划分、ResNet 骨干、图像预处理、训练预算、验证及测试指标沿用本工程；方法特有的分类头、伪标签和损失保留并单独记录，不把它们称为原论文基准的完整复现。所有预测均为逐类 sigmoid，允许每张图片出现多个类别。

### D2L+MAT：`d2l_mat`

共享视觉骨干，使用相互独立的全图/局部、伪标签生成/利用四个分类头；默认保留 ML-GCN 图分类头。局部输入是 2×2 个真实图像分块，经过同一骨干，再通过空间 softmax 聚合分块 logits。生成头只接受真实标签监督，利用头只接受伪标签监督。预热占总步数 30%，进入主阶段时从生成头复制初始化利用头；教师及 MAT 校准均使用 EMA 生成头。

MAT 每轮在完整有标签训练集上搜索逐类阈值（默认 F0.5，步长 .01），不使用验证/测试标签。无标签图像的全部类别按该阈值分成正、负硬标签，无忽略区域。默认以本工程监督损失分别训练两个生成头，两个利用头采用 BCE/mean。

显式移植差异：分块从已经增广的 tensor 切出再 resize，官方先切原图再独立增广；MAT 扫描采用确定性验证变换。弱分支 EMA 教师采用 eval 模式；参数 EMA 和 BatchNorm 缓冲复制仍遵循本工程更新规则，官方 ModelEma 则对浮点缓冲也做 EMA。默认 Fβ 遵循论文标准 β²，`legacy_fbeta=true` 可恢复官方代码分母中的 β 写法；缺少有标签正样本的类别保留之前阈值（初始 .5），`legacy_missing_class=true` 可恢复官方代码的阈值 0 行为。D2L+MAT 每个输入含全图和四块，计算量、显存需求高于其他方法，可统一降低所有方法的批量/分辨率再比较。

### BBAM：`bbam`

保留原模型的图结构与参数名称，将图生成分类向量和图像特征归一化，用 `s*(cos(theta)-m)` 输出分类 logits（默认 s=20、m=.4）。预热使用 BAM，主阶段在正、负角度分布上执行等方差变换后计算 BBAM。每轮扫描完整标注及无标签池：CAP 冻结无标签伪标签，按正样本计算原型，从最接近原型的 M 个负候选中均匀抽取最多 `negative_ratio*N_positive` 项，分别冻结两池的负项掩码；训练通过图像索引查询，绝不以当前 minibatch 替代完整池。预热统计随阶段权重一同继承，缓冲和掩码保存在检查点。

这是保留 ML-GCN 的余弦头移植，专用角度损失替代共同监督 BCE。`distribution_momentum=.9`、`negative_pool_size=1000`、`negative_ratio=5` 都是显式实验参数；不把这些移植默认值称为官方全部参数。小样本类别保留历史统计，统计未初始化时回退到 BAM；预热采用有标签批次初始化分布，主阶段按整池更新。预测不使用依赖真实标签的角度变换。

### PCLP：`pclp`

实现非线性 SCM `d=g((I-A.T)^(-1)h(epsilon))`，以严格上三角 A 保证 DAG，g/h 为元素非线性可学习变换；联合标签与潜在变量通过重参数化采样。默认前 1/3 步执行真正的 D → 分类/编码网络 → 生成器/SCM 交替更新，余下步骤冻结 D/G/SCM，仅训练监督分类与软标签一致性。D 使用联合分布 logistic 目标，生成器/SCM 使用裁剪密度比加权梯度；没有添加与原相关先验冲突的独立标准高斯 KL。辅助编码参数进入共同优化器，其余四组私有 Adam 及状态独立保存。

此版本明确是 **PCLP 的特征空间移植**：原论文的图像生成器/判别器替换为池化视觉特征上的 MLP，保留当前分类器，分类 logits 锚定后验的标签坐标。可训练无标签特征使用强视图；这些结构及增广差异使其不能被称为原像素空间 PCLP 的精确复现。论文表格建议标作 `PCLP (feature-space adaptation)`。`consistency_coefficient=.1` 与 `encoder_coefficient=.001` 在策略内计算，前者还会乘共同的 `lambda_u`（默认 1）。私有更新使用 float32；若 AMP 跳过共同学生更新，则跳过对应 G/SCM 更新，已经完成的有限 D 更新保留。

### Mean Teacher：`mean_teacher`

采用参数 EMA 教师，对标注和未标注图像共同施加逐类 sigmoid 概率 MSE，一致性项按图像—类别平均。教师预测停止梯度，只有学生接受反向传播；教师在成功的学生优化步之后更新。`rampup_ratio` 默认 0.1，使用 `exp(-5*(1-progress)^2)` 逐渐引入一致性项；可用 `rampup_steps` 指定步数。沿用本工程 weak/strong 两种增强，没有额外的置信度过滤或尾类重权重。它保留原 Mean Teacher 的权重平均与一致性思想，将原来的单标签概率改为独立 Bernoulli 概率。

### FreeMatch：`freematch`

将每个类别视为独立二分类任务，两个结果为 absent/present。每类分别维护 `time_p`、二元预测频率和二元硬标签直方图的 EMA，按 SAT 规则调节两个结果的置信阈值；根据获胜结果选择高置信正项或负项，其余项忽略。无监督项为逐元素掩码 BCE，分母为整个未标注批次的图像—类别条目数。默认硬标签，`momentum=0.999`，`use_quantile=false`。

SAF 也分别在每个二分类任务上计算，再在有选择结果的类别间平均；保留公开实现的有符号目标，故日志 `ent` 可以为负。`fairness_weight` 默认 0.01。教师为停止梯度的当前学生；EMA 权重仍用于统一验证。没有加入 DABMatch 主方法的 CAP 队列、先验配额、手工类别阈值、尾类权重。此 Bernoulli SAT/SAF 版本是明确的多标签适配，不是官方发布的多标签 FreeMatch。

### 新增方法的运行及结果

执行前三种原生方法前检查配置：

```powershell
python -m ssl_baselines.run --methods d2l_mat bbam pclp --dry_run
```

五种新增方法的离线短流程检查（真实 MUSeg 数据，每种方法共三步，随机初始化，不能用于论文精度比较）：

```powershell
python -m ssl_baselines.run --methods d2l_mat bbam pclp mean_teacher freematch --smoke --output_root ssl_baselines/smoke_new
```

新增方法同样保存 `train.log`、`best.pth`、`final.pth`、`reproducibility.json`、`phase_plan.json` 和 `comparison_result.json`，批量目录提供汇总 CSV/JSON。每次评估包含 mAP、tail-mAP 和 15 类 AP/P/R。额外网络参数加入优化器，策略的可学习参数与运行统计保存于 `algorithm.comparison.strategy`。

参考来源：

- D2L+MAT，ECCV 2024：[论文](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/06917.pdf)、[官方代码](https://github.com/JiahaoXxX/SSMLL-D2L_MAT)。
- BBAM，NeurIPS 2024：[论文](https://proceedings.neurips.cc/paper_files/paper/2024/hash/b1762f00cbbcd8dd879ddcea41b04b91-Abstract-Conference.html)、[官方代码](https://github.com/changchunli/SSMLL-BBAM)。
- PCLP，ICML 2024：[论文](https://proceedings.mlr.press/v235/liu24bt.html)、[官方代码](https://github.com/palm-biaoliu/pclp)。
- Mean Teacher，NeurIPS 2017：[论文](https://arxiv.org/abs/1703.01780)、[官方代码](https://github.com/CuriousAI/mean-teacher)。
- FreeMatch，ICLR 2023：[论文](https://arxiv.org/abs/2205.07246)、[官方代码](https://github.com/microsoft/Semi-supervised-learning/tree/main/semilearn/algorithms/freematch)。
