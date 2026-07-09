# 项目阶段记录

本项目研究基于物理信息神经网络 PINN 的分光干涉薄膜厚度反演方法。整体路线是先使用传递矩阵法 TMM 生成仿真反射率光谱，再训练普通神经网络和加入物理约束的 PINN，比较二者在厚度反演和光谱重构上的表现。

当前已经完成阶段 1、阶段 2 和阶段 3 的主要实验。本文中的配图引用本地 `results/` 目录下的实验输出。由于结果图片和模型文件较大，默认不会提交到 GitHub；如果图片未显示，请先运行对应实验脚本生成结果。

## 当前物理模型假设

当前 TMM 正向模型采用以下物理假设：

```text
1. 默认垂直入射，theta = 0
2. 当前只考虑 s 波
3. 当前界面为光滑平面，不考虑粗糙度 Rq 修正
4. 暂不考虑 p 波、s/p 平均、斜入射、非相干层和背面反射
5. 当前采用相干传递矩阵模型
6. 所有厚度和波长单位统一为 nm
7. TMM 目前只输出反射率 R，后续如有需要再扩展透射率 T
```

光滑界面的 Fresnel 系数为：

```text
r = (N1 - N2) / (N1 + N2)
t = 2 * N1 / (N1 + N2)
```

传播相位为：

```text
delta = 2 * pi * N * d / lambda
```

传播矩阵为：

```text
P = [[exp(-1j * delta), 0],
     [0, exp(1j * delta)]]
```

总矩阵为：

```text
M = I0 * P1 * I1 * P2 * ... * PN * IN
```

反射系数和反射率为：

```text
r_total = M[1,0] / M[0,0]
R = abs(r_total)^2
```

## 材料折射率处理

当前材料光学常数来自仓库内 `materials/` 文件夹中的 txt 文件。材料数据通常包含：

```text
lambda, n, k
```

程序分别对 `n(lambda)` 和 `k(lambda)` 做 cubic spline 插值，得到每个计算波长点上的复折射率：

```text
N(lambda) = n(lambda) + 1j * k(lambda)
```

这个插值结果会被 TMM 在每个波长点调用，用于计算不同材料层中的相位传播和界面反射。空气层可以作为常数折射率处理：

```text
N_air = 1
```

需要注意的是，常数折射率只适合作为快速 demo fallback。后续多层膜仿真不应长期使用常数折射率，而应优先使用材料数据库插值后的 n/k 数据。

当前推荐材料目录结构：

```text
materials/
|-- SiO2.txt
|-- Si.txt
`-- TiO2-Rutile.txt
```

## 实验配置

当前代码中的主要实验配置如下：

| 项目 | 当前设置 |
| --- | --- |
| 波长范围 | 400-900 nm |
| 光谱点数 | 512 点 |
| 波长采样 | `torch.linspace(400, 900, 512)`，不是 1 nm 间隔 |
| 单层膜结构 | Air / SiO2 / Si |
| 双层膜结构 | Air / SiO2 / TiO2 / Si |
| 单层膜厚度范围 | 50-500 nm |
| 双层膜默认厚度范围 | 50-500 nm |
| 其他厚度范围实验 | 50-300 nm，50-500 nm，100-1000 nm |
| 默认样本数 | 10000 |
| 数据划分 | 训练集 70%，验证集 15%，测试集 15% |
| batch size | 128 |
| 阶段 1 epoch | 默认 100 |
| 阶段 2 基础实验 epoch | 默认 100 |
| 阶段 2 增强实验 epoch | 默认 50 |
| 阶段 3 实验 epoch | 默认 50 |
| learning rate | 1e-3 |
| optimizer | Adam |
| 阶段 2 基础 alpha | 0, 0.01, 0.1, 1, 10 |
| 阶段 2/3 增强 alpha sweep | 0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1 |
| alpha 重复训练 | 增强实验中默认重复 3 次，记录均值和标准差 |
| 少样本实验重复训练 | 阶段 3 分析脚本中默认重复 3 次，记录均值和标准差 |
| 噪声实验 | 只对测试集输入光谱加高斯噪声 |
| 噪声后处理 | `np.clip(noisy, 0, 1)` 限制到 [0,1] |
| 真实实测数据 | 待补充 |
| 透射率 T | 待补充 |
| 非相干层 | 待补充 |

## NN、PINN、MLP、1D-CNN 定义

当前文档和代码中使用的几个名称含义如下：

| 名称 | 含义 |
| --- | --- |
| NN | 普通神经网络，只使用厚度监督损失 |
| PINN | 物理信息神经网络，在厚度监督损失基础上加入 TMM 光谱重构损失 |
| MLP | 多层感知机，全连接网络，将整条光谱作为向量输入 |
| 1D-CNN | 一维卷积网络，沿波长方向提取局部峰谷、斜率和振荡特征 |

普通 NN 损失函数：

```text
L = L_thickness
```

PINN 损失函数：

```text
L_total = L_thickness + alpha * L_spectrum
```

其中：

```text
L_thickness = MSE(d_pred_norm, d_true_norm)
L_spectrum = MSE(R_recon, R_input)
```

厚度损失使用归一化厚度计算：

```text
d_norm = (d - d_min) / (d_max - d_min)
```

评估时再转换回 nm，输出每层 MAE、平均 MAE、相对误差和光谱 MSE。

## 阶段 1：单层膜最小 demo

### 目标

膜系结构：

```text
Air / SiO2 / Si
```

跑通最小闭环：

```text
d -> TMM -> R(lambda)
R(lambda) -> NN -> d_pred
R(lambda) -> PINN -> d_pred -> TMM -> R_recon(lambda)
```

### 模型结构

普通 NN 和 PINN 都使用 MLP。PINN 在 MLP 输出厚度后，额外调用 TMM 重构光谱并计算光谱损失。

### 已完成内容

```text
1. 实现单层膜 TMM 正向模型
2. 生成单层膜仿真光谱数据
3. 实现普通 MLP 厚度反演网络
4. 实现 PINN 训练流程
5. 输出厚度 MAE、相对误差和光谱重构图
```

### 主要结果

阶段 1 验证了项目链路完整，确认 TMM 数据生成、网络训练、PINN 光谱重构损失均能正常工作。

### 问题

单层膜只有一个未知厚度，任务较简单，普通 NN 已经可以取得较高精度。

### 下一步

进入阶段 2，系统测试 alpha、噪声、少样本和光谱残差。

## 阶段 2：单层膜系统实验

### 目标

在单层膜 `Air / SiO2 / Si` 上系统比较 NN 和 PINN，判断物理损失在简单单参数反演中的作用。

### 模型结构

```text
输入：R(lambda)，512 个光谱点
输出：d_SiO2
网络：MLP
```

### 已完成内容

```text
1. 检查不同厚度下的 TMM 反射率光谱
2. 对比 NN 和 PINN 的厚度预测 MAE、相对误差和光谱 MSE
3. 完成 alpha 权重实验
4. 完成 0%、1%、3%、5%、10% 高斯噪声鲁棒性实验
5. 完成少样本实验
6. 绘制光谱重构和残差图
7. 将厚度损失改为归一化 MSE
```

### 主要结果

```text
单层膜任务只有一个未知厚度 d_SiO2，问题较简单。
在干净仿真数据上，普通 NN 已经能达到很高精度。
PINN 在噪声、少样本和光谱重构一致性方面有一定优势，
但在单层膜理想仿真场景中优势并不总是非常明显。
```

代表性结果图：

![阶段 2 alpha sweep](../results/stage2/advanced/alpha_sweep_mean_std.png)

![阶段 2 噪声鲁棒性](../results/stage2/advanced/noise_robustness.png)

![阶段 2 光谱重构残差](../results/stage2/advanced/reconstruction_with_residual.png)

如果图片未显示，请先运行：

```bash
python src/stage2_advanced_experiments.py --data-dir data --results-dir results/stage2/advanced --epochs 50 --sample-epochs 50 --repeats 3 --sample-repeats 1 --retrain
```

### 问题

由于训练数据由 TMM 生成，而 PINN 的物理约束也来自同一个 TMM，在理想仿真场景中物理损失不会提供太多额外信息。

### 下一步

扩展到固定结构双层膜，增加反演参数数量和参数耦合难度。

## 阶段 3：固定结构双层膜实验

### 目标

膜系结构：

```text
Air / SiO2 / TiO2 / Si
```

反演目标：

```text
[d_SiO2, d_TiO2]
```

阶段 3 的目标是验证 PINN 是否能从单层膜扩展到固定结构双层膜，并比较普通 NN 与 PINN 在厚度预测、噪声鲁棒性和光谱物理一致性上的差异。

### 模型结构

```text
输入：R(lambda)，512 个光谱点
输出：[d_SiO2, d_TiO2]
主线模型：MLP-NN 与 MLP-PINN
补充模型：1D-CNN-NN 与 1D-CNN-PINN
```

### 已完成内容

```text
1. 实现通用多层膜 TMM
2. 支持 Air / SiO2 / TiO2 / Si 固定结构
3. 支持从材料 n/k txt 文件读取折射率并进行 cubic spline 插值
4. 生成双层膜仿真数据，标签为 [d_SiO2, d_TiO2]
5. 实现双层膜普通 NN 训练
6. 实现双层膜 PINN 训练
7. 输出每层 MAE、平均 MAE 和光谱重构 MSE
8. 完成 alpha sweep、噪声鲁棒性、少样本实验和光谱残差分析
9. 新增 MLP 与 1D-CNN 对比
10. 新增不同厚度范围实验
```

### 当前最优结论

在双层膜 `Air / SiO2 / TiO2 / Si`、厚度范围 `50-500 nm` 下，当前主线结果如下：

| 模型 | alpha | d_SiO2 MAE (nm) | d_TiO2 MAE (nm) | 平均 MAE (nm) | 光谱 MSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLP-NN | - | 7.90 | 6.16 | 7.03 | 0.001872 |
| MLP-PINN | 1.0 | 7.14 | 5.25 | 6.20 | 0.001307 |

更早的阶段 3 基础实验中也观察到类似趋势：

| 模型 | alpha | d_SiO2 MAE (nm) | d_TiO2 MAE (nm) | 平均 MAE (nm) | 光谱 MSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| NN | - | 8.11 | 6.34 | 7.23 | 0.002019 |
| PINN | 1.0 | 6.99 | 5.04 | 6.02 | 0.001196 |

严谨表述应为：

```text
PINN 在当前双层膜默认范围和噪声实验中表现出一定优势，
但在少样本和大厚度范围场景下仍需优化。
```

不应写成“PINN 全面优于 NN”。

代表性结果图：

![阶段 3 NN/PINN 预测散点图](../results/bilayer_analysis/prediction_scatter_nn_vs_pinn.png)

![阶段 3 每层误差直方图](../results/bilayer_analysis/error_histogram_nn_vs_pinn.png)

![阶段 3 光谱重构残差](../results/bilayer/reconstruction_with_residual.png)

如果图片未显示，请先运行：

```bash
python src/stage3_bilayer_analysis.py --data-dir data/bilayer --results-dir results/bilayer_analysis --epochs 50 --sample-epochs 50 --arch-epochs 50 --range-epochs 50 --sample-repeats 3 --retrain
```

### 噪声鲁棒性

噪声只在测试集输入光谱上加入，并在加噪后 clip 到 `[0,1]`。厚度真值不变。

| 噪声水平 | NN 平均 MAE (nm) | PINN 平均 MAE (nm) |
| ---: | ---: | ---: |
| 0% | 7.23 | 6.02 |
| 1% | 7.78 | 6.45 |
| 3% | 11.26 | 9.57 |
| 5% | 16.48 | 14.37 |
| 10% | 32.74 | 30.07 |

![阶段 3 噪声鲁棒性](../results/bilayer/noise_robustness.png)

在当前结果中，PINN 在各噪声水平下的平均 MAE 均低于 NN，说明 TMM 光谱重构约束提升了预测结果对输入扰动的稳定性。

### 少样本实验

阶段 3 分析脚本中，少样本实验每个样本数重复训练 3 次，并输出均值和标准差。

| 训练样本数 | NN 平均 MAE (nm) | PINN 平均 MAE (nm) |
| ---: | ---: | ---: |
| 100 | 74.29 ± 5.10 | 79.69 ± 5.67 |
| 500 | 34.53 ± 0.85 | 36.93 ± 2.28 |
| 1000 | 24.35 ± 1.33 | 24.32 ± 0.68 |
| 5000 | 9.67 ± 0.07 | 8.46 ± 0.36 |
| 7000 | 6.92 ± 0.46 | 6.85 ± 0.72 |

![阶段 3 少样本实验](../results/bilayer_analysis/sample_efficiency_mean_std.png)

少样本实验中 PINN 优势不稳定。可能原因是双层膜中 `d_SiO2` 和 `d_TiO2` 存在参数耦合，不同厚度组合可能产生相似光谱。

### MLP 与 1D-CNN 对比

| 网络结构 | 训练方式 | 平均 MAE (nm) | 光谱 MSE |
| --- | --- | ---: | ---: |
| MLP | NN | 7.03 | 0.001872 |
| MLP | PINN | 6.20 | 0.001307 |
| 1D-CNN | NN | 13.19 | 0.004735 |
| 1D-CNN | PINN | 10.06 | 0.002410 |

![阶段 3 MLP 与 1D-CNN 对比](../results/bilayer_analysis/architecture_comparison.png)

当前初版 1D-CNN 效果不如 MLP。后续需要优化网络结构，例如减少池化、加入残差连接、扩大感受野，或尝试 CNN + MLP 混合结构。

### 不同厚度范围实验

| 厚度范围 | 模型 | 平均 MAE (nm) | 光谱 MSE |
| --- | --- | ---: | ---: |
| 50-300 nm | NN | 3.30 | 0.000508 |
| 50-300 nm | PINN | 3.08 | 0.000376 |
| 50-500 nm | NN | 7.36 | 0.002020 |
| 50-500 nm | PINN | 6.74 | 0.001385 |
| 100-1000 nm | NN | 16.82 | 0.007431 |
| 100-1000 nm | PINN | 26.76 | 0.007955 |

![阶段 3 不同厚度范围实验](../results/bilayer_analysis/thickness_range_comparison.png)

结果表明，PINN 在较窄厚度范围内更容易体现优势；当厚度范围扩展到 `100-1000 nm` 时，当前 PINN 配置效果变差，需要重新搜索 alpha、训练轮数和网络结构。

### 阶段 3 问题

```text
1. 双层膜存在参数耦合，不同厚度组合可能产生相似光谱
2. 少样本条件下 PINN 优势不稳定
3. 初版 1D-CNN 效果不如 MLP，需要优化结构
4. 100-1000 nm 大厚度范围下当前 PINN 配置不稳定
```

### 下一步

保留 MLP-PINN 作为当前主线模型，同时优化 1D-CNN 或 CNN + MLP 混合结构，并对不同厚度范围重新做 alpha sweep。

## 阶段 4：多层固定结构扩展计划

### 目标

阶段 4 从双层膜扩展到固定周期多层膜：

```text
Air / (SiO2 / TiO2)^N / Si
```

第一步优先做 `N=2`，即 4 层膜：

```text
Air / SiO2 / TiO2 / SiO2 / TiO2 / Si
```

未知厚度为：

```text
[d1, d2, d3, d4]
```

### 物理假设

继续沿用当前 TMM 假设：

```text
1. 垂直入射
2. s 波
3. 光滑界面
4. 相干 TMM
5. 不考虑 Rq 粗糙度
6. 不考虑 p 波和 s/p 平均
```

### 当前实现计划

新增脚本：

```text
src/stage4_multilayer_experiments.py
```

脚本功能：

```text
1. 通过 --num-periods 控制 SiO2/TiO2 周期数
2. 自动构造 ["SiO2", "TiO2", "SiO2", "TiO2", ...] 材料序列
3. 网络输出维度自动等于膜层数
4. 训练时使用归一化厚度 MSE
5. PINN 使用 L_total = L_thickness + alpha * L_spectrum
6. 输出每层 MAE、平均 MAE、最大 MAE、光谱重构 MSE
```

计划输出：

```text
results/multilayer/layer_scaling_metrics.csv
results/multilayer/layer_scaling_mae.png
results/multilayer/periods_2/nn_vs_pinn.csv
results/multilayer/periods_2/per_layer_mae.png
results/multilayer/periods_2/prediction_scatter_layers.png
results/multilayer/periods_2/reconstruction_with_residual.png
results/multilayer/periods_2/noise_robustness.csv
results/multilayer/periods_2/noise_robustness.png
```

### 层数递增实验

阶段 4 会先比较：

```text
num_periods = 1, 2, 5, 10
膜层数 = 2, 4, 10, 20
```

记录 NN 和 PINN 的：

```text
平均 MAE
最大 MAE
光谱 MSE
训练时间
```

现阶段不直接做 100 层全参数版本。100 层仍按后续路线图分为周期共享厚度、分组共享厚度、全参数三步推进。

## 阶段 4 版本 A：周期膜共享厚度反演

### 背景

全参数多层膜实验已经能跑通，但初步结果显示，直接让网络输出每一层独立厚度并不稳定。4 层膜平均 MAE 较高，10 层和 20 层平均 MAE 接近厚度范围中值误差，说明模型可能退化为预测厚度均值。

因此当前不继续直接做全参数 100 层，而是先做 100 层周期膜的版本 A。

### 版本 A 思路

目标结构仍然是：

```text
Air / (SiO2 / TiO2)^N / Si
```

但网络不输出每一层独立厚度，而是只输出两个共享参数：

```text
[d_SiO2_shared, d_TiO2_shared]
```

含义是：

```text
所有 SiO2 层共用 d_SiO2_shared
所有 TiO2 层共用 d_TiO2_shared
```

例如 `N=10` 时，结构是 20 层膜，但 TMM 厚度向量由两个共享参数展开得到：

```text
[d_SiO2, d_TiO2, d_SiO2, d_TiO2, ...]
```

### 新增脚本

```text
src/stage4_periodic_shared_experiments.py
```

脚本功能：

```text
1. 支持 --num-periods，例如 1、2、5、10、25、50
2. 网络输出维度固定为 2
3. TMM 重构时将共享厚度展开为 2*num_periods 层
4. 分别训练 NN 和 PINN
5. PINN 使用 L_total = L_thickness + alpha * L_spectrum
6. 输出 d_SiO2_shared MAE、d_TiO2_shared MAE、平均 MAE、光谱 MSE
```

计划输出：

```text
results/periodic_shared/period_scaling_metrics.csv
results/periodic_shared/period_scaling_mae.png
results/periodic_shared/periods_{N}/nn_vs_pinn.csv
results/periodic_shared/periods_{N}/prediction_scatter.png
results/periodic_shared/periods_{N}/reconstruction_with_residual.png
results/periodic_shared/periods_{N}/noise_robustness.csv
results/periodic_shared/periods_{N}/noise_robustness.png
```

### 周期数递增实验

默认比较：

```text
num_periods = 1, 2, 5, 10, 25, 50
膜层数 = 2, 4, 10, 20, 50, 100
```

该实验用于验证：在周期结构假设成立时，只反演两个共享厚度参数是否比全参数多层膜更稳定。这是通向 100 层周期膜的版本 A。

### PINN 退化排查

当前周期共享厚度实验中，普通 NN 在较大周期数下仍能保持较低 MAE，但 `alpha=1` 的 PINN 从中等周期数开始退化，说明需要优先排查训练策略和物理损失权重，而不是继续扩展新结构。

当前 alpha sweep + warm-up 结果显示：

```text
1. N=5 时 alpha=1e-4 的平均 MAE 较低，约 8.51 nm
2. N=10 时 alpha=1e-4 的平均 MAE 较低，约 10.62 nm
3. alpha=1e-1 和 alpha=1 会明显变差
4. warm-up 后加入光谱损失时 loss 会突增，说明物理损失权重过大时会干扰厚度预测
```

严谨结论：

```text
小 alpha + warm-up 可以缓解 PINN 退化问题，但优势仍需要重复实验确认。
不要写成 PINN 全面优于 NN。
```

排查项：

```text
1. 检查共享厚度展开是否正确
2. 对 num_periods=5 和 10 做 alpha sweep
3. 给 PINN 增加 warm-up，前若干 epoch 只使用 L_thickness
4. 记录 loss_total、loss_thickness、loss_spectrum
```

展开检查命令：

```bash
python src/stage4_periodic_shared_experiments.py --debug-expansion-only
```

期望：

```text
materials = [SiO2, TiO2, SiO2, TiO2, SiO2, TiO2]
thickness = [d_sio2, d_tio2, d_sio2, d_tio2, d_sio2, d_tio2]
```

warm-up 实验命令：

```bash
python src/stage4_periodic_shared_experiments.py --results-dir results/periodic_shared --material-dir materials --num-periods 10 --epochs 50 --batch-size 256 --warmup-epochs 20 --retrain
```

正式周期数递增实验暂采用 `alpha=1e-4`、`warmup_epochs=20`：

```bash
python src/stage4_periodic_shared_experiments.py --results-dir results/periodic_shared_alpha1e-4 --material-dir materials --alpha 1e-4 --warmup-epochs 20 --epochs 50 --batch-size 256 --scaling-periods "1,2,5,10,25,50" --retrain
```

alpha sweep 命令：

```bash
python src/stage4_periodic_shared_experiments.py --results-dir results/periodic_shared --material-dir materials --run-alpha-sweep --sweep-periods "5,10" --warmup-epochs 20 --epochs 50 --batch-size 256 --retrain
```

新增输出：

```text
results/periodic_shared/periods_{N}/pinn_loss_components.csv
results/periodic_shared/periods_{N}/pinn_loss_components.png
results/periodic_shared/alpha_sweep_periods_5.csv
results/periodic_shared/alpha_sweep_periods_5.png
results/periodic_shared/alpha_sweep_periods_10.csv
results/periodic_shared/alpha_sweep_periods_10.png
```

关键 alpha 重复实验命令：

```bash
python src/stage4_periodic_shared_experiments.py --results-dir results/periodic_shared_key_alpha_repeats --material-dir materials --run-key-alpha-repeats --repeat-periods "10" --key-alphas "0,1e-5,1e-4,1e-3" --repeats 3 --warmup-epochs 20 --epochs 50 --batch-size 256 --retrain
```

关键 alpha 重复实验输出：

```text
results/periodic_shared_key_alpha_repeats/key_alpha_repeats_periods_10_raw.csv
results/periodic_shared_key_alpha_repeats/key_alpha_repeats_periods_10_mean_std.csv
results/periodic_shared_key_alpha_repeats/key_alpha_repeats_periods_10_mean_std.png
```

## 当前存在的问题

```text
1. 当前实验主要基于仿真数据，实测数据尚未验证
2. 单层膜任务较简单，普通 NN 已经能达到较高精度
3. 双层膜存在参数耦合，不同厚度组合可能产生相似光谱
4. 少样本条件下 PINN 优势不稳定
5. 1D-CNN 初版效果不如 MLP，需要优化结构
6. 100-1000 nm 大厚度范围下当前 PINN 配置不稳定，需要重新搜索 alpha、训练轮数和网络结构
7. 全参数多层膜直接扩展效果不好，模型可能退化为预测厚度均值
8. 后续扩展到 100 层时，TMM 计算效率、网络输出维度和反问题多解性都会成为主要挑战
```

## 后续计划

### 阶段 4：多层固定结构扩展

从双层膜逐步扩展到更多层固定周期结构：

```text
4 层
10 层
20 层
50 层
100 层
```

推荐结构：

```text
Air / (SiO2 / TiO2)^N / Si
```

100 层不要直接做全参数版本，建议分三步：

```text
版本 A：100 层周期结构，只输出两个共享厚度参数 d_SiO2 和 d_TiO2
版本 B：100 层分组结构，例如分成 10 组或 20 组，每组共享厚度参数
版本 C：100 层全参数结构，网络输出 d1, d2, ..., d100
```

### 阶段 5：PINN 初值 + 传统优化精修

对齐 PPT 中“深度学习初始结构估计 + 鲁棒优化精确求解”的路线。

计划先使用：

```text
scipy.optimize.least_squares
```

流程：

```text
R_input -> NN/PINN -> d_init
以 d_init 为初值，优化 min ||TMM(d) - R_input||^2
输出 d_final
```

比较三种初值：

```text
随机初值
普通 NN 初值
PINN 初值
```

记录：

```text
优化后 MAE
迭代次数
失败率
计算时间
```

### 阶段 6：未知层数模型

后期规划方向：

```text
1. 先分类层数 N，再用对应模型反演厚度
2. 固定最大层数 N_max=100，网络输出 thickness[100] 和 mask[100]
3. 更高级方向是序列模型，逐层输出材料类型、厚度和结束标志
```

### 阶段 7：真实场景验证

后期加入更接近实测的误差来源：

```text
高斯噪声
基线漂移
反射率缩放误差
波长采样误差
材料 n/k 偏差
实测光谱验证
```

## 给后续开发的任务清单

```text
1. 确认 TMM 实现为垂直入射、s 波、光滑界面版本
2. 检查材料 n/k cubic spline 插值是否正确
3. 保留 MLP-PINN 作为当前主线模型
4. 优化 1D-CNN 或尝试 CNN + MLP 混合结构
5. 对双层膜不同厚度范围重新做 alpha sweep
6. 对少样本实验增加重复次数和误差棒
7. 扩展到 4 层、10 层周期膜
8. 设计 100 层周期结构的版本 A：只反演 d_SiO2 和 d_TiO2 两个共享厚度
9. 实现 least_squares 优化精修模块
10. 后期准备未知层数模型接口
```
