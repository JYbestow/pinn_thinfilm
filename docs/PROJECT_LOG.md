# 项目阶段记录

## 0. 项目研究目标与总体路线

本项目研究 **基于物理信息神经网络（Physics-Informed Neural Network, PINN）的分光干涉薄膜厚度反演方法**。研究对象是薄膜结构在可见光波段下的反射率光谱，目标是根据反射率光谱反推出薄膜厚度参数。

项目整体采用“物理正向模型 + 神经网络反演 + 物理约束修正”的路线：

```text
真实膜厚 d_true
    -> TMM 正向模型
    -> 反射率光谱 R_input(lambda)

反射率光谱 R_input(lambda)
    -> NN / PINN
    -> 预测膜厚 d_pred

预测膜厚 d_pred
    -> TMM 光谱重构
    -> R_recon(lambda)

比较：
1. d_pred 与 d_true 的厚度误差
2. R_recon 与 R_input 的光谱重构误差
```

普通神经网络（NN）只利用厚度监督损失进行训练；PINN 在厚度监督损失之外，引入基于 TMM 的光谱重构损失，使预测结果满足一定的物理一致性约束。

项目按照由简单到复杂、由理想仿真到制程误差建模的顺序推进：

```text
阶段 1：单层膜最小闭环验证
阶段 2：单层膜系统实验
阶段 3：固定结构双层膜实验
阶段 4A：全参数多层膜实验
阶段 4B：周期共享厚度多层膜实验
阶段 4C：分组厚度实验
阶段 5：NN/PINN 初值 + least_squares 优化精修，已完成主要实验
阶段 6：100 层膜分段区间随机厚度反演，已完成 6A 和 6B fixed_range sweep
阶段 7：100 层制程误差模型反演，已完成 7A-7D 和 random_filter_like alpha sweep
阶段 8：20 层完全随机膜反演与网络结构诊断，已完成主线实验
阶段 9：多角度/多偏振观测，规划/开发中
```

当前已经完成阶段 1、阶段 2、阶段 3、阶段 4A、阶段 4B、阶段 4C、阶段 5、阶段 6、阶段 7 和阶段 8 的主要实验。阶段 7 表明，100 层膜在“已知设计 profile + 低维制程误差”下可有效反演；阶段 8 表明，20 层完全随机膜在 30-70 nm 窄范围内可部分学习，但随层数或厚度范围增加会迅速接近 midpoint baseline。当前下一步主线是多角度/多偏振观测，而不是直接推进 100 层完全随机厚度。

---

## 1. 实验基础设置

### 1.1 物理模型假设

当前 TMM 正向模型采用如下物理假设：

```text
1. 默认垂直入射，theta = 0
2. 当前只考虑 s 波
3. 界面为光滑平面，不考虑粗糙度 Rq 修正
4. 暂不考虑 p 波、s/p 平均、斜入射、非相干层和背面反射
5. 采用相干传递矩阵模型
6. 所有厚度和波长单位统一为 nm
7. 当前 TMM 只输出反射率 R，后续如有需要再扩展透射率 T
```

补充数据审查结论：当前训练数据是由材料 `n/k` 表、随机厚度参数和 TMM 正向仿真生成的合成数据。最近检查未发现 spectra/thickness 标签错位；多层 TMM 与单层解析公式在同一结构下的最大差约为 `1e-7` 量级。需要注意的是，`materials/*.txt` 尚缺少明确数据库条目、下载日期、版本或 DOI；`TiO2-Rutile` 的 `k` 经 cubic 插值后会出现约 `-6.7e-6` 的极小负值，已做 `k>=0` clamp 并输出 warning。Stage 8 的 `T(lambda)` 基本满足 `T≈1-R`，不能作为独立透射观测解释。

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

总矩阵、反射系数和反射率为：

```text
M = I0 * P1 * I1 * P2 * ... * PN * IN
r_total = M[1,0] / M[0,0]
R = abs(r_total)^2
```

### 1.2 材料折射率来源

当前正式实验使用 `materials/` 目录中的材料光学常数文件：

```text
materials/
|-- SiO2.txt
|-- Si.txt
`-- TiO2-Rutile.txt
```

材料数据通常包含三列：

```text
lambda, n, k
```

程序分别对 `n(lambda)` 和 `k(lambda)` 做 cubic spline 插值，并得到复折射率：

```text
N(lambda) = n(lambda) + 1j * k(lambda)
```

空气层按照常数折射率处理：

```text
N_air = 1
```

### 1.3 神经网络与 PINN 损失函数

普通 NN 损失函数为：

```text
L = L_thickness
```

PINN 损失函数为：

```text
L_total = L_thickness + alpha * L_spectrum
```

其中：

```text
L_thickness = MSE(d_pred_norm, d_true_norm)
L_spectrum = MSE(R_recon, R_input)
```

厚度采用归一化形式计算损失：

```text
d_norm = (d - d_min) / (d_max - d_min)
```

评估时再转换回 nm，输出每层 MAE、平均 MAE、相对误差和光谱 MSE。

### 1.4 主要评价指标

| 指标 | 含义 | 用途 |
| --- | --- | --- |
| 每层 MAE | 单一膜层厚度预测的平均绝对误差，单位 nm | 判断每个厚度参数是否容易反演 |
| 平均 MAE | 所有输出厚度参数的平均 MAE，单位 nm | 比较 NN 与 PINN 的总体厚度反演精度 |
| 光谱 MSE | `R_recon` 与 `R_input` 的均方误差 | 判断预测厚度是否能重构输入光谱 |
| 相对误差 | 厚度误差相对真实厚度的比例 | 辅助判断不同厚度范围下的误差水平 |
| 标准差 | 多次重复实验结果的波动 | 判断训练结果稳定性 |
| pred_std_nm | 预测厚度的标准差 | 判断模型是否塌缩为常数预测 |
| final_val_loss_thickness | 最终验证集厚度损失 | 判断训练是否停在预测均值水平 |

### 1.5 当前通用实验配置

| 项目 | 当前设置 |
| --- | --- |
| 波长范围 | 400-900 nm |
| 光谱点数 | 512 点 |
| 波长采样 | `torch.linspace(400, 900, 512)` |
| 单层膜结构 | `Air / SiO2 / Si` |
| 双层膜结构 | `Air / SiO2 / TiO2 / Si` |
| 周期膜结构 | `Air / (SiO2 / TiO2)^N / Si` |
| 默认厚度范围 | 50-500 nm |
| 默认样本数 | 10000 |
| 数据划分 | 训练集 70%，验证集 15%，测试集 15% |
| optimizer | Adam |
| learning rate | 1e-3 |
| 阶段 4B/4C 常用 alpha | 1e-3 |
| 阶段 4B/4C 常用 warm-up | 20 epochs |

---

## 2. 阶段 1：单层膜最小闭环验证

### 2.1 实验目的

阶段 1 的目标不是追求最终精度，而是跑通完整流程：

```text
d -> TMM -> R(lambda)
R(lambda) -> NN -> d_pred
R(lambda) -> PINN -> d_pred -> TMM -> R_recon(lambda)
```

该阶段用于确认 TMM 数据生成、神经网络训练、PINN 光谱重构损失和结果评估流程均能正常工作。

### 2.2 实验设置

膜系结构：

```text
Air / SiO2 / Si
```

反演目标：

```text
d_SiO2
```

网络输入与输出：

```text
输入：R(lambda)，512 个光谱点
输出：d_SiO2
网络：MLP
```

### 2.3 已完成内容

```text
1. 实现单层膜 TMM 正向模型
2. 生成单层膜仿真反射率光谱数据
3. 实现普通 MLP 厚度反演网络
4. 实现 PINN 训练流程
5. 输出厚度 MAE、相对误差和光谱重构结果
```

### 2.4 结果图

![阶段 1 厚度预测散点](../results/stage1/thickness_scatter.png)
![阶段 1 光谱重构](../results/stage1/spectrum_reconstruction.png)

### 2.5 关键结果与阶段结论

阶段 1 验证了项目链路完整。普通 NN 和 PINN 都可以从单层膜反射率光谱中预测膜厚，PINN 也能够将预测膜厚重新送入 TMM 进行光谱重构。

单层膜只有一个未知厚度参数，反演难度较低，普通 NN 已经可以达到较高精度。因此，单层膜只能用于验证方法闭环，不能充分体现 PINN 的优势或局限。

### 2.6 对下一阶段的影响

阶段 1 证明代码流程可行后，项目进入阶段 2，开始系统测试 alpha 权重、噪声鲁棒性、少样本条件和光谱重构残差。

---

## 3. 阶段 2：单层膜系统实验

### 3.1 实验目的

阶段 2 继续使用单层膜结构，但不再只做最小 demo，而是系统分析 PINN 在简单单参数反演任务中的作用。重点关注：

```text
1. alpha 权重对 PINN 的影响
2. PINN 在噪声输入下的鲁棒性
3. PINN 在少样本训练下的表现
4. 光谱重构残差是否优于普通 NN
```

### 3.2 实验设置

膜系结构：

```text
Air / SiO2 / Si
```

网络输入与输出：

```text
输入：R(lambda)，512 个光谱点
输出：d_SiO2
网络：MLP
```

### 3.3 已完成内容

```text
1. 检查不同厚度下的 TMM 反射率光谱
2. 对比 NN 和 PINN 的厚度预测 MAE、相对误差和光谱 MSE
3. 完成 alpha 权重实验
4. 完成 0%、1%、3%、5%、10% 高斯噪声鲁棒性实验
5. 完成少样本实验
6. 绘制光谱重构和残差图
7. 将厚度损失改为归一化 MSE
```

### 3.4 结果图

![阶段 2 alpha sweep](../results/stage2/advanced/alpha_sweep_mean_std.png)
![阶段 2 噪声鲁棒性](../results/stage2/advanced/noise_robustness.png)
![阶段 2 少样本实验](../results/stage2/advanced/sample_efficiency.png)
![阶段 2 光谱重构残差](../results/stage2/advanced/reconstruction_with_residual.png)

### 3.5 关键结果与现象分析

阶段 2 结果表明，在理想单层膜仿真数据上，普通 NN 已经可以取得较高精度。PINN 在部分噪声、少样本和光谱重构一致性方面表现出一定优势，但优势并不总是非常明显。

单层膜任务只有一个未知厚度，输入光谱与输出厚度之间的映射较简单。由于训练数据由 TMM 生成，PINN 的物理损失也来自同一个 TMM，因此在干净仿真数据中，物理损失提供的额外信息有限。

### 3.6 阶段结论

单层膜实验说明 PINN 流程可用，并能在一定程度上提升物理一致性。但单层膜任务过于简单，不能充分体现多参数耦合、多解性和多层膜反演困难。

### 3.7 对下一阶段的影响

阶段 2 的结果推动项目进入双层膜实验。双层膜增加了一个未知厚度参数，可以更好地观察参数耦合和 PINN 物理约束的作用。

---

## 4. 阶段 3：固定结构双层膜实验

### 4.1 实验目的

阶段 3 的目标是从单层膜扩展到固定结构双层膜，验证 PINN 是否能在多参数反演任务中比普通 NN 具有更好的厚度预测精度、噪声鲁棒性和光谱物理一致性。

### 4.2 实验设置

膜系结构：

```text
Air / SiO2 / TiO2 / Si
```

反演目标：

```text
[d_SiO2, d_TiO2]
```

网络输入与输出：

```text
输入：R(lambda)，512 个光谱点
输出：[d_SiO2, d_TiO2]
主线模型：MLP-NN 与 MLP-PINN
补充模型：1D-CNN-NN 与 1D-CNN-PINN
```

### 4.3 已完成内容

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

### 4.4 结果图

![阶段 3 预测散点](../results/bilayer_analysis/prediction_scatter_nn_vs_pinn.png)
![阶段 3 误差直方图](../results/bilayer_analysis/error_histogram_nn_vs_pinn.png)
![阶段 3 噪声鲁棒性](../results/bilayer/noise_robustness.png)
![阶段 3 光谱重构残差](../results/bilayer/reconstruction_with_residual.png)
![阶段 3 网络结构对比](../results/bilayer_analysis/architecture_comparison.png)
![阶段 3 厚度范围对比](../results/bilayer_analysis/thickness_range_comparison.png)

### 4.5 主线结果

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

### 4.6 噪声鲁棒性实验

噪声只在测试集输入光谱上加入，并在加噪后 clip 到 `[0,1]`。厚度真值保持不变。

| 噪声水平 | NN 平均 MAE (nm) | PINN 平均 MAE (nm) |
| ---: | ---: | ---: |
| 0% | 7.23 | 6.02 |
| 1% | 7.78 | 6.45 |
| 3% | 11.26 | 9.57 |
| 5% | 16.48 | 14.37 |
| 10% | 32.74 | 30.07 |

阶段 3 噪声实验中，PINN 在各噪声水平下的平均 MAE 均低于 NN，说明 TMM 光谱重构约束在当前双层膜设置下提升了模型对输入扰动的稳定性。

### 4.7 少样本实验

| 训练样本数 | NN 平均 MAE (nm) | PINN 平均 MAE (nm) |
| ---: | ---: | ---: |
| 100 | 74.29 ± 5.10 | 79.69 ± 5.67 |
| 500 | 34.53 ± 0.85 | 36.93 ± 2.28 |
| 1000 | 24.35 ± 1.33 | 24.32 ± 0.68 |
| 5000 | 9.67 ± 0.07 | 8.46 ± 0.36 |
| 7000 | 6.92 ± 0.46 | 6.85 ± 0.72 |

少样本实验中 PINN 优势并不稳定。在非常少样本条件下，PINN 甚至可能略差于 NN。可能原因是双层膜中 `d_SiO2` 与 `d_TiO2` 存在参数耦合，不同厚度组合可能产生相似光谱。

### 4.8 MLP 与 1D-CNN 对比

| 网络结构 | 训练方式 | 平均 MAE (nm) | 光谱 MSE |
| --- | --- | ---: | ---: |
| MLP | NN | 7.03 | 0.001872 |
| MLP | PINN | 6.20 | 0.001307 |
| 1D-CNN | NN | 13.19 | 0.004735 |
| 1D-CNN | PINN | 10.06 | 0.002410 |

当前初版 1D-CNN 效果不如 MLP。可能原因包括：CNN 结构较简单、池化层损失光谱峰谷细节、全局周期信息建模不足。后续可考虑减少池化、加入残差结构、扩大感受野，或尝试 CNN + MLP 混合结构。

### 4.9 不同厚度范围实验

| 厚度范围 | 模型 | 平均 MAE (nm) | 光谱 MSE |
| --- | --- | ---: | ---: |
| 50-300 nm | NN | 3.30 | 0.000508 |
| 50-300 nm | PINN | 3.08 | 0.000376 |
| 50-500 nm | NN | 7.36 | 0.002020 |
| 50-500 nm | PINN | 6.74 | 0.001385 |
| 100-1000 nm | NN | 16.82 | 0.007431 |
| 100-1000 nm | PINN | 26.76 | 0.007955 |

结果表明，PINN 在较窄厚度范围内更容易体现优势；当厚度范围扩展到 `100-1000 nm` 时，当前 PINN 配置效果变差，需要重新搜索 alpha、训练轮数和网络结构。

### 4.10 阶段结论

阶段 3 说明，在固定结构双层膜、默认厚度范围 `50-500 nm` 下，MLP-PINN 相比 MLP-NN 表现出一定优势，平均 MAE 和光谱 MSE 均降低。噪声实验中 PINN 的鲁棒性也更好。

但 PINN 并非在所有场景下都优于 NN。少样本实验中 PINN 优势不稳定，大厚度范围 `100-1000 nm` 下当前 PINN 配置反而变差。因此应谨慎表述为：

```text
PINN 在当前双层膜默认范围和噪声实验中表现出一定优势，
但在少样本和大厚度范围场景下仍需进一步优化。
```

### 4.11 对下一阶段的影响

阶段 3 证明 PINN 在双层膜任务中具有一定价值，但也暴露出参数耦合问题。为了进一步接近多层膜实际任务，项目进入阶段 4，研究多层周期膜反演。

---

## 5. 阶段 4A：全参数多层膜实验

### 5.1 实验目的

阶段 4A 的目标是将双层膜方法直接扩展到周期多层膜，并让网络输出每一层独立厚度，测试全参数多层膜反演是否可行。

### 5.2 实验设置

膜系结构：

```text
Air / (SiO2 / TiO2)^N / Si
```

网络输出：

```text
每一层独立厚度
```

例如：

```text
N=2  -> 4 层膜  -> 输出 [d1, d2, d3, d4]
N=5  -> 10 层膜 -> 输出 [d1, d2, ..., d10]
N=10 -> 20 层膜 -> 输出 [d1, d2, ..., d20]
```

### 5.3 已完成内容

```text
1. 新增 stage4_multilayer_experiments.py
2. 支持 Air / (SiO2 / TiO2)^N / Si
3. 支持通过 --num-periods 控制周期数
4. 网络输出维度自动等于膜层数
5. 训练时使用归一化厚度 MSE
6. PINN 使用 L_total = L_thickness + alpha * L_spectrum
7. 输出每层 MAE、平均 MAE、最大 MAE、光谱 MSE 和训练时间
```

### 5.4 结果图

![阶段 4A 层数递增 MAE](../results/multilayer/layer_scaling_mae.png)
![阶段 4A 每层 MAE](../results/multilayer/periods_2/per_layer_mae.png)
![阶段 4A 预测散点](../results/multilayer/periods_2/prediction_scatter_layers.png)
![阶段 4A 光谱重构残差](../results/multilayer/periods_2/reconstruction_with_residual.png)

### 5.5 关键结果

阶段 4A 全参数多层膜实验可以正常运行，但直接扩展效果不理想。

| 膜层数 | NN 平均 MAE (nm) | PINN 平均 MAE (nm) | 现象 |
| ---: | ---: | ---: | --- |
| 2 | 7.89 | 6.46 | 接近阶段 3，仍可学习 |
| 4 | 72.04 | 94.64 | 误差显著增大 |
| 10 | 111.52 | 116.09 | 接近预测均值 |
| 20 | 112.21 | 117.32 | 基本退化 |

在 50-500 nm 的均匀厚度范围内，如果模型总是预测中间值 275 nm，理论 MAE 约为：

```text
(500 - 50) / 4 = 112.5 nm
```

10 层和 20 层实验中 MAE 接近这一数值，说明模型可能退化为预测厚度均值。

### 5.6 失败现象分析

阶段 4A 的主要问题不是代码不能运行，而是反演任务本身明显变难：

```text
1. 输出维度随膜层数快速增加
2. 多个厚度参数之间存在强耦合
3. 不同厚度组合可能产生相似反射率光谱
4. 光谱重构变好不一定代表厚度预测更准确
5. 直接使用双层膜中的 PINN 权重配置不再适用
```

特别是 PINN 在部分多层全参数任务中可以降低光谱 MSE，但厚度 MAE 反而更差。这说明模型可能为了重构光谱而牺牲真实厚度准确性。

### 5.7 阶段结论

阶段 4A 说明，直接将双层膜方法扩展到多层全参数反演会迅速失效。全参数多层膜任务受到参数维度增加、反问题多解性和训练不稳定性的共同影响。

### 5.8 对下一阶段的影响

由于全参数多层膜直接扩展困难，项目没有立即推进 100 层全参数反演，而是转向阶段 4B：周期共享厚度实验。

阶段 4B 的核心思路是降低输出参数维度：

```text
不是输出每一层独立厚度，
而是只输出 d_SiO2_shared 和 d_TiO2_shared 两个共享厚度。
```

这样可以判断多周期膜难点到底来自“层数增加”，还是主要来自“输出参数过多”。

---

## 6. 阶段 4B：周期共享厚度实验

### 6.1 实验目的

阶段 4B 仍使用周期膜结构：

```text
Air / (SiO2 / TiO2)^N / Si
```

但不再让网络输出每一层独立厚度，而是只输出两个共享厚度参数：

```text
[d_SiO2_shared, d_TiO2_shared]
```

TMM 重构时展开为：

```text
[d_SiO2, d_TiO2, d_SiO2, d_TiO2, ...]
```

该阶段用于验证：

```text
1. 在周期结构假设成立时，100 层周期膜是否仍然可学习
2. 层数增加本身是否会导致模型失效
3. PINN 在多周期共享厚度任务中是否仍能稳定优于 NN
4. alpha 和 warm-up 对 PINN 训练稳定性的影响
```

### 6.2 实验设置

当前主线脚本：

```text
src/stage4_periodic_shared_experiments.py
```

默认比较周期数：

```text
num_periods = 1, 2, 5, 10, 25, 50
膜层数 = 2, 4, 10, 20, 50, 100
```

网络输出固定为：

```text
[d_SiO2_shared, d_TiO2_shared]
```

### 6.3 共享厚度展开检查

为了确认 TMM 中共享厚度展开逻辑正确，运行：

```bash
python src/stage4_periodic_shared_experiments.py --debug-expansion-only
```

期望输出：

```text
materials = ['SiO2', 'TiO2', 'SiO2', 'TiO2', 'SiO2', 'TiO2']
thickness_symbols = ['d_sio2', 'd_tio2', 'd_sio2', 'd_tio2', 'd_sio2', 'd_tio2']
thickness_example_nm = [100.0, 200.0, 100.0, 200.0, 100.0, 200.0]
```

调试结果说明，共享厚度展开顺序正确。后续 PINN 退化不是因为厚度展开逻辑错误。

### 6.4 初始周期共享厚度实验

早期实验中，普通 NN 在较大周期数下仍能保持较低 MAE，但 `alpha=1` 的 PINN 从中等周期数开始明显退化。

| 周期数 N | 膜层数 | NN 平均 MAE (nm) | PINN 平均 MAE (nm) | 现象 |
| ---: | ---: | ---: | ---: | --- |
| 1 | 2 | 7.89 | 6.46 | PINN 略优 |
| 2 | 4 | 19.29 | 18.87 | 接近 |
| 5 | 10 | 9.85 | 54.33 | PINN 明显退化 |
| 10 | 20 | 11.12 | 60.37 | PINN 明显退化 |
| 25 | 50 | 13.09 | 106.67 | PINN 接近均值退化 |
| 50 | 100 | 13.72 | 112.77 | PINN 接近均值退化 |

该结果说明：

```text
1. 周期共享厚度任务本身是可学习的，因为 NN 在 100 层时仍能保持十几 nm 量级 MAE
2. PINN 退化不是由膜层数本身直接导致，而更可能与物理损失权重 alpha 和训练策略有关
3. alpha=1 对多周期共享厚度任务过大，会干扰厚度预测
```

### 6.5 alpha sweep + warm-up 诊断

为缓解 PINN 退化，新增 warm-up 策略：

```text
前 warmup_epochs 个 epoch 只训练厚度损失
warm-up 结束后再加入光谱重构损失
```

N=5 的 alpha sweep 结果：

| alpha | 平均 MAE (nm) | 光谱 MSE |
| ---: | ---: | ---: |
| 0 | 9.50 | 0.0570 |
| 1e-6 | 9.07 | 0.0530 |
| 1e-5 | 8.80 | 0.0554 |
| 1e-4 | 8.51 | 0.0521 |
| 1e-3 | 9.75 | 0.0562 |
| 1e-2 | 9.87 | 0.0532 |
| 1e-1 | 16.28 | 0.0914 |
| 1 | 14.60 | 0.0845 |

N=10 的 alpha sweep 结果：

| alpha | 平均 MAE (nm) | 光谱 MSE |
| ---: | ---: | ---: |
| 0 | 10.87 | 0.0797 |
| 1e-6 | 10.78 | 0.0784 |
| 1e-5 | 10.82 | 0.0823 |
| 1e-4 | 10.62 | 0.0797 |
| 1e-3 | 10.99 | 0.0784 |
| 1e-2 | 11.69 | 0.0791 |
| 1e-1 | 15.20 | 0.1077 |
| 1 | 17.19 | 0.1162 |

单次 alpha sweep 中 `alpha=1e-4` 表现较好，但改善幅度较小，需要重复实验确认。

### 6.6 N=10 key alpha repeats

关键 alpha 重复实验：

| alpha | 平均 MAE (nm) | 标准差 (nm) | 光谱 MSE |
| ---: | ---: | ---: | ---: |
| 0 | 13.30 | 0.62 | 0.0960 |
| 1e-5 | 13.58 | 0.93 | 0.0982 |
| 1e-4 | 14.41 | 2.29 | 0.1018 |
| 1e-3 | 12.72 | 0.15 | 0.0927 |

该结果说明：

```text
1. alpha=1e-3 的平均 MAE 最低
2. alpha=1e-3 的标准差最小，稳定性最好
3. alpha=1e-4 的波动最大，并不是最稳定配置
4. alpha=1e-3 比 alpha=1e-4 更值得作为后续正式验证配置
```

### 6.7 alpha=1e-3 周期数递增实验

| 周期数 N | 膜层数 | NN 平均 MAE (nm) | PINN 平均 MAE (nm) | 结论 |
| ---: | ---: | ---: | ---: | --- |
| 1 | 2 | 11.86 | 10.32 | PINN 更好 |
| 2 | 4 | 22.18 | 21.97 | PINN 略好 |
| 5 | 10 | 11.44 | 11.38 | 基本持平，PINN 略好 |
| 10 | 20 | 12.51 | 13.07 | NN 略好 |
| 25 | 50 | 14.33 | 15.20 | NN 更好 |
| 50 | 100 | 16.62 | 16.20 | PINN 略好 |

阶段判断：

```text
alpha=1e-3 + warmup_epochs=20 能避免之前 alpha=1 时的明显退化，并在部分周期数下略优于 NN，但整体上仍没有稳定全面超过 NN。
```

### 6.8 key period repeats

关键周期数重复实验结果：

| 周期数 N | 膜层数 | alpha=0 平均 MAE | alpha=1e-3 平均 MAE | 结论 |
| ---: | ---: | ---: | ---: | --- |
| 5 | 10 层 | 11.57 nm | 11.37 nm | alpha=1e-3 略优 |
| 10 | 20 层 | 13.30 nm | 12.72 nm | alpha=1e-3 更优，且更稳定 |
| 25 | 50 层 | 15.29 nm | 14.42 nm | alpha=1e-3 更优，且更稳定 |
| 50 | 100 层 | 15.94 nm | 17.27 nm | alpha=1e-3 变差 |

光谱 MSE 结果：

| 周期数 N | alpha=0 光谱 MSE | alpha=1e-3 光谱 MSE | 结论 |
| ---: | ---: | ---: | --- |
| 5 | 0.0712 | 0.0682 | alpha=1e-3 略低 |
| 10 | 0.0960 | 0.0927 | alpha=1e-3 更低 |
| 25 | 0.1029 | 0.0984 | alpha=1e-3 更低 |
| 50 | 0.1063 | 0.1142 | alpha=1e-3 更高 |

结果说明：

```text
1. 在 N=5、10、25 时，alpha=1e-3 相比 alpha=0 取得更低的平均 MAE 和更低的光谱 MSE。
2. 在 N=10 和 N=25 时，alpha=1e-3 的误差棒更小，说明训练稳定性更好。
3. 在 N=50，也就是 100 层周期膜时，alpha=1e-3 的平均 MAE 和光谱 MSE 都高于 alpha=0。
4. 因此，alpha=1e-3 + warm-up 并不是在所有周期数下都稳定优于 alpha=0 baseline。
```

### 6.9 结果图

![阶段 4B 周期数递增 MAE](../results/periodic_shared_alpha1e-3/period_scaling_mae.png)
![阶段 4B 关键 alpha 重复实验](../results/periodic_shared_key_alpha_repeats/key_alpha_repeats_periods_10_mean_std.png)
![阶段 4B 关键周期数重复实验](../results/periodic_shared_period_repeats/period_repeats_mean_std.png)
![阶段 4B PINN loss 组成](../results/periodic_shared_alpha1e-3/periods_10/pinn_loss_components.png)

### 6.10 阶段 4B 当前结论

阶段 4B 得到的核心结论是：

```text
1. 周期共享厚度任务中，100 层周期膜在输出两个共享厚度的条件下是可学习的
2. PINN 对 alpha 非常敏感，alpha=1 会导致高周期数下明显退化
3. 小 alpha + warm-up 可以缓解 PINN 崩溃
4. alpha=1e-4 虽然在单次 alpha sweep 中表现较好，但重复实验显示稳定性不足
5. alpha=1e-3 在 N=10 key alpha repeats 中平均 MAE 最低、标准差最小
6. 关键周期数重复实验显示，alpha=1e-3 在 N=5、10、25 下有一定收益
7. 在 N=50，即 100 层周期膜下，alpha=1e-3 的平均 MAE 和光谱 MSE 均高于 alpha=0
8. PINN 的优势不是全局稳定的，而是依赖周期数、alpha 和训练策略
9. 当前不能写成“PINN 稳定优于 NN”
```

更严谨的表述为：

```text
在周期共享厚度多层膜任务中，小权重物理损失与 warm-up 训练策略可以缓解 PINN 退化问题；在 N=5、10、25 等中等周期数下，alpha=1e-3 可以改善厚度反演和光谱重构；但在 N=50 的 100 层周期膜下仍不稳定，需要后续针对高周期数单独优化。
```

### 6.11 对下一阶段的影响

阶段 4B 已经说明：当输出参数固定为两个共享厚度时，100 层周期膜可以被 NN 学习，PINN 在中等周期数下有一定收益，但在高周期数下仍不稳定。阶段 4A 则说明全参数多层膜直接扩展困难。因此，下一步自然过渡到阶段 4C：分组厚度实验。

---

## 7. 阶段 4C：分组厚度实验

### 7.1 实验目的

阶段 4C 是阶段 4B 和阶段 4A 之间的折中方案。

阶段 4B 只输出两个共享厚度：

```text
[d_SiO2_shared, d_TiO2_shared]
```

阶段 4A 输出每一层独立厚度。

阶段 4C 则按组共享厚度。例如：

```text
num_periods = 50
num_groups = 10
periods_per_group = 5
output_dim = 2 * num_groups = 20
```

网络输出：

```text
[d_SiO2_g1, d_TiO2_g1,
 d_SiO2_g2, d_TiO2_g2,
 ...
 d_SiO2_g10, d_TiO2_g10]
```

阶段 4C 用于回答：

```text
1. 分组厚度是否能在表达能力和可训练性之间取得折中
2. 分组数增加时，模型从哪里开始退化
3. 失败是否主要来自 100 层膜太复杂，还是来自多输出分组厚度本身太难
```

### 7.2 实验设置

主线脚本：

```text
src/stage4_grouped_thickness_experiments.py
```

关键参数：

```text
num_periods：周期数 N
num_groups：分组数
output_dim = 2 * num_groups
periods_per_group = num_periods / num_groups
```

分组展开示例：

```text
num_periods = 6
num_groups = 3
periods_per_group = 2

group_thickness =
[d_sio2_g1, d_tio2_g1,
 d_sio2_g2, d_tio2_g2,
 d_sio2_g3, d_tio2_g3]

expanded_thickness =
[d_sio2_g1, d_tio2_g1, d_sio2_g1, d_tio2_g1,
 d_sio2_g2, d_tio2_g2, d_sio2_g2, d_tio2_g2,
 d_sio2_g3, d_tio2_g3, d_sio2_g3, d_tio2_g3]
```

### 7.3 已完成内容

```text
1. 新增 stage4_grouped_thickness_experiments.py
2. 支持分组厚度数据生成
3. 支持分组厚度展开为完整多层膜厚度序列
4. 支持 NN 与 PINN 对比
5. 支持 group_mae、prediction_scatter、reconstruction、loss components 输出
6. 新增 pred_mean_nm、pred_std_nm、true_mean_nm、true_std_nm、final_train_loss_thickness、final_val_loss_thickness 等诊断指标
7. 完成 groups=1、2、5、10 的初步实验
8. 完成 period-group grid 定位实验
```

### 7.4 分组展开检查

运行：

```bash
python src/stage4_grouped_thickness_experiments.py --debug-expansion-only --num-periods 6 --num-groups 3
```

检查结果正确：

```text
expanded_thickness_example_nm =
[100, 200, 100, 200,
 300, 400, 300, 400,
 500, 600, 500, 600]
```

说明分组厚度展开逻辑正确。

### 7.5 groups=1 sanity check

`num_periods=50, num_groups=1, output_dim=2` 等价于阶段 4B 周期共享厚度。

结果：

| 模型 | 平均 MAE (nm) | SiO2 MAE (nm) | TiO2 MAE (nm) | 光谱 MSE |
| --- | ---: | ---: | ---: | ---: |
| NN | 15.47 | 18.71 | 12.23 | 0.107189 |
| PINN | 15.54 | 19.15 | 11.93 | 0.107100 |

判断：

```text
groups=1 能够正常学习，平均 MAE 约 15 nm，预测散点贴近对角线。
这说明阶段 4C 的数据生成、标签归一化、训练和评估主流程基本正确。
```

### 7.6 groups=2 实验

`num_periods=50, num_groups=2, output_dim=4`

结果：

| 模型 | 平均 MAE (nm) | 最大 group MAE (nm) | 光谱 MSE |
| --- | ---: | ---: | ---: |
| NN | 95.06 | 95.48 | 0.252512 |
| PINN | 95.15 | 95.37 | 0.251767 |

判断：

```text
groups=2 没有完全退化为常数预测，但预测范围明显向中间厚度收缩。
平均 MAE 约 95 nm，说明从 output_dim=2 增加到 output_dim=4 后，任务难度显著上升。
PINN 基本没有带来额外改善。
```

### 7.7 groups=5 与 groups=10 实验

`num_periods=50, num_groups=5, output_dim=10`

| 模型 | 平均 MAE (nm) | 光谱 MSE | 预测均值 (nm) | 预测标准差 (nm) |
| --- | ---: | ---: | ---: | ---: |
| NN | 112.20 | 0.3513 | 275.42 | 13.65 |
| PINN | 112.38 | 0.3729 | 277.48 | 6.90 |

`num_periods=50, num_groups=10, output_dim=20`

| 模型 | 平均 MAE (nm) | 光谱 MSE | 预测均值 (nm) | 预测标准差 (nm) |
| --- | ---: | ---: | ---: | ---: |
| NN | 112.26 | 0.413350 | 275.07 | 1.43 |
| PINN | 112.27 | 0.403348 | 275.15 | 1.66 |

厚度范围是 50-500 nm，如果模型总是预测中间值 275 nm，理论 MAE 约为：

```text
(500 - 50) / 4 = 112.5 nm
```

判断：

```text
groups=5 和 groups=10 的平均 MAE 都接近 112.5 nm，预测均值接近 275 nm，预测标准差大幅低于真实厚度标准差，说明模型基本退化为预测均值。
```

### 7.8 period-group grid 定位实验

为判断失败原因是 100 层膜太复杂，还是分组厚度参数化本身困难，进行了 period-group grid 定位实验。

实验组合：

```text
num_periods = 10, 20, 50
num_groups = 1, 2, 5, 10
```

满足：

```text
num_periods % num_groups == 0
```

结果汇总：

| num_periods | 膜层数 | groups | 输出维度 | NN MAE | PINN MAE | 判断 |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 10 | 20 | 1 | 2 | 13.91 | 14.65 | 能学 |
| 10 | 20 | 2 | 4 | 94.98 | 94.98 | 明显变差 |
| 10 | 20 | 5 | 10 | 112.05 | 112.10 | 基本预测均值 |
| 10 | 20 | 10 | 20 | 112.23 | 112.25 | 基本预测均值 |
| 20 | 40 | 1 | 2 | 14.04 | 14.59 | 能学 |
| 20 | 40 | 2 | 4 | 94.79 | 95.32 | 明显变差 |
| 20 | 40 | 5 | 10 | 112.21 | 112.29 | 基本预测均值 |
| 20 | 40 | 10 | 20 | 112.28 | 112.27 | 基本预测均值 |
| 50 | 100 | 1 | 2 | 15.47 | 15.54 | 能学 |
| 50 | 100 | 2 | 4 | 95.06 | 95.15 | 明显变差 |
| 50 | 100 | 5 | 10 | 112.20 | 112.38 | 基本预测均值 |
| 50 | 100 | 10 | 20 | 112.26 | 112.27 | 基本预测均值 |

诊断指标进一步支持该结论：

```text
groups=1:
pred_std_nm 接近 true_std_nm，说明模型输出能随真实厚度变化。

groups=2:
pred_std_nm 明显小于 true_std_nm，说明预测开始向中间值收缩。

groups=5/10:
pred_std_nm 非常小，final_val_loss_thickness 接近 1/12 ≈ 0.0833，说明模型基本预测均值。
```

### 7.9 结果图

![阶段 4C period-group grid MAE](../results/grouped_thickness_grid/period_group_grid_mae.png)
![阶段 4C period-group grid 光谱 MSE](../results/grouped_thickness_grid/period_group_grid_spectrum_mse.png)
![阶段 4C groups=10 预测散点](../results/grouped_thickness/periods_50_groups_10/prediction_scatter_groups.png)
![阶段 4C groups=10 每组 MAE](../results/grouped_thickness/periods_50_groups_10/group_mae.png)
![阶段 4C groups=10 PINN loss 组成](../results/grouped_thickness/periods_50_groups_10/pinn_loss_components.png)
![阶段 4C groups=10 光谱重构残差](../results/grouped_thickness/periods_50_groups_10/reconstruction_with_residual.png)

### 7.10 阶段 4C 结论

阶段 4C 的核心结论是：

```text
1. groups=1 时，模型在 20、40、100 层周期膜下均可学习，说明共享厚度任务稳定可行。
2. groups=2 时，输出维度从 2 增加到 4，平均 MAE 迅速升至约 95 nm，说明模型只能学到弱趋势。
3. groups=5 或 groups=10 时，平均 MAE 接近 112.5 nm，预测值集中在 275 nm 附近，厚度损失接近 1/12，说明模型基本退化为预测均值。
4. 该退化现象在 num_periods=10、20、50 中都存在，因此问题不是单纯来自 100 层膜过厚，而是分组厚度多参数反演本身存在严重耦合。
5. 当前 MLP 和 alpha=1e-3 的 PINN 训练策略难以解决该多输出耦合问题。
6. PINN 在阶段 4C 中没有显著改善厚度 MAE，也不能阻止预测均值退化。
```

更严谨的表述为：

```text
阶段 4C 结果表明，分组厚度方案虽然在结构上连接了周期共享厚度和全参数多层膜，但在当前 MLP 框架下，输出参数数量稍有增加即会导致严重退化。这说明多层膜厚度反演的主要瓶颈不是 TMM 代码或共享厚度展开，而是多输出厚度参数之间的强耦合和反问题多解性。
```

### 7.11 对下一阶段的影响

阶段 4C 说明继续直接增加网络输出维度不是当前最有效路线。后续不应盲目继续扩大分组数或直接推进全参数 100 层，而应转向：

```text
NN/PINN 给出初值
传统非线性最小二乘优化进行精修
```

这也是阶段 5 的核心思路。

---

## 8. 阶段 5：NN/PINN 初值 + least_squares 优化精修

### 8.1 实验目的

阶段 5 的目标是验证“神经网络初值 + 传统非线性最小二乘优化”的混合反演路线是否有效。

前面阶段已经表明：

```text
1. 直接让神经网络输出高维多层膜厚度容易退化。
2. 周期共享厚度可以降低输出维度，使多周期膜保持可学习。
3. 分组厚度一旦输出维度增加，参数耦合迅速增强。
```

因此，阶段 5 不再单纯追求神经网络直接输出最终膜厚，而是测试：

```text
R_input -> NN/PINN -> d_init -> least_squares -> d_refined
```

即利用 NN/PINN 提供较好的初值，再由 TMM 光谱残差驱动 `least_squares` 做局部精修。

### 8.2 优化目标与初值来源

优化目标：

```text
min || TMM(d) - R_input ||^2
```

比较的初值方法：

```text
1. midpoint_init：固定中间厚度 275 nm
2. random_init：随机厚度初值，多次随机启动
3. nn_init：普通 NN 预测厚度
4. pinn_init：PINN 预测厚度
```

记录指标：

```text
1. 优化前 MAE
2. 优化后 MAE
3. 优化前光谱 MSE
4. 优化后光谱 MSE
5. least_squares 迭代次数 nfev
6. 优化前后厚度变化 delta_d_norm
7. 优化成功率和计算时间
```

### 8.3 bilayer 双层膜精修实验

实验结构：

```text
Air / SiO2 / TiO2 / Si
```

优化变量：

```text
[d_SiO2, d_TiO2]
```

正式命令：

```bash
python src/stage5_refinement_experiments.py --task bilayer --results-dir results/stage5_refinement --material-dir materials --data-dir data/bilayer --num-refine-samples 200 --random-starts 3 --max-nfev 200 --loss soft_l1
```

结果图：

![阶段 5 bilayer MAE 精修对比](../results/stage5_refinement/bilayer/refinement_mae_comparison.png)
![阶段 5 bilayer 光谱 MSE 精修对比](../results/stage5_refinement/bilayer/refinement_spectrum_mse_comparison.png)
![阶段 5 bilayer 迭代次数对比](../results/stage5_refinement/bilayer/nfev_comparison.png)
![阶段 5 bilayer 优化前后预测散点](../results/stage5_refinement/bilayer/prediction_scatter_before_after.png)
![阶段 5 bilayer 优化前后光谱重构](../results/stage5_refinement/bilayer/example_reconstruction_before_after.png)

代表性结果：

| 初值方法 | 优化前 MAE (nm) | 优化后 MAE (nm) | 优化前光谱 MSE | 优化后光谱 MSE | median nfev |
| --- | ---: | ---: | ---: | ---: | ---: |
| midpoint_init | 107.59 | 113.27 | 0.024661 | 0.007545 | 35.5 |
| random_init | 115.68 | 102.84 | 0.018139 | 0.004547 | 22.0 |
| nn_init | 11.06 | 1.98 | 0.003521 | 0.000062 | 6.0 |
| pinn_init | 11.24 | 1.59 | 0.003112 | 0.000070 | 6.0 |

分析：

```text
1. NN/PINN 初值本身已明显优于 midpoint/random。
2. least_squares 对 NN/PINN 初值非常有效，可将 MAE 降到 1-2 nm。
3. NN/PINN 初值只需要约 6 次函数评估，说明初值接近正确解。
4. midpoint/random 初值即使降低了光谱 MSE，也不一定能得到正确厚度。
5. bilayer 是阶段 5 中精修效果最明显的任务。
```

阶段结论：

```text
bilayer 双层膜任务中，神经网络初值 + least_squares 精修路线成立。
神经网络不仅可以直接预测厚度，也可以作为传统优化的高质量初值。
```

### 8.4 periodic_shared N=50 精修实验

实验结构：

```text
Air / (SiO2 / TiO2)^50 / Si
```

膜层数：

```text
100 层
```

优化变量仍为两个共享厚度：

```text
[d_SiO2_shared, d_TiO2_shared]
```

正式命令：

```bash
python src/stage5_refinement_experiments.py --task periodic_shared --results-dir results/stage5_refinement --material-dir materials --num-periods 50 --num-refine-samples 200 --random-starts 3 --max-nfev 200 --loss soft_l1
```

结果图：

![阶段 5 N=50 周期共享厚度 MAE 精修对比](../results/stage5_refinement/periodic_shared_N50/refinement_mae_comparison.png)
![阶段 5 N=50 周期共享厚度光谱 MSE 精修对比](../results/stage5_refinement/periodic_shared_N50/refinement_spectrum_mse_comparison.png)
![阶段 5 N=50 周期共享厚度预测散点](../results/stage5_refinement/periodic_shared_N50/prediction_scatter_before_after.png)
![阶段 5 N=50 周期共享厚度光谱重构](../results/stage5_refinement/periodic_shared_N50/example_reconstruction_before_after.png)

阶段判断：

```text
1. NN/PINN 初值明显优于 midpoint/random 初值。
2. least_squares 确实在迭代，并且能小幅降低光谱 MSE。
3. 但厚度 MAE 几乎不变，说明 N=50 高周期数任务中精修厚度收益有限。
4. 高周期数周期膜的目标函数更复杂，局部极值和多解性更强。
```

### 8.5 periodic_shared 周期数对比精修实验

为了判断 least_squares 从哪个周期数开始失效，进一步测试：

```text
N = 5, 10, 25, 50
```

正式命令：

```bash
python src/stage5_refinement_experiments.py --task periodic_shared --run-period-sweep --sweep-periods "5,10,25,50" --results-dir results/stage5_refinement_period_sweep --material-dir materials --num-refine-samples 200 --random-starts 3 --max-nfev 200 --loss soft_l1
```

总输出：

```text
results/stage5_refinement_period_sweep/period_sweep_refinement_summary.csv
results/stage5_refinement_period_sweep/period_sweep_mae_comparison.png
results/stage5_refinement_period_sweep/period_sweep_spectrum_mse_comparison.png
results/stage5_refinement_period_sweep/period_sweep_nfev_comparison.png
results/stage5_refinement_period_sweep/period_sweep_improvement.png
```

结果图：

![阶段 5 周期数对比 MAE](../results/stage5_refinement_period_sweep/period_sweep_mae_comparison.png)
![阶段 5 周期数对比光谱 MSE](../results/stage5_refinement_period_sweep/period_sweep_spectrum_mse_comparison.png)
![阶段 5 周期数对比迭代次数](../results/stage5_refinement_period_sweep/period_sweep_nfev_comparison.png)
![阶段 5 周期数对比 MAE 改善](../results/stage5_refinement_period_sweep/period_sweep_improvement.png)

NN/PINN 初值结果：

| 周期数 N | 膜层数 | NN 初值 MAE | NN 精修后 MAE | NN 改善 | PINN 初值 MAE | PINN 精修后 MAE | PINN 改善 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 10 | 12.55 | 3.44 | 9.11 | 12.16 | 3.09 | 9.07 |
| 10 | 20 | 12.67 | 9.09 | 3.58 | 12.65 | 7.88 | 4.77 |
| 25 | 50 | 14.29 | 13.76 | 0.53 | 13.91 | 13.34 | 0.57 |
| 50 | 100 | 16.11 | 16.04 | 0.07 | 15.39 | 15.27 | 0.12 |

分析：

```text
1. N=5 时，精修效果非常明显，NN/PINN 初值 MAE 从约 12 nm 降到约 3 nm。
2. N=10 时，精修仍有效，但改善幅度下降。
3. N=25 时，精修只带来约 0.5 nm 改善。
4. N=50 时，精修几乎不再改善厚度 MAE。
5. 失效拐点大致出现在 N=10 到 N=25 之间。
6. 光谱 MSE 的改善也随周期数增加而迅速减弱。
7. midpoint/random 初值整体不稳定，说明传统优化强烈依赖初值。
```

### 8.6 bilayer 噪声条件下的精修实验

完成 bilayer 无噪声精修后，进一步验证该路线在非理想输入下是否仍然有效。无噪声实验中，数据生成和优化拟合使用同一个 TMM，因此 `least_squares` 可以取得很高精度；但真实实验光谱会包含噪声、缩放误差、基线漂移和材料参数偏差。当前先加入最基础的高斯噪声，测试精修流程的鲁棒性。

实验逻辑：

```text
R_noisy = R_clean + noise_level * randn_like(R_clean)
R_noisy clip 到 [0,1]
NN/PINN 用 R_noisy 预测初值
least_squares 优化目标为 min ||TMM(d) - R_noisy||^2
厚度真值保持不变
```

测试噪声水平：

```text
0%, 1%, 3%, 5%, 10%
```

正式实验命令：

```bash
python src/stage5_refinement_experiments.py --task bilayer --run-noise-sweep --noise-levels "0,0.01,0.03,0.05,0.10" --results-dir results/stage5_refinement_noise --material-dir materials --data-dir data/bilayer --num-refine-samples 200 --random-starts 3 --max-nfev 200 --loss soft_l1
```

主要输出：

```text
results/stage5_refinement_noise/bilayer_noise/noise_sweep_refinement_summary.csv
results/stage5_refinement_noise/bilayer_noise/noise_sweep_mae_comparison.png
results/stage5_refinement_noise/bilayer_noise/noise_sweep_spectrum_mse_comparison.png
results/stage5_refinement_noise/bilayer_noise/noise_sweep_nfev_comparison.png
results/stage5_refinement_noise/bilayer_noise/noise_sweep_improvement.png
```

结果图：

![阶段 5 bilayer 噪声精修 MAE 对比](../results/stage5_refinement_noise/bilayer_noise/noise_sweep_mae_comparison.png)
![阶段 5 bilayer 噪声精修光谱 MSE 对比](../results/stage5_refinement_noise/bilayer_noise/noise_sweep_spectrum_mse_comparison.png)
![阶段 5 bilayer 噪声精修迭代次数对比](../results/stage5_refinement_noise/bilayer_noise/noise_sweep_nfev_comparison.png)
![阶段 5 bilayer 噪声精修 MAE 改善](../results/stage5_refinement_noise/bilayer_noise/noise_sweep_improvement.png)

可选展示图：

![阶段 5 bilayer 10% 噪声优化前后预测散点](../results/stage5_refinement_noise/bilayer_noise/noise_0p10/prediction_scatter_before_after.png)
![阶段 5 bilayer 10% 噪声优化前后光谱重构](../results/stage5_refinement_noise/bilayer_noise/noise_0p10/example_reconstruction_before_after.png)

NN/PINN 初值精修结果：

| 噪声水平 | NN 初值 MAE | NN 精修后 MAE | NN 改善 | PINN 初值 MAE | PINN 精修后 MAE | PINN 改善 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | 11.06 | 1.98 | 9.08 | 11.24 | 1.59 | 9.64 |
| 1% | 11.41 | 2.37 | 9.05 | 11.92 | 1.61 | 10.31 |
| 3% | 15.17 | 3.03 | 12.14 | 15.38 | 3.15 | 12.24 |
| 5% | 20.66 | 7.09 | 13.57 | 21.23 | 7.09 | 14.14 |
| 10% | 35.50 | 22.38 | 13.12 | 32.14 | 16.30 | 15.84 |

光谱 MSE 结果：

| 噪声水平 | NN 初始光谱 MSE | NN 精修后光谱 MSE | PINN 初始光谱 MSE | PINN 精修后光谱 MSE |
| ---: | ---: | ---: | ---: | ---: |
| 0% | 0.003521 | 0.000062 | 0.003112 | 0.000070 |
| 1% | 0.003778 | 0.000165 | 0.003622 | 0.000163 |
| 3% | 0.006411 | 0.000957 | 0.006226 | 0.000959 |
| 5% | 0.010648 | 0.002884 | 0.010443 | 0.002586 |
| 10% | 0.020499 | 0.009516 | 0.018749 | 0.008825 |

现象分析：

```text
1. 0-3% 噪声下，NN/PINN 精修后 MAE 保持在约 1.6-3.2 nm，说明中低噪声下精修仍然有效。
2. 5% 噪声下，精修后 MAE 上升到约 7 nm，但仍明显优于优化前。
3. 10% 噪声下，精修后误差进一步升高；NN 为 22.38 nm，PINN 为 16.30 nm。
4. PINN 初值在 10% 高噪声下明显优于 NN 初值，说明物理约束训练可能提高初值的噪声鲁棒性。
5. midpoint_init 精修后仍约 109-113 nm，random_init 精修后仍约 102-104 nm，说明传统优化强烈依赖初值。
6. 所有初值的光谱 MSE 在精修后均下降，但高噪声下厚度 MAE 仍明显升高，说明光谱拟合改善不等于厚度完全准确。
```

### 8.7 10% 高噪声下 least_squares loss 对比

由于 10% 噪声下精修误差明显升高，进一步比较 `linear`、`soft_l1` 和 `huber` 三种 `least_squares` loss，判断鲁棒 loss 是否能显著改善高噪声条件下的厚度精修。

合并运行命令：

```powershell
foreach ($loss in @("linear","soft_l1","huber")) { python src/stage5_refinement_experiments.py --task bilayer --run-noise-sweep --noise-levels "0.10" --results-dir "results/stage5_refinement_noise_loss_$loss" --material-dir materials --data-dir data/bilayer --num-refine-samples 200 --random-starts 3 --max-nfev 200 --loss $loss; if ($LASTEXITCODE -ne 0) { Write-Host "实验失败: $loss"; exit $LASTEXITCODE } }
```

结果文件：

```text
results/stage5_refinement_noise_loss_linear/bilayer_noise/noise_sweep_refinement_summary.csv
results/stage5_refinement_noise_loss_soft_l1/bilayer_noise/noise_sweep_refinement_summary.csv
results/stage5_refinement_noise_loss_huber/bilayer_noise/noise_sweep_refinement_summary.csv
```

结果图：

![阶段 5 10% 噪声 linear loss MAE 对比](../results/stage5_refinement_noise_loss_linear/bilayer_noise/noise_sweep_mae_comparison.png)
![阶段 5 10% 噪声 soft_l1 loss MAE 对比](../results/stage5_refinement_noise_loss_soft_l1/bilayer_noise/noise_sweep_mae_comparison.png)
![阶段 5 10% 噪声 huber loss MAE 对比](../results/stage5_refinement_noise_loss_huber/bilayer_noise/noise_sweep_mae_comparison.png)

NN/PINN 初值的核心结果：

| loss | NN 精修后 MAE (nm) | PINN 精修后 MAE (nm) | NN 精修后光谱 MSE | PINN 精修后光谱 MSE | NN median nfev | PINN median nfev |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| linear | 22.88 | 16.30 | 0.009510 | 0.008825 | 12 | 11 |
| soft_l1 | 22.38 | 16.30 | 0.009516 | 0.008825 | 12 | 11 |
| huber | 22.88 | 16.30 | 0.009510 | 0.008825 | 12 | 11 |

四种初值在 10% 噪声下的代表性结果：

| loss | midpoint 精修后 MAE | random 精修后 MAE | NN 精修后 MAE | PINN 精修后 MAE |
| --- | ---: | ---: | ---: | ---: |
| linear | 108.99 | 103.08 | 22.88 | 16.30 |
| soft_l1 | 108.92 | 102.55 | 22.38 | 16.30 |
| huber | 108.99 | 103.08 | 22.88 | 16.30 |

分析：

```text
1. linear、soft_l1 和 huber 的结果非常接近。
2. soft_l1 仅在 NN 初值下略优，NN 精修后 MAE 为 22.38 nm；linear/huber 为 22.88 nm。
3. PINN 初值下三种 loss 几乎完全一致，精修后 MAE 均约为 16.30 nm。
4. midpoint/random 初值仍在 100 nm 量级，说明高噪声下传统优化仍强烈依赖初值质量。
5. 当前 10% 高斯噪声设置下，主要瓶颈不是 loss 类型，而是噪声导致的目标函数偏移和初值质量。
6. PINN 初值在三种 loss 下均明显优于 NN 初值，是高噪声条件下更值得强调的结果。
```

### 8.8 阶段 5 结论

阶段 5 的核心结论是：

```text
1. NN/PINN 初值 + least_squares 精修在 bilayer 双层膜中非常有效。
2. bilayer 噪声条件下，0-3% 噪声精修后仍可保持 1.6-3.2 nm 的较高精度。
3. bilayer 5% 噪声下精修后 MAE 约 7 nm，仍明显优于精修前。
4. bilayer 10% 噪声下精修误差明显升高，但 PINN 初值优于 NN 初值。
5. 10% 高噪声下，linear、soft_l1 和 huber 三种 loss 结果非常接近，soft_l1 仅在 NN 初值下略优。
6. 在低周期数周期膜中，精修同样有效，尤其 N=5。
7. 随周期数增加，周期膜光谱复杂度、多解性和局部极值问题增强，精修收益迅速下降。
8. N=25 和 N=50 中，least_squares 只能带来很小厚度改善，不能显著突破 NN/PINN 初值精度。
9. midpoint/random 初值不稳定，说明神经网络初值对传统优化具有明确价值。
10. 光谱 MSE 降低不一定保证厚度 MAE 大幅下降，尤其在高噪声或高周期数条件下更明显。
```

更严谨的表述为：

```text
神经网络在薄膜反演中的作用可以从“直接预测最终厚度”扩展为“为传统优化提供高质量初值”。该策略在双层膜和低周期数周期膜中效果明显，并在中低噪声条件下保持较好鲁棒性；但其有效性受到噪声水平、膜系复杂度、目标函数多解性和局部极值的共同限制。在当前 10% 高斯噪声下，简单更换 least_squares loss 难以显著解决厚度误差升高问题。
```

### 8.9 对后续工作的影响

阶段 5 说明，后续不应直接把 least_squares 精修推广到所有多层膜任务。更合理的下一步是：

```text
1. 在 bilayer 任务中加入材料 n/k 偏差，验证模型误差影响。
2. 在 bilayer 任务中加入基线漂移、反射率缩放误差和波长采样误差。
3. 在低周期数 periodic_shared 任务中做噪声精修验证。
4. 后期再考虑分组厚度或全参数多层膜精修。
5. 如果继续处理高噪声，需要考虑显式噪声建模、正则化或多光谱/多角度约束，而不仅是更换 loss。
```

---

## 9. 阶段 6：100 层膜分段区间随机厚度反演

### 9.1 实验动机

阶段 4C 中，分组厚度实验把每组厚度都放在 `50-500 nm` 大范围内随机。结果表明，当输出维度从 2 增加到 4 后性能明显下降，`groups=5/10` 时模型基本退化为预测均值。这说明“大范围多输出随机厚度”对当前 MLP 来说过难。

阶段 6 根据师兄建议，测试更强先验的“分段区间随机”设定：每个分段只在一个已知小区间内随机。该任务仍然使用 100 层膜结构，但通过分段区间先验降低反问题自由度。阶段 6 的核心目标不是证明 100 层完全随机膜已经解决，而是定位单条反射率光谱下 100 层分段随机膜的可反演边界。

### 9.2 模型结构

膜系结构：

```text
Air / (SiO2 / TiO2)^50 / Si
```

网络输出：

```text
[d_SiO2_seg1, d_TiO2_seg1,
 d_SiO2_seg2, d_TiO2_seg2,
 ...
 d_SiO2_segK, d_TiO2_segK]
```

每个 segment 内的所有周期共享该段 SiO2/TiO2 厚度。PINN 计算光谱损失时，会先把 segment 输出展开成完整 100 层厚度，再送入 TMM 重构反射率光谱。

### 9.3 baseline 与诊断指标

阶段 6 必须加入 `segment_midpoint_baseline`。例如区间 `50-100 nm` 的中点是 `75 nm`，baseline 直接预测该段 SiO2 和 TiO2 都为 `75 nm`。

如果区间宽度是 `w`，均匀分布下只预测中点的理论 MAE 为：

```text
w / 4
```

因此判断标准是：

```text
1. 如果 NN/PINN MAE 明显低于 midpoint baseline，说明模型从光谱中学到了有效厚度信息。
2. 如果 NN/PINN MAE 接近 midpoint baseline，说明模型主要利用了分段区间先验。
3. 如果 pred_std / true_std 明显小于 1，说明预测向区间中点收缩。
4. Pearson correlation 越接近 0，说明预测值越不能跟随真实区间内部变化。
```

### 9.4 已完成内容

已新增并完善脚本：

```text
src/stage6_segmented_interval_random_experiments.py
```

已支持：

```text
1. Air / (SiO2 / TiO2)^N / Si 固定周期结构。
2. --segment-intervals 指定分段小区间。
3. segment_midpoint_baseline、MLP-NN、MLP-PINN 三者对比。
4. per-output pred_std / true_std 和 Pearson correlation 诊断。
5. --run-segment-count-sweep 比较不同分段数。
6. --interval-mode fixed_range，将固定总范围按 segment 数均匀切分。
7. segment_count_sweep_relative_mae.png，用于比较不同区间宽度下相对 midpoint baseline 的表现。
```

### 9.5 阶段 6A：segments=5、interval width=50 nm

阶段 6A 已完成 `segments=5`、`interval width=50 nm` 的正式实验。该实验的关键意义是：如果模型只能预测每段区间中点，那么平均 MAE 理论上约为 `12.5 nm`；只有低于该 baseline，才能说明模型利用了光谱中的区间内部厚度信息。

正式实验代表性指标：

| 模型 | 平均 MAE (nm) | 相比 midpoint baseline 改善 |
| --- | ---: | ---: |
| segment_midpoint_baseline | 约 12.49 | 0 |
| MLP-NN | 约 10.97 | 约 1.52 nm |
| MLP-PINN | 约 11.80 | 约 0.69 nm |

当前观察：

```text
1. MLP-NN 略优于 segment midpoint baseline，说明模型从光谱中学到了一部分区间内部厚度信息。
2. MLP-PINN 也略优于 baseline，但差于 MLP-NN。
3. 改善主要来自 TiO2，SiO2 基本接近 midpoint baseline。
4. 预测散点仍呈现明显分段水平带，说明模型仍有向区间中点收缩的趋势。
5. 原先整体 pred_std_vs_true_std 容易被不同 segment 区间中心差异误导，因此新增 per-output 统计。
```

严谨结论：

```text
分段区间先验可以缓解 100 层随机膜反演难度，但当前模型对区间内部随机厚度的反演能力仍有限。阶段 6A 不能说明 100 层随机膜问题已经解决，只能说明在强分段先验下，MLP-NN 能略优于中点 baseline。
```

### 9.6 阶段 6B：fixed_range segment count sweep

早期 `consecutive_width` 方式保持每段区间宽度为 `50 nm`，但 `segments=10` 时会生成 `500-550 nm`，超出默认 `50-500 nm` 厚度范围。为避免该问题，阶段 6B 补充 `fixed_range` sweep：固定总范围 `50-500 nm`，再按 `num_segments` 均匀切分。

`fixed_range` 设置如下：

| num_segments | output_dim | 区间宽度 | midpoint 理论 MAE |
| ---: | ---: | ---: | ---: |
| 2 | 4 | 225 nm | 56.25 nm |
| 5 | 10 | 90 nm | 22.50 nm |
| 10 | 20 | 45 nm | 11.25 nm |

正式结果：

| num_segments | baseline MAE | NN MAE | PINN MAE | NN relative MAE | PINN relative MAE | NN corr | PINN corr | NN std ratio | PINN std ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 55.51 | 28.45 | 29.19 | 0.506 | 0.519 | 0.811 | 0.801 | 0.829 | 0.842 |
| 5 | 22.48 | 20.48 | 21.24 | 0.910 | 0.944 | 0.341 | 0.274 | 0.335 | 0.233 |
| 10 | 11.26 | 11.26 | 11.26 | 1.001 | 1.001 | 0.032 | -0.002 | 0.027 | 0.026 |

其中：

```text
relative MAE = mean MAE / theoretical midpoint MAE
std ratio = pred_std / true_std
```

阶段 6B 的核心结论：

```text
1. segments=2 时，NN/PINN 明显优于 midpoint baseline，说明强分段先验下 100 层膜可反演。
2. segments=5 时，NN/PINN 只有有限改善，且 pred_std/true_std 明显降低，说明已经出现中点收缩。
3. segments=10 时，NN/PINN 与 midpoint baseline 基本相同，correlation 接近 0，pred_std/true_std 接近 0，说明模型几乎无法识别各 segment 内部随机厚度变化。
4. fixed_range 修正后 segments=10 仍然退化，说明退化主要来自输出维度增加和多参数耦合，不是此前 500-550 nm 区间越界造成的假象。
5. 当前单角度反射率 + MLP/PINN 框架的可行边界大致在 segments=2 到 segments=5 之间，继续增加 segment 数不是有效主线。
```

### 9.7 运行命令

阶段 6A 正式实验：

```bash
python src/stage6_segmented_interval_random_experiments.py --results-dir results/stage6_segmented_interval_random --material-dir materials --num-periods 50 --segment-intervals "50-100,100-150,150-200,200-250,250-300" --num-samples 10000 --num-points 512 --epochs 50 --batch-size 256 --alpha 1e-3 --warmup-epochs 20 --retrain
```

阶段 6B fixed_range 正式实验：

```bash
python src/stage6_segmented_interval_random_experiments.py --results-dir results/stage6_segment_count_sweep_fixed_range --material-dir materials --num-periods 50 --run-segment-count-sweep --segment-counts "2,5,10" --interval-start 50 --interval-end 500 --interval-mode fixed_range --num-samples 10000 --num-points 512 --epochs 50 --batch-size 256 --alpha 1e-3 --warmup-epochs 20 --retrain
```

### 9.8 主要输出文件

阶段 6A 默认 5 段实验输出到：

```text
results/stage6_segmented_interval_random/segments_5/
```

阶段 6B fixed_range sweep 汇总输出：

```text
results/stage6_segment_count_sweep_fixed_range/segment_count_sweep_summary.csv
results/stage6_segment_count_sweep_fixed_range/segment_count_sweep_mae.png
results/stage6_segment_count_sweep_fixed_range/segment_count_sweep_improvement.png
results/stage6_segment_count_sweep_fixed_range/segment_count_sweep_relative_mae.png
results/stage6_segment_count_sweep_fixed_range/segment_count_sweep_std_ratio.png
results/stage6_segment_count_sweep_fixed_range/segment_count_sweep_corr.png
results/stage6_segment_count_sweep_fixed_range/segment_count_sweep_material_mae.png
```

### 9.9 对后续阶段的影响

阶段 6B 说明，在单条垂直入射反射率光谱输入下，简单增加 100 层膜的分段数会迅速触发中点收缩。由此可得出两点后续判断：

```text
1. 不应继续盲目做 segments=20、segments=50 或每层独立随机 100 输出版本。
2. 下一步应转向更贴近真实制备过程的 100 层制程误差模型，或者引入多观测输入提高反演信息量。
```

当前优先级是：先做单观测下的 100 层制程误差模型反演，再考虑多观测 PINN。

---


## 10. 阶段 7：100 层制程误差模型反演

### 10.1 阶段目标

阶段 7 将研究对象从“完全随机厚度”转向更贴近真实制备过程的制程误差反演。核心假设是：真实多层膜通常具有已知设计厚度，实际厚度围绕设计值产生材料沉积速率误差、线性漂移或分段工艺误差。

```text
已知 d_design + 制程误差参数 -> d_actual -> TMM 光谱 -> NN/PINN 反演误差参数
```

该阶段仍使用 100 层结构：

```text
Air / (SiO2 / TiO2)^50 / Si
```

### 10.2 低维制程误差结果

| task | 输出维度 | baseline MAE | NN MAE | PINN MAE | 主要结论 |
| --- | ---: | ---: | ---: | ---: | --- |
| material_scale | 2 | 6.17 | 0.81 | 0.88 | 整体沉积 scale 可高精度反演 |
| linear_drift | 4 | 6.47 | 1.06 | 1.45 | 线性漂移可反演，TiO2 参数更容易 |
| segmented_process_error, segments=2 | 4 | 3.13 | 0.91 | 1.01 | 明显有效 |
| segmented_process_error, segments=5 | 10 | 3.13 | 2.32 | 2.30 | 有限有效 |
| segmented_process_error, segments=10 | 20 | 3.12 | 2.64 | 2.61 | 弱有效但仍优于 baseline |

阶段 7 说明，100 层膜在“已知设计 + 少量或中等维制程误差参数”下可以有效反演；但输出维度继续增加时，相关系数和预测标准差比例会下降。

### 10.3 design profile sweep

阶段 7D 将设计厚度 profile 从简单周期膜扩展到 `periodic`、`chirped` 和 `random_filter_like`。结果显示：周期和啁啾设计下低维制程误差较容易反演；复杂 `random_filter_like` 设计下，即使设计 profile 已知，单观测反演仍明显变难。

![阶段 7 design profile sweep MAE](../results/stage7_design_profile_process_error/design_profile_sweep_thickness_mae.png)

### 10.4 random_filter_like alpha sweep

针对阶段 7D 中 `random_filter_like` 设计 profile 下 PINN 塌缩的问题，进一步做了 alpha sweep。结果如下：


| task | baseline MAE | NN MAE | 最佳 PINN alpha | 最佳 PINN MAE | 最佳 PINN corr | 最佳 PINN std ratio | 判断 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| material_scale | 3.04 | 1.85 | 1e-6 | 1.81 | 0.562 | 0.558 | 与 NN 接近，但高 alpha 易塌缩 |
| linear_drift | 3.44 | 2.46 | 0 | 2.46 | 0.421 | 0.408 | 不优于 NN |
| segmented_process_error | 3.08 | 2.88 | 0 | 2.94 | 0.155 | 0.167 | 不优于 NN |

![阶段 7 alpha sweep MAE](../results/stage7_random_filter_like_alpha_sweep/alpha_sweep_thickness_mae.png)
![阶段 7 alpha sweep correlation](../results/stage7_random_filter_like_alpha_sweep/alpha_sweep_corr.png)

### 10.5 阶段 7 结论

```text
1. 100 层膜不是完全不可反演，关键是参数化方式。
2. 已知设计 + 低维制程误差比每层完全独立随机更贴近真实制备。
3. material_scale 和 linear_drift 是当前最稳定的制程误差任务。
4. segmented_process_error 能反映工艺阶段变化，但输出维度增加后效果下降。
5. random_filter_like 复杂设计 profile 下单观测明显不够，PINN alpha sweep 不能稳定解决。
6. 后续应引入真正增加信息量的多角度/多偏振观测。
```

---


## 11. 阶段 8：20 层完全随机膜反演与网络结构诊断

阶段 8 回到师兄建议的路线：**先做 20 层完全随机膜，再考虑百层膜**。膜系结构为：

```text
Air / (SiO2 / TiO2)^10 / Si
```

与阶段 7 的“已知设计 profile + 制程误差”不同，阶段 8 中每一层厚度都是独立随机变量：

```text
d_i ~ Uniform(thickness_min, thickness_max), i = 1, ..., 20
```

该阶段的目标不是立即证明 100 层可行，而是重新界定“单观测光谱 + 20 个独立厚度输出”的可反演边界。

### 11.1 层数 sweep：8、12、16、20 层

厚度范围固定为 `30-70 nm`，midpoint baseline 理论 MAE 为 `10 nm`。结果如下：

| 膜层数 | baseline MAE | NN MAE | PINN MAE | NN corr | PINN corr | NN std ratio | PINN std ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 9.99 | 5.37 | 5.46 | 0.792 | 0.790 | 0.766 | 0.770 |
| 12 | 9.92 | 7.02 | 7.01 | 0.635 | 0.630 | 0.643 | 0.654 |
| 16 | 9.91 | 7.86 | 7.86 | 0.531 | 0.530 | 0.576 | 0.589 |
| 20 | 9.98 | 8.50 | 8.47 | 0.450 | 0.453 | 0.494 | 0.503 |


![阶段 8 layer sweep MAE](../results/stage8_random_multilayer_layer_sweep/layer_sweep_mae.png)
![阶段 8 layer sweep correlation](../results/stage8_random_multilayer_layer_sweep/layer_sweep_corr.png)

结论：8 层膜可以明显优于 midpoint baseline；随着层数增加，MAE 逐渐接近 baseline，相关系数和预测标准差比例持续下降。20 层时模型仍优于 midpoint，但只学到部分信息，并没有完全解决全参数随机多层膜反演。

### 11.2 厚度范围 sweep

固定 20 层膜，比较不同厚度范围：

| 厚度范围 | baseline MAE | NN MAE | PINN MAE | NN/baseline | PINN/baseline | NN corr | PINN corr | PINN std ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30-70 | 9.98 | 8.50 | 8.47 | 0.852 | 0.849 | 0.450 | 0.453 | 0.503 |
| 50-150 | 24.95 | 24.00 | 24.01 | 0.962 | 0.962 | 0.205 | 0.205 | 0.230 |
| 80-200 | 29.94 | 28.92 | 28.84 | 0.966 | 0.964 | 0.197 | 0.203 | 0.215 |
| 50-300 | 62.37 | 61.64 | 61.64 | 0.988 | 0.988 | 0.120 | 0.122 | 0.135 |
| 50-500 | 112.26 | 112.30 | 112.24 | 1.000 | 1.000 | 0.053 | 0.061 | 0.083 |


![阶段 8 thickness range sweep MAE](../results/stage8_random_multilayer_range_sweep/thickness_range_sweep_mae.png)

结论：`30-70 nm` 是当前 20 层完全随机膜中唯一明显有学习价值的范围；当范围扩大到 `50-150`、`80-200` 后，模型只剩很弱改善；`50-300` 和 `50-500` 基本接近 baseline。后续若要做 20 层随机膜主线，应先固定在窄范围 `30-70 nm`。

### 11.3 R/T/RT 输入诊断

阶段 8 曾比较 `R`、`T` 和 `RT` 输入。但诊断发现当前实现中的透射率不是独立透射观测，而基本满足能量守恒关系：

```text
T(lambda) ≈ 1 - R(lambda)
R + T ≈ 1
```

诊断结果中 `mean_abs_T_minus_1_minus_R` 约为 `7e-6` 到 `9e-6`，`corr(R,T) ≈ -1`，因此不能把 `RT` 结果解释为“反射 + 透射双观测带来独立信息”。

| input mode | NN MAE | PINN MAE | NN corr | PINN corr | NN std ratio | PINN std ratio | PINN spectrum MSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R | 8.50 | 8.47 | 0.450 | 0.453 | 0.494 | 0.503 | 0.0303 |
| T | 8.30 | 8.32 | 0.482 | 0.476 | 0.548 | 0.565 | 0.02518 |
| RT | 8.40 | 8.36 | 0.472 | 0.473 | 0.558 | 0.572 | 0.02616 |


![阶段 8 R/T 诊断示例](../results/stage8_rt_diagnostic_20layers_30_70/rt_diagnostic_examples.png)
![阶段 8 input mode spectrum MSE](../results/stage8_random_multilayer_input_mode_sweep/input_mode_sweep_spectrum_mse.png)

结论：`T` 和 `RT` 的小幅改善更像是输入表示或训练随机性的影响，而不是独立物理信息的提升。后续真正有意义的多观测应改为多角度、多偏振，而不是继续使用当前 `T≈1-R` 的 RT 输入。

### 11.4 MLP 与 CNN 对比

在 20 层、`30-70 nm`、`T` 输入、100000 样本条件下，CNN 略优于 MLP：

| model | NN MAE | PINN MAE | NN corr | PINN corr | NN std ratio | PINN std ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mlp | 7.52 | 7.54 | 0.580 | 0.578 | 0.664 | 0.668 |
| cnn | 7.34 | 7.29 | 0.618 | 0.624 | 0.679 | 0.669 |


![阶段 8 model type sweep MAE](../results/stage8_model_type_sweep_20layers_30_70_T_100k/model_type_sweep_mae.png)

因此，阶段 8 后续主线暂时采用 `CNN + T` 或等价的单通道输入作为直接模型 baseline。

### 11.5 Tandem / Hybrid Tandem 诊断

参考文献中的 tandem 思路后，阶段 8 实现了 direct、pure tandem 和 hybrid tandem 对比：

| training mode | MAE | relative to baseline | corr | std ratio | spectrum MSE | 判断 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| direct | 7.23 | 0.723 | 0.629 | 0.673 | 0.02414 | 直接监督 baseline |
| tandem | 9.97 | 0.997 | 0.368 | 0.642 | 0.003439 | 纯 tandem 光谱好但厚度几乎退化 |
| hybrid_tandem | 7.16 | 0.716 | 0.629 | 0.678 | 0.009091 | 厚度略优于 direct，光谱也更一致 |


![阶段 8 TNN sweep MAE](../results/stage8_tnn_sweep_20layers_30_70_T_100k/tnn_sweep_mae.png)
![阶段 8 TNN sweep spectrum MSE](../results/stage8_tnn_sweep_20layers_30_70_T_100k/tnn_sweep_spectrum_mse.png)

结论：pure tandem 可以显著降低光谱 MSE，但厚度 MAE 接近 midpoint baseline，说明它更容易找到“光谱上可行但厚度不真实”的解。hybrid tandem 同时保留厚度监督和光谱一致性，当前比 pure tandem 更合理。

### 11.6 Hybrid beta sweep 与随机种子重复

Hybrid tandem 中的 `beta` 控制光谱一致性项权重。结果如下：

| beta | MAE | relative to baseline | corr | std ratio | spectrum MSE |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 7.08 | 0.707 | 0.638 | 0.701 | 0.02378 |
| 0.01 | 6.91 | 0.691 | 0.651 | 0.700 | 0.02142 |
| 0.03 | 6.90 | 0.690 | 0.649 | 0.692 | 0.02024 |
| 0.10 | 7.84 | 0.784 | 0.578 | 0.667 | 0.02395 |
| 0.30 | 7.49 | 0.749 | 0.610 | 0.681 | 0.01498 |
| 1.00 | 7.69 | 0.769 | 0.583 | 0.663 | 0.01014 |
| 3.00 | 7.69 | 0.769 | 0.592 | 0.663 | 0.0059 |


![阶段 8 hybrid beta sweep MAE](../results/stage8_hybrid_beta_sweep_20layers_30_70_T_100k/hybrid_beta_sweep_mae.png)
![阶段 8 hybrid beta sweep spectrum MSE](../results/stage8_hybrid_beta_sweep_20layers_30_70_T_100k/hybrid_beta_sweep_spectrum_mse.png)

按厚度 MAE 看，`beta=0.03` 最好，MAE 约 `6.90 nm`；按光谱 MSE 看，`beta=3.0` 最低，但厚度 MAE 反而变差。因此不能只看光谱 MSE，阶段 8 仍以厚度 MAE、corr 和 std ratio 作为主指标。

随后对 `beta=0.03` 做 3 个随机种子重复：

| seed | MAE | relative to baseline | corr | std ratio | spectrum MSE |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 8.22 | 0.823 | 0.552 | 0.632 | 0.03356 |
| 1 | 6.94 | 0.693 | 0.650 | 0.690 | 0.02128 |
| 2 | 8.87 | 0.886 | 0.538 | 0.701 | 0.0288 |


三次重复的平均 MAE 为 `8.01 ± 0.98 nm`，平均 corr 为 `0.580 ± 0.061`。seed=1 的结果最好，但不能把单个最好 seed 作为最终稳定结论。

![阶段 8 best seed sweep MAE](../results/stage8_best_seed_sweep_20layers_30_70_T_beta003_100k/best_seed_sweep_mae.png)
![阶段 8 best seed sweep correlation](../results/stage8_best_seed_sweep_20layers_30_70_T_beta003_100k/best_seed_sweep_corr.png)

### 11.7 阶段 8 当前结论

```text
1. 20 层完全随机膜在 30-70 nm 窄范围内不是完全不可学，模型明显优于 midpoint baseline。
2. 随层数或厚度范围增加，模型迅速向 baseline 接近，说明单条光谱的信息量有限。
3. 当前 T ≈ 1 - R，RT 不能作为独立透射观测解释。
4. CNN 比 MLP 略好，可以作为阶段 8 之后的主网络结构。
5. pure tandem 会优先追求光谱一致性，厚度可能退化；hybrid tandem 更合理。
6. beta=0.03 在单次 sweep 中厚度 MAE 最好，但 seed 重复显示稳定性仍不足。
7. 在 20 层完全随机膜还未稳定解决前，不应直接推进 100 层完全随机厚度反演。
8. 下一步应优先引入真正增加信息量的多角度/多偏振观测。
```

---

## 12. 阶段性总表

| 阶段 | 膜系结构 | 输出参数 | 主要目的 | 当前结论 |
| --- | --- | --- | --- | --- |
| 阶段 1 | `Air / SiO2 / Si` | 1 个厚度 | 跑通最小闭环 | 流程可行 |
| 阶段 2 | `Air / SiO2 / Si` | 1 个厚度 | 系统分析单层膜 NN/PINN | 单层膜简单，PINN 优势有限 |
| 阶段 3 | `Air / SiO2 / TiO2 / Si` | 2 个厚度 | 引入参数耦合 | 默认范围和噪声下 PINN 有一定优势 |
| 阶段 4A | `Air / (SiO2 / TiO2)^N / Si` | 每层独立厚度 | 测试全参数多层膜 | 4 层后误差显著增大 |
| 阶段 4B | `Air / (SiO2 / TiO2)^N / Si` | 2 个共享厚度 | 验证 100 层周期膜版本 A | 可学习；PINN 中等周期数有效，高周期数不稳定 |
| 阶段 4C | `Air / (SiO2 / TiO2)^N / Si` | 分组共享厚度 | 折中共享厚度与全参数 | 多输出耦合严重，output_dim>=10 基本预测均值 |
| 阶段 5 | 双层膜；周期共享厚度膜 | NN/PINN 初值 + 优化后厚度 | 传统优化精修 | bilayer 和低周期数周期膜有效；bilayer 中低噪声下仍有效 |
| 阶段 6 | `Air / (SiO2 / TiO2)^50 / Si` | 分段区间随机厚度 | 验证小区间先验下 100 层膜反演边界 | fixed_range sweep 表明 segments=2 明显有效，segments=5 有限改善，segments=10 基本退化 |
| 阶段 7 | `Air / (SiO2 / TiO2)^50 / Si` | 制程误差参数 | 面向真实制备误差的 100 层膜反演 | 已完成 material_scale、linear_drift、segmented_process_error、design profile 和 alpha sweep |
| 阶段 8 | `Air / (SiO2 / TiO2)^10 / Si` | 20 层独立随机厚度 | 回到 20 层完全随机膜，诊断单观测边界 | 30-70 nm 窄范围可部分学习；范围扩大和层数增加迅速退化 |
| 阶段 9 | 20 层随机膜 + 多角度/多偏振 | 20 层独立随机厚度 | 验证真实多观测是否增加信息量 | 规划/开发中 |

---

## 13. 当前已确认结论

```text
1. PINN 在单层膜中的优势有限，在双层膜默认范围和噪声条件下有一定优势。
2. 全参数多层膜直接扩展困难，输出维度增加会导致均值/中点收缩。
3. 周期共享厚度证明：100 层膜在低输出维度参数化下仍可学习。
4. 分组厚度和分段随机厚度说明：单观测下存在明确可反演维度上限。
5. NN/PINN 初值 + least_squares 在 bilayer 和低周期数周期膜中有效，高周期数和高噪声下收益下降。
6. 100 层“已知设计 + 制程误差”比完全随机厚度更贴近真实工艺，也更可反演。
7. random_filter_like 设计 profile 下，单观测制程误差反演明显变难，调 alpha 不能稳定解决 PINN 塌缩。
8. 20 层完全随机膜在 30-70 nm 窄范围内可部分学习，但随层数或厚度范围增加迅速接近 baseline。
9. 当前 T≈1-R，RT 不能当作独立透射观测。
10. CNN 和 hybrid tandem 可改善 20 层随机膜反演，但 seed 稳定性仍不足。
```

---

## 14. 当前仍未解决的问题

```text
1. 实验主要基于仿真数据，实测数据尚未验证。
2. 物理模型仍采用垂直入射、s 波、光滑界面和相干 TMM，尚未考虑更复杂实验条件。
3. 双层膜和多层膜存在参数耦合，不同厚度组合可能产生相似光谱。
4. PINN 的光谱重构损失可能改善光谱 MSE，但不一定改善厚度 MAE。
5. PINN 对 alpha 和 warm-up 较敏感，不同任务不能直接复用同一权重。
6. 全参数多层膜输出维度过高，直接训练容易退化。
7. 周期共享厚度虽然能学习 100 层周期膜，但表达能力有限。
8. 分组厚度实验表明多输出耦合严重，当前 MLP 难以解决。
9. least_squares 精修在 bilayer 和低周期数周期膜中有效，但在高周期数周期膜中收益有限。
10. bilayer 噪声精修在 0-5% 噪声下仍有效，但 10% 高噪声下误差明显升高。
11. 10% 高噪声下 linear、soft_l1、huber 三种 loss 差异很小，仅更换 loss 不能显著解决误差升高问题。
12. 当前尚未系统加入材料偏差、基线漂移、反射率缩放、波长偏移和实测误差。
13. Stage 8 显示 20 层随机膜存在 seed 稳定性问题，单次最优结果不能作为最终稳定结论。
14. 当前 T≈1-R，RT 不是独立透射观测，后续必须使用多角度/多偏振等真正增加信息量的观测。
15. 未知层数模型和实测光谱验证仍属于后期工作。
```

---

## 15. 后续计划

### 15.1 阶段 4C 当前收束

阶段 4C 当前已经完成主要定位实验。后续不建议继续盲目扩大分组数或直接推进全参数 100 层，因为实验已经表明：

```text
output_dim=2 可学习
output_dim=4 明显退化
output_dim=10/20 基本预测均值
```

如果后续继续优化阶段 4C，应优先考虑更强网络结构、分阶段训练或引入先验约束。但这些属于后续优化，不作为当前主线。

### 15.2 阶段 5 后续扩展：材料偏差与真实误差条件

阶段 5 已经完成 bilayer、periodic_shared_N50、周期数对比精修、bilayer 噪声精修和 10% 高噪声 loss 对比实验。后续可作为辅助路线继续扩展：

```text
1. bilayer + 材料 n/k 偏差 + least_squares 精修。
2. bilayer + 基线漂移/反射率缩放误差 + least_squares 精修。
3. bilayer + 波长采样误差/波长偏移 + least_squares 精修。
4. periodic_shared N=5/10 + 噪声输入 + least_squares 精修。
5. 若继续处理高噪声，应考虑显式噪声建模、正则化或多角度/多光谱约束。
```

该路线用于验证 NN/PINN 初值在非理想条件下是否仍能辅助传统优化，但不作为当前主线。

### 15.3 阶段 7：100 层制程误差模型反演

阶段 7 是当前主线。目标是把“100 层随机厚度膜反演”转化为更贴近真实薄膜制备过程的“100 层制程误差反演”。

基本思想：

```text
d_actual = d_design + process_error
```

当前优先实现两个单观测任务：

| 子任务 | 误差模型 | 网络输出 | 现实意义 |
| --- | --- | --- | --- |
| material_scale | `d_material = s_material * d_design` | `[s_SiO2, s_TiO2]` | 反演不同材料沉积速率标定误差 |
| linear_drift | `d_i = d_design * s * (1 + a*x_i)` | `[s_SiO2, s_TiO2, a_SiO2, a_TiO2]` | 反演沉积过程中缓慢漂移误差 |

运行计划：

```bash
python src/stage7_process_error_experiments.py --results-dir results/stage7_process_error --material-dir materials --run-task-sweep --tasks "material_scale,linear_drift" --num-periods 50 --design-sio2 100 --design-tio2 150 --num-samples 10000 --num-points 512 --epochs 50 --batch-size 256 --alpha 1e-3 --warmup-epochs 20 --retrain
```

判断重点：

```text
1. NN/PINN 是否能显著优于 process_midpoint_baseline。
2. 参数 MAE、thickness MAE 和 spectrum MSE 是否同步改善。
3. pred_std/true_std 和 Pearson correlation 是否说明模型真正识别了制程误差变化。
4. PINN 的光谱约束是否能改善制程参数反演，而不只是改善光谱 MSE。
```

阶段 7 的意义：

```text
1. 仍然面向 100 层膜，而不是退回简单膜系。
2. 比完全独立随机厚度更贴近实际制备过程。
3. 通过低维制程参数降低反问题自由度。
4. 为后续多观测 PINN 和真实光谱验证提供更合理的任务定义。
```

### 15.4 阶段 9：多角度/多偏振观测框架

阶段 8 暂不立即开始，建议在阶段 7 跑通后再做。目标是增加反演信息量，突破单条反射率光谱下的多解性。

计划路线：

```text
1. 扩展 TMM：支持斜入射、s/p 偏振和多角度反射率。
2. 在 bilayer 上做多观测 sanity check。
3. 对阶段 6 fixed_range 或阶段 7 制程误差任务加入多观测输入。
4. 比较单观测 R0、多角度 R、多角度 s/p 的反演能力。
```

多观测 PINN 的光谱损失可扩展为：

```text
L_spectrum =
MSE(R_0_recon, R_0_input)
+ MSE(R_30s_recon, R_30s_input)
+ MSE(R_30p_recon, R_30p_input)
+ MSE(R_60s_recon, R_60s_input)
+ MSE(R_60p_recon, R_60p_input)
```

阶段 8 的作用是提高观测约束；阶段 7 的作用是让反演对象贴近真实制备误差。最终主线应是两者结合：

```text
多观测输入 + 100 层制程误差模型 + PINN 光谱一致性约束
```

### 13.5 后期方向：未知层数模型

未知层数模型暂作为远期方向，不是当前主线：

```text
1. 先分类层数 N，再用对应模型反演厚度。
2. 固定最大层数 N_max=100，网络输出 thickness[100] 和 mask[100]。
3. 更高级方向是序列模型，逐层输出材料类型、厚度和结束标志。
```

---

## 16. 答辩可用总结

### 16.1 研究路线总结

本项目采用“物理建模 + 神经网络反演 + 物理约束修正 + 传统优化精修”的路线。首先基于 TMM 建立薄膜反射率正向模型，再使用普通神经网络和 PINN 从反射率光谱反演膜厚。随后，在阶段 5 中将 NN/PINN 输出作为 `least_squares` 的初值，进一步测试神经网络与传统优化结合的可行性。

### 14.2 阶段推进逻辑

```text
1. 单层膜实验用于验证完整闭环。
2. 单层膜系统实验用于测试 alpha、噪声和少样本条件下 PINN 的基础作用。
3. 双层膜实验引入参数耦合，验证 PINN 在更复杂反演任务中的表现。
4. 全参数多层膜实验发现直接扩展困难，说明多层膜反演存在参数维度增加和多解性问题。
5. 周期共享厚度实验降低输出维度，验证 100 层周期膜在共享厚度假设下具有可学习性。
6. alpha sweep 和重复实验表明，PINN 对物理损失权重敏感，小 alpha + warm-up 可以缓解退化，但优势依赖周期数。
7. 分组厚度实验尝试连接共享厚度和全参数多层膜，但发现输出维度增加后模型迅速退化，说明多参数耦合是主要瓶颈。
8. 阶段 5 验证 NN/PINN 初值 + least_squares 精修，发现该方法在 bilayer 和低周期数周期膜中有效，但在高周期数周期膜中收益有限。
9. 阶段 5 噪声实验进一步表明，该精修路线在 bilayer 中低噪声条件下仍有效，但高噪声会明显降低厚度精修精度。
10. 10% 高噪声 loss 对比表明，linear、soft_l1 和 huber 差异很小，主要瓶颈仍是初值质量和噪声导致的目标函数偏移。
11. 阶段 6 fixed_range segment count sweep 表明，单观测下 100 层分段随机膜存在明确可反演边界：segments=2 明显有效，segments=5 有限有效，segments=10 基本退化。
12. 因此，后续路线转向更现实的 100 层制程误差模型，再进一步考虑多观测 PINN。
```

### 16.3 当前最重要结论

PINN 在双层膜默认范围和噪声条件下表现出一定优势，但在多层周期膜任务中并非稳定优于普通 NN。其效果强烈依赖 alpha、warm-up 和膜层参数化方式。当前结果表明，物理约束不是简单加入即可提升精度，而需要结合反问题复杂度进行权重设计和训练策略调整。

阶段 4C 和阶段 6B 进一步说明：模型退化并不只是因为 100 层膜太厚，而是因为多输出厚度参数之间存在严重耦合。阶段 6B fixed_range sweep 显示，segments=2 明显有效，segments=5 有限有效，segments=10 基本退化到 midpoint baseline，说明当前单观测框架下存在明确可反演边界。

阶段 5 说明：神经网络的作用可以从“直接预测最终膜厚”扩展为“为传统优化提供高质量初值”。在 bilayer 任务中，NN/PINN 初值结合 `least_squares` 能显著降低 MAE；在 0-3% 噪声下精修仍能保持较高精度；但高噪声和高周期数周期膜会明显削弱精修效果。10% 高噪声下，PINN 初值明显优于 NN 初值，但更换 `linear/soft_l1/huber` loss 的收益很小。

### 16.4 当前研究价值

本项目不仅验证了 PINN 在薄膜厚度反演中的可行性，也揭示了其在多层膜反演中的适用边界。阶段 4A、4B、4C 和阶段 6 的对比说明，多层膜反演的困难不仅来自膜层数增加，还来自输出参数维度、参数耦合和反问题多解性。阶段 5 进一步表明，神经网络即使无法直接解决所有高维多层膜问题，也可以作为传统优化的有效初值；阶段 7 将把研究对象转向更贴近实际制备过程的 100 层制程误差模型，使项目从“随机厚度数学问题”过渡到“薄膜制备误差非破坏性反演”问题。

### 16.5 答辩时可采用的谨慎表述

```text
本项目结果表明，PINN 在简单单层膜中优势有限，在双层膜默认范围和噪声条件下具有一定提升；但在多层周期膜中，PINN 的效果依赖于物理损失权重、warm-up 策略和膜层参数化方式。阶段 4C 分组厚度实验进一步表明，直接增加网络输出维度会导致严重的均值退化。因此，PINN 不能简单理解为一定优于普通神经网络。

阶段 5 结果表明，NN/PINN 可为 least_squares 提供有效初值。在 bilayer 和低周期数周期膜中，优化精修能够明显降低厚度误差；在 bilayer 中低噪声条件下，该方法仍保持较好鲁棒性。但随着噪声水平和周期数增加，精修效果明显减弱。10% 高噪声 loss 对比进一步说明，仅更换 least_squares loss 难以显著解决高噪声误差问题。这说明神经网络与传统优化结合具有价值，但其有效性仍受到膜系复杂度、噪声、多解性和局部极值影响。
```

---

## 17. 文件与结果索引

本文中提到的主要结果文件位于本地 `results/` 目录。由于结果图片、数据和模型权重较大，默认不会提交到 GitHub。

常用结果路径：

```text
results/stage2/advanced/
results/bilayer/
results/bilayer_analysis/
results/multilayer/
results/periodic_shared/
results/periodic_shared_alpha1e-3/
results/periodic_shared_key_alpha_repeats/
results/periodic_shared_period_repeats/
results/grouped_thickness/
results/grouped_thickness_grid/
results/stage5_refinement/
results/stage5_refinement_period_sweep/
results/stage5_refinement_noise/
results/stage5_refinement_noise_loss_linear/
results/stage5_refinement_noise_loss_soft_l1/
results/stage5_refinement_noise_loss_huber/
results/stage7_process_error/
results/stage7_design_profile_process_error/
results/stage7_random_filter_like_alpha_sweep/
results/stage8_random_multilayer_20layers_30_70/
results/stage8_hybrid_beta_sweep_20layers_30_70_T_100k/
results/stage8_best_seed_sweep_20layers_30_70_T_beta003_100k/
```

如果图片无法显示，请先运行对应实验脚本生成结果文件。

---
