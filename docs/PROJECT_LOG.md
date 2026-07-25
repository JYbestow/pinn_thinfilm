# 项目实验记录

> **文档定位**：本文件保存 Stage 1–38、Kim 2020 方法流程复现与 Five-layer 辅助分支的实验过程、参数、结果和阶段判断；项目入口与最终课题口径见仓库根目录 `README.md`。
>
> **当前状态**：最终课题要求是由一条法向反射强度光谱直接输出 20 层逐层膜厚，单层膜厚需小于 `0.05 μm`。因此 `[10,50) nm` 是当前课题对齐协议；Stage 18–19 的 `30–70 nm` 结果属于历史方法开发和消融证据，不能继续写成最终课题口径。

## 阅读说明

- 按 Stage 编号顺序阅读实验演进；
- “formal、quick、smoke、Oracle、多起点诊断”必须分开解释；
- 多角度 Stage 9–12 与最终单光谱任务使用不同输入条件，只能作为辅助对照；
- Stage 13–20 的 `30–70 nm` 或宽范围实验属于历史方法开发与边界研究；
- Stage 21 起的 `[10,50) nm` 协议与总课题“单层膜厚小于 0.05 μm”的指标一致；
- 光谱误差、局部 Jacobian 和 Oracle 候选均不能单独证明真实逐层膜厚唯一正确。

## 课题归属与研究边界

本研究是总课题“多层膜材光谱色散干涉的精准建模与参数反演”中的一个算法子任务。总课题还包括非理想表面建模、厚膜频谱分析、信号补偿与提取、材料数据库、模块集成和第三方测试。本研究只对应：

```text
高精度光谱色散干涉模型参数反演算法
    -> 基于模型拟合的超薄膜多参数反演
        -> 基于深度学习 / PINN 的 20 层膜厚反演
```

本研究的核心约束为：

```text
测量输入只有一条法向反射强度光谱 R(lambda)
膜系材料、层数、层序和材料色散已知
网络输出20个相互独立的逐层膜厚
测试阶段不使用多角度、偏振、透射率或额外实测通道
```

代码中使用的归一化波长通道只是固定采样坐标编码，不是第二条测量光谱。多角度、偏振、TFNN 测试时精修和多候选 Oracle 均只能作为辅助研究，不能替代最终单光谱直接输出指标。

当前不宣称已经完成总课题中的粗糙度、变折射率、混合材料、厚度不均匀、非相干层补偿、厚膜频谱测量或第三方实测验证。

## 项目目标与总体路线

本项目研究 **基于物理信息神经网络（Physics-Informed Neural Network, PINN）的分光干涉厚度反演方法**。目标是在已知膜系先验下，从一条反射强度光谱估计 20 层逐层真实膜厚，并分析物理约束对精度、稳定性、噪声鲁棒性和可辨识性的作用。

当前课题对齐主任务为：

```text
膜系：Air / (SiO2 / TiO2)^10 / Si
厚度：20层独立 Uniform[10,50) nm
波长：400-900 nm
测量输入：单条法向反射强度光谱 R(lambda)
固定坐标：normalized wavelength（非额外观测）
输出：20层逐层膜厚
测试：单次网络前向传播
```

项目演进分为四类证据：

### 路线A：基础链路与自由度诊断

```text
单层/双层
-> 多层独立厚度
-> 共享/分组参数化
-> 20层完全随机膜
```

Stage 1–8 用于跑通 TMM、NN、PINN 和优化链路，并证明多层膜反演难度主要受独立未知自由度影响，而不是单纯受物理层数影响。

### 路线B：增强观测辅助对照

```text
多角度/多偏振
-> 模型集成
-> 有约束可微TMM精修
```

Stage 9–12 说明增加独立观测信息可以显著提高可辨识性。Stage 12 的 `3.794 ± 0.012 nm` 结果使用多角度 s/p 光谱，不符合最终“只有一条反射光谱”的输入约束，只作为性能上限参考。

### 路线C：历史单光谱方法开发

```text
30-70 nm 单光谱
-> 固定CNN骨干
-> 不同物理损失
-> 多seed比较
-> 独立外部与噪声验证
```

Stage 18–19 在历史 `30–70 nm` 协议下确定 `CNN-PINN-Multiscale` 具有有限但可复现的精度收益，并显著降低模型 seed 波动。该结果是方法有效性证据，但不再作为最终 `<50 nm` 课题口径。

### 路线D：课题对齐与可辨识性诊断

```text
[10,50) nm formal alignment
-> 6/10/20层趋势
-> 1024/2048采样诊断
-> cINN/TFNN多解诊断
-> 候选选择与不确定性
-> Jacobian局部可辨识性
```

Stage 21 将任务正式对齐到 `[10,50) nm`，当前 clean MAE 约 `7.99 nm`。Stage 22–37 进一步表明，单光谱可以提供统计估计和候选集合，但不能保证 20 个独立膜厚的唯一真实恢复。

当前核心结论为：

> PINN 的核心价值是利用 TMM 物理约束减少明显不符合光学规律的预测、提高训练稳定性和抗噪声能力，而不是创造单条反射光谱中不存在的独立观测信息。最终报告必须同时给出膜厚误差、输出收缩、光谱一致性、多 seed 波动和可辨识性限制。

项目阶段：

```text
Stage 1-8：基础链路、参数化和20层困难定位
Stage 9-12：增强观测辅助对照
Stage 13-19：历史30-70 nm单光谱方法开发
Stage 20：宽范围采样与边界研究
Stage 21：当前[10,50) nm课题对齐benchmark
Stage 22-37：层数、多解、候选选择、覆盖率、信息波长和辅助训练诊断
```

## 实验基础设置

### 当前课题对齐主任务

| 项目 | 设置 |
| --- | --- |
| 总课题位置 | 超薄膜模型拟合与深度学习多参数反演子任务 |
| 膜系 | `Air / (SiO2 / TiO2)^10 / Si` |
| 层数 | 20层 |
| 未知量 | 20个相互独立的逐层膜厚 |
| 主厚度范围 | `[10,50) nm`，满足单层膜厚 `<0.05 μm` |
| 已知量 | 材料、层数、层序、材料色散、波长坐标 |
| 波长范围 | `400-900 nm` |
| 光谱点数 | 当前对齐与诊断主要采用1024点；历史30-70 nm方法开发主要采用256点 |
| 测量输入 | 一条法向反射强度光谱 `R(lambda)` |
| 坐标编码 | 归一化波长，非额外测量通道 |
| 输出 | 20层逐层膜厚 |
| 网络 | 一维残差CNN / CNN-PINN |
| 测试阶段 | 单次网络前向传播 |
| 实测数据 | 尚未接入，当前真实膜厚指合成数据 ground truth |

历史阶段使用过不同膜厚范围、光谱点数、网络结构和观测条件。`30-70 nm` 应标为历史方法开发协议，多角度结果应标为辅助对照，不能直接替代当前 `[10,50) nm` 单光谱主任务。

### 物理模型假设

当前课题对齐单光谱任务采用以下理想化假设：

```text
1. 各层均匀、各向同性，界面光滑且平行。
2. 使用相干TMM，不考虑粗糙度散射、横向不均匀和基底背面反射。
3. 法向入射，只使用反射强度R(lambda)。
4. 材料n(lambda)、k(lambda)由materials目录给定并固定。
5. 厚度和波长单位均为nm。
6. 网络只反演膜厚，不同时自由反演每层n/k或粗糙度。
```

增强观测 Stage 9–12 支持斜入射和 s/p 偏振，但它不满足最终单光谱输入约束，只能分开作为辅助对照报告。

复折射率：

```text
N(lambda) = n(lambda) + 1j * k(lambda)
```

传播相位：

```text
delta_i(lambda) =
2 * pi * N_i(lambda) * d_i * cos(theta_i) / lambda
```

### TMM正确性验证

Stage 13新增独立NumPy complex128 TMM，与PyTorch可微TMM进行交叉验证：

```text
max absolute error ≈ 9.21e-15
mean absolute error ≈ 2.67e-16
```

有限差分梯度检查通过。该结果用于确认PINN物理损失反向传播路径正确，而不是两个包装函数调用同一核心实现形成的伪一致性。

### 材料数据

正式材料文件：

```text
materials/SiO2.txt
materials/Si.txt
materials/TiO2-Rutile.txt
```

程序对 `n(lambda)`、`k(lambda)` 插值并形成复折射率。TiO2-Rutile的 `k` 经三次插值后可能出现约 `-6.7e-6` 的极小负值，当前做 `k>=0` clamp并记录warning。

仍需补齐：

- 数据库条目或原始文献；
- 下载日期和版本；
- 样品形态、晶向或制备条件；
- 可用波段和不确定度。

### 网络结构

历史 Stage13CNN 在 256 点协议下的输入 shape 为：

```text
[B, 2, 256]
```

通道：

```text
1. R(lambda)
2. normalized wavelength
```

结构：

```text
Conv1d 2->64, kernel=7
ResidualBlock 64, dilation=1
ResidualBlock 64, dilation=2
Conv1d 64->128, kernel=5
ResidualBlock 128, dilation=2
ResidualBlock 128, dilation=4
AdaptiveAvgPool1d(32)
Flatten 4096
Linear 4096->512
Dropout 0.1
Linear 512->256
Linear 256->20
Sigmoid
```

膜厚映射：

```text
d_pred = lower + (upper-lower) * sigmoid_output
```

参数量约 `2.525M`。

### NN与PINN损失

CNN-NN：

```text
L_total = L_thickness
```

CNN-PINN-Multiscale：

```text
L_total =
L_thickness
+ beta * L_multiscale_spectrum
```

物理路径：

```text
R_input -> CNN -> d_pred -> differentiable TMM -> R_recon
```

多尺度核：

```text
[1, 5, 11, 21]
```

物理权重通过训练早期梯度比例自动校准：

```text
target weighted physics gradient ratio = 0.03
```

该比例只表示校准时刻的目标，训练后期实际梯度比例会变化。

### 主要评价指标

| 指标 | 作用 |
| --- | --- |
| MAE / normalized MAE | 衡量真实膜厚误差；宽范围必须使用normalized MAE |
| Corr | 判断预测能否跟踪真实膜厚变化 |
| Std ratio | 判断预测分布是否向区间中点收缩 |
| Spectrum MSE | 判断预测厚度的光谱物理一致性 |
| Multiscale spectrum loss | 判断不同尺度峰谷和包络的一致性 |
| Model-seed std | 判断随机初始化稳定性 |
| Dataset-seed std | 判断外部样本集变化造成的波动 |
| Per-layer / material MAE | 定位膜层和材料差异 |
| Midpoint baseline | 均匀范围始终预测中点的理论MAE，等于范围宽度/4 |

必须联合使用厚度、相关性、分布幅度和光谱指标。光谱MSE更低不代表逐层膜厚一定更准确。

---

## Stage 1：单层膜最小闭环验证

### 实验目的

阶段 1 的目标不是追求最终精度，而是跑通完整流程：

```text
d -> TMM -> R(lambda)
R(lambda) -> NN -> d_pred
R(lambda) -> PINN -> d_pred -> TMM -> R_recon(lambda)
```

该阶段用于确认 TMM 数据生成、神经网络训练、PINN 光谱重构损失和结果评估流程均能正常工作。

### 实验设置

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

### 已完成内容

```text
1. 实现单层膜 TMM 正向模型
2. 生成单层膜仿真反射率光谱数据
3. 实现普通 MLP 厚度反演网络
4. 实现 PINN 训练流程
5. 输出厚度 MAE、相对误差和光谱重构结果
```

### 结果图

![阶段 1 厚度预测散点](../results/stage1/thickness_scatter.png)
![阶段 1 光谱重构](../results/stage1/spectrum_reconstruction.png)

### 关键结果与阶段结论

阶段 1 验证了项目链路完整。普通 NN 和 PINN 都可以从单层膜反射率光谱中预测膜厚，PINN 也能够将预测膜厚重新送入 TMM 进行光谱重构。

单层膜只有一个未知厚度参数，反演难度较低，普通 NN 已经可以达到较高精度。因此，单层膜只能用于验证方法闭环，不能充分体现 PINN 的优势或局限。

### 对下一阶段的影响

阶段 1 证明代码流程可行后，项目进入阶段 2，开始系统测试 alpha 权重、噪声鲁棒性、少样本条件和光谱重构残差。

---
## Stage 2：单层膜系统实验

### 实验目的

阶段 2 继续使用单层膜结构，但不再只做最小 demo，而是系统分析 PINN 在简单单参数反演任务中的作用。重点关注：

```text
1. alpha 权重对 PINN 的影响
2. PINN 在噪声输入下的鲁棒性
3. PINN 在少样本训练下的表现
4. 光谱重构残差是否优于普通 NN
```

### 实验设置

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

### 结果图

![阶段 2 alpha sweep](../results/stage2/advanced/alpha_sweep_mean_std.png)
![阶段 2 噪声鲁棒性](../results/stage2/advanced/noise_robustness.png)
![阶段 2 少样本实验](../results/stage2/advanced/sample_efficiency.png)
![阶段 2 光谱重构残差](../results/stage2/advanced/reconstruction_with_residual.png)

### 关键结果与现象分析

阶段 2 结果表明，在理想单层膜仿真数据上，普通 NN 已经可以取得较高精度。PINN 在部分噪声、少样本和光谱重构一致性方面表现出一定优势，但优势并不总是非常明显。

单层膜任务只有一个未知厚度，输入光谱与输出厚度之间的映射较简单。由于训练数据由 TMM 生成，PINN 的物理损失也来自同一个 TMM，因此在干净仿真数据中，物理损失提供的额外信息有限。

### 阶段结论

单层膜实验说明 PINN 流程可用，并能在一定程度上提升物理一致性。但单层膜任务过于简单，不能充分体现多参数耦合、多解性和多层膜反演困难。

### 对下一阶段的影响

阶段 2 的结果推动项目进入双层膜实验。双层膜增加了一个未知厚度参数，可以更好地观察参数耦合和 PINN 物理约束的作用。

---
## Stage 3：固定结构双层膜实验

### 实验目的

阶段 3 的目标是从单层膜扩展到固定结构双层膜，验证 PINN 是否能在多参数反演任务中比普通 NN 具有更好的厚度预测精度、噪声鲁棒性和光谱物理一致性。

### 实验设置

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

### 结果图

![阶段 3 预测散点](../results/bilayer_analysis/prediction_scatter_nn_vs_pinn.png)
![阶段 3 误差直方图](../results/bilayer_analysis/error_histogram_nn_vs_pinn.png)
![阶段 3 噪声鲁棒性](../results/bilayer/noise_robustness.png)
![阶段 3 光谱重构残差](../results/bilayer/reconstruction_with_residual.png)
![阶段 3 网络结构对比](../results/bilayer_analysis/architecture_comparison.png)
![阶段 3 厚度范围对比](../results/bilayer_analysis/thickness_range_comparison.png)

### 主线结果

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

### 噪声鲁棒性实验

噪声只在测试集输入光谱上加入，并在加噪后 clip 到 `[0,1]`。厚度真值保持不变。

| 噪声水平 | NN 平均 MAE (nm) | PINN 平均 MAE (nm) |
| ---: | ---: | ---: |
| 0% | 7.23 | 6.02 |
| 1% | 7.78 | 6.45 |
| 3% | 11.26 | 9.57 |
| 5% | 16.48 | 14.37 |
| 10% | 32.74 | 30.07 |

阶段 3 噪声实验中，PINN 在各噪声水平下的平均 MAE 均低于 NN，说明 TMM 光谱重构约束在当前双层膜设置下提升了模型对输入扰动的稳定性。

### 少样本实验

| 训练样本数 | NN 平均 MAE (nm) | PINN 平均 MAE (nm) |
| ---: | ---: | ---: |
| 100 | 74.29 ± 5.10 | 79.69 ± 5.67 |
| 500 | 34.53 ± 0.85 | 36.93 ± 2.28 |
| 1000 | 24.35 ± 1.33 | 24.32 ± 0.68 |
| 5000 | 9.67 ± 0.07 | 8.46 ± 0.36 |
| 7000 | 6.92 ± 0.46 | 6.85 ± 0.72 |

少样本实验中 PINN 优势并不稳定。在非常少样本条件下，PINN 甚至可能略差于 NN。可能原因是双层膜中 `d_SiO2` 与 `d_TiO2` 存在参数耦合，不同厚度组合可能产生相似光谱。

### MLP 与 1D-CNN 对比

| 网络结构 | 训练方式 | 平均 MAE (nm) | 光谱 MSE |
| --- | --- | ---: | ---: |
| MLP | NN | 7.03 | 0.001872 |
| MLP | PINN | 6.20 | 0.001307 |
| 1D-CNN | NN | 13.19 | 0.004735 |
| 1D-CNN | PINN | 10.06 | 0.002410 |

当前初版 1D-CNN 效果不如 MLP。可能原因包括：CNN 结构较简单、池化层损失光谱峰谷细节、全局周期信息建模不足。后续可考虑减少池化、加入残差结构、扩大感受野，或尝试 CNN + MLP 混合结构。

### 不同厚度范围实验

| 厚度范围 | 模型 | 平均 MAE (nm) | 光谱 MSE |
| --- | --- | ---: | ---: |
| 50-300 nm | NN | 3.30 | 0.000508 |
| 50-300 nm | PINN | 3.08 | 0.000376 |
| 50-500 nm | NN | 7.36 | 0.002020 |
| 50-500 nm | PINN | 6.74 | 0.001385 |
| 100-1000 nm | NN | 16.82 | 0.007431 |
| 100-1000 nm | PINN | 26.76 | 0.007955 |

结果表明，PINN 在较窄厚度范围内更容易体现优势；当厚度范围扩展到 `100-1000 nm` 时，当前 PINN 配置效果变差，需要重新搜索 alpha、训练轮数和网络结构。

### 阶段结论

阶段 3 说明，在固定结构双层膜、默认厚度范围 `50-500 nm` 下，MLP-PINN 相比 MLP-NN 表现出一定优势，平均 MAE 和光谱 MSE 均降低。噪声实验中 PINN 的鲁棒性也更好。

但 PINN 并非在所有场景下都优于 NN。少样本实验中 PINN 优势不稳定，大厚度范围 `100-1000 nm` 下当前 PINN 配置反而变差。因此应谨慎表述为：

```text
PINN 在当前双层膜默认范围和噪声实验中表现出一定优势，
但在少样本和大厚度范围场景下仍需进一步优化。
```

### 对下一阶段的影响

阶段 3 证明 PINN 在双层膜任务中具有一定价值，但也暴露出参数耦合问题。为了进一步接近多层膜实际任务，项目进入阶段 4，研究多层周期膜反演。

---
## Stage 4A：全参数多层膜实验

### 实验目的

阶段 4A 的目标是将双层膜方法直接扩展到周期多层膜，并让网络输出每一层独立厚度，测试全参数多层膜反演是否可行。

### 实验设置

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

### 已完成内容

```text
1. 新增 stage4_multilayer_experiments.py
2. 支持 Air / (SiO2 / TiO2)^N / Si
3. 支持通过 --num-periods 控制周期数
4. 网络输出维度自动等于膜层数
5. 训练时使用归一化厚度 MSE
6. PINN 使用 L_total = L_thickness + alpha * L_spectrum
7. 输出每层 MAE、平均 MAE、最大 MAE、光谱 MSE 和训练时间
```

### 结果图

![阶段 4A 层数递增 MAE](../results/multilayer/layer_scaling_mae.png)
![阶段 4A 每层 MAE](../results/multilayer/periods_2/per_layer_mae.png)
![阶段 4A 预测散点](../results/multilayer/periods_2/prediction_scatter_layers.png)
![阶段 4A 光谱重构残差](../results/multilayer/periods_2/reconstruction_with_residual.png)

### 关键结果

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

### 失败现象分析

阶段 4A 的主要问题不是代码不能运行，而是反演任务本身明显变难：

```text
1. 输出维度随膜层数快速增加
2. 多个厚度参数之间存在强耦合
3. 不同厚度组合可能产生相似反射率光谱
4. 光谱重构变好不一定代表厚度预测更准确
5. 直接使用双层膜中的 PINN 权重配置不再适用
```

特别是 PINN 在部分多层全参数任务中可以降低光谱 MSE，但厚度 MAE 反而更差。这说明模型可能为了重构光谱而牺牲真实厚度准确性。

### 阶段结论

阶段 4A 说明，直接将双层膜方法扩展到多层全参数反演会迅速失效。全参数多层膜任务受到参数维度增加、反问题多解性和训练不稳定性的共同影响。

### 对下一阶段的影响

由于全参数多层膜直接扩展困难，项目没有立即推进 100 层全参数反演，而是转向阶段 4B：周期共享厚度实验。

阶段 4B 的核心思路是降低输出参数维度：

```text
不是输出每一层独立厚度，
而是只输出 d_SiO2_shared 和 d_TiO2_shared 两个共享厚度。
```

这样可以判断多周期膜难点到底来自“层数增加”，还是主要来自“输出参数过多”。

---
## Stage 4B：周期共享厚度实验

### 实验目的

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

### 实验设置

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

### 共享厚度展开检查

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

### 初始周期共享厚度实验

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

### alpha sweep + warm-up 诊断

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

### N=10 key alpha repeats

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

### alpha=1e-3 周期数递增实验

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

### key period repeats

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

### 结果图

![阶段 4B 周期数递增 MAE](../results/periodic_shared_alpha1e-3/period_scaling_mae.png)
![阶段 4B 关键 alpha 重复实验](../results/periodic_shared_key_alpha_repeats/key_alpha_repeats_periods_10_mean_std.png)
![阶段 4B 关键周期数重复实验](../results/periodic_shared_period_repeats/period_repeats_mean_std.png)
![阶段 4B PINN loss 组成](../results/periodic_shared_alpha1e-3/periods_10/pinn_loss_components.png)

### 阶段 4B 当前结论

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

### 对下一阶段的影响

阶段 4B 已经说明：当输出参数固定为两个共享厚度时，100 层周期膜可以被 NN 学习，PINN 在中等周期数下有一定收益，但在高周期数下仍不稳定。阶段 4A 则说明全参数多层膜直接扩展困难。因此，下一步自然过渡到阶段 4C：分组厚度实验。

---
## Stage 4C：分组厚度实验

### 实验目的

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

### 实验设置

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

### 已完成内容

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

### 分组展开检查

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

### groups=1 sanity check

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

### groups=2 实验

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

### groups=5 与 groups=10 实验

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

### period-group grid 定位实验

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

### 结果图

![阶段 4C period-group grid MAE](../results/grouped_thickness_grid/period_group_grid_mae.png)
![阶段 4C period-group grid 光谱 MSE](../results/grouped_thickness_grid/period_group_grid_spectrum_mse.png)
![阶段 4C groups=10 预测散点](../results/grouped_thickness/periods_50_groups_10/prediction_scatter_groups.png)
![阶段 4C groups=10 每组 MAE](../results/grouped_thickness/periods_50_groups_10/group_mae.png)
![阶段 4C groups=10 PINN loss 组成](../results/grouped_thickness/periods_50_groups_10/pinn_loss_components.png)
![阶段 4C groups=10 光谱重构残差](../results/grouped_thickness/periods_50_groups_10/reconstruction_with_residual.png)

### 阶段 4C 结论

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

### 对下一阶段的影响

阶段 4C 说明继续直接增加网络输出维度不是当前最有效路线。后续不应盲目继续扩大分组数或直接推进全参数 100 层，而应转向：

```text
NN/PINN 给出初值
传统非线性最小二乘优化进行精修
```

这也是阶段 5 的核心思路。

---
## Stage 5：NN/PINN 初值 + least_squares 优化精修

### 实验目的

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

### 优化目标与初值来源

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

### bilayer 双层膜精修实验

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

### periodic_shared N=50 精修实验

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

### periodic_shared 周期数对比精修实验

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

### bilayer 噪声条件下的精修实验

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

### 10% 高噪声下 least_squares loss 对比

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

### 阶段 5 结论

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

### 对后续工作的影响

阶段 5 说明，后续不应直接把 least_squares 精修推广到所有多层膜任务。更合理的下一步是：

```text
1. 在 bilayer 任务中加入材料 n/k 偏差，验证模型误差影响。
2. 在 bilayer 任务中加入基线漂移、反射率缩放误差和波长采样误差。
3. 在低周期数 periodic_shared 任务中做噪声精修验证。
4. 后期再考虑分组厚度或全参数多层膜精修。
5. 如果继续处理高噪声，需要考虑显式噪声建模、正则化或多光谱/多角度约束，而不仅是更换 loss。
```

---
## Stage 6：100 层膜分段区间随机厚度反演

### 实验动机

阶段 4C 中，分组厚度实验把每组厚度都放在 `50-500 nm` 大范围内随机。结果表明，当输出维度从 2 增加到 4 后性能明显下降，`groups=5/10` 时模型基本退化为预测均值。这说明“大范围多输出随机厚度”对当前 MLP 来说过难。

阶段 6 根据师兄建议，测试更强先验的“分段区间随机”设定：每个分段只在一个已知小区间内随机。该任务仍然使用 100 层膜结构，但通过分段区间先验降低反问题自由度。阶段 6 的核心目标不是证明 100 层完全随机膜已经解决，而是定位单条反射率光谱下 100 层分段随机膜的可反演边界。

### 模型结构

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

### baseline 与诊断指标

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

### 已完成内容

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

### 阶段 6A：segments=5、interval width=50 nm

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

### 阶段 6B：fixed_range segment count sweep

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

### 运行命令

阶段 6A 正式实验：

```bash
python src/stage6_segmented_interval_random_experiments.py --results-dir results/stage6_segmented_interval_random --material-dir materials --num-periods 50 --segment-intervals "50-100,100-150,150-200,200-250,250-300" --num-samples 10000 --num-points 512 --epochs 50 --batch-size 256 --alpha 1e-3 --warmup-epochs 20 --retrain
```

阶段 6B fixed_range 正式实验：

```bash
python src/stage6_segmented_interval_random_experiments.py --results-dir results/stage6_segment_count_sweep_fixed_range --material-dir materials --num-periods 50 --run-segment-count-sweep --segment-counts "2,5,10" --interval-start 50 --interval-end 500 --interval-mode fixed_range --num-samples 10000 --num-points 512 --epochs 50 --batch-size 256 --alpha 1e-3 --warmup-epochs 20 --retrain
```

### 主要输出文件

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

### 对后续阶段的影响

阶段 6B 说明，在单条垂直入射反射率光谱输入下，简单增加 100 层膜的分段数会迅速触发中点收缩。由此可得出两点后续判断：

```text
1. 不应继续盲目做 segments=20、segments=50 或每层独立随机 100 输出版本。
2. 下一步应转向更贴近真实制备过程的 100 层制程误差模型，或者引入多观测输入提高反演信息量。
```

当前优先级是：先做单观测下的 100 层制程误差模型反演，再考虑多观测 PINN。

---
## Stage 7：100 层制程误差模型反演

### 阶段目标

阶段 7 将研究对象从“完全随机厚度”转向更贴近真实制备过程的制程误差反演。核心假设是：真实多层膜通常具有已知设计厚度，实际厚度围绕设计值产生材料沉积速率误差、线性漂移或分段工艺误差。

```text
已知 d_design + 制程误差参数 -> d_actual -> TMM 光谱 -> NN/PINN 反演误差参数
```

该阶段仍使用 100 层结构：

```text
Air / (SiO2 / TiO2)^50 / Si
```

### 低维制程误差结果

| task | 输出维度 | baseline MAE | NN MAE | PINN MAE | 主要结论 |
| --- | ---: | ---: | ---: | ---: | --- |
| material_scale | 2 | 6.17 | 0.81 | 0.88 | 整体沉积 scale 可高精度反演 |
| linear_drift | 4 | 6.47 | 1.06 | 1.45 | 线性漂移可反演，TiO2 参数更容易 |
| segmented_process_error, segments=2 | 4 | 3.13 | 0.91 | 1.01 | 明显有效 |
| segmented_process_error, segments=5 | 10 | 3.13 | 2.32 | 2.30 | 有限有效 |
| segmented_process_error, segments=10 | 20 | 3.12 | 2.64 | 2.61 | 弱有效但仍优于 baseline |

阶段 7 说明，100 层膜在“已知设计 + 少量或中等维制程误差参数”下可以有效反演；但输出维度继续增加时，相关系数和预测标准差比例会下降。

### design profile sweep

阶段 7D 将设计厚度 profile 从简单周期膜扩展到 `periodic`、`chirped` 和 `random_filter_like`。结果显示：周期和啁啾设计下低维制程误差较容易反演；复杂 `random_filter_like` 设计下，即使设计 profile 已知，单观测反演仍明显变难。

![阶段 7 design profile sweep MAE](../results/stage7_design_profile_process_error/design_profile_sweep_thickness_mae.png)

### random_filter_like alpha sweep

针对阶段 7D 中 `random_filter_like` 设计 profile 下 PINN 塌缩的问题，进一步做了 alpha sweep。结果如下：


| task | baseline MAE | NN MAE | 最佳 PINN alpha | 最佳 PINN MAE | 最佳 PINN corr | 最佳 PINN std ratio | 判断 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| material_scale | 3.04 | 1.85 | 1e-6 | 1.81 | 0.562 | 0.558 | 与 NN 接近，但高 alpha 易塌缩 |
| linear_drift | 3.44 | 2.46 | 0 | 2.46 | 0.421 | 0.408 | 不优于 NN |
| segmented_process_error | 3.08 | 2.88 | 0 | 2.94 | 0.155 | 0.167 | 不优于 NN |

![阶段 7 alpha sweep MAE](../results/stage7_random_filter_like_alpha_sweep/alpha_sweep_thickness_mae.png)
![阶段 7 alpha sweep correlation](../results/stage7_random_filter_like_alpha_sweep/alpha_sweep_corr.png)

### 阶段 7 结论

```text
1. 100 层膜不是完全不可反演，关键是参数化方式。
2. 已知设计 + 低维制程误差比每层完全独立随机更贴近真实制备。
3. material_scale 和 linear_drift 是当前最稳定的制程误差任务。
4. segmented_process_error 能反映工艺阶段变化，但输出维度增加后效果下降。
5. random_filter_like 复杂设计 profile 下单观测明显不够，PINN alpha sweep 不能稳定解决。
6. 后续应引入真正增加信息量的多角度/多偏振观测。
```

---
## Stage 8：20 层完全随机膜反演与网络结构诊断

阶段 8 回到师兄建议的路线：**先做 20 层完全随机膜，再考虑百层膜**。膜系结构为：

```text
Air / (SiO2 / TiO2)^10 / Si
```

与阶段 7 的“已知设计 profile + 制程误差”不同，阶段 8 中每一层厚度都是独立随机变量：

```text
d_i ~ Uniform(thickness_min, thickness_max), i = 1, ..., 20
```

该阶段的目标不是立即证明 100 层可行，而是重新界定“单观测光谱 + 20 个独立厚度输出”的可反演边界。

### 层数 sweep：8、12、16、20 层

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

### 厚度范围 sweep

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

### R/T/RT 输入诊断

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

### MLP 与 CNN 对比

在 20 层、`30-70 nm`、`T` 输入、100000 样本条件下，CNN 略优于 MLP：

| model | NN MAE | PINN MAE | NN corr | PINN corr | NN std ratio | PINN std ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mlp | 7.52 | 7.54 | 0.580 | 0.578 | 0.664 | 0.668 |
| cnn | 7.34 | 7.29 | 0.618 | 0.624 | 0.679 | 0.669 |


![阶段 8 model type sweep MAE](../results/stage8_model_type_sweep_20layers_30_70_T_100k/model_type_sweep_mae.png)

因此，阶段 8 后续主线暂时采用 `CNN + T` 或等价的单通道输入作为直接模型 baseline。

### Tandem / Hybrid Tandem 诊断

参考文献中的 tandem 思路后，阶段 8 实现了 direct、pure tandem 和 hybrid tandem 对比：

| training mode | MAE | relative to baseline | corr | std ratio | spectrum MSE | 判断 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| direct | 7.23 | 0.723 | 0.629 | 0.673 | 0.02414 | 直接监督 baseline |
| tandem | 9.97 | 0.997 | 0.368 | 0.642 | 0.003439 | 纯 tandem 光谱好但厚度几乎退化 |
| hybrid_tandem | 7.16 | 0.716 | 0.629 | 0.678 | 0.009091 | 厚度略优于 direct，光谱也更一致 |


![阶段 8 TNN sweep MAE](../results/stage8_tnn_sweep_20layers_30_70_T_100k/tnn_sweep_mae.png)
![阶段 8 TNN sweep spectrum MSE](../results/stage8_tnn_sweep_20layers_30_70_T_100k/tnn_sweep_spectrum_mse.png)

结论：pure tandem 可以显著降低光谱 MSE，但厚度 MAE 接近 midpoint baseline，说明它更容易找到“光谱上可行但厚度不真实”的解。hybrid tandem 同时保留厚度监督和光谱一致性，当前比 pure tandem 更合理。

### Hybrid beta sweep 与随机种子重复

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

### 阶段 8 当前结论

```text
1. 20 层完全随机膜在 30-70 nm 窄范围内不是完全不可学，模型明显优于 midpoint baseline。
2. 随层数或厚度范围增加，模型迅速向 baseline 接近，说明单条光谱的信息量有限。
3. 当前 T ≈ 1 - R，RT 不能作为独立透射观测解释。
4. CNN 比 MLP 略好，可以作为阶段 8 之后的主网络结构。
5. pure tandem 会优先追求光谱一致性，厚度可能退化；hybrid tandem 更合理。
6. beta=0.03 在单次 sweep 中厚度 MAE 最好，但 seed 重复显示稳定性仍不足。
7. 在 20 层完全随机膜还未稳定解决前，不应直接推进 100 层完全随机厚度反演。
8. 阶段 9 已进一步验证，多角度/多偏振观测确实能提供比单观测更强的反演约束。
```

---
## Stage 9：多角度 / 多偏振随机多层膜反演

### 实验动机

阶段 8 表明，20 层随机膜在 `30-70 nm` 窄范围内具有弱可反演性，但单条光谱输入仍存在明显中心收缩和多解性。`T/RT` 诊断进一步说明，当前实现中的 `T` 基本满足 `T ≈ 1 - R`，不能作为独立透射观测解释。CNN、tandem 和 hybrid tandem 能带来一定改善，但提升有限。

因此阶段 9 转向多角度、多偏振反射率输入，核心问题是：真正增加物理观测信息，是否比继续堆叠网络结构更有效。

### 多角度层数 sweep

| 层数 | single_0deg MAE | multi_angle_s MAE | multi_angle_sp MAE | 最优模式 |
|---:|---:|---:|---:|---|
| 8 | 3.50 | 7.49 | 3.13 | multi_angle_sp |
| 12 | 6.67 | 9.25 | 2.44 | multi_angle_sp |
| 16 | 7.86 | 7.16 | 6.56 | multi_angle_sp |
| 20 | 7.96 | 8.22 | 5.52 | multi_angle_sp |

`multi_angle_sp` 在所有层数下均取得最低 MAE，其中 12 层达到 `2.44 nm`，`corr=0.974`，`std_ratio=0.979`，是该 sweep 中最佳结果。这说明 s/p 双偏振多角度输入确实提供了单角度光谱没有的信息。

![阶段 9 多角度层数 sweep MAE](../results/stage8_multiangle_layer_sweep/multiangle_layer_sweep_mae.png)
![阶段 9 多角度层数 sweep correlation](../results/stage8_multiangle_layer_sweep/multiangle_layer_sweep_corr.png)
![阶段 9 多角度层数 sweep std ratio](../results/stage8_multiangle_layer_sweep/multiangle_layer_sweep_std_ratio.png)

### 角度组 sweep

| 角度组 | MAE / nm | relative MAE | corr | std_ratio | spectrum MSE |
|---|---:|---:|---:|---:|---:|
| 0 | 8.15 | 0.815 | 0.539 | 0.642 | 0.0320 |
| 0,30,45,60 | 6.73 | 0.672 | 0.796 | 0.823 | 0.0185 |
| 0,15,30,45,60,75 | 4.07 | 0.407 | 0.899 | 0.906 | 0.0111 |
| 0,10,20,30,40,50,60,70 | 4.42 | 0.442 | 0.893 | 0.889 | 0.00958 |

20 层随机膜中，`0,15,30,45,60,75` 六个角度的 s+p 输入取得最低厚度 MAE。`0,10,...,70` 八个角度虽然 spectrum MSE 更低，但厚度 MAE 反而略差，说明光谱拟合更好不必然对应真实厚度更准确，阶段 9 仍应以厚度 MAE、corr 和 std ratio 作为主要判断指标。

![阶段 9 角度组 sweep MAE](../results/stage8_angle_set_sweep_20layers_30_70_sp/angle_set_sweep_mae.png)
![阶段 9 角度组 sweep correlation](../results/stage8_angle_set_sweep_20layers_30_70_sp/angle_set_sweep_correlation.png)

### Seed sweep

| seed | MAE / nm | relative | corr | std_ratio | SiO2 MAE | TiO2 MAE |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4.42 | 0.442 | 0.893 | 0.873 | 5.12 | 3.72 |
| 1 | 4.99 | 0.499 | 0.863 | 0.859 | 5.93 | 4.06 |
| 2 | 5.23 | 0.522 | 0.863 | 0.857 | 5.65 | 4.80 |

平均结果为：

```text
MAE       = 4.88 ± 0.41 nm
corr      = 0.873 ± 0.017
std_ratio = 0.863 ± 0.009
relative  = 0.488 ± 0.041
```

`multi_angle_sp` 在不同随机种子下均明显优于 midpoint baseline，说明多角度/多偏振的提升不是偶然 seed 结果。

### Noise sweep

| 噪声水平 | single_0deg MAE | multi_angle_sp MAE | single_0deg corr | multi_angle_sp corr |
|---:|---:|---:|---:|---:|
| 0 | 8.24 | 3.96 | 0.577 | 0.902 |
| 0.005 | 10.04 | 4.15 | 0.429 | 0.893 |
| 0.01 | 11.51 | 4.40 | 0.312 | 0.881 |
| 0.03 | 13.94 | 5.87 | 0.183 | 0.801 |

`single_0deg` 在 `0.5%` 噪声下已基本退化到 baseline，`1%` 和 `3%` 噪声下明显差于 baseline；`multi_angle_sp` 在 `3%` 噪声下仍保持 `5.87 nm` MAE，说明多角度 s/p 输入显著提高噪声鲁棒性。

![阶段 9 噪声验证 MAE](../results/stage8_multiangle_validation_20layers_30_70_sp/multiangle_validation_noise_mae.png)
![阶段 9 噪声验证 correlation](../results/stage8_multiangle_validation_20layers_30_70_sp/multiangle_validation_noise_correlation.png)

### 阶段结论

阶段 9 的关键结论是：**多角度 s/p 输入是目前随机多层膜反演中最有效的改进**。相比单纯改网络结构，多角度观测带来了真正的信息增益，能够显著缓解中心收缩，并且在噪声条件下仍保持明显优势。

但该结论仍限定在 `20 层`、`30-70 nm` 随机膜任务下。20 层任务尚未完全解决，尤其 SiO2 层仍比 TiO2 层更难反演。后续可考虑：

```text
1. 用更少角度寻找低成本观测方案；
2. 向 40 层扩展；
3. 加入真实测量噪声和系统误差；
4. 结合正则化优化精修。
```

---
## Stage 10：多角度 PINN 权重、层数扩展与序列模型验证

### 实验目标

阶段 10 进一步聚焦课题核心：在已经获得多角度/多偏振信息增益后，判断物理一致性损失和序列网络能否稳定改善真实厚度恢复。

固定主线条件：

```text
random thickness error
thickness = 30-70 nm
input = multi_angle_sp
angles = 0,15,30,45,60,75
num_points = 512
num_samples = 100000
```

损失函数：

```text
L_total = L_thickness + beta * L_spectrum
```

### 20 层 PINN 权重 sweep

| beta | MAE / nm | corr | std ratio | spectrum MSE |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 4.460 | 0.890 | 0.888 | 0.01023 |
| 1e-4 | **3.657** | **0.917** | 0.901 | **0.00835** |
| 3e-4 | 4.159 | 0.899 | 0.883 | 0.00927 |
| 1e-3 | 4.071 | 0.912 | **0.904** | 0.00845 |
| 3e-3 | 4.627 | 0.874 | 0.886 | 0.01371 |
| 1e-2 | 4.017 | 0.904 | 0.889 | 0.00936 |

结论：20 层中 `beta=1e-4` 取得最低厚度 MAE。物理损失有效，但权重需要任务相关选择。

![阶段 10：20 层 beta sweep MAE](../results/stage9_multiangle_pinn_weight_sweep_20layers_30_70_sp/multiangle_pinn_weight_sweep_mae.png)
![阶段 10：20 层 beta sweep correlation](../results/stage9_multiangle_pinn_weight_sweep_20layers_30_70_sp/multiangle_pinn_weight_sweep_corr.png)

### 20→40 层扩展

| 层数 | beta | MAE / nm | relative | corr | std ratio | spectrum MSE |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 0 | 4.828 | 0.483 | 0.870 | 0.871 | 0.01338 |
| 20 | 1e-4 | **3.554** | **0.355** | **0.920** | **0.911** | **0.00839** |
| 40 | 0 | 9.637 | 0.965 | 0.429 | 0.628 | 0.05413 |
| 40 | 1e-4 | **7.612** | **0.762** | **0.579** | 0.618 | **0.03609** |

物理损失在 40 层中仍有作用，但整体结果明显退化，表明输出维度增加后反演进入边界有效状态。

![阶段 10：20/40 层扩展 MAE](../results/stage10_multiangle_pinn_layer_extension_30_70_100k/multiangle_pinn_layer_extension_mae.png)
![阶段 10：20/40 层扩展 correlation](../results/stage10_multiangle_pinn_layer_extension_30_70_100k/multiangle_pinn_layer_extension_corr.png)
![阶段 10：20/40 层材料 MAE](../results/stage10_multiangle_pinn_layer_extension_30_70_100k/multiangle_pinn_layer_extension_material_mae.png)

### 40 层独立 beta sweep

| beta | MAE / nm | relative | corr | std ratio | spectrum MSE |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 9.257 | 0.927 | 0.450 | **0.668** | 0.05451 |
| 1e-5 | 8.285 | 0.829 | 0.517 | 0.628 | 0.04746 |
| 3e-5 | 8.108 | 0.812 | 0.516 | 0.579 | 0.05206 |
| 1e-4 | 8.623 | 0.863 | 0.467 | 0.551 | 0.05431 |
| 3e-4 | 8.406 | 0.842 | 0.527 | 0.616 | 0.04671 |
| 1e-3 | **7.435** | **0.744** | **0.594** | 0.605 | **0.03939** |
| 3e-3 | 7.485 | 0.749 | 0.582 | 0.599 | 0.04108 |

40 层最优权重移动到 `1e-3`。该结果说明最佳物理损失权重依赖于层数和任务复杂度。

### 模型结构对比

| 模型 | MAE / nm | relative | corr | std ratio | spectrum MSE | 参数量 | 训练时间 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CNN | 8.670 | 0.868 | 0.495 | **0.638** | 0.04792 | 671272 | 220 s |
| LSTM | **7.352** | **0.736** | **0.596** | 0.570 | **0.03897** | 275368 | 1046 s |
| CNN-LSTM | 8.267 | 0.828 | 0.489 | 0.479 | 0.05164 | 462888 | 1089 s |

单次对比中 LSTM 最佳，CNN-LSTM 没有自动取得优势。参考论文中的序列建模思想可借鉴，但不能直接照搬其结构结论。

![阶段 10：模型结构 MAE](../results/stage10_model_structure_comparison_40layers_30_70_sp/model_structure_comparison_mae.png)
![阶段 10：模型结构 correlation](../results/stage10_model_structure_comparison_40layers_30_70_sp/model_structure_comparison_corr.png)
![阶段 10：模型结构 spectrum MSE](../results/stage10_model_structure_comparison_40layers_30_70_sp/model_structure_comparison_spectrum_mse.png)

### CNN/LSTM 多 seed 验证

| 模型 | MAE / nm | relative | corr | std ratio | spectrum MSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| CNN | 7.582 ± 0.095 | 0.758 ± 0.010 | 0.577 ± 0.008 | **0.607 ± 0.016** | **0.03793 ± 0.00120** |
| LSTM | **7.396 ± 0.116** | **0.740 ± 0.012** | **0.594 ± 0.013** | 0.573 ± 0.010 | 0.03937 ± 0.00220 |

逐 seed MAE：

| seed | CNN | LSTM |
| ---: | ---: | ---: |
| 0 | 7.585 | 7.525 |
| 1 | 7.676 | 7.362 |
| 2 | 7.486 | 7.301 |

LSTM 在三个 seed 下均略优于 CNN，平均改善约 `2.5%`。但 LSTM 训练时间约为 CNN 的 `5.5` 倍，且 std ratio 更低，说明中心收缩更明显。

![阶段 10：多 seed MAE](../results/stage10_model_seed_validation_40layers_30_70_sp/model_seed_validation_mae_mean_std.png)
![阶段 10：多 seed correlation](../results/stage10_model_seed_validation_40layers_30_70_sp/model_seed_validation_corr_mean_std.png)
![阶段 10：逐 seed MAE](../results/stage10_model_seed_validation_40layers_30_70_sp/model_seed_validation_per_seed_mae.png)

### 阶段结论

```text
1. 20 层 multi_angle_sp + beta=1e-4 是当前最成熟的随机厚度反演配置。
2. 40 层需要更大的物理损失权重，当前较优 beta=1e-3。
3. 40 层仍优于 baseline，但已进入边界有效状态。
4. LSTM 多 seed 稳定略优于 CNN，说明长程波长序列特征具有价值。
5. CNN-LSTM 没有取得额外收益，复杂网络不能替代观测信息和合理物理约束。
6. spectrum MSE、MAE、corr 和 std ratio 必须联合评价。
```

---
## Stage 11：20 层主结果完整套件（已完成）

### 研究目的与实验协议

阶段 11 的目标是将 20 层随机厚度任务整理为可复现、可写入论文的正式 benchmark，并解决此前单次最优结果与多 seed 稳定性不足的问题。

固定实验条件：

```text
Air / (SiO2 / TiO2)^10 / Si
d_i ~ Uniform(30,70) nm
input_mode = multi_angle_sp
angles = 0,15,30,45,60,75
num_channels = 11
num_points = 512
num_samples = 100000
```

CNN 的 beta 使用 selection seeds=`42,43,44` 的平均 validation MAE 选择；evaluation seeds=`0,1,2` 不参与超参数选择。若候选 beta 的平均 MAE 差值小于 `0.05 nm`，优先选择较小 beta。

### CNN beta 多 selection-seed 结果

| beta | val MAE mean / nm | val MAE std / nm | val corr mean | val std ratio mean | val spectrum MSE |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 4.452 | 0.616 | 0.880 | **0.900** | 0.01284 |
| **1e-4** | **4.335** | 0.517 | 0.893 | 0.886 | 0.01195 |
| 3e-4 | 4.529 | 0.499 | 0.891 | 0.890 | 0.01140 |
| 1e-3 | 4.410 | **0.303** | **0.893** | 0.896 | **0.01109** |

最终选择：

```text
CNN beta = 1e-4
selection_source = multi_seed_validation
selected_from_test = False
```

不同 selection seed 的单独最优 beta 不一致，说明权重对数据划分敏感；使用多个 selection seed 可以降低单 seed 偶然性的影响。

![阶段 11：CNN beta 多 seed 平均 validation MAE](../results/stage11_20layer_main_suite_30_70_sp/phase_a_cnn_beta_multiseed/cnn_beta_multiseed_val_mae.png)
![阶段 11：CNN beta 逐 seed validation MAE](../results/stage11_20layer_main_suite_30_70_sp/phase_a_cnn_beta_multiseed/cnn_beta_multiseed_per_seed_mae.png)

### 正式核心 benchmark

在独立 evaluation seeds=`0,1,2` 上得到：

| 配置 | MAE / nm | corr | std ratio | spectrum MSE |
| --- | ---: | ---: | ---: | ---: |
| **CNN + beta=1e-4** | **4.849 ± 0.370** | **0.869 ± 0.020** | **0.890 ± 0.019** | 0.01312 ± 0.00151 |
| CNN + beta=0 | 5.053 ± 1.735 | 0.857 ± 0.077 | 0.873 ± 0.045 | 0.01377 ± 0.00630 |
| LSTM + beta=0 | 4.998 ± 1.271 | 0.830 ± 0.084 | 0.796 ± 0.100 | **0.00978 ± 0.00607** |
| LSTM + beta=1e-4 | 6.709 ± 2.211 | 0.647 ± 0.233 | 0.615 ± 0.243 | 0.02418 ± 0.01969 |

最终正式配置：

```text
CNN + multi_angle_sp + hybrid tandem/PINN
beta = 1e-4
MAE = 4.849 ± 0.370 nm
corr = 0.869 ± 0.020
std ratio = 0.890 ± 0.019
```

相对于约 10 nm 的 midpoint baseline，平均误差降低约 `51.5%`。历史单次结果约 `3.55-3.66 nm` 只作为单次最优现象保留，不能替代正式多 seed 均值。

![阶段 11：核心 benchmark MAE](../results/stage11_20layer_main_suite_30_70_sp/phase_c_core_benchmark/core_benchmark_mae_mean_std.png)
![阶段 11：物理损失消融](../results/stage11_20layer_main_suite_30_70_sp/phase_c_core_benchmark/physics_loss_ablation_mae.png)

### 物理损失的作用

CNN 中加入 `beta=1e-4` 后：

```text
平均 MAE：5.053 -> 4.849 nm
平均改善：约 4.0%
MAE 标准差：1.735 -> 0.370 nm
波动降低：约 78.7%
```

逐 seed 对比：

| seed | CNN beta=0 | CNN beta=1e-4 | 更优配置 |
| ---: | ---: | ---: | --- |
| 0 | **4.277** | 4.483 | beta=0 |
| 1 | **3.842** | 5.223 | beta=0 |
| 2 | 7.041 | **4.843** | beta=1e-4 |

因此不能写成“PINN 在每个 seed 中都更准确”。更合适的结论是：

```text
适度光谱一致性约束降低了平均误差，并显著降低跨 seed 波动；
它主要避免不利初始化导致的明显退化，而不是保证每次训练都获益。
```

### 噪声鲁棒性

| 测试噪声 | CNN best MAE / nm | corr | std ratio |
| ---: | ---: | ---: | ---: |
| 0 | 4.849 ± 0.370 | 0.869 | 0.890 |
| 0.005 | 4.943 ± 0.410 | 0.866 | 0.889 |
| 0.010 | 5.130 ± 0.436 | 0.856 | 0.886 |
| 0.030 | 6.336 ± 0.357 | 0.783 | 0.870 |

在 3% 高斯噪声下，MAE 仍低于 midpoint baseline 约 `36.6%`。

![阶段 11：噪声鲁棒性](../results/stage11_20layer_main_suite_30_70_sp/phase_d_noise_robustness/noise_robustness_mae.png)

### 分材料与逐层分析

正式最佳配置：

```text
SiO2 MAE = 5.692 ± 0.454 nm
TiO2 MAE = 4.007 ± 0.286 nm
```

SiO2 层仍是总体误差的主要来源。逐层 MAE 呈明显奇偶交替；TiO2 偶数层通常更容易恢复。预测分布覆盖了主要厚度范围，但 30 nm 和 70 nm 附近仍存在边界收缩。

![阶段 11：最佳单次运行逐层 MAE](../results/stage11_20layer_main_suite_30_70_sp/best_run/per_layer_mae.png)

### 模型结构结论

20 层中，CNN 的平均 MAE 略低于 LSTM beta=0，并且：

```text
CNN corr 更高
CNN std ratio 更接近 1
CNN 跨 seed 波动更小
CNN 训练时间约为 LSTM 的 1/7
```

因此 20 层主模型确定为 CNN。40 层中 LSTM 的有限优势仍作为复杂度依赖性结果保留，但不能推广到 20 层。

### 阶段结论

```text
1. Stage 11 已完成，20 层主 benchmark 可以封版。
2. CNN beta=1e-4 由多 selection-seed validation 选择，不依赖 evaluation test。
3. 正式平均 MAE 为 4.849 ± 0.370 nm，相对于 baseline 降低约 51.5%。
4. 物理损失的主要贡献是降低跨 seed 波动。
5. 20 层中 CNN 综合优于 LSTM；LSTM-PINN 存在明显不稳定性。
6. 3% 噪声下仍保持有效反演。
7. SiO2、边界厚度和多解性是下一阶段重点。
```

详细报告：

[Stage 11 完整报告](../results/stage11_20layer_main_suite_30_70_sp/stage11_20layer_main_suite_report.md)

---

## Stage 12：多角度模型集成与可微TMM精修

### 目的

在Stage 11固定的多角度s/p CNN-PINN checkpoints基础上，判断：

1. 多模型集成能否降低随机训练波动；
2. 可微TMM局部精修能否进一步降低膜厚误差；
3. 光谱拟合改善是否能转化为真实厚度改善。

### 集成结果

共享外部数据集上：

| 模型 | MAE / nm |
| --- | ---: |
| seed0 | 4.487 |
| seed1 | 5.205 |
| seed2 | 4.840 |
| mean ensemble | 4.155 |
| median ensemble | 4.252 |
| validation-weighted ensemble | **4.138** |

加权集成权重约为：

```text
seed0: 0.3589
seed1: 0.3091
seed2: 0.3320
```

加权与简单均值只差约0.017 nm，说明主要收益来自模型集成本身，而不是复杂加权。

### 有约束可微TMM精修

固定：

```text
lambda_prior = 0.003
max_delta = 6 nm
steps = 100
learning_rate = 0.02
```

2000个测试样品：

```text
before: 4.131 nm
after:  3.771 nm
improvement: 0.360 nm / 8.72%
spectrum MSE: 0.008052 -> 0.000670
```

三个独立外部数据seed共15000个样品：

```text
before: 4.1466 ± 0.0114 nm
after:  3.7943 ± 0.0118 nm
improvement: 0.3524 nm / 8.50%
improved sample ratio: 92.30%
```

### 结论

光谱MSE下降约91%，厚度MAE只改善约8.5%。说明可微TMM能高效找到光谱匹配解，但光谱最优不等于真实逐层膜厚最优。Stage 12作为增强观测下的性能上限和多解性证据，不属于当前单光谱直接部署主线。

---
## Stage 13–20 口径说明

> Stage 13–19 是在早期 `30–70 nm`、主要 256 点条件下开展的单光谱方法开发；Stage 20 是宽范围边界研究。这些阶段仍保留重要的方法消融、外部验证和稳定性证据，但在读取总课题实施方案后，不再将其写成最终课题指标。最终 `<50 nm` 口径从 Stage 21 的 `[10,50) nm` formal alignment 起计算。

## Stage 13：严格单光谱20层基线与物理损失

### 任务

```text
Air / (SiO2 / TiO2)^10 / Si
20层独立Uniform(30,70) nm
单条法向反射强度光谱
400-900 nm
256 points
```

### 正向模型审计

独立NumPy complex128 TMM与PyTorch可微TMM：

```text
max error = 9.214851e-15
mean error = 2.669746e-16
independent_paths = True
```

有限差分梯度检查通过。

### Beta强度研究

配置：

```text
15000 samples
15 epochs
selection seeds = 42,43,44
evaluation seeds = 0,1
beta = 0,1e-3,3e-3,1e-2,3e-2,1e-1
```

selection中 `beta=1e-3` 的平均validation MAE只比beta0改善约0.014 nm，小于0.05 nm tie threshold，因此正式选择beta0。evaluation中：

```text
beta0:    7.9040 ± 0.0307 nm
beta1e-3: 7.9203 ± 0.1344 nm
```

即使beta提高到0.1、物理梯度占比约8.8%，光谱误差明显降低，也没有稳定厚度收益。结论不是“beta太小”，而是原始光谱一致性与逐层真实厚度并不完全对齐。

### 多尺度物理损失快速研究

在5000样品、8 epochs、单seed条件下：

```text
NN test MAE:          8.7610 nm
MSE:                  8.6416 nm
MSE+D1:               8.6409 nm
Multiscale:           8.6353 nm
Combined:             8.7413 nm
```

三种非combined物理损失均显示小幅正向趋势；combined存在冗余或梯度冲突。由于仅为单seed快速实验，需Stage 18正式多seed确认。

### 可辨识性诊断

Jacobian样品中：

```text
threshold rank ≈ 14-15 / 20
entropy rank ≈ 5.3-6.5
condition number ≈ 5.5e4-2.5e5
```

存在较弱奇异方向，较大的膜厚变化可能只产生很小的光谱变化。

---
## Stage 14：PINN引导TFNN局部精修

### 方法比较

在同一单光谱外部集上：

| 方法 | MAE / nm | Spectrum MSE |
| --- | ---: | ---: |
| midpoint | 10.047 | 0.07190 |
| CNN-NN | 8.723 | 0.03235 |
| CNN-PINN | 8.529 | 0.02789 |
| midpoint TFNN | 10.040 | 0.00501 |
| random3 TFNN | 12.228 | 0.00578 |
| NN+TFNN | 8.641 | 0.01195 |
| PINN+TFNN | **8.446** | 0.01028 |

PINN相对NN改善约0.194 nm。TFNN对NN和PINN初值均只改善约0.083 nm。

### 多初值诊断

50个样品中，多初值优化后的候选厚度差异明显；“最佳光谱候选同时为最佳厚度候选”的比例只有约38%。每个样品的光谱改善与厚度改善相关性接近0。

### 结论

PINN是主要收益来源，TFNN只适合作为有限局部精修和等效解诊断。不能以低光谱误差证明真实膜厚正确。

---
## Stage 15：多候选PINN

### 目的

普通单输出网络在多峰条件分布下可能学习均值或中位数。Stage 15让网络输出K组候选和confidence，测试候选集合能否覆盖更接近真实膜厚的解。

### 结果

| 方法 | MAE / nm |
| --- | ---: |
| single PINN | 8.5291 |
| K=4 top1 confidence | 9.2520 |
| K=4 combined | 9.2762 |
| K=4 oracle | 7.9568 |
| K=8 top1 confidence | 9.5994 |
| K=8 combined | 9.5427 |
| K=8 oracle | **7.8017** |

K=8中74.63%的样品至少有一个候选优于single PINN，但可部署选择全部明显差于single PINN。

### 候选状态

- K=4/K=8均未发生候选塌缩；
- 没有闲置head；
- 增加K改善Oracle，却扩大了Oracle与部署选择之间的差距；
- TFNN不能解决候选身份选择。

### 结论

多候选能够缓解部分平均化，但单光谱无法可靠判断哪个候选接近真实厚度。Stage 15属于“候选存在、选择失败”的情况B。

---
## Stage 16：物理信息候选排序器

### 方法

冻结Stage 15 K=4候选模型和单输出PINN，构建：

1. scalar set ranker；
2. physics residual ranker。

输入候选几何、confidence、光谱残差、多尺度特征和TMM局部梯度。

### 外部结果

| 方法 | MAE / nm |
| --- | ---: |
| single PINN | 8.5773 |
| Stage 15 combined | 9.2404 |
| scalar ranker ensemble | 9.1350 |
| physics ranker ensemble | **9.1246** |
| oracle | 7.9999 |

最佳ranker：

```text
oracle-head accuracy = 36.6%
top-2 coverage = 61.2%
```

虽然高于K=4随机选择的25%和50%，但仍明显低于可靠部署要求。

### 结论

完整有符号残差、候选几何和TMM梯度只提供弱候选身份信息。当前瓶颈更接近单光谱可辨识性，而不是简单排序器能力不足。

---
## Stage 17：波数域、双分支和层查询结构

### 外部结果

| 模型 | MAE / nm | Corr | Std ratio |
| --- | ---: | ---: | ---: |
| baseline_raw | **8.5486** | 0.448 | 0.501 |
| wavenumber_only | 8.6943 | 0.437 | 0.478 |
| dual_raw_wavenumber | 8.5588 | **0.459** | 0.490 |
| dual_layer_query_nn | 9.5827 | 0.255 | 0.208 |
| dual_layer_query_pinn | 9.7146 | 0.214 | 0.269 |

### 结论

- 单独波数域稳定劣于原始波长域；
- 双分支与基线统计上基本持平，只重新分配逐层误差；
- 轻量layer-query容量不足并发生严重中心收缩；
- 不继续更换网络，固定Stage13CNN作为主骨干。

---
## Stage 18：单光谱NN/PINN正式多seed比较

### 实验设计

```text
15000 samples
15 epochs
model seeds = 0,1,2
same Stage13CNN
same data / split / initialization / batch order
methods = NN, MSE, MSE+D1, Multiscale
```

### 外部结果

| 方法 | MAE / nm | Corr | Std ratio | Spectrum MSE |
| --- | ---: | ---: | ---: | ---: |
| CNN-NN | 7.986 ± 0.214 | 0.533 | 0.572 | 0.02951 |
| PINN-MSE | 7.959 ± 0.082 | 0.547 | 0.560 | 0.02933 |
| PINN-MSE+D1 | 7.913 ± 0.134 | **0.549** | 0.567 | 0.02828 |
| PINN-Multiscale | **7.887 ± 0.069** | 0.548 | 0.560 | **0.02810** |

### 结论

Multiscale取得最低单模型平均MAE和最小seed波动，改善18/20层。MSE+D1的ensemble配对CI不跨0，提供幅度较小但较稳定的逐样品改善证据。结果归类为情况B：物理约束主要改善稳定性和物理一致性，厚度收益有限。

---
## Stage 19：固定checkpoint独立外部与噪声验证

### 设计

冻结Stage 18全部12个checkpoint：

```text
eval()
requires_grad = False
no retraining
```

新外部数据：

```text
dataset seeds = 1812,1813,1814
5000 samples each
total = 15000
```

### Clean结果

| 数据seed | CNN-NN | MSE | MSE+D1 | Multiscale |
| ---: | ---: | ---: | ---: | ---: |
| 1812 | 8.047 | 8.006 | 7.962 | **7.949** |
| 1813 | 8.008 | 7.960 | 7.927 | **7.907** |
| 1814 | 8.033 | 7.990 | 7.958 | **7.938** |

Pooled：

| 方法 | MAE / nm | Model-seed std / nm | Dataset-seed std / nm |
| --- | ---: | ---: | ---: |
| CNN-NN | 8.029 | 0.215 | 0.020 |
| MSE | 7.985 | 0.079 | 0.023 |
| MSE+D1 | 7.949 | 0.128 | 0.020 |
| Multiscale | **7.931** | **0.072** | 0.022 |

Pooled ensemble bootstrap：

```text
MSE+D1 - NN: [-0.0526, -0.0348] nm
Multiscale - NN: [-0.0278, -0.0107] nm
```

### 噪声结果

| Noise std | CNN-NN | Multiscale |
| ---: | ---: | ---: |
| 0 | 8.029 | **7.931** |
| 0.005 | 9.438 | **8.884** |
| 0.01 | 10.603 | **10.184** |
| 0.03 | 12.362 | **12.043** |

Multiscale改善17/20层；但约22.02%的样品出现光谱改善而厚度恶化。

### 最终方法选择

```text
主方法：CNN-PINN-Multiscale
关键消融：PINN-MSE+D1
基础消融：PINN-MSE
数据驱动基线：CNN-NN
```

Multiscale用于最终单网络部署；ensemble只用于统计分析。

---
## Stage 20：宽膜厚范围和可辨识性边界

### 目的

检验膜厚增大、条纹增多后，逐层膜厚是否更容易反演。

固定20层，比较：

```text
30-70 nm
50-150 nm
50-300 nm
50-500 nm
```

### 光谱采样

50-500 nm下，以4096点为参考：

- 256/512点未达到预设采样阈值；
- 1024点为最低满足平均RMSE、极值保留和窄峰遗漏率阈值的分辨率；
- 1024点仍可能在少数窄峰处存在较大局部误差，不能称为完全无采样误差。

### 范围扫描

| 范围 | NN normalized MAE | PINN normalized MAE |
| --- | ---: | ---: |
| 30-70 | 0.1915 | **0.1911** |
| 50-150 | 0.2206 | **0.2203** |
| 50-300 | **0.2326** | 0.2329 |
| 50-500 | **0.2379** | 0.2381 |

中点基线统一为0.25。随着范围扩大，corr和std ratio下降，结果逐渐接近中点策略。

### 50-500数据规模

100k训练样品：

```text
NN normalized MAE = 0.2305 ± 0.0006
PINN normalized MAE = 0.2301 ± 0.0008
```

绝对MAE约103-104 nm。数据规模从30k增加到100k有效，但PINN相对NN只改善约0.00039 normalized MAE。数据量作用远大于当前物理损失作用。

### 可辨识性现象

- 光谱最近邻的厚度差随范围显著增大；
- 50-500 nm最近光谱邻居平均厚度差约150 nm，接近随机膜厚组合的理论平均差；
- 光谱距离与膜厚距离相关性接近0；
- 宽范围局部Jacobian可能更接近满秩，但全局逆映射仍更困难，说明局部可辨识性与全局分支歧义必须区分。

### 已知实现问题

1. 当前课程学习checkpoint在窄范围阶段参与全局best竞争，导致最终加载早期窄范围模型；课程学习“失败”结论无效，需要修复后重跑。
2. Jacobian自动汇总按 `lower` 分组，混合了多个 `lower=50` 的范围；正式结果需按 `(lower, upper)` 从原始CSV重新汇总。
3. 上述问题不影响采样结论、范围退化趋势、30k/100k直接训练结果和宽范围作为边界任务的总体判断。

### 结论

50-500 nm 不是提高单光谱 20 层反演精度的高概率路线。更多条纹提高局部灵敏度，但同时增加相位级次和全局分支复杂度。

该阶段当时给出的“30-70 nm 作为主任务”只代表早期内部 benchmark 选择。结合总课题“单层膜厚小于 0.05 μm”的指标后，最终文档口径调整为：

```text
当前课题对齐主任务：[10,50) nm
历史方法开发任务：30-70 nm
宽范围边界任务：50-500 nm
```

---
## Stage 21–31：课题对齐主任务与单光谱可辨识性诊断

### 任务定义

本阶段继续研究单条法向反射率光谱到 `Air/(SiO2/TiO2)^10/Si` 20层独立膜厚的直接反演。每层厚度独立采样于 `[10,50)` nm，波长范围为400–900 nm，输入只有反射率 `R(lambda)` 和归一化波长，输出为20层绝对膜厚。不得将网络复杂度、采样点增加、cINN候选或TFNN优化解释为消除了物理多解。

### 实现与验证状态

新增脚本：`src/stage23_from_scratch.py`。

已完成的 Phase 0 smoke test：

- 1024点 PyTorch 可微 TMM 前向输出有限；
- 厚度对反射光谱的 autograd 梯度有限；
- 最小 cINN 的 forward/inverse round-trip 误差检查通过；
- cINN log-determinant 有限性检查通过；
- TFNN 将20层膜厚作为可训练变量运行3步，边界参数化有效；
- `run_state.json`、`heartbeat.json`、`failure_log.jsonl` 和 Git 快照已写入结果目录。

### 当前限制

Stage23 正式 CNN 结果、Stage23B 1024/2048 诊断、Stage24 cINN、Stage25 TFNN 多起点、Stage26–29 候选选择与多解汇总均已完成。`results/stage23_from_scratch_v1/phase_final/` 中的 partial 文件仍只表示未完成阶段，不得作为完整正式结果引用。后续实现必须继续使用验证集选择 checkpoint，external 数据不得参与调参，并应保留 smoke test 和阶段级 resume 记录。

以下按阶段记录主要诊断结论。

### Stage 21：`[10,50) nm` 课题正式对齐 benchmark

Stage21 根据总课题单层膜厚 `<0.05 μm` 的指标，对 `[10,50)` nm 单光谱任务进行 formal alignment，结果目录为 `results/stage21_sub50nm_alignment_formal_v1/`。checkpoint 按 validation MAE 选择，external 数据不参与选择。最佳 clean MAE 约 `7.99 nm`，正式决策为继续作为有界 benchmark，同时报告输出收缩和单光谱可辨识性限制。

### Stage 22：6/10/20层快速趋势

Stage22 结果目录为 `results/stage22_layer_count_quick_v1/`，在相同 CNN/PINN 设置下比较6、10和20层。quick external CNN MAE 约为 `4.73/6.51/8.69 nm`，总厚度 MAE 约为 `7.70/10.39/16.31 nm`。该结果首先显示层数增加后的性能退化；Stage31 再通过直接 TMM Jacobian 和多起点优化提供物理诊断。

### Stage 23A：local_A / local_B

local_A 使用共享编码器和分层输出，local_B 使用完全独立的局部分支。两者均为1024点、20层独立膜厚任务。当前可用 formal external 结果为：local_A 最好 MAE 约 `8.35 nm`，local_B formal seed0 约 `8.86 nm`。差异较小，且 seed、训练完整度和 checkpoint 条件必须在最终表格中明确，因此不能据此断言共享编码器一定优于独立 CNN，也不能把层间负迁移认定为唯一瓶颈。

### Stage 23B：采样点信息诊断

脚本：`src/stage23B_resolution_diagnosis.py`；结果：`results/stage23B_resolution_diagnosis_v1/`。

本实验不训练网络，直接在256/512/1024/2048点波长网格上计算 TMM Jacobian 奇异值、熵有效秩、条件数、列相关性、局部扰动敏感度和近似碰撞。1024点到2048点的直接光谱与线性插值光谱 clean RMSE 约 `1.59e-4`。1024与2048的熵有效秩分别约 `6.742` 和 `6.839`，条件数分别约 `5.58e5` 和 `2.78e5`，没有形成足够稳定的额外信息证据。结论是不单独启动2048点大型 CNN。

### Stage 24：cINN 候选分布

脚本：`src/stage24_cinn_multisolution_diagnosis.py`；结果：`results/stage24_cinn_multisolution_v1/`。

确定性 CNN baseline MAE 约 `8.35 nm`，cINN posterior mean 约 `8.72 nm`，best-of-64 Oracle 约 `7.02 nm`，spectrum-selected 约 `11.32 nm`。候选平均5–95%覆盖率约 `0.873`，塌缩比例为0。该结果支持 cINN 表示候选多样性，但也明确显示单光谱残差不是可靠的候选选择器；Oracle 不得写成可部署性能。

### Stage 25：TFNN 多起点

脚本：`src/stage25_tfnn_multistart_diagnosis.py`；结果：`results/stage25_tfnn_multistart_v1/`。

32个 external 样品、约9类初值、每类最多100步的物理优化中，平均 spectrum MSE 从 `0.0446` 降至 `0.00157`，但平均厚度 MAE 为 `11.12 nm`。发现40个“厚度 L1 差异大于20 nm且光谱 MSE 差异小于1e-5”的近等谱 pair，最大同样品厚度 L1 差异约 `418.5 nm`。TFNN 只使用光谱 MSE 作为优化目标；真实厚度仅用于事后诊断。因此结论是支持弱可辨识性或近似等效解，而不是严格全局多解证明。

### Stage 26–29：选择、校准与多解报告

候选池约2368个。held-out 上 spectrum-only MAE 约 `10.22 nm`，线性可观测分数校准约 `9.95 nm`；保守 CNN-anchor 切换约 `8.63 nm`，仍未稳定超过确定性 CNN 约 `8.53 nm`。候选选择只能缓解而不能解决光谱残差与厚度误差不一致。

Stage29 输出最多5个厚度解簇，平均层级不确定性宽度约 `25.1 nm`，Oracle 解被候选簇代表的比例约 `78.1%`。在没有额外观测约束时，最终系统应允许输出多个候选和不确定性，不应把最低光谱残差伪装成唯一真实膜厚。

### Stage 30：固定二元排列

脚本：`src/stage30_structure_identifiability_diagnosis.py`；结果：`results/stage30_structure_identifiability_v1/`。

材料目录只有 SiO2、TiO2，因此只比较 AB 周期、AABB 超胞、单缺陷和等配比非周期排列。AB 的熵有效秩约 `6.856`、条件数约 `2.72e5`；AABB、单缺陷和非周期结构条件数约为 `3.63e7`、`3.45e7` 和 `4.58e7`。在当前固定结构和单光谱条件下，打破排列周期没有显示稳定改善，AB 仍作为后续趋势实验的基准结构。

### Stage 31：6/10/20层趋势

脚本：`src/stage31_layer_count_identifiability_trend.py`；结果：`results/stage31_layer_count_identifiability_v1/`。

固定AB结构和1024点波长，6/10/20层的相对熵有效秩为 `0.476/0.414/0.346`，条件数为 `7.36e2/1.64e4/2.27e5`，多起点诊断 MAE 为 `9.36/11.67/13.74 nm`。条件数单调恶化、相对单位参数信息单调下降，支持层数增加导致局部反演病态性增强。平均 Jacobian 列相关性未单调增加，因此不能把“相关性增强”作为本实验的必然结论。

### Stage 32：conformal 多候选覆盖率

脚本：`src/stage32_conformal_multisolution_coverage.py`；结果：`results/stage32_conformal_multisolution_coverage_v1/`。

本阶段把候选预测转换为可部署的集合/区间输出，并在独立 external 样品上检查覆盖率。以 `K=16` 为例，candidate-ball 在目标覆盖率 `0.80/0.90/0.95` 下的实测覆盖率约为 `0.803/0.900/0.961`，平均集合宽度约为 `18.72/20.06/21.41 nm`。若要求所有层同时落入同一集合，平均宽度扩大到约 `49.92/53.10/55.58 nm`。这说明覆盖率可以校准，但较高的可靠性需要付出较宽的不确定性范围；它是风险控制输出，不是唯一膜厚恢复。

### Stage 33：单光谱歧义审计

脚本：`src/stage33_single_spectrum_ambiguity_audit.py`；结果：`results/stage33_ambiguity_audit/`。

该阶段在单光谱约束下对候选池进行样本级歧义审计，并把 candidate oracle、posterior median 和中点代理放在同一口径比较。aggregate 结果中，candidate oracle MAE 约 `7.49 nm`，posterior median MAE 约 `9.49 nm`，中点代理约 `10.19 nm`。oracle 与可部署汇总之间的差距表明，候选“包含正确解”不等于可以从光谱中可靠选出正确解。审计还将歧义程度与 Jacobian 条件数、有效秩等局部指标关联；这些是支持弱可辨识性的证据，不应解释为严格全局多解或严格 Bayes 风险下界。

### Stage 34：信息波长选择

脚本：`src/stage34_informative_wavelength_selection.py`；结果：`results/stage34_wavelength_selection/`。

本阶段比较均匀采样、敏感度/多样性采样和 D-optimal 采样，预算为128/256/512/1024点。使用 nearest-library 作为快速诊断代理，而非重新训练正式 CNN；因此结果用于判断采样信息趋势，不能直接替代网络 benchmark。代理 MAE 大致为 `12.29–12.56 nm`，各预算下 D-optimal 没有稳定优于均匀采样，敏感度/多样性方法也只在个别预算略有差异。结论是：当前证据不支持仅靠“更聪明的波长子采样”解决主要多解问题，也不支持仅凭该代理结果启动2048点大型 CNN。

### Stage 32–34 的统一判断

Stage32 解决“如何诚实地输出不确定性”，Stage33 定量审计“为什么单光谱难以选择候选”，Stage34 检查“增加或重排波长采样是否提供新信息”。三阶段共同支持当前主线：在固定结构、单法向反射强度光谱和20个独立膜厚的条件下，应优先输出候选集合、覆盖率和风险提示；继续无边界增大 CNN、cINN 或输入采样点数，尚无充分证据能保证唯一且准确的逐层恢复。

### Stage 35：layer-token 逐层结构化 PINN（代码、smoke 和 quick 已完成）

脚本：`src/stage35_layer_token_iterative_pinn.py`；结果：`results/stage35_layer_token_iterative_pinn_smoke_v2/`、`results/stage35_layer_token_iterative_pinn_quick/`。

Stage34 没有提供稳定优于均匀采样的三 seed 神经网络结果，只有 nearest-library 诊断代理，因此本阶段固定使用400–900 nm的1024点均匀波长网格。模型以完整光谱序列为 key/value，以带层号和材料嵌入的20个 token 为 query；token经 cross-attention 和可选 self-attention 交换信息。可微 TMM 残差修正模块在各迭代轮共享权重，且每轮修正受 `tanh` 限制。

CPU smoke 已验证输入、20层 token、TMM 重构、1轮修正反传、attention、CSV 和图片输出。单 seed quick 仅使用2000个训练样品和3 epoch，最佳 `corr1` 的 external MAE 为 `9.676 nm`，3轮修正更耗时且没有改善 MAE。该预算远低于正式训练，不能据此判定结构无效；同时它也没有提供启动昂贵3-seed formal的正面证据。正式结论待定。

### Stage 36：Jacobian 可辨识性辅助训练（代码与 smoke 已完成）

脚本：`src/stage36_identifiability_aware_training.py`；结果：`results/stage36_identifiability_aware_training_smoke/`。

该阶段对带标签的训练样品精确计算 `J=dR/dd` 和 SVD，并以右奇异向量上的归一化厚度误差构造辅助损失。小奇异值方向未被删除或固定；external/test Jacobian 不参与 gamma 或 tau 选择。CPU smoke 已验证 Jacobian 形状、SVD、`gamma=0` 与 `gamma>0` 反向传播、子空间误差和梯度余弦统计。formal gamma/tau sweep 尚未运行，因此没有正式性能结论。

### Stage 37：主动困难样本与近碰撞诊断（代码与 smoke 已完成）

脚本：`src/stage37_active_hard_sample_learning.py`；结果：`results/stage37_active_hard_sample_learning_smoke/`。

所有候选仍来自独立的 `Uniform[10,50)^20` 池。脚本区分 random、uncertainty、uncertainty+identifiability、diversity 和仅作合成数据上限的 oracle-error 选样，并采用相同 fine-tune gradient-step 预算。smoke 已验证候选池、无重复选样、加入训练、一次碰撞优化和 float64 多分辨率复核。该碰撞仅是优化得到的近似候选，不能写成严格等谱或严格全局多解证明。formal active-learning 比较尚未运行。

### Kim 2020 两层 CNN + LM 方法流程复现（独立对照）

论文：*Improved Measurement of Thin Film Thickness in Spectroscopic Reflectometer Using Convolutional Neural Networks*。脚本：`src/reproduce_kim2020_cnn_lm.py`；正式修正结果：`results/kim2020_cnn_lm_paper_protocol_v2/`。

该实验复现的是“CNN 给出局部初值、LM 在有界范围内做物理拟合”的方法链，不是论文试样、仪器或实测材料体系的严格复现。结构为 `Air / Si3N4 / a-Si / Cu`，输入 `430–750 nm` 的 300 点法向反射率；Si3N4 厚度范围 `300–600 nm`，a-Si 为 `150–300 nm`。使用公开候选材料 `Si3N4_Luke.txt`、`aSi_Franta.txt`、`Cu_Johnson.txt`，训练集为两层厚度 1 nm 网格上的 45,451 条理论光谱；连续厚度标签采用 MSE 回归，CNN 为两次 1D Conv/ReLU/MaxPool 后的两维连续输出。训练采用 10,000 epoch、batch 512、Adam、学习率 0.001，训练耗时约 11,731 s（3.26 h）。

v1 同样存在吸收材料正消光系数与当前 TMM 矩阵传播约定不一致的问题，导致非物理放大被反射率裁剪掩盖，故 v1 不用于物理结论。v2 按 `N=n-i k` 修正后，抽查反射率范围为 `0.0014–0.9656`，未出现被裁剪为 1 的平台。在 100 个独立、连续厚度、clean synthetic external 样品上，CNN 初值的平均 MAE/RMSE 为 `0.6093/0.7904 nm`；CNN 初值 ±40 nm 的有界 LM/TMM 精修后为 `1.37×10⁻⁶/6.10×10⁻⁶ nm`。

后一个近乎零的 LM 误差来自“同一 TMM 生成数据、同一 TMM 反演、无噪声且材料无失配”的封闭合成条件，不能写成仪器精度、实测精度或 CNN 自身精度。该复现可安全支持的结论是：在两层、模型一致的理想条件下，CNN 初值可将 LM 限制在包含主低谷的局部搜索区间；它不能外推为五层/二十层问题的普遍可辨识性结论。详细图、指标和论文 Fig. 7/8 的对应关系见 `kim2020_reproduction_experiment_report.md`。

### Five-layer 辅助分支：局部 CNN、TMM 多候选与可信度门控（不编号为 Stage5）

为避免与既有 `src/stage5_refinement_experiments.py` 混淆，本组实验统一使用 `five_layer_*` 命名。它是独立的五层方法流程实验，不属于 20 层 `[10,50) nm` 主 benchmark，也不应写入 Stage 编号序列。

**任务与物理修正。** 结构为 `Air / Si3N4 / a-Si / Si3N4 / a-Si / Si3N4 / Cu`；输入为 `430–750 nm` 的 300 点法向反射率，输出五个独立厚度，Si3N4 范围 `300–600 nm`、a-Si 范围 `150–300 nm`。早期 `five_layer_local_cnn_inverse_v1` 在当前特征矩阵传播约定下误把正消光系数写成 `n+i k`，产生非物理放大并被反射率裁剪掩盖；v1 的指标只保留溯源。v2 使用 `n-i k`，并以 NumPy/Torch TMM 一致性检查后重新训练和评估。

**局部/共享网络对照。** 在 train/validation/external 为 `100000/10000/10000` 的 clean 合成划分、500 epoch、batch 512 下，五个独立 local CNN 的 external 总体 MAE 为 `23.0408 nm`，参数量为 `55685`；参数量近似的 shared CNN 为 `48.8162 nm`，参数量为 `54401`。local CNN 的逐层 MAE 为 `0.6307 / 8.8731 / 41.9556 / 18.1582 / 45.5866 nm`；shared CNN 为 `21.7484 / 35.0685 / 74.9813 / 37.2849 / 74.9977 nm`。因此局部网络在五层合成任务上显著优于共享编码器，但第 3、5 层仍明显困难。该对照支持“共享表示可能造成层间冲突”，但不能单独证明负迁移是唯一根因。

**TMM 精修与候选覆盖。** 对前 200 个 external 样品、每层以 CNN 初值 ±40 nm 做有界 TMM 精修时，local CNN 的平均光谱 MSE 从 `0.02670` 降至 `0.00357`，平均 MAE 从 `22.91` 降至 `18.61 nm`；200 个样品均降低了光谱 MSE，但只有 `126/200` 同时降低厚度 MAE，不能把低光谱残差直接当作真实膜厚正确。进一步在 100 样品诊断子集上，以 12 个不访问真实厚度的初值（local/shared CNN、中点、4 个 local 扰动、5 个 Sobol 全局初值）精修：local 单点 MAE 为 `22.51 nm`，`best-of-12 oracle` 为 `6.75 nm`，spectrum-selected 为 `12.23 nm`；oracle `≤5/≤10/≤20/≤30 nm` 覆盖率为 `71%/71%/83%/95%`。oracle 仅用于后验诊断，不能部署。

**可信度门控的负结果。** GPU 仅用于批量 TMM 重建与 20 次“随机保留 90% 波长”的稳定性计算；候选生成器保持冻结。前 50 个样品用于阈值校准、后 50 个样品用于独立测试。稳定率阈值 `0.95` 在测试集输出单解 `41/50`（82%），其 spectrum-selected MAE 为 `12.04 nm`；输出三候选的 `9/50` 样品，其 `best-of-3 oracle` MAE 仍为 `24.33 nm`。门控可标记一部分较可靠的单解，但未能使低可信子集获得良好候选覆盖，不能写成已经解决候选选择。

**文件索引。**

```text
src/five_layer_local_cnn_inverse.py
src/five_layer_multistart_tmm_candidates.py
src/five_layer_candidate_confidence_gating.py
results/five_layer_local_cnn_inverse_v2/
results/five_layer_multistart_tmm_candidates_v1/
results/five_layer_candidate_confidence_gating_v1/
```

**后续判定。** 该分支若继续，应先做小规模五维 cINN 候选生成，以 `best-of-K oracle`、`≤5 nm` 覆盖率、spectrum-selected MAE 与候选多样性共同决定是否保留。不能仅通过增加单点 CNN epoch 或调整门控阈值，声称已经恢复唯一真实厚度。

对应结果目录：`results/stage23B_resolution_diagnosis_v1/`、`results/stage24_cinn_multisolution_v1/`、`results/stage25_tfnn_multistart_v1/`、`results/stage29_multisolution_reporting_v1/`、`results/stage30_structure_identifiability_v1/`、`results/stage31_layer_count_identifiability_v1/`、`results/stage32_conformal_multisolution_coverage_v1/`、`results/stage33_ambiguity_audit/`、`results/stage34_wavelength_selection/`。

### 统一解释与可引用边界

这些阶段全部基于 TMM 合成数据和单条法向反射强度光谱。Jacobian 结果是局部可辨识性证据，TFNN 多起点和 cINN Oracle 是诊断性上限，均不能替代独立 external 上的可部署单点评估。当前可以安全引用的主线是：增加独立膜厚自由度会使局部问题更病态；增加波长采样点或改变二元排列未显示足够稳定的信息增益；候选模型更适合输出候选集合和不确定性，而不是承诺唯一恢复。

### 新增脚本与结果索引

```text
src/stage23B_resolution_diagnosis.py
src/stage24_cinn_multisolution_diagnosis.py
src/stage25_tfnn_multistart_diagnosis.py
src/stage26_candidate_selection_constraints.py
src/stage27_selector_calibration.py
src/stage28_conservative_candidate_switch.py
src/stage29_multisolution_reporting.py
src/stage30_structure_identifiability_diagnosis.py
src/stage31_layer_count_identifiability_trend.py
src/stage32_conformal_multisolution_coverage.py
src/stage33_single_spectrum_ambiguity_audit.py
src/stage34_informative_wavelength_selection.py
```

```text
results/stage23B_resolution_diagnosis_v1/
results/stage24_cinn_multisolution_v1/
results/stage25_tfnn_multistart_v1/
results/stage26_candidate_selection_v1/
results/stage27_selector_calibration_v1/
results/stage28_conservative_switch_v1/
results/stage29_multisolution_reporting_v1/
results/stage30_structure_identifiability_v1/
results/stage31_layer_count_identifiability_v1/
results/stage32_conformal_multisolution_coverage_v1/
results/stage33_ambiguity_audit/
results/stage34_wavelength_selection/
```

### 下一步

冻结 Stage23–34 的诊断结果，整理阶段性总报告和多候选输出格式。后续若继续实验，应优先做真实测量扰动验证和候选集合的部署校准；不建议仅为追求更低训练误差而无边界扩大 CNN、cINN、TFNN 或波长点数。


## 阶段总览

| 阶段 | 核心任务 | 当前定位 |
| --- | --- | --- |
| 1-3 | 单层、双层闭环 | 验证方法链路 |
| 4-8 | 多层参数化、自由度与20层随机膜 | 建立任务并定位输出收缩 |
| 9-12 | 多角度 s/p、集成、物理精修 | 非最终输入条件的辅助性能上限 |
| 13-17 | 历史 `30–70 nm` 单光谱方法开发 | 物理损失、多候选与结构消融 |
| 18-19 | 历史协议多 seed 与外部验证 | 证明 Multiscale PINN 的稳定性价值 |
| 20 | 宽范围研究 | 采样和全局逆映射边界 |
| **21** | **`[10,50) nm` formal alignment** | **当前课题对齐 benchmark，clean MAE约7.99 nm** |
| 22 | 6/10/20层快速趋势 | 层数增加后性能下降 |
| 23A–23B | 局部结构与采样点诊断 | 2048点未显示稳定新增信息 |
| 24-29 | cINN、TFNN、候选选择与不确定性 | 多候选存在，但单光谱难以可靠选择 |
| 30-31 | 排列与层数局部可辨识性 | 条件数随层数显著恶化 |
| 35 | layer-token 结构化 PINN | 代码与 smoke 完成；低预算 quick 未达历史正式 benchmark |
| 36 | Jacobian/SVD 辅助训练 | 代码与 smoke 完成；formal sweep 待运行 |
| 37 | 主动困难样本与碰撞诊断 | 代码与 smoke 完成；formal active-learning 待运行 |
| 32 | conformal 多候选覆盖率 | 覆盖率可校准，但高覆盖率对应较宽集合 |
| 33 | 单光谱歧义审计 | oracle 与可部署选择存在差距 |
| 34 | 信息波长选择 | 未显示稳定优于均匀采样的代理性能 |

---

## 已确认结论

1. 本研究是总课题中“基于模型拟合的超薄膜多参数反演”的 PINN 子任务，不覆盖总课题全部研究内容。
2. 最终测量输入只有一条法向反射强度光谱；归一化波长只是固定坐标编码。
3. 当前课题对齐膜厚范围为每层 `[10,50) nm`，满足单层膜厚 `<0.05 μm`；`30–70 nm` 是历史方法开发协议。
4. 单条反射光谱能够支持 20 层独立膜厚的统计估计，但不能保证全局唯一真实恢复。
5. CNN-PINN-Multiscale 在历史 `30–70 nm` 协议下取得有限但可复现的平均精度改善，并显著降低模型 seed 波动。
6. Stage21 在 `[10,50) nm` 对齐任务上的 clean MAE 约为 `7.99 nm`，仍需结合中点基线、Corr 和 Std ratio 解释。
7. TFNN 能显著降低光谱误差，但可能收敛到不同膜厚的低残差解。
8. cINN 能生成更好的 Oracle 候选，但单光谱残差不足以可靠选择真实候选。
9. 6→10→20 层时局部条件数恶化、相对有效秩下降，支持层数增加导致反问题更病态。
10. 多角度 s/p 可以显著提高精度，但不符合本课题单光谱输入约束。
11. 当前结果主要来自 TMM 合成数据，不能直接宣称已经完成真实样品 20 层逐层膜厚测量。

---

## 未解决问题

### 正式课题结果

1. 在统一 `[10,50) nm`、20 层、单光谱协议下完成 NN 与 PINN 多 seed 正式比较；
2. 将历史 Multiscale PINN 重新放到 `<50 nm` 协议下验证；
3. 统一 validation 选模和独立 external 测试流程；
4. 固化当前正式脚本、配置、checkpoint 和结果表格。

### 科学问题

1. 单反射强度光谱的全局唯一性无法保证；
2. 网络明显低估真实膜厚分布幅度；
3. 光谱物理损失与逐层厚度目标存在样品级冲突；
4. 如何利用合理工艺先验降低 20 个独立自由度仍需研究；
5. 多候选如何校准为可解释的不确定性输出仍未解决。

### 真实应用

1. 尚缺真实样品反射光谱；
2. 尚缺可靠的 20 层逐层独立真值；
3. 材料色散偏差、粗糙度、波长偏移、基线漂移和仪器分辨率未纳入正式主实验；
4. 仿真到实测的域差异尚未评估；
5. 因此目前不能把合成数据标签误写为已经测得的真实样品膜厚。

---

## 后续计划

### 近期必须完成

```text
1. 冻结最终课题定义：单光谱、20层、每层[10,50) nm；
2. 在该协议下重跑 CNN-NN、PINN-MSE、PINN-MSE+D1 和 PINN-Multiscale；
3. 使用多个模型seed和多个独立external数据seed；
4. 同时报告MAE、Corr、Std ratio、光谱误差和中点baseline；
5. 将Stage18-19降级为历史方法证据，将Stage21及重跑结果作为最终课题结果；
6. 更新答辩PPT，使总课题背景与本人子任务严格分开。
```

### 真实样品准备

```text
1. 明确光谱仪采样范围、分辨率、噪声和归一化流程；
2. 先用单层/双层标准样品验证TMM和材料n/k；
3. 确定20层逐层真值获取方案；
4. 逐步加入n/k扰动、波长偏移、基线漂移和粗糙度；
5. 研究少量实测数据校准、迁移学习或域随机化。
```

---

## 答辩总结

本研究属于“多层膜材光谱色散干涉的精准建模与参数反演”总课题中的超薄膜深度学习反演子任务。研究对象固定为 `Air/(SiO2/TiO2)^10/Si` 20 层膜系；材料、层数、层序和色散已知，测量输入只有一条 `400–900 nm` 法向反射强度光谱，网络需要一次前向输出 20 层逐层膜厚。根据总课题单层膜厚小于 `0.05 μm` 的要求，最终任务范围采用每层 `[10,50) nm`。

研究建立了从材料色散、相干 TMM 正向仿真、一维残差 CNN 反演到可微 TMM 物理约束的完整流程。历史 `30–70 nm` 实验表明，CNN-PINN-Multiscale 相比纯 CNN 的平均精度提升有限，但能显著降低模型随机种子波动，并改善物理一致性和噪声鲁棒性。Stage21 在 `[10,50) nm` 对齐任务上的 clean MAE 约为 `7.99 nm`。

研究同时证明，PINN 不能消除单条反射强度光谱中的信息缺失。TFNN 多起点可以得到多个不同膜厚但低光谱残差的解；cINN 可以生成更优的 Oracle 候选，但无法仅凭光谱残差可靠选择；Jacobian 分析显示 6、10、20 层的条件数随层数显著恶化。因此，当前成果应表述为“单光谱条件下 20 层膜厚的 PINN 统计反演与可辨识性研究”，而不是宣称已经唯一、精准地恢复所有真实膜厚。

最终方法路线为：

```text
单条法向反射强度光谱 R(lambda)
    -> 一维残差 CNN
    -> 20层膜厚
训练阶段加入可微TMM多尺度光谱物理约束
```

## 文件与结果索引

当前单光谱主线脚本：

```text
src/stage13_single_spectrum_pinn.py
src/stage14_pinn_guided_tfnn_refinement.py
src/stage15_multihypothesis_pinn.py
src/stage16_physics_candidate_ranker.py
src/stage17_optical_path_aware_pinn.py
src/stage18_final_pinn_comparison.py
src/stage19_fixed_checkpoint_validation.py
src/stage20_wide_thickness_range_suite.py
```

核心结果目录：

```text
results_smoke/stage18_final_pinn_comparison_v1/
results/stage19_fixed_checkpoint_validation_v1/
results/stage20_wide_thickness_range_suite_v1/
```

增强观测结果：

```text
results/stage11_20layer_main_suite_30_70_sp/
results/stage12_ensemble_refinement/
results/stage12_external_validation/
```

Stage 18核心文件：

```text
method_aggregate_summary.csv
external_method_aggregate.csv
paired_bootstrap.csv
stage18_final_pinn_comparison_report.md
```

Stage 19核心文件：

```text
clean_model_seed_results.csv
clean_method_aggregate.csv
clean_dataset_seed_aggregate.csv
clean_bootstrap.csv
noise_method_aggregate.csv
final_method_decision.csv
publication_summary_table.csv
stage19_fixed_checkpoint_validation_report.md
```

Stage 20核心文件：

```text
sampling_summary.csv
range_aggregate.csv
rescue_aggregate.csv
jacobian_per_sample.csv
collision_summary.csv
stage20_wide_thickness_range_report.md
```

---

## Stage 38：Physics-Tandem、cINN 与 Jacobian 弱方向多解分析（已完成）

### 实验定位与协议

本阶段是一个独立补充实验，不替代当前 `[10,50)` nm 的课题主线 benchmark。膜系固定为 `Air / (SiO2 / TiO2)^10 / Si`，输出为 20 个独立膜厚；厚度范围为 `[40,160)` nm，输入为 400–900 nm、1024 点的单条法向反射强度光谱及固定波长坐标通道。所有结果来自 TMM 合成数据。

正式 pilot 仅使用 validation 选择 `lambda_prior=0.001` 与 `beta=0.003`。正式 Module A 使用 3 个模型种子；cINN 以 `K=64` 生成 test 候选；局部 Jacobian/SVD 在 512 个固定 test 样本上计算。cINN 候选生成曾因把 `512×64` 条谱同时送入 GPU 而 OOM，后将候选生成微批量独立限制为 8 个样本并成功完成；该修复不改变训练 batch=512 或已完成的 Module A 结果。

### Module A：厚度精度与光谱一致性

| 方法 | 3-seed 厚度 MAE / nm | 光谱 MSE | 预测 std ratio | 结论 |
| --- | ---: | ---: | ---: | --- |
| CNN-Supervised | 28.419 | 0.18374 | 0.350 | 监督基线 |
| Physics-Tandem | 32.281 | **0.05306** | **0.476** | 光谱重建最好，但厚度最差 |
| Hybrid-PINN | **28.372** | 0.17733 | 0.354 | 当前最小厚度 MAE |
| Hybrid-PINN-Multiscale | 28.403 | 0.18033 | 0.347 | seed 波动最小 |

Tandem-only 显著降低光谱 MSE，却使厚度 MAE 恶化约 3.86 nm。因此不能将低光谱残差解释为真实 20 层厚度恢复；Hybrid 提供了更稳定的参数—光谱折中，但所有方法仍存在明显输出收缩。

### cINN、Jacobian 与候选管理

cINN posterior mean、posterior median、best-of-64 Oracle 和最低光谱残差选择的 MAE 分别为 30.527、31.753、26.314 和 38.642 nm。best-of-K 随 K 增大而改善，说明候选集合具有事后覆盖潜力；但最低光谱残差无法可靠挑选真实候选，Oracle 不具部署意义。

512 个局部 Jacobian 的条件数中位数为 425.742，90% 分位数为 1359.003，熵有效秩中位数为 7.846。弱子空间能量在 q=3/5/8 时分别为 0.1557/0.2531/0.4056，随机方向基线为 0.1505/0.2498/0.4007。当前只观察到轻微差异，且未完成 bootstrap CI 与 permutation 检验；因此结论仅为局部病态性得到支持，不能声称 cINN 候选显著集中于 Jacobian 弱方向，更不能由局部 Jacobian 证明全局多解。

calibration 的逐层 conformal 半径在目标 0.80/0.90/0.95 时为 48.201/53.944/56.930 nm。风险筛选将接受样本的事后 MAE 从全接受时的 30.493 nm 降至保留 25% 时的 29.843 nm，改善有限，应表述为温和风险提示而非可靠的高风险识别器。

### 结果索引与阶段结论

主表：`results/stage38_tandem_cinn_jacobian/tables/tandem_main_aggregate.csv`、`cinn_summary.csv`、`best_of_k.csv`、`jacobian_summary.csv`、`weak_direction_projection.csv`、`candidate_selection.csv`、`conformal_coverage.csv`、`risk_coverage.csv`。完整报告为 `reports/stage38_tandem_cinn_jacobian_report.md`。

Stage 38 支持的审慎结论是：在此单光谱、20 参数合成任务中，Physics-Tandem 能改善光谱一致性但不能保证真实厚度；cINN 应输出候选集合与不确定性而非唯一解；低谱残差、Oracle 候选和局部 Jacobian 均不能单独证明真实厚度或全局唯一性。

结果数据、图片和checkpoint主要保存在本地，不默认提交GitHub。

---

## Stage 39–39A：MLP / 当前 1D CNN / CNN+MLP Hybrid 的结构审计（已完成；formal 未启动）

### 目标与冻结数据

本阶段用于区分两个可能原因：当前 20 层单光谱任务性能受限，究竟是当前 1D CNN 的局部卷积/池化结构丢失了全局干涉信息，还是观测本身及泛化问题更关键。Stage39 复用了 Stage13 主线的冻结物理数据和 split：`dataset_layers_20_seed_4101_eab8b68601ecdb23.npz` 与 `splits_layers_20_seed_4101_eab8b68601ecdb23.npz`，协议为 Air/(SiO2/TiO2)^10/Si、20 个独立厚度、每层 `[40,160)` nm、400–900 nm、2048 点。固定过拟合子集为该 train index 顺序的前 256 个样本，indices、反射率、厚度和输入张量的 SHA256 已保存。

### Stage39 初始门槛

TMM 闭环和数据对齐通过：256 个固定样本的 TMM 重算 mean MSE=0、max abs error=0。初始 300 epoch、含 dropout/weight decay、L1 训练结果为：MLP 20.373 nm、当前 Stage13 CNN 21.202 nm、Hybrid 3.888 nm。原先“三种模型都不大于 2 nm”这一门槛过严，且无法区分训练配置问题与模型结构问题；Stage39 因此未进入 pilot/formal。

### Stage39A 修复与训练链路审计

Stage39A 新建独立结果目录，未修改 Stage39 历史表。optimizer 覆盖检查确认 Hybrid、MLP、CNN 的全部 requires-grad 参数均被唯一纳入 Adam；梯度检查确认 Hybrid 的 CNN 分支和全局 MLP 分支均具有非零梯度。Hybrid 单样本在 2000 step 后 MAE 为 `9.92e-6 nm`，说明实现具备精确记忆能力。

原 Hybrid checkpoint 在相同固定子集复算为 3.888 nm，和原报告的 3.89 nm 一致。去掉 dropout 和 weight decay，改用 Adam + MSE、训练 1000 epoch 后：sigmoid 有界输出的 Hybrid MAE 为 0.0400 nm；线性归一化输出的 Hybrid MAE 为 0.00556 nm，越界比例为 0。两阶段 MSE→SmoothL1 没有进一步改善（0.00689 nm）。这定位了主要限制：原正则化、L1 损失和训练预算组合，而不是 TMM、样本配对、优化器遗漏或梯度中断。

| 结构/设置 | 固定 256 train MAE / nm | std ratio | 判断 |
| --- | ---: | ---: | --- |
| Hybrid H2：线性输出 + MSE | **0.00556** | 0.99996 | PASS-STRONG |
| MLP：仅 R 输入、线性输出 + MSE | 1.440 | 0.99618 | PASS |
| 当前 CNN，pool=32 | 1.745 | 1.00048 | PASS |
| 当前 CNN，pool=64 | **0.960** | 0.99792 | PASS；池化消融候选 |
| 当前 CNN，pool=128 | 2.405 | 1.01730 | NEAR-PASS |

这些小样本结果仅说明网络可以记忆固定训练样本，不能推导为单反射谱下存在唯一真实膜厚解，也不能作为外部泛化性能。

### 受控 pilot 与停止决定

Hybrid 达到 PASS 后才解锁 pilot。pilot 固定使用 12000 条冻结 train 样本和不重叠的 2000 条 frozen validation 样本，训练 20 epoch，只使用监督厚度 MSE，不加入 PINN。结果：当前 CNN validation MAE 为 28.174 nm、std ratio 为 0.386；最佳 Hybrid validation MAE 为 28.938 nm、std ratio 为 0.225。Hybrid 相对 CNN 的 MAE 差为 `+0.764 nm`，未满足“至少改善 0.5 nm 且 std ratio 不下降”的 formal 继续门槛。

因此本阶段的决定是：停止在 pilot，**不启动 Stage39 3-seed formal，也不替换主线 CNN**。结论应写为“Hybrid 表达/记忆能力更强，但未形成稳定泛化优势”；不能写为“MLP/Hybrid 已经解决 20 层多解性”。

结果位置：`results/stage39a_overfit_repair/`；主表包括 `fixed_subset_manifest.csv`、`tmm_closure.csv`、`optimizer_parameter_coverage.csv`、`gradient_flow.csv`、`overfit_256_repaired.csv`、`mlp_retest.csv`、`cnn_pooling_retest.csv`、`pilot_summary.csv`；报告为 `reports/stage39a_overfit_repair_report.md`。
