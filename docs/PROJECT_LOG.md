# 项目阶段记录

本项目研究基于物理信息神经网络 PINN 的分光干涉薄膜厚度反演方法。整体路线是先使用传递矩阵法 TMM 生成仿真反射率光谱，再训练普通神经网络和加入物理约束的 PINN，比较二者在厚度反演和光谱重构上的表现。

当前已经完成阶段 1、阶段 2 和阶段 3 的主要实验。

说明：本文中的配图引用本地 `results/` 目录下的实验输出。由于结果图片和模型文件较大，默认不会提交到 GitHub；在本地项目目录中查看该文档时可以正常显示。

## 阶段 1：单层膜最小 demo

膜系结构：

```text
Air / SiO2 / Si
```

本阶段目标是跑通最小闭环：

```text
d -> TMM -> R(lambda)
R(lambda) -> NN -> d_pred
R(lambda) -> PINN -> d_pred -> TMM -> R_recon(lambda)
```

已完成内容：

```text
1. 实现单层膜 TMM 正向模型
2. 生成仿真反射率光谱数据
3. 实现普通 MLP 厚度反演网络
4. 实现 PINN 训练流程
5. 输出厚度 MAE、相对误差和光谱重构图
```

阶段 1 的作用是验证项目代码链路完整，确认 TMM 数据生成、网络训练、PINN 光谱重构损失都能正常工作。

## 阶段 2：单层膜系统实验

本阶段继续完善单层膜 `Air / SiO2 / Si` 实验，重点分析普通 NN 和 PINN 的差异。

已完成内容：

```text
1. 检查不同厚度下的 TMM 反射率光谱
2. 对比 NN 和 PINN 的厚度预测 MAE、相对误差和光谱 MSE
3. 完成 alpha 权重实验
4. 完成 0%、1%、3%、5%、10% 高斯噪声鲁棒性实验
5. 完成少样本实验
6. 绘制光谱重构和残差图
7. 将厚度损失改为归一化 MSE，避免厚度损失和光谱损失数量级不匹配
```

阶段 2 结论：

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

## 阶段 3：固定结构双层膜实验

膜系结构：

```text
Air / SiO2 / TiO2 / Si
```

反演目标：

```text
[d_SiO2, d_TiO2]
```

本阶段将单层膜 PINN 反演流程扩展到固定结构双层膜。项目中实现了通用多层膜 TMM 正向模型，并将网络输出由单一膜厚扩展为两个膜厚参数。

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

### 主要实验结果

在 `50-500 nm` 双层膜任务中，当前实验结果显示：

```text
MLP-NN   平均 MAE 约为 7.03 nm
MLP-PINN 平均 MAE 约为 6.20 nm
```

同时，PINN 的光谱重构 MSE 低于普通 NN，说明通过 TMM 光谱重构损失约束后，预测厚度不仅在数值上更接近真值，而且由预测厚度重构出的光谱也更接近输入光谱。

代表性结果图：

![阶段 3 NN/PINN 预测散点图](../results/bilayer_analysis/prediction_scatter_nn_vs_pinn.png)

![阶段 3 每层误差直方图](../results/bilayer_analysis/error_histogram_nn_vs_pinn.png)

![阶段 3 光谱重构残差](../results/bilayer/reconstruction_with_residual.png)

### 噪声鲁棒性

噪声鲁棒性实验中，在 `0%`、`1%`、`3%`、`5%`、`10%` 高斯噪声下，PINN 的平均 MAE 均低于普通 NN。

这说明在双层膜任务中，物理约束对抗输入光谱扰动有帮助。原因是 PINN 不只依赖训练标签，还要求预测厚度经过 TMM 后能够重构输入光谱，从而提升了结果的物理一致性。

![阶段 3 噪声鲁棒性](../results/bilayer/noise_robustness.png)

### 少样本实验

少样本实验中，PINN 的优势不够稳定。部分样本量下 PINN 优于 NN，但并非所有样本数都稳定领先。

这说明双层膜反演比单层膜更复杂，`d_SiO2` 和 `d_TiO2` 之间存在参数耦合。不同厚度组合可能产生相近的光谱形状，使网络在少样本条件下更难稳定区分两层厚度。

![阶段 3 少样本实验](../results/bilayer_analysis/sample_efficiency_mean_std.png)

### MLP 与 1D-CNN 对比

本阶段增加了一个初版 1D-CNN，用于比较卷积网络是否更适合光谱反演。

当前结果显示，初版 1D-CNN 效果不如 MLP。可能原因包括：

```text
1. 当前 1D-CNN 结构较简单，没有针对干涉光谱周期特征专门优化
2. 池化操作可能损失了部分细粒度波峰波谷信息
3. 双层膜厚度反演对全局光谱形状敏感，简单 CNN 的全局建模能力不足
```

后续可以继续优化 CNN 结构，例如减少池化、加入残差连接、扩大感受野或使用 CNN + MLP 混合结构。

![阶段 3 MLP 与 1D-CNN 对比](../results/bilayer_analysis/architecture_comparison.png)

### 不同厚度范围实验

本阶段比较了三组厚度范围：

```text
50-300 nm
50-500 nm
100-1000 nm
```

实验表明，PINN 在较窄厚度范围内更容易体现优势；当厚度范围扩展到 `100-1000 nm` 时，反演难度明显增加，需要重新调节网络结构、训练轮数和物理损失权重 alpha。

![阶段 3 不同厚度范围实验](../results/bilayer_analysis/thickness_range_comparison.png)

### 阶段 3 小结

阶段 3 已经验证了 PINN 方法可以扩展到固定结构双层膜反演任务中。相比普通 MLP-NN，MLP-PINN 在 `50-500 nm` 双层膜任务中降低了平均 MAE，并降低了光谱重构 MSE。误差分布和残差图也显示 PINN 的预测结果更加集中、光谱物理一致性更好。

同时，阶段 3 也暴露出几个后续需要继续解决的问题：

```text
1. 初版 1D-CNN 暂时不如 MLP，需要继续优化结构
2. 少样本条件下 PINN 优势不稳定
3. 大厚度范围 100-1000 nm 下反演难度显著增加
4. 双层膜参数耦合更明显，需要更强的模型或优化策略
```

## 后续计划

### 阶段 4：双层膜系统实验深化

继续围绕双层膜任务进行系统分析：

```text
1. 优化 1D-CNN 或 CNN + MLP 结构
2. 重新搜索 PINN 的 alpha 权重
3. 增加训练轮数和重复实验次数
4. 分别分析 d_SiO2 和 d_TiO2 的误差来源
5. 对大厚度范围任务进行单独调参
```

### 阶段 5：加入传统优化精修

目标是对齐课题 PPT 中的路线：

```text
深度学习初始结构估计 + 鲁棒优化精确求解
```

计划使用：

```text
scipy.optimize.least_squares
```

流程：

```text
输入 R_input
NN / PINN 输出 d_init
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
```

### 阶段 6：真实场景验证

后期加入更接近实测的误差来源：

```text
更真实的噪声
基线漂移
反射率缩放误差
材料 n/k 偏差
实测光谱验证
```
