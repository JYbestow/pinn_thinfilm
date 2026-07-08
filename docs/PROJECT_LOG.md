# 项目阶段记录

## 当前进度

目前项目已经完成阶段 1：单层膜 `Air / SiO2 / Si` 的 PINN 最小 demo。

已有功能包括：

```text
TMM 正向模型
仿真数据生成
普通 NN 训练
PINN 训练
基本评估
```

后续项目按照 6 个阶段推进。

## 阶段 1：单层膜 demo 闭环验证（已完成）

目标是跑通最小闭环：

```text
d -> TMM -> R(lambda)
R(lambda) -> NN -> d_pred
R(lambda) -> PINN -> d_pred -> TMM -> R_recon(lambda)
```

PINN 损失函数：

```text
L_total = L_thickness + alpha * L_spectrum
```

其中：

```text
L_thickness = MSE(d_pred, d_true)
L_spectrum = MSE(R_recon, R_input)
```

## 阶段 2：完善单层膜实验验证（当前优先阶段）

目标是把单层膜 demo 的实验验证做完整。

需要完成：

```text
1. 检查 TMM 正向模型，画出不同厚度下的反射率光谱
2. 完成 NN vs PINN 对比，输出厚度 MAE、相对误差、光谱重构 MSE
3. 做 alpha 权重实验，alpha = 0, 0.01, 0.1, 1, 10
4. 做噪声鲁棒性实验，测试 1%、3%、5% 高斯噪声下的误差
5. 画输入光谱和重构光谱对比图
6. 所有结果保存到 results 文件夹，包括 csv 表格和 png 图片
```

代码要求：

```text
1. 保持结构清晰，适合初学者理解
2. 所有图像和表格自动保存到 results 文件夹
3. 每个实验可以通过命令行参数运行
4. README 中写清楚每个阶段如何运行
5. 不急着复杂化网络，优先保证结果可复现、流程清晰
```

## 阶段 3：扩展到双层膜固定结构

膜系：

```text
Air / SiO2 / TiO2 / Si
```

已知材料和层序，只反演厚度：

```text
d_SiO2, d_TiO2
```

需要完成：

```text
1. 将 TMM 从单层膜扩展到多层膜
2. 网络输出维度从 1 改成 2
3. 数据集标签从 [d] 改成 [d1, d2]
4. PINN 中仍然使用 TMM 光谱重构损失
5. 支持设置不同膜层的厚度范围
```

## 阶段 4：双层膜系统实验

需要比较：

```text
1. 普通 NN vs PINN
2. 不同 alpha 权重
3. 不同噪声水平
4. 不同训练样本量
5. 分别输出 d1 MAE、d2 MAE、平均 MAE、光谱重构 MSE
```

## 阶段 5：加入传统优化精修

目标是对齐课题 PPT 中“深度学习初始结构估计 + 鲁棒共轭梯度优化精确求解”的路线。

计划先使用：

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

## 阶段 6：真实场景验证（后期）

包括：

```text
更真实的噪声
基线漂移
反射率缩放误差
材料 n/k 偏差
实测光谱验证
```

## 当前新增改进记录

围绕阶段 2 和阶段 3 的衔接，当前新增了以下代码能力：

```text
1. 单层膜训练损失改为归一化厚度 MSE，避免 nm 厚度损失和光谱 MSE 数量级不匹配
2. 新增 stage2_advanced_experiments.py，支持 alpha sweep 多次重复训练并输出均值和标准差
3. 新增噪声鲁棒性实验，测试 0%、1%、3%、5%、10% 高斯噪声
4. 新增少样本实验，测试 100、500、1000、5000、10000 个训练样本
5. 新增 reconstruction_with_residual.png，同时展示光谱重构和残差
6. 新增双层膜 TMM 框架，支持 Air / SiO2 / TiO2 / Si
7. 新增双层膜数据生成和普通 NN 训练脚本，先保证双层膜 NN 跑通
```
