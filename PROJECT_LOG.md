# PINN 分光干涉厚度反演项目记录

## 1. 项目目标

本项目实现了一个基于物理信息神经网络（PINN）的分光干涉薄膜厚度反演最小 demo。

研究对象为单层膜结构：

```text
Air / SiO2 / Si
```

目标是：

```text
输入反射率光谱 R(lambda)，输出 SiO2 膜厚 d
```

项目首先使用传递矩阵模型（TMM）生成仿真光谱数据，然后分别训练普通神经网络和加入物理约束的 PINN，并比较两者在厚度反演、光谱重构和噪声鲁棒性方面的表现。

## 2. 第一阶段：确定单层膜仿真参数

本阶段确定了单层膜 demo 的基本物理参数。

膜层结构：

```text
Air / SiO2 / Si
```

材料参数：

| 材料 | n | k |
| --- | ---: | ---: |
| Air | 1.0 | 0 |
| SiO2 | 1.46 | 0 |
| Si | 3.8 | 0.02 |

光谱参数：

```text
波长范围：400-900 nm
光谱点数：512
SiO2 膜厚范围：50-500 nm
```

本阶段的目的是先完成单层膜结构的完整流程，为后续扩展到双层膜结构打基础。

## 3. 第二阶段：搭建项目结构

建立了如下项目结构：

```text
pinn_thinfilm/
├── data/
├── results/
├── src/
│   ├── tmm.py
│   ├── dataset.py
│   ├── model.py
│   ├── train_nn.py
│   ├── train_pinn.py
│   └── evaluate.py
├── README.md
└── PROJECT_LOG.md
```

其中：

| 文件 | 作用 |
| --- | --- |
| `tmm.py` | 实现 Air / SiO2 / Si 单层膜 TMM 正向模型 |
| `dataset.py` | 生成仿真光谱数据并划分训练集、验证集、测试集 |
| `model.py` | 定义 MLP 膜厚反演网络 |
| `train_nn.py` | 训练普通神经网络 |
| `train_pinn.py` | 训练加入物理约束的 PINN |
| `evaluate.py` | 比较 NN 和 PINN 的预测误差、光谱重构误差和噪声鲁棒性 |

## 4. 第三阶段：实现 TMM 正向模型

在 `src/tmm.py` 中实现了单层膜 Air / SiO2 / Si 的传递矩阵正向模型。

输入：

```text
wavelength: [num_points]
thickness: [batch_size, 1]
```

输出：

```text
reflectance: [batch_size, num_points]
```

核心公式为单层膜等效反射系数：

```text
r = (r01 + r12 * exp(2i beta)) / (1 + r01*r12*exp(2i beta))
R = |r|^2
```

其中：

```text
beta = 2*pi*n*d/lambda
```

实现时使用 PyTorch 复数张量，这样 PINN 中的光谱重构损失可以通过 TMM 对网络预测的膜厚反向传播。

## 5. 第四阶段：生成仿真数据集

在 `src/dataset.py` 中实现数据集生成。

主要步骤：

```text
1. 在 50-500 nm 范围内随机采样 SiO2 膜厚
2. 调用 TMM 正向模型生成每个膜厚对应的反射率光谱
3. 保存 spectra.npy、thickness.npy、wavelength.npy
4. 划分 train / val / test 数据集
```

正式实验生成了 10000 条样本：

```text
spectra shape: (10000, 512)
thickness shape: (10000, 1)
```

划分比例：

```text
训练集：70%
验证集：15%
测试集：15%
```

## 6. 第五阶段：实现普通神经网络

在 `src/model.py` 中实现了一个简单 MLP 网络。

网络输入：

```text
512 个反射率光谱点
```

网络输出：

```text
1 个 SiO2 膜厚预测值
```

网络结构：

```text
512 -> 256 -> 128 -> 64 -> 1
```

由于膜厚有明确范围，网络最后使用 sigmoid 映射，将输出限制在 50-500 nm：

```text
d_pred = d_min + sigmoid(raw_output) * (d_max - d_min)
```

这样可以避免网络预测出负膜厚或超过范围的膜厚。

## 7. 第六阶段：训练普通 NN

在 `src/train_nn.py` 中训练普通神经网络。

普通 NN 的训练流程：

```text
R_input -> MLP -> d_pred
```

损失函数：

```text
L_thickness = MSE(d_pred, d_true)
```

也就是说，普通 NN 只关心预测膜厚和真实膜厚之间的误差。

训练命令：

```bash
python src/train_nn.py --data-dir data --results-dir results --epochs 100 --batch-size 128
```

正式测试结果：

```text
NN 测试集 MAE: 0.4107 nm
NN 测试集相对误差: 0.3661%
```

输出文件：

```text
results/nn_model.pt
results/nn_loss.png
```

## 8. 第七阶段：训练 PINN

在 `src/train_pinn.py` 中训练 PINN。

PINN 的训练流程：

```text
R_input -> MLP -> d_pred -> TMM -> R_recon
```

PINN 不仅要求预测厚度接近真实厚度，还要求预测厚度代入 TMM 后能够重构输入光谱。

损失函数：

```text
L_total = L_thickness + alpha * L_spectrum
L_thickness = MSE(d_pred, d_true)
L_spectrum = MSE(R_recon, R_input)
```

其中：

```text
alpha = 1.0
```

训练命令：

```bash
python src/train_pinn.py --data-dir data --results-dir results --epochs 100 --batch-size 128 --alpha 1.0
```

正式测试结果：

```text
PINN 测试集 MAE: 0.4752 nm
PINN 测试集相对误差: 0.3314%
PINN 光谱重构 MSE: 0.00000797
```

输出文件：

```text
results/pinn_model.pt
results/pinn_loss.png
```

## 9. 第八阶段：模型评估与结果比较

在 `src/evaluate.py` 中实现统一评估。

评估内容包括：

```text
1. 厚度预测 MAE
2. 厚度相对误差
3. 光谱重构 MSE
4. 预测厚度 vs 真实厚度散点图
5. 输入光谱与重构光谱对比图
6. 1%、3%、5% 高斯噪声鲁棒性测试
```

评估命令：

```bash
python src/evaluate.py --data-dir data --results-dir results --batch-size 256
```

无噪声测试集结果：

```text
NN   MAE: 0.4107 nm, 相对误差: 0.3661%, 光谱 MSE: 0.00001215
PINN MAE: 0.4752 nm, 相对误差: 0.3314%, 光谱 MSE: 0.00000797
```

噪声鲁棒性测试结果：

```text
1% 噪声 | NN MAE 1.3228 nm, 相对误差 0.8028% | PINN MAE 1.3016 nm, 相对误差 0.6931%
3% 噪声 | NN MAE 3.5359 nm, 相对误差 1.9099% | PINN MAE 3.4911 nm, 相对误差 1.6957%
5% 噪声 | NN MAE 5.7956 nm, 相对误差 3.0515% | PINN MAE 5.7397 nm, 相对误差 2.7358%
```

结果分析：

```text
1. 无噪声时，普通 NN 的绝对 MAE 略低。
2. PINN 的相对误差略低，光谱重构 MSE 更低。
3. 加入 1%、3%、5% 噪声后，PINN 的误差整体略低，表现出更好的鲁棒性。
4. 这说明物理约束可以帮助模型在噪声输入下保持更稳定的反演结果。
```

输出图像：

```text
results/thickness_scatter.png
results/spectrum_reconstruction.png
```

## 10. 第九阶段：代码可读性改进

为了方便后续阅读和答辩说明，对 `src` 中的代码注释、docstring、训练输出和图中标签进行了中文化处理。

改进内容：

```text
1. 将主要函数说明改成中文
2. 给 TMM、数据生成、PINN 损失计算等关键步骤添加中文注释
3. 将训练进度、终端输出、图像坐标轴和图例改为中文
4. 设置 Matplotlib 中文字体候选，避免中文图像显示方框
```

## 11. 第十阶段：创建 GitHub 私有仓库

最后将项目整理为 Git 仓库并提交到 GitHub。

本地提交：

```text
commit: abb2b86 Add PINN thin-film demo
branch: main
```

GitHub 仓库：

```text
https://github.com/JYbestow/pinn_thinfilm
```

仓库属性：

```text
visibility: PRIVATE
default branch: main
```

提交到 GitHub 的内容包括：

```text
源码文件
README.md
PROJECT_LOG.md
.gitignore
data/ 和 results/ 空目录占位文件
```

未提交的内容包括：

```text
仿真数据 .npy / .npz
训练结果图片
模型权重 .pt
临时 demo 数据和 smoke test 数据
```

这些生成文件通过 `.gitignore` 排除，避免仓库体积过大。

## 12. 当前阶段总结

目前已经完成了单层膜 PINN 厚度反演 demo 的完整闭环：

```text
TMM 正向仿真
数据集生成
普通 NN 训练
PINN 训练
模型评估
噪声鲁棒性测试
结果可视化
GitHub 私有仓库管理
```

当前结果说明：

```text
普通 NN 已经能够很好地完成单层膜厚度反演。
PINN 通过加入 TMM 光谱重构约束，在光谱一致性和噪声鲁棒性方面表现更稳定。
```

后续可以继续扩展到双层膜结构：

```text
Air / SiO2 / TiO2 / Si
```

需要修改的部分包括：

```text
1. 将 tmm.py 从单层膜公式扩展为多层膜传递矩阵
2. dataset.py 中随机采样两个膜厚
3. model.py 中网络输出从 1 个厚度改成 2 个厚度
4. train_nn.py、train_pinn.py 和 evaluate.py 中对应修改误差计算和可视化
```

