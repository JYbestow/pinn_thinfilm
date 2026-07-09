# 项目代码导读

本文档用于帮助理解当前 PINN 分光干涉厚度反演项目的核心代码。它不新增实验功能，只解释现有代码的数据流、主要函数和关键张量形状。

## 0. 整体数据流

当前项目的核心思路可以写成一条链：

```text
thickness -> TMM -> spectrum -> NN/PINN -> predicted thickness -> TMM -> reconstructed spectrum
```

对应到变量名：

```text
真实膜厚 thickness
    -> 传递矩阵模型 TMM
    -> 仿真反射率光谱 spectra 或 R_input
    -> 神经网络 NN/PINN
    -> 预测膜厚 d_pred
    -> 再次送入 TMM
    -> 重构光谱 R_recon
```

常见张量 shape：

```text
wavelength: [num_wavelengths]
spectra:    [batch_size, num_wavelengths]
thickness:  [batch_size, num_layers]
d_pred:     [batch_size, num_layers]
R_recon:    [batch_size, num_wavelengths]
```

在当前双层膜阶段：

```text
num_wavelengths = 512
num_layers = 2
thickness = [d_SiO2, d_TiO2]
d_pred = [d_SiO2_pred, d_TiO2_pred]
```

## 1. materials.py：材料 n/k 数据读取和 cubic spline 插值

文件：`src/materials.py`

这个文件负责把材料折射率数据库中的离散数据读进来，并插值到实验使用的波长网格上。

材料文件默认放在：

```text
materials/SiO2.txt
materials/Si.txt
materials/TiO2-Rutile.txt
```

材料文件格式是三列：

```text
Wavelength(nm)    n    k
```

主要函数：

```python
load_nk_table(path)
```

作用是读取 txt 文件，得到：

```text
wl: [材料文件中的波长点]
n:  [每个波长点的实部折射率]
k:  [每个波长点的消光系数]
```

```python
load_material_nk(material_name, wavelength_grid, material_dir="materials")
```

作用是根据材料名读取对应文件，并对 `n(lambda)` 和 `k(lambda)` 分别做 cubic spline 插值。最后返回复折射率：

```text
N(lambda) = n(lambda) + 1j * k(lambda)
```

如果材料名是 `Air`，不读取文件，直接返回常数：

```text
N_air = 1 + 0j
```

为什么要插值：TMM 需要在统一的 512 个波长点上计算反射率，但材料数据库的波长采样点不一定刚好是这 512 个点，所以要先把材料数据变成连续函数，再取值。

## 2. tmm_multilayer.py：多层膜 TMM 如何计算反射率

文件：`src/tmm_multilayer.py`

这个文件实现垂直入射、s 波、光滑界面、相干传递矩阵模型。

核心函数：

```python
coherent_multilayer_reflectance(wavelength, thickness, n_list)
```

输入：

```text
wavelength: [num_wavelengths]
thickness:  [batch_size, num_layers]
n_list:     长度为 num_layers + 2
```

`n_list` 包含入射介质、所有薄膜层、衬底。例如双层膜：

```text
Air / SiO2 / TiO2 / Si
n_list = [N_air, N_SiO2, N_TiO2, N_Si]
```

界面 Fresnel 系数：

```text
r = (N1 - N2) / (N1 + N2)
t = 2 * N1 / (N1 + N2)
```

界面矩阵：

```text
I = 1/t * [[1, r],
           [r, 1]]
```

传播相位：

```text
delta = 2*pi*N*d/lambda
```

传播矩阵：

```text
P = [[exp(-1j*delta), 0],
     [0, exp(1j*delta)]]
```

总矩阵：

```text
M = I0 * P1 * I1 * P2 * ... * PN * IN
```

反射系数和反射率：

```text
r_total = M[1,0] / M[0,0]
R = abs(r_total)^2
```

输出：

```text
reflectance: [batch_size, num_wavelengths]
```

双层膜常用封装函数：

```python
air_sio2_tio2_si_reflectance_dispersion(...)
```

它使用材料文件插值得到的 `n(lambda), k(lambda)`，计算 Air / SiO2 / TiO2 / Si 的反射率。

## 3. dataset_multilayer.py：随机生成膜厚和仿真光谱

文件：`src/dataset_multilayer.py`

核心函数：

```python
generate_multilayer_dataset(...)
```

它做三件事：

1. 随机生成双层膜厚度。
2. 调用 TMM 生成对应反射率光谱。
3. 保存完整数据和 train/val/test 划分。

双层膜厚度标签顺序固定为：

```text
thickness[:, 0] = d_SiO2
thickness[:, 1] = d_TiO2
```

随机生成后：

```text
thickness: [num_samples, 2]
```

经过 TMM 后：

```text
spectra: [num_samples, 512]
```

保存文件：

```text
wavelength.npy
spectra.npy
thickness.npy
train.npz
val.npz
test.npz
```

其中 `train.npz`、`val.npz`、`test.npz` 中都有：

```text
spectra
thickness
```

默认划分比例是：

```text
训练集 70%
验证集 15%
测试集 15%
```

## 4. model.py：MLP 和 1D-CNN 的输入输出

文件：`src/model.py`

### MLP

单层膜模型：

```python
ThicknessMLP
```

输入：

```text
x: [batch_size, 512]
```

输出：

```text
d_pred: [batch_size, 1]
```

双层膜模型：

```python
MultiThicknessMLP
```

输入：

```text
x: [batch_size, 512]
```

输出：

```text
d_pred: [batch_size, 2]
```

两列分别是：

```text
[d_SiO2, d_TiO2]
```

网络最后不是直接输出厚度，而是先输出 `raw`，再经过 sigmoid：

```text
d_pred = d_min + sigmoid(raw) * (d_max - d_min)
```

这样可以保证预测厚度不会跑出设定范围。

### 1D-CNN

双层膜分析脚本中还使用：

```python
SpectrumCNN1D
```

MLP 把整条光谱当成 512 维向量；1D-CNN 会沿波长方向卷积，尝试提取局部峰谷、斜率和干涉振荡特征。

输入原本是：

```text
x: [batch_size, 512]
```

进入 Conv1d 前会变成：

```text
x: [batch_size, 1, 512]
```

输出仍然是：

```text
d_pred: [batch_size, 2]
```

## 5. train_nn.py / train_nn_multilayer.py：普通 NN 如何训练

文件：

```text
src/train_nn.py
src/train_nn_multilayer.py
```

普通 NN 的训练流程是：

```text
输入光谱 R_input -> 网络 -> 预测厚度 d_pred
```

损失函数只有厚度监督项：

```text
L = L_thickness
```

厚度损失不是直接用 nm 单位计算，而是先归一化：

```text
d_norm = (d - d_min) / (d_max - d_min)
L_thickness = MSE(d_pred_norm, d_true_norm)
```

这样做的原因是：如果直接用 nm 计算 MSE，数值可能很大；而光谱 MSE 通常很小，不利于后面和 PINN 的光谱损失放在一起比较。

评估时会转换回 nm，输出：

```text
MAE_nm = mean(abs(d_pred - d_true))
relative_error = mean(abs(d_pred - d_true) / d_true)
```

双层膜中会分别计算：

```text
d_SiO2 MAE
d_TiO2 MAE
平均 MAE
```

## 6. train_pinn.py / stage3_bilayer_experiments.py：PINN 如何加入 TMM 光谱重构损失

文件：

```text
src/train_pinn.py
src/stage3_bilayer_experiments.py
```

PINN 比普通 NN 多了一步物理重构：

```text
R_input -> 网络 -> d_pred -> TMM -> R_recon
```

总损失是：

```text
L_total = L_thickness + alpha * L_spectrum
```

其中：

```text
L_thickness = MSE(d_pred_norm, d_true_norm)
L_spectrum  = MSE(R_recon, R_input)
```

`alpha` 是光谱重构损失的权重：

```text
alpha 较小：训练更接近普通 NN
alpha 较大：训练更强调 TMM 重构光谱要接近输入光谱
```

在 `stage3_bilayer_experiments.py` 中：

```python
alpha=None
```

表示普通 NN，只计算 `L_thickness`。

```python
alpha=1.0
```

表示 PINN，计算：

```text
L_total = L_thickness + 1.0 * L_spectrum
```

双层膜 PINN 的关键张量：

```text
x:       [batch_size, 512]  输入光谱 R_input
y:       [batch_size, 2]    真实厚度
pred:    [batch_size, 2]    预测厚度 d_pred
recon:   [batch_size, 512]  TMM 重构光谱 R_recon
```

## 7. evaluate 和实验脚本：指标、噪声鲁棒性和画图

当前评估逻辑主要分布在：

```text
src/evaluate.py
src/stage2_advanced_experiments.py
src/stage3_bilayer_experiments.py
src/stage3_bilayer_analysis.py
```

常用指标：

```text
MAE = mean(abs(d_pred - d_true))
spectrum_mse = mean((R_recon - R_input)^2)
relative_error = mean(abs(d_pred - d_true) / d_true)
```

双层膜中 `MAE` 会先对每层分别计算：

```text
mae_sio2_nm = mean(abs(d_SiO2_pred - d_SiO2_true))
mae_tio2_nm = mean(abs(d_TiO2_pred - d_TiO2_true))
mae_mean_nm = mean([mae_sio2_nm, mae_tio2_nm])
```

噪声鲁棒性实验的做法是：

```text
只对测试集输入光谱 R_input 加高斯噪声
真实厚度 thickness 不变
加噪后的反射率会 clip 到 [0, 1]
再分别评估 NN 和 PINN 的误差
```

常见输出图：

```text
prediction_scatter_nn_vs_pinn.png
```

显示预测厚度和真实厚度是否接近对角线。

```text
reconstruction_with_residual.png
```

上半部分显示：

```text
R_input
R_recon_NN
R_recon_PINN
```

下半部分显示：

```text
residual_NN = R_recon_NN - R_input
residual_PINN = R_recon_PINN - R_input
```

```text
alpha_sweep_mean_std.png
```

显示不同 `alpha` 下的平均 MAE，并用误差棒表示重复训练的波动。

```text
noise_robustness.png
```

显示不同噪声水平下 NN 和 PINN 的误差变化。

```text
sample_efficiency_mean_std.png
```

显示不同训练样本数量下 NN 和 PINN 的表现，误差棒表示重复训练的均值和标准差。

## 8. 读代码建议

建议按下面顺序读：

```text
1. src/materials.py
2. src/tmm_multilayer.py
3. src/dataset_multilayer.py
4. src/model.py
5. src/train_nn_multilayer.py
6. src/stage3_bilayer_experiments.py
7. src/stage3_bilayer_analysis.py
```

理解主线时可以先只看双层膜代码，因为双层膜已经包含后续多层膜扩展需要的大部分结构。
