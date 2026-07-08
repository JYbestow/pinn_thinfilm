# 基于 PINN 的分光干涉薄膜厚度反演 Demo

这是一个使用 Python + PyTorch 编写的最小示例，用于演示“基于物理信息神经网络 PINN 的分光干涉厚度反演”流程。

当前第一阶段只考虑单层膜结构：

```text
Air / SiO2 / Si
```

所有长度单位统一使用 `nm`。程序先用可微分的单层膜传递矩阵模型 TMM 生成仿真反射率光谱，然后分别训练普通神经网络和加入物理约束的 PINN，并比较两者在厚度反演和光谱重构上的表现。

## 物理参数

- Air：`n = 1.0`，`k = 0`
- SiO2：`n = 1.46`，`k = 0`
- Si 衬底：`n = 3.8`，`k = 0.02`
- 波长范围：`400-900 nm`
- 光谱点数：`512`
- SiO2 膜厚范围：`50-500 nm`
- 入射条件：正入射

## 项目结构

```text
pinn_thinfilm/
|-- data/
|-- results/
|-- src/
|   |-- tmm.py
|   |-- dataset.py
|   |-- model.py
|   |-- train_nn.py
|   |-- train_pinn.py
|   `-- evaluate.py
`-- README.md
```

各文件作用：

- `src/tmm.py`：单层膜 Air / SiO2 / Si 的 TMM 正向模型，输出反射率光谱 `R(lambda)`。
- `src/dataset.py`：随机采样膜厚并生成仿真数据集。
- `src/model.py`：简单 MLP 厚度反演网络。
- `src/train_nn.py`：训练普通神经网络，只使用厚度监督损失。
- `src/train_pinn.py`：训练 PINN，同时使用厚度损失和 TMM 光谱重构损失。
- `src/evaluate.py`：比较 NN 和 PINN 的预测误差、光谱重构误差和噪声鲁棒性。

## 安装依赖

建议在虚拟环境或 Conda 环境中安装：

```bash
pip install numpy matplotlib torch scikit-learn tqdm
```

## 生成仿真数据

在项目目录下运行：

```bash
cd pinn_thinfilm
python src/dataset.py --output-dir data --num-samples 10000
```

生成的数据会保存到 `data/`：

- `data/spectra.npy`：全部反射率光谱，形状为 `[num_samples, 512]`
- `data/thickness.npy`：全部膜厚标签，形状为 `[num_samples, 1]`
- `data/wavelength.npy`：波长数组，形状为 `[512]`
- `data/train.npz`：训练集
- `data/val.npz`：验证集
- `data/test.npz`：测试集

也可以生成带高斯噪声的数据：

```bash
python src/dataset.py --output-dir data_noisy_1pct --noise-level 0.01
```

其中 `0.01` 表示噪声标准差为 1% 反射率，结果会裁剪到 `[0, 1]`。

## 训练普通神经网络

```bash
python src/train_nn.py --data-dir data --results-dir results --epochs 100
```

普通 NN 的输入是反射率光谱 `R(lambda)`，输出是膜厚预测值 `d_pred`。

损失函数：

```text
L_thickness = MSE(d_pred, d_true)
```

输出文件：

- `results/nn_model.pt`：普通 NN 权重
- `results/nn_loss.png`：训练和验证损失曲线

终端会输出测试集：

- 厚度预测 MAE
- 厚度相对误差

## 训练 PINN

```bash
python src/train_pinn.py --data-dir data --results-dir results --epochs 100 --alpha 1.0
```

PINN 的流程：

```text
R_input -> MLP -> d_pred -> TMM(d_pred) -> R_recon
```

损失函数：

```text
L_total = L_thickness + alpha * L_spectrum
L_thickness = MSE(d_pred, d_true)
L_spectrum = MSE(R_recon, R_input)
```

其中 `alpha` 是光谱重构损失权重，默认值为 `1.0`。

输出文件：

- `results/pinn_model.pt`：PINN 权重
- `results/pinn_loss.png`：`L_total`、`L_thickness`、`L_spectrum` 等损失曲线

终端会输出测试集：

- 厚度预测 MAE
- 厚度相对误差
- 光谱重构 MSE

## 评估和对比

训练完普通 NN 和 PINN 后运行：

```bash
python src/evaluate.py --data-dir data --results-dir results
```

评估脚本会输出：

- 普通 NN 和 PINN 的厚度预测 MAE
- 普通 NN 和 PINN 的厚度相对误差
- 普通 NN 和 PINN 的光谱重构 MSE
- 1%、3%、5% 高斯噪声下的误差变化

同时会保存图像：

- `results/thickness_scatter.png`：预测厚度 vs 真实厚度散点图
- `results/spectrum_reconstruction.png`：输入光谱和重构光谱对比图

## 快速冒烟测试

如果只想确认代码链路能跑通，可以先用小数据和少量 epoch：

```bash
python src/dataset.py --output-dir data_smoke --num-samples 120
python src/train_nn.py --data-dir data_smoke --results-dir results_smoke --epochs 1 --batch-size 32 --device cpu
python src/train_pinn.py --data-dir data_smoke --results-dir results_smoke --epochs 1 --batch-size 32 --device cpu
python src/evaluate.py --data-dir data_smoke --results-dir results_smoke --batch-size 32 --device cpu
```

注意：1 个 epoch 只是用来检查程序是否能完整运行，误差通常会比较大；正式比较应使用完整数据和更多训练轮数。

## 后续扩展方向

当前 `src/tmm.py` 为了教学清晰，只实现了正入射单层膜。后续扩展到：

```text
Air / SiO2 / TiO2 / Si
```

时，可以把 TMM 改为多层膜特征矩阵连乘，并让网络输出两个受限厚度，例如：

```text
d_pred = [d_SiO2, d_TiO2]
```

然后分别对两个膜厚设置合理的取值范围。
