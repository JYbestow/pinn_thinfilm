# 基于 PINN 的分光干涉薄膜厚度反演

这是一个使用 Python + PyTorch 实现的薄膜厚度反演 demo。项目思路是：

```text
膜厚 d -> TMM 正向模型 -> 反射率光谱 R(lambda)
反射率光谱 R(lambda) -> 神经网络 / PINN -> 预测膜厚 d_pred
预测膜厚 d_pred -> TMM 重构光谱 R_recon(lambda)
```

当前项目已经完成：

```text
阶段 1：单层膜 Air / SiO2 / Si 最小闭环 demo
阶段 2：单层膜 NN vs PINN 对比、alpha 实验、噪声实验、少样本实验、残差图
阶段 3：固定结构双层膜 Air / SiO2 / TiO2 / Si 实验，包括通用多层膜 TMM、材料 n/k cubic spline 插值、双层膜 NN/PINN、alpha sweep、噪声鲁棒性、光谱重构残差、少样本实验、MLP 与 1D-CNN 对比、不同厚度范围实验
阶段 4：新增固定周期多层膜 Air / (SiO2 / TiO2)^N / Si 实验脚本，优先支持 N=2 的 4 层膜验证
阶段 4 版本 A：新增周期膜共享厚度反演，只输出 [d_SiO2_shared, d_TiO2_shared]，用于通向 100 层周期膜
```

后续还会继续做传统优化精修和真实场景验证。

## 当前物理模型假设

当前 TMM 模型采用以下假设：

```text
1. 默认垂直入射，theta = 0
2. 当前只考虑 s 波
3. 界面为光滑平面，不考虑粗糙度 Rq 修正
4. 暂不考虑 p 波、s/p 平均、斜入射、非相干层和背面反射
5. 采用相干传递矩阵模型
6. 厚度和波长单位统一为 nm
7. 当前 TMM 只输出反射率 R，后续如有需要再扩展透射率 T
```

光滑界面的 Fresnel 系数：

```text
r = (N1 - N2) / (N1 + N2)
t = 2 * N1 / (N1 + N2)
```

传播相位：

```text
delta = 2 * pi * N * d / lambda
```

传播矩阵：

```text
P = [[exp(-1j * delta), 0],
     [0, exp(1j * delta)]]
```

总矩阵、反射系数和反射率：

```text
M = I0 * P1 * I1 * P2 * ... * PN * IN
r_total = M[1,0] / M[0,0]
R = abs(r_total)^2
```

## 材料折射率处理

正式实验默认使用仓库内 `materials/` 文件夹中的材料折射率表：

```text
materials/SiO2.txt
materials/Si.txt
materials/TiO2-Rutile.txt
```

本仓库默认包含常用材料文件，位于 `materials/` 目录。用户也可以使用 `--material-dir` 指定其他材料目录。

材料目录结构：

```text
materials/
|-- SiO2.txt
|-- Si.txt
`-- TiO2-Rutile.txt
```

材料文件通常包含：

```text
lambda, n, k
```

程序会分别对 `n(lambda)` 和 `k(lambda)` 做 cubic spline 插值，得到：

```text
N(lambda) = n(lambda) + 1j * k(lambda)
```

该复折射率会在 TMM 的每个波长点被调用。空气可以作为常数折射率处理：

```text
N_air = 1
```

常数折射率只适合作为快速 demo fallback。后续多层膜仿真应优先使用材料数据库插值后的 n/k 数据。

| 材料 | 默认 n | 默认 k | 用途 |
| --- | ---: | ---: | --- |
| Air | 1.0 | 0 | 空气近似 |
| SiO2 | 1.46 | 0 | 单层膜快速 demo |
| Si | 3.8 | 0.02 | 单层膜快速 demo |
| TiO2 | 2.4 | 0 | 双层膜快速 demo |

## 实验配置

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
| 默认 learning rate | 1e-3 |
| optimizer | Adam |
| 阶段 2 基础 alpha | 0, 0.01, 0.1, 1, 10 |
| 阶段 2/3 增强 alpha sweep | 0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1 |
| 重复训练 | alpha sweep 和少样本实验可重复训练，记录均值和标准差 |
| 噪声实验 | 只对测试集输入光谱加高斯噪声，加噪后 clip 到 [0,1] |
| 实测光谱验证 | 待补充 |

## NN、PINN、MLP、1D-CNN 定义

| 名称 | 含义 |
| --- | --- |
| NN | 普通神经网络，只使用厚度监督损失 |
| PINN | 物理信息神经网络，在厚度监督损失基础上加入 TMM 光谱重构损失 |
| MLP | 多层感知机，全连接网络，将整条光谱作为向量输入 |
| 1D-CNN | 一维卷积网络，沿波长方向提取局部峰谷、斜率和振荡特征 |

普通 NN：

```text
L = L_thickness
```

PINN：

```text
L_total = L_thickness + alpha * L_spectrum
```

其中：

```text
L_thickness = MSE(d_pred_norm, d_true_norm)
L_spectrum = MSE(R_recon, R_input)
d_norm = (d - d_min) / (d_max - d_min)
```

厚度损失使用归一化厚度计算，评估时再转换回 nm 输出 MAE。

## 项目结构

```text
pinn_thinfilm/
|-- materials/
|   |-- SiO2.txt
|   |-- Si.txt
|   `-- TiO2-Rutile.txt
|-- data/
|   |-- material_single/       # 使用材料文件生成的单层膜数据
|   |-- bilayer/               # 双层膜数据
|   `-- .gitkeep
|-- docs/
|   |-- PROJECT_LOG.md         # 项目阶段记录
|   `-- CODE_WALKTHROUGH.md    # 核心代码中文导读
|-- results/
|   |-- stage1/                # 阶段 1 输出
|   |-- stage2/                # 阶段 2 输出
|   |   `-- advanced/          # 阶段 2 增强实验输出
|   |-- bilayer/               # 阶段 3 双层膜输出
|   |-- bilayer_analysis/      # 阶段 3 双层膜进一步分析输出
|   |-- multilayer/            # 阶段 4 多层固定结构输出
|   |-- periodic_shared/       # 阶段 4 版本 A：周期共享厚度输出
|   `-- .gitkeep
|-- src/
|   |-- tmm.py                 # 单层膜 TMM
|   |-- tmm_multilayer.py      # 通用多层膜 TMM
|   |-- materials.py           # 材料 n/k 文件读取与插值
|   |-- dataset.py             # 单层膜数据生成
|   |-- dataset_multilayer.py  # 双层膜数据生成
|   |-- model.py               # MLP 模型
|   |-- train_nn.py            # 单层膜普通 NN 训练
|   |-- train_pinn.py          # 单层膜 PINN 训练
|   |-- evaluate.py            # 单层膜 NN/PINN 评估
|   |-- stage2_experiments.py  # 阶段 2 基础实验
|   |-- stage2_advanced_experiments.py
|   |-- train_nn_multilayer.py
|   |-- stage3_bilayer_experiments.py
|   |-- stage3_bilayer_analysis.py
|   |-- stage4_multilayer_experiments.py
|   `-- stage4_periodic_shared_experiments.py
`-- README.md
```

`data/` 和 `results/` 里的大文件不会提交到 GitHub，只保留 `.gitkeep` 用来显示目录结构。

## 安装依赖

建议先进入项目目录。如果项目放在其他目录，请先 `cd` 到自己的项目根目录。

```powershell
cd pinn_thinfilm
```

推荐使用项目内虚拟环境：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

安装基础依赖：

```powershell
pip install numpy matplotlib scikit-learn tqdm scipy
```

安装 CUDA 版 PyTorch：

```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

如果没有 NVIDIA GPU 或 CUDA 环境，可以安装 CPU 版 PyTorch：

```powershell
pip install torch torchvision torchaudio
```

也可以参考 PyTorch 官网，根据自己的 CUDA/CPU 环境选择安装命令。

检查 GPU 是否可用：

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

如果 CUDA 可用，会输出 `True` 和当前 GPU 名称；如果输出 `False`，则当前环境会使用 CPU。

## 推荐运行顺序

1. 创建虚拟环境并安装依赖。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install numpy matplotlib scikit-learn tqdm scipy
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

2. 运行快速冒烟测试，确认代码链路正常。

```bash
python src/dataset.py --output-dir data_smoke --num-samples 120
python src/stage2_experiments.py --data-dir data_smoke --results-dir results_smoke/stage2 --epochs 1 --batch-size 32 --retrain
```

3. 生成单层膜数据。

```bash
python src/dataset.py --output-dir data/material_single --num-samples 10000 --use-material-files --material-dir materials
```

4. 运行阶段 2 单层膜增强实验。

```bash
python src/stage2_advanced_experiments.py --data-dir data/material_single --results-dir results/stage2/advanced --epochs 50 --sample-epochs 50 --repeats 3 --sample-repeats 1 --retrain
```

5. 生成双层膜数据。

```bash
python src/dataset_multilayer.py --output-dir data/bilayer --num-samples 10000 --use-material-files --material-dir materials
```

6. 运行阶段 3 双层膜主实验。

```bash
python src/stage3_bilayer_experiments.py --data-dir data/bilayer --results-dir results/bilayer --material-dir materials --epochs 50 --repeats 3 --sample-epochs 50 --retrain
```

7. 运行阶段 3 双层膜分析实验。

```bash
python src/stage3_bilayer_analysis.py --data-dir data/bilayer --results-dir results/bilayer_analysis --material-dir materials --epochs 50 --sample-epochs 50 --arch-epochs 50 --range-epochs 50 --sample-repeats 3 --retrain
```

8. 运行阶段 4 多层固定结构实验，先检查 N=2 的 4 层膜。

```bash
python src/stage4_multilayer_experiments.py --results-dir results/multilayer --material-dir materials --num-periods 2 --epochs 50 --retrain
```

9. 运行阶段 4 版本 A：周期膜共享厚度实验。

```bash
python src/stage4_periodic_shared_experiments.py --results-dir results/periodic_shared_alpha1e-4 --material-dir materials --alpha 1e-4 --warmup-epochs 20 --epochs 50 --batch-size 256 --scaling-periods "1,2,5,10,25,50" --retrain
```

10. 查看阶段记录和输出图表。

```text
docs/PROJECT_LOG.md
docs/CODE_WALKTHROUGH.md
results/
```

## 阶段 1：单层膜最小 demo

### 1. 生成单层膜仿真数据

快速 demo，使用常数折射率：

```bash
python src/dataset.py --output-dir data --num-samples 10000
```

正式实验，使用 `materials` 中的材料折射率表：

```bash
python src/dataset.py --output-dir data/material_single --num-samples 10000 --use-material-files --material-dir materials
```

如果使用 `data/material_single`，后面的 `--data-dir` 也要改成 `data/material_single`。

### 2. 训练普通 NN

```bash
python src/train_nn.py --data-dir data --results-dir results/stage1 --epochs 100
```

### 3. 训练 PINN

```bash
python src/train_pinn.py --data-dir data --results-dir results/stage1 --epochs 100 --alpha 1.0
```

### 4. 评估 NN 和 PINN

```bash
python src/evaluate.py --data-dir data --results-dir results/stage1
```

阶段 1 主要输出：

```text
results/stage1/nn_model.pt
results/stage1/pinn_model.pt
results/stage1/nn_loss.png
results/stage1/pinn_loss.png
results/stage1/thickness_scatter.png
results/stage1/spectrum_reconstruction.png
```

## 阶段 2：单层膜完整实验

阶段 2 会自动完成：

```text
1. 画不同厚度下的 TMM 反射率光谱
2. 对比 NN 和 PINN 的厚度预测误差
3. 做 alpha 权重实验
4. 做噪声鲁棒性实验
5. 画真实厚度 vs 预测厚度散点图
6. 画输入光谱和重构光谱对比图
```

推荐运行：

```bash
python src/stage2_experiments.py --data-dir data --results-dir results/stage2 --epochs 100 --batch-size 128 --retrain
```

如果已经训练过模型，不想重新训练，可以去掉 `--retrain`：

```bash
python src/stage2_experiments.py --data-dir data --results-dir results/stage2
```

PowerShell 中建议写成一行，避免续行符出错：

```bash
python src/stage2_experiments.py --data-dir data --results-dir results/stage2 --epochs 100 --alphas "0,0.01,0.1,1,10" --noise-levels "0.01,0.03,0.05" --thicknesses "50,100,200,300,400,500"
```

阶段 2 主要输出：

```text
results/stage2/stage2_clean_metrics.csv
results/stage2/stage2_alpha_metrics.csv
results/stage2/stage2_noise_metrics.csv
results/stage2/stage2_tmm_spectra.png
results/stage2/stage2_alpha_metrics.png
results/stage2/stage2_thickness_scatter_nn_vs_pinn.png
results/stage2/stage2_spectrum_reconstruction_nn_vs_pinn.png
```

## 阶段 2 增强实验

增强实验主要用于更认真地观察 PINN 是否优于普通 NN：

```text
1. 厚度损失使用归一化 MSE
2. alpha sweep 每个 alpha 重复训练 3 次
3. 测试 0%、1%、3%、5%、10% 高斯噪声
4. 测试 100、500、1000、5000、10000 个训练样本
5. 增加光谱残差图
```

先用少量 epoch 检查流程：

```bash
python src/stage2_advanced_experiments.py --data-dir data --results-dir results/stage2/advanced --epochs 10 --sample-epochs 10 --repeats 3 --sample-repeats 1
```

正式运行：

```bash
python src/stage2_advanced_experiments.py --data-dir data --results-dir results/stage2/advanced --epochs 50 --sample-epochs 50 --repeats 3 --sample-repeats 1 --retrain
```

增强实验主要输出：

```text
results/stage2/advanced/alpha_sweep_mean_std.csv
results/stage2/advanced/alpha_sweep_mean_std.png
results/stage2/advanced/noise_robustness.csv
results/stage2/advanced/noise_robustness.png
results/stage2/advanced/sample_efficiency.csv
results/stage2/advanced/sample_efficiency.png
results/stage2/advanced/reconstruction_with_residual.png
```

目前单层膜实验的结论可以这样理解：

```text
单层膜只有一个未知厚度 d_SiO2，任务比较简单，普通 NN 已经能达到很高精度。
训练数据和 PINN 的物理约束都来自同一个 TMM，所以理想仿真数据下 PINN 不一定显著优于 NN。
PINN 的优势更可能体现在噪声、少样本、多层膜和传统优化初值场景中。
```

## 阶段 3：双层膜 Air / SiO2 / TiO2 / Si

双层膜需要同时反演两个厚度：

```text
[d_SiO2, d_TiO2]
```

厚度范围默认都是：

```text
50-500 nm
```

### 1. 生成双层膜数据

快速 demo，使用常数 TiO2 折射率：

```bash
python src/dataset_multilayer.py --output-dir data/bilayer --num-samples 10000
```

正式实验，使用材料折射率表：

```bash
python src/dataset_multilayer.py --output-dir data/bilayer --num-samples 10000 --use-material-files --material-dir materials
```

默认读取：

```text
materials/SiO2.txt
materials/TiO2-Rutile.txt
materials/Si.txt
```

### 2. 训练双层膜普通 NN

```bash
python src/train_nn_multilayer.py --data-dir data/bilayer --results-dir results/bilayer/nn_baseline --epochs 100
```

输出内容：

```text
d_SiO2 MAE
d_TiO2 MAE
平均 MAE
results/bilayer/nn_baseline/nn_multilayer.pt
results/bilayer/nn_baseline/nn_multilayer_loss.png
```

### 3. 运行双层膜完整实验

```bash
python src/stage3_bilayer_experiments.py --data-dir data/bilayer --results-dir results/bilayer --material-dir materials --epochs 50 --repeats 3 --sample-epochs 50 --retrain
```

阶段 3 主要输出：

```text
results/bilayer/nn_vs_pinn.csv
results/bilayer/alpha_sweep_raw.csv
results/bilayer/alpha_sweep_mean_std.csv
results/bilayer/alpha_sweep_mean_std.png
results/bilayer/noise_robustness.csv
results/bilayer/noise_robustness.png
results/bilayer/sample_efficiency.csv
results/bilayer/sample_efficiency.png
results/bilayer/reconstruction_with_residual.png
results/bilayer/models/
```

### 4. 运行双层膜进一步分析

该脚本用于补充阶段 3 的结果分析：

```text
1. 分别画 d_SiO2 和 d_TiO2 的 NN/PINN 预测散点图
2. 输出每层厚度误差分布直方图
3. 少样本实验每个样本数重复训练 3 次，输出均值和标准差
4. 比较 MLP 和 1D-CNN
5. 比较 50-300 nm、50-500 nm、100-1000 nm 三种厚度范围
```

推荐运行：

```bash
python src/stage3_bilayer_analysis.py --data-dir data/bilayer --results-dir results/bilayer_analysis --material-dir materials --epochs 50 --sample-epochs 50 --arch-epochs 50 --range-epochs 50 --sample-repeats 3 --retrain
```

如果只是检查流程，可以先用较少 epoch：

```bash
python src/stage3_bilayer_analysis.py --data-dir data/bilayer --results-dir results/bilayer_analysis --material-dir materials --epochs 5 --sample-epochs 5 --arch-epochs 5 --range-epochs 5 --sample-repeats 1
```

主要输出：

```text
results/bilayer_analysis/prediction_metrics.csv
results/bilayer_analysis/prediction_scatter_nn_vs_pinn.png
results/bilayer_analysis/error_histogram_nn_vs_pinn.png
results/bilayer_analysis/sample_efficiency_raw.csv
results/bilayer_analysis/sample_efficiency_mean_std.csv
results/bilayer_analysis/sample_efficiency_mean_std.png
results/bilayer_analysis/architecture_comparison.csv
results/bilayer_analysis/architecture_comparison.png
results/bilayer_analysis/thickness_range_metrics.csv
results/bilayer_analysis/thickness_range_comparison.png
results/bilayer_analysis/models/
```

阶段 3 当前结论：

| 模型 | alpha | d_SiO2 MAE (nm) | d_TiO2 MAE (nm) | 平均 MAE (nm) | 光谱 MSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLP-NN | - | 7.90 | 6.16 | 7.03 | 0.001872 |
| MLP-PINN | 1.0 | 7.14 | 5.25 | 6.20 | 0.001307 |

当前更准确的结论是：

```text
PINN 在当前双层膜默认范围和噪声实验中表现出一定优势，
但在少样本和大厚度范围场景下仍需优化。
```

补充观察：

```text
1. PINN 在 0%、1%、3%、5%、10% 噪声下平均 MAE 均低于 NN
2. PINN 的光谱重构残差小于 NN
3. 初版 1D-CNN 效果不如 MLP，需要继续优化结构
4. 100-1000 nm 大厚度范围下当前 PINN 配置效果变差，需要重新调参
```

## 阶段 4：多层固定结构 Air / (SiO2 / TiO2)^N / Si

阶段 4 从双层膜扩展到固定周期多层膜：

```text
Air / (SiO2 / TiO2)^N / Si
```

第一步优先验证 `N=2`，也就是 4 层膜：

```text
Air / SiO2 / TiO2 / SiO2 / TiO2 / Si
```

未知厚度为：

```text
[d1, d2, d3, d4]
```

其中 `--num-periods` 控制周期数：

```text
--num-periods 2   -> 4 层膜
--num-periods 5   -> 10 层膜
--num-periods 10  -> 20 层膜
```

脚本会自动构造材料序列：

```text
["SiO2", "TiO2", "SiO2", "TiO2", ...]
```

默认物理假设仍然是垂直入射、s 波、光滑界面、相干 TMM，不考虑粗糙度 Rq、p 波和 s/p 平均。

推荐先运行 4 层膜：

```bash
python src/stage4_multilayer_experiments.py --results-dir results/multilayer --material-dir materials --num-periods 2 --epochs 50 --retrain
```

如果只是检查流程，可以减少样本数和 epoch：

```bash
python src/stage4_multilayer_experiments.py --results-dir results_smoke/stage4 --material-dir materials --num-periods 2 --num-samples 200 --num-points 128 --epochs 1 --batch-size 32 --scaling-periods "1" --device cpu --retrain
```

主要输出：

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

层数递增实验默认比较：

```text
num_periods = 1, 2, 5, 10
膜层数 = 2, 4, 10, 20
```

并记录 NN 和 PINN 的平均 MAE、最大 MAE、光谱 MSE 和训练时间。现阶段不要直接做 100 层全参数版本，先确认 4 层、10 层、20 层的趋势。

### 阶段 4 版本 A：周期膜共享厚度反演

全参数多层膜脚本会让网络输出每一层的独立厚度。例如 20 层膜就需要输出 20 个厚度参数。当前实验已经能跑通，但 4 层膜平均 MAE 较高，10 层和 20 层平均 MAE 接近厚度范围中值误差，说明模型可能退化为预测厚度均值。因此现阶段不要直接做全参数 100 层。

版本 A 改为周期共享厚度：

```text
Air / (SiO2 / TiO2)^N / Si
```

网络只输出两个参数：

```text
[d_SiO2_shared, d_TiO2_shared]
```

送入 TMM 时再展开成：

```text
[d_SiO2, d_TiO2, d_SiO2, d_TiO2, ...]
```

例如 `N=10` 时，真实结构是 20 层膜，但反演参数仍然只有两个。这是通向 100 层周期膜的版本 A。

当前结论需要谨慎表述：

```text
alpha=1 会导致 PINN 在高周期数下明显退化。
alpha sweep 显示 N=5 和 N=10 下 alpha=1e-4 表现较好。
warm-up 后加入光谱损失时 loss 会出现突增，说明物理损失权重需要谨慎设置。
小 alpha + warm-up 可以缓解 PINN 退化问题，但优势仍需要重复实验确认。
```

后续周期共享厚度正式实验暂采用 `alpha=1e-4`、`warmup_epochs=20`。

正式周期数递增实验：

```bash
python src/stage4_periodic_shared_experiments.py --results-dir results/periodic_shared_alpha1e-4 --material-dir materials --alpha 1e-4 --warmup-epochs 20 --epochs 50 --batch-size 256 --scaling-periods "1,2,5,10,25,50" --retrain
```

如果要排查 PINN 退化问题，建议先检查共享厚度展开是否正确：

```bash
python src/stage4_periodic_shared_experiments.py --debug-expansion-only
```

期望看到类似：

```text
materials = ['SiO2', 'TiO2', 'SiO2', 'TiO2', 'SiO2', 'TiO2']
thickness_symbols = ['d_sio2', 'd_tio2', 'd_sio2', 'd_tio2', 'd_sio2', 'd_tio2']
```

如果只想单独看 N=10，可以运行：

```bash
python src/stage4_periodic_shared_experiments.py --results-dir results/periodic_shared --material-dir materials --num-periods 10 --epochs 50 --batch-size 256 --warmup-epochs 20 --retrain
```

PINN 训练会额外保存：

```text
results/periodic_shared/periods_{N}/pinn_loss_components.csv
results/periodic_shared/periods_{N}/pinn_loss_components.png
```

用于判断是厚度损失没有下降，还是光谱损失主导了训练。

周期共享厚度 alpha sweep 诊断：

```bash
python src/stage4_periodic_shared_experiments.py --results-dir results/periodic_shared --material-dir materials --run-alpha-sweep --sweep-periods "5,10" --warmup-epochs 20 --epochs 50 --batch-size 256 --retrain
```

输出：

```text
results/periodic_shared/alpha_sweep_periods_5.csv
results/periodic_shared/alpha_sweep_periods_5.png
results/periodic_shared/alpha_sweep_periods_10.csv
results/periodic_shared/alpha_sweep_periods_10.png
```

关键 alpha 重复实验，用于确认 `alpha=1e-4` 是否稳定：

```bash
python src/stage4_periodic_shared_experiments.py --results-dir results/periodic_shared_key_alpha_repeats --material-dir materials --run-key-alpha-repeats --repeat-periods "10" --key-alphas "0,1e-5,1e-4,1e-3" --repeats 3 --warmup-epochs 20 --epochs 50 --batch-size 256 --retrain
```

输出：

```text
results/periodic_shared_key_alpha_repeats/key_alpha_repeats_periods_10_raw.csv
results/periodic_shared_key_alpha_repeats/key_alpha_repeats_periods_10_mean_std.csv
results/periodic_shared_key_alpha_repeats/key_alpha_repeats_periods_10_mean_std.png
```

如果只是检查流程：

```bash
python src/stage4_periodic_shared_experiments.py --results-dir results_smoke/periodic_shared --material-dir materials --num-periods 2 --num-samples 200 --num-points 128 --epochs 1 --batch-size 32 --scaling-periods "1,2" --device cpu --retrain
```

主要输出：

```text
results/periodic_shared/period_scaling_metrics.csv
results/periodic_shared/period_scaling_mae.png
results/periodic_shared/periods_{N}/nn_vs_pinn.csv
results/periodic_shared/periods_{N}/prediction_scatter.png
results/periodic_shared/periods_{N}/reconstruction_with_residual.png
results/periodic_shared/periods_{N}/noise_robustness.csv
results/periodic_shared/periods_{N}/noise_robustness.png
results/periodic_shared/periods_{N}/pinn_loss_components.csv
results/periodic_shared/periods_{N}/pinn_loss_components.png
```

周期数递增实验默认比较：

```text
num_periods = 1, 2, 5, 10, 25, 50
膜层数 = 2, 4, 10, 20, 50, 100
```

该实验记录 `d_SiO2_shared MAE`、`d_TiO2_shared MAE`、平均 MAE、光谱 MSE 和训练时间。

## 当前问题和 TODO

当前主要问题：

```text
1. 实验主要基于仿真数据，实测数据尚未验证
2. 双层膜存在参数耦合，不同厚度组合可能产生相似光谱
3. 少样本条件下 PINN 优势不稳定
4. 1D-CNN 初版效果不如 MLP
5. 100-1000 nm 大厚度范围下需要重新搜索 alpha、训练轮数和网络结构
6. 扩展到 100 层时，TMM 计算效率、网络输出维度和反问题多解性会成为主要挑战
```

后续开发任务：

```text
1. 确认 TMM 实现为垂直入射、s 波、光滑界面版本
2. 检查材料 n/k cubic spline 插值是否正确
3. 保留 MLP-PINN 作为当前主线模型
4. 优化 1D-CNN 或尝试 CNN + MLP 混合结构
5. 对双层膜不同厚度范围重新做 alpha sweep
6. 扩展到 4 层、10 层周期膜
7. 设计 100 层周期结构版本 A：只反演 d_SiO2 和 d_TiO2 两个共享厚度
8. 实现 least_squares 优化精修模块
9. 后期准备未知层数模型接口
```

## 后续路线图

### 阶段 4：多层固定结构扩展

从 4 层、10 层、20 层、50 层逐步扩展到 100 层。

推荐结构：

```text
Air / (SiO2 / TiO2)^N / Si
```

100 层不要一开始直接做全参数版本，建议分三步：

```text
版本 A：100 层周期结构，只输出两个共享厚度参数 d_SiO2 和 d_TiO2
版本 B：100 层分组结构，例如分成 10 组或 20 组，每组共享厚度参数
版本 C：100 层全参数结构，网络输出 d1, d2, ..., d100
```

### 阶段 5：PINN 初值 + 传统优化精修

这一阶段用于对齐课题 PPT 中“深度学习初始结构估计 + 鲁棒优化精确求解”的路线，先用 `scipy.optimize.least_squares` 实现。

基本流程：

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

记录指标：

```text
优化后 MAE
迭代次数
失败率
计算时间
```

### 阶段 6：未知层数模型

后期可以先做层数分类，再用对应模型反演厚度。进一步可以考虑固定最大层数 `N_max=100`，让网络同时输出：

```text
thickness[100] + mask[100]
```

更高级的方向是序列模型，逐层输出材料类型、厚度和结束标志。

### 阶段 7：真实场景验证

后期加入更接近实测条件的误差来源：

```text
高斯噪声
基线漂移
反射率缩放误差
波长采样误差
材料 n/k 偏差
实测光谱验证
```

## 快速冒烟测试

如果只想确认代码能跑通，不关心精度：

```bash
python src/dataset.py --output-dir data_smoke --num-samples 120
python src/stage2_experiments.py --data-dir data_smoke --results-dir results_smoke/stage2 --epochs 1 --batch-size 32 --retrain
```

注意：1 个 epoch 只用于检查程序链路，误差通常会比较大。

## 常见问题

### PyCharm 提示没有配置 Python 解释器怎么办？

需要配置。否则 PyCharm 可能无法识别 `torch`、`numpy` 等依赖，也不能直接运行脚本。

本项目推荐选择项目内虚拟环境：

```text
pinn_thinfilm\.venv\Scripts\python.exe
```

### PowerShell 多行命令为什么报错？

PowerShell 的续行符是反引号：

```powershell
`
```

不是 CMD 里的 `^`。最简单的做法是直接复制 README 里的一整行命令运行。

### 为什么结果文件没有上传到 GitHub？

因为 `data/` 和 `results/` 里的数据、图片、模型权重都可能很大，已经被 `.gitignore` 忽略。GitHub 上只保留目录结构和代码。

### 后续阶段怎么推进？

详细后续计划见上面的“后续路线图”小节。
