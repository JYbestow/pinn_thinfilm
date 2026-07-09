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
阶段 3：双层膜 Air / SiO2 / TiO2 / Si 的通用多层膜 TMM、数据生成、NN/PINN 实验框架
```

后续还会继续做传统优化精修和真实场景验证。

## 物理模型

当前默认物理假设：

```text
入射方式：垂直入射
偏振：s 波
界面：光滑界面
模型：相干传递矩阵 TMM
单位：波长和膜厚统一使用 nm
暂不考虑：粗糙度 Rq、斜入射、p 波、s/p 平均
```

单层膜结构：

```text
Air / SiO2 / Si
```

双层膜结构：

```text
Air / SiO2 / TiO2 / Si
```

TMM 中使用的核心公式：

```text
r = (N1 - N2) / (N1 + N2)
t = 2 * N1 / (N1 + N2)
delta = 2 * pi * N * d / lambda
R = abs(r_total)^2
```

PINN 损失函数：

```text
L_total = L_thickness + alpha * L_spectrum
```

其中厚度损失在训练时使用归一化厚度：

```text
d_norm = (d - d_min) / (d_max - d_min)
```

评估时再换回 nm，输出 MAE 和相对误差。

## 材料折射率数据

正式实验推荐使用 `measure` 文件夹中的材料折射率表：

```text
../measure/SiO2.txt
../measure/Si.txt
../measure/TiO2-Rutile.txt
```

材料文件格式：

```text
Wavelength(nm)    n    k
```

程序会用 cubic spline 将材料表中的 `n(lambda)` 和 `k(lambda)` 插值到当前波长网格上。

如果不加 `--use-material-files`，程序会使用常数折射率作为快速 demo：

| 材料 | 默认 n | 默认 k | 用途 |
| --- | ---: | ---: | --- |
| Air | 1.0 | 0 | 空气近似 |
| SiO2 | 1.46 | 0 | 单层膜快速 demo |
| Si | 3.8 | 0.02 | 单层膜快速 demo |
| TiO2 | 2.4 | 0 | 双层膜快速 demo |

## 项目结构

```text
pinn_thinfilm/
|-- data/
|   |-- material_single/       # 使用材料文件生成的单层膜数据
|   |-- bilayer/               # 双层膜数据
|   `-- .gitkeep
|-- docs/
|   `-- PROJECT_LOG.md         # 项目阶段记录
|-- results/
|   |-- stage1/                # 阶段 1 输出
|   |-- stage2/                # 阶段 2 输出
|   |   `-- advanced/          # 阶段 2 增强实验输出
|   |-- bilayer/               # 阶段 3 双层膜输出
|   |-- bilayer_analysis/      # 阶段 3 双层膜进一步分析输出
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
|   `-- stage3_bilayer_analysis.py
`-- README.md
```

`data/` 和 `results/` 里的大文件不会提交到 GitHub，只保留 `.gitkeep` 用来显示目录结构。

## 安装依赖

建议先进入项目目录：

```powershell
cd D:\document\已用\学习资料\大三春夏\大三短学期生产实习\pinn_thinfilm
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

检查 GPU 是否可用：

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

如果输出类似下面这样，说明环境已经可以用 GPU 训练：

```text
2.8.0+cu128
True
NVIDIA GeForce RTX 5060 Laptop GPU
```

## 阶段 1：单层膜最小 demo

### 1. 生成单层膜仿真数据

快速 demo，使用常数折射率：

```bash
python src/dataset.py --output-dir data --num-samples 10000
```

正式实验，使用 `measure` 中的材料折射率表：

```bash
python src/dataset.py --output-dir data/material_single --num-samples 10000 --use-material-files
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
python src/dataset_multilayer.py --output-dir data/bilayer --num-samples 10000 --use-material-files
```

默认读取：

```text
../measure/SiO2.txt
../measure/TiO2-Rutile.txt
../measure/Si.txt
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
python src/stage3_bilayer_experiments.py --data-dir data/bilayer --results-dir results/bilayer --epochs 50 --repeats 3 --sample-epochs 50 --retrain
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
python src/stage3_bilayer_analysis.py --data-dir data/bilayer --results-dir results/bilayer_analysis --epochs 50 --sample-epochs 50 --arch-epochs 50 --range-epochs 50 --sample-repeats 3 --retrain
```

如果只是检查流程，可以先用较少 epoch：

```bash
python src/stage3_bilayer_analysis.py --data-dir data/bilayer --results-dir results/bilayer_analysis --epochs 5 --sample-epochs 5 --arch-epochs 5 --range-epochs 5 --sample-repeats 1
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

```text
阶段 4：双层膜系统实验，对比 NN / PINN、alpha、噪声、样本量
阶段 5：加入 scipy.optimize.least_squares，用 NN/PINN 结果作为传统优化初值
阶段 6：加入真实噪声、基线漂移、反射率缩放误差、材料 n/k 偏差和实测光谱验证
```
