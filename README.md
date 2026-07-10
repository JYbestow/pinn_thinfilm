# 基于 PINN 的分光干涉薄膜厚度反演

本项目使用 **Python + PyTorch** 研究分光干涉薄膜厚度反演。核心思路是：先用传递矩阵法（Transfer Matrix Method, TMM）建立薄膜反射率光谱正向模型，再训练普通神经网络（NN）和加入物理约束的物理信息神经网络（PINN），比较二者在厚度反演、光谱重构和鲁棒性方面的表现。

项目按照由简单到复杂、由理想仿真到制程误差建模的路线推进：

```text
单层膜 -> 双层膜 -> 全参数多层膜 -> 周期共享厚度 -> 分组/分段先验
      -> NN/PINN 初值 + 优化精修 -> 100 层制程误差模型反演
      -> 20 层完全随机膜诊断 -> 多角度/多偏振观测
```

当前已经完成阶段 1、阶段 2、阶段 3、阶段 4A、阶段 4B、阶段 4C、阶段 5、阶段 6、阶段 7A-7D 以及阶段 8 的主要实验。最新结果表明：**共享厚度周期膜可学习，但全参数多层膜和分组厚度在输出维度增加后会快速出现均值/中点收缩；NN/PINN 初值 + least_squares 精修在双层膜和低周期数周期膜中有效；100 层膜在“已知设计 profile + 低维制程误差”下可有效反演，但复杂 random_filter_like 设计会明显增加难度；20 层完全随机膜在 30-70 nm 窄范围内可部分学习，但随层数或厚度范围增加会迅速接近 midpoint baseline。** 因此，当前路线不再直接冲 100 层完全随机厚度，而是先把 20 层随机膜、多角度/多偏振观测和制程误差模型作为主线。

---

## 1. 项目核心流程

整体数据流如下：

```text
真实膜厚 d_true
        ↓
TMM 正向模型
        ↓
反射率光谱 R_input(lambda)
        ↓
NN / PINN
        ↓
预测膜厚 d_pred
        ↓
TMM 光谱重构
        ↓
重构光谱 R_recon(lambda)
```

普通 NN 只要求预测膜厚接近真实膜厚：

```text
R_input(lambda) -> NN -> d_pred
```

PINN 在此基础上增加物理约束：

```text
R_input(lambda) -> PINN -> d_pred -> TMM -> R_recon(lambda)
```

也就是说，PINN 不仅要求 `d_pred` 接近真实膜厚，还要求由 `d_pred` 经过 TMM 重构出的光谱 `R_recon(lambda)` 接近输入光谱 `R_input(lambda)`。

---

## 2. 阶段概览

| 阶段 | 膜系结构 | 网络输出 | 状态 | 主要作用 |
| --- | --- | --- | --- | --- |
| 阶段 1 | `Air / SiO2 / Si` | `d_SiO2` | 已完成 | 跑通 TMM、NN、PINN 最小闭环 |
| 阶段 2 | `Air / SiO2 / Si` | `d_SiO2` | 已完成 | 单层膜系统实验：alpha、噪声、少样本、残差 |
| 阶段 3 | `Air / SiO2 / TiO2 / Si` | `[d_SiO2, d_TiO2]` | 已完成 | 双层膜 NN/PINN 对比，分析参数耦合 |
| 阶段 4A | `Air / (SiO2 / TiO2)^N / Si` | 每层独立厚度 | 已完成初步验证 | 证明全参数多层膜直接扩展困难 |
| 阶段 4B | `Air / (SiO2 / TiO2)^N / Si` | `[d_SiO2_shared, d_TiO2_shared]` | 已完成主要验证 | 验证 100 层周期共享厚度膜可学习 |
| 阶段 4C | `Air / (SiO2 / TiO2)^N / Si` | 分组共享厚度 | 已完成定位实验 | 发现多组厚度反演存在严重多参数耦合 |
| 阶段 5 | 双层膜；周期共享厚度膜 | NN/PINN 初值 + 优化后厚度 | 已完成主要实验 | 双层膜和低周期数周期膜精修有效；bilayer 中低噪声下仍有效 |
| 阶段 6 | `Air / (SiO2 / TiO2)^50 / Si` | 分段区间随机厚度 | 已完成 6A 与 6B fixed_range sweep | 确定单观测下分段数增加后的可反演边界 |
| 阶段 7 | `Air / (SiO2 / TiO2)^50 / Si` | 制程误差参数 | 已完成 7A-7D 和 alpha sweep | 反演材料 scale、linear drift、分段制程误差，并扩展到已知 design profile |
| 阶段 8 | `Air / (SiO2 / TiO2)^10 / Si` | 20 层独立随机厚度 | 已完成主线诊断 | 评估 20 层随机膜、厚度范围、R/T/RT、CNN、TNN/hybrid tandem 和 seed 稳定性 |
| 阶段 9 | 20 层随机膜 + 多角度/多偏振 | 20 层独立随机厚度 | 规划/开发中 | 验证真正增加观测信息是否能突破单观测瓶颈 |

阶段 4A、4B、4C 的区别如下：

| 对比项 | 阶段 4A：全参数多层膜 | 阶段 4B：周期共享厚度 | 阶段 4C：分组厚度 |
| --- | --- | --- | --- |
| 膜系结构 | `Air / (SiO2 / TiO2)^N / Si` | `Air / (SiO2 / TiO2)^N / Si` | `Air / (SiO2 / TiO2)^N / Si` |
| 输出参数 | 每一层独立厚度 | 只输出两个共享厚度 | 按组输出共享厚度 |
| 输出维度 | `2N` | `2` | `2 * num_groups` |
| 表达能力 | 最强 | 最弱 | 中间 |
| 可训练性 | 当前很难 | 当前较好 | 输出维度稍增即明显变难 |
| 当前结论 | 4 层以后误差明显增大 | 100 层共享厚度可学习 | `groups=2` 已明显退化，`groups>=5` 基本预测均值 |

---

## 3. 安装依赖

进入项目目录：

```powershell
cd pinn_thinfilm
```

创建并激活虚拟环境：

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

检查 GPU 是否可用：

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

---

## 4. 项目结构

```text
pinn_thinfilm/
|-- materials/
|   |-- SiO2.txt
|   |-- Si.txt
|   `-- TiO2-Rutile.txt
|-- data/
|   |-- material_single/
|   |-- bilayer/
|   `-- .gitkeep
|-- docs/
|   |-- PROJECT_LOG.md
|   `-- CODE_WALKTHROUGH.md
|-- results/
|   |-- stage1/
|   |-- stage2/
|   |-- bilayer/
|   |-- bilayer_analysis/
|   |-- multilayer/
|   |-- periodic_shared/
|   |-- periodic_shared_alpha1e-3/
|   |-- periodic_shared_period_repeats/
|   |-- periodic_shared_key_alpha_repeats/
|   |-- grouped_thickness/
|   |-- grouped_thickness_grid/
|   |-- stage5_refinement/
|   |-- stage5_refinement_period_sweep/
|   |-- stage5_refinement_noise/
|   |-- stage5_refinement_noise_loss_linear/
|   |-- stage5_refinement_noise_loss_soft_l1/
|   |-- stage5_refinement_noise_loss_huber/
|   |-- stage6_segmented_interval_random/
|   `-- .gitkeep
|-- src/
|   |-- tmm.py
|   |-- tmm_multilayer.py
|   |-- materials.py
|   |-- dataset.py
|   |-- dataset_multilayer.py
|   |-- model.py
|   |-- train_nn.py
|   |-- train_pinn.py
|   |-- evaluate.py
|   |-- stage2_experiments.py
|   |-- stage2_advanced_experiments.py
|   |-- train_nn_multilayer.py
|   |-- stage3_bilayer_experiments.py
|   |-- stage3_bilayer_analysis.py
|   |-- stage4_multilayer_experiments.py
|   |-- stage4_periodic_shared_experiments.py
|   |-- stage5_refinement_experiments.py
|   |-- stage6_segmented_interval_random_experiments.py
|   |-- stage7_process_error_experiments.py
|   |-- stage8_random_multilayer_experiments.py
|   `-- stage4_grouped_thickness_experiments.py
`-- README.md
```

说明：

```text
data/ 和 results/ 中的数据、图片、模型权重通常不提交到 GitHub。
仓库主要保留代码、文档、材料文件和必要的目录结构。
```

---

## 5. 物理模型假设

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

复折射率为：

```text
N(lambda) = n(lambda) + 1j * k(lambda)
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

总矩阵、反射系数和反射率为：

```text
M = I0 * P1 * I1 * P2 * ... * PN * IN
r_total = M[1,0] / M[0,0]
R = abs(r_total)^2
```

---

## 6. 材料折射率数据

正式实验默认使用 `materials/` 文件夹中的材料折射率表：

```text
materials/SiO2.txt
materials/Si.txt
materials/TiO2-Rutile.txt
```

材料文件通常包含三列：

```text
lambda, n, k
```

程序会分别对 `n(lambda)` 和 `k(lambda)` 做 cubic spline 插值，得到每个波长点上的复折射率：

```text
N(lambda) = n(lambda) + 1j * k(lambda)
```

空气作为常数折射率处理：

```text
N_air = 1
```

如果不使用材料文件，程序会使用常数折射率作为快速 demo fallback。但正式实验建议优先使用材料文件。


### 6.1 数据与材料文件审查结论

当前训练数据本质上是合成数据，来源链路为：

```text
materials/*.txt 材料 n/k 表 + 随机厚度参数 + TMM 正向仿真 -> 光谱数据
```

最近一次数据审查确认：训练集、验证集和测试集的光谱与标签没有发现错位；`tmm_multilayer.py` 与单层解析 TMM 在相同结构下误差约为 `1e-7` 量级；stage8 生成的测试光谱用对应厚度重新送入 TMM 可完全复现。

需要注意的科研可追溯性问题：

```text
1. materials/*.txt 目前缺少明确数据库条目、下载日期、版本或 DOI。
2. TiO2-Rutile 的 k 经 cubic spline 插值后出现极小负值，已做 k>=0 clamp 并输出 warning。
3. data/ 根目录中存在旧的常数折射率 fallback 数据，正式实验应优先使用材料文件重新生成或明确记录 --material-dir。
4. Stage 8 中的 T 基本等于 1-R，不能作为独立透射观测解释。
5. 后续正式实验建议保存 manifest.json，记录命令、seed、材料文件 hash、厚度范围、波长范围和是否使用材料文件。
```

---

## 7. 核心概念

| 名称 | 含义 |
| --- | --- |
| NN | 普通神经网络，只使用厚度监督损失 |
| PINN | 物理信息神经网络，在厚度监督损失基础上加入 TMM 光谱重构损失 |
| MLP | 多层感知机，全连接网络，将整条光谱作为向量输入 |
| 1D-CNN | 一维卷积网络，沿波长方向提取局部峰谷、斜率和振荡特征 |
| TMM 光谱重构 | 将网络预测厚度重新送入 TMM，得到 `R_recon` 并与输入光谱比较 |
| MAE | 平均绝对误差，表示预测厚度和真实厚度平均相差多少 nm |
| 光谱 MSE | 输入光谱和重构光谱的均方误差 |
| warm-up | 前若干 epoch 只训练厚度损失，之后再加入光谱损失 |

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
d_norm = (d - d_min) / (d_max - d_min)
```

厚度损失使用归一化厚度计算，评估时再转换回 nm 输出 MAE。

---

## 8. 默认实验配置

| 项目 | 当前设置 |
| --- | --- |
| 波长范围 | 400-900 nm |
| 光谱点数 | 512 点 |
| 波长采样 | `torch.linspace(400, 900, 512)`，不是 1 nm 间隔 |
| 单层膜结构 | `Air / SiO2 / Si` |
| 双层膜结构 | `Air / SiO2 / TiO2 / Si` |
| 周期膜结构 | `Air / (SiO2 / TiO2)^N / Si` |
| 厚度范围 | 默认 50-500 nm |
| 默认样本数 | 10000 |
| 数据划分 | 训练集 70%，验证集 15%，测试集 15% |
| learning rate | 1e-3 |
| optimizer | Adam |
| 常用 batch size | 256 |
| 阶段 4B/4C 常用 alpha | 1e-3 |
| 阶段 4B/4C 常用 warm-up | 20 epochs |
| 噪声实验 | 只对测试集输入光谱加高斯噪声，加噪后 clip 到 `[0,1]` |
| 实测光谱验证 | 待补充 |

---

## 9. 快速检查代码是否能跑

如果只想检查环境和基础链路，不关心精度，可以运行：

```bash
python src/dataset.py --output-dir data_smoke --num-samples 120
python src/stage2_experiments.py --data-dir data_smoke --results-dir results_smoke/stage2 --epochs 1 --batch-size 32 --retrain
```

阶段 4B 周期共享厚度脚本冒烟测试：

```bash
python src/stage4_periodic_shared_experiments.py --results-dir results_smoke/periodic_shared --material-dir materials --num-periods 2 --num-samples 200 --num-points 128 --epochs 1 --batch-size 32 --scaling-periods "1,2" --device cpu --retrain
```

阶段 4C 分组厚度脚本冒烟测试：

```bash
python src/stage4_grouped_thickness_experiments.py --results-dir results_smoke/grouped_thickness_grid --material-dir materials --run-period-group-grid --grid-periods "6,10" --grid-groups "1,2" --num-samples 200 --num-points 64 --alpha 1e-3 --warmup-epochs 1 --epochs 1 --batch-size 16 --device cpu --retrain
```

阶段 5 优化精修脚本冒烟测试：

```bash
python src/stage5_refinement_experiments.py --task bilayer --results-dir results_smoke/stage5_refinement --material-dir materials --data-dir data/bilayer --num-refine-samples 10 --max-nfev 50 --device cpu
```

阶段 5 周期数对比精修冒烟测试：

```bash
python src/stage5_refinement_experiments.py --task periodic_shared --run-period-sweep --sweep-periods "5,10" --results-dir results_smoke/stage5_refinement_period_sweep --material-dir materials --num-samples 500 --num-refine-samples 10 --num-points 128 --random-starts 2 --max-nfev 50 --loss soft_l1 --device cpu
```

阶段 6A 分段区间随机厚度脚本冒烟测试：

```bash
python src/stage6_segmented_interval_random_experiments.py --results-dir results_smoke/stage6_segmented_interval_random --material-dir materials --num-periods 50 --segment-intervals "50-100,100-150,150-200,200-250,250-300" --num-samples 300 --num-points 128 --epochs 2 --batch-size 32 --alpha 1e-3 --warmup-epochs 1 --device cpu --retrain
```

阶段 6B segment count sweep 冒烟测试：

```bash
python src/stage6_segmented_interval_random_experiments.py --results-dir results_smoke/stage6_segment_count_sweep --material-dir materials --num-periods 50 --run-segment-count-sweep --segment-counts "2,5" --interval-start 50 --interval-width 50 --num-samples 300 --num-points 128 --epochs 2 --batch-size 32 --alpha 1e-3 --warmup-epochs 1 --device cpu --retrain
```

---

## 10. 各阶段复现实验命令与结果

### 10.1 阶段 1：单层膜最小 demo

膜系结构：

```text
Air / SiO2 / Si
```

网络输出：

```text
d_SiO2
```

生成单层膜数据：

```bash
python src/dataset.py --output-dir data/material_single --num-samples 10000 --use-material-files --material-dir materials
```

训练普通 NN：

```bash
python src/train_nn.py --data-dir data/material_single --results-dir results/stage1 --epochs 100
```

训练 PINN：

```bash
python src/train_pinn.py --data-dir data/material_single --results-dir results/stage1 --epochs 100 --alpha 1.0
```

评估：

```bash
python src/evaluate.py --data-dir data/material_single --results-dir results/stage1
```

主要输出：

```text
results/stage1/nn_model.pt
results/stage1/pinn_model.pt
results/stage1/nn_loss.png
results/stage1/pinn_loss.png
results/stage1/thickness_scatter.png
results/stage1/spectrum_reconstruction.png
```

结果图：

![阶段 1 厚度预测散点](results/stage1/thickness_scatter.png)
![阶段 1 光谱重构](results/stage1/spectrum_reconstruction.png)

阶段 1 结论：

```text
单层膜最小闭环可以跑通，但任务较简单，只能证明流程可行。
```

---

### 10.2 阶段 2：单层膜系统实验

阶段 2 会在单层膜上系统比较 NN 和 PINN，包括 alpha sweep、噪声鲁棒性、少样本实验和光谱残差图。

运行增强实验：

```bash
python src/stage2_advanced_experiments.py --data-dir data/material_single --results-dir results/stage2/advanced --epochs 50 --sample-epochs 50 --repeats 3 --sample-repeats 1 --retrain
```

主要输出：

```text
results/stage2/advanced/alpha_sweep_mean_std.csv
results/stage2/advanced/alpha_sweep_mean_std.png
results/stage2/advanced/noise_robustness.csv
results/stage2/advanced/noise_robustness.png
results/stage2/advanced/sample_efficiency.csv
results/stage2/advanced/sample_efficiency.png
results/stage2/advanced/reconstruction_with_residual.png
```

结果图：

![阶段 2 alpha sweep](results/stage2/advanced/alpha_sweep_mean_std.png)
![阶段 2 噪声鲁棒性](results/stage2/advanced/noise_robustness.png)
![阶段 2 少样本实验](results/stage2/advanced/sample_efficiency.png)
![阶段 2 光谱重构残差](results/stage2/advanced/reconstruction_with_residual.png)

阶段 2 结论：

```text
单层膜只有一个未知厚度，任务较简单。普通 NN 在理想仿真数据上已经能达到较高精度。PINN 在噪声、少样本和光谱物理一致性方面有一定优势，但不一定显著优于 NN。
```

---

### 10.3 阶段 3：固定结构双层膜实验

膜系结构：

```text
Air / SiO2 / TiO2 / Si
```

网络输出：

```text
[d_SiO2, d_TiO2]
```

生成双层膜数据：

```bash
python src/dataset_multilayer.py --output-dir data/bilayer --num-samples 10000 --use-material-files --material-dir materials
```

运行双层膜主实验：

```bash
python src/stage3_bilayer_experiments.py --data-dir data/bilayer --results-dir results/bilayer --material-dir materials --epochs 50 --repeats 3 --sample-epochs 50 --retrain
```

运行双层膜分析实验：

```bash
python src/stage3_bilayer_analysis.py --data-dir data/bilayer --results-dir results/bilayer_analysis --material-dir materials --epochs 50 --sample-epochs 50 --arch-epochs 50 --range-epochs 50 --sample-repeats 3 --retrain
```

主要输出：

```text
results/bilayer/nn_vs_pinn.csv
results/bilayer/alpha_sweep_mean_std.csv
results/bilayer/noise_robustness.png
results/bilayer/reconstruction_with_residual.png
results/bilayer_analysis/prediction_scatter_nn_vs_pinn.png
results/bilayer_analysis/error_histogram_nn_vs_pinn.png
results/bilayer_analysis/architecture_comparison.png
results/bilayer_analysis/thickness_range_comparison.png
```

结果图：

![阶段 3 预测散点](results/bilayer_analysis/prediction_scatter_nn_vs_pinn.png)
![阶段 3 误差直方图](results/bilayer_analysis/error_histogram_nn_vs_pinn.png)
![阶段 3 噪声鲁棒性](results/bilayer/noise_robustness.png)
![阶段 3 光谱重构残差](results/bilayer/reconstruction_with_residual.png)
![阶段 3 网络结构对比](results/bilayer_analysis/architecture_comparison.png)
![阶段 3 厚度范围对比](results/bilayer_analysis/thickness_range_comparison.png)

阶段 3 代表性结果：

| 模型 | alpha | d_SiO2 MAE (nm) | d_TiO2 MAE (nm) | 平均 MAE (nm) | 光谱 MSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLP-NN | - | 7.90 | 6.16 | 7.03 | 0.001872 |
| MLP-PINN | 1.0 | 7.14 | 5.25 | 6.20 | 0.001307 |

阶段 3 结论：

```text
在双层膜 50-500 nm 范围内，MLP-PINN 相比 MLP-NN 有一定优势，平均 MAE 和光谱 MSE 均降低。噪声实验中 PINN 的鲁棒性也更好。但少样本和大厚度范围下优势仍不稳定，不能简单写成 PINN 全面优于 NN。
```

---

### 10.4 阶段 4A：全参数多层膜实验

膜系结构：

```text
Air / (SiO2 / TiO2)^N / Si
```

网络输出每一层独立厚度。例如：

```text
N = 2  -> 4 层膜  -> 输出 [d1, d2, d3, d4]
N = 10 -> 20 层膜 -> 输出 20 个厚度参数
```

运行 4 层膜实验：

```bash
python src/stage4_multilayer_experiments.py --results-dir results/multilayer --material-dir materials --num-periods 2 --epochs 50 --retrain
```

主要输出：

```text
results/multilayer/layer_scaling_metrics.csv
results/multilayer/layer_scaling_mae.png
results/multilayer/periods_2/nn_vs_pinn.csv
results/multilayer/periods_2/per_layer_mae.png
results/multilayer/periods_2/prediction_scatter_layers.png
results/multilayer/periods_2/reconstruction_with_residual.png
```

结果图：

![阶段 4A 层数递增 MAE](results/multilayer/layer_scaling_mae.png)
![阶段 4A 每层 MAE](results/multilayer/periods_2/per_layer_mae.png)
![阶段 4A 预测散点](results/multilayer/periods_2/prediction_scatter_layers.png)
![阶段 4A 光谱重构残差](results/multilayer/periods_2/reconstruction_with_residual.png)

阶段 4A 代表性结果：

| 膜层数 | NN 平均 MAE (nm) | PINN 平均 MAE (nm) | 现象 |
| ---: | ---: | ---: | --- |
| 2 | 7.89 | 6.46 | 仍可学习 |
| 4 | 72.04 | 94.64 | 误差显著增大 |
| 10 | 111.52 | 116.09 | 接近预测均值 |
| 20 | 112.21 | 117.32 | 基本退化 |

阶段 4A 结论：

```text
全参数多层膜已经跑通，但直接扩展效果不好。从 4 层开始误差显著增大，10 层和 20 层时 MAE 接近厚度范围中值误差，模型可能退化为预测厚度均值。因此暂不直接推进 100 层全参数反演。
```

---

### 10.5 阶段 4B：周期共享厚度实验

膜系结构仍然是：

```text
Air / (SiO2 / TiO2)^N / Si
```

但网络只输出两个共享厚度：

```text
[d_SiO2_shared, d_TiO2_shared]
```

送入 TMM 时展开为：

```text
[d_SiO2, d_TiO2, d_SiO2, d_TiO2, ...]
```

检查共享厚度展开是否正确：

```bash
python src/stage4_periodic_shared_experiments.py --debug-expansion-only
```

期望看到：

```text
materials = ['SiO2', 'TiO2', 'SiO2', 'TiO2', 'SiO2', 'TiO2']
thickness_symbols = ['d_sio2', 'd_tio2', 'd_sio2', 'd_tio2', 'd_sio2', 'd_tio2']
```

周期数递增实验：

```bash
python src/stage4_periodic_shared_experiments.py --results-dir results/periodic_shared_alpha1e-3 --material-dir materials --alpha 1e-3 --warmup-epochs 20 --epochs 50 --batch-size 256 --scaling-periods "1,2,5,10,25,50" --retrain
```

关键 alpha 重复实验：

```bash
python src/stage4_periodic_shared_experiments.py --results-dir results/periodic_shared_key_alpha_repeats --material-dir materials --run-key-alpha-repeats --repeat-periods "10" --key-alphas "0,1e-5,1e-4,1e-3" --repeats 3 --warmup-epochs 20 --epochs 50 --batch-size 256 --retrain
```

关键周期数重复实验：

```bash
python src/stage4_periodic_shared_experiments.py --results-dir results/periodic_shared_period_repeats --material-dir materials --run-period-repeats --repeat-periods "5,10,25,50" --repeat-alphas "0,1e-3" --repeats 3 --warmup-epochs 20 --epochs 50 --batch-size 256 --retrain
```

主要输出：

```text
results/periodic_shared_alpha1e-3/period_scaling_metrics.csv
results/periodic_shared_alpha1e-3/period_scaling_mae.png
results/periodic_shared_period_repeats/period_repeats_mean_std.csv
results/periodic_shared_period_repeats/period_repeats_mean_std.png
results/periodic_shared_key_alpha_repeats/key_alpha_repeats_periods_10_mean_std.csv
results/periodic_shared_key_alpha_repeats/key_alpha_repeats_periods_10_mean_std.png
```

结果图：

![阶段 4B 周期数递增 MAE](results/periodic_shared_alpha1e-3/period_scaling_mae.png)
![阶段 4B 关键 alpha 重复实验](results/periodic_shared_key_alpha_repeats/key_alpha_repeats_periods_10_mean_std.png)
![阶段 4B 关键周期数重复实验](results/periodic_shared_period_repeats/period_repeats_mean_std.png)
![阶段 4B PINN loss 组成](results/periodic_shared_alpha1e-3/periods_10/pinn_loss_components.png)

关键周期数重复实验结果：

| 周期数 N | 膜层数 | alpha=0 平均 MAE | alpha=1e-3 平均 MAE | 结论 |
| ---: | ---: | ---: | ---: | --- |
| 5 | 10 层 | 11.57 nm | 11.37 nm | alpha=1e-3 略优 |
| 10 | 20 层 | 13.30 nm | 12.72 nm | alpha=1e-3 更优，且更稳定 |
| 25 | 50 层 | 15.29 nm | 14.42 nm | alpha=1e-3 更优，且更稳定 |
| 50 | 100 层 | 15.94 nm | 17.27 nm | alpha=1e-3 变差 |

阶段 4B 结论：

```text
周期共享厚度实验表明，多周期膜在只输出两个共享厚度时可学习。早期 alpha=1 会导致 PINN 明显退化；小 alpha + warm-up 可以缓解该问题。alpha=1e-3 在 N=5、10、25 下有一定收益，但在 N=50 即 100 层周期膜下失效。因此，PINN 的优势具有明显周期数依赖性，不能写成“稳定优于 NN”。
```

---

### 10.6 阶段 4C：分组厚度实验

阶段 4C 是阶段 4B 和阶段 4A 之间的折中方案。

结构仍为：

```text
Air / (SiO2 / TiO2)^N / Si
```

但不再所有周期完全共享厚度，也不让每层完全独立，而是按组共享厚度。

例如：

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

检查分组厚度展开：

```bash
python src/stage4_grouped_thickness_experiments.py --debug-expansion-only --num-periods 6 --num-groups 3
```

单次正式实验示例：

```bash
python src/stage4_grouped_thickness_experiments.py --results-dir results/grouped_thickness --material-dir materials --num-periods 50 --num-groups 10 --alpha 1e-3 --warmup-epochs 20 --epochs 50 --batch-size 256 --retrain
```

period-group grid 定位实验：

```bash
python src/stage4_grouped_thickness_experiments.py --results-dir results/grouped_thickness_grid --material-dir materials --run-period-group-grid --grid-periods "10,20,50" --grid-groups "1,2,5,10" --alpha 1e-3 --warmup-epochs 20 --epochs 50 --batch-size 256 --retrain
```

主要输出：

```text
results/grouped_thickness_grid/period_group_grid_metrics.csv
results/grouped_thickness_grid/period_group_grid_mae.png
results/grouped_thickness_grid/period_group_grid_spectrum_mse.png
```

结果图：

![阶段 4C period-group grid MAE](results/grouped_thickness_grid/period_group_grid_mae.png)
![阶段 4C period-group grid 光谱 MSE](results/grouped_thickness_grid/period_group_grid_spectrum_mse.png)
![阶段 4C groups=10 预测散点](results/grouped_thickness/periods_50_groups_10/prediction_scatter_groups.png)
![阶段 4C groups=10 每组 MAE](results/grouped_thickness/periods_50_groups_10/group_mae.png)
![阶段 4C groups=10 PINN loss 组成](results/grouped_thickness/periods_50_groups_10/pinn_loss_components.png)
![阶段 4C groups=10 光谱重构残差](results/grouped_thickness/periods_50_groups_10/reconstruction_with_residual.png)

period-group grid 代表性结果：

| num_periods | 膜层数 | groups | 输出维度 | NN MAE | PINN MAE | 判断 |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 10 | 20 | 1 | 2 | 13.91 | 14.65 | 能学 |
| 10 | 20 | 2 | 4 | 94.98 | 94.98 | 明显变差 |
| 10 | 20 | 5 | 10 | 112.05 | 112.10 | 基本预测均值 |
| 10 | 20 | 10 | 20 | 112.23 | 112.25 | 基本预测均值 |
| 20 | 40 | 1 | 2 | 14.04 | 14.59 | 能学 |
| 20 | 40 | 2 | 4 | 94.79 | 95.32 | 明显变差 |
| 20 | 40 | 5 | 10 | 112.21 | 112.29 | 基本预测均值 |
| 50 | 100 | 1 | 2 | 15.47 | 15.54 | 能学 |
| 50 | 100 | 2 | 4 | 95.06 | 95.15 | 明显变差 |
| 50 | 100 | 5 | 10 | 112.20 | 112.38 | 基本预测均值 |
| 50 | 100 | 10 | 20 | 112.26 | 112.27 | 基本预测均值 |

阶段 4C 结论：

```text
阶段 4C 表明，分组厚度反演的主要瓶颈不是单纯的 100 层膜复杂度，而是输出参数增加导致的多参数耦合。groups=1 时模型在 20、40、100 层膜下均可学习；groups=2 时 MAE 已升至约 95 nm；groups=5/10 时 MAE 接近 112.5 nm，基本退化为预测均值。当前 MLP 和 alpha=1e-3 的 PINN 无法解决该多输出耦合问题。
```

---

### 10.7 阶段 5：NN/PINN 初值 + least_squares 优化精修

阶段 5 对齐“神经网络初值 + 传统优化精修”的工程思路。该阶段不再要求神经网络直接输出最终最精确厚度，而是验证神经网络能否为传统非线性最小二乘优化提供高质量初值。

基本流程：

```text
R_input(lambda)
    -> NN / PINN
    -> d_init
    -> least_squares
    -> d_refined
```

优化目标：

```text
min || TMM(d) - R_input ||^2
```

当前脚本：

```text
src/stage5_refinement_experiments.py
```

当前支持两个 2 参数任务：

```text
1. bilayer
   结构：Air / SiO2 / TiO2 / Si
   优化变量：[d_SiO2, d_TiO2]

2. periodic_shared
   结构：Air / (SiO2 / TiO2)^N / Si
   优化变量：[d_SiO2_shared, d_TiO2_shared]
```

比较的初值来源：

```text
midpoint_init：固定中间厚度 275 nm
random_init：随机厚度初值，可多次随机启动
nn_init：普通 NN 预测厚度
pinn_init：PINN 预测厚度
```

#### 10.7.1 bilayer 双层膜精修实验

正式实验命令：

```bash
python src/stage5_refinement_experiments.py --task bilayer --results-dir results/stage5_refinement --material-dir materials --data-dir data/bilayer --num-refine-samples 200 --random-starts 3 --max-nfev 200 --loss soft_l1
```

主要输出：

```text
results/stage5_refinement/bilayer/refinement_raw.csv
results/stage5_refinement/bilayer/refinement_summary.csv
results/stage5_refinement/bilayer/refinement_mae_comparison.png
results/stage5_refinement/bilayer/refinement_spectrum_mse_comparison.png
results/stage5_refinement/bilayer/nfev_comparison.png
results/stage5_refinement/bilayer/prediction_scatter_before_after.png
results/stage5_refinement/bilayer/example_reconstruction_before_after.png
```

结果图：

![阶段 5 bilayer MAE 精修对比](results/stage5_refinement/bilayer/refinement_mae_comparison.png)
![阶段 5 bilayer 光谱 MSE 精修对比](results/stage5_refinement/bilayer/refinement_spectrum_mse_comparison.png)
![阶段 5 bilayer 迭代次数对比](results/stage5_refinement/bilayer/nfev_comparison.png)
![阶段 5 bilayer 优化前后预测散点](results/stage5_refinement/bilayer/prediction_scatter_before_after.png)
![阶段 5 bilayer 优化前后光谱重构](results/stage5_refinement/bilayer/example_reconstruction_before_after.png)

代表性结果：

| 初值方法 | 优化前 MAE (nm) | 优化后 MAE (nm) | 优化前光谱 MSE | 优化后光谱 MSE | median nfev |
| --- | ---: | ---: | ---: | ---: | ---: |
| midpoint_init | 107.59 | 113.27 | 0.024661 | 0.007545 | 35.5 |
| random_init | 115.68 | 102.84 | 0.018139 | 0.004547 | 22.0 |
| nn_init | 11.06 | 1.98 | 0.003521 | 0.000062 | 6.0 |
| pinn_init | 11.24 | 1.59 | 0.003112 | 0.000070 | 6.0 |

结论：

```text
在 bilayer 双层膜任务中，NN/PINN 初值 + least_squares 精修非常有效。
NN 初值可将平均 MAE 从约 11.06 nm 降到 1.98 nm；
PINN 初值可将平均 MAE 从约 11.24 nm 降到 1.59 nm。
midpoint/random 初值不稳定，说明 least_squares 强烈依赖初值。
```

#### 10.7.2 periodic_shared N=50 精修实验

正式实验命令：

```bash
python src/stage5_refinement_experiments.py --task periodic_shared --results-dir results/stage5_refinement --material-dir materials --num-periods 50 --num-refine-samples 200 --random-starts 3 --max-nfev 200 --loss soft_l1
```

主要输出：

```text
results/stage5_refinement/periodic_shared_N50/refinement_raw.csv
results/stage5_refinement/periodic_shared_N50/refinement_summary.csv
results/stage5_refinement/periodic_shared_N50/refinement_mae_comparison.png
results/stage5_refinement/periodic_shared_N50/refinement_spectrum_mse_comparison.png
results/stage5_refinement/periodic_shared_N50/nfev_comparison.png
results/stage5_refinement/periodic_shared_N50/prediction_scatter_before_after.png
results/stage5_refinement/periodic_shared_N50/example_reconstruction_before_after.png
```

结果图：

![阶段 5 N=50 周期共享厚度 MAE 精修对比](results/stage5_refinement/periodic_shared_N50/refinement_mae_comparison.png)
![阶段 5 N=50 周期共享厚度光谱 MSE 精修对比](results/stage5_refinement/periodic_shared_N50/refinement_spectrum_mse_comparison.png)
![阶段 5 N=50 周期共享厚度预测散点](results/stage5_refinement/periodic_shared_N50/prediction_scatter_before_after.png)

在 N=50 的 100 层周期共享厚度任务中，NN/PINN 初值仍明显优于 midpoint/random 初值，但 least_squares 对厚度 MAE 的进一步改善非常有限。该现象说明，高周期数周期膜的光谱目标函数更复杂，局部极值和多解性会削弱传统光谱最小二乘精修的厚度收益。

#### 10.7.3 periodic_shared 周期数对比精修实验

正式实验命令：

```bash
python src/stage5_refinement_experiments.py --task periodic_shared --run-period-sweep --sweep-periods "5,10,25,50" --results-dir results/stage5_refinement_period_sweep --material-dir materials --num-refine-samples 200 --random-starts 3 --max-nfev 200 --loss soft_l1
```

主要输出：

```text
results/stage5_refinement_period_sweep/period_sweep_refinement_summary.csv
results/stage5_refinement_period_sweep/period_sweep_mae_comparison.png
results/stage5_refinement_period_sweep/period_sweep_spectrum_mse_comparison.png
results/stage5_refinement_period_sweep/period_sweep_nfev_comparison.png
results/stage5_refinement_period_sweep/period_sweep_improvement.png
```

结果图：

![阶段 5 周期数对比 MAE](results/stage5_refinement_period_sweep/period_sweep_mae_comparison.png)
![阶段 5 周期数对比光谱 MSE](results/stage5_refinement_period_sweep/period_sweep_spectrum_mse_comparison.png)
![阶段 5 周期数对比迭代次数](results/stage5_refinement_period_sweep/period_sweep_nfev_comparison.png)
![阶段 5 周期数对比 MAE 改善](results/stage5_refinement_period_sweep/period_sweep_improvement.png)

NN/PINN 初值的周期数对比结果：

| 周期数 N | 膜层数 | NN 初值 MAE | NN 精修后 MAE | PINN 初值 MAE | PINN 精修后 MAE | 结论 |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 5 | 10 | 12.55 | 3.44 | 12.16 | 3.09 | 精修非常有效 |
| 10 | 20 | 12.67 | 9.09 | 12.65 | 7.88 | 精修仍有效 |
| 25 | 50 | 14.29 | 13.76 | 13.91 | 13.34 | 精修效果明显变弱 |
| 50 | 100 | 16.11 | 16.04 | 15.39 | 15.27 | 厚度精修基本失效 |

阶段 5 结论：

```text
1. NN/PINN 初值 + least_squares 在 bilayer 和低周期数周期膜中有效。
2. bilayer 中，MAE 可由约 11 nm 降到 1-2 nm。
3. periodic_shared N=5 中，MAE 可由约 12 nm 降到约 3 nm。
4. periodic_shared N=10 中，精修仍有价值，但改善幅度下降。
5. periodic_shared N=25 和 N=50 中，精修对厚度 MAE 的改善很小。
6. midpoint/random 初值整体不稳定，说明传统优化强烈依赖初值。
7. 神经网络的作用可以从“直接输出最终膜厚”扩展为“为传统优化提供高质量初值”。
8. 光谱 MSE 降低不一定保证厚度 MAE 大幅降低，尤其在高周期数周期膜中更明显。
```


---

#### 10.7.4 bilayer 噪声条件下的精修实验

前面的 bilayer 精修结果是在无噪声、同一 TMM 模型生成和拟合的理想条件下得到的。为了判断 `NN/PINN 初值 + least_squares` 在非理想输入下是否仍然有效，新增 bilayer 噪声 sweep：只对测试集输入光谱加高斯噪声，厚度真值不变，NN/PINN 初值和 `least_squares` 优化目标都使用加噪后的光谱。

噪声构造：

```text
R_noisy = R_clean + noise_level * randn_like(R_clean)
R_noisy = clip(R_noisy, 0, 1)
```

测试噪声水平：

```text
noise_level = 0, 0.01, 0.03, 0.05, 0.10
```

smoke test：

```bash
python src/stage5_refinement_experiments.py --task bilayer --run-noise-sweep --noise-levels "0,0.03" --results-dir results_smoke/stage5_refinement_noise --material-dir materials --data-dir data/bilayer --num-refine-samples 10 --random-starts 2 --max-nfev 50 --loss soft_l1 --device cpu
```

正式实验：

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

![阶段 5 bilayer 噪声精修 MAE 对比](results/stage5_refinement_noise/bilayer_noise/noise_sweep_mae_comparison.png)
![阶段 5 bilayer 噪声精修光谱 MSE 对比](results/stage5_refinement_noise/bilayer_noise/noise_sweep_spectrum_mse_comparison.png)
![阶段 5 bilayer 噪声精修迭代次数对比](results/stage5_refinement_noise/bilayer_noise/noise_sweep_nfev_comparison.png)
![阶段 5 bilayer 噪声精修 MAE 改善](results/stage5_refinement_noise/bilayer_noise/noise_sweep_improvement.png)

若需要展示高噪声下的具体散点和光谱重构，可使用：

![阶段 5 bilayer 10% 噪声优化前后预测散点](results/stage5_refinement_noise/bilayer_noise/noise_0p10/prediction_scatter_before_after.png)
![阶段 5 bilayer 10% 噪声优化前后光谱重构](results/stage5_refinement_noise/bilayer_noise/noise_0p10/example_reconstruction_before_after.png)

NN/PINN 初值在不同噪声水平下的结果：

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

噪声精修实验结论：

```text
1. bilayer 噪声条件下，NN/PINN 初值 + least_squares 仍然有效。
2. 0-3% 噪声下，NN/PINN 精修后 MAE 仍可保持在约 1.6-3.2 nm。
3. 5% 噪声下，精修后 MAE 上升到约 7 nm，但仍明显优于精修前。
4. 10% 噪声下，精修后误差明显增大；NN 为 22.38 nm，PINN 为 16.30 nm。
5. PINN 初值在 10% 高噪声下优于 NN 初值，说明物理约束训练可能提升初值的噪声鲁棒性。
6. midpoint/random 初值精修后仍在 100 nm 量级，说明传统优化高度依赖高质量初值。
7. 所有初值的光谱 MSE 在精修后均下降，但高噪声下厚度 MAE 仍会升高，说明纯光谱最小二乘可能受到噪声干扰。
```

---

#### 10.7.5 bilayer 10% 高噪声下的 least_squares loss 对比

上一节表明，10% 高噪声下 bilayer 精修误差明显升高。为了判断是否可以通过更换 `least_squares` 的 loss 提高鲁棒性，进一步比较：

```text
linear
soft_l1
huber
```

PowerShell 合并运行命令：

```powershell
foreach ($loss in @("linear","soft_l1","huber")) { python src/stage5_refinement_experiments.py --task bilayer --run-noise-sweep --noise-levels "0.10" --results-dir "results/stage5_refinement_noise_loss_$loss" --material-dir materials --data-dir data/bilayer --num-refine-samples 200 --random-starts 3 --max-nfev 200 --loss $loss; if ($LASTEXITCODE -ne 0) { Write-Host "实验失败: $loss"; exit $LASTEXITCODE } }
```

结果路径：

```text
results/stage5_refinement_noise_loss_linear/bilayer_noise/noise_sweep_refinement_summary.csv
results/stage5_refinement_noise_loss_soft_l1/bilayer_noise/noise_sweep_refinement_summary.csv
results/stage5_refinement_noise_loss_huber/bilayer_noise/noise_sweep_refinement_summary.csv
```

结果图：

![阶段 5 10% 噪声 linear loss MAE 对比](results/stage5_refinement_noise_loss_linear/bilayer_noise/noise_sweep_mae_comparison.png)
![阶段 5 10% 噪声 soft_l1 loss MAE 对比](results/stage5_refinement_noise_loss_soft_l1/bilayer_noise/noise_sweep_mae_comparison.png)
![阶段 5 10% 噪声 huber loss MAE 对比](results/stage5_refinement_noise_loss_huber/bilayer_noise/noise_sweep_mae_comparison.png)

必要时可补充光谱 MSE 和迭代次数图：

![阶段 5 10% 噪声 linear loss 光谱 MSE 对比](results/stage5_refinement_noise_loss_linear/bilayer_noise/noise_sweep_spectrum_mse_comparison.png)
![阶段 5 10% 噪声 soft_l1 loss 光谱 MSE 对比](results/stage5_refinement_noise_loss_soft_l1/bilayer_noise/noise_sweep_spectrum_mse_comparison.png)
![阶段 5 10% 噪声 huber loss 光谱 MSE 对比](results/stage5_refinement_noise_loss_huber/bilayer_noise/noise_sweep_spectrum_mse_comparison.png)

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

loss 对比结论：

```text
1. linear、soft_l1 和 huber 的结果非常接近。
2. soft_l1 仅在 NN 初值下略优，NN 精修后 MAE 为 22.38 nm；linear/huber 为 22.88 nm。
3. PINN 初值下三种 loss 几乎完全一致，精修后 MAE 均约为 16.30 nm。
4. midpoint/random 初值仍在 100 nm 量级，说明高噪声下传统优化仍强烈依赖初值质量。
5. 这组实验没有证明 huber 或 soft_l1 显著优于 linear；当前 10% 高斯噪声下，主要瓶颈不是 loss 类型，而是噪声导致的目标函数偏移和初值质量。
6. PINN 初值在三种 loss 下均明显优于 NN 初值，是高噪声条件下更值得强调的结果。
```

---

### 10.8 阶段 6：100 层膜分段区间随机厚度反演

阶段 6 根据师兄建议，测试一种比阶段 4C 更强先验的 100 层膜随机厚度任务。阶段 4C 中每组厚度都在 `50-500 nm` 大范围随机，输出维度增加后很快退化；阶段 6 改为每个分段只在指定小区间内随机，并必须与 `segment_midpoint_baseline` 对比。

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

判断原则：

```text
1. midpoint baseline 表示只预测每个 segment 区间中点。
2. 若 NN/PINN 明显低于 midpoint baseline，说明模型从光谱中学到了区间内部厚度信息。
3. 若 NN/PINN 接近 midpoint baseline，说明模型主要利用了区间先验。
4. pred_std / true_std 和 Pearson correlation 是判断中点收缩的关键指标。
```

#### 阶段 6A：segments=5、interval width=50 nm

阶段 6A 已完成 `segments=5`、`interval width=50 nm` 的正式实验。每个区间宽度为 `50 nm`，只预测区间中点的理论 MAE 为：

```text
50 / 4 = 12.5 nm
```

正式结果：

| 方法 | 平均 MAE | 相比 midpoint baseline 改善 |
| --- | ---: | ---: |
| segment midpoint baseline | 约 12.49 nm | 0 |
| MLP-NN | 约 10.97 nm | 约 1.52 nm |
| MLP-PINN | 约 11.80 nm | 约 0.69 nm |

阶段 6A 说明 MLP-NN 略优于分段中点 baseline，模型从光谱中学到了一部分区间内部厚度信息；MLP-PINN 也略优于 baseline，但差于 MLP-NN。进一步分析发现改善主要来自 TiO2，SiO2 基本接近 midpoint baseline。预测散点仍呈现明显分段水平带，说明模型仍有向区间中点收缩的趋势。

#### 阶段 6B：fixed_range segment count sweep

早期 `consecutive_width` sweep 中，`segments=10` 会生成 `500-550 nm` 区间，超出默认 `50-500 nm` 厚度范围。为避免该问题，后续采用 `fixed_range` 模式：固定总范围为 `50-500 nm`，并按 `num_segments` 均匀切分。

`fixed_range` 设置：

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

阶段 6B 结论：

```text
1. segments=2 时，NN/PINN 明显优于 midpoint baseline，说明强分段先验下 100 层膜可反演。
2. segments=5 时，NN/PINN 只有有限改善，已经出现明显中点收缩。
3. segments=10 时，NN/PINN 与 midpoint baseline 基本相同，correlation 接近 0，pred_std/true_std 接近 0，说明模型几乎不能识别每个 segment 内部随机厚度变化。
4. fixed_range 修正后 segments=10 仍然退化，说明退化主要来自输出维度增加和多参数耦合，而不是此前 500-550 nm 区间越界造成的假象。
5. 当前单角度反射率 + MLP/PINN 框架的可行边界大致在 segments=2 到 segments=5 之间；继续增加分段数不是主线，应转向更现实的制程误差模型或多观测输入。
```

运行 fixed_range 正式实验：

```bash
python src/stage6_segmented_interval_random_experiments.py --results-dir results/stage6_segment_count_sweep_fixed_range --material-dir materials --num-periods 50 --run-segment-count-sweep --segment-counts "2,5,10" --interval-start 50 --interval-end 500 --interval-mode fixed_range --num-samples 10000 --num-points 512 --epochs 50 --batch-size 256 --alpha 1e-3 --warmup-epochs 20 --retrain
```

主要输出：

```text
results/stage6_segment_count_sweep_fixed_range/segment_count_sweep_summary.csv
results/stage6_segment_count_sweep_fixed_range/segment_count_sweep_mae.png
results/stage6_segment_count_sweep_fixed_range/segment_count_sweep_improvement.png
results/stage6_segment_count_sweep_fixed_range/segment_count_sweep_relative_mae.png
results/stage6_segment_count_sweep_fixed_range/segment_count_sweep_std_ratio.png
results/stage6_segment_count_sweep_fixed_range/segment_count_sweep_corr.png
results/stage6_segment_count_sweep_fixed_range/segment_count_sweep_material_mae.png
```

---

### 10.9 阶段 7：100 层制程误差模型反演

阶段 7 的目标是让研究更贴近真实薄膜制备过程。真实 100 层多层膜通常不是每层在大范围内完全独立随机，而是围绕设计厚度产生制程误差。更合理的建模方式是：

```text
d_actual = d_design * process_error
```

因此阶段 7 不再继续盲目增加随机厚度分段数，而是把 100 层膜厚度建模为：

```text
已知设计厚度 profile
        ↓
制程误差参数
        ↓
实际 100 层厚度
        ↓
TMM 反射率光谱
        ↓
NN / PINN 反演制程误差参数
```

膜系结构仍为：

```text
Air / (SiO2 / TiO2)^50 / Si
```

当前阶段 7 仍为单观测版本，即只使用垂直入射反射率 `R(lambda)`，尚未引入多角度、多偏振或透射率。

---

#### 10.9.1 阶段 7A：material_scale

`material_scale` 模拟两种材料整体沉积速率偏差。网络输出：

```text
[s_SiO2, s_TiO2]
```

物理定义为：

```text
d_SiO2_actual = d_SiO2_design * s_SiO2
d_TiO2_actual = d_TiO2_design * s_TiO2
```

该任务对应真实制备中的材料沉积速率标定误差。阶段 7A 结果显示，当 scale 范围为 `0.90-1.10` 时，baseline thickness MAE 约为 `6.17 nm`，MLP-NN 降至约 `0.81 nm`，MLP-PINN 约为 `0.88 nm`。NN/PINN 的平均 Pearson correlation 均约为 `0.983`，`pred_std/true_std` 接近 1，说明模型没有出现均值塌缩，能够有效恢复材料整体 scale 误差。

---

#### 10.9.2 阶段 7B：linear_drift

`linear_drift` 模拟沉积过程中随周期缓慢变化的工艺漂移。网络输出：

```text
[s_SiO2, s_TiO2, a_SiO2, a_TiO2]
```

定义周期归一化坐标：

```text
x_i = linspace(-1, 1, num_periods)
```

实际厚度为：

```text
d_SiO2_i = d_SiO2_design * s_SiO2 * (1 + a_SiO2 * x_i)
d_TiO2_i = d_TiO2_design * s_TiO2 * (1 + a_TiO2 * x_i)
```

该任务对应沉积速率随时间、温度、靶材状态或监控误差缓慢漂移的情况。阶段 7B 结果显示，在实际采用 `s_SiO2,s_TiO2 ∈ [0.90,1.10]`、`a_SiO2,a_TiO2 ∈ [-0.05,0.05]` 时，baseline thickness MAE 约为 `6.47 nm`，MLP-NN 降至约 `1.06 nm`，MLP-PINN 约为 `1.45 nm`。NN/PINN 的平均 Pearson correlation 分别约为 `0.964` 和 `0.955`，说明线性漂移型制程误差也具有较好的可反演性。

---

#### 10.9.3 阶段 7C：segmented_process_error

`segmented_process_error` 模拟不同沉积阶段存在不同制程 scale 误差。与阶段 6 的“分段厚度直接随机”不同，阶段 7C 保留已知设计厚度，并令：

```text
d_actual = d_design * s_segment
```

当 `num_segments=K` 时，网络输出：

```text
[s_SiO2_seg1, s_TiO2_seg1,
 s_SiO2_seg2, s_TiO2_seg2,
 ...
 s_SiO2_segK, s_TiO2_segK]
```

scale 范围采用 `0.95-1.05`，即 ±5% 分段制程误差。segment sweep 结果如下：

| num_segments | output_dim | baseline MAE | NN MAE | PINN MAE | 结论 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 2 | 4 | 3.13 nm | 0.91 nm | 1.01 nm | 明显有效 |
| 5 | 10 | 3.13 nm | 2.32 nm | 2.30 nm | 有限有效 |
| 10 | 20 | 3.12 nm | 2.64 nm | 2.61 nm | 弱有效，仍优于 baseline |

该结果说明：分段制程 scale 误差比阶段 6 的分段区间随机厚度更可反演。即使 `segments=10`、输出维度为 20，模型仍然能略优于 baseline，而不是完全退化。但随着分段数增加，相关系数和 `pred_std/true_std` 明显下降，说明单条反射率光谱下可分辨的工艺分段数仍然有限。

---

#### 10.9.4 阶段 7D：已知 design profile + 制程误差

阶段 7D 将设计厚度从简单周期结构扩展为已知 100 层设计 profile。所有样本共享同一个 `d_design`，样本间只改变制程误差参数。支持三种设计 profile：

| design profile | 含义 | 现实对应 |
| --- | --- | --- |
| periodic | 所有 SiO2/TiO2 设计厚度固定 | DBR / 周期高反膜 |
| chirped | 设计厚度随周期缓慢变化 | 啁啾膜、宽带反射膜 |
| random_filter_like | 每层设计厚度不同，但设计 profile 固定 | 复杂滤光片、边缘滤光片 |

阶段 7D 的总体结果如下：

| design profile | task | baseline MAE | NN MAE | PINN MAE | 判断 |
| --- | --- | ---: | ---: | ---: | --- |
| periodic | material_scale | 3.09 | 0.60 | 0.63 | 很好 |
| periodic | linear_drift | 3.50 | 0.78 | 0.79 | 很好 |
| periodic | segmented_process_error | 3.13 | 2.32 | 2.33 | 有限有效 |
| chirped | material_scale | 3.09 | 0.35 | 0.25 | 非常好 |
| chirped | linear_drift | 3.50 | 1.79 | 1.80 | 中等有效 |
| chirped | segmented_process_error | 3.13 | 2.45 | 2.43 | 有限有效 |
| random_filter_like | material_scale | 3.04 | 1.85 | 4.93 | NN 有效，PINN 塌缩 |
| random_filter_like | linear_drift | 3.44 | 2.46 | 5.06 | NN 弱有效，PINN 塌缩 |
| random_filter_like | segmented_process_error | 3.08 | 2.88 | 3.08 | NN 仅弱改善，PINN≈baseline |

该结果说明：已知设计 profile 下的制程误差反演具有现实可行性，但难度强烈依赖设计 profile 的复杂度。周期和啁啾设计下，低维制程误差可以较好反演；复杂 `random_filter_like` 设计下，即使设计 profile 已知，制程误差与光谱响应之间的耦合也明显增强。当前 `alpha=1e-3` 的 PINN 在 `random_filter_like` 下出现预测塌缩，`pred_std/true_std` 接近 0；后续 alpha sweep 证实，降低 alpha 只能缓解部分塌缩，不能稳定解决复杂 design profile 下的反演问题。


#### 10.9.5 random_filter_like PINN alpha sweep

针对阶段 7D 中 `random_filter_like` 设计 profile 下 PINN 塌缩的问题，进一步做了 `alpha = 0, 1e-6, 1e-5, 1e-4, 1e-3` 的 sweep。结果表明：**降低 alpha 可以缓解部分任务的塌缩，但并不能使 PINN 在复杂设计 profile 下稳定优于 NN。**

| task | baseline MAE | NN MAE | 最佳 PINN alpha | 最佳 PINN MAE | 最佳 PINN corr | 最佳 PINN std ratio | 判断 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| material_scale | 3.04 | 1.85 | 1e-6 | 1.81 | 0.562 | 0.558 | PINN 与 NN 接近，略有改善，但高 alpha 易塌缩 |
| linear_drift | 3.44 | 2.46 | 0 | 2.46 | 0.421 | 0.408 | PINN 不优于 NN |
| segmented_process_error | 3.08 | 2.88 | 0 | 2.94 | 0.155 | 0.167 | PINN 不优于 NN，任务本身接近可分辨边界 |

![阶段 7 random_filter_like alpha sweep MAE](results/stage7_random_filter_like_alpha_sweep/alpha_sweep_thickness_mae.png)
![阶段 7 random_filter_like alpha sweep correlation](results/stage7_random_filter_like_alpha_sweep/alpha_sweep_corr.png)

这说明 `random_filter_like` 不是单纯通过调小物理损失权重就能解决的问题。复杂设计 profile 下，单条垂直入射光谱对制程误差参数的约束仍然不足，后续需要引入更强观测信息，例如多角度、多偏振，或转向更稳健的低维制程参数化。

---

#### 10.9.6 阶段 7 当前结论

阶段 7 的核心结论是：

```text
1. 100 层膜本身不是不可反演，困难主要来自自由厚度参数过多和反问题多解性。
2. 当 100 层厚度被表示为少量具有现实意义的制程误差参数时，单观测 NN/PINN 可以有效反演。
3. material_scale 和 linear_drift 是当前最稳定的制程误差任务。
4. segmented_process_error 比 material_scale / linear_drift 更难，但比阶段 6 的分段随机厚度更可反演。
5. 已知 design profile 后，periodic 和 chirped 设计下效果较好；random_filter_like 复杂设计下明显变难。
6. 当前 PINN 不能写成稳定优于 NN；random_filter_like alpha sweep 说明调小 alpha 只能部分缓解塌缩，不能稳定超过 NN。
```

---

#### 10.9.7 阶段 7 常用命令

基础 task sweep：

```bash
python src/stage7_process_error_experiments.py --results-dir results/stage7_process_error --material-dir materials --run-task-sweep --tasks "material_scale,linear_drift" --num-periods 50 --design-sio2 100 --design-tio2 150 --num-samples 10000 --num-points 512 --epochs 50 --batch-size 256 --alpha 1e-3 --warmup-epochs 20 --retrain
```

分段制程误差 sweep：

```bash
python src/stage7_process_error_experiments.py --results-dir results/stage7_segmented_process_error_sweep --material-dir materials --task segmented_process_error --run-segment-sweep --segment-counts "2,5,10" --num-periods 50 --design-sio2 100 --design-tio2 150 --scale-min 0.95 --scale-max 1.05 --num-samples 10000 --num-points 512 --epochs 50 --batch-size 256 --alpha 1e-3 --warmup-epochs 20 --retrain
```

design profile sweep：

```bash
python src/stage7_process_error_experiments.py --results-dir results/stage7_design_profile_process_error --material-dir materials --run-design-profile-sweep --design-profile-modes "periodic,chirped,random_filter_like" --tasks "material_scale,linear_drift,segmented_process_error" --num-segments 5 --num-periods 50 --design-sio2 100 --design-tio2 150 --scale-min 0.95 --scale-max 1.05 --drift-min -0.05 --drift-max 0.05 --num-samples 10000 --num-points 512 --epochs 50 --batch-size 256 --alpha 1e-3 --warmup-epochs 20 --retrain
```

已完成的 random_filter_like PINN alpha sweep 用于判断 `alpha=1e-3` 是否过大：

```bash
python src/stage7_process_error_experiments.py --results-dir results/stage7_random_filter_like_alpha_sweep --material-dir materials --run-alpha-sweep --design-profile-mode random_filter_like --tasks "material_scale,linear_drift,segmented_process_error" --num-segments 5 --num-periods 50 --scale-min 0.95 --scale-max 1.05 --drift-min -0.05 --drift-max 0.05 --alpha-values "0,1e-6,1e-5,1e-4,1e-3" --num-samples 10000 --num-points 512 --epochs 50 --batch-size 256 --warmup-epochs 20 --retrain
```

后续阶段 9 可在阶段 8 基础上引入多角度、多偏振，形成真正增加观测信息的反演路线。

---


### 10.10 阶段 8：20 层完全随机膜反演与网络结构诊断

阶段 8 回到师兄建议的路线：**先做 20 层完全随机膜，再考虑百层膜**。膜系结构为：

```text
Air / (SiO2 / TiO2)^10 / Si
```

与阶段 7 的“已知设计 profile + 制程误差”不同，阶段 8 中每一层厚度都是独立随机变量：

```text
d_i ~ Uniform(thickness_min, thickness_max), i = 1, ..., 20
```

该阶段的目标不是立即证明 100 层可行，而是重新界定“单观测光谱 + 20 个独立厚度输出”的可反演边界。

#### 10.10.1 层数 sweep：8、12、16、20 层

厚度范围固定为 `30-70 nm`，midpoint baseline 理论 MAE 为 `10 nm`。结果如下：

| 膜层数 | baseline MAE | NN MAE | PINN MAE | NN corr | PINN corr | NN std ratio | PINN std ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 9.99 | 5.37 | 5.46 | 0.792 | 0.790 | 0.766 | 0.770 |
| 12 | 9.92 | 7.02 | 7.01 | 0.635 | 0.630 | 0.643 | 0.654 |
| 16 | 9.91 | 7.86 | 7.86 | 0.531 | 0.530 | 0.576 | 0.589 |
| 20 | 9.98 | 8.50 | 8.47 | 0.450 | 0.453 | 0.494 | 0.503 |


![阶段 8 layer sweep MAE](results/stage8_random_multilayer_layer_sweep/layer_sweep_mae.png)
![阶段 8 layer sweep correlation](results/stage8_random_multilayer_layer_sweep/layer_sweep_corr.png)

结论：8 层膜可以明显优于 midpoint baseline；随着层数增加，MAE 逐渐接近 baseline，相关系数和预测标准差比例持续下降。20 层时模型仍优于 midpoint，但只学到部分信息，并没有完全解决全参数随机多层膜反演。

#### 10.10.2 厚度范围 sweep

固定 20 层膜，比较不同厚度范围：

| 厚度范围 | baseline MAE | NN MAE | PINN MAE | NN/baseline | PINN/baseline | NN corr | PINN corr | PINN std ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30-70 | 9.98 | 8.50 | 8.47 | 0.852 | 0.849 | 0.450 | 0.453 | 0.503 |
| 50-150 | 24.95 | 24.00 | 24.01 | 0.962 | 0.962 | 0.205 | 0.205 | 0.230 |
| 80-200 | 29.94 | 28.92 | 28.84 | 0.966 | 0.964 | 0.197 | 0.203 | 0.215 |
| 50-300 | 62.37 | 61.64 | 61.64 | 0.988 | 0.988 | 0.120 | 0.122 | 0.135 |
| 50-500 | 112.26 | 112.30 | 112.24 | 1.000 | 1.000 | 0.053 | 0.061 | 0.083 |


![阶段 8 thickness range sweep MAE](results/stage8_random_multilayer_range_sweep/thickness_range_sweep_mae.png)

结论：`30-70 nm` 是当前 20 层完全随机膜中唯一明显有学习价值的范围；当范围扩大到 `50-150`、`80-200` 后，模型只剩很弱改善；`50-300` 和 `50-500` 基本接近 baseline。后续若要做 20 层随机膜主线，应先固定在窄范围 `30-70 nm`。

#### 10.10.3 R/T/RT 输入诊断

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


![阶段 8 R/T 诊断示例](results/stage8_rt_diagnostic_20layers_30_70/rt_diagnostic_examples.png)
![阶段 8 input mode spectrum MSE](results/stage8_random_multilayer_input_mode_sweep/input_mode_sweep_spectrum_mse.png)

结论：`T` 和 `RT` 的小幅改善更像是输入表示或训练随机性的影响，而不是独立物理信息的提升。后续真正有意义的多观测应改为多角度、多偏振，而不是继续使用当前 `T≈1-R` 的 RT 输入。

#### 10.10.4 MLP 与 CNN 对比

在 20 层、`30-70 nm`、`T` 输入、100000 样本条件下，CNN 略优于 MLP：

| model | NN MAE | PINN MAE | NN corr | PINN corr | NN std ratio | PINN std ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mlp | 7.52 | 7.54 | 0.580 | 0.578 | 0.664 | 0.668 |
| cnn | 7.34 | 7.29 | 0.618 | 0.624 | 0.679 | 0.669 |


![阶段 8 model type sweep MAE](results/stage8_model_type_sweep_20layers_30_70_T_100k/model_type_sweep_mae.png)

因此，阶段 8 后续主线暂时采用 `CNN + T` 或等价的单通道输入作为直接模型 baseline。

#### 10.10.5 Tandem / Hybrid Tandem 诊断

参考文献中的 tandem 思路后，阶段 8 实现了 direct、pure tandem 和 hybrid tandem 对比：

| training mode | MAE | relative to baseline | corr | std ratio | spectrum MSE | 判断 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| direct | 7.23 | 0.723 | 0.629 | 0.673 | 0.02414 | 直接监督 baseline |
| tandem | 9.97 | 0.997 | 0.368 | 0.642 | 0.003439 | 纯 tandem 光谱好但厚度几乎退化 |
| hybrid_tandem | 7.16 | 0.716 | 0.629 | 0.678 | 0.009091 | 厚度略优于 direct，光谱也更一致 |


![阶段 8 TNN sweep MAE](results/stage8_tnn_sweep_20layers_30_70_T_100k/tnn_sweep_mae.png)
![阶段 8 TNN sweep spectrum MSE](results/stage8_tnn_sweep_20layers_30_70_T_100k/tnn_sweep_spectrum_mse.png)

结论：pure tandem 可以显著降低光谱 MSE，但厚度 MAE 接近 midpoint baseline，说明它更容易找到“光谱上可行但厚度不真实”的解。hybrid tandem 同时保留厚度监督和光谱一致性，当前比 pure tandem 更合理。

#### 10.10.6 Hybrid beta sweep 与随机种子重复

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


![阶段 8 hybrid beta sweep MAE](results/stage8_hybrid_beta_sweep_20layers_30_70_T_100k/hybrid_beta_sweep_mae.png)
![阶段 8 hybrid beta sweep spectrum MSE](results/stage8_hybrid_beta_sweep_20layers_30_70_T_100k/hybrid_beta_sweep_spectrum_mse.png)

按厚度 MAE 看，`beta=0.03` 最好，MAE 约 `6.90 nm`；按光谱 MSE 看，`beta=3.0` 最低，但厚度 MAE 反而变差。因此不能只看光谱 MSE，阶段 8 仍以厚度 MAE、corr 和 std ratio 作为主指标。

随后对 `beta=0.03` 做 3 个随机种子重复：

| seed | MAE | relative to baseline | corr | std ratio | spectrum MSE |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 8.22 | 0.823 | 0.552 | 0.632 | 0.03356 |
| 1 | 6.94 | 0.693 | 0.650 | 0.690 | 0.02128 |
| 2 | 8.87 | 0.886 | 0.538 | 0.701 | 0.0288 |


三次重复的平均 MAE 为 `8.01 ± 0.98 nm`，平均 corr 为 `0.580 ± 0.061`。seed=1 的结果最好，但不能把单个最好 seed 作为最终稳定结论。

![阶段 8 best seed sweep MAE](results/stage8_best_seed_sweep_20layers_30_70_T_beta003_100k/best_seed_sweep_mae.png)
![阶段 8 best seed sweep correlation](results/stage8_best_seed_sweep_20layers_30_70_T_beta003_100k/best_seed_sweep_corr.png)

#### 10.10.7 阶段 8 当前结论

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

## 11. 当前主要结论

```text
1. 单层膜和双层膜任务可以稳定跑通；双层膜中 PINN 在默认范围和噪声条件下有一定优势。
2. 全参数多层膜直接扩展会迅速退化，核心瓶颈是输出维度、多解性和参数耦合。
3. 周期共享厚度说明“层数本身”不是唯一问题；输出自由度降低后，100 层周期膜仍可学习。
4. 阶段 6 fixed_range sweep 说明单观测下分段随机厚度存在可反演边界：segments=2 有效，segments=5 有限有效，segments=10 基本退化。
5. 阶段 7 说明“已知设计 profile + 低维制程误差”比完全随机厚度更合理，也更贴近真实制备过程。
6. random_filter_like 复杂设计 profile 下，单观测制程误差反演明显变难，PINN alpha sweep 不能稳定解决问题。
7. 阶段 8 说明 20 层完全随机膜在 30-70 nm 窄范围内可以部分学习，但随层数或厚度范围增加会迅速接近 midpoint baseline。
8. 当前 T≈1-R，不应把 RT 实验解释为独立反射/透射联合观测。
9. CNN 和 hybrid tandem 可以带来一定改善，但 seed 稳定性仍不足。
10. 下一步最有价值的是多角度/多偏振观测，而不是继续直接堆到 100 层随机厚度。
```

---

## 12. 当前问题和 TODO

当前主要问题：

```text
1. 当前实验主要基于仿真数据，实测数据尚未验证。
2. 单层膜任务较简单，不能充分体现 PINN 的优势和边界。
3. 双层膜存在参数耦合，不同厚度组合可能产生相似光谱。
4. 少样本条件下 PINN 优势不稳定。
5. 1D-CNN 初版效果不如 MLP，需要后续优化结构。
6. 100-1000 nm 大厚度范围下当前 PINN 配置不稳定。
7. 全参数多层膜直接扩展效果不好，模型可能退化为预测厚度均值。
8. 周期共享厚度下 alpha 过大会干扰厚度预测，小 alpha + warm-up 在中等周期数下有效，但高周期数下仍不稳定。
9. 分组厚度实验显示多输出厚度反演存在严重耦合，当前 MLP 难以解决。
10. least_squares 精修在 bilayer 和低周期数周期膜中有效，但在高周期数周期膜中厚度改善有限。
11. bilayer 噪声精修在 0-5% 噪声下仍有效，但 10% 高噪声下误差明显升高。
12. 10% 高噪声下 linear、soft_l1 和 huber 结果非常接近，说明仅更换 loss 难以显著解决高噪声误差。
13. 后续扩展到实测光谱时，材料 n/k 偏差、噪声、基线漂移、波长误差和仪器误差都需要考虑。
```

后续开发任务：

```text
1. 阶段 4C 和阶段 6 已基本完成边界定位，不再盲目增加分组数或分段数。
2. 阶段 5 已完成 bilayer、periodic_shared_N50、周期数对比精修、bilayer 噪声精修和 10% 高噪声 loss 对比。
3. 阶段 7 已完成 material_scale、linear_drift、segmented_process_error 和 design_profile sweep。
4. 当前优先完成 random_filter_like 下的 PINN alpha sweep，判断 alpha=1e-3 是否导致 PINN 塌缩。
5. 后续可继续扩展 correlated process error，模拟真实制备误差的层间相关性。
6. 如果复杂 design profile 下单观测仍不足，应引入多观测输入，如多角度、多偏振或 R/T 联合光谱。
7. 后期再尝试从“已知设计 profile + 制程误差”逐步放宽到“未知设计 profile”或“近似独立随机 100 层厚度”。
```

---

## 13. 后续路线图

### 阶段 5 后续扩展：材料偏差、基线漂移与真实误差条件

阶段 5 的理想仿真、bilayer 噪声精修和 10% 高噪声 loss 对比已经完成。结果说明：NN/PINN 初值 + `least_squares` 在 bilayer 和低周期数周期膜中有效，并在 0-5% 噪声下仍有较好鲁棒性；但 10% 高噪声和高周期数周期膜会明显削弱厚度精修效果。进一步比较 linear、soft_l1、huber 发现三者差异很小，说明高噪声下仅更换 loss 并不能显著解决厚度误差升高问题。

后续应优先验证：

```text
1. bilayer + 材料 n/k 偏差 + least_squares 精修
2. bilayer + 基线漂移/反射率缩放误差 + least_squares 精修
3. bilayer + 波长采样误差/波长偏移 + least_squares 精修
4. periodic_shared 低周期数 N=5/10 的噪声鲁棒性精修实验
```

重点比较：

```text
1. NN/PINN 初值是否仍优于 midpoint/random 初值
2. 精修后 MAE 是否仍降低
3. 光谱 MSE 降低是否会导致厚度错误
4. 模型误差和仪器误差是否会破坏 TMM 精修优势
```


### 阶段 6：100 层膜分段区间随机厚度反演

当前阶段 6 优先验证师兄提出的分段区间随机设定。重点不是直接做每层独立随机的 100 输出版本，而是在已知分段小区间先验下，判断 NN/PINN 是否能优于 `segment_midpoint_baseline`。

```text
Air / (SiO2 / TiO2)^50 / Si
segment 1: 50-100 nm
segment 2: 100-150 nm
segment 3: 150-200 nm
segment 4: 200-250 nm
segment 5: 250-300 nm
```

阶段 6A 已完成 `segments=5` 的正式实验：midpoint baseline 平均 MAE 约 `12.49 nm`，MLP-NN 约 `10.97 nm`，MLP-PINN 约 `11.80 nm`。这说明分段区间先验可以缓解 100 层随机膜反演难度，但当前模型只是在 baseline 基础上小幅改善，仍存在明显中点收缩。

阶段 6B 将做 segment count sweep，比较 `segments=2,5,10`。如果 NN/PINN 随分段数增加逐渐接近 midpoint baseline，说明输出维度增加仍会导致反演退化；如果 `segments=10` 仍明显优于 baseline，说明分段区间先验可以支持更细分的 100 层随机膜反演。

### 后期方向：未知层数模型

后期规划方向：

```text
1. 先分类层数 N，再调用对应厚度反演模型
2. 固定最大层数 N_max，输出 thickness 和 mask
3. 更高级方向：序列模型逐层输出材料、厚度和结束标志
```

### 阶段 7：100 层制程误差模型反演

当前后续主线已从“继续增加随机分段数”调整为“面向真实制备过程的 100 层制程误差反演”。真实多层膜厚度通常可写成：

```text
d_actual = d_design + process_error
```

阶段 7 优先做单观测版本，先不引入多角度或偏振。首批任务包括：

```text
1. material_scale：反演 SiO2/TiO2 两种材料的整体沉积速率误差。
2. linear_drift：反演随沉积过程缓慢变化的线性漂移误差。
3. 后续扩展：分段工艺漂移、相关随机误差、多观测 PINN。
```

该方向仍然面向 100 层膜，但比“每层完全独立随机”更接近真实制备过程，也更适合作为后续实际应用场景。


---

## 14. 答辩可用总结

本项目采用“物理建模 + 神经网络反演 + 物理约束修正 + 传统优化精修”的路线。首先基于 TMM 建立薄膜反射率正向模型，再使用普通神经网络和 PINN 从反射率光谱反演膜厚，最后将 NN/PINN 输出作为 `least_squares` 初值进行优化精修。

实验结果表明：PINN 在双层膜默认范围和噪声条件下表现出一定优势，但在多层周期膜任务中并非稳定优于普通 NN。其效果强烈依赖 alpha、warm-up 和膜层参数化方式。阶段 4A 说明全参数多层膜直接扩展困难；阶段 4B 说明共享厚度的 100 层周期膜可学习；阶段 4C 进一步说明，分组厚度多参数反演会快速受到参数耦合影响，当前 MLP 在输出维度增加后容易退化为预测均值。

阶段 5 进一步说明，神经网络的价值不一定只体现在“直接输出最终厚度”，也可以体现在“为传统优化提供高质量初值”。在 bilayer 双层膜中，NN/PINN 初值结合 `least_squares` 可将平均 MAE 从约 11 nm 降低到 1-2 nm；加入噪声后，0-3% 噪声下精修后 MAE 仍能保持在约 1.6-3.2 nm，5% 噪声下约 7 nm，10% 噪声下误差明显升高，但 PINN 初值优于 NN 初值。在 10% 高噪声下进一步比较 linear、soft_l1 和 huber 三种 loss，发现三者差异很小，说明高噪声条件下主要瓶颈不是 loss 类型，而是噪声导致的目标函数偏移和初值质量。在周期共享厚度任务中，N=5 和 N=10 下精修仍有效，但 N=25 和 N=50 下精修对厚度 MAE 的改善明显减弱。

因此，当前更合理的技术路线是：在低复杂度或较好初值条件下使用 NN/PINN + `least_squares` 提高精度；对于高噪声、高周期数、多参数耦合或实测误差较大的场景，需要进一步引入材料参数修正、误差建模和更强先验约束。

---

## 15. 注意事项

1. 不要把 PINN 描述成一定优于 NN。
2. 不同膜系、不同厚度范围、不同输出参数维度下，alpha 不能直接照搬。
3. 光谱 MSE 更低不一定意味着厚度 MAE 更低。
4. 多层膜反演中，参数耦合和多解性是核心困难。
5. 结果图片和数据通常在本地 `results/` 中生成，不一定提交到仓库。
