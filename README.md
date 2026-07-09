# 基于 PINN 的分光干涉薄膜厚度反演

## 项目简介

本项目使用 Python + PyTorch 研究分光干涉薄膜厚度反演。基本数据流是：

```text
膜厚 d -> TMM 正向模型 -> 反射率光谱 R(lambda)
反射率光谱 R(lambda) -> NN / PINN -> 预测膜厚 d_pred
预测膜厚 d_pred -> TMM -> 重构光谱 R_recon(lambda)
```

项目从单层膜开始，逐步扩展到双层膜、多层固定结构，以及当前主线的周期共享厚度多层膜。

## 当前研究主线与阶段状态

| 阶段 | 状态 | 说明 |
| --- | --- | --- |
| 阶段 1 | 已完成 | 单层膜 `Air / SiO2 / Si` 最小闭环 demo |
| 阶段 2 | 已完成 | 单层膜 NN/PINN、alpha、噪声、少样本和残差实验 |
| 阶段 3 | 已完成 | 双层膜 `Air / SiO2 / TiO2 / Si`，含 MLP/PINN、1D-CNN、厚度范围实验 |
| 阶段 4A | 已跑通但效果不理想 | 全参数多层膜 `Air / (SiO2 / TiO2)^N / Si`，网络输出每层独立厚度 |
| 阶段 4B | 当前主线 | 周期共享厚度膜，网络只输出 `[d_SiO2_shared, d_TiO2_shared]` |

阶段 4A 和 4B 的区别：

| 名称 | 结构 | 网络输出 | 当前结论 |
| --- | --- | --- | --- |
| 阶段 4A：全参数多层膜 | `Air / (SiO2 / TiO2)^N / Si` | 每层独立厚度；4 层输出 4 个参数，20 层输出 20 个参数 | 难度较大，误差显著增大，可能退化为预测厚度均值 |
| 阶段 4B：周期共享厚度膜 | `Air / (SiO2 / TiO2)^N / Si` | 固定输出 `[d_SiO2_shared, d_TiO2_shared]` | 当前通向 100 层周期膜的主线版本 |

阶段 4B 中，TMM 重构时会把两个共享厚度展开成：

```text
[d_SiO2, d_TiO2, d_SiO2, d_TiO2, ...]
```

## 当前推荐运行命令

如果已经完成阶段 1-3，并且已经完成周期共享厚度 alpha sweep，当前不需要从阶段 1 重新跑。优先只跑下面三组命令。

### 1. 冒烟测试

只检查脚本是否能跑通，不看精度：

```bash
python src/stage4_periodic_shared_experiments.py --results-dir results_smoke/periodic_shared --material-dir materials --num-periods 2 --num-samples 200 --num-points 128 --epochs 1 --batch-size 32 --scaling-periods "1,2" --device cpu --retrain
```

### 2. 正式周期数递增实验

采用当前推荐配置 `alpha=1e-4` 和 `warmup_epochs=20`，检查周期共享厚度是否能支撑到 100 层：

```bash
python src/stage4_periodic_shared_experiments.py --results-dir results/periodic_shared_alpha1e-4 --material-dir materials --alpha 1e-4 --warmup-epochs 20 --epochs 50 --batch-size 256 --scaling-periods "1,2,5,10,25,50" --retrain
```

### 3. 关键 alpha 重复实验

用于确认 `alpha=1e-4` 是否稳定优于其他关键 alpha：

```bash
python src/stage4_periodic_shared_experiments.py --results-dir results/periodic_shared_key_alpha_repeats --material-dir materials --run-key-alpha-repeats --repeat-periods "10" --key-alphas "0,1e-5,1e-4,1e-3" --repeats 3 --warmup-epochs 20 --epochs 50 --batch-size 256 --retrain
```

如果只是从零复现整个项目，请看后面的“各阶段详细复现实验命令”。

当前最关心的输出：

| 实验 | 关键输出 |
| --- | --- |
| alpha=1e-4 周期数递增 | `results/periodic_shared_alpha1e-4/period_scaling_metrics.csv` |
| alpha=1e-4 周期数递增图 | `results/periodic_shared_alpha1e-4/period_scaling_mae.png` |
| key alpha repeats | `results/periodic_shared_key_alpha_repeats/key_alpha_repeats_periods_10_mean_std.csv` |
| key alpha repeats 图 | `results/periodic_shared_key_alpha_repeats/key_alpha_repeats_periods_10_mean_std.png` |

## 物理模型假设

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

## 数据与材料折射率

正式实验默认使用仓库内 `materials/` 文件夹中的材料折射率表：

```text
materials/SiO2.txt
materials/Si.txt
materials/TiO2-Rutile.txt
```

本仓库默认包含常用材料文件。用户也可以使用 `--material-dir` 指定其他材料目录。

材料文件通常包含三列：

```text
lambda, n, k
```

程序会分别对 `n(lambda)` 和 `k(lambda)` 做 cubic spline 插值，得到：

```text
N(lambda) = n(lambda) + 1j * k(lambda)
```

空气作为常数折射率处理：

```text
N_air = 1
```

常数折射率只适合作为快速 demo fallback。后续多层膜仿真应优先使用材料数据库插值后的 n/k 数据。

## 实验配置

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
| 默认 learning rate | 1e-3 |
| optimizer | Adam |
| 周期共享厚度默认 batch size | 256 |
| 阶段 4B 当前推荐 alpha | 1e-4 |
| 阶段 4B 当前推荐 warm-up | 20 epochs |
| 噪声实验 | 只对测试集输入光谱加高斯噪声，加噪后 clip 到 `[0,1]` |
| 实测光谱验证 | 待补充 |

## 核心概念：NN / PINN / MLP / 1D-CNN / TMM 光谱重构

| 名称 | 含义 |
| --- | --- |
| NN | 普通神经网络，只使用厚度监督损失 |
| PINN | 物理信息神经网络，在厚度监督损失基础上加入 TMM 光谱重构损失 |
| MLP | 多层感知机，全连接网络，将整条光谱作为向量输入 |
| 1D-CNN | 一维卷积网络，沿波长方向提取局部峰谷、斜率和振荡特征 |
| TMM 光谱重构 | 将网络预测厚度重新送入 TMM，得到 `R_recon` 并与输入光谱比较 |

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
|   |-- periodic_shared_alpha1e-4/
|   |-- periodic_shared_key_alpha_repeats/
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
|   `-- stage4_periodic_shared_experiments.py
`-- README.md
```

`data/` 和 `results/` 里的大文件不会提交到 GitHub，只保留 `.gitkeep` 用来显示目录结构。

## 安装依赖

进入项目目录：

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

检查 GPU 是否可用：

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## 各阶段详细复现实验命令

### A. 从零复现整个项目

1. 安装环境，见“安装依赖”。

2. 运行快速冒烟测试：

```bash
python src/dataset.py --output-dir data_smoke --num-samples 120
python src/stage2_experiments.py --data-dir data_smoke --results-dir results_smoke/stage2 --epochs 1 --batch-size 32 --retrain
```

3. 生成单层膜数据：

```bash
python src/dataset.py --output-dir data/material_single --num-samples 10000 --use-material-files --material-dir materials
```

4. 运行阶段 2 单层膜增强实验：

```bash
python src/stage2_advanced_experiments.py --data-dir data/material_single --results-dir results/stage2/advanced --epochs 50 --sample-epochs 50 --repeats 3 --sample-repeats 1 --retrain
```

5. 生成双层膜数据：

```bash
python src/dataset_multilayer.py --output-dir data/bilayer --num-samples 10000 --use-material-files --material-dir materials
```

6. 运行阶段 3 双层膜主实验：

```bash
python src/stage3_bilayer_experiments.py --data-dir data/bilayer --results-dir results/bilayer --material-dir materials --epochs 50 --repeats 3 --sample-epochs 50 --retrain
```

7. 运行阶段 3 双层膜分析实验：

```bash
python src/stage3_bilayer_analysis.py --data-dir data/bilayer --results-dir results/bilayer_analysis --material-dir materials --epochs 50 --sample-epochs 50 --arch-epochs 50 --range-epochs 50 --sample-repeats 3 --retrain
```

8. 运行阶段 4A 全参数多层膜实验：

```bash
python src/stage4_multilayer_experiments.py --results-dir results/multilayer --material-dir materials --num-periods 2 --epochs 50 --retrain
```

9. 运行阶段 4B 当前正式实验：

```bash
python src/stage4_periodic_shared_experiments.py --results-dir results/periodic_shared_alpha1e-4 --material-dir materials --alpha 1e-4 --warmup-epochs 20 --epochs 50 --batch-size 256 --scaling-periods "1,2,5,10,25,50" --retrain
```

### B. 当前开发状态下继续实验

1. 阶段 4B 冒烟测试：

```bash
python src/stage4_periodic_shared_experiments.py --results-dir results_smoke/periodic_shared --material-dir materials --num-periods 2 --num-samples 200 --num-points 128 --epochs 1 --batch-size 32 --scaling-periods "1,2" --device cpu --retrain
```

2. 阶段 4B alpha=1e-4 周期递增：

```bash
python src/stage4_periodic_shared_experiments.py --results-dir results/periodic_shared_alpha1e-4 --material-dir materials --alpha 1e-4 --warmup-epochs 20 --epochs 50 --batch-size 256 --scaling-periods "1,2,5,10,25,50" --retrain
```

3. 关键 alpha 重复实验：

```bash
python src/stage4_periodic_shared_experiments.py --results-dir results/periodic_shared_key_alpha_repeats --material-dir materials --run-key-alpha-repeats --repeat-periods "10" --key-alphas "0,1e-5,1e-4,1e-3" --repeats 3 --warmup-epochs 20 --epochs 50 --batch-size 256 --retrain
```

4. 查看结果：

```text
results/periodic_shared_alpha1e-4/
results/periodic_shared_key_alpha_repeats/
docs/PROJECT_LOG.md
docs/CODE_WALKTHROUGH.md
```

### C. 阶段 4B 调试命令

检查共享厚度展开是否正确：

```bash
python src/stage4_periodic_shared_experiments.py --debug-expansion-only
```

期望看到：

```text
materials = ['SiO2', 'TiO2', 'SiO2', 'TiO2', 'SiO2', 'TiO2']
thickness_symbols = ['d_sio2', 'd_tio2', 'd_sio2', 'd_tio2', 'd_sio2', 'd_tio2']
```

### D. 阶段 4B 历史诊断命令

alpha sweep for N=5,10 已用于发现 `alpha=1e-4` 较好，不是每次都要重跑：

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

## 当前阶段结论

1. 单层膜任务较简单，普通 NN 已能达到较高精度，PINN 优势不一定明显。
2. 双层膜 `50-500 nm` 下，MLP-PINN 相比 MLP-NN 有一定优势，平均 MAE 和光谱 MSE 均降低。
3. 阶段 4A 全参数多层膜直接扩展困难，4 层后误差显著增大，10/20 层可能退化为预测厚度均值。
4. 阶段 4B 周期共享厚度实验表明，多周期膜在只输出两个共享厚度时可学习。
5. 周期共享厚度下，`alpha=1` 会导致 PINN 退化；alpha sweep 显示 `alpha=1e-4` 较好。
6. 后续正式实验暂采用 `alpha=1e-4 + warmup_epochs=20`，但是否稳定优于 NN 仍需 key alpha repeats 验证。

谨慎表述：

```text
小 alpha + warm-up 可以缓解 PINN 退化问题，但优势仍需要重复实验确认。
不要写成 PINN 全面优于 NN。
```

## 当前问题和 TODO

当前主要问题：

```text
1. 当前实验主要基于仿真数据，实测数据尚未验证
2. 单层膜任务较简单，普通 NN 已经能达到较高精度
3. 双层膜存在参数耦合，不同厚度组合可能产生相似光谱
4. 少样本条件下 PINN 优势不稳定
5. 1D-CNN 初版效果不如 MLP，需要优化结构
6. 100-1000 nm 大厚度范围下当前 PINN 配置不稳定，需要重新搜索 alpha、训练轮数和网络结构
7. 全参数多层膜直接扩展效果不好，模型可能退化为预测厚度均值
8. 周期共享厚度下 alpha 过大会干扰厚度预测，需要重复实验确认小 alpha 的稳定性
9. 后续扩展到 100 层时，TMM 计算效率、网络输出维度和反问题多解性都会成为主要挑战
```

后续开发任务：

```text
1. 完成阶段 4B alpha=1e-4 周期数递增实验
2. 完成 key alpha repeats，确认 alpha=1e-4 是否稳定
3. 检查 PINN loss 组成图，判断 warm-up 结束后是否出现 loss 突变
4. 保留 MLP-PINN 作为当前主线模型
5. 后续再考虑 100 层周期结构版本 B：分组共享厚度
6. 实现 least_squares 优化精修模块
7. 后期准备未知层数模型接口
```

## 后续路线图

### 阶段 4：多层固定结构扩展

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

对齐课题 PPT 中“深度学习初始结构估计 + 鲁棒优化精确求解”的路线，先用 `scipy.optimize.least_squares` 实现：

```text
R_input -> NN/PINN -> d_init
以 d_init 为初值，优化 min ||TMM(d) - R_input||^2
输出 d_final
```

比较：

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

## FAQ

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
