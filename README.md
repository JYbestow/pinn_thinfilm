# 基于 PINN 的分光干涉薄膜厚度反演

这是一个使用 Python + PyTorch 编写的分光干涉薄膜厚度反演项目。

当前已完成阶段 1：单层膜 `Air / SiO2 / Si` 的 PINN 最小 demo。接下来按照 6 个阶段逐步推进，当前优先完善阶段 2 的单层膜实验验证。

## 6 个阶段路线

### 阶段 1：单层膜 demo 闭环验证（已完成）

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

### 阶段 2：完善单层膜实验验证（当前阶段）

需要完成：

```text
1. 检查 TMM 正向模型，画不同厚度下的反射率光谱
2. 完成 NN vs PINN 对比
3. 做 alpha 权重实验：0, 0.01, 0.1, 1, 10
4. 做 1%、3%、5% 高斯噪声鲁棒性实验
5. 画输入光谱和重构光谱对比图
6. 所有结果保存到 results，包括 csv 表格和 png 图片
```

### 阶段 3：扩展到双层膜固定结构

膜系：

```text
Air / SiO2 / TiO2 / Si
```

只反演两个厚度：

```text
d_SiO2, d_TiO2
```

需要把 TMM 扩展到多层膜，网络输出从 1 维改为 2 维，数据标签从 `[d]` 改为 `[d1, d2]`。

### 阶段 4：双层膜系统实验

比较内容：

```text
1. 普通 NN vs PINN
2. 不同 alpha 权重
3. 不同噪声水平
4. 不同训练样本量
5. d1 MAE、d2 MAE、平均 MAE、光谱重构 MSE
```

### 阶段 5：加入传统优化精修

目标是对齐课题 PPT 中“深度学习初始结构估计 + 鲁棒共轭梯度优化精确求解”的路线。

计划使用：

```text
scipy.optimize.least_squares
```

优化目标：

```text
min ||TMM(d) - R_input||^2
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

后期再加入：

```text
更真实的噪声
基线漂移
反射率缩放误差
材料 n/k 偏差
实测光谱验证
```

## 当前物理与材料数据

单层膜结构：

```text
Air / SiO2 / Si
```

当前推荐使用 `measure` 文件夹中的准确材料折射率表，而不是常数 n/k：

```text
../measure/SiO2.txt
../measure/Si.txt
../measure/TiO2-Rutile.txt
```

材料文件格式为：

```text
Wavelength(nm)    n    k
```

程序会把材料表中的 `n(lambda), k(lambda)` 插值到当前计算波长网格上。

下面的常数折射率只保留为快速 demo fallback：

| 材料 | 默认 n | 默认 k | 用途 |
| --- | ---: | ---: | --- |
| Air | 1.0 | 0 | 空气近似 |
| SiO2 | 1.46 | 0 | 快速 demo fallback |
| Si | 3.8 | 0.02 | 快速 demo fallback |
| TiO2 | 2.4 | 0 | 双层膜快速 demo fallback |

实验参数：

```text
波长范围：400-900 nm
光谱点数：512
SiO2 膜厚范围：50-500 nm
入射条件：正入射
```

## 项目结构

```text
pinn_thinfilm/
|-- data/
|   |-- material_single/      # 使用材料文件生成的单层膜数据，可按需生成
|   |-- bilayer/              # 双层膜数据，可按需生成
|   `-- .gitkeep
|-- docs/
|   `-- PROJECT_LOG.md
|-- results/
|   |-- .gitkeep
|   |-- stage1/               # 阶段 1 普通 NN / PINN 结果
|   |-- stage2/               # 阶段 2 单层膜完整实验结果
|   `-- bilayer/              # 阶段 3 双层膜实验结果
|-- src/
|   |-- tmm.py
|   |-- dataset.py
|   |-- materials.py
|   |-- model.py
|   |-- train_nn.py
|   |-- train_pinn.py
|   |-- evaluate.py
|   |-- stage2_experiments.py
|   |-- stage2_advanced_experiments.py
|   |-- tmm_multilayer.py
|   |-- dataset_multilayer.py
|   |-- train_nn_multilayer.py
|   `-- stage3_bilayer_experiments.py
`-- README.md
```

## 安装依赖

```bash
pip install numpy matplotlib torch scikit-learn tqdm
```

## 阶段 1：最小 demo 运行方式

生成数据：

```bash
python src/dataset.py --output-dir data --num-samples 10000
```

正式实验推荐使用 `measure` 文件夹中的材料折射率表：

```bash
python src/dataset.py --output-dir data/material_single --num-samples 10000 --use-material-files
```

默认读取项目同级目录：

```text
../measure/SiO2.txt
../measure/Si.txt
```

训练普通 NN：

```bash
python src/train_nn.py --data-dir data --results-dir results/stage1 --epochs 100
```

训练 PINN：

```bash
python src/train_pinn.py --data-dir data --results-dir results/stage1 --epochs 100 --alpha 1.0
```

评估：

```bash
python src/evaluate.py --data-dir data --results-dir results/stage1
```

## 阶段 2：完整单层膜实验

一键运行阶段 2：

```bash
python src/stage2_experiments.py --data-dir data --results-dir results/stage2 --epochs 100 --batch-size 128 --retrain
```

如果模型已经训练过，不想重新训练，可以去掉 `--retrain`：

```bash
python src/stage2_experiments.py --data-dir data --results-dir results/stage2
```

PowerShell 中推荐直接使用一行命令，避免换行符写错：

```bash
python src/stage2_experiments.py --data-dir data --results-dir results/stage2 --epochs 100 --alphas "0,0.01,0.1,1,10" --noise-levels "0.01,0.03,0.05" --thicknesses "50,100,200,300,400,500"
```

如果一定要在 PowerShell 中分多行，续行符是反引号 `` ` ``，不是 `^`。

阶段 2 会保存以下表格：

```text
results/stage2/stage2_clean_metrics.csv
results/stage2/stage2_alpha_metrics.csv
results/stage2/stage2_noise_metrics.csv
```

阶段 2 会保存以下图片：

```text
results/stage2/stage2_tmm_spectra.png
results/stage2/stage2_alpha_metrics.png
results/stage2/stage2_thickness_scatter_nn_vs_pinn.png
results/stage2/stage2_spectrum_reconstruction_nn_vs_pinn.png
results/stage2/stage2_nn_loss.png
results/stage2/stage2_pinn_alpha_0_loss.png
results/stage2/stage2_pinn_alpha_0p01_loss.png
results/stage2/stage2_pinn_alpha_0p1_loss.png
results/stage2/stage2_pinn_alpha_1_loss.png
results/stage2/stage2_pinn_alpha_10_loss.png
```

阶段 2 会保存以下模型：

```text
results/stage2/stage2_nn.pt
results/stage2/stage2_pinn_alpha_0.pt
results/stage2/stage2_pinn_alpha_0p01.pt
results/stage2/stage2_pinn_alpha_0p1.pt
results/stage2/stage2_pinn_alpha_1.pt
results/stage2/stage2_pinn_alpha_10.pt
```

## 阶段 2 增强实验

增强实验用于解决基础阶段 2 中的几个问题：

```text
1. 厚度损失改为归一化 MSE，避免 nm 厚度损失和光谱 MSE 数量级不匹配
2. alpha sweep 每个 alpha 重复训练 3 次
3. 增加少样本实验
4. 增加 0%、1%、3%、5%、10% 噪声鲁棒性实验
5. 增加光谱重构残差图
```

推荐先用较少 epoch 验证流程：

```bash
python src/stage2_advanced_experiments.py --data-dir data --results-dir results/stage2/advanced --epochs 10 --sample-epochs 10 --repeats 3 --sample-repeats 1
```

更正式的运行可以增加训练轮数：

```bash
python src/stage2_advanced_experiments.py --data-dir data --results-dir results/stage2/advanced --epochs 50 --sample-epochs 50 --repeats 3 --sample-repeats 1 --retrain
```

增强实验输出：

```text
results/stage2/advanced/alpha_sweep_mean_std.csv
results/stage2/advanced/alpha_sweep_mean_std.png
results/stage2/advanced/noise_robustness.csv
results/stage2/advanced/noise_robustness.png
results/stage2/advanced/sample_efficiency.csv
results/stage2/advanced/sample_efficiency.png
results/stage2/advanced/reconstruction_with_residual.png
```

如果单层膜中 PINN 仍不明显优于 NN，可以在结果解释中说明：

```text
单层膜干净仿真数据任务较简单，未知参数只有一个 d_SiO2，
普通 NN 已经能接近最优反演精度。
由于训练数据和 PINN 物理约束都来自同一个 TMM，
在理想仿真场景中物理损失不会提供太多额外信息。
PINN 的优势预计会更多体现在噪声、少样本、多层膜和传统优化初值场景中。
```

## 阶段 3：双层膜最小框架

当前已加入双层膜准备代码，结构为：

```text
Air / SiO2 / TiO2 / Si
```

标签为：

```text
[d_SiO2, d_TiO2]
```

注意：如果不加 `--use-material-files`，TiO2 会使用 `n=2.4, k=0` 的常数近似值；正式实验建议使用材料表。

生成双层膜数据：

```bash
python src/dataset_multilayer.py --output-dir data/bilayer --num-samples 10000
```

正式实验推荐使用 `measure` 材料库生成双层膜数据：

```bash
python src/dataset_multilayer.py --output-dir data/bilayer --num-samples 10000 --use-material-files
```

默认读取：

```text
../measure/SiO2.txt
../measure/TiO2-Rutile.txt
../measure/Si.txt
```

训练双层膜普通 NN：

```bash
python src/train_nn_multilayer.py --data-dir data/bilayer --results-dir results/bilayer/nn_baseline --epochs 100
```

输出：

```text
d_SiO2 MAE
d_TiO2 MAE
平均 MAE
results/bilayer/nn_baseline/nn_multilayer.pt
results/bilayer/nn_baseline/nn_multilayer_loss.png
```

运行阶段 3 双层膜完整实验：

```bash
python src/stage3_bilayer_experiments.py --data-dir data/bilayer --results-dir results/bilayer --epochs 50 --repeats 3 --sample-epochs 50 --retrain
```

阶段 3 输出：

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

说明：

```text
师兄的 MATLAB 示例中包含材料 n/k 插值、s/p 偏振、斜入射和粗糙度修正。
当前 Python 版本先接入材料 n/k 插值和多层膜框架，
仍保持正入射、无粗糙度的最小实现。
后续如果需要贴近 MATLAB 示例，可以继续加入斜入射、偏振平均和粗糙度项。
```

## 快速冒烟测试

如果只想确认代码能跑通：

```bash
python src/dataset.py --output-dir data_smoke --num-samples 120
python src/stage2_experiments.py --data-dir data_smoke --results-dir results_smoke/stage2 --epochs 1 --batch-size 32 --retrain
```

1 个 epoch 只用于检查程序链路，误差通常较大；正式结果应使用完整数据和更多训练轮数。
