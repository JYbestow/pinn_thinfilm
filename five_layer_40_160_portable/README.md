# 可移植五层 B4-W 薄膜反演实验包

## 这是什么

这是一个可整体复制到另一台 Windows/Linux 电脑运行的独立实验包。它不依赖原项目的 `src/`、旧结果目录或旧 checkpoint。

固定实验任务：

```text
Air / SiO2 / TiO2 / SiO2 / TiO2 / SiO2 / Si
```

- 待预测参数：5 个独立膜厚；每层独立 `Uniform[40,160)` nm；
- 输入：400--900 nm、2048 点法向入射反射率 + 归一化波长，shape 为 `[B,2,2048]`；
- 网络：Stage41B 的 **B4-W（仅加宽）** 主干，最后输出由 20 维改为 5 维；
- 训练损失：仅归一化厚度 MSE；**没有** TMM 物理损失、Tandem、噪声训练或 TMM 精修；
- TMM：仅用于离线生成数据和最终 `spectrum MSE` 评价，采用 `n - i*k` 吸收符号约定。

> 这个五层实验用于判断“层数由 20 降到 5 后，单反射谱反演是否明显更可学习”。它不能与旧的 Si3N4/a-Si/Cu、300 点五层实验混在一起比较。

## 必须整体复制的目录

```text
five_layer_40_160_portable/
├─ run_five_layer_b4w.py       # 主程序：数据、TMM、训练、评估、报告
├─ b4w_model.py                # B4-W 网络结构
├─ requirements.txt
├─ run_smoke_cpu.bat
├─ run_learning_curve_cuda.bat
├─ run_formal_50k_cuda.bat
└─ materials/                  # 必须随包复制，不能替换或遗漏
   ├─ SiO2.txt
   ├─ TiO2-Rutile.txt
   ├─ Si.txt
   └─ material_manifest.json
```

生成后的 `data_cache_5layer_v1/` 和 `results/` 也会位于这个目录内；它们不是必须随代码首次复制，但若要在另一台电脑继续同一训练，应一并复制。

## 安装

推荐 Python 3.10 或更新版本。先按目标电脑的显卡/CUDA 安装相应的 PyTorch，再安装其余库：

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

检查 GPU：

```powershell
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## 第一次：先跑 CPU smoke

```powershell
python run_five_layer_b4w.py --smoke --device cpu
```

它仍然使用 5 层、2048 点和完整 TMM，但只生成 128/32/64/32 个样本并训练 2 epoch。通过标准包括：

- Torch 与独立 NumPy TMM 最大差异不超过 `1e-5`；
- 模型输入/输出和四级 feature shape 正确；
- 梯度有限且非零；
- 单 batch 优化后损失下降；
- 写出 checkpoint、指标和图。

## 推荐学习曲线：10k → 25k → 50k

第一次运行会生成并冻结以下数据：

| split | 样本数 | 是否参与训练/模型选择 |
|---|---:|---|
| train pool | 50,000 | 仅取前缀作 10k、25k 或 50k 训练 |
| validation | 5,000 | 选最佳 checkpoint |
| held-out test | 10,000 | 最终一次评价，不参与选模型 |
| external clean | 5,000 | 额外独立 clean 泛化检查 |

同一个缓存下，依次执行：

```powershell
python run_five_layer_b4w.py --device cuda --train-size 10000 --results-dir results\train_10000_seed5101
python run_five_layer_b4w.py --device cuda --train-size 25000 --results-dir results\train_25000_seed5101
python run_five_layer_b4w.py --device cuda --train-size 50000 --results-dir results\train_50000_seed5101
```

三次运行会复用同一个 `data_cache_5layer_v1/`。因此验证、test 和 external 样本不变；只有训练集规模增加，比较才是公平的。

默认训练配置：50 epoch、AdamW、`lr=1e-3`、`weight_decay=0`、micro-batch=16、梯度累积=16（有效 batch=256）、`num_workers=0`。B4-W 无 BatchNorm/Dropout，所以梯度累积不会引入 BatchNorm 微批统计差异。

## 正式 50k 命令与恢复

```powershell
python run_five_layer_b4w.py --device cuda --train-size 50000 --results-dir results\train_50000_seed5101
```

若中断，保持相同的参数与结果目录，执行：

```powershell
python run_five_layer_b4w.py --device cuda --train-size 50000 --results-dir results\train_50000_seed5101 --resume
```

程序每 60 秒更新 `heartbeat.json` 和 `run_state.json`，每个 epoch 保存 `training_resume.pt`。Windows 下 DataLoader 固定 `num_workers=0`，避免后台 worker 死锁。

## 结果怎么看

训练结束后的结果目录至少包括：

- `best_model.pt`：按 validation MAE 保存的最终模型；
- `summary.json`：最终 test/external MAE、运行时间、显存；
- `metrics_summary.csv`、`per_layer_metrics.csv`：总体和逐层指标；
- `sample_level_metrics_test.csv`、`sample_level_metrics_external_clean.csv`：逐样本 MAE；
- `learning_curve.png`、`per_layer_mae.png`、`test_prediction_scatter.png`；
- `five_layer_b4w_report.md`：中文实验报告。

中点厚度 100 nm 是一个明确基线：独立均匀 `[40,160)` 标签下其理论 MAE 为 30 nm。模型必须同时在 held-out test 和 external clean 上优于此基线，才说明确实从反射谱中学到了有效信息。

## 数据量决策

- 若 25k→50k 的 held-out test MAE 仍改善至少约 5%，可以考虑将 train pool 扩展到 100k；
- 若改善低于约 2% 或 0.3 nm，不要仅靠继续堆数据，应检查网络、逐层误差和可辨识性；
- `external clean` 不用于训练，作用是确认 test 上的结果不是单次随机切分偶然较好；后续需要更严格结论时，可再增加 B/C 外部集。

## 重要边界

这套代码使用随包材料表和合成 TMM 光谱。它不是基于仪器噪声、粗糙度、入射角误差、实测 n/k 或真实试样的严格测量精度验证；也不能仅因为 spectrum MSE 小就声称真实膜厚唯一或完全正确。
