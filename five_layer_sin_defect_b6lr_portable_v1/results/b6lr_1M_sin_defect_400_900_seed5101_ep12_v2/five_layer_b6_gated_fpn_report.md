# 五层 B6 零初始化门控 FPN CNN 膜厚反演报告

## 任务与边界

本实验预测 Air / SiO₂ / TiO₂ / SiO₂ / TiO₂ / SiO₂ / Si 中五个独立厚度。每层独立
采样于 `[40,160)` nm；输入为 400--900 nm 的 2048 点法向入射反射率谱和归一化波长。
这是**单反射光谱、五个独立未知厚度**的合成实验，不是实测样品精度，也不能证明严格唯一解。

## 网络

在 B4-W 四级投影后加入三个受限、零初始化的自顶向下融合门；零门时输出严格退化为 B4-W。

共同骨干为五分支 Res-Inception 1D CNN、四级多尺度池化、`3960→512→256` 回归头和
6 个残差 MLP。模型参数量为 `3,110,648`；最后输出层为 5 维。

## 数据与训练

- 训练 / 验证 / held-out test / external clean：
  `1,000,000` / `5,000` / `10,000` / `5,000`；
- 训练目标：仅归一化厚度 MSE；无 TMM 物理损失、无 BatchNorm、无 Dropout；
- checkpoint 选择：最小 validation thickness MAE；最佳 epoch：`12`。

## 结果

| split | MAE (nm) | RMSE (nm) | corr | std ratio | spectrum MSE | 相对中点基线 MAE 改善 |
|---|---:|---:|---:|---:|---:|---:|
| validation | 0.4980 | 0.8078 | 0.9997 | 0.9991 | — | — |
| held-out test | 0.4878 | 0.7672 | 0.9998 | 0.9990 | 9.92715e-05 | 98.4% |
| external clean | 0.4903 | 0.7657 | 0.9998 | 0.9990 | 9.98723e-05 | 98.4% |

中点基线在独立均匀 `[40,160)` 分布下的理论期望 MAE 是 30 nm；本次实际 test/external
基线分别为 29.9205 / 30.2383 nm。

## 正确解读

若 10k、25k、50k 的嵌套训练集逐步降低 held-out test MAE，可以说明当前范围内数据量仍有价值；
但若 25k→50k 的改善很小，就不应把误差完全归因于数据不足。深层的谱-厚度耦合和弱可辨识性
仍可能限制单光谱反演。比较不同数据量时，必须复用同一 validation/test/external 缓存，不能重新
生成后仅比较新的随机切分。

## 文件

- `dataset_manifest.json`：数据协议和材料哈希；
- `best_model.pt`：按 validation MAE 选择的模型；
- `metrics_summary.csv`、`per_layer_metrics.csv`、`sample_level_metrics_*.csv`：原始指标；
- `learning_curve.png`、`per_layer_mae.png`、`test_prediction_scatter.png`：关键图。
