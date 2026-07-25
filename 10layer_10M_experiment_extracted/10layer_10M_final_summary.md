# 10层 B6 门控 FPN：10M 分片训练最终归档摘要

## 实验配置

- 任务：Air/(SiO2/TiO2)^5/Si 的 10 个独立膜厚反演；400–900 nm、2048 点单条法向反射率光谱；各层厚度独立均匀采样于 [40, 160) nm。
- 模型：B6 门控 FPN，3,111,933 参数；仅使用归一化厚度 MSE；AdamW，学习率 0.001，cosine warmup。
- 数据：训练 10,000,000 条（10 个冻结分片）；validation/test/external-clean 为 5,000/10,000/5,000 条。
- 训练：40 epoch，按 validation thickness MAE 选择 checkpoint；最佳 epoch 为 39。

## 最终结果

| 数据集 | MAE (nm) | RMSE (nm) | corr | std ratio | spectrum MSE |
|---|---:|---:|---:|---:|---:|
| validation | 1.5414 | 2.2827 | 0.9978 | 0.9969 | — |
| held-out test | 1.5474 | 2.2935 | 0.9978 | 0.9967 | 0.00145888 |
| external-clean | 1.5393 | 2.3160 | 0.9978 | 0.9971 | 0.00146231 |

test 的逐层 MAE 范围为 0.791–2.503 nm：第 5 层 SiO2 最大（2.503 nm），第 10 层 TiO2 最小（0.791 nm）。相对 test 中点基线 29.9938 nm，MAE 改善约 94.8%。

## 结果依据与注意事项

- 正式依据：`summary.json`、`metrics_summary.csv`、`per_layer_metrics.csv`、`sample_level_metrics_test.csv`、`test_prediction_scatter.png`、`best_model.pt`。
- `run_state.json` 与 `failure_log.jsonl` 中的 failed 来自训练结束后一次结果表写入参数缺失；其后的 `_finish_eval.py` 已成功完成最终评估并生成上述 summary、CSV、图和 Markdown 报告。因此不得将该旧状态解释为训练或最终评估失败。
- 该结果仅适用于固定的 TMM 合成协议，不代表实测样品精度，也不证明单光谱对十层独立膜厚在所有条件下严格唯一可辨识。
