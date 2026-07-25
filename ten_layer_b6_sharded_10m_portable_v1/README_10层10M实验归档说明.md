# 10 层 SiO2/TiO2 膜厚反演：B6-LR、10M 数据实验

本目录从 `10layer_10M_experiment.zip` 整理得到，采用可携带的实验包结构。它与项目根目录的五层 portable 实验并列，避免十层脚本、材料和结果散落在公共目录中。

## 目录说明

| 位置 | 内容 |
| --- | --- |
| `materials/` | 本实验冻结使用的 Si、SiO2、TiO2-Rutile 材料文件及清单。 |
| `run_ten_layer_b6.py` | 十层实验主入口；将五层基础设施配置为 10 层 SiO2/TiO2 交替结构。 |
| `run_five_layer_b4w.py`、`b4w_model.py` | B6-LR 复用的基础训练流程和网络定义。 |
| `train_10layer_sharded.py` | 分片式 10M 训练实现。 |
| `split_train_to_shards.py`、`resume_10M_cache.py`、`check_cache.py` | 10M 缓存的切分、恢复与检查工具。 |
| `plot_10layer_scatter.py`、`_read_history.py` | 已有结果的绘图与历史读取辅助工具。 |
| `results/ten_b6_sharded_10M_seed5101_ep40/` | 已归档 checkpoint、断点、日志和训练历史。 |

## 已归档状态（导入时）

- 任务：Air / (SiO2 / TiO2)^5 / Si，共 10 个独立厚度参数。
- 厚度：每层独立 Uniform[40, 160) nm；输入为 400–900 nm 的 2048 点反射率及归一化波长。
- 模型：`b6_gated_fpn_sharded`，3,111,933 参数；仅用归一化厚度 MSE 监督训练。
- 训练集：10,000,000 个样本，10 个分片；训练目标为 40 epoch。
- 最新已保存断点：epoch 35 完成；`run_state.json` 仍标记为 `running`，因此这不是正式完成结果。
- 当前最佳验证 MAE（epoch 35）：1.5732 nm；该数字仅是正在进行训练的中间记录。

## 重要限制：10M 分片缓存未包含在压缩包内

归档中包含 `training_resume.pt`，但**不包含** `data_cache_10layer_v1_10M_shards/`。因此不能在本机直接恢复训练；恢复前需要从原训练主机复制同一份冻结缓存，或在确认协议一致后重新生成缓存。

`run_config.json` 保存的原缓存路径是原主机的绝对路径，仅作来源记录，不能直接使用。

在缓存已复制到本机后，典型恢复命令如下（按实际位置替换两个占位符）：

```powershell
Set-Location -LiteralPath "D:\document\已用\学习资料\大三春夏\大三短学期生产实习\pinn_thinfilm\ten_layer_b6_sharded_10m_portable_v1"
python train_10layer_sharded.py --epochs 40 --train-size 10000000 --resume `
  --cache-dir "<10M冻结缓存目录>" `
  --shards-dir "<10M分片缓存目录>" `
  --results-dir "results\ten_b6_sharded_10M_seed5101_ep40" `
  --device cuda
```

在运行恢复命令前，请先用 `python check_cache.py` 确认缓存的材料清单、层数、种子和 split 协议一致；不要将五层缓存或不同 seed 的缓存用于此断点。
