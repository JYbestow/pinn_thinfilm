# B6-only 五层薄膜反演包

此目录只用于运行 **B6 门控 FPN**，不会覆盖或写入 B4-W 目录。

`b4w_model.py` 中保留 B4-W 的基础模块只是因为 B6 继承其骨干，并在 smoke 中核对“零门时等价于 B4-W”；实际启动器 `run_b6.py` 已固定为 `b6_gated_fpn`。

## 放置位置

在 B4-W 所在电脑的同一父目录解压，使目录类似：

```text
父目录/
├─ five_layer_40_160_portable/       # 已有 B4-W；不要改动
│  └─ data_cache_5layer_v1/           # B4-W 已冻结的缓存
└─ five_layer_b6_only_portable/       # 本 B6-only 包
```

不要把本包解压进 B4-W 文件夹。B6 的 checkpoint、日志和结果只会写到本目录的 `results/`。

## 启动

1. 确认 B4-W 已完成，或至少已完整生成 `data_cache_5layer_v1/`；避免两个任务同时占用同一 GPU。
2. 若 B4-W 文件夹名称不是 `five_layer_40_160_portable`，用文本编辑器打开
   `run_b6_same_b4_cache_cuda.bat`，只修改第一处 `B4_CACHE_DIR`。
3. 双击或在 PowerShell 执行：

```powershell
.\run_b6_same_b4_cache_cuda.bat
```

该命令预设为与默认 B4-W formal 相同的 50k/5k/10k/5k、50 epoch、seed=5101、batch 配置。
若 B4-W 实际使用过不同的样本数、epoch、seed 或 batch，必须把 B6 命令同步改为完全相同的值；唯一应不同的是模型（B6 已固定）和 `results` 目录。

## 恢复

如果 B6 中断，在相同命令末尾加 `--resume`，并保持所有参数不变。
