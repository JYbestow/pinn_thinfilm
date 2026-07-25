# 五层 Si3N4 缺陷层 B6-LR 实验

本包是独立实验，不修改或覆盖 `five_layer_b6_only_portable_v1` 的代码、缓存或结果。

## 物理任务

固定膜系为：

```text
Air / SiO2 / TiO2 / Si3N4 / TiO2 / SiO2 / Si
```

五层厚度仍彼此独立、均匀采样于 `[40, 160)` nm。与二元周期基线
`SiO2/TiO2/SiO2/TiO2/SiO2` 相比，仅将中心的 SiO2 改为 Si3N4；因此该实验
检验“材料缺陷层打破严格周期性”是否改善反射谱到五层厚度的反演。

SiO2、TiO2 与 Si 保持旧 B6 的材料表，以维持相同的 400–900 nm 协议；中心 Si3N4
使用用户提供的 `Si3N4_Acuitik.csv`，来源为 [Acuitik refractive-index page](https://www.acuitik.com/refractiveIndex.html)。
CSV 的波长单位为 um，脚本读取时显式转换为 nm。运行时会记录所有文件 SHA256 和
Si3N4 来源 URL。脚本也提供 `--stack binary_periodic`，可在相同材料文件、波段与
训练协议下重跑二元周期基线。

## 训练协议

- 输入：400–900 nm 的 2048 点反射率，加归一化波长位置通道，形状 `[B, 2, 2048]`；
- 输出：五层连续厚度，使用 sigmoid 限制至 `[40, 160)` nm；
- 网络：B6 零初始化门控 FPN 1D CNN；
- 损失：归一化厚度 MSE；不使用 TMM/物理损失；
- 默认正式运行：100 万训练样本、5000 validation、10000 test、5000 external clean、
  12 epoch、microbatch 256、梯度累积 2、AdamW、Cosine 学习率退火。

## 启动

先运行 smoke：

```powershell
python .\run_five_layer_sin_defect_b6lr.py --device cuda --smoke
```

正式运行命令见 `START_FORMAL_GPU.ps1`。训练可用 `--resume` 从同一结果目录的
`training_resume.pt` 继续。不要删除或复用此包的 `data_cache_5layer_sin_defect_v1`
给其他材料结构。
