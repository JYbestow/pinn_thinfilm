# 基于物理信息神经网络的分光干涉多层薄膜厚度反演

## 统一 v2 重跑：当前阶段性报告

**数据性质：TMM 合成数据。** 本报告严格区分已经完成的统一 v2 结果与尚未运行的比较；不将合成性能外推为实测性能。

## 已完成的统一协议

- 结构：Air/(SiO2/TiO2)^10/Si；20 个独立厚度。
- 厚度：每层 Uniform[40,160) nm；波段 400–900 nm；2048 点法向反射率。
- 冻结数据：40,000 train、5,000 validation、5,000 calibration、5,000 test、external_A/B/C 各 5,000；所有 split 的 SHA256 已写入 `tables/02_dataset_manifest.json`。
- TMM 闭环：256 样本 mean MSE=0、max absolute error=0。

## 已完成：CNN-Supervised 三 seed 基线

统一 test 的三 seed 平均 MAE 为 **27.510 ± 0.282 nm**，相对 100 nm midpoint（理论 MAE=30 nm）改善 **8.30%**；预测 std ratio 为 **0.478**，表明输出明显收缩。clean external_A/B/C 的 MAE 为 27.473/27.394/27.399 nm，与 test 一致。

external_A 加性反射率噪声下，MAE 从 clean 的 27.473 nm 增至 30.902 nm (σ=0.002)、36.093 nm (σ=0.005) 和 41.099 nm (σ=0.01)。这些指标来自冻结 checkpoint 的直接评估，未用 test/external 选模或调参。

## 尚未完成，不能声称的内容

统一 Hybrid-PINN-MSE、Hybrid-PINN-MSE+D1、Hybrid-PINN-Multiscale、Tandem、层数扫描、Jacobian、conformal/risk-coverage、cINN 与 TFNN 尚未在本次 v2 冻结数据上完成。因此，本阶段不能声称 PINN 优于 CNN，不能给出 v2 的多解或不确定性正式结论。

历史 Stage38/39A 可作为辅助诊断：低光谱残差不保证厚度正确；Hybrid 具有较强记忆能力但 pilot 未显示泛化优势。它们不是本次统一 v2 的正式比较结果。

## 当前结论

在 20 层完全独立厚度与单条反射谱条件下，已完成的 CNN 仅略优于 midpoint 且存在明显输出收缩。后续必须在同一冻结数据和评价函数下完成 PINN/Tandem 比较，才能判断物理损失是否改善厚度精度、物理一致性或稳定性。
