# 统一 v2 执行摘要

已完成：GPU TMM 数据冻结、TMM 闭环、CNN-Supervised 三 seed、test/external/noise 直接评估。

当前最可靠的 v2 数字是 CNN test MAE `27.510 ± 0.282 nm`，midpoint 基线为 `30 nm`，全局 std ratio `0.478`。该基线只获得有限的厚度泛化信息，且存在输出收缩；external clean 结果一致，噪声会进一步恶化误差。

尚未完成统一 PINN/Tandem，因此当前不作“PINN 优于 CNN”的结论，也不将历史 Stage38/39A 结果混入 v2 主表。
