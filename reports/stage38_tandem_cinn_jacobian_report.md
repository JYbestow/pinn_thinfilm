# Stage 38：Physics-Tandem、cINN 与 Jacobian 弱方向多解分析

## 1. 研究目的

本阶段在单条法向反射强度光谱条件下，考察三类问题：Physics-Tandem 是否能改善光谱重建；cINN 是否能给出彼此不同而光谱相容的候选厚度；以及这些候选差异能否由局部 TMM Jacobian 的弱敏感方向解释。研究对象为合成数据，结论不应外推为实测薄膜的性能结论。

## 2. 统一实验协议

膜系固定为 Air / (SiO2 / TiO2)^10 / Si，包含 20 个独立厚度参数；各层厚度采样于 `[40,160)` nm，波长范围为 400–900 nm，共 1024 个采样点。输入的第二通道为固定的归一化波长坐标，不构成额外测量。所有厚度真值仅用于训练监督项、validation 选择或事后诊断；部署式候选选择不使用 test 真值。

正式 Module A 使用 3 个模型随机种子。正式 pilot 的 validation 选择结果为 `lambda_prior=0.001` 与 `beta=0.003`；随后用于正式比较。完整 resolved config 见 `results/stage38_tandem_cinn_jacobian/config_resolved.yaml`。

## 3. Physics-Tandem 方法

四种方法共享 1D 残差 CNN 骨干，输出经 sigmoid 映射到物理范围：`d = 40 + 120 × sigmoid(z)`。监督 CNN 仅最小化厚度 MAE；Tandem 仅最小化重建光谱误差，并加入极弱的中心先验；Hybrid 与 Hybrid-Multiscale 则联合厚度监督和单尺度/多尺度光谱损失。所有 checkpoint 仅按 validation 规则保存。

## 4. 主要结果：厚度精度与光谱一致性的权衡

| 方法 | 厚度 MAE (nm) | 厚度 RMSE (nm) | 光谱 MSE | 预测标准差比 | 3-seed MAE 标准差 (nm) |
|---|---:|---:|---:|---:|---:|
| CNN-Supervised | 28.419 | 34.022 | 0.18374 | 0.350 | 0.013 |
| Physics-Tandem | 32.281 | 38.442 | **0.05306** | **0.476** | 0.759 |
| Hybrid-PINN | **28.372** | **33.990** | 0.17733 | 0.354 | 0.051 |
| Hybrid-PINN-Multiscale | 28.403 | 33.998 | 0.18033 | 0.347 | **0.002** |

Tandem-only 明显降低了光谱 MSE，但厚度 MAE 反而升高约 3.86 nm，说明更低的光谱残差并不等价于更准确的真实厚度恢复。Hybrid-PINN 获得最低平均厚度 MAE；Multiscale 版本的 seed 间波动最小。所有方法的预测标准差比均远低于 1，提示在该单光谱、20 参数任务中仍存在明显输出收缩。

完整逐 seed 结果见 `tables/tandem_main_by_seed.csv`，聚合结果见 `tables/tandem_main_aggregate.csv`。

## 5. cINN 多候选结果

cINN 的 posterior mean、posterior median、best-of-64 Oracle 与最低光谱残差选择的厚度 MAE 分别为 30.527、31.753、26.314 和 38.642 nm。候选多样性为 31.743 nm，collapse ratio 为 0.983，表明候选并未数值塌缩。

best-of-K Oracle 从 K=1 的 39.207 nm 改善至 K=64 的 26.314 nm，显示候选集合中存在覆盖更接近真值解的能力。然而 Oracle 直接利用真实厚度选择候选，只能作为事后覆盖能力诊断，绝不能视为可部署性能。相反，最低光谱残差规则的 MAE 为 38.642 nm，进一步说明该规则不能可靠选出真实厚度。

相关数据见 `tables/cinn_summary.csv` 与 `tables/best_of_k.csv`。

## 6. Jacobian 弱方向分析

在 512 个固定 test 样本上计算局部 TMM Jacobian 并进行 SVD。条件数中位数为 425.742，90% 分位数为 1359.003；熵有效秩中位数为 7.846，远低于 20 个参数维度，支持局部可辨识性受限的判断。

候选差异在最弱的 3、5、8 个右奇异向量子空间中的平均能量分别为 0.1557、0.2531 和 0.4056；对应随机方向基线分别为 0.1505、0.2498 和 0.4007。候选差异相对随机方向只有轻微升高。本阶段未实施 paired bootstrap 置信区间与 permutation p-value，因此不能宣称候选差异显著集中于弱方向。更审慎的结论是：局部 Jacobian 显示出显著病态性，但当前 cINN 候选的弱方向富集证据不足以支持强结论。

详见 `tables/jacobian_summary.csv`、`tables/weak_direction_projection.csv` 和 `tables/random_direction_baseline.csv`。

## 7. 候选管理、区间与风险提示

校准集给出的逐层边际 conformal 半径在目标覆盖率 0.80、0.90 和 0.95 时分别为 48.201、53.944 和 56.930 nm。这里记录的是校准半径，不应被误写为 test 或 external 的已验证覆盖率。

采用“候选与 Hybrid anchor 距离 + 光谱残差”的歧义评分后，保留 100%、90%、75%、50% 与 25% 样本时，接受样本的事后 MAE 分别为 30.493、30.341、30.238、30.047 与 29.843 nm。风险筛选带来温和的单调改善，但幅度有限，尚不足以声称建立了强可靠的高风险识别器。

详见 `tables/candidate_selection.csv`、`tables/conformal_coverage.csv` 和 `tables/risk_coverage.csv`。

## 8. 典型样本与图表

图件以 PNG 和 PDF 同时保存于 `results/stage38_tandem_cinn_jacobian/figures/`。关键图包括 Tandem/监督对照、best-of-K 饱和曲线、Jacobian 奇异值与弱方向能量、候选选择、coverage–width 和 risk–coverage 图。典型样本图中的真实厚度仅为事后评估注释，不参与候选选择。

## 9. 失败、限制与解释边界

1. 单光谱强度不包含复反射相位，20 层独立厚度反演具有天然弱可辨识性。
2. Tandem-only 的低光谱误差不能解释为真实厚度正确；这是本实验直接观察到的反例。
3. cINN Oracle 的收益不能部署，最低光谱残差选择也没有恢复真实候选的可靠性。
4. Jacobian 是局部线性证据，不能单独证明全局多解；当前弱方向富集仅呈轻微趋势，未完成显著性检验。
5. conformal 表当前报告的是 calibration 半径，而非 test/external 覆盖率；完整覆盖率验证仍是后续工作。
6. 所有数据均为 TMM 合成数据，不代表仪器噪声、材料不确定性或真实薄膜非理想性。

## 10. 结论

在统一的 `[40,160)` nm、20 层独立厚度和单法向反射光谱条件下，Physics-Tandem 能够直接优化光谱一致性，但并未保证真实厚度精度；Hybrid-PINN 在当前比较中给出了更好的参数—光谱折中。cINN 可以生成具有较大差异的候选集合，并在 Oracle 诊断下显示覆盖潜力，但最低光谱残差不能可靠地选出真实厚度。局部 Jacobian 分析确认了明显的病态性，不过目前尚无足够统计证据声称 cINN 差异显著集中于弱方向。因而，当前更合理的输出形式是点估计、候选集合、校准区间和风险提示的组合，而不是对单条光谱作唯一真实厚度恢复的断言。
