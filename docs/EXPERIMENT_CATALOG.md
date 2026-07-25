# 实验目录与阶段结论索引（Stage 1–39）

## 阅读规则：先看实验条件，再看 MAE

本项目确实完成了几十个实验，但它们并不属于同一个问题设置。比较任何两个 MAE 前，必须先确认膜层数与厚度范围、输入是否都只有单条法向反射光谱、材料/采样/数据划分是否一致，以及结果是正式多 seed、单 seed、quick/smoke 还是 oracle/物理精修上限。

| 状态 | 含义 | 能否作为正式性能结论 |
|---|---|---|
| **正式主线** | 协议明确，有 checkpoint、外部评估或审计 | 可以，但只限对应协议 |
| **历史方法证据** | 已完成且有价值，但任务范围不同 | 只能说明方法趋势 |
| **探索诊断** | 定位可辨识性、多解性或结构问题 | 可解释原因，不是精度 benchmark |
| **smoke / quick / probe** | 可运行性、低预算或资源检查 | 不可报告为正式性能 |

---

## A. 基础链路与自由度建模：Stage 1–7

| 阶段 | 核心问题 | 代表性结果目录 | 状态与结论 |
|---|---|---|---|
| Stage 1 | 单层膜 TMM—数据—网络最小闭环 | `results/stage1/` | 基础验证：确认 TMM 生成、回归训练和评价链路可运行。 |
| Stage 2 | 单层膜范围、噪声和样本量敏感性 | `results/stage2/` | 单参数问题可较稳定反演，不能外推到多层独立参数。 |
| Stage 3 | 固定结构双层膜；MLP 与 1D CNN | `results/bilayer/`、`results/bilayer_analysis/` | 局部波长模式可被 1D CNN 利用；噪声与厚度范围会影响难度。 |
| Stage 4A | 每层独立厚度的全参数多层膜 | `results/multilayer/` | 首次明确观察到自由度增加后的输出收缩和反演困难。 |
| Stage 4B | 周期共享厚度参数 | `results/periodic_shared*` | 将多层约束为少数共享变量后显著变容易：困难主要来自独立自由度。 |
| Stage 4C | 分组厚度参数化 | `results/grouped_thickness*` | 分组数增多时性能退化，构成“自由度越高越难”的早期证据。 |
| Stage 5（历史） | NN/PINN 初值 + least-squares/TMM 精修 | `results/stage5_refinement*` | 精修可改善局部解，但依赖初值和模型一致性，不能保证跳出近似等效解。 |
| Stage 6 | 100 层分段区间随机厚度 | `results/stage6_*` | 高维参数化/范围扫描，说明逐层独立厚度反演会迅速恶化。 |
| Stage 7 | 100 层制程误差模型 | `results/stage7_*` | 低维制程参数比逐层独立厚度更可辨识，结构先验有价值。 |

**本组结论：** TMM 与神经网络链路可靠；降低独立未知数维度能显著改善反演。

---

## B. 20 层随机膜与增强观测对照：Stage 8–12

| 阶段 | 核心问题 | 代表性结果目录 | 状态与结论 |
|---|---|---|---|
| Stage 8 | 20 层完全随机膜；层数、范围、R/T/RT、MLP/CNN、Tandem | `results/stage8_*` | 20 个独立厚度下已出现明显输出收缩；CNN 通常优于简单 MLP。 |
| Stage 9 | 多角度/多偏振反射 | `results/stage9_*` | 增加角度/偏振后精度显著提升；但不符合最终单光谱约束。 |
| Stage 10 | 多角度 PINN 权重、20→40 层扩展、CNN/LSTM | `results/stage10_*` | 仅换网络无法抵消自由度上升；与单谱主线应分开。 |
| Stage 11 | 20 层多角度主结果套件 | `results/stage11_20layer_main_suite_30_70_sp/` | 已完成历史对照；用于证明增强观测有效。 |
| Stage 12 | 多角度集成与可微 TMM 精修 | `results/stage12_*` | 在增强观测条件下可得到较低误差，但不是一次单谱 CNN 推理指标。 |

**本组结论：** 增加独立观测信息是最有效的方向，是“信息不足而不仅是模型不足”的直接证据。

---

## C. 严格单光谱 CNN/PINN 方法开发：Stage 13–20

| 阶段 | 核心问题 | 代表性结果目录 | 状态与结论 |
|---|---|---|---|
| Stage 13 | 严格单谱 20 层基线、TMM 审计、beta 与多尺度损失 | `results/stage13_single_spectrum_pinn_20layers_30_70/` | 奠定 `Stage13CNN` 与可微 TMM 主骨架；TMM 和梯度检查通过。 |
| Stage 14 | PINN 引导 TFNN 局部精修 | 对应 `src/stage14_*` | 可降低部分光谱误差；多初值会到达不同厚度解。 |
| Stage 15 | 多候选 PINN | 对应 `src/stage15_*` | 候选集合比单点预测更适合弱可辨识性问题。 |
| Stage 16 | 物理信息候选排序器 | 对应 `src/stage16_*` | 光谱一致性可辅助排序，但不能稳定选中真实候选。 |
| Stage 17 | 波数域、双分支、层查询结构 | 对应 `src/stage17_*` | 架构变体没有消除单谱弱可辨识性。 |
| Stage 18 | 单谱 NN/PINN 正式多 seed 比较 | 对应 Stage18 报告/表格 | 旧 30–70 nm 协议下，多尺度物理损失有有限平均收益。 |
| Stage 19 | 固定 checkpoint 的 independent external/noise | `results/stage19_fixed_checkpoint_validation_v1/` | 验证早期选择并非仅依赖内部验证集，仍属旧协议。 |
| Stage 20 | 宽厚度范围与可辨识性边界 | `results/stage20_wide_thickness_range_suite_v1/` | 厚度范围变宽时误差和歧义加剧，先验范围很关键。 |

**本组结论：** 物理约束能改善谱一致性，并在部分协议下带来有限 MAE 收益；无法保证唯一恢复独立厚度向量。

---

## D. 课题对齐与单谱可辨识性诊断：Stage 21–34

| 阶段 | 核心问题 | 代表性结果目录 | 状态与结论 |
|---|---|---|---|
| Stage 21 | 20 层 `[10,50)` nm 课题对齐 benchmark | `results/stage21_sub50nm_alignment_formal_v1/` | **正式课题对齐基准**：最佳 clean MAE 约 7.99 nm；仍需报告输出收缩和可辨识性限制。 |
| Stage 22 | 6/10/20 层快速趋势 | `results/stage22_layer_count_quick_v1/` | quick 诊断：层数增加时反演退化，不是多 seed 显著性结论。 |
| Stage 23A | local_A/local_B，共享与局部 CNN | `results/stage23_from_scratch_v1/`、`stage23_local_cnn_highres_tfnn_v1/` | 局部结构探索；不与统一 v2 直接混合。 |
| Stage 23B | 256/512/1024/2048 信息量诊断 | `results/stage23B_resolution_diagnosis_v1/` | 2048 点主要提高采样密度，未根治多解性。 |
| Stage 24 | cINN 多候选厚度分布 | `results/stage24_cinn_multisolution_v1/` | best-of-K oracle 有改善；仅按谱残差选候选不可靠。 |
| Stage 25 | TFNN 多起点物理精修 | `results/stage25_tfnn_multistart_v1/` | 不同初值可得膜厚不同、谱误差接近的解，支持近似等效解风险。 |
| Stage 26–29 | 候选选择、校准、保守切换、多解报告 | `results/stage26_*` 至 `stage29_*` | 可标记部分高风险样本，但无外部信息时不能保证选中真实候选。 |
| Stage 30 | 周期材料/结构复杂度 | `results/stage30_structure_identifiability_v1/` | 改变排列可改变相关性，应理解为结构先验诊断。 |
| Stage 31 | 6/10/20 层可辨识性趋势 | `results/stage31_layer_count_identifiability_v1/` | 支持层数升高时病态性增强。 |
| Stage 32 | conformal 多候选覆盖率 | `results/stage32_conformal_multisolution_coverage_v1/` | 可校准覆盖率，但高覆盖率需要较宽集合。 |
| Stage 33 | 单谱歧义审计 | `results/stage33_ambiguity_audit/` | 给出“低谱残差不等于低厚度误差”的样本级证据。 |
| Stage 34 | 信息波长选择 | `results/stage34_wavelength_selection/` | 启发式选波长未稳定优于均匀采样。 |

**本组结论：** 应使用“弱可辨识性、近似等效解风险、候选覆盖与风险标记”的语言，而不是承诺唯一反演。

---

## E. 结构化训练与架构审计：Stage 35–39A

| 阶段 | 核心问题 | 代表性结果目录 | 状态与结论 |
|---|---|---|---|
| Stage 35 | layer-token 逐层结构化 PINN | `results/stage35_*` | 代码、smoke、quick 完成；正式多 seed 证据不足。 |
| Stage 36 | Jacobian/SVD 可辨识性辅助训练 | `results/stage36_*` | smoke 完成；尚无正式性能结论。 |
| Stage 37 | 主动困难样本/近碰撞诊断 | `results/stage37_*` | smoke 完成；尚无正式收益证据。 |
| Stage 38 | Physics-Tandem、cINN 与 Jacobian 弱方向 | `results/stage38_tandem_cinn_jacobian/` | 已完成探索，强化候选与弱方向解释，非最终精度 benchmark。 |
| Stage 39 | MLP / 1D CNN / CNN+MLP Hybrid 审计 | `results/stage39_backbone_architecture/` | 冻结数据架构筛选；formal 未启动。 |
| Stage 39A | 过拟合修复与训练链路审计 | `results/stage39a_overfit_repair/` | 受控 pilot 和停止决定，不能称为新 SOTA。 |

---

## F. 两个独立支线

### Kim 2020 两层 CNN + LM 方法流程复现

目录：`results/kim2020_*`。已完成“CNN 给出局部初值 + 有界 LM/TMM 精修”的合成闭环方法复现。材料为公开候选，故不是论文实测样品或仪器的严格复现；其价值是验证 CNN 初值能缩小物理优化搜索范围。

### Five-layer 局部 CNN 与候选输出

目录：`results/five_layer_*`、`results/stage5_local_cnn_*`。局部 CNN 相较共享编码器更好，但深层仍困难；多起点/候选实验展示了 oracle 与真实可部署选择器之间的差距。此支线不应称为 Stage 5，也不替代 20 层主线。

---

## G. 当前统一冻结主线与终局补全：最优先引用

| 资产 | 目录 | 状态 |
|---|---|---|
| 统一 20 层基准训练 | `results/final_unified_40_160_v2/` | 40–160 nm、2048 点、固定数据与材料 hash 的 3-seed 主线。 |
| 统计与诊断补全 | `results/final_unified_40_160_v2_completion/` | 已完成 bootstrap、external A/B/C clean+noise、conformal、risk–coverage、Jacobian、6/10/20 层扫描和终局报告。 |

固定三 seed ensemble 的 CNN/M2/M3/M4 测试 MAE 分别为 27.100、27.247、26.912、26.823 nm；M4 相对 CNN 的配对差为 −0.277 nm（95% CI [−0.307, −0.247]），但 matching-seed 结果存在正负混合。6→10→20 层时，相对有效秩从 0.683 降至 0.390，Jacobian 条件数中位数从 15.7 升至 415.1。

详见 `results/final_unified_40_160_v2_completion/reports/final_unified_40_160_complete_report.md`。

---

## H. 保留但不作为平日阅读入口的产物

- `results_smoke/`、`results_debug/`；
- 名称含 `smoke`、`quick`、`probe`、`nightly`、`resume` 的结果目录；
- `*_v1` 与 `*_v2` 并存时，v1 保留作溯源，引用时须说明是否已修复物理/训练问题。

不建议直接删除任何大结果目录。若未来需释放磁盘，应先生成 manifest，并确认不再需要恢复训练、复核图表或支撑报告。

---

## 最终可引用结论（建议答辩口径）

1. 已实现单反射光谱到多层薄膜厚度的端到端合成反演流程，并验证物理链路正确。
2. 1D CNN/PINN 可提供统计预测；物理约束在固定协议下有有限收益，但不保证所有 seed 都优于 CNN。
3. 20 个独立厚度参数在单条反射强度光谱下存在明显弱可辨识性；层数增加时 Jacobian 病态性和预测误差都加重。
4. 低光谱残差不能解释为唯一正确厚度；候选、区间与风险标记比单一确定值更诚实。
5. 要显著提高实际逐层精度，优先增加独立观测信息或可信工艺先验，而非仅加深网络或延长训练。
