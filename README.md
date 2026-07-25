# 基于物理信息神经网络（PINN）的分光干涉厚度反演方法研究

本仓库记录的不是“多层膜材光谱色散干涉精准建模与参数反演”总课题的全部内容，而是其中一个明确的算法子任务：在膜系结构、材料种类、层数和层序已知的条件下，研究如何由**单条法向反射强度光谱**直接反演 20 层薄膜的逐层真实膜厚。

正向模型采用传递矩阵法（Transfer Matrix Method, TMM），反演模型采用一维残差卷积神经网络；PINN 在训练阶段把预测膜厚重新送入可微 TMM，通过光谱重构误差引入物理约束。

> 当前研究结论：PINN 能够带来有限但可复现的平均精度改善，并提高训练稳定性、光谱物理一致性和噪声鲁棒性；但在只有一条反射强度光谱时，20 个独立膜厚参数存在明显的弱可辨识性和近似多解，不能把最低光谱残差直接解释为唯一真实膜厚。

---

## 1. 课题归属与研究边界

### 1.1 与总课题的关系

总课题为：

```text
课题1：多层膜材光谱色散干涉的精准建模与参数反演
指南2.7：分光干涉型厚度测量模块
```

总课题同时包含非理想表面建模、厚膜频谱分析、超薄膜模型拟合、信号补偿与提取、材料数据库、软件集成和测试验证等内容。本仓库只对应其中：

```text
高精度光谱色散干涉模型参数反演算法
    -> 模式2：基于模型拟合的超薄膜多参数反演
        -> 深度学习 / PINN 薄膜厚度反演
```

### 1.2 本课题包含的内容

```text
1. 建立理想相干多层膜 TMM 正向模型；
2. 使用 TMM 生成已知真实膜厚的合成反射光谱；
3. 构建单光谱到 20 层膜厚的神经网络；
4. 通过可微 TMM 将物理一致性加入网络训练；
5. 比较 NN 与 PINN 的精度、稳定性和噪声鲁棒性；
6. 分析单光谱 20 参数反问题的输出收缩、近似多解和可辨识性边界。
```

### 1.3 不属于本课题最终交付范围的内容

以下内容可以作为背景、辅助对照或未来工作，但不能写成当前子课题已经完成的核心成果：

```text
- 粗糙界面、变折射率、混合材料和膜厚不均匀的统一非理想模型；
- 厚膜 FFT / DFT 频谱测厚；
- 非相干层补偿、变分模态分解和小波信号重构；
- 多角度、多偏振、透射率等额外实测输入；
- 椭偏仪、SEM 等第三方实测验证；
- 总课题的软件模块、仪器集成、专利和整体验收指标。
```

---

## 2. 最终任务定义

总课题指标要求单层膜厚小于 `0.05 μm`，因此当前课题对齐后的正式任务采用每层膜厚 `[10,50) nm`，而不是早期实验使用的 `30–70 nm`。

| 项目 | 当前课题口径 |
| --- | --- |
| 膜系 | `Air / (SiO2 / TiO2)^10 / Si` |
| 膜层数 | 20 层 |
| 已知量 | 材料、层数、层序、材料色散和波长采样坐标 |
| 未知量 | 20 个相互独立的真实膜厚 |
| 膜厚范围 | 每层 `[10,50) nm` |
| 波长范围 | `400–900 nm` |
| 测量输入 | 一条法向反射强度光谱 `R(λ)` |
| 网络输出 | `d = [d1,d2,...,d20]` |
| 测试方式 | 单次网络前向传播 |
| 当前数据 | 以 TMM 合成数据为主，实测数据尚未接入 |

任务可以写成：

```text
单条法向反射强度光谱 R(λ)
        -> 1D Residual CNN-PINN
        -> 20 层逐层膜厚 [d1,d2,...,d20]
```

代码中可把归一化波长作为固定坐标通道输入网络，但它只是该反射光谱的采样坐标，**不是第二条测量光谱，也不构成额外观测信息**。

“真实膜厚”在当前合成实验中指生成光谱时使用的 ground-truth 标签；在未来实测阶段，必须由 SEM、TEM、椭偏或其他独立方法提供参考真值，不能仅凭 TMM 光谱拟合结果自证为真实厚度。

---

## 3. 方法概览

### 3.1 正向与反演链路

```text
真实膜厚 d_true
    -> TMM 正向仿真
    -> 单条反射率光谱 R_input(λ)
    -> 1D Residual CNN
    -> 预测膜厚 d_pred
    -> 可微 TMM
    -> 重构光谱 R_recon(λ)
```

普通 CNN-NN：

```text
L_total = L_thickness
```

CNN-PINN-Multiscale：

```text
L_total = L_thickness + beta * L_multiscale_spectrum
```

多尺度光谱核为：

```text
[1, 5, 11, 21]
```

物理权重在训练早期通过梯度比例自动校准，目标加权物理梯度比例为 `0.03`。该值只代表校准时刻的目标比例。

### 3.2 主网络

网络接收反射率和固定波长坐标编码，使用一维膨胀残差 CNN 提取光谱峰谷、包络和跨波段特征。输出经 sigmoid 映射到规定膜厚范围：

```text
d_pred = lower + (upper - lower) * sigmoid(y)
```

### 3.3 当前物理假设

```text
1. 各层均匀、各向同性，界面光滑且平行；
2. 使用相干 TMM；
3. 法向入射，只使用反射强度 R(λ)；
4. 材料 n(λ)、k(λ) 已知并固定；
5. 不同时反演粗糙度、材料色散和横向不均匀；
6. 不考虑基底背面反射和仪器响应误差；
7. 厚度和波长单位均为 nm。
```

NumPy complex128 TMM 与 PyTorch 可微 TMM 已完成独立交叉验证，最大绝对误差约 `9.21e-15`，有限差分梯度检查通过。

---

## 4. 结果如何使用

### 4.1 当前课题对齐结果：Stage 21

Stage 21 将任务对齐到每层 `[10,50) nm` 的 20 层单光谱反演，checkpoint 只按 validation MAE 选择，external 数据不参与调参。当前最佳 clean MAE 约为：

```text
7.99 nm
```

这个结果应被表述为“单光谱 20 层有界反演 benchmark”，同时必须报告输出收缩和可辨识性限制，不能表述为已经高精度、唯一地恢复了 20 层真实膜厚。

### 4.2 历史方法证据：Stage 18–19

Stage 18–19 使用早期 `30–70 nm`、主要 256 点协议，系统比较了相同 CNN 骨干下的 NN 和三种 PINN 物理损失。固定 12 个 checkpoint 在三个独立外部合成数据集、共 15000 个样品上的结果为：

| 方法 | Clean MAE / nm | 模型 seed 标准差 / nm |
| --- | ---: | ---: |
| CNN-NN | 8.029 | 0.215 |
| PINN-MSE | 7.985 | 0.079 |
| PINN-MSE+D1 | 7.949 | 0.128 |
| **CNN-PINN-Multiscale** | **7.931** | **0.072** |

该组结果证明多尺度物理损失具有稳定性和抗噪声价值，但由于膜厚范围不完全符合最终 `<50 nm` 指标，它应作为**方法开发与消融证据**，不能替代 `[10,50) nm` 的最终课题结果。

### 4.3 可辨识性诊断：Stage 22–37

| 诊断 | 主要发现 |
| --- | --- |
| 6 / 10 / 20 层趋势 | 层数增加后误差和局部病态性明显增加 |
| 1024 / 2048 点 | 2048 点未显示稳定的额外独立信息增益 |
| cINN 多候选 | Oracle 候选更好，但无法仅靠光谱残差可靠选择 |
| TFNN 多起点 | 可得到多个不同膜厚、但光谱残差都很低的解 |
| 候选校准与切换 | 能避免部分失败，但未稳定超过确定性 CNN |
| Jacobian 诊断 | 6→10→20 层时条件数显著恶化、相对有效秩下降 |
| conformal 候选集合 | 可校准覆盖率，但达到较高覆盖率需要较宽的厚度集合 |
| 单光谱歧义审计 | candidate oracle 与 posterior median 存在明显差距，歧义与 Jacobian 病态性相关 |
| 信息波长选择 | 在 nearest-library 诊断代理中，D-optimal/敏感度选择未稳定优于均匀采样 |

Stage35–37 已完成独立代码与 CPU smoke：它们分别研究 layer-token 结构化 PINN、Jacobian/SVD 辅助损失和主动困难样本/近碰撞诊断。Stage35 的单 seed、低预算 quick 尚未达到历史正式 benchmark，故三阶段的正式结论仍待统一的多 seed 实验，不能提前写成性能提升。

这些结果支持：单条反射强度光谱可以用于统计估计，但不足以保证 20 个独立膜厚的全局唯一恢复。

### 4.4 辅助对照：Stage 9–12

多角度 s/p 反射率能够显著提高可辨识性，集成与物理精修在外部合成数据上达到约 `3.794 ± 0.012 nm`。但这使用了多条角度和偏振光谱，**不符合本课题“输入只有一个反射光谱”的约束**，只能作为“增加观测信息后的性能上限”对照。

### 4.5 Five-layer 辅助分支：局部 CNN 与候选输出

该分支用于理解“逐层局部网络能否缓解层间干扰”，是独立的五层合成方法流程实验，**不编号为 Stage5**，也不替代 20 层正式 benchmark。结构为 `Air / Si3N4 / a-Si / Si3N4 / a-Si / Si3N4 / Cu`；输入是 `430–750 nm` 的 300 点单条反射率光谱，Si3N4 厚度范围为 `300–600 nm`、a-Si 为 `150–300 nm`。

早期 v1 在当前特征矩阵约定下把吸收材料的正消光系数错误写成 `n+i k`，会产生非物理放大并被反射率裁剪掩盖；v1 仅保留溯源，不能用于物理结论。v2 使用 `n-i k` 后，在 10,000 个独立 clean external 合成样品上得到：

| 方法 | 总体 MAE / nm | 说明 |
| --- | ---: | --- |
| 五个独立 local CNN | **23.04** | 每层一个完整 CNN；五层总参数 55,685 |
| 参数量近似的 shared CNN | 48.82 | 一个共享卷积编码器同时输出五层；54,401 参数 |

local CNN 的逐层 MAE 为 `0.63 / 8.87 / 41.96 / 18.16 / 45.59 nm`。局部网络显著优于共享编码器，但第 3、5 层仍困难；这不证明局部网络已经解决单光谱多解性。

在同一支线的 100 样品诊断子集上，12 个不访问真实厚度的初值经有界 TMM 精修后，单点 local CNN MAE 为 `22.51 nm`，`best-of-12 oracle` MAE 为 `6.75 nm`，仅按光谱 MSE 选择候选的 MAE 为 `12.23 nm`，oracle `≤5 nm` 覆盖率为 `71%`。oracle 只表示真实值是否落在候选集合内，不能部署。随后以 50 个样品校准、50 个样品测试的波长重采样门控，单解子集 MAE 为 `12.04 nm`，但低可信子集的 `best-of-3` oracle MAE 仍为 `24.33 nm`。因此当前门控只能保守标记部分单解，尚不能保证低可信样品的候选覆盖。

下一步是小规模五维 cINN 候选生成，并以 `best-of-K oracle`、`≤5 nm` 覆盖率、spectrum-selected MAE 和候选多样性共同判断是否值得保留；不应只靠继续增加单点 CNN 的训练 epoch。

### 4.6 Kim 2020 两层 CNN + LM 方法流程复现

本项目还复现了论文 *Improved Measurement of Thin Film Thickness in Spectroscopic Reflectometer Using Convolutional Neural Networks* 的核心链路：TMM 生成 `Air / Si3N4 / a-Si / Cu` 两层反射谱，CNN 从 300 点光谱回归两层连续厚度，再以 CNN 初值 ±40 nm 做有界 LM/TMM 精修。它是**方法流程复现**，不是论文试样或仪器的严格材料复现：材料使用公开候选 `Si3N4_Luke.txt`、`aSi_Franta.txt`、`Cu_Johnson.txt`，且评估为无噪声、模型一致的合成闭环。

修正吸收材料 TMM 符号后，v2 在 100 个独立 clean synthetic external 样品上的 CNN 初值 MAE 为 `0.609 nm`（RMSE `0.790 nm`）；CNN+有界 LM 为 `1.37×10⁻⁶ nm`。后一个近乎零的值来自“同一 TMM 生成、同一 TMM 反演”的封闭无噪声条件，不能当作实测精度或 CNN 单独精度。其可迁移的方法性结论是：在两层、模型一致条件下，CNN 可提供足够好的局部初值，使 LM 避免不合适的宽范围搜索。

完整配置、论文图形对应关系与边界见 `results/kim2020_cnn_lm_paper_protocol_v2/kim2020_reproduction_experiment_report.md`。

---

## 5. 阶段路线图

| 阶段 | 内容 | 在当前课题中的定位 |
| --- | --- | --- |
| Stage 1–3 | 单层、双层闭环 | 验证 TMM、NN、PINN 和评估链路 |
| Stage 4–8 | 多层自由度、参数化与 20 层随机膜 | 建立 20 层任务并发现输出收缩 |
| Stage 9–12 | 多角度、多偏振、集成与精修 | 非最终输入条件的辅助性能上限 |
| Stage 13–19 | `30–70 nm` 单光谱方法开发 | PINN 损失、网络结构和稳定性证据 |
| Stage 20 | 宽膜厚范围 | 采样和全局逆映射边界研究 |
| **Stage 21** | **`[10,50) nm` formal alignment** | **当前课题对齐 benchmark** |
| Stage 22–37 | 层数、分辨率、多解、校准、波长选择与辅助训练 | 解释 20 层单光谱任务的能力边界 |
| Stage 38 | Physics-Tandem、cINN 与 Jacobian 多解分析 | 独立补充实验，强化多解性证据 |
| Stage 39–39A | 骨干架构审计与过拟合修复 | 冻结数据 pilot；结论为不替换主线 CNN |
| Stage 40 | 文献引导的结构先验 | 探索文献启发的网络结构 |
| Stage 41–42 | ResU-Net 对照 / 架构候选筛选 / 标称厚度偏差 | 最终架构探索与偏差分析 |
| **final_unified** | **40–160 nm、2048点、3-seed 统一主线** | **终局 benchmark + bootstrap + 6/10/20 层扫描** |
| Kim 2020 复现（独立对照） | 两层 CNN 初值 + 有界 LM | 验证论文式”CNN 缩小物理搜索范围”的方法流程 |
| Five-layer（独立支线） | 局部 CNN、TMM 多候选与门控 | 探索局部网络和候选输出 |

详细实验过程、数值、命令和结果索引见 [`docs/PROJECT_LOG.md`](docs/PROJECT_LOG.md)。

---

## 6. 项目结构

```text
pinn_thinfilm/
├─ README.md                   # 本文件：课题边界、任务定义、关键结果
├─ .gitignore
├─ materials/                  # SiO2、TiO2、Si 的 n/k 数据
├─ data/                       # 训练/验证/测试数据（不提交）
├─ configs/                    # Stage38–40 及 final_unified 实验配置文件
├─ src/                        # 全部实验脚本（Stage 1–42、five_layer、Kim2020复现）
├─ scripts/                    # 运行脚本（.ps1 / .cmd）
├─ docs/                       # 项目文档
│  ├─ PROJECT_LOG.md           # 完整阶段记录
│  ├─ PROJECT_FILE_GUIDE.md    # 文件导航指南
│  └─ EXPERIMENT_CATALOG.md    # 实验目录与阶段结论索引
├─ reports/                    # Stage38–39A 及 final_unified 实验报告
├─ results/                    # 正式实验结果、checkpoint 和图表
├─ paper/                      # 参考文献 PDF
├─ tests/                      # Stage39A 固定子集回归测试
├─ five_layer_40_160_portable/ # 五层便携实验包
├─ five_layer_b6_only_portable_v1/       # B6架构便携实验包
├─ five_layer_sin_defect_b6lr_portable_v1/ # SiN缺陷便携实验包
├─ ten_layer_b6_sharded_10m_portable_v1/  # 十层10M样本便携实验包
└─ 10layer_10M_experiment_extracted/     # 十层10M实验解压版
```

> 便携实验包子目录中的 `data_cache_*/`、`results/`、`_smoke_*/`、`_audit_*/` 和 `*.zip` 均被 `.gitignore` 排除，不在仓库中。

---

## 7. 环境安装

```powershell
cd pinn_thinfilm
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install numpy matplotlib scikit-learn tqdm scipy
```

CUDA 版 PyTorch：

```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

CPU 版：

```powershell
pip install torch torchvision torchaudio
```

检查环境：

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

---

## 8. 快速冒烟测试

单层基础链路：

```bash
python src/dataset.py --output-dir data_smoke --num-samples 120
python src/stage2_experiments.py --data-dir data_smoke --results-dir results_smoke/stage2 --epochs 1 --batch-size 32 --retrain
```

20 层相关正式脚本运行前先检查参数：

```bash
python src/<script_name>.py --help
```

---

## 9. 主要复现入口

### 9.1 基础链路与参数化实验

```text
src/stage2_advanced_experiments.py
src/stage3_bilayer_experiments.py
src/stage4_multilayer_experiments.py
src/stage4_periodic_shared_experiments.py
src/stage4_grouped_thickness_experiments.py
src/stage5_refinement_experiments.py
src/stage6_segmented_interval_random_experiments.py
src/stage7_process_error_experiments.py
src/stage8_random_multilayer_experiments.py
```

### 9.2 历史 `30–70 nm` 方法开发

```text
src/stage13_single_spectrum_pinn.py
src/stage14_pinn_guided_tfnn_refinement.py
src/stage15_multihypothesis_pinn.py
src/stage16_physics_candidate_ranker.py
src/stage17_optical_path_aware_pinn.py
src/stage18_final_pinn_comparison.py
src/stage19_fixed_checkpoint_validation.py
src/stage20_wide_thickness_range_suite.py
```

### 9.3 当前 `[10,50) nm` 课题对齐与诊断

```text
src/stage23_from_scratch.py
src/stage23B_resolution_diagnosis.py
src/stage24_cinn_multisolution_diagnosis.py
src/stage25_tfnn_multistart_diagnosis.py
src/stage26_candidate_selection_constraints.py
src/stage27_selector_calibration.py
src/stage28_conservative_candidate_switch.py
src/stage29_multisolution_reporting.py
src/stage30_structure_identifiability_diagnosis.py
src/stage31_layer_count_identifiability_trend.py
src/stage32_conformal_multisolution_coverage.py
src/stage33_single_spectrum_ambiguity_audit.py
src/stage34_informative_wavelength_selection.py
src/stage35_layer_token_iterative_pinn.py
src/stage36_identifiability_aware_training.py
src/stage37_active_hard_sample_learning.py
```

课题对齐复现时必须保存：运行命令、代码版本、模型与数据 seed、材料文件 hash、膜厚范围、波长范围、光谱点数、物理损失权重、checkpoint 选择规则，以及 external 数据是否参与选择。

---

## 10. 评价与报告规范

正式结果至少联合报告：

```text
逐层/平均 MAE
相关系数 Corr
输出幅度 Std ratio
光谱重构误差
模型 seed 与数据 seed 波动
中点预测 baseline
噪声鲁棒性
```

必须遵守：

1. 低光谱误差不等于真实逐层膜厚正确；
2. Oracle 候选只能作为诊断上限；
3. Jacobian 只能提供局部可辨识性证据；
4. 多角度结果不能写成单光谱结果；
5. 合成数据性能不能直接等同于实测性能；
6. `[10,50) nm` 是当前课题口径，`30–70 nm` 只能作为历史方法开发协议。

---

## 11. 当前缺口与下一步

```text
1. 在完全统一的 [10,50) nm、20 层、单光谱协议下冻结并汇总 Stage23–34 的正式结果；
2. 冻结验证集选模规则，并在独立 external 合成数据上报告最终结果；
3. 补齐材料 n/k 的来源、版本、下载日期和文件 hash；
4. 加入仪器噪声、波长偏移、基线漂移和材料色散扰动；
5. 获取真实反射光谱及独立逐层膜厚参考真值；
6. 在无法唯一反演时，报告多个候选和不确定性，而不是宣称唯一真实解。
```

---

## 12. 文档导航

- `README.md`：课题边界、最终任务、关键结果和复现入口；
- `docs/PROJECT_LOG.md`：Stage 1–38、Kim 2020 方法流程复现与 Five-layer 辅助分支的实验过程、参数、结果和阶段判断；
- `docs/CODE_WALKTHROUGH.md`：代码结构与实现说明；
- `results/**/report.md`：各阶段自动生成的结果报告。

---

## Stage 38：Physics-Tandem、cINN 与 Jacobian 多解分析（独立补充实验）

Stage 38 在独立的合成数据协议下完成：Air / (SiO2 / TiO2)^10 / Si、20 层独立厚度、`[40,160)` nm、400–900 nm 的 1024 点单条法向反射强度光谱。该协议与当前课题主线的 `[10,50)` nm formal alignment 不同，因此其结果应作为独立的 Physics-Tandem 与多解诊断补充证据，不能替代主线 benchmark。

正式 3-seed 对比中，Hybrid-PINN 的厚度 MAE 最低（28.372 nm），Physics-Tandem 的光谱 MSE 最低（0.05306）但厚度 MAE 最差（32.281 nm）。这直接说明：低光谱残差并不意味着真实厚度恢复正确。cINN 的 best-of-64 Oracle MAE 为 26.314 nm，但最低光谱残差候选的 MAE 为 38.642 nm；Oracle 仅用于事后候选覆盖诊断，不能部署。512 个 test 样本的局部 Jacobian 条件数中位数为 425.742、熵有效秩中位数为 7.846；候选差异在弱方向上的能量仅轻微高于随机基线，尚未形成显著富集结论。

完整报告见 [`reports/stage38_tandem_cinn_jacobian_report.md`](reports/stage38_tandem_cinn_jacobian_report.md)，原始表格、图件和 checkpoint 位于 `results/stage38_tandem_cinn_jacobian/`。

---

## Stage 39–39A：骨干结构审计与过拟合修复（已完成；未进入 formal）

Stage 39 使用主线 Stage13 已冻结的 2048 点数据和相同 train split，比较当前 1D CNN、纯 MLP 与 CNN+MLP Hybrid。TMM 闭环和数据对齐均通过；但初始 256 样本、300 epoch 的检查中，MLP/CNN/Hybrid 的 MAE 分别为 20.37 / 21.20 / 3.89 nm，未满足原先“三者均不大于 2 nm”的过拟合门槛，因而没有直接运行 formal。

Stage 39A 不覆盖上述历史结果，而是在完全相同的固定 256 样本上进行训练链路审计和受控修复。固定子集、厚度、反射率和输入张量的 SHA256 均已保存；256 个样本的 TMM 闭环为 mean MSE=0、max abs error=0，所有可训练参数均进入 optimizer，Hybrid 的卷积分支与全局 MLP 分支均获得非零梯度。

| 固定 256 样本设置 | 最佳 train MAE / nm | 说明 |
| --- | ---: | --- |
| 原 Stage39 Hybrid checkpoint 复算 | 3.888 | 原结果可复现 |
| Hybrid，sigmoid + MSE、无 dropout/weight decay | 0.0400 | 训练链路通过 |
| Hybrid，线性归一化输出 + MSE、无正则 | **0.00556** | PASS-STRONG |
| MLP，线性输出 + MSE | 1.440 | PASS |
| CNN，pool=32 | 1.745 | PASS |
| CNN，pool=64 | **0.960** | PASS；仅为小样本池化消融 |
| CNN，pool=128 | 2.405 | 未通过 PASS |

单样本 Hybrid 训练 MAE 为 `9.92e-6 nm`。因此，Stage39 初始失败不能被解释为“网络没有容量”或“数据/梯度链路错误”；主要限制来自此前的 dropout、weight decay、L1 损失和有限训练预算的组合。这个结论只涉及固定训练子集记忆能力，**不**代表已经解决 20 层单光谱反演的弱可辨识性。

受控 pilot 采用冻结数据的 12000 训练样本和不重叠的 2000 validation 样本、20 epoch，仅比较监督厚度损失：当前 CNN validation MAE 为 `28.174 nm`、std ratio 为 `0.386`；最佳 Hybrid 为 `28.938 nm`、std ratio 为 `0.225`。Hybrid 不仅未比 CNN 改善 `0.5 nm`，反而差 `0.764 nm` 且输出收缩更强。因此 Stage39A 的正式决定为：**不进入 Stage39 formal，不替换主线 CNN**。

该阶段支持的谨慎结论是：Hybrid 具有明显更强的训练集记忆能力，但没有形成稳定泛化优势；20 层问题的正式瓶颈不能仅归因于当前 CNN 的池化或容量。报告见 [`reports/stage39a_overfit_repair_report.md`](reports/stage39a_overfit_repair_report.md)，表、图和 checkpoint 位于 `results/stage39a_overfit_repair/`。
