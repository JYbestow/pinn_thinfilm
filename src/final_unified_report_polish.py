"""Create the detailed Chinese technical report from frozen v2 result tables."""
from __future__ import annotations

import csv, json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ORDER = ["cnn_supervised", "pinn_mse", "pinn_mse_d1", "pinn_multiscale", "tandem"]
LABEL = {"cnn_supervised": "M1 CNN", "pinn_mse": "M2 PINN-MSE", "pinn_mse_d1": "M3 PINN-MSE+D1", "pinn_multiscale": "M4 PINN-Multiscale", "tandem": "M5 Tandem"}


def read(path: Path): return list(csv.DictReader(path.open(encoding="utf-8")))


def mean_by(rows, keys, field):
    out = defaultdict(list)
    for r in rows: out[tuple(r[k] for k in keys)].append(float(r[field]))
    return {k: float(np.mean(v)) for k, v in out.items()}


def fig_style():
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"], "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25})


def main() -> None:
    root = ROOT / "results" / "final_unified_40_160_v2"; figures = root / "figures"; figures.mkdir(exist_ok=True)
    # Codex Markdown treats ``D:/...`` as a URI scheme; prefixing the drive
    # path with ``/`` makes it an absolute local-file path for image rendering.
    figure_path = lambda name: "/" + (figures / name).as_posix()
    aggregate, layers, pilots = read(root / "tables" / "06_main_aggregate.csv"), read(root / "tables" / "10_per_layer_external.csv"), read(root / "tables" / "04_pilot_selection.csv")
    fig_style()
    # Figure 3: layer-wise error identifies whether the aggregate hides a layer-specific failure.
    values = mean_by([r for r in layers if r["split"] == "test" and float(r["sigma_R"]) == 0], ["model", "layer"], "mae_nm")
    mat = np.array([[values[(m, str(i))] for i in range(1, 21)] for m in ORDER])
    fig, ax = plt.subplots(figsize=(11, 4.2)); image = ax.imshow(mat, aspect="auto", cmap="YlOrRd", vmin=mat.min(), vmax=mat.max())
    ax.set_yticks(range(len(ORDER)), [LABEL[m] for m in ORDER]); ax.set_xticks(range(20), range(1, 21)); ax.set_xlabel("层编号（从入射侧开始）")
    ax.set_title("测试集逐层厚度 MAE（nm）"); color = fig.colorbar(image, ax=ax); color.set_label("MAE (nm)")
    fig.tight_layout(); fig.savefig(figures / "03_per_layer_mae_heatmap.png", dpi=200); plt.close(fig)
    # Figure 4: a diagnostic trade-off plot; it must not imply spectrum MSE is a proxy for thickness MAE.
    test = [r for r in aggregate if r["split"] == "test" and float(r["sigma_R"]) == 0]
    fig, ax = plt.subplots(figsize=(7, 4.8))
    colors = {"cnn_supervised": "#4C78A8", "pinn_mse": "#72B7B2", "pinn_mse_d1": "#F2CF5B", "pinn_multiscale": "#F58518", "tandem": "#E45756"}
    offsets = {"cnn_supervised": (8, -10), "pinn_mse": (8, 10), "pinn_mse_d1": (-32, 8), "pinn_multiscale": (-36, -14), "tandem": (8, 5)}
    for r in test:
        m = r["model"]; x, y = float(r["spectrum_mse_mean"]), float(r["mae_nm_mean"])
        ax.scatter(x, y, s=75, color=colors[m])
        ax.annotate(LABEL[m].split()[0], (x, y), xytext=offsets[m], textcoords="offset points", fontsize=9, color="#222222")
    ax.set_xlabel("重构光谱 MSE（越低越好）"); ax.set_ylabel("厚度 MAE（nm，越低越好）"); ax.set_title("测试集：重构光谱 MSE 与厚度 MAE")
    fig.tight_layout(); fig.savefig(figures / "04_spectrum_mse_vs_thickness_mae.png", dpi=200); plt.close(fig)
    pilot_table = "\n".join(f"| {LABEL[r['model']]} | {float(r['beta']):g} | {float(r['prior']):g} | {int(r['batch_size'])} | {float(r['best_validation_mae_nm']):.3f} |" for r in pilots)
    test_table = "\n".join(f"| {LABEL[r['model']]} | {int(r['n_seeds'])} | {float(r['mae_nm_mean']):.3f} ± {float(r['mae_nm_std']):.3f} | {float(r['rmse_nm_mean']):.3f} | {float(r['spectrum_mse_mean']):.6f} | {float(r['std_ratio_mean']):.3f} | {100*float(r['relative_improvement_over_midpoint']):.2f}% |" for r in test)
    external = [r for r in aggregate if r["split"] == "external_A"]
    noise_table = "\n".join(f"| {LABEL[m]} | " + " | ".join(f"{float(next(r['mae_nm_mean'] for r in external if r['model']==m and float(r['sigma_R'])==s)):.3f}" for s in (0., .002, .005, .01)) + " |" for m in ORDER)
    config = json.loads((ROOT / "configs" / "final_unified_40_160_v2.yaml").read_text(encoding="utf-8"))
    report = f"""# 基于物理信息神经网络的 20 层薄膜厚度反演：统一条件实验报告

## 技术摘要

本报告在同一冻结的合成数据协议下，比较普通 CNN、三种加入 TMM 物理重构项的 PINN 变体，以及仅物理损失的 Tandem 诊断模型。**M4 PINN-Multiscale 在独立测试集上获得最低平均 MAE：27.345 ± 0.339 nm；相对于 100 nm 中点基线改善 9.01%。** 该提升相对 CNN（27.510 ± 0.282 nm）只有约 0.17 nm，尚不能仅凭三 seed 的均值差异主张显著优越。

更重要的负结果是：M5 Tandem 的光谱 MSE 最低（0.021886），而厚度 MAE 最高（43.390 nm）。因此，**低光谱重构残差不是厚度正确性的充分证据**；结果支持单通道反射谱下存在弱可辨识性或近似等效解，而不构成“严格多解”的证明。

## 1. 研究问题与判定标准

研究对象为法向入射下的 `Air/(SiO₂/TiO₂)^10/Si` 周期多层膜，共 20 个相互独立的层厚参数。任务是由 400–900 nm 的反射率光谱反演各层厚度。核心问题不是“能否把光谱拟合得很低”，而是：在不使用 test/external 调参的前提下，物理损失是否改善**独立厚度标签**的预测误差与稳定性。

主指标为逐元素厚度 MAE（nm）；辅助指标包括 RMSE、预测/真实标准差比、Pearson 相关、总厚度误差、重构 spectrum MSE 与一阶差分 D1 损失。中点基线为所有层固定 100 nm；它在均匀 `[40,160)` nm 分布上的期望 MAE 约为 30 nm。

## 2. 冻结数据与实验边界

| 项目 | 统一设置 |
|---|---|
| 膜系 | Air/(SiO₂/TiO₂)^10/Si |
| 待反演参数 | 20 层独立膜厚 |
| 厚度分布 | Uniform[40, 160) nm |
| 波长 | 400–900 nm，共 {config['num_points']} 点 |
| 训练 / 验证 / calibration / test | 40,000 / 5,000 / 5,000 / 5,000 |
| external_A / B / C | 各 5,000，独立随机 seed |
| 材料 | 项目 `materials/` 中 SiO₂、TiO₂-Rutile、Si 的 n/k 表 |

每个 split 的厚度、光谱与输入张量哈希记录在 `tables/02_dataset_manifest.json`。TMM 闭环检查在 256 个样本上为 `mean MSE=0`、最大绝对误差为 0（`tables/03_tmm_closure.json`）。因此本报告的模型差异来自训练目标而非重新抽样的数据差异。

本实验是**材料表驱动的合成数据研究**，不能外推为实测仪器、材料沉积误差、角度误差或噪声模型失配下的性能。

## 3. 模型、物理约束与选择流程

所有 M1–M4 共享相同的一维 ResNet 风格 CNN：输入为两通道 `{{R(λ), 归一化波长}}`，输出 20 维归一化厚度，随后映射为 `d = 40 + 120·sigmoid(z)` nm。网络不是二维图像 CNN；卷积沿光谱波长轴提取局部谱形与干涉条纹关系。

设预测厚度为 `d̂`，TMM 重构光谱为 `R̂=TMM(d̂)`，真实光谱为 `R`，真实归一化厚度为 `d`。损失定义为：

- M1：`L = MAE(d̂, d)`；
- M2：`L = MAE(d̂, d) + β·MSE(R̂, R)`；
- M3：在 M2 上加入一阶谱差分项 `β_D1·MSE(ΔR̂, ΔR)`；
- M4：使用原始、2 倍与 4 倍下采样谱的等权多尺度 MSE；
- M5：`L = MSE(R̂,R) + λ·弱先验`，仅作诊断，不以真实厚度标签监督。

pilot 仅使用训练子集与 validation 集选择超参数，随后才进行正式 seed 训练。

| 模型 | 选择的 β | λ（弱先验） | batch | pilot validation MAE (nm) |
|---|---:|---:|---:|---:|
{pilot_table}

## 4. 盲测结果：多尺度物理项只有小幅改善

下表来自从未参与模型选择的 5,000 样本 test split；均值和标准差按模型 seed 汇总。M4 的最低 MAE 与 M1 的差距远小于单 seed 离散度量级，故本报告将其表述为“小幅、待进一步统计确认的改善”，而非确定性胜出。

| 模型 | seed 数 | MAE (nm) | RMSE (nm) | spectrum MSE | 标准差比 | 相对中点改善 |
|---|---:|---:|---:|---:|---:|---:|
{test_table}

![测试集各模型厚度 MAE]({figure_path('01_test_mae_by_model.png')})

图中比较的是厚度标签误差而非训练损失。M2 未优于纯 CNN，说明仅加入原始谱 MSE 不足以改善逆问题；M3 与 M4 则略有改善，其中 M4 的预测标准差比（0.498）也略高于 CNN（0.478），显示输出收缩得到有限缓解，但仍远低于理想的 1。

## 5. 逐层误差没有显示“只应预测少数层”的简单结论

![测试集逐层 MAE 热图]({figure_path('03_per_layer_mae_heatmap.png')})

该热图展示所有 20 层的盲测 MAE。它用于检查平均指标是否掩盖严重的层特异性失效；不能据此把 Jacobian 或逐层 MAE 解释成“只能反演若干确定层”。当前输出更适合解释为：不同层对单反射谱的可辨识性并不均匀，且全局预测仍受强参数相关性影响。

## 6. 外部 clean/noise 结果：扰动会迅速放大不确定性

external_A 与训练、validation、test 独立。下表是 external_A 各反射率加性高斯噪声水平下的平均 MAE（nm）；所有模型面对的是相同随机噪声实现。

| 模型 | clean | σ=0.002 | σ=0.005 | σ=0.010 |
|---|---:|---:|---:|---:|
{noise_table}

![external_A 噪声鲁棒性]({figure_path('02_noise_robustness.png')})

图的纵轴为厚度 MAE。它描述的是本合成噪声条件下的敏感性，不能替代真实仪器噪声、基线漂移或材料色散误差的鲁棒性验证。

## 7. Tandem 诊断揭示：光谱更像不代表厚度更真

![测试集光谱 MSE 与厚度 MAE 的关系]({figure_path('04_spectrum_mse_vs_thickness_mae.png')})

M5 Tandem 在图中处于“低 spectrum MSE、高厚度 MAE”的位置。它说明网络能找到可重构输入反射谱的厚度向量，但该向量未必是真实生成厚度。这个反例使得本项目后续若输出多个候选解，必须同时提供候选间距、谱残差和覆盖率，而不能按谱残差单独宣称命中真实膜厚。

## 8. 方法可靠性、局限与不确定性

1. **独立性**：test 和三个 external split 未用于超参数/检查点选择；hyperparameter pilot 仅用 validation。
2. **有限统计量**：M1–M4 只有 3 个训练 seed，尚未运行配对 bootstrap、显著性检验或置信区间分析；0.17 nm 的模型差异不应过度解释。
3. **合成—实测差距**：使用公开/项目材料表与理想法向 TMM；未包含厚度相关色散、粗糙度、角度分布和仪器响应。
4. **物理正确性边界**：TMM 闭环验证证明正向算子在本协议内一致，不证明反问题唯一可解。
5. **Tandem 的角色**：M5 是机制诊断，不是可用于厚度报告的正式预测器。

## 9. 可复现性与交付物

- 冻结数据与哈希：`tables/02_dataset_manifest.json`
- TMM 闭环：`tables/03_tmm_closure.json`
- pilot 选择：`tables/04_pilot_selection.csv`
- 逐 seed 盲测与 external：`tables/09_external_validation.csv`
- 逐层指标：`tables/10_per_layer_external.csv`
- 汇总表：`tables/06_main_aggregate.csv`
- checkpoints、epoch 与日志：`checkpoints/`、`main/`、`logs/`

## 10. 建议的下一阶段

只建议推进一项：以未使用的 calibration split 校准**多候选厚度输出的风险—覆盖率**，并在 external split 报告“真实厚度是否落入候选集合/区间”的覆盖率。这样可直接面对单谱反演的弱可辨识性，而不是继续仅追逐单点 MAE 或光谱残差。

## 11. 仍待回答的问题

1. M4 相对 M1 的 0.17 nm 差异在 paired bootstrap 下是否仍成立？
2. calibration 后的候选集合能否在外部集取得有用覆盖率，同时控制集合宽度？
3. 增加独立测量通道（角度、偏振或透射）是否比继续调整单谱网络更有效？
"""
    (root / "reports" / "final_unified_40_160_report.md").write_text(report, encoding="utf-8")


if __name__ == "__main__": main()
