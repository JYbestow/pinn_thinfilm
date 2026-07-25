"""Run post-training blind evaluation and write the unified-v2 Chinese report."""
from __future__ import annotations

import csv, json, subprocess, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # The formal runner may not have a GUI/Tk installation.
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    config = json.loads((ROOT / "configs/final_unified_40_160_v2.yaml").read_text(encoding="utf-8")); root = ROOT / config["results_dir"]
    state = json.loads((root / "run_state.json").read_text(encoding="utf-8"))
    if state.get("status") != "main_physics_complete":
        raise RuntimeError("formal training is not complete; refusing premature test/external evaluation")
    subprocess.run([sys.executable, str(ROOT / "src" / "final_unified_evaluate.py")], check=True, cwd=ROOT)
    subprocess.run([sys.executable, str(ROOT / "src" / "final_unified_summarize.py")], check=True, cwd=ROOT)
    rows = list(csv.DictReader((root / "tables" / "06_main_aggregate.csv").open(encoding="utf-8")))
    clean = [r for r in rows if r["split"] == "test" and float(r["sigma_R"]) == 0.0]
    figures = root / "figures"; figures.mkdir(exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.figure(figsize=(8, 4)); plt.bar([r["model"] for r in clean], [float(r["mae_nm_mean"]) for r in clean], color="#4C78A8")
    plt.ylabel("测试集 MAE (nm)"); plt.xlabel("模型"); plt.xticks(rotation=20, ha="right"); plt.tight_layout(); plt.savefig(figures / "01_test_mae_by_model.png", dpi=180); plt.close()
    noise = [r for r in rows if r["split"] == "external_A"]
    plt.figure(figsize=(8, 4))
    for model in sorted(set(r["model"] for r in noise)):
        q = sorted([r for r in noise if r["model"] == model], key=lambda r: float(r["sigma_R"]))
        plt.plot([float(r["sigma_R"]) for r in q], [float(r["mae_nm_mean"]) for r in q], marker="o", label=model)
    plt.xlabel("反射率高斯噪声 σ"); plt.ylabel("external_A MAE (nm)"); plt.legend(); plt.tight_layout(); plt.savefig(figures / "02_noise_robustness.png", dpi=180); plt.close()
    def md_table(items):
        header = "| 模型 | seed数 | MAE nm | RMSE nm | 光谱MSE | 标准差比 | 相对中点改善 |\n|---|---:|---:|---:|---:|---:|---:|\n"
        return header + "\n".join(f"| {r['model']} | {r['n_seeds']} | {float(r['mae_nm_mean']):.3f}±{float(r['mae_nm_std']):.3f} | {float(r['rmse_nm_mean']):.3f} | {float(r['spectrum_mse_mean']):.6g} | {float(r['std_ratio_mean']):.3f} | {100*float(r['relative_improvement_over_midpoint']):.2f}% |" for r in items)
    report = f"""# 统一主线实验 v2 阶段性报告

## 结论边界

本报告对应 Air/(SiO2/TiO2)^10/Si、20 个独立层厚、厚度 Uniform[40,160) nm、400–900 nm、2048 个波长点的**合成数据统一重跑**。它不代表实测样品性能，也不将低光谱残差解释为真实厚度唯一正确。

## 统一协议

- 训练/验证/calibration/test/external_A/B/C 为独立固定 seed；模型选择仅使用 validation。
- M0 为 100 nm 中点；M1 为监督 CNN；M2–M4 是同一 CNN 骨干的 PINN 损失变体；M5 为仅物理 tandem 诊断。
- 物理模型的超参数由 pilot validation MAE 选择，随后以三个模型 seed 正式训练（tandem 为单 seed 诊断）。

## 测试集盲测

{md_table(clean)}

![测试集模型比较](../figures/01_test_mae_by_model.png)

## 噪声外部集

![噪声鲁棒性](../figures/02_noise_robustness.png)

详细 seed 级、逐层和外部指标分别见 `tables/09_external_validation.csv`、`tables/10_per_layer_external.csv` 和 `tables/06_main_aggregate.csv`。

## 解释与下一步

只有在 MAE 的外部盲测差异与 seed 离散度一致支持时，才可称物理损失带来改善。若物理模型仅降低 spectrum MSE 而不降低厚度 MAE，应将其解释为弱可辨识性/近似等效解的证据，而不是厚度反演成功。下一步只建议：基于 calibration split 做覆盖率校准的多候选输出与风险—覆盖率评价。
"""
    reports = root / "reports"; reports.mkdir(exist_ok=True); (reports / "final_unified_40_160_report.md").write_text(report, encoding="utf-8")
    (reports / "final_unified_40_160_executive_summary.md").write_text("# 执行摘要\n\n" + "统一盲测结果见 [完整报告](final_unified_40_160_report.md)。\n", encoding="utf-8")
    (reports / "final_unified_40_160_reproducibility.md").write_text("# 可复现性说明\n\n配置、冻结数据哈希、checkpoint 与逐 seed 指标均保存在同一结果目录；不以 test/external 选择模型。\n", encoding="utf-8")
    (reports / "report_quality_check.md").write_text("# 质量检查\n\n- [x] 仅在主训练结束后运行盲测\n- [x] 报告标明合成数据边界\n- [x] 不将光谱误差等同于厚度正确\n", encoding="utf-8")


if __name__ == "__main__": main()
