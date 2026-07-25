"""按 Kim (2020) 文中 Fig. 9 和 Fig. 12 的表达思路重画本次复现结果。

这不是论文原图，也不是对实测结果的复刻：数据来自本项目公开候选材料的
合成评估。图中始终将 CNN 输出称为 initial estimate，将 LM 输出称为 refined
estimate，以避免把低光谱残差误解为真实厚度一定正确。
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

# 后台运行时不依赖 Windows 的 Tk 图形界面，直接输出 PNG 文件。
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.results_dir

    history = read_csv(root / "training_history.csv")
    epochs = np.asarray([float(row["epoch"]) for row in history])
    mse = np.asarray([float(row["training_mse_nm2"]) for row in history])

    # 对应论文 Fig. 9：显示整个 10,000 epoch 的训练误差演化。
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(epochs, mse, color="#1f77b4", lw=1.2)
    ax.set(xlabel="Training epoch", ylabel="Training MSE (nm²)",
           title="CNN training curve (method-flow reproduction)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(root / "paper_style_fig9_training_curve.png", dpi=200)
    plt.close(fig)

    samples = read_csv(root / "lm_refinement_samples.csv")
    sample_id = np.asarray([float(row["sample_id"]) for row in samples])
    cnn_top = np.asarray([float(row["cnn_top_nm"]) for row in samples])
    cnn_low = np.asarray([float(row["cnn_lower_nm"]) for row in samples])
    lm_top = np.asarray([float(row["lm_top_nm"]) for row in samples])
    lm_low = np.asarray([float(row["lm_lower_nm"]) for row in samples])

    # 对应论文 Fig. 12：逐样本展示 CNN 初值与有界 LM 精修值，不使用真实厚度。
    # LM 精修可能与 CNN 初值重合；差值子图使这种重合仍可被定量观察。
    fig, axes = plt.subplots(
        4, 1, figsize=(8.0, 8.4), sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.0, 2.2, 1.0]},
    )
    for estimate_ax, difference_ax, initial, refined, label in [
        (axes[0], axes[1], cnn_top, lm_top, "Top Si3N4 layer"),
        (axes[2], axes[3], cnn_low, lm_low, "Lower a-Si layer"),
    ]:
        # 与论文 Fig. 12 一致，用样本序号将相邻估计值连成两条曲线，
        # 便于直接观察 LM 精修相对于 CNN 初值的逐样本变化。
        estimate_ax.plot(sample_id, initial, color="#1f77b4", lw=1.7, marker="o",
                         markevery=5, ms=3.0, label="CNN initial estimate", zorder=2)
        estimate_ax.plot(sample_id, refined, color="#ff7f0e", lw=1.2, ls="--", marker="x",
                         markevery=5, ms=4.0, label="Bounded LM refined estimate", zorder=3)
        estimate_ax.set_ylabel("Thickness (nm)")
        estimate_ax.set_title(label, loc="left", fontsize=10)
        estimate_ax.grid(alpha=0.25)
        estimate_ax.legend(loc="best", fontsize=8)

        difference_ax.axhline(0.0, color="0.35", lw=0.8)
        difference_ax.plot(sample_id, refined - initial, color="#ff7f0e", lw=1.0,
                           marker="x", markevery=5, ms=3.5)
        difference_ax.set_ylabel("LM - CNN\n(nm)")
        difference_ax.grid(alpha=0.25)
    axes[3].set_xlabel("External evaluation sample")
    fig.suptitle("CNN initial estimates and LM-refined estimates (difference panels show overlap)", y=0.995)
    fig.tight_layout()
    fig.savefig(root / "paper_style_fig12_initial_vs_lm.png", dpi=200)
    plt.close(fig)

    metrics = read_csv(root / "summary_metrics.csv")
    cnn, lm = metrics
    values = np.asarray([
        [float(cnn["top_mae_nm"]), float(cnn["lower_mae_nm"])],
        [float(lm["top_mae_nm"]), float(lm["lower_mae_nm"])],
    ])
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    x = np.arange(2)
    width = 0.35
    top_bars = ax.bar(x - width / 2, values[:, 0], width, label="Top Si3N4")
    lower_bars = ax.bar(x + width / 2, values[:, 1], width, label="Lower a-Si")
    ax.set_xticks(x, ["CNN initial", "CNN + bounded LM"])
    ax.set_yscale("log")
    ax.set_ylabel("External MAE (nm, log scale)")
    ax.set_title("Aligned external evaluation: layer-wise MAE")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    ax.bar_label(top_bars, fmt="%.2g", padding=3, fontsize=8)
    ax.bar_label(lower_bars, fmt="%.2g", padding=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(root / "paper_style_external_mae_comparison.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
