"""Draw the fixed-ensemble paired-bootstrap summary from its audited CSV.

The script intentionally reads only ``paired_bootstrap_ensemble.csv``.  It does
not recompute predictions, resample data, or modify experiment results.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

# This experiment is normally run in a detached Windows process, where Tk may
# be unavailable.  Agg writes a PNG directly and needs no desktop GUI backend.
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "final_unified_40_160_v2_completion"


def main() -> None:
    source = OUT / "tables" / "paired_bootstrap_ensemble.csv"
    with source.open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if "tandem" not in row["comparison"]]

    # Positive values mean the physics-guided model has a larger MAE than CNN;
    # negative values mean a lower MAE.  The zero line is therefore the CNN tie.
    labels = ["M2 − CNN", "M3 − CNN", "M4 − CNN"]
    means = [float(row["mean_paired_difference_nm"]) for row in rows]
    lows = [float(row["ci95_low_nm"]) for row in rows]
    highs = [float(row["ci95_high_nm"]) for row in rows]
    left = [mean - low for mean, low in zip(means, lows)]
    right = [high - mean for mean, high in zip(means, highs)]

    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    # Explicit margins keep the title, long y labels, and CI annotations inside
    # the raster image in both notebook and detached-process renderers.
    fig.subplots_adjust(left=0.25, right=0.97, top=0.84, bottom=0.20)
    y = list(range(len(rows)))
    colors = ["#b24c3a" if value > 0 else "#286090" for value in means]
    ax.errorbar(means, y, xerr=[left, right], fmt="none", ecolor="#303030", capsize=4, zorder=1)
    ax.scatter(means, y, s=58, c=colors, zorder=2)
    ax.axvline(0.0, color="#555555", linewidth=1, linestyle="--")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    # Leave label room beyond each confidence interval; otherwise the positive
    # M2 annotation can be clipped at the right edge of a tight axis.
    ax.set_xlim(min(lows) - 0.025, max(highs) + 0.045)
    ax.set_xlabel("Paired MAE difference (nm); negative is better than CNN")
    ax.set_title("Fixed 3-seed ensemble: 95% paired-bootstrap intervals")
    ax.grid(axis="x", alpha=0.25)
    for yi, value in zip(y, means):
        offset = (6, -18) if yi == 0 else (6, 8)
        ax.annotate(f"{value:+.3f}", (value, yi), xytext=offset, textcoords="offset points", fontsize=9,
                    clip_on=True)
    target = OUT / "figures" / "paired_bootstrap_ensemble.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=180)


if __name__ == "__main__":
    main()
