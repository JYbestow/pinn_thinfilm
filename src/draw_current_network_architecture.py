"""Draw the current deterministic CNN-PINN and cINN inference architecture."""
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


COLORS = {"input": "#D9EAF7", "cnn": "#B9D6EA", "physics": "#F8D7A8", "cinn": "#C9E4C5", "output": "#E5D4EF", "note": "#F3F3F3"}


def box(ax, x, y, w, h, text, color, fontsize=7.5):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.025", linewidth=.9, edgecolor="#46515A", facecolor=color)
    ax.add_patch(patch); ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, wrap=True)


def arrow(ax, x1, y1, x2, y2, text=None, fontsize=6.5, color="#46515A"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=10, linewidth=.9, color=color))
    if text: ax.text((x1 + x2) / 2, (y1 + y2) / 2 + .022, text, ha="center", va="bottom", fontsize=fontsize, color=color)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--output-dir", default="results/architecture_diagrams_v1")
    args = parser.parse_args(); out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "svg.fonttype": "none", "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(13.5, 8.2)); ax.set(xlim=(0, 14), ylim=(0, 9.2)); ax.axis("off")
    ax.text(.3, 8.85, "Current single-spectrum inversion architecture", fontsize=15, weight="bold", ha="left")
    ax.text(.3, 8.55, "Input: normal-incidence reflectance and normalized wavelength on 1024 points; 20 independent SiO₂/TiO₂ layer thicknesses.", fontsize=8, color="#46515A")

    # Panel A: deterministic CNN-PINN
    ax.text(.35, 7.95, "a  Deterministic local_A CNN-PINN", fontsize=10, weight="bold")
    box(ax, .45, 6.65, 1.35, .75, "Input\n[R(λ), λ] \n2 × 1024", COLORS["input"])
    box(ax, 2.2, 6.55, 2.2, .95, "Shared feature extractor\nConv 2→64 → residual blocks\nConv 64→128 → residual blocks\nConv 128→192 → residual blocks\nAdaptive pooling", COLORS["cnn"], 7)
    box(ax, 4.85, 6.55, 2.05, .95, "20 layer-specific heads\nConv 192→64 + residual blocks\npool → MLP → 1 value", COLORS["cnn"], 7)
    box(ax, 7.35, 6.65, 1.35, .75, "sigmoid\nscale to\n[10, 50] nm", COLORS["output"])
    box(ax, 9.15, 6.65, 1.75, .75, "20 thicknesses\n[d₁, …, d₂₀]", COLORS["output"])
    arrow(ax, 1.8, 7.02, 2.2, 7.02); arrow(ax, 4.4, 7.02, 4.85, 7.02); arrow(ax, 6.9, 7.02, 7.35, 7.02); arrow(ax, 8.7, 7.02, 9.15, 7.02)
    box(ax, 9.15, 5.25, 1.75, .72, "Differentiable\nTMM", COLORS["physics"])
    box(ax, 11.35, 5.25, 1.9, .72, "R̂(λ) + multiscale\nphysics losses", COLORS["physics"])
    arrow(ax, 10.02, 6.65, 10.02, 5.97, "training only"); arrow(ax, 10.9, 5.61, 11.35, 5.61)
    arrow(ax, 1.12, 6.65, 1.12, 5.97, "R(λ)", color="#A86218"); arrow(ax, 1.12, 5.61, 9.15, 5.61, "compare observed and reconstructed spectra", color="#A86218")
    box(ax, 11.35, 6.55, 1.9, .95, "Inference:\nCNN only\n→ one point estimate", COLORS["note"])

    # Panel B: cINN multi-solution
    ax.text(.35, 4.55, "b  cINN multi-solution output with calibrated uncertainty", fontsize=10, weight="bold")
    box(ax, .45, 3.15, 1.35, .75, "Input\n[R(λ), λ] \n2 × 1024", COLORS["input"])
    box(ax, 2.2, 3.05, 2.15, .95, "Conditioner\nConv 2→32→64→128\nAdaptive pooling → FC 256", COLORS["cinn"])
    box(ax, 4.8, 3.15, 1.25, .75, "condition\nc ∈ R²⁵⁶", COLORS["cinn"])
    box(ax, 4.8, 1.95, 1.25, .6, "z ∼ N(0, I)\n20 dimensions", COLORS["note"])
    box(ax, 6.55, 2.85, 2.2, 1.05, "8 affine-coupling blocks\n(split 10 + 10, shift/scale)\nfixed permutations", COLORS["cinn"], 7)
    box(ax, 9.25, 3.15, 1.35, .75, "sigmoid\nscale to\n[10, 50] nm", COLORS["output"])
    box(ax, 11.05, 3.05, 2.1, .95, "K candidate thickness vectors\ncluster representatives\n+ calibrated intervals", COLORS["output"], 7)
    arrow(ax, 1.8, 3.52, 2.2, 3.52); arrow(ax, 4.35, 3.52, 4.8, 3.52); arrow(ax, 6.05, 3.52, 6.55, 3.52); arrow(ax, 6.05, 2.25, 6.55, 3.18); arrow(ax, 8.75, 3.52, 9.25, 3.52); arrow(ax, 10.6, 3.52, 11.05, 3.52)
    box(ax, 1.4, .65, 11.8, .76, "Deployment rule: high confidence → deterministic point estimate; low confidence → up to five candidate clusters + per-layer interval + ‘not uniquely identifiable’ flag.", COLORS["note"], 8)
    ax.text(.45, .22, "Training: supervised thickness loss; CNN-PINN additionally uses differentiable-TMM spectral consistency.  cINN candidates are calibrated on a separate split; coverage is statistical, not per-sample certainty.", fontsize=7, color="#46515A")
    fig.tight_layout(pad=.35)
    stem = out / "current_network_architecture"
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(stem.with_suffix(".png"))


if __name__ == "__main__": main()
