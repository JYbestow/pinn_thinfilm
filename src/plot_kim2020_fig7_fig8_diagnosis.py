"""为 Kim 2020 方法流程复现补充 Fig. 7/8 风格的合成诊断图。

图只使用一个已固定的 external 合成样品：窄范围拟合由 CNN 初值限定，
宽范围拟合从误差地形中的另一个低谷启动。真实厚度仅用于图 8 的事后标记，
不参与任一拟合过程。
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares
import torch

from reproduce_kim2020_cnn_lm import (
    ThicknessRange,
    generate_continuous_evaluation_dataset,
    material_profiles,
)
from tmm_numpy_independent import reflectance_normal_incidence_numpy


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def solve(target: np.ndarray, start: np.ndarray, low: np.ndarray, high: np.ndarray,
          wavelength: np.ndarray, profiles: np.ndarray) -> tuple[np.ndarray, float]:
    def residual(thickness: np.ndarray) -> np.ndarray:
        return reflectance_normal_incidence_numpy(wavelength, thickness[None], profiles)[0] - target

    result = least_squares(residual, x0=np.clip(start, low, high), bounds=(low, high), method="trf")
    return result.x.astype(np.float32), float(np.mean(result.fun ** 2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--material-dir", type=Path, required=True)
    parser.add_argument("--sample-id", type=int, default=0)
    args = parser.parse_args()
    root = args.results_dir
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    bounds = ThicknessRange(config["top_min"], config["top_max"], config["lower_min"], config["lower_max"])
    setup = SimpleNamespace(
        material_dir=args.material_dir,
        top_material=config["top_material"], lower_material=config["lower_material"], substrate_material=config["substrate_material"],
        wavelength_min=config["wavelength_min"], wavelength_max=config["wavelength_max"], num_points=config["num_points"],
        eval_samples=config["eval_samples"], sim_batch_size=config["sim_batch_size"], seed=config["seed"],
    )
    device = torch.device("cpu")
    wavelength_t, profiles_t, profiles = material_profiles(setup, device)
    spectra, truth = generate_continuous_evaluation_dataset(setup, bounds, wavelength_t, profiles_t, device)
    wavelength = wavelength_t.numpy()
    target = spectra[args.sample_id, 0].numpy()
    true_nm = truth[args.sample_id].numpy()

    row = next(r for r in read_csv(root / "lm_refinement_samples.csv") if int(r["sample_id"]) == args.sample_id)
    cnn_nm = np.asarray([float(row["cnn_top_nm"]), float(row["cnn_lower_nm"])], dtype=np.float32)
    narrow_low = np.maximum(np.asarray(bounds.as_bounds()[0]), cnn_nm - config["lm_half_width_nm"])
    narrow_high = np.minimum(np.asarray(bounds.as_bounds()[1]), cnn_nm + config["lm_half_width_nm"])
    narrow_nm, narrow_mse = solve(target, cnn_nm, narrow_low, narrow_high, wavelength, profiles)

    # 二维网格只用于可视化两层问题的误差地形，不是训练或测试选择依据。
    top_grid = np.linspace(bounds.top_min, bounds.top_max, 151)
    lower_grid = np.linspace(bounds.lower_min, bounds.lower_max, 101)
    top_mesh, lower_mesh = np.meshgrid(top_grid, lower_grid, indexing="ij")
    candidates = np.column_stack([top_mesh.ravel(), lower_mesh.ravel()]).astype(np.float32)
    mse = []
    for start in range(0, len(candidates), 512):
        predicted = reflectance_normal_incidence_numpy(wavelength, candidates[start:start + 512], profiles)
        mse.append(np.mean((predicted - target[None]) ** 2, axis=1))
    landscape = np.concatenate(mse).reshape(top_mesh.shape)

    # 选取与最优网格点相隔至少 30 nm 的次低谷，作为“宽范围从另一处启动”的诊断起点。
    best_grid = candidates[int(np.argmin(landscape))]
    order = np.argsort(landscape.ravel())
    alternative_start = next(candidates[index] for index in order if np.linalg.norm(candidates[index] - best_grid) >= 30.0)
    wide_nm, wide_mse = solve(target, alternative_start, np.asarray(bounds.as_bounds()[0]), np.asarray(bounds.as_bounds()[1]), wavelength, profiles)

    narrow_spectrum = reflectance_normal_incidence_numpy(wavelength, narrow_nm[None], profiles)[0]
    wide_spectrum = reflectance_normal_incidence_numpy(wavelength, wide_nm[None], profiles)[0]
    rows = [{
        "sample_id": args.sample_id,
        "true_top_nm_diagnostic_only": float(true_nm[0]), "true_lower_nm_diagnostic_only": float(true_nm[1]),
        "cnn_top_nm": float(cnn_nm[0]), "cnn_lower_nm": float(cnn_nm[1]),
        "narrow_top_nm": float(narrow_nm[0]), "narrow_lower_nm": float(narrow_nm[1]), "narrow_spectrum_mse": narrow_mse,
        "wide_start_top_nm": float(alternative_start[0]), "wide_start_lower_nm": float(alternative_start[1]),
        "wide_top_nm": float(wide_nm[0]), "wide_lower_nm": float(wide_nm[1]), "wide_spectrum_mse": wide_mse,
    }]
    with (root / "paper_style_fig7_fig8_diagnosis.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(wavelength, target, color="black", lw=1.8, label="Observed external spectrum")
    ax.plot(wavelength, narrow_spectrum, color="#1f77b4", ls="--", lw=1.2,
            label=f"CNN-bounded LM (MSE={narrow_mse:.2e})")
    ax.plot(wavelength, wide_spectrum, color="#d62728", ls=":", lw=1.5,
            label=f"Wide-range LM (MSE={wide_mse:.2e})")
    ax.set(xlabel="Wavelength (nm)", ylabel="Reflectance", title="Fig. 7-style fit-range comparison (synthetic diagnostic)")
    ax.grid(alpha=.25); ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(root / "paper_style_fig7_fit_range_comparison.png", dpi=200); plt.close(fig)

    # 论文 Fig. 8 不是二维厚度热图，而是“用于拟合的膜厚”与 RMSE 的一维曲线。
    # 这里沿上层 Si3N4 厚度扫描；下层固定为不使用真值获得的 narrow LM 估计，
    # 黑线为完整合法范围，红色虚线只显示 CNN 局部范围内的同一条曲线。
    scan_top = np.linspace(bounds.top_min, bounds.top_max, 601, dtype=np.float32)
    scan_thickness = np.column_stack([scan_top, np.full_like(scan_top, narrow_nm[1])])
    scan_spectrum = reflectance_normal_incidence_numpy(wavelength, scan_thickness, profiles)
    scan_rmse = np.sqrt(np.mean((scan_spectrum - target[None]) ** 2, axis=1))
    local_mask = (scan_top >= narrow_low[0]) & (scan_top <= narrow_high[0])
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    ax.plot(scan_top, scan_rmse, color="black", lw=0.9, label="RMSE – wide fitting range")
    ax.plot(scan_top[local_mask], scan_rmse[local_mask], color="#d62728", ls=":", lw=1.4,
            label="RMSE – CNN-bounded fitting range")
    ax.axvline(narrow_nm[0], color="#1f77b4", ls="--", lw=1.0, label="LM final thickness")
    ax.set(xlabel="Top Si3N4 thickness used for fitting (nm)", ylabel="RMSE",
           title="Fig. 8-style RMSE versus thin-film thickness (synthetic diagnostic)")
    ax.grid(alpha=.25); ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(root / "paper_style_fig8_rmse_vs_thickness.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()
