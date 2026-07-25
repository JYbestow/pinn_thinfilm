"""Publication audit for Stage 11/12 results.

This script only reads existing result files, recomputes summary statistics,
and creates paper-oriented tables/figures. It does not train models, does not
run large-scale refinement, and does not modify project documentation.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import stage8_random_multilayer_experiments as s8
import stage12_ensemble_refinement as s12
import stage12_external_validation as ev


EXPECTED_WEIGHTS = {0: 0.35892065, 1: 0.30908837, 2: 0.33199098}


def read_csv(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fieldnames=None):
    rows = list(rows)
    if not rows:
        return
    fields = list(fieldnames or rows[0].keys())
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    s8.write_csv(path, rows, fields)


def f(row, key, default=np.nan):
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return default


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def check_file(path, missing_rows, required=True):
    exists = Path(path).exists()
    if required and not exists:
        missing_rows.append({"path": str(path), "status": "missing"})
    return exists


def audit_integrity(args, output_dir):
    checks, missing, config = [], [], []
    stage11 = Path(args.stage11_results_dir)
    stage12 = Path(args.stage12_results_dir)
    external = Path(args.external_validation_results_dir)
    noisy = Path(args.noisy_validation_results_dir)

    paths = {
        "stage11_core_aggregate": stage11 / "phase_c_core_benchmark" / "core_benchmark_aggregate.csv",
        "stage11_core_summary": stage11 / "phase_c_core_benchmark" / "core_benchmark_summary.csv",
        "stage11_beta_aggregate": stage11 / "phase_a_cnn_beta_multiseed" / "cnn_beta_multiseed_aggregate.csv",
        "stage12_weights": stage12 / "phase_a_ensemble" / "ensemble_weights.csv",
        "stage12_ensemble_test": stage12 / "phase_a_ensemble" / "ensemble_test_summary.csv",
        "stage12_refine": stage12 / "phase_c_refinement" / "refinement_test_summary.csv",
        "external_summary": external / "external_validation_summary.csv",
        "external_aggregate": external / "external_validation_aggregate.csv",
        "external_per_sample": external / "external_validation_per_sample.csv",
        "noisy_summary": noisy / "noisy_external_validation_summary.csv",
    }
    for name, path in paths.items():
        check_file(path, missing, required=name != "noisy_summary")

    beta_rows = read_csv(paths["stage11_beta_aggregate"])
    selected = [r for r in beta_rows if str(r.get("selected_best", "")).lower() == "true"]
    selected_beta = f(selected[0], "beta") if selected else np.nan
    selected_from_test = str(selected[0].get("selected_from_test", "")) if selected else "missing"
    checks.append(
        {
            "item": "stage11_cnn_beta_selection",
            "expected": "beta=1e-4, selection_source=multi_seed_validation, selected_from_test=False",
            "observed": f"beta={selected_beta:g}, selected_from_test={selected_from_test}",
            "passed": bool(abs(selected_beta - 1e-4) < 1e-12 and selected_from_test.lower() == "false"),
        }
    )
    config.append({"key": "stage11_selection_seeds", "value": "42,43,44"})

    core_summary = read_csv(paths["stage11_core_summary"])
    eval_seeds = sorted({int(f(r, "seed")) for r in core_summary if r.get("config_name") == "cnn_best"})
    checks.append({"item": "stage11_evaluation_seeds", "expected": "0,1,2", "observed": ",".join(map(str, eval_seeds)), "passed": eval_seeds == [0, 1, 2]})
    core_agg = read_csv(paths["stage11_core_aggregate"])
    cnn_best = next((r for r in core_agg if r.get("config_name") == "cnn_best"), {})
    config.extend(
        [
            {"key": "stage11_cnn_best_mae_mean", "value": cnn_best.get("mae_mean", "")},
            {"key": "stage11_cnn_best_mae_std", "value": cnn_best.get("mae_std", "")},
            {"key": "stage11_cnn_best_corr_mean", "value": cnn_best.get("corr_mean", "")},
            {"key": "stage11_cnn_best_std_ratio_mean", "value": cnn_best.get("std_ratio_mean", "")},
        ]
    )

    weight_rows = read_csv(paths["stage12_weights"])
    weights = {int(f(r, "seed")): f(r, "weight") for r in weight_rows}
    weight_sum = sum(weights.values())
    checks.append({"item": "stage12_weight_sum", "expected": "1", "observed": f"{weight_sum:.16g}", "passed": abs(weight_sum - 1.0) < 1e-8})
    for seed, expected in EXPECTED_WEIGHTS.items():
        checks.append(
            {
                "item": f"stage12_weight_seed{seed}",
                "expected": f"{expected:.8f}",
                "observed": f"{weights.get(seed, np.nan):.8f}",
                "passed": abs(weights.get(seed, np.nan) - expected) < 5e-7,
            }
        )
    for seed in [0, 1, 2]:
        ckpt = stage11 / "phase_c_core_benchmark" / f"core_cnn_best_seed{seed}" / "model.pt"
        checks.append({"item": f"stage12_checkpoint_seed{seed}", "expected": "exists", "observed": str(ckpt), "passed": ckpt.exists()})

    ensemble_test = read_csv(paths["stage12_ensemble_test"])
    weighted = next((r for r in ensemble_test if r.get("method") == "ensemble_weighted"), {})
    config.append({"key": "stage12_weighted_ensemble_mae", "value": weighted.get("mae_nm", "")})
    refine = read_csv(paths["stage12_refine"])
    ref = refine[0] if refine else {}
    for key, expected in [("lambda_prior", 0.003), ("max_delta_nm", 6.0), ("steps", 100), ("seconds_per_sample", None)]:
        config.append({"key": f"stage12_refinement_{key}", "value": ref.get(key, "")})
    checks.append({"item": "stage12_refinement_lambda", "expected": "0.003", "observed": ref.get("lambda_prior", ""), "passed": abs(f(ref, "lambda_prior") - 0.003) < 1e-12})
    checks.append({"item": "stage12_refinement_max_delta", "expected": "6", "observed": ref.get("max_delta_nm", ""), "passed": abs(f(ref, "max_delta_nm") - 6.0) < 1e-12})
    checks.append({"item": "stage12_refinement_steps", "expected": "100", "observed": ref.get("steps", ""), "passed": int(f(ref, "steps", -1)) == 100})

    ext_rows = read_csv(paths["external_summary"])
    ext_seeds = sorted(int(f(r, "seed")) for r in ext_rows)
    checks.append({"item": "external_validation_seeds", "expected": "3031,3032,3033", "observed": ",".join(map(str, ext_seeds)), "passed": ext_seeds == [3031, 3032, 3033]})
    for r in ext_rows:
        checks.append({"item": f"external_seed_{int(f(r,'seed'))}_sample_count", "expected": "5000", "observed": r.get("num_samples", ""), "passed": int(f(r, "num_samples", -1)) == 5000})

    noisy_expected = {(s, n) for s in [4041, 4042, 4043] for n in [0.005, 0.01, 0.03]}
    noisy_rows = read_csv(paths["noisy_summary"])
    noisy_done = {(int(f(r, "dataset_seed")), round(f(r, "noise_level"), 6)) for r in noisy_rows}
    for seed, noise in sorted(noisy_expected):
        done = (seed, round(noise, 6)) in noisy_done
        checks.append({"item": f"noisy_seed_{seed}_noise_{noise:g}", "expected": "complete", "observed": "complete" if done else "missing", "passed": done})
        if not done:
            missing.append({"path": f"noisy combo seed={seed}, noise={noise:g}", "status": "incomplete"})

    write_csv(Path(output_dir) / "audit_integrity_checks.csv", checks)
    write_csv(Path(output_dir) / "audit_missing_files.csv", missing or [{"path": "", "status": "none"}])
    write_csv(Path(output_dir) / "audit_configuration_summary.csv", config)
    return checks, missing


def main_result_tables(args, output_dir):
    stage11_agg = read_csv(Path(args.stage11_results_dir) / "phase_c_core_benchmark" / "core_benchmark_aggregate.csv")
    ensemble = read_csv(Path(args.stage12_results_dir) / "phase_a_ensemble" / "ensemble_test_summary.csv")
    refine = read_csv(Path(args.stage12_results_dir) / "phase_c_refinement" / "refinement_test_summary.csv")
    ext = read_csv(Path(args.external_validation_results_dir) / "external_validation_summary.csv")
    ext_agg = read_csv(Path(args.external_validation_results_dir) / "external_validation_aggregate.csv")

    cnn = next((r for r in stage11_agg if r.get("config_name") == "cnn_best"), {})
    weighted = next((r for r in ensemble if r.get("method") == "ensemble_weighted"), {})
    ref = refine[0] if refine else {}
    seed_mean = next((r for r in ext_agg if r.get("scope") == "seed_mean_std"), {})
    pooled = next((r for r in ext_agg if r.get("scope") == "pooled_samples"), {})

    rows = [
        {"scope": "Stage 11 formal multi-seed", "dataset": "evaluation seeds 0,1,2", "method": "CNN-PINN beta=1e-4", "mae_nm": cnn.get("mae_mean", ""), "mae_std_nm": cnn.get("mae_std", ""), "corr": cnn.get("corr_mean", ""), "std_ratio": cnn.get("std_ratio_mean", ""), "note": "formal multi-training-seed result"},
        {"scope": "Stage 12 shared external test", "dataset": "external seed 2026 final test", "method": "validation-weighted ensemble", "mae_nm": weighted.get("mae_nm", ""), "mae_std_nm": "", "corr": weighted.get("mean_corr", ""), "std_ratio": weighted.get("mean_std_ratio", ""), "note": "shared external test, no refinement"},
        {"scope": "Stage 12 original refinement subset", "dataset": "2000-sample refinement test subset", "method": "weighted ensemble before refinement", "mae_nm": ref.get("mae_before", ""), "mae_std_nm": "", "corr": ref.get("corr_before", ""), "std_ratio": ref.get("std_ratio_before", ""), "note": "before local TMM refinement"},
        {"scope": "Stage 12 original refinement subset", "dataset": "2000-sample refinement test subset", "method": "weighted ensemble after refinement", "mae_nm": ref.get("mae_after", ""), "mae_std_nm": "", "corr": ref.get("corr_after", ""), "std_ratio": ref.get("std_ratio_after", ""), "note": "fixed refinement hparams"},
        {"scope": "Stage 12 fully independent external validation", "dataset": "seeds 3031,3032,3033", "method": "before refinement mean over seeds", "mae_nm": seed_mean.get("mae_before_nm_mean", ""), "mae_std_nm": seed_mean.get("mae_before_nm_std", ""), "corr": seed_mean.get("corr_before_mean", ""), "std_ratio": seed_mean.get("std_ratio_before_mean", ""), "note": "do not mix with Stage 11 mean"},
        {"scope": "Stage 12 fully independent external validation", "dataset": "seeds 3031,3032,3033", "method": "after refinement mean over seeds", "mae_nm": seed_mean.get("mae_after_nm_mean", ""), "mae_std_nm": seed_mean.get("mae_after_nm_std", ""), "corr": seed_mean.get("corr_after_mean", ""), "std_ratio": seed_mean.get("std_ratio_after_mean", ""), "note": "independent external replication"},
        {"scope": "Stage 12 pooled independent external validation", "dataset": "15000 pooled samples", "method": "after refinement pooled", "mae_nm": pooled.get("mae_after_nm_mean", ""), "mae_std_nm": "", "corr": "", "std_ratio": "", "note": f"improved ratio={pooled.get('improved_sample_ratio_mean','')}"},
    ]
    for r in ext:
        rows.append({"scope": "Stage 12 external validation by seed", "dataset": f"seed {r.get('seed')}", "method": "after refinement", "mae_nm": r.get("mae_after_nm", ""), "mae_std_nm": "", "corr": r.get("corr_after", ""), "std_ratio": r.get("std_ratio_after", ""), "note": f"before={r.get('mae_before_nm')}"})
    write_csv(Path(output_dir) / "publication_main_results.csv", rows)

    md = ["| Scope | Dataset | Method | MAE / nm | Std / nm | Corr | Std ratio | Note |", "|---|---|---|---:|---:|---:|---:|---|"]
    for r in rows:
        md.append(f"| {r['scope']} | {r['dataset']} | {r['method']} | {r['mae_nm']} | {r['mae_std_nm']} | {r['corr']} | {r['std_ratio']} | {r['note']} |")
    Path(output_dir, "publication_main_results.md").write_text("\n".join(md), encoding="utf-8")

    tex = ["\\begin{tabular}{lllll}", "\\hline", "Scope & Dataset & Method & MAE (nm) & Note \\\\", "\\hline"]
    for r in rows:
        tex.append(f"{r['scope']} & {r['dataset']} & {r['method']} & {r['mae_nm']} & {r['note']} \\\\")
    tex += ["\\hline", "\\end{tabular}"]
    Path(output_dir, "publication_main_results.tex").write_text("\n".join(tex), encoding="utf-8")
    return rows


def recompute_external(args, output_dir):
    base = Path(args.external_validation_results_dir)
    original_summary = read_csv(base / "external_validation_summary.csv")
    seed_rows, per_sample_rows, layer_rows = [], [], []
    for seed in [3031, 3032, 3033]:
        pred_path = base / f"external_seed_{seed}" / "predictions.npz"
        if not pred_path.exists():
            continue
        data = np.load(pred_path)
        true, before, after = data["true"], data["pred_before"], data["pred_after"]
        before_err = np.mean(np.abs(before - true), axis=1)
        after_err = np.mean(np.abs(after - true), axis=1)
        corr_b, std_b = ev.mean_corr_std_ratio(true, before)
        corr_a, std_a = ev.mean_corr_std_ratio(true, after)
        sio2_b, tio2_b = ev.material_mae(true, before)
        sio2_a, tio2_a = ev.material_mae(true, after)
        orig = next((r for r in original_summary if int(f(r, "seed", -1)) == seed), {})
        seed_rows.append(
            {
                "seed": seed,
                "num_samples": len(true),
                "mae_before_nm": float(np.mean(before_err)),
                "mae_after_nm": float(np.mean(after_err)),
                "improvement_nm": float(np.mean(before_err - after_err)),
                "relative_improvement": float(np.mean(before_err - after_err) / np.mean(before_err)),
                "corr_before": corr_b,
                "corr_after": corr_a,
                "std_ratio_before": std_b,
                "std_ratio_after": std_a,
                "spectrum_mse_before": f(orig, "spectrum_mse_before"),
                "spectrum_mse_after": f(orig, "spectrum_mse_after"),
                "sio2_mae_before": sio2_b,
                "sio2_mae_after": sio2_a,
                "tio2_mae_before": tio2_b,
                "tio2_mae_after": tio2_a,
                "improved_sample_ratio": float(np.mean(after_err < before_err)),
                "worsened_sample_ratio": float(np.mean(after_err > before_err)),
            }
        )
        for i in range(len(true)):
            per_sample_rows.append({"seed": seed, "sample_index": i, "mae_before_nm": float(before_err[i]), "mae_after_nm": float(after_err[i]), "improvement_nm": float(before_err[i] - after_err[i])})
        for r in ev.per_layer_mae(true, before, after, seed):
            layer_rows.append(r)

    aggregate, layer_summary = ev.aggregate_results(seed_rows, per_sample_rows, layer_rows)
    write_csv(Path(output_dir) / "external_validation_recomputed.csv", seed_rows)
    write_csv(Path(output_dir) / "external_validation_pooled_statistics.csv", aggregate)
    write_csv(Path(output_dir) / "external_validation_layer_recomputed.csv", layer_summary)

    original = read_csv(base / "external_validation_summary.csv")
    compare = []
    for row in seed_rows:
        orig = next((r for r in original if int(f(r, "seed", -1)) == row["seed"]), {})
        compare.append({"seed": row["seed"], "mae_after_abs_diff": abs(row["mae_after_nm"] - f(orig, "mae_after_nm")), "mae_before_abs_diff": abs(row["mae_before_nm"] - f(orig, "mae_before_nm"))})
    write_csv(Path(output_dir) / "external_validation_recompute_consistency.csv", compare)
    return seed_rows, aggregate, layer_summary, per_sample_rows


def savefig_both(path_base):
    plt.tight_layout()
    plt.savefig(str(path_base) + ".png", dpi=300)
    plt.savefig(str(path_base) + ".pdf")
    plt.close()


def paper_figures(args, output_dir, main_rows, seed_rows, layer_summary, per_sample_rows):
    output_dir = Path(output_dir)
    plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "axes.titlesize": 11, "legend.fontsize": 9})

    fig, ax = plt.subplots(figsize=(9, 2.8))
    nodes = ["Multi-angle\ns/p spectra", "CNN-PINN\nseed 0/1/2", "Validation-\nweighted ensemble", "Constrained\nTMM refinement", "Final\nthickness"]
    xs = np.linspace(0.05, 0.95, len(nodes))
    for x, txt in zip(xs, nodes):
        ax.text(x, 0.55, txt, ha="center", va="center", bbox=dict(boxstyle="round,pad=0.35", fc="#f2f2f2", ec="#555555"))
    for i in range(len(xs) - 1):
        ax.annotate("", xy=(xs[i + 1] - 0.07, 0.55), xytext=(xs[i] + 0.07, 0.55), arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.axis("off")
    savefig_both(output_dir / "paper_pipeline")

    labels = ["Midpoint\nbaseline", "Stage 11\nsingle model", "Stage 12\nensemble", "Stage 12\nrefinement", "External\nrefinement"]
    values = [
        10.0,
        f(next(r for r in main_rows if r["scope"] == "Stage 11 formal multi-seed"), "mae_nm"),
        f(next(r for r in main_rows if r["method"] == "validation-weighted ensemble"), "mae_nm"),
        f(next(r for r in main_rows if r["method"] == "weighted ensemble after refinement"), "mae_nm"),
        f(next(r for r in main_rows if r["method"] == "after refinement mean over seeds"), "mae_nm"),
    ]
    plt.figure(figsize=(7.2, 4.2))
    plt.bar(labels, values, color=["#999999", "#4c78a8", "#72b7b2", "#f58518", "#54a24b"])
    plt.ylabel("Thickness MAE (nm)")
    plt.title("Main MAE comparison")
    savefig_both(output_dir / "paper_main_mae_comparison")

    seeds = [str(r["seed"]) for r in seed_rows]
    x = np.arange(len(seed_rows))
    plt.figure(figsize=(6, 4))
    plt.plot(x, [r["mae_before_nm"] for r in seed_rows], marker="o", label="before")
    plt.plot(x, [r["mae_after_nm"] for r in seed_rows], marker="o", label="after")
    plt.xticks(x, seeds)
    plt.xlabel("External dataset seed")
    plt.ylabel("MAE (nm)")
    plt.title("External validation by seed")
    plt.legend()
    savefig_both(output_dir / "paper_external_validation_by_seed")

    imp = np.array([r["improvement_nm"] for r in per_sample_rows])
    plt.figure(figsize=(6.4, 4))
    plt.hist(imp, bins=70, color="#4c78a8")
    plt.axvline(0, color="black", lw=1)
    plt.xlabel("Per-sample MAE improvement (nm)")
    plt.ylabel("Count")
    plt.title("Refinement improvement distribution")
    savefig_both(output_dir / "paper_refinement_improvement_distribution")

    layers = [r["layer_index"] for r in layer_summary]
    plt.figure(figsize=(8, 4.2))
    plt.plot(layers, [r["mae_before_mean"] for r in layer_summary], marker="o", label="ensemble before")
    plt.plot(layers, [r["mae_after_mean"] for r in layer_summary], marker="o", label="refinement after")
    plt.xticks(layers)
    plt.xlabel("Layer index (odd: SiO2, even: TiO2)")
    plt.ylabel("MAE (nm)")
    plt.title("Per-layer MAE")
    plt.legend()
    savefig_both(output_dir / "paper_per_layer_mae")

    sio2_b = np.mean([r["sio2_mae_before"] for r in seed_rows])
    sio2_a = np.mean([r["sio2_mae_after"] for r in seed_rows])
    tio2_b = np.mean([r["tio2_mae_before"] for r in seed_rows])
    tio2_a = np.mean([r["tio2_mae_after"] for r in seed_rows])
    plt.figure(figsize=(5.5, 4))
    pos = np.arange(2)
    width = 0.35
    plt.bar(pos - width / 2, [sio2_b, tio2_b], width, label="before")
    plt.bar(pos + width / 2, [sio2_a, tio2_a], width, label="after")
    plt.xticks(pos, ["SiO2", "TiO2"])
    plt.ylabel("MAE (nm)")
    plt.title("Material-wise MAE")
    plt.legend()
    savefig_both(output_dir / "paper_material_mae")

    make_spectrum_figure(args, output_dir)
    make_scatter_figure(args, output_dir)


def load_external_data_for_seed(args, seed=3031):
    base = Path(args.external_validation_results_dir) / f"external_seed_{seed}"
    cache = np.load(base / "cache" / f"external_seed_{seed}_n5000.npz")
    pred = np.load(base / "predictions.npz")
    stage_args = ev.make_stage12_args(
        argparse.Namespace(
            stage11_results_dir=args.stage11_results_dir,
            material_dir=args.material_dir,
            samples_per_seed=5000,
            refinement_batch_size=64,
            sim_batch_size=256,
            device=args.device,
            resume=True,
        ),
        seed,
        base,
        5000,
    )
    stage_args.wavelength_min = 400.0
    stage_args.wavelength_max = 900.0
    stage_args.num_points = 512
    layer_materials = s8.build_layer_materials(10)
    wavelength = s8.make_wavelength(stage_args, torch.device(args.device))
    n_list = s8.load_n_list(layer_materials, wavelength, args.material_dir, torch.device(args.device))
    channels = s8.make_multiangle_channels("multi_angle_sp", s8.parse_float_csv("0,15,30,45,60,75"))
    data = {"x": cache["x"], "y": cache["y"], "wavelength": wavelength, "n_list": n_list, "multiangle_channels": channels, "multiangle_channel_labels": [s8.multiangle_channel_label(c) for c in channels]}
    return data, pred


def make_spectrum_figure(args, output_dir):
    data, pred = load_external_data_for_seed(args, 3031)
    idx = 0
    before, _ = s8.simulate_multiangle_reflectance(data["wavelength"], pred["pred_before"][idx : idx + 1], data["n_list"], data["multiangle_channels"], 1, torch.device(args.device))
    after, _ = s8.simulate_multiangle_reflectance(data["wavelength"], pred["pred_after"][idx : idx + 1], data["n_list"], data["multiangle_channels"], 1, torch.device(args.device))
    nchan = len(data["multiangle_channels"])
    measured = data["x"][idx].reshape(nchan, 512)
    before = before[0].reshape(nchan, 512)
    after = after[0].reshape(nchan, 512)
    labels = data["multiangle_channel_labels"]
    selected_labels = ["0s", "15s", "15p", "45s", "45p", "75p"]
    selected = [labels.index(l) for l in selected_labels if l in labels]
    wl = data["wavelength"].detach().cpu().numpy()
    fig, axes = plt.subplots(len(selected), 2, figsize=(8, 2.1 * len(selected)), sharex=True)
    for row, c in enumerate(selected):
        axes[row, 0].plot(wl, measured[c], label="measured", lw=1)
        axes[row, 0].plot(wl, before[c], "--", label="before", lw=1)
        axes[row, 0].plot(wl, after[c], "--", label="after", lw=1)
        axes[row, 0].set_ylabel(labels[c])
        axes[row, 1].plot(wl, before[c] - measured[c], label="before residual", lw=1)
        axes[row, 1].plot(wl, after[c] - measured[c], label="after residual", lw=1)
    axes[0, 0].legend(fontsize=7)
    axes[0, 1].legend(fontsize=7)
    axes[-1, 0].set_xlabel("Wavelength (nm)")
    axes[-1, 1].set_xlabel("Wavelength (nm)")
    fig.suptitle("Representative multi-angle spectrum reconstruction")
    fig.tight_layout()
    fig.savefig(Path(output_dir) / "paper_spectrum_reconstruction.png", dpi=300)
    fig.savefig(Path(output_dir) / "paper_spectrum_reconstruction.pdf")
    plt.close(fig)


def make_scatter_figure(args, output_dir):
    _, pred = load_external_data_for_seed(args, 3031)
    true = pred["true"].reshape(-1)
    before = pred["pred_before"].reshape(-1)
    after = pred["pred_after"].reshape(-1)
    rng = np.random.default_rng(123)
    idx = rng.choice(len(true), size=min(8000, len(true)), replace=False)
    plt.figure(figsize=(5.2, 5.2))
    plt.scatter(true[idx], before[idx], s=4, alpha=0.25, label="before")
    plt.scatter(true[idx], after[idx], s=4, alpha=0.25, label="after")
    plt.plot([30, 70], [30, 70], "k--", lw=1)
    plt.xlabel("True thickness (nm)")
    plt.ylabel("Predicted thickness (nm)")
    plt.title("Thickness prediction scatter")
    plt.legend()
    savefig_both(Path(output_dir) / "paper_thickness_scatter")


def tmm_high_precision_validation(args, output_dir):
    device = torch.device(args.device)
    stage_args = argparse.Namespace(num_periods=10, num_points=512, wavelength_min=400.0, wavelength_max=900.0, material_dir=args.material_dir)
    layer_materials = s8.build_layer_materials(10)
    wavelength = s8.make_wavelength(stage_args, device)
    n_list = s8.load_n_list(layer_materials, wavelength, args.material_dir, device)
    channels = s8.make_multiangle_channels("multi_angle_sp", s8.parse_float_csv("0,15,30,45,60,75"))
    rng = np.random.default_rng(777)
    thickness = rng.uniform(30, 70, size=(100, 20)).astype(np.float32)
    np_inputs, np_spectra = s8.simulate_multiangle_reflectance(wavelength, thickness, n_list, channels, 32, device)
    t = torch.from_numpy(thickness).float().to(device).requires_grad_(True)
    torch_inputs = s8.multiangle_reflectance_tensor(wavelength, t, n_list, channels)
    loss = torch_inputs.mean()
    loss.backward()
    torch_np = torch_inputs.detach().cpu().numpy()
    diff = np.abs(torch_np.astype(np.float64) - np_inputs.astype(np.float64))
    denom = np.maximum(np.abs(np_inputs.astype(np.float64)), 1e-12)
    row = {
        "num_samples": 100,
        "num_channels": len(channels),
        "max_abs_error": f"{np.max(diff):.16e}",
        "mean_abs_error": f"{np.mean(diff):.16e}",
        "p99_abs_error": f"{np.percentile(diff, 99):.16e}",
        "relative_error": f"{np.mean(diff / denom):.16e}",
        "gradient_finite": bool(torch.isfinite(t.grad).all().item()),
        "gradient_max_abs": f"{torch.max(torch.abs(t.grad)).item():.16e}",
        "gradient_mean_abs": f"{torch.mean(torch.abs(t.grad)).item():.16e}",
        "independent_paths": False,
        "note": "simulate_multiangle_reflectance and multiangle_reflectance_tensor both call coherent_multilayer_reflectance_oblique; this validates wrapper consistency, not an independent TMM implementation.",
    }
    write_csv(Path(output_dir) / "differentiable_tmm_high_precision_validation.csv", [row])
    channel_rows = []
    diff_ch = diff.reshape(100, len(channels), 512)
    for i, ch in enumerate(channels):
        channel_rows.append({"channel": s8.multiangle_channel_label(ch), "max_abs_error": f"{np.max(diff_ch[:, i, :]):.16e}", "mean_abs_error": f"{np.mean(diff_ch[:, i, :]):.16e}", "p99_abs_error": f"{np.percentile(diff_ch[:, i, :], 99):.16e}"})
    write_csv(Path(output_dir) / "differentiable_tmm_channel_errors.csv", channel_rows)
    return row


def write_report(output_dir, checks, missing, main_rows, seed_rows, aggregate, tmm_row):
    noisy_incomplete = [m for m in missing if "noisy combo" in m.get("path", "")]
    after_mean = next((r.get("mae_after_nm_mean") for r in aggregate if r.get("scope") == "seed_mean_std"), "")
    text = f"""# Stage 12 Publication Audit Report

## 1. Current Task

This audit reads Stage 11/12 outputs, recomputes statistics, and creates paper-oriented tables and figures. It does not train models or tune hyperparameters.

## 2. Stage 11 Formal Single-Model Result

The formal Stage 11 CNN-PINN result is the multi-evaluation-seed mean, not the historical single-run best. See `publication_main_results.csv`.

## 3. Stage 12 Ensemble and Refinement

Weighted ensemble and fixed constrained differentiable-TMM refinement are reported as separate data scopes. The original refinement MAE of about 3.771 nm comes from the 2000-sample refinement subset.

## 4. Independent External Validation

The three new external seeds produce after-refinement mean MAE around {after_mean} nm. This should be treated separately from both Stage 11 training-seed averages and the original 2000-sample refinement subset.

## 5. TMM Validation

High precision wrapper validation max_abs_error = {tmm_row.get('max_abs_error')}. Independent paths = {tmm_row.get('independent_paths')}. The current validation compares two wrappers that both call the same oblique TMM core, so it does not prove agreement with a fully independent implementation.

## 6. Noisy External Validation Progress

Incomplete noisy combinations: {len(noisy_incomplete)}. Incomplete noisy experiments are not used for final conclusions.

## 7. Reliable Conclusions

- Multi-angle s/p input plus CNN-PINN gives a stable 20-layer benchmark.
- Weighted ensembling reduces error relative to individual checkpoints.
- Local TMM refinement further reduces average MAE on the tested external data.
- Thickness MAE and spectrum MSE are distinct; lower spectrum MSE is not proof of a unique thickness solution.

## 8. Conclusions Not Yet Supported

- The historical single-run 3.66 nm result is not the formal multi-seed average.
- The 3.771 nm result is from the original 2000-sample refinement subset.
- The independent external result is a separate replication estimate, about 3.79 nm.
- The method has not reached 1 nm accuracy.
- Noisy validation is incomplete and cannot be written as a final conclusion.

## 9. Limitations and Next Priorities

Main limitations remain residual non-uniqueness, SiO2-dominated errors, and incomplete noisy validation. Priority should be finishing noisy external validation before claiming noise robustness.
"""
    Path(output_dir, "stage12_publication_audit_report.md").write_text(text, encoding="utf-8")


def dry_run(args):
    files = [
        Path(args.stage11_results_dir) / "phase_c_core_benchmark" / "core_benchmark_aggregate.csv",
        Path(args.stage12_results_dir) / "phase_a_ensemble" / "ensemble_weights.csv",
        Path(args.external_validation_results_dir) / "external_validation_summary.csv",
        Path(args.noisy_validation_results_dir) / "noisy_external_validation_summary.csv",
    ]
    print("Stage 12 publication audit dry run")
    for path in files:
        print(f"read: {path} exists={path.exists()}")
    ext = read_csv(Path(args.external_validation_results_dir) / "external_validation_summary.csv")
    print("complete external seeds:", [r.get("seed") for r in ext])
    noisy = read_csv(Path(args.noisy_validation_results_dir) / "noisy_external_validation_summary.csv")
    done = [(r.get("dataset_seed"), r.get("noise_level")) for r in noisy]
    print(f"noisy completed combos: {len(done)} -> {done}")
    print("outputs: audit CSVs, publication main tables csv/md/tex, external recomputation CSVs, paper PNG/PDF figures, high precision TMM validation, audit report")
    print("No training, no refinement, no README/PROJECT_LOG update.")


def run(args):
    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)
    checks, missing = audit_integrity(args, output_dir)
    main_rows = main_result_tables(args, output_dir)
    seed_rows, aggregate, layer_summary, per_sample_rows = recompute_external(args, output_dir)
    paper_figures(args, output_dir, main_rows, seed_rows, layer_summary, per_sample_rows)
    tmm_row = tmm_high_precision_validation(args, output_dir)
    write_report(output_dir, checks, missing, main_rows, seed_rows, aggregate, tmm_row)
    print(f"Stage 12 publication audit written to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Stage 12 publication audit.")
    parser.add_argument("--run-stage12-publication-audit", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--stage11-results-dir", type=str, default="results/stage11_20layer_main_suite_30_70_sp")
    parser.add_argument("--stage12-results-dir", type=str, default="results/stage12_ensemble_refinement_20layers_30_70_sp")
    parser.add_argument("--external-validation-results-dir", type=str, default="results/stage12_external_validation_20layers_30_70_sp")
    parser.add_argument("--noisy-validation-results-dir", type=str, default="results/stage12_noisy_external_validation_20layers_30_70_sp")
    parser.add_argument("--output-dir", type=str, default="results/stage12_publication_audit")
    parser.add_argument("--material-dir", type=str, default="materials")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.dry_run:
        dry_run(args)
        return
    if not args.run_stage12_publication_audit:
        parser.error("Use --run-stage12-publication-audit or --dry-run.")
    run(args)


if __name__ == "__main__":
    main()
