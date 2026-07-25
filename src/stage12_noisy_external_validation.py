"""Stage 12 noisy external validation.

This script evaluates fixed Stage 11 CNN checkpoints, fixed Stage 12
validation-weighted ensembling, and fixed local refinement under noisy
multi-angle spectra. It does not train networks or tune hyperparameters.
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import stage8_random_multilayer_experiments as s8
import stage12_ensemble_refinement as s12
import stage12_external_validation as ev


FIXED_LAMBDA_PRIOR = 3e-3
FIXED_MAX_DELTA_NM = 6.0
FIXED_REFINEMENT_STEPS = 100
FIXED_REFINEMENT_LR = 0.02
ANGLE_SET = "0,15,30,45,60,75"


def parse_csv(text, cast=str):
    return [cast(item.strip()) for item in str(text).split(",") if item.strip()]


def float_token(value):
    return f"{float(value):g}".replace("-", "m").replace(".", "p")


def make_stage12_args(args, seed, output_dir, samples):
    return argparse.Namespace(
        results_dir=str(output_dir),
        stage11_results_dir=args.stage11_results_dir,
        material_dir=args.material_dir,
        external_num_samples=int(samples),
        external_dataset_seed=int(seed),
        calibration_size=0,
        num_points=512,
        sim_batch_size=args.sim_batch_size,
        refinement_calibration_samples=0,
        refinement_test_samples=int(samples),
        refinement_lambda_values=str(FIXED_LAMBDA_PRIOR),
        refinement_max_delta_values=str(FIXED_MAX_DELTA_NM),
        refinement_steps=FIXED_REFINEMENT_STEPS,
        refinement_lr=FIXED_REFINEMENT_LR,
        refinement_batch_size=args.refinement_batch_size,
        device=args.device,
        resume=args.resume,
    )


def generate_clean_data(args, dataset_seed, seed_dir):
    stage_args = make_stage12_args(args, dataset_seed, seed_dir, args.samples_per_seed)
    return s12.generate_external_dataset(stage_args, seed_dir)


def add_noise(clean_x, dataset_seed, noise_level):
    rng = np.random.default_rng(int(dataset_seed) * 1000003 + int(round(float(noise_level) * 1e6)))
    noise = rng.normal(0.0, float(noise_level), size=clean_x.shape).astype(np.float32)
    return np.clip(clean_x.astype(np.float32) + noise, 0.0, 1.0).astype(np.float32)


def predict_weighted_on_data(args, data, checkpoints, weights, run_dir):
    cache_path = run_dir / "weighted_ensemble_predictions.npz"
    if args.resume and cache_path.exists():
        return np.load(cache_path)["pred_before"]
    preds = []
    ordered_weights = []
    for ckpt in checkpoints:
        stage_args = make_stage12_args(args, ckpt["seed"], run_dir, data["y"].shape[0])
        pred = s12.predict_checkpoint(stage_args, data, ckpt)
        preds.append(pred)
        ordered_weights.append(weights[int(ckpt["seed"])])
    stack = np.stack(preds, axis=0)
    w = np.asarray(ordered_weights, dtype=np.float32)[:, None, None]
    pred_before = np.sum(stack * w, axis=0).astype(np.float32)
    np.savez_compressed(cache_path, pred_before=pred_before)
    return pred_before


def refine_noisy_with_resume(args, data_noisy, pred_before, run_dir):
    progress_path = run_dir / "refinement_progress.npz"
    n = pred_before.shape[0]
    if args.resume and progress_path.exists():
        progress = np.load(progress_path)
        pred_after = progress["pred_after"]
        done = progress["done"].astype(bool)
    else:
        pred_after = np.full_like(pred_before, np.nan, dtype=np.float32)
        done = np.zeros((n,), dtype=bool)
    stage_args = make_stage12_args(args, data_noisy.get("seed", 0), run_dir, n)
    for start in range(0, n, args.refinement_batch_size):
        end = min(start + args.refinement_batch_size, n)
        if bool(np.all(done[start:end])):
            continue
        idx = np.arange(start, end)
        refined = s12.refine_batch(
            stage_args,
            data_noisy,
            data_noisy["x"][idx],
            pred_before[idx],
            FIXED_LAMBDA_PRIOR,
            FIXED_MAX_DELTA_NM,
            FIXED_REFINEMENT_STEPS,
            FIXED_REFINEMENT_LR,
        )
        pred_after[start:end] = refined
        done[start:end] = True
        np.savez_compressed(progress_path, pred_after=pred_after, done=done, next_index=end)
        print(f"noisy refinement progress: {end}/{n}")
    if not bool(np.all(done)):
        raise RuntimeError(f"Refinement incomplete for {run_dir}")
    return pred_after


def spectrum_mse_to_target(args, data, pred, target_x):
    out = np.empty((pred.shape[0],), dtype=np.float64)
    device = torch.device(args.device)
    chunk = max(1, int(args.sim_batch_size))
    for start in range(0, len(pred), chunk):
        end = min(start + chunk, len(pred))
        inputs, _ = s8.simulate_multiangle_reflectance(
            data["wavelength"],
            pred[start:end].astype(np.float32),
            data["n_list"],
            data["multiangle_channels"],
            chunk,
            device,
        )
        diff = inputs.astype(np.float64) - target_x[start:end].astype(np.float64)
        out[start:end] = np.mean(diff * diff, axis=1)
    return out


def boundary_flags(pred_before, pred_after, tol=1e-3):
    physical = np.any((pred_after <= 30.0 + tol) | (pred_after >= 70.0 - tol), axis=1)
    lower = np.maximum(30.0, pred_before - FIXED_MAX_DELTA_NM)
    upper = np.minimum(70.0, pred_before + FIXED_MAX_DELTA_NM)
    local = np.any((pred_after <= lower + tol) | (pred_after >= upper - tol), axis=1)
    return local, physical


def summarize_run(args, dataset_seed, noise_level, clean_data, noisy_data, pred_before, pred_after, run_dir):
    true = clean_data["y"]
    before_err = np.mean(np.abs(pred_before - true), axis=1)
    after_err = np.mean(np.abs(pred_after - true), axis=1)
    noisy_before = spectrum_mse_to_target(args, clean_data, pred_before, noisy_data["x"])
    noisy_after = spectrum_mse_to_target(args, clean_data, pred_after, noisy_data["x"])
    clean_before = spectrum_mse_to_target(args, clean_data, pred_before, clean_data["x"])
    clean_after = spectrum_mse_to_target(args, clean_data, pred_after, clean_data["x"])
    corr_before, std_before = ev.mean_corr_std_ratio(true, pred_before)
    corr_after, std_after = ev.mean_corr_std_ratio(true, pred_after)
    sio2_before, tio2_before = ev.material_mae(true, pred_before)
    sio2_after, tio2_after = ev.material_mae(true, pred_after)
    displacement = np.abs(pred_after - pred_before)
    local_hit, physical_hit = boundary_flags(pred_before, pred_after)
    row = {
        "noise_level": float(noise_level),
        "dataset_seed": int(dataset_seed),
        "num_samples": int(true.shape[0]),
        "mae_before_nm": float(np.mean(before_err)),
        "mae_after_nm": float(np.mean(after_err)),
        "improvement_nm": float(np.mean(before_err) - np.mean(after_err)),
        "improvement_percent": float((np.mean(before_err) - np.mean(after_err)) / np.mean(before_err) * 100.0),
        "corr_before": corr_before,
        "corr_after": corr_after,
        "std_ratio_before": std_before,
        "std_ratio_after": std_after,
        "sio2_mae_before": sio2_before,
        "sio2_mae_after": sio2_after,
        "tio2_mae_before": tio2_before,
        "tio2_mae_after": tio2_after,
        "improved_sample_ratio": float(np.mean(after_err < before_err)),
        "worsened_sample_ratio": float(np.mean(after_err > before_err)),
        "worsened_gt_0p5_ratio": float(np.mean((after_err - before_err) > 0.5)),
        "worsened_gt_1p0_ratio": float(np.mean((after_err - before_err) > 1.0)),
        "mse_to_noisy_before": float(np.mean(noisy_before)),
        "mse_to_noisy_after": float(np.mean(noisy_after)),
        "mse_to_clean_before": float(np.mean(clean_before)),
        "mse_to_clean_after": float(np.mean(clean_after)),
    }
    per_sample = []
    for i in range(true.shape[0]):
        per_sample.append(
            {
                "noise_level": float(noise_level),
                "dataset_seed": int(dataset_seed),
                "sample_index": i,
                "thickness_mae_before": float(before_err[i]),
                "thickness_mae_after": float(after_err[i]),
                "improvement_nm": float(before_err[i] - after_err[i]),
                "spectrum_mse_to_noisy_before": float(noisy_before[i]),
                "spectrum_mse_to_noisy_after": float(noisy_after[i]),
                "spectrum_mse_to_clean_before": float(clean_before[i]),
                "spectrum_mse_to_clean_after": float(clean_after[i]),
                "refinement_displacement_mean_nm": float(np.mean(displacement[i])),
                "refinement_displacement_max_nm": float(np.max(displacement[i])),
                "local_boundary_hit": bool(local_hit[i]),
                "physical_boundary_hit": bool(physical_hit[i]),
            }
        )
    layer_rows = ev.per_layer_mae(true, pred_before, pred_after, f"{dataset_seed}_{noise_level}")
    for r in layer_rows:
        r["noise_level"] = float(noise_level)
        r["dataset_seed"] = int(dataset_seed)
    ev.write_csv(run_dir / "per_sample.csv", per_sample)
    ev.write_csv(run_dir / "per_layer_mae.csv", layer_rows)
    np.savez_compressed(run_dir / "predictions.npz", true=true, pred_before=pred_before, pred_after=pred_after)
    return row, per_sample, layer_rows


def aggregate_by_noise(summary_rows, sample_rows):
    aggregate = []
    for noise in sorted({float(r["noise_level"]) for r in summary_rows}):
        rows = [r for r in summary_rows if float(r["noise_level"]) == noise]
        samples = [r for r in sample_rows if float(r["noise_level"]) == noise]
        agg = {"noise_level": noise, "num_seeds": len(rows), "num_samples": len(samples)}
        for field in [
            "mae_before_nm",
            "mae_after_nm",
            "improvement_nm",
            "corr_before",
            "corr_after",
            "std_ratio_before",
            "std_ratio_after",
            "mse_to_noisy_before",
            "mse_to_noisy_after",
            "mse_to_clean_before",
            "mse_to_clean_after",
            "improved_sample_ratio",
            "worsened_sample_ratio",
            "worsened_gt_0p5_ratio",
            "worsened_gt_1p0_ratio",
        ]:
            vals = np.asarray([float(r[field]) for r in rows], dtype=float)
            agg[f"{field}_mean"] = float(np.mean(vals))
            agg[f"{field}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            agg[f"{field}_min"] = float(np.min(vals))
            agg[f"{field}_max"] = float(np.max(vals))
        imp = np.asarray([float(r["improvement_nm"]) for r in samples], dtype=float)
        improved = np.asarray([float(r["improvement_nm"]) > 0 for r in samples], dtype=float)
        ci_imp = ev.bootstrap_ci(imp)
        ci_ratio = ev.bootstrap_ci(improved)
        agg["pooled_improvement_nm_mean"] = float(np.mean(imp))
        agg["pooled_improvement_nm_ci95_low"] = ci_imp[0]
        agg["pooled_improvement_nm_ci95_high"] = ci_imp[1]
        agg["pooled_improved_ratio"] = float(np.mean(improved))
        agg["pooled_improved_ratio_ci95_low"] = ci_ratio[0]
        agg["pooled_improved_ratio_ci95_high"] = ci_ratio[1]
        aggregate.append(agg)
    return aggregate


def per_layer_noise_summary(layer_rows):
    out = []
    for noise in sorted({float(r["noise_level"]) for r in layer_rows}):
        for layer in range(1, 21):
            rows = [r for r in layer_rows if float(r["noise_level"]) == noise and int(r["layer_index"]) == layer]
            before = np.asarray([float(r["mae_before_nm"]) for r in rows])
            after = np.asarray([float(r["mae_after_nm"]) for r in rows])
            out.append(
                {
                    "noise_level": noise,
                    "layer_index": layer,
                    "material": rows[0]["material"],
                    "mae_before_mean": float(np.mean(before)),
                    "mae_before_std": float(np.std(before, ddof=1)) if len(before) > 1 else 0.0,
                    "mae_after_mean": float(np.mean(after)),
                    "mae_after_std": float(np.std(after, ddof=1)) if len(after) > 1 else 0.0,
                }
            )
    return out


def plot_by_noise(output_dir, aggregate, sample_rows, layer_summary):
    output_dir = Path(output_dir)
    noise = np.asarray([float(r["noise_level"]) for r in aggregate])
    labels = [str(r["noise_level"]) for r in aggregate]

    def line_plot(before_field, after_field, path, ylabel, title):
        before = [float(r[before_field]) for r in aggregate]
        after = [float(r[after_field]) for r in aggregate]
        plt.figure(figsize=(7, 4.5))
        plt.plot(noise, before, marker="o", label="before")
        plt.plot(noise, after, marker="o", label="after")
        plt.xlabel("noise level")
        plt.ylabel(ylabel)
        plt.title(title)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / path, dpi=200)
        plt.close()

    line_plot("mae_before_nm_mean", "mae_after_nm_mean", "noisy_validation_mae_before_after.png", "MAE (nm)", "Noisy external validation MAE")
    line_plot("corr_before_mean", "corr_after_mean", "noisy_validation_corr.png", "correlation", "Noisy external validation correlation")
    line_plot("mse_to_clean_before_mean", "mse_to_clean_after_mean", "noisy_validation_clean_spectrum_mse.png", "MSE to clean spectrum", "Clean spectrum MSE")
    line_plot("mse_to_noisy_before_mean", "mse_to_noisy_after_mean", "noisy_validation_noisy_spectrum_mse.png", "MSE to noisy observation", "Noisy spectrum MSE")

    plt.figure(figsize=(7, 4.5))
    plt.plot(noise, [float(r["improved_sample_ratio_mean"]) for r in aggregate], marker="o", label="improved")
    plt.plot(noise, [float(r["worsened_sample_ratio_mean"]) for r in aggregate], marker="o", label="worsened")
    plt.xlabel("noise level")
    plt.ylabel("sample ratio")
    plt.title("Noisy validation improvement/worsening ratio")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "noisy_validation_improvement_ratio.png", dpi=200)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    plt.plot(noise, [float(r["worsened_gt_0p5_ratio_mean"]) for r in aggregate], marker="o", label="worsened > 0.5 nm")
    plt.plot(noise, [float(r["worsened_gt_1p0_ratio_mean"]) for r in aggregate], marker="o", label="worsened > 1.0 nm")
    plt.xlabel("noise level")
    plt.ylabel("sample ratio")
    plt.title("Noisy validation worsened cases")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "noisy_validation_worsened_ratio.png", dpi=200)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    for noise_level in noise:
        imp = [float(r["improvement_nm"]) for r in sample_rows if float(r["noise_level"]) == noise_level]
        plt.hist(imp, bins=50, alpha=0.45, label=f"noise={noise_level}")
    plt.xlabel("per-sample MAE improvement (nm)")
    plt.title("Noisy validation improvement histogram")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "noisy_validation_improvement_histogram.png", dpi=200)
    plt.close()

    plt.figure(figsize=(9, 4.8))
    for noise_level in noise:
        rows = [r for r in layer_summary if float(r["noise_level"]) == noise_level]
        plt.plot([int(r["layer_index"]) for r in rows], [float(r["mae_after_mean"]) for r in rows], marker="o", label=f"after noise={noise_level}")
    plt.xlabel("layer index")
    plt.ylabel("MAE after refinement (nm)")
    plt.title("Noisy validation per-layer MAE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "noisy_validation_per_layer_mae.png", dpi=200)
    plt.close()


def plot_example_spectra(args, output_dir, clean_data, noisy_data, pred_before, pred_after, dataset_seed, noise_level):
    channels = clean_data["multiangle_channels"]
    labels = clean_data["multiangle_channel_labels"]
    selected = [0, len(channels) // 2, len(channels) - 1]
    wavelength = clean_data["wavelength"].detach().cpu().numpy()
    before_recon, _ = s8.simulate_multiangle_reflectance(
        clean_data["wavelength"], pred_before[:1], clean_data["n_list"], channels, args.sim_batch_size, torch.device(args.device)
    )
    after_recon, _ = s8.simulate_multiangle_reflectance(
        clean_data["wavelength"], pred_after[:1], clean_data["n_list"], channels, args.sim_batch_size, torch.device(args.device)
    )
    n_channels = len(channels)
    clean = clean_data["x"][0].reshape(n_channels, args.num_points)
    noisy = noisy_data["x"][0].reshape(n_channels, args.num_points)
    before = before_recon[0].reshape(n_channels, args.num_points)
    after = after_recon[0].reshape(n_channels, args.num_points)
    fig, axes = plt.subplots(len(selected), 1, figsize=(8, 3.1 * len(selected)), sharex=True)
    if len(selected) == 1:
        axes = [axes]
    for ax, c in zip(axes, selected):
        ax.plot(wavelength, clean[c], label="clean", linewidth=1.2)
        ax.plot(wavelength, noisy[c], label="noisy", linewidth=1.0, alpha=0.75)
        ax.plot(wavelength, before[c], "--", label="before", linewidth=1.0)
        ax.plot(wavelength, after[c], "--", label="after", linewidth=1.0)
        ax.set_ylabel("R")
        ax.set_title(labels[c])
        ax.legend(fontsize=8)
    axes[-1].set_xlabel("wavelength (nm)")
    fig.suptitle(f"Noisy validation example spectra: seed={dataset_seed}, noise={noise_level}")
    fig.tight_layout()
    fig.savefig(Path(output_dir) / "noisy_validation_example_spectra.png", dpi=200)
    plt.close(fig)


def write_report(output_dir, aggregate):
    lines = ["# Stage 12 Noisy External Validation Report", ""]
    lines.append("No model was retrained and no hyperparameter was selected from noisy external data.")
    lines.append("")
    for row in aggregate:
        noise = float(row["noise_level"])
        before = float(row["mae_before_nm_mean"])
        after = float(row["mae_after_nm_mean"])
        clean_before = float(row["mse_to_clean_before_mean"])
        clean_after = float(row["mse_to_clean_after_mean"])
        noisy_before = float(row["mse_to_noisy_before_mean"])
        noisy_after = float(row["mse_to_noisy_after_mean"])
        lines.append(f"## Noise {noise:g}")
        lines.append(f"- MAE before/after: {before:.4g} -> {after:.4g} nm")
        lines.append(f"- MSE to noisy before/after: {noisy_before:.4g} -> {noisy_after:.4g}")
        lines.append(f"- MSE to clean before/after: {clean_before:.4g} -> {clean_after:.4g}")
        if after < before:
            lines.append("- Judgment A: refinement improves thickness MAE at this noise level.")
        else:
            lines.append("- Judgment D: thickness MAE worsens; this fixed refinement is not suitable for this noise level.")
        if noisy_after < noisy_before and clean_after > clean_before:
            lines.append("- Judgment B: noisy MSE decreases while clean MSE increases; refinement is fitting measurement noise.")
        if noise >= 0.03 and after < before:
            lines.append("- Judgment C: 3% noise still benefits from refinement, but compare improvement ratio against lower noise levels.")
        lines.append("")
    lines.append("Spectrum reconstruction and true thickness recovery are reported separately. Lower spectrum MSE is not treated as proof of improved thickness.")
    Path(output_dir, "stage12_noisy_external_validation_report.md").write_text("\n".join(lines), encoding="utf-8")


def dry_run(args):
    weights, weight_path = ev.load_fixed_weights(args)
    checkpoints = s12.find_cnn_best_checkpoints(args.stage11_results_dir, beta=ev.FIXED_BETA)
    print("Stage 12 noisy external validation dry run")
    print("checkpoints:")
    for ckpt in checkpoints:
        print(f"  seed={ckpt['seed']}: {ckpt['model_path']}")
    print(f"fixed ensemble weights from: {weight_path}")
    for seed, weight in weights.items():
        print(f"  seed={seed}, weight={weight:.8g}")
    print(f"fixed refinement: lambda_prior={FIXED_LAMBDA_PRIOR:g}, max_delta_nm={FIXED_MAX_DELTA_NM:g}, steps={FIXED_REFINEMENT_STEPS}, lr={FIXED_REFINEMENT_LR:g}")
    print(f"external seeds: {parse_csv(args.external_validation_seeds, int)}")
    print(f"noise levels: {parse_csv(args.noise_levels, float)}")
    print(f"samples per seed: {args.samples_per_seed}")
    print("No training, no tuning, no README/PROJECT_LOG update.")


def run(args):
    output_dir = Path(args.results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    weights, weight_path = ev.load_fixed_weights(args)
    checkpoints = s12.find_cnn_best_checkpoints(args.stage11_results_dir, beta=ev.FIXED_BETA)
    seeds = parse_csv(args.external_validation_seeds, int)
    noise_levels = parse_csv(args.noise_levels, float)
    manifest = {
        "script_name": "stage12_noisy_external_validation.py",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "stage11_results_dir": args.stage11_results_dir,
        "stage12_results_dir": args.stage12_results_dir,
        "checkpoint_paths": [str(c["model_path"]) for c in checkpoints],
        "checkpoint_seeds": [c["seed"] for c in checkpoints],
        "checkpoint_beta": ev.FIXED_BETA,
        "ensemble_weight_file": str(weight_path),
        "ensemble_weights": weights,
        "refinement": {
            "lambda_prior": FIXED_LAMBDA_PRIOR,
            "max_delta_nm": FIXED_MAX_DELTA_NM,
            "steps": FIXED_REFINEMENT_STEPS,
            "learning_rate": FIXED_REFINEMENT_LR,
            "batch_size": args.refinement_batch_size,
        },
        "external_validation_seeds": seeds,
        "noise_levels": noise_levels,
        "samples_per_seed": args.samples_per_seed,
        "num_points": args.num_points,
        "input_mode": "multi_angle_sp",
        "angles": ANGLE_SET,
        "num_channels": 11,
        "input_dim": 5632,
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    summary_rows = []
    sample_rows_all = []
    layer_rows_all = []
    first_example = None
    for seed in seeds:
        seed_dir = output_dir / f"dataset_seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        print(f"generating/loading clean data: seed={seed}")
        clean_data = generate_clean_data(args, seed, seed_dir)
        clean_data["seed"] = seed
        for noise in noise_levels:
            start_time = time.time()
            run_dir = seed_dir / f"noise_{float_token(noise)}"
            run_dir.mkdir(parents=True, exist_ok=True)
            noisy_data = dict(clean_data)
            noisy_data["x"] = add_noise(clean_data["x"], seed, noise)
            noisy_data["seed"] = seed
            print(f"noisy validation: seed={seed}, noise={noise}")
            pred_before = predict_weighted_on_data(args, noisy_data, checkpoints, weights, run_dir)
            pred_after = refine_noisy_with_resume(args, noisy_data, pred_before, run_dir)
            row, sample_rows, layer_rows = summarize_run(args, seed, noise, clean_data, noisy_data, pred_before, pred_after, run_dir)
            row["runtime_seconds"] = float(time.time() - start_time)
            row["seconds_per_sample"] = row["runtime_seconds"] / max(args.samples_per_seed, 1)
            summary_rows.append(row)
            sample_rows_all.extend(sample_rows)
            layer_rows_all.extend(layer_rows)
            ev.write_csv(output_dir / "noisy_external_validation_summary.csv", summary_rows)
            ev.write_csv(output_dir / "noisy_external_validation_per_sample.csv", sample_rows_all)
            if first_example is None:
                first_example = (clean_data, noisy_data, pred_before, pred_after, seed, noise)
            print(
                f"seed={seed}, noise={noise}: MAE {row['mae_before_nm']:.4g} -> {row['mae_after_nm']:.4g}, "
                f"clean MSE {row['mse_to_clean_before']:.4g} -> {row['mse_to_clean_after']:.4g}, "
                f"noisy MSE {row['mse_to_noisy_before']:.4g} -> {row['mse_to_noisy_after']:.4g}"
            )
    aggregate = aggregate_by_noise(summary_rows, sample_rows_all)
    layer_summary = per_layer_noise_summary(layer_rows_all)
    ev.write_csv(output_dir / "noisy_external_validation_aggregate.csv", aggregate)
    ev.write_csv(output_dir / "noisy_external_validation_per_layer_summary.csv", layer_summary)
    plot_by_noise(output_dir, aggregate, sample_rows_all, layer_summary)
    if first_example is not None:
        plot_example_spectra(args, output_dir, *first_example)
    write_report(output_dir, aggregate)
    return output_dir


def main():
    parser = argparse.ArgumentParser(description="Stage 12 noisy external validation.")
    parser.add_argument("--run-stage12-noisy-external-validation", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--results-dir", type=str, default="results/stage12_noisy_external_validation_20layers_30_70_sp")
    parser.add_argument("--stage11-results-dir", type=str, default="results/stage11_20layer_main_suite_30_70_sp")
    parser.add_argument("--stage12-results-dir", type=str, default="results/stage12_ensemble_refinement_20layers_30_70_sp")
    parser.add_argument("--material-dir", type=str, default="materials")
    parser.add_argument("--external-validation-seeds", type=str, default="4041,4042,4043")
    parser.add_argument("--noise-levels", type=str, default="0.005,0.01,0.03")
    parser.add_argument("--samples-per-seed", type=int, default=5000)
    parser.add_argument("--refinement-batch-size", type=int, default=64)
    parser.add_argument("--sim-batch-size", type=int, default=256)
    parser.add_argument("--num-points", type=int, default=512)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.dry_run:
        dry_run(args)
        return
    if not args.run_stage12_noisy_external_validation:
        parser.error("Use --run-stage12-noisy-external-validation or --dry-run.")
    run(args)


if __name__ == "__main__":
    main()
