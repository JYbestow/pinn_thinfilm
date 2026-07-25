"""Stage 12 external validation on fully independent datasets.

This script does not train networks or tune hyperparameters. It evaluates the
fixed Stage 11 CNN checkpoints, the fixed Stage 12 validation-weighted ensemble,
and the fixed local differentiable-TMM refinement settings on new dataset seeds.
"""

import argparse
import csv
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


FIXED_BETA = 1e-4
FIXED_LAMBDA_PRIOR = 3e-3
FIXED_MAX_DELTA_NM = 6.0
FIXED_REFINEMENT_STEPS = 100
FIXED_REFINEMENT_LR = 0.02
ANGLE_SET = "0,15,30,45,60,75"


def parse_csv(text, cast=str):
    return [cast(item.strip()) for item in str(text).split(",") if item.strip()]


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


def make_stage12_args(args, seed, output_dir, num_samples=None):
    return argparse.Namespace(
        results_dir=str(output_dir),
        stage11_results_dir=args.stage11_results_dir,
        material_dir=args.material_dir,
        external_num_samples=int(num_samples or args.samples_per_seed),
        external_dataset_seed=int(seed),
        calibration_size=0,
        num_points=512,
        sim_batch_size=args.sim_batch_size,
        refinement_calibration_samples=0,
        refinement_test_samples=int(num_samples or args.samples_per_seed),
        refinement_lambda_values=str(FIXED_LAMBDA_PRIOR),
        refinement_max_delta_values=str(FIXED_MAX_DELTA_NM),
        refinement_steps=FIXED_REFINEMENT_STEPS,
        refinement_lr=FIXED_REFINEMENT_LR,
        refinement_batch_size=args.refinement_batch_size,
        device=args.device,
        resume=args.resume,
    )


def load_fixed_weights(args):
    path = Path(args.stage12_results_dir) / "phase_a_ensemble" / "ensemble_weights.csv"
    rows = read_csv(path)
    if not rows:
        raise FileNotFoundError(f"Fixed Stage 12 ensemble weights not found: {path}")
    weights = {}
    for row in rows:
        seed = int(float(row["seed"]))
        weights[seed] = float(row["weight"])
    missing = [seed for seed in [0, 1, 2] if seed not in weights]
    if missing:
        raise ValueError(f"Missing fixed ensemble weights for checkpoint seeds: {missing}")
    total = sum(weights.values())
    return {seed: weights[seed] / total for seed in [0, 1, 2]}, path


def load_or_generate_seed_data(args, seed, seed_dir):
    stage_args = make_stage12_args(args, seed, seed_dir, args.samples_per_seed)
    return s12.generate_external_dataset(stage_args, seed_dir)


def predict_weighted_ensemble(args, data, checkpoints, weights, seed_dir):
    cache_path = seed_dir / "weighted_ensemble_predictions.npz"
    if args.resume and cache_path.exists():
        cached = np.load(cache_path)
        return cached["pred_before"]

    preds = []
    ordered_weights = []
    for ckpt in checkpoints:
        pred = s12.predict_checkpoint(make_stage12_args(args, ckpt["seed"], seed_dir, args.samples_per_seed), data, ckpt)
        preds.append(pred)
        ordered_weights.append(weights[int(ckpt["seed"])])
    pred_stack = np.stack(preds, axis=0)
    w = np.asarray(ordered_weights, dtype=np.float32)[:, None, None]
    pred_before = np.sum(pred_stack * w, axis=0).astype(np.float32)
    np.savez_compressed(cache_path, pred_before=pred_before)
    return pred_before


def spectrum_mse_per_sample(args, data, pred):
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
        diff = inputs.astype(np.float64) - data["x"][start:end].astype(np.float64)
        out[start:end] = np.mean(diff * diff, axis=1)
    return out


def refine_with_resume(args, data, pred_before, seed_dir):
    progress_path = seed_dir / "refinement_progress.npz"
    n = pred_before.shape[0]
    if args.resume and progress_path.exists():
        progress = np.load(progress_path)
        pred_after = progress["pred_after"]
        done = progress["done"].astype(bool)
    else:
        pred_after = np.full_like(pred_before, np.nan, dtype=np.float32)
        done = np.zeros((n,), dtype=bool)

    for start in range(0, n, args.refinement_batch_size):
        end = min(start + args.refinement_batch_size, n)
        if bool(np.all(done[start:end])):
            continue
        batch_idx = np.arange(start, end)
        refined = s12.refine_batch(
            make_stage12_args(args, data.get("seed", 0), seed_dir, n),
            data,
            data["x"][batch_idx],
            pred_before[batch_idx],
            FIXED_LAMBDA_PRIOR,
            FIXED_MAX_DELTA_NM,
            FIXED_REFINEMENT_STEPS,
            FIXED_REFINEMENT_LR,
        )
        pred_after[start:end] = refined
        done[start:end] = True
        np.savez_compressed(progress_path, pred_after=pred_after, done=done, next_index=end)
        print(f"seed refinement progress: {end}/{n}")

    if not bool(np.all(done)):
        raise RuntimeError(f"Refinement incomplete for {seed_dir}")
    return pred_after


def mean_corr_std_ratio(true, pred):
    return s12.mean_corr_std_ratio(true, pred)


def material_mae(true, pred):
    return s12.material_mae(true, pred)


def boundary_hit_ratio(pred_before, pred_after, tol=1e-3):
    global_low = pred_after <= 30.0 + tol
    global_high = pred_after >= 70.0 - tol
    local_low = pred_after <= np.maximum(30.0, pred_before - FIXED_MAX_DELTA_NM) + tol
    local_high = pred_after >= np.minimum(70.0, pred_before + FIXED_MAX_DELTA_NM) - tol
    return float(np.mean(global_low | global_high | local_low | local_high))


def per_layer_mae(true, before, after, seed=None):
    rows = []
    for idx in range(true.shape[1]):
        row = {
            "layer_index": idx + 1,
            "material": "SiO2" if idx % 2 == 0 else "TiO2",
            "mae_before_nm": float(np.mean(np.abs(before[:, idx] - true[:, idx]))),
            "mae_after_nm": float(np.mean(np.abs(after[:, idx] - true[:, idx]))),
        }
        if seed is not None:
            row["seed"] = seed
        rows.append(row)
    return rows


def summarize_seed(args, seed, data, pred_before, pred_after, seed_dir):
    true = data["y"]
    before_err = np.mean(np.abs(pred_before - true), axis=1)
    after_err = np.mean(np.abs(pred_after - true), axis=1)
    spec_before = spectrum_mse_per_sample(args, data, pred_before)
    spec_after = spectrum_mse_per_sample(args, data, pred_after)
    corr_before, std_before = mean_corr_std_ratio(true, pred_before)
    corr_after, std_after = mean_corr_std_ratio(true, pred_after)
    sio2_before, tio2_before = material_mae(true, pred_before)
    sio2_after, tio2_after = material_mae(true, pred_after)
    displacement = np.abs(pred_after - pred_before)
    row = {
        "seed": int(seed),
        "num_samples": int(true.shape[0]),
        "mae_before_nm": float(np.mean(before_err)),
        "mae_after_nm": float(np.mean(after_err)),
        "improvement_nm": float(np.mean(before_err) - np.mean(after_err)),
        "improvement_percent": float((np.mean(before_err) - np.mean(after_err)) / np.mean(before_err) * 100.0),
        "corr_before": corr_before,
        "corr_after": corr_after,
        "std_ratio_before": std_before,
        "std_ratio_after": std_after,
        "spectrum_mse_before": float(np.mean(spec_before)),
        "spectrum_mse_after": float(np.mean(spec_after)),
        "sio2_mae_before": sio2_before,
        "sio2_mae_after": sio2_after,
        "tio2_mae_before": tio2_before,
        "tio2_mae_after": tio2_after,
        "improved_sample_ratio": float(np.mean(after_err < before_err)),
        "worsened_sample_ratio": float(np.mean(after_err > before_err)),
        "improvement_gt_0p5_ratio": float(np.mean((before_err - after_err) > 0.5)),
        "worsened_gt_0p5_ratio": float(np.mean((after_err - before_err) > 0.5)),
        "worsened_gt_1p0_ratio": float(np.mean((after_err - before_err) > 1.0)),
        "average_refinement_displacement_nm": float(np.mean(displacement)),
        "maximum_refinement_displacement_nm": float(np.max(displacement)),
        "boundary_hit_ratio": boundary_hit_ratio(pred_before, pred_after),
    }
    per_sample = [
        {
            "seed": int(seed),
            "sample_index": i,
            "mae_before_nm": float(before_err[i]),
            "mae_after_nm": float(after_err[i]),
            "improvement_nm": float(before_err[i] - after_err[i]),
            "spectrum_mse_before": float(spec_before[i]),
            "spectrum_mse_after": float(spec_after[i]),
            "spectrum_improved": bool(spec_after[i] < spec_before[i]),
            "thickness_improved": bool(after_err[i] < before_err[i]),
        }
        for i in range(true.shape[0])
    ]
    write_csv(seed_dir / "per_sample.csv", per_sample)
    write_csv(seed_dir / "per_layer_mae.csv", per_layer_mae(true, pred_before, pred_after, seed))
    np.savez_compressed(seed_dir / "predictions.npz", true=true, pred_before=pred_before, pred_after=pred_after)
    return row, per_sample, per_layer_mae(true, pred_before, pred_after, seed)


def bootstrap_ci(values, fn=np.mean, n_boot=2000, seed=1234):
    values = np.asarray(values)
    rng = np.random.default_rng(seed)
    stats = []
    n = len(values)
    for _ in range(n_boot):
        sample = values[rng.integers(0, n, size=n)]
        stats.append(float(fn(sample)))
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def aggregate_results(summary_rows, sample_rows, layer_rows):
    numeric_fields = [
        "mae_before_nm",
        "mae_after_nm",
        "improvement_nm",
        "corr_before",
        "corr_after",
        "std_ratio_before",
        "std_ratio_after",
        "spectrum_mse_before",
        "spectrum_mse_after",
        "sio2_mae_before",
        "sio2_mae_after",
        "tio2_mae_before",
        "tio2_mae_after",
        "improved_sample_ratio",
        "worsened_sample_ratio",
    ]
    rows = []
    row = {"scope": "seed_mean_std", "num_seeds": len(summary_rows)}
    for field in numeric_fields:
        vals = np.asarray([float(r[field]) for r in summary_rows], dtype=float)
        row[f"{field}_mean"] = float(np.mean(vals))
        row[f"{field}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        row[f"{field}_min"] = float(np.min(vals))
        row[f"{field}_max"] = float(np.max(vals))
    rows.append(row)

    before = np.asarray([float(r["mae_before_nm"]) for r in sample_rows])
    after = np.asarray([float(r["mae_after_nm"]) for r in sample_rows])
    improved = after < before
    imp = before - after
    ci_imp = bootstrap_ci(imp)
    ci_ratio = bootstrap_ci(improved.astype(float))
    rows.append(
        {
            "scope": "pooled_samples",
            "num_samples": len(sample_rows),
            "mae_before_nm_mean": float(np.mean(before)),
            "mae_after_nm_mean": float(np.mean(after)),
            "improvement_nm_mean": float(np.mean(imp)),
            "improvement_nm_ci95_low": ci_imp[0],
            "improvement_nm_ci95_high": ci_imp[1],
            "improved_sample_ratio_mean": float(np.mean(improved)),
            "improved_sample_ratio_ci95_low": ci_ratio[0],
            "improved_sample_ratio_ci95_high": ci_ratio[1],
        }
    )

    layer_summary = []
    for layer in range(1, 21):
        rows_l = [r for r in layer_rows if int(r["layer_index"]) == layer]
        before_l = np.asarray([float(r["mae_before_nm"]) for r in rows_l])
        after_l = np.asarray([float(r["mae_after_nm"]) for r in rows_l])
        layer_summary.append(
            {
                "layer_index": layer,
                "material": rows_l[0]["material"],
                "mae_before_mean": float(np.mean(before_l)),
                "mae_before_std": float(np.std(before_l, ddof=1)) if len(before_l) > 1 else 0.0,
                "mae_after_mean": float(np.mean(after_l)),
                "mae_after_std": float(np.std(after_l, ddof=1)) if len(after_l) > 1 else 0.0,
            }
        )
    return rows, layer_summary


def plot_outputs(output_dir, summary_rows, sample_rows, layer_summary):
    output_dir = Path(output_dir)
    seeds = [str(r["seed"]) for r in summary_rows]
    x = np.arange(len(seeds))

    before = np.asarray([float(r["mae_before_nm"]) for r in summary_rows])
    after = np.asarray([float(r["mae_after_nm"]) for r in summary_rows])
    plt.figure(figsize=(7, 4.5))
    plt.plot(x, before, marker="o", label="before")
    plt.plot(x, after, marker="o", label="after")
    plt.axhline(np.mean(after), color="#f58518", linestyle="--", label=f"after mean={np.mean(after):.3g}")
    plt.xticks(x, seeds)
    plt.xlabel("external dataset seed")
    plt.ylabel("MAE (nm)")
    plt.title("Stage 12 external validation MAE before/after")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "external_validation_mae_before_after.png", dpi=200)
    plt.close()

    improvement = before - after
    plt.figure(figsize=(7, 4.5))
    plt.bar(seeds, improvement)
    plt.ylabel("MAE improvement (nm)")
    plt.title("Refinement improvement by external seed")
    plt.tight_layout()
    plt.savefig(output_dir / "external_validation_improvement_by_seed.png", dpi=200)
    plt.close()

    sample_imp = np.asarray([float(r["improvement_nm"]) for r in sample_rows])
    plt.figure(figsize=(7, 4.5))
    plt.hist(sample_imp, bins=60)
    plt.xlabel("per-sample MAE improvement (nm)")
    plt.title("External validation improvement histogram")
    plt.tight_layout()
    plt.savefig(output_dir / "external_validation_improvement_histogram.png", dpi=200)
    plt.close()

    layer_x = np.asarray([int(r["layer_index"]) for r in layer_summary])
    before_l = np.asarray([float(r["mae_before_mean"]) for r in layer_summary])
    after_l = np.asarray([float(r["mae_after_mean"]) for r in layer_summary])
    before_e = np.asarray([float(r["mae_before_std"]) for r in layer_summary])
    after_e = np.asarray([float(r["mae_after_std"]) for r in layer_summary])
    plt.figure(figsize=(9, 4.8))
    plt.errorbar(layer_x, before_l, yerr=before_e, marker="o", label="before")
    plt.errorbar(layer_x, after_l, yerr=after_e, marker="o", label="after")
    plt.xlabel("layer index")
    plt.ylabel("MAE (nm)")
    plt.title("External validation per-layer MAE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "external_validation_per_layer_mae.png", dpi=200)
    plt.close()

    labels = ["SiO2", "TiO2"]
    sio2_before = np.mean([float(r["sio2_mae_before"]) for r in summary_rows])
    sio2_after = np.mean([float(r["sio2_mae_after"]) for r in summary_rows])
    tio2_before = np.mean([float(r["tio2_mae_before"]) for r in summary_rows])
    tio2_after = np.mean([float(r["tio2_mae_after"]) for r in summary_rows])
    plt.figure(figsize=(6, 4.5))
    width = 0.35
    pos = np.arange(2)
    plt.bar(pos - width / 2, [sio2_before, tio2_before], width, label="before")
    plt.bar(pos + width / 2, [sio2_after, tio2_after], width, label="after")
    plt.xticks(pos, labels)
    plt.ylabel("MAE (nm)")
    plt.title("External validation material MAE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "external_validation_material_mae.png", dpi=200)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    plt.plot(x, [float(r["corr_before"]) for r in summary_rows], marker="o", label="corr before")
    plt.plot(x, [float(r["corr_after"]) for r in summary_rows], marker="o", label="corr after")
    plt.plot(x, [float(r["std_ratio_before"]) for r in summary_rows], marker="s", label="std ratio before")
    plt.plot(x, [float(r["std_ratio_after"]) for r in summary_rows], marker="s", label="std ratio after")
    plt.xticks(x, seeds)
    plt.title("External validation corr and std ratio")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "external_validation_corr_std_ratio.png", dpi=200)
    plt.close()

    worst = sorted(sample_rows, key=lambda r: float(r["mae_after_nm"]) - float(r["mae_before_nm"]), reverse=True)[:10]
    plt.figure(figsize=(8, 4.5))
    names = [f"{r['seed']}-{r['sample_index']}" for r in worst]
    vals = [float(r["mae_after_nm"]) - float(r["mae_before_nm"]) for r in worst]
    plt.bar(np.arange(len(vals)), vals)
    plt.xticks(np.arange(len(vals)), names, rotation=35)
    plt.ylabel("MAE worsening (nm)")
    plt.title("Worst worsened external validation cases")
    plt.tight_layout()
    plt.savefig(output_dir / "external_validation_worsened_cases.png", dpi=200)
    plt.close()

    plt.figure(figsize=(6, 4.5))
    plt.bar(seeds, [float(r["seconds_per_sample"]) for r in summary_rows])
    plt.ylabel("seconds / sample")
    plt.title("External validation refinement runtime")
    plt.tight_layout()
    plt.savefig(output_dir / "external_validation_runtime.png", dpi=200)
    plt.close()


def write_report(output_dir, summary_rows, aggregate_rows):
    after = np.asarray([float(r["mae_after_nm"]) for r in summary_rows])
    spec_before = np.asarray([float(r["spectrum_mse_before"]) for r in summary_rows])
    spec_after = np.asarray([float(r["spectrum_mse_after"]) for r in summary_rows])
    improve = np.asarray([float(r["improvement_nm"]) for r in summary_rows])
    if np.all(after < 4.0):
        verdict = "All external seeds have refined MAE below 4.0 nm; the Stage 12 improvement is externally reproducible under this test."
    elif np.mean(after) < 4.0:
        verdict = "Mean refined MAE is below 4.0 nm, but at least one seed exceeds 4.0 nm; the method is effective with some dataset sensitivity."
    elif np.sum(after > 3.771) >= 2:
        verdict = "Multiple external seeds are above the prior 3.771 nm reference; the earlier result has dataset dependence and should be treated cautiously."
    elif np.all(spec_after < spec_before) and np.any(improve <= 0):
        verdict = "Spectrum MSE decreases while thickness MAE does not consistently improve; residual spectral non-uniqueness remains a bottleneck."
    else:
        verdict = "External validation shows mixed behavior; inspect per-seed and per-sample outputs before making a final claim."

    text = f"""# Stage 12 External Validation Report

## Fixed Method

- Checkpoints: Stage 11 CNN-PINN seeds 0, 1, 2, beta=1e-4
- Ensemble: fixed Stage 12 validation-weighted ensemble
- Refinement: lambda_prior={FIXED_LAMBDA_PRIOR:g}, max_delta_nm={FIXED_MAX_DELTA_NM:g}, steps={FIXED_REFINEMENT_STEPS}, learning_rate={FIXED_REFINEMENT_LR:g}

No network was retrained. No hyperparameter was selected from the external validation data. True thickness was used only for final evaluation.

## External Seeds

Mean refined MAE over seeds: {float(np.mean(after)):.4g} +/- {float(np.std(after, ddof=1)) if len(after) > 1 else 0.0:.4g} nm

Mean improvement: {float(np.mean(improve)):.4g} nm

## Automatic Judgment

{verdict}

## Interpretation

This report distinguishes spectrum reconstruction from true thickness recovery. A lower spectrum MSE does not by itself prove a better thickness estimate. Cases where spectrum improves but thickness worsens should be interpreted as evidence of remaining non-uniqueness in the inverse problem.
"""
    path = Path(output_dir) / "stage12_external_validation_report.md"
    path.write_text(text, encoding="utf-8")


def dry_run(args):
    weights, weight_path = load_fixed_weights(args)
    checkpoints = s12.find_cnn_best_checkpoints(args.stage11_results_dir, beta=FIXED_BETA)
    print("Stage 12 external validation dry run")
    print("checkpoints:")
    for ckpt in checkpoints:
        print(f"  seed={ckpt['seed']}: {ckpt['model_path']}")
    print(f"fixed ensemble weights from: {weight_path}")
    for seed, weight in weights.items():
        print(f"  seed={seed}, weight={weight:.8g}")
    print(f"fixed refinement: lambda_prior={FIXED_LAMBDA_PRIOR:g}, max_delta_nm={FIXED_MAX_DELTA_NM:g}, steps={FIXED_REFINEMENT_STEPS}, lr={FIXED_REFINEMENT_LR:g}")
    print(f"external validation seeds: {parse_csv(args.external_validation_seeds, int)}")
    print(f"samples per seed: {args.samples_per_seed}")
    print("No training, no tuning, no README/PROJECT_LOG update.")


def run(args):
    output_dir = Path(args.results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    weights, weight_path = load_fixed_weights(args)
    checkpoints = s12.find_cnn_best_checkpoints(args.stage11_results_dir, beta=FIXED_BETA)
    seeds = parse_csv(args.external_validation_seeds, int)
    manifest = {
        "script_name": "stage12_external_validation.py",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "stage11_results_dir": args.stage11_results_dir,
        "stage12_results_dir": args.stage12_results_dir,
        "checkpoint_paths": [str(c["model_path"]) for c in checkpoints],
        "checkpoint_seeds": [c["seed"] for c in checkpoints],
        "checkpoint_beta": FIXED_BETA,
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
        "samples_per_seed": args.samples_per_seed,
        "num_points": 512,
        "input_mode": "multi_angle_sp",
        "angles": ANGLE_SET,
        "num_channels": 11,
        "input_dim": 5632,
        "material_dir": args.material_dir,
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    summary_rows = []
    all_sample_rows = []
    all_layer_rows = []
    for seed in seeds:
        seed_start = time.time()
        seed_dir = output_dir / f"external_seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        print(f"external validation seed={seed}")
        data = load_or_generate_seed_data(args, seed, seed_dir)
        data["seed"] = seed
        pred_before = predict_weighted_ensemble(args, data, checkpoints, weights, seed_dir)
        pred_after = refine_with_resume(args, data, pred_before, seed_dir)
        row, sample_rows, layer_rows = summarize_seed(args, seed, data, pred_before, pred_after, seed_dir)
        row["runtime_seconds"] = float(time.time() - seed_start)
        row["seconds_per_sample"] = row["runtime_seconds"] / max(args.samples_per_seed, 1)
        summary_rows.append(row)
        all_sample_rows.extend(sample_rows)
        all_layer_rows.extend(layer_rows)
        write_csv(output_dir / "external_validation_summary.csv", summary_rows)
        write_csv(output_dir / "external_validation_per_sample.csv", all_sample_rows)
        print(
            f"seed={seed}: MAE {row['mae_before_nm']:.4g} -> {row['mae_after_nm']:.4g}, "
            f"improved={row['improved_sample_ratio']:.3g}, spectrum {row['spectrum_mse_before']:.4g} -> {row['spectrum_mse_after']:.4g}"
        )

    aggregate_rows, layer_summary = aggregate_results(summary_rows, all_sample_rows, all_layer_rows)
    write_csv(output_dir / "external_validation_aggregate.csv", aggregate_rows)
    write_csv(output_dir / "external_validation_per_layer_summary.csv", layer_summary)
    plot_outputs(output_dir, summary_rows, all_sample_rows, layer_summary)
    write_report(output_dir, summary_rows, aggregate_rows)
    return output_dir


def main():
    parser = argparse.ArgumentParser(description="Stage 12 fully independent external validation.")
    parser.add_argument("--run-stage12-external-validation", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--results-dir", type=str, default="results/stage12_external_validation_20layers_30_70_sp")
    parser.add_argument("--stage11-results-dir", type=str, default="results/stage11_20layer_main_suite_30_70_sp")
    parser.add_argument("--stage12-results-dir", type=str, default="results/stage12_ensemble_refinement_20layers_30_70_sp")
    parser.add_argument("--material-dir", type=str, default="materials")
    parser.add_argument("--external-validation-seeds", type=str, default="3031,3032,3033")
    parser.add_argument("--samples-per-seed", type=int, default=5000)
    parser.add_argument("--refinement-batch-size", type=int, default=64)
    parser.add_argument("--sim-batch-size", type=int, default=256)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.dry_run:
        dry_run(args)
        return
    if not args.run_stage12_external_validation:
        parser.error("Use --run-stage12-external-validation or --dry-run.")
    run(args)


if __name__ == "__main__":
    main()
