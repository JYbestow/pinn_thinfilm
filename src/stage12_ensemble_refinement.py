"""Stage 12: 20-layer CNN ensemble and differentiable-TMM local refinement.

This script is intentionally independent from the Stage 11 suite. It imports
Stage 8/11 utilities for material loading, multi-angle spectra, CNN model
loading, metrics, and plotting where possible.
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
import stage11_20layer_main_suite as s11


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


def mean_corr_std_ratio(true, pred):
    corrs, ratios = [], []
    for idx in range(true.shape[1]):
        true_i = true[:, idx]
        pred_i = pred[:, idx]
        corrs.append(s8.safe_pearson_corr(true_i, pred_i))
        true_std = float(np.std(true_i))
        ratios.append(float(np.std(pred_i)) / true_std if true_std > 1e-12 else np.nan)
    return s8.safe_nanmean(corrs), s8.safe_nanmean(ratios)


def material_mae(true, pred):
    sio2_idx = np.arange(true.shape[1]) % 2 == 0
    tio2_idx = ~sio2_idx
    return float(np.mean(np.abs(pred[:, sio2_idx] - true[:, sio2_idx]))), float(
        np.mean(np.abs(pred[:, tio2_idx] - true[:, tio2_idx]))
    )


def make_args(args, output_dir, seed=2026):
    return argparse.Namespace(
        results_dir=str(output_dir),
        material_dir=args.material_dir,
        model_type="cnn",
        training_mode="hybrid_tandem",
        input_mode="multi_angle_sp",
        angles="0,15,30,45,60,75",
        num_periods=10,
        num_samples=args.external_num_samples,
        num_points=args.num_points,
        wavelength_min=400.0,
        wavelength_max=900.0,
        thickness_min=30.0,
        thickness_max=70.0,
        epochs=50,
        batch_size=args.refinement_batch_size,
        lr=1e-3,
        alpha=1e-3,
        warmup_epochs=20,
        tandem_beta=1e-4,
        device=args.device,
        seed=int(seed),
        sim_batch_size=args.sim_batch_size,
        retrain=False,
        structure_hidden_size=128,
        structure_num_lstm_layers=2,
        structure_dropout=0.1,
        task_description="stage12 external ensemble/refinement dataset",
        num_channels=11,
        num_parameters=None,
        train_time_seconds=None,
    )


def generate_external_dataset(args, output_dir):
    cache = Path(output_dir) / "cache" / f"external_seed_{args.external_dataset_seed}_n{args.external_num_samples}.npz"
    if args.resume and cache.exists():
        data_np = np.load(cache)
        stage_args = make_args(args, output_dir, args.external_dataset_seed)
        layer_materials = s8.build_layer_materials(stage_args.num_periods)
        wavelength = s8.make_wavelength(stage_args, torch.device(args.device))
        n_list = s8.load_n_list(layer_materials, wavelength, args.material_dir, torch.device(args.device))
        channels = s8.make_multiangle_channels("multi_angle_sp", s8.parse_float_csv(stage_args.angles))
        return {
            "x": data_np["x"],
            "y": data_np["y"],
            "wavelength": wavelength,
            "n_list": n_list,
            "multiangle_channels": channels,
            "multiangle_channel_labels": [s8.multiangle_channel_label(c) for c in channels],
            "layer_materials": layer_materials,
            "num_layers": 20,
            "num_channels": len(channels),
            "input_dim": len(channels) * args.num_points,
        }

    cache.parent.mkdir(parents=True, exist_ok=True)
    stage_args = make_args(args, output_dir, args.external_dataset_seed)
    device = torch.device(args.device)
    layer_materials = s8.build_layer_materials(stage_args.num_periods)
    wavelength = s8.make_wavelength(stage_args, device)
    n_list = s8.load_n_list(layer_materials, wavelength, args.material_dir, device)
    channels = s8.make_multiangle_channels("multi_angle_sp", s8.parse_float_csv(stage_args.angles))
    rng = np.random.default_rng(args.external_dataset_seed)
    y = rng.uniform(30.0, 70.0, size=(args.external_num_samples, 20)).astype(np.float32)
    x = np.empty((args.external_num_samples, len(channels) * args.num_points), dtype=np.float32)
    chunk = max(1, int(args.sim_batch_size))
    for start in range(0, args.external_num_samples, chunk):
        end = min(start + chunk, args.external_num_samples)
        inputs, _ = s8.simulate_multiangle_reflectance(wavelength, y[start:end], n_list, channels, chunk, device)
        x[start:end] = inputs
    np.savez_compressed(cache, x=x, y=y)
    return {
        "x": x,
        "y": y,
        "wavelength": wavelength,
        "n_list": n_list,
        "multiangle_channels": channels,
        "multiangle_channel_labels": [s8.multiangle_channel_label(c) for c in channels],
        "layer_materials": layer_materials,
        "num_layers": 20,
        "num_channels": len(channels),
        "input_dim": len(channels) * args.num_points,
    }


def find_cnn_best_checkpoints(stage11_dir, beta=1e-4):
    found = []
    base = Path(stage11_dir) / "phase_c_core_benchmark"
    for seed in [0, 1, 2]:
        candidates = sorted(base.glob(f"core_cnn_best_seed{seed}*"))
        matches = []
        for candidate in candidates:
            summary = read_csv(candidate / "summary.csv")
            model_path = candidate / "model.pt"
            if not summary or not model_path.exists():
                continue
            row = summary[0]
            row_beta = row.get("beta", row.get("tandem_beta", "nan"))
            try:
                row_beta = float(row_beta)
            except ValueError:
                row_beta = np.nan
            if abs(row_beta - beta) < 1e-12:
                matches.append((candidate, row, model_path))
        if not matches:
            raise FileNotFoundError(f"No cnn_best checkpoint for seed={seed}, beta={beta:g} under {base}")
        # Prefer the non-backup current directory if it matches; otherwise use the first matching backup.
        matches.sort(key=lambda item: ("backup" in item[0].name, item[0].name))
        run_dir, row, model_path = matches[0]
        found.append({"seed": seed, "run_dir": run_dir, "summary": row, "model_path": model_path})
    return found


def predict_checkpoint(args, data, checkpoint):
    stage_args = make_args(args, args.results_dir, seed=checkpoint["seed"])
    stage_args.num_channels = data["num_channels"]
    model_data = {"input_dim": data["input_dim"], "num_layers": data["num_layers"], "num_channels": data["num_channels"]}
    model = s8.make_model(stage_args, model_data).to(args.device)
    model.load_state_dict(torch.load(checkpoint["model_path"], map_location=args.device))
    model.eval()
    x = data["x"]
    preds = []
    with torch.no_grad():
        for start in range(0, len(x), args.refinement_batch_size):
            batch = torch.from_numpy(x[start : start + args.refinement_batch_size]).float().to(args.device)
            pred_norm = model(batch)
            pred_nm = s8.thickness_norm_to_nm(pred_norm, 30.0, 70.0)
            preds.append(pred_nm.cpu().numpy().astype(np.float32))
    return np.concatenate(preds, axis=0)


def spectrum_mse_np(args, data, pred, idx):
    target = data["x"][idx]
    pred = pred.astype(np.float32)
    total_sq = 0.0
    total_count = 0
    for start in range(0, len(pred), args.sim_batch_size):
        end = min(start + args.sim_batch_size, len(pred))
        inputs, _ = s8.simulate_multiangle_reflectance(
            data["wavelength"],
            pred[start:end],
            data["n_list"],
            data["multiangle_channels"],
            args.sim_batch_size,
            torch.device(args.device),
        )
        diff = inputs.astype(np.float64) - target[start:end].astype(np.float64)
        total_sq += float(np.sum(diff * diff))
        total_count += int(diff.size)
    return total_sq / max(total_count, 1)


def per_layer_rows(true, pred, baseline):
    rows = []
    for i in range(true.shape[1]):
        true_i = true[:, i]
        pred_i = pred[:, i]
        base_i = baseline[:, i]
        true_std = float(np.std(true_i))
        rows.append(
            {
                "layer_index": i + 1,
                "material": "SiO2" if i % 2 == 0 else "TiO2",
                "baseline_mae_nm": float(np.mean(np.abs(base_i - true_i))),
                "model_mae_nm": float(np.mean(np.abs(pred_i - true_i))),
                "model_corr": s8.safe_pearson_corr(true_i, pred_i),
                "model_std_ratio": float(np.std(pred_i)) / true_std if true_std > 1e-12 else np.nan,
            }
        )
    return rows


def summary_metrics(args, data, name, pred, idx, spectrum=True):
    true = data["y"][idx]
    baseline = np.full_like(true, 50.0)
    mae = float(np.mean(np.abs(pred - true)))
    base_mae = float(np.mean(np.abs(baseline - true)))
    corr, std_ratio = mean_corr_std_ratio(true, pred)
    sio2_mae, tio2_mae = material_mae(true, pred)
    spec = spectrum_mse_np(args, data, pred, idx) if spectrum else np.nan
    return {
        "method": name,
        "num_samples": len(idx),
        "mae_nm": mae,
        "baseline_mae_nm": base_mae,
        "relative_to_baseline": mae / base_mae,
        "mean_corr": corr,
        "mean_std_ratio": std_ratio,
        "spectrum_mse": spec,
        "sio2_mae_nm": sio2_mae,
        "tio2_mae_nm": tio2_mae,
    }


def plot_bar(rows, field, path, title):
    labels = [r["method"] for r in rows]
    vals = [float(r[field]) for r in rows]
    plt.figure(figsize=(max(7, len(labels) * 1.1), 4.5))
    bars = plt.bar(np.arange(len(labels)), vals, color="#4c78a8")
    if vals:
        bars[int(np.nanargmin(vals))].set_color("#f58518")
    plt.xticks(np.arange(len(labels)), labels, rotation=20)
    plt.ylabel(field)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def plot_per_layer(rows_by_method, path):
    plt.figure(figsize=(9, 4.8))
    for name, rows in rows_by_method.items():
        plt.plot([r["layer_index"] for r in rows], [r["model_mae_nm"] for r in rows], marker="o", label=name)
    plt.xlabel("layer index")
    plt.ylabel("MAE (nm)")
    plt.title("Per-layer MAE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def phase_a_ensemble(args, output_dir, data, checkpoints):
    phase = Path(output_dir) / "phase_a_ensemble"
    phase.mkdir(parents=True, exist_ok=True)
    cal_idx = np.arange(args.calibration_size)
    test_idx = np.arange(args.calibration_size, args.external_num_samples)
    pred_cache = phase / "prediction_cache.npz"
    if args.resume and pred_cache.exists():
        cached = np.load(pred_cache)
        preds = {f"cnn_seed{seed}": cached[f"cnn_seed{seed}"] for seed in [0, 1, 2]}
    else:
        preds = {}
        for ckpt in checkpoints:
            key = f"cnn_seed{ckpt['seed']}"
            preds[key] = predict_checkpoint(args, data, ckpt)
        np.savez_compressed(pred_cache, **preds)
    val_maes = np.array([float(ckpt["summary"].get("val_mae_nm", ckpt["summary"].get("model_thickness_mae_nm"))) for ckpt in checkpoints])
    weights = 1.0 / (val_maes + 1e-8)
    weights = weights / np.sum(weights)
    pred_stack = np.stack([preds[f"cnn_seed{seed}"] for seed in [0, 1, 2]], axis=0)
    rules = {
        **preds,
        "ensemble_mean": np.mean(pred_stack, axis=0),
        "ensemble_median": np.median(pred_stack, axis=0),
        "ensemble_weighted": np.sum(pred_stack * weights[:, None, None], axis=0),
    }
    write_csv(
        phase / "ensemble_weights.csv",
        [{"seed": ckpt["seed"], "val_mae_nm": val_maes[i], "weight": weights[i], "checkpoint": str(ckpt["model_path"])} for i, ckpt in enumerate(checkpoints)],
    )
    cal_rows = [summary_metrics(args, data, name, pred[cal_idx], cal_idx, spectrum=False) for name, pred in rules.items()]
    best_rule = min(cal_rows, key=lambda row: float(row["mae_nm"]))["method"]
    for row in cal_rows:
        row["selected_best"] = row["method"] == best_rule
    write_csv(phase / "ensemble_calibration_summary.csv", cal_rows)
    test_rows = [summary_metrics(args, data, name, pred[test_idx], test_idx, spectrum=True) for name, pred in rules.items()]
    for row in test_rows:
        row["selected_by_calibration"] = row["method"] == best_rule
    write_csv(phase / "ensemble_test_summary.csv", test_rows)
    plot_bar(test_rows, "mae_nm", phase / "ensemble_mae.png", "Ensemble test MAE")
    plot_bar(test_rows, "mean_corr", phase / "ensemble_corr.png", "Ensemble test correlation")
    per_layer = {name: per_layer_rows(data["y"][test_idx], pred[test_idx], np.full_like(data["y"][test_idx], 50.0)) for name, pred in rules.items() if name == best_rule or name.startswith("cnn_seed")}
    plot_per_layer(per_layer, phase / "ensemble_per_layer_mae.png")
    best_pred = rules[best_rule][test_idx]
    true = data["y"][test_idx]
    plt.figure(figsize=(7, 4.5))
    plt.hist(true.reshape(-1), bins=40, alpha=0.5, label="true")
    plt.hist(best_pred.reshape(-1), bins=40, alpha=0.5, label=best_rule)
    plt.legend()
    plt.xlabel("thickness (nm)")
    plt.title("Ensemble thickness distribution")
    plt.tight_layout()
    plt.savefig(phase / "ensemble_thickness_distribution.png", dpi=200)
    plt.close()
    s11.plot_final_selected_scatter(true, best_pred, phase / "ensemble_selected_layers_scatter.png", f"Ensemble selected rule: {best_rule}")
    return best_rule, rules[best_rule], cal_idx, test_idx, test_rows


def differentiable_multiangle(args, data, thickness):
    channels = data["multiangle_channels"]
    return s8.multiangle_reflectance_tensor(data["wavelength"], thickness, data["n_list"], channels)


def phase_b_tmm_validation(args, output_dir, data):
    phase = Path(output_dir) / "phase_b_tmm_validation"
    phase.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)
    thickness = rng.uniform(30, 70, size=(100, 20)).astype(np.float32)
    np_inputs, _ = s8.simulate_multiangle_reflectance(
        data["wavelength"], thickness, data["n_list"], data["multiangle_channels"], args.sim_batch_size, torch.device(args.device)
    )
    t = torch.from_numpy(thickness).float().to(args.device).requires_grad_(True)
    torch_inputs = differentiable_multiangle(args, data, t)
    loss = torch_inputs.mean()
    loss.backward()
    torch_np = torch_inputs.detach().cpu().numpy()
    diff = np.abs(torch_np - np_inputs)
    row = {
        "num_samples": 100,
        "max_abs_error": float(np.max(diff)),
        "mean_abs_error": float(np.mean(diff)),
        "gradient_finite": bool(torch.isfinite(t.grad).all().item()),
        "threshold": 1e-4,
        "passed": bool(np.max(diff) < 1e-4 and torch.isfinite(t.grad).all().item()),
    }
    write_csv(phase / "differentiable_tmm_validation.csv", [row])
    plt.figure(figsize=(8, 4.5))
    plt.plot(np_inputs[0], label="existing TMM", linewidth=1)
    plt.plot(torch_np[0], "--", label="torch differentiable TMM", linewidth=1)
    plt.legend()
    plt.title("Differentiable TMM validation example")
    plt.tight_layout()
    plt.savefig(phase / "differentiable_tmm_example.png", dpi=200)
    plt.close()
    if not row["passed"]:
        raise RuntimeError(f"Differentiable TMM validation failed: {row}")
    return row


def init_raw_from_d(d_init, lower, upper):
    span = torch.clamp(upper - lower, min=1e-6)
    y = torch.clamp((d_init - lower) / span, 1e-4, 1 - 1e-4)
    return torch.log(y / (1 - y))


def refine_batch(args, data, spectra, d_init, lambda_prior, max_delta, steps, lr):
    device = torch.device(args.device)
    spectra = torch.from_numpy(spectra).float().to(device)
    d_init_t = torch.from_numpy(d_init).float().to(device)
    lower = torch.clamp(d_init_t - float(max_delta), min=30.0)
    upper = torch.clamp(d_init_t + float(max_delta), max=70.0)
    raw = init_raw_from_d(d_init_t, lower, upper).detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([raw], lr=lr)
    best_spec = torch.full((d_init.shape[0],), float("inf"), device=device)
    best_d = d_init_t.detach().clone()
    for _ in range(int(steps)):
        opt.zero_grad()
        d = lower + (upper - lower) * torch.sigmoid(raw)
        recon = differentiable_multiangle(args, data, d)
        per_sample_spec = torch.mean((recon - spectra) ** 2, dim=1)
        prior = torch.mean(((d - d_init_t) / 20.0) ** 2, dim=1)
        loss = torch.mean(per_sample_spec + float(lambda_prior) * prior)
        loss.backward()
        opt.step()
        improved = per_sample_spec.detach() < best_spec
        if torch.any(improved):
            best_spec[improved] = per_sample_spec.detach()[improved]
            best_d[improved] = d.detach()[improved]
    return best_d.detach().cpu().numpy().astype(np.float32)


def refine_subset(args, data, idx, d_init, lambda_prior, max_delta, steps, lr):
    refined = np.empty_like(d_init)
    start_time = time.time()
    for start in range(0, len(idx), args.refinement_batch_size):
        end = min(start + args.refinement_batch_size, len(idx))
        refined[start:end] = refine_batch(
            args,
            data,
            data["x"][idx[start:end]],
            d_init[start:end],
            lambda_prior,
            max_delta,
            steps,
            lr,
        )
    return refined, (time.time() - start_time) / max(len(idx), 1)


def phase_c_refinement(args, output_dir, data, best_pred_all, cal_idx, test_idx):
    phase = Path(output_dir) / "phase_c_refinement"
    phase.mkdir(parents=True, exist_ok=True)
    cal_ref_idx = cal_idx[: args.refinement_calibration_samples]
    rows = []
    for lam in parse_csv(args.refinement_lambda_values, float):
        for delta in parse_csv(args.refinement_max_delta_values, float):
            d0 = best_pred_all[cal_ref_idx]
            refined, sec = refine_subset(args, data, cal_ref_idx, d0, lam, delta, args.refinement_steps, args.refinement_lr)
            before = summary_metrics(args, data, "before", d0, cal_ref_idx, spectrum=True)
            after = summary_metrics(args, data, "after", refined, cal_ref_idx, spectrum=True)
            row = {
                "lambda_prior": lam,
                "max_delta_nm": delta,
                "steps": args.refinement_steps,
                "lr": args.refinement_lr,
                "calibration_mae_before": before["mae_nm"],
                "calibration_mae_after": after["mae_nm"],
                "calibration_spectrum_mse_before": before["spectrum_mse"],
                "calibration_spectrum_mse_after": after["spectrum_mse"],
                "seconds_per_sample": sec,
            }
            rows.append(row)
            write_csv(phase / "refinement_hparam_summary.csv", rows)
    min_mae = min(row["calibration_mae_after"] for row in rows)
    candidates = [r for r in rows if r["calibration_mae_after"] <= min_mae + 0.05]
    best = sorted(candidates, key=lambda r: (r["max_delta_nm"], -r["lambda_prior"], r["steps"]))[0]
    for row in rows:
        row["selected_best"] = row is best
    write_csv(phase / "refinement_hparam_summary.csv", rows)

    final_idx = test_idx[: args.refinement_test_samples]
    d0 = best_pred_all[final_idx]
    refined, sec = refine_subset(
        args,
        data,
        final_idx,
        d0,
        best["lambda_prior"],
        best["max_delta_nm"],
        best["steps"],
        args.refinement_lr,
    )
    true = data["y"][final_idx]
    before = summary_metrics(args, data, "before", d0, final_idx, spectrum=True)
    after = summary_metrics(args, data, "after", refined, final_idx, spectrum=True)
    before_err = np.mean(np.abs(d0 - true), axis=1)
    after_err = np.mean(np.abs(refined - true), axis=1)
    before_spec = []
    after_spec = []
    for i in range(len(final_idx)):
        before_spec.append(spectrum_mse_np(args, data, d0[i : i + 1], final_idx[i : i + 1]))
        after_spec.append(spectrum_mse_np(args, data, refined[i : i + 1], final_idx[i : i + 1]))
    before_spec = np.array(before_spec)
    after_spec = np.array(after_spec)
    test_row = {
        "lambda_prior": best["lambda_prior"],
        "max_delta_nm": best["max_delta_nm"],
        "steps": best["steps"],
        "mae_before": before["mae_nm"],
        "mae_after": after["mae_nm"],
        "mae_improvement_nm": before["mae_nm"] - after["mae_nm"],
        "mae_improvement_percent": (before["mae_nm"] - after["mae_nm"]) / before["mae_nm"] * 100.0,
        "corr_before": before["mean_corr"],
        "corr_after": after["mean_corr"],
        "std_ratio_before": before["mean_std_ratio"],
        "std_ratio_after": after["mean_std_ratio"],
        "spectrum_mse_before": before["spectrum_mse"],
        "spectrum_mse_after": after["spectrum_mse"],
        "sio2_mae_before": before["sio2_mae_nm"],
        "sio2_mae_after": after["sio2_mae_nm"],
        "tio2_mae_before": before["tio2_mae_nm"],
        "tio2_mae_after": after["tio2_mae_nm"],
        "improved_sample_fraction": float(np.mean(after_err < before_err)),
        "worse_sample_fraction": float(np.mean(after_err > before_err)),
        "spectrum_better_thickness_worse_fraction": float(np.mean((after_spec < before_spec) & (after_err > before_err))),
        "seconds_per_sample": sec,
    }
    write_csv(phase / "refinement_test_summary.csv", [test_row])
    sample_rows = [
        {
            "sample_index": int(final_idx[i]),
            "mae_before": float(before_err[i]),
            "mae_after": float(after_err[i]),
            "spectrum_mse_before": float(before_spec[i]),
            "spectrum_mse_after": float(after_spec[i]),
            "improved": bool(after_err[i] < before_err[i]),
        }
        for i in range(len(final_idx))
    ]
    write_csv(phase / "refinement_per_sample.csv", sample_rows)
    before_rows = per_layer_rows(true, d0, np.full_like(true, 50.0))
    after_rows = per_layer_rows(true, refined, np.full_like(true, 50.0))
    write_csv(
        phase / "refinement_per_layer_mae.csv",
        [
            {
                "layer_index": before_rows[i]["layer_index"],
                "material": before_rows[i]["material"],
                "mae_before": before_rows[i]["model_mae_nm"],
                "mae_after": after_rows[i]["model_mae_nm"],
            }
            for i in range(len(before_rows))
        ],
    )
    plt.figure(figsize=(5, 4))
    plt.bar(["before", "after"], [before["mae_nm"], after["mae_nm"]], color=["#4c78a8", "#f58518"])
    plt.ylabel("MAE (nm)")
    plt.title("Refinement MAE before/after")
    plt.tight_layout()
    plt.savefig(phase / "refinement_mae_before_after.png", dpi=200)
    plt.close()
    plt.figure(figsize=(9, 4.8))
    plt.plot([r["layer_index"] for r in before_rows], [r["model_mae_nm"] for r in before_rows], marker="o", label="before")
    plt.plot([r["layer_index"] for r in after_rows], [r["model_mae_nm"] for r in after_rows], marker="o", label="after")
    plt.legend()
    plt.xlabel("layer index")
    plt.ylabel("MAE (nm)")
    plt.tight_layout()
    plt.savefig(phase / "refinement_per_layer_mae.png", dpi=200)
    plt.close()
    plt.figure(figsize=(7, 4.5))
    plt.hist(before_err - after_err, bins=40)
    plt.xlabel("MAE improvement (nm)")
    plt.title("Refinement improvement histogram")
    plt.tight_layout()
    plt.savefig(phase / "refinement_improvement_histogram.png", dpi=200)
    plt.close()
    s11.plot_final_selected_scatter(true, refined, phase / "refinement_scatter_before_after.png", "Refined prediction scatter")
    plt.figure(figsize=(7, 4.5))
    plt.plot(data["x"][final_idx[0]], label="measured", linewidth=1)
    plt.plot(differentiable_multiangle(args, data, torch.from_numpy(d0[:1]).float().to(args.device)).detach().cpu().numpy()[0], label="before", linewidth=1)
    plt.plot(differentiable_multiangle(args, data, torch.from_numpy(refined[:1]).float().to(args.device)).detach().cpu().numpy()[0], label="after", linewidth=1)
    plt.legend()
    plt.title("Refinement spectrum before/after")
    plt.tight_layout()
    plt.savefig(phase / "refinement_spectrum_before_after.png", dpi=200)
    plt.close()
    plt.figure(figsize=(5, 4))
    plt.bar(["sec/sample"], [sec])
    plt.title("Refinement runtime")
    plt.tight_layout()
    plt.savefig(phase / "refinement_runtime.png", dpi=200)
    plt.close()
    return test_row


def write_report(args, output_dir, ensemble_rows, tmm_row, refine_row):
    report = Path(output_dir) / "stage12_ensemble_refinement_report.md"
    best_ensemble = min(ensemble_rows, key=lambda r: float(r["mae_nm"]))
    text = f"""# Stage 12 Ensemble and Differentiable-TMM Refinement Report

## Scope

This stage evaluates CNN checkpoint ensembling and local differentiable-TMM refinement for the 20-layer random thickness error task. True thickness is used only for evaluation and hyperparameter selection on the calibration subset, never inside the refinement loss.

## Ensemble

Best final-test ensemble method: {best_ensemble['method']}

MAE: {float(best_ensemble['mae_nm']):.4g} nm

Spectrum MSE: {float(best_ensemble['spectrum_mse']):.4g}

## Differentiable TMM Validation

max_abs_error = {float(tmm_row['max_abs_error']):.4g}

mean_abs_error = {float(tmm_row['mean_abs_error']):.4g}

threshold = 1e-4

## Local Refinement

MAE before = {float(refine_row['mae_before']):.4g} nm

MAE after = {float(refine_row['mae_after']):.4g} nm

Improved sample fraction = {float(refine_row['improved_sample_fraction']):.4g}

Spectrum-better but thickness-worse fraction = {float(refine_row['spectrum_better_thickness_worse_fraction']):.4g}

## Interpretation

Spectrum MSE and true thickness MAE are reported separately. A lower spectrum MSE must not be interpreted as guaranteed thickness improvement. If refinement improves spectra but worsens thickness for a nontrivial fraction of samples, the bottleneck is likely residual non-uniqueness rather than only random training variance.
"""
    report.write_text(text, encoding="utf-8")
    return report


def dry_run(args):
    checkpoints = find_cnn_best_checkpoints(args.stage11_results_dir, beta=1e-4)
    print("Stage 12 dry run")
    print("checkpoints:")
    for ckpt in checkpoints:
        print(f"  seed={ckpt['seed']}: {ckpt['model_path']}")
    print(f"external dataset: seed={args.external_dataset_seed}, samples={args.external_num_samples}, calibration={args.calibration_size}, final_test={args.external_num_samples - args.calibration_size}")
    print("ensemble methods: cnn_seed0, cnn_seed1, cnn_seed2, ensemble_mean, ensemble_median, ensemble_weighted")
    print("TMM validation: 100 random 20-layer stacks, 11 channels, threshold max_abs_error < 1e-4")
    combos = len(parse_csv(args.refinement_lambda_values, float)) * len(parse_csv(args.refinement_max_delta_values, float))
    print(f"refinement hparam combos: {combos}")
    print(f"refinement calibration samples: {args.refinement_calibration_samples}")
    print(f"refinement final test samples: {args.refinement_test_samples}")


def run(args):
    output_dir = Path(args.results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoints = find_cnn_best_checkpoints(args.stage11_results_dir, beta=1e-4)
    manifest = {
        "script_name": "stage12_ensemble_refinement.py",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "stage11_results_dir": args.stage11_results_dir,
        "checkpoint_paths": [str(c["model_path"]) for c in checkpoints],
        "checkpoint_seeds": [c["seed"] for c in checkpoints],
        "beta": 1e-4,
        "dataset_seed": args.external_dataset_seed,
        "calibration_size": args.calibration_size,
        "final_test_size": args.external_num_samples - args.calibration_size,
        "num_channels": 11,
        "input_dim": 5632,
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    data = generate_external_dataset(args, output_dir)
    best_rule, best_pred, cal_idx, test_idx, ensemble_rows = phase_a_ensemble(args, output_dir, data, checkpoints)
    tmm_row = phase_b_tmm_validation(args, output_dir, data)
    refine_row = phase_c_refinement(args, output_dir, data, best_pred, cal_idx, test_idx)
    manifest["tmm_validation"] = tmm_row
    manifest["refinement_hparams"] = {
        "lambda_prior": refine_row["lambda_prior"],
        "max_delta_nm": refine_row["max_delta_nm"],
        "steps": refine_row["steps"],
        "lr": args.refinement_lr,
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    report = write_report(args, output_dir, ensemble_rows, tmm_row, refine_row)
    print(f"Stage 12 report written: {report}")
    return output_dir


def main():
    parser = argparse.ArgumentParser(description="Stage 12 ensemble and differentiable TMM refinement.")
    parser.add_argument("--run-stage12-ensemble-refinement", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--results-dir", type=str, default="results/stage12_ensemble_refinement_20layers_30_70_sp")
    parser.add_argument("--stage11-results-dir", type=str, default="results/stage11_20layer_main_suite_30_70_sp")
    parser.add_argument("--material-dir", type=str, default="materials")
    parser.add_argument("--external-num-samples", type=int, default=20000)
    parser.add_argument("--external-dataset-seed", type=int, default=2026)
    parser.add_argument("--calibration-size", type=int, default=5000)
    parser.add_argument("--num-points", type=int, default=512)
    parser.add_argument("--sim-batch-size", type=int, default=256)
    parser.add_argument("--refinement-calibration-samples", type=int, default=500)
    parser.add_argument("--refinement-test-samples", type=int, default=2000)
    parser.add_argument("--refinement-lambda-values", type=str, default="1e-4,3e-4,1e-3,3e-3")
    parser.add_argument("--refinement-max-delta-values", type=str, default="2,4,6")
    parser.add_argument("--refinement-steps", type=int, default=100)
    parser.add_argument("--refinement-lr", type=float, default=0.02)
    parser.add_argument("--refinement-batch-size", type=int, default=64)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.dry_run:
        dry_run(args)
        return
    if not args.run_stage12_ensemble_refinement:
        parser.error("Use --run-stage12-ensemble-refinement or --dry-run.")
    run(args)


if __name__ == "__main__":
    main()
