"""Stage 11: 20-layer random thickness error main experiment suite.

This script is an orchestration entrypoint. It reuses Stage 8/9 utilities for
material loading, multi-angle spectra, CNN/LSTM inverse models, forward
surrogate training, hybrid tandem training, evaluation, and plotting.
"""

import argparse
import csv
import gc
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import stage8_random_multilayer_experiments as s8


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
        for key in row.keys():
            if key not in fields:
                fields.append(key)
    s8.write_csv(path, rows, fields)


def mean_std(values):
    vals = np.asarray([float(v) for v in values], dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return np.nan, np.nan
    return float(np.mean(vals)), float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0


def beta_tag(beta):
    return s8.alpha_tag(float(beta))


def make_stage8_args(args, seed, model_type, beta, output_dir):
    return argparse.Namespace(
        results_dir=str(output_dir),
        material_dir=args.material_dir,
        model_type=model_type,
        training_mode="hybrid_tandem",
        input_mode="multi_angle_sp",
        angles="0,15,30,45,60,75",
        num_periods=10,
        num_samples=args.num_samples,
        num_points=args.num_points,
        wavelength_min=args.wavelength_min,
        wavelength_max=args.wavelength_max,
        thickness_min=30.0,
        thickness_max=70.0,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        alpha=1e-3,
        warmup_epochs=20,
        tandem_beta=float(beta),
        device=args.device,
        seed=int(seed),
        sim_batch_size=args.sim_batch_size,
        retrain=args.stage11_force_retrain,
        structure_hidden_size=args.stage11_hidden_size,
        structure_num_lstm_layers=args.stage11_num_lstm_layers,
        structure_dropout=args.stage11_dropout,
        task_description="20-layer random thickness error inversion main suite",
        num_channels=None,
        num_parameters=None,
        train_time_seconds=None,
    )


def eval_data_for_split(data, split_name):
    eval_data = dict(data)
    split_x, split_y = data[split_name]
    eval_data["test"] = (split_x, split_y)
    if "multiangle_channels" in data:
        eval_data["test_multiangle_spectra"] = split_x.reshape(
            split_x.shape[0], len(data["multiangle_channels"]), data["wavelength"].numel()
        )
    return eval_data


def subset_eval_data(eval_data, num_samples=1):
    small = dict(eval_data)
    spectra, thickness = eval_data["test"]
    small["test"] = (spectra[:num_samples], thickness[:num_samples])
    if "test_multiangle_spectra" in eval_data:
        small["test_multiangle_spectra"] = eval_data["test_multiangle_spectra"][:num_samples]
    return small


def chunked_multiangle_spectrum_mse(stage_args, data, thickness, split_name, collect_recon=0):
    split_x, _ = data[split_name]
    target = split_x.reshape(split_x.shape[0], len(data["multiangle_channels"]), data["wavelength"].numel())
    chunk = max(1, int(stage_args.sim_batch_size))
    device = s8.torch.device(stage_args.device)
    total_sq = 0.0
    total_count = 0
    recon_chunks = []
    remaining = int(collect_recon)
    for start in range(0, thickness.shape[0], chunk):
        end = min(start + chunk, thickness.shape[0])
        _, recon = s8.simulate_multiangle_reflectance(
            data["wavelength"],
            thickness[start:end].astype(np.float32),
            data["n_list"],
            data["multiangle_channels"],
            stage_args.sim_batch_size,
            device,
        )
        diff = recon.astype(np.float64) - target[start:end].astype(np.float64)
        total_sq += float(np.sum(diff * diff))
        total_count += int(diff.size)
        if remaining > 0:
            take = min(remaining, recon.shape[0])
            recon_chunks.append(recon[:take].reshape(take, -1).astype(np.float32))
            remaining -= take
    mse = total_sq / max(total_count, 1)
    if recon_chunks:
        recon_flat = np.concatenate(recon_chunks, axis=0)
    else:
        recon_flat = np.empty((0, data["input_dim"]), dtype=np.float32)
    return mse, recon_flat


def evaluate_predictions_chunked(stage_args, data, pred, split_name, model_name, collect_recon=0):
    _, true = data[split_name]
    mse, recon_flat = chunked_multiangle_spectrum_mse(stage_args, data, pred, split_name, collect_recon)
    return {
        "model": model_name,
        "true": true,
        "pred": pred,
        "thickness_mae_nm": float(np.mean(np.abs(pred - true))),
        "spectrum_mse": mse,
        "R_mse": mse,
        "T_mse": mse,
        "R_recon": recon_flat,
        "T_recon": recon_flat,
    }


def evaluate_baseline_chunked(stage_args, data, split_name, collect_recon=0):
    _, true = data[split_name]
    midpoint = 0.5 * (stage_args.thickness_min + stage_args.thickness_max)
    pred = np.full_like(true, midpoint, dtype=np.float32)
    return evaluate_predictions_chunked(stage_args, data, pred, split_name, "midpoint_baseline", collect_recon)


def evaluate_checkpoint(stage_args, data, model_path, split_name):
    eval_data = eval_data_for_split(data, split_name)
    baseline = evaluate_baseline_chunked(stage_args, data, split_name, collect_recon=0)
    pred = s8.predict_model(stage_args, eval_data, model_path)
    collect = 1 if split_name == "test" else 0
    model_metrics = evaluate_predictions_chunked(stage_args, data, pred, split_name, "Hybrid-TNN", collect_recon=collect)
    layer_rows = s8.per_layer_rows(stage_args, eval_data, baseline, model_metrics, model_metrics)
    summary = s8.tandem_summary_row(stage_args, eval_data, baseline, model_metrics, layer_rows, np.nan, np.nan)
    summary["split"] = split_name
    return summary, layer_rows, baseline, model_metrics, eval_data


def compact_row(summary, layer_csv, config_name, seed, model_type, beta, extra=None):
    material = s8.material_stats_from_per_layer(layer_csv)
    mean_corr = float(summary["model_mean_corr"])
    mean_std_ratio = float(summary["model_mean_pred_std_ratio"])
    row = {
        "config_name": config_name,
        "model_type": model_type,
        "beta": float(beta),
        "seed": int(seed),
        "total_layers": int(summary["num_layers"]),
        "num_periods": int(summary["num_periods"]),
        "input_mode": summary["input_mode"],
        "angle_set": summary.get("angles", "0,15,30,45,60,75"),
        "num_angles": 6,
        "num_channels": summary.get("num_channels", ""),
        "num_samples": summary["num_samples"],
        "num_points": summary["num_points"],
        "thickness_min": summary["thickness_min"],
        "thickness_max": summary["thickness_max"],
        "baseline_mae_nm": summary["baseline_thickness_mae_nm"],
        "mae_nm": summary["model_thickness_mae_nm"],
        "relative_to_baseline": summary["model_relative_to_baseline"],
        "mean_corr": mean_corr,
        "mean_std_ratio": mean_std_ratio,
        "spectrum_mse": summary["model_spectrum_mse"],
        "sio2_mae_nm": material.get("sio2_mae_nm", np.nan),
        "tio2_mae_nm": material.get("tio2_mae_nm", np.nan),
        "sio2_corr": material.get("sio2_corr", np.nan),
        "tio2_corr": material.get("tio2_corr", np.nan),
        "sio2_std_ratio": material.get("sio2_std_ratio", np.nan),
        "tio2_std_ratio": material.get("tio2_std_ratio", np.nan),
        "train_time_seconds": summary.get("train_time_seconds", np.nan),
        "num_parameters": summary.get("num_parameters", np.nan),
        "model_collapsed": bool(mean_corr < 0.3 or mean_std_ratio < 0.3),
    }
    if extra:
        row.update(extra)
    return row


def train_or_load_combo(args, data, forward_path, seed, model_type, beta, config_name, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.csv"
    if args.stage11_resume and not args.stage11_force_retrain and summary_path.exists():
        rows = read_csv(summary_path)
        if rows:
            print(f"resume hit: {output_dir}")
            return rows[0], output_dir / "model.pt"

    stage_args = make_stage8_args(args, seed, model_type, beta, output_dir)
    stage_args.num_channels = data["num_channels"]
    model = s8.make_model(stage_args, data)
    num_parameters = s8.count_trainable_parameters(model)
    del model
    stage_args.num_parameters = num_parameters
    s8.save_manifest(stage_args, output_dir, training_mode="hybrid_tandem", k_events=s8.get_k_clamp_events())

    model_path = output_dir / "model.pt"
    start = time.time()
    s8.train_tandem_inverse(
        stage_args,
        data,
        model_path,
        forward_path,
        int(seed) + 2211 + abs(hash(config_name)) % 100000,
        output_dir,
    )
    train_time = time.time() - start
    stage_args.train_time_seconds = train_time
    s8.save_manifest(stage_args, output_dir, training_mode="hybrid_tandem", k_events=s8.get_k_clamp_events())

    val_summary, _, _, _, _ = evaluate_checkpoint(stage_args, data, model_path, "val")
    test_summary, layer_rows, _, model_metrics, test_data = evaluate_checkpoint(stage_args, data, model_path, "test")
    test_summary.update(
        {
            "config_name": config_name,
            "seed": int(seed),
            "val_mae_nm": val_summary["model_thickness_mae_nm"],
            "val_corr": val_summary["model_mean_corr"],
            "val_std_ratio": val_summary["model_mean_pred_std_ratio"],
            "val_spectrum_mse": val_summary["model_spectrum_mse"],
            "train_time_seconds": train_time,
            "num_parameters": num_parameters,
            "dataset_seed": int(seed),
            "model_initialization_seed": int(seed) + 2211 + abs(hash(config_name)) % 100000,
            "selection_split": "validation",
            "validation_metric": args.stage11_selection_metric,
            "test_metric": "mae_nm",
        }
    )
    write_csv(summary_path, [test_summary], list(test_summary.keys()))
    write_csv(output_dir / "per_layer_mae.csv", layer_rows, list(layer_rows[0].keys()))
    s8.plot_per_layer_mae(layer_rows, output_dir / "per_layer_mae.png")
    s8.plot_selected_layers_scatter(test_data, model_metrics, output_dir / "selected_layers_scatter.png")
    baseline = evaluate_baseline_chunked(stage_args, data, "test", collect_recon=0)
    s8.plot_thickness_distribution(baseline, model_metrics, model_metrics, output_dir / "thickness_distribution.png")
    s8.plot_multiangle_example_reconstruction(subset_eval_data(test_data, 1), model_metrics, output_dir / "example_reconstruction.png")
    loss_png = output_dir / "tandem_inverse_loss.png"
    if loss_png.exists():
        shutil.copy2(loss_png, output_dir / "training_curve.png")
    return test_summary, model_path


def generate_stage11_multiangle_dataset(args):
    """Memory-conscious Stage 11 dataset generation.

    Stage 8's generic multi-angle generator materializes the full
    (num_samples, num_channels, num_points) spectra array before reshaping.
    For 100k samples and 11 channels this creates a multi-GB temporary array.
    Here we simulate spectra by chunks and write directly into train/val/test
    arrays, preserving the same task definition and split policy.
    """
    s8.set_seed(args.seed + args.num_periods)
    device = s8.torch.device(args.device)
    layer_materials = s8.build_layer_materials(args.num_periods)
    wavelength = s8.make_wavelength(args, device)
    n_list = s8.load_n_list(layer_materials, wavelength, args.material_dir, device)
    rng = np.random.default_rng(args.seed + args.num_periods)
    num_layers = 2 * args.num_periods
    thickness = rng.uniform(args.thickness_min, args.thickness_max, size=(args.num_samples, num_layers)).astype(np.float32)
    channels = s8.make_multiangle_channels(args.input_mode, s8.parse_float_csv(args.angles))
    input_dim = len(channels) * args.num_points

    all_idx = np.arange(args.num_samples)
    train_idx, temp_idx = s8.train_test_split(all_idx, test_size=0.3, random_state=args.seed)
    val_idx, test_idx = s8.train_test_split(temp_idx, test_size=0.5, random_state=args.seed)

    train_x = np.empty((len(train_idx), input_dim), dtype=np.float32)
    val_x = np.empty((len(val_idx), input_dim), dtype=np.float32)
    test_x = np.empty((len(test_idx), input_dim), dtype=np.float32)
    split_id = np.empty(args.num_samples, dtype=np.int8)
    split_pos = np.empty(args.num_samples, dtype=np.int32)
    split_id[train_idx] = 0
    split_pos[train_idx] = np.arange(len(train_idx), dtype=np.int32)
    split_id[val_idx] = 1
    split_pos[val_idx] = np.arange(len(val_idx), dtype=np.int32)
    split_id[test_idx] = 2
    split_pos[test_idx] = np.arange(len(test_idx), dtype=np.int32)

    sim_chunk = max(1, int(args.sim_batch_size))
    for start in range(0, args.num_samples, sim_chunk):
        end = min(start + sim_chunk, args.num_samples)
        chunk_idx = np.arange(start, end)
        chunk_inputs, _ = s8.simulate_multiangle_reflectance(
            wavelength,
            thickness[start:end],
            n_list,
            channels,
            args.sim_batch_size,
            device,
        )
        local_split = split_id[chunk_idx]
        local_pos = split_pos[chunk_idx]
        mask = local_split == 0
        if np.any(mask):
            train_x[local_pos[mask]] = chunk_inputs[mask]
        mask = local_split == 1
        if np.any(mask):
            val_x[local_pos[mask]] = chunk_inputs[mask]
        mask = local_split == 2
        if np.any(mask):
            test_x[local_pos[mask]] = chunk_inputs[mask]

    train_y = thickness[train_idx].copy()
    val_y = thickness[val_idx].copy()
    test_y = thickness[test_idx].copy()
    del thickness
    gc.collect()

    return {
        "num_periods": args.num_periods,
        "num_layers": num_layers,
        "input_mode": args.input_mode,
        "input_dim": input_dim,
        "num_channels": len(channels),
        "multiangle_channels": channels,
        "multiangle_channel_labels": [s8.multiangle_channel_label(channel) for channel in channels],
        "layer_materials": layer_materials,
        "wavelength": wavelength,
        "n_list": n_list,
        "train": (train_x, train_y),
        "val": (val_x, val_y),
        "test": (test_x, test_y),
        "test_multiangle_spectra": test_x.reshape(test_x.shape[0], len(channels), args.num_points),
    }


def data_and_forward_for_seed(args, seed, phase_dir):
    stage_args = make_stage8_args(args, seed, "cnn", 0.0, phase_dir)
    data = generate_stage11_multiangle_dataset(stage_args)
    stage_args.num_channels = data["num_channels"]
    forward_dir = Path(args.results_dir) / "checkpoints"
    forward_dir.mkdir(parents=True, exist_ok=True)
    forward_path = forward_dir / f"forward_seed_{seed}.pt"
    if args.stage11_resume and not args.stage11_force_retrain and forward_path.exists():
        print(f"forward checkpoint reused: {forward_path}")
    else:
        s8.train_forward_surrogate(stage_args, data, forward_path, int(seed) + 211, phase_dir)
    return data, forward_path


def select_cnn_beta(args, output_dir):
    rows = read_csv(args.stage11_cnn_beta_summary)
    selected_from_test = False
    warning = ""
    if rows:
        metric = None
        for candidate in ["val_mae_nm", "validation_mae", "mae_nm"]:
            if candidate in rows[0]:
                metric = candidate
                break
        beta_field = None
        for candidate in ["beta", "tandem_beta", "weight", "weight_value"]:
            if candidate in rows[0]:
                beta_field = candidate
                break
        if metric and beta_field:
            selected_from_test = metric == "mae_nm"
            best = min(rows, key=lambda row: float(row[metric]))
            beta = float(best[beta_field])
            out = {
                "cnn_best_beta": beta,
                "metric_field": metric,
                "beta_field": beta_field,
                "cnn_beta_selected_from_test": selected_from_test,
                "warning": "historical summary used test MAE" if selected_from_test else "",
            }
            write_csv(Path(output_dir) / "phase_a_cnn_beta" / "cnn_beta_selection.csv", [out], list(out.keys()))
            return beta, selected_from_test
        warning = "summary found but expected beta/metric fields were missing"
    else:
        warning = f"summary not found or empty: {args.stage11_cnn_beta_summary}"
    print(f"WARNING: {warning}; using default CNN beta={args.stage11_cnn_default_beta:g}")
    out = {
        "cnn_best_beta": args.stage11_cnn_default_beta,
        "metric_field": "",
        "beta_field": "",
        "cnn_beta_selected_from_test": False,
        "warning": warning,
    }
    write_csv(Path(output_dir) / "phase_a_cnn_beta" / "cnn_beta_selection.csv", [out], list(out.keys()))
    return float(args.stage11_cnn_default_beta), False


def phase_b_lstm_beta_selection(args, output_dir):
    phase_dir = Path(output_dir) / "phase_b_lstm_beta_selection"
    data, forward_path = data_and_forward_for_seed(args, args.stage11_selection_seed, phase_dir)
    rows = []
    for beta in parse_csv(args.stage11_lstm_beta_values, float):
        combo_dir = phase_dir / f"lstm_beta_{beta_tag(beta)}"
        summary, _ = train_or_load_combo(args, data, forward_path, args.stage11_selection_seed, "lstm", beta, f"lstm_beta_{beta:g}", combo_dir)
        row = {
            "beta": beta,
            "selection_seed": args.stage11_selection_seed,
            "val_mae_nm": summary["val_mae_nm"],
            "val_corr": summary["val_corr"],
            "val_std_ratio": summary["val_std_ratio"],
            "val_spectrum_mse": summary["val_spectrum_mse"],
            "test_mae_nm": summary["model_thickness_mae_nm"],
            "test_corr": summary["model_mean_corr"],
            "test_std_ratio": summary["model_mean_pred_std_ratio"],
            "test_spectrum_mse": summary["model_spectrum_mse"],
            "train_time_seconds": summary["train_time_seconds"],
            "num_parameters": summary["num_parameters"],
            "selected_best": False,
        }
        rows.append(row)
    best = min(rows, key=lambda row: float(row["val_mae_nm"]))
    for row in rows:
        row["selected_best"] = row["beta"] == best["beta"]
    write_csv(phase_dir / "lstm_beta_selection_summary.csv", rows, list(rows[0].keys()))
    plot_simple_bar(rows, "beta", "val_mae_nm", phase_dir / "lstm_beta_selection_val_mae.png", "20 layers, LSTM beta selection, validation-based selection", mark_min=True)
    plot_simple_bar(rows, "beta", "val_corr", phase_dir / "lstm_beta_selection_val_corr.png", "20 layers, LSTM beta selection, validation corr", mark_max=True)
    plot_simple_bar(rows, "beta", "val_spectrum_mse", phase_dir / "lstm_beta_selection_val_spectrum_mse.png", "20 layers, LSTM beta selection, validation spectrum MSE", mark_min=True)
    plot_simple_bar(rows, "beta", "test_mae_nm", phase_dir / "lstm_beta_selection_test_mae_reference.png", "20 layers, LSTM beta selection, test MAE reference", mark_min=True)
    return float(best["beta"]), rows


def plot_simple_bar(rows, label_field, value_field, output_path, title, mark_min=False, mark_max=False):
    labels = [f"{row[label_field]:g}" if isinstance(row[label_field], (float, int)) else str(row[label_field]) for row in rows]
    vals = [float(row[value_field]) for row in rows]
    x = np.arange(len(rows))
    plt.figure(figsize=(max(7, len(rows) * 1.1), 4.5))
    bars = plt.bar(x, vals, color="#4c78a8")
    if mark_min and vals:
        idx = int(np.nanargmin(vals))
        bars[idx].set_color("#f58518")
    if mark_max and vals:
        idx = int(np.nanargmax(vals))
        bars[idx].set_color("#54a24b")
    plt.xticks(x, labels)
    plt.ylabel(value_field)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def aggregate(rows, group_field="config_name"):
    out = []
    for name in sorted({row[group_field] for row in rows}):
        selected = [row for row in rows if row[group_field] == name]

        def ms(field):
            return mean_std([row[field] for row in selected])

        mae_mean, mae_std = ms("mae_nm")
        rel_mean, rel_std = ms("relative_to_baseline")
        corr_mean, corr_std = ms("mean_corr")
        std_mean, std_std = ms("mean_std_ratio")
        spec_mean, spec_std = ms("spectrum_mse")
        sio2_mean, sio2_std = ms("sio2_mae_nm")
        tio2_mean, tio2_std = ms("tio2_mae_nm")
        time_mean, time_std = ms("train_time_seconds")
        out.append(
            {
                "config_name": name,
                "model_type": selected[0]["model_type"],
                "beta": selected[0]["beta"],
                "num_seeds": len(selected),
                "mae_mean": mae_mean,
                "mae_std": mae_std,
                "relative_mean": rel_mean,
                "relative_std": rel_std,
                "corr_mean": corr_mean,
                "corr_std": corr_std,
                "std_ratio_mean": std_mean,
                "std_ratio_std": std_std,
                "spectrum_mse_mean": spec_mean,
                "spectrum_mse_std": spec_std,
                "sio2_mae_mean": sio2_mean,
                "sio2_mae_std": sio2_std,
                "tio2_mae_mean": tio2_mean,
                "tio2_mae_std": tio2_std,
                "train_time_mean": time_mean,
                "train_time_std": time_std,
                "num_parameters": selected[0]["num_parameters"],
            }
        )
    return out


def paired_comparisons(rows):
    comparisons = [
        ("cnn_physics_ablation", "cnn_beta0", "cnn_best"),
        ("lstm_physics_ablation", "lstm_beta0", "lstm_best"),
        ("architecture_best", "cnn_best", "lstm_best"),
    ]
    out = []
    for name, config_a, config_b in comparisons:
        seed_rows = []
        for seed in sorted({int(row["seed"]) for row in rows}):
            a = [row for row in rows if row["config_name"] == config_a and int(row["seed"]) == seed]
            b = [row for row in rows if row["config_name"] == config_b and int(row["seed"]) == seed]
            if not a or not b:
                continue
            a, b = a[0], b[0]
            diff = float(a["mae_nm"]) - float(b["mae_nm"])
            seed_rows.append(
                {
                    "comparison_name": name,
                    "seed": seed,
                    "config_a": config_a,
                    "config_b": config_b,
                    "mae_difference_nm": diff,
                    "mae_improvement_percent": diff / float(a["mae_nm"]) * 100.0,
                    "corr_difference": float(b["mean_corr"]) - float(a["mean_corr"]),
                    "spectrum_mse_difference": float(a["spectrum_mse"]) - float(b["spectrum_mse"]),
                }
            )
        out.extend(seed_rows)
        if seed_rows:
            wins = [row for row in seed_rows if row["mae_difference_nm"] > 0]
            out.append(
                {
                    "comparison_name": name,
                    "seed": "aggregate",
                    "config_a": config_a,
                    "config_b": config_b,
                    "mae_difference_nm": mean_std([row["mae_difference_nm"] for row in seed_rows])[0],
                    "mae_improvement_percent": mean_std([row["mae_improvement_percent"] for row in seed_rows])[0],
                    "corr_difference": mean_std([row["corr_difference"] for row in seed_rows])[0],
                    "spectrum_mse_difference": mean_std([row["spectrum_mse_difference"] for row in seed_rows])[0],
                    "win_count": len(wins),
                    "win_rate": len(wins) / len(seed_rows),
                    "mean_mae_improvement_nm": mean_std([row["mae_difference_nm"] for row in seed_rows])[0],
                    "mean_mae_improvement_percent": mean_std([row["mae_improvement_percent"] for row in seed_rows])[0],
                }
            )
    return out


def phase_c_core_benchmark(args, output_dir, cnn_beta, lstm_beta):
    phase_dir = Path(output_dir) / "phase_c_core_benchmark"
    configs = [
        ("cnn_beta0", "cnn", 0.0),
        ("cnn_best", "cnn", cnn_beta),
        ("lstm_beta0", "lstm", 0.0),
        ("lstm_best", "lstm", lstm_beta),
    ]
    rows = []
    run_dirs = {}
    total = len(configs) * len(parse_csv(args.stage11_evaluation_seeds, int))
    done = 0
    for seed in parse_csv(args.stage11_evaluation_seeds, int):
        data, forward_path = data_and_forward_for_seed(args, seed, phase_dir / f"evaluation_seed_{seed}")
        for config_name, model_type, beta in configs:
            done += 1
            print(f"Phase C {done}/{total}: config={config_name}, model={model_type}, beta={beta:g}, seed={seed}")
            combo_dir = phase_dir / f"core_{config_name}_seed{seed}"
            summary, _ = train_or_load_combo(args, data, forward_path, seed, model_type, beta, config_name, combo_dir)
            row = compact_row(summary, combo_dir / "per_layer_mae.csv", config_name, seed, model_type, beta)
            rows.append(row)
            run_dirs[(config_name, seed)] = combo_dir
        del data
        gc.collect()
        if s8.torch.cuda.is_available():
            s8.torch.cuda.empty_cache()
    write_csv(phase_dir / "core_benchmark_summary.csv", rows, list(rows[0].keys()))
    agg = aggregate(rows)
    write_csv(phase_dir / "core_benchmark_aggregate.csv", agg, list(agg[0].keys()))
    paired = paired_comparisons(rows)
    if paired:
        write_csv(phase_dir / "core_benchmark_paired_comparison.csv", paired, list(paired[0].keys()))
    else:
        print("WARNING: no paired comparisons could be rebuilt; missing one or more comparison configs.")
    plot_core_benchmark(phase_dir, rows, agg)
    best_config = min(agg, key=lambda row: float(row["mae_mean"]))
    best_rows = [row for row in rows if row["config_name"] == best_config["config_name"]]
    best_run = min(best_rows, key=lambda row: float(row["mae_nm"]))
    best_dir = run_dirs[(best_run["config_name"], int(best_run["seed"]))]
    copy_best_run(best_dir, Path(output_dir) / "best_run")
    return rows, agg, paired, best_config


def plot_core_benchmark(phase_dir, rows, agg):
    def bar(field, err, filename, title, ylabel, mark_min=False, mark_max=False):
        labels = [row["config_name"] for row in agg]
        x = np.arange(len(agg))
        vals = [float(row[field]) for row in agg]
        yerr = [float(row[err]) for row in agg]
        plt.figure(figsize=(max(8, len(agg) * 1.1), 4.8))
        bars = plt.bar(x, vals, yerr=yerr, capsize=5, color="#4c78a8")
        if mark_min:
            bars[int(np.nanargmin(vals))].set_color("#f58518")
        if mark_max:
            bars[int(np.nanargmax(vals))].set_color("#54a24b")
        plt.xticks(x, labels, rotation=20)
        plt.ylabel(ylabel)
        plt.title(title)
        plt.tight_layout()
        plt.savefig(Path(phase_dir) / filename, dpi=200)
        plt.close()

    title = "20 layers, random thickness error, multi_angle_sp, validation-selected beta"
    bar("mae_mean", "mae_std", "core_benchmark_mae_mean_std.png", title + "\nMAE mean ± std", "MAE (nm)", mark_min=True)
    bar("relative_mean", "relative_std", "core_benchmark_relative_mean_std.png", title + "\nRelative MAE", "relative")
    bar("corr_mean", "corr_std", "core_benchmark_corr_mean_std.png", title + "\nCorrelation", "corr", mark_max=True)
    bar("std_ratio_mean", "std_ratio_std", "core_benchmark_std_ratio_mean_std.png", title + "\nStd ratio", "std ratio", mark_max=True)
    bar("spectrum_mse_mean", "spectrum_mse_std", "core_benchmark_spectrum_mse_mean_std.png", title + "\nSpectrum MSE", "MSE", mark_min=True)
    bar("train_time_mean", "train_time_std", "core_benchmark_train_time.png", title + "\nTrain time", "seconds")
    # aliases requested by the prompt
    shutil.copy2(Path(phase_dir) / "core_benchmark_mae_mean_std.png", Path(phase_dir) / "physics_loss_ablation_mae.png")
    shutil.copy2(Path(phase_dir) / "core_benchmark_mae_mean_std.png", Path(phase_dir) / "architecture_comparison_mae.png")
    shutil.copy2(Path(phase_dir) / "core_benchmark_corr_mean_std.png", Path(phase_dir) / "architecture_comparison_corr.png")
    shutil.copy2(Path(phase_dir) / "core_benchmark_mae_mean_std.png", Path(phase_dir) / "final_method_summary.png")
    labels = [row["config_name"] for row in agg]
    x = np.arange(len(agg))
    plt.figure(figsize=(max(8, len(agg) * 1.1), 4.8))
    width = 0.38
    plt.bar(x - width / 2, [row["sio2_mae_mean"] for row in agg], width, yerr=[row["sio2_mae_std"] for row in agg], capsize=5, label="SiO2")
    plt.bar(x + width / 2, [row["tio2_mae_mean"] for row in agg], width, yerr=[row["tio2_mae_std"] for row in agg], capsize=5, label="TiO2")
    plt.xticks(x, labels, rotation=20)
    plt.ylabel("MAE (nm)")
    plt.title(title + "\nMaterial MAE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(Path(phase_dir) / "core_benchmark_material_mae_mean_std.png", dpi=200)
    plt.close()
    seeds = sorted({int(row["seed"]) for row in rows})
    plt.figure(figsize=(7.5, 4.8))
    for config in sorted({row["config_name"] for row in rows}):
        vals = []
        for seed in seeds:
            match = [row for row in rows if row["config_name"] == config and int(row["seed"]) == seed]
            vals.append(match[0]["mae_nm"] if match else np.nan)
        plt.plot(seeds, vals, marker="o", label=config)
    plt.xlabel("seed")
    plt.ylabel("MAE (nm)")
    plt.title(title + "\nPer-seed MAE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(Path(phase_dir) / "core_benchmark_per_seed_mae.png", dpi=200)
    plt.close()


def copy_best_run(src_dir, dst_dir):
    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)
    mapping = {
        "summary.csv": "best_run_summary.csv",
        "manifest.json": "best_run_manifest.json",
        "thickness_distribution.png": "thickness_distribution.png",
        "per_layer_mae.png": "per_layer_mae.png",
        "selected_layers_scatter.png": "selected_layers_scatter.png",
        "example_reconstruction.png": "example_reconstruction.png",
        "training_curve.png": "training_curve.png",
    }
    for src_name, dst_name in mapping.items():
        src = Path(src_dir) / src_name
        if src.exists():
            shutil.copy2(src, dst / dst_name)


def evaluate_noisy_checkpoint(args, data, seed, model_path, model_type, beta, config_name, noise_level):
    stage_args = make_stage8_args(args, seed, model_type, beta, Path(args.results_dir))
    stage_args.num_channels = data["num_channels"]
    noisy = s8.noisy_multiangle_test_data(data, noise_level, seed=seed + int(noise_level * 1_000_000) + 999)
    summary, layer_rows, _, _, _ = evaluate_checkpoint(stage_args, noisy, model_path, "test")
    tmp_dir = Path(args.results_dir) / "_tmp_noise"
    tmp_dir.mkdir(exist_ok=True)
    layer_csv = tmp_dir / f"{config_name}_{seed}_{noise_level}.csv"
    write_csv(layer_csv, layer_rows, list(layer_rows[0].keys()))
    return compact_row(summary, layer_csv, config_name, seed, model_type, beta, {"noise_level": noise_level})


def phase_d_noise(args, output_dir, core_rows, core_agg):
    phase_dir = Path(output_dir) / "phase_d_noise_robustness"
    phase_dir.mkdir(parents=True, exist_ok=True)
    configs = {row["config_name"]: row for row in core_agg}
    selected_configs = ["cnn_beta0", "cnn_best", "lstm_beta0", "lstm_best"]
    rows = []
    for seed in parse_csv(args.stage11_evaluation_seeds, int):
        data, _ = data_and_forward_for_seed(args, seed, phase_dir / f"evaluation_seed_{seed}")
        for config_name in selected_configs:
            model_row = configs[config_name]
            model_type = model_row["model_type"]
            beta = float(model_row["beta"])
            model_path = Path(output_dir) / "phase_c_core_benchmark" / f"core_{config_name}_seed{seed}" / "model.pt"
            if not model_path.exists():
                print(f"WARNING: missing checkpoint for noise rebuild, skipped: {model_path}")
                continue
            for noise in parse_csv(args.stage11_noise_levels, float):
                rows.append(evaluate_noisy_checkpoint(args, data, seed, model_path, model_type, beta, config_name, noise))
        del data
        gc.collect()
        if s8.torch.cuda.is_available():
            s8.torch.cuda.empty_cache()
    if not rows:
        print("WARNING: no noise robustness rows were rebuilt.")
        return [], []
    write_csv(phase_dir / "noise_robustness_summary.csv", rows, list(rows[0].keys()))
    agg = []
    for config in selected_configs:
        for noise in parse_csv(args.stage11_noise_levels, float):
            subset = [row for row in rows if row["config_name"] == config and float(row["noise_level"]) == noise]
            mae_mean, mae_std = mean_std([row["mae_nm"] for row in subset])
            rel_mean, rel_std = mean_std([row["relative_to_baseline"] for row in subset])
            corr_mean, corr_std = mean_std([row["mean_corr"] for row in subset])
            std_mean, std_std = mean_std([row["mean_std_ratio"] for row in subset])
            spec_mean, spec_std = mean_std([row["spectrum_mse"] for row in subset])
            agg.append(
                {
                    "config_name": config,
                    "noise_level": noise,
                    "mae_mean": mae_mean,
                    "mae_std": mae_std,
                    "relative_mean": rel_mean,
                    "relative_std": rel_std,
                    "corr_mean": corr_mean,
                    "corr_std": corr_std,
                    "std_ratio_mean": std_mean,
                    "std_ratio_std": std_std,
                    "spectrum_mse_mean": spec_mean,
                    "spectrum_mse_std": spec_std,
                }
            )
    write_csv(phase_dir / "noise_robustness_aggregate.csv", agg, list(agg[0].keys()))
    plot_noise(phase_dir, agg)
    return rows, agg


def infer_input_metadata(row, num_points=512):
    input_dim = row.get("input_dim", "")
    try:
        input_dim = int(float(input_dim))
    except (TypeError, ValueError):
        input_dim = 5632
    if input_dim % int(num_points) != 0:
        raise ValueError(f"input_dim={input_dim} is not divisible by num_points={num_points}")
    num_channels = input_dim // int(num_points)
    if num_channels != 11:
        raise ValueError(f"Stage 11 expected num_channels=11, got {num_channels} from input_dim={input_dim}")
    return input_dim, num_channels


def fix_stage11_metadata_row(row, args, beta=None):
    input_dim, num_channels = infer_input_metadata(row, args.num_points)
    row["input_dim"] = input_dim
    row["num_channels"] = num_channels
    row["num_angles"] = 6
    row["angles"] = "0,15,30,45,60,75"
    row["angle_set"] = "0,15,30,45,60,75"
    row["input_mode"] = "multi_angle_sp"
    row["num_points"] = args.num_points
    row["num_periods"] = 10
    row["num_layers"] = 20
    row["total_layers"] = 20
    row["thickness_min"] = 30.0
    row["thickness_max"] = 70.0
    if beta is not None:
        row["tandem_beta"] = float(beta)
        row["beta"] = float(beta)
    return row


def rewrite_single_row_csv(path, row):
    path = Path(path)
    if path.exists():
        rows = read_csv(path)
        if rows:
            merged = rows[0]
            merged.update(row)
            row = merged
    write_csv(path, [row], list(row.keys()))


def get_lstm_best_beta(output_dir):
    rows = read_csv(Path(output_dir) / "phase_b_lstm_beta_selection" / "lstm_beta_selection_summary.csv")
    if not rows:
        return 0.0
    selected = [row for row in rows if str(row.get("selected_best", "")).lower() in ("true", "1", "yes")]
    row = selected[0] if selected else min(rows, key=lambda item: float(item["val_mae_nm"]))
    return float(row["beta"])


def run_cnn_validation_beta_sweep(args, output_dir, dry_run=False):
    phase_dir = Path(output_dir) / "phase_a_cnn_beta_validation"
    betas = parse_csv(args.stage11_cnn_validation_beta_values, float)
    existing = {}
    for beta in betas:
        summary_path = phase_dir / f"cnn_beta_{beta_tag(beta)}" / "summary.csv"
        existing[beta] = summary_path.exists()
    if dry_run:
        print("Stage 11 repair dry-run: CNN validation beta sweep")
        for beta in betas:
            print(f"  beta={beta:g}: {'reuse summary' if existing[beta] else 'needs training'}")
        return None, []

    phase_dir.mkdir(parents=True, exist_ok=True)
    data, forward_path = data_and_forward_for_seed(args, args.stage11_selection_seed, phase_dir)
    rows = []
    train_args = argparse.Namespace(**vars(args))
    train_args.stage11_force_retrain = bool(args.stage11_repair_force_cnn_beta_sweep)
    train_args.stage11_resume = True
    for beta in betas:
        combo_dir = phase_dir / f"cnn_beta_{beta_tag(beta)}"
        summary, _ = train_or_load_combo(train_args, data, forward_path, args.stage11_selection_seed, "cnn", beta, f"cnn_beta_{beta:g}", combo_dir)
        row = {
            "beta": beta,
            "selection_seed": args.stage11_selection_seed,
            "val_mae_nm": summary["val_mae_nm"],
            "val_corr": summary["val_corr"],
            "val_std_ratio": summary["val_std_ratio"],
            "val_spectrum_mse": summary["val_spectrum_mse"],
            "test_mae_nm": summary["model_thickness_mae_nm"],
            "test_corr": summary["model_mean_corr"],
            "test_std_ratio": summary["model_mean_pred_std_ratio"],
            "test_spectrum_mse": summary["model_spectrum_mse"],
            "selected_best": False,
            "selection_metric": "val_mae_nm",
            "selection_source": "validation",
            "selected_from_test": False,
            "num_channels": summary.get("num_channels", 11),
            "input_dim": summary.get("input_dim", 5632),
            "train_time_seconds": summary.get("train_time_seconds", np.nan),
            "num_parameters": summary.get("num_parameters", np.nan),
        }
        fix_stage11_metadata_row(row, args, beta)
        rows.append(row)
        write_csv(phase_dir / "cnn_beta_selection_summary.csv", rows, list(rows[0].keys()))
    del data
    gc.collect()
    if s8.torch.cuda.is_available():
        s8.torch.cuda.empty_cache()

    best = min(rows, key=lambda row: float(row["val_mae_nm"]))
    for row in rows:
        row["selected_best"] = float(row["beta"]) == float(best["beta"])
    write_csv(phase_dir / "cnn_beta_selection_summary.csv", rows, list(rows[0].keys()))
    plot_simple_bar(rows, "beta", "val_mae_nm", phase_dir / "cnn_beta_selection_val_mae.png", "20 layers, CNN beta selection, validation MAE", mark_min=True)
    plot_simple_bar(rows, "beta", "val_corr", phase_dir / "cnn_beta_selection_val_corr.png", "20 layers, CNN beta selection, validation corr", mark_max=True)
    plot_simple_bar(rows, "beta", "val_spectrum_mse", phase_dir / "cnn_beta_selection_val_spectrum_mse.png", "20 layers, CNN beta selection, validation spectrum MSE", mark_min=True)
    return float(best["beta"]), rows


def backup_existing_cnn_best_if_needed(output_dir, seed, old_beta, new_beta):
    src = Path(output_dir) / "phase_c_core_benchmark" / f"core_cnn_best_seed{seed}"
    if not src.exists():
        return
    backup = src.with_name(f"{src.name}_backup_beta_{beta_tag(old_beta)}")
    if backup.exists():
        return
    shutil.copytree(src, backup)


def ensure_cnn_best_for_beta(args, output_dir, cnn_beta):
    current_rows = read_csv(Path(output_dir) / "phase_c_core_benchmark" / "core_benchmark_summary.csv")
    current = [row for row in current_rows if row.get("config_name") == "cnn_best"]
    current_beta = float(current[0]["beta"]) if current else float(args.stage11_cnn_default_beta)
    if abs(current_beta - float(cnn_beta)) < 1e-12:
        print(f"CNN validation beta remains {cnn_beta:g}; no cnn_best retraining needed.")
        return False
    print(f"CNN validation beta changed: old={current_beta:g}, new={cnn_beta:g}; retraining only cnn_best seeds.")
    train_args = argparse.Namespace(**vars(args))
    train_args.stage11_force_retrain = True
    train_args.stage11_resume = True
    phase_dir = Path(output_dir) / "phase_c_core_benchmark"
    for seed in parse_csv(args.stage11_evaluation_seeds, int):
        backup_existing_cnn_best_if_needed(output_dir, seed, current_beta, cnn_beta)
        data, forward_path = data_and_forward_for_seed(args, seed, phase_dir / f"evaluation_seed_{seed}")
        combo_dir = phase_dir / f"core_cnn_best_seed{seed}"
        train_or_load_combo(train_args, data, forward_path, seed, "cnn", cnn_beta, "cnn_best", combo_dir)
        del data
        gc.collect()
        if s8.torch.cuda.is_available():
            s8.torch.cuda.empty_cache()
    return True


def load_core_rows_from_runs(args, output_dir, cnn_beta, lstm_beta):
    phase_dir = Path(output_dir) / "phase_c_core_benchmark"
    configs = [
        ("cnn_beta0", "cnn", 0.0),
        ("cnn_best", "cnn", cnn_beta),
        ("lstm_beta0", "lstm", 0.0),
        ("lstm_best", "lstm", lstm_beta),
    ]
    rows = []
    run_dirs = {}
    for seed in parse_csv(args.stage11_evaluation_seeds, int):
        for config_name, model_type, beta in configs:
            combo_dir = phase_dir / f"core_{config_name}_seed{seed}"
            summary_path = combo_dir / "summary.csv"
            per_layer_path = combo_dir / "per_layer_mae.csv"
            if not summary_path.exists() or not per_layer_path.exists():
                print(f"WARNING: missing run summary, skipped in repair: {combo_dir}")
                continue
            summary = read_csv(summary_path)[0]
            fix_stage11_metadata_row(summary, args, beta)
            rewrite_single_row_csv(summary_path, summary)
            manifest_path = combo_dir / "manifest.json"
            if manifest_path.exists():
                try:
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    manifest = {}
                manifest.update(
                    {
                        "input_dim": 5632,
                        "num_channels": 11,
                        "num_angles": 6,
                        "angles": "0,15,30,45,60,75",
                        "input_mode": "multi_angle_sp",
                        "tandem_beta": float(beta),
                    }
                )
                manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
            rows.append(compact_row(summary, per_layer_path, config_name, seed, model_type, beta))
            run_dirs[(config_name, seed)] = combo_dir
    return rows, run_dirs


def plot_final_best_per_layer(per_layer_rows, output_path, title):
    layers = [int(row["layer_index"]) for row in per_layer_rows]
    baseline = [float(row["baseline_mae_nm"]) for row in per_layer_rows]
    model = [float(row.get("nn_mae_nm", row.get("pinn_mae_nm"))) for row in per_layer_rows]
    if len(layers) != 20:
        raise ValueError(f"Expected 20 per-layer rows, got {len(layers)}")
    plt.figure(figsize=(9, 4.8))
    plt.plot(layers, baseline, marker="o", label="midpoint baseline")
    plt.plot(layers, model, marker="o", label="final best")
    plt.xlabel("layer index")
    plt.ylabel("MAE (nm)")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_final_thickness_distribution(true, pred, output_path, title):
    if pred.shape != true.shape:
        raise ValueError(f"pred.shape={pred.shape} does not match true.shape={true.shape}")
    plt.figure(figsize=(7, 4.5))
    plt.hist(true.reshape(-1), bins=40, alpha=0.5, label="true")
    plt.hist(pred.reshape(-1), bins=40, alpha=0.5, label="final best pred")
    plt.xlabel("thickness (nm)")
    plt.ylabel("count")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_final_selected_scatter(true, pred, output_path, title):
    if pred.shape != true.shape:
        raise ValueError(f"pred.shape={pred.shape} does not match true.shape={true.shape}")
    selected = [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19]
    fig, axes = plt.subplots(3, 4, figsize=(12, 9), squeeze=False)
    for ax, idx in zip(axes.reshape(-1), selected):
        ax.scatter(true[:, idx], pred[:, idx], s=4, alpha=0.35)
        ax.plot([30, 70], [30, 70], "k--", linewidth=1)
        material = "SiO2" if idx % 2 == 0 else "TiO2"
        ax.set_title(f"Layer {idx + 1} {material}")
        ax.set_xlabel("true")
        ax.set_ylabel("pred")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def rebuild_best_run(args, output_dir, core_rows, core_agg, run_dirs):
    best_config = min(core_agg, key=lambda row: float(row["mae_mean"]))
    best_rows = [row for row in core_rows if row["config_name"] == best_config["config_name"]]
    best_run = min(best_rows, key=lambda row: float(row["mae_nm"]))
    src_dir = run_dirs[(best_run["config_name"], int(best_run["seed"]))]
    dst = Path(output_dir) / "best_run"
    dst.mkdir(parents=True, exist_ok=True)
    summary = read_csv(src_dir / "summary.csv")[0]
    fix_stage11_metadata_row(summary, args, float(best_run["beta"]))
    write_csv(dst / "best_run_summary.csv", [summary], list(summary.keys()))
    manifest_src = src_dir / "manifest.json"
    if manifest_src.exists():
        manifest = json.loads(manifest_src.read_text(encoding="utf-8"))
    else:
        manifest = {}
    manifest.update(
        {
            "final_best_config": best_run["config_name"],
            "input_dim": 5632,
            "num_channels": 11,
            "num_angles": 6,
            "angles": "0,15,30,45,60,75",
            "input_mode": "multi_angle_sp",
            "tandem_beta": float(best_run["beta"]),
        }
    )
    (dst / "best_run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    per_layer = read_csv(src_dir / "per_layer_mae.csv")
    plot_final_best_per_layer(per_layer, dst / "per_layer_mae.png", f"final best: {best_run['config_name']}, beta={float(best_run['beta']):g}, seed={int(best_run['seed'])}")

    seed = int(best_run["seed"])
    data, _ = data_and_forward_for_seed(args, seed, Path(output_dir) / "phase_c_core_benchmark" / f"repair_best_seed_{seed}")
    stage_args = make_stage8_args(args, seed, best_run["model_type"], float(best_run["beta"]), dst)
    stage_args.num_channels = data["num_channels"]
    model_path = src_dir / "model.pt"
    test_data = eval_data_for_split(data, "test")
    pred = s8.predict_model(stage_args, test_data, model_path)
    true = data["test"][1]
    if pred.shape != true.shape:
        raise ValueError(f"best_run pred shape mismatch: {pred.shape} vs {true.shape}")
    model_metrics = evaluate_predictions_chunked(stage_args, data, pred, "test", "final_best", collect_recon=1)
    plot_final_thickness_distribution(true, pred, dst / "thickness_distribution.png", f"final best distribution: {best_run['config_name']}, beta={float(best_run['beta']):g}, seed={seed}")
    plot_final_selected_scatter(true, pred, dst / "selected_layers_scatter.png", f"final best scatter: {best_run['config_name']}, beta={float(best_run['beta']):g}, seed={seed}")
    s8.plot_multiangle_example_reconstruction(subset_eval_data(test_data, 1), model_metrics, dst / "example_reconstruction.png")
    curve = src_dir / "training_curve.png"
    if curve.exists():
        shutil.copy2(curve, dst / "training_curve.png")
    del data
    gc.collect()
    if s8.torch.cuda.is_available():
        s8.torch.cuda.empty_cache()
    return best_run


def rebuild_derived_results(args, output_dir, cnn_beta, lstm_beta, rebuild_noise=True):
    phase_dir = Path(output_dir) / "phase_c_core_benchmark"
    rows, run_dirs = load_core_rows_from_runs(args, output_dir, cnn_beta, lstm_beta)
    if not rows:
        raise RuntimeError("No core benchmark rows found; cannot rebuild derived results.")
    write_csv(phase_dir / "core_benchmark_summary.csv", rows, list(rows[0].keys()))
    agg = aggregate(rows)
    write_csv(phase_dir / "core_benchmark_aggregate.csv", agg, list(agg[0].keys()))
    paired = paired_comparisons(rows)
    write_csv(phase_dir / "core_benchmark_paired_comparison.csv", paired, list(paired[0].keys()))
    plot_core_benchmark(phase_dir, rows, agg)
    best_run = rebuild_best_run(args, output_dir, rows, agg, run_dirs)
    if rebuild_noise:
        phase_d_noise(args, output_dir, rows, agg)
    report = write_report(args, output_dir, cnn_beta, False, lstm_beta, agg)
    return rows, agg, best_run, report


def stage11_repair_dry_run(args):
    output_dir = Path(args.results_dir)
    betas = parse_csv(args.stage11_cnn_validation_beta_values, float)
    print("Stage 11 repair dry-run")
    print("README update=False")
    print("PROJECT_LOG update=False")
    print(f"results_dir={output_dir}")
    print("CNN validation beta candidates:")
    for beta in betas:
        path = output_dir / "phase_a_cnn_beta_validation" / f"cnn_beta_{beta_tag(beta)}" / "summary.csv"
        print(f"  beta={beta:g}: {'reuse' if path.exists() else 'train needed'}")
    current_rows = read_csv(output_dir / "phase_c_core_benchmark" / "core_benchmark_summary.csv")
    current = [row for row in current_rows if row.get("config_name") == "cnn_best"]
    current_beta = current[0].get("beta", "unknown") if current else "unknown"
    print(f"current CNN beta={current_beta}")
    print("max cnn_best retrains if validation beta changes: 3")
    print("will rebuild: core_benchmark_summary/aggregate/paired, noise summaries, report, core plots, best_run plots")


def run_stage11_repair(args):
    output_dir = Path(args.results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.stage11_repair_dry_run:
        stage11_repair_dry_run(args)
        return output_dir, None
    cnn_beta, cnn_rows = run_cnn_validation_beta_sweep(args, output_dir, dry_run=False)
    print(f"Validation-selected CNN beta: {cnn_beta:g}")
    reran = ensure_cnn_best_for_beta(args, output_dir, cnn_beta)
    lstm_beta = get_lstm_best_beta(output_dir)
    print(f"Existing LSTM beta retained: {lstm_beta:g}")
    rows, agg, best_run, report = rebuild_derived_results(args, output_dir, cnn_beta, lstm_beta, rebuild_noise=True)
    print(f"num_channels repaired/verified: 11")
    print(f"cnn_best retrained: {reran}")
    print(f"best_run: {best_run['config_name']} seed={best_run['seed']} beta={float(best_run['beta']):g}")
    print(f"report rebuilt: {report}")
    return output_dir, cnn_beta


def beta_equal(a, b, eps=1e-12):
    return abs(float(a) - float(b)) < eps


def row_from_combo_summary(args, summary, seed, beta, status):
    row = {
        "selection_seed": int(seed),
        "beta": float(beta),
        "val_mae_nm": summary["val_mae_nm"],
        "val_corr": summary["val_corr"],
        "val_std_ratio": summary["val_std_ratio"],
        "val_spectrum_mse": summary["val_spectrum_mse"],
        "test_mae_nm": summary.get("model_thickness_mae_nm", summary.get("test_mae_nm", np.nan)),
        "train_time_seconds": summary.get("train_time_seconds", np.nan),
        "num_parameters": summary.get("num_parameters", np.nan),
        "num_channels": summary.get("num_channels", 11),
        "input_dim": summary.get("input_dim", 5632),
        "status": status,
    }
    fix_stage11_metadata_row(row, args, beta)
    return row


def load_seed42_validation_row(args, output_dir, beta):
    summary_path = Path(output_dir) / "phase_a_cnn_beta_validation" / f"cnn_beta_{beta_tag(beta)}" / "summary.csv"
    if summary_path.exists():
        summary = read_csv(summary_path)[0]
        return row_from_combo_summary(args, summary, 42, beta, "reused_seed42_validation_dir")
    rows = read_csv(Path(output_dir) / "phase_a_cnn_beta_validation" / "cnn_beta_selection_summary.csv")
    for row in rows:
        if beta_equal(row.get("beta", np.nan), beta):
            reused = {
                "selection_seed": 42,
                "beta": float(beta),
                "val_mae_nm": row["val_mae_nm"],
                "val_corr": row["val_corr"],
                "val_std_ratio": row["val_std_ratio"],
                "val_spectrum_mse": row["val_spectrum_mse"],
                "test_mae_nm": row.get("test_mae_nm", np.nan),
                "train_time_seconds": row.get("train_time_seconds", np.nan),
                "num_parameters": row.get("num_parameters", np.nan),
                "num_channels": row.get("num_channels", 11),
                "input_dim": row.get("input_dim", 5632),
                "status": "reused_seed42_validation_summary",
            }
            fix_stage11_metadata_row(reused, args, beta)
            return reused
    return None


def cnn_beta_multiseed_dry_run(args):
    output_dir = Path(args.results_dir)
    seeds = parse_csv(args.stage11_cnn_selection_seeds, int)
    betas = parse_csv(args.stage11_cnn_multiseed_beta_values, float)
    print("Stage 11 CNN beta multi-seed selection dry-run")
    print("README update=False")
    print("PROJECT_LOG update=False")
    print(f"selection combinations: {len(seeds) * len(betas)}")
    forward_new = 0
    for seed in seeds:
        ckpt = output_dir / "checkpoints" / f"forward_seed_{seed}.pt"
        if not ckpt.exists():
            forward_new += 1
        print(f"selection seed={seed}: forward {'reuse' if ckpt.exists() else 'train needed'}")
        for beta in betas:
            multi_path = output_dir / "phase_a_cnn_beta_multiseed" / f"seed_{seed}" / f"cnn_beta_{beta_tag(beta)}" / "summary.csv"
            seed42_reuse = seed == 42 and load_seed42_validation_row(args, output_dir, beta) is not None
            if seed42_reuse:
                status = "reuse seed=42 validation sweep"
            elif multi_path.exists():
                status = "reuse multiseed summary"
            else:
                status = "train needed"
            print(f"  beta={beta:g}: {status}")
    current_rows = read_csv(output_dir / "phase_c_core_benchmark" / "core_benchmark_summary.csv")
    current = [row for row in current_rows if row.get("config_name") == "cnn_best"]
    current_beta = current[0].get("beta", "unknown") if current else "unknown"
    print(f"new forward surrogate count: {forward_new}")
    print(f"current core CNN beta: {current_beta}")
    print("if beta changes, max cnn_best retrains: 3")


def aggregate_cnn_beta_multiseed(args, rows):
    betas = sorted({float(row["beta"]) for row in rows})
    seed_winners = {}
    for seed in sorted({int(row["selection_seed"]) for row in rows}):
        seed_rows = [row for row in rows if int(row["selection_seed"]) == seed]
        if seed_rows:
            winner = min(seed_rows, key=lambda row: float(row["val_mae_nm"]))
            seed_winners[seed] = float(winner["beta"])
    agg = []
    for beta in betas:
        subset = [row for row in rows if beta_equal(row["beta"], beta)]
        val_mean, val_std = mean_std([row["val_mae_nm"] for row in subset])
        corr_mean, corr_std = mean_std([row["val_corr"] for row in subset])
        std_mean, std_std = mean_std([row["val_std_ratio"] for row in subset])
        spec_mean, spec_std = mean_std([row["val_spectrum_mse"] for row in subset])
        agg.append(
            {
                "beta": beta,
                "num_selection_seeds": len(subset),
                "val_mae_mean": val_mean,
                "val_mae_std": val_std,
                "val_corr_mean": corr_mean,
                "val_corr_std": corr_std,
                "val_std_ratio_mean": std_mean,
                "val_std_ratio_std": std_std,
                "val_spectrum_mse_mean": spec_mean,
                "val_spectrum_mse_std": spec_std,
                "win_count": sum(1 for winner in seed_winners.values() if beta_equal(winner, beta)),
                "selected_best": False,
                "selection_source": "multi_seed_validation",
                "selected_from_test": False,
                "tie_threshold_nm": args.stage11_cnn_beta_tie_threshold,
            }
        )
    min_mae = min(float(row["val_mae_mean"]) for row in agg)
    tied = [row for row in agg if float(row["val_mae_mean"]) <= min_mae + float(args.stage11_cnn_beta_tie_threshold)]
    best = min(tied, key=lambda row: float(row["beta"]))
    for row in agg:
        row["selected_best"] = beta_equal(row["beta"], best["beta"])
    return float(best["beta"]), agg


def plot_cnn_beta_multiseed(phase_dir, rows, agg):
    plot_simple_bar(agg, "beta", "val_mae_mean", Path(phase_dir) / "cnn_beta_multiseed_val_mae.png", "CNN beta multi-seed validation MAE", mark_min=True)
    plot_simple_bar(agg, "beta", "val_corr_mean", Path(phase_dir) / "cnn_beta_multiseed_val_corr.png", "CNN beta multi-seed validation corr", mark_max=True)
    plot_simple_bar(agg, "beta", "val_std_ratio_mean", Path(phase_dir) / "cnn_beta_multiseed_val_std_ratio.png", "CNN beta multi-seed validation std ratio", mark_max=True)
    plot_simple_bar(agg, "beta", "val_spectrum_mse_mean", Path(phase_dir) / "cnn_beta_multiseed_val_spectrum_mse.png", "CNN beta multi-seed validation spectrum MSE", mark_min=True)
    seeds = sorted({int(row["selection_seed"]) for row in rows})
    betas = sorted({float(row["beta"]) for row in rows})
    plt.figure(figsize=(7.5, 4.8))
    for beta in betas:
        vals = []
        for seed in seeds:
            match = [row for row in rows if int(row["selection_seed"]) == seed and beta_equal(row["beta"], beta)]
            vals.append(float(match[0]["val_mae_nm"]) if match else np.nan)
        plt.plot(seeds, vals, marker="o", label=f"beta={beta:g}")
    plt.xlabel("selection seed")
    plt.ylabel("validation MAE (nm)")
    plt.title("CNN beta multi-seed per-seed validation MAE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(Path(phase_dir) / "cnn_beta_multiseed_per_seed_mae.png", dpi=200)
    plt.close()


def run_stage11_cnn_beta_multiseed_selection(args):
    output_dir = Path(args.results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.stage11_cnn_beta_multiseed_dry_run:
        cnn_beta_multiseed_dry_run(args)
        return output_dir, None
    phase_dir = output_dir / "phase_a_cnn_beta_multiseed"
    phase_dir.mkdir(parents=True, exist_ok=True)
    seeds = parse_csv(args.stage11_cnn_selection_seeds, int)
    betas = parse_csv(args.stage11_cnn_multiseed_beta_values, float)
    rows = []
    for seed in seeds:
        data = None
        forward_path = None
        for beta in betas:
            reused = load_seed42_validation_row(args, output_dir, beta) if seed == 42 else None
            if reused is not None:
                rows.append(reused)
                write_csv(phase_dir / "cnn_beta_multiseed_summary.csv", rows, list(rows[0].keys()))
                continue
            combo_dir = phase_dir / f"seed_{seed}" / f"cnn_beta_{beta_tag(beta)}"
            summary_path = combo_dir / "summary.csv"
            if args.stage11_resume and summary_path.exists():
                summary = read_csv(summary_path)[0]
                row = row_from_combo_summary(args, summary, seed, beta, "resumed")
            else:
                if data is None:
                    data, forward_path = data_and_forward_for_seed(args, seed, phase_dir / f"selection_seed_{seed}")
                train_args = argparse.Namespace(**vars(args))
                train_args.stage11_force_retrain = False
                train_args.stage11_resume = True
                summary, _ = train_or_load_combo(train_args, data, forward_path, seed, "cnn", beta, f"cnn_multiseed_beta_{beta:g}", combo_dir)
                row = row_from_combo_summary(args, summary, seed, beta, "trained")
            rows.append(row)
            write_csv(phase_dir / "cnn_beta_multiseed_summary.csv", rows, list(rows[0].keys()))
        if data is not None:
            del data
            gc.collect()
            if s8.torch.cuda.is_available():
                s8.torch.cuda.empty_cache()
    best_beta, agg = aggregate_cnn_beta_multiseed(args, rows)
    write_csv(phase_dir / "cnn_beta_multiseed_summary.csv", rows, list(rows[0].keys()))
    write_csv(phase_dir / "cnn_beta_multiseed_aggregate.csv", agg, list(agg[0].keys()))
    plot_cnn_beta_multiseed(phase_dir, rows, agg)
    print(f"Multi-seed validation selected CNN beta: {best_beta:g}")
    current_rows = read_csv(output_dir / "phase_c_core_benchmark" / "core_benchmark_summary.csv")
    current = [row for row in current_rows if row.get("config_name") == "cnn_best"]
    current_beta = float(current[0]["beta"]) if current else float(args.stage11_cnn_default_beta)
    reran = False
    if not beta_equal(current_beta, best_beta):
        reran = ensure_cnn_best_for_beta(args, output_dir, best_beta)
    else:
        print(f"Core CNN beta already {best_beta:g}; no evaluation-seed retraining needed.")
    lstm_beta = get_lstm_best_beta(output_dir)
    rows, core_agg, best_run, report = rebuild_derived_results(args, output_dir, best_beta, lstm_beta, rebuild_noise=True)
    print(f"selection_source=multi_seed_validation, selected_from_test=False")
    print(f"evaluation seeds retrained: {reran}")
    print(f"best_run: {best_run['config_name']} seed={best_run['seed']} beta={float(best_run['beta']):g}")
    print(f"report rebuilt: {report}")
    return output_dir, best_beta


def plot_noise(phase_dir, agg):
    def line(field, err, filename, ylabel):
        noises = sorted({float(row["noise_level"]) for row in agg})
        plt.figure(figsize=(7.5, 4.8))
        for config in sorted({row["config_name"] for row in agg}):
            vals, errs = [], []
            for noise in noises:
                match = [row for row in agg if row["config_name"] == config and float(row["noise_level"]) == noise]
                vals.append(match[0][field] if match else np.nan)
                errs.append(match[0][err] if match else np.nan)
            plt.errorbar(noises, vals, yerr=errs, marker="o", capsize=4, label=config)
        plt.xlabel("noise level")
        plt.ylabel(ylabel)
        plt.title("20 layers, multi_angle_sp, noise robustness")
        plt.legend()
        plt.tight_layout()
        plt.savefig(Path(phase_dir) / filename, dpi=200)
        plt.close()

    line("mae_mean", "mae_std", "noise_robustness_mae.png", "MAE (nm)")
    line("relative_mean", "relative_std", "noise_robustness_relative.png", "relative")
    line("corr_mean", "corr_std", "noise_robustness_corr.png", "corr")
    line("std_ratio_mean", "std_ratio_std", "noise_robustness_std_ratio.png", "std ratio")
    line("spectrum_mse_mean", "spectrum_mse_std", "noise_robustness_spectrum_mse.png", "spectrum MSE")


def phase_e_cnn_lstm(args, output_dir, cnn_beta, lstm_beta):
    if not args.stage11_include_cnn_lstm_screening:
        return []
    phase_dir = Path(output_dir) / "phase_e_cnn_lstm_screening"
    data, forward_path = data_and_forward_for_seed(args, args.stage11_selection_seed, phase_dir)
    betas = []
    for beta in [0.0, lstm_beta, cnn_beta]:
        if beta not in betas:
            betas.append(beta)
    rows = []
    for beta in betas:
        combo_dir = phase_dir / f"cnn_lstm_beta_{beta_tag(beta)}"
        summary, _ = train_or_load_combo(args, data, forward_path, args.stage11_selection_seed, "cnn_lstm", beta, f"cnn_lstm_beta_{beta:g}", combo_dir)
        rows.append(compact_row(summary, combo_dir / "per_layer_mae.csv", f"cnn_lstm_beta_{beta:g}", args.stage11_selection_seed, "cnn_lstm", beta))
    write_csv(phase_dir / "cnn_lstm_screening_summary.csv", rows, list(rows[0].keys()))
    plot_simple_bar(rows, "config_name", "mae_nm", phase_dir / "cnn_lstm_screening_mae.png", "CNN-LSTM screening MAE", mark_min=True)
    plot_simple_bar(rows, "config_name", "mean_corr", phase_dir / "cnn_lstm_screening_corr.png", "CNN-LSTM screening corr", mark_max=True)
    plot_simple_bar(rows, "config_name", "spectrum_mse", phase_dir / "cnn_lstm_screening_spectrum_mse.png", "CNN-LSTM screening spectrum MSE", mark_min=True)
    return rows


def write_report(args, output_dir, cnn_beta, cnn_from_test, lstm_beta, core_agg):
    best = min(core_agg, key=lambda row: float(row["mae_mean"]))
    report = Path(output_dir) / "stage11_20layer_main_suite_report.md"
    multiseed_rows = read_csv(Path(output_dir) / "phase_a_cnn_beta_multiseed" / "cnn_beta_multiseed_aggregate.csv")
    if multiseed_rows:
        selected = [row for row in multiseed_rows if str(row.get("selected_best", "")).lower() in ("true", "1", "yes")]
        cnn_source_note = (
            f"CNN beta was selected from selection seeds {args.stage11_cnn_selection_seeds} by mean validation MAE. "
            f"Evaluation seeds {args.stage11_evaluation_seeds} were not used for hyperparameter selection. "
            f"When beta values are within {args.stage11_cnn_beta_tie_threshold:g} nm, the smaller beta is selected conservatively. "
            f"Selected beta: {float(selected[0]['beta']) if selected else cnn_beta:g}."
        )
        cnn_from_test = False
    else:
        cnn_source_note = (
            "Repair mode should use `phase_a_cnn_beta_validation/cnn_beta_selection_summary.csv` and select CNN beta by validation MAE. "
            "If `cnn_beta_selected_from_test=True`, it is a historical limitation and should not be used as final methodology evidence."
        )
    text = f"""# Stage 11 20-layer Main Suite Report

## 研究目的

本阶段将 20 层随机厚度误差任务整理为论文主结果 benchmark，比较 CNN/LSTM、物理一致性损失和噪声鲁棒性。

## 实验条件

- 结构：Air / (SiO2 / TiO2)^10 / Si
- 厚度：d_i ~ Uniform(30, 70) nm
- 输入：multi_angle_sp，角度 0,15,30,45,60,75
- 损失：L_total = L_thickness + beta * L_spectrum
- selection seed：{args.stage11_selection_seed}
- evaluation seeds：{args.stage11_evaluation_seeds}

## CNN beta 来源

CNN beta = {cnn_beta:g}

cnn_beta_selected_from_test = {cnn_from_test}

若该值来自历史 test MAE，仅作为历史限制说明；Stage 11 中 LSTM beta 使用 validation MAE 选择。

## LSTM beta selection

LSTM best beta = {lstm_beta:g}，选择依据为 validation MAE。

## 核心 benchmark

最佳配置：{best['config_name']}，MAE = {float(best['mae_mean']):.4g} ± {float(best['mae_std']):.4g} nm，corr = {float(best['corr_mean']):.4g} ± {float(best['corr_std']):.4g}。

## 谨慎结论

多角度 s/p 输入和适当物理一致性约束提高了 20 层随机厚度反演的可辨识性，但并不意味着得到唯一解，也不能写成 PINN 全面优于 NN。需要同时区分光谱重构精度和真实厚度反演精度。

## 与 40 层结果的关系

40 层任务仍存在明显中心收缩，因此作为方法边界分析；20 层任务更适合作为当前论文核心 benchmark。
"""
    report.write_text(text, encoding="utf-8")
    return report


def update_docs(args, report_path):
    if not args.stage11_update_project_docs:
        return
    markers = ("<!-- STAGE11_20LAYER_MAIN_START -->", "<!-- STAGE11_20LAYER_MAIN_END -->")
    snippet = f"""{markers[0]}

## Stage 11：20 层随机厚度误差主结果实验套件

详见报告：[{report_path.as_posix()}]({report_path.as_posix()})

{markers[1]}
"""
    for rel in ["README.md", "docs/PROJECT_LOG.md"]:
        path = Path(rel)
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        if markers[0] in text and markers[1] in text:
            start = text.index(markers[0])
            end = text.index(markers[1]) + len(markers[1])
            text = text[:start] + snippet + text[end:]
        else:
            text = text.rstrip() + "\n\n" + snippet + "\n"
        path.write_text(text, encoding="utf-8")


def write_report(args, output_dir, cnn_beta, cnn_from_test, lstm_beta, core_agg):
    best = min(core_agg, key=lambda row: float(row["mae_mean"]))
    report = Path(output_dir) / "stage11_20layer_main_suite_report.md"
    multiseed_rows = read_csv(Path(output_dir) / "phase_a_cnn_beta_multiseed" / "cnn_beta_multiseed_aggregate.csv")
    if multiseed_rows:
        selected = [row for row in multiseed_rows if str(row.get("selected_best", "")).lower() in ("true", "1", "yes")]
        selected_beta = float(selected[0]["beta"]) if selected else float(cnn_beta)
        cnn_source_note = (
            f"CNN beta was selected from selection seeds {args.stage11_cnn_selection_seeds} by mean validation MAE. "
            f"Evaluation seeds {args.stage11_evaluation_seeds} were not used for hyperparameter selection. "
            f"When beta values are within {args.stage11_cnn_beta_tie_threshold:g} nm, the smaller beta is selected conservatively. "
            f"Selected beta: {selected_beta:g}."
        )
        cnn_from_test = False
    else:
        cnn_source_note = (
            "Repair mode should use `phase_a_cnn_beta_validation/cnn_beta_selection_summary.csv` and select CNN beta by validation MAE. "
            "If `cnn_beta_selected_from_test=True`, it is a historical limitation and should not be used as final methodology evidence."
        )
    text = f"""# Stage 11 20-layer Main Suite Report

## Purpose

This stage turns the 20-layer random thickness error task into the main benchmark for the thesis. The task is true thickness inversion, not inverse design.

## Experimental Setup

- Structure: Air / (SiO2 / TiO2)^10 / Si
- Thickness: d_i ~ Uniform(30, 70) nm
- Input: multi_angle_sp, angles 0,15,30,45,60,75
- num_angles: 6
- num_channels: 11
- input_dim: 5632
- Loss: L_total = L_thickness + beta * L_spectrum
- selection seed: {args.stage11_selection_seed}
- evaluation seeds: {args.stage11_evaluation_seeds}
- selection metric: validation MAE

## CNN Beta Source

CNN beta = {cnn_beta:g}

cnn_beta_selected_from_test = {cnn_from_test}

{cnn_source_note}

## LSTM Beta Selection

LSTM best beta = {lstm_beta:g}, selected by validation MAE.

## Core Benchmark

The final best model is selected from the aggregate test MAE across evaluation seeds, not from a single seed.

Best aggregate config: {best['config_name']}

MAE = {float(best['mae_mean']):.4g} +/- {float(best['mae_std']):.4g} nm

corr = {float(best['corr_mean']):.4g} +/- {float(best['corr_std']):.4g}

## Methodological Notes

- CNN beta must be selected by validation MAE after repair.
- The final 20-layer best model is determined by the actual aggregate results.
- The physics consistency loss should be described as reducing average error and seed variability when supported by the aggregate. Do not claim it improves every seed unless the paired table shows that.
- Historical single-run best results around 3.66 nm should be reported separately from multi-seed formal means.
- Keep thickness MAE and spectrum MSE separate; lower spectrum MSE does not necessarily imply better true thickness recovery.

## Relation to 40-layer Results

The 40-layer task still shows clear center shrinkage and should be treated as a boundary/extension analysis. The 20-layer task remains the cleaner main benchmark.
"""
    report.write_text(text, encoding="utf-8")
    return report


def dry_run(args):
    seeds = parse_csv(args.stage11_evaluation_seeds, int)
    lstm_betas = parse_csv(args.stage11_lstm_beta_values, float)
    core = 4 * len(seeds)
    noise = 4 * len(seeds) * len(parse_csv(args.stage11_noise_levels, float))
    cnn_lstm = 0
    if args.stage11_include_cnn_lstm_screening:
        cnn_lstm = 3
    print("Stage 11 dry run")
    print(f"selection beta trainings: {len(lstm_betas)}")
    print(f"core trainings: {core}")
    print(f"noise evaluations: {noise} (no retraining)")
    print(f"cnn_lstm screening trainings: {cnn_lstm}")
    print(f"total model trainings excluding forward surrogates: {len(lstm_betas) + core + cnn_lstm}")


def run_suite(args):
    output_dir = Path(args.results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    s8.cleanup_stale_torch_temp_files(output_dir)
    config = vars(args).copy()
    config["timestamp"] = datetime.now().isoformat(timespec="seconds")
    (output_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    (output_dir / "run_manifest.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    print("Phase A: CNN beta source")
    cnn_beta, cnn_from_test = select_cnn_beta(args, output_dir)
    print(f"CNN beta selected: {cnn_beta:g}, selected_from_test={cnn_from_test}")

    print("Phase B: LSTM beta selection")
    lstm_beta, _ = phase_b_lstm_beta_selection(args, output_dir)
    print(f"LSTM beta selected by validation MAE: {lstm_beta:g}")

    print("Phase C: core benchmark")
    core_rows, core_agg, _, best_config = phase_c_core_benchmark(args, output_dir, cnn_beta, lstm_beta)
    print(f"Core best aggregate config: {best_config['config_name']}")

    print("Phase D: noise robustness")
    phase_d_noise(args, output_dir, core_rows, core_agg)

    print("Phase E: optional CNN-LSTM screening")
    phase_e_cnn_lstm(args, output_dir, cnn_beta, lstm_beta)

    report = write_report(args, output_dir, cnn_beta, cnn_from_test, lstm_beta, core_agg)
    update_docs(args, report)
    print(f"Report written: {report}")
    return output_dir


def main():
    parser = argparse.ArgumentParser(description="Stage 11: 20-layer random thickness error main suite.")
    parser.add_argument("--run-stage11-20layer-main-suite", action="store_true")
    parser.add_argument("--run-stage11-repair", action="store_true")
    parser.add_argument("--run-stage11-cnn-beta-multiseed-selection", action="store_true")
    parser.add_argument("--results-dir", type=str, default="results/stage11_20layer_main_suite_30_70_sp")
    parser.add_argument("--material-dir", type=str, default="materials")
    parser.add_argument("--num-samples", type=int, default=100000)
    parser.add_argument("--num-points", type=int, default=512)
    parser.add_argument("--wavelength-min", type=float, default=400.0)
    parser.add_argument("--wavelength-max", type=float, default=900.0)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cuda" if s8.torch.cuda.is_available() else "cpu")
    parser.add_argument("--sim-batch-size", type=int, default=256)
    parser.add_argument("--stage11-selection-seed", type=int, default=42)
    parser.add_argument("--stage11-evaluation-seeds", type=str, default="0,1,2")
    parser.add_argument("--stage11-model-types", type=str, default="cnn,lstm")
    parser.add_argument("--stage11-lstm-beta-values", type=str, default="0,3e-5,1e-4,3e-4,1e-3")
    parser.add_argument(
        "--stage11-cnn-beta-summary",
        type=str,
        default="results/stage9_multiangle_pinn_weight_sweep_20layers_30_70_sp/multiangle_pinn_weight_sweep_summary.csv",
    )
    parser.add_argument("--stage11-cnn-default-beta", type=float, default=1e-4)
    parser.add_argument("--stage11-noise-levels", type=str, default="0,0.005,0.01,0.03")
    parser.add_argument("--stage11-include-cnn-lstm-screening", action="store_true")
    parser.add_argument("--stage11-update-project-docs", action="store_true")
    parser.add_argument("--stage11-resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--stage11-force-retrain", action="store_true")
    parser.add_argument("--stage11-hidden-size", type=int, default=128)
    parser.add_argument("--stage11-num-lstm-layers", type=int, default=2)
    parser.add_argument("--stage11-dropout", type=float, default=0.1)
    parser.add_argument("--stage11-selection-metric", type=str, default="val_mae_nm")
    parser.add_argument("--stage11-cnn-validation-beta-values", type=str, default="0,3e-5,1e-4,3e-4,1e-3")
    parser.add_argument("--stage11-rebuild-derived-results", action="store_true")
    parser.add_argument("--stage11-repair-dry-run", action="store_true")
    parser.add_argument("--stage11-repair-force-cnn-beta-sweep", action="store_true")
    parser.add_argument("--stage11-cnn-selection-seeds", type=str, default="42,43,44")
    parser.add_argument("--stage11-cnn-multiseed-beta-values", type=str, default="0,1e-4,3e-4,1e-3")
    parser.add_argument("--stage11-cnn-beta-tie-threshold", type=float, default=0.05)
    parser.add_argument("--stage11-cnn-beta-multiseed-dry-run", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    if args.smoke_test:
        args.num_samples = min(args.num_samples, 120)
        args.num_points = min(args.num_points, 64)
        args.epochs = 1
        args.batch_size = min(args.batch_size, 16)
        args.stage11_lstm_beta_values = "0,1e-4"
        args.stage11_evaluation_seeds = "0"
        args.stage11_noise_levels = "0,0.01"
        args.stage11_cnn_selection_seeds = "42,43"
        args.stage11_cnn_multiseed_beta_values = "0,1e-4"

    if args.dry_run:
        dry_run(args)
        return

    if args.run_stage11_repair:
        run_stage11_repair(args)
        return

    if args.run_stage11_cnn_beta_multiseed_selection:
        run_stage11_cnn_beta_multiseed_selection(args)
        return

    if not args.run_stage11_20layer_main_suite:
        parser.error("Use --run-stage11-20layer-main-suite, --run-stage11-repair, or --run-stage11-cnn-beta-multiseed-selection to start; or --dry-run to inspect the plan.")
    run_suite(args)


if __name__ == "__main__":
    main()
