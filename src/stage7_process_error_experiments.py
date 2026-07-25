"""Stage 7: process-error parameter inversion for 100-layer periodic films.

Structure:
    Air / (SiO2 / TiO2)^N / Si

Instead of predicting 100 free layer thicknesses, this script predicts a small
set of process parameters and expands them into the full thickness sequence.
"""

import argparse
import csv
import json
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from materials import default_material_dir, load_material_nk
from model import MultiThicknessMLP
from tmm import default_wavelength
from tmm_multilayer import coherent_multilayer_reflectance

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def alpha_tag(alpha):
    return f"{alpha:g}".replace("-", "m").replace(".", "p")


def write_csv(path, rows, fieldnames):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def material_to_table_name(material):
    return "TiO2-Rutile" if material == "TiO2" else material


def build_layer_materials(num_periods):
    return ["SiO2", "TiO2"] * num_periods


def build_design_profile(args):
    if args.design_profile_mode == "periodic":
        sio2 = np.full(args.num_periods, args.design_sio2, dtype=np.float32)
        tio2 = np.full(args.num_periods, args.design_tio2, dtype=np.float32)
    elif args.design_profile_mode == "chirped":
        sio2 = np.linspace(args.chirp_sio2_start, args.chirp_sio2_end, args.num_periods, dtype=np.float32)
        tio2 = np.linspace(args.chirp_tio2_start, args.chirp_tio2_end, args.num_periods, dtype=np.float32)
    elif args.design_profile_mode == "random_filter_like":
        rng = np.random.default_rng(args.profile_seed)
        sio2 = rng.uniform(args.profile_sio2_min, args.profile_sio2_max, size=args.num_periods).astype(np.float32)
        tio2 = rng.uniform(args.profile_tio2_min, args.profile_tio2_max, size=args.num_periods).astype(np.float32)
    else:
        raise ValueError(f"Unsupported design_profile_mode: {args.design_profile_mode}")
    return np.stack([sio2, tio2], axis=1)


def build_segment_period_ranges(num_periods, num_segments):
    if num_periods < 1 or num_segments < 1:
        raise ValueError("num_periods and num_segments must be positive.")
    if num_segments > num_periods:
        raise ValueError("num_segments cannot be larger than num_periods.")
    base = num_periods // num_segments
    remainder = num_periods % num_segments
    ranges = []
    start = 1
    for idx in range(num_segments):
        count = base + (1 if idx < remainder else 0)
        end = start + count - 1
        ranges.append((start, end))
        start = end + 1
    return ranges


def load_n_list(layer_materials, wavelength, material_dir, device):
    material_dir = Path(material_dir) if material_dir else default_material_dir()
    n_list = [load_material_nk("Air", wavelength, material_dir).to(device)]
    for material in layer_materials:
        n_list.append(load_material_nk(material_to_table_name(material), wavelength, material_dir).to(device))
    n_list.append(load_material_nk("Si", wavelength, material_dir).to(device))
    return n_list


def task_spec(args):
    if args.task == "material_scale":
        names = ["s_SiO2", "s_TiO2"]
        lows = [args.scale_min, args.scale_min]
        highs = [args.scale_max, args.scale_max]
        types = ["scale", "scale"]
        baseline_name = "scale_midpoint_baseline"
    elif args.task == "linear_drift":
        names = ["s_SiO2", "s_TiO2", "a_SiO2", "a_TiO2"]
        lows = [args.scale_min, args.scale_min, args.drift_min, args.drift_min]
        highs = [args.scale_max, args.scale_max, args.drift_max, args.drift_max]
        types = ["scale", "scale", "drift", "drift"]
        baseline_name = "drift_midpoint_baseline"
    elif args.task == "segmented_process_error":
        names = []
        for idx in range(args.num_segments):
            names.extend([f"s_SiO2_seg{idx + 1}", f"s_TiO2_seg{idx + 1}"])
        lows = [args.scale_min] * len(names)
        highs = [args.scale_max] * len(names)
        types = ["scale"] * len(names)
        baseline_name = "segmented_scale_midpoint_baseline"
    else:
        raise ValueError(f"Unsupported task: {args.task}")
    lows = np.asarray(lows, dtype=np.float32)
    highs = np.asarray(highs, dtype=np.float32)
    return {
        "param_names": names,
        "param_types": types,
        "param_min": lows,
        "param_max": highs,
        "baseline": 0.5 * (lows + highs),
        "baseline_name": baseline_name,
    }


def expand_process_params(params, task, design_profile):
    """Expand process parameters to [batch, 2*num_periods] layer thickness."""
    is_numpy = isinstance(params, np.ndarray)
    if is_numpy:
        p = torch.from_numpy(params.astype(np.float32))
    else:
        p = params
    design = torch.as_tensor(design_profile, dtype=p.dtype, device=p.device)
    num_periods = design.shape[0]

    if task == "material_scale":
        sio2 = design[:, 0].view(1, num_periods) * p[:, 0:1]
        tio2 = design[:, 1].view(1, num_periods) * p[:, 1:2]
        expanded = torch.stack([sio2, tio2], dim=2).reshape(p.shape[0], 2 * num_periods)
    elif task == "linear_drift":
        x = torch.linspace(-1.0, 1.0, num_periods, dtype=p.dtype, device=p.device).view(1, num_periods)
        sio2 = design[:, 0].view(1, num_periods) * p[:, 0:1] * (1.0 + p[:, 2:3] * x)
        tio2 = design[:, 1].view(1, num_periods) * p[:, 1:2] * (1.0 + p[:, 3:4] * x)
        expanded = torch.stack([sio2, tio2], dim=2).reshape(p.shape[0], 2 * num_periods)
    elif task == "segmented_process_error":
        num_segments = p.shape[1] // 2
        ranges = build_segment_period_ranges(num_periods, num_segments)
        chunks = []
        for seg_idx, (start_period, end_period) in enumerate(ranges):
            start = start_period - 1
            end = end_period
            seg_design = design[start:end]
            sio2 = seg_design[:, 0].view(1, -1) * p[:, 2 * seg_idx : 2 * seg_idx + 1]
            tio2 = seg_design[:, 1].view(1, -1) * p[:, 2 * seg_idx + 1 : 2 * seg_idx + 2]
            chunks.append(torch.stack([sio2, tio2], dim=2).reshape(p.shape[0], 2 * (end - start)))
        expanded = torch.cat(chunks, dim=1)
    else:
        raise ValueError(f"Unsupported task: {task}")

    expanded = torch.clamp(expanded, min=1e-6)
    if is_numpy:
        return expanded.numpy().astype(np.float32)
    return expanded


def normalize_params(params, param_min, param_max):
    if isinstance(params, torch.Tensor):
        lo = torch.as_tensor(param_min, dtype=params.dtype, device=params.device)
        hi = torch.as_tensor(param_max, dtype=params.dtype, device=params.device)
        return (params - lo) / (hi - lo)
    return (params - param_min) / (param_max - param_min)


def safe_pearson_corr(y_true, y_pred, eps=1e-12):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if mask.sum() < 2:
        return np.nan
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    if np.std(y_true) < eps or np.std(y_pred) < eps:
        return np.nan
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def safe_nanmean(values):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.nan
    return float(np.mean(arr))


def simulate_spectra(wavelength, params, args, n_list, design_profile, batch_size, device):
    spectra_batches = []
    with torch.no_grad():
        for start in range(0, len(params), batch_size):
            p = torch.from_numpy(params[start : start + batch_size]).float().to(device)
            thickness = expand_process_params(p, args.task, design_profile)
            spectra = coherent_multilayer_reflectance(wavelength, thickness, n_list)
            spectra_batches.append(spectra.cpu().numpy().astype(np.float32))
    return np.concatenate(spectra_batches, axis=0)


def generate_dataset(args):
    spec = task_spec(args)
    set_seed(args.seed + len(spec["param_names"]))
    device = torch.device(args.device)
    layer_materials = build_layer_materials(args.num_periods)
    design_profile = build_design_profile(args)
    wavelength = default_wavelength(num_points=args.num_points).to(device)
    n_list = load_n_list(layer_materials, wavelength, args.material_dir, device)

    rng = np.random.default_rng(args.seed + len(spec["param_names"]))
    params = rng.uniform(spec["param_min"], spec["param_max"], size=(args.num_samples, len(spec["param_names"]))).astype(
        np.float32
    )
    thickness = expand_process_params(params, args.task, design_profile)
    if np.any(thickness <= 0):
        raise ValueError("Generated non-positive thickness. Please narrow scale/drift ranges.")

    spectra = simulate_spectra(wavelength, params, args, n_list, design_profile, args.sim_batch_size, device)
    train_idx, temp_idx = train_test_split(np.arange(args.num_samples), test_size=0.3, random_state=args.seed)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, random_state=args.seed)
    return {
        "task": args.task,
        "spec": spec,
        "num_periods": args.num_periods,
        "num_layers": 2 * args.num_periods,
        "num_segments": args.num_segments if args.task == "segmented_process_error" else "",
        "design_profile": design_profile,
        "output_dim": len(spec["param_names"]),
        "layer_materials": layer_materials,
        "wavelength": wavelength,
        "n_list": n_list,
        "train": (spectra[train_idx], params[train_idx]),
        "val": (spectra[val_idx], params[val_idx]),
        "test": (spectra[test_idx], params[test_idx]),
    }


def make_loader(spectra, params, batch_size, shuffle=False, seed=42):
    dataset = TensorDataset(torch.from_numpy(spectra).float(), torch.from_numpy(params).float())
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator if shuffle else None)


def make_model(input_dim, spec, device):
    return MultiThicknessMLP(input_dim=input_dim, d_min=spec["param_min"].tolist(), d_max=spec["param_max"].tolist()).to(
        device
    )


def save_training_loss(history, output_dir, prefix, warmup_epochs=0):
    if not history:
        return
    output_dir = Path(output_dir)
    write_csv(output_dir / f"{prefix}_loss.csv", history, list(history[0].keys()))
    epochs = [row["epoch"] for row in history]
    plt.figure(figsize=(7, 4))
    for key in history[0].keys():
        if key != "epoch":
            plt.plot(epochs, [row[key] for row in history], label=key)
    if warmup_epochs:
        plt.axvline(warmup_epochs, color="k", linestyle="--", linewidth=1, label="warm-up end")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.title(f"{prefix} loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / f"{prefix}_loss.png", dpi=200)
    plt.close()
    if prefix == "pinn":
        plt.figure(figsize=(7, 4))
        for key in ["loss_total", "loss_param", "loss_spectrum"]:
            plt.plot(epochs, [row[key] for row in history], label=key)
        if warmup_epochs:
            plt.axvline(warmup_epochs, color="k", linestyle="--", linewidth=1, label="warm-up end")
        plt.xlabel("epoch")
        plt.ylabel("loss")
        plt.title("PINN loss components")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / "pinn_loss_components.png", dpi=200)
        plt.close()


def train_model(args, data, model_path, alpha, seed, output_dir):
    set_seed(seed)
    device = torch.device(args.device)
    spec = data["spec"]
    model = make_model(args.num_points, spec, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    train_loader = make_loader(*data["train"], args.batch_size, shuffle=True, seed=seed)
    history = []
    is_pinn = alpha is not None
    label = "PINN" if is_pinn else "NN"

    for epoch in tqdm(range(1, args.epochs + 1), desc=label):
        model.train()
        totals, params_losses, spectra_losses = [], [], []
        for spectra, true_params in train_loader:
            spectra = spectra.to(device)
            true_params = true_params.to(device)
            pred_params = model(spectra)
            pred_norm = normalize_params(pred_params, spec["param_min"], spec["param_max"])
            true_norm = normalize_params(true_params, spec["param_min"], spec["param_max"])
            loss_param = torch.mean((pred_norm - true_norm) ** 2)
            loss_spectrum = torch.tensor(0.0, device=device)
            if is_pinn and epoch > args.warmup_epochs:
                pred_thickness = expand_process_params(pred_params, args.task, data["design_profile"])
                recon = coherent_multilayer_reflectance(data["wavelength"], pred_thickness, data["n_list"])
                loss_spectrum = torch.mean((recon - spectra) ** 2)
                loss = loss_param + alpha * loss_spectrum
            else:
                loss = loss_param
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            totals.append(float(loss.detach().cpu()))
            params_losses.append(float(loss_param.detach().cpu()))
            spectra_losses.append(float(loss_spectrum.detach().cpu()))
        row = {"epoch": epoch}
        if is_pinn:
            row.update(
                {
                    "loss_total": float(np.mean(totals)),
                    "loss_param": float(np.mean(params_losses)),
                    "loss_spectrum": float(np.mean(spectra_losses)),
                }
            )
        else:
            row["loss_param"] = float(np.mean(params_losses))
        history.append(row)

    torch.save(model.state_dict(), model_path)
    save_training_loss(history, output_dir, "pinn" if is_pinn else "nn", args.warmup_epochs if is_pinn else 0)


def predict_model(args, data, model_path):
    device = torch.device(args.device)
    model = make_model(args.num_points, data["spec"], device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    spectra, true_params = data["test"]
    preds = []
    loader = make_loader(spectra, true_params, args.batch_size, shuffle=False)
    with torch.no_grad():
        for batch_spectra, _ in loader:
            preds.append(model(batch_spectra.to(device)).cpu().numpy())
    return np.concatenate(preds, axis=0)


def spectrum_mse(args, data, params):
    spectra, _ = data["test"]
    recon = simulate_spectra(
        data["wavelength"],
        params.astype(np.float32),
        args,
        data["n_list"],
        data["design_profile"],
        args.sim_batch_size,
        torch.device(args.device),
    )
    return float(np.mean((recon - spectra) ** 2)), recon


def evaluate_predictions(args, data, params_pred, model_name, train_time=0.0):
    _, true_params = data["test"]
    spec = data["spec"]
    true_thickness = expand_process_params(true_params, args.task, data["design_profile"])
    pred_thickness = expand_process_params(params_pred, args.task, data["design_profile"])
    mse, recon = spectrum_mse(args, data, params_pred)
    return {
        "model": model_name,
        "true_params": true_params,
        "pred_params": params_pred,
        "true_thickness": true_thickness,
        "pred_thickness": pred_thickness,
        "param_mae": float(np.mean(np.abs(params_pred - true_params))),
        "thickness_mae_nm": float(np.mean(np.abs(pred_thickness - true_thickness))),
        "spectrum_mse": mse,
        "recon": recon,
        "train_time_sec": train_time,
        "param_names": spec["param_names"],
    }


def evaluate_baseline(args, data):
    baseline = np.tile(data["spec"]["baseline"], (len(data["test"][1]), 1)).astype(np.float32)
    return evaluate_predictions(args, data, baseline, data["spec"]["baseline_name"])


def summary_row(args, data, baseline, nn, pinn):
    stats = per_param_stats(data, baseline, nn, pinn)
    return {
        "task": args.task,
        "design_profile_mode": args.design_profile_mode,
        "num_periods": args.num_periods,
        "num_layers": 2 * args.num_periods,
        "num_segments": args.num_segments if args.task == "segmented_process_error" else "",
        "output_dim": data["output_dim"],
        "design_sio2": args.design_sio2,
        "design_tio2": args.design_tio2,
        "scale_min": args.scale_min,
        "scale_max": args.scale_max,
        "drift_min": args.drift_min,
        "drift_max": args.drift_max,
        "alpha": args.alpha,
        "warmup_epochs": args.warmup_epochs,
        "baseline_param_mae": baseline["param_mae"],
        "nn_param_mae": nn["param_mae"],
        "pinn_param_mae": pinn["param_mae"],
        "baseline_thickness_mae_nm": baseline["thickness_mae_nm"],
        "nn_thickness_mae_nm": nn["thickness_mae_nm"],
        "pinn_thickness_mae_nm": pinn["thickness_mae_nm"],
        "nn_improvement_vs_baseline_thickness": baseline["thickness_mae_nm"] - nn["thickness_mae_nm"],
        "pinn_improvement_vs_baseline_thickness": baseline["thickness_mae_nm"] - pinn["thickness_mae_nm"],
        "pinn_improvement_vs_nn_thickness": nn["thickness_mae_nm"] - pinn["thickness_mae_nm"],
        "baseline_spectrum_mse": baseline["spectrum_mse"],
        "nn_spectrum_mse": nn["spectrum_mse"],
        "pinn_spectrum_mse": pinn["spectrum_mse"],
        "nn_mean_corr": safe_nanmean([row["nn_corr"] for row in stats]),
        "pinn_mean_corr": safe_nanmean([row["pinn_corr"] for row in stats]),
        "nn_mean_pred_std_ratio": safe_nanmean([row["nn_pred_std_ratio"] for row in stats]),
        "pinn_mean_pred_std_ratio": safe_nanmean([row["pinn_pred_std_ratio"] for row in stats]),
    }


def per_param_stats(data, baseline, nn, pinn):
    true = baseline["true_params"]
    rows = []
    for idx, name in enumerate(data["spec"]["param_names"]):
        true_std = float(np.std(true[:, idx]))
        nn_std = float(np.std(nn["pred_params"][:, idx]))
        pinn_std = float(np.std(pinn["pred_params"][:, idx]))
        baseline_mae = float(np.mean(np.abs(baseline["pred_params"][:, idx] - true[:, idx])))
        nn_mae = float(np.mean(np.abs(nn["pred_params"][:, idx] - true[:, idx])))
        pinn_mae = float(np.mean(np.abs(pinn["pred_params"][:, idx] - true[:, idx])))
        rows.append(
            {
                "param_name": name,
                "param_type": data["spec"]["param_types"][idx],
                "true_mean": float(np.mean(true[:, idx])),
                "true_std": true_std,
                "baseline_pred_mean": float(np.mean(baseline["pred_params"][:, idx])),
                "nn_pred_mean": float(np.mean(nn["pred_params"][:, idx])),
                "pinn_pred_mean": float(np.mean(pinn["pred_params"][:, idx])),
                "baseline_mae": baseline_mae,
                "nn_mae": nn_mae,
                "pinn_mae": pinn_mae,
                "nn_improvement_vs_baseline": baseline_mae - nn_mae,
                "pinn_improvement_vs_baseline": baseline_mae - pinn_mae,
                "nn_corr": safe_pearson_corr(true[:, idx], nn["pred_params"][:, idx]),
                "pinn_corr": safe_pearson_corr(true[:, idx], pinn["pred_params"][:, idx]),
                "nn_pred_std": nn_std,
                "pinn_pred_std": pinn_std,
                "nn_pred_std_ratio": nn_std / true_std if true_std > 1e-12 else np.nan,
                "pinn_pred_std_ratio": pinn_std / true_std if true_std > 1e-12 else np.nan,
                "nn_bias": float(np.mean(nn["pred_params"][:, idx] - true[:, idx])),
                "pinn_bias": float(np.mean(pinn["pred_params"][:, idx] - true[:, idx])),
            }
        )
    return rows


def per_layer_mae_rows(args, baseline, nn, pinn):
    rows = []
    materials = build_layer_materials(args.num_periods)
    true = baseline["true_thickness"]
    segment_ranges = build_segment_period_ranges(args.num_periods, args.num_segments) if args.task == "segmented_process_error" else []
    for idx, material in enumerate(materials):
        period_index = idx // 2 + 1
        segment_index = ""
        if segment_ranges:
            for seg_idx, (start_period, end_period) in enumerate(segment_ranges):
                if start_period <= period_index <= end_period:
                    segment_index = seg_idx + 1
                    break
        rows.append(
            {
                "layer_index": idx + 1,
                "period_index": period_index,
                "segment_index": segment_index,
                "material": material,
                "baseline_mae_nm": float(np.mean(np.abs(baseline["pred_thickness"][:, idx] - true[:, idx]))),
                "nn_mae_nm": float(np.mean(np.abs(nn["pred_thickness"][:, idx] - true[:, idx]))),
                "pinn_mae_nm": float(np.mean(np.abs(pinn["pred_thickness"][:, idx] - true[:, idx]))),
            }
        )
    return rows


def predictions_raw_rows(data, baseline, nn, pinn):
    rows = []
    names = data["spec"]["param_names"]
    true = baseline["true_params"]
    for idx in range(len(true)):
        row = {"sample_index": idx}
        for pidx, name in enumerate(names):
            row[f"true_{name}"] = float(true[idx, pidx])
            row[f"baseline_{name}"] = float(baseline["pred_params"][idx, pidx])
            row[f"nn_{name}"] = float(nn["pred_params"][idx, pidx])
            row[f"pinn_{name}"] = float(pinn["pred_params"][idx, pidx])
        row["baseline_thickness_mae_nm"] = float(np.mean(np.abs(baseline["pred_thickness"][idx] - baseline["true_thickness"][idx])))
        row["nn_thickness_mae_nm"] = float(np.mean(np.abs(nn["pred_thickness"][idx] - nn["true_thickness"][idx])))
        row["pinn_thickness_mae_nm"] = float(np.mean(np.abs(pinn["pred_thickness"][idx] - pinn["true_thickness"][idx])))
        rows.append(row)
    return rows


def bar_plot(labels, values_list, names, ylabel, title, path):
    x = np.arange(len(labels))
    width = 0.8 / len(values_list)
    plt.figure(figsize=(max(6, len(labels) * 1.1), 4.5))
    for idx, values in enumerate(values_list):
        plt.bar(x + (idx - (len(values_list) - 1) / 2) * width, values, width, label=names[idx])
    plt.xticks(x, labels, rotation=30, ha="right")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def save_plots(args, data, baseline, nn, pinn, output_dir):
    output_dir = Path(output_dir)
    summary_values = [baseline["thickness_mae_nm"], nn["thickness_mae_nm"], pinn["thickness_mae_nm"]]
    bar_plot(["baseline", "NN", "PINN"], [summary_values], ["thickness MAE"], "MAE (nm)", "Thickness MAE", output_dir / "baseline_vs_nn_pinn_thickness_mae.png")

    stats = per_param_stats(data, baseline, nn, pinn)
    labels = [row["param_name"] for row in stats]
    bar_plot(
        labels,
        [[row["baseline_mae"] for row in stats], [row["nn_mae"] for row in stats], [row["pinn_mae"] for row in stats]],
        ["baseline", "NN", "PINN"],
        "parameter MAE",
        "Per-parameter MAE",
        output_dir / "per_param_mae.png",
    )
    bar_plot(
        labels,
        [[row["nn_pred_std_ratio"] for row in stats], [row["pinn_pred_std_ratio"] for row in stats]],
        ["NN", "PINN"],
        "pred std / true std",
        "Prediction std ratio",
        output_dir / "pred_std_ratio.png",
    )
    bar_plot(
        labels,
        [[row["nn_corr"] for row in stats], [row["pinn_corr"] for row in stats]],
        ["NN", "PINN"],
        "Pearson correlation",
        "Parameter correlation",
        output_dir / "param_corr.png",
    )

    layer_rows = per_layer_mae_rows(args, baseline, nn, pinn)
    x = [row["layer_index"] for row in layer_rows]
    plt.figure(figsize=(9, 4.5))
    plt.plot(x, [row["baseline_mae_nm"] for row in layer_rows], label="baseline")
    plt.plot(x, [row["nn_mae_nm"] for row in layer_rows], label="NN")
    plt.plot(x, [row["pinn_mae_nm"] for row in layer_rows], label="PINN")
    plt.xlabel("layer index")
    plt.ylabel("MAE (nm)")
    plt.title("Per-layer thickness MAE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "per_layer_mae.png", dpi=200)
    plt.close()

    true = baseline["true_params"]
    ncols = min(2, data["output_dim"])
    nrows = int(np.ceil(data["output_dim"] / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows), squeeze=False)
    for idx, name in enumerate(data["spec"]["param_names"]):
        ax = axes[idx // ncols][idx % ncols]
        ax.scatter(true[:, idx], nn["pred_params"][:, idx], s=10, alpha=0.5, label="NN")
        ax.scatter(true[:, idx], pinn["pred_params"][:, idx], s=10, alpha=0.5, label="PINN")
        lo = min(true[:, idx].min(), nn["pred_params"][:, idx].min(), pinn["pred_params"][:, idx].min())
        hi = max(true[:, idx].max(), nn["pred_params"][:, idx].max(), pinn["pred_params"][:, idx].max())
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1)
        ax.set_title(name)
        ax.set_xlabel("true")
        ax.set_ylabel("pred")
        ax.legend()
    for idx in range(data["output_dim"], nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")
    fig.tight_layout()
    fig.savefig(output_dir / "param_prediction_scatter.png", dpi=200)
    plt.close(fig)

    spectra, _ = data["test"]
    wavelength = data["wavelength"].detach().cpu().numpy()
    sample_indices = np.linspace(0, len(spectra) - 1, min(3, len(spectra)), dtype=int)
    fig, axes = plt.subplots(len(sample_indices), 2, figsize=(10, 3.2 * len(sample_indices)), squeeze=False)
    for row_idx, sample_idx in enumerate(sample_indices):
        inp = spectra[sample_idx]
        axes[row_idx][0].plot(wavelength, inp, label="R_input")
        axes[row_idx][0].plot(wavelength, nn["recon"][sample_idx], label="R_recon_NN")
        axes[row_idx][0].plot(wavelength, pinn["recon"][sample_idx], label="R_recon_PINN")
        axes[row_idx][0].set_ylabel("R")
        axes[row_idx][0].legend()
        axes[row_idx][1].plot(wavelength, nn["recon"][sample_idx] - inp, label="NN residual")
        axes[row_idx][1].plot(wavelength, pinn["recon"][sample_idx] - inp, label="PINN residual")
        axes[row_idx][1].set_ylabel("residual")
        axes[row_idx][1].legend()
    axes[-1][0].set_xlabel("wavelength (nm)")
    axes[-1][1].set_xlabel("wavelength (nm)")
    fig.tight_layout()
    fig.savefig(output_dir / "reconstruction_with_residual.png", dpi=200)
    plt.close(fig)


def save_task_outputs(args, data, baseline, nn, pinn, output_dir):
    output_dir = Path(output_dir)
    summary = summary_row(args, data, baseline, nn, pinn)
    write_csv(output_dir / "summary.csv", [summary], list(summary.keys()))
    param_rows = per_param_stats(data, baseline, nn, pinn)
    write_csv(output_dir / "per_param_stats.csv", param_rows, list(param_rows[0].keys()))
    layer_rows = per_layer_mae_rows(args, baseline, nn, pinn)
    write_csv(output_dir / "per_layer_mae.csv", layer_rows, list(layer_rows[0].keys()))
    raw_rows = predictions_raw_rows(data, baseline, nn, pinn)
    write_csv(output_dir / "predictions_raw.csv", raw_rows, list(raw_rows[0].keys()))
    save_plots(args, data, baseline, nn, pinn, output_dir)
    return summary


def save_config(args, data, output_dir):
    config = {
        "task": args.task,
        "design_profile_mode": args.design_profile_mode,
        "num_periods": args.num_periods,
        "num_layers": 2 * args.num_periods,
        "num_segments": args.num_segments if args.task == "segmented_process_error" else "",
        "output_dim": data["output_dim"],
        "design_sio2": args.design_sio2,
        "design_tio2": args.design_tio2,
        "chirp_sio2_start": args.chirp_sio2_start,
        "chirp_sio2_end": args.chirp_sio2_end,
        "chirp_tio2_start": args.chirp_tio2_start,
        "chirp_tio2_end": args.chirp_tio2_end,
        "profile_sio2_min": args.profile_sio2_min,
        "profile_sio2_max": args.profile_sio2_max,
        "profile_tio2_min": args.profile_tio2_min,
        "profile_tio2_max": args.profile_tio2_max,
        "profile_seed": args.profile_seed,
        "design_profile_csv": "design_profile.csv",
        "scale_min": args.scale_min,
        "scale_max": args.scale_max,
        "drift_min": args.drift_min,
        "drift_max": args.drift_max,
        "num_samples": args.num_samples,
        "num_points": args.num_points,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "alpha": args.alpha,
        "warmup_epochs": args.warmup_epochs,
        "normalization": "per-parameter min/max",
        "material_dir": args.material_dir,
        "results_dir": args.results_dir,
        "device": args.device,
        "seed": args.seed,
    }
    with (Path(output_dir) / "config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)


def save_design_profile(data, output_dir):
    output_dir = Path(output_dir)
    profile = data["design_profile"]
    rows = []
    for idx, (sio2, tio2) in enumerate(profile, start=1):
        rows.append({"period_index": idx, "sio2_design_nm": float(sio2), "tio2_design_nm": float(tio2)})
    write_csv(output_dir / "design_profile.csv", rows, ["period_index", "sio2_design_nm", "tio2_design_nm"])

    plt.figure(figsize=(8, 4.5))
    x = [row["period_index"] for row in rows]
    plt.plot(x, [row["sio2_design_nm"] for row in rows], marker="o", markersize=3, label="SiO2 design")
    plt.plot(x, [row["tio2_design_nm"] for row in rows], marker="o", markersize=3, label="TiO2 design")
    plt.xlabel("period index")
    plt.ylabel("design thickness (nm)")
    plt.title("Design thickness profile")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "design_profile.png", dpi=200)
    plt.close()


def run_single_task(args):
    data = generate_dataset(args)
    output_name = getattr(args, "output_subdir", f"task_{args.task}")
    output_dir = Path(args.results_dir) / output_name
    model_dir = output_dir / "models"
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    save_config(args, data, output_dir)
    save_design_profile(data, output_dir)

    nn_path = model_dir / "nn.pt"
    pinn_path = model_dir / f"pinn_alpha_{alpha_tag(args.alpha)}.pt"
    nn_time, pinn_time = 0.0, 0.0
    if args.retrain or not nn_path.exists():
        start = time.time()
        train_model(args, data, nn_path, None, args.seed + 11, output_dir)
        nn_time = time.time() - start
    if args.retrain or not pinn_path.exists():
        start = time.time()
        train_model(args, data, pinn_path, args.alpha, args.seed + 1011, output_dir)
        pinn_time = time.time() - start

    baseline = evaluate_baseline(args, data)
    nn = evaluate_predictions(args, data, predict_model(args, data, nn_path), "MLP-NN", nn_time)
    pinn = evaluate_predictions(args, data, predict_model(args, data, pinn_path), "MLP-PINN", pinn_time)
    summary = save_task_outputs(args, data, baseline, nn, pinn, output_dir)
    return output_dir, summary


def plot_segment_sweep(rows, key, ylabel, title, output_path):
    segments = [row["num_segments"] for row in rows]
    x = np.arange(len(segments))
    plt.figure(figsize=(7, 4.5))
    if key == "mae":
        specs = [
            ("baseline_thickness_mae_nm", "baseline"),
            ("nn_thickness_mae_nm", "NN"),
            ("pinn_thickness_mae_nm", "PINN"),
        ]
    elif key == "improvement":
        specs = [
            ("nn_improvement_vs_baseline_thickness", "NN"),
            ("pinn_improvement_vs_baseline_thickness", "PINN"),
        ]
    elif key == "corr":
        specs = [("nn_mean_corr", "NN"), ("pinn_mean_corr", "PINN")]
    else:
        specs = [("nn_mean_pred_std_ratio", "NN"), ("pinn_mean_pred_std_ratio", "PINN")]
    width = 0.8 / len(specs)
    for idx, (field, label) in enumerate(specs):
        plt.bar(x + (idx - (len(specs) - 1) / 2) * width, [row[field] for row in rows], width, label=label)
    plt.xticks(x, segments)
    plt.xlabel("num_segments")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def run_segment_sweep(args):
    rows = []
    for count in [int(item.strip()) for item in args.segment_counts.split(",") if item.strip()]:
        sub_args = argparse.Namespace(**vars(args))
        sub_args.task = "segmented_process_error"
        sub_args.num_segments = count
        sub_args.output_subdir = f"segments_{count}"
        _, summary = run_single_task(sub_args)
        rows.append(summary)
    output_dir = Path(args.results_dir)
    write_csv(output_dir / "segmented_process_error_sweep_summary.csv", rows, list(rows[0].keys()))
    plot_segment_sweep(
        rows,
        "mae",
        "thickness MAE (nm)",
        "Segmented process error sweep: thickness MAE",
        output_dir / "segmented_process_error_sweep_thickness_mae.png",
    )
    plot_segment_sweep(
        rows,
        "improvement",
        "MAE improvement (nm)",
        "Segmented process error sweep: improvement",
        output_dir / "segmented_process_error_sweep_improvement.png",
    )
    plot_segment_sweep(
        rows,
        "corr",
        "mean Pearson correlation",
        "Segmented process error sweep: correlation",
        output_dir / "segmented_process_error_sweep_corr.png",
    )
    plot_segment_sweep(
        rows,
        "std",
        "mean pred std / true std",
        "Segmented process error sweep: std ratio",
        output_dir / "segmented_process_error_sweep_std_ratio.png",
    )
    return output_dir, rows


def plot_task_sweep(rows, key, ylabel, title, output_path):
    tasks = [row["task"] for row in rows]
    x = np.arange(len(tasks))
    plt.figure(figsize=(7, 4.5))
    if key == "mae":
        specs = [
            ("baseline_thickness_mae_nm", "baseline"),
            ("nn_thickness_mae_nm", "NN"),
            ("pinn_thickness_mae_nm", "PINN"),
        ]
    elif key == "improvement":
        specs = [
            ("nn_improvement_vs_baseline_thickness", "NN"),
            ("pinn_improvement_vs_baseline_thickness", "PINN"),
        ]
    elif key == "corr":
        specs = [("nn_mean_corr", "NN"), ("pinn_mean_corr", "PINN")]
    else:
        specs = [("nn_mean_pred_std_ratio", "NN"), ("pinn_mean_pred_std_ratio", "PINN")]
    width = 0.8 / len(specs)
    for idx, (field, label) in enumerate(specs):
        plt.bar(x + (idx - (len(specs) - 1) / 2) * width, [row[field] for row in rows], width, label=label)
    plt.xticks(x, tasks)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def run_task_sweep(args):
    rows = []
    for task in [item.strip() for item in args.tasks.split(",") if item.strip()]:
        sub_args = argparse.Namespace(**vars(args))
        sub_args.task = task
        apply_task_defaults(sub_args)
        _, summary = run_single_task(sub_args)
        rows.append(summary)
    output_dir = Path(args.results_dir)
    write_csv(output_dir / "stage7_task_sweep_summary.csv", rows, list(rows[0].keys()))
    plot_task_sweep(rows, "mae", "thickness MAE (nm)", "Stage 7 task sweep: thickness MAE", output_dir / "stage7_task_sweep_thickness_mae.png")
    plot_task_sweep(rows, "improvement", "MAE improvement (nm)", "Stage 7 task sweep: improvement", output_dir / "stage7_task_sweep_improvement.png")
    plot_task_sweep(rows, "corr", "mean Pearson correlation", "Stage 7 task sweep: correlation", output_dir / "stage7_task_sweep_corr.png")
    plot_task_sweep(rows, "std", "mean pred std / true std", "Stage 7 task sweep: std ratio", output_dir / "stage7_task_sweep_std_ratio.png")
    return output_dir, rows


def plot_design_profile_sweep(rows, key, ylabel, title, output_path):
    labels = [f"{row['design_profile_mode']}\n{row['task']}" for row in rows]
    x = np.arange(len(labels))
    plt.figure(figsize=(max(8, len(labels) * 1.2), 4.8))
    if key == "mae":
        specs = [
            ("baseline_thickness_mae_nm", "baseline"),
            ("nn_thickness_mae_nm", "NN"),
            ("pinn_thickness_mae_nm", "PINN"),
        ]
    elif key == "improvement":
        specs = [
            ("nn_improvement_vs_baseline_thickness", "NN"),
            ("pinn_improvement_vs_baseline_thickness", "PINN"),
        ]
    elif key == "corr":
        specs = [("nn_mean_corr", "NN"), ("pinn_mean_corr", "PINN")]
    else:
        specs = [("nn_mean_pred_std_ratio", "NN"), ("pinn_mean_pred_std_ratio", "PINN")]
    width = 0.8 / len(specs)
    for idx, (field, label) in enumerate(specs):
        plt.bar(x + (idx - (len(specs) - 1) / 2) * width, [row[field] for row in rows], width, label=label)
    plt.xticks(x, labels, rotation=30, ha="right")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def run_design_profile_sweep(args):
    rows = []
    modes = [item.strip() for item in args.design_profile_modes.split(",") if item.strip()]
    tasks = [item.strip() for item in args.tasks.split(",") if item.strip()]
    for mode in modes:
        for task in tasks:
            sub_args = argparse.Namespace(**vars(args))
            sub_args.design_profile_mode = mode
            sub_args.task = task
            apply_task_defaults(sub_args)
            sub_args.output_subdir = f"profile_{mode}/task_{task}"
            _, summary = run_single_task(sub_args)
            rows.append(summary)
    output_dir = Path(args.results_dir)
    write_csv(output_dir / "design_profile_sweep_summary.csv", rows, list(rows[0].keys()))
    plot_design_profile_sweep(
        rows,
        "mae",
        "thickness MAE (nm)",
        "Design profile sweep: thickness MAE",
        output_dir / "design_profile_sweep_thickness_mae.png",
    )
    plot_design_profile_sweep(
        rows,
        "improvement",
        "MAE improvement (nm)",
        "Design profile sweep: improvement",
        output_dir / "design_profile_sweep_improvement.png",
    )
    plot_design_profile_sweep(
        rows,
        "corr",
        "mean Pearson correlation",
        "Design profile sweep: correlation",
        output_dir / "design_profile_sweep_corr.png",
    )
    plot_design_profile_sweep(
        rows,
        "std",
        "mean pred std / true std",
        "Design profile sweep: std ratio",
        output_dir / "design_profile_sweep_std_ratio.png",
    )
    return output_dir, rows


def alpha_dir_name(alpha):
    return f"alpha_{alpha:g}".replace(".", "p")


def parse_float_list(text):
    return [float(item.strip()) for item in str(text).split(",") if item.strip()]


def alpha_sweep_row(summary, alpha):
    row = {
        "design_profile_mode": summary["design_profile_mode"],
        "task": summary["task"],
        "alpha": alpha,
        "num_periods": summary["num_periods"],
        "num_layers": summary["num_layers"],
        "num_segments": summary["num_segments"],
        "output_dim": summary["output_dim"],
        "baseline_thickness_mae_nm": summary["baseline_thickness_mae_nm"],
        "nn_thickness_mae_nm": summary["nn_thickness_mae_nm"],
        "pinn_thickness_mae_nm": summary["pinn_thickness_mae_nm"],
        "pinn_improvement_vs_baseline_thickness": summary["pinn_improvement_vs_baseline_thickness"],
        "pinn_improvement_vs_nn_thickness": summary["pinn_improvement_vs_nn_thickness"],
        "baseline_spectrum_mse": summary["baseline_spectrum_mse"],
        "nn_spectrum_mse": summary["nn_spectrum_mse"],
        "pinn_spectrum_mse": summary["pinn_spectrum_mse"],
        "nn_mean_corr": summary["nn_mean_corr"],
        "pinn_mean_corr": summary["pinn_mean_corr"],
        "nn_mean_pred_std_ratio": summary["nn_mean_pred_std_ratio"],
        "pinn_mean_pred_std_ratio": summary["pinn_mean_pred_std_ratio"],
    }
    row["pinn_collapsed"] = bool(np.isfinite(row["pinn_mean_pred_std_ratio"]) and row["pinn_mean_pred_std_ratio"] < 0.05)
    return row


def plot_alpha_sweep(rows, key, ylabel, title, output_path):
    labels = [f"{row['task']}\n{row['alpha']:g}" for row in rows]
    x = np.arange(len(labels))
    plt.figure(figsize=(max(8, len(labels) * 1.0), 4.8))
    if key == "mae":
        specs = [
            ("baseline_thickness_mae_nm", "baseline"),
            ("nn_thickness_mae_nm", "NN"),
            ("pinn_thickness_mae_nm", "PINN"),
        ]
    elif key == "improvement":
        specs = [("pinn_improvement_vs_baseline_thickness", "PINN")]
    elif key == "corr":
        specs = [("pinn_mean_corr", "PINN")]
    elif key == "std":
        specs = [("pinn_mean_pred_std_ratio", "PINN")]
    else:
        specs = [("pinn_spectrum_mse", "PINN")]
    width = 0.8 / len(specs)
    for idx, (field, label) in enumerate(specs):
        plt.bar(x + (idx - (len(specs) - 1) / 2) * width, [row[field] for row in rows], width, label=label)
    plt.xticks(x, labels, rotation=30, ha="right")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def run_alpha_sweep(args):
    rows = []
    alphas = parse_float_list(args.alpha_values)
    tasks = [item.strip() for item in args.tasks.split(",") if item.strip()]
    root = Path(args.results_dir)
    for task in tasks:
        sub_args = argparse.Namespace(**vars(args))
        sub_args.task = task
        apply_task_defaults(sub_args)
        data = generate_dataset(sub_args)
        task_dir = root / f"task_{task}"
        nn_dir = task_dir / "nn"
        nn_dir.mkdir(parents=True, exist_ok=True)
        save_config(sub_args, data, nn_dir)
        save_design_profile(data, nn_dir)

        nn_path = nn_dir / "nn.pt"
        nn_time = 0.0
        if args.retrain or not nn_path.exists():
            start = time.time()
            train_model(sub_args, data, nn_path, None, sub_args.seed + 11, nn_dir)
            nn_time = time.time() - start
        baseline = evaluate_baseline(sub_args, data)
        nn = evaluate_predictions(sub_args, data, predict_model(sub_args, data, nn_path), "MLP-NN", nn_time)

        for alpha in alphas:
            alpha_args = argparse.Namespace(**vars(sub_args))
            alpha_args.alpha = alpha
            alpha_dir = task_dir / alpha_dir_name(alpha)
            alpha_dir.mkdir(parents=True, exist_ok=True)
            save_config(alpha_args, data, alpha_dir)
            save_design_profile(data, alpha_dir)
            pinn_path = alpha_dir / f"pinn_alpha_{alpha_tag(alpha)}.pt"
            pinn_time = 0.0
            if args.retrain or not pinn_path.exists():
                start = time.time()
                train_model(alpha_args, data, pinn_path, alpha, alpha_args.seed + 1011 + int(abs(alpha) * 1e9), alpha_dir)
                pinn_time = time.time() - start
            pinn = evaluate_predictions(alpha_args, data, predict_model(alpha_args, data, pinn_path), "MLP-PINN", pinn_time)
            summary = save_task_outputs(alpha_args, data, baseline, nn, pinn, alpha_dir)
            rows.append(alpha_sweep_row(summary, alpha))

    root.mkdir(parents=True, exist_ok=True)
    write_csv(root / "alpha_sweep_summary.csv", rows, list(rows[0].keys()))
    plot_alpha_sweep(rows, "mae", "thickness MAE (nm)", "PINN alpha sweep: thickness MAE", root / "alpha_sweep_thickness_mae.png")
    plot_alpha_sweep(rows, "improvement", "improvement vs baseline (nm)", "PINN alpha sweep: improvement", root / "alpha_sweep_improvement.png")
    plot_alpha_sweep(rows, "corr", "PINN mean Pearson correlation", "PINN alpha sweep: correlation", root / "alpha_sweep_corr.png")
    plot_alpha_sweep(rows, "std", "PINN mean pred std / true std", "PINN alpha sweep: std ratio", root / "alpha_sweep_std_ratio.png")
    plot_alpha_sweep(rows, "mse", "PINN spectrum MSE", "PINN alpha sweep: spectrum MSE", root / "alpha_sweep_spectrum_mse.png")
    return root, rows


def debug_expansion(args):
    spec = task_spec(args)
    params = spec["baseline"].reshape(1, -1).astype(np.float32)
    design_profile = build_design_profile(args)
    if args.task == "material_scale":
        print("task = material_scale")
        print("params = [s_SiO2, s_TiO2]")
    elif args.task == "linear_drift":
        print("task = linear_drift")
        print("params = [s_SiO2, s_TiO2, a_SiO2, a_TiO2]")
        print("x_i range = -1 to 1")
    else:
        print("task = segmented_process_error")
        print(f"num_periods = {args.num_periods}")
        print(f"num_segments = {args.num_segments}")
        print(f"output_dim = {2 * args.num_segments}")
        print(f"segment period ranges = {build_segment_period_ranges(args.num_periods, args.num_segments)}")
        print("params = [s_SiO2_seg1, s_TiO2_seg1, ...]")
    print(f"design_profile_mode = {args.design_profile_mode}")
    print(f"num_layers = {2 * args.num_periods}")
    print("design profile first periods =")
    for idx in range(min(5, args.num_periods)):
        print(idx + 1, float(design_profile[idx, 0]), float(design_profile[idx, 1]))
    print("design profile last periods =")
    for idx in range(max(0, args.num_periods - 5), args.num_periods):
        print(idx + 1, float(design_profile[idx, 0]), float(design_profile[idx, 1]))
    thickness = expand_process_params(params, args.task, design_profile)[0]
    materials = build_layer_materials(args.num_periods)
    print(f"param_values = {dict(zip(spec['param_names'], params[0].tolist()))}")
    print(f"expanded thickness length = {len(thickness)}")
    print("first layers =")
    ranges = build_segment_period_ranges(args.num_periods, args.num_segments) if args.task == "segmented_process_error" else []
    for idx in range(min(10, len(thickness))):
        period = idx // 2 + 1
        segment = ""
        for seg_idx, (start, end) in enumerate(ranges):
            if start <= period <= end:
                segment = f"segment={seg_idx + 1}"
                break
        design_value = design_profile[period - 1, 0 if materials[idx] == "SiO2" else 1]
        print(idx + 1, materials[idx], f"period={period}", segment, f"design={float(design_value):g}", f"actual={float(thickness[idx]):g}")
    print("last layers =")
    for idx in range(max(0, len(thickness) - 10), len(thickness)):
        period = idx // 2 + 1
        segment = ""
        for seg_idx, (start, end) in enumerate(ranges):
            if start <= period <= end:
                segment = f"segment={seg_idx + 1}"
                break
        design_value = design_profile[period - 1, 0 if materials[idx] == "SiO2" else 1]
        print(idx + 1, materials[idx], f"period={period}", segment, f"design={float(design_value):g}", f"actual={float(thickness[idx]):g}")


def apply_task_defaults(args):
    if args.scale_min_user is None:
        args.scale_min = 0.90 if args.task == "material_scale" else 0.95
    else:
        args.scale_min = args.scale_min_user
    if args.scale_max_user is None:
        args.scale_max = 1.10 if args.task == "material_scale" else 1.05
    else:
        args.scale_max = args.scale_max_user


def main():
    parser = argparse.ArgumentParser(description="Stage 7: process-error inversion for 100-layer films.")
    parser.add_argument(
        "--task",
        type=str,
        default="material_scale",
        choices=["material_scale", "linear_drift", "segmented_process_error"],
    )
    parser.add_argument("--results-dir", type=str, default="results/stage7_process_error")
    parser.add_argument("--material-dir", type=str, default="materials")
    parser.add_argument("--num-periods", type=int, default=50)
    parser.add_argument("--num-segments", type=int, default=5)
    parser.add_argument(
        "--design-profile-mode",
        type=str,
        default="periodic",
        choices=["periodic", "chirped", "random_filter_like"],
    )
    parser.add_argument("--design-sio2", type=float, default=100.0)
    parser.add_argument("--design-tio2", type=float, default=150.0)
    parser.add_argument("--chirp-sio2-start", type=float, default=80.0)
    parser.add_argument("--chirp-sio2-end", type=float, default=120.0)
    parser.add_argument("--chirp-tio2-start", type=float, default=120.0)
    parser.add_argument("--chirp-tio2-end", type=float, default=180.0)
    parser.add_argument("--profile-sio2-min", type=float, default=70.0)
    parser.add_argument("--profile-sio2-max", type=float, default=130.0)
    parser.add_argument("--profile-tio2-min", type=float, default=100.0)
    parser.add_argument("--profile-tio2-max", type=float, default=200.0)
    parser.add_argument("--profile-seed", type=int, default=42)
    parser.add_argument("--scale-min", type=float, default=None)
    parser.add_argument("--scale-max", type=float, default=None)
    parser.add_argument("--drift-min", type=float, default=-0.05)
    parser.add_argument("--drift-max", type=float, default=0.05)
    parser.add_argument("--num-samples", type=int, default=10000)
    parser.add_argument("--num-points", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--alpha", type=float, default=1e-3)
    parser.add_argument("--warmup-epochs", type=int, default=20)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sim-batch-size", type=int, default=256)
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--debug-expansion-only", action="store_true")
    parser.add_argument("--run-task-sweep", action="store_true")
    parser.add_argument("--run-segment-sweep", action="store_true")
    parser.add_argument("--run-design-profile-sweep", action="store_true")
    parser.add_argument("--run-alpha-sweep", action="store_true")
    parser.add_argument("--tasks", type=str, default="material_scale,linear_drift")
    parser.add_argument("--segment-counts", type=str, default="2,5,10")
    parser.add_argument("--design-profile-modes", type=str, default="periodic,chirped,random_filter_like")
    parser.add_argument("--alpha-values", type=str, default="0,1e-6,1e-5,1e-4,1e-3")
    args = parser.parse_args()
    args.scale_min_user = args.scale_min
    args.scale_max_user = args.scale_max
    apply_task_defaults(args)

    if args.debug_expansion_only:
        debug_expansion(args)
        return

    if args.run_alpha_sweep:
        output_dir, _ = run_alpha_sweep(args)
        print("Stage 7 alpha sweep finished.")
        print(f"Results directory: {output_dir}")
        return

    if args.run_design_profile_sweep:
        output_dir, _ = run_design_profile_sweep(args)
        print("Stage 7 design profile sweep finished.")
        print(f"Results directory: {output_dir}")
        return

    if args.run_task_sweep:
        output_dir, _ = run_task_sweep(args)
        print("Stage 7 task sweep finished.")
        print(f"Results directory: {output_dir}")
        return

    if args.run_segment_sweep:
        output_dir, _ = run_segment_sweep(args)
        print("Stage 7 segmented process-error sweep finished.")
        print(f"Results directory: {output_dir}")
        return

    output_dir, _ = run_single_task(args)
    print("Stage 7 process-error experiment finished.")
    print(f"Results directory: {output_dir}")


if __name__ == "__main__":
    main()
