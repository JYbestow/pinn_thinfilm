"""Stage 6: segmented-interval random thickness inversion for 100-layer films.

Structure:
    Air / (SiO2 / TiO2)^N / Si

Each segment owns one SiO2/TiO2 thickness pair. The pair is sampled from a
small interval assigned to that segment, then repeated for every period inside
that segment. This tests whether the model learns spectral information beyond
the segment midpoint prior.
"""

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from materials import default_material_dir, load_material_nk
from model import MultiThicknessMLP
from tmm import default_wavelength
from tmm_multilayer import coherent_multilayer_reflectance

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def alpha_tag(alpha):
    return f"{alpha:g}".replace("-", "m").replace(".", "p")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def write_csv(path, rows, fieldnames):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_segment_intervals(text):
    """Parse '50-100,100-150' into [(50.0, 100.0), (100.0, 150.0)]."""
    intervals = []
    for item in str(text).split(","):
        item = item.strip()
        if not item:
            continue
        if "-" not in item:
            raise ValueError(f"Invalid interval '{item}', expected min-max.")
        left, right = item.split("-", 1)
        low, high = float(left), float(right)
        if high <= low:
            raise ValueError(f"Invalid interval '{item}', high must be larger than low.")
        intervals.append((low, high))
    if not intervals:
        raise ValueError("--segment-intervals must contain at least one interval.")
    return intervals


def make_consecutive_intervals(num_segments, interval_start, interval_width):
    """Build consecutive intervals such as 50-100,100-150."""
    intervals = []
    for idx in range(num_segments):
        low = interval_start + idx * interval_width
        high = low + interval_width
        intervals.append((float(low), float(high)))
    return intervals


def make_fixed_range_intervals(num_segments, interval_start, interval_end):
    """Split [interval_start, interval_end] evenly into num_segments intervals."""
    if interval_end <= interval_start:
        raise ValueError("--interval-end must be larger than --interval-start for fixed_range mode.")
    edges = np.linspace(float(interval_start), float(interval_end), num_segments + 1)
    return [(float(edges[idx]), float(edges[idx + 1])) for idx in range(num_segments)]


def build_sweep_intervals(num_segments, args):
    """Build intervals for segment count sweep.

    consecutive and consecutive_width are the old width-based behavior.
    fixed_range keeps all intervals inside [interval_start, interval_end].
    """
    if args.interval_mode in ("consecutive", "consecutive_width"):
        return make_consecutive_intervals(num_segments, args.interval_start, args.interval_width)
    if args.interval_mode == "fixed_range":
        return make_fixed_range_intervals(num_segments, args.interval_start, args.interval_end)
    raise ValueError(f"Unsupported interval_mode: {args.interval_mode}")


def mean_interval_width(intervals):
    return float(np.mean([high - low for low, high in intervals]))


def theoretical_midpoint_mae(intervals):
    return mean_interval_width(intervals) / 4.0


def interval_string(intervals):
    parts = []
    for low, high in intervals:
        parts.append(f"{low:g}-{high:g}")
    return ",".join(parts)


def build_segment_period_ranges(num_periods, num_segments):
    """Evenly assign 1-based period indices to segments."""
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


def build_layer_materials(num_periods):
    return ["SiO2", "TiO2"] * num_periods


def material_to_table_name(material):
    return "TiO2-Rutile" if material == "TiO2" else material


def load_n_list(layer_materials, wavelength, material_dir, device):
    material_dir = Path(material_dir) if material_dir else default_material_dir()
    n_list = [load_material_nk("Air", wavelength, material_dir).to(device)]
    for material in layer_materials:
        n_list.append(load_material_nk(material_to_table_name(material), wavelength, material_dir).to(device))
    n_list.append(load_material_nk("Si", wavelength, material_dir).to(device))
    return n_list


def expand_segmented_thickness(segment_thickness, segment_period_ranges):
    """Expand [batch, 2*num_segments] into [batch, 2*num_periods]."""
    chunks = []
    for seg_idx, (start_period, end_period) in enumerate(segment_period_ranges):
        periods_in_segment = end_period - start_period + 1
        pair = segment_thickness[:, 2 * seg_idx : 2 * seg_idx + 2]
        chunks.append(pair.repeat(1, periods_in_segment))
    return torch.cat(chunks, dim=1)


def segment_midpoints(intervals):
    values = []
    for low, high in intervals:
        midpoint = 0.5 * (low + high)
        values.extend([midpoint, midpoint])
    return np.asarray(values, dtype=np.float32)


def debug_expansion(num_periods, intervals):
    ranges = build_segment_period_ranges(num_periods, len(intervals))
    values = []
    symbols = []
    for idx, (low, high) in enumerate(intervals):
        values.extend([low + 0.25 * (high - low), low + 0.75 * (high - low)])
        symbols.extend([f"d_sio2_seg{idx + 1}", f"d_tio2_seg{idx + 1}"])
    segment_thickness = torch.tensor([values], dtype=torch.float32)
    expanded = expand_segmented_thickness(segment_thickness, ranges)[0].tolist()

    expanded_symbols = []
    for seg_idx, (start_period, end_period) in enumerate(ranges):
        periods_in_segment = end_period - start_period + 1
        expanded_symbols.extend([f"SiO2_seg{seg_idx + 1}", f"TiO2_seg{seg_idx + 1}"] * periods_in_segment)

    print(f"num_periods = {num_periods}")
    print(f"num_segments = {len(intervals)}")
    print(f"segment_intervals = {intervals}")
    print(f"segment_period_ranges = {ranges}")
    print(f"output_dim = {2 * len(intervals)}")
    print(f"expanded_materials length = {2 * num_periods}")
    print(f"expanded_thickness length = {len(expanded)}")
    print("segment_thickness_example_nm =")
    print(dict(zip(symbols, values)))
    print("first_20_material_symbols =")
    print(expanded_symbols[:20])
    print("first_20_thickness_values =")
    print(expanded[:20])


def debug_segment_count_sweep(num_periods, segment_counts, args):
    for num_segments in segment_counts:
        intervals = build_sweep_intervals(num_segments, args)
        ranges = build_segment_period_ranges(num_periods, num_segments)
        print(f"segments={num_segments}:")
        print(f"intervals = {interval_string(intervals)}")
        print(f"interval_width = {mean_interval_width(intervals):g}")
        print(f"output_dim = {2 * num_segments}")
        print(f"period ranges = {ranges}")


def simulate_spectra(wavelength, segment_thickness, n_list, segment_period_ranges, batch_size, device):
    spectra_batches = []
    with torch.no_grad():
        for start in range(0, len(segment_thickness), batch_size):
            seg = torch.from_numpy(segment_thickness[start : start + batch_size]).float().to(device)
            expanded = expand_segmented_thickness(seg, segment_period_ranges)
            spectra = coherent_multilayer_reflectance(wavelength, expanded, n_list)
            spectra_batches.append(spectra.cpu().numpy().astype(np.float32))
    return np.concatenate(spectra_batches, axis=0)


def generate_dataset(args, intervals):
    set_seed(args.seed + len(intervals))
    device = torch.device(args.device)
    num_segments = len(intervals)
    layer_materials = build_layer_materials(args.num_periods)
    segment_period_ranges = build_segment_period_ranges(args.num_periods, num_segments)
    wavelength = default_wavelength(num_points=args.num_points).to(device)
    n_list = load_n_list(layer_materials, wavelength, args.material_dir, device)

    rng = np.random.default_rng(args.seed + num_segments)
    labels = np.zeros((args.num_samples, 2 * num_segments), dtype=np.float32)
    for idx, (low, high) in enumerate(intervals):
        labels[:, 2 * idx] = rng.uniform(low, high, size=args.num_samples)
        labels[:, 2 * idx + 1] = rng.uniform(low, high, size=args.num_samples)

    spectra = simulate_spectra(
        wavelength,
        labels,
        n_list,
        segment_period_ranges,
        args.sim_batch_size,
        device,
    )

    train_idx, temp_idx = train_test_split(np.arange(args.num_samples), test_size=0.3, random_state=args.seed)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, random_state=args.seed)
    return {
        "num_periods": args.num_periods,
        "num_segments": num_segments,
        "num_layers": 2 * args.num_periods,
        "output_dim": 2 * num_segments,
        "segment_intervals": intervals,
        "segment_period_ranges": segment_period_ranges,
        "layer_materials": layer_materials,
        "wavelength": wavelength,
        "n_list": n_list,
        "train": (spectra[train_idx], labels[train_idx]),
        "val": (spectra[val_idx], labels[val_idx]),
        "test": (spectra[test_idx], labels[test_idx]),
    }


def make_loader(spectra, thickness, batch_size, shuffle=False, seed=42):
    dataset = TensorDataset(torch.from_numpy(spectra).float(), torch.from_numpy(thickness).float())
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator if shuffle else None)


def normalize_thickness(thickness, d_min, d_max):
    return (thickness - d_min) / (d_max - d_min)


def make_model(input_dim, output_dim, d_min, d_max, device):
    return MultiThicknessMLP(input_dim=input_dim, d_min=[d_min] * output_dim, d_max=[d_max] * output_dim).to(device)


def save_training_loss(history, output_dir, prefix, warmup_epochs=0):
    if not history:
        return
    output_dir = Path(output_dir)
    fields = list(history[0].keys())
    write_csv(output_dir / f"{prefix}.csv", history, fields)
    plt.figure(figsize=(7, 4))
    if "loss_total" in fields:
        plt.plot([row["epoch"] for row in history], [row["loss_total"] for row in history], label="total")
        plt.plot([row["epoch"] for row in history], [row["loss_thickness"] for row in history], label="thickness")
        plt.plot([row["epoch"] for row in history], [row["loss_spectrum"] for row in history], label="spectrum")
        if warmup_epochs > 0:
            plt.axvline(warmup_epochs, color="k", linestyle="--", linewidth=1, label="warm-up end")
    else:
        plt.plot([row["epoch"] for row in history], [row["train_loss"] for row in history], label="train")
        plt.plot([row["epoch"] for row in history], [row["val_loss"] for row in history], label="val")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.title(prefix)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / f"{prefix}.png", dpi=200)
    plt.close()


def train_model(args, data, model_path, alpha, seed, output_dir):
    set_seed(seed)
    device = torch.device(args.device)
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    spectra_train, thickness_train = data["train"]
    spectra_val, thickness_val = data["val"]
    model = make_model(spectra_train.shape[1], data["output_dim"], args.d_min, args.d_max, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()
    train_loader = make_loader(spectra_train, thickness_train, args.batch_size, shuffle=True, seed=seed)
    val_loader = make_loader(spectra_val, thickness_val, args.batch_size)
    d_min = torch.full((1, data["output_dim"]), args.d_min, dtype=torch.float32, device=device)
    d_max = torch.full((1, data["output_dim"]), args.d_max, dtype=torch.float32, device=device)

    is_pinn = alpha is not None
    best_val = float("inf")
    history = []
    desc = "PINN" if is_pinn else "NN"
    if is_pinn:
        desc += f" alpha={alpha:g} warmup={args.warmup_epochs}"
    start_time = time.perf_counter()
    for epoch in tqdm(range(args.epochs), desc=desc):
        model.train()
        sum_total = 0.0
        sum_thickness = 0.0
        sum_spectrum = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            pred = model(x)
            loss_thickness = criterion(normalize_thickness(pred, d_min, d_max), normalize_thickness(y, d_min, d_max))
            loss = loss_thickness
            loss_spectrum = torch.tensor(0.0, device=device)
            if is_pinn:
                expanded = expand_segmented_thickness(pred, data["segment_period_ranges"])
                recon = coherent_multilayer_reflectance(data["wavelength"], expanded, data["n_list"])
                loss_spectrum = criterion(recon, x)
                if epoch >= args.warmup_epochs:
                    loss = loss_thickness + alpha * loss_spectrum
            loss.backward()
            optimizer.step()
            sum_total += loss.item() * x.size(0)
            sum_thickness += loss_thickness.item() * x.size(0)
            sum_spectrum += loss_spectrum.item() * x.size(0)

        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x)
                val_loss = criterion(normalize_thickness(pred, d_min, d_max), normalize_thickness(y, d_min, d_max))
                if is_pinn and epoch >= args.warmup_epochs:
                    expanded = expand_segmented_thickness(pred, data["segment_period_ranges"])
                    recon = coherent_multilayer_reflectance(data["wavelength"], expanded, data["n_list"])
                    val_loss = val_loss + alpha * criterion(recon, x)
                val_loss_sum += val_loss.item() * x.size(0)
        val_loss_mean = val_loss_sum / len(val_loader.dataset)
        if val_loss_mean < best_val:
            best_val = val_loss_mean
            torch.save(model.state_dict(), model_path)

        n_train = len(train_loader.dataset)
        if is_pinn:
            history.append(
                {
                    "epoch": epoch + 1,
                    "loss_total": sum_total / n_train,
                    "loss_thickness": sum_thickness / n_train,
                    "loss_spectrum": sum_spectrum / n_train,
                }
            )
        else:
            history.append({"epoch": epoch + 1, "train_loss": sum_thickness / n_train, "val_loss": val_loss_mean})

    save_training_loss(history, output_dir, "pinn_loss_components" if is_pinn else "nn_loss", args.warmup_epochs)
    if is_pinn:
        save_training_loss(history, output_dir, "pinn_loss", args.warmup_epochs)
    return time.perf_counter() - start_time


def load_model(args, data, model_path):
    device = torch.device(args.device)
    model = make_model(data["test"][0].shape[1], data["output_dim"], args.d_min, args.d_max, device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model


def spectrum_mse_for_predictions(args, data, pred, spectra):
    device = torch.device(args.device)
    losses = []
    with torch.no_grad():
        for start in range(0, len(pred), args.batch_size):
            p = torch.from_numpy(pred[start : start + args.batch_size]).float().to(device)
            x = torch.from_numpy(spectra[start : start + args.batch_size]).float().to(device)
            expanded = expand_segmented_thickness(p, data["segment_period_ranges"])
            recon = coherent_multilayer_reflectance(data["wavelength"], expanded, data["n_list"])
            losses.append(torch.mean((recon - x) ** 2).cpu())
    return float(torch.stack(losses).mean().item())


def evaluate_predictions(args, data, model_name, pred, true, spectra, train_time=0.0, alpha=""):
    mae_each = np.mean(np.abs(pred - true), axis=0)
    segment_mae = [(mae_each[2 * idx] + mae_each[2 * idx + 1]) / 2.0 for idx in range(data["num_segments"])]
    pred_std = float(pred.std())
    true_std = float(true.std())
    return {
        "model": model_name,
        "alpha": alpha,
        "average_mae_nm": float(mae_each.mean()),
        "max_mae_nm": float(mae_each.max()),
        "max_segment_mae_nm": float(max(segment_mae)),
        "spectrum_mse": spectrum_mse_for_predictions(args, data, pred.astype(np.float32), spectra),
        "pred_mean_nm": float(pred.mean()),
        "pred_std_nm": pred_std,
        "true_mean_nm": float(true.mean()),
        "true_std_nm": true_std,
        "pred_std_over_true_std": pred_std / true_std if true_std > 0 else np.nan,
        "training_time_sec": float(train_time),
        "mae_each": mae_each,
        "pred": pred,
        "true": true,
    }


def evaluate_model(args, data, model_path, model_name, train_time=0.0, alpha=""):
    device = torch.device(args.device)
    spectra, true = data["test"]
    model = load_model(args, data, model_path)
    preds = []
    loader = make_loader(spectra.astype(np.float32), true.astype(np.float32), args.batch_size)
    with torch.no_grad():
        for x, _ in loader:
            preds.append(model(x.to(device)).cpu().numpy())
    pred = np.concatenate(preds, axis=0)
    return evaluate_predictions(args, data, model_name, pred, true, spectra, train_time=train_time, alpha=alpha)


def evaluate_midpoint_baseline(args, data):
    spectra, true = data["test"]
    mid = segment_midpoints(data["segment_intervals"])
    pred = np.repeat(mid.reshape(1, -1), len(true), axis=0)
    return evaluate_predictions(args, data, "segment_midpoint_baseline", pred, true, spectra, train_time=0.0, alpha="")


def metric_row(metrics, data, baseline_mae=None, nn_mae=None):
    row = {
        "model": metrics["model"],
        "alpha": metrics["alpha"],
        "num_periods": data["num_periods"],
        "num_segments": data["num_segments"],
        "num_layers": data["num_layers"],
        "output_dim": data["output_dim"],
        "average_mae_nm": metrics["average_mae_nm"],
        "max_mae_nm": metrics["max_mae_nm"],
        "max_segment_mae_nm": metrics["max_segment_mae_nm"],
        "spectrum_mse": metrics["spectrum_mse"],
        "pred_mean_nm": metrics["pred_mean_nm"],
        "pred_std_nm": metrics["pred_std_nm"],
        "true_mean_nm": metrics["true_mean_nm"],
        "true_std_nm": metrics["true_std_nm"],
        "pred_std_over_true_std": metrics["pred_std_over_true_std"],
        "training_time_sec": metrics["training_time_sec"],
        "midpoint_baseline_mae_nm": baseline_mae if baseline_mae is not None else "",
        "mae_improvement_vs_midpoint_nm": (baseline_mae - metrics["average_mae_nm"]) if baseline_mae is not None else "",
        "mae_improvement_vs_nn_nm": (nn_mae - metrics["average_mae_nm"]) if nn_mae is not None else "",
    }
    for idx in range(data["num_segments"]):
        row[f"segment_{idx + 1}_sio2_mae_nm"] = float(metrics["mae_each"][2 * idx])
        row[f"segment_{idx + 1}_tio2_mae_nm"] = float(metrics["mae_each"][2 * idx + 1])
    return row


def per_output_mae_rows(baseline_metrics, nn_metrics, pinn_metrics, data):
    rows = []
    for idx in range(data["num_segments"]):
        low, high = data["segment_intervals"][idx]
        rows.append(
            {
                "segment": idx + 1,
                "interval_min_nm": low,
                "interval_max_nm": high,
                "period_start": data["segment_period_ranges"][idx][0],
                "period_end": data["segment_period_ranges"][idx][1],
                "baseline_sio2_mae_nm": float(baseline_metrics["mae_each"][2 * idx]),
                "baseline_tio2_mae_nm": float(baseline_metrics["mae_each"][2 * idx + 1]),
                "nn_sio2_mae_nm": float(nn_metrics["mae_each"][2 * idx]),
                "nn_tio2_mae_nm": float(nn_metrics["mae_each"][2 * idx + 1]),
                "pinn_sio2_mae_nm": float(pinn_metrics["mae_each"][2 * idx]),
                "pinn_tio2_mae_nm": float(pinn_metrics["mae_each"][2 * idx + 1]),
            }
        )
    return rows


def pearson_corr(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.std() == 0 or y.std() == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def output_name(output_idx):
    segment_id = output_idx // 2 + 1
    material = "SiO2" if output_idx % 2 == 0 else "TiO2"
    return f"{material}_seg{segment_id}", material, segment_id


def per_output_stats_rows(baseline_metrics, nn_metrics, pinn_metrics, data):
    true = nn_metrics["true"]
    rows = []
    for output_idx in range(data["output_dim"]):
        name, material, segment_id = output_name(output_idx)
        interval_min, interval_max = data["segment_intervals"][segment_id - 1]
        interval_mid = 0.5 * (interval_min + interval_max)
        interval_width = interval_max - interval_min
        true_col = true[:, output_idx]
        nn_col = nn_metrics["pred"][:, output_idx]
        pinn_col = pinn_metrics["pred"][:, output_idx]
        baseline_col = baseline_metrics["pred"][:, output_idx]
        baseline_mae = float(np.mean(np.abs(baseline_col - true_col)))
        nn_mae = float(np.mean(np.abs(nn_col - true_col)))
        pinn_mae = float(np.mean(np.abs(pinn_col - true_col)))
        true_std = float(np.std(true_col))
        nn_std = float(np.std(nn_col))
        pinn_std = float(np.std(pinn_col))
        rows.append(
            {
                "output_name": name,
                "material": material,
                "segment_id": segment_id,
                "interval_min": interval_min,
                "interval_max": interval_max,
                "interval_mid": interval_mid,
                "interval_width": interval_width,
                "baseline_mae": baseline_mae,
                "nn_mae": nn_mae,
                "pinn_mae": pinn_mae,
                "nn_improvement_vs_baseline": baseline_mae - nn_mae,
                "pinn_improvement_vs_baseline": baseline_mae - pinn_mae,
                "pinn_improvement_vs_nn": nn_mae - pinn_mae,
                "true_std_nm": true_std,
                "nn_pred_std_nm": nn_std,
                "pinn_pred_std_nm": pinn_std,
                "nn_pred_std_ratio": nn_std / true_std if true_std > 0 else np.nan,
                "pinn_pred_std_ratio": pinn_std / true_std if true_std > 0 else np.nan,
                "nn_corr": pearson_corr(true_col, nn_col),
                "pinn_corr": pearson_corr(true_col, pinn_col),
                "nn_bias": float(np.mean(nn_col - true_col)),
                "pinn_bias": float(np.mean(pinn_col - true_col)),
                "nn_mae_relative_to_interval_width": nn_mae / interval_width,
                "pinn_mae_relative_to_interval_width": pinn_mae / interval_width,
                "baseline_mae_relative_to_interval_width": baseline_mae / interval_width,
            }
        )
    return rows


def per_material_summary_rows(per_output_rows):
    rows = []
    for material in ["SiO2", "TiO2"]:
        sub = [row for row in per_output_rows if row["material"] == material]
        rows.append(
            {
                "material": material,
                "baseline_mae_mean": float(np.mean([row["baseline_mae"] for row in sub])),
                "nn_mae_mean": float(np.mean([row["nn_mae"] for row in sub])),
                "pinn_mae_mean": float(np.mean([row["pinn_mae"] for row in sub])),
                "nn_improvement_mean": float(np.mean([row["nn_improvement_vs_baseline"] for row in sub])),
                "pinn_improvement_mean": float(np.mean([row["pinn_improvement_vs_baseline"] for row in sub])),
                "true_std_mean": float(np.mean([row["true_std_nm"] for row in sub])),
                "nn_pred_std_mean": float(np.mean([row["nn_pred_std_nm"] for row in sub])),
                "pinn_pred_std_mean": float(np.mean([row["pinn_pred_std_nm"] for row in sub])),
                "nn_std_ratio_mean": float(np.mean([row["nn_pred_std_ratio"] for row in sub])),
                "pinn_std_ratio_mean": float(np.mean([row["pinn_pred_std_ratio"] for row in sub])),
                "nn_corr_mean": float(np.nanmean([row["nn_corr"] for row in sub])),
                "pinn_corr_mean": float(np.nanmean([row["pinn_corr"] for row in sub])),
            }
        )
    return rows


def prediction_raw_rows(baseline_metrics, nn_metrics, pinn_metrics):
    true = nn_metrics["true"]
    rows = []
    for sample_idx in range(len(true)):
        row = {"sample_index": sample_idx}
        for out_idx in range(true.shape[1]):
            row[f"true_d_{out_idx + 1}"] = float(true[sample_idx, out_idx])
            row[f"baseline_d_{out_idx + 1}"] = float(baseline_metrics["pred"][sample_idx, out_idx])
            row[f"nn_d_{out_idx + 1}"] = float(nn_metrics["pred"][sample_idx, out_idx])
            row[f"pinn_d_{out_idx + 1}"] = float(pinn_metrics["pred"][sample_idx, out_idx])
        rows.append(row)
    return rows


def plot_baseline_vs_models(rows, output_path):
    models = [row["model"] for row in rows]
    values = [row["average_mae_nm"] for row in rows]
    plt.figure(figsize=(7, 4))
    plt.bar(models, values)
    plt.ylabel("average MAE (nm)")
    plt.title("Segment midpoint baseline vs NN/PINN")
    plt.xticks(rotation=10)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_per_segment_mae(rows, output_path):
    segments = [row["segment"] for row in rows]
    x = np.arange(len(segments))
    width = 0.12
    specs = [
        ("baseline_sio2_mae_nm", "baseline SiO2"),
        ("baseline_tio2_mae_nm", "baseline TiO2"),
        ("nn_sio2_mae_nm", "NN SiO2"),
        ("nn_tio2_mae_nm", "NN TiO2"),
        ("pinn_sio2_mae_nm", "PINN SiO2"),
        ("pinn_tio2_mae_nm", "PINN TiO2"),
    ]
    plt.figure(figsize=(max(9, len(segments) * 0.8), 4.8))
    for idx, (key, label) in enumerate(specs):
        plt.bar(x + (idx - 2.5) * width, [row[key] for row in rows], width, label=label)
    plt.xlabel("segment")
    plt.ylabel("MAE (nm)")
    plt.title("Per-segment MAE")
    plt.xticks(x, segments)
    plt.legend(ncol=3, fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_prediction_scatter(baseline_metrics, nn_metrics, pinn_metrics, output_path):
    true = nn_metrics["true"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for material_idx, title in [(0, "SiO2 segments"), (1, "TiO2 segments")]:
        cols = np.arange(material_idx, true.shape[1], 2)
        t = true[:, cols].reshape(-1)
        ax = axes[material_idx]
        ax.scatter(t, baseline_metrics["pred"][:, cols].reshape(-1), s=8, alpha=0.20, label="midpoint")
        ax.scatter(t, nn_metrics["pred"][:, cols].reshape(-1), s=8, alpha=0.25, label="NN")
        ax.scatter(t, pinn_metrics["pred"][:, cols].reshape(-1), s=8, alpha=0.25, label="PINN")
        low = min(t.min(), baseline_metrics["pred"][:, cols].min(), nn_metrics["pred"][:, cols].min(), pinn_metrics["pred"][:, cols].min())
        high = max(t.max(), baseline_metrics["pred"][:, cols].max(), nn_metrics["pred"][:, cols].max(), pinn_metrics["pred"][:, cols].max())
        ax.plot([low, high], [low, high], "k--", linewidth=1)
        ax.set_xlabel("true thickness (nm)")
        ax.set_ylabel("predicted thickness (nm)")
        ax.set_title(title)
        ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_reconstruction_residual(args, data, nn_metrics, pinn_metrics, output_path):
    device = torch.device(args.device)
    spectra, _ = data["test"]
    sample_id = int(np.random.default_rng(args.seed).integers(0, len(spectra)))
    x_np = spectra[sample_id]
    wl = data["wavelength"].detach().cpu().numpy()
    recon_map = {}
    with torch.no_grad():
        for label, pred in [("NN", nn_metrics["pred"]), ("PINN", pinn_metrics["pred"])]:
            p = torch.from_numpy(pred[sample_id : sample_id + 1]).float().to(device)
            expanded = expand_segmented_thickness(p, data["segment_period_ranges"])
            recon_map[label] = coherent_multilayer_reflectance(data["wavelength"], expanded, data["n_list"]).cpu().numpy()[0]

    fig, axes = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    axes[0].plot(wl, x_np, label="R_input", linewidth=2)
    axes[0].plot(wl, recon_map["NN"], "--", label="R_recon_NN")
    axes[0].plot(wl, recon_map["PINN"], "--", label="R_recon_PINN")
    axes[0].set_ylabel("Reflectance")
    axes[0].legend()
    axes[1].plot(wl, recon_map["NN"] - x_np, label="residual_NN")
    axes[1].plot(wl, recon_map["PINN"] - x_np, label="residual_PINN")
    axes[1].axhline(0, color="k", linewidth=1)
    axes[1].set_xlabel("Wavelength (nm)")
    axes[1].set_ylabel("Residual")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_pred_std(rows, output_path):
    models = [row["model"] for row in rows]
    pred_std = [row["pred_std_nm"] for row in rows]
    true_std = [row["true_std_nm"] for row in rows]
    x = np.arange(len(models))
    width = 0.35
    plt.figure(figsize=(7, 4))
    plt.bar(x - width / 2, pred_std, width, label="pred std")
    plt.bar(x + width / 2, true_std, width, label="true std")
    plt.xticks(x, models, rotation=10)
    plt.ylabel("std (nm)")
    plt.title("Predicted std vs true std")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_per_output_std_ratio(rows, output_path):
    names = [row["output_name"] for row in rows]
    x = np.arange(len(names))
    width = 0.35
    plt.figure(figsize=(max(9, len(names) * 0.55), 4.5))
    plt.bar(x - width / 2, [row["nn_pred_std_ratio"] for row in rows], width, label="NN")
    plt.bar(x + width / 2, [row["pinn_pred_std_ratio"] for row in rows], width, label="PINN")
    plt.axhline(1.0, color="k", linestyle="--", linewidth=1, label="true std")
    plt.xticks(x, names, rotation=45, ha="right")
    plt.ylabel("pred std / true std")
    plt.title("Per-output std ratio")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_per_output_corr(rows, output_path):
    names = [row["output_name"] for row in rows]
    x = np.arange(len(names))
    width = 0.35
    plt.figure(figsize=(max(9, len(names) * 0.55), 4.5))
    plt.bar(x - width / 2, [row["nn_corr"] for row in rows], width, label="NN")
    plt.bar(x + width / 2, [row["pinn_corr"] for row in rows], width, label="PINN")
    plt.axhline(0.0, color="k", linewidth=1)
    plt.xticks(x, names, rotation=45, ha="right")
    plt.ylabel("Pearson correlation")
    plt.title("Per-output correlation")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_per_output_improvement(rows, output_path):
    names = [row["output_name"] for row in rows]
    x = np.arange(len(names))
    width = 0.35
    plt.figure(figsize=(max(9, len(names) * 0.55), 4.5))
    plt.bar(x - width / 2, [row["nn_improvement_vs_baseline"] for row in rows], width, label="NN")
    plt.bar(x + width / 2, [row["pinn_improvement_vs_baseline"] for row in rows], width, label="PINN")
    plt.axhline(0.0, color="k", linewidth=1)
    plt.xticks(x, names, rotation=45, ha="right")
    plt.ylabel("MAE improvement vs baseline (nm)")
    plt.title("Per-output improvement vs segment midpoint baseline")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_sweep_metric(rows, output_path, keys, labels, ylabel, title):
    rows = sorted(rows, key=lambda row: row["num_segments"])
    plt.figure(figsize=(7, 4.5))
    for key, label in zip(keys, labels):
        plt.plot([row["num_segments"] for row in rows], [row[key] for row in rows], marker="o", label=label)
    plt.xlabel("num_segments")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_sweep_material_mae(rows, output_path):
    rows = sorted(rows, key=lambda row: row["num_segments"])
    x = np.arange(len(rows))
    width = 0.18
    specs = [
        ("nn_sio2_mae", "NN SiO2"),
        ("nn_tio2_mae", "NN TiO2"),
        ("pinn_sio2_mae", "PINN SiO2"),
        ("pinn_tio2_mae", "PINN TiO2"),
    ]
    plt.figure(figsize=(8, 4.8))
    for idx, (key, label) in enumerate(specs):
        plt.bar(x + (idx - 1.5) * width, [row[key] for row in rows], width, label=label)
    plt.xticks(x, [row["num_segments"] for row in rows])
    plt.xlabel("num_segments")
    plt.ylabel("MAE (nm)")
    plt.title("Material-wise MAE in segment count sweep")
    plt.legend(ncol=2)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def save_config(args, data, output_dir):
    output_dir = Path(output_dir)
    config = {
        "num_periods": data["num_periods"],
        "num_segments": data["num_segments"],
        "num_layers": data["num_layers"],
        "output_dim": data["output_dim"],
        "segment_intervals": data["segment_intervals"],
        "segment_period_ranges": data["segment_period_ranges"],
        "interval_mode": args.interval_mode,
        "interval_start": args.interval_start,
        "interval_end": args.interval_end,
        "interval_width": mean_interval_width(data["segment_intervals"]),
        "theoretical_midpoint_mae_nm": theoretical_midpoint_mae(data["segment_intervals"]),
        "num_samples": args.num_samples,
        "num_points": args.num_points,
        "d_min": args.d_min,
        "d_max": args.d_max,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "alpha": args.alpha,
        "warmup_epochs": args.warmup_epochs,
        "normalization": "global d_min/d_max",
    }
    with (output_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    interval_rows = []
    for idx, (low, high) in enumerate(data["segment_intervals"]):
        start_period, end_period = data["segment_period_ranges"][idx]
        interval_rows.append(
            {
                "segment": idx + 1,
                "interval_min_nm": low,
                "interval_max_nm": high,
                "interval_midpoint_nm": 0.5 * (low + high),
                "period_start": start_period,
                "period_end": end_period,
                "period_count": end_period - start_period + 1,
                "theoretical_midpoint_mae_nm": (high - low) / 4.0,
            }
        )
    write_csv(output_dir / "segment_interval_config.csv", interval_rows, list(interval_rows[0].keys()))


def run_single_experiment(args, intervals):
    data = generate_dataset(args, intervals)
    output_dir = Path(args.results_dir) / f"segments_{data['num_segments']}"
    model_dir = output_dir / "models"
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    save_config(args, data, output_dir)

    nn_path = model_dir / "nn.pt"
    pinn_path = model_dir / f"pinn_alpha_{alpha_tag(args.alpha)}.pt"
    nn_time = 0.0
    pinn_time = 0.0
    if args.retrain or not nn_path.exists():
        nn_time = train_model(args, data, nn_path, None, args.seed + 11, output_dir)
    if args.retrain or not pinn_path.exists():
        pinn_time = train_model(args, data, pinn_path, args.alpha, args.seed + 1011, output_dir)

    baseline_metrics = evaluate_midpoint_baseline(args, data)
    nn_metrics = evaluate_model(args, data, nn_path, "MLP-NN", train_time=nn_time, alpha="")
    pinn_metrics = evaluate_model(args, data, pinn_path, "MLP-PINN", train_time=pinn_time, alpha=args.alpha)

    baseline_mae = baseline_metrics["average_mae_nm"]
    nn_mae = nn_metrics["average_mae_nm"]
    rows = [
        metric_row(baseline_metrics, data, baseline_mae=baseline_mae),
        metric_row(nn_metrics, data, baseline_mae=baseline_mae),
        metric_row(pinn_metrics, data, baseline_mae=baseline_mae, nn_mae=nn_mae),
    ]
    metric_fields = list(rows[0].keys())
    write_csv(output_dir / "nn_vs_pinn_vs_baseline.csv", rows, metric_fields)

    output_rows = per_output_mae_rows(baseline_metrics, nn_metrics, pinn_metrics, data)
    write_csv(output_dir / "per_output_mae.csv", output_rows, list(output_rows[0].keys()))

    stats_rows = per_output_stats_rows(baseline_metrics, nn_metrics, pinn_metrics, data)
    write_csv(output_dir / "per_output_stats.csv", stats_rows, list(stats_rows[0].keys()))

    material_rows = per_material_summary_rows(stats_rows)
    write_csv(output_dir / "per_material_summary.csv", material_rows, list(material_rows[0].keys()))

    raw_rows = prediction_raw_rows(baseline_metrics, nn_metrics, pinn_metrics)
    write_csv(output_dir / "predictions_raw.csv", raw_rows, list(raw_rows[0].keys()))

    plot_baseline_vs_models(rows, output_dir / "baseline_vs_nn_pinn_mae.png")
    plot_per_segment_mae(output_rows, output_dir / "per_segment_mae.png")
    plot_prediction_scatter(baseline_metrics, nn_metrics, pinn_metrics, output_dir / "prediction_scatter_segments.png")
    plot_reconstruction_residual(args, data, nn_metrics, pinn_metrics, output_dir / "reconstruction_with_residual.png")
    plot_pred_std(rows, output_dir / "pred_std_vs_true_std.png")
    plot_per_output_std_ratio(stats_rows, output_dir / "per_output_std_ratio.png")
    plot_per_output_corr(stats_rows, output_dir / "per_output_corr.png")
    plot_per_output_improvement(stats_rows, output_dir / "per_output_improvement_vs_baseline.png")
    return output_dir, rows, stats_rows, material_rows


def segment_count_sweep_row(data_rows, stats_rows, material_rows, intervals, args):
    by_model = {row["model"]: row for row in data_rows}
    baseline = by_model["segment_midpoint_baseline"]
    nn = by_model["MLP-NN"]
    pinn = by_model["MLP-PINN"]
    material = {row["material"]: row for row in material_rows}
    midpoint_mae = theoretical_midpoint_mae(intervals)
    return {
        "num_segments": int(nn["num_segments"]),
        "output_dim": int(nn["output_dim"]),
        "interval_mode": args.interval_mode,
        "interval_start": float(args.interval_start),
        "interval_end": float(args.interval_end),
        "interval_width": mean_interval_width(intervals),
        "theoretical_midpoint_mae_nm": midpoint_mae,
        "segment_intervals": interval_string(intervals),
        "baseline_mean_mae": float(baseline["average_mae_nm"]),
        "nn_mean_mae": float(nn["average_mae_nm"]),
        "pinn_mean_mae": float(pinn["average_mae_nm"]),
        "baseline_relative_mae": float(baseline["average_mae_nm"] / midpoint_mae),
        "nn_relative_mae": float(nn["average_mae_nm"] / midpoint_mae),
        "pinn_relative_mae": float(pinn["average_mae_nm"] / midpoint_mae),
        "nn_improvement_vs_baseline": float(baseline["average_mae_nm"] - nn["average_mae_nm"]),
        "pinn_improvement_vs_baseline": float(baseline["average_mae_nm"] - pinn["average_mae_nm"]),
        "pinn_improvement_vs_nn": float(nn["average_mae_nm"] - pinn["average_mae_nm"]),
        "baseline_spectrum_mse": float(baseline["spectrum_mse"]),
        "nn_spectrum_mse": float(nn["spectrum_mse"]),
        "pinn_spectrum_mse": float(pinn["spectrum_mse"]),
        "nn_mean_pred_std_ratio": float(np.mean([row["nn_pred_std_ratio"] for row in stats_rows])),
        "pinn_mean_pred_std_ratio": float(np.mean([row["pinn_pred_std_ratio"] for row in stats_rows])),
        "nn_mean_corr": float(np.nanmean([row["nn_corr"] for row in stats_rows])),
        "pinn_mean_corr": float(np.nanmean([row["pinn_corr"] for row in stats_rows])),
        "nn_sio2_mae": float(material["SiO2"]["nn_mae_mean"]),
        "nn_tio2_mae": float(material["TiO2"]["nn_mae_mean"]),
        "pinn_sio2_mae": float(material["SiO2"]["pinn_mae_mean"]),
        "pinn_tio2_mae": float(material["TiO2"]["pinn_mae_mean"]),
        "baseline_sio2_mae": float(material["SiO2"]["baseline_mae_mean"]),
        "baseline_tio2_mae": float(material["TiO2"]["baseline_mae_mean"]),
    }


def run_segment_count_sweep(args):
    counts = [int(item.strip()) for item in str(args.segment_counts).split(",") if item.strip()]
    if getattr(args, "segment_intervals_provided", False):
        manual_intervals = parse_segment_intervals(args.segment_intervals)
        counts = [len(manual_intervals)]

    rows = []
    for count in counts:
        if getattr(args, "segment_intervals_provided", False):
            intervals = manual_intervals
        else:
            intervals = build_sweep_intervals(count, args)
        sub_args = argparse.Namespace(**vars(args))
        sub_args.segment_intervals = interval_string(intervals)
        _, model_rows, stats_rows, material_rows = run_single_experiment(sub_args, intervals)
        rows.append(segment_count_sweep_row(model_rows, stats_rows, material_rows, intervals, args))

    output_dir = Path(args.results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "segment_count_sweep_summary.csv", rows, list(rows[0].keys()))
    plot_sweep_metric(
        rows,
        output_dir / "segment_count_sweep_mae.png",
        ["baseline_mean_mae", "nn_mean_mae", "pinn_mean_mae"],
        ["baseline", "NN", "PINN"],
        "mean MAE (nm)",
        "Segment count sweep: MAE",
    )
    plot_sweep_metric(
        rows,
        output_dir / "segment_count_sweep_improvement.png",
        ["nn_improvement_vs_baseline", "pinn_improvement_vs_baseline"],
        ["NN", "PINN"],
        "MAE improvement vs baseline (nm)",
        "Segment count sweep: improvement",
    )
    plot_sweep_metric(
        rows,
        output_dir / "segment_count_sweep_relative_mae.png",
        ["baseline_relative_mae", "nn_relative_mae", "pinn_relative_mae"],
        ["baseline", "NN", "PINN"],
        "mean MAE / theoretical midpoint MAE",
        "Segment count sweep: relative MAE",
    )
    plot_sweep_metric(
        rows,
        output_dir / "segment_count_sweep_std_ratio.png",
        ["nn_mean_pred_std_ratio", "pinn_mean_pred_std_ratio"],
        ["NN", "PINN"],
        "mean pred std / true std",
        "Segment count sweep: std ratio",
    )
    plot_sweep_metric(
        rows,
        output_dir / "segment_count_sweep_corr.png",
        ["nn_mean_corr", "pinn_mean_corr"],
        ["NN", "PINN"],
        "mean Pearson correlation",
        "Segment count sweep: correlation",
    )
    plot_sweep_material_mae(rows, output_dir / "segment_count_sweep_material_mae.png")
    return output_dir, rows


def main():
    parser = argparse.ArgumentParser(description="Stage 6: segmented-interval random thickness inversion.")
    parser.add_argument("--results-dir", type=str, default="results/stage6_segmented_interval_random")
    parser.add_argument("--material-dir", type=str, default="materials")
    parser.add_argument("--num-periods", type=int, default=50)
    parser.add_argument("--segment-intervals", type=str, default="50-100,100-150,150-200,200-250,250-300")
    parser.add_argument("--num-samples", type=int, default=10000)
    parser.add_argument("--num-points", type=int, default=512)
    parser.add_argument("--d-min", type=float, default=50.0)
    parser.add_argument("--d-max", type=float, default=500.0)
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
    parser.add_argument("--run-segment-grid", action="store_true")
    parser.add_argument("--run-segment-count-sweep", action="store_true")
    parser.add_argument("--segment-counts", type=str, default="2,5,10")
    parser.add_argument("--interval-start", type=float, default=50.0)
    parser.add_argument("--interval-end", type=float, default=500.0)
    parser.add_argument("--interval-width", type=float, default=50.0)
    parser.add_argument(
        "--interval-mode",
        type=str,
        default="consecutive",
        choices=["consecutive", "consecutive_width", "fixed_range"],
    )
    parser.add_argument(
        "--grid-interval-sets",
        type=str,
        default="50-150,150-250;50-100,100-150,150-200,200-250,250-300",
    )
    args = parser.parse_args()
    args.segment_intervals_provided = "--segment-intervals" in sys.argv

    intervals = parse_segment_intervals(args.segment_intervals)
    if args.debug_expansion_only:
        if args.run_segment_count_sweep:
            counts = [int(item.strip()) for item in str(args.segment_counts).split(",") if item.strip()]
            debug_segment_count_sweep(args.num_periods, counts, args)
            return
        debug_expansion(args.num_periods, intervals)
        return

    if args.run_segment_count_sweep:
        output_dir, _ = run_segment_count_sweep(args)
        print("Stage 6 segment count sweep finished.")
        print(f"Results directory: {output_dir}")
        return

    if args.run_segment_grid:
        grid_rows = []
        for interval_text in args.grid_interval_sets.split(";"):
            sub_args = argparse.Namespace(**vars(args))
            sub_args.segment_intervals = interval_text
            grid_intervals = parse_segment_intervals(interval_text)
            _, rows, _, _ = run_single_experiment(sub_args, grid_intervals)
            for row in rows:
                grid_rows.append(row)
        if grid_rows:
            write_csv(Path(args.results_dir) / "segment_grid_metrics.csv", grid_rows, list(grid_rows[0].keys()))
        print(f"Stage 6 segment grid finished. Results: {args.results_dir}")
        return

    output_dir, _, _, _ = run_single_experiment(args, intervals)
    print("Stage 6 segmented interval random experiment finished.")
    print(f"Results directory: {output_dir}")


if __name__ == "__main__":
    main()
