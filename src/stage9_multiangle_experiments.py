"""Stage 9: multi-angle / multi-polarization inversion for 20-layer random films."""

import argparse
import csv
import random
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

from stage8_random_multilayer_experiments import (
    build_layer_materials,
    load_n_list,
    make_wavelength,
    safe_nanmean,
    safe_pearson_corr,
    thickness_nm_to_norm,
    thickness_norm_to_nm,
    write_csv,
)
from tmm_multilayer import coherent_multilayer_reflectance
from tmm_oblique import coherent_multilayer_reflectance_oblique

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def parse_csv(text, cast=str):
    return [cast(item.strip()) for item in str(text).split(",") if item.strip()]


def make_angle_channels(angle_mode, angles):
    angles = [float(a) for a in angles]
    if angle_mode == "single_0deg":
        return [(0.0, "s")]
    if angle_mode == "multi_angle_s":
        return [(angle, "s") for angle in angles]
    if angle_mode == "multi_angle_sp":
        channels = []
        for angle in angles:
            if abs(angle) < 1e-12:
                channels.append((0.0, "s"))
            else:
                channels.extend([(angle, "s"), (angle, "p")])
        return channels
    raise ValueError(f"Unsupported angle_mode: {angle_mode}")


def channel_label(channel):
    angle, pol = channel
    return f"{angle:g}{pol}"


def simulate_oblique_channels(wavelength, thickness, n_list, channels, batch_size, device):
    channel_arrays = []
    with torch.no_grad():
        for angle, pol in channels:
            batches = []
            for start in range(0, len(thickness), batch_size):
                d = torch.from_numpy(thickness[start : start + batch_size]).float().to(device)
                r = coherent_multilayer_reflectance_oblique(wavelength, d, n_list, theta_deg=angle, polarization=pol)
                batches.append(r.cpu().numpy().astype(np.float32))
            channel_arrays.append(np.concatenate(batches, axis=0))
    spectra = np.stack(channel_arrays, axis=1)
    inputs = spectra.reshape(spectra.shape[0], -1).astype(np.float32)
    return inputs, spectra


def generate_dataset(args, angle_mode):
    set_seed(args.seed + args.num_periods)
    device = torch.device(args.device)
    layer_materials = build_layer_materials(args.num_periods)
    wavelength = make_wavelength(args, device)
    n_list = load_n_list(layer_materials, wavelength, args.material_dir, device)
    rng = np.random.default_rng(args.seed + args.num_periods)
    num_layers = 2 * args.num_periods
    thickness = rng.uniform(args.thickness_min, args.thickness_max, size=(args.num_samples, num_layers)).astype(np.float32)
    channels = make_angle_channels(angle_mode, parse_csv(args.angles, float))
    inputs, spectra = simulate_oblique_channels(wavelength, thickness, n_list, channels, args.sim_batch_size, device)

    train_idx, temp_idx = train_test_split(np.arange(args.num_samples), test_size=0.3, random_state=args.seed)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, random_state=args.seed)
    return {
        "angle_mode": angle_mode,
        "channels": channels,
        "channel_labels": [channel_label(c) for c in channels],
        "num_channels": len(channels),
        "num_periods": args.num_periods,
        "num_layers": num_layers,
        "input_dim": inputs.shape[1],
        "layer_materials": layer_materials,
        "wavelength": wavelength,
        "n_list": n_list,
        "train": (inputs[train_idx], thickness[train_idx]),
        "val": (inputs[val_idx], thickness[val_idx]),
        "test": (inputs[test_idx], thickness[test_idx]),
        "test_spectra": spectra[test_idx],
    }


class ThicknessMLP(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim),
        )

    def forward(self, x):
        return torch.sigmoid(self.net(x))


class MultiAngleCNNRegressor(nn.Module):
    def __init__(self, num_channels, num_points, output_dim):
        super().__init__()
        self.num_channels = num_channels
        self.num_points = num_points
        self.encoder = nn.Sequential(
            nn.Conv1d(num_channels, 32, kernel_size=9, padding=4),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(16),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim),
        )

    def forward(self, x):
        x = x.view(x.shape[0], self.num_channels, self.num_points)
        return torch.sigmoid(self.head(self.encoder(x)))


def make_model(args, data):
    if args.model_type == "mlp":
        return ThicknessMLP(data["input_dim"], data["num_layers"])
    if args.model_type == "cnn":
        return MultiAngleCNNRegressor(data["num_channels"], args.num_points, data["num_layers"])
    raise ValueError(f"Unsupported model_type: {args.model_type}")


def make_loader(inputs, thickness, batch_size, shuffle=False, seed=42):
    dataset = TensorDataset(torch.from_numpy(inputs).float(), torch.from_numpy(thickness).float())
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator if shuffle else None)


def train_model(args, data, model_path, output_dir, seed):
    set_seed(seed)
    device = torch.device(args.device)
    model = make_model(args, data).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loader = make_loader(*data["train"], args.batch_size, shuffle=True, seed=seed)
    history = []
    for epoch in tqdm(range(1, args.epochs + 1), desc=f"{data['angle_mode']} {args.model_type}"):
        model.train()
        losses = []
        for x, true_nm in loader:
            x = x.to(device)
            true_nm = true_nm.to(device)
            pred = model(x)
            true_norm = thickness_nm_to_norm(true_nm, args.thickness_min, args.thickness_max)
            loss = torch.mean((pred - true_norm) ** 2)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        history.append({"epoch": epoch, "loss_thickness": float(np.mean(losses))})
    torch.save(model.state_dict(), model_path)
    write_csv(Path(output_dir) / "training_loss.csv", history, ["epoch", "loss_thickness"])
    plt.figure(figsize=(7, 4))
    plt.plot([row["epoch"] for row in history], [row["loss_thickness"] for row in history])
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.title("Training loss")
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "training_loss.png", dpi=200)
    plt.close()


def predict_model(args, data, model_path):
    device = torch.device(args.device)
    model = make_model(args, data).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    spectra, _ = data["test"]
    loader = make_loader(spectra, np.zeros((len(spectra), data["num_layers"]), dtype=np.float32), args.batch_size)
    preds = []
    with torch.no_grad():
        for x, _ in loader:
            pred_norm = model(x.to(device))
            pred_nm = thickness_norm_to_nm(pred_norm, args.thickness_min, args.thickness_max)
            preds.append(pred_nm.cpu().numpy())
    return np.concatenate(preds, axis=0)


def spectrum_mse(args, data, thickness):
    _, spectra = simulate_oblique_channels(
        data["wavelength"],
        thickness.astype(np.float32),
        data["n_list"],
        data["channels"],
        args.sim_batch_size,
        torch.device(args.device),
    )
    return float(np.mean((spectra - data["test_spectra"]) ** 2)), spectra


def evaluate_predictions(args, data, pred, name):
    _, true = data["test"]
    mse, recon = spectrum_mse(args, data, pred)
    return {
        "model": name,
        "true": true,
        "pred": pred,
        "thickness_mae_nm": float(np.mean(np.abs(pred - true))),
        "spectrum_mse": mse,
        "recon_spectra": recon,
    }


def evaluate_baseline(args, data):
    _, true = data["test"]
    midpoint = 0.5 * (args.thickness_min + args.thickness_max)
    pred = np.full_like(true, midpoint, dtype=np.float32)
    return evaluate_predictions(args, data, pred, "midpoint_baseline")


def per_layer_rows(data, baseline, model):
    rows = []
    true = baseline["true"]
    for idx, material in enumerate(data["layer_materials"]):
        true_i = true[:, idx]
        base_i = baseline["pred"][:, idx]
        pred_i = model["pred"][:, idx]
        true_std = float(np.std(true_i))
        pred_std = float(np.std(pred_i))
        rows.append(
            {
                "layer_index": idx + 1,
                "material": material,
                "baseline_mae_nm": float(np.mean(np.abs(base_i - true_i))),
                "model_mae_nm": float(np.mean(np.abs(pred_i - true_i))),
                "model_corr": safe_pearson_corr(true_i, pred_i),
                "model_pred_std_ratio": pred_std / true_std if true_std > 1e-12 else np.nan,
            }
        )
    return rows


def summary_row(args, data, baseline, model, layer_rows):
    std_ratio = safe_nanmean([row["model_pred_std_ratio"] for row in layer_rows])
    return {
        "angle_mode": data["angle_mode"],
        "angles": args.angles,
        "polarization_channels": ",".join(data["channel_labels"]),
        "num_channels": data["num_channels"],
        "model_type": args.model_type,
        "num_samples": args.num_samples,
        "num_periods": args.num_periods,
        "num_layers": data["num_layers"],
        "thickness_min": args.thickness_min,
        "thickness_max": args.thickness_max,
        "baseline_thickness_mae_nm": baseline["thickness_mae_nm"],
        "model_thickness_mae_nm": model["thickness_mae_nm"],
        "model_relative_to_baseline": model["thickness_mae_nm"] / baseline["thickness_mae_nm"],
        "model_mean_corr": safe_nanmean([row["model_corr"] for row in layer_rows]),
        "model_mean_pred_std_ratio": std_ratio,
        "baseline_spectrum_mse": baseline["spectrum_mse"],
        "model_spectrum_mse": model["spectrum_mse"],
        "model_collapsed": bool(np.isfinite(std_ratio) and std_ratio < 0.05),
    }


def plot_per_layer(layer_rows, output_path):
    x = [row["layer_index"] for row in layer_rows]
    plt.figure(figsize=(9, 4.5))
    plt.plot(x, [row["baseline_mae_nm"] for row in layer_rows], label="baseline")
    plt.plot(x, [row["model_mae_nm"] for row in layer_rows], label="model")
    plt.xlabel("layer index")
    plt.ylabel("MAE (nm)")
    plt.title("Per-layer MAE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_thickness_distribution(baseline, model, output_path):
    plt.figure(figsize=(7, 4.5))
    plt.hist(baseline["true"].reshape(-1), bins=40, alpha=0.5, label="true")
    plt.hist(model["pred"].reshape(-1), bins=40, alpha=0.5, label="model pred")
    plt.xlabel("thickness (nm)")
    plt.ylabel("count")
    plt.title("Thickness distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_prediction_scatter(data, model, output_path):
    true = model["true"]
    chosen = sorted(set(list(range(min(4, data["num_layers"]))) + list(range(max(0, data["num_layers"] - 4), data["num_layers"]))))
    ncols = 4
    nrows = int(np.ceil(len(chosen) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.5 * nrows), squeeze=False)
    for ax_idx, layer_idx in enumerate(chosen):
        ax = axes[ax_idx // ncols][ax_idx % ncols]
        ax.scatter(true[:, layer_idx], model["pred"][:, layer_idx], s=10, alpha=0.55)
        lo = min(true[:, layer_idx].min(), model["pred"][:, layer_idx].min())
        hi = max(true[:, layer_idx].max(), model["pred"][:, layer_idx].max())
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1)
        ax.set_title(f"Layer {layer_idx + 1} {data['layer_materials'][layer_idx]}")
        ax.set_xlabel("true thickness")
        ax.set_ylabel("pred thickness")
    for ax_idx in range(len(chosen), nrows * ncols):
        axes[ax_idx // ncols][ax_idx % ncols].axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_example_reconstruction(data, baseline, model, output_path):
    wavelengths = data["wavelength"].detach().cpu().numpy()
    sample_idx = 0
    nrows = data["num_channels"]
    fig, axes = plt.subplots(nrows, 1, figsize=(8, max(3, 2.2 * nrows)), squeeze=False)
    for ch_idx, label in enumerate(data["channel_labels"]):
        ax = axes[ch_idx][0]
        target = data["test_spectra"][sample_idx, ch_idx]
        recon = model["recon_spectra"][sample_idx, ch_idx]
        ax.plot(wavelengths, target, label="input")
        ax.plot(wavelengths, recon, "--", label="model recon")
        ax.plot(wavelengths, recon - target, ":", label="residual")
        ax.set_title(label)
        ax.set_xlabel("wavelength (nm)")
        ax.set_ylabel("R")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def run_single_mode(args, angle_mode, output_subdir=None):
    data = generate_dataset(args, angle_mode)
    output_dir = Path(args.results_dir) / output_subdir if output_subdir else Path(args.results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = output_dir / "models"
    model_dir.mkdir(exist_ok=True)
    model_path = model_dir / f"{args.model_type}.pt"
    if args.retrain or not model_path.exists():
        train_model(args, data, model_path, output_dir, args.seed + 100)
    baseline = evaluate_baseline(args, data)
    model = evaluate_predictions(args, data, predict_model(args, data, model_path), args.model_type)
    layer_rows = per_layer_rows(data, baseline, model)
    summary = summary_row(args, data, baseline, model, layer_rows)
    write_csv(output_dir / "summary.csv", [summary], list(summary.keys()))
    write_csv(output_dir / "per_layer_mae.csv", layer_rows, list(layer_rows[0].keys()))
    plot_thickness_distribution(baseline, model, output_dir / "thickness_distribution.png")
    plot_per_layer(layer_rows, output_dir / "per_layer_mae.png")
    plot_prediction_scatter(data, model, output_dir / "prediction_scatter_layers.png")
    plot_example_reconstruction(data, baseline, model, output_dir / "example_reconstruction.png")
    return output_dir, summary


def plot_sweep(rows, output_dir):
    labels = [row["angle_mode"] for row in rows]
    x = np.arange(len(rows))

    def bar(fields, names, ylabel, title, filename):
        plt.figure(figsize=(max(7, len(rows) * 1.3), 4.5))
        width = 0.8 / len(fields)
        for idx, (field, name) in enumerate(zip(fields, names)):
            plt.bar(x + (idx - (len(fields) - 1) / 2) * width, [row[field] for row in rows], width, label=name)
        plt.xticks(x, labels, rotation=15)
        plt.ylabel(ylabel)
        plt.title(title)
        plt.legend()
        plt.tight_layout()
        plt.savefig(Path(output_dir) / filename, dpi=200)
        plt.close()

    bar(["baseline_thickness_mae_nm", "model_thickness_mae_nm"], ["baseline", "model"], "MAE (nm)", "Multiangle MAE", "multiangle_sweep_mae.png")
    bar(["model_relative_to_baseline"], ["model"], "MAE / baseline MAE", "Relative to baseline", "multiangle_sweep_relative_to_baseline.png")
    bar(["model_mean_corr"], ["model"], "mean Pearson correlation", "Correlation", "multiangle_sweep_corr.png")
    bar(["model_mean_pred_std_ratio"], ["model"], "mean pred std / true std", "Std ratio", "multiangle_sweep_std_ratio.png")
    bar(["baseline_spectrum_mse", "model_spectrum_mse"], ["baseline", "model"], "spectrum MSE", "Spectrum MSE", "multiangle_sweep_spectrum_mse.png")


def run_multiangle_sweep(args):
    rows = []
    for mode in parse_csv(args.angle_modes, str):
        _, summary = run_single_mode(args, mode, mode)
        rows.append(summary)
    output_dir = Path(args.results_dir)
    write_csv(output_dir / "multiangle_sweep_summary.csv", rows, list(rows[0].keys()))
    plot_sweep(rows, output_dir)
    return output_dir, rows


def diagnose_oblique_tmm(args):
    set_seed(args.seed)
    device = torch.device(args.device)
    output_dir = Path(args.results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    materials = build_layer_materials(args.num_periods)
    wavelength = make_wavelength(args, device)
    n_list = load_n_list(materials, wavelength, args.material_dir, device)
    rng = np.random.default_rng(args.seed)
    thickness = rng.uniform(args.thickness_min, args.thickness_max, size=(args.num_samples, 2 * args.num_periods)).astype(np.float32)
    d = torch.from_numpy(thickness).float().to(device)
    with torch.no_grad():
        r_normal = coherent_multilayer_reflectance(wavelength, d, n_list).cpu().numpy()
        r_0s = coherent_multilayer_reflectance_oblique(wavelength, d, n_list, theta_deg=0.0, polarization="s").cpu().numpy()
        r_0p = coherent_multilayer_reflectance_oblique(wavelength, d, n_list, theta_deg=0.0, polarization="p").cpu().numpy()
    diff_s = np.abs(r_0s - r_normal)
    diff_p = np.abs(r_0p - r_normal)
    diff_sp = np.abs(r_0s - r_0p)
    row = {
        "theta0_s_vs_normal_max_abs_error": float(diff_s.max()),
        "theta0_s_vs_normal_mean_abs_error": float(diff_s.mean()),
        "theta0_p_vs_normal_max_abs_error": float(diff_p.max()),
        "theta0_p_vs_normal_mean_abs_error": float(diff_p.mean()),
        "theta0_s_vs_p_max_abs_error": float(diff_sp.max()),
        "theta0_s_vs_p_mean_abs_error": float(diff_sp.mean()),
        "nan_count": int(np.isnan(r_0s).sum() + np.isnan(r_0p).sum()),
        "inf_count": int(np.isinf(r_0s).sum() + np.isinf(r_0p).sum()),
    }
    write_csv(output_dir / "oblique_tmm_diagnostic_summary.csv", [row], list(row.keys()))

    channels = [(0.0, "s"), (30.0, "s"), (30.0, "p"), (45.0, "s"), (45.0, "p"), (60.0, "s"), (60.0, "p")]
    _, spectra = simulate_oblique_channels(wavelength, thickness[:1], n_list, channels, args.sim_batch_size, device)
    wl = wavelength.detach().cpu().numpy()
    plt.figure(figsize=(8, 4.8))
    for ch_idx, channel in enumerate(channels):
        plt.plot(wl, spectra[0, ch_idx], label=channel_label(channel))
    plt.xlabel("wavelength (nm)")
    plt.ylabel("R")
    plt.title("Oblique TMM diagnostic example")
    plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(output_dir / "oblique_tmm_diagnostic_examples.png", dpi=200)
    plt.close()

    print("Oblique TMM diagnostic:")
    for key, value in row.items():
        print(f"{key}: {value}")
    return output_dir, row


def main():
    parser = argparse.ArgumentParser(description="Stage 9: multi-angle random multilayer inversion.")
    parser.add_argument("--results-dir", type=str, default="results/stage9_multiangle")
    parser.add_argument("--material-dir", type=str, default="materials")
    parser.add_argument("--run-multiangle-sweep", action="store_true")
    parser.add_argument("--angle-modes", type=str, default="single_0deg,multi_angle_s,multi_angle_sp")
    parser.add_argument("--angles", type=str, default="0,30,45,60")
    parser.add_argument("--model-type", type=str, default="cnn", choices=["mlp", "cnn"])
    parser.add_argument("--num-periods", type=int, default=10)
    parser.add_argument("--num-samples", type=int, default=10000)
    parser.add_argument("--num-points", type=int, default=512)
    parser.add_argument("--wavelength-min", type=float, default=400.0)
    parser.add_argument("--wavelength-max", type=float, default=900.0)
    parser.add_argument("--thickness-min", type=float, default=30.0)
    parser.add_argument("--thickness-max", type=float, default=70.0)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sim-batch-size", type=int, default=256)
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--diagnose-oblique-tmm", action="store_true")
    args = parser.parse_args()

    if args.diagnose_oblique_tmm:
        output_dir, _ = diagnose_oblique_tmm(args)
        print("Stage 9 oblique TMM diagnostic finished.")
        print(f"Results directory: {output_dir}")
        return
    if args.run_multiangle_sweep:
        output_dir, _ = run_multiangle_sweep(args)
        print("Stage 9 multiangle sweep finished.")
        print(f"Results directory: {output_dir}")
        return
    output_dir, _ = run_single_mode(args, "single_0deg")
    print("Stage 9 single multiangle experiment finished.")
    print(f"Results directory: {output_dir}")


if __name__ == "__main__":
    main()
