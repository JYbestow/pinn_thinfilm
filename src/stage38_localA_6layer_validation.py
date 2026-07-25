"""Stage38: six-layer validation of the Stage23 local_A architecture.

This script keeps the Stage23 local_A design and training recipe, but changes
only the physical stack from 20 independent layers to 6 independent layers:
Air/(SiO2/TiO2)^3/Si.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import stage13_single_spectrum_pinn as s13
from tmm_torch_differentiable import reflectance_normal_incidence_torch


LOWER = 10.0
UPPER = 50.0
WAVELENGTH_MIN = 400.0
WAVELENGTH_MAX = 900.0
DEFAULT_POINTS = 1024


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def atomic_csv(path, rows):
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        rows = [{"status": "skipped", "reason": "no rows"}]
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def read_csv(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def material_hashes(material_dir):
    out = {}
    for path in sorted(Path(material_dir).glob("*.txt")):
        h = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                h.update(chunk)
        out[path.name] = h.hexdigest()
    return out


def set_seed(seed):
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def device_from_arg(name):
    return torch.device("cuda" if name == "cuda" and torch.cuda.is_available() else "cpu")


def layer_materials(num_layers):
    if num_layers % 2:
        raise ValueError("num_layers must be even for (SiO2/TiO2)^N")
    return ["SiO2" if i % 2 == 0 else "TiO2" for i in range(num_layers)]


def profiles(args, device):
    ns = argparse.Namespace(
        num_points=args.num_points,
        wavelength_min=args.wavelength_min,
        wavelength_max=args.wavelength_max,
        material_dir=args.material_dir,
    )
    wavelength, n_list, _, mats = s13.material_profiles(ns, args.num_layers, device)
    return wavelength, torch.stack(n_list), mats


class LocalAConfigurable(nn.Module):
    """Stage23 local_A with configurable number of output heads."""

    def __init__(self, num_layers=6, num_points=1024):
        super().__init__()
        self.num_layers = int(num_layers)
        self.num_points = int(num_points)
        self.features = nn.Sequential(
            nn.Conv1d(2, 64, 9, padding=4),
            nn.ReLU(),
            s13.ResidualBlock1D(64, 1),
            s13.ResidualBlock1D(64, 2),
            s13.ResidualBlock1D(64, 4),
            nn.Conv1d(64, 128, 7, padding=3),
            nn.ReLU(),
            s13.ResidualBlock1D(128, 1),
            s13.ResidualBlock1D(128, 2),
            s13.ResidualBlock1D(128, 4),
            nn.Conv1d(128, 192, 5, padding=2),
            nn.ReLU(),
            s13.ResidualBlock1D(192, 2),
            s13.ResidualBlock1D(192, 4),
            nn.AdaptiveAvgPool1d(32),
        )
        self.heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(192, 64, 3, padding=1),
                    nn.ReLU(),
                    s13.ResidualBlock1D(64, 1),
                    s13.ResidualBlock1D(64, 2),
                    nn.AdaptiveAvgPool1d(8),
                    nn.Flatten(),
                    nn.Linear(512, 128),
                    nn.ReLU(),
                    nn.Linear(128, 1),
                )
                for _ in range(self.num_layers)
            ]
        )

    def forward(self, x):
        feature = self.features(x.view(len(x), 2, self.num_points))
        return torch.sigmoid(torch.cat([head(feature) for head in self.heads], dim=1))


class GlobalCNN6(nn.Module):
    """Optional fair global CNN control, same shared encoder as local_A."""

    def __init__(self, num_layers=6, num_points=1024):
        super().__init__()
        self.num_layers = int(num_layers)
        self.num_points = int(num_points)
        self.features = LocalAConfigurable(num_layers, num_points).features
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(192 * 32, 1024),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, self.num_layers),
        )

    def forward(self, x):
        return torch.sigmoid(self.head(self.features(x.view(len(x), 2, self.num_points))))


def cache_dataset(args, split, samples, seed, device):
    path = Path(args.results_dir) / "cache" / f"stage38_6layer_p{args.num_points}_{split}_seed{seed}_n{samples}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    if args.resume and path.exists():
        with np.load(path) as data:
            return data["x"], data["d"], data["r"]
    rng = np.random.default_rng(int(seed))
    thickness = rng.uniform(args.thickness_min, args.thickness_max, size=(samples, args.num_layers)).astype(np.float32)
    reflectance = np.empty((samples, args.num_points), dtype=np.float32)
    wavelength, n_profiles, _ = profiles(args, device)
    for start in range(0, samples, args.sim_batch_size):
        end = min(samples, start + args.sim_batch_size)
        with torch.no_grad():
            reflectance[start:end] = reflectance_normal_incidence_torch(
                wavelength, torch.from_numpy(thickness[start:end]).to(device), n_profiles
            ).cpu().numpy()
    normalized_wavelength = np.linspace(-1, 1, args.num_points, dtype=np.float32)
    x = np.stack((reflectance, np.broadcast_to(normalized_wavelength, reflectance.shape)), axis=1)
    np.savez_compressed(path, x=x, d=thickness, r=reflectance)
    return x, thickness, reflectance


def d1(x):
    return x[..., 1:] - x[..., :-1]


def physics_loss(args, predicted_norm, spectra, wavelength, n_profiles, micro_batch):
    values = []
    for start in range(0, len(predicted_norm), micro_batch):
        pred_nm = args.thickness_min + (args.thickness_max - args.thickness_min) * predicted_norm[start : start + micro_batch]
        recon = reflectance_normal_incidence_torch(wavelength, pred_nm, n_profiles)
        truth = spectra[start : start + micro_batch, 0]
        values.append(((recon - truth).square().mean() + (d1(recon) - d1(truth)).square().mean()) * len(recon))
    return torch.stack(values).sum() / len(predicted_norm)


def calibrate_beta(args, model, loader, device, wavelength, n_profiles):
    model.train()
    x, target = next(iter(loader))
    x, target = x.to(device), target.to(device)
    pred = model(x)
    thick = (args.thickness_min + (args.thickness_max - args.thickness_min) * pred - target).square().mean()
    phys = physics_loss(args, pred, x, wavelength, n_profiles, min(args.tmm_micro_batch, len(x)))
    thick_grad = torch.autograd.grad(thick, model.parameters(), retain_graph=True, allow_unused=True)
    phys_grad = torch.autograd.grad(phys, model.parameters(), allow_unused=True)
    a = torch.sqrt(sum((g.square().sum() for g in thick_grad if g is not None), torch.zeros((), device=device)))
    b = torch.sqrt(sum((g.square().sum() for g in phys_grad if g is not None), torch.zeros((), device=device)))
    return float((a / (b + 1e-12)).detach().clamp(1e-5, 1e3)), float(a), float(b)


def evaluate_arrays(args, pred, truth, pred_r=None, truth_r=None):
    err = pred - truth
    abs_err = np.abs(err)
    sample_mae = abs_err.mean(axis=1)
    corr = float(np.corrcoef(truth.ravel(), pred.ravel())[0, 1])
    out = {
        "mae_nm": float(abs_err.mean()),
        "normalized_mae": float(abs_err.mean() / (args.thickness_max - args.thickness_min)),
        "corr": corr,
        "std_ratio": float(pred.std() / (truth.std() + 1e-12)),
        "midpoint_improvement": float(1.0 - abs_err.mean() / np.abs(30.0 - truth).mean()),
        "sample_mae_lt_2": float((sample_mae < 2).mean()),
        "sample_mae_lt_4": float((sample_mae < 4).mean()),
        "sample_mae_lt_6": float((sample_mae < 6).mean()),
        "sample_mae_lt_8": float((sample_mae < 8).mean()),
        "all_layers_within_2": float((abs_err.max(axis=1) <= 2).mean()),
        "all_layers_within_5": float((abs_err.max(axis=1) <= 5).mean()),
        "all_layers_within_10": float((abs_err.max(axis=1) <= 10).mean()),
    }
    if pred_r is not None and truth_r is not None:
        out["spectrum_mse"] = float(((pred_r - truth_r) ** 2).mean())
        out["d1_loss"] = float(((np.diff(pred_r, axis=1) - np.diff(truth_r, axis=1)) ** 2).mean())
        multiscale = []
        a = torch.from_numpy(pred_r.astype(np.float32))
        b = torch.from_numpy(truth_r.astype(np.float32))
        for kernel in (1, 5, 11, 21):
            if kernel == 1:
                multiscale.append(((a - b) ** 2).mean())
            else:
                aa = torch.nn.functional.avg_pool1d(a[:, None], kernel, stride=1, padding=kernel // 2).squeeze(1)
                bb = torch.nn.functional.avg_pool1d(b[:, None], kernel, stride=1, padding=kernel // 2).squeeze(1)
                multiscale.append(((aa - bb) ** 2).mean())
        out["multiscale_spectrum_loss"] = float(torch.stack(multiscale).mean())
    return out


def predict_model(args, model, x, truth, device):
    model.eval()
    pred = []
    with torch.no_grad():
        for start in range(0, len(x), args.cnn_batch_size):
            xb = torch.from_numpy(x[start : start + args.cnn_batch_size]).to(device)
            pred.append((args.thickness_min + (args.thickness_max - args.thickness_min) * model(xb)).cpu().numpy())
    return np.concatenate(pred), truth


def reconstruct(args, thickness, device):
    wavelength, n_profiles, _ = profiles(args, device)
    out = []
    for start in range(0, len(thickness), args.sim_batch_size):
        with torch.no_grad():
            out.append(
                reflectance_normal_incidence_torch(
                    wavelength, torch.from_numpy(thickness[start : start + args.sim_batch_size]).to(device), n_profiles
                )
                .cpu()
                .numpy()
            )
    return np.concatenate(out, axis=0)


def train_one(args, model_name, seed, train_x, train_d, val_x, val_d, device):
    set_seed(seed)
    if model_name == "local_A":
        model = LocalAConfigurable(args.num_layers, args.num_points).to(device)
    elif model_name == "global":
        model = GlobalCNN6(args.num_layers, args.num_points).to(device)
    else:
        raise ValueError(model_name)
    output = Path(args.results_dir) / "model_checkpoints" / f"{model_name}_seed{seed}.pt"
    output.parent.mkdir(parents=True, exist_ok=True)
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_d)),
        batch_size=args.cnn_batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(TensorDataset(torch.from_numpy(val_x), torch.from_numpy(val_d)), batch_size=args.cnn_batch_size, num_workers=0)
    wavelength, n_profiles, _ = profiles(args, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    beta, raw_grad, physics_grad = calibrate_beta(args, model, train_loader, device, wavelength, n_profiles)
    best = float("inf")
    rows = []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(x)
            thickness_loss = (args.thickness_min + (args.thickness_max - args.thickness_min) * pred - y).square().mean()
            ploss = physics_loss(args, pred, x, wavelength, n_profiles, args.tmm_micro_batch)
            loss = thickness_loss + beta * ploss
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite training loss")
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        val_pred, val_truth = predict_model(args, model, val_x, val_d, device)
        val_metrics = evaluate_arrays(args, val_pred, val_truth)
        rows.append({"model": model_name, "seed": seed, "epoch": epoch, "train_loss": float(np.mean(losses)), "validation_mae_nm": val_metrics["mae_nm"], "beta": beta})
        if val_metrics["mae_nm"] < best:
            best = val_metrics["mae_nm"]
            torch.save(
                {
                    "model": model.state_dict(),
                    "model_name": model_name,
                    "seed": seed,
                    "epoch": epoch,
                    "metrics": val_metrics,
                    "beta": beta,
                    "num_layers": args.num_layers,
                    "num_points": args.num_points,
                },
                output,
            )
    saved = torch.load(output, map_location=device, weights_only=False)
    model.load_state_dict(saved["model"])
    return model, {
        "model": model_name,
        "seed": seed,
        "checkpoint": str(output),
        "best_epoch": int(saved["epoch"]),
        "validation_mae_nm": float(saved["metrics"]["mae_nm"]),
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "training_time_s": float(time.time() - t0),
        "beta": beta,
        "raw_gradient_norm": raw_grad,
        "physics_gradient_norm": physics_grad,
    }, rows


def per_layer_metrics(model_name, seed, pred, truth):
    rows = []
    err = pred - truth
    for i in range(pred.shape[1]):
        corr = np.corrcoef(truth[:, i], pred[:, i])[0, 1]
        rows.append(
            {
                "model": model_name,
                "seed": seed,
                "layer": i + 1,
                "material": "SiO2" if i % 2 == 0 else "TiO2",
                "mae_nm": float(np.abs(err[:, i]).mean()),
                "bias_nm": float(err[:, i].mean()),
                "rmse_nm": float(np.sqrt((err[:, i] ** 2).mean())),
                "corr": float(corr),
                "pred_std_nm": float(pred[:, i].std()),
                "true_std_nm": float(truth[:, i].std()),
                "std_ratio": float(pred[:, i].std() / (truth[:, i].std() + 1e-12)),
            }
        )
    return rows


def sample_level_metrics(model_name, seed, pred, truth, pred_r, truth_r):
    abs_err = np.abs(pred - truth)
    return [
        {
            "model": model_name,
            "seed": seed,
            "sample_id": i,
            "sample_mae_nm": float(abs_err[i].mean()),
            "sample_max_abs_error_nm": float(abs_err[i].max()),
            "spectrum_mse": float(((pred_r[i] - truth_r[i]) ** 2).mean()),
            "d1_loss": float(((np.diff(pred_r[i]) - np.diff(truth_r[i])) ** 2).mean()),
        }
        for i in range(len(pred))
    ]


def configure_plots():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def savefig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def make_figures(args, seed_rows, history_rows, per_rows, sample_rows, best_pack, comparison_rows, global_rows):
    configure_plots()
    root = Path(args.results_dir)
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    for seed in sorted({int(r["seed"]) for r in history_rows if r["model"] == "local_A"}):
        rows = [r for r in history_rows if r["model"] == "local_A" and int(r["seed"]) == seed]
        ax.plot([r["epoch"] for r in rows], [r["validation_mae_nm"] for r in rows], marker="o", ms=2, label=f"seed {seed}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation MAE (nm)")
    ax.legend(fontsize=6)
    savefig(fig, root / "training_curves.png")

    pred, truth, pred_r, truth_r = best_pack
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4), sharex=True, sharey=True)
    for i, ax in enumerate(axes.ravel()):
        ax.scatter(truth[:, i], pred[:, i], s=5, alpha=0.45)
        ax.plot([10, 50], [10, 50], color="black", lw=0.8)
        ax.set_title(f"Layer {i+1}")
    axes[-1, 0].set_xlabel("True d (nm)")
    axes[-1, 1].set_xlabel("True d (nm)")
    axes[-1, 2].set_xlabel("True d (nm)")
    axes[0, 0].set_ylabel("Predicted d (nm)")
    axes[1, 0].set_ylabel("Predicted d (nm)")
    savefig(fig, root / "prediction_scatter_all_layers.png")

    local_per = [r for r in per_rows if r["model"] == "local_A"]
    agg = {}
    for row in local_per:
        agg.setdefault(row["layer"], []).append(row)
    layers = sorted(agg)
    fig, ax = plt.subplots(figsize=(4.2, 2.4))
    ax.bar(layers, [np.mean([r["mae_nm"] for r in agg[i]]) for i in layers], color="#7aa6c2")
    ax.set_xlabel("Layer")
    ax.set_ylabel("MAE (nm)")
    savefig(fig, root / "per_layer_mae.png")

    fig, ax = plt.subplots(figsize=(4.2, 2.4))
    ax.bar(layers, [np.mean([r["corr"] for r in agg[i]]) for i in layers], color="#a6c27a")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Pearson r")
    ax.set_ylim(0, 1)
    savefig(fig, root / "per_layer_correlation.png")

    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    ax.hist(truth.ravel(), bins=30, alpha=0.55, label="true", density=True)
    ax.hist(pred.ravel(), bins=30, alpha=0.55, label="predicted", density=True)
    ax.axvline(30, color="black", lw=0.8, ls="--")
    ax.set_xlabel("Thickness (nm)")
    ax.set_ylabel("Density")
    ax.legend()
    savefig(fig, root / "prediction_distribution.png")

    sample_mae = np.abs(pred - truth).mean(axis=1)
    fig, ax = plt.subplots(figsize=(3.6, 2.4))
    ax.hist(sample_mae, bins=30, color="#7aa6c2")
    ax.set_xlabel("Sample MAE (nm)")
    ax.set_ylabel("Samples")
    savefig(fig, root / "sample_mae_distribution.png")

    fig, ax = plt.subplots(figsize=(3.6, 2.4))
    ax.hist((pred - truth).ravel(), bins=40, color="#c2a67a")
    ax.set_xlabel("Prediction error (nm)")
    ax.set_ylabel("Layer predictions")
    savefig(fig, root / "error_histogram.png")

    representative = [
        int(np.argmin(sample_mae)),
        int(np.argsort(sample_mae)[len(sample_mae) // 2]),
        int(np.argmax(sample_mae)),
    ]
    mismatch = np.argmax(((pred_r - truth_r) ** 2).mean(axis=1) < np.quantile(((pred_r - truth_r) ** 2).mean(axis=1), 0.25))
    representative.append(int(mismatch))
    xaxis = np.linspace(args.wavelength_min, args.wavelength_max, args.num_points)
    fig, axes = plt.subplots(len(representative), 2, figsize=(7.2, 1.8 * len(representative)))
    for row, idx in enumerate(representative):
        axes[row, 0].plot(xaxis, truth_r[idx], color="black", lw=1, label="target")
        axes[row, 0].plot(xaxis, pred_r[idx], color="#7aa6c2", lw=1, label="recon")
        axes[row, 0].set_ylabel(f"sample {idx}\nR")
        axes[row, 1].plot(truth[idx], "k-o", ms=2, label="true")
        axes[row, 1].plot(pred[idx], "-o", ms=2, color="#7aa6c2", label="pred")
        axes[row, 1].set_ylim(8, 52)
        axes[row, 1].set_ylabel("d (nm)")
    axes[0, 0].legend(fontsize=6)
    axes[0, 1].legend(fontsize=6)
    axes[-1, 0].set_xlabel("Wavelength (nm)")
    axes[-1, 1].set_xlabel("Layer")
    savefig(fig, root / "representative_spectrum_reconstruction.png")

    numeric_comparison = []
    for row in comparison_rows:
        try:
            numeric_comparison.append((row["metric"], float(row["local_A_6layer"]), float(row["local_A_20layer"])))
        except (TypeError, ValueError):
            continue
    if numeric_comparison:
        fig, ax = plt.subplots(figsize=(4.2, 2.5))
        names = [r[0] for r in numeric_comparison]
        six = [r[1] for r in numeric_comparison]
        twenty = [r[2] for r in numeric_comparison]
        pos = np.arange(len(names))
        ax.bar(pos - 0.18, six, width=0.36, label="6-layer")
        ax.bar(pos + 0.18, twenty, width=0.36, label="20-layer")
        ax.set_xticks(pos)
        ax.set_xticklabels(names, rotation=25, ha="right")
        ax.set_ylabel("Value")
        ax.legend(fontsize=6)
        savefig(fig, root / "localA_6_vs_20_layers.png")

    if global_rows:
        fig, ax = plt.subplots(figsize=(3.5, 2.4))
        methods = [r["model"] for r in global_rows]
        vals = [r["mae_nm_mean"] for r in global_rows]
        ax.bar(methods, vals, color=["#7aa6c2", "#c2a67a"][: len(methods)])
        ax.set_ylabel("MAE (nm)")
        savefig(fig, root / "global_vs_localA_6layer.png")


def load_stage23_local_a_reference():
    path = Path("results/stage23_from_scratch_v1/phase_final/architecture_comparison_current.csv")
    rows = read_csv(path)
    candidates = [r for r in rows if r.get("model") == "local_A_1024" and r.get("kind") == "formal"]
    complete = [r for r in candidates if r.get("training_status") == "complete"]
    selected = complete or candidates
    if not selected:
        return {}
    return min(selected, key=lambda r: float(r.get("mae_nm", "inf")))


def report(args, seed_summary, comparison_rows, global_note):
    best = min(seed_summary, key=lambda r: r["mae_nm_mean"] if "mae_nm_mean" in r else r["mae_nm"])
    text = f"""# Stage38 6-layer local_A validation

This experiment changes only the independent layer count from 20 to 6 while keeping the Stage23 local_A shared encoder plus per-layer heads, 1024-point single reflectance input, [10,50) nm range, and thickness+TMM spectral loss recipe.

Current status: {'smoke completed' if args.smoke else 'formal run completed'}.

Best local_A summary:

- MAE: {best.get('mae_nm_mean', best.get('mae_nm')):.4f} nm
- corr: {best.get('corr_mean', best.get('corr')):.4f}
- std ratio: {best.get('std_ratio_mean', best.get('std_ratio')):.4f}

The 20-layer comparison is read from existing Stage23 results and is not retrained here. Low spectrum MSE is not interpreted as correct thickness recovery.

Global CNN control: {global_note}
"""
    (Path(args.results_dir) / "stage38_report.md").write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results/stage38_localA_6layer_validation")
    parser.add_argument("--material-dir", default="materials")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--num-periods", type=int, default=3)
    parser.add_argument("--thickness-min", type=float, default=10.0)
    parser.add_argument("--thickness-max", type=float, default=50.0)
    parser.add_argument("--wavelength-min", type=float, default=400.0)
    parser.add_argument("--wavelength-max", type=float, default=900.0)
    parser.add_argument("--num-points", type=int, default=DEFAULT_POINTS)
    parser.add_argument("--train-samples", type=int, default=40000)
    parser.add_argument("--val-samples", type=int, default=8000)
    parser.add_argument("--external-samples-per-seed", type=int, default=4000)
    parser.add_argument("--train-seed", type=int, default=2330)
    parser.add_argument("--external-seeds", default="2341,2342")
    parser.add_argument("--model-seeds", default="0,1,2")
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--cnn-batch-size", "--batch-size", dest="cnn_batch_size", type=int, default=32)
    parser.add_argument("--tmm-micro-batch", type=int, default=2)
    parser.add_argument("--sim-batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--run-global-control", action="store_true")
    args = parser.parse_args()

    if args.num_layers != 2 * args.num_periods:
        raise ValueError("num_layers must equal 2*num_periods for (SiO2/TiO2)^N")
    if args.num_layers != 6:
        raise ValueError("Stage38 is fixed to 6 independent layers")
    if args.smoke:
        args.results_dir = "results/stage38_localA_6layer_validation_smoke"
        args.num_points = 128
        args.train_samples = 240
        args.val_samples = 60
        args.external_samples_per_seed = 48
        args.model_seeds = "0"
        args.epochs = 1
        args.cnn_batch_size = 16
        args.tmm_micro_batch = 2
        args.sim_batch_size = 16
    root = Path(args.results_dir)
    root.mkdir(parents=True, exist_ok=True)
    device = device_from_arg(args.device)
    model_seeds = [int(x) for x in args.model_seeds.split(",") if x.strip()]
    external_seeds = [int(x) for x in args.external_seeds.split(",") if x.strip()]
    config = vars(args).copy()
    config.update(
        {
            "materials": layer_materials(args.num_layers),
            "material_file_hashes": material_hashes(args.material_dir),
            "stage23_local_A_source": "src/stage23_from_scratch.py::LocalA1024",
            "stage23_defaults_preserved": True,
            "optimizer": "AdamW(lr=1e-3, weight_decay=1e-5)",
            "loss": "MSE thickness + calibrated_beta*(spectrum MSE + D1 loss)",
            "input_channels": ["R(lambda)", "lambda_normalized"],
        }
    )
    atomic_json(root / "config.json", config)

    x, d, _ = cache_dataset(args, "trainval", args.train_samples + args.val_samples, args.train_seed, device)
    train_x, train_d = x[: args.train_samples], d[: args.train_samples]
    val_x, val_d = x[args.train_samples :], d[args.train_samples :]
    if train_d.shape[1] != 6 or train_x.shape[1:] != (2, args.num_points):
        raise RuntimeError("smoke/data shape check failed")

    seed_rows, history_rows, per_rows, sample_rows = [], [], [], []
    best_pack = None
    for model_name in ["local_A"] + (["global"] if args.run_global_control else []):
        for seed in model_seeds:
            model, row, hist = train_one(args, model_name, seed, train_x, train_d, val_x, val_d, device)
            history_rows.extend(hist)
            ext_truth, ext_pred, ext_truth_r, ext_pred_r = [], [], [], []
            infer_start = time.time()
            for ext_seed in external_seeds:
                ex, ed, er = cache_dataset(args, f"external_{ext_seed}", args.external_samples_per_seed, ext_seed, device)
                pred, truth = predict_model(args, model, ex, ed, device)
                ext_pred.append(pred)
                ext_truth.append(truth)
                ext_truth_r.append(er)
                ext_pred_r.append(reconstruct(args, pred, device))
            inference_time = (time.time() - infer_start) / max(1, args.external_samples_per_seed * len(external_seeds))
            pred = np.concatenate(ext_pred)
            truth = np.concatenate(ext_truth)
            pred_r = np.concatenate(ext_pred_r)
            truth_r = np.concatenate(ext_truth_r)
            metrics = evaluate_arrays(args, pred, truth, pred_r, truth_r)
            row.update(metrics)
            row["single_sample_inference_time_s"] = float(inference_time)
            row["external_samples"] = int(len(truth))
            seed_rows.append(row)
            per_rows.extend(per_layer_metrics(model_name, seed, pred, truth))
            sample_rows.extend(sample_level_metrics(model_name, seed, pred, truth, pred_r, truth_r))
            if model_name == "local_A" and (best_pack is None or row["mae_nm"] < best_pack[4]):
                best_pack = (pred, truth, pred_r, truth_r, row["mae_nm"])

    local_rows = [r for r in seed_rows if r["model"] == "local_A"]
    formal = []
    for model_name in sorted({r["model"] for r in seed_rows}):
        rows = [r for r in seed_rows if r["model"] == model_name]
        formal.append(
            {
                "model": model_name,
                "num_model_seeds": len(rows),
                "mae_nm_mean": float(np.mean([r["mae_nm"] for r in rows])),
                "mae_nm_std": float(np.std([r["mae_nm"] for r in rows], ddof=0)),
                "normalized_mae_mean": float(np.mean([r["normalized_mae"] for r in rows])),
                "corr_mean": float(np.mean([r["corr"] for r in rows])),
                "std_ratio_mean": float(np.mean([r["std_ratio"] for r in rows])),
                "spectrum_mse_mean": float(np.mean([r["spectrum_mse"] for r in rows])),
                "d1_loss_mean": float(np.mean([r["d1_loss"] for r in rows])),
                "parameters_mean": float(np.mean([r["parameters"] for r in rows])),
                "training_time_s_mean": float(np.mean([r["training_time_s"] for r in rows])),
                "single_sample_inference_time_s_mean": float(np.mean([r["single_sample_inference_time_s"] for r in rows])),
                "midpoint_improvement_mean": float(np.mean([r["midpoint_improvement"] for r in rows])),
            }
        )

    ref20 = load_stage23_local_a_reference()
    six = formal[0]
    comp = []
    if ref20:
        mapping = [
            ("overall_mae", six["mae_nm_mean"], float(ref20["mae_nm"])),
            ("normalized_mae", six["normalized_mae_mean"], float(ref20["mae_nm"]) / 40.0),
            ("corr", six["corr_mean"], float(ref20["corr"])),
            ("std_ratio", six["std_ratio_mean"], float(ref20["std_ratio"])),
            ("spectrum_mse", six["spectrum_mse_mean"], float(ref20["spectrum_mse"])),
            ("model_seed_std", six["mae_nm_std"], np.nan),
            ("parameters", six["parameters_mean"], float(ref20["parameters"])),
            ("midpoint_improvement", six["midpoint_improvement_mean"], float(ref20.get("midpoint_improvement", "nan"))),
        ]
        for metric, a, b in mapping:
            comp.append({"metric": metric, "local_A_6layer": a, "local_A_20layer": b})
        comp.append({"metric": "mae_drop_fraction_6_vs_20", "local_A_6layer": float((float(ref20["mae_nm"]) - six["mae_nm_mean"]) / float(ref20["mae_nm"])), "local_A_20layer": ""})

    global_note = "not run; Stage22 6-layer quick CNN result is available but uses different conditions, so it is not written as a fair control"
    global_rows = []
    if args.run_global_control:
        global_rows = formal
        atomic_csv(root / "global_vs_localA_comparison.csv", formal)
        global_note = "run under the same generated Stage38 dataset and budget"

    atomic_csv(root / "seed_metrics.csv", seed_rows)
    atomic_csv(root / "formal_metrics.csv", formal)
    atomic_csv(root / "per_layer_metrics.csv", per_rows)
    atomic_csv(root / "sample_level_metrics.csv", sample_rows)
    atomic_csv(root / "six_vs_twenty_layer_comparison.csv", comp)
    arch = f"""Stage38 LocalAConfigurable

Source relationship: adapted from src/stage23_from_scratch.py::LocalA1024 without modifying Stage23.
Input: [batch, 2, {args.num_points}], channels = R(lambda), normalized wavelength.
Stack: Air/(SiO2/TiO2)^3/Si.
Output: [batch, 6], mapped as d = 10 + 40*sigmoid(logit).
Shared encoder: Conv1d 2->64 k9; residual 64 dilation 1/2/4; Conv1d 64->128 k7; residual 128 dilation 1/2/4; Conv1d 128->192 k5; residual 192 dilation 2/4; AdaptiveAvgPool1d(32).
Per-layer head: Conv1d 192->64 k3; residual 64 dilation 1/2; AdaptiveAvgPool1d(8); Linear 512->128->1.
Parameters local_A: {int(local_rows[0]['parameters']) if local_rows else 'NA'}
Stage23 default 20-layer code was not modified.
"""
    (root / "architecture_summary.txt").write_text(arch, encoding="utf-8")
    if best_pack:
        make_figures(args, seed_rows, history_rows, per_rows, sample_rows, (best_pack[0], best_pack[1], best_pack[2], best_pack[3]), comp, global_rows)
    report(args, formal, comp, global_note)


if __name__ == "__main__":
    main()
