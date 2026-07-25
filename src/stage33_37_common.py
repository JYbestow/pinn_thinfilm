"""Shared utilities for Stage33-37 single-spectrum thin-film studies.

These helpers keep the new diagnostic stages independent from historical
scripts while reusing the same physical setting and differentiable TMM.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

import stage13_single_spectrum_pinn as s13
from tmm_torch_differentiable import reflectance_normal_incidence_torch


LAYERS = 20
LOW = 10.0
HIGH = 50.0
WL_MIN = 400.0
WL_MAX = 900.0
DEFAULT_POINTS = 1024
KERNELS = (1, 5, 11, 21)


def set_seed(seed: int) -> None:
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def device_from_arg(name: str) -> torch.device:
    if name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def write_json(path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def write_csv(path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    if not fields:
        fields = ["status"]
        rows = [{"status": "empty"}]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def material_profiles(material_dir: str, points: int, device: torch.device):
    ns = argparse.Namespace(
        num_points=int(points),
        wavelength_min=WL_MIN,
        wavelength_max=WL_MAX,
        material_dir=material_dir,
    )
    wavelength, n_list, _, mats = s13.material_profiles(ns, LAYERS, device)
    return wavelength, torch.stack(n_list, dim=0), mats


def thickness_uniform(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    return rng.uniform(LOW, HIGH, size=(int(n), LAYERS)).astype(np.float32)


def spectra_from_thickness(
    thickness: np.ndarray,
    material_dir: str,
    points: int,
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    wavelength, n_profiles, _ = material_profiles(material_dir, points, device)
    thickness = np.asarray(thickness, dtype=np.float32)
    out = []
    for start in range(0, len(thickness), int(batch_size)):
        d = torch.from_numpy(thickness[start : start + int(batch_size)]).to(device)
        with torch.no_grad():
            r = reflectance_normal_incidence_torch(wavelength, d, n_profiles)
        out.append(r.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(out, axis=0) if out else np.empty((0, points), np.float32)


def build_inputs(reflectance: np.ndarray) -> np.ndarray:
    points = reflectance.shape[1]
    wl = np.linspace(-1.0, 1.0, points, dtype=np.float32)
    return np.stack([reflectance.astype(np.float32), np.broadcast_to(wl, reflectance.shape)], axis=1)


def make_dataset(args, split: str, n: int, seed: int, device: torch.device):
    root = Path(args.results_dir) / "cache"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{split}_seed{seed}_n{n}_p{args.num_points}.npz"
    if getattr(args, "resume", False) and path.exists():
        with np.load(path) as z:
            return z["x"], z["reflectance"], z["thickness"]
    d = thickness_uniform(n, seed)
    r = spectra_from_thickness(d, args.material_dir, args.num_points, device, args.sim_batch_size)
    x = build_inputs(r)
    np.savez_compressed(path, x=x, reflectance=r, thickness=d)
    return x, r, d


def thickness_mae(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    return np.abs(np.asarray(pred) - np.asarray(true)).mean(axis=-1)


def metric_dict(pred: np.ndarray, true: np.ndarray, prefix: str = "") -> dict:
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    corr = np.corrcoef(pred.ravel(), true.ravel())[0, 1] if pred.size > 1 else np.nan
    return {
        prefix + "mae_nm": float(np.abs(pred - true).mean()),
        prefix + "normalized_mae": float(np.abs(pred - true).mean() / (HIGH - LOW)),
        prefix + "corr": float(corr),
        prefix + "std_ratio": float(pred.std() / (true.std() + 1e-12)),
    }


def spectrum_metrics(pred_r: np.ndarray, true_r: np.ndarray) -> dict:
    pred = np.asarray(pred_r, dtype=np.float32)
    true = np.asarray(true_r, dtype=np.float32)
    mse = float(np.mean((pred - true) ** 2))
    losses = []
    a = torch.from_numpy(pred)
    b = torch.from_numpy(true)
    for k in KERNELS:
        if k == 1:
            losses.append(torch.mean((a - b) ** 2))
        else:
            losses.append(torch.mean((F.avg_pool1d(a[:, None], k, stride=1, padding=k // 2).squeeze(1) - F.avg_pool1d(b[:, None], k, stride=1, padding=k // 2).squeeze(1)) ** 2))
    return {"spectrum_mse": mse, "multiscale_spectrum_loss": float(torch.stack(losses).mean())}


def finite_difference_jacobian(
    thickness: np.ndarray,
    material_dir: str,
    points: int,
    device: torch.device,
    eps_nm: float = 0.2,
) -> np.ndarray:
    base = np.asarray(thickness, dtype=np.float32).reshape(1, LAYERS)
    rows = []
    for layer in range(LAYERS):
        plus = base.copy()
        minus = base.copy()
        plus[0, layer] = min(HIGH, plus[0, layer] + eps_nm)
        minus[0, layer] = max(LOW, minus[0, layer] - eps_nm)
        r = spectra_from_thickness(np.concatenate([plus, minus], axis=0), material_dir, points, device, 2)
        rows.append((r[0] - r[1]) / (plus[0, layer] - minus[0, layer] + 1e-12))
    return np.stack(rows, axis=1).astype(np.float32)


def jacobian_summary(j: np.ndarray) -> dict:
    s = np.linalg.svd(np.asarray(j, dtype=np.float64), compute_uv=False)
    p = s / (s.sum() + 1e-12)
    eff = math.exp(float(-(p * np.log(p + 1e-12)).sum()))
    cond = float(s[0] / max(s[-1], 1e-12))
    return {
        "sigma_max": float(s[0]),
        "sigma_min": float(s[-1]),
        "condition_number": cond,
        "effective_rank": eff,
        "relative_effective_rank": eff / LAYERS,
    }


def svd_projection_errors(j: np.ndarray, pred: np.ndarray, true: np.ndarray, tau: float):
    _, s, vt = np.linalg.svd(j.astype(np.float64), full_matrices=False)
    e = (np.asarray(pred, dtype=np.float64) - np.asarray(true, dtype=np.float64)) / (HIGH - LOW)
    coeff = vt @ e
    w = s / (s + tau)
    top = float(np.mean((coeff[:5]) ** 2))
    bottom = float(np.mean((coeff[-5:]) ** 2))
    lid = float(np.sum(w * coeff**2))
    return top, bottom, lid


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
            "figure.dpi": 120,
        }
    )


def save_png(fig, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--results-dir", default=None)
    p.add_argument("--material-dir", default="materials")
    p.add_argument("--device", default="cuda")
    p.add_argument("--num-points", type=int, default=DEFAULT_POINTS)
    p.add_argument("--sim-batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=3300)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true")
    return p


def heartbeat(results_dir, phase: str, extra: dict | None = None) -> None:
    payload = {"updated_at": time.strftime("%FT%T"), "phase": phase}
    if extra:
        payload.update(extra)
    write_json(Path(results_dir) / "heartbeat.json", payload)
    write_json(Path(results_dir) / "run_state.json", payload)

