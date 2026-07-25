"""Stage 17: optical-path-aware direct 20-layer inversion from one R(lambda).

This is intentionally a standalone experiment entry point.  It reuses Stage 13
for material interpolation, the validated differentiable normal-incidence TMM,
and the baseline CNN, but it neither changes nor writes Stage 13--16 results.
"""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import stage13_single_spectrum_pinn as s13
import stage8_random_multilayer_experiments as s8
from tmm_torch_differentiable import reflectance_normal_incidence_torch


SCRIPT_NAME = "stage17_optical_path_aware_pinn.py"
TRANSFORM_VERSION = "uniform_wavenumber_linear_interp_v1"
MODEL_NAMES = ["baseline_raw", "wavenumber_only", "dual_raw_wavenumber", "dual_layer_query_nn", "dual_layer_query_pinn"]


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    fields = list(rows[0])
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def material_hashes(material_dir):
    return {p.name: sha256(p) for p in sorted(Path(material_dir).glob("*.txt"))}


def git_snapshot(repo, target):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    status = subprocess.run(["git", "status", "--short"], cwd=repo, text=True, capture_output=True, check=False).stdout
    diff = subprocess.run(["git", "diff", "--name-only"], cwd=repo, text=True, capture_output=True, check=False).stdout
    target.write_text("git status --short\n" + status + "\ngit diff --name-only\n" + diff, encoding="utf-8")
    return set(line.strip() for line in status.splitlines() if line.strip()), set(line.strip() for line in diff.splitlines() if line.strip())


def parse_device(value):
    if value == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but unavailable; using CPU.")
        return torch.device("cpu")
    return torch.device(value)


def nm_to_norm(y, args):
    return (y - args.thickness_min) / (args.thickness_max - args.thickness_min)


def norm_to_nm(y, args):
    return args.thickness_min + (args.thickness_max - args.thickness_min) * y


def model_count(model):
    return sum(p.numel() for p in model.parameters())


def resample_uniform_wavenumber(reflectance, wavelength):
    """Deterministically resample R(lambda) onto ascending uniform nu=1/lambda."""
    nu = 1.0 / wavelength.astype(np.float64)
    uniform_nu = np.linspace(nu.min(), nu.max(), len(nu), dtype=np.float64)
    # np.interp requires an increasing x coordinate; lambda is increasing, nu is not.
    src_x = nu[::-1]
    values = np.empty_like(reflectance, dtype=np.float32)
    for i, row in enumerate(reflectance):
        values[i] = np.interp(uniform_nu, src_x, row[::-1]).astype(np.float32)
    nu_norm = (2.0 * (uniform_nu - uniform_nu.min()) / (uniform_nu.max() - uniform_nu.min()) - 1.0).astype(np.float32)
    return values, uniform_nu.astype(np.float32), nu_norm


def normalize_by_train(x, train_idx):
    mean = x[train_idx].mean(axis=(0, 2), keepdims=True).astype(np.float32)
    std = x[train_idx].std(axis=(0, 2), keepdims=True).clip(1e-6).astype(np.float32)
    return ((x - mean) / std).astype(np.float32), mean.reshape(-1), std.reshape(-1)


def build_features(reflectance, wavelength, train_idx):
    lambda_norm = (2.0 * (wavelength - wavelength.min()) / (wavelength.max() - wavelength.min()) - 1.0).astype(np.float32)
    r_nu, nu, nu_norm = resample_uniform_wavenumber(reflectance, wavelength)
    raw = np.stack([reflectance, np.broadcast_to(lambda_norm, reflectance.shape)], axis=1).astype(np.float32)
    wav = np.stack([r_nu, np.broadcast_to(nu_norm, r_nu.shape)], axis=1).astype(np.float32)
    raw, raw_mean, raw_std = normalize_by_train(raw, train_idx)
    wav, wav_mean, wav_std = normalize_by_train(wav, train_idx)
    return {"raw": raw, "wavenumber": wav, "lambda": wavelength.astype(np.float32), "nu": nu,
            "statistics": {"raw_mean": raw_mean.tolist(), "raw_std": raw_std.tolist(),
                           "wavenumber_mean": wav_mean.tolist(), "wavenumber_std": wav_std.tolist()}}


def apply_feature_statistics(reflectance, wavelength, statistics):
    lambda_norm = (2.0 * (wavelength - wavelength.min()) / (wavelength.max() - wavelength.min()) - 1.0).astype(np.float32)
    r_nu, nu, nu_norm = resample_uniform_wavenumber(reflectance, wavelength)
    raw = np.stack([reflectance, np.broadcast_to(lambda_norm, reflectance.shape)], axis=1).astype(np.float32)
    wav = np.stack([r_nu, np.broadcast_to(nu_norm, r_nu.shape)], axis=1).astype(np.float32)
    raw = (raw - np.asarray(statistics["raw_mean"], dtype=np.float32)[None, :, None]) / np.asarray(statistics["raw_std"], dtype=np.float32)[None, :, None]
    wav = (wav - np.asarray(statistics["wavenumber_mean"], dtype=np.float32)[None, :, None]) / np.asarray(statistics["wavenumber_std"], dtype=np.float32)[None, :, None]
    return {"raw": raw.astype(np.float32), "wavenumber": wav.astype(np.float32), "nu": nu}


def physical_dataset(args, device):
    """Generate/cache the shared Stage 17 train/validation/test physical samples once."""
    cache = Path(args.results_dir) / "phase_data"
    cache.mkdir(parents=True, exist_ok=True)
    payload = {"layers": 20, "samples": args.num_samples, "points": args.num_points,
               "seed": args.dataset_seed, "range": [args.thickness_min, args.thickness_max],
               "wavelength": [400.0, 900.0], "materials": material_hashes(args.material_dir),
               "transform": TRANSFORM_VERSION}
    key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
    path, manifest_path = cache / f"stage17_dataset_{key}.npz", cache / "dataset_manifest.json"
    if args.resume and path.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("config") == payload:
            with np.load(path) as z:
                data = {k: z[k] for k in z.files}
            print(f"dataset_cache_hit=True path={path}")
            return data, manifest
    ns = argparse.Namespace(num_points=args.num_points, wavelength_min=400.0, wavelength_max=900.0,
                            material_dir=args.material_dir)
    wavelength, n_list, _, materials = s13.material_profiles(ns, 20, device)
    rng = np.random.default_rng(args.dataset_seed)
    y = rng.uniform(args.thickness_min, args.thickness_max, (args.num_samples, 20)).astype(np.float32)
    r = np.empty((args.num_samples, args.num_points), np.float32)
    n_profiles = torch.stack(n_list, dim=0)
    for begin in range(0, len(y), args.sim_batch_size):
        end = min(begin + args.sim_batch_size, len(y))
        with torch.no_grad():
            r[begin:end] = reflectance_normal_incidence_torch(wavelength, torch.from_numpy(y[begin:end]).to(device), n_profiles).cpu().numpy()
    indices = rng.permutation(len(y))
    n_train, n_val = int(.70 * len(y)), int(.15 * len(y))
    data = {"y": y, "r": r, "train_idx": indices[:n_train], "val_idx": indices[n_train:n_train+n_val], "test_idx": indices[n_train+n_val:],
            "wavelength": wavelength.cpu().numpy().astype(np.float32)}
    np.savez_compressed(path, **data)
    manifest = {"created": datetime.now().isoformat(timespec="seconds"), "config": payload, "cache_path": str(path),
                "materials": materials, "dataset_generated_once": True, "spectrum_generation_count": 1}
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"dataset_generated_once=True spectrum_generation_count=1 dataset_cache_path={path}")
    return data, manifest


def external_dataset(args, device, statistics):
    phase = Path(args.results_dir) / "phase_data"
    path, manifest_path = phase / "external_dataset.npz", phase / "external_dataset_manifest.json"
    config = {"seed": args.external_seed, "samples": args.external_samples, "points": args.num_points,
              "range": [args.thickness_min, args.thickness_max], "materials": material_hashes(args.material_dir),
              "transform": TRANSFORM_VERSION}
    if args.resume and path.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("config") == config:
            with np.load(path) as z:
                return {k: z[k] for k in z.files}, manifest
    ns = argparse.Namespace(num_points=args.num_points, wavelength_min=400.0, wavelength_max=900.0, material_dir=args.material_dir)
    wavelength, n_list, _, _ = s13.material_profiles(ns, 20, device)
    rng = np.random.default_rng(args.external_seed)
    y = rng.uniform(args.thickness_min, args.thickness_max, (args.external_samples, 20)).astype(np.float32)
    r = np.empty((len(y), args.num_points), np.float32)
    profiles = torch.stack(n_list, dim=0)
    for begin in range(0, len(y), args.sim_batch_size):
        end = min(begin + args.sim_batch_size, len(y))
        with torch.no_grad():
            r[begin:end] = reflectance_normal_incidence_torch(wavelength, torch.from_numpy(y[begin:end]).to(device), profiles).cpu().numpy()
    features = apply_feature_statistics(r, wavelength.cpu().numpy(), statistics)
    data = {"y": y, "r": r, "raw": features["raw"], "wavenumber": features["wavenumber"], "wavelength": wavelength.cpu().numpy().astype(np.float32)}
    np.savez_compressed(path, **data)
    manifest = {"created": datetime.now().isoformat(timespec="seconds"), "config": config, "external_not_used_for_selection": True}
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return data, manifest


class NarrowEncoder(nn.Module):
    def __init__(self, num_channels=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(num_channels, 32, 7, padding=3), nn.BatchNorm1d(32), nn.ReLU(),
            s13.ResidualBlock1D(32, 1), s13.ResidualBlock1D(32, 2),
            nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
            s13.ResidualBlock1D(64, 2), nn.AdaptiveAvgPool1d(32),
        )
    def forward(self, x):
        return self.net(x)


class DualRawWavenumber(nn.Module):
    def __init__(self, points):
        super().__init__()
        self.raw_encoder, self.nu_encoder = NarrowEncoder(), NarrowEncoder()
        self.fuse = nn.Sequential(nn.Flatten(), nn.Linear(64 * 32 * 2, 512), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 20))
    def encode(self, raw, wav):
        return self.raw_encoder(raw), self.nu_encoder(wav)
    def forward(self, raw, wav):
        a, b = self.encode(raw, wav)
        return torch.sigmoid(self.head(self.fuse(torch.cat([a, b], dim=1))))


class LayerQueryNet(nn.Module):
    def __init__(self, points, attention_layers=2):
        super().__init__()
        self.raw_encoder, self.nu_encoder = NarrowEncoder(), NarrowEncoder()
        self.token_proj = nn.Linear(64, 128)
        self.query = nn.Parameter(torch.randn(20, 128) * .02)
        self.position = nn.Parameter(torch.randn(20, 128) * .02)
        self.material = nn.Embedding(2, 128)
        self.cross = nn.ModuleList([nn.MultiheadAttention(128, 4, batch_first=True) for _ in range(attention_layers)])
        self.norm1 = nn.ModuleList([nn.LayerNorm(128) for _ in range(attention_layers)])
        self.ff = nn.ModuleList([nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 128)) for _ in range(attention_layers)])
        self.norm2 = nn.ModuleList([nn.LayerNorm(128) for _ in range(attention_layers)])
        self.regressor = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
        self.last_attention = None
    def forward(self, raw, wav, capture_attention=False):
        a, b = self.raw_encoder(raw), self.nu_encoder(wav)
        tokens = torch.cat([a, b], dim=2).transpose(1, 2)  # [B,64,64]
        tokens = self.token_proj(tokens)
        material_ids = torch.arange(20, device=raw.device) % 2
        query = (self.query + self.position + self.material(material_ids)).unsqueeze(0).expand(raw.shape[0], -1, -1)
        weights = None
        for attention, norm1, ff, norm2 in zip(self.cross, self.norm1, self.ff, self.norm2):
            update, weights = attention(query, tokens, tokens, need_weights=capture_attention, average_attn_weights=True)
            query = norm1(query + update)
            query = norm2(query + ff(query))
        if capture_attention:
            self.last_attention = weights.detach().cpu()
        return torch.sigmoid(self.regressor(query).squeeze(-1))


def model_for(name, args):
    if name in {"baseline_raw", "wavenumber_only"}:
        return s13.Stage13CNN(2, args.num_points, 20)
    if name == "dual_raw_wavenumber":
        return DualRawWavenumber(args.num_points)
    if name in {"dual_layer_query_nn", "dual_layer_query_pinn"}:
        return LayerQueryNet(args.num_points)
    raise ValueError(name)


def forward_model(model, name, raw, wav, capture_attention=False):
    if name == "baseline_raw":
        return model(raw.reshape(raw.shape[0], -1))
    if name == "wavenumber_only":
        return model(wav.reshape(wav.shape[0], -1))
    if name == "dual_raw_wavenumber":
        return model(raw, wav)
    return model(raw, wav, capture_attention=capture_attention)


def make_loader(data, idx, args, seed, shuffle):
    ds = TensorDataset(torch.from_numpy(data["raw"][idx]), torch.from_numpy(data["wavenumber"][idx]), torch.from_numpy(data["y"][idx]))
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle, generator=generator if shuffle else None)


def multiscale_loss(recon, target, references):
    raw = s13.raw_physics_components(recon, target)
    normalized, _ = s13.normalized_physics_loss("multiscale", raw, references)
    return normalized, raw


def calibrate_beta(model, name, batch, data, args, device):
    raw, wav, y = [v.to(device) for v in batch]
    pred = forward_model(model, name, raw, wav)
    thick = F.smooth_l1_loss(pred, nm_to_norm(y, args))
    pred_nm = norm_to_nm(pred, args)
    recon = reflectance_normal_incidence_torch(data["wavelength_torch"], pred_nm, data["n_profiles"])
    target = raw[:, 0] * data["raw_std_torch"][0] + data["raw_mean_torch"][0]
    refs = s13.make_component_references(s13.raw_physics_components(recon, target))
    phys, _ = multiscale_loss(recon, target, refs)
    params = [p for p in model.parameters() if p.requires_grad]
    gt = torch.autograd.grad(thick, params, retain_graph=True, allow_unused=True)
    gp = torch.autograd.grad(phys, params, allow_unused=True)
    def norm(grads):
        values = [g.detach().reshape(-1) for g in grads if g is not None]
        vector = torch.cat(values) if values else torch.zeros(1, device=device)
        return torch.linalg.vector_norm(vector), bool(torch.isfinite(vector).all())
    nt, ft = norm(gt); np_, fp = norm(gp)
    beta = float(args.physics_gradient_target * nt.item() / (np_.item() + 1e-12))
    clipped = beta < 1e-4 or beta > .5
    beta = float(np.clip(beta, 1e-4, .5))
    if not (ft and fp and np_.item() > 0):
        raise RuntimeError("Non-finite or zero differentiable-TMM gradient during PINN calibration.")
    return beta, refs, {"grad_norm_thickness": float(nt.item()), "grad_norm_physics": float(np_.item()), "weighted_gradient_ratio": float(beta * np_.item() / (nt.item() + 1e-12)), "beta_clipped": clipped}


def reconstruct_metrics(pred_nm, true_nm, spectra, data, args, device):
    n = len(pred_nm); recon_all = []
    for start in range(0, n, args.sim_batch_size):
        d = torch.from_numpy(pred_nm[start:start+args.sim_batch_size]).to(device)
        with torch.no_grad():
            recon_all.append(reflectance_normal_incidence_torch(data["wavelength_torch"], d, data["n_profiles"]).cpu().numpy())
    recon = np.concatenate(recon_all).astype(np.float32)
    diff = recon - spectra
    per_layer, corrs, ratios = [], [], []
    for layer in range(20):
        p, y = pred_nm[:, layer], true_nm[:, layer]
        corr = s8.safe_pearson_corr(y, p)
        ratio = float(np.std(p) / (np.std(y) + 1e-12))
        per_layer.append({"layer_index": layer+1, "material": "SiO2" if layer % 2 == 0 else "TiO2", "layer_mae_nm": float(np.mean(np.abs(p-y))), "layer_corr": corr, "layer_std_ratio": ratio})
        corrs.append(corr); ratios.append(ratio)
    finite_corrs = np.asarray([v for v in corrs if np.isfinite(v)], dtype=float)
    finite_ratios = np.asarray([v for v in ratios if np.isfinite(v)], dtype=float)
    mean_corr = float(finite_corrs.mean()) if len(finite_corrs) else 0.0
    median_corr = float(np.median(finite_corrs)) if len(finite_corrs) else 0.0
    mean_ratio = float(finite_ratios.mean()) if len(finite_ratios) else 0.0
    median_ratio = float(np.median(finite_ratios)) if len(finite_ratios) else 0.0
    n650 = data["n_profiles"].detach().cpu().numpy()[1:21, np.argmin(np.abs(data["wavelength_torch"].cpu().numpy() - 650))].real
    opd_error = np.abs(pred_nm @ n650 - true_nm @ n650)
    sio2 = np.arange(20) % 2 == 0
    raw = torch.from_numpy(recon); target = torch.from_numpy(spectra)
    raw_components = s13.raw_physics_components(raw, target)
    return {"mae_nm": float(np.mean(np.abs(pred_nm-true_nm))), "median_sample_mae_nm": float(np.median(np.mean(np.abs(pred_nm-true_nm), axis=1)),),
            "normalized_mae": float(np.mean(np.abs(pred_nm-true_nm))/40.), "mean_layer_corr": mean_corr, "median_layer_corr": median_corr,
            "mean_std_ratio": mean_ratio, "median_std_ratio": median_ratio, "spectrum_mse": float(np.mean(diff*diff)),
            "multiscale_spectrum_loss": float(raw_components["multiscale"]), "optical_path_mae_nm": float(np.mean(opd_error)),
            "SiO2_mae_nm": float(np.mean(np.abs(pred_nm[:,sio2]-true_nm[:,sio2]))), "TiO2_mae_nm": float(np.mean(np.abs(pred_nm[:,~sio2]-true_nm[:,~sio2]))),
            "per_layer": per_layer, "reconstruction": recon}


def evaluate(model, name, data, idx, args, device):
    model.eval(); preds = []; begin = time.time()
    with torch.no_grad():
        for start in range(0, len(idx), args.batch_size):
            sl = idx[start:start+args.batch_size]
            raw = torch.from_numpy(data["raw"][sl]).to(device); wav = torch.from_numpy(data["wavenumber"][sl]).to(device)
            preds.append(norm_to_nm(forward_model(model, name, raw, wav), args).cpu().numpy())
    elapsed = time.time()-begin
    pred = np.concatenate(preds).astype(np.float32)
    metrics = reconstruct_metrics(pred, data["y"][idx], data["r"][idx], data, args, device)
    metrics["inference_seconds_per_sample"] = elapsed/max(len(idx),1)
    return metrics, pred


def train_one(name, data, args, output, device):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    checkpoint, summary_path = output / "best_model.pt", output / "summary.csv"
    cfg = {"name": name, "seed": args.model_seed, "points": args.num_points, "samples": args.num_samples, "epochs": args.epochs,
           "physics_target": args.physics_gradient_target, "opd_weight": args.optical_path_weight, "materials": material_hashes(args.material_dir)}
    cfg_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    manifest = output / "manifest.json"
    if args.resume and checkpoint.exists() and summary_path.exists() and manifest.exists() and json.loads(manifest.read_text()).get("config_hash") == cfg_hash:
        return next(csv.DictReader(summary_path.open(encoding="utf-8"))), checkpoint
    set_seed(args.model_seed)
    model = model_for(name, args).to(device)
    if model_count(model) > 4_000_000 and "layer_query" in name:
        raise RuntimeError(f"Layer-query model exceeds 4M parameters: {model_count(model)}")
    loader = make_loader(data, data["train_idx"], args, args.model_seed, True)
    val_loader = make_loader(data, data["val_idx"], args, args.model_seed, False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    is_pinn = name == "dual_layer_query_pinn"
    first_batch = next(iter(loader))
    beta, refs, calibration = (0.0, None, {"weighted_gradient_ratio": 0.0, "beta_clipped": False})
    if is_pinn:
        beta, refs, calibration = calibrate_beta(model, name, first_batch, data, args, device)
        print(f"{name}: strict differentiable-TMM PINN calibrated_beta={beta:.6g}")
    best, best_epoch, history = float("inf"), 0, []
    start_time = time.time()
    for epoch in range(1, args.epochs+1):
        model.train(); losses=[]; tl=[]; pl=[]; ol=[]
        active = 0.0 if epoch == 1 else (0.5*beta if epoch == 2 else beta)
        for raw, wav, y in loader:
            raw, wav, y = raw.to(device), wav.to(device), y.to(device)
            pred = forward_model(model, name, raw, wav)
            thickness = F.smooth_l1_loss(pred, nm_to_norm(y,args)); physics = torch.zeros((), device=device); opd=torch.zeros((),device=device)
            if is_pinn and active > 0:
                pred_nm = norm_to_nm(pred,args); target = raw[:,0]*data["raw_std_torch"][0]+data["raw_mean_torch"][0]
                recon = reflectance_normal_incidence_torch(data["wavelength_torch"], pred_nm, data["n_profiles"])
                physics, _ = multiscale_loss(recon,target,refs)
                opd = F.smooth_l1_loss((pred_nm*data["n650_torch"]).sum(1)/data["opd_scale"], (y*data["n650_torch"]).sum(1)/data["opd_scale"])
            total = thickness + active*physics + (args.optical_path_weight if active>0 else 0.0)*opd
            opt.zero_grad(); total.backward(); opt.step()
            losses.append(float(total.detach().cpu())); tl.append(float(thickness.detach().cpu())); pl.append(float(physics.detach().cpu()) if is_pinn and active>0 else np.nan); ol.append(float(opd.detach().cpu()) if is_pinn and active>0 else np.nan)
        model.eval(); val_pred=[]
        with torch.no_grad():
            for raw,wav,_ in val_loader:
                val_pred.append(norm_to_nm(forward_model(model,name,raw.to(device),wav.to(device)),args).cpu().numpy())
        val_pred=np.concatenate(val_pred); val_mae=float(np.mean(np.abs(val_pred-data["y"][data["val_idx"]]))); val_metrics=reconstruct_metrics(val_pred,data["y"][data["val_idx"]],data["r"][data["val_idx"]],data,args,device)
        row={"model":name,"epoch":epoch,"active_beta":active,"train_total_loss":np.mean(losses),"train_thickness_loss":np.mean(tl),"train_physics_loss":np.nanmean(pl) if active>0 else np.nan,"train_optical_path_loss":np.nanmean(ol) if active>0 else np.nan,"validation_mae_nm":val_mae,"validation_spectrum_mse":val_metrics["spectrum_mse"]}
        history.append(row)
        print(f"{name} epoch={epoch}/{args.epochs} beta={active:.5g} loss={row['train_total_loss']:.5g} val_mae={val_mae:.4f}")
        if val_mae < best:
            best, best_epoch = val_mae, epoch; torch.save(model.state_dict(), checkpoint)
    elapsed=time.time()-start_time
    write_csv(output/"training_history.csv",history)
    model.load_state_dict(torch.load(checkpoint,map_location=device)); val_metrics,_=evaluate(model,name,data,data["val_idx"],args,device)
    summary={"model":name,"parameter_count":model_count(model),"train_time_seconds":elapsed,"best_epoch":best_epoch,"best_val_mae_nm":best,"calibrated_beta":beta,"weighted_gradient_ratio":calibration["weighted_gradient_ratio"],"beta_clipped":calibration["beta_clipped"],**{k:v for k,v in val_metrics.items() if k not in {"per_layer","reconstruction"}}}
    write_csv(summary_path,[summary]); manifest.write_text(json.dumps({"script":SCRIPT_NAME,"created":datetime.now().isoformat(),"config":cfg,"config_hash":cfg_hash,"strict_differentiable_tmm":is_pinn,"calibrated_beta":beta},indent=2),encoding="utf-8")
    return summary,checkpoint


def add_tmm_context(data, args, device, statistics):
    ns=argparse.Namespace(num_points=args.num_points,wavelength_min=400.0,wavelength_max=900.0,material_dir=args.material_dir)
    wavelength,n_list,_,_=s13.material_profiles(ns,20,device)
    data["wavelength_torch"]=wavelength; data["n_profiles"]=torch.stack(n_list,dim=0)
    data["raw_mean_torch"]=torch.tensor(statistics["raw_mean"],device=device); data["raw_std_torch"]=torch.tensor(statistics["raw_std"],device=device)
    n650=data["n_profiles"][1:21,torch.argmin(torch.abs(wavelength-650)).item()].real.float(); data["n650_torch"]=n650; data["opd_scale"]=float(n650.mean().item()*20*50)
    return data


def fft_analysis(data, idx):
    r_lambda=data["r"][idx]; r_nu,_nu,_=resample_uniform_wavenumber(r_lambda,data["wavelength"])
    extrema=lambda a: np.sum(((a[:,1:-1]-a[:,:-2])*(a[:,1:-1]-a[:,2:])>0),axis=1)
    freq=np.argmax(np.abs(np.fft.rfft(r_nu-r_nu.mean(1,keepdims=True),axis=1))[:,1:],axis=1)+1
    return {"mean_lambda_extrema":float(extrema(r_lambda).mean()),"mean_wavenumber_extrema":float(extrema(r_nu).mean()),"fft_frequency_optical_path_corr":s8.safe_pearson_corr(freq.astype(float),data["y"][idx].sum(1))}


def plot_results(rows, layers, output):
    output=Path(output); names=[r["model"] for r in rows]
    def bar(key,file,ylabel):
        plt.figure(figsize=(9,4)); plt.bar(names,[float(r[key]) for r in rows]); plt.ylabel(ylabel); plt.xticks(rotation=20,ha="right"); plt.tight_layout(); plt.savefig(output/file,dpi=200); plt.close()
    bar("mae_nm","model_mae_comparison.png","External MAE (nm)"); bar("mean_layer_corr","model_corr_comparison.png","Mean layer correlation"); bar("mean_std_ratio","model_std_ratio_comparison.png","Mean std ratio")
    plt.figure(figsize=(10,4))
    for name, table in layers.items(): plt.plot([r["layer_index"] for r in table],[r["layer_mae_nm"] for r in table],marker="o",label=name)
    plt.xlabel("Layer");plt.ylabel("MAE (nm)");plt.legend(fontsize=7);plt.tight_layout();plt.savefig(output/"per_layer_mae.png",dpi=200);plt.close()


def plot_input_and_prediction_diagnostics(external, predictions, output):
    output = Path(output)
    r_nu, nu, _ = resample_uniform_wavenumber(external["r"][:1], external["wavelength"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    axes[0].plot(external["wavelength"], external["r"][0]); axes[0].set(xlabel="Wavelength (nm)", ylabel="Reflectance", title="Measured R(lambda)")
    axes[1].plot(nu, r_nu[0]); axes[1].set(xlabel="Wavenumber (1/nm)", ylabel="Reflectance", title="Deterministic R(nu) resampling")
    fig.tight_layout(); fig.savefig(output / "wavelength_vs_wavenumber_examples.png", dpi=200); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(external["y"].reshape(-1), bins=40, alpha=.45, label="true")
    for name, pred in predictions.items(): ax.hist(pred.reshape(-1), bins=40, histtype="step", linewidth=1.2, label=name)
    ax.set(xlabel="Thickness (nm)", ylabel="Count", title="External thickness distributions"); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(output / "predicted_distribution.png", dpi=200); plt.close(fig)


def attention_plot(model, external, args, output, device):
    if not isinstance(model,LayerQueryNet): return
    with torch.no_grad(): forward_model(model,"dual_layer_query_nn",torch.from_numpy(external["raw"][:1]).to(device),torch.from_numpy(external["wavenumber"][:1]).to(device),True)
    a=model.last_attention[0].numpy(); fig,ax=plt.subplots(figsize=(10,5)); im=ax.imshow(a,aspect="auto",cmap="viridis");ax.set_xlabel("Spectral token");ax.set_ylabel("Layer query");fig.colorbar(im,ax=ax,label="Attention weight");fig.tight_layout();fig.savefig(Path(output)/"layer_query_attention.png",dpi=200);plt.close(fig)
    write_csv(Path(output)/"attention_summary.csv",[{"attention_is_explanatory_not_causal":True,"shape":str(a.shape),"layers_saved":"1,5,10,15,20"}])


def dry_run(args):
    print("Stage 17 dry run")
    print("task: one normal-incidence R(lambda), Air/(SiO2/TiO2)^10/Si, 20 independent 30-70 nm layers")
    print("models: " + ", ".join(MODEL_NAMES)); print("training models: 5; multi-candidate: False; TFNN: False; multi-angle/polarization/transmission: False")
    print("input representations: raw [B,2,256], uniform-wavenumber [B,2,256], dual uses both representations of same spectrum")
    print("PINN: real differentiable TMM plus multiscale loss and 650 nm optical-path auxiliary loss")
    print(f"dataset_seed={args.dataset_seed}, external_seed={args.external_seed}, samples={args.num_samples}, external_samples={args.external_samples}")
    print("night/full experiment: False; output: " + str(args.results_dir))


def main():
    p=argparse.ArgumentParser(description="Stage 17 optical-path-aware direct PINN.")
    p.add_argument("--run-stage17-quick",action="store_true"); p.add_argument("--dry-run",action="store_true");p.add_argument("--resume",action="store_true")
    p.add_argument("--results-dir",default="results_smoke/stage17_optical_path_aware_quick_v1");p.add_argument("--material-dir",default="materials")
    p.add_argument("--num-samples",type=int,default=5000);p.add_argument("--external-samples",type=int,default=1000);p.add_argument("--dataset-seed",type=int,default=1313);p.add_argument("--external-seed",type=int,default=1717)
    p.add_argument("--num-points",type=int,default=256);p.add_argument("--epochs",type=int,default=8);p.add_argument("--batch-size",type=int,default=128);p.add_argument("--model-seed",type=int,default=42);p.add_argument("--learning-rate",type=float,default=1e-3);p.add_argument("--weight-decay",type=float,default=0.0)
    p.add_argument("--thickness-min",type=float,default=30.0);p.add_argument("--thickness-max",type=float,default=70.0);p.add_argument("--physics-gradient-target",type=float,default=.03);p.add_argument("--optical-path-weight",type=float,default=.05);p.add_argument("--sim-batch-size",type=int,default=256);p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    args=p.parse_args()
    if args.dry_run: dry_run(args); return
    if not args.run_stage17_quick: p.error("Use --run-stage17-quick or --dry-run.")
    if args.num_points!=256 or args.thickness_min!=30 or args.thickness_max!=70: raise ValueError("Stage 17 quick task is fixed at 256 points and 30-70 nm.")
    repo=Path(__file__).resolve().parents[1]; output=Path(args.results_dir);output.mkdir(parents=True,exist_ok=True); before,_=git_snapshot(repo,output/"git_status_start.txt")
    device=parse_device(args.device); data,_=physical_dataset(args,device); features=build_features(data["r"],data["wavelength"],data["train_idx"]);data.update(features);add_tmm_context(data,args,device,features["statistics"])
    # Structural equivalence check: baseline_raw is exactly Stage13CNN with identical weights.
    a=s13.Stage13CNN(2,args.num_points,20).eval();b=model_for("baseline_raw",args).eval();b.load_state_dict(a.state_dict());probe=torch.randn(2,2,args.num_points)
    if not torch.allclose(a(probe.reshape(2,-1)),b(probe.reshape(2,-1)),atol=1e-6): raise RuntimeError("baseline_raw differs from Stage13CNN.")
    phase=output/"phase_training"; summaries=[];models={}
    for name in MODEL_NAMES:
        summary,checkpoint=train_one(name,data,args,phase/name,device); summary={k:(float(v) if isinstance(v,np.generic) else v) for k,v in summary.items()};summaries.append(summary)
        model=model_for(name,args).to(device);model.load_state_dict(torch.load(checkpoint,map_location=device));model.eval();models[name]=model
    write_csv(phase/"model_summary.csv",summaries)
    combined_history=[]
    for name in MODEL_NAMES:
        history_path=phase/name/"training_history.csv"
        if history_path.exists():
            combined_history.extend(csv.DictReader(history_path.open(encoding="utf-8")))
    write_csv(phase/"training_history.csv",combined_history)
    external,_=external_dataset(args,device,features["statistics"]);add_tmm_context(external,args,device,features["statistics"])
    external_rows=[];layers={};per_sample=[];external_predictions={}
    for name,model in models.items():
        metrics,pred=evaluate(model,name,external,np.arange(len(external["y"])),args,device);row={"model":name,**{k:v for k,v in metrics.items() if k not in {"per_layer","reconstruction"}},"parameter_count":model_count(model),"train_time_seconds":next(float(s["train_time_seconds"]) for s in summaries if s["model"]==name)};external_rows.append(row);layers[name]=metrics["per_layer"];external_predictions[name]=pred
        per_sample.extend({"model":name,"sample_index":i,"sample_mae_nm":float(np.mean(np.abs(pred[i]-external["y"][i])))} for i in range(len(pred)))
    test_phase=output/"phase_external_test";write_csv(test_phase/"external_summary.csv",external_rows);write_csv(test_phase/"external_per_layer.csv",[dict(model=n,**r) for n,table in layers.items() for r in table]);write_csv(test_phase/"external_per_sample.csv",per_sample)
    analysis=output/"phase_analysis";analysis.mkdir(exist_ok=True);write_csv(analysis/"fft_optical_path_correlation.csv",[fft_analysis(external,np.arange(len(external["y"])))])
    r_nu, _, _ = resample_uniform_wavenumber(external["r"][:100], external["wavelength"])
    write_csv(output/"phase_data"/"wavenumber_transform_check.csv", [{"transform_version":TRANSFORM_VERSION,"input_points":args.num_points,"output_points":args.num_points,"finite":bool(np.isfinite(r_nu).all()),"reflectance_range_min":float(r_nu.min()),"reflectance_range_max":float(r_nu.max())}])
    plot_results(external_rows,layers,output);plot_input_and_prediction_diagnostics(external,external_predictions,output);attention_plot(models["dual_layer_query_nn"],external,args,output,device)
    # Representative direct spectrum reconstruction: baseline and final direct PINN.
    fig,ax=plt.subplots(figsize=(9,4));idx=0;ax.plot(external["wavelength"],external["r"][idx],label="measured R")
    for name in ("baseline_raw","dual_layer_query_pinn"):
        metrics,pred=evaluate(models[name],name,external,np.array([idx]),args,device);ax.plot(external["wavelength"],metrics["reconstruction"][0],label=name)
    ax.set_xlabel("Wavelength (nm)");ax.set_ylabel("Reflectance");ax.legend();fig.tight_layout();fig.savefig(output/"spectrum_reconstruction.png",dpi=200);plt.close(fig)
    base=next(r for r in external_rows if r["model"]=="baseline_raw");best=min(external_rows,key=lambda r:r["mae_nm"]);layer_improved=sum(a["layer_mae_nm"]<b["layer_mae_nm"] for a,b in zip(layers[best["model"]],layers["baseline_raw"]))
    success=best["mae_nm"]<=base["mae_nm"]-.2 and best["mean_layer_corr"]>=base["mean_layer_corr"] and best["mean_std_ratio"]>=base["mean_std_ratio"] and layer_improved>=12
    report=["# Stage 17 quick report","",f"All models use one normal-incidence reflection spectrum only. Wavenumber input is a deterministic resampling of that same spectrum ({TRANSFORM_VERSION}).","",f"Best external direct model: {best['model']}, MAE={best['mae_nm']:.4f} nm.",f"Baseline external MAE: {base['mae_nm']:.4f} nm.",f"Night-run success criteria met: {success}.","", "The PINN uses real differentiable TMM; lower spectrum error is reported separately from thickness MAE and is not treated as uniqueness evidence."]
    (output/"stage17_optical_path_aware_quick_report.md").write_text("\n".join(report),encoding="utf-8")
    after,_=git_snapshot(repo,output/"git_status_end.txt");new=after-before;allowed={f"?? src/{SCRIPT_NAME}"};unexpected={x for x in new if x not in allowed and not x.startswith("?? results_smoke/")}
    if unexpected: raise RuntimeError(f"Unexpected worktree changes from Stage 17: {sorted(unexpected)}")
    print("Stage 17 quick complete", json.dumps({"best":best["model"],"success":success,"results_dir":str(output)},ensure_ascii=False))


if __name__ == "__main__":
    main()
