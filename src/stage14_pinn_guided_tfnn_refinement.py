"""Stage 14: PINN-guided TFNN-style differentiable-TMM refinement.

This script is intentionally independent from Stage 13 orchestration. It reuses
Stage 13's CNN, material interpolation and validated differentiable TMM, but
does not alter any prior experiment or documentation.
"""

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import stage13_single_spectrum_pinn as s13
import stage8_random_multilayer_experiments as s8
from tmm_torch_differentiable import reflectance_normal_incidence_torch


STAGE14_SCRIPT = "stage14_pinn_guided_tfnn_refinement.py"


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    fields = list(rows[0].keys())
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def safe_float(row, key, default=np.nan):
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return default


def parse_csv(text, cast=str):
    return [cast(item.strip()) for item in str(text).split(",") if item.strip()]


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def material_hashes(material_dir):
    return {p.name: sha256_file(p) for p in sorted(Path(material_dir).glob("*.txt"))}


def namespace_with(args, **changes):
    copied = argparse.Namespace(**vars(args))
    for key, value in changes.items():
        setattr(copied, key, value)
    return copied


def expected_checkpoint_config(args, variant):
    return {
        "material_file_hashes": material_hashes(args.material_dir),
        "thickness_range": [float(args.thickness_min), float(args.thickness_max)],
        "total_layers": 20,
        "wavelength_range": [400.0, 900.0],
        "num_points": int(args.num_points),
        "dataset_seed": 1313,
        "model_seed": int(args.model_seed),
        "variant": variant,
        "num_samples": 5000,
        "epochs": 8,
        "batch_size": 128,
        "input_mode": "r_plus_wavelength",
        "architecture": s13.model_architecture_signature(20, 2, args.num_points),
    }


def manifest_matches(manifest, expected):
    cfg = manifest.get("run_config", {})
    fields = {
        "material_file_hashes": manifest.get("material_files_sha256"),
        "thickness_range": manifest.get("thickness_range"),
        "total_layers": manifest.get("total_layers"),
        "wavelength_range": manifest.get("wavelength_range"),
        "num_points": manifest.get("num_points"),
        "dataset_seed": manifest.get("dataset_seed"),
        "model_seed": cfg.get("model_seed"),
        "variant": manifest.get("physics_loss_variant"),
        "num_samples": cfg.get("num_samples"),
        "epochs": cfg.get("epochs"),
        "batch_size": cfg.get("batch_size"),
        "input_mode": manifest.get("input_mode"),
        "architecture": cfg.get("model_architecture"),
    }
    return all(fields[key] == value for key, value in expected.items())


def find_checkpoint(args, variant):
    roots = [
        Path("results_smoke/stage13_physics_loss_quick_v1"),
        Path("results_smoke/stage13_range_scaling_quick_v1"),
    ]
    expected = expected_checkpoint_config(args, variant)
    matches = []
    for root in roots:
        if not root.exists():
            continue
        for manifest_path in root.rglob("run_manifest.json"):
            checkpoint = manifest_path.parent / "best_model.pt"
            if not checkpoint.exists():
                continue
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            if manifest_matches(manifest, expected):
                matches.append((checkpoint, manifest_path, manifest))
    if not matches:
        return None
    matches.sort(key=lambda item: str(item[0]))
    return matches[0]


def build_external_dataset(args):
    out = Path(args.results_dir)
    path = out / "external_dataset.npz"
    manifest_path = out / "external_dataset_manifest.json"
    expected = {
        "seed": int(args.external_dataset_seed), "samples": int(args.external_num_samples),
        "calibration_size": int(args.calibration_size), "test_size": int(args.test_size),
        "num_points": int(args.num_points), "thickness_range": [args.thickness_min, args.thickness_max],
        "material_hashes": material_hashes(args.material_dir),
    }
    if args.resume and path.exists() and manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("config") == expected:
            with np.load(path) as saved:
                arrays = {key: saved[key] for key in saved.files}
            return arrays, existing
    if args.calibration_size + args.test_size != args.external_num_samples:
        raise ValueError("calibration-size + test-size must equal external-num-samples.")
    device = torch.device(args.device)
    material_args = namespace_with(args, num_points=args.num_points, wavelength_min=400.0, wavelength_max=900.0)
    wavelength, n_list, n_np, materials = s13.material_profiles(material_args, 20, device)
    rng = np.random.default_rng(args.external_dataset_seed)
    thickness = rng.uniform(args.thickness_min, args.thickness_max, size=(args.external_num_samples, 20)).astype(np.float32)
    spectra = np.empty((args.external_num_samples, args.num_points), dtype=np.float32)
    for start in range(0, len(thickness), args.sim_batch_size):
        end = min(start + args.sim_batch_size, len(thickness))
        with torch.no_grad():
            r = reflectance_normal_incidence_torch(wavelength, torch.from_numpy(thickness[start:end]).to(device), torch.stack(n_list, dim=0))
        spectra[start:end] = r.cpu().numpy().astype(np.float32)
    x, channel_names = s13.build_inputs(material_args, spectra, "r_plus_wavelength", n_np)
    permutation = rng.permutation(args.external_num_samples)
    arrays = {
        "x": x.astype(np.float32), "y": thickness, "r": spectra,
        "calibration_idx": permutation[: args.calibration_size],
        "test_idx": permutation[args.calibration_size :],
    }
    np.savez_compressed(path, **arrays)
    manifest = {
        "script": STAGE14_SCRIPT, "created": datetime.now().isoformat(timespec="seconds"), "config": expected,
        "channel_names": channel_names, "num_channels": len(channel_names), "input_dim": int(x.shape[1]),
        "material_files_sha256": expected["material_hashes"], "external_data_is_not_training_data": True,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return arrays, manifest


def dataset_for_tmm(args, external):
    device = torch.device(args.device)
    material_args = namespace_with(args, num_points=args.num_points, wavelength_min=400.0, wavelength_max=900.0)
    wavelength, n_list, _, materials = s13.material_profiles(material_args, 20, device)
    return {
        **external, "wavelength": wavelength, "n_profiles_torch": torch.stack(n_list, dim=0),
        "num_channels": 2, "total_layers": 20, "materials": materials,
    }


def load_model_predictions(args, data, checkpoint):
    device = torch.device(args.device)
    model = s13.Stage13CNN(2, args.num_points, 20).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()
    pieces = []
    with torch.no_grad():
        for start in range(0, len(data["x"]), args.refinement_batch_size):
            x = torch.from_numpy(data["x"][start : start + args.refinement_batch_size]).to(device)
            pieces.append(s13.norm_to_nm(model(x), args).cpu().numpy())
    return np.concatenate(pieces).astype(np.float32)


def build_or_reuse_initializers(args, data):
    phase = Path(args.results_dir) / "phase_model_initializers"
    phase.mkdir(parents=True, exist_ok=True)
    outputs, provenance = {}, []
    for variant in ("nn", "multiscale"):
        found = find_checkpoint(args, variant)
        if found:
            checkpoint, manifest_path, manifest = found
            source = "reused"
        else:
            source = "trained_stage14"
            train_args = namespace_with(
                args, results_dir=str(Path(args.results_dir) / "initializer_training"), num_samples=5000,
                epochs=8, batch_size=128, dataset_seed=1313, input_modes="r_plus_wavelength",
                pinn_warmup_epochs=1, pinn_ramp_epochs=2, physics_gradient_target=0.03,
            )
            physical = s13.generate_or_load_dataset(train_args, 20)
            dataset = s13.split_data_for_mode(train_args, "r_plus_wavelength", cached_physical_data=physical)
            run_dir = Path(args.results_dir) / "initializer_training" / f"{variant}_seed_{args.model_seed}"
            summary, _, _ = s13.train_physics_loss_variant(train_args, dataset, variant, args.model_seed, run_dir)
            checkpoint, manifest_path = run_dir / "best_model.pt", run_dir / "run_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        predictions = load_model_predictions(args, data, checkpoint)
        outputs[variant] = predictions
        provenance.append({"variant": variant, "source": source, "checkpoint": str(checkpoint), "manifest": str(manifest_path), "calibrated_beta": manifest.get("calibrated_beta", 0.0)})
    baseline = np.full_like(data["y"], 0.5 * (args.thickness_min + args.thickness_max))
    rows, layer_rows = [], []
    for name, prediction in {"midpoint_baseline": baseline, "nn": outputs["nn"], "pinn_multiscale": outputs["multiscale"]}.items():
        metrics, per_layer, _, _ = evaluate_method(args, data, prediction)
        rows.append({"method": name, **metrics})
        layer_rows.extend([dict(row, method=name) for row in per_layer])
    write_csv(phase / "initializer_summary.csv", rows)
    write_csv(phase / "initializer_per_layer.csv", layer_rows)
    write_csv(phase / "initializer_provenance.csv", provenance)
    return outputs, provenance


def reconstruct_torch(data, thickness):
    return reflectance_normal_incidence_torch(data["wavelength"], thickness, data["n_profiles_torch"])


def refinement_references(args, data, init_prediction, calibration_idx):
    device = torch.device(args.device)
    index = calibration_idx[: min(args.refinement_batch_size, len(calibration_idx))]
    init = torch.from_numpy(init_prediction[index]).to(device)
    target = torch.from_numpy(data["r"][index]).to(device)
    with torch.no_grad():
        raw = s13.raw_physics_components(reconstruct_torch(data, init), target)
    return s13.make_component_references(raw)


def per_sample_spectrum_loss(recon, target, loss_name, references=None):
    if loss_name == "paper_mse":
        return torch.mean((recon - target) ** 2, dim=1)
    raw = s13.raw_physics_components(recon, target)
    normalized = {key: raw[key] / references[key] for key in raw}
    # Per-sample multiscale form; references are detached calibration scales.
    values = []
    for kernel in (1, 5, 11, 21):
        rr = s13.smooth_spectrum(recon, kernel)
        tt = s13.smooth_spectrum(target, kernel)
        values.append(torch.mean((rr - tt) ** 2, dim=1) / references[f"MS_{kernel}"])
    return torch.mean(torch.stack(values), dim=0)


def logit_from_thickness(thickness, lower, upper):
    ratio = ((thickness - lower) / (upper - lower)).clamp(1e-5, 1 - 1e-5)
    return torch.log(ratio / (1 - ratio))


def refine_batch(args, data, target, init, mode, spectrum_loss, references, max_delta=0.0, lambda_prior=0.0, steps=None):
    """Batch Adam refinement; selection always uses spectrum objective, never y_true."""
    steps = int(steps or args.refinement_steps)
    device = torch.device(args.device)
    target, init = target.to(device), init.to(device)
    if mode == "direct":
        lower = torch.full_like(init, args.thickness_min)
        upper = torch.full_like(init, args.thickness_max)
        prior_weight = 0.0
    else:
        lower = torch.clamp(init - max_delta, min=args.thickness_min)
        upper = torch.clamp(init + max_delta, max=args.thickness_max)
        prior_weight = float(lambda_prior)
    z = torch.nn.Parameter(logit_from_thickness(init, lower, upper))
    optimizer = torch.optim.Adam([z], lr=args.refinement_lr)
    best_loss = torch.full((len(init),), float("inf"), device=device)
    best = init.detach().clone()
    for _ in range(steps):
        thickness = lower + (upper - lower) * torch.sigmoid(z)
        recon = reconstruct_torch(data, thickness)
        spectrum_per_sample = per_sample_spectrum_loss(recon, target, spectrum_loss, references)
        prior = torch.mean(((thickness - init) / 40.0) ** 2, dim=1) if prior_weight else torch.zeros_like(spectrum_per_sample)
        objective = spectrum_per_sample + prior_weight * prior
        optimizer.zero_grad(set_to_none=True)
        objective.mean().backward()
        if not torch.isfinite(z.grad).all():
            raise RuntimeError("Non-finite TFNN thickness gradient.")
        optimizer.step()
        with torch.no_grad():
            better = objective < best_loss
            best[better] = thickness.detach()[better]
            best_loss[better] = objective.detach()[better]
    with torch.no_grad():
        recon = reconstruct_torch(data, best)
        spectrum = per_sample_spectrum_loss(recon, target, spectrum_loss, references)
        boundary = ((best <= lower + 1e-3) | (best >= upper - 1e-3)).any(dim=1)
        if not bool(torch.isfinite(best).all().item() and torch.isfinite(spectrum).all().item()):
            raise RuntimeError("Non-finite TFNN refinement result.")
    return best.cpu().numpy().astype(np.float32), spectrum.cpu().numpy().astype(np.float64), boundary.cpu().numpy(), steps


def refine_dataset(args, data, init_prediction, indices, mode, spectrum_loss, references, max_delta=0.0, lambda_prior=0.0, steps=None, random_starts=1):
    target = data["r"][indices]
    init = init_prediction if len(init_prediction) == len(indices) else init_prediction[indices]
    all_predictions, all_losses, all_boundaries = [], [], []
    start_time = time.time()
    for start in range(0, len(indices), args.refinement_batch_size):
        end = min(start + args.refinement_batch_size, len(indices))
        target_batch = torch.from_numpy(target[start:end]).to(args.device)
        init_batch = torch.from_numpy(init[start:end]).to(args.device)
        candidates = []
        for _ in range(random_starts):
            candidate_init = init_batch if random_starts == 1 else torch.empty_like(init_batch).uniform_(args.thickness_min, args.thickness_max)
            candidates.append(refine_batch(args, data, target_batch, candidate_init, mode, spectrum_loss, references, max_delta, lambda_prior, steps))
        if random_starts == 1:
            prediction, loss, boundary, _ = candidates[0]
        else:
            losses = np.stack([item[1] for item in candidates])
            best_index = np.argmin(losses, axis=0)  # Spectrum objective only.
            prediction = np.stack([item[0] for item in candidates])[best_index, np.arange(len(best_index))]
            loss = losses[best_index, np.arange(len(best_index))]
            boundary = np.stack([item[2] for item in candidates])[best_index, np.arange(len(best_index))]
        all_predictions.append(prediction)
        all_losses.append(loss)
        all_boundaries.append(boundary)
    prediction = np.concatenate(all_predictions)
    losses = np.concatenate(all_losses)
    boundary = np.concatenate(all_boundaries)
    return prediction, losses, boundary, time.time() - start_time


def numpy_spectrum_metrics(args, data, prediction, indices):
    device = torch.device(args.device)
    target = data["r"][indices]
    results = []
    for start in range(0, len(prediction), args.refinement_batch_size):
        end = min(start + args.refinement_batch_size, len(prediction))
        d = torch.from_numpy(prediction[start:end]).to(device)
        t = torch.from_numpy(target[start:end]).to(device)
        with torch.no_grad():
            raw = s13.raw_physics_components(reconstruct_torch(data, d), t)
        results.append({key: float(value.cpu()) for key, value in raw.items()})
    keys = results[0].keys()
    return {"spectrum_mse": float(np.mean([row["R"] for row in results])), "multiscale_spectrum_mse": float(np.mean([row["multiscale"] for row in results]))}


def evaluate_method(args, data, prediction, indices=None, seconds=0.0, optimizer_steps=0, boundary=None, initial=None):
    if indices is None:
        indices = np.arange(len(prediction))
    truth = data["y"][indices]
    per_sample_mae = np.mean(np.abs(prediction - truth), axis=1)
    per_layer, correlations, ratios = [], [], []
    for layer in range(20):
        corr = s8.safe_pearson_corr(truth[:, layer], prediction[:, layer])
        ratio = float(np.std(prediction[:, layer]) / np.std(truth[:, layer]))
        per_layer.append({"layer_index": layer + 1, "material": "SiO2" if layer % 2 == 0 else "TiO2", "mae_nm": float(np.mean(np.abs(prediction[:, layer] - truth[:, layer]))), "corr": corr, "std_ratio": ratio})
        correlations.append(corr)
        ratios.append(ratio)
    spectrum = numpy_spectrum_metrics(args, data, prediction, indices)
    sio2 = np.arange(20) % 2 == 0
    finite_corr = np.asarray([value for value in correlations if np.isfinite(value)], dtype=float)
    metrics = {
        "thickness_mae_nm": float(np.mean(per_sample_mae)), "median_per_sample_thickness_mae_nm": float(np.median(per_sample_mae)),
        "mean_layer_corr": float(np.mean(finite_corr)) if len(finite_corr) else np.nan,
        "median_layer_corr": float(np.median(finite_corr)) if len(finite_corr) else np.nan,
        "mean_std_ratio": s8.safe_nanmean(ratios), "spectrum_mse": spectrum["spectrum_mse"], "multiscale_spectrum_mse": spectrum["multiscale_spectrum_mse"],
        "SiO2_mae_nm": float(np.mean(np.abs(prediction[:, sio2] - truth[:, sio2]))), "TiO2_mae_nm": float(np.mean(np.abs(prediction[:, ~sio2] - truth[:, ~sio2]))),
        "seconds_per_sample": seconds / max(len(prediction), 1), "optimizer_steps": optimizer_steps,
        "boundary_hit_ratio": float(np.mean(boundary)) if boundary is not None else 0.0,
        "mean_absolute_thickness_update_nm": float(np.mean(np.abs(prediction - initial))) if initial is not None else 0.0,
        "maximum_absolute_thickness_update_nm": float(np.max(np.abs(prediction - initial))) if initial is not None else 0.0,
    }
    return metrics, per_layer, per_sample_mae, spectrum


def local_config_grid(args, data, pinn_init, calibration_idx):
    phase = Path(args.results_dir) / "phase_refinement_calibration"
    phase.mkdir(parents=True, exist_ok=True)
    refs = refinement_references(args, data, pinn_init, calibration_idx)
    rows = []
    for loss_name in ("paper_mse", "multiscale"):
        for max_delta in (3.0, 6.0):
            for lambda_prior in (0.001, 0.003):
                pred, _, boundary, runtime = refine_dataset(args, data, pinn_init, calibration_idx, "local", loss_name, refs, max_delta, lambda_prior)
                metrics, _, _, _ = evaluate_method(args, data, pred, calibration_idx, runtime, args.refinement_steps, boundary, pinn_init[calibration_idx])
                rows.append({"spectrum_loss": loss_name, "max_delta_nm": max_delta, "lambda_prior": lambda_prior, **metrics})
                write_csv(phase / "refinement_grid.csv", rows)
    min_mae = min(float(row["thickness_mae_nm"]) for row in rows)
    tied = [row for row in rows if float(row["thickness_mae_nm"]) <= min_mae + 0.05]
    loss_order = {"paper_mse": 0, "multiscale": 1}
    selected = min(tied, key=lambda row: (loss_order[row["spectrum_loss"]], float(row["max_delta_nm"]), -float(row["lambda_prior"])))
    write_csv(phase / "selected_refinement_config.csv", [selected])
    return selected, refs


def per_sample_refinement_rows(args, data, indices, method, initial, refined, boundary, seconds, steps):
    truth = data["y"][indices]
    before_mae = np.mean(np.abs(initial - truth), axis=1)
    after_mae = np.mean(np.abs(refined - truth), axis=1)
    before_spectrum = []
    after_spectrum = []
    for prediction, output in ((initial, before_spectrum), (refined, after_spectrum)):
        device = torch.device(args.device)
        for start in range(0, len(prediction), args.refinement_batch_size):
            end = min(start + args.refinement_batch_size, len(prediction))
            with torch.no_grad():
                recon = reconstruct_torch(data, torch.from_numpy(prediction[start:end]).to(device))
                target = torch.from_numpy(data["r"][indices[start:end]]).to(device)
                output.extend(torch.mean((recon - target) ** 2, dim=1).cpu().numpy())
    rows = []
    for i in range(len(indices)):
        rows.append({
            "method": method, "sample_index": int(indices[i]), "mae_before_nm": float(before_mae[i]), "mae_after_nm": float(after_mae[i]),
            "mae_improvement_nm": float(before_mae[i] - after_mae[i]), "mae_improvement_percent": float(100 * (before_mae[i] - after_mae[i]) / max(before_mae[i], 1e-12)),
            "spectrum_mse_before": float(before_spectrum[i]), "spectrum_mse_after": float(after_spectrum[i]),
            "thickness_improved": bool(after_mae[i] < before_mae[i]), "thickness_worsened": bool(after_mae[i] > before_mae[i]),
            "spectrum_improved": bool(after_spectrum[i] < before_spectrum[i]),
            "spectrum_improved_thickness_worsened": bool(after_spectrum[i] < before_spectrum[i] and after_mae[i] > before_mae[i]),
            "boundary_hit": bool(boundary[i]), "seconds_per_sample": seconds / len(indices), "optimizer_steps": steps,
        })
    return rows


def plot_refinement(phase, summary_rows, paired_rows, per_sample_rows):
    methods = [row["method"] for row in summary_rows]
    plt.figure(figsize=(9, 4.8))
    plt.bar(range(len(methods)), [safe_float(row, "thickness_mae_nm") for row in summary_rows])
    plt.xticks(range(len(methods)), methods, rotation=20)
    plt.ylabel("test thickness MAE (nm)")
    plt.tight_layout(); plt.savefig(phase / "mae_before_after.png", dpi=200); plt.close()
    plt.figure(figsize=(9, 4.8))
    plt.bar(range(len(methods)), [safe_float(row, "spectrum_mse") for row in summary_rows])
    plt.xticks(range(len(methods)), methods, rotation=20); plt.ylabel("spectrum MSE")
    plt.tight_layout(); plt.savefig(phase / "spectrum_before_after.png", dpi=200); plt.close()
    sub = [row for row in paired_rows if row["method"] in {"nn_tfnn", "pinn_tfnn"}]
    plt.figure(figsize=(6, 4.5)); plt.bar([row["method"] for row in sub], [safe_float(row, "mae_improvement_nm") for row in sub]); plt.ylabel("MAE improvement (nm)")
    plt.tight_layout(); plt.savefig(phase / "nn_vs_pinn_refinement.png", dpi=200); plt.close()
    plt.figure(figsize=(7, 4.5))
    for method in sorted({row["method"] for row in per_sample_rows}):
        values = [safe_float(row, "mae_improvement_nm") for row in per_sample_rows if row["method"] == method]
        plt.hist(values, bins=30, alpha=0.5, label=method)
    plt.xlabel("per-sample MAE improvement (nm)"); plt.legend(); plt.tight_layout(); plt.savefig(phase / "improvement_ratio.png", dpi=200); plt.close()
    plt.figure(figsize=(7, 4.5))
    for method in sorted({row["method"] for row in per_sample_rows}):
        values = [safe_float(row, "mae_improvement_nm") for row in per_sample_rows if row["method"] == method]
        plt.hist(values, bins=30, alpha=0.5, label=method)
    plt.xlabel("thickness MAE change (nm)"); plt.legend(); plt.tight_layout(); plt.savefig(phase / "thickness_update_distribution.png", dpi=200); plt.close()


def multistart_diagnostic(args, data, test_idx, nn_init, pinn_init, selected, references):
    phase = Path(args.results_dir) / "phase_multistart_identifiability"
    phase.mkdir(parents=True, exist_ok=True)
    indices = test_idx[: args.multistart_samples]
    rng = np.random.default_rng(args.external_dataset_seed + 99)
    starts = {"midpoint": np.full((len(indices), 20), 0.5 * (args.thickness_min + args.thickness_max), dtype=np.float32), "nn": nn_init[indices], "pinn": pinn_init[indices]}
    for i in range(3):
        starts[f"random_{i + 1}"] = rng.uniform(args.thickness_min, args.thickness_max, size=(len(indices), 20)).astype(np.float32)
    solutions, summary_rows = [], []
    for name, initial in starts.items():
        prediction, loss, boundary, runtime = refine_dataset(args, data, initial, indices, "direct", selected["spectrum_loss"], references, steps=args.multistart_steps)
        truth = data["y"][indices]
        for i in range(len(indices)):
            solutions.append({"sample_index": int(indices[i]), "initialization": name, "thickness_mae_nm": float(np.mean(np.abs(prediction[i] - truth[i]))), "spectrum_objective": float(loss[i]), "boundary_hit": bool(boundary[i]), "runtime_seconds": runtime / len(indices), "thickness_vector_json": json.dumps(prediction[i].tolist())})
    write_csv(phase / "multistart_solutions.csv", solutions)
    pairs = []
    equivalent_by_sample = []
    for sample in indices:
        current = [row for row in solutions if int(row["sample_index"]) == int(sample)]
        best_spec = min(float(row["spectrum_objective"]) for row in current)
        spread = []
        equivalent = 0
        for i in range(len(current)):
            for j in range(i + 1, len(current)):
                di = np.asarray(json.loads(current[i]["thickness_vector_json"]))
                dj = np.asarray(json.loads(current[j]["thickness_vector_json"]))
                distance = float(np.mean(np.abs(di - dj)))
                is_equiv = bool(float(current[i]["spectrum_objective"]) <= 1.10 * best_spec and float(current[j]["spectrum_objective"]) <= 1.10 * best_spec and distance > 2.0)
                equivalent += int(is_equiv); spread.append(distance)
                pairs.append({"sample_index": int(sample), "init_a": current[i]["initialization"], "init_b": current[j]["initialization"], "thickness_mae_between_solutions_nm": distance, "spectrum_a": current[i]["spectrum_objective"], "spectrum_b": current[j]["spectrum_objective"], "equivalent_solution": is_equiv})
        best_spectrum = min(current, key=lambda row: float(row["spectrum_objective"]))
        best_thickness = min(current, key=lambda row: float(row["thickness_mae_nm"]))
        equivalent_by_sample.append({"sample_index": int(sample), "solution_thickness_spread_nm": float(np.mean(spread)), "has_equivalent_solution": equivalent > 0, "best_spectrum_is_best_thickness": best_spectrum["initialization"] == best_thickness["initialization"]})
    write_csv(phase / "equivalent_solution_pairs.csv", pairs)
    write_csv(phase / "multistart_summary.csv", equivalent_by_sample)
    plt.figure(figsize=(7, 4.5)); plt.hist([safe_float(row, "solution_thickness_spread_nm") for row in equivalent_by_sample], bins=20); plt.xlabel("mean pairwise solution distance (nm)"); plt.tight_layout(); plt.savefig(phase / "solution_spread.png", dpi=200); plt.close()
    equivalent = next((row for row in pairs if str(row["equivalent_solution"]).lower() == "true"), None)
    if equivalent:
        sample = int(equivalent["sample_index"])
        a = next(row for row in solutions if int(row["sample_index"]) == sample and row["initialization"] == equivalent["init_a"])
        b = next(row for row in solutions if int(row["sample_index"]) == sample and row["initialization"] == equivalent["init_b"])
        plt.figure(figsize=(8, 4.5)); plt.plot(json.loads(a["thickness_vector_json"]), marker="o", label=a["initialization"]); plt.plot(json.loads(b["thickness_vector_json"]), marker="s", label=b["initialization"]); plt.xlabel("layer index"); plt.ylabel("thickness (nm)"); plt.legend(); plt.tight_layout(); plt.savefig(phase / "representative_equivalent_solutions.png", dpi=200); plt.close()
    else:
        plt.figure(figsize=(6, 3)); plt.text(0.5, 0.5, "No equivalent pair under configured criterion", ha="center", va="center"); plt.axis("off"); plt.tight_layout(); plt.savefig(phase / "representative_equivalent_solutions.png", dpi=200); plt.close()
    return equivalent_by_sample, pairs


def write_report(args, provenance, selected, summary_rows, paired_rows, multistart_summary):
    title = "# Stage 14 PINN-Guided TFNN Full Report" if args.run_stage14_full else "# Stage 14 PINN-Guided TFNN Quick Report"
    lines = [title, "", "This report separates spectrum fitting from true thickness recovery. TFNN selection never uses true test thickness.", "", "## Initializers"]
    for row in provenance:
        lines.append(f"- {row['variant']}: {row['source']}, checkpoint={row['checkpoint']}")
    lines.extend(["", "## Selected local refinement", f"- spectrum loss: {selected['spectrum_loss']}", f"- max delta: {selected['max_delta_nm']} nm", f"- lambda prior: {selected['lambda_prior']}", "", "## Test metrics"])
    for row in summary_rows:
        lines.append(f"- {row['method']}: MAE={safe_float(row, 'thickness_mae_nm'):.4f} nm, spectrum MSE={safe_float(row, 'spectrum_mse'):.4g}")
    for row in paired_rows:
        lines.append(f"- {row['method']}: thickness-improved ratio={safe_float(row, 'thickness_improved_sample_ratio'):.2%}, spectrum-improved but thickness-worsened={safe_float(row, 'spectrum_improved_thickness_worsened_ratio'):.2%}")
    lines.extend(["", "## Non-uniqueness", f"- equivalent-solution sample ratio={np.mean([str(row['has_equivalent_solution']).lower() == 'true' for row in multistart_summary]):.2%}", "Small spectral loss is not interpreted as proof of unique thickness recovery."])
    name = "stage14_pinn_guided_tfnn_report.md" if args.run_stage14_full else "stage14_pinn_guided_tfnn_quick_report.md"
    Path(args.results_dir, name).write_text("\n".join(lines), encoding="utf-8")


def quick_preflight(args, data, initializers):
    device = torch.device(args.device)
    d = torch.from_numpy(initializers["multiscale"][:1]).to(device).requires_grad_(True)
    r = reconstruct_torch(data, d)
    loss = r.mean(); loss.backward()
    bounded = args.thickness_min <= float(d.detach().min()) and float(d.detach().max()) <= args.thickness_max
    if not (torch.isfinite(r).all() and d.grad is not None and torch.isfinite(d.grad).all() and torch.any(d.grad != 0) and bounded):
        raise RuntimeError("Stage 14 preflight failed: TMM forward/gradient/bounds check.")


def run_stage14_quick(args):
    start = time.time()
    set_seed(args.model_seed)
    external, external_manifest = build_external_dataset(args)
    data = dataset_for_tmm(args, external)
    initializers, provenance = build_or_reuse_initializers(args, data)
    quick_preflight(args, data, initializers)
    calibration_idx, test_idx = data["calibration_idx"], data["test_idx"]
    selected, references = local_config_grid(args, data, initializers["multiscale"], calibration_idx)
    phase = Path(args.results_dir) / "phase_refinement_test"; phase.mkdir(parents=True, exist_ok=True)
    midpoint = np.full_like(data["y"], 0.5 * (args.thickness_min + args.thickness_max))
    methods = {"midpoint_baseline": midpoint, "nn": initializers["nn"], "pinn_multiscale": initializers["multiscale"]}
    results, paired_rows, per_sample, per_layer = [], [], [], []
    for name in ("midpoint_baseline", "nn", "pinn_multiscale"):
        metrics, layers, _, _ = evaluate_method(args, data, methods[name][test_idx], test_idx)
        results.append({"method": name, **metrics}); per_layer.extend([dict(row, method=name) for row in layers])
    # Direct TFNN baselines use selected spectrum loss but no prior/global bounds.
    for name, init, random_starts in (("midpoint_tfnn", midpoint, 1), ("random3_tfnn", midpoint, args.random_starts)):
        pred, _, boundary, runtime = refine_dataset(args, data, init, test_idx, "direct", selected["spectrum_loss"], references, steps=args.refinement_steps, random_starts=random_starts)
        metrics, layers, _, _ = evaluate_method(args, data, pred, test_idx, runtime, args.refinement_steps, boundary, init[test_idx])
        results.append({"method": name, **metrics}); per_layer.extend([dict(row, method=name) for row in layers])
        per_sample.extend(per_sample_refinement_rows(args, data, test_idx, name, init[test_idx], pred, boundary, runtime, args.refinement_steps))
    for name, init in (("nn_tfnn", initializers["nn"]), ("pinn_tfnn", initializers["multiscale"])):
        pred, _, boundary, runtime = refine_dataset(args, data, init, test_idx, "local", selected["spectrum_loss"], references, float(selected["max_delta_nm"]), float(selected["lambda_prior"]))
        metrics, layers, _, _ = evaluate_method(args, data, pred, test_idx, runtime, args.refinement_steps, boundary, init[test_idx])
        results.append({"method": name, **metrics}); per_layer.extend([dict(row, method=name) for row in layers])
        rows = per_sample_refinement_rows(args, data, test_idx, name, init[test_idx], pred, boundary, runtime, args.refinement_steps)
        per_sample.extend(rows)
        paired_rows.append({"method": name, "mae_improvement_nm": float(np.mean([row["mae_improvement_nm"] for row in rows])), "mae_improvement_percent": float(np.mean([row["mae_improvement_percent"] for row in rows])), "thickness_improved_sample_ratio": float(np.mean([row["thickness_improved"] for row in rows])), "thickness_worsened_sample_ratio": float(np.mean([row["thickness_worsened"] for row in rows])), "spectrum_improved_sample_ratio": float(np.mean([row["spectrum_improved"] for row in rows])), "spectrum_improved_thickness_worsened_ratio": float(np.mean([row["spectrum_improved_thickness_worsened"] for row in rows]))})
    write_csv(phase / "refinement_summary.csv", results); write_csv(phase / "refinement_paired_comparison.csv", paired_rows); write_csv(phase / "refinement_per_sample.csv", per_sample); write_csv(phase / "refinement_per_layer.csv", per_layer)
    plot_refinement(phase, results, paired_rows, per_sample)
    multi_summary, multi_pairs = multistart_diagnostic(args, data, test_idx, initializers["nn"], initializers["multiscale"], selected, references)
    manifest = {"script": STAGE14_SCRIPT, "time": datetime.now().isoformat(timespec="seconds"), "command_line": " ".join(sys.argv), "initializer_provenance": provenance, "external_dataset": external_manifest, "selected_refinement": selected, "runtime_seconds": time.time() - start}
    Path(args.results_dir, "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_report(args, provenance, selected, results, paired_rows, multi_summary)
    print(f"Stage 14 complete in {time.time() - start:.1f} seconds")


def dry_run(args):
    print("Stage 14 dry run")
    print("task: 20 layers, 30-70 nm, one normal-incidence R(lambda), 256 points")
    print("initializer lookup: exact Stage 13 NN and multiscale manifests only")
    for variant in ("nn", "multiscale"):
        found = find_checkpoint(args, variant)
        print(f"{variant}: {'reuse ' + str(found[0]) if found else 'no match; would train Stage 14 quick initializer'}")
    print("external dataset: seed=1414, calibration=200, test=800")
    print("calibration grid: 2 losses x 2 max_delta x 2 lambda = 8")
    print("test methods: midpoint, nn, pinn, midpoint_tfnn, random3_tfnn, nn_tfnn, pinn_tfnn")
    print("multistart: 50 samples x 6 starts, spectrum-only selection")
    print("Jacobian/collision/null-direction/100-layer: False")


def main():
    parser = argparse.ArgumentParser(description="Stage 14 PINN-guided TFNN-style differentiable-TMM refinement.")
    parser.add_argument("--run-stage14-quick", action="store_true")
    parser.add_argument("--run-stage14-full", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--results-dir", default="results_smoke/stage14_pinn_guided_tfnn_quick_v1")
    parser.add_argument("--material-dir", default="materials")
    parser.add_argument("--thickness-min", type=float, default=30.0)
    parser.add_argument("--thickness-max", type=float, default=70.0)
    parser.add_argument("--num-points", type=int, default=256)
    parser.add_argument("--external-num-samples", type=int, default=1000)
    parser.add_argument("--external-dataset-seed", type=int, default=1414)
    parser.add_argument("--calibration-size", type=int, default=200)
    parser.add_argument("--test-size", type=int, default=800)
    parser.add_argument("--model-seed", type=int, default=42)
    parser.add_argument("--refinement-steps", type=int, default=80)
    parser.add_argument("--refinement-lr", type=float, default=0.03)
    parser.add_argument("--refinement-batch-size", type=int, default=64)
    parser.add_argument("--multistart-samples", type=int, default=50)
    parser.add_argument("--multistart-steps", type=int, default=120)
    parser.add_argument("--random-starts", type=int, default=3)
    parser.add_argument("--sim-batch-size", type=int, default=128)
    parser.add_argument("--num-samples", type=int, default=5000)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--dataset-seed", type=int, default=1313)
    parser.add_argument("--wavelength-min", type=float, default=400.0)
    parser.add_argument("--wavelength-max", type=float, default=900.0)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--validation-ratio", type=float, default=0.15)
    parser.add_argument("--pinn-warmup-epochs", type=int, default=1)
    parser.add_argument("--pinn-ramp-epochs", type=int, default=2)
    parser.add_argument("--physics-gradient-target", type=float, default=0.03)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.dry_run:
        dry_run(args); return
    if not (args.run_stage14_quick or args.run_stage14_full):
        parser.error("Select --run-stage14-quick, --run-stage14-full or --dry-run.")
    if args.thickness_min != 30.0 or args.thickness_max != 70.0 or args.num_points != 256:
        raise ValueError("The Stage 14 quick task is fixed to 30-70 nm and 256 spectral points.")
    Path(args.results_dir).mkdir(parents=True, exist_ok=True)
    run_stage14_quick(args)


if __name__ == "__main__":
    main()
