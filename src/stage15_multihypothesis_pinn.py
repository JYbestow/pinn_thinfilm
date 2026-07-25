"""Stage 15: multi-hypothesis PINN for non-unique single-spectrum inversion."""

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
import torch.nn as nn
import torch.nn.functional as F

import stage13_single_spectrum_pinn as s13
import stage14_pinn_guided_tfnn_refinement as s14
import stage8_random_multilayer_experiments as s8
from tmm_torch_differentiable import reflectance_normal_incidence_torch


SCRIPT_NAME = "stage15_multihypothesis_pinn.py"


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
        writer.writeheader(); writer.writerows(rows)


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


def set_seed(seed):
    np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def namespace_with(args, **changes):
    copy = argparse.Namespace(**vars(args))
    for key, value in changes.items():
        setattr(copy, key, value)
    return copy


def hash_payload(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()


class MultiHypothesisCNN(nn.Module):
    """Stage 13 spectral encoder with independent thickness and confidence heads."""
    def __init__(self, candidates, num_points=256, layers=20):
        super().__init__()
        self.candidates, self.num_points, self.layers = candidates, num_points, layers
        base = s13.Stage13CNN(2, num_points, layers)
        self.stem, self.blocks = base.stem, base.blocks
        feature_dim = 128 * 32
        self.candidate_heads = nn.ModuleList([
            nn.Sequential(nn.Flatten(), nn.Linear(feature_dim, 512), nn.ReLU(), nn.Dropout(0.1), nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, layers))
            for _ in range(candidates)
        ])
        self.confidence_head = nn.Sequential(nn.Flatten(), nn.Linear(feature_dim, 256), nn.ReLU(), nn.Linear(256, candidates))

    def load_shared_encoder(self, single_state):
        own = self.state_dict()
        loaded, skipped = [], []
        for key, value in single_state.items():
            if (key.startswith("stem.") or key.startswith("blocks.")) and key in own and own[key].shape == value.shape:
                own[key] = value; loaded.append(key)
            else:
                skipped.append(key)
        self.load_state_dict(own)
        return loaded, skipped

    def forward(self, x):
        feature = self.blocks(self.stem(x.view(len(x), 2, self.num_points)))
        candidates = torch.stack([torch.sigmoid(head(feature)) for head in self.candidate_heads], dim=1)
        return candidates, self.confidence_head(feature)


def candidate_loss_components(args, data, model, xb, yb, references=None):
    pred_norm, logits = model(xb)
    true_norm = s13.nm_to_norm(yb, args).unsqueeze(1)
    per_candidate = F.smooth_l1_loss(pred_norm, true_norm.expand_as(pred_norm), reduction="none").mean(dim=2)
    winner = torch.argmin(per_candidate, dim=1).detach()
    batch = torch.arange(len(xb), device=xb.device)
    winner_norm = pred_norm[batch, winner]
    winner_nm = s13.norm_to_nm(winner_norm, args)
    winner_loss = per_candidate[batch, winner].mean()
    confidence_loss = F.cross_entropy(logits, winner)
    target = xb.view(len(xb), 2, args.num_points)[:, 0, :]
    raw = s13.raw_physics_components(reflectance_normal_incidence_torch(data["wavelength"], winner_nm, data["n_profiles_torch"]), target)
    if references is None:
        references = s13.make_component_references(raw)
    physics_loss, normalized = s13.normalized_physics_loss("multiscale", raw, references)
    pair = torch.mean(torch.abs(pred_norm[:, :, None, :] - pred_norm[:, None, :, :]), dim=3)
    mask = torch.triu(torch.ones(model.candidates, model.candidates, device=xb.device), diagonal=1).bool()
    distances_nm = pair[:, mask] * (args.thickness_max - args.thickness_min)
    diversity_loss = F.relu(args.diversity_margin_nm - distances_nm).mean()
    collapse_ratio = torch.mean((distances_nm < 0.1).float())
    return {
        "pred_norm": pred_norm, "logits": logits, "winner": winner, "winner_loss": winner_loss,
        "confidence_loss": confidence_loss, "physics_loss": physics_loss, "diversity_loss": diversity_loss,
        "pairwise_distance_nm": distances_nm.mean(), "collapse_ratio": collapse_ratio,
        "raw": raw, "normalized": normalized, "references": references,
    }


def gradient_norm(loss, params, retain_graph=False):
    grads = torch.autograd.grad(loss, params, retain_graph=retain_graph, allow_unused=True)
    vector = [g.detach().reshape(-1) for g in grads if g is not None]
    if not vector:
        return 0.0, True
    value = torch.cat(vector)
    return float(torch.linalg.vector_norm(value).cpu()), bool(torch.isfinite(value).all().item())


def train_data(args):
    train_args = namespace_with(args, results_dir=str(Path(args.results_dir) / "training_cache"), total_layers=20, input_modes="r_plus_wavelength", train_ratio=0.70, validation_ratio=0.15)
    physical = s13.generate_or_load_dataset(train_args, 20)
    return train_args, s13.split_data_for_mode(train_args, "r_plus_wavelength", cached_physical_data=physical)


def validate_candidates(args, data, model, indices, references, batch_size):
    device = torch.device(args.device)
    candidates, logits = [], []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            idx = indices[start : start + batch_size]
            pred, logit = model(torch.from_numpy(data["x"][idx]).to(device))
            candidates.append(s13.norm_to_nm(pred, args).cpu().numpy()); logits.append(logit.cpu().numpy())
    return np.concatenate(candidates), np.concatenate(logits)


def spectrum_per_candidate(args, data, candidates, indices):
    """Per-sample/per-candidate true TMM MSE; candidates [N,K,20]."""
    device = torch.device(args.device); n, k, _ = candidates.shape
    result = np.empty((n, k), dtype=np.float64)
    for start in range(0, n, args.batch_size):
        end = min(start + args.batch_size, n)
        d = torch.from_numpy(candidates[start:end].reshape(-1, 20)).to(device)
        target = torch.from_numpy(data["r"][indices[start:end]]).to(device)
        with torch.no_grad():
            recon = reflectance_normal_incidence_torch(data["wavelength"], d, data["n_profiles_torch"]).reshape(end - start, k, -1)
            result[start:end] = torch.mean((recon - target[:, None, :]) ** 2, dim=2).cpu().numpy()
    return result


def select_indices(logits, spectrum, alpha=None):
    top1 = np.argmax(logits, axis=1)
    spectrum_best = np.argmin(spectrum, axis=1)
    if alpha is None:
        return top1, spectrum_best, None
    log_spectrum = np.log(np.maximum(spectrum, 1e-12))
    z = (log_spectrum - log_spectrum.mean(axis=1, keepdims=True)) / np.maximum(log_spectrum.std(axis=1, keepdims=True), 1e-12)
    log_softmax = logits - np.log(np.exp(logits - logits.max(axis=1, keepdims=True)).sum(axis=1, keepdims=True)) - logits.max(axis=1, keepdims=True)
    combined = z - float(alpha) * log_softmax
    return top1, spectrum_best, np.argmin(combined, axis=1)


def metrics_for_prediction(args, data, prediction, indices):
    truth = data["y"][indices]
    per_sample = np.mean(np.abs(prediction - truth), axis=1)
    corr, ratios, layers = [], [], []
    for layer in range(20):
        c = s8.safe_pearson_corr(truth[:, layer], prediction[:, layer])
        r = float(np.std(prediction[:, layer]) / np.std(truth[:, layer]))
        corr.append(c); ratios.append(r)
        layers.append({"layer_index": layer + 1, "material": "SiO2" if layer % 2 == 0 else "TiO2", "mae_nm": float(np.mean(np.abs(prediction[:, layer] - truth[:, layer]))), "corr": c, "std_ratio": r})
    finite = [x for x in corr if np.isfinite(x)]
    mask = np.arange(20) % 2 == 0
    return {
        "thickness_mae_nm": float(np.mean(per_sample)), "median_per_sample_mae_nm": float(np.median(per_sample)),
        "mean_layer_corr": float(np.mean(finite)) if finite else np.nan, "mean_std_ratio": float(np.mean(ratios)),
        "SiO2_mae_nm": float(np.mean(np.abs(prediction[:, mask] - truth[:, mask]))), "TiO2_mae_nm": float(np.mean(np.abs(prediction[:, ~mask] - truth[:, ~mask]))),
    }, layers, per_sample


def train_multi_model(args, train_args, data, candidates_count, single_checkpoint):
    phase = Path(args.results_dir) / "phase_training"; phase.mkdir(parents=True, exist_ok=True)
    run_dir = phase / f"k{candidates_count}"
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {"k": candidates_count, "seed": args.model_seed, "num_samples": args.num_samples, "num_points": args.num_points, "epochs": args.epochs, "material_hashes": s13.material_file_hashes(args), "architecture": "Stage13Encoder+independent_heads"}
    manifest_path = run_dir / "manifest.json"; checkpoint = run_dir / "best_model.pt"
    if args.resume and manifest_path.exists() and checkpoint.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("config_hash") == hash_payload(config):
            return checkpoint, read_csv(run_dir / "training_history.csv"), manifest
    set_seed(args.model_seed)
    device = torch.device(args.device)
    model = MultiHypothesisCNN(candidates_count, args.num_points).to(device)
    single_state = torch.load(single_checkpoint, map_location=device)
    loaded, skipped = model.load_shared_encoder(single_state)
    train_idx, val_idx = data["train_idx"], data["val_idx"]
    loader = s13.make_loader(data["x"][train_idx], data["y"][train_idx], args.batch_size, True, args.model_seed)
    diag_x = torch.from_numpy(data["x"][train_idx[: args.batch_size]]).to(device)
    diag_y = torch.from_numpy(data["y"][train_idx[: args.batch_size]]).to(device)
    # Fail fast without touching optimizer gradients.
    check = candidate_loss_components(args, data, model, diag_x, diag_y)
    if check["pred_norm"].shape != (len(diag_x), candidates_count, 20) or check["logits"].shape != (len(diag_x), candidates_count):
        raise RuntimeError("Multi-hypothesis output shape mismatch.")
    candidate_nm = s13.norm_to_nm(check["pred_norm"], args)
    if not bool(torch.isfinite(candidate_nm).all().item()) or not bool(((candidate_nm >= args.thickness_min) & (candidate_nm <= args.thickness_max)).all().item()):
        raise RuntimeError("Candidate thickness bounds/finite check failed.")
    preflight_total = check["winner_loss"] + args.lambda_confidence * check["confidence_loss"] + args.lambda_diversity * check["diversity_loss"] + check["physics_loss"]
    head_check = torch.autograd.grad(preflight_total, [head[-1].weight for head in model.candidate_heads], allow_unused=True)
    if not all(grad is not None and torch.isfinite(grad).all() and torch.any(grad != 0) for grad in head_check):
        raise RuntimeError("Multi-hypothesis preflight found an unused or invalid candidate head.")
    opt = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    refs, beta = None, 0.0; history = []; best_top1, best_oracle = float("inf"), float("inf")
    for epoch in range(1, args.epochs + 1):
        if epoch == 2:
            model.eval(); initial = candidate_loss_components(args, data, model, diag_x, diag_y)
            refs = initial["references"]
            params = [p for p in model.parameters() if p.requires_grad]
            gt, finite_t = gradient_norm(initial["winner_loss"], params, retain_graph=True)
            gp, finite_p = gradient_norm(initial["physics_loss"], params)
            beta = float(np.clip(args.physics_gradient_target * gt / (gp + 1e-12), 1e-4, 0.5))
            if not (finite_t and finite_p and np.isfinite(beta)):
                raise RuntimeError("Invalid multi-hypothesis physics calibration.")
        factor = 0.0 if epoch == 1 else (0.5 if epoch == 2 else 1.0)
        model.train(); values = {key: [] for key in ("winner", "conf", "physics", "div", "distance", "collapse", "total")}
        head_received_gradient = [False] * candidates_count
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            comp = candidate_loss_components(args, data, model, xb, yb, refs)
            total = comp["winner_loss"] + factor * (args.lambda_confidence * comp["confidence_loss"] + beta * comp["physics_loss"] + args.lambda_diversity * comp["diversity_loss"])
            opt.zero_grad(set_to_none=True); total.backward()
            head_grads = [head[-1].weight.grad for head in model.candidate_heads]
            if not all(g is not None and torch.isfinite(g).all() for g in head_grads):
                raise RuntimeError("Candidate head gradient is non-finite.")
            if factor > 0:
                head_received_gradient = [seen or bool(torch.any(grad != 0).item()) for seen, grad in zip(head_received_gradient, head_grads)]
            opt.step()
            for key, value in (("winner", comp["winner_loss"]), ("conf", comp["confidence_loss"]), ("physics", comp["physics_loss"]), ("div", comp["diversity_loss"]), ("distance", comp["pairwise_distance_nm"]), ("collapse", comp["collapse_ratio"]), ("total", total)):
                values[key].append(float(value.detach().cpu()))
        if factor > 0 and not all(head_received_gradient):
            raise RuntimeError(f"Candidate heads did not all receive nonzero gradients: {head_received_gradient}")
        val_candidates, val_logits = validate_candidates(args, data, model, val_idx, refs, args.batch_size)
        val_spectrum = spectrum_per_candidate(args, data, val_candidates, val_idx)
        top1, spectrum_idx, _ = select_indices(val_logits, val_spectrum)
        truth = data["y"][val_idx]; rows_mae = np.mean(np.abs(val_candidates - truth[:, None, :]), axis=2)
        top_mae = float(np.mean(rows_mae[np.arange(len(truth)), top1])); oracle_mae = float(np.mean(rows_mae.min(axis=1))); spectrum_mae = float(np.mean(rows_mae[np.arange(len(truth)), spectrum_idx]))
        record = {"epoch": epoch, "active_beta": factor * beta, "calibrated_beta": beta, "train_l_wta": np.mean(values["winner"]), "train_l_conf": np.mean(values["conf"]), "train_l_physics": np.mean(values["physics"]), "train_l_div": np.mean(values["div"]), "candidate_pairwise_distance_nm": np.mean(values["distance"]), "candidate_collapse_ratio": np.mean(values["collapse"]), "validation_top1_mae": top_mae, "validation_oracle_mae": oracle_mae, "validation_spectrum_selected_mae": spectrum_mae}
        if factor > 0:
            model.eval(); diag = candidate_loss_components(args, data, model, diag_x, diag_y, refs)
            gt, _ = gradient_norm(diag["winner_loss"], [p for p in model.parameters() if p.requires_grad], retain_graph=True); gp, _ = gradient_norm(diag["physics_loss"], [p for p in model.parameters() if p.requires_grad])
            record["weighted_physics_gradient_ratio"] = factor * beta * gp / (gt + 1e-12)
        else:
            record["weighted_physics_gradient_ratio"] = 0.0
        history.append(record)
        if top_mae < best_top1 - 1e-12 or (abs(top_mae - best_top1) <= 0.05 and oracle_mae < best_oracle):
            best_top1, best_oracle = top_mae, oracle_mae; torch.save(model.state_dict(), checkpoint)
    write_csv(run_dir / "training_history.csv", history)
    manifest = {"script": SCRIPT_NAME, "config": config, "config_hash": hash_payload(config), "candidate_count": candidates_count, "loaded_shared_encoder_parameters": loaded, "not_loaded_parameters": skipped, "single_checkpoint": str(single_checkpoint), "calibrated_beta": beta}
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return checkpoint, history, manifest


def external_data(args):
    expected = {
        "seed": int(args.external_dataset_seed), "samples": int(args.external_num_samples),
        "calibration_size": int(args.calibration_size), "test_size": int(args.test_size),
        "num_points": int(args.num_points), "thickness_range": [args.thickness_min, args.thickness_max],
        "material_hashes": s14.material_hashes(args.material_dir),
    }
    stage14_root = Path("results_smoke/stage14_pinn_guided_tfnn_quick_v1")
    data_path = stage14_root / "external_dataset.npz"
    manifest_path = stage14_root / "external_dataset_manifest.json"
    if data_path.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("config") == expected:
            with np.load(data_path) as saved:
                external = {key: saved[key] for key in saved.files}
            reused = dict(manifest, reused_by_stage15=True, source_dataset=str(data_path))
            return s14.dataset_for_tmm(args, external), reused
    # Stage 14 helper creates a new independent dataset only when the reusable
    # external set is absent or its manifest is not an exact match.
    external, manifest = s14.build_external_dataset(args)
    return s14.dataset_for_tmm(args, external), manifest


def candidate_outputs(args, data, checkpoint, k):
    device = torch.device(args.device); model = MultiHypothesisCNN(k, args.num_points).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device)); model.eval()
    candidates, logits = [], []
    with torch.no_grad():
        for start in range(0, len(data["x"]), args.batch_size):
            pred, logit = model(torch.from_numpy(data["x"][start : start + args.batch_size]).to(device))
            candidates.append(s13.norm_to_nm(pred, args).cpu().numpy()); logits.append(logit.cpu().numpy())
    output = np.concatenate(candidates); logits = np.concatenate(logits)
    if output.shape != (len(data["x"]), k, 20) or not (np.all(output >= args.thickness_min) and np.all(output <= args.thickness_max)):
        raise RuntimeError("Invalid candidate output shape or thickness bounds.")
    return output, logits


def choose_alpha(logits, spectrum, candidates, truth):
    rows = []
    for alpha in (0.1, 0.3, 1.0):
        _, _, idx = select_indices(logits, spectrum, alpha)
        rows.append({"alpha_conf": alpha, "calibration_mae_nm": float(np.mean(np.abs(candidates[np.arange(len(idx)), idx] - truth)))})
    best = min(rows, key=lambda row: row["calibration_mae_nm"])
    return float(best["alpha_conf"]), rows


def candidate_summary(args, data, candidates, logits, indices, alpha, label):
    spectrum = spectrum_per_candidate(args, data, candidates, indices)
    top1, spectrum_idx, combined_idx = select_indices(logits, spectrum, alpha)
    truth = data["y"][indices]
    per_candidate_mae = np.mean(np.abs(candidates - truth[:, None, :]), axis=2)
    oracle_idx = np.argmin(per_candidate_mae, axis=1)
    methods = {"top1_confidence": top1, "minimum_spectrum": spectrum_idx, "combined_score": combined_idx, "oracle": oracle_idx}
    rows, per_sample, layer_rows = [], [], []
    for name, choice in methods.items():
        pred = candidates[np.arange(len(choice)), choice]
        metrics, layers, mae = metrics_for_prediction(args, data, pred, indices)
        rows.append({"model": label, "selection_rule": name, **metrics, "spectrum_mse": float(np.mean(spectrum[np.arange(len(choice)), choice]))})
        layer_rows.extend([dict(row, model=label, selection_rule=name) for row in layers])
    pair = np.mean(np.abs(candidates[:, :, None, :] - candidates[:, None, :, :]), axis=3)
    mask = np.triu(np.ones((candidates.shape[1], candidates.shape[1]), dtype=bool), 1)
    distance = pair[:, mask]
    probs = np.exp(logits - logits.max(axis=1, keepdims=True)); probs /= probs.sum(axis=1, keepdims=True)
    entropy = -np.sum(probs * np.log(np.maximum(probs, 1e-12)), axis=1)
    single = data.get("single_pinn_prediction")
    for i in range(len(indices)):
        per_sample.append({
            "model": label, "sample_index": int(indices[i]), "top1_index": int(top1[i]),
            "spectrum_index": int(spectrum_idx[i]), "combined_index": int(combined_idx[i]), "oracle_index": int(oracle_idx[i]),
            "top1_mae_nm": float(per_candidate_mae[i, top1[i]]), "spectrum_mae_nm": float(per_candidate_mae[i, spectrum_idx[i]]),
            "combined_mae_nm": float(per_candidate_mae[i, combined_idx[i]]), "oracle_mae_nm": float(per_candidate_mae[i, oracle_idx[i]]),
            "top1_spectrum_mse": float(spectrum[i, top1[i]]), "spectrum_selected_mse": float(spectrum[i, spectrum_idx[i]]),
            "combined_spectrum_mse": float(spectrum[i, combined_idx[i]]), "pairwise_distance_nm": float(np.mean(distance[i])),
            "collapse": bool(np.mean(distance[i]) < 0.1), "confidence_entropy": float(entropy[i]),
            "oracle_is_spectrum": bool(oracle_idx[i] == spectrum_idx[i]), "oracle_is_confidence": bool(oracle_idx[i] == top1[i]),
            "any_candidate_le_3nm": bool(np.min(per_candidate_mae[i]) <= 3), "any_candidate_le_5nm": bool(np.min(per_candidate_mae[i]) <= 5),
            "any_candidate_le_7nm": bool(np.min(per_candidate_mae[i]) <= 7),
            "any_candidate_beats_single": bool(single is not None and np.min(per_candidate_mae[i]) < np.mean(np.abs(single[indices[i]] - truth[i]))),
        })
    usage = []
    for head in range(candidates.shape[1]):
        usage.append({"model": label, "candidate_index": head, "top1_frequency": float(np.mean(top1 == head)), "spectrum_frequency": float(np.mean(spectrum_idx == head)), "combined_frequency": float(np.mean(combined_idx == head)), "oracle_frequency": float(np.mean(oracle_idx == head)), "idle_head": bool(np.mean(combined_idx == head) < 0.01)})
    shared = {
        "candidate_pairwise_distance_nm": float(np.mean(distance)), "candidate_collapse_ratio": float(np.mean(distance < 0.1)),
        "candidate_confidence_entropy": float(np.mean(entropy)), "oracle_is_spectrum_ratio": float(np.mean(oracle_idx == spectrum_idx)),
        "oracle_is_confidence_ratio": float(np.mean(oracle_idx == top1)),
        "coverage_le_3nm": float(np.mean(per_candidate_mae.min(axis=1) <= 3)), "coverage_le_5nm": float(np.mean(per_candidate_mae.min(axis=1) <= 5)),
        "coverage_le_7nm": float(np.mean(per_candidate_mae.min(axis=1) <= 7)),
    }
    for row in rows:
        row.update(shared)
    return rows, per_sample, layer_rows, usage, spectrum, combined_idx


def refine_top2(args, data, candidates, logits, spectrum, combined_idx, alpha, indices, references, label):
    # Candidate order is determined by deployable combined score before refinement.
    log_spec = np.log(np.maximum(spectrum, 1e-12)); z = (log_spec - log_spec.mean(axis=1, keepdims=True)) / np.maximum(log_spec.std(axis=1, keepdims=True), 1e-12)
    log_softmax = logits - logits.max(axis=1, keepdims=True) - np.log(np.exp(logits - logits.max(axis=1, keepdims=True)).sum(axis=1, keepdims=True))
    score = z - alpha * log_softmax
    top2 = np.argsort(score, axis=1)[:, :2]
    selected_pred, oracle_pred, rows = [], [], []
    start_time = time.time()
    for start in range(0, len(indices), args.refinement_batch_size):
        end = min(start + args.refinement_batch_size, len(indices)); count = end - start
        local_indices = indices[start:end]
        candidate_index = top2[start:end]
        init = candidates[start:end][np.arange(count)[:, None], candidate_index].reshape(-1, 20)
        target = np.repeat(data["r"][local_indices], 2, axis=0)
        pred, losses, boundary, _ = s14.refine_batch(args, data, torch.from_numpy(target).to(args.device), torch.from_numpy(init).to(args.device), "local", "paper_mse", references, 3.0, 0.003, args.refinement_steps)
        pred = pred.reshape(count, 2, 20); losses = losses.reshape(count, 2); boundary = boundary.reshape(count, 2)
        refined_score = (np.log(np.maximum(losses, 1e-12)) - np.log(np.maximum(losses, 1e-12)).mean(axis=1, keepdims=True)) / np.maximum(np.log(np.maximum(losses, 1e-12)).std(axis=1, keepdims=True), 1e-12) - alpha * log_softmax[start:end][np.arange(count)[:, None], candidate_index]
        deploy = np.argmin(refined_score, axis=1)
        truth = data["y"][local_indices]
        mae = np.mean(np.abs(pred - truth[:, None, :]), axis=2); oracle = np.argmin(mae, axis=1)
        selected_pred.append(pred[np.arange(count), deploy]); oracle_pred.append(pred[np.arange(count), oracle])
        for i in range(count):
            rows.append({"model": label, "sample_index": int(local_indices[i]), "selected_mae_nm": float(mae[i, deploy[i]]), "oracle_mae_nm": float(mae[i, oracle[i]]), "selected_candidate_rank": int(deploy[i]), "boundary_hit": bool(boundary[i, deploy[i]]), "selected_spectrum_mse": float(losses[i, deploy[i]]), "oracle_spectrum_mse": float(losses[i, oracle[i]]), "selected_matches_oracle": bool(deploy[i] == oracle[i])})
    runtime = time.time() - start_time
    return np.concatenate(selected_pred), np.concatenate(oracle_pred), rows, runtime


def plot_outputs(phase_selection, phase_refinement, rows, per_sample, usage, layer_rows, refinement_rows):
    models = sorted({row["model"] for row in rows})
    rules = ["top1_confidence", "minimum_spectrum", "combined_score", "oracle"]
    plt.figure(figsize=(9, 5))
    for model in models:
        sub = [row for row in rows if row["model"] == model]
        plt.plot(rules, [next(safe_float(row, "thickness_mae_nm") for row in sub if row["selection_rule"] == rule) for rule in rules], marker="o", label=model)
    plt.ylabel("thickness MAE (nm)"); plt.legend(); plt.tight_layout(); plt.savefig(phase_selection / "top1_oracle_selected_mae.png", dpi=200); plt.close()
    plt.figure(figsize=(8, 4.5))
    for model in models:
        sub = [row for row in per_sample if row["model"] == model]
        plt.bar([f"{model}:3", f"{model}:5", f"{model}:7"], [np.mean([str(row[f"any_candidate_le_{x}nm"]).lower() == "true" for row in sub]) for x in (3, 5, 7)])
    plt.ylabel("oracle coverage ratio"); plt.xticks(rotation=25); plt.tight_layout(); plt.savefig(phase_selection / "candidate_coverage.png", dpi=200); plt.close()
    plt.figure(figsize=(7, 4.5))
    for model in models:
        sub = [row for row in per_sample if row["model"] == model]
        plt.hist([safe_float(row, "combined_mae_nm") - safe_float(row, "oracle_mae_nm") for row in sub], bins=25, alpha=0.5, label=model)
    plt.xlabel("combined MAE - oracle MAE (nm)"); plt.legend(); plt.tight_layout(); plt.savefig(phase_selection / "oracle_selection_gap.png", dpi=200); plt.close()
    plt.figure(figsize=(7, 4.5))
    for model in models:
        sub = [row for row in per_sample if row["model"] == model]
        plt.hist([safe_float(row, "pairwise_distance_nm") for row in sub], bins=25, alpha=0.5, label=model)
    plt.xlabel("candidate pairwise distance (nm)"); plt.legend(); plt.tight_layout(); plt.savefig(phase_selection / "candidate_diversity.png", dpi=200); plt.close()
    plt.figure(figsize=(8, 4.5)); labels = [f"{r['model']}:{r['candidate_index']}" for r in usage]; plt.bar(labels, [safe_float(r, "combined_frequency") for r in usage]); plt.xticks(rotation=35); plt.ylabel("combined selection frequency"); plt.tight_layout(); plt.savefig(phase_selection / "candidate_usage.png", dpi=200); plt.close()
    plt.figure(figsize=(8, 4.5))
    for model in models:
        sub = [row for row in per_sample if row["model"] == model]
        plt.scatter([safe_float(row, "combined_spectrum_mse") for row in sub], [safe_float(row, "combined_mae_nm") for row in sub], s=5, alpha=0.45, label=model)
    plt.xlabel("combined-selected spectrum MSE"); plt.ylabel("combined-selected thickness MAE (nm)"); plt.legend(); plt.tight_layout(); plt.savefig(phase_selection / "spectrum_vs_thickness_selection.png", dpi=200); plt.close()
    plt.figure(figsize=(9, 4.5))
    for model in models:
        subset = [row for row in layer_rows if row["model"] == model and row["selection_rule"] == "combined_score"]
        subset.sort(key=lambda row: int(row["layer_index"]))
        plt.plot([int(row["layer_index"]) for row in subset], [safe_float(row, "mae_nm") for row in subset], marker="o", label=model)
    plt.xlabel("layer index"); plt.ylabel("per-layer MAE (nm)"); plt.legend(); plt.tight_layout(); plt.savefig(phase_selection / "per_layer_mae.png", dpi=200); plt.close()
    plt.figure(figsize=(7, 4.5)); plt.bar([r["model"] for r in refinement_rows], [safe_float(r, "selected_mae_nm") for r in refinement_rows]); plt.ylabel("refined selected MAE (nm)"); plt.tight_layout(); plt.savefig(phase_refinement / "refinement_before_after.png", dpi=200); plt.close()


def report(args, single_metrics, model_rows, per_sample, refinement_rows, runtime):
    lines = ["# Stage 15 Multi-Hypothesis PINN Quick Report", "", "Oracle selection is analysis-only and never used for calibration, candidate selection or refinement.", "", f"single PINN MAE={single_metrics['thickness_mae_nm']:.4f} nm"]
    for model in sorted({row["model"] for row in model_rows}):
        sub = [row for row in model_rows if row["model"] == model]
        values = {row["selection_rule"]: row for row in sub}
        lines.append(f"- {model}: top1={safe_float(values['top1_confidence'], 'thickness_mae_nm'):.4f}, combined={safe_float(values['combined_score'], 'thickness_mae_nm'):.4f}, oracle={safe_float(values['oracle'], 'thickness_mae_nm'):.4f} nm")
    for model in sorted({row["model"] for row in per_sample}):
        sub = [row for row in per_sample if row["model"] == model]
        lines.append(f"- {model}: <=3/5/7 nm coverage={np.mean([str(x['any_candidate_le_3nm']).lower() == 'true' for x in sub]):.2%}/{np.mean([str(x['any_candidate_le_5nm']).lower() == 'true' for x in sub]):.2%}/{np.mean([str(x['any_candidate_le_7nm']).lower() == 'true' for x in sub]):.2%}")
    lines.append(f"runtime_seconds={runtime:.1f}")
    Path(args.results_dir, "stage15_multihypothesis_pinn_quick_report.md").write_text("\n".join(lines), encoding="utf-8")


def run(args):
    start = time.time(); set_seed(args.model_seed)
    train_args, train = train_data(args)
    found = s14.find_checkpoint(args, "multiscale")
    if not found:
        raise RuntimeError("No exact Stage 13 multiscale checkpoint found; Stage 15 quick run requires it for shared encoder initialization.")
    single_checkpoint = found[0]
    external, ext_manifest = external_data(args)
    data = external
    single_prediction = s14.load_model_predictions(args, data, single_checkpoint)
    data["single_pinn_prediction"] = single_prediction
    single_metrics, _, _ = metrics_for_prediction(args, data, single_prediction[data["test_idx"]], data["test_idx"])
    phase_train = Path(args.results_dir) / "phase_training"; phase_select = Path(args.results_dir) / "phase_candidate_selection"; phase_refine = Path(args.results_dir) / "phase_refinement"
    phase_train.mkdir(parents=True, exist_ok=True); phase_select.mkdir(parents=True, exist_ok=True); phase_refine.mkdir(parents=True, exist_ok=True)
    all_rows, all_per_sample, all_layers, all_usage, comparison = [], [], [], [], [{"model": "single_pinn", **single_metrics}]
    model_cache = {}
    for k in [int(x) for x in args.candidate_counts.split(",")]:
        checkpoint, history, manifest = train_multi_model(args, train_args, train, k, single_checkpoint)
        write_csv(phase_train / f"k{k}_training_history.csv", history)
        candidates, logits = candidate_outputs(args, data, checkpoint, k)
        cal_idx, test_idx = data["calibration_idx"], data["test_idx"]
        cal_spectrum = spectrum_per_candidate(args, data, candidates[cal_idx], cal_idx)
        alpha, cal_rows = choose_alpha(logits[cal_idx], cal_spectrum, candidates[cal_idx], data["y"][cal_idx])
        write_csv(phase_select / f"k{k}_calibration_alpha.csv", cal_rows)
        refs = s14.refinement_references(args, data, candidates[np.arange(len(candidates)), np.argmax(logits, axis=1)], cal_idx)
        rows, samples, layers, usage, spectrum, combined = candidate_summary(args, data, candidates[test_idx], logits[test_idx], test_idx, alpha, f"k{k}")
        all_rows.extend(rows); all_per_sample.extend(samples); all_layers.extend(layers); all_usage.extend(usage)
        combined_row = next(row for row in rows if row["selection_rule"] == "combined_score")
        comparison.append({"model": f"k{k}_combined", "alpha_conf": alpha, **combined_row})
        model_cache[k] = {"candidates": candidates, "logits": logits, "spectrum": spectrum, "combined": combined, "alpha": alpha, "references": refs}
    write_csv(phase_train / "model_comparison.csv", comparison)
    write_csv(phase_select / "calibration_selection.csv", [row for k in model_cache for row in [{"model": f"k{k}", "alpha_conf": model_cache[k]["alpha"]}]])
    write_csv(phase_select / "test_selection_summary.csv", all_rows); write_csv(phase_select / "per_sample_candidates.csv", all_per_sample); write_csv(phase_select / "per_layer_summary.csv", all_layers); write_csv(phase_select / "candidate_usage.csv", all_usage)
    # Deployable model is selected by calibration combined-score MAE, never test MAE.
    best_k = min(model_cache, key=lambda k: next(row["calibration_mae_nm"] for row in read_csv(phase_select / f"k{k}_calibration_alpha.csv") if float(row["alpha_conf"]) == model_cache[k]["alpha"]))
    cache = model_cache[best_k]; refine_idx = data["test_idx"][: args.refinement_test_samples]
    local_candidates = cache["candidates"][refine_idx]
    local_logits = cache["logits"][refine_idx]
    local_spectrum = spectrum_per_candidate(args, data, local_candidates, refine_idx)
    _, _, local_combined = select_indices(local_logits, local_spectrum, cache["alpha"])
    selected, oracle, refinement_samples, runtime = refine_top2(args, data, local_candidates, local_logits, local_spectrum, local_combined, cache["alpha"], refine_idx, cache["references"], f"k{best_k}")
    selected_metrics, _, _ = metrics_for_prediction(args, data, selected, refine_idx); oracle_metrics, _, _ = metrics_for_prediction(args, data, oracle, refine_idx)
    refinement_rows = [{"model": "multi_pinn_tfnn_selected", **selected_metrics, "runtime_seconds": runtime}, {"model": "multi_pinn_tfnn_oracle", **oracle_metrics, "runtime_seconds": runtime}]
    write_csv(phase_refine / "refinement_summary.csv", refinement_rows); write_csv(phase_refine / "refinement_per_sample.csv", refinement_samples)
    plot_outputs(phase_select, phase_refine, all_rows, all_per_sample, all_usage, all_layers, refinement_rows)
    manifest = {"script": SCRIPT_NAME, "time": datetime.now().isoformat(timespec="seconds"), "command_line": " ".join(sys.argv), "external_dataset_manifest": ext_manifest, "single_pinn_checkpoint": str(single_checkpoint), "best_k_by_calibration": best_k, "runtime_seconds": time.time() - start}
    Path(args.results_dir, "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    report(args, single_metrics, all_rows, all_per_sample, refinement_rows, time.time() - start)
    print(f"Stage 15 complete in {time.time() - start:.1f} seconds; best_k={best_k}")


def dry_run(args):
    print("Stage 15 dry run")
    print("task: 20 layers, 30-70 nm, one normal-incidence R(lambda), 256 points")
    print(f"candidate counts: {args.candidate_counts}; newly trained models={len(args.candidate_counts.split(','))}; seed={args.model_seed}")
    print("external data: seed=1414, calibration=200, test=800")
    print("TFNN refinement: first 400 test samples, top-2 combined candidates only")
    print("no multi-seed/noise/50-500/40+ layer/ensemble/Jacobian/multistart sweep")


def main():
    parser = argparse.ArgumentParser(description="Stage 15 multi-hypothesis PINN.")
    parser.add_argument("--run-stage15-quick", action="store_true"); parser.add_argument("--run-stage15-full", action="store_true"); parser.add_argument("--dry-run", action="store_true"); parser.add_argument("--resume", action="store_true")
    parser.add_argument("--results-dir", default="results_smoke/stage15_multihypothesis_pinn_quick_v1"); parser.add_argument("--material-dir", default="materials")
    parser.add_argument("--num-samples", type=int, default=5000); parser.add_argument("--num-points", type=int, default=256); parser.add_argument("--epochs", type=int, default=8); parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--candidate-counts", default="4,8"); parser.add_argument("--model-seed", type=int, default=42); parser.add_argument("--dataset-seed", type=int, default=1313)
    parser.add_argument("--external-dataset-seed", type=int, default=1414); parser.add_argument("--external-num-samples", type=int, default=1000); parser.add_argument("--calibration-size", type=int, default=200); parser.add_argument("--test-size", type=int, default=800)
    parser.add_argument("--physics-gradient-target", type=float, default=0.03); parser.add_argument("--diversity-margin-nm", type=float, default=1.5); parser.add_argument("--lambda-confidence", type=float, default=0.1); parser.add_argument("--lambda-diversity", type=float, default=0.02)
    parser.add_argument("--refinement-test-samples", type=int, default=400); parser.add_argument("--refinement-steps", type=int, default=80); parser.add_argument("--refinement-lr", type=float, default=0.03); parser.add_argument("--refinement-batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3); parser.add_argument("--weight-decay", type=float, default=0.0); parser.add_argument("--pinn-warmup-epochs", type=int, default=1); parser.add_argument("--pinn-ramp-epochs", type=int, default=2)
    parser.add_argument("--thickness-min", type=float, default=30.0); parser.add_argument("--thickness-max", type=float, default=70.0); parser.add_argument("--wavelength-min", type=float, default=400.0); parser.add_argument("--wavelength-max", type=float, default=900.0); parser.add_argument("--train-ratio", type=float, default=0.70); parser.add_argument("--validation-ratio", type=float, default=0.15); parser.add_argument("--sim-batch-size", type=int, default=128)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.dry_run: dry_run(args); return
    if not (args.run_stage15_quick or args.run_stage15_full): parser.error("Select --run-stage15-quick, --run-stage15-full or --dry-run.")
    if args.num_points != 256 or args.thickness_min != 30.0 or args.thickness_max != 70.0: raise ValueError("Stage 15 task is fixed to 20 layers, 30-70 nm and 256 points.")
    Path(args.results_dir).mkdir(parents=True, exist_ok=True); run(args)


if __name__ == "__main__":
    main()
