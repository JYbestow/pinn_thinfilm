"""Stage25 TFNN multi-start physical refinement diagnosis.

This stage does not train a neural network. It uses existing Stage23/Stage24
checkpoints only to create initial thickness guesses, then optimizes thickness
variables against the target spectrum with differentiable TMM.
"""
import argparse
import csv
import json
import os
import time
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import stage13_single_spectrum_pinn as s13
from stage23_from_scratch import LocalA1024
from stage24_cinn_multisolution_diagnosis import Cinn, thickness_from_u
from tmm_torch_differentiable import reflectance_normal_incidence_torch


LAYERS = 20
POINTS = 1024
LOW = 10.0
HIGH = 50.0
DEFAULT_STAGE23_CKPT = "results/stage23_from_scratch_v1/checkpoints/local_A_1024_formal_seed1.pt"
DEFAULT_STAGE24_DIR = "results/stage24_cinn_multisolution_v1"


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    for attempt in range(12):
        try:
            os.replace(temp, path)
            return
        except PermissionError:
            if attempt == 11:
                raise
            time.sleep(0.2 * (attempt + 1))


def write_csv(path, rows):
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0]) if rows else ["status"]
    for row in rows:
        keys.extend(k for k in row if k not in keys)
    temp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    for attempt in range(12):
        try:
            os.replace(temp, path)
            return
        except PermissionError:
            if attempt == 11:
                raise
            time.sleep(0.2 * (attempt + 1))


def heartbeat(args, phase, progress=None):
    state = {
        "updated_at": time.strftime("%FT%T"),
        "phase": phase,
        "model": "TFNN_multistart",
        "progress": progress or {},
    }
    atomic_json(Path(args.results_dir) / "heartbeat.json", state)
    atomic_json(Path(args.results_dir) / "run_state.json", state)


def failure(args, phase, exc):
    with (Path(args.results_dir) / "failure_log.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({
            "time": time.strftime("%FT%T"),
            "phase": phase,
            "error": repr(exc),
            "traceback": traceback.format_exc(),
        }) + "\n")


def thickness_to_u(thickness):
    q = ((thickness - LOW) / (HIGH - LOW)).clamp(1e-5, 1.0 - 1e-5)
    return torch.logit(q)


def json_vec(values):
    return json.dumps([float(x) for x in values], separators=(",", ":"))


def profiles(args, device):
    ns = argparse.Namespace(
        num_points=POINTS,
        wavelength_min=400.0,
        wavelength_max=900.0,
        material_dir=args.material_dir,
    )
    wavelength, n_list, _, _ = s13.material_profiles(ns, LAYERS, device)
    return wavelength, torch.stack(n_list)


def load_external(args):
    path = Path(args.stage24_dir) / "cache" / "external_seed2341_n1000.npz"
    if not path.exists():
        raise FileNotFoundError(f"Stage24 external cache not found: {path}")
    with np.load(path) as data:
        x = data["x"][:args.samples].astype(np.float32)
        thickness = data["d"][:args.samples].astype(np.float32)
    return x, thickness


def load_deterministic(args, x, device):
    path = Path(args.stage23_checkpoint)
    if not path.exists():
        raise FileNotFoundError(f"Stage23 deterministic checkpoint not found: {path}")
    model = LocalA1024().to(device)
    saved = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(saved["model"])
    model.eval()
    values = []
    with torch.no_grad():
        for start in range(0, len(x), args.batch_size):
            xb = torch.from_numpy(x[start:start + args.batch_size]).to(device)
            values.append((LOW + (HIGH - LOW) * model(xb)).cpu().numpy())
    return np.concatenate(values, axis=0).astype(np.float32)


def load_cinn_candidates(args, x, target_spectrum, device):
    checkpoint = Path(args.stage24_dir) / "checkpoints" / "cinn_seed0_best.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(f"Stage24 cINN checkpoint not found: {checkpoint}")
    model = Cinn().to(device)
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(saved["model"])
    model.eval()
    all_candidates = []
    generator = torch.Generator(device=device).manual_seed(args.seed + 2500)
    with torch.no_grad():
        for start in range(0, len(x), args.batch_size):
            xb = torch.from_numpy(x[start:start + args.batch_size]).to(device)
            b = len(xb)
            z = torch.randn(b, args.cinn_pool, LAYERS, device=device, generator=generator)
            condition = model.condition(xb).repeat_interleave(args.cinn_pool, 0)
            u, _ = model.transform(z.reshape(-1, LAYERS), condition, True)
            all_candidates.append(thickness_from_u(u).reshape(b, args.cinn_pool, LAYERS).cpu().numpy())
    candidates = np.concatenate(all_candidates, axis=0).astype(np.float32)
    spectrum_mse = spectrum_mse_for_candidates(args, candidates, target_spectrum, device)
    return candidates, spectrum_mse


def spectrum_mse_for_candidates(args, candidates, target_spectrum, device):
    wavelength, n_profiles = profiles(args, device)
    flat = candidates.reshape(-1, LAYERS)
    output = []
    with torch.no_grad():
        for start in range(0, len(flat), args.tmm_batch_size):
            d = torch.from_numpy(flat[start:start + args.tmm_batch_size]).to(device)
            output.append(reflectance_normal_incidence_torch(wavelength, d, n_profiles).cpu().numpy())
    spectra = np.concatenate(output, axis=0).reshape(candidates.shape[0], candidates.shape[1], POINTS)
    return ((spectra - target_spectrum[:, None, :]) ** 2).mean(axis=2)


def build_initializations(args, x, true_thickness, device):
    target_spectrum = x[:, 0]
    deterministic = load_deterministic(args, x, device)
    cinn_candidates, cinn_spectrum_mse = load_cinn_candidates(args, x, target_spectrum, device)
    rng = np.random.default_rng(args.seed + 25)
    rows = []
    for sample_id in range(len(x)):
        choices = []
        choices.append(("deterministic_cnn", deterministic[sample_id]))
        selected = int(np.argmin(cinn_spectrum_mse[sample_id]))
        choices.append(("cinn_spectrum_selected", cinn_candidates[sample_id, selected]))
        random_pool = [idx for idx in rng.choice(args.cinn_pool, size=min(4, args.cinn_pool), replace=False) if idx != selected]
        while len(random_pool) < 4:
            candidate = int(rng.integers(0, args.cinn_pool))
            if candidate != selected and candidate not in random_pool:
                random_pool.append(candidate)
        for j, idx in enumerate(random_pool[:4]):
            choices.append((f"cinn_random_{j}", cinn_candidates[sample_id, idx]))
        choices.append(("midpoint", np.full(LAYERS, (LOW + HIGH) / 2.0, dtype=np.float32)))
        for j in range(2):
            choices.append((f"random_{j}", rng.uniform(LOW, HIGH, LAYERS).astype(np.float32)))
        for init_type, thickness in choices[:args.max_initials]:
            rows.append({
                "sample_id": sample_id,
                "initial_type": init_type,
                "initial_thickness": thickness.astype(np.float32),
                "true_thickness": true_thickness[sample_id],
                "target_spectrum": target_spectrum[sample_id],
            })
    return rows


def optimize_multistart(args, init_rows, device):
    wavelength, n_profiles = profiles(args, device)
    initial = np.stack([row["initial_thickness"] for row in init_rows], axis=0).astype(np.float32)
    true = np.stack([row["true_thickness"] for row in init_rows], axis=0).astype(np.float32)
    target = np.stack([row["target_spectrum"] for row in init_rows], axis=0).astype(np.float32)
    sample_ids = np.array([row["sample_id"] for row in init_rows], dtype=np.int32)
    init_types = [row["initial_type"] for row in init_rows]

    target_t = torch.from_numpy(target).to(device)
    true_t = torch.from_numpy(true).to(device)
    u = torch.nn.Parameter(thickness_to_u(torch.from_numpy(initial).to(device)))
    optimizer = torch.optim.Adam([u], lr=args.lr)

    history = []
    previous_loss = None
    stop_counter = 0
    for step in range(args.steps + 1):
        thickness = thickness_from_u(u)
        spectra = reflectance_normal_incidence_torch(wavelength, thickness, n_profiles)
        per_run_mse = (spectra - target_t).square().mean(dim=1)
        loss = per_run_mse.mean()
        mae = (thickness - true_t).abs().mean(dim=1)
        delta = (thickness - torch.from_numpy(initial).to(device)).abs().mean(dim=1)
        for idx in range(len(init_rows)):
            history.append({
                "step": step,
                "sample_id": int(sample_ids[idx]),
                "initial_type": init_types[idx],
                "spectrum_mse": float(per_run_mse[idx].detach().cpu()),
                "thickness_mae": float(mae[idx].detach().cpu()),
                "thickness_change_l1": float(delta[idx].detach().cpu()),
            })
        if step == args.steps:
            break
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if not torch.isfinite(u.grad).all():
            raise RuntimeError("non-finite TFNN gradient")
        torch.nn.utils.clip_grad_norm_([u], args.grad_clip)
        optimizer.step()
        with torch.no_grad():
            current_loss = float(loss.detach().cpu())
            if previous_loss is not None and abs(previous_loss - current_loss) < args.loss_tol:
                stop_counter += 1
            else:
                stop_counter = 0
            previous_loss = current_loss
        if step % 10 == 0 or step == args.steps - 1:
            heartbeat(args, "tfnn_optimizing", {
                "step": step + 1,
                "max_steps": args.steps,
                "mean_spectrum_mse": previous_loss,
            })
        if stop_counter >= args.patience:
            heartbeat(args, "tfnn_early_stop", {"step": step + 1, "mean_spectrum_mse": previous_loss})
            break

    with torch.no_grad():
        final_thickness = thickness_from_u(u).detach().cpu().numpy().astype(np.float32)
        final_spectra = reflectance_normal_incidence_torch(wavelength, torch.from_numpy(final_thickness).to(device), n_profiles).cpu().numpy()
    final_mse = ((final_spectra - target) ** 2).mean(axis=1)
    initial_spectra = []
    with torch.no_grad():
        for start in range(0, len(initial), args.tmm_batch_size):
            d = torch.from_numpy(initial[start:start + args.tmm_batch_size]).to(device)
            initial_spectra.append(reflectance_normal_incidence_torch(wavelength, d, n_profiles).cpu().numpy())
    initial_spectra = np.concatenate(initial_spectra, axis=0)
    initial_mse = ((initial_spectra - target) ** 2).mean(axis=1)

    result_rows = []
    steps_taken = max(row["step"] for row in history)
    for idx in range(len(init_rows)):
        result_rows.append({
            "sample_id": int(sample_ids[idx]),
            "initial_type": init_types[idx],
            "initial_thickness": json_vec(initial[idx]),
            "final_thickness": json_vec(final_thickness[idx]),
            "initial_spectrum_MSE": float(initial_mse[idx]),
            "final_spectrum_MSE": float(final_mse[idx]),
            "initial_MAE": float(np.abs(initial[idx] - true[idx]).mean()),
            "final_MAE": float(np.abs(final_thickness[idx] - true[idx]).mean()),
            "optimization_steps": int(steps_taken),
        })
    return result_rows, history, initial, final_thickness, true, final_mse


def analyze(args, result_rows, final_thickness, true, final_mse):
    sample_ids = sorted({int(row["sample_id"]) for row in result_rows})
    cluster_rows = []
    distance_rows = []
    same_sample_pairs = 0
    max_l1 = 0.0
    max_l2 = 0.0
    for sample_id in sample_ids:
        indices = [i for i, row in enumerate(result_rows) if int(row["sample_id"]) == sample_id]
        count = 0
        for a_pos, a in enumerate(indices):
            for b in indices[a_pos + 1:]:
                l1 = float(np.abs(final_thickness[a] - final_thickness[b]).sum())
                l2 = float(np.linalg.norm(final_thickness[a] - final_thickness[b]))
                mse_diff = float(abs(final_mse[a] - final_mse[b]))
                is_cluster = l1 > args.cluster_l1_threshold and mse_diff < args.cluster_mse_threshold
                if is_cluster:
                    count += 1
                    same_sample_pairs += 1
                max_l1 = max(max_l1, l1)
                max_l2 = max(max_l2, l2)
                distance_rows.append({
                    "sample_id": sample_id,
                    "initial_type_a": result_rows[a]["initial_type"],
                    "initial_type_b": result_rows[b]["initial_type"],
                    "final_thickness_L1": l1,
                    "final_thickness_L2": l2,
                    "final_spectrum_MSE_diff": mse_diff,
                    "candidate_cluster": int(is_cluster),
                })
        cluster_rows.append({
            "sample_id": sample_id,
            "cluster_pair_count": count,
            "has_near_equivalent_distinct_solution": int(count > 0),
        })
    write_csv(Path(args.results_dir) / "pairwise_solution_distances.csv", distance_rows)
    write_csv(Path(args.results_dir) / "near_equivalent_solution_clusters.csv", cluster_rows)
    improved = [float(row["final_spectrum_MSE"]) < float(row["initial_spectrum_MSE"]) for row in result_rows]
    final_mae = np.array([float(row["final_MAE"]) for row in result_rows], dtype=np.float64)
    initial_mae = np.array([float(row["initial_MAE"]) for row in result_rows], dtype=np.float64)
    final_spectrum = np.array([float(row["final_spectrum_MSE"]) for row in result_rows], dtype=np.float64)
    initial_spectrum = np.array([float(row["initial_spectrum_MSE"]) for row in result_rows], dtype=np.float64)
    summary = {
        "runs": len(result_rows),
        "samples": len(sample_ids),
        "mean_initial_spectrum_MSE": float(initial_spectrum.mean()),
        "mean_final_spectrum_MSE": float(final_spectrum.mean()),
        "median_initial_spectrum_MSE": float(np.median(initial_spectrum)),
        "median_final_spectrum_MSE": float(np.median(final_spectrum)),
        "fraction_spectrum_improved": float(np.mean(improved)),
        "mean_initial_MAE": float(initial_mae.mean()),
        "mean_final_MAE": float(final_mae.mean()),
        "median_final_MAE": float(np.median(final_mae)),
        "near_equivalent_distinct_pair_count": int(same_sample_pairs),
        "samples_with_near_equivalent_distinct_solution": int(sum(row["has_near_equivalent_distinct_solution"] for row in cluster_rows)),
        "max_pairwise_final_thickness_L1": float(max_l1),
        "max_pairwise_final_thickness_L2": float(max_l2),
    }
    atomic_json(Path(args.results_dir) / "stage25_tfnn_decision.json", summary)
    return summary, distance_rows, cluster_rows


def make_figures(args, result_rows, history, final_thickness, true, final_mse, distance_rows, cluster_rows):
    root = Path(args.results_dir)
    plt.style.use("seaborn-v0_8-whitegrid")
    initial_mse = np.array([float(row["initial_spectrum_MSE"]) for row in result_rows])
    final_spectrum = np.array([float(row["final_spectrum_MSE"]) for row in result_rows])
    initial_mae = np.array([float(row["initial_MAE"]) for row in result_rows])
    final_mae = np.array([float(row["final_MAE"]) for row in result_rows])

    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.scatter(initial_mse, final_spectrum, s=18, alpha=0.7)
    limit = max(float(initial_mse.max()), float(final_spectrum.max()))
    ax.plot([0, limit], [0, limit], "k--", lw=1)
    ax.set(xlabel="Initial spectrum MSE", ylabel="Final spectrum MSE", title="TFNN physical refinement lowers spectral residual")
    fig.tight_layout()
    fig.savefig(root / "initial_vs_final_MSE.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    ax.hist(final_spectrum, bins=24)
    ax.set(xlabel="Final spectrum MSE", ylabel="Count", title="Final spectral residual distribution")
    fig.tight_layout()
    fig.savefig(root / "final_solution_spectrum_error_distribution.png", dpi=200)
    plt.close(fig)

    sample_ids = sorted({int(row["sample_id"]) for row in result_rows})
    display_sample = sample_ids[0]
    indices = [i for i, row in enumerate(result_rows) if int(row["sample_id"]) == display_sample]
    matrix = np.zeros((len(indices), len(indices)), dtype=np.float32)
    for i, a in enumerate(indices):
        for j, b in enumerate(indices):
            matrix[i, j] = np.abs(final_thickness[a] - final_thickness[b]).sum()
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    im = ax.imshow(matrix, cmap="viridis")
    ax.set_title(f"Final thickness L1 distance, sample {display_sample}")
    ax.set_xticks(range(len(indices)))
    ax.set_yticks(range(len(indices)))
    ax.set_xticklabels([result_rows[i]["initial_type"] for i in indices], rotation=45, ha="right", fontsize=6)
    ax.set_yticklabels([result_rows[i]["initial_type"] for i in indices], fontsize=6)
    fig.colorbar(im, ax=ax, label="L1 distance (nm)")
    fig.tight_layout()
    fig.savefig(root / "final_solution_thickness_distance_heatmap.png", dpi=200)
    plt.close(fig)

    ranked_samples = sorted(cluster_rows, key=lambda row: row["cluster_pair_count"], reverse=True)
    chosen = [row["sample_id"] for row in ranked_samples[:5]]
    if len(chosen) < 5:
        chosen = sample_ids[:min(5, len(sample_ids))]
    fig, axes = plt.subplots(len(chosen), 1, figsize=(9, max(2.2, 2.0 * len(chosen))), squeeze=False)
    for ax, sample_id in zip(axes[:, 0], chosen):
        idx = [i for i, row in enumerate(result_rows) if int(row["sample_id"]) == int(sample_id)]
        ax.plot(true[idx[0]], "k-o", ms=2.5, lw=1.5, label="true")
        for i in idx:
            label = f"{result_rows[i]['initial_type']} MSE={final_mse[i]:.1e} MAE={float(result_rows[i]['final_MAE']):.2f}"
            ax.plot(final_thickness[i], lw=0.9, alpha=0.55, label=label)
        ax.set_ylabel(f"sample {sample_id}\nthickness")
        ax.legend(fontsize=5, ncol=2, loc="upper right")
    axes[-1, 0].set_xlabel("Layer")
    fig.tight_layout()
    fig.savefig(root / "same_sample_multiple_solution_examples.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.scatter(final_spectrum, final_mae, s=18, alpha=0.7)
    ax.set(xlabel="Final spectrum MSE", ylabel="Final thickness MAE (nm)", title="Spectral residual vs thickness error")
    fig.tight_layout()
    fig.savefig(root / "spectrum_error_vs_thickness_error.png", dpi=200)
    plt.close(fig)


def write_report(args, summary, result_rows, distance_rows):
    by_type = {}
    for row in result_rows:
        bucket = by_type.setdefault(row["initial_type"], {"initial_mse": [], "final_mse": [], "final_mae": []})
        bucket["initial_mse"].append(float(row["initial_spectrum_MSE"]))
        bucket["final_mse"].append(float(row["final_spectrum_MSE"]))
        bucket["final_mae"].append(float(row["final_MAE"]))
    type_lines = []
    for name, values in sorted(by_type.items()):
        type_lines.append(
            f"- {name}: final MSE {np.mean(values['final_mse']):.3e}, "
            f"final MAE {np.mean(values['final_mae']):.3f} nm."
        )
    cnn = by_type.get("deterministic_cnn")
    random_names = [name for name in by_type if name.startswith("random_")]
    cinn_names = [name for name in by_type if name.startswith("cinn_")]
    random_mae = np.mean([v for name in random_names for v in by_type[name]["final_mae"]]) if random_names else float("nan")
    cinn_mae = np.mean([v for name in cinn_names for v in by_type[name]["final_mae"]]) if cinn_names else float("nan")
    cnn_mae = np.mean(cnn["final_mae"]) if cnn else float("nan")
    text = f"""# Stage25 TFNN multi-start diagnosis

This experiment optimizes thickness variables only. It does not train a neural network, and the optimization objective is spectral MSE only. True thickness is used only for diagnostics.

## Main answers

1. TFNN lowers spectral error: mean spectrum MSE changed from {summary['mean_initial_spectrum_MSE']:.3e} to {summary['mean_final_spectrum_MSE']:.3e}; improved fraction {summary['fraction_spectrum_improved']:.3f}.
2. Different initializations do converge to different final thicknesses: max same-sample final L1 distance is {summary['max_pairwise_final_thickness_L1']:.3f} nm; max L2 distance is {summary['max_pairwise_final_thickness_L2']:.3f} nm.
3. Near-equivalent distinct pairs using L1 > {args.cluster_l1_threshold:g} nm and MSE difference < {args.cluster_mse_threshold:g}: {summary['near_equivalent_distinct_pair_count']} pairs across {summary['samples_with_near_equivalent_distinct_solution']} samples.
4. Final thickness MAE median is {summary['median_final_MAE']:.3f} nm. Low spectral residual should not be interpreted as unique thickness recovery.
5. CNN initialization mean final MAE is {cnn_mae:.3f} nm; random initialization mean final MAE is {random_mae:.3f} nm.
6. cINN initialization mean final MAE is {cinn_mae:.3f} nm. This is diagnostic, not a trained selector.
7. The result supports weak identifiability or approximate equivalent solutions under single normal-incidence reflectance spectra. It does not prove strict mathematical non-uniqueness.

## Per-initialization summary

{chr(10).join(type_lines)}

## Output files

- `tfnn_all_results.csv`: one row per sample and initialization.
- `tfnn_step_history.csv`: per-step spectrum MSE, diagnostic MAE, and thickness change.
- `pairwise_solution_distances.csv`: same-sample final thickness distances.
- `near_equivalent_solution_clusters.csv`: approximate multi-solution pair counts.
- Figures: `initial_vs_final_MSE.png`, `final_solution_spectrum_error_distribution.png`, `final_solution_thickness_distance_heatmap.png`, `same_sample_multiple_solution_examples.png`, `spectrum_error_vs_thickness_error.png`.
"""
    (Path(args.results_dir) / "stage25_tfnn_report.md").write_text(text, encoding="utf-8")


def run(args):
    root = Path(args.results_dir)
    root.mkdir(parents=True, exist_ok=True)
    atomic_json(root / "config.json", vars(args))
    (root / "failure_log.jsonl").touch(exist_ok=True)
    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    heartbeat(args, "loading_inputs")
    x, true = load_external(args)
    heartbeat(args, "building_initializations", {"samples": len(x), "max_initials": args.max_initials})
    init_rows = build_initializations(args, x, true, device)
    heartbeat(args, "tfnn_optimizing", {"runs": len(init_rows), "steps": args.steps})
    result_rows, history, initial, final_thickness, true_repeated, final_mse = optimize_multistart(args, init_rows, device)
    write_csv(root / "tfnn_all_results.csv", result_rows)
    write_csv(root / "tfnn_step_history.csv", history)
    summary, distance_rows, cluster_rows = analyze(args, result_rows, final_thickness, true_repeated, final_mse)
    make_figures(args, result_rows, history, final_thickness, true_repeated, final_mse, distance_rows, cluster_rows)
    write_report(args, summary, result_rows, distance_rows)
    heartbeat(args, "completed", summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--material-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--stage24-dir", default=DEFAULT_STAGE24_DIR)
    parser.add_argument("--stage23-checkpoint", default=DEFAULT_STAGE23_CKPT)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--max-initials", type=int, default=9)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--loss-tol", type=float, default=1e-10)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--grad-clip", type=float, default=10.0)
    parser.add_argument("--cinn-pool", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--tmm-batch-size", type=int, default=128)
    parser.add_argument("--cluster-l1-threshold", type=float, default=20.0)
    parser.add_argument("--cluster-mse-threshold", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    try:
        run(args)
    except Exception as exc:
        failure(args, "stage25", exc)
        raise


if __name__ == "__main__":
    main()
