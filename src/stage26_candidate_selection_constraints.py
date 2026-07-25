"""Stage26 candidate selection and constraint-enhancement diagnosis.

No network is trained here. The script reuses Stage23 deterministic CNN,
Stage24 cINN candidates, Stage25 TFNN-refined solutions, and direct TMM scores
to test whether extra observable constraints can select better thickness
candidates than spectrum MSE alone.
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
        "model": "candidate_selection_constraints",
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


def profiles(args, device):
    ns = argparse.Namespace(
        num_points=POINTS,
        wavelength_min=400.0,
        wavelength_max=900.0,
        material_dir=args.material_dir,
    )
    wavelength, n_list, _, _ = s13.material_profiles(ns, LAYERS, device)
    return wavelength, torch.stack(n_list)


def d1(values):
    return values[..., 1:] - values[..., :-1]


def d2(values):
    return values[..., 2:] - 2.0 * values[..., 1:-1] + values[..., :-2]


def zscore(values):
    values = np.asarray(values, dtype=np.float64)
    scale = np.nanstd(values)
    if not np.isfinite(scale) or scale < 1e-12:
        scale = 1.0
    return (values - np.nanmean(values)) / scale


def parse_vec(text):
    return np.asarray(json.loads(text), dtype=np.float32)


def load_external(args):
    path = Path(args.stage24_dir) / "cache" / "external_seed2341_n1000.npz"
    if not path.exists():
        raise FileNotFoundError(f"missing Stage24 external cache: {path}")
    with np.load(path) as data:
        x = data["x"][:args.samples].astype(np.float32)
        true = data["d"][:args.samples].astype(np.float32)
    return x, true


def load_deterministic(args, x, device):
    path = Path(args.stage23_checkpoint)
    if not path.exists():
        raise FileNotFoundError(f"missing Stage23 checkpoint: {path}")
    model = LocalA1024().to(device)
    saved = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(saved["model"])
    model.eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(x), args.batch_size):
            xb = torch.from_numpy(x[start:start + args.batch_size]).to(device)
            chunks.append((LOW + (HIGH - LOW) * model(xb)).cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float32)


def load_cinn_candidates(args, x, device):
    checkpoint = Path(args.stage24_dir) / "checkpoints" / "cinn_seed0_best.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(f"missing Stage24 cINN checkpoint: {checkpoint}")
    model = Cinn().to(device)
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(saved["model"])
    model.eval()
    output = []
    generator = torch.Generator(device=device).manual_seed(args.seed + 2600)
    with torch.no_grad():
        for start in range(0, len(x), args.batch_size):
            xb = torch.from_numpy(x[start:start + args.batch_size]).to(device)
            b = len(xb)
            z = torch.randn(b, args.cinn_k, LAYERS, device=device, generator=generator)
            condition = model.condition(xb).repeat_interleave(args.cinn_k, 0)
            u, _ = model.transform(z.reshape(-1, LAYERS), condition, True)
            output.append(thickness_from_u(u).reshape(b, args.cinn_k, LAYERS).cpu().numpy())
    return np.concatenate(output, axis=0).astype(np.float32)


def load_tfnn_final(args, samples):
    path = Path(args.stage25_dir) / "tfnn_all_results.csv"
    if not path.exists():
        return [[] for _ in range(samples)]
    rows = [[] for _ in range(samples)]
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            sample_id = int(row["sample_id"])
            if sample_id < samples:
                rows[sample_id].append((row["initial_type"], parse_vec(row["final_thickness"])))
    return rows


def spectra_for_candidates(args, candidates, device):
    wavelength, n_profiles = profiles(args, device)
    flat = np.stack([row["thickness"] for row in candidates], axis=0).astype(np.float32)
    chunks = []
    with torch.no_grad():
        for start in range(0, len(flat), args.tmm_batch_size):
            d = torch.from_numpy(flat[start:start + args.tmm_batch_size]).to(device)
            chunks.append(reflectance_normal_incidence_torch(wavelength, d, n_profiles).cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float32)


def build_candidate_pool(args, x, true, device):
    heartbeat(args, "loading_stage_outputs", {"samples": len(x)})
    deterministic = load_deterministic(args, x, device)
    cinn = load_cinn_candidates(args, x, device)
    tfnn_rows = load_tfnn_final(args, len(x))
    rows = []
    for sample_id in range(len(x)):
        rows.append({
            "sample_id": sample_id,
            "source": "deterministic_cnn",
            "candidate_id": "deterministic_cnn",
            "thickness": deterministic[sample_id],
        })
        for k in range(cinn.shape[1]):
            rows.append({
                "sample_id": sample_id,
                "source": "cinn",
                "candidate_id": f"cinn_{k}",
                "thickness": cinn[sample_id, k],
            })
        for initial_type, thickness in tfnn_rows[sample_id]:
            rows.append({
                "sample_id": sample_id,
                "source": "tfnn",
                "candidate_id": f"tfnn_{initial_type}",
                "thickness": thickness,
            })
    heartbeat(args, "scoring_candidates", {"candidates": len(rows)})
    spectra = spectra_for_candidates(args, rows, device)
    target = x[:, 0]
    posterior_mean = cinn.mean(axis=1)
    for idx, row in enumerate(rows):
        sample_id = row["sample_id"]
        spectrum = spectra[idx]
        truth = target[sample_id]
        thickness = row["thickness"]
        row["spectrum_mse"] = float(np.mean((spectrum - truth) ** 2))
        row["d1_mse"] = float(np.mean((d1(spectrum) - d1(truth)) ** 2))
        row["d2_mse"] = float(np.mean((d2(spectrum) - d2(truth)) ** 2))
        row["total_vs_cnn"] = float(abs(np.sum(thickness) - np.sum(deterministic[sample_id])) / LAYERS)
        row["l2_vs_cnn"] = float(np.linalg.norm(thickness - deterministic[sample_id]) / np.sqrt(LAYERS))
        row["l2_vs_cinn_mean"] = float(np.linalg.norm(thickness - posterior_mean[sample_id]) / np.sqrt(LAYERS))
        row["pair_period_std"] = float(np.std(thickness[0::2]) + np.std(thickness[1::2]))
        row["adjacent_smoothness"] = float(np.mean(np.abs(np.diff(thickness))))
        row["mae_nm"] = float(np.mean(np.abs(thickness - true[sample_id])))
        row["spectrum"] = spectrum
    return rows


def add_scores(rows):
    metric_names = [
        "spectrum_mse",
        "d1_mse",
        "d2_mse",
        "total_vs_cnn",
        "l2_vs_cnn",
        "l2_vs_cinn_mean",
        "pair_period_std",
        "adjacent_smoothness",
    ]
    by_sample = {}
    for row in rows:
        by_sample.setdefault(row["sample_id"], []).append(row)
    for sample_rows in by_sample.values():
        for metric in metric_names:
            values = np.array([row[metric] for row in sample_rows], dtype=np.float64)
            zs = zscore(np.log10(values + 1e-12) if "mse" in metric else values)
            for row, value in zip(sample_rows, zs):
                row[f"z_{metric}"] = float(value)
        for row in sample_rows:
            row["score_spectrum"] = row["z_spectrum_mse"]
            row["score_spectrum_d1_d2"] = row["z_spectrum_mse"] + 0.5 * row["z_d1_mse"] + 0.25 * row["z_d2_mse"]
            row["score_spectrum_derivative_total"] = row["score_spectrum_d1_d2"] + 0.35 * row["z_total_vs_cnn"]
            row["score_cnn_anchor"] = row["score_spectrum_d1_d2"] + 0.45 * row["z_l2_vs_cnn"]
            row["score_cinn_posterior_anchor"] = row["score_spectrum_d1_d2"] + 0.45 * row["z_l2_vs_cinn_mean"]
            row["score_period_prior"] = row["score_spectrum_d1_d2"] + 0.25 * row["z_pair_period_std"]
            row["score_smoothness_prior"] = row["score_spectrum_d1_d2"] + 0.25 * row["z_adjacent_smoothness"]
            row["score_all_constraints"] = (
                row["score_spectrum_d1_d2"]
                + 0.25 * row["z_total_vs_cnn"]
                + 0.25 * row["z_l2_vs_cnn"]
                + 0.15 * row["z_l2_vs_cinn_mean"]
                + 0.10 * row["z_adjacent_smoothness"]
            )


def evaluate_selectors(args, rows):
    selectors = [
        ("oracle_mae_not_deployable", "mae_nm"),
        ("spectrum_mse", "score_spectrum"),
        ("spectrum_d1_d2", "score_spectrum_d1_d2"),
        ("spectrum_derivative_total", "score_spectrum_derivative_total"),
        ("cnn_anchor", "score_cnn_anchor"),
        ("cinn_posterior_anchor", "score_cinn_posterior_anchor"),
        ("period_prior", "score_period_prior"),
        ("smoothness_prior", "score_smoothness_prior"),
        ("all_constraints", "score_all_constraints"),
    ]
    by_sample = {}
    for row in rows:
        by_sample.setdefault(row["sample_id"], []).append(row)
    selected_rows = []
    summary_rows = []
    for selector, key in selectors:
        selected = []
        for sample_id, sample_rows in sorted(by_sample.items()):
            best = min(sample_rows, key=lambda row: row[key])
            oracle = min(sample_rows, key=lambda row: row["mae_nm"])
            spectrum = min(sample_rows, key=lambda row: row["spectrum_mse"])
            selected.append(best)
            selected_rows.append({
                "selector": selector,
                "sample_id": sample_id,
                "source": best["source"],
                "candidate_id": best["candidate_id"],
                "selected_mae_nm": best["mae_nm"],
                "selected_spectrum_mse": best["spectrum_mse"],
                "oracle_mae_nm": oracle["mae_nm"],
                "spectrum_only_mae_nm": spectrum["mae_nm"],
                "regret_vs_oracle_nm": best["mae_nm"] - oracle["mae_nm"],
                "improvement_vs_spectrum_only_nm": spectrum["mae_nm"] - best["mae_nm"],
            })
        maes = np.array([row["mae_nm"] for row in selected], dtype=np.float64)
        regrets = np.array([
            min(by_sample[row["sample_id"]], key=lambda item: item[key])["mae_nm"]
            - min(by_sample[row["sample_id"]], key=lambda item: item["mae_nm"])["mae_nm"]
            for row in selected
        ])
        summary_rows.append({
            "selector": selector,
            "mean_MAE_nm": float(maes.mean()),
            "median_MAE_nm": float(np.median(maes)),
            "p90_MAE_nm": float(np.quantile(maes, 0.9)),
            "mean_regret_vs_oracle_nm": float(regrets.mean()),
            "median_regret_vs_oracle_nm": float(np.median(regrets)),
            "selected_cnn_fraction": float(np.mean([row["source"] == "deterministic_cnn" for row in selected])),
            "selected_cinn_fraction": float(np.mean([row["source"] == "cinn" for row in selected])),
            "selected_tfnn_fraction": float(np.mean([row["source"] == "tfnn" for row in selected])),
        })
    return summary_rows, selected_rows


def diagnose_rank_consistency(rows):
    by_sample = {}
    for row in rows:
        by_sample.setdefault(row["sample_id"], []).append(row)
    output = []
    for sample_id, sample_rows in sorted(by_sample.items()):
        spectrum = np.array([row["spectrum_mse"] for row in sample_rows], dtype=np.float64)
        mae = np.array([row["mae_nm"] for row in sample_rows], dtype=np.float64)
        spec_rank = np.argsort(np.argsort(spectrum))
        mae_rank = np.argsort(np.argsort(mae))
        corr = float(np.corrcoef(spec_rank, mae_rank)[0, 1]) if len(sample_rows) > 2 else float("nan")
        near_low = spectrum <= np.quantile(spectrum, 0.1)
        wrong = mae >= np.quantile(mae, 0.75)
        output.append({
            "sample_id": sample_id,
            "spectrum_mae_rank_corr": corr,
            "low_spectrum_high_mae_count": int(np.sum(near_low & wrong)),
            "candidate_count": len(sample_rows),
        })
    return output


def serializable_candidate_rows(rows):
    keys = [
        "sample_id", "source", "candidate_id", "spectrum_mse", "d1_mse", "d2_mse",
        "total_vs_cnn", "l2_vs_cnn", "l2_vs_cinn_mean", "pair_period_std",
        "adjacent_smoothness", "mae_nm",
    ]
    return [{key: row[key] for key in keys} for row in rows]


def make_figures(args, summary_rows, selected_rows, rank_rows, rows):
    root = Path(args.results_dir)
    plt.style.use("seaborn-v0_8-whitegrid")
    labels = [row["selector"] for row in summary_rows]
    mean_mae = [row["mean_MAE_nm"] for row in summary_rows]
    regret = [row["mean_regret_vs_oracle_nm"] for row in summary_rows]
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    ax.bar(range(len(labels)), mean_mae)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=40, ha="right")
    ax.set_ylabel("Selected candidate MAE (nm)")
    ax.set_title("Candidate selector quality")
    fig.tight_layout()
    fig.savefig(root / "selector_mae_comparison.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    ax.bar(range(len(labels)), regret)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=40, ha="right")
    ax.set_ylabel("Regret vs oracle (nm)")
    ax.set_title("Selector regret reveals ranking bottleneck")
    fig.tight_layout()
    fig.savefig(root / "selector_regret_comparison.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.hist([row["spectrum_mae_rank_corr"] for row in rank_rows], bins=14)
    ax.set_xlabel("Within-sample rank correlation: spectrum MSE vs thickness MAE")
    ax.set_ylabel("Samples")
    ax.set_title("Low spectrum error is weakly aligned with thickness accuracy")
    fig.tight_layout()
    fig.savefig(root / "spectrum_mae_rank_correlation.png", dpi=220)
    plt.close(fig)

    sample_rows = {}
    for row in rows:
        sample_rows.setdefault(row["sample_id"], []).append(row)
    problematic = sorted(rank_rows, key=lambda row: row["low_spectrum_high_mae_count"], reverse=True)[:5]
    fig, axes = plt.subplots(len(problematic), 1, figsize=(6.2, max(2.2, 2.0 * len(problematic))), squeeze=False)
    for ax, item in zip(axes[:, 0], problematic):
        sr = sample_rows[item["sample_id"]]
        ax.scatter([row["spectrum_mse"] for row in sr], [row["mae_nm"] for row in sr], s=18, alpha=0.7)
        ax.set_xscale("log")
        ax.set_ylabel(f"sample {item['sample_id']}\nMAE")
    axes[-1, 0].set_xlabel("Spectrum MSE")
    fig.tight_layout()
    fig.savefig(root / "low_spectrum_high_mae_examples.png", dpi=220)
    plt.close(fig)

    best_selector = min([row for row in summary_rows if row["selector"] != "oracle_mae_not_deployable"], key=lambda row: row["mean_MAE_nm"])["selector"]
    best_rows = [row for row in selected_rows if row["selector"] == best_selector]
    spectrum_rows = [row for row in selected_rows if row["selector"] == "spectrum_mse"]
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.scatter(
        [row["selected_mae_nm"] for row in spectrum_rows],
        [row["selected_mae_nm"] for row in best_rows],
        s=22,
        alpha=0.75,
    )
    limit = max(max(row["selected_mae_nm"] for row in spectrum_rows), max(row["selected_mae_nm"] for row in best_rows))
    ax.plot([0, limit], [0, limit], "k--", lw=1)
    ax.set_xlabel("Spectrum-only selected MAE (nm)")
    ax.set_ylabel(f"{best_selector} selected MAE (nm)")
    ax.set_title("Best constraint selector vs spectrum-only")
    fig.tight_layout()
    fig.savefig(root / "best_selector_vs_spectrum_only.png", dpi=220)
    plt.close(fig)


def write_report(args, summary_rows, rank_rows, decision):
    best = min([row for row in summary_rows if row["selector"] != "oracle_mae_not_deployable"], key=lambda row: row["mean_MAE_nm"])
    spectrum = next(row for row in summary_rows if row["selector"] == "spectrum_mse")
    oracle = next(row for row in summary_rows if row["selector"] == "oracle_mae_not_deployable")
    mean_corr = float(np.nanmean([row["spectrum_mae_rank_corr"] for row in rank_rows]))
    bad_count = int(sum(row["low_spectrum_high_mae_count"] for row in rank_rows))
    text = f"""# Stage26 candidate selection and constraint diagnosis

This stage does not train a neural network. It reuses Stage23 deterministic CNN, Stage24 cINN candidates, and Stage25 TFNN-refined solutions, then tests whether observable constraints can select better candidates than spectrum MSE alone.

## Main result

- Spectrum-only selection MAE: {spectrum['mean_MAE_nm']:.3f} nm.
- Best deployable selector: `{best['selector']}` with MAE {best['mean_MAE_nm']:.3f} nm.
- Diagnostic oracle lower bound: {oracle['mean_MAE_nm']:.3f} nm.
- Improvement over spectrum-only: {spectrum['mean_MAE_nm'] - best['mean_MAE_nm']:.3f} nm.
- Remaining gap to oracle: {best['mean_MAE_nm'] - oracle['mean_MAE_nm']:.3f} nm.
- Mean rank correlation between spectrum residual and thickness MAE: {mean_corr:.3f}.
- Low-spectrum but high-MAE candidates observed: {bad_count}.

## Interpretation

The result directly supports the Stage25 conclusion: the bottleneck is candidate selection and constraint design, not finding low-residual spectra. Extra constraints can be useful only if they reduce thickness error without simply reintroducing a brittle single-CNN prior.

Do not claim strict mathematical non-uniqueness. The supported statement is: single normal-incidence reflectance produces weak identifiability or approximate equivalent solutions, and candidate selection needs additional information or stronger physically justified priors.

## Recommended next step

{decision['next_step']}
"""
    (Path(args.results_dir) / "stage26_candidate_selection_report.md").write_text(text, encoding="utf-8")


def run(args):
    root = Path(args.results_dir)
    root.mkdir(parents=True, exist_ok=True)
    atomic_json(root / "config.json", vars(args))
    (root / "failure_log.jsonl").touch(exist_ok=True)
    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    heartbeat(args, "loading_external")
    x, true = load_external(args)
    rows = build_candidate_pool(args, x, true, device)
    add_scores(rows)
    summary_rows, selected_rows = evaluate_selectors(args, rows)
    rank_rows = diagnose_rank_consistency(rows)
    write_csv(root / "candidate_pool_scores.csv", serializable_candidate_rows(rows))
    write_csv(root / "selector_summary.csv", summary_rows)
    write_csv(root / "selector_selected_by_sample.csv", selected_rows)
    write_csv(root / "spectrum_mae_rank_diagnostics.csv", rank_rows)
    best = min([row for row in summary_rows if row["selector"] != "oracle_mae_not_deployable"], key=lambda row: row["mean_MAE_nm"])
    spectrum = next(row for row in summary_rows if row["selector"] == "spectrum_mse")
    oracle = next(row for row in summary_rows if row["selector"] == "oracle_mae_not_deployable")
    decision = {
        "samples": args.samples,
        "candidate_count": len(rows),
        "spectrum_only_mae_nm": spectrum["mean_MAE_nm"],
        "best_deployable_selector": best["selector"],
        "best_deployable_mae_nm": best["mean_MAE_nm"],
        "oracle_mae_nm": oracle["mean_MAE_nm"],
        "improvement_vs_spectrum_only_nm": spectrum["mean_MAE_nm"] - best["mean_MAE_nm"],
        "remaining_gap_to_oracle_nm": best["mean_MAE_nm"] - oracle["mean_MAE_nm"],
        "mean_spectrum_mae_rank_corr": float(np.nanmean([row["spectrum_mae_rank_corr"] for row in rank_rows])),
        "low_spectrum_high_mae_count": int(sum(row["low_spectrum_high_mae_count"] for row in rank_rows)),
        "next_step": "Prioritize a selector/constraint module before larger cINN or TFNN runs; test constraints with held-out external data and avoid using oracle thickness for selection.",
    }
    atomic_json(root / "stage26_candidate_selection_decision.json", decision)
    make_figures(args, summary_rows, selected_rows, rank_rows, rows)
    write_report(args, summary_rows, rank_rows, decision)
    heartbeat(args, "completed", decision)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--material-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--stage23-checkpoint", default="results/stage23_from_scratch_v1/checkpoints/local_A_1024_formal_seed1.pt")
    parser.add_argument("--stage24-dir", default="results/stage24_cinn_multisolution_v1")
    parser.add_argument("--stage25-dir", default="results/stage25_tfnn_multistart_v1")
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--cinn-k", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--tmm-batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    try:
        run(args)
    except Exception as exc:
        failure(args, "stage26", exc)
        raise


if __name__ == "__main__":
    main()
