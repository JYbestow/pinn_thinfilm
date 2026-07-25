"""Stage32: calibrated multi-solution coverage for the Stage24 cINN.

This does not retrain the cINN.  A labelled calibration split chooses conformal
set radii, then a disjoint synthetic external split estimates coverage.  The
result is a statistical coverage guarantee under exchangeability, not a claim
that any individual sample's true thickness is known.
"""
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

from stage24_cinn_multisolution_diagnosis import Cinn, dataset, thickness_from_u

LAYERS, LOW, HIGH, POINTS = 20, 10.0, 50.0, 1024


def write_csv(path, rows):
    rows = list(rows); keys = list(rows[0]) if rows else ["status"]
    for row in rows: keys.extend(k for k in row if k not in keys)
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys); writer.writeheader(); writer.writerows(rows)


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2), encoding="utf-8")


def conformal_quantile(scores, level):
    """Split-conformal quantile with finite-sample correction."""
    values = np.sort(np.asarray(scores, dtype=np.float64)); index = min(len(values) - 1, math.ceil((len(values) + 1) * level) - 1)
    return float(values[index])


def sample_candidates(model, x, count, batch_size, device, seed):
    generator = torch.Generator(device=device).manual_seed(seed); output = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            xb = torch.from_numpy(x[start:start + batch_size]).to(device); b = len(xb)
            z = torch.randn(b, count, LAYERS, device=device, generator=generator)
            condition = model.condition(xb).repeat_interleave(count, 0)
            u, _ = model.transform(z.reshape(-1, LAYERS), condition, True)
            output.append(thickness_from_u(u).reshape(b, count, LAYERS).cpu().numpy())
    return np.concatenate(output)


def cluster_representatives(candidates, max_clusters=5, mean_l1_threshold=4.0):
    centers = []
    for candidate in candidates:
        if not centers or min(np.abs(candidate - c).mean() for c in centers) > mean_l1_threshold:
            centers.append(candidate)
        if len(centers) == max_clusters: break
    return np.asarray(centers, dtype=np.float32)


def evaluate(candidates, true, levels, ks):
    rows = []; scores = {}
    for k in ks:
        sample = candidates[:, :k]
        error = np.abs(sample - true[:, None])
        nearest = error.mean(2).min(1)
        nearest_max_layer = error.max(2).min(1)
        mean = sample.mean(1); std = sample.std(1).clip(.25, None)
        interval_score = (np.abs(true - mean) / std).max(1)
        scores[k] = {"nearest_mae_nm": nearest, "nearest_max_layer_error_nm": nearest_max_layer, "simultaneous_interval_score": interval_score}
    return scores


def make_figures(root, calibration, external, thresholds, levels, ks):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "svg.fonttype": "none", "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.3))
    for level in levels:
        axes[0].plot(ks, [external[k]["candidate_ball_coverage"][str(level)] for k in ks], "o-", label=f"target {level:.0%}")
    axes[0].axhline(.9, color="0.45", ls="--", lw=.8); axes[0].set(xlabel="cINN candidates K", ylabel="External coverage", ylim=(0, 1.03), title="Calibrated candidate-set coverage"); axes[0].legend(fontsize=7)
    axes[1].plot(ks, [external[k]["mean_interval_width_nm"] for k in ks], "o-", color="#F58518")
    axes[1].set(xlabel="cINN candidates K", ylabel="Mean simultaneous interval width (nm)", title="Cost of 90% all-layer coverage")
    fig.tight_layout(); fig.savefig(root / "coverage_and_set_width.png", dpi=250); fig.savefig(root / "coverage_and_set_width.svg"); plt.close(fig)
    k = max(ks); fig, ax = plt.subplots(figsize=(5.3, 3.6))
    ax.hist(calibration[k]["nearest_mae_nm"], bins=35, alpha=.65, label="calibration")
    ax.hist(external[k]["nearest_mae_nm_raw"], bins=35, alpha=.55, label="external")
    for level in levels: ax.axvline(thresholds[k]["candidate_radius_nm"][str(level)], ls="--", label=f"{level:.0%} radius")
    ax.set(xlabel="Nearest candidate MAE (nm)", ylabel="Samples", title=f"K={k}: candidate-set radius calibration"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(root / "nearest_candidate_radius_distribution.png", dpi=250); fig.savefig(root / "nearest_candidate_radius_distribution.svg"); plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True); parser.add_argument("--material-dir", required=True); parser.add_argument("--stage24-results", default="results/stage24_cinn_multisolution_v1")
    parser.add_argument("--device", default="cuda"); parser.add_argument("--calibration-samples", type=int, default=1000); parser.add_argument("--external-samples", type=int, default=1000)
    parser.add_argument("--candidates", type=int, default=256); parser.add_argument("--batch-size", type=int, default=64); parser.add_argument("--sim-batch-size", type=int, default=32)
    parser.add_argument("--levels", default="0.80,0.90,0.95"); parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(); args.levels = tuple(float(x) for x in args.levels.split(",")); root = Path(args.results_dir); root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu"); started = time.time()
    save_json(root / "run_state.json", {"stage": "conformal_multisolution_coverage", "status": "running", "device": str(device)})
    checkpoint = Path(args.stage24_results) / "checkpoints" / "cinn_seed0_best.pt"
    if not checkpoint.exists(): raise FileNotFoundError(f"Stage24 checkpoint not found: {checkpoint}")
    model = Cinn().to(device); saved = torch.load(checkpoint, map_location=device, weights_only=False); model.load_state_dict(saved["model"])
    print("[stage32] generating independent calibration split", flush=True)
    calibration_x, calibration_d = dataset(args, "calibration", args.calibration_samples, 3241, device)
    print("[stage32] generating independent external split", flush=True)
    external_x, external_d = dataset(args, "external_coverage", args.external_samples, 3242, device)
    print("[stage32] sampling calibration candidates", flush=True)
    calibration_candidates = sample_candidates(model, calibration_x, args.candidates, args.batch_size, device, 4321)
    print("[stage32] sampling external candidates", flush=True)
    external_candidates = sample_candidates(model, external_x, args.candidates, args.batch_size, device, 4322)
    ks = tuple(k for k in (16, 32, 64, 128, args.candidates) if k <= args.candidates)
    ks = tuple(dict.fromkeys(ks)); calibration = evaluate(calibration_candidates, calibration_d, args.levels, ks); external_raw = evaluate(external_candidates, external_d, args.levels, ks)
    thresholds = {}; external = {}; coverage_rows = []
    for k in ks:
        radius = {str(level): conformal_quantile(calibration[k]["nearest_mae_nm"], level) for level in args.levels}
        max_radius = {str(level): conformal_quantile(calibration[k]["nearest_max_layer_error_nm"], level) for level in args.levels}
        scale = {str(level): conformal_quantile(calibration[k]["simultaneous_interval_score"], level) for level in args.levels}
        mean = external_candidates[:, :k].mean(1); std = external_candidates[:, :k].std(1).clip(.25, None)
        candidate_cov = {str(level): float((external_raw[k]["nearest_mae_nm"] <= radius[str(level)]).mean()) for level in args.levels}
        max_ball_cov = {str(level): float((external_raw[k]["nearest_max_layer_error_nm"] <= max_radius[str(level)]).mean()) for level in args.levels}
        interval_cov = {}; widths = {}
        for level in args.levels:
            low = np.clip(mean - scale[str(level)] * std, LOW, HIGH); high = np.clip(mean + scale[str(level)] * std, LOW, HIGH)
            interval_cov[str(level)] = float(((external_d >= low) & (external_d <= high)).all(1).mean())
            widths[str(level)] = float((high - low).mean())
            coverage_rows.append({"K": k, "set_type": "candidate_ball", "target_coverage": level, "external_coverage": candidate_cov[str(level)], "calibration_radius_or_scale": radius[str(level)], "mean_width_nm": radius[str(level)] * 2})
            coverage_rows.append({"K": k, "set_type": "candidate_all_layer_ball", "target_coverage": level, "external_coverage": max_ball_cov[str(level)], "calibration_radius_or_scale": max_radius[str(level)], "mean_width_nm": max_radius[str(level)] * 2})
            coverage_rows.append({"K": k, "set_type": "simultaneous_layer_interval", "target_coverage": level, "external_coverage": interval_cov[str(level)], "calibration_radius_or_scale": scale[str(level)], "mean_width_nm": widths[str(level)]})
        thresholds[k] = {"candidate_radius_nm": radius, "candidate_all_layer_radius_nm": max_radius, "simultaneous_interval_scale": scale}
        external[k] = {"candidate_ball_coverage": candidate_cov, "candidate_all_layer_ball_coverage": max_ball_cov, "simultaneous_interval_coverage": interval_cov, "mean_interval_width_nm": widths[str(0.90)], "nearest_mae_nm_raw": external_raw[k]["nearest_mae_nm"].tolist()}
    write_csv(root / "coverage_summary.csv", coverage_rows); save_json(root / "conformal_thresholds.json", thresholds)
    per_sample = []
    final_k = max(ks); final_radius = thresholds[final_k]["candidate_radius_nm"][str(0.90)]; final_max_radius = thresholds[final_k]["candidate_all_layer_radius_nm"][str(0.90)]; final_scale = thresholds[final_k]["simultaneous_interval_scale"][str(0.90)]
    mean = external_candidates[:, :final_k].mean(1); std = external_candidates[:, :final_k].std(1).clip(.25, None); low = np.clip(mean - final_scale * std, LOW, HIGH); high = np.clip(mean + final_scale * std, LOW, HIGH)
    nearest = external_raw[final_k]["nearest_mae_nm"]
    for i in range(len(external_d)):
        per_sample.append({"sample_id": i, "nearest_candidate_mae_nm_diagnostic": float(nearest[i]), "candidate_ball_contains_true_diagnostic": bool(nearest[i] <= final_radius), "candidate_all_layer_ball_contains_true_diagnostic": bool(external_raw[final_k]["nearest_max_layer_error_nm"][i] <= final_max_radius), "all_layers_interval_contains_true_diagnostic": bool(((external_d[i] >= low[i]) & (external_d[i] <= high[i])).all()), "mean_interval_width_nm": float((high[i] - low[i]).mean())})
    write_csv(root / "external_coverage_per_sample.csv", per_sample)
    examples = []
    for i in range(min(32, len(external_d))):
        representatives = cluster_representatives(external_candidates[i, :final_k])
        examples.append({"sample_id": i, "candidate_count": final_k, "representative_cluster_count": len(representatives), "candidate_set_radius_nm": final_radius, "interval_low_nm": json.dumps(low[i].round(3).tolist()), "interval_high_nm": json.dumps(high[i].round(3).tolist()), "candidate_representatives_nm": json.dumps(representatives.round(3).tolist())})
    write_csv(root / "deployment_style_candidate_sets.csv", examples)
    make_figures(root, calibration, external, thresholds, args.levels, ks)
    summary = {"calibration_samples": args.calibration_samples, "external_samples": args.external_samples, "candidate_count": final_k, "target_coverage": 0.90, "external_candidate_ball_coverage": external[final_k]["candidate_ball_coverage"]["0.9"], "candidate_ball_radius_nm": final_radius, "external_candidate_all_layer_ball_coverage": external[final_k]["candidate_all_layer_ball_coverage"]["0.9"], "candidate_all_layer_radius_nm": final_max_radius, "external_simultaneous_interval_coverage": external[final_k]["simultaneous_interval_coverage"]["0.9"], "mean_simultaneous_interval_width_nm": external[final_k]["mean_interval_width_nm"], "interpretation": "Coverage is statistically calibrated on a separate synthetic split; it is not an individual-sample truth guarantee and does not establish real-world calibration."}
    save_json(root / "stage32_coverage_decision.json", summary)
    report = f"""# Stage32 calibrated multi-solution coverage

The fixed Stage24 cINN was not retrained. A separate labelled calibration split (seed 3241) selected split-conformal thresholds, and an untouched synthetic external split (seed 3242) evaluated them. This gives a distributional coverage test, not an assertion that a specific candidate is the true physical stack.

For K={final_k} candidates and target 90% coverage:

- Candidate-ball external coverage: {summary['external_candidate_ball_coverage']:.3f}; calibrated nearest-candidate radius: {final_radius:.3f} nm mean MAE per layer.
- All-layer candidate-ball external coverage: {summary['external_candidate_all_layer_ball_coverage']:.3f}; calibrated maximum per-layer radius: {final_max_radius:.3f} nm.
- Simultaneous 20-layer interval external coverage: {summary['external_simultaneous_interval_coverage']:.3f}; mean interval width: {summary['mean_simultaneous_interval_width_nm']:.3f} nm.

The deployment-style file contains up to five representative candidate clusters plus a calibrated all-layer interval. True thickness is intentionally absent from that file. The evaluation CSV retains truth only for audit. A 90% statement is valid only for similarly generated synthetic samples under exchangeability; no per-sample or real-measurement guarantee is claimed.

Runtime: {(time.time() - started) / 60:.2f} minutes.
"""
    (root / "stage32_conformal_coverage_report.md").write_text(report, encoding="utf-8")
    save_json(root / "run_state.json", {"stage": "conformal_multisolution_coverage", "status": "complete", "runtime_minutes": (time.time() - started) / 60})
    print(report)


if __name__ == "__main__": main()
