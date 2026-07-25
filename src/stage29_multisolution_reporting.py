"""Stage29 multi-solution candidate reporting.

This stage does not train a model. It turns the existing candidate pool into a
multi-solution output: spectral-equivalent clusters, representative thickness
vectors, uncertainty ranges by layer, and diagnostic coverage against the true
external thicknesses.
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


LAYERS = 20


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temp, path)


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
    os.replace(temp, path)


def heartbeat(args, phase, progress=None):
    state = {
        "updated_at": time.strftime("%FT%T"),
        "phase": phase,
        "model": "multisolution_reporting",
        "progress": progress or {},
    }
    atomic_json(Path(args.results_dir) / "heartbeat.json", state)
    atomic_json(Path(args.results_dir) / "run_state.json", state)


def failure(args, exc):
    with (Path(args.results_dir) / "failure_log.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({
            "time": time.strftime("%FT%T"),
            "error": repr(exc),
            "traceback": traceback.format_exc(),
        }) + "\n")


def parse_vec(text):
    return np.asarray(json.loads(text), dtype=np.float32)


def vec_text(values):
    return json.dumps([float(x) for x in values], separators=(",", ":"))


def load_true(args):
    with np.load(args.external_cache) as data:
        return data["d"].astype(np.float32)


def load_candidates(args):
    rows = []
    with Path(args.candidate_pool).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            item = {
                "sample_id": int(row["sample_id"]),
                "source": row["source"],
                "candidate_id": row["candidate_id"],
                "spectrum_mse": float(row["spectrum_mse"]),
                "d1_mse": float(row["d1_mse"]),
                "d2_mse": float(row["d2_mse"]),
                "mae_nm": float(row["mae_nm"]),
            }
            item["score"] = np.log10(item["spectrum_mse"] + 1e-12) + 0.25 * np.log10(item["d1_mse"] + 1e-14) + 0.10 * np.log10(item["d2_mse"] + 1e-16)
            rows.append(item)
    tfnn_path = Path(args.stage25_results) / "tfnn_all_results.csv"
    thickness_by_key = {}
    if tfnn_path.exists():
        with tfnn_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                key = (int(row["sample_id"]), "tfnn", "tfnn_" + row["initial_type"])
                thickness_by_key[key] = parse_vec(row["final_thickness"])
    # Stage26 candidate_pool_scores intentionally omits thickness to stay compact.
    # For cINN/CNN thickness vectors, use Stage24/25 representative sources are not
    # sufficient, so cluster output is based on TFNN plus CNN-like reported rows
    # from Stage25 when available. If absent, fall back to score-only candidate ids.
    return rows, thickness_by_key


def load_stage25_all(args):
    path = Path(args.stage25_results) / "tfnn_all_results.csv"
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append({
                "sample_id": int(row["sample_id"]),
                "source": "tfnn",
                "candidate_id": "tfnn_" + row["initial_type"],
                "spectrum_mse": float(row["final_spectrum_MSE"]),
                "mae_nm": float(row["final_MAE"]),
                "thickness": parse_vec(row["final_thickness"]),
            })
    return rows


def cluster_sample(rows, max_clusters, distance_threshold):
    selected = sorted(rows, key=lambda row: row["spectrum_mse"])[: max(1, len(rows))]
    clusters = []
    for row in selected:
        assigned = False
        for cluster in clusters:
            rep = cluster[0]["thickness"]
            if float(np.abs(row["thickness"] - rep).sum()) <= distance_threshold:
                cluster.append(row)
                assigned = True
                break
        if not assigned:
            clusters.append([row])
        if len(clusters) >= max_clusters and all(len(c) for c in clusters):
            pass
    clusters = sorted(clusters, key=lambda cluster: min(row["spectrum_mse"] for row in cluster))[:max_clusters]
    return clusters


def summarize(args, stage25_rows, true):
    by_sample = {}
    for row in stage25_rows:
        by_sample.setdefault(row["sample_id"], []).append(row)
    cluster_rows = []
    layer_rows = []
    sample_rows = []
    all_cluster_counts = []
    covered_samples = 0
    oracle_in_output = 0
    for sample_id, rows in sorted(by_sample.items()):
        if sample_id >= args.samples:
            continue
        top_rows = sorted(rows, key=lambda row: row["spectrum_mse"])[:args.top_candidates]
        clusters = cluster_sample(top_rows, args.max_clusters, args.cluster_l1_threshold)
        all_cluster_counts.append(len(clusters))
        oracle = min(rows, key=lambda row: row["mae_nm"])
        oracle_cluster_hit = False
        all_thickness = np.stack([row["thickness"] for row in top_rows], axis=0)
        low = np.quantile(all_thickness, 0.05, axis=0)
        high = np.quantile(all_thickness, 0.95, axis=0)
        covered = bool(np.all((true[sample_id] >= low) & (true[sample_id] <= high)))
        covered_samples += int(covered)
        for layer in range(LAYERS):
            layer_rows.append({
                "sample_id": sample_id,
                "layer": layer + 1,
                "p05_nm": float(low[layer]),
                "p50_nm": float(np.quantile(all_thickness[:, layer], 0.5)),
                "p95_nm": float(high[layer]),
                "width_nm": float(high[layer] - low[layer]),
                "true_nm": float(true[sample_id, layer]),
                "true_inside_5_95": int(low[layer] <= true[sample_id, layer] <= high[layer]),
            })
        for cid, cluster in enumerate(clusters):
            best = min(cluster, key=lambda row: row["spectrum_mse"])
            rep = best["thickness"]
            if any(row["candidate_id"] == oracle["candidate_id"] for row in cluster):
                oracle_cluster_hit = True
            cluster_rows.append({
                "sample_id": sample_id,
                "cluster_id": cid,
                "cluster_size": len(cluster),
                "representative_source": best["source"],
                "representative_candidate_id": best["candidate_id"],
                "representative_thickness": vec_text(rep),
                "best_spectrum_mse": float(best["spectrum_mse"]),
                "representative_mae_nm_diagnostic": float(best["mae_nm"]),
                "mean_cluster_mae_nm_diagnostic": float(np.mean([row["mae_nm"] for row in cluster])),
                "max_L1_to_other_cluster_nm": float(max([np.abs(rep - min(other, key=lambda row: row["spectrum_mse"])["thickness"]).sum() for other in clusters] or [0])),
            })
        oracle_in_output += int(oracle_cluster_hit)
        sample_rows.append({
            "sample_id": sample_id,
            "cluster_count": len(clusters),
            "top_candidate_count": len(top_rows),
            "uncertainty_mean_width_nm": float(np.mean(high - low)),
            "uncertainty_max_width_nm": float(np.max(high - low)),
            "all_layers_true_inside_5_95": int(covered),
            "oracle_candidate_represented": int(oracle_cluster_hit),
            "best_single_spectrum_mse_MAE_diagnostic": float(min(rows, key=lambda row: row["spectrum_mse"])["mae_nm"]),
            "oracle_MAE_diagnostic": float(oracle["mae_nm"]),
        })
    decision = {
        "samples": len(sample_rows),
        "mean_cluster_count": float(np.mean(all_cluster_counts)),
        "median_cluster_count": float(np.median(all_cluster_counts)),
        "mean_uncertainty_width_nm": float(np.mean([row["uncertainty_mean_width_nm"] for row in sample_rows])),
        "max_uncertainty_width_nm": float(np.max([row["uncertainty_max_width_nm"] for row in sample_rows])),
        "all_layer_coverage_fraction": float(covered_samples / max(1, len(sample_rows))),
        "oracle_cluster_represented_fraction": float(oracle_in_output / max(1, len(sample_rows))),
        "mean_best_single_MAE_nm_diagnostic": float(np.mean([row["best_single_spectrum_mse_MAE_diagnostic"] for row in sample_rows])),
        "mean_oracle_MAE_nm_diagnostic": float(np.mean([row["oracle_MAE_diagnostic"] for row in sample_rows])),
    }
    return cluster_rows, layer_rows, sample_rows, decision


def make_figures(args, sample_rows, layer_rows, cluster_rows):
    root = Path(args.results_dir)
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    ax.hist([row["cluster_count"] for row in sample_rows], bins=np.arange(1, args.max_clusters + 2) - 0.5)
    ax.set_xlabel("Reported cluster count")
    ax.set_ylabel("Samples")
    ax.set_title("Number of spectral-equivalent solution clusters")
    fig.tight_layout()
    fig.savefig(root / "cluster_count_distribution.png", dpi=220)
    plt.close(fig)

    widths = {}
    for row in layer_rows:
        widths.setdefault(row["layer"], []).append(row["width_nm"])
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    ax.bar(list(widths), [np.mean(v) for v in widths.values()])
    ax.set_xlabel("Layer")
    ax.set_ylabel("Mean 5-95% candidate width (nm)")
    ax.set_title("Layer-wise uncertainty in multi-solution output")
    fig.tight_layout()
    fig.savefig(root / "layer_uncertainty_width.png", dpi=220)
    plt.close(fig)

    chosen = sorted(sample_rows, key=lambda row: row["uncertainty_mean_width_nm"], reverse=True)[:5]
    fig, axes = plt.subplots(len(chosen), 1, figsize=(9, max(2.2, 2.0 * len(chosen))), squeeze=False)
    for ax, sample in zip(axes[:, 0], chosen):
        reps = [row for row in cluster_rows if row["sample_id"] == sample["sample_id"]]
        for row in reps:
            ax.plot(json.loads(row["representative_thickness"]), marker="o", ms=2, lw=1, alpha=0.75, label=f"c{row['cluster_id']} mse={row['best_spectrum_mse']:.1e}")
        ax.set_ylabel(f"sample {sample['sample_id']}")
        ax.legend(fontsize=6, ncol=2, loc="upper right")
    axes[-1, 0].set_xlabel("Layer")
    fig.tight_layout()
    fig.savefig(root / "representative_multisolution_examples.png", dpi=220)
    plt.close(fig)


def write_report(args, decision):
    text = f"""# Stage29 multi-solution reporting

This stage changes the output form from one thickness vector to multiple spectral-equivalent candidate clusters. No new network was trained.

- Mean reported cluster count: {decision['mean_cluster_count']:.2f}.
- Mean layer uncertainty width: {decision['mean_uncertainty_width_nm']:.2f} nm.
- Maximum sample-layer uncertainty width: {decision['max_uncertainty_width_nm']:.2f} nm.
- All-layer 5-95% coverage fraction: {decision['all_layer_coverage_fraction']:.3f}.
- Oracle cluster represented fraction: {decision['oracle_cluster_represented_fraction']:.3f}.
- Mean spectrum-best single MAE, diagnostic only: {decision['mean_best_single_MAE_nm_diagnostic']:.3f} nm.
- Mean oracle MAE, diagnostic only: {decision['mean_oracle_MAE_nm_diagnostic']:.3f} nm.

Interpretation: under fixed layer structure and single normal-incidence reflectance, the honest output is a set of approximate equivalent solutions plus layer-wise uncertainty. Do not claim strict non-uniqueness; report weak identifiability and candidate ambiguity.
"""
    (Path(args.results_dir) / "stage29_multisolution_report.md").write_text(text, encoding="utf-8")


def run(args):
    root = Path(args.results_dir)
    root.mkdir(parents=True, exist_ok=True)
    atomic_json(root / "config.json", vars(args))
    (root / "failure_log.jsonl").touch(exist_ok=True)
    heartbeat(args, "loading")
    true = load_true(args)
    stage25_rows = load_stage25_all(args)
    heartbeat(args, "clustering", {"candidate_rows": len(stage25_rows)})
    cluster_rows, layer_rows, sample_rows, decision = summarize(args, stage25_rows, true)
    write_csv(root / "multisolution_clusters.csv", cluster_rows)
    write_csv(root / "layer_uncertainty_by_sample.csv", layer_rows)
    write_csv(root / "multisolution_sample_summary.csv", sample_rows)
    atomic_json(root / "stage29_multisolution_decision.json", decision)
    make_figures(args, sample_rows, layer_rows, cluster_rows)
    write_report(args, decision)
    heartbeat(args, "completed", decision)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--stage25-results", default="results/stage25_tfnn_multistart_v1")
    parser.add_argument("--candidate-pool", default="results/stage26_candidate_selection_v1/candidate_pool_scores.csv")
    parser.add_argument("--external-cache", default="results/stage24_cinn_multisolution_v1/cache/external_seed2341_n1000.npz")
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--top-candidates", type=int, default=9)
    parser.add_argument("--max-clusters", type=int, default=5)
    parser.add_argument("--cluster-l1-threshold", type=float, default=20.0)
    args = parser.parse_args()
    try:
        run(args)
    except Exception as exc:
        failure(args, exc)
        raise


if __name__ == "__main__":
    main()
