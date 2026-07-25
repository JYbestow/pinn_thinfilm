"""Stage27 selector calibration on Stage26 candidate pool.

This stage trains no neural network. It calibrates a non-negative linear
candidate selector on half of the external samples and evaluates it on the
held-out half, using only observable candidate scores at selection time.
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


FEATURES = [
    "spectrum_mse",
    "d1_mse",
    "d2_mse",
    "total_vs_cnn",
    "l2_vs_cnn",
    "l2_vs_cinn_mean",
    "pair_period_std",
    "adjacent_smoothness",
]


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
        "model": "selector_calibration",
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


def load_rows(path):
    rows = []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            item = {
                "sample_id": int(row["sample_id"]),
                "source": row["source"],
                "candidate_id": row["candidate_id"],
                "mae_nm": float(row["mae_nm"]),
            }
            for feature in FEATURES:
                item[feature] = float(row[feature])
            rows.append(item)
    return rows


def add_normalized_features(rows):
    by_sample = {}
    for row in rows:
        by_sample.setdefault(row["sample_id"], []).append(row)
    for sample_rows in by_sample.values():
        for feature in FEATURES:
            values = np.array([row[feature] for row in sample_rows], dtype=np.float64)
            if "mse" in feature:
                values = np.log10(values + 1e-12)
            scale = values.std()
            if scale < 1e-12:
                scale = 1.0
            norm = (values - values.mean()) / scale
            for row, value in zip(sample_rows, norm):
                row["z_" + feature] = float(value)


def split_samples(rows):
    sample_ids = sorted({row["sample_id"] for row in rows})
    mid = len(sample_ids) // 2
    return set(sample_ids[:mid]), set(sample_ids[mid:])


def select_with_weights(sample_rows, weights):
    scores = []
    for row in sample_rows:
        score = 0.0
        for feature, weight in zip(FEATURES, weights):
            score += weight * row["z_" + feature]
        scores.append(score)
    return sample_rows[int(np.argmin(scores))]


def evaluate(rows, sample_ids, weights):
    by_sample = {}
    for row in rows:
        if row["sample_id"] in sample_ids:
            by_sample.setdefault(row["sample_id"], []).append(row)
    selected = []
    for sample_id, sample_rows in sorted(by_sample.items()):
        selected.append(select_with_weights(sample_rows, weights))
    maes = np.array([row["mae_nm"] for row in selected], dtype=np.float64)
    return {
        "mean_mae": float(maes.mean()),
        "median_mae": float(np.median(maes)),
        "p90_mae": float(np.quantile(maes, 0.9)),
        "selected": selected,
    }


def random_search(args, rows, train_ids):
    rng = np.random.default_rng(args.seed)
    candidates = []
    fixed = {
        "spectrum_only": np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float64),
        "cnn_anchor_hand": np.array([1, 0.5, 0.25, 0, 0.45, 0, 0, 0], dtype=np.float64),
        "all_constraints_hand": np.array([1, 0.5, 0.25, 0.25, 0.25, 0.15, 0, 0.10], dtype=np.float64),
    }
    for name, weights in fixed.items():
        score = evaluate(rows, train_ids, weights)
        candidates.append({"name": name, "weights": weights, "train_mean_mae": score["mean_mae"]})
    for idx in range(args.trials):
        weights = rng.gamma(shape=0.8, scale=1.0, size=len(FEATURES))
        if rng.random() < 0.35:
            mask = rng.random(len(FEATURES)) < 0.45
            weights = weights * mask
        if weights.sum() < 1e-12:
            weights[0] = 1.0
        weights = weights / weights.sum()
        score = evaluate(rows, train_ids, weights)
        candidates.append({"name": f"random_{idx}", "weights": weights, "train_mean_mae": score["mean_mae"]})
    return min(candidates, key=lambda item: item["train_mean_mae"]), candidates


def summarize_baselines(rows, sample_ids):
    weights = {
        "spectrum_only": np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float64),
        "cnn_anchor_hand": np.array([1, 0.5, 0.25, 0, 0.45, 0, 0, 0], dtype=np.float64),
        "all_constraints_hand": np.array([1, 0.5, 0.25, 0.25, 0.25, 0.15, 0, 0.10], dtype=np.float64),
    }
    output = []
    for name, weight in weights.items():
        result = evaluate(rows, sample_ids, weight)
        output.append({"selector": name, **{k: result[k] for k in ("mean_mae", "median_mae", "p90_mae")}})
    by_sample = {}
    for row in rows:
        if row["sample_id"] in sample_ids:
            by_sample.setdefault(row["sample_id"], []).append(row)
    oracle = []
    for sample_rows in by_sample.values():
        oracle.append(min(sample_rows, key=lambda row: row["mae_nm"]))
    maes = np.array([row["mae_nm"] for row in oracle], dtype=np.float64)
    output.append({"selector": "oracle_not_deployable", "mean_mae": float(maes.mean()), "median_mae": float(np.median(maes)), "p90_mae": float(np.quantile(maes, 0.9))})
    return output


def make_figures(args, rows):
    root = Path(args.results_dir)
    plt.style.use("seaborn-v0_8-whitegrid")
    labels = [row["selector"] for row in rows]
    means = [row["heldout_mean_mae"] for row in rows]
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    ax.bar(range(len(labels)), means)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylabel("Held-out selected MAE (nm)")
    ax.set_title("Selector calibration held-out test")
    fig.tight_layout()
    fig.savefig(root / "heldout_selector_mae.png", dpi=220)
    plt.close(fig)


def write_report(args, decision):
    text = f"""# Stage27 selector calibration

No neural network was trained. A non-negative linear selector was calibrated on the first half of Stage26 external samples and tested on the held-out half.

- Held-out spectrum-only MAE: {decision['heldout_spectrum_only_mae_nm']:.3f} nm.
- Held-out calibrated selector MAE: {decision['heldout_calibrated_mae_nm']:.3f} nm.
- Improvement vs spectrum-only: {decision['improvement_vs_spectrum_only_nm']:.3f} nm.
- Held-out oracle lower bound: {decision['heldout_oracle_mae_nm']:.3f} nm.
- Remaining gap to oracle: {decision['remaining_gap_to_oracle_nm']:.3f} nm.

Interpretation: if the calibrated selector improves held-out MAE, the next useful direction is a better candidate-selection/constraint layer. If not, the available observable scores are insufficient and new physical information is needed.
"""
    (Path(args.results_dir) / "stage27_selector_calibration_report.md").write_text(text, encoding="utf-8")


def run(args):
    root = Path(args.results_dir)
    root.mkdir(parents=True, exist_ok=True)
    atomic_json(root / "config.json", vars(args))
    (root / "failure_log.jsonl").touch(exist_ok=True)
    heartbeat(args, "loading_candidate_pool")
    rows = load_rows(args.candidate_pool)
    add_normalized_features(rows)
    train_ids, heldout_ids = split_samples(rows)
    heartbeat(args, "calibrating", {"train_samples": len(train_ids), "heldout_samples": len(heldout_ids), "trials": args.trials})
    best, all_trials = random_search(args, rows, train_ids)
    heldout = evaluate(rows, heldout_ids, best["weights"])
    baseline = summarize_baselines(rows, heldout_ids)
    out_rows = []
    for row in baseline:
        out_rows.append({
            "selector": row["selector"],
            "heldout_mean_mae": row["mean_mae"],
            "heldout_median_mae": row["median_mae"],
            "heldout_p90_mae": row["p90_mae"],
        })
    out_rows.append({
        "selector": "calibrated_linear",
        "heldout_mean_mae": heldout["mean_mae"],
        "heldout_median_mae": heldout["median_mae"],
        "heldout_p90_mae": heldout["p90_mae"],
    })
    write_csv(root / "heldout_selector_comparison.csv", out_rows)
    write_csv(root / "calibrated_weights.csv", [{"feature": feature, "weight": float(weight)} for feature, weight in zip(FEATURES, best["weights"])])
    trial_rows = sorted(all_trials, key=lambda item: item["train_mean_mae"])[: min(200, len(all_trials))]
    write_csv(root / "top_calibration_trials.csv", [{"name": item["name"], "train_mean_mae": item["train_mean_mae"], "weights": json.dumps([float(x) for x in item["weights"]])} for item in trial_rows])
    spectrum = next(row for row in out_rows if row["selector"] == "spectrum_only")
    oracle = next(row for row in out_rows if row["selector"] == "oracle_not_deployable")
    decision = {
        "train_samples": len(train_ids),
        "heldout_samples": len(heldout_ids),
        "trials": args.trials,
        "best_train_selector": best["name"],
        "train_mean_mae_nm": best["train_mean_mae"],
        "heldout_spectrum_only_mae_nm": spectrum["heldout_mean_mae"],
        "heldout_calibrated_mae_nm": heldout["mean_mae"],
        "heldout_oracle_mae_nm": oracle["heldout_mean_mae"],
        "improvement_vs_spectrum_only_nm": spectrum["heldout_mean_mae"] - heldout["mean_mae"],
        "remaining_gap_to_oracle_nm": heldout["mean_mae"] - oracle["heldout_mean_mae"],
    }
    atomic_json(root / "stage27_selector_calibration_decision.json", decision)
    make_figures(args, out_rows)
    write_report(args, decision)
    heartbeat(args, "completed", decision)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--candidate-pool", default="results/stage26_candidate_selection_v1/candidate_pool_scores.csv")
    parser.add_argument("--trials", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    try:
        run(args)
    except Exception as exc:
        failure(args, exc)
        raise


if __name__ == "__main__":
    main()
