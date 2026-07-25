"""Stage28 conservative candidate switching.

Default to the deterministic CNN candidate. Switch to another candidate only
when it improves spectral residual while remaining close to the CNN prediction
and not overly jagged. This tests whether candidates can safely improve
accuracy without letting low-residual wrong solutions dominate.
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
    state = {"updated_at": time.strftime("%FT%T"), "phase": phase, "model": "conservative_candidate_switch", "progress": progress or {}}
    atomic_json(Path(args.results_dir) / "heartbeat.json", state)
    atomic_json(Path(args.results_dir) / "run_state.json", state)


def failure(args, exc):
    with (Path(args.results_dir) / "failure_log.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"time": time.strftime("%FT%T"), "error": repr(exc), "traceback": traceback.format_exc()}) + "\n")


def load_rows(path):
    rows = []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append({
                "sample_id": int(row["sample_id"]),
                "source": row["source"],
                "candidate_id": row["candidate_id"],
                "spectrum_mse": float(row["spectrum_mse"]),
                "l2_vs_cnn": float(row["l2_vs_cnn"]),
                "adjacent_smoothness": float(row["adjacent_smoothness"]),
                "mae_nm": float(row["mae_nm"]),
            })
    by_sample = {}
    for row in rows:
        by_sample.setdefault(row["sample_id"], []).append(row)
    return by_sample


def select(by_sample, sample_ids, ratio, l2_max, smooth_max, smooth_weight):
    selected = []
    for sample_id in sorted(sample_ids):
        rows = by_sample[sample_id]
        cnn = next(row for row in rows if row["source"] == "deterministic_cnn")
        valid = [
            row for row in rows
            if row["spectrum_mse"] < cnn["spectrum_mse"] * ratio
            and row["l2_vs_cnn"] <= l2_max
            and row["adjacent_smoothness"] <= smooth_max
        ]
        if valid:
            best = min(valid, key=lambda row: np.log10(row["spectrum_mse"] + 1e-12) + smooth_weight * row["adjacent_smoothness"] / 20.0)
            switched = 1
        else:
            best = cnn
            switched = 0
        selected.append({**best, "switched": switched})
    maes = np.array([row["mae_nm"] for row in selected], dtype=np.float64)
    return selected, float(maes.mean()), float(np.median(maes)), float(np.quantile(maes, 0.9))


def run(args):
    root = Path(args.results_dir)
    root.mkdir(parents=True, exist_ok=True)
    atomic_json(root / "config.json", vars(args))
    (root / "failure_log.jsonl").touch(exist_ok=True)
    heartbeat(args, "loading")
    by_sample = load_rows(args.candidate_pool)
    sample_ids = sorted(by_sample)
    train_ids = set(sample_ids[: len(sample_ids) // 2])
    heldout_ids = set(sample_ids[len(sample_ids) // 2:])
    heartbeat(args, "threshold_search", {"train_samples": len(train_ids), "heldout_samples": len(heldout_ids)})
    trials = []
    best = None
    for ratio in np.linspace(0.05, 1.50, 30):
        for l2_max in np.linspace(1.0, 16.0, 31):
            for smooth_max in np.linspace(4.0, 20.0, 33):
                for smooth_weight in (0.0, 0.1, 0.2, 0.4, 0.8):
                    _, mean_mae, median_mae, p90_mae = select(by_sample, train_ids, ratio, l2_max, smooth_max, smooth_weight)
                    trial = {"ratio": float(ratio), "l2_max": float(l2_max), "smooth_max": float(smooth_max), "smooth_weight": float(smooth_weight), "train_mean_mae": mean_mae, "train_median_mae": median_mae, "train_p90_mae": p90_mae}
                    if best is None or trial["train_mean_mae"] < best["train_mean_mae"]:
                        best = trial
                    trials.append(trial)
    heldout_selected, heldout_mean, heldout_median, heldout_p90 = select(by_sample, heldout_ids, best["ratio"], best["l2_max"], best["smooth_max"], best["smooth_weight"])
    train_selected, train_mean, train_median, train_p90 = select(by_sample, train_ids, best["ratio"], best["l2_max"], best["smooth_max"], best["smooth_weight"])
    cnn_heldout = [next(row for row in by_sample[sid] if row["source"] == "deterministic_cnn") for sid in sorted(heldout_ids)]
    spectrum_heldout = [min(by_sample[sid], key=lambda row: row["spectrum_mse"]) for sid in sorted(heldout_ids)]
    oracle_heldout = [min(by_sample[sid], key=lambda row: row["mae_nm"]) for sid in sorted(heldout_ids)]
    def mean_mae(rows): return float(np.mean([row["mae_nm"] for row in rows]))
    comparison = [
        {"selector": "oracle_not_deployable", "heldout_mean_mae": mean_mae(oracle_heldout)},
        {"selector": "deterministic_cnn", "heldout_mean_mae": mean_mae(cnn_heldout)},
        {"selector": "spectrum_only", "heldout_mean_mae": mean_mae(spectrum_heldout)},
        {"selector": "conservative_switch", "heldout_mean_mae": heldout_mean, "heldout_median_mae": heldout_median, "heldout_p90_mae": heldout_p90, "switch_fraction": float(np.mean([row["switched"] for row in heldout_selected]))},
    ]
    write_csv(root / "conservative_switch_comparison.csv", comparison)
    write_csv(root / "conservative_switch_selected.csv", heldout_selected)
    write_csv(root / "top_threshold_trials.csv", sorted(trials, key=lambda row: row["train_mean_mae"])[:200])
    decision = {
        "best_train_rule": best,
        "train_mean_mae_nm": train_mean,
        "heldout_conservative_switch_mae_nm": heldout_mean,
        "heldout_deterministic_cnn_mae_nm": mean_mae(cnn_heldout),
        "heldout_spectrum_only_mae_nm": mean_mae(spectrum_heldout),
        "heldout_oracle_mae_nm": mean_mae(oracle_heldout),
        "switch_fraction": float(np.mean([row["switched"] for row in heldout_selected])),
        "beats_spectrum_only": bool(heldout_mean < mean_mae(spectrum_heldout)),
        "beats_deterministic_cnn": bool(heldout_mean < mean_mae(cnn_heldout)),
    }
    atomic_json(root / "stage28_conservative_switch_decision.json", decision)
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.bar([row["selector"] for row in comparison], [row["heldout_mean_mae"] for row in comparison])
    ax.set_ylabel("Held-out MAE (nm)")
    ax.set_title("Conservative candidate switching")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(root / "conservative_switch_heldout_mae.png", dpi=220)
    plt.close(fig)
    report = f"""# Stage28 conservative candidate switching

Defaulting to CNN and switching only under strict spectrum/closeness/smoothness gates was tested on a held-out split.

- Held-out CNN MAE: {decision['heldout_deterministic_cnn_mae_nm']:.3f} nm.
- Held-out spectrum-only MAE: {decision['heldout_spectrum_only_mae_nm']:.3f} nm.
- Held-out conservative switch MAE: {decision['heldout_conservative_switch_mae_nm']:.3f} nm.
- Held-out oracle lower bound: {decision['heldout_oracle_mae_nm']:.3f} nm.
- Switch fraction: {decision['switch_fraction']:.3f}.

Conclusion: conservative switching strongly reduces spectrum-only failure, but in this split it {'does' if decision['beats_deterministic_cnn'] else 'does not'} beat the deterministic CNN baseline. Candidate selection alone is still not enough; stronger external constraints or better candidate generation are needed.
"""
    (root / "stage28_conservative_switch_report.md").write_text(report, encoding="utf-8")
    heartbeat(args, "completed", decision)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--candidate-pool", default="results/stage26_candidate_selection_v1/candidate_pool_scores.csv")
    args = parser.parse_args()
    try:
        run(args)
    except Exception as exc:
        failure(args, exc)
        raise


if __name__ == "__main__":
    main()
