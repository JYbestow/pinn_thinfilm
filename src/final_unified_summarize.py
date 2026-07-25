"""Aggregate blinded unified-v2 metrics after final_unified_evaluate.py."""
from __future__ import annotations

import csv, json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    config = json.loads((ROOT / "configs/final_unified_40_160_v2.yaml").read_text(encoding="utf-8")); root = ROOT / config["results_dir"]
    rows = list(csv.DictReader((root / "tables" / "09_external_validation.csv").open(encoding="utf-8")))
    grouped = defaultdict(list)
    for row in rows: grouped[(row["model"], row["split"], row["sigma_R"])].append(row)
    with np.load(root / "data" / f"test_seed{config['seeds']['test']}_p{config['num_points']}.npz") as z:
        midpoint_mae = float(np.abs(z["d"] - 100.0).mean())
    out = []
    for (model, split, sigma), group in sorted(grouped.items()):
        mae = np.array([float(r["mae_nm"]) for r in group])
        out.append({"model": model, "split": split, "sigma_R": float(sigma), "n_seeds": len(group),
                    "mae_nm_mean": float(mae.mean()), "mae_nm_std": float(mae.std(ddof=0)),
                    "rmse_nm_mean": float(np.mean([float(r["rmse_nm"]) for r in group])),
                    "p50_abs_error_nm_mean": float(np.mean([float(r["p50_abs_error_nm"]) for r in group])),
                    "std_ratio_mean": float(np.mean([float(r["std_ratio"]) for r in group])),
                    "pearson_mean": float(np.mean([float(r["pearson"]) for r in group])),
                    "spectrum_mse_mean": float(np.mean([float(r["spectrum_mse"]) for r in group])),
                    "relative_improvement_over_midpoint": float(1 - mae.mean() / midpoint_mae)})
    path = root / "tables" / "06_main_aggregate.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=out[0]); writer.writeheader(); writer.writerows(out)
    with (root / "tables" / "07_midpoint_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["baseline", "split", "mae_nm"]); writer.writeheader()
        for split in ("test", "external_A", "external_B", "external_C"):
            with np.load(root / "data" / f"{split}_seed{config['seeds'][split]}_p{config['num_points']}.npz") as z:
                writer.writerow({"baseline": "midpoint_100_nm", "split": split, "mae_nm": float(np.abs(z["d"] - 100.0).mean())})


if __name__ == "__main__": main()
