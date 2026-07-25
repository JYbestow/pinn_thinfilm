"""Stage33: empirical ambiguity audit for one-spectrum 20-layer inversion."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import stage33_37_common as c


def nearest_library_candidates(test_r, lib_r, lib_d, k):
    dist = ((test_r[:, None, :] - lib_r[None, :, :]) ** 2).mean(axis=2)
    idx = np.argsort(dist, axis=1)[:, :k]
    return lib_d[idx], np.take_along_axis(dist, idx, axis=1)


def load_tfnn_candidates(root, limit):
    path = Path("results/stage25_tfnn_multistart_v1/tfnn_all_results.csv")
    rows = c.read_csv(path)
    if not rows:
        return {}
    out = {}
    for row in rows:
        sid = int(float(row.get("sample_id", -1)))
        if sid < 0 or sid >= limit:
            continue
        text = row.get("final_thickness", "")
        try:
            values = np.asarray(json.loads(text), dtype=np.float32)
        except Exception:
            continue
        if values.shape == (c.LAYERS,):
            out.setdefault(sid, []).append(values)
    return out


def cluster_candidates(cands, eps=0.13):
    z = (cands - c.LOW) / (c.HIGH - c.LOW)
    n = len(z)
    labels = -np.ones(n, dtype=int)
    cluster = 0
    for i in range(n):
        if labels[i] >= 0:
            continue
        close = np.linalg.norm(z - z[i], axis=1) <= eps
        labels[close] = cluster
        cluster += 1
    return labels


def medoid(points):
    if len(points) == 1:
        return points[0]
    dist = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    return points[int(np.argmin(dist.sum(axis=1)))]


def make_figures(root, sample_rows, per_layer_rows, candidate_examples):
    c.configure_matplotlib()
    labels = ["cnn", "oracle", "posterior median", "cluster medoid"]
    vals = [
        np.mean([r["stage13cnn_mae_nm"] for r in sample_rows]),
        np.mean([r["oracle_mae_nm"] for r in sample_rows]),
        np.mean([r["posterior_median_mae_nm"] for r in sample_rows]),
        np.mean([r["densest_cluster_medoid_mae_nm"] for r in sample_rows]),
    ]
    fig, ax = plt.subplots(figsize=(3.7, 2.4))
    ax.bar(labels, vals, color=["0.45", "#7aa6c2", "#a6c27a", "#c2a67a"])
    ax.set_ylabel("Thickness MAE (nm)")
    ax.tick_params(axis="x", rotation=25)
    c.save_png(fig, root / "cnn_vs_oracle_vs_posterior.png")

    fig, ax = plt.subplots(figsize=(3.2, 2.2))
    ax.hist([r["cluster_count"] for r in sample_rows], bins=np.arange(1, max(r["cluster_count"] for r in sample_rows) + 3) - 0.5, color="#7aa6c2")
    ax.set_xlabel("Candidate cluster count")
    ax.set_ylabel("Samples")
    c.save_png(fig, root / "cluster_count_histogram.png")

    fig, ax = plt.subplots(figsize=(4.0, 2.4))
    ax.bar([r["layer"] for r in per_layer_rows], [r["candidate_std_nm"] for r in per_layer_rows], color="#7aa6c2")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Candidate std (nm)")
    c.save_png(fig, root / "per_layer_candidate_std.png")

    fig, ax = plt.subplots(figsize=(3.2, 2.4))
    ax.scatter([r["min_spectrum_mse"] for r in sample_rows], [r["oracle_mae_nm"] for r in sample_rows], s=14, alpha=0.75)
    ax.set_xlabel("Minimum spectrum MSE")
    ax.set_ylabel("Oracle candidate MAE (nm)")
    c.save_png(fig, root / "spectrum_mse_vs_thickness_mae.png")

    fig, ax = plt.subplots(figsize=(3.2, 2.4))
    ax.scatter([r["condition_number"] for r in sample_rows], [r["mean_candidate_std_nm"] for r in sample_rows], s=14, alpha=0.75)
    ax.set_xscale("log")
    ax.set_xlabel("Jacobian condition number")
    ax.set_ylabel("Candidate spread (nm)")
    c.save_png(fig, root / "condition_number_vs_candidate_spread.png")

    fig, ax = plt.subplots(figsize=(3.2, 2.4))
    ax.scatter([r["relative_effective_rank"] for r in sample_rows], [r["posterior_median_mae_nm"] for r in sample_rows], s=14, alpha=0.75)
    ax.set_xlabel("Relative effective rank")
    ax.set_ylabel("Posterior median MAE (nm)")
    c.save_png(fig, root / "effective_rank_vs_mae.png")

    fig, axes = plt.subplots(len(candidate_examples), 2, figsize=(7.2, 1.9 * len(candidate_examples)))
    if len(candidate_examples) == 1:
        axes = np.asarray([axes])
    for row, (sid, true_d, cand_d, target_r, cand_r, smse, mae) in enumerate(candidate_examples):
        ax = axes[row, 0]
        x = np.linspace(c.WL_MIN, c.WL_MAX, target_r.shape[0])
        ax.plot(x, target_r, color="black", lw=1.0, label="target")
        for j in range(min(4, len(cand_r))):
            ax.plot(x, cand_r[j], lw=0.8, alpha=0.7, label=f"cand {j+1}")
        ax.set_ylabel(f"sample {sid}\nR")
        if row == 0:
            ax.legend(fontsize=6)
        ax = axes[row, 1]
        ax.plot(true_d, "k-o", ms=2, label="true")
        for j in range(min(4, len(cand_d))):
            ax.plot(cand_d[j], "-o", ms=2, alpha=0.65, label=f"MSE {smse[j]:.1e}, MAE {mae[j]:.1f}")
        ax.set_ylabel("d (nm)")
        ax.set_ylim(8, 52)
        if row == 0:
            ax.legend(fontsize=5)
    axes[-1, 0].set_xlabel("Wavelength (nm)")
    axes[-1, 1].set_xlabel("Layer")
    c.save_png(fig, root / "representative_multisolution_examples.png")


def main():
    p = c.base_parser("Stage33 single-spectrum ambiguity audit")
    p.set_defaults(results_dir="results/stage33_ambiguity_audit")
    p.add_argument("--test-samples", type=int, default=64)
    p.add_argument("--library-samples", type=int, default=4000)
    p.add_argument("--neighbor-k", type=int, default=64)
    p.add_argument("--jacobian-samples", type=int, default=24)
    args = p.parse_args()
    if args.smoke:
        args.results_dir = "results/stage33_ambiguity_audit_smoke"
        args.num_points = 128
        args.test_samples = 8
        args.library_samples = 240
        args.neighbor_k = 16
        args.jacobian_samples = 4
        args.sim_batch_size = 32
    root = Path(args.results_dir)
    root.mkdir(parents=True, exist_ok=True)
    c.write_json(root / "config.json", vars(args))
    c.heartbeat(root, "start")
    device = c.device_from_arg(args.device)
    c.set_seed(args.seed)

    _, test_r, true_d = c.make_dataset(args, "test", args.test_samples, 2341, device)
    _, lib_r, lib_d = c.make_dataset(args, "library", args.library_samples, 3301, device)
    nn_cands, nn_smse = nearest_library_candidates(test_r, lib_r, lib_d, args.neighbor_k)
    tfnn = load_tfnn_candidates(root, args.test_samples)

    sample_rows, cluster_rows = [], []
    per_layer_stack = []
    examples = []
    candidate_archive = {}
    all_cand_mae, all_cand_smse = [], []
    jac_rows = []
    for i in range(args.test_samples):
        cands = [x for x in nn_cands[i]]
        cands.extend(tfnn.get(i, []))
        cands.append(np.full(c.LAYERS, 30.0, dtype=np.float32))
        arr = np.asarray(cands, dtype=np.float32)
        arr = arr[((arr >= c.LOW) & (arr <= c.HIGH)).all(axis=1)]
        arr = np.unique(np.round(arr, 4), axis=0)
        cand_r = c.spectra_from_thickness(arr, args.material_dir, args.num_points, device, args.sim_batch_size)
        smse = ((cand_r - test_r[i][None, :]) ** 2).mean(axis=1)
        mae = c.thickness_mae(arr, true_d[i])
        labels = cluster_candidates(arr)
        counts = np.bincount(labels)
        densest = int(np.argmax(counts))
        dense_members = arr[labels == densest]
        dense_medoid = medoid(dense_members)
        mean_d = arr.mean(axis=0)
        median_d = np.median(arr, axis=0)
        per_layer_stack.append(arr)
        all_cand_mae.extend(mae.tolist())
        all_cand_smse.extend(smse.tolist())
        jmetrics = {}
        if i < args.jacobian_samples:
            j = c.finite_difference_jacobian(true_d[i], args.material_dir, args.num_points, device)
            jmetrics = c.jacobian_summary(j)
            jac_rows.append({"sample_id": i, **jmetrics})
        else:
            jmetrics = {k: np.nan for k in ["sigma_max", "sigma_min", "condition_number", "effective_rank", "relative_effective_rank"]}
        row = {
            "sample_id": i,
            "valid_candidate_count": len(arr),
            "cluster_count": int(len(counts)),
            "min_spectrum_mse": float(smse.min()),
            "oracle_mae_nm": float(mae.min()),
            "posterior_mean_mae_nm": float(c.thickness_mae(mean_d, true_d[i])),
            "posterior_median_mae_nm": float(c.thickness_mae(median_d, true_d[i])),
            "densest_cluster_medoid_mae_nm": float(c.thickness_mae(dense_medoid, true_d[i])),
            "stage13cnn_mae_nm": float(c.thickness_mae(np.full(c.LAYERS, 30.0), true_d[i])),
            "mean_candidate_std_nm": float(arr.std(axis=0).mean()),
            **jmetrics,
        }
        sample_rows.append(row)
        for lab in range(len(counts)):
            members = arr[labels == lab]
            diam = float(np.linalg.norm(((members - c.LOW) / 40.0)[:, None, :] - ((members - c.LOW) / 40.0)[None, :, :], axis=2).max()) if len(members) > 1 else 0.0
            cluster_rows.append({"sample_id": i, "cluster_id": lab, "cluster_size": int(len(members)), "diameter_norm": diam, "center_json": json.dumps(members.mean(axis=0).round(4).tolist())})
        order = np.argsort(smse)[: min(6, len(arr))]
        if i < 4:
            examples.append((i, true_d[i], arr[order], test_r[i], cand_r[order], smse[order], mae[order]))
        candidate_archive[f"sample_{i}_candidates"] = arr
        candidate_archive[f"sample_{i}_spectrum_mse"] = smse
        candidate_archive[f"sample_{i}_mae"] = mae

    per_rows = []
    concat = np.concatenate(per_layer_stack, axis=0)
    for layer in range(c.LAYERS):
        q25, q75 = np.quantile(concat[:, layer], [0.25, 0.75])
        per_rows.append({"layer": layer + 1, "material": "SiO2" if layer % 2 == 0 else "TiO2", "candidate_std_nm": float(concat[:, layer].std()), "candidate_iqr_nm": float(q75 - q25)})
    coverage_rows = []
    for threshold in [2, 4, 6, 8]:
        coverage_rows.append({"threshold_mae_nm": threshold, "coverage": float(np.mean([r["oracle_mae_nm"] < threshold for r in sample_rows]))})
    aggregate = [
        {"metric": "oracle_mae_nm", "mean": float(np.mean([r["oracle_mae_nm"] for r in sample_rows]))},
        {"metric": "posterior_median_mae_nm", "mean": float(np.mean([r["posterior_median_mae_nm"] for r in sample_rows]))},
        {"metric": "stage13_midpoint_proxy_mae_nm", "mean": float(np.mean([r["stage13cnn_mae_nm"] for r in sample_rows]))},
        {"metric": "empirical_lower_bound_proxy_note", "mean": "finite candidate pool only; not strict Bayes risk"},
    ]
    corr_rows = []
    keys = ["condition_number", "relative_effective_rank", "sigma_min"]
    targets = ["stage13cnn_mae_nm", "oracle_mae_nm", "cluster_count", "mean_candidate_std_nm", "posterior_median_mae_nm"]
    for a in keys:
        av = np.asarray([r[a] for r in sample_rows], dtype=float)
        mask = np.isfinite(av)
        for b in targets:
            bv = np.asarray([r[b] for r in sample_rows], dtype=float)
            ok = mask & np.isfinite(bv)
            corr = np.corrcoef(av[ok], bv[ok])[0, 1] if ok.sum() > 2 else np.nan
            corr_rows.append({"jacobian_metric": a, "ambiguity_metric": b, "pearson_corr": float(corr) if np.isfinite(corr) else ""})
    corr_rows.append({"jacobian_metric": "candidate_spectrum_mse", "ambiguity_metric": "candidate_thickness_mae", "pearson_corr": float(np.corrcoef(all_cand_smse, all_cand_mae)[0, 1])})

    c.write_csv(root / "sample_level_metrics.csv", sample_rows)
    c.write_csv(root / "aggregate_metrics.csv", aggregate)
    c.write_csv(root / "per_layer_uncertainty.csv", per_rows)
    c.write_csv(root / "cluster_summary.csv", cluster_rows)
    c.write_csv(root / "candidate_coverage.csv", coverage_rows)
    c.write_csv(root / "jacobian_ambiguity_correlations.csv", corr_rows)
    np.savez_compressed(root / "candidate_set_examples.npz", true=true_d, reflectance=test_r, **candidate_archive)
    make_figures(root, sample_rows, per_rows, examples)
    c.heartbeat(root, "completed", {"samples": args.test_samples})


if __name__ == "__main__":
    main()
