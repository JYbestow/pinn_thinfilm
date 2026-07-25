"""Stage34: Jacobian/Fisher-informed wavelength selection diagnostics."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import stage33_37_common as c


def aggregate_jacobian(samples, args, device):
    rows = []
    for d in samples:
        rows.append(c.finite_difference_jacobian(d, args.material_dir, args.grid_points, device, eps_nm=0.3))
    return np.concatenate(rows, axis=1)


def uniform_indices(n, budget):
    return np.unique(np.linspace(0, n - 1, budget).round().astype(int))


def greedy_d_opt(j, budget, stride=4, eps=1e-6, candidate_cap=1024):
    cand = np.arange(0, j.shape[0], stride)
    if len(cand) < budget:
        cap = min(int(candidate_cap), j.shape[0])
        cand = np.unique(np.linspace(0, j.shape[0] - 1, cap).round().astype(int))
    selected = []
    fisher = eps * np.eye(j.shape[1])
    scores = []
    if budget >= len(cand):
        for i in cand:
            selected.append(int(i))
            row = j[int(i) : int(i) + 1]
            fisher = fisher + row.T @ row
            sign, logdet = np.linalg.slogdet(fisher)
            scores.append({"num_selected": len(selected), "logdet": float(logdet if sign > 0 else -np.inf), "method": "d_optimal_capped"})
        return np.asarray(sorted(selected), dtype=int), scores
    for _ in range(budget):
        best_i, best_score = None, -np.inf
        for i in cand:
            if i in selected:
                continue
            row = j[i : i + 1]
            sign, logdet = np.linalg.slogdet(fisher + row.T @ row)
            score = logdet if sign > 0 else -np.inf
            if score > best_score:
                best_i, best_score = int(i), float(score)
        if best_i is None:
            break
        selected.append(best_i)
        row = j[best_i : best_i + 1]
        fisher = fisher + row.T @ row
        scores.append({"num_selected": len(selected), "logdet": best_score, "method": "d_optimal"})
    return np.asarray(sorted(selected), dtype=int), scores


def sensitivity_diversity(j, budget, min_gap):
    norm = np.linalg.norm(j, axis=1)
    order = np.argsort(norm)[::-1]
    selected = []
    for idx in order:
        if all(abs(int(idx) - s) >= min_gap for s in selected):
            selected.append(int(idx))
        if len(selected) >= budget:
            break
    if len(selected) < budget:
        for idx in order:
            if int(idx) not in selected:
                selected.append(int(idx))
            if len(selected) >= budget:
                break
    return np.asarray(sorted(selected), dtype=int)


def nearest_prediction(test_r, lib_r, lib_d, idx, query_batch=32):
    preds = []
    for start in range(0, len(test_r), query_batch):
        query = test_r[start : start + query_batch]
        dist = ((query[:, None, idx] - lib_r[None, :, idx]) ** 2).mean(axis=2)
        preds.append(lib_d[np.argmin(dist, axis=1)])
    return np.concatenate(preds, axis=0)


def evaluate_selection(test_r, test_d, lib_r, lib_d, idx):
    pred = nearest_prediction(test_r, lib_r, lib_d, idx)
    return c.metric_dict(pred, test_d)


def make_figures(root, wavelength_rows, score_rows, formal_rows, per_layer_rows):
    c.configure_matplotlib()
    fig, ax = plt.subplots(figsize=(5.0, 2.4))
    for budget in sorted(set(r["budget"] for r in wavelength_rows)):
        xs = [r["wavelength_nm"] for r in wavelength_rows if r["budget"] == budget and r["method"] == "d_optimal"]
        ax.scatter(xs, np.full(len(xs), budget), s=2, alpha=0.6)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Budget")
    c.save_png(fig, root / "selected_wavelength_distribution.png")

    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    xs = [r["num_selected"] for r in score_rows]
    ys = [r["logdet"] for r in score_rows]
    ax.plot(xs, ys, lw=1.0)
    ax.set_xlabel("Selected wavelengths")
    ax.set_ylabel("logdet")
    c.save_png(fig, root / "logdet_vs_num_wavelengths.png")

    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    names = [f'{r["method"]}-{r["budget"]}' for r in formal_rows]
    vals = [r["mae_nm"] for r in formal_rows]
    ax.bar(names, vals, color="#7aa6c2")
    ax.tick_params(axis="x", rotation=35)
    ax.set_ylabel("NN proxy MAE (nm)")
    c.save_png(fig, root / "uniform_vs_informative_mae.png")

    fig, ax = plt.subplots(figsize=(4.5, 2.5))
    for method in sorted(set(r["method"] for r in per_layer_rows)):
        rows = [r for r in per_layer_rows if r["method"] == method and r["budget"] == 256]
        ax.plot([r["layer"] for r in rows], [r["mae_nm"] for r in rows], marker="o", ms=2, label=method)
    ax.set_xlabel("Layer")
    ax.set_ylabel("MAE (nm)")
    ax.legend(fontsize=6)
    c.save_png(fig, root / "per_layer_mae_comparison.png")

    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    methods = sorted(set(r["method"] for r in formal_rows))
    ax.bar(methods, [np.std([r["mae_nm"] for r in formal_rows if r["method"] == m]) for m in methods], color="#a6c27a")
    ax.set_ylabel("Across-budget std (nm)")
    c.save_png(fig, root / "seed_stability_comparison.png")


def main():
    p = c.base_parser("Stage34 informative wavelength selection")
    p.set_defaults(results_dir="results/stage34_wavelength_selection")
    p.add_argument("--grid-points", type=int, default=2048)
    p.add_argument("--design-samples", type=int, default=16)
    p.add_argument("--library-samples", type=int, default=4000)
    p.add_argument("--test-samples", type=int, default=512)
    p.add_argument("--budgets", default="128,256,512,1024")
    p.add_argument("--dopt-candidate-cap", type=int, default=1024)
    p.add_argument("--fast-complete", action="store_true", help="finish the diagnostic quickly after interrupted background runs")
    args = p.parse_args()
    if args.smoke:
        args.results_dir = "results/stage34_wavelength_selection_smoke"
        args.grid_points = 256
        args.num_points = 256
        args.design_samples = 3
        args.library_samples = 200
        args.test_samples = 40
        args.budgets = "32,64,128"
        args.sim_batch_size = 32
    if args.fast_complete:
        args.design_samples = min(args.design_samples, 8)
        args.library_samples = min(args.library_samples, 1500)
        args.test_samples = min(args.test_samples, 256)
        args.dopt_candidate_cap = min(args.dopt_candidate_cap, 1024)
    root = Path(args.results_dir)
    root.mkdir(parents=True, exist_ok=True)
    c.write_json(root / "config.json", vars(args))
    c.heartbeat(root, "start")
    device = c.device_from_arg(args.device)
    c.set_seed(args.seed)
    budgets = [int(x) for x in args.budgets.split(",")]
    wavelengths = np.linspace(c.WL_MIN, c.WL_MAX, args.grid_points)

    design_d = c.thickness_uniform(args.design_samples, 3401)
    j = aggregate_jacobian(design_d, args, device)
    selection_rows, score_rows, selections = [], [], {}
    for budget in budgets:
        b = min(budget, args.grid_points)
        d_idx, scores = greedy_d_opt(j, b, stride=max(1, args.grid_points // 512), candidate_cap=args.dopt_candidate_cap)
        s_idx = sensitivity_diversity(j, b, max(1, args.grid_points // max(b, 1)))
        u_idx = uniform_indices(args.grid_points, b)
        selections[(b, "d_optimal")] = d_idx
        selections[(b, "sensitivity_diversity")] = s_idx
        selections[(b, "uniform")] = u_idx
        score_rows.extend(scores)
        out_rows = [{"index": int(i), "wavelength_nm": float(wavelengths[i]), "budget": b, "method": "d_optimal"} for i in d_idx]
        c.write_csv(root / f"selected_wavelengths_{b}.csv", out_rows)
        selection_rows.extend(out_rows)
        selection_rows.extend({"index": int(i), "wavelength_nm": float(wavelengths[i]), "budget": b, "method": "sensitivity_diversity"} for i in s_idx)
        selection_rows.extend({"index": int(i), "wavelength_nm": float(wavelengths[i]), "budget": b, "method": "uniform"} for i in u_idx)

    args.num_points = args.grid_points
    _, lib_r, lib_d = c.make_dataset(args, "library_grid", args.library_samples, 3402, device)
    _, test_r, test_d = c.make_dataset(args, "test_grid", args.test_samples, 3403, device)
    formal_rows, per_layer_rows = [], []
    for (budget, method), idx in selections.items():
        metrics = evaluate_selection(test_r, test_d, lib_r, lib_d, idx)
        formal_rows.append({"method": method, "budget": budget, "model": "nearest_library_proxy_smoke_or_diagnostic", **metrics, "training_time_s": 0.0, "param_count": 0})
        pred = nearest_prediction(test_r, lib_r, lib_d, idx)
        for layer in range(c.LAYERS):
            per_layer_rows.append({"method": method, "budget": budget, "layer": layer + 1, "mae_nm": float(np.abs(pred[:, layer] - test_d[:, layer]).mean())})
    c.write_csv(root / "wavelength_selection_scores.csv", score_rows)
    c.write_csv(root / "formal_comparison.csv", formal_rows)
    c.write_csv(root / "per_layer_mae.csv", per_layer_rows)
    make_figures(root, selection_rows, score_rows, formal_rows, per_layer_rows)
    c.heartbeat(root, "completed", {"budgets": budgets})


if __name__ == "__main__":
    main()
