"""Stage31: matched 6/10/20-layer direct-TMM identifiability trend.

All stacks are Air/(SiO2/TiO2)^N/Si at 1024 wavelengths.  This is a physics
diagnosis only; no neural network is trained and true thickness is diagnostic.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import stage8_random_multilayer_experiments as s8
from tmm_torch_differentiable import reflectance_normal_incidence_torch

COUNTS, LOW, HIGH, POINTS = (6, 10, 20), 10.0, 50.0, 1024


def write_csv(path, rows):
    rows = list(rows); keys = list(rows[0]) if rows else ["status"]
    for row in rows: keys.extend(k for k in row if k not in keys)
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys); writer.writeheader(); writer.writerows(rows)


def profile(material_dir, layers, device):
    args = argparse.Namespace(num_points=POINTS, wavelength_min=400.0, wavelength_max=900.0)
    wavelength = s8.make_wavelength(args, device)
    mats = ["SiO2" if i % 2 == 0 else "TiO2" for i in range(layers)]
    return wavelength, torch.stack(s8.load_n_list(mats, wavelength, material_dir, device))


def jacobian(thickness, p, device):
    wavelength, n = p; d = torch.as_tensor(thickness, device=device)
    def forward(v): return reflectance_normal_incidence_torch(wavelength, v[None], n)[0]
    try: return torch.func.jacfwd(forward)(d).detach().cpu().numpy()
    except Exception: return torch.autograd.functional.jacobian(forward, d, vectorize=True).detach().cpu().numpy()


def jacobian_metrics(j):
    s = np.linalg.svd(j, compute_uv=False); prob = s / (s.sum() + 1e-12); layers = j.shape[1]
    corr = np.nan_to_num(np.corrcoef(j, rowvar=False), nan=0.0); offdiag = corr[~np.eye(layers, dtype=bool)]
    return {"effective_rank": int((s > s[0] * 1e-6).sum()), "rank_fraction": float((s > s[0] * 1e-6).mean()),
            "entropy_rank": float(np.exp(-(prob * np.log(prob + 1e-12)).sum())), "entropy_rank_fraction": float(np.exp(-(prob * np.log(prob + 1e-12)).sum()) / layers),
            "condition_number": float(s[0] / max(s[-1], 1e-12)), "minimum_singular_value": float(s[-1]),
            "mean_abs_column_correlation": float(np.abs(offdiag).mean()), "mean_column_sensitivity": float(np.linalg.norm(j, axis=0).mean())}


def reflectance(d, p):
    return reflectance_normal_incidence_torch(p[0], d, p[1])


def multistart(p, true, device, initials, steps, rng):
    layers = true.shape[1]; rows = []
    for sample_id, target_np in enumerate(true):
        target = torch.as_tensor(target_np[None], device=device)
        with torch.no_grad(): observed = reflectance(target, p)
        starts = [np.full(layers, 30.0, np.float32)] + [rng.uniform(LOW, HIGH, layers).astype(np.float32) for _ in range(initials - 1)]
        initial = torch.as_tensor(np.stack(starts), device=device)
        q = ((initial - LOW) / (HIGH - LOW)).clamp(1e-5, 1 - 1e-5); u = torch.nn.Parameter(torch.logit(q))
        optimizer = torch.optim.Adam([u], lr=.15)
        for _ in range(steps):
            optimizer.zero_grad(); current = LOW + (HIGH - LOW) * torch.sigmoid(u)
            loss = ((reflectance(current, p) - observed) ** 2).mean(); loss.backward(); optimizer.step()
        final = (LOW + (HIGH - LOW) * torch.sigmoid(u)).detach().cpu().numpy()
        mse = ((reflectance(torch.as_tensor(final, device=device), p) - observed) ** 2).mean(1).detach().cpu().numpy()
        for init_id in range(initials):
            rows.append({"sample_id": sample_id, "initial_id": init_id, "final_spectrum_mse": float(mse[init_id]),
                         "final_thickness_mae_nm_diagnostic": float(np.abs(final[init_id] - target_np).mean()), "final_thickness": json.dumps(final[init_id].round(6).tolist())})
    return rows


def ambiguity(rows, layers):
    grouped = {}
    for row in rows: grouped.setdefault(row["sample_id"], []).append(row)
    pairs = 0; samples = 0; max_l1_per_layer = 0.0
    for values in grouped.values():
        present = False
        for i, a in enumerate(values):
            x = np.asarray(json.loads(a["final_thickness"]))
            for b in values[i + 1:]:
                y = np.asarray(json.loads(b["final_thickness"])); l1_per_layer = float(np.abs(x - y).mean()); max_l1_per_layer = max(max_l1_per_layer, l1_per_layer)
                if l1_per_layer > 1.0 and abs(a["final_spectrum_mse"] - b["final_spectrum_mse"]) < 1e-5: pairs += 1; present = True
        samples += int(present)
    return {"near_equivalent_pair_count": pairs, "samples_with_near_equivalent_solution": samples, "max_final_l1_per_layer_nm": max_l1_per_layer}


def figures(root, metrics, multi):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "svg.fonttype": "none", "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    layers = [r["layers"] for r in metrics]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.1))
    axes[0].plot(layers, [r["entropy_rank_fraction"] for r in metrics], "o-", color="#4C78A8"); axes[0].set(xlabel="Independent layers", ylabel="Entropy-rank / layers", title="Relative Jacobian information")
    axes[1].semilogy(layers, [r["condition_number"] for r in metrics], "o-", color="#F58518"); axes[1].set(xlabel="Independent layers", ylabel="Condition number", title="Local conditioning")
    axes[2].plot(layers, [r["mean_abs_column_correlation"] for r in metrics], "o-", color="#54A24B"); axes[2].set(xlabel="Independent layers", ylabel="Mean |column correlation|", title="Parameter coupling")
    for ax in axes: ax.set_xticks(layers)
    fig.tight_layout(); fig.savefig(root / "layer_count_jacobian_trend.png", dpi=250); fig.savefig(root / "layer_count_jacobian_trend.svg"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5.3, 3.7))
    for item in multi:
        xs = [r["final_spectrum_mse"] for r in item["rows"]]; ys = [r["final_thickness_mae_nm_diagnostic"] for r in item["rows"]]
        ax.scatter(xs, ys, s=18, alpha=.7, label=f"{item['layers']} layers")
    ax.set(xlabel="Final spectrum MSE", ylabel="Thickness MAE (nm; diagnostic)", title="Residual–thickness mismatch by layer count"); ax.legend()
    fig.tight_layout(); fig.savefig(root / "layer_count_multistart_outcomes.png", dpi=250); fig.savefig(root / "layer_count_multistart_outcomes.svg"); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--results-dir", required=True); parser.add_argument("--material-dir", required=True); parser.add_argument("--device", default="cuda")
    parser.add_argument("--jacobian-samples", type=int, default=8); parser.add_argument("--multistart-samples", type=int, default=10); parser.add_argument("--initials", type=int, default=6); parser.add_argument("--steps", type=int, default=80)
    args = parser.parse_args(); start = time.time(); root = Path(args.results_dir); root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu"); rng = np.random.default_rng(3131)
    (root / "run_state.json").write_text(json.dumps({"stage": "layer_count_identifiability", "status": "running", "device": str(device)}, indent=2), encoding="utf-8")
    metric_rows = []; all_multistart = []; trend_rows = []
    for layers in COUNTS:
        print(f"[stage31] {layers} layers: Jacobian", flush=True); p = profile(args.material_dir, layers, device); thickness = rng.uniform(LOW, HIGH, (max(args.jacobian_samples, args.multistart_samples), layers)).astype(np.float32)
        values = [jacobian_metrics(jacobian(thickness[i], p, device)) for i in range(args.jacobian_samples)]
        metric = {"layers": layers, "jacobian_samples": args.jacobian_samples, **{key: float(np.mean([v[key] for v in values])) for key in values[0]}}; metric_rows.append(metric)
        print(f"[stage31] {layers} layers: multi-start TMM", flush=True); rows = multistart(p, thickness[:args.multistart_samples], device, args.initials, args.steps, rng)
        for row in rows: row["layers"] = layers
        all_multistart.extend(rows); summary = ambiguity(rows, layers)
        trend_rows.append({"layers": layers, "mean_final_spectrum_mse": float(np.mean([r["final_spectrum_mse"] for r in rows])), "mean_final_thickness_mae_nm_diagnostic": float(np.mean([r["final_thickness_mae_nm_diagnostic"] for r in rows])), **summary})
    write_csv(root / "jacobian_layer_count_analysis.csv", metric_rows); write_csv(root / "multistart_layer_count_results.csv", all_multistart); write_csv(root / "layer_count_multistart_summary.csv", trend_rows)
    figures(root, metric_rows, [{"layers": n, "rows": [r for r in all_multistart if r["layers"] == n]} for n in COUNTS])
    condition_monotonic = all(metric_rows[i + 1]["condition_number"] > metric_rows[i]["condition_number"] for i in range(len(metric_rows) - 1))
    rank_monotonic = all(metric_rows[i + 1]["entropy_rank_fraction"] < metric_rows[i]["entropy_rank_fraction"] for i in range(len(metric_rows) - 1))
    report = f"""# Stage31 layer-count identifiability trend

Direct differentiable TMM compared Air/(SiO2/TiO2)^N/Si stacks with 6, 10 and 20 independent thickness parameters, at the same 1024-point wavelength grid and 10–50 nm range. No neural network was trained. Each local Jacobian statistic averages {args.jacobian_samples} random samples; multistart optimization uses {args.multistart_samples} targets × {args.initials} initializations × {args.steps} steps per layer count.

- Condition number increases monotonically with layer count: **{condition_monotonic}**.
- Relative entropy effective rank decreases monotonically: **{rank_monotonic}**.
- Multistart outcomes are diagnostic only: low spectrum residual is not evidence of a unique true thickness.

The source tables report all values and the figures show both local Jacobian trends and residual–thickness mismatch. The result supports a weak-identifiability trend only if the two monotonic checks and the numeric table agree; it does not prove strict global non-uniqueness.

Runtime: {(time.time() - start) / 60:.2f} minutes.
"""
    (root / "stage31_layer_count_report.md").write_text(report, encoding="utf-8")
    decision = {"condition_number_monotonic_increase": condition_monotonic, "relative_entropy_rank_monotonic_decrease": rank_monotonic, "next_step": "integrate Stage23B–31 evidence into a bounded final report"}
    (root / "stage31_decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    (root / "run_state.json").write_text(json.dumps({"stage": "layer_count_identifiability", "status": "complete", "runtime_minutes": (time.time() - start) / 60}, indent=2), encoding="utf-8")
    print(report)


if __name__ == "__main__": main()
