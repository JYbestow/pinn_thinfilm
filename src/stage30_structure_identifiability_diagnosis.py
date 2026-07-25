"""Stage30: fixed-structure identifiability diagnosis without neural-network training.

Only the supplied SiO2 and TiO2 optical constants are used.  The four 20-layer
stacks therefore test binary ordering (periodic, supercell, defect, aperiodic),
not an unsupported claim about unavailable third/fourth materials.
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

LAYERS, LOW, HIGH, POINTS = 20, 10.0, 50.0, 1024
STRUCTURES = {
    "period2_AB": ["SiO2", "TiO2"] * 10,
    "period4_AABB": ["SiO2", "SiO2", "TiO2", "TiO2"] * 5,
    "period2_single_defect": ["SiO2", "TiO2"] * 5 + ["TiO2", "SiO2"] + ["SiO2", "TiO2"] * 4,
    "balanced_aperiodic": ["SiO2", "TiO2", "TiO2", "SiO2", "TiO2", "SiO2", "SiO2", "TiO2", "SiO2", "TiO2",
                           "TiO2", "SiO2", "TiO2", "SiO2", "SiO2", "TiO2", "TiO2", "SiO2", "TiO2", "SiO2"],
}


def write_csv(path, rows):
    rows = list(rows)
    keys = list(rows[0]) if rows else ["status"]
    for row in rows:
        keys.extend(k for k in row if k not in keys)
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader(); writer.writerows(rows)


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2), encoding="utf-8")


def profiles(material_dir, materials, device):
    args = argparse.Namespace(num_points=POINTS, wavelength_min=400.0, wavelength_max=900.0)
    wavelength = s8.make_wavelength(args, device)
    n_layers = s8.load_n_list(materials, wavelength, material_dir, device)
    return wavelength, torch.stack(n_layers)


def reflectance(thickness, profile, device, batch=32):
    wavelength, n_layers = profile
    chunks = []
    for start in range(0, len(thickness), batch):
        with torch.no_grad():
            chunks.append(reflectance_normal_incidence_torch(wavelength, torch.as_tensor(thickness[start:start + batch], device=device), n_layers).cpu().numpy())
    return np.concatenate(chunks)


def jacobian(thickness, profile, device):
    wavelength, n_layers = profile
    d = torch.as_tensor(thickness, device=device)
    def forward(v):
        return reflectance_normal_incidence_torch(wavelength, v[None], n_layers)[0]
    try:
        return torch.func.jacfwd(forward)(d).detach().cpu().numpy()
    except Exception:
        return torch.autograd.functional.jacobian(forward, d, vectorize=True).detach().cpu().numpy()


def rank_metrics(j):
    singular = np.linalg.svd(j, compute_uv=False)
    probability = singular / (singular.sum() + 1e-12)
    corr = np.nan_to_num(np.corrcoef(j, rowvar=False), nan=0.0)
    offdiag = corr[~np.eye(LAYERS, dtype=bool)]
    return singular, {
        "effective_rank": int((singular > singular[0] * 1e-6).sum()),
        "entropy_rank": float(np.exp(-(probability * np.log(probability + 1e-12)).sum())),
        "condition_number": float(singular[0] / max(singular[-1], 1e-12)),
        "minimum_singular_value": float(singular[-1]),
        "mean_abs_column_correlation": float(np.abs(offdiag).mean()),
        "mean_column_sensitivity": float(np.linalg.norm(j, axis=0).mean()),
    }, corr


def near_collisions(thickness, spectra):
    # Nearest neighbours in a fixed 64-point spectral sketch are then checked
    # with the complete 1024-point spectrum.
    feature = spectra[:, np.linspace(0, POINTS - 1, 64, dtype=int)]
    try:
        from sklearn.neighbors import NearestNeighbors
        index = NearestNeighbors(n_neighbors=6).fit(feature).kneighbors(return_distance=False)[:, 1:]
        pairs = np.unique(np.sort(np.column_stack((np.repeat(np.arange(len(index)), 5), index.ravel())), axis=1), axis=0)
    except Exception:
        pairs = np.column_stack((np.arange(len(thickness) - 1), np.arange(1, len(thickness))))
    mse = ((spectra[pairs[:, 0]] - spectra[pairs[:, 1]]) ** 2).mean(1)
    l2 = np.linalg.norm(thickness[pairs[:, 0]] - thickness[pairs[:, 1]], axis=1)
    collision = (mse < 1e-4) & (l2 > 20.0)
    return {"pairs_examined": int(len(pairs)), "near_collision_count": int(collision.sum()), "near_collision_rate": float(collision.mean()),
            "median_neighbour_spectrum_mse": float(np.median(mse)), "median_neighbour_thickness_l2_nm": float(np.median(l2))}


def to_u(thickness):
    q = ((thickness - LOW) / (HIGH - LOW)).clamp(1e-5, 1 - 1e-5)
    return torch.logit(q)


def from_u(u):
    return LOW + (HIGH - LOW) * torch.sigmoid(u)


def multistart(profile, true, device, steps, initials, rng):
    wavelength, n_layers = profile
    rows = []
    for sample_id, target in enumerate(true):
        target_t = torch.as_tensor(target[None], device=device)
        with torch.no_grad():
            observed = reflectance_normal_incidence_torch(wavelength, target_t, n_layers)
        starts = [np.full(LAYERS, (LOW + HIGH) / 2, np.float32)]
        starts += [rng.uniform(LOW, HIGH, LAYERS).astype(np.float32) for _ in range(initials - 1)]
        initial = torch.as_tensor(np.stack(starts), device=device)
        u = torch.nn.Parameter(to_u(initial))
        optimizer = torch.optim.Adam([u], lr=0.15)
        initial_mse = ((reflectance_normal_incidence_torch(wavelength, from_u(u), n_layers) - observed) ** 2).mean(1).detach().cpu().numpy()
        for _ in range(steps):
            optimizer.zero_grad()
            loss = ((reflectance_normal_incidence_torch(wavelength, from_u(u), n_layers) - observed) ** 2).mean()
            loss.backward(); optimizer.step()
        final = from_u(u).detach().cpu().numpy()
        final_mse = ((reflectance_normal_incidence_torch(wavelength, torch.as_tensor(final, device=device), n_layers) - observed) ** 2).mean(1).detach().cpu().numpy()
        for init_id in range(initials):
            rows.append({"sample_id": sample_id, "initial_type": "midpoint" if init_id == 0 else "random", "initial_id": init_id,
                         "initial_spectrum_mse": float(initial_mse[init_id]), "final_spectrum_mse": float(final_mse[init_id]),
                         "final_thickness_mae_nm_diagnostic": float(np.abs(final[init_id] - target).mean()), "final_thickness": json.dumps(final[init_id].round(6).tolist())})
    return rows


def solution_summary(rows):
    by_sample = {}
    for row in rows: by_sample.setdefault(row["sample_id"], []).append(row)
    distinct_pairs = 0; max_l1 = 0.0; samples_with_pair = 0
    for sample_rows in by_sample.values():
        found = False
        for i in range(len(sample_rows)):
            a = np.asarray(json.loads(sample_rows[i]["final_thickness"]))
            for j in range(i + 1, len(sample_rows)):
                b = np.asarray(json.loads(sample_rows[j]["final_thickness"]))
                l1 = float(np.abs(a - b).sum()); max_l1 = max(max_l1, l1)
                if l1 > 20 and abs(sample_rows[i]["final_spectrum_mse"] - sample_rows[j]["final_spectrum_mse"]) < 1e-5:
                    distinct_pairs += 1; found = True
        samples_with_pair += int(found)
    return {"near_equivalent_distinct_pair_count": distinct_pairs, "samples_with_near_equivalent_solution": samples_with_pair,
            "max_same_sample_final_thickness_l1_nm": max_l1}


def make_figures(root, rank_rows, collision_rows, solution_rows):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "svg.fonttype": "none", "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    names = [r["structure"] for r in rank_rows]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.1))
    axes[0].bar(names, [r["entropy_rank"] for r in rank_rows], color="#4C78A8"); axes[0].set(ylabel="Entropy effective rank", title="Jacobian information")
    axes[1].bar(names, [r["condition_number"] for r in rank_rows], color="#F58518"); axes[1].set(yscale="log", ylabel="Condition number", title="Jacobian conditioning")
    axes[2].bar(names, [r["near_collision_rate"] for r in collision_rows], color="#54A24B"); axes[2].set(ylabel="Near-collision rate", title="Approximate spectral collisions")
    for ax in axes: ax.tick_params(axis="x", rotation=28)
    fig.tight_layout(); fig.savefig(root / "structure_identifiability_overview.png", dpi=250); fig.savefig(root / "structure_identifiability_overview.svg"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5.4, 3.7))
    for structure in STRUCTURES:
        values = [r for r in solution_rows if r["structure"] == structure]
        ax.scatter([r["final_spectrum_mse"] for r in values], [r["final_thickness_mae_nm_diagnostic"] for r in values], s=18, alpha=.7, label=structure)
    ax.set(xlabel="Final spectrum MSE", ylabel="Thickness MAE (nm; diagnostic)", title="Low residual is not necessarily unique")
    ax.legend(fontsize=6); fig.tight_layout(); fig.savefig(root / "multistart_residual_vs_thickness_error.png", dpi=250); fig.savefig(root / "multistart_residual_vs_thickness_error.svg"); plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True); parser.add_argument("--material-dir", required=True); parser.add_argument("--device", default="cuda")
    parser.add_argument("--samples", type=int, default=1200); parser.add_argument("--jacobian-samples", type=int, default=6)
    parser.add_argument("--multistart-samples", type=int, default=8); parser.add_argument("--initials", type=int, default=6); parser.add_argument("--steps", type=int, default=80)
    args = parser.parse_args(); started = time.time(); root = Path(args.results_dir); root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu"); rng = np.random.default_rng(3030)
    save_json(root / "run_state.json", {"stage": "structure_identifiability", "status": "running", "device": str(device)})
    profiles_by_structure = {name: profiles(args.material_dir, materials, device) for name, materials in STRUCTURES.items()}
    thickness = rng.uniform(LOW, HIGH, (args.samples, LAYERS)).astype(np.float32)
    rank_rows = []; collision_rows = []; solution_rows = []
    for name, profile in profiles_by_structure.items():
        print(f"[stage30] {name}: Jacobian and collision diagnosis", flush=True)
        metric_rows = []
        for index in rng.choice(args.samples, args.jacobian_samples, replace=False):
            _, metric, _ = rank_metrics(jacobian(thickness[index], profile, device)); metric_rows.append(metric)
        rank_rows.append({"structure": name, "materials": "-".join(STRUCTURES[name]), "jacobian_samples": args.jacobian_samples,
                          **{key: float(np.mean([row[key] for row in metric_rows])) for key in metric_rows[0]}})
        spectra = reflectance(thickness, profile, device)
        collision_rows.append({"structure": name, **near_collisions(thickness, spectra)})
        print(f"[stage30] {name}: multistart TMM", flush=True)
        for row in multistart(profile, thickness[:args.multistart_samples], device, args.steps, args.initials, rng): row["structure"] = name; solution_rows.append(row)
    write_csv(root / "jacobian_structure_analysis.csv", rank_rows)
    write_csv(root / "near_collision_statistics.csv", collision_rows)
    write_csv(root / "multistart_tmm_results.csv", solution_rows)
    summaries = []
    for name in STRUCTURES:
        summary = solution_summary([r for r in solution_rows if r["structure"] == name])
        summaries.append({"structure": name, "mean_final_spectrum_mse": float(np.mean([r["final_spectrum_mse"] for r in solution_rows if r["structure"] == name])),
                          "mean_final_thickness_mae_nm_diagnostic": float(np.mean([r["final_thickness_mae_nm_diagnostic"] for r in solution_rows if r["structure"] == name])), **summary})
    write_csv(root / "multistart_solution_summary.csv", summaries); make_figures(root, rank_rows, collision_rows, solution_rows)
    baseline = next(r for r in rank_rows if r["structure"] == "period2_AB")
    candidates = [r for r in rank_rows if r["entropy_rank"] >= baseline["entropy_rank"] and r["condition_number"] <= baseline["condition_number"]]
    recommendation = candidates[0]["structure"] if candidates else "period2_AB"
    report = f"""# Stage30 fixed-structure identifiability diagnosis

This independent direct-TMM experiment compares four 20-layer binary SiO2/TiO2 orderings at 1024 wavelengths. No CNN, cINN or TFNN was trained. Because the supplied material directory contains only SiO2 and TiO2, this is a binary-ordering diagnosis, not a claim about unprovided ternary/quaternary materials.

## Main result

- Baseline alternating stack entropy effective rank: {baseline['entropy_rank']:.3f}; condition number: {baseline['condition_number']:.3e}; collision rate: {next(x for x in collision_rows if x['structure']=='period2_AB')['near_collision_rate']:.4g}.
- The pre-registered simple screening rule (no lower effective rank and no worse condition number than AB) selects: **{recommendation}**.
- Multi-start TMM remains diagnostic only: a low spectrum MSE is not proof of a unique thickness vector. Distinct final low-residual pairs are reported separately for each structure.

## Interpretation

Fixed ordering can change local Jacobian conditioning and near-collision frequency, but it does not add a measurement channel. Any observed gain should therefore be described as a structure-prior effect, not recovered information. The next useful study is a matched 6/10/20-layer trend, using the same direct-TMM metrics and the best ordering found here.

Runtime: {(time.time()-started)/60:.2f} minutes.
"""
    (root / "stage30_structure_identifiability_report.md").write_text(report, encoding="utf-8")
    save_json(root / "stage30_decision.json", {"recommended_binary_ordering_for_followup": recommendation, "screening_rule": "entropy rank >= AB and condition number <= AB", "runtime_minutes": (time.time()-started)/60})
    save_json(root / "run_state.json", {"stage": "structure_identifiability", "status": "complete", "runtime_minutes": (time.time()-started)/60})
    print(report)


if __name__ == "__main__":
    main()
