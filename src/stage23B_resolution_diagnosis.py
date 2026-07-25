"""Stage23B: direct-TMM spectral-resolution information diagnosis.

No neural networks are trained here.  Every resolution is evaluated on its own
wavelength grid using the same Air/(SiO2/TiO2)^10/Si thickness samples.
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

import stage13_single_spectrum_pinn as s13
from tmm_torch_differentiable import reflectance_normal_incidence_torch

LAYERS, LOWER, UPPER = 20, 10.0, 50.0
RESOLUTIONS = (256, 512, 1024, 2048)


def write_csv(path, rows):
    rows = list(rows); path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0]) if rows else ["status"]
    for row in rows:
        keys.extend(k for k in row if k not in keys)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys); writer.writeheader(); writer.writerows(rows)


def profiles(material_dir, resolution, device):
    ns = argparse.Namespace(num_points=resolution, wavelength_min=400.0, wavelength_max=900.0, material_dir=str(material_dir))
    wavelength, n_list, _, _ = s13.material_profiles(ns, LAYERS, device)
    return wavelength, torch.stack(n_list)


def spectra(thickness, material_dir, resolution, device, batch=32):
    wavelength, n_profiles = profiles(material_dir, resolution, device)
    output = []
    for start in range(0, len(thickness), batch):
        with torch.no_grad():
            output.append(reflectance_normal_incidence_torch(wavelength, torch.as_tensor(thickness[start:start + batch], device=device), n_profiles).cpu().numpy())
    return np.concatenate(output)


def jacobian(thickness, material_dir, resolution, device):
    wavelength, n_profiles = profiles(material_dir, resolution, device)
    vector = torch.as_tensor(thickness, dtype=torch.float32, device=device)
    def forward(v):
        return reflectance_normal_incidence_torch(wavelength, v[None, :], n_profiles)[0]
    try:
        return torch.func.jacfwd(forward)(vector).detach().cpu().numpy()
    except Exception:
        # Small-input fallback: vectorized reverse-mode keeps the exact same TMM.
        return torch.autograd.functional.jacobian(forward, vector, vectorize=True).detach().cpu().numpy()


def rank_metrics(j):
    singular = np.linalg.svd(j, compute_uv=False)
    p = singular / (singular.sum() + 1e-12)
    entropy_rank = float(np.exp(-(p * np.log(p + 1e-12)).sum()))
    effective_rank = int((singular > singular[0] * 1e-6).sum())
    corr = np.corrcoef(j, rowvar=False); corr = np.nan_to_num(corr, nan=0.0)
    offdiag = corr[~np.eye(LAYERS, dtype=bool)]
    return singular, {"effective_rank": effective_rank, "entropy_rank": entropy_rank, "condition_number": float(singular[0] / max(singular[-1], 1e-12)), "minimum_singular_value": float(singular[-1]), "mean_column_sensitivity": float(np.linalg.norm(j, axis=0).mean()), "mean_abs_column_correlation": float(np.abs(offdiag).mean()), "max_abs_column_correlation": float(np.abs(offdiag).max())}, corr


def interpolate_1024_to_2048(r1024):
    x = np.linspace(0, 1, 1024); xp = np.linspace(0, 1, 2048)
    return np.vstack([np.interp(xp, x, row) for row in r1024]).astype(np.float32)


def collision_stats(thickness, spectra_array, resolution, noise, rng):
    observed = spectra_array if noise == 0 else np.clip(spectra_array + rng.normal(0, noise, spectra_array.shape), 0, 1)
    feature_idx = np.linspace(0, resolution - 1, min(64, resolution), dtype=int)
    features = observed[:, feature_idx]
    try:
        from sklearn.neighbors import NearestNeighbors
        neighbors = NearestNeighbors(n_neighbors=6, algorithm="kd_tree").fit(features).kneighbors(return_distance=False)
        pairs = np.unique(np.sort(np.column_stack((np.repeat(np.arange(len(neighbors)), 5), neighbors[:, 1:].ravel())), axis=1), axis=0)
    except Exception:
        pairs = np.column_stack((rng.integers(0, len(thickness), 30000), rng.integers(0, len(thickness), 30000)))
        pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    spectral_mse = ((observed[pairs[:, 0]] - observed[pairs[:, 1]]) ** 2).mean(1)
    distance = np.linalg.norm(thickness[pairs[:, 0]] - thickness[pairs[:, 1]], axis=1)
    threshold = 1e-4; separated = distance > 20.0; collision = (spectral_mse < threshold) & separated
    return {"resolution": resolution, "noise_std": noise, "pairs_examined": len(pairs), "collision_threshold_mse": threshold, "large_thickness_distance_threshold_nm": 20.0, "near_collision_count": int(collision.sum()), "near_collision_rate": float(collision.mean()), "median_candidate_spectrum_mse": float(np.median(spectral_mse)), "median_candidate_thickness_distance_nm": float(np.median(distance))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True); parser.add_argument("--material-dir", required=True); parser.add_argument("--device", default="cuda")
    parser.add_argument("--samples", type=int, default=2000); parser.add_argument("--collision-samples", type=int, default=5000); parser.add_argument("--jacobian-samples", type=int, default=6)
    args = parser.parse_args(); started = time.time(); output = Path(args.results_dir); output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu"); rng = np.random.default_rng(2330)
    thickness = rng.uniform(LOWER, UPPER, (args.samples, LAYERS)).astype(np.float32)
    split = {"train": list(range(0, int(args.samples*.6))), "validation": list(range(int(args.samples*.6), int(args.samples*.8))), "test": list(range(int(args.samples*.8), args.samples))}
    (output / "dataset_splits.json").write_text(json.dumps({k: len(v) for k, v in split.items()}, indent=2), encoding="utf-8")
    all_spectra = {r: spectra(thickness, args.material_dir, r, device) for r in RESOLUTIONS}
    np.savez_compressed(output / "diagnostic_spectra.npz", thickness=thickness, **{f"R_{r}": all_spectra[r] for r in RESOLUTIONS})

    rank_rows=[]; singular_curves=[]; correlation_by_resolution={}
    for resolution in RESOLUTIONS:
        metrics=[]
        for sample_index in rng.choice(args.samples, args.jacobian_samples, replace=False):
            j = jacobian(thickness[sample_index], args.material_dir, resolution, device); singular, row, corr = rank_metrics(j); row.update({"resolution":resolution, "sample_index":int(sample_index)}); metrics.append(row)
            singular_curves.append({"resolution":resolution, "sample_index":int(sample_index), "singular_values":singular.tolist()}); correlation_by_resolution[resolution] = corr
        for key in metrics[0]:
            if key not in {"resolution", "sample_index"}: pass
        rank_rows.append({"resolution":resolution, "jacobian_samples":args.jacobian_samples, **{key:float(np.mean([m[key] for m in metrics])) for key in metrics[0] if key not in {"resolution", "sample_index"}}})
    write_csv(output / "jacobian_rank_analysis.csv", rank_rows)
    (output / "singular_values.json").write_text(json.dumps(singular_curves), encoding="utf-8")

    interpolation = interpolate_1024_to_2048(all_spectra[1024]); sampling_rows=[]
    for noise in (0.0, .01):
        observed = all_spectra[2048] if noise == 0 else np.clip(all_spectra[2048] + rng.normal(0, noise, all_spectra[2048].shape), 0, 1)
        sampling_rows.append({"comparison":"1024_linear_interpolation_vs_direct_2048", "noise_std":noise, "mse":float(((observed-interpolation)**2).mean()), "rmse":float(np.sqrt(((observed-interpolation)**2).mean())), "max_abs_error":float(np.abs(observed-interpolation).max())})
    write_csv(output / "sampling_information_gain.csv", sampling_rows)

    sensitivity=[]; chosen_layers=(0, 5, 10, 15)
    chosen_samples=thickness[rng.choice(args.samples, 12, replace=False)]
    for resolution in RESOLUTIONS:
        base=spectra(chosen_samples,args.material_dir,resolution,device)
        for layer in chosen_layers:
            for delta in (1.,5.,10.):
                changed=chosen_samples.copy(); changed[:,layer]=np.minimum(UPPER-1e-4, changed[:,layer]+delta); diff=spectra(changed,args.material_dir,resolution,device)-base
                sensitivity.append({"resolution":resolution,"layer":layer+1,"material":"SiO2" if layer%2==0 else "TiO2","delta_nm":delta,"mean_rms_spectral_change":float(np.sqrt((diff**2).mean(1)).mean()),"mean_l2_spectral_change":float(np.linalg.norm(diff,axis=1).mean())})
    write_csv(output / "thickness_perturbation_sensitivity.csv", sensitivity)

    collision_thickness=rng.uniform(LOWER,UPPER,(args.collision_samples,LAYERS)).astype(np.float32)
    collision_rows=[]
    for resolution in RESOLUTIONS:
        collision_spectra=spectra(collision_thickness,args.material_dir,resolution,device)
        for noise in (0.0,.01): collision_rows.append(collision_stats(collision_thickness,collision_spectra,resolution,noise,rng))
    write_csv(output / "near_collision_statistics.csv", collision_rows)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig,ax=plt.subplots(figsize=(6,4))
    for resolution in RESOLUTIONS:
        curves=[np.asarray(x["singular_values"]) for x in singular_curves if x["resolution"]==resolution]
        ax.semilogy(np.mean(curves,axis=0),label=f"{resolution} points")
    ax.set(xlabel="Singular-value index",ylabel="Mean singular value"); ax.legend(); fig.tight_layout(); fig.savefig(output/"singular_value_curve.png",dpi=220); plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,4)); ax.plot([r["resolution"] for r in rank_rows],[r["condition_number"] for r in rank_rows],"o-"); ax.set(xlabel="Wavelength points",ylabel="Mean Jacobian condition number",yscale="log"); fig.tight_layout(); fig.savefig(output/"condition_number.png",dpi=220); plt.close(fig)
    fig,axes=plt.subplots(1,4,figsize=(13,3),sharex=True,sharey=True)
    for ax,resolution in zip(axes,RESOLUTIONS):
        image=ax.imshow(correlation_by_resolution[resolution],vmin=-1,vmax=1,cmap="coolwarm"); ax.set_title(str(resolution)); ax.set_xlabel("Layer")
    axes[0].set_ylabel("Layer"); fig.colorbar(image,ax=axes,label="Jacobian column correlation",shrink=.8); fig.tight_layout(); fig.savefig(output/"jacobian_correlation_heatmap.png",dpi=220); plt.close(fig)

    rank1024=next(r for r in rank_rows if r["resolution"]==1024); rank2048=next(r for r in rank_rows if r["resolution"]==2048)
    clean1024=next(r for r in collision_rows if r["resolution"]==1024 and r["noise_std"]==0); clean2048=next(r for r in collision_rows if r["resolution"]==2048 and r["noise_std"]==0)
    rank_gain=rank2048["entropy_rank"]-rank1024["entropy_rank"]; condition_gain=rank2048["condition_number"] < .8*rank1024["condition_number"]; collision_gain=clean2048["near_collision_rate"] < .8*clean1024["near_collision_rate"] if clean1024["near_collision_rate"] else False
    evidence=sum((rank_gain > .5, condition_gain, collision_gain)); pursue=evidence >= 2
    report=f"""# Stage23B resolution diagnosis\n\nDirect TMM was used for all resolutions; no CNN, cINN, or TFNN was trained.\n\n- 2048 vs 1024 effective information: {'evidence supports an increase' if pursue else 'no sufficiently strong evidence of a material increase'}.\n- Entropy effective-rank change: {rank_gain:.3f}.\n- Condition number: 1024={rank1024['condition_number']:.3e}; 2048={rank2048['condition_number']:.3e}.\n- Mean absolute Jacobian-column correlation: 1024={rank1024['mean_abs_column_correlation']:.3f}; 2048={rank2048['mean_abs_column_correlation']:.3f}.\n- Clean near-collision rate: 1024={clean1024['near_collision_rate']:.4g}; 2048={clean2048['near_collision_rate']:.4g}.\n- 2048 CNN recommendation: {'worth a controlled formal follow-up' if pursue else 'not justified by this diagnostic alone'}.\n- Next step: {'continue CNN at 2048 only with a matched 1024 control' if pursue else 'prioritize cINN-style multi-solution diagnosis rather than more CNN sampling density'}.\n\nRuntime: {(time.time()-started)/60:.1f} minutes.\n"""
    (output / "stage23B_report.md").write_text(report,encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
