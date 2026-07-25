"""Blind test/external evaluation for every completed unified-v2 checkpoint."""
from __future__ import annotations

import argparse, csv, json
from pathlib import Path

import numpy as np
import torch

import stage13_single_spectrum_pinn as s13
from stage13_single_spectrum_pinn import Stage13CNN
from tmm_torch_differentiable import reflectance_normal_incidence_torch

ROOT = Path(__file__).resolve().parents[1]


def load_split(root: Path, config: dict, name: str):
    with np.load(root / "data" / f"{name}_seed{config['seeds'][name]}_p{config['num_points']}.npz") as z:
        return z["x"].astype(np.float32), z["d"].astype(np.float32), z["r"].astype(np.float32)


def completed_checkpoints(root: Path):
    files = list((root / "checkpoints").glob("cnn_supervised_seed*.pt"))
    files += [p for p in (root / "checkpoints").glob("*_formal_*.pt") if not p.name.endswith("_latest.pt")]
    return sorted(files)


def label(path: Path, state: dict) -> tuple[str, int]:
    name = state.get("model_name", "cnn_supervised")
    if name == "cnn_supervised":
        return name, int(path.stem.rsplit("seed", 1)[1])
    # All formal physics checkpoint names contain _seedN_ by construction.
    return name, int(path.stem.split("_seed", 1)[1].split("_", 1)[0])


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/final_unified_40_160_v2.yaml"); ap.add_argument("--checkpoint", default=None)
    args = ap.parse_args(); config = json.loads((ROOT / args.config).read_text(encoding="utf-8")); root = ROOT / config["results_dir"]
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required")
    device = torch.device("cuda:0")
    ns = argparse.Namespace(num_points=config["num_points"], wavelength_min=config["wavelength_min_nm"],
                            wavelength_max=config["wavelength_max_nm"], material_dir=str(ROOT / config["material_dir"]))
    wavelength, n_list, *_ = s13.material_profiles(ns, config["layers"], device); profiles = torch.stack(n_list)
    output = root / "external" / "per_checkpoint"; output.mkdir(parents=True, exist_ok=True)
    checkpoints = completed_checkpoints(root)
    if args.checkpoint:
        checkpoints = [root / "checkpoints" / args.checkpoint]
    for checkpoint in checkpoints:
        state = torch.load(checkpoint, map_location=device, weights_only=False); model_name, seed = label(checkpoint, state)
        per_output = output / f"{checkpoint.stem}.csv"
        per_layer_output = output / f"{checkpoint.stem}_per_layer.csv"
        if per_output.exists() and per_layer_output.exists():
            continue
        rows, layer_rows = [], []
        model = Stage13CNN(2, config["num_points"], config["layers"]).to(device); model.load_state_dict(state["state_dict"]); model.eval()
        for split in ("test", "external_A", "external_B", "external_C"):
            x, d, r = load_split(root, config, split)
            sigmas = config["noise_sigmas"] if split == "external_A" else [0.0]
            for sigma in sigmas:
                noisy = x.copy()
                # Identical perturbation for every model/seed; it is not a tuning input.
                noisy[:, 0] = np.clip(noisy[:, 0] + np.random.default_rng(9000 + int(sigma * 1e6)).normal(0, sigma, noisy[:, 0].shape), 0, 1)
                predictions, spectra = [], []
                with torch.no_grad():
                    for start in range(0, len(noisy), 512):
                        norm = model(torch.from_numpy(noisy[start:start + 512]).to(device)).float()
                        thickness = 40.0 + 120.0 * norm
                        predictions.append(thickness.cpu().numpy())
                        spectra.append(reflectance_normal_incidence_torch(wavelength, thickness, profiles).cpu().numpy())
                p, recon = np.concatenate(predictions), np.concatenate(spectra); error = p - d
                row = {"model": model_name, "seed": seed, "checkpoint": checkpoint.name, "checkpoint_epoch": state.get("epoch"),
                       "split": split, "sigma_R": sigma, "mae_nm": float(np.abs(error).mean()),
                       "rmse_nm": float(np.sqrt(np.mean(error ** 2))), "p50_abs_error_nm": float(np.quantile(np.abs(error), .5)),
                       "std_ratio": float(p.std() / (d.std() + 1e-12)), "pearson": float(np.corrcoef(p.ravel(), d.ravel())[0, 1]),
                       "total_thickness_mae_nm": float(np.abs(p.sum(1) - d.sum(1)).mean()),
                       "total_thickness_pearson": float(np.corrcoef(p.sum(1), d.sum(1))[0, 1]),
                       "spectrum_mse": float(np.mean((recon - r) ** 2)), "d1_loss": float(np.mean((np.diff(recon, axis=1) - np.diff(r, axis=1)) ** 2))}
                rows.append(row)
                for layer in range(config["layers"]):
                    layer_rows.append({"model": model_name, "seed": seed, "split": split, "sigma_R": sigma, "layer": layer + 1,
                                       "mae_nm": float(np.abs(error[:, layer]).mean()), "pearson": float(np.corrcoef(p[:, layer], d[:, layer])[0, 1]),
                                       "std_ratio": float(p[:, layer].std() / (d[:, layer].std() + 1e-12))})
        for path, data in ((per_output, rows), (per_layer_output, layer_rows)):
            with path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=data[0]); writer.writeheader(); writer.writerows(data)
    rows = []; layer_rows = []
    for path in sorted(output.glob("*.csv")):
        if path.name.endswith("_per_layer.csv"): continue
        rows.extend(csv.DictReader(path.open(encoding="utf-8")))
        layer_rows.extend(csv.DictReader((output / f"{path.stem}_per_layer.csv").open(encoding="utf-8")))
    for path, data in ((root / "tables" / "09_external_validation.csv", rows), (root / "tables" / "10_per_layer_external.csv", layer_rows)):
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=data[0]); writer.writeheader(); writer.writerows(data)


if __name__ == "__main__": main()
