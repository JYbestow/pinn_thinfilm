"""Unified v2 PINN/tandem trainer on the already frozen [40,160) nm data.

This deliberately does not generate spectra or read test/external data.  Pilot
selection is validation-only; each completed formal run is later evaluated by
``final_unified_evaluate.py``.
"""
from __future__ import annotations

import argparse, csv, json, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import stage13_single_spectrum_pinn as s13
from stage13_single_spectrum_pinn import Stage13CNN
from tmm_torch_differentiable import reflectance_normal_incidence_torch

ROOT = Path(__file__).resolve().parents[1]


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def load_split(root: Path, config: dict, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    path = root / "data" / f"{name}_seed{config['seeds'][name]}_p{config['num_points']}.npz"
    with np.load(path) as data:
        return data["x"].astype(np.float32), data["d"].astype(np.float32), data["r"].astype(np.float32)


def spectral_losses(predicted: torch.Tensor, target: torch.Tensor, kind: str, d1_weight: float) -> tuple[torch.Tensor, dict]:
    """计算 PINN 的光谱域约束，而非直接比较膜厚标签。

    ``predicted`` 是把网络预测膜厚送入可微 TMM 后得到的反射率，``target``
    是输入反射率。M2 用原始光谱 MSE；M3 额外匹配一阶差分；M4 同时匹配
    原分辨率、2 倍下采样和 4 倍下采样光谱。训练总损失仍含膜厚 L1 项，
    所以这些方法不是“只靠物理、完全没有标签”的反演。
    """
    mse = F.mse_loss(predicted, target)
    d1 = F.mse_loss(torch.diff(predicted, dim=1), torch.diff(target, dim=1))
    if kind in {"pinn_mse", "tandem"}:
        return mse, {"spectrum_mse": float(mse.detach()), "spectrum_d1": float(d1.detach())}
    if kind == "pinn_mse_d1":
        return mse + d1_weight * d1, {"spectrum_mse": float(mse.detach()), "spectrum_d1": float(d1.detach())}
    # M4：对原分辨率、2x、4x 下采样光谱等权比较，强调不同尺度下的谱形一致性。
    parts = [mse]
    for width in (2, 4):
        parts.append(F.mse_loss(F.avg_pool1d(predicted[:, None], width, width),
                                F.avg_pool1d(target[:, None], width, width)))
    return torch.stack(parts).mean(), {"spectrum_mse": float(mse.detach()), "spectrum_d1": float(d1.detach())}


def choose_batch(model: torch.nn.Module, x: np.ndarray, r: np.ndarray, wavelength, profiles, device: torch.device) -> int:
    """Use the largest requested batch that executes forward/backward TMM once."""
    for batch in (512, 256, 128, 64):
        try:
            torch.cuda.empty_cache()
            xb = torch.from_numpy(x[:batch]).to(device)
            rb = torch.from_numpy(r[:batch]).to(device)
            out = model(xb)
            recon = reflectance_normal_incidence_torch(wavelength, 40.0 + 120.0 * out.float(), profiles)
            F.mse_loss(recon, rb).backward()
            model.zero_grad(set_to_none=True)
            del xb, rb, out, recon
            torch.cuda.synchronize()
            return batch
        except torch.cuda.OutOfMemoryError:
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
    raise RuntimeError("no configured batch size fits GPU memory")


def run(config: dict, model_name: str, beta: float, d1_weight: float, prior: float, seed: int,
        pilot: bool, resume: bool) -> dict:
    root = ROOT / config["results_dir"]
    device = torch.device("cuda:0")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_float32_matmul_precision("high")
    x, d, r = load_split(root, config, "train")
    vx, vd, vr = load_split(root, config, "validation")
    if pilot:
        x, d, r, vx, vd, vr = x[:12000], d[:12000], r[:12000], vx[:2000], vd[:2000], vr[:2000]
    # A detached Windows process can start from System32 despite its requested
    # working directory.  Resolve this project-owned dependency explicitly.
    ns = argparse.Namespace(num_points=config["num_points"], wavelength_min=config["wavelength_min_nm"],
                            wavelength_max=config["wavelength_max_nm"], material_dir=str(ROOT / config["material_dir"]))
    wavelength, profiles_list, *_ = s13.material_profiles(ns, config["layers"], device)
    profiles = torch.stack(profiles_list)
    model = Stage13CNN(2, config["num_points"], config["layers"]).to(device)
    batch_size = choose_batch(model, x, r, wavelength, profiles, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    scaler = torch.amp.GradScaler("cuda")
    tag = f"{model_name}_{'pilot' if pilot else 'formal'}_seed{seed}_b{beta:g}_d1{d1_weight:g}_p{prior:g}"
    checkpoint = root / "checkpoints" / f"{tag}.pt"
    latest = root / "checkpoints" / f"{tag}_latest.pt"
    start, best, bad, history = 1, float("inf"), 0, []
    if resume and latest.exists():
        state = torch.load(latest, map_location=device, weights_only=False)
        model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
        start, best, bad, history = state["epoch"] + 1, state["best"], state["bad"], state["history"]
    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(d), torch.from_numpy(r)),
                        batch_size=batch_size, shuffle=True, pin_memory=True, num_workers=0)
    epochs = 8 if pilot else config["max_epochs"]
    for epoch in range(start, epochs + 1):
        model.train(); train_total = 0.0
        for xb, db, rb in loader:
            xb, db, rb = xb.to(device, non_blocking=True), db.to(device, non_blocking=True), rb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            # CNN 给出归一化厚度；换回 nm 后由可微 TMM 重建反射谱。
            # TMM 结果仍保留梯度，因此光谱损失能反向更新 CNN 参数。
            with torch.autocast("cuda"):
                normalized = model(xb)
                thickness = 40.0 + 120.0 * normalized.float()
            reconstruction = reflectance_normal_incidence_torch(wavelength, thickness, profiles)
            physics, _ = spectral_losses(reconstruction, rb, model_name, d1_weight)
            if model_name == "tandem":
                loss = physics + prior * F.l1_loss(normalized.float(), torch.full_like(normalized.float(), 0.5))
            else:
                # 统一主线 PINN = 监督厚度 L1 + beta * 光谱物理损失。
                # beta 控制“预测膜厚准确”与“反射谱可由 TMM 重建”的权衡。
                loss = F.l1_loss(normalized.float(), (db - 40.0) / 120.0) + beta * physics
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            train_total += float(loss.detach()) * len(xb)
        model.eval(); predictions = []
        with torch.no_grad():
            for start_i in range(0, len(vx), batch_size):
                predictions.append(model(torch.from_numpy(vx[start_i:start_i + batch_size]).to(device)).float().cpu())
        prediction = torch.cat(predictions)
        val_mae = float((40.0 + 120.0 * prediction - torch.from_numpy(vd)).abs().mean())
        row = {"epoch": epoch, "train_loss": train_total / len(x), "validation_mae_nm": val_mae,
               "batch_size": batch_size, "beta": beta, "d1_weight": d1_weight, "prior": prior}
        history.append(row)
        write_json(root / "heartbeat.json", {"updated_at": time.strftime("%FT%T"), "phase": "pilot" if pilot else "main",
                                               "model": model_name, "seed": seed, **row})
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
                    "best": best, "bad": bad, "history": history, "model_name": model_name,
                    "beta": beta, "d1_weight": d1_weight, "prior": prior, "batch_size": batch_size}, latest)
        if val_mae < best:
            best, bad = val_mae, 0
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "validation_mae_nm": val_mae,
                        "model_name": model_name, "beta": beta, "d1_weight": d1_weight, "prior": prior, "batch_size": batch_size}, checkpoint)
        else:
            bad += 1
        # Save after updating best/bad so --resume starts from the exact state
        # represented by this epoch, including an improvement at this epoch.
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
                    "best": best, "bad": bad, "history": history, "model_name": model_name,
                    "beta": beta, "d1_weight": d1_weight, "prior": prior, "batch_size": batch_size}, latest)
        if epoch >= config["min_epochs"] and not pilot and bad >= config["patience"]:
            break
    log = root / "logs" / f"{tag}.csv"; log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=history[0].keys()); writer.writeheader(); writer.writerows(history)
    result = {"model": model_name, "pilot": pilot, "seed": seed, "beta": beta, "prior": prior,
              "d1_weight": d1_weight, "batch_size": batch_size, "best_validation_mae_nm": best, "epochs": len(history),
              "checkpoint": str(checkpoint), "log": str(log)}
    out = root / ("pilots" if pilot else "main") / f"{tag}.json"; write_json(out, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/final_unified_40_160_v2.yaml")
    parser.add_argument("--model", choices=["pinn_mse", "pinn_mse_d1", "pinn_multiscale", "tandem"], required=True)
    parser.add_argument("--beta", type=float, default=0.001)
    parser.add_argument("--d1-weight", type=float, default=0.001)
    parser.add_argument("--prior", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = json.loads((ROOT / args.config).read_text(encoding="utf-8"))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; refusing silent CPU fallback")
    print(json.dumps(run(config, args.model, args.beta, args.d1_weight, args.prior, args.seed, args.pilot, args.resume), ensure_ascii=False))


if __name__ == "__main__":
    main()
