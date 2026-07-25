"""Controlled low-learning-rate continuation from a completed best checkpoint.

This script exists to answer one narrow question: were B4-W, B6, and B8 still
limited by the shared 50-epoch schedule?  It never writes into the original
run directory.  The source checkpoint, frozen cache, model, supervision loss,
and split sizes stay fixed; only a fresh low-LR optimizer is used.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from run_five_layer_b4w import (
    LAYERS,
    MATERIAL_DIR,
    MODEL_BUILDERS,
    MODEL_DESCRIPTIONS,
    MODEL_LABELS,
    THICKNESS_MAX_NM,
    THICKNESS_MIN_NM,
    THICKNESS_SPAN_NM,
    WAVELENGTH_MAX_NM,
    WAVELENGTH_MIN_NM,
    WAVELENGTH_POINTS,
    Heartbeat,
    MemmapSpectrumDataset,
    RunLogger,
    build_n_profiles,
    cache_paths,
    compact_metrics,
    count_trainable_parameters,
    data_loader,
    make_input,
    midpoint_metrics,
    plot_outputs,
    predict_and_evaluate,
    resolve_device,
    set_seed,
    torch_load,
    torch_save,
    validation_metrics,
    write_csv,
    write_json,
    write_result_tables,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Continue a completed B4-W/B6/B8 run at low learning rate.")
    parser.add_argument("--model", required=True, choices=tuple(MODEL_BUILDERS))
    parser.add_argument("--source-checkpoint", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=8, help="验证 MAE 无实质改善时的早停耐心值；0 表示关闭")
    parser.add_argument("--min-delta-nm", type=float, default=0.005, help="计为验证改善所需的最小 MAE 降幅")
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--microbatch", type=int, default=128)
    parser.add_argument("--accumulation", type=int, default=4)
    parser.add_argument("--eval-batch", type=int, default=128)
    parser.add_argument("--train-size", type=int, default=50000)
    parser.add_argument("--validation-size", type=int, default=5000)
    parser.add_argument("--test-size", type=int, default=10000)
    parser.add_argument("--external-size", type=int, default=5000)
    parser.add_argument("--train-seed", type=int, required=True)
    return parser.parse_args()


def load_datasets(cache_dir: Path, args: argparse.Namespace) -> tuple[MemmapSpectrumDataset, ...]:
    paths = cache_paths(cache_dir)
    required = [paths["manifest"], paths["train_reflectance"], paths["train_thickness"], paths["validation_reflectance"], paths["validation_thickness"], paths["test_reflectance"], paths["test_thickness"], paths["external_clean_reflectance"], paths["external_clean_thickness"]]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Frozen cache is incomplete:\n" + "\n".join(missing))
    return (
        MemmapSpectrumDataset(paths["train_reflectance"], paths["train_thickness"], args.train_size),
        MemmapSpectrumDataset(paths["validation_reflectance"], paths["validation_thickness"], args.validation_size),
        MemmapSpectrumDataset(paths["test_reflectance"], paths["test_thickness"], args.test_size),
        MemmapSpectrumDataset(paths["external_clean_reflectance"], paths["external_clean_thickness"], args.external_size),
    )


def main() -> None:
    args = parse_args()
    if args.epochs < 0 or args.patience < 0 or args.min_delta_nm < 0 or min(args.microbatch, args.accumulation, args.eval_batch) <= 0:
        raise ValueError("epochs must be non-negative and batch settings must be positive")
    source_path, cache_dir, root = Path(args.source_checkpoint), Path(args.cache_dir), Path(args.results_dir)
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    if root.exists() and any(root.iterdir()):
        raise RuntimeError(f"Refusing to overwrite non-empty results directory: {root}")
    root.mkdir(parents=True, exist_ok=False)
    device = resolve_device(args.device)
    logger, heartbeat = RunLogger(root), Heartbeat(root)
    set_seed(args.train_seed)
    source = torch_load(source_path, device)
    # The original B4-W portable runner recorded ``five_layer_b4w`` while the
    # shared B6/B8 runner uses the shorter key ``b4w``.  They are the same
    # audited architecture; all other model identities must still match exactly.
    source_model = source.get("run_config", {}).get("model")
    accepted_source_models = {args.model}
    if args.model == "b4w":
        accepted_source_models.add("five_layer_b4w")
    if source_model not in accepted_source_models:
        raise RuntimeError("Source checkpoint model does not match --model")
    source_config = source["run_config"]
    expected_sizes = {
        "train_size": args.train_size,
        "validation_size": args.validation_size,
        "test_size": args.test_size,
        "external_size": args.external_size,
        "train_seed": args.train_seed,
    }
    for key, expected in expected_sizes.items():
        if source_config.get(key) != expected:
            raise RuntimeError(f"Source checkpoint {key}={source_config.get(key)!r}, expected {expected!r}")

    train_ds, validation_ds, test_ds, external_ds = load_datasets(cache_dir, args)
    cache_manifest = json.loads((cache_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    wavelength_np = np.linspace(WAVELENGTH_MIN_NM, WAVELENGTH_MAX_NM, WAVELENGTH_POINTS, dtype=np.float32)
    wavelength_physical = torch.from_numpy(wavelength_np).to(device)
    n_profiles = build_n_profiles(wavelength_np, device)
    wavelength_channel = torch.linspace(-1.0, 1.0, WAVELENGTH_POINTS, device=device).unsqueeze(0)

    model = MODEL_BUILDERS[args.model]().to(device)
    model.load_state_dict(source["state_dict"], strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    source_epoch = int(source["epoch"])
    best_mae = float(source["validation_mae_nm"])
    best_epoch = source_epoch
    history: list[dict[str, Any]] = []
    stale_epochs = 0

    config = {
        "purpose": "controlled_low_lr_convergence_extension",
        "model": args.model,
        "model_label": MODEL_LABELS[args.model],
        "model_description": MODEL_DESCRIPTIONS[args.model],
        "model_parameters": count_trainable_parameters(model),
        "source_checkpoint": str(source_path),
        "source_checkpoint_sha256": sha256(source_path),
        "source_best_epoch": source_epoch,
        "source_best_validation_mae_nm": best_mae,
        "additional_epochs_max": args.epochs,
        "early_stopping_patience": args.patience,
        "early_stopping_min_delta_nm": args.min_delta_nm,
        "optimizer": "fresh AdamW",
        "learning_rate": args.learning_rate,
        "weight_decay": 0.0,
        "loss": "normalized thickness MSE only",
        "train_size": args.train_size,
        "validation_size": args.validation_size,
        "test_size": args.test_size,
        "external_size": args.external_size,
        "train_seed": args.train_seed,
        "data_seed": cache_manifest["protocol"]["seed"],
        "cache_manifest_sha256": sha256(cache_dir / "dataset_manifest.json"),
        "microbatch": args.microbatch,
        "gradient_accumulation": args.accumulation,
        "effective_optimizer_batch": args.microbatch * args.accumulation,
        "device": str(device),
    }
    write_json(root / "run_config.json", config)
    write_json(root / "source_checkpoint_audit.json", {"pass": True, **config})
    torch_save({"model": args.model, "epoch": source_epoch, "validation_mae_nm": best_mae, "state_dict": model.state_dict()}, root / "best_model.pt")

    started = time.perf_counter()
    for local_epoch in range(1, args.epochs + 1):
        absolute_epoch = source_epoch + local_epoch
        model.train()
        optimizer.zero_grad(set_to_none=True)
        losses: list[float] = []
        loader = data_loader(train_ds, batch_size=args.microbatch, shuffle=True, seed=args.train_seed + absolute_epoch, device=device)
        for batch_index, (reflectance, target_norm) in enumerate(loader):
            group_start = (batch_index // args.accumulation) * args.accumulation
            group_size = min(args.accumulation, len(loader) - group_start)
            x, y = make_input(reflectance, target_norm, wavelength_channel, device)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = F.mse_loss(model.forward_normalized(x), y)
                scaled_loss = loss / group_size
            if not bool(torch.isfinite(scaled_loss)):
                raise RuntimeError(f"Non-finite loss at extension epoch {local_epoch}, batch {batch_index + 1}")
            scaler.scale(scaled_loss).backward()
            losses.append(float(loss.detach().cpu()))
            if (batch_index + 1) % args.accumulation == 0 or batch_index + 1 == len(loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            heartbeat.update(phase="fine_tuning", local_epoch=local_epoch, absolute_epoch=absolute_epoch, batch=batch_index + 1, batches=len(loader))

        validation = validation_metrics(model=model, dataset=validation_ds, batch_size=args.eval_batch, seed=args.train_seed, wavelength_channel=wavelength_channel, device=device)
        row = {"epoch": absolute_epoch, "local_epoch": local_epoch, "absolute_epoch": absolute_epoch, "train_loss_normalized_mse": float(np.mean(losses)), "validation_mae_nm": validation["mae_nm"], "validation_rmse_nm": validation["rmse_nm"], "validation_corr": validation["corr"], "validation_std_ratio": validation["std_ratio"], "elapsed_seconds": time.perf_counter() - started}
        history.append(row)
        write_csv(root / "training_history.csv", history)
        if validation["mae_nm"] < best_mae - args.min_delta_nm:
            best_mae, best_epoch = float(validation["mae_nm"]), absolute_epoch
            stale_epochs = 0
            torch_save({"model": args.model, "epoch": best_epoch, "validation_mae_nm": best_mae, "state_dict": model.state_dict()}, root / "best_model.pt")
        else:
            stale_epochs += 1
        logger.log(f"extension_epoch={local_epoch}/{args.epochs} absolute_epoch={absolute_epoch} train_mse={row['train_loss_normalized_mse']:.8f} val_mae_nm={validation['mae_nm']:.4f} best={best_mae:.4f}@{best_epoch}")
        heartbeat.update(force=True, phase="fine_tuning", local_epoch=local_epoch, absolute_epoch=absolute_epoch, best_epoch=best_epoch, best_validation_mae_nm=best_mae)
        if args.patience and stale_epochs >= args.patience:
            logger.log(f"early_stop=True stale_epochs={stale_epochs} patience={args.patience}")
            break

    best = torch_load(root / "best_model.pt", device)
    model.load_state_dict(best["state_dict"], strict=True)
    validation = validation_metrics(model=model, dataset=validation_ds, batch_size=args.eval_batch, seed=args.train_seed, wavelength_channel=wavelength_channel, device=device)
    test, test_pred, test_truth = predict_and_evaluate(model=model, dataset=test_ds, batch_size=args.eval_batch, seed=args.train_seed, wavelength_channel=wavelength_channel, wavelength_physical=wavelength_physical, n_profiles=n_profiles, device=device, heartbeat=heartbeat, phase="test_evaluation")
    external, ext_pred, ext_truth = predict_and_evaluate(model=model, dataset=external_ds, batch_size=args.eval_batch, seed=args.train_seed, wavelength_channel=wavelength_channel, wavelength_physical=wavelength_physical, n_profiles=n_profiles, device=device, heartbeat=heartbeat, phase="external_evaluation")
    test_baseline, external_baseline = midpoint_metrics(test_ds), midpoint_metrics(external_ds)
    plot_outputs(root, history, test_pred, test_truth, test)
    write_result_tables(root=root, model_key=args.model, validation=validation, test=test, external=external, test_baseline=test_baseline, external_baseline=external_baseline, test_prediction=test_pred, test_truth=test_truth, external_prediction=ext_pred, external_truth=ext_truth)
    summary = {"status": "completed", "source_best_validation_mae_nm": float(source["validation_mae_nm"]), "source_best_epoch": source_epoch, "best_validation_mae_nm": best_mae, "best_epoch": best_epoch, "additional_epochs_completed": len(history), "validation": compact_metrics(validation), "test": compact_metrics(test), "external_clean": compact_metrics(external), "training_seconds": time.perf_counter() - started}
    write_json(root / "summary.json", summary)
    (root / "convergence_extension_report.md").write_text(
        f"# {MODEL_LABELS[args.model]}：低学习率收敛补训\\n\\n"
        f"从原始最佳 checkpoint（epoch {source_epoch}，validation MAE {float(source['validation_mae_nm']):.4f} nm）开始，"
        f"使用新的 AdamW（lr={args.learning_rate:g}）补训最多 {args.epochs} epoch。\\n\\n"
        f"最终选择 checkpoint epoch {best_epoch}，validation/test/external MAE 分别为 "
        f"{validation['mae_nm']:.4f} / {test['mae_nm']:.4f} / {external['mae_nm']:.4f} nm。\\n",
        encoding="utf-8",
    )
    heartbeat.update(force=True, status="completed", phase="completed", best_epoch=best_epoch, test_mae_nm=test["mae_nm"], external_clean_mae_nm=external["mae_nm"])
    logger.log(f"completed test_mae_nm={test['mae_nm']:.4f} external_clean_mae_nm={external['mae_nm']:.4f}")


if __name__ == "__main__":
    main()
