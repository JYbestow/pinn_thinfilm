"""10 层 B6 分片训练 — 每 epoch 轮询 10 个 shard，每个 shard 全部载入 RAM。
解决 76GB memmap 随机访问导致的 GPU 利用率低的问题。

每个 shard (~1M 样本, ~7.6GB) 载入 RAM 后，DataLoader shuffle 在内存中随机采样，
GPU 不再等待磁盘 I/O。
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

PACKAGE_ROOT = Path(__file__).resolve().parent

# ── 复用 run_ten_layer_b6 的 monkey-patch ──
import run_five_layer_b4w as _rt

TEN_LAYERS = 10
TEN_LAYER_MATERIALS = ("SiO2", "TiO2") * 5
_rt.PACKAGE_ROOT = PACKAGE_ROOT
_rt.CODE_VERSION = "ten-layer-b6-lr-portable-v1-sharded"
_rt.LAYERS = TEN_LAYERS
_rt.LAYER_MATERIALS = TEN_LAYER_MATERIALS
_rt.THICKNESS_MAX_NM = _rt.THICKNESS_MIN_NM + _rt.THICKNESS_SPAN_NM

from run_five_layer_b4w import (
    LAYERS,
    WAVELENGTH_MIN_NM,
    WAVELENGTH_MAX_NM,
    WAVELENGTH_POINTS,
    THICKNESS_MIN_NM,
    THICKNESS_SPAN_NM,
    THICKNESS_MAX_NM,
    build_n_profiles,
    cache_paths,
    utc_now,
    write_json,
    set_seed,
    MemmapSpectrumDataset,
    data_loader,
    make_input,
    validation_metrics,
    predict_and_evaluate,
    midpoint_metrics,
    write_result_tables,
    plot_outputs,
    write_report,
    compact_metrics,
    RunLogger,
    Heartbeat,
    TrainArgs,
    torch_save,
    torch_load,
    write_csv,
    count_trainable_parameters,
)
from b4w_model import FiveLayerB4WGatedFPN as Model

N_SHARDS = 10


# ═══════════════════════════════════════════════════════════════
# 分片内存数据集
# ═══════════════════════════════════════════════════════════════

class ShardedInMemoryDataset(Dataset):
    """加载单个 shard 到 RAM，提供标准 Dataset 接口。"""

    def __init__(self, shards_dir: Path, shard_idx: int):
        shard_dir = shards_dir / f"shard_{shard_idx:02d}"
        self.reflectance = torch.from_numpy(
            np.load(str(shard_dir / "reflectance.npy")).copy()
        )
        thickness_nm = np.load(str(shard_dir / "thickness_nm.npy"))
        self.target_norm = torch.from_numpy(
            ((thickness_nm - THICKNESS_MIN_NM) / THICKNESS_SPAN_NM).astype(np.float32).copy()
        )

    def __len__(self) -> int:
        return self.reflectance.shape[0]

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        return self.reflectance[index], self.target_norm[index]


# ═══════════════════════════════════════════════════════════════
# 分片训练循环
# ═══════════════════════════════════════════════════════════════

def train_sharded(
    *,
    args: TrainArgs,
    root: Path,
    cache_dir: Path,
    shards_dir: Path,
    cache_manifest: dict[str, Any],
    wavelength_physical: Tensor,
    n_profiles: Tensor,
    device: torch.device,
    logger: RunLogger,
    heartbeat: Heartbeat,
    resume: bool,
    run_smoke: bool,
) -> None:
    """分片训练：每个 epoch 随机轮询 10 个 shard，每个 shard 全载入 RAM。"""

    paths = cache_paths(cache_dir)
    validation_dataset = MemmapSpectrumDataset(
        paths["validation_reflectance"], paths["validation_thickness"], args.validation_size
    )
    test_dataset = MemmapSpectrumDataset(
        paths["test_reflectance"], paths["test_thickness"], args.test_size
    )
    external_dataset = MemmapSpectrumDataset(
        paths["external_clean_reflectance"], paths["external_clean_thickness"], args.external_size
    )

    set_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    model = Model(output_dim=TEN_LAYERS).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    wavelength_channel = torch.linspace(-1.0, 1.0, WAVELENGTH_POINTS, device=device).unsqueeze(0)

    run_config = {
        "code_version": _rt.CODE_VERSION,
        "model": "b6_gated_fpn_sharded",
        "model_parameters": count_trainable_parameters(model),
        "train_size": args.train_size,
        "validation_size": args.validation_size,
        "test_size": args.test_size,
        "external_size": args.external_size,
        "epochs": args.epochs,
        "microbatch": args.microbatch,
        "gradient_accumulation": args.accumulation,
        "effective_optimizer_batch": args.microbatch * args.accumulation,
        "optimizer": "AdamW",
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "lr_schedule": "cosine_warmup",
        "loss": "normalized thickness MSE only",
        "checkpoint_selection": "minimum validation thickness MAE",
        "num_workers": 0,
        "seed": args.seed,
        "device": str(device),
        "shards": N_SHARDS,
        "shards_dir": str(shards_dir),
        "cache_protocol": cache_manifest["protocol"],
    }
    write_json(root / "run_config.json", run_config)

    # Smoke audit — 使用 10 层模型
    if run_smoke:
        set_seed(12345)
        smoke_model = Model(output_dim=TEN_LAYERS).to(device)
        smoke_opt = torch.optim.AdamW(smoke_model.parameters(), lr=1e-3)
        shard_ds = ShardedInMemoryDataset(shards_dir, 0)
        loader = data_loader(shard_ds, batch_size=min(8, len(shard_ds)), shuffle=False, seed=0, device=device)
        reflectance, target_norm = next(iter(loader))
        x, y = make_input(reflectance, target_norm, wavelength_channel, device)
        before = float(F.mse_loss(smoke_model.forward_normalized(x), y).detach().cpu())
        smoke_opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(smoke_model.forward_normalized(x), y)
        loss.backward()
        finite_grads = all(p.grad is None or torch.isfinite(p.grad).all() for p in smoke_model.parameters())
        nonzero_grads = sum(int(p.grad is not None and torch.count_nonzero(p.grad) > 0) for p in smoke_model.parameters())
        smoke_opt.step()
        after = float(F.mse_loss(smoke_model.forward_normalized(x), y).detach().cpu())
        smoke_ok = torch.isfinite(smoke_model(x)).all() and finite_grads and nonzero_grads > 0 and after < before
        write_json(root / "smoke_audit.json", {
            "model_parameters": count_trainable_parameters(smoke_model),
            "input_shape": list(x.shape), "output_shape": list(smoke_model(x).shape),
            "all_outputs_finite": bool(torch.isfinite(smoke_model(x)).all()),
            "all_gradients_finite": finite_grads, "nonzero_gradient_tensors": nonzero_grads,
            "single_batch_loss_before": before, "single_batch_loss_after_one_step": after,
            "single_batch_loss_decreased": after < before, "pass": smoke_ok,
        })
        logger.log(f"smoke_audit_pass={smoke_ok}")
        del smoke_model, smoke_opt, shard_ds

    checkpoint_path = root / "best_model.pt"
    resume_path = root / "training_resume.pt"
    history_path = root / "training_history.csv"
    history: list[dict[str, Any]] = []
    best_mae, best_epoch, start_epoch, optimizer_steps = float("inf"), 0, 1, 0

    if resume:
        if not resume_path.is_file():
            raise FileNotFoundError("--resume 但没有 training_resume.pt。")
        saved = torch_load(resume_path, device)
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        scaler.load_state_dict(saved["scaler_state"])
        history = list(saved["history"])
        best_mae = float(saved["best_validation_mae_nm"])
        best_epoch = int(saved["best_epoch"])
        start_epoch = int(saved["epoch_completed"]) + 1
        optimizer_steps = int(saved["optimizer_steps"])
        logger.log(f"resume_from_epoch={start_epoch - 1}")
    elif checkpoint_path.exists() or resume_path.exists():
        raise RuntimeError("结果目录已有训练文件；请用 --resume 或换 --results-dir。")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    started = time.perf_counter()
    heartbeat.update(force=True, phase="training_start", epoch=start_epoch - 1,
                     total_epochs=args.epochs, train_size=args.train_size)

    # ── Cosine warmup scheduler ──
    total_steps = args.epochs * N_SHARDS * (1_000_000 // (args.microbatch * args.accumulation))
    warmup_steps = min(total_steps // 10, 2000)
    base_lr = args.learning_rate

    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return base_lr * (step + 1) / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return base_lr * 0.5 * (1.0 + np.cos(np.pi * progress))

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_started = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)

        shard_order = list(range(N_SHARDS))
        rng = random.Random(args.seed + epoch)
        rng.shuffle(shard_order)

        epoch_losses: list[float] = []
        global_batch = 0
        shards_per_epoch = sum(1 for _ in shard_order)

        for shard_pos, shard_idx in enumerate(shard_order):
            # 加载 shard 到 RAM
            t0 = time.perf_counter()
            shard_ds = ShardedInMemoryDataset(shards_dir, shard_idx)
            load_time = time.perf_counter() - t0

            loader = data_loader(
                shard_ds,
                batch_size=args.microbatch,
                shuffle=True,
                seed=args.seed + epoch + shard_idx,
                device=device,
            )

            shard_total = len(loader)
            logger.log(f"  epoch={epoch}/{args.epochs} shard={shard_idx} "
                       f"({shard_pos+1}/{shards_per_epoch}) "
                       f"load={load_time:.1f}s batches={shard_total}")

            for batch_index, (reflectance, target_norm) in enumerate(loader):
                group_start = (batch_index // args.accumulation) * args.accumulation
                group_size = min(args.accumulation, shard_total - group_start)
                x, y = make_input(reflectance, target_norm, wavelength_channel, device)

                with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                    loss = F.mse_loss(model.forward_normalized(x), y)
                    scaled_loss = loss / group_size

                if not torch.isfinite(scaled_loss).all():
                    raise RuntimeError(
                        f"epoch {epoch} shard {shard_idx} batch {batch_index+1}: 非有限损失"
                    )

                scaler.scale(scaled_loss).backward()
                epoch_losses.append(float(loss.detach().cpu()))

                if (batch_index + 1) % args.accumulation == 0 or batch_index + 1 == shard_total:
                    for pg in optimizer.param_groups:
                        pg["lr"] = get_lr(optimizer_steps)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    optimizer_steps += 1

                global_batch += 1

                # 每 500 batch 报告一次进度
                if (batch_index + 1) % 500 == 0 or batch_index == 0:
                    logger.log(
                        f"  shard={shard_idx}({shard_pos+1}/{shards_per_epoch}) "
                        f"batch={batch_index+1}/{shard_total} "
                        f"loss={float(np.mean(epoch_losses[-500:])):.4f} "
                        f"steps={optimizer_steps}"
                    )

            heartbeat.update(
                phase="training", epoch=epoch, total_epochs=args.epochs,
                shard=shard_idx, shard_pos=f"{shard_pos+1}/{shards_per_epoch}",
                batch=f"{shard_total}/{shard_total}", optimizer_steps=optimizer_steps,
            )

            # 释放当前 shard 内存，避免加载下一个时 OOM
            del shard_ds, loader
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # ── 每 epoch 结束：验证 ──
        validation = validation_metrics(
            model=model, dataset=validation_dataset, batch_size=args.eval_batch,
            seed=args.seed, wavelength_channel=wavelength_channel, device=device,
        )
        row = {
            "epoch": epoch,
            "train_loss_normalized_mse": float(np.mean(epoch_losses)),
            "validation_mae_nm": validation["mae_nm"],
            "validation_rmse_nm": validation["rmse_nm"],
            "validation_corr": validation["corr"],
            "validation_std_ratio": validation["std_ratio"],
            "epoch_seconds": time.perf_counter() - epoch_started,
            "optimizer_steps": optimizer_steps,
        }
        history.append(row)

        if validation["mae_nm"] < best_mae:
            best_mae, best_epoch = validation["mae_nm"], epoch
            torch_save(
                {"model": "b6_gated_fpn_sharded", "epoch": epoch,
                 "validation_mae_nm": best_mae, "run_config": run_config,
                 "state_dict": model.state_dict()},
                checkpoint_path,
            )

        write_csv(history_path, history)
        torch_save(
            {"run_config": run_config, "epoch_completed": epoch,
             "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
             "scaler_state": scaler.state_dict(), "history": history,
             "best_validation_mae_nm": best_mae, "best_epoch": best_epoch,
             "optimizer_steps": optimizer_steps},
            resume_path,
        )
        heartbeat.update(force=True, phase="epoch_complete", epoch=epoch,
                         total_epochs=args.epochs, best_epoch=best_epoch,
                         best_validation_mae_nm=best_mae, optimizer_steps=optimizer_steps)
        logger.log(
            f"epoch={epoch}/{args.epochs} train_mse={row['train_loss_normalized_mse']:.6g} "
            f"val_mae_nm={validation['mae_nm']:.4f} best={best_mae:.4f}@{best_epoch}"
        )

    # ── 训练完毕：最终评估 ──
    best = torch_load(checkpoint_path, device)
    model.load_state_dict(best["state_dict"])

    final_validation = validation_metrics(
        model=model, dataset=validation_dataset, batch_size=args.eval_batch,
        seed=args.seed, wavelength_channel=wavelength_channel, device=device,
    )
    test, test_pred, test_truth = predict_and_evaluate(
        model=model, dataset=test_dataset, batch_size=args.eval_batch, seed=args.seed,
        wavelength_channel=wavelength_channel, wavelength_physical=wavelength_physical,
        n_profiles=n_profiles, device=device, heartbeat=heartbeat, phase="test_evaluation",
    )
    external, external_pred, external_truth = predict_and_evaluate(
        model=model, dataset=external_dataset, batch_size=args.eval_batch, seed=args.seed,
        wavelength_channel=wavelength_channel, wavelength_physical=wavelength_physical,
        n_profiles=n_profiles, device=device, heartbeat=heartbeat, phase="external_clean_evaluation",
    )
    test_baseline = midpoint_metrics(test_dataset)
    external_baseline = midpoint_metrics(external_dataset)

    write_result_tables(
        root=root, validation=final_validation, test=test, external=external,
        test_baseline=test_baseline, external_baseline=external_baseline,
        test_prediction=test_pred, test_truth=test_truth,
        external_prediction=external_pred, external_truth=external_truth,
    )
    plot_outputs(root, history, test_pred, test_truth, test)
    write_report(
        root=root, run_config=run_config, validation=final_validation,
        test=test, external=external, test_baseline=test_baseline,
        external_baseline=external_baseline, best_epoch=best_epoch,
    )

    summary = {
        "status": "completed", "completed_utc": utc_now(),
        "best_epoch": best_epoch, "best_validation_mae_nm": best_mae,
        "test": compact_metrics(test), "external_clean": compact_metrics(external),
        "test_midpoint_baseline": compact_metrics(test_baseline),
        "external_midpoint_baseline": compact_metrics(external_baseline),
        "training_seconds": time.perf_counter() - started,
        "optimizer_steps": optimizer_steps,
        "peak_gpu_memory_mib": (
            float(torch.cuda.max_memory_allocated(device) / 1024**2)
            if device.type == "cuda" else 0.0
        ),
        "checkpoint": str(checkpoint_path),
    }
    write_json(root / "summary.json", summary)
    heartbeat.update(force=True, status="completed", phase="completed",
                     epoch=args.epochs, best_epoch=best_epoch,
                     test_mae_nm=test["mae_nm"], external_clean_mae_nm=external["mae_nm"])
    logger.log(f"completed test_mae_nm={test['mae_nm']:.4f} external_clean_mae_nm={external['mae_nm']:.4f}")


# ═══════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="10-layer B6 sharded training")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cache-dir", default=str(PACKAGE_ROOT / "data_cache_10layer_v1_10M"))
    parser.add_argument("--shards-dir", default=str(PACKAGE_ROOT / "data_cache_10layer_v1_10M_shards"))
    parser.add_argument("--results-dir", default=str(PACKAGE_ROOT / "results" / "ten_b6_sharded_10M_seed5101_ep100"))
    parser.add_argument("--train-size", type=int, default=10_000_000)
    parser.add_argument("--validation-size", type=int, default=5_000)
    parser.add_argument("--test-size", type=int, default=10_000)
    parser.add_argument("--external-size", type=int, default=5_000)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--microbatch", type=int, default=256)
    parser.add_argument("--accumulation", type=int, default=2)
    parser.add_argument("--eval-batch", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=5101)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        args.train_size = 128
        args.validation_size = 32
        args.test_size = 64
        args.external_size = 32
        args.epochs = 2
        args.microbatch = 8
        args.accumulation = 2
        args.eval_batch = 16
        args.cache_dir = str(PACKAGE_ROOT / "_smoke_cache_10layer")
        PACKAGE_ROOT_2 = Path("C:/Users/Administrator/Desktop/five_layer_b6_only_portable_v1")
        args.shards_dir = str(PACKAGE_ROOT_2 / "_smoke_shards")
        # 为 smoke 快速创建小 shards
        import os
        smoke_src = PACKAGE_ROOT_2 / "_smoke_cache_10layer"
        os.makedirs(args.shards_dir, exist_ok=True)
        sd = Path(args.shards_dir) / "shard_00"
        sd.mkdir(exist_ok=True)
        import shutil
        if not (sd / "reflectance.npy").exists():
            shutil.copy(smoke_src / "train_reflectance.npy", sd / "reflectance.npy")
            shutil.copy(smoke_src / "train_thickness_nm.npy", sd / "thickness_nm.npy")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if str(device) == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    logger = RunLogger(results_dir)
    heartbeat = Heartbeat(results_dir)

    try:
        set_seed(args.seed)
        wavelength_np = np.linspace(WAVELENGTH_MIN_NM, WAVELENGTH_MAX_NM, WAVELENGTH_POINTS, dtype=np.float32)
        wavelength_physical = torch.from_numpy(wavelength_np).to(device)
        n_profiles = build_n_profiles(wavelength_np, device)

        cache_dir = Path(args.cache_dir)
        cache_manifest = json.loads((cache_dir / "dataset_manifest.json").read_text(encoding="utf-8"))

        heartbeat.update(force=True, phase="preparing_data", device=str(device))

        train_args = TrainArgs(
            model_key="b6_gated_fpn",
            train_size=args.train_size,
            validation_size=args.validation_size,
            test_size=args.test_size,
            external_size=args.external_size,
            epochs=args.epochs,
            microbatch=args.microbatch,
            accumulation=args.accumulation,
            learning_rate=args.learning_rate,
            lr_schedule="cosine_warmup",
            weight_decay=args.weight_decay,
            seed=args.seed,
            eval_batch=args.eval_batch,
        )

        train_sharded(
            args=train_args,
            root=results_dir,
            cache_dir=cache_dir,
            shards_dir=Path(args.shards_dir),
            cache_manifest=cache_manifest,
            wavelength_physical=wavelength_physical,
            n_profiles=n_profiles,
            device=device,
            logger=logger,
            heartbeat=heartbeat,
            resume=args.resume,
            run_smoke=args.smoke,
        )

    except BaseException as error:
        from run_five_layer_b4w import append_failure
        append_failure(results_dir, "main", error)
        heartbeat.update(force=True, status="failed", phase="failed", error=repr(error))
        logger.log(f"FAILED: {error!r}")
        raise


if __name__ == "__main__":
    main()
