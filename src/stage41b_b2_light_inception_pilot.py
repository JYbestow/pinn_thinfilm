"""Stage41B B2 light Res-Inception controlled pilot.

This entry point trains only the new B2 candidate.  B0 is a read-only,
completed reference from the existing Stage41B v2 pilot, rather than a model
that this script can retrain or overwrite.  There is intentionally no formal
training mode: a passing pilot can only write a manual-unlock recommendation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader

from stage41b_large_models import B2LightResInceptionPoolNetwork, count_trainable_parameters
from stage41b_large_resnet_pilot import (
    EFFECTIVE_BATCH as B0_EFFECTIVE_BATCH,
    LAYERS,
    LOW,
    MICROBATCH as B0_MICROBATCH,
    POINTS,
    SPAN,
    SpectrumDataset,
    frozen_manifest,
    load_selected_data,
    make_input,
    metrics,
    normalised_mse,
    set_seed,
)


ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = ROOT / "results" / "stage41b_b2_light_inception_pilot_v1"
B0_REFERENCE_ROOT = ROOT / "results" / "stage41b_large_resnet_pilot_v2"
B2_CAPACITY_REFERENCE_ROOT = ROOT / "results" / "stage41b_b2_light_inception_candidate_v1"

MODEL_NAME = "B2_light_res_inception_pool"
PILOT_VERSION = "v1"
TRAIN_COUNT = 12_000
VALIDATION_COUNT = 2_000
SEED = 0
EPOCHS = 50
MICROBATCH = 8
ACCUMULATION = 32
EFFECTIVE_BATCH = MICROBATCH * ACCUMULATION
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.0
HEARTBEAT_SECONDS = 60.0

# Reuse the B0 v2 pilot's pre-registered comparison gate.  A pass is only a
# recommendation for a human to consider a formal unlock; no formal path is
# implemented in this file.
MAE_IMPROVEMENT_MIN_NM = 0.5
STD_RATIO_DROP_MAX = 0.02
CORR_DROP_MAX = 0.01


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")


def write_json(path: Path, value: Any) -> None:
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(dict.fromkeys(key for row in rows for key in row)) if rows else ["status"]
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def append_failure(root: Path, phase: str, error: BaseException) -> None:
    row = {
        "time_utc": utc_now(),
        "phase": phase,
        "error": repr(error),
        "traceback": traceback.format_exc(),
    }
    path = root / "failure_log.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def torch_save(value: Any, path: Path) -> None:
    """Use an opened handle so Windows Unicode paths work reliably."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        torch.save(value, handle)


def torch_load(path: Path, device: torch.device) -> Any:
    with path.open("rb") as handle:
        return torch.load(handle, map_location=device, weights_only=False)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class Heartbeat:
    """Persist progress at most every 60 seconds during a long pilot."""

    def __init__(self, root: Path, interval_seconds: float = HEARTBEAT_SECONDS) -> None:
        self.root = root
        self.interval_seconds = float(interval_seconds)
        self.last_written = 0.0

    def update(self, *, force: bool = False, **state: Any) -> None:
        now = time.monotonic()
        if not force and now - self.last_written < self.interval_seconds:
            return
        payload = {"time_utc": utc_now(), **state}
        write_json(self.root / "heartbeat.json", payload)
        write_json(self.root / "run_state.json", {"status": "running", **payload})
        self.last_written = now


def data_loader(dataset: SpectrumDataset, *, shuffle: bool, seed: int) -> DataLoader:
    """Match B0's Windows-safe DataLoader: eight samples and no workers."""

    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(
        dataset,
        batch_size=MICROBATCH,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def load_b0_reference(manifest: dict[str, Any], train_indices: np.ndarray, validation_indices: np.ndarray) -> dict[str, Any]:
    """Read and validate B0's completed v2 result without modifying it."""

    config_path = B0_REFERENCE_ROOT / "pilot_config.json"
    summary_path = B0_REFERENCE_ROOT / "pilot_summary.csv"
    protocol_path = B0_REFERENCE_ROOT / "pilot_protocol_v2.md"
    if not all(path.is_file() for path in (config_path, summary_path, protocol_path)):
        raise FileNotFoundError("Completed B0 v2 pilot artifacts are required as the frozen B2 baseline reference.")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    b0_optimizer = config.get("optimizer_by_model", {}).get("B0", {})
    expected = {
        "train_count": TRAIN_COUNT,
        "validation_count": VALIDATION_COUNT,
        "seed": SEED,
        "epochs": EPOCHS,
        "microbatch": MICROBATCH,
        "gradient_accumulation": ACCUMULATION,
        "effective_optimizer_batch": EFFECTIVE_BATCH,
        "optimizer": "AdamW",
        "scheduler": "none",
        "loss": "normalized thickness MSE only",
        "checkpoint_selection": "minimum validation thickness MAE",
    }
    mismatches = {key: {"expected": value, "actual": config.get(key)} for key, value in expected.items() if config.get(key) != value}
    if b0_optimizer != {"learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY}:
        mismatches["B0 optimizer"] = {
            "expected": {"learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY},
            "actual": b0_optimizer,
        }
    current_train_hash = hashlib.sha256(train_indices.tobytes()).hexdigest()
    current_validation_hash = hashlib.sha256(validation_indices.tobytes()).hexdigest()
    if config.get("train_indices_sha256") != current_train_hash:
        mismatches["train_indices_sha256"] = {
            "expected": current_train_hash,
            "actual": config.get("train_indices_sha256"),
        }
    if config.get("validation_indices_sha256") != current_validation_hash:
        mismatches["validation_indices_sha256"] = {
            "expected": current_validation_hash,
            "actual": config.get("validation_indices_sha256"),
        }
    source_manifest = config.get("manifest", {})
    for key in ("dataset_sha256", "split_sha256", "dataset_config_hash", "split_config_hash"):
        if source_manifest.get(key) != manifest.get(key):
            mismatches[f"manifest.{key}"] = {"expected": manifest.get(key), "actual": source_manifest.get(key)}
    if mismatches:
        raise RuntimeError(f"B0 reference does not match the frozen B2 pilot protocol: {mismatches}")

    b0_row = next((row for row in read_csv_rows(summary_path) if row.get("model") == "B0"), None)
    if b0_row is None:
        raise RuntimeError("B0 row is missing from the completed v2 pilot summary.")
    metric_names = (
        "parameters",
        "mae_nm",
        "rmse_nm",
        "normalized_mae",
        "corr",
        "std_ratio",
        "best_validation_mae_nm",
        "best_epoch",
        "training_seconds",
        "optimizer_steps",
    )
    reference_metrics: dict[str, int | float] = {}
    for name in metric_names:
        raw_value = b0_row.get(name)
        if raw_value is None:
            raise RuntimeError(f"B0 pilot summary is missing {name}.")
        reference_metrics[name] = int(float(raw_value)) if name in {"parameters", "best_epoch", "optimizer_steps"} else float(raw_value)
    return {
        "reference_kind": "completed historical B0 baseline; read-only and not retrained by B2 pilot",
        "source_results_dir": str(B0_REFERENCE_ROOT),
        "source_files": {
            "pilot_config": str(config_path),
            "pilot_summary": str(summary_path),
            "pilot_protocol": str(protocol_path),
        },
        "source_sha256": {
            "pilot_config": file_sha256(config_path),
            "pilot_summary": file_sha256(summary_path),
            "pilot_protocol": file_sha256(protocol_path),
        },
        "model": "B0",
        "metrics": reference_metrics,
        "verified_shared_protocol": {
            **expected,
            "optimizer": {"name": "AdamW", **b0_optimizer},
            "train_indices_sha256": current_train_hash,
            "validation_indices_sha256": current_validation_hash,
        },
    }


def load_b2_capacity_reference() -> dict[str, Any]:
    """Use the completed B2 capacity audit as an admission check, never mutate it."""

    decision_path = B2_CAPACITY_REFERENCE_ROOT / "capacity_decision.json"
    summary_path = B2_CAPACITY_REFERENCE_ROOT / "capacity_summary.csv"
    if not decision_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError("Completed B2 capacity artifacts are required before the pilot can start.")
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    if not decision.get("capacity_pass", False):
        raise RuntimeError("B2 capacity audit did not pass; controlled pilot remains blocked.")
    fixed256 = next((row for row in read_csv_rows(summary_path) if row.get("mode") == "fixed256"), None)
    if fixed256 is None or fixed256.get("mae_threshold_pass") != "True" or fixed256.get("std_ratio_pass") != "True":
        raise RuntimeError("B2 fixed256 capacity evidence is incomplete or failed.")
    return {
        "reference_kind": "completed B2 candidate capacity admission; read-only",
        "source_results_dir": str(B2_CAPACITY_REFERENCE_ROOT),
        "source_files": {"capacity_decision": str(decision_path), "capacity_summary": str(summary_path)},
        "source_sha256": {"capacity_decision": file_sha256(decision_path), "capacity_summary": file_sha256(summary_path)},
        "capacity_pass": True,
        "fixed256": {
            "mae_nm": float(fixed256["mae_nm"]),
            "std_ratio": float(fixed256["std_ratio"]),
            "learning_rate": float(fixed256["learning_rate"]),
            "weight_decay": float(fixed256["weight_decay"]),
            "effective_batch": int(fixed256["effective_batch"]),
        },
    }


def pilot_config(
    manifest: dict[str, Any],
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    return {
        "stage": f"Stage41B B2 light Res-Inception controlled pilot {PILOT_VERSION}",
        "scope": "B2 pilot only; B0 is a read-only historical reference; no formal, TMM, physical loss, Stage42 or Stage43",
        "candidate": {
            "model": MODEL_NAME,
            "parameters": count_trainable_parameters(B2LightResInceptionPoolNetwork()),
            "architecture": "24 stem; [32,48,64,96] five-branch Res-Inception stages; pooled 3168->512->256 projector; six 256-wide residual MLP blocks",
            "batch_norm": "none",
            "dropout": "none",
        },
        "reference_model": "B0 from stage41b_large_resnet_pilot_v2 (read-only; not retrained)",
        "train_count": TRAIN_COUNT,
        "validation_count": VALIDATION_COUNT,
        "train_indices_sha256": hashlib.sha256(train_indices.tobytes()).hexdigest(),
        "validation_indices_sha256": hashlib.sha256(validation_indices.tobytes()).hexdigest(),
        "seed": SEED,
        "epochs": EPOCHS,
        "microbatch": MICROBATCH,
        "gradient_accumulation": ACCUMULATION,
        "effective_optimizer_batch": EFFECTIVE_BATCH,
        "num_workers": 0,
        "optimizer": {"name": "AdamW", "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY},
        "scheduler": "none",
        "loss": "normalized thickness MSE only",
        "checkpoint_selection": "minimum validation thickness MAE",
        "early_stopping": "disabled; fixed 50 epochs",
        "heartbeat_seconds": HEARTBEAT_SECONDS,
        "resume": "epoch-boundary training_resume.pt",
        "device": str(device),
        "manifest": manifest,
        "decision_gate": {
            "mae_improvement_vs_B0_nm_min": MAE_IMPROVEMENT_MIN_NM,
            "std_ratio_drop_vs_B0_max": STD_RATIO_DROP_MAX,
            "corr_drop_vs_B0_max": CORR_DROP_MAX,
            "consequence": "manual formal unlock recommendation only; this program cannot start formal",
        },
    }


def protocol_text() -> str:
    return f"""# Stage41B B2 轻量 Res-Inception 受控 pilot：协议锁定 {PILOT_VERSION}

## 范围

本实验只训练新的 `{MODEL_NAME}`。B0 不会在本脚本中重新训练、删除或写入；它是已经完成的 `stage41b_large_resnet_pilot_v2` 的只读基线引用。程序没有 formal 训练入口，即使 pilot 通过也只输出**建议人工解锁 formal**，不会自动启动。

## 与 B0 完全复用的冻结条件

| 项目 | 固定值 |
|---|---|
| 数据与 split | B0 v2 使用的冻结 cache；启动时校验 SHA256、config hash 和选择索引哈希 |
| 训练/验证子集 | `train_idx[:12000]` / `val_idx[:2000]` |
| seed | `{SEED}` |
| 输入/输出 | `[B,2,2048]`（反射率 + `[-1,1]` 波长坐标）/ 20 层厚度 |
| 厚度范围 | `[40,160)` nm |
| epoch | 固定 `{EPOCHS}`；无 early stopping |
| batch | microbatch=`{MICROBATCH}`、梯度累积 `{ACCUMULATION}`、有效 batch=`{EFFECTIVE_BATCH}` |
| DataLoader | `num_workers=0` |
| 优化器 | AdamW，lr=`{LEARNING_RATE:g}`，weight decay=`{WEIGHT_DECAY:g}` |
| 损失 | 仅归一化厚度 MSE |
| checkpoint | 最小 validation thickness MAE |

## B2 准入与比较

B2 的单样本/固定 256 样本能力审计已在相邻只读 candidate 目录完成，并通过有限值、MAE 和 dispersion 门槛。B2 没有 BatchNorm 或 dropout；因此本 pilot 的 microbatch=8 只改变显存切分，累积后的有效优化 batch 仍为 256。

B0 基线从已完成的 v2 pilot 引用，启动时验证其数据、子集、seed、epoch、batch、AdamW `1e-3/0`、损失和 checkpoint 规则均与本协议相同。B2 相对 B0 只有在同时满足：MAE 改善 ≥ `{MAE_IMPROVEMENT_MIN_NM:g}` nm、std ratio 下降 ≤ `{STD_RATIO_DROP_MAX:g}`、corr 下降 ≤ `{CORR_DROP_MAX:g}` 时，才被标记为“建议人工解锁 formal”。

每 60 秒写 heartbeat；每个 epoch 写 `training_resume.pt`、训练历史和最优 checkpoint。所有本实验写入仅位于 `results/stage41b_b2_light_inception_pilot_v1/`。
"""


def prepare_artifacts(root: Path, device: torch.device) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Validate shared frozen inputs and write only non-training pilot metadata."""

    root.mkdir(parents=True, exist_ok=True)
    manifest = frozen_manifest()
    train_dataset, validation_dataset, train_indices, validation_indices = load_selected_data()
    if len(train_dataset) != TRAIN_COUNT or len(validation_dataset) != VALIDATION_COUNT:
        raise RuntimeError("The selected B0 frozen subsets have unexpected sizes.")
    if B0_MICROBATCH != MICROBATCH or B0_EFFECTIVE_BATCH != EFFECTIVE_BATCH:
        raise RuntimeError("B2 pilot constants no longer match the B0 frozen microbatch/effective-batch protocol.")
    b0_reference = load_b0_reference(manifest, train_indices, validation_indices)
    b2_capacity_reference = load_b2_capacity_reference()
    write_text(root / "pilot_protocol_v1.md", protocol_text())
    write_json(root / "pilot_config.json", pilot_config(manifest, train_indices, validation_indices, device))
    write_json(root / "reference_b0_baseline.json", b0_reference)
    write_json(root / "reference_b2_capacity.json", b2_capacity_reference)
    Heartbeat(root).update(force=True, phase="prepared", model=MODEL_NAME, pilot_started=False, formal_started=False)
    write_json(
        root / "run_state.json",
        {
            "status": "prepared",
            "time_utc": utc_now(),
            "pilot_started": False,
            "formal_started": False,
            "results_root": str(root),
        },
    )
    return manifest, b0_reference, b2_capacity_reference


@torch.no_grad()
def predict_validation(
    model: B2LightResInceptionPoolNetwork,
    dataset: SpectrumDataset,
    wavelength: Tensor,
    device: torch.device,
    heartbeat: Heartbeat | None = None,
    state: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate in float32 so validation MAE is independent of AMP rounding."""

    model.eval()
    prediction_parts: list[Tensor] = []
    truth_parts: list[Tensor] = []
    for batch_index, (reflectance, target_norm) in enumerate(data_loader(dataset, shuffle=False, seed=SEED), start=1):
        x, target_norm = make_input(reflectance, target_norm, wavelength, device)
        prediction_parts.append(model(x).detach().cpu())
        truth_parts.append(target_norm.detach().cpu())
        if heartbeat is not None:
            heartbeat.update(**(state or {}), evaluation_batch=batch_index)
    prediction_nm = torch.cat(prediction_parts).numpy()
    truth_nm = torch.cat(truth_parts).numpy() * SPAN + LOW
    return prediction_nm, truth_nm


def train_b2(
    root: Path,
    train_dataset: SpectrumDataset,
    validation_dataset: SpectrumDataset,
    device: torch.device,
    heartbeat: Heartbeat,
    *,
    resume: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]], np.ndarray, np.ndarray]:
    """Train B2 for the fixed 50 epochs, checkpointed by validation MAE."""

    checkpoint_path = root / "checkpoints" / f"pilot_{MODEL_NAME}_seed0_best.pt"
    resume_path = root / "training_resume.pt"
    history_path = root / f"training_history_{MODEL_NAME}.csv"
    decision_path = root / "pilot_decision.json"
    if decision_path.exists() and not resume:
        raise RuntimeError("Pilot already completed; inspect its decision instead of starting another run.")
    if resume_path.exists() and not resume:
        raise RuntimeError("An interrupted pilot exists; pass --resume to continue it at an epoch boundary.")

    set_seed(SEED)
    model = B2LightResInceptionPoolNetwork().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history: list[dict[str, Any]] = []
    start_epoch, best_mae, best_epoch, optimizer_steps = 1, float("inf"), 0, 0
    if resume and resume_path.exists():
        saved = torch_load(resume_path, device)
        if saved.get("model") != MODEL_NAME:
            raise RuntimeError("Resume state belongs to a different pilot model.")
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        scaler.load_state_dict(saved["scaler_state"])
        history = list(saved["history"])
        start_epoch = int(saved["epoch_completed"]) + 1
        best_mae = float(saved["best_mae_nm"])
        best_epoch = int(saved["best_epoch"])
        optimizer_steps = int(saved["optimizer_steps"])
    if start_epoch > EPOCHS + 1:
        raise RuntimeError("Resume state is beyond the fixed 50-epoch protocol.")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    wavelength = torch.linspace(-1.0, 1.0, POINTS, device=device).unsqueeze(0)
    started = time.perf_counter()
    heartbeat.update(force=True, phase="pilot_start", model=MODEL_NAME, epoch=start_epoch - 1, optimizer_steps=optimizer_steps)
    for epoch in range(start_epoch, EPOCHS + 1):
        epoch_started = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        batch_losses: list[float] = []
        loader = data_loader(train_dataset, shuffle=True, seed=SEED + epoch)
        batch_total = len(loader)
        for batch_index, (reflectance, target_norm) in enumerate(loader):
            # The 1,500 microbatches end in a 28-microbatch group.  Scale each
            # member by that same group size so the final optimizer update is
            # an actual average, just as for each full 32-microbatch update.
            group_start = (batch_index // ACCUMULATION) * ACCUMULATION
            group_size = min(ACCUMULATION, batch_total - group_start)
            x, target_norm = make_input(reflectance, target_norm, wavelength, device)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = normalised_mse(model(x), target_norm)
                scaled_loss = loss / group_size
            if not torch.isfinite(scaled_loss):
                raise RuntimeError(f"Non-finite B2 loss at epoch {epoch}, batch {batch_index}.")
            scaler.scale(scaled_loss).backward()
            batch_losses.append(float(loss.detach().cpu()))
            is_update = (batch_index + 1) % ACCUMULATION == 0 or batch_index + 1 == batch_total
            if is_update:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1
            heartbeat.update(
                phase="pilot_train",
                model=MODEL_NAME,
                epoch=epoch,
                batch=batch_index + 1,
                batch_total=batch_total,
                optimizer_steps=optimizer_steps,
            )

        prediction_nm, truth_nm = predict_validation(
            model,
            validation_dataset,
            wavelength,
            device,
            heartbeat,
            {"phase": "pilot_validation", "model": MODEL_NAME, "epoch": epoch, "optimizer_steps": optimizer_steps},
        )
        validation = metrics(prediction_nm, truth_nm)
        row = {
            "epoch": epoch,
            "train_loss_normalized": float(np.mean(batch_losses)),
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
                {
                    "model": MODEL_NAME,
                    "epoch": epoch,
                    "validation_mae_nm": best_mae,
                    "state_dict": model.state_dict(),
                    "protocol": {"loss": "normalized thickness MSE only", "checkpoint_selection": "minimum validation thickness MAE"},
                },
                checkpoint_path,
            )
        write_csv(history_path, history)
        torch_save(
            {
                "model": MODEL_NAME,
                "epoch_completed": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scaler_state": scaler.state_dict(),
                "history": history,
                "best_mae_nm": best_mae,
                "best_epoch": best_epoch,
                "optimizer_steps": optimizer_steps,
            },
            resume_path,
        )
        heartbeat.update(
            force=True,
            phase="pilot_epoch_complete",
            model=MODEL_NAME,
            epoch=epoch,
            best_epoch=best_epoch,
            best_validation_mae_nm=best_mae,
            optimizer_steps=optimizer_steps,
        )

    if not checkpoint_path.is_file():
        raise RuntimeError("B2 pilot finished without a best-validation-MAE checkpoint.")
    best = torch_load(checkpoint_path, device)
    model.load_state_dict(best["state_dict"])
    prediction_nm, truth_nm = predict_validation(model, validation_dataset, wavelength, device)
    final = metrics(prediction_nm, truth_nm)
    summary = {
        "role": "candidate_trained",
        "model": MODEL_NAME,
        "parameters": count_trainable_parameters(model),
        "mae_nm": final["mae_nm"],
        "rmse_nm": final["rmse_nm"],
        "normalized_mae": final["normalized_mae"],
        "corr": final["corr"],
        "std_ratio": final["std_ratio"],
        "best_validation_mae_nm": best_mae,
        "best_epoch": best_epoch,
        "training_seconds": time.perf_counter() - started,
        "optimizer_steps": optimizer_steps,
        "peak_gpu_memory_mib": float(torch.cuda.max_memory_allocated(device) / 1024**2) if device.type == "cuda" else 0.0,
        "microbatch": MICROBATCH,
        "effective_optimizer_batch": EFFECTIVE_BATCH,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "num_workers": 0,
        "checkpoint": str(checkpoint_path),
    }
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary, history, prediction_nm, truth_nm


def decision_from_metrics(b0_reference: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    baseline = b0_reference["metrics"]
    improvement = float(baseline["mae_nm"]) - float(candidate["mae_nm"])
    std_drop = float(baseline["std_ratio"]) - float(candidate["std_ratio"])
    corr_drop = float(baseline["corr"]) - float(candidate["corr"])
    passed = bool(
        improvement >= MAE_IMPROVEMENT_MIN_NM
        and std_drop <= STD_RATIO_DROP_MAX
        and corr_drop <= CORR_DROP_MAX
    )
    return {
        "stage": f"Stage41B B2 light Res-Inception controlled pilot {PILOT_VERSION}",
        "baseline": "B0 (completed v2 read-only reference)",
        "candidate": MODEL_NAME,
        "metrics": {
            "mae_improvement_nm": improvement,
            "std_ratio_drop": std_drop,
            "corr_drop": corr_drop,
        },
        "thresholds": {
            "mae_improvement_nm_min": MAE_IMPROVEMENT_MIN_NM,
            "std_ratio_drop_max": STD_RATIO_DROP_MAX,
            "corr_drop_max": CORR_DROP_MAX,
        },
        "pilot_pass": passed,
        "formal_recommended_for": [MODEL_NAME] if passed else [],
        "next_action": "manual_formal_unlock_review" if passed else "do_not_unlock_formal",
        "formal_started": False,
        "reason": "all pre-registered gates met; human decision still required" if passed else "one or more pre-registered gates not met",
    }


def write_outputs(
    root: Path,
    b0_reference: dict[str, Any],
    candidate: dict[str, Any],
    prediction_nm: np.ndarray,
    truth_nm: np.ndarray,
    validation_indices: np.ndarray,
) -> dict[str, Any]:
    """Export comparison artifacts without regenerating or writing B0 outputs."""

    baseline_metrics = b0_reference["metrics"]
    baseline_row = {
        "role": "reference_read_only",
        "model": "B0",
        **baseline_metrics,
        "microbatch": MICROBATCH,
        "effective_optimizer_batch": EFFECTIVE_BATCH,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "num_workers": 0,
        "checkpoint": "completed B0 v2 best-validation-MAE checkpoint (not copied or modified)",
    }
    write_csv(root / "pilot_summary.csv", [baseline_row, candidate])
    decision = decision_from_metrics(b0_reference, candidate)
    write_json(root / "pilot_summary.json", {"reference_b0": baseline_row, "candidate_b2": candidate})
    write_json(root / "pilot_decision.json", decision)

    detail = metrics(prediction_nm, truth_nm)
    per_layer_rows = [
        {
            "model": MODEL_NAME,
            "layer": layer + 1,
            "mae_nm": detail["per_layer_mae"][layer],
            "corr": detail["per_layer_corr"][layer],
        }
        for layer in range(LAYERS)
    ]
    write_csv(root / "per_layer_metrics.csv", per_layer_rows)
    sample_mae = detail["sample_mae_nm"]
    if len(sample_mae) != len(validation_indices):
        raise RuntimeError("Validation index and per-sample metric lengths differ.")
    write_csv(
        root / "sample_level_metrics.csv",
        [
            {"model": MODEL_NAME, "sample_index": int(sample_index), "sample_mae_nm": value}
            for sample_index, value in zip(validation_indices, sample_mae)
        ],
    )
    return decision


def write_report(root: Path, b0_reference: dict[str, Any], candidate: dict[str, Any], decision: dict[str, Any]) -> None:
    b0 = b0_reference["metrics"]
    lines = [
        "# Stage41B：B2 轻量 Res-Inception 受控 pilot 报告",
        "",
        "## 范围",
        "",
        "本目录只训练 B2。B0 数值来自已经完成的 v2 pilot 的只读基线引用，未被本程序重跑、复制 checkpoint 或写入。训练目标仅为归一化厚度 MSE；未使用 TMM、物理损失、制造先验、Tandem、Stage42、Stage43 或 formal。",
        "",
        "## 验证集结果",
        "",
        "|角色|模型|参数量|MAE (nm)|RMSE (nm)|corr|std ratio|最佳 epoch|",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        f"|只读基线|B0|{int(b0['parameters']):,}|{float(b0['mae_nm']):.6f}|{float(b0['rmse_nm']):.6f}|{float(b0['corr']):.6f}|{float(b0['std_ratio']):.6f}|{int(b0['best_epoch'])}|",
        f"|本次训练|{MODEL_NAME}|{int(candidate['parameters']):,}|{float(candidate['mae_nm']):.6f}|{float(candidate['rmse_nm']):.6f}|{float(candidate['corr']):.6f}|{float(candidate['std_ratio']):.6f}|{int(candidate['best_epoch'])}|",
        "",
        "## 决策",
        "",
        f"- B2 相对 B0 的 MAE 改善：{decision['metrics']['mae_improvement_nm']:.6f} nm（门槛 ≥ {MAE_IMPROVEMENT_MIN_NM:g} nm）。",
        f"- std ratio 下降：{decision['metrics']['std_ratio_drop']:.6f}（门槛 ≤ {STD_RATIO_DROP_MAX:g}）。",
        f"- corr 下降：{decision['metrics']['corr_drop']:.6f}（门槛 ≤ {CORR_DROP_MAX:g}）。",
        f"- pilot 是否通过：**{decision['pilot_pass']}**。",
        f"- 下一步：`{decision['next_action']}`。",
        "",
        "即使所有门槛通过，本脚本也绝不会启动 formal；只有人工明确解锁后才可在独立流程中考虑 formal。单 seed pilot 也不是泛化的最终统计结论。",
    ]
    write_text(root / "stage41b_b2_pilot_report.md", "\n".join(lines) + "\n")


def run_pilot(root: Path, device: torch.device, *, resume: bool) -> dict[str, Any]:
    """Execute only the user-requested B2 50-epoch pilot; no formal branch exists."""

    completed_path = root / "pilot_decision.json"
    if completed_path.exists() and not resume:
        return json.loads(completed_path.read_text(encoding="utf-8"))
    _, b0_reference, _ = prepare_artifacts(root, device)
    train_dataset, validation_dataset, _, validation_indices = load_selected_data()
    heartbeat = Heartbeat(root)
    candidate, _, prediction_nm, truth_nm = train_b2(
        root,
        train_dataset,
        validation_dataset,
        device,
        heartbeat,
        resume=resume,
    )
    decision = write_outputs(root, b0_reference, candidate, prediction_nm, truth_nm, validation_indices)
    write_report(root, b0_reference, candidate, decision)
    heartbeat.update(
        force=True,
        phase="pilot_complete",
        model=MODEL_NAME,
        pilot_pass=decision["pilot_pass"],
        formal_started=False,
    )
    write_json(
        root / "run_state.json",
        {
            "status": "pilot_complete",
            "time_utc": utc_now(),
            "pilot_pass": decision["pilot_pass"],
            "formal_started": False,
            "next_action": decision["next_action"],
        },
    )
    return decision


def resolve_device(name: str) -> torch.device:
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable; explicitly pass --device cpu only for an intentional CPU pilot.")
        return torch.device("cuda:0")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage41B B2 controlled pilot only; never starts formal training")
    parser.add_argument("--prepare", action="store_true", help="validate frozen references and write only protocol/config/reference artifacts")
    parser.add_argument("--pilot", action="store_true", help="run the fixed 50-epoch B2 pilot after explicit user invocation")
    parser.add_argument("--resume", action="store_true", help="resume an interrupted B2 pilot from an epoch-boundary checkpoint")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    if not args.prepare and not args.pilot:
        parser.error("choose --prepare and/or --pilot; no training is started by default")
    if args.resume and not args.pilot:
        parser.error("--resume requires --pilot")

    root = RESULTS_ROOT
    device = resolve_device(args.device)
    root.mkdir(parents=True, exist_ok=True)
    try:
        if args.prepare:
            _, b0_reference, b2_capacity_reference = prepare_artifacts(root, device)
            print(
                json.dumps(
                    {
                        "prepared": True,
                        "pilot_started": False,
                        "formal_started": False,
                        "b0_reference_mae_nm": b0_reference["metrics"]["mae_nm"],
                        "b2_capacity_pass": b2_capacity_reference["capacity_pass"],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        if args.pilot:
            decision = run_pilot(root, device, resume=args.resume)
            print(
                json.dumps(
                    {
                        "pilot_pass": decision["pilot_pass"],
                        "next_action": decision["next_action"],
                        "formal_started": False,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
    except BaseException as error:
        append_failure(root, "pilot" if args.pilot else "prepare", error)
        write_json(root / "run_state.json", {"status": "failed", "time_utc": utc_now(), "error": repr(error)})
        raise


if __name__ == "__main__":
    main()
