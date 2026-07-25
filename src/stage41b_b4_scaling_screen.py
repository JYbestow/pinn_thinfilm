"""Stage41B B4: B2-based width/depth pilot screen.

The screen trains one explicitly selected B4 variant under the frozen B0/B2
protocol. It has no formal-training path. The width+depth candidate is blocked
until the width-only screen produces the pre-registered positive signal.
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
from torch import Tensor

from stage41b_b2_light_inception_pilot import (
    Heartbeat,
    append_failure,
    data_loader,
    load_b0_reference,
    torch_load,
    torch_save,
    write_csv,
    write_json,
    write_text,
)
from stage41b_large_models import B4_SCALE_CONFIGS, B4ScaledResInceptionPoolNetwork, count_trainable_parameters
from stage41b_large_resnet_pilot import (
    LAYERS,
    LOW,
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
RESULTS_ROOT = ROOT / "results" / "stage41b_b4_scaling_screen_v1"
B4_CAPACITY_ROOT = ROOT / "results" / "stage41b_b4_scaling_candidate_v1"
B2_REFERENCE_ROOT = ROOT / "results" / "stage41b_b2_light_inception_pilot_v1"

SEED = 0
TRAIN_COUNT = 12_000
VALIDATION_COUNT = 2_000
EPOCHS = 50
MICROBATCH = 8
ACCUMULATION = 32
EFFECTIVE_BATCH = MICROBATCH * ACCUMULATION
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.0

# B4 是 B2 的结构搜索，不应仅因比 B0 好就进入 formal。需先给出相对 B2
# 足够明显的改善，并保持相关性和输出离散程度。
B2_MAE_IMPROVEMENT_MIN_NM = 0.30
STD_RATIO_DROP_MAX = 0.02
CORR_DROP_MAX = 0.01
B0_MAE_IMPROVEMENT_MIN_NM = 0.50


def utc_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_variant(variant: str) -> str:
    normalized = variant.strip().lower()
    if normalized not in B4_SCALE_CONFIGS:
        raise ValueError(f"Unknown B4 variant: {variant!r}")
    return normalized


def variant_root(variant: str) -> Path:
    return RESULTS_ROOT / validate_variant(variant)


def load_b4_capacity_reference(variant: str) -> dict[str, Any]:
    """读取并核验 B4 固定样本准入结果，不重新运行或覆盖它。"""

    decision_path = B4_CAPACITY_ROOT / "capacity_decision.json"
    summary_path = B4_CAPACITY_ROOT / "capacity_summary.csv"
    if not decision_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError("B4 smoke/capacity evidence is required before a pilot can start.")
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    item = decision.get("variants", {}).get(variant)
    if not item or not item.get("capacity_pass", False):
        raise RuntimeError(f"B4 capacity gate did not pass for {variant}.")
    rows = [row for row in read_csv_rows(summary_path) if row.get("variant") == variant]
    fixed = next((row for row in rows if row.get("mode") == "fixed256"), None)
    single = next((row for row in rows if row.get("mode") == "single"), None)
    if fixed is None or single is None or fixed.get("mae_threshold_pass") != "True" or fixed.get("std_ratio_pass") != "True":
        raise RuntimeError(f"Incomplete fixed-sample evidence for {variant}.")
    return {
        "source_results_dir": str(B4_CAPACITY_ROOT),
        "source_files": {"decision": str(decision_path), "summary": str(summary_path)},
        "source_sha256": {"decision": sha256_file(decision_path), "summary": sha256_file(summary_path)},
        "variant": variant,
        "capacity_pass": True,
        "single_mae_nm": float(single["mae_nm"]),
        "fixed256_mae_nm": float(fixed["mae_nm"]),
        "fixed256_std_ratio": float(fixed["std_ratio"]),
    }


def load_b2_reference(
    manifest: dict[str, Any], train_indices: np.ndarray, validation_indices: np.ndarray
) -> dict[str, Any]:
    """确认 B2 的结果确实来自同一冻结协议，而非只按文件名引用。"""

    config_path = B2_REFERENCE_ROOT / "pilot_config.json"
    summary_path = B2_REFERENCE_ROOT / "pilot_summary.csv"
    if not config_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError("Completed B2 pilot config and summary are required for B4 screening.")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    expected = {
        "train_count": TRAIN_COUNT,
        "validation_count": VALIDATION_COUNT,
        "seed": SEED,
        "epochs": EPOCHS,
        "microbatch": MICROBATCH,
        "gradient_accumulation": ACCUMULATION,
        "effective_optimizer_batch": EFFECTIVE_BATCH,
        "num_workers": 0,
        "scheduler": "none",
        "loss": "normalized thickness MSE only",
        "checkpoint_selection": "minimum validation thickness MAE",
    }
    mismatches = {key: {"expected": value, "actual": config.get(key)} for key, value in expected.items() if config.get(key) != value}
    optimizer = config.get("optimizer", {})
    if optimizer != {"name": "AdamW", "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY}:
        mismatches["optimizer"] = {"expected": {"name": "AdamW", "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY}, "actual": optimizer}
    if config.get("train_indices_sha256") != hashlib.sha256(train_indices.tobytes()).hexdigest():
        mismatches["train_indices_sha256"] = "does not match current frozen subset"
    if config.get("validation_indices_sha256") != hashlib.sha256(validation_indices.tobytes()).hexdigest():
        mismatches["validation_indices_sha256"] = "does not match current frozen subset"
    for key in ("dataset_sha256", "split_sha256", "dataset_config_hash", "split_config_hash"):
        if config.get("manifest", {}).get(key) != manifest.get(key):
            mismatches[f"manifest.{key}"] = {"expected": manifest.get(key), "actual": config.get("manifest", {}).get(key)}
    if mismatches:
        raise RuntimeError(f"B2 reference violates the frozen B4 screen protocol: {mismatches}")
    candidate = next((row for row in read_csv_rows(summary_path) if row.get("model") == "B2_light_res_inception_pool"), None)
    baseline = next((row for row in read_csv_rows(summary_path) if row.get("model") == "B0"), None)
    if candidate is None or baseline is None:
        raise RuntimeError("B2 summary must contain both B0 and B2 rows.")
    numeric = ("parameters", "mae_nm", "rmse_nm", "normalized_mae", "corr", "std_ratio", "best_validation_mae_nm", "best_epoch", "training_seconds", "optimizer_steps")
    return {
        "source_results_dir": str(B2_REFERENCE_ROOT),
        "source_files": {"config": str(config_path), "summary": str(summary_path)},
        "source_sha256": {"config": sha256_file(config_path), "summary": sha256_file(summary_path)},
        "metrics": {key: (int(candidate[key]) if key in {"parameters", "best_epoch", "optimizer_steps"} else float(candidate[key])) for key in numeric},
        "b0_metrics": {key: (int(baseline[key]) if key in {"parameters", "best_epoch", "optimizer_steps"} else float(baseline[key])) for key in numeric},
    }


def previous_width_signal() -> dict[str, Any]:
    """组合候选只在 W 对 B2 有正向信号时才允许启动。"""

    path = variant_root("b4_width") / "screen_decision.json"
    if not path.is_file():
        raise RuntimeError("b4_width_depth is blocked until b4_width has a completed screen decision.")
    decision = json.loads(path.read_text(encoding="utf-8"))
    if not decision.get("screen_pass_vs_b2", False):
        raise RuntimeError("b4_width_depth is blocked because b4_width did not pass the B2 screen gate.")
    return {"source": str(path), "sha256": sha256_file(path), "screen_pass_vs_b2": True}


def protocol_text(variant: str) -> str:
    config = B4_SCALE_CONFIGS[variant]
    return f"""# Stage41B B4：{config.name} 受控 pilot screen

## 研究问题

本 screen 只检验 B2 的 CNN/FPN 宽度、深度是否仍有可重复的验证集增益。B2、B0 仅以只读历史结果作参照；本目录不重训、复制、覆盖它们的 checkpoint。

## 固定条件

- 冻结 cache/split，`train_idx[:12000]`、`val_idx[:2000]`；
- seed=0、50 epoch、microbatch=8、梯度累积=32、有效 batch=256；
- AdamW `lr=1e-3, weight_decay=0`；`num_workers=0`；
- 仅归一化厚度 MSE；最小 validation MAE checkpoint；无 early stopping；
- 无 BatchNorm、Dropout、TMM、物理损失或 formal 训练路径。

## 当前结构

- stem={config.stem_channels}；stage channels={list(config.stage_channels)}；blocks={list(config.stage_blocks)}；
- stage projection={config.projection_channels}，仍使用 B2 的 99 个池化 bins；
- projector=`{config.projection_channels * 99}->{config.projector_hidden_dim}->{config.regression_hidden_dim}`；
- `{config.regression_blocks}` 个 `{config.regression_hidden_dim}` 宽 residual MLP，scale={config.residual_scale:g}。

## 预注册筛选门槛

相对只读 B2，需同时满足：MAE 改善 ≥{B2_MAE_IMPROVEMENT_MIN_NM:g} nm、std ratio 下降 ≤{STD_RATIO_DROP_MAX:g}、corr 下降 ≤{CORR_DROP_MAX:g}。此外还必须通过原 B0 formal 解锁门槛。即使通过，本脚本也只写“建议人工评审”，绝不启动 formal。
"""


def prepare(root: Path, variant: str, device: torch.device) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    frozen = frozen_manifest()
    # B0/B2 reference verifiers both need the exact frozen index arrays, not
    # the already materialised Dataset objects.
    _, _, train_indices, validation_indices = load_selected_data()
    b0_reference = load_b0_reference(frozen, train_indices, validation_indices)
    b2_reference = load_b2_reference(frozen, train_indices, validation_indices)
    capacity_reference = load_b4_capacity_reference(variant)
    predecessor = previous_width_signal() if variant == "b4_width_depth" else None
    root.mkdir(parents=True, exist_ok=True)
    write_text(root / "screen_protocol.md", protocol_text(variant))
    write_json(root / "reference_b0_baseline.json", b0_reference)
    write_json(root / "reference_b2_baseline.json", b2_reference)
    write_json(root / "reference_b4_capacity.json", capacity_reference)
    if predecessor is not None:
        write_json(root / "reference_b4_width_signal.json", predecessor)
    config = B4_SCALE_CONFIGS[variant]
    write_json(
        root / "screen_config.json",
        {
            "stage": "Stage41B B4 controlled B2 scaling screen v1",
            "scope": "B4 screen only; no formal/TMM/physical loss/Stage42/Stage43",
            "variant": variant,
            "architecture": {"parameters": count_trainable_parameters(B4ScaledResInceptionPoolNetwork(variant)), **config.__dict__},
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
            "device": str(device),
            "manifest": frozen,
            "screen_gate_vs_b2": {"mae_improvement_nm_min": B2_MAE_IMPROVEMENT_MIN_NM, "std_ratio_drop_max": STD_RATIO_DROP_MAX, "corr_drop_max": CORR_DROP_MAX},
        },
    )
    return b0_reference, b2_reference, capacity_reference


@torch.no_grad()
def predict_validation(
    model: B4ScaledResInceptionPoolNetwork,
    dataset: SpectrumDataset,
    wavelength: Tensor,
    device: torch.device,
    heartbeat: Heartbeat | None = None,
    state: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    predictions: list[Tensor] = []
    truths: list[Tensor] = []
    for batch_index, (reflectance, target_norm) in enumerate(data_loader(dataset, shuffle=False, seed=SEED), start=1):
        x, y = make_input(reflectance, target_norm, wavelength, device)
        predictions.append(model(x).detach().cpu())
        truths.append(y.detach().cpu())
        if heartbeat is not None:
            heartbeat.update(**(state or {}), evaluation_batch=batch_index)
    return torch.cat(predictions).numpy(), torch.cat(truths).numpy() * SPAN + LOW


def train_variant(
    root: Path,
    variant: str,
    train_dataset: SpectrumDataset,
    validation_dataset: SpectrumDataset,
    device: torch.device,
    heartbeat: Heartbeat,
    *,
    resume: bool,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    model_id = B4_SCALE_CONFIGS[variant].name
    checkpoint_path = root / "checkpoints" / f"pilot_{model_id}_seed0_best.pt"
    resume_path = root / "training_resume.pt"
    history_path = root / "training_history.csv"
    if (root / "screen_decision.json").exists() and not resume:
        raise RuntimeError("This B4 screen is already complete; inspect its decision instead of retraining it.")
    if resume_path.exists() and not resume:
        raise RuntimeError("An interrupted B4 screen exists; pass --resume to continue at an epoch boundary.")

    set_seed(SEED)
    model = B4ScaledResInceptionPoolNetwork(variant).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history: list[dict[str, Any]] = []
    start_epoch, best_mae, best_epoch, optimizer_steps = 1, float("inf"), 0, 0
    if resume and resume_path.exists():
        saved = torch_load(resume_path, device)
        if saved.get("variant") != variant:
            raise RuntimeError("Resume state belongs to a different B4 variant.")
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        scaler.load_state_dict(saved["scaler_state"])
        history = list(saved["history"])
        start_epoch = int(saved["epoch_completed"]) + 1
        best_mae = float(saved["best_mae_nm"])
        best_epoch = int(saved["best_epoch"])
        optimizer_steps = int(saved["optimizer_steps"])
    if start_epoch > EPOCHS + 1:
        raise RuntimeError("Resume state is beyond the fixed 50-epoch B4 screen.")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    wavelength = torch.linspace(-1.0, 1.0, POINTS, device=device).unsqueeze(0)
    started = time.perf_counter()
    heartbeat.update(force=True, phase="screen_start", model=model_id, variant=variant, epoch=start_epoch - 1, optimizer_steps=optimizer_steps)
    for epoch in range(start_epoch, EPOCHS + 1):
        epoch_started = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        losses: list[float] = []
        loader = data_loader(train_dataset, shuffle=True, seed=SEED + epoch)
        batch_total = len(loader)
        for batch_index, (reflectance, target_norm) in enumerate(loader):
            group_start = (batch_index // ACCUMULATION) * ACCUMULATION
            group_size = min(ACCUMULATION, batch_total - group_start)
            x, y = make_input(reflectance, target_norm, wavelength, device)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = normalised_mse(model(x), y)
                scaled_loss = loss / group_size
            if not torch.isfinite(scaled_loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}, batch {batch_index}.")
            scaler.scale(scaled_loss).backward()
            losses.append(float(loss.detach().cpu()))
            if (batch_index + 1) % ACCUMULATION == 0 or batch_index + 1 == batch_total:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1
            heartbeat.update(phase="screen_train", model=model_id, variant=variant, epoch=epoch, batch=batch_index + 1, batch_total=batch_total, optimizer_steps=optimizer_steps)
        prediction_nm, truth_nm = predict_validation(
            model, validation_dataset, wavelength, device, heartbeat,
            {"phase": "screen_validation", "model": model_id, "variant": variant, "epoch": epoch, "optimizer_steps": optimizer_steps},
        )
        validation = metrics(prediction_nm, truth_nm)
        row = {
            "epoch": epoch,
            "train_loss_normalized": float(np.mean(losses)),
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
            torch_save({"model": model_id, "variant": variant, "epoch": epoch, "validation_mae_nm": best_mae, "state_dict": model.state_dict()}, checkpoint_path)
        write_csv(history_path, history)
        torch_save({"variant": variant, "epoch_completed": epoch, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(), "scaler_state": scaler.state_dict(), "history": history, "best_mae_nm": best_mae, "best_epoch": best_epoch, "optimizer_steps": optimizer_steps}, resume_path)
        heartbeat.update(force=True, phase="screen_epoch_complete", model=model_id, variant=variant, epoch=epoch, best_epoch=best_epoch, best_validation_mae_nm=best_mae, optimizer_steps=optimizer_steps)

    best = torch_load(checkpoint_path, device)
    model.load_state_dict(best["state_dict"])
    prediction_nm, truth_nm = predict_validation(model, validation_dataset, wavelength, device)
    final = metrics(prediction_nm, truth_nm)
    summary = {
        "role": "candidate_trained",
        "model": model_id,
        "variant": variant,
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
        "microbatch": MICROBATCH,
        "effective_optimizer_batch": EFFECTIVE_BATCH,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "num_workers": 0,
        "checkpoint": str(checkpoint_path),
        "peak_gpu_memory_mib": float(torch.cuda.max_memory_allocated(device) / 1024**2) if device.type == "cuda" else 0.0,
    }
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary, prediction_nm, truth_nm


def gate(reference: dict[str, Any], candidate: dict[str, Any], mae_min: float) -> dict[str, Any]:
    improvement = float(reference["mae_nm"]) - float(candidate["mae_nm"])
    std_drop = float(reference["std_ratio"]) - float(candidate["std_ratio"])
    corr_drop = float(reference["corr"]) - float(candidate["corr"])
    return {
        "mae_improvement_nm": improvement,
        "std_ratio_drop": std_drop,
        "corr_drop": corr_drop,
        "pass": bool(improvement >= mae_min and std_drop <= STD_RATIO_DROP_MAX and corr_drop <= CORR_DROP_MAX),
    }


def write_outputs(
    root: Path,
    variant: str,
    b0_reference: dict[str, Any],
    b2_reference: dict[str, Any],
    candidate: dict[str, Any],
    prediction_nm: np.ndarray,
    truth_nm: np.ndarray,
    validation_indices: np.ndarray,
) -> dict[str, Any]:
    b0 = b0_reference["metrics"]
    b2 = b2_reference["metrics"]
    b0_row = {"role": "reference_read_only", "model": "B0", **b0}
    b2_row = {"role": "reference_read_only", "model": "B2_light_res_inception_pool", **b2}
    write_csv(root / "screen_summary.csv", [b0_row, b2_row, candidate])
    against_b2 = gate(b2, candidate, B2_MAE_IMPROVEMENT_MIN_NM)
    against_b0 = gate(b0, candidate, B0_MAE_IMPROVEMENT_MIN_NM)
    decision = {
        "stage": "Stage41B B4 B2 width/depth screen v1",
        "variant": variant,
        "candidate": candidate["model"],
        "screen_gate_vs_b2": {"thresholds": {"mae_improvement_nm_min": B2_MAE_IMPROVEMENT_MIN_NM, "std_ratio_drop_max": STD_RATIO_DROP_MAX, "corr_drop_max": CORR_DROP_MAX}, **against_b2},
        "original_formal_gate_vs_b0": {"thresholds": {"mae_improvement_nm_min": B0_MAE_IMPROVEMENT_MIN_NM, "std_ratio_drop_max": STD_RATIO_DROP_MAX, "corr_drop_max": CORR_DROP_MAX}, **against_b0},
        "screen_pass_vs_b2": against_b2["pass"],
        "formal_recommended_for": [candidate["model"]] if against_b2["pass"] and against_b0["pass"] else [],
        "formal_started": False,
        "next_action": "manual_formal_unlock_review" if against_b2["pass"] and against_b0["pass"] else "retain_B2_as_current_formal_candidate",
    }
    write_json(root / "screen_decision.json", decision)
    detail = metrics(prediction_nm, truth_nm)
    write_csv(root / "per_layer_metrics.csv", [{"model": candidate["model"], "variant": variant, "layer": layer + 1, "mae_nm": detail["per_layer_mae"][layer], "corr": detail["per_layer_corr"][layer]} for layer in range(LAYERS)])
    write_csv(root / "sample_level_metrics.csv", [{"model": candidate["model"], "variant": variant, "sample_index": int(index), "sample_mae_nm": value} for index, value in zip(validation_indices, detail["sample_mae_nm"])])
    write_csv(root / "compute_cost.csv", [{key: row.get(key) for key in ("role", "model", "parameters", "training_seconds", "optimizer_steps", "microbatch", "effective_optimizer_batch", "peak_gpu_memory_mib")} for row in (b0_row, b2_row, candidate)])
    return decision


def write_report(root: Path, variant: str, b0_reference: dict[str, Any], b2_reference: dict[str, Any], candidate: dict[str, Any], decision: dict[str, Any]) -> None:
    b0, b2 = b0_reference["metrics"], b2_reference["metrics"]
    b2_gate, b0_gate = decision["screen_gate_vs_b2"], decision["original_formal_gate_vs_b0"]
    text = f"""# Stage41B B4：{candidate['model']} 受控结构筛选报告

## 结论范围

本结果是单 seed、冻结 validation 子集上的结构筛选证据，不是正式泛化结论。B0 与 B2 都是只读历史参考；没有启动 formal。

| 模型 | 参数量 | MAE (nm) | corr | std ratio | 最佳 epoch |
|---|---:|---:|---:|---:|---:|
| B0 | {int(b0['parameters']):,} | {float(b0['mae_nm']):.6f} | {float(b0['corr']):.6f} | {float(b0['std_ratio']):.6f} | {int(b0['best_epoch'])} |
| B2 | {int(b2['parameters']):,} | {float(b2['mae_nm']):.6f} | {float(b2['corr']):.6f} | {float(b2['std_ratio']):.6f} | {int(b2['best_epoch'])} |
| {candidate['model']} | {int(candidate['parameters']):,} | {float(candidate['mae_nm']):.6f} | {float(candidate['corr']):.6f} | {float(candidate['std_ratio']):.6f} | {int(candidate['best_epoch'])} |

## B2 筛选门槛

- MAE 改善：{b2_gate['mae_improvement_nm']:.6f} nm（要求 ≥{B2_MAE_IMPROVEMENT_MIN_NM:g}）；
- std ratio 下降：{b2_gate['std_ratio_drop']:.6f}（要求 ≤{STD_RATIO_DROP_MAX:g}）；
- corr 下降：{b2_gate['corr_drop']:.6f}（要求 ≤{CORR_DROP_MAX:g}）；
- B2 screen 是否通过：**{b2_gate['pass']}**。

## B0 formal 门槛

- MAE 改善：{b0_gate['mae_improvement_nm']:.6f} nm（要求 ≥{B0_MAE_IMPROVEMENT_MIN_NM:g}）；
- std ratio 下降：{b0_gate['std_ratio_drop']:.6f}（要求 ≤{STD_RATIO_DROP_MAX:g}）；
- corr 下降：{b0_gate['corr_drop']:.6f}（要求 ≤{CORR_DROP_MAX:g}）；
- 下一步：`{decision['next_action']}`。
"""
    write_text(root / "stage41b_b4_screen_report.md", text)


def run_pilot(root: Path, variant: str, device: torch.device, *, resume: bool) -> dict[str, Any]:
    completed = root / "screen_decision.json"
    if completed.exists() and not resume:
        return json.loads(completed.read_text(encoding="utf-8"))
    b0_reference, b2_reference, _ = prepare(root, variant, device)
    train_dataset, validation_dataset, _, validation_indices = load_selected_data()
    heartbeat = Heartbeat(root)
    candidate, prediction_nm, truth_nm = train_variant(root, variant, train_dataset, validation_dataset, device, heartbeat, resume=resume)
    decision = write_outputs(root, variant, b0_reference, b2_reference, candidate, prediction_nm, truth_nm, validation_indices)
    write_report(root, variant, b0_reference, b2_reference, candidate, decision)
    heartbeat.update(force=True, phase="screen_complete", model=candidate["model"], variant=variant, screen_pass_vs_b2=decision["screen_pass_vs_b2"], formal_started=False)
    write_json(root / "run_state.json", {"status": "screen_complete", "time_utc": utc_now(), "variant": variant, "screen_pass_vs_b2": decision["screen_pass_vs_b2"], "formal_started": False, "next_action": decision["next_action"]})
    return decision


def resolve_device(name: str) -> torch.device:
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable.")
        return torch.device("cuda:0")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage41B B4 screen only; never launches formal")
    parser.add_argument("--variant", required=True, choices=tuple(B4_SCALE_CONFIGS))
    parser.add_argument("--prepare", action="store_true", help="validate references and write metadata only")
    parser.add_argument("--pilot", action="store_true", help="run the frozen 50-epoch screen for one B4 variant")
    parser.add_argument("--resume", action="store_true", help="resume an interrupted screen at an epoch boundary")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    if not args.prepare and not args.pilot:
        parser.error("choose --prepare and/or --pilot; no training starts by default")
    if args.resume and not args.pilot:
        parser.error("--resume requires --pilot")
    variant = validate_variant(args.variant)
    root = variant_root(variant)
    device = resolve_device(args.device)
    try:
        if args.prepare:
            b0, b2, capacity = prepare(root, variant, device)
            print(json.dumps({"prepared": True, "variant": variant, "b0_mae_nm": b0["metrics"]["mae_nm"], "b2_mae_nm": b2["metrics"]["mae_nm"], "capacity_pass": capacity["capacity_pass"], "pilot_started": False, "formal_started": False}, ensure_ascii=False), flush=True)
        if args.pilot:
            decision = run_pilot(root, variant, device, resume=args.resume)
            print(json.dumps({"variant": variant, "screen_pass_vs_b2": decision["screen_pass_vs_b2"], "next_action": decision["next_action"], "formal_started": False}, ensure_ascii=False), flush=True)
    except BaseException as error:
        append_failure(root, "pilot" if args.pilot else "prepare", error)
        write_json(root / "run_state.json", {"status": "failed", "time_utc": utc_now(), "variant": variant, "error": repr(error)})
        raise


if __name__ == "__main__":
    main()
