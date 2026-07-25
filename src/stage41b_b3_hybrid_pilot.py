"""Stage41B B3：B0 编码器 + 轻量 B1 专家解码器的受控 pilot。

只训练 B3。B0 是 `stage41b_large_resnet_pilot_v2` 的只读历史基线：启动时会
校验冻结数据、子集、seed、epoch、batch、AdamW 和监督 MSE 协议完全一致，
不会重跑、覆盖或复制 B0 checkpoint。本文件没有 formal 训练入口。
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
from stage41b_large_models import B3B0B1HybridExpertNetwork, count_trainable_parameters
from stage41b_large_resnet_pilot import (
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
RESULTS_ROOT = ROOT / "results" / "stage41b_b3_hybrid_pilot_v1"
B3_CAPACITY_ROOT = ROOT / "results" / "stage41b_b3_hybrid_candidate_v1"
MODEL_NAME = "B3_b0_b1_hybrid_expert"
PILOT_VERSION = "v1"
SEED = 0
TRAIN_COUNT = 12_000
VALIDATION_COUNT = 2_000
EPOCHS = 50
MICROBATCH = 8
ACCUMULATION = 32
EFFECTIVE_BATCH = MICROBATCH * ACCUMULATION
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.0
MAE_IMPROVEMENT_MIN_NM = 0.5
STD_RATIO_DROP_MAX = 0.02
CORR_DROP_MAX = 0.01


def utc_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_b3_capacity_reference() -> dict[str, Any]:
    """确认 B3 已通过单样本与固定 256 样本能力检查，才允许开始 pilot。"""

    decision_path = B3_CAPACITY_ROOT / "capacity_decision.json"
    summary_path = B3_CAPACITY_ROOT / "capacity_summary.csv"
    if not decision_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError("B3 capacity audit artifacts are required before the pilot can start.")
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    if not decision.get("capacity_pass", False):
        raise RuntimeError("B3 capacity audit did not pass; pilot remains blocked.")
    fixed = next((row for row in read_csv_rows(summary_path) if row.get("mode") == "fixed256"), None)
    if fixed is None or fixed.get("mae_threshold_pass") != "True" or fixed.get("std_ratio_pass") != "True":
        raise RuntimeError("B3 fixed256 capacity evidence is incomplete or failed.")
    return {
        "reference_kind": "completed B3 capacity admission; read-only",
        "source_results_dir": str(B3_CAPACITY_ROOT),
        "source_files": {"capacity_decision": str(decision_path), "capacity_summary": str(summary_path)},
        "source_sha256": {"capacity_decision": file_sha256(decision_path), "capacity_summary": file_sha256(summary_path)},
        "capacity_pass": True,
        "fixed256": {
            "mae_nm": float(fixed["mae_nm"]),
            "std_ratio": float(fixed["std_ratio"]),
            "learning_rate": float(fixed["learning_rate"]),
            "weight_decay": float(fixed["weight_decay"]),
            "effective_batch": int(fixed["effective_batch"]),
        },
    }


def protocol_text() -> str:
    return f"""# Stage41B B3：B0 编码器 + 轻量 B1 专家解码器受控 pilot（{PILOT_VERSION}）

## 范围与比较对象

本目录只训练 `{MODEL_NAME}`。B0 结果来自已完成的 `stage41b_large_resnet_pilot_v2`，
在本程序中是只读历史基线：不会重训、写入、复制 checkpoint 或覆盖既有结果。
本程序没有 formal、TMM、物理损失、Stage42 或 Stage43 的执行路径。

## B3 的明确结构

- **B0 编码器**：四层 Conv1d（2→16→32→64→128）、三次 MaxPool/2，末级特征做
  16/8/4/2/1-bin 自适应均值池化并拼接为 3968 维。
- **桥接层**：3968→1024 Linear+SiLU。
- **轻量 B1 解码器**：12 个互不共享权重的 LayerNorm→1024→384→1024 残差 MLP，
  残差系数 0.1；20 个逐层专家头和 0.1 倍全局校正头。
- **排除项**：B1 的 ResNet-50 主干、BatchNorm、Dropout、TMM 和任何物理损失。

## 与 B0 一致的冻结条件

| 条件 | 固定值 |
|---|---|
| 数据与 split | 同一冻结 cache；启动时校验 SHA256、config hash、索引 hash |
| 训练/验证 | `train_idx[:12000]` / `val_idx[:2000]` |
| seed / epoch | `{SEED}` / 固定 `{EPOCHS}`，无 early stopping |
| 输入/输出 | `[B,2,2048]` → `[B,20]`，范围 `[40,160)` nm |
| batch | microbatch={MICROBATCH}，累积={ACCUMULATION}，有效 batch={EFFECTIVE_BATCH} |
| DataLoader | `num_workers=0` |
| 优化器 | AdamW，lr={LEARNING_RATE:g}，weight decay={WEIGHT_DECAY:g} |
| 损失 | 仅归一化厚度 MSE |
| checkpoint | 最小 validation thickness MAE |

## 决策规则

相对只读 B0 基线，只有同时满足 MAE 改善 ≥{MAE_IMPROVEMENT_MIN_NM:g} nm、std ratio
下降 ≤{STD_RATIO_DROP_MAX:g}、corr 下降 ≤{CORR_DROP_MAX:g}，才可写入“建议人工评审
formal 解锁”。无论是否通过，本程序均不会启动 formal；单 seed pilot 也不能视为最终泛化结论。
"""


def pilot_config(
    manifest: dict[str, Any], train_indices: np.ndarray, validation_indices: np.ndarray, device: torch.device
) -> dict[str, Any]:
    return {
        "stage": f"Stage41B B3 B0+B1 hybrid controlled pilot {PILOT_VERSION}",
        "scope": "B3 pilot only; B0 is a read-only historical reference; no formal, TMM, physical loss, Stage42 or Stage43",
        "candidate": {
            "model": MODEL_NAME,
            "parameters": count_trainable_parameters(B3B0B1HybridExpertNetwork()),
            "architecture": "B0 3968-dim CNN/multiscale-pooling encoder -> 1024 bridge -> 12x B1_50M 1024->384->1024 residual MLP -> 20 B1 expert heads + global correction",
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
        "heartbeat_seconds": 60,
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


def prepare(root: Path, device: torch.device) -> tuple[dict[str, Any], dict[str, Any]]:
    root.mkdir(parents=True, exist_ok=True)
    manifest = frozen_manifest()
    train_dataset, validation_dataset, train_indices, validation_indices = load_selected_data()
    if len(train_dataset) != TRAIN_COUNT or len(validation_dataset) != VALIDATION_COUNT:
        raise RuntimeError("B3 selected subsets do not match the frozen B0 12k/2k protocol.")
    if B0_MICROBATCH != MICROBATCH:
        raise RuntimeError("B3 microbatch no longer matches B0's frozen protocol.")
    b0_reference = load_b0_reference(manifest, train_indices, validation_indices)
    b3_capacity_reference = load_b3_capacity_reference()
    write_text(root / "pilot_protocol_v1.md", protocol_text())
    write_json(root / "pilot_config.json", pilot_config(manifest, train_indices, validation_indices, device))
    write_json(root / "reference_b0_baseline.json", b0_reference)
    write_json(root / "reference_b3_capacity.json", b3_capacity_reference)
    Heartbeat(root).update(force=True, phase="prepared", model=MODEL_NAME, pilot_started=False, formal_started=False)
    write_json(root / "run_state.json", {"status": "prepared", "time_utc": utc_now(), "pilot_started": False, "formal_started": False})
    return b0_reference, b3_capacity_reference


@torch.no_grad()
def predict_validation(
    model: B3B0B1HybridExpertNetwork, dataset: SpectrumDataset, wavelength: Tensor, device: torch.device, heartbeat: Heartbeat | None = None, state: dict[str, Any] | None = None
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


def train_b3(
    root: Path, train_dataset: SpectrumDataset, validation_dataset: SpectrumDataset, device: torch.device, heartbeat: Heartbeat, *, resume: bool
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    checkpoint_path = root / "checkpoints" / f"pilot_{MODEL_NAME}_seed0_best.pt"
    resume_path = root / "training_resume.pt"
    history_path = root / f"training_history_{MODEL_NAME}.csv"
    if (root / "pilot_decision.json").exists() and not resume:
        raise RuntimeError("B3 pilot already completed; inspect its decision instead of starting another run.")
    if resume_path.exists() and not resume:
        raise RuntimeError("An interrupted B3 pilot exists; pass --resume to continue it at an epoch boundary.")

    set_seed(SEED)
    model = B3B0B1HybridExpertNetwork().to(device)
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
        raise RuntimeError("B3 resume state is beyond the fixed 50-epoch protocol.")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    wavelength = torch.linspace(-1.0, 1.0, POINTS, device=device).unsqueeze(0)
    started = time.perf_counter()
    heartbeat.update(force=True, phase="pilot_start", model=MODEL_NAME, epoch=start_epoch - 1, optimizer_steps=optimizer_steps)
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
                raise RuntimeError(f"Non-finite B3 loss at epoch {epoch}, batch {batch_index}.")
            scaler.scale(scaled_loss).backward()
            losses.append(float(loss.detach().cpu()))
            if (batch_index + 1) % ACCUMULATION == 0 or batch_index + 1 == batch_total:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1
            heartbeat.update(phase="pilot_train", model=MODEL_NAME, epoch=epoch, batch=batch_index + 1, batch_total=batch_total, optimizer_steps=optimizer_steps)

        prediction_nm, truth_nm = predict_validation(
            model, validation_dataset, wavelength, device, heartbeat, {"phase": "pilot_validation", "model": MODEL_NAME, "epoch": epoch, "optimizer_steps": optimizer_steps}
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
            torch_save({"model": MODEL_NAME, "epoch": epoch, "validation_mae_nm": best_mae, "state_dict": model.state_dict()}, checkpoint_path)
        write_csv(history_path, history)
        torch_save(
            {"model": MODEL_NAME, "epoch_completed": epoch, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(), "scaler_state": scaler.state_dict(), "history": history, "best_mae_nm": best_mae, "best_epoch": best_epoch, "optimizer_steps": optimizer_steps},
            resume_path,
        )
        heartbeat.update(force=True, phase="pilot_epoch_complete", model=MODEL_NAME, epoch=epoch, best_epoch=best_epoch, best_validation_mae_nm=best_mae, optimizer_steps=optimizer_steps)

    if not checkpoint_path.is_file():
        raise RuntimeError("B3 pilot finished without a best-validation-MAE checkpoint.")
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
    return summary, prediction_nm, truth_nm


def decision_from_metrics(b0_reference: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    baseline = b0_reference["metrics"]
    improvement = float(baseline["mae_nm"]) - float(candidate["mae_nm"])
    std_drop = float(baseline["std_ratio"]) - float(candidate["std_ratio"])
    corr_drop = float(baseline["corr"]) - float(candidate["corr"])
    passed = bool(improvement >= MAE_IMPROVEMENT_MIN_NM and std_drop <= STD_RATIO_DROP_MAX and corr_drop <= CORR_DROP_MAX)
    return {
        "stage": f"Stage41B B3 B0+B1 hybrid controlled pilot {PILOT_VERSION}",
        "baseline": "B0 (completed v2 read-only reference)",
        "candidate": MODEL_NAME,
        "metrics": {"mae_improvement_nm": improvement, "std_ratio_drop": std_drop, "corr_drop": corr_drop},
        "thresholds": {"mae_improvement_nm_min": MAE_IMPROVEMENT_MIN_NM, "std_ratio_drop_max": STD_RATIO_DROP_MAX, "corr_drop_max": CORR_DROP_MAX},
        "pilot_pass": passed,
        "formal_recommended_for": [MODEL_NAME] if passed else [],
        "next_action": "manual_formal_unlock_review" if passed else "do_not_unlock_formal",
        "formal_started": False,
        "reason": "all pre-registered gates met; human decision still required" if passed else "one or more pre-registered gates not met",
    }


def write_outputs(
    root: Path, b0_reference: dict[str, Any], candidate: dict[str, Any], prediction_nm: np.ndarray, truth_nm: np.ndarray, validation_indices: np.ndarray
) -> dict[str, Any]:
    baseline = b0_reference["metrics"]
    baseline_row = {
        "role": "reference_read_only",
        "model": "B0",
        **baseline,
        "microbatch": MICROBATCH,
        "effective_optimizer_batch": EFFECTIVE_BATCH,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "num_workers": 0,
        "checkpoint": "completed B0 v2 best-validation-MAE checkpoint (not copied or modified)",
    }
    write_csv(root / "pilot_summary.csv", [baseline_row, candidate])
    # 将 B0 的只读历史成本与本次 B3 实测成本单独保存，方便后续受控比较。
    # 这里不重新测量 B0，也不修改任何 B0 结果文件。
    write_csv(
        root / "compute_cost.csv",
        [
            {
                "role": "reference_read_only",
                "model": "B0",
                "parameters": baseline_row["parameters"],
                "training_seconds": baseline_row.get("training_seconds"),
                "optimizer_steps": baseline_row.get("optimizer_steps"),
                "microbatch": baseline_row["microbatch"],
                "effective_optimizer_batch": baseline_row["effective_optimizer_batch"],
                "peak_gpu_memory_mib": baseline_row.get("peak_gpu_memory_mib"),
            },
            {
                "role": "candidate_trained",
                "model": candidate["model"],
                "parameters": candidate["parameters"],
                "training_seconds": candidate["training_seconds"],
                "optimizer_steps": candidate["optimizer_steps"],
                "microbatch": candidate["microbatch"],
                "effective_optimizer_batch": candidate["effective_optimizer_batch"],
                "peak_gpu_memory_mib": candidate["peak_gpu_memory_mib"],
            },
        ],
    )
    decision = decision_from_metrics(b0_reference, candidate)
    write_json(root / "pilot_summary.json", {"reference_b0": baseline_row, "candidate_b3": candidate})
    write_json(root / "pilot_decision.json", decision)
    detail = metrics(prediction_nm, truth_nm)
    write_csv(
        root / "per_layer_metrics.csv",
        [{"model": MODEL_NAME, "layer": layer + 1, "mae_nm": detail["per_layer_mae"][layer], "corr": detail["per_layer_corr"][layer]} for layer in range(LAYERS)],
    )
    if len(validation_indices) != len(detail["sample_mae_nm"]):
        raise RuntimeError("Validation index and per-sample metric lengths differ.")
    write_csv(
        root / "sample_level_metrics.csv",
        [{"model": MODEL_NAME, "sample_index": int(index), "sample_mae_nm": value} for index, value in zip(validation_indices, detail["sample_mae_nm"])],
    )
    return decision


def write_report(root: Path, b0_reference: dict[str, Any], candidate: dict[str, Any], decision: dict[str, Any]) -> None:
    b0 = b0_reference["metrics"]
    text = f"""# Stage41B：B3（B0 编码器 + 轻量 B1 专家解码器）受控 pilot 报告

## 范围

本次只训练 B3；B0 数值来自完成的 v2 pilot 的只读引用，未被重训或修改。训练目标仅为归一化厚度 MSE；未使用 TMM、物理损失、制造先验、Tandem、Stage42、Stage43 或 formal。

## 验证集结果

| 角色 | 模型 | 参数量 | MAE (nm) | RMSE (nm) | corr | std ratio | 最佳 epoch |
|---|---|---:|---:|---:|---:|---:|---:|
| 只读基线 | B0 | {int(b0['parameters']):,} | {float(b0['mae_nm']):.6f} | {float(b0['rmse_nm']):.6f} | {float(b0['corr']):.6f} | {float(b0['std_ratio']):.6f} | {int(b0['best_epoch'])} |
| 本次训练 | {MODEL_NAME} | {int(candidate['parameters']):,} | {float(candidate['mae_nm']):.6f} | {float(candidate['rmse_nm']):.6f} | {float(candidate['corr']):.6f} | {float(candidate['std_ratio']):.6f} | {int(candidate['best_epoch'])} |

## 决策

- B3 相对 B0 的 MAE 改善：{decision['metrics']['mae_improvement_nm']:.6f} nm（门槛 ≥ {MAE_IMPROVEMENT_MIN_NM:g} nm）。
- std ratio 下降：{decision['metrics']['std_ratio_drop']:.6f}（门槛 ≤ {STD_RATIO_DROP_MAX:g}）。
- corr 下降：{decision['metrics']['corr_drop']:.6f}（门槛 ≤ {CORR_DROP_MAX:g}）。
- pilot 是否通过：**{decision['pilot_pass']}**；下一步：`{decision['next_action']}`。

即使通过，本脚本也没有启动 formal。单 seed pilot 只能作为解锁 formal 的候选证据，不能声称最终泛化结论。
"""
    write_text(root / "stage41b_b3_pilot_report.md", text)


def run_pilot(root: Path, device: torch.device, *, resume: bool) -> dict[str, Any]:
    completed = root / "pilot_decision.json"
    if completed.exists() and not resume:
        return json.loads(completed.read_text(encoding="utf-8"))
    b0_reference, _ = prepare(root, device)
    train_dataset, validation_dataset, _, validation_indices = load_selected_data()
    heartbeat = Heartbeat(root)
    candidate, prediction_nm, truth_nm = train_b3(root, train_dataset, validation_dataset, device, heartbeat, resume=resume)
    decision = write_outputs(root, b0_reference, candidate, prediction_nm, truth_nm, validation_indices)
    write_report(root, b0_reference, candidate, decision)
    heartbeat.update(force=True, phase="pilot_complete", model=MODEL_NAME, pilot_pass=decision["pilot_pass"], formal_started=False)
    write_json(root / "run_state.json", {"status": "pilot_complete", "time_utc": utc_now(), "pilot_pass": decision["pilot_pass"], "formal_started": False, "next_action": decision["next_action"]})
    return decision


def finalize_existing(root: Path) -> dict[str, Any]:
    """仅补写派生产物，不训练、不恢复训练，也不接触 checkpoint。"""

    summary_path = root / "pilot_summary.json"
    decision_path = root / "pilot_decision.json"
    if not summary_path.is_file() or not decision_path.is_file():
        raise FileNotFoundError("Completed pilot_summary.json and pilot_decision.json are required to finalize artifacts.")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    b0_reference = {"metrics": summary["reference_b0"]}
    candidate = summary["candidate_b3"]
    # Reuse the same cost schema as a normal completion, without regenerating
    # prediction metrics or touching training state.
    baseline = b0_reference["metrics"]
    write_csv(
        root / "compute_cost.csv",
        [
            {"role": "reference_read_only", "model": "B0", "parameters": baseline["parameters"], "training_seconds": baseline.get("training_seconds"), "optimizer_steps": baseline.get("optimizer_steps"), "microbatch": baseline.get("microbatch"), "effective_optimizer_batch": baseline.get("effective_optimizer_batch"), "peak_gpu_memory_mib": baseline.get("peak_gpu_memory_mib")},
            {"role": "candidate_trained", "model": candidate["model"], "parameters": candidate["parameters"], "training_seconds": candidate["training_seconds"], "optimizer_steps": candidate["optimizer_steps"], "microbatch": candidate["microbatch"], "effective_optimizer_batch": candidate["effective_optimizer_batch"], "peak_gpu_memory_mib": candidate["peak_gpu_memory_mib"]},
        ],
    )
    write_report(root, b0_reference, candidate, decision)
    return decision


def resolve_device(name: str) -> torch.device:
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable; pass --device cpu only intentionally.")
        return torch.device("cuda:0")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage41B B3 controlled pilot only; never starts formal")
    parser.add_argument("--prepare", action="store_true", help="validate frozen references and write only metadata")
    parser.add_argument("--pilot", action="store_true", help="run the fixed 50-epoch B3 pilot")
    parser.add_argument("--resume", action="store_true", help="resume an interrupted B3 pilot at an epoch boundary")
    parser.add_argument("--finalize-existing", action="store_true", help="write only missing derived artifacts for a completed B3 pilot")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    if not args.prepare and not args.pilot and not args.finalize_existing:
        parser.error("choose --prepare, --pilot, or --finalize-existing; no training starts by default")
    if args.resume and not args.pilot:
        parser.error("--resume requires --pilot")
    if args.finalize_existing and (args.prepare or args.pilot or args.resume):
        parser.error("--finalize-existing is intentionally standalone and never starts training")
    root = RESULTS_ROOT
    device = resolve_device(args.device)
    try:
        if args.prepare:
            b0_reference, b3_capacity = prepare(root, device)
            print(json.dumps({"prepared": True, "pilot_started": False, "formal_started": False, "b0_reference_mae_nm": b0_reference["metrics"]["mae_nm"], "b3_capacity_pass": b3_capacity["capacity_pass"]}, ensure_ascii=False), flush=True)
        if args.pilot:
            decision = run_pilot(root, device, resume=args.resume)
            print(json.dumps({"pilot_pass": decision["pilot_pass"], "next_action": decision["next_action"], "formal_started": False}, ensure_ascii=False), flush=True)
        if args.finalize_existing:
            decision = finalize_existing(root)
            print(json.dumps({"finalized_existing": True, "pilot_pass": decision["pilot_pass"], "formal_started": False}, ensure_ascii=False), flush=True)
    except BaseException as error:
        append_failure(root, "pilot" if args.pilot else "prepare", error)
        write_json(root / "run_state.json", {"status": "failed", "time_utc": utc_now(), "error": repr(error)})
        raise


if __name__ == "__main__":
    main()
