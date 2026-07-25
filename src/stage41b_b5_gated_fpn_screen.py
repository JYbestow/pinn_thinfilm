"""Stage41B B5 门控真 FPN 的受控 pilot screen。

这是一个手动入口：只有显式传入 ``--prepare`` 或 ``--pilot`` 才会工作。
它固定复现 B2 的 12k/2k、seed=0、50 epoch、effective batch=256、归一化
厚度 MSE 和最小验证 MAE checkpoint 协议；文件中不存在 formal 训练分支。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
from stage41b_large_models import B5TopDownGatedFPNNetwork, count_trainable_parameters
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
RESULTS_ROOT = ROOT / "results" / "stage41b_b5_gated_fpn_screen_v1"
B5_ADMISSION_ROOT = ROOT / "results" / "stage41b_b5_gated_fpn_candidate_v1"
B2_REFERENCE_ROOT = ROOT / "results" / "stage41b_b2_light_inception_pilot_v1"
MODEL_NAME = "B5_top_down_gated_true_fpn"

# 与 B2 pilot 完全相同的固定训练条件。screen 仅改变候选模型本身。
SEED = 0
TRAIN_COUNT = 12_000
VALIDATION_COUNT = 2_000
EPOCHS = 50
MICROBATCH = 8
ACCUMULATION = 32
EFFECTIVE_BATCH = MICROBATCH * ACCUMULATION
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.0

# 这是 B5 相对 B2 的预注册 screen 门槛，不是 formal 解锁逻辑。保持与 B4
# 的 B2-based screen 一致，避免仅因参数多 3 个就改变判断标准。
B2_MAE_IMPROVEMENT_MIN_NM = 0.30
STD_RATIO_DROP_MAX = 0.02
CORR_DROP_MAX = 0.01


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _parse_reference_metrics(row: Dict[str, str], model_name: str) -> Dict[str, Any]:
    names = (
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
    parsed: Dict[str, Any] = {}
    integer_names = {"parameters", "best_epoch", "optimizer_steps"}
    for name in names:
        raw = row.get(name)
        if raw is None or raw == "":
            raise RuntimeError("{} pilot summary is missing {}.".format(model_name, name))
        parsed[name] = int(float(raw)) if name in integer_names else float(raw)
    return parsed


def load_b5_admission_reference() -> Dict[str, Any]:
    """核验 B5 的 smoke 和 frozen fixed256 证据，绝不重跑或覆盖它们。"""

    smoke_path = B5_ADMISSION_ROOT / "smoke_audit.csv"
    decision_path = B5_ADMISSION_ROOT / "capacity_decision.json"
    summary_path = B5_ADMISSION_ROOT / "capacity_summary.csv"
    required = (smoke_path, decision_path, summary_path)
    if not all(path.is_file() for path in required):
        raise FileNotFoundError(
            "B5 admission evidence is required first: run the manual B5 smoke and fixed256 checks."
        )
    smoke_rows = read_csv_rows(smoke_path)
    if not smoke_rows or not all(row.get("pass") == "True" for row in smoke_rows):
        raise RuntimeError("B5 smoke admission is missing or contains a failed row.")
    if not any(row.get("device", "").startswith("cpu") for row in smoke_rows):
        raise RuntimeError("B5 admission needs at least one successful CPU smoke row.")
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    if not decision.get("capacity_pass", False):
        raise RuntimeError("B5 fixed256 capacity gate did not pass.")
    fixed = next(
        (row for row in read_csv_rows(summary_path) if row.get("mode") == "fixed256"), None
    )
    if fixed is None or fixed.get("mae_threshold_pass") != "True" or fixed.get("std_ratio_pass") != "True":
        raise RuntimeError("B5 fixed256 capacity summary is incomplete or failed.")
    return {
        "reference_kind": "completed B5 admission; read-only",
        "source_results_dir": str(B5_ADMISSION_ROOT),
        "source_files": {
            "smoke_audit": str(smoke_path),
            "capacity_decision": str(decision_path),
            "capacity_summary": str(summary_path),
        },
        "source_sha256": {
            "smoke_audit": sha256_file(smoke_path),
            "capacity_decision": sha256_file(decision_path),
            "capacity_summary": sha256_file(summary_path),
        },
        "smoke_pass": True,
        "capacity_pass": True,
        "fixed256": {
            "mae_nm": float(fixed["mae_nm"]),
            "std_ratio": float(fixed["std_ratio"]),
            "effective_batch": int(fixed["effective_batch"]),
        },
    }


def load_b2_reference(
    manifest: Dict[str, Any], train_indices: np.ndarray, validation_indices: np.ndarray
) -> Dict[str, Any]:
    """读取 B2 已完成 pilot，并验证它和 B5 screen 使用同一冻结协议。"""

    config_path = B2_REFERENCE_ROOT / "pilot_config.json"
    summary_path = B2_REFERENCE_ROOT / "pilot_summary.csv"
    if not config_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError("Completed B2 pilot config and summary are required for the B5 screen.")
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
    mismatches = {
        name: {"expected": value, "actual": config.get(name)}
        for name, value in expected.items()
        if config.get(name) != value
    }
    expected_optimizer = {
        "name": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
    }
    if config.get("optimizer") != expected_optimizer:
        mismatches["optimizer"] = {
            "expected": expected_optimizer,
            "actual": config.get("optimizer"),
        }
    train_hash = hashlib.sha256(train_indices.tobytes()).hexdigest()
    validation_hash = hashlib.sha256(validation_indices.tobytes()).hexdigest()
    if config.get("train_indices_sha256") != train_hash:
        mismatches["train_indices_sha256"] = {
            "expected": train_hash,
            "actual": config.get("train_indices_sha256"),
        }
    if config.get("validation_indices_sha256") != validation_hash:
        mismatches["validation_indices_sha256"] = {
            "expected": validation_hash,
            "actual": config.get("validation_indices_sha256"),
        }
    source_manifest = config.get("manifest", {})
    for name in ("dataset_sha256", "split_sha256", "dataset_config_hash", "split_config_hash"):
        if source_manifest.get(name) != manifest.get(name):
            mismatches["manifest." + name] = {
                "expected": manifest.get(name),
                "actual": source_manifest.get(name),
            }
    if mismatches:
        raise RuntimeError("B2 reference does not match the frozen B5 protocol: {}".format(mismatches))
    b2_row = next(
        (row for row in read_csv_rows(summary_path) if row.get("model") == "B2_light_res_inception_pool"),
        None,
    )
    if b2_row is None:
        raise RuntimeError("B2 row is missing from the completed B2 pilot summary.")
    return {
        "reference_kind": "completed B2 pilot; read-only and not retrained by B5 screen",
        "source_results_dir": str(B2_REFERENCE_ROOT),
        "source_files": {"pilot_config": str(config_path), "pilot_summary": str(summary_path)},
        "source_sha256": {
            "pilot_config": sha256_file(config_path),
            "pilot_summary": sha256_file(summary_path),
        },
        "model": "B2_light_res_inception_pool",
        "metrics": _parse_reference_metrics(b2_row, "B2"),
        "verified_shared_protocol": {
            **expected,
            "optimizer": expected_optimizer,
            "train_indices_sha256": train_hash,
            "validation_indices_sha256": validation_hash,
        },
    }


def protocol_text() -> str:
    """将协议单独落盘，避免 pilot 结果脱离其固定条件被引用。"""

    return """# Stage41B B5 门控真 FPN：冻结 B2 pilot screen 协议

本目录只可通过显式 `--prepare`、`--pilot` 或 `--pilot --resume` 操作；没有自动
训练，也没有 formal 分支。B0 和 B2 都是只读的已完成历史参考，不能被本脚本重训、
写入或复制 checkpoint。

## 固定条件

- 训练/验证：冻结 train 12,000、validation 2,000，seed=0；
- 共 50 epoch，不使用 early stopping；microbatch=8、累积 32 次，effective batch=256；
- AdamW，`lr=1e-3`、`weight_decay=0`，`num_workers=0`，无 scheduler；
- 损失仅为归一化厚度 MSE；按最小 validation thickness MAE 保存 checkpoint；
- 不使用 BatchNorm、Dropout、TMM、physics loss 或 formal training。

## B5 特异的准入和 screen 解释

- 运行 pilot 前，必须存在 B5 CPU smoke 的通过记录及固定 256 样本容量通过记录；
- B5 相对只读 B2 需预先满足：MAE 改善 >= 0.30 nm、std ratio 下降 <= 0.02、corr
  下降 <= 0.01，才标记为 `screen_pass_vs_b2`；
- 即使通过，这只是人工复核证据。本脚本不创建、调用或解锁任何 formal 流程。
"""


def prepare(root: Path, device: torch.device) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """验证所有只读前置证据并写入本次 screen 的配置，不训练模型。"""

    manifest = frozen_manifest()
    _, _, train_indices, validation_indices = load_selected_data()
    b0_reference = load_b0_reference(manifest, train_indices, validation_indices)
    b2_reference = load_b2_reference(manifest, train_indices, validation_indices)
    b5_admission = load_b5_admission_reference()
    root.mkdir(parents=True, exist_ok=True)
    write_text(root / "screen_protocol.md", protocol_text())
    write_json(root / "reference_b0_baseline.json", b0_reference)
    write_json(root / "reference_b2_baseline.json", b2_reference)
    write_json(root / "reference_b5_admission.json", b5_admission)
    write_json(
        root / "screen_config.json",
        {
            "stage": "Stage41B B5 gated true FPN controlled screen v1",
            "scope": "B5 screen only; no formal/TMM/physical loss/Stage42/Stage43",
            "candidate": {
                "model": MODEL_NAME,
                "parameters": count_trainable_parameters(B5TopDownGatedFPNNetwork()),
                "architecture": "B2 plus three zero-initialized bounded top-down gate logits",
            },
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
            "optimizer": {
                "name": "AdamW",
                "learning_rate": LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY,
            },
            "scheduler": "none",
            "loss": "normalized thickness MSE only",
            "checkpoint_selection": "minimum validation thickness MAE",
            "early_stopping": "disabled; fixed 50 epochs",
            "device": str(device),
            "manifest": manifest,
            "screen_gate_vs_b2": {
                "mae_improvement_nm_min": B2_MAE_IMPROVEMENT_MIN_NM,
                "std_ratio_drop_max": STD_RATIO_DROP_MAX,
                "corr_drop_max": CORR_DROP_MAX,
            },
            "formal_started": False,
        },
    )
    Heartbeat(root).update(
        force=True, phase="prepared", model=MODEL_NAME, pilot_started=False, formal_started=False
    )
    write_json(
        root / "run_state.json",
        {
            "status": "prepared",
            "time_utc": utc_now(),
            "pilot_started": False,
            "formal_started": False,
        },
    )
    return b0_reference, b2_reference, b5_admission


@torch.no_grad()
def predict_validation(
    model: B5TopDownGatedFPNNetwork,
    dataset: SpectrumDataset,
    wavelength: Tensor,
    device: torch.device,
    heartbeat: Optional[Heartbeat] = None,
    state: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """按 B2 的 float32 validation 路径获得可比的 nm 指标。"""

    model.eval()
    prediction_parts: List[Tensor] = []
    truth_parts: List[Tensor] = []
    for batch_index, (reflectance, target_norm) in enumerate(
        data_loader(dataset, shuffle=False, seed=SEED), start=1
    ):
        x, target_norm = make_input(reflectance, target_norm, wavelength, device)
        prediction_parts.append(model(x).detach().cpu())
        truth_parts.append(target_norm.detach().cpu())
        if heartbeat is not None:
            heartbeat.update(**(state or {}), evaluation_batch=batch_index)
    return (
        torch.cat(prediction_parts).numpy(),
        torch.cat(truth_parts).numpy() * SPAN + LOW,
    )


def train_b5(
    root: Path,
    train_dataset: SpectrumDataset,
    validation_dataset: SpectrumDataset,
    device: torch.device,
    heartbeat: Heartbeat,
    *,
    resume: bool,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """严格按 B2 训练循环运行 B5；只保存 validation MAE 最小的权重。"""

    checkpoint_path = root / "checkpoints" / "pilot_b5_gated_fpn_seed0_best.pt"
    resume_path = root / "training_resume.pt"
    history_path = root / "training_history_b5_gated_fpn.csv"
    decision_path = root / "screen_decision.json"
    if decision_path.exists() and not resume:
        raise RuntimeError("B5 screen is already complete; inspect its decision instead of retraining it.")
    if resume_path.exists() and not resume:
        raise RuntimeError("An interrupted B5 screen exists; pass --resume to continue at an epoch boundary.")

    set_seed(SEED)
    model = B5TopDownGatedFPNNetwork().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history: List[Dict[str, Any]] = []
    start_epoch, best_mae, best_epoch, optimizer_steps = 1, float("inf"), 0, 0
    if resume and resume_path.exists():
        saved = torch_load(resume_path, device)
        if saved.get("model") != MODEL_NAME:
            raise RuntimeError("Resume state belongs to a different screen model.")
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        scaler.load_state_dict(saved["scaler_state"])
        history = list(saved["history"])
        start_epoch = int(saved["epoch_completed"]) + 1
        best_mae = float(saved["best_mae_nm"])
        best_epoch = int(saved["best_epoch"])
        optimizer_steps = int(saved["optimizer_steps"])
    if start_epoch > EPOCHS + 1:
        raise RuntimeError("Resume state is beyond the fixed 50-epoch B5 screen.")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    wavelength = torch.linspace(-1.0, 1.0, POINTS, device=device).unsqueeze(0)
    started = time.perf_counter()
    heartbeat.update(
        force=True,
        phase="screen_start",
        model=MODEL_NAME,
        epoch=start_epoch - 1,
        optimizer_steps=optimizer_steps,
        formal_started=False,
    )
    for epoch in range(start_epoch, EPOCHS + 1):
        epoch_started = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        batch_losses: List[float] = []
        loader = data_loader(train_dataset, shuffle=True, seed=SEED + epoch)
        batch_total = len(loader)
        for batch_index, (reflectance, target_norm) in enumerate(loader):
            # 12,000 / 8 的最后一组为 28 个 microbatch，仍按该组实际大小平均。
            group_start = (batch_index // ACCUMULATION) * ACCUMULATION
            group_size = min(ACCUMULATION, batch_total - group_start)
            x, target_norm = make_input(reflectance, target_norm, wavelength, device)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = normalised_mse(model(x), target_norm)
                scaled_loss = loss / group_size
            if not torch.isfinite(scaled_loss):
                raise RuntimeError(
                    "Non-finite B5 loss at epoch {}, batch {}.".format(epoch, batch_index)
                )
            scaler.scale(scaled_loss).backward()
            batch_losses.append(float(loss.detach().cpu()))
            if (batch_index + 1) % ACCUMULATION == 0 or batch_index + 1 == batch_total:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1
            heartbeat.update(
                phase="screen_train",
                model=MODEL_NAME,
                epoch=epoch,
                batch=batch_index + 1,
                batch_total=batch_total,
                optimizer_steps=optimizer_steps,
                formal_started=False,
            )

        prediction_nm, truth_nm = predict_validation(
            model,
            validation_dataset,
            wavelength,
            device,
            heartbeat,
            {
                "phase": "screen_validation",
                "model": MODEL_NAME,
                "epoch": epoch,
                "optimizer_steps": optimizer_steps,
                "formal_started": False,
            },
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
                    "protocol": {
                        "loss": "normalized thickness MSE only",
                        "checkpoint_selection": "minimum validation thickness MAE",
                    },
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
            phase="screen_epoch_complete",
            model=MODEL_NAME,
            epoch=epoch,
            best_epoch=best_epoch,
            best_validation_mae_nm=best_mae,
            optimizer_steps=optimizer_steps,
            formal_started=False,
        )

    if not checkpoint_path.is_file():
        raise RuntimeError("B5 screen finished without a best-validation-MAE checkpoint.")
    best = torch_load(checkpoint_path, device)
    model.load_state_dict(best["state_dict"])
    prediction_nm, truth_nm = predict_validation(model, validation_dataset, wavelength, device)
    final = metrics(prediction_nm, truth_nm)
    summary: Dict[str, Any] = {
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
        "peak_gpu_memory_mib": (
            float(torch.cuda.max_memory_allocated(device) / 1024**2)
            if device.type == "cuda"
            else 0.0
        ),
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


def screen_gate(reference: Dict[str, Any], candidate: Dict[str, Any]) -> Dict[str, Any]:
    improvement = float(reference["mae_nm"]) - float(candidate["mae_nm"])
    std_drop = float(reference["std_ratio"]) - float(candidate["std_ratio"])
    corr_drop = float(reference["corr"]) - float(candidate["corr"])
    return {
        "mae_improvement_nm": improvement,
        "std_ratio_drop": std_drop,
        "corr_drop": corr_drop,
        "pass": bool(
            improvement >= B2_MAE_IMPROVEMENT_MIN_NM
            and std_drop <= STD_RATIO_DROP_MAX
            and corr_drop <= CORR_DROP_MAX
        ),
    }


def write_outputs(
    root: Path,
    b0_reference: Dict[str, Any],
    b2_reference: Dict[str, Any],
    candidate: Dict[str, Any],
    prediction_nm: np.ndarray,
    truth_nm: np.ndarray,
    validation_indices: np.ndarray,
) -> Dict[str, Any]:
    """输出可复查的对照、逐层和样本级指标，不写入 B0/B2 原目录。"""

    b0_row = {"role": "reference_read_only", "model": "B0", **b0_reference["metrics"]}
    b2_row = {
        "role": "reference_read_only",
        "model": "B2_light_res_inception_pool",
        **b2_reference["metrics"],
    }
    write_csv(root / "screen_summary.csv", [b0_row, b2_row, candidate])
    gate = screen_gate(b2_reference["metrics"], candidate)
    decision = {
        "stage": "Stage41B B5 gated true FPN controlled screen v1",
        "candidate": MODEL_NAME,
        "reference": "B2 completed pilot (read-only)",
        "screen_gate_vs_b2": {
            "thresholds": {
                "mae_improvement_nm_min": B2_MAE_IMPROVEMENT_MIN_NM,
                "std_ratio_drop_max": STD_RATIO_DROP_MAX,
                "corr_drop_max": CORR_DROP_MAX,
            },
            **gate,
        },
        "screen_pass_vs_b2": gate["pass"],
        "formal_started": False,
        "next_action": (
            "manual_review_of_B5_screen_evidence_only"
            if gate["pass"]
            else "retain_B2_as_current_screen_reference"
        ),
    }
    write_json(root / "screen_decision.json", decision)
    detail = metrics(prediction_nm, truth_nm)
    write_csv(
        root / "per_layer_metrics.csv",
        [
            {
                "model": MODEL_NAME,
                "layer": layer + 1,
                "mae_nm": detail["per_layer_mae"][layer],
                "corr": detail["per_layer_corr"][layer],
            }
            for layer in range(LAYERS)
        ],
    )
    sample_mae = detail["sample_mae_nm"]
    if len(sample_mae) != len(validation_indices):
        raise RuntimeError("Validation indices and B5 sample-level metrics have different lengths.")
    write_csv(
        root / "sample_level_metrics.csv",
        [
            {"model": MODEL_NAME, "sample_index": int(index), "sample_mae_nm": value}
            for index, value in zip(validation_indices, sample_mae)
        ],
    )
    write_csv(
        root / "compute_cost.csv",
        [
            {
                key: row.get(key)
                for key in (
                    "role",
                    "model",
                    "parameters",
                    "training_seconds",
                    "optimizer_steps",
                    "microbatch",
                    "effective_optimizer_batch",
                    "peak_gpu_memory_mib",
                )
            }
            for row in (b0_row, b2_row, candidate)
        ],
    )
    return decision


def write_report(
    root: Path,
    b2_reference: Dict[str, Any],
    candidate: Dict[str, Any],
    decision: Dict[str, Any],
) -> None:
    """写一页中文结论，明确它只是 screen 结果而非 formal 结论。"""

    b2 = b2_reference["metrics"]
    gate = decision["screen_gate_vs_b2"]
    text = """# Stage41B B5 门控真 FPN：受控 screen 报告

## 范围

本结果只来自一个冻结 12k/2k、seed=0 的 50 epoch B5 screen。B2 是只读的已完成
参考；本脚本没有启动或实现 formal 训练。

| 模型 | 参数量 | MAE (nm) | RMSE (nm) | corr | std ratio | 最佳 epoch |
|---|---:|---:|---:|---:|---:|---:|
| B2 | {b2_parameters:,} | {b2_mae:.6f} | {b2_rmse:.6f} | {b2_corr:.6f} | {b2_std:.6f} | {b2_epoch} |
| B5 | {b5_parameters:,} | {b5_mae:.6f} | {b5_rmse:.6f} | {b5_corr:.6f} | {b5_std:.6f} | {b5_epoch} |

## 相对 B2 的预注册 screen 门槛

- MAE 改善：{improvement:.6f} nm（要求 >= {mae_min:g} nm）；
- std ratio 下降：{std_drop:.6f}（要求 <= {std_max:g}）；
- corr 下降：{corr_drop:.6f}（要求 <= {corr_max:g}）；
- screen 是否通过：**{passed}**。

下一步：`{next_action}`。即使 screen 通过，也只意味着可以人工复核该证据；本脚本
不包含 formal 路径。
""".format(
        b2_parameters=int(b2["parameters"]),
        b2_mae=float(b2["mae_nm"]),
        b2_rmse=float(b2["rmse_nm"]),
        b2_corr=float(b2["corr"]),
        b2_std=float(b2["std_ratio"]),
        b2_epoch=int(b2["best_epoch"]),
        b5_parameters=int(candidate["parameters"]),
        b5_mae=float(candidate["mae_nm"]),
        b5_rmse=float(candidate["rmse_nm"]),
        b5_corr=float(candidate["corr"]),
        b5_std=float(candidate["std_ratio"]),
        b5_epoch=int(candidate["best_epoch"]),
        improvement=float(gate["mae_improvement_nm"]),
        mae_min=B2_MAE_IMPROVEMENT_MIN_NM,
        std_drop=float(gate["std_ratio_drop"]),
        std_max=STD_RATIO_DROP_MAX,
        corr_drop=float(gate["corr_drop"]),
        corr_max=CORR_DROP_MAX,
        passed=gate["pass"],
        next_action=decision["next_action"],
    )
    write_text(root / "stage41b_b5_screen_report.md", text)


def run_pilot(root: Path, device: torch.device, *, resume: bool) -> Dict[str, Any]:
    """只执行用户显式请求的 B5 screen，不含任何 formal 后续动作。"""

    completed = root / "screen_decision.json"
    if completed.exists() and not resume:
        return json.loads(completed.read_text(encoding="utf-8"))
    b0_reference, b2_reference, _ = prepare(root, device)
    train_dataset, validation_dataset, _, validation_indices = load_selected_data()
    heartbeat = Heartbeat(root)
    candidate, prediction_nm, truth_nm = train_b5(
        root, train_dataset, validation_dataset, device, heartbeat, resume=resume
    )
    decision = write_outputs(
        root,
        b0_reference,
        b2_reference,
        candidate,
        prediction_nm,
        truth_nm,
        validation_indices,
    )
    write_report(root, b2_reference, candidate, decision)
    heartbeat.update(
        force=True,
        phase="screen_complete",
        model=MODEL_NAME,
        screen_pass_vs_b2=decision["screen_pass_vs_b2"],
        formal_started=False,
    )
    write_json(
        root / "run_state.json",
        {
            "status": "screen_complete",
            "time_utc": utc_now(),
            "screen_pass_vs_b2": decision["screen_pass_vs_b2"],
            "formal_started": False,
            "next_action": decision["next_action"],
        },
    )
    return decision


def resolve_device(name: str) -> torch.device:
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable; pass --device cpu intentionally.")
        return torch.device("cuda:0")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage41B B5 controlled screen only; never starts formal training"
    )
    parser.add_argument("--prepare", action="store_true", help="只验证引用并写配置，不训练")
    parser.add_argument("--pilot", action="store_true", help="手动运行固定 50 epoch B5 screen")
    parser.add_argument("--resume", action="store_true", help="从 epoch 边界的中断状态继续 screen")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    if not args.prepare and not args.pilot:
        parser.error("choose --prepare and/or --pilot; no training starts by default")
    if args.resume and not args.pilot:
        parser.error("--resume requires --pilot")
    root = RESULTS_ROOT
    device = resolve_device(args.device)
    root.mkdir(parents=True, exist_ok=True)
    try:
        if args.prepare:
            b0, b2, admission = prepare(root, device)
            print(
                json.dumps(
                    {
                        "prepared": True,
                        "pilot_started": False,
                        "formal_started": False,
                        "b0_reference_mae_nm": b0["metrics"]["mae_nm"],
                        "b2_reference_mae_nm": b2["metrics"]["mae_nm"],
                        "b5_admission_pass": admission["capacity_pass"],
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
                        "screen_pass_vs_b2": decision["screen_pass_vs_b2"],
                        "next_action": decision["next_action"],
                        "formal_started": False,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
    except BaseException as error:
        append_failure(root, "pilot" if args.pilot else "prepare", error)
        write_json(
            root / "run_state.json",
            {"status": "failed", "time_utc": utc_now(), "error": repr(error)},
        )
        raise


if __name__ == "__main__":
    main()
