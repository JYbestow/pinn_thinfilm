"""Stage41B B3（B0 编码器 + 轻量 B1 专家解码器）候选审计。

本脚本只做可训练性和固定样本容量检查；不会运行 pilot、formal、TMM 或
物理损失。B3 只有通过这里的单样本和固定 256 样本门槛，才可单独讨论是否
启动与 B0 完全相同的冻结数据 pilot。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from stage41b_large_models import B3B0B1HybridExpertNetwork, count_trainable_parameters
from stage41b_large_resnet_pilot import DATASET, LOW, POINTS, SPAN, SPLIT, frozen_manifest


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "results" / "stage41b_b3_hybrid_candidate_v1"
MODEL_NAME = "B3_b0_b1_hybrid_expert"
SEED = 20260721
MICROBATCH = 32
EFFECTIVE_BATCH = 256
MAX_STEPS = 2_000
RECORD_EVERY = 25


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No rows available for {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


class Heartbeat:
    """容量检查较长时每 60 秒保存一次状态，避免只凭 PID 判断运行情况。"""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.last_write = 0.0

    def update(self, *, force: bool = False, **state: Any) -> None:
        now = time.monotonic()
        if not force and now - self.last_write < 60.0:
            return
        payload = {"time_utc": utc_now(), **state}
        write_json(self.root / "heartbeat.json", payload)
        write_json(self.root / "run_state.json", {"status": "running", **payload})
        self.last_write = now


def set_seed() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False


def load_fixed_subset(count: int) -> tuple[Tensor, Tensor, np.ndarray]:
    """读取固定 train 样本；先审计 SHA256，绝不重新生成光谱。"""

    frozen_manifest()
    with np.load(SPLIT, allow_pickle=False) as splits:
        indices = np.asarray(splits["train_idx"][:count], dtype=np.int64)
    if indices.size != count:
        raise RuntimeError(f"Frozen train split has fewer than {count} samples")
    with np.load(DATASET, allow_pickle=False) as data:
        reflectance = np.asarray(data["reflectance"][indices], dtype=np.float32).copy()
        thickness_nm = np.asarray(data["thickness"][indices], dtype=np.float32).copy()
    if np.any(thickness_nm < LOW) or np.any(thickness_nm >= LOW + SPAN):
        raise RuntimeError("Fixed capacity labels are outside the frozen [40, 160) nm range")
    return torch.from_numpy(reflectance), torch.from_numpy((thickness_nm - LOW) / SPAN), indices


def make_input(reflectance: Tensor, device: torch.device) -> Tensor:
    """项目统一输入：channel 0=反射率，channel 1=归一化波长坐标。"""

    reflectance = reflectance.to(device=device, dtype=torch.float32, non_blocking=True)
    wavelength = torch.linspace(-1.0, 1.0, POINTS, device=device, dtype=reflectance.dtype)
    return torch.stack((reflectance, wavelength.unsqueeze(0).expand(reflectance.shape[0], -1)), dim=1)


def normalized_mse(prediction_nm: Tensor, target_norm: Tensor) -> Tensor:
    return F.mse_loss((prediction_nm - LOW) / SPAN, target_norm)


@torch.no_grad()
def subset_metrics(
    model: B3B0B1HybridExpertNetwork,
    reflectance: Tensor,
    target_norm: Tensor,
    device: torch.device,
) -> dict[str, float | bool]:
    model.eval()
    outputs: list[Tensor] = []
    for start in range(0, int(reflectance.shape[0]), MICROBATCH):
        outputs.append(model(make_input(reflectance[start : start + MICROBATCH], device)).detach().cpu())
    prediction_nm = torch.cat(outputs)
    truth_nm = LOW + SPAN * target_norm.cpu()
    error = prediction_nm - truth_nm
    truth_std = float(truth_nm.std(unbiased=False))
    prediction_std = float(prediction_nm.std(unbiased=False))
    return {
        "mae_nm": float(error.abs().mean()),
        "rmse_nm": float(error.square().mean().sqrt()),
        "normalized_mse": float(F.mse_loss((prediction_nm - LOW) / SPAN, target_norm.cpu())),
        "std_ratio": prediction_std / truth_std if truth_std > 0 else float("nan"),
        "prediction_min_nm": float(prediction_nm.min()),
        "prediction_max_nm": float(prediction_nm.max()),
        "finite": bool(torch.isfinite(prediction_nm).all()),
    }


def smoke_one(root: Path, device: torch.device) -> dict[str, Any]:
    """审计 B3 的 shape、优化器覆盖、梯度、重载与单步损失。"""

    set_seed()
    reflectance, target_norm, indices = load_fixed_subset(1)
    model = B3B0B1HybridExpertNetwork().to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer_parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    trainable_ids = {id(parameter) for parameter in trainable}
    optimizer_ids = {id(parameter) for parameter in optimizer_parameters}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    x = make_input(reflectance, device)
    y = target_norm.to(device=device, dtype=torch.float32)
    stage_shapes = model.stage_shapes(x)
    optimizer.zero_grad(set_to_none=True)
    prediction_before = model(x)
    loss_before = normalized_mse(prediction_before, y)
    loss_before.backward()
    gradients = [parameter.grad for parameter in trainable]
    gradients_finite = all(gradient is not None and bool(torch.isfinite(gradient).all()) for gradient in gradients)
    nonzero_gradient_elements = sum(int(torch.count_nonzero(gradient).item()) for gradient in gradients if gradient is not None)
    optimizer.step()
    with torch.no_grad():
        loss_after = normalized_mse(model(x), y)

    checkpoint = root / f"smoke_checkpoint_{device.type}.pt"
    with checkpoint.open("wb") as handle:
        torch.save(model.state_dict(), handle)
    restored = B3B0B1HybridExpertNetwork().to(device)
    with checkpoint.open("rb") as handle:
        restored.load_state_dict(torch.load(handle, map_location=device, weights_only=True))
    model.eval()
    restored.eval()
    with torch.no_grad():
        reload_difference = float((model(x) - restored(x)).abs().max())

    row = {
        "model": MODEL_NAME,
        "device": str(device),
        "parameters": count_trainable_parameters(model),
        "input_shape": list(x.shape),
        "output_shape": list(prediction_before.shape),
        "stage_shapes": json.dumps({name: list(shape) for name, shape in stage_shapes.items()}),
        "optimizer_parameter_coverage": trainable_ids == optimizer_ids,
        "missing_optimizer_tensors": len(trainable_ids - optimizer_ids),
        "duplicate_optimizer_tensors": len(optimizer_parameters) - len(optimizer_ids),
        "finite_prediction": bool(torch.isfinite(prediction_before).all()),
        "finite_loss": bool(torch.isfinite(loss_before)),
        "finite_gradients": gradients_finite,
        "nonzero_gradient_elements": nonzero_gradient_elements,
        "loss_before": float(loss_before.detach()),
        "loss_after_one_step": float(loss_after.detach()),
        "one_step_loss_decreased": bool(loss_after < loss_before),
        "checkpoint_reload_max_abs_nm": reload_difference,
        "checkpoint_reload_pass": reload_difference <= 1e-6,
        "peak_gpu_memory_mib": float(torch.cuda.max_memory_allocated(device) / 1024**2) if device.type == "cuda" else 0.0,
        "sample_index": int(indices[0]),
        "pass": bool(
            torch.isfinite(prediction_before).all()
            and torch.isfinite(loss_before)
            and gradients_finite
            and nonzero_gradient_elements > 0
            and trainable_ids == optimizer_ids
            and reload_difference <= 1e-6
        ),
    }
    del model, restored
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return row


def capacity_one(
    heartbeat: Heartbeat,
    *,
    mode: str,
    device: torch.device,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """在单样本或固定 256 样本上检验 B3 是否能拟合且不收缩。"""

    if mode not in {"single", "fixed256"}:
        raise ValueError(f"Unexpected capacity mode: {mode}")
    count = 1 if mode == "single" else EFFECTIVE_BATCH
    mae_threshold = 0.5 if mode == "single" else 3.0
    set_seed()
    reflectance, target_norm, indices = load_fixed_subset(count)
    model = B3B0B1HybridExpertNetwork().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    accumulation = EFFECTIVE_BATCH // MICROBATCH
    history: list[dict[str, Any]] = []
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for step in range(1, MAX_STEPS + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        if mode == "single":
            r_step = reflectance.expand(EFFECTIVE_BATCH, -1)
            y_step = target_norm.expand(EFFECTIVE_BATCH, -1)
        else:
            r_step, y_step = reflectance, target_norm
        for begin in range(0, EFFECTIVE_BATCH, MICROBATCH):
            prediction_nm = model(make_input(r_step[begin : begin + MICROBATCH], device))
            loss = normalized_mse(prediction_nm, y_step[begin : begin + MICROBATCH].to(device)) / accumulation
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"{mode} capacity loss became non-finite at step {step}")
            loss.backward()
        optimizer.step()
        heartbeat.update(phase="capacity", model=MODEL_NAME, mode=mode, step=step)
        if step == 1 or step % RECORD_EVERY == 0 or step == MAX_STEPS:
            current = subset_metrics(model, reflectance, target_norm, device)
            history.append({"mode": mode, "step": step, **current})
            if current["mae_nm"] <= mae_threshold:
                break

    current = history[-1]
    summary = {
        "model": MODEL_NAME,
        "mode": mode,
        "sample_count": count,
        "indices_sha256": hashlib.sha256(indices.tobytes()).hexdigest(),
        "first_index": int(indices[0]),
        "last_index": int(indices[-1]),
        "parameters": count_trainable_parameters(model),
        "optimizer": "AdamW",
        "learning_rate": 1e-3,
        "weight_decay": 0.0,
        "microbatch": MICROBATCH,
        "gradient_accumulation_steps": accumulation,
        "effective_batch": EFFECTIVE_BATCH,
        "loss": "normalized thickness MSE only",
        "steps_run": current["step"],
        "max_steps": MAX_STEPS,
        "elapsed_seconds": time.perf_counter() - started,
        "peak_gpu_memory_mib": float(torch.cuda.max_memory_allocated(device) / 1024**2) if device.type == "cuda" else 0.0,
        "mae_threshold_nm": mae_threshold,
        "mae_threshold_pass": bool(current["mae_nm"] <= mae_threshold),
        "std_ratio_min": 0.5 if mode == "fixed256" else "not_applicable",
        "std_ratio_pass": bool(current["std_ratio"] >= 0.5) if mode == "fixed256" else True,
        **{key: value for key, value in current.items() if key != "mode"},
    }
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary, history


def run(root: Path, device: torch.device, *, smoke: bool, capacity: bool) -> None:
    root.mkdir(parents=True, exist_ok=True)
    manifest = frozen_manifest()
    write_json(
        root / "candidate_manifest.json",
        {
            "stage": "Stage41B B3 B0+B1 hybrid candidate audit",
            "model": MODEL_NAME,
            "architecture": {
                "encoder": "B0 TeammateMultiScaleConvBackbone: Conv 2->16->32->64->128 with 16/8/4/2/1 adaptive average pools",
                "bridge": "3968->1024 Linear+SiLU",
                "decoder": "12 independent B1_50M-style LayerNorm -> 1024 -> 384 -> 1024 residual MLP blocks, scale=0.1",
                "heads": "20 independent B1 expert heads plus 0.1-scaled global correction",
                "excluded": ["B1 ResNet-50 backbone", "BatchNorm", "Dropout", "TMM", "physics loss", "formal training"],
            },
            "parameters": count_trainable_parameters(B3B0B1HybridExpertNetwork()),
            "data": manifest,
            "capacity_thresholds": {
                "single_mae_nm_lte": 0.5,
                "fixed256_mae_nm_lte": 3.0,
                "fixed256_std_ratio_gte": 0.5,
            },
        },
    )
    heartbeat = Heartbeat(root)
    heartbeat.update(force=True, phase="start", model=MODEL_NAME)
    if smoke:
        devices = [torch.device("cpu")]
        if device.type == "cuda":
            devices.append(device)
        write_csv(root / "smoke_audit.csv", [smoke_one(root, current_device) for current_device in devices])
    if capacity:
        summaries: list[dict[str, Any]] = []
        curves: list[dict[str, Any]] = []
        for mode in ("single", "fixed256"):
            summary, history = capacity_one(heartbeat, mode=mode, device=device)
            summaries.append(summary)
            curves.extend(history)
        write_csv(root / "capacity_summary.csv", summaries)
        write_csv(root / "capacity_curve.csv", curves)
        single = next(row for row in summaries if row["mode"] == "single")
        fixed = next(row for row in summaries if row["mode"] == "fixed256")
        passed = bool(single["mae_threshold_pass"] and fixed["mae_threshold_pass"] and fixed["std_ratio_pass"])
        write_json(
            root / "capacity_decision.json",
            {
                "capacity_pass": passed,
                "single": {"mae_nm": single["mae_nm"], "pass": single["mae_threshold_pass"]},
                "fixed256": {
                    "mae_nm": fixed["mae_nm"],
                    "std_ratio": fixed["std_ratio"],
                    "pass": bool(fixed["mae_threshold_pass"] and fixed["std_ratio_pass"]),
                },
                "next_action": "capacity passes: B3 may be proposed for a separately approved B0-matched controlled pilot; no pilot started by this script",
                "pilot_started": False,
            },
        )
    heartbeat.update(force=True, phase="complete", model=MODEL_NAME)
    write_json(root / "run_state.json", {"status": "complete", "time_utc": utc_now(), "pilot_started": False})


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage41B B3 hybrid candidate audit only; never starts pilot/formal")
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--smoke", action="store_true", help="run CPU and selected-device smoke audits")
    parser.add_argument("--capacity", action="store_true", help="run one-sample and fixed-256 capacity audits")
    args = parser.parse_args()
    if not args.smoke and not args.capacity:
        parser.error("choose --smoke, --capacity, or both")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    root = Path(args.results_dir)
    if not root.is_absolute():
        root = ROOT / root
    run(root, torch.device("cuda:0" if args.device == "cuda" else "cpu"), smoke=args.smoke, capacity=args.capacity)


if __name__ == "__main__":
    main()
