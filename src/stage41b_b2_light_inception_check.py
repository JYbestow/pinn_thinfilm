"""Stage41B B2 light Res-Inception candidate: smoke and capacity checks only.

This file deliberately does *not* start a pilot or formal training run.  It
tests whether the lightweight architecture migrated from the teammate project
is wired correctly for the frozen 20-layer Stage41B task before it can be
considered as a separate controlled candidate.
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

from stage41b_large_models import B2LightResInceptionPoolNetwork, count_trainable_parameters
from stage41b_large_resnet_pilot import DATASET, LOW, POINTS, SPAN, SPLIT, frozen_manifest


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "results" / "stage41b_b2_light_inception_candidate_v1"
SEED = 20260721
MICROBATCH = 32
EFFECTIVE_BATCH = 256
MAX_STEPS = 2000
RECORD_EVERY = 25


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows available for {path.name}")
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class Heartbeat:
    """Record progress at most once a minute so a long capacity check is auditable."""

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
    """Read exactly the first frozen train indices; no spectrum is regenerated."""

    frozen_manifest()  # SHA256 and shape audit before touching the data.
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
    """Construct the frozen project input: channel 0=R, channel 1=lambda in [-1, 1]."""

    r = reflectance.to(device=device, dtype=torch.float32, non_blocking=True)
    wavelength = torch.linspace(-1.0, 1.0, POINTS, device=device, dtype=r.dtype)
    return torch.stack((r, wavelength.unsqueeze(0).expand(r.shape[0], -1)), dim=1)


def normalised_mse(prediction_nm: Tensor, target_norm: Tensor) -> Tensor:
    return F.mse_loss((prediction_nm - LOW) / SPAN, target_norm)


@torch.no_grad()
def subset_metrics(
    model: B2LightResInceptionPoolNetwork,
    reflectance: Tensor,
    target_norm: Tensor,
    device: torch.device,
) -> dict[str, float | bool]:
    model.eval()
    prediction_parts: list[Tensor] = []
    for start in range(0, int(reflectance.shape[0]), MICROBATCH):
        prediction_parts.append(model(make_input(reflectance[start : start + MICROBATCH], device)).cpu())
    prediction_nm = torch.cat(prediction_parts)
    target_nm = LOW + SPAN * target_norm.cpu()
    error = prediction_nm - target_nm
    truth_std = float(target_nm.std(unbiased=False))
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
    """Verify shape, gradients, optimiser coverage and checkpoint reload on one real sample."""

    set_seed()
    reflectance, target_norm, indices = load_fixed_subset(1)
    model = B2LightResInceptionPoolNetwork().to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer_params = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    trainable_ids, optimizer_ids = {id(parameter) for parameter in trainable}, {id(parameter) for parameter in optimizer_params}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    x = make_input(reflectance, device)
    y = target_norm.to(device=device, dtype=torch.float32)
    stage_shapes = model.stage_shapes(x)
    optimizer.zero_grad(set_to_none=True)
    prediction_before = model(x)
    loss_before = normalised_mse(prediction_before, y)
    loss_before.backward()
    gradient_tensors = [parameter.grad for parameter in trainable]
    gradients_finite = all(gradient is not None and bool(torch.isfinite(gradient).all()) for gradient in gradient_tensors)
    nonzero_gradients = sum(int(torch.count_nonzero(gradient).item()) for gradient in gradient_tensors if gradient is not None)
    optimizer.step()
    with torch.no_grad():
        loss_after = normalised_mse(model(x), y)

    checkpoint = root / f"smoke_checkpoint_{device.type}.pt"
    with checkpoint.open("wb") as handle:
        torch.save(model.state_dict(), handle)
    restored = B2LightResInceptionPoolNetwork().to(device)
    with checkpoint.open("rb") as handle:
        restored.load_state_dict(torch.load(handle, map_location=device, weights_only=True))
    model.eval()
    restored.eval()
    with torch.no_grad():
        reload_difference = float((model(x) - restored(x)).abs().max())

    row = {
        "model": "B2_light_res_inception_pool",
        "device": str(device),
        "parameters": count_trainable_parameters(model),
        "input_shape": list(x.shape),
        "output_shape": list(prediction_before.shape),
        "stage_shapes": {name: list(shape) for name, shape in stage_shapes.items()},
        "optimizer_parameter_coverage": trainable_ids == optimizer_ids,
        "missing_optimizer_tensors": len(trainable_ids - optimizer_ids),
        "duplicate_optimizer_tensors": len(optimizer_params) - len(optimizer_ids),
        "finite_prediction": bool(torch.isfinite(prediction_before).all()),
        "finite_loss": bool(torch.isfinite(loss_before)),
        "finite_gradients": gradients_finite,
        "nonzero_gradient_elements": nonzero_gradients,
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
            and nonzero_gradients > 0
            and trainable_ids == optimizer_ids
            and reload_difference <= 1e-6
        ),
    }
    del model, restored
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return row


def capacity_one(
    root: Path,
    heartbeat: Heartbeat,
    *,
    mode: str,
    device: torch.device,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Fit one or 256 fixed train samples under the frozen Stage41 capacity criteria."""

    if mode not in {"single", "fixed256"}:
        raise ValueError(f"Unexpected capacity mode: {mode}")
    count = 1 if mode == "single" else EFFECTIVE_BATCH
    threshold = 0.5 if mode == "single" else 3.0
    set_seed()
    reflectance, target_norm, indices = load_fixed_subset(count)
    model = B2LightResInceptionPoolNetwork().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    accumulation = EFFECTIVE_BATCH // MICROBATCH
    history: list[dict[str, Any]] = []
    start_time = time.perf_counter()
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
            loss = normalised_mse(prediction_nm, y_step[begin : begin + MICROBATCH].to(device)) / accumulation
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"{mode} capacity loss became non-finite at step {step}")
            loss.backward()
        optimizer.step()
        heartbeat.update(phase="capacity", model="B2_light_res_inception_pool", mode=mode, step=step)
        if step == 1 or step % RECORD_EVERY == 0 or step == MAX_STEPS:
            current = subset_metrics(model, reflectance, target_norm, device)
            history.append({"mode": mode, "step": step, **current})
            if current["mae_nm"] <= threshold:
                break

    current = history[-1]
    summary = {
        "model": "B2_light_res_inception_pool",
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
        "elapsed_seconds": time.perf_counter() - start_time,
        "peak_gpu_memory_mib": float(torch.cuda.max_memory_allocated(device) / 1024**2) if device.type == "cuda" else 0.0,
        "mae_threshold_nm": threshold,
        "mae_threshold_pass": bool(current["mae_nm"] <= threshold),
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
            "stage": "Stage41B B2 lightweight candidate audit",
            "source": "teammate cnn_v3_light_res_inception_fpn: only its realised lightweight structure",
            "included": [
                "five-branch 1D Res-Inception blocks",
                "dilated branches (d=2, d=4)",
                "four-stage pooled feature aggregation",
                "3168->512->256 projector and six 256-wide residual MLP blocks",
            ],
            "explicitly_excluded": ["physics loss", "weighted SmoothL1", "Mamba", "attention", "TPGU", "formal training"],
            "parameters": count_trainable_parameters(B2LightResInceptionPoolNetwork()),
            "data": manifest,
            "capacity_thresholds": {"single_mae_nm_lte": 0.5, "fixed256_mae_nm_lte": 3.0, "fixed256_std_ratio_gte": 0.5},
        },
    )
    heartbeat = Heartbeat(root)
    heartbeat.update(force=True, phase="start", model="B2_light_res_inception_pool")
    if smoke:
        devices = [torch.device("cpu")]
        if device.type == "cuda":
            devices.append(device)
        smoke_rows = [smoke_one(root, current_device) for current_device in devices]
        write_csv(root / "smoke_audit.csv", smoke_rows)
    if capacity:
        summaries: list[dict[str, Any]] = []
        curves: list[dict[str, Any]] = []
        for mode in ("single", "fixed256"):
            summary, history = capacity_one(root, heartbeat, mode=mode, device=device)
            summaries.append(summary)
            curves.extend(history)
        write_csv(root / "capacity_summary.csv", summaries)
        write_csv(root / "capacity_curve.csv", curves)
        fixed = next(row for row in summaries if row["mode"] == "fixed256")
        single = next(row for row in summaries if row["mode"] == "single")
        decision = {
            "capacity_pass": bool(single["mae_threshold_pass"] and fixed["mae_threshold_pass"] and fixed["std_ratio_pass"]),
            "single": {"mae_nm": single["mae_nm"], "pass": single["mae_threshold_pass"]},
            "fixed256": {"mae_nm": fixed["mae_nm"], "std_ratio": fixed["std_ratio"], "pass": bool(fixed["mae_threshold_pass"] and fixed["std_ratio_pass"])},
            "next_action": "capacity passes: B2 may be proposed for a new separately approved controlled pilot; no pilot started by this script",
            "pilot_started": False,
        }
        write_json(root / "capacity_decision.json", decision)
    heartbeat.update(force=True, phase="complete", model="B2_light_res_inception_pool")
    write_json(root / "run_state.json", {"status": "complete", "time_utc": utc_now(), "pilot_started": False})


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage41B B2 light candidate audit only; never pilot/formal")
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--smoke", action="store_true", help="run CPU and selected-device smoke audits")
    parser.add_argument("--capacity", action="store_true", help="run fixed one/256-sample capacity audits")
    args = parser.parse_args()
    if not args.smoke and not args.capacity:
        parser.error("choose --smoke, --capacity, or both")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    result_dir = Path(args.results_dir)
    if not result_dir.is_absolute():
        result_dir = ROOT / result_dir
    run(result_dir, torch.device("cuda:0" if args.device == "cuda" else "cpu"), smoke=args.smoke, capacity=args.capacity)


if __name__ == "__main__":
    main()
