"""Stage41B B4: controlled B2 width/depth admission checks only.

This program never starts a pilot or formal run.  It only confirms that each
new B4 architecture can fit fixed frozen samples and has valid gradients before
it is allowed into the separately controlled pilot screen.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from stage41b_b2_light_inception_check import (
    EFFECTIVE_BATCH,
    MAX_STEPS,
    MICROBATCH,
    RECORD_EVERY,
    Heartbeat,
    load_fixed_subset,
    make_input,
    normalised_mse,
    set_seed,
    subset_metrics,
    write_csv,
    write_json,
)
from stage41b_large_models import (
    B4_SCALE_CONFIGS,
    B4ScaledResInceptionPoolNetwork,
    count_trainable_parameters,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "results" / "stage41b_b4_scaling_candidate_v1"
VARIANTS = tuple(B4_SCALE_CONFIGS)


def model_name(variant: str) -> str:
    return B4_SCALE_CONFIGS[variant].name


def smoke_one(root: Path, variant: str, device: torch.device) -> dict[str, Any]:
    """Run shape, optimizer, gradient, reload and one-step-loss checks."""

    set_seed()
    reflectance, target_norm, indices = load_fixed_subset(1)
    model = B4ScaledResInceptionPoolNetwork(variant).to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer_params = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    trainable_ids = {id(parameter) for parameter in trainable}
    optimizer_ids = {id(parameter) for parameter in optimizer_params}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    x = make_input(reflectance, device)
    y = target_norm.to(device=device, dtype=torch.float32)
    stage_shapes = model.stage_shapes(x)
    optimizer.zero_grad(set_to_none=True)
    prediction_before = model(x)
    loss_before = normalised_mse(prediction_before, y)
    loss_before.backward()
    gradients = [parameter.grad for parameter in trainable]
    gradients_finite = all(gradient is not None and bool(torch.isfinite(gradient).all()) for gradient in gradients)
    nonzero_gradient_elements = sum(
        int(torch.count_nonzero(gradient).item()) for gradient in gradients if gradient is not None
    )
    optimizer.step()
    with torch.no_grad():
        loss_after = normalised_mse(model(x), y)

    checkpoint_path = root / f"smoke_checkpoint_{variant}_{device.type}.pt"
    with checkpoint_path.open("wb") as handle:
        torch.save(model.state_dict(), handle)
    restored = B4ScaledResInceptionPoolNetwork(variant).to(device)
    with checkpoint_path.open("rb") as handle:
        restored.load_state_dict(torch.load(handle, map_location=device, weights_only=True))
    model.eval()
    restored.eval()
    with torch.no_grad():
        reload_difference = float((model(x) - restored(x)).abs().max())

    row = {
        "model": model_name(variant),
        "variant": variant,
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
        "nonzero_gradient_elements": nonzero_gradient_elements,
        "loss_before": float(loss_before.detach()),
        "loss_after_one_step": float(loss_after.detach()),
        "one_step_loss_decreased": bool(loss_after < loss_before),
        "checkpoint_reload_max_abs_nm": reload_difference,
        "checkpoint_reload_pass": reload_difference <= 1e-6,
        "peak_gpu_memory_mib": (
            float(torch.cuda.max_memory_allocated(device) / 1024**2) if device.type == "cuda" else 0.0
        ),
        "sample_index": int(indices[0]),
    }
    row["pass"] = bool(
        row["finite_prediction"]
        and row["finite_loss"]
        and row["finite_gradients"]
        and row["nonzero_gradient_elements"] > 0
        and row["optimizer_parameter_coverage"]
        and row["checkpoint_reload_pass"]
    )
    del model, restored
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return row


def capacity_one(
    heartbeat: Heartbeat,
    *,
    variant: str,
    mode: str,
    device: torch.device,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Fit either one or 256 frozen samples under the existing capacity gate."""

    if mode not in {"single", "fixed256"}:
        raise ValueError(f"Unexpected capacity mode: {mode}")
    count = 1 if mode == "single" else EFFECTIVE_BATCH
    mae_threshold = 0.5 if mode == "single" else 3.0
    set_seed()
    reflectance, target_norm, indices = load_fixed_subset(count)
    model = B4ScaledResInceptionPoolNetwork(variant).to(device)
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
            loss = normalised_mse(
                prediction_nm, y_step[begin : begin + MICROBATCH].to(device)
            ) / accumulation
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"{variant} {mode} loss became non-finite at step {step}")
            loss.backward()
        optimizer.step()
        heartbeat.update(phase="capacity", model=model_name(variant), variant=variant, mode=mode, step=step)
        if step == 1 or step % RECORD_EVERY == 0 or step == MAX_STEPS:
            current = subset_metrics(model, reflectance, target_norm, device)
            history.append({"variant": variant, "mode": mode, "step": step, **current})
            if current["mae_nm"] <= mae_threshold:
                break

    current = history[-1]
    summary = {
        "model": model_name(variant),
        "variant": variant,
        "mode": mode,
        "sample_count": count,
        # load_fixed_subset 已返回 NumPy 索引；直接取其字节，不能再次调用 .numpy()。
        "indices_sha256": hashlib.sha256(indices.tobytes()).hexdigest(),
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
        "peak_gpu_memory_mib": (
            float(torch.cuda.max_memory_allocated(device) / 1024**2) if device.type == "cuda" else 0.0
        ),
        "mae_threshold_nm": mae_threshold,
        "mae_threshold_pass": bool(current["mae_nm"] <= mae_threshold),
        "std_ratio_min": 0.5 if mode == "fixed256" else "not_applicable",
        "std_ratio_pass": bool(current["std_ratio"] >= 0.5) if mode == "fixed256" else True,
        **{key: value for key, value in current.items() if key not in {"variant", "mode"}},
    }
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary, history


def write_manifest(root: Path, variants: tuple[str, ...]) -> None:
    designs = []
    for variant in variants:
        config = B4_SCALE_CONFIGS[variant]
        model = B4ScaledResInceptionPoolNetwork(variant)
        designs.append(
            {
                "variant": variant,
                "model": config.name,
                "parameters": count_trainable_parameters(model),
                "stem_channels": config.stem_channels,
                "stage_channels": list(config.stage_channels),
                "stage_blocks": list(config.stage_blocks),
                "projection_channels": config.projection_channels,
                "projector_hidden_dim": config.projector_hidden_dim,
                "regression_hidden_dim": config.regression_hidden_dim,
                "regression_blocks": config.regression_blocks,
                "residual_scale": config.residual_scale,
            }
        )
    write_csv(root / "b4_variant_designs.csv", designs)
    write_json(
        root / "candidate_manifest.json",
        {
            "stage": "Stage41B B4 controlled B2 width/depth screening admission",
            "base_model": "B2_light_res_inception_pool (kept unchanged)",
            "variants": designs,
            "shared_frozen_conditions": {
                "input": "[B,2,2048] reflectance + fixed wavelength-position channel",
                "output": "20 independent thicknesses mapped to [40,160) nm",
                "feature_mechanism": "five-branch Res-Inception, d=2/d=4 branches, four-stage pooled aggregation, 99 pool bins",
                "excluded": ["BatchNorm", "Dropout", "TMM", "physics loss", "formal training"],
                "capacity_gate": {"single_mae_nm_lte": 0.5, "fixed256_mae_nm_lte": 3.0, "fixed256_std_ratio_gte": 0.5},
            },
            "screening_rule": "B4_width_depth may only proceed to the 50-epoch pilot if B4_width passes admission and shows a pre-registered positive screening signal; this audit starts no training.",
        },
    )


def run(root: Path, device: torch.device, *, variants: tuple[str, ...], smoke: bool, capacity: bool) -> None:
    root.mkdir(parents=True, exist_ok=True)
    write_manifest(root, variants)
    heartbeat = Heartbeat(root)
    heartbeat.update(force=True, phase="start", variants=list(variants), pilot_started=False, formal_started=False)
    if smoke:
        devices = [torch.device("cpu")]
        if device.type == "cuda":
            devices.append(device)
        rows = [smoke_one(root, variant, current_device) for variant in variants for current_device in devices]
        write_csv(root / "smoke_audit.csv", rows)
    if capacity:
        summaries: list[dict[str, Any]] = []
        curves: list[dict[str, Any]] = []
        for variant in variants:
            for mode in ("single", "fixed256"):
                summary, history = capacity_one(heartbeat, variant=variant, mode=mode, device=device)
                summaries.append(summary)
                curves.extend(history)
        write_csv(root / "capacity_summary.csv", summaries)
        write_csv(root / "capacity_curve.csv", curves)
        decisions = {}
        for variant in variants:
            single = next(row for row in summaries if row["variant"] == variant and row["mode"] == "single")
            fixed = next(row for row in summaries if row["variant"] == variant and row["mode"] == "fixed256")
            decisions[variant] = {
                "capacity_pass": bool(single["mae_threshold_pass"] and fixed["mae_threshold_pass"] and fixed["std_ratio_pass"]),
                "single_mae_nm": single["mae_nm"],
                "fixed256_mae_nm": fixed["mae_nm"],
                "fixed256_std_ratio": fixed["std_ratio"],
            }
        write_json(
            root / "capacity_decision.json",
            {
                "variants": decisions,
                "pilot_started": False,
                "formal_started": False,
                "next_action": "capacity-only evidence; no pilot or formal starts in this script",
            },
        )
    heartbeat.update(force=True, phase="complete", variants=list(variants), pilot_started=False, formal_started=False)
    write_json(
        root / "run_state.json",
        {"status": "complete", "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "pilot_started": False, "formal_started": False},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage41B B4 scaling admission only; never pilot/formal")
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--smoke", action="store_true", help="run CPU and selected-device smoke audits")
    parser.add_argument("--capacity", action="store_true", help="run fixed one/256-sample capacity audits")
    args = parser.parse_args()
    if not args.smoke and not args.capacity:
        parser.error("choose --smoke, --capacity, or both")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    result_dir = Path(args.results_dir)
    if not result_dir.is_absolute():
        result_dir = ROOT / result_dir
    run(
        result_dir,
        torch.device("cuda:0" if args.device == "cuda" else "cpu"),
        variants=tuple(args.variants),
        smoke=args.smoke,
        capacity=args.capacity,
    )


if __name__ == "__main__":
    main()
