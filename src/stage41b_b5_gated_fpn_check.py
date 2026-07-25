"""Stage41B B5 门控真 FPN 的准入检查。

本脚本只在用户明确传入 ``--smoke`` 或 ``--capacity`` 时运行。它不会启动
pilot 或 formal，也不会重新生成冻结的 Stage41B 光谱数据；固定样本、输入构造
和容量指标全部复用 B2 已审计的 helper。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
    B2LightResInceptionPoolNetwork,
    B5TopDownGatedFPNNetwork,
    count_trainable_parameters,
)
from stage41b_large_resnet_pilot import frozen_manifest


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "results" / "stage41b_b5_gated_fpn_candidate_v1"
MODEL_NAME = "B5_top_down_gated_true_fpn"
B2_MODEL_NAME = "B2_light_res_inception_pool"
GATE_STATE_KEY = "backbone.top_down_gate_logits"
CAPACITY_MAE_THRESHOLD_NM = 3.0
CAPACITY_STD_RATIO_MIN = 0.5


def _parameter_ids(model: torch.nn.Module) -> Tuple[set, List[Tensor]]:
    """返回可训练参数 id，供 AdamW 覆盖率审计复用。"""

    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    return {id(parameter) for parameter in parameters}, parameters


def _load_b2_weights_into_b5(
    b2: B2LightResInceptionPoolNetwork, b5: B5TopDownGatedFPNNetwork
) -> Dict[str, Any]:
    """只允许 B5 独有的三个 gate 在 strict=False 加载时缺失。

    B5 的卷积、投影和回归头与 B2 同名。这里故意不依赖“同一随机种子看起来
    相同”，而是用 B2 state_dict 直接灌入 B5，再逐项核对所有共享张量。
    """

    b2_state = b2.state_dict()
    incompatibility = b5.load_state_dict(b2_state, strict=False)
    missing_keys = list(incompatibility.missing_keys)
    unexpected_keys = list(incompatibility.unexpected_keys)
    b5_state = b5.state_dict()
    shared_keys = list(b2_state)
    shared_tensors_equal = all(
        name in b5_state and torch.equal(b2_state[name], b5_state[name]) for name in shared_keys
    )
    gate = b5.backbone.top_down_gate_logits.detach()
    return {
        "strict_false_missing_keys": missing_keys,
        "strict_false_unexpected_keys": unexpected_keys,
        "strict_false_missing_only_gate": missing_keys == [GATE_STATE_KEY],
        "strict_false_no_unexpected_keys": not unexpected_keys,
        "shared_state_tensor_count": len(shared_keys),
        "shared_state_tensors_exact": shared_tensors_equal,
        "gate_logits": [float(value) for value in gate.cpu()],
        "gate_logits_are_exact_zero": bool(torch.equal(gate, torch.zeros_like(gate))),
        "bounded_gate_values": [
            float(value) for value in b5.backbone.bounded_top_down_gates().detach().cpu()
        ],
    }


def smoke_one(root: Path, device: torch.device) -> Dict[str, Any]:
    """审计 B2→B5 零门等价、梯度、优化器、保存恢复和一步下降。"""

    set_seed()
    reflectance, target_norm, indices = load_fixed_subset(1)
    b2 = B2LightResInceptionPoolNetwork().to(device)
    b5 = B5TopDownGatedFPNNetwork().to(device)
    shared_weight_audit = _load_b2_weights_into_b5(b2, b5)
    b2_parameters = count_trainable_parameters(b2)
    b5_parameters = count_trainable_parameters(b5)
    parameter_delta = b5_parameters - b2_parameters

    x = make_input(reflectance, device)
    y = target_norm.to(device=device, dtype=torch.float32)
    b2.eval()
    b5.eval()
    with torch.no_grad():
        b2_prediction = b2(x)
        b5_prediction = b5(x)
        zero_gate_difference = float((b2_prediction - b5_prediction).abs().max())
        zero_gate_exact = bool(torch.equal(b2_prediction, b5_prediction))
        b2_stage_shapes = b2.stage_shapes(x)
        b5_stage_shapes = b5.stage_shapes(x)
        # B5 额外报告 pooled_feature；逐级主干 shape 只与 B2 同名项比较。
        b5_shared_stage_shapes = {
            name: shape for name, shape in b5_stage_shapes.items() if name in b2_stage_shapes
        }
        pyramid_shapes = {
            "pyramid1": list(b5.backbone.forward_pyramid_features(x)[0].shape),
            "pyramid2": list(b5.backbone.forward_pyramid_features(x)[1].shape),
            "pyramid3": list(b5.backbone.forward_pyramid_features(x)[2].shape),
            "pyramid4": list(b5.backbone.forward_pyramid_features(x)[3].shape),
        }

    # 只审计 B5 的训练通路；gate 也必须被 AdamW 覆盖且存在有限梯度。
    b5.train()
    optimizer = torch.optim.AdamW(b5.parameters(), lr=1e-3, weight_decay=0.0)
    trainable_ids, trainable = _parameter_ids(b5)
    optimizer_parameters = [
        parameter for group in optimizer.param_groups for parameter in group["params"]
    ]
    optimizer_ids = {id(parameter) for parameter in optimizer_parameters}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    optimizer.zero_grad(set_to_none=True)
    prediction_before = b5(x)
    loss_before = normalised_mse(prediction_before, y)
    loss_before.backward()
    gradients = [parameter.grad for parameter in trainable]
    gradients_finite = all(
        gradient is not None and bool(torch.isfinite(gradient).all()) for gradient in gradients
    )
    nonzero_gradient_elements = sum(
        int(torch.count_nonzero(gradient).item())
        for gradient in gradients
        if gradient is not None
    )
    gate_gradient = b5.backbone.top_down_gate_logits.grad
    gate_gradient_finite = gate_gradient is not None and bool(torch.isfinite(gate_gradient).all())
    gate_gradient_nonzero = (
        int(torch.count_nonzero(gate_gradient).item()) if gate_gradient is not None else 0
    )
    optimizer.step()
    with torch.no_grad():
        loss_after = normalised_mse(b5(x), y)

    checkpoint_path = root / "smoke_checkpoint_b5_gated_fpn_{}.pt".format(device.type)
    with checkpoint_path.open("wb") as handle:
        torch.save(b5.state_dict(), handle)
    restored = B5TopDownGatedFPNNetwork().to(device)
    with checkpoint_path.open("rb") as handle:
        restored.load_state_dict(torch.load(handle, map_location=device, weights_only=True))
    b5.eval()
    restored.eval()
    with torch.no_grad():
        reload_difference = float((b5(x) - restored(x)).abs().max())

    row: Dict[str, Any] = {
        "model": MODEL_NAME,
        "reference_model": B2_MODEL_NAME,
        "device": str(device),
        "b2_parameters": b2_parameters,
        "b5_parameters": b5_parameters,
        "parameter_delta": parameter_delta,
        "parameter_delta_is_plus_3": parameter_delta == 3,
        "gate_parameter_elements": int(b5.backbone.top_down_gate_logits.numel()),
        "input_shape": list(x.shape),
        "b2_output_shape": list(b2_prediction.shape),
        "b5_output_shape": list(b5_prediction.shape),
        "output_shape_match": tuple(b2_prediction.shape) == tuple(b5_prediction.shape),
        "b2_stage_shapes": {name: list(shape) for name, shape in b2_stage_shapes.items()},
        "b5_stage_shapes": {name: list(shape) for name, shape in b5_stage_shapes.items()},
        "b5_only_shape_keys": [name for name in b5_stage_shapes if name not in b2_stage_shapes],
        "stage_shapes_match": b2_stage_shapes == b5_shared_stage_shapes,
        "b5_pyramid_shapes": pyramid_shapes,
        "zero_gate_output_max_abs_nm": zero_gate_difference,
        "zero_gate_output_exact": zero_gate_exact,
        "optimizer_parameter_coverage": trainable_ids == optimizer_ids,
        "missing_optimizer_tensors": len(trainable_ids - optimizer_ids),
        "duplicate_optimizer_tensors": len(optimizer_parameters) - len(optimizer_ids),
        "finite_prediction": bool(torch.isfinite(prediction_before).all()),
        "finite_loss": bool(torch.isfinite(loss_before)),
        "finite_gradients": gradients_finite,
        "nonzero_gradient_elements": nonzero_gradient_elements,
        "gate_gradient_finite": gate_gradient_finite,
        "gate_gradient_nonzero_elements": gate_gradient_nonzero,
        "loss_before": float(loss_before.detach()),
        "loss_after_one_step": float(loss_after.detach()),
        "one_step_loss_decreased": bool(loss_after < loss_before),
        "checkpoint_reload_max_abs_nm": reload_difference,
        "checkpoint_reload_pass": reload_difference <= 1e-6,
        "peak_gpu_memory_mib": (
            float(torch.cuda.max_memory_allocated(device) / 1024**2)
            if device.type == "cuda"
            else 0.0
        ),
        "sample_index": int(indices[0]),
        **shared_weight_audit,
    }
    row["pass"] = bool(
        row["parameter_delta_is_plus_3"]
        and row["gate_parameter_elements"] == 3
        and row["strict_false_missing_only_gate"]
        and row["strict_false_no_unexpected_keys"]
        and row["shared_state_tensors_exact"]
        and row["gate_logits_are_exact_zero"]
        and row["zero_gate_output_exact"]
        and row["output_shape_match"]
        and row["stage_shapes_match"]
        and row["optimizer_parameter_coverage"]
        and row["finite_prediction"]
        and row["finite_loss"]
        and row["finite_gradients"]
        and row["nonzero_gradient_elements"] > 0
        and row["gate_gradient_finite"]
        and row["gate_gradient_nonzero_elements"] > 0
        and row["one_step_loss_decreased"]
        and row["checkpoint_reload_pass"]
    )
    del b2, b5, restored
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return row


def capacity_fixed256(
    heartbeat: Heartbeat, device: torch.device
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """以 B2 冻结的前 256 个训练样本检查 B5 是否有足够拟合能力。"""

    set_seed()
    reflectance, target_norm, indices = load_fixed_subset(EFFECTIVE_BATCH)
    model = B5TopDownGatedFPNNetwork().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    accumulation = EFFECTIVE_BATCH // MICROBATCH
    history: List[Dict[str, Any]] = []
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for step in range(1, MAX_STEPS + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for begin in range(0, EFFECTIVE_BATCH, MICROBATCH):
            prediction_nm = model(make_input(reflectance[begin : begin + MICROBATCH], device))
            loss = normalised_mse(
                prediction_nm, target_norm[begin : begin + MICROBATCH].to(device)
            ) / accumulation
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("B5 fixed256 capacity loss became non-finite at step {}".format(step))
            loss.backward()
        optimizer.step()
        heartbeat.update(
            phase="capacity_fixed256", model=MODEL_NAME, step=step, pilot_started=False,
            formal_started=False,
        )
        if step == 1 or step % RECORD_EVERY == 0 or step == MAX_STEPS:
            current = subset_metrics(model, reflectance, target_norm, device)
            history.append({"mode": "fixed256", "step": step, **current})
            if (
                current["mae_nm"] <= CAPACITY_MAE_THRESHOLD_NM
                and current["std_ratio"] >= CAPACITY_STD_RATIO_MIN
            ):
                break

    current = history[-1]
    summary: Dict[str, Any] = {
        "model": MODEL_NAME,
        "mode": "fixed256",
        "sample_count": EFFECTIVE_BATCH,
        "data_source": "stage41b_b2_light_inception_check.load_fixed_subset",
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
            float(torch.cuda.max_memory_allocated(device) / 1024**2)
            if device.type == "cuda"
            else 0.0
        ),
        "mae_threshold_nm": CAPACITY_MAE_THRESHOLD_NM,
        "mae_threshold_pass": bool(current["mae_nm"] <= CAPACITY_MAE_THRESHOLD_NM),
        "std_ratio_min": CAPACITY_STD_RATIO_MIN,
        "std_ratio_pass": bool(current["std_ratio"] >= CAPACITY_STD_RATIO_MIN),
        **{key: value for key, value in current.items() if key != "mode"},
    }
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary, history


def write_manifest(root: Path) -> None:
    """写入固定设计和准入范围，明确本目录永远不是训练启动器。"""

    b2 = B2LightResInceptionPoolNetwork()
    b5 = B5TopDownGatedFPNNetwork()
    write_json(
        root / "candidate_manifest.json",
        {
            "stage": "Stage41B B5 top-down gated true FPN admission v1",
            "candidate": MODEL_NAME,
            "base_model": B2_MODEL_NAME,
            "architecture": {
                "shared_with_b2": "B2 Res-Inception stages, lateral projections, 99-bin pooling and regression head",
                "b5_only_trainable_parameters": {"name": GATE_STATE_KEY, "elements": 3},
                "top_down_order": ["P4->P3", "P3->P2", "P2->P1"],
                "gate_initialization": "exact zeros; bounded as 0.2 * tanh(logit)",
                "b2_parameters": count_trainable_parameters(b2),
                "b5_parameters": count_trainable_parameters(b5),
                "parameter_delta": count_trainable_parameters(b5) - count_trainable_parameters(b2),
            },
            "data": frozen_manifest(),
            "checks": [
                "B2 shared weights loaded into B5 with strict=False; only gate key may be missing",
                "zero-gate B2/B5 exact output equality",
                "shape, optimizer, finite-gradient, checkpoint-reload and one-step-loss checks",
                "optional fixed frozen 256-sample capacity gate",
            ],
            "explicitly_excluded": ["pilot auto-start", "formal training", "TMM", "physics loss"],
        },
    )


def run(root: Path, device: torch.device, *, smoke: bool, capacity: bool) -> None:
    root.mkdir(parents=True, exist_ok=True)
    write_manifest(root)
    heartbeat = Heartbeat(root)
    heartbeat.update(
        force=True, phase="start", model=MODEL_NAME, pilot_started=False, formal_started=False
    )
    if smoke:
        devices = [torch.device("cpu")]
        if device.type == "cuda":
            devices.append(device)
        write_csv(root / "smoke_audit.csv", [smoke_one(root, current) for current in devices])
    if capacity:
        summary, history = capacity_fixed256(heartbeat, device)
        write_csv(root / "capacity_summary.csv", [summary])
        write_csv(root / "capacity_curve.csv", history)
        capacity_pass = bool(summary["mae_threshold_pass"] and summary["std_ratio_pass"])
        write_json(
            root / "capacity_decision.json",
            {
                "candidate": MODEL_NAME,
                "capacity_pass": capacity_pass,
                "fixed256": {
                    "mae_nm": summary["mae_nm"],
                    "std_ratio": summary["std_ratio"],
                    "mae_threshold_pass": summary["mae_threshold_pass"],
                    "std_ratio_pass": summary["std_ratio_pass"],
                },
                "pilot_started": False,
                "formal_started": False,
                "next_action": "manual B5 screen invocation only if this capacity gate passes",
            },
        )
    heartbeat.update(
        force=True, phase="complete", model=MODEL_NAME, pilot_started=False, formal_started=False
    )
    write_json(
        root / "run_state.json",
        {
            "status": "complete",
            "pilot_started": False,
            "formal_started": False,
            "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage41B B5 准入检查；不会启动 pilot 或 formal"
    )
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--smoke", action="store_true", help="运行 CPU 和所选设备的 smoke 审计")
    parser.add_argument("--capacity", action="store_true", help="运行冻结 fixed256 容量门槛")
    args = parser.parse_args()
    if not args.smoke and not args.capacity:
        parser.error("choose --smoke, --capacity, or both; no work starts by default")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    result_dir = Path(args.results_dir)
    if not result_dir.is_absolute():
        result_dir = ROOT / result_dir
    run(
        result_dir,
        torch.device("cuda:0" if args.device == "cuda" else "cpu"),
        smoke=args.smoke,
        capacity=args.capacity,
    )


if __name__ == "__main__":
    main()
