"""Stage41B: B0 versus B1_50M controlled pilot.

This is intentionally a new, isolated pilot entry point.  It never alters the
historical B1_XL_90M or B1_50M smoke/capacity outputs, never calls TMM, and has
no formal-training mode.  The B1 preflight uses exactly the same optimizer,
dropout, loss, microbatch and live-BatchNorm behaviour as the later pilot.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from stage41b_large_models import (
    B0TeammateCNNV2Large,
    B1_50M,
    THICKNESS_MIN_NM,
    THICKNESS_SPAN_NM,
    count_trainable_parameters,
)


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "results" / "final_40_160_v1" / "benchmark_stage13" / "cache"
DATASET = CACHE / "dataset_layers_20_seed_4101_eab8b68601ecdb23.npz"
SPLIT = CACHE / "splits_layers_20_seed_4101_eab8b68601ecdb23.npz"
DATASET_SHA256 = "bd9ca9a4ce277b3d57a223fd94a816e90353137083e135130a861fcabf07bc01"
SPLIT_SHA256 = "414c20933c5f8a8d7fb12f8ebcad005fbfb778c1ea228eade1f97f7b31c687bc"

LOW = float(THICKNESS_MIN_NM)
SPAN = float(THICKNESS_SPAN_NM)
POINTS, LAYERS = 2048, 20
PILOT_VERSION = "v2"
SEED = 0
TRAIN_COUNT, VAL_COUNT, EPOCHS = 12_000, 2_000, 50
MICROBATCH, ACCUMULATION = 8, 32
EFFECTIVE_BATCH = MICROBATCH * ACCUMULATION
# The capacity audit established that the two architectures do not share one
# stable learning rate: B0 fits its fixed subset with 1e-3, while B1_50M
# collapses at 1e-3 and was repaired at 1e-4.  All non-optimizer conditions
# remain controlled; each model receives its pre-audited stable AdamW setting.
LEARNING_RATE_BY_MODEL = {"B0": 1e-3, "B1_50M": 1e-4}
WEIGHT_DECAY_BY_MODEL = {"B0": 0.0, "B1_50M": 1e-4}
PREFLIGHT_COUNT, PREFLIGHT_MAX_STEPS = 256, 500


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
        fields = list(rows[0]) if rows else ["status"]
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def append_failure(root: Path, phase: str, error: BaseException) -> None:
    path = root / "failure_log.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "time_utc": utc_now(),
        "phase": phase,
        "error": repr(error),
        "traceback": traceback.format_exc(),
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def torch_save(value: Any, path: Path) -> None:
    """Use an opened handle so Windows Unicode paths remain reliable."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        torch.save(value, handle)


def torch_load(path: Path, device: torch.device) -> Any:
    with path.open("rb") as handle:
        # The file is created locally by this program and contains optimizer and
        # scaler state in addition to tensors, so it cannot use weights_only.
        return torch.load(handle, map_location=device, weights_only=False)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Keep convolution selection reproducible without forcing every operation
    # into a potentially much slower deterministic fallback.
    torch.backends.cudnn.benchmark = False


class Heartbeat:
    """Write state at most once per minute without hiding a long inner loop."""

    def __init__(self, root: Path, interval_seconds: float = 60.0) -> None:
        self.root = root
        self.interval_seconds = interval_seconds
        self.last_written = 0.0

    def update(self, *, force: bool = False, **state: Any) -> None:
        now = time.monotonic()
        if not force and now - self.last_written < self.interval_seconds:
            return
        payload = {"time_utc": utc_now(), **state}
        write_json(self.root / "heartbeat.json", payload)
        write_json(self.root / "run_state.json", {"status": "running", **payload})
        self.last_written = now


class SpectrumDataset(Dataset[tuple[Tensor, Tensor]]):
    """CPU-resident selected frozen samples; workers stay at zero on Windows."""

    def __init__(self, reflectance: np.ndarray, thickness_nm: np.ndarray) -> None:
        self.reflectance = np.ascontiguousarray(reflectance, dtype=np.float32)
        self.target_norm = np.ascontiguousarray((thickness_nm - LOW) / SPAN, dtype=np.float32)

    def __len__(self) -> int:
        return int(self.reflectance.shape[0])

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        return torch.from_numpy(self.reflectance[index]), torch.from_numpy(self.target_norm[index])


def data_loader(dataset: SpectrumDataset, *, shuffle: bool, seed: int) -> DataLoader:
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


def frozen_manifest() -> dict[str, Any]:
    if not DATASET.is_file() or not SPLIT.is_file():
        raise FileNotFoundError(f"Missing frozen Stage41B cache: {DATASET} or {SPLIT}")
    dataset_sha, split_sha = sha256(DATASET), sha256(SPLIT)
    if dataset_sha != DATASET_SHA256 or split_sha != SPLIT_SHA256:
        raise RuntimeError("Frozen data SHA256 differs from the Stage41B protocol; refusing to continue.")
    with np.load(DATASET, allow_pickle=False) as data, np.load(SPLIT, allow_pickle=False) as split:
        reflectance_shape = list(data["reflectance"].shape)
        thickness_shape = list(data["thickness"].shape)
        split_sizes = {name: int(split[name].shape[0]) for name in ("train_idx", "val_idx", "test_idx")}
        data_hash = str(data["config_hash"])
        split_hash = str(split["config_hash"])
    if reflectance_shape != [57_144, POINTS] or thickness_shape != [57_144, LAYERS]:
        raise RuntimeError(f"Unexpected frozen data shape: R={reflectance_shape}, d={thickness_shape}")
    return {
        "dataset": str(DATASET),
        "split": str(SPLIT),
        "dataset_sha256": dataset_sha,
        "split_sha256": split_sha,
        "dataset_config_hash": data_hash,
        "split_config_hash": split_hash,
        "reflectance_shape": reflectance_shape,
        "thickness_shape": thickness_shape,
        "split_sizes": split_sizes,
        "stack": "Air / (SiO2 / TiO2)^10 / Si",
        "thickness_range_nm": [LOW, LOW + SPAN],
        "wavelength_range_nm": [400, 900],
        "wavelength_points": POINTS,
        "input_shape": ["B", 2, POINTS],
        "output_shape": ["B", LAYERS],
        "data_policy": "Reuse the frozen cache and split; do not regenerate spectra.",
    }


def load_selected_data() -> tuple[SpectrumDataset, SpectrumDataset, np.ndarray, np.ndarray]:
    """Load only pilot subsets after verifying hashes; never create new spectra."""

    with np.load(SPLIT, allow_pickle=False) as split:
        train_indices = np.asarray(split["train_idx"][:TRAIN_COUNT], dtype=np.int64)
        val_indices = np.asarray(split["val_idx"][:VAL_COUNT], dtype=np.int64)
    with np.load(DATASET, allow_pickle=False) as data:
        # `npz` arrays must be decompressed to index them.  Retain only the two
        # selected subsets after this scope, not the whole 57,144-sample tensor.
        reflectance = data["reflectance"]
        thickness = data["thickness"]
        train_r, train_d = reflectance[train_indices].copy(), thickness[train_indices].copy()
        val_r, val_d = reflectance[val_indices].copy(), thickness[val_indices].copy()
    return SpectrumDataset(train_r, train_d), SpectrumDataset(val_r, val_d), train_indices, val_indices


def make_input(reflectance: Tensor, target_norm: Tensor, wavelength: Tensor, device: torch.device) -> tuple[Tensor, Tensor]:
    reflectance = reflectance.to(device=device, dtype=torch.float32, non_blocking=True)
    target_norm = target_norm.to(device=device, dtype=torch.float32, non_blocking=True)
    x = torch.stack((reflectance, wavelength.expand(reflectance.shape[0], -1)), dim=1)
    return x, target_norm


def build_model(name: str) -> torch.nn.Module:
    if name == "B0":
        return B0TeammateCNNV2Large()
    if name == "B1_50M":
        # This is deliberately live dropout=0.1, unlike the earlier capacity
        # repair that disabled dropout for a diagnostic-only fixed subset test.
        return B1_50M(dropout=0.1)
    raise ValueError(f"Unknown Stage41B pilot model: {name}")


def normalised_mse(prediction_nm: Tensor, target_norm: Tensor) -> Tensor:
    """The sole training objective: thickness MSE after mapping nm to [0,1]."""

    return F.mse_loss((prediction_nm - LOW) / SPAN, target_norm)


def safe_corr(prediction: np.ndarray, truth: np.ndarray) -> float:
    # Treat numerical-near-constant predictions as undefined correlation.  This
    # avoids NumPy warnings from a collapsed mean predictor and reports 0.0,
    # which correctly fails a correlation-retention gate.
    if float(np.std(prediction)) <= 1e-12 or float(np.std(truth)) <= 1e-12:
        return 0.0
    value = float(np.corrcoef(prediction.ravel(), truth.ravel())[0, 1])
    return value if math.isfinite(value) else 0.0


def metrics(prediction_nm: np.ndarray, truth_nm: np.ndarray) -> dict[str, Any]:
    error = prediction_nm - truth_nm
    per_layer_mae = np.abs(error).mean(axis=0)
    per_layer_corr = [safe_corr(prediction_nm[:, layer], truth_nm[:, layer]) for layer in range(LAYERS)]
    return {
        "mae_nm": float(np.abs(error).mean()),
        "rmse_nm": float(np.sqrt(np.square(error).mean())),
        "normalized_mae": float(np.abs(error).mean() / SPAN),
        "corr": safe_corr(prediction_nm, truth_nm),
        "std_ratio": float(prediction_nm.std() / truth_nm.std()),
        "per_layer_mae": [float(value) for value in per_layer_mae],
        "per_layer_corr": per_layer_corr,
        "sample_mae_nm": [float(value) for value in np.abs(error).mean(axis=1)],
    }


@torch.no_grad()
def predict(
    model: torch.nn.Module,
    dataset: SpectrumDataset,
    wavelength: Tensor,
    device: torch.device,
    heartbeat: Heartbeat | None = None,
    state: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    predictions: list[Tensor] = []
    truths: list[Tensor] = []
    for batch, (reflectance, target_norm) in enumerate(data_loader(dataset, shuffle=False, seed=SEED), start=1):
        x, y = make_input(reflectance, target_norm, wavelength, device)
        # Evaluation is deliberately float32 so validation metrics do not depend
        # on automatic mixed-precision rounding.
        output_nm = model(x)
        predictions.append(output_nm.detach().cpu())
        truths.append(y.detach().cpu())
        if heartbeat is not None:
            heartbeat.update(**(state or {}), evaluation_batch=batch)
    prediction_nm = torch.cat(predictions).numpy()
    truth_nm = torch.cat(truths).numpy() * SPAN + LOW
    return prediction_nm, truth_nm


def baseline_metrics(dataset: SpectrumDataset) -> dict[str, Any]:
    truth = dataset.target_norm * SPAN + LOW
    mean_prediction = np.broadcast_to(truth.mean(axis=0, keepdims=True), truth.shape).copy()
    return metrics(mean_prediction, truth)


def preflight_config(manifest: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        "stage": f"Stage41B B1_50M pilot configuration preflight {PILOT_VERSION}",
        "purpose": "Verify the repaired B1_50M under the exact later pilot train-mode configuration.",
        "model": "B1_50M",
        "model_parameters": 49_093_416,
        "dropout": 0.1,
        "batch_norm": "live_microbatch (actual BatchNorm batch=8; gradient accumulation does not change it)",
        "fixed_train_samples": PREFLIGHT_COUNT,
        "maximum_optimizer_steps": PREFLIGHT_MAX_STEPS,
        "microbatch": MICROBATCH,
        "gradient_accumulation": ACCUMULATION,
        "effective_optimizer_batch": EFFECTIVE_BATCH,
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE_BY_MODEL["B1_50M"],
        "weight_decay": WEIGHT_DECAY_BY_MODEL["B1_50M"],
        "loss": "normalized thickness MSE only",
        "seed": SEED,
        "pass_rule": "finite values AND fixed256 MAE <= 3.0 nm AND std_ratio >= 0.5",
        "device": str(device),
        "manifest": manifest,
    }


def preflight_report(root: Path, decision: dict[str, Any]) -> None:
    final = decision.get("final_metrics", {})
    text = "\n".join(
        [
            "# Stage41B B1_50M 正式配置预检",
            "",
            "本预检不等同于泛化评估：它只验证修复后的 B1_50M 在 256 个固定训练样本上、带 dropout=0.1 和实时 microbatch BatchNorm 时，是否仍出现输出均值塌缩。",
            "",
            f"- 最后 fixed256 MAE：{final.get('mae_nm', float('nan')):.6f} nm",
            f"- 最后 std ratio：{final.get('std_ratio', float('nan')):.6f}",
            f"- 是否通过：{decision.get('pilot_preflight_pass')}",
            f"- 原因：{decision.get('reason')}",
            "",
            "BatchNorm 实际只看每个 microbatch 的 8 个样本；累积 32 次只改变参数更新的梯度平均，不会将 BN 统计量变为 256 样本。",
            "通过预检只允许开始 pilot，不构成 formal 解锁或结构优越的结论。",
        ]
    )
    write_text(root / "preflight_report.md", text)


def run_preflight(root: Path, device: torch.device, *, resume: bool) -> dict[str, Any]:
    phase_root = root / "preflight"
    phase_root.mkdir(parents=True, exist_ok=True)
    decision_path = phase_root / "preflight_decision.json"
    if decision_path.exists() and not resume:
        return json.loads(decision_path.read_text(encoding="utf-8"))

    manifest = frozen_manifest()
    # Reuse selected-data loader, then take exactly the first 256 frozen train samples.
    train_dataset, _, train_indices, _ = load_selected_data()
    fixed_dataset = SpectrumDataset(
        train_dataset.reflectance[:PREFLIGHT_COUNT],
        train_dataset.target_norm[:PREFLIGHT_COUNT] * SPAN + LOW,
    )
    write_json(phase_root / "config.json", preflight_config(manifest, device))
    write_json(
        phase_root / "dataset_manifest.json",
        {
            **manifest,
            "fixed_indices_sha256": hashlib.sha256(train_indices[:PREFLIGHT_COUNT].tobytes()).hexdigest(),
            "fixed_count": PREFLIGHT_COUNT,
            "first_index": int(train_indices[0]),
        },
    )
    baseline = baseline_metrics(fixed_dataset)
    write_csv(
        phase_root / "mean_predictor_baseline.csv",
        [{key: value for key, value in baseline.items() if not isinstance(value, list)}],
    )

    heartbeat = Heartbeat(root)
    resume_path = phase_root / "preflight_resume.pt"
    history: list[dict[str, Any]] = []
    start_step = 0
    set_seed(SEED)
    model = build_model("B1_50M").to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE_BY_MODEL["B1_50M"],
        weight_decay=WEIGHT_DECAY_BY_MODEL["B1_50M"],
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    if resume and resume_path.exists():
        saved = torch_load(resume_path, device)
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        scaler.load_state_dict(saved["scaler_state"])
        history = list(saved["history"])
        start_step = int(saved["step"])

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    wavelength = torch.linspace(-1.0, 1.0, POINTS, device=device).unsqueeze(0)
    final: dict[str, Any] | None = None
    passed = False
    heartbeat.update(force=True, phase="preflight", model="B1_50M", step=start_step)
    for step in range(start_step + 1, PREFLIGHT_MAX_STEPS + 1):
        # A fresh permutation preserves a fixed *set* of 256 samples while
        # preventing the same eight examples from always determining BN stats.
        # Derive the permutation from the absolute optimizer step so an
        # epoch-boundary resume reproduces the same remaining sample order.
        order = np.random.default_rng(SEED + step).permutation(PREFLIGHT_COUNT)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for start in range(0, PREFLIGHT_COUNT, MICROBATCH):
            positions = order[start:start + MICROBATCH]
            reflectance = torch.from_numpy(fixed_dataset.reflectance[positions])
            target_norm = torch.from_numpy(fixed_dataset.target_norm[positions])
            x, y = make_input(reflectance, target_norm, wavelength, device)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = normalised_mse(model(x), y) / ACCUMULATION
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite preflight loss at step {step}")
            scaler.scale(loss).backward()
            loss_sum += float(loss.detach().cpu()) * ACCUMULATION
            heartbeat.update(phase="preflight", model="B1_50M", step=step, microbatch_start=start)
        scaler.step(optimizer)
        scaler.update()

        if step == 1 or step % 10 == 0 or step == PREFLIGHT_MAX_STEPS:
            prediction, truth = predict(
                model, fixed_dataset, wavelength, device, heartbeat, {"phase": "preflight", "model": "B1_50M", "step": step}
            )
            final = metrics(prediction, truth)
            row = {
                "step": step,
                "train_loss_normalized": loss_sum / ACCUMULATION,
                "mae_nm": final["mae_nm"],
                "std_ratio": final["std_ratio"],
                "corr": final["corr"],
            }
            history.append(row)
            write_csv(phase_root / "preflight_curve.csv", history)
            torch_save(
                {
                    "step": step,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scaler_state": scaler.state_dict(),
                    "history": history,
                },
                resume_path,
            )
            passed = bool(math.isfinite(final["mae_nm"]) and math.isfinite(final["std_ratio"]) and final["mae_nm"] <= 3.0 and final["std_ratio"] >= 0.5)
            if passed:
                break

    if final is None:
        raise RuntimeError("Preflight did not evaluate any fixed-subset metric.")
    mean_like = final["std_ratio"] <= 0.01 and abs(final["mae_nm"] - baseline["mae_nm"]) <= 0.5
    decision = {
        "stage": f"Stage41B B1_50M pilot configuration preflight {PILOT_VERSION}",
        "pilot_preflight_pass": passed,
        "reason": "fixed256 capacity and dispersion criteria met" if passed else "fixed256 capacity or dispersion criterion not met",
        "final_metrics": {key: value for key, value in final.items() if not isinstance(value, list)},
        "mean_predictor_baseline": {key: value for key, value in baseline.items() if not isinstance(value, list)},
        "mean_like_collapse_detected": mean_like,
        "peak_gpu_memory_mib": float(torch.cuda.max_memory_allocated(device) / 1024**2) if device.type == "cuda" else 0.0,
        "rules": {"mae_nm_max": 3.0, "std_ratio_min": 0.5},
        "last_step": int(history[-1]["step"]),
    }
    write_json(decision_path, decision)
    plt.figure(figsize=(7, 4))
    plt.plot([row["step"] for row in history], [row["mae_nm"] for row in history], label="B1_50M MAE")
    plt.axhline(3.0, color="tab:red", linestyle="--", label="3.0 nm gate")
    plt.xlabel("optimizer step")
    plt.ylabel("fixed256 MAE (nm)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(phase_root / "preflight_curve.png", dpi=160)
    plt.close()
    preflight_report(phase_root, decision)
    heartbeat.update(force=True, phase="preflight_complete", model="B1_50M", passed=passed, step=decision["last_step"])
    return decision


def pilot_config(manifest: dict[str, Any], device: torch.device, train_indices: np.ndarray, val_indices: np.ndarray) -> dict[str, Any]:
    return {
        "stage": f"Stage41B B0 vs B1_50M controlled pilot {PILOT_VERSION}",
        "scope": "pilot only; no formal, Stage42, Stage43, TMM or physical loss",
        "models": {
            "B0": {"parameters": count_trainable_parameters(B0TeammateCNNV2Large()), "dropout": "architecture fixed / none"},
            "B1_50M": {"parameters": count_trainable_parameters(B1_50M(dropout=0.1)), "dropout": 0.1, "batch_norm": "live_microbatch"},
        },
        "train_count": TRAIN_COUNT,
        "validation_count": VAL_COUNT,
        "train_indices_sha256": hashlib.sha256(train_indices.tobytes()).hexdigest(),
        "validation_indices_sha256": hashlib.sha256(val_indices.tobytes()).hexdigest(),
        "seed": SEED,
        "epochs": EPOCHS,
        "microbatch": MICROBATCH,
        "gradient_accumulation": ACCUMULATION,
        "effective_optimizer_batch": EFFECTIVE_BATCH,
        "optimizer": "AdamW",
        "optimizer_by_model": {
            name: {"learning_rate": LEARNING_RATE_BY_MODEL[name], "weight_decay": WEIGHT_DECAY_BY_MODEL[name]}
            for name in ("B0", "B1_50M")
        },
        "optimization_rationale": (
            "B0 uses its existing fixed256-stable AdamW 1e-3/weight_decay 0; "
            "B1_50M uses the repaired, preflight-passed AdamW 1e-4/weight_decay 1e-4. "
            "Data, subsets, seed, batch, epochs, loss, checkpoint selection and evaluation are identical."
        ),
        "scheduler": "none",
        "loss": "normalized thickness MSE only",
        "checkpoint_selection": "minimum validation thickness MAE",
        "early_stopping": "disabled; fixed 50 epochs",
        "device": str(device),
        "manifest": manifest,
        "decision_gate": {
            "mae_improvement_vs_B0_nm_min": 0.5,
            "std_ratio_drop_vs_B0_max": 0.02,
            "corr_drop_vs_B0_max": 0.01,
            "consequence": "recommend formal for B1_50M only; never start it automatically",
        },
    }


def train_one_model(
    root: Path,
    name: str,
    train_dataset: SpectrumDataset,
    val_dataset: SpectrumDataset,
    device: torch.device,
    heartbeat: Heartbeat,
    *,
    resume: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]], np.ndarray, np.ndarray]:
    """Train one model.  Epoch checkpoints make a terminal interruption recoverable."""

    checkpoint_path = root / "checkpoints" / f"pilot_{name}_seed0_best.pt"
    resume_path = root / "training_resume.pt"
    history_path = root / f"training_history_{name}.csv"
    set_seed(SEED)
    model = build_model(name).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE_BY_MODEL[name], weight_decay=WEIGHT_DECAY_BY_MODEL[name]
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history: list[dict[str, Any]] = []
    start_epoch, best_mae, best_epoch, optimizer_steps = 1, float("inf"), 0, 0
    if resume and resume_path.exists():
        saved = torch_load(resume_path, device)
        if saved.get("model") == name:
            model.load_state_dict(saved["model_state"])
            optimizer.load_state_dict(saved["optimizer_state"])
            scaler.load_state_dict(saved["scaler_state"])
            history = list(saved.get("history", []))
            start_epoch = int(saved["epoch_completed"]) + 1
            best_mae = float(saved["best_mae_nm"])
            best_epoch = int(saved["best_epoch"])
            optimizer_steps = int(saved["optimizer_steps"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    wavelength = torch.linspace(-1.0, 1.0, POINTS, device=device).unsqueeze(0)
    started = time.perf_counter()
    for epoch in range(start_epoch, EPOCHS + 1):
        epoch_started = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        batch_losses: list[float] = []
        loader = data_loader(train_dataset, shuffle=True, seed=SEED + epoch)
        batch_total = len(loader)
        for batch_index, (reflectance, target_norm) in enumerate(loader):
            # The final accumulation group has only 28 microbatches here.
            # Every member of a group must use that *same* denominator; using
            # ``batch_total - batch_index`` would incorrectly rescale the last
            # full 32-microbatch group as it approaches the tail.
            group_start = (batch_index // ACCUMULATION) * ACCUMULATION
            group_size = min(ACCUMULATION, batch_total - group_start)
            x, y = make_input(reflectance, target_norm, wavelength, device)
            # B1 stays in train mode here: its BN sees exactly eight samples.
            # Accumulation averages gradients but does not alter BN statistics.
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = normalised_mse(model(x), y)
                scaled_loss = loss / group_size
            if not torch.isfinite(scaled_loss):
                raise RuntimeError(f"Non-finite loss in {name}, epoch {epoch}, batch {batch_index}")
            scaler.scale(scaled_loss).backward()
            batch_losses.append(float(loss.detach().cpu()))
            is_update = (batch_index + 1) % ACCUMULATION == 0 or batch_index + 1 == batch_total
            if is_update:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1
            heartbeat.update(
                phase="pilot",
                model=name,
                epoch=epoch,
                batch=batch_index + 1,
                batch_total=batch_total,
                optimizer_steps=optimizer_steps,
            )

        prediction, truth = predict(
            model,
            val_dataset,
            wavelength,
            device,
            heartbeat,
            {"phase": "pilot_validation", "model": name, "epoch": epoch, "optimizer_steps": optimizer_steps},
        )
        validation = metrics(prediction, truth)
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
                    "model": name,
                    "epoch": epoch,
                    "validation_mae_nm": best_mae,
                    "state_dict": model.state_dict(),
                },
                checkpoint_path,
            )
        write_csv(history_path, history)
        torch_save(
            {
                "model": name,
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
        heartbeat.update(force=True, phase="pilot_epoch_complete", model=name, epoch=epoch, best_epoch=best_epoch, best_validation_mae_nm=best_mae)

    best = torch_load(checkpoint_path, device)
    model.load_state_dict(best["state_dict"])
    prediction, truth = predict(model, val_dataset, wavelength, device)
    final = metrics(prediction, truth)
    summary = {
        "model": name,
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
        "learning_rate": LEARNING_RATE_BY_MODEL[name],
        "weight_decay": WEIGHT_DECAY_BY_MODEL[name],
        "batch_norm_mode": "none" if name == "B0" else "live_microbatch_8",
    }
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary, history, prediction, truth


def write_pilot_outputs(
    root: Path,
    summaries: list[dict[str, Any]],
    predictions_by_model: dict[str, tuple[np.ndarray, np.ndarray]],
    val_indices: np.ndarray,
) -> dict[str, Any]:
    write_csv(root / "pilot_summary.csv", summaries)
    write_csv(
        root / "compute_cost.csv",
        [
            {
                "model": row["model"],
                "parameters": row["parameters"],
                "training_seconds": row["training_seconds"],
                "optimizer_steps": row["optimizer_steps"],
                "peak_gpu_memory_mib": row["peak_gpu_memory_mib"],
                "microbatch": MICROBATCH,
                "effective_optimizer_batch": EFFECTIVE_BATCH,
                "learning_rate": row["learning_rate"],
                "weight_decay": row["weight_decay"],
            }
            for row in summaries
        ],
    )
    layer_rows: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    for name, (prediction, truth) in predictions_by_model.items():
        info = metrics(prediction, truth)
        for layer in range(LAYERS):
            layer_rows.append(
                {
                    "model": name,
                    "layer": layer + 1,
                    "mae_nm": info["per_layer_mae"][layer],
                    "corr": info["per_layer_corr"][layer],
                }
            )
        # The project runtime is Python 3.9, where ``zip(strict=True)`` is
        # unavailable.  Keep the same safety check explicitly, then use the
        # portable two-argument form so a completed pilot can export its
        # results without retraining.
        if len(val_indices) != len(info["sample_mae_nm"]):
            raise RuntimeError("validation indices and per-sample MAE have different lengths")
        for sample_id, sample_mae in zip(val_indices, info["sample_mae_nm"]):
            sample_rows.append({"model": name, "sample_index": int(sample_id), "sample_mae_nm": sample_mae})
    write_csv(root / "per_layer_metrics.csv", layer_rows)
    write_csv(root / "sample_level_metrics.csv", sample_rows)

    baseline = next(row for row in summaries if row["model"] == "B0")
    candidate = next(row for row in summaries if row["model"] == "B1_50M")
    improvement = baseline["mae_nm"] - candidate["mae_nm"]
    std_drop = baseline["std_ratio"] - candidate["std_ratio"]
    corr_drop = baseline["corr"] - candidate["corr"]
    passed = bool(improvement >= 0.5 and std_drop <= 0.02 and corr_drop <= 0.01)
    decision = {
        "stage": f"Stage41B B0 vs B1_50M controlled pilot {PILOT_VERSION}",
        "baseline": "B0",
        "candidate": "B1_50M",
        "metrics": {
            "mae_improvement_nm": improvement,
            "std_ratio_drop": std_drop,
            "corr_drop": corr_drop,
        },
        "thresholds": {
            "mae_improvement_nm_min": 0.5,
            "std_ratio_drop_max": 0.02,
            "corr_drop_max": 0.01,
        },
        "formal_recommended_for": ["B1_50M"] if passed else [],
        "pilot_pass": passed,
        "formal_started": False,
        "reason": "all pre-registered gates met" if passed else "one or more pre-registered gates not met",
    }
    write_json(root / "pilot_decision.json", decision)

    plt.figure(figsize=(5.5, 4))
    plt.bar([row["model"] for row in summaries], [row["mae_nm"] for row in summaries], color=["tab:blue", "tab:orange"])
    plt.ylabel("validation MAE (nm)")
    plt.title("Stage41B pilot validation MAE")
    plt.tight_layout()
    plt.savefig(root / "pilot_mae_comparison.png", dpi=160)
    plt.close()
    return decision


def write_report(root: Path, summaries: list[dict[str, Any]], decision: dict[str, Any]) -> None:
    by_name = {row["model"]: row for row in summaries}
    lines = [
        "# Stage41B：B0 与 B1_50M 受控 pilot 报告",
        "",
        "## 范围",
        "",
        "本报告只比较 B0 与 B1_50M 的网络特征提取结构。使用冻结的 20 层反射谱数据，训练目标仅为归一化厚度 MSE；未使用 TMM、物理损失、制造先验、Tandem、Stage42、Stage43 或 formal 训练。",
        "",
        "## 协议",
        "",
        "训练/验证子集、50 epoch、优化器和门槛见 `pilot_protocol_v2.md` 与 `pilot_config.json`。B1 的 BatchNorm 是实时 microbatch=8 的统计量；梯度累积只形成有效更新 batch=256，不会令 BN 使用 256 样本。",
        "",
        "## 验证集结果",
        "",
        "|模型|参数量|MAE (nm)|RMSE (nm)|corr|std ratio|最佳 epoch|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("B0", "B1_50M"):
        row = by_name[name]
        lines.append(
            f"|{name}|{row['parameters']:,}|{row['mae_nm']:.6f}|{row['rmse_nm']:.6f}|{row['corr']:.6f}|{row['std_ratio']:.6f}|{row['best_epoch']}|"
        )
    lines.extend(
        [
            "",
            "## 决策",
            "",
            f"- B1 相对 B0 的 MAE 改善：{decision['metrics']['mae_improvement_nm']:.6f} nm（门槛 ≥ 0.5 nm）。",
            f"- std ratio 下降：{decision['metrics']['std_ratio_drop']:.6f}（门槛 ≤ 0.02）。",
            f"- corr 下降：{decision['metrics']['corr_drop']:.6f}（门槛 ≤ 0.01）。",
            f"- pilot 是否通过：**{decision['pilot_pass']}**。",
            "",
            "即使门槛通过，本程序也没有启动 formal；`pilot_decision.json` 只给出是否建议由人工解锁 formal。单 seed pilot 不是泛化的最终统计结论。",
        ]
    )
    write_text(root / "stage41b_pilot_report.md", "\n".join(lines))


def run_pilot(root: Path, device: torch.device, *, resume: bool) -> dict[str, Any]:
    decision_path = root / "preflight" / "preflight_decision.json"
    if not decision_path.exists():
        raise RuntimeError("B1_50M preflight has not been completed; run --preflight first.")
    preflight = json.loads(decision_path.read_text(encoding="utf-8"))
    if not preflight.get("pilot_preflight_pass", False):
        raise RuntimeError("B1_50M preflight did not pass; pilot remains blocked.")
    summary_path = root / "pilot_summary.csv"
    if summary_path.exists() and (root / "pilot_decision.json").exists() and not resume:
        return json.loads((root / "pilot_decision.json").read_text(encoding="utf-8"))

    manifest = frozen_manifest()
    train_dataset, val_dataset, train_indices, val_indices = load_selected_data()
    write_json(root / "pilot_config.json", pilot_config(manifest, device, train_indices, val_indices))
    heartbeat = Heartbeat(root)
    heartbeat.update(force=True, phase="pilot_start", model="pending", epoch=0)
    summaries: list[dict[str, Any]] = []
    predictions_by_model: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    progress_path = root / "pilot_progress.json"
    if resume and progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        summaries = list(progress.get("summaries", []))
    completed = {row["model"] for row in summaries}
    for name in ("B0", "B1_50M"):
        if name in completed:
            # Completed predictions are regenerated from the retained best
            # checkpoint below only when a resume needs them for final outputs.
            checkpoint = torch_load(root / "checkpoints" / f"pilot_{name}_seed0_best.pt", device)
            model = build_model(name).to(device)
            model.load_state_dict(checkpoint["state_dict"])
            wavelength = torch.linspace(-1.0, 1.0, POINTS, device=device).unsqueeze(0)
            predictions_by_model[name] = predict(model, val_dataset, wavelength, device)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
            continue
        summary, _, prediction, truth = train_one_model(root, name, train_dataset, val_dataset, device, heartbeat, resume=resume)
        summaries.append(summary)
        predictions_by_model[name] = (prediction, truth)
        write_json(progress_path, {"summaries": summaries, "completed_models": [row["model"] for row in summaries]})
        # A once-resumed active model must not be mistaken for the next model.
        resume = False

    decision = write_pilot_outputs(root, summaries, predictions_by_model, val_indices)
    plt.figure(figsize=(7, 4))
    for name in ("B0", "B1_50M"):
        path = root / f"training_history_{name}.csv"
        rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))
        plt.plot([int(row["epoch"]) for row in rows], [float(row["validation_mae_nm"]) for row in rows], label=name)
    plt.xlabel("epoch")
    plt.ylabel("validation MAE (nm)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(root / "training_curves.png", dpi=160)
    plt.close()
    write_report(root, summaries, decision)
    heartbeat.update(force=True, phase="pilot_complete", model="all", pilot_pass=decision["pilot_pass"], formal_started=False)
    write_json(root / "run_state.json", {"status": "pilot_complete", "time_utc": utc_now(), "pilot_pass": decision["pilot_pass"], "formal_started": False})
    return decision


def resolve_root(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage41B B0 vs B1_50M controlled pilot only")
    parser.add_argument("--results-dir", default="results/stage41b_large_resnet_pilot_v2")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--preflight", action="store_true", help="run only B1_50M pilot-configuration preflight")
    parser.add_argument("--pilot", action="store_true", help="run 50-epoch B0 vs B1_50M pilot after a passing preflight")
    parser.add_argument("--resume", action="store_true", help="resume an interrupted preflight or active model at epoch boundary")
    args = parser.parse_args()
    if not args.preflight and not args.pilot:
        parser.error("choose --preflight and/or --pilot")
    root = resolve_root(args.results_dir)
    root.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    try:
        if args.preflight:
            result = run_preflight(root, device, resume=args.resume)
            print(json.dumps({"preflight_pass": result["pilot_preflight_pass"], "last_step": result["last_step"]}, ensure_ascii=False), flush=True)
        if args.pilot:
            result = run_pilot(root, device, resume=args.resume)
            print(json.dumps({"pilot_pass": result["pilot_pass"], "formal_started": False}, ensure_ascii=False), flush=True)
    except BaseException as error:
        append_failure(root, "preflight" if args.preflight and not args.pilot else "pilot", error)
        write_json(root / "run_state.json", {"status": "failed", "time_utc": utc_now(), "error": repr(error)})
        raise


if __name__ == "__main__":
    main()
