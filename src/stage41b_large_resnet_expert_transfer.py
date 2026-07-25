"""Stage41B: controlled migration preaudit and smoke only.

This program deliberately has no pilot or formal-training option. It only reads
the frozen Stage41 cache, audits B0/B1, and performs one-batch correctness checks.
It never imports the teammate project at runtime and never calls TMM.
"""

from __future__ import annotations

import argparse
import copy
import csv
import gc
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from stage41b_large_models import (
    B0TeammateCNNV2Large,
    B1_50M,
    B1_XL_90M,
    B1LargeResNetExpertNetwork,
    THICKNESS_MIN_NM,
    THICKNESS_SPAN_NM,
    build_stage41b_model,
    count_trainable_parameters,
)


# 固定任务常量；必须与 Stage41 的数据协议完全一致。
ROOT = Path(__file__).resolve().parents[1]
RESULTS_DEFAULT = ROOT / "results" / "stage41b_large_resnet_expert_transfer"
CACHE = ROOT / "results" / "final_40_160_v1" / "benchmark_stage13" / "cache"
DATASET = CACHE / "dataset_layers_20_seed_4101_eab8b68601ecdb23.npz"
SPLIT = CACHE / "splits_layers_20_seed_4101_eab8b68601ecdb23.npz"
DATASET_SHA = "bd9ca9a4ce277b3d57a223fd94a816e90353137083e135130a861fcabf07bc01"
SPLIT_SHA = "414c20933c5f8a8d7fb12f8ebcad005fbfb778c1ea228eade1f97f7b31c687bc"
LOW, SPAN, POINTS, LAYERS = THICKNESS_MIN_NM, THICKNESS_SPAN_NM, 2048, 20
SMOKE_SEED = 20260721

# 这些源文件只读，用于把代码审计的对象和版本写入新结果目录。
TEAMMATE_ROOT = ROOT.parent / "神经网络"
TEAMMATE_FILES = [
    TEAMMATE_ROOT / "README_交接说明.md",
    TEAMMATE_ROOT / "CNN拟合" / "config.py",
    TEAMMATE_ROOT / "CNN拟合" / "scripts" / "common.py",
    TEAMMATE_ROOT / "CNN拟合" / "scripts" / "train.py",
    TEAMMATE_ROOT / "CNN拟合" / "scripts" / "evaluate.py",
    TEAMMATE_ROOT / "CNN拟合" / "scripts" / "run_experiment.py",
]


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_json(path: Path, payload: Any) -> None:
    write_text(path, json.dumps(payload, ensure_ascii=False, indent=2))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def torch_save(payload: Any, path: Path) -> None:
    """用已打开的文件句柄保存，规避部分 Windows/PyTorch 中文路径问题。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        torch.save(payload, handle)


def torch_load(path: Path, device: torch.device) -> Any:
    with path.open("rb") as handle:
        return torch.load(handle, map_location=device, weights_only=True)


def mse_normalized(pred_nm: Tensor, target_norm: Tensor) -> Tensor:
    """当前冻结主线的厚度监督 MSE，厚度先缩放回 [0,1]。"""

    return F.mse_loss((pred_nm - LOW) / SPAN, target_norm)


def teammate_weighted_smooth_l1(
    pred_nm: Tensor, target_norm: Tensor, weights: Tensor
) -> Tensor:
    """队友 loss 的准确计算方式。

    原始 7 层模型用 beta=0.05 且权重是 [1,1,1.5,2,2,2,2]，
    loss=mean(weight_i * SmoothL1_beta(error_i))，不除以权重和。
    Stage41B 有 20 层，原 7 维权重不能直接复用，因此本函数 smoke 时传入
    20 个全 1 权重，只测试数值和反向传播接口，绝不据此选择正式 loss。
    """

    pointwise = F.smooth_l1_loss(
        (pred_nm - LOW) / SPAN, target_norm, beta=0.05, reduction="none"
    )
    return (pointwise * weights.view(1, -1)).mean()


def source_records() -> list[dict[str, Any]]:
    records = []
    for path in TEAMMATE_FILES:
        records.append(
            {
                "path": str(path),
                "exists": path.is_file(),
                "bytes": path.stat().st_size if path.is_file() else "",
                "sha256": file_sha256(path) if path.is_file() else "",
            }
        )
    return records


def frozen_manifest() -> dict[str, Any]:
    """验证冻结数据的字节哈希、数组 shape 和 split 大小。"""

    if not DATASET.is_file() or not SPLIT.is_file():
        raise FileNotFoundError(f"缺少冻结 Stage41 缓存: {DATASET} 或 {SPLIT}")
    data_sha, split_sha = file_sha256(DATASET), file_sha256(SPLIT)
    if data_sha != DATASET_SHA or split_sha != SPLIT_SHA:
        raise RuntimeError("缓存 SHA256 不符合 Stage41 记录，拒绝重新生成或继续。")
    with np.load(DATASET, allow_pickle=False) as data, np.load(SPLIT, allow_pickle=False) as splits:
        r_shape = list(data["reflectance"].shape)
        d_shape = list(data["thickness"].shape)
        split_sizes = {key: int(splits[key].shape[0]) for key in ("train_idx", "val_idx", "test_idx")}
        data_config_hash = str(data["config_hash"])
        split_config_hash = str(splits["config_hash"])
    if r_shape != [57144, POINTS] or d_shape != [57144, LAYERS]:
        raise RuntimeError(f"数据 shape 不符合受控任务: R={r_shape}, d={d_shape}")
    return {
        "dataset": str(DATASET),
        "split": str(SPLIT),
        "dataset_sha256": data_sha,
        "split_sha256": split_sha,
        "dataset_config_hash": data_config_hash,
        "split_config_hash": split_config_hash,
        "reflectance_shape": r_shape,
        "thickness_shape": d_shape,
        "split_sizes": split_sizes,
        "stack": "Air / (SiO2 / TiO2)^10 / Si",
        "independent_layers": LAYERS,
        "thickness_range_nm": [LOW, LOW + SPAN],
        "wavelength_range_nm": [400, 900],
        "wavelength_points": POINTS,
        "input_shape": ["B", 2, POINTS],
        "output_shape": ["B", LAYERS],
        "policy": "复用冻结 Stage41 数据与 split；不生成新的光谱。",
    }


def load_fixed_sample() -> tuple[Tensor, Tensor, int]:
    """仅取 train split 的第一个固定样本；不会把完整数据集送到 GPU。"""

    with np.load(SPLIT, allow_pickle=False) as splits:
        index = int(splits["train_idx"][0])
    with np.load(DATASET, allow_pickle=False) as data:
        reflectance = np.asarray(data["reflectance"][index:index + 1], dtype=np.float32).copy()
        thickness = np.asarray(data["thickness"][index:index + 1], dtype=np.float32).copy()
    if np.any(thickness < LOW) or np.any(thickness >= LOW + SPAN):
        raise RuntimeError("固定 smoke 样本超出 [40,160) nm。")
    return torch.from_numpy(reflectance), torch.from_numpy((thickness - LOW) / SPAN), index


def make_input(reflectance: Tensor, device: torch.device) -> Tensor:
    """Stage41 的两个输入通道：反射率和归一化为 [-1,1] 的波长。"""

    reflectance = reflectance.to(device=device, dtype=torch.float32, non_blocking=True)
    wavelength = torch.linspace(-1.0, 1.0, POINTS, device=device, dtype=reflectance.dtype)
    wavelength = wavelength.unsqueeze(0).expand(reflectance.shape[0], -1)
    return torch.stack((reflectance, wavelength), dim=1)


def teammate_architecture_text() -> str:
    return """队友 cnn_v2_large 的原始代码结构
================================
输入 [B,2,4096]：反射谱 R(lambda) 与归一化波长。

四层 Conv1d 主干（没有 BatchNorm 或 Dropout）：
1. Conv1d 2->16, kernel=5, stride=1, padding=2, SiLU, MaxPool1d(2,2)
2. Conv1d 16->32, kernel=5, stride=1, padding=2, SiLU, MaxPool1d(2,2)
3. Conv1d 32->64, kernel=3, stride=1, padding=1, SiLU, MaxPool1d(2,2)
4. Conv1d 64->128, kernel=3, stride=1, padding=1, SiLU

最终特征图分别做 AdaptiveAvgPool1d 到 16、8、4、2、1 个 bin，
展平并拼接成 128*(16+8+4+2+1)=3968 维。这是同一末级特征图的多尺度池化，
不是 FPN。

projector：
Linear(3968,2048) -> LayerNorm(2048) -> SiLU ->
Linear(2048,1000) -> LayerNorm(1000) -> SiLU。

共有 10 个 residual MLP block：
branch=SiLU(LayerNorm(Linear(1000,1000)(h)))；
h=h+0.1*branch。每个 block 只有一个 Linear，LayerNorm 在 Linear 之后。

输出是 Linear(1000,7)，随后 sigmoid；输出层权重 Normal(0,0.001)、bias=0。
原模型的可训练参数为 20,254,295。其 weighted SmoothL1 beta=0.05，层权重
[1,1,1.5,2,2,2,2]，按加权后逐元素平均计算。
"""


def write_teammate_audit(root: Path, records: list[dict[str, Any]]) -> None:
    sources = "\n".join(
        f"- {row['path']} | exists={row['exists']} | sha256={row['sha256']}" for row in records
    )
    report = f"""# Stage41B 队友 cnn_v2_large 源码审计

## 实际读取文件

{sources}

模型、loss 和结构结论以 CNN拟合/scripts/common.py 的实现为准，同时检查训练、
评估和实验入口确认其调用关系；不是只按 README 近似重写。

## 已确认的实现事实

1. 四层 Conv1d 的 kernel/stride/padding、三次 MaxPool 与通道数见
   teammate_architecture.txt。
2. 多尺度 AdaptiveAvgPool 作用于同一最终特征图，bins 为 16/8/4/2/1。
3. projector 是 3968->2048->1000，每个 Linear 后接 LayerNorm 和 SiLU。
4. 有 10 个单 Linear residual MLP block；其顺序为 Linear->LayerNorm->SiLU，
   residual scale=0.1。
5. 原 7 层/4096 点版本可训练参数 20,254,295。
6. 原 weighted_smooth_l1 使用 beta=0.05、权重 [1,1,1.5,2,2,2,2]，且不除以
   权重和。原训练可有 physics 项，但 Stage41B 完全不迁移它。

## B0 的唯一任务适配

目标项目的 src/stage41b_large_models.py 源码复制了模型定义，运行时不会跨项目 import。
仅将输入长度兼容为 2048、输出由 7 改为 20，并改为物理映射
d_pred=40+120*sigmoid(logits) nm。四层卷积、多尺度池化、projector、10 个
residual block、LayerNorm、SiLU、残差缩放和输出层初始化均保留。

迁移后的 B0 参数为 20,267,308；相对原始模型的差异仅来自输出 7->20。

## loss 边界

本轮只让两种 loss 都能完成数值和梯度 smoke。20 层不能擅自套用原始 7 维层权重，
所以 weighted SmoothL1 smoke 使用 20 个全 1 权重；这不是正式训练 loss 的选择。
"""
    write_text(root / "teammate_code_audit.md", report)
    write_text(root / "teammate_architecture.txt", teammate_architecture_text())
    write_csv(
        root / "teammate_parameter_audit.csv",
        [
            {
                "model": "teammate cnn_v2_large source",
                "input_points": 4096,
                "output_dim": 7,
                "trainable_parameters": 20254295,
                "evidence": "CNN拟合/scripts/common.py 实例化审计",
            },
            {
                "model": "B0 source-copied transfer",
                "input_points": 2048,
                "output_dim": 20,
                "trainable_parameters": 20267308,
                "evidence": "stage41b_large_models.py 实例化统计",
            },
        ],
        ["model", "input_points", "output_dim", "trainable_parameters", "evidence"],
    )


def architecture_summary_text() -> str:
    return """Stage41B 架构摘要
================

B0
输入 [B,2,2048] -> 队友原四层 Conv1d/三次池化 -> AdaptiveAvgPool bins 16/8/4/2/1
-> 3968->2048->1000 projector -> 10 个原始 residual MLP -> Linear(1000,20)
-> d=40+120*sigmoid(logits) nm。

B1
输入 [B,2,2048]
Stem: Conv1d(2,64,k=7,s=1,p=3) -> BatchNorm1d -> SiLU。
ResNet-50 型 bottleneck stages [3,4,6,3]，输出通道为 256/512/1024/2048；
stage2、stage3、stage4 各 stride=2 一次，故总下采样恰好三次且没有输入端 MaxPool。
四个 stage 均保留；分别 GAP+GMP 后拼接为 7680。
融合：Linear(7680,2048) -> SiLU -> Dropout(0.1) -> Linear(2048,1024)。
12 个共享 residual MLP block：LayerNorm(1024)->Linear(1024,2048)->SiLU->
Linear(2048,1024)，分支乘 0.1 后加回。
20 个层专家头：LayerNorm(1024)->Linear(1024,256)->SiLU->Linear(256,1)。
全局修正头：LayerNorm(1024)->Linear(1024,512)->SiLU->Linear(512,20)。
logits=expert_logits+0.1*global_logits，最后映射到 40~160 nm。

参数量冲突说明
12 个彼此独立的 1024->2048->1024 block 本身已约 50.36M 参数；再加所要求的
ResNet、融合与专家头后 B1 为 90,007,848 参数。因此它满足不小于 B0，却不满足
35M~50M 的目标范围。此处不偷减深度、不共享 block，以免伪造较小参数量。
"""


def parameter_rows() -> list[dict[str, Any]]:
    rows = []
    for name, cls, desc in (
        ("B0", B0TeammateCNNV2Large, "source-copied teammate cnn_v2_large"),
        ("B1", B1LargeResNetExpertNetwork, "1D ResNet-50 + fusion + 12 MLP + 20 experts"),
    ):
        model = cls()
        count = count_trainable_parameters(model)
        rows.append(
            {
                "model": name,
                "architecture": desc,
                "trainable_parameters": count,
                "greater_or_equal_to_B0": "",
                "target_35M_to_50M": "not_applicable" if name == "B0" else (
                    "pass" if 35_000_000 <= count <= 50_000_000 else "fail"
                ),
                "reason": (
                    "strict 12 independent 1024->2048->1024 blocks force total above 50M"
                    if name == "B1" and not 35_000_000 <= count <= 50_000_000 else ""
                ),
            }
        )
        del model
        gc.collect()
    b0_count = rows[0]["trainable_parameters"]
    for row in rows:
        row["greater_or_equal_to_B0"] = row["trainable_parameters"] >= b0_count
    return rows


def write_preaudit(root: Path) -> dict[str, Any]:
    records = source_records()
    missing = [row["path"] for row in records if not row["exists"]]
    if missing:
        raise FileNotFoundError(f"队友源码审计文件缺失: {missing}")
    manifest = frozen_manifest()
    params = parameter_rows()
    b1_count = next(row["trainable_parameters"] for row in params if row["model"] == "B1")
    config = {
        "stage": "Stage41B",
        "scope": "preaudit and smoke only; no pilot or formal training",
        "input_shape": ["B", 2, POINTS],
        "output_shape": ["B", LAYERS],
        "mapping": "40 + 120 * sigmoid(logits)",
        "smoke_losses": [
            "normalized thickness MSE",
            "teammate weighted SmoothL1 beta=0.05 with 20 all-one smoke weights",
        ],
        "forbidden": [
            "pilot", "formal", "TMM loss", "manufacturing prior", "DAL", "SRL", "Stage42", "Stage43"
        ],
        "B1_parameter_count": b1_count,
        "B1_target_35M_to_50M_pass": False,
        "B1_target_conflict": "the required 12 independent MLP blocks alone are about 50M",
    }
    write_teammate_audit(root, records)
    write_json(root / "config.json", config)
    write_json(root / "dataset_manifest.json", manifest)
    write_csv(
        root / "parameter_audit.csv",
        params,
        ["model", "architecture", "trainable_parameters", "greater_or_equal_to_B0", "target_35M_to_50M", "reason"],
    )
    write_text(root / "architecture_summary.txt", architecture_summary_text())
    return {"manifest": manifest, "params": params, "config": config}


def optimizer_coverage(model_name: str, model: nn.Module, device: torch.device) -> dict[str, Any]:
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=3e-4, weight_decay=1e-4)
    listed = [p for group in optimizer.param_groups for p in group["params"]]
    expected_ids = {id(p) for p in trainable}
    listed_ids = [id(p) for p in listed]
    missing = expected_ids - set(listed_ids)
    duplicate = len(listed_ids) - len(set(listed_ids))
    return {
        "model": model_name,
        "device": str(device),
        "trainable_tensors": len(trainable),
        "optimizer_tensors": len(listed),
        "trainable_elements": sum(p.numel() for p in trainable),
        "missing_trainable_tensors": len(missing),
        "duplicate_optimizer_tensors": duplicate,
        "pass": len(missing) == 0 and duplicate == 0 and len(expected_ids) == len(set(listed_ids)),
    }


def shape_rows(model_name: str, model: nn.Module, x: Tensor, device: torch.device) -> list[dict[str, Any]]:
    """由真实的前向张量而非手算生成 layer shape 审计。"""

    rows = [{"model": model_name, "device": str(device), "tensor": "input", "shape": str(tuple(x.shape))}]
    model.eval()
    with torch.no_grad():
        if model_name == "B0":
            assert isinstance(model, B0TeammateCNNV2Large)
            values = {
                "conv4_feature": model.backbone.features(x),
                "adaptive_pool_concat": model.backbone(x),
                "shared_feature": model.forward_features(x),
                "output_nm": model(x),
            }
        else:
            assert isinstance(model, B1LargeResNetExpertNetwork)
            stages = model.forward_stage_features(x)
            values = {
                "stage1": stages[0],
                "stage2": stages[1],
                "stage3": stages[2],
                "stage4": stages[3],
                "gap_gmp_concat": torch.cat([model._gap_gmp(stage) for stage in stages], dim=1),
                "shared_feature": model.forward_features(x),
                "output_nm": model(x),
            }
    rows.extend(
        {"model": model_name, "device": str(device), "tensor": key, "shape": str(tuple(value.shape))}
        for key, value in values.items()
    )
    return rows


def gradient_groups(model_name: str) -> list[str]:
    return (
        ["backbone", "projector", "hidden_blocks", "output_layer"]
        if model_name == "B0"
        else ["stem", "stage1", "stage2", "stage3", "stage4", "fusion", "hidden_blocks", "expert_heads", "global_correction"]
    )


def gradient_flow(
    model_name: str, model: nn.Module, x: Tensor, target: Tensor, device: torch.device
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """同一次反向同时检验两种 loss 接口是否有限，逐主模块检查非零梯度。"""

    model.train()
    model.zero_grad(set_to_none=True)
    output = model(x)
    mse = mse_normalized(output, target)
    smooth = teammate_weighted_smooth_l1(output, target, torch.ones(LAYERS, device=device))
    total = mse + smooth
    total.backward()
    named = list(model.named_parameters())
    rows: list[dict[str, Any]] = []
    for group in gradient_groups(model_name):
        pairs = [(name, p) for name, p in named if name.startswith(group + ".")]
        grads = [p.grad for _, p in pairs if p.grad is not None]
        finite = all(bool(torch.isfinite(g).all()) for g in grads)
        nonzero = sum(int(torch.count_nonzero(g)) for g in grads)
        norm_sq = sum(float(g.detach().float().pow(2).sum()) for g in grads)
        rows.append(
            {
                "model": model_name,
                "device": str(device),
                "module_group": group,
                "parameter_tensors": len(pairs),
                "gradient_tensors": len(grads),
                "nonzero_gradient_elements": nonzero,
                "gradient_l2_norm": norm_sq ** 0.5,
                "finite": finite,
                "pass": len(pairs) == len(grads) and finite and nonzero > 0,
            }
        )
    model.zero_grad(set_to_none=True)
    return rows, {
        "normalized_mse": float(mse.detach().cpu()),
        "weighted_smooth_l1": float(smooth.detach().cpu()),
        "combined": float(total.detach().cpu()),
    }


def one_batch_descent(model: nn.Module, x: Tensor, target: Tensor, device: torch.device) -> dict[str, Any]:
    """固定单样本 3 步 MSE，只证明优化链路能够下降，不是训练实验。"""

    # 这是只为验证单 batch 梯度链路而设的保守 smoke 步长。先前的 1e-3
    # 会让 90M B1 在第三步发生过冲；它不属于后续 pilot 的优化器选择。
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.0)
    losses, seconds = [], []
    model.train()
    for _ in range(3):
        torch.manual_seed(SMOKE_SEED)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(SMOKE_SEED)
        optimizer.zero_grad(set_to_none=True)
        start = time.perf_counter()
        loss = mse_normalized(model(x), target)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("单 batch loss 出现 NaN/Inf")
        loss.backward()
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        losses.append(float(loss.detach().cpu()))
        seconds.append(time.perf_counter() - start)
    return {
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "loss_decreased": losses[-1] < losses[0],
        "steps": 3,
        "mean_step_seconds": float(np.mean(seconds)),
        "trace": json.dumps(losses),
    }


def checkpoint_reload(
    model_name: str, model: nn.Module, x: Tensor, device: torch.device, root: Path
) -> dict[str, Any]:
    model.eval()
    with torch.no_grad():
        reference = model(x).detach().clone()
    # CPU/GPU 各保存独立 smoke checkpoint，避免后一个设备覆盖前一个设备的
    # 重载证据；这些都是新结果目录中的临时正确性检查权重。
    device_tag = str(device).replace(":", "_")
    path = root / "checkpoints" / f"{model_name.lower()}_smoke_state_dict_{device_tag}.pt"
    torch_save({"state_dict": model.state_dict()}, path)
    restored = build_stage41b_model(model_name).to(device)
    restored.load_state_dict(torch_load(path, device)["state_dict"], strict=True)
    restored.eval()
    with torch.no_grad():
        reloaded = restored(x)
    difference = float((reference - reloaded).abs().max().detach().cpu())
    finite = bool(torch.isfinite(reloaded).all())
    del restored
    return {
        "model": model_name,
        "device": str(device),
        "checkpoint": str(path),
        "max_abs_prediction_difference_nm": difference,
        "output_finite": finite,
        "pass": finite and difference <= 1e-6,
    }


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def smoke_one(
    name: str, device: torch.device, reflectance: Tensor, target: Tensor, sample_index: int, root: Path
) -> dict[str, Any]:
    """一个模型、一个设备的完整 smoke；不会运行多 epoch 或读取 test 作选择。"""

    torch.manual_seed(SMOKE_SEED)
    np.random.seed(SMOKE_SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SMOKE_SEED)
        # 此 Windows/PyTorch 2.8 构建不接受 torch.device("cuda:0") 作为该
        # API 的显式参数；默认当前设备等价且可避免 Invalid device argument。
        torch.cuda.reset_peak_memory_stats()
    model = build_stage41b_model(name).to(device)
    x, y = make_input(reflectance, device), target.to(device=device, dtype=torch.float32)

    model.eval()
    sync(device)
    started = time.perf_counter()
    with torch.no_grad():
        prediction = model(x)
    sync(device)
    forward_seconds = time.perf_counter() - started
    minimum, maximum = float(prediction.min().cpu()), float(prediction.max().cpu())
    finite = bool(torch.isfinite(prediction).all())
    correct_shape = tuple(prediction.shape) == (int(x.shape[0]), LAYERS)

    shapes = shape_rows(name, model, x, device)
    coverage = optimizer_coverage(name, model, device)
    gradients, losses = gradient_flow(name, model, x, y, device)
    decline = one_batch_descent(model, x, y, device)
    reload_result = checkpoint_reload(name, model, x, device, root)
    peak = float(torch.cuda.max_memory_allocated() / 1024**2) if device.type == "cuda" else 0.0

    metrics = [
        {
            "model": name, "device": str(device), "sample_index": sample_index,
            "check": "forward_[B,2,2048]_to_[B,20]", "value": str(tuple(prediction.shape)),
            "pass": correct_shape, "detail": "",
        },
        {
            "model": name, "device": str(device), "sample_index": sample_index,
            "check": "output_range_nm", "value": f"[{minimum:.8f}, {maximum:.8f}]",
            "pass": minimum >= LOW and maximum <= LOW + SPAN,
            "detail": "sigmoid 物理映射应严格落在 (40,160) nm",
        },
        {
            "model": name, "device": str(device), "sample_index": sample_index,
            "check": "output_finite", "value": str(finite), "pass": finite, "detail": "",
        },
        {
            "model": name, "device": str(device), "sample_index": sample_index,
            "check": "normalized_thickness_mse_interface", "value": f"{losses['normalized_mse']:.12g}",
            "pass": np.isfinite(losses["normalized_mse"]), "detail": "smoke only",
        },
        {
            "model": name, "device": str(device), "sample_index": sample_index,
            "check": "teammate_weighted_smooth_l1_interface", "value": f"{losses['weighted_smooth_l1']:.12g}",
            "pass": np.isfinite(losses["weighted_smooth_l1"]), "detail": "beta=0.05; 20 all-one weights; smoke only",
        },
        {
            "model": name, "device": str(device), "sample_index": sample_index,
            "check": "one_batch_mse_loss_declines",
            "value": f"{decline['initial_loss']:.12g} -> {decline['final_loss']:.12g}",
            "pass": decline["loss_decreased"], "detail": f"3 steps; trace={decline['trace']}",
        },
    ]
    compute = {
        "model": name,
        "device": str(device),
        "smoke_batch_size": int(x.shape[0]),
        "forward_seconds": forward_seconds,
        "one_batch_mean_step_seconds": decline["mean_step_seconds"],
        "peak_gpu_memory_mib": peak,
        "pilot_runtime_estimate": "not estimated: B=1 smoke cannot reliably extrapolate a 50-epoch pilot",
        "scope": "correctness smoke only; no pilot was run",
    }
    del prediction, model, x, y
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "metrics": metrics, "shapes": shapes, "coverage": coverage, "gradients": gradients,
        "reload": reload_result, "compute": compute,
    }


def run_smoke(root: Path, device_choice: str) -> dict[str, Any]:
    """CPU smoke 先执行；auto 模式下 CUDA 可用时追加 GPU smoke。"""

    r, y, sample_index = load_fixed_sample()
    if device_choice == "cpu":
        devices = [torch.device("cpu")]
    elif device_choice == "cuda":
        devices = [torch.device("cuda:0")] if torch.cuda.is_available() else []
    else:
        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda:0"))

    metrics, shapes, coverage, gradients, reloads, compute, failures = [], [], [], [], [], [], []
    if not devices:
        failures.append({"model": "all", "device": "cuda:0", "error": "CUDA unavailable"})
    for device in devices:
        for name in ("B0", "B1"):
            print(f"[Stage41B] smoke {name} on {device}", flush=True)
            try:
                outcome = smoke_one(name, device, r, y, sample_index, root)
                metrics.extend(outcome["metrics"])
                shapes.extend(outcome["shapes"])
                coverage.append(outcome["coverage"])
                gradients.extend(outcome["gradients"])
                reloads.append(outcome["reload"])
                compute.append(outcome["compute"])
                print(f"[Stage41B] complete {name} on {device}", flush=True)
            except Exception as error:
                failures.append({"model": name, "device": str(device), "error": repr(error)})
                print(f"[Stage41B] failed {name} on {device}: {error!r}", flush=True)
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    metric_rows = metrics + [
        {
            "model": item["model"], "device": item["device"], "sample_index": sample_index,
            "check": "smoke_exception", "value": "", "pass": False, "detail": item["error"],
        } for item in failures
    ]
    write_csv(root / "smoke_metrics.csv", metric_rows, ["model", "device", "sample_index", "check", "value", "pass", "detail"])
    write_csv(root / "layer_shapes.csv", shapes, ["model", "device", "tensor", "shape"])
    write_csv(
        root / "optimizer_parameter_coverage.csv", coverage,
        ["model", "device", "trainable_tensors", "optimizer_tensors", "trainable_elements",
         "missing_trainable_tensors", "duplicate_optimizer_tensors", "pass"],
    )
    write_csv(
        root / "gradient_flow.csv", gradients,
        ["model", "device", "module_group", "parameter_tensors", "gradient_tensors",
         "nonzero_gradient_elements", "gradient_l2_norm", "finite", "pass"],
    )
    write_csv(
        root / "checkpoint_reload_test.csv", reloads,
        ["model", "device", "checkpoint", "max_abs_prediction_difference_nm", "output_finite", "pass"],
    )
    write_csv(
        root / "compute_estimate.csv", compute,
        ["model", "device", "smoke_batch_size", "forward_seconds", "one_batch_mean_step_seconds",
         "peak_gpu_memory_mib", "pilot_runtime_estimate", "scope"],
    )
    return {
        "sample_index": sample_index, "metrics": metrics, "coverage": coverage,
        "gradients": gradients, "reloads": reloads, "compute": compute, "failures": failures,
    }


def write_report(root: Path, static: dict[str, Any], smoke: dict[str, Any] | None) -> None:
    params = {row["model"]: row["trainable_parameters"] for row in static["params"]}
    if smoke is None:
        smoke_text = "本次只运行了预审计，未请求 smoke。"
    else:
        metric_ok = bool(smoke["metrics"]) and all(bool(row["pass"]) for row in smoke["metrics"])
        grad_ok = bool(smoke["gradients"]) and all(bool(row["pass"]) for row in smoke["gradients"])
        reload_ok = bool(smoke["reloads"]) and all(bool(row["pass"]) for row in smoke["reloads"])
        smoke_text = (
            f"固定 train 样本 index={smoke['sample_index']}。基础 smoke 全通过={metric_ok}；"
            f"梯度组全通过={grad_ok}；checkpoint 重载全通过={reload_ok}；"
            f"隔离失败数={len(smoke['failures'])}。详细行见对应 CSV。"
        )
    text = f"""# Stage41B 大型网络迁移与升级：预审计与 Smoke 报告

## 本轮完成的事

本轮完成 B0 和 B1 的源码/数据审计、参数统计、真实 shape、CPU smoke，以及 CUDA
可用时的 GPU smoke。没有启动 50 epoch pilot、formal、多 seed、TMM loss、制造先验、
DAL、SRL、Stage42 或 Stage43。

## 冻结任务

Air / (SiO2 / TiO2)^10 / Si；20 个独立厚度；输入 [B,2,2048]；输出 [B,20]；
厚度映射为 40+120*sigmoid(logits) nm。缓存及 split 哈希已在 dataset_manifest.json 中核验。

## 模型

B0 是队友 cnn_v2_large 的源码复制迁移版，而不是运行时跨项目 import。详细的真实源码
审计在 teammate_code_audit.md，架构细节在 teammate_architecture.txt。
B0 的精确可训练参数量为 {params['B0']:,}。

B1 采用指定的 [3,4,6,3] 1D ResNet bottleneck、四 stage GAP+GMP 融合、12 个
独立残差 MLP、20 个层专家头和全局修正头。精确参数量为 {params['B1']:,}。
它大于 B0，但不满足 35M~50M 目标：12 个指定的独立 1024->2048->1024 block
本身已约 50.36M，完整 B1 必然超过 50M。为保持结构真实，本轮没有删 block、共享权重
或缩小 ResNet 来伪造参数范围。

## Smoke

{smoke_text}

两种 loss 均仅验证接口：冻结主线的归一化厚度 MSE，以及队友 beta=0.05 的
weighted SmoothL1。后者在 20 层 smoke 中使用全 1 权重，不是正式 loss 决策。

## 后续建议（不自动执行）

只有确认愿意承担 B1 约 90M 参数的训练成本后，才应另建严格受控的 50 epoch pilot
入口，并预先锁定模型、loss、batch/microbatch、优化器、epoch、评价集与解锁门槛。
本脚本故意不含 pilot 命令，以避免本轮 smoke 意外进入长训练。
"""
    write_text(root / "implementation_report.md", text)


# ---------------------------------------------------------------------------
# B1_50M 候选审计。此部分刻意写在独立子目录，绝不修改既有 B1_XL_90M
# preaudit/smoke 的 CSV、checkpoint 或报告。
# ---------------------------------------------------------------------------


def candidate_root(parent: Path) -> Path:
    """返回 B1_50M 的隔离结果目录，不使用或清理旧根目录中的文件。"""

    return parent / "b1_50m_candidate"


def b1_50m_parameter_rows() -> list[dict[str, Any]]:
    """只审计允许的 320/352/384 三个瓶颈宽度，并选最接近 50M 的合法项。"""

    rows: list[dict[str, Any]] = []
    for width in (320, 352, 384):
        model = B1LargeResNetExpertNetwork(mlp_bottleneck_dim=width)
        count = count_trainable_parameters(model)
        rows.append(
            {
                "model": f"B1_bottleneck_{width}",
                "mlp_bottleneck_width": width,
                "trainable_parameters": count,
                "within_45M_to_50M": 45_000_000 <= count <= 50_000_000,
                "not_over_50M": count <= 50_000_000,
                "distance_to_50M": abs(50_000_000 - count),
                "selected": False,
            }
        )
        del model
        gc.collect()
    eligible = [row for row in rows if bool(row["not_over_50M"])]
    if not eligible:
        raise RuntimeError("320/352/384 三个允许瓶颈宽度均超过 50M，不能按规范选择。")
    selected = min(eligible, key=lambda row: int(row["distance_to_50M"]))
    selected["selected"] = True
    if int(selected["mlp_bottleneck_width"]) != B1_50M.mlp_bottleneck_dim:
        raise RuntimeError("B1_50M 类的固定瓶颈与预审计选择不一致。")
    return rows


def candidate_comparison_rows(width_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """输出 B0、保留的 XL 和新候选的参数/结构对照；XL 仅实例化计数。"""

    b0 = B0TeammateCNNV2Large()
    xl = B1_XL_90M()
    candidate = B1_50M()
    counts = {
        "B0": count_trainable_parameters(b0),
        "B1_XL_90M": count_trainable_parameters(xl),
        "B1_50M": count_trainable_parameters(candidate),
    }
    selected_width = next(int(row["mlp_bottleneck_width"]) for row in width_rows if row["selected"])
    rows = [
        {
            "model": "B0",
            "role": "队友 cnn_v2_large 受控迁移基线",
            "mlp_bottleneck_width": "not_applicable",
            "trainable_parameters": counts["B0"],
            "resnet_stages": "not_applicable",
            "residual_mlp_blocks": 10,
            "expert_heads": 0,
            "status": "capacity candidate",
        },
        {
            "model": "B1_XL_90M",
            "role": "既有保留结果；本轮只读参数，不 smoke、不训练、不覆盖",
            "mlp_bottleneck_width": 2048,
            "trainable_parameters": counts["B1_XL_90M"],
            "resnet_stages": "[3,4,6,3]",
            "residual_mlp_blocks": 12,
            "expert_heads": 20,
            "status": "preserved_only",
        },
        {
            "model": "B1_50M",
            "role": "正式 pilot 候选；仅将每个 MLP block 改为 1024→384→1024",
            "mlp_bottleneck_width": selected_width,
            "trainable_parameters": counts["B1_50M"],
            "resnet_stages": "[3,4,6,3]",
            "residual_mlp_blocks": 12,
            "expert_heads": 20,
            "status": "candidate_audited",
        },
    ]
    del b0, xl, candidate
    gc.collect()
    return rows


def load_fixed_subset(count: int) -> tuple[Tensor, Tensor, np.ndarray]:
    """按冻结 ``train_idx[:count]`` 读取，不使用 validation/test 进行能力门槛选择。"""

    if count < 1:
        raise ValueError("固定子集大小必须为正数。")
    with np.load(SPLIT, allow_pickle=False) as splits:
        indices = np.asarray(splits["train_idx"][:count], dtype=np.int64).copy()
    if indices.shape[0] != count:
        raise RuntimeError(f"冻结 train split 只有 {indices.shape[0]} 个样本，少于请求的 {count}。")
    with np.load(DATASET, allow_pickle=False) as data:
        reflectance = np.asarray(data["reflectance"][indices], dtype=np.float32).copy()
        thickness = np.asarray(data["thickness"][indices], dtype=np.float32).copy()
    if np.any(thickness < LOW) or np.any(thickness >= LOW + SPAN):
        raise RuntimeError("固定能力检查标签不在 [40,160) nm 内。")
    return torch.from_numpy(reflectance), torch.from_numpy((thickness - LOW) / SPAN), indices


def build_capacity_model(name: str, device: torch.device) -> nn.Module:
    """能力检查共同的模型状态：B1 dropout=0，所有 BatchNorm 处于冻结统计量模式。"""

    if name == "B0":
        model: nn.Module = B0TeammateCNNV2Large()
    elif name == "B1_50M":
        model = B1_50M(dropout=0.0)
    else:
        raise ValueError(f"能力检查不允许的模型: {name}")
    return model.to(device)


def frozen_batchnorm_eval(model: nn.Module) -> None:
    """训练权重但固定 BN running statistics；B0 没有 BN，调用后无副作用。"""

    model.train()
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def set_capacity_training_mode(model: nn.Module, batchnorm_policy: str) -> None:
    """设置容量检查时的训练态 BatchNorm 行为。

    ``frozen_initial_calibrated`` 是旧检查使用的历史策略：只在随机初值时
    校准一次统计量，然后固定。它保留在代码中仅用于复现实验记录。
    ``live_microbatch`` 是 B1 的修复策略：每个 micro-batch 正常更新 BN
    统计量；在梯度累积下这等价于明确采用 ghost BatchNorm，而不是伪装成
    有效 batch=256 的普通 BatchNorm。
    """

    model.train()
    if batchnorm_policy == "live_microbatch":
        return
    if batchnorm_policy == "frozen_initial_calibrated":
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
        return
    raise ValueError(f"未知的 BatchNorm 容量检查策略: {batchnorm_policy}")


def calibrate_batchnorm(model: nn.Module, reflectance: Tensor, device: torch.device, microbatch: int) -> None:
    """在同一固定训练子集上更新一次 BN 统计量，再冻结统计量。

    B0 没有 BatchNorm，调用后不会产生副作用。两种容量检查都使用同一校准策略，
    使微批累积不会成为 B1 的隐含额外变量。
    """

    if not any(isinstance(module, nn.modules.batchnorm._BatchNorm) for module in model.modules()):
        return
    model.train()
    with torch.no_grad():
        for start in range(0, int(reflectance.shape[0]), microbatch):
            model(make_input(reflectance[start:start + microbatch], device))
    frozen_batchnorm_eval(model)


def prediction_metrics(model: nn.Module, reflectance: Tensor, target_norm: Tensor, device: torch.device,
                       microbatch: int) -> dict[str, float]:
    """以固定微批推理，返回物理 nm MAE 及预测/真实偏差标准差比。"""

    model.eval()
    predictions: list[Tensor] = []
    with torch.no_grad():
        for start in range(0, int(reflectance.shape[0]), microbatch):
            x = make_input(reflectance[start:start + microbatch], device)
            predictions.append(model(x).cpu())
    pred_nm = torch.cat(predictions, dim=0)
    target_nm = LOW + SPAN * target_norm.cpu()
    error = pred_nm - target_nm
    target_deviation = target_nm - target_nm.mean(dim=0, keepdim=True)
    prediction_deviation = pred_nm - pred_nm.mean(dim=0, keepdim=True)
    target_std = float(target_deviation.std(unbiased=False).mean())
    prediction_std = float(prediction_deviation.std(unbiased=False).mean())
    return {
        "normalized_mse": float(F.mse_loss((pred_nm - LOW) / SPAN, target_norm.cpu())),
        "physical_mae_nm": float(error.abs().mean()),
        "physical_rmse_nm": float(error.square().mean().sqrt()),
        "std_ratio": prediction_std / target_std if target_std > 0.0 else float("nan"),
        "prediction_min_nm": float(pred_nm.min()),
        "prediction_max_nm": float(pred_nm.max()),
        "finite": bool(torch.isfinite(pred_nm).all()),
    }


def run_capacity_check(model_name: str, reflectance: Tensor, target_norm: Tensor, indices: np.ndarray,
                       root: Path, device: torch.device, *, mode: str, microbatch: int,
                       calibration_reflectance: Tensor,
                       effective_batch: int, max_steps: int = 2000,
                       learning_rate: float = 1e-3,
                       batchnorm_policy: str = "frozen_initial_calibrated") -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """统一的有限子集拟合检查。

    这不是 pilot：它只拟合同一冻结 train 子集，以确认模型容量、输出映射和梯度链路。
    对 256 样本，两个模型均以 microbatch=8、梯度累积 32 次实现相同有效 batch=256；
    不因 OOM 或模型大小给某一个模型改变训练协议。
    """

    if effective_batch % microbatch != 0:
        raise ValueError("effective_batch 必须能被 microbatch 整除。")
    torch.manual_seed(SMOKE_SEED)
    np.random.seed(SMOKE_SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SMOKE_SEED)
        # 当前 Windows/PyTorch 构建需要对当前 CUDA 设备使用无参 API。
        torch.cuda.reset_peak_memory_stats()
    model = build_capacity_model(model_name, device)
    if batchnorm_policy == "frozen_initial_calibrated":
        calibrate_batchnorm(model, calibration_reflectance, device, microbatch)
    elif batchnorm_policy != "live_microbatch":
        raise ValueError(f"未知的 BatchNorm 容量检查策略: {batchnorm_policy}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.0)
    accumulation_steps = effective_batch // microbatch
    curves: list[dict[str, Any]] = []
    start_time = time.perf_counter()
    threshold = 0.5 if mode == "single" else 3.0
    metrics: dict[str, float] = {}
    for step in range(1, max_steps + 1):
        set_capacity_training_mode(model, batchnorm_policy)
        optimizer.zero_grad(set_to_none=True)
        # 对 single 样本重复到 16；其余模式正好按 256 的固定样本分块。
        if mode == "single":
            r_step = reflectance[:1].expand(effective_batch, -1)
            y_step = target_norm[:1].expand(effective_batch, -1)
        else:
            r_step, y_step = reflectance, target_norm
        for begin in range(0, effective_batch, microbatch):
            x = make_input(r_step[begin:begin + microbatch], device)
            y = y_step[begin:begin + microbatch].to(device=device, dtype=torch.float32)
            loss = mse_normalized(model(x), y) / accumulation_steps
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"{model_name} {mode} 在 step={step} 出现 NaN/Inf loss")
            loss.backward()
        optimizer.step()
        if step == 1 or step % 25 == 0 or step == max_steps:
            metrics = prediction_metrics(model, reflectance, target_norm, device, microbatch)
            curves.append({
                "model": model_name, "mode": mode, "step": step,
                "sample_count": int(reflectance.shape[0]), "microbatch": microbatch,
                "effective_batch": effective_batch, **metrics,
            })
            if metrics["physical_mae_nm"] <= threshold:
                break
    elapsed = time.perf_counter() - start_time
    if not metrics:
        metrics = prediction_metrics(model, reflectance, target_norm, device, microbatch)
    peak = float(torch.cuda.max_memory_allocated() / 1024**2) if device.type == "cuda" else 0.0
    summary: dict[str, Any] = {
        "model": model_name,
        "mode": mode,
        "device": str(device),
        "sample_count": int(reflectance.shape[0]),
        "fixed_indices_sha256": hashlib.sha256(indices.tobytes()).hexdigest(),
        "first_index": int(indices[0]),
        "last_index": int(indices[-1]),
        "microbatch": microbatch,
        "gradient_accumulation_steps": accumulation_steps,
        "effective_batch": effective_batch,
        "optimizer": "AdamW",
        "learning_rate": learning_rate,
        "weight_decay": 0.0,
        "dropout": 0.0,
        "batchnorm": batchnorm_policy,
        "loss": "normalized thickness MSE",
        "steps_run": curves[-1]["step"],
        "max_steps": max_steps,
        "elapsed_seconds": elapsed,
        "peak_gpu_memory_mib": peak,
        "mae_threshold_nm": threshold,
        "mae_threshold_pass": metrics["physical_mae_nm"] <= threshold,
        **metrics,
    }
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary, curves


def run_b1_50m_smoke(root: Path, device_choice: str) -> dict[str, Any]:
    """B1_50M 独立 CPU/GPU smoke，输出列与旧 smoke 相同但保存在新子目录。"""

    r, y, sample_index = load_fixed_sample()
    if device_choice == "cpu":
        devices = [torch.device("cpu")]
    elif device_choice == "cuda":
        devices = [torch.device("cuda:0")] if torch.cuda.is_available() else []
    else:
        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda:0"))
    metrics, shapes, coverage, gradients, reloads, compute, failures = [], [], [], [], [], [], []
    for device in devices:
        print(f"[Stage41B B1_50M] smoke on {device}", flush=True)
        try:
            outcome = smoke_one("B1_50M", device, r, y, sample_index, root)
            metrics.extend(outcome["metrics"])
            shapes.extend(outcome["shapes"])
            coverage.append(outcome["coverage"])
            gradients.extend(outcome["gradients"])
            reloads.append(outcome["reload"])
            compute.append(outcome["compute"])
        except Exception as error:
            failures.append({"model": "B1_50M", "device": str(device), "error": repr(error)})
            if device.type == "cuda":
                torch.cuda.empty_cache()
    write_csv(root / "smoke_metrics.csv", metrics + [
        {"model": row["model"], "device": row["device"], "sample_index": sample_index,
         "check": "smoke_exception", "value": "", "pass": False, "detail": row["error"]}
        for row in failures
    ], ["model", "device", "sample_index", "check", "value", "pass", "detail"])
    write_csv(root / "layer_shapes.csv", shapes, ["model", "device", "tensor", "shape"])
    write_csv(root / "optimizer_parameter_coverage.csv", coverage,
              ["model", "device", "trainable_tensors", "optimizer_tensors", "trainable_elements",
               "missing_trainable_tensors", "duplicate_optimizer_tensors", "pass"])
    write_csv(root / "gradient_flow.csv", gradients,
              ["model", "device", "module_group", "parameter_tensors", "gradient_tensors",
               "nonzero_gradient_elements", "gradient_l2_norm", "finite", "pass"])
    write_csv(root / "checkpoint_reload_test.csv", reloads,
              ["model", "device", "checkpoint", "max_abs_prediction_difference_nm", "output_finite", "pass"])
    write_csv(root / "compute_estimate.csv", compute,
              ["model", "device", "smoke_batch_size", "forward_seconds", "one_batch_mean_step_seconds",
               "peak_gpu_memory_mib", "pilot_runtime_estimate", "scope"])
    return {"metrics": metrics, "coverage": coverage, "gradients": gradients,
            "reloads": reloads, "compute": compute, "failures": failures, "sample_index": sample_index}


def run_candidate_capacity(root: Path, device_choice: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """检查 B0 与 B1_50M 的单样本、固定 256 样本容量。

    数据、损失、固定子集、microbatch 和有效 batch 一致。B1 的学习率使用
    已由 repair_low_lr_verification_v1 验证过的 1e-4；旧版把 B0 的 1e-3
    直接套用给 49M ResNet，导致 B1 收缩到逐层均值，不能再作为默认配置。
    """

    device = torch.device("cuda:0") if device_choice != "cpu" and torch.cuda.is_available() else torch.device("cpu")
    r1, y1, idx1 = load_fixed_subset(1)
    r256, y256, idx256 = load_fixed_subset(256)
    manifest = [
        {"subset": "single", "split": "train_idx[:1]", "count": 1, "indices_sha256": hashlib.sha256(idx1.tobytes()).hexdigest(),
         "first_index": int(idx1[0]), "last_index": int(idx1[-1])},
        {"subset": "fixed256", "split": "train_idx[:256]", "count": 256, "indices_sha256": hashlib.sha256(idx256.tobytes()).hexdigest(),
         "first_index": int(idx256[0]), "last_index": int(idx256[-1])},
    ]
    write_csv(root / "capacity_fixed_subset_manifest.csv", manifest,
              ["subset", "split", "count", "indices_sha256", "first_index", "last_index"])
    summaries: list[dict[str, Any]] = []
    curves: list[dict[str, Any]] = []
    for name in ("B0", "B1_50M"):
        learning_rate = 1e-4 if name == "B1_50M" else 1e-3
        print(f"[Stage41B B1_50M] capacity single: {name} on {device}", flush=True)
        summary, rows = run_capacity_check(name, r1, y1, idx1, root, device, mode="single", microbatch=8,
                                           calibration_reflectance=r256, effective_batch=16,
                                           learning_rate=learning_rate)
        summaries.append(summary)
        curves.extend(rows)
        print(f"[Stage41B B1_50M] capacity fixed256: {name} on {device}", flush=True)
        summary, rows = run_capacity_check(name, r256, y256, idx256, root, device, mode="fixed256", microbatch=8,
                                           calibration_reflectance=r256, effective_batch=256,
                                           learning_rate=learning_rate)
        summaries.append(summary)
        curves.extend(rows)
    fields = ["model", "mode", "device", "sample_count", "fixed_indices_sha256", "first_index", "last_index",
              "microbatch", "gradient_accumulation_steps", "effective_batch", "optimizer", "learning_rate",
              "weight_decay", "dropout", "batchnorm", "loss", "steps_run", "max_steps", "elapsed_seconds",
              "peak_gpu_memory_mib", "mae_threshold_nm", "mae_threshold_pass", "normalized_mse", "physical_mae_nm",
              "physical_rmse_nm", "std_ratio", "prediction_min_nm", "prediction_max_nm", "finite"]
    write_csv(root / "capacity_single_sample.csv", [row for row in summaries if row["mode"] == "single"], fields)
    write_csv(root / "capacity_fixed256.csv", [row for row in summaries if row["mode"] == "fixed256"], fields)
    write_csv(root / "capacity_curves.csv", curves,
              ["model", "mode", "step", "sample_count", "microbatch", "effective_batch", "normalized_mse",
               "physical_mae_nm", "physical_rmse_nm", "std_ratio", "prediction_min_nm", "prediction_max_nm", "finite"])
    return summaries, curves


def run_gradient_accumulation_equivalence(root: Path, device: torch.device) -> list[dict[str, Any]]:
    """验证 16 个样本的一次完整更新与 8×2 梯度累积是否一致。

    此检查特意使用历史 frozen-BN 设定，排除 BatchNorm 的 batch 统计差异，
    只验证损失缩放和梯度累积本身没有实现错误。
    """

    reflectance, target_norm, _ = load_fixed_subset(256)
    reflectance, target_norm = reflectance[:16], target_norm[:16]
    torch.manual_seed(SMOKE_SEED)
    np.random.seed(SMOKE_SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SMOKE_SEED)
        torch.cuda.reset_peak_memory_stats()

    seed_model = build_capacity_model("B1_50M", device)
    calibrate_batchnorm(seed_model, reflectance, device, microbatch=8)
    initial_state = {key: value.detach().cpu().clone() for key, value in seed_model.state_dict().items()}
    del seed_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    def build_from_initial_state() -> nn.Module:
        model = build_capacity_model("B1_50M", device)
        model.load_state_dict(initial_state, strict=True)
        set_capacity_training_mode(model, "frozen_initial_calibrated")
        return model

    full = build_from_initial_state()
    full_optimizer = torch.optim.AdamW(full.parameters(), lr=1e-4, weight_decay=0.0)
    full_optimizer.zero_grad(set_to_none=True)
    full_loss = mse_normalized(full(make_input(reflectance, device)), target_norm.to(device=device, dtype=torch.float32))
    full_loss.backward()
    full_grads = {name: parameter.grad.detach().cpu().clone() for name, parameter in full.named_parameters()}
    full_optimizer.step()
    full_parameters = {name: parameter.detach().cpu().clone() for name, parameter in full.named_parameters()}
    full_loss_value = float(full_loss.detach().cpu())
    del full, full_optimizer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    accumulated = build_from_initial_state()
    accumulated_optimizer = torch.optim.AdamW(accumulated.parameters(), lr=1e-4, weight_decay=0.0)
    accumulated_optimizer.zero_grad(set_to_none=True)
    accumulated_loss_value = 0.0
    for start in range(0, 16, 8):
        x = make_input(reflectance[start:start + 8], device)
        y = target_norm[start:start + 8].to(device=device, dtype=torch.float32)
        loss = mse_normalized(accumulated(x), y)
        accumulated_loss_value += float(loss.detach().cpu()) / 2.0
        (loss / 2.0).backward()
    max_gradient_difference = max(
        float((parameter.grad.detach().cpu() - full_grads[name]).abs().max())
        for name, parameter in accumulated.named_parameters()
    )
    accumulated_optimizer.step()
    max_parameter_difference = max(
        float((parameter.detach().cpu() - full_parameters[name]).abs().max())
        for name, parameter in accumulated.named_parameters()
    )
    del accumulated, accumulated_optimizer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    tolerance = 1e-5
    rows = [
        {"check": "loss", "reference": full_loss_value, "accumulated": accumulated_loss_value,
         "max_abs_difference": abs(full_loss_value - accumulated_loss_value), "tolerance": tolerance,
         "pass": abs(full_loss_value - accumulated_loss_value) <= tolerance},
        {"check": "gradient", "reference": "full_batch_16", "accumulated": "microbatch_8_x_2",
         "max_abs_difference": max_gradient_difference, "tolerance": tolerance,
         "pass": max_gradient_difference <= tolerance},
        {"check": "one_step_parameter", "reference": "full_batch_16", "accumulated": "microbatch_8_x_2",
         "max_abs_difference": max_parameter_difference, "tolerance": tolerance,
         "pass": max_parameter_difference <= tolerance},
    ]
    write_csv(root / "gradient_accumulation_equivalence.csv", rows,
              ["check", "reference", "accumulated", "max_abs_difference", "tolerance", "pass"])
    return rows


def run_b1_repair_matrix(root: Path, device: torch.device) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """只改变 BN 策略和学习率的短程消融，不改变 B1 的网络结构。"""

    reflectance, target_norm, indices = load_fixed_subset(256)
    variants = [
        ("frozen_bn_lr1e-4", "frozen_initial_calibrated", 1e-4),
        ("live_bn_lr1e-3", "live_microbatch", 1e-3),
        ("live_bn_lr3e-4", "live_microbatch", 3e-4),
        ("live_bn_lr1e-4", "live_microbatch", 1e-4),
    ]
    summaries: list[dict[str, Any]] = []
    curves: list[dict[str, Any]] = []
    for variant, batchnorm_policy, learning_rate in variants:
        print(f"[Stage41B repair] {variant} on {device}", flush=True)
        summary, rows = run_capacity_check(
            "B1_50M", reflectance, target_norm, indices, root, device,
            mode="repair_fixed256", microbatch=8, calibration_reflectance=reflectance,
            effective_batch=256, max_steps=25, learning_rate=learning_rate,
            batchnorm_policy=batchnorm_policy,
        )
        summary["variant"] = variant
        summaries.append(summary)
        for row in rows:
            row["variant"] = variant
            row["batchnorm_policy"] = batchnorm_policy
            row["learning_rate"] = learning_rate
        curves.extend(rows)
    fields = ["variant", "model", "mode", "device", "sample_count", "fixed_indices_sha256", "first_index",
              "last_index", "microbatch", "gradient_accumulation_steps", "effective_batch", "optimizer",
              "learning_rate", "weight_decay", "dropout", "batchnorm", "loss", "steps_run", "max_steps",
              "elapsed_seconds", "peak_gpu_memory_mib", "mae_threshold_nm", "mae_threshold_pass",
              "normalized_mse", "physical_mae_nm", "physical_rmse_nm", "std_ratio", "prediction_min_nm",
              "prediction_max_nm", "finite"]
    write_csv(root / "repair_matrix.csv", summaries, fields)
    write_csv(root / "repair_matrix_curves.csv", curves,
              ["variant", "model", "mode", "step", "sample_count", "microbatch", "effective_batch",
               "learning_rate", "batchnorm_policy", "normalized_mse", "physical_mae_nm", "physical_rmse_nm",
               "std_ratio", "prediction_min_nm", "prediction_max_nm", "finite"])
    return summaries, curves


def run_b1_50m_repair_diagnosis(parent_root: Path, device_choice: str) -> None:
    """Stage41B 的隔离修复诊断；从不启动 pilot 或 formal。"""

    root = candidate_root(parent_root) / "repair_diagnosis_v1"
    root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0") if device_choice != "cpu" and torch.cuda.is_available() else torch.device("cpu")
    write_json(root / "config.json", {
        "scope": "B1_50M capacity-collapse repair diagnosis only",
        "forbidden": ["pilot", "formal", "Stage42", "Stage43", "TMM loss", "physical loss"],
        "frozen_data_manifest": frozen_manifest(),
        "matrix": [
            "frozen BN, lr=1e-4", "live microbatch BN, lr=1e-3",
            "live microbatch BN, lr=3e-4", "live microbatch BN, lr=1e-4",
        ],
        "fixed256": "train_idx[:256]",
        "microbatch": 8,
        "effective_batch": 256,
        "max_steps_per_matrix_cell": 25,
    })
    equivalence = run_gradient_accumulation_equivalence(root, device)
    matrix, _ = run_b1_repair_matrix(root, device)
    best = min(matrix, key=lambda row: float(row["physical_mae_nm"]))
    lines = [
        "# Stage41B B1_50M 容量塌缩修复诊断",
        "",
        "本目录仅包含梯度累计等价性检查和 25 步 BN/学习率消融；未启动 pilot 或 formal。",
        "",
        "## 梯度累计",
        "",
        *[f"- {row['check']}: 最大差异={row['max_abs_difference']}, 通过={row['pass']}。" for row in equivalence],
        "",
        "## 短程消融",
        "",
        *[
            f"- {row['variant']}: MAE={row['physical_mae_nm']:.6f} nm, "
            f"std ratio={row['std_ratio']:.6g}, MSE={row['normalized_mse']:.8f}, "
            f"steps={row['steps_run']}。"
            for row in matrix
        ],
        "",
        f"25 步内 MAE 最低的条件为 {best['variant']}。这只用于确定下一步修复验证配置，"
        "不构成 pilot 或泛化结论。",
    ]
    write_text(root / "repair_diagnosis_report.md", "\n".join(lines) + "\n")
    print(f"[Stage41B repair] diagnosis complete: {root}", flush=True)


def run_b1_50m_low_lr_verification(parent_root: Path, device_choice: str) -> None:
    """验证已识别的最小修复：保留历史 BN 设定，仅将 B1 学习率降为 1e-4。

    这一步不把 BN 策略和学习率同时改动，因而可以直接判断前述均值塌缩是否由
    1e-3 的过大更新主导。结果独立保存，绝不覆盖旧 capacity CSV。
    """

    root = candidate_root(parent_root) / "repair_low_lr_verification_v1"
    root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0") if device_choice != "cpu" and torch.cuda.is_available() else torch.device("cpu")
    reflectance, target_norm, indices = load_fixed_subset(256)
    write_json(root / "config.json", {
        "scope": "B1_50M fixed256 low-learning-rate repair verification only",
        "forbidden": ["pilot", "formal", "Stage42", "Stage43", "TMM loss", "physical loss"],
        "frozen_data_manifest": frozen_manifest(),
        "fixed256": "train_idx[:256]",
        "microbatch": 8,
        "effective_batch": 256,
        "learning_rate": 1e-4,
        "batchnorm_policy": "frozen_initial_calibrated",
        "max_steps": 500,
    })
    summary, curves = run_capacity_check(
        "B1_50M", reflectance, target_norm, indices, root, device,
        mode="repair_fixed256_low_lr", microbatch=8, calibration_reflectance=reflectance,
        effective_batch=256, max_steps=500, learning_rate=1e-4,
        batchnorm_policy="frozen_initial_calibrated",
    )
    fields = ["model", "mode", "device", "sample_count", "fixed_indices_sha256", "first_index", "last_index",
              "microbatch", "gradient_accumulation_steps", "effective_batch", "optimizer", "learning_rate",
              "weight_decay", "dropout", "batchnorm", "loss", "steps_run", "max_steps", "elapsed_seconds",
              "peak_gpu_memory_mib", "mae_threshold_nm", "mae_threshold_pass", "normalized_mse",
              "physical_mae_nm", "physical_rmse_nm", "std_ratio", "prediction_min_nm", "prediction_max_nm", "finite"]
    write_csv(root / "repair_low_lr_fixed256.csv", [summary], fields)
    write_csv(root / "repair_low_lr_curve.csv", curves,
              ["model", "mode", "step", "sample_count", "microbatch", "effective_batch", "normalized_mse",
               "physical_mae_nm", "physical_rmse_nm", "std_ratio", "prediction_min_nm", "prediction_max_nm", "finite"])
    write_text(root / "repair_low_lr_report.md", "\n".join([
        "# Stage41B B1_50M 低学习率修复验证",
        "",
        "本验证只将历史 fixed256 容量检查的学习率从 1e-3 降至 1e-4；数据、模型、损失、dropout、"
        "microbatch、有效 batch 和初始一次 BN 校准均保持不变。未启动 pilot 或 formal。",
        "",
        f"最终 MAE：{summary['physical_mae_nm']:.6f} nm；std ratio：{summary['std_ratio']:.6g}；"
        f"步数：{summary['steps_run']}；固定256 门槛通过：{summary['mae_threshold_pass']}。",
    ]) + "\n")
    print(f"[Stage41B repair] low-lr verification complete: {root}", flush=True)


def write_b1_50m_report(root: Path, width_rows: list[dict[str, Any]], comparison: list[dict[str, Any]],
                         smoke: dict[str, Any], capacities: list[dict[str, Any]]) -> None:
    selected = next(row for row in width_rows if row["selected"])
    lines = [
        "# Stage41B B1_50M 候选：受控预审计与能力检查",
        "",
        "## 边界",
        "",
        "本目录独立于根目录中既有 B1_XL_90M 的结果。B1_XL_90M 未被删除、重训、smoke 或覆盖。",
        "本轮没有执行 50 epoch pilot、formal、Stage42/43、TMM/物理 loss、制造先验、DAL 或 SRL。",
        "",
        "## 参数选择",
        "",
        f"仅预审计允许的 320/352/384；选中 {selected['mlp_bottleneck_width']}，参数量 {selected['trainable_parameters']:,}。",
        "B1_50M 与 XL 相比仅把 12 个互不共享的 residual MLP 从 1024→2048→1024 改为 1024→384→1024；",
        "ResNet-50 [3,4,6,3]、四个 stage、GAP+GMP、1024 共享特征、20 个 expert、全局修正头和 residual scale=0.1 均未改变。",
        "",
        "## Smoke",
        "",
        f"B1_50M smoke 失败数：{len(smoke['failures'])}。具体前向 shape、梯度、优化器覆盖、有限性、checkpoint 重载和单 batch 下降见同目录 CSV。",
        "",
        "## 固定样本容量检查",
        "",
        "全部从冻结 train_idx[:1] / train_idx[:256] 读取。损失为 normalized thickness MSE；AdamW(weight_decay=0)，",
        "B0 使用 1e-3；B1_50M 使用经 fixed256 修复验证的 1e-4，避免将 B0 的高学习率错误套用给深层 ResNet。",
        "dropout=0，BatchNorm 统计量冻结。两个模型在 256 样本均使用 microbatch=8、累积 32 次、有效 batch=256；",
        "单样本重复为有效 batch=16。最多 2000 步、每 25 步记录，达到单样本 MAE≤0.5nm 或固定256 MAE≤3.0nm 即停止。",
        "",
    ]
    for row in capacities:
        lines.append(
            f"- {row['model']} {row['mode']}: MAE={row['physical_mae_nm']:.6f} nm, "
            f"std ratio={row['std_ratio']:.6f}, steps={row['steps_run']}, 门槛通过={row['mae_threshold_pass']}。"
        )
    # 这是一项容量诊断，而不是 pilot 的自动批准器。除 MAE 外，固定 256
    # 样本的有限性与输出分布（std ratio）也必须由研究者一起审阅。
    # 因此脚本只报告“MAE 容量门槛是否满足”，绝不自行把结果解释为可跑 pilot。
    capacity_mae_ready = (not smoke["failures"] and all(bool(row["mae_threshold_pass"]) for row in capacities))
    fixed256_rows = [row for row in capacities if row["mode"] == "fixed256"]
    fixed256_finite = all(bool(row["finite"]) for row in fixed256_rows)
    lines += [
        "",
        "## Pilot 前置结论",
        "",
        f"MAE 容量门槛满足：{capacity_mae_ready}；固定 256 样本输出均有限：{fixed256_finite}。",
        "是否启动 B0 vs B1_50M 受控 pilot 必须同时审阅 fixed256 MAE、std ratio 和曲线；本脚本从不自动授权启动 pilot。",
        "该诊断不代表泛化性能，也不能单凭狭义固定样本结果推断所有训练设置下的架构表现。",
    ]
    write_text(root / "b1_50m_implementation_report.md", "\n".join(lines) + "\n")


def run_b1_50m_audit(parent_root: Path, device_choice: str) -> None:
    """完整 B1_50M 候选流程；没有任何 pilot/formal 入口。"""

    root = candidate_root(parent_root)
    root.mkdir(parents=True, exist_ok=True)
    manifest = frozen_manifest()  # 在写入新结果前先验证冻结数据未变。
    write_json(root / "dataset_manifest.json", manifest)
    width_rows = b1_50m_parameter_rows()
    comparison = candidate_comparison_rows(width_rows)
    write_csv(root / "b1_50m_width_parameter_audit.csv", width_rows,
              ["model", "mlp_bottleneck_width", "trainable_parameters", "within_45M_to_50M",
               "not_over_50M", "distance_to_50M", "selected"])
    write_csv(root / "model_parameter_comparison.csv", comparison,
              ["model", "role", "mlp_bottleneck_width", "trainable_parameters", "resnet_stages",
               "residual_mlp_blocks", "expert_heads", "status"])
    write_json(root / "config.json", {
        "scope": "B1_50M preaudit, CPU/GPU smoke and fixed-train-subset capacity check only",
        "forbidden": ["pilot", "formal", "Stage42", "Stage43", "TMM loss", "physical loss", "manufacturing prior", "DAL", "SRL"],
        "selected_mlp_bottleneck_width": 384,
        "capacity_protocol": {"max_steps": 2000, "record_every_steps": 25, "microbatch": 8,
                              "fixed256_effective_batch": 256, "optimizer": "AdamW",
                              "learning_rate_by_model": {"B0": 1e-3, "B1_50M": 1e-4},
                              "weight_decay": 0.0, "loss": "normalized thickness MSE", "dropout": 0.0},
    })
    smoke = run_b1_50m_smoke(root, device_choice)
    capacities, _ = run_candidate_capacity(root, device_choice)
    write_b1_50m_report(root, width_rows, comparison, smoke, capacities)
    print(f"[Stage41B B1_50M] complete: {root}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage41B preaudit/smoke only; no pilot or formal training.")
    parser.add_argument("--results-dir", default=str(RESULTS_DEFAULT))
    parser.add_argument("--preaudit", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--b1-50m-audit", action="store_true",
                        help="isolated B1_50M smoke and capacity check only; never pilot/formal")
    parser.add_argument("--b1-50m-repair-diagnosis", action="store_true",
                        help="isolated B1_50M BN/LR repair diagnosis only; never pilot/formal")
    parser.add_argument("--b1-50m-low-lr-verification", action="store_true",
                        help="isolated B1_50M fixed256 low-lr repair verification only; never pilot/formal")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if (not args.preaudit and not args.smoke and not args.b1_50m_audit
            and not args.b1_50m_repair_diagnosis and not args.b1_50m_low_lr_verification):
        parser.error("至少指定 --preaudit 或 --smoke；本脚本没有 pilot/formal 入口。")

    root = Path(args.results_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.b1_50m_low_lr_verification:
        run_b1_50m_low_lr_verification(root, args.device)
        return
    if args.b1_50m_repair_diagnosis:
        run_b1_50m_repair_diagnosis(root, args.device)
        return
    if args.b1_50m_audit:
        # 独立子目录流程：不写旧 B1_XL 结果文件。
        run_b1_50m_audit(root, args.device)
        return
    static = write_preaudit(root)
    smoke = run_smoke(root, args.device) if args.smoke else None
    write_report(root, static, smoke)
    print(f"[Stage41B] complete: {root}", flush=True)


if __name__ == "__main__":
    main()
