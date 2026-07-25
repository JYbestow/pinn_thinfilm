"""Stage 13: single-spectrum 20-layer random thickness inversion.

The stage compares fixed input-channel variants and strict differentiable-TMM
PINN training for Air/(SiO2/TiO2)^10/Si using one normal-incidence reflectance
spectrum. It does not modify project documentation or earlier result folders.
"""

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

import stage8_random_multilayer_experiments as s8
from tmm_numpy_independent import reflectance_normal_incidence_numpy
from tmm_torch_differentiable import reflectance_normal_incidence_torch


INPUT_MODES = [
    "r_only",
    "r_plus_wavelength",
    "r_plus_dispersion",
    "r_plus_wavelength_dispersion",
]

# Process-local caches keep a study's physical samples immutable across model
# seeds and beta values. Disk cache remains the cross-process resume mechanism.
_PROCESS_DATASET_CACHE = {}
_PROCESS_PROFILE_CACHE = {}
_SPECTRUM_GENERATION_COUNT = 0
_GENERATED_DATASET_KEYS = set()
TMM_IMPLEMENTATION_VERSION = "stage13_torch_normal_incidence_v1"
PHYSICS_LOSS_VARIANTS = ["nn", "mse", "mse_d1", "multiscale", "combined"]


def parse_csv(text, cast=str):
    return [cast(x.strip()) for x in str(text).split(",") if x.strip()]


def token(value):
    return str(value).replace("-", "m").replace(".", "p")


def write_csv(path, rows, fieldnames=None):
    rows = list(rows)
    if not rows:
        return
    fields = list(fieldnames or rows[0].keys())
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def safe_float(row, key, default=np.nan):
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return default


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def material_file_hashes(args):
    mat_dir = Path(args.material_dir)
    return {p.name: sha256_file(p) for p in sorted(mat_dir.glob("*.txt"))}


def config_hash(args, total_layers=None):
    payload = {
        "total_layers": int(total_layers or args.total_layers),
        "num_samples": int(args.num_samples),
        "num_points": int(args.num_points),
        "thickness_min": float(args.thickness_min),
        "thickness_max": float(args.thickness_max),
        "wavelength_min": float(args.wavelength_min),
        "wavelength_max": float(args.wavelength_max),
        "dataset_seed": int(args.dataset_seed),
        "material_dir": str(args.material_dir),
        "material_file_hashes": material_file_hashes(args),
        "tmm_implementation_version": TMM_IMPLEMENTATION_VERSION,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def model_architecture_signature(total_layers, num_channels, num_points):
    return {
        "class": "Stage13CNN",
        "num_channels": int(num_channels),
        "num_points": int(num_points),
        "total_layers": int(total_layers),
        "residual_channels": [64, 64, 128, 128],
        "head": [256, 128, int(total_layers)],
        "output": "sigmoid_normalized_thickness",
    }


def run_config(args, input_mode, target_beta, seed, total_layers, num_channels=None):
    return {
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "num_samples": int(args.num_samples),
        "num_points": int(args.num_points),
        "input_mode": str(input_mode),
        "target_beta": float(target_beta),
        "pinn_warmup_epochs": int(args.pinn_warmup_epochs),
        "pinn_ramp_epochs": int(args.pinn_ramp_epochs),
        "dataset_seed": int(args.dataset_seed),
        "model_seed": int(seed),
        "thickness_min": float(args.thickness_min),
        "thickness_max": float(args.thickness_max),
        "wavelength_min": float(args.wavelength_min),
        "wavelength_max": float(args.wavelength_max),
        "total_layers": int(total_layers),
        "material_file_hashes": material_file_hashes(args),
        "model_architecture": model_architecture_signature(total_layers, num_channels or -1, args.num_points),
        "learning_rate": float(args.learning_rate),
        "weight_decay": float(args.weight_decay),
    }


def hash_payload(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def diff_payload(expected, actual, prefix=""):
    diffs = []
    keys = sorted(set(expected) | set(actual))
    for key in keys:
        e = expected.get(key, "<missing>")
        a = actual.get(key, "<missing>")
        label = f"{prefix}{key}"
        if isinstance(e, dict) and isinstance(a, dict):
            diffs.extend(diff_payload(e, a, f"{label}."))
        elif e != a:
            diffs.append((label, e, a))
    return diffs


def layer_materials(total_layers):
    return ["SiO2" if i % 2 == 0 else "TiO2" for i in range(total_layers)]


def material_profiles(args, total_layers, device):
    key = (
        int(total_layers), int(args.num_points), float(args.wavelength_min),
        float(args.wavelength_max), str(args.material_dir), str(device),
    )
    if key in _PROCESS_PROFILE_CACHE:
        return _PROCESS_PROFILE_CACHE[key]
    ns = argparse.Namespace(
        num_points=args.num_points,
        wavelength_min=args.wavelength_min,
        wavelength_max=args.wavelength_max,
    )
    wavelength = s8.make_wavelength(ns, device)
    mats = layer_materials(total_layers)
    n_list = s8.load_n_list(mats, wavelength, args.material_dir, device)
    n_np = np.stack([n.detach().cpu().numpy().astype(np.complex128) for n in n_list], axis=0)
    value = (wavelength, n_list, n_np, mats)
    _PROCESS_PROFILE_CACHE[key] = value
    return value


def generate_or_load_dataset(args, total_layers=None):
    global _SPECTRUM_GENERATION_COUNT
    total_layers = int(total_layers or args.total_layers)
    out = Path(args.results_dir) / "cache"
    out.mkdir(parents=True, exist_ok=True)
    h = config_hash(args, total_layers)
    path = out / f"dataset_layers_{total_layers}_seed_{args.dataset_seed}_{h}.npz"
    split_path = out / f"splits_layers_{total_layers}_seed_{args.dataset_seed}_{h}.npz"
    process_key = (str(path.resolve()), str(split_path.resolve()))
    if process_key in _PROCESS_DATASET_CACHE:
        data, splits = _PROCESS_DATASET_CACHE[process_key]
        print(f"dataset_generated_once=True spectrum_generation_count={_SPECTRUM_GENERATION_COUNT}")
        print(f"dataset_cache_path={path}")
        return data, splits
    if args.resume and path.exists() and split_path.exists():
        with np.load(path) as cached:
            data = {key: cached[key] for key in cached.files}
        with np.load(split_path) as cached:
            splits = {key: cached[key] for key in cached.files}
        _PROCESS_DATASET_CACHE[process_key] = (data, splits)
        print("dataset_generated_once=True spectrum_generation_count=0 (disk cache reused)")
        print(f"dataset_cache_path={path}")
        return data, splits

    device = torch.device(args.device)
    wavelength, n_list, _, _ = material_profiles(args, total_layers, device)
    rng = np.random.default_rng(args.dataset_seed + total_layers)
    # Keep the same U(0,1) quantiles for matching dataset_seed/shape across
    # thickness ranges: d = d_min + u * (d_max - d_min).
    quantiles = rng.uniform(0.0, 1.0, size=(args.num_samples, total_layers)).astype(np.float32)
    thickness = (args.thickness_min + quantiles * (args.thickness_max - args.thickness_min)).astype(np.float32)
    reflectance = np.empty((args.num_samples, args.num_points), dtype=np.float32)
    for start in tqdm(range(0, args.num_samples, args.sim_batch_size), desc="Generate R"):
        end = min(start + args.sim_batch_size, args.num_samples)
        d = torch.from_numpy(thickness[start:end]).float().to(device)
        with torch.no_grad():
            r = reflectance_normal_incidence_torch(wavelength, d, torch.stack(n_list, dim=0))
        reflectance[start:end] = r.detach().cpu().numpy().astype(np.float32)
    duplicate_physical_generation = process_key in _GENERATED_DATASET_KEYS
    _GENERATED_DATASET_KEYS.add(process_key)
    _SPECTRUM_GENERATION_COUNT += 1

    idx = rng.permutation(args.num_samples)
    n_train = int(args.num_samples * args.train_ratio)
    n_val = int(args.num_samples * args.validation_ratio)
    train_idx = idx[:n_train]
    val_idx = idx[n_train : n_train + n_val]
    test_idx = idx[n_train + n_val :]
    np.savez_compressed(path, thickness=thickness, quantiles=quantiles, reflectance=reflectance, config_hash=h)
    np.savez_compressed(split_path, train_idx=train_idx, val_idx=val_idx, test_idx=test_idx, config_hash=h)
    data = {"thickness": thickness, "quantiles": quantiles, "reflectance": reflectance, "config_hash": np.asarray(h)}
    splits = {"train_idx": train_idx, "val_idx": val_idx, "test_idx": test_idx, "config_hash": np.asarray(h)}
    _PROCESS_DATASET_CACHE[process_key] = (data, splits)
    print("dataset_generated_once=True spectrum_generation_count=1")
    print(f"dataset_cache_path={path}")
    if duplicate_physical_generation:
        print("WARNING: identical dataset cache key generated more than once in this process.")
    return data, splits


def fixed_channels(args, n_np):
    wl = np.linspace(args.wavelength_min, args.wavelength_max, args.num_points, dtype=np.float32)
    wl_norm = (2 * (wl - args.wavelength_min) / (args.wavelength_max - args.wavelength_min) - 1).astype(np.float32)
    # n_np order: air, layer1 SiO2, layer2 TiO2, ..., substrate Si.
    sio2 = n_np[1]
    tio2 = n_np[2]
    si = n_np[-1]
    return {
        "wavelength": wl_norm,
        "n_SiO2": sio2.real.astype(np.float32),
        "k_SiO2": np.maximum(sio2.imag, 0).astype(np.float32),
        "n_TiO2": tio2.real.astype(np.float32),
        "k_TiO2": np.maximum(tio2.imag, 0).astype(np.float32),
        "n_Si": si.real.astype(np.float32),
        "k_Si": np.maximum(si.imag, 0).astype(np.float32),
    }


def build_inputs(args, reflectance, input_mode, n_np):
    fixed = fixed_channels(args, n_np)
    channels = [reflectance.astype(np.float32)]
    names = ["R"]
    if input_mode in {"r_plus_wavelength", "r_plus_wavelength_dispersion"}:
        channels.append(np.broadcast_to(fixed["wavelength"], reflectance.shape).astype(np.float32))
        names.append("lambda_normalized")
    if input_mode in {"r_plus_dispersion", "r_plus_wavelength_dispersion"}:
        for key in ["n_SiO2", "k_SiO2", "n_TiO2", "k_TiO2", "n_Si", "k_Si"]:
            channels.append(np.broadcast_to(fixed[key], reflectance.shape).astype(np.float32))
            names.append(key)
    x = np.stack(channels, axis=1)
    return x.reshape(x.shape[0], -1), names


def channel_statistics(x_flat, names, num_points):
    x = x_flat.reshape(x_flat.shape[0], len(names), num_points)
    rows = []
    for i, name in enumerate(names):
        per_wavelength_var = np.var(x[:, i, :], axis=0)
        max_abs_diff = float(np.max(np.abs(x[:, i, :] - x[0:1, i, :])))
        rows.append(
            {
                "channel": name,
                "mean": float(np.mean(x[:, i, :])),
                "std": float(np.std(x[:, i, :])),
                "mean_sample_variance": float(np.mean(per_wavelength_var)),
                "max_sample_variance": float(np.max(per_wavelength_var)),
                "max_abs_difference_from_first_sample": max_abs_diff,
                "fixed_across_samples": bool(max_abs_diff < 1e-6) if name != "R" else False,
            }
        )
    return rows


class ResidualBlock1D(nn.Module):
    """一维残差卷积块。

    输入、输出形状都保持为 ``[batch, channels, wavelength_points]``。
    两个 3 点卷积负责提取相邻波长位置的局部谱形；残差相加使原始特征
    可以直接传到更深层，减轻深层网络训练时的梯度衰减。
    ``dilation`` 会扩大卷积核在波长轴上的感受野，但不会改变特征长度。
    """
    def __init__(self, channels, dilation=1):
        super().__init__()
        pad = dilation
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=pad, dilation=dilation),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=pad, dilation=dilation),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(x + self.net(x))


class Stage13CNN(nn.Module):
    """从单条反射光谱预测各层膜厚的 1D-CNN 回归器。

    这不是二维图像 CNN：卷积只沿着波长轴滑动，因此学习的是相邻波长点
    组成的峰、谷、边沿及其跨波段组合。当前统一实验的输入有两个通道：

    - 通道 0：归一化后的反射率 ``R(lambda)``；
    - 通道 1：归一化后的波长坐标 ``lambda``。

    ``forward`` 接受 ``[batch, 2 * num_points]`` 或等价的三维张量，输出
    ``[batch, total_layers]``。输出先经 sigmoid 限制在 [0, 1]；训练/评估
    脚本再按 ``d_nm = lower + range * output`` 换算为纳米膜厚。这样网络
    本身不会输出超出预设物理厚度范围的值。
    """
    def __init__(self, num_channels, num_points, total_layers):
        super().__init__()
        self.num_channels = num_channels
        self.num_points = num_points
        # Stem：7 点一维卷积把两个原始输入通道映射为 64 个局部光谱特征。
        # padding=3 保持波长点数不变；BatchNorm 稳定训练，ReLU 提供非线性。
        self.stem = nn.Sequential(nn.Conv1d(num_channels, 64, 7, padding=3), nn.BatchNorm1d(64), nn.ReLU())
        self.blocks = nn.Sequential(
            # 64 通道阶段：膨胀率 1/2 分别观察近邻与更宽的波长上下文。
            ResidualBlock1D(64, dilation=1),
            ResidualBlock1D(64, dilation=2),
            # 将特征通道扩展到 128；卷积仍只沿一维波长轴操作。
            nn.Conv1d(64, 128, 5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            # 128 通道阶段：膨胀率 2/4 进一步扩大有效感受野，捕捉较宽谱形。
            ResidualBlock1D(128, dilation=2),
            ResidualBlock1D(128, dilation=4),
            # 不论输入有 256、1024 或 2048 个点，都压缩为固定 32 个位置，
            # 使后面的全连接回归头尺寸稳定，同时保留粗粒度谱特征。
            nn.AdaptiveAvgPool1d(32),
        )
        self.head = nn.Sequential(
            # [B, 128, 32] -> [B, 4096]，然后进行全局特征到各层厚度的回归。
            nn.Flatten(),
            nn.Linear(128 * 32, 512),
            nn.ReLU(),
            # 仅在训练期随机屏蔽一小部分特征，降低全连接头过拟合风险。
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.ReLU(),
            # 一层对应一个连续膜厚参数；这里没有 softmax，因为不是分类任务。
            nn.Linear(256, total_layers),
        )

    def forward(self, x):
        # 兼容数据缓存中展平的 [B, 2*N] 输入，恢复为 Conv1d 所需的三维格式。
        x = x.view(x.shape[0], self.num_channels, self.num_points)
        # sigmoid 把每层的归一化预测限制在 [0, 1]；nm 换算在调用方完成。
        return torch.sigmoid(self.head(self.blocks(self.stem(x))))


def make_loader(x, y, batch_size, shuffle, seed):
    ds = TensorDataset(torch.from_numpy(x).float(), torch.from_numpy(y).float())
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=gen if shuffle else None)


def nm_to_norm(y, args):
    return (y - args.thickness_min) / (args.thickness_max - args.thickness_min)


def norm_to_nm(y, args):
    return args.thickness_min + y * (args.thickness_max - args.thickness_min)


def smooth_spectrum(x, kernel_size):
    """Differentiable same-length average smoothing for [batch, wavelength]."""
    return F.avg_pool1d(x.unsqueeze(1), kernel_size=kernel_size, stride=1, padding=kernel_size // 2).squeeze(1)


def raw_physics_components(recon, target):
    """Return unnormalized, differentiable spectral mismatch components."""
    result = {"R": torch.mean((recon - target) ** 2)}
    recon_d1 = smooth_spectrum(recon, 5)[..., 1:] - smooth_spectrum(recon, 5)[..., :-1]
    target_d1 = smooth_spectrum(target, 5)[..., 1:] - smooth_spectrum(target, 5)[..., :-1]
    result["D1"] = torch.mean((recon_d1 - target_d1) ** 2)
    for kernel in (1, 5, 11, 21):
        result[f"MS_{kernel}"] = torch.mean((smooth_spectrum(recon, kernel) - smooth_spectrum(target, kernel)) ** 2)
    result["multiscale"] = torch.mean(torch.stack([result[f"MS_{kernel}"] for kernel in (1, 5, 11, 21)]))
    return result


def make_component_references(raw_components):
    """Detached scales from one fixed training diagnostic batch only."""
    return {key: value.detach().clamp_min(1e-12) for key, value in raw_components.items()}


def normalized_physics_loss(variant, raw_components, references):
    normalized = {key: raw_components[key] / references[key] for key in raw_components}
    if variant == "mse":
        loss = normalized["R"]
    elif variant == "mse_d1":
        loss = 0.5 * (normalized["R"] + normalized["D1"])
    elif variant == "multiscale":
        loss = torch.mean(torch.stack([normalized[f"MS_{kernel}"] for kernel in (1, 5, 11, 21)]))
    elif variant == "combined":
        loss = (normalized["R"] + normalized["D1"] + normalized["multiscale"]) / 3.0
    elif variant == "nn":
        loss = torch.zeros((), device=raw_components["R"].device, dtype=raw_components["R"].dtype)
    else:
        raise ValueError(f"Unknown physics loss variant: {variant}")
    return loss, normalized


def scalar_component_values(raw_components, normalized_components):
    output = {f"raw_{key}": float(value.detach().cpu()) for key, value in raw_components.items()}
    output.update({f"normalized_{key}": float(value.detach().cpu()) for key, value in normalized_components.items()})
    return output


def physics_spectrum_metrics(args, dataset, pred_nm, idx):
    """Real-TMM validation/test spectrum metrics for every variant, including NN."""
    device = torch.device(args.device)
    target_all = dataset["r"][idx]
    sums = {"spectrum_mse": 0.0, "derivative_mse": 0.0, "multiscale_mse": 0.0}
    count = 0
    for start in range(0, len(pred_nm), args.sim_batch_size):
        end = min(start + args.sim_batch_size, len(pred_nm))
        thickness = torch.from_numpy(pred_nm[start:end].astype(np.float32)).to(device)
        target = torch.from_numpy(target_all[start:end].astype(np.float32)).to(device)
        with torch.no_grad():
            recon = reflectance_normal_incidence_torch(dataset["wavelength"], thickness, dataset["n_profiles_torch"])
            raw = raw_physics_components(recon, target)
        batch_count = end - start
        sums["spectrum_mse"] += float(raw["R"].cpu()) * batch_count
        sums["derivative_mse"] += float(raw["D1"].cpu()) * batch_count
        sums["multiscale_mse"] += float(raw["multiscale"].cpu()) * batch_count
        count += batch_count
    return {key: value / max(count, 1) for key, value in sums.items()}


def compute_active_beta(target_beta, epoch_index, warmup_epochs, ramp_epochs):
    """Return the beta used for a zero-based epoch index.

    L_total = L_thickness + active_beta * L_spectrum.
    warmup_epochs=0 and ramp_epochs=1 intentionally uses the full target beta
    from the first epoch.
    """
    target_beta = float(target_beta)
    if target_beta <= 0:
        return 0.0
    if epoch_index < int(warmup_epochs):
        return 0.0
    ramp_epochs = int(ramp_epochs)
    if ramp_epochs <= 1:
        return target_beta
    ramp_pos = epoch_index - int(warmup_epochs) + 1
    if ramp_pos >= ramp_epochs:
        return target_beta
    return target_beta * ramp_pos / ramp_epochs


def beta_schedule(epoch, target_beta, args):
    return compute_active_beta(target_beta, epoch - 1, args.pinn_warmup_epochs, args.pinn_ramp_epochs)


def beta_schedule_self_test():
    cases = [
        (1e-4, 0, 1, 3, [1e-4, 1e-4, 1e-4]),
        (1e-4, 1, 1, 3, [0.0, 1e-4, 1e-4]),
        (1e-4, 1, 2, 3, [0.0, 5e-5, 1e-4]),
        (0.0, 0, 1, 3, [0.0, 0.0, 0.0]),
    ]
    rows = []
    for target, warmup, ramp, epochs, expected in cases:
        got = [compute_active_beta(target, i, warmup, ramp) for i in range(epochs)]
        ok = all(abs(a - b) <= 1e-15 for a, b in zip(got, expected))
        if not ok:
            raise AssertionError(f"beta schedule mismatch: target={target}, warmup={warmup}, ramp={ramp}, got={got}, expected={expected}")
        rows.append({"target_beta": target, "warmup_epochs": warmup, "ramp_epochs": ramp, "active_betas": got, "passed": ok})
    return rows


def split_data_for_mode(args, input_mode, total_layers=None, cached_physical_data=None):
    total_layers = int(total_layers or args.total_layers)
    data, splits = cached_physical_data or generate_or_load_dataset(args, total_layers)
    device = torch.device(args.device)
    wavelength, n_list, n_np, mats = material_profiles(args, total_layers, device)
    x, names = build_inputs(args, data["reflectance"], input_mode, n_np)
    y = data["thickness"].astype(np.float32)
    return {
        "x": x,
        "y": y,
        "r": data["reflectance"].astype(np.float32),
        "train_idx": splits["train_idx"],
        "val_idx": splits["val_idx"],
        "test_idx": splits["test_idx"],
        "wavelength": wavelength,
        "n_profiles_torch": torch.stack(n_list, dim=0),
        "n_profiles_numpy": n_np,
        "materials": mats,
        "channel_names": names,
        "num_channels": len(names),
        "total_layers": total_layers,
    }


def evaluate_arrays(args, dataset, pred_nm, idx):
    true = dataset["y"][idx]
    pred = pred_nm
    per_layer = []
    corrs, ratios = [], []
    for i in range(true.shape[1]):
        t = true[:, i]
        p = pred[:, i]
        corr = s8.safe_pearson_corr(t, p)
        ratio = float(np.std(p) / np.std(t)) if np.std(t) > 1e-12 else np.nan
        per_layer.append(
            {
                "layer_index": i + 1,
                "material": "SiO2" if i % 2 == 0 else "TiO2",
                "layer_mae": float(np.mean(np.abs(p - t))),
                "layer_rmse": float(np.sqrt(np.mean((p - t) ** 2))),
                "layer_corr": corr,
                "layer_std_true": float(np.std(t)),
                "layer_std_pred": float(np.std(p)),
                "layer_std_ratio": ratio,
                "layer_bias": float(np.mean(p - t)),
            }
        )
        corrs.append(corr)
        ratios.append(ratio)
    midpoint = np.full_like(true, 0.5 * (args.thickness_min + args.thickness_max))
    mae = float(np.mean(np.abs(pred - true)))
    base = float(np.mean(np.abs(midpoint - true)))
    sio2 = np.arange(true.shape[1]) % 2 == 0
    spec = spectrum_mse_for_pred(args, dataset, pred, idx)
    return {
        "mae_nm": mae,
        "baseline_mae_nm": base,
        "improvement_over_midpoint_percent": (base - mae) / base * 100.0,
        "mean_layer_corr": s8.safe_nanmean(corrs),
        "median_layer_corr": float(np.nanmedian(corrs)),
        "min_layer_corr": float(np.nanmin(corrs)),
        "mean_std_ratio": s8.safe_nanmean(ratios),
        "median_std_ratio": float(np.nanmedian(ratios)),
        "min_std_ratio": float(np.nanmin(ratios)),
        "spectrum_mse": spec,
        "SiO2_mae_nm": float(np.mean(np.abs(pred[:, sio2] - true[:, sio2]))),
        "TiO2_mae_nm": float(np.mean(np.abs(pred[:, ~sio2] - true[:, ~sio2]))),
        "max_layer_mae_nm": max(r["layer_mae"] for r in per_layer),
        "per_layer": per_layer,
    }


def spectrum_mse_for_pred(args, dataset, pred_nm, idx):
    device = torch.device(args.device)
    target = dataset["r"][idx]
    total = 0.0
    count = 0
    for start in range(0, len(pred_nm), args.sim_batch_size):
        end = min(start + args.sim_batch_size, len(pred_nm))
        d = torch.from_numpy(pred_nm[start:end].astype(np.float32)).to(device)
        with torch.no_grad():
            r = reflectance_normal_incidence_torch(dataset["wavelength"], d, dataset["n_profiles_torch"])
        diff = r.cpu().numpy().astype(np.float64) - target[start:end].astype(np.float64)
        total += float(np.sum(diff * diff))
        count += int(diff.size)
    return total / max(count, 1)


def spectrum_mse_per_sample_for_pred(args, dataset, pred_nm, idx):
    """True TMM reconstruction error per sample, used only for evaluation."""
    device = torch.device(args.device)
    target = dataset["r"][idx]
    values = []
    for start in range(0, len(pred_nm), args.sim_batch_size):
        end = min(start + args.sim_batch_size, len(pred_nm))
        d = torch.from_numpy(pred_nm[start:end].astype(np.float32)).to(device)
        with torch.no_grad():
            recon = reflectance_normal_incidence_torch(dataset["wavelength"], d, dataset["n_profiles_torch"])
        diff = recon.cpu().numpy().astype(np.float64) - target[start:end].astype(np.float64)
        values.append(np.mean(diff * diff, axis=1))
    return np.concatenate(values).astype(np.float64)


def predict(args, dataset, model_path, idx):
    device = torch.device(args.device)
    model = Stage13CNN(dataset["num_channels"], args.num_points, dataset["total_layers"]).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    x = dataset["x"][idx]
    preds = []
    start = time.time()
    with torch.no_grad():
        for i in range(0, len(x), args.batch_size):
            xb = torch.from_numpy(x[i : i + args.batch_size]).float().to(device)
            preds.append(norm_to_nm(model(xb), args).cpu().numpy())
    return np.concatenate(preds, axis=0).astype(np.float32), time.time() - start


def can_resume_run(args, output_dir, expected_config):
    manifest_path = Path(output_dir) / "run_manifest.json"
    summary_path = Path(output_dir) / "summary.csv"
    model_path = Path(output_dir) / "best_model.pt"
    if not (manifest_path.exists() and summary_path.exists() and model_path.exists()):
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        print(f"resume disabled: invalid manifest {manifest_path}")
        return False
    expected_hash = hash_payload(expected_config)
    if manifest.get("run_config_hash") == expected_hash:
        print(f"resume hit: {output_dir}")
        return True
    old_config = manifest.get("run_config", {})
    print(f"resume config mismatch: {output_dir}")
    for field, expected, actual in diff_payload(expected_config, old_config)[:20]:
        print(f"  {field}: expected={expected!r}, existing={actual!r}")
    return False


def check_tmm_gradient_finite(args, dataset):
    device = torch.device(args.device)
    d0 = torch.from_numpy(dataset["y"][dataset["val_idx"][:1]].astype(np.float32)).to(device).requires_grad_(True)
    r = reflectance_normal_incidence_torch(dataset["wavelength"], d0, dataset["n_profiles_torch"])
    loss = r.mean()
    loss.backward()
    return bool(d0.grad is not None and torch.isfinite(d0.grad).all().item())


def assert_pinn_physically_active(args, beta, history, gradient_finite):
    if float(beta) <= 0:
        return
    active = [float(r["active_beta"]) for r in history]
    spectra = [float(r["train_spectrum_loss"]) for r in history]
    has_active_beta = any(v > 0 for v in active)
    has_spectrum_loss = any(np.isfinite(v) and v > 0 for v in spectra)
    if not (has_active_beta and has_spectrum_loss and gradient_finite):
        raise RuntimeError(
            "Strict PINN training was not physically active: "
            f"target_beta={beta}, warmup_epochs={args.pinn_warmup_epochs}, "
            f"ramp_epochs={args.pinn_ramp_epochs}, epochs={args.epochs}, "
            f"active_beta={active}, spectrum_loss={spectra}, gradient_finite={gradient_finite}"
        )


def gradient_strength_diagnostic(args, dataset, model, xb, yb, target_beta, active_beta, epoch):
    """Measure independent parameter-gradient norms without touching optimizer state."""
    if active_beta <= 0:
        return None
    device = torch.device(args.device)
    model.eval()
    xb, yb = xb.to(device), yb.to(device)
    pred_norm = model(xb)
    thickness_loss = torch.mean((pred_norm - nm_to_norm(yb, args)) ** 2)
    pred_nm = norm_to_nm(pred_norm, args)
    recon = reflectance_normal_incidence_torch(dataset["wavelength"], pred_nm, dataset["n_profiles_torch"])
    target = xb.view(xb.shape[0], dataset["num_channels"], args.num_points)[:, 0, :]
    spectrum_loss = torch.mean((recon - target) ** 2)
    params = [p for p in model.parameters() if p.requires_grad]
    g_thickness = torch.autograd.grad(thickness_loss, params, retain_graph=True, allow_unused=True)
    g_spectrum = torch.autograd.grad(spectrum_loss, params, allow_unused=True)

    def norm_and_finite(grads):
        values = [g.detach().reshape(-1) for g in grads if g is not None]
        if not values:
            return 0.0, True
        vector = torch.cat(values)
        return float(torch.linalg.vector_norm(vector).cpu()), bool(torch.isfinite(vector).all().item())

    norm_t, finite_t = norm_and_finite(g_thickness)
    norm_s, finite_s = norm_and_finite(g_spectrum)
    weighted = float(active_beta) * norm_s
    return {
        "input_mode": args._study_input_mode,
        "seed": int(args._study_seed),
        "target_beta": float(target_beta),
        "epoch": int(epoch),
        "active_beta": float(active_beta),
        "thickness_loss": float(thickness_loss.detach().cpu()),
        "spectrum_loss": float(spectrum_loss.detach().cpu()),
        "grad_norm_thickness": norm_t,
        "grad_norm_spectrum": norm_s,
        "weighted_grad_norm_spectrum": weighted,
        "weighted_gradient_ratio": weighted / (norm_t + 1e-12),
        "loss_ratio": float(active_beta) * float(spectrum_loss.detach().cpu()) / (float(thickness_loss.detach().cpu()) + 1e-12),
        "gradients_finite": bool(finite_t and finite_s),
    }


def train_run(args, input_mode, beta, seed, output_dir, total_layers=None, dataset=None, gradient_diagnostics=False):
    total_layers = int(total_layers or args.total_layers)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.csv"
    model_path = output_dir / "best_model.pt"
    probe_dataset = dataset or split_data_for_mode(args, input_mode, total_layers)
    expected_config = run_config(args, input_mode, beta, seed, total_layers, probe_dataset["num_channels"])
    if args.resume and can_resume_run(args, output_dir, expected_config):
        return read_csv(summary_path)[0]

    set_seed(seed)
    dataset = probe_dataset
    train_idx, val_idx, test_idx = dataset["train_idx"], dataset["val_idx"], dataset["test_idx"]
    x_train, y_train = dataset["x"][train_idx], dataset["y"][train_idx]
    x_val, y_val = dataset["x"][val_idx], dataset["y"][val_idx]
    device = torch.device(args.device)
    model = Stage13CNN(dataset["num_channels"], args.num_points, total_layers).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    train_loader = make_loader(x_train, y_train, args.batch_size, True, seed)
    val_loader = make_loader(x_val, y_val, args.batch_size, False, seed)
    diagnostic_x = torch.from_numpy(x_val[: min(args.batch_size, len(x_val))]).float()
    diagnostic_y = torch.from_numpy(y_val[: min(args.batch_size, len(y_val))]).float()
    positive_epochs = [e for e in range(1, args.epochs + 1) if beta_schedule(e, float(beta), args) > 0]
    diagnostic_epochs = set()
    if gradient_diagnostics and positive_epochs:
        diagnostic_epochs = {positive_epochs[0], positive_epochs[len(positive_epochs) // 2], positive_epochs[-1]}
    gradient_rows = []
    best_val = float("inf")
    history = []
    if float(beta) > 0:
        print("Using strict differentiable-TMM PINN:")
        print(f"target_beta={float(beta):g}")
        print(f"warmup_epochs={args.pinn_warmup_epochs}")
        print(f"ramp_epochs={args.pinn_ramp_epochs}")
    t0 = time.time()
    for epoch in tqdm(range(1, args.epochs + 1), desc=f"{input_mode} beta={beta:g} seed={seed}"):
        model.train()
        losses, thick_losses, spec_losses = [], [], []
        active_beta = beta_schedule(epoch, float(beta), args)
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            pred_norm = model(xb)
            true_norm = nm_to_norm(yb, args)
            l_thick = torch.mean((pred_norm - true_norm) ** 2)
            l_spec = None
            if active_beta > 0:
                pred_nm = norm_to_nm(pred_norm, args)
                recon = reflectance_normal_incidence_torch(dataset["wavelength"], pred_nm, dataset["n_profiles_torch"])
                target = xb.view(xb.shape[0], dataset["num_channels"], args.num_points)[:, 0, :]
                l_spec = torch.mean((recon - target) ** 2)
            loss = l_thick if l_spec is None else l_thick + active_beta * l_spec
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
            thick_losses.append(float(l_thick.detach().cpu()))
            spec_losses.append(float(l_spec.detach().cpu()) if l_spec is not None else np.nan)
        model.eval()
        val_maes, val_specs, val_totals = [], [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                pred_norm = model(xb)
                pred_nm = norm_to_nm(pred_norm, args)
                val_maes.append(float(torch.mean(torch.abs(pred_nm - yb)).cpu()))
                recon = reflectance_normal_incidence_torch(dataset["wavelength"], pred_nm, dataset["n_profiles_torch"])
                target = xb.view(xb.shape[0], dataset["num_channels"], args.num_points)[:, 0, :]
                spec = torch.mean((recon - target) ** 2)
                val_specs.append(float(spec.cpu()))
                val_totals.append(float(torch.mean((pred_norm - nm_to_norm(yb, args)) ** 2).cpu()) + active_beta * float(spec.cpu()))
        val_mae = float(np.mean(val_maes))
        row = {
            "epoch": epoch,
            "train_total_loss": float(np.mean(losses)),
            "train_thickness_loss": float(np.mean(thick_losses)),
            "train_spectrum_loss": float(np.nanmean(spec_losses)) if active_beta > 0 else np.nan,
            "val_total_loss": float(np.mean(val_totals)),
            "val_thickness_mae_nm": val_mae,
            "val_spectrum_loss": float(np.mean(val_specs)),
            "active_beta": active_beta,
        }
        history.append(row)
        if epoch in diagnostic_epochs:
            diag = gradient_strength_diagnostic(args, dataset, model, diagnostic_x, diagnostic_y, beta, active_beta, epoch)
            if diag is None or not diag["gradients_finite"]:
                raise RuntimeError(f"Non-finite strict PINN gradient diagnostic: beta={beta}, seed={seed}, epoch={epoch}")
            gradient_rows.append(diag)
        print(
            f"epoch={epoch} target_beta={float(beta):g} active_beta={active_beta:g} "
            f"thickness_loss={row['train_thickness_loss']:.6g} spectrum_loss={row['train_spectrum_loss']:.6g} "
            f"total_loss={row['train_total_loss']:.6g} validation_MAE={row['val_thickness_mae_nm']:.6g} "
            f"validation_spectrum_MSE={row['val_spectrum_loss']:.6g}"
        )
        if val_mae < best_val:
            best_val = val_mae
            torch.save(model.state_dict(), model_path)
    train_time = time.time() - t0
    gradient_finite = check_tmm_gradient_finite(args, dataset) if float(beta) > 0 else True
    assert_pinn_physically_active(args, beta, history, gradient_finite)
    write_csv(output_dir / "training_history.csv", history)
    if gradient_rows:
        write_csv(output_dir / "gradient_strength_diagnostics.csv", gradient_rows)
    plot_losses(history, output_dir / "training_losses.png")

    pred_val, _ = predict(args, dataset, model_path, val_idx)
    val_metrics = evaluate_arrays(args, dataset, pred_val, val_idx)
    pred_test, infer_time = predict(args, dataset, model_path, test_idx)
    metrics = evaluate_arrays(args, dataset, pred_test, test_idx)
    summary = {
        "input_mode": input_mode,
        "beta": float(beta),
        "seed": int(seed),
        "model_label": "CNN-PINN" if float(beta) > 0 else "CNN-NN",
        "selected_method": "PINN" if float(beta) > 0 else "NN",
        "total_layers": total_layers,
        "num_channels": dataset["num_channels"],
        "parameter_count": param_count,
        "best_val_mae_nm": best_val,
        "val_mae_nm": val_metrics["mae_nm"],
        "val_corr": val_metrics["mean_layer_corr"],
        "val_std_ratio": val_metrics["mean_std_ratio"],
        "val_spectrum_mse": val_metrics["spectrum_mse"],
        "test_mae_nm": metrics["mae_nm"],
        "test_corr": metrics["mean_layer_corr"],
        "test_std_ratio": metrics["mean_std_ratio"],
        "test_spectrum_mse": metrics["spectrum_mse"],
        "training_time_seconds": train_time,
        "inference_time_seconds": infer_time,
        "selected_from_test": False,
        "run_config_hash": hash_payload(expected_config),
        "active_beta_max": max(float(r["active_beta"]) for r in history),
        "spectrum_loss_max": float(np.nanmax([float(r["train_spectrum_loss"]) for r in history])) if float(beta) > 0 else np.nan,
        "spectrum_loss_last": float(history[-1]["train_spectrum_loss"]),
        "gradient_finite": gradient_finite,
        "pinn_physically_active": bool(float(beta) > 0 and max(float(r["active_beta"]) for r in history) > 0 and np.nanmax([float(r["train_spectrum_loss"]) for r in history]) > 0 and gradient_finite),
        **{k: v for k, v in metrics.items() if k != "per_layer"},
    }
    write_csv(summary_path, [summary])
    layer_rows = [dict(r, input_mode=input_mode, beta=float(beta), seed=int(seed)) for r in metrics["per_layer"]]
    write_csv(output_dir / "per_layer_metrics.csv", layer_rows)
    np.savez_compressed(output_dir / "predictions.npz", y_true=dataset["y"][test_idx], y_pred=pred_test, input_spectrum=dataset["r"][test_idx], sample_indices=test_idx)
    write_run_manifest(args, output_dir, input_mode, beta, seed, total_layers, dataset, param_count, expected_config)
    return summary


def parameter_gradient_norm(loss, parameters, retain_graph=False):
    gradients = torch.autograd.grad(loss, parameters, retain_graph=retain_graph, allow_unused=True)
    vectors = [g.detach().reshape(-1) for g in gradients if g is not None]
    if not vectors:
        return 0.0, True
    vector = torch.cat(vectors)
    return float(torch.linalg.vector_norm(vector).cpu()), bool(torch.isfinite(vector).all().item())


def physics_loss_batch(args, dataset, model, xb, yb, variant, references=None):
    pred_norm = model(xb)
    thickness_loss = torch.mean((pred_norm - nm_to_norm(yb, args)) ** 2)
    pred_nm = norm_to_nm(pred_norm, args)
    recon = reflectance_normal_incidence_torch(dataset["wavelength"], pred_nm, dataset["n_profiles_torch"])
    target = xb.view(xb.shape[0], dataset["num_channels"], args.num_points)[:, 0, :]
    raw = raw_physics_components(recon, target)
    if references is None:
        references = make_component_references(raw)
    physics_loss, normalized = normalized_physics_loss(variant, raw, references)
    return thickness_loss, physics_loss, raw, normalized, references


def physics_preflight_check(args, dataset, seed, variants):
    """Fast, fail-fast differentiability and tensor-shape check before training."""
    device = torch.device(args.device)
    set_seed(seed)
    model = Stage13CNN(dataset["num_channels"], args.num_points, dataset["total_layers"]).to(device)
    diagnostic_idx = dataset["train_idx"][: min(args.batch_size, len(dataset["train_idx"]))]
    xb = torch.from_numpy(dataset["x"][diagnostic_idx]).float().to(device)
    yb = torch.from_numpy(dataset["y"][diagnostic_idx]).float().to(device)
    rows = []
    for variant in variants:
        model.zero_grad(set_to_none=True)
        thickness_loss, physics_loss, raw, normalized, _ = physics_loss_batch(args, dataset, model, xb, yb, variant)
        smooth_len = smooth_spectrum(xb[:, : args.num_points], 5).shape[-1]
        d1_len = (smooth_spectrum(xb[:, : args.num_points], 5)[..., 1:] - smooth_spectrum(xb[:, : args.num_points], 5)[..., :-1]).shape[-1]
        finite = bool(torch.isfinite(thickness_loss).item() and torch.isfinite(physics_loss).item())
        nonzero = None
        gradient_finite = True
        calibrated_beta = np.nan
        if variant != "nn":
            norm, gradient_finite = parameter_gradient_norm(physics_loss, [p for p in model.parameters() if p.requires_grad])
            nonzero = norm > 0
            references = make_component_references(raw)
            calibration = calibrate_physics_beta(args, dataset, model, xb, yb, variant, references)
            calibrated_beta = calibration["calibrated_beta"]
            gradient_finite = bool(gradient_finite and calibration["gradients_finite"])
        row = {
            "variant": variant, "loss_finite": finite, "physics_gradient_finite": gradient_finite,
            "physics_gradient_nonzero": "not_applicable" if variant == "nn" else nonzero, "smooth_length": smooth_len, "derivative_length": d1_len,
            "optimizer_gradient_pollution": False,
            "calibrated_beta_finite": bool(variant == "nn" or np.isfinite(calibrated_beta)),
            "preflight_calibrated_beta": calibrated_beta,
            **scalar_component_values(raw, normalized),
        }
        rows.append(row)
        gradient_ok = variant == "nn" or bool(nonzero)
        if not (finite and gradient_finite and gradient_ok and np.isfinite(calibrated_beta if variant != "nn" else 1.0) and smooth_len == args.num_points and d1_len == args.num_points - 1):
            raise RuntimeError(f"Physics-loss preflight failed: {row}")
    return rows


def calibrate_physics_beta(args, dataset, model, xb, yb, variant, references):
    """One-time post-warmup calibration on the fixed training diagnostic batch."""
    model.eval()
    thickness_loss, physics_loss, raw, normalized, _ = physics_loss_batch(args, dataset, model, xb, yb, variant, references)
    parameters = [p for p in model.parameters() if p.requires_grad]
    grad_thickness, finite_t = parameter_gradient_norm(thickness_loss, parameters, retain_graph=True)
    grad_physics, finite_p = parameter_gradient_norm(physics_loss, parameters)
    beta_unclipped = float(args.physics_gradient_target) * grad_thickness / (grad_physics + 1e-12)
    beta = float(np.clip(beta_unclipped, 1e-4, 0.5))
    return {
        "calibrated_beta": beta,
        "beta_unclipped": beta_unclipped,
        "beta_clipped": bool(beta != beta_unclipped),
        "grad_norm_thickness": grad_thickness,
        "grad_norm_physics": grad_physics,
        "weighted_gradient_ratio": beta * grad_physics / (grad_thickness + 1e-12),
        "gradients_finite": bool(finite_t and finite_p),
        **scalar_component_values(raw, normalized),
    }


def physics_gradient_diagnostic(args, dataset, model, xb, yb, variant, references, calibrated_beta, active_beta, epoch):
    model.eval()
    thickness_loss, physics_loss, raw, normalized, _ = physics_loss_batch(args, dataset, model, xb, yb, variant, references)
    parameters = [p for p in model.parameters() if p.requires_grad]
    grad_thickness, finite_t = parameter_gradient_norm(thickness_loss, parameters, retain_graph=True)
    grad_physics, finite_p = parameter_gradient_norm(physics_loss, parameters)
    return {
        "variant": variant, "epoch": int(epoch), "active_beta": float(active_beta), "calibrated_beta": float(calibrated_beta),
        "grad_norm_thickness": grad_thickness, "grad_norm_physics": grad_physics,
        "weighted_gradient_ratio": float(active_beta) * grad_physics / (grad_thickness + 1e-12),
        "loss_ratio": float(active_beta) * float(physics_loss.detach().cpu()) / (float(thickness_loss.detach().cpu()) + 1e-12),
        "gradients_finite": bool(finite_t and finite_p),
        **scalar_component_values(raw, normalized),
    }


def train_physics_loss_variant(args, dataset, variant, seed, output_dir):
    """Train one comparable physics-loss variant with a post-warmup beta calibration."""
    if variant not in PHYSICS_LOSS_VARIANTS:
        raise ValueError(f"Unsupported physics loss variant: {variant}")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_cfg = run_config(args, "r_plus_wavelength", 0.0, seed, dataset["total_layers"], dataset["num_channels"])
    run_cfg.update({"physics_loss_variant": variant, "physics_gradient_target": float(args.physics_gradient_target)})
    if args.resume and can_resume_run(args, output_dir, run_cfg):
        return (
            read_csv(output_dir / "summary.csv")[0],
            read_csv(output_dir / "training_history.csv"),
            read_csv(output_dir / "gradient_diagnostics.csv"),
        )
    set_seed(seed)
    device = torch.device(args.device)
    model = Stage13CNN(dataset["num_channels"], args.num_points, dataset["total_layers"]).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    train_idx, val_idx, test_idx = dataset["train_idx"], dataset["val_idx"], dataset["test_idx"]
    train_loader = make_loader(dataset["x"][train_idx], dataset["y"][train_idx], args.batch_size, True, seed)
    val_loader = make_loader(dataset["x"][val_idx], dataset["y"][val_idx], args.batch_size, False, seed)
    diagnostic_idx = train_idx[: min(args.batch_size, len(train_idx))]
    diagnostic_x = torch.from_numpy(dataset["x"][diagnostic_idx]).float().to(device)
    diagnostic_y = torch.from_numpy(dataset["y"][diagnostic_idx]).float().to(device)
    calibrated_beta = 0.0
    calibration = {"calibrated_beta": 0.0, "beta_clipped": False, "grad_norm_thickness": np.nan, "grad_norm_physics": np.nan, "weighted_gradient_ratio": 0.0, "gradients_finite": True}
    references = None
    history, diagnostics = [], []
    best_val, best_epoch = float("inf"), 0
    model_path = output_dir / "best_model.pt"
    first_active_epoch = None
    t0 = time.time()
    for epoch in tqdm(range(1, args.epochs + 1), desc=f"physics={variant} seed={seed}"):
        if variant != "nn" and epoch == args.pinn_warmup_epochs + 1:
            # Calibration happens after all previous warmup updates, once only.
            with torch.enable_grad():
                _, _, initial_raw, _, _ = physics_loss_batch(args, dataset, model, diagnostic_x, diagnostic_y, variant)
                references = make_component_references(initial_raw)
                calibration = calibrate_physics_beta(args, dataset, model, diagnostic_x, diagnostic_y, variant, references)
            if not calibration["gradients_finite"] or not np.isfinite(calibration["calibrated_beta"]):
                raise RuntimeError(f"Invalid calibrated beta for {variant}: {calibration}")
            calibrated_beta = calibration["calibrated_beta"]
            print(f"physics variant={variant}: calibrated_beta={calibrated_beta:.6g}, initial_weighted_gradient_ratio={calibration['weighted_gradient_ratio']:.6g}")
        active_beta = 0.0 if variant == "nn" or references is None else compute_active_beta(calibrated_beta, epoch - 1, args.pinn_warmup_epochs, args.pinn_ramp_epochs)
        if active_beta > 0 and first_active_epoch is None:
            first_active_epoch = epoch
        model.train()
        train_total, train_thick, train_physics = [], [], []
        component_rows = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            pred_norm = model(xb)
            thickness_loss = torch.mean((pred_norm - nm_to_norm(yb, args)) ** 2)
            if active_beta > 0:
                pred_nm = norm_to_nm(pred_norm, args)
                recon = reflectance_normal_incidence_torch(dataset["wavelength"], pred_nm, dataset["n_profiles_torch"])
                target = xb.view(xb.shape[0], dataset["num_channels"], args.num_points)[:, 0, :]
                raw = raw_physics_components(recon, target)
                physics_loss, normalized = normalized_physics_loss(variant, raw, references)
                total_loss = thickness_loss + active_beta * physics_loss
                component_rows.append(scalar_component_values(raw, normalized))
                train_physics.append(float(physics_loss.detach().cpu()))
            else:
                total_loss = thickness_loss
                train_physics.append(np.nan)
            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            optimizer.step()
            train_total.append(float(total_loss.detach().cpu()))
            train_thick.append(float(thickness_loss.detach().cpu()))
        model.eval()
        val_maes, val_component_values = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                pred_norm = model(xb)
                pred_nm = norm_to_nm(pred_norm, args)
                recon = reflectance_normal_incidence_torch(dataset["wavelength"], pred_nm, dataset["n_profiles_torch"])
                target = xb.view(xb.shape[0], dataset["num_channels"], args.num_points)[:, 0, :]
                raw = raw_physics_components(recon, target)
                val_maes.append(float(torch.mean(torch.abs(pred_nm - yb)).cpu()))
                val_component_values.append({key: float(value.cpu()) for key, value in raw.items()})
        val_mae = float(np.mean(val_maes))
        history_row = {
            "variant": variant, "seed": seed, "epoch": epoch, "active_beta": active_beta,
            "calibrated_beta": calibrated_beta,
            "train_total_loss": float(np.mean(train_total)), "train_thickness_loss": float(np.mean(train_thick)),
            "train_spectrum_loss": float(np.nanmean(train_physics)) if active_beta > 0 else np.nan,
            "val_total_loss": np.nan,
            "val_thickness_mae_nm": val_mae,
            "val_spectrum_loss": float(np.mean([row["R"] for row in val_component_values])),
            "validation_mae": val_mae,
            "validation_spectrum_mse": float(np.mean([row["R"] for row in val_component_values])),
            "validation_derivative_mse": float(np.mean([row["D1"] for row in val_component_values])),
            "validation_multiscale_mse": float(np.mean([row["multiscale"] for row in val_component_values])),
        }
        if component_rows:
            keys = component_rows[0].keys()
            history_row.update({f"train_{key}": float(np.mean([row[key] for row in component_rows])) for key in keys})
        history.append(history_row)
        active_epochs = [e for e in range(1, args.epochs + 1) if e > args.pinn_warmup_epochs]
        diagnostic_epochs = {active_epochs[0], active_epochs[len(active_epochs) // 2], active_epochs[-1]} if variant != "nn" and active_epochs else set()
        if epoch in diagnostic_epochs and references is not None:
            diag = physics_gradient_diagnostic(args, dataset, model, diagnostic_x, diagnostic_y, variant, references, calibrated_beta, active_beta, epoch)
            diag.update({"seed": seed, "diagnostic_stage": "initial" if epoch == min(diagnostic_epochs) else ("final" if epoch == max(diagnostic_epochs) else "middle")})
            if not diag["gradients_finite"]:
                raise RuntimeError(f"Non-finite physics gradient for {variant}, epoch={epoch}")
            diagnostics.append(diag)
        print(f"physics={variant} epoch={epoch} beta={active_beta:.5g} thickness_loss={history_row['train_thickness_loss']:.6g} physics_loss={history_row['train_spectrum_loss']:.6g} val_MAE={val_mae:.6g}")
        if val_mae < best_val:
            best_val, best_epoch = val_mae, epoch
            torch.save(model.state_dict(), model_path)
    runtime = time.time() - t0
    if variant != "nn" and (first_active_epoch is None or not diagnostics):
        raise RuntimeError(f"Physics variant was not active: variant={variant}, calibrated_beta={calibrated_beta}")
    write_csv(output_dir / "training_history.csv", history)
    if diagnostics:
        write_csv(output_dir / "gradient_diagnostics.csv", diagnostics)
    plot_losses(history, output_dir / "training_losses.png")
    pred_val, _ = predict(args, dataset, model_path, val_idx)
    pred_test, infer_time = predict(args, dataset, model_path, test_idx)
    val_metrics = evaluate_arrays(args, dataset, pred_val, val_idx)
    test_metrics = evaluate_arrays(args, dataset, pred_test, test_idx)
    val_physics = physics_spectrum_metrics(args, dataset, pred_val, val_idx)
    test_physics = physics_spectrum_metrics(args, dataset, pred_test, test_idx)
    initial_ratio = next((row["weighted_gradient_ratio"] for row in diagnostics if row["diagnostic_stage"] == "initial"), 0.0)
    middle_ratio = next((row["weighted_gradient_ratio"] for row in diagnostics if row["diagnostic_stage"] == "middle"), initial_ratio)
    final_ratio = next((row["weighted_gradient_ratio"] for row in diagnostics if row["diagnostic_stage"] == "final"), initial_ratio)
    summary = {
        "variant": variant, "seed": seed, "method": "CNN-NN" if variant == "nn" else "CNN-PINN",
        "validation_mae": val_metrics["mae_nm"], "test_mae": test_metrics["mae_nm"],
        "validation_corr": val_metrics["mean_layer_corr"], "validation_std_ratio": val_metrics["mean_std_ratio"],
        "validation_spectrum_mse": val_physics["spectrum_mse"], "validation_derivative_mse": val_physics["derivative_mse"], "validation_multiscale_mse": val_physics["multiscale_mse"],
        "test_spectrum_mse": test_physics["spectrum_mse"], "test_derivative_mse": test_physics["derivative_mse"], "test_multiscale_mse": test_physics["multiscale_mse"],
        "actual_midpoint_mae_nm": test_metrics["baseline_mae_nm"], "test_mae_nm": test_metrics["mae_nm"],
        "improvement_over_midpoint_percent": test_metrics["improvement_over_midpoint_percent"],
        "mean_layer_corr": test_metrics["mean_layer_corr"], "median_layer_corr": test_metrics["median_layer_corr"],
        "mean_std_ratio": test_metrics["mean_std_ratio"], "median_std_ratio": test_metrics["median_std_ratio"],
        "SiO2_mae_nm": test_metrics["SiO2_mae_nm"], "TiO2_mae_nm": test_metrics["TiO2_mae_nm"],
        "calibrated_beta": calibrated_beta, "beta_clipped": calibration["beta_clipped"],
        "weighted_gradient_ratio_initial": initial_ratio, "weighted_gradient_ratio_middle": middle_ratio, "weighted_gradient_ratio_final": final_ratio,
        "gradients_finite": calibration["gradients_finite"], "best_epoch": best_epoch, "runtime": runtime,
        "parameter_count": param_count, "inference_time_seconds": infer_time, "run_config_hash": hash_payload(run_cfg),
    }
    write_csv(output_dir / "summary.csv", [summary])
    write_csv(output_dir / "per_layer_metrics.csv", [dict(row, variant=variant, seed=seed) for row in test_metrics["per_layer"]])
    np.savez_compressed(
        output_dir / "predictions.npz", y_true=dataset["y"][test_idx], y_pred=pred_test,
        input_spectrum=dataset["r"][test_idx], sample_indices=test_idx,
    )
    write_run_manifest(args, output_dir, "r_plus_wavelength", calibrated_beta, seed, dataset["total_layers"], dataset, param_count, run_cfg)
    manifest_path = output_dir / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.update({"physics_loss_variant": variant, "physics_gradient_target": float(args.physics_gradient_target), "calibrated_beta": calibrated_beta, "beta_clipped": calibration["beta_clipped"]})
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary, history, diagnostics


def write_run_manifest(args, output_dir, input_mode, beta, seed, total_layers, dataset, param_count, run_cfg):
    files = material_file_hashes(args)
    manifest = {
        "script": "stage13_single_spectrum_pinn.py",
        "time": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "command_line": " ".join(sys.argv),
        "material_files_sha256": files,
        "dataset_seed": args.dataset_seed,
        "selection_seeds": args.selection_seeds,
        "evaluation_seeds": args.evaluation_seeds,
        "split_hash": config_hash(args, total_layers),
        "total_layers": total_layers,
        "thickness_range": [args.thickness_min, args.thickness_max],
        "wavelength_range": [args.wavelength_min, args.wavelength_max],
        "num_points": args.num_points,
        "input_mode": input_mode,
        "beta": float(beta),
        "target_beta": float(beta),
        "model": "Stage13CNN",
        "model_label": "CNN-PINN" if float(beta) > 0 else "CNN-NN",
        "run_config": run_cfg,
        "run_config_hash": hash_payload(run_cfg),
        "parameter_count": param_count,
        "num_channels": dataset["num_channels"],
        "channel_names": dataset["channel_names"],
        "tmm_dtype": "torch complex64 by default",
        "selected_from_test": False,
    }
    Path(output_dir, "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    Path(output_dir, "checkpoint_metadata.json").write_text(
        json.dumps(
            {
                "checkpoint": "best_model.pt",
                "run_config_hash": hash_payload(run_cfg),
                "target_beta": float(beta),
                "model_seed": int(seed),
                "model_architecture": run_cfg["model_architecture"],
                "selected_from_test": False,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def plot_losses(history, path):
    plt.figure(figsize=(7, 4.5))
    for key in ["train_total_loss", "train_thickness_loss", "train_spectrum_loss", "val_spectrum_loss"]:
        if key in history[0]:
            plt.plot([r["epoch"] for r in history], [r.get(key, np.nan) for r in history], label=key)
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.title("Stage 13 loss components")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def aggregate(rows, group_keys, metric="best_val_mae_nm"):
    groups = {}
    for r in rows:
        key = tuple(r[k] for k in group_keys)
        groups.setdefault(key, []).append(r)
    out = []
    for key, vals in groups.items():
        item = {k: key[i] for i, k in enumerate(group_keys)}
        for field in ["best_val_mae_nm", "mae_nm", "mean_layer_corr", "mean_std_ratio", "spectrum_mse"]:
            arr = np.asarray([safe_float(v, field) for v in vals], dtype=float)
            item[f"{field}_mean"] = float(np.nanmean(arr))
            item[f"{field}_std"] = float(np.nanstd(arr, ddof=1)) if len(arr) > 1 else 0.0
        item["num_runs"] = len(vals)
        out.append(item)
    return out


def phase0_tmm_validation(args):
    phase = Path(args.results_dir) / "phase_0_tmm_validation"
    phase.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    wavelength, n_list, n_np, _ = material_profiles(args, args.total_layers, device)
    rng = np.random.default_rng(1300)
    thickness = rng.uniform(args.thickness_min, args.thickness_max, size=(100, args.total_layers)).astype(np.float64)
    r_np = reflectance_normal_incidence_numpy(wavelength.cpu().numpy(), thickness, n_np)
    wavelength_hp = wavelength.to(device=device, dtype=torch.float64)
    n_profiles_hp = torch.from_numpy(n_np).to(device=device)
    t = torch.from_numpy(thickness).to(device=device, dtype=torch.float64).requires_grad_(True)
    r_torch = reflectance_normal_incidence_torch(wavelength_hp, t, n_profiles_hp)
    diff = np.abs(r_np - r_torch.detach().cpu().numpy())
    denom = np.maximum(np.abs(r_np), 1e-12)
    row = {
        "max_abs_error": f"{np.max(diff):.16e}",
        "mean_abs_error": f"{np.mean(diff):.16e}",
        "median_abs_error": f"{np.median(diff):.16e}",
        "p99_abs_error": f"{np.percentile(diff, 99):.16e}",
        "max_relative_error": f"{np.max(diff / denom):.16e}",
        "mean_relative_error": f"{np.mean(diff / denom):.16e}",
        "numpy_dtype": "complex128",
        "torch_dtype": str(n_profiles_hp.dtype),
        "independent_paths": True,
        "passed": bool(np.max(diff) < 1e-5),
    }
    write_csv(phase / "tmm_forward_validation.csv", [row])
    channel_rows = [{"wavelength_index": i, "max_abs_error": f"{np.max(diff[:, i]):.16e}", "mean_abs_error": f"{np.mean(diff[:, i]):.16e}"} for i in range(diff.shape[1])]
    write_csv(phase / "tmm_channel_error.csv", channel_rows)

    grad_rows = []
    for step in [1e-2, 1e-3]:
        errs, rels = [], []
        for sample in range(10):
            d0 = torch.from_numpy(thickness[sample : sample + 1]).to(device=device, dtype=torch.float64).requires_grad_(True)
            r = reflectance_normal_incidence_torch(wavelength_hp, d0, n_profiles_hp)
            loss = r.mean()
            loss.backward()
            auto = d0.grad.detach().cpu().numpy()[0]
            for layer in rng.choice(args.total_layers, size=5, replace=False):
                plus = thickness[sample : sample + 1].copy()
                minus = thickness[sample : sample + 1].copy()
                plus[0, layer] += step
                minus[0, layer] -= step
                fd = (reflectance_normal_incidence_numpy(wavelength.cpu().numpy(), plus, n_np).mean() - reflectance_normal_incidence_numpy(wavelength.cpu().numpy(), minus, n_np).mean()) / (2 * step)
                err = abs(auto[layer] - fd)
                errs.append(err)
                rels.append(err / max(abs(fd), 1e-12))
        grad_rows.append(
            {
                "finite_difference_step_nm": step,
                "gradient_finite": bool(torch.isfinite(t.grad).all().item() if t.grad is not None else True),
                "max_gradient_abs_error": f"{np.max(errs):.16e}",
                "mean_gradient_abs_error": f"{np.mean(errs):.16e}",
                "max_gradient_relative_error": f"{np.max(rels):.16e}",
                "mean_gradient_relative_error": f"{np.mean(rels):.16e}",
                "passed": bool(np.max(rels) < 1e-2),
            }
        )
    write_csv(phase / "tmm_gradient_validation.csv", grad_rows)
    plt.figure(figsize=(7, 4))
    plt.plot(wavelength.cpu().numpy(), r_np[0], label="NumPy")
    plt.plot(wavelength.cpu().numpy(), r_torch.detach().cpu().numpy()[0], "--", label="PyTorch")
    plt.xlabel("wavelength (nm)")
    plt.ylabel("R")
    plt.legend()
    plt.title("Independent TMM validation example")
    plt.tight_layout()
    plt.savefig(phase / "tmm_validation_example.png", dpi=200)
    plt.close()
    if not row["passed"] or not all(str(r["passed"]).lower() == "true" for r in grad_rows):
        raise RuntimeError("Independent TMM or gradient validation failed; see phase_0_tmm_validation.")
    return row, grad_rows


def phase_a_input_screening(args):
    phase = Path(args.results_dir) / "phase_a_input_screening"
    phase.mkdir(parents=True, exist_ok=True)
    modes = parse_csv(args.input_modes)
    seeds = parse_csv(args.selection_seeds, int)
    rows = []
    channel_rows = []
    for mode in modes:
        dataset = split_data_for_mode(args, mode)
        channel_rows.extend([dict(r, input_mode=mode) for r in channel_statistics(dataset["x"], dataset["channel_names"], args.num_points)])
        for seed in seeds:
            out = phase / f"{mode}_seed_{seed}"
            rows.append(train_run(args, mode, 0.0, seed, out))
            write_csv(phase / "input_screening_summary.csv", rows)
    write_csv(phase / "input_channel_statistics.csv", channel_rows)
    agg = aggregate(rows, ["input_mode"])
    ranked = sorted(agg, key=lambda r: (r["best_val_mae_nm_mean"], len(split_data_for_mode(args, r["input_mode"])["channel_names"])))
    for i, r in enumerate(ranked, 1):
        r["rank"] = i
        r["selected_for_phase_b"] = i <= 2
    write_csv(phase / "input_screening_aggregate.csv", agg)
    write_csv(phase / "input_screening_ranking.csv", ranked)
    plot_bar_metric(ranked, "input_mode", "best_val_mae_nm_mean", phase / "input_screening_val_mae.png", "Validation MAE by input mode")
    plot_seed_variability(rows, phase / "input_screening_seed_variability.png")
    return [r["input_mode"] for r in ranked[:2]]


def plot_bar_metric(rows, label_key, value_key, path, title):
    plt.figure(figsize=(8, 4.5))
    labels = [r[label_key] for r in rows]
    vals = [float(r[value_key]) for r in rows]
    plt.bar(np.arange(len(vals)), vals)
    plt.xticks(np.arange(len(vals)), labels, rotation=20)
    plt.ylabel(value_key)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def plot_seed_variability(rows, path):
    plt.figure(figsize=(8, 4.5))
    for mode in sorted({r["input_mode"] for r in rows}):
        vals = [safe_float(r, "best_val_mae_nm") for r in rows if r["input_mode"] == mode]
        plt.plot(range(len(vals)), vals, marker="o", label=mode)
    plt.xlabel("selection seed index")
    plt.ylabel("validation MAE (nm)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def phase_b_pinn_selection(args, selected_modes):
    phase = Path(args.results_dir) / "phase_b_pinn_selection"
    phase.mkdir(parents=True, exist_ok=True)
    seeds = parse_csv(args.selection_seeds, int)
    betas = parse_csv(args.beta_values, float)
    rows = []
    for mode in selected_modes:
        for beta in betas:
            for seed in seeds:
                if beta == 0.0:
                    src = Path(args.results_dir) / "phase_a_input_screening" / f"{mode}_seed_{seed}" / "summary.csv"
                    if src.exists():
                        row = read_csv(src)[0]
                        row = dict(row)
                        row["phase_b_reused_beta0"] = True
                        rows.append(row)
                        write_csv(phase / "pinn_beta_selection_summary.csv", rows)
                        continue
                out = phase / f"{mode}_beta_{token(beta)}_seed_{seed}"
                row = train_run(args, mode, beta, seed, out)
                row["phase_b_reused_beta0"] = False
                rows.append(row)
                write_csv(phase / "pinn_beta_selection_summary.csv", rows)
    agg = aggregate(rows, ["input_mode", "beta"])
    decisions = []
    for mode in selected_modes:
        sub = [r for r in agg if r["input_mode"] == mode]
        best_mean = min(float(r["best_val_mae_nm_mean"]) for r in sub)
        candidates = [r for r in sub if float(r["best_val_mae_nm_mean"]) <= best_mean + 0.05]
        chosen = sorted(candidates, key=lambda r: float(r["beta"]))[0]
        for r in sub:
            r["selected_best"] = r is chosen
        decisions.append({"input_mode": mode, "selected_beta": chosen["beta"], "selection_metric": "mean validation thickness MAE", "selected_from_test": False})
    write_csv(phase / "pinn_beta_selection_aggregate.csv", agg)
    write_csv(phase / "pinn_beta_selection_decision.csv", decisions)
    plot_beta_curves(agg, phase / "pinn_beta_val_mae.png", "best_val_mae_nm_mean")
    plot_beta_curves(agg, phase / "pinn_beta_corr.png", "mean_layer_corr_mean")
    plot_beta_tradeoff(agg, phase / "pinn_beta_spectrum_tradeoff.png")
    return {d["input_mode"]: float(d["selected_beta"]) for d in decisions}


def plot_beta_curves(rows, path, field):
    plt.figure(figsize=(7, 4.5))
    for mode in sorted({r["input_mode"] for r in rows}):
        sub = sorted([r for r in rows if r["input_mode"] == mode], key=lambda r: float(r["beta"]))
        plt.plot([float(r["beta"]) for r in sub], [float(r[field]) for r in sub], marker="o", label=mode)
    plt.xscale("symlog", linthresh=1e-6)
    plt.xlabel("beta")
    plt.ylabel(field)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def plot_beta_tradeoff(rows, path):
    plt.figure(figsize=(6, 5))
    for mode in sorted({r["input_mode"] for r in rows}):
        sub = [r for r in rows if r["input_mode"] == mode]
        plt.scatter([float(r["spectrum_mse_mean"]) for r in sub], [float(r["best_val_mae_nm_mean"]) for r in sub], label=mode)
    plt.xlabel("test spectrum MSE (reference)")
    plt.ylabel("validation MAE (nm)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def phase_c_final_evaluation(args, selected_betas):
    phase = Path(args.results_dir) / "phase_c_final_evaluation"
    phase.mkdir(parents=True, exist_ok=True)
    seeds = parse_csv(args.evaluation_seeds, int)
    rows, layer_rows = [], []
    for mode, beta in selected_betas.items():
        runs = [(0.0, "NN")]
        if float(beta) > 0:
            runs.append((float(beta), "PINN"))
        for eval_beta, label in runs:
            for seed in seeds:
                out = phase / f"{mode}_{label}_beta_{token(eval_beta)}_seed_{seed}"
                row = train_run(args, mode, eval_beta, seed, out)
                row["method"] = label
                row["selected_method"] = "PINN" if label == "PINN" else "NN"
                rows.append(row)
                for lr in read_csv(out / "per_layer_metrics.csv"):
                    layer_rows.append(dict(lr, method=label))
                write_csv(phase / "nn_pinn_summary.csv", rows)
                write_csv(phase / "nn_pinn_per_layer.csv", layer_rows)
    agg = aggregate(rows, ["input_mode", "method", "beta"])
    write_csv(phase / "nn_pinn_aggregate.csv", agg)
    paired = []
    for mode in selected_betas:
        if float(selected_betas[mode]) <= 0:
            continue
        for seed in seeds:
            nn = next(r for r in rows if r["input_mode"] == mode and r["method"] == "NN" and int(r["seed"]) == seed)
            pinn = next(r for r in rows if r["input_mode"] == mode and r["method"] == "PINN" and int(r["seed"]) == seed)
            paired.append(
                {
                    "input_mode": mode,
                    "seed": seed,
                    "pinn_minus_nn_mae": safe_float(pinn, "mae_nm") - safe_float(nn, "mae_nm"),
                    "pinn_improved": safe_float(pinn, "mae_nm") < safe_float(nn, "mae_nm"),
                    "spectrum_mse_difference": safe_float(pinn, "spectrum_mse") - safe_float(nn, "spectrum_mse"),
                }
            )
    write_csv(phase / "nn_pinn_paired_comparison.csv", paired)
    plot_final_bars(agg, phase)
    return min(agg, key=lambda r: float(r["mae_nm_mean"]))


def plot_final_bars(agg, phase):
    for field, name in [("mae_nm_mean", "mae"), ("mean_layer_corr_mean", "corr"), ("mean_std_ratio_mean", "std_ratio"), ("spectrum_mse_mean", "spectrum_mse")]:
        plt.figure(figsize=(8, 4.5))
        labels = [f"{r['input_mode']}\n{r['method']}" for r in agg]
        plt.bar(np.arange(len(agg)), [float(r[field]) for r in agg])
        plt.xticks(np.arange(len(agg)), labels, rotation=20)
        plt.ylabel(field)
        plt.tight_layout()
        plt.savefig(phase / f"nn_vs_pinn_{name}.png", dpi=200)
        plt.close()


def phase_d_physics_diagnostics(args):
    phase = Path(args.results_dir) / "phase_d_physics_diagnostics"
    phase.mkdir(parents=True, exist_ok=True)
    rows = read_csv(Path(args.results_dir) / "phase_c_final_evaluation" / "nn_pinn_summary.csv")
    sample_rows = []
    for mode in sorted({r["input_mode"] for r in rows}):
        seeds = sorted({int(r["seed"]) for r in rows if r["input_mode"] == mode})
        for seed in seeds:
            nn_dir = next((Path(args.results_dir) / "phase_c_final_evaluation").glob(f"{mode}_NN_*_seed_{seed}"))
            pinn_matches = list((Path(args.results_dir) / "phase_c_final_evaluation").glob(f"{mode}_PINN_*_seed_{seed}"))
            if not pinn_matches:
                continue
            pinn_dir = pinn_matches[0]
            nn = np.load(nn_dir / "predictions.npz")
            pn = np.load(pinn_dir / "predictions.npz")
            nn_err = np.mean(np.abs(nn["y_pred"] - nn["y_true"]), axis=1)
            pn_err = np.mean(np.abs(pn["y_pred"] - pn["y_true"]), axis=1)
            for i in range(len(nn_err)):
                sample_rows.append({"input_mode": mode, "seed": seed, "sample_index": i, "nn_thickness_mae": float(nn_err[i]), "pinn_thickness_mae": float(pn_err[i]), "pinn_improved_thickness": bool(pn_err[i] < nn_err[i])})
    write_csv(phase / "physics_consistency_per_sample.csv", sample_rows)
    summary = []
    for mode in sorted({r["input_mode"] for r in sample_rows}):
        sub = [r for r in sample_rows if r["input_mode"] == mode]
        summary.append({"input_mode": mode, "pinn_thickness_improved_ratio": float(np.mean([str(r["pinn_improved_thickness"]).lower() == "true" for r in sub]))})
    write_csv(phase / "physics_consistency_summary.csv", summary)


def phase_e_identifiability(args, best_agg):
    phase = Path(args.results_dir) / "phase_e_identifiability"
    phase.mkdir(parents=True, exist_ok=True)
    mode = best_agg["input_mode"]
    dataset = split_data_for_mode(args, mode)
    test_idx = dataset["test_idx"][: max(args.identifiability_samples, 20)]
    r = dataset["r"][test_idx]
    y = dataset["y"][test_idx]
    # Collision search on a bounded subset.
    centered = r - r.mean(axis=0, keepdims=True)
    u, s, vt = np.linalg.svd(centered, full_matrices=False)
    z = centered @ vt[: min(args.collision_pca_components, vt.shape[0])].T
    pairs = []
    seen_pairs = set()
    for i in range(len(z)):
        dist = np.mean((z - z[i]) ** 2, axis=1)
        order = np.argsort(dist)
        for j in order[1 : args.collision_neighbors + 1]:
            a, b = sorted((int(test_idx[i]), int(test_idx[j])))
            if (a, b) in seen_pairs:
                continue
            seen_pairs.add((a, b))
            spec = float(np.mean((r[i] - r[j]) ** 2))
            thick = float(np.mean(np.abs(y[i] - y[j])))
            pairs.append({"i": a, "j": b, "spectral_distance": spec, "thickness_distance": thick, "max_layer_thickness_distance": float(np.max(np.abs(y[i] - y[j])))})
    pairs = sorted(pairs, key=lambda p: (p["spectral_distance"], -p["thickness_distance"]))[: max(20, args.collision_neighbors)]
    write_csv(phase / "spectral_collision_pairs.csv", pairs)
    plot_collisions(phase, r, y, test_idx, pairs)
    jacobian_analysis(args, phase, dataset, test_idx[: args.identifiability_samples])
    null_direction_analysis(args, phase, dataset, test_idx[: min(20, len(test_idx))])


def plot_collisions(phase, r, y, test_idx, pairs):
    plt.figure(figsize=(6, 5))
    plt.scatter([p["spectral_distance"] for p in pairs], [p["thickness_distance"] for p in pairs], s=12)
    plt.xlabel("spectral MSE")
    plt.ylabel("mean thickness distance (nm)")
    plt.tight_layout()
    plt.savefig(phase / "spectral_distance_vs_thickness_distance.png", dpi=200)
    plt.close()
    fig, axes = plt.subplots(4, 2, figsize=(9, 9))
    wl = np.linspace(400, 900, r.shape[1])
    for row, p in enumerate(pairs[:4]):
        ia = np.where(test_idx == p["i"])[0][0]
        ib = np.where(test_idx == p["j"])[0][0]
        axes[row, 0].plot(wl, r[ia], label="a")
        axes[row, 0].plot(wl, r[ib], label="b")
        axes[row, 0].set_title(f"MSE={p['spectral_distance']:.2e}")
        axes[row, 1].plot(np.arange(1, y.shape[1] + 1), y[ia], marker="o")
        axes[row, 1].plot(np.arange(1, y.shape[1] + 1), y[ib], marker="o")
        axes[row, 1].set_title(f"dMAE={p['thickness_distance']:.2f} nm")
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(phase / "spectral_collision_examples.png", dpi=200)
    plt.close(fig)


def jacobian_for_sample(args, dataset, thickness):
    device = torch.device(args.device)
    d = torch.from_numpy(thickness[None, :].astype(np.float32)).to(device).requires_grad_(True)
    def fn(x):
        return reflectance_normal_incidence_torch(dataset["wavelength"], x, dataset["n_profiles_torch"])[0]
    jac = torch.autograd.functional.jacobian(fn, d, vectorize=False)
    return jac[:, 0, :].detach().cpu().numpy()


def jacobian_analysis(args, phase, dataset, idx):
    rows, sv_rows, sens_rows = [], [], []
    sims = []
    for sample_idx in tqdm(idx, desc="Jacobian"):
        j = jacobian_for_sample(args, dataset, dataset["y"][sample_idx])
        sv = np.linalg.svd(j, compute_uv=False)
        largest, smallest = float(sv[0]), float(sv[-1])
        p = sv / max(np.sum(sv), 1e-12)
        entropy_rank = float(np.exp(-np.sum(p * np.log(p + 1e-12))))
        rows.append({"sample_index": int(sample_idx), "largest_singular": largest, "smallest_singular": smallest, "condition_number": largest / max(smallest, 1e-12), "effective_rank_threshold": int(np.sum(sv > 1e-3 * largest)), "entropy_effective_rank": entropy_rank, "stable_rank": float(np.sum(sv**2) / max(largest**2, 1e-12))})
        for k, val in enumerate(sv):
            sv_rows.append({"sample_index": int(sample_idx), "singular_index": k + 1, "singular_value": float(val)})
        norms = np.linalg.norm(j, axis=0)
        for layer, norm in enumerate(norms, 1):
            sens_rows.append({"sample_index": int(sample_idx), "layer_index": layer, "sensitivity_norm": float(norm)})
        normed = j / np.maximum(norms.reshape(1, -1), 1e-12)
        sims.append(normed.T @ normed)
    write_csv(phase / "jacobian_summary.csv", rows)
    write_csv(phase / "jacobian_singular_values.csv", sv_rows)
    write_csv(phase / "jacobian_layer_sensitivity.csv", sens_rows)
    sim_mean = np.mean(sims, axis=0)
    sim_rows = [{"layer_i": i + 1, "layer_j": j + 1, "cosine_similarity": float(sim_mean[i, j])} for i in range(sim_mean.shape[0]) for j in range(sim_mean.shape[1])]
    write_csv(phase / "jacobian_layer_similarity.csv", sim_rows)
    plot_jacobian(phase, rows, sv_rows, sens_rows, sim_mean)


def plot_jacobian(phase, rows, sv_rows, sens_rows, sim_mean):
    max_idx = max(int(r["singular_index"]) for r in sv_rows)
    vals = [np.mean([float(r["singular_value"]) for r in sv_rows if int(r["singular_index"]) == i]) for i in range(1, max_idx + 1)]
    plt.figure(figsize=(6, 4))
    plt.semilogy(range(1, max_idx + 1), vals, marker="o")
    plt.xlabel("singular index")
    plt.ylabel("singular value")
    plt.tight_layout()
    plt.savefig(phase / "jacobian_singular_value_plot.png", dpi=200)
    plt.close()
    plt.figure(figsize=(6, 4))
    plt.hist([float(r["entropy_effective_rank"]) for r in rows], bins=20)
    plt.xlabel("entropy effective rank")
    plt.tight_layout()
    plt.savefig(phase / "jacobian_effective_rank.png", dpi=200)
    plt.close()
    plt.figure(figsize=(6, 4))
    plt.hist([float(r["condition_number"]) for r in rows], bins=20)
    plt.xlabel("condition number")
    plt.tight_layout()
    plt.savefig(phase / "jacobian_condition_number.png", dpi=200)
    plt.close()
    layers = sorted({int(r["layer_index"]) for r in sens_rows})
    means = [np.mean([float(r["sensitivity_norm"]) for r in sens_rows if int(r["layer_index"]) == l]) for l in layers]
    plt.figure(figsize=(8, 4))
    plt.plot(layers, means, marker="o")
    plt.xlabel("layer")
    plt.ylabel("sensitivity norm")
    plt.tight_layout()
    plt.savefig(phase / "jacobian_layer_sensitivity.png", dpi=200)
    plt.close()
    plt.figure(figsize=(6, 5))
    plt.imshow(sim_mean, vmin=-1, vmax=1, cmap="coolwarm")
    plt.colorbar(label="cosine similarity")
    plt.tight_layout()
    plt.savefig(phase / "jacobian_layer_similarity_heatmap.png", dpi=200)
    plt.close()


def null_direction_analysis(args, phase, dataset, idx):
    rows = []
    wl = np.linspace(args.wavelength_min, args.wavelength_max, args.num_points)
    fig_s, ax_s = plt.subplots(min(4, len(idx)), 1, figsize=(8, 3 * min(4, len(idx))))
    fig_d, ax_d = plt.subplots(min(4, len(idx)), 1, figsize=(8, 3 * min(4, len(idx))))
    if min(4, len(idx)) == 1:
        ax_s, ax_d = [ax_s], [ax_d]
    for plot_i, sample_idx in enumerate(idx[:20]):
        j = jacobian_for_sample(args, dataset, dataset["y"][sample_idx])
        _, _, vh = np.linalg.svd(j, full_matrices=False)
        v = vh[-1]
        for target in [1.0, 2.0, 4.0]:
            for sign in [-1, 1]:
                delta = sign * v / max(np.mean(np.abs(v)), 1e-12) * target
                pert = np.clip(dataset["y"][sample_idx] + delta, args.thickness_min, args.thickness_max)
                base_r = dataset["r"][sample_idx]
                pert_r = reflectance_normal_incidence_numpy(dataset["wavelength"].cpu().numpy(), pert[None, :], dataset["n_profiles_numpy"])[0]
                rows.append({"sample_index": int(sample_idx), "target_mean_abs_change_nm": target, "direction_sign": sign, "thickness_mean_abs_change_nm": float(np.mean(np.abs(pert - dataset["y"][sample_idx]))), "thickness_max_abs_change_nm": float(np.max(np.abs(pert - dataset["y"][sample_idx]))), "spectrum_mse": float(np.mean((pert_r - base_r) ** 2)), "spectrum_max_abs_change": float(np.max(np.abs(pert_r - base_r))), "boundary_limited": bool(np.any((pert <= args.thickness_min + 1e-6) | (pert >= args.thickness_max - 1e-6)))})
        if plot_i < len(ax_s):
            ax_s[plot_i].plot(wl, dataset["r"][sample_idx], label="base")
            ax_s[plot_i].plot(wl, pert_r, "--", label="perturbed")
            ax_s[plot_i].legend()
            ax_d[plot_i].plot(dataset["y"][sample_idx], marker="o", label="base")
            ax_d[plot_i].plot(pert, marker="o", label="perturbed")
            ax_d[plot_i].legend()
    write_csv(phase / "null_direction_examples.csv", rows)
    fig_s.tight_layout()
    fig_s.savefig(phase / "null_direction_spectrum_examples.png", dpi=200)
    plt.close(fig_s)
    fig_d.tight_layout()
    fig_d.savefig(phase / "null_direction_thickness_examples.png", dpi=200)
    plt.close(fig_d)


def write_report(args):
    out = Path(args.results_dir)
    report = out / "stage13_single_spectrum_pinn_report.md"
    lines = [
        "# Stage 13 Single-Spectrum Strict PINN Report",
        "",
        "This stage uses one normal-incidence reflectance spectrum for 20 independent layer thicknesses.",
        "Fixed wavelength/material n/k channels are known physical conditions, not additional sample-dependent observations.",
        "Beta selection uses selection seeds only; evaluation seeds are held out from hyperparameter selection.",
        "The strict PINN loss uses the validated differentiable TMM, not a frozen surrogate.",
        "Spectrum MSE reduction is reported separately from true thickness MAE and is not treated as proof of uniqueness.",
    ]
    report.write_text("\n".join(lines), encoding="utf-8")


def run_single_spectrum(args):
    phase0_tmm_validation(args)
    selected_modes = phase_a_input_screening(args)
    selected_betas = phase_b_pinn_selection(args, selected_modes)
    best = phase_c_final_evaluation(args, selected_betas)
    phase_d_physics_diagnostics(args)
    phase_e_identifiability(args, best)
    write_report(args)


def run_pinn_sanity_check(args):
    beta_schedule_self_test()
    phase0_tmm_validation(args)
    phase = Path(args.results_dir) / "pinn_sanity_check"
    phase.mkdir(parents=True, exist_ok=True)
    seed = parse_csv(args.selection_seeds, int)[0]
    positive = [b for b in parse_csv(args.beta_values, float) if b > 0]
    if not positive:
        raise ValueError("--pinn-sanity-check requires at least one positive beta in --beta-values.")
    betas = [0.0, positive[0]]
    rows = []
    for beta in betas:
        out = phase / f"r_only_{'CNN_NN' if beta == 0 else 'CNN_PINN'}_beta_{token(beta)}_seed_{seed}"
        row = train_run(args, "r_only", beta, seed, out)
        history = read_csv(out / "training_history.csv")
        rows.append(
            {
                "beta": float(beta),
                "active_beta_max": max(safe_float(r, "active_beta", 0.0) for r in history),
                "spectrum_loss_max": max(safe_float(r, "train_spectrum_loss", 0.0) for r in history),
                "spectrum_loss_last": safe_float(history[-1], "train_spectrum_loss", 0.0),
                "thickness_mae": safe_float(row, "mae_nm"),
                "spectrum_mse": safe_float(row, "spectrum_mse"),
                "gradient_finite": row.get("gradient_finite", True),
                "pinn_physically_active": bool(float(beta) > 0 and str(row.get("pinn_physically_active", "")).lower() == "true"),
            }
        )
    positive_row = next(r for r in rows if float(r["beta"]) > 0)
    if not positive_row["pinn_physically_active"]:
        raise RuntimeError(f"PINN sanity check failed: {positive_row}")
    write_csv(phase / "pinn_sanity_summary.csv", rows)
    print("PINN sanity check passed.")
    for row in rows:
        print(row)


def beta_study_aggregate(rows):
    metrics = ["val_mae_nm", "val_corr", "val_std_ratio", "val_spectrum_mse", "test_mae_nm", "test_corr", "test_std_ratio", "test_spectrum_mse"]
    grouped = {}
    for row in rows:
        grouped.setdefault(float(row["beta"]), []).append(row)
    output = []
    for beta, values in sorted(grouped.items()):
        item = {"beta": beta, "num_selection_seeds": len(values)}
        for metric in metrics:
            values_np = np.asarray([safe_float(row, metric) for row in values], dtype=float)
            item[f"{metric}_mean"] = float(np.nanmean(values_np))
            item[f"{metric}_std"] = float(np.nanstd(values_np, ddof=1)) if len(values_np) > 1 else 0.0
        item["win_count"] = 0
        output.append(item)
    for seed in sorted({int(row["seed"]) for row in rows}):
        candidates = [row for row in rows if int(row["seed"]) == seed]
        best = min(safe_float(row, "val_mae_nm") for row in candidates)
        for row in candidates:
            if safe_float(row, "val_mae_nm") <= best + 1e-12:
                next(item for item in output if float(item["beta"]) == float(row["beta"]))["win_count"] += 1
    return output


def choose_beta(rows, positive_only=False, tie_threshold=0.05):
    candidates = [row for row in rows if (float(row["beta"]) > 0 if positive_only else True)]
    if not candidates:
        return None
    best = min(float(row["val_mae_nm_mean"]) for row in candidates)
    tied = [row for row in candidates if float(row["val_mae_nm_mean"]) <= best + float(tie_threshold)]
    return min(tied, key=lambda row: float(row["beta"]))


def plot_beta_study_curve(rows, field, path, title, ylabel):
    ordered = sorted(rows, key=lambda row: float(row["beta"]))
    x = np.arange(len(ordered))
    values = [safe_float(row, field) for row in ordered]
    errors = [safe_float(row, f"{field}_std", 0.0) for row in ordered]
    labels = [f"{float(row['beta']):g}" for row in ordered]
    plt.figure(figsize=(8, 4.8))
    plt.errorbar(x, values, yerr=errors, marker="o", capsize=3)
    plt.xticks(x, labels)
    plt.xlabel("target beta")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def plot_gradient_ratio(rows, path):
    grouped = {}
    for row in rows:
        grouped.setdefault(float(row["target_beta"]), []).append(safe_float(row, "weighted_gradient_ratio"))
    ordered = sorted(grouped.items())
    plt.figure(figsize=(8, 4.8))
    plt.errorbar(
        np.arange(len(ordered)),
        [float(np.nanmean(values)) for _, values in ordered],
        yerr=[float(np.nanstd(values, ddof=1)) if len(values) > 1 else 0.0 for _, values in ordered],
        marker="o", capsize=3,
    )
    plt.xticks(np.arange(len(ordered)), [f"{beta:g}" for beta, _ in ordered])
    plt.xlabel("target beta")
    plt.ylabel("weighted gradient ratio")
    plt.title("Strict PINN physical-gradient strength")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def plot_loss_tradeoff(rows, path):
    ordered = sorted(rows, key=lambda row: float(row["beta"]))
    plt.figure(figsize=(6.5, 5))
    plt.scatter([safe_float(row, "val_spectrum_mse_mean") for row in ordered], [safe_float(row, "val_mae_nm_mean") for row in ordered])
    for row in ordered:
        plt.annotate(f"{float(row['beta']):g}", (safe_float(row, "val_spectrum_mse_mean"), safe_float(row, "val_mae_nm_mean")), fontsize=8)
    plt.xlabel("validation spectrum MSE")
    plt.ylabel("validation thickness MAE (nm)")
    plt.title("Spectrum-thickness tradeoff")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def time_limit_reached(start_time, args):
    return time.time() - start_time >= float(args.beta_study_max_runtime_seconds)


def run_stage13_beta_strength_study(args):
    if args.total_layers != 20:
        raise ValueError("Stage 13 beta-strength study is fixed to total_layers=20.")
    modes = parse_csv(args.input_modes)
    if modes != ["r_plus_wavelength"]:
        raise ValueError("Stage 13 beta-strength study requires --input-modes r_plus_wavelength.")
    phase_selection = Path(args.results_dir) / "phase_beta_selection"
    phase_evaluation = Path(args.results_dir) / "phase_beta_evaluation"
    phase_selection.mkdir(parents=True, exist_ok=True)
    phase_evaluation.mkdir(parents=True, exist_ok=True)
    start_time = time.time()
    beta_values = parse_csv(args.beta_values, float)
    selection_seeds = parse_csv(args.selection_seeds, int)
    evaluation_seeds = parse_csv(args.evaluation_seeds, int)

    # Load/build the physical arrays once. All model runs derive their input
    # tensor from this object; beta and model seeds never regenerate R(lambda).
    physical = generate_or_load_dataset(args, args.total_layers)
    dataset = split_data_for_mode(args, "r_plus_wavelength", args.total_layers, cached_physical_data=physical)
    print("Stage 13 beta-strength study: dataset_generated_once=True")
    print(f"input_mode=r_plus_wavelength, num_channels={dataset['num_channels']}, input_dim={dataset['num_channels'] * args.num_points}")
    print(f"selection seeds={selection_seeds}; evaluation seeds={evaluation_seeds}; beta values={beta_values}")

    selection_rows = []
    total_selection = len(selection_seeds) * len(beta_values)
    completed = 0
    for seed in selection_seeds:
        for beta in beta_values:
            completed += 1
            out = phase_selection / f"r_plus_wavelength_{'CNN_NN' if beta == 0 else 'CNN_PINN'}_beta_{token(beta)}_seed_{seed}"
            print(f"Selection {completed}/{total_selection}: seed={seed}, beta={beta:g}")
            args._study_input_mode = "r_plus_wavelength"
            args._study_seed = seed
            try:
                row = train_run(args, "r_plus_wavelength", beta, seed, out, dataset=dataset, gradient_diagnostics=beta > 0)
                row = dict(row, phase="selection", status="completed")
            except Exception as exc:
                write_csv(phase_selection / "beta_strength_failures.csv", [{"seed": seed, "beta": beta, "error": repr(exc), "time": datetime.now().isoformat()}])
                raise RuntimeError(f"Beta strength selection failed for seed={seed}, beta={beta}: {exc}") from exc
            selection_rows.append(row)
            write_csv(phase_selection / "beta_strength_summary.csv", selection_rows)
            if time_limit_reached(start_time, args):
                print(f"Time limit reached after {completed}/{total_selection} selection models. Resume to continue.")
                return {"status": "time_limited", "completed_selection": completed, "total_selection": total_selection}

    gradient_rows = []
    for path in phase_selection.glob("*/gradient_strength_diagnostics.csv"):
        gradient_rows.extend(read_csv(path))
    write_csv(phase_selection / "gradient_strength_diagnostics.csv", gradient_rows)
    aggregate_rows = beta_study_aggregate(selection_rows)
    overall = choose_beta(aggregate_rows, positive_only=False, tie_threshold=args.beta_tie_threshold)
    positive = choose_beta(aggregate_rows, positive_only=True, tie_threshold=args.beta_tie_threshold)
    for row in aggregate_rows:
        row["selected_overall_beta"] = float(row["beta"]) == float(overall["beta"])
        row["selected_positive_beta"] = float(row["beta"]) == float(positive["beta"])
        row["selection_metric"] = "mean validation thickness MAE"
        row["selected_from_test"] = False
    decision = [{
        "input_mode": "r_plus_wavelength",
        "selected_overall_beta": float(overall["beta"]),
        "selected_positive_beta": float(positive["beta"]),
        "selection_metric": "mean validation thickness MAE",
        "tie_threshold_nm": float(args.beta_tie_threshold),
        "selected_from_test": False,
    }]
    write_csv(phase_selection / "beta_strength_aggregate.csv", aggregate_rows)
    write_csv(phase_selection / "beta_selection_decision.csv", decision)
    plot_beta_study_curve(aggregate_rows, "val_mae_nm_mean", phase_selection / "beta_val_mae.png", "Stage 13 beta strength: validation MAE", "validation MAE (nm)")
    plot_beta_study_curve(aggregate_rows, "val_corr_mean", phase_selection / "beta_val_corr.png", "Stage 13 beta strength: validation correlation", "mean layer correlation")
    plot_beta_study_curve(aggregate_rows, "val_std_ratio_mean", phase_selection / "beta_val_std_ratio.png", "Stage 13 beta strength: validation std ratio", "mean pred/std ratio")
    plot_beta_study_curve(aggregate_rows, "val_spectrum_mse_mean", phase_selection / "beta_val_spectrum_mse.png", "Stage 13 beta strength: validation spectrum MSE", "spectrum MSE")
    plot_loss_tradeoff(aggregate_rows, phase_selection / "beta_loss_tradeoff.png")
    plot_gradient_ratio(gradient_rows, phase_selection / "beta_weighted_gradient_ratio.png")

    evaluation_betas = [0.0, float(positive["beta"])]
    if float(overall["beta"]) not in evaluation_betas:
        evaluation_betas.append(float(overall["beta"]))
    evaluation_rows, per_sample, per_layer = [], [], []
    total_eval = len(evaluation_seeds) * len(evaluation_betas)
    completed_eval = 0
    for seed in evaluation_seeds:
        run_rows = {}
        for beta in evaluation_betas:
            completed_eval += 1
            label = "CNN_NN" if beta == 0 else ("diagnostic_positive_pinn" if beta == float(positive["beta"]) and beta != float(overall["beta"]) else "CNN_PINN")
            out = phase_evaluation / f"r_plus_wavelength_{label}_beta_{token(beta)}_seed_{seed}"
            print(f"Evaluation {completed_eval}/{total_eval}: seed={seed}, beta={beta:g}, label={label}")
            args._study_input_mode = "r_plus_wavelength"
            args._study_seed = seed
            summary = train_run(args, "r_plus_wavelength", beta, seed, out, dataset=dataset, gradient_diagnostics=beta > 0)
            summary = dict(summary, phase="evaluation", label=label, diagnostic_positive_pinn=(label == "diagnostic_positive_pinn"))
            evaluation_rows.append(summary)
            run_rows[beta] = (summary, out)
            for row in read_csv(out / "per_layer_metrics.csv"):
                per_layer.append(dict(row, evaluation_label=label))
            write_csv(phase_evaluation / "beta_evaluation_summary.csv", evaluation_rows)
            if time_limit_reached(start_time, args):
                print(f"Time limit reached after {completed_eval}/{total_eval} evaluation models. Resume to continue.")
                return {"status": "time_limited", "selected_overall_beta": overall["beta"], "selected_positive_beta": positive["beta"]}
        if 0.0 in run_rows and float(positive["beta"]) in run_rows:
            nn_npz = np.load(run_rows[0.0][1] / "predictions.npz")
            pn_npz = np.load(run_rows[float(positive["beta"])][1] / "predictions.npz")
            nn_mae = np.mean(np.abs(nn_npz["y_pred"] - nn_npz["y_true"]), axis=1)
            pn_mae = np.mean(np.abs(pn_npz["y_pred"] - pn_npz["y_true"]), axis=1)
            nn_spec = spectrum_mse_per_sample_for_pred(args, dataset, nn_npz["y_pred"], nn_npz["sample_indices"])
            pn_spec = spectrum_mse_per_sample_for_pred(args, dataset, pn_npz["y_pred"], pn_npz["sample_indices"])
            for i in range(len(nn_mae)):
                per_sample.append({
                    "seed": seed, "sample_index": int(nn_npz["sample_indices"][i]),
                    "nn_thickness_mae": float(nn_mae[i]), "pinn_thickness_mae": float(pn_mae[i]),
                    "nn_spectrum_mse": float(nn_spec[i]), "pinn_spectrum_mse": float(pn_spec[i]),
                    "pinn_improved_thickness": bool(pn_mae[i] < nn_mae[i]),
                    "pinn_improved_spectrum": bool(pn_spec[i] < nn_spec[i]),
                    "spectrum_improved_thickness_worsened": bool(pn_spec[i] < nn_spec[i] and pn_mae[i] > nn_mae[i]),
                })
    write_csv(phase_evaluation / "beta_evaluation_summary.csv", evaluation_rows)
    eval_aggregate = beta_study_aggregate(evaluation_rows)
    write_csv(phase_evaluation / "beta_evaluation_aggregate.csv", eval_aggregate)
    write_csv(phase_evaluation / "beta_per_sample_comparison.csv", per_sample)
    write_csv(phase_evaluation / "beta_per_layer_comparison.csv", per_layer)
    plot_beta_study_curve(eval_aggregate, "test_mae_nm_mean", phase_evaluation / "nn_vs_positive_pinn_mae.png", "Evaluation: NN vs positive PINN", "test MAE (nm)")
    plot_beta_study_curve(eval_aggregate, "test_corr_mean", phase_evaluation / "nn_vs_positive_pinn_corr.png", "Evaluation: NN vs positive PINN", "mean layer correlation")
    plot_beta_study_curve(eval_aggregate, "test_std_ratio_mean", phase_evaluation / "nn_vs_positive_pinn_std_ratio.png", "Evaluation: NN vs positive PINN", "mean pred/std ratio")
    plot_beta_study_curve(eval_aggregate, "test_spectrum_mse_mean", phase_evaluation / "nn_vs_positive_pinn_spectrum_mse.png", "Evaluation: NN vs positive PINN", "test spectrum MSE")
    plt.figure(figsize=(6.5, 5))
    for beta in evaluation_betas:
        rows = [r for r in evaluation_rows if float(r["beta"]) == float(beta)]
        plt.scatter([safe_float(r, "spectrum_mse") for r in rows], [safe_float(r, "mae_nm") for r in rows], label=f"beta={beta:g}")
    plt.xlabel("test spectrum MSE")
    plt.ylabel("test thickness MAE (nm)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(phase_evaluation / "thickness_vs_spectrum_tradeoff.png", dpi=200)
    plt.close()
    paired = []
    for seed in evaluation_seeds:
        nn = next((r for r in evaluation_rows if int(r["seed"]) == seed and float(r["beta"]) == 0.0), None)
        pn = next((r for r in evaluation_rows if int(r["seed"]) == seed and float(r["beta"]) == float(positive["beta"])), None)
        if nn and pn:
            paired.append({
                "seed": seed,
                "pinn_minus_nn_mae_nm": safe_float(pn, "mae_nm") - safe_float(nn, "mae_nm"),
                "pinn_minus_nn_corr": safe_float(pn, "mean_layer_corr") - safe_float(nn, "mean_layer_corr"),
                "pinn_minus_nn_std_ratio": safe_float(pn, "mean_std_ratio") - safe_float(nn, "mean_std_ratio"),
                "pinn_minus_nn_spectrum_mse": safe_float(pn, "spectrum_mse") - safe_float(nn, "spectrum_mse"),
                "thickness_improved_sample_ratio": float(np.mean([str(r["pinn_improved_thickness"]).lower() == "true" for r in per_sample if int(r["seed"]) == seed])),
                "spectrum_improved_sample_ratio": float(np.mean([str(r["pinn_improved_spectrum"]).lower() == "true" for r in per_sample if int(r["seed"]) == seed])),
                "spectrum_improved_thickness_worsened_ratio": float(np.mean([str(r["spectrum_improved_thickness_worsened"]).lower() == "true" for r in per_sample if int(r["seed"]) == seed])),
            })
    write_csv(phase_evaluation / "beta_paired_comparison.csv", paired)
    write_beta_strength_report(args, aggregate_rows, gradient_rows, decision, eval_aggregate, paired)
    return {"status": "completed", "selected_overall_beta": float(overall["beta"]), "selected_positive_beta": float(positive["beta"])}


def write_beta_strength_report(args, selection_aggregate, gradient_rows, decision, evaluation_aggregate, paired):
    grad_summary = {}
    for beta in sorted({safe_float(row, "target_beta") for row in gradient_rows}):
        values = [safe_float(row, "weighted_gradient_ratio") for row in gradient_rows if safe_float(row, "target_beta") == beta]
        losses = [safe_float(row, "loss_ratio") for row in gradient_rows if safe_float(row, "target_beta") == beta]
        grad_summary[beta] = (float(np.nanmean(values)), float(np.nanmin(values)), float(np.nanmax(values)), float(np.nanmean(losses)))
    lines = [
        "# Stage 13 PINN Beta Strength Study",
        "",
        "Task: one normal-incidence R(lambda), 20 independent 30-70 nm layers, r_plus_wavelength input.",
        "Strict PINN uses the validated differentiable TMM: L = L_thickness + beta * L_spectrum.",
        "Selection uses validation MAE on seeds 42,43,44; evaluation seeds 0,1 are not used for selection.",
        "",
        f"selected_overall_beta: {decision[0]['selected_overall_beta']}",
        f"selected_positive_beta: {decision[0]['selected_positive_beta']}",
        "",
        "## Selection aggregate",
    ]
    for row in selection_aggregate:
        beta = float(row["beta"])
        grad = grad_summary.get(beta)
        suffix = "" if grad is None else f", mean weighted gradient ratio={grad[0]:.4g} (range {grad[1]:.4g}-{grad[2]:.4g}), mean loss ratio={grad[3]:.4g}"
        lines.append(f"- beta={beta:g}: validation MAE={safe_float(row, 'val_mae_nm_mean'):.4f} +/- {safe_float(row, 'val_mae_nm_std'):.4f} nm, validation spectrum MSE={safe_float(row, 'val_spectrum_mse_mean'):.4g}{suffix}")
    lines.extend(["", "## Interpretation", "Loss magnitude and gradient magnitude are reported separately. A smaller weighted loss does not by itself imply a negligible parameter update."])
    Path(args.results_dir, "stage13_beta_strength_report.md").write_text("\n".join(lines), encoding="utf-8")


def beta_strength_dry_run(args):
    beta_schedule_self_test()
    betas = parse_csv(args.beta_values, float)
    selection = parse_csv(args.selection_seeds, int)
    evaluation = parse_csv(args.evaluation_seeds, int)
    print("Stage 13 beta-strength study dry run")
    print("task: 20 layers, Uniform(30,70) nm, single normal-incidence R(lambda), r_plus_wavelength")
    print(f"selection seeds: {selection}; evaluation seeds: {evaluation}")
    print(f"beta candidates: {betas}")
    print(f"selection models: {len(selection) * len(betas)}")
    print(f"evaluation models: {len(evaluation) * 2} (beta=0 plus selected_positive_beta)")
    print("dataset_generated_once=True; spectrum_generation_count<=1 per process")
    print("gradient diagnostic epochs: first active-beta epoch, middle active-beta epoch, final epoch")
    print("strict differentiable TMM for beta>0: True")
    print("identifiability/Jacobian/collision/null-direction: False")
    print("automatic 100-layer run: False")
    print(f"max runtime: {args.beta_study_max_runtime_seconds / 3600:.2f} h")
    print(f"outputs: {Path(args.results_dir) / 'phase_beta_selection'} and {Path(args.results_dir) / 'phase_beta_evaluation'}")


def physics_variant_rank(rows, tie_threshold):
    order = {name: i for i, name in enumerate(PHYSICS_LOSS_VARIANTS)}
    best = min(float(row["validation_mae_mean"]) for row in rows)
    tied = [row for row in rows if float(row["validation_mae_mean"]) <= best + float(tie_threshold)]
    return min(tied, key=lambda row: order[row["variant"]])


def aggregate_physics_variants(rows):
    grouped = {}
    metrics = [
        "validation_mae", "test_mae", "validation_corr", "validation_std_ratio",
        "validation_spectrum_mse", "validation_derivative_mse", "validation_multiscale_mse",
        "calibrated_beta", "weighted_gradient_ratio_initial", "weighted_gradient_ratio_middle",
        "weighted_gradient_ratio_final", "runtime",
    ]
    for row in rows:
        grouped.setdefault(row["variant"], []).append(row)
    output = []
    for variant, values in grouped.items():
        result = {"variant": variant, "num_selection_seeds": len(values)}
        for metric in metrics:
            arr = np.asarray([safe_float(row, metric) for row in values], dtype=float)
            result[f"{metric}_mean"] = float(np.nanmean(arr))
            result[f"{metric}_std"] = float(np.nanstd(arr, ddof=1)) if len(arr) > 1 else 0.0
        result["gradients_finite"] = all(str(row.get("gradients_finite", "")).lower() == "true" for row in values)
        output.append(result)
    return sorted(output, key=lambda row: PHYSICS_LOSS_VARIANTS.index(row["variant"]))


def plot_physics_variant_metric(rows, field, path, title, ylabel):
    ordered = sorted(rows, key=lambda row: PHYSICS_LOSS_VARIANTS.index(row["variant"]))
    x = np.arange(len(ordered))
    y = [safe_float(row, field) for row in ordered]
    err = [safe_float(row, f"{field}_std", 0.0) for row in ordered]
    plt.figure(figsize=(8, 4.8))
    plt.errorbar(x, y, yerr=err, marker="o", capsize=3)
    plt.xticks(x, [row["variant"] for row in ordered])
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def write_physics_loss_study_report(args, selection_aggregate, preflight_rows, evaluation_aggregate=None):
    lines = [
        "# Stage 13 Physics-Loss Study",
        "",
        "Task: one normal-incidence reflection spectrum, 20 independent 30-70 nm layers, r_plus_wavelength input.",
        "All positive variants use the validated differentiable TMM. Reference scales use one fixed training diagnostic batch and are detached.",
        "Quick screening results are not used as a formal multi-seed model selection conclusion.",
        "",
        "## Preflight",
    ]
    for row in preflight_rows:
        lines.append(f"- {row['variant']}: finite={row['loss_finite']}, gradient_finite={row['physics_gradient_finite']}, nonzero={row['physics_gradient_nonzero']}")
    lines.extend(["", "## Selection results"])
    for row in selection_aggregate:
        lines.append(
            f"- {row['variant']}: validation MAE={safe_float(row, 'validation_mae_mean'):.4f} nm, "
            f"spectrum MSE={safe_float(row, 'validation_spectrum_mse_mean'):.4g}, "
            f"calibrated beta={safe_float(row, 'calibrated_beta_mean'):.4g}, "
            f"final weighted gradient ratio={safe_float(row, 'weighted_gradient_ratio_final_mean'):.4g}"
        )
    if evaluation_aggregate:
        lines.extend(["", "## Evaluation"])
        for row in evaluation_aggregate:
            lines.append(f"- {row['variant']}: test MAE={safe_float(row, 'test_mae_mean'):.4f} nm")
    Path(args.results_dir, "physics_loss_quick_report.md" if args.selection_only else "physics_loss_study_report.md").write_text("\n".join(lines), encoding="utf-8")


def run_stage13_physics_loss_study(args):
    if args.total_layers != 20:
        raise ValueError("Physics-loss study is fixed to total_layers=20.")
    if parse_csv(args.input_modes) != ["r_plus_wavelength"]:
        raise ValueError("Physics-loss study requires --input-modes r_plus_wavelength.")
    variants = parse_csv(args.physics_loss_variants)
    invalid = [variant for variant in variants if variant not in PHYSICS_LOSS_VARIANTS]
    if invalid:
        raise ValueError(f"Unsupported physics-loss variants: {invalid}")
    if variants != PHYSICS_LOSS_VARIANTS:
        print(f"Physics-loss study variants: {variants}")
    selection_phase = Path(args.results_dir) / "phase_physics_loss_selection"
    selection_phase.mkdir(parents=True, exist_ok=True)
    physical = generate_or_load_dataset(args, args.total_layers)
    dataset = split_data_for_mode(args, "r_plus_wavelength", cached_physical_data=physical)
    print("Stage 13 physics-loss study: dataset_generated_once=True")
    print(f"spectrum_generation_count={_SPECTRUM_GENERATION_COUNT}")
    print(f"input_mode=r_plus_wavelength, num_channels={dataset['num_channels']}, input_dim={dataset['num_channels'] * args.num_points}")
    preflight_rows = physics_preflight_check(args, dataset, parse_csv(args.selection_seeds, int)[0], variants)
    write_csv(Path(args.results_dir) / "physics_loss_preflight.csv", preflight_rows)
    selection_rows, histories, diagnostics = [], [], []
    seeds = parse_csv(args.selection_seeds, int)
    total = len(seeds) * len(variants)
    completed = 0
    for seed in seeds:
        for variant in variants:
            completed += 1
            print(f"Physics-loss selection {completed}/{total}: variant={variant}, seed={seed}")
            out = selection_phase / f"{variant}_seed_{seed}"
            try:
                summary, history, diag = train_physics_loss_variant(args, dataset, variant, seed, out)
            except Exception as exc:
                write_csv(selection_phase / "physics_loss_failures.csv", [{"variant": variant, "seed": seed, "error": repr(exc), "time": datetime.now().isoformat()}])
                raise RuntimeError(f"Physics-loss run failed: variant={variant}, seed={seed}: {exc}") from exc
            selection_rows.append(summary)
            histories.extend(history)
            diagnostics.extend(diag)
            write_csv(Path(args.results_dir) / "physics_loss_quick_summary.csv" if args.selection_only else selection_phase / "physics_loss_selection_summary.csv", selection_rows)
            write_csv(Path(args.results_dir) / "physics_loss_quick_training_history.csv" if args.selection_only else selection_phase / "physics_loss_training_history.csv", histories)
            write_csv(Path(args.results_dir) / "physics_loss_quick_gradient_diagnostics.csv" if args.selection_only else selection_phase / "physics_loss_gradient_diagnostics.csv", diagnostics)
    aggregate = aggregate_physics_variants(selection_rows)
    chosen = physics_variant_rank(aggregate, args.beta_tie_threshold)
    for row in aggregate:
        row["selected_by_validation"] = row["variant"] == chosen["variant"]
        row["selection_metric"] = "mean validation thickness MAE"
        row["selected_from_test"] = False
    write_csv(selection_phase / "physics_loss_selection_aggregate.csv", aggregate)
    component_rows = [row for row in histories if any(key.startswith("train_raw_") for key in row)]
    write_csv(Path(args.results_dir) / "physics_loss_quick_components.csv" if args.selection_only else selection_phase / "physics_loss_components.csv", component_rows)
    root = Path(args.results_dir)
    prefix = "physics_loss_quick" if args.selection_only else "physics_loss_selection"
    plot_physics_variant_metric(aggregate, "validation_mae_mean", root / f"{prefix}_mae.png", "Stage 13 physics-loss validation MAE", "validation MAE (nm)")
    plt.figure(figsize=(8, 4.8))
    ordered = sorted(aggregate, key=lambda row: PHYSICS_LOSS_VARIANTS.index(row["variant"]))
    x = np.arange(len(ordered))
    plt.plot(x, [safe_float(row, "validation_spectrum_mse_mean") for row in ordered], marker="o", label="spectrum MSE")
    plt.plot(x, [safe_float(row, "validation_derivative_mse_mean") for row in ordered], marker="s", label="derivative MSE")
    plt.plot(x, [safe_float(row, "validation_multiscale_mse_mean") for row in ordered], marker="^", label="multiscale MSE")
    plt.xticks(x, [row["variant"] for row in ordered])
    plt.ylabel("validation spectrum metric")
    plt.title("Stage 13 physics-loss spectrum metrics")
    plt.legend()
    plt.tight_layout()
    plt.savefig(root / f"{prefix}_spectrum_metrics.png", dpi=200)
    plt.close()
    plot_physics_variant_metric(aggregate, "weighted_gradient_ratio_final_mean", root / f"{prefix}_gradient_ratio.png", "Stage 13 physics-loss gradient ratio", "final weighted gradient ratio")
    evaluation_aggregate = None
    if not args.selection_only:
        evaluation_phase = Path(args.results_dir) / "phase_physics_loss_evaluation"
        evaluation_phase.mkdir(parents=True, exist_ok=True)
        advanced_rows = [row for row in aggregate if row["variant"] in {"mse_d1", "multiscale", "combined"}]
        best_advanced = physics_variant_rank(advanced_rows, args.beta_tie_threshold)["variant"]
        # Full evaluation always includes the required NN, MSE and best advanced
        # losses, even if the selection winner is NN or MSE.
        eval_variants = ["nn", "mse", best_advanced]
        eval_rows = []
        for seed in parse_csv(args.evaluation_seeds, int):
            for variant in eval_variants:
                summary, _, _ = train_physics_loss_variant(args, dataset, variant, seed, evaluation_phase / f"{variant}_seed_{seed}")
                eval_rows.append(summary)
                write_csv(evaluation_phase / "physics_loss_evaluation_summary.csv", eval_rows)
        evaluation_aggregate = aggregate_physics_variants(eval_rows)
        write_csv(evaluation_phase / "physics_loss_evaluation_aggregate.csv", evaluation_aggregate)
    write_physics_loss_study_report(args, aggregate, preflight_rows, evaluation_aggregate)
    print(f"Physics-loss study complete. selection_best_variant={chosen['variant']}")
    return {"selected_variant": chosen["variant"], "selection_only": bool(args.selection_only), "aggregate": aggregate}


def physics_loss_study_dry_run(args):
    variants = parse_csv(args.physics_loss_variants)
    selection = parse_csv(args.selection_seeds, int)
    evaluation = parse_csv(args.evaluation_seeds, int)
    print("Stage 13 physics-loss study dry run")
    print("task: 20 layers, Uniform(30,70) nm, single normal-incidence R(lambda), r_plus_wavelength")
    print(f"variants: {variants}")
    print(f"selection seeds: {selection}; evaluation seeds: {evaluation}")
    print(f"selection models: {len(variants) * len(selection)}")
    print(f"evaluation models: {0 if args.selection_only else len(evaluation) * 3}")
    print("dataset_generated_once=True; spectrum_generation_count<=1 per process")
    print("preflight: finite losses, nonzero physics gradients, same-length smoothing, derivative length, finite calibrated beta")
    print(f"target weighted gradient ratio: {args.physics_gradient_target}")
    print("Jacobian/collision/null-direction/100-layer: False")
    print(f"outputs: {args.results_dir}")


def parse_thickness_ranges(text):
    ranges = []
    for item in parse_csv(text):
        try:
            low, high = [float(value) for value in item.split(":")]
        except ValueError as exc:
            raise ValueError(f"Invalid thickness range {item!r}; use min:max, e.g. 30:70.") from exc
        if not high > low:
            raise ValueError(f"Thickness range requires max > min: {item!r}")
        ranges.append((low, high))
    return ranges


def range_args(args, thickness_min, thickness_max, num_points):
    copied = argparse.Namespace(**vars(args))
    copied.thickness_min = float(thickness_min)
    copied.thickness_max = float(thickness_max)
    copied.num_points = int(num_points)
    return copied


def count_local_extrema(values):
    slope = np.diff(values)
    signs = np.sign(slope)
    signs[signs == 0] = 1
    return int(np.sum(np.diff(signs) != 0))


def run_spectral_sampling_check(args, phase):
    """Check whether 256/512-point spectra represent 50-500 nm oscillations."""
    device = torch.device(args.device)
    rng = np.random.default_rng(args.dataset_seed + 500500)
    quantiles = rng.uniform(0.0, 1.0, size=(100, args.total_layers)).astype(np.float32)
    thickness = 50.0 + quantiles * 450.0
    spectra = {}
    wavelengths = {}
    for points in (2048, 512, 256):
        sub_args = range_args(args, 50.0, 500.0, points)
        wavelength, n_list, _, _ = material_profiles(sub_args, args.total_layers, device)
        with torch.no_grad():
            spectra[points] = reflectance_normal_incidence_torch(
                wavelength, torch.from_numpy(thickness).to(device), torch.stack(n_list, dim=0)
            ).cpu().numpy().astype(np.float64)
        wavelengths[points] = wavelength.cpu().numpy()
    rows = []
    reconstructions = {}
    for points in (256, 512):
        reconstructed = np.stack([np.interp(wavelengths[2048], wavelengths[points], spectra[points][i]) for i in range(len(thickness))])
        reconstructions[points] = reconstructed
        for index in range(len(thickness)):
            error = reconstructed[index] - spectra[2048][index]
            ref_extrema = count_local_extrema(spectra[2048][index])
            low_extrema = count_local_extrema(spectra[points][index])
            rows.append({
                "sample_index": index, "resolution": points,
                "reconstruction_rmse": float(np.sqrt(np.mean(error**2))),
                "max_abs_error": float(np.max(np.abs(error))),
                "derivative_rmse": float(np.sqrt(np.mean((np.diff(reconstructed[index]) - np.diff(spectra[2048][index])) ** 2))),
                "reference_local_extrema": ref_extrema, "resolution_local_extrema": low_extrema,
                "extrema_retention_ratio": float(min(ref_extrema, low_extrema) / max(ref_extrema, 1)),
                "rmse_may_be_insufficient": bool(np.sqrt(np.mean(error**2)) > 1e-3),
                "max_error_may_be_insufficient": bool(np.max(np.abs(error)) > 0.02),
            })
    write_csv(phase / "spectral_sampling_check.csv", rows)
    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    for axis, index in zip(axes, [0, 1, 2]):
        axis.plot(wavelengths[2048], spectra[2048][index], label="2048-point reference", linewidth=1.2)
        axis.plot(wavelengths[2048], reconstructions[512][index], "--", label="512 interpolated", linewidth=1.0)
        axis.plot(wavelengths[2048], reconstructions[256][index], ":", label="256 interpolated", linewidth=1.0)
        axis.set_ylabel("R")
    axes[0].legend(ncol=3, fontsize=8)
    axes[-1].set_xlabel("wavelength (nm)")
    fig.tight_layout()
    fig.savefig(phase / "spectral_sampling_examples.png", dpi=200)
    plt.close(fig)
    plt.figure(figsize=(7, 4.5))
    for points in (256, 512):
        values = [float(row["reconstruction_rmse"]) for row in rows if int(row["resolution"]) == points]
        plt.hist(values, bins=25, alpha=0.6, label=f"{points}-point")
    plt.xlabel("interpolation RMSE against 2048-point TMM")
    plt.ylabel("count")
    plt.legend()
    plt.tight_layout()
    plt.savefig(phase / "spectral_sampling_error_distribution.png", dpi=200)
    plt.close()
    return rows


def range_result_row(args, summary, run_dir, low, high, num_points):
    values = np.load(Path(run_dir) / "predictions.npz")
    absolute_error = np.abs(values["y_pred"] - values["y_true"])
    width = float(high - low)
    actual_midpoint = float(summary["actual_midpoint_mae_nm"])
    return {
        **summary,
        "thickness_min": low, "thickness_max": high, "thickness_range_nm": width,
        "midpoint_nm": 0.5 * (low + high), "theoretical_midpoint_mae_nm": width / 4.0,
        "actual_midpoint_mae_nm": actual_midpoint, "num_points": num_points,
        "normalized_mae_by_range": safe_float(summary, "test_mae_nm") / width,
        "mae_relative_to_midpoint_baseline": safe_float(summary, "test_mae_nm") / actual_midpoint,
        "improvement_over_midpoint_percent": 100.0 * (1.0 - safe_float(summary, "test_mae_nm") / actual_midpoint),
        "error_le_1nm_ratio": float(np.mean(absolute_error <= 1.0)),
        "error_le_5nm_ratio": float(np.mean(absolute_error <= 5.0)),
        "error_le_10nm_ratio": float(np.mean(absolute_error <= 10.0)),
        "error_le_5pct_range_ratio": float(np.mean(absolute_error <= 0.05 * width)),
        "error_le_10pct_range_ratio": float(np.mean(absolute_error <= 0.10 * width)),
        "spectrum_mse": safe_float(summary, "test_spectrum_mse"),
        "derivative_mse": safe_float(summary, "test_derivative_mse"),
        "multiscale_mse": safe_float(summary, "test_multiscale_mse"),
    }


def plot_range_study(rows, phase):
    base_rows = [row for row in rows if int(row["num_points"]) == 256]
    range_labels = [f"{int(float(row['thickness_min']))}-{int(float(row['thickness_max']))}" for row in base_rows if row["variant"] == "nn"]
    metrics = [
        ("test_mae_nm", "range_scaling_mae_nm.png", "test MAE (nm)"),
        ("normalized_mae_by_range", "range_scaling_normalized_mae.png", "MAE / thickness range"),
        ("improvement_over_midpoint_percent", "range_scaling_baseline_improvement.png", "improvement over midpoint (%)"),
        ("mean_layer_corr", "range_scaling_corr.png", "mean layer correlation"),
        ("mean_std_ratio", "range_scaling_std_ratio.png", "mean pred/std ratio"),
        ("spectrum_mse", "range_scaling_spectrum_mse.png", "test spectrum MSE"),
    ]
    for metric, filename, ylabel in metrics:
        plt.figure(figsize=(8, 4.8))
        for variant in ["nn", "multiscale"]:
            subset = sorted([row for row in base_rows if row["variant"] == variant], key=lambda row: float(row["thickness_max"]) - float(row["thickness_min"]))
            plt.plot(range(len(subset)), [safe_float(row, metric) for row in subset], marker="o", label=variant)
        plt.xticks(range(len(range_labels)), range_labels)
        plt.xlabel("thickness range (nm)")
        plt.ylabel(ylabel)
        plt.title("Stage 13 single-spectrum range scaling, 256 points")
        plt.legend()
        plt.tight_layout()
        plt.savefig(phase / filename, dpi=200)
        plt.close()
    resolution_rows = [row for row in rows if float(row["thickness_min"]) == 50.0 and float(row["thickness_max"]) == 500.0]
    plt.figure(figsize=(7, 4.5))
    for variant in ["nn", "multiscale"]:
        subset = sorted([row for row in resolution_rows if row["variant"] == variant], key=lambda row: int(row["num_points"]))
        plt.plot([int(row["num_points"]) for row in subset], [safe_float(row, "test_mae_nm") for row in subset], marker="o", label=variant)
    plt.xlabel("spectral points")
    plt.ylabel("test MAE (nm)")
    plt.title("50-500 nm range: 256 vs 512 points")
    plt.legend()
    plt.tight_layout()
    plt.savefig(phase / "resolution_256_vs_512.png", dpi=200)
    plt.close()


def write_range_study_report(args, rows, sampling_rows):
    lines = [
        "# Stage 13 Range-Scaling Quick Study",
        "",
        "This quick study compares absolute MAE, range-normalized MAE, and midpoint-baseline improvement separately.",
        "It does not interpret a larger absolute MAE alone as evidence of a harder inversion problem.",
        "The 50-500 nm sampling check evaluates spectral discretization only; it does not select a model.",
        "",
        "## Results",
    ]
    for row in rows:
        lines.append(
            f"- {row['thickness_min']}-{row['thickness_max']} nm, {row['num_points']} points, {row['variant']}: "
            f"test MAE={safe_float(row, 'test_mae_nm'):.4f} nm, normalized={safe_float(row, 'normalized_mae_by_range'):.4f}, "
            f"midpoint improvement={safe_float(row, 'improvement_over_midpoint_percent'):.2f}%"
        )
    lines.extend(["", "## Sampling check"])
    for points in (256, 512):
        subset = [row for row in sampling_rows if int(row["resolution"]) == points]
        lines.append(
            f"- {points} points: mean interpolation RMSE={np.mean([float(row['reconstruction_rmse']) for row in subset]):.4g}, "
            f"mean extrema retention={np.mean([float(row['extrema_retention_ratio']) for row in subset]):.2%}"
        )
    Path(args.results_dir, "stage13_range_scaling_quick_report.md").write_text("\n".join(lines), encoding="utf-8")


def run_stage13_range_scaling_study(args):
    if args.total_layers != 20:
        raise ValueError("Range-scaling study is fixed to total_layers=20.")
    if parse_csv(args.input_modes) != ["r_plus_wavelength"]:
        raise ValueError("Range-scaling study requires --input-modes r_plus_wavelength.")
    ranges = parse_thickness_ranges(args.thickness_ranges)
    variants = parse_csv(args.range_study_variants)
    if variants != ["nn", "multiscale"]:
        raise ValueError("Range-scaling quick study requires --range-study-variants nn,multiscale.")
    resolutions = parse_csv(args.spectral_resolutions, int)
    if 256 not in resolutions or 512 not in resolutions:
        raise ValueError("Range-scaling study requires --spectral-resolutions to include 256 and 512.")
    phase = Path(args.results_dir) / "phase_range_scaling"
    phase.mkdir(parents=True, exist_ok=True)
    sampling_rows = run_spectral_sampling_check(args, phase)
    tasks = [(low, high, 256) for low, high in ranges]
    if (50.0, 500.0) in ranges:
        tasks.append((50.0, 500.0, 512))
    all_rows, paired_rows = [], []
    total_models = len(tasks) * len(variants) * len(parse_csv(args.selection_seeds, int))
    completed = 0
    for low, high, points in tasks:
        sub_args = range_args(args, low, high, points)
        physical = generate_or_load_dataset(sub_args, sub_args.total_layers)
        dataset = split_data_for_mode(sub_args, "r_plus_wavelength", cached_physical_data=physical)
        print(f"range={low:g}-{high:g} nm, points={points}, dataset_generated_once=True, spectrum_generation_count={_SPECTRUM_GENERATION_COUNT}")
        per_range = {}
        for seed in parse_csv(args.selection_seeds, int):
            for variant in variants:
                completed += 1
                run_dir = phase / f"range_{token(low)}_{token(high)}_points_{points}" / f"{variant}_seed_{seed}"
                print(f"Range scaling {completed}/{total_models}: range={low:g}-{high:g}, points={points}, variant={variant}, seed={seed}")
                summary, _, _ = train_physics_loss_variant(sub_args, dataset, variant, seed, run_dir)
                row = range_result_row(sub_args, summary, run_dir, low, high, points)
                all_rows.append(row)
                per_range[(seed, variant)] = row
                write_csv(phase / "range_scaling_quick_summary.csv", all_rows)
            nn = per_range[(seed, "nn")]
            ms = per_range[(seed, "multiscale")]
            paired_rows.append({
                "thickness_min": low, "thickness_max": high, "num_points": points, "seed": seed,
                "multiscale_minus_nn_mae_nm": safe_float(ms, "test_mae_nm") - safe_float(nn, "test_mae_nm"),
                "multiscale_minus_nn_spectrum_mse": safe_float(ms, "spectrum_mse") - safe_float(nn, "spectrum_mse"),
                "multiscale_minus_nn_normalized_mae": safe_float(ms, "normalized_mae_by_range") - safe_float(nn, "normalized_mae_by_range"),
            })
    write_csv(phase / "range_scaling_quick_paired.csv", paired_rows)
    plot_range_study(all_rows, phase)
    write_range_study_report(args, all_rows, sampling_rows)
    print(f"Range-scaling quick study complete: models={completed}, spectrum_generation_count={_SPECTRUM_GENERATION_COUNT}")
    return all_rows


def range_scaling_dry_run(args):
    ranges = parse_thickness_ranges(args.thickness_ranges)
    variants = parse_csv(args.range_study_variants)
    tasks_256 = len(ranges) * len(variants) * len(parse_csv(args.selection_seeds, int))
    tasks_512 = len(variants) * len(parse_csv(args.selection_seeds, int)) if (50.0, 500.0) in ranges else 0
    print("Stage 13 range-scaling study dry run")
    print(f"thickness ranges: {ranges}")
    print(f"spectral resolutions: {parse_csv(args.spectral_resolutions, int)}")
    print(f"256-point models: {tasks_256}; 50-500 nm 512-point models: {tasks_512}; total={tasks_256 + tasks_512}")
    print("selection-only=True: no evaluation seeds and no complete multi-seed experiment")
    print("Jacobian/collision/null-direction/noise/40+ layers/ensemble/refinement: False")
    print("spectral sampling check: 100 x 50-500 nm samples at 2048/512/256 points")
    print(f"output dir: {args.results_dir}")


def dry_run(args):
    beta_schedule_self_test()
    modes = parse_csv(args.input_modes)
    counts = {"r_only": 1, "r_plus_wavelength": 2, "r_plus_dispersion": 7, "r_plus_wavelength_dispersion": 8}
    phase_a = len(modes) * len(parse_csv(args.selection_seeds))
    phase_b = 2 * len(parse_csv(args.beta_values)) * len(parse_csv(args.selection_seeds))
    phase_b_new = phase_b - 2 * len(parse_csv(args.selection_seeds))
    phase_c = 2 * 2 * len(parse_csv(args.evaluation_seeds))
    print("Stage 13 dry run")
    print(f"task: Air/(SiO2/TiO2)^10/Si, total_layers={args.total_layers}, R(lambda) only, 400-900 nm, {args.num_points} points")
    for m in modes:
        print(f"input mode: {m}, channels={counts[m]}, tensor=[batch,{counts[m]},{args.num_points}]")
    print(f"selection seeds: {args.selection_seeds}")
    print(f"evaluation seeds: {args.evaluation_seeds}")
    print(f"Phase A models: {phase_a}")
    print(f"Phase B models: {phase_b} total, expected new after beta=0 reuse: {phase_b_new}")
    print(f"Phase C models: {phase_c}")
    print(f"Total expected trained models after reuse: {phase_a + phase_b_new + phase_c}")
    print(f"beta candidates: {args.beta_values}")
    print("PINN uses real differentiable TMM: True")
    print("TMM validation: 100 forward stacks, 10 samples x 5 layers x 2 finite-difference steps")
    print(f"identifiability samples: {args.identifiability_samples}")
    print("auto-run 100 layers: False")
    print(f"output dir: {args.results_dir}")


def main():
    p = argparse.ArgumentParser(description="Stage 13 single-spectrum strict PINN.")
    p.add_argument("--run-stage13-single-spectrum", action="store_true")
    p.add_argument("--run-stage13-input-screening", action="store_true")
    p.add_argument("--run-stage13-pinn-selection", action="store_true")
    p.add_argument("--run-stage13-final-evaluation", action="store_true")
    p.add_argument("--run-stage13-identifiability", action="store_true")
    p.add_argument("--run-stage13-layer-scaling", action="store_true")
    p.add_argument("--run-stage13-beta-strength-study", action="store_true")
    p.add_argument("--run-stage13-physics-loss-study", action="store_true")
    p.add_argument("--run-stage13-range-scaling-study", action="store_true")
    p.add_argument("--pinn-sanity-check", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--results-dir", default="results/stage13_single_spectrum_pinn_20layers_30_70")
    p.add_argument("--material-dir", default="materials")
    p.add_argument("--total-layers", type=int, default=20)
    p.add_argument("--num-samples", type=int, default=100000)
    p.add_argument("--num-points", type=int, default=512)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--dataset-seed", type=int, default=1313)
    p.add_argument("--thickness-min", type=float, default=30.0)
    p.add_argument("--thickness-max", type=float, default=70.0)
    p.add_argument("--wavelength-min", type=float, default=400.0)
    p.add_argument("--wavelength-max", type=float, default=900.0)
    p.add_argument("--train-ratio", type=float, default=0.70)
    p.add_argument("--validation-ratio", type=float, default=0.15)
    p.add_argument("--input-modes", default="r_only,r_plus_wavelength,r_plus_dispersion,r_plus_wavelength_dispersion")
    p.add_argument("--selection-seeds", default="42,43,44")
    p.add_argument("--evaluation-seeds", default="0,1,2")
    p.add_argument("--beta-values", default="0,1e-5,3e-5,1e-4,3e-4,1e-3")
    p.add_argument("--pinn-warmup-epochs", type=int, default=5)
    p.add_argument("--pinn-ramp-epochs", type=int, default=5)
    p.add_argument("--physics-loss-variants", default="nn,mse,mse_d1,multiscale,combined")
    p.add_argument("--physics-gradient-target", type=float, default=0.03)
    p.add_argument("--selection-only", action="store_true")
    p.add_argument("--thickness-ranges", default="30:70,50:150,50:300,50:500")
    p.add_argument("--spectral-resolutions", default="256,512")
    p.add_argument("--range-study-variants", default="nn,multiscale")
    p.add_argument("--beta-tie-threshold", type=float, default=0.05)
    p.add_argument("--beta-study-max-runtime-seconds", type=float, default=7200.0)
    p.add_argument("--identifiability-samples", type=int, default=200)
    p.add_argument("--collision-pca-components", type=int, default=64)
    p.add_argument("--collision-neighbors", type=int, default=20)
    p.add_argument("--layer-scaling-values", default="20,40,60,100")
    p.add_argument("--sim-batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if args.dry_run:
        if args.run_stage13_beta_strength_study:
            beta_strength_dry_run(args)
        elif args.run_stage13_physics_loss_study:
            physics_loss_study_dry_run(args)
        elif args.run_stage13_range_scaling_study:
            range_scaling_dry_run(args)
        else:
            dry_run(args)
        return
    Path(args.results_dir).mkdir(parents=True, exist_ok=True)
    if args.pinn_sanity_check:
        run_pinn_sanity_check(args)
    elif args.run_stage13_beta_strength_study:
        run_stage13_beta_strength_study(args)
    elif args.run_stage13_physics_loss_study:
        run_stage13_physics_loss_study(args)
    elif args.run_stage13_range_scaling_study:
        run_stage13_range_scaling_study(args)
    elif args.run_stage13_single_spectrum:
        run_single_spectrum(args)
    elif args.run_stage13_input_screening:
        phase0_tmm_validation(args)
        phase_a_input_screening(args)
    elif args.run_stage13_pinn_selection:
        selected = [r["input_mode"] for r in read_csv(Path(args.results_dir) / "phase_a_input_screening" / "input_screening_ranking.csv") if str(r.get("selected_for_phase_b", "")).lower() == "true"]
        phase_b_pinn_selection(args, selected)
    elif args.run_stage13_final_evaluation:
        decisions = read_csv(Path(args.results_dir) / "phase_b_pinn_selection" / "pinn_beta_selection_decision.csv")
        phase_c_final_evaluation(args, {d["input_mode"]: float(d["selected_beta"]) for d in decisions})
    elif args.run_stage13_identifiability:
        agg = read_csv(Path(args.results_dir) / "phase_c_final_evaluation" / "nn_pinn_aggregate.csv")
        phase_e_identifiability(args, min(agg, key=lambda r: float(r["mae_nm_mean"])))
    else:
        p.error("Select a Stage 13 run mode or --dry-run.")


if __name__ == "__main__":
    main()
