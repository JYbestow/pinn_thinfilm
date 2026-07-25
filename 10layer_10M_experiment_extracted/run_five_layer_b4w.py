"""可独立迁移的 5 层 SiO2/TiO2 膜厚反演实验。

把整个 ``five_layer_40_160_portable`` 文件夹复制到另一台电脑后，直接运行：

    python run_five_layer_b4w.py --device cuda --train-size 50000

本脚本不会导入原项目的 ``src``、缓存或历史 checkpoint。它自己完成：

1. 从本文件夹 ``materials/`` 读取光学常数；
2. 用正常入射相干 TMM 生成并冻结 5 层数据；
3. 训练 5 层版 B4-W 网络；
4. 用独立 test 和 external clean 数据评估；
5. 写入 checkpoint、日志、指标、图和中文报告。

物理任务固定为：Air / SiO2 / TiO2 / SiO2 / TiO2 / SiO2 / Si。
五个厚度相互独立，均匀采样于 [40, 160) nm；输入为 400--900 nm 的 2048 点
反射率和归一化波长双通道。训练只有归一化厚度 MSE，不含 TMM 物理损失。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import shutil
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.interpolate import CubicSpline
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from b4w_model import (
    INPUT_POINTS,
    THICKNESS_MIN_NM,
    THICKNESS_SPAN_NM,
    FiveLayerB4W,
    FiveLayerB4WGatedFPN,
    FiveLayerB4WGatedFPNPerLayer,
    count_trainable_parameters,
)


# =============================================================================
# 1. 固定的实验协议
# =============================================================================

PACKAGE_ROOT = Path(__file__).resolve().parent
MATERIAL_DIR = PACKAGE_ROOT / "materials"
CODE_VERSION = "five-layer-b4w-portable-v1"

# 模型身份只写入训练结果和 checkpoint；绝不写入数据缓存协议。
# 因此 B4-W 与 B6 可以严格复用同一份冻结光谱、标签和切分。
MODEL_BUILDERS = {
    "b4w": FiveLayerB4W,
    "b6_gated_fpn": FiveLayerB4WGatedFPN,
    "b7_per_layer": FiveLayerB4WGatedFPNPerLayer,
}
MODEL_LABELS = {
    "b4w": "B4-W 多尺度池化 CNN",
    "b6_gated_fpn": "B6 零初始化门控 FPN CNN",
    "b7_per_layer": "B7 逐层条件残差解码器",
}
MODEL_DESCRIPTIONS = {
    "b4w": "四级独立投影后进行多尺度池化的 B4-W 基线。",
    "b6_gated_fpn": "在 B4-W 四级投影后加入三个受限、零初始化的自顶向下融合门；"
    "零门时输出严格退化为 B4-W。",
    "b7_per_layer": "B6 基础 + 5 个轻量逐层条件残差校正头；"
    "校正头最终层全零初始化，缩放因子 0.1，"
    "初始输出严格等价于 B6。",
}

LAYERS = 5
WAVELENGTH_MIN_NM = 400.0
WAVELENGTH_MAX_NM = 900.0
WAVELENGTH_POINTS = INPUT_POINTS
THICKNESS_MAX_NM = THICKNESS_MIN_NM + THICKNESS_SPAN_NM

# 5 层不是“截取 20 层中的前五层数据”，而是一个独立的物理结构。层顺序固定，
# 网络只预测这五个厚度；空气和硅衬底都是已知材料，不是输出参数。
LAYER_MATERIALS = ("SiO2", "TiO2", "SiO2", "TiO2", "SiO2")
MATERIAL_FILES = {
    "SiO2": "SiO2.txt",
    "TiO2": "TiO2-Rutile.txt",
    "Si": "Si.txt",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row)) if rows else ["status"]
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def torch_save(value: Any, path: Path) -> None:
    """通过打开文件句柄保存，兼容 Windows Unicode 路径。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        torch.save(value, handle)


def torch_load(path: Path, device: torch.device) -> Any:
    with path.open("rb") as handle:
        return torch.load(handle, map_location=device, weights_only=False)


class RunLogger:
    """同时写终端和 portable 结果目录中的 stdout.log。"""

    def __init__(self, root: Path) -> None:
        self.path = root / "stdout.log"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, message: str) -> None:
        line = f"[{utc_now()}] {message}"
        try:
            print(line, flush=True)
        except OSError:
            # Windows 控制台/管道缓冲区满时会抛 Errno 22，不影响文件日志
            pass
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()  # 确保即时写入，避免崩溃时丢失日志


class Heartbeat:
    """每 60 秒写一次状态；避免 Windows 长训练看起来像卡住。"""

    def __init__(self, root: Path, interval_seconds: float = 60.0) -> None:
        self.root = root
        self.interval_seconds = interval_seconds
        self.last_written = 0.0

    def update(self, *, force: bool = False, status: str = "running", **state: Any) -> None:
        now = time.monotonic()
        if not force and now - self.last_written < self.interval_seconds:
            return
        payload = {"time_utc": utc_now(), "status": status, **state}
        write_json(self.root / "heartbeat.json", payload)
        write_json(self.root / "run_state.json", payload)
        self.last_written = now


def append_failure(root: Path, phase: str, error: BaseException) -> None:
    record = {
        "time_utc": utc_now(),
        "phase": phase,
        "error": repr(error),
        "traceback": traceback.format_exc(),
    }
    with (root / "failure_log.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    with (root / "stderr.log").open("a", encoding="utf-8") as handle:
        handle.write(record["traceback"] + "\n")


def set_seed(seed: int) -> None:
    """固定训练随机性；不强制极慢的 deterministic CUDA fallback。"""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def resolve_device(requested: str) -> torch.device:
    if requested.lower().startswith("cuda") and not torch.cuda.is_available():
        print("CUDA 不可用，自动改为 CPU。", flush=True)
        return torch.device("cpu")
    return torch.device(requested)


# =============================================================================
# 2. 自包含材料读取与 TMM
# =============================================================================

def load_nk_table(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """读取本包材料文件：波长(nm)、n、正 extinction coefficient k。"""

    if not path.is_file():
        raise FileNotFoundError(f"缺少材料文件：{path}")
    table = np.genfromtxt(path, skip_header=1)
    if table.ndim == 1:
        table = table.reshape(1, -1)
    table = table[~np.isnan(table).any(axis=1)]
    if table.shape[1] < 3:
        raise ValueError(f"材料文件格式错误：{path}，需要 wavelength/n/k 三列。")
    wavelength, n, k = (table[:, index].astype(np.float64) for index in range(3))
    order = np.argsort(wavelength)
    wavelength, n, k = wavelength[order], n[order], k[order]
    wavelength, unique_index = np.unique(wavelength, return_index=True)
    return wavelength, n[unique_index], k[unique_index]


def interpolate_complex_index(path: Path, target_wavelength_nm: np.ndarray) -> np.ndarray:
    """以三次样条插值材料色散，并显式采用 n - i k 的 TMM 符号约定。

    当前特征矩阵写法配合 ``n - i k`` 表示正吸收；若误写为 ``n + i k``，会造成
    非物理放大。这里不允许超出材料表范围外推，以免不同电脑上悄悄得到不同数据。
    """

    source_wavelength, source_n, source_k = load_nk_table(path)
    if target_wavelength_nm.min() < source_wavelength.min() or target_wavelength_nm.max() > source_wavelength.max():
        raise ValueError(
            f"{path.name} 只覆盖 {source_wavelength.min():.1f}--{source_wavelength.max():.1f} nm，"
            f"无法安全插值到 {target_wavelength_nm.min():.1f}--{target_wavelength_nm.max():.1f} nm。"
        )
    n = CubicSpline(source_wavelength, source_n)(target_wavelength_nm)
    k = CubicSpline(source_wavelength, source_k)(target_wavelength_nm)
    # 插值在材料边缘偶尔会给出极小负 k；物理上正吸收要求 k >= 0。
    k = np.clip(k, 0.0, None)
    return (n - 1j * k).astype(np.complex64)


def material_manifest() -> dict[str, Any]:
    """记录本次运行使用的材料文件哈希，防止复制后被悄悄替换。"""

    manifest: dict[str, Any] = {
        "interpolation": "CubicSpline separately on n(lambda) and k(lambda)",
        "complex_index_convention": "n - i*k for positive tabulated extinction coefficient k",
        "files": {},
    }
    for material, filename in MATERIAL_FILES.items():
        path = MATERIAL_DIR / filename
        manifest["files"][material] = {
            "path": str(path.name),
            "sha256": sha256_file(path),
        }
    return manifest


def build_n_profiles(wavelength_nm: np.ndarray, device: torch.device) -> Tensor:
    """构造 Air / 五层交替 SiO2/TiO2 / Si 的 [7, 2048] 复折射率张量。"""

    profiles = [np.ones_like(wavelength_nm, dtype=np.complex64)]
    profiles.extend(
        interpolate_complex_index(MATERIAL_DIR / MATERIAL_FILES[material], wavelength_nm)
        for material in LAYER_MATERIALS
    )
    profiles.append(interpolate_complex_index(MATERIAL_DIR / MATERIAL_FILES["Si"], wavelength_nm))
    return torch.from_numpy(np.stack(profiles)).to(device=device, dtype=torch.complex64)


def reflectance_tmm(wavelength_nm: Tensor, thickness_nm: Tensor, n_profiles: Tensor) -> Tensor:
    """向量化正常入射相干 TMM，返回 [batch, wavelength_points] 反射率。

    这是数据生成与最终 spectrum MSE 使用的同一前向物理模型；训练过程本身不把
    TMM 放进损失，因而仍是纯监督 B4-W 对照。
    """

    if thickness_nm.ndim != 2 or thickness_nm.shape[1] != LAYERS:
        raise ValueError(f"TMM 需要 [batch, {LAYERS}] 厚度，得到 {tuple(thickness_nm.shape)}")
    if n_profiles.shape != (LAYERS + 2, wavelength_nm.numel()):
        raise ValueError("n_profiles 的层数或波长数与固定 5 层任务不一致。")

    device = thickness_nm.device
    wavelength = wavelength_nm.to(device=device, dtype=torch.float32).view(1, -1)
    profiles = n_profiles.to(device=device, dtype=torch.complex64)
    batch, points = thickness_nm.shape[0], wavelength.shape[1]
    one = torch.ones((batch, points), dtype=torch.complex64, device=device)
    zero = torch.zeros((batch, points), dtype=torch.complex64, device=device)
    m11, m12, m21, m22 = one, zero, zero, one
    wavelength_complex = wavelength.to(torch.complex64)

    for layer in range(LAYERS):
        index = profiles[layer + 1].view(1, -1)
        thickness = thickness_nm[:, layer].view(-1, 1).to(torch.complex64)
        phase = 2.0 * torch.pi * index * thickness / wavelength_complex
        cosine, sine = torch.cos(phase), torch.sin(phase)
        a11, a12 = cosine, 1j * sine / index
        a21, a22 = 1j * index * sine, cosine
        m11, m12, m21, m22 = (
            m11 * a11 + m12 * a21,
            m11 * a12 + m12 * a22,
            m21 * a11 + m22 * a21,
            m21 * a12 + m22 * a22,
        )

    incident = profiles[0].view(1, -1)
    substrate = profiles[-1].view(1, -1)
    numerator = incident * m11 + incident * substrate * m12 - m21 - substrate * m22
    denominator = incident * m11 + incident * substrate * m12 + m21 + substrate * m22
    r = numerator / denominator
    reflectance = torch.abs(r).square()
    return torch.nan_to_num(reflectance, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)


def reflectance_tmm_numpy(wavelength_nm: np.ndarray, thickness_nm: np.ndarray, n_profiles: np.ndarray) -> np.ndarray:
    """独立 NumPy complex128 TMM，仅用于小型 smoke 一致性审计。"""

    wavelength = np.asarray(wavelength_nm, dtype=np.float64)[None, :]
    thickness = np.asarray(thickness_nm, dtype=np.float64)
    profiles = np.asarray(n_profiles, dtype=np.complex128)
    batch, points = thickness.shape[0], wavelength.shape[1]
    m11 = np.ones((batch, points), dtype=np.complex128)
    m12 = np.zeros((batch, points), dtype=np.complex128)
    m21 = np.zeros((batch, points), dtype=np.complex128)
    m22 = np.ones((batch, points), dtype=np.complex128)
    for layer in range(LAYERS):
        index = profiles[layer + 1][None, :]
        phase = 2.0 * np.pi * index * thickness[:, layer, None] / wavelength
        cosine, sine = np.cos(phase), np.sin(phase)
        a11, a12 = cosine, 1j * sine / index
        a21, a22 = 1j * index * sine, cosine
        m11, m12, m21, m22 = (
            m11 * a11 + m12 * a21,
            m11 * a12 + m12 * a22,
            m21 * a11 + m22 * a21,
            m21 * a12 + m22 * a22,
        )
    incident, substrate = profiles[0][None, :], profiles[-1][None, :]
    r = (incident * m11 + incident * substrate * m12 - m21 - substrate * m22) / (
        incident * m11 + incident * substrate * m12 + m21 + substrate * m22
    )
    return np.nan_to_num(np.abs(r) ** 2, nan=0.0, posinf=1.0, neginf=0.0).clip(0.0, 1.0)


# =============================================================================
# 3. 冻结数据缓存：一次生成，10k / 25k / 50k 使用嵌套训练子集
# =============================================================================

@dataclass(frozen=True)
class DataSpec:
    train_count: int
    validation_count: int
    test_count: int
    external_count: int
    seed: int
    generation_batch: int


def cache_paths(cache_dir: Path) -> dict[str, Path]:
    paths = {"manifest": cache_dir / "dataset_manifest.json"}
    for split in ("train", "validation", "test", "external_clean"):
        paths[f"{split}_reflectance"] = cache_dir / f"{split}_reflectance.npy"
        paths[f"{split}_thickness"] = cache_dir / f"{split}_thickness_nm.npy"
    return paths


def expected_cache_manifest(spec: DataSpec) -> dict[str, Any]:
    return {
        "code_version": CODE_VERSION,
        "task": "Air / SiO2 / TiO2 / SiO2 / TiO2 / SiO2 / Si",
        "layers": LAYERS,
        "layer_materials": list(LAYER_MATERIALS),
        "thickness_sampling": {
            "distribution": "independent Uniform[40,160)",
            "min_nm": THICKNESS_MIN_NM,
            "max_nm_exclusive": THICKNESS_MAX_NM,
        },
        "wavelength": {
            "min_nm": WAVELENGTH_MIN_NM,
            "max_nm": WAVELENGTH_MAX_NM,
            "points": WAVELENGTH_POINTS,
        },
        "counts": {
            "train": spec.train_count,
            "validation": spec.validation_count,
            "test": spec.test_count,
            "external_clean": spec.external_count,
        },
        "seed": spec.seed,
        "material_manifest": material_manifest(),
        "tmm": {
            "method": "normal-incidence coherent characteristic matrix",
            "complex_index_convention": "n - i*k",
        },
        "data_policy": "Generate once; training uses nested prefixes of the frozen train split.",
    }


def cache_is_valid(cache_dir: Path, expected: dict[str, Any]) -> bool:
    paths = cache_paths(cache_dir)
    if not paths["manifest"].is_file() or not all(path.is_file() for key, path in paths.items() if key != "manifest"):
        return False
    actual = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    # generation timestamp and file locations can differ; the protocol section must be identical.
    return actual.get("protocol") == expected


def clear_cache(cache_dir: Path) -> None:
    """只允许显式 --reset-cache 删除本可移植包目录下的缓存。"""

    package_resolved = PACKAGE_ROOT.resolve()
    cache_resolved = cache_dir.resolve()
    if package_resolved not in cache_resolved.parents:
        raise ValueError("为安全起见，--reset-cache 只允许删除本 portable 文件夹内部的缓存目录。")
    if cache_dir.exists():
        shutil.rmtree(cache_dir)


def generate_split(
    *,
    cache_dir: Path,
    split: str,
    count: int,
    seed: int,
    generation_batch: int,
    wavelength: Tensor,
    n_profiles: Tensor,
    device: torch.device,
    heartbeat: Heartbeat,
    logger: RunLogger,
) -> None:
    """分块写入 memmap，避免将约数百 MB 的光谱一次堆进 CPU 或 GPU 内存。"""

    paths = cache_paths(cache_dir)
    reflectance_path = paths[f"{split}_reflectance"]
    thickness_path = paths[f"{split}_thickness"]
    reflectance = np.lib.format.open_memmap(
        reflectance_path, mode="w+", dtype=np.float32, shape=(count, WAVELENGTH_POINTS)
    )
    thickness = np.lib.format.open_memmap(
        thickness_path, mode="w+", dtype=np.float32, shape=(count, LAYERS)
    )
    generator = np.random.default_rng(seed)
    started = time.perf_counter()
    for start in range(0, count, generation_batch):
        end = min(count, start + generation_batch)
        thickness_chunk = generator.uniform(
            THICKNESS_MIN_NM, THICKNESS_MAX_NM, size=(end - start, LAYERS)
        ).astype(np.float32)
        with torch.inference_mode():
            spectrum_chunk = reflectance_tmm(
                wavelength, torch.from_numpy(thickness_chunk).to(device), n_profiles
            ).cpu().numpy().astype(np.float32)
        reflectance[start:end] = spectrum_chunk
        thickness[start:end] = thickness_chunk
        heartbeat.update(
            phase="dataset_generation",
            split=split,
            generated=end,
            total=count,
            elapsed_seconds=round(time.perf_counter() - started, 1),
        )
        if end == count or end % max(generation_batch * 20, 1) == 0:
            logger.log(f"data_generation split={split} generated={end}/{count}")
    reflectance.flush()
    thickness.flush()


def ensure_cache(
    *,
    cache_dir: Path,
    spec: DataSpec,
    wavelength: Tensor,
    n_profiles: Tensor,
    device: torch.device,
    heartbeat: Heartbeat,
    logger: RunLogger,
    reset_cache: bool,
) -> dict[str, Any]:
    expected = expected_cache_manifest(spec)
    if cache_is_valid(cache_dir, expected):
        logger.log(f"reuse_frozen_cache={cache_dir}")
        return json.loads((cache_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    if cache_dir.exists() and any(cache_dir.iterdir()):
        if not reset_cache:
            raise RuntimeError(
                f"缓存目录已存在但协议不匹配或不完整：{cache_dir}。"
                "请换一个 --cache-dir，或明确传入 --reset-cache 后重建。"
            )
        clear_cache(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    logger.log(f"create_frozen_cache={cache_dir}")
    # 不同 split 使用不同种子，互不参与模型选择；train 的前缀构成嵌套学习曲线。
    split_seeds = {
        "train": spec.seed,
        "validation": spec.seed + 1,
        "test": spec.seed + 2,
        "external_clean": spec.seed + 3,
    }
    split_counts = {
        "train": spec.train_count,
        "validation": spec.validation_count,
        "test": spec.test_count,
        "external_clean": spec.external_count,
    }
    for split, count in split_counts.items():
        generate_split(
            cache_dir=cache_dir,
            split=split,
            count=count,
            seed=split_seeds[split],
            generation_batch=spec.generation_batch,
            wavelength=wavelength,
            n_profiles=n_profiles,
            device=device,
            heartbeat=heartbeat,
            logger=logger,
        )
    payload = {
        "created_utc": utc_now(),
        "protocol": expected,
        "files": {
            key: str(path.name)
            for key, path in cache_paths(cache_dir).items()
            if key != "manifest"
        },
    }
    write_json(cache_dir / "dataset_manifest.json", payload)
    logger.log("frozen_cache_complete=True")
    return payload


class MemmapSpectrumDataset(Dataset[tuple[Tensor, Tensor]]):
    """只把一个样本搬到 CPU 张量；Windows 默认 num_workers=0，避免后台 worker 死锁。"""

    def __init__(self, reflectance_path: Path, thickness_path: Path, count: int) -> None:
        self.reflectance = np.load(reflectance_path, mmap_mode="r")
        self.thickness = np.load(thickness_path, mmap_mode="r")
        if self.reflectance.shape != (self.thickness.shape[0], WAVELENGTH_POINTS):
            raise RuntimeError("缓存 reflectance/thickness shape 不一致。")
        if self.thickness.shape[1] != LAYERS:
            raise RuntimeError("缓存标签层数不是 5。")
        if count > self.thickness.shape[0]:
            raise ValueError(f"请求 {count} 个样本，但缓存只含 {self.thickness.shape[0]} 个。")
        self.count = int(count)

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        # np.memmap 是只读的；copy 避免 PyTorch 对不可写 ndarray 的警告与未定义写入。
        spectrum = torch.from_numpy(np.asarray(self.reflectance[index], dtype=np.float32).copy())
        thickness = np.asarray(self.thickness[index], dtype=np.float32)
        target_norm = (thickness - THICKNESS_MIN_NM) / THICKNESS_SPAN_NM
        return spectrum, torch.from_numpy(target_norm.copy())


def data_loader(
    dataset: Dataset[tuple[Tensor, Tensor]],
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
    device: torch.device,
) -> DataLoader[tuple[Tensor, Tensor]]:
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,  # Windows portable mode：避免 DataLoader 子进程死锁。
        pin_memory=device.type == "cuda",
        drop_last=False,
    )


def make_input(reflectance: Tensor, target_norm: Tensor, wavelength_channel: Tensor, device: torch.device) -> tuple[Tensor, Tensor]:
    reflectance = reflectance.to(device=device, dtype=torch.float32, non_blocking=True)
    target_norm = target_norm.to(device=device, dtype=torch.float32, non_blocking=True)
    # 和原 B4-W 相同：反射率保持原始 [0,1] 值，第二通道仅告知每个采样点对应波长。
    x = torch.stack((reflectance, wavelength_channel.expand(reflectance.shape[0], -1)), dim=1)
    return x, target_norm


# =============================================================================
# 4. 训练、评价与输出
# =============================================================================

def safe_corr(prediction: np.ndarray, truth: np.ndarray) -> float:
    if float(np.std(prediction)) < 1e-12 or float(np.std(truth)) < 1e-12:
        return 0.0
    value = float(np.corrcoef(prediction.reshape(-1), truth.reshape(-1))[0, 1])
    return value if math.isfinite(value) else 0.0


def thickness_metrics(prediction_nm: np.ndarray, truth_nm: np.ndarray) -> dict[str, Any]:
    error = prediction_nm - truth_nm
    per_layer_mae = np.abs(error).mean(axis=0)
    per_layer_corr = [safe_corr(prediction_nm[:, layer], truth_nm[:, layer]) for layer in range(LAYERS)]
    return {
        "mae_nm": float(np.abs(error).mean()),
        "rmse_nm": float(np.sqrt(np.square(error).mean())),
        "corr": safe_corr(prediction_nm, truth_nm),
        "std_ratio": float(np.std(prediction_nm) / max(float(np.std(truth_nm)), 1e-12)),
        "per_layer_mae_nm": [float(value) for value in per_layer_mae],
        "per_layer_corr": per_layer_corr,
        "sample_mae_nm": [float(value) for value in np.abs(error).mean(axis=1)],
    }


@torch.no_grad()
def predict_and_evaluate(
    *,
    model: torch.nn.Module,
    dataset: MemmapSpectrumDataset,
    batch_size: int,
    seed: int,
    wavelength_channel: Tensor,
    wavelength_physical: Tensor,
    n_profiles: Tensor,
    device: torch.device,
    heartbeat: Heartbeat | None = None,
    phase: str = "evaluation",
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """在一个 split 上计算厚度指标和预测厚度重建的 spectrum MSE。"""

    model.eval()
    prediction_parts: list[Tensor] = []
    truth_parts: list[Tensor] = []
    spectrum_squared_error_sum = 0.0
    spectrum_value_count = 0
    loader = data_loader(dataset, batch_size=batch_size, shuffle=False, seed=seed, device=device)
    for batch_index, (reflectance, target_norm) in enumerate(loader, start=1):
        x, y = make_input(reflectance, target_norm, wavelength_channel, device)
        prediction_nm = model(x)
        reconstructed = reflectance_tmm(wavelength_physical, prediction_nm, n_profiles)
        spectrum_squared_error_sum += float((reconstructed - reflectance.to(device)).square().sum().item())
        spectrum_value_count += int(reconstructed.numel())
        prediction_parts.append(prediction_nm.cpu())
        truth_parts.append((y * THICKNESS_SPAN_NM + THICKNESS_MIN_NM).cpu())
        if heartbeat is not None:
            heartbeat.update(phase=phase, evaluation_batch=batch_index, evaluation_batches=len(loader))
    prediction = torch.cat(prediction_parts).numpy()
    truth = torch.cat(truth_parts).numpy()
    metrics = thickness_metrics(prediction, truth)
    metrics["spectrum_mse"] = spectrum_squared_error_sum / max(spectrum_value_count, 1)
    return metrics, prediction, truth


@torch.no_grad()
def validation_metrics(
    *,
    model: torch.nn.Module,
    dataset: MemmapSpectrumDataset,
    batch_size: int,
    seed: int,
    wavelength_channel: Tensor,
    device: torch.device,
) -> dict[str, Any]:
    """训练中只计算厚度指标，不重复跑 TMM，节省每 epoch 时间。"""

    model.eval()
    predictions: list[Tensor] = []
    truths: list[Tensor] = []
    for reflectance, target_norm in data_loader(dataset, batch_size=batch_size, shuffle=False, seed=seed, device=device):
        x, y = make_input(reflectance, target_norm, wavelength_channel, device)
        predictions.append(model(x).cpu())
        truths.append((y * THICKNESS_SPAN_NM + THICKNESS_MIN_NM).cpu())
    return thickness_metrics(torch.cat(predictions).numpy(), torch.cat(truths).numpy())


def midpoint_metrics(dataset: MemmapSpectrumDataset) -> dict[str, Any]:
    truth = np.asarray(dataset.thickness[: dataset.count], dtype=np.float32)
    prediction = np.full_like(truth, THICKNESS_MIN_NM + THICKNESS_SPAN_NM / 2.0)
    return thickness_metrics(prediction, truth)


def run_smoke_audit(
    *,
    root: Path,
    train_dataset: MemmapSpectrumDataset,
    wavelength_channel: Tensor,
    device: torch.device,
    model_key: str,
) -> dict[str, Any]:
    """在正式训练前检查 shape、梯度、NaN/Inf 和单 batch 损失下降。"""

    set_seed(12345)
    model = MODEL_BUILDERS[model_key]().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    loader = data_loader(train_dataset, batch_size=min(8, len(train_dataset)), shuffle=False, seed=0, device=device)
    reflectance, target_norm = next(iter(loader))
    x, y = make_input(reflectance, target_norm, wavelength_channel, device)
    before = float(F.mse_loss(model.forward_normalized(x), y).detach().cpu())
    optimizer.zero_grad(set_to_none=True)
    loss = F.mse_loss(model.forward_normalized(x), y)
    loss.backward()
    finite_gradients = all(
        parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
        for parameter in model.parameters()
    )
    nonzero_gradient_tensors = sum(
        int(parameter.grad is not None and bool(torch.count_nonzero(parameter.grad)))
        for parameter in model.parameters()
    )
    optimizer.step()
    after = float(F.mse_loss(model.forward_normalized(x), y).detach().cpu())
    output = model(x)
    audit = {
        "model": model_key,
        "model_label": MODEL_LABELS[model_key],
        "model_parameters": count_trainable_parameters(model),
        "input_shape": list(x.shape),
        "output_shape": list(output.shape),
        "stage_shapes": {name: list(shape) for name, shape in model.stage_shapes(x).items()},
        "all_outputs_finite": bool(torch.isfinite(output).all()),
        "all_gradients_finite": finite_gradients,
        "nonzero_gradient_tensors": nonzero_gradient_tensors,
        "single_batch_loss_before": before,
        "single_batch_loss_after_one_step": after,
        "single_batch_loss_decreased": after < before,
        "pass": bool(
            torch.isfinite(output).all()
            and finite_gradients
            and nonzero_gradient_tensors > 0
            and after < before
        ),
    }
    write_json(root / "smoke_audit.json", audit)
    if not audit["pass"]:
        raise RuntimeError(f"smoke 审计失败：{audit}")
    return audit


def run_b6_initialization_audit(
    *,
    root: Path,
    train_dataset: MemmapSpectrumDataset,
    wavelength_channel: Tensor,
    device: torch.device,
) -> dict[str, Any]:
    """验证 B6 的新增门在零初始化时不改变 B4-W，并且门本身可获得梯度。"""

    set_seed(24680)
    baseline = FiveLayerB4W(output_dim=LAYERS).to(device).eval()
    set_seed(24680)
    candidate = FiveLayerB4WGatedFPN(output_dim=LAYERS).to(device).eval()
    reflectance, target_norm = next(
        iter(data_loader(train_dataset, batch_size=min(8, len(train_dataset)), shuffle=False, seed=0, device=device))
    )
    x, y = make_input(reflectance, target_norm, wavelength_channel, device)
    with torch.no_grad():
        max_abs_output_difference = float((baseline(x) - candidate(x)).abs().max().cpu())

    candidate.train()
    candidate.zero_grad(set_to_none=True)
    gate_loss = F.mse_loss(candidate.forward_normalized(x), y)
    gate_loss.backward()
    gate_gradients = candidate.backbone.top_down_gate_logits.grad.detach().cpu()
    audit = {
        "baseline_parameters": count_trainable_parameters(baseline),
        "b6_parameters": count_trainable_parameters(candidate),
        "parameter_delta": count_trainable_parameters(candidate) - count_trainable_parameters(baseline),
        "initial_gate_values": [float(value) for value in candidate.backbone.bounded_top_down_gates().detach().cpu()],
        "max_abs_output_difference_at_zero_gate": max_abs_output_difference,
        "gate_gradients": [float(value) for value in gate_gradients],
        "pass": bool(
            max_abs_output_difference <= 1e-7
            and bool(torch.isfinite(gate_gradients).all())
            and bool(torch.count_nonzero(gate_gradients))
        ),
    }
    write_json(root / "b6_initialization_audit.json", audit)
    if not audit["pass"]:
        raise RuntimeError(f"B6 零初始化/梯度审计失败：{audit}")
    return audit


def run_b7_initialization_audit(
    *,
    root: Path,
    train_dataset: MemmapSpectrumDataset,
    wavelength_channel: Tensor,
    device: torch.device,
) -> dict[str, Any]:
    """验证 B7 新增的逐层校正头在零初始化时不改变 B6 输出，并且校正头可获得梯度。

    关键审计项：
    1. 相同 seed、相同输入下 B6/B7 输出差异 ≤ 1e-7；
    2. B7 比 B6 多出的参数量合理（~185k）；
    3. 所有 5 个校正头最终层梯度非零且有限；
    4. NaN/Inf 检查；
    5. 单 batch 优化后损失下降。
    """
    from b4w_model import FiveLayerB4WGatedFPN as _B6

    set_seed(34567)
    baseline = _B6(output_dim=LAYERS).to(device).eval()
    set_seed(34567)
    candidate = FiveLayerB4WGatedFPNPerLayer(output_dim=LAYERS).to(device).eval()

    reflectance, target_norm = next(
        iter(data_loader(train_dataset, batch_size=min(8, len(train_dataset)), shuffle=False, seed=0, device=device))
    )
    x, y = make_input(reflectance, target_norm, wavelength_channel, device)

    # ── 1. 零初始化等价性 ──
    with torch.no_grad():
        base_output = baseline(x)
        candidate_output = candidate(x)
        max_abs_diff = float((base_output - candidate_output).abs().max().cpu())

    # ── 2. 校正头梯度审计 ──
    candidate.train()
    candidate.zero_grad(set_to_none=True)
    loss = F.mse_loss(candidate.forward_normalized(x), y)
    loss.backward()

    correction_grad_info: list[dict[str, Any]] = []
    all_correction_grads_finite = True
    nonzero_correction_heads = 0
    for i, head in enumerate(candidate.correction_heads):
        final_weight_grad = head[-1].weight.grad
        final_bias_grad = head[-1].bias.grad
        weight_finite = final_weight_grad is not None and bool(torch.isfinite(final_weight_grad).all())
        bias_finite = final_bias_grad is not None and bool(torch.isfinite(final_bias_grad).all())
        weight_nonzero = final_weight_grad is not None and bool(torch.count_nonzero(final_weight_grad))
        bias_nonzero = final_bias_grad is not None and bool(torch.count_nonzero(final_bias_grad))
        correction_grad_info.append({
            "layer": i + 1,
            "final_weight_grad_finite": weight_finite,
            "final_bias_grad_finite": bias_finite,
            "final_weight_grad_nonzero": weight_nonzero,
            "final_bias_grad_nonzero": bias_nonzero,
        })
        if not (weight_finite and bias_finite):
            all_correction_grads_finite = False
        if weight_nonzero or bias_nonzero:
            nonzero_correction_heads += 1

    # ── 3. 单 batch 优化 ──
    # 重新计算 loss，因为上一个 backward 已释放计算图
    loss_opt = F.mse_loss(candidate.forward_normalized(x), y)
    optimizer = torch.optim.AdamW(candidate.parameters(), lr=1e-3, weight_decay=0.0)
    before_loss = float(loss_opt.detach().cpu())
    optimizer.zero_grad(set_to_none=True)
    loss_opt.backward()
    optimizer.step()
    with torch.no_grad():
        after_loss = float(F.mse_loss(candidate.forward_normalized(x), y).detach().cpu())

    # ── 4. NaN/Inf 检查 ──
    all_params_finite = all(
        bool(torch.isfinite(p).all()) for p in candidate.parameters()
    )

    audit = {
        "b6_parameters": count_trainable_parameters(baseline),
        "b7_parameters": count_trainable_parameters(candidate),
        "parameter_delta": count_trainable_parameters(candidate) - count_trainable_parameters(baseline),
        "max_abs_output_difference_at_zero_correction": max_abs_diff,
        "correction_heads": correction_grad_info,
        "nonzero_correction_heads": nonzero_correction_heads,
        "all_correction_grads_finite": all_correction_grads_finite,
        "all_params_finite_after_step": all_params_finite,
        "single_batch_loss_before": before_loss,
        "single_batch_loss_after_one_step": after_loss,
        "loss_decreased": after_loss < before_loss,
        "pass": bool(
            max_abs_diff <= 1e-7
            and all_correction_grads_finite
            and nonzero_correction_heads == 5
            and all_params_finite
            and after_loss < before_loss
        ),
    }
    write_json(root / "b7_initialization_audit.json", audit)
    if not audit["pass"]:
        raise RuntimeError(f"B7 零初始化/梯度审计失败：{audit}")
    return audit


def plot_outputs(root: Path, history: list[dict[str, Any]], test_prediction: np.ndarray, test_truth: np.ndarray, test_metrics: dict[str, Any]) -> None:
    """生成最必要的学习曲线、逐层 MAE 和五层预测散点图。"""

    if history:
        epochs = [row["epoch"] for row in history]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        axes[0].plot(epochs, [row["train_loss_normalized_mse"] for row in history], label="train MSE")
        axes[0].plot(epochs, [row["validation_mae_nm"] for row in history], label="validation MAE (nm)")
        axes[0].set_xlabel("epoch")
        axes[0].set_title("Training history")
        axes[0].grid(alpha=0.25)
        axes[0].legend()
        axes[1].plot(epochs, [row["validation_corr"] for row in history], label="corr")
        axes[1].plot(epochs, [row["validation_std_ratio"] for row in history], label="std ratio")
        axes[1].set_ylim(-0.05, 1.05)
        axes[1].set_xlabel("epoch")
        axes[1].set_title("Validation diagnostics")
        axes[1].grid(alpha=0.25)
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(root / "learning_curve.png", dpi=160)
        plt.close(fig)

    fig, axis = plt.subplots(figsize=(7, 4))
    layers = np.arange(1, LAYERS + 1)
    axis.bar(layers, test_metrics["per_layer_mae_nm"], color="#3874a8")
    axis.set_xlabel("layer")
    axis.set_ylabel("MAE (nm)")
    axis.set_title("Held-out test: per-layer MAE")
    axis.set_xticks(layers)
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(root / "per_layer_mae.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, LAYERS, figsize=(16, 3.2), sharex=True, sharey=True)
    for layer, axis in enumerate(axes):
        axis.scatter(test_truth[:, layer], test_prediction[:, layer], s=3, alpha=0.25)
        axis.plot([40, 160], [40, 160], "k--", linewidth=1)
        axis.set_title(f"Layer {layer + 1}")
        axis.set_xlabel("true nm")
        if layer == 0:
            axis.set_ylabel("predicted nm")
        axis.set_xlim(40, 160)
        axis.set_ylim(40, 160)
        axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(root / "test_prediction_scatter.png", dpi=160)
    plt.close(fig)


def write_report(
    *,
    root: Path,
    model_key: str,
    run_config: dict[str, Any],
    validation: dict[str, Any],
    test: dict[str, Any],
    external: dict[str, Any],
    test_baseline: dict[str, Any],
    external_baseline: dict[str, Any],
    best_epoch: int,
) -> None:
    """报告只陈述该 5 层合成协议下可支持的结论。"""

    test_gain = 1.0 - test["mae_nm"] / test_baseline["mae_nm"]
    external_gain = 1.0 - external["mae_nm"] / external_baseline["mae_nm"]
    model_label = MODEL_LABELS[model_key]
    model_description = MODEL_DESCRIPTIONS[model_key]
    text = f"""# 五层 {model_label} 膜厚反演报告

## 任务与边界

本实验预测 Air / SiO₂ / TiO₂ / SiO₂ / TiO₂ / SiO₂ / Si 中五个独立厚度。每层独立
采样于 `[40,160)` nm；输入为 400--900 nm 的 2048 点法向入射反射率谱和归一化波长。
这是**单反射光谱、五个独立未知厚度**的合成实验，不是实测样品精度，也不能证明严格唯一解。

## 网络

{model_description}

共同骨干为五分支 Res-Inception 1D CNN、四级多尺度池化、`3960→512→256` 回归头和
6 个残差 MLP。模型参数量为 `{run_config['model_parameters']:,}`；最后输出层为 5 维。

## 数据与训练

- 训练 / 验证 / held-out test / external clean：
  `{run_config['train_size']:,}` / `{run_config['validation_size']:,}` / `{run_config['test_size']:,}` / `{run_config['external_size']:,}`；
- 训练目标：仅归一化厚度 MSE；无 TMM 物理损失、无 BatchNorm、无 Dropout；
- checkpoint 选择：最小 validation thickness MAE；最佳 epoch：`{best_epoch}`。

## 结果

| split | MAE (nm) | RMSE (nm) | corr | std ratio | spectrum MSE | 相对中点基线 MAE 改善 |
|---|---:|---:|---:|---:|---:|---:|
| validation | {validation['mae_nm']:.4f} | {validation['rmse_nm']:.4f} | {validation['corr']:.4f} | {validation['std_ratio']:.4f} | — | — |
| held-out test | {test['mae_nm']:.4f} | {test['rmse_nm']:.4f} | {test['corr']:.4f} | {test['std_ratio']:.4f} | {test['spectrum_mse']:.6g} | {test_gain:.1%} |
| external clean | {external['mae_nm']:.4f} | {external['rmse_nm']:.4f} | {external['corr']:.4f} | {external['std_ratio']:.4f} | {external['spectrum_mse']:.6g} | {external_gain:.1%} |

中点基线在独立均匀 `[40,160)` 分布下的理论期望 MAE 是 30 nm；本次实际 test/external
基线分别为 {test_baseline['mae_nm']:.4f} / {external_baseline['mae_nm']:.4f} nm。

## 正确解读

若 10k、25k、50k 的嵌套训练集逐步降低 held-out test MAE，可以说明当前范围内数据量仍有价值；
但若 25k→50k 的改善很小，就不应把误差完全归因于数据不足。深层的谱-厚度耦合和弱可辨识性
仍可能限制单光谱反演。比较不同数据量时，必须复用同一 validation/test/external 缓存，不能重新
生成后仅比较新的随机切分。

## 文件

- `dataset_manifest.json`：数据协议和材料哈希；
- `best_model.pt`：按 validation MAE 选择的模型；
- `metrics_summary.csv`、`per_layer_metrics.csv`、`sample_level_metrics_*.csv`：原始指标；
- `learning_curve.png`、`per_layer_mae.png`、`test_prediction_scatter.png`：关键图。
"""
    (root / f"five_layer_{model_key}_report.md").write_text(text, encoding="utf-8")


def write_result_tables(
    *,
    root: Path,
    model_key: str,
    validation: dict[str, Any],
    test: dict[str, Any],
    external: dict[str, Any],
    test_baseline: dict[str, Any],
    external_baseline: dict[str, Any],
    test_prediction: np.ndarray,
    test_truth: np.ndarray,
    external_prediction: np.ndarray,
    external_truth: np.ndarray,
) -> None:
    rows = []
    for split, metrics in (("validation", validation), ("test", test), ("external_clean", external)):
        rows.append(
            {
                "split": split,
                "model": model_key,
                "mae_nm": metrics["mae_nm"],
                "rmse_nm": metrics["rmse_nm"],
                "corr": metrics["corr"],
                "std_ratio": metrics["std_ratio"],
                "spectrum_mse": metrics.get("spectrum_mse", ""),
            }
        )
    for split, metrics in (("test", test_baseline), ("external_clean", external_baseline)):
        rows.append(
            {
                "split": split,
                "model": "midpoint_baseline",
                "mae_nm": metrics["mae_nm"],
                "rmse_nm": metrics["rmse_nm"],
                "corr": metrics["corr"],
                "std_ratio": metrics["std_ratio"],
                "spectrum_mse": "",
            }
        )
    write_csv(root / "metrics_summary.csv", rows)

    layer_rows: list[dict[str, Any]] = []
    for split, metrics in (("validation", validation), ("test", test), ("external_clean", external)):
        for layer in range(LAYERS):
            layer_rows.append(
                {
                    "split": split,
                    "model": model_key,
                    "layer": layer + 1,
                    "material": LAYER_MATERIALS[layer],
                    "mae_nm": metrics["per_layer_mae_nm"][layer],
                    "corr": metrics["per_layer_corr"][layer],
                }
            )
    write_csv(root / "per_layer_metrics.csv", layer_rows)

    for name, prediction, truth in (
        ("test", test_prediction, test_truth),
        ("external_clean", external_prediction, external_truth),
    ):
        write_csv(
            root / f"sample_level_metrics_{name}.csv",
            [
                {
                    "sample_id": sample_id,
                    "sample_mae_nm": float(np.abs(prediction[sample_id] - truth[sample_id]).mean()),
                }
                for sample_id in range(len(truth))
            ],
        )


def compact_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    """summary.json 保留汇总指标；逐样本数组只写入 CSV，避免正式结果文件膨胀。"""

    return {key: value for key, value in metrics.items() if key != "sample_mae_nm"}


@dataclass
class TrainArgs:
    model_key: str
    train_size: int
    validation_size: int
    test_size: int
    external_size: int
    epochs: int
    microbatch: int
    accumulation: int
    learning_rate: float
    lr_schedule: str
    weight_decay: float
    seed: int
    eval_batch: int


def train_and_evaluate(
    *,
    args: TrainArgs,
    root: Path,
    cache_dir: Path,
    cache_manifest: dict[str, Any],
    wavelength_physical: Tensor,
    n_profiles: Tensor,
    device: torch.device,
    logger: RunLogger,
    heartbeat: Heartbeat,
    resume: bool,
    run_smoke: bool,
) -> None:
    paths = cache_paths(cache_dir)
    train_dataset = MemmapSpectrumDataset(paths["train_reflectance"], paths["train_thickness"], args.train_size)
    validation_dataset = MemmapSpectrumDataset(
        paths["validation_reflectance"], paths["validation_thickness"], args.validation_size
    )
    test_dataset = MemmapSpectrumDataset(paths["test_reflectance"], paths["test_thickness"], args.test_size)
    external_dataset = MemmapSpectrumDataset(
        paths["external_clean_reflectance"], paths["external_clean_thickness"], args.external_size
    )
    set_seed(args.seed)
    model = MODEL_BUILDERS[args.model_key]().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    # ── LR 调度器：cosine_warmup 模式仅在每 step 改变 lr ──
    scheduler: Any = None
    if args.lr_schedule == "cosine_warmup":
        # 将 warmup 和 cosine 拆为两个阶段：第一个 epoch 内的所有 step 做 linear warmup，
        # 后续所有 step 做 cosine annealing 到 eta_min。
        train_steps_per_epoch = max(
            math.ceil(len(train_dataset) / args.microbatch / args.accumulation), 1
        )
        warmup_steps = train_steps_per_epoch  # epoch 1 全部作为 warmup
        decay_steps = max(args.epochs - 1, 1) * train_steps_per_epoch
        # SequentialLR 在两个里程碑之间衔接：warmup 结束后自动切换 cosine。
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            [
                torch.optim.lr_scheduler.LinearLR(
                    optimizer,
                    start_factor=0.2,  # 2e-4 / 1e-3
                    end_factor=1.0,
                    total_iters=warmup_steps,
                ),
                torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=decay_steps,
                    eta_min=1e-5,
                ),
            ],
            milestones=[warmup_steps],
        )

    wavelength_channel = torch.linspace(-1.0, 1.0, WAVELENGTH_POINTS, device=device).unsqueeze(0)
    run_config = {
        "code_version": CODE_VERSION,
        "model": args.model_key,
        "model_label": MODEL_LABELS[args.model_key],
        "model_description": MODEL_DESCRIPTIONS[args.model_key],
        "model_parameters": count_trainable_parameters(model),
        "train_size": args.train_size,
        "validation_size": args.validation_size,
        "test_size": args.test_size,
        "external_size": args.external_size,
        "epochs": args.epochs,
        "microbatch": args.microbatch,
        "gradient_accumulation": args.accumulation,
        "effective_optimizer_batch": args.microbatch * args.accumulation,
        "optimizer": "AdamW",
        "learning_rate": args.learning_rate,
        "lr_schedule": args.lr_schedule,
        "weight_decay": args.weight_decay,
        "loss": "normalized thickness MSE only",
        "checkpoint_selection": "minimum validation thickness MAE",
        "num_workers": 0,
        "seed": args.seed,
        "device": str(device),
        "cache_manifest_sha256": sha256_file(cache_dir / "dataset_manifest.json"),
        "cache_protocol": cache_manifest["protocol"],
    }
    write_json(root / "run_config.json", run_config)
    write_json(
        root / "architecture.json",
        {
            "model": args.model_key,
            "model_label": MODEL_LABELS[args.model_key],
            "parameters": run_config["model_parameters"],
            "input": ["batch", 2, WAVELENGTH_POINTS],
            "output": ["batch", LAYERS],
            "stage_shapes_for_batch_2": {
                key: list(value)
                for key, value in model.stage_shapes(torch.zeros(2, 2, WAVELENGTH_POINTS, device=device)).items()
            },
        },
    )
    if run_smoke:
        if args.model_key == "b6_gated_fpn":
            b6_audit = run_b6_initialization_audit(
                root=root,
                train_dataset=train_dataset,
                wavelength_channel=wavelength_channel,
                device=device,
            )
            logger.log(f"b6_initialization_audit_pass={b6_audit['pass']}")
        if args.model_key == "b7_per_layer":
            b7_audit = run_b7_initialization_audit(
                root=root,
                train_dataset=train_dataset,
                wavelength_channel=wavelength_channel,
                device=device,
            )
            logger.log(f"b7_initialization_audit_pass={b7_audit['pass']}")
        audit = run_smoke_audit(
            root=root,
            train_dataset=train_dataset,
            wavelength_channel=wavelength_channel,
            device=device,
            model_key=args.model_key,
        )
        logger.log(f"smoke_audit_pass={audit['pass']}")

    checkpoint_path = root / "best_model.pt"
    resume_path = root / "training_resume.pt"
    history_path = root / "training_history.csv"
    history: list[dict[str, Any]] = []
    best_mae, best_epoch, start_epoch, optimizer_steps = float("inf"), 0, 1, 0
    if resume:
        if not resume_path.is_file():
            raise FileNotFoundError("--resume 指定了，但没有找到 training_resume.pt。")
        saved = torch_load(resume_path, device)
        if saved.get("run_config") != run_config:
            raise RuntimeError("恢复点配置与当前命令不同；为避免混合实验，拒绝恢复。")
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        scaler.load_state_dict(saved["scaler_state"])
        history = list(saved["history"])
        best_mae, best_epoch = float(saved["best_validation_mae_nm"]), int(saved["best_epoch"])
        start_epoch, optimizer_steps = int(saved["epoch_completed"]) + 1, int(saved["optimizer_steps"])
        logger.log(f"resume_from_epoch={start_epoch - 1}")
    elif (checkpoint_path.exists() or resume_path.exists()):
        raise RuntimeError("结果目录已有训练文件；请用 --resume，或选择新的 --results-dir。")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    heartbeat.update(
        force=True,
        phase="training_start",
        epoch=start_epoch - 1,
        total_epochs=args.epochs,
        train_size=args.train_size,
    )
    for epoch in range(start_epoch, args.epochs + 1):
        epoch_started = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        losses: list[float] = []
        loader = data_loader(
            train_dataset,
            batch_size=args.microbatch,
            shuffle=True,
            seed=args.seed + epoch,
            device=device,
        )
        batch_total = len(loader)
        for batch_index, (reflectance, target_norm) in enumerate(loader):
            group_start = (batch_index // args.accumulation) * args.accumulation
            group_size = min(args.accumulation, batch_total - group_start)
            x, y = make_input(reflectance, target_norm, wavelength_channel, device)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = F.mse_loss(model.forward_normalized(x), y)
                scaled_loss = loss / group_size
            if not bool(torch.isfinite(scaled_loss)):
                raise RuntimeError(f"第 {epoch} epoch、第 {batch_index + 1} batch 出现非有限损失。")
            scaler.scale(scaled_loss).backward()
            losses.append(float(loss.detach().cpu()))
            if (batch_index + 1) % args.accumulation == 0 or batch_index + 1 == batch_total:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1
                if scheduler is not None:
                    scheduler.step()
            heartbeat.update(
                phase="training",
                epoch=epoch,
                total_epochs=args.epochs,
                batch=batch_index + 1,
                batch_total=batch_total,
                optimizer_steps=optimizer_steps,
            )

        validation = validation_metrics(
            model=model,
            dataset=validation_dataset,
            batch_size=args.eval_batch,
            seed=args.seed,
            wavelength_channel=wavelength_channel,
            device=device,
        )
        current_lr = optimizer.param_groups[0]["lr"]
        row = {
            "epoch": epoch,
            "learning_rate": current_lr,
            "train_loss_normalized_mse": float(np.mean(losses)),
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
                    "model": args.model_key,
                    "epoch": epoch,
                    "validation_mae_nm": best_mae,
                    "run_config": run_config,
                    "state_dict": model.state_dict(),
                },
                checkpoint_path,
            )
        write_csv(history_path, history)
        torch_save(
            {
                "run_config": run_config,
                "epoch_completed": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scaler_state": scaler.state_dict(),
                "history": history,
                "best_validation_mae_nm": best_mae,
                "best_epoch": best_epoch,
                "optimizer_steps": optimizer_steps,
            },
            resume_path,
        )
        heartbeat.update(
            force=True,
            phase="epoch_complete",
            epoch=epoch,
            total_epochs=args.epochs,
            best_epoch=best_epoch,
            best_validation_mae_nm=best_mae,
            optimizer_steps=optimizer_steps,
        )
        logger.log(
            f"epoch={epoch}/{args.epochs} train_mse={row['train_loss_normalized_mse']:.6g} "
            f"val_mae_nm={validation['mae_nm']:.4f} best={best_mae:.4f}@{best_epoch}"
        )

    best = torch_load(checkpoint_path, device)
    model.load_state_dict(best["state_dict"])
    final_validation = validation_metrics(
        model=model,
        dataset=validation_dataset,
        batch_size=args.eval_batch,
        seed=args.seed,
        wavelength_channel=wavelength_channel,
        device=device,
    )
    test, test_prediction, test_truth = predict_and_evaluate(
        model=model,
        dataset=test_dataset,
        batch_size=args.eval_batch,
        seed=args.seed,
        wavelength_channel=wavelength_channel,
        wavelength_physical=wavelength_physical,
        n_profiles=n_profiles,
        device=device,
        heartbeat=heartbeat,
        phase="test_evaluation",
    )
    external, external_prediction, external_truth = predict_and_evaluate(
        model=model,
        dataset=external_dataset,
        batch_size=args.eval_batch,
        seed=args.seed,
        wavelength_channel=wavelength_channel,
        wavelength_physical=wavelength_physical,
        n_profiles=n_profiles,
        device=device,
        heartbeat=heartbeat,
        phase="external_clean_evaluation",
    )
    test_baseline, external_baseline = midpoint_metrics(test_dataset), midpoint_metrics(external_dataset)
    write_result_tables(
        root=root,
        model_key=args.model_key,
        validation=final_validation,
        test=test,
        external=external,
        test_baseline=test_baseline,
        external_baseline=external_baseline,
        test_prediction=test_prediction,
        test_truth=test_truth,
        external_prediction=external_prediction,
        external_truth=external_truth,
    )
    plot_outputs(root, history, test_prediction, test_truth, test)
    write_report(
        root=root,
        model_key=args.model_key,
        run_config=run_config,
        validation=final_validation,
        test=test,
        external=external,
        test_baseline=test_baseline,
        external_baseline=external_baseline,
        best_epoch=best_epoch,
    )
    summary = {
        "status": "completed",
        "model": args.model_key,
        "model_label": MODEL_LABELS[args.model_key],
        "completed_utc": utc_now(),
        "best_epoch": best_epoch,
        "best_validation_mae_nm": best_mae,
        "test": compact_metrics(test),
        "external_clean": compact_metrics(external),
        "test_midpoint_baseline": compact_metrics(test_baseline),
        "external_midpoint_baseline": compact_metrics(external_baseline),
        "training_seconds": time.perf_counter() - started,
        "optimizer_steps": optimizer_steps,
        "peak_gpu_memory_mib": (
            float(torch.cuda.max_memory_allocated(device) / 1024**2) if device.type == "cuda" else 0.0
        ),
        "checkpoint": str(checkpoint_path),
    }
    write_json(root / "summary.json", summary)
    heartbeat.update(
        force=True,
        status="completed",
        phase="completed",
        epoch=args.epochs,
        best_epoch=best_epoch,
        test_mae_nm=test["mae_nm"],
        external_clean_mae_nm=external["mae_nm"],
    )
    logger.log(
        f"completed test_mae_nm={test['mae_nm']:.4f} external_clean_mae_nm={external['mae_nm']:.4f}"
    )


# =============================================================================
# 5. 命令行入口
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Portable 5-layer thin-film inversion architecture screen")
    parser.add_argument(
        "--model",
        default="b4w",
        choices=tuple(MODEL_BUILDERS),
        help="b4w：原始基线；b6_gated_fpn：零初始化门控跨尺度融合候选",
    )
    parser.add_argument("--device", default="cuda", help="cuda、cuda:0 或 cpu")
    parser.add_argument("--cache-dir", default=None, help="冻结数据缓存目录；默认在本文件夹内")
    parser.add_argument("--results-dir", default=None, help="结果目录；默认按 train_size/seed 命名")
    parser.add_argument("--cache-train-size", type=int, default=50_000, help="冻结训练池大小，默认 50000")
    parser.add_argument("--train-size", type=int, default=50_000, help="实际训练使用 train 前缀大小，例如 10000/25000/50000")
    parser.add_argument("--validation-size", type=int, default=5_000)
    parser.add_argument("--test-size", type=int, default=10_000)
    parser.add_argument("--external-size", type=int, default=5_000)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--microbatch", type=int, default=16)
    parser.add_argument("--accumulation", type=int, default=16, help="microbatch×accumulation 是有效优化 batch")
    parser.add_argument("--eval-batch", type=int, default=128)
    parser.add_argument("--generation-batch", type=int, default=128, help="TMM 生成时的 GPU/CPU 小批量")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--lr-schedule", default="constant",
        choices=["constant", "cosine_warmup"],
        help="constant：固定 lr；cosine_warmup：epoch 1 linear warmup 2e-4→1e-3，后续 cosine decay→1e-5")
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=5101)
    parser.add_argument("--generate-only", action="store_true", help="只生成/核验冻结数据，不训练")
    parser.add_argument("--resume", action="store_true", help="从同配置 training_resume.pt 恢复")
    parser.add_argument("--reset-cache", action="store_true", help="明确允许删除本包内部旧缓存后重建")
    parser.add_argument("--smoke", action="store_true", help="小数据、2 epoch 的 CPU/GPU 烟雾测试")
    return parser


def apply_smoke_overrides(args: argparse.Namespace) -> None:
    """smoke 保持 2048 点和完整 5 层 TMM，只缩小样本与 epoch。"""

    args.cache_train_size = 128
    args.train_size = 128
    args.validation_size = 32
    args.test_size = 64
    args.external_size = 32
    args.epochs = 2
    args.microbatch = 8
    args.accumulation = 2
    args.eval_batch = 16
    args.generation_batch = 16
    if args.cache_dir is None:
        args.cache_dir = str(PACKAGE_ROOT / "_smoke_cache")
    if args.results_dir is None:
        args.results_dir = str(PACKAGE_ROOT / f"_smoke_results_{args.model}")


def validate_args(args: argparse.Namespace) -> None:
    if args.train_size > args.cache_train_size:
        raise ValueError("--train-size 不能大于 --cache-train-size。")
    if min(
        args.cache_train_size,
        args.train_size,
        args.validation_size,
        args.test_size,
        args.external_size,
        args.epochs,
        args.microbatch,
        args.accumulation,
        args.eval_batch,
        args.generation_batch,
    ) <= 0:
        raise ValueError("所有样本数、epoch 和 batch 参数都必须为正数。")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.smoke:
        apply_smoke_overrides(args)
    validate_args(args)
    device = resolve_device(args.device)
    cache_dir = Path(args.cache_dir) if args.cache_dir else PACKAGE_ROOT / "data_cache_5layer_v1"
    results_dir = (
        Path(args.results_dir)
        if args.results_dir
        else PACKAGE_ROOT / "results" / f"{args.model}_train_{args.train_size}_seed_{args.seed}"
    )
    results_dir.mkdir(parents=True, exist_ok=True)
    logger = RunLogger(results_dir)
    heartbeat = Heartbeat(results_dir)
    try:
        set_seed(args.seed)
        wavelength_np = np.linspace(WAVELENGTH_MIN_NM, WAVELENGTH_MAX_NM, WAVELENGTH_POINTS, dtype=np.float32)
        wavelength_physical = torch.from_numpy(wavelength_np).to(device)
        n_profiles = build_n_profiles(wavelength_np, device)
        spec = DataSpec(
            train_count=args.cache_train_size,
            validation_count=args.validation_size,
            test_count=args.test_size,
            external_count=args.external_size,
            seed=args.seed,
            generation_batch=args.generation_batch,
        )
        heartbeat.update(force=True, phase="preparing_data", device=str(device))
        cache_manifest = ensure_cache(
            cache_dir=cache_dir,
            spec=spec,
            wavelength=wavelength_physical,
            n_profiles=n_profiles,
            device=device,
            heartbeat=heartbeat,
            logger=logger,
            reset_cache=args.reset_cache,
        )

        # 小型 NumPy/torch TMM 对照只在 smoke 时运行；正式大数据不重复花时间。
        if args.smoke:
            random_thickness = np.random.default_rng(7).uniform(40, 160, size=(3, LAYERS)).astype(np.float32)
            torch_value = reflectance_tmm(
                wavelength_physical, torch.from_numpy(random_thickness).to(device), n_profiles
            ).cpu().numpy()
            numpy_value = reflectance_tmm_numpy(wavelength_np, random_thickness, n_profiles.cpu().numpy())
            max_abs_difference = float(np.max(np.abs(torch_value - numpy_value)))
            tmm_audit = {"max_abs_difference": max_abs_difference, "pass": max_abs_difference <= 1e-5}
            write_json(results_dir / "tmm_consistency_audit.json", tmm_audit)
            if not tmm_audit["pass"]:
                raise RuntimeError(f"Torch/NumPy TMM 不一致：{tmm_audit}")

        if args.generate_only:
            heartbeat.update(force=True, status="completed", phase="data_ready")
            logger.log("generate_only_complete=True")
            return

        train_args = TrainArgs(
            model_key=args.model,
            train_size=args.train_size,
            validation_size=args.validation_size,
            test_size=args.test_size,
            external_size=args.external_size,
            epochs=args.epochs,
            microbatch=args.microbatch,
            accumulation=args.accumulation,
            learning_rate=args.learning_rate,
            lr_schedule=getattr(args, "lr_schedule", "constant"),
            weight_decay=args.weight_decay,
            seed=args.seed,
            eval_batch=args.eval_batch,
        )
        train_and_evaluate(
            args=train_args,
            root=results_dir,
            cache_dir=cache_dir,
            cache_manifest=cache_manifest,
            wavelength_physical=wavelength_physical,
            n_profiles=n_profiles,
            device=device,
            logger=logger,
            heartbeat=heartbeat,
            resume=args.resume,
            run_smoke=args.smoke,
        )
    except BaseException as error:
        append_failure(results_dir, "main", error)
        heartbeat.update(force=True, status="failed", phase="failed", error=repr(error))
        logger.log(f"FAILED: {error!r}")
        raise


if __name__ == "__main__":
    main()
