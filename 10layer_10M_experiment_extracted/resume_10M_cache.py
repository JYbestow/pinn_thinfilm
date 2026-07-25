"""继续完成 10M 数据集的生成 — 从 train split 断点恢复。

修复了两个导致卡死的根因：
1. memmap.flush() 在 80GB 文件上每次 batch 都调用 → 改为每 500 batch 一次
2. print(line, flush=True) 在 Windows 控制台可能 OSError → 捕获后重试
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

# ═══════════════════════════════════════════════════════════════
# 复用现有基础设施（和 run_ten_layer_b6.py 相同的 monkey-patch）
# ═══════════════════════════════════════════════════════════════

PACKAGE_ROOT = Path(__file__).resolve().parent
MATERIAL_DIR = PACKAGE_ROOT / "materials"

import run_five_layer_b4w as _rt

TEN_LAYERS = 10
TEN_LAYER_MATERIALS = ("SiO2", "TiO2") * 5

_rt.PACKAGE_ROOT = PACKAGE_ROOT
_rt.CODE_VERSION = "ten-layer-b6-lr-portable-v1"
_rt.LAYERS = TEN_LAYERS
_rt.LAYER_MATERIALS = TEN_LAYER_MATERIALS
_rt.THICKNESS_MAX_NM = _rt.THICKNESS_MIN_NM + _rt.THICKNESS_SPAN_NM

# 直接引用被 patch 后的函数
from run_five_layer_b4w import (
    LAYERS,
    WAVELENGTH_MIN_NM,
    WAVELENGTH_MAX_NM,
    WAVELENGTH_POINTS,
    THICKNESS_MIN_NM,
    THICKNESS_SPAN_NM,
    THICKNESS_MAX_NM,
    LAYER_MATERIALS,
    MATERIAL_DIR,
    MATERIAL_FILES,
    PACKAGE_ROOT,
    DataSpec,
    build_n_profiles,
    reflectance_tmm,
    expected_cache_manifest,
    cache_paths,
    utc_now,
    write_json,
    sha256_file,
    material_manifest,
)


# ═══════════════════════════════════════════════════════════════
# 安全日志：避免 Windows 控制台 OSError
# ═══════════════════════════════════════════════════════════════

def safe_print(*args, **kwargs) -> None:
    """print 但捕获 Windows 控制台缓冲区满导致的 OSError。"""
    try:
        print(*args, **kwargs)
    except OSError:
        # Windows 控制台缓冲区问题 — 静默跳过，日志文件仍然有效
        sys.stderr.write(f"[WARN] print OSError suppressed at {utc_now()}\n")


def safe_flush() -> None:
    try:
        sys.stdout.flush()
    except OSError:
        pass


# ═══════════════════════════════════════════════════════════════
# 核心：恢复/继续生成
# ═══════════════════════════════════════════════════════════════

def find_cutoff(reflectance: np.memmap, start_row: int = 0) -> int:
    """二分查找 memmap 中第一个全零行。"""
    total = reflectance.shape[0]
    # 从 start_row 开始，每次跳 10000 行，找到第一个零块
    lo, hi = start_row, total - 1

    # 粗扫描：每次跳 50000 行找到大致范围
    step = 50000
    last_nonzero = start_row
    for row in range(start_row, total, step):
        if np.all(reflectance[row] == 0):
            hi = row
            break
        last_nonzero = row
    else:
        # 所有行都有数据
        return total

    lo = last_nonzero

    # 细扫描：在 [lo, hi] 区间逐行查找
    for row in range(lo, min(hi + 1, total)):
        if np.all(reflectance[row] == 0):
            return row

    return hi


def resume_train_split(
    cache_dir: Path,
    seed: int,
    generation_batch: int,
    wavelength: torch.Tensor,
    n_profiles: torch.Tensor,
    device: torch.device,
) -> int:
    """恢复 train split 的生成。返回实际生成的起始行号。"""

    paths = cache_paths(cache_dir)
    reflectance_path = paths["train_reflectance"]
    thickness_path = paths["train_thickness"]

    if not reflectance_path.exists() or not thickness_path.exists():
        raise FileNotFoundError(f"找不到现有的 train memmap 文件于 {cache_dir}")

    # 以 r+ 模式打开现有 memmap
    reflectance = np.load(reflectance_path, mmap_mode="r+")
    thickness = np.load(thickness_path, mmap_mode="r+")
    total = reflectance.shape[0]

    safe_print(f"train_reflectance shape: {reflectance.shape}")
    safe_print(f"train_thickness shape: {thickness.shape}")

    # 找断点
    cutoff = find_cutoff(reflectance, start_row=0)
    safe_print(f"检测到断点：row {cutoff} / {total} ({100*cutoff/total:.1f}%)")

    if cutoff >= total:
        safe_print("train split 已完整，跳过。")
        return total

    # 验证厚度在断点处也一致
    t_cutoff_check = find_cutoff(thickness, start_row=0)
    if t_cutoff_check != cutoff:
        safe_print(f"⚠ 厚度断点 ({t_cutoff_check}) 与反射率断点 ({cutoff}) 不一致，"
                   f"取较小值。")
        cutoff = min(cutoff, t_cutoff_check)

    # 对齐到 generation_batch 边界
    cutoff = (cutoff // generation_batch) * generation_batch
    safe_print(f"对齐到 batch 边界后从 row {cutoff} 恢复")

    # 恢复 numpy 随机生成器到对应状态
    # seed 是初始种子，我们需要消费掉前 cutoff 个样本
    generator = np.random.default_rng(seed)
    if cutoff > 0:
        # 消费前 cutoff 行（分批消费避免一次分配太多内存）
        consumed = 0
        while consumed < cutoff:
            chunk = min(cutoff - consumed, generation_batch)
            generator.uniform(THICKNESS_MIN_NM, THICKNESS_MAX_NM, size=(chunk, LAYERS))
            consumed += chunk

    # 开始恢复生成
    remaining = total - cutoff
    safe_print(f"剩余 {remaining:,} 个样本 ({100*remaining/total:.1f}%)，"
               f"batch_size={generation_batch}，"
               f"共约 {remaining // generation_batch + 1} 个 batch")

    started = time.perf_counter()
    last_flush = cutoff
    flush_interval = 500 * generation_batch  # 每 500 batch flush 一次
    last_log = cutoff
    log_interval = max(generation_batch * 5, 40960)  # 每 5 batch log 一次

    batch_count = 0
    for start in range(cutoff, total, generation_batch):
        end = min(total, start + generation_batch)
        n_samples = end - start

        # 生成厚度
        thickness_chunk = generator.uniform(
            THICKNESS_MIN_NM, THICKNESS_MAX_NM, size=(n_samples, LAYERS)
        ).astype(np.float32)

        # TMM 计算反射光谱
        with torch.inference_mode():
            spectrum_chunk = (
                reflectance_tmm(
                    wavelength,
                    torch.from_numpy(thickness_chunk).to(device),
                    n_profiles,
                )
                .cpu()
                .numpy()
                .astype(np.float32)
            )

        # 写入 memmap（不每次 flush）
        reflectance[start:end] = spectrum_chunk
        thickness[start:end] = thickness_chunk

        batch_count += 1

        # 定期 flush（只在间隔到了才同步磁盘）
        if end - last_flush >= flush_interval:
            t0 = time.perf_counter()
            reflectance.flush()
            thickness.flush()
            flush_time = time.perf_counter() - t0
            safe_print(f"  [flush] row {end}/{total} ({100*end/total:.1f}%) "
                       f"flush_time={flush_time:.1f}s")
            safe_flush()
            last_flush = end

        # 进度日志
        if end - last_log >= log_interval or end == total:
            elapsed = time.perf_counter() - started
            speed = (end - cutoff) / max(elapsed, 1)
            eta = (total - end) / max(speed, 1)
            safe_print(f"  train: {end}/{total} ({100*end/total:.1f}%) "
                       f"speed={speed:.0f} samples/s elapsed={elapsed:.0f}s eta={eta:.0f}s")
            safe_flush()
            last_log = end

    # 最终 flush
    safe_print("最终 flush...")
    reflectance.flush()
    thickness.flush()

    total_elapsed = time.perf_counter() - started
    safe_print(f"train split 完成！总耗时 {total_elapsed:.0f}s")
    return cutoff


def generate_remaining_splits(
    cache_dir: Path,
    spec: DataSpec,
    wavelength: torch.Tensor,
    n_profiles: torch.Tensor,
    device: torch.device,
    generation_batch: int,
) -> None:
    """生成 validation / test / external_clean 三个 split。"""

    split_seeds = {
        "validation": spec.seed + 1,
        "test": spec.seed + 2,
        "external_clean": spec.seed + 3,
    }
    split_counts = {
        "validation": spec.validation_count,
        "test": spec.test_count,
        "external_clean": spec.external_count,
    }

    for split, count in split_counts.items():
        paths = cache_paths(cache_dir)
        reflectance_path = paths[f"{split}_reflectance"]
        thickness_path = paths[f"{split}_thickness"]

        if reflectance_path.exists() and thickness_path.exists():
            safe_print(f"  {split}: 文件已存在，跳过")
            continue

        safe_print(f"  生成 {split}: {count:,} 个样本 ...")
        seed = split_seeds[split]

        reflectance = np.lib.format.open_memmap(
            str(reflectance_path), mode="w+", dtype=np.float32,
            shape=(count, WAVELENGTH_POINTS)
        )
        thickness = np.lib.format.open_memmap(
            str(thickness_path), mode="w+", dtype=np.float32,
            shape=(count, LAYERS)
        )

        generator = np.random.default_rng(seed)
        started = time.perf_counter()
        for start in range(0, count, generation_batch):
            end = min(count, start + generation_batch)
            thickness_chunk = generator.uniform(
                THICKNESS_MIN_NM, THICKNESS_MAX_NM, size=(end - start, LAYERS)
            ).astype(np.float32)
            with torch.inference_mode():
                spectrum_chunk = (
                    reflectance_tmm(
                        wavelength,
                        torch.from_numpy(thickness_chunk).to(device),
                        n_profiles,
                    )
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )
            reflectance[start:end] = spectrum_chunk
            thickness[start:end] = thickness_chunk

            if end == count or end % (generation_batch * 20) == 0:
                safe_print(f"    {split}: {end}/{count}")

        reflectance.flush()
        thickness.flush()
        elapsed = time.perf_counter() - started
        safe_print(f"  {split} 完成 ({elapsed:.0f}s)")


# ═══════════════════════════════════════════════════════════════
# 主入口
# ═══════════════════════════════════════════════════════════════

def main():
    # ── 参数 ──
    cache_dir = PACKAGE_ROOT / "data_cache_10layer_v1_10M"
    seed = 5101
    generation_batch = 4096
    train_count = 10_000_000
    validation_count = 5_000
    test_count = 10_000
    external_count = 5_000

    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)

    safe_print("=" * 60)
    safe_print(f"恢复 10M 数据集生成")
    safe_print(f"缓存目录: {cache_dir}")
    safe_print(f"设备: {device}")
    safe_print(f"generation_batch: {generation_batch}")
    safe_print("=" * 60)

    # ── 构建物理模型 ──
    safe_print("\n[1/4] 加载材料并构建折射率 profile ...")
    wavelength_np = np.linspace(
        WAVELENGTH_MIN_NM, WAVELENGTH_MAX_NM, WAVELENGTH_POINTS,
        dtype=np.float32
    )
    wavelength = torch.from_numpy(wavelength_np).to(device)
    n_profiles = build_n_profiles(wavelength_np, device)
    safe_print(f"  n_profiles shape: {n_profiles.shape}")

    # ── 恢复 train split ──
    safe_print(f"\n[2/4] 恢复 train split ({train_count:,} 总样本) ...")
    spec = DataSpec(
        train_count=train_count,
        validation_count=validation_count,
        test_count=test_count,
        external_count=external_count,
        seed=seed,
        generation_batch=generation_batch,
    )

    resumed_from = resume_train_split(
        cache_dir=cache_dir,
        seed=seed,
        generation_batch=generation_batch,
        wavelength=wavelength,
        n_profiles=n_profiles,
        device=device,
    )

    # ── 生成 validation / test / external_clean ──
    safe_print(f"\n[3/4] 生成 validation ({validation_count:,}), "
               f"test ({test_count:,}), external_clean ({external_count:,}) ...")
    generate_remaining_splits(
        cache_dir=cache_dir,
        spec=spec,
        wavelength=wavelength,
        n_profiles=n_profiles,
        device=device,
        generation_batch=min(generation_batch, 512),  # 小 split 用小 batch
    )

    # ── 写 manifest ──
    safe_print(f"\n[4/4] 写 dataset_manifest.json ...")
    expected = expected_cache_manifest(spec)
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

    # ── 验证 ──
    safe_print("\n" + "=" * 60)
    safe_print("生成完成！验证各文件 shape：")
    for key, path in cache_paths(cache_dir).items():
        if key != "manifest" and path.exists():
            arr = np.load(str(path), mmap_mode="r")
            safe_print(f"  {path.name}: {arr.shape}  ({path.stat().st_size / 1024**3:.2f} GB)")

    safe_print("\n✅ 数据集生成完毕，可以开始训练。")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        safe_print(f"\n❌ 失败: {e}")
        traceback.print_exc()
        sys.exit(1)
