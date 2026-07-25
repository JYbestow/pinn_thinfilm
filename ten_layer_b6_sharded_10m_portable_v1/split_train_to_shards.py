"""将 10M train memmap 拆成 10 个 shard，每个约 1M 样本 (7.6GB)。
读取和写入都是顺序的，磁盘友好，预计 10-20 分钟完成。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parent
CACHE_DIR = PACKAGE_ROOT / "data_cache_10layer_v1_10M"
SHARDS_DIR = PACKAGE_ROOT / "data_cache_10layer_v1_10M_shards"

N_SHARDS = 10
BATCH_SIZE = 50000  # 每次读 5 万行，内存友好


def main():
    reflectance_path = CACHE_DIR / "train_reflectance.npy"
    thickness_path = CACHE_DIR / "train_thickness_nm.npy"

    if not reflectance_path.exists() or not thickness_path.exists():
        print(f"找不到 10M 数据文件于 {CACHE_DIR}")
        sys.exit(1)

    r = np.load(str(reflectance_path), mmap_mode="r")
    t = np.load(str(thickness_path), mmap_mode="r")

    total = r.shape[0]
    wavelength_points = r.shape[1]
    layers = t.shape[1]
    per_shard = total // N_SHARDS

    print(f"总样本: {total:,}")
    print(f"每 shard: {per_shard:,} 样本")
    print(f"Reflectance: {r.shape}, Thickness: {t.shape}")
    print(f"Shard reflectance 大小: {per_shard * wavelength_points * 4 / 1024**3:.1f} GB")
    print(f"输出目录: {SHARDS_DIR}")

    SHARDS_DIR.mkdir(parents=True, exist_ok=True)

    for shard_idx in range(N_SHARDS):
        start = shard_idx * per_shard
        end = (shard_idx + 1) * per_shard if shard_idx < N_SHARDS - 1 else total
        shard_dir = SHARDS_DIR / f"shard_{shard_idx:02d}"
        shard_dir.mkdir(exist_ok=True)

        r_out = shard_dir / "reflectance.npy"
        t_out = shard_dir / "thickness_nm.npy"

        if r_out.exists() and t_out.exists():
            print(f"  shard_{shard_idx:02d}: 已存在，跳过")
            continue

        n_samples = end - start
        print(f"  shard_{shard_idx:02d}: rows [{start:,}, {end:,}) 共 {n_samples:,} 样本 ...", end="", flush=True)

        r_shard = np.zeros((n_samples, wavelength_points), dtype=np.float32)
        t_shard = np.zeros((n_samples, layers), dtype=np.float32)

        for chunk_start in range(0, n_samples, BATCH_SIZE):
            chunk_end = min(n_samples, chunk_start + BATCH_SIZE)
            r_shard[chunk_start:chunk_end] = r[start + chunk_start : start + chunk_end]
            t_shard[chunk_start:chunk_end] = t[start + chunk_start : start + chunk_end]

        np.save(str(r_out), r_shard)
        np.save(str(t_out), t_shard)
        print(f" 完成 ({r_out.stat().st_size / 1024**3:.1f} GB + {t_out.stat().st_size / 1024**2:.0f} MB)")

    print("\n✅ 拆分完毕。")


if __name__ == "__main__":
    main()
