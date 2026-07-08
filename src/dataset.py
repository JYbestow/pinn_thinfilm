"""用单层膜 TMM 正向模型生成仿真光谱数据。"""

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from tmm import default_wavelength, single_layer_reflectance


def add_gaussian_noise(spectra, noise_level, seed=None):
    """给光谱加入高斯噪声，并把结果截断到 [0, 1]。

    noise_level=0.01 表示噪声标准差为 1% 反射率。
    """
    rng = np.random.default_rng(seed)
    noisy = spectra + rng.normal(0.0, noise_level, size=spectra.shape).astype(np.float32)
    return np.clip(noisy, 0.0, 1.0)


def generate_dataset(
    output_dir,
    num_samples=10000,
    num_points=512,
    d_min=50.0,
    d_max=500.0,
    seed=42,
    noise_level=0.0,
):
    """生成 spectra.npy、thickness.npy，以及 train/val/test 划分文件。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)

    # 在给定范围内均匀随机采样 SiO2 膜厚。
    thickness = rng.uniform(d_min, d_max, size=(num_samples, 1)).astype(np.float32)
    wavelength = default_wavelength(num_points=num_points)

    # 用 TMM 正向模型生成每个膜厚对应的反射率光谱。
    with torch.no_grad():
        spectra = single_layer_reflectance(wavelength, torch.from_numpy(thickness)).cpu().numpy().astype(np.float32)

    if noise_level > 0:
        spectra = add_gaussian_noise(spectra, noise_level=noise_level, seed=seed + 1)

    # 数据集划分比例：训练集 70%，验证集 15%，测试集 15%。
    train_idx, temp_idx = train_test_split(np.arange(num_samples), test_size=0.3, random_state=seed)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, random_state=seed)

    np.save(output_dir / "wavelength.npy", wavelength.cpu().numpy().astype(np.float32))
    np.save(output_dir / "spectra.npy", spectra)
    np.save(output_dir / "thickness.npy", thickness)
    np.savez(output_dir / "train.npz", spectra=spectra[train_idx], thickness=thickness[train_idx])
    np.savez(output_dir / "val.npz", spectra=spectra[val_idx], thickness=thickness[val_idx])
    np.savez(output_dir / "test.npz", spectra=spectra[test_idx], thickness=thickness[test_idx])
    return spectra, thickness


def main():
    parser = argparse.ArgumentParser(description="生成 Air/SiO2/Si 单层膜仿真光谱。")
    parser.add_argument("--output-dir", type=str, default="data")
    parser.add_argument("--num-samples", type=int, default=10000)
    parser.add_argument("--num-points", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise-level", type=float, default=0.0)
    args = parser.parse_args()

    spectra, thickness = generate_dataset(
        output_dir=args.output_dir,
        num_samples=args.num_samples,
        num_points=args.num_points,
        seed=args.seed,
        noise_level=args.noise_level,
    )
    print(f"已保存 {len(thickness)} 条样本到 {args.output_dir}")
    print(f"光谱数组形状: {spectra.shape}, 厚度数组形状: {thickness.shape}")


if __name__ == "__main__":
    main()
