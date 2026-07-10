"""用单层膜 TMM 正向模型生成仿真光谱数据。"""

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from materials import MATERIAL_FILE_MAP, default_material_dir, get_k_clamp_events, load_material_nk, reset_k_clamp_events, split_complex_nk
from tmm import default_wavelength, single_layer_reflectance
from tmm import single_layer_reflectance_dispersion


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
    use_material_files=False,
    material_dir=None,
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
        if use_material_files:
            material_dir = Path(material_dir) if material_dir is not None else default_material_dir()
            reset_k_clamp_events()
            print("Material source: using materials/*.txt n/k files.")
            print("Constant fallback: False")
            print(f"wavelength range: {float(wavelength.min()):g}-{float(wavelength.max()):g} nm")
            print("interpolation method: cubic")
            for name in ["SiO2", "Si"]:
                print(f"material file {name}: {material_dir / MATERIAL_FILE_MAP[name]}")
            n_sio2, k_sio2 = split_complex_nk(load_material_nk("SiO2", wavelength, material_dir))
            n_si, k_si = split_complex_nk(load_material_nk("Si", wavelength, material_dir))
            print(f"k clamp occurred: {bool(get_k_clamp_events())}")
            spectra = single_layer_reflectance_dispersion(
                wavelength,
                torch.from_numpy(thickness),
                n_sio2,
                k_sio2,
                n_si,
                k_si,
            ).cpu().numpy().astype(np.float32)
        else:
            print("WARNING: using constant refractive index fallback, not material n/k files.")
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
    parser.add_argument("--use-material-files", action="store_true", help="使用 materials 文件夹中的 n/k 表。")
    parser.add_argument("--material-dir", type=str, default="materials")
    args = parser.parse_args()

    spectra, thickness = generate_dataset(
        output_dir=args.output_dir,
        num_samples=args.num_samples,
        num_points=args.num_points,
        seed=args.seed,
        noise_level=args.noise_level,
        use_material_files=args.use_material_files,
        material_dir=args.material_dir,
    )
    print(f"已保存 {len(thickness)} 条样本到 {args.output_dir}")
    print(f"光谱数组形状: {spectra.shape}, 厚度数组形状: {thickness.shape}")


if __name__ == "__main__":
    main()
