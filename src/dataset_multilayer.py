"""生成 Air / SiO2 / TiO2 / Si 双层膜仿真数据。"""

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from materials import MATERIAL_FILE_MAP, default_material_dir, get_k_clamp_events, load_material_nk, reset_k_clamp_events, split_complex_nk
from tmm import default_wavelength
from tmm_multilayer import air_sio2_tio2_si_reflectance
from tmm_multilayer import air_sio2_tio2_si_reflectance_dispersion


def generate_multilayer_dataset(
    output_dir,
    num_samples=10000,
    num_points=512,
    d1_min=50.0,
    d1_max=500.0,
    d2_min=50.0,
    d2_max=500.0,
    seed=42,
    n_tio2=2.4,
    k_tio2=0.0,
    use_material_files=False,
    material_dir=None,
):
    """生成双层膜数据集，标签顺序固定为 [d_SiO2, d_TiO2]。

    输出数组形状：
        spectra: [num_samples, num_points]
        thickness: [num_samples, 2]
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # d1 对应 SiO2 厚度，d2 对应 TiO2 厚度。
    # 每个样本随机生成一组 [d_SiO2, d_TiO2]，单位都是 nm。
    d1 = rng.uniform(d1_min, d1_max, size=(num_samples, 1)).astype(np.float32)
    d2 = rng.uniform(d2_min, d2_max, size=(num_samples, 1)).astype(np.float32)
    thickness = np.concatenate([d1, d2], axis=1).astype(np.float32)
    # wavelength 是 TMM 的横轴，默认 400-900 nm，共 num_points 个采样点。
    wavelength = default_wavelength(num_points=num_points)

    with torch.no_grad():
        if use_material_files:
            # 正式实验推荐走这里：从 materials 文件夹读取 n/k 表，再插值到 400-900 nm 的 512 个波长点。
            material_dir = Path(material_dir) if material_dir is not None else default_material_dir()
            reset_k_clamp_events()
            print("Material source: using materials/*.txt n/k files.")
            print("Constant fallback: False")
            print(f"wavelength range: {float(wavelength.min()):g}-{float(wavelength.max()):g} nm")
            print("interpolation method: cubic")
            for name in ["SiO2", "TiO2-Rutile", "Si"]:
                print(f"material file {name}: {material_dir / MATERIAL_FILE_MAP[name]}")
            nk_sio2 = split_complex_nk(load_material_nk("SiO2", wavelength, material_dir))
            nk_tio2 = split_complex_nk(load_material_nk("TiO2-Rutile", wavelength, material_dir))
            nk_si = split_complex_nk(load_material_nk("Si", wavelength, material_dir))
            print(f"k clamp occurred: {bool(get_k_clamp_events())}")
            spectra = air_sio2_tio2_si_reflectance_dispersion(
                wavelength,
                torch.from_numpy(thickness),
                nk_sio2,
                nk_tio2,
                nk_si,
            ).cpu().numpy().astype(np.float32)
        else:
            # 快速 demo 走这里：TiO2 使用常数折射率，SiO2 和 Si 使用 tmm_multilayer.py 里的默认值。
            print("WARNING: using constant refractive index fallback, not material n/k files.")
            spectra = air_sio2_tio2_si_reflectance(
                wavelength,
                torch.from_numpy(thickness),
                n_tio2=n_tio2,
                k_tio2=k_tio2,
            ).cpu().numpy().astype(np.float32)

    # 数据划分为 70% 训练、15% 验证、15% 测试。
    train_idx, temp_idx = train_test_split(np.arange(num_samples), test_size=0.3, random_state=seed)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, random_state=seed)

    # 同时保存完整数组和已经划分好的 npz，训练脚本直接读取 train/val/test 即可。
    np.save(output_dir / "wavelength.npy", wavelength.cpu().numpy().astype(np.float32))
    np.save(output_dir / "spectra.npy", spectra)
    np.save(output_dir / "thickness.npy", thickness)
    np.savez(output_dir / "train.npz", spectra=spectra[train_idx], thickness=thickness[train_idx])
    np.savez(output_dir / "val.npz", spectra=spectra[val_idx], thickness=thickness[val_idx])
    np.savez(output_dir / "test.npz", spectra=spectra[test_idx], thickness=thickness[test_idx])
    return spectra, thickness


def main():
    parser = argparse.ArgumentParser(description="生成 Air / SiO2 / TiO2 / Si 双层膜仿真数据。")
    parser.add_argument("--output-dir", type=str, default="data/bilayer")
    parser.add_argument("--num-samples", type=int, default=10000)
    parser.add_argument("--num-points", type=int, default=512)
    parser.add_argument("--d1-min", type=float, default=50.0)
    parser.add_argument("--d1-max", type=float, default=500.0)
    parser.add_argument("--d2-min", type=float, default=50.0)
    parser.add_argument("--d2-max", type=float, default=500.0)
    parser.add_argument("--n-tio2", type=float, default=2.4)
    parser.add_argument("--k-tio2", type=float, default=0.0)
    parser.add_argument("--use-material-files", action="store_true", help="使用 materials 文件夹中的 n/k 表。")
    parser.add_argument("--material-dir", type=str, default="materials")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    spectra, thickness = generate_multilayer_dataset(
        output_dir=args.output_dir,
        num_samples=args.num_samples,
        num_points=args.num_points,
        d1_min=args.d1_min,
        d1_max=args.d1_max,
        d2_min=args.d2_min,
        d2_max=args.d2_max,
        n_tio2=args.n_tio2,
        k_tio2=args.k_tio2,
        use_material_files=args.use_material_files,
        material_dir=args.material_dir,
        seed=args.seed,
    )
    print(f"已保存 {len(thickness)} 条双层膜样本到 {args.output_dir}")
    print(f"光谱数组形状: {spectra.shape}, 厚度标签形状: {thickness.shape}")


if __name__ == "__main__":
    main()
