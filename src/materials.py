"""材料折射率文件读取与插值。

默认从仓库根目录下的 materials/ 读取材料数据，例如：

materials/SiO2.txt
materials/Si.txt
materials/TiO2-Rutile.txt

材料文件格式为三列：

Wavelength(nm)    n    k
400               ...  ...
"""

import warnings
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import CubicSpline


MATERIAL_FILE_MAP = {
    "SiO2": "SiO2.txt",
    "Si": "Si.txt",
    "TiO2": "TiO2-Rutile.txt",
    "TiO2-Rutile": "TiO2-Rutile.txt",
}

K_CLAMP_EVENTS = []


def project_root():
    """返回仓库根目录。"""
    return Path(__file__).resolve().parents[1]


def default_material_dir():
    """默认材料目录：仓库内部的 materials 文件夹。"""
    return project_root() / "materials"


def reset_k_clamp_events():
    K_CLAMP_EVENTS.clear()


def get_k_clamp_events():
    return list(K_CLAMP_EVENTS)


def load_nk_table(path):
    """读取三列材料表：[wavelength_nm, n, k]。"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"找不到材料文件: {path}\n"
            "请将材料折射率 txt 文件放入仓库内 materials/ 目录，"
            "或使用 --material-dir 指定材料文件所在目录。"
        )
    # 材料文件来自折射率数据库，通常第一行是表头：
    # Wavelength(nm)    n    k
    # 这里用 genfromtxt 读入数值列，并跳过第一行表头。
    data = np.genfromtxt(path, skip_header=1)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    # 有些 txt 文件中可能有空行或非数值行，读进来会变成 NaN；
    # 这里把这些行删掉，避免后面的插值函数报错。
    data = data[~np.isnan(data).any(axis=1)]
    if data.shape[1] < 3:
        raise ValueError(f"材料文件格式错误: {path}，应至少包含三列 wavelength, n, k。")
    return data[:, 0].astype(np.float32), data[:, 1].astype(np.float32), data[:, 2].astype(np.float32)


def _prepare_wavelength(wavelength):
    if torch.is_tensor(wavelength):
        return wavelength.detach().cpu().numpy().astype(np.float32), wavelength.device
    return np.asarray(wavelength, dtype=np.float32), None


def _interpolate_table(path, wavelength, method="cubic", material_name=None):
    """把材料表插值到目标波长网格上，返回 n_tensor, k_tensor。"""
    wavelength_np, device = _prepare_wavelength(wavelength)
    wl, n, k = load_nk_table(path)

    if wavelength_np.min() < wl.min() or wavelength_np.max() > wl.max():
        warnings.warn(
            f"{path} 的波长范围是 {wl.min():.1f}-{wl.max():.1f} nm，"
            f"目标范围是 {wavelength_np.min():.1f}-{wavelength_np.max():.1f} nm。"
            "当前将进行外推，请检查材料数据是否覆盖实验波长范围。",
            UserWarning,
            stacklevel=2,
        )

    if method == "cubic":
        # cubic spline 会分别拟合 n(lambda) 和 k(lambda)，
        # 再在目标 wavelength_np 网格上取值。这样 TMM 在 512 个波长点
        # 上都能拿到连续材料色散 N(lambda)=n+i*k。
        n_interp = CubicSpline(wl, n)(wavelength_np).astype(np.float32)
        k_interp = CubicSpline(wl, k)(wavelength_np).astype(np.float32)
    elif method == "linear":
        n_interp = np.interp(wavelength_np, wl, n).astype(np.float32)
        k_interp = np.interp(wavelength_np, wl, k).astype(np.float32)
    else:
        raise ValueError(f"未知插值方法: {method}")

    min_k = float(np.nanmin(k_interp))
    if min_k < 0.0:
        event = {
            "material_name": material_name or Path(path).stem,
            "path": str(Path(path)),
            "min_k_before_clamp": min_k,
            "wavelength_min_nm": float(wavelength_np.min()),
            "wavelength_max_nm": float(wavelength_np.max()),
            "interpolation_method": method,
        }
        K_CLAMP_EVENTS.append(event)
        if min_k < -1e-8:
            warnings.warn(
                "Material k was negative after interpolation and has been clamped to non-negative values: "
                f"material={event['material_name']}, min_k={min_k:.6g}, "
                f"wavelength_range={event['wavelength_min_nm']:.1f}-{event['wavelength_max_nm']:.1f} nm",
                UserWarning,
                stacklevel=2,
            )
        k_interp = np.clip(k_interp, 0.0, None).astype(np.float32)

    n_tensor = torch.from_numpy(n_interp)
    k_tensor = torch.from_numpy(k_interp)
    if device is not None:
        n_tensor = n_tensor.to(device)
        k_tensor = k_tensor.to(device)
    return n_tensor, k_tensor


def interpolate_nk(path, wavelength, method="cubic"):
    """兼容旧调用：直接根据文件路径返回 n(lambda), k(lambda)。"""
    return _interpolate_table(path, wavelength, method=method)


def load_material_nk(material_name, wavelength_grid, material_dir="materials", method="cubic"):
    """读取材料并返回复折射率 N(lambda)=n(lambda)+1j*k(lambda)。

    material_name 支持：
    Air, SiO2, Si, TiO2, TiO2-Rutile
    """
    if material_name == "Air":
        if torch.is_tensor(wavelength_grid):
            return torch.ones_like(wavelength_grid, dtype=torch.complex64)
        return torch.ones_like(torch.as_tensor(wavelength_grid, dtype=torch.float32), dtype=torch.complex64)

    if material_name not in MATERIAL_FILE_MAP:
        supported = ", ".join(["Air", *MATERIAL_FILE_MAP.keys()])
        raise ValueError(f"未知材料: {material_name}。支持材料: {supported}")

    material_dir = Path(material_dir)
    path = material_dir / MATERIAL_FILE_MAP[material_name]
    n, k = _interpolate_table(path, wavelength_grid, method=method, material_name=material_name)
    return n.to(torch.complex64) + 1.0j * k.to(torch.complex64)


def split_complex_nk(complex_n):
    """把复折射率 N 拆成 n 和 k 两个实数张量，兼容旧的 TMM 调用。"""
    return complex_n.real.float(), complex_n.imag.float()
