"""材料折射率文件读取与插值。

材料文件格式参考 measure 文件夹中的 txt：

Wavelength(nm)    n    k
400               ...  ...
"""

from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import CubicSpline


def load_nk_table(path):
    """读取三列材料表：[wavelength_nm, n, k]。"""
    data = np.genfromtxt(path, skip_header=1)
    data = data[~np.isnan(data).any(axis=1)]
    return data[:, 0].astype(np.float32), data[:, 1].astype(np.float32), data[:, 2].astype(np.float32)


def interpolate_nk(path, wavelength, method="cubic"):
    """把材料表插值到目标波长网格上。"""
    if torch.is_tensor(wavelength):
        wavelength_np = wavelength.detach().cpu().numpy().astype(np.float32)
        device = wavelength.device
    else:
        wavelength_np = np.asarray(wavelength, dtype=np.float32)
        device = None

    wl, n, k = load_nk_table(path)
    if wavelength_np.min() < wl.min() or wavelength_np.max() > wl.max():
        raise ValueError(
            f"{path} 的波长范围是 {wl.min():.1f}-{wl.max():.1f} nm，"
            f"不能覆盖目标范围 {wavelength_np.min():.1f}-{wavelength_np.max():.1f} nm。"
        )

    if method == "cubic":
        n_interp = CubicSpline(wl, n)(wavelength_np).astype(np.float32)
        k_interp = CubicSpline(wl, k)(wavelength_np).astype(np.float32)
    elif method == "linear":
        n_interp = np.interp(wavelength_np, wl, n).astype(np.float32)
        k_interp = np.interp(wavelength_np, wl, k).astype(np.float32)
    else:
        raise ValueError(f"未知插值方法: {method}")
    n_tensor = torch.from_numpy(n_interp)
    k_tensor = torch.from_numpy(k_interp)
    if device is not None:
        n_tensor = n_tensor.to(device)
        k_tensor = k_tensor.to(device)
    return n_tensor, k_tensor


def default_material_dir():
    """默认材料目录：项目同级的 measure 文件夹。"""
    return Path(__file__).resolve().parents[2] / "measure"
