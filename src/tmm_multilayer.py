"""正入射多层膜 TMM 框架。

当前默认用于：
Air / SiO2 / TiO2 / Si
"""

import torch


def multilayer_reflectance(wavelength, thickness, layer_n, n_incident=1.0 + 0.0j, n_substrate=3.8 + 0.02j):
    """计算多层膜反射率。

    参数:
        wavelength: [num_points]，单位 nm。
        thickness: [batch_size, num_layers]，单位 nm。
        layer_n: 每个薄膜层的复折射率列表，例如 [1.46+0j, 2.4+0j]。
        n_incident: 入射介质复折射率。
        n_substrate: 衬底复折射率。

    返回:
        reflectance: [batch_size, num_points]
    """
    if not torch.is_tensor(wavelength):
        wavelength = torch.tensor(wavelength, dtype=torch.float32)
    if not torch.is_tensor(thickness):
        thickness = torch.tensor(thickness, dtype=torch.float32)

    device = thickness.device
    wavelength = wavelength.to(device=device, dtype=torch.float32).view(1, -1)
    thickness = thickness.to(device=device, dtype=torch.float32)

    batch_size = thickness.shape[0]
    num_points = wavelength.shape[1]

    # 正入射时光学导纳 eta 等于复折射率 n。
    eta0 = torch.as_tensor(n_incident, device=device, dtype=torch.complex64)
    etas = [torch.as_tensor(n, device=device, dtype=torch.complex64).view(1, -1) for n in layer_n]
    etas_sub = torch.as_tensor(n_substrate, device=device, dtype=torch.complex64).view(1, -1)

    m11 = torch.ones((batch_size, num_points), device=device, dtype=torch.complex64)
    m12 = torch.zeros((batch_size, num_points), device=device, dtype=torch.complex64)
    m21 = torch.zeros((batch_size, num_points), device=device, dtype=torch.complex64)
    m22 = torch.ones((batch_size, num_points), device=device, dtype=torch.complex64)

    for layer_idx, eta in enumerate(etas):
        d = thickness[:, layer_idx].view(-1, 1).to(torch.complex64)
        delta = 2.0 * torch.pi * eta * d / wavelength.to(torch.complex64)
        cos_delta = torch.cos(delta)
        sin_delta = torch.sin(delta)

        a11 = cos_delta
        a12 = 1.0j * sin_delta / eta
        a21 = 1.0j * eta * sin_delta
        a22 = cos_delta

        new_m11 = m11 * a11 + m12 * a21
        new_m12 = m11 * a12 + m12 * a22
        new_m21 = m21 * a11 + m22 * a21
        new_m22 = m21 * a12 + m22 * a22
        m11, m12, m21, m22 = new_m11, new_m12, new_m21, new_m22

    numerator = eta0 * m11 + eta0 * etas_sub * m12 - m21 - etas_sub * m22
    denominator = eta0 * m11 + eta0 * etas_sub * m12 + m21 + etas_sub * m22
    r = numerator / denominator
    return torch.abs(r) ** 2


def air_sio2_tio2_si_reflectance(
    wavelength,
    thickness,
    n_sio2=1.46,
    k_sio2=0.0,
    n_tio2=2.4,
    k_tio2=0.0,
    n_si=3.8,
    k_si=0.02,
):
    """Air / SiO2 / TiO2 / Si 双层膜反射率。"""
    layer_n = [complex(n_sio2, k_sio2), complex(n_tio2, k_tio2)]
    return multilayer_reflectance(
        wavelength=wavelength,
        thickness=thickness,
        layer_n=layer_n,
        n_incident=1.0 + 0.0j,
        n_substrate=complex(n_si, k_si),
    )


def air_sio2_tio2_si_reflectance_dispersion(wavelength, thickness, nk_sio2, nk_tio2, nk_si):
    """使用材料表插值得到的 n(lambda), k(lambda) 计算双层膜反射率。"""
    n_sio2, k_sio2 = nk_sio2
    n_tio2, k_tio2 = nk_tio2
    n_si, k_si = nk_si
    layer_n = [
        torch.as_tensor(n_sio2, dtype=torch.complex64) + 1.0j * torch.as_tensor(k_sio2, dtype=torch.complex64),
        torch.as_tensor(n_tio2, dtype=torch.complex64) + 1.0j * torch.as_tensor(k_tio2, dtype=torch.complex64),
    ]
    n_sub = torch.as_tensor(n_si, dtype=torch.complex64) + 1.0j * torch.as_tensor(k_si, dtype=torch.complex64)
    return multilayer_reflectance(
        wavelength=wavelength,
        thickness=thickness,
        layer_n=layer_n,
        n_incident=1.0 + 0.0j,
        n_substrate=n_sub,
    )
