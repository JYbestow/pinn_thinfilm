"""正入射条件下 Air / SiO2 / Si 单层膜的传递矩阵正向模型。

所有长度单位都是 nm。这里使用 PyTorch 的复数张量计算，
因此 PINN 里的光谱重构损失可以对预测厚度反向传播。
"""

import torch


def single_layer_reflectance(wavelength, thickness):
    """计算 Air / SiO2 / Si 单层膜的反射率光谱。

    参数:
        wavelength: 形状为 [num_points]，单位 nm。
        thickness: 形状为 [batch_size, 1] 或 [batch_size]，
            表示 SiO2 膜厚，单位 nm。

    返回:
        反射率张量，形状为 [batch_size, num_points]。
    """
    if not torch.is_tensor(wavelength):
        wavelength = torch.tensor(wavelength, dtype=torch.float32)
    if not torch.is_tensor(thickness):
        thickness = torch.tensor(thickness, dtype=torch.float32)

    # 统一放到 thickness 所在设备上，保证 CPU/GPU 张量不混用。
    device = thickness.device
    wavelength = wavelength.to(device=device, dtype=torch.float32).view(1, -1)
    thickness = thickness.to(device=device, dtype=torch.float32).view(-1, 1)

    # 三层介质的复折射率。这里 Si 有很小的消光系数 k。
    n_air = torch.tensor(1.0 + 0.0j, device=device, dtype=torch.complex64)
    n_film = torch.tensor(1.46 + 0.0j, device=device, dtype=torch.complex64)
    n_sub = torch.tensor(3.8 + 0.02j, device=device, dtype=torch.complex64)

    # 正入射下两个界面的 Fresnel 反射系数。
    r01 = (n_air - n_film) / (n_air + n_film)
    r12 = (n_film - n_sub) / (n_film + n_sub)

    # 单层膜相位厚度 beta = 2*pi*n*d/lambda。
    phase = 2.0 * torch.pi * n_film * thickness.to(torch.complex64) / wavelength.to(torch.complex64)
    exp_term = torch.exp(2.0j * phase)

    # 单层膜等效反射系数，再取模平方得到反射率 R。
    r = (r01 + r12 * exp_term) / (1.0 + r01 * r12 * exp_term)
    return torch.abs(r) ** 2


def single_layer_reflectance_dispersion(wavelength, thickness, n_film, k_film, n_sub, k_sub):
    """使用随波长变化的 n(lambda), k(lambda) 计算单层膜反射率。"""
    if not torch.is_tensor(wavelength):
        wavelength = torch.tensor(wavelength, dtype=torch.float32)
    if not torch.is_tensor(thickness):
        thickness = torch.tensor(thickness, dtype=torch.float32)

    device = thickness.device
    wavelength = wavelength.to(device=device, dtype=torch.float32).view(1, -1)
    thickness = thickness.to(device=device, dtype=torch.float32).view(-1, 1)
    n_film = torch.as_tensor(n_film, device=device, dtype=torch.float32).view(1, -1)
    k_film = torch.as_tensor(k_film, device=device, dtype=torch.float32).view(1, -1)
    n_sub = torch.as_tensor(n_sub, device=device, dtype=torch.float32).view(1, -1)
    k_sub = torch.as_tensor(k_sub, device=device, dtype=torch.float32).view(1, -1)

    n_air = torch.tensor(1.0 + 0.0j, device=device, dtype=torch.complex64)
    n1 = n_film.to(torch.complex64) + 1.0j * k_film.to(torch.complex64)
    n2 = n_sub.to(torch.complex64) + 1.0j * k_sub.to(torch.complex64)

    r01 = (n_air - n1) / (n_air + n1)
    r12 = (n1 - n2) / (n1 + n2)
    phase = 2.0 * torch.pi * n1 * thickness.to(torch.complex64) / wavelength.to(torch.complex64)
    exp_term = torch.exp(2.0j * phase)
    r = (r01 + r12 * exp_term) / (1.0 + r01 * r12 * exp_term)
    return torch.abs(r) ** 2


def default_wavelength(num_points=512, start=400.0, stop=900.0, device=None):
    """生成默认波长采样点，单位 nm。"""
    return torch.linspace(start, stop, num_points, dtype=torch.float32, device=device)
