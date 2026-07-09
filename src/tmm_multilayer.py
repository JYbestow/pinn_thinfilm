"""垂直入射、s 波、光滑界面的相干多层膜 TMM。

矩阵顺序：
M = I0 * P1 * I1 * P2 * ... * PN * IN

其中界面矩阵：
r = (N1 - N2) / (N1 + N2)
t = 2*N1 / (N1 + N2)
I = 1/t * [[1, r], [r, 1]]

传播矩阵：
P = [[exp(-i*delta), 0], [0, exp(i*delta)]]
delta = 2*pi*N*d/lambda
"""

import torch


def _as_complex_profile(value, device, num_points):
    """把标量或 [num_points] 数组统一成 [1, num_points] 复数张量。"""
    tensor = torch.as_tensor(value, device=device, dtype=torch.complex64)
    if tensor.ndim == 0:
        # 常数折射率没有波长维度，需要复制到每个波长点。
        tensor = tensor.view(1, 1).expand(1, num_points)
    else:
        # 材料表插值得到的 n(lambda)、k(lambda) 已经有波长维度。
        tensor = tensor.view(1, -1)
    return tensor


def _matmul2(a, b):
    """批量 2x2 矩阵乘法，矩阵元素形状为 [batch, num_points]。"""
    a11, a12, a21, a22 = a
    b11, b12, b21, b22 = b
    return (
        a11 * b11 + a12 * b21,
        a11 * b12 + a12 * b22,
        a21 * b11 + a22 * b21,
        a21 * b12 + a22 * b22,
    )


def _interface_matrix(n1, n2, batch_size):
    """界面矩阵 I。

    这里使用光滑界面、垂直入射、s 波的 Fresnel 系数：
    r = (N1 - N2) / (N1 + N2)
    t = 2*N1 / (N1 + N2)
    """
    r = (n1 - n2) / (n1 + n2)
    t = 2.0 * n1 / (n1 + n2)
    # n1、n2 的形状是 [1, num_points]，这里扩展到 [batch_size, num_points]，
    # 方便后续每个样本、每个波长点一起并行计算。
    one = torch.ones((batch_size, n1.shape[1]), device=n1.device, dtype=torch.complex64)
    return one / t, r / t, r / t, one / t


def _right_multiply_propagation(matrix, n_layer, d_layer, wavelength):
    """右乘传播矩阵 P。

    传播矩阵描述光在某一层薄膜内部传播产生的相位延迟：
    delta = 2*pi*N*d/lambda。
    """
    m11, m12, m21, m22 = matrix
    # delta 是光在当前膜层中传播一趟积累的相位。
    # d_layer 形状为 [batch_size, 1]，wavelength 形状为 [1, num_points]，
    # PyTorch 会自动广播成 [batch_size, num_points]。
    delta = 2.0 * torch.pi * n_layer * d_layer.to(torch.complex64) / wavelength.to(torch.complex64)
    p_forward = torch.exp(-1.0j * delta)
    p_backward = torch.exp(1.0j * delta)
    return m11 * p_forward, m12 * p_backward, m21 * p_forward, m22 * p_backward


def coherent_multilayer_reflectance(wavelength, thickness, n_list):
    """通用多层膜反射率。

    参数:
        wavelength: [num_points]，单位 nm。
        thickness: [batch_size, num_layers]，只包含薄膜层厚度，不含空气和衬底。
        n_list: 长度为 num_layers + 2。
            n_list[0] 是入射介质，n_list[-1] 是衬底，中间是各薄膜层。
            每个元素可以是复数标量，也可以是 [num_points] 的复数数组。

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
    batch_size, num_layers = thickness.shape
    num_points = wavelength.shape[1]

    if len(n_list) != num_layers + 2:
        raise ValueError("n_list 长度必须等于薄膜层数 + 2，即包含入射介质和衬底。")

    # 把每一层的复折射率都整理成统一形状，后面矩阵计算就不需要区分
    # “常数折射率”和“随波长变化的折射率”。
    n_profiles = [_as_complex_profile(n, device, num_points) for n in n_list]
    one = torch.ones((batch_size, num_points), device=device, dtype=torch.complex64)
    zero = torch.zeros((batch_size, num_points), device=device, dtype=torch.complex64)
    matrix = (one, zero, zero, one)

    for layer_idx in range(num_layers):
        # 每一层薄膜前面都有一个界面矩阵，再乘这一层内部的传播矩阵。
        # 对双层膜来说，这个循环依次处理 Air/SiO2 和 SiO2/TiO2 两个界面，
        # 以及 SiO2、TiO2 两层膜内传播。
        interface = _interface_matrix(n_profiles[layer_idx], n_profiles[layer_idx + 1], batch_size)
        matrix = _matmul2(matrix, interface)

        # d_layer 是当前膜层厚度，形状 [batch_size, 1]；
        # n_profiles[layer_idx + 1] 是当前膜层折射率，形状 [1, num_points]。
        # 两者相乘后得到每个样本、每个波长点的相位。
        d_layer = thickness[:, layer_idx].view(-1, 1)
        matrix = _right_multiply_propagation(matrix, n_profiles[layer_idx + 1], d_layer, wavelength)

    # 最后还要乘最后一层薄膜到衬底的界面矩阵，例如 TiO2/Si。
    final_interface = _interface_matrix(n_profiles[-2], n_profiles[-1], batch_size)
    matrix = _matmul2(matrix, final_interface)

    m11, _, m21, _ = matrix
    # 按当前矩阵定义，总反射系数取 M[1,0] / M[0,0]。
    r_total = m21 / m11
    return torch.abs(r_total) ** 2


def complex_n(n, k):
    """由 n 和 k 得到复折射率 N = n + i*k。"""
    return torch.as_tensor(n, dtype=torch.complex64) + 1.0j * torch.as_tensor(k, dtype=torch.complex64)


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
    """Air / SiO2 / TiO2 / Si 双层膜反射率，常数 n/k fallback。"""
    n_list = [
        1.0 + 0.0j,
        complex(n_sio2, k_sio2),
        complex(n_tio2, k_tio2),
        complex(n_si, k_si),
    ]
    return coherent_multilayer_reflectance(wavelength, thickness, n_list)


def air_sio2_tio2_si_reflectance_dispersion(wavelength, thickness, nk_sio2, nk_tio2, nk_si):
    """Air / SiO2 / TiO2 / Si 双层膜反射率，使用材料表 n(lambda), k(lambda)。"""
    n_sio2, k_sio2 = nk_sio2
    n_tio2, k_tio2 = nk_tio2
    n_si, k_si = nk_si
    n_list = [
        1.0 + 0.0j,
        complex_n(n_sio2, k_sio2),
        complex_n(n_tio2, k_tio2),
        complex_n(n_si, k_si),
    ]
    return coherent_multilayer_reflectance(wavelength, thickness, n_list)
