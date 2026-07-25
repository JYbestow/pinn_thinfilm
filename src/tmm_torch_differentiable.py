"""Differentiable PyTorch normal-incidence coherent TMM."""

import torch


def reflectance_normal_incidence_torch(wavelength_nm, thickness_nm, n_profiles):
    """Return differentiable reflectance R for a batch of multilayer stacks.

    Args:
        wavelength_nm: [P] wavelengths in nm.
        thickness_nm: [B, L] layer thicknesses in nm.
        n_profiles: [L+2, P] complex refractive indices. With this
            characteristic-matrix convention, absorbing media use n - i*k
            when source data provides a positive extinction coefficient k.
    """
    if not torch.is_tensor(wavelength_nm):
        wavelength_nm = torch.as_tensor(wavelength_nm)
    if not torch.is_tensor(thickness_nm):
        thickness_nm = torch.as_tensor(thickness_nm)
    if not torch.is_tensor(n_profiles):
        n_profiles = torch.as_tensor(n_profiles)

    device = thickness_nm.device
    n_profiles = n_profiles.to(device=device)
    if not torch.is_complex(n_profiles):
        n_profiles = n_profiles.to(torch.complex64)
    real_dtype = torch.float64 if n_profiles.dtype == torch.complex128 else torch.float32
    wavelength = wavelength_nm.to(device=device, dtype=real_dtype).view(1, -1)
    thickness = thickness_nm.to(device=device, dtype=real_dtype)

    batch, num_layers = thickness.shape
    num_points = wavelength.shape[1]
    if n_profiles.shape[0] != num_layers + 2:
        raise ValueError("n_profiles length must equal num_layers + 2")

    dtype = n_profiles.dtype
    one = torch.ones((batch, num_points), device=device, dtype=dtype)
    zero = torch.zeros((batch, num_points), device=device, dtype=dtype)
    m11, m12, m21, m22 = one, zero, zero, one
    wavelength_c = wavelength.to(dtype)

    for layer_idx in range(num_layers):
        n_layer = n_profiles[layer_idx + 1].view(1, -1)
        d_layer = thickness[:, layer_idx].view(-1, 1).to(dtype)
        delta = 2.0 * torch.pi * n_layer * d_layer / wavelength_c
        c = torch.cos(delta)
        s = torch.sin(delta)
        a11 = c
        a12 = 1j * s / n_layer
        a21 = 1j * n_layer * s
        a22 = c
        nm11 = m11 * a11 + m12 * a21
        nm12 = m11 * a12 + m12 * a22
        nm21 = m21 * a11 + m22 * a21
        nm22 = m21 * a12 + m22 * a22
        m11, m12, m21, m22 = nm11, nm12, nm21, nm22

    eta0 = n_profiles[0].view(1, -1)
    etas = n_profiles[-1].view(1, -1)
    numerator = eta0 * m11 + eta0 * etas * m12 - m21 - etas * m22
    denominator = eta0 * m11 + eta0 * etas * m12 + m21 + etas * m22
    r = numerator / denominator
    reflectance = torch.abs(r) ** 2
    return torch.nan_to_num(reflectance, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
