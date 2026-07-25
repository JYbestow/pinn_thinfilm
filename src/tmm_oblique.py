"""Coherent oblique-incidence reflectance for multilayer thin films.

This module extends the project's normal-incidence transfer matrix convention
to scalar s/p polarization at a single incident angle. It intentionally returns
reflectance only; transmission is not used by Stage 9.
"""

import warnings

import torch

from tmm_multilayer import _as_complex_profile, _matmul2


def _admittance(n_profile, cos_theta, polarization):
    if polarization == "s":
        return n_profile * cos_theta
    if polarization == "p":
        return n_profile / cos_theta
    raise ValueError("polarization must be 's' or 'p'")


def _interface_matrix_oblique(eta1, eta2, batch_size):
    r = (eta1 - eta2) / (eta1 + eta2)
    t = 2.0 * eta1 / (eta1 + eta2)
    one = torch.ones((batch_size, eta1.shape[1]), device=eta1.device, dtype=torch.complex64)
    return one / t, r / t, r / t, one / t


def _right_multiply_propagation_oblique(matrix, n_layer, cos_theta_layer, d_layer, wavelength):
    m11, m12, m21, m22 = matrix
    phase_n = n_layer * cos_theta_layer
    delta = 2.0 * torch.pi * phase_n * d_layer.to(torch.complex64) / wavelength.to(torch.complex64)
    p_forward = torch.exp(-1.0j * delta)
    p_backward = torch.exp(1.0j * delta)
    return m11 * p_forward, m12 * p_backward, m21 * p_forward, m22 * p_backward


def _cos_theta_profiles(n_profiles, theta_deg):
    device = n_profiles[0].device
    num_points = n_profiles[0].shape[1]
    theta = torch.tensor(float(theta_deg) * torch.pi / 180.0, device=device, dtype=torch.float32)
    sin_theta0 = torch.sin(theta).to(torch.complex64)
    n0 = n_profiles[0]
    conserved = n0 * sin_theta0
    cos_profiles = []
    for n_layer in n_profiles:
        sin_layer = conserved / n_layer
        cos_layer = torch.sqrt(1.0 - sin_layer * sin_layer)
        flip = torch.real(cos_layer) < 0
        cos_layer = torch.where(flip, -cos_layer, cos_layer)
        cos_profiles.append(cos_layer.view(1, num_points))
    return cos_profiles


def coherent_multilayer_reflectance_oblique(wavelength, thickness, n_list, theta_deg=0.0, polarization="s"):
    """Return coherent multilayer reflectance at oblique incidence.

    Args:
        wavelength: [num_points] wavelengths in nm.
        thickness: [batch, num_layers] layer thicknesses in nm.
        n_list: incident medium, layers, substrate complex n profiles.
        theta_deg: incident angle in degrees in the incident medium.
        polarization: "s" or "p".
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
        raise ValueError("n_list length must equal num_layers + 2.")

    n_profiles = [_as_complex_profile(n, device, num_points) for n in n_list]
    cos_profiles = _cos_theta_profiles(n_profiles, theta_deg)
    eta_profiles = [_admittance(n, c, polarization) for n, c in zip(n_profiles, cos_profiles)]

    one = torch.ones((batch_size, num_points), device=device, dtype=torch.complex64)
    zero = torch.zeros((batch_size, num_points), device=device, dtype=torch.complex64)
    matrix = (one, zero, zero, one)

    for layer_idx in range(num_layers):
        interface = _interface_matrix_oblique(eta_profiles[layer_idx], eta_profiles[layer_idx + 1], batch_size)
        matrix = _matmul2(matrix, interface)
        d_layer = thickness[:, layer_idx].view(-1, 1)
        matrix = _right_multiply_propagation_oblique(
            matrix,
            n_profiles[layer_idx + 1],
            cos_profiles[layer_idx + 1],
            d_layer,
            wavelength,
        )

    final_interface = _interface_matrix_oblique(eta_profiles[-2], eta_profiles[-1], batch_size)
    matrix = _matmul2(matrix, final_interface)
    m11, _, m21, _ = matrix
    r_total = m21 / m11
    reflectance = torch.abs(r_total) ** 2
    if not torch.isfinite(reflectance).all():
        warnings.warn("Oblique TMM produced NaN/Inf reflectance; replacing invalid values.", UserWarning, stacklevel=2)
    if torch.any((reflectance < -1e-5) | (reflectance > 1.0 + 1e-3)):
        warnings.warn("Oblique TMM reflectance outside expected [0, 1] range; clipping output.", UserWarning, stacklevel=2)
    return torch.nan_to_num(reflectance, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
