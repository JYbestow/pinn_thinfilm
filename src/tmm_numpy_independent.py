"""Independent NumPy normal-incidence coherent TMM.

This module intentionally does not call the project's PyTorch TMM kernels. It
uses complex128 characteristic matrices for a scalar normal-incidence
reflectance calculation.
"""

import numpy as np


def reflectance_normal_incidence_numpy(wavelength_nm, thickness_nm, n_profiles):
    """Return reflectance R for a batch of multilayer stacks.

    Args:
        wavelength_nm: [P] wavelengths in nm.
        thickness_nm: [B, L] layer thicknesses in nm.
        n_profiles: [L+2, P] complex refractive indices. With this
            characteristic-matrix convention, absorbing media are expressed
            as n - i*k for a positive extinction coefficient k. First is
            incident medium, last is substrate.
    """
    wavelength = np.asarray(wavelength_nm, dtype=np.float64).reshape(1, -1)
    thickness = np.asarray(thickness_nm, dtype=np.float64)
    n_profiles = np.asarray(n_profiles, dtype=np.complex128)
    batch, num_layers = thickness.shape
    if n_profiles.shape[0] != num_layers + 2:
        raise ValueError("n_profiles length must equal num_layers + 2")

    p = wavelength.shape[1]
    m11 = np.ones((batch, p), dtype=np.complex128)
    m12 = np.zeros((batch, p), dtype=np.complex128)
    m21 = np.zeros((batch, p), dtype=np.complex128)
    m22 = np.ones((batch, p), dtype=np.complex128)

    for layer_idx in range(num_layers):
        n_layer = n_profiles[layer_idx + 1].reshape(1, -1)
        d_layer = thickness[:, layer_idx].reshape(-1, 1)
        delta = 2.0 * np.pi * n_layer * d_layer / wavelength
        c = np.cos(delta)
        s = np.sin(delta)
        a11 = c
        a12 = 1j * s / n_layer
        a21 = 1j * n_layer * s
        a22 = c
        nm11 = m11 * a11 + m12 * a21
        nm12 = m11 * a12 + m12 * a22
        nm21 = m21 * a11 + m22 * a21
        nm22 = m21 * a12 + m22 * a22
        m11, m12, m21, m22 = nm11, nm12, nm21, nm22

    eta0 = n_profiles[0].reshape(1, -1)
    etas = n_profiles[-1].reshape(1, -1)
    numerator = eta0 * m11 + eta0 * etas * m12 - m21 - etas * m22
    denominator = eta0 * m11 + eta0 * etas * m12 + m21 + etas * m22
    r = numerator / denominator
    reflectance = np.abs(r) ** 2
    return np.nan_to_num(reflectance, nan=0.0, posinf=1.0, neginf=0.0).clip(0.0, 1.0)
