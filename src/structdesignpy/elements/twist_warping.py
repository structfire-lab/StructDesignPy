"""Reference-length Hermite twist and warping stiffness from D2 straight warping."""

from math import isfinite
from numbers import Real

import numpy as np

from structdesignpy.core._immutable import _immutable_array


def _positive(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError("finite positive warping input required")
    if value <= 0:
        raise ValueError("finite positive warping input required")
    return float(value)


def hermite(length_m, xi):
    """Cubic field and derivatives in physical x, xi in [0,1]."""
    L = _positive(length_m)
    if not np.isfinite(xi) or not 0 <= xi <= 1:
        raise ValueError('xi outside member')
    t = float(xi)
    N = np.array(
        [
            1 - 3 * t * t + 2 * t**3,
            L * (t - 2 * t * t + t**3),
            3 * t * t - 2 * t**3,
            L * (-t * t + t**3),
        ]
    )
    dN = np.array(
        [
            (-6 * t + 6 * t * t) / L,
            1 - 4 * t + 3 * t * t,
            (6 * t - 6 * t * t) / L,
            -2 * t + 3 * t * t,
        ]
    )
    ddN = np.array([(-6 + 12 * t) / L**2, (-4 + 6 * t) / L, (6 - 12 * t) / L**2, (-2 + 6 * t) / L])
    dddN = np.array([12 / L**3, 6 / L**2, -12 / L**3, 6 / L**2])
    return N, dN, ddN, dddN


def twist_warping_stiffness(length_m, GJ_Nm2, EIw_Nm4):
    """Four ordered coordinates phi_i, rate_i, phi_j, rate_j in reference length."""
    L, gj, eiw = map(_positive, (length_m, GJ_Nm2, EIw_Nm4))
    K = np.zeros((4, 4))
    # Three Gauss points exactly integrate products of quadratic first derivatives.
    xi, w = np.polynomial.legendre.leggauss(3)
    for t, weight in zip((xi + 1) / 2, w * L / 2, strict=True):
        _, dN, ddN, _ = hermite(L, t)
        K += weight * (gj * np.outer(dN, dN) + eiw * np.outer(ddN, ddN))
    if not np.isfinite(K).all():
        raise ValueError("nonfinite twist/warping stiffness")
    return _immutable_array(K, np.float64)
