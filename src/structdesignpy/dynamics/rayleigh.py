"""Constant Rayleigh damping: alpha M + beta K, nonnegative coefficients only."""

from dataclasses import dataclass

import numpy as np

from structdesignpy.assembly import CSRMatrix
from structdesignpy.assembly.mass_assembly import _admit_mass
from structdesignpy.core.element_inputs import real_array
from structdesignpy.solvers.eigenproblem import _square, _symmetric

from .modal import ModalSpectrum


def _number(value):
    return float(real_array(value, ()))


@dataclass(frozen=True, slots=True)
class RayleighCoefficients:
    alpha_per_s: float
    beta_s: float

    def __post_init__(self):
        for key in ("alpha_per_s", "beta_s"):
            value = _number(getattr(self, key))
            if value < 0:
                raise ValueError("negative Rayleigh coefficient not admitted")
            object.__setattr__(self, key, value)

    def damping_ratio(self, omega_rad_s):
        omega = _number(omega_rad_s)
        if omega <= 0:
            raise ValueError("positive oscillatory frequency required")
        ratio = self.alpha_per_s / omega / 2 + self.beta_s * omega / 2
        if not np.isfinite(ratio):
            raise ArithmeticError("nonfinite damping ratio")
        return ratio


def fit_rayleigh(omega_i_rad_s, zeta_i, omega_j_rad_s, zeta_j):
    """Two distinct positive frequencies, finite nonnegative target ratios.

    Reject ill-conditioned frequency separation or negative coefficients rather
    than clipping. A nonnegative fit is sufficient for dissipative C with PSD K/M.
    """
    wi, zi, wj, zj = map(_number, (omega_i_rad_s, zeta_i, omega_j_rad_s, zeta_j))
    if min(wi, wj) <= 0 or min(zi, zj) < 0:
        raise ValueError("positive frequencies and nonnegative ratios required")
    if wi > wj:
        wi, wj, zi, zj = wj, wi, zj, zi
    r = wi / wj
    if r <= 0 or 1 - r <= 64 * np.finfo(float).eps:
        raise ValueError("unresolved distinct frequency pair")
    den = (1 - r) * (1 + r)
    alpha = (2 * (zi - r * zj) / den) * wi
    beta = (2 * (zj - r * zi) / den) / wj
    coeff = RayleighCoefficients(alpha, beta)
    for w, target in ((wi, zi), (wj, zj)):
        actual = coeff.damping_ratio(w)
        if abs(actual - target) > 1e-10 * max(actual, target):
            raise ArithmeticError("unresolved Rayleigh fit")
    return coeff


def modal_damping_ratios(spectrum, coefficients):
    if type(spectrum) is not ModalSpectrum or type(coefficients) is not RayleighCoefficients:
        raise ValueError("exact modal spectrum and Rayleigh coefficients required")
    return tuple(None if w is None else coefficients.damping_ratio(w) for w in spectrum.omega_rad_s)


def rayleigh_matrix(mass, stiffness, coefficients):
    if (
        type(mass) is not CSRMatrix
        or type(stiffness) is not CSRMatrix
        or mass.shape != stiffness.shape
        or type(coefficients) is not RayleighCoefficients
    ):
        raise ValueError("matching CSR operators and exact coefficients required")
    m, k = _square(mass), _square(stiffness)
    _admit_mass(m, len(m))
    _symmetric(k)  # no global skew repair; session checks reduced dissipativity
    a, b = coefficients.alpha_per_s, coefficients.beta_s
    c = a * m + b * k
    if not np.isfinite(c).all():
        raise ArithmeticError("nonfinite Rayleigh matrix")
    _symmetric(c)
    i, j = np.nonzero(c)
    return CSRMatrix.from_coo(i, j, c[i, j], c.shape)
