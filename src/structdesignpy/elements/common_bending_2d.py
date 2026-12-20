"""FD101 S09 ambient 2D common-bending research kernel (SI units).

Local DOFs: [u_tube_i, u_core_i, v_i, theta_i, u_tube_j, u_core_j, v_j, theta_j].
The reference axis is +x, v is +y, theta = dv/dx. Axial tension is positive.
Section strain vector is [eps_tube, eps_core, kappa], kappa = d²v/dx².
With fiber strain eps_i - y*kappa, the work-conjugate moment is M = -int(y*sigma dA).
The caller supplies [N_tube, N_core, M] and its consistent 3x3 derivative.
No section construction, interface shear, material state adoption, loads or solver.
"""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np

DOF_ORDER = (
    "u_tube_i",
    "u_core_i",
    "v_i",
    "theta_i",
    "u_tube_j",
    "u_core_j",
    "v_j",
    "theta_j",
)
SectionResponse = Callable[[float, np.ndarray], tuple[np.ndarray, np.ndarray]]


class Kinematics(NamedTuple):
    """Station displacement, generalized strain and strain derivatives."""

    displacement: np.ndarray  # [u_tube_m, u_core_m, v_m, theta_rad]
    strain: np.ndarray  # [eps_tube, eps_core, kappa_1_m]
    B: np.ndarray  # d(strain)/d(q)
    slope_gradient: np.ndarray  # d(theta)/d(q)


def _real(value, shape, name):
    raw = np.asarray(value)
    if raw.shape != shape or raw.dtype.kind not in "fiu":
        raise ValueError(f"{name}: expected real numeric shape {shape}")
    result = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError(f"{name}: nonfinite input")
    return result


def _length(length_m):
    length = float(_real(length_m, (), "length_m"))
    if length <= 0:
        raise ValueError("length_m must be positive")
    return length


def kinematics(q, length_m, xi, *, reference_slope=0.0) -> Kinematics:
    """Evaluate at xi=x/L in [0,1], with linear axial and cubic Hermite fields."""
    q = _real(q, (8,), "q")
    L = _length(length_m)
    t = float(_real(xi, (), "xi"))
    if not 0 <= t <= 1:
        raise ValueError("xi outside [0,1]")
    # Evaluate differences directly to avoid adding rigid translations to derivatives.
    du_t, du_c, dv = q[4:7] - q[:3]
    ri, rj = q[3], q[7]
    a = 6 * t * (1 - t) / L
    b = 1 - 4 * t + 3 * t * t
    c = t * (3 * t - 2)
    da = (6 - 12 * t) / L / L
    db = (6 * t - 4) / L
    dc = (6 * t - 2) / L
    slope = a * dv + b * ri + c * rj
    curvature = da * dv + db * ri + dc * rj
    initial = float(_real(reference_slope, (), "reference_slope"))
    g = np.array([0, 0, -a, b, 0, 0, a, c])
    B = np.vstack(((slope + initial) * g, (slope + initial) * g, [0, 0, -da, db, 0, 0, da, dc]))
    B[0, [0, 4]] = [-1 / L, 1 / L]
    B[1, [1, 5]] = [-1 / L, 1 / L]
    strain = np.array(
        [
            du_t / L + 0.5 * slope**2 + initial * slope,
            du_c / L + 0.5 * slope**2 + initial * slope,
            curvature,
        ]
    )
    v = q[2] + t**2 * (3 - 2 * t) * dv + L * t * (1 - t) * ((1 - t) * ri - t * rj)
    displacement = np.array([q[0] + t * du_t, q[1] + t * du_c, v, slope])
    for value in (displacement, strain, B, g):
        if not np.isfinite(value).all():
            raise ValueError("nonfinite kinematics")
    return Kinematics(displacement, strain, B, g)


def fiber_strain(strain, y_m, component: str) -> float:
    """Map generalized strain to one point; no material or section integration."""
    e = _real(strain, (3,), "strain")
    y = float(_real(y_m, (), "y_m"))
    if component not in ("tube", "core"):
        raise ValueError("component must be tube or core")
    value = float(e[0 if component == "tube" else 1] - y * e[2])
    if not np.isfinite(value):
        raise ValueError("nonfinite fiber strain")
    return value


def gauss_stations(length_m, order: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Return ascending physical x [m] and reference integration weights [m]."""
    L = _length(length_m)
    if isinstance(order, (bool, np.bool_)) or not isinstance(order, (int, np.integer)):
        raise ValueError("order must be a positive integer")
    if order < 1:
        raise ValueError("order must be a positive integer")
    z, w = np.polynomial.legendre.leggauss(order)
    return (0.5 * (z + 1)) * L, (0.5 * w) * L


def internal_response(
    q, length_m, section_response: SectionResponse, *, order: int = 5, initial=None, shared_m=None
):
    """Return local force and consistent tangent (8 slots plus two optional axial amplitudes).

    section_response(x_m, strain) -> (s, D), D[a,b] = ds[a]/dstrain[b].
    The callback is evaluated once per station in ascending order and must use the
    caller's fixed parent state. No history is committed here. On exception no
    element result is returned; caller owns any callback side effects.
    No symmetry repair is performed: nonconservative D remains nonconservative.
    Five points integrate constant linear section laws exactly for this polynomial
    kinematics; general nonlinear or varying sections need a quadrature study.
    """
    q = _real(q, (8,), "q").copy()
    L = _length(length_m)
    # The initial transverse displacement and slope are stress free.
    if initial is not None:
        initial = _real(initial, (4,), "initial").copy()
    xs, weights = gauss_stations(L, order)
    size = 8
    if shared_m is not None:
        shared_m = _real(shared_m, (2,), "shared_m").copy()
        size += 2
    force = np.zeros(size)
    tangent = np.zeros((size, size))
    for x, w in zip(xs, weights, strict=True):
        kin = kinematics(q, L, x / L)
        if initial is not None:
            s0 = kin.slope_gradient[[2, 3, 6, 7]] @ initial
            kin = kinematics(q, L, x / L, reference_slope=s0)
        B, g = kin.B, kin.slope_gradient
        strain = kin.strain.copy()
        if shared_m is not None:
            # shared_m holds the physical mean displacement at 1/3 and 2/3.
            # Enrich both bars equally, so the relative displacement stays linear.
            t = x / L
            grad = (4.5 / L) * np.array([9 * t * t - 10 * t + 2, -9 * t * t + 8 * t - 1])
            ends = -np.array([[2.0, 1.0], [1.0, 2.0]]) @ grad / 6
            common = np.array([ends[0], ends[0], 0.0, 0.0, ends[1], ends[1], 0.0, 0.0])
            strain[:2] += common @ q + grad @ shared_m
            B[:2] += common
            B = np.column_stack((B, np.outer([1.0, 1.0, 0.0], grad)))
            g = np.r_[g, 0.0, 0.0]
        s, D = section_response(float(x), strain)
        s = _real(s, (3,), "section resultants")
        D = _real(D, (3, 3), "section tangent")
        force += w * (B.T @ s)
        tangent += w * (B.T @ D @ B + (s[0] + s[1]) * np.outer(g, g))
    if not np.isfinite(force).all() or not np.isfinite(tangent).all():
        raise ValueError("nonfinite element response")
    return force, tangent
