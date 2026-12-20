"""D1 elastic corotational energy and its consistent spatial derivative."""

import math
from dataclasses import dataclass

import numpy as np

from structdesignpy.core.kinematics.spatial import _use_reference_chord_increment, corotating_kinematics
from .frame3d import local_reference_tangent

_N = 12


class _Jet:
    """Value, gradient and Hessian at one point of a 12-component chart."""

    __slots__ = ("v", "g", "h")

    def __init__(self, v, g=None, h=None):
        self.v = float(v)
        self.g = np.zeros(_N) if g is None else g
        self.h = np.zeros((_N, _N)) if h is None else h

    @classmethod
    def variable(cls, index):
        g = np.zeros(_N)
        g[index] = 1.0
        return cls(0.0, g)

    def __add__(self, other):
        b = _as_jet(other)
        return _Jet(self.v + b.v, self.g + b.g, self.h + b.h)

    __radd__ = __add__

    def __neg__(self):
        return _Jet(-self.v, -self.g, -self.h)

    def __sub__(self, other):
        return self + (-_as_jet(other))

    def __rsub__(self, other):
        return _as_jet(other) + (-self)

    def __mul__(self, other):
        b = _as_jet(other)
        return _Jet(
            self.v * b.v,
            self.g * b.v + b.g * self.v,
            self.h * b.v + b.h * self.v + np.outer(self.g, b.g) + np.outer(b.g, self.g),
        )

    __rmul__ = __mul__

    def _unary(self, value, first, second):
        return _Jet(value, first * self.g, first * self.h + second * np.outer(self.g, self.g))

    def __truediv__(self, other):
        b = _as_jet(other)
        inv = 1.0 / b.v
        return self * b._unary(inv, -(inv**2), 2 * inv**3)

    def sqrt(self):
        root = math.sqrt(self.v)
        return self._unary(root, 0.5 / root, -0.25 / root**3)


def _as_jet(x):
    return x if isinstance(x, _Jet) else _Jet(x)


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def _cross(a, b):
    return np.array(
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]],
        dtype=object,
    )


def _skew(a):
    x, y, z = a
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def _normalize(a):
    n = _dot(a, a).sqrt()
    return np.array([x / n for x in a], dtype=object)


def _atan2(y, x):
    r2 = x.v * x.v + y.v * y.v
    r4 = r2 * r2
    dx, dy = -y.v / r2, x.v / r2
    hxx, hyy, hxy = 2 * x.v * y.v / r4, -2 * x.v * y.v / r4, (y.v * y.v - x.v * x.v) / r4
    return _Jet(
        math.atan2(y.v, x.v),
        dx * x.g + dy * y.g,
        dx * x.h
        + dy * y.h
        + hxx * np.outer(x.g, x.g)
        + hyy * np.outer(y.g, y.g)
        + hxy * (np.outer(x.g, y.g) + np.outer(y.g, x.g)),
    )


def _log_rotation(r):
    v = np.array(
        [(r[2, 1] - r[1, 2]) * 0.5, (r[0, 2] - r[2, 0]) * 0.5, (r[1, 0] - r[0, 1]) * 0.5],
        dtype=object,
    )
    s2 = _dot(v, v)
    c = (r[0, 0] + r[1, 1] + r[2, 2] - 1.0) * 0.5
    if c.v > 0 and s2.v < 1e-6:
        # asin(s)/s through s^6; stable value and derivatives at zero.
        factor = 1.0 + s2 * (1.0 / 6 + s2 * (3.0 / 40 + s2 * 5.0 / 112))
    else:
        s = s2.sqrt()
        factor = _atan2(s, c) / s
    return np.array([x * factor for x in v], dtype=object)


def _trial_jet(pose, offset):
    t = [_Jet.variable(offset + i) for i in range(3)]
    w = [_Jet.variable(offset + 3 + i) for i in range(3)]
    a = _skew(w)
    # exp([w]) through degree two is exact for the derivatives at w=0.
    r = (np.eye(3, dtype=object) + a + 0.5 * (a @ a)) @ pose.rotation
    return np.array(t, dtype=object), r


def _deformation_and_basis_jets(frame, pose_i, pose_j):
    # Use the same explicit branch rejection as the reference kinematics.
    corotating_kinematics(frame, pose_i, pose_j)
    ti, ri = _trial_jet(pose_i, 0)
    tj, rj = _trial_jet(pose_j, 6)
    reference = np.asarray(frame.reference_chord_m)
    displacement = np.array(pose_j.displacement_m) - pose_i.displacement_m + (tj - ti)
    chord = reference + displacement
    length = _dot(chord, chord).sqrt()
    # Origin: equivalent reference-local chart, verified in LOCAL_CHART_MATRIX_SCOPE.md.
    # Retain the stable axial extension and differentiate the same spatial trial chart.
    q0 = frame.basis
    identity = np.eye(3, dtype=object)
    if _use_reference_chord_increment(frame, [a.v for a in chord]):
        local_chord = np.array([frame.length_m, 0.0, 0.0]) + q0 @ displacement
    else:
        local_chord = q0 @ chord
    x = _normalize(local_chord)
    ri_local = identity + q0 @ (ri - identity) @ q0.T
    rj_local = identity + q0 @ (rj - identity) @ q0.T
    director = 0.5 * (ri_local[:, 2] + rj_local[:, 2])
    y = _normalize(_cross(director, x))
    q = np.stack((x, y, _cross(x, y)))
    d = np.array([_Jet(0.0) for _ in range(_N)], dtype=object)
    d[6] = _dot(displacement, 2 * reference + displacement) / (length + frame.length_m)
    d[3:6] = _log_rotation(q @ ri_local)
    d[9:12] = _log_rotation(q @ rj_local)
    return d, q


def _deformation_jets(frame, pose_i, pose_j):
    return _deformation_and_basis_jets(frame, pose_i, pose_j)[0]


def _energy_jet(frame, section, pose_i, pose_j):
    d = _deformation_jets(frame, pose_i, pose_j)
    k = local_reference_tangent(frame, section)
    return 0.5 * _dot(d, k @ d)


def strain_energy(frame, section, pose_i, pose_j):
    """Independent value-only path, using SciPy SO(3) log in reference kinematics."""
    _, extension, rotations = corotating_kinematics(frame, pose_i, pose_j)
    d = np.zeros(_N)
    d[6] = extension
    d[3:6], d[9:12] = rotations
    return float(0.5 * d @ local_reference_tangent(frame, section) @ d)


strain_energy_J = strain_energy  # Legacy D1 value-only import.


@dataclass(frozen=True)
class ElementResponse:
    energy_J: float
    internal_force_N_Nm: np.ndarray
    spatial_tangent: np.ndarray
    chart_hessian: np.ndarray


def response(frame, section, pose_i, pose_j):
    """Spatial virtual-work force and derivative under exp(delta) R.

    H = derivative of chart gradient at zero. J_left(delta)^T maps spatial
    moments to chart moments, hence K_spatial = H - 1/2 skew(moment) in
    each nodal rotation block. Do not symmetrize this derivative.
    """
    u = _energy_jet(frame, section, pose_i, pose_j)
    k = u.h.copy()
    for block in (slice(3, 6), slice(9, 12)):
        k[block, block] -= 0.5 * _skew(u.g[block])
    if not (math.isfinite(u.v) and np.isfinite(u.g).all() and np.isfinite(k).all()):
        raise ValueError("nonfinite corotational response")
    return ElementResponse(u.v, u.g, k, u.h)


_BASIC = (6, 3, 4, 5, 9, 10, 11)


def basic_kinematics(frame, pose_i, pose_j):
    """Reuse exact D1-1 chart derivatives; no finite-difference production tangent."""
    jets = _deformation_jets(frame, pose_i, pose_j)
    selected = [jets[i] for i in _BASIC]
    d = np.array([x.v for x in selected])
    jacobian = np.stack([x.g for x in selected])
    hessians = np.stack([x.h for x in selected])
    if not all(np.isfinite(x).all() for x in (d, jacobian, hessians)):
        raise ValueError("nonfinite basic kinematics")
    return d, jacobian, hessians
