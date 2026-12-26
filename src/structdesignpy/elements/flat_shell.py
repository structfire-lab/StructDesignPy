"""Flat, homogeneous four-node shell for small-displacement analysis in SI.

Corner order follows the perimeter. The first side defines local x and the
right hand normal defines z. Translations are in metres, rotations in radians.
Small slopes and elastic resultants only, with no material history.
See docs/provenance/structdesignpy/flat_shell.md for assumptions.
"""

from dataclasses import dataclass, field
from math import sqrt

import numpy as np

from ..core import Dof
from ..core.element_inputs import exact_real, real_array
from .linear import LinearOperators

_CORNERS = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
_U, _V, _W, _RX, _RY, _RZ = np.eye(24).reshape(4, 6, 24).transpose(1, 0, 2)


def _shape(x, y):
    a, b = _CORNERS.T
    return (1 + x * a) * (1 + y * b) / 4, np.stack(
        [a * (1 + y * b), b * (1 + x * a)]
    ) / 4


def _plane(vertices):
    xyz = vertices - vertices[0]
    length = np.max(np.linalg.norm(xyz, axis=1))
    e1 = xyz[1]
    n = np.cross(e1, xyz[3])
    if length == 0 or np.linalg.norm(n) <= 1e-10 * length**2:
        raise ValueError("degenerate quadrilateral")
    ex, ez = e1 / np.linalg.norm(e1), n / np.linalg.norm(n)
    if np.max(np.abs(xyz @ ez)) > 1e-10 * length:
        raise ValueError("warped shell outside flat-shell scope")
    axes = np.stack([ex, np.cross(ez, ex), ez])
    xy = xyz @ axes[:2].T
    for x, y in _CORNERS:
        if np.linalg.det(_shape(x, y)[1] @ xy) <= 1e-10 * length**2:
            raise ValueError("invalid or nonconvex shell")
    return xy, np.kron(np.eye(8), axes)


def _edge_shear(xy, direction, side):
    # Covariant shear sampled at an edge midpoint. Rotation x gives -z director y.
    N, grad = _shape(0.0, side) if direction == 0 else _shape(side, 0.0)
    d = grad[direction]
    dx, dy = d @ xy
    return d @ _W + dx * (N @ _RY) - dy * (N @ _RX)


def _drill(N, grad):
    dx, dy = grad
    return N @ _RZ - 0.5 * (dx @ _V - dy @ _U)


def _integrate(xy, E, nu, t):
    shear = E / (2 * (1 + nu))
    D = E * t / (1 - nu**2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    edges = np.array([[_edge_shear(xy, i, p) for p in (-1.0, 1.0)] for i in (0, 1)])
    N0, g0 = _shape(0.0, 0.0)
    J0 = g0 @ xy
    center = _drill(N0, np.linalg.solve(J0, g0))
    # Four enhanced strains in centroid coordinates. Zero area mean preserves
    # affine strain and the extra shear terms release parasitic in-plane shear.
    a, b = np.linalg.inv(J0).T
    ab = [a[0] * b[0], a[1] * b[1], a[0] * b[1] + b[0] * a[1]]
    modes = np.array(
        [
            [a[0] ** 2, a[1] ** 2, 2 * a[0] * a[1]],
            [b[0] ** 2, b[1] ** 2, 2 * b[0] * b[1]],
            ab,
            ab,
        ]
    ).T
    modes /= np.linalg.norm(modes, axis=0)
    points = []
    coupling = np.zeros((4, 24))
    internal = np.zeros((4, 4))
    stiffness = np.zeros((24, 24))
    for x, y in _CORNERS / sqrt(3.0):
        N, g = _shape(x, y)
        J = g @ xy
        weight = np.linalg.det(J)
        grad = np.linalg.solve(J, g)
        dx, dy = grad
        B = np.stack([dx @ _U, dy @ _V, dy @ _U + dx @ _V])
        H = modes * np.array([x, y, x, y]) * np.linalg.det(J0) / weight
        internal += weight * (H.T @ D @ H)
        coupling += weight * (H.T @ D @ B)
        points.append((weight, B, H))
        curvature = np.stack([dx @ _RY, -dy @ _RX, dy @ _RY - dx @ _RX])
        edge_values = (
            np.stack(
                [
                    np.array([1 - y, 1 + y]) @ edges[0],
                    np.array([1 - x, 1 + x]) @ edges[1],
                ]
            )
            / 2
        )
        transverse = np.linalg.solve(J, edge_values)
        spin = sqrt(0.99) * center + 0.1 * _drill(N, grad)
        stiffness += weight * (
            (t * t / 12) * (curvature.T @ D @ curvature)
            + (5 / 6) * shear * t * (transverse.T @ transverse)
            + 0.233 * shear * t * np.outer(spin, spin)
        )
    release = np.linalg.solve(internal, coupling)
    recovery = []
    for weight, B, H in points:
        adjusted = B - H @ release
        resultants = D @ adjusted
        stiffness += weight * (adjusted.T @ resultants)
        recovery.append((weight, resultants))
    return 0.5 * (stiffness + stiffness.T), recovery


@dataclass(frozen=True, slots=True, eq=False)
class FlatShellQ4:
    """Isotropic plane-stress membrane with assumed transverse shear and drilling.

    No finite rotations, built-in offsets, plasticity or material history.
    Positive membrane resultants denote tension. Global DOFs are corner-major.
    Supply (4, 3) XYZ corners in m, modulus in Pa, Poisson ratio and thickness
    in m. ValueError indicates invalid material, dimensions or geometry.
    """

    vertices_m: np.ndarray
    E_Pa: float
    nu: float
    thickness_m: float
    _operators: LinearOperators = field(init=False, repr=False)
    _areas: np.ndarray = field(init=False, repr=False)
    _membrane: np.ndarray = field(init=False, repr=False)
    node_dofs = (Dof.UX, Dof.UY, Dof.UZ, Dof.RX, Dof.RY, Dof.RZ)

    def __post_init__(self):
        xyz = real_array(self.vertices_m, (4, 3))
        E = exact_real(self.E_Pa, "E_Pa")
        t = exact_real(self.thickness_m, "thickness_m")
        nu = exact_real(self.nu, "nu")
        if E <= 0 or t <= 0 or not -1 < nu < 0.5:
            raise ValueError("require positive E and thickness and -1 < nu < 0.5")
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            xy, transform = _plane(xyz)
            K, points = _integrate(xy, E, nu, t)
        areas, membrane = zip(*points, strict=True)
        object.__setattr__(self, "vertices_m", xyz)
        object.__setattr__(self, "_operators", LinearOperators(K, transform))
        object.__setattr__(self, "_areas", real_array(areas, (4,)))
        object.__setattr__(self, "_membrane", real_array(membrane, (4, 3, 24)))

    @property
    def reference_endpoints_m(self):
        """Return the immutable (4, 3) corner coordinates in global metres."""
        return self.vertices_m

    def linear_operators(self):
        """Return (24, 24) elastic stiffness and reference-frame operators."""
        return self._operators

    def _local(self, displacement_glb):
        return self._operators.global_to_local @ real_array(displacement_glb, (24,))

    def membrane_resultants(self, displacement_glb):
        """Return (4, 3) local Nx, Ny, Nxy in N/m in Gauss corner order.

        Expect a finite (24,) global vector in m and rad, else ValueError.
        """
        return real_array(self._membrane @ self._local(displacement_glb), (4, 3))

    def pressure_load_local(self, pressure_Pa):
        """Return (24,) local N and N m for uniform pressure along local +z.

        Nonfinite pressure or invalid scalar values raise ValueError.
        """
        p = exact_real(pressure_Pa, "pressure_Pa")
        weights = np.stack([_shape(x, y)[0] for x, y in _CORNERS / sqrt(3.0)])
        return real_array(p * (self._areas @ weights @ _W), (24,))
