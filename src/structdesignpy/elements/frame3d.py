"""Linear Euler–Bernoulli spatial frame and reference coordinates.

The local axes and elastic matrix come from FireStructPy D1-1.
"""

import math
from dataclasses import dataclass
from numbers import Real

import numpy as np

from ..core.element_inputs import real_array
from structdesignpy.core import Dof
from .linear import LinearOperators

ORIENTATION_SIN_MIN = 1e-8


def vector3(value):
    a = np.asarray(value, dtype=float)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError("finite three-vector required")
    return a.copy()


def norm3(a):
    return math.hypot(*a)


def unit(a):
    n = norm3(a)
    if not math.isfinite(n) or n == 0:
        raise ValueError("zero or invalid vector")
    return a / n


def basis_from_xz(chord, reference):
    x = unit(chord)
    ref = unit(reference)
    z = ref - np.dot(ref, x) * x
    if norm3(z) <= ORIENTATION_SIN_MIN:
        raise ValueError("reference nearly parallel to chord")
    z = unit(z)
    y = unit(np.cross(z, x))
    z = np.cross(x, y)
    return np.stack((x, y, z))


@dataclass(frozen=True, slots=True)
class ReferenceFrame3D:
    """Persisted i-to-j frame; rows are local x,y,z in global coordinates."""

    origin_m: tuple
    end_m: tuple
    length_m: float
    basis_rows: tuple
    vecxz: tuple
    default_fallback: bool
    reference_chord_m: tuple

    def __post_init__(self):
        origin = real_array(self.origin_m, (3,))
        end = real_array(self.end_m, (3,))
        chord = real_array(self.reference_chord_m, (3,))
        basis = real_array(self.basis_rows, (3, 3))
        ref = real_array(self.vecxz, (3,))
        length = self.length_m
        if (
            isinstance(length, (bool, np.bool_))
            or not isinstance(length, Real)
            or not math.isfinite(length)
            or length <= 0
        ):
            raise ValueError("positive finite reference length required")
        with np.errstate(over="ignore", invalid="ignore"):
            actual = end - origin
        actual_length = norm3(actual)
        if not np.isfinite(actual).all() or not np.array_equal(chord, actual):
            raise ValueError("reference chord does not match endpoints")
        if not math.isclose(length, actual_length, rel_tol=16 * np.finfo(float).eps):
            raise ValueError("reference length does not match endpoints")
        if (
            not np.allclose(basis @ basis.T, np.eye(3), rtol=0, atol=1e-12)
            or abs(np.linalg.det(basis) - 1) > 1e-12
        ):
            raise ValueError("proper orthonormal reference basis required")
        if not np.allclose(basis[0], unit(actual), rtol=0, atol=1e-12):
            raise ValueError("local x direction does not follow the reference chord")
        unit(ref)
        if type(self.default_fallback) is not bool:
            raise ValueError("boolean orientation fallback flag required")
        object.__setattr__(self, "origin_m", tuple(origin))
        object.__setattr__(self, "end_m", tuple(end))
        object.__setattr__(self, "reference_chord_m", tuple(chord))
        object.__setattr__(self, "basis_rows", tuple(map(tuple, basis)))
        object.__setattr__(self, "vecxz", tuple(ref))
        object.__setattr__(self, "length_m", float(length))

    @property
    def basis(self):
        return np.array(self.basis_rows)

    @classmethod
    def from_endpoints(cls, i_m, j_m, vecxz=None):
        i, j = vector3(i_m), vector3(j_m)
        chord = j - i
        x = unit(chord)
        fallback = False
        if vecxz is None:
            ref = np.array([0.0, 0.0, 1.0])
            if norm3(np.cross(x, ref)) <= ORIENTATION_SIN_MIN:
                ref = np.array([1.0, 0.0, 0.0])
                fallback = True
        else:
            ref = vector3(vecxz)
        q = basis_from_xz(chord, ref)
        return cls(
            tuple(i),
            tuple(j),
            norm3(chord),
            tuple(tuple(row) for row in q),
            tuple(ref),
            fallback,
            tuple(chord),
        )


@dataclass(frozen=True, slots=True)
class ElasticSection3D:
    E_Pa: float
    G_Pa: float
    area_m2: float
    Iy_m4: float
    Iz_m4: float
    J_m4: float

    def __post_init__(self):
        for value in (self.E_Pa, self.G_Pa, self.area_m2, self.Iy_m4, self.Iz_m4, self.J_m4):
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, Real)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError("positive finite elastic section properties required")
        for stiffness in (
            self.E_Pa * self.area_m2,
            self.E_Pa * self.Iy_m4,
            self.E_Pa * self.Iz_m4,
            self.G_Pa * self.J_m4,
        ):
            if not math.isfinite(stiffness) or stiffness <= 0:
                raise ValueError("invalid section rigidity")


def local_reference_tangent(frame, section):
    """Exact 12x12 linear reference tangent, tension-positive, no shear/warping."""
    L = frame.length_m
    k = np.zeros((12, 12))
    for ids, rigidity in (
        ((0, 6), section.E_Pa * section.area_m2),
        ((3, 9), section.G_Pa * section.J_m4),
    ):
        k[np.ix_(ids, ids)] = (rigidity / L) * np.array([[1.0, -1.0], [-1.0, 1.0]])
    h = np.array(
        [
            [12.0, 6 * L, -12.0, 6 * L],
            [6 * L, 4 * L**2, -6 * L, 2 * L**2],
            [-12.0, -6 * L, 12.0, -6 * L],
            [6 * L, 2 * L**2, -6 * L, 4 * L**2],
        ]
    )
    for ids, rigidity, sign in (
        ((1, 5, 7, 11), section.E_Pa * section.Iz_m4, 1.0),
        ((2, 4, 8, 10), section.E_Pa * section.Iy_m4, -1.0),
    ):
        s = np.array([1.0, sign, 1.0, sign])
        k[np.ix_(ids, ids)] = rigidity / L**3 * h * np.outer(s, s)
    if not np.isfinite(k).all():
        raise ValueError("nonfinite reference tangent")
    return k


def reference_transform(frame):
    return np.kron(np.eye(4), frame.basis)


def global_reference_tangent(frame, section):
    t = reference_transform(frame)
    return t.T @ local_reference_tangent(frame, section) @ t


@dataclass(frozen=True, slots=True)
class ElasticFrame3D:
    """Two-node straight frame in the reference configuration."""

    frame: ReferenceFrame3D
    section: ElasticSection3D
    node_dofs = (Dof.UX, Dof.UY, Dof.UZ, Dof.RX, Dof.RY, Dof.RZ)

    def __post_init__(self):
        if type(self.frame) is not ReferenceFrame3D or type(self.section) is not ElasticSection3D:
            raise ValueError("ReferenceFrame3D and ElasticSection3D required")

    @property
    def reference_endpoints_m(self):
        return self.frame.origin_m, self.frame.end_m

    def uniform_load_local(self, qx_N_m: float, qy_N_m: float, qz_N_m: float) -> np.ndarray:
        """Consistent end loads in i, j order for a constant local line load."""
        qx, qy, qz = real_array((qx_N_m, qy_N_m, qz_N_m), (3,))
        length = self.frame.length_m
        force = (qx * length / 2, qy * length / 2, qz * length / 2)
        # The local slope pair is (-ry, rz) for (z, y) displacements.
        my, mz = -qz * length**2 / 12, qy * length**2 / 12
        return real_array([*force, 0., my, mz, *force, 0., -my, -mz], (12,))

    def linear_operators(self) -> LinearOperators:
        return LinearOperators(
            local_reference_tangent(self.frame, self.section), reference_transform(self.frame)
        )
