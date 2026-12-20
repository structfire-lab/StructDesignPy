"""Fixed-axis elastic spring from the FireStructPy A09-S reference element."""

import math
from dataclasses import dataclass

import numpy as np

from structdesignpy.core import Dof
from .frame3d import vector3
from .linear import LinearOperators


@dataclass(frozen=True, slots=True)
class SpringResponse3D:
    deformation: float
    force_or_moment: float
    energy_J: float
    residual: tuple
    tangent: tuple


@dataclass(frozen=True, slots=True)
class LinearSpring3D:
    axis: tuple
    stiffness: float
    mode: str
    active: bool = True

    def __post_init__(self):
        a = vector3(self.axis)
        norm = math.hypot(*a)
        if norm == 0.0 or not math.isfinite(norm):
            raise ValueError('nonzero finite fixed axis required')
        if self.mode not in ('translation', 'rotation') or type(self.active) is not bool:
            raise ValueError('unsupported spring coordinate')
        if (
            isinstance(self.stiffness, (bool, np.bool_))
            or not math.isfinite(self.stiffness)
            or self.stiffness < 0.0
            or (self.stiffness == 0.0) == self.active
        ):
            raise ValueError('positive active or explicitly zero inactive stiffness required')
        object.__setattr__(self, 'axis', tuple(a / norm))
        object.__setattr__(self, 'stiffness', float(self.stiffness))

    def evaluate(self, coordinate_i, coordinate_j):
        """Two signed scalar coordinates. Output in global translation/rotation rows."""
        if any(
            isinstance(x, (bool, np.bool_)) or not math.isfinite(x)
            for x in (coordinate_i, coordinate_j)
        ):
            raise ValueError('finite scalar coordinates required')
        delta = float(coordinate_j) - float(coordinate_i)
        q = self.stiffness * delta
        energy = 0.5 * q * delta
        v = np.zeros(12)
        block = 0 if self.mode == 'translation' else 3
        v[block : block + 3] = -np.asarray(self.axis)
        v[block + 6 : block + 9] = self.axis
        residual = q * v
        tangent = self.stiffness * np.outer(v, v)
        if not all(np.isfinite(x).all() for x in (delta, q, energy, residual, tangent)):
            raise ValueError('nonfinite spring response')
        return SpringResponse3D(delta, q, energy, tuple(residual), tuple(map(tuple, tangent)))

    def evaluate_translation(self, displacement_i_m, displacement_j_m):
        if self.mode != 'translation':
            raise ValueError('translation coordinates only')
        # Relative displacement at coincident registered spring endpoints.
        a = np.asarray(self.axis)
        delta = a @ (vector3(displacement_j_m) - vector3(displacement_i_m))
        return self.evaluate(0.0, float(delta))

    @property
    def node_dofs(self) -> tuple[Dof, ...]:
        """Activate only the coordinate family and axis components in this spring."""
        family = (
            (Dof.UX, Dof.UY, Dof.UZ) if self.mode == 'translation' else (Dof.RX, Dof.RY, Dof.RZ)
        )
        return tuple(dof for dof, component in zip(family, self.axis, strict=True) if component)

    def linear_operators(self) -> LinearOperators:
        axis = np.array([component for component in self.axis if component])
        transform = np.kron(np.eye(2), axis)
        stiffness = self.stiffness * np.array([[1.0, -1.0], [-1.0, 1.0]])
        return LinearOperators(stiffness, transform)
