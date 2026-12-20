"""Planar Euler–Bernoulli frame using the FS-01 reference Hermite integration."""

from dataclasses import dataclass
from math import hypot

import numpy as np

from ..core.element_inputs import real_array
from structdesignpy.core import Dof
from .linear import LinearOperators


@dataclass(frozen=True, slots=True)
class ElasticFrame2D:
    """Two planar endpoints and constant elastic properties in SI units."""

    start_m: tuple[float, float]
    end_m: tuple[float, float]
    E_Pa: float
    area_m2: float
    I_m4: float
    node_dofs = (Dof.UX, Dof.UY, Dof.RZ)

    def __post_init__(self) -> None:
        start = real_array(self.start_m, (2,))
        end = real_array(self.end_m, (2,))
        properties = real_array([self.E_Pa, self.area_m2, self.I_m4], (3,))
        if (properties <= 0.0).any() or any(
            isinstance(value, (bool, np.bool_)) for value in (self.E_Pa, self.area_m2, self.I_m4)
        ):
            raise ValueError("positive finite section properties required")
        for name, value in zip(("E_Pa", "area_m2", "I_m4"), properties, strict=True):
            object.__setattr__(self, name, float(value))
        object.__setattr__(self, "start_m", tuple(map(float, start)))
        object.__setattr__(self, "end_m", tuple(map(float, end)))

    def _geometry(self) -> tuple[float, float, float]:
        dx, dy = (b - a for a, b in zip(self.start_m, self.end_m, strict=True))
        length = hypot(dx, dy)
        if not np.isfinite(length) or length <= 0:
            raise ValueError("invalid member geometry")
        return length, dx / length, dy / length

    @property
    def reference_endpoints_m(self):
        return self.start_m, self.end_m

    def linear_operators(self) -> LinearOperators:
        length, c, s = self._geometry()
        rotation = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
        stiffness = np.zeros((6, 6))
        axial = np.array([-1.0, 1.0])
        stiffness[np.ix_([0, 3], [0, 3])] = (
            self.E_Pa * self.area_m2 / length * np.outer(axial, axial)
        )
        bending = np.zeros((4, 4))
        for xi in (0.5 - 0.5 / np.sqrt(3.0), 0.5 + 0.5 / np.sqrt(3.0)):
            curvature = np.array(
                [
                    (12 * xi - 6) / length**2,
                    (6 * xi - 4) / length,
                    (6 - 12 * xi) / length**2,
                    (6 * xi - 2) / length,
                ]
            )
            bending += (self.E_Pa * self.I_m4 * length / 2) * np.outer(curvature, curvature)
        stiffness[np.ix_([1, 2, 4, 5], [1, 2, 4, 5])] = bending
        return LinearOperators(stiffness, np.kron(np.eye(2), rotation))

    def uniform_load_local(self, qx_N_m: float, qy_N_m: float) -> np.ndarray:
        """Consistent local end loads for constant axial and transverse line load."""
        qx, qy = real_array((qx_N_m, qy_N_m), (2,))
        length, _, _ = self._geometry()
        axial, shear, moment = qx * length / 2, qy * length / 2, qy * length**2 / 12
        return real_array([axial, shear, moment, axial, shear, -moment], (6,))
