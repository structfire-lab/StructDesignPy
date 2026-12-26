"""Stateless spatial frame elements and ordered spatial force/tangent response."""

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from ..core.element_inputs import real_array
from structdesignpy.core import Dof
from structdesignpy.core.kinematics.spatial import NodePose3D
from .corotational3d import response
from .elastic_bowing import ElasticBowing3D
from .frame3d import ElasticFrame3D

SPATIAL_DOFS = (Dof.UX, Dof.UY, Dof.UZ, Dof.RX, Dof.RY, Dof.RZ)


@dataclass(frozen=True, slots=True, eq=False)
class SpatialResponse:
    """Internal energy and work-conjugate spatial derivatives, in i/j DOF order."""

    energy_J: float
    force: np.ndarray
    tangent: np.ndarray

    def __post_init__(self):
        if not np.isfinite(self.energy_J):
            raise ValueError("finite internal energy required")
        shape = np.shape(self.force)
        if len(shape) != 1 or not shape[0]:
            raise ValueError("a nonempty spatial force vector is required")
        object.__setattr__(self, "force", real_array(self.force, shape))
        object.__setattr__(self, "tangent", real_array(self.tangent, (shape[0], shape[0])))


class SpatialElement(Protocol):
    """Pure response from two poses."""

    @property
    def node_dofs(self) -> tuple[Dof, ...]: ...

    @property
    def reference_endpoints_m(self) -> tuple[tuple, tuple]: ...

    def evaluate(
        self, pose_i: NodePose3D, pose_j: NodePose3D
    ) -> SpatialResponse: ...


@dataclass(frozen=True, slots=True)
class CorotationalFrame3D(ElasticFrame3D):
    """D1 elastic corotational frame with spatial-left trial increments."""

    def evaluate(self, pose_i, pose_j) -> SpatialResponse:
        result = response(self.frame, self.section, pose_i, pose_j)
        return SpatialResponse(result.energy_J, result.internal_force_N_Nm, result.spatial_tangent)


@dataclass(frozen=True, slots=True)
class CorotationalBowingFrame3D(CorotationalFrame3D):
    """D1 elastic local bowing, condensed at each trial evaluation."""

    bubbles: int = 3
    _bowing: ElasticBowing3D = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        CorotationalFrame3D.__post_init__(self)
        s = self.section
        object.__setattr__(
            self,
            "_bowing",
            ElasticBowing3D(
                self.frame.length_m,
                s.E_Pa * s.area_m2,
                s.E_Pa * s.Iy_m4,
                s.E_Pa * s.Iz_m4,
                s.G_Pa * s.J_m4,
                self.bubbles,
            ),
        )

    def evaluate(self, pose_i, pose_j) -> SpatialResponse:
        basic, force, tangent = self._bowing.spatial(self.frame, pose_i, pose_j)
        return SpatialResponse(basic.energy_J, force, tangent)
