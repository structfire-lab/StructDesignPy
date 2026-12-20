"""Stateless spatial frame elements and ordered spatial force/tangent response."""

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from structdesignpy.core._immutable import _immutable_array
from ..core.element_inputs import real_array
from structdesignpy.core import Dof
from structdesignpy.core.kinematics.spatial import NodePose3D
from .corotational3d import _deformation_jets, _skew, response
from .elastic_bowing import ElasticBowing3D
from .frame3d import ElasticFrame3D
from .linear import LinearOperators
from .twist_warping import twist_warping_stiffness

SPATIAL_DOFS = (Dof.UX, Dof.UY, Dof.UZ, Dof.RX, Dof.RY, Dof.RZ)
_WARPING_DOFS = (*SPATIAL_DOFS, Dof.W)
_SPATIAL_ROWS = np.r_[0:6, 7:13]
_ROTATION_BLOCKS = (slice(3, 6), slice(10, 13))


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
    """Pure response from two poses, with optional reference twist-rate coordinates."""

    @property
    def node_dofs(self) -> tuple[Dof, ...]: ...

    @property
    def reference_endpoints_m(self) -> tuple[tuple, tuple]: ...

    def evaluate(
        self, pose_i: NodePose3D, pose_j: NodePose3D, warp_rates_rad_m: tuple[float, float]
    ) -> SpatialResponse: ...


@dataclass(frozen=True, slots=True)
class CorotationalFrame3D(ElasticFrame3D):
    """D1 elastic corotational frame with spatial-left trial increments."""

    def evaluate(self, pose_i, pose_j, warp_rates_rad_m=(0.0, 0.0)) -> SpatialResponse:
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

    def evaluate(self, pose_i, pose_j, warp_rates_rad_m=(0.0, 0.0)) -> SpatialResponse:
        basic, force, tangent = self._bowing.spatial(self.frame, pose_i, pose_j)
        return SpatialResponse(basic.energy_J, force, tangent)


@dataclass(frozen=True, slots=True)
class CorotationalWarpingFrame3D(CorotationalFrame3D):
    """Elastic Hermite twist/rate coupling in the objective reference-length chart.

    W is the reference twist rate in rad/m. The Hermite contribution replaces
    the EB Saint-Venant torsion block. No Wagner prestress or material history.
    """

    EIw_Nm4: float
    _correction: np.ndarray = field(init=False, repr=False, compare=False)
    node_dofs = _WARPING_DOFS

    def __post_init__(self):
        CorotationalFrame3D.__post_init__(self)
        gj = self.section.G_Pa * self.section.J_m4
        length = self.frame.length_m
        correction = twist_warping_stiffness(length, gj, self.EIw_Nm4).copy()
        correction[np.ix_([0, 2], [0, 2])] -= gj / length * np.array([[1.0, -1.0], [-1.0, 1.0]])
        object.__setattr__(self, "_correction", _immutable_array(correction, np.float64))

    def linear_operators(self) -> LinearOperators:
        """Reference tangent including the same four Hermite twist coordinates."""
        eb = ElasticFrame3D.linear_operators(self)
        stiffness = np.zeros((14, 14))
        transform = np.eye(14)
        spatial = np.ix_(_SPATIAL_ROWS, _SPATIAL_ROWS)
        stiffness[spatial] = eb.stiffness_local
        transform[spatial] = eb.global_to_local
        torsion_rows = (3, 6, 10, 13)
        stiffness[np.ix_(torsion_rows, torsion_rows)] += self._correction
        return LinearOperators(stiffness, transform)

    def evaluate(self, pose_i, pose_j, warp_rates_rad_m=(0.0, 0.0)) -> SpatialResponse:
        wi, wj = real_array(warp_rates_rad_m, (2,))
        result = response(self.frame, self.section, pose_i, pose_j)
        jets = _deformation_jets(self.frame, pose_i, pose_j)
        i, j = jets[3], jets[9]
        basic = np.array([i.v, wi, j.v, wj])
        jac = np.zeros((4, 14))
        jac[0, _SPATIAL_ROWS] = i.g
        jac[2, _SPATIAL_ROWS] = j.g
        jac[1, 6] = jac[3, 13] = 1
        actions = self._correction @ basic
        force = jac.T @ actions
        tangent = jac.T @ self._correction @ jac
        tangent[np.ix_(_SPATIAL_ROWS, _SPATIAL_ROWS)] += actions[0] * i.h + actions[2] * j.h
        for block in _ROTATION_BLOCKS:
            tangent[block, block] -= 0.5 * _skew(force[block])
        force[_SPATIAL_ROWS] += result.internal_force_N_Nm
        tangent[np.ix_(_SPATIAL_ROWS, _SPATIAL_ROWS)] += result.spatial_tangent
        return SpatialResponse(result.energy_J + 0.5 * basic @ actions, force, tangent)
