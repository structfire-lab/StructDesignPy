"""Finite rigid-arm kinematics and work-conjugate spatial pullbacks."""

from dataclasses import dataclass

import numpy as np

from ...elements.frame3d import vector3
from .spatial import NodePose3D


def _skew(vector):
    x, y, z = vector
    return np.array(((0.0, -z, y), (z, 0.0, -x), (-y, x, 0.0)))


def _finite_array(value, shape):
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError("finite array of registered shape required")
    return array


@dataclass(frozen=True, slots=True)
class RigidLinkKinematics3D:
    """Immutable derived pose and current offset; Jacobian is a fresh array."""

    slave_pose: NodePose3D
    current_offset_m: tuple

    @property
    def jacobian(self):
        result = np.eye(6)
        result[:3, 3:] = -_skew(self.current_offset_m)
        return result


@dataclass(frozen=True, slots=True)
class FiniteRigidLink3D:
    """Reference offset and relative orientation; one level only at topology stage."""

    reference_offset_m: tuple
    relative_rotation_rows: tuple

    def __post_init__(self):
        offset = vector3(self.reference_offset_m)
        # Reuse the existing proper-SO(3) validation, not a new tolerance.
        orientation = NodePose3D((0.0, 0.0, 0.0), self.relative_rotation_rows)
        object.__setattr__(self, "reference_offset_m", tuple(offset))
        object.__setattr__(self, "relative_rotation_rows", orientation.rotation_rows)

    def kinematics(self, master: NodePose3D) -> RigidLinkKinematics3D:
        if type(master) is not NodePose3D:
            raise ValueError("immutable master NodePose3D required")
        offset = np.asarray(self.reference_offset_m)
        current_offset = master.rotation @ offset
        slave_reference = np.asarray(master.reference_position_m) + offset
        # Preserve the F1 reference/displacement split instead of subtracting
        # two large current positions. Mathematically x_s = x_m + R_m r0.
        slave_displacement = np.asarray(master.displacement_m) + (current_offset - offset)
        slave_rotation = master.rotation @ np.asarray(self.relative_rotation_rows)
        slave = NodePose3D(
            tuple(slave_reference), tuple(map(tuple, slave_rotation)), tuple(slave_displacement)
        )
        _finite_array(slave.position_m, (3,))
        return RigidLinkKinematics3D(slave, tuple(vector3(current_offset)))


def pullback_wrench(kinematics: RigidLinkKinematics3D, slave_wrench):
    """Signed wrench g_m = J.T g_s, with force first, moment second."""
    wrench = _finite_array(slave_wrench, (6,))
    return _finite_array(kinematics.jacobian.T @ wrench, (6,))


def pullback_spatial_tangent(
    kinematics: RigidLinkKinematics3D, slave_wrench, slave_spatial_tangent
):
    """Differentiate the spatial wrench directly in fixed global axes.

    K_m = J.T K_s J + G; G_theta_theta = S(F_s) S(p).
    No symmetry requirement and no chart transport in this function.
    """
    wrench = _finite_array(slave_wrench, (6,))
    tangent = _finite_array(slave_spatial_tangent, (6, 6))
    jacobian = kinematics.jacobian
    result = jacobian.T @ tangent @ jacobian
    result[3:, 3:] += _skew(wrench[:3]) @ _skew(kinematics.current_offset_m)
    return _finite_array(result, (6, 6))


def pullback_chart_hessian(kinematics: RigidLinkKinematics3D, slave_wrench, slave_spatial_tangent):
    """Exponential chart at zero; add master moment pullback exactly once.

    Slave input is its SPATIAL tangent (not its chart Hessian).
    J_l(omega).T M_sp gives +S(M_m)/2 at the chart origin.
    """
    master_wrench = pullback_wrench(kinematics, slave_wrench)
    result = pullback_spatial_tangent(kinematics, slave_wrench, slave_spatial_tangent)
    result[3:, 3:] += 0.5 * _skew(master_wrench[3:])
    return _finite_array(result, (6, 6))
