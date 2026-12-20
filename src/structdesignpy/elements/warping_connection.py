"""Private reference-joint witnesses for signed TWIST_RATE fields.

No shared global W admission. The witness is a discrete field comparison, not
proof of continuum joint rigidity, weld capacity or independent-alpha compatibility.
"""

from dataclasses import dataclass

import numpy as np

from ..core.element_inputs import exact_real, real_array
from structdesignpy.constraints.warping_owner import CoordinateKey
from .fiber_warping import WarpingFiberFrame3D


@dataclass(frozen=True, slots=True)
class CollinearWarpingWitness:
    left: CoordinateKey
    right: CoordinateKey
    right_indices: tuple[int, ...]
    axis_dot: float
    position_defect_m: float
    relative_field_defect: float

    def project_end_actions(self, actions_Nm2, tangent_Nm3):
        """For psi_L = psi_R = psi, pull back virtual work and its derivative."""
        actions = real_array(actions_Nm2, (2,))
        tangent = real_array(tangent_Nm3, (2, 2))
        return float(np.sum(actions)), float(np.sum(tangent))


def collinear_warping_witness(left, left_nodes, left_end, right, right_nodes, right_end,
                               right_indices):
    """Check physical fibre positions/areas and signed global displacement per twist rate.

    For a proper change of frame, reversing local x reverses both the axis of
    rotation and the longitudinal coordinate. Twist rate itself is unchanged.
    A sign flip of the physical field is therefore NOT silently repaired by
    tying opposite rates. Only a declared bijection of actual ordered samples
    is accepted. Caller must still establish physical joint rigidity.
    """
    if type(left) is not WarpingFiberFrame3D or type(right) is not WarpingFiberFrame3D:
        raise ValueError("exact signed twist-rate fibre elements required")
    if left is right or left.element_id == right.element_id:
        raise ValueError("distinct element end owners required")
    if left_end not in ("i", "j") or right_end not in ("i", "j"):
        raise ValueError("explicit member end required")
    a = left.end_owners(left_nodes)[0 if left_end == "i" else 1]
    b = right.end_owners(right_nodes)[0 if right_end == "i" else 1]
    if a.coordinate.node_id != b.coordinate.node_id or a.position_m != b.position_m:
        raise ValueError("same exact reference joint required")
    Qa, Qb = np.array(a.basis_rows), np.array(b.basis_rows)
    # Member interiors must extend in opposite directions from the joint.
    outward_a = (1 if left_end == "i" else -1)*Qa[0]
    outward_b = (1 if right_end == "i" else -1)*Qb[0]
    if np.linalg.norm(outward_a+outward_b) > 1e-12:
        raise ValueError("collinear continuation required, not a kink or overlapping ends")
    la, lb = a.field.layout, b.field.layout
    n = len(la.fiber_id)
    if (type(right_indices) is not tuple or len(right_indices) != n
            or len(lb.fiber_id) != n or any(type(i) is not int for i in right_indices)
            or set(right_indices) != set(range(n))):
        raise ValueError("explicit complete fibre bijection required")
    perm = np.array(right_indices)
    pa = la.centroid_loc_yz_m @ Qa[1:]
    pb = lb.centroid_loc_yz_m[perm] @ Qb[1:]
    radius = max(float(np.max(np.linalg.norm(pa, axis=1))),
                 float(np.max(np.linalg.norm(pb, axis=1))))
    defect = float(np.max(np.linalg.norm(pa-pb, axis=1)))
    # Compare offsets relative to the joint, not huge global positions.
    if radius <= 0 or defect > 1e-12*radius or not np.allclose(
        la.area_m2, lb.area_m2[perm], rtol=1e-12, atol=0.
    ):
        raise ValueError("physical fibre positions or areas differ")
    ua = a.field.coefficients_m2[:,None]*Qa[0]
    ub = b.field.coefficients_m2[perm,None]*Qb[0]
    scale = max(float(np.max(np.linalg.norm(ua,axis=1))),
                float(np.max(np.linalg.norm(ub,axis=1))))
    field_defect = float(np.max(np.linalg.norm(ua-ub,axis=1)))/scale
    if not np.isfinite(field_defect) or field_defect > 1e-12:
        raise ValueError("physical signed warping fields differ")
    return CollinearWarpingWitness(a.coordinate,b.coordinate,right_indices,
                                    float(Qa[0]@Qb[0]),defect,field_defect)


@dataclass(frozen=True, slots=True)
class WarpingRateBoundary:
    """Explicit reference end boundary; fixed rates are constraints, not penalties.

    Spring stiffness N m^3, rate 1/m, conjugate action N m^2.
    No global assembly or constraint enforcement.
    """

    kind: str
    reference_rate_rad_m: float = 0.
    stiffness_Nm3: float = 0.

    def __post_init__(self):
        if self.kind not in ("FREE", "FIXED", "SPRING"):
            raise ValueError("explicit warping boundary kind required")
        reference = exact_real(self.reference_rate_rad_m,"reference_rate_rad_m")
        stiffness = exact_real(self.stiffness_Nm3,"stiffness_Nm3")
        if ((self.kind == "SPRING" and stiffness <= 0)
            or (self.kind != "SPRING" and stiffness != 0)
            or (self.kind == "FREE" and reference != 0)):
            raise ValueError("invalid warping boundary parameters")
        object.__setattr__(self,"reference_rate_rad_m",reference)
        object.__setattr__(self,"stiffness_Nm3",stiffness)

    def contribution(self, rate_rad_m):
        """Return energy J, conjugate residual N m², tangent N m³."""
        rate = exact_real(rate_rad_m,"rate_rad_m")
        if self.kind == "FIXED":
            raise ValueError("fixed warping rate needs an explicit constraint, not a spring")
        if self.kind == "FREE":
            return 0., 0., 0.
        delta = rate-self.reference_rate_rad_m
        k = self.stiffness_Nm3
        result = .5*k*delta**2,k*delta,k
        if not np.isfinite(result).all():
            raise ValueError("nonfinite spring contribution")
        return result

    def prescribed_rate(self):
        if self.kind != "FIXED":
            raise ValueError("no prescribed warping rate for this boundary")
        return self.reference_rate_rad_m
