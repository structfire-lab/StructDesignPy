"""Private compatible-alpha joint adapter, not a global W admission service.

A declared scalar normalization relates two discrete physical warping fields.
The same constant pullback acts on virtual work and the left-spatial tangent.
Both element histories remain independent; no accepted state is published here.
"""

from dataclasses import dataclass

import numpy as np

from ..core.element_inputs import exact_real, real_array
from structdesignpy.core.kinematics.spatial import NodePose3D
from .fiber_alpha import AlphaEndBoundary
from .fiber_alpha_compatible import CompatibleAlphaFiberFrame3D
from .fiber_history import ArraySnapshot


_TOL = 1e-12


def _relative_defect(a, b):
    """Relative maximum component defect, independently scaled by quantity."""
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("nonfinite physical field")
    scale = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("nonzero finite physical field required")
    return float(np.max(np.abs(a / scale - b / scale)))


def _end_index(end):
    if end not in ("i", "j"):
        raise ValueError("explicit i/j member end required")
    return 0 if end == "i" else 1


def _field_check(left, right, indices, ratio):
    a, b = left.warping_field, right.warping_field
    Qa, Qb = left.frame.basis, right.frame.basis
    la, lb = a.layout, b.layout
    n = len(la.fiber_id)
    if (
        type(indices) is not tuple or len(indices) != n or len(lb.fiber_id) != n
        or any(type(i) is not int for i in indices) or set(indices) != set(range(n))
    ):
        raise ValueError("explicit complete fibre bijection required")
    perm = np.array(indices, dtype=np.int64)
    pa = la.centroid_loc_yz_m @ Qa[1:]
    pb = lb.centroid_loc_yz_m[perm] @ Qb[1:]
    position_defect = _relative_defect(pa, pb)
    if position_defect > _TOL or not np.allclose(
        la.area_m2, lb.area_m2[perm], rtol=_TOL, atol=0.
    ):
        raise ValueError("physical fibre positions or areas differ")
    # Displacement per scalar and its derivative in the transverse global plane.
    ua = a.coefficients_m2[:, None] * Qa[0]
    ub = b.coefficients_m2[perm, None] * Qb[0]
    ga = np.einsum("i,nj->nij", Qa[0], a.gradient_m @ Qa[1:])
    gb = np.einsum("i,nj->nij", Qb[0], b.gradient_m[perm] @ Qb[1:])
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        value_defect = _relative_defect(ua, ratio * ub)
        gradient_defect = _relative_defect(ga, ratio * gb)
    if not np.isfinite([value_defect, gradient_defect]).all():
        raise ValueError("nonfinite field comparison")
    if value_defect > _TOL:
        raise ValueError("signed physical alpha displacement differs")
    if gradient_defect > _TOL:
        raise ValueError("signed physical alpha gradient differs")
    return position_defect, value_defect, gradient_defect


@dataclass(frozen=True, slots=True, eq=False)
class AlphaPairTrial:
    """Two detached element trials and their work-conjugate pair projections."""

    left: object
    right: object
    _force: ArraySnapshot
    _tangent: ArraySnapshot
    _chart: ArraySnapshot

    @property
    def force(self):
        return self._force.view()

    @property
    def tangent(self):
        return self._tangent.view()

    @property
    def chart_hessian(self):
        return self._chart.view()


@dataclass(frozen=True, slots=True, eq=False, init=False)
class CompatibleAlphaJoint:
    """Explicit collinear two-member joint, with a common mechanical node pose.

    Reduced order: left remote node, joint, right remote node; each [U,R,alpha].
    The reduced joint alpha is the LEFT coordinate. The RIGHT joint amplitude
    is ratio times that value. Remote alpha values keep their own field units.
    This is a sampled reference-field witness, not proof of real joint rigidity.
    """

    left: CompatibleAlphaFiberFrame3D
    right: CompatibleAlphaFiberFrame3D
    left_end: int
    right_end: int
    node_ids: tuple
    reference_positions_m: tuple
    alpha_coordinates: tuple
    right_joint_coordinate: object
    ratio: float
    right_indices: tuple
    defects: tuple
    _projection: ArraySnapshot

    def __init__(self, left, left_nodes, left_end, right, right_nodes, right_end,
                 right_indices, *, right_per_left):
        if type(left) is not CompatibleAlphaFiberFrame3D or type(right) is not type(left):
            raise ValueError("exact compatible independent-alpha elements required")
        a, b = left.base, right.base
        if left is right or a.element_id == b.element_id or left.history is right.history:
            raise ValueError("distinct element and station owners required")
        ratio = exact_real(right_per_left, "right_per_left")
        if ratio == 0:
            raise ValueError("nonzero explicit alpha normalization required")
        i, j = _end_index(left_end), _end_index(right_end)
        ka, kb = left.end_coordinates(left_nodes), right.end_coordinates(right_nodes)
        pa = (a.frame.origin_m, a.frame.end_m)
        pb = (b.frame.origin_m, b.frame.end_m)
        nodes = (ka[1-i].node_id, ka[i].node_id, kb[1-j].node_id)
        if ka[i].node_id != kb[j].node_id or pa[i] != pb[j] or len(set(nodes)) != 3:
            raise ValueError("same exact reference joint and three distinct nodes required")
        if np.linalg.norm((1-2*i)*a.frame.basis[0]+(1-2*j)*b.frame.basis[0]) > _TOL:
            raise ValueError("collinear continuation required")
        defects = _field_check(a, b, right_indices, ratio)
        # Rows follow the actual i/j element order, not physical left/right order.
        P = np.zeros((28, 21))
        for start, end, remote, factor in ((0, i, 0, 1.), (14, j, 14, ratio)):
            for k in range(2):
                target = 7 if k == end else remote
                row = start+7*k
                P[row:row+7, target:target+7] = np.eye(7)
                if k == end:
                    P[row+6, target+6] = factor
        attrs = {
            "left": left, "right": right, "left_end": i, "right_end": j,
            "node_ids": nodes, "reference_positions_m": (pa[1-i], pa[i], pb[1-j]),
            "alpha_coordinates": (ka[1-i], ka[i], kb[1-j]),
            "right_joint_coordinate": kb[j], "ratio": ratio, "right_indices": right_indices,
            "defects": defects, "_projection": ArraySnapshot.from_value(P, P.shape),
        }
        for name, value in attrs.items():
            object.__setattr__(self, name, value)

    @property
    def projection(self):
        return self._projection.view()

    @property
    def constraint_row(self):
        """Constraint on ordered left/right joint amplitudes, not a penalty."""
        return (-self.ratio, 1.)

    def project_end_actions(self, actions_Nm2, tangent_Nm3):
        a = real_array(actions_Nm2, (2,))
        k = real_array(tangent_Nm3, (2, 2))
        p = np.array([1., self.ratio])
        return (exact_real(float(p @ a), "joint_action_Nm2"),
                exact_real(float(p @ k @ p), "joint_tangent_Nm3"))

    def project_boundary(self, boundary, joint_alpha_per_m):
        """Pull back one joint-end spring/free contribution, or fixed coordinate."""
        if type(boundary) is not AlphaEndBoundary:
            raise ValueError("exact independent-alpha boundary required")
        if boundary.coordinate == self.alpha_coordinates[1]:
            factor = 1.
        elif boundary.coordinate == self.right_joint_coordinate:
            factor = self.ratio
        else:
            raise ValueError("boundary does not own this joint end")
        if boundary.kind == "FIXED":
            raise ValueError("fixed boundary requires prescribed_joint_alpha")
        a = exact_real(joint_alpha_per_m, "joint_alpha_per_m")
        energy, action, tangent = boundary.contribution(factor*a)
        return tuple(exact_real(float(v), "projected_boundary") for v in
                     (energy, factor*action, factor*factor*tangent))

    def prescribed_joint_alpha(self, boundary):
        if type(boundary) is not AlphaEndBoundary or boundary.kind != "FIXED":
            raise ValueError("fixed independent-alpha boundary required")
        if boundary.coordinate == self.alpha_coordinates[1]:
            return boundary.prescribed_alpha()
        if boundary.coordinate == self.right_joint_coordinate:
            return exact_real(boundary.prescribed_alpha()/self.ratio, "joint_alpha_per_m")
        raise ValueError("boundary does not own this joint end")

    def evaluate(self, parents, poses, alpha_per_m):
        """Evaluate both children from fixed parents; never accept or commit either."""
        if type(parents) is not tuple or len(parents) != 2:
            raise ValueError("two ordered element parents required")
        self.left.history.check(parents[0])
        self.right.history.check(parents[1])
        if (type(poses) is not tuple or len(poses) != 3
                or any(type(p) is not NodePose3D for p in poses)
                or tuple(p.reference_position_m for p in poses) != self.reference_positions_m):
            raise ValueError("three exact poses with a single shared joint pose required")
        a, joint, b = real_array(alpha_per_m, (3,))
        trials = []
        for e, p, end, remote, value, factor in (
            (self.left, parents[0], self.left_end, poses[0], a, 1.),
            (self.right, parents[1], self.right_end, poses[2], b, self.ratio),
        ):
            x = exact_real(float(factor*joint), "child_joint_alpha_per_m")
            ep = (poses[1], remote) if end == 0 else (remote, poses[1])
            ea = (x, value) if end == 0 else (value, x)
            trials.append(e.evaluate(p, *ep, ea))
        # A failure above returns no pair candidate. Child histories are immutable.
        P = self.projection
        force = P.T @ np.concatenate([t.force for t in trials])
        matrices = []
        for name in ("tangent", "chart_hessian"):
            matrices.append(P[:14].T @ getattr(trials[0], name) @ P[:14]
                            + P[14:].T @ getattr(trials[1], name) @ P[14:])
        return AlphaPairTrial(*trials, ArraySnapshot.from_value(force, (21,)),
                              *(ArraySnapshot.from_value(k, (21, 21)) for k in matrices))
