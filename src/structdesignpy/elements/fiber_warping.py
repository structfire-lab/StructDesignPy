"""Private D2 signed twist-rate fibre element and limited continuity witness.

Origin: first-party basic_warping.py, warping_section.py, physical_warping.py,
 global_warping.py (physical convention). Reference-length Euler-Bernoulli
 chord chart, quadratic local slopes/twist, fixed-parent ambient normal stress.
 NOT an independent-alpha element, full Green-metric beam or global W admission.
"""

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np
from numpy.polynomial.legendre import leggauss

from ..core.element_inputs import exact_real, real_array
from structdesignpy.core import Dof
from structdesignpy.constraints.warping_owner import CoordinateKey, OwnerKind
from structdesignpy.core.kinematics.spatial import NodePose3D, corotating_kinematics
from ..sections.ambient_fiber import AmbientFiberSection
from ..sections.fiber_geometry import FiberLayout3D
from .corotational3d import _atan2, _deformation_and_basis_jets, _skew, _trial_jet
from .fiber_history import (
    ArraySnapshot,
    FiberElementState,
    FiberLineageError,
    StationHistory,
    StationTrialRecord,
)
from .frame3d import ReferenceFrame3D
from .spatial import SPATIAL_DOFS
from .twist_warping import hermite

_MECHANICAL = np.r_[0:6, 7:13]
_CONVENTION = "M1_RIGHT_HANDED_PLUS_COEFFICIENT"


def _digest(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"))
                          .encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True, eq=False, init=False)
class SignedWarpingField:
    """Explicit signed u_x=c*phi' field, m², in the reference shear-centre axes.

    Caller supplies a qualified or manufactured field. A section name, J or
    unsigned Cw alone cannot define this field. No numerical section PDE here.
    """

    layout: FiberLayout3D
    source_id: str
    convention: str
    identity: str
    _coefficients: bytes

    def __init__(self, layout, coefficients_m2, *, source_id, convention):
        if type(layout) is not FiberLayout3D:
            raise ValueError("exact ordered fibre layout required")
        if (convention != _CONVENTION or type(source_id) is not str
                or not source_id.strip() or "\0" in source_id):
            raise ValueError("explicit physical signed field and source required")
        c = real_array(coefficients_m2, (len(layout.fiber_id),))
        y, z = layout.centroid_loc_yz_m.T
        radius = float(np.max(np.abs(layout.centroid_loc_yz_m)))
        area = layout.area_m2
        iw = float(area @ c**2)
        if radius <= 0 or not np.isfinite(iw) or iw <= 0:
            raise ValueError("nonzero finite signed open-section field required")
        # Restrict this candidate to the normalized D2 field about the supplied
        # shear centre; coupled/non-normalized or closed-section models are separate.
        B = np.column_stack((np.ones(len(y)), z / radius, -y / radius))
        defect = np.max(np.abs(B.T @ (area * c)))
        normalization = np.sqrt(np.sum(area) * iw)
        if not np.isfinite([defect, normalization]).all() or defect > 1e-10 * normalization:
            raise ValueError("signed field not normalized against axial and bending modes")
        identity = _digest({
            "convention": convention, "ids": layout.fiber_id,
            "source_ids": layout.source_fiber_id.tobytes().hex(),
            "yz": layout.centroid_loc_yz_m.tobytes().hex(),
            "area": area.tobytes().hex(), "mapping": layout.material_index.tobytes().hex(),
            "coefficients": c.tobytes().hex(),
        })
        for name, value in (
            ("layout", layout),
            ("source_id", source_id),
            ("identity", identity),
            ("convention", convention),
            ("_coefficients", c.tobytes()),
        ):
            object.__setattr__(self, name, value)

    @property
    def coefficients_m2(self):
        return np.frombuffer(self._coefficients, dtype=np.float64)

    @property
    def warping_constant_m6(self):
        return float(self.layout.area_m2 @ self.coefficients_m2**2)


@dataclass(frozen=True, slots=True, eq=False)
class WarpingEndOwner:
    element_id: str
    end: str
    coordinate: CoordinateKey
    position_m: tuple
    basis_rows: tuple
    field: SignedWarpingField


@dataclass(frozen=True, slots=True)
class WarpingContinuityWitness:
    """Sufficient same-axis reference field compatibility, not a global DOF tie."""

    left: CoordinateKey
    right: CoordinateKey
    coefficient: float


def same_oriented_field_continuity(left, right):
    """Only identical ordered signed fields in identical reference axes are admitted.

    Opposite/rotated axes, different fields, and independent alpha need a separate
    displacement transformation proof. Even a returned witness cannot modify the
    common W admission or create a constraint automatically.
    """
    if type(left) is not WarpingEndOwner or type(right) is not WarpingEndOwner:
        raise ValueError("explicit end owner records required")
    for owner in (left, right):
        if (
            type(owner.coordinate) is not CoordinateKey
            or type(owner.field) is not SignedWarpingField
            or owner.end not in ("i", "j")
            or owner.coordinate.rate_owner != f"{owner.element_id}:{owner.end}"
            or owner.coordinate.field_identity != _digest({
                "field": owner.field.identity, "basis": owner.basis_rows
            })
        ):
            raise ValueError("invalid signed end owner binding")
    a, b = left.coordinate, right.coordinate
    if (
        a.dof is not Dof.W or b.dof is not Dof.W
        or a.owner_kind is not OwnerKind.TWIST_RATE or b.owner_kind is not OwnerKind.TWIST_RATE
        or left.element_id == right.element_id or a.rate_owner == b.rate_owner
        or left.end == right.end
        or a.node_id != b.node_id or left.position_m != right.position_m
        or left.basis_rows != right.basis_rows or left.field.identity != right.field.identity
        or a.field_identity != b.field_identity
    ):
        raise ValueError("no same-oriented signed warping continuity witness")
    return WarpingContinuityWitness(a, b, 1.0)


def _interpolation(length_m, xi):
    # Legacy D2 order: extension, v_i,v_j,w_i,w_j, phi_i,psi_i,phi_j,psi_j.
    N, dN, ddN, _ = hermite(length_m, xi)
    B = np.zeros((8, 9))
    B[0, 0] = 1 / length_m
    B[1, 3:5] = -ddN[[1, 3]]
    B[2, 1:3] = ddN[[1, 3]]
    B[3, 5:9], B[4, 5:9] = ddN, dN
    B[5, 1:3], B[6, 3:5], B[7, 5:9] = dN[[1, 3]], dN[[1, 3]], N
    return B


def _mapping(frame, pose_i, pose_j, rates):
    """Reuse the D2 swing-twist chart and D1 analytical second-order jets."""
    if type(pose_i) is not NodePose3D or type(pose_j) is not NodePose3D:
        raise ValueError("exact node poses required")
    rate_i, rate_j = real_array(rates, (2,))
    Q, extension, _ = corotating_kinematics(frame, pose_i, pose_j)
    values = []
    for pose in (pose_i, pose_j):
        R = Q @ pose.rotation @ frame.basis.T
        if R[0, 0] <= 0.5:
            raise ValueError("forward director outside research chart")
        phi = np.arctan2(R[2, 1] - R[1, 2], R[1, 1] + R[2, 2])
        if np.pi - abs(phi) <= 1e-8:
            raise ValueError("relative twist near branch cut")
        values.append((R[1, 0] / R[0, 0], R[2, 0] / R[0, 0], phi))
    (vi, wi, pi), (vj, wj, pj) = values
    basic = np.array([extension, vi, vj, wi, wj, pi, rate_i, pj, rate_j])
    d, basis = _deformation_and_basis_jets(frame, pose_i, pose_j)
    local = []
    for pose, offset in ((pose_i, 0), (pose_j, 6)):
        _, R = _trial_jet(pose, offset)
        R = basis @ (frame.basis @ R @ frame.basis.T)
        local.append((R[1, 0] / R[0, 0], R[2, 0] / R[0, 0],
                      _atan2(R[2, 1] - R[1, 2], R[1, 1] + R[2, 2])))
    (vi, wi, pi), (vj, wj, pj) = local
    J, hess = np.zeros((9, 14)), np.zeros((9, 14, 14))
    for row, jet in ((0, d[6]), (1, vi), (2, vj), (3, wi), (4, wj), (5, pi), (7, pj)):
        if not np.isclose(jet.v, basic[row], rtol=1e-10, atol=1e-12):
            raise ValueError("warping value/derivative chart mismatch")
        J[row, _MECHANICAL] = jet.g
        hess[row][np.ix_(_MECHANICAL, _MECHANICAL)] = jet.h
    J[6, 6] = J[8, 13] = 1.0
    return basic, J, hess


def _normal_strain(field, deformation):
    eps, ky, kz, chi, rate, v, w, phi = deformation
    y, z = field.layout.centroid_loc_yz_m.T
    radius2, c = y*y + z*z, field.coefficients_m2
    normal = np.column_stack((np.ones(len(y)), z, -y, radius2, c))
    q = np.array([eps + 0.5*(v*v+w*w), ky+phi*kz, kz-phi*ky, 0.5*rate*rate, chi])
    strain = normal @ q
    B = np.column_stack((np.ones(len(y)), z+y*phi, -y+z*phi, c, radius2*rate,
                         np.full(len(y), v), np.full(len(y), w), z*kz+y*ky))
    return strain, B, normal


@dataclass(frozen=True, slots=True, eq=False)
class WarpingFiberTrial:
    parent: FiberElementState
    candidate: FiberElementState
    station_results: tuple[StationTrialRecord, ...]
    poses: tuple[NodePose3D, NodePose3D]
    rates_rad_m: tuple[float, float]
    _basic_deformation: ArraySnapshot
    _basic_force: ArraySnapshot
    _basic_tangent: ArraySnapshot
    _material_basic_tangent: ArraySnapshot
    _stress_geometric_basic_tangent: ArraySnapshot
    _force: ArraySnapshot
    _tangent: ArraySnapshot
    _chart_hessian: ArraySnapshot
    _station_resultants: ArraySnapshot
    _binding: tuple

    @property
    def basic_deformation(self):
        return self._basic_deformation.view()

    @property
    def basic_force(self):
        return self._basic_force.view()

    @property
    def basic_tangent(self):
        return self._basic_tangent.view()

    @property
    def material_basic_tangent(self):
        return self._material_basic_tangent.view()

    @property
    def stress_geometric_basic_tangent(self):
        return self._stress_geometric_basic_tangent.view()

    @property
    def force(self):
        return self._force.view()

    @property
    def tangent(self):
        return self._tangent.view()

    @property
    def chart_hessian(self):
        return self._chart_hessian.view()

    @property
    def station_resultants(self):
        return self._station_resultants.view()

@dataclass(frozen=True, slots=True, eq=False)
class WarpingFiberFrame3D:
    """Stateful normal-stress fibres with independent Hermite twist rates at ends.

    Signed normal warping stress and Wagner terms are integrated in the same
    strain; constant GJ is added exactly once. No extra EIw or EB torsion block.
    Small local slope/twist research chart, no global W assembly or loads.
    """

    element_id: str
    frame: ReferenceFrame3D
    section: AmbientFiberSection
    warping_field: SignedWarpingField
    torsional_rigidity_Nm2: float
    station_count: int = 5
    rule: tuple = field(init=False)
    history: StationHistory = field(init=False, repr=False)
    node_dofs = (*SPATIAL_DOFS, Dof.W)

    def __post_init__(self):
        if (type(self.frame) is not ReferenceFrame3D
                or type(self.section) is not AmbientFiberSection
                or type(self.warping_field) is not SignedWarpingField
                or self.warping_field.layout is not self.section.layout):
            raise ValueError("exact reference and signed field/layout binding required")
        gj = exact_real(self.torsional_rigidity_Nm2, "torsional_rigidity_Nm2")
        if gj <= 0 or type(self.station_count) is not int or self.station_count not in (5, 7, 12):
            raise ValueError("positive GJ and 5/7/12 Gauss stations required")
        xi, weights = leggauss(self.station_count)
        rule = tuple((float(t), float(w)) for t,w in zip((xi+1)/2, weights/2, strict=True))
        object.__setattr__(self, "torsional_rigidity_Nm2", gj)
        object.__setattr__(self, "rule", rule)
        object.__setattr__(self, "history", StationHistory(self.element_id, self.section, rule))

    @property
    def reference_endpoints_m(self):
        return self.frame.origin_m, self.frame.end_m

    def end_owners(self, node_ids):
        if type(node_ids) is not tuple or len(node_ids) != 2 or node_ids[0] == node_ids[1]:
            raise ValueError("two distinct explicit node IDs required")
        identity = _digest({"field": self.warping_field.identity,
                            "basis": self.frame.basis_rows})
        return tuple(
            WarpingEndOwner(self.element_id, end, CoordinateKey(node, Dof.W,
                f"{self.element_id}:{end}", OwnerKind.TWIST_RATE, identity),
                position, self.frame.basis_rows, self.warping_field)
            for end, node, position in zip(("i", "j"), node_ids,
                                          self.reference_endpoints_m, strict=True)
        )

    def initialize_state(self):
        return self.history.initialize()

    def evaluate(self, parent, pose_i, pose_j, rates_rad_m):
        self.history.check(parent)
        rates = real_array(rates_rad_m, (2,))
        basic, J, hess = _mapping(self.frame, pose_i, pose_j, rates)
        length = self.frame.length_m
        operators = tuple(_interpolation(length, xi) for xi, _ in self.rule)
        deformations = tuple(B @ basic for B in operators)
        radius = float(np.max(np.linalg.norm(self.section.layout.centroid_loc_yz_m, axis=1)))
        # Explicit limited chart; do not extrapolate the quadratic D2 strain model.
        if abs(basic[0]/length) > 0.01 or any(
            max(abs(e[5]), abs(e[6]), abs(e[7]), abs(e[4])*radius) > 0.2 for e in deformations
        ):
            raise ValueError("outside small-local-slope/twist research scope")
        fields = tuple(_normal_strain(self.warping_field, e) for e in deformations)
        point_trials = self.history.evaluate_point_strains(parent, tuple(x[0] for x in fields))
        area = self.section.layout.area_m2
        force, km, kg = np.zeros(9), np.zeros((9, 9)), np.zeros((9, 9))
        station_resultants = []
        for (_, w), A, e, (_, B, normal), (out, modulus) in zip(
            self.rule, operators, deformations, fields, point_trials, strict=True
        ):
            ell = length * w
            stress = area * out.stress_Pa
            s = normal.T @ stress  # [N, My, Mz, Wagner resultant, B]
            torque = self.torsional_rigidity_Nm2 * e[4]
            g = B.T @ stress
            g[4] += torque
            material = B.T @ ((area * modulus)[:, None] * B)
            material[4, 4] += self.torsional_rigidity_Nm2
            geometric = np.zeros((8, 8))
            geometric[5, 5] = geometric[6, 6] = s[0]
            geometric[2, 7] = geometric[7, 2] = s[1]
            geometric[1, 7] = geometric[7, 1] = -s[2]
            geometric[4, 4] = s[3]  # Wagner stress tangent, exactly once.
            force += ell * A.T @ g
            km += ell * A.T @ material @ A
            kg += ell * A.T @ geometric @ A
            station_resultants.append(np.r_[s, torque])
        K = km + kg
        spatial_force = J.T @ force
        chart = J.T @ K @ J + np.einsum("a,aij->ij", force, hess)
        tangent = chart.copy()
        for block in (slice(3, 6), slice(10, 13)):
            tangent[block, block] -= 0.5 * _skew(spatial_force[block])
        if not all(np.isfinite(x).all() for x in (force, K, spatial_force, tangent, chart)):
            raise ValueError("nonfinite warping trial")
        candidate, detached = self.history.complete(parent, tuple(t[0] for t in point_trials))
        result = WarpingFiberTrial(
            parent, candidate, detached, (pose_i, pose_j), tuple(rates),
            ArraySnapshot.from_value(basic, (9,)),
            ArraySnapshot.from_value(force, (9,)),
            ArraySnapshot.from_value(K, (9, 9)),
            ArraySnapshot.from_value(km, (9, 9)),
            ArraySnapshot.from_value(kg, (9, 9)),
            ArraySnapshot.from_value(spatial_force, (14,)),
            ArraySnapshot.from_value(tangent, (14, 14)),
            ArraySnapshot.from_value(chart, (14, 14)),
            ArraySnapshot.from_value(station_resultants, (self.station_count, 6)),
            (),
        )
        object.__setattr__(result, "_binding", (id(result), parent, candidate, detached))
        return result

    def accept_trial(self, current, trial):
        if type(trial) is not WarpingFiberTrial:
            raise FiberLineageError("foreign warping trial type")
        return self.history.adopt(current, trial)
