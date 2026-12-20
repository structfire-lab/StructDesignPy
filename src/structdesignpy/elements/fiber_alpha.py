"""Private C0 geodesic independent-alpha beam, reference Green work.

First-party D2 independent_alpha_beam/channel_green_metric reused. Normal
stress is history-dependent; shear is elastic. No GJ or EIw supplement,
no alpha=twist constraint, no transverse strain energy or locking cure.
"""

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.spatial.transform import Rotation

from ..core.element_inputs import exact_real, real_array
from structdesignpy.core import Dof
from structdesignpy.constraints.warping_owner import CoordinateKey, OwnerKind
from structdesignpy.core.kinematics.spatial import NodePose3D
from ..sections.alpha_field import AlphaField
from ..sections.ambient_fiber import AmbientFiberSection
from .corotational3d import _dot, _log_rotation, _skew, _trial_jet
from .fiber_history import (
    ArraySnapshot, FiberElementState, FiberLineageError, StationHistory, StationTrialRecord,
)
from .fiber_warping import _digest
from .frame3d import ReferenceFrame3D

_MECH = np.r_[0:6, 7:13]
_EYE = np.eye(3)
DOF_ORDER = ("ux_i", "uy_i", "uz_i", "rx_i", "ry_i", "rz_i", "alpha_i",
             "ux_j", "uy_j", "uz_j", "rx_j", "ry_j", "rz_j", "alpha_j")


def _exp_jet(w):
    # D2 Rodrigues; Taylor in squared angle avoids differentiation at norm zero.
    a = _skew(w)
    s = _dot(w, w)
    if s.v < 1e-4:
        sinc = 1+s*(-1/6+s*(1/120+s*(-1/5040+s/362880)))
        cosc = .5+s*(-1/24+s*(1/720+s*(-1/40320+s/3628800)))
    else:
        t = s.sqrt()
        sinc = t._unary(math.sin(t.v), math.cos(t.v), -math.sin(t.v))/t
        z = t*.5
        half = z._unary(math.sin(z.v), math.cos(z.v), -math.sin(z.v))
        cosc = 2*half*half/s
    return np.eye(3, dtype=object)+a*sinc+(a@a)*cosc


def _kinematics(frame, pi, pj):
    if type(pi) is not NodePose3D or type(pj) is not NodePose3D:
        raise ValueError("exact node poses required")
    if pi.reference_position_m != frame.origin_m or pj.reference_position_m != frame.end_m:
        raise ValueError("reference endpoint mismatch")
    L, Q = frame.length_m, frame.basis.T
    relative = (pi.rotation @ Q).T @ (pj.rotation @ Q)
    if np.pi - Rotation.from_matrix(relative).magnitude() <= 1e-6:
        raise ValueError("relative director rotation near pi unsupported")
    ti, Ri = _trial_jet(pi, 0)
    tj, Rj = _trial_jet(pj, 6)
    Di, Dj = Ri @ Q, Rj @ Q
    p = (np.array(frame.reference_chord_m)+np.array(pj.displacement_m)
         - pi.displacement_m+tj-ti)/L
    if np.linalg.norm([x.v for x in p]) <= 1e-12:
        raise ValueError("collapsed reference-axis chord")
    return Di, _log_rotation(Di.T @ Dj), p


def _mapping(kin, L, t, ai, aj):
    Di, w, p = kin
    director = Di @ _exp_jet(w*t)
    jets = (*(director.T @ p-_EYE[0]), *(w/L))
    q = np.array([*(x.v for x in jets), (1-t)*ai+t*aj, (aj-ai)/L])
    J = np.zeros((8, 14))
    J[:6, _MECH] = np.stack([x.g for x in jets])
    J[6, [6, 13]], J[7, [6, 13]] = [1-t, t], [-1/L, 1/L]
    H = np.zeros((6, 14, 14))
    for j, x in enumerate(jets):
        H[j][np.ix_(_MECH, _MECH)] = x.h
    return q, J, H


def metric_variations(warping, q):
    """Return [E11,2E12,2E13], gradients and full material-point Hessians.

    X = r + R(rho+c*alpha*e1). The metric orientation must be positive.
    The remaining Green strain components deliberately carry no stress.
    """
    if type(warping) is not AlphaField:
        raise ValueError("explicit independent-alpha field required")
    q = real_array(q, (8,))
    c, grad = warping.coefficients_m2, warping.gradient_m
    n = len(c)
    rho = np.column_stack((np.zeros(n), warping.layout.centroid_loc_yz_m))
    arm = rho + c[:, None]*q[6]*_EYE[0]
    gx = _EYE[0]+q[:3]+np.cross(q[3:6], arm)+c[:, None]*q[7]*_EYE[0]
    gy = _EYE[1]+grad[:, 0, None]*q[6]*_EYE[0]
    gz = _EYE[2]+grad[:, 1, None]*q[6]*_EYE[0]
    if np.any(np.einsum("ni,ni->n", gx, np.cross(gy, gz)) <= 0):
        raise ValueError("nonpositive material metric orientation")
    Jx = np.zeros((n, 3, 8))
    Jy, Jz = np.zeros_like(Jx), np.zeros_like(Jx)
    Jx[:, :, :3] = _EYE
    for i in range(3):
        Jx[:, :, 3+i] = np.cross(_EYE[i], arm)
    Jx[:, :, 6] = c[:, None]*np.cross(q[3:6], _EYE[0])
    Jx[:, :, 7] = c[:, None]*_EYE[0]
    Jy[:, 0, 6], Jz[:, 0, 6] = grad.T
    Hx = np.zeros((n, 3, 8, 8))
    for i in range(3):
        h = c[:, None]*np.cross(_EYE[i], _EYE[0])
        Hx[:, :, 3+i, 6] = Hx[:, :, 6, 3+i] = h
    strain = np.column_stack((.5*(np.einsum("ni,ni->n", gx, gx)-1),
                              np.einsum("ni,ni->n", gx, gy),
                              np.einsum("ni,ni->n", gx, gz)))
    B = np.empty((n, 3, 8))
    H = np.empty((n, 3, 8, 8))
    B[:, 0] = np.einsum("ni,nia->na", gx, Jx)
    H[:, 0] = np.einsum("nia,nib->nab", Jx, Jx)+np.einsum("ni,niab->nab", gx, Hx)
    for j, (g, J) in enumerate(((gy, Jy), (gz, Jz)), 1):
        B[:, j] = np.einsum("ni,nia->na", g, Jx)+np.einsum("ni,nia->na", gx, J)
        cross = np.einsum("nia,nib->nab", Jx, J)
        H[:, j] = cross+cross.transpose(0, 2, 1)+np.einsum("ni,niab->nab", g, Hx)
    if not all(np.isfinite(x).all() for x in (strain, B, H)):
        raise ValueError("nonfinite metric variations")
    return strain, B, H


def section_response(area, G, metric, normal_stress, normal_tangent):
    """Reference work conjugacy; return force, material and stress geometry blocks."""
    strain, B, H = metric
    stress = np.column_stack((normal_stress, G*strain[:, 1], G*strain[:, 2]))
    D = np.column_stack((normal_tangent, G, G))
    force = np.einsum("n,ni,nia->a", area, stress, B)
    km = np.einsum("n,ni,nia,nib->ab", area, D, B, B, optimize=True)
    kg = np.einsum("n,ni,niab->ab", area, stress, H, optimize=True)
    return force, km, kg


@dataclass(frozen=True, slots=True, eq=False)
class AlphaFiberTrial:
    parent: FiberElementState
    candidate: FiberElementState
    station_results: tuple[StationTrialRecord, ...]
    poses: tuple[NodePose3D, NodePose3D]
    alpha_per_m: tuple[float, float]
    _force: ArraySnapshot
    _tangent: ArraySnapshot
    _chart: ArraySnapshot
    _material: ArraySnapshot
    _stress_geometry: ArraySnapshot
    _mapping_geometry: ArraySnapshot
    _station_q: ArraySnapshot
    _station_force: ArraySnapshot
    _binding: tuple

    @property
    def force(self):
        return self._force.view()

    @property
    def tangent(self):
        return self._tangent.view()

    @property
    def chart_hessian(self):
        return self._chart.view()

    @property
    def material_tangent(self):
        return self._material.view()

    @property
    def stress_geometric_tangent(self):
        return self._stress_geometry.view()

    @property
    def mapping_geometric_tangent(self):
        return self._mapping_geometry.view()

    @property
    def station_q(self):
        return self._station_q.view()

    @property
    def station_resultants(self):
        return self._station_force.view()


@dataclass(frozen=True, slots=True, eq=False)
class AlphaFiberFrame3D:
    """C0 director/centerline/alpha, full reference-length Gauss integration.

    Not an EB beam: transverse shear is retained and slender bending may lock.
    No global registry/assembly, thermal material, external load or alpha tying.
    Common normal law is interpreted as Green-conjugate at each point; it is not
    a multiaxial plasticity model. Shear does not enter the yield criterion.
    """

    element_id: str
    frame: ReferenceFrame3D
    section: AmbientFiberSection
    warping_field: AlphaField
    shear_modulus_Pa: object
    station_count: int = 3
    rule: tuple = field(init=False)
    history: StationHistory = field(init=False, repr=False)
    _G: ArraySnapshot = field(init=False, repr=False)

    def __post_init__(self):
        if (type(self.frame) is not ReferenceFrame3D
                or type(self.section) is not AmbientFiberSection
                or type(self.warping_field) is not AlphaField
                or self.warping_field.layout is not self.section.layout):
            raise ValueError("exact reference and independent field/layout binding required")
        G = real_array(self.shear_modulus_Pa, (len(self.section.layout.fiber_id),))
        if (np.any(G <= 0) or type(self.station_count) is not int
                or not 2 <= self.station_count <= 8):
            raise ValueError("positive ordered shear moduli and Gauss order 2..8 required")
        object.__setattr__(self, "shear_modulus_Pa", tuple(map(float, G)))
        object.__setattr__(self, "_G", ArraySnapshot.from_value(G, G.shape))
        xi, w = leggauss(self.station_count)
        rule = tuple((float(t), float(v)) for t, v in zip((xi+1)/2, w/2, strict=True))
        object.__setattr__(self, "rule", rule)
        object.__setattr__(self, "history", StationHistory(self.element_id, self.section, rule))

    def end_coordinates(self, node_ids):
        """Independent owner keys only, deliberately not a common W admission."""
        if type(node_ids) is not tuple or len(node_ids) != 2 or node_ids[0] == node_ids[1]:
            raise ValueError("two distinct node IDs required")
        identity = _digest({"field": self.warping_field.identity, "basis": self.frame.basis_rows})
        return tuple(CoordinateKey(node, Dof.W, f"{self.element_id}:{end}",
                                   OwnerKind.INDEPENDENT_ALPHA, identity)
                     for node, end in zip(node_ids, ("i", "j"), strict=True))

    def initialize_state(self):
        return self.history.initialize()

    def evaluate(self, parent, pose_i, pose_j, alpha_per_m):
        self.history.check(parent)
        ai, aj = (exact_real(v, "alpha_per_m") for v in alpha_per_m)
        kin = _kinematics(self.frame, pose_i, pose_j)
        length = self.frame.length_m
        mapped = tuple(_mapping(kin, length, t, ai, aj) for t, _ in self.rule)
        metrics = tuple(metric_variations(self.warping_field, q) for q, _, _ in mapped)
        trials = self.history.evaluate_point_strains(parent, tuple(m[0][:, 0] for m in metrics))
        area, G = self.section.layout.area_m2, self._G.view()
        force = np.zeros(14)
        km, kg, kh = (np.zeros((14, 14)) for _ in range(3))
        resultants = []
        for (_, w), (_, J, H), m, (out, mod) in zip(
            self.rule, mapped, metrics, trials, strict=True
        ):
            s, material, geometry = section_response(area, G, m, out.stress_Pa, mod)
            ell = length*w
            force += ell*J.T@s
            km += ell*J.T@material@J
            kg += ell*J.T@geometry@J
            kh += ell*np.einsum("a,aij->ij", s[:6], H)
            resultants.append(s)
        chart = km+kg+kh
        tangent = chart.copy()
        for block in (slice(3, 6), slice(10, 13)):
            tangent[block, block] -= .5*_skew(force[block])
        if not all(np.isfinite(x).all() for x in (force, chart, tangent)):
            raise ValueError("nonfinite independent-alpha trial")
        candidate, detached = self.history.complete(parent, tuple(t[0] for t in trials))
        arrays = (force, tangent, chart, km, kg, kh, np.array([q for q, _, _ in mapped]),
                  np.array(resultants))
        result = AlphaFiberTrial(parent, candidate, detached, (pose_i, pose_j), (ai, aj),
                                 *(ArraySnapshot.from_value(a, a.shape) for a in arrays), ())
        object.__setattr__(result, "_binding", (id(result), parent, candidate, detached))
        return result

    def accept_trial(self, current, trial):
        if type(trial) is not AlphaFiberTrial:
            raise FiberLineageError("foreign independent-alpha trial type")
        return self.history.adopt(current, trial)


@dataclass(frozen=True, slots=True)
class AlphaEndBoundary:
    """Independent-alpha natural action or explicit prescribed amplitude.

    Same units as a twist-rate boundary, different physical coordinate.
    No penalty enforcement or global assembly; spring adds external end energy.
    """

    coordinate: CoordinateKey
    kind: str
    reference_alpha_per_m: float = 0.0
    stiffness_Nm3: float = 0.0

    def __post_init__(self):
        if (type(self.coordinate) is not CoordinateKey
                or self.coordinate.owner_kind is not OwnerKind.INDEPENDENT_ALPHA):
            raise ValueError("exact independent-alpha coordinate required")
        a = exact_real(self.reference_alpha_per_m, "reference_alpha_per_m")
        k = exact_real(self.stiffness_Nm3, "stiffness_Nm3")
        if (self.kind not in ("FREE", "FIXED", "SPRING")
                or (self.kind == "SPRING" and k <= 0)
                or (self.kind != "SPRING" and k != 0)
                or (self.kind == "FREE" and a != 0)):
            raise ValueError("invalid alpha boundary parameters")
        object.__setattr__(self, "reference_alpha_per_m", a)
        object.__setattr__(self, "stiffness_Nm3", k)

    def contribution(self, alpha_per_m):
        """Added energy J, end action N m² and tangent N m³."""
        a = exact_real(alpha_per_m, "alpha_per_m")
        if self.kind == "FIXED":
            raise ValueError("fixed alpha requires an explicit constraint")
        k = self.stiffness_Nm3
        delta = a-self.reference_alpha_per_m
        result = .5*k*delta*delta, k*delta, k
        if not np.isfinite(result).all():
            raise ValueError("nonfinite alpha boundary contribution")
        return result

    def prescribed_alpha(self):
        if self.kind != "FIXED":
            raise ValueError("alpha is not prescribed")
        return self.reference_alpha_per_m
