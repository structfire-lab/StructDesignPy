"""Reference-line dead-force work for the existing small-local TWIST_RATE chart.

First-party derivation: fiber_warping._mapping/_interpolation, twist_warping.hermite
and corotational3d basis jets. No new material, GJ/EIw or global registration.
"""

from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss

from structdesignpy.core.element_inputs import exact_real, real_array
from structdesignpy.elements.corotational3d import _deformation_and_basis_jets
from structdesignpy.elements.fiber_alpha_assumed import _spatial
from structdesignpy.elements.fiber_bowing_load import AffineReferenceForce
from structdesignpy.elements.fiber_warping import WarpingFiberFrame3D, _interpolation, _mapping
from structdesignpy.elements.twist_warping import hermite
from structdesignpy.core.kinematics.spatial import NodePose3D

from .adapter import AdapterTrial, LoadPattern, evaluate
from .coordinate_graph import MemberRoster

_MECH = np.r_[0:6, 7:13]


@dataclass(frozen=True, slots=True)
class ReferenceLineForce:
    """Fixed global affine force per reference metre, on centreline or bound fibre.

    Eccentric line is a manufactured/reference fibre centroid load, not a surface
    traction or exact finite cross-section director interpolation.
    """

    force: AffineReferenceForce
    fiber_id: str | None = None
    field_identity: str | None = None

    def __post_init__(self):
        if type(self.force) is not AffineReferenceForce:
            raise ValueError('exact affine dead force required')
        if self.fiber_id is None:
            if self.field_identity is not None:
                raise ValueError('centreline cannot carry field identity')
        elif (type(self.fiber_id) is not str or not self.fiber_id
              or type(self.field_identity) is not str or not self.field_identity):
            raise ValueError('explicit fibre and signed field identity required')

    def offset(self, element):
        if self.fiber_id is None:
            return 0., 0., 0.
        field = element.warping_field
        if field.identity != self.field_identity or self.fiber_id not in field.layout.fiber_id:
            raise ValueError('foreign fibre or signed field identity')
        i = field.layout.fiber_id.index(self.fiber_id)
        y, z = field.layout.centroid_loc_yz_m[i]
        return y, z, field.coefficients_m2[i]


@dataclass(frozen=True, slots=True)
class TwistLoadPattern:
    fixed: ReferenceLineForce
    reference: ReferenceLineForce

    def __post_init__(self):
        if any(type(x) is not ReferenceLineForce for x in (self.fixed, self.reference)):
            raise ValueError('exact reference line forces required')


@dataclass(frozen=True, slots=True, eq=False)
class TwistLoadWork:
    work_J: float
    force: np.ndarray
    chart_hessian: np.ndarray
    spatial_tangent: np.ndarray


def _operator(length_m, xi, y, z, c):
    """Local offset = constant + A @ basic; signed axial warping c*phi'."""
    N, dN, _, _ = hermite(length_m, xi)
    A = np.zeros((3, 9))
    A[0, 1:3], A[0, 3:5] = -y*dN[[1, 3]], -z*dN[[1, 3]]
    A[0, 5:9] = c*dN
    A[1, 1:3], A[2, 3:5] = N[[1, 3]], N[[1, 3]]
    A[1, 5:9], A[2, 5:9] = -z*N, y*N
    return A


class _WorkChart:
    def __init__(self, element, pose_i, pose_j, rates_rad_m):
        if type(element) is not WarpingFiberFrame3D:
            raise ValueError('exact TWIST_RATE element required')
        self.element = element
        self.poses = (pose_i, pose_j)
        self.basic, self.J, self.H = _mapping(element.frame, pose_i, pose_j, rates_rad_m)
        L = element.frame.length_m
        radius = np.max(np.linalg.norm(element.section.layout.centroid_loc_yz_m, axis=1))
        # Preserve the existing kernel's limited chart at its material stations.
        if abs(self.basic[0]/L) > .01 or any(
            max(abs(e[5]), abs(e[6]), abs(e[7]), abs(e[4])*radius) > .2
            for e in (_interpolation(L, t) @ self.basic for t, _ in element.rule)
        ):
            raise ValueError('outside small-local-slope/twist research scope')
        _, basis = _deformation_and_basis_jets(element.frame, pose_i, pose_j)
        # _deformation_and_basis_jets returns reference-local rows, not global rows.
        jets = (basis @ element.frame.basis).T
        self.D = np.array([[a.v for a in row] for row in jets])
        self.DJ = np.zeros((3, 3, 14))
        self.DH = np.zeros((3, 3, 14, 14))
        for i, j in np.ndindex(3, 3):
            self.DJ[i, j, _MECH] = jets[i, j].g
            self.DH[i, j][np.ix_(_MECH, _MECH)] = jets[i, j].h

    def work(self, line):
        if type(line) is not ReferenceLineForce:
            raise ValueError('exact reference line force required')
        y, z, c = line.offset(self.element)
        L = self.element.frame.length_m
        pi, pj = (np.asarray(p.position_m) for p in self.poses)
        p, q = np.asarray(line.force.start_N_m), np.asarray(line.force.end_N_m)
        value, force, hessian = 0., np.zeros(14), np.zeros((14, 14))
        # Cubic offset times affine force: three Gauss points integrate exactly.
        points, weights = leggauss(3)
        for t, w in zip((points+1)/2, weights*L/2, strict=True):
            A = _operator(L, t, y, z, c)
            local = np.array([0., y, z]) + A @ self.basic
            J, H = A @ self.J, np.einsum('ab,bij->aij', A, self.H)
            weighted = w*((1-t)*p+t*q)
            position = (1-t)*pi+t*pj+self.D @ local
            value += weighted @ position
            force[:3] += (1-t)*weighted
            force[7:10] += t*weighted
            force += weighted @ (self.D @ J + np.einsum('abi,b->ai', self.DJ, local))
            cross = np.einsum('abi,bj->aij', self.DJ, J)
            second = (np.einsum('ab,bij->aij', self.D, H)
                      + np.einsum('abij,b->aij', self.DH, local)
                      + cross + cross.transpose(0, 2, 1))
            hessian += np.einsum('a,aij->ij', weighted, second)
        return TwistLoadWork(exact_real(value, 'work_J'), real_array(force, (14,)),
                             real_array(hessian, (14, 14)),
                             real_array(_spatial(hessian, force), (14, 14)))


def twist_load_work(element, pose_i, pose_j, rates_rad_m, line):
    """Pure external potential derivatives; no material evaluation or acceptance."""
    return _WorkChart(element, pose_i, pose_j, rates_rad_m).work(line)


def evaluate_twist_net(roster, parent, poses, rates_rad_m, factor, request_id, pattern):
    """One existing fixed-parent material trial; no local unknowns to condense.

    Returns P0 AdapterTrial for direct graph/finite-chart consumption. Its pattern
    metadata is TwistLoadPattern (a proposed extension to the P0 type annotation).
    Its child remains the actual INTERNAL WarpingFiberTrial, not a NET child.
    """
    if type(roster) is not MemberRoster or type(roster.element) is not WarpingFiberFrame3D:
        raise ValueError('TWIST_RATE member roster required')
    if type(pattern) is not TwistLoadPattern:
        raise ValueError('exact twist load pattern required')
    if (type(poses) is not tuple or len(poses) != 2
            or any(type(p) is not NodePose3D for p in poses)):
        raise ValueError('two exact ordered poses required')
    if type(request_id) is not str or not request_id.strip():
        raise ValueError('request identity required')
    factor = exact_real(factor, 'factor')
    rates = tuple(real_array(rates_rad_m, (2,)))
    element = roster.element
    chart = _WorkChart(element, *poses, rates)
    f, ref = chart.work(pattern.fixed), chart.work(pattern.reference)
    internal = element.evaluate(parent, *poses, rates)
    external = f.force+factor*ref.force
    residual = internal.force-external
    H = internal.chart_hessian-f.chart_hessian-factor*ref.chart_hessian
    K = internal.tangent-f.spatial_tangent-factor*ref.spatial_tangent
    arrays = (residual, K, H, -ref.force, np.empty(0), internal.force, external)
    return AdapterTrial(roster, parent, internal, request_id, poses, rates, factor, pattern,
                        'NET', *(real_array(a, a.shape) for a in arrays))


def evaluate_extended(roster, parent, poses, scalars_per_m, factor, request_id, pattern=None):
    """Research dispatcher; retains existing P0 INTERNAL and compatible-alpha paths."""
    if type(roster) is MemberRoster and type(roster.element) is WarpingFiberFrame3D:
        if type(pattern) is LoadPattern:
            pattern = TwistLoadPattern(ReferenceLineForce(pattern.fixed),
                                       ReferenceLineForce(pattern.reference))
        if type(pattern) is TwistLoadPattern:
            return evaluate_twist_net(roster, parent, poses, scalars_per_m, factor,
                                      request_id, pattern)
    return evaluate(roster, parent, poses, scalars_per_m, factor, request_id, pattern)
