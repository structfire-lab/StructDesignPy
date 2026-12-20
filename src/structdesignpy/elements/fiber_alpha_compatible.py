"""Private integrated-director centerline with optional coupled alpha/twist bubbles.

Reference Green work, no assumed strain or global registration. Derivatives of
constant body stretch/shear follow from differentiating the mean director solve.
"""
from dataclasses import dataclass, field

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.spatial.transform import Rotation

from ..core.element_inputs import exact_real
from .corotational3d import _skew
from .fiber_alpha import (
    _EYE, _MECH, _exp_jet, _kinematics, AlphaFiberFrame3D,
    metric_variations, section_response,
)
from .fiber_alpha_assumed import _mapped, _spatial
from .fiber_bowing import LocalEquilibriumError
from .fiber_history import ArraySnapshot, FiberLineageError, StationHistory


def _jet_arrays(jets, n):
    """Embed the existing twelve mechanical derivatives in the element chart."""
    v = np.array([x.v for x in jets.flat]).reshape(jets.shape)
    j = np.zeros((*jets.shape, n))
    h = np.zeros((*jets.shape, n, n))
    j[..., _MECH] = np.array([x.g for x in jets.flat]).reshape(*jets.shape, 12)
    h[..., _MECH[:, None], _MECH] = np.array(
        [x.h for x in jets.flat]
    ).reshape(*jets.shape, 12, 12)
    return v, j, h


def _mean_director(kin, beta, n, order=12):
    """Mean in initial director coordinates, with exact chart derivatives.

    R(t)=Di exp(t*w) exp(beta*f*Sx); numerical integral is fixed, not adaptive.
    """
    _, w, _ = kin
    nodes, weights = leggauss(order)
    A, J, H = np.zeros((3, 3)), np.zeros((3, 3, n)), np.zeros((3, 3, n, n))
    S = _skew(_EYE[0])
    for t, weight in zip((nodes+1)/2, weights/2, strict=True):
        f = 4*t*(1-t)
        Q = Rotation.from_rotvec(beta*f*_EYE[0]).as_matrix()
        v, j, h = _jet_arrays(_exp_jet(t*w), n)
        A += weight*(v@Q)
        J += weight*np.einsum('abi,bc->aci', j, Q)
        H += weight*np.einsum('abij,bc->acij', h, Q)
        if n == 16:
            Qb = f*Q@S
            J[..., 15] += weight*(v@Qb)
            cross = weight*np.einsum('abi,bc->aci', j, Qb)
            H[..., 15, :] += cross
            H[..., :, 15] += cross
            H[..., 15, 15] += weight*(v@(f*f*Q@S@S))
    return A, J, H


def _constant_body(kin, beta, n):
    """Differentiate A v = Di.T chord/L without differentiating an inverse."""
    Di, _, p = kin
    A, AJ, AH = _mean_director(kin, beta, n)
    singular = np.linalg.svd(A, compute_uv=False)
    if singular[-1] <= 1e-12*singular[0]:
        raise ValueError('singular mean director')
    c, cj, ch = _jet_arrays(Di.T@p, n)
    v = np.linalg.solve(A, c)
    j = np.linalg.solve(A, cj-np.einsum('abi,b->ai', AJ, v))
    cross = np.einsum('abi,bj->aij', AJ, j)
    rhs = ch-np.einsum('abij,b->aij', AH, v)-cross-cross.transpose(0, 2, 1)
    h = np.linalg.solve(A, rhs.reshape(3, -1)).reshape(3, n, n)
    return v, j, h


def _maps(kin, L, rule, ai, aj, coordinates):
    n = 14+len(coordinates)
    b, beta = coordinates if n == 16 else (0., 0.)
    if abs(beta) > 1.:
        raise ValueError('director twist bubble outside |beta|<=1 rad')
    v, j, h = _constant_body(kin, beta, n)
    for t, _ in rule:
        if n == 14:
            q, J, H = _mapped(kin, L, t, ai, aj, 'NONE', 0.)
        else:
            q, jj, hh = _mapped(kin, L, t, ai, aj, 'DIRECTOR_TWIST', beta)
            ix = np.r_[0:14, 15]
            J, H = np.zeros((8, n)), np.zeros((6, n, n))
            J[:, ix] = jj
            H[:, ix[:, None], ix] = hh
            f, fp = 4*t*(1-t), 4*(1-2*t)/L
            q[6:] += b*np.array([f, fp])
            J[6:, 14] = [f, fp]
        q[:3], J[:3], H[:3] = v-_EYE[0], j, h
        yield q, J, H


@dataclass(frozen=True, slots=True, eq=False)
class CompatibleAssembly:
    force: np.ndarray
    chart_hessian: np.ndarray
    spatial_tangent: np.ndarray
    station_q: np.ndarray
    material_trials: tuple


@dataclass(frozen=True, slots=True)
class CoupledBubbleStep:
    coordinates: tuple
    scaled_residual: tuple
    scaled_eigenvalues: tuple
    fraction: float | None


@dataclass(frozen=True, slots=True, eq=False)
class CompatibleAlphaTrial:
    parent: object
    candidate: object
    station_results: tuple
    poses: tuple
    alpha_per_m: tuple
    coordinates: tuple
    local_history: tuple
    _force: ArraySnapshot
    _tangent: ArraySnapshot
    _chart: ArraySnapshot
    _full_force: ArraySnapshot
    _full_chart: ArraySnapshot
    _station_q: ArraySnapshot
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
    def full_force(self):
        return self._full_force.view()

    @property
    def full_chart(self):
        return self._full_chart.view()

    @property
    def station_q(self):
        return self._station_q.view()


@dataclass(frozen=True, slots=True, eq=False)
class CompatibleAlphaFiberFrame3D:
    """Constant body stretch/shear, integrated compatible centerline.

    Both optional bubbles use fixed-parent material trials. The mean director
    quadrature defines the discrete closure; no assumed shear projection.
    """
    base: AlphaFiberFrame3D
    coupled_bubbles: bool = False
    history: StationHistory = field(init=False, repr=False)
    energy_scale_J: float = field(init=False)

    def __post_init__(self):
        if type(self.base) is not AlphaFiberFrame3D or type(self.coupled_bubbles) is not bool:
            raise ValueError('exact alpha definition and boolean mode required')
        b = self.base
        if self.coupled_bubbles and b.station_count < 3:
            raise ValueError('coupled bubbles require at least three stations')
        radius2 = np.sum(b.section.layout.centroid_loc_yz_m**2, axis=1)
        energy = float((b.section.layout.area_m2*b._G.view())@radius2/b.frame.length_m)
        if not np.isfinite(energy) or energy <= 0:
            raise ValueError('positive reference energy scale required')
        object.__setattr__(self, 'energy_scale_J', energy)
        object.__setattr__(self, 'history', StationHistory(b.element_id, b.section, b.rule))

    def end_coordinates(self, node_ids):
        return self.base.end_coordinates(node_ids)

    def initialize_state(self):
        return self.history.initialize((0., 0.) if self.coupled_bubbles else ())

    def _assemble(self, parent, kin, ai, aj, coordinates):
        b = self.base
        L = b.frame.length_m
        mapped = tuple(_maps(kin, L, b.rule, ai, aj, coordinates))
        metrics = tuple(metric_variations(b.warping_field, m[0]) for m in mapped)
        trials = self.history.evaluate_point_strains(parent, tuple(m[0][:, 0] for m in metrics))
        n = 14+len(coordinates)
        force, chart = np.zeros(n), np.zeros((n, n))
        for (_, weight), (_, J, H), metric, (trial, modulus) in zip(
            b.rule, mapped, metrics, trials, strict=True
        ):
            r, km, kg = section_response(
                b.section.layout.area_m2, b._G.view(), metric, trial.stress_Pa, modulus
            )
            force += L*weight*(J.T@r)
            chart += L*weight*(J.T@(km+kg)@J+np.einsum('a,aij->ij', r[:6], H))
        if not np.isfinite(force).all() or not np.isfinite(chart).all():
            raise ValueError('nonfinite compatible alpha assembly')
        return CompatibleAssembly(force, chart, _spatial(chart, force),
                                  np.array([m[0] for m in mapped]), trials)

    def assemble(self, parent, pose_i, pose_j, alpha_per_m, coordinates=()):
        self.history.check(parent)
        ai, aj = (exact_real(v, 'alpha_per_m') for v in alpha_per_m)
        x = tuple(exact_real(v, 'bubble') for v in coordinates)
        if len(x) != (2 if self.coupled_bubbles else 0):
            raise ValueError('internal coordinate count mismatch')
        return self._assemble(parent, _kinematics(self.base.frame, pose_i, pose_j), ai, aj, x)

    def evaluate(self, parent, pose_i, pose_j, alpha_per_m):
        self.history.check(parent)
        ai, aj = (exact_real(v, 'alpha_per_m') for v in alpha_per_m)
        kin = _kinematics(self.base.frame, pose_i, pose_j)
        x = np.array(parent.internal_coordinates)
        if len(x) != (2 if self.coupled_bubbles else 0):
            raise FiberLineageError('internal coordinate count mismatch')
        a = self._assemble(parent, kin, ai, aj, x)
        trace = []
        if self.coupled_bubbles:
            scale = np.array([1/self.base.frame.length_m, 1.])
            energy = self.energy_scale_J
            for iteration in range(51):
                r = a.force[14:]*scale/energy
                K = a.chart_hessian[14:, 14:]*np.outer(scale, scale)/energy
                eigen = np.linalg.eigvalsh((K+K.T)/2)
                step = CoupledBubbleStep(tuple(x), tuple(r), tuple(eigen), None)
                if eigen[0] <= 1e-12 or eigen[0] <= 1e-12*eigen[-1]:
                    raise LocalEquilibriumError('NONPOSITIVE_OR_SMALL_COUPLED_HESSIAN',
                                                (*trace, step))
                norm = np.linalg.norm(r, np.inf)
                if norm <= 1e-10:
                    trace.append(step)
                    break
                if iteration == 50:
                    raise LocalEquilibriumError('INTERNAL_ITERATION_LIMIT', (*trace, step))
                dx = scale*np.linalg.solve(K, r)
                for j in range(20):
                    fraction = 2.**(-j)
                    y = x-fraction*dx
                    new = self._assemble(parent, kin, ai, aj, y)
                    if np.linalg.norm(new.force[14:]*scale/energy, np.inf) < norm:
                        trace.append(CoupledBubbleStep(tuple(x), tuple(r), tuple(eigen), fraction))
                        x, a = y, new
                        break
                else:
                    raise LocalEquilibriumError('INTERNAL_LINE_SEARCH_EXHAUSTED', (*trace, step))
            H = a.chart_hessian
            chart = H[:14, :14]-H[:14, 14:]@np.linalg.solve(H[14:, 14:], H[14:, :14])
        else:
            chart = a.chart_hessian
        force = a.force[:14]
        tangent = _spatial(chart, force)
        if not np.isfinite(tangent).all():
            raise LocalEquilibriumError('NONFINITE_CONDENSED_TANGENT', trace)
        candidate, records = self.history.complete(
            parent, tuple(t[0] for t in a.material_trials), x
        )
        arrays = force, tangent, chart, a.force, a.chart_hessian, a.station_q
        trial = CompatibleAlphaTrial(
            parent, candidate, records, (pose_i, pose_j), (ai, aj), tuple(x), tuple(trace),
            *(ArraySnapshot.from_value(v, v.shape) for v in arrays), (),
        )
        object.__setattr__(trial, '_binding', (id(trial), parent, candidate, records))
        return trial

    def accept_trial(self, current, trial):
        if type(trial) is not CompatibleAlphaTrial:
            raise FiberLineageError('foreign compatible alpha trial')
        return self.history.adopt(current, trial)
