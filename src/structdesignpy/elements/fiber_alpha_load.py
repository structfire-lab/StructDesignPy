"""Private fixed-global centerline work for compatible independent-alpha elements.

Reference-length affine force only. The loaded return is NET, not a resisting
force for a second external-force subtraction. No global assembly/publication.
"""

from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.spatial.transform import Rotation

from ..core.element_inputs import exact_real, real_array
from structdesignpy.core.kinematics.spatial import NodePose3D
from .alpha_connection import CompatibleAlphaJoint
from .corotational3d import _skew
from .fiber_alpha import _EYE, _exp_jet, _kinematics
from .fiber_alpha_assumed import _spatial
from .fiber_alpha_compatible import (
    CompatibleAlphaFiberFrame3D,
    CoupledBubbleStep,
    _constant_body,
    _jet_arrays,
)
from .fiber_bowing import LocalEquilibriumError
from .fiber_bowing_load import AffineReferenceForce
from .fiber_history import ArraySnapshot, FiberLineageError


@dataclass(frozen=True, slots=True, eq=False)
class AlphaLoadWork:
    """Uncondensed external work and its chart derivatives (diagnostics only)."""

    work_J: float
    force: np.ndarray
    chart_hessian: np.ndarray
    spatial_tangent: np.ndarray


def _work(element, kin, pose_i, load, coordinates):
    # Fubini: W=L*p_mean dot ri + L^2 int [int_t^1 p(u)du] dot R(t)v dt.
    # Same 12-point Gauss rule as the mean-director closure in the parent element.
    n = 14 + len(coordinates)
    beta = coordinates[1] if n == 16 else 0.
    if abs(beta) > 1.:
        raise ValueError("director twist bubble outside |beta|<=1 rad")
    L = element.base.frame.length_m
    p, q = np.array(load.start_N_m), np.array(load.end_N_m)
    resultant = L * (p + q) / 2
    value = float(resultant @ np.array(pose_i.position_m))
    force, hessian = np.zeros(n), np.zeros((n, n))
    force[:3] = resultant
    # Avoid quadrature for exact zero load; preserve exact unloaded limit.
    if np.any(p) or np.any(q):
        v, J, H = _constant_body(kin, beta, n)
        Di, w, _ = kin
        S = _skew(_EYE[0])
        nodes, weights = leggauss(12)
        for t, wt in zip((nodes+1)/2, weights/2, strict=True):
            f = 4*t*(1-t)
            Q = Rotation.from_rotvec(beta*f*_EYE[0]).as_matrix()
            R, RJ, RH = _jet_arrays(Di @ _exp_jet(t*w), n)
            # Product R0 Q: Q depends only on the optional beta coordinate.
            D = R @ Q
            DJ = np.einsum('abi,bc->aci', RJ, Q)
            DH = np.einsum('abij,bc->acij', RH, Q)
            if n == 16:
                Qb = f*Q @ S
                DJ[..., 15] += R @ Qb
                cross = np.einsum('abi,bc->aci', RJ, Qb)
                DH[..., 15, :] += cross
                DH[..., :, 15] += cross
                DH[..., 15, 15] += R @ (f*f*Q @ S @ S)
            weighted = L*L*wt*((1-t)*p + .5*(1-t*t)*(q-p))
            value += float(weighted @ D @ v)
            force += weighted @ (D @ J + np.einsum('abi,b->ai', DJ, v))
            cross = np.einsum('abi,bj->aij', DJ, J)
            second = (np.einsum('ab,bij->aij', D, H)
                      + np.einsum('abij,b->aij', DH, v)
                      + cross + cross.transpose(0, 2, 1))
            hessian += np.einsum('a,aij->ij', weighted, second)
    value = exact_real(value, 'work_J')
    force = real_array(force, (n,))
    hessian = real_array(hessian, (n, n))
    return AlphaLoadWork(value, force, hessian, real_array(_spatial(hessian, force), (n, n)))


def _inputs(element, pose_i, pose_j, load):
    if type(element) is not CompatibleAlphaFiberFrame3D or type(load) is not AffineReferenceForce:
        raise ValueError('exact compatible alpha element and affine reference load required')
    return _kinematics(element.base.frame, pose_i, pose_j)


def compatible_alpha_load_work(element, pose_i, pose_j, load, coordinates=()):
    """Evaluate work independently of material state, including off-equilibrium bubbles."""
    kin = _inputs(element, pose_i, pose_j, load)
    x = real_array(coordinates, (2 if element.coupled_bubbles else 0,))
    return _work(element, kin, pose_i, load, x)


@dataclass(frozen=True, slots=True, eq=False)
class LoadedAlphaAssembly:
    material: object
    external: AlphaLoadWork
    residual: np.ndarray
    chart_hessian: np.ndarray
    spatial_tangent: np.ndarray


def _assemble(element, parent, kin, pose_i, ai, aj, load, x):
    material = element._assemble(parent, kin, ai, aj, x)
    external = _work(element, kin, pose_i, load, x)
    n = 14+len(x)
    r = real_array(material.force-external.force, (n,))
    H = real_array(material.chart_hessian-external.chart_hessian, (n, n))
    return LoadedAlphaAssembly(material, external, r, H, real_array(_spatial(H, r), (n,n)))


def assemble_loaded_alpha(element, parent, pose_i, pose_j, alpha_per_m, load, coordinates=()):
    kin = _inputs(element, pose_i, pose_j, load)
    element.history.check(parent)
    ai, aj = real_array(alpha_per_m, (2,))
    x = real_array(coordinates, (2 if element.coupled_bubbles else 0,))
    return _assemble(element, parent, kin, pose_i, ai, aj, load, x)


@dataclass(frozen=True, slots=True, eq=False)
class LoadedAlphaTrial:
    """NET residual; component forces are evaluated at the NET internal equilibrium."""

    parent: object
    candidate: object
    station_results: tuple
    poses: tuple
    alpha_per_m: tuple
    load: AffineReferenceForce
    coordinates: tuple
    local_history: tuple
    work_J: float
    _residual: ArraySnapshot
    _tangent: ArraySnapshot
    _chart: ArraySnapshot
    _internal: ArraySnapshot
    _external: ArraySnapshot
    _full_residual: ArraySnapshot
    _full_chart: ArraySnapshot
    _binding: tuple

    @property
    def residual(self):
        return self._residual.view()

    @property
    def tangent(self):
        return self._tangent.view()

    @property
    def chart_hessian(self):
        return self._chart.view()

    @property
    def internal_force(self):
        return self._internal.view()

    @property
    def external_force(self):
        return self._external.view()

    @property
    def full_residual(self):
        return self._full_residual.view()

    @property
    def full_chart(self):
        return self._full_chart.view()


def evaluate_loaded_alpha(element, parent, pose_i, pose_j, alpha_per_m, load):
    """Re-use compatible-alpha local Newton policy, but on the NET system."""
    kin = _inputs(element, pose_i, pose_j, load)
    element.history.check(parent)
    ai, aj = real_array(alpha_per_m, (2,))
    x = real_array(parent.internal_coordinates, (2 if element.coupled_bubbles else 0,))
    trace = []

    def evaluate(y):
        return _assemble(element, parent, kin, pose_i, ai, aj, load, y)

    a = evaluate(x)
    if element.coupled_bubbles:
        scale = np.array([1/element.base.frame.length_m, 1.])
        energy = element.energy_scale_J
        for iteration in range(51):
            r = a.residual[14:]*scale/energy
            K = a.chart_hessian[14:, 14:]*np.outer(scale, scale)/energy
            if not np.isfinite(r).all() or not np.isfinite(K).all():
                raise LocalEquilibriumError('NONFINITE_NET_INTERNAL_SYSTEM', trace)
            eig = np.linalg.eigvalsh((K+K.T)/2)
            step = CoupledBubbleStep(tuple(x), tuple(r), tuple(eig), None)
            if eig[0] <= 1e-12 or eig[0] <= 1e-12*eig[-1]:
                raise LocalEquilibriumError('NONPOSITIVE_OR_SMALL_NET_HESSIAN', (*trace, step))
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
                new = evaluate(y)
                if np.linalg.norm(new.residual[14:]*scale/energy, np.inf) < norm:
                    trace.append(CoupledBubbleStep(tuple(x), tuple(r), tuple(eig), fraction))
                    x, a = y, new
                    break
            else:
                raise LocalEquilibriumError('INTERNAL_LINE_SEARCH_EXHAUSTED', (*trace, step))
        H = a.chart_hessian
        chart = H[:14, :14]-H[:14, 14:]@np.linalg.solve(H[14:, 14:], H[14:, :14])
    else:
        chart = a.chart_hessian
    residual = a.residual[:14]
    tangent = _spatial(chart, residual)
    if not np.isfinite(tangent).all() or not np.isfinite(chart).all():
        raise LocalEquilibriumError('NONFINITE_CONDENSED_TANGENT', trace)
    candidate, records = element.history.complete(
        parent, tuple(t[0] for t in a.material.material_trials), x
    )
    arrays = (residual, tangent, chart, a.material.force[:14], a.external.force[:14],
              a.residual, a.chart_hessian)
    trial = LoadedAlphaTrial(
        parent, candidate, records, (pose_i, pose_j), (ai, aj), load, tuple(x), tuple(trace),
        a.external.work_J, *(ArraySnapshot.from_value(v, v.shape) for v in arrays), (),
    )
    object.__setattr__(trial, '_binding', (id(trial), parent, candidate, records))
    return trial


def accept_loaded_alpha_trial(element, current, trial):
    if type(element) is not CompatibleAlphaFiberFrame3D or type(trial) is not LoadedAlphaTrial:
        raise FiberLineageError('foreign loaded alpha trial')
    return element.history.adopt(current, trial)


@dataclass(frozen=True, slots=True, eq=False)
class LoadedAlphaPairTrial:
    left: LoadedAlphaTrial
    right: LoadedAlphaTrial
    _residual: ArraySnapshot
    _tangent: ArraySnapshot
    _chart: ArraySnapshot

    @property
    def residual(self):
        return self._residual.view()

    @property
    def tangent(self):
        return self._tangent.view()

    @property
    def chart_hessian(self):
        return self._chart.view()


def evaluate_loaded_alpha_pair(joint, parents, poses, alpha_per_m, loads):
    """Two element-specific reference loads in each child's actual i/j order."""
    if type(joint) is not CompatibleAlphaJoint:
        raise ValueError('exact compatible alpha joint required')
    if type(parents) is not tuple or len(parents) != 2:
        raise ValueError('two ordered element parents required')
    if (type(loads) is not tuple or len(loads) != 2
            or any(type(load) is not AffineReferenceForce for load in loads)):
        raise ValueError('two ordered affine reference loads required')
    joint.left.history.check(parents[0])
    joint.right.history.check(parents[1])
    if (type(poses) is not tuple or len(poses) != 3
            or any(type(p) is not NodePose3D for p in poses)
            or tuple(p.reference_position_m for p in poses) != joint.reference_positions_m):
        raise ValueError('three exact poses with a single shared joint pose required')
    a, center, b = real_array(alpha_per_m, (3,))
    trials = []
    for e, parent, end, remote, value, factor, load in (
        (joint.left, parents[0], joint.left_end, poses[0], a, 1., loads[0]),
        (joint.right, parents[1], joint.right_end, poses[2], b, joint.ratio, loads[1]),
    ):
        x = exact_real(float(factor*center), 'child_joint_alpha_per_m')
        ep = (poses[1], remote) if end == 0 else (remote, poses[1])
        ea = (x, value) if end == 0 else (value, x)
        trials.append(evaluate_loaded_alpha(e, parent, *ep, ea, load))
    P = joint.projection
    residual = P.T @ np.concatenate([t.residual for t in trials])
    matrices = [P[:14].T @ getattr(trials[0], name) @ P[:14]
                + P[14:].T @ getattr(trials[1], name) @ P[14:]
                for name in ('tangent', 'chart_hessian')]
    return LoadedAlphaPairTrial(*trials, ArraySnapshot.from_value(residual, (21,)),
                                *(ArraySnapshot.from_value(k, (21, 21)) for k in matrices))
