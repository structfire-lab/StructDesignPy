"""Private loaded fibre/Bowing kernel, fixed global affine force per reference metre.

Adapted from first-party bowing_distributed_work.py and bowing_loaded_equilibrium.py.
No follower forces, global assembly, load stepping or publication.
"""

from dataclasses import dataclass

import numpy as np
from numpy.polynomial import Legendre
from numpy.polynomial.legendre import leggauss, legvander

from ..core.element_inputs import real_array
from structdesignpy.core.kinematics.spatial import NodePose3D
from .corotational3d import _BASIC, _deformation_and_basis_jets, _skew
from .elastic_bowing import _basis
from .fiber_bowing import FiberBowingFrame3D, LocalEquilibriumError, LocalStep
from .fiber_history import ArraySnapshot, FiberLineageError


@dataclass(frozen=True, slots=True, init=False)
class AffineReferenceForce:
    """Positive external force in global axes, N/m of undeformed length."""

    start_N_m: tuple
    end_N_m: tuple

    def __init__(self, start_N_m, end_N_m):
        object.__setattr__(self, "start_N_m", tuple(real_array(start_N_m, (3,))))
        object.__setattr__(self, "end_N_m", tuple(real_array(end_N_m, (3,))))


class _LoadChart:
    """Fixed pose chart; reference polynomial load operators reused across local trials."""

    def __init__(self, element, pose_i, pose_j, load):
        if type(element) is not FiberBowingFrame3D or type(load) is not AffineReferenceForce:
            raise ValueError("exact mixed fibre element and fixed affine reference force required")
        if type(pose_i) is not NodePose3D or type(pose_j) is not NodePose3D:
            raise ValueError("exact node poses required")
        jets, local_basis = _deformation_and_basis_jets(element.frame, pose_i, pose_j)
        basic = [jets[i] for i in _BASIC]
        self.basic = np.array([j.v for j in basic])
        self.basic_h = np.stack([j.h for j in basic])
        self.length = element.frame.length_m
        self.size = element.size
        self.n = self.size + 5
        self.transform = np.zeros((self.size, self.n))
        self.transform[:7, :12] = np.stack([j.g for j in basic])
        self.transform[7:, 12:] = np.eye(self.size - 7)
        Q = local_basis @ element.frame.basis
        a, b = np.array(load.start_N_m), np.array(load.end_N_m)
        self.total_force = self.length * (a + b) / 2
        self.origin_work = float(self.total_force @ np.asarray(pose_i.position_m))
        basis = _basis(element.bubbles)
        derivatives = [p.deriv() for p in basis]
        planes = (
            [2, 5, *range(7, 7 + element.bubbles)],
            [3, 6, *range(7 + element.bubbles, element.nz)],
        )
        nodes = np.array(element.rule)[:, 0]
        cardinal = np.linalg.solve(legvander(2 * nodes - 1, len(nodes) - 1), np.eye(len(nodes)))
        integrals = [Legendre.basis(k, domain=[0, 1]).integ(lbnd=0) for k in range(len(nodes))]
        gx, gw = leggauss(6)

        def gram(t):
            slopes = np.column_stack([p((gx + 1) * t / 2) for p in derivatives])
            block = slopes.T @ ((gw * t / 2)[:, None] * slopes)
            matrix = np.zeros((self.size, self.size))
            for ids in planes:
                matrix[np.ix_(ids, ids)] = block
            return matrix

        def eta(t):
            return np.array([p(t) for p in integrals]) @ cardinal

        gram1, eta1 = gram(1.0), eta(1.0)

        def local_operators(t):
            linear = np.zeros((3, self.size))
            linear[0, 0] = t
            linear[0, element.nz : -1] = self.length * (eta(t) - t * eta1)
            values = self.length * np.array([p(t) for p in basis])
            linear[1, planes[1]] = values
            linear[2, planes[0]] = -values
            axial_h = -self.length * (gram(t) - t * gram1)
            return np.array([self.length * t, 0.0, 0.0]), linear, axial_h

        self.local_operators = local_operators
        self.samples = []
        x, w = leggauss(8)
        for t, weight in zip((x + 1) / 2, w / 2, strict=True):
            q = Q @ ((1 - t) * a + t * b)
            self.samples.append(
                (
                    self.length * weight,
                    local_operators(t),
                    np.array([j.v for j in q]),
                    np.stack([j.g for j in q]),
                    np.stack([j.h for j in q]),
                )
            )

    def work(self, internal):
        z = np.r_[self.basic, real_array(internal, (self.size - 7,))]
        T = self.transform
        work = self.origin_work
        force, hessian = np.zeros(self.n), np.zeros((self.n, self.n))
        force[:3] = self.total_force
        for weight, (base, linear, axial_h), v, g, h in self.samples:
            r = base + linear @ z
            r[0] += 0.5 * z @ axial_h @ z
            jac = linear.copy()
            jac[0] += axial_h @ z
            local_force = v @ jac
            work += weight * (v @ r)
            force += weight * (local_force @ T)
            force[:12] += weight * (r @ g)
            hessian += weight * v[0] * (T.T @ axial_h @ T)
            hessian[:12, :12] += weight * (
                np.einsum("a,aij->ij", local_force[:7], self.basic_h) + np.einsum("a,aij->ij", r, h)
            )
            cross = weight * g.T @ jac @ T
            hessian[:12, :] += cross
            hessian[:, :12] += cross.T
        if not np.isfinite(work) or not all(np.isfinite(v).all() for v in (force, hessian)):
            raise ValueError("nonfinite distributed work")
        return float(work), force, hessian


def _spatial(hessian, force):
    tangent = hessian.copy()
    for block in (slice(3, 6), slice(9, 12)):
        tangent[block, block] -= 0.5 * _skew(force[block])
    return tangent


@dataclass(frozen=True, slots=True, eq=False)
class LoadedAssembly:
    """Uncondensed diagnostic; not adoptable. Order: poses, bubbles, eta, N."""

    material: object
    work_J: float
    internal_force: np.ndarray
    external_force: np.ndarray
    residual: np.ndarray
    chart_hessian: np.ndarray
    spatial_tangent: np.ndarray


def _assemble(element, parent, chart, internal):
    material = element.assemble_basic(parent, chart.basic, internal)
    work, external, load_h = chart.work(internal)
    T = chart.transform
    internal_force = T.T @ material.residual
    residual = internal_force - external
    H = T.T @ material.jacobian @ T - load_h
    H[:12, :12] += np.einsum("a,aij->ij", material.residual[:7], chart.basic_h)
    tangent = _spatial(H, residual)
    n = chart.n
    return LoadedAssembly(
        material,
        work,
        real_array(internal_force, (n,)),
        real_array(external, (n,)),
        real_array(residual, (n,)),
        real_array(H, (n, n)),
        real_array(tangent, (n, n)),
    )


def assemble_loaded_bowing(element, parent, pose_i, pose_j, internal, load):
    return _assemble(element, parent, _LoadChart(element, pose_i, pose_j, load), internal)


@dataclass(frozen=True, slots=True, eq=False)
class LoadedFiberTrial:
    """Net element residual, not an internal resisting force for a second load subtraction."""

    parent: object
    candidate: object
    poses: tuple
    load: AffineReferenceForce
    station_results: tuple
    _residual: ArraySnapshot
    _tangent: ArraySnapshot
    _chart: ArraySnapshot
    _internal: ArraySnapshot
    _external: ArraySnapshot
    _load_derivative: ArraySnapshot | None
    _internal_load_derivative: ArraySnapshot | None
    work_J: float
    local_residual_inf: float
    local_history: tuple
    bubble_min_eigenvalue: float | None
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
    def load_derivative(self):
        """Condensed partial derivative of NET residual at fixed poses, if requested."""
        return None if self._load_derivative is None else self._load_derivative.view()

    @property
    def internal_load_derivative(self):
        """Implicit internal-coordinate derivative on the same converged branch."""
        return (
            None
            if self._internal_load_derivative is None
            else self._internal_load_derivative.view()
        )


def _ratio(block):
    singular = np.linalg.svd(block, compute_uv=False)
    return float(singular[-1] / singular[0]) if singular[0] > 0 else 0.0


def evaluate_loaded_bowing(element, parent, pose_i, pose_j, load, *, reference_load=None):
    """Fixed-parent internal Newton on NET residual; condense only converged stable branch."""
    element.history.check(parent)
    chart = _LoadChart(element, pose_i, pose_j, load)
    scale, energy = element._scale[7:], element._energy_scale_J
    x = real_array(parent.internal_coordinates, (element.size - 7,)) / scale
    history = []

    def evaluate(y):
        assembly = _assemble(element, parent, chart, y * scale)
        r = assembly.residual[12:] * scale / energy
        A = assembly.chart_hessian[12:, 12:] * np.outer(scale, scale) / energy
        if not np.isfinite(r).all() or not np.isfinite(A).all():
            raise LocalEquilibriumError("NONFINITE_INTERNAL_SYSTEM", history)
        return assembly, r, A

    assembly, r, A = evaluate(x)
    for iteration in range(51):
        ratio, norm = _ratio(A), float(np.linalg.norm(r, np.inf))
        if ratio <= 1e-12 or norm <= 1e-10 or iteration == 50:
            history.append(LocalStep(iteration, norm, ratio, None))
            if ratio <= 1e-12:
                raise LocalEquilibriumError("SINGULAR_INTERNAL_BLOCK", history)
            if norm <= 1e-10:
                break
            raise LocalEquilibriumError("INTERNAL_ITERATION_LIMIT", history)
        step = np.linalg.solve(A, -r)
        merit = np.linalg.norm(r)
        for j in range(20):
            fraction = 2.0 ** (-j)
            trial_x = x + fraction * step
            trial, rr, AA = evaluate(trial_x)
            if np.linalg.norm(rr) < merit:
                history.append(LocalStep(iteration, norm, ratio, fraction))
                x, assembly, r, A = trial_x, trial, rr, AA
                break
        else:
            history.append(LocalStep(iteration, norm, ratio, None))
            raise LocalEquilibriumError("INTERNAL_LINE_SEARCH_EXHAUSTED", history)
    # Retain legacy loaded element's local bubble stability admission. It is not
    # a global stability or collapse判定, and is stricter than the unloaded candidate.
    nb = element.nz - 7
    eig = None
    if nb:
        D = A[nb:, nb:]
        if _ratio(D) <= 1e-12:
            raise LocalEquilibriumError("BUBBLE_STABILITY_UNAVAILABLE", history)
        reduced = A[:nb, :nb] - A[:nb, nb:] @ np.linalg.solve(D, A[nb:, :nb])
        eig = float(np.linalg.eigvalsh((reduced + reduced.T) / 2)[0])
        if not np.isfinite(eig) or eig <= 0:
            raise LocalEquilibriumError("NONPOSITIVE_BUBBLE_HESSIAN", history)
    H = assembly.chart_hessian
    condensed = H[:12, :12] - (H[:12, 12:] * scale) @ np.linalg.solve(
        A, scale[:, None] * H[12:, :12] / energy
    )
    force = assembly.residual[:12]
    tangent = _spatial(condensed, force)
    if not all(np.isfinite(v).all() for v in (condensed, tangent)):
        raise LocalEquilibriumError("NONFINITE_CONDENSED_TANGENT", history)
    derivative = internal_derivative = None
    if reference_load is not None:
        # For r=f_internal-lambda*f_ref, dr_y/dlambda=-f_ref_y. Use the
        # same converged H_yy and H_xy as the condensed pose tangent.
        _, ref_force, _ = _LoadChart(element, pose_i, pose_j, reference_load).work(x * scale)
        dy_scaled = np.linalg.solve(A, ref_force[12:] * scale / energy)
        internal_derivative = ArraySnapshot.from_value(scale * dy_scaled, (element.size - 7,))
        derivative = ArraySnapshot.from_value(
            -ref_force[:12] + (H[:12, 12:] * scale) @ dy_scaled, (12,)
        )
    successor, records = element.history.complete(
        parent, assembly.material.station_results, x * scale
    )
    out = LoadedFiberTrial(
        parent,
        successor,
        (pose_i, pose_j),
        load,
        records,
        ArraySnapshot.from_value(force, (12,)),
        ArraySnapshot.from_value(tangent, (12, 12)),
        ArraySnapshot.from_value(condensed, (12, 12)),
        ArraySnapshot.from_value(assembly.internal_force[:12], (12,)),
        ArraySnapshot.from_value(assembly.external_force[:12], (12,)),
        derivative,
        internal_derivative,
        assembly.work_J,
        norm,
        tuple(history),
        eig,
        (),
    )
    object.__setattr__(out, "_binding", (id(out), parent, successor, records))
    return out


def accept_loaded_trial(element, current, trial):
    """Return an adoptable candidate only; no global publication."""
    if type(element) is not FiberBowingFrame3D or type(trial) is not LoadedFiberTrial:
        raise FiberLineageError("foreign loaded fibre trial")
    return element.history.adopt(current, trial)
