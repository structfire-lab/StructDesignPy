"""Private assumed-body-shear alpha beam with optional single local bubble.

First-party D2 projected energy and finite director twist. An alpha-amplitude
bubble is a separate ansatz, not the D2 twist bubble. No global registration.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

from ..core.element_inputs import exact_real
from .corotational3d import _skew
from .fiber_alpha import (
    _EYE,
    _MECH,
    _exp_jet,
    _kinematics,
    _mapping,
    AlphaFiberFrame3D,
    metric_variations,
    section_response,
)
from .fiber_bowing import LocalEquilibriumError
from .fiber_history import ArraySnapshot, FiberLineageError, StationHistory


@dataclass(frozen=True, slots=True)
class BubbleStep:
    coordinate: float
    scaled_residual: float
    scaled_curvature: float
    fraction: float | None


def _mapped(kin, length, t, ai, aj, mode, bubble):
    """Chart [14 external, optional one internal]; exact first/second variations."""
    q, jac, h = _mapping(kin, length, t, ai, aj)
    if mode == "NONE":
        return q, jac, h
    f, fp = 4*t*(1-t), 4*(1-2*t)/length
    J = np.zeros((8, 15))
    H = np.zeros((6, 15, 15))
    J[:, :14], H[:, :14, :14] = jac, h
    if mode == "ALPHA_AMPLITUDE":
        q[6:] += bubble*np.array([f, fp])
        J[6:, 14] = [f, fp]
        return q, J, H
    if abs(bubble) > 1.0:
        raise ValueError("director twist bubble outside |beta|<=1 rad")
    # D2 finite_alpha_bubble.mapping: right body rotation Q=exp(beta*f*S).
    # Do not rotate the already offset v-e1 when calculating derivatives.
    Di, w, p = kin
    director = Di @ _exp_jet(w*t)
    R = Rotation.from_rotvec(bubble*f*_EYE[0]).as_matrix()
    jets = (*(R.T @ (director.T @ p)), *(R.T @ (w/length)))
    q[:6] = [x.v for x in jets]
    J[:6, _MECH] = np.stack([x.g for x in jets])
    for j, x in enumerate(jets):
        H[j][np.ix_(_MECH, _MECH)] = x.h
    S = _skew(_EYE[0])
    for start in (0, 3):
        sl = slice(start, start+3)
        J[sl, 14] = -f*S@q[sl]
        H[sl, 14, 14] = f*f*S@S@q[sl]
        H[sl, 14, :14] = -f*S@J[sl, :14]
        H[sl, :14, 14] = H[sl, 14, :14]
    q[0] -= 1
    q[3] += bubble*fp
    J[3, 14] += fp
    return q, J, H


def _project(mapping, midpoint):
    out = tuple(a.copy() for a in mapping)
    for a, m in zip(out, midpoint, strict=True):
        a[1:3] = m[1:3]
    return out


def _spatial(chart, force):
    tangent = chart.copy()
    for block in (slice(3, 6), slice(10, 13)):
        tangent[block, block] -= .5*_skew(force[block])
    return tangent


@dataclass(frozen=True, slots=True, eq=False)
class AssumedAlphaAssembly:
    """Uncondensed diagnostic only. No adoptable state."""

    force: np.ndarray
    chart_hessian: np.ndarray
    spatial_tangent: np.ndarray
    compatible_q: np.ndarray
    assumed_q: np.ndarray
    material_trials: tuple
    axial_resultants: np.ndarray
    shear_resultants: np.ndarray


@dataclass(frozen=True, slots=True, eq=False)
class AssumedAlphaTrial:
    parent: object
    candidate: object
    station_results: tuple
    poses: tuple
    alpha_per_m: tuple
    bubble_mode: str
    bubble: float
    local_history: tuple[BubbleStep, ...]
    _force: ArraySnapshot
    _tangent: ArraySnapshot
    _chart: ArraySnapshot
    _full_force: ArraySnapshot
    _full_chart: ArraySnapshot
    _compatible: ArraySnapshot
    _assumed: ArraySnapshot
    _axial: ArraySnapshot
    _shear: ArraySnapshot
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
    def compatible_q(self):
        return self._compatible.view()

    @property
    def assumed_q(self):
        return self._assumed.view()

    @property
    def axial_resultants(self):
        return self._axial.view()

    @property
    def shear_resultants(self):
        return self._shear.view()


@dataclass(frozen=True, slots=True, eq=False)
class AssumedAlphaFiberFrame3D:
    """Distinct element owner; shares geometry/law definitions, never history.

    Projection is a trial energy choice, not a compatible material position map.
    Normal law remains on compatible Green strain; projected shear is elastic.
    Optional bubble is either alpha amplitude [1/m] or director twist [rad].
    """

    base: AlphaFiberFrame3D
    bubble_mode: str = "NONE"
    history: StationHistory = field(init=False, repr=False)
    energy_scale_J: float = field(init=False)
    coordinate_scale: float = field(init=False)

    def __post_init__(self):
        if type(self.base) is not AlphaFiberFrame3D:
            raise ValueError("exact alpha base definition required")
        if self.bubble_mode not in ("NONE", "ALPHA_AMPLITUDE", "DIRECTOR_TWIST"):
            raise ValueError("unknown bubble mode")
        if self.bubble_mode != "NONE" and self.base.station_count < 3:
            raise ValueError("bubble requires Gauss order >=3")
        b = self.base
        L = b.frame.length_m
        r2 = np.sum(b.section.layout.centroid_loc_yz_m**2, axis=1)
        energy = float((b.section.layout.area_m2*b._G.view())@r2/L)
        if not np.isfinite(energy) or energy <= 0:
            raise ValueError("positive reference energy scale required")
        object.__setattr__(self, "energy_scale_J", energy)
        scale = 1/L if self.bubble_mode == "ALPHA_AMPLITUDE" else 1.
        object.__setattr__(self, "coordinate_scale", scale)
        object.__setattr__(self, "history", StationHistory(b.element_id, b.section, b.rule))

    def end_coordinates(self, node_ids):
        return self.base.end_coordinates(node_ids)

    def initialize_state(self):
        return self.history.initialize(() if self.bubble_mode == "NONE" else (0.,))

    def _assemble(self, parent, kin, ai, aj, bubble):
        b = self.base
        L = b.frame.length_m
        mid = _mapped(kin, L, .5, ai, aj, self.bubble_mode, bubble)
        mapped = tuple(_mapped(kin, L, t, ai, aj, self.bubble_mode, bubble)
                       for t, _ in b.rule)
        projected = tuple(_project(m, mid) for m in mapped)
        # Both compatible and projected metric orientations are guarded.
        metrics = tuple(metric_variations(b.warping_field, m[0]) for m in mapped)
        shear = tuple(metric_variations(b.warping_field, m[0]) for m in projected)
        trials = self.history.evaluate_point_strains(parent, tuple(m[0][:, 0] for m in metrics))
        n = 14 if self.bubble_mode == "NONE" else 15
        force, chart = np.zeros(n), np.zeros((n, n))
        axial, transverse = [], []
        area, G = b.section.layout.area_m2, b._G.view()
        zero = np.zeros_like(G)
        for (_, w), m, ms, a, s, (trial, modulus) in zip(
            b.rule, mapped, projected, metrics, shear, trials, strict=True
        ):
            ax = section_response(area, zero, a, trial.stress_Pa, modulus)
            sh = section_response(area, G, s, zero, zero)
            axial.append(ax[0])
            transverse.append(sh[0])
            for (_, J, H), (r, km, kg) in ((m, ax), (ms, sh)):
                force += L*w*(J.T@r)
                chart += L*w*(J.T@(km+kg)@J+np.einsum("a,aij->ij", r[:6], H))
        if not all(np.isfinite(a).all() for a in (force, chart)):
            raise ValueError("nonfinite projected alpha assembly")
        return AssumedAlphaAssembly(
            force, chart, _spatial(chart, force), np.array([m[0] for m in mapped]),
            np.array([m[0] for m in projected]), trials, np.array(axial), np.array(transverse),
        )

    def assemble(self, parent, pose_i, pose_j, alpha_per_m, bubble=0.):
        self.history.check(parent)
        ai, aj = (exact_real(v, "alpha_per_m") for v in alpha_per_m)
        x = exact_real(bubble, "bubble")
        if self.bubble_mode == "NONE" and x != 0:
            raise ValueError("no internal bubble in this element")
        return self._assemble(parent, _kinematics(self.base.frame, pose_i, pose_j), ai, aj, x)

    def evaluate(self, parent, pose_i, pose_j, alpha_per_m):
        self.history.check(parent)
        ai, aj = (exact_real(v, "alpha_per_m") for v in alpha_per_m)
        kin = _kinematics(self.base.frame, pose_i, pose_j)
        trace = []
        if self.bubble_mode == "NONE":
            if parent.internal_coordinates:
                raise FiberLineageError("unexpected internal coordinates")
            x = 0.
            a = self._assemble(parent, kin, ai, aj, x)
            chart = a.chart_hessian
            coords = ()
        else:
            if len(parent.internal_coordinates) != 1:
                raise FiberLineageError("one internal coordinate required")
            x = parent.internal_coordinates[0]
            scale, energy = self.coordinate_scale, self.energy_scale_J
            a = self._assemble(parent, kin, ai, aj, x)
            for iteration in range(51):
                r = float(a.force[14]*scale/energy)
                k = float(a.chart_hessian[14, 14]*scale**2/energy)
                if not np.isfinite([r, k]).all() or k <= 1e-12:
                    trace.append(BubbleStep(x, r, k, None))
                    raise LocalEquilibriumError("NONPOSITIVE_OR_SMALL_BUBBLE_HESSIAN", trace)
                if abs(r) <= 1e-10:
                    trace.append(BubbleStep(x, r, k, None))
                    break
                if iteration == 50:
                    trace.append(BubbleStep(x, r, k, None))
                    raise LocalEquilibriumError("INTERNAL_ITERATION_LIMIT", trace)
                for j in range(20):
                    fraction = 2.**(-j)
                    y = x-fraction*r/k*scale
                    candidate = self._assemble(parent, kin, ai, aj, y)
                    if abs(candidate.force[14]*scale/energy) < abs(r):
                        trace.append(BubbleStep(x, r, k, fraction))
                        x, a = y, candidate
                        break
                else:
                    trace.append(BubbleStep(x, r, k, None))
                    raise LocalEquilibriumError("INTERNAL_LINE_SEARCH_EXHAUSTED", trace)
            H = a.chart_hessian
            chart = H[:14, :14]-np.outer(H[:14, 14], H[14, :14])/H[14, 14]
            coords = (x,)
        force = a.force[:14]
        tangent = _spatial(chart, force)
        if not np.isfinite(tangent).all():
            raise LocalEquilibriumError("NONFINITE_CONDENSED_TANGENT", trace)
        candidate, records = self.history.complete(parent, tuple(t[0] for t in a.material_trials),
                                                   coords)
        arrays = (force, tangent, chart, a.force, a.chart_hessian, a.compatible_q, a.assumed_q,
                  a.axial_resultants, a.shear_resultants)
        trial = AssumedAlphaTrial(
            parent, candidate, records, (pose_i, pose_j), (ai, aj), self.bubble_mode, x,
            tuple(trace), *(ArraySnapshot.from_value(v, v.shape) for v in arrays), (),
        )
        object.__setattr__(trial, "_binding", (id(trial), parent, candidate, records))
        return trial

    def accept_trial(self, current, trial):
        if type(trial) is not AssumedAlphaTrial or trial.bubble_mode != self.bubble_mode:
            raise FiberLineageError("foreign assumed-alpha trial")
        return self.history.adopt(current, trial)
