"""Bordered spatial displacement control and translation-weighted arc length."""

import math
from dataclasses import dataclass, replace

import numpy as np

from ..core.element_inputs import real_array
from structdesignpy.core import Dof
from ..elements.fiber_corotational import MaterialEvaluationError
from .continuation_border import bordered_tangent
from .sparse_equilibrium import solve_reduced
from .spatial_nonlinear import (
    SpatialEquilibriumError,
    SpatialModel,
    SpatialState,
    _accepted_state,
    _combined_load,
    _csr,
    _dead_load_vector,
    _fixed_load_vector,
    _MaterialAuthority,
    _MaterialTrial,
    _scaled_spatial_tangent,
    _solve_spatial_target,
    _work_coordinates,
)


@dataclass(frozen=True, slots=True)
class ControlledPoint:
    load_factor: float
    state: SpatialState
    equilibrium_error: float
    control_error: float
    corrections: int


@dataclass(frozen=True, slots=True)
class ControlledPath:
    accepted: tuple[ControlledPoint, ...]
    status: str
    failure: str | None = None


@dataclass(frozen=True, slots=True, eq=False)
class _Equations:
    state: SpatialState
    factor: float
    coordinates: np.ndarray
    residual: np.ndarray
    stiffness: object
    load_direction: np.ndarray
    material_trial: _MaterialTrial | None
    full_residual: np.ndarray


class _SpatialControls:
    def __init__(
        self,
        model,
        reference_loads,
        force_scale_N,
        length_scale_m,
        max_iterations,
        fixed_loads,
        *,
        load_vectors=None,
    ):
        F, length = real_array((force_scale_N, length_scale_m), (2,))
        if (
            F <= 0
            or length <= 0
            or type(max_iterations) is not int
            or not 1 <= max_iterations <= 30
        ):
            raise ValueError("positive scales and at most 30 corrections required")
        self.model = model
        self.authority = None
        if load_vectors is None:
            self.external = _dead_load_vector(model, reference_loads)
            self.fixed = _fixed_load_vector(model, fixed_loads)
        else:
            self.external, self.fixed = load_vectors
        self.force_scale = F
        self.free = np.asarray(model._free_columns, dtype=int)
        self.rows = np.asarray(model._retained, dtype=int)[self.free]
        translation_mask = np.zeros(model.dofs.n_total, dtype=bool)
        translation_mask[model._spatial_rows[:, :3]] = True
        self.translation = translation_mask[self.rows]
        scale = np.where(translation_mask, length, 1.0)
        for w in model._warp_rows:
            if w is not None:
                scale[w] = 1.0 / length
        self.dq = scale[self.rows]
        applied = math.hypot(*(self.external * scale))
        work = (
            F * length
            if applied == 0 and model._has_proportional_member_load
            else min(F * length, applied)
        )
        if work <= 0 or not math.isfinite(work):
            raise ValueError("finite nonzero reference force work scale required")
        self.row = self.dq / work
        if not len(self.row) or not np.isfinite(self.row).all() or (self.row <= 0).any():
            raise ValueError("valid free spatial work scales required")
        self.length = length
        self.max_iterations = max_iterations

    def restart(self, state, factor):
        self.attempt = (
            None
            if self.authority is None
            else self.authority.begin(state, self.external, self.fixed)
        )
        return self.equations(state, factor)

    def equations(self, state, factor):
        internal, tangent, _, material_trial = self.model._probe(state, factor, self.attempt)
        residual = internal - _combined_load(self.fixed, self.external, factor)
        projection, geometric = self.model._reduction(state, residual)
        free_projection = projection[:, self.free]
        load_direction = self.external
        if self.model._has_net:
            load_direction = load_direction - material_trial.load_derivative
        return _Equations(
            state,
            factor,
            _work_coordinates(self.model, state)[self.rows] / self.dq,
            self.row * (free_projection.T @ residual),
            _scaled_spatial_tangent(tangent, projection, geometric, self.free, self.row, self.dq),
            self.row * (free_projection.T @ load_direction),
            material_trial,
            residual,
        )

    def trial(self, point, delta, alpha=1.0):
        step = np.zeros(self.model.dofs.n_total)
        step[self.rows] = alpha * self.dq * delta[:-1]
        return self.equations(
            self.model._trial(point.state, step), point.factor + alpha * delta[-1]
        )

    def correct(self, point, constraint):
        for iteration in range(self.max_iterations + 1):
            control, gradient = constraint(point)
            residual = np.r_[point.residual, control]
            merit = np.linalg.norm(residual)
            if not math.isfinite(merit):
                raise SpatialEquilibriumError("NONFINITE_CONTROL_RESIDUAL")
            border = bordered_tangent(point.stiffness, point.load_direction, gradient)
            delta = solve_reduced(_csr(border), -residual)
            error = float(np.linalg.norm(point.residual))
            if error <= 1e-9 and abs(control) <= 1e-10:
                return point, ControlledPoint(
                    point.factor, point.state, error, float(control), iteration
                )
            if iteration == self.max_iterations:
                break
            for cut in range(16):
                alpha = 0.5**cut
                try:
                    trial = self.trial(point, delta, alpha)
                    new_control, _ = constraint(trial)
                    new_merit = np.linalg.norm(np.r_[trial.residual, new_control])
                    if math.isfinite(new_merit) and new_merit <= (1 - 1e-4 * alpha) * merit:
                        point = trial
                        break
                except (ValueError, OverflowError):
                    continue
            else:
                raise SpatialEquilibriumError("CONTROL_LINE_SEARCH_EXHAUSTED")
        raise SpatialEquilibriumError("CONTROL_CORRECTION_LIMIT")

    def displacement_index(self, node, component):
        if type(component) is not Dof or component not in (Dof.UX, Dof.UY, Dof.UZ):
            raise ValueError("controlled coordinate must be a Cartesian translation")
        matches = np.flatnonzero(self.rows == self.model.dofs.index(node, component))
        if len(matches) != 1:
            raise ValueError("controlled translation must be retained and free")
        return int(matches[0])

    def displacement_target(self, point, index, target):
        selector = np.zeros(len(self.rows) + 1)
        selector[index] = 1.0

        def constraint(trial):
            return trial.coordinates[index] - target, selector

        if point.state.material_history is not None:
            control_error, gradient = constraint(point)
            if control_error:
                # A yield crossing can change the directional tangent. Start
                # the corrector at the displacement predictor in this case.
                border = bordered_tangent(point.stiffness, point.load_direction, gradient)
                predictor = solve_reduced(_csr(border), -np.r_[point.residual, control_error])
                point = self.trial(point, predictor)
        return self.correct(point, constraint)

    def accept(self, point, result):
        state = _accepted_state(
            self.attempt, point.state, point.factor, point.material_trial, point.full_residual
        )
        return replace(point, state=state), replace(result, state=state)

    def origin(self):
        initial = self.model.initial_state()
        corrections = 0
        if self.fixed is not None or self.model._has_fixed_member_load:
            origin = _solve_spatial_target(
                self.model,
                _combined_load(self.fixed, self.external, 0.0),
                initial,
                force_scale_N=self.force_scale,
                length_scale_m=self.length,
                max_iterations=self.max_iterations,
                load_factor=0.0,
                reference_load=self.external,
                fixed_load=self.fixed,
            )
            initial = origin.state
            corrections = len(origin.acceptance_history)
        if initial.material_history is not None:
            self.authority = _MaterialAuthority(initial)
        point = self.restart(initial, 0.0)
        error = float(np.linalg.norm(point.residual))
        if not math.isfinite(error) or error > 1e-9:
            raise SpatialEquilibriumError("INITIAL_CONTROL_EQUILIBRIUM")
        solve_reduced(_csr(point.stiffness), np.zeros(len(self.rows)))
        return point, ControlledPoint(0.0, point.state, error, 0.0, corrections)


def solve_spatial_displacement_path(
    model: SpatialModel,
    reference_loads,
    node: str,
    component: Dof,
    targets_m,
    *,
    force_scale_N: float,
    length_scale_m: float,
    max_iterations: int = 30,
    fixed_loads=(),
) -> ControlledPath:
    """Control an absolute Cartesian translation from the fixed-load equilibrium."""
    if type(component) is not Dof or component not in (Dof.UX, Dof.UY, Dof.UZ):
        raise ValueError("controlled coordinate must be a Cartesian translation")
    controls = _SpatialControls(
        model, reference_loads, force_scale_N, length_scale_m, max_iterations, fixed_loads
    )
    index = controls.displacement_index(node, component)
    targets_m = tuple(targets_m)
    if not targets_m:
        raise ValueError("at least one displacement target required")
    targets = real_array(targets_m, (len(targets_m),)) / controls.length
    accepted = []
    try:
        point, origin = controls.origin()
        accepted.append(origin)
        for target in targets:
            if point.state.material_history is not None:
                point = controls.restart(point.state, point.factor)

            point, result = controls.displacement_target(point, index, target)
            point, result = controls.accept(point, result)
            accepted.append(result)
    except (SpatialEquilibriumError, ArithmeticError, MaterialEvaluationError) as exc:
        return ControlledPath(tuple(accepted), "TARGET_FAILED", str(exc))
    return ControlledPath(tuple(accepted), "TARGETS_REACHED")


def solve_spatial_arc_length_path(
    model: SpatialModel,
    reference_loads,
    increments,
    *,
    force_scale_N: float,
    length_scale_m: float,
    load_weight: float = 1.0,
    max_iterations: int = 30,
    fixed_loads=(),
) -> ControlledPath:
    """Advance a sphere in free translations divided by L and weighted load factor.

    Angular/warping coordinates remain in equilibrium and are absent from the
    radius metric. The secant selects orientation. Rank failures stop the path.
    """
    controls = _SpatialControls(
        model, reference_loads, force_scale_N, length_scale_m, max_iterations, fixed_loads
    )
    increments = tuple(increments)
    radii = real_array(increments, (len(increments),))
    (weight,) = real_array((load_weight,), (1,))
    if not len(radii) or (radii <= 0).any() or weight <= 0:
        raise ValueError("positive arc increments and load weight required")
    metric = controls.translation
    accepted = []
    orientation = None
    try:
        point, origin = controls.origin()
        accepted.append(origin)
        for radius in radii:
            if point.state.material_history is not None:
                point = controls.restart(point.state, point.factor)
            parent = point
            predictor_row = np.zeros(len(controls.rows) + 1)
            if orientation is None:
                predictor_row[-1] = weight
            else:
                predictor_row[:-1][metric] = orientation[:-1]
                predictor_row[-1] = weight * orientation[-1]
            predictor_matrix = bordered_tangent(
                parent.stiffness, parent.load_direction, predictor_row
            )
            predictor = solve_reduced(_csr(predictor_matrix), np.r_[np.zeros(len(metric)), 1.0])
            metric_direction = np.r_[predictor[:-1][metric], weight * predictor[-1]]
            predictor *= radius / math.hypot(*metric_direction)
            trial = controls.trial(parent, predictor)

            def constraint(candidate, parent=parent, radius=radius):
                du = (candidate.coordinates - parent.coordinates) * metric
                dl = candidate.factor - parent.factor
                measure = np.r_[du[metric], weight * dl]
                error = (measure @ measure - radius * radius) / (2 * radius)
                return error, np.r_[du, weight**2 * dl] / radius

            point, result = controls.correct(trial, constraint)
            orientation = np.r_[
                (point.coordinates - parent.coordinates)[metric],
                weight * (point.factor - parent.factor),
            ]
            if orientation @ metric_direction <= 0:
                raise SpatialEquilibriumError("ARC_ORIENTATION_REVERSED")
            point, result = controls.accept(point, result)
            accepted.append(result)
    except (SpatialEquilibriumError, ArithmeticError, MaterialEvaluationError) as exc:
        return ControlledPath(tuple(accepted), "TARGET_FAILED", str(exc))
    return ControlledPath(tuple(accepted), "TARGETS_REACHED")
