"""Accepted-state load control and bounded numerical cutback for spatial Newton."""

from collections.abc import Iterable
from dataclasses import dataclass
from math import copysign

from ..assembly import NodalLoad
from ..core.element_inputs import real_array
from ..elements.fiber_corotational import MaterialEvaluationError
from .sparse_equilibrium import UnresolvedStiffnessError
from .spatial_nonlinear import (
    SpatialEquilibriumError,
    SpatialModel,
    SpatialResult,
    _combined_load,
    _dead_load_vector,
    _fixed_load_vector,
    _MaterialAuthority,
    _solve_spatial_target,
)

# Same retryable iteration and line-search statuses as FireStructPy continuation_retry.
_RETRYABLE = frozenset({"CORRECTION_LIMIT", "LINE_SEARCH_EXHAUSTED"})


@dataclass(frozen=True, slots=True)
class LoadPathPoint:
    load_factor: float
    equilibrium: SpatialResult


@dataclass(frozen=True, slots=True)
class LoadPathAttempt:
    parent_factor: float
    trial_factor: float
    status: str


@dataclass(frozen=True, slots=True)
class SpatialLoadPath:
    accepted: tuple[LoadPathPoint, ...]
    attempts: tuple[LoadPathAttempt, ...]
    requested_targets: tuple[float, ...]
    reached_targets: int
    status: str


def solve_spatial_load_path(
    model: SpatialModel,
    reference_loads: Iterable[NodalLoad],
    targets: Iterable[float],
    *,
    force_scale_N: float,
    length_scale_m: float,
    max_iterations: int = 30,
    max_cutbacks: int = 0,
    max_attempts: int = 2048,
    fixed_loads: Iterable[NodalLoad] = (),
) -> SpatialLoadPath:
    """Reach the exact requested factors in order, including reversal and unloading.

    A limit or line-search failure can halve the increment from the same accepted
    parent. Fixed nodal and typed member loads are equilibrated at factor zero, then
    held while the proportional nodal and member patterns are varied.
    A successful subdivision seeds the next increment, with bounded
    growth on an easy solve. Every subdivision is visible in the ledger. Rank
    and backward error failures preserve the last accepted point.
    """
    targets = tuple(targets)
    if not targets:
        raise ValueError("at least one load factor target is required")
    targets = tuple(map(float, real_array(targets, (len(targets),))))
    if type(max_cutbacks) is not int or not 0 <= max_cutbacks <= 8:
        raise ValueError("max_cutbacks must be an integer between 0 and 8")
    if type(max_attempts) is not int or max_attempts < 1:
        raise ValueError("max_attempts must be a positive integer")
    pattern = _dead_load_vector(model, reference_loads)
    fixed = _fixed_load_vector(model, fixed_loads)
    initial = model.initial_state()
    authority = None if initial.material_history is None else _MaterialAuthority(initial)

    def evaluate(factor, state, *, publish_history=True):
        return _solve_spatial_target(
            model,
            _combined_load(fixed, pattern, factor),
            state,
            force_scale_N=force_scale_N,
            length_scale_m=length_scale_m,
            max_iterations=max_iterations,
            publish_history=publish_history,
            load_factor=factor,
            reference_load=pattern,
            authority=authority,
            fixed_load=fixed,
        )

    # The fixed-load equilibrium must succeed before any proportional attempt.
    try:
        virgin = evaluate(
            0.0, initial, publish_history=fixed is not None or model._has_fixed_member_load
        )
    except (SpatialEquilibriumError, ArithmeticError, MaterialEvaluationError) as exc:
        return SpatialLoadPath(
            (), (LoadPathAttempt(0.0, 0.0, str(exc)),), targets, 0, "INITIAL_FAILED"
        )
    accepted = [LoadPathPoint(0.0, virgin)]
    attempts = []
    reached = 0

    def result(status):
        return SpatialLoadPath(tuple(accepted), tuple(attempts), targets, reached, status)

    for target in targets:
        next_increment = None
        while accepted[-1].load_factor != target:
            parent = accepted[-1]
            span = target - parent.load_factor
            step_target = target
            if next_increment is not None and next_increment < abs(span):
                candidate = parent.load_factor + copysign(next_increment, span)
                step_target = min(candidate, target) if span > 0 else max(candidate, target)
            for cut in range(max_cutbacks + 1):
                if len(attempts) >= max_attempts:
                    return result("ATTEMPT_LIMIT")
                if step_target == parent.load_factor:
                    return result("UNREPRESENTABLE_INCREMENT")
                try:
                    trial = evaluate(step_target, parent.equilibrium.state)
                except (SpatialEquilibriumError, ArithmeticError, MaterialEvaluationError) as exc:
                    attempts.append(LoadPathAttempt(parent.load_factor, step_target, str(exc)))
                    if isinstance(exc, MaterialEvaluationError):
                        return result("MATERIAL_TRIAL_FAILED")
                    if isinstance(exc, UnresolvedStiffnessError):
                        return result("UNRESOLVED_STIFFNESS")
                    if isinstance(exc, ArithmeticError):
                        return result("LINEAR_BACKWARD_ERROR")
                    if str(exc) not in _RETRYABLE:
                        return result("TARGET_FAILED")
                    if cut == max_cutbacks:
                        return result("CUTBACK_EXHAUSTED")
                    step_target = 0.5 * parent.load_factor + 0.5 * step_target
                else:
                    accepted.append(LoadPathPoint(step_target, trial))
                    attempts.append(LoadPathAttempt(parent.load_factor, step_target, "CONVERGED"))
                    next_increment = abs(step_target - parent.load_factor)
                    if cut == 0 and len(trial.acceptance_history) < max_iterations:
                        next_increment *= 2.0
                    break
        reached += 1
    return result("TARGETS_REACHED")
