"""Research load-factor linearization for the existing fixed-parent mixed Bowing element.

No global assembly, commit, load stepping, or material law implementation. The
adapter consumes the common kernel's converged condensed derivatives; no
constitutive evaluation is repeated for the parameter column.
"""

from dataclasses import dataclass

import numpy as np

from ..core.element_inputs import exact_real, real_array
from .fiber_bowing import FiberBowingFrame3D, LocalEquilibriumError
from .fiber_bowing_load import (
    AffineReferenceForce,
    accept_loaded_trial,
    evaluate_loaded_bowing,
)
from .fiber_history import ArraySnapshot, FiberLineageError


def condense_parameter_column(hessian, residual, partial, external_count, scales, energy_J):
    """Implicit derivative at equilibrated internal coordinates, in physical units.

    H = derivative of full chart residual, partial = partial r/partial lambda
    at fixed p,a. Return (d a/d lambda, d r_p^cond/d lambda). A positive
    internal Hessian is NOT assumed: a mixed saddle system may be indefinite.
    The caller still owns its element-specific stability admission.
    """
    raw = np.asarray(residual)
    if raw.ndim != 1 or type(external_count) is not int or not 0 < external_count < len(raw):
        raise ValueError("explicit external/internal coordinate split required")
    n, p = len(raw), external_count
    r = real_array(residual, (n,))
    H = real_array(hessian, (n, n))
    g = real_array(partial, (n,))
    s = real_array(scales, (n - p,))
    energy = exact_real(energy_J, "energy_J")
    if energy <= 0 or np.any(s <= 0):
        raise ValueError("positive internal coordinate scales and reference energy required")
    A = H[p:, p:] * np.outer(s, s) / energy
    scaled_r = r[p:] * s / energy
    if not np.isfinite(A).all() or not np.isfinite(scaled_r).all():
        raise LocalEquilibriumError("NONFINITE_PARAMETER_SYSTEM", ())
    singular = np.linalg.svd(A, compute_uv=False)
    if singular[0] <= 0 or singular[-1] / singular[0] <= 1e-12:
        raise LocalEquilibriumError("SINGULAR_INTERNAL_BLOCK", ())
    if np.linalg.norm(scaled_r, np.inf) > 1e-10:
        raise LocalEquilibriumError("PARAMETER_REQUIRES_INTERNAL_EQUILIBRIUM", ())
    dx = -s * np.linalg.solve(A, s * g[p:] / energy)
    column = g[:p] + H[:p, p:] @ dx
    return real_array(dx, (n - p,)), real_array(column, (p,))


@dataclass(frozen=True, slots=True)
class BowingLoadPattern:
    """Applied load = fixed + lambda * direction, lambda is dimensionless."""

    fixed: AffineReferenceForce
    direction: AffineReferenceForce

    def __post_init__(self):
        if (
            type(self.fixed) is not AffineReferenceForce
            or type(self.direction) is not AffineReferenceForce
        ):
            raise ValueError("exact affine reference force pattern required")

    def at(self, load_factor):
        factor = exact_real(load_factor, "load_factor")
        a = np.array(self.fixed.start_N_m) + factor * np.array(self.direction.start_N_m)
        b = np.array(self.fixed.end_N_m) + factor * np.array(self.direction.end_N_m)
        return AffineReferenceForce(a, b)


@dataclass(frozen=True, slots=True, eq=False)
class BowingAdapterTrial:
    """Detached response and parameter derivative from one exact request."""

    owner: object
    parent: object
    attempt: object
    poses: tuple
    load_factor: float
    response_kind: str
    child: object
    _parameter: ArraySnapshot
    _internal_parameter: ArraySnapshot
    _binding: tuple

    @property
    def residual(self):
        return self.child.force if self.response_kind == "INTERNAL" else self.child.residual

    @property
    def tangent(self):
        return self.child.tangent

    @property
    def chart_hessian(self):
        return self.child.chart_hessian

    @property
    def parameter_column(self):
        """Derivative of returned residual w.r.t. dimensionless load factor."""
        return self._parameter.view()

    @property
    def internal_parameter_column(self):
        return self._internal_parameter.view()


@dataclass(frozen=True, slots=True, eq=False)
class BowingParameterAdapter:
    """An element-local prototype; global accepted authority stays with caller.

    `pattern=None` returns INTERNAL and a zero parameter derivative. Nodal
    loading is owned by global assembly. A pattern returns NET; the same
    distributed force must never be subtracted again by global assembly.
    """

    element: FiberBowingFrame3D
    pattern: BowingLoadPattern | None = None

    def __post_init__(self):
        if type(self.element) is not FiberBowingFrame3D:
            raise ValueError("exact mixed fibre element required")
        if self.pattern is not None and type(self.pattern) is not BowingLoadPattern:
            raise ValueError("exact fixed affine load pattern required")

    def evaluate(self, parent, poses, load_factor, attempt):
        if type(poses) is not tuple or len(poses) != 2 or attempt is None:
            raise ValueError("two ordered poses and explicit attempt token required")
        factor = exact_real(load_factor, "load_factor")
        e = self.element
        if self.pattern is None:
            child = e.evaluate(parent, *poses)
            e.accept_trial(parent, child)  # Checks only; does not publish.
            kind = "INTERNAL"
            dx, g = np.zeros(e.size - 7), np.zeros(12)
        else:
            load = self.pattern.at(factor)
            child = evaluate_loaded_bowing(
                e, parent, *poses, load, reference_load=self.pattern.direction
            )
            accept_loaded_trial(e, parent, child)  # Checks only; does not publish.
            if child.load is not load:
                raise FiberLineageError("loaded trial does not bind the applied load")
            kind = "NET"
            g = child.load_derivative
            dx = child.internal_load_derivative
            if g is None or dx is None:
                raise FiberLineageError("missing converged load linearization")
        if (
            child.parent is not parent
            or len(child.poses) != 2
            or any(a is not b for a, b in zip(poses, child.poses, strict=True))
        ):
            raise FiberLineageError("child trial does not bind the requested parent and poses")
        out = BowingAdapterTrial(
            self,
            parent,
            attempt,
            poses,
            factor,
            kind,
            child,
            ArraySnapshot.from_value(g, (12,)),
            ArraySnapshot.from_value(dx, (e.size - 7,)),
            (),
        )
        object.__setattr__(
            out,
            "_binding",
            (
                id(out),
                self,
                parent,
                attempt,
                poses,
                factor,
                kind,
                child,
                out._parameter,
                out._internal_parameter,
            ),
        )
        return out

    def candidate(self, current, trial, poses, load_factor, attempt):
        """Check a candidate against the caller's exact selected request only."""
        factor = exact_real(load_factor, "load_factor")
        if type(trial) is not BowingAdapterTrial or trial.owner is not self:
            raise FiberLineageError("foreign adapter trial")
        kind = "INTERNAL" if self.pattern is None else "NET"
        if (
            trial.parent is not current
            or trial.attempt is not attempt
            or type(poses) is not tuple
            or len(poses) != 2
            or any(a is not b for a, b in zip(poses, trial.poses, strict=True))
            or trial.load_factor != factor
            or trial.response_kind != kind
            or trial._binding
            != (
                id(trial),
                self,
                current,
                attempt,
                trial.poses,
                factor,
                kind,
                trial.child,
                trial._parameter,
                trial._internal_parameter,
            )
        ):
            raise FiberLineageError("stale or mismatched selected request")
        if kind == "INTERNAL":
            return self.element.accept_trial(current, trial.child)
        return accept_loaded_trial(self.element, current, trial.child)
