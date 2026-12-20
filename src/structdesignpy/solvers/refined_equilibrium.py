"""Explicit G-NUM-01 candidate for linear affine equilibrium."""

from dataclasses import dataclass

from ._portable_residual import RefinementAttempt, bounded_refinement
from .linear_static import LinearStaticResult, _solve_linear_static
from .sparse_equilibrium import (
    _factor_equilibrated,
    _guarded_solution,
    _solve_sparse,
    solve_reduced,
)


@dataclass(frozen=True, slots=True)
class RefinementReceipt:
    reason: str
    attempts: tuple[RefinementAttempt, ...]
    initial_failure: str | None = None


class RefinementRejectedError(ArithmeticError):
    """Numerical rejection with the original sparse guard and attempted corrections."""

    def __init__(self, receipt: RefinementReceipt):
        super().__init__(f"sparse refinement rejected: {receipt.reason}")
        self.receipt = receipt


def solve_linear_static_refined(model, nodal_loads=(), *, ties=()):
    """Opt-in linear candidate. Four corrections at most, using the original LU.

    The ordinary linear solution is returned untouched if the original guard
    passes. A failed guard can be recovered only by a strictly improving GEN
    candidate passing the original and both compensated residual checks.
    """
    receipt = RefinementReceipt("ORIGINAL_GUARD_PASS", ())

    def reduced(tangent, rhs):
        nonlocal receipt
        if not len(rhs):
            return solve_reduced(tangent, rhs)
        scaled, f, col, factor, floor = _factor_equilibrated(tangent, rhs)
        y = factor.solve(f)
        try:
            return _guarded_solution(scaled, f, col, y, floor)
        except ArithmeticError as original:
            try:
                attempts, best, reason = bounded_refinement(
                    tangent, rhs, scaled.tocsr(), f, col, y, factor.U.diagonal(), factor.solve
                )
            except (ArithmeticError, ValueError) as exc:
                raise RefinementRejectedError(
                    RefinementReceipt(str(exc), (), str(original))
                ) from original
            receipt = RefinementReceipt(reason, attempts, str(original))
            if not best.research_gate_pass:
                raise RefinementRejectedError(receipt) from original
        try:
            return _guarded_solution(scaled, f, col, best.scaled_x, floor)
        except ArithmeticError as exc:
            raise RefinementRejectedError(
                RefinementReceipt(
                    "ORIGINAL_GUARD_RECHECK_FAILED", attempts, receipt.initial_failure
                )
            ) from exc

    def sparse(system, transform):
        return _solve_sparse(system, transform, reduced)

    result: LinearStaticResult = _solve_linear_static(model, nodal_loads, ties, sparse)
    return result, receipt
