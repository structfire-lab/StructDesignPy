"""Fixed-load sparse affine reduction and equilibrated SuperLU solve.

The algorithm and pivot check come from FireStructPy sparse_equilibrium.
The frozen legacy path retains its existing MechanismError contract.
"""

from dataclasses import dataclass

import numpy as np

from structdesignpy.core._immutable import _immutable_array
from ..assembly import CSRMatrix, SparseSystem, recover_reactions
from structdesignpy.constraints.affine import Transformation


# Published constant of the threshold below which a row holds rounding only.
_ROUNDING_ROW = 1000


class UnresolvedStiffnessError(ArithmeticError):
    """Rank or factorization failure in the reduced stiffness equations."""


class ResidualCheckError(ArithmeticError):
    """A finite solution of a factorized system leaves more than rounding in an equation."""


@dataclass(frozen=True, slots=True, eq=False)
class SparseSolution:
    """Displacement, signed global residual and its independent-coordinate projection."""

    displacement_glb: np.ndarray
    reaction_glb: np.ndarray
    residual_reduced: np.ndarray
    tangent_reduced: CSRMatrix


def _scipy_csr(matrix: CSRMatrix):
    try:
        from scipy.sparse import csr_matrix
    except ImportError as exc:
        raise ImportError("sparse equilibrium requires SciPy (install the sparse extra)") from exc
    return csr_matrix((matrix.data, matrix.indices, matrix.indptr), shape=matrix.shape)


def reduce_tangent(matrix: CSRMatrix, transformation: Transformation) -> CSRMatrix:
    """Project a global tangent as P.T @ K @ P, preserving nonsymmetric entries."""
    projection = transformation.matrix
    if matrix.shape != (projection.shape[0], projection.shape[0]):
        raise ValueError("stiffness dimensions do not match the transformation")
    basis = _scipy_csr(projection)
    reduced = (basis.T @ _scipy_csr(matrix) @ basis).tocsr()
    reduced.eliminate_zeros()
    reduced.sort_indices()
    return CSRMatrix(reduced.data, reduced.indices, reduced.indptr, reduced.shape)


def solve_reduced(tangent: CSRMatrix, rhs: np.ndarray) -> np.ndarray:
    """Solve a reduced system using SuperLU, including indefinite tangents."""
    size = tangent.shape[0]
    if tangent.shape != (size, size) or rhs.shape != (size,) or not np.isfinite(rhs).all():
        raise ValueError("a square reduced tangent and matching finite force are required")
    if size == 0:
        return np.empty(0)
    data = _factor_equilibrated(tangent, rhs)
    scaled, scaled_rhs, col_max, factor, pivot_floor = data
    return _guarded_solution(scaled, scaled_rhs, col_max, factor.solve(scaled_rhs), pivot_floor)


def _factor_equilibrated(tangent, rhs):
    size = tangent.shape[0]
    reduced = _scipy_csr(tangent)
    from scipy.sparse.linalg import splu

    # Equilibrate rows and columns before checking numerical pivots. The pivot
    # check detects unresolved equations and does not classify structural stability.
    row_max = abs(reduced).max(axis=1).toarray().ravel()
    if (row_max == 0).any():
        raise UnresolvedStiffnessError("zero row in reduced stiffness")
    scaled = reduced.tocoo(copy=True)
    scaled.data /= row_max[scaled.row]
    col_max = abs(scaled).max(axis=0).toarray().ravel()
    if (col_max == 0).any():
        raise UnresolvedStiffnessError("zero column in reduced stiffness")
    scaled.data /= col_max[scaled.col]
    scaled_rhs = rhs / row_max
    if not np.isfinite(scaled_rhs).all():
        raise ArithmeticError("nonfinite equilibrated force vector")
    scaled = scaled.tocsc()
    try:
        factor = splu(scaled)
    except RuntimeError as exc:
        raise UnresolvedStiffnessError("reduced stiffness factorization failed") from exc
    pivot_floor = 64 * np.finfo(np.float64).eps * size
    pivots = factor.U.diagonal()
    if not np.isfinite(pivots).all() or (abs(pivots) <= pivot_floor).any():
        raise UnresolvedStiffnessError("numerically unresolved reduced stiffness pivot")
    return scaled, scaled_rhs, col_max, factor, pivot_floor


def _guarded_solution(scaled, scaled_rhs, col_max, scaled_solution, pivot_floor):
    balance = abs(scaled @ scaled_solution - scaled_rhs)
    scale = abs(scaled) @ abs(scaled_solution) + abs(scaled_rhs)
    solution = scaled_solution / col_max
    if not all(np.isfinite(value).all() for value in (balance, scale, solution)):
        # The rows cannot be judged. This is not a residual that a second check may accept.
        raise ArithmeticError("nonfinite sparse solution or row scale")
    if (balance > pivot_floor * scale).any():
        # The sway equation of a symmetric frame under gravity has only rounding in it, and
        # so has its residual. Such a row has no scale of its own and is measured against the
        # largest unknown (Arioli, Demmel and Duff 1989, doi:10.1137/0610013). All other rows
        # keep the first limit.
        size = abs(scaled)
        largest = abs(scaled_solution).max()
        threshold = _ROUNDING_ROW * len(scaled_rhs) * np.finfo(np.float64).eps
        row_max = size.max(axis=1).toarray().ravel()
        # A nonfinite replacement scale would let an invalid trial pass. Only
        # evaluate the enlarged scale on rows that actually use it.
        with np.errstate(over="ignore", invalid="ignore"):
            reference = row_max * largest + abs(scaled_rhs)
            if not np.isfinite(reference).all():
                raise ArithmeticError("nonfinite sparse row reference")
            noise = scale <= threshold * reference
            if noise.any():
                row_sum = np.asarray(size.sum(axis=1)).ravel()
                scale[noise] = (size @ abs(scaled_solution))[noise] + row_sum[noise] * largest
                if not np.isfinite(scale[noise]).all():
                    raise ArithmeticError("nonfinite sparse replacement row scale")
        if not (balance <= pivot_floor * scale).all():
            raise ResidualCheckError("sparse solve failed the scaled residual check")
    return solution


def solve_sparse(system: SparseSystem, transformation: Transformation) -> SparseSolution:
    """Solve ``P.T @ (K @ (offset + P @ q) - force) = 0`` using optional SciPy."""
    return _solve_sparse(system, transformation, solve_reduced)


def _solve_sparse(system, transformation, reduced_solver):
    matrix = system.stiffness
    tangent = reduce_tangent(matrix, transformation)
    rhs = transformation.project(system.force - matrix @ transformation.offset)
    displacement = transformation.expand(reduced_solver(tangent, rhs))
    reaction = recover_reactions(system, displacement)
    residual = transformation.project(reaction)
    if not all(np.isfinite(value).all() for value in (displacement, reaction, residual)):
        raise ArithmeticError("nonfinite linear equilibrium result")
    return SparseSolution(
        _immutable_array(displacement, np.float64),
        _immutable_array(reaction, np.float64),
        _immutable_array(residual, np.float64),
        tangent,
    )


__all__ = [
    'SparseSolution',
    'reduce_tangent',
    'solve_reduced',
    'solve_sparse',
]
