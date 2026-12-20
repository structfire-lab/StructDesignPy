"""Common guarded mixed CSR Newton search; no dense reference dependency."""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix, diags

from structdesignpy.assembly import CSRMatrix
from structdesignpy.solvers.sparse_equilibrium import solve_reduced

from .publication import ChartEquilibriumError


def _canonical(matrix):
    matrix = matrix.tocsr()
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    matrix.sort_indices()
    return CSRMatrix(matrix.data, matrix.indices, matrix.indptr, matrix.shape)


@dataclass(frozen=True, slots=True, eq=False)
class SparseMixedActions:
    raw_chart_derivative: CSRMatrix
    reduced_chart_derivative: CSRMatrix
    reduced_residual: np.ndarray
    parameter_column: np.ndarray


class SparseNewton:
    """Fixed-parent sparse search shared by reference and installed block sessions."""

    def sparse_trial(self, increments, factor, *, parent):
        actions = self.inspect_trial(increments, factor, parent=parent)
        return self._sparse_actions(actions)

    def _search(self, factor, evaluations):
        count = 0

        def probe(increments, base=None):
            nonlocal count
            if count >= evaluations:
                raise ChartEquilibriumError('mixed sparse evaluation budget exhausted')
            count += 1
            a = self._probe(increments, factor, base_chart=base)
            return a, self._sparse_actions(a)

        def norm(a):
            return float(np.linalg.norm(a.reduced_residual*self._scale/self._energy, np.inf))

        a, sparse = probe(np.zeros(len(self._scale)))
        D = diags(self._scale)
        while True:
            merit = norm(sparse)
            if not np.isfinite(merit):
                raise ChartEquilibriumError('nonfinite sparse residual')
            if merit <= 1e-10:
                return a, count
            K = sparse.reduced_chart_derivative
            K = csr_matrix((K.data, K.indices, K.indptr), shape=K.shape)
            scaled = _canonical((D @ K @ D)/self._energy)
            try:
                z = solve_reduced(scaled, -sparse.reduced_residual*self._scale/self._energy)
            except ArithmeticError as exc:
                raise ChartEquilibriumError('guarded sparse Newton direction rejected') from exc
            # Derivative is at the current trial chart, not at the old accepted
            # chart coordinates. Compose left increments about that trial pose.
            # All local material evaluations still use the exact accepted parent.
            for j in range(20):
                candidate, cs = probe(self._scale*z*(0.5**j), a.chart)
                if norm(cs) < merit:
                    a, sparse = candidate, cs
                    break
            else:
                raise ChartEquilibriumError('mixed sparse line search exhausted')
