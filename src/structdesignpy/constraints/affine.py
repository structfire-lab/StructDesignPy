"""Sparse affine constraints for the K0 linear equilibrium increment."""

from dataclasses import dataclass
from math import isfinite

import numpy as np

from structdesignpy.core._immutable import _immutable_array
from ..assembly.csr import CSRMatrix
from ..core.dof import DofManager


@dataclass(frozen=True, slots=True)
class AffineTie:
    """One dependent global DOF as an offset plus weighted independent DOFs."""

    dependent: int
    terms: tuple[tuple[int, float], ...]
    offset: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "terms", tuple(tuple(term) for term in self.terms))


@dataclass(frozen=True, slots=True, eq=False, init=False)
class Transformation:
    """Map reduced coordinates to global displacement as ``u = offset + matrix @ q``."""

    matrix: CSRMatrix
    transpose: CSRMatrix
    offset: np.ndarray
    independent_dofs: tuple[int, ...]

    def __init__(self, dofs: DofManager, ties: tuple[AffineTie, ...] = ()) -> None:
        fixed = dict(zip(dofs.fixed_dofs, dofs.fixed_values, strict=True))
        by_dependent = {}
        for tie in ties:
            if not isinstance(tie, AffineTie):
                raise ValueError("ties must contain AffineTie records")
            self._index(tie.dependent, dofs.n_total)
            if tie.dependent in fixed or tie.dependent in by_dependent:
                raise ValueError("duplicate or conflicting dependent DOF")
            by_dependent[tie.dependent] = tie

        independent = tuple(index for index in dofs.free_dofs if index not in by_dependent)
        columns = {index: column for column, index in enumerate(independent)}
        rows = list(independent)
        cols = list(range(len(independent)))
        values = [1.0] * len(independent)
        offset = np.zeros(dofs.n_total)
        offset[list(fixed)] = list(fixed.values())
        for dependent, tie in by_dependent.items():
            offset[dependent] = self._real(tie.offset)
            seen = set()
            if not tie.terms:
                raise ValueError("an affine tie requires at least one independent DOF")
            for index, coefficient in tie.terms:
                self._index(index, dofs.n_total)
                if index not in columns or index in seen:
                    raise ValueError("tie terms must reference distinct independent DOFs")
                weight = self._real(coefficient)
                if weight == 0.0:
                    raise ValueError("an affine tie coefficient must be nonzero")
                rows.append(dependent)
                cols.append(columns[index])
                values.append(weight)
                seen.add(index)

        matrix = CSRMatrix.from_coo(rows, cols, values, (dofs.n_total, len(independent)))
        object.__setattr__(self, "matrix", matrix)
        transpose = CSRMatrix.from_coo(cols, rows, values, matrix.shape[::-1])
        object.__setattr__(self, "transpose", transpose)
        object.__setattr__(self, "offset", _immutable_array(offset, np.float64))
        object.__setattr__(self, "independent_dofs", independent)

    def expand(self, reduced_displacement: np.ndarray) -> np.ndarray:
        """Recover the full displacement, including prescribed values."""
        return self.offset + self.matrix @ reduced_displacement

    def project(self, global_force: np.ndarray) -> np.ndarray:
        """Preserve virtual work when projecting a force or residual."""
        return self.transpose @ global_force

    @staticmethod
    def _index(value: object, count: int) -> None:
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or not 0 <= value < count
        ):
            raise ValueError("tie DOF is outside the active global indices")

    @staticmethod
    def _real(value: object) -> float:
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            raise ValueError("affine coefficient and offset must be finite real numbers")
        result = float(value)
        if not isfinite(result):
            raise ValueError("affine coefficient and offset must be finite real numbers")
        return result
