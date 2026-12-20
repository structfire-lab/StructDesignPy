"""Small deterministic CSR matrix backed only by NumPy arrays."""

from collections.abc import Iterable
from dataclasses import dataclass
from math import fsum

import numpy as np

from structdesignpy.core._immutable import _immutable_array


def _integer_vector(values: Iterable[int], field: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{field} must be a one-dimensional integer array")
    if array.size == 0:
        return np.empty(0, dtype=np.int64)
    if not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{field} must be a one-dimensional integer array")
    if np.issubdtype(array.dtype, np.bool_):
        raise ValueError(f"{field} must not be boolean")
    return np.asarray(array, dtype=np.int64)


def _shape_pair(shape: tuple[int, int]) -> tuple[int, int]:
    if not isinstance(shape, tuple) or len(shape) != 2:
        raise ValueError("shape must be a pair of non-negative integers")
    result = []
    for value in shape:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError("shape must be a pair of non-negative integers")
        if value < 0:
            raise ValueError("shape must be a pair of non-negative integers")
        result.append(int(value))
    return result[0], result[1]


def _readonly(array: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Return a defensive immutable snapshot backed by immutable bytes."""
    return _immutable_array(array, dtype)


@dataclass(frozen=True)
class CSRMatrix:
    """Canonical CSR storage with sorted columns and duplicate COO entries summed."""

    data: np.ndarray
    indices: np.ndarray
    indptr: np.ndarray
    shape: tuple[int, int]

    def __post_init__(self) -> None:
        shape = _shape_pair(self.shape)
        data = np.asarray(self.data)
        indices = _integer_vector(self.indices, "indices")
        indptr = _integer_vector(self.indptr, "indptr")
        if data.ndim != 1 or not np.issubdtype(data.dtype, np.number):
            raise ValueError("data must be a one-dimensional numeric array")
        if np.issubdtype(data.dtype, np.complexfloating) or np.issubdtype(data.dtype, np.bool_):
            raise ValueError("data must contain real numeric values")
        data = np.asarray(data, dtype=np.float64)
        if len(data) != len(indices):
            raise ValueError("data and indices lengths differ")
        if len(indptr) != shape[0] + 1 or not len(indptr):
            raise ValueError("indptr length must equal n_rows + 1")
        if indptr[0] != 0 or indptr[-1] != len(data) or np.any(np.diff(indptr) < 0):
            raise ValueError("invalid indptr offsets")
        if np.any(indices < 0) or np.any(indices >= shape[1]):
            raise ValueError("column index out of range")
        if not np.isfinite(data).all():
            raise ValueError("CSR data must be finite")
        for row in range(shape[0]):
            row_indices = indices[indptr[row] : indptr[row + 1]]
            if len(row_indices) > 1 and np.any(np.diff(row_indices) <= 0):
                raise ValueError("column indices must be strictly increasing per row")
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "data", _readonly(data, np.float64))
        object.__setattr__(self, "indices", _readonly(indices, np.int64))
        object.__setattr__(self, "indptr", _readonly(indptr, np.int64))

    @classmethod
    def from_coo(
        cls,
        rows: Iterable[int],
        cols: Iterable[int],
        values: Iterable[float],
        shape: tuple[int, int],
    ) -> "CSRMatrix":
        """Convert COO contributions to sorted CSR, summing duplicate coordinates."""
        n_rows, n_cols = _shape_pair(shape)
        row = _integer_vector(rows, "rows")
        col = _integer_vector(cols, "cols")
        raw_values = np.asarray(values)
        if raw_values.ndim != 1 or not np.issubdtype(raw_values.dtype, np.number):
            raise ValueError("values must be a one-dimensional numeric array")
        if np.issubdtype(raw_values.dtype, np.complexfloating) or np.issubdtype(
            raw_values.dtype, np.bool_
        ):
            raise ValueError("values must contain real numeric values")
        value = np.asarray(raw_values, dtype=np.float64)
        if not (len(row) == len(col) == len(value)):
            raise ValueError("COO row, column and value lengths differ")
        if not np.isfinite(value).all():
            raise ValueError("COO values must be finite")
        if np.any(row < 0) or np.any(row >= n_rows):
            raise ValueError("COO row index out of range")
        if np.any(col < 0) or np.any(col >= n_cols):
            raise ValueError("COO column index out of range")

        if len(value) == 0:
            return cls(
                data=np.empty(0, dtype=np.float64),
                indices=np.empty(0, dtype=np.int64),
                indptr=np.zeros(n_rows + 1, dtype=np.int64),
                shape=(n_rows, n_cols),
            )

        order = np.lexsort((col, row))
        row = row[order]
        col = col[order]
        value = value[order]
        starts = np.flatnonzero(np.r_[True, (row[1:] != row[:-1]) | (col[1:] != col[:-1])])
        ends = np.r_[starts[1:], len(value)]
        unique_rows = row[starts]
        unique_cols = col[starts]
        summed_values = np.asarray(
            [
                fsum(float(item) for item in value[start:end])
                for start, end in zip(starts, ends, strict=True)
            ],
            dtype=np.float64,
        )
        nonzero = summed_values != 0.0
        unique_rows = unique_rows[nonzero]
        unique_cols = unique_cols[nonzero]
        summed_values = summed_values[nonzero]
        counts = np.bincount(unique_rows, minlength=n_rows).astype(np.int64)
        indptr = np.empty(n_rows + 1, dtype=np.int64)
        indptr[0] = 0
        np.cumsum(counts, out=indptr[1:])
        return cls(summed_values, unique_cols, indptr, (n_rows, n_cols))

    @property
    def nnz(self) -> int:
        return len(self.data)

    def to_dense(self) -> np.ndarray:
        dense = np.zeros(self.shape, dtype=np.float64)
        for row in range(self.shape[0]):
            start, end = self.indptr[row], self.indptr[row + 1]
            dense[row, self.indices[start:end]] = self.data[start:end]
        return dense

    def matvec(self, vector: Iterable[float]) -> np.ndarray:
        value = np.asarray(vector)
        if value.ndim != 1 or value.shape[0] != self.shape[1]:
            raise ValueError("vector length must equal the CSR column count")
        if (
            not np.issubdtype(value.dtype, np.number)
            or np.issubdtype(value.dtype, np.complexfloating)
            or np.issubdtype(value.dtype, np.bool_)
        ):
            raise ValueError("vector must contain real numeric values")
        value = np.asarray(value, dtype=np.float64)
        if not np.isfinite(value).all():
            raise ValueError("vector must be finite")
        result = np.zeros(self.shape[0], dtype=np.float64)
        for row in range(self.shape[0]):
            start, end = self.indptr[row], self.indptr[row + 1]
            result[row] = self.data[start:end] @ value[self.indices[start:end]]
        return result

    def __matmul__(self, vector: Iterable[float]) -> np.ndarray:
        return self.matvec(vector)

    def submatrix(self, row_indices: Iterable[int], col_indices: Iterable[int]) -> "CSRMatrix":
        rows = _integer_vector(row_indices, "row_indices")
        cols = _integer_vector(col_indices, "col_indices")
        if len(set(rows.tolist())) != len(rows) or len(set(cols.tolist())) != len(cols):
            raise ValueError("submatrix indices must be unique")
        if np.any(rows < 0) or np.any(rows >= self.shape[0]):
            raise ValueError("submatrix row index out of range")
        if np.any(cols < 0) or np.any(cols >= self.shape[1]):
            raise ValueError("submatrix column index out of range")
        col_map = {int(old): new for new, old in enumerate(cols)}
        out_rows: list[int] = []
        out_cols: list[int] = []
        out_values: list[float] = []
        for new_row, old_row in enumerate(rows):
            start, end = self.indptr[int(old_row)], self.indptr[int(old_row) + 1]
            for old_col, value in zip(self.indices[start:end], self.data[start:end], strict=True):
                new_col = col_map.get(int(old_col))
                if new_col is not None:
                    out_rows.append(new_row)
                    out_cols.append(new_col)
                    out_values.append(float(value))
        return CSRMatrix.from_coo(out_rows, out_cols, out_values, (len(rows), len(cols)))

    def principal_submatrix(self, indices: Iterable[int]) -> "CSRMatrix":
        selected = _integer_vector(indices, "indices")
        return self.submatrix(selected, selected)
