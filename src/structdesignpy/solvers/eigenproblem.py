"""Symmetric eigenproblems with a positive definite mass matrix."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cholesky, eigh, solve_triangular

from structdesignpy.core._immutable import _immutable_array
from structdesignpy.assembly import CSRMatrix
from structdesignpy.core.element_inputs import real_array

_EPS = np.finfo(np.float64).eps
_RESIDUAL_LIMIT = 1e-10  # Original GEN whitened residual/Gram research limit.


class UnresolvedMetricError(ValueError):
    """B is not a numerically resolved positive-definite metric."""


def _frozen(value):
    return _immutable_array(value, np.asarray(value).dtype)


def _square(value):
    if type(value) is CSRMatrix:
        value = value.to_dense()
    shape = np.shape(value)
    if len(shape) != 2 or shape[0] != shape[1] or not shape[0]:
        raise ValueError("nonempty square matrix required")
    return real_array(value, shape)


def _symmetric(value):
    """Admit an exactly symmetric supplied operator without skew repair.

    The caller owns conservative provenance. A small numerical mismatch alone
    cannot establish a conservative source or justify symmetrization.
    """
    if not np.array_equal(value, value.T):
        raise ValueError("exactly symmetric supplied matrix required; GEN-SYM-01 is open")
    return value


def _equilibrated_metric(matrix, scale):
    """Apply the GEN roundoff check only to this owned congruence of exact SPD input."""
    original = _symmetric(matrix)
    scaled = _checked_scaling(original, (original / scale[:, None]) / scale[None, :])
    if np.array_equal(scaled, scaled.T):
        return scaled
    magnitude = np.maximum(abs(scaled), abs(scaled.T))
    u = np.divide(scaled, magnitude, out=np.zeros_like(scaled), where=magnitude != 0)
    v = np.divide(scaled.T, magnitude, out=np.zeros_like(scaled), where=magnitude != 0)
    if np.any(abs(u - v) > 64 * _EPS):
        raise ValueError("symmetric metric required after diagonal equilibration")
    return scaled / 2 + scaled.T / 2


def _checked_scaling(original, scaled):
    if not np.isfinite(scaled).all() or np.any((original != 0) & (scaled == 0)):
        raise ArithmeticError("unrepresentable matrix scaling")
    return scaled


def _pair(A, B):
    a, b = _square(A), _square(B)
    if a.shape != b.shape:
        raise ValueError("matching matrix shapes required")
    return a, b


def _maxabs(a):
    return float(np.max(abs(a)))


def _groups(values, band):
    """Sorted, bounded-span groups: no transitive chaining of distant roots."""
    groups = []
    start = 0
    for j in range(1, len(values)):
        if values[j] - values[start] > band:
            groups.append(tuple(range(start, j)))
            start = j
    groups.append(tuple(range(start, len(values))))
    return tuple(groups)


@dataclass(frozen=True, slots=True, eq=False)
class DefiniteEigenResult:
    eigenvalues: np.ndarray
    vectors: np.ndarray
    kinds: tuple[str, ...]
    zero_band: float
    numerical_groups: tuple[tuple[int, ...], ...]
    near_groups: tuple[tuple[int, ...], ...]
    scaled_residual: np.ndarray
    metric_gram: np.ndarray
    metric_scale: np.ndarray
    equilibrated_metric_eigenvalues: np.ndarray


def solve_symmetric_definite(A, B):
    """Solve A x = lambda B x with resolved SPD B, full dense spectrum.

    B-normalization is in the original ordered coordinates. Negative and
    unresolved near-zero eigenvalues are retained, not converted to frequencies.
    Numerical groups use the historical roundoff zero band; near groups use a
    separate 1e-8 spectral-scale diagnostic, not a declaration of equality.
    """
    return _solve_definite(A, B, admit=_symmetric)


def _solve_definite(A, B, *, admit):
    a, b = _pair(A, B)
    sa, sb = admit(a), admit(b)
    n = len(b)
    tol = 64 * _EPS * n
    if np.any(np.diag(sb) <= 0):
        raise UnresolvedMetricError("nonpositive metric diagonal; no mass repair")
    d = np.sqrt(np.diag(sb))
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        ae = _checked_scaling(a, (a / d[:, None]) / d[None, :])
        be = _checked_scaling(b, (b / d[:, None]) / d[None, :])
        # Average only roundoff-level input skew that passed the historical guard.
        ks = _checked_scaling(sa, (sa / d[:, None]) / d[None, :])
        ms = _checked_scaling(sb, (sb / d[:, None]) / d[None, :])
    ms = ms / 2 + ms.T / 2
    mv = eigh(ms, eigvals_only=True)
    if mv[0] <= tol * mv[-1]:
        raise UnresolvedMetricError("singular, indefinite or unresolved metric")
    lower = cholesky(ms, lower=True)
    half = solve_triangular(lower, ks, lower=True)
    h = solve_triangular(lower, half.T, lower=True).T
    if not np.isfinite(h).all():
        raise ArithmeticError("unrepresentable whitened pencil")
    # H is a known symmetric congruence, not an arbitrary external matrix.
    if not np.array_equal(h, h.T):
        h = h / 2 + h.T / 2
    scale = _maxabs(h) or 1.0
    values_scaled, z = eigh(_checked_scaling(h, h / scale))
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        values = _checked_scaling(values_scaled, values_scaled * scale)
        y = solve_triangular(lower.T, z, lower=False)
        phi = _checked_scaling(y, y / d[:, None])
    # Test the actually returned coordinates against the original A and B,
    # via congruent, dimensionless arithmetic (not merely the symmetrized H).
    y = d[:, None] * phi
    residual = (ae / scale) @ y - (be @ y) * (values / scale)
    whitened = solve_triangular(lower, residual, lower=True)
    spectral = _maxabs(values_scaled)
    error = np.linalg.norm(whitened, axis=0) / (spectral or 1.0)
    gram = y.T @ be @ y
    if (
        not np.isfinite(error).all()
        or np.max(error) > _RESIDUAL_LIMIT
        or not np.allclose(gram, np.eye(n), atol=_RESIDUAL_LIMIT, rtol=0)
    ):
        raise ArithmeticError("eigenpair residual or metric orthogonality failed")
    zero_scaled = tol * spectral
    kinds = tuple(
        "NEGATIVE" if v < -zero_scaled else "POSITIVE" if v > zero_scaled else "ZERO_BAND"
        for v in values_scaled
    )
    return DefiniteEigenResult(
        _frozen(values),
        _frozen(phi),
        kinds,
        zero_scaled * scale,
        _groups(values_scaled, zero_scaled),
        _groups(values_scaled, 1e-8 * spectral),
        _frozen(error),
        _frozen(gram),
        _frozen(d),
        _frozen(mv),
    )
