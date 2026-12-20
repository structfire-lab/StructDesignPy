"""Full-spectrum dense symmetric pencils, with explicit numerical admission.

The SPD path migrates the GEN modal mass whitening, Cholesky and residual
contract (LINEAR_MODAL_CONTRACT.md). It is deliberately independent of modal
physics. The regular indefinite/singular-B path uses homogeneous QZ pairs.
Neither path assigns physical buckling, stability or vibration labels.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cholesky, eig, eigh, solve_triangular, svdvals

from structdesignpy.core._immutable import _immutable_array
from structdesignpy.assembly import CSRMatrix
from structdesignpy.core.element_inputs import real_array

_EPS = np.finfo(np.float64).eps
_RESIDUAL_LIMIT = 1e-10  # Original GEN whitened residual/Gram research limit.


class UnresolvedMetricError(ValueError):
    """B is not a numerically resolved positive-definite metric."""


class UnresolvedPencilError(ValueError):
    """Regularity or the numerical representation is unresolved, not a physics verdict."""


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


@dataclass(frozen=True, slots=True, eq=False)
class PencilResult:
    # alpha/beta refer to the equilibrated, separately normalized operators.
    alpha: np.ndarray
    beta: np.ndarray
    operator_scales: tuple[float, float]
    coordinate_scale: np.ndarray
    values: tuple[complex | None, ...]
    kinds: tuple[str, ...]
    right_vectors: np.ndarray
    left_vectors: np.ndarray
    right_residual: np.ndarray
    left_residual: np.ndarray
    pairing_indicator: np.ndarray
    poorly_paired: tuple[bool, ...]
    near_pairs: tuple[tuple[int, int], ...]
    regularity_shift: complex
    regularity_rcond: float
    projective_band: float


def _regularity_witness(a, b, tol):
    # A nonsingular sampled shift proves regularity of the stored pencil up to
    # the declared numerical resolution. Failure is conservative HOLD, not a
    # general Kronecker singular-structure classifier.
    for shift in (0j, 1 + 0j, -1 + 0j, 1j, -1j, 2 + 0j, -2 + 0j, 2j, -2j):
        s = svdvals(a.astype(complex) - shift * b)
        ratio = float(s[-1] / s[0]) if s[0] else 0.0
        if ratio > tol:
            return shift, ratio
    raise UnresolvedPencilError("no resolved regularity witness; singular/unresolved pencil")


def _relative_residual(a, b, alpha, beta, vector, na, nb):
    r = beta * (a @ vector) - alpha * (b @ vector)
    denominator = (abs(beta) * na + abs(alpha) * nb) * np.linalg.norm(vector)
    return float(np.linalg.norm(r) / denominator) if denominator else float(np.linalg.norm(r))


def solve_symmetric_pencil(A, B, *, coordinate_scale=None):
    """QZ on a regular real symmetric pencil, B may be indefinite/singular.

    Separate operator scales preserve homogeneous classification across units.
    Right and left vectors use a unit Euclidean norm in the declared scaled
    coordinates, not B-norm. Exact beta=0 is reported as a QZ infinite pair;
    near-infinite/near-zero/near-real roots are not silently promoted to a
    physical result. No automatic selection of critical buckling load.
    """
    return _solve_pencil(A, B, coordinate_scale=coordinate_scale, admit=_symmetric)


def _solve_pencil(A, B, *, coordinate_scale, admit):
    a, b = _pair(A, B)
    sa, sb = admit(a), admit(b)
    n = len(a)
    s = np.ones(n) if coordinate_scale is None else real_array(coordinate_scale, (n,))
    if np.any(s <= 0):
        raise ValueError("positive coordinate scales required")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        ac = _checked_scaling(a, (s[:, None] * a) * s[None, :])
        bc = _checked_scaling(b, (s[:, None] * b) * s[None, :])
        acs = _checked_scaling(sa, (s[:, None] * sa) * s[None, :])
        bcs = _checked_scaling(sb, (s[:, None] * sb) * s[None, :])
    scale_a, scale_b = _maxabs(acs) or 1.0, _maxabs(bcs) or 1.0
    an = _checked_scaling(ac, ac / scale_a)
    bn = _checked_scaling(bc, bc / scale_b)
    aq = _checked_scaling(acs, acs / scale_a)
    bq = _checked_scaling(bcs, bcs / scale_b)
    tol = 64 * _EPS * n
    shift, rcond = _regularity_witness(an, bn, tol)
    homogeneous, left, right = eig(aq, bq, left=True, right=True, homogeneous_eigvals=True)
    alpha, beta = homogeneous
    pair_scale = np.maximum(abs(alpha), abs(beta))
    if not np.isfinite(homogeneous).all() or np.any(pair_scale == 0):
        raise UnresolvedPencilError("indeterminate homogeneous pair")
    alpha, beta = alpha / pair_scale, beta / pair_scale
    left = left / np.linalg.norm(left, axis=0)
    right = right / np.linalg.norm(right, axis=0)
    left_full = _checked_scaling(left, s[:, None] * left)
    right_full = _checked_scaling(right, s[:, None] * right)
    # Residual checks use the returned vectors and original input coefficients.
    left, right = left_full / s[:, None], right_full / s[:, None]
    na, nb = np.linalg.norm(an, 2), np.linalg.norm(bn, 2)
    values, kinds, lr, rr, coupling = [], [], [], [], []
    for j, (p, q) in enumerate(zip(alpha, beta, strict=True)):
        x, y = right[:, j], left[:, j]
        rr.append(_relative_residual(an, bn, p, q, x, na, nb))
        lr.append(_relative_residual(an.T, bn.T, p.conjugate(), q.conjugate(), y, na, nb))
        # Small coupling is a warning for ill-conditioned/defective pairs.
        # This is not a complete invariant-subspace condition estimate.
        coupling.append(float(np.hypot(abs(y.conj() @ an @ x), abs(y.conj() @ bn @ x))))
        if q == 0:
            values.append(None)
            kinds.append("INFINITE_QZ")
            continue
        if abs(q) <= tol:
            values.append(None)
            kinds.append("UNRESOLVED_NEAR_INFINITY")
            continue
        if p == 0:
            values.append(0j)
            kinds.append("ZERO_QZ")
            continue
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            # Use extended exponent range where available, but return complex128
            # only if both nonzero components remain representable.
            ratio = np.clongdouble(p) / np.clongdouble(q)
            physical = ratio * np.longdouble(scale_a) / np.longdouble(scale_b)
            value = complex(physical)
        if (
            not np.isfinite(value)
            or (physical.real != 0 and value.real == 0)
            or (physical.imag != 0 and value.imag == 0)
            or value == 0
        ):
            values.append(None)
            kinds.append("UNRESOLVED_VALUE_RANGE")
            continue
        values.append(value)
        if abs(p) <= tol:
            kinds.append("UNRESOLVED_NEAR_ZERO")
        elif value.imag:
            kinds.append("FINITE_NEAR_REAL" if abs(ratio.imag) <= tol * abs(ratio) else "COMPLEX")
        else:
            kinds.append("FINITE_POSITIVE" if value.real > 0 else "FINITE_NEGATIVE")
    rr, lr, coupling = np.asarray(rr), np.asarray(lr), np.asarray(coupling)
    if (
        not np.isfinite(rr).all()
        or not np.isfinite(lr).all()
        or not np.isfinite(coupling).all()
        or max(np.max(rr), np.max(lr)) > _RESIDUAL_LIMIT
    ):
        raise UnresolvedPencilError("homogeneous eigenpair residual failed")
    near = []
    for i in range(n):
        for j in range(i + 1, n):
            distance = abs(alpha[i] * beta[j] - alpha[j] * beta[i])
            distance /= np.hypot(abs(alpha[i]), abs(beta[i])) * np.hypot(
                abs(alpha[j]), abs(beta[j])
            )
            if distance <= 1e-8:
                near.append((i, j))
    return PencilResult(
        _frozen(alpha),
        _frozen(beta),
        (scale_a, scale_b),
        _frozen(s),
        tuple(values),
        tuple(kinds),
        _frozen(right_full),
        _frozen(left_full),
        _frozen(rr),
        _frozen(lr),
        _frozen(coupling),
        tuple(bool(v <= tol * (na + nb)) for v in coupling),
        tuple(near),
        shift,
        rcond,
        tol,
    )
