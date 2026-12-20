"""Portable compensated sparse residual research, not a replacement sparse solver.

No longdouble or Fraction dependence in the evaluation/refinement path. Exact
rational arithmetic stays in the small independent test oracle. Reuses a caller's
already admitted LU factors; no factorization, pivot relaxation, or regularization.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix, isspmatrix_csr

from ..assembly import CSRMatrix
from .eigenproblem import _frozen
from .sparse_equilibrium import _scipy_csr

_SPLIT = 134217729.0  # 2**27 + 1, binary64 Dekker split.
_EPS = np.finfo(np.float64).eps


def _real(value):
    a = np.asarray(value)
    if a.dtype.kind not in 'iuf' or not np.isfinite(a).all():
        raise ValueError('finite real binary64 input required')
    if a.dtype.kind == "f" and a.dtype.itemsize > 8:
        raise ValueError("extended precision must not be silently narrowed")
    if a.dtype.kind in "iu" and any(int(float(v)) != int(v) for v in a.flat):
        raise ValueError("integer input loses precision in binary64")
    a = np.asarray(a, dtype=np.float64)
    nz = abs(a[a != 0])
    # Restrict actual operands, not the solution's interpretation or tolerance.
    # This gives room for exact two-product low terms and safe cancellation.
    if not np.isfinite(a).all() or (len(nz) and (nz.min() < 2.0**-400 or nz.max() > 2.0**400)):
        raise ArithmeticError('outside portable residual research exponent envelope')
    return a


def _split(x):
    z = _SPLIT * x
    hi = z - (z - x)
    return hi, x - hi


def _two_product(a, b):
    if not a or not b:
        return 0.0, 0.0
    x, ex = math.frexp(a)
    y, ey = math.frexp(b)
    hi = x * y
    xh, xl = _split(x)
    yh, yl = _split(y)
    lo = ((xh * yh - hi) + xh * yl + xl * yh) + xl * yl
    return math.ldexp(hi, ex + ey), math.ldexp(lo, ex + ey)


def _csr(A):
    if type(A) is CSRMatrix or isspmatrix_csr(A):
        # Check the actual copied offsets and indices. A SciPy CSR can have
        # cached canonical metadata that predates mutation of its buffers.
        try:
            offsets = A.indptr.copy()
            indices = A.indices.copy()
            data = _real(A.data).copy()
            if np.any(offsets < 0) or np.any(offsets > len(data)):
                raise ValueError("CSR offset outside stored entries")
            owned = CSRMatrix(data, indices, offsets, A.shape)
        except ValueError as exc:
            raise ValueError("invalid canonical CSR snapshot") from exc
        a = _scipy_csr(owned).copy()
    else:
        values = _real(A)
        if values.ndim != 2:
            raise ValueError("nonempty square system required")
        a = csr_matrix(values)
    if a.shape[0] != a.shape[1] or a.shape[0] == 0:
        raise ValueError('nonempty square system required')
    return a


@dataclass(frozen=True, slots=True, eq=False)
class ResidualEvidence:
    residual: np.ndarray
    component_scale: np.ndarray
    componentwise: np.ndarray
    componentwise_upper: np.ndarray
    normwise: float


def portable_residual(A, rhs, x):
    """Compensate rounded products and sum with math.fsum in each CSR row.

    Assumes IEEE binary64 round-to-nearest. fsum is accurately rounded on
    supported CPython platforms but can double-round; not an exact certificate.
    No absolute floor, no replacement of a componentwise failure by normwise.
    """
    a, b, v = _csr(A), _real(rhs), _real(x)
    n = a.shape[0]
    if b.shape != (n,) or v.shape != (n,):
        raise ValueError('matching vectors required')
    residual, den, row_norm = [], [], []
    for i in range(n):
        start, end = a.indptr[i : i + 2]
        terms, magnitude = [float(b[i])], [abs(float(b[i]))]
        row_norm.append(math.fsum(abs(float(z)) for z in a.data[start:end]))
        for av, j in zip(a.data[start:end], a.indices[start:end], strict=True):
            hi, lo = _two_product(float(av), float(v[j]))
            terms.extend((-hi, -lo))
            sign = 1.0 if hi >= 0 else -1.0
            magnitude.extend((sign * hi, sign * lo))
        residual.append(math.fsum(terms))
        den.append(math.fsum(magnitude))
    r, d = np.array(residual), np.array(den)
    ratio = np.divide(abs(r), d, out=np.zeros_like(r), where=d != 0)
    ratio[(d == 0) & (r != 0)] = np.inf
    if not np.isfinite(r).all() or not np.isfinite(d).all() or np.any(d < 0):
        raise ArithmeticError('nonfinite/invalid portable residual')
    # No silent loss of a nonzero relative component by underflow.
    if np.any((r != 0) & (ratio == 0)):
        raise ArithmeticError('componentwise ratio underflow')
    # Four outward ULPs provide a conservative near-threshold margin for
    # binary64 fsum/product/quotient rounding. This is a research policy,
    # not a proven bound for every platform. Never enlarge the old floor.
    upper = ratio.copy()
    for _ in range(4):
        upper = np.where(upper != 0, np.nextafter(upper, np.inf), upper)
    norm_den = math.fsum((max(row_norm) * float(max(abs(v))), float(max(abs(b)))))
    normwise = float(max(abs(r)) / norm_den) if norm_den else 0.0
    return ResidualEvidence(_frozen(r), _frozen(d), _frozen(ratio), _frozen(upper), normwise)


@dataclass(frozen=True, slots=True, eq=False)
class RefinementAttempt:
    scaled_x: np.ndarray
    original_x: np.ndarray
    scaled: ResidualEvidence
    original: ResidualEvidence
    old_guard_pass: bool
    research_gate_pass: bool


def bounded_refinement(
    A, b, scaled_A, scaled_b, col_scale, initial, pivots, correction_solve, *, max_refinements=4
):
    """Trace a bounded correction using already computed existing LU factors.

    This routine is intentionally diagnostic. Factor identity and coordinate
    ordering remain the caller's responsibility; no independent rank theorem
    follows from pivots. Compare both stored systems, reject non-improving
    candidates, and keep the old guard with its unmodified 64 eps n floor.
    """
    a, s = _csr(A), _csr(scaled_A)
    n = a.shape[0]
    rhs, f, col, x, pivot = (_real(v).copy() for v in (b, scaled_b, col_scale, initial, pivots))
    if s.shape != a.shape or any(z.shape != (n,) for z in (rhs, f, col, x, pivot)):
        raise ValueError('ordered matching factor data required')
    if np.any(col <= 0) or type(max_refinements) is not int or not 0 <= max_refinements <= 8:
        raise ValueError('positive scales and bounded iteration count required')
    floor = 64 * _EPS * n
    if np.any(abs(pivot) <= floor):
        raise ArithmeticError('existing unresolved pivot guard')
    if np.any(np.diff(s.indptr) == 0) or np.any(np.diff(s.tocsc().indptr) == 0):
        raise ArithmeticError('empty scaled row/column')

    def observe(y):
        original_x = _real(y / col)
        se, oe = portable_residual(s, f, y), portable_residual(a, rhs, original_x)
        balance = abs(s @ y - f)
        component = abs(s) @ abs(y) + abs(f)
        old = bool(
            np.isfinite(balance).all()
            and np.isfinite(component).all()
            and np.isfinite(original_x).all()
            and not (balance > floor * component).any()
        )
        good = bool(
            old and max(se.componentwise_upper.max(), oe.componentwise_upper.max()) <= floor
        )
        return RefinementAttempt(_frozen(y), _frozen(original_x), se, oe, old, good)

    def score(item):
        return max(item.scaled.componentwise.max(), item.original.componentwise.max())

    best = observe(x)
    records = [best]
    stop = 'ALREADY_PASSES' if best.research_gate_pass else 'LIMIT'
    if not best.research_gate_pass:
        for _ in range(max_refinements):
            try:
                correction = _real(correction_solve(best.scaled.residual.copy()))
                if correction.shape != (n,):
                    raise ValueError("invalid correction shape")
                trial = _real(best.scaled_x + correction)
                item = observe(trial)
            except (ArithmeticError, ValueError) as exc:
                stop = f"CORRECTION_REJECTED: {exc}"
                break
            records.append(item)
            if np.array_equal(trial, best.scaled_x):
                stop = 'STAGNANT'
                break
            if score(item) >= score(best):
                stop = 'NO_STRICT_IMPROVEMENT'
                break
            best = item
            if best.research_gate_pass:
                stop = 'RESEARCH_GATE_PASS'
                break
    return tuple(records), best, stop
