"""D1 elastic bowing kernel, including the existing basic station diagnostics."""

from dataclasses import dataclass
from numbers import Real

import numpy as np
from numpy.polynomial import Polynomial
from numpy.polynomial.legendre import Legendre, leggauss

from .corotational3d import _skew, basic_kinematics
from .frame3d import ReferenceFrame3D


def _basis(count):
    x = Polynomial([0.0, 1.0])
    # Chord-relative displacement / L; bubbles leave both endpoint slopes unchanged.
    basis = [x * (1 - x) ** 2, -x * x * (1 - x)]
    for j in range(count):
        basis.append(x * x * (1 - x) ** 2 * Legendre.basis(j).convert(kind=Polynomial)(2 * x - 1))
    return basis


def _matrices(count):
    basis = _basis(count)
    t, w = leggauss(12)
    t, w = (t + 1) / 2, w / 2
    a = np.column_stack([p.deriv()(t) for p in basis])
    b = np.column_stack([p.deriv(2)(t) for p in basis])
    return a.T @ (w[:, None] * a), b.T @ (w[:, None] * b)


def _basic_vector(basic):
    """Copy inferred real numeric shape (7,) to finite native float64."""
    try:
        raw = np.asarray(basic)
        if raw.shape != (7,) or raw.dtype.kind not in 'iuf':
            raise ValueError('finite real basic vector required')
        # A finite extended-precision value need not be representable as float64.
        with np.errstate(over='ignore', invalid='ignore'):
            vector = raw.astype(np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('finite real basic vector required') from exc
    if not np.isfinite(vector).all():
        raise ValueError('finite real basic vector required')
    return vector


@dataclass(frozen=True)
class BowingFieldDiagnostics:
    """Numerical extrema in the reference chord coordinate t=S/L, not failure limits.

    Slopes, strains and axial displacement gradients are dimensionless. Curvature
    is the adopted small-slope curvature magnitude, not exact spatial curvature.
    """

    peak_plane_slopes: tuple[float, float]
    peak_combined_slope: float
    peak_slope_location: float
    peak_combined_curvature_1_m: float
    chord_axial_strain: float
    centerline_axial_strain: float
    min_axial_displacement_gradient: float
    max_axial_displacement_gradient: float


def _norm_extrema(polynomials):
    # Evaluate the norm itself at stationary candidates to avoid cancellation
    # from evaluating the expanded squared-norm polynomial near its zeros.
    squared = sum((p * p for p in polynomials), Polynomial([0.0]))
    roots = squared.deriv().roots()
    locations = sorted(
        {
            0.0,
            1.0,
            *(
                float(np.clip(r.real, 0.0, 1.0))
                for r in roots
                if abs(r.imag) <= 1e-8 and -1e-10 <= r.real <= 1.0 + 1e-10
            ),
        }
    )
    norms = np.linalg.norm([p(locations) for p in polynomials], axis=0)
    if not np.isfinite(norms).all():
        raise ValueError('nonfinite field diagnostics')
    peak = int(np.argmax(norms))
    return float(norms.min()), float(norms[peak]), locations[peak]


def _field_diagnostics(length_m, z, bubbles, extension_m):
    # Independent derivation: docs/BOWING_FIELD_DIAGNOSTICS.md, Field reconstruction.
    # The same basis is used by G/K; no extra local P-delta term is introduced.
    basis = _basis(bubbles)
    planes = ([2, 5, *range(7, 7 + bubbles)], [3, 6, *range(7 + bubbles, len(z))])
    slopes = [
        sum((z[i] * p.deriv() for i, p in zip(ids, basis, strict=True)), Polynomial([0.0]))
        for ids in planes
    ]
    minimum, maximum, location = _norm_extrema(slopes)
    plane_peaks = tuple(_norm_extrema([p])[1] for p in slopes)
    curvature = _norm_extrema([p.deriv() / length_m for p in slopes])[1]
    # Uniform mechanical strain follows the existing constant-EA stationarity.
    # The reconstructed axial gradient is distinct from that centerline strain.
    strain = extension_m / length_m
    return BowingFieldDiagnostics(
        plane_peaks,
        maximum,
        location,
        curvature,
        float(z[0] / length_m),
        float(strain),
        float(strain - 0.5 * maximum**2),
        float(strain - 0.5 * minimum**2),
    )


@dataclass(frozen=True)
class ElasticBowingResponse:
    energy_J: float
    extension_m: float
    axial_force_N: float
    basic_force: np.ndarray
    basic_tangent: np.ndarray
    internal_modes: np.ndarray
    internal_residual: float
    field_diagnostics: BowingFieldDiagnostics | None = None


class ElasticBowing3D:
    """Constant rigidities; tension-positive axial force; 0 to 3 bubbles per plane."""

    def __init__(self, length_m, EA_N, EIy_Nm2, EIz_Nm2, GJ_Nm2, bubbles=3):
        vals = (length_m, EA_N, EIy_Nm2, EIz_Nm2, GJ_Nm2)
        if any(
            isinstance(v, (bool, np.bool_))
            or not isinstance(v, Real)
            or not np.isfinite(v)
            or v <= 0
            for v in vals
        ):
            raise ValueError('positive finite rigidities and length required')
        if type(bubbles) is not int or not 0 <= bubbles <= 3:
            raise ValueError('0 to 3 internal modes per bending plane')
        self.L, self.EA, iy, iz, gj = map(float, vals)
        self.bubbles = bubbles
        n = 7 + 2 * bubbles
        g, h = _matrices(bubbles)
        self.G = np.zeros((n, n))
        self.K = np.zeros((n, n))
        for ids, ei in (([2, 5, *range(7, 7 + bubbles)], iy), ([3, 6, *range(7 + bubbles, n)], iz)):
            self.G[np.ix_(ids, ids)] = self.L * g
            self.K[np.ix_(ids, ids)] = ei / self.L * h
        self.K[np.ix_([1, 4], [1, 4])] = gj / self.L * np.array([[1.0, -1.0], [-1.0, 1.0]])
        self.G.setflags(write=False)
        self.K.setflags(write=False)

    def _full(self, z):
        # Independently derived von Karman-type chord strain. No additive P stiffness:
        # axial work produces N*G exactly once when the energy is differentiated.
        e = z[0] + 0.5 * z @ self.G @ z
        de = self.G @ z
        de[0] += 1.0
        n = self.EA / self.L * e
        return (
            0.5 * n * e + 0.5 * z @ self.K @ z,
            e,
            n,
            n * de + self.K @ z,
            self.EA / self.L * np.outer(de, de) + n * self.G + self.K,
        )

    def evaluate(self, basic):
        """Evaluate the finite real basic vector (axial m, rotations rad).

        Reject unsupported inferred dtypes and existing research-scope violations
        with ValueError. Field diagnostics do not impose new admission limits.
        """
        d = _basic_vector(basic)
        if abs(d[0] / self.L) > 0.01 or np.max(np.abs(d[[2, 3, 5, 6]])) > 0.2:
            raise ValueError('outside small-local-strain/slope research scope')
        z = np.r_[d, np.zeros(2 * self.bubbles)]
        # Internal residual has units Nm; use bending stiffness scale, not EA.
        scale = max(1.0, np.linalg.norm(self.K, ord=np.inf))
        for _ in range(50):
            energy, extension, axial, f, k = self._full(z)
            a = k[7:, 7:]
            residual = np.linalg.norm(f[7:]) / scale
            if self.bubbles:
                if np.linalg.eigvalsh(a)[0] <= 1e-12 * max(1.0, np.linalg.norm(a, 2)):
                    raise ValueError('nonpositive or singular internal tangent')
            if residual <= 1e-12:
                break
            step = np.linalg.solve(a, -f[7:])
            for j in range(20):
                candidate = z.copy()
                candidate[7:] += 2.0 ** (-j) * step
                if np.linalg.norm(self._full(candidate)[3][7:]) < np.linalg.norm(f[7:]):
                    z = candidate
                    break
            else:
                raise ValueError('internal line search failed')
        else:
            raise ValueError('internal iteration limit')
        tangent = k[:7, :7].copy()
        if self.bubbles:
            tangent -= k[:7, 7:] @ np.linalg.solve(a, k[7:, :7])
        arrays = [
            np.frombuffer(np.ascontiguousarray(v).tobytes(), dtype=float).reshape(v.shape)
            for v in (f[:7], tangent, z[7:])
        ]
        if (
            not all(np.isfinite(v).all() for v in arrays)
            or not np.isfinite([energy, extension, axial, residual]).all()
        ):
            raise ValueError('nonfinite result')
        diagnostics = _field_diagnostics(self.L, z, self.bubbles, extension)
        return ElasticBowingResponse(
            float(energy), float(extension), float(axial), *arrays, float(residual), diagnostics
        )

    def spatial(self, frame, pose_i, pose_j):
        if type(frame) is not ReferenceFrame3D or frame.length_m != self.L:
            raise ValueError('matching reference frame required')
        d, b, h = basic_kinematics(frame, pose_i, pose_j)
        r = self.evaluate(d)
        f = b.T @ r.basic_force
        k = b.T @ r.basic_tangent @ b + np.einsum('a,aij->ij', r.basic_force, h)
        # Existing left-spatial rotation derivative convention, not a second P-delta term.
        for s in (slice(3, 6), slice(9, 12)):
            k[s, s] -= 0.5 * _skew(f[s])
        return r, f, k
