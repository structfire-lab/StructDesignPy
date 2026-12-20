"""Single-direction classical response spectrum; first-party Research02/04 lineage."""

from dataclasses import dataclass

import numpy as np

from structdesignpy.assembly import CSRMatrix
from structdesignpy.core.element_inputs import real_array

from .modal import modal_participation, modal_spectrum

G0_M_S2 = 9.80665


def _source_array(value):
    raw = np.asarray(value)
    if raw.dtype.kind == "f" and raw.dtype.itemsize > 8:
        raise ValueError("spectrum inputs must be representable without float64 narrowing")
    if raw.dtype.kind in "iu" and any(int(float(v)) != int(v) for v in raw.flat):
        raise ValueError("spectrum integer input loses precision in float64")
    return raw


def _vector(value):
    if np.ndim(value) != 1 or not len(value):
        raise ValueError("nonempty vector required")
    return real_array(_source_array(value), np.shape(value))


def _scalar(value):
    return float(real_array(_source_array(value), ()))


@dataclass(frozen=True, eq=False)
class SpectrumCurve:
    """Native increasing period/frequency knots and native linear interpolation."""

    knots: np.ndarray
    ordinates: np.ndarray
    axis: str
    kind: str
    unit: str
    damping: float
    source_id: str
    interpolation: str = "linear_native"

    def __post_init__(self):
        x, y = _vector(self.knots), _vector(self.ordinates)
        z = _scalar(self.damping)
        units = {"Sd": ("m",), "PSV": ("m/s",), "PSA": ("m/s2", "g"), "ABS": ("m/s2", "g")}
        if (
            self.axis not in ("period_s", "frequency_Hz")
            or self.kind not in units
            or self.unit not in units[self.kind]
            or len(x) < 2
            or x.shape != y.shape
            or np.any(x <= 0)
            or np.any(np.diff(x) <= 0)
            or np.any(y < 0)
            or not 0 < z < 1
            or self.interpolation != "linear_native"
            or not isinstance(self.source_id, str)
            or not self.source_id.strip()
        ):
            raise ValueError("invalid spectrum contract")
        object.__setattr__(self, "knots", x)
        object.__setattr__(self, "ordinates", y)
        object.__setattr__(self, "damping", z)

    def sample(self, periods_s, *, damping, kind):
        """Interpolate source ordinate before conversion; ABS is not pseudo acceleration."""
        t = _vector(periods_s)
        if np.any(t <= 0) or _scalar(damping) != self.damping:
            raise ValueError("positive periods and exact damping match required")
        x = t if self.axis == "period_s" else 1 / t
        if np.any(x < self.knots[0]) or np.any(x > self.knots[-1]):
            raise ValueError("spectrum extrapolation prohibited")
        y = np.interp(x, self.knots, self.ordinates)
        if self.unit == "g":
            y *= G0_M_S2
        if "ABS" in (self.kind, kind):
            if self.kind != kind:
                raise ValueError("actual absolute acceleration is not convertible")
            return _vector(y)
        powers = {"Sd": 0, "PSV": 1, "PSA": 2}
        if kind not in powers:
            raise ValueError("unknown ordinate definition")
        return _vector(y * (2 * np.pi / t) ** (powers[kind] - powers[self.kind]))


def cqc_correlation(omega_rad_s, damping):
    """Unequal damping CQC, Research02 rho_formula; stable ratio <= 1."""
    w, z = _vector(omega_rad_s), _vector(damping)
    if w.shape != z.shape or np.any(w <= 0) or np.any(z <= 0) or np.any(z >= 1):
        raise ValueError("positive frequencies and underdamped modes required")
    rho = np.eye(len(w))
    for i in range(len(w)):
        for j in range(i):
            a, b = (i, j) if w[i] >= w[j] else (j, i)
            r, u, v = w[b] / w[a], z[a], z[b]
            rho[i, j] = rho[j, i] = (
                8
                * np.sqrt(u * v)
                * (u + r * v)
                * r**1.5
                / ((1 - r * r) ** 2 + 4 * u * v * r * (1 + r * r) + 4 * (u * u + v * v) * r * r)
            )
    if not np.isfinite(rho).all() or np.linalg.eigvalsh(rho)[0] < -1e-12:
        raise ArithmeticError("unresolved CQC correlation")
    return real_array(rho, rho.shape)


def combine_signed(group_outputs, omega_rad_s, damping, *, rule):
    """Combine signed contributions of distinct groups; return nonnegative peak estimates."""
    w, z = _vector(omega_rad_s), _vector(damping)
    y = real_array(group_outputs, np.shape(group_outputs))
    if y.ndim != 2 or y.shape[1] != len(w) or z.shape != w.shape:
        raise ValueError("output rows by group required")
    if np.any(w <= 0) or np.any(z <= 0) or np.any(z >= 1):
        raise ValueError("oscillatory underdamped groups required")
    if rule == "SRSS":
        rho = np.eye(len(w))
    elif rule == "CQC":
        rho = cqc_correlation(w, z)
    else:
        raise ValueError("explicit SRSS or CQC required")
    scale = np.max(abs(y), axis=1)
    ys = y / np.where(scale > 0, scale, 1)[:, None]
    squared = np.einsum("ij,jk,ik->i", ys, rho, ys)
    bound = np.sum(abs(ys), axis=1) ** 2
    if np.any(squared < -1e-12 * bound):
        raise ArithmeticError("negative combined variance")
    return real_array(scale * np.sqrt(np.maximum(squared, 0)), scale.shape)


@dataclass(frozen=True, eq=False)
class SpectrumResponse:
    modal_signed: np.ndarray
    group_signed: np.ndarray
    groups: tuple
    group_omega_rad_s: np.ndarray
    group_damping: np.ndarray
    peak: np.ndarray
    effective_mass: np.ndarray
    group_effective_mass: np.ndarray
    source_ids: tuple
    rule: str


def response_spectrum(
    stiffness, mass, influence, output_rows, curves, damping, *, rule, retained_count=None
):
    """Combine signed relative-response outputs for one base acceleration direction.

    Stiffness/mass use a common ordered reduced basis. Each output row maps
    relative displacement to a caller-declared output unit; modal and grouped
    signed values and peak estimates retain that unit. The caller supplies
    the reduced influence and classical damping for every eigenmode.

    Rows can encode elastic forces. No absolute acceleration, support reaction or
    directional combination is inferred. Damping is caller-declared classical modal damping.
    """
    k = stiffness if type(stiffness) is CSRMatrix else _source_array(stiffness)
    m = mass if type(mass) is CSRMatrix else _source_array(mass)
    spec = modal_spectrum(k, m)
    n = len(spec.omega_rad_s)
    r = _vector(influence)
    z = _vector(damping)
    if len(r) != n or len(z) != n or np.any(z <= 0) or np.any(z >= 1):
        raise ValueError("one reduced influence and damping per mode required")
    rows = real_array(_source_array(output_rows), np.shape(output_rows))
    if rows.ndim != 2 or rows.shape[1] != n or not len(rows):
        raise ValueError("explicit output rows in reduced coordinates required")
    j = n if retained_count is None else retained_count
    if type(j) is not int or not 1 <= j <= n:
        raise ValueError("invalid retained count")
    values = spec.eigen.eigenvalues
    if any(g[0] < j <= g[-1] for g in spec.eigen.near_groups) or (
        j < n and values[j] - values[j - 1] <= 1e-8 * np.max(abs(values))
    ):
        raise ValueError("truncation splits near eigenspace")
    if any(k != "POSITIVE" for k in spec.eigen.kinds):
        raise ValueError("nonoscillatory pencil; spectrum treatment not assigned")
    part = modal_participation(spec, m, np.eye(n), r[:, None], labels=("direction",))
    by_damping = {}
    for curve in curves:
        if type(curve) is not SpectrumCurve or curve.damping in by_damping:
            raise ValueError("one curve per exact damping value required")
        by_damping[curve.damping] = curve
    groups = tuple(g for g in spec.eigen.numerical_groups if g[-1] < j)
    modal = np.zeros((len(rows), j))
    grouped, frequencies, dampings, sources = [], [], [], []
    for g in groups:
        ids = list(g)
        zg = z[ids[0]]
        if np.any(z[ids] != zg) or zg not in by_damping:
            raise ValueError("repeated eigenspace needs common known damping")
        # One representative for a numerically repeated eigenspace, not a near cluster.
        w = np.sqrt(np.mean(spec.eigen.eigenvalues[ids]))
        curve = by_damping[zg]
        sd = curve.sample([2 * np.pi / w], damping=zg, kind="Sd")[0]
        modal[:, ids] = -(rows @ spec.eigen.vectors[:, ids]) * (part.gamma[ids, 0] * sd)
        grouped.append(modal[:, ids].sum(axis=1))
        frequencies.append(w)
        dampings.append(zg)
        sources.append(curve.source_id)
    y = np.stack(grouped, axis=1)
    peak = combine_signed(y, frequencies, dampings, rule=rule)
    return SpectrumResponse(
        real_array(modal, modal.shape),
        real_array(y, y.shape),
        groups,
        _vector(frequencies),
        _vector(dampings),
        peak,
        _vector(part.effective_mass[:j, 0]),
        _vector([part.effective_mass[list(g), 0].sum() for g in groups]),
        tuple(sources),
        rule,
    )
