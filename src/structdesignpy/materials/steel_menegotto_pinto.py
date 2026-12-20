"""Rate-independent ambient Menegotto–Pinto steel with directional hardening."""

import math
from dataclasses import dataclass, fields

import numpy as np

from ..core.element_inputs import exact_real, real_array
from .ambient import MaterialIdentity, MaterialPointState, MaterialTrial

_FIELDS = (
    "direction",
    "strain",
    "stress_Pa",
    "minimum_strain",
    "maximum_strain",
    "reversal_strain",
    "reversal_stress_Pa",
    "intersection_strain",
    "branch_extreme_strain",
)


@dataclass(frozen=True, slots=True)
class SteelMenegottoPinto:
    """Ambient uniaxial steel with a smooth transition and zero initial stress.

    Stress and elastic modulus are in Pa. Strain, transition parameters,
    hardening ratio and isotropic hardening parameters are dimensionless.
    """

    E_Pa: float
    yield_Pa: float
    hardening_ratio: float
    radius: float = 20.0
    radius_c1: float = 0.925
    radius_c2: float = 0.15
    compression_gain: float = 0.0
    compression_scale: float = 1.0
    tension_gain: float = 0.0
    tension_scale: float = 1.0
    initial_stress_Pa: float = 0.0

    def __post_init__(self) -> None:
        for param in fields(self):
            value = exact_real(getattr(self, param.name), param.name)
            object.__setattr__(self, param.name, 0.0 if value == 0.0 else value)
        if self.initial_stress_Pa != 0.0:
            raise ValueError("Menegotto–Pinto supports zero initial stress only")
        if self.E_Pa <= 0.0 or self.yield_Pa <= 0.0:
            raise ValueError("positive elastic modulus and yield stress required")
        if not 0.0 <= self.hardening_ratio < 1.0:
            raise ValueError("hardening ratio must be in [0, 1)")
        if (
            self.radius <= 0.0
            or not 0.0 <= self.radius_c1 < 1.0
            or self.radius_c2 <= 0.0
            or self.radius * (1.0 - self.radius_c1) == 0.0
        ):
            raise ValueError(
                "positive transition radii and radius_c1 in [0, 1) required"
            )
        for gain, scale in (
            (self.compression_gain, self.compression_scale),
            (self.tension_gain, self.tension_scale),
        ):
            if gain < 0.0 or scale <= 0.0:
                raise ValueError(
                    "isotropic hardening requires nonnegative gains and positive scales"
                )
        yield_strain = self.yield_Pa / self.E_Pa
        if not 0.0 < yield_strain or not math.isfinite(2.0 * yield_strain):
            raise ValueError("yield strain and its range must be representable")
        for scale in (self.compression_scale, self.tension_scale):
            strain_range = (2.0 * yield_strain) * scale
            if not 0.0 < strain_range or not math.isfinite(strain_range):
                raise ValueError(
                    "isotropic hardening strain scale must be representable"
                )

    @property
    def identity(self) -> MaterialIdentity:
        params = ":".join(getattr(self, param.name).hex() for param in fields(self))
        return MaterialIdentity("structfem.menegotto_pinto_uniaxial", "1", params)

    def initialize(self, point_ids) -> MaterialPointState:
        state = {name: np.zeros(len(point_ids)) for name in _FIELDS}
        yield_strain = self.yield_Pa / self.E_Pa
        state["minimum_strain"][:] = -yield_strain
        state["maximum_strain"][:] = yield_strain
        return MaterialPointState(self.identity, point_ids, state)

    def evaluate(self, parent: MaterialPointState, strain) -> MaterialTrial:
        if (
            type(parent) is not MaterialPointState
            or parent.identity != self.identity
            or parent.field_names != _FIELDS
        ):
            raise ValueError("state does not belong to this Menegotto–Pinto law")
        current = real_array(strain, parent.point_ids.shape)
        try:
            with np.errstate(
                over="raise", divide="raise", invalid="raise", under="ignore"
            ):
                state, tangent = self._trial(parent, current)
        except FloatingPointError as exc:
            raise ValueError(
                "Menegotto–Pinto response exceeds the numerical range"
            ) from exc
        return MaterialTrial(parent, parent.advance(state), state["stress_Pa"], tangent)

    def _trial(self, parent, current):
        old, previous, old_stress, lower, upper, er, sr, e0, extreme = (
            parent.field(field) for field in _FIELDS
        )
        same = current == previous
        direction = np.where(same, old, np.where(current > previous, 1.0, -1.0))
        virgin = old == 0.0
        reversed_ = ~virgin & ~same & (old != direction)
        yield_strain = self.yield_Pa / self.E_Pa
        lower = np.where(reversed_ & (old < 0.0), np.minimum(lower, previous), lower)
        upper = np.where(reversed_ & (old > 0.0), np.maximum(upper, previous), upper)
        er = np.where(reversed_, previous, er)
        sr = np.where(reversed_, old_stress, sr)
        e0 = np.where(virgin, direction * yield_strain, e0)
        # Directional isotropic shifts: Georgantzia et al. (2024), Eqs. (7)-(8), Fig. 12.
        if np.any(reversed_):
            negative = direction[reversed_] < 0.0
            gain = np.where(negative, self.compression_gain, self.tension_gain)
            scale = np.where(negative, self.compression_scale, self.tension_scale)
            hardening = np.ones_like(gain)
            active = gain != 0.0
            span = upper[reversed_][active] - lower[reversed_][active]
            hardening[active] += (
                gain[active] * (span / ((2 * yield_strain) * scale[active])) ** 0.8
            )
            # SDPy derives the intersection by equating the elastic and shifted bE lines.
            e0[reversed_] = direction[reversed_] * yield_strain * hardening + (
                er[reversed_] - sr[reversed_] / self.E_Pa
            ) / (1.0 - self.hardening_ratio)
        # Reversal extrema and radius: Georgantzia et al. (2024), Eqs. (5)-(6), Figs. 10-11.
        extreme = np.where(
            virgin | reversed_, np.where(direction > 0.0, upper, lower), extreme
        )
        distance = np.abs(extreme - e0) / yield_strain
        radius = self.radius * (
            1.0 - self.radius_c1 * distance / (self.radius_c2 + distance)
        )
        # Normalized stress: Menegotto and Pinto (1973), Fig. 2 and Georgantzia et al. (2024),
        # Eqs. (2)-(4). SDPy evaluates it in log space and differentiates it at fixed history.
        delta = current - er
        span = np.where(direction == 0.0, 1.0, e0 - er)
        log_delta = np.log(
            np.abs(delta), out=np.full_like(delta, -np.inf), where=delta != 0.0
        )
        log_ratio = log_delta - np.log(np.abs(span))
        with np.errstate(over="ignore"):
            transition = (
                np.maximum(log_ratio, 0.0)
                + np.log1p(np.exp(-radius * np.abs(log_ratio))) / radius
            )
            smooth = np.exp(-transition)
            smooth_tangent = smooth * np.exp(-radius * transition)
        elastic_fraction = 1.0 - self.hardening_ratio
        stress = (
            sr
            + (self.E_Pa * (self.hardening_ratio + elastic_fraction * smooth)) * delta
        )
        stress = np.where(same, old_stress, stress)
        tangent = self.E_Pa * (self.hardening_ratio + elastic_fraction * smooth_tangent)
        values = (direction, current, stress, lower, upper, er, sr, e0, extreme)
        return dict(zip(_FIELDS, values, strict=True)), tangent
