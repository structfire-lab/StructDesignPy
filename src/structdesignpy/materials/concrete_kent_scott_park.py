"""Ambient uniaxial concrete with a compression envelope and degraded unloading."""

import math
from dataclasses import dataclass, fields

import numpy as np

from ..core.element_inputs import exact_real, real_array
from .ambient import MaterialIdentity, MaterialPointState, MaterialTrial

_FIELDS = ("minimum_strain",)


@dataclass(frozen=True, slots=True)
class ConcreteKentScottPark:
    """Compression-only concrete with zero tensile strength.

    Compressive stresses and strains are negative. Stresses and tangents are
    in Pa, and strains are dimensionless. Each parameter set owns its history.
    """

    peak_Pa: float
    peak_strain: float
    residual_Pa: float
    terminal_strain: float

    def __post_init__(self) -> None:
        for param in fields(self):
            value = exact_real(getattr(self, param.name), param.name)
            object.__setattr__(self, param.name, 0.0 if value == 0.0 else value)
        if not self.peak_Pa < 0.0 or not self.peak_Pa <= self.residual_Pa <= 0.0:
            raise ValueError(
                "negative peak stress and residual stress in [peak, 0] required"
            )
        if not self.terminal_strain < self.peak_strain < 0.0:
            raise ValueError("terminal strain must be below the negative peak strain")
        if not (
            0.0 < self._initial_tangent < math.inf
            and math.isfinite(self._descending_tangent)
            and math.isfinite(self.terminal_strain / self.peak_strain)
        ):
            raise ValueError("concrete envelope parameters exceed the numerical range")

    @property
    def _initial_tangent(self) -> float:
        return 2.0 * (self.peak_Pa / self.peak_strain)

    @property
    def _descending_tangent(self) -> float:
        return (self.residual_Pa - self.peak_Pa) / (
            self.terminal_strain - self.peak_strain
        )

    @property
    def identity(self) -> MaterialIdentity:
        params = ":".join(getattr(self, param.name).hex() for param in fields(self))
        return MaterialIdentity(
            "structfem.kent_scott_park_concrete_uniaxial", "1", params
        )

    def initialize(self, point_ids) -> MaterialPointState:
        return MaterialPointState(
            self.identity, point_ids, {"minimum_strain": np.zeros(len(point_ids))}
        )

    def evaluate(self, parent: MaterialPointState, strain) -> MaterialTrial:
        if (
            type(parent) is not MaterialPointState
            or parent.identity != self.identity
            or parent.field_names != _FIELDS
        ):
            raise ValueError("state does not belong to this concrete law")
        current = real_array(strain, parent.point_ids.shape)
        previous = parent.field("minimum_strain")
        if np.any(previous > 0.0):
            raise ValueError("minimum concrete strain must be nonpositive")
        minimum = np.minimum(previous, current)
        with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
            stress, tangent = self._compression_response(minimum, current)
        trial = parent.advance({"minimum_strain": minimum})
        return MaterialTrial(parent, trial, stress, tangent)

    def _compression_response(self, minimum, current):
        stress, tangent = self._envelope(minimum)
        returning = current > minimum
        compression = returning & (current < 0.0)
        open_gap = returning & ~compression
        stress[open_gap] = 0.0
        tangent[open_gap] = 0.0
        if np.any(compression):
            stress[compression], tangent[compression] = self._return(
                minimum[compression], current[compression], stress[compression]
            )
        return stress, tangent

    def _envelope(self, minimum):
        # Kent and Park (1971), Fig. 3 and Scott et al. (1982), Eqs. (1)-(2).
        # SDPy takes signed peak and residual endpoints directly and differentiates each branch.
        stress = np.full(minimum.shape, self.residual_Pa)
        tangent = np.zeros_like(minimum)
        rising = minimum > self.peak_strain
        falling = ~rising & (minimum > self.terminal_strain)
        ratio = minimum[rising] / self.peak_strain
        stress[rising] = self.peak_Pa * ratio * (2.0 - ratio)
        tangent[rising] = self._initial_tangent * (1.0 - ratio)
        stress[falling] = self.peak_Pa + self._descending_tangent * (
            minimum[falling] - self.peak_strain
        )
        tangent[falling] = self._descending_tangent
        return stress, tangent

    def _return(self, minimum, current, stress_at_minimum):
        # Karsan and Jirsa (1969) quadratic and the high-strain linear extension
        # as reported by Taucer et al. (1991), Eqs. (3.19)-(3.20) and Fig. 3.5.
        # The terminal-strain cap is an SDPy implementation convention.
        ratio = np.maximum(minimum, self.terminal_strain) / self.peak_strain
        low_ratio = np.minimum(ratio, 2.0)
        plastic_ratio = np.where(
            ratio < 2.0,
            low_ratio * (0.145 * low_ratio + 0.13),
            0.707 * (ratio - 2.0) + 0.834,
        )
        # SDPy caps the return slope at the virgin modulus and clips tensile stress to zero.
        offset = plastic_ratio * self.peak_strain
        gap = minimum - offset
        initial = self._initial_tangent
        modulus = np.full_like(minimum, initial)
        elastic_recovery = stress_at_minimum / initial
        use_secant = (gap < 0.0) & (elastic_recovery > gap)
        np.divide(stress_at_minimum, gap, out=modulus, where=use_secant)
        opening = np.where(use_secant, offset, minimum - elastic_recovery)
        active = (current < opening) & (modulus > 0.0)
        stress = modulus * np.minimum(current - opening, 0.0)
        return stress, np.where(active, modulus, 0.0)
