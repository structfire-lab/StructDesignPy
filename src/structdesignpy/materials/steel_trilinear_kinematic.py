"""Ambient uniaxial steel with a yield plateau and linear kinematic hardening after it.

See docs/steel_plateau.md.
"""

import math
from dataclasses import dataclass

import numpy as np

from ..core.element_inputs import exact_real, real_array
from .ambient import MaterialIdentity, MaterialPointState, MaterialTrial

_FIELDS = ("strain", "stress_Pa", "plastic", "backstress_Pa", "accumulated")


@dataclass(frozen=True, slots=True)
class SteelTrilinearKinematic:
    """Hardening starts at hardening_strain under monotonic load, with the slope tangent_Pa."""

    E_Pa: float
    yield_Pa: float
    hardening_strain: float
    tangent_Pa: float

    def __post_init__(self):
        for name in ("E_Pa", "yield_Pa", "hardening_strain", "tangent_Pa"):
            value = exact_real(getattr(self, name), name)
            if not 0 < value < math.inf:
                raise ValueError(f"{name} must be positive and finite")
            object.__setattr__(self, name, value)
        if self.tangent_Pa >= self.E_Pa:
            raise ValueError("tangent_Pa must be smaller than E_Pa")
        if self.hardening_strain < self.yield_Pa / self.E_Pa:
            raise ValueError("hardening cannot start before the yield strain")

    @property
    def identity(self):
        values = (self.E_Pa, self.yield_Pa, self.hardening_strain, self.tangent_Pa)
        return MaterialIdentity(
            "structfem.trilinear_kinematic_uniaxial", "1", ":".join(x.hex() for x in values)
        )

    def initialize(self, point_ids):
        return MaterialPointState(
            self.identity, point_ids, {name: np.zeros(len(point_ids)) for name in _FIELDS}
        )

    def evaluate(self, parent, strain):
        if (
            type(parent) is not MaterialPointState
            or parent.identity != self.identity
            or parent.field_names != _FIELDS
        ):
            raise ValueError("state does not belong to this trilinear law")
        current = real_array(strain, parent.point_ids.shape)
        state, tangent = self._trial([parent.field(name) for name in _FIELDS], current)
        return MaterialTrial(parent, parent.advance(state), state["stress_Pa"], tangent)

    def _trial(self, fields, current):
        previous, _, plastic, back, accumulated = fields
        E, Et = self.E_Pa, self.tangent_Pa
        H = E * Et / (E - Et)
        relative = E * (current - plastic) - back
        over = abs(relative) - self.yield_Pa
        # A zero increment keeps the history and has the elastic stiffness.
        yields = (over > 0) & (current != previous)
        over, sign = np.where(yields, over, 0.0), np.where(relative < 0, -1.0, 1.0)
        # Plastic strain that is left on the plateau, then hardening for the rest.
        left = np.maximum(self.hardening_strain - self.yield_Pa / E - accumulated, 0.0)
        flat = np.minimum(over / E, left)
        hard = np.where(over > E * left, (over - E * left) / (E + H), 0.0)
        step = flat + hard
        plastic = plastic + sign * step
        state = {
            "strain": current,
            "stress_Pa": E * (current - plastic),
            "plastic": plastic,
            "backstress_Pa": back + sign * H * hard,
            "accumulated": accumulated + step,
        }
        return state, np.where(yields, np.where(hard > 0, Et, 0.0), E)
