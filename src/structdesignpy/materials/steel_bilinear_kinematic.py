"""Small-strain, rate-independent ambient uniaxial plasticity."""

import math
from dataclasses import dataclass

import numpy as np

from ..core.element_inputs import exact_real, real_array
from .ambient import MaterialIdentity, MaterialPointState, MaterialTrial


def kinematic_return(deformation, plastic, accumulated, E, yield_force, H):
    """Existing signed bilinear joint return map, used for force or stress."""
    force = E * (deformation - plastic)
    relative = force - H * plastic
    if abs(relative) <= yield_force:
        return force, E, plastic, accumulated, 0
    # Local 1D consistency solution for linear kinematic hardening.
    # Solve E*(deformation-p) - H*p = sign(relative)*yield_force for p.
    # Differentiation gives E*H/(E+H) while the plastic branch is active.
    updated = (E * deformation - math.copysign(yield_force, relative)) / (E + H)
    accumulated += abs(updated - plastic)
    return E * (deformation - updated), E * (H / (E + H)), updated, accumulated, 1


@dataclass(frozen=True, slots=True)
class SteelBilinearKinematic:
    """H is the plastic hardening modulus. H=0 gives elastic-perfect plasticity."""

    E_Pa: float
    yield_Pa: float
    hardening_Pa: float = 0.0

    def __post_init__(self):
        for name in ("E_Pa", "yield_Pa", "hardening_Pa"):
            object.__setattr__(self, name, exact_real(getattr(self, name), name))
        if (
            self.E_Pa <= 0
            or self.yield_Pa <= 0
            or self.hardening_Pa < 0
            or not math.isfinite(self.E_Pa + self.hardening_Pa)
        ):
            raise ValueError(
                "positive finite E and yield stress and nonnegative hardening required"
            )

    @property
    def identity(self):
        return MaterialIdentity(
            "structfem.bilinear_kinematic_uniaxial",
            "1",
            ":".join(x.hex() for x in (self.E_Pa, self.yield_Pa, self.hardening_Pa)),
        )

    def initialize(self, point_ids):
        return MaterialPointState(
            self.identity,
            point_ids,
            {
                name: np.zeros(len(point_ids))
                for name in ("strain", "plastic", "accumulated")
            },
        )

    def evaluate(self, parent, strain):
        if parent.identity != self.identity or parent.field_names != (
            "strain",
            "plastic",
            "accumulated",
        ):
            raise ValueError("state does not belong to this bilinear law")
        current = real_array(strain, parent.point_ids.shape)
        plastic = parent.field("plastic")
        accumulated = parent.field("accumulated")
        if (accumulated < 0).any():
            raise ValueError("nonnegative accumulated plastic strain required")
        previous = parent.field("strain")
        values = np.array(
            [
                # A zero increment retains the accepted internal variables and uses
                # the elastic unloading predictor even at a rounded yield surface.
                (self.E_Pa * (e - p), self.E_Pa, p, a, 0)
                if e == last
                else kinematic_return(
                    float(e),
                    float(p),
                    float(a),
                    self.E_Pa,
                    self.yield_Pa,
                    self.hardening_Pa,
                )
                for e, last, p, a in zip(
                    current, previous, plastic, accumulated, strict=True
                )
            ]
        )
        stress, tangent, plastic, accumulated, _ = values.T
        trial = parent.advance(
            {"strain": current, "plastic": plastic, "accumulated": accumulated}
        )
        return MaterialTrial(parent, trial, stress, tangent)
