"""Ambient Kent–Scott–Park compression with a linear tensile crack-opening law."""

import math
from dataclasses import dataclass, field

import numpy as np

from ..core.element_inputs import exact_real, real_array
from .ambient import MaterialIdentity, MaterialPointState, MaterialTrial
from .concrete_kent_scott_park import ConcreteKentScottPark

_FIELDS = ("minimum_strain", "maximum_strain")


@dataclass(frozen=True, slots=True)
class ConcreteLinearTensionSoftening:
    """Use independent compression history and a damaged tensile secant to the origin."""

    compression: ConcreteKentScottPark
    tensile_strength_Pa: float
    fracture_energy_J_m2: float
    characteristic_length_m: float
    _cracking_strain: float = field(init=False, repr=False)
    _terminal_strain: float = field(init=False, repr=False)
    _softening_tangent_Pa: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if type(self.compression) is not ConcreteKentScottPark:
            raise TypeError("KentScottParkConcrete compression law required")
        for name in (
            "tensile_strength_Pa",
            "fracture_energy_J_m2",
            "characteristic_length_m",
        ):
            value = exact_real(getattr(self, name), name)
            if value <= 0.0:
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, value)

        # Cohesive work: Hillerborg et al. (1976) and Abaqus 2025, Fracture energy cracking
        # criterion. SDPy uses w = h*(strain - stress/E0), giving terminal strain w_u/h.
        cracking = self.tensile_strength_Pa / self.compression._initial_tangent
        terminal_opening_m = 2.0 * (
            self.fracture_energy_J_m2 / self.tensile_strength_Pa
        )
        terminal = terminal_opening_m / self.characteristic_length_m
        if not 0.0 < cracking < terminal < math.inf:
            raise ValueError(
                "tension envelope requires 0 < cracking strain < finite terminal strain"
            )
        tangent = -self.tensile_strength_Pa / (terminal - cracking)
        if not -math.inf < tangent < 0.0:
            raise ValueError("tension softening tangent exceeds the numerical range")
        object.__setattr__(self, "_cracking_strain", cracking)
        object.__setattr__(self, "_terminal_strain", terminal)
        object.__setattr__(self, "_softening_tangent_Pa", tangent)

    @property
    def identity(self) -> MaterialIdentity:
        base = self.compression.identity
        parameters = (
            base.law,
            base.version,
            base.parameters,
            self.tensile_strength_Pa.hex(),
            self.fracture_energy_J_m2.hex(),
            self.characteristic_length_m.hex(),
        )
        return MaterialIdentity(
            "structfem.concrete_linear_tension_softening_uniaxial",
            "1",
            ":".join(parameters),
        )

    def initialize(self, point_ids) -> MaterialPointState:
        return MaterialPointState(
            self.identity,
            point_ids,
            {name: np.zeros(len(point_ids)) for name in _FIELDS},
        )

    def evaluate(self, parent: MaterialPointState, strain) -> MaterialTrial:
        if (
            type(parent) is not MaterialPointState
            or parent.identity != self.identity
            or parent.field_names != _FIELDS
        ):
            raise ValueError(
                "state does not belong to this tension-softening concrete law"
            )
        current = real_array(strain, parent.point_ids.shape)
        previous_minimum = parent.field("minimum_strain")
        previous_maximum = parent.field("maximum_strain")
        if np.any(previous_minimum > 0.0) or np.any(previous_maximum < 0.0):
            raise ValueError(
                "concrete history must have nonpositive minima and nonnegative maxima"
            )
        minimum = np.minimum(previous_minimum, current)
        maximum = np.maximum(previous_maximum, current)

        # SDPy assumes independent compression and tensile histories with closure at zero.
        tension = current > 0.0
        stress = np.empty_like(current)
        tangent = np.empty_like(current)
        with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
            stress[~tension], tangent[~tension] = (
                self.compression._compression_response(
                    minimum[~tension], current[~tension]
                )
            )
            stress[tension], tangent[tension] = self._tension_response(
                maximum[tension], current[tension]
            )
        trial = parent.advance({"minimum_strain": minimum, "maximum_strain": maximum})
        return MaterialTrial(parent, trial, stress, tangent)

    def _tension_response(self, maximum, current):
        stress = np.zeros_like(current)
        tangent = np.zeros_like(current)
        elastic = maximum < self._cracking_strain
        soft = ~elastic & (maximum < self._terminal_strain)
        modulus = self.compression._initial_tangent
        stress[elastic] = modulus * current[elastic]
        tangent[elastic] = modulus

        peak = maximum[soft]
        strain = current[soft]
        on_envelope = strain == peak
        span = self._terminal_strain - self._cracking_strain
        strength = self.tensile_strength_Pa * ((self._terminal_strain - peak) / span)
        # SDPy uses a secant to the origin on unloading/reloading at a fixed tensile maximum.
        secant = strength / peak
        stress[soft] = np.where(on_envelope, strength, secant * strain)
        tangent[soft] = np.where(on_envelope, self._softening_tangent_Pa, secant)
        return stress, tangent
