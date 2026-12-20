"""Small-displacement 3D elastic bar from the GEN elastic truss."""

# Origin: independent variation of axial strain energy, documented in
# docs/provenance/general_kernel/ELASTIC_TRUSS_AND_DIAPHRAGM.md.
from collections.abc import Mapping
from dataclasses import dataclass, field
from math import hypot, isfinite

import numpy as np

from structdesignpy.core._immutable import _immutable_array
from ..assembly import ElementGroup
from ..core.element_inputs import exact_real, real_array
from structdesignpy.core import Dof
from .linear import LinearOperators

TRANSLATIONS = (Dof.UX, Dof.UY, Dof.UZ)


@dataclass(frozen=True, slots=True, eq=False)
class TrussResponse:
    """Tension-positive axial force [N], end forces [N], tangent [N/m], energy [J]."""

    extension_m: float
    axial_force_N: float
    local_end_force_N: np.ndarray
    internal_force_N: np.ndarray
    tangent_N_m: np.ndarray
    energy_J: float


@dataclass(frozen=True, slots=True, eq=False)
class ElasticTruss3D:
    """Two nodes i,j with global UX, UY, UZ; linear reference-axis strain."""

    coordinates_m: np.ndarray
    E_Pa: float
    area_m2: float
    length_m: float = field(init=False)
    direction: np.ndarray = field(init=False)
    axial_stiffness_N_m: float = field(init=False)
    tangent_N_m: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        coordinates = real_array(self.coordinates_m, (2, 3))
        E = exact_real(self.E_Pa, "E_Pa")
        area = exact_real(self.area_m2, "area_m2")
        if E <= 0 or area <= 0:
            raise ValueError("positive elastic modulus and area required")
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            chord = coordinates[1] - coordinates[0]
        length = hypot(*chord)
        if not isfinite(length) or length <= 0:
            raise ValueError("positive finite reference length required")
        stiffness = E * area / length
        if not isfinite(stiffness) or stiffness <= 0:
            raise ValueError("positive finite axial stiffness required")
        direction = chord / length
        row = np.r_[-direction, direction]
        tangent = stiffness * np.outer(row, row)
        if not np.isfinite(tangent).all() or not np.any(tangent):
            raise ValueError("unrepresentable tangent")
        object.__setattr__(self, "coordinates_m", coordinates)
        object.__setattr__(self, "E_Pa", E)
        object.__setattr__(self, "area_m2", area)
        object.__setattr__(self, "length_m", length)
        object.__setattr__(self, "direction", _immutable_array(direction, np.float64))
        object.__setattr__(self, "axial_stiffness_N_m", stiffness)
        object.__setattr__(self, "tangent_N_m", _immutable_array(tangent, np.float64))

    node_dofs = TRANSLATIONS

    @property
    def reference_endpoints_m(self):
        return self.coordinates_m

    def linear_operators(self) -> LinearOperators:
        transform = np.kron(np.eye(2), self.direction)
        stiffness = self.axial_stiffness_N_m * np.array([[1.0, -1.0], [-1.0, 1.0]])
        return LinearOperators(stiffness, transform)

    def translational_mass(self, density_kg_m3: float, *, lumped: bool) -> np.ndarray:
        """Integrate N_i N_j rho A for all three global translations [kg]."""
        density = exact_real(density_kg_m3, "density_kg_m3")
        if density <= 0 or type(lumped) is not bool:
            raise ValueError("positive density and explicit mass formulation required")
        mass = density * self.area_m2 * self.length_m
        if not isfinite(mass) or mass / 6 <= 0:
            raise ValueError("unrepresentable positive mass")
        matrix = (
            mass / 2 * np.eye(6)
            if lumped
            else mass / 6 * np.kron([[2.0, 1.0], [1.0, 2.0]], np.eye(3))
        )
        return _immutable_array(matrix, np.float64)

    def evaluate(self, displacement_m: np.ndarray) -> TrussResponse:
        """Pure response in canonical i,j order; no history or state publication."""
        u = real_array(displacement_m, (6,))
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            extension = float(self.direction @ (u[3:] - u[:3]))
            axial = self.axial_stiffness_N_m * extension
            force = axial * np.r_[-self.direction, self.direction]
            energy = 0.5 * axial * extension
        if not all(isfinite(x) for x in (extension, axial, energy)) or not np.isfinite(force).all():
            raise ArithmeticError("nonfinite truss response")
        return TrussResponse(
            extension,
            axial,
            _immutable_array([-axial, axial], np.float64),
            _immutable_array(force, np.float64),
            self.tangent_N_m,
            energy,
        )


def evaluate_truss_group(
    group: ElementGroup,
    coordinates_m: Mapping[str, object],
    properties: Mapping[str, tuple[float, float]],
    displacement_m: np.ndarray,
) -> tuple[TrussResponse, ...]:
    """Gather from the existing group; properties map element ID to (E [Pa], A [m²])."""
    if not isinstance(group, ElementGroup):
        raise ValueError("ElementGroup required")
    if group.node_dofs != TRANSLATIONS or group.local_dof_count != 6:
        raise ValueError("truss group requires two nodes with UX, UY, UZ")
    if set(properties) != set(group.element_ids):
        raise ValueError("properties must cover exactly the group element IDs")
    if any(node not in coordinates_m for nodes in group.connectivity for node in nodes):
        raise ValueError("missing truss node coordinates")
    local = group.gather(displacement_m)
    return tuple(
        ElasticTruss3D([coordinates_m[node] for node in nodes], *properties[element_id]).evaluate(u)
        for element_id, nodes, u in zip(group.element_ids, group.connectivity, local, strict=True)
    )
