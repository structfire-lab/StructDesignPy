"""Ambient inelastic D1 corotational fibre element with detached station trials."""

from dataclasses import dataclass, field

import numpy as np

from ..core.element_inputs import exact_real
from ..materials.ambient import StationOwner
from ..sections.ambient_fiber import AmbientFiberSection, FiberState, FiberTrial
from .corotational3d import basic_kinematics
from .fiber_station import basic_interpolation, lobatto_rule, spatial_fiber_pullback
from .frame3d import ReferenceFrame3D
from .spatial import SPATIAL_DOFS, SpatialResponse


class MaterialLineageError(ValueError):
    """The state does not belong to this element, station or accepted generation."""


class MaterialEvaluationError(RuntimeError):
    """A constitutive probe failed before a complete element trial was available."""


@dataclass(frozen=True, slots=True, eq=False)
class FiberElementState:
    element: "FiberCorotationalElement"
    element_id: str
    owners: tuple[StationOwner, ...]
    stations: tuple[FiberState, ...]
    generation: int

    def __post_init__(self):
        if (
            type(self.owners) is not tuple
            or type(self.stations) is not tuple
            or len(self.stations) != len(self.element.rule)
            or len(self.owners) != len(self.stations)
            or type(self.generation) is not int
            or self.generation < 0
        ):
            raise MaterialLineageError("complete immutable station generation required")
        for i, (owner, state) in enumerate(zip(self.owners, self.stations, strict=True)):
            if (
                type(owner) is not StationOwner
                or owner.element_id != self.element_id
                or owner.station_id != f"lobatto:{i}"
                or type(state) is not FiberState
                or state.section is not self.element.section
                or state.owner is not owner
                or state.generation != self.generation
            ):
                raise MaterialLineageError("foreign element station or stale station generation")


@dataclass(frozen=True, slots=True, eq=False)
class FiberElementTrial:
    parent: FiberElementState
    trial: FiberElementState
    spatial: SpatialResponse
    stations: tuple[FiberTrial, ...]

    def __post_init__(self):
        if (
            self.trial.element is not self.parent.element
            or self.trial.owners is not self.parent.owners
            or self.trial.generation != self.parent.generation + 1
            or type(self.stations) is not tuple
            or len(self.stations) != len(self.parent.stations)
        ):
            raise MaterialLineageError("element trial changed its parent station authority")
        for old, new, evaluated in zip(
            self.parent.stations, self.trial.stations, self.stations, strict=True
        ):
            if (
                type(evaluated) is not FiberTrial
                or evaluated.parent is not old
                or evaluated.trial is not new
            ):
                raise MaterialLineageError("element trial does not bind every station response")


@dataclass(frozen=True, slots=True, eq=False)
class FiberCorotationalElement:
    """Lobatto section response with D1 exact kinematics and constant elastic torsion."""

    frame: ReferenceFrame3D
    section: AmbientFiberSection
    rigidity_Nm2: float
    station_count: int = 3
    rule: tuple[tuple[float, float], ...] = field(init=False)
    node_dofs = SPATIAL_DOFS

    def __post_init__(self):
        if (
            type(self.frame) is not ReferenceFrame3D
            or type(self.section) is not AmbientFiberSection
        ):
            raise ValueError("ReferenceFrame3D and AmbientFiberSection required")
        rigidity = exact_real(self.rigidity_Nm2, "rigidity_Nm2")
        if rigidity <= 0:
            raise ValueError("positive constant torsional rigidity required")
        object.__setattr__(self, "rigidity_Nm2", rigidity)
        object.__setattr__(self, "rule", lobatto_rule(self.station_count))

    @property
    def reference_endpoints_m(self):
        return self.frame.origin_m, self.frame.end_m

    def initialize_state(self, element_id: str) -> FiberElementState:
        owners = tuple(StationOwner(element_id, f"lobatto:{i}") for i in range(len(self.rule)))
        return FiberElementState(
            self, element_id, owners, tuple(self.section.initialize(owner) for owner in owners), 0
        )

    def evaluate(self, pose_i, pose_j, parent: FiberElementState) -> FiberElementTrial:
        if type(parent) is not FiberElementState or parent.element is not self:
            raise MaterialLineageError("element's accepted material parent required")
        d, jacobian, hessians = basic_kinematics(self.frame, pose_i, pose_j)
        length = self.frame.length_m
        force = np.zeros(7)
        tangent = np.zeros((7, 7))
        sections = []
        for (position, weight), state in zip(self.rule, parent.stations, strict=True):
            B, torsion = basic_interpolation(length, position)
            try:
                out = self.section.evaluate(state, B @ d)
            except (ArithmeticError, ValueError) as exc:
                raise MaterialEvaluationError(
                    f"{parent.element_id}/{state.owner.station_id}: {exc}"
                ) from exc
            force += length * weight * (B.T @ out.force_basic)
            tangent += length * weight * (B.T @ out.tangent_basic @ B)
            sections.append(out)
        force += length * self.rigidity_Nm2 * (torsion @ d) * torsion
        tangent += length * self.rigidity_Nm2 * np.outer(torsion, torsion)
        spatial_force, _, spatial = spatial_fiber_pullback(jacobian, hessians, force, tangent)
        trial = FiberElementState(
            self,
            parent.element_id,
            parent.owners,
            tuple(out.trial for out in sections),
            parent.generation + 1,
        )
        # A dissipative material response has no elastic potential for solver merit.
        result = SpatialResponse(0.0, spatial_force, spatial)
        return FiberElementTrial(parent, trial, result, tuple(sections))
