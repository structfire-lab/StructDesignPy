"""Explicit adapter for Structural's six-coordinate ambient fibre Bowing element."""

from dataclasses import dataclass, field
from enum import Enum
from math import atan2, pi
from typing import TYPE_CHECKING, Protocol

import numpy as np

from ..core.element_inputs import exact_real
from structdesignpy.core.kinematics.spatial import NodePose3D
from .fiber_bowing import FiberBowingFrame3D, LocalEquilibriumError
from .fiber_bowing_load import AffineReferenceForce, accept_loaded_trial, evaluate_loaded_bowing
from .fiber_corotational import MaterialEvaluationError, MaterialLineageError
from .fiber_history import FiberElementState, FiberLineageError
from .spatial import SPATIAL_DOFS, SpatialResponse

if TYPE_CHECKING:
    from .fiber_force_based import ForceBasedFiberFrame2D


class ResponseBasis(Enum):
    INTERNAL = "internal"
    NET = "net"


@dataclass(frozen=True, slots=True, eq=False)
class BowingMemberLoad:
    """Fixed and proportional affine forces bound to one ordered Bowing occurrence.

    Forces are global N/m of reference length. Member/section authority enters
    through the exact element object and separate occurrence registration.
    """

    element: FiberBowingFrame3D
    nodes: tuple[str, str]
    section_revision: str
    fixed: AffineReferenceForce
    reference: AffineReferenceForce

    def __post_init__(self):
        if (
            type(self.element) is not FiberBowingFrame3D
            or type(self.nodes) is not tuple
            or len(self.nodes) != 2
            or any(type(node) is not str or not node.strip() for node in self.nodes)
            or self.nodes[0] == self.nodes[1]
            or type(self.section_revision) is not str
            or not self.section_revision.strip()
            or type(self.fixed) is not AffineReferenceForce
            or type(self.reference) is not AffineReferenceForce
        ):
            raise ValueError(
                "ordered Bowing occurrence, section revision and affine loads required"
            )

    def at(self, factor: float) -> AffineReferenceForce:
        return _affine_at(self.fixed, self.reference, factor)


def _affine_at(fixed, reference, factor):
    factor = exact_real(factor, "factor")
    return AffineReferenceForce(
        tuple(a + factor * b for a, b in zip(fixed.start_N_m, reference.start_N_m, strict=True)),
        tuple(a + factor * b for a, b in zip(fixed.end_N_m, reference.end_N_m, strict=True)),
    )


@dataclass(frozen=True, slots=True, eq=False)
class StatefulResponse:
    basis: ResponseBasis
    parent: FiberElementState
    candidate: FiberElementState
    poses: tuple[NodePose3D, NodePose3D]
    load_factor: float
    spatial: SpatialResponse
    load_derivative: np.ndarray | None
    load_binding: BowingMemberLoad | AffineReferenceForce | None = None


class StatefulElementAdapter(Protocol):
    """Private solver contract. Admission remains explicit and type-specific."""

    node_dofs: tuple
    reference_endpoints_m: tuple[tuple, tuple]
    basis: ResponseBasis

    def initialize_state(self, element_id: str) -> FiberElementState: ...

    def validate_state(self, element_id: str, state: FiberElementState) -> None: ...

    def probe(
        self, parent: FiberElementState, poses: tuple[NodePose3D, NodePose3D], factor: float
    ) -> StatefulResponse: ...


@dataclass(frozen=True, slots=True, eq=False)
class FiberBowingAdapter:
    """Register one unloaded or fixed-direction affine dead-load member explicitly.

    The loaded local kernel returns the condensed NET pose tangent and load
    derivative. Nodal loads are additional, separate applied actions.
    """

    element: FiberBowingFrame3D
    reference_load: AffineReferenceForce | None = None
    member_load: BowingMemberLoad | None = field(default=None, kw_only=True)
    node_dofs = SPATIAL_DOFS

    def __post_init__(self):
        if type(self.element) is not FiberBowingFrame3D or (
            self.reference_load is not None
            and type(self.reference_load) is not AffineReferenceForce
        ):
            raise ValueError(
                "exact six-coordinate FiberBowingFrame3D and affine dead load required"
            )

        if self.member_load is not None and (
            type(self.member_load) is not BowingMemberLoad
            or self.member_load.element is not self.element
            or self.reference_load is not None
        ):
            raise ValueError("bind one exact Bowing member load or use the legacy reference load")

    def validate_occurrence(self, element_id, nodes, section_revision):
        if element_id != self.element.element_id:
            raise MaterialLineageError("registered element ID differs from Bowing owner ID")
        load = self.member_load
        if load is not None and (load.nodes != nodes or load.section_revision != section_revision):
            raise MaterialLineageError("member load has a different ordered occurrence or section")

    @property
    def load_binding(self):
        return self.reference_load if self.member_load is None else self.member_load

    @property
    def has_fixed_load(self):
        load = self.member_load
        return load is not None and any((*load.fixed.start_N_m, *load.fixed.end_N_m))

    @property
    def has_proportional_load(self):
        load = self.reference_load if self.member_load is None else self.member_load.reference
        return load is not None and any((*load.start_N_m, *load.end_N_m))

    @property
    def reference_endpoints_m(self):
        return self.element.reference_endpoints_m

    @property
    def basis(self):
        return ResponseBasis.INTERNAL if self.load_binding is None else ResponseBasis.NET

    def validate_state(self, element_id: str, state: FiberElementState) -> None:
        if element_id != self.element.element_id:
            raise MaterialLineageError("registered element ID differs from Bowing owner ID")
        try:
            self.element.history.check(state)
        except FiberLineageError as exc:
            raise MaterialLineageError(str(exc)) from exc

    def initialize_state(self, element_id: str) -> FiberElementState:
        state = self.element.initialize_state()
        self.validate_state(element_id, state)
        return state

    def probe(self, parent, poses, factor):
        binding = self.load_binding
        reference = binding.reference if type(binding) is BowingMemberLoad else binding
        derivative = None
        try:
            if reference is None:
                trial = self.element.evaluate(parent, *poses)
                candidate = self.element.accept_trial(parent, trial)
                force = trial.force
            else:
                load = (
                    binding.at(factor)
                    if type(binding) is BowingMemberLoad
                    else AffineReferenceForce(
                        tuple(factor * value for value in reference.start_N_m),
                        tuple(factor * value for value in reference.end_N_m),
                    )
                )
                trial = evaluate_loaded_bowing(
                    self.element, parent, *poses, load, reference_load=reference
                )
                derivative = trial.load_derivative
                if derivative is None:
                    raise MaterialLineageError("NET response lacks a condensed load derivative")
                if trial.load is not load:
                    raise MaterialLineageError("loaded element returned a different dead load")
                candidate = accept_loaded_trial(self.element, parent, trial)
                force = trial.residual
            if trial.parent is not parent or any(
                actual is not expected for actual, expected in zip(trial.poses, poses, strict=True)
            ):
                raise MaterialLineageError("element response belongs to a different parent or pose")
        except FiberLineageError as exc:
            raise MaterialLineageError(str(exc)) from exc
        except MaterialLineageError:
            raise
        except (LocalEquilibriumError, ArithmeticError, ValueError) as exc:
            raise MaterialEvaluationError(f"{self.element.element_id}: {exc}") from exc
        return StatefulResponse(
            self.basis,
            parent,
            candidate,
            poses,
            factor,
            SpatialResponse(0.0, force, trial.tangent),
            derivative,
            binding,
        )


_PLANAR_ACTION_ROWS = np.ix_([0, 1, 5, 6, 7, 11], [0, 1, 5, 6, 7, 11])


@dataclass(frozen=True, slots=True, eq=False)
class ForceBasedMemberLoad:
    """A fixed and proportional in-plane affine force per reference length."""

    element: "ForceBasedFiberFrame2D"
    nodes: tuple[str, str]
    section_revision: str
    fixed: AffineReferenceForce
    reference: AffineReferenceForce

    def __post_init__(self):
        from .fiber_force_based import ForceBasedFiberFrame2D

        if (
            type(self.element) is not ForceBasedFiberFrame2D
            or type(self.nodes) is not tuple
            or len(self.nodes) != 2
            or any(type(node) is not str or not node.strip() for node in self.nodes)
            or self.nodes[0] == self.nodes[1]
            or type(self.section_revision) is not str
            or not self.section_revision.strip()
            or any(
                type(load) is not AffineReferenceForce or load.start_N_m[2] or load.end_N_m[2]
                for load in (self.fixed, self.reference)
            )
        ):
            raise ValueError(
                "ordered force-based occurrence, section revision and in-plane loads required"
            )

    def at(self, factor):
        return _affine_at(self.fixed, self.reference, factor)


@dataclass(frozen=True, slots=True, eq=False)
class FiberForceBasedAdapter:
    """Opt-in force-based member for the ambient planar XY session."""

    element: "ForceBasedFiberFrame2D"
    pdelta: bool = False
    plane_z_m: float = 0.0
    member_load: ForceBasedMemberLoad | None = field(default=None, kw_only=True)
    node_dofs = SPATIAL_DOFS

    def __post_init__(self):
        from .fiber_force_based import ForceBasedFiberFrame2D

        if type(self.element) is not ForceBasedFiberFrame2D or type(self.pdelta) is not bool:
            raise ValueError("exact planar force-based member and explicit PDelta flag required")
        object.__setattr__(self, "plane_z_m", exact_real(self.plane_z_m, "plane_z_m"))
        binding = self.member_load
        if binding is not None and (
            type(binding) is not ForceBasedMemberLoad
            or binding.element is not self.element
            or self.pdelta
        ):
            raise ValueError("bind one exact linear force-based member load")

    @property
    def load_binding(self):
        return self.member_load

    @property
    def basis(self):
        return ResponseBasis.INTERNAL if self.member_load is None else ResponseBasis.NET

    @property
    def has_fixed_load(self):
        load = self.member_load
        return load is not None and any((*load.fixed.start_N_m, *load.fixed.end_N_m))

    @property
    def has_proportional_load(self):
        load = self.member_load
        return load is not None and any((*load.reference.start_N_m, *load.reference.end_N_m))

    @property
    def reference_endpoints_m(self):
        return tuple((*xy, self.plane_z_m) for xy in self.element.reference_endpoints_m)

    def validate_occurrence(self, element_id, nodes, section_revision):
        if element_id != self.element.element_id:
            raise MaterialLineageError("registered element ID differs from force-based owner ID")
        binding = self.member_load
        if binding is not None and (
            nodes != binding.nodes or section_revision != binding.section_revision
        ):
            raise MaterialLineageError(
                "force-based load belongs to a different occurrence or section"
            )

    def validate_state(self, element_id, state):
        if element_id != self.element.element_id:
            raise MaterialLineageError("registered element ID differs from force-based owner ID")
        try:
            self.element.history.check(state)
        except FiberLineageError as exc:
            raise MaterialLineageError(str(exc)) from exc

    def initialize_state(self, element_id):
        state = self.element.initialize_state()
        self.validate_state(element_id, state)
        return state

    def probe(self, parent, poses, factor):
        displacement = []
        for pose, endpoint in zip(poses, self.reference_endpoints_m, strict=True):
            rotation = pose.rotation
            theta = atan2(rotation[1, 0], rotation[0, 0])
            if (
                pose.reference_position_m != endpoint
                or pose.displacement_m[2] != 0
                or np.any(rotation[2, :2])
                or np.any(rotation[:2, 2])
                or rotation[2, 2] < 0
                or abs(theta) >= pi / 2
            ):
                raise MaterialEvaluationError(f"{self.element.element_id}: invalid planar end pose")
            displacement.extend((*pose.displacement_m[:2], theta))
        binding = self.member_load
        load = None if binding is None else binding.at(factor)
        reference = None if binding is None else binding.reference
        try:
            trial, force, tangent = self.element.response(
                parent,
                displacement,
                pdelta=self.pdelta,
                load=load,
                reference_load=reference,
            )
            if trial.load is not load:
                raise MaterialLineageError("element trial returned a different affine load")
            candidate = self.element.accept_trial(parent, trial)
        except FiberLineageError as exc:
            raise MaterialLineageError(str(exc)) from exc
        except MaterialLineageError:
            raise
        except (ArithmeticError, ValueError) as exc:
            raise MaterialEvaluationError(f"{self.element.element_id}: {exc}") from exc
        global_force = np.zeros(12)
        global_tangent = np.zeros((12, 12))
        rows = _PLANAR_ACTION_ROWS[0].ravel()
        global_force[rows] = force
        global_tangent[_PLANAR_ACTION_ROWS] = tangent
        derivative = None
        if trial.load_derivative is not None:
            derivative = np.zeros(12)
            derivative[rows] = trial.load_derivative
        return StatefulResponse(
            self.basis,
            parent,
            candidate,
            poses,
            factor,
            SpatialResponse(0.0, global_force, global_tangent),
            derivative,
            binding,
        )


_STATEFUL_ADAPTER_TYPES = (FiberBowingAdapter, FiberForceBasedAdapter)
