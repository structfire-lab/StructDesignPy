"""Ambient six-DOF fiber paths using the original StructDesignPy session and receipts."""

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from structdesignpy.elements.fiber_bowing import FiberBowingFrame3D
from structdesignpy.elements.fiber_bowing_load import AffineReferenceForce
from structdesignpy.elements.fiber_corotational import (
    FiberCorotationalElement,
    MaterialEvaluationError,
    MaterialLineageError,
)
from structdesignpy.elements.stateful import (
    BowingMemberLoad,
    FiberBowingAdapter,
    FiberForceBasedAdapter,
    ForceBasedMemberLoad,
)
from structdesignpy.materials.ambient import LinearElasticMaterial
from structdesignpy.materials.concrete_kent_scott_park import ConcreteKentScottPark
from structdesignpy.materials.concrete_tension import ConcreteLinearTensionSoftening
from structdesignpy.materials.steel_bilinear_kinematic import SteelBilinearKinematic
from structdesignpy.materials.steel_menegotto_pinto import SteelMenegottoPinto
from structdesignpy.materials.steel_trilinear_kinematic import SteelTrilinearKinematic
from structdesignpy.sections.ambient_fiber import AmbientFiberSection
from structdesignpy.sections.fiber_geometry import FiberLayout3D
from structdesignpy.solvers.ambient_session import AmbientSession, AmbientStep
from structdesignpy.solvers.spatial_nonlinear import (
    SpatialEquilibriumError,
    SpatialMember,
    SpatialModel,
    SpatialRigidLink,
)

from .joints import Reaction

if TYPE_CHECKING:
    from structdesignpy.elements.fiber_force_based import ForceBasedFiberFrame2D

BilinearKinematicMaterial = SteelBilinearKinematic

MenegottoPintoMaterial = SteelMenegottoPinto

KentScottParkConcrete = ConcreteKentScottPark

__all__ = [
    "AffineReferenceForce",
    "AmbientFiberSection",
    "AmbientSession",
    "AmbientStep",
    "BilinearKinematicMaterial",
    "BowingMemberLoad",
    "ConcreteKentScottPark",
    "ConcreteLinearTensionSoftening",
    "FiberBowingAdapter",
    "FiberBowingFrame3D",
    "FiberCorotationalElement",
    "FiberForceBasedAdapter",
    "FiberLayout3D",
    "FiberMemberResult",
    "FiberNodeResult",
    "FiberResult",
    "ForceBasedFiberFrame2D",
    "ForceBasedMemberLoad",
    "KentScottParkConcrete",
    "LinearElasticMaterial",
    "MaterialEvaluationError",
    "MaterialLineageError",
    "MenegottoPintoMaterial",
    "SpatialEquilibriumError",
    "SpatialMember",
    "SpatialModel",
    "SpatialRigidLink",
    "SteelBilinearKinematic",
    "SteelMenegottoPinto",
    "SteelTrilinearKinematic",
    "capture",
    "capture_force_based_member",
    "load_path",
]


def __getattr__(name: str):
    if name == "ForceBasedFiberFrame2D":
        from structdesignpy.elements.fiber_force_based import ForceBasedFiberFrame2D

        return ForceBasedFiberFrame2D
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(globals().keys() | set(__all__))


@dataclass(frozen=True, slots=True)
class FiberNodeResult:
    reference_position_m: tuple[float, ...]
    displacement_m: tuple[float, ...]
    rotation_rows: tuple[tuple[float, ...], ...]


@dataclass(frozen=True, slots=True)
class FiberMemberResult:
    """Global i/j actions in ordered force and moment components, with the solver's basis."""

    nodes: tuple[str, str]
    section_revision: str | None
    basis: str
    actions: tuple[float, ...]
    station_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class FiberResult:
    """Detached observations and the original receipt. Only the session can advance."""

    run_id: str
    step: AmbientStep
    nodes: Mapping[str, FiberNodeResult]
    members: Mapping[str, FiberMemberResult]
    reactions: tuple[Reaction, ...]


def capture(session: AmbientSession, step: AmbientStep) -> FiberResult:
    """Read the current accepted equilibrium once, without probing the material again."""
    if type(session) is not AmbientSession:
        raise TypeError("an AmbientSession is required")
    body = session.result(step)
    nodes = {
        row["node_id"]: FiberNodeResult(
            tuple(row["reference_position_m"]),
            tuple(row["displacement_m"]),
            tuple(map(tuple, row["rotation_rows"])),
        )
        for row in body["nodes"]
    }
    members = {
        row["element_id"]: FiberMemberResult(
            tuple(row["nodes"]),
            row["section_revision"],
            row["basis"],
            tuple(row["actions"]),
            tuple(row["station_ids"]),
        )
        for row in body["members"]
    }
    # With finite rigid arms the retained reactions already include slave transfer.
    key = "support_reactions" if "rigid_links" in body else "direct_support_reactions"
    reactions = []
    for row in body[key]:
        coord = body["coordinates"][row["index"]]
        reactions.append(
            Reaction(coord["node_id"], coord["dof"], row["value"], coord["units"][1])
        )
    return FiberResult(
        body["run_id"],
        step,
        MappingProxyType(nodes),
        MappingProxyType(members),
        tuple(reactions),
    )


def capture_force_based_member(
    session: AmbientSession,
    step: AmbientStep,
    element_id: str,
    *,
    cuts: Iterable[float] = (),
) -> dict[str, Any]:
    """Return a detached current force-based section and cutting-force snapshot."""
    if type(session) is not AmbientSession:
        raise TypeError("an AmbientSession is required")
    return session.force_based_member(step, element_id, cuts=cuts)


def load_path(
    session: AmbientSession,
    factors: Iterable[float],
    *,
    parent: AmbientStep | None,
    max_iterations: int = 30,
) -> Iterator[FiberResult]:
    """Yield one snapshot per explicit target, starting at zero for a fresh session.

    Each iteration uses the preceding receipt. Rejection propagates the original error
    and stops this iterator. Resume with a new iterator and the last accepted receipt.
    """
    if type(session) is not AmbientSession:
        raise TypeError("an AmbientSession is required")
    for factor in factors:
        parent = session.advance(factor, parent=parent, max_iterations=max_iterations)
        yield capture(session, parent)
