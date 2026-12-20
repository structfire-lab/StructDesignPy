"""Ambient fibre section assembled from independently owned material blocks."""

from dataclasses import dataclass, field

import numpy as np

from ..core.element_inputs import real_array
from ..materials.ambient import (
    AmbientUniaxialLaw,
    MaterialBlockOwner,
    MaterialPointState,
    MaterialTrial,
    StationOwner,
)
from .fiber_geometry import FiberLayout3D, fiber_kinematics, fiber_resultants


@dataclass(frozen=True, slots=True, eq=False)
class FiberState:
    section: "AmbientFiberSection"
    blocks: tuple[MaterialPointState, ...]
    owner: StationOwner
    generation: int
    _revision: object = field(repr=False)

    def __post_init__(self):
        if (
            type(self.owner) is not StationOwner
            or type(self.generation) is not int
            or self.generation < 0
        ):
            raise ValueError("station owner and generation required")
        if type(self.blocks) is not tuple or any(
            type(block) is not MaterialPointState for block in self.blocks
        ):
            raise ValueError("immutable material blocks required")


@dataclass(frozen=True, slots=True, eq=False)
class FiberTrial:
    parent: FiberState
    trial: FiberState
    force_basic: np.ndarray
    tangent_basic: np.ndarray
    strain: np.ndarray
    stress_Pa: np.ndarray

    def __post_init__(self):
        if (
            self.trial.section is not self.parent.section
            or self.trial.owner is not self.parent.owner
            or self.trial.generation != self.parent.generation + 1
        ):
            raise ValueError("section trial owner changed")
        if len(self.parent.blocks) != len(self.trial.blocks) or any(
            not a.shares_contract(b)
            for a, b in zip(self.parent.blocks, self.trial.blocks, strict=True)
        ):
            raise ValueError("section trial changed material ownership or point order")
        n = len(self.parent.section.layout.fiber_id)
        for name, shape in (
            ("force_basic", (3,)),
            ("tangent_basic", (3, 3)),
            ("strain", (n,)),
            ("stress_Pa", (n,)),
        ):
            object.__setattr__(self, name, real_array(getattr(self, name), shape))


@dataclass(frozen=True, slots=True, eq=False)
class AmbientFiberSection:
    """Signed N/My/Mz response at one station. Evaluation publishes no state."""

    layout: FiberLayout3D
    laws: tuple[AmbientUniaxialLaw, ...]

    def __post_init__(self):
        laws = tuple(self.laws)
        if (
            type(self.layout) is not FiberLayout3D
            or not laws
            or not np.array_equal(np.unique(self.layout.material_index), np.arange(len(laws)))
        ):
            raise ValueError("exact fibre material table coverage required")
        object.__setattr__(self, "laws", laws)

    def _partitions(self):
        return tuple(np.flatnonzero(self.layout.material_index == i) for i in range(len(self.laws)))

    def _check(self, law, indices, block):
        if (
            type(block) is not MaterialPointState
            or block.identity != law.identity
            or not np.array_equal(block.point_ids, self.layout.source_fiber_id[indices])
        ):
            raise ValueError("foreign material block or point order")

    def initialize(self, owner: StationOwner | None = None) -> FiberState:
        """Create a virgin state. Each call creates an independent station by default."""
        if owner is None:
            owner = StationOwner("standalone", "station")
        blocks = []
        revision = object()
        for i, (law, indices) in enumerate(zip(self.laws, self._partitions(), strict=True)):
            block = law.initialize(self.layout.source_fiber_id[indices])
            self._check(law, indices, block)
            blocks.append(block.bind_virgin(MaterialBlockOwner(owner, i))._seal_station(revision))
        return FiberState(self, tuple(blocks), owner, 0, revision)

    def evaluate(self, parent: FiberState, strain_basic) -> FiberTrial:
        b, strain = fiber_kinematics(self.layout, real_array(strain_basic, (3,)))
        result, _ = self._evaluate_point_strains(parent, strain, b)
        return result

    def _evaluate_point_strains(self, parent, strain, b):
        """Shared fixed-parent constitutive probe for explicit fibre strains.

        Research warping callers own the strain mapping and its derivatives.
        The section owns block validation and detached successor issuance.
        """
        n = len(self.layout.fiber_id)
        strain = real_array(strain, (n,))
        b = real_array(b, (n, 3))
        if (
            type(parent) is not FiberState
            or parent.section is not self
            or type(parent.blocks) is not tuple
        ):
            raise ValueError("accepted parent from this section required")
        groups = tuple(zip(self.laws, self._partitions(), parent.blocks, strict=True))
        for i, (law, indices, block) in enumerate(groups):
            self._check(law, indices, block)
            if (
                block.owner is None
                or block.owner.station is not parent.owner
                or block.owner.block_index != i
                or block.generation != parent.generation
                or block._station_revision is not parent._revision
            ):
                raise ValueError("foreign station material block or stale generation")
        stress = np.empty_like(strain)
        tangent = np.empty_like(strain)
        trials = []
        revision = object()
        for law, indices, block in groups:
            result = law.evaluate(block, strain[indices])
            if type(result) is not MaterialTrial or result.parent is not block:
                raise ValueError("constitutive response does not bind the supplied parent")
            stress[indices] = result.stress_Pa
            tangent[indices] = result.tangent_Pa
            trials.append(result.trial._seal_station(revision))
        force, k = fiber_resultants(self.layout, b, stress, tangent)
        result = FiberTrial(
            parent,
            FiberState(self, tuple(trials), parent.owner, parent.generation + 1, revision),
            force,
            k,
            strain,
            stress,
        )
        return result, real_array(tangent, (n,))
