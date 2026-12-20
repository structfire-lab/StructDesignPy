"""Private element-local station ownership for detached ambient fibre trials.

The common constitutive and section interfaces are unchanged. This is an in-process
research contract, not a global publication service or a persisted checkpoint format.
"""

from dataclasses import dataclass

import numpy as np

from ..core.element_inputs import real_array
from ..materials.ambient import StationOwner as CommonStationOwner
from ..sections.ambient_fiber import AmbientFiberSection, FiberState, FiberTrial


class FiberLineageError(ValueError):
    """A station, block, element or generation does not belong to the supplied lineage."""


@dataclass(frozen=True, slots=True)
class ArraySnapshot:
    """A numerical projection with no shared ndarray metadata (A-06 pattern)."""

    shape: tuple
    data: bytes

    @classmethod
    def from_value(cls, value, shape):
        return cls(shape, real_array(value, shape).tobytes())

    def view(self):
        return np.frombuffer(self.data, dtype=np.float64).reshape(self.shape)


@dataclass(frozen=True, slots=True, eq=False)
class StationTrialRecord:
    parent: FiberState
    trial: FiberState
    _force: ArraySnapshot
    _tangent: ArraySnapshot
    _strain: ArraySnapshot
    _stress: ArraySnapshot

    @property
    def force_basic(self):
        return self._force.view()

    @property
    def tangent_basic(self):
        return self._tangent.view()

    @property
    def strain(self):
        return self._strain.view()

    @property
    def stress_Pa(self):
        return self._stress.view()


@dataclass(frozen=True, slots=True, eq=False)
class StationOwner:
    element_id: str
    station_index: int
    xi: float
    section: AmbientFiberSection


@dataclass(frozen=True, slots=True, eq=False)
class FiberElementState:
    owner: "StationHistory"
    lineage: object
    generation: int
    stations: tuple[FiberState, ...]
    internal_coordinates: tuple[float, ...]
    _seal: tuple


@dataclass(frozen=True, slots=True, eq=False, init=False)
class StationHistory:
    """One roster per element instance; same geometry/laws, distinct state owners."""

    owners: tuple[StationOwner, ...]

    def __init__(self, element_id, section, rule):
        if type(element_id) is not str or not element_id.strip() or "\0" in element_id:
            raise ValueError("explicit element identity required")
        if type(section) is not AmbientFiberSection:
            raise ValueError("AmbientFiberSection required")
        object.__setattr__(
            self,
            "owners",
            tuple(
                StationOwner(
                    element_id, i, xi, AmbientFiberSection(section.layout, section.laws)
                )
                for i, (xi, _) in enumerate(rule)
            ),
        )

    def _state(self, lineage, generation, stations, coordinates):
        coordinates = tuple(map(float, coordinates))
        if not np.isfinite(coordinates).all():
            raise ValueError("nonfinite internal coordinates")
        state = FiberElementState(self, lineage, generation, stations, coordinates, ())
        seal = (
            id(state),
            self,
            lineage,
            generation,
            coordinates,
            tuple((s, s.section, s.blocks) for s in stations),
        )
        object.__setattr__(state, "_seal", seal)
        self.check(state)
        return state

    def initialize(self, coordinates=()):
        stations = tuple(
            o.section.initialize(CommonStationOwner(o.element_id, f"lobatto:{o.station_index}"))
            for o in self.owners
        )
        return self._state(object(), 0, stations, coordinates)

    def check(self, state):
        # Do not reconstruct a new seal from caller-supplied blocks. Check the
        # original issuance roster, before evaluating even the first station.
        if (
            type(state) is not FiberElementState
            or state.owner is not self
            or type(state.generation) is not int
            or state.generation < 0
            or type(state.stations) is not tuple
            or len(state.stations) != len(self.owners)
            or type(state.internal_coordinates) is not tuple
            or len(state._seal) != 6
            or state._seal[0] != id(state)
            or state._seal[1] is not self
            or state._seal[2] is not state.lineage
            or state._seal[3] != state.generation
            or state._seal[4] != state.internal_coordinates
            or len(state._seal[5]) != len(self.owners)
        ):
            raise FiberLineageError("foreign element state or generation seal")
        seen = set()
        for owner, station, sealed in zip(self.owners, state.stations, state._seal[5], strict=True):
            if (
                type(station) is not FiberState
                or station is not sealed[0]
                or station.section is not owner.section
                or station.section is not sealed[1]
                or station.blocks is not sealed[2]
                or len(station.blocks) != len(owner.section.laws)
                or station.owner.element_id != owner.element_id
                or station.owner.station_id != f"lobatto:{owner.station_index}"
                or station.generation != state.generation
            ):
                raise FiberLineageError("foreign station state or material block roster")
            for law, idx, block in zip(
                owner.section.laws, owner.section._partitions(), station.blocks, strict=True
            ):
                owner.section._check(law, idx, block)
                if id(block) in seen:
                    raise FiberLineageError("shared material history block")
                seen.add(id(block))

    def evaluate(self, parent, strains):
        self.check(parent)
        if len(strains) != len(self.owners):
            raise ValueError("one strain vector per station required")
        return tuple(
            o.section.evaluate(old, strain)
            for o, old, strain in zip(self.owners, parent.stations, strains, strict=True)
        )

    def evaluate_point_strains(self, parent, strains):
        """Private extension for signed warping fields outside the 3-row section API.

        Reuses the exact MaterialTrial contract and ordered partitions; returns
        the normal N/My/Mz projection plus each point's algorithmic tangent.
        The common section owns point evaluation, owner checks and revision issuance.
        """
        self.check(parent)
        if len(strains) != len(self.owners):
            raise ValueError("one point strain vector per station required")
        result = []
        for owner, old, strain in zip(self.owners, parent.stations, strains, strict=True):
            section = owner.section
            y, z = section.layout.centroid_loc_yz_m.T
            B = np.column_stack((np.ones(len(y)), z, -y))
            result.append(section._evaluate_point_strains(old, strain, B))
        return tuple(result)

    def adopt(self, current, trial):
        """Check a candidate against caller's current parent; never publish it."""
        self.check(current)
        parent, candidate, results = trial.parent, trial.candidate, trial.station_results
        binding = trial._binding
        if (
            parent is not current
            or len(binding) != 4
            or binding[0] != id(trial)
            or binding[1] is not current
            or binding[2] is not candidate
            or binding[3] is not results
        ):
            raise FiberLineageError("foreign or stale element trial")
        self.check(candidate)
        if (
            candidate.lineage is not current.lineage
            or candidate.generation != current.generation + 1
        ):
            raise FiberLineageError("invalid candidate generation")
        if len(results) != len(current.stations) or any(
            type(r) is not StationTrialRecord or r.parent is not old or r.trial is not new
            for r, old, new in zip(results, current.stations, candidate.stations, strict=True)
        ):
            raise FiberLineageError("invalid station trial binding")
        return candidate

    def complete(self, parent, results, coordinates=()):
        """Only a complete set of exact-parent results can issue a successor snapshot."""
        self.check(parent)
        if len(results) != len(self.owners):
            raise FiberLineageError("incomplete element trial")
        detached = []
        for o, old, result in zip(self.owners, parent.stations, results, strict=True):
            if (
                type(result) is not FiberTrial
                or result.parent is not old
                or result.trial.section is not o.section
            ):
                raise FiberLineageError("foreign station trial lineage")
            detached.append(
                StationTrialRecord(
                    old,
                    result.trial,
                    ArraySnapshot.from_value(result.force_basic, (3,)),
                    ArraySnapshot.from_value(result.tangent_basic, (3, 3)),
                    ArraySnapshot.from_value(result.strain, (len(o.section.layout.fiber_id),)),
                    ArraySnapshot.from_value(result.stress_Pa, (len(o.section.layout.fiber_id),)),
                )
            )
        successor = self._state(
            parent.lineage,
            parent.generation + 1,
            tuple(r.trial for r in detached),
            coordinates,
        )
        return successor, tuple(detached)
