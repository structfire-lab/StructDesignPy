"""Read-only bridge to an actual caller-held element station state.

Not a global accepted-root authority: the caller supplies the current root. No
constitutive evaluation, new material owner, or persistent state is issued here.
"""

from dataclasses import dataclass
from math import isfinite

from ..elements.fiber_corotational import FiberCorotationalElement
from ..elements.fiber_corotational import FiberElementState as CorotationalState
from ..elements.fiber_history import FiberElementState, StationHistory


@dataclass(frozen=True, slots=True, eq=False, init=False)
class StationBinding:
    """Bind an exact in-process state and its ordered fibre geometry."""

    _history: StationHistory | FiberCorotationalElement
    _parent: FiberElementState | CorotationalState
    _index: int

    @classmethod
    def capture(cls, history, current, station_index):
        if type(history) is StationHistory and type(current) is FiberElementState:
            history.check(current)
            xi = tuple(owner.xi for owner in history.owners)
        elif (type(history) is FiberCorotationalElement and type(current) is CorotationalState
              and current.element is history):
            current.__post_init__()
            xi = tuple(position for position, _ in history.rule)
        else:
            raise ValueError("actual station history and element state required")
        if type(station_index) is not int or not 0 <= station_index < len(xi):
            raise ValueError("invalid station index")
        if not isfinite(xi[station_index]) or not 0 <= xi[station_index] <= 1:
            raise ValueError("invalid station reference coordinate")
        station = current.stations[station_index]
        if len(station.blocks) != len(station.section.laws):
            raise ValueError("incomplete station material roster")
        partitions = station.section._partitions()
        for index, block in enumerate(station.blocks):
            station.section._check(station.section.laws[index], partitions[index], block)
            if (block.owner is None or block.owner.station is not station.owner
                    or block.owner.block_index != index or block.generation != station.generation
                    or block._station_revision is not station._revision):
                raise ValueError("station material ownership mismatch")
        result = object.__new__(cls)
        object.__setattr__(result, "_history", history)
        object.__setattr__(result, "_parent", current)
        object.__setattr__(result, "_index", station_index)
        return result

    def describe(self, history, current):
        """Detached labels and geometry only; equal labels cannot replace the owner."""
        if history is not self._history or current is not self._parent:
            raise ValueError("foreign or stale station parent")
        self.capture(history, current, self._index)
        station = current.stations[self._index]
        layout = station.section.layout
        xi = (history.owners[self._index].xi if type(history) is StationHistory
              else history.rule[self._index][0])
        return {
            "element_id": station.owner.element_id,
            "station_id": station.owner.station_id,
            "station_index": self._index,
            "xi": float(xi),
            "generation": current.generation,
            "fiber_id": list(layout.fiber_id),
            "source_fiber_id": layout.source_fiber_id.tolist(),
            "centroid_loc_yz_m": layout.centroid_loc_yz_m.tolist(),
            "area_m2": layout.area_m2.tolist(),
            "material_index": layout.material_index.tolist(),
            "authority": "CALLER_CURRENT_ELEMENT_STATE_ONLY",
        }
