"""Occurrence-bound specialized dead-load union."""
from dataclasses import dataclass

from structdesignpy.elements.fiber_alpha_compatible import CompatibleAlphaFiberFrame3D
from structdesignpy.elements.fiber_warping import WarpingFiberFrame3D

from .adapter import LoadPattern
from .coordinate_graph import MemberRoster
from .twist_rate_load import TwistLoadPattern

LoadUnion = LoadPattern | TwistLoadPattern | None


@dataclass(frozen=True, slots=True, eq=False)
class MemberLoad:
    """Explicit occurrence, revision and load convention; None means INTERNAL only."""

    roster: MemberRoster
    section_revision: str
    pattern: LoadUnion

    def __post_init__(self):
        if type(self.roster) is not MemberRoster or type(self.section_revision) is not str:
            raise ValueError('exact member and section revision required')
        if self.section_revision != self.roster.section_revision:
            raise ValueError('stale member or section revision')
        element = self.roster.element
        if self.pattern is None:
            return
        if type(element) is CompatibleAlphaFiberFrame3D and type(self.pattern) is LoadPattern:
            return
        if type(element) is WarpingFiberFrame3D and type(self.pattern) is TwistLoadPattern:
            for line in (self.pattern.fixed, self.pattern.reference):
                line.offset(element)
            return
        raise ValueError('load union does not match exact member kind')

    @property
    def convention(self):
        return 'INTERNAL' if self.pattern is None else 'NET'
