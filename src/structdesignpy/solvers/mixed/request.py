"""Detached request and root identities shared by mixed chart consumers."""
from dataclasses import dataclass

from structdesignpy.core.element_inputs import real_array

from .finite_constraint_chart import FiniteConstraintChart


@dataclass(frozen=True, slots=True, eq=False)
class GlobalRootView:
    """External root capability and ordered current parents, not issued here."""

    root: object
    graph: object
    parents: tuple


@dataclass(frozen=True, slots=True, eq=False)
class GlobalNetRequest:
    """External request capability, bound to the exact current root and chart."""

    root_view: GlobalRootView
    request_id: str
    chart: FiniteConstraintChart
    loads: tuple
    factor: float
    fixed_nodal_forces_N: tuple
    reference_nodal_forces_N: tuple


def _require_current(owner, request):
    # This protocol is a proposed integration boundary, not a security token.
    if (type(request) is not GlobalNetRequest or type(request.root_view) is not GlobalRootView
            or owner.current_root_view() is not request.root_view
            or owner.current_request() is not request):
        raise ValueError('foreign or stale global root/request')


def _nodal(chart, entries):
    result = {}
    if type(entries) is not tuple:
        raise ValueError('immutable ordered nodal entries required')
    for node, force in entries:
        if node in result or node not in chart.node_indices or type(force) is not tuple:
            raise ValueError('duplicate, foreign or mutable nodal force target')
        result[node] = real_array(force, (3,))
    return result
