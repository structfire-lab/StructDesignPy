"""Shared mixed material publication, independent of the dense or sparse search."""
from contextlib import contextmanager
from dataclasses import dataclass
from threading import RLock

import numpy as np

from structdesignpy.core.element_inputs import exact_real, real_array
from structdesignpy.core.dof import Dof
from structdesignpy.elements.corotational3d import _skew
from structdesignpy.elements.fiber_alpha_load import accept_loaded_alpha_trial
from structdesignpy.elements.fiber_corotational import FiberCorotationalElement, FiberElementTrial
from structdesignpy.elements.stateful import (
    BowingMemberLoad, FiberBowingAdapter, ResponseBasis, StatefulResponse,
)
from structdesignpy.sections.station_binding import StationBinding

from .adapter import LoadPattern
from .finite_constraint_chart import FiniteConstraintChart
from .member_load import MemberLoad
from .request import GlobalRootView


class ChartEquilibriumError(RuntimeError):
    """Fixed-target chart search or acceptance failed."""


@contextmanager
def exclusive_advance(session):
    """Serialize other threads and reject recursive publication before any mutation.

    RLock alone permits a callback to enter advance on the same thread. Read-only
    inspection retains its existing lock; only the publication operation is guarded.
    """
    with session._lock:
        if session._advancing:
            raise RuntimeError('reentrant session advance')
        session._advancing = True
        try:
            yield
        finally:
            session._advancing = False


@dataclass(frozen=True, slots=True, eq=False)
class MechanicalMember:
    element_id: str
    nodes: tuple[str, str]
    section_revision: str
    element: FiberCorotationalElement | FiberBowingAdapter

    def __post_init__(self):
        for value in (self.element_id, self.section_revision):
            if type(value) is not str or not value or value.strip() != value or '\0' in value:
                raise ValueError('explicit occurrence and section identity required')
        if (type(self.nodes) is not tuple or len(self.nodes) != 2
                or any(type(n) is not str or not n for n in self.nodes)
                or self.nodes[0] == self.nodes[1]
                or type(self.element) not in (FiberCorotationalElement, FiberBowingAdapter)):
            raise ValueError('exact six-coordinate fiber occurrence required')
        if type(self.element) is FiberBowingAdapter:
            if type(self.element.member_load) is not BowingMemberLoad:
                raise ValueError('explicit typed Bowing member load required')
            self.element.validate_occurrence(self.element_id, self.nodes, self.section_revision)

    @property
    def material_owner(self):
        return (self.element.element.history if type(self.element) is FiberBowingAdapter
                else self.element)


@dataclass(frozen=True, slots=True, eq=False)
class MixedPoint:
    chart: FiniteConstraintChart
    generation: int
    factor: float | None
    specialized_states: tuple
    mechanical_states: tuple
    parent: 'MixedPoint | None'
    actions: object | None
    scaled_residual_inf: float | None
    evaluations: int


def _mechanical_chart(response):
    """Invert the installed spatial-left transport; not averaging a tangent."""
    derivative = response.tangent.copy()
    for block in (slice(3, 6), slice(9, 12)):
        derivative[block, block] += 0.5 * _skew(response.force[block])
    return derivative


class MixedSessionBase:
    """One mixed root; no external adoption of detached child trials."""

    def __init__(self, anchor, loads, mechanical, *, fixed_nodal=(), reference_nodal=(),
                 reduced_scales, energy_scale_J):
        if type(anchor) is not FiniteConstraintChart:
            raise ValueError('exact finite constraint chart required')
        self._loads = tuple(loads)
        specialized = anchor.graph.members
        if len(self._loads) != len(specialized) or any(
            type(load) is not MemberLoad or load.roster is not member
            for load, member in zip(self._loads, specialized, strict=True)
        ):
            raise ValueError('exact specialized load roster required')
        self._members = tuple(mechanical)
        if not self._members or any(type(m) is not MechanicalMember for m in self._members):
            raise ValueError('nonempty mechanical roster required')
        ids = [m.definition.element_id for m in specialized]
        ids.extend(m.element_id for m in self._members)
        if len(set(ids)) != len(ids):
            raise ValueError('duplicate mixed member identity')
        if len({id(m.material_owner) for m in self._members}) != len(self._members):
            raise ValueError('duplicate mechanical element instance')
        for node in anchor.node_indices:
            count = sum(k.node_id == node and k.dof in (Dof.RX, Dof.RY, Dof.RZ)
                        for k in anchor.free_keys)
            if count == 2:
                raise ValueError('two-axis finite rotational support unsupported')
        self._indices = []
        for m in self._members:
            if any(n not in anchor.node_indices for n in m.nodes):
                raise ValueError('mechanical member outside existing chart')
            if tuple(anchor.poses[n].reference_position_m for n in m.nodes) != (
                m.element.reference_endpoints_m
            ):
                raise ValueError('mechanical reference endpoints mismatch')
            self._indices.append(tuple(i for n in m.nodes for i in anchor.node_indices[n]))
        self._indices = tuple(self._indices)
        self._scale = real_array(reduced_scales, (len(anchor.free_keys),))
        self._energy = exact_real(energy_scale_J, 'energy_scale_J')
        if np.min(self._scale) <= 0 or self._energy <= 0:
            raise ValueError('positive work scales required')

        def nodal(entries):
            out = {}
            for node, values in entries:
                if node not in anchor.node_indices or node in out:
                    raise ValueError('duplicate or foreign nodal force')
                out[node] = tuple(real_array(values, (3,)))
            return tuple(out.items())

        self._fixed, self._reference = nodal(fixed_nodal), nodal(reference_nodal)
        seven = tuple(m.element.initialize_state() for m in specialized)
        six = tuple(m.element.initialize_state(m.element_id) for m in self._members)
        self._point = MixedPoint(anchor, 0, None, seven, six, None, None, None, 0)
        self._root = GlobalRootView(self._point, anchor.graph, seven)
        self._request = None
        self._serial = 0
        self._lock = RLock()
        self._advancing = False

    @property
    def current(self):
        with self._lock:
            return self._point if self._point.generation else None

    def current_root_view(self):
        with self._lock:
            return self._root

    def current_request(self):
        with self._lock:
            return self._request

    def _require(self, parent, factor):
        if parent is not self.current:
            raise ValueError('stale or foreign mixed parent')
        factor = exact_real(factor, 'factor')
        if parent is None and factor != 0.:
            raise ValueError('fixed-load equilibrium must precede targets')
        return factor

    def _mechanical_trials(self, chart, factor):
        old = self._point
        trials = []
        for member, parent in zip(self._members, old.mechanical_states, strict=True):
            poses = tuple(chart.poses[node] for node in member.nodes)
            if type(member.element) is FiberBowingAdapter:
                trial = member.element.probe(parent, poses, factor)
                if (type(trial) is not StatefulResponse or trial.parent is not parent
                        or trial.candidate.generation != old.generation + 1
                        or trial.basis is not ResponseBasis.NET
                        or trial.load_binding is not member.element.member_load
                        or trial.load_factor != factor
                        or any(a is not b for a, b in zip(trial.poses, poses, strict=True))):
                    raise ValueError('foreign mechanical NET trial')
                member.element.validate_state(member.element_id, trial.candidate)
                real_array(trial.load_derivative, (12,))
            else:
                trial = member.element.evaluate(*poses, parent)
                if (type(trial) is not FiberElementTrial or trial.parent is not parent
                        or trial.trial.generation != old.generation + 1):
                    raise ValueError('foreign mechanical material trial')
            trials.append(trial)
        return tuple(trials)

    def inspect_trial(self, increments, factor, *, parent):
        """Detached inspection; never issues a publishable capability."""
        with exclusive_advance(self):
            factor = self._require(parent, factor)
            return self._probe(real_array(increments, self._scale.shape), factor)

    def advance(self, factor, *, parent, evaluations=200):
        """Bounded fixed-load target search, then publish the complete mixed roster."""
        with exclusive_advance(self):
            factor = self._require(parent, factor)
            if type(evaluations) is not int or evaluations < 1:
                raise ValueError('positive evaluation budget required')
            old = self._point
            actions, count = self._search(factor, evaluations)
            norm = float(np.linalg.norm(actions.reduced_residual*self._scale/self._energy,
                                        np.inf))
            if not np.isfinite(norm) or norm > 1e-10:
                raise ChartEquilibriumError('mixed residual rejected')
            self._check_rank(actions)
            # Both kinds of local children are detached. No partial publication.
            seven = []
            for trial, previous in zip(actions.specialized.actions.trials,
                                       old.specialized_states, strict=True):
                element = trial.roster.element
                if trial.parent is not previous:
                    raise ValueError('specialized trial parent mismatch')
                child = (accept_loaded_alpha_trial(element, previous, trial.child)
                         if type(trial.pattern) is LoadPattern
                         else element.accept_trial(previous, trial.child))
                seven.append(child)
            six = tuple(t.candidate if type(t) is StatefulResponse else t.trial
                        for t in actions.mechanical_trials)
            if any(s.generation != old.generation + 1 for s in (*seven, *six)):
                raise ValueError('mixed generation mismatch')
            point = MixedPoint(actions.chart, old.generation+1, factor, tuple(seven), six,
                               parent, actions, norm, count)
            view = GlobalRootView(point, actions.chart.graph, point.specialized_states)
            self._point, self._root = point, view
            return point

    def _check_rank(self, actions):
        scaled = (self._scale[:, None]*actions.reduced_chart_derivative
                  * self._scale[None, :])/self._energy
        if not np.isfinite(scaled).all():
            raise ChartEquilibriumError('nonfinite mixed derivative')
        singular = np.linalg.svd(scaled, compute_uv=False)
        if singular[-1] <= 64*np.finfo(float).eps*len(singular)*singular[0]:
            raise ChartEquilibriumError('mixed derivative rank rejected')

    def station(self, point, element_id, station_index):
        with self._lock:
            if point is None or point is not self.current:
                raise ValueError('current mixed publication required')
            for member, state in zip(self._members, point.mechanical_states, strict=True):
                if member.element_id == element_id:
                    owner = member.material_owner
                    break
            else:
                for member, state in zip(point.chart.graph.members,
                                         point.specialized_states, strict=True):
                    if member.definition.element_id == element_id:
                        owner = member.element.history
                        break
                else:
                    raise ValueError('foreign mixed element')
            binding = StationBinding.capture(owner, state, station_index)
            data = binding.describe(owner, state)
            if data['generation'] != point.generation:
                raise ValueError('mixed station generation mismatch')
            return dict(station=data, global_generation=point.generation,
                        status='MIXED_CHART_RESEARCH_READ_ONLY', high_temperature='LOCKED')
