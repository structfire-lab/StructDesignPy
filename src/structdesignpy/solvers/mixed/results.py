"""Detached mixed equilibrium body; no FireExchange or research dependency."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from structdesignpy.core.dof import Dof
from structdesignpy.elements.fiber_corotational import FiberElementTrial
from structdesignpy.elements.stateful import ResponseBasis, StatefulResponse
from structdesignpy.sections.station_binding import StationBinding

from .publication import MixedPoint
from .sparse_block_session import BlockActions, SparseBlockMixedSession

EQUILIBRIUM = 'fireexchange.ambient-equilibrium/0.1'
STATUS = 'RESEARCH_RESULT_NOT_EXECUTION_ADMISSION'


def _coordinate(key):
    return dict(node_id=key.node_id, dof=key.dof.name, rate_owner=key.rate_owner,
                owner_kind=None if key.owner_kind is None else key.owner_kind.value,
                field_identity=key.field_identity, units=list(key.units),
                conjugate=key.conjugate)


def _source_rows(extra=()):
    from structdesignpy.elements import (fiber_alpha_compatible, fiber_alpha_load, fiber_bowing,
                                     fiber_bowing_load, fiber_corotational, fiber_warping, stateful)
    from structdesignpy.sections import station_binding
    modules = (fiber_alpha_compatible, fiber_alpha_load, fiber_bowing, fiber_bowing_load,
               fiber_corotational, fiber_warping, stateful, station_binding)
    entries = {module.__name__: sha256(Path(module.__file__).read_bytes()).hexdigest()
               for module in modules}
    for path in Path(__file__).parent.glob('*.py'):
        entries['structdesignpy.solvers.mixed/' + path.name] = sha256(path.read_bytes()).hexdigest()
    entries.update(extra)
    return [dict(name=name, sha256=value) for name, value in sorted(entries.items())]


def _current(session, point):
    if (type(session) is not SparseBlockMixedSession or type(point) is not MixedPoint
            or session._advancing or session.current is not point or point.generation < 1
            or type(point.actions) is not BlockActions):
        raise ValueError('current accepted sparse mixed root required')
    a = point.actions
    request = a.specialized.request
    root = session.current_root_view()
    previous = request.root_view.root
    if (root.root is not point or root.parents is not point.specialized_states
            or root.graph is not point.chart.graph or a.chart is not point.chart
            or request.chart is not point.chart or request.factor != point.factor
            or request.request_id != point.chart.chart_id
            or request.root_view.graph is not root.graph
            or request.loads is not session._loads
            or request.fixed_nodal_forces_N is not session._fixed
            or request.reference_nodal_forces_N is not session._reference
            or type(previous) is not MixedPoint or previous.generation != point.generation-1
            or request.root_view.parents is not previous.specialized_states
            or (point.generation == 1 and (point.parent is not None or point.factor != 0.))
            or (point.generation > 1 and previous is not point.parent)):
        raise ValueError('accepted result lineage lost')
    return a, previous


def _stations(owner, state, element_id):
    ids = []
    for i in range(len(state.stations)):
        binding = StationBinding.capture(owner, state, i)
        row = binding.describe(owner, state)
        if row['generation'] != state.generation or row['element_id'] != element_id:
            raise ValueError('foreign station in accepted result')
        ids.append(row['station_id'])
    return ids


def _equilibrium_body(session, point, run_id):
    a, previous = _current(session, point)
    chart = point.chart
    keys = chart.graph.keys
    n = len(keys)
    nodal = np.zeros(n)
    fixed, reference = dict(session._fixed), dict(session._reference)
    for node in fixed.keys() | reference.keys():
        nodal[list(chart.node_indices[node][:3])] = (
            np.asarray(fixed.get(node, np.zeros(3)))
            + point.factor*np.asarray(reference.get(node, np.zeros(3))))
    if not np.array_equal(nodal, a.specialized.actions.nodal_force):
        raise ValueError('accepted nodal roster mismatch')
    raw = -nodal.copy()
    members = []

    def add(element_id, revision, nodes, indices, basis, values, station_ids):
        raw[list(indices)] += values
        members.append(dict(element_id=element_id, section_revision=revision, nodes=list(nodes),
                            indices=list(map(int, indices)), basis=basis, actions=values.tolist(),
                            station_ids=station_ids))

    for m, t, p, c, load in zip(chart.graph.members, a.specialized.actions.trials,
                                previous.specialized_states, point.specialized_states,
                                session._loads, strict=True):
        if (t.roster is not m or t.parent is not p or t.candidate is not c
                or t.child.parent is not p or t.pattern is not load.pattern
                or t.factor != point.factor or t.request_id != chart.chart_id
                or t.convention != load.convention or c.generation != point.generation
                or p.generation != previous.generation
                or any(x is not chart.poses[node] for x, node in zip(t.poses, m.nodes, strict=True))
                or t.scalars_per_m != tuple(chart.scalar_values[k] for k in m.scalar_keys)):
            raise ValueError('specialized result child roster lost')
        owner = m.element.history
        owner.check(p)
        add(m.definition.element_id, m.section_revision, m.nodes,
            chart.graph.member_indices[m.definition.element_id], t.convention,
            t.residual, _stations(owner, c, m.definition.element_id))
    for m, idx, t, p, c in zip(session._members, session._indices, a.mechanical_trials,
                                previous.mechanical_states, point.mechanical_states, strict=True):
        if (t.parent is not p or c.generation != point.generation
                or p.generation != previous.generation):
            raise ValueError('mechanical result parent lost')
        if type(t) is StatefulResponse:
            if (t.candidate is not c or t.basis is not ResponseBasis.NET
                    or t.load_factor != point.factor or t.load_binding is not m.element.member_load
                    or any(x is not chart.poses[node]
                           for x, node in zip(t.poses, m.nodes, strict=True))):
                raise ValueError('mechanical NET result child lost')
            m.element.validate_state(m.element_id, p)
            basis = 'NET'
        elif type(t) is FiberElementTrial:
            if t.trial is not c or c.element is not m.element or p.element is not m.element:
                raise ValueError('mechanical result child lost')
            t.__post_init__()
            basis = 'INTERNAL'
        else:
            raise ValueError('unknown accepted mechanical result')
        add(m.element_id, m.section_revision, m.nodes, idx, basis, t.spatial.force,
            _stations(m.material_owner, c, m.element_id))
    if not np.array_equal(raw, a.raw_residual):
        raise ValueError('accepted NET scatter mismatch')
    from .sparse_constraints import scipy_csr
    reduced = scipy_csr(chart.projection).T @ raw
    norm = float(np.linalg.norm(reduced*session._scale/session._energy, np.inf))
    if (not np.array_equal(reduced, a.reduced_residual) or not np.isfinite(norm)
            or norm != point.scaled_residual_inf or norm > 1e-10):
        raise ValueError('accepted equilibrium result lost')
    linked = {node for edge in chart.edges for node in (edge.master, edge.slave)}
    # Mechanical DOFs with no admissible affine variation and no finite link incidence.
    # Raw residual elsewhere includes constraint transfer and is NOT a support reaction.
    supports = [dict(index=i, value=float(raw[i])) for i, key in enumerate(keys)
                if key.dof is not Dof.W and key.node_id not in linked
                and chart.affine_projection.indptr[i] == chart.affine_projection.indptr[i+1]]
    nodes = [dict(node_id=node, reference_position_m=list(p.reference_position_m),
                  displacement_m=list(p.displacement_m), rotation_rows=p.rotation.tolist())
             for node, p in sorted(chart.poses.items())]
    return dict(
        schema=EQUILIBRIUM, status=STATUS, high_temperature='LOCKED', run_id=run_id,
        chart_id=chart.chart_id, generation=point.generation,
        parent_chart_id=None if point.parent is None else point.parent.chart.chart_id,
        factor=point.factor, source_revisions=_source_rows(),
        coordinates=[_coordinate(k) for k in keys],
        free_indices=[keys.index(k) for k in chart.free_keys], nodes=nodes,
        warping=[dict(index=i, value_per_m=float(chart.scalar_values[k]))
                 for i, k in enumerate(keys) if k.dof is Dof.W],
        members=members, nodal_applied=nodal.tolist(), raw_net=raw.tolist(),
        reduced_net=reduced.tolist(), direct_support_reactions=supports,
        constraint_edges=[dict(master=e.master, slave=e.slave) for e in chart.edges],
        reduced_work_scales=session._scale.tolist(), energy_scale_J=session._energy,
        residual_metric='CHART_SCALED_INFINITY', normalized_residual=norm,
        evaluations=point.evaluations)


def equilibrium_body(session, point, *, run_id):
    """Capture current root only. Return a detached JSON-compatible body."""
    if type(session) is not SparseBlockMixedSession:
        raise ValueError('exact sparse block session required')
    if type(run_id) is not str or not run_id or run_id.strip() != run_id or '\0' in run_id:
        raise ValueError('explicit run identity required')
    with session._lock:
        return _equilibrium_body(session, point, run_id)
