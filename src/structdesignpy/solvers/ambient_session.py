"""Installable ambient six-DOF research session; no research package dependency.

A root is an in-process receipt, not a material checkpoint. Only the existing
spatial Newton driver may publish a material generation. No eigen or hot admission.
"""

from dataclasses import dataclass
from hashlib import sha256
from math import fsum, hypot, isfinite
from pathlib import Path
from threading import RLock

import numpy as np

from structdesignpy.core._immutable import _immutable_array
from ..core.element_inputs import exact_real
from structdesignpy.core import Dof
from ..elements.fiber_corotational import FiberCorotationalElement
from ..elements.stateful import (
    _STATEFUL_ADAPTER_TYPES,
    FiberBowingAdapter,
    FiberForceBasedAdapter,
)
from ..sections.station_binding import StationBinding
from . import spatial_nonlinear as solver
from .spatial_control import _SpatialControls


@dataclass(frozen=True, slots=True, eq=False)
class AmbientStep:
    """Public receipt of one accepted step; no externally constructible state authority."""

    generation: int
    factor: float
    parent: 'AmbientStep | None'
    normalized_residual: float


class AmbientSession:
    """Single-target fixed-plus-proportional ambient material equilibrium candidate.

    Supports actual six-coordinate material models with one-level rigid links. General
    mixed independent W coordinates remain in the research adapter. A session owns
    its solver authority and is not a persistent restart or execution authorization.
    """

    def __init__(self, model, reference_loads, *, run_id, fixed_loads=(), control_loads=None,
                 force_scale_N, length_scale_m):
        if (type(model) is not solver.SpatialModel or not model._history_elements
                or any(row is not None for row in model._warp_rows)
                or any(type(m.element) not in (FiberCorotationalElement, *_STATEFUL_ADAPTER_TYPES)
                       for _, group in model._groups for m in group)):
            raise ValueError('six-DOF material members required')
        if any(type(m.element) is FiberBowingAdapter and m.element.reference_load is not None
               for _, group in model._groups for m in group):
            raise ValueError('typed Bowing member load required; legacy load unsupported')
        if not model._free_columns:
            raise ValueError('at least one free coordinate required')
        if type(run_id) is not str or not run_id or run_id.strip() != run_id or '\0' in run_id:
            raise ValueError('explicit run identity required')
        force = exact_real(force_scale_N, 'force_scale_N')
        length = exact_real(length_scale_m, 'length_scale_m')
        if min(force, length) <= 0 or not isfinite(force*length) or force*length == 0:
            raise ValueError('positive finite work scale required')
        self._model = model
        self._run_id = run_id
        self._scales = dict(force_scale_N=force, length_scale_m=length)
        self._reference = _immutable_array(solver._dead_load_vector(model, reference_loads),
                                           np.float64)
        fixed = solver._fixed_load_vector(model, fixed_loads)
        self._fixed = None if fixed is None else _immutable_array(fixed, np.float64)
        if control_loads is not None and model._has_proportional_member_load:
            raise ValueError("changing the nodal pattern requires fixed member loads")
        self._control_reference = (
            None if control_loads is None else _immutable_array(
                solver._dead_load_vector(model, control_loads), np.float64
            )
        )
        self._control_started = False
        self._authority = solver._MaterialAuthority(model.initial_state())
        self._actual = None
        self._current = None
        self._lock = RLock()
        self._advancing = False
        self._failed = False
        sources = [Path(__file__), Path(solver.__file__)]
        if any(type(e) is FiberForceBasedAdapter for e in model._history_elements.values()):
            elements = Path(__file__).parents[1] / "elements"
            sources.extend(elements / name for name in ("stateful.py", "fiber_force_based.py"))
        if model._bindings:
            sources.append(Path(__file__).parents[1] / "results" / "rigid_result.py")
        self._sources = tuple((p.name, sha256(p.read_bytes()).hexdigest()) for p in sources)

    @property
    def current(self):
        with self._lock:
            return self._current

    def _require(self, step):
        if self._failed:
            raise RuntimeError('session publication failure; discard session')
        if step is not self._current:
            raise ValueError('stale or foreign ambient step')
        if self._actual is not None and self._actual.state is not self._authority.current:
            raise RuntimeError('solver publication mismatch')

    def _require_advance(self, parent, max_iterations):
        if self._advancing:
            raise RuntimeError('reentrant session advance')
        self._require(parent)
        if type(max_iterations) is not int or not 1 <= max_iterations <= 30:
            raise ValueError('one to thirty Newton iterations required')

    def _advance_target(self, parent, authority, reference, fixed, solve):
        origin = authority.current
        self._advancing = True
        try:
            actual, factor = solve(origin)
            state = actual.state
            rec = state.material_record
            generation = 1 if parent is None else parent.generation + 1
            if (
                state is not authority.current or rec is None
                or state.material_history.generation != generation
                or rec.step != generation or rec.load_factor != factor
                or rec.reference_nodal_load != reference.tobytes()
                or rec.fixed_nodal_load != (None if fixed is None else fixed.tobytes())
                or not np.array_equal(rec.residual, actual.residual)
                or len(rec.member_actions) != len(self._model._history_elements)
            ):
                raise RuntimeError('solver publication mismatch')
            step = AmbientStep(generation, factor, parent, actual.normalized_residual_history[-1])
        except BaseException as exc:
            if authority is self._authority and authority.current is not origin:
                self._failed = True
                self._current = None
                raise RuntimeError('unexpected backend publication; discard session') from exc
            authority.active = None
            raise
        finally:
            self._advancing = False
        self._authority, self._reference, self._fixed = authority, reference, fixed
        self._actual, self._current = actual, step
        return step

    def advance(self, factor, *, parent, max_iterations=30):
        """Publish one converged load target and preserve the parent on rejection."""
        with self._lock:
            self._require_advance(parent, max_iterations)
            factor = exact_real(factor, 'factor')
            if parent is None and factor != 0.:
                raise ValueError('fixed-load equilibrium must precede targets')
            reference, fixed, authority = self._reference, self._fixed, self._authority

            def solve(origin):
                return solver._solve_spatial_target(
                    self._model, solver._combined_load(fixed, reference, factor),
                    origin, load_factor=factor, reference_load=reference,
                    fixed_load=fixed, authority=authority, max_iterations=max_iterations,
                    **self._scales,
                ), factor

            return self._advance_target(parent, authority, reference, fixed, solve)

    def advance_displacement(self, node, component, target_m, *, parent, max_iterations=30):
        """Continue the current ambient XY receipt at an absolute translation target.

        A declared control_loads pattern starts once from the exact gravity parent.
        The previously accepted total nodal load becomes the fixed load for this phase.
        A failed first displacement target preserves the original load path.
        """
        with self._lock:
            self._require_advance(parent, max_iterations)
            if not self._model.planar_xy or parent is None:
                raise ValueError("displacement control requires an accepted ambient XY parent")
            target = exact_real(target_m, "target_m")
            reference, fixed, authority = self._reference, self._fixed, self._authority
            start = parent.factor
            switching = self._control_reference is not None and not self._control_started
            if switching:
                fixed = _immutable_array(solver._combined_load(fixed, reference, start), np.float64)
                reference = self._control_reference
                authority = solver._MaterialAuthority(authority.current)
                start = 0.0
            controls = _SpatialControls(
                self._model, (), max_iterations=max_iterations, fixed_loads=(),
                load_vectors=(reference, fixed), **self._scales,
            )
            controls.authority = authority
            index = controls.displacement_index(node, component)

            def solve(origin):
                point = controls.restart(origin, start)
                point, result = controls.displacement_target(point, index, target / controls.length)
                model = self._model
                raw = point.full_residual
                projection, _ = model._reduction(point.state, raw)
                retained_net = projection.T @ raw
                applied = solver._combined_load(fixed, reference, result.load_factor)
                _, _, norm = self._measure(retained_net, applied)
                if norm > solver._EQUILIBRIUM_RTOL:
                    raise solver.SpatialEquilibriumError(
                        "controlled state failed ambient work norm"
                    )
                _, result = controls.accept(point, result)
                actual = solver.SpatialResult(
                    result.state, _immutable_array(raw, np.float64),
                    _immutable_array(retained_net[list(model._fixed_columns)], np.float64),
                    (norm,), ("displacement_control",),
                )
                return actual, result.load_factor

            step = self._advance_target(parent, authority, reference, fixed, solve)
            self._control_started |= switching
            return step

    def _station(self, element_id, index):
        model = self._model
        if element_id not in model._history_elements:
            raise ValueError('foreign material element')
        element = model._history_elements[element_id]
        owner = element if type(element) is FiberCorotationalElement else element.element.history
        state = self._actual.state.material_history.elements[element_id]
        binding = StationBinding.capture(owner, state, index)
        return binding.describe(owner, state)

    def station(self, step, element_id, station_index):
        """Detached current station geometry without a constitutive re-evaluation."""
        with self._lock:
            self._require(step)
            if step is None:
                raise ValueError('published equilibrium required')
            return self._station(element_id, station_index)

    def force_based_member(self, step, element_id, *, cuts=()):
        """Read one current XY force-based member in ordered reference coordinates.

        The cut fractions run from end i to end j. Section V derives from the
        reference section moment field. Chord PDelta shear is reported separately.
        Global end actions retain the accepted INTERNAL/NET assembly basis.
        """
        with self._lock:
            self._require(step)
            if step is None:
                raise ValueError("published equilibrium required")
            model = self._model
            adapter = model._history_elements.get(element_id)
            if type(adapter) is not FiberForceBasedAdapter:
                raise ValueError("registered XY force-based member required")
            state = self._actual.state
            record = state.material_record
            action = next(row for row in record.member_actions if row.element_id == element_id)
            local = state.material_history.elements[element_id]
            if record.step != step.generation or local.generation != step.generation:
                raise RuntimeError("force-based result generation mismatch")
            element = adapter.element
            basic, deformation = element._accepted_section_data(local)
            binding = adapter.load_binding
            load = None if binding is None else binding.at(record.load_factor)
            ends = adapter.reference_endpoints_m
            x = (np.asarray(ends[1]) - ends[0]) / element.length_m
            y = np.array([-x[1], x[0], 0.0])
            cuts = tuple(cuts)

            def section_actions(xi):
                n, v, m = element._section_actions(basic, load, xi)
                return dict(xi=float(xi), x_m=float(xi)*element.length_m, N_N=n, V_N=v, M_Nm=m)

            stations = []
            for index, ((xi, weight), strains) in enumerate(
                zip(element.rule, deformation, strict=True)
            ):
                station = self._station(element_id, index)
                station.update(section_actions(xi), weight=float(weight),
                               axial_strain=float(strains[0]), curvature_per_m=float(strains[1]))
                stations.append(station)
            return dict(
                run_id=self._run_id, generation=step.generation, factor=step.factor,
                element_id=element_id, nodes=list(action.nodes),
                section_revision=action.section_revision,
                reference_endpoints_m=list(map(list, ends)),
                local_axes_global=[x.tolist(), y.tolist(), [0.0, 0.0, 1.0]],
                length_m=element.length_m,
                materials=[dict(law=m.identity.law, version=m.identity.version,
                                parameters=m.identity.parameters) for m in element.section.laws],
                end_action_basis=action.basis.name, end_actions_global=list(action.actions),
                geometric_shear_N=(
                    float(y @ action.actions[:3] - (basic[1] + basic[2])/element.length_m)
                    if adapter.pdelta else 0.0
                ),
                stations=stations, cuts=[section_actions(xi) for xi in cuts],
            )

    def result(self, step):
        """Detached JSON-ready result; never a state or stiffness admission token."""
        with self._lock:
            self._require(step)
            if step is None:
                raise ValueError('published equilibrium required')
            return self._describe(step)

    def _measure(self, retained_net, applied):
        model = self._model
        coordinate_scales = np.ones(model.dofs.n_total)
        coordinate_scales[model._spatial_rows[:, :3]] = self._scales['length_scale_m']
        work = self._scales['force_scale_N']*self._scales['length_scale_m']
        actual_work = hypot(*(applied*coordinate_scales))
        if actual_work:
            work = min(work, actual_work)
        free = [model._retained[i] for i in model._free_columns]
        scales = coordinate_scales[free]
        reduced = retained_net[list(model._free_columns)]
        norm = float(np.linalg.norm((scales/work)*reduced))
        return work, scales, norm

    def _describe(self, step):
        model, actual = self._model, self._actual
        state, record = actual.state, actual.state.material_record
        coordinates = [dict(node_id=n, dof=d.name, units=['m', 'N'] if d < Dof.RX
                            else ['rad', 'N m']) for n in model.dofs.node_ids
                       for d in model.dofs.active_dofs_by_node[n]]
        n = len(coordinates)
        applied = solver._combined_load(self._fixed, self._reference, step.factor)
        scatter = [[] for _ in range(n)]
        members = []
        roster = tuple(m for _, group in model._groups for m in group)
        for member, action in zip(roster, record.member_actions, strict=True):
            if (action.element_id != member.element_id or action.nodes != member.nodes
                    or action.section_revision != member.section_revision
                    or action.basis is not (member.element.basis
                                            if type(member.element) in _STATEFUL_ADAPTER_TYPES
                                            else solver.ResponseBasis.INTERNAL)):
                raise ValueError('accepted member roster mismatch')
            indices = tuple(model.dofs.index(node, d) for node in member.nodes
                            for d in model.dofs.active_dofs_by_node[node])
            if action.indices != indices:
                raise ValueError('accepted member coordinate mismatch')
            for i, value in zip(indices, action.actions, strict=True):
                scatter[i].append(value)
            local = state.material_history.elements[member.element_id]
            station_ids = [self._station(member.element_id, i)['station_id']
                           for i in range(len(local.stations))]
            members.append(dict(element_id=member.element_id, nodes=list(member.nodes),
                                section_revision=member.section_revision, indices=list(indices),
                                basis=action.basis.name, actions=list(action.actions),
                                station_ids=station_ids))
        raw = np.array([fsum(v) for v in scatter])-applied
        if not np.array_equal(raw, actual.residual):
            raise ValueError('accepted member scatter mismatch')
        retained = model._retained
        free = tuple(retained[i] for i in model._free_columns)
        fixed = tuple(retained[i] for i in model._fixed_columns)
        projection, _ = model._reduction(state, raw)
        retained_net = projection.T @ raw
        if not np.array_equal(retained_net[list(model._fixed_columns)], actual.support_reactions):
            raise ValueError('accepted support reaction mismatch')
        work, scales, norm = self._measure(retained_net, applied)
        reduced = retained_net[list(model._free_columns)]
        if norm != step.normalized_residual or norm > solver._EQUILIBRIUM_RTOL:
            raise ValueError('accepted work norm mismatch')
        body = dict(
            schema='fireexchange.spatial-equilibrium/0.1',
            status='RESEARCH_RESULT_NOT_EXECUTION_ADMISSION', high_temperature='LOCKED',
            run_id=self._run_id, generation=step.generation,
            parent_generation=None if step.parent is None else step.parent.generation,
            factor=step.factor, source_revisions=[dict(name=name, sha256=digest)
                                                  for name, digest in self._sources],
            coordinates=coordinates, free_indices=list(free),
            nodes=[dict(node_id=node, reference_position_m=list(p.reference_position_m),
                        displacement_m=list(p.displacement_m), rotation_rows=p.rotation.tolist())
                   for node, p in zip(model.dofs.node_ids, state.poses, strict=True)],
            members=members, fixed_nodal=(np.zeros(n) if self._fixed is None else
                                          self._fixed).tolist(),
            reference_nodal=self._reference.tolist(), nodal_applied=applied.tolist(),
            raw_net=raw.tolist(), reduced_net=reduced.tolist(),
            direct_support_reactions=[dict(index=i, value=float(raw[i])) for i in fixed],
            reduced_work_scales=scales.tolist(), work_scale_J=work, **self._scales,
            residual_metric='SPATIAL_WORK_SCALED_L2', normalized_residual=norm,
            residual_history=list(actual.normalized_residual_history),
            acceptance_history=list(actual.acceptance_history),
            tangent_sha256=record.tangent_sha256,
        )
        if model._bindings:
            from ..results.rigid_result import describe_rigid_reactions

            body.update(describe_rigid_reactions(model, state, raw, retained_net))
            del body['direct_support_reactions']
        return body
