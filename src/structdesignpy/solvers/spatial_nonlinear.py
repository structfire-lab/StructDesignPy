"""Sparse spatial Newton equilibrium for elastic and ambient fibre elements.

Uses the D1 spatial-left derivative and potential line-search criteria with
StructDesignPy DOF registration, assembly and equilibrated sparse solves.
"""

import hashlib
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from threading import Lock
from types import MappingProxyType

import numpy as np

from structdesignpy.core._immutable import _immutable_array
from ..assembly import CSRMatrix, ElementGroup, NodalLoad, assemble_csr
from ..assembly.assembler import assemble_nodal_loads
from ..core.element_inputs import real_array
from structdesignpy.core import Dof, DofManager, ElementDofSpec, Support
from structdesignpy.core.node_geometry import bind_node_geometry, registered_offset
from structdesignpy.constraints.warping_owner import CoordinateKey, admit_warping_owners
from ..elements.fiber_corotational import (
    FiberCorotationalElement,
    FiberElementState,
    FiberElementTrial,
    MaterialLineageError,
)
from ..elements.fiber_history import FiberElementState as BowingState
from ..elements.spatial import SPATIAL_DOFS, SpatialElement, SpatialResponse
from ..elements.stateful import (
    _STATEFUL_ADAPTER_TYPES,
    FiberForceBasedAdapter,
    ResponseBasis,
    StatefulElementAdapter,
)
from structdesignpy.core.kinematics.rigid_link import FiniteRigidLink3D, pullback_spatial_tangent
from structdesignpy.core.kinematics.spatial import NodePose3D
from .sparse_equilibrium import _scipy_csr, solve_reduced

_EQUILIBRIUM_RTOL = 1e-9
_ARMIJO = 1e-4
_XY_RESTRAINTS = (Dof.UZ, Dof.RX, Dof.RY)


@dataclass(frozen=True, slots=True)
class SpatialMember:
    element_id: str
    nodes: tuple[str, str]
    element: SpatialElement | FiberCorotationalElement | StatefulElementAdapter
    warping_owners: tuple[CoordinateKey, CoordinateKey] | None = None
    section_revision: str | None = field(default=None, kw_only=True)

    def __post_init__(self):
        if isinstance(self.nodes, (str, bytes)):
            raise ValueError("ordered two-node spatial members required")
        nodes = tuple(self.nodes)
        if len(nodes) != 2:
            raise ValueError("ordered two-node spatial members required")
        object.__setattr__(self, "nodes", nodes)
        if self.section_revision is not None and (
            type(self.section_revision) is not str or not self.section_revision.strip()
        ):
            raise ValueError("nonempty section revision required")
        if self.warping_owners is not None:
            owners = tuple(self.warping_owners)
            if len(owners) != 2:
                raise ValueError("exactly two ordered warping owner keys required")
            object.__setattr__(self, "warping_owners", owners)


@dataclass(frozen=True, slots=True)
class SpatialRigidLink:
    master: str
    slave: str
    offset_m: tuple[float, float, float]


@dataclass(frozen=True, slots=True, eq=False)
class MaterialHistory:
    """One complete immutable model history generation.

    Only the equilibrium driver attaches a successor to a converged spatial state.
    """

    model: "SpatialModel"
    generation: int
    elements: Mapping[str, FiberElementState | BowingState]

    def __post_init__(self):
        if type(self.generation) is not int or self.generation < 0:
            raise MaterialLineageError("valid material root generation required")
        elements = dict(self.elements)
        if set(elements) != set(self.model._history_elements):
            raise MaterialLineageError("complete material element set required")
        for key, value in elements.items():
            element = self.model._history_elements[key]
            if isinstance(element, FiberCorotationalElement):
                if (
                    type(value) is not FiberElementState
                    or value.element_id != key
                    or value.element is not element
                ):
                    raise MaterialLineageError("material root has a foreign element")
                for station in value.stations:
                    for law, indices, block in zip(
                        station.section.laws,
                        station.section._partitions(),
                        station.blocks,
                        strict=True,
                    ):
                        station.section._check(law, indices, block)
            else:
                element.validate_state(key, value)
            if value.generation != self.generation:
                raise MaterialLineageError("material root has a foreign generation")
        object.__setattr__(self, "elements", MappingProxyType(elements))

    def _successor(self, states):
        successor = MaterialHistory(self.model, self.generation + 1, states)
        for key, state in successor.elements.items():
            parent = self.elements[key]
            if isinstance(parent, FiberElementState):
                same_owner = state.owners is parent.owners
            else:
                same_owner = state.owner is parent.owner and state.lineage is parent.lineage
            if not same_owner:
                raise MaterialLineageError("material successor changed station owners")
        return successor


@dataclass(frozen=True, slots=True)
class SpatialState:
    """One detached, immutable converged or trial set of nodal spatial coordinates."""

    poses: tuple[NodePose3D, ...]
    warping_rates_rad_m: tuple[float, ...]
    material_history: MaterialHistory | None = None
    material_record: "MaterialStepRecord | None" = None
    _accepted_id: int | None = field(default=None, init=False, repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class AcceptedMemberAction:
    """Detached element response from the exact published Newton trial."""

    element_id: str
    nodes: tuple[str, str]
    section_revision: str | None
    basis: ResponseBasis
    indices: tuple[int, ...]
    actions: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class MaterialStepRecord:
    """In-memory recorder receipt published with the complete material generation."""

    attempt: object
    step: int
    trial_index: int
    load_factor: float
    reference_nodal_load: bytes
    fixed_nodal_load: bytes | None
    member_loads: tuple
    element_ids: tuple[str, ...]
    residual: np.ndarray
    tangent_sha256: str
    member_actions: tuple[AcceptedMemberAction, ...] = ()


@dataclass(frozen=True, slots=True, eq=False)
class _MaterialTrial:
    pose: SpatialState
    factor: float
    successor: MaterialHistory
    index: int
    force: np.ndarray
    tangent: CSRMatrix
    load_derivative: np.ndarray
    member_actions: tuple[AcceptedMemberAction, ...] = ()


class _MaterialAuthority:
    """One solve's accepted pointer and the only attempt allowed to publish it."""

    def __init__(self, initial):
        if initial.material_history is None or initial._accepted_id != id(initial):
            raise MaterialLineageError("authoritative accepted material state required")
        self.current = initial
        self.active = None
        self._load_identity = None
        self._lock = Lock()

    def begin(self, parent, reference_load, fixed_load=None):
        with self._lock:
            if parent is not self.current:
                raise MaterialLineageError("stale material attempt parent")
            attempt = _MaterialAttempt(self, parent, reference_load, fixed_load)
            identity = (
                attempt.reference.tobytes(),
                None if attempt.fixed is None else attempt.fixed.tobytes(),
            )
            if self._load_identity is None:
                self._load_identity = identity
            elif identity != self._load_identity:
                raise MaterialLineageError("changed fixed or proportional load in solve authority")
            self.active = attempt
            return attempt

    def check(self, attempt):
        if self.active is not attempt or self.current is not attempt.origin:
            raise MaterialLineageError("stale or superseded material attempt")

    def publish(self, attempt, candidate):
        with self._lock:
            self.check(attempt)
            self.current = candidate
            self.active = None


class _MaterialAttempt:
    """One corrector's detached probes against the same authoritative parent."""

    def __init__(self, authority, parent, reference_load, fixed_load):
        self.authority = authority
        self.origin = parent
        self.parent = parent.material_history
        self.reference = _immutable_array(reference_load, np.float64)
        self.fixed = None if fixed_load is None else _immutable_array(fixed_load, np.float64)
        self.identity = object()
        self.latest = None
        self.index = 0

    def begin_probe(self, state):
        self.authority.check(self)
        if state.material_history is not self.parent:
            raise MaterialLineageError("foreign accepted material root")
        self.latest = None

    def issue(self, state, factor, successor, force, tangent, load_derivative, member_actions=()):
        self.index += 1
        self.latest = _MaterialTrial(
            state,
            factor,
            successor,
            self.index,
            _immutable_array(force, np.float64),
            tangent,
            _immutable_array(load_derivative, np.float64),
            tuple(member_actions),
        )
        return self.latest

    def accept(self, state, factor, trial, residual):
        if (
            trial is None
            or trial is not self.latest
            or trial.pose is not state
            or trial.factor.hex() != factor.hex()
            or state.material_history is not self.parent
        ):
            raise MaterialLineageError("stale, sibling or mismatched material trial")
        expected = trial.force - _combined_load(self.fixed, self.reference, factor)
        if expected.tobytes() != residual.tobytes():
            raise MaterialLineageError("residual differs from the issued trial and load")
        tangent = trial.tangent
        digest = hashlib.sha256()
        for array in (
            np.asarray(tangent.shape, dtype=np.int64),
            tangent.indptr,
            tangent.indices,
            tangent.data,
        ):
            digest.update(array.tobytes())
        root = trial.successor
        record = MaterialStepRecord(
            self.identity,
            root.generation,
            trial.index,
            factor,
            self.reference.tobytes(),
            None if self.fixed is None else self.fixed.tobytes(),
            root.model._member_loads,
            tuple(root.elements),
            _immutable_array(residual, np.float64),
            digest.hexdigest(),
            trial.member_actions,
        )
        accepted = replace(state, material_history=root, material_record=record)
        object.__setattr__(accepted, "_accepted_id", id(accepted))
        self.authority.publish(self, accepted)
        self.latest = None
        return accepted


@dataclass(frozen=True, slots=True)
class _Binding:
    master: int
    slave: int
    link: FiniteRigidLink3D


@dataclass(frozen=True, slots=True, eq=False, init=False)
class SpatialModel:
    """Two-node spatial model with zero supports and an explicit XY research option."""

    dofs: DofManager
    node_coordinates_m: Mapping[str, tuple]
    planar_xy: bool
    warping_owners: Mapping[str, CoordinateKey]
    _history_elements: Mapping[str, FiberCorotationalElement | StatefulElementAdapter]
    _member_loads: tuple
    _has_net: bool
    _has_fixed_member_load: bool
    _has_proportional_member_load: bool
    _groups: tuple[tuple[ElementGroup, tuple[SpatialMember, ...]], ...]
    _bindings: tuple[_Binding, ...]
    _spatial_rows: np.ndarray
    _warp_rows: tuple[int | None, ...]
    _retained: tuple[int, ...]
    _fixed_columns: tuple[int, ...]
    _free_columns: tuple[int, ...]

    def __init__(
        self,
        nodes_m: Mapping[str, object],
        members: Iterable[SpatialMember],
        supports: Iterable[Support] = (),
        *,
        links: Iterable[SpatialRigidLink] = (),
        planar_xy: bool = False,
    ):
        if type(planar_xy) is not bool:
            raise ValueError("planar_xy requires an explicit bool")
        members = tuple(members)
        supports = tuple(supports)
        if not isinstance(nodes_m, Mapping) or not members:
            raise ValueError("registered node coordinates and spatial members are required")
        if any(type(support) is not Support or support.value != 0 for support in supports):
            raise ValueError("spatial Newton supports require zero prescribed values")
        if any(type(member) is not SpatialMember for member in members):
            raise ValueError("expected registered SpatialMember records")
        if any(
            callable(getattr(member.element, "initialize_state", None))
            and not isinstance(member.element, FiberCorotationalElement)
            and type(member.element) not in _STATEFUL_ADAPTER_TYPES
            for member in members
        ):
            raise ValueError("stateful research element requires an approved global adapter")
        if not planar_xy and any(type(m.element) is FiberForceBasedAdapter for m in members):
            raise ValueError("force-based members require planar_xy=True")
        links = tuple(links) if planar_xy else links
        if planar_xy and (
            links
            or any(type(m.element) not in (FiberCorotationalElement, FiberForceBasedAdapter)
                   for m in members)
        ):
            raise ValueError("planar XY requires compatible fiber members without rigid links")
        object.__setattr__(self, "warping_owners", admit_warping_owners(members))
        by_dofs = {}
        rows = []
        for member in members:
            if type(member) is not SpatialMember:
                raise ValueError("ordered two-node spatial members required")
            if type(member.element) in _STATEFUL_ADAPTER_TYPES:
                member.element.validate_occurrence(
                    member.element_id, member.nodes, member.section_revision
                )
            labels = tuple(member.element.node_dofs)
            if labels not in (SPATIAL_DOFS, (*SPATIAL_DOFS, Dof.W)):
                raise ValueError("spatial members require six ordered coordinates or six plus W")
            by_dofs.setdefault(labels, []).append(member)
            rows.append((member.nodes, member.element.reference_endpoints_m))
        geometry = bind_node_geometry(nodes_m, rows)
        if planar_xy:
            if len({point[2] for point in geometry.values()}) != 1:
                raise ValueError("planar XY requires a common global Z coordinate")
            for member in members:
                if type(member.element) is FiberForceBasedAdapter:
                    continue
                x, y, z = member.element.frame.basis_rows
                if x[2] != 0 or y[2] != 0 or z[:2] != (0.0, 0.0):
                    raise ValueError("planar XY requires member local z parallel to global Z")
            declared = {(support.node_id, support.dof) for support in supports}
            supports += tuple(
                Support(node, dof)
                for node in nodes_m
                for dof in _XY_RESTRAINTS
                if (node, dof) not in declared
            )
        specs = []
        for labels, group in sorted(by_dofs.items()):
            specs.append(
                ElementDofSpec(
                    f"spatial_{len(labels)}",
                    tuple(member.element_id for member in group),
                    tuple(member.nodes for member in group),
                    labels,
                )
            )
        dofs = DofManager(nodes_m, specs, supports)
        indices = {node: index for index, node in enumerate(dofs.node_ids)}
        spatial = np.array([[dofs.index(node, d) for d in SPATIAL_DOFS] for node in dofs.node_ids])
        warp = tuple(
            dofs.index(node, Dof.W) if Dof.W in dofs.active_dofs_by_node[node] else None
            for node in dofs.node_ids
        )
        fixed = set(dofs.fixed_dofs)
        if not planar_xy and any(len(fixed.intersection(row[3:])) not in (0, 3) for row in spatial):
            raise ValueError("finite rotations require fully free or fully fixed nodal rotations")
        bindings, eliminated, masters, slaves = [], set(), set(), set()
        for binding in links:
            if type(binding) is not SpatialRigidLink or binding.master == binding.slave:
                raise ValueError("distinct master/slave spatial rigid links required")
            arm = registered_offset(geometry, binding.master, binding.slave, binding.offset_m)
            master, slave = indices[binding.master], indices[binding.slave]
            if slave in slaves or fixed.intersection(spatial[slave]):
                raise ValueError("duplicate or spatially supported rigid-link slave")
            masters.add(master)
            slaves.add(slave)
            eliminated.update(spatial[slave])
            bindings.append(
                _Binding(master, slave, FiniteRigidLink3D(tuple(arm), tuple(map(tuple, np.eye(3)))))
            )
        if slaves.intersection(masters):
            raise ValueError("chained or cyclic nonlinear rigid links are unsupported")
        retained = tuple(index for index in range(dofs.n_total) if index not in eliminated)
        groups = tuple(
            (ElementGroup.from_spec(spec, dofs), tuple(by_dofs[spec.node_dofs])) for spec in specs
        )
        object.__setattr__(self, "dofs", dofs)
        object.__setattr__(self, "planar_xy", planar_xy)
        object.__setattr__(self, "node_coordinates_m", MappingProxyType(dict(geometry)))
        object.__setattr__(self, "_groups", groups)
        history_elements = {
            member.element_id: member.element
            for member in members
            if isinstance(member.element, FiberCorotationalElement)
            or type(member.element) in _STATEFUL_ADAPTER_TYPES
        }
        member_loads = tuple(
            (key, element.load_binding)
            for key, element in history_elements.items()
            if type(element) in _STATEFUL_ADAPTER_TYPES and element.basis is ResponseBasis.NET
        )
        object.__setattr__(self, "_member_loads", member_loads)
        object.__setattr__(self, "_has_net", bool(member_loads))
        adapters = tuple(e for e in history_elements.values() if type(e) in _STATEFUL_ADAPTER_TYPES)
        object.__setattr__(self, "_has_fixed_member_load", any(e.has_fixed_load for e in adapters))
        object.__setattr__(
            self, "_has_proportional_member_load", any(e.has_proportional_load for e in adapters)
        )
        object.__setattr__(self, "_history_elements", MappingProxyType(history_elements))
        object.__setattr__(self, "_bindings", tuple(bindings))
        object.__setattr__(self, "_spatial_rows", _immutable_array(spatial, np.int64))
        object.__setattr__(self, "_warp_rows", warp)
        object.__setattr__(self, "_retained", retained)
        object.__setattr__(
            self, "_fixed_columns", tuple(i for i, d in enumerate(retained) if d in fixed)
        )
        object.__setattr__(
            self, "_free_columns", tuple(i for i, d in enumerate(retained) if d not in fixed)
        )

    def initial_state(self) -> SpatialState:
        poses = tuple(
            NodePose3D.initial(self.node_coordinates_m[node]) for node in self.dofs.node_ids
        )
        history = None
        if self._history_elements:
            history = MaterialHistory(
                self,
                0,
                {
                    key: element.initialize_state(key)
                    for key, element in self._history_elements.items()
                },
            )
        state = SpatialState(poses, (0.0,) * len(poses), history)
        object.__setattr__(state, "_accepted_id", id(state))
        return state

    def _trial(self, parent, full_step):
        poses = []
        rates = []
        for i, (rows, warp) in enumerate(zip(self._spatial_rows, self._warp_rows, strict=True)):
            step = full_step[rows]
            poses.append(parent.poses[i].trial(step[:3], step[3:]))
            rates.append(0.0 if warp is None else parent.warping_rates_rad_m[i] + full_step[warp])
        for binding in self._bindings:
            poses[binding.slave] = binding.link.kinematics(poses[binding.master]).slave_pose
        if not np.isfinite(rates).all():
            raise ValueError("nonfinite trial warping coordinate")
        return SpatialState(tuple(poses), tuple(rates), parent.material_history)

    def _assembly(self, state):
        force, tangent, energies, _ = self._probe(state)
        return force, tangent, energies

    def _probe(self, state, factor=1.0, attempt=None):
        parent = state.material_history
        has_history = bool(self._history_elements)
        if (has_history and (type(parent) is not MaterialHistory or parent.model is not self)) or (
            not has_history and parent is not None
        ):
            raise MaterialLineageError("accepted material history from this model required")
        if attempt is not None:
            attempt.begin_probe(state)
        material_trials = {}
        member_actions = []
        force = np.zeros(self.dofs.n_total)
        load_derivative = np.zeros(self.dofs.n_total)
        tangent = {}
        energy = []
        nodes = {node: i for i, node in enumerate(self.dofs.node_ids)}
        for topology, group in self._groups:
            vectors, matrices, load_columns = [], [], []
            for member_index, member in enumerate(group):
                i, j = (nodes[node] for node in member.nodes)
                rates = (state.warping_rates_rad_m[i], state.warping_rates_rad_m[j])
                derivative = None
                if member.element_id in self._history_elements:
                    old = parent.elements[member.element_id]
                    poses = (state.poses[i], state.poses[j])
                    if isinstance(member.element, FiberCorotationalElement):
                        trial = member.element.evaluate(*poses, old)
                        if type(trial) is not FiberElementTrial or trial.parent is not old:
                            raise MaterialLineageError("element trial has a different parent")
                        material_trials[member.element_id] = trial.trial
                    else:
                        trial = member.element.probe(old, poses, factor)
                        if (
                            trial.parent is not old
                            or trial.poses is not poses
                            or trial.load_factor.hex() != factor.hex()
                            or trial.basis is not member.element.basis
                            or trial.load_binding is not member.element.load_binding
                        ):
                            raise MaterialLineageError("adapter response has a different binding")
                        material_trials[member.element_id] = trial.candidate
                        derivative = trial.load_derivative
                        if (derivative is not None) != (trial.basis is ResponseBasis.NET):
                            raise MaterialLineageError("member response/load derivative mismatch")
                    result = trial.spatial
                else:
                    result = member.element.evaluate(state.poses[i], state.poses[j], rates)
                if type(result) is not SpatialResponse:
                    raise ValueError("element must return SpatialResponse")
                force_size = topology.local_dof_count
                if result.force.shape != (force_size,):
                    raise ValueError(f"spatial response/DOF mismatch: {member.element_id}")
                if attempt is not None:
                    basis = (member.element.basis if type(member.element) in _STATEFUL_ADAPTER_TYPES
                             else ResponseBasis.INTERNAL)
                    member_actions.append(AcceptedMemberAction(
                        member.element_id, member.nodes, member.section_revision, basis,
                        tuple(map(int, topology.dof_map[member_index])),
                        tuple(map(float, result.force)),
                    ))
                vectors.append(result.force)
                matrices.append(result.tangent)
                energy.append(result.energy_J)
                if self._has_net:
                    load_columns.append(
                        np.zeros(force_size)
                        if derivative is None
                        else real_array(derivative, (force_size,))
                    )
            if load_columns:
                load_derivative += topology.scatter(np.stack(load_columns))
            force += topology.scatter(np.stack(vectors))
            tangent[topology.group_id] = np.stack(matrices)
        if not np.isfinite(force).all():
            raise ValueError("nonfinite global spatial force")
        stiffness = assemble_csr(self.dofs, tangent).stiffness
        trial = None
        if has_history:
            successor = parent._successor(material_trials)
            if attempt is not None:
                trial = attempt.issue(
                    state, factor, successor, force, stiffness, load_derivative, member_actions
                )
        return force, stiffness, tuple(energy), trial

    def _reduction(self, state, residual):
        from scipy.sparse import coo_matrix

        columns = {d: i for i, d in enumerate(self._retained)}
        rows, cols = list(self._retained), list(range(len(self._retained)))
        values = [1.0] * len(rows)
        gr, gc, gv = [], [], []
        for binding in self._bindings:
            slave_rows = self._spatial_rows[binding.slave]
            master_cols = [columns[full] for full in self._spatial_rows[binding.master]]
            link = binding.link.kinematics(state.poses[binding.master])
            ri, ci = np.nonzero(link.jacobian)
            rows.extend(slave_rows[ri])
            cols.extend(master_cols[j] for j in ci)
            values.extend(link.jacobian[ri, ci])
            g = pullback_spatial_tangent(link, residual[slave_rows], np.zeros((6, 6)))
            ri, ci = np.nonzero(g)
            gr.extend(master_cols[i] for i in ri)
            gc.extend(master_cols[j] for j in ci)
            gv.extend(g[ri, ci])
        n = len(columns)
        projection = coo_matrix((values, (rows, cols)), shape=(self.dofs.n_total, n)).tocsr()
        geometric = coo_matrix((gv, (gr, gc)), shape=(n, n)).tocsr()
        return projection, geometric


@dataclass(frozen=True, slots=True, eq=False)
class SpatialResult:
    state: SpatialState
    residual: np.ndarray
    support_reactions: np.ndarray
    normalized_residual_history: tuple[float, ...]
    acceptance_history: tuple[str, ...]


class SpatialEquilibriumError(RuntimeError):
    """Newton did not resolve a numerical equilibrium at the requested load."""


def solve_spatial_static(
    model: SpatialModel,
    nodal_loads: Iterable[NodalLoad],
    *,
    force_scale_N: float,
    length_scale_m: float,
    max_iterations: int = 30,
) -> SpatialResult:
    """Solve one conservative target with fixed-direction forces and dead bimoments.

    Finite nodal couples require a separate load potential. Step trials are
    detached. Only the converged state and its complete material generation are returned.
    """
    external = _dead_load_vector(model, nodal_loads)
    return _solve_spatial_target(
        model,
        external,
        model.initial_state(),
        force_scale_N=force_scale_N,
        length_scale_m=length_scale_m,
        max_iterations=max_iterations,
    )


def _dead_load_vector(model, nodal_loads):
    loads = tuple(nodal_loads)
    if model.planar_xy and any(
        type(load) is NodalLoad and load.dof in _XY_RESTRAINTS for load in loads
    ):
        raise ValueError("planar XY excludes out-of-plane nodal loads")
    if any(type(load) is NodalLoad and load.dof in (Dof.RX, Dof.RY, Dof.RZ) for load in loads):
        raise ValueError("finite nodal couples are outside the dead-load potential")
    return assemble_nodal_loads(model.dofs, loads)


def _fixed_load_vector(model, fixed_loads):
    fixed = tuple(fixed_loads)
    return _dead_load_vector(model, fixed) if fixed else None


def _combined_load(fixed, reference, factor):
    proportional = factor * reference
    return proportional if fixed is None else fixed + proportional


def _solve_spatial_target(
    model,
    external,
    state,
    *,
    force_scale_N,
    length_scale_m,
    max_iterations,
    publish_history=True,
    load_factor=1.0,
    reference_load=None,
    authority=None,
    fixed_load=None,
):
    scales = real_array((force_scale_N, length_scale_m), (2,))
    if (scales <= 0).any() or type(max_iterations) is not int or not 1 <= max_iterations <= 30:
        raise ValueError("positive declared scales and at most 30 Newton iterations required")
    force_scale_N, length_scale_m = scales
    if not np.isfinite(external).all():
        raise ValueError("nonfinite scaled dead load")
    coordinate_scale = np.ones(model.dofs.n_total)
    coordinate_scale[model._spatial_rows[:, :3]] = length_scale_m
    for row in model._warp_rows:
        if row is not None:
            coordinate_scale[row] = 1 / length_scale_m
    work = force_scale_N * length_scale_m
    actual_work = math.hypot(*(external * coordinate_scale))
    if actual_work:
        work = min(work, actual_work)
    if not math.isfinite(work) or work <= 0 or not math.isfinite(actual_work):
        raise ValueError("invalid spatial work scale")
    retained = np.asarray(model._retained, dtype=int)
    free = np.asarray(model._free_columns, dtype=int)
    dq = coordinate_scale[retained[free]]
    row = dq / work
    if not np.isfinite(row).all() or (row <= 0).any():
        raise ValueError("invalid work-conjugate row scale")
    has_history = state.material_history is not None
    attempt = None
    if has_history:
        authority = _MaterialAuthority(state) if authority is None else authority
        attempt = authority.begin(
            state, external if reference_load is None else reference_load, fixed_load
        )
    packed = model._probe(state, load_factor, attempt)
    errors, criteria = [], []
    for iteration in range(max_iterations + 1):
        internal, tangent, energy, material_trial = packed
        residual = internal - external
        P, geometric = model._reduction(state, residual)
        reduced = P.T @ residual
        norm = float(np.linalg.norm(row * reduced[free]))
        if not math.isfinite(norm):
            raise SpatialEquilibriumError("nonfinite spatial equilibrium residual")
        errors.append(norm)
        k = _scaled_spatial_tangent(tangent, P, geometric, free, row, dq)
        delta = solve_reduced(_csr(k), -row * reduced[free])
        if norm <= _EQUILIBRIUM_RTOL:
            fixed = np.asarray(model._fixed_columns, dtype=int)
            return SpatialResult(
                _accepted_state(
                    attempt,
                    state,
                    load_factor,
                    material_trial if publish_history else None,
                    residual,
                ),
                _immutable_array(residual, np.float64),
                _immutable_array(reduced[fixed], np.float64),
                tuple(errors),
                tuple(criteria),
            )
        if iteration == max_iterations:
            break
        direction = np.zeros(model.dofs.n_total)
        direction[retained[free]] = dq * delta
        if not has_history:
            slope = float(reduced[free] @ direction[retained[free]])
            if not math.isfinite(slope) or slope >= 0:
                raise SpatialEquilibriumError(
                    "Newton increment is not a potential descent direction"
                )
            parent_coordinates = _work_coordinates(model, state)
            resolution = (64 * np.finfo(float).eps) * (
                math.fsum(map(abs, energy)) + math.fsum(abs(external * parent_coordinates))
            )
        for cut in range(16):
            alpha = 0.5**cut
            try:
                trial = model._trial(state, alpha * direction)
                trial_data = model._probe(trial, load_factor, attempt)
                if has_history or -alpha * slope <= resolution:
                    trial_residual = trial_data[0] - external
                    trial_P, _ = model._reduction(trial, trial_residual)
                    trial_norm = np.linalg.norm(row * (trial_P.T @ trial_residual)[free])
                    bound = (1 - _ARMIJO * alpha) * norm if has_history else norm
                    accepted = math.isfinite(trial_norm) and trial_norm <= bound
                    criterion = "material_residual" if has_history else "scaled_residual"
                else:
                    external_work = external @ (
                        _work_coordinates(model, trial) - parent_coordinates
                    )
                    change = math.fsum(
                        [b - a for a, b in zip(energy, trial_data[2], strict=True)]
                        + [-external_work]
                    )
                    accepted = math.isfinite(change) and change <= _ARMIJO * alpha * slope
                    criterion = "armijo"
            except (ValueError, OverflowError):
                continue
            if accepted:
                state, packed = trial, trial_data
                criteria.append(criterion)
                break
        else:
            raise SpatialEquilibriumError("LINE_SEARCH_EXHAUSTED")
    raise SpatialEquilibriumError("CORRECTION_LIMIT")


def _accepted_state(attempt, state, factor, material_trial, residual):
    return (
        state if material_trial is None else attempt.accept(state, factor, material_trial, residual)
    )


def _scaled_spatial_tangent(tangent, projection, geometric, free, row, dq):
    free_projection = projection[:, free]
    k = free_projection.T @ _scipy_csr(tangent) @ free_projection + geometric[free][:, free]
    return k.multiply(row[:, None]).multiply(dq[None, :]).tocsr()


def _csr(matrix):
    matrix = matrix.tocsr(copy=True)
    matrix.eliminate_zeros()
    matrix.sort_indices()
    return CSRMatrix(matrix.data, matrix.indices, matrix.indptr, matrix.shape)


def _work_coordinates(model, state):
    values = np.zeros(model.dofs.n_total)
    for i, (rows, warp) in enumerate(zip(model._spatial_rows, model._warp_rows, strict=True)):
        values[rows[:3]] = state.poses[i].displacement_m
        if warp is not None:
            values[warp] = state.warping_rates_rad_m[i]
    return values
