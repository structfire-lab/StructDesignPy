"""Sparse linear static analysis with nodal reactions and local element end actions."""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from structdesignpy.constraints.affine import AffineTie, Transformation
from structdesignpy.constraints.rigid_link import rigid_link_ties
from structdesignpy.core import Dof, DofManager, ElementDofSpec, Support
from structdesignpy.core._immutable import _immutable_array
from structdesignpy.core.node_geometry import bind_node_geometry, registered_offset

from ..assembly import CSRMatrix, ElementGroup, NodalLoad, SparseSystem, assemble_csr
from ..assembly.assembler import assemble_nodal_loads
from ..core.element_inputs import real_array
from ..elements.frame2d import ElasticFrame2D
from ..elements.frame3d import ElasticFrame3D
from ..elements.linear import LinearElement, LinearOperators
from .sparse_equilibrium import SparseSolution, solve_sparse


@dataclass(frozen=True, slots=True, eq=False)
class LinearMember:
    """Bind an element's ordered member ends to node IDs and an optional local dead load."""

    element_id: str
    nodes: tuple[str, str]
    element: LinearElement
    load_local: np.ndarray | None = None
    hinge_i: bool = False
    hinge_j: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.element_id, str) or not self.element_id.strip():
            raise ValueError("element_id must be a nonempty string")
        if isinstance(self.nodes, (str, bytes)):
            raise ValueError("an ordered sequence of node IDs is required")  # noqa: TRY004 - preserve LinearMember's ValueError contract
        nodes = tuple(self.nodes)
        if len(nodes) != 2:
            raise ValueError("exactly two ordered node IDs are required")
        object.__setattr__(self, "nodes", nodes)
        if type(self.hinge_i) is not bool or type(self.hinge_j) is not bool:
            raise TypeError("hinge flags must be booleans")
        if (self.hinge_i or self.hinge_j) and type(self.element) not in (
            ElasticFrame2D, ElasticFrame3D
        ):
            raise ValueError("bending hinges require elastic frame members")
        if self.load_local is not None:
            shape = np.shape(self.load_local)
            if len(shape) != 1:
                raise ValueError("a local element load must be a vector")
            object.__setattr__(self, "load_local", real_array(self.load_local, shape))


def _release_bending(member, operator, load):
    """Enforce zero end moment by eliminating member rotations, not joint DOFs.

    For released r and retained a, solve Krr ur = fr - Kra ua. In space
    both transverse moments are released, while torsion is transmitted.
    """
    k = operator.stiffness_local
    stride = len(member.element.node_dofs)
    rotations = (2,) if stride == 3 else (4, 5)
    released = [end * stride + r for end, flag in enumerate((member.hinge_i, member.hinge_j))
                if flag for r in rotations]
    kept = np.delete(np.arange(len(k)), released)
    coupling = k[np.ix_(released, kept)]
    transfer = np.linalg.solve(k[np.ix_(released, released)], coupling)
    condensed = np.zeros_like(k)
    if member.hinge_i and member.hinge_j:
        # With both ends pinned, a change in chord angle costs no bending energy.
        axial_twist = [0, 3] if stride == 3 else [0, 3, 6, 9]
        block = np.ix_(axial_twist, axial_twist)
        condensed[block] = k[block]
    else:
        block = np.ix_(kept, kept)
        upper = np.triu(k[block] - coupling.T @ transfer)
        condensed[block] = upper + np.triu(upper, 1).T
    equivalent = np.zeros_like(load)
    equivalent[kept] = load[kept] - transfer.T @ load[released]
    return LinearOperators(condensed, operator.global_to_local), real_array(equivalent, load.shape)


@dataclass(frozen=True, slots=True, eq=False)
class _PreparedGroup:
    topology: ElementGroup
    operators: tuple[LinearOperators, ...]
    local_loads: tuple[np.ndarray, ...]


@dataclass(frozen=True, slots=True, eq=False, init=False)
class LinearStaticModel:
    """Prepared immutable stiffness and member loads. Supports use prescribed SI values."""

    members: Mapping[str, LinearMember]
    dofs: DofManager
    stiffness: CSRMatrix
    member_force_glb: np.ndarray
    node_coordinates_m: Mapping[str, tuple[float, float, float]]
    _groups: tuple[_PreparedGroup, ...]

    def __init__(
        self,
        node_ids: Iterable[str] | Mapping[str, object],
        members: Iterable[LinearMember],
        supports: Iterable[Support] = (),
    ) -> None:
        members = tuple(members)
        if not members or any(type(member) is not LinearMember for member in members):
            raise ValueError(
                "a nonempty collection of LinearMember records is required"
            )
        by_dof: dict[tuple[tuple[Dof, ...], int], list[LinearMember]] = defaultdict(
            list
        )
        for member in sorted(members, key=lambda member: member.element_id):
            labels = tuple(member.element.node_dofs)
            if not labels or any(not isinstance(label, Dof) for label in labels):
                raise ValueError(
                    f"element must declare ordered Dof members: {member.element_id}"
                )
            by_dof[labels, len(member.nodes)].append(member)
        specs = tuple(
            ElementDofSpec(
                f"element_group_{index}",
                tuple(member.element_id for member in by_dof[key]),
                tuple(member.nodes for member in by_dof[key]),
                key[0],
            )
            for index, key in enumerate(sorted(by_dof))
        )
        dofs = DofManager(node_ids, specs, supports)
        geometry = bind_node_geometry(
            node_ids,
            (
                (member.nodes, points)
                for member in members
                if (points := getattr(member.element, "reference_endpoints_m", None))
                is not None
            ),
        )
        object.__setattr__(self, "node_coordinates_m", geometry)
        matrices = {}
        member_force = np.zeros(dofs.n_total)
        groups = []
        for spec in specs:
            topology = ElementGroup.from_spec(spec, dofs)
            operators = []
            loads = []
            global_vectors = []
            for member in by_dof[spec.node_dofs, len(spec.connectivity[0])]:
                operator = member.element.linear_operators()
                if not isinstance(operator, LinearOperators):
                    raise ValueError("element must return LinearOperators")  # noqa: TRY004 - preserve the model input contract
                local_size, global_size = operator.global_to_local.shape
                if global_size != topology.local_dof_count:
                    raise ValueError(
                        f"element operator does not match its DOFs: {member.element_id}"
                    )
                load = member.load_local
                if load is None:
                    load = _immutable_array(np.zeros(local_size), np.float64)
                if load.shape != (local_size,):
                    raise ValueError(f"invalid local load size: {member.element_id}")
                if member.hinge_i or member.hinge_j:
                    operator, load = _release_bending(member, operator, load)
                operators.append(operator)
                loads.append(load)
                global_vectors.append(operator.global_to_local.T @ load)
            matrices[spec.group_id] = np.stack(
                [operator.stiffness_global for operator in operators]
            )
            member_force += topology.scatter(np.asarray(global_vectors))
            groups.append(_PreparedGroup(topology, tuple(operators), tuple(loads)))
        if not np.isfinite(member_force).all():
            raise ValueError("assembled member loads are nonfinite")
        # Keep the original ordered members that supplied the assembled operators.
        registry = MappingProxyType({member.element_id: member for member in members})
        object.__setattr__(self, "members", registry)
        object.__setattr__(self, "dofs", dofs)
        object.__setattr__(self, "stiffness", assemble_csr(dofs, matrices).stiffness)
        object.__setattr__(
            self, "member_force_glb", _immutable_array(member_force, np.float64)
        )
        object.__setattr__(self, "_groups", tuple(groups))

    def rigid_link_ties(self, master, slave, offset_m) -> tuple[AffineTie, ...]:
        """Bind a rigid arm to known master/slave coordinates before creating ties."""
        arm = registered_offset(self.node_coordinates_m, master, slave, offset_m)
        return rigid_link_ties(self.dofs, master, slave, arm)


@dataclass(frozen=True, slots=True, eq=False)
class LinearStaticResult:
    """Full equilibrium and signed end actions in each element's local basis.

    support_reactions uses the model's fixed DOF order. The full reaction
    vector on equilibrium also contains forces on affine constraints and
    numerical residuals at independent DOFs.
    """

    equilibrium: SparseSolution
    support_reactions: np.ndarray
    element_end_actions: Mapping[str, np.ndarray]


def solve_linear_static(
    model: LinearStaticModel,
    nodal_loads: Iterable[NodalLoad] = (),
    *,
    ties: Iterable[AffineTie] = (),
) -> LinearStaticResult:
    """Assemble applied forces, apply affine constraints, and recover signed actions."""
    return _solve_linear_static(model, nodal_loads, ties, solve_sparse)


def _solve_linear_static(model, nodal_loads, ties, sparse_solver):
    dofs = model.dofs
    force = assemble_nodal_loads(dofs, nodal_loads) + model.member_force_glb
    equilibrium = sparse_solver(
        SparseSystem(model.stiffness, force), Transformation(dofs, tuple(ties))
    )
    actions = {}
    for group in model._groups:
        displacements = group.topology.gather(equilibrium.displacement_glb)
        for name, operator, load, displacement in zip(
            group.topology.element_ids,
            group.operators,
            group.local_loads,
            displacements,
            strict=True,
        ):
            local_displacement = operator.global_to_local @ displacement
            local_actions = operator.stiffness_local @ local_displacement - load
            if not np.isfinite(local_actions).all():
                raise ArithmeticError(f"nonfinite recovered end actions: {name}")
            actions[name] = _immutable_array(local_actions, np.float64)
    reactions = equilibrium.reaction_glb[np.asarray(dofs.fixed_dofs, dtype=int)]
    return LinearStaticResult(
        equilibrium, _immutable_array(reactions, np.float64), MappingProxyType(actions)
    )
