"""Constant affine coordinate reduction from explicit discrete warping witnesses."""

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from structdesignpy.core.element_inputs import exact_real, real_array
from structdesignpy.core.dof import Dof
from structdesignpy.constraints.warping_owner import CoordinateKey, OwnerKind
from structdesignpy.elements.fiber_alpha_compatible import CompatibleAlphaFiberFrame3D
from structdesignpy.elements.fiber_warping import WarpingFiberFrame3D
from structdesignpy.elements.warping_continuity_contract import WarpingConnectionContract


@dataclass(frozen=True, slots=True, eq=False)
class MemberRoster:
    """Actual element instance, ordered end nodes and declared section revision."""

    element: object
    nodes: tuple[str, str]
    section_revision: str

    def __post_init__(self):
        if type(self.element) not in (CompatibleAlphaFiberFrame3D, WarpingFiberFrame3D):
            raise ValueError('unsupported specialized element')
        if (type(self.section_revision) is not str or not self.section_revision
                or self.section_revision.strip() != self.section_revision
                or '\0' in self.section_revision):
            raise ValueError('section revision required')
        self.scalar_keys  # Validate node and owner roster.

    @property
    def definition(self):
        if type(self.element) is CompatibleAlphaFiberFrame3D:
            return self.element.base
        return self.element

    @property
    def scalar_keys(self):
        if type(self.element) is CompatibleAlphaFiberFrame3D:
            return self.element.end_coordinates(self.nodes)
        return tuple(owner.coordinate for owner in self.element.end_owners(self.nodes))

    @property
    def keys(self):
        return tuple(
            key
            for node, scalar in zip(self.nodes, self.scalar_keys, strict=True)
            for key in (*tuple(CoordinateKey(node, dof) for dof in Dof if dof is not Dof.W), scalar)
        )


def _reduce(keys, edges, prescribed):
    """Solve homogeneous signed ratio graph, then affine fixed conditions.

    Edges must already be admitted by the caller. Cycles cannot silently force zero.
    Each connected component has one representative or a single fixed value.
    """
    adjacency = [[] for _ in keys]
    index = {key: i for i, key in enumerate(keys)}
    for left, right, ratio in edges:
        i, j = index[left], index[right]
        ratio = exact_real(ratio, 'ratio')
        if i == j or ratio == 0 or not 1e-12 <= abs(ratio) <= 1e12:
            raise ValueError('invalid or poorly scaled ratio edge')
        adjacency[i].append((j, ratio))
        adjacency[j].append((i, 1 / ratio))
    fixed = {index[key]: exact_real(value, 'prescribed value') for key, value in prescribed.items()}
    seen = set()
    offset = np.zeros(len(keys))
    columns, representatives = [], []
    for root in range(len(keys)):
        if root in seen:
            continue
        weights = {root: 1.0}
        todo = [root]
        while todo:
            i = todo.pop()
            for j, ratio in adjacency[i]:
                weight = weights[i] * ratio
                if not 1e-12 <= abs(weight) <= 1e12:
                    raise ValueError('poorly scaled ratio path')
                if j in weights:
                    if not np.isclose(weight, weights[j], rtol=1e-12, atol=0):
                        raise ValueError('contradictory ratio cycle')
                else:
                    weights[j] = weight
                    todo.append(j)
        seen.update(weights)
        values = [fixed[i] / w for i, w in weights.items() if i in fixed]
        if values:
            if not np.allclose(values, values[0], rtol=1e-12, atol=0):
                raise ValueError('contradictory prescribed values')
            for i, w in weights.items():
                offset[i] = w * values[0]
        else:
            column = np.zeros(len(keys))
            for i, w in weights.items():
                column[i] = w
            columns.append(column)
            representatives.append(keys[root])
    P = np.column_stack(columns) if columns else np.empty((len(keys), 0))
    # Disjoint supports imply rank exactly; reject extreme column normalization.
    if columns:
        norms = np.linalg.norm(P, axis=0)
        if min(norms) <= 1e-12 * max(norms):
            raise ValueError('poorly scaled coordinate projection')
    return real_array(offset, offset.shape), real_array(P, P.shape), tuple(representatives)


@dataclass(frozen=True, slots=True, eq=False)
class ProjectedActions:
    residual: np.ndarray
    tangent: np.ndarray
    chart_hessian: np.ndarray
    parameter_column: np.ndarray
    raw_residual: np.ndarray
    constraint_reaction: np.ndarray


@dataclass(frozen=True, slots=True, eq=False)
class CoordinateGraph:
    """Research coordinate roster; shared mechanics never implies shared W.

    A joint witness is discrete evidence only. No Modeler authorization is issued.
    Rotation constraints in this graph are fixed-chart increments, not finite MPCs.
    """

    keys: tuple
    members: tuple
    free_keys: tuple
    offset: np.ndarray
    projection: np.ndarray
    member_indices: object
    witnesses: tuple

    @classmethod
    def build(cls, members, witnesses=(), prescribed=None):
        members, witnesses = tuple(members), tuple(witnesses)
        prescribed = {} if prescribed is None else dict(prescribed)
        if not members or any(type(m) is not MemberRoster for m in members):
            raise ValueError('explicit member roster required')
        by_id = {m.definition.element_id: m for m in members}
        if len(by_id) != len(members):
            raise ValueError('duplicate member occurrence')
        positions = {}
        for m in members:
            frame = m.definition.frame
            for node, position in zip(m.nodes, (frame.origin_m, frame.end_m), strict=True):
                if node in positions and positions[node] != position:
                    raise ValueError('shared mechanical node has different reference position')
                positions[node] = position
        keys = tuple(dict.fromkeys(key for m in members for key in m.keys))
        scalar = [key for m in members for key in m.scalar_keys]
        if len({key.rate_owner for key in scalar}) != len(scalar):
            raise ValueError('duplicate scalar rate owner')
        if any(key not in keys for key in prescribed):
            raise ValueError('unknown prescribed coordinate')
        edges = []
        for witness in witnesses:
            if type(witness) is not WarpingConnectionContract:
                raise ValueError('issued warping connection witness required')
            try:
                a, b = (by_id[x.element_id] for x in (witness.left, witness.right))
            except KeyError as exc:
                raise ValueError('witness owner missing from roster') from exc
            witness.check_section_binding(
                (a.element, b.element), (a.definition.section, b.definition.section),
                (a.section_revision, b.section_revision),
            )
            for binding, member in ((witness.left, a), (witness.right, b)):
                if binding.end not in ('i', 'j'):
                    raise ValueError('invalid witness end')
                end = ('i', 'j').index(binding.end)
                if binding.coordinate != member.scalar_keys[end]:
                    raise ValueError('stale coordinate owner or field')
                layout = member.definition.section.layout
                if (binding.fiber_ids != layout.fiber_id
                        or binding.source_fiber_ids != tuple(map(int, layout.source_fiber_id))):
                    raise ValueError('stale fibre roster')
            if witness.gradient_status != 'BOUND_DISCRETE':
                raise ValueError('bound discrete gradient required for graph tie')
            left, right = witness.left.coordinate, witness.right.coordinate
            if left.owner_kind is not right.owner_kind or left.node_id != right.node_id:
                raise ValueError('incompatible coordinate kinds or joint')
            if left.owner_kind is OwnerKind.TWIST_RATE and witness.right_per_left != 1:
                raise ValueError('twist rate requires unit ratio')
            edges.append((left, right, witness.right_per_left))
        offset, P, free = _reduce(keys, edges, prescribed)
        index = {key: i for i, key in enumerate(keys)}
        maps = MappingProxyType({
            name: tuple(index[k] for k in m.keys) for name, m in by_id.items()
        })
        return cls(keys, members, free, offset, P, maps, witnesses)

    def expand(self, reduced):
        y = real_array(reduced, (len(self.free_keys),))
        return real_array(self.offset + self.projection @ y, (len(self.keys),))

    def project(self, residual, tangent, chart_hessian, parameter_column):
        """Work pullback; retain raw end actions and constraint-normal component.

        The normal component is a Euclidean covector split, not unique joint
        multipliers or individually measured support reactions. At equilibrium
        the entire raw residual is the constraint reaction (resisting sign).
        """
        n = len(self.keys)
        p = self.projection
        r = real_array(residual, (n,))
        k = real_array(tangent, (n, n))
        h = real_array(chart_hessian, (n, n))
        g = real_array(parameter_column, (n,))
        reduced = p.T @ r
        reaction = r - p @ (reduced / np.sum(p * p, axis=0))
        arrays = (reduced, p.T @ k @ p, p.T @ h @ p, p.T @ g, r, reaction)
        return ProjectedActions(*(real_array(a, a.shape) for a in arrays))
