"""Extend an admitted finite chart by mechanical-only nodes, without creating W owners."""

from dataclasses import dataclass

import numpy as np

from .coordinate_graph import CoordinateGraph
from .finite_constraint_chart import FiniteConstraintChart, RigidEdge
from structdesignpy.core.element_inputs import real_array
from structdesignpy.core.dof import Dof
from structdesignpy.constraints.warping_owner import CoordinateKey
from structdesignpy.core.kinematics.spatial import NodePose3D

from .publication import MechanicalMember


_MECHANICAL = tuple(d for d in Dof if d is not Dof.W)
_ROTATIONS = (Dof.RX, Dof.RY, Dof.RZ)


@dataclass(frozen=True, slots=True)
class MechanicalNode:
    """A reference pose and explicit zero-increment supports; never a W owner."""

    node_id: str
    pose: NodePose3D
    fixed_dofs: tuple[Dof, ...]

    def __post_init__(self):
        if (type(self.node_id) is not str or not self.node_id
                or self.node_id.strip() != self.node_id or '\0' in self.node_id
                or type(self.pose) is not NodePose3D):
            raise ValueError('explicit mechanical node identity and pose required')
        if (type(self.fixed_dofs) is not tuple
                or any(type(d) is not Dof or d not in _MECHANICAL for d in self.fixed_dofs)
                or len(set(self.fixed_dofs)) != len(self.fixed_dofs)):
            raise ValueError('unique typed mechanical supports required')
        if sum(d not in self.fixed_dofs for d in _ROTATIONS) == 2:
            raise ValueError('two-axis finite rotational support unsupported')


def extend_chart(anchor, nodes, mechanical, *, additional_edges=()):
    """Preserve old coordinates/witnesses; append explicit mechanical-only blocks.

    Supports are zero increments at the supplied base pose. Existing constraints
    cannot be edited. New finite edges use the existing one-level chart contract.
    The result remains a dense research chart, not a general SpatialModel.
    """
    if type(anchor) is not FiniteConstraintChart:
        raise ValueError('exact base chart required')
    nodes, mechanical, additional_edges = tuple(nodes), tuple(mechanical), tuple(additional_edges)
    if not nodes or any(type(n) is not MechanicalNode for n in nodes):
        raise ValueError('explicit additional mechanical nodes required')
    if not mechanical or any(type(m) is not MechanicalMember for m in mechanical):
        raise ValueError('explicit mechanical member roster required')
    ids = {n.node_id for n in nodes}
    if len(ids) != len(nodes) or ids & set(anchor.poses):
        raise ValueError('duplicate or existing mechanical node')
    if any(type(e) is not RigidEdge or e.slave not in ids for e in additional_edges):
        raise ValueError('additional edge must have a new slave node')
    poses = dict(anchor.poses)
    poses.update((n.node_id, n.pose) for n in nodes)
    used = {n for m in mechanical for n in m.nodes}
    if not ids <= used or not used <= set(poses):
        raise ValueError('unused new node or foreign mechanical member endpoint')
    for member in mechanical:
        if tuple(poses[n].reference_position_m for n in member.nodes) != (
            member.element.reference_endpoints_m
        ):
            raise ValueError('mechanical reference endpoints mismatch')
    base = anchor.graph
    keys = tuple(CoordinateKey(n.node_id, d) for n in nodes for d in _MECHANICAL)
    free = tuple(CoordinateKey(n.node_id, d) for n in nodes for d in _MECHANICAL
                 if d not in n.fixed_dofs)
    old_n, old_m = base.projection.shape
    projection = np.zeros((old_n+len(keys), old_m+len(free)))
    projection[:old_n, :old_m] = base.projection
    offset = np.concatenate((base.offset, np.zeros(len(keys))))
    for j, key in enumerate(free):
        projection[old_n+keys.index(key), old_m+j] = 1.
    graph = CoordinateGraph(
        (*base.keys, *keys), base.members, (*base.free_keys, *free),
        real_array(offset, offset.shape), real_array(projection, projection.shape),
        base.member_indices, base.witnesses,
    )
    return FiniteConstraintChart.build(
        graph, anchor.chart_id, poses, anchor.scalar_values, (*anchor.edges, *additional_edges),
    )
