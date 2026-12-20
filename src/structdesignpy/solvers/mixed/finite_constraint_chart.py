"""One-level finite rigid links on a typed, current left-exponential chart."""

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from structdesignpy.core.element_inputs import real_array
from structdesignpy.core.dof import Dof
from structdesignpy.constraints.warping_owner import CoordinateKey
from structdesignpy.core.kinematics.rigid_link import FiniteRigidLink3D
from structdesignpy.core.kinematics.spatial import NodePose3D

from .coordinate_graph import CoordinateGraph


@dataclass(frozen=True, slots=True)
class RigidEdge:
    """Explicit mechanical relation; never ties scalar warping owners."""

    master: str
    slave: str
    link: FiniteRigidLink3D


def _arm_hessians(offset_m):
    """Origin Hessian of exp([omega]x) p, with global spatial axes."""
    basis = np.eye(3)
    hessian = np.empty((3, 3, 3))
    for a in range(3):
        for b in range(a, 3):
            column = 0.5 * (
                np.cross(basis[a], np.cross(basis[b], offset_m))
                + np.cross(basis[b], np.cross(basis[a], offset_m))
            )
            hessian[:, a, b] = hessian[:, b, a] = column
    return hessian


@dataclass(frozen=True, slots=True, eq=False)
class FiniteConstraintChart:
    """Local chart at explicit compatible poses, not an equilibrium authority.

    Derivatives are at y=0 only. Graph mechanical offsets must be zero;
    nonzero prescribed configurations belong in the supplied base poses.
    Scalar graph offsets are absolute values, not chart increments.
    """

    graph: CoordinateGraph
    chart_id: str
    poses: object
    scalar_values: object
    edges: tuple
    free_keys: tuple
    projection: np.ndarray
    mapping_hessians: np.ndarray
    root_projection: np.ndarray
    node_indices: object

    @classmethod
    def build(cls, graph, chart_id, poses, scalar_values, edges):
        if type(graph) is not CoordinateGraph:
            raise ValueError('typed coordinate graph required')
        if type(chart_id) is not str or not chart_id.strip():
            raise ValueError('explicit chart identity required')
        poses, scalar_values, edges = dict(poses), dict(scalar_values), tuple(edges)
        keys = graph.keys
        nodes = {key.node_id for key in keys if key.dof is not Dof.W}
        w_keys = {key for key in keys if key.dof is Dof.W}
        if set(poses) != nodes or any(type(p) is not NodePose3D for p in poses.values()):
            raise ValueError('complete exact base poses required')
        if set(scalar_values) != w_keys:
            raise ValueError('complete scalar owner values required')
        # Check frame endpoints and the existing graph's absolute scalar relations.
        for member in graph.members:
            frame = member.definition.frame
            for node, position in zip(member.nodes, (frame.origin_m, frame.end_m), strict=True):
                if poses[node].reference_position_m != position:
                    raise ValueError('base pose reference differs from member frame')
        for key in w_keys:
            scalar_values[key] = float(real_array([scalar_values[key]], (1,))[0])
        scalar_free = np.array([
            scalar_values[k] if k.dof is Dof.W else 0.0 for k in graph.free_keys
        ])
        origin = graph.expand(scalar_free)
        for i, key in enumerate(keys):
            if key.dof is Dof.W:
                if not np.isclose(origin[i], scalar_values[key], rtol=1e-12, atol=0):
                    raise ValueError('base scalar violates graph relation')
            elif graph.offset[i] != 0.0:
                raise ValueError('nonzero mechanical chart offset unsupported')
        if not edges or any(type(e) is not RigidEdge for e in edges):
            raise ValueError('explicit rigid edges required')
        slaves = {e.slave for e in edges}
        masters = {e.master for e in edges}
        if (len(slaves) != len(edges) or slaves & masters or not (slaves | masters) <= nodes):
            raise ValueError('one-level disjoint slave topology required')
        indices = {node: tuple(keys.index(CoordinateKey(node, d)) for d in Dof if d is not Dof.W)
                   for node in nodes}
        # A separately prescribed slave mechanical component requires a nonlinear
        # inverse constraint solve; do not silently discard that condition.
        for edge in edges:
            if type(edge.link) is not FiniteRigidLink3D:
                raise ValueError('exact finite rigid link required')
            if any(keys[i] not in graph.free_keys for i in indices[edge.slave]):
                raise ValueError('slave mechanical support unsupported')
            kin = edge.link.kinematics(poses[edge.master])
            if kin.slave_pose != poses[edge.slave]:
                raise ValueError('base slave pose must match exact link kinematics')
        keep = [j for j, k in enumerate(graph.free_keys)
                if not (k.node_id in slaves and k.dof is not Dof.W)]
        free = tuple(graph.free_keys[j] for j in keep)
        if not free:
            raise ValueError('nonempty reduced chart required')
        B = graph.projection[:, keep]
        n, m = B.shape
        P, C = B.copy(), np.zeros((n, m, m))
        for edge in edges:
            master, slave = list(indices[edge.master]), list(indices[edge.slave])
            kin = edge.link.kinematics(poses[edge.master])
            P[slave] = kin.jacobian @ B[master]
            spin = B[master[3:]]
            # Fill only one triangle; symmetry is an analytic property, not repair.
            arm = _arm_hessians(kin.current_offset_m)
            for i in range(m):
                for j in range(i, m):
                    value = np.einsum('a,kab,b->k', spin[:, i], arm, spin[:, j])
                    C[slave[:3], i, j] = C[slave[:3], j, i] = value
        arrays = tuple(real_array(a, a.shape) for a in (P, C, B))
        return cls(graph, chart_id, MappingProxyType(poses), MappingProxyType(scalar_values),
                   edges, free, *arrays, MappingProxyType(indices))

    def increments(self, reduced):
        """Exact finite mapping within principal left chart (rotation norm < pi)."""
        y = real_array(reduced, (len(self.free_keys),))
        q = self.root_projection @ y
        for indices in self.node_indices.values():
            if np.linalg.norm(q[list(indices[3:])]) >= np.pi:
                raise ValueError('rotation increment at or beyond pi unsupported')
        for edge in self.edges:
            master = list(self.node_indices[edge.master])
            slave = list(self.node_indices[edge.slave])
            p = np.asarray(edge.link.kinematics(self.poses[edge.master]).current_offset_m)
            spin = q[master[3:]]
            # Rodrigues difference avoids subtracting nearly equal positions.
            angle = np.linalg.norm(spin)
            first = np.cross(spin, p)
            delta = np.sinc(angle / np.pi) * first
            delta += 0.5 * np.sinc(angle / (2 * np.pi))**2 * np.cross(spin, first)
            q[slave[:3]] = q[master[:3]] + delta
            q[slave[3:]] = spin
        return real_array(q, q.shape)

    def trial_configuration(self, reduced):
        """Return independent trial pose/scalar dictionaries, never publish state."""
        q = self.increments(reduced)
        poses = {}
        for node, indices in self.node_indices.items():
            local = q[list(indices)]
            poses[node] = self.poses[node].trial(local[:3], local[3:])
        # Derive slave pose through the canonical link to preserve exact compatibility.
        for edge in self.edges:
            poses[edge.slave] = edge.link.kinematics(poses[edge.master]).slave_pose
        scalars = {
            k: float(real_array([self.scalar_values[k] + q[i]], (1,))[0])
            for i, k in enumerate(self.graph.keys) if k.dof is Dof.W
        }
        return MappingProxyType(poses), MappingProxyType(scalars)
