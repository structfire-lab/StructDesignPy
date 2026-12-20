"""Sparse current-chart projection and local rigid-arm curvature blocks.

The existing validated dense topology is the admission boundary. Recentring
never rebuilds its global rank-three mapping array. The original graph is
retained for member and warping ownership, not a fully sparse model builder.
"""
from dataclasses import dataclass, replace
from types import MappingProxyType

import numpy as np
from scipy.sparse import csr_matrix

from .finite_constraint_chart import (
    FiniteConstraintChart, _arm_hessians,
)
from structdesignpy.assembly import CSRMatrix
from structdesignpy.core.element_inputs import real_array
from structdesignpy.core.dof import Dof

from .sparse_newton import _canonical


def scipy_csr(matrix):
    return csr_matrix((matrix.data, matrix.indices, matrix.indptr), shape=matrix.shape)


@dataclass(frozen=True, slots=True, eq=False)
class ArmBlock:
    """Only the slave translations and active master spin columns have curvature."""

    rows: tuple
    columns: tuple
    hessians: np.ndarray


@dataclass(frozen=True, slots=True, eq=False)
class SparseConstraintChart:
    graph: object
    chart_id: str
    poses: object
    scalar_values: object
    edges: tuple
    free_keys: tuple
    node_indices: object
    affine_projection: CSRMatrix
    affine_free_rows: tuple
    root_projection: CSRMatrix
    projection: CSRMatrix
    blocks: tuple[ArmBlock, ...]

    @classmethod
    def from_anchor(cls, anchor):
        if type(anchor) is not FiniteConstraintChart:
            raise ValueError('validated dense anchor required')
        graph = anchor.graph
        affine = _canonical(csr_matrix(graph.projection))
        slaves = {edge.slave for edge in anchor.edges}
        keep = [i for i, k in enumerate(graph.free_keys)
                if not (k.node_id in slaves and k.dof is not Dof.W)]
        if anchor.free_keys != tuple(graph.free_keys[i] for i in keep):
            raise ValueError('sparse anchor free roster differs')
        B = _canonical(scipy_csr(affine)[:, keep])
        if _canonical(scipy_csr(B) - csr_matrix(anchor.root_projection)).nnz:
            raise ValueError('sparse anchor root projection differs')
        rows = tuple(graph.keys.index(k) for k in graph.free_keys)
        chart = cls(graph, anchor.chart_id, anchor.poses, anchor.scalar_values,
                    anchor.edges, anchor.free_keys, anchor.node_indices, affine, rows, B, B, ())
        chart = chart._recenter(anchor.chart_id, anchor.poses, anchor.scalar_values)
        # Admission comparison only; iteration never constructs a dense chart.
        if _canonical(scipy_csr(chart.projection) - csr_matrix(anchor.projection)).nnz:
            raise ValueError('sparse anchor projection differs')
        return chart

    def _recenter(self, tag, poses, scalars):
        B = scipy_csr(self.root_projection)
        P = B.tolil(copy=True)
        blocks = []
        for edge in self.edges:
            master = list(self.node_indices[edge.master])
            slave = list(self.node_indices[edge.slave])
            kin = edge.link.kinematics(poses[edge.master])
            if kin.slave_pose != poses[edge.slave]:
                raise ValueError('incompatible slave pose')
            P[slave, :] = csr_matrix(kin.jacobian) @ B[master, :]
            spin = B[master[3:], :]
            columns = tuple(map(int, np.unique(spin.indices)))
            if len(columns) > 3:
                raise ValueError('nonlocal master spin unsupported')
            local = spin[:, list(columns)].toarray()
            arm = _arm_hessians(kin.current_offset_m)
            C = np.zeros((3, len(columns), len(columns)))
            for i in range(len(columns)):
                for j in range(i, len(columns)):
                    C[:, i, j] = C[:, j, i] = np.einsum(
                        'a,kab,b->k', local[:, i], arm, local[:, j]
                    )
            blocks.append(ArmBlock(tuple(slave[:3]), columns, real_array(C, C.shape)))
        # Scalar constraints are invariant under the one-level mechanical links.
        values = np.array([scalars[k] if k.dof is Dof.W else 0. for k in self.free_keys])
        absolute = self.graph.offset + B @ values
        for i, key in enumerate(self.graph.keys):
            if key.dof is Dof.W and not np.isclose(absolute[i], scalars[key], rtol=1e-12, atol=0):
                raise ValueError('base scalar violates graph relation')
        P = P.tocsr()
        # Same affine variation-space check as the legacy finite pullback.
        Q = P[list(self.affine_free_rows), :]
        if _canonical(scipy_csr(self.affine_projection) @ Q - P).nnz:
            raise ValueError('finite chart outside affine graph variation space')
        return replace(self, chart_id=tag, poses=MappingProxyType(dict(poses)),
                       scalar_values=MappingProxyType(dict(scalars)),
                       projection=_canonical(P), blocks=tuple(blocks))

    def curvature(self, residual):
        """Contract the total raw NET residual directly into local reduced blocks."""
        r = real_array(residual, (len(self.graph.keys),))
        rows, cols, values = [], [], []
        for block in self.blocks:
            local = np.einsum('i,ijk->jk', r[list(block.rows)], block.hessians)
            i, j = np.nonzero(local)
            columns = np.asarray(block.columns, dtype=int)
            rows.extend(columns[i])
            cols.extend(columns[j])
            values.extend(local[i, j])
        m = len(self.free_keys)
        return CSRMatrix.from_coo(rows, cols, values, (m, m))

    def increments(self, reduced):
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
            angle = np.linalg.norm(spin)
            first = np.cross(spin, p)
            delta = np.sinc(angle / np.pi) * first
            delta += 0.5 * np.sinc(angle / (2 * np.pi))**2 * np.cross(spin, first)
            q[slave[:3]] = q[master[:3]] + delta
            q[slave[3:]] = spin
        return real_array(q, q.shape)

    def trial(self, tag, reduced):
        q = self.increments(reduced)
        poses = {}
        for node, indices in self.node_indices.items():
            local = q[list(indices)]
            poses[node] = self.poses[node].trial(local[:3], local[3:])
        for edge in self.edges:
            poses[edge.slave] = edge.link.kinematics(poses[edge.master]).slave_pose
        scalars = {k: float(real_array([self.scalar_values[k] + q[i]], (1,))[0])
                   for i, k in enumerate(self.graph.keys) if k.dof is Dof.W}
        return self._recenter(tag, poses, scalars)
