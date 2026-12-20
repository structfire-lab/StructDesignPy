"""Explicit mass assembly on the existing DofManager, CSR and affine map."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from structdesignpy.assembly import CSRMatrix, assemble_csr
from structdesignpy.core.element_inputs import exact_real, real_array
from structdesignpy.core import Dof, DofManager
from structdesignpy.constraints.affine import Transformation
from structdesignpy.solvers.sparse_equilibrium import reduce_tangent


@dataclass(frozen=True, slots=True)
class NodalInertia:
    """Diagonal point inertia [kg for U*, kg m² for R*], already in global axes."""

    node_id: str
    dof: Dof
    value: float

    def __post_init__(self):
        if type(self.node_id) is not str or not self.node_id.strip():
            raise ValueError("explicit node ID required")
        if type(self.dof) is not Dof or self.dof is Dof.W:
            raise ValueError("only mechanical translational/rotational inertia admitted")
        value = exact_real(self.value, "nodal inertia")
        if value <= 0:
            raise ValueError("positive nodal inertia required; omit zero")
        object.__setattr__(self, "value", value)


def _admit_mass(value, n):
    matrix = real_array(value, (n, n))
    # Explicit element operators from the declared symmetric energy. Do not
    # repair externally supplied unsymmetric contributions.
    if not np.array_equal(matrix, matrix.T):
        raise ValueError("exact symmetric element mass required")
    diag = np.diag(matrix)
    if np.any(diag < 0) or np.any(matrix[diag == 0, :] != 0):
        raise ValueError("invalid zero/negative mass diagonal")
    active = diag > 0
    if np.any(active):
        d = np.sqrt(diag[active])
        scaled = (matrix[np.ix_(active, active)] / d[:, None]) / d[None, :]
        if not np.isfinite(scaled).all():
            raise ValueError("unrepresentable mass scaling")
        eigs = np.linalg.eigvalsh(scaled / 2 + scaled.T / 2)
        if eigs[0] < -64 * np.finfo(float).eps * n * eigs[-1]:
            raise ValueError("indefinite element mass")
    return matrix


def assemble_mass(dofs, element_mass, nodal_inertias=()):
    """Exactly one explicit global-layout mass per existing element ID.

    Zero contributions (e.g. massless spring) must be supplied explicitly.
    No new DOF or CoordinateKey, no implicit density and no W inertia.
    Point inertias are unique per existing mechanical DOF. The existing
    assemble_csr is the matrix scatter implementation, not duplicated here.
    """
    if type(dofs) is not DofManager or not isinstance(element_mass, Mapping):
        raise ValueError("DofManager and explicit element-ID mapping required")
    ids = {eid for group in dofs.group_ids for eid in dofs.element_ids(group)}
    if set(element_mass) != ids:
        raise ValueError("element masses must cover exactly existing element IDs")
    warping = {
        dofs.index(node, Dof.W) for node, labels in dofs.active_dofs_by_node.items()
        if Dof.W in labels
    }
    groups = {}
    for group in dofs.group_ids:
        maps = dofs.element_index(group)
        matrices = []
        for eid, indices in zip(dofs.element_ids(group), maps, strict=True):
            matrix = _admit_mass(element_mass[eid], len(indices))
            excluded = [j for j, index in enumerate(indices) if index in warping]
            if np.any(matrix[excluded, :] != 0):
                raise ValueError("W inertia not admitted")
            matrices.append(matrix)
        groups[group] = np.stack(matrices)
    distributed = assemble_csr(dofs, groups).stiffness
    seen, point_indices, point_values = set(), [], []
    for point in nodal_inertias:
        if type(point) is not NodalInertia:
            raise ValueError("NodalInertia records required")
        index = dofs.index(point.node_id, point.dof)
        if index in seen:
            raise ValueError("duplicate nodal inertia; combine explicitly")
        seen.add(index)
        point_indices.append(index)
        point_values.append(point.value)
    rows = np.repeat(np.arange(dofs.n_total), np.diff(distributed.indptr))
    return CSRMatrix.from_coo(
        np.r_[rows, np.asarray(point_indices, dtype=int)],
        np.r_[distributed.indices, np.asarray(point_indices, dtype=int)],
        np.r_[distributed.data, point_values],
        distributed.shape,
    )


def project_mass(mass, transformation):
    """Reuse P.T M P. Offset is not a mass coordinate; no condensation."""
    if type(mass) is not CSRMatrix or type(transformation) is not Transformation:
        raise ValueError("CSR mass and exact constant affine Transformation required")
    return reduce_tangent(mass, transformation)
