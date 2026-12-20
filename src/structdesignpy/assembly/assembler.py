"""Deterministic element scatter and nodal-load assembly for the 2D V1 kernel."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import isfinite

import numpy as np

from structdesignpy.core import Dof, DofManager
from .csr import CSRMatrix


def _finite(value: object, field: str) -> float:
    if isinstance(value, (bool, str, bytes)):
        raise ValueError(f"{field} must be a finite real number")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} must be a finite real number") from exc
    if not isfinite(result):
        raise ValueError(f"{field} must be a finite real number")
    return result


@dataclass(frozen=True)
class NodalLoad:
    """A scalar nodal load applied to one active degree of freedom."""

    node_id: str
    dof: Dof
    value: float

    def __post_init__(self) -> None:
        if not isinstance(self.node_id, str) or not self.node_id.strip():
            raise ValueError("node_id must be a non-empty string")
        if not isinstance(self.dof, Dof):
            raise ValueError("dof must be a Dof member")
        object.__setattr__(self, "value", _finite(self.value, "load value"))


@dataclass(frozen=True)
class SparseSystem:
    """Global stiffness and external load vector."""

    stiffness: CSRMatrix
    force: np.ndarray

    def __post_init__(self) -> None:
        if not isinstance(self.stiffness, CSRMatrix):
            raise ValueError("stiffness must be a CSRMatrix")
        force = np.asarray(self.force, dtype=np.float64)
        if force.shape != (self.stiffness.shape[0],) or not np.isfinite(force).all():
            raise ValueError("force must be a finite vector matching the system size")
        force = np.array(force, dtype=np.float64, copy=True)
        force.setflags(write=False)
        object.__setattr__(self, "force", force)


@dataclass(frozen=True)
class ReducedSystem:
    """System after elimination of prescribed DOFs."""

    stiffness: CSRMatrix
    force: np.ndarray

    def __post_init__(self) -> None:
        if not isinstance(self.stiffness, CSRMatrix):
            raise ValueError("stiffness must be a CSRMatrix")
        force = np.asarray(self.force, dtype=np.float64)
        if force.shape != (self.stiffness.shape[0],) or not np.isfinite(force).all():
            raise ValueError("reduced force must match the reduced stiffness size")
        force = np.array(force, dtype=np.float64, copy=True)
        force.setflags(write=False)
        object.__setattr__(self, "force", force)


def assemble_csr(
    dofs: DofManager,
    element_stiffness: Mapping[str, np.ndarray],
    nodal_loads: Iterable[NodalLoad] = (),
) -> SparseSystem:
    """Assemble element matrices through DofManager maps and coalesce COO terms."""
    if not isinstance(dofs, DofManager):
        raise ValueError("dofs must be a DofManager")
    if not isinstance(element_stiffness, Mapping):
        raise ValueError("element_stiffness must map group_id to element matrices")
    if set(element_stiffness) != set(dofs.group_ids):
        raise ValueError("element_stiffness must provide exactly one matrix array per group")

    coo_rows: list[np.ndarray] = []
    coo_cols: list[np.ndarray] = []
    coo_values: list[np.ndarray] = []
    for group_id in dofs.group_ids:
        maps = dofs.element_index(group_id)
        raw_matrices = np.asarray(element_stiffness[group_id])
        if raw_matrices.ndim != 3 or raw_matrices.shape[0] != maps.shape[0]:
            raise ValueError(f"invalid element stiffness shape for group {group_id!r}")
        local_size = maps.shape[1]
        if raw_matrices.shape[1:] != (local_size, local_size):
            raise ValueError(f"element matrix dimensions do not match group {group_id!r}")
        if (
            not np.issubdtype(raw_matrices.dtype, np.number)
            or np.issubdtype(raw_matrices.dtype, np.complexfloating)
            or np.issubdtype(raw_matrices.dtype, np.bool_)
        ):
            raise ValueError("element stiffness values must be real numeric values")
        matrices = np.asarray(raw_matrices, dtype=np.float64)
        if not np.isfinite(matrices).all():
            raise ValueError("element stiffness values must be finite")
        coo_rows.append(np.broadcast_to(maps[:, :, None], matrices.shape).reshape(-1))
        coo_cols.append(np.broadcast_to(maps[:, None, :], matrices.shape).reshape(-1))
        coo_values.append(matrices.reshape(-1))

    rows = np.concatenate(coo_rows) if coo_rows else np.empty(0, dtype=np.int64)
    cols = np.concatenate(coo_cols) if coo_cols else np.empty(0, dtype=np.int64)
    values = np.concatenate(coo_values) if coo_values else np.empty(0, dtype=np.float64)
    stiffness = CSRMatrix.from_coo(rows, cols, values, (dofs.n_total, dofs.n_total))

    return SparseSystem(stiffness, assemble_nodal_loads(dofs, nodal_loads))


def assemble_nodal_loads(dofs: DofManager, nodal_loads: Iterable[NodalLoad]) -> np.ndarray:
    """Assemble nodal loads in global DOF order, independently of stiffness."""
    force = np.zeros(dofs.n_total, dtype=np.float64)
    for load in nodal_loads:
        if type(load) is not NodalLoad:
            raise ValueError("nodal_loads must contain NodalLoad records")
        force[dofs.index(load.node_id, load.dof)] += load.value
    if not np.isfinite(force).all():
        raise ValueError("assembled force vector is nonfinite")
    return force


def reduce_system(system: SparseSystem, dofs: DofManager) -> ReducedSystem:
    """Eliminate prescribed DOFs, including the K_fc u_c correction."""
    if not isinstance(system, SparseSystem) or not isinstance(dofs, DofManager):
        raise ValueError("system and dofs must be SparseSystem and DofManager")
    if system.stiffness.shape != (dofs.n_total, dofs.n_total):
        raise ValueError("system dimensions do not match DofManager")
    free = np.asarray(dofs.free_dofs, dtype=np.int64)
    fixed = np.asarray(dofs.fixed_dofs, dtype=np.int64)
    reduced_stiffness = system.stiffness.principal_submatrix(free)
    reduced_force = np.array(system.force[free], copy=True)
    if len(fixed):
        coupling = system.stiffness.submatrix(free, fixed)
        reduced_force -= coupling.matvec(dofs.fixed_values)
    return ReducedSystem(reduced_stiffness, reduced_force)


def expand_displacement(free_displacement: Iterable[float], dofs: DofManager) -> np.ndarray:
    """Expand free solution values and prescribed support values to global order."""
    values = np.asarray(free_displacement)
    if values.ndim != 1 or values.shape != (len(dofs.free_dofs),):
        raise ValueError("free_displacement length does not match the free DOF set")
    if (
        not np.issubdtype(values.dtype, np.number)
        or np.issubdtype(values.dtype, np.complexfloating)
        or np.issubdtype(values.dtype, np.bool_)
    ):
        raise ValueError("free_displacement must contain real numeric values")
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("free_displacement must be finite")
    displacement = np.zeros(dofs.n_total, dtype=np.float64)
    displacement[np.asarray(dofs.fixed_dofs, dtype=np.int64)] = dofs.fixed_values
    displacement[np.asarray(dofs.free_dofs, dtype=np.int64)] = values
    displacement.setflags(write=False)
    return displacement


def recover_reactions(system: SparseSystem, displacement: Iterable[float]) -> np.ndarray:
    """Return the full residual K u - F, including free-DOF residuals."""
    values = np.asarray(displacement)
    if values.ndim != 1 or values.shape != (system.stiffness.shape[1],):
        raise ValueError("displacement length does not match the global system")
    residual = system.stiffness.matvec(values) - system.force
    residual.setflags(write=False)
    return residual
