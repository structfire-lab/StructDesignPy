"""Immutable element-group topology and deterministic local-response scatter."""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from structdesignpy.core._immutable import _immutable_array
from structdesignpy.core import Dof, DofManager, ElementDofSpec
from .csr import CSRMatrix


def _label(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _real_array(
    values: object,
    *,
    field: str,
    ndim: int,
    shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    raw = np.asarray(values)
    if raw.ndim != ndim:
        raise ValueError(f"{field} must be a {ndim}-dimensional array")
    if (
        not np.issubdtype(raw.dtype, np.number)
        or np.issubdtype(raw.dtype, np.complexfloating)
        or np.issubdtype(raw.dtype, np.bool_)
    ):
        raise ValueError(f"{field} must contain real numeric values")
    result = np.asarray(raw, dtype=np.float64)
    if shape is not None and result.shape != shape:
        raise ValueError(f"{field} has an invalid shape")
    if not np.isfinite(result).all():
        raise ValueError(f"{field} must contain only finite values")
    return result


@dataclass(frozen=True, init=False)
class ElementGroup:
    """Immutable connectivity and global DOF map for a homogeneous element group.

    Instances are factory-only: use ``ElementGroup.from_spec(spec, dofs)``.
    Direct construction is disabled so an arbitrary DOF map cannot bypass the
    authoritative ``DofManager`` mapping check.

    The group preserves the element and node order supplied by ``ElementDofSpec``.
    ``gather`` extracts element-local vectors from a global vector. ``scatter``
    coalesces local element vectors into global order through canonical CSR.
    ``scatter_tangent`` performs the equivalent operation for local tangents.
    """

    group_id: str
    element_ids: tuple[str, ...]
    connectivity: tuple[tuple[str, ...], ...]
    node_dofs: tuple[Dof, ...]
    dof_map: np.ndarray
    global_dof_count: int

    def __new__(cls, *args: object, **kwargs: object) -> "ElementGroup":
        raise TypeError("ElementGroup is factory-only; use ElementGroup.from_spec(spec, dofs)")

    def __copy__(self) -> "ElementGroup":
        return self

    def __deepcopy__(self, memo: dict[int, object]) -> "ElementGroup":
        return self

    def __reduce__(self):
        return self._from_snapshot, (
            self.group_id,
            self.element_ids,
            self.connectivity,
            self.node_dofs,
            self.dof_map,
            self.global_dof_count,
        )

    def __post_init__(self) -> None:
        group_id = _label(self.group_id, "group_id")
        element_ids = tuple(_label(item, "element_id") for item in self.element_ids)
        connectivity = tuple(
            tuple(_label(node_id, "connectivity node_id") for node_id in row)
            for row in self.connectivity
        )
        node_dofs = tuple(self.node_dofs)
        if not element_ids or len(element_ids) != len(connectivity):
            raise ValueError("element_ids and connectivity must have the same non-zero length")
        if len(set(element_ids)) != len(element_ids):
            raise ValueError("element_ids must be unique within a group")
        if not node_dofs or any(not isinstance(dof, Dof) for dof in node_dofs):
            raise ValueError("node_dofs must contain Dof members")
        if len(set(node_dofs)) != len(node_dofs):
            raise ValueError("node_dofs must be unique")
        if tuple(sorted(node_dofs, key=int)) != node_dofs:
            raise ValueError("node_dofs must follow canonical Dof order")
        node_count = len(connectivity[0])
        if node_count < 2 or any(len(row) != node_count for row in connectivity):
            raise ValueError("connectivity rows must have a common node count of at least two")
        if any(len(set(row)) != len(row) for row in connectivity):
            raise ValueError("an element cannot repeat a node_id")
        if (
            isinstance(self.global_dof_count, (bool, np.bool_))
            or not isinstance(self.global_dof_count, (int, np.integer))
            or self.global_dof_count < 1
        ):
            raise ValueError("global_dof_count must be a positive integer")

        raw_map = np.asarray(self.dof_map)
        expected_shape = (len(element_ids), node_count * len(node_dofs))
        if raw_map.ndim != 2 or raw_map.shape != expected_shape:
            raise ValueError("dof_map dimensions do not match connectivity and node_dofs")
        if not np.issubdtype(raw_map.dtype, np.integer) or np.issubdtype(raw_map.dtype, np.bool_):
            raise ValueError("dof_map must contain integer indices")
        dof_map = np.asarray(raw_map, dtype=np.int64)
        if np.any(dof_map < 0) or np.any(dof_map >= int(self.global_dof_count)):
            raise ValueError("dof_map index is outside the global DOF range")
        if any(len(set(row.tolist())) != len(row) for row in dof_map):
            raise ValueError("an element dof_map row must contain unique global indices")

        object.__setattr__(self, "group_id", group_id)
        object.__setattr__(self, "element_ids", element_ids)
        object.__setattr__(self, "connectivity", connectivity)
        object.__setattr__(self, "node_dofs", node_dofs)
        object.__setattr__(self, "dof_map", _immutable_array(dof_map, np.int64))
        object.__setattr__(self, "global_dof_count", int(self.global_dof_count))

    @classmethod
    def from_spec(cls, spec: ElementDofSpec, dofs: DofManager) -> "ElementGroup":
        """Build a group only when its topology exactly matches the DOF manager."""
        if type(spec) is not ElementDofSpec or type(dofs) is not DofManager:
            raise ValueError("spec and dofs must be ElementDofSpec and DofManager")
        if spec.group_id not in dofs.group_ids:
            raise ValueError(f"unknown element group: {spec.group_id!r}")
        if dofs.element_ids(spec.group_id) != spec.element_ids:
            raise ValueError("element_ids do not match the DofManager group")
        expected = np.asarray(
            [
                [dofs.index(node_id, dof) for node_id in row for dof in spec.node_dofs]
                for row in spec.connectivity
            ],
            dtype=np.int64,
        )
        actual = dofs.element_index(spec.group_id)
        if actual.shape != expected.shape or not np.array_equal(actual, expected):
            raise ValueError("connectivity and node_dofs do not match the DofManager map")
        return cls._from_snapshot(
            spec.group_id,
            spec.element_ids,
            spec.connectivity,
            spec.node_dofs,
            actual,
            dofs.n_total,
        )

    @classmethod
    def _from_snapshot(
        cls,
        group_id: str,
        element_ids: tuple[str, ...],
        connectivity: tuple[tuple[str, ...], ...],
        node_dofs: tuple[Dof, ...],
        dof_map: np.ndarray,
        global_dof_count: int,
    ) -> "ElementGroup":
        """Construct an immutable group and validate its topology and map invariants."""
        instance = object.__new__(cls)
        object.__setattr__(instance, "group_id", group_id)
        object.__setattr__(instance, "element_ids", element_ids)
        object.__setattr__(instance, "connectivity", connectivity)
        object.__setattr__(instance, "node_dofs", node_dofs)
        object.__setattr__(instance, "dof_map", dof_map)
        object.__setattr__(instance, "global_dof_count", global_dof_count)
        instance.__post_init__()
        return instance

    @property
    def n_elements(self) -> int:
        return len(self.element_ids)

    @property
    def local_dof_count(self) -> int:
        return int(self.dof_map.shape[1])

    def gather(self, global_values: Iterable[float]) -> np.ndarray:
        """Gather a global displacement/state vector into element-local order."""
        values = _real_array(
            global_values,
            field="global_values",
            ndim=1,
            shape=(self.global_dof_count,),
        )
        return _immutable_array(values[self.dof_map], np.float64)

    def scatter(self, local_values: object) -> np.ndarray:
        """Scatter local element vectors and sum shared-DOF contributions."""
        values = _real_array(
            local_values,
            field="local_values",
            ndim=2,
            shape=(self.n_elements, self.local_dof_count),
        )
        rows = self.dof_map.reshape(-1)
        cols = np.zeros(len(rows), dtype=np.int64)
        vector = CSRMatrix.from_coo(
            rows,
            cols,
            values.reshape(-1),
            (self.global_dof_count, 1),
        ).matvec((1.0,))
        return _immutable_array(vector, np.float64)

    def scatter_tangent(self, local_matrices: object) -> CSRMatrix:
        """Scatter local element tangent matrices into canonical global CSR."""
        shape = (self.n_elements, self.local_dof_count, self.local_dof_count)
        matrices = _real_array(
            local_matrices,
            field="local_matrices",
            ndim=3,
            shape=shape,
        )
        rows = np.broadcast_to(self.dof_map[:, :, None], shape).reshape(-1)
        cols = np.broadcast_to(self.dof_map[:, None, :], shape).reshape(-1)
        return CSRMatrix.from_coo(
            rows,
            cols,
            matrices.reshape(-1),
            (self.global_dof_count, self.global_dof_count),
        )
