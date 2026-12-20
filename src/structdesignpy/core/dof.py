"""Deterministic active-DOF numbering for the initial structural kernel."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import IntEnum
from math import isfinite
from types import MappingProxyType

import numpy as np

from structdesignpy.core._immutable import _immutable_array


class Dof(IntEnum):
    """Global structural DOF labels; values define the canonical local order."""

    UX = 0
    UY = 1
    UZ = 2
    RX = 3
    RY = 4
    RZ = 5
    W = 6


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _dof(value: object) -> Dof:
    if not isinstance(value, Dof):
        raise ValueError("DOF labels must be Dof members")
    return value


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
class Support:
    """One prescribed nodal displacement in the native units of its DOF."""

    node_id: str
    dof: Dof
    value: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "node_id", _text(self.node_id, "node_id"))
        object.__setattr__(self, "dof", _dof(self.dof))
        object.__setattr__(self, "value", _finite(self.value, "support value"))


@dataclass(frozen=True)
class ElementDofSpec:
    """Connectivity and per-node DOFs for one homogeneous element group."""

    group_id: str
    element_ids: tuple[str, ...]
    connectivity: tuple[tuple[str, ...], ...]
    node_dofs: tuple[Dof, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "group_id", _text(self.group_id, "group_id"))
        element_ids = tuple(_text(value, "element_id") for value in self.element_ids)
        connectivity = tuple(
            tuple(_text(node_id, "connectivity node_id") for node_id in row)
            for row in self.connectivity
        )
        node_dofs = tuple(_dof(value) for value in self.node_dofs)
        if not element_ids or len(element_ids) != len(connectivity):
            raise ValueError("element_ids and connectivity must have the same non-zero length")
        if len(set(element_ids)) != len(element_ids):
            raise ValueError("element_ids must be unique within a group")
        if not node_dofs or len(set(node_dofs)) != len(node_dofs):
            raise ValueError("node_dofs must be non-empty and unique")
        if tuple(sorted(node_dofs, key=int)) != node_dofs:
            raise ValueError("node_dofs must follow canonical Dof order")
        node_count = len(connectivity[0])
        if node_count < 2 or any(len(row) != node_count for row in connectivity):
            raise ValueError("connectivity rows must have a common node count of at least two")
        if any(len(set(row)) != len(row) for row in connectivity):
            raise ValueError("an element cannot repeat a node_id")
        object.__setattr__(self, "element_ids", element_ids)
        object.__setattr__(self, "connectivity", connectivity)
        object.__setattr__(self, "node_dofs", node_dofs)


class DofManager:
    """Assign global indices to active DOFs in deterministic natural order.

    Node IDs are sorted by Python string ordering. Within each node, active DOFs
    follow the numeric order of :class:`Dof`. Element maps retain connectivity
    order and the canonical per-node DOF order. RCM is intentionally not
    implemented in this NumPy-only V1 increment.
    """

    def __init__(
        self,
        node_ids: Iterable[str],
        groups: Iterable[ElementDofSpec],
        supports: Iterable[Support] = (),
        *,
        renumber: str = "natural",
    ) -> None:
        if renumber != "natural":
            raise ValueError("only renumber='natural' is implemented; RCM is deferred")
        raw_node_ids = tuple(_text(value, "node_id") for value in node_ids)
        if not raw_node_ids or len(set(raw_node_ids)) != len(raw_node_ids):
            raise ValueError("node_ids must be non-empty and unique")
        node_set = set(raw_node_ids)
        group_rows = tuple(groups)
        if not group_rows or any(type(group) is not ElementDofSpec for group in group_rows):
            raise ValueError("at least one ElementDofSpec is required")
        group_ids = tuple(group.group_id for group in group_rows)
        if len(set(group_ids)) != len(group_ids):
            raise ValueError("group_id values must be unique")

        element_ids: set[str] = set()
        active: dict[str, set[Dof]] = {node_id: set() for node_id in raw_node_ids}
        for group in group_rows:
            for element_id in group.element_ids:
                if element_id in element_ids:
                    raise ValueError("element_ids must be unique across groups")
                element_ids.add(element_id)
            for row in group.connectivity:
                unknown = set(row).difference(node_set)
                if unknown:
                    raise ValueError(f"unknown node_id in connectivity: {sorted(unknown)!r}")
                for node_id in row:
                    active[node_id].update(group.node_dofs)

        unused = sorted(node_id for node_id, dofs in active.items() if not dofs)
        if unused:
            raise ValueError(f"nodes without active DOFs are not allowed: {unused!r}")

        canonical_nodes = tuple(sorted(raw_node_ids))
        active_by_node = {
            node_id: tuple(sorted(active[node_id], key=int)) for node_id in canonical_nodes
        }
        index: dict[tuple[str, Dof], int] = {}
        for node_id in canonical_nodes:
            for dof in active_by_node[node_id]:
                index[(node_id, dof)] = len(index)

        ordered_groups = tuple(sorted(group_rows, key=lambda group: group.group_id))
        element_maps: dict[str, np.ndarray] = {}
        element_ids_by_group: dict[str, tuple[str, ...]] = {}
        for group in ordered_groups:
            maps = np.empty(
                (len(group.element_ids), len(group.connectivity[0]) * len(group.node_dofs)),
                dtype=np.int64,
            )
            for element_index, row in enumerate(group.connectivity):
                local = [index[(node_id, dof)] for node_id in row for dof in group.node_dofs]
                maps[element_index, :] = local
            element_maps[group.group_id] = _immutable_array(maps, np.int64)
            element_ids_by_group[group.group_id] = group.element_ids

        support_rows = tuple(supports)
        if any(type(support) is not Support for support in support_rows):
            raise ValueError("supports must contain Support records")
        support_keys = [(support.node_id, support.dof) for support in support_rows]
        if len(set(support_keys)) != len(support_keys):
            raise ValueError("duplicate support constraints are not allowed")
        fixed_values_by_index: dict[int, float] = {}
        for support in support_rows:
            key = (support.node_id, support.dof)
            if key not in index:
                raise ValueError(
                    f"support references an unknown or inactive DOF: {support.node_id!r}, "
                    f"{support.dof.name}"
                )
            fixed_values_by_index[index[key]] = support.value

        fixed_dofs = tuple(sorted(fixed_values_by_index))
        free_dofs = tuple(i for i in range(len(index)) if i not in fixed_values_by_index)
        fixed_values = _immutable_array([fixed_values_by_index[i] for i in fixed_dofs], np.float64)
        permutation = _immutable_array(np.arange(len(index), dtype=np.int64), np.int64)
        inverse_permutation = _immutable_array(permutation, np.int64)

        self._node_ids = canonical_nodes
        self._active_by_node: Mapping[str, tuple[Dof, ...]] = MappingProxyType(active_by_node)
        self._index = MappingProxyType(index)
        self._element_maps = MappingProxyType(element_maps)
        self._element_ids_by_group = MappingProxyType(element_ids_by_group)
        self._group_ids = tuple(group.group_id for group in ordered_groups)
        self._fixed_dofs = fixed_dofs
        self._free_dofs = free_dofs
        self._fixed_values = fixed_values
        self._permutation = permutation
        self._inverse_permutation = inverse_permutation
        self._renumber = renumber

    @property
    def node_ids(self) -> tuple[str, ...]:
        return self._node_ids

    @property
    def group_ids(self) -> tuple[str, ...]:
        return self._group_ids

    @property
    def active_dofs_by_node(self) -> Mapping[str, tuple[Dof, ...]]:
        return self._active_by_node

    @property
    def n_total(self) -> int:
        return len(self._index)

    @property
    def n_dof(self) -> int:
        return self.n_total

    @property
    def fixed_dofs(self) -> tuple[int, ...]:
        return self._fixed_dofs

    @property
    def free_dofs(self) -> tuple[int, ...]:
        return self._free_dofs

    @property
    def fixed_values(self) -> np.ndarray:
        return self._fixed_values

    @property
    def permutation(self) -> np.ndarray:
        return self._permutation

    @property
    def inverse_permutation(self) -> np.ndarray:
        return self._inverse_permutation

    @property
    def renumber(self) -> str:
        return self._renumber

    def index(self, node_id: str, dof: Dof) -> int:
        key = (_text(node_id, "node_id"), _dof(dof))
        try:
            return self._index[key]
        except KeyError as exc:
            raise KeyError(f"inactive or unknown DOF: {key[0]!r}, {key[1].name}") from exc

    def element_index(self, group_id: str) -> np.ndarray:
        group_id = _text(group_id, "group_id")
        try:
            return self._element_maps[group_id]
        except KeyError as exc:
            raise KeyError(f"unknown element group: {group_id!r}") from exc

    def element_ids(self, group_id: str) -> tuple[str, ...]:
        group_id = _text(group_id, "group_id")
        try:
            return self._element_ids_by_group[group_id]
        except KeyError as exc:
            raise KeyError(f"unknown element group: {group_id!r}") from exc
