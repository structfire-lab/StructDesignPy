"""Ambient material-point state and detached constitutive evaluations."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Protocol

import numpy as np

from ..core.element_inputs import exact_real, real_array


@dataclass(frozen=True, slots=True)
class MaterialIdentity:
    """Explicit law/version/parameters, independent of the Python class locator."""

    law: str
    version: str
    parameters: str

    def __post_init__(self):
        for value in (self.law, self.version, self.parameters):
            if type(value) is not str or not value.strip() or "\0" in value:
                raise ValueError("explicit material identity required")


@dataclass(frozen=True, slots=True, eq=False)
class StationOwner:
    """In-process authority for one element integration station."""

    element_id: str
    station_id: str

    def __post_init__(self):
        for identifier in (self.element_id, self.station_id):
            if type(identifier) is not str or not identifier.strip() or "\0" in identifier:
                raise ValueError("explicit element and station identities required")


@dataclass(frozen=True, slots=True, eq=False)
class MaterialBlockOwner:
    """A point owner is this block capability paired with its ordered point ID."""

    station: StationOwner
    block_index: int

    def __post_init__(self):
        if (
            type(self.station) is not StationOwner
            or type(self.block_index) is not int
            or self.block_index < 0
        ):
            raise ValueError("valid station and material block index required")


@dataclass(frozen=True, slots=True, eq=False, init=False)
class MaterialPointState:
    """Ordered IDs and immutable-backed floating-point fields for one material block."""

    identity: MaterialIdentity
    owner: MaterialBlockOwner | None
    generation: int
    _station_revision: object | None
    _ids: bytes
    _fields: Mapping[str, bytes]

    def __init__(
        self,
        identity: MaterialIdentity,
        ids: np.ndarray,
        fields: Mapping[str, object],
        *,
        owner: MaterialBlockOwner | None = None,
        generation: int = 0,
    ):
        if owner is not None and type(owner) is not MaterialBlockOwner:
            raise ValueError("valid material block owner required")
        if type(generation) is not int or generation < 0:
            raise ValueError("valid material block generation required")
        if type(identity) is not MaterialIdentity:
            raise ValueError("MaterialIdentity required")
        raw = np.asarray(ids)
        if (
            raw.ndim != 1
            or raw.dtype != np.int64
            or not raw.size
            or (raw < 0).any()
            or np.unique(raw).size != raw.size
        ):
            raise ValueError("nonnegative unique int64 material point IDs required")
        if not isinstance(fields, Mapping):
            raise ValueError("material state fields must be a mapping")
        frozen = {}
        for name, field in fields.items():
            if type(name) is not str or not name.strip():
                raise ValueError("nonempty material state field names required")
            frozen[name] = real_array(field, raw.shape).tobytes()
        object.__setattr__(self, "identity", identity)
        object.__setattr__(self, "owner", owner)
        object.__setattr__(self, "_station_revision", None)
        object.__setattr__(self, "generation", generation)
        object.__setattr__(self, "_ids", raw.tobytes())
        object.__setattr__(self, "_fields", MappingProxyType(frozen))

    @property
    def point_ids(self) -> np.ndarray:
        return np.frombuffer(self._ids, dtype=np.int64)

    @property
    def field_names(self) -> tuple[str, ...]:
        return tuple(self._fields)

    def field(self, name: str) -> np.ndarray:
        return np.frombuffer(self._fields[name], dtype=np.float64)

    def shares_contract(self, other) -> bool:
        return (
            type(other) is MaterialPointState
            and self.identity == other.identity
            and self.owner is other.owner
            and self._ids == other._ids
            and self.field_names == other.field_names
        )

    def bind_virgin(self, owner: MaterialBlockOwner) -> "MaterialPointState":
        if self.owner is not None or self.generation != 0:
            raise ValueError("only a virgin material block may be bound")
        return MaterialPointState(
            self.identity,
            self.point_ids,
            {name: self.field(name) for name in self.field_names},
            owner=owner,
        )

    def _seal_station(self, revision: object) -> "MaterialPointState":
        if self.owner is None or self._station_revision is not None:
            raise ValueError("unsealed station block required")
        sealed = object.__new__(MaterialPointState)
        for attr in ("identity", "owner", "generation", "_ids", "_fields"):
            object.__setattr__(sealed, attr, getattr(self, attr))
        object.__setattr__(sealed, "_station_revision", revision)
        return sealed

    def advance(self, fields: Mapping[str, object]) -> "MaterialPointState":
        """Build a detached successor bound to the same point owner."""
        return MaterialPointState(
            self.identity,
            self.point_ids,
            fields,
            owner=self.owner,
            generation=self.generation + 1,
        )


@dataclass(frozen=True, slots=True, eq=False)
class MaterialTrial:
    """Constitutive result bound to exactly one accepted parent."""

    parent: MaterialPointState
    trial: MaterialPointState
    stress_Pa: np.ndarray
    tangent_Pa: np.ndarray

    def __post_init__(self):
        if (
            type(self.parent) is not MaterialPointState
            or not self.parent.shares_contract(self.trial)
            or self.trial.generation != self.parent.generation + 1
        ):
            raise ValueError("material trial identity, field layout or point order changed")
        shape = self.parent.point_ids.shape
        object.__setattr__(self, "stress_Pa", real_array(self.stress_Pa, shape))
        object.__setattr__(self, "tangent_Pa", real_array(self.tangent_Pa, shape))


class AmbientUniaxialLaw(Protocol):
    @property
    def identity(self) -> MaterialIdentity: ...

    def initialize(self, point_ids: np.ndarray) -> MaterialPointState: ...

    def evaluate(self, parent: MaterialPointState, strain: np.ndarray) -> MaterialTrial: ...


@dataclass(frozen=True, slots=True)
class LinearElasticMaterial:
    """Manufactured ambient control law; stores the last evaluated total strain."""

    E_Pa: float

    def __post_init__(self):
        value = exact_real(self.E_Pa, "E_Pa")
        if value <= 0:
            raise ValueError("positive elastic modulus required")
        object.__setattr__(self, "E_Pa", value)

    @property
    def identity(self) -> MaterialIdentity:
        return MaterialIdentity("structfem.elastic_uniaxial", "1", self.E_Pa.hex())

    def initialize(self, point_ids):
        return MaterialPointState(self.identity, point_ids, {"strain": np.zeros(len(point_ids))})

    def evaluate(self, parent, strain):
        if parent.identity != self.identity or parent.field_names != ("strain",):
            raise ValueError("state does not belong to this elastic law")
        current = real_array(strain, parent.point_ids.shape)
        trial = parent.advance({"strain": current})
        return MaterialTrial(
            parent,
            trial,
            self.E_Pa * current,
            np.full(current.shape, self.E_Pa),
        )
