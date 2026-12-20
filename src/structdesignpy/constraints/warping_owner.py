"""GEN typed coordinate identity and first-scope warping ownership admission."""

from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType

from ..core.dof import Dof


def _identity(value):
    if type(value) is not str or not value.strip() or '\0' in value:
        raise ValueError('explicit identity required')
    return value


class OwnerKind(Enum):
    TWIST_RATE = 'TWIST_RATE'
    INDEPENDENT_ALPHA = 'INDEPENDENT_ALPHA'


@dataclass(frozen=True, slots=True)
class CoordinateKey:
    """A mechanical coordinate or a typed scalar warping coordinate with field identity."""

    node_id: str
    dof: Dof
    rate_owner: str | None = None
    owner_kind: OwnerKind | None = None
    field_identity: str | None = None

    def __post_init__(self):
        _identity(self.node_id)
        if type(self.dof) is not Dof:
            raise ValueError('exact Dof required')
        if self.dof is Dof.W:
            _identity(self.rate_owner)
            if type(self.owner_kind) is not OwnerKind:
                raise ValueError('explicit physical owner kind required')
            _identity(self.field_identity)
        elif any(v is not None for v in (self.rate_owner, self.owner_kind, self.field_identity)):
            raise ValueError('mechanical coordinates cannot have scalar owner metadata')

    @property
    def conjugate(self):
        if self.owner_kind is OwnerKind.INDEPENDENT_ALPHA:
            return 'alpha_end_action'
        if self.owner_kind is OwnerKind.TWIST_RATE:
            return 'bimoment'
        return 'force' if self.dof in (Dof.UX, Dof.UY, Dof.UZ) else 'moment'

    @property
    def units(self):
        if self.dof is Dof.W:
            return ('1/m', 'N m^2')
        if self.dof in (Dof.UX, Dof.UY, Dof.UZ):
            return ('m', 'N')
        return ('rad', 'N m')


def admit_warping_owners(members):
    """Bind each W end to one physical field. Shared W requires a future receipt.

    Geometry equality or matching caller-supplied strings alone does not prove
    continuity of the axial warping displacement field.
    """
    by_node = {}
    owner_nodes = {}
    for member in members:
        owners = member.warping_owners
        if Dof.W not in member.element.node_dofs:
            if owners is not None:
                raise ValueError("warping ownership on a member without W")
            continue
        if owners is None:
            owners = tuple(
                CoordinateKey(
                    node,
                    Dof.W,
                    f"{member.element_id}:{end}",
                    OwnerKind.TWIST_RATE,
                    f"{member.element_id}:reference-twist-rate",
                )
                for end, node in enumerate(member.nodes)
            )
        for node, key in zip(member.nodes, owners, strict=True):
            if (
                type(key) is not CoordinateKey
                or key.node_id != node
                or key.dof is not Dof.W
                or key.owner_kind is not OwnerKind.TWIST_RATE
            ):
                raise ValueError("W element requires its end's TWIST_RATE coordinate, not alpha")
            if node in by_node:
                raise ValueError(f"unverified shared W at node {node!r}")
            if key.rate_owner in owner_nodes:
                raise ValueError("one warping rate owner cannot bind two nodes")
            by_node[node] = key
            owner_nodes[key.rate_owner] = node
    return MappingProxyType(by_node)
