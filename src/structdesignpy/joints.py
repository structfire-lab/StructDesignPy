"""Linear joint mechanics in global axes, adapted from the FD101 S75 joint ports."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import fsum

from structdesignpy.assembly import NodalLoad
from structdesignpy.core.element_inputs import exact_real, real_array
from structdesignpy.core import Dof, Support
from structdesignpy.constraints.affine import AffineTie
from structdesignpy.core.node_geometry import registered_offset
from structdesignpy.constraints.rigid_link import rigid_link_rows
from structdesignpy.elements.spatial import SPATIAL_DOFS
from structdesignpy.elements.spring import LinearSpring3D
from structdesignpy.solvers.linear_static import LinearMember, LinearStaticModel, LinearStaticResult

from .linear import LinearAnalysis


@dataclass(frozen=True, slots=True)
class JointPort:
    """An omitted axis is rigid. Zero releases it. A positive value adds a spring."""

    master: str
    slave: str
    stiffness: tuple[tuple[Dof, float], ...] = ()
    offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self):
        if (
            any(type(k) is not str or not k.strip() for k in (self.master, self.slave))
            or self.master == self.slave
        ):
            raise ValueError("two distinct joint nodes required")
        offset = tuple(real_array(self.offset_m, (3,)))
        values = tuple((d, exact_real(k, "stiffness")) for d, k in self.stiffness)
        if len(dict(values)) != len(values) or any(
            type(d) is not Dof or d not in SPATIAL_DOFS or k < 0 for d, k in values
        ):
            raise ValueError("distinct global axes with nonnegative stiffness required")
        if any(offset) and any(d < Dof.RX for d, _ in values):
            raise ValueError("translation compliance requires coincident nodes")
        object.__setattr__(self, "offset_m", offset)
        object.__setattr__(self, "stiffness", values)


@dataclass(frozen=True, slots=True)
class Reaction:
    """Signed physical support reaction in the specified global direction."""

    node: str
    dof: str
    value: float
    unit: str


@dataclass(frozen=True, slots=True)
class PortResponse:
    """Slave motion relative to the master arm and interface action on the slave."""

    master: str
    slave: str
    relative_translation_m: tuple
    relative_rotation_rad: tuple
    slave_force_N: tuple
    slave_moment_Nm: tuple


@dataclass(frozen=True, slots=True)
class JointFrameResult:
    """Physical reactions follow input support order. Raw results include auxiliary supports."""

    model: LinearStaticModel
    raw: LinearStaticResult
    reactions: tuple[Reaction, ...]
    ports: tuple[PortResponse, ...]


def _springs(ports):
    for port in ports:
        for dof, stiffness in port.stiffness:
            if stiffness:
                axis = tuple(float(i == int(dof) % 3) for i in range(3))
                mode = "translation" if dof < Dof.RX else "rotation"
                spring = LinearSpring3D(axis, stiffness, mode)
                name = f"port:{port.slave}:{dof.name}"
                yield LinearMember(name, (port.master, port.slave), spring)


def _constraints(ports, supports):
    # Split rigid rows before assembly. A fully prescribed row becomes an auxiliary
    # support. Every prescribed term also transfers the slave reaction by virtual work.
    fixed = {(s.node_id, s.dof): s.value for s in supports}
    transfer = {key: [] for key in fixed}
    ties, extra = [], []
    for port in ports:
        independent = dict(port.stiffness)
        for dof, row in rigid_link_rows(port.offset_m):
            if dof in independent:
                continue
            slave = (port.slave, dof)
            terms = []
            offset = 0.0
            for axis, coefficient in row:
                master = (port.master, axis)
                if master in fixed:
                    offset += coefficient * fixed[master]
                    transfer[master].append((slave, coefficient))
                else:
                    terms.append((master, coefficient))
            if terms:
                ties.append((slave, terms, offset))
            else:
                extra.append(Support(*slave, offset))
    return ties, extra, transfer


def _response(port, dofs, solution):
    def rows(node):
        return [dofs.index(node, d) for d in SPATIAL_DOFS]

    x = solution.displacement_glb
    master, slave = rows(port.master), rows(port.slave)
    delta = x[slave] - x[master]
    # Subtract the rotational contribution to the master arm using the same rigid rows.
    for dof, row in rigid_link_rows(port.offset_m)[:3]:
        delta[dof] -= sum(c * x[master[axis]] for axis, c in row if axis >= Dof.RX)
    action = solution.reaction_glb[slave].copy()
    for dof, stiffness in port.stiffness:
        action[dof] = -stiffness * delta[dof]
    return PortResponse(
        port.master,
        port.slave,
        tuple(delta[:3]),
        tuple(delta[3:]),
        tuple(action[:3]),
        tuple(action[3:]),
    )


@dataclass(frozen=True, slots=True, eq=False, init=False)
class JointFrame:
    """Prepare one model for repeated joint load cases and shared elastic modes."""

    analysis: LinearAnalysis
    ports: tuple[JointPort, ...]
    supports: tuple[Support, ...]
    _transfer: tuple[tuple[tuple[int, float], ...], ...]

    def __init__(
        self,
        nodes_m: Mapping[str, object] | Iterable[str],
        members: Iterable[LinearMember],
        supports: Iterable[Support],
        ports: Iterable[JointPort],
    ):
        ports, supports = tuple(ports), tuple(supports)
        if any(type(p) is not JointPort for p in ports):
            raise TypeError("JointPort required")
        if any(type(s) is not Support or s.dof not in SPATIAL_DOFS for s in supports):
            raise ValueError("mechanical Support records required")
        slaves = {p.slave for p in ports}
        if len(slaves) != len(ports) or slaves.intersection(p.master for p in ports):
            raise ValueError("duplicate, chained or cyclic joint")
        if any(s.node_id in slaves for s in supports):
            raise ValueError("support the master, not the dependent joint")

        ties, extra, transfer = _constraints(ports, supports)
        model = LinearStaticModel(nodes_m, (*members, *_springs(ports)), (*supports, *extra))
        dofs = model.dofs
        for p in ports:
            if any(dofs.active_dofs_by_node.get(n) != SPATIAL_DOFS for n in (p.master, p.slave)):
                raise ValueError("each port requires two six-DOF frame nodes")
            registered_offset(model.node_coordinates_m, p.master, p.slave, p.offset_m)

        def numbered(terms):
            return tuple((dofs.index(*key), c) for key, c in terms)

        constraints = tuple(
            AffineTie(dofs.index(*slave), numbered(terms), offset) for slave, terms, offset in ties
        )
        reactions = tuple(numbered(transfer[s.node_id, s.dof]) for s in supports)
        object.__setattr__(self, "analysis", LinearAnalysis(model, ties=constraints))
        object.__setattr__(self, "ports", ports)
        object.__setattr__(self, "supports", supports)
        object.__setattr__(self, "_transfer", reactions)

    @property
    def model(self) -> LinearStaticModel:
        return self.analysis.model

    def solve_static(self, nodal_loads: Iterable[NodalLoad] = ()) -> JointFrameResult:
        result = self.analysis.solve_static(nodal_loads)
        raw = result.equilibrium.reaction_glb
        dofs = self.model.dofs
        reactions = []
        for s, terms in zip(self.supports, self._transfer, strict=True):
            value = raw[dofs.index(s.node_id, s.dof)] + fsum(c * raw[j] for j, c in terms)
            unit = "N" if s.dof < Dof.RX else "N m"
            reactions.append(Reaction(s.node_id, s.dof.name, float(value), unit))
        return JointFrameResult(
            self.model,
            result,
            tuple(reactions),
            tuple(_response(p, dofs, result.equilibrium) for p in self.ports),
        )


def solve_joint_frame(nodes_m, members, supports, ports, nodal_loads=()) -> JointFrameResult:
    """Prepare and solve a single static joint load case."""
    return JointFrame(nodes_m, members, supports, ports).solve_static(nodal_loads)
