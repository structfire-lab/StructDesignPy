"""Ambient partial-interaction column. Compression input positive, internal tension positive."""

from dataclasses import dataclass
from math import fsum

import numpy as np

from ..assembly import ElementGroup
from ..core.element_inputs import exact_real, real_array
from structdesignpy.core import Dof, DofManager, ElementDofSpec, Support
from structdesignpy.constraints.affine import AffineTie, Transformation
from ..elements.common_bending_2d import gauss_stations
from ..elements.partial_bending import PartialBeam
from ..materials.ambient import MaterialBlockOwner, MaterialPointState, StationOwner
from ..materials.axial_bond import BondTrial
from ..sections.two_group_section import GroupSection
from .axial_bearing import BearingMember, _density, _PeakError, _permanent_slip, _plate
from .sparse_equilibrium import reduce_tangent, solve_reduced


@dataclass(frozen=True, slots=True, eq=False)
class PartialColumn:
    """Pinned translations laterally, optional end rotation restraints on increments.

    Both axial fields are supported below. Offset is the signed transverse
    position of a dead compressive force line relative to the reference chord.
    Without a bearing, the top is tied unless free_core_top explicitly releases
    the core axial end. This release leaves line shear and common bending active.
    """

    member: BearingMember
    section: GroupSection
    bow_m: float = 0.0
    offset_m: float = 0.0
    fixed_base: bool = False
    fixed_top: bool = False
    cubic_common: bool = False
    free_core_top: bool = False

    def __post_init__(self):
        if type(self.member) is not BearingMember or self.member.bond is None:
            raise ValueError("Explicit line law required")
        if type(self.free_core_top) is not bool or (
            self.free_core_top and self.member.bearing_N_m is not None
        ):
            raise ValueError("A free core top cannot also have a bearing")
        s = self.section
        if type(s) is not GroupSection or np.ptp(s.y_m) == 0:
            raise ValueError("Expected a fiber section with depth")
        if type(self.cubic_common) is not bool:
            raise ValueError("Explicit boolean required for cubic common displacement")
        if type(self.fixed_base) is not bool or type(self.fixed_top) is not bool:
            raise ValueError("Specify rotation supports as booleans")
        for name in ("bow_m", "offset_m"):
            object.__setattr__(self, name, exact_real(getattr(self, name), name))
        for g, area in zip(("t", "c"), (self.member.tube_m2, self.member.core_m2), strict=True):
            if not np.isclose(s.area_m2[np.asarray(s.groups) == g].sum(), area, rtol=1e-12, atol=0):
                raise ValueError("Fiber and bar areas differ")

    @property
    def length_m(self):
        return sum(self.member.lengths_m)

    def reference(self):
        """Stress-free transverse coordinates and slopes at the nodes."""
        k = np.pi / self.length_m
        x = np.r_[0.0, np.cumsum(self.member.lengths_m)]
        v = self.bow_m * np.sin(k * x)
        v[-1] = 0.0
        return np.column_stack((v, self.bow_m * k * np.cos(k * x)))


@dataclass(frozen=True, slots=True, eq=False)
class SegmentState:
    stations: tuple[tuple[MaterialPointState, MaterialPointState], ...]
    bond: MaterialPointState


@dataclass(frozen=True, slots=True, eq=False)
class ColumnStep:
    generation: int
    load_N: float
    pose: np.ndarray
    shared_m: np.ndarray
    shared_residual_N: np.ndarray
    reaction: np.ndarray
    resultants: np.ndarray
    plate_core_N: float
    history: tuple[SegmentState, ...]
    interfaces: tuple[BondTrial, ...]
    iterations: int
    residual_ratio: float


@dataclass(frozen=True, slots=True, eq=False)
class ColumnPath:
    model: PartialColumn
    accepted: tuple[ColumnStep, ...]
    status: str
    failed_target_N: float | None
    strict_support: bool = False

    def cut(self, generation, x_m):
        """Axial compression from the two free bodies of one accepted generation."""
        if type(generation) is not int or not 1 <= generation <= len(self.accepted):
            raise ValueError("Expected an accepted generation")
        step = self.accepted[generation - 1]
        x = exact_real(x_m, "x_m")
        if x < 0 or x > self.model.length_m:
            raise ValueError("Cut outside member")
        below, above = [], []
        left = 0.0
        for h, bond in zip(self.model.member.lengths_m, step.interfaces, strict=True):
            a, b = bond.traction_N_m
            mid = (a + b) / 2
            span = (b - a) * np.sqrt(3.0)
            right = left + h
            if x >= right:
                below.append(h * mid)
            elif x <= left:
                above.append(h * mid)
            else:
                # Integrate the two subintervals directly using their midpoints.
                below.append((x - left) * (mid - 0.5 * span * (right - x) / h))
                above.append((right - x) * (mid + 0.5 * span * (x - left) / h))
            left = right
        core = step.plate_core_N - fsum(above)
        return ColumnCut(
            x,
            float(step.load_N - core),
            float(core),
            float(step.reaction[0, 0] - fsum(below)),
            float(step.reaction[0, 1] + fsum(below)),
        )


@dataclass(frozen=True, slots=True)
class ColumnCut:
    """Compression positive. The first pair is recovered from the loaded end."""

    x_m: float
    tube_N: float
    core_N: float
    base_side_tube_N: float
    base_side_core_N: float


def support_moment(model, reaction):
    """Moment about the base for this end-loaded column. Free rotations are excluded."""
    r = real_array(reaction, (len(model.member.lengths_m) + 1, 4))
    return fsum(
        (
            model.length_m * r[-1, 2],
            r[0, 3] if model.fixed_base else 0.0,
            r[-1, 3] if model.fixed_top else 0.0,
        )
    )


@dataclass(slots=True)
class _Evaluation:
    reduced: np.ndarray
    tangent: np.ndarray
    residual: np.ndarray
    resultants: np.ndarray
    plate: float
    history: tuple
    interfaces: tuple
    energy: float


class _Column:
    def __init__(self, c):
        self.c = c
        m = c.member
        n = len(m.lengths_m)
        self.laws = (m.tube, m.core)
        # Private scalar slots, not spatial nodal translation labels.
        nodes = [
            tuple(f"{i}/{name}" for name in ("tube", "core", "v", "theta")) for i in range(n + 1)
        ]
        private = [(f"e{i}/first", f"e{i}/second") if c.cubic_common else () for i in range(n)]
        spec = ElementDofSpec(
            "partial",
            tuple(f"e{i}" for i in range(n)),
            tuple(nodes[i] + nodes[i + 1] + private[i] for i in range(n)),
            (Dof.UX,),
        )
        fixed = [*nodes[0][:3], nodes[-1][2]]
        if c.fixed_base:
            fixed.append(nodes[0][3])
        if c.fixed_top:
            fixed.append(nodes[-1][3])
        dofs = DofManager(
            tuple(a for node in nodes + private for a in node),
            (spec,),
            tuple(Support(a, Dof.UX) for a in fixed),
        )
        self.ids = np.array([[dofs.index(a, Dof.UX) for a in node] for node in nodes])
        self.private = np.array(
            [[dofs.index(a, Dof.UX) for a in pair] for pair in private], dtype=int
        )
        self.group = ElementGroup.from_spec(spec, dofs)
        tube, core = self.ids[-1, :2]
        ties = (
            (AffineTie(int(core), ((int(tube), 1.0),)),)
            if m.bearing_N_m is None and not c.free_core_top
            else ()
        )
        self.basis = Transformation(dofs, ties)
        scale = np.ones(dofs.n_total)
        scale[self.ids[:, 3]] = 1 / c.length_m
        self.scale = scale[list(self.basis.independent_dofs)]
        self.initial = c.reference()
        self.beams = tuple(PartialBeam(h, c.section, m.shear_N_m2, m.bond) for h in m.lengths_m)
        self.points = tuple(np.flatnonzero(np.asarray(c.section.groups) == g) for g in ("t", "c"))
        self.weights = tuple(gauss_stations(h)[1] for h in m.lengths_m)

        def station(i, j):
            owner = StationOwner(f"e{i}", f"gauss{j}")
            return tuple(
                law.initialize(self.points[z]).bind_virgin(MaterialBlockOwner(owner, z))
                for z, law in enumerate(self.laws)
            )

        self.start = tuple(
            SegmentState(tuple(station(i, j) for j in range(len(self.weights[i]))), beam.virgin)
            for i, beam in enumerate(self.beams)
        )

    def segment(self, i, local, old):
        states = []
        values = []
        work = 0.0
        sec = self.c.section

        def material(x, ids, strain):
            nonlocal work
            j = len(states)
            sigma = np.empty_like(strain)
            mod = np.empty_like(strain)
            blocks = []
            for z, law in enumerate(self.laws):
                slots = self.points[z]
                parent = old.stations[j][z]
                if (
                    not self.start[i].stations[j][z].shares_contract(parent)
                    or parent.generation != old.bond.generation
                ):
                    raise ValueError("Foreign station or generation")
                e = strain[slots]
                trial = law.evaluate(parent, e)
                sigma[slots] = trial.stress_Pa
                mod[slots] = trial.tangent_Pa
                work += self.weights[i][j] * (sec.area_m2[slots] @ _density(law, trial, e))
                blocks.append(trial.trial)
            states.append(tuple(blocks))
            values.append(sec.strain_map.T @ (sec.area_m2 * sigma))
            return ids, sigma, mod

        trial = self.beams[i].evaluate(
            old.bond,
            local[:8],
            material,
            initial=self.initial[i : i + 2].ravel(),
            shared_m=local[8:] if self.c.cubic_common else None,
        )
        state = SegmentState(tuple(states), trial.bond.trial)
        return trial, state, values, work + trial.bond.potential_J

    def evaluate(self, history, u, p):
        m = self.c.member
        local = self.group.gather(u)
        forces = np.empty_like(local)
        tangents = np.empty((*local.shape, local.shape[1]))
        new = []
        bonds = []
        section = []
        moment = p * self.c.offset_m
        work = p * local[-1, 4] - moment * (local[-1, 7] - local[0, 3])
        for i, (q, old) in enumerate(zip(local, history, strict=True)):
            t, state, values, energy = self.segment(i, q, old)
            forces[i] = t.force
            tangents[i] = t.tangent
            new.append(state)
            section.append(values)
            bonds.append(t.bond)
            work += energy
        plate = (
            0.0
            if self.c.free_core_top
            else _plate(m, local[-1, 4:6], forces[-1, 4:6], tangents[-1, 4:6, 4:6])
        )
        if m.bearing_N_m is not None:
            work += 0.5 * plate**2 / m.bearing_N_m
        forces[-1, 4] += p
        forces[0, 3] += moment
        forces[-1, 7] -= moment
        residual = self.group.scatter(forces)
        return _Evaluation(
            self.basis.project(residual),
            tangents,
            residual,
            np.array(section),
            float(plate),
            tuple(new),
            tuple(bonds),
            float(work),
        )

    def norm(self, t):
        return float(np.linalg.norm(t.reduced * self.scale))

    def unloaded(self, history):
        """Kinematic initial iterate only. Do not restore any past load or trial."""
        m = self.c.member
        slip = _permanent_slip(np.concatenate([h.bond.field("plastic_m") for h in history]))
        u = np.zeros(self.ids.size + self.private.size)
        if "plastic" in history[0].stations[0][0].field_names:
            area = self.c.section.area_m2[self.points[0]]
            extension = [
                sum(
                    w * (area @ st[0].field("plastic"))
                    for st, w in zip(h.stations, weights, strict=True)
                )
                / m.tube_m2
                for h, weights in zip(history, self.weights, strict=True)
            ]
            u[self.ids[1:, 0]] = np.cumsum(extension)
        if m.bearing_N_m is None and not self.c.free_core_top:
            slip[-1] = 0.0
        u[self.ids[:, 1]] = u[self.ids[:, 0]] - slip
        mean = u[self.ids[:, :2]].mean(axis=1)
        u[self.private] = np.column_stack((2 * mean[:-1] + mean[1:], mean[:-1] + 2 * mean[1:])) / 3
        return u

    def advance(self, history, u, p, old_load, limit, *, strict_support=False):
        t = self.evaluate(history, u, p)
        if self.c.cubic_common and p == 0 and old_load > 0:
            guess = self.unloaded(history)
            try:
                initial = self.evaluate(history, guess, p)
            except _PeakError:
                pass
            else:
                if initial.energy < t.energy:
                    u, t = guess, initial
        scale = max(1.0, p, old_load)
        for i in range(limit + 1):
            norm = self.norm(t)
            balanced = norm <= 1e-9 * scale
            if balanced and (
                not strict_support or abs(support_moment(self.c, t.residual[self.ids])) <= 1e-5
            ):
                return (u, t, i, norm / scale), "ACCEPTED"
            if i == limit:
                return None, "SUPPORT_MOMENT_LIMIT" if balanced else "CORRECTION_LIMIT"
            tangent = reduce_tangent(self.group.scatter_tangent(t.tangent), self.basis)
            dq = solve_reduced(tangent, -t.reduced)
            du = self.basis.matrix @ dq
            slope = t.reduced @ dq
            if slope >= 0:
                return None, "NON_DESCENT"
            step = 1.0
            if self.c.member.bearing_N_m is not None:
                a, b = self.ids[-1, :2]
                closure = u[b] - u[a] - self.c.member.clearance_m
                delta = du[b] - du[a]
                if closure > 0 and delta < -closure:
                    step = min(1.0, np.nextafter(-closure / delta, 1.0))
            for j in range(np.finfo(float).nmant + 1):
                alpha = step * 0.5**j
                v = u + alpha * du
                if np.array_equal(v, u):
                    return None, "STAGNATION"
                try:
                    trial = self.evaluate(history, v, p)
                except _PeakError:
                    continue
                small = abs(alpha * slope) <= 64 * np.finfo(float).eps * max(1.0, abs(t.energy))
                if (not small and trial.energy <= t.energy + 1.0e-4 * alpha * slope) or (
                    small and self.norm(trial) < norm
                ):
                    u, t = v, trial
                    break
            else:
                return None, "NO_ADMISSIBLE_DESCENT"
        raise AssertionError("Unreachable")


def solve_column(model, loads_N, *, max_iterations=30, strict_support=False):
    """Advance absolute compressions. Failure preserves the accepted prefix.

    Opt in to the additional absolute support moment check for this research model.
    This does not change the scaled free residual or bypass the line search.
    """
    if (
        type(model) is not PartialColumn
        or type(strict_support) is not bool
        or type(max_iterations) is not int
        or not 1 <= max_iterations <= 30
    ):
        raise ValueError("Invalid model or iteration limit")
    loads = tuple(exact_real(x, "compression_N") for x in loads_N)
    if not loads or min(loads) < 0:
        raise ValueError("Nonnegative compression history required")
    system = _Column(model)
    u = np.zeros(system.ids.size + system.private.size)
    accepted = []
    for p in loads:
        old = accepted[-1] if accepted else None
        parent = old.history if old else system.start
        try:
            result, status = system.advance(
                parent,
                u,
                p,
                old.load_N if old else 0.0,
                max_iterations,
                strict_support=strict_support,
            )
        except ArithmeticError as exc:
            result, status = None, f"{type(exc).__name__}: {exc}"
        if result is None:
            return ColumnPath(model, tuple(accepted), status, p, strict_support)
        u, t, it, ratio = result
        # One publication boundary for all elements, material blocks, poses and reactions.
        step = ColumnStep(
            len(accepted) + 1,
            p,
            real_array(u[system.ids], system.ids.shape),
            real_array(u[system.private], system.private.shape),
            real_array(t.residual[system.private], system.private.shape),
            real_array(t.residual[system.ids], system.ids.shape),
            real_array(t.resultants, t.resultants.shape),
            t.plate,
            t.history,
            t.interfaces,
            it,
            ratio,
        )
        accepted.append(step)
    return ColumnPath(model, tuple(accepted), "COMPLETED", None, strict_support)
