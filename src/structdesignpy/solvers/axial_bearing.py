"""Ambient two-field compression path with independent bar histories and top bearing."""

from dataclasses import dataclass

import numpy as np

from ..assembly import ElementGroup
from ..core.element_inputs import exact_real, real_array
from structdesignpy.constraints.affine import AffineTie, Transformation
from ..materials.ambient import (
    LinearElasticMaterial,
    MaterialBlockOwner,
    MaterialIdentity,
    MaterialPointState,
    MaterialTrial,
    StationOwner,
)
from ..materials.axial_bond import BondTrial, BondYield, DistributedBond
from ..materials.plasticity import BilinearKinematicMaterial
from .partial_interaction import _chain
from .sparse_equilibrium import reduce_tangent, solve_reduced


class _PeakError(ArithmeticError):
    pass


@dataclass(frozen=True, slots=True)
class CompressionEnvelope:
    """Manufactured reversible parabola, tension free, ascending branch only."""

    E_Pa: float
    peak_Pa: float

    def __post_init__(self):
        for name in ("E_Pa", "peak_Pa"):
            value = exact_real(getattr(self, name), name)
            if value <= 0:
                raise ValueError("Positive compression parameters required")
            object.__setattr__(self, name, value)

    @property
    def identity(self):
        return MaterialIdentity(
            "structfem.reversible_compression", "1", self.E_Pa.hex() + "/" + self.peak_Pa.hex()
        )

    def initialize(self, ids):
        return MaterialPointState(self.identity, ids, {"strain": np.zeros(len(ids))})

    def evaluate(self, parent, strain):
        if parent.identity != self.identity or parent.field_names != ("strain",):
            raise ValueError("Incompatible compression history")
        e = real_array(strain, parent.point_ids.shape)
        ratio = -e * self.E_Pa / (2 * self.peak_Pa)
        if np.any(ratio >= 1):
            raise _PeakError("Ascending branch limit")
        stress = np.where(e <= 0, self.E_Pa * e * (1 - ratio / 2), 0.0)
        tangent = np.where(e <= 0, self.E_Pa * (1 - ratio), 0.0)
        return MaterialTrial(parent, parent.advance({"strain": e}), stress, tangent)


# Positive quadrature of stress along the reversible strain path.
_QX, _QW = np.polynomial.legendre.leggauss(16)
_RULE = (tuple((_QX + 1) / 2), tuple(_QW / 2))


@dataclass(frozen=True, slots=True)
class RationalCompression:
    """Ambient, reversible ascending curve. Compression is negative."""

    peak_Pa: float
    peak_strain: float

    def __post_init__(self):
        for name in ("peak_Pa", "peak_strain"):
            value = exact_real(getattr(self, name), name)
            if value <= 0:
                raise ValueError("Expected positive peak magnitude and strain")
            object.__setattr__(self, name, value)
        if not np.isfinite(1.5 * self.peak_Pa / self.peak_strain):
            raise ValueError("Nonfinite initial stiffness")

    @property
    def identity(self):
        return MaterialIdentity(
            "structfem.rational_compression",
            "1",
            self.peak_Pa.hex() + "/" + self.peak_strain.hex(),
        )

    def initialize(self, ids):
        return MaterialPointState(self.identity, ids, {"strain": np.zeros(len(ids))})

    def _ratio(self, e):
        r = -np.minimum(e, 0.0) / self.peak_strain
        if np.any(r >= 1):
            raise _PeakError("Ascending branch limit")
        return r

    def evaluate(self, parent, strain):
        if parent.identity != self.identity or parent.field_names != ("strain",):
            raise ValueError("Incompatible compression history")
        e = real_array(strain, parent.point_ids.shape)
        r = self._ratio(e)
        cube = r**3
        d = 2 + cube
        stress = -3 * self.peak_Pa * r / d
        tangent = 6 * self.peak_Pa / self.peak_strain * (1 - cube) / d**2
        return MaterialTrial(
            parent, parent.advance({"strain": e}), stress, np.where(e <= 0, tangent, 0.0)
        )

    def energy_density(self, strain):
        """Integral of stress from zero to the current strain in J/m³."""
        r = self._ratio(real_array(strain, np.shape(strain)))
        u = r[..., None] * _RULE[0]
        return 3 * self.peak_Pa * self.peak_strain * r * ((u / (2 + u**3)) @ _RULE[1])


@dataclass(frozen=True, slots=True)
class BearingMember:
    """Both bars seated at base. None means a tied plate, finite stiffness is unilateral."""

    lengths_m: tuple[float, ...]
    tube_m2: float
    core_m2: float
    tube: LinearElasticMaterial | BilinearKinematicMaterial
    core: LinearElasticMaterial | CompressionEnvelope | RationalCompression
    shear_N_m2: float
    bearing_N_m: float | None = None
    clearance_m: float = 0.0
    bond: BondYield | None = None

    def __post_init__(self):
        lengths = tuple(exact_real(x, "length") for x in self.lengths_m)
        object.__setattr__(self, "lengths_m", lengths)
        if not lengths or min(lengths) <= 0:
            raise ValueError("Positive segment lengths required")
        for key in ("tube_m2", "core_m2", "shear_N_m2", "clearance_m", "bearing_N_m"):
            if key == "bearing_N_m" and self.bearing_N_m is None:
                if self.clearance_m != 0:
                    raise ValueError("Tied plate cannot have clearance")
                continue
            v = exact_real(getattr(self, key), key)
            if v < 0 or (v == 0 and key not in ("shear_N_m2", "clearance_m")):
                raise ValueError("Invalid area, stiffness or clearance")
            object.__setattr__(self, key, v)
        if self.bond is not None and (type(self.bond) is not BondYield or self.shear_N_m2 <= 0):
            raise ValueError("A nonlinear bond requires positive interface stiffness")
        if type(self.tube) not in (LinearElasticMaterial, BilinearKinematicMaterial) or type(
            self.core
        ) not in (LinearElasticMaterial, CompressionEnvelope, RationalCompression):
            raise ValueError("Unsupported ambient law")


@dataclass(frozen=True, slots=True, eq=False)
class BearingStep:
    """Signed displacements. Report compressive resultants as positive."""

    load_N: float
    displacement_m: np.ndarray
    section_N: np.ndarray
    base_N: np.ndarray
    plate_core_N: float
    materials: tuple[MaterialPointState, MaterialPointState]
    iterations: int
    residual_N: float
    bond: BondTrial | None = None


@dataclass(frozen=True, slots=True)
class BearingPath:
    member: BearingMember
    accepted: tuple[BearingStep, ...]
    status: str
    failed_target_N: float | None


def _density(law, t, e):
    if type(law) is RationalCompression:
        return law.energy_density(e)
    if type(law) is CompressionEnvelope:
        ratio = -e * law.E_Pa / (2 * law.peak_Pa)
        density = np.where(e < 0, 0.5 * law.E_Pa * e**2 * (1 - ratio / 3), 0.0)
    elif type(law) is BilinearKinematicMaterial:
        plastic = t.trial.field("plastic")
        density = (
            0.5 * law.E_Pa * (e - plastic) ** 2
            + 0.5 * law.hardening_Pa * plastic**2
            + law.yield_Pa * abs(plastic - t.parent.field("plastic"))
        )
    else:
        density = 0.5 * law.E_Pa * e**2
    return density


def _plate(member, tip, force, tangent):
    """Add the end bearing in the ordered pair (tube, core)."""
    if member.bearing_N_m is None:
        return -force[1]
    overlap = tip[1] - tip[0] - member.clearance_m
    if overlap <= 0:
        return 0.0
    plate = member.bearing_N_m * overlap
    force += (-plate, plate)
    tangent += member.bearing_N_m * np.array([[1.0, -1.0], [-1.0, 1.0]])
    return plate


def _permanent_slip(plastic):
    """Extrapolate each Gauss pair and average the shared endpoint guesses."""
    z = plastic.reshape(-1, 2)
    half = (z[:, 1] - z[:, 0]) * np.sqrt(3) / 2
    mid = z.mean(axis=1)
    a, b = mid - half, mid + half
    return np.r_[0.0, (a[1:] + b[:-1]) / 2, b[-1]]


class _Chain:
    def __init__(self, m):
        self.m = m
        n = len(m.lengths_m)
        _, dofs, self.ids, spec = _chain(n, True)
        self.group = ElementGroup.from_spec(spec, dofs)
        a, b = map(int, self.ids[-1])
        self.basis = Transformation(
            dofs, (AffineTie(b, ((a, 1.0),)),) if m.bearing_N_m is None else ()
        )
        self.length = np.asarray(m.lengths_m)
        self.area = np.array([m.tube_m2, m.core_m2])
        self.diff = np.array([[-1.0, 0.0, 1.0, 0.0], [0.0, -1.0, 0.0, 1.0]])
        slip = np.array([[1.0, -1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -1.0]])
        gram = slip.T @ np.array([[2.0, 1.0], [1.0, 2.0]]) @ slip
        self.interface = (m.shear_N_m2 * self.length[:, None, None] / 6) * gram
        self.laws = (m.tube, m.core)
        owner = StationOwner("transfer", "segment_centers")
        self.start = tuple(
            law.initialize(np.arange(n, dtype=np.int64)).bind_virgin(MaterialBlockOwner(owner, j))
            for j, law in enumerate(self.laws)
        )

        self.bond = None
        if m.bond is not None:
            self.bond = DistributedBond(m.lengths_m, m.shear_N_m2, m.bond)
            self.start += (self.bond.start,)

    def unloaded_guess(self, parent):
        """Recover an initial guess from permanent strain and Gauss-point slip only."""
        u = np.zeros(self.ids.size)
        if type(self.m.tube) is BilinearKinematicMaterial:
            u[self.ids[1:, 0]] = np.cumsum(self.length * parent[0].field("plastic"))
        slip = _permanent_slip(parent[2].field("plastic_m"))
        u[self.ids[:, 1]] = u[self.ids[:, 0]] - slip
        if self.m.bearing_N_m is None:
            u[self.ids[-1, 1]] = u[self.ids[-1, 0]]
        return u

    def potential(self, u, p, trial):
        """Convex incremental potential including return-map dissipation at fixed parent."""
        work = p * u[self.ids[-1, 0]]
        for j, t in enumerate(trial[:2]):
            law = self.laws[j]
            e = t.trial.field("strain")
            density = _density(law, t, e)
            work += self.area[j] * (density @ self.length)
        slip = u[self.ids[:, 1]] - u[self.ids[:, 0]]
        if self.m.bearing_N_m is not None:
            work += 0.5 * self.m.bearing_N_m * max(0.0, slip[-1] - self.m.clearance_m) ** 2
        if self.bond is not None:
            return work + trial[2].potential_J
        work += (
            self.m.shear_N_m2
            / 6
            * (self.length @ (slip[:-1] ** 2 + slip[:-1] * slip[1:] + slip[1:] ** 2))
        )
        return work

    def response(self, parent, u, p):
        local = self.group.gather(u)
        strain = (local @ self.diff.T) / self.length[:, None]
        trial = tuple(law.evaluate(parent[j], strain[:, j]) for j, law in enumerate(self.laws))
        forces = np.column_stack([t.stress_Pa for t in trial]) * self.area
        moduli = np.column_stack([t.tangent_Pa for t in trial]) * self.area / self.length[:, None]
        if self.bond is None:
            shear = np.einsum('nij,nj->ni', self.interface, local)
            tangent = self.interface
        else:
            b = self.bond.evaluate(parent[2], local)
            shear, tangent = self.bond.operators(b)
            trial += (b,)
        matrix = tangent + np.einsum('ij,ni,ik->njk', self.diff, moduli, self.diff)
        internal = forces @ self.diff + shear
        plate = _plate(self.m, local[-1, 2:4], internal[-1, 2:4], matrix[-1, 2:4, 2:4])
        internal[-1, 2] += p
        residual = self.group.scatter(internal)
        return self.basis.project(residual), matrix, forces, residual[self.ids[0]], plate, trial


def solve_bearing_path(member, loads_N, *, max_iterations=30):
    """Apply absolute compressions. Every correction uses the last accepted material pair."""
    if (
        type(member) is not BearingMember
        or type(max_iterations) is not int
        or not 1 <= max_iterations <= 30
    ):
        raise ValueError("Invalid member or iteration limit")
    loads = tuple(exact_real(x, "load_N") for x in loads_N)
    if not loads or min(loads) < 0:
        raise ValueError("Provide nonnegative compressive loads")
    model = _Chain(member)
    parent = model.start
    u = np.zeros(model.ids.size)
    accepted = []
    for p in loads:
        # Scale only the unloading displacement guess. Material trials still use the
        # accepted state, including any permanent tube strain and backstress.
        if (
            accepted
            and p < accepted[-1].load_N
            and (p == 0 or type(member.tube) is LinearElasticMaterial)
        ):
            u = u * (p / accepted[-1].load_N)
        if accepted and member.bond is not None:
            # Repeated targets can revisit a long moving boundary in the tension-free core.
            # Only use the old pose as a predictor. Recompute every history from parent.
            guess = None
            if p == 0:
                guess = model.unloaded_guess(parent)
            else:
                for earlier in reversed(accepted):
                    if earlier.load_N == p:
                        guess = u.copy()
                        guess[model.ids] = earlier.displacement_m
                        break
            if guess is not None:
                try:
                    candidate_trial = model.response(parent, guess, p)[-1]
                except _PeakError:
                    pass
                else:
                    if model.potential(guess, p, candidate_trial) < model.potential(
                        u, p, model.response(parent, u, p)[-1]
                    ):
                        u = guess
        scale = max(1.0, p, accepted[-1].load_N if accepted else 0.0)
        for it in range(max_iterations + 1):
            residual, k, forces, base, plate, trial = model.response(parent, u, p)
            norm = float(np.linalg.norm(residual))
            if norm <= 1e-9 * scale:
                parent = tuple(t.trial for t in trial)
                accepted.append(
                    BearingStep(
                        p,
                        real_array(u[model.ids], model.ids.shape),
                        real_array(-forces, forces.shape),
                        real_array(base, (2,)),
                        float(plate),
                        parent[:2],
                        it,
                        norm,
                        trial[2] if model.bond is not None else None,
                    )
                )
                break
            if it == max_iterations:
                return BearingPath(member, tuple(accepted), "CORRECTION_LIMIT", p)
            try:
                reduced = reduce_tangent(model.group.scatter_tangent(k), model.basis)
                dq = solve_reduced(reduced, -residual)
                du = model.basis.matrix @ dq
            except ArithmeticError as exc:
                return BearingPath(member, tuple(accepted), type(exc).__name__, p)
            energy = model.potential(u, p, trial)
            slope = residual @ dq
            # Very short open core segments can switch branch within a full step.
            limit = 1.0
            if model.bond is not None and member.bearing_N_m is not None:
                tube, core = model.ids[-1]
                closure = u[core] - u[tube] - member.clearance_m
                delta = du[core] - du[tube]
                if closure > 0 and delta < -closure:
                    limit = min(1.0, np.nextafter(-closure / delta, 1.0))
            for j in range(np.finfo(float).nmant + 1):
                step = limit * 0.5**j
                candidate = u + step * du
                if np.array_equal(u, candidate):
                    return BearingPath(member, tuple(accepted), "STAGNATION", p)
                try:
                    updated = model.response(parent, candidate, p)
                except _PeakError:
                    continue
                new_energy = model.potential(candidate, p, updated[-1])
                small = abs(step * slope) <= 64 * np.finfo(float).eps * max(1.0, abs(energy))
                if (not small and new_energy <= energy + 1e-4 * step * slope) or (
                    small and np.linalg.norm(updated[0]) < norm
                ):
                    u = candidate
                    break
            else:
                return BearingPath(member, tuple(accepted), "NO_ADMISSIBLE_DESCENT", p)
    return BearingPath(member, tuple(accepted), "COMPLETED", None)
