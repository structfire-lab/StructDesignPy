"""Ambient planar force-interpolated Euler–Bernoulli research element."""

from dataclasses import dataclass, field
from math import hypot, sqrt

import numpy as np

from ..core.element_inputs import exact_real, real_array
from structdesignpy.core import Dof
from ..sections.ambient_fiber import AmbientFiberSection
from .fiber_bowing_load import AffineReferenceForce
from .fiber_history import (
    ArraySnapshot,
    FiberElementState,
    FiberLineageError,
    StationHistory,
    StationTrialRecord,
)
from .fiber_station import lobatto_rule

_LOCAL_TOL = 1e-10
_RANK_TOL = 1e-12
_MAX_CORRECTIONS = 40
_MAX_BACKTRACKS = 20
_IN_PLANE_ROWS = (0, 2)


@dataclass(frozen=True, slots=True)
class ForceBasedLocalStep:
    section_residual_inf: float
    compatibility_residual_inf: float
    fraction: float | None


class ForceBasedEquilibriumError(ArithmeticError):
    """A failed detached element trial carries its local residual record."""

    def __init__(self, reason, history):
        super().__init__(reason)
        self.reason = reason
        self.history = tuple(history)


@dataclass(frozen=True, slots=True, eq=False)
class ForceBasedFiberTrial:
    parent: FiberElementState
    candidate: FiberElementState
    station_results: tuple[StationTrialRecord, ...]
    local_history: tuple[ForceBasedLocalStep, ...]
    _basic_deformation: ArraySnapshot
    _section_deformation: ArraySnapshot
    _basic_force: ArraySnapshot
    _basic_tangent: ArraySnapshot
    _force: ArraySnapshot
    _tangent: ArraySnapshot
    load: AffineReferenceForce | None
    load_derivative: np.ndarray | None
    _binding: tuple

    @property
    def basic_deformation(self):
        """Axial extension in m, followed by the two chord-relative rotations in rad."""
        return self._basic_deformation.view()

    @property
    def section_deformation(self):
        """One [axial strain, in-plane curvature (1/m)] row per reference station."""
        return self._section_deformation.view()

    @property
    def basic_force(self):
        """Signed axial force in N and the two ordered basic end moments in N m."""
        return self._basic_force.view()

    @property
    def basic_tangent(self):
        return self._basic_tangent.view()

    @property
    def force(self):
        """Global actions in the same two-end order as the supplied displacements."""
        return self._force.view()

    @property
    def tangent(self):
        return self._tangent.view()


@dataclass(frozen=True, slots=True, eq=False)
class ForceBasedFiberFrame2D:
    """Prismatic axial and in-plane flexural response with a fixed linear transformation.

    The two ends have global UX, UY, RZ. The station force field assumes an
    unloaded member interior unless a fixed-reference affine load is supplied.
    The caller retains the current accepted parent.
    """

    element_id: str
    start_m: tuple[float, float]
    end_m: tuple[float, float]
    section: AmbientFiberSection
    force_scale_N: float
    station_count: int = 5
    strain_scale: float = 0.001
    rule: tuple = field(init=False)
    length_m: float = field(init=False)
    history: StationHistory = field(init=False, repr=False)
    _map: ArraySnapshot = field(init=False, repr=False)
    node_dofs = (Dof.UX, Dof.UY, Dof.RZ)

    def __post_init__(self):
        start, end = real_array(self.start_m, (2,)), real_array(self.end_m, (2,))
        dx, dy = (float(b) - float(a) for a, b in zip(start, end, strict=True))
        length = hypot(dx, dy)
        force = exact_real(self.force_scale_N, "force_scale_N")
        strain = exact_real(self.strain_scale, "strain_scale")
        if min(length, force, strain) <= 0 or not np.isfinite(length):
            raise ValueError("positive finite member length, force scale and strain scale required")
        if type(self.section) is not AmbientFiberSection:
            raise ValueError("AmbientFiberSection required")
        if np.any(self.section.layout.centroid_loc_yz_m[:, 1] != 0):
            raise ValueError("planar section fibres must have zero local z coordinate")
        if type(self.station_count) is int and self.station_count == 4:
            xi = (1 - 1 / sqrt(5)) / 2
            rule = ((0.0, 1 / 12), (xi, 5 / 12), (1 - xi, 5 / 12), (1.0, 1 / 12))
        else:
            rule = lobatto_rule(self.station_count)
        c, s = dx / length, dy / length
        rotation = np.kron(np.eye(2), [[c, s, 0], [-s, c, 0], [0, 0, 1]])
        basic = (
            np.array(
                [
                    [-1, 0, 0, 1, 0, 0],
                    [0, 1 / length, 1, 0, -1 / length, 0],
                    [0, 1 / length, 0, 0, -1 / length, 1],
                ]
            )
            @ rotation
        )
        object.__setattr__(self, "start_m", tuple(map(float, start)))
        object.__setattr__(self, "end_m", tuple(map(float, end)))
        object.__setattr__(self, "length_m", length)
        object.__setattr__(self, "force_scale_N", force)
        object.__setattr__(self, "strain_scale", strain)
        object.__setattr__(self, "rule", rule)
        object.__setattr__(self, "_map", ArraySnapshot.from_value(basic, (3, 6)))
        object.__setattr__(self, "history", StationHistory(self.element_id, self.section, rule))

    @property
    def reference_endpoints_m(self):
        return self.start_m, self.end_m

    def initialize_state(self):
        """Issue a virgin parent with a zero local Newton seed."""
        return self.history.initialize((0.0,) * (3 + 2 * self.station_count))

    def evaluate(self, parent, displacement, *, load=None, reference_load=None):
        """Find a detached trial for six ordered global displacement components."""
        self.history.check(parent)
        T = self._map.view()
        deformation = T @ real_array(displacement, (6,))
        if load is None and reference_load is not None:
            raise ValueError("an actual load is required to differentiate its pattern")
        station_xi = np.array([xi for xi, _ in self.rule])
        particular, end_part = self._load_actions(load, station_xi)
        reference, end_reference = self._load_actions(reference_load, station_xi)
        q, kb, strains, results, coordinates, history, dq = self._solve(
            parent, deformation, particular, reference
        )
        end_force = T.T @ q
        if end_part is not None:
            end_force += end_part
        load_derivative = None if dq is None else real_array(T.T @ dq + end_reference, (6,))
        candidate, detached = self.history.complete(parent, results, coordinates)
        trial = ForceBasedFiberTrial(
            parent,
            candidate,
            detached,
            history,
            ArraySnapshot.from_value(deformation, (3,)),
            ArraySnapshot.from_value(strains, (self.station_count, 2)),
            ArraySnapshot.from_value(q, (3,)),
            ArraySnapshot.from_value(kb, (3, 3)),
            ArraySnapshot.from_value(end_force, (6,)),
            ArraySnapshot.from_value(T.T @ kb @ T, (6, 6)),
            load,
            load_derivative,
            (),
        )
        object.__setattr__(trial, "_binding", (id(trial), parent, candidate, detached))
        return trial

    def response(self, parent, displacement, *, pdelta=False, load=None, reference_load=None):
        """Evaluate the fixed linear or chord PDelta global action and tangent."""
        u = real_array(displacement, (6,))
        if pdelta and load is not None:
            raise ValueError("affine force-based member loads require the linear transformation")
        if load is None and reference_load is None:
            trial = self.evaluate(parent, u)
        else:
            trial = self.evaluate(parent, u, load=load, reference_load=reference_load)
        force, tangent = trial.force, trial.tangent
        if pdelta:
            length = self.length_m
            x, y = (np.asarray(self.end_m) - self.start_m) / length
            axial = np.array([-x, -y, 0, x, y, 0])
            transverse = np.array([y, -x, 0, -y, x, 0])
            shear_factor = trial.basic_force[0] / length
            drift_factor = (transverse @ u) / length
            axial_derivative = 0.5 * (axial @ tangent)
            force = force + trial.basic_force[0] * drift_factor * transverse
            tangent = tangent + shear_factor * np.outer(transverse, transverse)
            tangent += drift_factor * np.outer(transverse, axial_derivative)
        return trial, force, tangent

    def accept_trial(self, current, trial):
        """Validate adoption against the supplied current state and return the successor."""
        if type(trial) is not ForceBasedFiberTrial:
            raise FiberLineageError("foreign element trial type")
        return self.history.adopt(current, trial)

    def _load_actions(self, load, xi):
        if load is None:
            return None, None
        if type(load) is not AffineReferenceForce or load.start_N_m[2] or load.end_N_m[2]:
            raise ValueError("in-plane affine reference force required")
        length = self.length_m
        x = (np.asarray(self.end_m) - self.start_m) / length
        y = np.array([-x[1], x[0]])
        axes = np.stack((x, y))
        start, end = (axes @ values[:2] for values in (load.start_N_m, load.end_N_m))
        gradient = end - start
        total = length * (start + gradient / 2)
        left_shear = -length * (start[1] / 2 + gradient[1] / 6)
        axial = -length * (start[0] * xi + gradient[0] * xi**2 / 2)
        moment = length * xi * left_shear + length**2 * (
            start[1] * xi**2 / 2 + gradient[1] * xi**3 / 6
        )
        end_force = np.r_[left_shear * y, 0, -total[0] * x - (total[1] + left_shear) * y, 0]
        return np.stack((axial, moment), axis=-1), end_force

    def section_actions(self, trial, xi):
        """Recover (N, V, M) at a reference cut with tension and sagging positive."""
        self.accept_trial(trial.parent, trial)
        return self._section_actions(trial.basic_force, trial.load, xi)

    def _accepted_section_data(self, state):
        self.history.check(state)
        coordinates = np.asarray(state.internal_coordinates)
        moments = self.force_scale_N * np.array([1.0, self.length_m, self.length_m])
        strain = self.strain_scale * np.array([1.0, 1.0 / self.length_m])
        return coordinates[:3] * moments, coordinates[3:].reshape(-1, 2) * strain

    def _section_actions(self, basic_force, load, xi):
        xi = exact_real(xi, "xi")
        if not 0 <= xi <= 1:
            raise ValueError("cut must lie within the reference member")
        axial, first_moment, last_moment = basic_force
        moment = (xi - 1) * first_moment + xi * last_moment
        shear = (first_moment + last_moment) / self.length_m
        if load is not None:
            (extra_axial, extra_moment), end_force = self._load_actions(load, xi)
            c, s = (np.asarray(self.end_m) - self.start_m) / self.length_m
            normal = np.array([-s, c])
            start = normal @ load.start_N_m[:2]
            end = normal @ load.end_N_m[:2]
            shear += normal @ end_force[:2] + self.length_m * (
                start * xi + (end - start) * xi**2 / 2
            )
            axial += extra_axial
            moment += extra_moment
        return float(axial), float(shear), float(moment)

    def _solve(self, parent, deformation, particular, reference):
        length = self.length_m
        force = self.force_scale_N
        strain = self.strain_scale
        physical_force = force * np.array([1.0, length])
        physical_strain = strain * np.array([1.0, 1.0 / length])
        basic_deformation = strain * np.array([length, 1.0, 1.0])
        target = deformation / basic_deformation

        xi, weight = np.asarray(self.rule).T
        B = np.zeros((self.station_count, 2, 3))
        B[:, 0, 0] = 1.0
        B[:, 1, 1] = xi - 1.0
        B[:, 1, 2] = xi
        weighted_transpose = weight[:, None, None] * B.transpose(0, 2, 1)
        section_indices = np.ix_(_IN_PLANE_ROWS, _IN_PLANE_ROWS)
        local = []

        def equations(coordinates):
            e = coordinates[3:].reshape(-1, 2)
            section_strain = np.zeros((self.station_count, 3))
            section_strain[:, _IN_PLANE_ROWS] = e * physical_strain
            trials = self.history.evaluate(parent, section_strain)
            s = np.array([t.force_basic[list(_IN_PLANE_ROWS)] for t in trials])
            if particular is not None:
                s -= particular
            rs = s / physical_force - B @ coordinates[:3]
            # Spacone, Filippou and Taucer (1996), Part I. Discrete virtual work
            # gives compatibility as the weighted integral of B^T e minus target.
            # See FORCE_BASED_PLANAR_FIBER.md for sign choices and local scaling.
            rv = np.einsum("sbi,si->b", weighted_transpose, e) - target
            return trials, rs, rv

        x = real_array(parent.internal_coordinates, (3 + 2 * self.station_count,))
        results, rs, rv = equations(x)
        for iteration in range(_MAX_CORRECTIONS + 1):
            eq = float(np.max(abs(rs)))
            comp = float(np.max(abs(rv)))
            local.append(ForceBasedLocalStep(eq, comp, None))
            section_tangents = np.array([t.tangent_basic[section_indices] for t in results])
            ks = section_tangents * physical_strain / physical_force[:, None]
            _require_rank(ks, "SINGULAR_SECTION_TANGENT", local)
            solved = np.linalg.solve(ks, np.concatenate((B, rs[:, :, None]), axis=2))
            influence, unequilibrated = solved[:, :, :3], solved[:, :, 3]
            # Eliminating station increments gives the weighted sum of B^T k_s^-1 B.
            # This local Schur complement requires the section rank checks above.
            flexibility = (weighted_transpose @ influence).sum(axis=0)
            _require_rank(flexibility, "SINGULAR_ELEMENT_FLEXIBILITY", local)
            if max(eq, comp) <= _LOCAL_TOL:
                # Use the same force/strain scales for the condensed derivative.
                force_scale = force * np.array([1.0, length, length])
                q = x[:3] * force_scale
                kb = (
                    np.linalg.solve(flexibility, np.eye(3))
                    * force_scale[:, None]
                    / basic_deformation
                )
                if not np.isfinite(kb).all():
                    raise ForceBasedEquilibriumError("NONFINITE_BASIC_TANGENT", local)
                dq = None
                if reference is not None:
                    influence_p = np.linalg.solve(ks, (reference / physical_force)[:, :, None])
                    change = (weighted_transpose @ influence_p).sum(axis=0).ravel()
                    dq = -force_scale * np.linalg.solve(flexibility, change)
                return q, kb, x[3:].reshape(-1, 2) * physical_strain, results, x, tuple(local), dq
            if iteration == _MAX_CORRECTIONS:
                raise ForceBasedEquilibriumError("LOCAL_ITERATION_LIMIT", local)
            correction = np.einsum("sbi,si->b", weighted_transpose, unequilibrated)
            dq = np.linalg.solve(flexibility, correction - rv)
            de = influence @ dq - unequilibrated
            step = np.r_[dq, de.ravel()]
            merit = np.linalg.norm(np.r_[rs.ravel(), rv])
            for index in range(_MAX_BACKTRACKS):
                fraction = 2.0**-index
                candidate = x + fraction * step
                if not np.isfinite(candidate).all():
                    continue
                sample, ss, vv = equations(candidate)
                if np.linalg.norm(np.r_[ss.ravel(), vv]) < merit:
                    x, results, rs, rv = candidate, sample, ss, vv
                    local[-1] = ForceBasedLocalStep(eq, comp, fraction)
                    break
            else:
                raise ForceBasedEquilibriumError("LOCAL_LINE_SEARCH_EXHAUSTED", local)


def _require_rank(matrix, reason, history):
    if not np.isfinite(matrix).all():
        raise ForceBasedEquilibriumError("NONFINITE_LOCAL_MATRIX", history)
    singular = np.linalg.svd(matrix, compute_uv=False)
    if np.any(singular[..., -1] <= _RANK_TOL * singular[..., 0]):
        raise ForceBasedEquilibriumError(reason, history)
