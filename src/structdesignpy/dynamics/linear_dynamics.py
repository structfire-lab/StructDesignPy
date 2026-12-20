"""Small constant-affine linear dynamics research session.

Origin: Newmark average acceleration and independent discrete virtual work.
Migrated from first-party GEN LinearDynamicSession; see DYNAMICS_PROVENANCE.md.
No native publication or automatic recovery.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from structdesignpy.assembly import CSRMatrix
from structdesignpy.core.element_inputs import real_array
from structdesignpy.constraints.affine import Transformation
from structdesignpy.solvers.eigenproblem import _square, _symmetric, solve_symmetric_definite
from structdesignpy.solvers.sparse_equilibrium import reduce_tangent

from .modal import solve_modes

_BALANCE_TOL = 1e-9  # Research endpoint/energy check, not a change to Native gates.


def _scalar(value):
    return float(real_array(value, ()))


def _solve_positive(matrix, rhs):
    """Dense diagonally equilibrated Cholesky, not a sparse tolerance change."""
    matrix = _square(matrix)
    symmetric = _symmetric(matrix)
    if np.any(np.diag(symmetric) <= 0):
        raise ValueError("nonpositive effective diagonal")
    d = np.sqrt(np.diag(symmetric))
    scaled = (symmetric / d[:, None]) / d[None, :]
    scaled_rhs = rhs / d
    if not np.isfinite(scaled).all() or not np.isfinite(scaled_rhs).all():
        raise ArithmeticError("nonfinite effective system")
    if np.any((symmetric != 0) & (scaled == 0)) or np.any((rhs != 0) & (scaled_rhs == 0)):
        raise ArithmeticError("underflow in effective system")
    solution = cho_solve(cho_factor(scaled / 2 + scaled.T / 2), scaled_rhs) / d
    if not np.isfinite(solution).all():
        raise ArithmeticError("nonfinite acceleration")
    return solution


def _scaled_error(residual, scale):
    if not np.isfinite(residual).all() or not np.isfinite(scale).all():
        raise ArithmeticError("nonfinite balance")
    ratios = np.divide(abs(residual), scale, out=np.zeros_like(residual), where=scale > 0)
    if np.any((scale == 0) & (residual != 0)) or np.any(ratios > _BALANCE_TOL):
        raise ArithmeticError("dynamic balance check failed")
    return float(np.max(ratios))


@dataclass(frozen=True, slots=True, eq=False)
class DynamicState:
    """Immutable endpoint snapshot; not a Native acceptance token."""

    time_s: float
    load_id: str
    q: np.ndarray
    v: np.ndarray
    a: np.ndarray
    relative_displacement: np.ndarray
    relative_velocity: np.ndarray
    relative_acceleration: np.ndarray
    absolute_acceleration: np.ndarray
    nodal_load: np.ndarray
    ground_acceleration_m_s2: float
    reduced_force: np.ndarray
    global_residual: np.ndarray
    equilibrium_error: float
    kinetic_J: float
    strain_J: float
    nodal_work_J: float
    ground_work_J: float
    damping_J: float
    step_energy_error_J: float
    cumulative_energy_error_J: float


class LinearDynamicSession:
    """Serial research integrator with a single accepted immutable parent.

    Full matrices are constant; reduced M SPD, K/C symmetric PSD within numerical
    tolerance. Ground direction is caller-declared uniform rigid translation,
    checked for K/C nullspace membership, not inferred from DOF numbers.
    C acts on relative velocity. By default require K r=C r=0 as in GEN-2A2.
    An explicit relative-only damping convention permits C r!=0, but K r=0
    remains required. No multi-support or time-dependent constraints.
    """

    def __init__(
        self,
        stiffness,
        mass,
        damping,
        transformation,
        *,
        time_s,
        q,
        v,
        nodal_load,
        load_id,
        ground_direction=None,
        ground_acceleration_m_s2=0.0,
        ground_damping="rigid_null",
    ):
        if type(transformation) is not Transformation or type(damping) is not CSRMatrix:
            raise ValueError("constant Transformation and explicit CSR damping required")
        modal = solve_modes(stiffness, mass, transformation)
        if "NEGATIVE" in modal.spectrum.eigen.kinds:
            raise ValueError("negative stiffness mode outside stable linear research scope")
        if damping.shape != stiffness.shape:
            raise ValueError("damping shape mismatch")
        self._k_full = _square(stiffness)
        self._m_full = _square(mass)
        self._c_full = _square(damping)
        _symmetric(self._c_full)
        self._transform = transformation
        self._k = modal.spectrum.stiffness_reduced
        self._m = modal.spectrum.mass_reduced
        self._c = _square(reduce_tangent(damping, transformation))
        self._n = len(self._m)
        self._g = len(self._m_full)
        # Reuse the common mass-metric admission and numerical sign band.
        if "NEGATIVE" in solve_symmetric_definite(self._c, self._m).kinds:
            raise ValueError("negative damping outside dissipative research scope")
        if ground_damping not in ("rigid_null", "relative_only"):
            raise ValueError("explicit supported ground damping convention required")
        self._ground_damping = ground_damping
        self._ground = ground_direction is not None
        direction = np.zeros(self._g) if not self._ground else ground_direction
        self._direction = real_array(direction, (self._g,))
        if not self._ground and ground_damping != "rigid_null":
            raise ValueError("ground damping convention requires ground direction")
        if self._ground:
            if not np.any(self._direction):
                raise ValueError("nonzero ground direction required")
            operators = (
                (self._k_full, self._c_full) if ground_damping == "rigid_null" else (self._k_full,)
            )
            for matrix in operators:
                residual = abs(matrix @ self._direction)
                scale = abs(matrix) @ abs(self._direction)
                if np.any(residual > 64 * np.finfo(float).eps * self._g * scale):
                    raise ValueError("ground direction must be a K/C rigid translation")
        self._ground_force = transformation.project(self._m_full @ self._direction)
        self._offset_force = transformation.project(self._k_full @ transformation.offset)
        q = real_array(q, (self._n,))
        v = real_array(v, (self._n,))
        time_s, load_id, load, ag, force = self._input(
            time_s, load_id, nodal_load, ground_acceleration_m_s2
        )
        a = _solve_positive(self._m, force - self._c @ v - self._k @ q)
        state = self._snapshot(time_s, load_id, q, v, a, load, ag, force, None)
        self._initial_energy = state.kinetic_J + state.strain_J
        self._accepted = state

    @property
    def accepted(self):
        return self._accepted

    def _input(self, time_s, load_id, nodal_load, ground_acceleration_m_s2):
        time_s = _scalar(time_s)
        ag = _scalar(ground_acceleration_m_s2)
        if not self._ground and ag != 0:
            raise ValueError("ground motion requires explicit full influence direction")
        if not isinstance(load_id, str) or not load_id.strip():
            raise ValueError("explicit load ID required")
        load = real_array(nodal_load, (self._g,))
        force = self._transform.project(load) - self._offset_force - self._ground_force * ag
        return time_s, load_id, load, ag, real_array(force, (self._n,))

    def _snapshot(self, time_s, load_id, q, v, a, load, ag, force, parent):
        q, v, a = (real_array(x, (self._n,)) for x in (q, v, a))
        residual = self._m @ a + self._c @ v + self._k @ q - force
        scale = abs(self._m) @ abs(a) + abs(self._c) @ abs(v) + abs(self._k) @ abs(q)
        error = _scaled_error(residual, scale + abs(force))
        u = self._transform.expand(q)
        vel = self._transform.matrix @ v
        acc = self._transform.matrix @ a
        absolute = acc + self._direction * ag
        global_residual = self._m_full @ absolute + self._c_full @ vel + self._k_full @ u - load
        # The complete residual includes moving support reactions; verify projection.
        global_scale = (
            abs(self._m_full) @ (abs(acc) + abs(self._direction * ag))
            + abs(self._c_full) @ abs(vel)
            + abs(self._k_full) @ abs(u)
            + abs(load)
        )
        _scaled_error(
            self._transform.project(global_residual),
            abs(self._transform.matrix.to_dense()).T @ global_scale,
        )
        kinetic = float(v @ self._m @ v / 2)
        strain = float(u @ self._k_full @ u / 2)
        work = ground_work = damping = step_error = cumulative = 0.0
        if parent is not None:
            # Average-acceleration kinematics imply dq = dt * average(v).
            # Use that increment rather than subtracting near-equal full positions.
            dt = time_s - parent.time_s
            dq = dt * (v / 2 + parent.v / 2)
            du = self._transform.matrix @ dq
            dw = float((load / 2 + parent.nodal_load / 2) @ du)
            dg = float(-(ag / 2 + parent.ground_acceleration_m_s2 / 2) * (self._ground_force @ dq))
            dd = float((v / 2 + parent.v / 2) @ self._c @ dq)
            step_error = kinetic - parent.kinetic_J + strain - parent.strain_J + dd - dw - dg
            energy_scale = (
                abs(kinetic)
                + abs(parent.kinetic_J)
                + abs(strain)
                + abs(parent.strain_J)
                + abs(dd)
                + abs(dw)
                + abs(dg)
            )
            _scaled_error(np.array([step_error]), np.array([energy_scale]))
            work = parent.nodal_work_J + dw
            ground_work = parent.ground_work_J + dg
            damping = parent.damping_J + dd
            cumulative = kinetic + strain - self._initial_energy + damping - work - ground_work
        scalars = [kinetic, strain, work, ground_work, damping, step_error, cumulative]
        if not np.isfinite(scalars).all():
            raise ArithmeticError("nonfinite energy ledger")
        return DynamicState(
            time_s,
            load_id,
            q,
            v,
            a,
            *(real_array(x, (self._g,)) for x in (u, vel, acc, absolute)),
            load,
            ag,
            force,
            real_array(global_residual, (self._g,)),
            error,
            *scalars,
        )

    def advance(self, parent, *, time_s, nodal_load, load_id, ground_acceleration_m_s2=0.0):
        """Compute, validate, then publish one endpoint; failure preserves parent."""
        if parent is not self._accepted:
            raise ValueError("stale or foreign dynamic parent")
        time_s, load_id, load, ag, force = self._input(
            time_s, load_id, nodal_load, ground_acceleration_m_s2
        )
        dt = time_s - parent.time_s
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("strictly increasing finite time required")
        # Acceleration form avoids subtracting nearly equal displacements to obtain a.
        # A = dt²/4 * (K + 2C/dt + 4M/dt²).
        q_predict = parent.q + dt * parent.v + (dt / 2) ** 2 * parent.a
        v_predict = parent.v + dt / 2 * parent.a
        effective = self._m + dt / 2 * self._c + (dt / 2) ** 2 * self._k
        a = _solve_positive(effective, force - self._c @ v_predict - self._k @ q_predict)
        q = q_predict + (dt / 2) ** 2 * a
        v = v_predict + dt / 2 * a
        state = self._snapshot(time_s, load_id, q, v, a, load, ag, force, parent)
        self._accepted = state
        return state
