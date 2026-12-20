"""Private ambient mixed fibre/Bowing element with fixed-parent local equilibrium.

Reuses the first-party mixed_fiber_bowing3d and fiber_bowing_equilibrium3d
formulations. Reference-length, small local slopes, nodal loading only. This
module has no global solver, adaptive cutback, distributed-load recovery or
thermal material binding. An off-equilibrium assembly is not a trial to accept.
"""

from dataclasses import dataclass, field

import numpy as np

from ..core.element_inputs import exact_real, real_array
from .elastic_bowing import _basis, _matrices
from .fiber_corotational_research import FiberCorotationalFrame3D
from .fiber_history import FiberElementState


@dataclass(frozen=True, slots=True, eq=False)
class MixedAssembly:
    parent: FiberElementState
    station_results: tuple
    residual: np.ndarray
    jacobian: np.ndarray
    extension_m: float
    station_strains: np.ndarray


@dataclass(frozen=True, slots=True)
class LocalStep:
    iteration: int
    residual_inf: float
    singular_ratio: float
    step_fraction: float | None


class LocalEquilibriumError(RuntimeError):
    """No admissible condensed response or material candidate was produced."""

    def __init__(self, reason, history):
        super().__init__(reason)
        self.reason = reason
        self.history = tuple(history)


@dataclass(frozen=True, slots=True, eq=False)
class FiberBowingFrame3D(FiberCorotationalFrame3D):
    """Mixed 7-basic-DOF element; independent station strains and axial multiplier.

    force_scale_N and strain_scale are numerical reference scales, not constitutive
    inputs or changes to the local rank/iteration/tolerance policy.
    """

    force_scale_N: float = field(kw_only=True)
    strain_scale: float = field(kw_only=True)
    bubbles: int = 3
    nz: int = field(init=False)
    size: int = field(init=False)
    _scale: np.ndarray = field(init=False, repr=False)
    _energy_scale_J: float = field(init=False, repr=False)
    _G: np.ndarray = field(init=False, repr=False)
    _C: np.ndarray = field(init=False, repr=False)
    _Kt: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        FiberCorotationalFrame3D.__post_init__(self)
        if self.station_count != 7 or type(self.bubbles) is not int or not 0 <= self.bubbles <= 3:
            raise ValueError("seven Lobatto stations and 0 to 3 bubbles per plane required")
        force = exact_real(self.force_scale_N, "force_scale_N")
        strain = exact_real(self.strain_scale, "strain_scale")
        radius = float(np.max(np.abs(self.section.layout.centroid_loc_yz_m)))
        if min(force, strain, radius) <= 0:
            raise ValueError("positive force, strain scales and section radius required")
        length = self.frame.length_m
        nz = 7 + 2 * self.bubbles
        size = nz + self.station_count + 1
        scale = np.r_[
            length * strain,
            np.full(nz - 1, length * strain / radius),
            np.full(self.station_count, strain),
            force,
        ]
        energy = length * strain * force
        if (
            not np.isfinite(energy)
            or energy <= 0
            or not np.isfinite(scale).all()
            or min(scale) <= 0
        ):
            raise ValueError("invalid work-conjugate scales")
        basis = _basis(self.bubbles)
        gram, _ = _matrices(self.bubbles)
        G = np.zeros((nz, nz))
        C = np.zeros((self.station_count, 2, nz))
        for plane, ids in enumerate(
            (
                [2, 5, *range(7, 7 + self.bubbles)],
                [3, 6, *range(7 + self.bubbles, nz)],
            )
        ):
            G[np.ix_(ids, ids)] = length * gram
            for j, (xi, _) in enumerate(self.rule):
                C[j, plane, ids] = [p.deriv(2)(xi) / length for p in basis]
        twist = np.zeros(nz)
        twist[[1, 4]] = [-1.0, 1.0]
        Kt = self.torsional_rigidity_Nm2 / length * np.outer(twist, twist)
        for name, value in (
            ("force_scale_N", force),
            ("strain_scale", strain),
            ("nz", nz),
            ("size", size),
            ("_scale", real_array(scale, (size,))),
            ("_energy_scale_J", energy),
            ("_G", real_array(G, (nz, nz))),
            ("_C", real_array(C, C.shape)),
            ("_Kt", real_array(Kt, (nz, nz))),
        ):
            object.__setattr__(self, name, value)

    def initialize_state(self):
        return self.history.initialize(np.zeros(self.size - 7))

    def assemble_basic(self, parent, basic, internal):
        """Full residual/Jacobian in [d, bubbles, station axial strain, N] order.

        Off-equilibrium section trials are diagnostics only. No condensation or
        adoption is available from this return type.
        """
        self.history.check(parent)
        d = real_array(basic, (7,))
        x = real_array(internal, (self.size - 7,))
        length = self.frame.length_m
        if abs(d[0] / length) > 0.01 or np.max(np.abs(d[[2, 3, 5, 6]])) > 0.2:
            raise ValueError("outside small-local-strain/slope research scope")
        nb = self.nz - 7
        z, eta, N = np.r_[d, x[:nb]], x[nb:-1], x[-1]
        extension = float(z[0] + 0.5 * z @ self._G @ z)
        g = self._G @ z
        g[0] += 1.0
        strains = np.column_stack((eta, np.einsum("ijk,k->ij", self._C, z)))
        results = self.history.evaluate(parent, strains)
        nz = self.nz
        r, J = np.zeros(self.size), np.zeros((self.size, self.size))
        r[:nz] = self._Kt @ z + N * g
        r[-1] = extension
        J[:nz, :nz] = self._Kt + N * self._G  # No second local P-delta term.
        J[:nz, -1] = J[-1, :nz] = g
        for j, ((_, w), C, out) in enumerate(zip(self.rule, self._C, results, strict=True)):
            ell, k = length * w, nz + j
            f, D = out.force_basic, out.tangent_basic
            r[:nz] += ell * C.T @ f[1:]
            r[k] = ell * (f[0] - N)
            r[-1] -= ell * eta[j]
            J[:nz, :nz] += ell * C.T @ D[1:, 1:] @ C
            J[:nz, k] = ell * C.T @ D[1:, 0]
            J[k, :nz] = ell * D[0, 1:] @ C
            J[k, k] = ell * D[0, 0]
            J[k, -1] = J[-1, k] = -ell
        if not np.isfinite(extension):
            raise ValueError("nonfinite mixed extension")
        return MixedAssembly(
            parent,
            results,
            real_array(r, (self.size,)),
            real_array(J, (self.size, self.size)),
            extension,
            real_array(strains, (self.station_count, 3)),
        )

    def _integrate(self, basic, parent, *, initial_coordinates=None):
        scale, energy = self._scale, self._energy_scale_J
        # A verification caller may propose an iterate without substituting the sealed parent.
        coordinates = (
            parent.internal_coordinates if initial_coordinates is None else initial_coordinates
        )
        x = real_array(coordinates, (self.size - 7,)) / scale[7:]
        history = []

        def evaluate(y):
            # Every local Newton/line-search sample reads the SAME parent.
            assembly = self.assemble_basic(parent, basic, y * scale[7:])
            r = assembly.residual * scale / energy
            J = assembly.jacobian * np.outer(scale, scale) / energy
            if not np.isfinite(r).all() or not np.isfinite(J).all():
                raise LocalEquilibriumError("NONFINITE_INTERNAL_SYSTEM", history)
            return assembly, r, J

        assembly, r, J = evaluate(x)
        for iteration in range(51):
            internal = r[7:]
            block = J[7:, 7:]
            singular = np.linalg.svd(block, compute_uv=False)
            ratio = float(singular[-1] / singular[0]) if singular[0] > 0.0 else 0.0
            norm = float(np.linalg.norm(internal, np.inf))
            if ratio <= 1e-12:
                history.append(LocalStep(iteration, norm, ratio, None))
                raise LocalEquilibriumError("SINGULAR_INTERNAL_BLOCK", history)
            if norm <= 1e-10:
                history.append(LocalStep(iteration, norm, ratio, None))
                break
            if iteration == 50:
                history.append(LocalStep(iteration, norm, ratio, None))
                raise LocalEquilibriumError("INTERNAL_ITERATION_LIMIT", history)
            step = np.linalg.solve(block, -internal)
            merit = np.linalg.norm(internal)
            for j in range(20):
                fraction = 2.0 ** (-j)
                candidate = x + fraction * step
                trial, rr, JJ = evaluate(candidate)
                if np.linalg.norm(rr[7:]) < merit:
                    history.append(LocalStep(iteration, norm, ratio, fraction))
                    x, assembly, r, J = candidate, trial, rr, JJ
                    break
            else:
                history.append(LocalStep(iteration, norm, ratio, None))
                raise LocalEquilibriumError("INTERNAL_LINE_SEARCH_EXHAUSTED", history)
        # Work-scaled Schur complement, only after internal equilibrium and rank.
        condensed = J[:7, :7] - J[:7, 7:] @ np.linalg.solve(block, J[7:, :7])
        condensed *= energy / np.outer(scale[:7], scale[:7])
        if not np.isfinite(condensed).all():
            raise LocalEquilibriumError("NONFINITE_CONDENSED_TANGENT", history)
        return (
            assembly.residual[:7],
            condensed,
            assembly.station_results,
            x * scale[7:],
            norm,
            iteration,
            tuple(history),
        )
