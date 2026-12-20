"""Ambient two-bar axial transfer. Local coordinate from supported to loaded end.

Exact distributed linear shear within each segment. SI units. Positive axial
forces denote tension. No bending, radial gap, friction or material history.
"""

from dataclasses import dataclass
from math import exp, expm1, sqrt, tanh

import numpy as np

from ..assembly import NodalLoad, assemble_csr
from ..core.element_inputs import exact_real, real_array
from structdesignpy.core import Dof, DofManager, ElementDofSpec, Support
from structdesignpy.constraints.affine import AffineTie, Transformation
from .sparse_equilibrium import solve_sparse


@dataclass(frozen=True, slots=True)
class AxialSegment:
    """Independent outer and inner bars. k times relative displacement gives N/m."""

    length_m: float
    outer_EA_N: float
    inner_EA_N: float
    k_N_m2: float
    outer_free: float = 0.0
    inner_free: float = 0.0

    def __post_init__(self):
        for name in self.__slots__:
            object.__setattr__(self, name, exact_real(getattr(self, name), name))
        if min(self.length_m, self.outer_EA_N, self.inner_EA_N) <= 0 or self.k_N_m2 < 0:
            raise ValueError("Positive length and rigidities, nonnegative line stiffness required")

    @property
    def _modes(self):
        total = self.outer_EA_N + self.inner_EA_N
        a = self.outer_EA_N / total
        reduced = a * self.inner_EA_N
        return a, self.inner_EA_N / total, reduced, self.length_m * sqrt(self.k_N_m2 / reduced)

    def operators(self):
        """Return endpoint tangent and strain load in outer/inner order at i then j."""
        _, _, d, z = self._modes
        diag = np.diag([self.outer_EA_N, self.inner_EA_N])
        # Evaluate the change from uncoupled bars without subtracting nearly equal terms.
        if z < 1e-3:
            c = z * z * (1 / 3 - z * z / 45)
            s = z * z * (1 / 6 - 7 * z * z / 360)
        else:
            c = z / tanh(z) - 1
            s = 1 - 2 * z * exp(-z) / (-expm1(-2 * z))
        rel = np.array([[d, -d], [-d, d]])
        end = diag + c * rel
        cross = -diag + s * rel
        tangent = np.block([[end, cross], [cross, end]]) / self.length_m
        f = diag @ np.array([self.outer_free, self.inner_free])
        return real_array(tangent, (4, 4)), real_array(np.r_[-f, f], (4,))

    def recover(self, ends, fraction):
        """Sample [u_outer, u_inner, N_outer, N_inner, dN_outer/dx] at a local fraction."""
        t = exact_real(fraction, "fraction")
        if not 0 <= t <= 1:
            raise ValueError("Outside segment")
        a, b, _, z = self._modes
        u = real_array(ends, (2, 2))
        mean = u @ np.array([a, b])
        left, right = u[:, 0] - u[:, 1]

        def shape(r):
            if z == 0:
                return r, 1.0
            # sinh(z*r)/sinh(z) and derivative wrt r, including short transfer lengths.
            factor = exp(-z * (1 - r)) / (-expm1(-2 * z))
            return factor * (-expm1(-2 * z * r)), factor * z * (1 + exp(-2 * z * r))

        left_shape, dl = shape(1 - t)
        r, dr = shape(t)
        w = left_shape * left + r * right
        dw = (-dl * left + dr * right) / self.length_m
        v = (1 - t) * mean[0] + t * mean[1]
        e = (mean[1] - mean[0]) / self.length_m
        return real_array(
            [
                v + b * w,
                v - a * w,
                self.outer_EA_N * (e + b * dw - self.outer_free),
                self.inner_EA_N * (e - a * dw - self.inner_free),
                self.k_N_m2 * w,
            ],
            (5,),
        )


@dataclass(frozen=True, slots=True, eq=False)
class TransferResult:
    segments: tuple[AxialSegment, ...]
    displacement_m: np.ndarray
    base_reactions_N: np.ndarray
    residual_N: float
    end_condition: str

    def sample(self, index: int, fraction: float):
        if not 0 <= index < len(self.segments):
            raise IndexError(index)
        return self.segments[index].recover(self.displacement_m[index : index + 2], fraction)


def _chain(count, inner_base):
    pairs = [(f"a{i}", f"b{i}") for i in range(count + 1)]
    ux = Dof.UX
    spec = ElementDofSpec(
        "transfer",
        tuple(f"e{i}" for i in range(count)),
        tuple(left + right for left, right in zip(pairs[:-1], pairs[1:], strict=True)),
        (ux,),
    )
    supports = tuple(Support(node, ux) for node in pairs[0][: 2 if inner_base else 1])
    dofs = DofManager(tuple(node for pair in pairs for node in pair), (spec,), supports)
    ids = np.array([[dofs.index(node, ux) for node in pair] for pair in pairs])
    return pairs, dofs, ids, spec


def solve_transfer(
    segments, compression_N, *, outer_fraction=None, clearance_m=None, inner_base=True
):
    """Prescribe a top force split or a common plate. Base always supports the outer bar.

    By default the top is tied in both directions. A specified clearance instead
    enables compression-only inner bearing at the plate attached to the outer bar.
    No initial end gap is inferred from a transverse thermal gap.
    """
    parts = tuple(segments)
    if not parts or any(type(seg) is not AxialSegment for seg in parts):
        raise ValueError("Expected axial segments")
    load = exact_real(compression_N, "compression_N")
    if load < 0 or type(inner_base) is not bool:
        raise ValueError("Invalid compression or support")
    if outer_fraction is not None and clearance_m is not None:
        raise ValueError("Cannot prescribe force split and contact")
    split = 1.0 if outer_fraction is None else exact_real(outer_fraction, "outer_fraction")
    gap = None if clearance_m is None else exact_real(clearance_m, "clearance_m")
    if not 0 <= split <= 1 or (gap is not None and gap < 0):
        raise ValueError("Invalid split or gap")
    if (
        not inner_base
        and (gap is not None or outer_fraction is not None)
        and not any(p.k_N_m2 for p in parts)
    ):
        raise ValueError("Free inner rigid mode")
    pairs, dofs, ids, _ = _chain(len(parts), inner_base)
    ux = Dof.UX
    forces = np.zeros(ids.shape)
    forces[-1] = -load * np.array([split, 1 - split])
    matrices = []
    for i, part in enumerate(parts):
        tangent, f = part.operators()
        matrices.append(tangent)
        forces[i : i + 2] += f.reshape(2, 2)
    loads = tuple(
        NodalLoad(node, ux, float(value))
        for pair, row in zip(pairs, forces, strict=True)
        for node, value in zip(pair, row, strict=True)
    )
    system = assemble_csr(dofs, {"transfer": np.stack(matrices)}, loads)

    def solve(condition, offset=None):
        ties = (
            ()
            if offset is None
            else (AffineTie(int(ids[-1, 1]), ((int(ids[-1, 0]), 1.0),), offset),)
        )
        state = solve_sparse(system, Transformation(dofs, ties))
        return TransferResult(
            parts,
            real_array(state.displacement_glb[ids], ids.shape),
            real_array(state.reaction_glb[ids[0]], (2,)),
            float(np.max(abs(state.residual_reduced))),
            condition,
        )

    if outer_fraction is not None:
        return solve("split")
    if gap is None:
        return solve("tied", 0.0)
    free = solve("open")
    if free.displacement_m[-1, 1] - free.displacement_m[-1, 0] <= gap:
        return free
    return solve("bearing", gap)
