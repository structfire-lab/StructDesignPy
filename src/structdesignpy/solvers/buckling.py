"""Constant-axial-force small-slope buckling; no nonlinear tangent augmentation.

N is tension positive. K_g is the Hessian of N/2 integral(v'^2+w'^2) ds
(or N/(2L) times squared transverse bar end difference). The reference
preload is a proportional nodal dead load in a stress-free linear model.
Only centroidal EB bending and truss centerline effects are admitted.
"""

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from structdesignpy.core._immutable import _immutable_array
from structdesignpy.assembly import assemble_csr
from structdesignpy.core.element_inputs import exact_real, real_array
from structdesignpy.constraints.affine import Transformation
from structdesignpy.elements.element_mass import _hermite
from structdesignpy.elements.frame2d import ElasticFrame2D
from structdesignpy.elements.frame3d import ElasticFrame3D
from structdesignpy.elements.truss import ElasticTruss3D
from structdesignpy.solvers import LinearMember, LinearStaticModel, solve_linear_static
from structdesignpy.solvers.sparse_equilibrium import reduce_tangent

from .eigenproblem import (
    _square,
    _symmetric,
    solve_symmetric_definite,
    solve_symmetric_pencil,
)

_EPS = np.finfo(float).eps
_RESIDUAL_LIMIT = 1e-10


def _freeze(value):
    return _immutable_array(value, np.float64)


def _length(element):
    if type(element) is ElasticFrame2D:
        return element._geometry()[0]
    if type(element) is ElasticFrame3D:
        return element.frame.length_m
    if type(element) is ElasticTruss3D:
        return element.length_m
    raise ValueError("only exact elastic EB frame or truss admitted")


def geometric_stiffness(element, axial_force_N):
    """Return symmetric global-layout centerline K_g for constant signed axial force.

    No axial/twist geometric term for EB, no warping, no torsional buckling,
    no shear or initial moment/stress-gradient effects. Tension is positive.
    Build global slope outer products (not a generic matrix-skew repair).
    """
    L = _length(element)
    N = exact_real(axial_force_N, "axial_force_N")
    if type(element) is ElasticTruss3D:
        x, y, z = element.direction
        # Cross(n,du) norm gives squared transverse extension to roundoff.
        cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
        rows = np.hstack((-cross, cross))
        g = sum((N / L) * np.outer(r, r) for r in rows)
    else:
        T = element.linear_operators().global_to_local
        size = len(T)
        g = np.zeros((size, size))
        planes = (
            (([1, 2, 4, 5], 1.0),) if size == 6 else (([1, 5, 7, 11], 1.0), ([2, 4, 8, 10], -1.0))
        )
        # Three Gauss points exactly integrate the degree-four slope products.
        for xi, weight in zip(*np.polynomial.legendre.leggauss(3), strict=True):
            _, slope = _hermite(L, (xi + 1) / 2)
            for ids, sign in planes:
                r = (slope * [1.0, sign, 1.0, sign]) @ T[ids, :]
                g += (N * L * weight / 2) * np.outer(r, r)
    if not np.isfinite(g).all():
        raise ArithmeticError("nonfinite geometric stiffness")
    return _freeze(g)


@dataclass(frozen=True, slots=True, eq=False)
class TangentDiagnostic:
    eigenvalues_scaled: np.ndarray
    zero_band: float
    positive: int
    negative: int
    near_zero: int
    declared_rigid_count: int
    unexplained_null_count: int


def tangent_diagnostic(tangent, *, coordinate_scale, rigid_vectors=None):
    """Inertia of one already assembled conservative tangent, not buckling load.

    Rigid vectors are caller-declared, physically justified, ordered coordinates;
    verify independence and membership in the numerical nullspace. A remaining
    zero direction is unexplained (possible mechanism), not an automatic failure.
    No K_g is added here, including for an existing corotational tangent.
    """
    a = _square(tangent)
    n = len(a)
    s = real_array(coordinate_scale, (n,))
    if np.any(s <= 0):
        raise ValueError("positive coordinate scale required")
    scaled = (s[:, None] * a) * s[None, :]
    if not np.isfinite(scaled).all() or np.any((a != 0) & (scaled == 0)):
        raise ArithmeticError("unrepresentable tangent scaling")
    # Reject unsymmetric input using existing P0 guard, before eigensolve.
    _symmetric(a)
    result = solve_symmetric_definite(scaled, np.eye(n))
    zero = np.array([kind == "ZERO_BAND" for kind in result.kinds])
    rigid_count = 0
    if rigid_vectors is not None:
        shape = np.shape(rigid_vectors)
        if len(shape) != 2 or shape[0] != n or not 0 < shape[1] <= n:
            raise ValueError("invalid declared rigid basis shape")
        r = real_array(rigid_vectors, shape) / s[:, None]
        norms = np.linalg.norm(r, axis=0)
        if not np.isfinite(norms).all() or np.any(norms == 0):
            raise ValueError("invalid declared rigid basis")
        u, sv, _ = np.linalg.svd(r / norms, full_matrices=False)
        rigid_count = shape[1]
        if sv[-1] <= 64 * _EPS * n * sv[0] or rigid_count > np.count_nonzero(zero):
            raise ValueError("dependent or non-null declared rigid basis")
        null = result.vectors[:, zero]
        defect = np.linalg.norm(u - null @ (null.T @ u), 2)
        if defect > _RESIDUAL_LIMIT:
            raise ValueError("declared rigid basis not in numerical nullspace")
    return TangentDiagnostic(
        result.eigenvalues,
        result.zero_band,
        result.kinds.count("POSITIVE"),
        result.kinds.count("NEGATIVE"),
        int(np.count_nonzero(zero)),
        rigid_count,
        int(np.count_nonzero(zero)) - rigid_count,
    )


@dataclass(frozen=True, slots=True, eq=False)
class BucklingSpectrum:
    reciprocal_eigenvalues: np.ndarray
    factors: tuple[float | None, ...]
    kinds: tuple[str, ...]
    vectors: np.ndarray
    residuals: tuple[float | None, ...]
    positive_indices: tuple[int, ...]
    reciprocal_result: object
    qz_diagnostic: object


def solve_buckling_pencil(elastic, geometric, *, coordinate_scale):
    """K_e phi = -lambda K_g phi, resolved SPD K_e and symmetric signed K_g.

    Solve reciprocal (-K_g) phi = mu K_e phi with the existing definite solver.
    This avoids dividing by QZ beta for the actual load selection. Also retain
    the P0 homogeneous QZ result as a diagnostic, not an automatic selector.
    Near-zero reciprocal roots remain unresolved/no finite factor.
    """
    k, g = _square(elastic), _square(geometric)
    if k.shape != g.shape:
        raise ValueError("matching elastic/geometric matrices required")
    n = len(k)
    s = real_array(coordinate_scale, (n,))
    if np.any(s <= 0):
        raise ValueError("positive coordinate scale required")
    # The reciprocal problem's SPD metric is the reference stiffness, not K_g.
    result = solve_symmetric_definite(-g, k)
    qz = solve_symmetric_pencil(k, -g, coordinate_scale=s)
    kc, gc = (s[:, None] * k) * s[None, :], (s[:, None] * g) * s[None, :]
    values, kinds, residuals = [], [], []
    for mu, kind, phi in zip(result.eigenvalues, result.kinds, result.vectors.T, strict=True):
        if kind == "ZERO_BAND":
            values.append(None)
            kinds.append("UNRESOLVED_OR_NO_FINITE_FACTOR")
            residuals.append(None)  # No finite-factor residual for this entry.
            continue
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            factor = float(1.0 / mu)
        if not np.isfinite(factor) or factor == 0:
            raise ArithmeticError("unrepresentable reciprocal factor")
        z = phi / s
        # Separate common scale avoids overflow in norms; original signed pencil.
        a, b = kc @ z, factor * (gc @ z)
        scale = max(np.max(abs(a)), np.max(abs(b)))
        if not np.isfinite(scale) or scale <= 0:
            raise ArithmeticError("unresolved buckling pair")
        r = np.linalg.norm(a / scale + b / scale) / (
            np.linalg.norm(a / scale) + np.linalg.norm(b / scale)
        )
        if not np.isfinite(r) or r > _RESIDUAL_LIMIT:
            raise ArithmeticError("finite buckling factor residual failed")
        values.append(factor)
        kinds.append("POSITIVE_FACTOR" if factor > 0 else "NEGATIVE_FACTOR")
        residuals.append(float(r))
    order = tuple(
        sorted((i for i, v in enumerate(values) if v is not None and v > 0), key=values.__getitem__)
    )
    return BucklingSpectrum(
        result.eigenvalues,
        tuple(values),
        tuple(kinds),
        result.vectors,
        tuple(residuals),
        order,
        result,
        qz,
    )


@dataclass(frozen=True, slots=True, eq=False)
class ReferenceBuckling:
    model: object
    transformation: object
    preload: object
    axial_forces_N: object
    geometric_global: object
    geometric_reduced: object
    spectrum: BucklingSpectrum
    global_modes: np.ndarray


def reference_buckling(node_ids, members, supports, nodal_loads, *, ties=(), coordinate_scale):
    """Bind preload and eigenproblem to one exact linear model (no stale stress input).

    Zero prescribed offsets, nodal dead loads only; constant pure axial end actions
    per member, verified numerically with force/moment-over-length units. A
    general bending/prestress equilibrium or nonconservative load is excluded.
    """
    members, supports, ties, loads = (
        tuple(members),
        tuple(supports),
        tuple(ties),
        tuple(nodal_loads),
    )
    for member in members:
        if type(member) is not LinearMember:
            raise ValueError("exact LinearMember required")
        _length(member.element)
        if member.load_local is not None or member.warping_owners is not None:
            raise ValueError("member loads and warping excluded from axial preload")
    model = LinearStaticModel(node_ids, members, supports)
    transform = Transformation(model.dofs, ties)
    if np.any(transform.offset != 0):
        raise ValueError("nonzero affine offsets excluded from proportional preload")
    if not transform.independent_dofs:
        raise ValueError("no independent buckling coordinates")
    # Establish the elastic stiffness admission before a potentially singular preload solve.
    kr = reduce_tangent(model.stiffness, transform)
    solve_symmetric_definite(np.zeros(kr.shape), kr)
    preload = solve_linear_static(model, loads, ties=ties)
    elements = {m.element_id: m.element for m in members}
    forces, geometric = {}, {}
    for eid, element in elements.items():
        a = preload.element_end_actions[eid]
        width = len(a) // 2
        N = float(a[width] / 2 - a[0] / 2)
        expected = np.zeros(len(a))
        expected[0], expected[width] = -N, N
        scale = np.ones(len(a))
        if type(element) is ElasticFrame2D:
            scale[[2, 5]] = 1 / _length(element)
        if type(element) is ElasticFrame3D:
            scale[[3, 4, 5, 9, 10, 11]] = 1 / _length(element)
        if np.any(abs((a - expected) * scale) > _RESIDUAL_LIMIT * abs(N)):
            raise ValueError(f"non-axial reference end actions: {eid}")
        forces[eid] = N
        geometric[eid] = geometric_stiffness(element, N)
    groups = {
        group: np.stack([geometric[eid] for eid in model.dofs.element_ids(group)])
        for group in model.dofs.group_ids
    }
    g = assemble_csr(model.dofs, groups).stiffness
    gr = reduce_tangent(g, transform)
    result = solve_buckling_pencil(kr, gr, coordinate_scale=coordinate_scale)
    # Perturbation modes are homogeneous P phi, never offset + P phi.
    modes = transform.matrix.to_dense() @ result.vectors
    return ReferenceBuckling(
        model, transform, preload, MappingProxyType(forces), g, gr, result, _freeze(modes)
    )
