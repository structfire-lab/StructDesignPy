"""Full-spectrum linear modal research on the common SPD eigenproblem.

Constant affine perturbations only. No mass repair, modal truncation solver,
response-spectrum rule, or automatic physical stability classification.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve

from structdesignpy.assembly import CSRMatrix
from structdesignpy.assembly.mass_assembly import _admit_mass, project_mass
from structdesignpy.core.element_inputs import real_array
from structdesignpy.constraints.affine import Transformation
from structdesignpy.solvers.eigenproblem import (
    DefiniteEigenResult,
    _equilibrated_metric,
    _square,
    _symmetric,
    solve_symmetric_definite,
)
from structdesignpy.solvers.sparse_equilibrium import reduce_tangent

_LIMIT = 1e-10  # Existing GEN modal Gram, subspace and closure limit.
_EPS = np.finfo(float).eps


def _freeze(a):
    return real_array(a, np.shape(a))


def _columns(value, n, field):
    shape = np.shape(value)
    if len(shape) != 2 or shape[0] != n:
        raise ValueError(f"{field}: ordered matrix columns required")
    return real_array(value, shape)


@dataclass(frozen=True, slots=True, eq=False)
class ModalSpectrum:
    stiffness_reduced: np.ndarray
    mass_reduced: np.ndarray
    eigen: DefiniteEigenResult
    omega_rad_s: tuple[float | None, ...]
    frequencies_Hz: tuple[float | None, ...]
    periods_s: tuple[float | None, ...]
    rigid_count: int | None
    unexplained_null_count: int | None


def modal_spectrum(stiffness, mass, *, rigid_basis=None):
    """Reuse common dense generalized eigen solver, with no changes to its guards.

    Only POSITIVE roots get oscillation quantities. A declared complete rigid
    basis is independently derived by the caller; verify independence and
    inclusion in the mass-whitened zero subspace, not its physical completeness.
    """
    return _modal_spectrum(stiffness, mass, rigid_basis, solve_symmetric_definite)


def _modal_spectrum(stiffness, mass, rigid_basis, solve):
    k, m = _square(stiffness), _square(mass)
    result = solve(k, m)
    omega = tuple(
        float(np.sqrt(v)) if kind == 'POSITIVE' else None
        for v, kind in zip(result.eigenvalues, result.kinds, strict=True)
    )
    frequencies = tuple(v / (2 * np.pi) if v is not None else None for v in omega)
    periods = tuple(2 * np.pi / v if v is not None else None for v in omega)
    if any(
        not np.isfinite(v) or v <= 0
        for seq in (omega, frequencies, periods)
        for v in seq
        if v is not None
    ):
        raise ArithmeticError('unrepresentable vibration quantity')
    rigid = unexplained = None
    if rigid_basis is not None:
        n = len(m)
        basis = _columns(rigid_basis, n, 'rigid_basis')
        rigid = basis.shape[1]
        zero = np.array([kind == 'ZERO_BAND' for kind in result.kinds])
        if rigid > np.count_nonzero(zero):
            raise ValueError('declared rigid basis exceeds numerical nullspace')
        if rigid:
            # Modal mass coordinates are an orthonormal representation of M.
            d = result.metric_scale
            ms = (m / d[:, None]) / d[None, :]
            coefficients = (d[:, None] * result.vectors).T @ ms @ (d[:, None] * basis)
            if not np.isfinite(coefficients).all():
                raise ArithmeticError('nonfinite rigid basis coordinates')
            u, s, _ = np.linalg.svd(coefficients, full_matrices=False)
            if not s[0] or s[-1] <= 64 * _EPS * n * s[0]:
                raise ValueError('dependent declared rigid basis')
            if np.any(~zero) and np.linalg.norm(u[~zero, :], 2) > _LIMIT:
                raise ValueError('declared rigid basis outside numerical nullspace')
        unexplained = int(np.count_nonzero(zero)) - rigid
    return ModalSpectrum(
        _freeze(k), _freeze(m), result, omega, frequencies, periods, rigid, unexplained
    )


@dataclass(frozen=True, slots=True, eq=False)
class ModalParticipation:
    labels: tuple[str, ...]
    global_influence: np.ndarray
    reduced_force_columns: np.ndarray
    projected_influence: np.ndarray
    gamma: np.ndarray
    effective_mass: np.ndarray
    full_influence_mass: np.ndarray
    projected_mass: np.ndarray
    constrained_mass: np.ndarray
    positive_mode_mass: np.ndarray
    group_indices: tuple[tuple[int, ...], ...]
    group_effective_mass: np.ndarray
    cumulative_group_mass: np.ndarray
    cumulative_fraction_projected: tuple[tuple[float | None, ...], ...]
    cumulative_fraction_full: tuple[tuple[float | None, ...], ...]


def _energy(m, vectors):
    energy = np.sum(vectors * (m @ vectors), axis=0)
    if not np.isfinite(energy).all() or np.any(energy < 0):
        raise ArithmeticError('unresolved influence energy')
    return energy


def _require_close(left, right, scale, message):
    if (
        not np.isfinite(left).all()
        or not np.isfinite(right).all()
        or not np.isfinite(scale).all()
        or np.any(abs(left - right) > _LIMIT * scale)
    ):
        raise ArithmeticError(message)


def modal_participation(spectrum, mass, projection, influence, *, labels):
    """Evaluate explicit global acceleration/velocity influence columns.

    For r, b=P.T M r, Gamma=Phi.T b and m_eff=Gamma**2. The independent
    projection solve M_r q_r=b establishes the represented mass b.T q_r;
    the complement is the M-energy of r-P q_r. Units follow r, not always kg.
    All modes (including nonoscillatory ones) enter mass closure. Cumulative
    results are at numerical-group boundaries, not partial repeated eigenspaces.
    """
    if type(spectrum) is not ModalSpectrum:
        raise ValueError('exact ModalSpectrum required')
    m = _square(mass)
    m = _admit_mass(m, len(m))  # Same exact-symmetric PSD admission as P0 assembly.
    p = _columns(projection, len(m), 'projection')
    r = _columns(influence, len(m), 'influence')
    mr = spectrum.mass_reduced
    if p.shape[1] != len(mr):
        raise ValueError('projection columns must match modal coordinates')
    labels = tuple(labels)
    if (
        len(labels) != r.shape[1]
        or not labels
        or any(type(x) is not str or not x.strip() for x in labels)
        or len(set(labels)) != len(labels)
    ):
        raise ValueError('unique nonempty influence labels required')
    d = spectrum.eigen.metric_scale
    # Compare in the metric-equilibrated coordinates; no loose dimensional norm.
    scaled_projection = p / d[None, :]
    projected_metric = scaled_projection.T @ m @ scaled_projection
    ms = (mr / d[:, None]) / d[None, :]
    _require_close(projected_metric, ms, np.ones_like(ms), 'modal mass/projection mismatch')
    b = p.T @ (m @ r)
    bs = b / d[:, None]
    # Independent SPD projection, NOT derived from modal completeness.
    qs = solve(_equilibrated_metric(mr, d), bs, assume_a='pos')
    q = qs / d[:, None]
    gamma = (d[:, None] * spectrum.eigen.vectors).T @ bs
    effective = gamma**2
    full = _energy(m, r)
    projected = np.sum(bs * qs, axis=0)
    remainder = r - p @ q
    constrained = _energy(m, remainder)
    if not np.isfinite(projected).all() or np.any(projected < 0):
        raise ArithmeticError('unresolved projected influence energy')
    _require_close(effective.sum(axis=0), projected, projected, 'effective mass closure failed')
    _require_close(projected + constrained, full, full, 'projection mass closure failed')
    # Test orthogonality without a coordinate-dependent force norm.
    orthogonal = scaled_projection.T @ (m @ remainder)
    orthogonal_scale = np.broadcast_to(np.sqrt(full), orthogonal.shape)
    _require_close(
        orthogonal,
        np.zeros_like(orthogonal),
        orthogonal_scale,
        'influence projection orthogonality failed',
    )
    positive = np.array([kind == 'POSITIVE' for kind in spectrum.eigen.kinds])
    groups = spectrum.eigen.numerical_groups
    grouped = np.stack([effective[list(g)].sum(axis=0) for g in groups])
    cumulative = np.cumsum(grouped, axis=0)

    def fractions(denominator):
        return tuple(
            tuple(float(v / d0) if d0 > 0 else None for v, d0 in zip(row, denominator, strict=True))
            for row in cumulative
        )

    return ModalParticipation(
        labels,
        _freeze(r),
        _freeze(b),
        _freeze(q),
        _freeze(gamma),
        _freeze(effective),
        _freeze(full),
        _freeze(projected),
        _freeze(constrained),
        _freeze(effective[positive].sum(axis=0)),
        groups,
        _freeze(grouped),
        _freeze(cumulative),
        fractions(projected),
        fractions(full),
    )


@dataclass(frozen=True, slots=True, eq=False)
class AssembledModal:
    transformation: Transformation
    spectrum: ModalSpectrum
    modes_global: np.ndarray
    participation: ModalParticipation | None


def solve_modes(
    stiffness,
    mass,
    transformation,
    *,
    global_influence=None,
    reduced_influence=None,
    labels=(),
    rigid_basis=None,
):
    """Reuse common CSR reduction; modes are P phi, never offset+P phi.

    Input matrices must correspond to the same caller-owned linear model and
    DOF order. No automatic generation of ground directions or rigid bases.
    Reduced influence means an admissible motion r=P r_r, not imposed ground
    motion outside range(P). Both inputs are deliberately mutually exclusive.
    """
    if (
        type(stiffness) is not CSRMatrix
        or type(mass) is not CSRMatrix
        or type(transformation) is not Transformation
        or stiffness.shape != mass.shape
    ):
        raise ValueError('matching CSR matrices and exact constant Transformation required')
    _symmetric(_square(stiffness))  # Do not hide global skew by projection.
    _admit_mass(_square(mass), mass.shape[0])
    kr = reduce_tangent(stiffness, transformation)
    mr = project_mass(mass, transformation)
    spectrum = modal_spectrum(kr, mr, rigid_basis=rigid_basis)
    p = transformation.matrix.to_dense()
    if global_influence is not None and reduced_influence is not None:
        raise ValueError('choose global or reduced influence, not both')
    if reduced_influence is not None:
        global_influence = p @ _columns(reduced_influence, p.shape[1], 'reduced_influence')
    participation = None
    if global_influence is not None:
        participation = modal_participation(spectrum, mass, p, global_influence, labels=labels)
    elif tuple(labels):
        raise ValueError('labels require influence columns')
    return AssembledModal(
        transformation, spectrum, _freeze(p @ spectrum.eigen.vectors), participation
    )
