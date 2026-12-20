"""Research-only inertia screen of a declared reduced alpha *chart* Hessian.

No global equilibrium, eigenbuckling or publication. Use the symmetric chart
Hessian, not the generally nonsymmetric left-spatial tangent at nonzero force.
"""

from dataclasses import dataclass

import numpy as np

from ..core.element_inputs import exact_real, real_array


@dataclass(frozen=True, slots=True)
class AlphaCurvatureScreen:
    free: tuple[int, ...]
    scaled_eigenvalues: tuple[float, ...]
    threshold: float
    symmetry_defect: float
    positive: int
    near_zero: int
    negative: int


def screen_alpha_curvature(chart_hessian, length_m, energy_scale_J, free):
    """Work-scaled inertia under the explicitly declared coordinate restriction.

    Coordinate order: UX UY UZ RX RY RZ alpha at each end. The coordinate
    scaling is (L,L,L,1,1,1,1/L). Only the 14-coordinate condensed chart is
    admitted. This is a local curvature diagnostic, not a stability verdict.
    """
    H = real_array(chart_hessian, (14, 14))
    L = exact_real(length_m, "length_m")
    energy = exact_real(energy_scale_J, "energy_scale_J")
    if L <= 0 or energy <= 0:
        raise ValueError("positive length and energy scale required")
    if (type(free) is not tuple or not free
            or any(type(i) is not int or not 0 <= i < 14 for i in free)
            or len(set(free)) != len(free)):
        raise ValueError("explicit unique free-coordinate tuple required")
    scale = np.tile([L, L, L, 1., 1., 1., 1./L], 2)[list(free)]
    K = H[np.ix_(free, free)] * np.outer(scale, scale) / energy
    if not np.isfinite(K).all():
        raise ValueError("nonfinite scaled curvature")
    # Scale before norms to avoid overflow and retain a relative test.
    magnitude = float(np.max(np.abs(K)))
    unit = K / magnitude if magnitude else K
    defect = float(np.linalg.norm(unit-unit.T) / max(np.linalg.norm(unit), 1e-300))
    if defect > 1e-10:
        raise ValueError("symmetric chart Hessian required")
    eigen = np.linalg.eigvalsh((K+K.T)/2)
    if not np.isfinite(eigen).all():
        raise ValueError("nonfinite scaled spectrum")
    threshold = float(1e-10 * np.max(np.abs(eigen)))
    positive = int(np.count_nonzero(eigen > threshold))
    negative = int(np.count_nonzero(eigen < -threshold))
    return AlphaCurvatureScreen(free, tuple(map(float, eigen)), threshold, defect,
                                positive, len(free)-positive-negative, negative)
