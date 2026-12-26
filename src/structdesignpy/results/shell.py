"""Recover elastic resultants and face stresses on a flat quadrilateral.

Local x follows the first edge. Positive z follows the corner order.
For small displacements in m and radians, with no history or extrapolation.
See docs/provenance/structdesignpy/shell_recovery.md.
"""

from dataclasses import dataclass
from math import sqrt

import numpy as np

from ..core.element_inputs import real_array
from ..elements.flat_shell import _CORNERS, FlatShellQ4, _edge_shear, _plane, _shape


@dataclass(frozen=True, slots=True, eq=False)
class ShellResponse:
    """Four Gauss rows in corner order, components xx, yy, xy or xz, yz.

    Global positions have shape (4, 3) in m. Membrane, moment and face
    stress arrays have shape (4, 3) in N/m, N and Pa. Local transverse
    shear has shape (4, 2) in N/m. Face labels refer to signed local z.
    """

    positions_m: np.ndarray
    membrane_N_per_m: np.ndarray
    moment_N: np.ndarray
    transverse_N_per_m: np.ndarray
    plus_face_Pa: np.ndarray
    minus_face_Pa: np.ndarray


def shell_response(shell: FlatShellQ4, displacement_glb: np.ndarray) -> ShellResponse:
    """Recover local results from one element's global (24,) vector in m and rad.

    Supply corner-major translations then rotations. No model state is advanced.
    Raises TypeError for a different element and ValueError for invalid vectors.
    The caller must associate the vector with the right element and accepted step.
    """
    if not isinstance(shell, FlatShellQ4):
        raise TypeError("expected a FlatShellQ4")
    u = real_array(displacement_glb, (24,))
    xy, transform = _plane(shell.vertices_m)
    q = transform @ u
    rot = q.reshape(4, 6)[:, 3:5]
    normal_change = np.column_stack((rot[:, 1], -rot[:, 0]))
    t, E, nu = shell.thickness_m, shell.E_Pa, shell.nu
    D = (
        E
        * t**3
        / (12 * (1 - nu**2))
        * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    )
    shear_modulus = E / (2 * (1 + nu))
    edge = np.array(
        [[_edge_shear(xy, i, side) @ q for side in (-1, 1)] for i in (0, 1)]
    )
    points, moments, shear = [], [], []
    for x, y in _CORNERS / sqrt(3):
        N, dN = _shape(x, y)
        J = dN @ xy
        points.append(N @ shell.vertices_m)
        a = np.linalg.solve(J, dN @ normal_change)
        moments.append(D @ [a[0, 0], a[1, 1], a[1, 0] + a[0, 1]])
        ties = np.array([[1 - y, 1 + y], [1 - x, 1 + x]])
        gamma = np.linalg.solve(J, (ties * edge).sum(axis=1) / 2)
        shear.append((5 / 6) * shear_modulus * t * gamma)
    n = shell.membrane_resultants(u)
    m = real_array(moments, (4, 3))
    return ShellResponse(
        real_array(points, (4, 3)),
        n,
        m,
        real_array(shear, (4, 2)),
        real_array(n / t + 6 * m / t**2, (4, 3)),
        real_array(n / t - 6 * m / t**2, (4, 3)),
    )
