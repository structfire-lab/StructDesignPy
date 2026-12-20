"""Reference Euler–Bernoulli inertia in existing StructDesignPy DOF layouts.

Derived by integrating kinetic energy of the linear axial/twist and cubic
Hermite transverse fields. Optional bending rotary inertia is explicit;
3D torsional inertia uses Iy+Iz, never the Saint-Venant stiffness constant J.
"""

from dataclasses import dataclass

import numpy as np

from structdesignpy.core._immutable import _immutable_array
from structdesignpy.core.element_inputs import exact_real
from structdesignpy.elements.frame2d import ElasticFrame2D
from structdesignpy.elements.frame3d import ElasticFrame3D
from structdesignpy.elements.truss import ElasticTruss3D


@dataclass(frozen=True, slots=True, eq=False)
class FrameMass:
    mass_local: np.ndarray
    global_to_local: np.ndarray
    mass_global: np.ndarray
    total_mass_kg: float
    formulation: str
    bending_rotary: bool
    torsional_rotary: bool


def _positive(value, label):
    value = exact_real(value, label)
    if value <= 0:
        raise ValueError(f"positive {label} required")
    return value


def _hermite(length_m, x):
    L = length_m
    N = np.array([1 - 3*x*x + 2*x**3, L*(x - 2*x*x + x**3),
                  3*x*x - 2*x**3, L*(-x*x + x**3)])
    dN = np.array([(-6*x + 6*x*x)/L, 1 - 4*x + 3*x*x,
                   (6*x - 6*x*x)/L, -2*x + 3*x*x])
    return N, dN


def _bending(length_m, mass_kg, rotary_kg_m2):
    # Four Gauss points integrate N.T N (degree 6) exactly.
    points, weights = np.polynomial.legendre.leggauss(4)
    matrix = np.zeros((4, 4))
    for xi, w in zip((points + 1)/2, weights/2, strict=True):
        N, dN = _hermite(length_m, xi)
        matrix += w * (mass_kg * np.outer(N, N) + rotary_kg_m2 * np.outer(dN, dN))
    return matrix


def _linear_block(total, lumped):
    return total / 2 * np.eye(2) if lumped else total / 6 * np.array([[2., 1.], [1., 2.]])


def _mass_value(density, measure, length):
    value = density * measure * length
    if not np.isfinite(value) or value / 6 <= 0:
        raise ValueError("unrepresentable positive mass or section inertia")
    return value


def _congruence(local, transform):
    # This is a constructed symmetric energy operator with known provenance.
    # Bound its actual multiply skew before storing one symmetric snapshot.
    raw = transform.T @ local @ transform
    magnitude = abs(transform).T @ abs(local) @ abs(transform)
    n = len(local)
    eps = np.finfo(float).eps
    gamma = (2 * n * eps) / (1 - 2 * n * eps)
    if not np.isfinite(raw).all() or not np.isfinite(magnitude).all():
        raise ArithmeticError("nonfinite mass transformation")
    if np.any(abs(raw - raw.T) > 2 * gamma * magnitude):
        raise ArithmeticError("mass congruence outside derived skew bound")
    global_mass = raw / 2 + raw.T / 2
    if np.any((raw != 0) & (global_mass == 0) & (raw == raw.T)):
        raise ArithmeticError("unrepresentable transformed mass")
    return global_mass


def frame_mass(element, density_kg_m3, *, lumped, bending_rotary):
    """Use the actual frame's reference transform and canonical i/j DOF order.

    Lumped mass is endpoint quadrature of translation and explicitly admitted
    physical section rotary inertia; it is NOT Hermite row-sum lumping.
    Bending rotation rows may be zero. Consistent 3D includes polar inertia.
    No artificial inertia, shear deformation or warping inertia.
    """
    rho = _positive(density_kg_m3, "density_kg_m3")
    if type(lumped) is not bool or type(bending_rotary) is not bool:
        raise ValueError("explicit boolean mass formulation and rotary choice required")
    planar = type(element) is ElasticFrame2D
    if planar:
        length = element._geometry()[0]
        area = element.area_m2
        m = _mass_value(rho, area, length)
        iz = _mass_value(rho, element.I_m4, length) if bending_rotary else 0.0
        local = np.zeros((6, 6))
        local[np.ix_([0, 3], [0, 3])] = _linear_block(m, lumped)
        ids = [1, 2, 4, 5]
        local[np.ix_(ids, ids)] = (
            np.diag([m/2, iz/2, m/2, iz/2]) if lumped else _bending(length, m, iz)
        )
    elif type(element) is ElasticFrame3D:
        length = element.frame.length_m
        section = element.section
        m = _mass_value(rho, section.area_m2, length)
        iy = _mass_value(rho, section.Iy_m4, length) if bending_rotary else 0.0
        iz = _mass_value(rho, section.Iz_m4, length) if bending_rotary else 0.0
        polar = _mass_value(rho, section.Iy_m4 + section.Iz_m4, length)
        local = np.zeros((12, 12))
        local[np.ix_([0, 6], [0, 6])] = _linear_block(m, lumped)
        local[np.ix_([3, 9], [3, 9])] = _linear_block(polar, lumped)
        for ids, inertia, sign in (([1, 5, 7, 11], iz, 1.), ([2, 4, 8, 10], iy, -1.)):
            bend = (np.diag([m/2, inertia/2, m/2, inertia/2]) if lumped
                    else _bending(length, m, inertia))
            signs = np.array([1., sign, 1., sign])
            local[np.ix_(ids, ids)] = bend * np.outer(signs, signs)
    else:
        raise ValueError("exact existing ElasticFrame2D or ElasticFrame3D required")
    if not np.isfinite(local).all():
        raise ArithmeticError("nonfinite local mass")
    transform = element.linear_operators().global_to_local
    global_mass = _congruence(local, transform)
    return FrameMass(
        _immutable_array(local, np.float64), transform, _immutable_array(global_mass, np.float64),
        m, "ENDPOINT_LUMPED" if lumped else "CONSISTENT", bending_rotary, not planar,
    )


def truss_mass(element, density_kg_m3, *, lumped, planar_xy=False):
    """Reuse the already-migrated truss mass; explicit planar sub-layout only.

    The 2D view is UX, UY at i/j, for an independent planar operator consumer.
    The existing ElasticTruss3D retains its own six ordered DOFs.
    """
    if type(element) is not ElasticTruss3D or type(planar_xy) is not bool:
        raise ValueError("exact truss and explicit plane flag required")
    matrix = element.translational_mass(density_kg_m3, lumped=lumped)
    if not planar_xy:
        return matrix
    if element.coordinates_m[0, 2] != element.coordinates_m[1, 2]:
        raise ValueError("planar XY mass requires a planar reference truss")
    ids = [0, 1, 3, 4]
    return _immutable_array(matrix[np.ix_(ids, ids)], np.float64)
