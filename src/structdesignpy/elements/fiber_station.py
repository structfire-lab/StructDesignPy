"""Existing D1 fibre station rule, reference interpolation and spatial pullback."""

import math

import numpy as np
from numpy.polynomial.legendre import Legendre

from .corotational3d import _skew


def lobatto_rule(count):
    """Ordered reference stations and normalized weights on [0,1]."""
    if type(count) is not int or count not in (3, 5, 7):
        raise ValueError("explicit 3, 5 or 7 Lobatto stations required")
    polynomial = Legendre.basis(count - 1)
    # Legendre derivative roots are real even when stored in a complex array.
    roots = np.asarray(polynomial.deriv().roots())
    if (roots.imag != 0.0).any():
        raise ArithmeticError("Lobatto stations must be real")
    points = np.r_[-1.0, np.sort(roots.real), 1.0]
    weights = 1.0 / (count * (count - 1) * polynomial(points) ** 2)
    return tuple((float((x + 1.0) / 2.0), float(w)) for x, w in zip(points, weights, strict=True))


def basic_interpolation(length_m, station):
    """Reference-length axial and two curvature rows, plus independent torsion."""
    if (
        not math.isfinite(length_m)
        or length_m <= 0.0
        or not math.isfinite(station)
        or not 0.0 <= station <= 1.0
    ):
        raise ValueError("invalid length or station")
    a, b = (-4.0 + 6.0 * station) / length_m, (-2.0 + 6.0 * station) / length_m
    matrix = np.zeros((3, 7))
    matrix[0, 0] = 1.0 / length_m
    matrix[1, [2, 5]] = a, b
    matrix[2, [3, 6]] = a, b
    torsion = np.zeros(7)
    torsion[[1, 4]] = -1.0 / length_m, 1.0 / length_m
    return matrix, torsion


def spatial_fiber_pullback(jacobian, hessians, force, tangent):
    """Transport the basic Hessian to the spatial derivative, retaining its skew term."""
    spatial_force = jacobian.T @ force
    chart = jacobian.T @ tangent @ jacobian + np.einsum("a,aij->ij", force, hessians)
    spatial = chart.copy()
    for block in (slice(3, 6), slice(9, 12)):
        spatial[block, block] -= 0.5 * _skew(spatial_force[block])
    if not all(np.isfinite(x).all() for x in (spatial_force, chart, spatial)):
        raise ValueError("nonfinite fiber element response")
    return spatial_force, chart, spatial
