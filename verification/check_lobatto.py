"""Run against an installed StructDesignPy package with Python and NumPy."""

import math
import unittest
import warnings
from unittest.mock import patch

import numpy as np
from numpy.polynomial.legendre import Legendre

from structdesignpy.elements.fiber_station import lobatto_rule


class StationTests(unittest.TestCase):
    def test_moments_and_symmetry(self):
        for n in (3, 5, 7):
            x, w = np.asarray(lobatto_rule(n)).T
            self.assertEqual(tuple(x[[0, -1]]), (0.0, 1.0))
            self.assertTrue(np.all(np.diff(x) > 0))
            self.assertTrue(np.all(w > 0))
            np.testing.assert_allclose(x + x[::-1], 1, rtol=0, atol=1e-14)
            for k in range(2 * n - 2):
                integral = math.fsum(w * x**k)
                self.assertAlmostEqual(integral, 1 / (k + 1), delta=1e-14)

    def test_real_points_in_complex_storage(self):
        for n in (3, 5, 7):
            expected = lobatto_rule(n)
            roots = Legendre.basis(n - 1).deriv().roots().astype(complex)
            with patch.object(Legendre, "roots", return_value=roots[::-1]):
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    self.assertEqual(lobatto_rule(n), expected)

    def test_imaginary_component(self):
        with patch.object(Legendre, "roots", return_value=np.array([1e-15j])):
            with self.assertRaises(ArithmeticError):
                lobatto_rule(3)


if __name__ == "__main__":
    unittest.main()
