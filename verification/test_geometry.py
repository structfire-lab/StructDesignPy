"""Fiber sections of H shapes from dimensions. Run with the installed package."""

import math
import unittest

import numpy as np
from structdesignpy.sections.shapes import h_shape

H, B, TW, TF, R = 0.4, 0.2, 0.008, 0.013, 0.016
CLEAR = H - 2 * TF
E, FY = 205e9, 355e6
GRIDS = [(2, 2), (7, 5), (40, None), (41, 20), (60, 31)]


class HShapeTests(unittest.TestCase):
    def test_exact_properties(self):
        s = h_shape(H, B, TW, TF).exact["steel"]
        for got, want in (
            (s.area_m2, 2 * B * TF + CLEAR * TW),
            (s.Iz_m4, (B * H**3 - (B - TW) * CLEAR**3) / 12),
            (s.Iy_m4, (2 * TF * B**3 + CLEAR * TW**3) / 12),
        ):
            self.assertAlmostEqual(got / want, 1, delta=1e-13)
        self.assertLess(max(abs(s.Sz_m3), abs(s.Sy_m3)), 1e-18)

    def test_fillets_against_integration(self):
        plain = h_shape(H, B, TW, TF).exact["steel"]
        x, w = np.polynomial.legendre.leggauss(32)
        angle = (x + 1) * np.pi / 4
        for radius in (R, 0.040):
            with self.subTest(radius=radius):
                shape = h_shape(H, B, TW, TF, fillet_m=radius, columns=12)
                rolled = shape.exact["steel"]
                # Integrate vertical strips independently of the point fibers.
                z = radius * (1 - np.cos(angle))
                dz = radius * np.sin(angle) * np.pi / 4
                dy = radius * (1 - np.sin(angle))
                y = CLEAR / 2
                integral = [
                    4 * w @ (dy * dz),
                    4 * w @ ((y**3 - (y - dy) ** 3) * dz / 3),
                    4 * w @ ((TW / 2 + z) ** 2 * dy * dz),
                ]
                delta = [
                    rolled.area_m2 - plain.area_m2,
                    rolled.Iz_m4 - plain.Iz_m4,
                    rolled.Iy_m4 - plain.Iy_m4,
                ]
                np.testing.assert_allclose(delta, integral, rtol=1e-11, atol=0)

    def test_fibers_lose_only_the_inertia_of_the_cells(self):
        for rows, columns in GRIDS:
            shape = h_shape(H, B, TW, TF, rows=rows, columns=columns)
            got, want = shape.fiber_properties("steel"), shape.exact["steel"]
            self.assertAlmostEqual(got.area_m2 / want.area_m2, 1, delta=1e-12)
            self.assertLess(max(abs(got.Sz_m3), abs(got.Sy_m3)), 1e-12 * want.area_m2 * H)
            y = shape.layout.centroid_loc_yz_m[:, 0]
            flange = len(set(y[y > CLEAR / 2]))
            web = len(set(y[abs(y) < CLEAR / 2]))
            lost = 2 * B * TF * (TF / flange) ** 2 / 12 + TW * CLEAR * (CLEAR / web) ** 2 / 12
            self.assertAlmostEqual((got.Iz_m4 + lost) / want.Iz_m4, 1, delta=1e-12)
