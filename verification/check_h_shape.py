"""Fiber sections of H shapes from dimensions. Run with the installed package."""

import math
import unittest

import numpy as np
from scipy.optimize import brentq
from structdesignpy import Dof, NodalLoad, Support, fiber
from structdesignpy.sections.shapes import h_shape

H, B, TW, TF, R = 0.4, 0.2, 0.008, 0.013, 0.016
CLEAR = H - 2 * TF
E, FY = 205e9, 355e6
GRIDS = [(2, 2), (7, 5), (40, None), (41, 20), (60, 31)]


def moments(section, axial_N, curvatures):
    """Moments about local z for growing curvatures at a constant axial force."""
    state, out = section.initialize(), []

    def respond(strain, k):
        return section.evaluate(state, np.array([strain, 0.0, k]))

    def rest(strain, k):
        return respond(strain, k).force_basic[0] - axial_N

    for k in curvatures:
        # The laws harden, so that the axial force grows with the axial strain.
        result = respond(brentq(rest, -0.2, 0.2, args=(k,), xtol=1e-14), k)
        state = result.trial
        out.append(result.force_basic[2])
    return np.array(out)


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

    def test_plastic_modulus(self):
        for rows, columns in ((2, 2), (7, 5), (40, 40)):
            layout = h_shape(H, B, TW, TF, rows=rows, columns=columns).layout
            got = layout.area_m2 @ abs(layout.centroid_loc_yz_m)
            strong = B * TF * (H - TF) + TW * CLEAR**2 / 4
            weak = TF * B**2 / 2 + CLEAR * TW**2 / 4
            np.testing.assert_allclose(got, [strong, weak], rtol=1e-12)

    def test_elastic_section_forces(self):
        shape = h_shape(H, B, TW, TF, fillet_m=R, columns=20)
        section = shape.section(steel=fiber.LinearElasticMaterial(E))
        p = shape.fiber_properties("steel")
        result = section.evaluate(section.initialize(), np.array([1e-4, 2e-3, 3e-3]))
        want = E * np.array([p.area_m2 * 1e-4, p.Iy_m4 * 2e-3, p.Iz_m4 * 3e-3])
        np.testing.assert_allclose(result.force_basic, want, rtol=1e-12)
        for plane, inertia in (("depth", p.Iz_m4), ("width", p.Iy_m4)):
            section = shape.section(steel=fiber.LinearElasticMaterial(E), plane=plane)
            result = section.evaluate(section.initialize(), np.array([0.0, 0.0, 3e-3]))
            np.testing.assert_allclose(result.force_basic[2], E * inertia * 3e-3, rtol=1e-12)

    def test_plastic_moment_with_an_elastic_core(self):
        # Flanges yield, the web is elastic up to FY / (E k): M = FY (Z - TW c^2 / 3).
        section = h_shape(H, B, TW, TF).section(steel=fiber.SteelBilinearKinematic(E, FY, 1e-9 * E))
        plastic = B * TF * (H - TF) + TW * CLEAR**2 / 4
        for k in np.array([1.5, 3.0, 10.0]) * FY / E / (CLEAR / 2):
            moment = moments(section, 0.0, [k])[0]
            core = FY / (E * k)
            self.assertAlmostEqual(moment / (FY * (plastic - TW * core**2 / 3)), 1, delta=5e-3)

    def test_forty_rows_against_a_fine_grid(self):
        steel = fiber.SteelMenegottoPinto(E, FY, 0.01)
        area = h_shape(H, B, TW, TF).exact["steel"].area_m2
        for plane, depth in (("depth", H), ("width", B)):
            coarse, fine = (
                h_shape(H, B, TW, TF, rows=n, columns=n).section(steel=steel, plane=plane)
                for n in (40, 400)
            )
            k = np.linspace(0, 0.15 / depth, 61)[1:]
            for share in (0.0, 0.2, 0.4):
                a, b = (moments(s, -share * area * FY, k) for s in (coarse, fine))
                self.assertLess(abs(a - b).max(), 0.01 * abs(b).max())

    def test_cantilever(self):
        shape, length, load = h_shape(H, B, TW, TF, fillet_m=R), 3.0, 1e4
        section = shape.section(steel=fiber.LinearElasticMaterial(E))
        frame = fiber.ForceBasedFiberFrame2D(
            "m", (0.0, 0.0), (length, 0.0), section, 4e5, station_count=5
        )
        model = fiber.SpatialModel(
            {"a": (0.0, 0.0, 0.0), "b": (length, 0.0, 0.0)},
            [fiber.SpatialMember("m", ("a", "b"), fiber.FiberForceBasedAdapter(frame))],
            [Support("a", q) for q in (Dof.UX, Dof.UY, Dof.RZ)],
            planar_xy=True,
        )
        session = fiber.AmbientSession(
            model,
            [NodalLoad("b", Dof.UY, -load)],
            run_id="h-shape",
            force_scale_N=load,
            length_scale_m=length,
        )
        step = session.advance(1.0, parent=session.advance(0.0, parent=None))
        inertia = shape.fiber_properties("steel").Iz_m4
        tip = fiber.capture(session, step).nodes["b"].displacement_m[1]
        self.assertAlmostEqual(tip / (-load * length**3 / (3 * E * inertia)), 1, delta=1e-10)

    def test_rejected_input(self):
        for sizes, options in (
            ((0.4, 0.2, 0.008, 0.2), {}),
            ((0.4, 0.2, 0.2, 0.013), {}),
            ((0.4, 0.2, 0.008, 0.013), {"fillet_m": 0.1}),
            ((0.4, 0.2, 0.008, -0.013), {}),
            ((0.4, 0.2, 0.008, 0.0), {}),
            ((0.4, math.nan, 0.008, 0.013), {}),
            ((0.4, 0.2, 0.008, 0.013), {"rows": 1}),
            ((0.4, 0.2, 0.008, 0.013), {"rows": 40.0}),
            ((0.4, 0.2, 0.008, 0.013), {"columns": 0}),
        ):
            with self.assertRaises(ValueError):
                h_shape(*sizes, **options)
        steel = fiber.LinearElasticMaterial(E)
        shape = h_shape(H, B, TW, TF)
        for laws in ({}, {"concrete": steel}, {"steel": steel, "bars": steel}):
            with self.assertRaises(ValueError):
                shape.section(**laws)
        with self.assertRaises(ValueError):
            shape.section(steel=steel, plane="width")


if __name__ == "__main__":
    unittest.main()
