"""Steel with a yield plateau and kinematic hardening. Run with the installed package."""

import math
import unittest
from itertools import pairwise

import numpy as np
from structdesignpy import Dof, NodalLoad, Support, fiber

E, FY, START, ET = 205e9, 235e6, 10 * 235e6 / 205e9, 0.02 * 205e9
LAW = fiber.SteelTrilinearKinematic(E, FY, START, ET)


def follow(law, strains):
    """Stress and tangent of one point along a history."""
    state, out = law.initialize(np.array([7])), []
    for e in strains:
        trial = law.evaluate(state, np.array([float(e)]))
        state = trial.trial
        out.append((trial.stress_Pa[0], trial.tangent_Pa[0]))
    return np.array(out).T


def rectangle(rows, depth, width, law):
    y = (np.arange(rows) + 0.5) * depth / rows - depth / 2
    layout = fiber.FiberLayout3D(
        tuple(f"f{i:03d}" for i in range(rows)),
        np.arange(rows),
        np.column_stack((y, np.zeros(rows))),
        np.full(rows, width * depth / rows),
        np.zeros(rows, dtype=np.int64),
    )
    return fiber.AmbientFiberSection(layout, (law,))


class PlateauTests(unittest.TestCase):
    def close(self, got, want, rel=1e-12):
        self.assertTrue(math.isclose(got, want, rel_tol=rel), (got, want))

    def test_monotonic_curve(self):
        for sign in (-1, 1):
            for steps in (1, 7, 400):
                for end in (0.5 * FY / E, 0.6 * START, 1.3 * START, 0.03):
                    path = sign * end * np.arange(1, steps + 1) / steps
                    stress, tangent = follow(LAW, path)
                    self.close(stress[-1], sign * (min(E * end, FY) + ET * max(end - START, 0)))
                    slope = E if end < FY / E else ET if end > START else 0.0
                    self.assertEqual(tangent[-1], slope)

    def test_reversal_after_hardening(self):
        top = 0.02
        peak, turn = FY + ET * (top - START), top - 2 * FY / E
        for steps in (1, 50):
            path = np.linspace(top, turn - 0.004, steps + 1)
            stress, tangent = follow(LAW, path)
            self.close(stress[-1], peak - 2 * FY - ET * 0.004)
            self.assertEqual(tangent[-1], ET)
        stress, tangent = follow(LAW, [top, turn + 1e-6])
        self.close(stress[-1], peak - 2 * FY + E * 1e-6)
        self.assertEqual(tangent[-1], E)

    def test_reversal_on_the_plateau(self):
        top = 0.4 * START
        left = START - top  # both directions use up the same plateau
        turn = top - 2 * FY / E
        for end, want in ((0.9 * left, -FY), (left + 0.003, -FY - ET * 0.003)):
            for steps in (1, 60):
                self.close(follow(LAW, np.linspace(top, turn - end, steps + 1))[0][-1], want)

    def test_limits_against_the_bilinear_law(self):
        history = np.cumsum(np.random.default_rng(3).normal(size=300) * 1.5e-3)
        hardening = E * ET / (E - ET)
        for law, other in (
            (fiber.SteelTrilinearKinematic(E, FY, FY / E, ET), (E, FY, hardening)),
            (fiber.SteelTrilinearKinematic(E, FY, 1e3, ET), (E, FY)),
        ):
            got = follow(law, history)
            want = follow(fiber.SteelBilinearKinematic(*other), history)
            for a, b in zip(got, want, strict=True):
                self.assertLess(abs(a - b).max(), 1e-9 * abs(b).max())

    def test_tangent_is_the_derivative(self):
        state = LAW.initialize(np.arange(6))
        state = LAW.evaluate(state, np.array([0.0, 0.004, 0.015, -0.004, -0.02, 0.02])).trial
        strain, h = np.array([0.0005, 0.006, 0.02, -0.006, -0.025, 0.012]), 1e-8
        trial = LAW.evaluate(state, strain)
        up, down = (LAW.evaluate(state, strain + s * h).stress_Pa for s in (1, -1))
        np.testing.assert_allclose(trial.tangent_Pa, (up - down) / (2 * h), rtol=0, atol=1e-6 * E)
        # A repeated strain keeps the history and has the elastic stiffness.
        self.assertTrue((LAW.evaluate(trial.trial, strain).tangent_Pa == E).all())

    def test_moment_of_a_rectangle(self):
        depth, width = 0.3, 0.1
        section = rectangle(200, depth, width, LAW)
        x, w = np.polynomial.legendre.leggauss(60)
        for edge in (0.8 * FY / E, 3 * FY / E, 0.9 * START, 2 * START, 0.05):
            k = 2 * edge / depth
            cuts = [0, *(c for c in (FY / E, START) if c < edge), edge]
            want = 0.0
            for a, b in pairwise(cuts):
                e = (a + b) / 2 + (b - a) / 2 * x
                stress = np.minimum(E * e, FY) + ET * np.maximum(e - START, 0)
                want += 2 * width / k**2 * (b - a) / 2 * (w @ (stress * e))
            result = section.evaluate(section.initialize(), np.array([0.0, 0.0, k]))
            self.close(result.force_basic[2], want, 1e-3)

    def test_cantilever_through_the_plateau_and_back(self):
        height, depth, width = 3.0, 0.3, 0.1
        section = rectangle(40, depth, width, LAW)
        frame = fiber.ForceBasedFiberFrame2D(
            "c", (0.0, 0.0), (0.0, height), section, 4e5, station_count=5
        )
        model = fiber.SpatialModel(
            {"a": (0.0, 0.0, 0.0), "b": (0.0, height, 0.0)},
            [fiber.SpatialMember("c", ("a", "b"), fiber.FiberForceBasedAdapter(frame))],
            [Support("a", q) for q in (Dof.UX, Dof.UY, Dof.RZ)],
            planar_xy=True,
        )
        session = fiber.AmbientSession(
            model,
            [],
            run_id="plateau",
            control_loads=[NodalLoad("b", Dof.UX, 1e5)],
            force_scale_N=1e5,
            length_scale_m=height,
        )
        step, load = session.advance(0.0, parent=None), []
        for sway in np.r_[np.arange(1, 16) * 0.02, 0.3 - np.arange(1, 31) * 0.02]:
            step = session.advance_displacement("b", Dof.UX, float(sway), parent=step)
            load.append(1e5 * step.factor)
            base = next(r for r in fiber.capture(session, step).reactions if r.dof == "RZ")
            self.close(abs(base.value), abs(load[-1]) * height, 1e-8)
        plastic = FY * width * depth**2 / 4 / height
        # First yield at 2/3 of the plastic load. Hardening carries more than the plastic load.
        self.assertTrue(plastic < max(load) < 1.6 * plastic)
        self.assertTrue(-1.6 * plastic < min(load) < -plastic)

    def test_rejected_input(self):
        for values in (
            (0, FY, START, ET),
            (E, -FY, START, ET),
            (E, FY, 0.5 * FY / E, ET),
            (E, FY, START, 0.0),
            (E, FY, START, E),
            (E, FY, math.inf, ET),
            (E, math.nan, START, ET),
        ):
            with self.assertRaises(ValueError):
                fiber.SteelTrilinearKinematic(*values)
        other = fiber.SteelTrilinearKinematic(E, FY, START, 2 * ET)
        with self.assertRaises(ValueError):
            LAW.evaluate(other.initialize(np.array([1])), np.zeros(1))


if __name__ == "__main__":
    unittest.main()
