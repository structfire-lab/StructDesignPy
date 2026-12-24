"""Displacement control of yielding fiber frames. Run with the installed package."""

import unittest

import numpy as np
from structdesignpy import Dof, NodalLoad, Support, fiber
from structdesignpy.solvers.spatial_nonlinear import SpatialEquilibriumError

HEIGHT, SPAN = 3.5, 6.0


def section(y, area, group, laws):
    n = len(y)
    names = tuple(f"f{i:02d}" for i in range(n))
    layout = fiber.FiberLayout3D(
        names,
        np.arange(n),
        np.c_[y, np.zeros(n)],
        np.array(area, dtype=float),
        np.array(group, dtype=np.int64),
    )
    return fiber.AmbientFiberSection(layout, laws)


def steel():
    """H 350 x 350 x 12 x 19 with bilinear steel, all flange fibers yield almost at once."""
    d, b, tw, tf = 0.35, 0.35, 0.012, 0.019
    y = [s * (d / 2 - tf * (k + 0.5) / 3) for s in (-1, 1) for k in range(3)]
    web = d - 2 * tf
    y += [-web / 2 + web * (k + 0.5) / 8 for k in range(8)]
    area = [b * tf / 3] * 6 + [tw * web / 8] * 8
    return section(y, area, [0] * 14, (fiber.SteelBilinearKinematic(205e9, 355e6, 2.05e9),))


def concrete():
    y = [-0.25 + 0.5 * (k + 0.5) / 20 for k in range(20)] + [-0.2, 0.2]
    laws = (
        fiber.ConcreteKentScottPark(-30e6, -0.002, -10e6, -0.012),
        fiber.SteelMenegottoPinto(200e9, 400e6, 0.01),
    )
    return section(y, [0.5 * 0.5 / 20] * 20 + [0.00125] * 2, [0] * 20 + [1] * 2, laws)


def session(shape, gravity):
    xyz = {"a": (0, 0, 0), "b": (0, HEIGHT, 0), "c": (SPAN, HEIGHT, 0), "d": (SPAN, 0, 0)}
    xyz = {k: tuple(map(float, v)) for k, v in xyz.items()}
    members = []
    for name, i, j in (("c1", "a", "b"), ("g", "b", "c"), ("c2", "d", "c")):
        frame = fiber.ForceBasedFiberFrame2D(
            name, xyz[i][:2], xyz[j][:2], shape, 4e5, station_count=5
        )
        members.append(
            fiber.SpatialMember(name, (i, j), fiber.FiberForceBasedAdapter(frame, pdelta=True))
        )
    fixed = [Support(n, q) for n in "ad" for q in (Dof.UX, Dof.UY, Dof.RZ)]
    s = fiber.AmbientSession(
        fiber.SpatialModel(xyz, members, fixed, planar_xy=True),
        [NodalLoad("b", Dof.UY, -gravity), NodalLoad("c", Dof.UY, -0.8 * gravity)],
        run_id="check",
        control_loads=[NodalLoad("b", Dof.UX, 1e5)],
        force_scale_N=1e5,
        length_scale_m=HEIGHT,
    )
    step = s.advance(0.0, parent=None)
    for factor in (0.5, 1.0):
        step = s.advance(factor, parent=step)
    return s, step


def push(s, step, targets, **k):
    factors = []
    for u in targets:
        step = s.advance_displacement("b", Dof.UX, float(u), parent=step, **k)
        factors.append(step.factor)
    return step, np.array(factors)


class FiberPathTests(unittest.TestCase):
    def test_yielding_and_reversal(self):
        s, step = session(steel(), 9e5)
        up = np.arange(1, 13) * 5e-3
        step, first = push(s, step, up)
        self.assertGreater(first.max(), 0)
        step, back = push(s, step, [0.05, 0.03, 0.0, -0.03])
        self.assertTrue(np.all(np.diff(np.r_[first[-1], back]) < 0))
        self.assertLessEqual(step.normalized_residual, 1e-9)

    def test_rejected_target_keeps_the_parent(self):
        s, step = session(steel(), 9e5)
        step, _ = push(s, step, [0.02])
        with self.assertRaises(SpatialEquilibriumError):
            push(s, step, [0.05], max_iterations=1)
        self.assertIs(s.current, step)
        _, retried = push(s, step, [0.05])
        other, start = session(steel(), 9e5)
        _, direct = push(other, start, [0.02, 0.05])
        self.assertEqual(retried[-1], direct[-1])

    def test_softening_frame_stops_with_a_reason(self):
        s, step = session(concrete(), 1.5e6)
        step, factors = push(s, step, np.arange(1, 28) * 2.5e-3)
        self.assertLess(factors[-1], factors.max())
        with self.assertRaisesRegex(SpatialEquilibriumError, "CONTROL_LINE_SEARCH_EXHAUSTED"):
            push(s, step, [0.07])
        self.assertIs(s.current, step)


if __name__ == "__main__":
    unittest.main()
