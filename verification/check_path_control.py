"""Standalone elastic checks for the installed displacement and arc-length solvers."""

import unittest
from unittest.mock import patch

import numpy as np
from scipy.sparse import csc_matrix
from structdesignpy.assembly import NodalLoad
from structdesignpy.core import Dof, Support
from structdesignpy.elements import ElasticSection3D, ReferenceFrame3D
from structdesignpy.elements.spatial import CorotationalFrame3D
from structdesignpy.solvers import sparse_equilibrium as sparse
from structdesignpy.solvers import spatial_control as control
from structdesignpy.solvers.spatial_nonlinear import SpatialMember, SpatialModel


def beam(reverse=False):
    nodes = {"i": (0.0, 0.0, 0.0), "j": (3.0, 0.0, 0.0)}
    a, b = ("j", "i") if reverse else ("i", "j")
    axis = ReferenceFrame3D.from_endpoints(nodes[a], nodes[b], (0, 0, 1))
    sec = ElasticSection3D(200e9, 80e9, 0.003, 1e-5, 2e-5, 1e-6)
    e = SpatialMember("beam", (a, b), CorotationalFrame3D(axis, sec))
    return SpatialModel(
        nodes,
        [e],
        [Support("i", q) for q in (Dof.UX, Dof.UY, Dof.UZ, Dof.RX, Dof.RY, Dof.RZ)],
    )


loads = (NodalLoad("j", Dof.UY, -1000.0),)
scales = {"force_scale_N": 1000.0, "length_scale_m": 3.0}


def run(model, targets, limit=30):
    return control.solve_spatial_displacement_path(
        model, loads, "j", Dof.UY, targets, max_iterations=limit, **scales
    )


class PathTests(unittest.TestCase):
    def test_bending_and_reversal(self):
        paths = [run(beam(r), (-0.03, -0.06, -0.03, 0.0)) for r in (False, True)]
        for p in paths:
            self.assertEqual(p.status, "TARGETS_REACHED", p.failure)
            self.assertEqual(len(p.accepted), 5)
            self.assertLess(abs(p.accepted[-1].load_factor), 1e-8)
            self.assertAlmostEqual(
                p.accepted[1].load_factor, p.accepted[3].load_factor, delta=1e-8
            )
            for q in p.accepted:
                self.assertLessEqual(q.equilibrium_error, 1e-9)
                self.assertLessEqual(abs(q.control_error), 1e-10)
        np.testing.assert_allclose(
            *[[q.load_factor for q in p.accepted] for p in paths], rtol=1e-8, atol=1e-8
        )

    def test_failed_target_and_replay(self):
        model = beam()
        failed = run(model, (-0.06,), limit=1)
        self.assertEqual(failed.status, "TARGET_FAILED")
        self.assertEqual(len(failed.accepted), 1)
        self.assertEqual(failed.accepted[0].load_factor, 0.0)
        retry = run(model, (-0.06,))
        self.assertEqual(retry.status, "TARGETS_REACHED", retry.failure)
        self.assertEqual(
            retry.accepted[-1].load_factor,
            run(beam(), (-0.06,)).accepted[-1].load_factor,
        )

    def test_arc(self):
        p = control.solve_spatial_arc_length_path(beam(), loads, [0.04] * 3, **scales)
        self.assertEqual(p.status, "TARGETS_REACHED", p.failure)
        self.assertEqual(len(p.accepted), 4)
        self.assertGreater(p.accepted[-1].load_factor, 0.0)

    def test_pivot_rejection(self):
        with self.assertRaises(sparse.UnresolvedStiffnessError):
            control._solve_correction(
                csc_matrix([[0.0, 0.0], [1.0, 0.0]]),
                np.array([0.3, 0.0]),
                np.array([1.0, 0.0]),
            )

    def test_residual_rejection_has_its_own_type(self):
        self.assertTrue(issubclass(sparse.ResidualCheckError, ArithmeticError))
        self.assertFalse(issubclass(sparse.UnresolvedStiffnessError, sparse.ResidualCheckError))
        eye = csc_matrix(np.eye(2))
        with self.assertRaises(sparse.ResidualCheckError):
            sparse._guarded_solution(eye, np.ones(2), np.ones(2), np.array([1.0, 1.1]), 1e-14)

    def test_nonfinite_values_are_no_residual_rejection(self):
        eye = csc_matrix(np.eye(2))
        cases = (
            (np.ones(2), np.array([1.0, np.nan])),
            (np.ones(2), np.array([np.inf, 1.0])),
            (np.array([1e308, 1.0]), np.array([1e308, 1.0])),
        )
        for rhs, solution in cases:
            with np.errstate(all="ignore"), self.assertRaises(ArithmeticError) as caught:
                sparse._guarded_solution(eye, rhs, np.ones(2), solution, 1e-14)
            self.assertNotIsInstance(caught.exception, sparse.ResidualCheckError)

    def test_other_arithmetic_errors_propagate(self):
        a = csc_matrix([[2.0, -1.0], [1.0, 0.0]])
        with (
            patch.object(
                control, "solve_reduced", side_effect=ArithmeticError("other failure")
            ),
            self.assertRaisesRegex(ArithmeticError, "other failure"),
        ):
            control._solve_correction(a, np.array([0.3, 0.0]), np.array([1.0, 0.0]))

    def test_single_row_only(self):
        factorize = sparse._factor_equilibrated

        def perturb(a, b):
            matrix, rhs, scales, lu, floor = factorize(a, b)

            class Perturbed:
                def solve(self, load):
                    x = lu.solve(load)
                    x[x == 0] = 1.0e-6
                    return x

            return matrix, rhs, scales, Perturbed(), floor

        a = csc_matrix([[2.0, -1.0], [1.0, 0.0]])
        b = np.array([0.3, 0.0])
        with (
            patch.object(sparse, "_factor_equilibrated", perturb),
            patch.object(control, "_factor_equilibrated", perturb),
        ):
            with self.assertRaisesRegex(ArithmeticError, "residual"):
                sparse.solve_reduced(control._csr(a), b)
            x = control._solve_correction(a, b, np.array([1.0, 0.0]))
            np.testing.assert_array_equal(x, [0.0, -0.3])
            with self.assertRaisesRegex(ArithmeticError, "residual"):
                control._solve_correction(a, b, np.array([1.0, 1.0]))


if __name__ == "__main__":
    unittest.main()
