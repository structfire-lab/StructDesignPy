"""Second check of the arc-length direction. Run with the installed package."""

import unittest
from itertools import pairwise
from unittest.mock import patch

import numpy as np
from scipy.sparse import csc_matrix
from structdesignpy.assembly import CSRMatrix, NodalLoad
from structdesignpy.core import Dof, Support
from structdesignpy.elements import ElasticSection3D, ReferenceFrame3D
from structdesignpy.elements.spatial import CorotationalFrame3D
from structdesignpy.solvers import sparse_equilibrium as sparse
from structdesignpy.solvers import spatial_control as control
from structdesignpy.solvers.spatial_nonlinear import SpatialMember, SpatialModel


def csr(a):
    i, j = np.nonzero(a)
    return CSRMatrix.from_coo(i, j, a[i, j], a.shape)


class Factor:
    """Factors whose first solution is replaced by a given one."""

    def __init__(self, factor, first):
        self.factor, self.first, self.calls = factor, first, 0

    def solve(self, load):
        self.calls += 1
        return self.first.copy() if self.calls == 1 else self.factor.solve(load)


def solve(function, a, b, first):
    """Call a solver with a prescribed first solution. Return the result and the solves used."""
    factorize = sparse._factor_equilibrated
    made = []

    def prescribed(matrix, rhs):
        scaled, scaled_rhs, col_max, factor, floor = factorize(matrix, rhs)
        made.append(Factor(factor, first))
        return scaled, scaled_rhs, col_max, made[-1], floor

    with (
        patch.object(sparse, "_factor_equilibrated", prescribed),
        patch.object(control, "_factor_equilibrated", prescribed),
        np.errstate(all="ignore"),
    ):
        try:
            result = function(csr(a), np.asarray(b, float))
        except ArithmeticError as exc:
            result = exc
    return result, made[-1].calls if made else 0


def lee_frame(cells=5, *, reverse=False):
    """Two hinged legs of 1.2 m, load at one fifth of the beam."""
    length, first = 1.2, cells // 5
    line = [(0.0, length * i / cells, 0.0) for i in range(cells + 1)]
    line += [(length * i / cells, length, 0.0) for i in range(1, cells + 1)]
    order = range(len(line))
    names = [f"n{len(line) - i if reverse else i:02d}" for i in order]
    nodes = dict(zip(names, line, strict=True))
    young, b, d = 720 * 9806.65 / 1e-4, 0.03, 0.02
    section = ElasticSection3D(young, young / 2.6, b * d, b**3 * d / 12, b * d**3 / 12, 1e-8)
    members = []
    for i, (p, q) in enumerate(pairwise(names)):
        axis = ReferenceFrame3D.from_endpoints(nodes[p], nodes[q], (0, 0, 1))
        members.append(SpatialMember(f"e{i:02d}", (p, q), CorotationalFrame3D(axis, section)))
    supports = [Support(n, q) for n in (names[0], names[-1]) for q in (Dof.UX, Dof.UY)]
    supports += [Support(n, Dof.UZ) for n in names]
    return SpatialModel(nodes, members, supports), names[cells + first]


def lee_path(steps=130, *, reverse=False, load=1.0):
    model, node = lee_frame(reverse=reverse)
    return control.solve_spatial_arc_length_path(
        model,
        (NodalLoad(node, Dof.UY, -9806.65 * load),),
        [0.06] * steps,
        force_scale_N=9806.65,
        length_scale_m=1.2,
        load_weight=0.05 * load,
    )


class ArcDirectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = lee_path()

    def test_finite_row_excess_uses_one_more_solve(self):
        a = np.array([[1.0, 0.5, 0, 0], [0.5, 1.0, 0, 0], [0, 0, 1.0, 0.5], [0, 0, 0.5, 1.0]])
        b = np.array([0, 0, 1.5, 1.5])
        for k in range(4):
            y = np.array([0, 0, 1.0, 1.0])
            y[k] += 0.9e-8
            got, solves = solve(control._solve_predictor, a, b, y)
            np.testing.assert_array_equal(got, y)
            self.assertEqual(solves, 2)
            y[k] += 0.2e-8
            got, solves = solve(control._solve_predictor, a, b, y)
            self.assertIsInstance(got, sparse.ResidualCheckError)

    def test_a_small_residual_can_hide_a_large_error(self):
        a = np.array([[1.0, 1.0], [1.0, 1.0 + 1e-4]])
        b = a @ np.ones(2)
        b[1] += 1e-9
        got, _ = solve(control._solve_predictor, a, b, np.ones(2))
        self.assertIsInstance(got, sparse.ResidualCheckError)

    def test_general_solutions_and_corrections_stay_strict(self):
        """A lost small component is refused wherever the solution itself can be a result."""
        a, b, lost = np.eye(2), np.array([1.0, 1e-9]), np.array([1.0, 0.0])
        got, solves = solve(sparse.solve_reduced, a, b, lost)
        self.assertIsInstance(got, sparse.ResidualCheckError)
        self.assertEqual(solves, 1)

        def correction(matrix, rhs):
            return control._solve_correction(csc_matrix(a), rhs, np.array([1.0, 1.0]))

        got, solves = solve(correction, a, b, lost)
        self.assertIsInstance(got, sparse.ResidualCheckError)
        self.assertEqual(solves, 1)
        # The arc direction only starts a corrector, so the same loss is allowed there.
        got, solves = solve(control._solve_predictor, a, b, lost)
        np.testing.assert_array_equal(got, lost)
        self.assertEqual(solves, 2)

    def test_nonfinite_and_singular_systems_never_reach_the_second_check(self):
        eye = np.eye(2)
        cases = (
            (eye, [1e308, 1.0], np.array([1e308, 1.0])),  # overflow of the row scale
            (eye, [1.0, 1.0], np.array([1.0, np.nan])),
            (eye, [1.0, 1.0], np.array([np.inf, 1.0])),
        )
        for a, b, y in cases:
            for function in (sparse.solve_reduced, control._solve_predictor):
                got, solves = solve(function, a, b, y)
                self.assertIsInstance(got, ArithmeticError)
                self.assertNotIsInstance(got, sparse.ResidualCheckError)
                self.assertEqual(solves, 1)
        for a in (np.ones((2, 2)), np.array([[1.0, 1.0], [1.0, 1.0 + 1e-15]])):
            got, solves = solve(control._solve_predictor, a, [1.0, 1.0], np.ones(2))
            self.assertIsInstance(got, sparse.UnresolvedStiffnessError)
            self.assertEqual(solves, 0)

    def test_path_beyond_the_limit_points(self):
        path = self.path
        self.assertEqual(path.status, "TARGETS_REACHED", path.failure)
        self.assertEqual(len(path.accepted), 131)
        for point in path.accepted:
            self.assertLessEqual(point.equilibrium_error, 1e-9)
            self.assertLessEqual(abs(point.control_error), 1e-10)

    def test_direction_error_does_not_reach_accepted_points(self):
        """Every scaled entry is moved by the full limit, small ones included."""
        predictor = control._solve_predictor
        rng = np.random.default_rng(1)

        def moved(tangent, rhs):
            col_max = sparse._factor_equilibrated(tangent, rhs)[2]
            y = predictor(tangent, rhs) * col_max
            sign = rng.choice([-1.0, 1.0], len(y))
            return (y + sign * control._DIRECTION_ERROR * abs(y).max()) / col_max

        with patch.object(control, "_solve_predictor", moved):
            other = lee_path(20)
        self.assertEqual(len(other.accepted), 21)
        for p, q in zip(self.path.accepted, other.accepted, strict=False):
            self.assertAlmostEqual(p.load_factor, q.load_factor, delta=1e-7)
            for x, y in zip(p.state.poses, q.state.poses, strict=True):
                np.testing.assert_allclose(x.displacement_m, y.displacement_m, atol=1e-7)

    def test_a_refused_direction_keeps_the_accepted_points(self):
        predictor = control._solve_predictor
        calls = []

        def refuse(tangent, rhs):
            calls.append(None)
            if len(calls) == 5:
                raise sparse.ResidualCheckError("sparse solve failed the scaled residual check")
            return predictor(tangent, rhs)

        with patch.object(control, "_solve_predictor", refuse):
            stopped = lee_path(6)
        self.assertEqual(stopped.status, "TARGET_FAILED")
        self.assertEqual(len(stopped.accepted), 5)
        for p, q in zip(self.path.accepted, stopped.accepted, strict=False):
            self.assertEqual(p.load_factor, q.load_factor)
            for x, y in zip(p.state.poses, q.state.poses, strict=True):
                self.assertEqual(tuple(x.displacement_m), tuple(y.displacement_m))


if __name__ == "__main__":
    unittest.main()
