"""Rows that hold rounding only. Run with the installed package."""

import itertools
import unittest

import numpy as np
from structdesignpy.assembly import CSRMatrix, NodalLoad
from structdesignpy.core import Dof, Support
from structdesignpy.elements import ElasticFrame3D, ElasticSection3D, ReferenceFrame3D
from structdesignpy.elements.frame2d import ElasticFrame2D
from structdesignpy.elements.spatial import CorotationalFrame3D
from structdesignpy.solvers import LinearMember, LinearStaticModel, solve_linear_static
from structdesignpy.solvers import sparse_equilibrium as sparse
from structdesignpy.solvers.spatial_load_path import solve_spatial_load_path
from structdesignpy.solvers.spatial_nonlinear import SpatialMember, SpatialModel

E, AREA, INERTIA, BAY, STOREY, LOAD = 210e9, 0.02, 8e-5, 6.0, 4.0, 100e3
SIX = (Dof.UX, Dof.UY, Dof.UZ, Dof.RX, Dof.RY, Dof.RZ)


def plane_frame(bays, floors, *, reverse=False, load=1.0):
    """Beams at every floor and equal loads on all columns. No joint sways or rotates."""
    points = list(itertools.product(range(bays + 1), range(floors + 1)))
    number = {p: len(points) - i if reverse else i for i, p in enumerate(points)}
    name = {p: f"n{number[p]:03d}" for p in points}
    lines = [((i, k), (i, k + 1)) for i in range(bays + 1) for k in range(floors)]
    lines += [((i, k), (i + 1, k)) for i in range(bays) for k in range(1, floors + 1)]
    if reverse:
        lines = lines[::-1]
    xy = {p: (p[0] * BAY, p[1] * STOREY) for p in points}
    members = [
        LinearMember(
            f"m{i:03d}", (name[p], name[q]), ElasticFrame2D(xy[p], xy[q], E, AREA, INERTIA)
        )
        for i, (p, q) in enumerate(lines)
    ]
    supports = [Support(name[p], d) for p in points if p[1] == 0 for d in SIX[:2] + SIX[5:]]
    model = LinearStaticModel(sorted(name.values()), members, supports)
    return model, [NodalLoad(name[p], Dof.UY, -LOAD * load) for p in points if p[1]], name


def box(member, element):
    """Four equal columns joined by four beams at the top, equal loads."""
    corners = [(0, 0), (BAY, 0), (BAY, BAY), (0, BAY)]
    nodes = {
        f"{t}{i}": (*c, z) for i, c in enumerate(corners) for t, z in (("b", 0.0), ("t", STOREY))
    }
    lines = [(f"b{i}", f"t{i}") for i in range(4)]
    lines += [(f"t{i}", f"t{(i + 1) % 4}") for i in range(4)]
    section = ElasticSection3D(E, E / 2.6, AREA, 3e-5, INERTIA, 1e-6)
    members = [
        member(
            p + q, (p, q), element(ReferenceFrame3D.from_endpoints(nodes[p], nodes[q]), section)
        )
        for p, q in lines
    ]
    supports = [Support(f"b{i}", d) for i, d in itertools.product(range(4), SIX)]
    return nodes, members, supports, [NodalLoad(f"t{i}", Dof.UZ, -LOAD) for i in range(4)]


def accepted(a, b, y):
    i, j = np.nonzero(a)
    tangent = CSRMatrix.from_coo(i, j, a[i, j], a.shape)
    scaled, rhs, col_max, _, floor = sparse._factor_equilibrated(tangent, np.asarray(b, float))
    try:
        sparse._guarded_solution(scaled, rhs, col_max, np.asarray(y, float), floor)
    except sparse.ResidualCheckError:
        return False
    return True


class RoundingRowTests(unittest.TestCase):
    def test_plane_frames_only_shorten(self):
        shapes = ((1, 1), (1, 6), (2, 3), (4, 10))
        for shape, reverse, load in itertools.product(shapes, (False, True), (1e-3, 1.0, 1e3)):
            with self.subTest(shape=shape, reverse=reverse, load=load):
                model, loads, name = plane_frame(*shape, reverse=reverse, load=load)
                got = solve_linear_static(model, loads).equilibrium
                want, reaction = np.zeros((2, model.dofs.n_total))
                for (_, k), n in name.items():
                    drop = sum(shape[1] - j for j in range(k))
                    row = model.dofs.index(n, Dof.UY)
                    want[row] = -LOAD * load * STOREY / (E * AREA) * drop
                    reaction[row] = LOAD * load * shape[1] * (k == 0)
                u, r = got.displacement_glb, got.reaction_glb
                np.testing.assert_allclose(u, want, atol=1e-12 * abs(want).max(), rtol=0)
                held = [
                    model.dofs.index(n, d)
                    for (_, k), n in name.items()
                    if k == 0
                    for d in SIX[:2] + SIX[5:]
                ]
                np.testing.assert_allclose(
                    r[held], reaction[held], atol=1e-11 * reaction.max(), rtol=0
                )

    def test_space_frame_in_static_and_load_path_analysis(self):
        drop = LOAD * STOREY / (E * AREA)
        nodes, members, supports, loads = box(LinearMember, ElasticFrame3D)
        model = LinearStaticModel(list(nodes), members, supports)
        got = solve_linear_static(model, loads).equilibrium.displacement_glb
        want = np.zeros(model.dofs.n_total)
        want[[model.dofs.index(f"t{i}", Dof.UZ) for i in range(4)]] = -drop
        np.testing.assert_allclose(got, want, atol=1e-12 * drop, rtol=0)

        nodes, members, supports, loads = box(SpatialMember, CorotationalFrame3D)
        path = solve_spatial_load_path(
            SpatialModel(nodes, members, supports),
            loads,
            (0.5, 1.0),
            force_scale_N=LOAD,
            length_scale_m=BAY,
        )
        self.assertEqual(path.status, "TARGETS_REACHED")
        poses = path.accepted[-1].equilibrium.state.poses
        top = [p.displacement_m for n, p in zip(sorted(nodes), poses, strict=True) if n[0] == "t"]
        np.testing.assert_allclose(top, np.tile([0, 0, -drop], (4, 1)), atol=1e-13, rtol=0)

    def test_small_values_above_the_threshold_keep_the_first_limit(self):
        # The threshold for two equations is 1000 * 2 * 2.2e-16 = 4.4e-13 of the largest value.
        for size in (1.0, 1e-3, 1e-9, 1e-12):
            self.assertTrue(accepted(np.eye(2), [1.0, size], [1.0, size]))
            self.assertFalse(accepted(np.eye(2), [1.0, size], [1.0, 0.0]))
            self.assertFalse(accepted(np.eye(2), [1.0, size], [1.0, size * (1 + 1e-12)]))
        # Below it a value is not told apart from zero, if it is also below 64 n eps.
        self.assertFalse(accepted(np.eye(2), [1.0, 2e-13], [1.0, 0.0]))
        self.assertTrue(accepted(np.eye(2), [1.0, 1e-14], [1.0, 0.0]))

    def test_nonfinite_replacement_scale_is_not_an_acceptable_residual(self):
        a = np.eye(4)
        a[1, 2:] = 1.0
        b = np.array([1.0, 3.75e-13, 0.0, 0.0])
        y = np.array([1.0, 0.0, 0.0, 0.0])
        self.assertFalse(accepted(a, b, y))
        with self.assertRaisesRegex(ArithmeticError, "nonfinite sparse replacement row scale"):
            accepted(a, b * 8e307, y * 8e307)

    def test_nonfinite_reference_is_not_a_rounding_row(self):
        a = np.eye(3)
        b = np.array([0.0, 9e307, 1.0])
        y = np.array([1e308, 0.0, 0.0])
        with self.assertRaisesRegex(ArithmeticError, "nonfinite sparse row reference"):
            accepted(a, b, y)

    def test_an_ordinary_row_does_not_borrow_the_scale(self):
        a = np.array([[2.0, -1.0, 0.0], [-1.0, 2.0, 0.0], [0.0, 0.0, 1.0]])
        b = np.array([0.0, 3e-6, 1.0])
        self.assertTrue(accepted(a, b, np.linalg.solve(a, b)))
        self.assertFalse(accepted(a, b, np.linalg.solve(a, b) + [1e-17, 0, 0]))


if __name__ == "__main__":
    unittest.main()
