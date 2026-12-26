"""Curvatures read from accepted states, docs/section_deformations.md."""

import numpy as np
import pytest

from structdesignpy import fiber
from structdesignpy.assembly import NodalLoad
from structdesignpy.core import Dof, Support
from structdesignpy.elements import ReferenceFrame3D
from structdesignpy.results.section_deformations import section_deformations
from structdesignpy.solvers.spatial_nonlinear import solve_spatial_static

E, LENGTH = 200e9, 2.0
# Four fibers. The second moments of area are the sums of the point areas.
YZ = np.array([(0.1, 0.05), (0.1, -0.05), (-0.1, 0.05), (-0.1, -0.05)])
AREA = 1e-3
INERTIA = {"y": AREA * (YZ[:, 1] ** 2).sum(), "z": AREA * (YZ[:, 0] ** 2).sum()}


def section(law):
    n = len(YZ)
    layout = fiber.FiberLayout3D(
        tuple(f"f{i}" for i in range(n)),
        np.arange(n),
        YZ,
        np.full(n, AREA),
        np.zeros(n, dtype=int),
    )
    return fiber.AmbientFiberSection(layout, (law,))


def cantilever(loads):
    """Two elements along global x, so that local and global axes agree."""
    points = {
        "a": (0.0, 0.0, 0.0),
        "b": (LENGTH / 2, 0.0, 0.0),
        "c": (LENGTH, 0.0, 0.0),
    }
    members = []
    for name, ends in (("m1", "ab"), ("m2", "bc")):
        frame = ReferenceFrame3D.from_endpoints(*(points[n] for n in ends), (0, 0, 1))
        element = fiber.FiberCorotationalElement(
            frame, section(fiber.LinearElasticMaterial(E)), 1e6, 5
        )
        members.append(
            fiber.SpatialMember(name, tuple(ends), element, section_revision="s")
        )
    supports = [
        Support("a", d) for d in (Dof.UX, Dof.UY, Dof.UZ, Dof.RX, Dof.RY, Dof.RZ)
    ]
    model = fiber.SpatialModel(points, members, supports)
    result = solve_spatial_static(
        model,
        loads,
        force_scale_N=1.0,
        length_scale_m=LENGTH,
    )
    return model, result.state


def test_elastic_cantilever_bends_about_both_axes():
    # Small loads: M = P (L - x), curvature M/(E I), about 1e-9 of the length in deflection.
    P, Q, N = 1e-2, 2e-2, 3e-2
    loads = [NodalLoad("c", d, v) for d, v in ((Dof.UX, N), (Dof.UY, P), (Dof.UZ, Q))]
    model, state = cantilever(
        loads,
    )
    for name, start in (("m1", 0.0), ("m2", LENGTH / 2)):
        got = section_deformations(model, state, name)
        arm = LENGTH - start - LENGTH / 2 * got.xi
        largest = max(P, Q) * LENGTH / (E * min(INERTIA.values()))
        assert got.curvature_z_per_m == pytest.approx(
            P * arm / (E * INERTIA["z"]), abs=1e-6 * largest
        )
        assert got.curvature_y_per_m == pytest.approx(
            -Q * arm / (E * INERTIA["y"]), abs=1e-6 * largest
        )
        assert got.axial_strain == pytest.approx(N / (E * 4 * AREA), rel=1e-6)
    assert got.nodes == ("b", "c") and not got.xi.flags.writeable


def test_rejections():
    loads = [NodalLoad("c", Dof.UX, 0.01)]
    model, state = cantilever(loads)
    other, _ = cantilever(loads)
    with pytest.raises(fiber.MaterialLineageError):
        section_deformations(other, state, "m1")
    with pytest.raises(ValueError):
        section_deformations(model, state, "missing")


def test_force_based():
    points = {"a": (0.0, 0.0, 0.0), "b": (LENGTH, 0.0, 0.0)}
    layout = fiber.FiberLayout3D(
        ("bot", "top"),
        np.arange(2),
        np.array([[-0.1, 0.0], [0.1, 0.0]]),
        np.full(2, 2 * AREA),
        np.zeros(2, dtype=int),
    )
    sec = fiber.AmbientFiberSection(layout, (fiber.LinearElasticMaterial(E),))
    el = fiber.ForceBasedFiberFrame2D(
        "e", (0.0, 0.0), (LENGTH, 0.0), sec, 100.0, station_count=5
    )
    member = fiber.SpatialMember(
        "e", ("a", "b"), fiber.FiberForceBasedAdapter(el), section_revision="r"
    )
    model = fiber.SpatialModel(
        points,
        (member,),
        [Support("a", d) for d in (Dof.UX, Dof.UY, Dof.RZ)],
        planar_xy=True,
    )
    state = solve_spatial_static(
        model,
        [NodalLoad("b", Dof.UY, -100.0)],
        force_scale_N=100.0,
        length_scale_m=LENGTH,
    ).state
    got = section_deformations(model, state, "e")
    np.testing.assert_allclose(
        got.curvature_z_per_m,
        -100 * LENGTH * (1 - got.xi) / (E * INERTIA["z"]),
        atol=1e-12,
    )
    assert not got.curvature_y_per_m.any()
