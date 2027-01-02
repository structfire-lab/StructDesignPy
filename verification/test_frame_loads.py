"""Closed-form end reactions for a uniform load, in SI units."""

import numpy as np
import pytest

import structdesignpy as sd
from structdesignpy.sections import box_properties, rectangle_properties

L = 4.5
E = 200e9
I = 8e-5
FRAME = sd.ElasticFrame3D(
    sd.ReferenceFrame3D.from_endpoints((0, 0, 0), (L, 0, 0), (0, 0, 1)),
    sd.ElasticSection3D(E, 80e9, 0.01, I, 2 * I, 3e-5),
)
PLANE = sd.ElasticFrame2D((0, 0), (L, 0), E, 0.01, I)


def analysis(element, load, hinge_i=False, hinge_j=False, free=(sd.Dof.UX,)):
    member = sd.LinearMember(
        "AB", ("A", "B"), element, load, hinge_i=hinge_i, hinge_j=hinge_j
    )
    supports = [
        sd.Support(node, dof)
        for node in member.nodes
        for dof in element.node_dofs
        if node == "A" or dof not in free
    ]
    return sd.LinearAnalysis(sd.LinearStaticModel(member.nodes, [member], supports))


@pytest.mark.parametrize("at_i,at_j", [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("element", [PLANE, FRAME])
def test_released_moments_and_end_shears(at_i, at_j, element):
    planar = element is PLANE
    qy, qz = -2400.0, 310.0
    load = (
        element.uniform_load_local(0.0, qy)
        if planar
        else element.uniform_load_local(0.0, qy, qz)
    )
    case = analysis(element, load, at_i, at_j)
    ends = case.solve_static().element_end_actions["AB"].reshape(2, -1)
    for i, released in enumerate((at_i, at_j)):
        fraction = 0.5 if at_i and at_j else (3 / 8 if released else 5 / 8)
        factor = 0.0 if released else (2 * i - 1) * L**2 / 8
        assert ends[i, 1] == pytest.approx(-qy * L * fraction)
        assert ends[i, -1] == pytest.approx(qy * factor)
        if not planar:
            assert ends[i, 2] == pytest.approx(-qz * L * fraction)
            assert ends[i, 4] == pytest.approx(-qz * factor)
    with pytest.raises(ValueError, match="static"):
        case.solve_modes({})


def test_cantilever_under_three_local_loads():
    load = FRAME.uniform_load_local(500.0, 800.0, -1100.0)
    case = analysis(FRAME, load, free=FRAME.node_dofs)
    solution = case.solve_static()
    u = solution.equilibrium.displacement_glb
    for axis, expected in [
        (sd.Dof.UX, 500 * L**2 / (2 * E * 0.01)),
        (sd.Dof.UY, 800 * L**4 / (8 * E * 2 * I)),
        (sd.Dof.UZ, -1100 * L**4 / (8 * E * I)),
    ]:
        assert u[case.model.dofs.index("B", axis)] == pytest.approx(expected, rel=1e-10)
    np.testing.assert_allclose(solution.element_end_actions["AB"][6:], 0.0, atol=1e-9)


def test_released_rotation_does_not_disconnect_joint_or_torsion():
    case = analysis(FRAME, None, hinge_j=True, free=(sd.Dof.UY, sd.Dof.RX))
    result = case.solve_static(
        [sd.NodalLoad("B", sd.Dof.UY, 1000.0), sd.NodalLoad("B", sd.Dof.RX, 75.0)]
    )
    u = result.equilibrium.displacement_glb
    assert u[case.model.dofs.index("B", sd.Dof.UY)] == pytest.approx(
        1000 * L**3 / (3 * E * 2 * I)
    )
    assert result.element_end_actions["AB"][9] == pytest.approx(75.0)


def test_release_guards():
    with pytest.raises(TypeError):
        analysis(PLANE, None, hinge_j="no")
    with pytest.raises(ValueError):
        analysis(sd.ElasticTruss3D([[0, 0, 0], [L, 0, 0]], E, 0.01), None, hinge_i=True)
    with pytest.raises(ValueError):
        FRAME.uniform_load_local(1.0, 0.0, np.inf)


def test_properties():
    outer = rectangle_properties(0.4, 0.2)
    assert outer.area_m2 == pytest.approx(0.08)
    assert outer.Iz_m4 == pytest.approx(0.2 * 0.4**3 / 12)
    assert outer.Iy_m4 == pytest.approx(0.4 * 0.2**3 / 12)
    inner = rectangle_properties(0.36, 0.16)
    box = box_properties(0.4, 0.2, 0.02)
    assert box.Sz_m3 == box.Sy_m3 == 0.0
    for key in ("area_m2", "Iz_m4", "Iy_m4"):
        assert getattr(box, key) == pytest.approx(
            getattr(outer, key) - getattr(inner, key)
        )
    for t in (0.0, -0.01, 0.1, np.inf):
        with pytest.raises(ValueError):
            box_properties(0.4, 0.2, t)
