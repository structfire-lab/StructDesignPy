"""Check extraction under distributed loading, reversal and rejected trial poses."""

from dataclasses import replace

import numpy as np
import pytest

from structdesignpy import Dof, Support, fiber
from structdesignpy.elements.fiber_bowing_load import AffineReferenceForce
from structdesignpy.results.section_deformations import section_deformations


def beam(reverse):
    nodes = {"a": (0.0, 0.0, 0.0), "b": (2.0, 0.0, 0.0)}
    ends = tuple("ba" if reverse else "ab")
    layout = fiber.FiberLayout3D(
        ("a", "b"),
        np.arange(2),
        np.array([[-0.1, 0.0], [0.1, 0.0]]),
        np.full(2, 0.002),
        np.zeros(2, dtype=int),
    )
    section = fiber.AmbientFiberSection(layout, (fiber.LinearElasticMaterial(200e9),))
    el = fiber.ForceBasedFiberFrame2D(
        "m", *(nodes[n][:2] for n in ends), section, 1e5, station_count=5
    )
    zero = AffineReferenceForce((0, 0, 0), (0, 0, 0))
    loading = AffineReferenceForce((0, -1200, 0), (0, -1200, 0))
    binding = fiber.ForceBasedMemberLoad(el, ends, "s", zero, loading)
    member = fiber.SpatialMember(
        "m",
        ends,
        fiber.FiberForceBasedAdapter(el, member_load=binding),
        section_revision="s",
    )
    model = fiber.SpatialModel(
        nodes,
        [member],
        [Support("a", d) for d in (Dof.UX, Dof.UY, Dof.RZ)],
        planar_xy=True,
    )
    return model, fiber.AmbientSession(
        model, (), run_id="plate-review", force_scale_N=2400.0, length_scale_m=2.0
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_distribution(reverse):
    model, s = beam(reverse)
    parent = None
    old = None
    for k, f in enumerate([0.0, 1.0, 0.0, -1.0, 0.0], 1):
        step = s.advance(f, parent=parent)
        if parent is not None:
            with pytest.raises(ValueError):
                fiber.capture_force_based_member(s, parent, "m")
        parent = step
        receipt = fiber.capture_force_based_member(s, step, "m")
        state = s._actual.state
        assert (
            state.material_history.generation
            == step.generation
            == k
            == receipt["generation"]
        )
        row = section_deformations(model, state, "m")
        x = 2 * (1 - row.xi if reverse else row.xi)
        actual = row.curvature_z_per_m
        ref = (
            (-1 if reverse else 1)
            * (-600 * f)
            * (2 - x) ** 2
            / (200e9 * 0.004 * 0.1**2)
        )
        np.testing.assert_allclose(actual, ref, atol=1e-13)
        np.testing.assert_allclose(
            actual, [i["curvature_per_m"] for i in receipt["stations"]], atol=1e-15
        )
        if k == 2:
            old = (state, actual.copy())
    np.testing.assert_array_equal(
        section_deformations(model, old[0], "m").curvature_z_per_m, old[1]
    )


@pytest.mark.parametrize("case", ["initial", "replaced", "trial"])
def test_only_accepted(case):
    m, s = beam(False)
    s.advance(0.0, parent=None)
    state = s._actual.state
    q = np.zeros(len(state.poses) * 6)
    q[7] = 0.01
    fake = {
        "initial": m.initial_state(),
        "replaced": replace(state),
        "trial": m._trial(state, q),
    }[case]
    with pytest.raises(fiber.MaterialLineageError):
        section_deformations(m, fake, "m")
