"""Manufactured elastic cantilever with a true triangular member load in SI units."""

from math import isclose

import numpy as np

from structdesignpy import Dof, Support, fiber


def cantilever():
    length_m, young_Pa, area_m2, offset_m, tip_load_N_per_m = 4.0, 200e9, 0.01, 0.15, 1200.0
    inertia_m4 = area_m2 * offset_m**2
    section = fiber.AmbientFiberSection(
        fiber.FiberLayout3D(
            ("lower", "upper"),
            np.arange(2, dtype=np.int64),
            np.array([[-offset_m, 0.0], [offset_m, 0.0]]),
            np.full(2, area_m2 / 2),
            np.zeros(2, dtype=np.int64),
        ),
        (fiber.LinearElasticMaterial(young_Pa),),
    )
    nodes = {"base": (0.0, 0.0, 0.0), "tip": (length_m, 0.0, 0.0)}
    ends, revision = ("base", "tip"), "two-elastic-fibers"
    element = fiber.ForceBasedFiberFrame2D(
        "span",
        nodes["base"][:2],
        nodes["tip"][:2],
        section,
        tip_load_N_per_m * length_m,
        station_count=4,
    )
    zero = fiber.AffineReferenceForce((0, 0, 0), (0, 0, 0))
    triangular = fiber.AffineReferenceForce((0, 0, 0), (0, -tip_load_N_per_m, 0))
    member_load = fiber.ForceBasedMemberLoad(element, ends, revision, zero, triangular)
    member = fiber.SpatialMember(
        "span",
        ends,
        fiber.FiberForceBasedAdapter(element, member_load=member_load),
        section_revision=revision,
    )
    model = fiber.SpatialModel(
        nodes,
        (member,),
        [Support("base", dof) for dof in (Dof.UX, Dof.UY, Dof.RZ)],
        planar_xy=True,
    )
    session = fiber.AmbientSession(
        model,
        (),
        run_id="elastic-triangular-cantilever",
        force_scale_N=tip_load_N_per_m * length_m,
        length_scale_m=length_m,
    )
    unloaded = session.advance(0.0, parent=None)
    loaded = session.advance(1.0, parent=unloaded)
    response = fiber.capture(session, loaded)
    member_output = fiber.capture_force_based_member(session, loaded, "span", cuts=(0, 0.5, 1))
    reactions = {r.dof: r.value for r in response.reactions if r.node == "base"}
    uy_m = response.nodes["tip"].displacement_m[1]
    expected_m = -11 * tip_load_N_per_m * length_m**4 / (120 * young_Pa * inertia_m4)
    assert isclose(uy_m, expected_m, rel_tol=1e-10)
    assert isclose(reactions["UY"], tip_load_N_per_m * length_m / 2, rel_tol=1e-10)
    assert isclose(reactions["RZ"], tip_load_N_per_m * length_m**2 / 3, rel_tol=1e-10)
    assert member_output["end_action_basis"] == "NET"
    return dict(
        generation=loaded.generation,
        tip_UY_m=uy_m,
        theory_tip_UY_m=expected_m,
        base_UY_N=reactions["UY"],
        base_RZ_Nm=reactions["RZ"],
        cuts=member_output["cuts"],
    )
