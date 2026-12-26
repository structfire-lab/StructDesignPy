"""Run with python -I examples/ambient.py after installing the matching package."""

import math

import numpy as np

from structdesignpy import fiber
from structdesignpy.sections.shapes import h_shape
from structdesignpy.verification import cantilever


def main():
    shape = h_shape(0.4, 0.2, 0.008, 0.013).exact["steel"]
    area = 2 * 0.2 * 0.013 + 0.008 * (0.4 - 2 * 0.013)
    assert math.isclose(shape.area_m2, area, rel_tol=1e-12)
    print(f"Steel area = {shape.area_m2 * 1e6:.1f} mm²")

    # A single material point, separate from the elastic beam below.
    E, fy = 205e9, 235e6
    steel = fiber.SteelTrilinearKinematic(E, fy, 10 * fy / E, 0.02 * E)
    state = steel.initialize(np.array([0]))
    stresses = []
    for strain in (0.0, 2 * fy / E, fy / E, -fy / E):
        trial = steel.evaluate(state, np.array([strain]))
        stresses.append(float(trial.stress_Pa[0]) / 1e6)
        state = trial.trial
    np.testing.assert_allclose(stresses, [0, 235, 0, -235], atol=1e-10)
    print("Stress (MPa) =", ", ".join(f"{x:.2f}" for x in stresses))

    beam = cantilever()
    assert math.isclose(beam["tip_UY_m"], beam["theory_tip_UY_m"], rel_tol=1e-10)
    assert math.isclose(beam["base_UY_N"], 2400, rel_tol=1e-10)
    assert math.isclose(beam["base_RZ_Nm"], 6400, rel_tol=1e-10)
    print(f"Cantilever tip UY = {beam['tip_UY_m'] * 1000:.6f} mm")


if __name__ == "__main__":
    main()
