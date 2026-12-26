"""Uniform tip shear on a clamped strip, in two spatial orientations."""

import numpy as np
import pytest

import structdesignpy as sd
from structdesignpy.assembly import NodalLoad
from structdesignpy.elements import FlatShellQ4

L, WIDTH, T, E, P = 2.0, 0.5, 0.08, 200e9, 10000.0
REFERENCE = -P * (
    L**3 / (3 * E * (WIDTH * T**3 / 12)) + L / ((5 / 6) * (E / 2) * WIDTH * T)
)


def solve(n, vertical):
    nodes, members, bc, loads = {}, [], [], []
    normal, axis = (sd.Dof.UY, sd.Dof.RZ) if vertical else (sd.Dof.UZ, sd.Dof.RY)
    direction = 1 if vertical else -1
    for i in range(n + 1):
        for j in range(3):
            k = f"{i}/{j}"
            x, y = i * L / n, j * WIDTH / 2
            nodes[k] = (x, 0.0, y) if vertical else (x, y, 0.0)
            bc.extend(
                sd.Support(k, d) for d in sd.Dof if not i or d not in (normal, axis)
            )
            if i == n:
                loads.append(
                    NodalLoad(k, normal, direction * P * (0.5 if j == 1 else 0.25))
                )
            if i and j:
                ids = (f"{i - 1}/{j - 1}", f"{i}/{j - 1}", k, f"{i - 1}/{j}")
                members.append(
                    sd.LinearMember(
                        k, ids, FlatShellQ4([nodes[h] for h in ids], E, 0.0, T)
                    )
                )
    model = sd.LinearStaticModel(nodes, members, bc)
    eq = sd.LinearAnalysis(model).solve_static(loads).equilibrium
    idx = model.dofs.index
    tip = -direction * np.array(
        [eq.displacement_glb[idx(f"{n}/{j}", normal)] for j in range(3)]
    )
    force = sum(eq.reaction_glb[idx(f"0/{j}", normal)] for j in range(3))
    moment = sum(eq.reaction_glb[idx(f"0/{j}", axis)] for j in range(3))
    np.testing.assert_allclose(
        [force, moment], [-direction * P, -P * L], rtol=1e-8, atol=1.0e-6
    )
    np.testing.assert_allclose(tip, tip.mean(), rtol=1.0e-8)
    return float(tip.mean())


@pytest.mark.parametrize("vertical", [False, True])
def test_strip(vertical):
    errors = []
    for n in (4, 8, 16, 32):
        result = solve(n, vertical)
        error = result / REFERENCE - 1.0
        print(vertical, n, 1000 * result, 1000 * REFERENCE, 100 * error)
        errors.append(abs(error))
    assert errors[0] > errors[1] > errors[2] > errors[3]
    assert errors[-1] < 0.01
