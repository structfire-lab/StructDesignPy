"""Compute a rigid-floor spectrum for a manufactured elastic frame.
Global X and Y are horizontal, Z is up. Use N, m, kg, rad and seconds.
Small rotations and massless elastic members only. See docs/spectrum.html.
"""

from dataclasses import dataclass

import numpy as np

from structdesignpy import AffineTie, ElasticFrame3D, ElasticSection3D, ReferenceFrame3D
from structdesignpy.constraints.affine import Transformation
from structdesignpy.core import Dof, Support
from structdesignpy.dynamics import SpectrumCurve, response_spectrum
from structdesignpy.elements.linear_extensions import TimoshenkoFrame
from structdesignpy.solvers import LinearMember, LinearStaticModel

AXES = (Dof.UX, Dof.UY, Dof.UZ, Dof.RX, Dof.RY, Dof.RZ)


def _example_ties(dofs, points, floors):
    """Rigid in-plane displacements for this fixed set of horizontal floors only."""
    ties = []
    for origin, *nodes in floors:
        u, v, r = (dofs.index(origin, k) for k in (Dof.UX, Dof.UY, Dof.RZ))
        for node in nodes:
            dx, dy, dz = points[node] - points[origin]
            if dz != 0:
                raise ValueError("example floors must be horizontal")
            ties.extend(
                (
                    AffineTie(
                        dofs.index(node, Dof.UX),
                        ((u, 1.0), (r, -float(dy))) if dy else ((u, 1.0),),
                    ),
                    AffineTie(
                        dofs.index(node, Dof.UY),
                        ((v, 1.0), (r, float(dx))) if dx else ((v, 1.0),),
                    ),
                    AffineTie(dofs.index(node, Dof.RZ), ((r, 1.0),)),
                )
            )
    return tuple(ties)


def geometry(stories, *, asymmetric=False):
    """Return six points per level, four corner posts and seven beam segments."""
    if type(stories) is not int or stories not in (1, 6):
        raise ValueError("one or six stories required")
    points = {}
    members = []
    floors = []

    def key(k, i, j):
        return f"n{k}_{i}_{j}"

    for k in range(stories + 1):
        level = []
        for i in range(3):
            for j in range(2):
                if k == 0 and i == 1:
                    continue
                node = key(k, i, j)
                points[node] = np.array([4.2 * i, 7.2 * j, 4.0 * k])
                if not k:
                    continue
                level.append(node)
                if i != 1:
                    role = "S" if asymmetric and i == j == 0 else "C"
                    members.append((key(k - 1, i, j), node, role))
                if i:
                    members.append((key(k, i - 1, j), node, "G"))
                if j:
                    members.append((key(k, i, 0), node, "G"))
        if k:
            floors.append(level)
    return points, members, floors


def section(role):
    """Supply nominal stiffness parameters for this manufactured example."""
    width, height, j = {
        "G": (0.5, 0.8, 0.020),
        "C": (0.8, 0.8, 0.058),
        "S": (0.6, 0.6, 0.018),
    }[role]
    a = width * height
    return a, 5 * a / 6, 5 * a / 6, j, a * width**2 / 12, a * height**2 / 12


@dataclass
class Fixture:
    stiffness: np.ndarray
    mass: np.ndarray
    recovery: np.ndarray
    nodes: list
    horizontal: np.ndarray


def build(stories=6, *, asymmetric=False, reverse=False, properties=section):
    """Condense massless DOFs and recover all six physical DOFs per floor node."""
    points, edges, floors = geometry(stories, asymmetric=asymmetric)
    members = []
    for index, (i, j, role) in enumerate(edges):
        if reverse:
            i, j = j, i
        v = points[j] - points[i]
        vecxz = np.cross(v, [0, 0, 1]) if role == "G" else [0, 1, 0]
        ref = ReferenceFrame3D.from_endpoints(points[i], points[j], vecxz)
        a, ay, az, jt, iy, iz = properties(role)
        e = 26681058000.0
        bar = ElasticFrame3D(ref, ElasticSection3D(e, e / 2.334, a, iy, iz, jt))
        members.append(LinearMember(str(index), (i, j), TimoshenkoFrame(bar, (ay, az))))
    fixed = [Support(i, d) for i, p in points.items() if p[2] == 0 for d in AXES]
    model = LinearStaticModel(points, members, fixed)
    ties = _example_ties(model.dofs, points, floors)
    t = Transformation(model.dofs, ties).matrix.to_dense()
    k = t.T @ model.stiffness.to_dense() @ t
    nodes = [node for level in floors for node in level]
    rows = t[[model.dofs.index(i, d) for i in nodes for d in AXES]]
    h = (
        rows.reshape(stories, 6, 6, -1)
        .mean(axis=1)[:, [0, 1, 5]]
        .reshape(3 * stories, -1)
    )
    s = np.linalg.solve(k, h.T)
    kc = np.linalg.solve(h @ s, np.eye(len(h)))
    np.testing.assert_allclose(kc, kc.T, rtol=0, atol=1e-12 * np.max(abs(kc)))
    kc = (kc + kc.T) / 2
    b = rows @ s @ kc
    m = np.diag(np.tile([30000.0, 30000.0, 741600.0], stories))
    horizontal = rows.reshape(-1, 6, k.shape[0])[:, :2].reshape(-1, k.shape[0])
    xy = horizontal @ s @ kc
    np.testing.assert_allclose(5000 * xy.T @ xy, m, rtol=0, atol=1e-7)
    return Fixture(kc, m, b, nodes, horizontal @ np.linalg.solve(k, horizontal.T))


def run(fixture, direction, rule="CQC", count=None):
    """Return physical DOFs, signed-difference drift ratios and elastic base shear."""
    if direction not in ("X", "Y"):
        raise ValueError("global X or Y required")
    k = fixture.stiffness
    axis = ("X", "Y").index(direction)
    r = np.tile(np.eye(3)[axis], len(k) // 3)
    drift = np.diff(np.vstack([np.zeros(len(k)), np.eye(len(k))[axis::3]]), axis=0) / 4
    outputs = np.vstack([fixture.recovery, drift, r @ k])
    curve = SpectrumCurve(
        [0.001, 5.0], [1.5, 1.5], "period_s", "PSA", "m/s2", 0.05, "uniform"
    )
    return response_spectrum(
        k,
        fixture.mass,
        r,
        outputs,
        [curve],
        np.full(len(k), 0.05),
        rule=rule,
        retained_count=count,
    )


if __name__ == "__main__":
    frame = build()
    for axis in ("X", "Y"):
        for rule in ("SRSS", "CQC"):
            result = run(frame, axis, rule)
            print(axis, rule, "elastic shear (N)", result.peak[-1])
