"""Independent checks on a six-DOF shell sharing an edge with a frame."""

import numpy as np
import pytest

import structdesignpy as sd
from structdesignpy.elements import (
    ElasticFrame3D,
    ElasticSection3D,
    FlatShellQ4,
    ReferenceFrame3D,
)
from structdesignpy.mass import BoundMass
from structdesignpy.results.shell import shell_response

X = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
E, NU, T = 200e9, 0.25, 0.08


def test_mixed_topology():
    shell = FlatShellQ4(X, E, NU, T)
    frame = ElasticFrame3D(
        ReferenceFrame3D.from_endpoints(*X[:2]),
        ElasticSection3D(E, 80e9, 0.01, 2e-5, 3e-5, 1e-5),
    )
    a = sd.LinearMember("p", tuple("abcd"), shell, shell.pressure_load_local(-500.0))
    b = sd.LinearMember("b", ("a", "b"), frame)
    # Compare against explicit scattering, without relying on group order.
    model = sd.LinearStaticModel(tuple("abcd"), (b, a))
    idx = [model.dofs.index(n, d) for n in "abcd" for d in shell.node_dofs]
    K = shell.linear_operators().stiffness_global.copy()
    K[:12, :12] += frame.linear_operators().stiffness_global
    np.testing.assert_allclose(model.stiffness.to_dense()[np.ix_(idx, idx)], K)
    forces = model.member_force_glb[idx].reshape(4, 6)
    np.testing.assert_allclose(forces[:, 2], -250.0)
    np.testing.assert_allclose(
        np.cross(X, forces[:, :3]).sum(axis=0), [-500.0, 1000.0, 0.0]
    )
    for options in ({"massless": True}, {"density_kg_m3": 7850, "lumped": True}):
        with pytest.raises(ValueError, match="static"):
            BoundMass(model, "p", **options)
    with pytest.raises(ValueError):
        sd.LinearMember("p", tuple("abca"), shell)
    with pytest.raises(ValueError):
        sd.LinearMember("b", tuple("abcd"), frame)
    with pytest.raises(ValueError):
        sd.LinearStaticModel(dict(zip("abcd", X[::-1], strict=True)), (a, b))


@pytest.mark.parametrize("skew", [0.0, 0.4])
def test_rigid_motion_and_constant_strain(skew):
    xyz = X.copy()
    xyz[2, 0] += skew
    shell = FlatShellQ4(xyz, E, NU, T)
    w = np.array([2e-4, 1e-4, -1e-4])
    u = np.zeros((4, 6))
    u[:, :3] = np.cross(w, xyz) + [0.001, 0.002, 0.003]
    u[:, 3:] = w
    r = shell_response(shell, u.ravel())
    for a in (r.membrane_N_per_m, r.moment_N, r.transverse_N_per_m):
        np.testing.assert_allclose(a, 0.0, atol=1.0e-7)
    eps = 1.0e-4
    u[:, 0] += eps * xyz[:, 0]
    u[:, 1] -= NU * eps * xyz[:, 1]
    r = shell_response(shell, u.ravel())
    expected = np.tile([E * eps, 0.0, 0.0], (4, 1))
    np.testing.assert_allclose(r.membrane_N_per_m, expected * T, atol=1.0e-6)
    np.testing.assert_allclose(r.plus_face_Pa, expected, atol=1.0e-5)
    np.testing.assert_allclose(r.minus_face_Pa, expected, atol=1.0e-5)


def test_constant_bending():
    shell = FlatShellQ4(X, E, NU, T)
    k = 1.0e-4
    u = np.zeros((4, 6))
    u[:, 2] = -k * X[:, 0] ** 2 / 2
    u[:, 4] = k * X[:, 0]
    r = shell_response(shell, u.ravel())
    m = E * T**3 * k / (12 * (1 - NU**2)) * np.tile([1.0, NU, 0.0], (4, 1))
    np.testing.assert_allclose(r.moment_N, m, atol=1.0e-9)
    np.testing.assert_allclose(r.transverse_N_per_m, 0.0, atol=1.0e-8)
    np.testing.assert_allclose(r.plus_face_Pa, 6 * m / T**2, atol=1.0e-6)
    np.testing.assert_allclose(r.minus_face_Pa, -6 * m / T**2, atol=1.0e-6)
