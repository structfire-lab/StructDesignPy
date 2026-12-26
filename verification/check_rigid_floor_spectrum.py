"""Independent full nodal flexibility and equilibrium checks. See docs/spectrum.html."""

import numpy as np
import pytest
from rigid_floor_spectrum import AXES, _example_ties, build, run


@pytest.fixture(scope="module")
def frame():
    return build()


@pytest.mark.parametrize("axis", ["X", "Y"])
def test_modes_and_shear(frame, axis):
    # Keep the 72 horizontal nodal coordinates for this independent mass calculation.
    mu, u = np.linalg.eigh(5000 * frame.horizontal)
    mu, u = mu[::-1], u[:, ::-1]
    assert mu[17] > 0 and abs(mu[18]) < 1e-11 * mu[0]
    direction = np.tile([1.0, 0.0] if axis == "X" else [0.0, 1.0], 36)
    mass = 5000 * (direction @ u[:, :18]) ** 2
    result = run(frame, axis, "SRSS")
    np.testing.assert_allclose(mass, result.effective_mass, rtol=1e-9, atol=1e-7)
    np.testing.assert_allclose(mu[:18], result.group_omega_rad_s**-2, rtol=1e-9)
    np.testing.assert_allclose(
        result.modal_signed[-1], -1.5 * mass, atol=1e-6, rtol=1e-9
    )
    assert result.peak[-1] == pytest.approx(1.5 * np.linalg.norm(mass), rel=1e-9)
    assert sum(mass) == pytest.approx(180000.0)
    w = result.group_omega_rad_s
    ratio = w[:, None] / w
    rho = (
        8
        * 0.05**2
        * (1 + ratio)
        * ratio**1.5
        / ((1 - ratio**2) ** 2 + 4 * 0.05**2 * ratio * (1 + ratio) ** 2)
    )
    assert run(frame, axis).peak[-1] == pytest.approx(
        1.5 * np.sqrt(mass @ rho @ mass), rel=1e-9
    )


def test_truncation_and_signed_drift(frame):
    first = run(frame, "X", count=1)
    partial = run(frame, "X", count=6)
    assert first.peak[-1] == pytest.approx(1.5 * first.effective_mass[0])
    assert first.effective_mass.sum() < partial.effective_mass.sum() < 180000
    u = partial.modal_signed[:216:36]
    drift = np.diff(np.vstack([np.zeros(6), u]), axis=0) / 4
    np.testing.assert_allclose(partial.modal_signed[-7:-1], drift, rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="global"):
        run(frame, "Y-")
    with pytest.raises(ValueError, match="retained"):
        run(frame, "X", count=19)


def test_end_reversal_and_torque():
    a = build(1, asymmetric=True)
    b = build(1, asymmetric=True, reverse=True)
    np.testing.assert_allclose(a.stiffness, b.stiffness, rtol=1e-10, atol=1e-6)
    q = np.linalg.solve(a.stiffness, [0, 0, 1000])
    u = (a.recovery @ q).reshape(-1, 6)
    assert q[2] > 0
    np.testing.assert_allclose(u[:, 5], q[2], atol=1e-13)
    np.testing.assert_allclose(u[1, 0] - u[0, 0], -7.2 * q[2], atol=1e-13)
    np.testing.assert_allclose(u[4, 1] - u[0, 1], 8.4 * q[2], atol=1e-13)


def test_guide_table(frame):
    """Check the rounded cumulative mass percentages and shear in both manuals."""
    from html.parser import HTMLParser
    from pathlib import Path

    class Cells(HTMLParser):
        def __init__(self):
            super().__init__()
            self.active = False
            self.values = []

        def handle_starttag(self, tag, attrs):
            if tag == "td":
                self.active = True

        def handle_endtag(self, tag):
            if tag == "td":
                self.active = False

        def handle_data(self, text):
            if self.active:
                self.values.append(text.strip())

    expected = []
    for n in (1, 6, 18):
        cases = [run(frame, axis, count=n) for axis in ("X", "Y")]
        expected.append(str(n))
        expected.extend(f"{100 * x.effective_mass.sum() / 180000:.2f}" for x in cases)
        expected.extend(f"{x.peak[-1] / 1000:.3f}" for x in cases)
    for axis in ("X", "Y"):
        drift = run(frame, axis).peak[-7:-1]
        expected.extend(
            [
                axis,
                f"{run(frame, axis, 'SRSS').peak[-1] / 1000:.3f}",
                str(int(drift.argmax()) + 1),
                f"{100 * drift.max():.4f}",
            ]
        )
    docs = Path(__file__).resolve().parents[1] / "docs"
    for folder in (docs, docs / "ko"):
        parser = Cells()
        parser.feed((folder / "spectrum.html").read_text(encoding="utf8"))
        parser.close()
        assert parser.values == expected


@pytest.mark.parametrize("axis", ["X", "Y"])
def test_one_story_single_translation(axis):
    # At the center of a symmetric story, each translation is a single oscillator.
    a = build(1)
    i = "XY".index(axis)
    k = a.stiffness[i, i]
    expected = 30000 * 1.5
    for rule in ("CQC", "SRSS"):
        result = run(a, axis, rule)
        assert result.peak[-1] == pytest.approx(expected, rel=1e-9)
        assert result.peak[-2] == pytest.approx(expected / (4 * k), rel=1e-9)
        assert result.effective_mass.max() == pytest.approx(30000, rel=1e-9)
        assert result.group_omega_rad_s[
            result.effective_mass.argmax()
        ] == pytest.approx(np.sqrt(k / 30000), rel=1e-9)


@pytest.mark.parametrize("axis", ["X", "Y"])
def test_drift_from_nodal_flexibility(frame, axis):
    # Nodal eigenvectors are Euclidean unit vectors because the masses are equal.
    # In this basis the signed modal field is -Sa * mu * u * (u.T @ direction).
    mu, basis = np.linalg.eigh(5000 * frame.horizontal)
    mu, basis = mu[::-1][:18], basis[:, ::-1][:, :18]
    i = "XY".index(axis)
    direction = np.tile(np.eye(2)[i], 36)
    field = -1.5 * basis * (mu * (basis.T @ direction))
    levels = field.reshape(6, 6, 2, 18).mean(axis=1)[:, i]
    drift = np.diff(levels, axis=0, prepend=np.zeros((1, 18))) / 4
    # Equal-damping CQC, Wilson, Der Kiureghian and Bayo (1981).
    ratio = np.sqrt(mu[:, None] / mu[None, :])
    z = 0.05
    rho = (
        8
        * z
        * z
        * ratio**1.5
        * (1 + ratio)
        / ((1 - ratio**2) ** 2 + 4 * z * z * ratio * (1 + ratio) ** 2)
    )
    for rule, corr in (("CQC", rho), ("SRSS", np.eye(18))):
        response = run(frame, axis, rule)
        np.testing.assert_allclose(
            response.modal_signed[-7:-1], drift, rtol=0, atol=1e-12
        )
        peaks = np.sqrt(np.diag(drift @ corr @ drift.T))
        np.testing.assert_allclose(response.peak[-7:-1], peaks, rtol=1e-9, atol=1e-12)
        envelopes = np.sqrt(np.diag(levels @ corr @ levels.T))
        assert np.max(abs(peaks - np.diff(envelopes, prepend=0) / 4)) > 1e-6


def test_eccentric_load_and_virtual_work():
    a = build(1, asymmetric=True)
    # Independently impose motion about the centroid at all six points.
    xy = [(x, y) for x in (-4.2, 0, 4.2) for y in (-3.6, 3.6)]
    b = np.array([[[1, 0, -y], [0, 1, x], [0, 0, 1]] for x, y in xy]).reshape(18, 3)
    rows = a.recovery.reshape(6, 6, 3)[:, [0, 1, 5]].reshape(18, 3)
    np.testing.assert_allclose(rows, b, atol=1e-12, rtol=0)
    force = np.zeros(18)
    force[-3:] = [1200, -700, 60]
    f = np.array([1200, -700, 60 - 1200 * 3.6 - 700 * 4.2])
    q = np.linalg.solve(a.stiffness, f)
    virtual = np.array([0.004, -0.003, 0.0005])
    assert (force @ rows @ virtual) == pytest.approx(
        virtual @ a.stiffness @ q, abs=1e-12, rel=1e-12
    )
    ij = [j for j in range(18) if j % 3 != 2]
    np.testing.assert_allclose(
        a.horizontal @ force[ij] + rows[ij] @ np.linalg.solve(a.stiffness, [0, 0, 60]),
        b[ij] @ q,
        atol=1e-12,
        rtol=1e-9,
    )


def test_inclined_floor_rejected():
    class Dofs:
        def index(self, node, component):
            return 6 * node + AXES.index(component)

    points = np.array([[0, 0, 4], [1, 0, 4.001]])
    with pytest.raises(ValueError, match="horizontal"):
        _example_ties(Dofs(), points, [[0, 1]])


@pytest.mark.parametrize("stories", [0, 2, True, 1.0])
def test_unsupported_story_count(stories):
    with pytest.raises(ValueError, match="stories"):
        build(stories)
