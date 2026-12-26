"""Check the six-coordinate frame interface in a fresh installation."""

import importlib
import pkgutil
import unittest

import numpy as np

import structdesignpy as sd
from structdesignpy.core.kinematics.spatial import NodePose3D
from structdesignpy.elements.frame3d import ElasticSection3D, ReferenceFrame3D
from structdesignpy.elements.spatial import (
    CorotationalBowingFrame3D,
    CorotationalFrame3D,
)
from structdesignpy.legacy import legacy_imports
from structdesignpy.solvers.linear_static import LinearMember
from structdesignpy.solvers.spatial_nonlinear import SpatialMember, SpatialState
from structdesignpy.verification import cantilever


class Scope(unittest.TestCase):
    def setUp(self):
        self.frame = ReferenceFrame3D.from_endpoints((0, 0, 0), (2, 0, 0))
        self.section = ElasticSection3D(200e9, 80e9, 0.01, 2e-5, 3e-5, 1e-5)
        self.a = NodePose3D.initial(self.frame.origin_m)
        self.b = NodePose3D.initial(self.frame.end_m)

    def test_labels(self):
        self.assertEqual(
            [(d.name, d.value) for d in sd.Dof],
            list(zip(["UX", "UY", "UZ", "RX", "RY", "RZ"], range(6), strict=True)),
        )
        with self.assertRaises(ValueError):
            sd.Dof(6)

    def test_imports(self):
        for item in pkgutil.walk_packages(sd.__path__, "structdesignpy."):
            importlib.import_module(item.name)
        with legacy_imports():
            self.assertIs(importlib.import_module("structfempy").Dof, sd.Dof)

    def test_removed_paths(self):
        for path in ("elements.fiber_warping", "elements.fiber_alpha", "solvers.mixed"):
            with self.assertRaises(ModuleNotFoundError):
                importlib.import_module("structdesignpy." + path)

    def test_unsupported_input_is_not_ignored(self):
        m = CorotationalFrame3D(self.frame, self.section)
        for member in (LinearMember, SpatialMember):
            with self.assertRaises(TypeError):
                member("ab", ("a", "b"), m, warping_owners=())
        with self.assertRaises(TypeError):
            m.evaluate(self.a, self.b, (0.0, 0.01))
        with self.assertRaises(TypeError):
            SpatialState((self.a, self.b), (0.0, 0.01))

    def test_torsion(self):
        theta = 0.001
        tip = self.b.trial((0, 0, 0), (theta, 0, 0))
        for cls in (CorotationalFrame3D, CorotationalBowingFrame3D):
            m = cls(self.frame, self.section)
            k = m.linear_operators().stiffness_local
            self.assertEqual(k.shape, (12, 12))
            self.assertAlmostEqual(k[9, 9], 400000.0)
            result = m.evaluate(self.a, tip)
            np.testing.assert_allclose(result.force[[3, 9]], [-400, 400], rtol=1e-10)
            self.assertAlmostEqual(result.energy_J, 0.2)

    def test_force_based(self):
        data = cantilever()
        self.assertAlmostEqual(data["tip_UY_m"], -0.00062577777777778, places=12)
        self.assertAlmostEqual(data["base_UY_N"], 2400.0)
        self.assertAlmostEqual(data["base_RZ_Nm"], 6400.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
