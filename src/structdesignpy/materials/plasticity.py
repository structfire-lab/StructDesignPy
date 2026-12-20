"""Compatibility path. Use steel_bilinear_kinematic.SteelBilinearKinematic for new work."""

from .steel_bilinear_kinematic import SteelBilinearKinematic, kinematic_return

BilinearKinematicMaterial = SteelBilinearKinematic

__all__ = ["BilinearKinematicMaterial", "kinematic_return"]
