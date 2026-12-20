"""Compatibility path. Use steel_menegotto_pinto.SteelMenegottoPinto for new work."""

from .steel_menegotto_pinto import SteelMenegottoPinto

MenegottoPintoMaterial = SteelMenegottoPinto

__all__ = ["MenegottoPintoMaterial"]
