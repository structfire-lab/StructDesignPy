"""Ambient two-field beam trial. No state publication or applied load."""

from dataclasses import dataclass

import numpy as np

from ..core.element_inputs import exact_real, real_array
from ..materials.axial_bond import BondTrial, BondYield, DistributedBond
from ..sections.two_group_section import GroupSection
from .common_bending_2d import internal_response


@dataclass(frozen=True, slots=True, eq=False)
class PartialTrial:
    force: np.ndarray
    tangent: np.ndarray
    bond: BondTrial


class PartialBeam:
    """Two axial fields and a shared Hermite transverse field, local SI units."""

    def __init__(self, length_m, section: GroupSection, k_N_m2, law: BondYield):
        if type(section) is not GroupSection:
            raise ValueError("Expected a two-group section")
        self._length = exact_real(length_m, "length_m")
        self._bond = DistributedBond([self._length], k_N_m2, law)
        self._section = section

    @property
    def virgin(self):
        return self._bond.start

    def evaluate(self, parent, q, stress_response, *, initial=None, shared_m=None):
        """The pure callback takes x, ordered IDs and strains and returns IDs, stress and modulus.

        The caller supplies a fixed-parent law. Only local bond history is staged.
        """
        u = real_array(q, (8,))
        axes = [0, 1, 4, 5]
        b = self._bond.evaluate(parent, u[axes][None, :])
        f, k = self._bond.operators(b)
        s = self._section

        def section_at(x, e):
            ids, sigma, Et = stress_response(x, s.fiber_ids, s.fiber_strain(e))
            result = s.evaluate(e, fiber_ids=ids, stress_Pa=sigma, tangent_Pa=Et)
            return result.force, result.tangent

        force, tangent = internal_response(
            u, self._length, section_at, initial=initial, shared_m=shared_m
        )
        force[axes] += f[0]
        tangent[np.ix_(axes, axes)] += k[0]
        return PartialTrial(real_array(force, force.shape), real_array(tangent, tangent.shape), b)
