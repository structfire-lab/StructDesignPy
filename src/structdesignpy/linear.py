"""A single linear model and constraint set for statics and free vibration."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from structdesignpy.assembly import NodalLoad
from structdesignpy.constraints.affine import AffineTie, Transformation
from structdesignpy.solvers.linear_static import (
    LinearStaticModel,
    LinearStaticResult,
    solve_linear_static,
)

from .dynamics import AssembledModal, NodalInertia, assemble_mass, solve_modes
from .mass import BoundMass


@dataclass(frozen=True, slots=True, eq=False, init=False)
class LinearAnalysis:
    """Bind one prepared model and snapshot its affine ties once for both analyses."""

    model: LinearStaticModel
    ties: tuple[AffineTie, ...]
    transformation: Transformation

    def __init__(self, model: LinearStaticModel, *, ties: Iterable[AffineTie] = ()):
        if type(model) is not LinearStaticModel:
            raise TypeError("a prepared LinearStaticModel is required")
        constraints = tuple(ties)
        transformation = Transformation(model.dofs, constraints)
        object.__setattr__(self, "model", model)
        object.__setattr__(self, "ties", constraints)
        object.__setattr__(self, "transformation", transformation)

    def solve_static(self, nodal_loads: Iterable[NodalLoad] = ()) -> LinearStaticResult:
        """Include prescribed displacements, member loads and this load case."""
        return solve_linear_static(self.model, nodal_loads, ties=self.ties)

    def solve_bound_modes(
        self,
        element_mass: Mapping[str, BoundMass],
        *,
        nodal_inertias: Iterable[NodalInertia] = (),
    ) -> AssembledModal:
        """Require each block to belong to this model and its original element ID."""
        if not isinstance(element_mass, Mapping):
            raise TypeError("element-ID mapping of BoundMass records required")
        blocks = {}
        for name, mass in element_mass.items():
            if type(mass) is not BoundMass:
                raise TypeError(f"BoundMass required for element {name!r}")
            if mass.model is not self.model or mass.element_id != name:
                raise ValueError(f"mass belongs to a different model or element ID: {name!r}")
            blocks[name] = mass.mass_global
        return self.solve_modes(blocks, nodal_inertias=nodal_inertias)

    def solve_modes(
        self,
        element_mass: Mapping[str, object],
        *,
        nodal_inertias: Iterable[NodalInertia] = (),
    ) -> AssembledModal:
        """Solve elastic perturbations using explicit global element mass blocks.

        Every element ID needs a block in its original end and DOF order. Static
        forces and displacement offsets do not enter the vibration problem.
        Only positive definite reduced mass is supported. No prestress stiffness.
        """
        if any(m.hinge_i or m.hinge_j for m in self.model.members.values()):
            raise ValueError("member hinges are supported for static analysis only")
        mass = assemble_mass(self.model.dofs, element_mass, nodal_inertias)
        return solve_modes(self.model.stiffness, mass, self.transformation)
