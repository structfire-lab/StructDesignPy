"""Generate element mass only from the member used to prepare the model."""

from dataclasses import KW_ONLY, dataclass, field

from structdesignpy.core.element_inputs import real_array
from structdesignpy.elements import ElasticTruss3D, FlatShellQ4
from structdesignpy.solvers.linear_static import LinearStaticModel

from .dynamics import frame_mass, truss_mass


@dataclass(frozen=True, slots=True, eq=False)
class BoundMass:
    """One immutable global block owned by an exact prepared model and element ID.

    Frames require both formulation and bending rotary choices. Trusses use
    their full spatial translations. Explicit massless members take no options.
    The block is derived even on dataclass replacement, never supplied by a caller.
    """

    model: LinearStaticModel = field(repr=False)
    element_id: str
    _: KW_ONLY
    density_kg_m3: float | None = None
    lumped: bool | None = None
    bending_rotary: bool | None = None
    massless: bool = False
    mass_global: object = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if type(self.model) is not LinearStaticModel:
            raise TypeError("a prepared LinearStaticModel is required")
        if (
            type(self.element_id) is not str
            or self.element_id not in self.model.members
        ):
            raise ValueError("existing element ID required")
        element = self.model.members[self.element_id].element
        if type(element) is FlatShellQ4:
            raise ValueError("FlatShellQ4 supports static analysis only")
        if type(self.massless) is not bool:
            raise ValueError("explicit boolean massless choice required")
        if self.massless:
            if any(
                x is not None
                for x in (self.density_kg_m3, self.lumped, self.bending_rotary)
            ):
                raise ValueError("massless members take no mass options")
            size = 2 * len(element.node_dofs)
            block = real_array(((0.0,) * size,) * size, (size, size))
        elif self.density_kg_m3 is None or self.lumped is None:
            raise ValueError(
                "density and lumped choice required unless explicitly massless"
            )
        elif type(element) is ElasticTruss3D:
            if self.bending_rotary is not None:
                raise ValueError("truss mass has no bending rotary option")
            block = truss_mass(element, self.density_kg_m3, lumped=self.lumped)
        else:
            block = frame_mass(
                element,
                self.density_kg_m3,
                lumped=self.lumped,
                bending_rotary=self.bending_rotary,
            ).mass_global
        object.__setattr__(self, "mass_global", block)
