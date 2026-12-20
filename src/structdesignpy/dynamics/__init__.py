"""Private source candidate for constant-operator linear structural dynamics."""

from structdesignpy.assembly.mass_assembly import NodalInertia, assemble_mass
from structdesignpy.elements.element_mass import FrameMass, frame_mass, truss_mass

from .linear_dynamics import DynamicState, LinearDynamicSession
from .modal import (
    AssembledModal,
    ModalParticipation,
    ModalSpectrum,
    modal_participation,
    modal_spectrum,
    solve_modes,
)
from .rayleigh import (
    RayleighCoefficients,
    fit_rayleigh,
    modal_damping_ratios,
    rayleigh_matrix,
)
from .spectrum import (
    SpectrumCurve,
    SpectrumResponse,
    combine_signed,
    cqc_correlation,
    response_spectrum,
)

__all__ = [
    "AssembledModal",
    "DynamicState",
    "FrameMass",
    "LinearDynamicSession",
    "ModalParticipation",
    "ModalSpectrum",
    "NodalInertia",
    "RayleighCoefficients",
    "SpectrumCurve",
    "SpectrumResponse",
    "assemble_mass",
    "combine_signed",
    "cqc_correlation",
    "fit_rayleigh",
    "frame_mass",
    "modal_damping_ratios",
    "modal_participation",
    "modal_spectrum",
    "rayleigh_matrix",
    "response_spectrum",
    "solve_modes",
    "truss_mass",
]
