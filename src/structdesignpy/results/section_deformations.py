"""Axial strain and curvatures at the stations of a fiber member, from an accepted state.

Local axes of the member, x from the first to the second node, SI units. The strain of a
fiber at (y, z) is axial_strain + curvature_y_per_m z - curvature_z_per_m y, tension
positive. Strains that the section carries without deformation are not included.
Reads corotational and XY force-based fiber members. Evaluates no material law.
Uses the kinematics of the host element.
"""

from dataclasses import dataclass

import numpy as np

from structdesignpy.core._immutable import _immutable_array

from ..elements.corotational3d import basic_kinematics
from ..elements.fiber_corotational import FiberCorotationalElement, MaterialLineageError
from ..elements.fiber_station import basic_interpolation
from ..elements.stateful import FiberForceBasedAdapter
from ..solvers.spatial_nonlinear import SpatialState


@dataclass(frozen=True, slots=True, eq=False)
class SectionDeformations:
    """One value per station: xi from 0 at the first node to 1, strain, curvatures."""

    element_id: str
    nodes: tuple[str, str]
    xi: np.ndarray
    axial_strain: np.ndarray
    curvature_y_per_m: np.ndarray
    curvature_z_per_m: np.ndarray


def section_deformations(model, state, element_id):
    """Section deformations of one member of a SpatialModel at an accepted SpatialState.

    The state comes from a point of a path or a time history of this very model. Raises
    ValueError for other members and MaterialLineageError for a state of another model.
    """
    # A trial pose can still carry the previous accepted material history.
    # Match the solver's own publication marker and the recorded generation.
    if type(state) is not SpatialState or state._accepted_id != id(state):
        raise MaterialLineageError("published spatial state required")
    history = state.material_history
    record = state.material_record
    if (
        history is None
        or history.model is not model
        or record is None
        or record.step != history.generation
        or tuple(history.elements) != record.element_ids
    ):
        raise MaterialLineageError("accepted state of this model required")
    member = next(
        (m for _, group in model._groups for m in group if m.element_id == element_id),
        None,
    )
    element = None if member is None else member.element
    if type(element) is FiberForceBasedAdapter:
        rule = element.element.rule
        _, strains = element.element._accepted_section_data(
            history.elements[element_id]
        )
        axial, about_z = strains.T
        about_y = np.zeros(len(rule))
    elif type(element) is FiberCorotationalElement:
        rule = element.rule
        poses = dict(zip(model.dofs.node_ids, state.poses, strict=True))
        d = basic_kinematics(element.frame, *(poses[n] for n in member.nodes))[0]
        axial, about_y, about_z = np.array(
            [basic_interpolation(element.frame.length_m, x)[0] @ d for x, _ in rule]
        ).T
    else:
        raise ValueError("corotational or force-based fiber member required")
    columns = ([x for x, _ in rule], axial, about_y, about_z)
    return SectionDeformations(
        element_id, member.nodes, *(_immutable_array(c, np.float64) for c in columns)
    )


__all__ = ["SectionDeformations", "section_deformations"]
