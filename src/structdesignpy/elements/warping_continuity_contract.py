"""Local research evidence for a constant work-conjugate warping constraint.

This is not admission into the common W registry. A Modeler/GEN owner must
validate the declared section keys/revisions and authorize a global constraint.
"""

from dataclasses import dataclass

import numpy as np

from ..core.element_inputs import exact_real, real_array
from structdesignpy.constraints.warping_owner import CoordinateKey, OwnerKind
from ..sections.alpha_field import AlphaField
from .alpha_connection import CompatibleAlphaJoint, _relative_defect
from .fiber_alpha_compatible import CompatibleAlphaFiberFrame3D
from .fiber_warping import WarpingFiberFrame3D
from .warping_connection import collinear_warping_witness


def _section_key(value):
    if type(value) is not str or not value or value.strip() != value or "\0" in value:
        raise ValueError("explicit canonical section key/revision required")
    return value


@dataclass(frozen=True, slots=True, eq=False)
class EndBinding:
    element: object
    section: object
    field: object
    coordinate: CoordinateKey
    section_key: str
    element_id: str
    end: str
    field_identity: str
    gradient_field: AlphaField | None
    gradient_identity: str | None
    fiber_ids: tuple
    source_fiber_ids: tuple


@dataclass(frozen=True, slots=True, eq=False)
class WarpingConnectionContract:
    """Declared pair constraint, with exact local objects retained for review.

    Field/gradient evidence is discrete only. No tying, publication or weld
    qualification. A changed section, geometry, field or topology needs a
    newly generated witness. No auto-reuse based on labels alone.
    """

    left: EndBinding
    right: EndBinding
    right_indices: tuple[int, ...]
    right_per_left: float
    evidence: object
    gradient_defect: float | None

    @property
    def owner_kind(self):
        return self.left.coordinate.owner_kind

    @property
    def conjugate(self):
        return self.left.coordinate.conjugate

    @property
    def constraint_row(self):
        """On (left, right), C q = 0; independent scalar owners remain distinct."""
        return -self.right_per_left, 1.0

    @property
    def gradient_status(self):
        return "BOUND_DISCRETE" if self.gradient_defect is not None else "NOT_AVAILABLE"

    def check_section_binding(self, elements, sections, section_keys):
        """Check actual instance binding before a common consumer uses the witness."""
        for values in (elements, sections, section_keys):
            if type(values) is not tuple or len(values) != 2:
                raise ValueError("two ordered element, section and key values required")
        for binding, e, s, key in zip(
            (self.left, self.right), elements, sections, section_keys, strict=True
        ):
            if e is not binding.element or s is not binding.section or key != binding.section_key:
                raise ValueError("connection belongs to different element or section revision")
            definition = e.base if self.owner_kind is OwnerKind.INDEPENDENT_ALPHA else e
            if (
                definition.section is not s
                or definition.warping_field is not binding.field
                or definition.warping_field.identity != binding.field_identity
            ):
                raise ValueError("field/section binding changed; regenerate connection")
            if (
                binding.gradient_field is not None
                and binding.gradient_field.identity != binding.gradient_identity
            ):
                raise ValueError("gradient binding changed; regenerate connection")

    def project_end(self, actions_Nm2, tangent_Nm3, parameter_column_Nm2):
        """Pull back the actions, derivative and load-factor column once."""
        f = real_array(actions_Nm2, (2,))
        K = real_array(tangent_Nm3, (2, 2))
        g = real_array(parameter_column_Nm2, (2,))
        p = np.array([1.0, self.right_per_left])
        return tuple(
            exact_real(float(x), "projected_end_action") for x in (p @ f, p @ K @ p, p @ g)
        )


def _bind(element, definition, coordinate, end, key, gradient):
    field = definition.warping_field
    layout = definition.section.layout
    return EndBinding(
        element,
        definition.section,
        field,
        coordinate,
        _section_key(key),
        definition.element_id,
        end,
        field.identity,
        gradient,
        None if gradient is None else gradient.identity,
        layout.fiber_id,
        tuple(map(int, layout.source_fiber_id)),
    )


def declare_warping_connection(
    left,
    left_nodes,
    left_end,
    right,
    right_nodes,
    right_end,
    right_indices,
    *,
    left_section_key,
    right_section_key,
    right_per_left,
    twist_gradient_fields=None,
):
    """Regenerate the physical witness using the actual elements and declared bijection.

    TWIST_RATE: ratio must be one, as its value is a derivative of the physical
    rotation. Optional exact P1 gradient fields may supplement its signed-c
    witness; without these the gradient is explicitly unavailable.
    INDEPENDENT_ALPHA: existing joint verifies c and grad(c), with explicit
    nonzero normalization. Mixed physical kinds are not admitted.
    """
    ratio = exact_real(right_per_left, "right_per_left")
    if type(left) is CompatibleAlphaFiberFrame3D and type(right) is CompatibleAlphaFiberFrame3D:
        if twist_gradient_fields is not None:
            raise ValueError("independent-alpha gradient already belongs to its field")
        joint = CompatibleAlphaJoint(
            left,
            left_nodes,
            left_end,
            right,
            right_nodes,
            right_end,
            right_indices,
            right_per_left=ratio,
        )
        a, b = left.base, right.base
        ka, kb = joint.alpha_coordinates[1], joint.right_joint_coordinate
        ga, gb = a.warping_field, b.warping_field
        evidence, defect = joint, joint.defects[2]
    elif type(left) is WarpingFiberFrame3D and type(right) is WarpingFiberFrame3D:
        if ratio != 1.0:
            raise ValueError("physical TWIST_RATE requires explicit unit ratio")
        evidence = collinear_warping_witness(
            left, left_nodes, left_end, right, right_nodes, right_end, right_indices
        )
        a, b = left, right
        ka, kb = evidence.left, evidence.right
        ga, gb, defect = None, None, None
        if twist_gradient_fields is not None:
            if type(twist_gradient_fields) is not tuple or len(twist_gradient_fields) != 2:
                raise ValueError("two exact supplementary P1 fields required")
            ga, gb = twist_gradient_fields
            for e, g in ((a, ga), (b, gb)):
                if (
                    type(g) is not AlphaField
                    or g.layout is not e.section.layout
                    or not np.array_equal(g.coefficients_m2, e.warping_field.coefficients_m2)
                ):
                    raise ValueError("supplementary gradient must bind the exact signed field")
            Qa, Qb = a.frame.basis, b.frame.basis
            grad_a = np.einsum("i,nj->nij", Qa[0], ga.gradient_m @ Qa[1:])
            grad_b = np.einsum("i,nj->nij", Qb[0], gb.gradient_m[list(right_indices)] @ Qb[1:])
            defect = _relative_defect(grad_a, grad_b)
            if defect > 1e-12:
                raise ValueError("physical supplementary warping gradient differs")
    else:
        raise ValueError("TWIST_RATE and INDEPENDENT_ALPHA cannot share a scalar constraint")
    return WarpingConnectionContract(
        _bind(left, a, ka, left_end, left_section_key, ga),
        _bind(right, b, kb, right_end, right_section_key, gb),
        right_indices,
        ratio,
        evidence,
        defect,
    )
