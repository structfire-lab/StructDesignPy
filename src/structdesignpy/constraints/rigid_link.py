"""Fixed reference rigid-arm ties for linear spatial equilibrium."""

import numpy as np

from ..core.element_inputs import real_array
from .affine import AffineTie
from ..core.dof import Dof, DofManager

_SPATIAL_DOFS = (Dof.UX, Dof.UY, Dof.UZ, Dof.RX, Dof.RY, Dof.RZ)


def rigid_link_rows(offset_m: tuple[float, float, float]):
    """Return each slave DOF and its nonzero master terms before global numbering."""
    x, y, z = real_array(offset_m, (3,))
    # Same signed offset block as the A09-L reference Jacobian.
    mapping = np.eye(6)
    mapping[:3, 3:] = ((0.0, z, -y), (-z, 0.0, x), (y, -x, 0.0))
    return tuple(
        (
            label,
            tuple(
                (master_dof, float(value))
                for master_dof, value in zip(_SPATIAL_DOFS, row, strict=True)
                if value
            ),
        )
        for label, row in zip(_SPATIAL_DOFS, mapping, strict=True)
    )


def rigid_link_ties(
    dofs: DofManager, master: str, slave: str, offset_m: tuple[float, float, float]
) -> tuple[AffineTie, ...]:
    """Linearize u_slave = u_master + rotation_master × offset at the reference pose.

    Only active spatial slave coordinates are tied. Each participating master
    coordinate must be active. Slave supports, chained ties and fixed master
    terms follow the existing Transformation admission rules.
    """
    if master == slave:
        raise ValueError("rigid link requires distinct master and slave")
    rows = rigid_link_rows(offset_m)
    slave_dofs = dofs.active_dofs_by_node.get(slave, ())
    active_rows = tuple((label, terms) for label, terms in rows if label in slave_dofs)
    if not active_rows:
        raise ValueError("rigid link slave has no active spatial DOFs")
    return tuple(
        AffineTie(
            dofs.index(slave, label),
            tuple((dofs.index(master, axis), value) for axis, value in terms),
        )
        for label, terms in active_rows
    )
