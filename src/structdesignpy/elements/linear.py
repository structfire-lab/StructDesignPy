"""Fixed linear element operators in ordered nodal coordinates."""

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from structdesignpy.core._immutable import _immutable_array
from ..core.element_inputs import real_array
from structdesignpy.core import Dof


@dataclass(frozen=True, slots=True, eq=False)
class LinearOperators:
    """Local stiffness and map T from ordered global DOFs to local coordinates.

    T may be rectangular, as for a truss or an axis spring. Forces use the
    work-conjugate map T.T. Input and result arrays have immutable backing.
    """

    stiffness_local: np.ndarray
    global_to_local: np.ndarray
    stiffness_global: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        shape = np.shape(self.global_to_local)
        if len(shape) != 2 or not all(shape):
            raise ValueError("a nonempty local-to-global coordinate layout is required")
        transform = real_array(self.global_to_local, shape)
        stiffness = real_array(self.stiffness_local, (shape[0], shape[0]))
        global_stiffness = transform.T @ stiffness @ transform
        if not np.isfinite(global_stiffness).all():
            raise ValueError("nonfinite transformed stiffness")
        object.__setattr__(self, "global_to_local", transform)
        object.__setattr__(self, "stiffness_local", stiffness)
        object.__setattr__(self, "stiffness_global", _immutable_array(global_stiffness, np.float64))


class LinearElement(Protocol):
    """Two-node element, i then j, with the same ordered DOF family at both nodes."""

    @property
    def node_dofs(self) -> tuple[Dof, ...]: ...

    def linear_operators(self) -> LinearOperators: ...
