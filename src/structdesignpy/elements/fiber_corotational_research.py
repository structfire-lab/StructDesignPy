"""Ambient displacement-based EB fibre element; private stateful research candidate.

Reuses FireStructPy fiber_corotational3d.py interpolation and the extracted D1
basic_kinematics. No energy merit, material commit or global Solver interface.
"""

from dataclasses import dataclass, field

import numpy as np

from ..core.element_inputs import exact_real
from structdesignpy.core.kinematics.spatial import NodePose3D
from ..sections.ambient_fiber import AmbientFiberSection
from .corotational3d import basic_kinematics
from .fiber_station import basic_interpolation, lobatto_rule, spatial_fiber_pullback
from .fiber_history import (
    ArraySnapshot,
    FiberElementState,
    FiberLineageError,
    StationHistory,
    StationTrialRecord,
)
from .frame3d import ReferenceFrame3D
from .spatial import SPATIAL_DOFS


@dataclass(frozen=True, slots=True, eq=False)
class FiberElementTrial:
    parent: FiberElementState
    candidate: FiberElementState
    poses: tuple[NodePose3D, NodePose3D]
    station_results: tuple[StationTrialRecord, ...]
    _basic_deformation: ArraySnapshot
    _basic_force: ArraySnapshot
    _basic_tangent: ArraySnapshot
    _force: ArraySnapshot
    _tangent: ArraySnapshot
    _chart_hessian: ArraySnapshot
    local_residual_inf: float | None
    local_iterations: int
    local_history: tuple
    _binding: tuple

    @property
    def basic_deformation(self):
        return self._basic_deformation.view()

    @property
    def basic_force(self):
        return self._basic_force.view()

    @property
    def basic_tangent(self):
        return self._basic_tangent.view()

    @property
    def force(self):
        return self._force.view()

    @property
    def tangent(self):
        return self._tangent.view()

    @property
    def chart_hessian(self):
        return self._chart_hessian.view()

@dataclass(frozen=True, slots=True, eq=False)
class FiberCorotationalFrame3D:
    """Reference-length EB displacement interpolation with constant elastic GJ.

    Not the mixed/Bowing element. Pure trial evaluation; the caller owns the
    current accepted state and must adopt all element candidates atomically.
    """

    element_id: str
    frame: ReferenceFrame3D
    section: AmbientFiberSection
    torsional_rigidity_Nm2: float
    station_count: int = 7
    rule: tuple = field(init=False)
    history: StationHistory = field(init=False, repr=False)
    node_dofs = SPATIAL_DOFS

    def __post_init__(self):
        if type(self.frame) is not ReferenceFrame3D:
            raise ValueError("reference frame required")
        gj = exact_real(self.torsional_rigidity_Nm2, "torsional_rigidity_Nm2")
        if gj <= 0:
            raise ValueError("positive torsional rigidity required")
        object.__setattr__(self, "torsional_rigidity_Nm2", gj)
        rule = lobatto_rule(self.station_count)
        object.__setattr__(self, "rule", rule)
        object.__setattr__(self, "history", StationHistory(self.element_id, self.section, rule))

    @property
    def reference_endpoints_m(self):
        return self.frame.origin_m, self.frame.end_m

    def initialize_state(self):
        return self.history.initialize()

    def _integrate(self, basic, parent):
        length = self.frame.length_m
        operators = tuple(basic_interpolation(length, xi) for xi, _ in self.rule)
        strains = tuple(b @ basic for b, _ in operators)
        results = self.history.evaluate(parent, strains)
        force, tangent = np.zeros(7), np.zeros((7, 7))
        for (_, weight), (b, _), out in zip(self.rule, operators, results, strict=True):
            force += length * weight * (b.T @ out.force_basic)
            tangent += length * weight * (b.T @ out.tangent_basic @ b)
        torsion = operators[0][1]
        force += length * self.torsional_rigidity_Nm2 * (torsion @ basic) * torsion
        tangent += length * self.torsional_rigidity_Nm2 * np.outer(torsion, torsion)
        return force, tangent, results, (), None, 0, ()

    def evaluate(self, parent, pose_i, pose_j):
        self.history.check(parent)
        if type(pose_i) is not NodePose3D or type(pose_j) is not NodePose3D:
            raise ValueError("exact NodePose3D required")
        basic, jac, hess = basic_kinematics(self.frame, pose_i, pose_j)
        force, tangent, results, coordinates, residual, iterations, history = self._integrate(
            basic, parent
        )
        f, chart, k = spatial_fiber_pullback(jac, hess, force, tangent)
        if not all(np.isfinite(x).all() for x in (force, tangent, f, k, chart)):
            raise ValueError("nonfinite fibre element response")
        candidate, detached = self.history.complete(parent, results, coordinates)
        result = FiberElementTrial(
            parent, candidate, (pose_i, pose_j), detached,
            ArraySnapshot.from_value(basic, (7,)),
            ArraySnapshot.from_value(force, (7,)),
            ArraySnapshot.from_value(tangent, (7, 7)),
            ArraySnapshot.from_value(f, (12,)),
            ArraySnapshot.from_value(k, (12, 12)),
            ArraySnapshot.from_value(chart, (12, 12)),
            residual, iterations, history, (),
        )
        object.__setattr__(result, "_binding", (id(result), parent, candidate, detached))
        return result

    def accept_trial(self, current, trial):
        """Check one adoption against caller's current parent; publish nothing."""
        if type(trial) is not FiberElementTrial:
            raise FiberLineageError("foreign element trial type")
        return self.history.adopt(current, trial)
