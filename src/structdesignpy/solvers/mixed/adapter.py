"""Detached specialized seven-DOF adapter with fixed-parent load sensitivity."""

from dataclasses import dataclass

import numpy as np

from structdesignpy.core.element_inputs import exact_real, real_array
from structdesignpy.elements.fiber_alpha_compatible import CompatibleAlphaFiberFrame3D
from structdesignpy.elements.fiber_alpha_load import (
    compatible_alpha_load_work,
    evaluate_loaded_alpha,
)
from structdesignpy.elements.fiber_bowing_load import AffineReferenceForce
from structdesignpy.elements.fiber_history import ArraySnapshot
from structdesignpy.core.kinematics.spatial import NodePose3D

from .coordinate_graph import CoordinateGraph, MemberRoster


@dataclass(frozen=True, slots=True)
class LoadPattern:
    fixed: AffineReferenceForce
    reference: AffineReferenceForce

    def __post_init__(self):
        if any(type(x) is not AffineReferenceForce for x in (self.fixed, self.reference)):
            raise ValueError('exact affine reference-length forces required')

    def at(self, factor):
        return AffineReferenceForce(*(
            np.array(a) + factor * np.array(b)
            for a, b in ((self.fixed.start_N_m, self.reference.start_N_m),
                         (self.fixed.end_N_m, self.reference.end_N_m))
        ))


@dataclass(frozen=True, slots=True, eq=False)
class AdapterTrial:
    roster: MemberRoster
    parent: object
    child: object
    request_id: str
    poses: tuple
    scalars_per_m: tuple
    factor: float
    pattern: LoadPattern | None
    convention: str
    residual: np.ndarray
    spatial_tangent: np.ndarray
    chart_hessian: np.ndarray
    parameter_column: np.ndarray
    local_parameter_derivative: np.ndarray
    internal_force: np.ndarray
    external_force: np.ndarray

    @property
    def candidate(self):
        """Unpublished child snapshot; only common authority can accept it globally."""
        return self.child.candidate


def evaluate(roster, parent, poses, scalars_per_m, factor, request_id, pattern=None):
    """No global accept, solver registration or material replay for sensitivity."""
    if type(roster) is not MemberRoster:
        raise ValueError('member roster required')
    if (type(poses) is not tuple or len(poses) != 2
            or any(type(pose) is not NodePose3D for pose in poses)):
        raise ValueError('two exact ordered poses required')
    if type(request_id) is not str or not request_id.strip():
        raise ValueError('request identity required')
    scalars = tuple(real_array(scalars_per_m, (2,)))
    factor = exact_real(factor, 'factor')
    element = roster.element
    if pattern is None:
        trial = element.evaluate(parent, *poses, scalars)
        residual, internal = trial.force, trial.force
        external = np.zeros(14)
        column = np.zeros(14)
        local = np.zeros(len(parent.internal_coordinates))
        convention = 'INTERNAL'
    else:
        if type(pattern) is not LoadPattern or type(element) is not CompatibleAlphaFiberFrame3D:
            raise ValueError('NET distributed load restricted to compatible alpha')
        trial = evaluate_loaded_alpha(element, parent, *poses, scalars, pattern.at(factor))
        residual, internal, external = trial.residual, trial.internal_force, trial.external_force
        # g is the partial NET derivative at the actual converged full state.
        g = -compatible_alpha_load_work(
            element, *poses, pattern.reference, trial.coordinates
        ).force
        H = trial.full_chart
        if element.coupled_bubbles:
            scale = np.array([1 / element.base.frame.length_m, 1.0])
            energy = element.energy_scale_J
            A = H[14:, 14:] * np.outer(scale, scale) / energy
            local = -scale * np.linalg.solve(A, scale * g[14:] / energy)
            column = g[:14] + H[:14, 14:] @ local
        else:
            local, column = np.empty(0), g[:14]
        convention = 'NET'
    # All outputs belong to the same child state; immutable copies for transfer.
    arrays = (residual, trial.tangent, trial.chart_hessian, column, local, internal, external)
    return AdapterTrial(
        roster, parent, trial, request_id, poses, scalars, factor, pattern, convention,
        *(ArraySnapshot.from_value(a, a.shape).view() for a in arrays),
    )


def assemble(graph, trials):
    """Scatter one complete detached trial batch and pull back once.

    Member NET loads are already subtracted. No nodal loads or global authority.
    Raw arrays remain in graph key order, including independent warping owners.
    """
    if type(graph) is not CoordinateGraph:
        raise ValueError('coordinate graph required')
    trials = tuple(trials)
    if len(trials) != len(graph.members) or any(type(t) is not AdapterTrial for t in trials):
        raise ValueError('complete specialized trial batch required')
    if len({(t.request_id, t.factor) for t in trials}) != 1:
        raise ValueError('mixed request or load factor')
    n = len(graph.keys)
    r, g, k, h = np.zeros(n), np.zeros(n), np.zeros((n, n)), np.zeros((n, n))
    pose_by_node, scalar_by_key, used = {}, {}, set()
    for trial in trials:
        member = trial.roster
        name = member.definition.element_id
        if name in used or not any(member is m for m in graph.members):
            raise ValueError('duplicate or foreign trial roster')
        used.add(name)
        for node, pose in zip(member.nodes, trial.poses, strict=True):
            if node in pose_by_node and pose_by_node[node] is not pose:
                raise ValueError('shared mechanical node requires same pose object')
            pose_by_node[node] = pose
        scalar_by_key.update(zip(member.scalar_keys, trial.scalars_per_m, strict=True))
        idx = np.array(graph.member_indices[name])
        r[idx] += trial.residual
        g[idx] += trial.parameter_column
        k[np.ix_(idx, idx)] += trial.spatial_tangent
        h[np.ix_(idx, idx)] += trial.chart_hessian
    # Check only absolute scalar constraints; mechanical offsets are chart increments.
    for key, value in scalar_by_key.items():
        i = graph.keys.index(key)
        row = graph.projection[i]
        active = np.flatnonzero(row)
        if active.size:
            j = active[0]
            expected = row[j] * scalar_by_key[graph.free_keys[j]]
        else:
            expected = graph.offset[i]
        if not np.isclose(value, expected, rtol=1e-12, atol=0):
            raise ValueError('trial scalar violates graph constraint')
    return graph.project(r, k, h, g)
