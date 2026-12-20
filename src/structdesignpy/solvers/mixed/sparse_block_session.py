"""Mixed NET trials without dense global tangent or mapping tensor allocation.

The original dense topology is admitted once. The final R36 SVD gate remains
explicitly dense; no new rank heuristic or sparse solver tolerance is used.
"""
from dataclasses import dataclass, replace

import numpy as np

from .adapter import AdapterTrial, evaluate
from .admission import validate_anchor
from .request import (
    GlobalNetRequest, GlobalRootView, _nodal, _require_current,
)
from .member_load import MemberLoad
from .twist_rate_load import TwistLoadPattern, evaluate_twist_net
from structdesignpy.assembly import CSRMatrix
from structdesignpy.core.element_inputs import exact_real, real_array
from structdesignpy.elements.stateful import StatefulResponse

from .publication import MixedSessionBase, _mechanical_chart
from .sparse_newton import SparseMixedActions, SparseNewton, _canonical
from .sparse_constraints import SparseConstraintChart, scipy_csr


@dataclass(frozen=True, slots=True, eq=False)
class SpecializedBatch:
    trials: tuple
    nodal_force: np.ndarray


@dataclass(frozen=True, slots=True, eq=False)
class SpecializedReceipt:
    request: GlobalNetRequest
    actions: SpecializedBatch


@dataclass(frozen=True, slots=True, eq=False)
class BlockActions:
    chart: SparseConstraintChart
    specialized: SpecializedReceipt
    mechanical_trials: tuple
    raw_residual: np.ndarray
    raw_chart_derivative: CSRMatrix
    reaction_curvature: CSRMatrix
    reduced_residual: np.ndarray
    reduced_chart_derivative: CSRMatrix
    parameter_column: np.ndarray


def _specialized_batch(owner, request):
    """Same issued request/parent and typed element calls as the R28 bridge.

    Do not invoke its dense affine assembly. Scalar relations were checked by
    the sparse chart; each trial must use exactly that pose/scalar roster.
    """
    _require_current(owner, request)
    root, chart = request.root_view, request.chart
    if (type(chart) is not SparseConstraintChart or chart.graph is not root.graph
            or type(request.request_id) is not str or not request.request_id.strip()
            or request.request_id != chart.chart_id or type(root.parents) is not tuple
            or type(request.loads) is not tuple):
        raise ValueError('foreign sparse chart, request or parent roster')
    factor = exact_real(request.factor, 'factor')
    members = chart.graph.members
    if len(root.parents) != len(members) or len(request.loads) != len(members):
        raise ValueError('complete global member roster required')
    fixed = _nodal(chart, request.fixed_nodal_forces_N)
    reference = _nodal(chart, request.reference_nodal_forces_N)
    nodal = np.zeros(len(chart.graph.keys))
    for node in fixed.keys() | reference.keys():
        nodal[list(chart.node_indices[node][:3])] = (
            fixed.get(node, np.zeros(3)) + factor * reference.get(node, np.zeros(3))
        )
    trials = []
    for member, parent, load in zip(members, root.parents, request.loads, strict=True):
        if type(load) is not MemberLoad or load.roster is not member:
            raise ValueError('foreign member load roster')
        poses = tuple(chart.poses[n] for n in member.nodes)
        scalars = tuple(chart.scalar_values[k] for k in member.scalar_keys)
        evaluate_member = evaluate_twist_net if type(load.pattern) is TwistLoadPattern else evaluate
        t = evaluate_member(member, parent, poses, scalars, factor, request.request_id,
                            load.pattern)
        if (type(t) is not AdapterTrial or t.roster is not member or t.parent is not parent
                or t.child.parent is not parent or t.convention != load.convention
                or t.pattern is not load.pattern or t.factor != factor
                or t.request_id != request.request_id or t.scalars_per_m != scalars
                or any(a is not b for a, b in zip(t.poses, poses, strict=True))):
            raise ValueError('trial authority or load convention mismatch')
        trials.append(t)
    _require_current(owner, request)
    batch = SpecializedBatch(tuple(trials), real_array(nodal, nodal.shape))
    return SpecializedReceipt(request, batch)


class SparseBlockMixedSession(SparseNewton, MixedSessionBase):
    """Reuse mixed publication and guarded sparse Newton with local constraint blocks."""

    def __init__(self, anchor, loads, mechanical, **kwargs):
        anchor = validate_anchor(anchor)
        super().__init__(anchor, loads, mechanical, **kwargs)
        chart = SparseConstraintChart.from_anchor(anchor)
        self._point = replace(self._point, chart=chart)
        self._root = GlobalRootView(self._point, chart.graph, self._point.specialized_states)

    def result(self, point, *, run_id):
        """Return detached current equilibrium data, without material replay."""
        from .results import equilibrium_body

        return equilibrium_body(self, point, run_id=run_id)

    def reactions(self, point, *, run_id):
        """Recover current mechanical constraint and support actions; no W multipliers."""
        from .reactions import reaction_body

        return reaction_body(self, point, run_id=run_id)

    def equilibrium_and_reactions(self, point, *, run_id):
        """Read both detached results from the same current accepted point."""
        from .reactions import equilibrium_and_reactions

        return equilibrium_and_reactions(self, point, run_id=run_id)

    def _probe(self, increments, factor, *, base_chart=None):
        old = self._point
        base = old.chart if base_chart is None else base_chart
        if (type(base) is not SparseConstraintChart or base.graph is not old.chart.graph
                or base.edges != old.chart.edges
                or base.root_projection is not old.chart.root_projection):
            raise ValueError('foreign mixed iteration chart')
        self._serial += 1
        tag = f'mixed-block:{self._serial}'
        chart = base.trial(tag, increments)
        self._request = GlobalNetRequest(self._root, tag, chart, self._loads, factor,
                                         self._fixed, self._reference)
        try:
            specialized = _specialized_batch(self, self._request)
        finally:
            self._request = None
        trials = self._mechanical_trials(chart, factor)
        n = len(chart.graph.keys)
        r, g = -specialized.actions.nodal_force.copy(), np.zeros(n)
        rows, cols, values = [], [], []

        def add(indices, force, derivative, column):
            idx = np.asarray(indices, dtype=int)
            r[idx] += force
            g[idx] += column
            i, j = np.nonzero(derivative)
            rows.extend(idx[i])
            cols.extend(idx[j])
            values.extend(derivative[i, j])

        for t in specialized.actions.trials:
            add(chart.graph.member_indices[t.roster.definition.element_id], t.residual,
                t.chart_hessian, t.parameter_column)
        for idx, t in zip(self._indices, trials, strict=True):
            column = t.load_derivative if type(t) is StatefulResponse else np.zeros(12)
            add(idx, t.spatial.force, _mechanical_chart(t.spatial), column)
        for node, force in self._reference:
            g[list(chart.node_indices[node][:3])] -= force
        raw = CSRMatrix.from_coo(rows, cols, values, (n, n))
        P = scipy_csr(chart.projection)
        curvature = chart.curvature(r)
        K = _canonical(P.T @ scipy_csr(raw) @ P + scipy_csr(curvature))
        reduced, column = P.T @ r, P.T @ g
        return BlockActions(chart, specialized, trials, real_array(r, r.shape), raw,
                            curvature, real_array(reduced, reduced.shape), K,
                            real_array(column, column.shape))

    def _sparse_actions(self, actions):
        return SparseMixedActions(actions.raw_chart_derivative, actions.reduced_chart_derivative,
                                  actions.reduced_residual, actions.parameter_column)

    def _check_rank(self, actions):
        # Deliberately retain the R36 SVD gate at publication. Do not substitute
        # a weaker pivot-only rank criterion. Dense allocation is final-only.
        super()._check_rank(replace(actions, reduced_chart_derivative=(
            actions.reduced_chart_derivative.to_dense()
        )))
