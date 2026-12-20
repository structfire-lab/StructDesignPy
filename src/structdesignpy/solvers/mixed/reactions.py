"""Mechanical reaction recovery on an accepted one-level mixed chart.

W ties have their own virtual-work space; this does not identify individual
warping multipliers. No material evaluation or new equilibrium is performed.
"""
import numpy as np
from scipy.sparse import csr_matrix

from structdesignpy.core.dof import Dof

from .results import equilibrium_body
from .sparse_constraints import scipy_csr

SCHEMA = 'fireexchange.mixed-mechanical-reactions/0.1'


def equilibrium_and_reactions(session, point, *, run_id):
    """Return detached equilibrium and mechanical reactions under one lock."""
    with session._lock:
        eq = equilibrium_body(session, point, run_id=run_id)
        chart = point.chart
        keys = chart.graph.keys
        raw = point.actions.raw_residual
        slaves = {e.slave for e in chart.edges}
        retained = [i for i, k in enumerate(keys) if k.dof is not Dof.W
                    and k.node_id not in slaves]
        columns = {i: j for j, i in enumerate(retained)}
        rows, cols, values = list(retained), list(range(len(retained))), [1.] * len(retained)
        links = []
        mechanical = [i for i, k in enumerate(keys) if k.dof is not Dof.W]
        for edge in chart.edges:
            master, slave = chart.node_indices[edge.master], chart.node_indices[edge.slave]
            kin = edge.link.kinematics(chart.poses[edge.master])
            if kin.slave_pose != chart.poses[edge.slave]:
                raise ValueError('accepted rigid slave pose mismatch')
            jac = kin.jacobian
            for i, j in zip(*np.nonzero(jac), strict=True):
                rows.append(slave[i])
                cols.append(columns[master[j]])
                values.append(jac[i, j])
            action = raw[list(slave)]
            links.append(dict(master=edge.master, slave=edge.slave,
                              reference_offset_m=list(edge.link.reference_offset_m),
                              relative_rotation_rows=[list(r) for r in
                                                      edge.link.relative_rotation_rows],
                              current_offset_m=list(kin.current_offset_m),
                              slave_constraint_action=action.tolist(),
                              master_constraint_action=(-(jac.T @ action)).tolist()))
        transfer = csr_matrix((values, (rows, cols)), shape=(len(keys), len(retained)))
        net = transfer.T @ raw
        free = set(eq['free_indices'])
        # Mechanical coordinates are untied except for the one-level rigid links.
        # Prove that the actual chart's mechanical columns have the same projection.
        P = scipy_csr(chart.projection)
        for j, k in enumerate(chart.free_keys):
            i = keys.index(k)
            if k.dof is Dof.W:
                if P[mechanical, j].nnz:
                    raise ValueError('mechanical/W coupling unsupported')
            elif ((P[:, j] - transfer[:, columns[i]]).nnz
                  or net[columns[i]] != eq['reduced_net'][j]):
                raise ValueError('mechanical projection or reduced residual mismatch')
        reactions = dict(
            schema=SCHEMA, status='RESEARCH_RESULT_NOT_EXECUTION_ADMISSION',
            high_temperature='LOCKED', run_id=eq['run_id'], chart_id=eq['chart_id'],
            generation=eq['generation'], factor=eq['factor'], rigid_links=links,
            retained_mechanical_indices=retained, retained_mechanical_net=net.tolist(),
            support_reactions=[dict(index=i, value=float(net[columns[i]]))
                               for i in retained if i not in free],
            warping_recovery='RAW_ONLY_NO_INDIVIDUAL_W_REACTIONS',
        )
        return dict(equilibrium=eq, reactions=reactions)


def reaction_body(session, point, *, run_id):
    """Return the mechanical side of the current accepted result."""
    return equilibrium_and_reactions(session, point, run_id=run_id)['reactions']
