"""Re-admit the mixed configuration at the public installed boundary.

The original dense builder is used once, not during Newton iteration. This is
validation of a caller configuration, not an authenticated Modeler authority.
"""
from types import MappingProxyType

import numpy as np

from structdesignpy.core.dof import Dof
from structdesignpy.constraints.warping_owner import CoordinateKey

from .coordinate_graph import CoordinateGraph
from .finite_constraint_chart import FiniteConstraintChart


def validate_anchor(anchor):
    """Require the original graph builder plus the mechanical-only extension shape."""
    if type(anchor) is not FiniteConstraintChart:
        raise ValueError('exact finite constraint chart required')
    graph = anchor.graph
    if (type(graph) is not CoordinateGraph or type(graph.keys) is not tuple
            or type(graph.free_keys) is not tuple or type(graph.members) is not tuple
            or type(graph.witnesses) is not tuple
            or type(graph.member_indices) is not MappingProxyType
            or len(set(graph.keys)) != len(graph.keys)
            or len(set(graph.free_keys)) != len(graph.free_keys)
            or not set(graph.free_keys) <= set(graph.keys)):
        raise ValueError('invalid mixed graph roster')
    n, m = len(graph.keys), len(graph.free_keys)
    for array, shape in ((graph.projection, (n, m)), (graph.offset, (n,))):
        if (type(array) is not np.ndarray or array.shape != shape
                or array.dtype != np.float64 or array.flags.writeable
                or not np.isfinite(array).all()):
            raise ValueError('invalid or mutable mixed graph array')
    specialized = tuple(dict.fromkeys(k for member in graph.members for k in member.keys))
    if graph.keys[:len(specialized)] != specialized:
        raise ValueError('mixed specialized coordinate order differs')
    prescribed = {key: graph.offset[i] for i, key in enumerate(specialized)
                  if not np.any(graph.projection[i])}
    core = CoordinateGraph.build(graph.members, graph.witnesses, prescribed)
    nc, mc = len(core.keys), len(core.free_keys)
    if (graph.free_keys[:mc] != core.free_keys or graph.member_indices != core.member_indices
            or not np.array_equal(graph.projection[:nc, :mc], core.projection)
            or np.any(graph.projection[:nc, mc:])
            or not np.array_equal(graph.offset[:nc], core.offset)):
        raise ValueError('mixed specialized projection or scatter differs')
    extras = graph.keys[nc:]
    nodes = tuple(dict.fromkeys(k.node_id for k in extras))
    mechanical = tuple(d for d in Dof if d is not Dof.W)
    if (set(nodes) & {k.node_id for k in specialized}
            or extras != tuple(CoordinateKey(node, d) for node in nodes for d in mechanical)
            or np.any(graph.offset[nc:]) or np.any(graph.projection[nc:, :mc])):
        raise ValueError('invalid mechanical-only graph extension')
    free = graph.free_keys[mc:]
    if free != tuple(k for k in extras if k in free):
        raise ValueError('invalid mechanical-only free roster')
    expected = np.zeros((len(extras), len(free)))
    for j, key in enumerate(free):
        expected[extras.index(key), j] = 1.
    if not np.array_equal(graph.projection[nc:, mc:], expected):
        raise ValueError('invalid mechanical-only projection')
    if (type(anchor.poses) is not MappingProxyType or type(anchor.scalar_values) is not MappingProxyType
            or type(anchor.node_indices) is not MappingProxyType or type(anchor.edges) is not tuple):
        raise ValueError('mutable mixed anchor configuration')
    rebuilt = FiniteConstraintChart.build(graph, anchor.chart_id, anchor.poses,
                                           anchor.scalar_values, anchor.edges)
    if rebuilt.free_keys != anchor.free_keys or rebuilt.node_indices != anchor.node_indices:
        raise ValueError('mixed anchor coordinate roster differs')
    for name in ('projection', 'root_projection', 'mapping_hessians'):
        actual = getattr(anchor, name)
        if (type(actual) is not np.ndarray or actual.flags.writeable
                or not np.array_equal(actual, getattr(rebuilt, name))):
            raise ValueError('mixed anchor projection or curvature differs')
    return rebuilt
