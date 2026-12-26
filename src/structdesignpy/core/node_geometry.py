"""Authoritative reference coordinates shared by linear and spatial models."""

from collections.abc import Iterable, Mapping
from types import MappingProxyType

import numpy as np

from ..core.element_inputs import real_array


def bind_node_geometry(
    node_ids: Iterable[str] | Mapping[str, object],
    endpoints: Iterable[tuple[tuple[str, ...], object]],
) -> Mapping[str, tuple[float, float, float]]:
    """Normalize XY to XYZ at z=0 and reject conflicting physical node coordinates."""
    coordinates = {}

    def register(node, point):
        shape = np.shape(point)
        if shape not in ((2,), (3,)):
            raise ValueError(f"invalid reference coordinate for node {node!r}")
        values = tuple(map(float, real_array(point, shape)))
        xyz = (*values, 0.0) if shape == (2,) else values
        previous = coordinates.setdefault(node, xyz)
        if previous != xyz:
            raise ValueError(f"conflicting reference coordinates for node {node!r}")

    if isinstance(node_ids, Mapping):
        for node, point in node_ids.items():
            register(node, point)
    for nodes, points in endpoints:
        for node, point in zip(nodes, points, strict=True):
            register(node, point)
    return MappingProxyType(coordinates)


def registered_offset(
    coordinates: Mapping[str, tuple], master, slave, offset_m
) -> np.ndarray:
    """Check an explicit arm against both independently registered node coordinates."""
    arm = real_array(offset_m, (3,))
    if master not in coordinates or slave not in coordinates:
        raise ValueError("link requires registered master and slave coordinates")
    with np.errstate(over="ignore"):
        expected = np.asarray(coordinates[master]) + arm
    if not np.array_equal(expected, coordinates[slave]):
        raise ValueError("registered link offset does not match the node coordinates")
    return arm
