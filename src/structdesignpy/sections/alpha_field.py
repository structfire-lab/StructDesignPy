"""Explicit physical P1 warping field quadrature for independent-alpha research.

Reference pole is the supplied shear centre; c [m²], gradient [m]. This is a
quadrature adapter, not a mesh generator, warping PDE or catalog qualification.
"""

import hashlib
import json
from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss

from ..core.element_inputs import real_array
from .fiber_geometry import FiberLayout3D


@dataclass(frozen=True, slots=True, eq=False, init=False)
class AlphaField:
    """Ordered c and grad(c), independently bound to the fibre geometry."""

    layout: FiberLayout3D
    source_id: str
    identity: str
    _c: bytes
    _gradient: bytes

    def __init__(self, layout, coefficients_m2, gradient_m, *, source_id, pole):
        if type(layout) is not FiberLayout3D or pole != "SHEAR_CENTER":
            raise ValueError("explicit shear-centre ordered fibre layout required")
        if type(source_id) is not str or not source_id.strip() or "\0" in source_id:
            raise ValueError("explicit field source required")
        n = len(layout.fiber_id)
        c = real_array(coefficients_m2, (n,))
        g = real_array(gradient_m, (n, 2))
        area = layout.area_m2
        # Nonzero field and gradient; zero-warping closed-section model is separate.
        with np.errstate(over="ignore", invalid="ignore"):
            moments = np.array([area @ c**2, area @ np.sum(g**2, axis=1)])
        if not np.isfinite(moments).all() or np.any(moments <= 0):
            raise ValueError("nonzero independent warping field and gradient required")
        payload = {
            "kind": "INDEPENDENT_ALPHA_PHYSICAL_PLUS_C", "pole": pole,
            "ids": layout.fiber_id, "source_ids": layout.source_fiber_id.tobytes().hex(),
            "yz": layout.centroid_loc_yz_m.tobytes().hex(), "area": area.tobytes().hex(),
            "mapping": layout.material_index.tobytes().hex(),
            "c": c.tobytes().hex(), "gradient": g.tobytes().hex(),
        }
        identity = hashlib.sha256(json.dumps(
            payload, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")).hexdigest()
        for name, value in (("layout", layout), ("source_id", source_id),
                            ("identity", identity), ("_c", c.tobytes()),
                            ("_gradient", g.tobytes())):
            object.__setattr__(self, name, value)

    @property
    def coefficients_m2(self):
        return np.frombuffer(self._c, dtype=np.float64)

    @property
    def gradient_m(self):
        return np.frombuffer(self._gradient, dtype=np.float64).reshape(-1, 2)


def p1_alpha_field(points_yz_m, triangles, coefficient_m2, material_index, *, source_id, pole):
    """Duffy 3x3 triangle rule, exact through degree four for P1 fields.

    Input points and c already refer to the physical shear centre; ordered
    triangle IDs and material indices are caller supplied. No overlap/topology
    certification, no gauge adjustment, no stiffness rescaling.
    """
    points = np.asarray(points_yz_m)
    tri = np.asarray(triangles)
    mapping = np.asarray(material_index)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
        raise ValueError("explicit (n,2) vertices required")
    points = real_array(points, points.shape)
    c = real_array(coefficient_m2, (len(points),))
    if (tri.ndim != 2 or tri.shape[1] != 3 or not len(tri)
            or tri.dtype.kind not in "iu" or np.any(tri < 0) or np.any(tri >= len(points))
            or mapping.shape != (len(tri),) or mapping.dtype.kind not in "iu"
            or np.any(mapping < 0) or np.any(mapping > np.iinfo(np.int64).max)):
        raise ValueError("ordered triangles and one material index per triangle required")
    if len({tuple(sorted(row)) for row in tri.tolist()}) != len(tri):
        raise ValueError("duplicate triangle")
    xy = points[tri]
    a, b = xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]
    det = a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0]
    if not np.isfinite(det).all() or np.any(det <= 0):
        raise ValueError("positive oriented triangle required")
    grad = np.stack((xy[:, [1, 2, 0], 1] - xy[:, [2, 0, 1], 1],
                     xy[:, [2, 0, 1], 0] - xy[:, [1, 2, 0], 0]), axis=-1)
    grad /= det[:, None, None]
    xi, w = leggauss(3)
    xi, w = (xi+1)/2, w/2
    shape = np.array([[1-u, u*(1-v), u*v] for u in xi for v in xi])
    weight = np.array([u*wu*wv for u, wu in zip(xi, w, strict=True) for wv in w])
    yz = np.einsum("qi,tij->tqj", shape, xy).reshape(-1, 2)
    values = (c[tri] @ shape.T).ravel()
    gradients = np.repeat(np.einsum("ti,tij->tj", c[tri], grad), 9, axis=0)
    ids = tuple(f"triangle:{i}:gauss:{j}" for i in range(len(tri)) for j in range(9))
    layout = FiberLayout3D(ids, np.arange(len(ids), dtype=np.int64), yz,
                           (det[:, None]*weight).ravel(),
                           np.repeat(mapping.astype(np.int64), 9))
    return AlphaField(layout, values, gradients, source_id=source_id, pole=pole)
