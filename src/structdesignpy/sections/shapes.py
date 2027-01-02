"""Section geometry for H, solid rectangle and hollow rectangle outlines.

The depth lies along the local y axis and the width along the local z axis, both measured
from the centroid of the outline. Bending of a member in the XY plane strains the depth.
Rows divide the depth and columns the width. Lengths are in m.

The shape gives geometry only. It holds no strength, no stresses from rolling or welding and
no check of a design standard or local buckling. See docs/theory.html.
"""

import math
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from ..core.element_inputs import exact_real
from .fiber_geometry import FiberLayout3D

# Default geometric discretization.
STEEL_ROWS = 40


@dataclass(frozen=True, slots=True)
class SectionProperties:
    """Area, first and second moments about the centroid of the outline, depth along y."""

    area_m2: float
    Sz_m3: float
    Sy_m3: float
    Iz_m4: float
    Iy_m4: float


@dataclass(frozen=True, slots=True, eq=False)
class FiberShape:
    """Fibers of one shape, the names of its materials and the exact properties of each."""

    layout: FiberLayout3D
    materials: tuple[str, ...]
    exact: MappingProxyType
    rows: int
    columns: int | None

    def fiber_properties(self, material: str) -> SectionProperties:
        """The same properties as in exact, summed over the fibers of one material."""
        chosen = self.layout.material_index == self.materials.index(material)
        y, z = self.layout.centroid_loc_yz_m[chosen].T
        return _summed(self.layout.area_m2[chosen], y, z)


def _summed(area, y, z):
    return SectionProperties(*(math.fsum(area * w) for w in (np.ones(len(y)), y, z, y * y, z * z)))


@dataclass(frozen=True, slots=True)
class _Patch:
    """Rectangle of one material."""

    material: str
    y0: float
    y1: float
    z0: float
    z1: float

    def exact(self):
        b, d = self.z1 - self.z0, self.y1 - self.y0
        y, z, a = (self.y0 + self.y1) / 2, (self.z0 + self.z1) / 2, b * d
        return np.array([a, a * y, a * z, a * (y * y + d * d / 12), a * (z * z + b * b / 12)])


def _length(value, name, *, zero=False):
    value = exact_real(value, name)
    if not math.isfinite(value) or value < 0 or (value == 0 and not zero):
        raise ValueError(f"{name} must be {'nonnegative' if zero else 'positive'} and finite")
    return value


def rectangle_properties(depth_m, width_m):
    """Centroidal properties of a solid rectangle, depth along local y."""
    d = _length(depth_m, "depth_m")
    b = _length(width_m, "width_m")
    return SectionProperties(b * d, 0., 0., b * d**3 / 12, d * b**3 / 12)


def box_properties(depth_m, width_m, thickness_m):
    """Uniform hollow rectangle with sharp corners and outer dimensions in m."""
    d = _length(depth_m, "depth_m")
    b = _length(width_m, "width_m")
    t = _length(thickness_m, "thickness_m")
    if 2 * t >= min(b, d):
        raise ValueError("box must have a positive inner width and depth")
    # Two full flanges plus the clear webs avoid subtracting nearly equal moments.
    flange = rectangle_properties(t, b)
    web = rectangle_properties(d - 2 * t, t)
    iz = flange.Iz_m4 + web.Iz_m4 + flange.area_m2 * ((d - t) / 2)**2
    iy = flange.Iy_m4 + web.Iy_m4 + web.area_m2 * ((b - t) / 2)**2
    return SectionProperties(2 * (flange.area_m2 + web.area_m2), 0., 0., 2 * iz, 2 * iy)


def _count(value, name):
    if type(value) is not int or not 2 <= value <= 1000:
        raise ValueError(f"{name} must be an integer between 2 and 1000")
    return value


def _cuts(low, high, size):
    """Equal parts not longer than size. A part symmetric about zero gets a cut at zero."""
    count = max(1, math.ceil((high - low) / size * (1 - 1e-12)))
    if low == -high:
        half = np.linspace(0.0, high, (count + 1) // 2 + 1)
        return np.concatenate((-half[:0:-1], half))
    return np.linspace(low, high, count + 1)


def _cells(patch, height, breadth):
    y = _cuts(patch.y0, patch.y1, height)
    z = np.array([patch.z0, patch.z1]) if breadth is None else _cuts(patch.z0, patch.z1, breadth)
    area = np.outer(np.diff(y), np.diff(z)).ravel()
    yc, zc = np.meshgrid((y[:-1] + y[1:]) / 2, (z[:-1] + z[1:]) / 2, indexing="ij")
    return area, yc.ravel(), zc.ravel()


def _shape(patches, depth, width, rows, columns, *, points=(), point_inertia=0.0):
    """Cells of all patches and single fibers (material, area, y, z)."""
    rows = _count(rows, "rows")
    breadth = None if columns is None else width / _count(columns, "columns")
    names = tuple(dict.fromkeys(p.material for p in patches))
    exact = {name: np.zeros(5) for name in names}
    fibers = {name: {} for name in names}

    def add(material, area, y, z):
        for a, p, q in zip(area, y, z, strict=True):
            key = (float(p), 0.0 if columns is None else float(q))
            fibers[material][key] = fibers[material].get(key, 0.0) + float(a)

    for patch in patches:
        exact[patch.material] += patch.exact()
        add(patch.material, *_cells(patch, depth / rows, breadth))
    for material, area, y, z in points:
        exact[material] += area * np.array([1.0, y, z, y * y, z * z])
        exact[material][3:] += point_inertia
        add(material, [area], [y], [z])

    ids, points_yz, areas, index = [], [], [], []
    for i, name in enumerate(names):
        for k, (key, a) in enumerate(sorted(fibers[name].items())):
            ids.append(f"{name}_{k:04d}")
            points_yz.append(key)
            areas.append(a)
            index.append(i)
    n = len(ids)
    layout = FiberLayout3D(
        tuple(ids),
        np.arange(n, dtype=np.int64),
        np.array(points_yz, dtype=np.float64),
        np.array(areas, dtype=np.float64),
        np.array(index, dtype=np.int64),
    )
    properties = {k: SectionProperties(*(float(v) for v in e)) for k, e in exact.items()}
    return FiberShape(layout, names, MappingProxyType(properties), rows, columns)


def h_shape(
    depth_m, width_m, web_m, flange_m, *, fillet_m=0.0, rows=STEEL_ROWS, columns=None
) -> FiberShape:
    """Doubly symmetric H of one material, "steel". The flanges are normal to the depth.

    fillet_m is the root radius of a rolled shape. columns=None gives a planar section.
    """
    h, b = _length(depth_m, "depth_m"), _length(width_m, "width_m")
    tw, tf = _length(web_m, "web_m"), _length(flange_m, "flange_m")
    r = _length(fillet_m, "fillet_m", zero=True)
    clear = h / 2 - tf
    if clear <= 0 or tw >= b or r > clear or tw / 2 + r > b / 2:
        raise ValueError("web, flanges and fillets do not fit into the depth and width")
    patches = [
        _Patch("steel", -h / 2, -clear, -b / 2, b / 2),
        _Patch("steel", clear, h / 2, -b / 2, b / 2),
        _Patch("steel", -clear, clear, -tw / 2, tw / 2),
    ]
    # Area between two tangents of a quarter circle, and its centroid from the corner.
    area, edge = (1 - math.pi / 4) * r * r, r * (10 - 3 * math.pi) / (12 - 3 * math.pi)
    points = [
        ("steel", area, i * (clear - edge), j * (tw / 2 + edge)) for i in (-1, 1) for j in (-1, 1)
    ]
    # Reference properties only. Subtract a quarter disk from the r by r
    # corner, then shift from the tangent to the fillet centroid.
    own = (1 - 5 * math.pi / 16) * r**4 - area * edge**2
    return _shape(
        patches, h, b, rows, columns, points=points if r else (), point_inertia=own
    )
