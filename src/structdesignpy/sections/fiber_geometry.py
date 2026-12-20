"""Shared ordered fibre geometry and the existing [1, z, -y] section operators."""

import sys
from dataclasses import dataclass

import numpy as np

from ..core.errors import InputError, NumericalFailure


def reject(code, field, detail):
    raise InputError(code, "validate", detail, field=field)


def _vector(value, dtype, n, name):
    if isinstance(value, (int, float, np.number)):
        reject("INVALID_SHAPE", name, "scalar supplied instead of point array")
    if type(value) is not np.ndarray:
        reject("INVALID_DTYPE", name, f"expected ndarray, got {type(value).__name__}")
    if value.shape != (n,):
        reject("INVALID_SHAPE", name, f"expected nonempty length {n}")
    if sys.byteorder != "little" or value.dtype != dtype:
        reject("INVALID_DTYPE", name, f"expected native {np.dtype(dtype)}")
    return value


def validate_finite(value, field):
    bad = np.flatnonzero(~np.isfinite(value))
    if bad.size:
        reject("NONFINITE_INPUT", field, f"nonfinite at index {int(bad[0])}")


@dataclass(frozen=True, slots=True, eq=False, init=False)
class FiberLayout3D:
    """Immutable ordered geometry; rank-deficient 2D limits are deliberately allowed."""

    fiber_id: tuple[str, ...]
    _ids: bytes
    _yz: bytes
    _areas: bytes
    _mapping: bytes

    def __init__(self, fiber_id, source_fiber_id, centroid_loc_yz_m, area_m2, material_index):
        if (
            type(fiber_id) is not tuple
            or not fiber_id
            or any(type(x) is not str or not x or x.strip() != x for x in fiber_id)
            or len(set(fiber_id)) != len(fiber_id)
        ):
            reject("INVALID_ID", "fiber_id", "nonempty unique canonical fiber IDs required")
        n = len(fiber_id)
        ids = _vector(source_fiber_id, np.int64, n, "source_fiber_id")
        if (ids < 0).any() or len(np.unique(ids)) != n:
            reject("INVALID_ID", "source_fiber_id", "nonnegative unique source IDs required")
        yz = centroid_loc_yz_m
        if type(yz) is not np.ndarray or yz.dtype != np.float64 or yz.shape != (n, 2):
            reject("INVALID_SHAPE", "centroid_loc_yz_m", "native float64 (n,2) required")
        validate_finite(yz, "centroid_loc_yz_m")
        area = _vector(area_m2, np.float64, n, "area_m2")
        validate_finite(area, "area_m2")
        mapping = _vector(material_index, np.int64, n, "material_index")
        if (area <= 0).any() or (mapping < 0).any():
            reject("SECTION_GEOMETRY", "layout", "positive areas and nonnegative mapping required")
        for key, value in (
            ("fiber_id", fiber_id),
            ("_ids", ids.tobytes()),
            ("_yz", yz.tobytes()),
            ("_areas", area.tobytes()),
            ("_mapping", mapping.tobytes()),
        ):
            object.__setattr__(self, key, value)

    @property
    def source_fiber_id(self):
        return np.frombuffer(self._ids, dtype=np.int64)

    @property
    def centroid_loc_yz_m(self):
        return np.frombuffer(self._yz, dtype=np.float64).reshape(-1, 2)

    @property
    def area_m2(self):
        return np.frombuffer(self._areas, dtype=np.float64)

    @property
    def material_index(self):
        return np.frombuffer(self._mapping, dtype=np.int64)


def fiber_kinematics(layout: FiberLayout3D, strain_basic):
    y, z = layout.centroid_loc_yz_m.T
    b = np.column_stack((np.ones(len(y)), z, -y))
    with np.errstate(over="ignore", invalid="ignore"):
        strain = b @ strain_basic
    if not np.isfinite(strain).all():
        raise NumericalFailure("NONFINITE_SECTION", "fiber3d", "nonfinite fiber strain")
    return b, strain


def fiber_resultants(layout: FiberLayout3D, b, stress, tangent):
    area = layout.area_m2
    with np.errstate(over="ignore", invalid="ignore"):
        force = b.T @ (area * stress)
        k = None if tangent is None else b.T @ ((area * tangent)[:, None] * b)
    if not np.isfinite(force).all() or (k is not None and not np.isfinite(k).all()):
        raise NumericalFailure("NONFINITE_SECTION", "fiber3d", "nonfinite section result")
    return force, k
