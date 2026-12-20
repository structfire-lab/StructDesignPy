"""Numeric boundaries used by the generic linear element library."""

from math import isfinite

import numpy as np

from structdesignpy.core._immutable import _immutable_array
from .errors import InputError


def real_array(value: object, shape: tuple[int, ...]) -> np.ndarray:
    """Copy a finite real numeric array onto immutable float64 backing."""
    raw = np.asarray(value)
    if raw.shape != shape or raw.dtype.kind not in "fiu":
        raise ValueError(f"expected real numeric array of shape {shape}")
    result = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite array")
    return _immutable_array(result, np.float64)


def exact_real(value: object, field: str) -> float:
    """GEN scalar contract: finite binary64 or exactly representable integer."""
    if isinstance(value, (bool, np.bool_)) or not (
        type(value) in (float, np.float64) or isinstance(value, (int, np.integer))
    ):
        raise InputError(
            "INVALID_REAL", "validate", "float64 or exact integer scalar required", field=field
        )
    try:
        number = float(value)
    except (OverflowError, ValueError) as exc:
        raise InputError(
            "INVALID_REAL", "validate", "scalar conversion overflow", field=field
        ) from exc
    if not isfinite(number):
        raise InputError("INVALID_REAL", "validate", "finite scalar required", field=field)
    if isinstance(value, (int, np.integer)) and int(number) != int(value):
        raise InputError(
            "INVALID_REAL", "validate", "integer loses precision in float64", field=field
        )
    return number
