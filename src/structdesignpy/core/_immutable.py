"""Internal helpers for immutable NumPy snapshots."""

import numpy as np


def _immutable_array(values: object, dtype: np.dtype) -> np.ndarray:
    """Copy an array onto an immutable bytes buffer.

    Unlike an owning ndarray with WRITEABLE=False, the returned array cannot
    have its WRITEABLE flag re-enabled because its ultimate buffer is bytes.
    """
    owned = np.array(values, dtype=dtype, copy=True, order="C")
    if owned.dtype.hasobject:
        raise TypeError("immutable snapshots do not support object dtype")
    payload = owned.tobytes(order="C")
    return np.frombuffer(payload, dtype=owned.dtype).reshape(owned.shape)
