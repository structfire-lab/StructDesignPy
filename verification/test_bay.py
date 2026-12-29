"""Verify all twelve upper joint movements for a single manually defined bay."""
from pathlib import Path
import runpy

import pytest

bay = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/bay.py"))


@pytest.mark.parametrize("axis", ["UZ", "UX"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("sign", [-1, 1])
def test_bay(axis, reverse, sign):
    direction = getattr(bay["D"], axis)
    load = bay["P"]
    ref = bay["check"](False, direction, -load)
    value = bay["check"](reverse, direction, sign * load)
    assert max(abs(x + sign*y) for x, y in zip(ref, value)) < 1e-13
    if axis == "UZ":
        assert value[2] == pytest.approx(sign * 0.000018, abs=1e-14)
    else:
        assert value[0] == pytest.approx(value[6], abs=1e-13)
        assert sign * value[0] > 0
