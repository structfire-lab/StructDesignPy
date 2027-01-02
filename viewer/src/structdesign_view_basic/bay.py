"""One explicit rectangular bay. The member basis is undeformed and right-handed."""

import json
import math
import re
from base64 import b64encode
from hashlib import sha256
from html import escape
from importlib.resources import files

from .reader import decode

DOFS = ("UX", "UY", "UZ", "RX", "RY", "RZ")


def _check(ok, path, reason):
    if not ok:
        raise ValueError(f"{path}: {reason}")


def _number(v, path):
    _check(
        type(v) in (float, int) and abs(v) <= 10**9,
        path,
        "expected a finite number within ±1e9",
    )
    return float(v)


def _cross(a, b):
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def _axes(i, j, roll):
    # Each permitted edge has exactly one nonzero delta. Reference +z points
    # toward global Z for beams and global X for columns. Rotate y about x.
    delta = [b - a for a, b in zip(i, j, strict=True)]
    length = math.hypot(*delta)
    x = [v / length for v in delta]
    ref = [1, 0, 0] if x[2] else [0, 0, 1]
    y0 = _cross(ref, x)
    angle = math.radians(roll)
    y = [
        math.cos(angle) * a + math.sin(angle) * b for a, b in zip(y0, ref, strict=True)
    ]
    return length, [x, y, _cross(x, y)]


def _records(obj, key):
    group = obj[key]
    _check(isinstance(group, dict), "/" + key, "expected an ID mapping")
    for name in group:
        _check(
            re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,15}", name), "/" + key, "invalid ID"
        )
    return group


def read_bay(data: bytes) -> dict:
    """Check an explicitly supplied bay. Return coordinates in m and axis rows i to j."""
    try:
        obj = decode(data)
    except ValueError as exc:
        raise ValueError("Invalid document or duplicate key") from exc
    _check(
        set(obj) == {"profile", "unit", "nodes", "members", "restraints"}
        and obj["profile"] == "bay-1",
        "/",
        "expected exactly one bay-1 input",
    )
    _check(obj["unit"] in ("mm", "m"), "/unit", "expected m or mm")
    factor = 1000 if obj["unit"] == "mm" else 1
    raw = _records(obj, "nodes")
    _check(len(raw) == 8, "/nodes", "expected eight corners")
    nodes = {}
    for key, coords in raw.items():
        path = "/nodes/" + key
        _check(type(coords) is list and len(coords) == 3, path, "expected [X,Y,Z]")
        nodes[key] = [_number(v, f"{path}/{a}") / factor for a, v in enumerate(coords)]
    _check(len({tuple(v) for v in nodes.values()}) == 8, "/nodes", "coincident corners")
    bounds = []
    for axis in range(3):
        dims = sorted({v[axis] for v in nodes.values()})
        _check(
            len(dims) == 2 and dims[1] - dims[0] >= 1e-6,
            "/nodes",
            "expected two distinct levels per axis (at least 1 µm apart)",
        )
        bounds.append(dims)
    bottom = bounds[2][0]
    edges = set()
    members = {}
    for key, entry in _records(obj, "members").items():
        path = "/members/" + key
        _check(
            type(entry) is dict and set(entry) == {"i", "j", "roll_deg"},
            path,
            "expected i, j and roll_deg",
        )
        for end in ("i", "j"):
            _check(
                type(entry[end]) is str and entry[end] in nodes,
                path + "/" + end,
                "unknown node",
            )
        i, j = entry["i"], entry["j"]
        a, b = nodes[i], nodes[j]
        _check(
            sum(x != y for x, y in zip(a, b, strict=True)) == 1
            and not (a[2] == b[2] == bottom),
            path,
            "expected column or roof edge",
        )
        edge = frozenset((i, j))
        _check(edge not in edges, path, "duplicate member")
        edges.add(edge)
        roll = _number(entry["roll_deg"], path + "/roll_deg")
        _check(abs(roll) <= 180, path + "/roll_deg", "expected degrees in [-180,180]")
        length, axes = _axes(a, b, roll)
        members[key] = {**entry, "length": length, "axes": axes, "column": a[2] != b[2]}
    # Eight distinct permitted edges exhaust the four columns and four roof edges.
    _check(len(edges) == 8, "/members", "expected four columns and four roof beams")
    fixed = {}
    for key, ds in _records(obj, "restraints").items():
        path = "/restraints/" + key
        _check(key in nodes and nodes[key][2] == bottom, path, "expected a base node")
        _check(
            type(ds) is list
            and 1 <= len(ds) <= 6
            and all(v in DOFS for v in ds)
            and len(set(ds)) == len(ds),
            path,
            "expected distinct restrained DOFs",
        )
        fixed[key] = [d for d in DOFS if d in ds]
    return {
        "nodes": nodes,
        "members": members,
        "restraints": fixed,
        "bounds": bounds,
        "unit": obj["unit"],
        "digest": sha256(data).hexdigest(),
    }


def bay_page(data: bytes, lang: str = "both") -> bytes:
    """Render a self-contained read-only document. Only the bundled script may execute."""
    model = read_bay(data)
    _check(lang in ("ko", "en", "both"), "/lang", "unsupported language")
    root = files(__package__)

    def asset(name):
        return root.joinpath(name).read_text(encoding="utf-8")

    script = asset("bay.js")
    style = asset("bay.css")

    def pin(text):
        return b64encode(sha256(text.encode()).digest()).decode("ascii")

    text = (
        asset("bay.html")
        .replace("@SDPY@", asset("sdpy.svg"))
        .replace("@LANG@", lang)
        .replace("@JS_HASH@", pin(script))
        .replace("@CSS_HASH@", pin(style))
    )
    text = text.replace("@STYLE@", style).replace("@SCRIPT@", script)
    return text.replace("@INPUT@", escape(json.dumps(model, allow_nan=False))).encode(
        "utf-8"
    )
