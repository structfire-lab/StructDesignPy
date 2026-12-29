"""Geometry, input boundary and offline asset checks for a single bay."""

import json
import math
import re
import unittest
from base64 import b64encode
from hashlib import sha256
from pathlib import Path

from structdesign_view_basic.bay import bay_page, read_bay
from structdesign_view_basic.drawing import draw
from structdesign_view_basic.series import read_series

EX = Path(__file__).resolve().parents[1] / "examples"
BAY = (EX / "bay.json").read_bytes()


def changed(path, value):
    data = json.loads(BAY)
    fields = path.split("/")
    entry = data
    for key in fields[:-1]:
        entry = entry[key]
    entry[fields[-1]] = value
    return json.dumps(data).encode()


class BayTests(unittest.TestCase):
    def test_read(self):
        s = read_bay(BAY)
        self.assertEqual(s["digest"], sha256(BAY).hexdigest())
        self.assertEqual(s["bounds"], [[0, 6], [0, 4], [0, 3.6]])
        self.assertEqual(sum(map(len, s["restraints"].values())), 20)
        self.assertEqual(s["restraints"]["D"], ["UY", "UZ"])
        self.assertEqual(s["members"]["AE"]["length"], 3.6)
        self.assertEqual(s["members"]["EF"]["length"], 6)
        self.assertEqual(s["members"]["AE"]["axes"], [[0, 0, 1], [0, -1, 0], [1, 0, 0]])
        self.assertEqual(read_bay(changed("restraints", {}))["restraints"], {})

    def test_right_hand(self):
        for angle in (-180, -90, 0, 30, 90, 180):
            s = read_bay(changed("members/EF/roll_deg", angle))
            for m in s["members"].values():
                x, y, z = m["axes"]
                self.assertEqual(
                    math.dist(s["nodes"][m["i"]], s["nodes"][m["j"]]), m["length"]
                )
                for v in (x, y, z):
                    self.assertAlmostEqual(math.hypot(*v), 1)
                for k in range(3):
                    a, b = (k + 1) % 3, (k + 2) % 3
                    self.assertAlmostEqual(x[a] * y[b] - x[b] * y[a], z[k])
            self.assertAlmostEqual(
                s["members"]["EF"]["axes"][1][2], math.sin(math.radians(angle))
            )
        e = read_bay(changed("members/EF", {"i": "F", "j": "E", "roll_deg": 0}))[
            "members"
        ]["EF"]
        self.assertEqual(e["axes"], [[-1, 0, 0], [0, -1, 0], [0, 0, 1]])

    def test_mm(self):
        obj = json.loads(BAY)
        obj["unit"] = "mm"
        obj["nodes"] = {k: [v * 1000 for v in xyz] for k, xyz in obj["nodes"].items()}
        a = read_bay(BAY)
        b = read_bay(json.dumps(obj).encode())
        for key in ("nodes", "members", "restraints", "bounds"):
            self.assertEqual(a[key], b[key])

    def test_reject(self):
        items = [
            ("unit", "ft"),
            ("profile", "other"),
            ("nodes/X", [0, 0, 1]),
            ("nodes/H", [0, 4, 0]),
            ("nodes/A", [True, 0, 0]),
            ("nodes/A", [0, 0, float("nan")]),
            ("nodes/H", [0, 4, 7]),
            ("nodes/A", [0, "0", 0]),
            ("members/EF/i", "X"),
            ("members/EF/j", "G"),
            ("members/EF/j", "H"),
            ("members/EF/j", "E"),
            ("members/EF/roll_deg", False),
            ("members/EF/roll_deg", 181),
            ("members/EF/extra", 0),
            ("members", {}),
            ("restraints/D", ["UZ", "UZ"]),
            ("restraints/D", ["UX", 1]),
            ("restraints/A", []),
            ("restraints/E", ["UX"]),
            ("restraints/X", ["UZ"]),
            ("restraints/D", ["XY"]),
            ("members/<tag>", {}),
            ("unknown", {}),
        ]
        for path, value in items:
            with self.subTest(path=path), self.assertRaises(ValueError):
                bay_page(changed(path, value))
        with self.assertRaisesRegex(ValueError, "/members/EF/j"):
            read_bay(changed("members/EF/j", "missing"))
        with self.assertRaises(ValueError):
            read_bay(BAY.replace(b'"unit":', b'"unit":"mm","unit":'))

    def test_modes(self):
        for example in EX.glob("*.json"):
            if example.name != "bay.json":
                with self.assertRaises(ValueError):
                    read_bay(example.read_bytes())
        for parser in (draw, read_series):
            with self.assertRaises(ValueError):
                parser(BAY)

    def test_pins(self):
        html = bay_page(BAY).decode()
        self.assertIn("default-src 'none'", html)
        for tag in ("script", "style"):
            blocks = re.findall(f"<{tag}>(.*?)</{tag}>", html, re.DOTALL)
            self.assertEqual(len(blocks), 1)
            digest = b64encode(sha256(blocks[0].encode()).digest()).decode()
            self.assertIn(f"{tag}-src 'sha256-{digest}'", html)
        for token in ("unsafe-inline", "unsafe-eval", "<script src", "fetch("):
            self.assertNotIn(token, html)
