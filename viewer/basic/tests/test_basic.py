"""Offline input drawing examples. Run with unittest discovery."""

import json
import unittest
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

from structdesign_view_basic.drawing import draw
from structdesign_view_basic.reader import read

EX = Path(__file__).resolve().parents[1] / "examples"


def sample(name="elastic", **changes):
    obj = json.loads((EX / f"{name}.json").read_bytes())
    return json.dumps({**obj, **changes}).encode()


class DrawingTests(unittest.TestCase):
    def test_product_marks(self):
        header = draw(sample("elastic"))[0].split("</header>", 1)[0]
        self.assertIn('data-viewer="sdpy"', header)
        self.assertEqual(header.count("<svg "), 1)

    def test_other_product(self):
        with self.assertRaises(ValueError):
            draw(sample(profile="fdpy"))
        with self.assertRaises(ValueError):
            draw(sample(results=[1, 2]))

    def test_elastic(self):
        data = sample()
        values, _, problems = read(data)
        self.assertFalse(problems)
        self.assertEqual(
            [values[k] for k in ("span", "position", "fy", "E", "area", "I")],
            [6000, 3000, -12000, 200000000000, Decimal("0.01"), Decimal("0.000225")],
        )
        html, n = draw(data)
        self.assertEqual(n, 0)
        for label in (
            "탄성 단순보",
            "Elastic beam",
            "6 m",
            "6000 mm",
            "-12 kN",
            "-12000 N",
            sha256(data).hexdigest(),
        ):
            self.assertIn(label, html)
        self.assertNotIn("<script", html)
        self.assertNotIn("data-face=", html)

    def test_bad_input(self):
        for data in (
            b"[]",
            b"{",
            b'{"profile":true}',
            b'{"a":1,"a":2}',
            b'{"x":NaN}',
            b" " * 32769,
            sample(other="ignored"),
        ):
            with self.subTest(data=data[:12]), self.assertRaises(ValueError):
                draw(data)

    def test_location(self):
        for name, key, bad, group in [
            ("elastic", "span", False, "span"),
            ("elastic", "position", "1 m", "load"),
            ("elastic", "fx", 3, "load"),
            ("elastic", "fy", "<script>alert(1)</script>", "load"),
            ("elastic", "left_y", "free", "left"),
            ("elastic", "right_x", "blocked", "right"),
            ("elastic", "E", "0 GPa", "section"),
        ]:
            with self.subTest(field=key):
                html, n = draw(sample(name, **{key: bad}))
                self.assertGreater(n, 0)
                self.assertIn(f'href="#{group}"', html)
                self.assertIn(f"/{key}</code>", html)
                self.assertNotIn("<script", html)
                if group in ("load", "span"):
                    self.assertNotIn("data-force=", html)
