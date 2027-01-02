"""Single-series checks with no dependency on graphics software."""

import json
import unittest
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree

from structdesign_view_basic.plot import BOTTOM, LEFT, RIGHT, TOP, scene, svg
from structdesign_view_basic.series import read_series
from structdesign_view_basic.web import page

EX = Path(__file__).resolve().parents[1] / "examples"
DISP = (EX / "displacement.json").read_bytes()


def change(data=DISP, **fields):
    return json.dumps({**json.loads(data), **fields}).encode()


class SeriesTests(unittest.TestCase):
    def test_time_and_sign(self):
        s = read_series(DISP)
        self.assertEqual(s.digest, sha256(DISP).hexdigest())
        self.assertEqual(s.samples[8], (195, Decimal("-9.27")))
        alt = s.display(True)
        self.assertEqual(alt.samples[8], (Decimal("3.25"), Decimal("-0.00927")))
        self.assertEqual(alt.display(False).samples, s.samples)
        self.assertEqual(s.samples[14], (330, Decimal("0.81")))
        self.assertEqual(s.component, "UY")

    def test_true_intervals(self):
        s = read_series(change(samples=[[2, 1], [3, 0], [6, -1]]))
        a, b, c = scene(s, "en").findall("circle")
        self.assertEqual(float(b.get("cx")), LEFT + (RIGHT - LEFT) / 4)
        self.assertLess(float(a.get("cy")), float(c.get("cy")))
        self.assertEqual(float(b.get("cy")), (TOP + BOTTOM) / 2)

    def test_constant(self):
        for value in (0, 12, -12):
            with self.subTest(value=value):
                s = read_series(change(samples=[[0, value], [1, value]]))
                points = scene(s, "ko").findall("circle")
                self.assertEqual(points[0].get("cy"), points[1].get("cy"))

    def test_no_script(self):
        s = read_series(DISP)
        html = page(s, "both", False, False)
        header, main = html.split(b"</header>", 1)
        self.assertIn(b'data-viewer="sdpy"', header)
        self.assertEqual(main.count(b"<svg "), 6)
        self.assertNotIn(b"<script", html)
        self.assertEqual(html.count(b"download="), 6)
        self.assertNotIn(b"image/png", html)
        xml = ElementTree.fromstring(svg(scene(s.display(False), "both")))
        self.assertEqual(len(xml.findall("{*}circle")), len(s.samples))
        self.assertIn("변위", xml.get("aria-label"))

    def test_reject_fields(self):
        for invalid in (
            change(unit="K"),
            change(quantity="temperature", unit="degC"),
            change(time_unit="hr"),
            change(point="<bad>"),
            change(source="unknown"),
            change(component="RZ"),
            DISP.replace(b'"point"', b'"point":1,"point"'),
            b"{}",
            b" " * 32769,
        ):
            with self.subTest(case=invalid[:64]), self.assertRaises(ValueError):
                read_series(invalid)

    def test_reject_samples(self):
        for pair in (
            [0, 1],
            [-1, 1],
            [1, False],
            [True, 1],
            [1, None],
            [1, "1"],
            [1],
            [1, 2, 3],
            [1, 1e-20],
            [1, 1e20],
            [1, float("inf")],
            [1, float("nan")],
            None,
        ):
            with (
                self.subTest(row=pair),
                self.assertRaisesRegex(ValueError, "/samples/1"),
            ):
                read_series(change(samples=[[0, 0], pair]))
        for times in ([], [[1, 0]], [[1, 0], [0, 0]], [[k, 0] for k in range(513)]):
            with self.assertRaises(ValueError):
                read_series(change(samples=times))
