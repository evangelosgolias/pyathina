"""Numbers worked out by hand for spectra, fits, the console and the files read
(the eleventh hunt, FO): places where no test noticed a wrong sign, constant or
condition."""

from __future__ import annotations

import math
import os
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtWidgets import QApplication

from pyathina import baseline as bl
from pyathina import peak_fit as pf
from pyathina import profile_operations as po
from pyathina import xps_background as xb
from tests.qt_cleanup import dispose
from tests.test_wave_console import _ConsoleCase

LN2 = math.log(2.0)


def setUpModule() -> None:
    global APP
    APP = QApplication.instance() or QApplication([])


class BaselineModelTests(unittest.TestCase):
    """The curves of Baseline, and Auto that finds them."""

    def test_the_curves_at_points_worked_out_by_hand(self) -> None:
        e = math.e
        quarter = 0.5 + math.atan(-1.0) / math.pi  # of an edge, a width before its middle
        for kind, coefficients, values in (
            ("constant", (3.0,), {0.0: 3.0, 0.7: 3.0}),
            ("line", (1.0, 2.0), {0.0: 1.0, 0.25: 1.5, 1.0: 3.0}),
            ("gauss", (10.0, 4.0, 0.5, 0.2), {0.5: 14.0, 0.7: 10.0 + 4.0 / e, 0.1: 10.0 + 4.0 / e**4}),
            ("lor", (10.0, 4.0, 0.5, 0.2), {0.5: 14.0, 0.7: 12.0, 0.9: 10.8}),
            ("sin", (10.0, 4.0, math.pi, math.pi / 2), {0.0: 14.0, 0.5: 10.0, 1.0: 6.0}),
            ("sigmoid", (10.0, 4.0, 0.5, 0.1), {0.5: 12.0, 0.5 + 0.1 * math.log(3.0): 13.0, 0.0: 10.0 + 4.0 / (1 + e**5)}),
            # Two thirds of the step at 0.3, one third 0.1 later, on 10 + 2 t.
            (
                bl.XAS_L23_BASELINE_TYPE, (10.0, 2.0, 6.0, 0.3, 0.1, 0.1),
                {0.3: 10.6 + 4.0 * 0.5 + 2.0 * quarter, 0.4: 10.8 + 4.0 * (1.0 - quarter) + 2.0 * 0.5},
            ),
            ("exp", (10.0, 4.0, LN2), {0.0: 14.0, 1.0: 12.0}),
            ("dblexp", (10.0, 4.0, LN2, 8.0, 2.0 * LN2), {0.0: 22.0, 1.0: 14.0}),
            # Level up to its start at 0.3, then -exp(-t/0.1) + exp(-t/0.2).
            ("dblexp_peak", (10.0, 4.0, 0.1, 0.2, 0.3), {0.1: 10.0, 0.3: 10.0, 0.3 + 0.2 * LN2: 11.0}),
            ("hillequation", (10.0, 14.0, 2.0, 0.5), {0.0: 10.0, 0.5: 12.0, 1.0: 13.2}),
            ("power", (10.0, 4.0, 2.0), {0.5: 11.0, 1.0: 14.0}),
            ("log", (10.0, 4.0), {1.0: 10.0, 1.0 / e: 6.0}),
            ("lognormal", (10.0, 4.0, 0.5, LN2), {0.5: 14.0, 1.0: 10.0 + 4.0 / e, 0.25: 10.0 + 4.0 / e}),
        ):
            with self.subTest(kind=kind):
                found = bl._model_values(kind, list(values), *coefficients)
                np.testing.assert_allclose(found, list(values.values()), rtol=1e-12)

    def test_auto_finds_a_curve_of_its_type_under_peaks(self) -> None:
        # Energies from high to low in growing steps; peaks up, or dips.
        part = np.linspace(0.0, 1.0, 201)
        x = 740.0 - 40.0 * (0.7 * part + 0.3 * part**2)
        t = (x - 700.0) / 40.0
        peaks = 60.0 * np.exp(-(((t - 0.35) / 0.02) ** 2)) + 40.0 * np.exp(-(((t - 0.7) / 0.02) ** 2))
        after = np.clip(t - 0.1, 0.0, None)
        for kind, curve in (
            ("constant", 100.0 + 0.0 * t),
            ("line", 100.0 + 60.0 * t),
            ("gauss", 100.0 + 80.0 * np.exp(-(((t - 0.45) / 0.25) ** 2))),
            ("lor", 100.0 + 80.0 / (1.0 + ((t - 0.45) / 0.2) ** 2)),
            ("sin", 100.0 + 40.0 * np.sin(6.0 * t + 0.5)),
            ("sigmoid", 100.0 + 60.0 / (1.0 + np.exp(-(t - 0.5) / 0.08))),
            ("dblexp", 100.0 + 50.0 * np.exp(-2.0 * t) + 60.0 * np.exp(-12.0 * t)),
            ("dblexp_peak", 100.0 + 80.0 * (np.exp(-after / 0.4) - np.exp(-after / 0.05))),
            ("log", 100.0 + 10.0 * np.log(np.clip(t, 1e-9, None))),
            ("lognormal", 100.0 + 80.0 * np.exp(-((np.log(np.clip(t, 1e-9, None) / 0.3) / 0.6) ** 2))),
            ("Chebyshev2", 100.0 + 60.0 * t - 80.0 * t**2 + 50.0 * t**3),
        ):
            for sign in (1.0, -1.0) if kind in ("line", "sin", "sigmoid", "log") else (1.0,):
                with self.subTest(kind=kind, sign=sign):
                    found, _details = bl.automatic_fit_baseline(x, curve, kind=kind, iterations=1)
                    np.testing.assert_allclose(found, curve, atol=1e-4)
                    found, _details = bl.automatic_fit_baseline(
                        x, curve + sign * peaks, kind=kind, negative_peaks=sign < 0.0
                    )
                    np.testing.assert_allclose(found, curve, atol=0.2)

    def test_the_hull_bends_by_the_arc_depth(self) -> None:
        # Between two ends at 0 the baseline is an arc, 2 high in the middle.
        x = np.array([5.0, 6.0, 7.0, 8.0, 9.0])
        y = np.array([0.0, 7.0, 9.0, 7.0, 0.0])
        arc = [0.0, 1.5, 2.0, 1.5, 0.0]
        found, nodes = bl.hull_baseline(x, y, depth=2.0)
        np.testing.assert_allclose(found, arc, atol=1e-12)
        np.testing.assert_allclose(nodes, [[5.0, 0.0], [9.0, 0.0]], atol=1e-12)
        found, _nodes = bl.hull_baseline(x, -y, depth=-2.0, negative_peaks=True)
        np.testing.assert_allclose(found, np.negative(arc), atol=1e-12)
        # A masked point counts for nothing, and has a baseline too.
        found, nodes = bl.hull_baseline(x, [0.0, 7.0, -9.0, 7.0, 4.0], mask=[True, True, False, True, True])
        np.testing.assert_allclose(found, [0.0, 1.0, 2.0, 3.0, 4.0])
        with self.assertRaises(ValueError):
            bl.hull_baseline(x, y, mask=[True, False, False, False, False])

    def test_smoothing_before_the_baseline(self) -> None:
        # Pre-smooth 2 is a Gaussian of sigma 1 point over the fitted points,
        # the ends going on level: weights exp(-k²/2) / sum.
        weights = np.exp(-np.arange(-4, 5) ** 2 / 2.0)
        weights /= weights.sum()
        y = np.zeros(21)
        y[10] = -1.0
        smooth = np.zeros(21)
        smooth[6:15] = -weights
        x = np.arange(21.0)
        found, nodes = bl.hull_baseline(x, y, smoothing=2.0)
        # The hull goes from the ends down to the lowest point.
        np.testing.assert_allclose(found[10], smooth[10], rtol=1e-6)
        found, _details = bl.automatic_fit_baseline(x, y, kind="line", iterations=1, smoothing=2.0)
        np.testing.assert_allclose(found, np.polyval(np.polyfit(x, smooth, 1), x), atol=1e-6)

    def test_nodes_in_every_part_of_the_range(self) -> None:
        x = np.arange(9.0)
        y = np.array([5.0, 1.0, 6.0, 7.0, 2.0, 8.0, -3.0, -9.0, -4.0])
        for percentile, expected in (
            (0.0, [[1.0, 1.0], [4.0, 2.0], [7.0, -9.0]]),
            (50.0, [[0.0, 5.0], [3.0, 7.0], [8.0, -4.0]]),
        ):
            for way in (1, -1):  # a falling axis too
                found = bl.automatic_baseline_nodes(x[::way], y[::way], count=3, percentile=percentile)
                np.testing.assert_allclose(found, expected)
        found = bl.automatic_baseline_nodes(x, y, count=3, percentile=0.0, mask=(x != 1.0) & (x != 7.0))
        np.testing.assert_allclose(found, [[0.0, 5.0], [4.0, 2.0], [8.0, -4.0]])
        self.assertEqual(bl.automatic_baseline_nodes(x, y, mask=x == 1.0).shape, (0, 2))

    def test_lines_through_nodes(self) -> None:
        x = np.array([-1.0, 0.5, 2.5, 4.0])
        nodes = [(3.0, 1.0), (0.0, 0.0), (1.0, 1.0), (2.0, 0.0)]  # in any order
        through = lambda points, **how: bl.interpolate_baseline(x, points, **how)
        self.assertTrue(np.all(np.isnan(through([]))))
        np.testing.assert_allclose(through([(1.0, 7.0)]), 7.0)
        np.testing.assert_allclose(through(nodes, method="linear"), [0.0, 0.5, 0.5, 1.0])
        np.testing.assert_allclose(through(nodes, method="polynomial", degree=0), 0.5)
        # Least squares: 0.2 + 0.2 x.
        np.testing.assert_allclose(through(nodes, method="polynomial", degree=1), 0.2 + 0.2 * x, atol=1e-12)
        np.testing.assert_allclose(through(nodes[:2], method="polynomial", degree=3), x / 3.0, atol=1e-12)
        # Two nodes at one x count as one, between them.
        np.testing.assert_allclose(through([(0.0, 1.0), (0.0, 3.0), (4.0, 2.0)]), 2.0)


class ManualBaselineTests(unittest.TestCase):
    """Baseline > Manual: what is drawn from the nodes, and what Fit finds."""

    def window(self, x, y, kind: str, nodes=None) -> bl.BaselineSubtractionWindow:
        window = bl.BaselineSubtractionWindow(x, y, source_name="curve")
        self.addCleanup(dispose, window)
        window.mode_tabs.setCurrentIndex(1)
        window.cmb_manual_type.setCurrentText(kind)
        if nodes is not None:
            window._nodes, window._nodes_by_hand = np.array(nodes, dtype=float), True
            window._refresh_baseline()
        return window

    def test_the_curves_drawn_from_the_nodes(self) -> None:
        x = np.linspace(0.0, 10.0, 11)
        nodes = [(2.0, 1.0), (6.0, 5.0)]
        half = 1.0 / (1.0 + math.exp(-1.0 / 0.4))  # a point from the middle, a tenth of 4 wide
        for kind, places, values in (
            ("constant", [0, 10], [1.0, 1.0]),
            ("line", [0, 2, 6, 10], [-1.0, 1.0, 5.0, 9.0]),
            ("poly", [0, 2, 6, 10], [-1.0, 1.0, 5.0, 9.0]),
            # The top at the second node; the first is two widths away (4 of a Lorentzian).
            ("gauss", [2, 4, 6, 8], [1 + 4 * math.exp(-4), 1 + 4 / math.e, 5.0, 1 + 4 / math.e]),
            ("lor", [2, 5, 6, 7], [1 + 4 / 17, 3.0, 5.0, 3.0]),
            # From its lowest point to the next highest.
            ("sin", [0, 2, 4, 6, 8, 10], [3.0, 1.0, 3.0, 5.0, 3.0, 1.0]),
            ("sigmoid", [3, 4, 5], [1 + 4 * (1 - half), 3.0, 1 + 4 * half]),
        ):
            with self.subTest(kind=kind):
                window = self.window(x, 0.0 * x, kind, nodes)
                np.testing.assert_allclose(window._baseline[places], values, atol=1e-9)
                if "coefficients" in window._fit_details:  # saved with the curve
                    again = window._manual_model_values(kind, x, *window._fit_details["coefficients"])
                    np.testing.assert_allclose(again, window._baseline, atol=1e-9)
        window = self.window(x, 0.0 * x, "sin", nodes)
        window.spin_manual_cycles.setValue(1.0)  # one more in between: lowest at 2, highest at 6
        np.testing.assert_allclose(
            window._baseline, 3.0 + 2.0 * np.sin(3.0 * np.pi / 4.0 * (x - 2.0) - np.pi / 2.0), atol=1e-9
        )
        # L2,3: from the first node's height to the last one's, L3 at the second.
        window = self.window(x, 0.0 * x, bl.XAS_L23_BASELINE_TYPE, [(0.0, 1.0), (4.0, 2.0), (10.0, 7.0)])
        window.spin_manual_xas_split.setValue(3.0)
        window.spin_manual_xas_width.setValue(0.5)
        window.spin_manual_xas_ratio.setValue(3.0)
        edge = lambda at: 0.5 + np.arctan((x - at) / 0.5) / np.pi
        np.testing.assert_allclose(window._baseline, 1.0 + 6.0 * (0.75 * edge(4.0) + 0.25 * edge(7.0)), atol=1e-12)

    def test_fit_finds_the_curve_on_axes_of_any_length(self) -> None:
        # On a line profile in m, 5e-6 long, Fit ended where it started, and
        # said "Manual fitted gauss".
        t = np.linspace(0.0, 1.0, 101)
        for length, start in ((40.0, 700.0), (5e-6, 0.0), (2e-9, 1e-9)):
            x = start + length * t
            place = lambda *points: [(start + length * at, value) for at, value in points]
            for kind, y, nodes, coefficients in (
                ("gauss", 10.0 + 50.0 * np.exp(-(((t - 0.45) / 0.15) ** 2)), None,
                 (10.0, 50.0, start + 0.45 * length, 0.15 * length)),
                ("lor", 60.0 - 50.0 / (1.0 + ((t - 0.45) / 0.12) ** 2), None,
                 (60.0, -50.0, start + 0.45 * length, 0.12 * length)),
                ("sigmoid", 60.0 - 50.0 / (1.0 + np.exp(-(t - 0.5) / 0.06)), place((0.3, 58.0), (0.7, 12.0)),
                 (60.0, -50.0, start + 0.5 * length, 0.06 * length)),
                ("sin", 30.0 - 15.0 * np.cos(7.0 * t), place((0.0, 15.0), (0.43, 45.0)),
                 (30.0, 15.0, 7.0 / length, None)),
            ):
                with self.subTest(kind=kind, length=length):
                    window = self.window(x, y, kind, nodes)
                    window._fit_manual_baseline()
                    np.testing.assert_allclose(window._baseline, y, atol=1e-4)
                    self.assertNotIn("error", window._fit_details)
                    for found, right in zip(window._fit_details["coefficients"], coefficients):
                        if right is not None:
                            self.assertAlmostEqual(found / right, 1.0, places=5)

    def test_fit_of_a_level_a_line_and_an_absorption_edge(self) -> None:
        x = np.linspace(700.0, 740.0, 161)
        y = np.array([5.0, 1.0, 9.0, 3.0, 4.0])
        window = self.window(x[:5], y, "constant")
        window._fit_manual_baseline()
        np.testing.assert_allclose(window._baseline, 4.0)  # the median
        window = self.window(np.arange(5.0) + 10.0, y, "line")
        window._fit_manual_baseline()  # Σ(x − 12)(y − 4.4) / Σ(x − 12)² = 0
        np.testing.assert_allclose(window._fit_details["coefficients"], [4.4, 0.0], atol=1e-9)
        window = self.window(np.arange(5.0) + 10.0, y + 3.0 * np.arange(5.0), "line")
        window._fit_manual_baseline()
        np.testing.assert_allclose(window._fit_details["coefficients"], [4.4 - 30.0, 3.0])
        edge = lambda at: 0.5 + np.arctan((x - at) / 0.5) / np.pi
        y = 2.0 + 0.01 * (x - 700.0) + 6.0 * (0.75 * edge(712.0) + 0.25 * edge(724.0))
        window = self.window(x, y, bl.XAS_L23_BASELINE_TYPE)  # starts with 13 eV between them
        window.spin_manual_xas_ratio.setValue(3.0)
        window._fit_manual_baseline()
        np.testing.assert_allclose(window._baseline, y, atol=1e-3)
        np.testing.assert_allclose(window._fit_details["coefficients"][1:], [0.01, 6.0, 712.0, 12.0, 0.5], rtol=0.01)
        self.assertEqual(window._fit_details["xas_ratio"], 3.0)

    def test_shift_click_takes_the_node_nearest_on_the_screen(self) -> None:
        # A view 10 wide and 100 high: 3 to the right is as far as 30 up.
        window = bl.BaselineSubtractionWindow(np.arange(11.0) + 700.0, np.full(11, 500.0), source_name="curve")
        self.addCleanup(dispose, window)
        nodes = [(701.0, 500.0), (704.0, 580.0), (708.0, 500.0)]
        view = window.plot_widget.plotItem.vb
        for click, gone in (((703.0, 510.0), 0), ((703.0, 560.0), 1), ((705.0, 500.0), 2), ((701.5, 549.0), 1)):
            window._nodes = np.array(nodes)
            view.setRange(xRange=(700.0, 710.0), yRange=(500.0, 600.0), padding=0.0)
            window._remove_nearest_node(*click)
            np.testing.assert_allclose(window._nodes, np.delete(nodes, gone, axis=0))
            self.assertEqual(len(window._node_items), 2)
        window._remove_nearest_node(701.0, 500.0)  # two are left: they stay
        self.assertEqual(len(window._nodes), 2)


class LineShapeTests(unittest.TestCase):
    """The lines of Peak fitting against their definitions."""

    def test_height_and_width_of_every_line(self) -> None:
        # At its position the height, half a width away half of it; a step
        # is half as high there.
        for shape, at_half, far in (
            ("gaussian", 0.5, 1.0 / 16.0),
            ("lorentzian", 0.5, 0.2),
        ):
            for height in (8.0, -8.0):
                line = pf.line_curve(shape, [5.0, 6.0, 4.0, 7.0], position=5.0, height=height, fwhm_g=2.0, fwhm_l=2.0)
                np.testing.assert_allclose(line, height * np.array([1.0, at_half, at_half, far]), rtol=1e-12)
        root = math.sqrt(LN2)
        for shape, after in (("step_arctan", 0.75), ("step_erf", 0.5 + 0.5 * math.erf(root))):
            line = pf.line_curve(shape, [5.0, 6.0, 4.0], position=5.0, height=8.0, fwhm_g=2.0, fwhm_l=2.0)
            np.testing.assert_allclose(line, [4.0, 8.0 * after, 8.0 * (1.0 - after)], rtol=1e-12)
            # Its slope is the line of that width: half as steep there.
            near = pf.line_curve(shape, [5.0, 5.001, 6.0, 6.001], position=5.0, height=8.0, fwhm_g=2.0, fwhm_l=2.0)
            self.assertAlmostEqual((near[3] - near[2]) / (near[1] - near[0]), 0.5, places=3)

    def test_a_voigt_line_is_the_two_folded(self) -> None:
        # The Lorentzian, seen through the Gaussian: their sum on a fine grid.
        fine = np.linspace(-60.0, 60.0, 240001)
        gauss = np.exp(-4.0 * LN2 * (fine / 0.8) ** 2)
        folded = np.array([np.sum(gauss / (1.0 + 4.0 * ((at - fine) / 0.6) ** 2)) for at in (0.0, 0.4, -1.0, 3.0)])
        line = pf.voigt([7.0, 7.4, 6.0, 10.0], 7.0, 5.0, 0.8, 0.6)
        np.testing.assert_allclose(line, 5.0 * folded / folded[0], rtol=1e-6)
        np.testing.assert_allclose(pf.voigt([7.0, 7.4], 7.0, 5.0, 0.8, 0.0), [5.0, 2.5], rtol=1e-12)
        np.testing.assert_allclose(pf.voigt([7.0, 7.3], 7.0, 5.0, 0.0, 0.6), [5.0, 2.5], rtol=1e-12)

    def test_the_line_of_metals(self) -> None:
        # cos(πα/2 + (1−α) atan(e/γ)) / (e² + γ²)^((1−α)/2), e toward the
        # steep side; highest at e = γ cot(π/(2−α)) (Doniach, Šunjić 1970).
        alpha, gamma = 0.2, 0.25

        def sharp(e):
            return np.cos(np.pi * alpha / 2 + (1 - alpha) * np.arctan(e / gamma)) / (e**2 + gamma**2) ** ((1 - alpha) / 2)

        top = gamma / math.tan(math.pi / (2.0 - alpha))
        self.assertLess(top, 0.0)
        e = np.array([top, 0.0, 0.3, 2.0, -0.3, -2.0, -8.0])
        line = pf.doniach_sunjic(84.0 - e, 84.0, 6.0, 0.0, 2 * gamma, alpha)
        np.testing.assert_allclose(line, 6.0 * sharp(e) / sharp(top), rtol=2e-4)
        line = pf.doniach_sunjic(84.0 + e, 84.0, 6.0, 0.0, 2 * gamma, alpha, tail_to_high_x=False)
        np.testing.assert_allclose(line, 6.0 * sharp(e) / sharp(top), rtol=2e-4)
        # Without asymmetry a Lorentzian; broadened, a Voigt line.
        x = np.array([82.0, 83.7, 84.0, 84.6, np.nan])
        np.testing.assert_allclose(pf.doniach_sunjic(x, 84.0, 6.0, 0.0, 0.5, 0.0), pf.lorentzian(x, 84.0, 6.0, 0.5), rtol=2e-4)
        np.testing.assert_allclose(pf.doniach_sunjic(x, 84.0, 6.0, 0.7, 0.5, 0.0), pf.voigt(x, 84.0, 6.0, 0.7, 0.5), rtol=2e-4)
        # Broadened and asymmetric: the sum on a grid of its own.
        fine = np.linspace(-6.0, 6.0, 48001)
        weights = np.exp(-4.0 * LN2 * (fine / 0.7) ** 2)
        folded = lambda at: np.sum(weights * sharp(at - fine)) / np.sum(weights)
        tops = np.linspace(-0.4, 0.2, 241)
        height = max(folded(at) for at in tops)
        line = pf.doniach_sunjic(84.0 - e, 84.0, 6.0, 0.7, 2 * gamma, alpha)
        np.testing.assert_allclose(line, [6.0 * folded(at) / height for at in e], rtol=2e-4)
        self.assertTrue(np.all(np.isnan(pf.doniach_sunjic([np.nan], 84.0, 6.0, 0.7, 0.5, 0.2))))
        # In a range so long that the grid is held to 20001 points.
        far = np.array([0.0, 84.0 - top, 1200.0])
        line = pf.doniach_sunjic(far, 84.0, 6.0, 0.0, 2 * gamma, alpha)
        self.assertAlmostEqual(line[1], 6.0, places=1)

    def test_widths_and_areas_of_a_table(self) -> None:
        model = pf.FitModel(background="none", fit_range=(10.0, 0.0))
        gauss = pf.Component(name="G", shape="gaussian", position=pf.Parameter(3.0), height=pf.Parameter(4.0),
                             fwhm_g=pf.Parameter(0.5), doublet=True, partner="H",
                             splitting=pf.Parameter(4.0), ratio=pf.Parameter(0.5))
        lorentz = pf.Component(name="L", shape="lorentzian", position=pf.Parameter(8.0), height=pf.Parameter(2.0),
                               fwhm_l=pf.Parameter(0.4))
        step = pf.Component(name="S", shape="step_erf", position=pf.Parameter(5.0), height=pf.Parameter(9.0))
        model.components = [gauss, lorentz, step]
        rows = pf.component_table(model)
        self.assertEqual([row["name"] for row in rows], ["G", "H", "L", "S"])
        self.assertEqual([row["partner"] for row in rows], [False, True, False, False])
        np.testing.assert_allclose([row["position"] for row in rows], [3.0, 7.0, 8.0, 5.0])
        np.testing.assert_allclose([row["height"] for row in rows], [4.0, 2.0, 2.0, 9.0])
        np.testing.assert_allclose([row["fwhm"] for row in rows[:3]], [0.5, 0.5, 0.4], rtol=1e-6)
        # h w √(π/ln 2)/2, and of the Lorentzian what lies between 0 and 10.
        first = 4.0 * 0.5 * math.sqrt(math.pi / LN2) / 2.0
        cut = 2.0 * 0.2 * (math.atan(2.0 / 0.2) + math.atan(8.0 / 0.2))
        areas = [first, first / 2.0, cut]
        np.testing.assert_allclose([row["area"] for row in rows[:3]], areas, rtol=1e-4)
        np.testing.assert_allclose([row["area_percent"] for row in rows[:3]], 100.0 * np.array(areas) / sum(areas), rtol=1e-4)
        self.assertEqual([rows[3][key] for key in ("fwhm", "area", "area_percent")], [None] * 3)
        # A line much narrower than the range is sampled finely enough.
        model.fit_range, model.components = (0.0, 1200.0), [gauss]
        gauss.position.value, gauss.fwhm_g.value = 600.1, 0.05
        self.assertAlmostEqual(pf.component_table(model)[0]["area"] / (first / 10.0), 1.0, places=4)
        self.assertEqual(pf.component_table(pf.FitModel(components=[gauss])), [])

    def test_the_width_of_a_curve_between_its_points(self) -> None:
        # Half of 4 is crossed at 1.5 and at 5, whichever way x runs.
        x = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 6.0])
        for curve in ([0.0, 1.0, 3.0, 4.0, 3.0, 1.0], [-0.0, -1.0, -3.0, -4.0, -3.0, -1.0]):
            self.assertAlmostEqual(pf.fwhm_of(x, curve), 3.5)
            self.assertAlmostEqual(pf.fwhm_of(x[::-1], curve[::-1]), 3.5)
        self.assertIsNone(pf.fwhm_of(x, [0.0, 1.0, 3.0, 4.0, 3.0, 2.5]))  # it does not fall to half
        self.assertIsNone(pf.fwhm_of(x, np.zeros(6)))


class PeakModelTests(unittest.TestCase):
    """Backgrounds, starting values and the errors of a fit."""

    def test_backgrounds_worked_out_by_hand(self) -> None:
        x = np.array([4.0, 3.0, 1.0, 0.0])  # from high to low, uneven
        peaks = np.array([2.0, 4.0, 0.0, 0.0])
        # Trapezoids from low x: 0, 0, 4, 7; from high x: 0, 3, 7, 7.
        np.testing.assert_allclose(pf.cumulative_integral(x, peaks, from_low_x=True), [7.0, 4.0, 0.0, 0.0])
        np.testing.assert_allclose(pf.cumulative_integral(x, peaks, from_low_x=False), [0.0, 3.0, 7.0, 7.0])
        self.assertAlmostEqual(pf.trapezoid(x, peaks), 7.0)
        model = pf.FitModel(background="shirley", offset=pf.Parameter(1.0), shirley=pf.Parameter(0.5))
        np.testing.assert_allclose(pf.background_curve(model, x, peaks), [4.5, 3.0, 1.0, 1.0])
        model.binding_energy = False
        np.testing.assert_allclose(pf.background_curve(model, x, peaks), [1.0, 2.5, 4.5, 4.5])
        model = pf.FitModel(background="linear", offset=pf.Parameter(1.0), slope=pf.Parameter(2.0))
        np.testing.assert_allclose(pf.background_curve(model, x), 1.0 + 2.0 * x)  # its offset at the lowest x
        model.fit_range = (3.0, 1.0)
        np.testing.assert_allclose(pf.background_curve(model, x), 1.0 + 2.0 * (x - 1.0))
        model.x_reference = 2.0
        np.testing.assert_allclose(pf.background_curve(model, x), 1.0 + 2.0 * (x - 2.0))
        # Lines and steps are added; the Shirley background follows the lines alone.
        model = pf.FitModel(background="shirley", offset=pf.Parameter(1.0), shirley=pf.Parameter(0.5))
        line = dict(height=pf.Parameter(2.0), position=pf.Parameter(2.0), fwhm_g=pf.Parameter(2.0))
        model.components = [pf.Component(shape="gaussian", **line), pf.Component(shape="step_erf", **line)]
        x = np.array([1.0, 2.0, 3.0])
        step = 1.0 + np.array([-1.0, 0.0, 1.0]) * math.erf(math.sqrt(LN2))
        found = pf.evaluate(model, x)
        np.testing.assert_allclose(found.background, [1.0, 1.75, 2.5])
        np.testing.assert_allclose(found.total, np.array([1.0, 2.0, 1.0]) + [1.0, 1.75, 2.5] + step)

    def test_where_the_background_starts(self) -> None:
        # Twenty-one points: the mean of one at each end; 60: of three.
        x = np.linspace(6.0, 0.0, 61)
        y = 10.0 + 2.0 * x
        y[:3] = [30.0, 27.0, 24.0]  # at the high end, on average 27
        y[-3:] = [5.0, 7.0, 6.0]  # at the low end, 6
        for kind, start in (("constant", (6.0,)), ("linear", (6.0, 3.5))):
            model = pf.FitModel(background=kind, fit_range=(0.0, 6.0))
            pf.initialize_background(model, x, y)
            self.assertAlmostEqual(model.offset.value, start[0])
            if len(start) > 1:
                self.assertAlmostEqual(model.slope.value, start[1])
        model.x_reference = 2.0  # the offset is the height there: 6 + 2 * 3.5
        pf.initialize_background(model, x, y)
        self.assertAlmostEqual(model.offset.value, 13.0)
        # Shirley: the rise from one end to the other over the area of the lines.
        line = pf.Component(shape="gaussian", position=pf.Parameter(3.0), height=pf.Parameter(5.0), fwhm_g=pf.Parameter(0.6))
        area = 5.0 * 0.6 * math.sqrt(math.pi / LN2) / 2.0
        for binding, offset, k in ((True, 6.0, 21.0 / area), (False, 27.0, 0.0)):
            model = pf.FitModel(background="shirley", fit_range=(0.0, 6.0), components=[line], binding_energy=binding)
            pf.initialize_background(model, x, y)
            self.assertAlmostEqual(model.offset.value, offset)
            self.assertAlmostEqual(model.shirley.value, k, places=6)
        model = pf.FitModel(background="shirley", fit_range=(0.0, 6.0), components=[line], binding_energy=False)
        pf.initialize_background(model, 6.0 - x, y)
        self.assertAlmostEqual(model.shirley.value, 21.0 / area, places=6)
        # Of an absorption edge: from the first 15 of 100 points alone.
        x = np.linspace(0.0, 10.0, 101)
        y = np.where(x < 1.45, 3.0 + 0.5 * x, 50.0)
        for kind, offset, slope in (("linear", 3.0, 0.5), ("constant", 3.35, None)):
            model = pf.FitModel(background=kind)
            pf.initialize_edge_background(model, x[::-1], y[::-1])
            self.assertAlmostEqual(model.offset.value, offset, places=6)
            if slope is not None:
                self.assertAlmostEqual(model.slope.value, slope, places=6)

    def test_errors_of_a_straight_line(self) -> None:
        # The errors of a straight line by the textbook, and of a mean.
        x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        y = 7.0 + 2.0 * x + np.array([1.0, -2.0, 0.0, 2.0, -1.0])
        slope = np.sum((x - 2.0) * y) / 10.0
        mean = y.mean()
        rest = y - mean - slope * (x - 2.0)
        s = math.sqrt(np.sum(rest**2) / 3.0)
        fit = pf.fit_model(pf.FitModel(background="linear", x_reference=0.0), x, y)
        self.assertAlmostEqual(fit.model.slope.value, slope, places=5)
        self.assertAlmostEqual(fit.model.offset.value, mean - 2.0 * slope, places=5)
        self.assertAlmostEqual(fit.model.slope.error / (s / math.sqrt(10.0)), 1.0, places=5)
        self.assertAlmostEqual(fit.model.offset.error / (s * math.sqrt(1.0 / 5.0 + 4.0 / 10.0)), 1.0, places=5)
        self.assertAlmostEqual(fit.rse / s, 1.0, places=6)
        self.assertAlmostEqual(fit.r_squared, 1.0 - np.sum(rest**2) / np.sum((y - mean) ** 2), places=9)
        self.assertEqual((fit.points, fit.free_parameters), (5, 2))
        fit = pf.fit_model(pf.FitModel(background="constant"), x, y)
        spread = math.sqrt(np.sum((y - mean) ** 2) / 4.0)
        self.assertAlmostEqual(fit.model.offset.error / (spread / math.sqrt(5.0)), 1.0, places=5)
        with self.assertRaises(ValueError):  # five values from five points
            pf.fit_model(pf.FitModel(background="linear", components=[pf.Component(shape="gaussian")]), x, y)

    def test_a_fixed_line_and_one_of_another_height(self) -> None:
        x = np.linspace(0.0, 10.0, 201)
        line = lambda at, height, width: height * np.exp(-4.0 * LN2 * ((x - at) / width) ** 2)
        y = 500.0 + line(4.0, 3000.0, 1.0) + line(7.0, 1500.0, 1.0)
        first = pf.Component(name="A", shape="gaussian", position=pf.Parameter(4.2), height=pf.Parameter(3.0),
                             fwhm_g=pf.Parameter(1.2), doublet=True, splitting=pf.Parameter(2.9, True),
                             ratio=pf.Parameter(0.5))
        model = pf.FitModel(background="constant", offset=pf.Parameter(1.0), components=[first])
        fit = pf.fit_spectrum(model, x, y)  # the model is a thousand times too low
        found = fit.model.components[0]
        self.assertTrue(found.splitting.fixed)
        self.assertFalse(found.position.fixed or found.fwhm_g.fixed or found.ratio.fixed)
        self.assertAlmostEqual(found.position.value, 4.02, delta=0.03)
        first.splitting.fixed = False
        fit = pf.fit_spectrum(model, x, y)
        found = fit.model.components[0]
        for name, right in (("position", 4.0), ("height", 3000.0), ("fwhm_g", 1.0), ("splitting", 3.0), ("ratio", 0.5)):
            self.assertAlmostEqual(getattr(found, name).value / right, 1.0, places=5, msg=name)
        # Held within 0.1 of its start, the position stops there.
        held = pf.fit_model(fit.model.copy(), x, y + 0.0, position_window=0.1)
        self.assertAlmostEqual(held.model.components[0].position.value, 4.0, places=5)
        moved = fit.model.copy()
        moved.components[0].position.value = 4.3
        held = pf.fit_model(moved, x, y, position_window=0.1)
        self.assertAlmostEqual(held.model.components[0].position.value, 4.2, places=5)

    def test_a_new_line_starts_on_the_data(self) -> None:
        # A triangle 8 high on 100 + x, 4 wide at half its height.
        x = np.linspace(20.0, 0.0, 201)
        y = 100.0 + x + np.clip(8.0 - 2.0 * np.abs(x - 12.0), 0.0, None)
        model = pf.FitModel(background="linear")
        for shape, gauss, lorentz in (("gaussian", 1.0, 0.1), ("lorentzian", 0.5, 1.0), ("voigt", 0.9, 0.15)):
            new = pf.suggest_component(model, x, y, shape=shape)
            self.assertAlmostEqual(new.position.value, 12.0)
            self.assertAlmostEqual(new.height.value, 8.0, delta=0.2)
            self.assertAlmostEqual(new.fwhm_g.value / gauss, 4.0, delta=0.35)
            self.assertAlmostEqual(new.fwhm_l.value / lorentz, 4.0, delta=0.35)
        # A step: where it rises fastest, as high as it rises.
        y = 100.0 + 30.0 / (1.0 + np.exp(-(x - 7.0) / 0.3))
        new = pf.suggest_component(model, x, y, shape="step_erf")
        self.assertAlmostEqual(new.position.value, 7.0)
        self.assertAlmostEqual(new.height.value, 30.0, places=3)
        self.assertAlmostEqual(new.fwhm_g.value, 0.5)  # a fortieth of the range
        # One more, on what the first leaves.
        model = pf.FitModel(background="constant", offset=pf.Parameter(100.0), components=[new])
        new.height.value = 10.0
        self.assertAlmostEqual(pf.suggest_component(model, x, y, shape="step_erf").height.value, 20.0, places=3)

    def test_absorption_normalized_to_its_step(self) -> None:
        # Before: 2 + 0.1 (E − 700); after: 6 − 0.05 (E − 700); they are
        # 2.5 and 5.75 at the edge, at 705.
        x = np.linspace(690.0, 720.0, 301)[::-1]
        before, after = 2.0 + 0.1 * (x - 700.0), 6.0 - 0.05 * (x - 700.0)
        y = np.where(x < 705.0, before, after)
        found, details = pf.normalize_xas(x, y, pre=(700.0, 690.0), post=(710.0, 720.0), e0=705.0)
        self.assertAlmostEqual(details["edge_step"], 3.25)
        np.testing.assert_allclose(found, (y - before) / 3.25, atol=1e-9)
        _found, details = pf.normalize_xas(x, y, pre=(690.0, 700.0), post=(710.0, 720.0))
        self.assertAlmostEqual(details["e0"], 705.0, delta=0.11)
        self.assertAlmostEqual(pf.edge_position(x, -y, 706.0, 712.0), 709.0, delta=3.1)

    def test_a_record_gives_the_model_back(self) -> None:
        line = pf.Component(name="A", shape="doniach_sunjic", doublet=True, partner="B", widths_from="other", color="#123456")
        for number, name in enumerate(("position", "height", "fwhm_g", "fwhm_l", "asymmetry", "splitting", "ratio"), 1):
            setattr(line, name, pf.Parameter(0.1 * number, number % 2 == 0, None if number < 3 else 0.01 * number))
        line.asymmetry.error = math.nan  # fitted, but not determined
        model = pf.FitModel(
            components=[line], background="linear", offset=pf.Parameter(1.0, True), slope=pf.Parameter(2.0, False, 0.5),
            shirley=pf.Parameter(3.0), binding_energy=False, fit_range=(5.0, 1.0), x_reference=0.0, ev_per_unit=1000.0,
        )
        again = pf.model_from_record(pf.model_to_record(model))
        self.assertTrue(math.isnan(again.components[0].asymmetry.error))
        again.components[0].asymmetry.error = line.asymmetry.error = None
        self.assertEqual(again, model)
        # What a record leaves out is what a new line starts with.
        plain = pf.model_from_record({"components": [{"name": "A"}]})
        new = pf.Component(name="A")
        plain.components[0].uid = new.uid
        self.assertEqual(plain, pf.FitModel(components=[new]))
        self.assertEqual(
            [getattr(new, name).value for name in ("position", "height", "fwhm_g", "fwhm_l", "asymmetry", "splitting", "ratio")],
            [0.0, 1.0, 1.0, 0.2, 0.1, 1.0, 0.5],
        )
        self.assertEqual((new.splitting.fixed, new.ratio.fixed, new.doublet), (True, True, False))


class XpsBackgroundTests(unittest.TestCase):
    """Linear, Shirley and Tougaard against their definitions."""

    def test_a_line_between_the_means_of_the_ends(self) -> None:
        x = np.array([9.0, 8.0, 6.0, 5.0, 3.0, 2.0, 0.0])
        y = np.array([99.0, 8.0, 4.0, 50.0, 1.0, 3.0, -99.0])
        # Between 1 and 8, two points at each end: 2 at x = 2.5, 6 at x = 7.
        found, details = xb.linear_xps_background(x, y, bounds=(8.0, 1.0), edge_points=2)
        np.testing.assert_allclose(found, [62 / 9, 62 / 9, 46 / 9, 38 / 9, 22 / 9, 14 / 9, 14 / 9])
        self.assertEqual((details["left_intensity"], details["right_intensity"], details["bounds"]), (2.0, 6.0, [2.0, 8.0]))
        self.assertEqual((details["left_position"], details["right_position"]), (2.5, 7.0))
        with self.assertRaises(ValueError):
            xb.linear_xps_background(x, y, bounds=(8.5, 10.0))

    def test_a_straight_slope_is_removed_exactly(self) -> None:
        # The means of the ends stood at the first and the last energy: on
        # 20 per eV a line lost up to 5 % of its area.
        even = 700.0 + 0.1 * np.arange(120)
        uneven = np.r_[np.arange(700.0, 704.0, 0.5), np.arange(704.0, 708.0, 0.05), np.arange(708.0, 712.5, 0.5)]
        for x in (even, even[::-1], uneven, uneven[::-1], even[:5], even[:3], even[:2]):
            slope = 1000.0 + 20.0 * (x - 700.0)
            for points in (1, 2, 3, 10, 20, 500):
                found, details = xb.linear_xps_background(x, slope, edge_points=points)
                np.testing.assert_allclose(found, slope, rtol=1e-12)
                self.assertEqual(details["edge_points"], points)
        line = 1000.0 * np.exp(-((even - 704.0) ** 2) / (2 * 0.3**2))
        for points in (1, 3, 10, 20):
            found, _details = xb.linear_xps_background(even, (1000.0 + 20.0 * (even - 700.0)) + line, edge_points=points)
            left = (1000.0 + 20.0 * (even - 700.0)) + line - found
            near = np.abs(even - 704.0) < 1.5
            self.assertAlmostEqual(float(left[near].sum() / line[near].sum()), 1.0, places=6)
        # One point at each end: the line from the first to the last, as it was.
        noisy = np.random.default_rng(3).normal(100.0, 9.0, uneven.size)
        found, _details = xb.linear_xps_background(uneven, noisy, edge_points=1)
        np.testing.assert_array_equal(found, np.interp(uneven, uneven[[0, -1]], noisy[[0, -1]]))
        # No energy but one: no slope.
        self.assertTrue(np.all(np.isfinite(xb.linear_xps_background([5.0, 5.0, 5.0], [1.0, 2.0, 3.0], edge_points=2)[0])))

    def test_shirley_rises_with_the_area_behind(self) -> None:
        # Its definition, on uneven energies: the part of the step at x is the
        # part of the area (line over background) between the low side and x.
        x = np.array([0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.5, 7.0])
        y = np.array([3.0, 3.0, 5.0, 20.0, 26.0, 21.0, 9.0, 7.0, 7.0])
        for energies, values in ((x, y), (x[::-1], y[::-1]), (x, y[::-1])):
            found, details = xb.shirley_xps_background(energies, values, tolerance=1e-12, max_iterations=200)
            self.assertTrue(details["converged"])
            order = np.argsort(energies)
            xs, over, back = energies[order], (values - found)[order], found[order]
            parts = np.concatenate([[0.0], np.cumsum((over[1:] + over[:-1]) / 2.0 * np.diff(xs))])
            np.testing.assert_allclose(back, back[0] + (back[-1] - back[0]) * parts / parts[-1], atol=1e-9)
            self.assertEqual(sorted((back[0], back[-1])), [3.0, 7.0])
        # The first pass by hand: the areas over the low side, 3, behind each point.
        found, details = xb.shirley_xps_background([0.0, 1.0, 2.0, 3.0], [3.0, 5.0, 9.0, 7.0], max_iterations=1)
        np.testing.assert_allclose(found, 3.0 + 4.0 * np.array([0.0, 1.0, 5.0, 10.0]) / 10.0)
        self.assertEqual((details["iterations"], details["converged"]), (1, False))
        # Both ends at one height, or nothing between them: level.
        found, _details = xb.shirley_xps_background([0.0, 1.0, 2.0], [3.0, 8.0, 3.0])
        np.testing.assert_allclose(found, 3.0)
        found, _details = xb.shirley_xps_background(x, y, bounds=(1.0, 5.6), edge_points=1)
        self.assertEqual((found[0], found[-1]), (3.0, 7.0))

    def test_tougaard_of_a_single_point(self) -> None:
        # 40 over the end at x = 5, whose steps are 1 and 2 wide: at a loss T
        # B T / ((C + C' T²)² + D T²) of it, times 1.5 (Tougaard 1989).
        x = np.array([0.0, 2.0, 3.0, 4.0, 5.0, 7.0, 8.0])
        y = np.array([2.0, 2.0, 2.0, 2.0, 42.0, 2.0, 2.0])
        loss = lambda t, b, c, sign, d: 60.0 * b * t / ((c + sign * t**2) ** 2 + d * t**2)
        for b, c, sign, d in ((2866.0, 1643.0, 1.0, 1.0), (300.0, 50.0, -1.0, 7.0)):
            t = np.clip(5.0 - x, 0.0, None)
            options = dict(scale=b, c=c, c_d=sign, d=d, auto_scale=False)
            found, details = xb.tougaard_xps_background(x, y, **options)
            np.testing.assert_allclose(found, 2.0 + loss(t, b, c, sign, d))
            self.assertEqual(details["scale"], b)
            # Toward higher binding energy, and with x in keV.
            for energies, unit in ((10.0 - x, 1.0), ((10.0 - x) / 1000.0, 1000.0)):
                found, _details = xb.xps_background(
                    energies, y, method="tougaard", integrate_to_high_x=False, ev_per_unit=unit, **options
                )
                np.testing.assert_allclose(found, 2.0 + loss(t, b, c, sign, d))
        # Scaled to meet the mean of the first two points at the lower end.
        y[:2] = [12.0, 14.0]
        found, details = xb.tougaard_xps_background(x, y, edge_points=2)
        self.assertAlmostEqual(found[0], 13.0)
        self.assertAlmostEqual(found[-1], 2.0)
        bare, _details = xb.tougaard_xps_background(x, y, edge_points=2, auto_scale=False)
        np.testing.assert_allclose((found - 2.0) / 11.0, (bare - 2.0) / (bare[0] - 2.0))
        self.assertAlmostEqual(details["scale"] / 2866.0, 11.0 / (bare[0] - 2.0))

    def test_every_setting_reaches_its_background(self) -> None:
        x = np.linspace(0.0, 30.0, 61)
        y = 5.0 + 40.0 * np.exp(-(((x - 20.0) / 2.0) ** 2)) + 9.0 * (x < 19.0) + np.cos(3.0 * x)
        for method, settings in (
            ("linear", {"edge_points": 4, "bounds": (3.0, 25.0)}),
            ("shirley", {"edge_points": 4, "bounds": (3.0, 25.0), "max_iterations": 2}),
            ("shirley", {"tolerance": 0.2}),
            ("tougaard", {"edge_points": 4, "bounds": (3.0, 25.0), "c": 300.0, "c_d": -1.0, "d": 40.0}),
            ("tougaard", {"scale": 500.0, "auto_scale": False, "integrate_to_high_x": False, "ev_per_unit": 3.0}),
        ):
            function = getattr(xb, f"{method}_xps_background")
            plain, _details = function(x, y)
            found, details = xb.xps_background(x, y, method=method, **settings)
            right, kept = function(x, y, **settings)
            np.testing.assert_array_equal(found, right)
            self.assertEqual(details, kept)
            self.assertGreater(np.abs(found - plain).max(), 0.01)
            usual, _details = xb.xps_background(x, y, method=method)
            np.testing.assert_array_equal(usual, plain)


class ProfileOperationTests(unittest.TestCase):
    """The 1D operations worked out by hand."""

    def smooth(self, y, x=None, **parameters) -> np.ndarray:
        return po.smooth_profile(x, y, **parameters)[0]

    def test_every_smoothing_on_a_few_points(self) -> None:
        y = [0.0, 4.0, 8.0, np.nan, 2.0, 10.0, 3.0]
        g = math.exp(-0.5)  # a Gaussian of one point, a point away; g⁴ two away, g⁹ three
        nan = np.nan
        for parameters, expected in (
            ({"algorithm": "binomial"}, [4 / 3, 4.0, 20 / 3, 5.0, 14 / 3, 25 / 4, 16 / 3]),
            ({"algorithm": "box", "window": 3}, [2.0, 4.0, 6.0, 5.0, 6.0, 5.0, 6.5]),
            ({"algorithm": "box", "window": 4}, [4.0, 4.0, 3.5, 6.0, 23 / 4, 5.0, 5.0]),  # 4 is taken as 5
            ({"algorithm": "median"}, [4.0, 4.0, 3.0, 6.0, 5.5, 3.0, 3.0]),
            ({"algorithm": "minimum", "window": 3}, [0.0, 0.0, 4.0, 2.0, 2.0, 2.0, 3.0]),
            ({"algorithm": "maximum", "window": 3}, [4.0, 8.0, 8.0, 8.0, 10.0, 10.0, 10.0]),
            ({"algorithm": "percentile", "window": 3, "percentile": 25.0}, [1.0, 2.0, 5.0, 3.5, 4.0, 2.5, 4.75]),
            ({"algorithm": "custom", "coefficients": "1 2 3"}, [12 / 5, 32 / 6, 20 / 3, 14 / 4, 34 / 5, 31 / 6, 16 / 3]),
            # A value goes to the median when it is further off than sigma
            # times 1.4826 median deviations: of two, each is one off.
            ({"algorithm": "hampel", "window": 3, "sigma": 0.7}, [0.0, 4.0, 8.0, nan, 2.0, 3.0, 3.0]),
            ({"algorithm": "hampel", "window": 3, "sigma": 0.65}, [2.0, 4.0, 6.0, nan, 6.0, 3.0, 6.5]),
        ):
            with self.subTest(**parameters):
                np.testing.assert_allclose(self.smooth(y, **parameters), expected)
        found = self.smooth([0.0, 0.0, 1.0, 0.0, 0.0], algorithm="gaussian", sigma=1.0)
        whole = 1.0 + 2.0 * (g + g**4 + g**9 + g**16)
        self.assertAlmostEqual(found[2], 1.0 / (whole - 2.0 * (g**9 + g**16)), places=6)
        # A cubic is its own Savitzky-Golay curve; five points of 1 0 0 0 0 0 0.
        x = np.arange(7.0)
        np.testing.assert_allclose(
            self.smooth(x**3 - x, algorithm="savitzky_golay", window=5, polynomial_order=3), x**3 - x, atol=1e-9
        )
        found = self.smooth([0.0, 0.0, 0.0, 35.0, 0.0, 0.0, 0.0], algorithm="savitzky_golay")
        np.testing.assert_allclose(found[2:5], [12.0, 17.0, 12.0])  # (−3 12 17 12 −3)/35
        found = self.smooth([0.0, 1.0, np.nan, 3.0, 4.0, 5.0], algorithm="savitzky_golay", window=99)
        np.testing.assert_allclose(found, [0.0, 1.0, np.nan, 3.0, 4.0, 5.0], atol=1e-12)
        for parameters in (
            {"algorithm": "custom", "coefficients": "1 2"}, {"algorithm": "custom", "coefficients": "1 -2 1"},
            {"algorithm": "custom", "coefficients": ""}, {"algorithm": "custom", "coefficients": "1 nan 1"},
            {"algorithm": "savitzky_golay", "window": 5, "polynomial_order": 5}, {"algorithm": "none"},
            {"algorithm": "gaussian", "sigma": 0.0}, {"algorithm": "hampel", "sigma": 0.0},
        ):
            with self.subTest(**parameters), self.assertRaises(ValueError):
                self.smooth(np.arange(9.0), **parameters)

    def test_loess_is_a_line_through_the_neighbours(self) -> None:
        # Cleveland's: at every point the straight line through the nearest
        # 40 %, weighted by (1 − (d/dmax)³)³; on uneven, falling energies.
        x = 700.0 - np.cumsum([0.0, 0.5, 0.2, 1.0, 0.7, 0.3, 0.9, 0.4, 1.3, 0.6, 0.8, 0.2, 0.5, 1.1, 0.4, 0.9])
        y = np.array([3.0, 5.0, 4.0, 9.0, 7.0, 8.0, 12.0, 6.0, 5.0, 9.0, 1.0, 0.0, 2.0, 6.0, 4.0, 3.0])

        def by_hand(share: int, given) -> np.ndarray:
            fitted = []
            for at in x:
                away = np.abs(x - at)
                reach = np.sort(away)[share - 1]
                weight = np.where(away < reach, 1.0 - (np.minimum(away, reach) / reach) ** 3, 0.0) ** 3 * given
                fitted.append(np.polyfit(x - at, y, 1, w=np.sqrt(weight))[1])
            return np.array(fitted)

        ones = np.ones(x.size)
        for percent, share in ((40.0, 7), (100.0, 16)):  # 40 % of 16 points: 6.4, so 7
            found = self.smooth(y, x, algorithm="loess", span_percent=percent, robust_iterations=0)
            np.testing.assert_allclose(found, by_hand(share, ones), rtol=1e-9)
            # Once more, points far off counting less: (1 − (r/6s)²)², s the
            # median of what is left over about its own median.
            left = y - by_hand(share, ones)
            s = np.median(np.abs(left - np.median(left)))
            again = np.clip(1.0 - (left / (6.0 * s)) ** 2, 0.0, None) ** 2
            found = self.smooth(y, x, algorithm="loess", span_percent=percent, robust_iterations=1)
            np.testing.assert_allclose(found, by_hand(share, again), rtol=1e-9)
        # One point thrown off a straight line does not bend it; without the
        # robust passes it does. A point without a value has none.
        line = 2.0 * x - 1000.0
        thrown = line.copy()
        thrown[6], thrown[12] = line[6] + 50.0, np.nan
        found = self.smooth(thrown, x, algorithm="loess", span_percent=50.0)
        np.testing.assert_allclose(np.delete(found, 12), np.delete(line, 12), atol=1e-6)
        self.assertTrue(np.isnan(found[12]))
        found = self.smooth(thrown, x, algorithm="loess", span_percent=50.0, robust_iterations=0)
        self.assertGreater(np.abs(found - line)[5], 1.0)
        # Without x values the points are a step apart.
        np.testing.assert_allclose(self.smooth(np.arange(9.0) ** 2, algorithm="loess", span_percent=60.0),
                                   self.smooth(np.arange(9.0) ** 2, np.arange(9.0) * 3.0, algorithm="loess", span_percent=60.0))
        with self.assertRaises(ValueError):
            self.smooth([1.0, np.nan], algorithm="loess")

    def test_what_the_dialog_starts_with(self) -> None:
        y = np.random.default_rng(5).normal(size=40)
        for algorithm in ("binomial", "box", "gaussian", "median", "savitzky_golay", "loess", "percentile", "hampel"):
            usual = self.smooth(y, algorithm=algorithm)
            stated = self.smooth(y, algorithm=algorithm, window=5, passes=1, sigma=1.0, percentile=50.0,
                                 polynomial_order=2, span_percent=15.0, robust_iterations=2)
            np.testing.assert_array_equal(usual, stated)
            again, _name, _details = po.repeat_operation(
                {"kind": "smoothing", "parameters": {"algorithm": algorithm}}, np.arange(40.0), y
            )
            np.testing.assert_array_equal(again, usual)

    def test_a_formula_refuses_what_it_cannot_do(self) -> None:
        for text in ("", "w1 +", "w1 << 2", "~w1", "not w1", "w2", "foo", "open(1)", "sin(x=1)", "w1[0]", "(-8)**(1/3)", "1/0"):
            with self.subTest(text=text), self.assertRaises((ValueError, SyntaxError, TypeError)):
                po.evaluate_profile_expression(text, [1.0, 2.0])
        np.testing.assert_allclose(po.evaluate_profile_expression("-w1 + ln(e) * 3 ^ 2", [1.0, 2.0]), [8.0, 7.0])


class _IgorCase(_ConsoleCase):
    mode = "igor"

    def add(self, name: str, values, **axes) -> np.ndarray:
        """A wave of ``values`` in Igor's order (rows, columns, layers,
        chunks), its axes as given; in place of one of that name."""
        values = np.asarray(values)
        self.run_lines(f"KillWaves/Z {name}")
        dims = ("x", "y", "z", "t")[: values.ndim][::-1]
        array = values.T
        if values.ndim == 2:
            dims, array = ("z", "y", "x"), array[np.newaxis]
        coords = {dim: np.asarray(axes.get(dim, np.arange(size)), dtype=float) for dim, size in zip(dims, array.shape)}
        self.session.add(xr.DataArray(array, dims=dims, coords=coords), name=name, kind="test", operation="test")
        return values

    def of(self, name: str) -> np.ndarray:
        """The values of a wave in Igor's order."""
        item = self.item(name)
        array = item.full_stack.data_array if item.full_stack is not None else item.profile
        values = np.asarray(array.values)
        return (values[0] if values.ndim == 3 and values.shape[0] == 1 else values).T

    def along(self, name: str, dim: str = "x") -> list[float]:
        item = self.item(name)
        array = item.full_stack.data_array if item.full_stack is not None else item.profile
        return array.coords[dim].values.tolist()

    def do(self, *lines: str) -> None:
        self.assertNotIn("rror", self.run_lines(*lines))

    def refuse(self, *lines: str) -> None:
        for line in lines:
            with self.subTest(line=line):
                self.assertIn("rror", self.run_lines(line))

    def number(self, expression: str) -> float:
        (line,) = self.printed(f"Print/D {expression}")
        return float(line)

    def text(self, expression: str) -> str:
        (line,) = self.printed(f"Print {expression}")
        return line


class IgorHistogramTests(_IgorCase):
    def test_bins_of_every_kind(self) -> None:
        values = np.array([0.0, 1.0, 1.0, 2.0, 3.0, 5.0, 8.0, 13.0])
        self.add("counts", values, x=np.arange(8) / 2.0)
        # Freedman-Diaconis: quartiles 1 and 5.75, so 2 * 4.75 / ∛8 wide.
        self.do("Histogram/B=5/DEST=h counts")
        np.testing.assert_allclose(self.of("h"), [5, 2, 1])
        np.testing.assert_allclose(self.along("h"), [0.0, 4.75, 9.5])
        # Scott: 3.49 σ / ∛8 = 7.2, two bins.
        width = 3.49 * math.sqrt(np.sum((values - 4.125) ** 2) / 8.0) / 2.0
        self.do("Histogram/B=4/DEST=h counts")
        np.testing.assert_allclose(self.of("h"), [6, 2])
        np.testing.assert_allclose(self.along("h"), [0.0, width])
        # Sturges: 1 + log2(8) bins over the values, the largest in the last.
        self.do("Histogram/B=3/DEST=h counts", "Histogram counts")
        for name in ("h", "W_Histogram"):
            np.testing.assert_allclose(self.of(name), [5, 1, 1, 1])
            np.testing.assert_allclose(self.along(name), [0.0, 3.25, 6.5, 9.75])
        # As many bins as the destination has, then its own bins (1 to 9).
        self.do("Make/O/N=4 own", "Histogram counts, own")
        np.testing.assert_allclose(self.of("own"), [5, 1, 1, 1])
        self.do("SetScale/P x 1, 2, own", "Histogram/B=2 counts, own")
        np.testing.assert_allclose(self.of("own"), [3, 1, 1, 1])
        self.do("Histogram/A counts, own")
        np.testing.assert_allclose(self.of("own"), [6, 2, 2, 2])
        np.testing.assert_allclose(self.along("own"), [1.0, 3.0, 5.0, 7.0])
        self.refuse("Histogram/B=2 counts, none", "Histogram/B={0,-1,3} counts", "Histogram/B={0,1} counts")

    def test_what_is_counted_and_how_it_is_shown(self) -> None:
        self.add("counts", [0.0, 1.0, 1.0, 2.0, 3.0, 5.0, 8.0, 13.0], x=np.arange(8) / 2.0)
        for flags, expected, start in (
            ("/B={0,5,3}", [5, 2, 1], 0.0),
            ("/CUM/B={0,5,3}", [5, 7, 8], 0.0),
            ("/P/B={0,5,3}", [1 / 8, 1 / 20, 1 / 40], 2.5),  # per unit of x, at the centres
            ("/P/CUM/B={0,5,3}", [5 / 8, 7 / 8, 1], 2.5),
            ("/C/B={0,5,2}", [5, 2], 2.5),  # 13 lies beyond
            ("/B={1,4,3}", [4, 2, 0], 1.0),  # 1 up to 5, 5 up to 9, 9 up to 13
            ("/R=[2,5]/B={0,5,2}", [3, 1], 0.0),
            ("/R=(1,2.5)/B={0,5,2}", [3, 1], 0.0),
        ):
            with self.subTest(flags=flags):
                self.do(f"Histogram{flags}/DEST=h counts")
                np.testing.assert_allclose(self.of("h"), expected, rtol=1e-6)
                self.assertAlmostEqual(self.along("h")[0], start)
                self.assertEqual(self.of("h").dtype, np.float32)
        self.do("Histogram/DP/B={0,5,2}/DEST=h counts")
        self.assertEqual(self.of("h").dtype, np.float64)
        self.do("Make/O/N=3 blank = NaN", "Histogram/B={0,5,2}/DEST=h blank")
        np.testing.assert_allclose(self.of("h"), [0, 0])


class IgorOperationTests(_IgorCase):
    def setUp(self) -> None:
        super().setUp()
        self.stack = self.add("cube", np.random.default_rng(1).normal(size=(3, 4, 5)),
                              x=[1, 2, 3], y=[10, 12, 14, 16], z=[700, 701, 702, 703, 704])

    def test_imagetransform_on_planes_and_projections(self) -> None:
        w = self.stack
        for method, reduce in ((1, np.max), (2, np.mean), (3, np.min)):
            for axis, key in enumerate("xyz"):
                self.do(f"ImageTransform/METH={method} {key}Projection cube")
                np.testing.assert_allclose(self.of(f"M_{key}Projection"), reduce(w, axis=axis))
        self.do("ImageTransform xProjection cube", "ImageTransform averageImage cube")
        np.testing.assert_allclose(self.of("M_xProjection"), w.max(axis=0))
        self.assertEqual(self.along("M_xProjection"), [10, 12, 14, 16])
        self.assertEqual(self.along("M_xProjection", "y"), [700, 701, 702, 703, 704])
        np.testing.assert_allclose(self.of("M_AveImage"), w.mean(axis=2))
        np.testing.assert_allclose(self.of("M_StdvImage"), np.sqrt(np.sum((w - w.mean(axis=2)[..., None]) ** 2, axis=2) / 4))
        self.do("ImageTransform/P=2 sumPlane cube", "ImageTransform/P=2 sumAllRows cube", "ImageTransform/P=2 sumAllCols cube")
        self.assertAlmostEqual(self.number("V_value"), w[:, :, 2].sum(), places=9)
        np.testing.assert_allclose(self.of("W_sumRows"), w[:, :, 2].sum(axis=1))
        np.testing.assert_allclose(self.of("W_sumCols"), w[:, :, 2].sum(axis=0))
        self.do("ImageTransform/P=2/G=1 getRow cube", "ImageTransform/P=2/G=1 getCol cube", "ImageTransform getPlane cube")
        np.testing.assert_allclose(self.of("W_ExtractedRow"), w[1, :, 2])
        np.testing.assert_allclose(self.of("W_ExtractedCol"), w[:, 1, 2])
        np.testing.assert_allclose(self.of("M_ImagePlane"), w[:, :, 0])
        self.assertEqual((self.along("M_ImagePlane"), self.along("M_ImagePlane", "y")), ([1, 2, 3], [10, 12, 14, 16]))
        self.do("ImageTransform transposeVol cube", "ImageTransform/P=1/NP=2 removeZplane cube")
        np.testing.assert_allclose(self.of("M_VolumeTranspose"), np.swapaxes(w, 1, 2))
        np.testing.assert_allclose(self.of("M_ReducedWave"), w[:, :, [0, 3, 4]])
        for key, part in (("flipRows", (slice(None, None, -1), slice(None))), ("flipCols", (slice(None), slice(None, None, -1)))):
            right = w.copy()
            right[:, :, 2] = right[:, :, 2][part]
            self.do("Duplicate/O cube, one, all", f"ImageTransform/P=2 {key} one", f"ImageTransform {key} all")
            np.testing.assert_allclose(self.of("one"), right)
            np.testing.assert_allclose(self.of("all"), w[part])
        self.refuse("ImageTransform/METH=4 zProjection cube", "ImageTransform/G=6 transposeVol cube", "ImageTransform getChunk cube",
                    "ImageTransform/P=5 getPlane cube", "ImageTransform/CHIX=0 setChunk cube")

    def test_chunks_of_4d_waves(self) -> None:
        w = self.add("four", np.random.default_rng(2).normal(size=(3, 4, 5, 2)))
        self.do("ImageTransform/CHIX=1 getChunk four")
        np.testing.assert_allclose(self.of("M_Chunk"), w[..., 1])
        self.do("Duplicate/O four, set, put, last", "ImageTransform/CHIX=1/D=cube setChunk set",
                "ImageTransform/CHIX=1/D=cube insertChunk put", "ImageTransform/CHIX=2/D=cube insertChunk last")
        np.testing.assert_allclose(self.of("set"), np.stack([w[..., 0], self.stack], axis=3))
        np.testing.assert_allclose(self.of("put"), np.stack([w[..., 0], self.stack, w[..., 1]], axis=3))
        np.testing.assert_allclose(self.of("last"), np.stack([w[..., 0], w[..., 1], self.stack], axis=3))
        self.do("Make/O/S/N=(3,4,5) single", "Make/O/D/N=(3,4) flat")
        self.refuse("ImageTransform setChunk four", "ImageTransform/D=single setChunk four", "ImageTransform/D=flat setChunk four",
                    "ImageTransform/CHIX=2/D=cube setChunk four", "ImageTransform/CHIX=2 getChunk four",
                    "ImageTransform/CHIX=3/D=cube insertChunk four", "ImageTransform getPlane four",
                    "ImageTransform sumPlanes four", "ImageTransform insertChunk flat")

    def test_imagestats_of_a_layer_and_of_the_beams(self) -> None:
        w = self.stack
        self.do("ImageStats/BEAM/G={0,1,1,3} cube")
        beams = w[0:2, 1:4].reshape(6, 5)
        for name, values in (("Avg", beams.mean(axis=0)), ("Max", beams.max(axis=0)), ("Min", beams.min(axis=0))):
            np.testing.assert_allclose(self.of(f"W_ISBeam{name}"), values)
            self.assertEqual(self.along(f"W_ISBeam{name}"), [700, 701, 702, 703, 704])
        self.assertAlmostEqual(self.number("V_avg"), beams[:, 4].mean(), places=9)  # of the last layer
        self.do("ImageStats/P=3 cube")
        layer = w[:, :, 3]
        lowest, highest = np.argwhere(layer == layer.min())[0], np.argwhere(layer == layer.max())[0]
        self.assertAlmostEqual(self.number("V_avg"), layer.mean(), places=9)
        self.assertEqual([self.number(f"V_min{d}Loc") for d in ("Row", "Col", "Layer")], [*lowest, 3])
        self.assertEqual([self.number(f"V_max{d}Loc") for d in ("Row", "Col", "Layer")], [*highest, 3])
        self.do("ImageStats cube")
        self.assertAlmostEqual(self.number("V_avg"), w[:, :, 0].mean(), places=9)
        self.do("Make/O/D/N=(3,4) flat = p + 10*q", "Make/O/N=(3,4) roi = q == 1", "ImageStats/R=roi flat")
        self.assertAlmostEqual(self.number("V_avg"), 1.0 + 10.0 * 5.0 / 3.0)  # columns 0, 2 and 3
        self.assertEqual((self.number("V_npnts"), self.number("V_min"), self.number("V_max")), (9, 0, 32))
        self.assertTrue(math.isnan(self.number("V_minLayerLoc")))
        self.do("Make/O/N=9 line")
        self.refuse("ImageStats/P=5 cube", "ImageStats line", "ImageStats/R=line flat", "ImageStats/G={0,1} flat")

    def test_filters_with_small_kernels(self) -> None:
        # One bright pixel: the filter itself, upside down (all are even).
        point = np.zeros((7, 7))
        point[3, 3] = 4.0
        ring = np.ones((3, 3))
        ring[1, 1] = 0.0
        centre = 1.0 - ring
        for method, kernel in (
            ("sharpen", 12.0 * centre - ring), ("sharpenmore", 4.0 * (9.0 * centre - ring)), ("point", 4.0 * (8.0 * centre - ring)),
            ("avg", 4.0 / 9.0 * np.ones((3, 3))), ("max", 4.0 * np.ones((3, 3))),
        ):
            right = np.zeros((7, 7))
            right[2:5, 2:5] = kernel
            self.add("img", point)
            self.do(f"MatrixFilter {method} img")
            np.testing.assert_allclose(self.of("img"), right, atol=1e-12)
        self.add("img", -point)
        self.do("MatrixFilter/N=5 min img")
        self.assertEqual(np.count_nonzero(self.of("img") == -4.0), 25)
        # A ramp of 2 a row and 3 a column: edges √((8·2)² + (8·3)²).
        self.add("img", np.add.outer(2.0 * np.arange(6.0), 3.0 * np.arange(5.0)))
        self.do("MatrixFilter FindEdges img")
        np.testing.assert_allclose(self.of("img")[1:-1, 1:-1], math.hypot(16.0, 24.0))
        self.do("Make/O/N=9 line")
        self.refuse("MatrixFilter avg line", "MatrixFilter nothing img", "MatrixFilter/N=2 avg img")

    def test_smooth_with_its_flags(self) -> None:
        y = np.array([0.0, 4.0, 8.0, 0.0, 20.0, 12.0, 4.0, 8.0])
        self.add("curve", y)
        median = np.array([4.0, 2.0, 4.0, 8.0, 8.0, 8.0, 10.0, 8.0])  # of five, fewer at the ends
        for flags, points, right in (
            ("/B", 3, [8 / 3, 4.0, 4.0, 28 / 3, 32 / 3, 12.0, 8.0, 16 / 3]),  # the ends reflected
            ("/B=2/E=2", 3, np.convolve(np.convolve(y, np.ones(3) / 3, "same"), np.ones(3) / 3, "same")),
            ("/B/E=1", 3, (np.roll(y, 1) + y + np.roll(y, -1)) / 3.0),
            ("/B/EVEN", 2, [2.0, 2.0, 6.0, 4.0, 10.0, 16.0, 8.0, 6.0]),  # the point and the one before
            ("/B", 2, [8 / 3, 4.0, 4.0, 28 / 3, 32 / 3, 12.0, 8.0, 16 / 3]),  # 2 is taken as 3
            ("", 2, None),
            ("/M=0", 5, median),
            ("/M=5", 5, np.where(np.abs(y - median) > 5.0, median, y)),
            ("/M=5/R=-1", 5, np.where(np.abs(y - median) > 5.0, -1.0, y)),
            ("/M=0/MPCT=25", 3, [0.0, 0.0, 0.0, 0.0, 0.0, 4.0, 4.0, 4.0]),  # a quarter of 3 + 1: the lowest
        ):
            if right is None:  # 1 2 1 twice over: 1 4 6 4 1
                wide = np.pad(y, 2, mode="reflect")
                right = np.convolve(wide, np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0, "valid")
                right[[0, -1]] = np.nan
            self.do("Duplicate/O curve, res", f"Smooth{flags} {points}, res")
            known = np.isfinite(right)
            with self.subTest(flags=flags, points=points):
                np.testing.assert_allclose(self.of("res")[known], np.asarray(right)[known], atol=1e-12)
        holes = y.copy()
        holes[[2, 5]] = np.nan
        self.add("holes", holes)
        self.do("Smooth/M=(NaN) 3, holes")  # only what is missing: the median of its neighbours
        np.testing.assert_allclose(self.of("holes"), [0.0, 4.0, 2.0, 0.0, 20.0, 12.0, 4.0, 8.0])
        # Savitzky-Golay: a parabola through five points, (−3 12 17 12 −3)/35.
        self.add("one", [0.0, 0.0, 0.0, 35.0, 0.0, 0.0, 0.0, 0.0])
        self.do("Smooth/S=2 5, one")
        np.testing.assert_allclose(self.of("one"), [-3 * 0, -3.0, 12.0, 17.0, 12.0, -3.0, 0.0, 0.0], atol=1e-12)
        self.refuse("Smooth/S=3 5, curve", "Smooth/S=2 4, curve", "Smooth/S=2 3, curve", "Smooth/DIM=2 3, w1[][][0]")

    def test_levels_and_peaks_with_their_flags(self) -> None:
        self.add("wave1", [0.0, 2.0, 0.0, 2.0, 4.0, 2.0, 0.0, 2.0, 0.0], x=10.0 + 0.5 * np.arange(9))
        self.do("FindLevels/Q wave1, 1")
        np.testing.assert_allclose(self.of("W_FindLevels"), 10.0 + 0.5 * np.array([0.5, 1.5, 2.5, 5.5, 6.5, 7.5]))
        self.assertEqual((self.number("V_flag"), self.number("V_LevelsFound")), (1, 6))
        for flags, points, flag in (
            ("/P/N=3", [0.5, 1.5, 2.5], 0), ("/P/N=6", [0.5, 1.5, 2.5, 5.5, 6.5, 7.5], 0), ("/P/EDGE=1", [0.5, 2.5, 6.5], 1),
            ("/P/EDGE=2", [1.5, 5.5, 7.5], 1), ("/P/R=[7,2]", [6.5, 5.5, 2.5], 1), ("/P/M=0.75", [0.5, 2.5, 5.5, 7.5], 1),
            ("/P/R=(11,13)", [2.5, 5.5], 1), ("/P/B=3/EDGE=1", [1 + 1 / 2], 1),
        ):
            self.do(f"FindLevels/Q{flags}/D=found wave1, 1")
            with self.subTest(flags=flags):
                np.testing.assert_allclose(self.of("found"), points)
                self.assertEqual(self.number("V_flag"), flag)
        self.do("FindLevels/Q wave1, 9")
        self.assertEqual((self.number("V_flag"), self.number("V_LevelsFound"), self.of("W_FindLevels").size), (2, 0, 0))
        # A line rising to 4 at point 4 and falling: two levels averaged.
        self.do("FindLevel/Q/T=2.5 wave1, 3")
        self.assertAlmostEqual(self.number("V_LevelX"), 12.0)  # between 11.75 and 12.25
        self.assertEqual(self.number("V_rising"), 1)
        self.do("FindLevel/Q/R=(14,10) wave1, 3")
        self.assertAlmostEqual(self.number("V_LevelX"), 12.25)
        self.assertEqual(self.number("V_rising"), 0)
        # A peak between points: the parabola 9 − (x − 11.3)² on a level.
        x = 10.0 + 0.5 * np.arange(8)
        self.add("wave2", 9.0 - (x - 11.3) ** 2, x=x)
        self.do("FindPeak/Q wave2")
        self.assertAlmostEqual(self.number("V_PeakLoc"), 11.3)
        self.assertAlmostEqual(self.number("V_PeakVal"), 9.0 - 0.04)  # the higher neighbour, at 11.5
        self.do("FindPeak/Q/P wave2")
        self.assertAlmostEqual(self.number("V_PeakLoc"), 2.6)

    def test_the_edges_of_a_peak(self) -> None:
        # Second differences −1 1 | −2 | 1 around point 3: they pass 0 a
        # third of the way before and behind the top.
        self.add("wave1", [0.0, 0.0, 1.0, 4.0, 5.0, 4.0, 1.0, 0.0, 0.0])
        self.do("FindPeak/Q/P wave1")
        # 1 1 2 −2 −2 −2 2 1 1: from −2 at 3 to 2 at 2, and from 5 to 6.
        self.assertEqual([self.number(f"V_{name}") for name in ("PeakLoc", "PeakVal", "LeadingEdgeLoc", "TrailingEdgeLoc", "PeakWidth")],
                         [4.0, 5.0, 2.5, 5.5, 3.0])
        self.add("wave1", [5.0, 5.0, 4.0, 1.0, 0.0, 1.5, 4.0, 5.0, 5.0], x=20.0 - 2.0 * np.arange(9))
        self.do("FindPeak/Q/N wave1")  # a dip, on a falling axis
        # Slopes −1 before the lowest point and 1.5 behind it: 0 at 3.5 + 1/2.5.
        self.assertAlmostEqual(self.number("V_PeakLoc"), 20.0 - 2.0 * 3.9)
        self.assertEqual(self.number("V_PeakVal"), 0.0)

    def test_a_peak_on_uneven_steps(self) -> None:
        # Slopes 2 before 1, and −1 from 1 to 5: middles 0.5 and 3, so 0 at
        # 0.5 + 2.5 · 2/3. Counted by points, 2 and −4 gave 0.5 + 1/3.
        x = np.array([-2.0, -1.0, 0.0, 1.0, 5.0, 9.0, 13.0])
        y = np.array([0.0, 0.0, 1.0, 3.0, -1.0, -2.0, -2.0])
        # Second derivatives at −1 … 9: 1, 1, −1.2, 0.1875, 0.0625.
        wanted = {"PeakLoc": 0.5 + 5.0 / 3.0, "LeadingEdgeLoc": 1.0 / 2.2, "TrailingEdgeLoc": 1.0 + 4.0 * 1.2 / 1.3875}
        for tag, coords, flags in (("rising", x, ""), ("falling", x[::-1], "/R=[6,0]")):
            self.add("wave1", y if tag == "rising" else y[::-1], x=coords)
            self.do(f"FindPeak/Q{flags} wave1")
            for name, value in wanted.items():
                with self.subTest(tag, name=name):
                    self.assertAlmostEqual(self.number(f"V_{name}"), value)
        self.do("FindPeak/Q/P/R=[6,0] wave1")  # by point: 13/24 of the way from 1 to 5, at points 3 and 2
        self.assertAlmostEqual(self.number("V_PeakLoc"), 3.0 - (wanted["PeakLoc"] - 1.0) / 4.0)

    def test_a_peak_on_even_steps_is_found_as_before(self) -> None:
        # A triangle of straight slopes: where their second derivative, 0 but
        # for rounding, changes its sign depends on how it is worked out. It
        # stays y[i-1] - 2 y[i] + y[i+1], as in 1.71.0 (edges at 2 and 5.67,
        # not at 2.33 and 5.67).
        self.add("wave2", 0.1 * (4.0 - np.abs(np.arange(9.0) - 4.0)))
        self.do("FindPeak/Q wave2")
        for name, value in (("PeakLoc", 4.0), ("LeadingEdgeLoc", 2.0), ("TrailingEdgeLoc", 17.0 / 3.0)):
            with self.subTest(name=name):
                self.assertAlmostEqual(self.number(f"V_{name}"), value)

    def test_calculus_on_given_x(self) -> None:
        y = np.array([1.0, 3.0, 2.0, 6.0])
        self.add("curve", y, x=[0.0, 1.0, 3.0, 4.0])
        for command, right in (
            ("Differentiate/METH=1", [2.0, -0.5, 4.0, 4.0]), ("Differentiate/METH=2", [2.0, 2.0, -0.5, 4.0]),
            ("Differentiate/METH=1/P", [2.0, -1.0, 4.0, 4.0]), ("Integrate", [1.0, 7.0, 9.0, 15.0]),
            ("Integrate/P", [1.0, 4.0, 6.0, 12.0]), ("Integrate/T", [0.0, 2.0, 7.0, 11.0]),
            ("Integrate/METH=2", [0.0, 1.0, 7.0, 9.0, 15.0]),
        ):
            self.do(f"{command} curve/D=res")
            with self.subTest(command=command):
                np.testing.assert_allclose(self.of("res"), right)
        self.add("places", [0.0, 2.0, 3.0, 5.0])
        self.do("Integrate curve/X=places/D=res")
        np.testing.assert_allclose(self.of("res"), [2.0, 5.0, 9.0, 21.0])
        self.do("Differentiate/EP=1 curve/D=res")  # the ends left out
        self.assertEqual(self.along("res"), [1.0, 3.0])
        self.do("Make/O/W/N=4 whole = p^2", "Differentiate/METH=1 whole/D=res", "Integrate whole/D=sum1")
        np.testing.assert_allclose(self.of("res"), [1.0, 3.0, 5.0, 5.0])
        self.assertEqual((self.of("res").dtype, self.of("sum1").dtype), (np.float32, np.float32))
        # In place as with /D: the type of the counts cut sums at 65535 and
        # made every falling slope 0.
        for command, right in (
            ("Integrate", [20000, 50000, 90000, 100000]), ("Differentiate", [10000, 10000, -10000, -30000]),
            ("Differentiate/METH=1", [10000, 10000, -30000, -30000]), ("Integrate/METH=2", [0, 20000, 50000, 90000, 100000]),
        ):
            self.do("Make/O/W/U counts = {20000, 30000, 40000, 10000}", f"{command} counts")
            with self.subTest(command=command):
                self.assertEqual((self.of("counts").dtype, self.of("counts").tolist()), (np.float32, right))
        # So do the filters that go beyond the image's own values; the others
        # keep the counts.
        self.do("Make/O/D/N=(6,6) image = 1000", "image[3][3] = 60000", "Make/O/W/U/N=(6,6) counts2 = image")
        for name in ("sharpen", "point", "FindEdges", "min", "max", "median"):
            self.do("Duplicate/O image, one", "Duplicate/O counts2, other", f"MatrixFilter {name} one", f"MatrixFilter {name} other")
            with self.subTest(name=name):
                np.testing.assert_allclose(self.of("other"), self.of("one"), rtol=1e-6)
                self.assertEqual(self.of("other").dtype, np.uint16 if name in ("min", "max", "median") else np.float32)
        # Beside a step Smooth/S goes beyond the values, and Unwrap beyond the type.
        for command, values, made in (
            ("Smooth/S=2 7,", "p < 5 ? 0 : 60000", "/W/U"), ("Unwrap 200,", "mod(90 * p, 200)", "/B/U"),
        ):
            self.do(f"Make/O/D/N=10 real = {values}", f"Make/O{made}/N=10 counts = real", f"{command} real", f"{command} counts")
            with self.subTest(command=command):
                np.testing.assert_allclose(self.of("counts"), self.of("real"), rtol=1e-6)
                self.assertTrue(self.of("real").min() < 0 or self.of("real").max() > 255)
        self.refuse("Integrate/DIM=1 curve", "Differentiate/DIM=1 curve", "Integrate/DIM=-1/METH=2 cube")


class IgorWaveTests(_IgorCase):
    """Making, scaling, joining and sorting waves."""

    def test_copyscales_in_its_three_ways(self) -> None:
        # 4 points from 2 in steps of 3: 2 up to 14, the last at 11.
        self.add("source1", np.zeros(4), x=2.0 + 3.0 * np.arange(4))
        for flags, start, step in (("", 2.0, 2.0), ("/I", 2.0, 1.8), ("/P", 2.0, 3.0)):
            self.do("Make/O/N=6 dest1", f"CopyScales{flags} source1, dest1")
            np.testing.assert_allclose(self.along("dest1"), start + step * np.arange(6))
        self.do('SetScale d 0, 0, "V", source1', 'SetScale/P x 2, 3, "eV", source1', "Make/O/N=(6,2) dest2", "CopyScales source1, dest2")
        self.assertEqual((self.text("WaveUnits(dest2,-1)"), self.text("WaveUnits(dest2,0)")), ("V", "eV"))
        # Uneven energies are taken as they are by a wave as long.
        self.add("source2", np.zeros(3), x=[700.0, 701.0, 705.0])
        self.do("Make/O/N=3 dest1", "CopyScales source2, dest1")
        self.assertEqual(self.along("dest1"), [700.0, 701.0, 705.0])

    def test_setscale_in_its_three_ways(self) -> None:
        for flags, step in (("/P", 8.0), ("/I", 1.5), ("", 1.2)):
            self.do("Make/O/N=5 dest1", f"SetScale{flags} x 2, 8, dest1")
            np.testing.assert_allclose(self.along("dest1"), 2.0 + step * np.arange(5))
        self.do("SetScale x 3, 3, dest1")  # no width: steps of 1
        np.testing.assert_allclose(self.along("dest1"), 3.0 + np.arange(5))
        self.refuse("SetScale q 0, 1, dest1", "SetScale z 0, 1, dest1")

    def test_waves_joined_and_reshaped(self) -> None:
        a = self.add("wa", np.arange(6.0).reshape(2, 3))
        b = self.add("wb", 10.0 + np.arange(6.0).reshape(2, 3))
        c = self.add("wc", 20.0 + np.arange(4.0).reshape(2, 2))
        for flags, names, right in (
            ("", "wa, wb", np.stack([a, b], axis=2)), ("/NP", "wa, wb", np.hstack([a, b])),
            ("/NP=0", "wa, wb", np.vstack([a, b])), ("/NP=1", "wa, wc", np.hstack([a, c])), ("", "wa, wc", np.hstack([a, c])),
        ):
            self.do(f"Concatenate/O{flags} {{{names}}}, joined")
            with self.subTest(flags=flags, names=names):
                np.testing.assert_allclose(self.of("joined"), right)
        self.do("Concatenate {wc}, joined")  # without /O behind what is there
        np.testing.assert_allclose(self.of("joined"), np.hstack([a, c, c]))
        self.refuse("Concatenate/O {}, joined", "Concatenate {wa, wb}, wa", "Concatenate/O {wa, wb}, wa")
        self.add("cube", np.arange(24.0).reshape(2, 3, 4))
        self.do("Redimension/N=(-1,2) wa", "Redimension/N=(3,-1,2) wb")
        np.testing.assert_allclose(self.of("wa"), a[:, :2])
        right = np.zeros((3, 3, 2))
        right[:2, :, 0] = b
        np.testing.assert_allclose(self.of("wb"), right)
        self.do("Redimension/N=(3,2)/E=1 wc")  # the same numbers in memory, zeros added
        np.testing.assert_allclose(self.of("wc"), np.append(c.ravel(order="F"), [0.0, 0.0]).reshape(3, 2, order="F"))
        self.do("Redimension/N=(-1,-1,2,0) cube")
        np.testing.assert_allclose(self.of("cube"), np.arange(24.0).reshape(2, 3, 4)[:, :, :2])
        self.refuse("Redimension/N=(2,2,2,2,2) cube", "Make/N=(2,2,2,2,2) five")
        self.do("Make/O plain")
        self.assertEqual((self.of("plain").size, self.of("plain").dtype), (128, np.float32))
        self.do("Make/O table = {{1, 2, 3}, {4, 5, 6}}")
        np.testing.assert_allclose(self.of("table"), [[1, 4], [2, 5], [3, 6]])

    def test_sorting_by_one_and_two_keys(self) -> None:
        first, second = np.array([2.0, 1.0, 2.0, 1.0]), np.array([5.0, 7.0, 3.0, 6.0])
        self.add("ka", first)
        self.add("kb", second)
        self.add("img", np.arange(8.0).reshape(4, 2))
        self.do("MakeIndex {ka, kb}, order1", "MakeIndex/R {ka, kb}, order2", "Sort {ka, kb}, img")
        np.testing.assert_allclose(self.of("order1"), [3, 1, 2, 0])
        np.testing.assert_allclose(self.of("order2"), [0, 2, 1, 3])
        np.testing.assert_allclose(self.of("img"), np.arange(8.0).reshape(4, 2)[[3, 1, 2, 0]])
        self.do("Duplicate/O kb, kc", "IndexSort order1, kc", "Sort/R kb, ka, kb")
        np.testing.assert_allclose(self.of("kc"), [6.0, 7.0, 3.0, 5.0])
        np.testing.assert_allclose(self.of("kb"), [7.0, 6.0, 5.0, 3.0])
        np.testing.assert_allclose(self.of("ka"), [1.0, 1.0, 2.0, 2.0])
        self.do("Make/O/N=3 short1", "Make/O/N=4 wrong = 4")
        self.refuse("Sort {ka, short1}, kb", "Sort short1, kb", "IndexSort wrong, kb", "IndexSort short1, kb")
        self.do("Make/O/N=5 five = p", "Rotate 2, five")
        np.testing.assert_allclose(self.of("five"), [3, 4, 0, 1, 2])
        self.do("Make/O/N=5 phase = {350, 355, 5, 340, 350}", "Unwrap -360, phase")
        np.testing.assert_allclose(self.of("phase"), [350, 355, 365, 340, 350])
        self.do("Make/O/C/N=4 pairs")
        self.refuse("Unwrap 0, phase", "Unwrap 360, img", "Unwrap 360, pairs")

    def test_splitwave_keeps_scaling_units_and_note(self) -> None:
        w = self.add("cube", np.arange(24.0).reshape(2, 3, 4), x=[5.0, 7.0], z=[700.0, 701.0, 702.0, 703.0])
        self.do('SetScale d 0, 0, "V", cube', 'Note cube, "taken at noon"', "SplitWave/N=part/SCL=1/NOTE cube", "SplitWave/N=row/SDIM=1 cube")
        for layer in range(4):
            np.testing.assert_allclose(self.of(f"part{layer}"), w[:, :, layer])
            self.assertEqual(self.along(f"part{layer}", "z"), [700.0 + layer])
            np.testing.assert_allclose(self.of(f"row{3 * layer + 2}"), w[:, 2, layer])
        self.assertEqual((self.along("part1"), self.text("WaveUnits(part1,-1)"), self.text("note(part1)")), ([5.0, 7.0], "V", "taken at noon"))
        self.assertEqual((self.along("row1"), self.text("WaveUnits(row1,-1)"), self.text("note(row1)")), ([0.0, 1.0], "", ""))
        self.refuse("SplitWave/N=part cube", "SplitWave/O/SDIM=3/N=a cube", "SplitWave/O/SDIM=0/N=a cube", "SplitWave cube", 'SplitWave/NAME="a;b" cube')

    def test_fourier_windows_and_padding(self) -> None:
        from pyathina.igor_fourier import window, window_names

        # A quarter of the way in, half a way between end and middle.
        bessel = lambda z: sum((z / 2.0) ** (2 * k) / math.factorial(k) ** 2 for k in range(40))
        half = math.sqrt(0.5)
        quarter = {
            "Bartlett": 0.5, "Bartlet": 0.5, "Cos1": half, "Cos2": 0.5, "Cos3": half**3, "Cos4": 0.25, "Hamming": 0.54, "Hanning": 0.5,
            "Parzen": 0.75, "Poisson2": math.exp(-1.0), "Poisson3": math.exp(-1.5), "Poisson4": math.exp(-2.0),
            "Riemann": 2.0 / math.pi, "Blackman492": 0.35875 - 0.14128, "SFT3F": 0.26526 - 0.23474, "SFT4F": 0.21706 - 0.28294,
            **{f"KaiserBessel{a}": bessel(math.pi * a / 10 * math.sqrt(0.75)) / bessel(math.pi * a / 10) for a in (20, 25, 30)},
        }
        for name, value in quarter.items():
            self.assertAlmostEqual(window(name, 8)[2], value, places=9, msg=name)
            self.assertAlmostEqual(window(name, 8)[6], value, places=9, msg=name)
        for name in window_names():
            values = window(name, 16)
            self.assertAlmostEqual(values.max(), values[8], msg=name)  # highest in the middle
            np.testing.assert_allclose(values[1:], values[:0:-1], atol=1e-12)
        y = self.add("curve", [1.0, 4.0, 2.0, 6.0], x=0.5 * np.arange(4))
        self.do("FFT/WINF=Hanning/OUT=3/DEST=f curve", "FFT/PAD={8}/OUT=3/DEST=long curve", "FFT/RP=[0,3]/OUT=3/DEST=part curve")
        ways = lambda values, count: np.abs(np.exp(2j * np.pi * np.outer(np.arange(count // 2 + 1), np.arange(4)) / count) @ values)
        np.testing.assert_allclose(self.of("f"), ways(y * [0.0, 0.5, 1.0, 0.5], 4))
        np.testing.assert_allclose(self.of("long"), ways(y, 8))
        np.testing.assert_allclose(self.of("part"), ways(y, 4))
        np.testing.assert_allclose(self.along("long"), 0.25 * np.arange(5))  # 1 / (8 * 0.5)
        self.do("Make/O/N=(4,4) img = p*q")
        self.refuse("FFT/WINF=Hanning/DEST=f img", "FFT/RP=[0,3]/DEST=f img", "FFT/PAD={2}/DEST=f curve", "FFT/PAD={8,8}/DEST=f curve",
                    "FFT/WINF=Nothing/DEST=f curve", "FFT/RP=[0,2]/DEST=f curve", "FFT/ROWS/COLS/DEST=f img", "FFT/ROWS/DEST=f curve")


class IgorFunctionTests(_IgorCase):
    def numbers(self, *expected) -> None:
        for expression, right in expected:
            with self.subTest(expression=expression):
                found = self.number(expression)
                if isinstance(right, float) and math.isnan(right):
                    self.assertTrue(math.isnan(found), found)
                else:
                    self.assertAlmostEqual(found, right, places=9)

    def test_areas_need_nothing_that_only_numpy_2_has(self) -> None:
        self.add("even", np.array([1.0, 3.0, 2.0, 4.0]), x=10.0 + 0.5 * np.arange(4))
        with mock.patch.object(np, "trapezoid", side_effect=AttributeError, create=True):
            self.numbers(("area(even)", 3.75), ("area(even, 11.5, 10)", -3.75), ("faverage(even)", 2.5))

    def test_sums_means_and_areas_between_two_x(self) -> None:
        nan = math.nan
        self.add("even", [1.0, 5.0, 2.0, 8.0, 4.0], x=[10.0, 10.5, 11.0, 11.5, 12.0])
        self.add("fall", [4.0, 8.0, 2.0, 5.0, 1.0], x=[12.0, 11.5, 11.0, 10.5, 10.0])
        self.add("uneven", [1.0, 5.0, 2.0, 8.0], x=[700.0, 701.0, 703.0, 707.0])
        self.add("img", np.array([[1.0, 3.0], [2.0, 4.0]]), x=[0.0, 2.0])  # as one row: 1 2 3 4 at 0 2 4 6
        self.do("Make/O/N=0 none", "Make/O/N=1 one = 3")
        for name in ("even", "fall"):  # the same points, whichever way they run
            self.numbers(
                (f"sum({name})", 20), (f"sum({name}, 10.4, 11.2)", 7), (f"sum({name}, 11.2, 10.4)", 7),
                (f"sum({name}, 11.4)", 12), (f"sum({name}, -INF, 10.6)", 6), (f"mean({name}, 10.5, 11.5)", 5),
                (f"median({name}, 10.5, 12)", 4.5), (f"WaveMax({name}, 9, 10.7)", 5), (f"WaveMin({name}, 10.3, 99)", 2),
                (f"Variance({name}, 10.5, 11.5)", 9),
                # 1.5 + 1.75 + 2.5 + 3 by trapezoids; from 10.25 (3) to 10.75 (3.5).
                (f"area({name})", 8.75), (f"area({name}, 10.25, 10.75)", 1.0625 + 1.0), (f"area({name}, 10.75, 10.25)", -2.0625),
                (f"area({name}, 0, 10.5)", 1.5), (f"faverage({name})", 4.375), (f"faverage({name}, 10.25, 10.75)", 4.125),
                (f"faverage({name}, 11, 11)", nan),
            )
        self.numbers(
            ("sum(uneven, 701.4, 706)", 15), ("mean(uneven, 700, 702.5)", 8 / 3), ("area(uneven)", 3 + 7 + 20),
            ("area(uneven, 702, 705)", 1.0 * (3.5 + 2) / 2 + 2.0 * (2 + 5) / 2), ("faverage(uneven, 701, 707)", 27 / 6),
            ("area(img)", 15), ("area(img, 1, 5)", 1.75 + 5 + 3.25), ("faverage(img)", 2.5), ("sum(img, 1.5, 4)", 5),
            ("sum(none)", nan), ("area(none)", nan), ("faverage(none)", nan), ("area(one)", 0), ("WaveMax(none)", nan),
        )
        self.do("even[2] = NaN")
        self.numbers(("area(even, 10, 10.5)", 1.5), ("area(even, 10, 10.75)", nan), ("median(even)", 4.5), ("sum(even)", nan))

    def test_where_a_value_lies_in_a_wave(self) -> None:
        self.add("up", [1.0, 2.0, 2.0, 4.0, 8.0])
        self.add("down", [8.0, 4.0, 2.0, 2.0, 1.0])
        self.do("Make/O/N=0 none")
        self.numbers(
            ("BinarySearch(up, 1)", 0), ("BinarySearch(up, 2)", 2), ("BinarySearch(up, 3)", 2), ("BinarySearch(up, 8)", 4),
            ("BinarySearch(up, 0.5)", -1), ("BinarySearch(up, 9)", -2), ("BinarySearch(none, 1)", -3),
            ("BinarySearch(down, 8)", 0), ("BinarySearch(down, 5)", 0), ("BinarySearch(down, 2)", 3), ("BinarySearch(down, 1)", 4),
            ("BinarySearch(down, 9)", -1), ("BinarySearch(down, 0.5)", -2),
            ("BinarySearchInterp(up, 5)", 3.25), ("BinarySearchInterp(down, 5)", 0.75), ("BinarySearchInterp(up, 0)", math.nan),
            ("BinarySearchInterp(none, 1)", math.nan), ("interp(5, up, down)", 2 - 0.25), ("interp(5, down, up)", 1.75),
        )
        # Between rows, columns and layers: linear in each; NaN outside.
        self.add("img", np.array([[1.0, 5.0], [3.0, 7.0], [5.0, 9.0]]), x=[10.0, 12.0, 14.0], y=[0.0, 0.5])  # x − 9 + 8 y
        self.add("cube", np.fromfunction(lambda p, q, r: p + 10 * q + 100 * r, (3, 2, 2)), z=[700.0, 704.0])
        self.numbers(
            ("Interp2D(img, 11, 0.25)", 4), ("Interp2D(img, 14, 0.5)", 9), ("Interp2D(img, 14.1, 0.5)", math.nan),
            ("Interp2D(img, 11, -0.1)", math.nan), ("Interp3D(cube, 0.5, 0.25, 701)", 28), ("Interp3D(cube, 0.5, 0.25, 705)", math.nan),
            ("up(3.25)", 5), ("up[1.5]", 2), ("img[1][1]", 7), ("img(13.1)(0.3)", 9), ("img[2]", 5), ("cube[1][1][1]", 111),
            ("up[NaN]", math.nan), ("img[NaN][0]", math.nan),
        )
        self.do("Make/O/N=(2,2) picks = Interp2D(img, 11 + 2*p, 0.25 + q)", "Make/O/N=3 path = img[p][p == 1 ? NaN : 0]")
        np.testing.assert_allclose(self.of("picks"), [[4.0, np.nan], [6.0, np.nan]])
        np.testing.assert_allclose(self.of("path"), [1.0, np.nan, 5.0])

    def test_dimensions_types_and_noise(self) -> None:
        self.add("img", np.zeros((3, 4)), x=[10.0, 12.0, 14.0], y=[7.0, 6.5, 6.0, 5.5])
        self.do("Make/O/N=0 none")
        self.numbers(
            ("DimSize(img, 0)", 3), ("DimSize(img, 1)", 4), ("DimSize(img, 2)", 0), ("DimOffset(img, 1)", 7), ("DimDelta(img, 1)", -0.5),
            ("DimDelta(img, 2)", 1), ("WaveDims(img)", 2), ("WaveDims(none)", 0), ("rightx(img)", 16), ("numpnts(img)", 12),
            ("x2pnt(img, 13.1)", 2), ("pnt2x(img, 1.9)", 12), ("ScaleToIndex(img, 5.8, 1)", 2), ("IndexToScale(img, 3, 1)", 5.5),
            ("ScaleToIndex(img, 5, 2)", math.nan), ("sign(-3)", -1), ("sign(0)", 1), ("limit(7, 1, 5)", 5), ("limit(-7, 1, 5)", 1),
            ("min(4, 2, 3)", 2), ("max(4, 2, 5)", 5), ("mod(-7, 3)", -1), ("binomial(5, 2)", 10), ("numtype(3)", 0), ("numtype(-INF)", 1),
        )
        for flags, code in (("/S", 2), ("/D", 4), ("/B", 8), ("/W", 16), ("/I", 32), ("/L", 128), ("/B/U", 72), ("/W/U", 80), ("/C", 3), ("/C/D", 5),
                            ("/Y=4", 4), ("/Y=0x50", 80), ("/Y=3", 3), ("/Y=0x20", 32)):
            self.do(f"Make/O{flags}/N=2 kind")
            self.assertEqual(self.number("WaveType(kind)"), code, flags)
        self.assertEqual((self.number("WaveType(kind, 1)"), self.number("WaveType(kind, 2)")), (1, 1))
        self.do("Make/O/D/N=2 kind = 3.5", "Redimension/Y=0x10 kind")
        self.assertEqual((self.of("kind").dtype, self.of("kind").tolist()), (np.int16, [4, 4]))
        # Noise of the size asked for: ten thousand points each.
        self.do("SetRandomSeed 0.5", "Make/O/D/N=10000 even = enoise(3), normal = gnoise(3), rare = poissonNoise(9)",
                "Make/O/D/N=10000 heads = binomialNoise(100, 0.2), waits = expNoise(3)")
        even = self.of("even")
        self.assertTrue(-3.0 <= even.min() < -2.99 and 2.99 < even.max() <= 3.0)
        for name, mean, deviation in (("even", 0.0, math.sqrt(3.0)), ("normal", 0.0, 3.0), ("rare", 9.0, 3.0), ("heads", 20.0, 4.0), ("waits", 3.0, 3.0)):
            self.assertAlmostEqual(self.of(name).mean(), mean, delta=0.2, msg=name)
            self.assertAlmostEqual(self.of(name).std(), deviation, delta=0.15, msg=name)

    def test_text_and_lists(self) -> None:
        for expression, right in (
            ('strsearch("abcabc", "bc", 0)', 1), ('strsearch("abcabc", "bc", 2)', 4), ('strsearch("abcabc", "BC", 0)', -1),
            ('strsearch("abcabc", "BC", 0, 2)', 1), ('strsearch("abcabc", "bc", INF, 1)', 4), ('strsearch("abcabc", "bc", 3, 1)', 1),
            ('strsearch("abcabc", "a", 3, 1)', 3), ('strsearch("abcabc", "bc", -5)', 1), ('strsearch("abcabc", "c", 99)', 5),
            ('strsearch("abcabc", "a", NaN)', -1), ('CmpStr("a", "B")', -1), ('CmpStr("b", "A")', 1), ('CmpStr("a", "A")', 0),
            ('CmpStr("a", "A", 1)', 1), ('CmpStr("a", "b", 2)', 1), ('CmpStr("b", "b", 2)', 0),
            ('WhichListItem("b", "a;b;c;b;")', 1), ('WhichListItem("b", "a;b;c;b;", ";", 2)', 3), ('WhichListItem("B", "a;b;")', -1),
            ('WhichListItem("B", "a;b;", ";", 0, 0)', 1), ('WhichListItem("a", "", ";", 0)', -1), ('WhichListItem("a", "a;b;", ";", 2)', -1),
            ('FindListItem("bb", "a;bb;c;")', 2), ('FindListItem("c", "a;bb;c")', 5), ('FindListItem("a", "a;b;a;", ";", 1)', 4),
            ('FindListItem("", "a;b;")', -1), ('ItemsInList("a;b;;")', 3), ('ItemsInList("")', 0), ('str2num("0x1F")', 31), ('str2num("-2.5e1 V")', -25),
            ('NumberByKey("k", "a:1;K:7;")', 7), ('NumberByKey("k", "a:1;K:7;", ":", ";", 1)', math.nan), ('StringMatch("abc", "a*")', 1),
            ('StringMatch("abc", "!a*")', 0), ('char2num("A")', 65), ('strlen("Å")', 2), ("date2secs(1904, 1, 2)", 86400),
            ("date2secs(2026, 12, 23)", 3880828800), ("date2secs(NaN, 1, 1)", math.nan), ("date2secs(-1, 1, INF)", math.nan),
        ):
            self.numbers((expression, right))
        for expression, right in (
            ('SelectString(0, "a", "b")', "a"), ('SelectString(-2, "a", "b")', "b"), ('SelectString(-2, "a", "b", "c")', "a"),
            ('SelectString(0, "a", "b", "c")', "b"), ('SelectString(2, "a", "b", "c")', "c"), ('SelectString(NaN, "a", "b")', ""),
            ('StringFromList(1, "a;b;c")', "b"), ('StringFromList(3, "a;b;c")', ""), ('StringFromList(1, "a;b;c;d", ";", 2)', "c"),
            ('RemoveListItem(1, "a;b;c;")', "a;c;"), ('RemoveListItem(2, "a;b;c")', "a;b;"), ('RemoveListItem(0, "a;b;c;", ";", 2)', "a;c;"),
            ('RemoveListItem(3, "a;b;c;")', "a;b;c;"), ('RemoveFromList("b;c", "a;b;c;d;")', "a;d;"), ('RemoveFromList("B", "a;b;")', "a;b;"),
            ('RemoveFromList("B", "a;b;", ";", 0)', "a;"), ('AddListItem("z", "a;b;", ";", 1)', "a;z;b;"), ('AddListItem("z", "a;")', "z;a;"),
            ('ReplaceString("a", "aAbA", "x")', "xxbx"), ('ReplaceString("a", "aAba", "x", 1)', "xAbx"), ('ReplaceString("a", "aaa", "x", 0, 2)', "xxa"),
            ('ReplaceString("", "abc", "x")', "abc"), ('SortList("b;C;a;")', "C;a;b;"), ('SortList("b;C;a;", ";", 4)', "a;b;C;"),
            ('SortList("10;9;x;1;", ";", 2)', "1;9;10;x;"), ('SortList("10;9;1;", ";", 3)', "10;9;1;"), ('SortList("w10;w9;", ";", 16)', "w9;w10;"),
            ('SortList("b;a;b;", ";", 32)', "a;b;"), ('SortList("b;a;B;", ";", 36)', "a;b;"), ('num2istr(2.5)', "3"), ('num2istr(123456789)', "123456789"),
            ('num2str(1/3)', "0.33333"), ('num2str(1/3, "%.2f")', "0.33"), ('TrimString("  a  b ")', "a  b"), ('TrimString("  a  b ", 1)', "a b"),
            ('RemoveEnding("a;b;")', "a;b"), ('RemoveEnding("a.txt", ".TXT")', "a"), ('StringByKey("b", "a=1,B=2", "=", ",")', "2"),
            ('num2char(65)', "A"), ('PadString("ab", 4, 0x2e)', "ab.."), ('LowerStr("AB") + UpperStr("ab")', "abAB"),
        ):
            with self.subTest(expression=expression):
                self.assertEqual(self.text(expression), right)

    def test_parts_of_a_string_and_of_the_folder(self) -> None:
        self.do('String word = "abcdef"')
        for part, right in (("[1]", "b"), ("[1,3]", "bcd"), ("[2,INF]", "cdef"), ("[,2]", "abc"), ("[3,]", "def"), ("[4,2]", ""), ("[-3,1]", "ab"), ("[9]", ""), ("[]", "abcdef")):
            with self.subTest(part=part):
                self.assertEqual(self.text(f"word{part}"), right)
        self.do('word[1,2] = "XYZ"')
        self.assertEqual(self.text("word"), "aXYZdef")
        self.do('word[0] = "_"')  # one number: put in before that character, as in Igor
        self.assertEqual(self.text("word"), "_aXYZdef")
        self.do("NewDataFolder/O/S root:sub", "Make/N=2 inner", "Variable number1 = 3", 'String text1 = "t"', "NewDataFolder below")
        listing = self.text("ReplaceString(num2char(13), DataFolderDir(-1), \"\")")
        for part in ("FOLDERS:below;", "WAVES:inner;", "VARIABLES:number1;", "STRINGS:word,text1;"):
            self.assertIn(part, listing)
        for mode, part in ((1, "FOLDERS:below;"), (2, "WAVES:inner;"), (4, "VARIABLES:number1;"), (8, "STRINGS:word,text1;")):
            found = self.text(f'ReplaceString(num2char(13), DataFolderDir({mode}), "")')
            self.assertTrue(found.startswith(part), found)
            self.assertEqual(found.count(":"), 1)
        self.assertEqual((self.text("GetDataFolder(0)"), self.text("GetDataFolder(1)")), ("sub", "root:sub:"))
        for expression, right in (('exists("inner")', 1), ('exists("number1")', 2), ('exists("sin")', 3), ('exists("Make")', 4), ('exists("nothing")', 0)):
            self.numbers((expression, right))

    def test_printf_as_in_c(self) -> None:
        for call, right in (
            ('"%d %i|%5d|%-5d|%05d", 2.5, -2.5, 42, 42, 42', "3 -3|   42|42   |00042"), ('"%x %X %o %u", 255, 255, 8, 7', "ff FF 10 7"),
            ('"%x", -1', "f" * 16), ('"%b %8b %-4b|", 5, 5, 2', "101      101 10  |"), ('"%.4b", 5', "0101"), ('"%c%c", 65, 98', "Ab"),
            ('"%.2f %8.3f %g %e", 1/3, 2/3, 1e-7, 1234.5', "0.33    0.667 1e-07 1.234500e+03"), ('"%5.1f%%", 12.345', " 12.3%"),
            ('"%*d|%.*f", 4, 7, 2, 1/3', "   7|0.33"), ('"%5s|%-5s|%.2s", "ab", "ab", "abcd"', "   ab|ab   |ab"),
            ('"%d %5.1f %g", NaN, INF, -INF', "NaN   inf -inf"), ('"%.1W1Ps %.0W0PV", 0.0123, 4500', "12.3 ms 4kV"),
        ):
            with self.subTest(call=call):
                self.do(f"String/G out; sprintf out, {call}")
                self.assertEqual(self.text("out"), right)
        self.refuse('printf "%d %d", 1', 'printf "%d", "a"', 'printf "%d", w1')


class IgorAssignmentTests(_IgorCase):
    def test_points_named_by_lists_and_index_waves(self) -> None:
        self.do("Make/O/N=6 w = p", "Make/O/N=2 at = {4, 1}", "w[at] = -p")
        np.testing.assert_allclose(self.of("w"), [0, -1, 2, 3, -4, 5])
        self.do("Make/O/N=2 values1 = {7, 8}", "w[at] = {values1}", "w[at] += 1")
        np.testing.assert_allclose(self.of("w"), [0, 9, 2, 3, 8, 5])
        self.do("Make/O/N=(3,4) m = 10*p + q", "Make/O/N=(2,2) both = {{2, 0}, {3, 1}}", "m[both] = -1")  # (2,3) and (0,1)
        right = np.add.outer(10.0 * np.arange(3), np.arange(4.0))
        right[2, 3] = right[0, 1] = -1.0
        np.testing.assert_allclose(self.of("m"), right)
        self.do("m[at] = 0")  # one column of numbers: the points as they lie in memory
        self.assertEqual((self.of("m")[1, 1], self.of("m")[1, 0]), (0, 0))
        self.do("Make/O/N=2 out = {1, 12}")
        self.refuse("w[out] = 0", "m[out] = 0")
        self.do("w = {1, 2, 3}", "w[1] = {20, 30, 40}", "Make/O/N=(2,2) n", "n = {{1, 2}, {3, 4}}")
        np.testing.assert_allclose(self.of("w"), [1, 20, 30, 40])
        np.testing.assert_allclose(self.of("n"), [[1, 3], [2, 4]])
        self.do("w = {5, 6, 7, 8, 9}", "w[0, INF; 2] = {1, 2, 3}", "w[4] *= 2", "w[1, 3] -= 1")
        np.testing.assert_allclose(self.of("w"), [1, 5, 1, 7, 6])

    def test_whole_numbers_are_rounded_and_held_to_their_type(self) -> None:
        self.do("Make/O/B/N=6 small = {-2.5, -0.4, 2.5, 200, -200, NaN}")
        self.assertEqual(self.of("small").tolist(), [-3, 0, 3, 127, -128, 0])
        self.do("Make/O/W/U/N=4 counts = {-1, 0.5, 65535.4, 70000}")
        self.assertEqual(self.of("counts").tolist(), [0, 1, 65535, 65535])
        self.refuse("small = cmplx(1, 2)")

    def test_a_wave_that_reads_itself(self) -> None:
        self.do("Make/O/D/N=5 w = 1", "w[1, ] = w[p-1] * 2")
        np.testing.assert_allclose(self.of("w"), [1, 2, 4, 8, 16])
        self.do("w = p", "w = w[4-p]")  # the first half is set before it is read
        np.testing.assert_allclose(self.of("w"), [4, 3, 2, 3, 4])
        self.do("SetScale/P x 10, 0.5, w", "w = x", "w[1, ] = w(x - 0.5) + 1", "Make/O/D/N=(3,3) m = 1", "m[1, ][] = m[p-1][q] + q")
        np.testing.assert_allclose(self.of("w"), [10, 11, 12, 13, 14])
        np.testing.assert_allclose(self.of("m"), [[1, 1, 1], [1, 2, 3], [1, 3, 5]])
        self.do("m = 1", "m[][1, ] = m[p][q-1] * 3")
        np.testing.assert_allclose(self.of("m"), [[1, 3, 9]] * 3)
        self.do("Make/O/N=3 a = {1, 0, 1}, b = {1, 1, 0}", "Make/O/N=3 both = a && b, any = a || b, choice = a ? 10*p : -1")
        np.testing.assert_allclose(self.of("both"), [1, 0, 0])
        np.testing.assert_allclose(self.of("any"), [1, 1, 1])
        np.testing.assert_allclose(self.of("choice"), [0, -1, 20])

    def test_waves_printed_in_full(self) -> None:
        self.do("Make/O/D/N=3 w = p + 1/3", "Make/O/N=0 none", "Make/O/N=(2,2) m = p + 10*q")
        self.assertEqual(self.printed("Print w"), ["w[0]= {0.333333,1.33333,2.33333}"])
        self.assertEqual(self.printed("Print none"), ["none[0]= {}"])
        self.assertEqual(self.printed("Print m"), ["m[0][0]= {0,1}", "m[0][1]= {10,11}"])
        self.assertEqual(self.printed("Print 1/3, 2, \"a\""), ["0.333333  2  a"])


class MatrixOpTests(_IgorCase):
    def test_every_function_against_numpy(self) -> None:
        a = self.add("a", np.array([[2.0, 1.0, 0.5], [0.0, 3.0, 1.0], [1.0, -1.0, 4.0]]))
        b = self.add("b", np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 7.0]]))
        u = self.add("u", np.array([1.0, 2.0, 4.0]))
        v = self.add("v", np.array([3.0, -1.0]))
        rowwise = b / np.sqrt((b**2).sum(axis=1, keepdims=True))
        columnwise = b / np.sqrt((b**2).sum(axis=0))
        for formula, right in (
            ("a x b", a @ b), ("a x u", (a @ u)[:, None]), ("b^t x a", b.T @ a), ("2 x b", 2 * b), ("u . u", 21), ("b . b", 104), ("inv(a)", np.linalg.inv(a)),
            ("det(a)", 2 * 13 + 1 * (1 * 1 - 0.5 * 3)), ("Trace(a)", 9), ("identity(2)", np.eye(2)), ("identity(2,3)", np.eye(2, 3)), ("const(2,3,7)", np.full((2, 3), 7.0)),
            ("outerProduct(u, v)", np.outer(u, v)), ("kronProd(b, a)", np.kron(b, a)), ("getDiag(a, 0)", [[2], [3], [4]]), ("getDiag(a, 1)", [[1], [1]]),
            ("getDiag(a, -1)", [[0], [-1]]), ("getDiag(b, 1)", [[2]]), ("getDiag(b, -2)", [[5]]), ("diagonal(u)", np.diag(u)), ("diagRC(u, 3, 2)", [[1, 0], [0, 2], [0, 0]]),
            ("triDiag(v, u, v)", [[1, 3, 0], [3, 2, -1], [0, -1, 4]]), ("productDiagonal(a, 0)", 24), ("Frobenius(b)", math.sqrt(104)), ("oneNorm(a)", 5.5),
            ("normP(u, 3)", 73 ** (1 / 3)), ("covariance(b)", [[4, 5], [5, 19 / 3]]), ("sum(b)", 22), ("mean(b)", 22 / 6), ("sumSqr(b)", 104), ("maxVal(b)", 7), ("minVal(a)", -1),
            ("sumCols(b)", [[9, 13]]), ("sumRows(b)", [[3], [7], [12]]), ("averageCols(b)", [[3, 13 / 3]]), ("varCols(b)", [[4, 19 / 3]]), ("productCols(b)", [[15, 56]]),
            ("normalize(b)", b / math.sqrt(104)), ("normalizeCols(b)", columnwise), ("normalizeRows(b)", rowwise),
            ("subtractMean(b, 0)", b - 22 / 6), ("subtractMean(b, 1)", b - [3, 13 / 3]), ("subtractMean(b, 2)", b - [[1.5], [3.5], [6]]), ("subtractMin(a)", a + 1),
            ("scaleCols(b, v)", b * [3, -1]), ("scaleRows(b, u)", b * [[1], [2], [4]]), ("catCols(b, u)", np.column_stack([b, u])), ("catRows(b, b)", np.vstack([b, b])),
            ("rowRepeat(v, 2)", [[3, -1]] * 2), ("colRepeat(v, 3)", [[3] * 3, [-1] * 3]), ("redimension(b, 2, 3)", [[1, 5, 4], [3, 2, 7]]), ("redimension(v, 2, 2)", [[3, 0], [-1, 0]]),
            ("subRange(a, 1, 2, 0, 1)", a[1:3, 0:2]), ("rotateRows(b, 1)", b[[2, 0, 1]]), ("rotateCols(a, 1)", a[:, [2, 0, 1]]), ("removeCol(a, 1)", a[:, [0, 2]]),
            ("row(a, 1)", a[1:2]), ("col(a, 1)", a[:, 1:2]), ("intMatrix(b)", [[1, 3], [4, 10], [9, 22]]), ("maxCols(a)", [[2], [3], [4]]), ("minRows(b)", [[1], [3], [5]]),
            ("backwardSub(getU, u)", None), ("forwardSub(getL, u)", None), ("chol(a x a^t)", None), ("scale(b, 0, 1)", (b - 1) / 6), ("abs(a)", np.abs(a)),
            ("numRows(b)", 3), ("numCols(b)", 2), ("numPoints(b)", 6), ("b + 1 - b / 2", 1 + b / 2), ("-b", -b),
        ):
            if right is None:
                continue
            with self.subTest(formula=formula):
                self.do(f"MatrixOp/O res = {formula}")
                right = np.asarray(right, dtype=float)
                found = self.of("res")
                self.assertEqual(found.size, right.size)
                np.testing.assert_allclose(found.reshape(right.shape), right, atol=1e-12)
                if min(right.shape or (0,)) > 1:
                    self.assertEqual(found.shape, right.shape)
        upper, lower = np.triu(a), np.tril(a)
        self.add("up", upper)
        self.add("low", lower)
        self.do("MatrixOp/O r1 = backwardSub(up, u)", "MatrixOp/O r2 = forwardSub(low, u)", "MatrixOp/O r3 = chol(a x a^t)")
        np.testing.assert_allclose(upper @ self.of("r1").ravel(), u)
        np.testing.assert_allclose(lower @ self.of("r2").ravel(), u)
        np.testing.assert_allclose(self.of("r3").T @ self.of("r3"), a @ a.T)
        np.testing.assert_allclose(np.tril(self.of("r3"), -1), 0.0, atol=1e-12)

    def test_layers_chunks_and_beams(self) -> None:
        cube = self.add("cube", np.random.default_rng(3).normal(size=(3, 4, 5)))
        four = self.add("four", np.random.default_rng(4).normal(size=(3, 4, 5, 2)))
        for formula, right in (
            ("layer(cube, 3)", cube[:, :, 3]), ("layer(four, 3, 1)", four[:, :, 3, 1]), ("layer(four, 3)", four[:, :, 3, 0]),
            ("chunk(four, 1)", four[..., 1]), ("layerStack(four, 2)", four[:, :, 2, :]), ("beam(cube, 2, 1)", cube[2, 1, :]),
            ("sumBeams(cube)", cube.sum(axis=2)), ("transposeVol(cube, 2)", cube.transpose(1, 2, 0)), ("transposeVol(cube, 4)", cube.transpose(2, 0, 1)),
            ("sumND(cube)", cube.sum()), ("mean(cube)", cube.mean(axis=(0, 1))), ("subtractMean(cube, 0)", cube - cube.mean(axis=(0, 1))),
        ):
            with self.subTest(formula=formula):
                self.do(f"MatrixOp/O res = {formula}")
                np.testing.assert_allclose(self.of("res").reshape(np.shape(right)), right)
        self.do("Make/O/N=(2,3) flat")
        self.refuse("MatrixOp/O res = flat x flat", "MatrixOp/O res = inv(flat)", "MatrixOp/O res = beam(flat, 0, 0)", "MatrixOp/O res = chunk(cube, 0)",
                    "MatrixOp/O res = layer(cube, 0, 0)", "MatrixOp/O res = layerStack(cube, 0)", "MatrixOp/O res = subtractMean(flat, 3)",
                    "MatrixOp/O res = transposeVol(flat, 1)", "MatrixOp/O res = transposeVol(cube, 6)", "MatrixOp/O res = identity(0)", "MatrixOp/O res = identity(1.5)",
                    "MatrixOp/O res = beam(cube, 3, 0)", "MatrixOp/O res = beam(cube, 0, 4)", "MatrixOp/O res = getDiag(flat, 3)", "MatrixOp/O res = kronProd(cube, flat)",
                    "MatrixOp/O res = const(2, 2, flat)", "MatrixOp/O res = flat . cube")


if __name__ == "__main__":
    unittest.main()
