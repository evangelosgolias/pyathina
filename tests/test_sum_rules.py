"""XMCD sum rules: the edge steps through points, the integrals and moments,
the error bars from the noise, the window and its place in the app."""

from __future__ import annotations

import csv
import math
import os
import tempfile
import time
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import app_settings, use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtCore import QRectF
from PyQt6.QtWidgets import QApplication

from pyathina import peak_fit as pf
from pyathina import sum_rules as sr
from pyathina import xas_edges as xe
from pyathina.analysis import get_analysis_metadata
from pyathina.app import MainWindow
from pyathina.edge_steps_editor import EdgeStepsEditor, handle_names
from pyathina.models import ImageStack
from pyathina.sum_rules_window import SumRulesWindow
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose

X = np.round(np.arange(695.0, 740.0001, 0.1), 4)
# The steps of the synthetic Fe spectra: erf steps 2 : 1 that are flat at
# the pre- and post-edge points, so the integrals are known exactly.
STEPS = xe.EdgeSteps(
    pre=700.0, edges=(707.0, 720.0), post=735.0, ratio=2.0, width=1.0,
    shape="erf", average=0.5,
)
# The white lines hold 3.0 (L₃) and 1.5 (L₂) above the unit edge step, the
# XMCD −0.6 (L₃) and +0.3 (L₂): p = −0.6, q = −0.3, r = 2 × 4.5 = 9.
P, Q, R = -0.6, -0.3, 9.0


def gauss(x, centre: float, fwhm: float, area: float = 1.0) -> np.ndarray:
    sigma = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    return area * np.exp(-0.5 * ((x - centre) / sigma) ** 2) / (sigma * math.sqrt(2.0 * math.pi))


def fe_mean(x=X) -> np.ndarray:
    return 0.2 + xe.step_sum(x, STEPS) + gauss(x, 708.0, 2.0, 3.0) + gauss(x, 721.0, 2.4, 1.5)


def fe_spectra(noise: float = 0.0, seed: int = 0, scale: float = 1.0, offset: float = 0.0, x=X):
    mean = fe_mean(x)
    xmcd = P * gauss(x, 707.8, 1.8) + (Q - P) * gauss(x, 720.6, 2.2)
    rng = np.random.default_rng(seed)
    w1 = mean + xmcd / 2.0 + (rng.normal(0.0, noise, x.size) if noise else 0.0)
    w2 = mean - xmcd / 2.0 + (rng.normal(0.0, noise, x.size) if noise else 0.0)
    return x, offset + scale * w1, offset + scale * w2


def fe_settings(**changes) -> sr.SumRuleSettings:
    settings = sr.SumRuleSettings(steps=STEPS.copy(), edge="l23", element="Fe", holes=3.39)
    for name, value in changes.items():
        setattr(settings, name, value)
    return settings


class EdgeStepTests(unittest.TestCase):
    def test_the_steps_pass_through_the_levels(self) -> None:
        steps = STEPS.copy()
        steps.shape = "arctan"  # long tails: the points still get the levels
        steps.width = 3.0
        levels = (0.25, 1.4)
        curve = xe.edge_step_curve([steps.pre, steps.post], steps, levels)
        np.testing.assert_allclose(curve, levels, atol=1e-12)
        heights = xe.step_heights(steps, levels)
        self.assertAlmostEqual(heights[0] / heights[1], 2.0)
        # The tails reach the points: the steps are a little higher.
        self.assertGreater(sum(heights), levels[1] - levels[0])
        steps.edge_set, steps.ratio = "m45", 1.5
        heights = xe.step_heights(steps, levels)
        self.assertAlmostEqual(heights[0] / heights[1], 1.5)

    def test_points_out_of_order_or_without_levels_raise(self) -> None:
        steps = STEPS.copy()
        steps.edges = (720.0, 707.0)
        with self.assertRaisesRegex(ValueError, "must be in order"):
            xe.edge_step_curve(X, steps, (0.0, 1.0))
        steps = STEPS.copy()
        steps.post = 706.0  # before the edges
        with self.assertRaisesRegex(ValueError, "must be in order"):
            xe.edge_step_curve(X, steps, (0.0, 1.0))
        with self.assertRaisesRegex(ValueError, "no levels"):
            xe.edge_step_curve(X, STEPS.copy())

    def test_the_split_with_a_stronger_second_line(self) -> None:
        # The highest point between the edges lies on the rise of the second line then, and p went on to it.
        lines = np.exp(-0.5 * ((X - 708.0) / 1.5) ** 2), np.exp(-0.5 * ((X - 721.0) / 1.5) ** 2)
        for order in (slice(None), slice(None, None, -1)):
            for second in (0.5, 1.0, 2.0, 5.0):
                y = xe.step_sum(X, STEPS) + 2.0 * lines[0] + 2.0 * second * lines[1]
                between = (X > 709.0) & (X < 719.0)
                with self.subTest(second=second):
                    split = xe.white_line_split(X[order], y[order], STEPS)
                    self.assertAlmostEqual(split, X[between][np.argmin(y[between])], delta=0.11)
        self.assertAlmostEqual(xe.white_line_split(X, X - 690.0, STEPS), 713.5)  # it only rises: half-way

    def test_the_split_of_lines_that_are_dips(self) -> None:
        # (Transmitted intensities: the deepest place was the first line itself, and half of it was left out.)
        rng = np.random.default_rng(1)
        lines = np.exp(-0.5 * ((X - 708.0) / 1.5) ** 2), np.exp(-0.5 * ((X - 721.0) / 1.5) ** 2)
        for second in (0.3, 1.0, 2.0):
            for slope in (-0.02, 0.0, 0.01):
                for first_edge in (704.0, 707.0, 709.0):  # also typed on the far side of the line
                    steps = xe.EdgeSteps(pre=701.0, edges=(first_edge, 720.0), post=735.0)
                    y = xe.step_sum(X, STEPS) + 2.0 * (lines[0] + second * lines[1]) + slope * (X - 700.0)
                    y = y + rng.normal(0.0, 0.01, X.size)
                    with self.subTest(second=second, slope=slope, first_edge=first_edge):
                        split = xe.white_line_split(X, y, steps)
                        self.assertTrue(711.0 < split < 717.5, split)
                        self.assertEqual(xe.white_line_split(X, 7.0 - y, steps), split)
        _x, w1, w2 = fe_spectra()
        upright = sr.analyse(X, w1, w2, fe_settings(match=False))
        turned = sr.analyse(X, 5.0 - w1, 5.0 - w2, fe_settings(match=False))
        self.assertAlmostEqual(turned.moments["spin"], upright.moments["spin"], places=9)

    def test_the_split_of_weak_lines_on_a_long_or_curved_background(self) -> None:
        # (The tail of weak lines lies below a line from the pre- to the post-edge point, like a dip.)
        def line(x, at, width):
            return 1.0 / (1.0 + ((x - at) / width) ** 2)

        for start in (873.0, 913.0):
            x = np.arange(start, 970.0, 0.25)
            steps = xe.EdgeSteps(pre=start + 3.0, edges=(932.7, 952.3), post=967.0, edge_set="l23")
            edges = [0.5 + np.arctan((x - at) / 0.3) / np.pi for at in steps.edges]
            for height in (0.3, 0.5, 2.0):
                lines = line(x, 933.6, 1.1) + 0.44 * line(x, 953.2, 1.5)
                # A weaker peak of the first line, 3 eV after it: the gap before it is no split.
                lines = height * (lines + 0.3 * line(x, 936.6, 0.5))
                for curved in (0.0, 1.0):
                    y = (2.0 * edges[0] + edges[1]) / 3.0 + lines + curved * np.exp((start - x) / 30.0)
                    for name, signal in (("upright", y), ("dips", 5.0 - y)):
                        with self.subTest(start=start, height=height, curved=curved, lines=name):
                            self.assertTrue(938.5 < xe.white_line_split(x, signal, steps) < 950.5)

    def test_a_level_one_step_beyond_the_data(self) -> None:
        y = fe_mean()
        for end, known in ((734.9, True), (734.8, False)):
            keep = X <= end + 1e-6
            with self.subTest(end=end):
                if known:
                    self.assertEqual(xe.point_level(X[keep], y[keep], 735.0, 0.0), y[keep][-1])
                else:
                    with self.assertRaisesRegex(ValueError, "no level at 735"):
                        xe.point_level(X[keep], y[keep], 735.0, 0.0)

    def test_a_level_beyond_the_data_is_refused(self) -> None:
        y = fe_mean()
        keep = X <= 721.0  # on the second white line, which was taken for the level at 735
        with self.assertRaisesRegex(ValueError, "no level at 735"):
            xe.normalize_by_points(X[keep], y[keep], STEPS)
        with self.assertRaisesRegex(ValueError, "no level at 700"):
            xe.point_level(X[X > 707.0][::-1], y[X > 707.0][::-1], 700.0, 0.5)
        beside = np.abs(X - 735.0) > 0.6  # a gap between two values is no end
        self.assertAlmostEqual(xe.point_level(X[beside], y[beside], 735.0, 0.5), 1.2, places=6)
        self.assertEqual(xe.point_level(X, y, X[-1] + 1e-12, 0.0), y[-1])

    def test_the_error_of_the_edge_step(self) -> None:
        """Against the scatter of 300 spectra: readings repeated at each
        energy, and points that lie between two energies."""
        for repeats, moved in ((1, 0.0), (4, 0.0), (9, 0.0), (1, 0.025), (1, 0.05), (4, 0.05)):
            steps = STEPS.copy()
            steps.average = 0.5 if moved == 0.0 else 0.01
            steps.pre, steps.post = steps.pre + moved, steps.post + moved
            rng = np.random.default_rng(3)
            x = np.repeat(X, repeats)
            found = [
                xe.normalize_by_points(x, np.repeat(fe_mean(), repeats) + rng.normal(0.0, 0.01, x.size), steps)[1]
                for _ in range(300)
            ]
            told = np.mean([one["edge_step_error"] for one in found])
            with self.subTest(repeats=repeats, moved=moved):
                self.assertAlmostEqual(told / np.std([one["edge_step"] for one in found], ddof=1), 1.0, delta=0.12)

    def test_levels_in_any_unit(self) -> None:
        y = fe_mean() + 0.3 * np.exp(-((X - 734.6) / 0.2) ** 2)
        levels = [xe.point_level(X * unit, y, 735.1 * unit, 0.5 * unit) for unit in (1.0, 0.001, 1000.0)]
        np.testing.assert_allclose(levels, levels[0], rtol=1e-12)  # in meV the reading at 734.6 was left out
        # Of an energy read three times each reading counts.
        weights = xe.level_weights(np.array([1.0, 2.0, 3.0]), 1.5, 0.6, np.array([3, 1, 1]))
        np.testing.assert_allclose(weights, [0.75, 0.25, 0.0])

    def test_normalize_by_points(self) -> None:
        normalized, details = xe.normalize_by_points(X, fe_mean(), STEPS)
        self.assertAlmostEqual(float(normalized[np.argmin(abs(X - 700.0))]), 0.0, places=9)
        self.assertAlmostEqual(float(normalized[np.argmin(abs(X - 735.0))]), 1.0, places=9)
        self.assertEqual(details["method"], "points")
        self.assertAlmostEqual(details["edge_step"], 1.0, places=9)
        self.assertAlmostEqual(details["pre_level"], 0.2, places=9)
        with self.assertRaisesRegex(ValueError, "edge step is zero"):
            xe.normalize_by_points(X, np.ones_like(X), STEPS)

    def test_a_small_edge_step_is_not_zero(self) -> None:
        # Steps below 1e-12 were (2026-12-13): spectra in A.
        for normalize in (
            lambda y: xe.normalize_by_points(X, y, STEPS)[0],
            lambda y: pf.normalize_xas(X, y, pre=(695.0, 703.0), post=(728.0, 745.0))[0],
        ):
            expected = normalize(fe_mean())
            np.testing.assert_allclose(normalize(fe_mean() * 1e-14), expected, rtol=1e-9, atol=1e-9)
            for zero in (np.zeros(X.size), np.full(X.size, 3e7), 1.0 + 1e-15 * (X > 715.0)):
                with self.assertRaisesRegex(ValueError, "edge step is zero"):
                    normalize(zero)

    def test_the_edges_are_found_on_the_inflection_points(self) -> None:
        found = xe.find_edge_points(X, fe_mean(), edge_set="l23", splitting=13.1)
        steps = found.steps
        self.assertEqual(len(steps.edges), 2)
        self.assertAlmostEqual(steps.edges[0], 707.0, delta=0.4)
        self.assertAlmostEqual(steps.edges[1], 720.0, delta=0.4)
        self.assertEqual(found.peaks, (708.0, 721.0))
        self.assertTrue(X[0] < steps.pre < 702.0)
        self.assertTrue(733.0 < steps.post < X[-1])
        self.assertAlmostEqual(found.split, 714.0, delta=0.5)
        # Found again between points that stay.
        moved = STEPS.copy()
        moved.edges = (704.0, 726.0)
        edges = xe.inflection_edges(X, fe_mean(), moved, splitting=13.1)
        np.testing.assert_allclose(edges, steps.edges, atol=0.3)
        self.assertEqual((moved.pre, moved.post), (700.0, 735.0))
        with self.assertRaisesRegex(ValueError, "eight points"):
            xe.find_edge_points(X[:5], fe_mean()[:5])

    def test_the_edges_are_guessed_from_the_energy_range(self) -> None:
        guess = xe.guess_edges(X, fe_mean())
        self.assertEqual((guess.edge_set, guess.symbol), ("l23", "Fe"))
        self.assertAlmostEqual(guess.splitting, 13.1, places=6)
        oxygen = np.arange(525.0, 560.0, 0.1)
        guess = xe.guess_edges(
            oxygen, 1.0 / (1.0 + np.exp(-(oxygen - 532.0) / 0.5)) + gauss(oxygen, 533.0, 1.5, 2.0)
        )
        self.assertEqual((guess.edge_set, guess.symbol), ("k", ""))
        barium = np.arange(770.0, 812.0, 0.1)
        guess = xe.guess_edges(barium, gauss(barium, 781.0, 1.0, 3.0) + gauss(barium, 796.0, 1.0, 3.0))
        self.assertEqual((guess.edge_set, guess.symbol), ("m45", "Ba"))
        titanium = np.arange(450.0, 475.0, 0.1)
        guess = xe.guess_edges(titanium, gauss(titanium, 458.0, 1.0, 3.0))
        self.assertEqual((guess.edge_set, guess.symbol), ("l23", "Ti"))
        # Co L₃ lies a few eV below Ba M₅; a Co white line above 779.3 eV
        # is still Co: its L₃ line is the stronger, Ba's M₅ the weaker.
        cobalt = np.arange(765.0, 812.0, 0.1)
        for peak in (779.0, 779.8, 780.6):
            guess = xe.guess_edges(
                cobalt, gauss(cobalt, peak, 2.0, 6.0) + gauss(cobalt, peak + 15.1, 2.5, 3.0)
            )
            self.assertEqual((guess.edge_set, guess.symbol), ("l23", "Co"), peak)
        guess = xe.guess_edges(
            barium, gauss(barium, 781.0, 1.0, 2.0) + gauss(barium, 796.0, 1.0, 2.6)
        )
        self.assertEqual((guess.edge_set, guess.symbol), ("m45", "Ba"))
        # The lines are measured above the level before them: a falling
        # background does not make Ba's M₅ line the stronger.
        falling = 3.0 - 0.05 * (barium - 770.0)
        guess = xe.guess_edges(
            barium, falling + gauss(barium, 781.0, 1.2, 0.8) + gauss(barium, 796.0, 1.2, 1.0)
        )
        self.assertEqual((guess.edge_set, guess.symbol), ("m45", "Ba"))
        # Cu²⁺ has its L₃ line nearer Pr M₅ than Cu L₃; Pr's M₅ and M₄ lines
        # are alike, Cu's L₃ line is the stronger by far.
        copper = np.arange(920.0, 965.0, 0.1)
        guess = xe.guess_edges(
            copper, gauss(copper, 930.6, 1.6, 4.0) + gauss(copper, 950.4, 1.6, 1.5)
        )
        self.assertEqual((guess.edge_set, guess.symbol), ("l23", "Cu"))
        guess = xe.guess_edges(
            copper, gauss(copper, 929.5, 1.6, 3.0) + gauss(copper, 949.0, 1.6, 2.4)
        )
        self.assertEqual((guess.edge_set, guess.symbol), ("m45", "Pr"))

    def test_an_element_whose_second_line_is_the_strongest(self) -> None:
        # The strongest line was always taken for the first edge: La's M₄ for
        # the L₃ of Ni, and Pr's M₄, a little higher on the step of its M₅,
        # was nearer to Cu.
        def spectrum(x, first, second, heights, step):
            rises = 0.6 / (1.0 + np.exp(-2.0 * (x - first + 1.0))) + 0.4 / (1.0 + np.exp(-2.0 * (x - second + 1.0)))
            return 1.0 + step * rises + gauss(x, first, 1.9, 2.4 * heights[0]) + gauss(x, second, 1.9, 2.4 * heights[1])

        for symbol, edge_set, first, second, heights, ends in (
            ("La", "m45", 836.0, 853.0, (0.8, 0.96), (820.0, 866.0)),
            ("La", "m45", 836.0, 853.0, (0.8, 0.96), (820.0, 870.0)),
            ("La", "m45", 836.0, 853.0, (0.6, 1.0), (815.0, 880.0)),
            ("Ni", "l23", 853.0, 870.3, (1.0, 0.3), (825.0, 890.0)),
            ("Ni", "l23", 854.0, 871.3, (1.0, 0.4), (840.0, 872.0)),
            ("Pr", "m45", 929.5, 949.4, (1.0, 0.95), (915.0, 970.0)),
            ("Cu", "l23", 932.5, 952.3, (1.0, 0.5), (915.0, 970.0)),
            ("Ba", "m45", 784.0, 799.3, (1.0, 1.3), (765.0, 815.0)),
            ("Co", "l23", 778.5, 793.6, (1.0, 0.5), (765.0, 815.0)),
        ):
            x = np.arange(*ends, 0.2)
            for step in (0.1, 0.4):
                y = spectrum(x, first, second, heights, step)
                with self.subTest(symbol, ends=ends, step=step):
                    guess = xe.guess_edges(x, y)
                    self.assertEqual((guess.edge_set, guess.symbol), (edge_set, symbol))

    def test_repeated_energies_are_averaged(self) -> None:
        doubled = np.repeat(X, 2)
        spectrum = np.repeat(fe_mean(), 2)
        self.assertAlmostEqual(
            xe.inflection_point(doubled, spectrum, 700.0, 710.0),
            xe.inflection_point(X, fe_mean(), 700.0, 710.0),
        )
        found = xe.find_edge_points(doubled, spectrum, splitting=13.1)
        np.testing.assert_allclose(
            found.steps.edges,
            xe.find_edge_points(X, fe_mean(), splitting=13.1).steps.edges,
        )

    def test_records_round_trip(self) -> None:
        steps = xe.update_levels(STEPS.copy(), X, fe_mean())
        self.assertEqual(xe.from_record(xe.to_record(steps)), steps)
        k = xe.EdgeSteps(pre=525.0, edges=(532.0,), post=550.0, edge_set="k")
        self.assertEqual(xe.from_record(xe.to_record(k)), k)
        self.assertEqual(k.names(), ("Edge",))
        self.assertIsNone(xe.from_record({"pre": 1.0}))
        self.assertIsNone(xe.from_record("steps"))


class SumRuleTests(unittest.TestCase):
    def test_the_integral_up_to_a_split_between_two_energies(self) -> None:
        # The step that the split lies in counted by its share of the whole
        # step, as if the signal were the same all over it.
        x = np.array([0.0, 1.0, 3.0, 4.0, 4.5])
        values = np.array([0.0, 2.0, -1.0, 5.0, 1.0])
        fine = np.linspace(0.0, 4.5, 450_001)
        for end in (-1.0, 0.0, 0.3, 1.0, 1.7, 2.9, 3.0, 4.2, 4.5, 9.0):
            inside = fine <= end + 1e-9
            wanted = np.trapezoid(np.interp(fine[inside], x, values), fine[inside]) if inside.sum() > 1 else 0.0
            self.assertAlmostEqual(float(sr.weights_up_to(x, end) @ values), wanted, places=4)

    def test_the_formulas(self) -> None:
        moments = sr.moments(P, Q, R, holes=3.39)
        self.assertAlmostEqual(moments["orbital"], -4.0 / 3.0 * Q * 3.39 / R)
        self.assertAlmostEqual(moments["spin"], -(6.0 * P - 4.0 * Q) * 3.39 / R)
        self.assertAlmostEqual(moments["ratio"], moments["orbital"] / moments["spin"])
        self.assertAlmostEqual(moments["total"], moments["orbital"] + moments["spin"])
        # The ratio needs neither n_h nor P_c nor θ.
        other = sr.moments(P, Q, R, holes=1.0, polarization=0.8, angle=60.0)
        self.assertAlmostEqual(other["ratio"], moments["ratio"])
        self.assertAlmostEqual(other["projection"], 0.4)
        self.assertAlmostEqual(other["orbital"], moments["orbital"] / 3.39 / 0.4)
        m45 = sr.moments(P, Q, R, edge="m45", holes=7.0)
        self.assertAlmostEqual(m45["orbital"], -2.0 * Q * 7.0 / R)
        self.assertAlmostEqual(m45["spin"], -(5.0 * P - 3.0 * Q) * 7.0 / R)
        corrected = sr.moments(P, Q, R, holes=3.39, spin_correction=1.5)
        self.assertAlmostEqual(corrected["spin"], 1.5 * moments["spin"])
        self.assertAlmostEqual(corrected["orbital"], moments["orbital"])
        with self.assertRaisesRegex(ValueError, "above zero"):
            sr.moments(P, Q, R, angle=90.0)
        with self.assertRaisesRegex(ValueError, "r is zero"):
            sr.moments(P, Q, 0.0)
        with self.assertRaisesRegex(ValueError, "Unknown edge"):
            sr.moments(P, Q, R, edge="k")

    def test_the_integrals_of_known_spectra(self) -> None:
        x, w1, w2 = fe_spectra()
        result = sr.analyse(x, w1, w2, fe_settings())
        self.assertAlmostEqual(result.p, P, places=6)
        self.assertAlmostEqual(result.q, Q, places=6)
        self.assertAlmostEqual(result.r, R, places=6)
        self.assertAlmostEqual(result.jump, 1.0, places=9)
        self.assertAlmostEqual(result.split, 714.0, delta=0.5)
        expected = sr.moments(P, Q, R, holes=3.39)
        for name in ("orbital", "spin", "ratio", "total"):
            self.assertAlmostEqual(result.moments[name], expected[name], places=6)
        # Another gain and offset of the detector changes nothing.
        x, w1, w2 = fe_spectra(scale=5.0, offset=100.0)
        scaled = sr.analyse(x, w1, w2, fe_settings())
        for name in ("orbital", "spin"):
            self.assertAlmostEqual(scaled.moments[name], expected[name], places=6)
        # w2 with its own gain: matched to w1 at the outer points.
        x, w1, w2 = fe_spectra()
        matched = sr.analyse(x, w1, 1.07 * w2 + 3.0, fe_settings())
        self.assertAlmostEqual(matched.q, Q, places=2)
        unmatched = sr.analyse(x, w1, 1.07 * w2 + 3.0, fe_settings(match=False))
        self.assertGreater(abs(unmatched.q - Q), 1.0)
        # Swapping w1 and w2 turns the sign of the XMCD and the moments.
        swapped = sr.analyse(x, w1, w2, fe_settings(swap=True))
        self.assertAlmostEqual(swapped.moments["spin"], -expected["spin"], places=6)
        # The split by hand: p up to there.
        early = sr.analyse(x, w1, w2, fe_settings(split=707.8))
        self.assertAlmostEqual(early.p, P / 2.0, places=2)
        # Energies in any order.
        order = np.random.default_rng(4).permutation(x.size)
        shuffled = sr.analyse(x[order], w1[order], w2[order], fe_settings())
        self.assertAlmostEqual(shuffled.q, Q, places=6)

    def test_what_cannot_be_analysed(self) -> None:
        x, w1, w2 = fe_spectra()
        k_steps = STEPS.copy()
        k_steps.edges = (707.0,)
        with self.assertRaisesRegex(ValueError, "two edges"):
            sr.analyse(x, w1, w2, fe_settings(steps=k_steps))
        outside = STEPS.copy()
        outside.post = 745.0
        with self.assertRaisesRegex(ValueError, "inside the spectrum"):
            sr.analyse(x, w1, w2, fe_settings(steps=outside))
        with self.assertRaisesRegex(ValueError, "eight points"):
            sr.analyse(x[:6], w1[:6], w2[:6], fe_settings())
        with self.assertRaisesRegex(ValueError, "no edge step"):
            sr.analyse(x, np.ones_like(x), np.ones_like(x), fe_settings(match=False))

    def test_the_grid_of_two_spectra(self) -> None:
        x, w1, w2 = fe_spectra()
        xs, first, second = sr.common_grid(x, w1, x[::2], w2[::2])
        self.assertEqual(xs.size, x.size - 0)  # w2 spans all of w1's range
        np.testing.assert_allclose(second[::2], w2[::2])
        xs, _first, _second = sr.common_grid(x, w1, x[100:], w2[100:])
        self.assertEqual(xs[0], x[100])
        with self.assertRaisesRegex(ValueError, "fewer than eight"):
            sr.common_grid(x, w1, x[:5] + 100.0, w2[:5])
        values = w1.copy()
        values[10] = np.nan
        xs, first, _second = sr.common_grid(x, values, x, w2)
        self.assertEqual(xs.size, x.size - 1)

    def test_an_energy_lost_in_one_of_the_two_is_not_made_up(self) -> None:
        # Lost in w2 alone, a straight line stood for the top of its white
        # line, and passed for dichroism; lost in w1 alone, all was well.
        x = np.arange(698.0, 736.01, 0.5)
        peak = np.exp(-(((x - 708.0) / 0.9) ** 2))
        for beside in (0.0, 0.1):  # (w2 also measured a little beside w1)
            for lost in ([20], [19, 20], [20, 24]):
                x2, w2 = np.delete(x, lost) + beside, np.delete(peak, lost)
                with self.subTest(lost=lost, beside=beside):
                    xs, first, _second = sr.common_grid(x, peak, x2, w2)
                    kept = np.setdiff1d(np.arange(1 if beside else 0, x.size), lost)
                    np.testing.assert_array_equal(xs, x[kept])
                    np.testing.assert_array_equal(first, peak[kept])
            xs, first, second = sr.common_grid(np.delete(x, 20), np.delete(peak, 20), x, peak)
            np.testing.assert_array_equal(first, second)
        # w2 in steps twice as large, with 708 eV measured twice (the border of
        # two regions): four energies of w1 beside it counted as lost.
        for again in (708.0, 708.001):
            x2 = np.sort(np.append(x[::2], again))
            xs, _first, _second = sr.common_grid(x, peak, x2, np.interp(x2, x, peak))
            np.testing.assert_array_equal(xs, x)
        with self.assertRaisesRegex(ValueError, "fewer than eight energies"):
            sr.common_grid(x, peak, np.full(9, 708.0), np.ones(9))

    def test_energies_some_mev_apart_are_not_the_same(self) -> None:
        # Up to 7 meV apart at 700 eV they were, and the XMCD had the slope of
        # the white lines in it: the window gave another m_orb than its maps
        # (2026-12-13).
        x = np.arange(700.0, 720.0, 0.25)
        for shift, same in ((0.005, False), (5e-10, True)):
            with self.subTest(shift=shift):
                xs, first, second = sr.common_grid(x, 2.0 * x, x + shift, 2.0 * (x + shift))
                np.testing.assert_allclose(second, first if not same else 2.0 * (x + shift), rtol=1e-13)
                self.assertEqual(xs.size, x.size if same else x.size - 1)  # below w2's first energy

    def test_hole_presets_and_edges_of_an_element(self) -> None:
        presets = sr.hole_presets("Fe")
        self.assertEqual(presets[0][1], 3.39)
        self.assertIn(("Fe²⁺ (3d⁶): 4", 4.0), presets)
        self.assertIn(("Fe³⁺ (3d⁵): 5", 5.0), presets)
        self.assertEqual(sr.hole_presets("Gd"), [("Gd³⁺ (4f⁷): 7", 7.0)])
        self.assertEqual(sr.ion_holes("Ni", 2), 2)
        self.assertIsNone(sr.ion_holes("Xx", 2))
        first, splitting = sr.edge_guide("Fe", "l23")
        self.assertAlmostEqual(splitting, 13.1, places=6)
        self.assertIsNone(sr.edge_guide("Fe", "k"))

    def test_the_noise_with_coarse_or_uneven_energies(self) -> None:
        # The few points of a white line counted as noise: up to 3 times too much.
        def spectrum(x):
            lines = 900.0 * np.exp(-(((x - 708.3) / 1.0) ** 2)) + 350.0 * np.exp(-(((x - 721.3) / 1.4) ** 2))
            return 1000.0 + 100.0 * np.arctan(x - 708.0) + lines

        parts = ((690.0, 704.0, 2.0), (704.0, 713.0, 0.5), (713.0, 718.0, 1.0), (718.0, 726.0, 0.5), (726.0, 745.0, 2.0))
        uneven = np.concatenate([np.arange(*part) for part in parts])
        rng = np.random.default_rng(4)
        for x, most in ((np.arange(690.0, 745.0, 0.1), 1.1), (np.arange(690.0, 745.0, 0.5), 1.25), (uneven, 1.6)):
            told = [sr.noise_sigma(spectrum(x) + rng.normal(0.0, 1.0, x.size)) for _ in range(100)]
            with self.subTest(points=x.size):
                self.assertGreater(np.median(told), 0.9)
                self.assertLess(np.median(told), most)

    def test_a_part_of_equal_values_holds_no_noise(self) -> None:
        # A spectrum filled up with zeros: the noise is that of the rest. It
        # was too small with them, and 0 where they were more than the half.
        rng = np.random.default_rng(6)
        for part in (0.0, 0.3, 0.45, 0.7):
            told = []
            for _ in range(60):
                values = rng.normal(1000.0, 1.0, 200)
                values[: int(part * values.size)] = 0.0
                told.append(sr.noise_sigma(values))
            with self.subTest(part=part):
                self.assertAlmostEqual(float(np.mean(told)), 1.0, delta=0.15)
        self.assertEqual(sr.noise_sigma(np.ones(50)), 0.0)

    def test_the_noise_and_its_error_bars(self) -> None:
        rng = np.random.default_rng(8)
        smooth = fe_mean()
        for sigma in (0.003, 0.02):
            estimate = sr.noise_sigma(smooth + rng.normal(0.0, sigma, X.size))
            self.assertAlmostEqual(estimate, sigma, delta=0.15 * sigma)
        self.assertLess(sr.noise_sigma(smooth), 1e-3)  # no noise: almost none
        self.assertEqual(sr.noise_sigma([1.0, 2.0]), 0.0)
        settings = fe_settings()
        errors = {}
        for sigma in (0.005, 0.01):
            x, w1, w2 = fe_spectra(noise=sigma, seed=3)
            errors[sigma] = sr.noise_uncertainty(x, w1, w2, settings)
            self.assertEqual(errors[sigma]["runs"], sr.NOISE_RUNS)
            np.testing.assert_allclose(errors[sigma]["sigma"], [sigma, sigma], rtol=0.15)
            # The same draws each time: the numbers stay put.
            again = sr.noise_uncertainty(x, w1, w2, settings)
            self.assertEqual(again["orbital"], errors[sigma]["orbital"])
        for name in ("orbital", "spin", "p", "q", "r"):
            self.assertGreater(errors[0.005][name], 0.0)
            ratio = errors[0.01][name] / errors[0.005][name]
            self.assertTrue(1.6 < ratio < 2.4, (name, ratio))
        # The spread of the moments over truly new noise is about that big.
        spins = []
        for seed in range(30):
            x, w1, w2 = fe_spectra(noise=0.01, seed=100 + seed)
            spins.append(sr.analyse(x, w1, w2, settings).moments["spin"])
        self.assertAlmostEqual(errors[0.01]["spin"], float(np.std(spins, ddof=1)), delta=0.35 * float(np.std(spins, ddof=1)))
        self.assertIsNone(sr.noise_uncertainty(x[:5], w1[:5], w2[:5], settings))

    def test_the_error_bars_do_not_hang_on_the_draws(self) -> None:
        # From 40 copies, the same each time, they were up to 20 % too small.
        for match in (True, False):
            x, w1, w2 = fe_spectra(noise=0.01, seed=3)
            settings = fe_settings()
            settings.match = match
            shown = sr.noise_uncertainty(x, w1, w2, settings)
            many = sr.noise_uncertainty(x, w1, w2, settings, runs=1500, seed=1)
            for name in ("orbital", "spin", "ratio", "total"):
                with self.subTest(match=match, name=name):
                    self.assertAlmostEqual(shown[name] / many[name], 1.0, delta=0.12)

    def test_stability_and_records(self) -> None:
        x, w1, w2 = fe_spectra(noise=0.004, seed=1)
        settings = fe_settings()
        result = sr.analyse(x, w1, w2, settings)
        stable = sr.stability(x, w1, w2, settings, 2.0)
        self.assertEqual(stable["shift"], 2.0)
        self.assertGreaterEqual(stable["orbital"], 0.0)
        uncertainty = sr.noise_uncertainty(x, w1, w2, settings)
        record = sr.result_record(
            settings, result, sources={"w1": {"name": "a"}}, stable=stable, uncertainty=uncertainty
        )
        self.assertEqual(record["kind"], sr.SUM_RULES_KIND)
        self.assertAlmostEqual(record["integrals"]["q"], result.q)
        self.assertEqual(record["moments_mu_b_per_atom"]["spin_effective"], result.moments["spin"])
        self.assertEqual(record["noise_uncertainty"]["runs"], sr.NOISE_RUNS)
        self.assertEqual(record["sources"], {"w1": {"name": "a"}})
        self.assertIn("7<T_z>", record["formulas"])
        # The steps are saved through the levels they were drawn with.
        self.assertEqual(record["settings"]["steps"]["levels"], list(result.levels))
        restored = sr.settings_from_record(record["settings"])
        expected = settings.steps.copy()
        expected.levels = result.levels
        self.assertEqual(restored.steps, expected)
        self.assertEqual((restored.holes, restored.element), (3.39, "Fe"))
        self.assertIsNone(sr.settings_from_record({"edge": "l23"}))


class EditorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_rows_follow_the_edges(self) -> None:
        editor = EdgeStepsEditor(edge_set_choice=True)
        edited = []
        settings_edited = []
        editor.point_edited.connect(lambda index, value: edited.append((index, value)))
        editor.setting_edited.connect(lambda name, value: settings_edited.append((name, value)))
        editor.set_steps(STEPS.copy(), x_step=0.1)
        self.assertEqual(edited, [])  # showing steps says nothing
        self.assertEqual(editor.rows_in_use(), [0, 1, 2, 3])
        self.assertEqual([label.text() for label in editor.names], ["Pre-edge", "L₃ edge", "L₂ edge", "Post-edge"])
        self.assertEqual(editor.lbl_ratio.text(), "L₃ : L₂")
        self.assertEqual(editor.spin_for(3).value(), 735.0)
        editor.spin_for(2).setValue(721.5)
        self.assertEqual(edited, [(2, 721.5)])
        k = xe.EdgeSteps(pre=525.0, edges=(532.0,), post=550.0, edge_set="k")
        editor.set_steps(k)
        self.assertEqual(editor.rows_in_use(), [0, 1, 3])
        self.assertTrue(editor.spins[2].isHidden())
        self.assertTrue(editor.spin_ratio.isHidden())
        self.assertEqual(editor.names[1].text(), "Edge")
        editor.spin_for(2).setValue(549.0)  # the post-edge point of a K edge
        self.assertEqual(edited[-1], (2, 549.0))
        editor.cmb_shape.setCurrentIndex(editor.cmb_shape.findData("erf"))
        self.assertEqual(settings_edited[-1], ("shape", "erf"))
        self.assertEqual(handle_names(k), ["Pre-edge", "Edge", "", "Post-edge"])
        dispose(editor)


class _Wheel:
    """What pyqtgraph's ViewBox.wheelEvent reads of a turn of the wheel."""

    def __init__(self, position) -> None:
        self._position = position

    def delta(self) -> int:
        return 120  # one notch, zooming in

    def pos(self):
        return self._position

    def accept(self) -> None:
        pass

    def ignore(self) -> None:
        pass


def graph_views(window: SumRulesWindow) -> tuple:
    """The four views of the window's graphs: XAS, XMCD and their right axes."""
    return (
        window.plot_xas.getPlotItem().vb,
        window.plot_xmcd.getPlotItem().vb,
        window.box_r,
        window.box_xmcd,
    )


def assert_graphs_keep_their_range(case: unittest.TestCase, window: SumRulesWindow) -> None:
    """The graphs' y ranges after many updates, and a turn of the wheel."""
    views = graph_views(window)
    for _ in range(30):
        case.app.processEvents()
        for view in views:
            view.updateAutoRange()
    for name, view in zip(("XAS", "XMCD", "XAS right", "XMCD right"), views):
        low, high = view.viewRange()[1]
        case.assertGreater(high - low, 0.1, name)
    for view in views[:2]:
        view.wheelEvent(_Wheel(view.boundingRect().center()))
        case.assertTrue(np.all(np.isfinite(view.viewRange())))


class RepeatedEnergiesTests(unittest.TestCase):
    """Energies measured more than once, and energies of w2 beside those of
    w1: the noise goes the way of the spectrum."""

    def test_the_order_of_three_readings_makes_no_moment(self) -> None:
        times = np.where((X >= 707.0) & (X <= 709.0), 3, 1)
        x, mean = np.repeat(X, times), fe_mean()
        for shift in range(3):
            w1 = np.repeat(mean, times)
            w1[(x >= 707.0) & (x <= 709.0)] += np.tile(np.roll([-0.04, 0.08, -0.04], shift), 21)
            pairs = {"w1": (x, w1, X, mean), "w2": (X, mean, x, w1), "both": (x, w1, x, np.repeat(mean, times))}
            for which, spectra in pairs.items():
                for order in (slice(None), slice(None, None, -1)):
                    grid = sr.common_grid(*(values[order] for values in spectra))
                    with self.subTest(which=which, shift=shift):
                        np.testing.assert_array_equal(grid[0], X)
                        self.assertAlmostEqual(sr.analyse(*grid, fe_settings(match=False)).q, 0.0, places=10)
            # Also without common_grid.
            direct = sr.analyse(x, w1, np.repeat(mean, times), fe_settings(match=False))
            self.assertAlmostEqual(direct.q, 0.0, places=10)
            paired = sr.common_grid(x, w1, X, mean, (w1, np.repeat(mean, times)))
            np.testing.assert_allclose(paired[1], paired[2], atol=1e-12)

    def test_energies_the_same_but_for_rounding(self) -> None:
        up = X[0] + np.arange(X.size) * 0.1
        added = X[0] + np.append(0.0, np.cumsum(np.full(X.size - 1, 0.1)))
        down = X[-1] - np.append(0.0, np.cumsum(np.full(X.size - 1, 0.1)))[::-1]
        self.assertFalse(np.array_equal(up, added))
        x, mean = np.concatenate([up, added, down]), fe_mean()
        for noise in ((-0.04, 0.08, -0.04), (0.08, -0.04, -0.04)):
            w1 = np.concatenate([mean + part * ((X > 706.95) & (X < 709.05)) for part in noise])
            grid = sr.common_grid(x, w1, x, np.tile(mean, 3))
            self.assertEqual(grid[0].size, X.size)
            self.assertAlmostEqual(sr.analyse(*grid, fe_settings(match=False)).q, 0.0, places=8)
        y = np.tile(mean, 3) + np.random.default_rng(2).normal(0.0, 0.01, x.size)
        rounded, same = (xe.normalize_by_points(xs, y, STEPS)[1] for xs in (x, np.tile(X, 3)))
        self.assertAlmostEqual(rounded["edge_step_error"], same["edge_step_error"], places=9)
        # An x of other things can have steps as small (a profile in metres).
        fine = np.arange(50) * 1e-10
        self.assertEqual(xe.each_energy_once(fine, fine)[0].size, 50)

    def test_the_error_is_what_repeated_measurements_scatter_by(self) -> None:
        # Nine readings of w2 at each energy gave an error twice too large.
        settings, (_x, clean1, clean2) = fe_settings(split=714.0, match=False), fe_spectra()
        for repeats1, repeats2 in ((1, 1), (1, 4), (1, 9), (4, 1)):
            x1, x2 = np.repeat(X, repeats1), np.repeat(X[::2], repeats2)
            rng, found, told = np.random.default_rng(5), [], []
            for index in range(300):
                w1 = np.repeat(clean1, repeats1) + rng.normal(0.0, 0.01, x1.size)
                w2 = np.repeat(clean2[::2], repeats2) + rng.normal(0.0, 0.01, x2.size)
                x, first, second = sr.common_grid(x1, w1, x2, w2)
                result = sr.analyse(x, first, second, settings)
                found.append([result.q, result.moments["spin"]])
                if index < 15:
                    error = sr.noise_uncertainty(
                        x, first, second, settings, w2_measured=sr.as_measured(x, x2, w2), seed=index
                    )
                    told.append([error["q"], error["spin"]])
            with self.subTest(repeats=(repeats1, repeats2)):
                np.testing.assert_allclose(np.mean(told, axis=0) / np.std(found, axis=0, ddof=1), 1.0, atol=0.2)

    def test_what_w2_has_beyond_w1_is_no_noise_of_the_moments(self) -> None:
        _x, w1, w2 = fe_spectra(noise=0.01, seed=1)
        tail = np.round(np.arange(740.1, 900.0, 0.1), 4)
        x2, longer = np.r_[X, tail], np.r_[w2, 1.2 + 0.5 * np.sin(8.0 * tail)]
        moved = X.copy()
        moved[1] += 1e-5
        for first in (X, moved):  # one energy beside those of w2 made all of w2 tell the noise
            own = sr.as_measured(first, x2, longer)
            error = sr.noise_uncertainty(first, w1, w2, fe_settings(match=False), w2_measured=own)
            self.assertAlmostEqual(error["sigma"][1], 0.01, delta=0.003)
        self.assertEqual((own[0][0], own[0][-1]), (X[0], X[-1]))
        x = np.array([700.05, 700.55])  # with the neighbours that the interpolation needs
        np.testing.assert_allclose(sr.as_measured(x, X[::-1], w2[::-1])[0], np.arange(700.0, 700.61, 0.1))


class EmptyGraphTests(unittest.TestCase):
    """The graphs of the window without spectra keep their range. They held
    only the empty labels L3, L2, p and q, and the graphs fitted their range
    to those labels, which keep their size on the screen: every update
    shrank the range, the XMCD graph's down to about 1e-305, where a turn of
    the scroll wheel raised "Cannot set range [nan, nan]"."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_a_window_without_spectra(self) -> None:
        window = SumRulesWindow()
        self.addCleanup(dispose, window)
        window.resize(1200, 800)
        window.show()
        assert_graphs_keep_their_range(self, window)


class WindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        app_settings().remove("sum_rules")  # no preferences from other tests
        self.window = SumRulesWindow()
        self.saved = []
        self.window.save_requested.connect(self.saved.append)
        self.window.set_sources(
            [("a", "Fe_plus"), ("b", "Fe_minus")], "a", "b",
            [("roi", "Area in the image window"), ("image", "Whole image")], "roi",
        )
        x, w1, w2 = fe_spectra(noise=0.004, seed=2)
        self.window.set_spectra(x, w1, w2, names=("Fe_plus", "Fe_minus"), region_text="Rectangle: 40 px")

    def tearDown(self) -> None:
        dispose(self.window)
        app_settings().remove("sum_rules")

    def test_the_side_of_the_post_edge_check(self) -> None:
        for end, unit, scale, side in ((737.1, "keV", 0.001, "±"), (737.1, "meV", 1000.0, "±"), (736.0, "eV", 1.0, "−")):
            x, w1, w2 = fe_spectra(x=X[X <= end])
            w1 = w1 + 0.12 * np.exp(-(((x - 736.8) / 0.35) ** 2))  # only the upper point is on it
            self.window.set_spectra(x, w1, w2)
            self.window.settings = fe_settings(split=714.0, match=False)
            self.window.settings.steps.post = 735.1
            self.window.refresh()
            in_ev = self.window.stable
            self.window.set_spectra(x * scale, w1, w2, x_label=f"Photon energy ({unit})")
            with self.subTest(unit=unit, end=end):
                self.assertEqual((self.window.stable["side"], in_ev["side"]), (side, side))
                # In keV and meV the upper point was beyond the last energy by a rounding: 0.46 became 0.
                self.assertAlmostEqual(self.window.stable["spin"], in_ev["spin"], places=8)
                self.assertIn(f"post-edge point {side} ", self.window.lbl_summary.text())
                self.assertTrue(any(row[0].startswith(f"post-edge {side} ") for row in self.window.results_rows()))

    def test_a_point_on_the_last_energy_stays_in_another_unit(self) -> None:
        x, w1, w2 = fe_spectra(x=X[X <= 737.1])
        self.window.set_spectra(x, w1, w2)
        self.window.settings = fe_settings(split=714.0)
        self.window.settings.steps.post = 737.1
        self.window.refresh()
        spin, history = self.window.result.moments["spin"], len(self.window._undo)
        for scale, unit in ((0.001, "keV"), (1000.0, "meV")):
            self.window.set_spectra(x * scale, w1, w2, x_label=f"Photon energy ({unit})")
            self.assertEqual(len(self.window._undo), history)  # (the points were not found again)
            self.assertAlmostEqual(self.window.result.moments["spin"], spin, places=9)

    def test_p_lies_on_the_drawn_integral(self) -> None:
        window = self.window
        x = window.result.xs
        at = int(np.searchsorted(x, 714.0))
        for split in (x[at], 0.7 * x[at] + 0.3 * x[at + 1]):
            window.settings.split = float(split)
            window.refresh()
            drawn_x, drawn_y = window.curve_cum_xmcd.getData()
            self.assertAlmostEqual(window.result.split, split)
            self.assertAlmostEqual(float(np.interp(split, drawn_x, drawn_y)), window.result.p, places=12)

    def test_the_spectra_get_their_edges_element_and_moments(self) -> None:
        window = self.window
        self.assertEqual(window.error, "")
        settings = window.settings
        self.assertEqual((settings.edge, settings.element, settings.holes), ("l23", "Fe", 3.39))
        self.assertEqual(window.lbl_holes.text(), "Fe metal")
        points = settings.steps.points()
        self.assertAlmostEqual(points[1], 707.0, delta=0.5)
        self.assertAlmostEqual(points[2], 720.0, delta=0.5)
        expected = sr.moments(P, Q, R, holes=3.39)
        self.assertAlmostEqual(window.result.moments["spin"], expected["spin"], delta=0.15)
        self.assertAlmostEqual(window.result.moments["orbital"], expected["orbital"], delta=0.05)
        self.assertIn("±", window.tile_spin.value.text())
        self.assertIsNotNone(window.uncertainty)
        self.assertEqual(window.source_ids(), ("a", "b"))
        self.assertEqual(window.source_entries(), [("a", "Fe_plus"), ("b", "Fe_minus")])
        window.set_region_enabled(False)
        self.assertFalse(window.cmb_region.isEnabled())
        window.set_region_enabled(True)
        self.assertTrue(window.cmb_region.isEnabled())

    def test_showing_the_settings_sends_no_element_change(self) -> None:
        # Refilling the element list switched its signals back on in the
        # middle of _show_settings, so set_element ran while the other
        # settings were still being put into the widgets.
        window = self.window
        self.assertEqual(window.settings.element, "Fe")
        window.settings.element = "Co"
        chosen = []
        window.set_element = chosen.append  # the list's signal calls this
        window._show_settings()
        self.assertEqual(chosen, [])
        self.assertEqual(window.cmb_element.currentData(), "Co")

    def test_points_found_where_they_lie_are_no_step_of_undo(self) -> None:
        # An empty step: Undo did nothing to be seen, and Redo was lost.
        window = self.window
        for find, button in (
            (window.find_points, window.btn_find_points),
            (window.find_inflection_points, window.steps_editor.btn_find),
        ):
            find()
            window.set_holes(5.0)
            window.undo()
            steps, settings = len(window._undo), window.settings.copy()
            button.click()
            with self.subTest(find.__name__):
                self.assertEqual(window.settings, settings)
                self.assertEqual(len(window._undo), steps)
                self.assertTrue(window.can_redo())
                # Moved, they are found again, and Undo takes that back.
                window.set_point(1, float(window._x[0]) + 3.0)
                moved = window.settings.steps.points()
                button.click()
                self.assertNotEqual(window.settings.steps.points(), moved)
                window.undo()
                self.assertEqual(window.settings.steps.points(), moved)

    def test_points_edges_and_elements_undo(self) -> None:
        window = self.window
        post = window.settings.steps.post
        window.set_point(3, post - 1.5)
        window.refresh()
        self.assertAlmostEqual(window.settings.steps.post, post - 1.5)
        self.assertAlmostEqual(window.steps_editor.spin_for(3).value(), post - 1.5)
        window.set_point(1, 800.0)  # kept before the next point
        self.assertLess(window.settings.steps.edges[0], window.settings.steps.edges[1])
        window.undo()
        window.undo()
        self.assertAlmostEqual(window.settings.steps.post, post)
        window.redo()
        self.assertAlmostEqual(window.settings.steps.post, post - 1.5)
        window.set_edge("m45")
        window.refresh()
        self.assertEqual(window.settings.steps.ratio, 1.5)
        self.assertEqual(window.settings.element, "")  # Fe has no M₄,₅ edge here
        self.assertEqual(window.steps_editor.names[1].text(), "M₅ edge")
        window.undo()
        self.assertEqual((window.settings.edge, window.settings.element), ("l23", "Fe"))
        window.set_element("Co")
        self.assertEqual(window.settings.holes, 2.49)
        self.assertEqual(window.lbl_holes.text(), "Co metal")
        window.set_holes(4.0)
        self.assertEqual(window.lbl_holes.text(), "Co³⁺ (3d⁶)")
        window.set_holes(3.5)
        self.assertEqual(window.lbl_holes.text(), "3dⁿ ions: 10 − n (▾)")

    def test_spectra_of_another_element_get_its_edge_and_holes(self) -> None:
        window = self.window
        x, w1, w2 = fe_spectra(noise=0.004, seed=2)
        window.set_spectra(x + 71.0, w1, w2, names=("Co_plus", "Co_minus"))
        settings = window.settings
        self.assertEqual((settings.edge, settings.element, settings.holes), ("l23", "Co", 2.49))
        self.assertEqual(window.cmb_element.currentData(), "Co")
        self.assertGreaterEqual(settings.steps.pre, x[0] + 71.0)
        # M₄,₅ edges: the steps take their ratio.
        window.set_spectra(x + 482.6, w1, w2, names=("Gd_plus", "Gd_minus"))
        settings = window.settings
        self.assertEqual((settings.edge, settings.element), ("m45", "Gd"))
        self.assertEqual(settings.steps.ratio, 1.5)
        self.assertEqual(settings.holes, sr.hole_presets("Gd")[0][1])
        # The same element again: what was chosen stays.
        window.set_holes(6.5)
        window.set_spectra(x + 482.0, w1, w2, names=("Gd_plus", "Gd_minus"))
        self.assertEqual(window.settings.holes, 6.5)
        # Also an element the user chose over the guess, when the points
        # are found again on another range; Undo brings back the points.
        window.set_element("Tb")
        chosen, points = window.settings.holes, window.settings.steps.points()
        window.set_spectra(x[40:] + 482.0, w1[40:], w2[40:], names=("Gd_plus", "Gd_minus"))
        self.assertNotEqual(window.settings.steps.points(), points)
        self.assertEqual((window.settings.element, window.settings.holes), ("Tb", chosen))
        window.undo()
        self.assertEqual(window.settings.steps.points(), points)

    def test_long_values_do_not_widen_the_window(self) -> None:
        window = self.window
        window.show()
        self.app.processEvents()
        before = window.minimumSizeHint().width()
        text = "-123.4567891 ± 0.0000012 (a value far too long for its tile)"
        for tile in (window.tile_orbital, window.tile_spin, window.tile_ratio, window.tile_total):
            tile.set_value(text)
        self.app.processEvents()
        self.assertEqual(window.minimumSizeHint().width(), before)
        self.assertEqual(window.tile_spin.value.text(), text)  # Copy gets it whole
        # The tooltip shows it whole too, with what the ± means.
        self.assertTrue(window.tile_spin.value.toolTip().startswith(text))
        self.assertIn("standard deviation", window.tile_spin.value.toolTip())
        window.tile_spin.set_value("—")
        self.assertTrue(window.tile_spin.value.toolTip().startswith("±"))

    def test_long_names_do_not_widen_the_window(self) -> None:
        window = self.window
        window.show()
        self.app.processEvents()
        before = window.minimumSizeHint().width()
        long = "a_rather_long_dataset_name_from_the_beamline_scan_0042_" * 3
        x, w1, w2 = fe_spectra(noise=0.004, seed=2)
        window.set_spectra(
            x, w1, w2, names=(long + "plus", long + "minus"),
            region_text=f"Draw an area in the image window of {long}plus",
        )
        self.app.processEvents()
        self.assertEqual(window.minimumSizeHint().width(), before)
        self.assertIn(long, window.lbl_heading.toolTip())

    def test_a_drag_that_changes_nothing_leaves_undo_alone(self) -> None:
        window = self.window
        post = window.settings.steps.post
        window.set_point(3, post - 1.0)
        window.undo()
        history = (len(window._undo), len(window._redo))
        handle = window.handles[3]
        window._handle_moved(3, handle)  # where it is: nothing changes
        window._drag_finished()
        self.assertEqual((len(window._undo), len(window._redo)), history)
        # A real drag: one undo step however far it goes.
        handle.setPos(post - 0.5, handle.pos().y())
        window._handle_moved(3, handle)
        handle.setPos(post - 1.5, handle.pos().y())
        window._handle_moved(3, handle)
        window._drag_finished()
        self.assertEqual(len(window._undo), history[0] + 1)
        self.assertAlmostEqual(window.settings.steps.post, post - 1.5)
        window.undo()
        self.assertAlmostEqual(window.settings.steps.post, post)

    def test_auto_split_off_before_a_result(self) -> None:
        window = self.window
        window.result = None
        window.chk_split_auto.setChecked(False)
        edges = window.settings.steps.edges
        self.assertIsNotNone(window.settings.split)
        self.assertLess(edges[0], window.settings.split)
        self.assertLess(window.settings.split, edges[1])

    def test_the_swap_hint_knows_the_light_rare_earths(self) -> None:
        window = self.window
        self.assertIn("negative spin", window._swap_hint({"orbital": 0.1, "spin": -2.0}))
        self.assertEqual(window._swap_hint({"orbital": 0.1, "spin": 2.0}), "")
        window.set_edge("m45")
        window.set_element("Nd")
        self.assertEqual(window._swap_hint({"orbital": 2.0, "spin": -1.0}), "")
        self.assertIn("negative orbital", window._swap_hint({"orbital": -2.0, "spin": 1.0}))

    def test_save_copy_and_export(self) -> None:
        window = self.window
        window.save()
        self.assertEqual(len(self.saved), 1)
        curves = self.saved[0]
        self.assertEqual([name for _x, _y, name, _details in curves], ["sr_xmcd", "sr_xas", "sr_steps"])
        details = curves[0][3]
        self.assertEqual(details["operation"], "xmcd_sum_rules")
        self.assertEqual(details["curve"], "xmcd")
        record = details[sr.SUM_RULES_METADATA_KEY]
        self.assertEqual(record["settings"]["element"], "Fe")
        self.assertEqual(record["sources"]["w1"], {"name": "Fe_plus"})
        self.assertIn("noise_uncertainty", record)
        # The XAS is 0 at the pre-edge and 1 at the post-edge level.
        xas = curves[1][1]
        steps = window.settings.steps
        self.assertAlmostEqual(xe.point_level(X, xas, steps.pre, steps.average), 0.0, places=6)
        self.assertAlmostEqual(xe.point_level(X, xas, steps.post, steps.average), 1.0, places=6)
        rows = window.results_rows()
        self.assertEqual(rows[0], ["Quantity", "Value", "± (noise)", "Unit"])
        self.assertEqual(rows[1][0], "m_orb")
        window.copy_results()
        self.assertTrue(QApplication.clipboard().text().startswith("Quantity\tValue"))
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "sr.csv")
            window.export_csv(path)
            with open(path, encoding="utf-8") as handle:
                lines = handle.read().splitlines()
        comments = [line for line in lines if line.startswith("#")]
        self.assertTrue(comments[0].startswith("# m_orb\t"))
        table = list(csv.reader(line for line in lines if not line.startswith("#")))
        self.assertEqual(table[0][:3], ["energy", "mu_plus", "mu_minus"])
        self.assertEqual(len(table) - 1, X.size)

    def test_the_graphs_keep_their_range_when_the_spectra_go(self) -> None:
        window = self.window
        window.resize(1200, 800)
        window.show()
        window.clear_spectra("Choose w1 and w2.")
        assert_graphs_keep_their_range(self, window)

    def test_no_spectra(self) -> None:
        window = self.window
        window.clear_spectra("Choose w1 and w2.")
        self.assertFalse(window.has_spectra())
        self.assertEqual(window.lbl_heading.text(), "No spectra")
        window.save()
        self.assertEqual(self.saved, [])
        window.set_spectra(X[:5], X[:5], X[:5])
        self.assertFalse(window.has_spectra())


ENERGIES = np.round(np.arange(698.0, 738.0001, 0.25), 4)


def stack(sign: float, name: str, shape: tuple[int, int] = (12, 16)) -> ImageStack:
    """An Fe stack: the left half (x < 8) has the XMCD with ``sign``."""
    energies = ENERGIES
    _x, w1, w2 = fe_spectra(x=energies)
    mean = 0.5 * (w1 + w2)
    xmcd = w1 - w2
    left = np.zeros(shape, dtype=bool)
    left[:, :8] = True
    data = np.empty((energies.size, *shape), dtype=np.float32)
    for k in range(energies.size):
        data[k] = 1000.0 + 300.0 * mean[k] + np.where(left, sign * 300.0 * xmcd[k] / 2.0, 0.0)
    data_array = xr.DataArray(
        data,
        dims=("z", "y", "x"),
        coords={
            "z": xr.DataArray(energies, dims=("z",), attrs={"long_name": "Photon energy", "units": "eV"}),
            "y": xr.DataArray(np.arange(float(shape[0])), dims=("y",), attrs={"units": "px"}),
            "x": xr.DataArray(np.arange(float(shape[1])), dims=("x",), attrs={"units": "px"}),
        },
    )
    return ImageStack.from_xarray(data_array, name=name)


class AppTests(MainWindowTestCase):
    CLEAR_SETTINGS = ("sum_rules",)

    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True
        self.plus = self.window.add_stack_to_experiment(stack(1.0, "Fe_plus"))
        self.minus = self.window.add_stack_to_experiment(stack(-1.0, "Fe_minus"))
        self.window.display_experiment_item(self.plus)
        self.app.processEvents()
        self.display = self.window.stack_display_windows[self.plus]
        self.window._set_active_window(self.plus, self.display)

    def tearDown(self) -> None:
        if self.window.sum_rules_window is not None:
            self.window.sum_rules_window.close()
        super().tearDown()

    def wait(self, seconds: float = 0.3) -> None:
        # And until the window has followed a change: on a busy computer that comes later.
        start = time.monotonic()
        while (past := time.monotonic() - start) < seconds or (past < 30 and self.window._sum_rules_timer.isActive()):
            self.app.processEvents()
            time.sleep(0.01)

    def open(self) -> SumRulesWindow:
        self.window.processing.btn_sum_rules.click()
        self.app.processEvents()
        return self.window.sum_rules_window

    def test_the_curves_of_loaded_spectra_have_their_own_label(self) -> None:
        # The XMCD (edge step = 1) of two spectra in A was "TEY" in A
        # (2026-12-13).
        x, plus, minus = fe_spectra()
        ids = [
            self.window.experiment.add_profile(
                xr.DataArray(
                    values * 1e-10, dims=("energy",), name="TEY",
                    coords={"energy": xr.DataArray(x, dims=("energy",), attrs={"long_name": "Photon energy", "units": "eV"})},
                    attrs={"long_name": "TEY", "units": "A"},
                ),
                name=name, kind="spectrum",
            ).item_id
            for name, values in (("up", plus), ("down", minus))
        ]
        self.window._refresh_browser()
        window = self.open()
        for combo, item_id in zip((window.cmb_w1, window.cmb_w2), ids):
            combo.setCurrentIndex(combo.findData(item_id))
        self.window._update_sum_rules_spectra()
        before = {item.item_id for item in self.window.experiment.items()}
        window.save()
        saved = {
            item.name: item.profile.attrs
            for item in self.window.experiment.items() if item.item_id not in before
        }
        self.assertEqual(
            {name: (attrs["long_name"], attrs.get("units")) for name, attrs in saved.items()},
            {
                "up_sr_xmcd": ("XMCD (edge step = 1)", None),
                "up_sr_xas": ("XAS (edge step = 1)", None),
                "up_sr_steps": ("Edge steps (edge step = 1)", None),
            },
        )

    def test_the_partner_is_of_the_same_folder(self) -> None:
        # The first stack of the experiment with the same size was taken: a
        # scan's cm came out with another scan's cp, and the lists said cp
        # and cm for both scans (2026-12-22).
        ids = {}
        for scan in ("scan1", "scan2"):
            folder = self.window.experiment.create_folder(scan)
            for name, sign in (("cp", 1.0), ("cm", -1.0)):
                ids[scan, name] = self.window.experiment.add_stack(
                    stack(sign, name), name=name, parent_id=folder.folder_id
                ).item_id
        self.window._refresh_browser()
        entries = self.window._sum_rule_sources()
        self.assertEqual(
            [label for _id, label in entries],
            ["Fe_plus  (161 energies)", "Fe_minus  (161 energies)",
             "cp [scan1]  (161 energies)", "cm [scan1]  (161 energies)",
             "cp [scan2]  (161 energies)", "cm [scan2]  (161 energies)"],
        )
        self.window.workspace.data_tree.clearSelection()
        for (scan, name), item_id in ids.items():
            self.window.active_window_id = item_id
            other = "cm" if name == "cp" else "cp"
            self.assertEqual(self.window._sum_rule_pair(entries), (item_id, ids[scan, other]))
        # Alone in its folder: any other stack of its size, as before.
        lone = self.window.experiment.create_folder("scan3")
        item = self.window.experiment.add_stack(stack(1.0, "cp"), name="cp", parent_id=lone.folder_id)
        self.window.active_window_id = item.item_id
        self.assertEqual(
            self.window._sum_rule_pair(self.window._sum_rule_sources()), (item.item_id, self.plus)
        )

    def test_the_area_or_the_whole_image_of_two_stacks(self) -> None:
        names = [label for _id, label in self.window._sum_rule_sources()]
        self.assertEqual(names, ["Fe_plus  (161 energies)", "Fe_minus  (161 energies)"])
        self.assertTrue(self.window._commands["sum_rules"].enabled())
        window = self.open()
        self.assertEqual(window.source_ids(), (self.plus, self.minus))
        self.assertEqual(window.region(), "roi")
        self.assertFalse(window.has_spectra())  # no area drawn yet
        self.assertIn("Draw an area", window.lbl_summary.text())
        window.cmb_region.setCurrentIndex(window.cmb_region.findData("image"))
        window.sources_changed.emit()
        self.assertTrue(window.has_spectra())
        self.assertEqual(window.lbl_region.text(), "Whole image: 192 px")
        whole = window.result.moments["spin"]
        window.cmb_region.setCurrentIndex(window.cmb_region.findData("roi"))
        window.sources_changed.emit()
        # The area follows the ROI drawn in w1's image window.
        self.display.viewer.set_rectangle_roi(QRectF(-0.4, -0.4, 7.8, 11.8))
        self.wait()
        self.assertEqual(window.lbl_region.text(), "Rectangle in Fe_plus: 96 px")
        self.assertAlmostEqual(window.result.moments["spin"], 2.0 * whole, delta=0.02 * abs(whole))
        record = window.record()["sources"]
        self.assertEqual(record["w1"]["name"], "Fe_plus")
        self.assertEqual(record["region"]["mode"], "roi")
        self.assertEqual(record["region"]["geometry"]["type"], "rectangular_roi")

    def test_save_the_curves(self) -> None:
        window = self.open()
        self.display.viewer.set_rectangle_roi(QRectF(-0.4, -0.4, 7.8, 11.8))
        self.wait()
        before = {item.item_id for item in self.window.experiment.items()}
        window.save()
        self.app.processEvents()
        saved = [item for item in self.window.experiment.items() if item.item_id not in before]
        self.assertEqual(
            [(item.name, item.kind) for item in saved],
            [
                ("Fe_plus_sr_xmcd_zprof", "z profile"),
                ("Fe_plus_sr_xas_zprof", "z profile"),
                ("Fe_plus_sr_steps_zprof", "z profile"),
            ],
        )
        metadata = get_analysis_metadata(saved[0])
        self.assertEqual(metadata["analysis_type"], "z_profile")
        operation = metadata["parameters"]["profile_operation"]
        self.assertEqual(operation["operation"], "xmcd_sum_rules")
        self.assertEqual(
            [entry["name"] for entry in operation["input_profiles"]], ["Fe_plus", "Fe_minus"]
        )
        self.assertIn(sr.SUM_RULES_METADATA_KEY, operation)
        self.assertEqual(metadata["result"]["operation_source"], "sum_rules_window")
        self.assertIn("Saved Fe_plus_sr_xmcd_zprof", self.window.statusBar().currentMessage())
        # Saved profiles are spectra too: listed for w1 and w2 at once.
        listed = [item_id for item_id, _label in window.source_entries()]
        self.assertIn(saved[0].item_id, listed)

    def test_profiles_and_what_is_missing(self) -> None:
        window = self.open()
        # Two saved profiles: used as they are, no region.
        x, w1, w2 = fe_spectra()
        ids = []
        for name, values in (("p_plus", w1), ("p_minus", w2)):
            profile = xr.DataArray(values, dims=("energy",), coords={"energy": xr.DataArray(x, dims=("energy",), attrs={"units": "eV"})})
            ids.append(self.window.experiment.add_profile(profile, name=name, kind="z profile").item_id)
        self.window._refresh_browser()
        listed = [item_id for item_id, _label in window.source_entries()]
        self.assertEqual(listed[-2:], ids)
        window.cmb_w1.setCurrentIndex(window.cmb_w1.findData(ids[0]))
        window.cmb_w2.setCurrentIndex(window.cmb_w2.findData(ids[1]))
        window.sources_changed.emit()
        self.assertTrue(window.has_spectra())
        self.assertFalse(window.cmb_region.isEnabled())
        self.assertAlmostEqual(window.result.moments["ratio"], sr.moments(P, Q, R)["ratio"], delta=0.02)
        # The same dataset twice.
        window.cmb_w2.setCurrentIndex(window.cmb_w2.findData(ids[0]))
        window.sources_changed.emit()
        self.assertFalse(window.has_spectra())
        self.assertIn("the same dataset", window.lbl_summary.text())
        # w2 removed from the experiment: w2 empties, the window says why.
        window.cmb_w2.setCurrentIndex(window.cmb_w2.findData(ids[1]))
        window.sources_changed.emit()
        self.window.experiment.remove(ids[1])
        self.window._refresh_browser()
        self.wait(0.2)
        self.assertEqual(window.source_ids(), (ids[0], None))
        self.assertIn("Choose w1", window.lbl_summary.text())

    def test_the_spectra_follow_changes_of_w1(self) -> None:
        window = self.open()
        window.cmb_region.setCurrentIndex(window.cmb_region.findData("image"))
        window.sources_changed.emit()
        before = window._w1.copy()
        item = self.window.experiment.get(self.plus)
        # Processed in place: the dataset gets the new stack.
        doubled = item.stack.copy()
        doubled.data_array.values *= 2.0
        self.window.experiment.update_stack(self.plus, doubled, update_name=False)
        self.window._refresh_browser()
        self.wait()
        np.testing.assert_allclose(window._w1, 2.0 * before, rtol=1e-6)
        # A drawing on w1's image changes no spectrum: nothing is made again
        # and the zoomed graph stays.
        window.plot_xmcd.setXRange(705.0, 712.0, padding=0.0)
        result, shown = window.result, window.plot_xmcd.viewRange()[0]
        self.window._save_drawing_state(
            self.plus, [{"id": "bar", "kind": "scalebar", "points": [[1.0, 1.0]]}]
        )
        self.window._refresh_browser()
        self.wait()
        self.assertIs(window.result, result)
        self.assertEqual(window.plot_xmcd.viewRange()[0], shown)

    def test_the_area_of_another_window_of_w1(self) -> None:
        window = self.open()
        self.window.display_experiment_item(self.plus)  # a second window
        self.app.processEvents()
        second = next(
            display for display in self.window._stack_displays_for_item(self.plus)
            if display is not self.display
        )
        second.viewer.set_rectangle_roi(QRectF(-0.4, -0.4, 7.8, 11.8))
        self.wait()
        self.assertTrue(window.has_spectra())
        self.assertEqual(window.lbl_region.text(), "Rectangle in Fe_plus: 96 px")

    def test_layer_means_read_only_the_area(self) -> None:
        data = np.arange(3 * 4 * 5, dtype=float).reshape(3, 4, 5)
        mask = np.zeros((4, 5), dtype=bool)
        mask[1:3, 2:4] = True
        mask[2, 2] = False
        expected = [np.mean(layer[mask]) for layer in data]
        np.testing.assert_allclose(MainWindow._layer_means(data, mask), expected)
        np.testing.assert_allclose(
            MainWindow._layer_means(data, None), data.reshape(3, -1).mean(axis=1)
        )

    def test_an_infinite_pixel_is_none(self) -> None:
        data = np.ones((3, 4, 5), dtype=np.float32)
        data[1, 1, 2], data[2] = -np.inf, np.inf
        np.testing.assert_array_equal(MainWindow._layer_means(data, None), [1.0, 1.0, np.nan])
        mask = np.zeros((4, 5), dtype=bool)
        mask[1:3, 2:4] = True
        np.testing.assert_array_equal(MainWindow._layer_means(data, mask), [1.0, 1.0, np.nan])

    def test_stacks_of_different_sizes(self) -> None:
        small = self.window.add_stack_to_experiment(stack(-1.0, "small", shape=(10, 16)))
        window = self.open()
        window.cmb_w2.setCurrentIndex(window.cmb_w2.findData(small))
        self.display.viewer.set_rectangle_roi(QRectF(-0.4, -0.4, 7.8, 9.8))
        window.sources_changed.emit()
        self.assertFalse(window.has_spectra())
        self.assertIn("different sizes", window.lbl_summary.text())
        # The whole images: each has its own mean.
        window.cmb_region.setCurrentIndex(window.cmb_region.findData("image"))
        window.sources_changed.emit()
        self.assertTrue(window.has_spectra())
        self.assertEqual(window.lbl_region.text(), "Whole images: 192 and 160 px")

    def test_the_magnetism_menu_entry(self) -> None:
        action = self.window.subject_actions["sum_rules"]
        self.window.subject_menus["Analysis"].aboutToShow.emit()
        self.assertTrue(action.isEnabled())
        action.trigger()
        self.assertIsNotNone(self.window.sum_rules_window)
        self.assertTrue(self.window.sum_rules_window.isVisible())
        self.assertEqual(self.window._recent_commands[0], "sum_rules")


if __name__ == "__main__":
    unittest.main()
