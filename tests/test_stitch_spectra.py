"""Stitch Spectra: the matching against made-up spectra whose truth is known,
the joining, and the window with the layers of a stack and with spectra of the
Data Browser."""

from __future__ import annotations

import math
import os
import re
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from scipy.ndimage import gaussian_filter1d
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import QApplication, QMessageBox

from pyathina import stitch_spectra as st
from pyathina.analysis import get_analysis_metadata
from pyathina.energy_calibration import energy_axis_kind
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY
from pyathina.models import ImageStack
from pyathina.spectrum_sets import curve_steps
from pyathina.stitch_window import SHIFT, StartVoltagesDialog, with_error
from pyathina.theme import tokens
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose

WIDTH = 6.5  # eV in one window


def line(energy, centre, fwhm):
    return np.exp(-4.0 * math.log(2.0) * ((energy - centre) / fwhm) ** 2)


def spectrum(energy):
    """Fe 2p, say: lines on a sloping background, in counts."""
    return (
        700.0 + 900.0 * line(energy, 707.3, 1.4) + 600.0 * line(energy, 711.0, 3.0) + 800.0 * line(energy, 720.3, 2.5)
        + 15.0 * (energy - 700.0)
    )


def many_lines(energy):
    return 700.0 + 5.0 * (energy - 700.0) + sum(500.0 * line(energy, c, 1.0) for c in np.arange(701.0, 740.0, 3.3))


def one_overlap_without_a_line(energy):
    """Lines in all overlaps but the second, 707.8 to 710.4 eV."""
    return 700.0 + sum(500.0 * line(energy, c, 1.0) for c in (705.2, 713.0, 717.0))


def third_overlap_without_a_line(energy):
    """Lines in all overlaps but the third, 711.7 to 714.3 eV."""
    return 700.0 + sum(500.0 * line(energy, c, 1.0) for c in (705.2, 709.1, 717.0))


def flat(energy):
    return np.full(np.shape(energy), 700.0)


def measured(
    rng, shape=spectrum, count=5, overlap=0.4, g=None, b=None, shifts=None, points=1100, response=None, spread=0.0
):
    """Windows with counting noise: y = R · (g · S(E + s) + b). ``spread``: over
    how many pixels (its σ) the detector spreads the light of an electron."""
    g = np.ones(count) if g is None else np.asarray(g, dtype=float)
    b, shifts = (np.zeros(count) if one is None else np.asarray(one, dtype=float) for one in (b, shifts))
    place = np.linspace(-1.0, 1.0, points)
    seen = np.ones(points) if response is None else response(place) / np.mean(response(place))
    windows = []
    for i in range(count):
        energy = 700.0 + i * WIDTH * (1.0 - overlap) + np.linspace(0.0, WIDTH, points)
        true = seen * (g[i] * shape(energy + shifts[i]) + b[i])
        counted = rng.poisson(true).astype(float) if rng is not None else true
        if spread:
            counted = gaussian_filter1d(counted, spread, mode="nearest")
        windows.append(st.Window(energy, counted, f"w{i}", place))
    return windows


def truth(result, g, b):
    """The factors and offsets that match the windows to the fixed one."""
    g, b = np.asarray(g, dtype=float), np.asarray(b, dtype=float)
    f = result.fixed
    return g[f] / g, b[f] - b * g[f] / g


class MatchingTests(unittest.TestCase):
    def pulls(self, rounds=12, match="both", **options):
        """(found − true) / error of all factors and offsets."""
        rng = np.random.default_rng(4)
        factors, offsets = [], []
        for _round in range(rounds):
            count = options.get("count", 5)
            g = rng.uniform(0.7, 1.4, count) if match != "offset" else np.ones(count)
            b = rng.uniform(-60.0, 60.0, count) if match != "factor" else np.zeros(count)
            with patch.object(st, "UNEVEN", 0.0):
                result = st.stitch(measured(rng, g=g, b=b, **options), match=match)
            f, o = truth(result, g, b)
            others = np.arange(count) != result.fixed
            if match != "offset":
                factors.extend(((result.factors - f) / np.where(others, result.factor_errors, 1.0))[others])
            if match != "factor":
                offsets.extend(((result.offsets - o) / np.where(others, result.offset_errors, 1.0))[others])
        return np.array(factors), np.array(offsets)

    def test_without_noise_the_truth_comes_out(self) -> None:
        g, b = [0.8, 1.2, 1.0, 1.1, 0.9], [20.0, -30.0, 5.0, 40.0, 0.0]
        with patch.object(st, "UNEVEN", 0.0):
            result = st.stitch(measured(None, g=g, b=b), match="both")
        f, o = truth(result, g, b)
        self.assertEqual(result.fixed, 2)
        np.testing.assert_allclose(result.factors, f, rtol=1e-4)
        np.testing.assert_allclose(result.offsets, o, atol=0.1)
        np.testing.assert_allclose(result.values, spectrum(result.energy) + 5.0, rtol=2e-4)
        self.assertFalse(np.isnan(result.values).any())
        np.testing.assert_allclose(np.diff(result.energy), WIDTH / 1099, rtol=1e-6)

    def test_the_errors_are_those_of_the_scatter(self) -> None:
        for match in ("both", "factor", "offset"):
            for pulls in self.pulls(match=match):
                if pulls.size:
                    with self.subTest(match):  # (of an even detector)
                        self.assertLess(abs(pulls.mean()), 0.6)  # (the windows of one round go together)
                        self.assertGreater(pulls.std(), 0.6)
                        self.assertLess(pulls.std(), 1.4)

    def test_noise_does_not_make_the_factors_small(self) -> None:
        # A fit of one window against the other, whose noise is as large as its
        # line here, takes the factor 25 % too small.
        rng = np.random.default_rng(2)

        def weak(energy):
            return 100.0 + 14.0 * line(energy, 705.0, 2.5)

        found = [
            st.stitch(measured(rng, weak, count=2, overlap=0.9, g=[1.0, 1.3], points=4000), fixed=0).factors[1] * 1.3
            for _ in range(25)
        ]
        self.assertLess(abs(np.mean(found) - 1.0), 0.05)

    def test_factors_do_not_shrink_and_the_unit_does_not_matter(self) -> None:
        rng = np.random.default_rng(3)
        windows = measured(rng, g=[1.0, 0.8, 1.3, 1.1, 0.9])
        result = st.stitch(windows)
        self.assertGreater(result.factors.min(), 0.5)
        for size in (1e-7, 1e6):
            scaled = st.stitch([st.Window(one.energy, size * one.values) for one in windows])
            np.testing.assert_allclose(scaled.factors, result.factors, rtol=1e-4)
            np.testing.assert_allclose(scaled.values, size * result.values, rtol=1e-3)

    def test_a_flat_overlap_is_said(self) -> None:
        rng = np.random.default_rng(5)
        result = st.stitch(measured(rng, flat, count=3, g=[1.0, 1.0, 1.2]), match="both")
        self.assertEqual(result.flat, {0: "factor", 2: "factor"})
        self.assertAlmostEqual(result.factors[2], 1 / 1.2, delta=0.01)
        self.assertEqual(list(result.offsets), [0.0] * 3)
        good, said = st.agreement(result)
        self.assertFalse(good)
        self.assertIn("varies too little in the overlap", " ".join(said))
        self.assertIn("match by Factor", " ".join(said))

    def test_the_noise_of_pixels_that_are_not_independent(self) -> None:
        # The scatter from pixel to pixel is less: a tenth of the noise, here.
        rng = np.random.default_rng(11)
        for points, spread in ((1100, 0.0), (1100, 2.0), (500, 1.2), (300, 0.8)):
            energy = 700.0 + np.linspace(0.0, WIDTH, points)
            ones = gaussian_filter1d(np.eye(1, 41, 20)[0], spread) if spread else np.ones(1)
            noise = np.sqrt(spectrum(energy) * np.sum(ones**2))
            found = [
                np.sqrt(st.noise_variance(energy, gaussian_filter1d(
                    rng.poisson(spectrum(energy)).astype(float), spread) if spread else rng.poisson(spectrum(energy))
                )[0]) / noise for _ in range(20)
            ]
            with self.subTest(points=points, spread=spread):
                self.assertAlmostEqual(float(np.median(found)), 1.0, delta=0.2)

    def test_good_windows_of_a_camera_agree(self) -> None:
        rng = np.random.default_rng(12)
        for points in (1100, 400):
            result = st.stitch(measured(rng, g=[1.0, 0.8, 1.2, 1.1, 0.9], points=points, spread=1.2), match="factor")
            self.assertTrue(st.agreement(result)[0], st.agreement(result)[1])
            self.assertLess(result.worst().apart, 1.7)

    def test_a_flat_overlap_of_a_camera(self) -> None:
        # Its noise, taken for lines, gave factors that were wrong by 100 %.
        rng = np.random.default_rng(13)
        for _round in range(6):
            result = st.stitch(measured(rng, flat, count=3, g=[1.0, 1.0, 1.3], points=400, spread=1.2), match="both")
            self.assertEqual(result.flat, {0: "factor", 2: "factor"})
            np.testing.assert_allclose(result.factors, [1.0, 1.0, 1 / 1.3], rtol=0.02)

    def test_a_slope_and_a_detector_that_is_not_even(self) -> None:
        # Only the background varies in the overlaps, by some percent, and the
        # detector is 3 % darker at its ends: that was taken for a factor (2.1
        # times the right one, and all overlaps agreed).
        def sloping(energy):
            return 700.0 + 25.0 * (energy - 700.0) + 900.0 * line(energy, 703.2, 1.0) + 600.0 * line(energy, 707.7, 1.0)

        def dome(place):
            return 1.0 - 0.03 * place**2

        rng = np.random.default_rng(14)
        result = st.stitch(measured(rng, sloping, count=2, overlap=0.25, response=dome, spread=1.0, points=600), match="both")
        self.assertEqual(result.flat, {1: "factor"})
        self.assertAlmostEqual(result.factors[1], 1.0, delta=0.02)
        self.assertFalse(st.agreement(result)[0])

    def test_the_errors_count_the_detector_beside_an_offset(self) -> None:
        rng = np.random.default_rng(15)
        windows = measured(rng, many_lines, response=lambda place: 1.0 - 0.03 * place**2, points=1100)
        result = st.stitch(windows, match="both")
        others = np.arange(5) != result.fixed
        self.assertEqual(result.flat, {})
        self.assertLess(np.abs((result.factors - 1.0)[others] / result.factor_errors[others]).max(), 3.0)
        self.assertLess(result.factor_errors.max(), 0.15)
        self.assertGreater(result.factor_errors[others].min(), 0.02)
        with patch.object(st, "UNEVEN", 0.0):
            alone = st.stitch(windows, match="both")
        self.assertLess(alone.factor_errors[1], 0.6 * result.factor_errors[1])
        np.testing.assert_allclose(result.factors, alone.factors)

    def test_an_uneven_detector_is_told(self) -> None:
        rng = np.random.default_rng(16)
        for match in ("both", "factor"):
            even = st.stitch(measured(rng, many_lines), match=match)
            self.assertIsNone(even.uneven)
            windows = measured(rng, many_lines, response=lambda place: 1.0 - 0.05 * place**2)
            result = st.stitch(windows, match=match)
            np.testing.assert_allclose(result.uneven, (0.967, 1.017), atol=0.02)
            good, said = st.agreement(result)
            self.assertFalse(good)
            self.assertIn("Tick Correct the detector's sensitivity", " ".join(said))
            corrected = st.stitch(windows, match=match, correct_sensitivity=True)
            self.assertIsNone(corrected.uneven)
            np.testing.assert_allclose(corrected.factors, 1.0, atol=0.06)

    def test_the_sensitivity_without_the_ends(self) -> None:
        def dome(place):
            return 1.0 - 0.12 * place**2

        def windows(seed):
            return measured(np.random.default_rng(seed), many_lines, overlap=0.5, points=500, response=dome)

        for leave_out in (0.0, 0.04, 0.1):
            used = dome(np.linspace(2.0 * leave_out - 1.0, 1.0 - 2.0 * leave_out, 201))
            used /= used.mean()
            for seed in range(4):
                told = st.stitch(windows(seed), leave_out=leave_out).uneven
                np.testing.assert_allclose(told, (used.min(), used.max()), atol=0.03)
            corrected = st.stitch(windows(0), leave_out=leave_out, correct_sensitivity=True)
            np.testing.assert_allclose(corrected.factors, 1.0, atol=0.06)
        for leave_out in (0.2, 0.25, 0.3):  # they overlap by 17 % of what is left, or not at all
            for seed in range(4):
                self.assertIsNone(st.stitch(windows(seed), leave_out=leave_out).uneven)
                with self.assertRaisesRegex(ValueError, "leave out less"):
                    st.stitch(windows(seed), leave_out=leave_out, correct_sensitivity=True)

    def test_the_sensitivity_of_noisy_windows_is_found(self) -> None:
        # It was refused for one in six: every round made a tenth of its way.
        for seed in range(20):
            windows = measured(
                np.random.default_rng(seed), lambda energy: 0.05 * spectrum(energy), points=400, spread=1.0
            )
            self.assertIsNotNone(st.stitch(windows, match="factor", correct_sensitivity=True).bends)

    def test_three_windows_in_one_place_and_any_order(self) -> None:
        rng = np.random.default_rng(6)
        g = rng.uniform(0.7, 1.4, 12)
        windows = measured(rng, count=12, overlap=0.7, g=g)
        result = st.stitch(windows, match="factor", fixed=0)
        pulls = (result.factors * g / g[0] - 1.0)[1:] * result.factors[1:] / result.factor_errors[1:]
        self.assertLess(np.abs(pulls).max(), 4.0)
        turned = [st.Window(one.energy[::-1], one.values[::-1]) for one in windows[::-1]]
        again = st.stitch(turned, match="factor", fixed=11)
        np.testing.assert_allclose(again.factors[::-1], result.factors, rtol=1e-6)
        np.testing.assert_allclose(again.values, result.values, rtol=1e-6)

    def test_a_gap_keeps_the_parts_apart(self) -> None:
        rng = np.random.default_rng(7)
        windows = measured(rng, g=[1.0, 1.2, 0.8, 1.3, 0.9])
        result = st.stitch(windows, use=[True, True, False, False, True])
        self.assertEqual(result.parts, [[0, 1], [2]])
        self.assertEqual(result.factors[2], 1.0)
        (low, high), = result.gaps
        inside = (result.energy > low) & (result.energy < high)
        self.assertTrue(np.isnan(result.values[inside]).all())
        self.assertFalse(np.isnan(result.values[~inside]).any())
        good, said = st.agreement(result)
        self.assertFalse(good)
        self.assertIn("no values there", " ".join(said))

    def test_points_without_a_number_are_not_filled(self) -> None:
        windows = measured(None, count=2)
        values = windows[0].values.copy()
        values[200:300] = np.nan  # where the other one measured nothing
        result = st.stitch([st.Window(windows[0].energy, values), windows[1]])
        lost = np.isnan(result.values)
        self.assertAlmostEqual(lost.sum(), 100, delta=2)
        self.assertGreater(result.energy[lost].min(), windows[0].energy[198])

    def test_windows_that_do_not_agree(self) -> None:
        rng = np.random.default_rng(8)
        windows = measured(rng)
        windows[3] = st.Window(windows[3].energy, windows[3].values + 400.0 * line(windows[3].energy, 713.5, 0.8))
        good, said = st.agreement(st.stitch(windows))
        self.assertFalse(good)
        self.assertIn("do not agree at 711.7–714.3 eV", said[0])

    def test_a_window_without_light(self) -> None:
        # It was made 35 times brighter, and all overlaps agreed.
        rng = np.random.default_rng(18)
        windows = measured(rng)
        dark = st.Window(windows[3].energy, rng.normal(20.0, 3.0, 1100), "dark")
        good, said = st.agreement(st.stitch([*windows[:3], dark, windows[4]], match="factor"))
        self.assertFalse(good)
        self.assertIn("× as noisy as the others. Untick it if there was no light", " ".join(said))
        # The dark level of the camera, and nothing but background in the overlaps.
        windows = measured(rng, flat, count=3)
        self.assertTrue(st.agreement(st.stitch(windows, match="factor"))[0])
        windows[2] = st.Window(windows[2].energy, rng.normal(100.0, 2.0, 1100), "dark", windows[2].position)
        good, said = st.agreement(st.stitch(windows, match="factor"))
        self.assertFalse(good)
        self.assertIn("7 × weaker than the others. Untick it if there was no light", " ".join(said))
        # Without any noise, a line is none.
        self.assertTrue(st.agreement(st.stitch(measured(None, many_lines, count=3), match="factor"))[0])
        windows = measured(rng)
        windows[3] = st.Window(windows[3].energy, np.zeros(1100), "Layer 3")
        with self.assertRaisesRegex(ValueError, "Layer 3 has the same value everywhere"):
            st.stitch(windows)

    def test_the_largest_difference_is_told(self) -> None:
        # The one nearest to its own limit was, and a short overlap differed by more.
        told = []
        shared = np.exp(-0.5 * np.arange(-4.0, 5.0) ** 2)  # the noise of neighbouring pixels
        shared /= np.sqrt(np.sum(shared**2))
        for seed in range(12):
            rng, windows = np.random.default_rng(seed), []
            for number in range(8):
                energy = 690.0 + 5.9 * number + 0.05 * np.arange(241)
                right = 2000.0 + 3000.0 * line(energy, 706.8, 1.2) + 1500.0 * line(energy, 719.9, 1.6)
                noise = np.convolve(rng.normal(size=energy.size + 8), shared, "valid")
                windows.append(st.Window(energy, right + np.sqrt(right) * noise))
            result = st.stitch(windows, match="factor")
            good, said = st.agreement(result)
            if good:
                largest = max(one.apart for one in result.told())
                told.append(largest > result.worst().apart + 0.05)
                self.assertIn(f"All overlaps agree within {largest:.1f} × the noise", said[0])
        self.assertTrue(any(told))

    def test_a_slow_difference_under_the_noise(self) -> None:
        rng = np.random.default_rng(19)
        windows = measured(rng, lambda energy: 0.05 * spectrum(energy), count=2, spread=1.0)
        self.assertTrue(st.agreement(st.stitch(windows, match="factor"))[0])
        bent = windows[1].values + 0.1 * np.mean(windows[1].values) * np.sin(3.0 * windows[1].energy)
        result = st.stitch([windows[0], st.Window(windows[1].energy, bent)], match="factor")
        self.assertLess(result.worst().apart, st.DISAGREE)
        good, said = st.agreement(result)
        self.assertFalse(good)
        self.assertIn("a slow difference of", said[0])

    def test_a_hot_pixel_is_not_the_detectors_sensitivity(self) -> None:
        rng = np.random.default_rng(20)
        windows = measured(rng, many_lines)
        windows[3].values[100] = 20000.0
        result = st.stitch(windows, match="factor")
        self.assertIsNone(result.uneven)
        self.assertIn("do not agree at 711.7–714.3 eV", st.agreement(result)[1][0])

    def test_shifts_only_where_a_line_shows_them(self) -> None:
        rng = np.random.default_rng(9)
        shifts = np.array([0.2, -0.15, 0.0, 0.25, -0.3])
        result = st.stitch(measured(rng, many_lines, shifts=shifts), correct_shifts=True)
        self.assertEqual(result.shift_states, ["found", "found", "", "found", "found"])
        self.assertLess(np.abs(result.shifts - shifts).max(), 0.03)
        still = st.stitch(measured(rng, many_lines), correct_shifts=True)
        self.assertEqual(list(still.shifts), [0.0] * 5)
        smooth = st.stitch(measured(rng, lambda e: 500.0 + 40.0 * (e - 690.0), shifts=shifts), correct_shifts=True)
        self.assertEqual(list(smooth.shifts), [0.0] * 5)
        self.assertIn("not found", smooth.shift_states)

    def test_a_shift_between_clear_and_none_is_not_found(self) -> None:
        # Shifted by 0.04 eV, measured as 0.037 ± 0.011: "needs no shift" was said of
        # it, and the next window was moved by this much too little without a word.
        windows = measured(np.random.default_rng(3), many_lines, count=3, shifts=[0.0, 0.04, 0.25])
        result = st.stitch(windows, match="factor", correct_shifts=True, fixed=0)
        self.assertEqual(result.shift_states, ["", "not found", "found"])
        self.assertEqual(result.moved_unanchored(), [2])
        self.assertFalse(st.agreement(result)[0])
        windows = measured(np.random.default_rng(3), many_lines, count=3, shifts=[0.0, 0.0, 0.25])
        result = st.stitch(windows, match="factor", correct_shifts=True, fixed=0)
        self.assertEqual(result.shift_states, ["", "none", "found"])
        self.assertEqual(list(result.shifts[:2]), [0.0, 0.0])
        self.assertEqual(list(result.shift_errors[:2]), [0.0, 0.0])

    def test_a_clear_shift_beyond_windows_that_need_none_is_corrected(self) -> None:
        # 0.04 eV, 5 of its errors: the errors of the windows before it, which stay
        # where they are, must not count against it (it was left there in 1 run of 3).
        for seed in (1, 2):
            windows = measured(np.random.default_rng(seed), many_lines, shifts=[0.0, 0.0, 0.0, 0.0, 0.04])
            result = st.stitch(windows, match="factor", correct_shifts=True, fixed=2)
            with self.subTest(seed=seed):
                self.assertEqual(result.shift_states[2:], ["", "none", "found"])
                self.assertAlmostEqual(result.shifts[4], 0.04, delta=0.012)

    def test_a_shift_beyond_a_window_that_shows_none_is_told(self) -> None:
        # No line where windows 1 and 2 (the fixed one) overlap: window 0 is moved
        # by 0.15 eV to agree with window 1, which is the one that is wrong.
        rng = np.random.default_rng(21)
        shifts = np.array([0.0, 0.15, 0.0, -0.2, 0.1])
        result = st.stitch(measured(rng, one_overlap_without_a_line, shifts=shifts), correct_shifts=True)
        self.assertEqual(result.shift_states, ["found", "not found", "", "found", "found"])
        self.assertAlmostEqual(result.shifts[0], -0.15, delta=0.03)
        self.assertEqual(result.unanchored, [0])
        good, said = st.agreement(result)
        self.assertFalse(good)
        told = [one for one in said if "whether that one is shifted itself was not found" in one]
        self.assertEqual([one[:15] for one in told], ["700.0–706.5 eV:"])
        # Window 1 is not found here either, but nothing is moved after it.
        shifts[1] = 0.0
        result = st.stitch(measured(rng, one_overlap_without_a_line, shifts=shifts), correct_shifts=True)
        self.assertEqual(result.shift_states, ["none", "not found", "", "found", "found"])
        self.assertTrue(st.agreement(result)[0], st.agreement(result)[1])

    def test_shifts_further_beyond_a_window_that_shows_none_are_told(self) -> None:
        # Window 3 is fixed and window 2 shows no line towards it: windows 1 and 0,
        # one after the other, are both placed by window 2 alone.
        rng = np.random.default_rng(22)
        shifts = np.array([0.0, 0.0, 0.15, 0.0, 0.1])
        result = st.stitch(measured(rng, third_overlap_without_a_line, shifts=shifts), correct_shifts=True, fixed=3)
        self.assertEqual(result.shift_states, ["found", "found", "not found", "", "found"])
        self.assertEqual(result.unanchored, [0, 1])
        good, said = st.agreement(result)
        self.assertFalse(good)
        told = [one for one in said if "The shift from the fixed window is not known." in one]
        self.assertEqual([one[:31] for one in told], ["700.0–706.5 and 703.9–710.4 eV:"])
        # Window 1 agrees with window 2 and stays: window 0 is still placed by it.
        shifts = np.array([0.3, 0.15, 0.15, 0.0, 0.0])
        result = st.stitch(measured(rng, third_overlap_without_a_line, shifts=shifts), correct_shifts=True, fixed=3)
        self.assertEqual(result.shift_states, ["found", "none", "not found", "", "none"])
        self.assertEqual((result.unanchored, result.moved_unanchored()), ([0, 1], [0]))
        self.assertFalse(st.agreement(result)[0])

    def test_no_shift_where_there_is_none_with_the_noise_of_a_camera(self) -> None:
        # One window in eight was moved, by up to 0.05 eV.
        pulls = []
        for seed in range(6):
            rng = np.random.default_rng(seed)
            windows = measured(rng, lambda energy: 3.0 * spectrum(energy), overlap=0.5, points=600, spread=1.2)
            self.assertEqual(list(st.stitch(windows, match="factor", correct_shifts=True).shifts), [0.0] * 5)
            shifts = np.array([0.2, -0.15, 0.0, 0.25, -0.3])
            windows = measured(rng, many_lines, shifts=shifts, points=600, spread=1.2)
            result = st.stitch(windows, match="factor", correct_shifts=True)
            found = [k for k in range(5) if result.shift_states[k] == "found"]
            pulls += [(result.shifts[k] - shifts[k]) / result.shift_errors[k] for k in found]
        self.assertGreater(len(pulls), 12)
        self.assertLess(np.sqrt(np.mean(np.square(pulls))), 2.0)

    def test_the_detectors_sensitivity(self) -> None:
        def dome(place):
            return 1.0 - 0.12 * place**2

        rng = np.random.default_rng(10)
        g = [1.1, 0.9, 1.0, 1.2, 0.8]
        windows = measured(rng, overlap=0.6, g=g, response=dome)
        result = st.stitch(windows, match="factor", correct_sensitivity=True)
        place = np.linspace(-1.0, 1.0, 1100)
        true = dome(place) / dome(place).mean()
        np.testing.assert_allclose(st.sensitivity(place, result.bends), true, atol=0.01)
        np.testing.assert_allclose(result.factors, 1.0 / np.array(g), rtol=0.03)
        self.assertIn("three windows", st.no_sensitivity(windows[:2]))
        self.assertIn("40 %", st.no_sensitivity(measured(rng, overlap=0.3)))
        self.assertIn("layers of a stack", st.no_sensitivity([st.Window(w.energy, w.values) for w in windows]))

    def test_how_the_overlaps_are_joined(self) -> None:
        energy = np.arange(0.0, 10.05, 0.1)
        rng = np.random.default_rng(11)
        noise = rng.normal(0.0, 1.0, (2, energy.size))
        windows = [st.Window(energy + start, 100.0 + one + start / 6.0) for start, one in zip((0.0, 6.0), noise)]
        at = {join: st.stitch(windows, match="nothing", join=join) for join in st.JOINS}
        middle, mean, soft = (at[join].values for join in ("middle", "mean", "soft"))
        here = at["mean"].energy
        first, second = (lambda e: np.interp(e, energy, windows[0].values)), (
            lambda e: np.interp(e, energy + 6.0, windows[1].values)
        )
        inside = (here > 6.05) & (here < 9.95)
        np.testing.assert_allclose(mean[inside], (first(here) + second(here))[inside] / 2.0)
        np.testing.assert_allclose(middle[here < 7.95], first(here)[here < 7.95])
        np.testing.assert_allclose(middle[here > 8.05], second(here)[here > 8.05])
        share = (soft - first(here))[inside] / (second(here) - first(here))[inside]
        variance = [float(np.median(window.variance)) for window in windows]
        weights = [(10.0 - here[inside]) / variance[0], (here[inside] - 6.0) / variance[1]]
        np.testing.assert_allclose(share, weights[1] / (weights[0] + weights[1]), atol=0.03)

    def test_a_fine_window_and_a_coarse_one(self) -> None:
        # Two or three coarse points on the width of a line: the factor was up to 8 % wrong.
        def shape(energy):
            return 1000.0 + 2.0 * (energy - 700.0) + 800.0 * line(energy, 703.0, 0.6) + 500.0 * line(energy, 708.0, 0.7)

        rng = np.random.default_rng(21)
        fine = 700.0 + 0.02 * np.arange(301)
        for match, offset, within in (("both", 30.0, 0.015), ("factor", 0.0, 0.003)):
            for start in (0.0, 0.05, 0.1, 0.15):
                for shift in (0.0, 0.15):
                    coarse = 701.0 + start + 0.2 * np.arange(60)
                    values = [shape(fine), 0.8 * shape(coarse + shift) + offset]
                    windows = [
                        st.Window(energy, one + 0.05 * np.sqrt(one) * rng.standard_normal(one.size))
                        for energy, one in zip((fine, coarse), values)
                    ]
                    result = st.stitch(windows, match=match, fixed=0, correct_shifts=shift > 0.0)
                    with self.subTest(match=match, start=start, shift=shift):
                        self.assertAlmostEqual(result.factors[1] * 0.8, 1.0, delta=within)
                        self.assertAlmostEqual(result.shifts[1], shift, delta=0.01)

    def test_a_fine_part_keeps_its_step(self) -> None:
        # Fine steps on an edge only, half or a tenth of the points, as absorption is measured.
        def shape(energy):
            return 1.0 + 2.5 * line(energy, 707.4, 0.3) + 0.01 * (energy - 700.0)

        for around in (0.5, 0.05 * 5):
            for far in (715.0, 760.0):
                first = np.concatenate([
                    np.arange(700.0, 706.99, around), 707.0 + 0.05 * np.arange(20), np.arange(708.0, far, around)
                ])
                second = np.arange(far - 5.0, far + 10.0, around)
                windows = [st.Window(first, shape(first)), st.Window(second, shape(second))]
                for match in ("nothing", "factor"):
                    result = st.stitch(windows, match=match)
                    with self.subTest(around=around, far=far, match=match):
                        self.assertAlmostEqual(float(np.diff(result.energy).max()), 0.05, places=6)
                        there = np.interp(first, result.energy, result.values)
                        np.testing.assert_allclose(there, shape(first), atol=2e-3)
                        self.assertLess(result.interpolated, 0.999)  # what the history says

    def test_points_measured_again_are_no_fine_step(self) -> None:
        energy = 700.0 + 0.1 * np.arange(101)
        again = np.concatenate([energy, energy + 1e-6])
        dwell = np.concatenate([700.0 + 1e-6 * np.arange(1, 6), energy])
        for first in (energy, again, dwell):
            result = st.stitch([st.Window(first, spectrum(first)), st.Window(energy + 6.0, spectrum(energy + 6.0))])
            self.assertAlmostEqual(float(np.diff(result.energy).max()), 0.1, places=4)

    def test_the_ends_left_out(self) -> None:
        windows = measured(None)
        result = st.stitch(windows, leave_out=0.1)
        self.assertAlmostEqual(result.energy[0], 700.0 + 0.1 * WIDTH, delta=0.01)
        self.assertAlmostEqual(result.overlaps[0].high - result.overlaps[0].low, 0.2 * WIDTH, delta=0.02)

    def test_a_number_with_its_error(self) -> None:
        for value, error, text in (
            (0.97234, 0.0034, "0.972 ± 0.003"), (0.97234, 0.0014, "0.9723 ± 0.0014"), (-13.6, 4.0, "−14 ± 4"),
            (1.0, 0.0, "1"), (512.3, 130.0, "512 ± 130"),
        ):
            self.assertEqual(with_error(value, error), text)


class LimitsAndWarningsTests(unittest.TestCase):
    """A point on a limit counts the same wherever the energies begin, and
    what the matching cannot tell is said."""

    def test_the_share_left_out_at_each_end(self) -> None:
        for origin, step in ((0.0, 1.0), (0.0, 0.01), (700.0, 0.03), (700.1, 0.03), (100.0, 0.03)):
            windows = []
            for first in (0, 10):
                points = first + np.arange(21)
                peaks = 100.0 * (points == 2) + 100.0 * (points == 28)  # 2 of 20 steps from an end: 10 %
                windows.append(st.Window(origin + step * points, 10.0 + points + peaks))
            for kind in (np.float64, np.float32):
                rounded = [st.Window(one.energy.astype(kind), one.values) for one in windows]
                result = st.stitch(rounded, match="nothing", join="mean", leave_out=0.1)
                with self.subTest(origin=origin, step=step, kind=kind.__name__):
                    self.assertEqual([one.energy.size for one in result.windows], [17, 17])
                    if kind is np.float64:
                        self.assertAlmostEqual(float(np.nanmax(result.values)), 138.0, 2)

    def test_the_noise_of_points_0_05_ev_apart(self) -> None:
        x = np.arange(201) * 0.05
        line = 1.0 + 3.0 * np.exp(-(((x - 5.0) / 0.75) ** 2))
        smooth = np.exp(-0.5 * np.arange(-6.0, 7.0) ** 2)
        first, second = (
            0.01 * np.convolve(noise, smooth, mode="same") for noise in np.random.default_rng(42).normal(size=(2, 201))
        )
        for origin in (0.0, 500.0, 700.0, 1000.05):
            energy = origin + 0.05 * np.arange(201)
            windows = [st.Window(energy, line + first), st.Window(energy, line + 0.5 + second)]
            result = st.stitch(windows, match="offset")
            with self.subTest(origin=origin):
                self.assertGreater(windows[0].together, 2.0)
                self.assertTrue(st.agreement(result)[0])

    @staticmethod
    def _three(overlap: int, offset: float, rng=None) -> list:
        windows = []
        for start, more in ((0, 0.0), (20, 0.0), (61 - overlap, offset)):
            x = np.arange(start, start + 41.0)
            noise = 0.0 if rng is None else rng.normal(0.0, 1.0, x.size)
            windows.append(st.Window(x, 100.0 + x + 0.2 * np.sin(x) + more + noise))
        return windows

    def test_an_overlap_too_short_to_match_by_can_disagree(self) -> None:
        for overlap in (2, 6, 7, 8):
            for turned in (1, -1):
                windows = self._three(overlap, 100.0)[::turned]
                good, said = st.agreement(st.stitch(windows, match="nothing"))
                with self.subTest(overlap=overlap, turned=turned):
                    self.assertFalse(good)
                    self.assertIn("The windows do not agree at ", said[0])
        rng = np.random.default_rng(3)
        for overlap in (4, 7, 8):
            good, said = st.agreement(st.stitch(self._three(overlap, 0.0, rng), match="nothing"))
            self.assertTrue(good, said)

    def test_good_windows_that_share_a_few_points(self) -> None:
        # Each half over the next, and 3 to 5 points over the one after that;
        # neighbouring pixels share their noise, as those of a camera do.
        spread = np.exp(-0.5 * np.arange(-4.0, 5.0) ** 2)
        spread /= np.sqrt(np.sum(spread**2))
        said = 0
        for seed in range(20):
            rng, windows = np.random.default_rng(seed), []
            for start in 690.0 + 5.9 * np.arange(8):
                energy = start + 0.05 * np.arange(241)
                counts = spectrum(energy)
                noise = np.sqrt(counts) * np.convolve(rng.normal(size=249), spread, mode="valid")
                windows.append(st.Window(energy, (counts + noise) * rng.uniform(0.8, 1.2)))
            result = st.stitch(windows, match="factor")
            short = [one for one in result.told() if one.difference.size < 10]
            self.assertEqual(len(short), 6)
            said += sum(one.apart > result.limit(one) for one in short)
        self.assertEqual(said, 0)

    def test_windows_that_are_not_matched_are_not_compared(self) -> None:
        good, said = st.agreement(st.stitch(self._three(5, 100.0), match="offset"))
        self.assertFalse(good)
        self.assertTrue(any("too short to match by" in one for one in said), said)
        self.assertFalse(any("do not agree" in one for one in said), said)

    def test_no_energies_in_common(self) -> None:
        x = np.arange(20.0)
        windows = [st.Window(x, 10.0 + np.sin(x)), st.Window(x + 19.5, 10.0 + np.cos(x))]
        good, said = st.agreement(st.stitch(windows, match="nothing"))
        self.assertFalse(good)
        self.assertTrue(any("whether they agree is not known" in one for one in said), said)

    def test_a_fine_part_that_the_steps_cannot_show(self) -> None:
        def window(x):
            return st.Window(x, 1.0 + 10.0 * np.exp(-0.5 * ((x - 710.25) / 0.0625) ** 2) + 0.3 * np.cos(0.5 * x))

        fine = np.unique(np.r_[np.arange(700.0, 781.0, 0.5), 710.0 + np.arange(65) / 128.0])
        far = [np.arange(755.0, 856.25, 0.5), np.arange(836.0, 857.25, 0.5)]
        for turned in (1, -1):
            windows = [window(one[::turned]) for one in (fine, *far)]
            kept = st.stitch(windows, use=[True, True, False], fixed=0, match="nothing")
            self.assertAlmostEqual(float(np.nanmax(kept.values)), float(windows[0].values.max()), 6)
            self.assertIsNone(kept.lost)
            lost = st.stitch(windows, use=[True, True, True], fixed=0, match="nothing")
            good, said = st.agreement(lost)
            self.assertFalse(good)
            self.assertTrue(any(one.startswith("710.00–710.50 eV: measured in steps of 0.0078 eV") for one in said), said)
        # One energy read twice, a little beside each other, is no fine part.
        x = np.sort(np.r_[np.arange(700.0, 900.0, 0.5), 710.000001])
        whole = st.stitch([window(x), window(far[0] + 100.0)], match="nothing")
        self.assertIsNone(whole.lost)


class StitchWindowTests(MainWindowTestCase):
    CLEAR_SETTINGS = ("stitch",)

    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True

    def stack(self, voltages=(702.0, 704.6, 707.2), g=(1.0, 0.8, 1.2), recorded=True, response=1.0):
        """Kinetic energies along x, 0.02 eV per pixel, STV at pixel 160."""
        rng = np.random.default_rng(1)
        energy = (np.arange(321) - 160) * 0.02
        rows = [response * one * spectrum(voltage + energy) for one, voltage in zip(g, voltages)]
        data = rng.poisson(np.repeat(np.array(rows)[:, None, :], 9, axis=1)).astype(float)
        array = ImageStack(data, name="Fe").data_array
        if recorded:
            array = array.assign_coords(z=("z", np.array(voltages), {"long_name": "Start Voltage", "units": "V"}))
        stack = ImageStack.from_xarray(array, name="Fe")
        return self.window.experiment.add_stack(stack, name="Fe")

    def profile(self, item, mode="KE"):
        self.window._refresh_browser()
        self.window.display_experiment_item(item.item_id)
        display = self.window._active_stack_display_window
        self.window.launch_xps_profile()
        profile = self.window.xps_profile_windows[item.item_id]
        profile.spin_epp.setValue(0.02)
        profile.spin_hv.setValue(1000.0)
        profile.set_xps_scale((40.0, 4.0), (280.0, 4.0))
        display.viewer._set_line_roi_points(QPointF(0.0, 4.0), QPointF(320.0, 4.0))
        display.viewer.set_line_profile_defined(True)
        if mode == "BE":
            profile.cmb_energy_mode.setCurrentIndex(1)
        self.window.plot_xps_profile(window=profile, source_display=display, show_errors=False)
        return profile

    def add_spectrum(self, name, low, high, step=0.05, label="Binding energy", units="eV", turn=False, factor=1.0):
        energy = np.arange(low, high, step)
        values = factor * spectrum(energy * {"keV": 1000.0}.get(units, 1.0))
        energy, values = (one[::-1] if turn else one for one in (energy, values))
        return self.window.experiment.add_profile(
            xr.DataArray(values.copy(), dims=("x",), coords={
                "x": ("x", energy.copy(), {"long_name": label, "units": units})
            }, attrs={"long_name": "Counts"}),
            name=name, kind="profile",
        ).item_id

    def stitch(self, ids):
        self.window._refresh_browser()
        with patch.object(self.window.workspace, "selected_item_ids", return_value=ids), \
                patch.object(QMessageBox, "information") as told:
            self.window.open_stitch_spectra()
        if self.window.stitch_windows:
            return self.window.stitch_windows[-1]
        return told.call_args.args[2]

    def test_the_layers_along_the_line_of_an_xps_profile(self) -> None:
        item = self.stack()
        profile = self.profile(item)
        profile.btn_stitch.click()
        window, = self.window.stitch_windows
        np.testing.assert_allclose([w.low for w in window.source.windows], [698.8, 701.4, 704.0], atol=1e-6)
        self.assertEqual(window.source.axis, "Kinetic Energy (eV)")
        np.testing.assert_allclose(window.result.factors, [0.8, 1.0, 0.8 / 1.2], rtol=0.15)
        self.assertIn("Not in the errors: a detector that is evenly brighter", window.lbl_notes.text())
        profile.btn_stitch.click()  # the same window again
        self.assertEqual(len(self.window.stitch_windows), 1)
        before = {one.item_id for one in self.window.experiment.items()}
        window.btn_save.click()
        saved, = (one for one in self.window.experiment.items() if one.item_id not in before)
        self.assertEqual(saved.name, "Fe_stitched")
        np.testing.assert_array_equal(saved.profile.values, window.result.values)
        found = self.window._set_spectrum(saved.item_id)
        self.assertEqual((energy_axis_kind(found.x_label), found.photon_energy), ("kinetic", 1000.0))
        record = get_analysis_metadata(saved)["parameters"]["profile_operation"]
        self.assertEqual(record["start_voltages_V"], [702.0, 704.6, 707.2])
        self.assertEqual(record["windows"][0]["factor"], float(window.result.factors[0]))
        # The line goes on, and the window with it.
        display = self.window._active_stack_display_window or self.window._display_for_profile_window(profile)
        display.viewer._set_line_roi_points(QPointF(10.0, 4.0), QPointF(320.0, 4.0))
        self.window.plot_xps_profile(window=profile, source_display=display, show_errors=False)
        self.assertTrue(window.refresh())
        self.assertAlmostEqual(window.source.windows[0].low, 699.0, places=6)

    def test_binding_energies_as_an_xps_profile_keeps_them(self) -> None:
        profile = self.profile(self.stack(), mode="BE")
        self.window.open_stitch_layers(profile)
        window, = self.window.stitch_windows
        window.save()
        saved = next(i for i in self.window.experiment.items() if i.name == "Fe_stitched")
        energy = saved.profile.coords["distance"].values
        self.assertGreater(energy[0], energy[-1])
        self.assertAlmostEqual(energy[0], 1000.0 - 4.27 - 698.8, places=6)
        self.assertEqual(energy_axis_kind(self.window._set_spectrum(saved.item_id).x_label), "binding")

    def test_the_corrected_sensitivity_is_told_for_the_part_used(self) -> None:
        # With ends left out it was read off the curve beyond them too, where nothing holds it.
        place = np.linspace(-1.0, 1.0, 321)
        dome = 1.0 - 0.12 * place**2
        item = self.stack(700.0 + 3.2 * np.arange(6), np.ones(6), response=dome)
        self.window.open_stitch_layers(self.profile(item))
        window, = self.window.stitch_windows
        window.chk_sensitivity.setChecked(True)
        for percent in (0, 10, 15):
            window.spin_leave_out.setValue(max(percent, 1))
            window.chk_leave_out.setChecked(percent > 0)
            used = dome[np.abs(place) <= 1.0 - percent / 50.0]
            with self.subTest(percent=percent):
                told = re.search(r"Sensitivity along the line(.*): ([0-9.]+) to ([0-9.]+)\.", window.lbl_notes.text())
                true = (used.min() / used.mean(), used.max() / used.mean())
                np.testing.assert_allclose((float(told[2]), float(told[3])), true, atol=0.02)
                self.assertEqual("without the ends left out" in told[1], percent > 0)

    def test_start_voltages_that_nobody_recorded_are_asked_for(self) -> None:
        profile = self.profile(self.stack(recorded=False))
        with patch("pyathina.app_stitch.run_dialog", return_value=False) as asked:
            self.window.open_stitch_layers(profile)
        self.assertEqual((asked.call_count, self.window.stitch_windows), (1, []))

        def answer(dialog) -> bool:
            self.assertFalse(dialog.voltages())
            dialog.edit_first.setText("702")
            dialog.edit_step.setText("2.6")
            return True

        with patch("pyathina.app_stitch.run_dialog", side_effect=answer):
            self.window.open_stitch_layers(profile)
        window, = self.window.stitch_windows
        self.assertAlmostEqual(window.source.windows[2].low, 704.0, places=6)
        self.assertIn("typed", window.lbl_notes.text())
        # Another STV in the XPS profile moves nothing here: that is said.
        profile.spin_stv.setValue(702.0 + 2.6 * profile.spin_layer.value())
        window.refresh()
        self.assertNotIn("does not count here", window.lbl_notes.text())
        profile.spin_stv.setValue(703.5)
        self.assertTrue(window.refresh())
        self.assertIn("(703.5 V): it does not count here", window.lbl_notes.text())
        self.assertAlmostEqual(window.source.windows[2].low, 704.0, places=6)

    def test_the_dialog_for_start_voltages(self) -> None:
        dialog = StartVoltagesDialog(3, None)
        self.addCleanup(dispose, dialog)
        ok = dialog.buttons.button(dialog.buttons.StandardButton.Ok)
        for first, step, right in (("", "", False), ("100", "", False), ("100", "0", False), ("100", "4", True)):
            dialog.edit_first.setText(first)
            dialog.edit_step.setText(step)
            self.assertEqual(ok.isEnabled(), right, (first, step))
        dialog.radio_list.setChecked(True)
        for text, right in (("1 2", False), ("5, 5, 5", False), ("108, 112, 118", True)):
            dialog.edit_list.setText(text)
            self.assertEqual(ok.isEnabled(), right, text)
        self.assertEqual(dialog.voltages(), [108.0, 112.0, 118.0])

    def test_spectra_of_the_data_browser(self) -> None:
        ids = [
            self.add_spectrum("a", 700.0, 708.0, turn=True), self.add_spectrum("b", 705.0, 713.0, 0.04, factor=2.0),
            self.add_spectrum("c", 0.710, 0.722, 5e-5, units="keV"),
        ]
        line = {"operation": "console", "command": "a = a"}
        self.window.experiment.get(ids[0]).profile.attrs.update(
            {"ListOfOperations": ["console"], IMAGE_OPERATIONS_METADATA_KEY: [line]}
        )
        window = self.stitch(ids)
        np.testing.assert_allclose(window.result.factors, [2.0, 1.0, 2.0], rtol=1e-2)
        self.assertFalse(window.chk_sensitivity.isVisibleTo(window))
        window.cmb_fixed.setCurrentIndex(1)  # a, which goes down in energy
        window.save()
        saved = next(i for i in self.window.experiment.items() if i.name == "a_stitched")
        self.assertEqual([step["operation"] for step in curve_steps(saved)], ["console", "stitch_spectra"])
        saved = saved.profile
        energy = saved.coords["x"]
        self.assertGreater(float(energy[0]), float(energy[-1]))
        self.assertEqual(dict(energy.attrs), {"long_name": "Binding energy", "units": "eV"})
        np.testing.assert_allclose(saved.values, spectrum(energy.values), rtol=3e-3)
        # Changed since: looked at first, then saved.
        self.window.experiment.get(ids[1]).profile.values[:] *= 3.0
        window.save()
        names = [i.name for i in self.window.experiment.items() if "stitched" in i.name]
        self.assertEqual(names, ["a_stitched"])
        self.assertAlmostEqual(window.result.factors[1], 1 / 6, delta=0.01)

    def test_a_shift_from_the_fixed_window_that_is_not_known_is_orange(self) -> None:
        ids = []
        for name, made in zip("abc", measured(
            np.random.default_rng(21), one_overlap_without_a_line, count=3, shifts=[0.0, 0.15, 0.0]
        )):
            ids.append(self.window.experiment.add_profile(
                xr.DataArray(made.values, dims=("x",), coords={
                    "x": ("x", made.energy, {"long_name": "Kinetic energy", "units": "eV"})
                }), name=name, kind="profile",
            ).item_id)
        window = self.stitch(ids)
        window.cmb_fixed.setCurrentIndex(window.cmb_fixed.findData(2))
        window.chk_shifts.setChecked(True)
        self.assertEqual(window.result.shift_states, ["found", "not found", ""])
        colors = [window.table.item(row, SHIFT).foreground().color().name() for row in range(3)]
        orange = QColor(tokens().warning).name()
        self.assertEqual([color == orange for color in colors], [True, False, False])
        self.assertIn("whose own from the fixed window is not known", window.table.item(0, SHIFT).toolTip())
        self.assertIn("The shift from the fixed window is not known.", window.lbl_agreement.text())
        self.assertIn("The shift from the fixed window is not known.", " ".join(window.record()["remarks"]))

    def test_the_note_of_a_shift_is_true_of_a_neighbour_that_shows_a_shift_or_none(self) -> None:
        # Beyond a window that was not found, the neighbour is not always that one:
        # the note said of every neighbour that its shift was not found.
        ids = []
        for name, made in zip("abcd", measured(
            np.random.default_rng(22), third_overlap_without_a_line, count=4, shifts=[0.3, 0.15, 0.15, 0.0]
        )):
            ids.append(self.window.experiment.add_profile(
                xr.DataArray(made.values, dims=("x",), coords={
                    "x": ("x", made.energy, {"long_name": "Kinetic energy", "units": "eV"})
                }), name=name, kind="profile",
            ).item_id)
        window = self.stitch(ids)
        window.cmb_fixed.setCurrentIndex(window.cmb_fixed.findData(3))
        window.chk_shifts.setChecked(True)
        self.assertEqual(window.result.shift_states, ["found", "none", "not found", ""])
        notes = [window.table.item(row, SHIFT).toolTip() for row in range(4)]
        self.assertEqual(["from the fixed window is not known" in note for note in notes], [True, True, False, False])
        self.assertIn("needs no shift", notes[1])
        self.assertEqual(["was not found" in note for note in notes], [False] * 4)
        orange = QColor(tokens().warning).name()
        colors = [window.table.item(row, SHIFT).foreground().color().name() for row in range(4)]
        self.assertEqual([color == orange for color in colors], [True, False, False, False])

    def test_what_cannot_be_stitched_is_refused_in_words(self) -> None:
        binding = self.add_spectrum("binding", 700.0, 708.0)
        kinetic = self.add_spectrum("kinetic", 705.0, 712.0, label="Kinetic energy")
        length = self.add_spectrum("length", 705.0, 712.0, label="Distance", units="µm")
        self.assertIn("binding has binding energies, kinetic has kinetic energies", self.stitch([binding, kinetic]))
        self.assertIn("length has no energy axis", self.stitch([binding, length]))
        self.assertIn("Select two or more spectra", self.stitch([binding]))
        self.assertIn("41 spectra are selected", self.stitch([binding] * 41))

    def test_a_tick_the_fixed_window_and_the_settings(self) -> None:
        window = self.stitch([self.add_spectrum(n, a, a + 8.0) for n, a in (("a", 700.0), ("b", 705.0), ("c", 710.0))])
        self.assertEqual(window.table.item(1, 1).text(), "1 (fixed)")
        window._row_double_clicked(0, 1)
        self.assertEqual(window.table.item(0, 1).text(), "1 (fixed)")
        window.table.item(1, 0).setCheckState(Qt.CheckState.Unchecked)
        self.assertEqual((window.result.used, window.table.item(1, 1).text()), ([0, 2], "—"))
        self.assertIn("Nothing was measured from 707.95 to 710.00 eV", window.lbl_agreement.text())
        window.table.item(2, 0).setCheckState(Qt.CheckState.Unchecked)
        self.assertEqual(window.lbl_agreement.text(), "Tick two windows or more.")
        self.assertFalse(window.btn_save.isEnabled())
        window.cmb_match.setCurrentIndex(window.cmb_match.findData("offset"))
        window.close()
        QApplication.processEvents()
        self.assertEqual(self.window.stitch_windows, [])
        again = self.stitch([self.add_spectrum(n, a, a + 8.0) for n, a in (("d", 700.0), ("e", 705.0))])
        self.assertEqual(again.cmb_match.currentData(), "offset")

    def ticked(self, window) -> list[str]:
        """The windows ticked in the table."""
        return [
            one.name for row, one in enumerate(window.source.windows)
            if window.table.item(row, 0).checkState() == Qt.CheckState.Checked
        ]

    def test_ticks_and_the_fixed_window_go_with_their_spectra(self) -> None:
        ids = [
            self.add_spectrum(name, low, low + 8.0)
            for name, low in (("a", 700.0), ("b", 703.0), ("c", 706.0), ("d", 709.0))
        ]
        window = self.stitch(ids)
        window.table.item(0, 0).setCheckState(Qt.CheckState.Unchecked)
        window._row_double_clicked(2, 1)
        self.window._remove_items_now([self.window.experiment.get(ids[1])])
        self.assertTrue(window.refresh())
        self.assertEqual(self.ticked(window), ["c", "d"])
        self.assertEqual(window.source.windows[window.cmb_fixed.currentData()].name, "c")
        self.assertEqual(window.table.item(1, 1).text(), "1 (fixed)")
        # The fixed one gone: the one in the middle again.
        extra = self.add_spectrum("e", 700.0, 708.0)
        window = self.stitch([ids[0], ids[2], ids[3], extra])
        window._row_double_clicked(1, 1)
        self.window._remove_items_now([self.window.experiment.get(ids[2])])
        window.refresh()
        self.assertIsNone(window.cmb_fixed.currentData())
        self.assertEqual(len(self.ticked(window)), 3)

    def change_layers(self, item, order) -> None:
        """The layers of the stack in another order, or some of them; their
        start voltages, where recorded, with them."""
        stack = ImageStack.from_xarray(item.stack.data_array.isel(z=list(order)), name="Fe")
        self.window.experiment.update_stack(item.item_id, stack)
        self.window.stack_display_windows[item.item_id].set_stack(stack)

    def test_ticks_go_with_their_layers(self) -> None:
        item = self.stack()
        window = self.window
        window.open_stitch_layers(self.profile(item))
        stitch, = window.stitch_windows
        stitch.table.item(0, 0).setCheckState(Qt.CheckState.Unchecked)
        stitch._row_double_clicked(1, 1)
        self.assertEqual(self.ticked(stitch), ["Layer 1 (704.6 V)", "Layer 2 (707.2 V)"])
        self.change_layers(item, (2, 1, 0))
        self.assertTrue(stitch.refresh())
        self.assertEqual(self.ticked(stitch), ["Layer 0 (707.2 V)", "Layer 1 (704.6 V)"])
        self.assertEqual(stitch.cmb_fixed.currentData(), 1)
        self.change_layers(item, (0, 2))
        stitch.refresh()
        self.assertEqual(self.ticked(stitch), ["Layer 0 (707.2 V)"])
        # Other values in the same layers: the ticks stay where they are.
        stack = item.stack
        self.window.experiment.update_stack(
            item.item_id, ImageStack.from_xarray(stack.data_array.copy(data=2.0 * stack.data), name="Fe")
        )
        self.assertTrue(stitch.refresh())
        self.assertEqual(self.ticked(stitch), ["Layer 0 (707.2 V)"])

    def test_typed_start_voltages_go_with_their_layers(self) -> None:
        item = self.stack(recorded=False)
        profile = self.profile(item)

        def answer(dialog) -> bool:
            dialog.radio_list.setChecked(True)
            dialog.edit_list.setText("702, 704.6, 707.2")
            return True

        with patch("pyathina.app_stitch.run_dialog", side_effect=answer):
            self.window.open_stitch_layers(profile)
        stitch, = self.window.stitch_windows

        def lows() -> list[float]:
            stitch.refresh()
            return [round(one.low, 3) for one in stitch.source.windows]

        self.assertEqual(lows(), [698.8, 701.4, 704.0])
        whole = item.stack
        self.change_layers(item, (2, 1, 0))
        self.assertEqual(lows(), [704.0, 701.4, 698.8])
        self.change_layers(item, (0, 2))
        self.assertEqual(lows(), [704.0, 698.8])
        # Other values, the layers as they are.
        stack = item.stack
        self.window.experiment.update_stack(
            item.item_id, ImageStack.from_xarray(stack.data_array.copy(data=2.0 * stack.data), name="Fe")
        )
        self.assertEqual(lows(), [704.0, 698.8])
        # All layers back as they were.
        self.window.experiment.update_stack(item.item_id, whole)
        self.assertEqual(lows(), [698.8, 701.4, 704.0])
        # A layer nobody typed a voltage for: they are asked for again.
        data = whole.data.copy()
        data[:] = np.stack([whole.data[1], whole.data[2], whole.data[0] + whole.data[1]])
        self.window.experiment.update_stack(
            item.item_id, ImageStack.from_xarray(whole.data_array.copy(data=data), name="Fe")
        )
        stitch.refresh()
        self.assertIn("press Start Voltages", stitch.lbl_agreement.text())

    def test_typed_start_voltages_of_layers_that_are_alike(self) -> None:
        # Told apart by their order only: with one of them removed, the
        # voltages of the first ones stood for the ones that were left.
        item = self.stack(recorded=False)
        whole = item.stack
        data = np.stack([whole.data[0], whole.data[0], whole.data[0], whole.data[2]])
        array = xr.DataArray(data, dims=("z", "y", "x"))
        self.window.experiment.update_stack(item.item_id, ImageStack.from_xarray(array, name="Fe"))
        profile = self.profile(item)

        def answer(dialog) -> bool:
            dialog.radio_list.setChecked(True)
            dialog.edit_list.setText("702, 704.6, 707.2, 709.8")
            return True

        with patch("pyathina.app_stitch.run_dialog", side_effect=answer):
            self.window.open_stitch_layers(profile)
        stitch, = self.window.stitch_windows
        alike = item.stack
        self.change_layers(item, (1, 2, 3))
        stitch.refresh()
        self.assertIn("press Start Voltages", stitch.lbl_agreement.text())
        # All of them there again: known, also at other numbers.
        self.window.experiment.update_stack(item.item_id, alike)
        stitch.refresh()
        self.assertEqual([round(one.low, 3) for one in stitch.source.windows], [698.8, 701.4, 704.0, 706.6])
        self.change_layers(item, (3, 0, 1, 2))
        stitch.refresh()
        self.assertEqual([round(one.low, 3) for one in stitch.source.windows], [706.6, 698.8, 701.4, 704.0])

    def test_no_text_makes_the_window_wider(self) -> None:
        window = self.stitch([self.add_spectrum(f"{n}" * 80, a, a + 8.0) for n, a in (("a", 700.0), ("b", 705.0))])
        width = window.minimumSizeHint().width()
        window.lbl_agreement.setText("word " * 200)
        window.lbl_source.setText("w" * 400)
        QApplication.processEvents()
        self.assertLessEqual(window.minimumSizeHint().width(), width)
        self.assertLess(width, 620)


if __name__ == "__main__":
    unittest.main()
