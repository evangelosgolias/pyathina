"""Additions to XMCD Sum Rules and Moment maps: a line through the pre-edge,
and w2 matched to w1 once for the whole image."""

from __future__ import annotations

import json
import os
import unittest
from dataclasses import replace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import app_settings, use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtWidgets import QApplication, QDialog, QMessageBox
from scipy.ndimage import gaussian_filter

from pyathina import moment_maps as mm
from pyathina import peak_fit as pf
from pyathina import sum_rules as sr
from pyathina import xas_edges as xe
from pyathina.moment_maps_dialog import MomentMapOptions, MomentMapsDialog
from pyathina.spectrum_sets import SpectrumSet
from pyathina.sum_rules_window import SumRulesWindow
from tests import test_moment_maps_ui
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose

FE = np.arange(690.0, 745.01, 0.25)


def pair(energies=FE, edges=(707.0, 720.1), background: float = 5.0, white_line: float = 5.0):
    """μ+ and μ− of a metal with long tails, on ``background`` edge steps."""
    steps = xe.EdgeSteps(pre=float(energies[0]), edges=edges, post=float(energies[-1]), width=1.2)
    first = pf.voigt(energies, edges[0] + 1.0, white_line, 1.2, 0.72)
    second = pf.voigt(energies, edges[1] + 1.0, 0.45 * white_line, 1.2, 0.96)
    mean = background + xe.step_sum(energies, steps) + first + second
    dichroism = -0.10 * first + 0.09 * second
    return mean + 0.5 * dichroism, mean - 0.5 * dichroism


def fall(energies=FE, share: float = 0.1) -> np.ndarray:
    """Light that falls by ``share`` over the scan."""
    return 1.0 - share * (energies - energies[0]) / np.ptp(energies)


def settings_for(w1, w2, energies=FE, **changes) -> sr.SumRuleSettings:
    found = xe.find_edge_points(energies, 0.5 * (w1 + w2), splitting=13.1)
    return sr.SumRuleSettings(steps=found.steps, element="Fe", holes=3.39, **changes)


def moments(w1, w2, settings, energies=FE) -> np.ndarray:
    found = sr.analyse(energies, w1, w2, settings).moments
    return np.array([found["orbital"], found["spin"]])


class LineTests(unittest.TestCase):
    REGION = (690.0, 700.0)

    def test_a_falling_background_is_taken_off(self) -> None:
        w1, w2 = pair()
        settings = settings_for(w1, w2)
        flat = moments(w1, w2, settings)
        lined = replace(settings, line=self.REGION)
        clean = moments(w1, w2, lined)
        falling = 5.0 * (1.0 - fall())
        first, second = w1 - falling, w2 - falling
        without = moments(first, second, settings)
        np.testing.assert_allclose(moments(first, second, lined), clean, rtol=0.02)
        self.assertGreater(abs(without[1] / flat[1] - 1.0), 0.1)
        self.assertLess(abs(clean[1] / flat[1] - 1.0), 0.05)

    def test_one_slope_for_both_leaves_a_clean_pair(self) -> None:
        # With a line of its own each, the foot of the dichroism in the region
        # tilted the XMCD: m_orb was half too large.
        w1, w2 = pair()
        settings = settings_for(w1, w2)
        flat = moments(w1, w2, settings)
        lined = moments(w1, w2, replace(settings, line=self.REGION))
        self.assertLess(abs(lined[0] / flat[0] - 1.0), 0.1)
        weights = sr.line_weights(FE, self.REGION)
        away = FE - weights[0] @ FE
        own = [y - weights[0] @ y - (weights[1] @ y) * away for y in (w1, w2)]
        self.assertGreater(abs(moments(*own, settings)[0] / flat[0] - 1.0), 0.2)

    def test_another_gain_of_w2_changes_nothing(self) -> None:
        w1, w2 = (y * fall() for y in pair())
        settings = settings_for(w1, w2, line=self.REGION)
        np.testing.assert_allclose(moments(w1, 0.97 * w2, settings), moments(w1, w2, settings), rtol=1e-4)

    def test_the_line_is_the_one_of_the_formula(self) -> None:
        rng = np.random.default_rng(2)
        w1, w2 = (y + rng.normal(0.0, 0.01, FE.size) for y in pair())
        inside = (FE >= 690.0) & (FE <= 700.0)
        middle = FE[inside].mean()
        slopes = [np.polyfit(FE[inside], y[inside], 1)[0] for y in (w1, w2)]
        heights = [y[inside].mean() for y in (w1, w2)]
        line = 1.0 + sum(slopes) / sum(heights) * (FE - middle)
        first, second = sr.without_line(FE, w1, w2, self.REGION)
        np.testing.assert_allclose(first, w1 - heights[0] * line, atol=1e-10)
        np.testing.assert_allclose(second, w2 - heights[1] * line, atol=1e-10)

    def test_the_order_of_the_energies_does_not_matter(self) -> None:
        w1, w2 = (y * fall() for y in pair())
        settings = settings_for(w1, w2, line=self.REGION)
        result = sr.analyse(FE, w1, w2, settings)
        turned = sr.analyse(FE[::-1], w1[::-1], w2[::-1], settings)
        self.assertEqual(turned.moments, result.moments)
        self.assertEqual(
            sr.remarks(FE[::-1], w1[::-1], w2[::-1], settings, turned), sr.remarks(FE, w1, w2, settings, result)
        )

    def test_the_noise_shown_is_that_of_repeated_scans(self) -> None:
        w1, w2 = (y * fall() for y in pair())
        settings = settings_for(w1, w2, line=self.REGION)
        rng = np.random.default_rng(5)
        found, shown = [], []
        for run in range(150):
            noisy = [y + rng.normal(0.0, 0.006, FE.size) for y in (w1, w2)]
            found.append(moments(*noisy, settings))
            if run < 15:
                error = sr.noise_uncertainty(FE, *noisy, settings)
                shown.append((error["orbital"], error["spin"]))
        ratio = np.median(shown, axis=0) / np.std(found, axis=0)
        self.assertTrue(np.all((ratio > 0.75) & (ratio < 1.35)), ratio)

    def test_the_noise_of_the_edge_step_counts_the_line(self) -> None:
        w1, w2 = pair(background=60.0)
        rng = np.random.default_rng(6)
        for changes in ({}, {"match": False}, {"swap": True}):
            settings = settings_for(w1, w2, line=(690.0, 697.0), **changes)
            jumps, shown = [], []
            for _run in range(150):
                noisy = [w1 + rng.normal(0.0, 0.12, FE.size), 0.5 * (w2 + rng.normal(0.0, 0.12, FE.size))]
                result = sr.analyse(FE, *noisy, settings)
                jumps.append(result.jump)
                said = [text for text in sr.remarks(FE, *noisy, settings, result) if "hardly more" in text]
                if said:
                    shown.append(float(said[0].split("± ")[1].split(")")[0]))
            self.assertGreater(len(shown), 100, changes)
            self.assertAlmostEqual(np.median(shown) / np.std(jumps), 1.0, delta=0.25, msg=str(changes))

    def test_a_short_pre_edge_is_said(self) -> None:
        for start, said in ((698.0, True), (690.0, False)):
            energies = np.arange(start, 745.01, 0.25)
            w1, w2 = pair(energies)
            settings = settings_for(w1, w2, energies)
            settings.line = sr.line_region(energies, settings.steps)
            result = sr.analyse(energies, w1, w2, settings)
            for per_unit in (1.0, 1000.0):  # and on an axis in keV
                scaled = settings.copy()
                for name in ("pre", "post", "width", "average"):
                    setattr(scaled.steps, name, getattr(settings.steps, name) / per_unit)
                scaled.steps.edges = tuple(edge / per_unit for edge in settings.steps.edges)
                scaled.line = tuple(value / per_unit for value in settings.line)
                text = " ".join(sr.remarks(energies / per_unit, w1, w2, scaled, result, per_unit))
                self.assertEqual("too short for a line" in text, said, (start, per_unit))
        self.assertIn("starts only 9", self._remark_with_region_before_the_scan())

    @staticmethod
    def _remark_with_region_before_the_scan() -> str:
        # The region begins before the scan does: the scan counts.
        energies = np.arange(698.0, 745.01, 0.25)
        w1, w2 = pair(energies)
        settings = settings_for(w1, w2, energies, line=(680.0, 701.0))
        return " ".join(sr.remarks(energies, w1, w2, settings, sr.analyse(energies, w1, w2, settings)))

    def test_a_region_on_the_foot_of_the_edge_is_said(self) -> None:
        # On a flat background the line made m_spin 20 % too small with a
        # region up to 1 eV before the edge, and nothing was said.
        w1, w2 = pair()
        settings = settings_for(w1, w2)
        spin = moments(w1, w2, settings)[1]
        edge = settings.steps.edges[0]
        for off, said in ((1.0, True), (3.5, True), (4.0, False), (8.0, False)):
            settings.line = (690.0, edge - off)
            result = sr.analyse(FE, w1, w2, settings)
            text = " ".join(sr.remarks(FE, w1, w2, settings, result))
            self.assertEqual("the foot of the white line tilts the line" in text, said, (off, text))
            if off == 1.0:
                self.assertGreater(abs(result.moments["spin"] / spin - 1.0), 0.15)
        # In keV, too; and a scan that begins too late says that alone.
        settings.line = (0.690, (edge - 1.0) / 1000.0)
        for name in ("pre", "post", "width", "average"):
            setattr(settings.steps, name, getattr(settings.steps, name) / 1000.0)
        settings.steps.edges = tuple(value / 1000.0 for value in settings.steps.edges)
        text = " ".join(sr.remarks(FE / 1000.0, w1, w2, settings, result, 1000.0))
        self.assertIn("ends only 1", text)
        late = FE[FE >= 703.0]
        first, second = pair(late)
        settings = settings_for(first, second, late, line=(703.0, 705.0))
        text = " ".join(sr.remarks(late, first, second, settings, sr.analyse(late, first, second, settings)))
        self.assertIn("too short for a line", text)
        self.assertNotIn("the foot of the white line", text)

    def test_no_line_through_too_few_energies(self) -> None:
        w1, w2 = pair()
        with self.assertRaisesRegex(ValueError, "holds 1 energy: a line needs"):
            sr.analyse(FE, w1, w2, settings_for(w1, w2, line=(690.0, 690.1)))
        with self.assertRaisesRegex(ValueError, "690 – 690.4 holds 2 energies: a line needs at least three"):
            sr.analyse(FE, w1, w2, settings_for(w1, w2, line=(690.0, 690.4)))
        with self.assertRaisesRegex(ValueError, "end before the first edge"):
            sr.analyse(FE, w1, w2, settings_for(w1, w2, line=(690.0, 712.0)))

    def test_spectra_without_a_background_have_no_line_to_share(self) -> None:
        # The heights are chance there: the line of one spectrum rose while
        # that of the other fell, and the XMCD tilted without a word.
        rng = np.random.default_rng(3)
        steps = settings_for(*pair()).steps
        silent = 0
        for _run in range(60):
            w1, w2 = (y - 5.0 + rng.normal(0.0, 0.01, FE.size) for y in pair())
            w1, w2 = (y - y[(FE >= 690.0) & (FE <= 700.0)].mean() + rng.normal(0.0, 0.002) for y in (w1, w2))
            settings = sr.SumRuleSettings(steps=steps, holes=3.39, line=self.REGION)
            try:
                result = sr.analyse(FE, w1, w2, settings)
            except ValueError as exc:
                self.assertIn("too different for one line", str(exc))
                continue
            said = " ".join(sr.remarks(FE, w1, w2, settings, result))
            silent += "too steep to go on" not in said
        self.assertEqual(silent, 0)

    def test_the_record(self) -> None:
        w1, w2 = pair()
        settings = settings_for(w1, w2)
        self.assertNotIn("pre_edge_line", sr.settings_record(settings))
        self.assertIsNone(sr.settings_from_record(sr.settings_record(settings)).line)  # an old record
        settings.line = self.REGION
        record = json.loads(json.dumps(sr.settings_record(settings)))
        self.assertEqual(record["pre_edge_line"], [690.0, 700.0])
        self.assertEqual(sr.settings_from_record(record).line, self.REGION)

    def test_the_maps_equal_the_window(self) -> None:
        rng = np.random.default_rng(4)
        w1, w2 = (y * fall() for y in pair())
        stacks = [y[:, None, None] + rng.normal(0.0, 0.01, (FE.size, 3, 4)) for y in (w1, w2)]
        stacks[0][5, 1, 1] = np.nan  # in the region
        for changes in ({}, {"swap": True}, {"match": False}):
            settings = settings_for(w1, w2, line=self.REGION, **changes)
            split = sr.analyse(FE, w1, w2, settings).split
            settings.split = split
            for energies2 in (None, FE + 0.1):
                maps = mm.pixel_moments(FE, *stacks, settings, split=split, x2=energies2, leave_out=0.0)
                self.assertTrue(np.isnan(maps.orbital[1, 1]))
                for row, column in ((0, 0), (2, 3)):
                    xs, first, second = sr.common_grid(
                        FE, stacks[0][:, row, column], FE if energies2 is None else energies2, stacks[1][:, row, column]
                    )
                    expected = moments(first, second, settings, xs)
                    got = [maps.orbital[row, column], maps.spin[row, column]]
                    np.testing.assert_allclose(got, expected, rtol=1e-9)
            self.assertEqual(mm.maps_record(maps, settings, {})["settings"]["pre_edge_line"], [690.0, 700.0])


class SumRulesWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        app_settings().remove("sum_rules")
        self.window = SumRulesWindow()
        self.addCleanup(dispose, self.window)
        self.w1, self.w2 = (y * fall() for y in pair())
        self.window.set_spectra(FE, self.w1, self.w2, names=("Fe_plus", "Fe_minus"))

    def drag(self, *moves) -> None:
        """Drag the ends of the region: (end, energy), then let go."""
        region = self.window.line_region
        for end, energy in moves:
            region.lines[end].setValue(energy)
        region.sigRegionChangeFinished.emit(region)

    def region(self) -> tuple:
        return tuple(round(value, 6) for value in self.window.line_region.getRegion())

    def test_the_tick_and_its_numbers(self) -> None:
        window = self.window
        self.assertFalse(window.chk_line.isChecked())
        self.assertTrue(window.line_row.isHidden())
        before, rows = dict(window.result.moments), window.results_rows()
        window.chk_line.setChecked(True)
        window.refresh()
        low, high = window.settings.line
        self.assertEqual(low, 690.0)
        self.assertAlmostEqual(high, window.settings.steps.edges[0] - 8.0)
        self.assertFalse(window.line_row.isHidden())
        self.assertTrue(window.line_region.isVisible())
        self.assertIn("without the line: m<sub>orb</sub>", window.lbl_summary.text())
        self.assertEqual(window.without_line["spin"], before["spin"])
        self.assertNotEqual(window.result.moments["spin"], before["spin"])
        name, value, _error, unit = next(row for row in window.results_rows() if row[0].startswith("line"))
        self.assertEqual((name, value, unit), ("line subtracted, pre-edge region", f"690 – {high:.8g}", "eV"))
        self.assertEqual(window.record()["settings"]["pre_edge_line"], [low, high])
        window.chk_line.setChecked(False)
        window.refresh()
        self.assertEqual(window.result.moments, before)
        self.assertEqual(window.results_rows(), rows)
        self.assertFalse(window.line_region.isVisible())

    def test_a_drag_is_one_step_of_undo(self) -> None:
        window = self.window
        window.set_line(True)
        found, steps = window.settings.line, len(window._undo)
        self.drag((1, 699.0), (1, 700.0), (1, 701.0), (0, 692.0))
        self.assertEqual(window.settings.line, (692.0, 701.0))
        self.assertEqual(len(window._undo), steps + 1)
        window.undo()
        self.assertEqual(window.settings.line, found)
        self.assertEqual(self.region(), tuple(round(value, 6) for value in found))
        window.undo()
        self.assertIsNone(window.settings.line)
        self.assertFalse(window.chk_line.isChecked())
        window.redo()
        window.redo()
        self.assertEqual(window.settings.line, (692.0, 701.0))
        # Off and on again: the region it had.
        window.set_line(False)
        window.set_line(True)
        self.assertEqual(window.settings.line, (692.0, 701.0))

    def test_the_region_stays_before_the_edge(self) -> None:
        window = self.window
        window.set_line(True)
        self.drag((0, 670.0), (1, 712.0))
        low, high = window.settings.line
        self.assertEqual(low, 690.0)
        self.assertLess(high, window.settings.steps.edges[0])
        self.assertEqual(self.region(), (690.0, round(high, 6)))
        window.spin_line_high.setValue(700.0)
        self.assertEqual(window.settings.line, (690.0, 700.0))
        # And the first edge stays behind it.
        window.set_point(0, 691.0)
        window.set_point(1, 695.0)
        window.refresh()
        self.assertGreater(window.settings.steps.edges[0], 700.0)
        self.assertIsNotNone(window.result)

    def test_other_spectra(self) -> None:
        window = self.window
        window.set_line((690.0, 701.0))
        window.refresh()
        spin = window.result.moments["spin"]
        window.set_spectra(FE / 1000.0, self.w1, self.w2, x_label="Photon energy (keV)")
        np.testing.assert_allclose(window.settings.line, (0.690, 0.701))
        self.assertAlmostEqual(window.result.moments["spin"], spin, places=6)
        # A scan that begins behind the region, with the points still inside.
        window.set_spectra(FE, self.w1, self.w2)
        window.set_line((690.0, 695.0))
        window.set_point(0, 699.0)
        later = FE >= 697.0
        window.set_spectra(FE[later], self.w1[later], self.w2[later])
        self.assertIsNotNone(window.result, window.error)
        self.assertEqual(window.settings.line[0], 697.0)
        # Another edge: found again with the points.
        energies = np.arange(620.0, 665.0, 0.2)
        window.set_spectra(energies, *pair(energies, (638.9, 650.0)))
        self.assertIsNotNone(window.result, window.error)
        self.assertEqual(window.settings.line[0], 620.0)
        self.assertLess(window.settings.line[1], window.settings.steps.edges[0])
        window.clear_spectra("none")
        self.assertFalse(window.chk_line.isEnabled())
        self.assertFalse(window.line_region.isVisible())

    def test_a_short_scan_is_said_in_the_window_and_the_set(self) -> None:
        window = self.window
        late = FE >= 700.0
        x, w1, w2 = FE[late], self.w1[late], self.w2[late]
        window.set_spectra(x, w1, w2)
        window.set_line(True)
        window.refresh()
        self.assertIn("too short for a line, which needs 12 eV", window.lbl_remarks.text())
        window.set_sets([SpectrumSet("areas:i", "i · 2 areas", ("a", "b"), ("A", "B"), "areas", "i")])
        window.set_bar.choose("areas:i")
        window.member_spectra = lambda _area: {"curves": ((x, w1), (x, w2)), "pixels": 9}
        self.addCleanup(window.close_set_results)
        self.assertEqual(window.run_set(), 2)
        _header, rows = window.set_results()
        self.assertIn("too short for a line", rows[0][1][-1])


class MatchOnceTests(unittest.TestCase):
    """Moment maps with w2 matched to w1 once, for the whole image."""

    X = np.arange(690.0, 745.01, 0.5)
    SIZE = 64

    def setUp(self) -> None:
        rows, columns = np.mgrid[0 : self.SIZE, 0 : self.SIZE] / self.SIZE - 0.5
        self.across = columns
        self.domains = np.where((np.floor(4 * rows) + np.floor(4 * columns)) % 2 == 0, 1.0, -1.0)
        w1, w2 = pair(self.X)
        self.mean, self.half = 0.5 * (w1 + w2), 0.5 * (w1 - w2)
        self.settings = settings_for(w1, w2, self.X)
        self.split = sr.analyse(self.X, w1, w2, self.settings).split

    def stacks(self, *, uneven: float = 0.0, domains: bool = True, counts: float | None = 80.0, seed: int = 1):
        rng = np.random.default_rng(seed)
        sign = self.domains if domains else np.ones_like(self.domains)
        made = []
        for side in (1.0, -1.0):
            y = self.mean[:, None, None] + side * self.half[:, None, None] * sign
            if side < 0:
                y = 0.97 * y * (1.0 + 2.0 * uneven * self.across)
            made.append(y if counts is None else rng.poisson(counts * y).astype(np.float32))
        return made

    def maps(self, stacks, settings=None, **changes) -> mm.MomentMaps:
        return mm.pixel_moments(self.X, *stacks, settings or self.settings, split=self.split, **changes)

    def test_a_gain_and_an_offset_are_found(self) -> None:
        first, _second = self.stacks(domains=False, counts=None)
        w1, w2 = self.mean + self.half, self.mean - self.half
        second = (0.8 * w2 + 0.3)[:, None, None] * np.ones_like(first)
        second[40, 5, 6] = np.nan  # its level at the post-edge point is known: it still counts
        first[:, 7, 8] = np.nan
        for swap in (False, True):
            settings = replace(self.settings, swap=swap)
            maps = self.maps([first, second], settings, match_once=True)
            scale, offset = (0.8, 0.3) if swap else (1.25, -0.375)
            self.assertAlmostEqual(maps.matched[0], scale, places=2)
            self.assertAlmostEqual(maps.matched[1], offset, places=1)
            np.testing.assert_allclose(maps.orbital[0, 0], moments(w1, w2, settings, self.X)[0], rtol=0.05)
            self.assertTrue(np.isnan(maps.orbital[7, 8]))
            record = mm.maps_record(maps, settings, {})
            # Swapped, w1 is scaled to w2: its numbers were given as those of w2.
            name, other = ("w1", "w2") if swap else ("w2", "w1")
            self.assertEqual(record[f"{name}_matched"], "once, for the whole image")
            self.assertEqual((record[f"{name}_scale"], record[f"{name}_offset"]), maps.matched)
            self.assertNotIn(f"{other}_scale", record)
            json.dumps(record, allow_nan=False)

    def test_one_pixel_is_matched_as_in_the_window(self) -> None:
        first, second = self.stacks(domains=False, counts=None)
        once, each = (self.maps([first, second], match_once=on) for on in (True, False))
        np.testing.assert_allclose(once.orbital, each.orbital, rtol=1e-9)
        np.testing.assert_allclose(once.spin, each.spin, rtol=1e-9)
        self.assertIsNone(each.matched)
        self.assertNotIn("w2_matched", mm.maps_record(each, self.settings, {}))
        off = replace(self.settings, match=False)
        unmatched = [self.maps([first, second], off, match_once=on).orbital for on in (True, False)]
        np.testing.assert_array_equal(*unmatched)

    def test_less_noise_when_the_light_is_even(self) -> None:
        stacks = self.stacks(domains=False)
        once, each = (self.maps(stacks, match_once=on, binning=2) for on in (True, False))
        self.assertLess(np.nanstd(once.orbital), 0.5 * np.nanstd(each.orbital))
        self.assertLess(np.nanstd(once.spin), 0.6 * np.nanstd(each.spin))

    def test_light_that_is_not_even_is_told(self) -> None:
        for binning in (1, 2, 4):
            for seed in range(4):
                even = self.maps(self.stacks(seed=seed), match_once=True, binning=binning)
                self.assertEqual(even.uneven_light, 0.0)
                self.assertNotIn("m_orb_change_by_uneven_light", mm.maps_record(even, self.settings, {}))
            uneven = self.maps(self.stacks(uneven=0.02), match_once=True, binning=binning)
            self.assertGreater(uneven.uneven_light, 0.1)
            left, right = (uneven.orbital[:, half] for half in (slice(None, 8), slice(-8, None)))
            true = np.nanstd(np.r_[np.nanmean(left), np.nanmean(right)])
            self.assertLess(0.3 * true, uneven.uneven_light)
            self.assertLess(uneven.uneven_light, 1.5 * true)
        self.assertEqual(self.maps(self.stacks(uneven=0.02)).uneven_light, 0.0)

    def test_a_small_difference_of_the_light_is_told(self) -> None:
        # 0.3 % from left to right changes m_orb by more than its size: that is
        # no trifle, small as it is against m_spin.
        for seed in range(4):
            maps = self.maps(self.stacks(uneven=0.0015, counts=6000.0, seed=seed), match_once=True, binning=4)
            change = np.nanmean(maps.orbital[:, -4:]) - np.nanmean(maps.orbital[:, :4])
            self.assertGreater(change, sr.analyse(
                self.X, self.mean + self.half, self.mean - self.half, self.settings
            ).moments["orbital"])
            # (Its standard deviation; the two ends are 3/4 of the width apart.)
            self.assertAlmostEqual(maps.uneven_light, np.sqrt(1.0 / 12.0) * change / 0.75, delta=0.01)
            even = self.maps(self.stacks(counts=6000.0, seed=seed), match_once=True, binning=4)
            self.assertEqual(even.uneven_light, 0.0)

    def test_the_size_told_is_the_change_of_m_orb(self) -> None:
        # Worked out from the two levels alone it was less than half with the
        # line, which takes the pre-edge off: the white lines count.
        for line in (None, (690.0, 700.0)):
            settings = replace(self.settings, line=line)
            clean = self.mean[:, None, None] * np.ones((1, self.SIZE, self.SIZE))
            true = np.std(self.maps([clean, clean * (1.0 + 0.04 * self.across)], settings, match_once=True).orbital)
            maps = self.maps(self.stacks(uneven=0.02, counts=6000.0), settings, match_once=True, binning=2)
            self.assertAlmostEqual(maps.uneven_light / true, 1.0, delta=0.12, msg=str(line))

    def test_noise_that_neighbours_share_is_no_uneven_light(self) -> None:
        # Each electron makes a spot of two or three camera pixels; and
        # smoothed images: what pixels two apart shared was taken for light.
        for width in (0.85, 1.5):
            for uneven, said in ((0.0, False), (0.02, True)):
                for binning in (1, 2):
                    stacks = [
                        gaussian_filter(stack, (0.0, width, width))
                        for stack in self.stacks(uneven=uneven, seed=3)
                    ]
                    maps = self.maps(stacks, match_once=True, binning=binning)
                    self.assertEqual(maps.uneven_light > 0.0, said, (width, uneven, binning, maps.uneven))

    def test_dead_pixels_stay_empty(self) -> None:
        # Without Leave out: rounding gave a pixel that never changes an edge
        # step, and moments of 1e17.
        first, second = (stack.astype(np.float64) for stack in self.stacks(counts=None))
        rng = np.random.default_rng(1)
        dead = [tuple(place) for place in rng.integers(1, self.SIZE, (60, 2))]
        for place in dead:
            first[(slice(None), *place)] = rng.choice([0.0, 65535.0, rng.uniform(1.0, 9.0)])
            second[(slice(None), *place)] = rng.choice([0.0, 65535.0, rng.uniform(1.0, 9.0)])
        clean = self.maps([first, second], leave_out=0.0, match_once=True).matched
        for settings, once in ((self.settings, True), (replace(self.settings, line=(690.0, 700.0)), False)):
            maps = self.maps([first, second], settings, leave_out=0.0, match_once=once)
            for place in dead:
                self.assertTrue(np.isnan(maps.orbital[place]) and np.isnan(maps.jump[place]))
            self.assertLess(np.nanmax(np.abs(maps.orbital)), 1.0)
            self.assertEqual(np.count_nonzero(maps.kept), self.SIZE**2 - len(set(dead)))
        without = self.maps(self.stacks(counts=None), match_once=True).matched
        np.testing.assert_allclose(clean, without, atol=0.02)

    def test_the_line_goes_first(self) -> None:
        # Light that is not even over the image is in the height of each line.
        settings = replace(self.settings, line=(690.0, 700.0))
        maps = self.maps(self.stacks(uneven=0.02), settings, match_once=True, binning=4)
        plain = self.maps(self.stacks(uneven=0.02), match_once=True, binning=4)
        tilt = [
            abs(np.nanmean(m.orbital[:, :4]) - np.nanmean(m.orbital[:, -4:])) for m in (maps, plain)
        ]
        self.assertLess(tilt[0], 0.4 * tilt[1])

    def test_it_can_be_stopped(self) -> None:
        with self.assertRaises(InterruptedError):
            self.maps(self.stacks(), match_once=True, cancelled=lambda: True)

    def test_no_edge_step_in_w2(self) -> None:
        first, _second = self.stacks()
        with self.assertRaisesRegex(ValueError, "no edge step"):
            self.maps([first, np.ones_like(first)], match_once=True)


class MomentMapsDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def dialog(self, **changes) -> MomentMapsDialog:
        dialog = MomentMapsDialog(("a", "b"), (512, 512), "L₃ | L₂ split (716 eV)", folder="maps", **changes)
        self.addCleanup(dispose, dialog)
        return dialog

    def test_it_always_starts_in_each_pixel(self) -> None:
        dialog = self.dialog()
        dialog.cmb_each_pixel.setCurrentIndex(1)  # integrated by itself
        self.assertFalse(dialog.options().match_once)
        dialog.cmb_match.setCurrentIndex(1)
        self.assertTrue(dialog.options().match_once)
        dialog._accept()
        self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
        dialog = self.dialog()  # the next two stacks are others
        dialog.cmb_each_pixel.setCurrentIndex(1)
        self.assertFalse(dialog.options().match_once)

    def test_not_matched_in_the_window(self) -> None:
        dialog = self.dialog(match=False)
        self.assertFalse(dialog.cmb_match.isEnabled())
        self.assertEqual(dialog.cmb_match.currentText(), "off in the window")
        self.assertFalse(dialog.options().match_once)

    def test_the_smallest_size_holds_every_row(self) -> None:
        dialog = self.dialog()
        dialog.show()
        for way in (0, 1):
            dialog.cmb_each_pixel.setCurrentIndex(way)
            self.app.processEvents()
            dialog.resize(dialog.minimumSizeHint())
            self.app.processEvents()
            for box in dialog.map_boxes.values():
                self.assertGreaterEqual(box.height(), box.minimumSizeHint().height())


class MomentMapsAppTests(MainWindowTestCase):
    CLEAR_SETTINGS = ("sum_rules", "moment_maps")
    open_rules = test_moment_maps_ui.AppTests.open_rules
    make_maps = test_moment_maps_ui.AppTests.make_maps

    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True
        self.plus, self.minus = (
            self.window.add_stack_to_experiment(test_moment_maps_ui.fe_stack(sign, name))
            for sign, name in ((1.0, "Fe_plus"), (-1.0, "Fe_minus"))
        )
        self.app.processEvents()

    def tearDown(self) -> None:
        if self.window.sum_rules_window is not None:
            self.window.sum_rules_window.close()
        super().tearDown()

    def test_once_with_the_line_from_the_window(self) -> None:
        rules = self.open_rules()
        rules.set_line((698.0, 702.0))
        rules.refresh()
        settings, split = rules.settings.copy(), rules.result.split
        options = MomentMapOptions(1, 0.2, ("orbital",), "maps", True)
        (folder,) = self.make_maps(rules, options)
        (item,) = self.window.experiment.items(folder.folder_id)
        stacks = [self.window.experiment.get(name).stack for name in (self.plus, self.minus)]
        expected = mm.pixel_moments(
            test_moment_maps_ui.ENERGIES, *(stack.data for stack in stacks), settings,
            split=split, leave_out=0.2, match_once=True,
        )
        np.testing.assert_allclose(item.stack.data[0], expected.orbital, rtol=1e-12, equal_nan=True)
        record = item.stack.data_array.attrs[test_moment_maps_ui.IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual(record["w2_matched"], "once, for the whole image")
        self.assertEqual(record["settings"]["pre_edge_line"], [698.0, 702.0])

    def test_a_region_typed_last_that_holds_too_little(self) -> None:
        # Typed without Return, the box gives its number when the dialog opens:
        # "Make maps" ended in an exception, without a word.
        rules = self.open_rules()
        rules.set_line((698.0, 702.0))
        rules.refresh()

        def typed(_dialog):
            rules.set_line((698.0, 698.1))
            return QDialog.DialogCode.Accepted

        with patch.object(MomentMapsDialog, "exec", typed), patch.object(QMessageBox, "warning") as said:
            rules.btn_maps.click()
        said.assert_called_once()
        self.assertIn("a line needs at least three", said.call_args.args[2])
        self.assertEqual(self.window.experiment.folders("root"), [])

    def test_uneven_light_is_in_the_message(self) -> None:
        rules = self.open_rules()
        options = MomentMapOptions(1, 0.2, ("orbital",), "maps", True)
        with patch.object(mm.MomentMaps, "uneven_light", 0.123):
            self.make_maps(rules, options)
            self.app.processEvents()
        text = self.window.statusBar().currentMessage()
        self.assertIn("that alone changes m_orb by about ± 0.12, so match w2 in each pixel", text)


if __name__ == "__main__":
    unittest.main()
