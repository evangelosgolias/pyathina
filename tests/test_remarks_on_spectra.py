"""What athina says of its own numbers on noisy or uneven spectra: sum
rules on a falling background, edge steps that are none, backgrounds that
hang on noise, errors that are too small, one hot pixel."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtWidgets import QApplication, QDialog

from pyathina import band_sharpen as bs
from pyathina import fit_maps as fm
from pyathina import moment_maps as mm
from pyathina import peak_fit as pf
from pyathina import sum_rules as sr
from pyathina import xas_edges as xe
from pyathina.band_sharpen_dialog import SharpenDialog
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY
from pyathina.models import ImageStack
from pyathina.peak_fit_window import PeakFitWindow
from pyathina.profile_operations import smooth_profile
from pyathina.sum_rules_window import SumRulesWindow
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose

E = np.round(np.arange(695.0, 740.0001, 0.2), 4)
STEPS = xe.EdgeSteps(pre=698.0, edges=(706.2, 719.3), post=737.0, width=1.0, average=1.0)


def fe_pair(fall: float = 0.0, *, noise: float = 0.0, seed: int = 0):
    """μ+ and μ− on five edge steps of background that falls by ``fall``
    edge steps over the scan."""
    background = 5.0 - fall * (E - E[0]) / (E[-1] - E[0]) + xe.step_sum(E, STEPS)
    first, second = pf.gaussian(E, 707.0, 5.0, 1.8), pf.gaussian(E, 720.1, 2.2, 2.4)
    dichroism = -0.3 * first + 0.45 * second
    rng = np.random.default_rng(seed)
    pair = [background + first + second + side * dichroism / 2.0 for side in (1.0, -1.0)]
    return tuple(y + rng.normal(0.0, noise, E.size) for y in pair)


def fe_settings(**changes) -> sr.SumRuleSettings:
    return sr.SumRuleSettings(steps=STEPS.copy(), element="Fe", holes=3.39, **changes)


def said(w1, w2, **changes) -> str:
    settings = fe_settings(**changes)
    return " ".join(sr.remarks(E, w1, w2, settings, sr.analyse(E, w1, w2, settings)))


def smoothed(y, passes: int = 1) -> np.ndarray:
    return smooth_profile(np.arange(y.size) * 1.0, y, algorithm="binomial", passes=passes)[0]


class SumRuleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_white_lines_against_the_edge_step(self) -> None:
        w1, w2 = fe_pair(fall=1.5, noise=0.005)
        self.assertIn("r is negative", said(w1, w2))
        w1, w2 = fe_pair(noise=0.005)
        self.assertEqual(said(w1, w2), "")
        # Transmitted light: the step is negative, the lines are dips, r is
        # positive and the moments are right.
        light = [1000.0 * np.exp(-0.02 * y) for y in fe_pair()]
        result = sr.analyse(E, *light, fe_settings())
        self.assertLess(result.jump, 0.0)
        self.assertEqual(said(*light), "")

    def test_an_edge_step_lost_in_the_noise(self) -> None:
        w1, w2 = fe_pair(fall=1.1, noise=0.05)
        self.assertIn("hardly more than its noise", said(w1, w2, match=False))
        self.assertNotIn("their ±", said(w1, w2, match=False))  # (the ± hold that noise)

    def test_smoothed_spectra(self) -> None:
        raw = [fe_pair(noise=0.01, seed=seed) for seed in range(40)]
        self.assertEqual([sr.looks_smoothed(w1) for w1, _w2 in raw], [False] * 40)
        self.assertGreaterEqual(sum(sr.looks_smoothed(smoothed(w1)) for w1, _w2 in raw), 34)
        self.assertTrue(all(sr.looks_smoothed(smoothed(w1, 3)) for w1, _w2 in raw))
        finer = np.interp(np.linspace(E[0], E[-1], 2 * E.size - 1), E, raw[0][0])
        self.assertTrue(sr.looks_smoothed(finer))
        self.assertFalse(sr.looks_smoothed(fe_pair()[0]))  # no noise at all
        # A short scan with coarse steps and little noise: the lines alone are
        # no smoothing (said for one raw spectrum in five).
        x = np.arange(568.0, 594.0, 0.4)
        lines = pf.voigt(x, 574.1, 3.0, 2.0, 0.5) + pf.voigt(x, 583.8, 1.4, 2.4, 0.5)
        clean = 0.2 + pf.step_arctan(x, 573.3, 0.67, 1.0) + pf.step_arctan(x, 583.0, 0.33, 1.0) + lines
        self.assertFalse(sr.looks_smoothed(clean))
        noise = [np.random.default_rng(seed).normal(0.0, 0.001, x.size) for seed in range(60)]
        self.assertLessEqual(sum(sr.looks_smoothed(clean * (1.0 + e)) for e in noise), 3)
        self.assertIn("± are too small", said(smoothed(raw[0][0], 3), smoothed(raw[0][1], 3)))

    def test_the_window_says_it_and_keeps_it(self) -> None:
        window = SumRulesWindow()
        self.addCleanup(dispose, window)
        window.set_sources([("a", "p"), ("b", "m")], "a", "b", [("image", "Whole image")], "image")
        window.set_spectra(E, *fe_pair(noise=0.005), names=("p", "m"))
        window.settings = fe_settings()
        window.refresh()
        self.assertTrue(window.lbl_remarks.isHidden())
        self.assertIn("point-to-point noise only", window.lbl_summary.text())
        self.assertIn("slow changes of the light", window.tile_spin.value.toolTip())
        self.assertNotIn("remarks", window.record())
        window.set_spectra(E, *fe_pair(fall=1.5, noise=0.005), names=("p", "m"))
        window.settings = fe_settings()
        width = window.minimumSizeHint().width()
        window.refresh()
        self.assertFalse(window.lbl_remarks.isHidden())
        self.assertIn("r is negative", window.lbl_remarks.text())
        self.assertLessEqual(window.minimumSizeHint().width(), width)
        self.assertIn("r is negative", window.record()["remarks"][0])
        self.assertTrue(any(row[0] == "remark" for row in window.results_rows()))
        window.clear_spectra("none")
        self.assertTrue(window.lbl_remarks.isHidden())

    def test_the_noise_of_a_w2_at_energies_of_its_own(self) -> None:
        # The program put w2 on the energies of w1 and took the noise from
        # there: 0.0003 for 0.004, the ± a third of what repeats scatter by,
        # and w2 half a step beside was called smoothed (2026-12-26).
        window = SumRulesWindow()
        self.addCleanup(dispose, window)
        clean1, clean2 = fe_pair()
        for label, energies in (("half a step", E - 0.1), ("coarse", np.arange(694.9, 740.5, 0.5))):
            with self.subTest(label):
                measured2 = np.interp(energies, E, clean2)
                rng = np.random.default_rng(4)
                found, told, noise, remarks = [], [], [], set()
                for index in range(40):
                    w1 = clean1 + rng.normal(0.0, 0.005, E.size)
                    w2 = measured2 + rng.normal(0.0, 0.005, energies.size)
                    window.set_spectra(E, w1, w2, w2_x=energies)
                    if index == 0:
                        window.settings = fe_settings()
                        window.refresh()
                    found.append([window.result.moments[name] for name in ("orbital", "spin")])
                    told.append([window.uncertainty[name] for name in ("orbital", "spin")])
                    noise.append(window.record()["noise_uncertainty"]["noise_sigma_w1_w2"][1])
                    remarks.update(window.remarks)
                self.assertTrue(0.004 < np.median(noise) < 0.009, np.median(noise))
                ratio = np.median(told, axis=0) / np.std(found, axis=0, ddof=1)
                self.assertTrue(np.all((ratio > 0.7) & (ratio < 1.9)), ratio)
                self.assertEqual(remarks, set())
        # At the energies of w1 nothing is interpolated, also with a point missing.
        w2 = clean2.copy()
        w2[30] = np.nan
        self.assertIsNone(sr.as_measured(sr.common_grid(E, clean1, E, w2)[0], E, w2))
        self.assertIsNone(sr.as_measured(E[20:], E[::-1], clean2[::-1]))

    def test_the_edge_step_against_the_noise_of_such_a_w2(self) -> None:
        # What each energy of w2 counts in a level of the interpolated curve.
        rng = np.random.default_rng(2)
        energies = np.sort(rng.uniform(694.0, 741.0, 60))
        values, weights = rng.normal(size=60), rng.normal(size=E.size)
        own = sr._weights_as_measured(weights, E, energies)
        self.assertAlmostEqual(float(own @ values), float(weights @ np.interp(E, energies, values)), places=10)
        w1, w2 = fe_pair(noise=0.005)
        for changes in ({"match": False}, {"swap": True}, {"swap": True, "line": (695.0, 701.0)}, {"line": (695.0, 701.0)}):
            settings = fe_settings(**changes)
            result = sr.analyse(E, w1, w2, settings)
            result.jump = 1e-9  # so that the noise of the step is said
            texts = [sr.remarks(E, w1, w2, settings, result, w2_measured=own_w2) for own_w2 in (None, (E, w2))]
            self.assertIn("hardly more than its noise", " ".join(texts[0]))
            self.assertEqual(*texts)

    def test_moment_maps_count_the_pixels(self) -> None:
        maps = {}
        for fall in (0.0, 1.5):
            w1, w2 = (y[:, None, None] * np.ones((1, 3, 4)) for y in fe_pair(fall))
            maps[fall] = mm.pixel_moments(E, w1, w2, fe_settings(), split=714.0)
        self.assertEqual(maps[0.0].against_the_step, 0)
        self.assertNotIn("pixels_with_negative_r", mm.maps_record(maps[0.0], fe_settings(), {}))
        self.assertEqual(maps[1.5].against_the_step, 12)
        self.assertEqual(mm.maps_record(maps[1.5], fe_settings(), {})["pixels_with_negative_r"], 12)


class NormalizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    @staticmethod
    def edge(x, *lines, fall: float = 0.0) -> np.ndarray:
        """Edge steps of height 1 in all, 0.8 eV before their white lines."""
        y = 5.0 - fall * (x - x[0]) / (x[-1] - x[0])
        for share, (at, height) in zip((2 / 3, 1 / 3) if len(lines) > 1 else (1.0,), lines):
            y = y + pf.step_arctan(x, at - 0.8, share, 1.0) + pf.voigt(x, at, height, 1.2, 0.6)
        return y

    def test_the_pre_edge_region_stays_before_the_edge(self) -> None:
        def step(x, y) -> float:
            regions = pf.default_normalization_regions(x, y)
            return pf.normalize_xas(x, y, **regions)[1]["edge_step"]

        for low, high, lines, before in (
            (635.0, 660.0, ((639.8, 4.0), (650.5, 1.6)), 0.39),
            (525.0, 560.0, ((531.0, 2.0),), 0.28),
            (703.0, 730.0, ((707.0, 5.0), (720.1, 2.0)), -18.5),
        ):
            with self.subTest(low=low):
                x = np.arange(low, high + 0.01, 0.2)
                y = self.edge(x, *lines)
                self.assertLess(pf.normalize_xas(x, y, **pf.default_normalization_regions(x))[1]["edge_step"],
                                before + 0.02)
                self.assertGreater(step(x, y), 0.6)
                self.assertLess(step(x, y), 1.0)
                # The same region in keV.
                keV = pf.default_normalization_regions(x / 1000.0, y, ev_per_unit=1000.0)["pre"][1]
                self.assertAlmostEqual(1000.0 * keV, pf.default_normalization_regions(x, y)["pre"][1], places=6)
        # A scan that starts well before its edge keeps the first 15 %, also
        # with a bad point in there, or a start that still settles.
        x = np.arange(695.0, 740.01, 0.2)
        y = self.edge(x, (707.0, 5.0), (720.1, 2.0))
        spoiled = y.copy()
        spoiled[20] = 60.0
        spoiled[:3] = 0.0
        for values in (y, spoiled):
            self.assertEqual(
                pf.default_normalization_regions(x, values), pf.default_normalization_regions(x)
            )

    def test_a_spectrum_upside_down(self) -> None:
        x = np.arange(635.0, 660.01, 0.2)
        steps = xe.EdgeSteps(pre=636.0, edges=(639.0, 649.7), post=659.0, average=0.6)
        lines = ((639.8, 4.0), (650.5, 1.6))
        good, details = xe.normalize_by_points(x, self.edge(x, *lines), steps)
        self.assertGreater(good.max(), 3.0)
        self.assertNotIn("remarks", details)
        turned, details = xe.normalize_by_points(x, self.edge(x, *lines, fall=3.0), steps)
        self.assertLess(turned.min(), -1.0)
        self.assertIn("Upside down", details["remarks"][0])
        # Transmitted light has a negative step too, and comes out right.
        light, details = xe.normalize_by_points(x, 1000.0 * np.exp(-0.05 * self.edge(x, *lines)), steps)
        self.assertLess(details["edge_step"], 0.0)
        self.assertGreater(light.max(), 3.0)
        self.assertNotIn("remarks", details)

    def test_a_pre_edge_line_that_is_too_steep(self) -> None:
        # The region of this short scan holds only the foot of the edge: the
        # step is about right and the lines point up, but the end is below 0.
        x = np.arange(702.0, 745.0, 0.2)
        normalized, details = pf.normalize_xas(
            x, self.edge(x, (707.0, 5.0), (720.1, 2.0)), pre=(702.0, 705.0), post=(735.0, 745.0)
        )
        self.assertGreater(details["edge_step"], 0.0)
        self.assertGreater(normalized.max(), 2.0)
        self.assertLess(normalized[-1], 0.0)
        self.assertIn("ends below 0", details["remarks"][0])
        self.assertNotIn("Upside down", " ".join(details["remarks"]))
        # Between two points no such line was drawn: not a word of it.
        flat = xe.EdgeSteps(pre=703.0, edges=(706.2, 719.3), post=743.0, average=0.3)
        for seed in range(20):
            y = 5.0 + 0.002 * (x > 710.0) + np.random.default_rng(seed).normal(0.0, 0.2, x.size)
            self.assertNotIn("pre-edge region", str(xe.normalize_by_points(x, y, flat)[1].get("remarks")))

    def test_the_edge_step_has_an_error(self) -> None:
        x = np.arange(635.0, 660.01, 0.2)
        y = self.edge(x, (639.8, 4.0), (650.5, 1.6))
        regions = pf.default_normalization_regions(x, y)
        steps, errors, noisy = [], [], []
        for seed in range(60):
            rng = np.random.default_rng(seed)
            details = pf.normalize_xas(x, y + rng.normal(0.0, 0.01, x.size), **regions, e0=639.0)[1]
            steps.append(details["edge_step"])
            errors.append(details["edge_step_error"])
            noisy.append(pf.normalize_xas(x, y + rng.normal(0.0, 0.3, x.size), **regions, e0=639.0)[1])
        self.assertLess(abs(np.mean(errors) / np.std(steps) - 1.0), 0.35)
        self.assertGreater(sum("remarks" in details for details in noisy), 50)

    def test_the_window_says_it(self) -> None:
        x = np.arange(635.0, 660.01, 0.2)
        y = self.edge(x, (639.8, 4.0), (650.5, 1.6), fall=3.0)
        window = PeakFitWindow(x, y, source_name="Mn", x_label="Photon energy (eV)")
        self.addCleanup(dispose, window)
        self.assertLess(window._norm_regions["pre"][1], 638.0)
        window.set_normalized(True)
        self.assertIn("Upside down", window.lbl_norm.text())
        self.assertEqual(window.lbl_norm.property("pyathina_role"), "warning")
        window.set_normalized(False)
        self.assertNotIn("Upside down", window.lbl_norm.text())
        self.assertEqual(window.lbl_norm.property("pyathina_role"), "hint")


def line_model(background: str, offset: float, height: float) -> pf.FitModel:
    model = pf.FitModel(background=background, binding_energy=True, fit_range=(277.9, 294.0))
    model.offset.value = offset
    line = pf.Component(name="C 1s", shape="gaussian")
    line.position.value, line.height.value, line.fwhm_g.value = 285.0, height, 1.3
    model.components.append(line)
    return model


class FitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    X = np.arange(278.0, 293.95, 0.1)

    def counts(self, height: float, level: float, seed: int) -> np.ndarray:
        clean = level + 0.1 * height / (1 + np.exp(-(self.X - 285.0) / 0.5)) + pf.gaussian(self.X, 285.0, height, 1.3)
        return np.random.default_rng(seed).poisson(clean).astype(float)

    def fit(self, model: pf.FitModel, y) -> pf.FitResult:
        return pf.fit_model(model, self.X, y)

    def test_a_background_of_the_data_that_hangs_on_noise(self) -> None:
        said, stuck = [], 0
        for seed in range(12):
            result = self.fit(line_model("shirley_data", 0.0, 300.0), self.counts(300.0, 3000.0, seed))
            said.append(" ".join(result.remarks()))
            stuck += "did not converge" in said[-1]
        self.assertGreaterEqual(stuck, 3)
        self.assertTrue(all("did not converge" in text or "The areas are uncertain" in text for text in said))
        # A strong line: nothing to say of the background, and the same one.
        y = self.counts(20000.0, 3000.0, 1)
        result = self.fit(line_model("shirley_data", 0.0, 20000.0), y)
        self.assertNotIn("Shirley", " ".join(result.remarks()))
        np.testing.assert_array_equal(result.data_background, pf.data_background(result.model, self.X, y))

    def test_the_uncertainty_of_the_areas_is_that_of_the_fit(self) -> None:
        # It was that of the area over the whole range, several times too large.
        for background in ("shirley_data", "tougaard_data"):
            with self.subTest(background=background):
                results = [
                    self.fit(line_model(background, 0.0, 3000.0), self.counts(3000.0, 3000.0, seed))
                    for seed in range(40)
                ]
                areas = np.array([pf.component_table(result.model)[0]["area"] for result in results])
                said = np.median([result.background_details["area_uncertainty"] for result in results])
                self.assertLess(said, 1.3 * np.std(areas) / np.mean(areas))
                self.assertGreater(said, 0.4 * np.std(areas) / np.mean(areas))
                self.assertNotIn("The areas are uncertain", " ".join(sum((r.remarks() for r in results), [])))

    def test_the_uncertainty_of_the_areas_with_a_real_step(self) -> None:
        # The ends moved the finished background only in proportion: with a
        # step of 0.6 of the line Shirley told a third of what they do to the
        # areas (the remark stayed away), Tougaard three times too much.
        x = np.r_[np.arange(0.0, 6.0, 0.1), np.arange(6.0, 15.05, 0.125)]
        line = pf.voigt(x, 9.0, 1.0, 1.4, 0.3)
        whole = np.cumsum(line * np.gradient(x))
        for background, step in (("shirley_data", 0.6), ("tougaard_data", 0.3)):
            for binding in (True, False):
                with self.subTest(background=background, binding=binding):
                    level = 0.5 + step * whole / whole[-1]
                    clean = 400.0 * (line + level)
                    y = clean + np.random.default_rng(3).normal(0.0, 0.2, x.size) * np.sqrt(clean)
                    at = x if binding else 15.0 - x
                    model = pf.FitModel(
                        [pf.Component(
                            shape="voigt", position=pf.Parameter(9.0 if binding else 6.0),
                            height=pf.Parameter(400.0), fwhm_g=pf.Parameter(1.4), fwhm_l=pf.Parameter(0.3, True),
                        )],
                        background=background, binding_energy=binding, end_points=3,
                    )
                    result = pf.fit_model(model, at, y)
                    end = result.background_details["end_error"]
                    changes = []
                    for part in (slice(None, 3), slice(-3, None)):
                        areas = []
                        for sign in (1.0, -1.0):
                            moved = y.copy()
                            moved[part] += sign * 0.5 * end
                            left = y - pf.data_background(model, at, moved)
                            alone = model.copy()
                            alone.background = "none"
                            areas.append(pf.component_table(pf.fit_model(alone, at, left).model)[0]["area"])
                        changes.append(areas[0] - areas[1])
                    right = np.hypot(*changes) / pf.component_table(result.model)[0]["area"]
                    said = result.background_details["area_uncertainty"]
                    self.assertLess(abs(said / right - 1.0), 0.15, (said, right))
                    # The order of the points changes nothing.
                    turned = pf.fit_model(model, at[::-1], y[::-1]).background_details["area_uncertainty"]
                    self.assertAlmostEqual(turned, said, delta=1e-4 * said)

    def test_even_noise_leaves_the_errors(self) -> None:
        # With one and the same noise everywhere there is little to add,
        # also with few points.
        x = np.arange(280.0, 290.1, 0.25)
        model = line_model("constant", 1000.0, 3000.0)
        model.components[0].position.value = 284.0
        model.components += line_model("constant", 1000.0, 1500.0).components
        model.components[1].position.value = 286.0
        model.fit_range = (280.0, 290.0)
        clean = pf.evaluate(model, x).total
        factors = []
        for seed in range(40):
            noise = np.random.default_rng(seed).normal(0.0, 40.0, x.size)
            for line in pf.fit_model(model, x, clean + noise).model.components:
                factors.append(line.position.error / (line.position.even_error or line.position.error))
        self.assertGreaterEqual(min(factors), 1.0)
        self.assertLess(np.median(factors), 1.4)

    def test_errors_that_are_too_small(self) -> None:
        # Smoothed data. The noise of counts, larger on a strong line, is in
        # the errors from 40 points on: only below is it said.
        uneven = few = alike = even = quiet = 0
        coarse = self.X[30:108:2]
        for seed in range(20):
            rng = np.random.default_rng(seed)
            model = line_model("constant", 200.0, 10000.0)
            clean = pf.evaluate(model, self.X).total
            counted = rng.poisson(clean).astype(float)
            uneven += "The scatter is larger on the lines" in " ".join(self.fit(model, counted).remarks())
            on_few = rng.poisson(pf.evaluate(model, coarse).total).astype(float)
            few += "some ± are too small" in " ".join(pf.fit_model(model, coarse, on_few).remarks())
            alike += "Neighbouring residuals" in " ".join(self.fit(model, smoothed(counted, 3)).remarks())
            even += bool(self.fit(model, clean + rng.normal(0.0, 100.0, clean.size)).remarks())
            weak = line_model("constant", 5000.0, 1500.0)
            quiet += bool(self.fit(weak, rng.poisson(pf.evaluate(weak, self.X).total).astype(float)).remarks())
        self.assertEqual((uneven, alike), (0, 20))
        self.assertLess(coarse.size, pf.UNEVEN_FROM)
        self.assertGreater(few, 3)
        self.assertLessEqual((even, quiet), (1, 1))
        self.assertEqual(self.fit(model, clean).remarks(), [])  # no noise

    def test_the_window_the_set_and_the_record_say_it(self) -> None:
        y = self.counts(300.0, 3000.0, 6)
        window = PeakFitWindow(self.X, y, source_name="C1s", x_label="Binding energy (eV)")
        self.addCleanup(dispose, window)
        window.set_background("shirley_data")
        window.add_component("gaussian")
        result = window.run_fit()
        self.assertIn("choose Shirley, which is fitted", window.lbl_stats.text())
        self.assertIn("choose Shirley, which is fitted", pf.fit_record(result, source="C1s")["remarks"][0])


class FitMapTests(unittest.TestCase):
    X = np.linspace(80.0, 91.0, 74)

    def model(self, background: str = "linear") -> pf.FitModel:
        model = pf.FitModel(background=background, binding_energy=True, fit_range=(80.0, 91.0))
        model.offset.value = 20.0
        for name, at, height in (("A", 84.0, 100.0), ("B", 86.5, 40.0)):
            line = pf.Component(name=name, shape="gaussian")
            line.position.value, line.height.value, line.fwhm_g.value = at, height, 1.0
            model.components.append(line)
        return model

    def test_a_position_at_the_end_of_its_window(self) -> None:
        model = self.model()
        moved = model.copy()
        moved.components[1].position.value += 0.8
        stack = np.stack([pf.evaluate(m, self.X).total for m in (model, moved, model)], axis=-1)[:, None, :]
        maps = fm.fit_maps(model, self.X, stack, fm.FitMapOptions(positions=True, leave_out=0.0))
        self.assertEqual((maps.failed, maps.at_end), (0, 1))
        np.testing.assert_array_equal(np.isnan(maps.maps["B position"][0]), [False, True, False])
        self.assertTrue(np.all(np.isfinite(maps.maps["B area"])))
        self.assertIn("in 1 a position reached the end of its ± 0.3 eV window (left empty)", maps.remarks()[0])

    def test_a_width_at_its_limit(self) -> None:
        # Only the widths are free: no position is left empty, so none is said to be.
        flat = np.full((self.X.size, 1, 2), 100.0)
        flat[:, 0, 1] = pf.evaluate(self.model(), self.X).total
        model = self.model("none")
        maps = fm.fit_maps(model, self.X, flat, fm.FitMapOptions(widths=True, leave_out=0.0))
        self.assertGreaterEqual(maps.at_end, 1)
        self.assertIn("a width reached its limit", maps.remarks()[-1])
        self.assertNotIn("position", " ".join(maps.remarks()))

    def test_backgrounds_that_hang_on_noise_are_counted(self) -> None:
        rng = np.random.default_rng(1)
        model = self.model("shirley_data")
        clean = 20.0 + pf.evaluate(model, self.X, None).total
        strong = rng.poisson(1000.0 * clean[:, None, None] * np.ones((1, 2, 3))) / 1000.0
        weak = rng.poisson(clean[:, None, None] * np.ones((1, 2, 3)) * 0.2 + 100.0).astype(float)
        self.assertEqual(fm.fit_maps(model, self.X, strong).remarks(), [])
        for options in (fm.FitMapOptions(), fm.FitMapOptions(widths=True)):  # together, and one by one
            maps = fm.fit_maps(model, self.X, weak, options)
            self.assertGreaterEqual(maps.unsure_background, 4)
            self.assertIn("hangs on noise", " ".join(maps.remarks()))
            self.assertTrue(np.all(np.isfinite(maps.maps["A area"])))

    def test_a_hot_pixel_is_not_the_measure_of_all(self) -> None:
        signal = np.full(1600, 100.0)
        signal[:400] = 3.0
        without = fm.kept_pixels(signal, 0.05)
        signal[700] = 60000.0
        np.testing.assert_array_equal(fm.kept_pixels(signal, 0.05), without)
        # Without one it is the brightest pixel, as before.
        even = np.random.default_rng(2).normal(100.0, 15.0, 1600)
        np.testing.assert_array_equal(fm.kept_pixels(even, 0.7), even >= 0.7 * even.max())
        spot = np.zeros(1600)
        spot[5] = 10.0  # smaller than half a percent of the image
        self.assertEqual(np.flatnonzero(fm.kept_pixels(spot, 0.05)).tolist(), [5])


class CurvatureTests(unittest.TestCase):
    def test_one_hot_pixel_sets_c0(self) -> None:
        energy, k = np.linspace(-1.0, 0.2, 121), np.linspace(-0.6, 0.6, 101)
        band = (-0.75 + 1.6 * k**2)[None, :]
        clean = np.random.default_rng(3).poisson(60 + 400 / (1 + ((energy[:, None] - band) / 0.06) ** 2)).astype(float)
        hot = clean.copy()
        hot[60, 75] = 60000.0
        for method, axes, coords in (("curvature", (0,), (energy,)), ("curvature2d", (1, 0), (k, energy))):
            for width, times in ((1, 1), (7, 2)):
                with self.subTest(method=method, width=width):
                    options = {"coords": coords, "width": width, "times": times}
                    said: list[str] = []
                    result = bs.sharpen_array(clean, method, axes, remarks=said, **options)
                    self.assertEqual(said, [])
                    np.testing.assert_array_equal(result, bs.sharpen_array(clean, method, axes, **options))
                    bs.sharpen_array(hot, method, axes, remarks=said, **options)
                    self.assertEqual(len(said), 1)
                    self.assertIn("one pixel (x 75, y 60)", said[0])
        said = []
        layers = np.stack([clean, hot, clean])
        bs.sharpen_array(layers, "curvature", (1,), coords=(energy,), width=7, times=2, remarks=said)
        self.assertIn("x 75, y 60, layer 1", said[0])


class AppTests(MainWindowTestCase):
    CLEAR_SETTINGS = ("band_sharpen", "sum_rules", "moment_maps")

    def test_the_curvature_dialog_the_message_and_the_history(self) -> None:
        rows, columns = np.mgrid[0:40, 0:50]
        image = 100.0 + 200.0 * np.exp(-(((columns - 0.5 * rows - 12.0) / 5.0) ** 2))
        image[20, 40] = 60000.0
        item_id = self.window.add_stack_to_experiment(
            ImageStack.from_xarray(xr.DataArray(image[None], dims=("z", "y", "x")), name="map")
        )
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id, self.window.stack_display_windows[item_id])

        def choose(dialog) -> QDialog.DialogCode:
            width = dialog.minimumSizeHint().width()
            dialog.cmb_method.setCurrentIndex(dialog.cmb_method.findData("curvature"))
            dialog.update_preview()
            self.assertIn("one pixel (x 40, y 20)", dialog.note.text())
            self.assertLessEqual(dialog.minimumSizeHint().width(), width)
            dialog.cmb_method.setCurrentIndex(dialog.cmb_method.findData("second"))
            dialog.update_preview()
            self.assertNotIn("one pixel", dialog.note.text())
            dialog.cmb_method.setCurrentIndex(dialog.cmb_method.findData("curvature"))
            return QDialog.DialogCode.Accepted

        with patch.object(SharpenDialog, "exec", choose):
            self.window.second_derivative_active_image()
        self.assertIn("one pixel (x 40, y 20)", self.window.statusBar().currentMessage())
        saved = next(item for item in self.window.experiment.items() if item.name == "map_curv")
        record = saved.stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY]
        self.assertIn("one pixel (x 40, y 20)", str(record))

    def test_the_curvature_of_complex_data_keeps_it_in_the_history(self) -> None:
        rows, columns = np.mgrid[0:40, 0:50]
        image = (100.0 + 200.0 * np.exp(-(((columns - 0.5 * rows - 12.0) / 5.0) ** 2))).astype(complex)
        image[20, 40] = 60000.0
        item_id = self.window.add_stack_to_experiment(
            ImageStack.from_xarray(xr.DataArray(image[None], dims=("z", "y", "x")), name="map")
        )
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id, self.window.stack_display_windows[item_id])

        def choose(dialog) -> QDialog.DialogCode:
            dialog.cmb_method.setCurrentIndex(dialog.cmb_method.findData("curvature"))
            return QDialog.DialogCode.Accepted

        with patch.object(SharpenDialog, "exec", choose):
            self.window.second_derivative_active_image()
        self.assertIn("one pixel (x 40, y 20)", self.window.statusBar().currentMessage())
        saved = next(item for item in self.window.experiment.items() if item.name.endswith("_curv"))
        self.assertIn("one pixel (x 40, y 20)", str(saved.stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY]))


if __name__ == "__main__":
    unittest.main()
