"""Baselines, backgrounds from the data, and what a fit says of its errors."""
from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from pyathina import baseline as bl
from pyathina import peak_fit as pf
from pyathina import xps_background as xb
from pyathina.fit_maps import FitMapOptions, fit_maps
from tests.qt_cleanup import dispose


def gaussian(position, height, width, *, fixed: bool = False, **more) -> pf.Component:
    """A line; ``fixed``: only its height is fitted."""
    return pf.Component(
        shape="gaussian", position=pf.Parameter(position, fixed), height=pf.Parameter(height),
        fwhm_g=pf.Parameter(width, fixed), **more,
    )


class BaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def window(self, x, y) -> bl.BaselineSubtractionWindow:
        window = bl.BaselineSubtractionWindow(x, y, source_name="Fe")
        self.addCleanup(dispose, window)
        window.show()
        self.saved: list[tuple] = []
        window.result_ready.connect(lambda *args: self.saved.append(args))
        return window

    def click(self, button) -> None:
        QTest.mouseClick(button, Qt.MouseButton.LeftButton)

    def test_a_fit_that_failed_is_not_saved(self) -> None:
        # The starting guess was subtracted as if it had been fitted.
        window = self.window(np.arange(3.0), np.array([1.0, 10.0, 1.0]))
        window.mode_tabs.setCurrentIndex(0)
        for kind in ("gauss", "lor", "dblexp"):
            with self.subTest(kind=kind):
                window.cmb_auto_type.setCurrentText(kind)
                window._finish_refresh()
                self.assertIn("different x or more", window.status_label.text())
                for button in (window.btn_save_corrected, window.btn_save_baseline):
                    self.assertFalse(button.isEnabled())
                    self.click(button)
                self.assertEqual(self.saved, [])
        window.cmb_auto_type.setCurrentText("line")
        window._finish_refresh()
        self.click(window.btn_save_corrected)
        self.assertEqual(len(self.saved), 1)

    def test_a_change_just_before_saving_that_fails(self) -> None:
        window = self.window(np.arange(3.0), np.array([1.0, 10.0, 1.0]))
        window.mode_tabs.setCurrentIndex(0)
        window.cmb_auto_type.setCurrentText("line")
        window._finish_refresh()
        window.cmb_auto_type.setCurrentText("gauss")
        window._emit_subtracted()
        window._emit_baseline()
        self.assertEqual(self.saved, [])

    def test_a_solver_that_gives_up_is_said(self) -> None:
        x = np.linspace(0.0, 1.0, 30)
        y = np.random.default_rng(0).normal(0.0, 1.0, 30)
        with self.assertRaisesRegex(ValueError, "gauss did not settle"):
            bl._fit_coefficients(
                lambda t, *c: bl._model_values("gauss", t, *c), "gauss", x, y,
                np.array([0.0, 1.0, 0.5, 0.1]), None, maxfev=1,
            )

    def test_a_step_that_stops_short_spoils_nothing(self) -> None:
        # Of some 15 steps of this Voigt line one or more stop short. The guess
        # taken there left the baseline 85 off, as the median of 30 such spectra.
        x = np.linspace(700.0, 740.0, 161)
        true = 200.0 + 400.0 * pf.voigt(x, 722.0, 1.0, 12.0, 8.0)
        for seed in range(3):
            noise = np.random.default_rng(seed).normal(0.0, 3.0, x.size)
            y = true + 300.0 * np.exp(-(((x - 712.0) / 0.8) ** 2)) + noise
            found, details = bl.automatic_fit_baseline(x, y, kind="voigt")
            self.assertLess(np.sqrt(np.mean((found - true) ** 2)), 12.0)
            self.assertNotIn("not_settled", details)

    def test_the_last_step_must_settle(self) -> None:
        x = np.linspace(700.0, 740.0, 81)
        y = 5.0 + np.exp(-(((x - 720.0) / 5.0) ** 2))
        real = bl._fit_coefficients
        with patch.object(bl, "_fit_coefficients", lambda *a, **k: real(*a, **{**k, "maxfev": 1})):
            with self.assertRaisesRegex(ValueError, "did not settle"):
                bl.automatic_fit_baseline(x, y, kind="gauss", iterations=3)

    def test_a_manual_fit_that_failed_is_not_called_fitted(self) -> None:
        window = self.window(np.arange(3.0), np.array([1.0, 10.0, 1.0]))
        window.mode_tabs.setCurrentIndex([
            index for index in range(window.mode_tabs.count())
            if window.mode_tabs.tabText(index).startswith("Manual")
        ][0])
        window.cmb_manual_type.setCurrentText("gauss")
        window._fit_manual_baseline()
        self.assertNotIn("fitted", window.status_label.text())
        self.assertIn("different x or more", window.status_label.text())
        self.assertFalse(window._baseline_details("baseline")["manual"]["fitted"])

    def test_repeated_energies_under_a_mask(self) -> None:
        # A curve through 4 different x of an order that needs 5.
        x = np.array([0.0, 0.0, 1.0, 2.0, 3.0, 4.0])
        clean = 11.0 + 0.0 * x
        y = clean + 5.0 * (x == 2.0)
        for kind in ("poly", "Chebyshev", "Chebyshev2"):
            with self.subTest(kind=kind):
                found, _details = bl.automatic_fit_baseline(x, y, kind=kind, degree=4, mask=x != 2.0)
                np.testing.assert_allclose(found, clean, rtol=1e-9)

    def test_a_line_through_one_energy(self) -> None:
        # Two readings of one energy give a level, not a slope.
        x = np.array([0.0, 1.0, 1.0, 2.0])
        found, _details = bl.automatic_fit_baseline(
            x, [7.0, 3.0, 3.0, 9.0], kind="line", mask=np.array([False, True, True, False])
        )
        np.testing.assert_allclose(found, 3.0, rtol=1e-12)

    def test_a_hull_is_beyond_no_reading(self) -> None:
        rng = np.random.default_rng(4)
        for run in range(200):
            once = np.sort(rng.uniform(700.0, 740.0, rng.integers(3, 12)))
            x = np.r_[once, once[0], once[-1], rng.choice(once, 3)]
            y = rng.normal(5.0, 2.0, x.size)
            order = rng.permutation(x.size)
            for negative in (False, True):
                for depth in (0.0, 1.5):
                    found, _nodes = bl.hull_baseline(x, y, depth=depth, negative_peaks=negative)
                    above = (found - y) * (-1.0 if negative else 1.0)
                    self.assertLess(np.max(above), 1e-9, (run, negative))
                    turned, _nodes = bl.hull_baseline(x[order], y[order], depth=depth, negative_peaks=negative)
                    np.testing.assert_allclose(turned, found[order], rtol=1e-9)
                spline, _nodes = bl.hull_baseline(x, y, negative_peaks=negative, spline=True)
                self.assertTrue(np.all(np.isfinite(spline)))


class DataBackgroundTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    # The integrals of these cancel: nothing can carry the step.
    SHIRLEY = np.array([4.0, 3.0, 2.0])

    def test_a_shirley_background_that_lost_its_step(self) -> None:
        x = np.arange(3.0)
        for values in (self.SHIRLEY, self.SHIRLEY[::-1]):
            background, details = xb.shirley_xps_background(x, values)
            self.assertFalse(details["converged"])
            self.assertEqual((background[0], background[-1]), (values[0], values[-1]))
        for flat in (2.0, 0.1, 0.0):
            background, details = xb.shirley_xps_background(x, np.full(3, flat), edge_points=3)
            self.assertTrue(details["converged"])
            np.testing.assert_allclose(background, flat, rtol=1e-12)

    def cancelling(self, to_high: bool) -> tuple[np.ndarray, np.ndarray]:
        """Ends of 4 and 2, and a Tougaard integral of 0 at the far one."""
        x = np.arange(4.0)
        kernel = x / ((1643.0 + x**2) ** 2 + x**2)
        y = np.array([4.0, 3.0, 2.0 - kernel[1] / kernel[2], 2.0])
        return x, y if to_high else y[::-1]

    def test_a_tougaard_background_without_a_scale(self) -> None:
        for to_high in (True, False):
            x, y = self.cancelling(to_high)
            found = [
                xb.tougaard_xps_background(x, y, integrate_to_high_x=to_high, scale=scale) for scale in (1.0, 2866.0)
            ]
            np.testing.assert_array_equal(found[0][0], found[1][0])  # not the scale of the box
            self.assertFalse(found[0][1]["scaled"])
            self.assertTrue(pf.background_unsure(found[0][1]))
            _background, details = xb.tougaard_xps_background(x, y, integrate_to_high_x=to_high, auto_scale=False)
            self.assertEqual((details["scale"], details["scaled"]), (2866.0, True))
        # One count at the far end and none elsewhere, as in a dim pixel.
        _background, details = xb.tougaard_xps_background(np.arange(9.0), np.r_[1.0, np.zeros(8)])
        self.assertFalse(details["scaled"])

    def test_its_window_says_so(self) -> None:
        window = xb.XPSBackgroundSubtractionWindow(*self.cancelling(True), source_name="Fe", x_label="Kinetic energy")
        self.addCleanup(dispose, window)
        window.cmb_method.setCurrentIndex(window.cmb_method.findData("tougaard"))
        window.cmb_energy_axis.setCurrentIndex(window.cmb_energy_axis.findData("kinetic"))
        window.spin_edge_points.setValue(1)
        window._finish_refresh()
        self.assertIn("no scale B", window.status_label.text())
        self.assertFalse(window.btn_save_corrected.isEnabled())
        window.chk_tougaard_auto_scale.setChecked(False)
        window._finish_refresh()
        self.assertTrue(window.btn_save_corrected.isEnabled())

    def test_a_fit_and_a_map_say_so(self) -> None:
        x = np.arange(8.0)
        y = np.r_[1.0, np.zeros(7)]
        line = gaussian(4.0, 1.0, 2.0, fixed=True)
        model = pf.FitModel(
            [line], background="tougaard_data", binding_energy=False, end_points=1, fit_range=(0.0, 7.0)
        )
        self.assertIn("cannot be brought to its other end", " ".join(pf.fit_model(model, x, y).remarks()))
        maps = fit_maps(model, x, y[:, None, None], FitMapOptions(leave_out=0.0))
        self.assertIn("background", " ".join(maps.remarks()))

    def test_ends_that_share_points(self) -> None:
        # Against the background of data moved in just these points.
        x = np.r_[0.0, 1.0, 2.5, 3.0, 4.0, 5.5, 6.0, 7.0, 8.0, 9.0, 10.0]
        y = 50.0 + 30.0 * np.exp(-((x - 6.0) ** 2)) + 3.0 * x
        for method in ("shirley", "tougaard"):
            for to_high in (True, False):
                for points, count in ((3, 2), (6, 3), (8, 3), (11, 1), (40, 1)):
                    how = dict(
                        method=method, edge_points=points, integrate_to_high_x=to_high,
                        tolerance=1e-13, max_iterations=900,
                    )
                    background, details = xb.xps_background(x, y, **how)
                    blocks = xb.end_blocks(x.size, points)
                    self.assertEqual(len(blocks), count)
                    self.assertEqual(np.max(np.sum(blocks, axis=0)), 1.0)  # no point in two
                    moves = xb.moved_by_its_ends(x, y, background, details)
                    self.assertEqual(len(moves), count)
                    for block, moved in zip(blocks, moves):
                        with self.subTest(method=method, to_high=to_high, points=points):
                            up = xb.xps_background(x, y + 1e-5 * block, **how)[0]
                            down = xb.xps_background(x, y - 1e-5 * block, **how)[0]
                            right = (up - down) / 2e-5
                            np.testing.assert_allclose(moved, right, atol=1e-4 * max(1.0, np.abs(right).max()))

    def test_the_uncertainty_with_one_common_mean(self) -> None:
        # All points in both ends: the background is their mean.
        x = np.linspace(700.0, 710.0, 11)
        y = np.random.default_rng(2).normal(100.0, 3.0, 11) + 40.0 * np.exp(-((x - 705.0) ** 2))
        line = gaussian(705.0, 40.0, 1.7, fixed=True)
        for background in ("shirley_data", "tougaard_data"):
            model = pf.FitModel([line], background=background, end_points=11, fit_range=(700.0, 710.0))
            result = pf.fit_model(model, x, y)
            shape = pf.evaluate(result.model, x, np.zeros(11)).total / result.model.components[0].height.value
            height_error = result.background_details["end_error"] * np.sum(shape) / np.sum(shape**2)
            right = height_error / result.model.components[0].height.value
            self.assertAlmostEqual(result.background_details["area_uncertainty"], right, delta=1e-6 * right)


class ErrorsOnSinglePointsTests(unittest.TestCase):
    X = np.linspace(700.0, 730.0, 61)

    def fits(self, width: float, counts: bool, points: int = 61) -> tuple[list[float], list[float], list[bool]]:
        x = np.linspace(700.0, 730.0, points)
        line = gaussian(715.0, 1000.0, width)
        model = pf.FitModel([line], background="constant", offset=pf.Parameter(100.0))
        clean = pf.evaluate(model, x).total
        rng = np.random.default_rng(1)
        heights, errors, said = [], [], []
        for _run in range(40):
            y = rng.poisson(clean) if counts else clean + rng.normal(0.0, 10.0, x.size)
            result = pf.fit_model(model, x, y)
            heights.append(result.model.components[0].height.value)
            errors.append(result.model.components[0].height.error)
            said.append("hang on a single point" in " ".join(result.remarks()))
        return heights, errors, said

    def test_a_line_on_a_single_point_is_said(self) -> None:
        # In counts its ± are too small: its own point does not show its noise.
        heights, errors, said = self.fits(0.6, counts=True)
        self.assertGreater(np.std(heights), 2.0 * np.median(errors))
        self.assertTrue(all(said))
        heights, errors, said = self.fits(2.5, counts=True)
        self.assertLess(abs(np.median(errors) / np.std(heights) - 1.0), 0.4)
        self.assertFalse(any(said))

    def test_a_strong_line_is_said_too(self) -> None:
        # Its point has no residual, and only the weak background shows noise.
        x = np.linspace(700.0, 730.0, 61)
        model = pf.FitModel([gaussian(715.0, 1e6, 0.6)], background="constant", offset=pf.Parameter(100.0))
        y = np.random.default_rng(1).poisson(pf.evaluate(model, x).total)
        self.assertIn(pf.ON_SINGLE_POINTS, pf.fit_model(model, x, y).remarks())
        self.assertNotIn(pf.ON_SINGLE_POINTS, pf.fit_model(model, x, pf.evaluate(model, x).total).remarks())

    def test_even_noise_leaves_its_errors_right(self) -> None:
        # The whole formula (HC3) gave 350 times the scatter of the heights here.
        heights, errors, _said = self.fits(0.6, counts=False)
        self.assertLess(abs(np.median(errors) / np.std(heights) - 1.0), 0.4)

    def test_below_40_points_nothing_is_promised(self) -> None:
        _heights, _errors, said = self.fits(1.2, counts=False, points=31)
        self.assertFalse(any(said))


class WidthLimitsOfMapsTests(unittest.TestCase):
    X = np.linspace(0.0, 10.0, 101)
    OPTIONS = FitMapOptions(widths=True, leave_out=0.0)

    def line(self, name: str, position: float, width: float) -> pf.Component:
        return pf.Component(
            name=name, shape="gaussian", position=pf.Parameter(position, True), height=pf.Parameter(10.0),
            fwhm_g=pf.Parameter(width),
        )

    def said(self, model, y) -> str:
        return " ".join(fit_maps(model, self.X, y[:, None, None], self.OPTIONS).remarks())

    def test_the_unused_width_of_a_line(self) -> None:
        iron, cobalt = self.line("Fe", 3.0, 0.8), self.line("Co", 7.0, 25.0)
        cobalt.widths_from = iron.uid
        model = pf.FitModel([iron, cobalt], background="none", fit_range=(0.0, 10.0))
        self.assertNotIn("width reached", self.said(model, pf.evaluate(model, self.X).total))

    def test_pixels_without_the_ends_of_the_scan(self) -> None:
        model = pf.FitModel([self.line("Fe", 5.0, 2.0)], background="none", fit_range=(0.0, 10.0))
        for reach in (5.0, 4.0, 3.0):
            y = 10.0 * np.exp(-4.0 * np.log(2.0) * ((self.X - 5.0) / 40.0) ** 2)
            y[np.abs(self.X - 5.0) > reach] = np.nan
            self.assertIn("width reached its limit", self.said(model, y))


if __name__ == "__main__":
    unittest.main()
