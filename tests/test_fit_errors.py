"""Error bars and Error band of the windows that show the fit of one pixel:
the bars are as long as the points scatter, the band is as wide as the fitted
curve is uncertain, and one of the two shows at a time."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication
from scipy.optimize import curve_fit

from pyathina import moment_fit as mf
from pyathina.models import ImageStack
from pyathina.moment_fit_window import FittedStacks, MomentPixelWindow
from pyathina.operation_dialogs import DEFAULT_XMLD_FIT_FUNCTION
from pyathina.xmld import XMLDInteractiveFitWindow, fit_xmld_map
from tests import test_moment_fit as made_up
from tests.qt_cleanup import dispose

ANGLES = np.deg2rad(np.arange(-90.0, 91.0, 30.0))


def wave(x, k0, k1, k2):
    return k0 + k1 * np.cos(2.0 * (x - k2))


class WindowCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def shown(self, window):
        self.addCleanup(dispose, window)
        window.show()
        return window

    def click(self, button) -> None:
        QTest.mouseClick(button, Qt.MouseButton.LeftButton)

    def bars(self, curve) -> tuple[np.ndarray, np.ndarray] | None:
        """The lower and the upper ends of what is drawn of its errors."""
        ends = curve.error_ends()
        return None if ends is None or not curve._errors.isVisible() else ends.along_y


class XMLDTests(WindowCase):
    def window(self, angles=ANGLES, noise=0.1) -> XMLDInteractiveFitWindow:
        rng = np.random.default_rng(3)
        data = wave(angles, 2.0, 0.6, 0.4)[:, None, None] + rng.normal(0.0, noise, (angles.size, 2, 3))
        data[:, 0, 0] = wave(angles, 2.0, 0.6, 0.4)  # one without noise
        return self.shown(XMLDInteractiveFitWindow(
            ImageStack(data, name="Fe"), fit_xmld_map(data, angles), angles, DEFAULT_XMLD_FIT_FUNCTION, source_name="Fe",
        ))

    def by_scipy(self, signal, angles, at) -> tuple[float, np.ndarray]:
        """The scatter of the points and the error of the curve, another way."""
        found, shared = curve_fit(wave, angles, signal, p0=(2.0, 0.6, 0.4))
        _k0, k1, k2 = found
        slopes = np.array([np.ones_like(at), np.cos(2.0 * (at - k2)), 2.0 * k1 * np.sin(2.0 * (at - k2))])
        scatter = np.sqrt(np.sum((signal - wave(angles, *found)) ** 2) / (signal.size - 3))
        return scatter, np.sqrt(np.einsum("ia,ij,ja->a", slopes, shared, slopes))

    def test_as_long_as_the_scatter_and_as_wide_as_the_error_of_the_curve(self) -> None:
        window = self.window()
        for row, column in ((1, 2), (0, 1)):
            window.show_pixel(row, column)
            signal = window.source.data[:, row, column]
            at = np.deg2rad(window.pixel_fit()["fit_angles_degrees"])
            scatter, of_curve = self.by_scipy(signal, ANGLES, at)
            window.errors.btn_bars.setChecked(True)
            low, high = self.bars(window.data_curve)
            np.testing.assert_allclose(low, signal - scatter, rtol=1e-5)
            np.testing.assert_allclose(high, signal + scatter, rtol=1e-5)
            window.errors.btn_band.setChecked(True)
            low, high = self.bars(window.fit_curve)
            np.testing.assert_allclose(0.5 * (high - low), of_curve, rtol=1e-4)
            np.testing.assert_allclose(0.5 * (high + low), window.fit_curve.yData, rtol=1e-9)

    def test_a_wave_of_any_size_is_known_as_well(self) -> None:
        """With 12 even angles the band is half the scatter everywhere; it was
        too narrow where the fit found a wave without a size."""
        angles = np.deg2rad(np.arange(0.0, 180.0, 15.0))
        for form in (DEFAULT_XMLD_FIT_FUNCTION, "K0 + K1*sin(2*(x - K2))"):
            for size in (1.0, 0.1, 1e-4, 1e-9, 1e-12, 0.0):
                with self.subTest(form=form, size=size):
                    signal = 10.0 + size * np.cos(2.0 * (angles - 0.3)) + 0.2 * np.cos(4.0 * angles)
                    data = np.broadcast_to(signal[:, None, None], (angles.size, 2, 2)).copy()
                    window = self.shown(XMLDInteractiveFitWindow(
                        ImageStack(data), fit_xmld_map(data, angles, fit_function=form), angles, form, source_name="Fe",
                    ))
                    window.show_pixel(0, 0)
                    fit = window.pixel_fit()
                    self.assertAlmostEqual(fit["scatter"], 0.2 * np.sqrt(6.0 / 9.0), places=6)
                    np.testing.assert_allclose(fit["fit_errors"], 0.5 * fit["scatter"], rtol=1e-4)

    def test_one_at_a_time_or_none(self) -> None:
        window = self.window()
        window.show_pixel(1, 1)
        bars, band = window.errors.btn_bars, window.errors.btn_band
        for button, expected in ((None, (False, False)), (bars, (True, False)), (band, (False, True)), (bars, (True, False)), (bars, (False, False))):
            if button is not None:
                self.click(button)
            self.assertEqual((bars.isChecked(), band.isChecked()), expected)
            drawn = tuple(self.bars(curve) is not None for curve in (window.data_curve, window.fit_curve))
            self.assertEqual(drawn, expected)

    def test_left_of_copy(self) -> None:
        window = self.window()
        places = [one.mapTo(window, one.rect().topLeft()).x() for one in (
            window.errors.btn_bars, window.errors.btn_band, window.btn_copy_figure, window.btn_save,
        )]
        self.assertEqual(places, sorted(places))

    def test_the_data_stay_and_the_graph_has_room(self) -> None:
        window = self.window(noise=0.4)
        window.show_pixel(1, 1)
        before = window.data_curve.getOriginalDataset()[1].copy(), window.pixel_fit()["signal"].copy()
        self.click(window.errors.btn_bars)
        QApplication.processEvents()
        np.testing.assert_array_equal(window.data_curve.getOriginalDataset()[1], before[0])
        np.testing.assert_array_equal(window.pixel_fit()["signal"], before[1])
        low, high = self.bars(window.data_curve)
        window.plot.getViewBox().updateAutoRange()
        bottom, top = window.plot.getViewBox().viewRange()[1]
        self.assertLess(bottom, low.min())
        self.assertGreater(top, high.max())

    def test_no_errors_is_said(self) -> None:
        window = self.window()
        window.show_pixel(0, 0)
        self.assertNotIn("no errors", window.line.text())
        self.click(window.errors.btn_band)
        self.assertIn("no errors here: the points lie on the curve", window.line.toolTip())
        self.assertFalse(window.fit_curve.errors_reach(1))
        window.show_pixel(1, 1)
        self.assertNotIn("no errors", window.line.toolTip())
        self.assertTrue(window.fit_curve.errors_reach(1))
        few = self.window(angles=np.deg2rad([0.0, 50.0, 110.0]))
        few.show_pixel(1, 1)
        self.click(few.errors.btn_bars)
        self.assertIn("no errors here: too few points", few.line.toolTip())
        self.assertFalse(few.data_curve.errors_reach(1))

    def test_points_that_are_missing(self) -> None:
        angles = np.deg2rad(np.arange(-90.0, 90.0, 20.0))
        window = self.window(angles=angles)
        window.source.data[2, 1, 1] = np.nan
        window.result = fit_xmld_map(window.source.data, angles)
        window.show_pixel(1, 1)
        self.click(window.errors.btn_bars)
        there = np.arange(angles.size) != 2
        scatter, _curve = self.by_scipy(window.source.data[there, 1, 1], angles[there], angles)
        low, high = self.bars(window.data_curve)
        self.assertEqual(low.size, angles.size - 1)
        np.testing.assert_allclose(high - low, 2.0 * scatter, rtol=1e-4)

    def test_on_a_log_axis(self) -> None:
        window = self.window()
        window.show_pixel(1, 1)
        self.click(window.errors.btn_bars)
        low, high = self.bars(window.data_curve)
        window.plot.getPlotItem().setLogMode(y=True)
        reach = window.data_curve.errors_reach(1)
        self.assertAlmostEqual(min(reach), np.log10(low.min()), places=9)
        self.assertAlmostEqual(max(reach), np.log10(high.max()), places=9)


class XMCDTests(WindowCase):
    PIXELS = 400

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        pair, rng = made_up.iron(domain=0.7), np.random.default_rng(8)
        cls.stacks = tuple(rng.poisson(one).astype(float) for one in made_up.stacks([pair] * cls.PIXELS))
        cls.maps = mf.fit_moments(made_up.X, *cls.stacks, made_up.reference())
        cls.arguments = {
            "reference": cls.maps.reference, "binning": 1, "empty_layers": cls.maps.empty_layers,
            "leave_out": 0.0, "median_step": cls.maps.median_step,
        }

    def fits(self) -> list[mf.PixelFit]:
        return [
            mf.fit_pixel(made_up.X, *self.stacks, row=0, column=column, **self.arguments) for column in range(self.PIXELS)
        ]

    def test_as_much_as_many_pixels_scatter(self) -> None:
        fits = self.fits()
        points, curves = (np.array([getattr(fit, name) for fit in fits]) for name in ("difference", "fit"))
        scatter, of_curve = (
            np.sqrt(np.mean([getattr(fit, name) ** 2 for fit in fits], axis=0)) for name in ("scatter", "fit_errors")
        )
        self.assertAlmostEqual(float(np.mean(points.std(axis=0) / scatter)), 1.0, delta=0.05)
        peak = np.argmax(np.abs(curves.mean(axis=0)))
        self.assertAlmostEqual(float(curves[:, peak].std() / of_curve[peak]), 1.0, delta=0.15)
        # The noise grows with the signal, and the bars with it.
        self.assertGreater(scatter[peak], scatter[0])

    def test_the_errors_of_the_strengths_in_another_way(self) -> None:
        fit = self.fits()[7]
        # Each peak of the reference has one strength: there the band is its error.
        at = np.argmax(np.abs(fit.fit))
        self.assertAlmostEqual(
            fit.fit_errors[at] / abs(fit.fit[at]), fit.strength_errors[0] / abs(fit.strengths[0]), places=6
        )

    def test_the_buttons(self) -> None:
        stacks = FittedStacks(made_up.X, *self.stacks, None, self.arguments)
        window = self.shown(MomentPixelWindow(stacks, names=("plus", "minus"), x_label="Energy (eV)"))
        window.show_pixel(0, 5)
        self.click(window.errors.btn_bars)
        low, high = self.bars(window.data_curve)
        np.testing.assert_allclose(low, window.fit.difference - window.fit.scatter)
        np.testing.assert_allclose(high, window.fit.difference + window.fit.scatter)
        self.click(window.errors.btn_band)
        self.assertIsNone(self.bars(window.data_curve))
        window.show_pixel(0, 9)  # those of the next pixel
        low, high = self.bars(window.fit_curve)
        np.testing.assert_allclose(high - low, 2.0 * window.fit.fit_errors)
        window.show_pixel(0, self.PIXELS + 3)  # nothing to fit there
        self.assertFalse(window.fit_curve.errors_reach(1))
        self.assertIsNone(window.fit)


if __name__ == "__main__":
    unittest.main()
