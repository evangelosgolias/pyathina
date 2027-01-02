from __future__ import annotations

import os
import json
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QMimeData, QPointF, QRectF, Qt
from PyQt6.QtGui import QColor
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialog

from pyathina.baseline import (
    AUTO_BASELINE_TYPES,
    XAS_L23_BASELINE_TYPE,
    BaselineSubtractionWindow,
    automatic_fit_baseline,
    hull_baseline,
    interpolate_baseline,
    xas_l23_background,
)
from pyathina.lineprofile import LineProfileWindow
from pyathina.profile_style import ProfileCurveStyle, ProfileStylePanel
from pyathina.zprofile import ZProfileWindow
from pyathina.profile_operations import (
    PROFILE_MIME_TYPE,
    FormulaDialog,
    ProfileDropPlotWidget,
    ProfileOperationsBar,
    SmoothingDialog,
    aligned_profile_values,
    evaluate_profile_expression,
    smooth_profile,
)
from tests.qt_cleanup import dispose


class ProfileOperationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_angles_measured_again_at_the_only_energy(self) -> None:
        # Of one energy the plain mean was taken: 0° for 89° and -89°, which
        # lie 2° apart. A point elsewhere must not change it.
        for x, angles, wanted in (
            ([1.0, 1.0], [89.0, -89.0], 90.0), ([1.0, 1.0, 2.0], [89.0, -89.0, 20.0], 90.0), ([1.0, 1.0], [10.0, 20.0], 15.0),
            ([1.0, 1.0], [0.0, 90.0], np.nan),  # no direction
        ):
            [mean] = aligned_profile_values([1.0], x, angles, period=180.0)
            np.testing.assert_allclose(mean, wanted, atol=1e-9)

    def test_expression_combines_profiles_and_functions(self) -> None:
        w1 = np.array([1.0, 2.0, 3.0])
        w2 = np.array([1.0, 10.0, 100.0])
        result = evaluate_profile_expression("w1 + 2*log(w2)", w1, w2)
        np.testing.assert_allclose(result, [1.0, 4.0, 7.0])

    def test_profile_axes_keep_decimal_values_when_range_changes(self) -> None:
        plot = ProfileDropPlotWidget()
        self.addCleanup(plot.close)
        self.assertFalse(plot.getAxis("top").isVisible())
        self.assertFalse(plot.getAxis("right").isVisible())
        plot.show()
        self.app.processEvents()
        for name in ("bottom", "left", "right"):
            axis = plot.getAxis(name)
            axis.show()
            axis.setLabel("distance" if name == "bottom" else "Signal")
            for upper in (.75, 2., .075, .75):
                axis.setRange(0, upper)
                axis.updateAutoSIPrefix()
                self.assertEqual(axis.autoSIPrefixScale, 1.)
                self.assertNotIn("0.001", axis.label.toPlainText())
            self.assertEqual(axis.tickStrings([0., .2, .5, .8], 1., .1),
                             ["0", "0.2", "0.5", "0.8"])
            axis.setLabel("distance", units="µm")
            axis.setRange(0, .75)
            axis.updateAutoSIPrefix()
            self.assertEqual(axis.autoSIPrefixScale, 1.)
            self.assertEqual(axis.labelUnits, "µm")

    def test_profile_style_native_picker_opens_at_full_brightness(self) -> None:
        panel = ProfileStylePanel()
        self.addCleanup(panel.close)
        panel.set_targets(
            [
                {
                    "id": "main",
                    "label": "Profile",
                    "style": ProfileCurveStyle(color="#000000").to_dict(),
                    "default_style": ProfileCurveStyle().to_dict(),
                }
            ]
        )

        with patch(
            "pyathina.profile_style.QColorDialog.getColor",
            return_value=QColor(),
        ) as get_color:
            panel._choose_color()

        initial_color = get_color.call_args.args[0]
        self.assertEqual(initial_color.value(), 255)
        self.assertEqual(initial_color.name(), "#ffffff")
        self.assertEqual(get_color.call_args.args[2], "Curve color")
        self.assertEqual(get_color.call_args.kwargs, {})

    def test_expression_rejects_arbitrary_python(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_profile_expression("w1.__class__", [1.0, 2.0])
        with self.assertRaises(ValueError):
            evaluate_profile_expression("open('file')", [1.0, 2.0])

    def test_expression_supports_multiple_dropped_lines(self) -> None:
        result = evaluate_profile_expression(
            "w1 + w2 - 2*w3",
            np.array([1.0, 2.0]),
            w2=np.array([4.0, 5.0]),
            w3=np.array([0.5, 1.0]),
        )
        np.testing.assert_allclose(result, [4.0, 5.0])

    def test_maximum_and_minimum_of_any_number_of_lines(self) -> None:
        # numpy writes into a third argument: it was left out of the result
        # and, when it was w1, the graph's own curve was overwritten
        # (2026-12-13).
        w1, w2, w3 = np.array([1.0, 9.0, 3.0]), np.array([2.0, 2.0, 2.0]), np.array([7.0, 0.0, 2.5])
        for expression, expected in (
            ("maximum(w1, w2, w3)", [7.0, 9.0, 3.0]),
            ("minimum(w1, w2, w3)", [1.0, 0.0, 2.0]),
            ("maximum(w2, w3, w1)", [7.0, 9.0, 3.0]),
            ("maximum(w1, 4)", [4.0, 9.0, 4.0]),
        ):
            result = evaluate_profile_expression(expression, w1, w2, w3=w3)
            np.testing.assert_array_equal(result, expected, expression)
        np.testing.assert_array_equal(w1, [1.0, 9.0, 3.0])
        for expression in ("sqrt(w2, w1)", "maximum(w1)", "sin()"):
            with self.assertRaisesRegex(ValueError, "one value|two or more"):
                evaluate_profile_expression(expression, w1, w2)
        np.testing.assert_array_equal(w1, [1.0, 9.0, 3.0])

    def test_the_expression_dialog_starts_with_the_line(self) -> None:
        # It started with "False": OK saved a curve of zeros (2026-12-13).
        bar = ProfileOperationsBar(
            ProfileDropPlotWidget(), lambda: (np.arange(3.0), np.arange(3.0), []), expanded=True
        )
        self.addCleanup(dispose, bar)
        started = []

        def opened(dialog) -> QDialog.DialogCode:
            started.append(dialog.expression())
            return QDialog.DialogCode.Rejected

        with patch.object(FormulaDialog, "exec", opened):
            bar.btn_formula.click()
            bar.formula_action.trigger()
        self.assertEqual(started, ["w1", "w1"])

    def test_expression_takes_ten_lines_and_more(self) -> None:
        # With nine lines dropped, w10 made every expression fail.
        lines = {f"w{number}": [float(number), 2.0 * number] for number in range(2, 13)}
        np.testing.assert_array_equal(
            evaluate_profile_expression("w1*2", [1.0, 3.0], **lines), [2.0, 6.0]
        )
        np.testing.assert_array_equal(
            evaluate_profile_expression("w10/w2 + w12", [1.0, 1.0], **lines), [17.0, 29.0]
        )
        for name in ("w0", "w1", "w01", "x2"):
            with self.subTest(name), self.assertRaises((TypeError, ValueError)):
                evaluate_profile_expression("w1", [1.0], **{name: [1.0]})

    def test_regions_on_log_axes_are_read_as_values(self) -> None:
        """The marquee and the purple region lie where the view has them, at
        the log10 of the values."""
        # "Empty region" was the answer there: shown, it would wait for a click.
        patcher = patch("pyathina.profile_operations.QMessageBox.warning")
        patcher.start()
        self.addCleanup(patcher.stop)
        window = LineProfileWindow()
        self.addCleanup(window.close)
        x = np.linspace(1.0, 100.0, 100)
        window.set_profile(x, x, 0.0, "line", ((0, 0), (99, 0)), 1)
        plot = window.plot_widget
        bar = window.operations_bar
        results = []
        bar.result_ready.connect(lambda _x, y, name, details: results.append((y, name, details)))
        for log in (False, True):
            with self.subTest(log=log):
                results.clear()
                plot.getPlotItem().setLogMode(x=log, y=False)
                at = np.log10 if log else float
                plot.marquee.set_marquee(QRectF(QPointF(at(49.5), 0.0), QPointF(at(90.5), 50.0)))
                calcs = next(
                    action.menu() for action in plot.marquee.build_menu().actions()
                    if action.text() == "Trace calcs"
                )
                next(a for a in calcs.actions() if a.text() == "Maximum to one").trigger()
                [(y, _name, details)] = results
                np.testing.assert_allclose(y, x / 90.0)
                np.testing.assert_allclose(details["region"], (49.5, 90.5))
                # From 30 to 70 % of the axis as it is drawn.
                bar.normalize_max_action.trigger()
                low, high = bar._region.getRegion()
                first, last = at(1.0), at(100.0)
                np.testing.assert_allclose(
                    (low, high), (first + 0.3 * (last - first), first + 0.7 * (last - first))
                )
                bar._region.setRegion((at(9.5), at(40.5)))
                bar.btn_apply.click()
                np.testing.assert_allclose(results[-1][0], x / 40.0)

    def test_box_smoothing_ignores_non_finite_values(self) -> None:
        result, details = smooth_profile(
            np.arange(5, dtype=float),
            np.array([0.0, 3.0, np.nan, 9.0, 12.0]),
            algorithm="box",
            window=3,
        )
        np.testing.assert_allclose(
            result,
            [1.5, 1.5, 6.0, 10.5, 10.5],
        )
        self.assertEqual(details["operation"], "smoothing")
        self.assertEqual(details["algorithm"], "box")
        self.assertEqual(details["window"], 3)

    def test_custom_coefficients_with_decimal_commas(self) -> None:
        # 0,5; 1; 0,5 were five numbers: 0, 5, 1, 0 and 5.
        point = np.zeros(11)
        point[5] = 1.0
        for text in ("0,5; 1; 0,5", "0.5, 1, 0.5"):
            result, _details = smooth_profile(np.arange(11.0), point, algorithm="custom", coefficients=text)
            np.testing.assert_allclose(result[3:8], [0.0, 0.25, 0.5, 0.25, 0.0], atol=1e-15)

    def test_hampel_takes_a_spike_off_a_constant_background(self) -> None:
        # The median deviation is 0 there, and the point was left out: a
        # spike in counts of 0 stayed (2026-12-13).
        x = np.arange(11.0)
        for background in (0.0, 1000.0):
            y = np.full(11, background)
            y[5] += 5000.0
            smoothed, _details = smooth_profile(x, y, algorithm="hampel", window=5, sigma=3.0)
            np.testing.assert_array_equal(smoothed, np.full(11, background))
        step = np.where(x < 5, 2.0, 7.0)  # no spike: stays
        np.testing.assert_array_equal(smooth_profile(x, step, algorithm="hampel", window=5, sigma=3.0)[0], step)
        # In noise: the median is 4, the median deviation 2, so what is more
        # than 3 · 1.4826 · 2 = 8.9 away goes.
        for value, kept in ((12.8, 12.8), (13.0, 4.0)):
            y = np.array([1.0, 2.0, value, 4.0, 5.0])
            self.assertEqual(smooth_profile(x[:5], y, algorithm="hampel", window=5, sigma=3.0)[0][2], kept)

    def test_savitzky_golay_keeps_a_polynomial_of_its_order(self) -> None:
        # With 101 points and order 10 a flat 100 came out as 6e-9.
        x = np.linspace(-1.0, 1.0, 401)
        for window, order in ((5, 2), (21, 4), (51, 10), (101, 10), (201, 7), (301, 20)):
            for power in (0, 1, min(order, 6)):
                with self.subTest(window=window, order=order, power=power):
                    y = 100.0 * x**power
                    smooth, details = smooth_profile(x, y, algorithm="savitzky_golay", window=window, polynomial_order=order)
                    np.testing.assert_allclose(smooth, y, atol=1e-8)
                    self.assertEqual((details["window"], details["polynomial_order"]), (window, order))

    def test_savitzky_golay_is_that_of_scipy(self) -> None:
        from scipy.signal import savgol_filter

        y = np.random.default_rng(4).normal(100.0, 10.0, 80)
        for window, order in ((3, 0), (5, 2), (7, 3), (11, 4), (21, 5)):
            smooth, _details = smooth_profile(None, y, algorithm="savitzky_golay", window=window, polynomial_order=order)
            np.testing.assert_allclose(smooth, savgol_filter(y, window, order), rtol=1e-9)

    def test_angles_are_smoothed_across_the_fold(self) -> None:
        # The mean of 88 and -88 degrees of an axis was 0 (2026-12-26).
        x = np.arange(31.0)
        for period, start, factor in ((180.0, 60.0, 1.0), (360.0, 150.0, 1.0), (2.0 * np.pi, 150.0, np.pi / 180.0)):
            turning = (start + 2.0 * x) * factor  # evenly: its own mean, off the ends
            folded = (turning + period / 2.0) % period - period / 2.0
            for parameters in (
                {"algorithm": "binomial", "passes": 2}, {"algorithm": "box", "window": 5},
                {"algorithm": "gaussian", "sigma": 1.0}, {"algorithm": "savitzky_golay", "window": 7},
                {"algorithm": "loess", "span_percent": 25.0, "robust_iterations": 0},
                {"algorithm": "custom", "coefficients": "1, 2, 1"},
            ):
                with self.subTest(period=period, **parameters):
                    result, details = smooth_profile(x, folded, **parameters, angle_period=period)
                    off = (result - turning + period / 2.0) % period - period / 2.0
                    np.testing.assert_allclose(off[6:-6], 0.0, atol=2e-3 * factor)
                    self.assertTrue(np.all(np.abs(result) <= period / 2.0))
                    self.assertEqual((details["mean"], details["angle_period"]), ("circular", period))
        # Angles from 0 on stay so; a missing one is left out, as ever.
        ring = np.array([350.0, 350.0, 20.0, np.nan, 20.0])
        result, _details = smooth_profile(None, ring, algorithm="box", window=3, angle_period=360.0)
        np.testing.assert_allclose(result, [350.0, 359.896, 5.0, 20.0, 20.0], atol=1e-3)
        # A median is one of the values, and values over more than a period are no angles.
        for values, parameters in (
            (np.array([88.0, 89.0, -90.0, -89.0]), {"algorithm": "median", "window": 3}),
            (np.array([0.0, 200.0, 400.0]), {"algorithm": "box", "window": 3}),
        ):
            result, details = smooth_profile(None, values, **parameters, angle_period=180.0)
            np.testing.assert_array_equal(result, smooth_profile(None, values, **parameters)[0])
            self.assertNotIn("mean", details)

    def test_angles_of_another_curve_go_the_short_way(self) -> None:
        # Halfway between 89 and -89 degrees of an axis was 0 (2026-12-26).
        x, axis = np.array([0.0, 1.0, 2.0, 3.0]), np.array([80.0, 89.0, -89.0, -80.0])
        places = np.array([0.5, 1.25, 1.75, 2.0, 2.5, 3.5])
        np.testing.assert_allclose(
            aligned_profile_values(places, x, axis, period=180.0), [84.5, 89.5, -89.5, -89.0, -84.5, np.nan]
        )
        np.testing.assert_allclose(
            aligned_profile_values([0.25, 0.75], [0.0, 1.0], [350.0, 10.0], period=360.0), [355.0, 5.0]
        )
        # A place measured twice: the mean of the two.
        twice = aligned_profile_values([0.0, 1.0], [0.0, 1.0, 1.0, 2.0], [80.0, 88.0, -88.0, -80.0], period=180.0)
        np.testing.assert_allclose(np.abs(twice), [80.0, 90.0])
        # Not over the fold, and other values than angles: as ever.
        wall = np.array([10.0, 60.0, 5.0, np.nan])
        for period in (None, 180.0):
            np.testing.assert_array_equal(
                aligned_profile_values(places, x, wall, period=period), np.interp(places, x, wall, right=np.nan)
            )

    def test_robust_loess_damps_outlier(self) -> None:
        x = np.linspace(0.0, 1.0, 21)
        y = 1.0 + x
        y[10] = 20.0
        result, details = smooth_profile(
            x,
            y,
            algorithm="loess",
            span_percent=40.0,
            robust_iterations=3,
        )
        self.assertLess(result[10], 4.0)
        self.assertEqual(details["algorithm"], "loess")
        self.assertEqual(details["robust_iterations"], 3)

    def test_smoothing_dialog_enables_only_applicable_parameters(self) -> None:
        dialog = SmoothingDialog()
        self.addCleanup(dialog.close)

        dialog.algorithm_combo.setCurrentIndex(
            dialog.algorithm_combo.findData("loess")
        )
        self.assertTrue(dialog.spin_span.isEnabled())
        self.assertTrue(dialog.spin_robust.isEnabled())
        self.assertFalse(dialog.spin_window.isEnabled())
        self.assertFalse(dialog.coefficients_edit.isEnabled())

        dialog.algorithm_combo.setCurrentIndex(
            dialog.algorithm_combo.findData("savitzky_golay")
        )
        self.assertTrue(dialog.spin_window.isEnabled())
        self.assertTrue(dialog.spin_polynomial.isEnabled())
        self.assertFalse(dialog.spin_sigma.isEnabled())

        dialog.algorithm_combo.setCurrentIndex(
            dialog.algorithm_combo.findData("custom")
        )
        self.assertTrue(dialog.coefficients_edit.isEnabled())
        self.assertFalse(dialog.spin_window.isEnabled())

    def test_interpolated_baseline_through_nodes(self) -> None:
        x = np.linspace(0.0, 4.0, 5)
        baseline = interpolate_baseline(
            x,
            [(0.0, 1.0), (4.0, 3.0)],
            method="linear",
        )
        np.testing.assert_allclose(baseline, 1.0 + 0.5 * x)

    def test_baseline_window_emits_subtracted_profile(self) -> None:
        x = np.linspace(0.0, 4.0, 5)
        y = 1.0 + 0.5 * x + np.array([0.0, 0.0, 2.0, 0.0, 0.0])
        window = BaselineSubtractionWindow(x, y, source_name="baseline-test")
        self.addCleanup(window.close)
        window.cmb_method.setCurrentIndex(
            window.cmb_method.findData("linear")
        )
        window._nodes = np.array([[0.0, 1.0], [4.0, 3.0]])
        window._refresh_baseline(rebuild_nodes=True)
        results = []
        window.result_ready.connect(
            lambda x_out, y_out, name, details: results.append(
                (x_out, y_out, name, details)
            )
        )
        window._emit_subtracted()

        self.assertEqual(len(results), 1)
        _, corrected, name, details = results[0]
        self.assertEqual(name, "baseline_subtracted")
        self.assertEqual(details["operation"], "baseline_subtraction")
        np.testing.assert_allclose(corrected, [0.0, 0.0, 2.0, 0.0, 0.0])

    def test_auto_baseline_hull_returns_finite_curve(self) -> None:
        self.assertIn("arc hull", AUTO_BASELINE_TYPES)
        self.assertIn("hull spline", AUTO_BASELINE_TYPES)
        x = np.linspace(0.0, 1.0, 80)
        y = 2.0 + 0.4 * x + 2.0 * np.exp(-((x - 0.45) / 0.08) ** 2)
        baseline, details = automatic_fit_baseline(
            x,
            y,
            kind="arc hull",
            iterations=3,
        )

        self.assertEqual(baseline.shape, y.shape)
        self.assertTrue(np.all(np.isfinite(baseline)))
        self.assertEqual(details["fit_kind"], "arc hull")

    def test_an_arc_depth_for_a_spectrum_in_amperes(self) -> None:
        # Six decimals made 2e-11 a depth of 0 (2026-12-13).
        x = np.linspace(700.0, 730.0, 121)
        y = 1e-10 * (1.0 + np.exp(-((x - 712.0) ** 2) / 8.0))
        for unit, step in ((1.0, 1e-11), (1e12, 1.0)):
            window = BaselineSubtractionWindow(x, unit * y)
            self.addCleanup(window.close)
            self.assertAlmostEqual(window.spin_auto_depth.singleStep() / step, 1.0, places=9)
            width = window.spin_auto_depth.sizeHint().width()
            window.spin_auto_depth.setFocus()
            window.spin_auto_depth.selectAll()
            QTest.keyClicks(window.spin_auto_depth, "2.5e-11" if unit == 1.0 else "25")
            QTest.keyClick(window.spin_auto_depth, Qt.Key.Key_Return)
            self.assertAlmostEqual(window.spin_auto_depth.value() / (unit * 2.5e-11), 1.0, places=6)
            self.assertEqual(window.spin_auto_depth.sizeHint().width(), width)

    def test_negative_peaks_reverses_the_arc_depth(self) -> None:
        # Negative peaks on a baseline that curves upward: the hull reaches
        # it with a depth below 0, as in Igor's Baselines, where ticking
        # Negative peaks changes the depth's sign. Here the depth stayed as
        # it was, and the baseline bent away from the data instead.
        x = np.linspace(0.0, 10.0, 501)
        true_baseline = 2.0 + 0.05 * (x - 5.0) ** 2
        peaks = np.exp(-0.5 * ((x - 3.0) / 0.2) ** 2) + 0.7 * np.exp(-0.5 * ((x - 7.0) / 0.3) ** 2)
        y = true_baseline - peaks
        off_peaks = (x < 2.0) | ((x > 4.0) & (x < 6.0)) | (x > 8.0)
        window = BaselineSubtractionWindow(x, y, source_name="negative-peaks")
        self.addCleanup(window.close)
        window.spin_auto_depth.setValue(2.0)
        window.chk_auto_negative.click()
        self.assertTrue(window.chk_auto_negative.isChecked())
        self.assertEqual(window.spin_auto_depth.value(), -2.0)
        baseline, _details = automatic_fit_baseline(
            x, y, kind="arc hull", depth=window.spin_auto_depth.value(), negative_peaks=True
        )
        self.assertLess(float(np.abs(baseline - true_baseline)[off_peaks].max()), 0.01)
        # Set by the program (a restored state), the depth is left alone.
        window.chk_auto_negative.setChecked(False)
        self.assertEqual(window.spin_auto_depth.value(), -2.0)
        window.chk_auto_negative.click()
        self.assertEqual(window.spin_auto_depth.value(), 2.0)

    def test_voigt_and_planck_baselines_hold_where_the_fit_left_out(self) -> None:
        # Both curves were divided by their largest value among the points
        # given: with the top left out of the fit (masked), the baseline drawn
        # over every point came out scaled differently from the fitted one,
        # 397 too low under a Voigt 510 high. The Planck fit also started
        # below the lowest temperature its curve took, so it never moved:
        # only T = 1 could be fitted.
        from scipy.special import wofz

        x = np.linspace(0.0, 100.0, 401)
        sigma, gamma, centre = 6.0, 4.0, 50.0
        voigt = np.real(
            wofz(((x - centre) + 1j * gamma) / (sigma * np.sqrt(2.0)))
        )
        y = 10.0 + 500.0 * voigt / np.real(wofz(1j * gamma / (sigma * np.sqrt(2.0))))
        flanks = (x < 35.0) | (x > 65.0)
        baseline, details = automatic_fit_baseline(
            x, y, kind="voigt", iterations=1, mask=flanks
        )
        np.testing.assert_allclose(baseline, y, rtol=0, atol=1e-6 * 510.0)
        # Its amplitude is the height of the peak (500 above the offset 10).
        self.assertAlmostEqual(details["coefficients"][1], 500.0, places=5)

        t = np.linspace(0.0, 1.0, 801)
        u_peak = 4.965114231744276  # the top of u^5 / (e^u - 1)
        for temperature in (0.5, 3.0, 8.0):
            top = 1.0 / (u_peak * temperature)
            clipped = np.clip(t, 1e-4, None)
            planck = 1.0 / (clipped**5 * np.expm1(1.0 / (clipped * temperature)))
            peak = (u_peak * temperature) ** 5 / np.expm1(u_peak)
            y = 2.0 + 7.0 * planck / peak
            for mask in (None, (t < 0.6 * top) | (t > 1.6 * top)):
                with self.subTest(temperature=temperature, top_left_out=mask is not None):
                    baseline, details = automatic_fit_baseline(
                        t, y, kind="Planck", iterations=1, mask=mask
                    )
                    np.testing.assert_allclose(baseline, y, rtol=0, atol=1e-6 * 9.0)
                    self.assertAlmostEqual(details["coefficients"][2], temperature, places=6)

    def test_xas_l23_auto_baseline_returns_finite_curve(self) -> None:
        self.assertIn(XAS_L23_BASELINE_TYPE, AUTO_BASELINE_TYPES)
        x = np.linspace(700.0, 730.0, 240)
        expected = xas_l23_background(
            x,
            0.2,
            0.002,
            5.0,
            708.0,
            13.0,
            0.55,
            ratio=2.0,
        )
        baseline, details = automatic_fit_baseline(
            x,
            expected,
            kind=XAS_L23_BASELINE_TYPE,
            iterations=1,
        )

        self.assertEqual(baseline.shape, expected.shape)
        self.assertTrue(np.all(np.isfinite(baseline)))
        self.assertEqual(details["fit_kind"], XAS_L23_BASELINE_TYPE)
        self.assertLess(float(np.nanmedian(np.abs(baseline - expected))), 0.1)

    def test_manual_xas_fit_button_fits_from_nodes(self) -> None:
        x = np.linspace(700.0, 730.0, 240)
        y = xas_l23_background(
            x,
            0.2,
            0.002,
            5.0,
            708.0,
            13.0,
            0.55,
            ratio=2.0,
        )
        window = BaselineSubtractionWindow(x, y, source_name="xas-test")
        self.addCleanup(window.close)
        manual_index = [
            index
            for index in range(window.mode_tabs.count())
            if window.mode_tabs.tabText(index) == "Manual"
        ][0]
        window.mode_tabs.setCurrentIndex(manual_index)
        window.cmb_manual_type.setCurrentText(XAS_L23_BASELINE_TYPE)
        window.spin_manual_xas_split.setValue(13.0)
        window.spin_manual_xas_width.setValue(0.55)
        window.spin_manual_xas_ratio.setValue(2.0)
        window._nodes = np.array(
            [
                [700.0, y[0]],
                [708.0, float(np.interp(708.0, x, y))],
                [730.0, y[-1]],
            ],
            dtype=float,
        )

        self.assertFalse(window.spin_manual_degree.isEnabled())
        self.assertFalse(window.spin_manual_cycles.isEnabled())
        self.assertTrue(window.spin_manual_xas_split.isEnabled())

        window._fit_manual_baseline()

        self.assertTrue(window._fit_details["fitted"])
        self.assertEqual(window._fit_details["fit_kind"], XAS_L23_BASELINE_TYPE)
        self.assertLess(float(np.nanmedian(np.abs(window._baseline - y))), 0.1)

    def test_fitted_baselines_do_not_depend_on_the_unit(self) -> None:
        # In A (1e-10) and for 1e9 counts Manual > Fit and the automatic XAS
        # baseline stayed near the start, "fitted" (2026-12-13).
        x = np.linspace(700.0, 740.0, 161)
        gauss = 10.0 + 50.0 * np.exp(-(((x - 722.0) / 6.0) ** 2))
        step = xas_l23_background(x, 0.2, 0.002, 5.0, 708.0, 13.0, 0.8)
        for unit in (1e-12, 1e-10, 1.0, 1e9):
            with self.subTest(unit=unit):
                window = BaselineSubtractionWindow(x, gauss * unit, source_name="s")
                self.addCleanup(window.close)
                window.mode_tabs.setCurrentIndex(1)  # Manual
                window.cmb_manual_type.setCurrentText("gauss")
                window._fit_manual_baseline()
                np.testing.assert_allclose(window._baseline / unit, gauss, rtol=1e-6)
                low, height, center, width = window._fit_details["coefficients"]
                np.testing.assert_allclose(
                    [low / unit, height / unit, center, width], [10.0, 50.0, 722.0, 6.0], rtol=1e-6
                )
                baseline, _details = automatic_fit_baseline(
                    x, step * unit, kind=XAS_L23_BASELINE_TYPE, iterations=1
                )
                np.testing.assert_allclose(baseline / unit, step, rtol=1e-3)

    def test_automatic_baselines_give_the_curve_they_are_named_after(self) -> None:
        # The Hill curve had a 1 too many in its denominator and missed every
        # one; exp and power only fitted those that fall, or rise (2026-12-13).
        x = np.linspace(10.0, 110.0, 201)
        t = (x - 10.0) / 100.0
        peak = 40.0 * np.exp(-(((t - 0.6) / 0.02) ** 2))
        for kind, shape in (
            ("hillequation", t**3 / (t**3 + 0.3**3)),
            ("hillequation", t**4 / (t**4 + 0.17**4)),
            ("exp", np.exp(-3.0 * t)),
            ("power", t**2),
        ):
            for height in (50.0, -50.0):  # rising and falling, or the reverse
                with self.subTest(kind=kind, height=height):
                    curve = 60.0 + height * shape
                    baseline, _details = automatic_fit_baseline(x, curve, kind=kind)
                    np.testing.assert_allclose(baseline, curve, atol=0.01)
                    baseline, _details = automatic_fit_baseline(x, curve + peak, kind=kind)
                    np.testing.assert_allclose(baseline, curve, atol=0.5)

    def test_the_automatic_baseline_goes_on_for_small_numbers(self) -> None:
        # A change of less than 1e-10 counted as none: in A it stopped early.
        x = np.linspace(0.0, 10.0, 201)
        y = 2.0 + 0.1 * x + np.exp(-(((x - 4.0) / 0.5) ** 2))
        expected, details = automatic_fit_baseline(x, y, kind="poly", degree=1)
        baseline, small = automatic_fit_baseline(x, y * 1e-11, kind="poly", degree=1)
        self.assertEqual(small["iterations"], details["iterations"])
        np.testing.assert_allclose(baseline / 1e-11, expected, rtol=1e-9)

    def test_remove_last_takes_the_node_added_last(self) -> None:
        # It took the one furthest to the right (2026-12-13).
        x = np.linspace(80.0, 92.0, 121)
        window = BaselineSubtractionWindow(x, 200.0 + 10.0 * (x - 80.0), source_name="s")
        self.addCleanup(dispose, window)
        window.show()
        window.btn_add_node.setChecked(True)
        view = window.plot_widget.plotItem.vb
        start = window._nodes[:, 0].tolist()

        def add(position: float) -> None:
            event = Mock()
            event.button.return_value = Qt.MouseButton.LeftButton
            event.modifiers.return_value = Qt.KeyboardModifier.NoModifier
            event.scenePos.return_value = view.mapViewToScene(QPointF(position, 250.0))
            window._plot_mouse_clicked(event)

        for position in (85.05, 82.03):
            add(position)
        self.assertEqual(len(window._nodes), len(start) + 2)
        # The one added last is moved, and stays the last.
        index = int(np.argmin(np.abs(window._nodes[:, 0] - 82.03)))
        window._node_items[index].setPos(83.03, 260.0)
        window.btn_remove_last.click()
        left = window._nodes[:, 0]
        self.assertFalse(np.any(np.abs(left - 83.03) < 0.01))
        self.assertTrue(np.any(np.abs(left - 85.05) < 0.02))
        window.btn_remove_last.click()
        np.testing.assert_allclose(window._nodes[:, 0], start)
        window.btn_remove_last.click()  # none added is left: the one on the right
        np.testing.assert_allclose(window._nodes[:, 0], start[:-1])

    def test_the_corners_of_the_hull_on_a_falling_axis(self) -> None:
        # Binding energies from high to low: the nodes were given heights
        # from elsewhere on the baseline (2026-12-13).
        x = np.arange(6.0)
        y = np.array([2.0, 1.0, 8.0, 0.0, 9.0, 5.0])
        corners = [[0.0, 2.0], [1.0, 1.0], [3.0, 0.0], [5.0, 5.0]]
        for way in (1, -1):
            with self.subTest(way=way):
                baseline, nodes = hull_baseline(x[::way], y[::way])
                np.testing.assert_allclose(nodes, corners)
                np.testing.assert_allclose(baseline[::way], [2.0, 1.0, 0.5, 0.0, 2.5, 5.0])
                window = BaselineSubtractionWindow(x[::way], y[::way], source_name="s")
                self.addCleanup(window.close)
                window.mode_tabs.setCurrentIndex(0)  # Auto: the arc hull
                hull = window._baseline.copy()
                window.mode_tabs.setCurrentIndex(2)  # Nodes: on its corners
                window.cmb_method.setCurrentIndex(window.cmb_method.findData("linear"))
                np.testing.assert_allclose(window._baseline, hull)

    def test_polynomial_baselines_of_every_order_the_boxes_offer(self) -> None:
        # On energies around 1400 eV order 5 and above missed by a third of
        # the curve: the powers of x were rounded (2026-12-13).
        x = np.linspace(1395.0, 1410.0, 151)
        u = (x - 1402.5) / 7.5
        for degree in (1, 5, 9):
            y = 100.0 + 50.0 * u + 20.0 * np.cos(degree * np.arccos(np.clip(u, -1.0, 1.0)))  # Chebyshev's
            with self.subTest(degree=degree):
                nodes = np.column_stack([x[::10], y[::10]])
                np.testing.assert_allclose(
                    interpolate_baseline(x, nodes, method="polynomial", degree=degree), y, atol=1e-6
                )
                window = BaselineSubtractionWindow(x, y, source_name="s")
                self.addCleanup(window.close)
                window.mode_tabs.setCurrentIndex(1)  # Manual
                window.cmb_manual_type.setCurrentText("poly")
                window.spin_manual_degree.setValue(degree)
                window._fit_manual_baseline()
                np.testing.assert_allclose(window._baseline, y, atol=1e-6)
                self.assertEqual(len(window._fit_details["coefficients"]), degree + 1)

    def test_the_coefficients_of_a_polynomial_baseline_are_those_of_x(self) -> None:
        x = np.linspace(80.0, 92.0, 121)
        window = BaselineSubtractionWindow(x, 3.0 - 2.0 * x + 0.5 * x**2, source_name="s")
        self.addCleanup(window.close)
        window.mode_tabs.setCurrentIndex(1)  # Manual
        window.cmb_manual_type.setCurrentText("poly")
        window.spin_manual_degree.setValue(3)
        window._fit_manual_baseline()
        # x³, x², x and 1, as saved before.
        np.testing.assert_allclose(window._fit_details["coefficients"], [0.0, 0.5, -2.0, 3.0], atol=1e-6)

    def test_browser_profile_mime_payload_is_accepted(self) -> None:
        mime = QMimeData()
        mime.setData(
            PROFILE_MIME_TYPE,
            json.dumps(["profile-a", "profile-b"]).encode("utf-8"),
        )
        self.assertEqual(
            ProfileDropPlotWidget._profile_ids(mime),
            ["profile-a", "profile-b"],
        )

    def test_interactive_region_normalizes_mean_to_one(self) -> None:
        window = LineProfileWindow()
        self.addCleanup(window.close)
        window.set_profile(
            np.arange(5, dtype=float),
            np.array([1.0, 2.0, 4.0, 8.0, 16.0]),
            0.0,
            "source",
            ((0.0, 0.0), (4.0, 0.0)),
            1,
        )
        results = []
        window.operation_result_requested.connect(
            lambda x, y, name, details: results.append(
                (x, y, name, details)
            )
        )
        window.operations_bar._start_normalization("mean")
        window.operations_bar._region.setRegion((1.0, 2.0))
        window.operations_bar._apply_normalization()

        self.assertEqual(len(results), 1)
        _, normalized, name, details = results[0]
        self.assertEqual(name, "norm_mean")
        self.assertEqual(details["statistic"], "mean")
        self.assertAlmostEqual(np.mean(normalized[1:3]), 1.0)

    def test_whole_line_average_operations_ignore_non_finite_values(self) -> None:
        window = LineProfileWindow()
        self.addCleanup(window.close)
        window.set_profile(
            np.arange(5, dtype=float),
            np.array([1.0, 2.0, np.nan, 3.0, 4.0]),
            0.0,
            "source",
            ((0.0, 0.0), (4.0, 0.0)),
            1,
        )
        results = []
        window.operation_result_requested.connect(
            lambda x, y, name, details: results.append(
                (x, y, name, details)
            )
        )

        window.operations_bar._apply_whole_line_mean("normalize")
        _, normalized, name, details = results[-1]
        self.assertEqual(name, "norm_average")
        self.assertEqual(details["statistic"], "whole_line_mean")
        self.assertAlmostEqual(np.nanmean(normalized), 1.0)

        window.operations_bar._apply_whole_line_mean("zero")
        _, centered, name, details = results[-1]
        self.assertEqual(name, "zero_average")
        self.assertEqual(details["operation"], "offset")
        self.assertAlmostEqual(np.nanmean(centered), 0.0)

    def test_operations_bar_emits_smoothed_profile_with_provenance(self) -> None:
        window = LineProfileWindow()
        self.addCleanup(window.close)
        window.set_profile(
            np.arange(5, dtype=float),
            np.array([0.0, 10.0, 0.0, 10.0, 0.0]),
            0.0,
            "source",
            ((0.0, 0.0), (4.0, 0.0)),
            1,
        )
        results = []
        window.operation_result_requested.connect(
            lambda x, y, name, details: results.append(
                (x, y, name, details)
            )
        )

        window.operations_bar._apply_smoothing(
            {
                "algorithm": "median",
                "window": 3,
            }
        )

        self.assertEqual(len(results), 1)
        _, smoothed, name, details = results[0]
        self.assertEqual(name, "smooth_median")
        self.assertEqual(details["operation"], "smoothing")
        self.assertEqual(details["algorithm"], "median")
        self.assertEqual(details["window"], 3)
        np.testing.assert_allclose(smoothed, [5.0, 0.0, 10.0, 0.0, 5.0])

    def test_z_profile_uses_shared_curve_style_controls(self) -> None:
        window = ZProfileWindow()
        self.addCleanup(window.close)

        self.assertFalse(hasattr(window, "spin_linewidth"))
        self.assertTrue(hasattr(window, "btn_style"))

        window.set_profile(
            np.array([1.0, 2.0, 3.0]),
            np.array([0.0, 1.0, 2.0]),
            (0.0, 0.0, 2.0, 2.0),
            "source",
        )
        style = ProfileCurveStyle(
            color="#d81b60",
            width=4.0,
            line_style="dash",
            symbol="o",
            symbol_size=9.0,
            fill_enabled=True,
            fill_color="#f8bbd0",
            fill_opacity=0.35,
        )
        window.set_profile_curve_style_state("main", style.to_dict())

        pen = window.curve.opts["pen"]
        self.assertEqual(pen.color().name(), "#d81b60")
        self.assertAlmostEqual(pen.widthF(), 4.0)
        self.assertEqual(window.curve.opts["symbol"], "o")
        self.assertEqual(window.curve.opts["fillLevel"], 0.0)

    def test_line_profile_keeps_sampling_width_separate_from_curve_style(self) -> None:
        window = LineProfileWindow()
        self.addCleanup(window.close)
        window.set_profile(
            np.arange(4, dtype=float),
            np.arange(4, dtype=float),
            0.0,
            "source",
            ((0.0, 0.0), (3.0, 0.0)),
            7,
        )

        self.assertEqual(window.spin_profile_width.value(), 7)
        window.set_profile_curve_style_state(
            "main",
            ProfileCurveStyle(color="#43a047", width=5.0).to_dict(),
        )

        self.assertEqual(window.spin_profile_width.value(), 7)
        self.assertEqual(window._profile_width, 7)
        self.assertAlmostEqual(window.curve.opts["pen"].widthF(), 5.0)

    def test_dropped_profiles_are_plotted_and_removable(self) -> None:
        window = LineProfileWindow()
        self.addCleanup(window.close)
        window.set_profile(
            np.arange(4, dtype=float),
            np.arange(4, dtype=float),
            0.0,
            "source",
            ((0.0, 0.0), (3.0, 0.0)),
            1,
        )
        window.add_dropped_profile(
            "a", "saved A", np.arange(4), np.ones(4)
        )
        window.add_dropped_profile(
            "b", "saved B", np.arange(4), 2 * np.ones(4)
        )
        window.add_dropped_profile(
            "a", "saved A", np.arange(4), 3 * np.ones(4)
        )
        self.assertEqual(len(window._dropped_profiles), 3)
        self.assertEqual(
            [entry["name"] for entry in window._dropped_profiles],
            ["saved A", "saved B", "saved A (2)"],
        )
        self.assertFalse(window.legend.isVisible())
        self.assertFalse(hasattr(window, "btn_legend"))
        self.assertFalse(hasattr(window, "btn_cycle_colors"))
        self.assertTrue(window.btn_curve_menu.isEnabled())
        colors = [
            entry["curve"].opts["pen"].color().name()
            for entry in window._dropped_profiles
        ]
        self.assertEqual(colors, ["#1976d2", "#43a047", "#8e24aa"])
        window._show_profile_style_panel()
        self.assertIsNotNone(window._profile_style_panel)
        self.assertTrue(window._profile_style_panel.chk_legend.isEnabled())
        window._profile_style_panel.chk_legend.setChecked(True)
        self.assertTrue(window.legend.isVisible())
        window._set_dropped_profile_visible(0, False)
        self.assertFalse(window._dropped_profiles[0]["curve"].isVisible())
        window.set_profile_curve_style_state("dropped:0", {"color": "#d81b60"})
        self.assertEqual(
            window._dropped_profiles[0]["curve"].opts["pen"].color().name(),
            "#d81b60",
        )
        window._rebuild_profile_curve_menu()
        curve_menus = [
            action.menu()
            for action in window.curve_menu.actions()
            if action.menu() is not None
        ]
        curve_actions = [action.text() for action in curve_menus[0].actions()]
        self.assertIn("Visible", curve_actions)
        self.assertIn("Remove", curve_actions)
        self.assertNotIn("Color", curve_actions)
        _, _, extra_profiles = window._operation_profile_data()
        self.assertEqual(
            [profile[0] for profile in extra_profiles],
            ["saved A", "saved B", "saved A (2)"],
        )
        self.assertEqual(window.operations_bar.extra_profiles.count(), 3)
        self.assertFalse(window.operations_bar.extra_profiles.isHidden())

        window.remove_dropped_profile(0)
        self.assertEqual(len(window._dropped_profiles), 2)
        self.assertEqual(window._dropped_profiles[0]["name"], "saved B")
        window.remove_dropped_profile(0)
        self.assertEqual(len(window._dropped_profiles), 1)
        self.assertEqual(window._dropped_profiles[0]["name"], "saved A (2)")
        window.remove_dropped_profile(0)
        self.assertTrue(window.operations_bar.extra_profiles.isHidden())
        self.assertFalse(window.legend.isVisible())
        self.assertFalse(window._profile_style_panel.chk_legend.isChecked())
        self.assertFalse(window.btn_curve_menu.isEnabled())


class ExpressionErrorTests(unittest.TestCase):
    """Expression… of the 1D operations (hunt of 19 Dec)."""

    def test_complex_results_and_arithmetic_errors_are_refused_in_words(self) -> None:
        from pyathina.profile_operations import evaluate_profile_expression

        w1 = np.array([1.0, 2.0, 3.0])
        # Python's (-8)**(1/3) is complex: its imaginary part was dropped
        # and the result was w1 itself.
        for expression in ("w1*(-8)**(1/3)", "w1 * (1/0)", "0**-1 * w1", "w1 * 10**400"):
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                evaluate_profile_expression(expression, w1)
        # Arrays still follow numpy: a division by zero is inf.
        np.testing.assert_array_equal(evaluate_profile_expression("w1 / 0", w1), [np.inf] * 3)
        np.testing.assert_allclose(evaluate_profile_expression("w1 * 8**(1/3)", w1), 2.0 * w1)


class LoessTests(unittest.TestCase):
    def test_the_same_curve_in_other_counts(self) -> None:
        # 20 points and 15 %: the lines go through every point, and what
        # rounding left of them set good points of the peak aside (4326 and
        # 6795 both became 5560.5), others with the counts x 1000.
        x = 705.5 + 0.1 * np.arange(20)
        rng = np.random.default_rng(3)
        for _spectrum in range(30):
            y = np.round(1000.0 + 9000.0 * np.exp(-(((x - 707.0) / 0.35) ** 2)) + rng.normal(0.0, 40.0, x.size))
            for scale in (1.0, 1000.0, 1e-3):
                smooth, _details = smooth_profile(x, y * scale, algorithm="loess", span_percent=15.0, robust_iterations=2)
                np.testing.assert_allclose(smooth, y * scale, rtol=1e-9)

    def test_a_flat_stretch_in_other_counts(self) -> None:
        # Most points lie on their lines, up to rounding: that set the edge of
        # a step and a peak aside with counts of 1000 (the step came back
        # unsmoothed, the peak cut to its neighbours), and not with 0.001.
        x = 700.0 + 0.1 * np.arange(40)
        step = np.where(np.arange(40) < 20, 100.0, 700.0)
        peak = np.full(21, 1000.0)
        peak[9:12] += [300.0, 900.0, 300.0]
        for y, span, passes in ((step, 30.0, 2), (peak, 15.0, 1)):
            curves = [
                smooth_profile(x[: y.size], y * scale, algorithm="loess", span_percent=span, robust_iterations=passes)[0]
                / scale
                for scale in (1.0, 1000.0, 1e-6, 7.3)
            ]
            for curve in curves[1:]:
                np.testing.assert_allclose(curve, curves[0], rtol=1e-9)
        self.assertGreater(curves[0][10], 1400.0)  # the top of the peak, not 1300

    def test_a_wrong_point_is_still_set_aside(self) -> None:
        x = np.arange(60.0)
        y = 1000.0 + 5.0 * x + np.tile([1.0, -1.0], 30)
        y[30] = 5000.0
        smooth, _details = smooth_profile(x, y, algorithm="loess", span_percent=15.0, robust_iterations=2)
        self.assertLess(abs(smooth[30] - 1150.0), 5.0)


if __name__ == "__main__":
    unittest.main()
