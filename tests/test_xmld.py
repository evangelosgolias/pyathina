from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import pyqtgraph as pg
from PyQt6.QtWidgets import QApplication, QSizePolicy

from pyathina.models import ImageStack
from pyathina.xmld import (
    DEFAULT_XMLD_CONSTRAINTS,
    DEFAULT_XMLD_FIT_FUNCTION,
    XMLDFitCancelled,
    XMLDFitResult,
    XMLDInteractiveFitWindow,
    _TwoFoldForm,
    _form_start,
    _in_unit_of_signal,
    _two_fold_model_form,
    compile_fit_function,
    fit_xmld_map,
    parse_constraints,
    parse_initial_guesses,
)


# Igor athina's default constraints, with a floor on the amplitude.
_FLOORED_CONSTRAINTS = "K1 > 1e-3\nK2 > -pi/2\nK2 <= pi/2"

class XMLDFitTests(unittest.TestCase):
    def test_amplitude_bound_competing_minima_choose_global_solution(self):
        angles = np.deg2rad([0., 2., 4., 6., 8., 10.])
        signal = 1e-3 * np.array([
            4.4607422521033726e-05, 2.8653286187101796e-05,
            6.776897328701455e-05, 9.335033004654709e-05,
            3.0336167192550148e-05, 0.00010403936648158355,
        ])
        # An amplitude floor (Igor athina's K1 > 1e-3) above the data's own.
        exact = fit_xmld_map(signal[:, None, None], angles, constraints=_FLOORED_CONSTRAINTS)
        iterative = fit_xmld_map(
            signal[:, None, None], angles, constraints=_FLOORED_CONSTRAINTS,
            closed_form=False, multiple_initial_values=True,
        )
        # The largest signal at -85.003867° (the sine fit's 45° - K2).
        self.assertAlmostEqual(np.rad2deg(exact.coefficients[2, 0, 0]), -85.003867, places=4)
        self.assertLessEqual(exact.chi_square[0, 0], iterative.chi_square[0, 0] + 1e-18)

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_compiles_igor_style_function_and_constraints(self) -> None:
        model, names = compile_fit_function(
            "K0 + K1*Cos(2*(x + K2))"
        )
        lower, upper = parse_constraints(
            'Make/FREE/T ATH_Constraints = {"K1>1e-3", '
            '"K2 > -pi/2", "K2 <= pi/2"}',
            names,
        )
        self.assertEqual(names, ("K0", "K1", "K2"))
        np.testing.assert_allclose(
            model(np.array([0.0]), np.array([2.0, 3.0, 0.0])),
            [5.0],
        )
        self.assertEqual(lower[1], 1e-3)
        self.assertAlmostEqual(lower[2], -np.pi / 2)
        self.assertAlmostEqual(upper[2], np.pi / 2)
        np.testing.assert_allclose(
            parse_initial_guesses("-pi/4, 0, pi/4"),
            (-np.pi / 4, 0.0, np.pi / 4),
        )
        # Pi as Igor writes it: in the formula, the constraints, the guesses.
        lower, upper = parse_constraints("K1 >= 0, K2 > -Pi/2, K2 <= PI/2", names)
        self.assertEqual((lower[2], upper[2]), (-np.pi / 2, np.pi / 2))
        self.assertEqual(parse_initial_guesses("0, Pi/4"), (0.0, np.pi / 4))

    def test_a_formula_that_divides_by_a_parameter(self) -> None:
        # A period of 1.2 rad: K2 or K3, which start at 0. It stopped the
        # whole fit (2*pi/K2), or no pixel had a start (K3).
        angles = np.deg2rad(np.arange(0.0, 360.0, 15.0))
        data = (5.0 + 2.0 * np.cos(2.0 * np.pi * (angles - 0.2) / 1.2))[:, None, None]
        for function, period in (
            ("K0 + K1*cos(2*pi*(x - K3)/K2)", 2),
            ("K0 + K1*cos(2*pi/K2*(x - K3))", 2),
            ("K0 + K1*cos(2*pi/K3*(x - K2))", 3),
        ):
            with self.subTest(function=function):
                result = fit_xmld_map(data, angles, fit_function=function, constraints="K1 >= 0")
                self.assertEqual(result.error_count, 0)
                fitted = result.coefficients[:, 0, 0]
                np.testing.assert_allclose(fitted[:2], [5.0, 2.0], atol=1e-6)
                self.assertAlmostEqual(abs(fitted[period]), 1.2, places=6)
                self.assertAlmostEqual(np.cos(2.0 * np.pi * (fitted[5 - period] - 0.2) / 1.2), 1.0, places=6)
        # Too large a number at a start leaves out that start only.
        model, _names = compile_fit_function("K0 + (K1*1000)^200*x")
        self.assertEqual(model(np.array([1.0]), np.array([0.0, 1.0]))[0], np.inf)

    def test_fits_coefficient_maps_in_parallel(self) -> None:
        angles = np.deg2rad(np.linspace(-90.0, 90.0, 13))
        offset = np.array([[4.0, 5.0], [6.0, 7.0]])
        amplitude = np.array([[1.0, 1.5], [2.0, 2.5]])
        phase = np.deg2rad(
            np.array([[-80.0, -20.0], [30.0, 85.0]])
        )
        data = np.stack(
            [
                offset + amplitude * np.cos(2.0 * (angle - phase))
                for angle in angles
            ]
        )
        progress = []

        result = fit_xmld_map(
            data,
            angles,
            num_workers=2,
            progress_callback=lambda done, total: progress.append(
                (done, total)
            ),
        )

        np.testing.assert_allclose(result.coefficients[0], offset, atol=1e-6)
        np.testing.assert_allclose(
            result.coefficients[1], amplitude, atol=1e-6
        )
        np.testing.assert_allclose(result.coefficients[2], phase, atol=1e-6)
        np.testing.assert_allclose(result.chi_square, 0.0, atol=1e-12)
        self.assertTrue(np.all(result.success))
        self.assertEqual(result.error_count, 0)
        self.assertEqual(progress[-1], (4, 4))

    def test_other_models_find_the_best_fit_without_initial_values(self) -> None:
        # A model the exact solver does not cover (a second harmonic sharing
        # K2) fitted from one start ended in a local minimum on about one
        # pixel in ten; the fit now also starts from the exact two-fold fit
        # and reaches the best of 25 starts spread over the phase range.
        # Until 1.33 that start had the sine's phase, whatever the formula:
        # of the models with a cosine one pixel in ten missed the best fit.
        rng = np.random.default_rng(31)
        angles = np.deg2rad(np.arange(-90.0, 91.0, 15.0))
        x = angles[:, None, None]
        for expression, sign, wave, offset in (
            ("K0 + K1*sin(2*(x + K2)) + K3*sin(4*(x + K2))", 1, np.sin, 1),
            ("K0 + K1*cos(2*(x - K2)) + K3*cos(4*(x - K2))", 1, np.cos, -1),
            ("K0 - K1*cos(2*(x - K2)) + K3*cos(4*(x - K2))", -1, np.cos, -1),
        ):
            k = (
                rng.uniform(0.5, 2, (1, 8, 10)),
                rng.uniform(0.2, 1, (1, 8, 10)),
                rng.uniform(-np.pi / 2 + 0.05, np.pi / 2, (1, 8, 10)),
                rng.uniform(-0.3, 0.3, (1, 8, 10)),
            )
            u = x + offset * k[2]
            data = k[0] + sign * k[1] * wave(2 * u) + k[3] * wave(4 * u)
            data = data + rng.normal(scale=0.03, size=data.shape)
            fitted = fit_xmld_map(data, angles, fit_function=expression)
            reference = fit_xmld_map(
                data,
                angles,
                fit_function=expression,
                multiple_initial_values=True,
                initial_guesses=tuple(np.linspace(-np.pi / 2 + 1e-3, np.pi / 2, 25)),
            )
            with self.subTest(expression=expression):
                np.testing.assert_allclose(fitted.chi_square, reference.chi_square, rtol=1e-6, atol=1e-12)

    def test_a_wave_that_is_not_the_same_with_its_sign_changed(self) -> None:
        # Every start had K1 > 0: data with K1 < 0 ended in a poorer minimum
        # with K2 about 90° off, told as a success.
        angles = np.deg2rad(np.arange(0.0, 360.0, 20.0))
        k2 = np.linspace(-1.4, 1.4, 24).reshape(4, 6)
        turned = angles[:, None, None]
        waves = {
            "K0 + K1*cos(x - K2)^4": np.cos(turned - k2) ** 4,
            "K0 + K1*sin(x + K2)^4": np.sin(turned + k2) ** 4,
            "K0 + K1*abs(cos(x - K2))": np.abs(np.cos(turned - k2)),
        }
        window = "K2 > -pi/2\nK2 <= pi/2"
        for function, wave in waves.items():
            for k1, bounds in ((-1.2, window), (-1.2, "K1 <= 0\n" + window), (1.2, window)):
                with self.subTest(function=function, k1=k1, bounds=bounds):
                    result = fit_xmld_map(7.0 + k1 * wave, angles, fit_function=function, constraints=bounds)
                    self.assertEqual(result.error_count, 0)
                    self.assertLess(float(result.chi_square.max()), 1e-6)
                    off = (result.coefficients[2] - k2 + 0.5 * np.pi) % np.pi - 0.5 * np.pi
                    self.assertLess(float(np.abs(off).max()), 1e-3)
                    np.testing.assert_allclose(result.coefficients[1], k1, atol=1e-3)

    def test_multiple_initial_values_choose_lowest_chi_square(self) -> None:
        angles = np.deg2rad(np.linspace(-90.0, 90.0, 13))
        phase = 0.7
        data = np.stack(
            [
                np.full((1, 1), 3.0 + 2.0 * np.cos(2.0 * (angle - phase)))
                for angle in angles
            ]
        )

        result = fit_xmld_map(
            data,
            angles,
            multiple_initial_values=True,
            initial_guesses=(-np.pi / 4, 0.0, np.pi / 4),
        )

        self.assertAlmostEqual(result.coefficients[2, 0, 0], phase, places=6)

    @staticmethod
    def _fit_window(data, angles, result=None, name="xmld-source"):
        source = ImageStack(data, name=name)
        result = result if result is not None else fit_xmld_map(data, angles)
        return XMLDInteractiveFitWindow(
            source, result, angles, DEFAULT_XMLD_FIT_FUNCTION, source_name=name
        )

    def test_interactive_fit_window_shows_a_pixels_points_and_fit(self) -> None:
        angles = np.deg2rad(np.linspace(-90.0, 90.0, 7))
        data = np.stack(
            [
                np.full((2, 3), 4.0 + 2.0 * np.cos(2.0 * (angle - 0.2)))
                for angle in angles
            ]
        )
        data[:, 1, 2] += np.linspace(0.0, 0.3, 7)  # one pixel of its own
        window = self._fit_window(data, angles)
        try:
            self.assertEqual(window.windowTitle(), "Interactive fit of xmld-source")
            window.show_pixel(1, 2)
            fit = window.pixel_fit()
            self.assertEqual((fit["row"], fit["column"]), (1, 2))
            np.testing.assert_array_equal(fit["signal"], data[:, 1, 2])
            np.testing.assert_allclose(fit["angles_degrees"], np.rad2deg(angles))
            # The curve: the fit function with the pixel's coefficients, at
            # 256 angles from the first measured angle to the last.
            k0, k1, k2 = (fit["coefficients"][name] for name in ("K0", "K1", "K2"))
            fit_angles = np.deg2rad(fit["fit_angles_degrees"])
            self.assertEqual(fit_angles.size, 256)
            self.assertAlmostEqual(fit_angles[0], angles[0])
            self.assertAlmostEqual(fit_angles[-1], angles[-1])
            np.testing.assert_allclose(
                fit["fit_values"], k0 + k1 * np.cos(2.0 * (fit_angles - k2))
            )
            self.assertTrue(fit["success"])
            self.assertEqual(window.data_curve.xData.size, 7)
            self.assertEqual(window.fit_curve.xData.size, 256)
            line = window.line.text()
            self.assertTrue(line.startswith("p 2, q 1   ·   K0 = "), line)
            self.assertIn(f"K2 = {np.rad2deg(k2):.6g}°", line)
            self.assertIn("χ² = ", line)
            self.assertNotIn("fit failed", line)
            # Another pixel: the pure wave, largest at 0.2 rad.
            window.show_pixel(0, 0)
            self.assertAlmostEqual(
                window.pixel_fit()["coefficients"]["K2"], 0.2, places=6
            )
            self.assertIn(f"K2 = {np.rad2deg(0.2):.6g}°", window.line.text())
        finally:
            window.close()

    def test_interactive_fit_window_looks_and_never_widens(self) -> None:
        angles = np.deg2rad(np.linspace(-90.0, 90.0, 7))
        data = np.stack(
            [np.full((2, 3), 4.0 + np.sin(2.0 * (angle + 0.3))) for angle in angles]
        )
        window = self._fit_window(data, angles, name="sample")
        try:
            self.assertEqual(window.data_curve.opts["symbolSize"], 9)
            self.assertEqual(
                pg.mkBrush(window.data_curve.opts["symbolBrush"]).color().name(),
                "#d62728",
            )
            pen = window.fit_curve.opts["pen"]
            self.assertEqual(pen.color().name(), "#1565c0")
            self.assertEqual(pen.width(), 3)
            self.assertEqual(window.btn_save.text(), "Save")
            window.resize(300, 300)
            window.show()
            window.show_pixel(1, 1)
            self.app.processEvents()
            # The line shortens itself (…), and keeps the whole text.
            self.assertEqual(
                window.line.sizePolicy().horizontalPolicy(),
                QSizePolicy.Policy.Ignored,
            )
            self.assertLessEqual(window.width(), 300)
            self.assertIn("χ² = ", window.line.text())
            self.assertEqual(window.line.toolTip(), window.line.text())
        finally:
            window.close()

    def test_interactive_fit_window_without_a_fit_at_the_pixel(self) -> None:
        # Angles listed one by one need not be in order: the curve still
        # runs from the smallest to the largest.
        angles = np.deg2rad([60.0, -30.0, 0.0, 30.0, -60.0])
        data = np.stack(
            [np.full((1, 2), 1.0 + 0.5 * np.sin(2.0 * angle)) for angle in angles]
        )
        fitted = fit_xmld_map(data, angles)
        coefficients = np.array(fitted.coefficients, dtype=np.float64)
        coefficients[:, 0, 1] = np.nan
        success = np.array(fitted.success, dtype=bool)
        success[0, 1] = False
        result = XMLDFitResult(
            coefficients=coefficients,
            chi_square=np.array(fitted.chi_square, dtype=np.float64),
            success=success,
            parameter_names=fitted.parameter_names,
            error_count=1,
        )
        window = self._fit_window(data, angles, result=result)
        try:
            window.show_pixel(0, 0)
            fit_angles = window.pixel_fit()["fit_angles_degrees"]
            self.assertAlmostEqual(fit_angles[0], -60.0)
            self.assertAlmostEqual(fit_angles[-1], 60.0)
            window.show_pixel(0, 1)
            fit = window.pixel_fit()
            self.assertEqual(fit["fit_values"].size, 0)
            self.assertIsNone(window.fit_curve.xData)
            self.assertEqual(window.data_curve.xData.size, 5)
            self.assertTrue(window.line.text().endswith("fit failed"))
            # Out of the map: the nearest pixel.
            window.show_pixel(5, -3)
            self.assertEqual((window.row, window.column), (0, 0))
        finally:
            window.close()


class XMLDClosedFormTests(unittest.TestCase):
    """The exact solver must match the iterative fitter it replaces."""

    @staticmethod
    def _noisy_map(rows=6, columns=7, seed=3):
        rng = np.random.default_rng(seed)
        angles = np.deg2rad(np.arange(0.0, 180.0, 15.0))
        offset = rng.uniform(2.0, 8.0, (rows, columns))
        amplitude = rng.uniform(0.2, 3.0, (rows, columns))
        # Include phases right next to the +/- pi/2 bounds.
        phase = rng.uniform(-np.pi / 2 + 1e-3, np.pi / 2, (rows, columns))
        phase[0, 0] = np.pi / 2 - 1e-4
        phase[0, 1] = -np.pi / 2 + 1e-4
        data = np.stack(
            [offset + amplitude * np.sin(2.0 * (angle + phase)) for angle in angles]
        )
        data += rng.normal(0.0, 0.05, data.shape)
        return data, angles

    def test_matches_iterative_fit_on_noisy_data(self) -> None:
        data, angles = self._noisy_map()
        exact = fit_xmld_map(data, angles)
        iterative = fit_xmld_map(
            data,
            angles,
            closed_form=False,
            multiple_initial_values=True,
        )
        self.assertEqual(exact.closed_form_pixels, data[0].size)
        self.assertEqual(iterative.closed_form_pixels, 0)
        self.assertTrue(np.all(exact.success))
        # The exact solution is the global minimum.
        self.assertTrue(
            np.all(exact.chi_square <= iterative.chi_square * (1 + 1e-9) + 1e-12)
        )
        np.testing.assert_allclose(
            exact.chi_square, iterative.chi_square, rtol=1e-6, atol=1e-10
        )
        np.testing.assert_allclose(
            exact.coefficients[:2], iterative.coefficients[:2], atol=1e-5
        )
        phase_difference = np.angle(
            np.exp(2j * (exact.coefficients[2] - iterative.coefficients[2]))
        )
        np.testing.assert_allclose(phase_difference, 0.0, atol=1e-5)
        lower, upper = -np.pi / 2, np.pi / 2
        self.assertTrue(np.all(exact.coefficients[2] > lower))
        self.assertTrue(np.all(exact.coefficients[2] <= upper))

    def test_equivalent_spelling_uses_closed_form(self) -> None:
        data, angles = self._noisy_map(2, 2)
        result = fit_xmld_map(data, angles, fit_function="K0+K1*sin(2*x+2*K2)")
        self.assertEqual(result.closed_form_pixels, 4)

    def test_default_model_and_constraints(self) -> None:
        # K2 is the light's angle with the largest signal (the user's
        # default, 2026-12-12); until 1.33 the sine's phase.
        self.assertEqual(DEFAULT_XMLD_FIT_FUNCTION, "K0 + K1*cos(2*(x - K2))")
        lower, upper = parse_constraints(
            DEFAULT_XMLD_CONSTRAINTS, ("K0", "K1", "K2")
        )
        # 180 degree periodicity: K2 lies in (-90, 90] degrees.
        self.assertAlmostEqual(lower[2], -np.pi / 2)
        self.assertAlmostEqual(upper[2], np.pi / 2)
        # Any amplitude from 0 up.
        self.assertEqual((lower[1], upper[1]), (0.0, np.inf))

    def test_related_two_fold_forms_are_solved_exactly(self) -> None:
        angles = np.deg2rad(-90.0 + 10.0 * np.arange(19))
        half_phase = np.array([[-1.2, -0.3], [0.4, 1.3]])
        data = np.stack(
            [5.0 + 0.8 * np.cos(2.0 * (angle + half_phase)) for angle in angles]
        )
        # cos(2(x + p)) = sin(2(x + p + pi/4)) = sin(2x + 2p + pi/2), and
        # -cos(2(x - k)) for k = pi/2 - p.
        expected = {
            DEFAULT_XMLD_FIT_FUNCTION: -half_phase,
            "K0 - K1*cos(2*(x - K2))": np.pi / 2 - half_phase,
            "K0 + K1*sin(2*(x + K2))": half_phase + np.pi / 4,
            "K0 + K1*cos(2*(x + K2))": half_phase,
            "K0 + K1*sin(2*x + K2)": 2 * half_phase + np.pi / 2,
            "K0 + K1*cos(2*x + K2)": 2 * half_phase,
        }
        for function, phase in expected.items():
            with self.subTest(function=function):
                result = fit_xmld_map(
                    data,
                    angles,
                    fit_function=function,
                    constraints="K1 > 1e-3",
                )
                self.assertEqual(result.closed_form_pixels, 4)
                np.testing.assert_allclose(result.coefficients[1], 0.8)
                scale = 2.0 if "2*(x" in function else 1.0
                np.testing.assert_allclose(
                    np.angle(
                        np.exp(1j * scale * (result.coefficients[2] - phase))
                    ),
                    0.0,
                    atol=1e-10,
                )

    @staticmethod
    def _squared_sine_map():
        """5 + 0.8*sin(x + p)^2 at 19 angles from -90 to 90 degrees."""
        angles = np.deg2rad(-90.0 + 10.0 * np.arange(19))
        phase = np.array([[-1.2, -0.3], [0.4, 1.3]])
        data = np.stack(
            [5.0 + 0.8 * np.sin(angle + phase) ** 2 for angle in angles]
        )
        return data, angles, phase

    def test_squared_and_scaled_forms_are_solved_exactly(self) -> None:
        data, angles, p = self._squared_sine_map()
        # By hand, from sin(u)^2 = cos(u - pi/2)^2 = 1/2 - cos(2u)/2 and
        # sin(u)*cos(u) = sin(2u)/2:
        #   5 + 0.8 sin(x + p)^2 = 5 + 0.8 cos(x + p - pi/2)^2
        #                        = 5 + 0.8 cos(x - (pi/2 - p))^2
        #                        = 5.8 - 0.8 cos(x + p)^2
        #                        = 5.4 + 0.8 sin(x + q)cos(x + q), q = p - pi/4
        # K2 is known up to its period, pi.
        expected = {
            "K0 + K1*sin(x + K2)^2": (5.0, p),
            "K0 + K1*cos(x + K2)^2": (5.0, p - np.pi / 2),
            "K0 + K1*cos(x - K2)^2": (5.0, np.pi / 2 - p),
            "K0 - K1*cos(x + K2)^2": (5.8, p),
            "K0 + K1*sin(x + K2)*cos(x + K2)": (5.4, p - np.pi / 4),
        }
        for function, (k0, k2) in expected.items():
            with self.subTest(function=function):
                result = fit_xmld_map(data, angles, fit_function=function)
                self.assertEqual(result.closed_form_pixels, 4)
                np.testing.assert_allclose(result.coefficients[0], k0, atol=1e-12)
                np.testing.assert_allclose(result.coefficients[1], 0.8, rtol=1e-12)
                np.testing.assert_allclose(
                    np.angle(np.exp(2j * (result.coefficients[2] - k2))),
                    0.0,
                    atol=1e-10,
                )
                self.assertTrue(np.all(result.coefficients[2] > -np.pi / 2))
                self.assertTrue(np.all(result.coefficients[2] <= np.pi / 2))
                np.testing.assert_allclose(result.chi_square, 0.0, atol=1e-20)

    def test_squared_form_k0_follows_the_sign_of_k1(self) -> None:
        # With K1 free and K0 > 5.5, 5 + 0.8 sin(x + p)^2 is fitted as
        # 5.8 - 0.8 sin(x + p + pi/2)^2 (sin(u + pi/2)^2 = 1 - sin(u)^2).
        data, angles, p = self._squared_sine_map()
        result = fit_xmld_map(
            data,
            angles,
            fit_function="K0 + K1*sin(x + K2)^2",
            constraints="K0 > 5.5\nK2 > -pi/2\nK2 <= pi/2",
        )
        self.assertEqual(result.closed_form_pixels, 4)
        np.testing.assert_allclose(result.coefficients[0], 5.8, atol=1e-12)
        np.testing.assert_allclose(result.coefficients[1], -0.8, rtol=1e-12)
        np.testing.assert_allclose(
            np.angle(np.exp(2j * (result.coefficients[2] - (p + np.pi / 2)))),
            0.0,
            atol=1e-10,
        )

    def test_squared_form_matches_iterative_with_amplitude_bounds(self) -> None:
        # offset + a sin(2(x + phase)) = (offset - a) + 2a sin(x + phase + pi/4)^2:
        # K1 = 2a is 0.4 to 6, so K1 < 1 clamps most pixels to the bound.
        data, angles = self._noisy_map(3, 3)
        data[:, 2, 2] = 5.0
        data[3, 2, 2] += 1e-9  # hardly any angular dependence: K1 sits on the floor
        exact = self._assert_matches_iterative(
            data,
            angles,
            skip_curves={(2, 2)},
            fit_function="K0 + K1*sin(x + K2)^2",
            constraints="K1 > 1e-3\nK1 < 1\nK2 > -pi/2\nK2 <= pi/2",
        )
        self.assertGreater(np.count_nonzero(exact.coefficients[1] == 1.0), 3)
        self.assertEqual(exact.coefficients[1, 2, 2], 1e-3)

    def test_two_fold_form_recognition(self) -> None:
        def form(function):
            return _two_fold_model_form(*compile_fit_function(function))

        self.assertEqual(
            form(DEFAULT_XMLD_FIT_FUNCTION), _TwoFoldForm(0.0, 1.0, -2.0, 0.0)
        )
        self.assertEqual(
            form("K0 - K1*cos(2*(x - K2))"), _TwoFoldForm(0.0, 1.0, -2.0, np.pi)
        )
        self.assertEqual(
            form("K0 + K1*sin(2*(x + K2))"), _TwoFoldForm(0.0, 1.0, 2.0, -np.pi / 2)
        )
        # sin(x + K2)^2 = 1/2 + cos(2x + 2 K2 + pi)/2
        self.assertEqual(
            form("K0 + K1*sin(x + K2)^2"), _TwoFoldForm(0.5, 0.5, 2.0, np.pi)
        )
        # cos(x - K2)^2 = 1/2 + cos(2x - 2 K2)/2
        self.assertEqual(
            form("K0 + K1*cos(x - K2)^2"), _TwoFoldForm(0.5, 0.5, -2.0, 0.0)
        )
        for function in (
            "K0 + abs(K1)*sin(2*(x + K2))",
            "K0 + K1*sin(2*(x + abs(K2)))",
            "K0 + K1*(sin(x)^2 + cos(x)^2)",  # K1 only adds a constant
            "K0*K1 + K1*sin(2*x + K2)",
            "K0 + K1*cos(x + K2)",
        ):
            with self.subTest(function=function):
                self.assertIsNone(form(function))

    def test_linear_start_is_in_the_models_own_terms_and_bounds(self) -> None:
        data, angles, p = self._squared_sine_map()
        names = ("K0", "K1", "K2")
        form = _two_fold_model_form(*compile_fit_function("K0 + K1*sin(x + K2)^2"))
        y = data[:, 0, 0]  # 5 + 0.8 sin(x - 1.2)^2
        default = parse_constraints(DEFAULT_XMLD_CONSTRAINTS, names)
        seed = _form_start(angles, y, np.zeros(3), form, *default)
        np.testing.assert_allclose(seed, [5.0, 0.8, -1.2], atol=1e-12)
        # In a K2 window of 0 to pi the same curve is K2 = pi - 1.2, not a
        # start clipped to K2 = 0.
        window = parse_constraints("K1 >= 0\nK2 >= 0\nK2 <= pi", names)
        seed = _form_start(angles, y, np.zeros(3), form, *window)
        np.testing.assert_allclose(seed, [5.0, 0.8, np.pi - 1.2], atol=1e-12)
        # With K1 free and K0 > 5.5: 5.8 - 0.8 sin(x - 1.2 + pi/2)^2.
        k0_floor = parse_constraints("K0 > 5.5\nK2 > -pi/2\nK2 <= pi/2", names)
        seed = _form_start(angles, y, np.zeros(3), form, *k0_floor)
        np.testing.assert_allclose(seed, [5.8, -0.8, np.pi / 2 - 1.2], atol=1e-12)

    def test_extra_start_reaches_optimum_in_a_phase_window(self) -> None:
        # K2 in [0, pi] and K0 > 5.1: no equivalent of the free best fit
        # (K0 = 5) is allowed, so every pixel goes to the iterative fitter.
        # 5 + 0.8 sin(x + p)^2 = 5.4 + 0.4 sin(2(x + p - pi/4)), so for
        # p = -0.3 the usual start and one with the phase p - pi/4 = -1.09
        # are both at the bound K2 = 0, where the fit stops. The start in the
        # model's own terms, K2 = p + pi, is inside.
        data, angles, p = self._squared_sine_map()
        data += np.random.default_rng(4).normal(0.0, 0.01, data.shape)
        function = "K0 + K1*sin(x + K2)^2"
        constraints = "K0 > 5.1\nK1 >= 0\nK2 >= 0\nK2 <= pi"
        result = fit_xmld_map(data, angles, fit_function=function, constraints=constraints)
        self.assertEqual(result.closed_form_pixels, 0)
        # The constrained optimum, from the definition: K0 = 5.1 and, for
        # each K2 on a fine grid, the best K1 >= 0 of y - 5.1 = K1 g.
        model, _ = compile_fit_function(function)
        grid = np.linspace(0.0, np.pi, 20001)
        g = np.stack([model(angles, [0.0, 1.0, k2]) for k2 in grid], axis=1)
        for row, column in np.ndindex(p.shape):
            residual = data[:, row, column] - 5.1
            k1 = np.clip((g * residual[:, None]).sum(0) / (g * g).sum(0), 0.0, None)
            chi = ((residual[:, None] - k1 * g) ** 2).sum(0)
            with self.subTest(phase=p[row, column]):
                self.assertTrue(result.success[row, column])
                # The grid's minimum is an upper bound on the optimum.
                self.assertLessEqual(result.chi_square[row, column], chi.min() * (1 + 1e-6))

    def test_other_models_use_iterative_fitter(self) -> None:
        data, angles = self._noisy_map(2, 2)
        result = fit_xmld_map(data, angles, fit_function="K0 + K1*cos(x + K2)")
        self.assertEqual(result.closed_form_pixels, 0)

    def _assert_matches_iterative(
        self, data, angles, *, skip_curves=(), left_out=(), **kwargs
    ):
        exact = fit_xmld_map(data, angles, **kwargs)
        iterative = fit_xmld_map(
            data,
            angles,
            closed_form=False,
            multiple_initial_values=True,
            initial_guesses=tuple(np.linspace(-1.5, 1.5, 7)),
            **kwargs,
        )
        self.assertEqual(exact.closed_form_pixels, data[0].size - len(left_out))
        fitted = np.ones(data.shape[1:], dtype=bool)
        for pixel in left_out:
            fitted[pixel] = False
        for result in (exact, iterative):
            np.testing.assert_array_equal(result.left_out, ~fitted)
            np.testing.assert_array_equal(result.success, fitted)
            np.testing.assert_array_equal(np.isfinite(result.coefficients).all(axis=0), fitted)
            self.assertEqual(result.error_count, 0)
        # Never worse than the iterative optimum, and essentially equal.
        self.assertTrue(
            np.all((exact.chi_square <= iterative.chi_square * (1 + 1e-7) + 1e-12)[fitted])
        )
        np.testing.assert_allclose(
            exact.chi_square, iterative.chi_square, rtol=1e-5, atol=1e-11
        )
        model, _ = compile_fit_function(
            kwargs.get("fit_function", DEFAULT_XMLD_FIT_FUNCTION)
        )
        for row, column in np.ndindex(data.shape[1:]):
            if (row, column) in skip_curves or (row, column) in left_out:
                continue
            finite = np.isfinite(data[:, row, column])
            np.testing.assert_allclose(
                model(angles[finite], exact.coefficients[:, row, column]),
                model(angles[finite], iterative.coefficients[:, row, column]),
                # least_squares stops at its own tolerances (~1e-5 here);
                # the chi-square check above shows the exact fit is no worse.
                atol=2e-4,
            )
        return exact

    def test_incomplete_pixels_are_solved_exactly_and_flat_ones_left_out(self) -> None:
        data, angles = self._noisy_map(3, 3)
        data[4, 1, 1] = np.nan
        data[:, 2, 2] = 5.0  # no angular dependence: any K2 fits it
        for constraints in (DEFAULT_XMLD_CONSTRAINTS, _FLOORED_CONSTRAINTS):
            exact = self._assert_matches_iterative(
                data, angles, left_out={(2, 2)}, constraints=constraints
            )
            self.assertTrue(np.isfinite(exact.coefficients[:, 1, 1]).all())
        # Hardly changing is still a signal: fitted, with a tiny amplitude.
        data[3, 2, 2] += 1e-9
        exact = fit_xmld_map(data, angles)
        self.assertEqual(exact.left_out_count, 0)
        self.assertLess(exact.coefficients[1, 2, 2], 1e-8)

    def test_weak_contrast_and_missing_samples_match_iterative(self) -> None:
        rng = np.random.default_rng(11)
        angles = np.deg2rad(-90.0 + 10.0 * np.arange(19))
        rows, columns = 8, 8
        offset = rng.uniform(0.9, 1.1, (rows, columns))
        amplitude = rng.uniform(0.0, 3e-3, (rows, columns))
        phase = rng.uniform(-np.pi / 2, np.pi / 2, (rows, columns))
        data = np.stack(
            [offset + amplitude * np.sin(2.0 * (angle + phase)) for angle in angles]
        )
        data += rng.normal(0.0, 1e-3, data.shape)
        data[rng.random(data.shape) < 0.1] = np.nan
        exact = self._assert_matches_iterative(data, angles)
        # The default has no floor (it was K1 > 1e-3, which raised every
        # weaker amplitude to 0.001).
        self.assertTrue(np.all(exact.coefficients[1] >= 0.0))
        self.assertTrue(np.any(exact.coefficients[1] < 1e-3))
        exact = self._assert_matches_iterative(
            data, angles, constraints=_FLOORED_CONSTRAINTS
        )
        self.assertTrue(np.all(exact.coefficients[1] >= 1e-3))

    def test_default_constraints_keep_weak_amplitudes(self) -> None:
        # Normalized XMLD data: an offset near 1 and amplitudes of 1e-4 to
        # 2e-3, which the old default floor K1 > 1e-3 reported as 0.001.
        angles = np.deg2rad(-90.0 + 15.0 * np.arange(12))
        amplitude = np.array([[1e-4, 4e-4], [8e-4, 2e-3]])
        phase = np.array([[-1.1, -0.2], [0.5, 1.3]])
        data = np.stack(
            [1.0 + amplitude * np.cos(2.0 * (angle - phase)) for angle in angles]
        )
        result = fit_xmld_map(data, angles)
        self.assertEqual(result.closed_form_pixels, 4)
        np.testing.assert_allclose(result.coefficients[0], 1.0, rtol=0, atol=1e-12)
        np.testing.assert_allclose(result.coefficients[1], amplitude, rtol=1e-9)
        np.testing.assert_allclose(result.coefficients[2], phase, rtol=0, atol=1e-8)

    def test_upper_amplitude_bound_is_exact(self) -> None:
        data, angles = self._noisy_map(3, 3)
        self._assert_matches_iterative(
            data, angles, constraints="K1 > 1e-3\nK1 < 0.5\nK2 > -pi/2\nK2 <= pi/2"
        )

    def test_too_few_samples_fall_back(self) -> None:
        data, angles = self._noisy_map(2, 2)
        data[2:, 0, 0] = np.nan
        result = fit_xmld_map(data, angles)
        self.assertEqual(result.closed_form_pixels, 3)
        self.assertFalse(result.success[0, 0])

    def test_custom_phase_bounds_choose_equivalent_representation(self) -> None:
        data, angles = self._noisy_map(4, 4)
        constraints = "K1 > 1e-3\nK2 >= 0\nK2 <= pi"
        result = fit_xmld_map(data, angles, constraints=constraints)
        self.assertEqual(result.closed_form_pixels, 16)
        self.assertTrue(np.all(result.coefficients[2] >= 0.0))
        self.assertTrue(np.all(result.coefficients[2] <= np.pi))
        default = fit_xmld_map(data, angles)
        model, _ = compile_fit_function(DEFAULT_XMLD_FIT_FUNCTION)
        for row in range(4):
            for column in range(4):
                np.testing.assert_allclose(
                    model(angles, result.coefficients[:, row, column]),
                    model(angles, default.coefficients[:, row, column]),
                    atol=1e-10,
                )

    def test_degenerate_angles_fall_back(self) -> None:
        angles = np.array([0.0, np.pi, 2 * np.pi, 3 * np.pi])
        data = np.ones((4, 1, 1)) + np.arange(4.0)[:, None, None] * 1e-3
        result = fit_xmld_map(data, angles)
        self.assertEqual(result.closed_form_pixels, 0)

    def test_large_map_is_fast(self) -> None:
        import time

        data, angles = self._noisy_map(256, 256)
        start = time.perf_counter()
        result = fit_xmld_map(data, angles)
        elapsed = time.perf_counter() - start
        self.assertEqual(result.closed_form_pixels, 256 * 256)
        self.assertLess(elapsed, 5.0)


class SignalUnitTests(unittest.TestCase):
    """A formula of one's own gives the same in any unit of the signal: of 1e9
    and more K3 and K4 stayed at the 0 they start from, called a success."""

    WAVE = "K0 + K1*cos(2*(x - K2)) + K3*cos(4*x) + K4*sin(4*x)"

    def test_every_parameter_is_fitted(self) -> None:
        light = np.deg2rad(np.arange(0.0, 180.0, 15.0))
        right = np.array([1.0, 0.05, 0.3, 0.012, -0.02])
        wave = compile_fit_function(self.WAVE)[0](light, right)
        for unit in (1e-12, 1.0, 1e4, 1e9, -1e9, 1e12):
            with self.subTest(unit=unit):
                fit = fit_xmld_map((unit * wave)[:, None, None], light, fit_function=self.WAVE, constraints="")
                self.assertTrue(fit.success[0, 0])
                found = fit.coefficients[:, 0, 0]
                np.testing.assert_allclose(found[3:], unit * right[3:], rtol=1e-6)
                again = compile_fit_function(self.WAVE)[0](light, found)
                np.testing.assert_allclose(again / unit, wave, rtol=1e-9)

    def test_parameters_that_are_a_share_of_the_signal(self) -> None:
        # K1 has no unit here, but started at the size of the signal: from 1e7 on most pixels ended elsewhere.
        function = "K0*(1 + K1*cos(2*(x - K2)) + K3*cos(4*x))"
        light = np.deg2rad(np.arange(0.0, 180.0, 15.0))
        model = compile_fit_function(function)[0]
        waves = np.array([model(light, np.array([1.0, 0.05, axis, 0.012])) for axis in np.linspace(-1.4, 1.4, 9)]).T
        for unit in (1e-12, 1.0, 1e4, 1e7, 1e10):
            with self.subTest(unit=unit):
                fit = fit_xmld_map(unit * waves[:, None, :], light, fit_function=function)
                np.testing.assert_allclose(fit.coefficients[0, 0], unit, rtol=1e-6)
                np.testing.assert_allclose(fit.coefficients[3, 0], 0.012, rtol=1e-4)
                self.assertLess(float(fit.chi_square.max()), 1e-12 * unit**2)

    def test_the_limits_hold(self) -> None:
        light = np.deg2rad(np.arange(0.0, 180.0, 15.0))
        wave = 1e9 * compile_fit_function(self.WAVE)[0](light, np.array([1.0, 0.05, 0.3, 0.012, -0.02]))
        fit = fit_xmld_map(wave[:, None, None], light, fit_function=self.WAVE, constraints="K3 <= 7e6; K4 >= -9e6")
        np.testing.assert_allclose(fit.coefficients[3:, 0, 0], (7e6, -9e6), rtol=1e-6)
        self.assertLessEqual(fit.coefficients[3, 0, 0], 7e6)
        self.assertGreaterEqual(fit.coefficients[4, 0, 0], -9e6)

    def test_a_number_of_the_formula_as_small_as_the_signal_counts(self) -> None:
        # A dark current of 0.2 nA taken off in the formula: beside numbers of about 1 it is nothing, and
        # K0 was said to have the unit of the signal. In a signal of 1 nA K0 came out 0.2 nA too small.
        function = "(K0 - 2e-10)*(1 + K1*cos(2*(x - K2)))"
        light = np.deg2rad(np.arange(0.0, 180.0, 15.0))
        model, names = compile_fit_function(function)
        for unit in (1e-9, 1.0, 1e9):
            with self.subTest(unit=unit):
                wave = model(light, np.array([1.2 * unit, 0.05, 0.3]))
                fit = fit_xmld_map(wave[:, None, None], light, fit_function=function, constraints="")
                found = fit.coefficients[:, 0, 0]
                np.testing.assert_allclose(found[0], 1.2 * unit, rtol=1e-6)
                np.testing.assert_allclose(model(light, found), wave, rtol=1e-9)
                self.assertLess(fit.chi_square[0, 0], 1e-12 * unit**2)
        self.assertEqual(_in_unit_of_signal(model, 3).tolist(), [True, False, False])
        self.assertEqual(_in_unit_of_signal(model, 3, (2.0**30,)).tolist(), [True, False, False])
        self.assertFalse(_in_unit_of_signal(model, 3, (2.0**-29, 2.0**30)).any())

    def test_which_parameters_have_the_unit_of_the_signal(self) -> None:
        for function, expected in (
            (self.WAVE, "K0 K1 K3 K4"),
            ("K0 + K1*(1 + K3*cos(4*x))*cos(2*(x - K2))", "K0 K1"),
            ("K0*(1 + K1*cos(2*(x - K2)))", "K0"),
            ("K0 + K1*cos(2*pi*x/K3 - K2)", "K0 K1"),
            ("1 + K0*cos(2*x)", ""),
        ):
            with self.subTest(function=function):
                model, names = compile_fit_function(function)
                mask = _in_unit_of_signal(model, len(names))
                self.assertEqual(" ".join(name for name, one in zip(names, mask) if one), expected)


class XMLDFitCancellationTests(unittest.TestCase):
    def test_cancel_before_start_raises(self) -> None:
        data = np.ones((7, 4, 4))
        angles = np.deg2rad(np.linspace(-90.0, 90.0, 7))
        with self.assertRaises(XMLDFitCancelled):
            fit_xmld_map(data, angles, cancelled=lambda: True)

    def test_cancel_stops_iterative_fit_promptly(self) -> None:
        rng = np.random.default_rng(5)
        angles = np.deg2rad(np.linspace(-90.0, 90.0, 13))
        data = 3.0 + rng.normal(0.0, 0.1, (13, 40, 40))
        progress = []
        flag = {"stop": False}

        def on_progress(done, total):
            progress.append(done)
            flag["stop"] = True  # abort after the first finished row

        with self.assertRaises(XMLDFitCancelled):
            fit_xmld_map(
                data,
                angles,
                fit_function="K0 + K1*cos(x + K2)",  # forces iterative path
                num_workers=2,
                progress_callback=on_progress,
                cancelled=lambda: flag["stop"],
            )
        self.assertLess(max(progress), 40 * 40)


if __name__ == "__main__":
    unittest.main()
