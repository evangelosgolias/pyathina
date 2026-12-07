from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import pyqtgraph as pg
from PyQt6.QtWidgets import QApplication

from pyathina.colormaps import twilight_shifted
from pyathina.models import ImageStack
from pyathina.xmld import (
    DEFAULT_XMLD_CONSTRAINTS,
    DEFAULT_XMLD_FIT_FUNCTION,
    XMLDFitCancelled,
    XMLDFitInspectionWindow,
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
        self.assertAlmostEqual(np.rad2deg(exact.coefficients[2, 0, 0]), -49.996133, places=4)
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

    def test_fits_coefficient_maps_in_parallel(self) -> None:
        angles = np.deg2rad(np.linspace(-90.0, 90.0, 13))
        offset = np.array([[4.0, 5.0], [6.0, 7.0]])
        amplitude = np.array([[1.0, 1.5], [2.0, 2.5]])
        phase = np.deg2rad(
            np.array([[-80.0, -20.0], [30.0, 85.0]])
        )
        data = np.stack(
            [
                offset + amplitude * np.sin(2.0 * (angle + phase))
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
        rng = np.random.default_rng(31)
        angles = np.deg2rad(np.arange(-90.0, 91.0, 15.0))
        expression = "K0 + K1*sin(2*(x + K2)) + K3*sin(4*(x + K2))"
        k = (
            rng.uniform(0.5, 2, (1, 8, 10)),
            rng.uniform(0.2, 1, (1, 8, 10)),
            rng.uniform(-np.pi / 2 + 0.05, np.pi / 2, (1, 8, 10)),
            rng.uniform(-0.3, 0.3, (1, 8, 10)),
        )
        x = angles[:, None, None]
        data = k[0] + k[1] * np.sin(2 * (x + k[2])) + k[3] * np.sin(4 * (x + k[2]))
        data = data + rng.normal(scale=0.03, size=data.shape)
        fitted = fit_xmld_map(data, angles, fit_function=expression)
        reference = fit_xmld_map(
            data,
            angles,
            fit_function=expression,
            multiple_initial_values=True,
            initial_guesses=tuple(np.linspace(-np.pi / 2 + 1e-3, np.pi / 2, 25)),
        )
        np.testing.assert_allclose(fitted.chi_square, reference.chi_square, rtol=1e-6, atol=1e-12)

    def test_multiple_initial_values_choose_lowest_chi_square(self) -> None:
        angles = np.deg2rad(np.linspace(-90.0, 90.0, 13))
        phase = 0.7
        data = np.stack(
            [
                np.full((1, 1), 3.0 + 2.0 * np.sin(2.0 * (angle + phase)))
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

    def test_inspection_window_reconstructs_selected_pixel_fit(self) -> None:
        angles = np.deg2rad(np.linspace(-90.0, 90.0, 7))
        data = np.stack(
            [
                np.full((2, 3), 4.0 + 2.0 * np.sin(2.0 * (angle + 0.2)))
                for angle in angles
            ]
        )
        source = ImageStack(data, name="xmld-source")
        result = fit_xmld_map(data, angles, num_workers=2)
        window = XMLDFitInspectionWindow(
            source,
            result,
            angles,
            DEFAULT_XMLD_FIT_FUNCTION,
            source_name=source.name,
        )
        try:
            self.assertEqual(window.lbl_map.text(), "xmld-source_xmld_phase (deg)")
            np.testing.assert_allclose(window.phase_map, np.rad2deg(0.2), atol=1e-8)
            window.inspect_physical_point(2.0, 1.0)
            self.assertIn("row=1, column=2", window.lbl_pixel.text())
            self.assertIn("K2=", window.lbl_pixel.text())
            self.assertEqual(window.data_curve.xData.size, angles.size)
            self.assertEqual(window.fit_curve.xData.size, 256)
        finally:
            window.close()

    def test_inspection_window_display_defaults(self) -> None:
        angles = np.deg2rad(np.linspace(-90.0, 90.0, 7))
        data = np.stack(
            [np.full((2, 3), 4.0 + np.sin(2.0 * (angle + 0.3))) for angle in angles]
        )
        result = fit_xmld_map(data, angles)
        window = XMLDFitInspectionWindow(
            ImageStack(data, name="sample"),
            result,
            angles,
            DEFAULT_XMLD_FIT_FUNCTION,
            source_name="sample",
        )
        try:
            # The display range is fixed, independent of the fitted values.
            np.testing.assert_allclose(
                window.viewer.hist.getLevels(), (-90.0, 90.0)
            )
            colormap = window.viewer.hist.gradient.colorMap()
            np.testing.assert_array_equal(
                colormap.map(np.array([0.0, 0.5, 1.0]), mode="byte")[:, :3],
                twilight_shifted().map(np.array([0.0, 0.5, 1.0]), mode="byte")[:, :3],
            )
            self.assertEqual(window.data_curve.opts["symbolSize"], 9)
            self.assertEqual(
                pg.mkBrush(window.data_curve.opts["symbolBrush"]).color().name(),
                "#d62728",
            )
            pen = window.fit_curve.opts["pen"]
            self.assertEqual(pen.color().name(), "#1565c0")
            self.assertEqual(pen.width(), 4)
        finally:
            window.close()

    def test_inspection_window_shows_saved_phase_dataset(self) -> None:
        angles = np.deg2rad(np.linspace(-90.0, 90.0, 7))
        data = np.stack(
            [np.full((2, 3), 4.0 + np.sin(2.0 * angle - 0.3)) for angle in angles]
        )
        source = ImageStack(data, name="sample")
        result = fit_xmld_map(data, angles)
        saved = np.full((1, 2, 3), 12.5)
        phase_stack = ImageStack(saved, name="sample_xmld_phase_0")
        phase_stack.data_array.attrs["units"] = "deg"
        window = XMLDFitInspectionWindow(
            source,
            result,
            angles,
            DEFAULT_XMLD_FIT_FUNCTION,
            source_name=source.name,
            phase_stack=phase_stack,
        )
        try:
            self.assertEqual(window.lbl_map.text(), "sample_xmld_phase_0 (deg)")
            np.testing.assert_allclose(window.phase_map, 12.5)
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
        self.assertEqual(DEFAULT_XMLD_FIT_FUNCTION, "K0 + K1*sin(2*(x + K2))")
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
        # cos(2(x + p)) = sin(2(x + p + pi/4)) = sin(2x + 2p + pi/2)
        expected = {
            DEFAULT_XMLD_FIT_FUNCTION: half_phase + np.pi / 4,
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
                scale = 2.0 if "(x + K2)" in function else 1.0
                np.testing.assert_allclose(
                    np.angle(
                        np.exp(1j * scale * (result.coefficients[2] - phase))
                    ),
                    0.0,
                    atol=1e-10,
                )

    def test_other_models_use_iterative_fitter(self) -> None:
        data, angles = self._noisy_map(2, 2)
        result = fit_xmld_map(data, angles, fit_function="K0 + K1*cos(x + K2)")
        self.assertEqual(result.closed_form_pixels, 0)

    def _assert_matches_iterative(
        self, data, angles, *, skip_curves=(), **kwargs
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
        self.assertEqual(exact.closed_form_pixels, data[0].size)
        self.assertTrue(np.all(exact.success))
        # Never worse than the iterative optimum, and essentially equal.
        self.assertTrue(
            np.all(exact.chi_square <= iterative.chi_square * (1 + 1e-7) + 1e-12)
        )
        np.testing.assert_allclose(
            exact.chi_square, iterative.chi_square, rtol=1e-5, atol=1e-11
        )
        model, _ = compile_fit_function(DEFAULT_XMLD_FIT_FUNCTION)
        for row, column in np.ndindex(data.shape[1:]):
            if (row, column) in skip_curves:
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

    def test_incomplete_and_flat_pixels_are_solved_exactly(self) -> None:
        data, angles = self._noisy_map(3, 3)
        data[4, 1, 1] = np.nan
        data[:, 2, 2] = 5.0  # no angular dependence: K1 is 0
        # A flat pixel's phase is not identifiable (every K2 has the same
        # chi-square), so only its chi-square is compared.
        exact = self._assert_matches_iterative(
            data, angles, skip_curves={(2, 2)}
        )
        self.assertAlmostEqual(exact.coefficients[1, 2, 2], 0.0, places=12)
        # With a floor on K1 it sits on the floor.
        exact = self._assert_matches_iterative(
            data, angles, skip_curves={(2, 2)}, constraints=_FLOORED_CONSTRAINTS
        )
        self.assertAlmostEqual(exact.coefficients[1, 2, 2], 1e-3, places=12)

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
            [1.0 + amplitude * np.sin(2.0 * (angle + phase)) for angle in angles]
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
