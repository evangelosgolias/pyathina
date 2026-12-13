from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtWidgets import QApplication

from pyathina.xps_background import (
    XPSBackgroundSubtractionWindow,
    linear_xps_background,
    shirley_xps_background,
    tougaard_xps_background,
)
from tests.qt_cleanup import dispose


class XPSBackgroundTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_shirley_background_is_the_same_at_every_intensity_scale(self) -> None:
        # A spectrum whose background is the integral of its lines (a true
        # Shirley background). The iteration compared the mean square change
        # with the tolerance as it was: a spectrum of small values (0.01
        # at most) stopped after one iteration, "converged", 36 % of the
        # step off.
        x = np.linspace(700.0, 740.0, 401)
        lines = np.exp(-0.5 * ((x - 720.0) / 1.2) ** 2) + 0.5 * np.exp(-0.5 * ((x - 726.0) / 1.5) ** 2)
        integral = np.concatenate([[0.0], np.cumsum(0.5 * (lines[1:] + lines[:-1]) * np.diff(x))])
        true_background = 0.2 + 0.35 * integral / integral[-1]
        spectrum = lines + true_background
        for scale in (1e6, 1.0, 1e-2, 1e-9):
            with self.subTest(scale=scale):
                background, details = shirley_xps_background(x, spectrum * scale)
                self.assertTrue(details["converged"])
                self.assertGreater(details["iterations"], 3)
                np.testing.assert_allclose(background / scale, true_background, atol=1e-4 * 0.35)
        flat, details = shirley_xps_background(x, np.full_like(x, 3.0))
        self.assertTrue(details["converged"])
        np.testing.assert_allclose(flat, 3.0)

    def test_linear_background_uses_selected_edge_averages(self) -> None:
        x = np.arange(6, dtype=float)
        y = np.array([1.0, 2.0, 4.0, 8.0, 10.0, 11.0])

        background, details = linear_xps_background(
            x,
            y,
            bounds=(1.0, 4.0),
            edge_points=2,
        )

        self.assertEqual(details["method"], "linear")
        self.assertEqual(details["edge_points"], 2)
        np.testing.assert_allclose(
            background,
            [3.0, 3.0, 5.0, 7.0, 9.0, 9.0],
        )

    def test_shirley_background_returns_finite_converged_curve(self) -> None:
        x = np.linspace(0.0, 10.0, 120)
        peak = 30.0 * np.exp(-0.5 * ((x - 4.0) / 0.8) ** 2)
        y = 8.0 + 0.5 * x + peak

        background, details = shirley_xps_background(
            x,
            y,
            edge_points=4,
            tolerance=1e-6,
            max_iterations=100,
        )

        self.assertEqual(details["method"], "shirley")
        self.assertTrue(details["converged"])
        self.assertEqual(background.shape, y.shape)
        self.assertTrue(np.all(np.isfinite(background)))

    def test_tougaard_background_tracks_axis_direction(self) -> None:
        x = np.linspace(0.0, 20.0, 80)
        y = 4.0 + 0.2 * x + 20.0 * np.exp(-0.5 * ((x - 8.0) / 1.2) ** 2)

        high_x_background, high_x_details = tougaard_xps_background(
            x,
            y,
            integrate_to_high_x=True,
            auto_scale=True,
        )
        low_x_background, low_x_details = tougaard_xps_background(
            x,
            y,
            integrate_to_high_x=False,
            auto_scale=True,
        )

        self.assertEqual(high_x_details["method"], "tougaard")
        self.assertTrue(high_x_details["integrate_to_high_x"])
        self.assertFalse(low_x_details["integrate_to_high_x"])
        self.assertEqual(high_x_background.shape, y.shape)
        self.assertEqual(low_x_background.shape, y.shape)
        self.assertGreater(
            float(np.nanmax(np.abs(high_x_background - low_x_background))),
            1.0e-6,
        )

    def test_window_emits_background_subtracted_profile(self) -> None:
        x = np.linspace(0.0, 5.0, 12)
        y = 2.0 + x + np.exp(-0.5 * ((x - 2.5) / 0.5) ** 2)
        window = XPSBackgroundSubtractionWindow(
            x,
            y,
            source_name="xps-test",
            x_label="Kinetic Energy (eV)",
        )

        def cleanup() -> None:
            window.close()
            self.app.processEvents()

        self.addCleanup(cleanup)
        results = []
        window.result_ready.connect(
            lambda x_out, y_out, name, details: results.append(
                (x_out, y_out, name, details)
            )
        )

        window.cmb_method.setCurrentIndex(window.cmb_method.findData("linear"))
        window._refresh_background()
        window._emit_subtracted()

        self.assertEqual(len(results), 1)
        x_out, corrected, name, details = results[0]
        np.testing.assert_allclose(x_out, x)
        self.assertEqual(corrected.shape, y.shape)
        self.assertEqual(name, "background_subtracted")
        self.assertEqual(details["operation"], "xps_background_subtraction")
        self.assertEqual(details["background"]["method"], "linear")

    def test_without_points_in_the_region_nothing_is_saved(self) -> None:
        # Subtract saved the result of the region before (2026-12-13).
        x = np.linspace(80.0, 92.0, 121)
        y = 200.0 + 1000.0 * np.exp(-(((x - 84.0) / 0.6) ** 2))
        window = XPSBackgroundSubtractionWindow(x, y, source_name="s", x_label="Binding energy (eV)")
        self.addCleanup(dispose, window)
        results = []
        window.result_ready.connect(lambda *result: results.append(result))
        buttons = (window.btn_save_corrected, window.btn_save_background)
        self.assertTrue(all(button.isEnabled() for button in buttons))
        window.range_region.setRegion((84.01, 84.02))  # between two energies
        window._emit_subtracted()  # at once
        window._emit_background()
        self.assertEqual(results, [])
        self.assertFalse(any(button.isEnabled() for button in buttons))
        self.assertIn("two", window.status_label.text())
        window.range_region.setRegion((81.0, 90.0))
        window._refresh_background()
        self.assertTrue(all(button.isEnabled() for button in buttons))
        window.btn_save_corrected.click()
        self.assertEqual(len(results), 1)
        self.assertEqual(tuple(results[0][3]["background"]["bounds"]), (81.0, 90.0))


if __name__ == "__main__":
    unittest.main()
