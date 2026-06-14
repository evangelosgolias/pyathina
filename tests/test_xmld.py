from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt6.QtWidgets import QApplication

from pyAthina.models import ImageStack
from pyAthina.xmld import (
    XMLDFitInspectionWindow,
    compile_fit_function,
    fit_xmld_map,
    parse_constraints,
    parse_initial_guesses,
)


class XMLDFitTests(unittest.TestCase):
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
            np.array([[-30.0, -10.0], [15.0, 35.0]])
        )
        data = np.stack(
            [
                offset + amplitude * np.cos(2.0 * (angle + phase))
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

    def test_multiple_initial_values_choose_lowest_chi_square(self) -> None:
        angles = np.deg2rad(np.linspace(-90.0, 90.0, 13))
        phase = 0.7
        data = np.stack(
            [
                np.full((1, 1), 3.0 + 2.0 * np.cos(2.0 * (angle + phase)))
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
                np.full((2, 3), 4.0 + 2.0 * np.cos(2.0 * (angle + 0.2)))
                for angle in angles
            ]
        )
        source = ImageStack(data, name="xmld-source")
        result = fit_xmld_map(data, angles, num_workers=2)
        window = XMLDFitInspectionWindow(
            source,
            result,
            angles,
            "K0 + K1*cos(2*(x + K2))",
            source_name=source.name,
        )
        try:
            window.inspect_physical_point(2.0, 1.0)
            self.assertIn("row=1, column=2", window.lbl_pixel.text())
            self.assertIn("K2=", window.lbl_pixel.text())
            self.assertEqual(window.data_curve.xData.size, angles.size)
            self.assertEqual(window.fit_curve.xData.size, 256)
        finally:
            window.close()


if __name__ == "__main__":
    unittest.main()
