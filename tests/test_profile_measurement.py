from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication

from pyathina.lineslice import LineSliceWindow
from pyathina.zprofile import ZProfileWindow


class ProfileMeasurementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_z_profile_has_two_colored_cursors(self) -> None:
        window = ZProfileWindow()
        self.addCleanup(window.close)
        window.set_profile(
            np.arange(5, dtype=float),
            np.arange(5, dtype=float),
            (0.0, 0.0, 2.0, 2.0),
            "test",
        )
        window.btn_measure.setChecked(True)
        self.assertFalse(window.btn_measure_avg.isHidden())
        self.assertFalse(window.btn_set_scale.isHidden())
        self.assertFalse(window.btn_mark_distance.isHidden())
        text = window.measurement_label.text()
        self.assertIn("Cursor 1", text)
        self.assertIn("Cursor 2", text)
        self.assertIn("#d32f2f", text)
        self.assertIn("#1976d2", text)
        self.assertIn("Δx", text)
        self.assertIn("Δy", text)
        window.mark_distance(axis="x")
        self.assertEqual(len(window._marked_measurements_raw), 1)
        window.btn_measure_avg.setChecked(True)
        self.assertFalse(window.btn_set_scale.isEnabled())
        self.assertFalse(window.btn_mark_distance.isEnabled())
        window.btn_measure_avg.setChecked(False)
        self.assertTrue(window.btn_set_scale.isEnabled())
        self.assertTrue(window.btn_mark_distance.isEnabled())
        window.calibrate_current_measurement(2.0, 3.0)
        self.assertIsNotNone(window._scale_kind)
        window.btn_reciprocal_mode.setChecked(True)
        self.assertEqual(window.btn_reciprocal_mode.text(), "Reciprocal")

    def test_z_profile_clear_removes_spacing_lines(self) -> None:
        window = ZProfileWindow()
        self.addCleanup(window.close)
        window.set_profile(
            np.arange(5, dtype=float),
            np.arange(5, dtype=float),
            (0.0, 0.0, 2.0, 2.0),
            "test",
        )
        window.btn_measure_avg.setChecked(True)
        for position in (1.0, 2.0, 3.5):
            window._add_average_position(position)
        window.btn_measure_avg.setChecked(False)
        spacing_lines = list(window._average_items)
        self.assertEqual(len(spacing_lines), 3)

        window.btn_clear_measurements.click()

        self.assertEqual(window._average_positions_raw, [])
        self.assertEqual(window._average_items, [])
        plot_items = window.plot_widget.getPlotItem().items
        for line in spacing_lines:
            self.assertNotIn(line, plot_items)
        self.assertEqual(len(window._measure_crosshairs), 2)

    def test_plane_profile_has_two_colored_cursors(self) -> None:
        window = LineSliceWindow()
        self.addCleanup(window.close)
        self.assertFalse(hasattr(window, "btn_measure"))
        window.set_slice(
            np.arange(4, dtype=float),
            np.arange(3, dtype=float),
            np.arange(12, dtype=float).reshape(3, 4),
            "test",
            ((0.0, 0.0), (3.0, 2.0)),
            1,
        )
        changes = []
        window.distance_measurement_changed.connect(
            lambda first, second: changes.append((first, second))
        )
        window.start_distance_measurement()
        self.assertTrue(changes)
        self.assertEqual(
            window._distance_measurement.targets[0].pen.color().name(),
            "#d32f2f",
        )
        self.assertEqual(
            window._distance_measurement.targets[1].pen.color().name(),
            "#1976d2",
        )
        first_before, second_before = window._distance_measurement.points()
        with patch.object(
            QApplication,
            "keyboardModifiers",
            return_value=Qt.KeyboardModifier.ShiftModifier,
        ):
            window._distance_measurement.targets[0].setPos(
                first_before[0] + 0.5,
                first_before[1] + 0.25,
            )
        first_after, second_after = window._distance_measurement.points()
        self.assertAlmostEqual(first_after[0] - first_before[0], 0.5)
        self.assertAlmostEqual(second_after[0] - second_before[0], 0.5)
        self.assertAlmostEqual(first_after[1] - first_before[1], 0.25)
        self.assertAlmostEqual(second_after[1] - second_before[1], 0.25)
        raw_distance = window.distance_measurement_values()["raw_distance"]
        window.set_measurement_scale(2.0 * raw_distance)
        self.assertAlmostEqual(
            window.distance_measurement_values()["scaled_distance"],
            2.0 * raw_distance,
        )
        window.stop_distance_measurement()
        self.assertFalse(window._distance_measurement.targets[0].isVisible())
        self.assertFalse(window._distance_measurement.targets[1].isVisible())

    def test_a_plane_of_lengths_and_energies_has_no_slanted_distance(self) -> None:
        # hypot(3 µm, 2.5 eV) was shown as a distance of 3.905125 (2026-12-27).
        window = LineSliceWindow()
        self.addCleanup(window.close)
        window.set_slice(
            np.arange(6, dtype=float), 86.0 + np.arange(8, dtype=float), np.arange(48, dtype=float).reshape(8, 6),
            "test", ((0.0, 0.0), (5.0, 0.0)), 1, x_label="distance (µm)", y_label="Photon energy (eV)",
        )
        window.start_distance_measurement()
        first, second = window._distance_measurement.targets
        first.setPos(1.0, 89.0)
        second.setPos(4.0, 91.5)
        values = window.distance_measurement_values()
        self.assertTrue(np.isnan(values["raw_distance"]))
        self.assertEqual((values["raw_dx"], values["raw_dy"]), (3.0, 2.5))
        with self.assertRaisesRegex(ValueError, "different units"):
            window.set_measurement_scale(1.0)
        second.setPos(4.0, 89.0)  # level: along the distance
        self.assertEqual(window.distance_measurement_values()["raw_distance"], 3.0)
        # Moved with Shift, both go along and the line stays level: it had
        # no distance after half of such moves.
        with patch.object(QApplication, "keyboardModifiers", return_value=Qt.KeyboardModifier.ShiftModifier):
            for point in ((1.3, 87.1), (0.7, 90.9), (1.2, 86.7), (0.9, 91.1), (1.1, 88.3), (0.6, 89.9)):
                first.setPos(*point)
                values = window.distance_measurement_values()
                self.assertEqual(values["raw_dy"], 0.0)
                self.assertAlmostEqual(values["raw_distance"], 3.0)


if __name__ == "__main__":
    unittest.main()
