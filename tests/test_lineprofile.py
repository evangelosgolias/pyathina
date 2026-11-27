from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyAthina.theme import widget_role
from pyAthina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtWidgets import QApplication

from pyAthina.lineprofile import LineProfileWindow


class LineProfileMeasurementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.window = LineProfileWindow()
        self.window.set_profile(
            np.arange(5, dtype=np.float64),
            2 * np.arange(5, dtype=np.float64),
            0.0,
            "test",
            ((0.0, 0.0), (4.0, 0.0)),
            1,
        )

    def tearDown(self) -> None:
        self.window.close()

    def test_axis_scales_transform_curve_and_measurement(self) -> None:
        self.assertEqual(self.window.btn_save_profile.text(), "Save")
        self.assertEqual(self.window.btn_parameter_menu.text(), "Presets")
        self.assertTrue(self.window.btn_measure_avg.isHidden())
        self.assertTrue(self.window.btn_set_scale.isHidden())
        self.assertTrue(self.window.measurement_label.isHidden())
        self.assertTrue(self.window.edit_compare_path.isHidden())
        self.window.chk_compare_profile.setChecked(True)
        self.assertFalse(self.window.edit_compare_path.isHidden())
        self.window.chk_compare_profile.setChecked(False)
        self.window.btn_measure.setChecked(True)
        self.assertFalse(self.window.btn_measure_avg.isHidden())
        self.assertFalse(self.window.btn_set_scale.isHidden())
        self.assertFalse(self.window.measurement_label.isHidden())
        self.window.btn_measure.setChecked(False)
        self.assertTrue(self.window.btn_measure_avg.isHidden())
        self.assertEqual(self.window.x_scale(), 1.0)
        self.assertEqual(self.window.y_scale(), 1.0)

        self.assertFalse(hasattr(self.window, "spin_x_scale"))
        self.assertFalse(hasattr(self.window, "spin_y_scale"))
        self.window.btn_measure.setChecked(True)
        self.window._measure_points_raw.clear()
        self.window._add_measurement_point(1.0, 2.0)
        self.window._add_measurement_point(4.0, 6.0)
        self.assertIn("Cursor 1", self.window.measurement_label.text())
        self.assertIn("Cursor 2", self.window.measurement_label.text())
        self.assertIn("#d32f2f", self.window.measurement_label.text())
        self.assertIn("#1976d2", self.window.measurement_label.text())
        self.assertIn("Δx = 3", self.window.measurement_label.text())
        self.assertNotIn("Scaled Δx", self.window.measurement_label.text())
        self.assertTrue(self.window.btn_set_scale.isEnabled())
        self.window.calibrate_current_measurement(6.0, 12.0)
        self.assertEqual(self.window.x_scale(), 2.0)
        self.assertEqual(self.window.y_scale(), 3.0)
        np.testing.assert_allclose(
            self.window.curve.xData,
            [0.0, 1.0, 2.0, 3.0, 4.0],
        )
        np.testing.assert_allclose(
            self.window.curve.yData,
            [0.0, 2.0, 4.0, 6.0, 8.0],
        )

        self.assertIn("Δx = 6", self.window.measurement_label.text())
        self.assertIn("Δy = 12", self.window.measurement_label.text())
        self.window.show_scale_annotation()
        self.assertEqual(len(self.window._scale_annotation_items), 2)
        self.assertIn(
            "Scale = 6",
            self.window._scale_annotation_items[1].toPlainText(),
        )
        self.assertTrue(self.window.btn_mark_distance.isEnabled())
        self.window.mark_distance()
        self.assertEqual(len(self.window._marked_measurements_raw), 1)
        self.assertEqual(self.window._marked_measurements_raw[0][2], "x")
        self.assertEqual(len(self.window._marked_measurement_items), 2)
        self.assertIn(
            "Scaled Δx = 6",
            self.window._marked_measurement_items[1].toPlainText(),
        )
        self.window.mark_distance(axis="y")
        self.assertEqual(self.window._marked_measurements_raw[1][2], "y")
        self.window.reset_scale()
        self.assertIsNone(self.window._scale_kind)
        self.assertEqual(self.window.x_scale(), 1.0)
        self.assertEqual(self.window.y_scale(), 1.0)
        self.assertEqual(len(self.window._scale_annotation_items), 0)
        self.assertNotIn("Scaled Δx", self.window.measurement_label.text())
        self.assertEqual(widget_role(self.window.btn_set_scale), "neutral")

    def test_marked_distance_uses_four_significant_digits(self) -> None:
        self.window.btn_measure.setChecked(True)
        self.window._measure_points_raw = [(0.0, 0.0), (1.234567, 0.0)]
        self.window.mark_distance(axis="x")
        self.assertEqual(
            self.window._marked_measurement_items[1].toPlainText(),
            "Δx = 1.235",
        )

    def test_spacing_disables_scale_and_mark_distance_actions(self) -> None:
        self.window.btn_measure.setChecked(True)
        self.assertTrue(self.window.btn_set_scale.isEnabled())
        self.assertTrue(self.window.btn_mark_distance.isEnabled())

        with patch("pyAthina.lineprofile.DistanceCalibrationDialog") as dialog:
            self.window.btn_measure_avg.setChecked(True)
            self.assertFalse(self.window.btn_set_scale.isEnabled())
            self.assertFalse(self.window.btn_mark_distance.isEnabled())

            self.window.btn_set_scale.click()
            self.window._show_scale_dialog()

        dialog.assert_not_called()
        self.window.btn_mark_distance.click()
        self.window.mark_distance(axis="x")
        self.assertEqual(self.window._marked_measurements_raw, [])

        self.window.btn_measure_avg.setChecked(False)
        self.assertTrue(self.window.btn_set_scale.isEnabled())
        self.assertTrue(self.window.btn_mark_distance.isEnabled())

    def test_comparison_axis_and_legend_are_conditional(self) -> None:
        right_axis = self.window.plot_widget.getAxis("right")
        self.assertFalse(right_axis.isVisible())
        self.assertFalse(self.window.legend.isVisible())

        self.window.chk_compare_profile.setChecked(True)
        self.assertFalse(right_axis.isVisible())
        self.assertFalse(self.window.legend.isVisible())
        self.window.set_comparison_profile(
            np.arange(5, dtype=np.float64),
            np.arange(5, dtype=np.float64),
        )
        self.assertTrue(right_axis.isVisible())
        self.assertFalse(self.window.legend.isVisible())
        self.window._show_profile_style_panel()
        self.assertTrue(self.window._profile_style_panel.chk_legend.isEnabled())
        self.window._profile_style_panel.chk_legend.setChecked(True)
        self.assertTrue(self.window.legend.isVisible())

        self.window.clear_comparison_profile()
        self.assertFalse(right_axis.isVisible())
        self.assertFalse(self.window.legend.isVisible())
        self.assertFalse(self.window._profile_style_panel.chk_legend.isEnabled())

    def test_measure_average_uses_consecutive_scaled_x_distances(self) -> None:
        self.window._add_measurement_point(0.0, 0.0)
        self.window._add_measurement_point(1.0, 1.0)
        self.window.calibrate_current_measurement(2.0, 1.0)
        self.window.btn_measure_avg.setChecked(True)
        for position in (2.0, 8.0, 16.0):
            self.window._add_average_position(position)

        np.testing.assert_allclose(
            self.window.average_distances(),
            [12.0, 16.0],
        )
        np.testing.assert_allclose(
            self.window.average_axis_distances(),
            [6.0, 8.0],
        )
        self.window.btn_measure_avg.setChecked(False)
        result = self.window.measurement_label.text()
        self.assertIn("n=2", result)
        self.assertIn("axis average=7", result)
        self.assertIn("scaled average=14", result)
        self.assertIn("standard deviation=2", result)

    def test_spacing_reciprocal_statistics_do_not_restore_cursors(self) -> None:
        self.window.btn_measure.setChecked(True)
        self.window.btn_measure_avg.setChecked(True)
        for position in (2.0, 6.0, 14.0):
            self.window._add_average_position(position)

        self.assertEqual(self.window._measure_crosshairs, [])
        self.assertEqual(self.window._measure_items, [])
        self.window.btn_reciprocal_mode.setChecked(True)

        np.testing.assert_allclose(
            self.window.average_distances(),
            [0.25, 0.125],
        )
        self.assertIn(
            "reciprocal average=0.1875, standard deviation=0.0625",
            self.window.measurement_label.text(),
        )
        self.assertNotIn("axis average", self.window.measurement_label.text())
        self.assertNotIn("distances=4, 8", self.window.measurement_label.text())
        self.assertIn(
            "distances=0.25, 0.125",
            self.window.measurement_label.text(),
        )
        self.assertEqual(self.window.btn_reciprocal_mode.text(), "Reciprocal")
        self.assertEqual(self.window._measure_crosshairs, [])
        self.assertEqual(self.window._measure_items, [])

        self.window.btn_measure_avg.setChecked(False)
        self.assertEqual(len(self.window._measure_crosshairs), 2)

    def test_measurement_buttons_use_round_compact_labels(self) -> None:
        self.assertEqual(self.window.btn_set_scale.text(), "Scale")
        self.assertEqual(self.window.btn_reciprocal_mode.text(), "Direct")
        for button in (
            self.window.btn_measure,
            self.window.btn_measure_avg,
            self.window.btn_set_scale,
            self.window.btn_mark_distance,
            self.window.btn_reciprocal_mode,
            self.window.btn_clear_measurements,
            self.window.btn_style,
        ):
            self.assertIn("border-radius: 9px", button.styleSheet())
        mode_style = self.window.btn_reciprocal_mode.styleSheet()
        self.assertNotIn("#c62828", mode_style)
        self.assertNotIn("#2e7d32", mode_style)

    def test_reciprocal_mode_derives_then_accepts_direct_scale(self) -> None:
        self.window._add_measurement_point(1.0, 2.0)
        self.window._add_measurement_point(4.0, 6.0)
        self.window.calibrate_current_measurement(6.0, 12.0)
        self.assertEqual(self.window._scale_kind, "real")

        self.window.btn_reciprocal_mode.setChecked(True)
        self.assertEqual(
            self.window.btn_reciprocal_mode.text(),
            "Reciprocal",
        )
        self.assertAlmostEqual(
            self.window._reported_distance(3.0, "x"),
            1.0 / 6.0,
        )
        self.window.calibrate_current_measurement(0.5, 0.25)
        self.assertEqual(self.window._scale_kind, "reciprocal")
        self.assertAlmostEqual(
            self.window._reported_distance(3.0, "x"),
            0.5,
        )

        self.window.btn_reciprocal_mode.setChecked(False)
        self.assertEqual(self.window.btn_reciprocal_mode.text(), "Direct")
        self.assertAlmostEqual(
            self.window._reported_distance(3.0, "x"),
            2.0,
        )

    def test_measure_crosshairs_are_stationary_and_draggable(self) -> None:
        self.window.btn_measure.setChecked(True)
        self.assertEqual(len(self.window._measure_points_raw), 2)
        self.assertEqual(len(self.window._measure_crosshairs), 2)
        first_crosshair = self.window._measure_crosshairs[0]
        self.assertTrue(first_crosshair["vertical"].movable)
        self.assertTrue(first_crosshair["horizontal"].movable)
        self.assertTrue(first_crosshair["target"].movable)

        first_crosshair["target"].setPos(1.25, 3.5)
        self.assertAlmostEqual(
            self.window._measure_points_raw[0][0],
            1.25,
        )
        self.assertAlmostEqual(
            self.window._measure_points_raw[0][1],
            3.5,
        )
        self.assertAlmostEqual(first_crosshair["vertical"].value(), 1.25)
        self.assertAlmostEqual(first_crosshair["horizontal"].value(), 3.5)
        self.assertIn("Δx", self.window.measurement_label.text())

    def test_clear_measurements_keeps_active_distance_crosshairs(self) -> None:
        self.window.btn_measure.setChecked(True)
        first_before, second_before = self.window._measure_points_raw
        self.window.mark_distance(axis="x")
        self.assertEqual(len(self.window._marked_measurements_raw), 1)

        self.window.clear_measurements()

        self.assertEqual(self.window._marked_measurements_raw, [])
        self.assertEqual(
            self.window._measure_points_raw,
            [first_before, second_before],
        )
        self.assertEqual(len(self.window._measure_crosshairs), 2)
        self.assertTrue(self.window.btn_mark_distance.isEnabled())
        self.assertIn("Cursor 1", self.window.measurement_label.text())


if __name__ == "__main__":
    unittest.main()
