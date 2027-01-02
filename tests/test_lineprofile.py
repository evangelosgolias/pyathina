from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.theme import widget_role
from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtWidgets import QApplication, QDialog

from pyathina import graph_dialogs
from pyathina.lineprofile import (
    DistanceCalibrationDialog,
    LineCalibrationDialog,
    LineProfileWindow,
    scale_still_holds,
)
from tests.qt_cleanup import dispose


class ScaleHoldsTests(unittest.TestCase):
    def test_only_the_same_points_as_far_apart(self) -> None:
        # The whole span was compared: uneven steps made even under it kept it.
        before = np.array([0.0, 1.0, 2.0, 6.0, 10.0])
        for x, holds in (
            (before, True), (before + 700.0, True), (before[::-1], False), (-before, True), (before * 1.1, False),
            (np.linspace(20.0, 30.0, 5), False), (np.linspace(20.0, 10.0, 5), False), (np.arange(7.0), True),
        ):
            with self.subTest(x=x):
                self.assertIs(scale_still_holds(x, before), holds)
        times = 1.7e9 + 0.025 * np.arange(200)  # (each step rounded by 1e-7 s)
        self.assertTrue(scale_still_holds(times - 1.7e9, times))
        # Energies kept in single precision, or written with three decimals.
        for step in (0.05, 0.1, 0.152):
            single = np.float32(700.0 + step * np.arange(200))
            with self.subTest(step=step):
                self.assertTrue(scale_still_holds(single + np.float32(20.0), single))
                self.assertTrue(scale_still_holds(np.round(700.0 + step * np.arange(200), 3) + 20.0, single))
                self.assertFalse(scale_still_holds(700.0 + 1.001 * step * np.arange(200), single))
        self.assertTrue(scale_still_holds(np.array([0.0, np.nan, 2.0]), np.array([1.0, np.nan, 3.0])))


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
        dispose(self.window)

    def test_axis_scales_transform_curve_and_measurement(self) -> None:
        self.assertEqual(self.window.btn_save_profile.text(), "Save")
        self.assertEqual(self.window.btn_parameter_menu.text(), "Presets ▾")
        self.assertTrue(self.window.btn_measure_avg.isHidden())
        self.assertTrue(self.window.btn_set_scale.isHidden())
        self.assertFalse(self.window.btn_scale_line.isHidden())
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
        self.assertEqual(widget_role(self.window.btn_set_scale), "tool")

    def test_only_a_scaled_y_is_called_scaled(self) -> None:
        # Calibrate sets the distance along x alone; Δy = 30 of the signal
        # was called "Scaled Δy = 30".
        self.window.btn_measure.setChecked(True)
        self.window._measure_points_raw = [(1.0, 400.0), (1.5, 430.0)]
        self.window.calibrate_distance(2.0, "nm")
        text = self.window.measurement_label.text()
        self.assertIn("Scaled Δx = 2", text)
        self.assertIn("| Δy = 30", text)
        for axis in ("x", "y"):
            self.window.mark_distance(axis=axis)
        self.assertEqual(
            [item.toPlainText() for item in self.window._marked_measurement_items if hasattr(item, "toPlainText")],
            ["Scaled Δx = 2", "Δy = 30"],
        )
        self.window.calibrate_current_measurement(2.0, 3.0)  # as a z-profile's Scale
        self.assertIn("Scaled Δy = 3", self.window.measurement_label.text())

    def test_marked_distance_uses_four_significant_digits(self) -> None:
        self.window.btn_measure.setChecked(True)
        self.window._measure_points_raw = [(0.0, 0.0), (1.234567, 0.0)]
        self.window.mark_distance(axis="x")
        self.assertEqual(
            self.window._marked_measurement_items[1].toPlainText(),
            "Δx = 1.235",
        )

    def test_scale_dialogs_keep_and_take_small_numbers(self) -> None:
        # Δy of 1e-9 (a current in A) became 1e-6 when only Δx was typed.
        dialog = DistanceCalibrationDialog(4.0, 1.23456789e-9)
        self.addCleanup(dialog.close)
        self.assertEqual(dialog.distances(), (4.0, 1.23456789e-9))
        dialog.spin_x_distance.lineEdit().setText("8")
        dialog.spin_x_distance.interpretText()
        self.assertEqual(dialog.distances(), (8.0, 1.23456789e-9))
        dialog.spin_x_distance.lineEdit().setText("5e-9")
        dialog.spin_x_distance.interpretText()
        self.assertEqual(dialog.distances(), (5e-9, 1.23456789e-9))
        for typed, distance in (("5e-9", 5e-9), ("12.5", 12.5), ("0.0000000025", 2.5e-9)):
            with self.subTest(typed):
                dialog = LineCalibrationDialog(3.3e-8, "m")
                self.addCleanup(dialog.close)
                self.assertEqual(dialog.distance(), 3.3e-8)
                dialog.spin_distance.lineEdit().setText(typed)
                dialog.spin_distance.interpretText()
                self.assertEqual(dialog.distance(), distance)

    def test_spacing_disables_scale_and_mark_distance_actions(self) -> None:
        self.window.btn_measure.setChecked(True)
        self.assertTrue(self.window.btn_set_scale.isEnabled())
        self.assertTrue(self.window.btn_mark_distance.isEnabled())

        with patch("pyathina.lineprofile.DistanceCalibrationDialog") as dialog:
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
        self.assertFalse(self.window._profile_style_panel.chk_legend.isChecked())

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
        # sqrt((1 + 1) / 1) of 6 and 8, twice that of 12 and 16
        self.assertIn("axis average=7, standard deviation=1.41421", result)
        self.assertIn("scaled average=14, standard deviation=2.82843", result)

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
            "average of the reciprocals=0.1875, standard deviation=0.0883883",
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
        self.assertEqual(self.window.btn_set_scale.text(), "Calibrate")
        self.assertEqual(self.window.btn_reciprocal_mode.text(), "Reciprocal")
        self.assertFalse(self.window.btn_reciprocal_mode.isChecked())
        for button in (
            self.window.btn_measure,
            self.window.btn_measure_avg,
            self.window.btn_set_scale,
            self.window.btn_mark_distance,
            self.window.btn_reciprocal_mode,
            self.window.btn_clear_measurements,
            self.window.btn_style,
        ):
            self.assertIn("border-radius: 7px", button.styleSheet())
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
        self.assertFalse(self.window.btn_reciprocal_mode.isChecked())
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

    def _assert_not_on_plot(self, items) -> None:
        plot_items = self.window.plot_widget.getPlotItem().items
        for item in items:
            self.assertNotIn(item, plot_items)

    def test_clear_removes_marks_and_puts_cursors_back_in_view(self) -> None:
        self.window.btn_measure.setChecked(True)
        start = list(self.window._measure_points_raw)
        self.window.mark_distance(axis="x")
        marks = list(self.window._marked_measurement_items)
        self.window._move_crosshair(1, 40.0, 90.0)  # far outside the data

        self.window.btn_clear_measurements.click()

        self.assertEqual(self.window._marked_measurements_raw, [])
        self.assertEqual(self.window._marked_measurement_items, [])
        self._assert_not_on_plot(marks)
        self.assertEqual(self.window._measure_points_raw, start)
        self.assertEqual(len(self.window._measure_crosshairs), 2)
        self.assertTrue(self.window.btn_mark_distance.isEnabled())
        self.assertIn("Cursor 1", self.window.measurement_label.text())

    def test_clear_removes_spacing_lines_while_spacing_is_on(self) -> None:
        self.window.btn_measure_avg.setChecked(True)
        # Spacing switches Measure on as well.
        self.assertTrue(self.window.btn_measure.isChecked())
        for position in (0.5, 1.5, 3.0):
            self.window._add_average_position(position)
        spacing_lines = list(self.window._average_items)
        self.assertEqual(len(spacing_lines), 3)

        self.window.btn_clear_measurements.click()

        self.assertEqual(self.window._average_positions_raw, [])
        self.assertEqual(self.window._average_items, [])
        self._assert_not_on_plot(spacing_lines)
        # Still in Spacing: no cursors, and clicks start a new series.
        self.assertEqual(self.window._measure_crosshairs, [])
        self.assertIn(
            "click consecutive x positions",
            self.window.measurement_label.text(),
        )
        self.window._add_average_position(2.0)
        self.assertEqual(len(self.window._average_items), 1)
        self.window.btn_measure_avg.setChecked(False)
        self.assertEqual(len(self.window._measure_crosshairs), 2)

    def test_clear_removes_spacing_lines_after_spacing_is_finished(
        self,
    ) -> None:
        self.window.btn_measure_avg.setChecked(True)
        for position in (0.5, 1.5, 3.0):
            self.window._add_average_position(position)
        self.window.btn_measure_avg.setChecked(False)
        # The finished series stays on show, with the Measure cursors.
        self.assertTrue(self.window.btn_measure.isChecked())
        spacing_lines = list(self.window._average_items)
        self.assertEqual(len(spacing_lines), 3)

        self.window.btn_clear_measurements.click()

        self.assertEqual(self.window._average_positions_raw, [])
        self.assertEqual(self.window._average_items, [])
        self._assert_not_on_plot(spacing_lines)
        self.assertEqual(len(self.window._measure_crosshairs), 2)
        self.assertIn("Cursor 1", self.window.measurement_label.text())

    def test_clear_removes_the_scale_label_and_keeps_the_calibration(
        self,
    ) -> None:
        self.window.btn_measure.setChecked(True)
        self.window.calibrate_current_measurement(2.0, 1.0)
        self.window.show_scale_annotation()
        label_items = list(self.window._scale_annotation_items)
        self.assertEqual(len(label_items), 2)
        x_scale = self.window.x_scale()

        self.window.btn_clear_measurements.click()

        self.assertEqual(self.window._scale_annotation_items, [])
        self.assertIsNone(self.window._scale_annotation_raw)
        self._assert_not_on_plot(label_items)
        self.assertIsNotNone(self.window._scale_kind)
        self.assertEqual(self.window.x_scale(), x_scale)

    def test_measurement_overlays_do_not_widen_autoscale(self) -> None:
        self.window.btn_measure.setChecked(True)
        self.window.mark_distance(axis="x")
        self.window._move_crosshair(1, 40.0, 90.0)
        self.window.btn_measure_avg.setChecked(True)
        for position in (0.5, 25.0):
            self.window._add_average_position(position)
        self.window.btn_measure_avg.setChecked(False)

        # A shorter profile, as from a new line on the image.
        self.window.set_profile(
            np.linspace(0.0, 2.0, 5),
            np.linspace(1.0, 3.0, 5),
            0.0,
            "test",
            ((0.0, 0.0), (2.0, 0.0)),
            1,
        )

        (x_low, x_high), (y_low, y_high) = (
            self.window.plot_widget.getViewBox().viewRange()
        )
        self.assertGreater(x_low, -0.5)
        self.assertLess(x_high, 2.5)
        self.assertGreater(y_low, 0.5)
        self.assertLess(y_high, 3.5)


class LineCalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.window = LineProfileWindow()
        self.window.set_profile(
            np.linspace(0.0, 10.0, 11),
            np.linspace(0.0, 1.0, 11),
            0.0,
            "test",
            ((0.0, 0.0), (10.0, 0.0)),
            1,
        )

    def tearDown(self) -> None:
        dispose(self.window)

    def test_calibrate_uses_profile_cursors_and_second_press_resets(self) -> None:
        window = self.window
        bottom = window.plot_widget.getAxis("bottom")
        window.btn_measure.setChecked(True)
        self.assertFalse(window.btn_set_scale.isHidden())
        window._measure_points_raw = [(2.0, 0.0), (6.0, 0.0)]

        with patch("pyathina.lineprofile.LineCalibrationDialog") as dialog_type:
            dialog = dialog_type.return_value
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.distance.return_value = 100.0
            dialog.unit.return_value = "nm"
            window.btn_set_scale.click()

        self.assertTrue(window.is_calibrated())
        self.assertEqual(window.x_scale(), 25.0)
        self.assertEqual(bottom.scale, 25.0)
        self.assertEqual(bottom.labelText, "calibrated distance (nm)")
        self.assertEqual(widget_role(window.btn_set_scale), "tool_on")
        self.assertNotEqual(widget_role(window.btn_scale_line), "tool_on")
        self.assertIn("cursor distance = 100 nm", window.scale_status_label.text())
        np.testing.assert_allclose(window.curve.xData, np.linspace(0, 10, 11))
        self.assertIn("x=50", window.measurement_label.text())

        window.btn_set_scale.click()
        self.assertFalse(window.is_calibrated())
        self.assertEqual(bottom.scale, 1.0)
        self.assertEqual(bottom.labelText, "distance")
        self.assertNotEqual(widget_role(window.btn_set_scale), "tool_on")

    def test_measure_reads_values_on_log_axes(self) -> None:
        window = self.window
        x = np.linspace(1.0, 100.0, 100)
        window.set_profile(x, x**2, 0.0, "test", ((0.0, 0.0), (99.0, 0.0)), 1)
        plot = window.plot_widget.getPlotItem()
        plot.setLogMode(x=True, y=True)
        self.app.processEvents()
        window.btn_measure.setChecked(True)
        # Dragged to where 10 and 50 are drawn (the view holds log10).
        window._move_crosshair(0, 1.0, 2.0)
        window._move_crosshair(1, float(np.log10(50.0)), float(np.log10(2500.0)))
        np.testing.assert_allclose(window._measure_points_raw, [(10.0, 100.0), (50.0, 2500.0)])
        text = window.measurement_label.text()
        self.assertIn("x=10,", text)
        self.assertIn("x=50,", text)
        self.assertIn("Δx = 40", text)
        self.assertIn("Δy = 2400", text)
        # The lines sit at log10 of the values; the dashed guide is a curve
        # of the values, which pyqtgraph puts on the log axes.
        self.assertAlmostEqual(window._measure_crosshairs[1]["vertical"].value(), np.log10(50.0))
        np.testing.assert_allclose(window._measure_guides[0].xData, [10.0, 50.0])
        window.calibrate_distance(400.0, "nm")
        self.assertAlmostEqual(window.x_scale(), 10.0)
        window.mark_distance(axis="x")
        label = window._marked_measurement_items[1]
        self.assertAlmostEqual(label.pos().x(), np.log10(50.0))
        # Log axes off: everything stays on its values.
        plot.setLogMode(x=False, y=False)
        self.app.processEvents()
        self.assertAlmostEqual(window._measure_crosshairs[1]["vertical"].value(), 50.0)
        self.assertAlmostEqual(window._marked_measurement_items[1].pos().x(), 50.0)
        np.testing.assert_allclose(window._measure_points_raw, [(10.0, 100.0), (50.0, 2500.0)])

    def test_spacing_reads_values_on_log_axes(self) -> None:
        window = self.window
        x = np.linspace(1.0, 100.0, 100)
        window.set_profile(x, x, 0.0, "test", ((0.0, 0.0), (99.0, 0.0)), 1)
        window.plot_widget.getPlotItem().setLogMode(x=True, y=False)
        self.app.processEvents()
        window.btn_measure_avg.setChecked(True)
        for value in (10.0, 30.0, 70.0):
            window._add_average_position(float(np.log10(value)))
        np.testing.assert_allclose(window.average_axis_distances(), [20.0, 40.0])
        self.assertAlmostEqual(window._average_items[2].value(), np.log10(70.0))

    def test_scale_uses_the_image_line_length(self) -> None:
        window = self.window
        bottom = window.plot_widget.getAxis("bottom")
        with patch("pyathina.lineprofile.LineCalibrationDialog") as dialog_type:
            dialog = dialog_type.return_value
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.distance.return_value = 2.0
            dialog.unit.return_value = "µm"
            window.btn_scale_line.click()
            # Prefilled with the natural line length (10).
            self.assertAlmostEqual(dialog_type.call_args.args[0], 10.0)

        self.assertEqual(window.x_scale(), 0.2)
        self.assertEqual(bottom.labelText, "calibrated distance (µm)")
        self.assertEqual(widget_role(window.btn_scale_line), "tool_on")
        self.assertNotEqual(widget_role(window.btn_set_scale), "tool_on")
        self.assertIn("line length = 2 µm", window.scale_status_label.text())
        # Survives a new profile from the same image.
        window.set_profile(
            np.linspace(0.0, 5.0, 6), np.zeros(6), 0.0, "test",
            ((0.0, 0.0), (5.0, 0.0)), 1,
        )
        self.assertEqual(bottom.scale, 0.2)

        window.btn_scale_line.click()
        self.assertFalse(window.is_calibrated())
        self.assertEqual(bottom.scale, 1.0)
        self.assertNotEqual(widget_role(window.btn_scale_line), "tool_on")

    def test_scale_and_calibrate_ask_for_real_lengths_with_reciprocal_on(self) -> None:
        # The line of 10 px is 100 nm, so the cursors, 2 px apart, are at 20 nm
        # and 0.05 1/nm; set with Reciprocal on, the two changed places.
        window = self.window
        window.btn_measure.setChecked(True)
        window._move_crosshair(0, 1.0, 2.0)
        window._move_crosshair(1, 3.0, 2.0)
        offered = []

        def answer(value):
            def accept(dialog):
                offered.append(dialog.distance())
                dialog.spin_distance.setValue(value)
                dialog.edit_unit.setText("nm")
                return QDialog.DialogCode.Accepted
            return accept

        for button, length in ((window.btn_scale_line, 100.0), (window.btn_calibrate, 20.0)):
            with self.subTest(button.text()):
                window.reset_scale()
                window.btn_reciprocal_mode.setChecked(True)
                with patch.object(LineCalibrationDialog, "exec", answer(length)):
                    button.click()
                self.assertIn("Reciprocal Δx = 0.05", window.measurement_label.text())
                window.btn_reciprocal_mode.setChecked(False)
                self.assertIn("Scaled Δx = 20", window.measurement_label.text())
        self.assertEqual(offered, [10.0, 2.0])  # the distances as they are

        # An experiment saved with such a scale opens with the right one.
        state = {**window.scale_state(), "kind": "reciprocal"}
        window.restore_scale_state(state)
        self.assertIn("Scaled Δx = 20", window.measurement_label.text())

    def test_a_scale_is_not_kept_for_another_image(self) -> None:
        # Its pixels (or a 10 µm line of its own) took the scale set before.
        window = self.window
        bottom = window.plot_widget.getAxis("bottom")

        def show(item_id, x_label="distance (px)") -> None:
            source = {"item_id": item_id, "name": item_id}
            window.set_profile(
                np.linspace(0.0, 10.0, 11), np.zeros(11), 0.0, item_id,
                ((0.0, 0.0), (10.0, 0.0)), 1,
                x_label=x_label, analysis_metadata={"source": source},
            )

        show("a")
        window.scale_to_line_length(2.0, "µm")
        show("a")  # the line moved
        self.assertEqual((bottom.scale, bottom.labelText), (0.2, "calibrated distance (µm)"))
        show("b")
        self.assertFalse(window.is_calibrated())
        self.assertEqual((bottom.scale, bottom.labelText), (1.0, "distance (px)"))
        window.scale_to_line_length(2.0, "µm")
        show("b", "distance (nm)")  # Set dataset scaling gave it a unit
        self.assertEqual((bottom.scale, bottom.labelText), (1.0, "distance (nm)"))

    def test_cancelled_dialog_keeps_natural_scale(self) -> None:
        window = self.window
        with patch("pyathina.lineprofile.LineCalibrationDialog") as dialog_type:
            dialog_type.return_value.exec.return_value = QDialog.DialogCode.Rejected
            window.btn_scale_line.click()
        self.assertFalse(window.is_calibrated())
        self.assertEqual(window.x_scale(), 1.0)

    def _wave(self, **options):
        """64 points, a wave of 8 points, 1 point = 0.25 µm by Scale."""
        graph_dialogs.install()  # as the main window does
        window, x = self.window, np.arange(64.0)
        y = 100 + 50 * np.sin(2 * np.pi * x / 8)
        window.set_profile(x, y, 0.0, "test", ((0.0, 0.0), (63.0, 0.0)), 1, x_label="distance (px)")
        window.scale_to_line_length(15.75, "µm")
        for name, on in options.items():
            getattr(window.plot_widget.getPlotItem().ctrl, name).setChecked(on)
        x, y = window.curve.getData()
        return window, np.asarray(x), np.asarray(y)

    def test_plot_options_of_a_scaled_profile_have_their_own_numbers(self) -> None:
        window, x, y = self._wave(fftCheck=True)
        peak = x[1 + np.argmax(y[1:])]
        axes = [window.plot_widget.getAxis(name) for name in ("bottom", "left")]
        self.assertAlmostEqual(peak * axes[0].scale, 0.5)  # per µm: a wave is 2 µm long
        self.assertEqual(axes[1].scale, 1.0)
        window, _x, y = self._wave(fftCheck=False, derivativeCheck=True)
        self.assertEqual((axes[0].scale, axes[1].scale), (0.25, 4.0))
        self.assertAlmostEqual(y.max() * axes[1].scale, 50 * np.sin(np.pi / 4) / 0.25)
        self._wave(derivativeCheck=False, phasemapCheck=True)  # the signal along x
        self.assertEqual((axes[0].scale, axes[1].scale), (1.0, 4.0))
        self._wave(phasemapCheck=False)
        self.assertEqual((axes[0].scale, axes[1].scale), (0.25, 1.0))
        window.plot_widget.getPlotItem().ctrl.fftCheck.setChecked(True)
        window.reset_scale()
        self.assertEqual((axes[0].scale, axes[1].scale), (1.0, 1.0))

    def test_measurements_and_copied_values_with_plot_options_on(self) -> None:
        window, _x, _y = self._wave()
        before = window.profile_values_text()
        self._wave(fftCheck=True)
        # Copy values copies the profile itself, whatever the graph draws of it.
        self.assertEqual(window.profile_values_text(), before)
        window.btn_measure.setChecked(True)
        window._measure_points_raw = [(0.125, 0.0), (0.25, 2.0)]
        self.assertEqual(window._displayed_cursor_points(), [(0.5, 0.0), (1.0, 2.0)])
        self.assertEqual(window._reported_distance(0.125, "x"), 0.5)
        window.reset_scale()
        with patch("pyathina.lineprofile.LineCalibrationDialog") as dialog_type:
            window.btn_set_scale.click()  # the cursors are on frequencies
            dialog_type.assert_not_called()
        self.assertIn("no distances", window.measurement_label.text())
        self._wave(fftCheck=False, derivativeCheck=True)
        self.assertEqual(window._displayed_cursor_points(), [(0.03125, 0.0), (0.0625, 8.0)])
        self.assertEqual(window._reported_distance(2.0, "y"), 8.0)

    def test_the_log_axis_of_a_scaled_profile_has_its_ticks(self) -> None:
        window, _x, _y = self._wave()
        axis = window.plot_widget.getAxis("bottom")
        window.plot_widget.getPlotItem().ctrl.logXCheck.setChecked(True)
        values = [value for _spacing, level in axis.tickValues(0.0, np.log10(63.0), 500) for value in level]
        shown = sorted(set(np.round(10 ** np.array(values) * 0.25, 9)))
        np.testing.assert_allclose(shown, [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, *range(1, 11)])


if __name__ == "__main__":
    unittest.main()
