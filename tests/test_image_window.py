"""Tests of image windows, through the main window."""

from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QElapsedTimer, QEvent, QEventLoop, QPoint, QPointF, QRect, QRectF, QSize, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import (
    QApplication,
    QDialog,
    QInputDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QWidget,
)

from pyathina.analysis import analysis_tag
from pyathina.app_image_views import IMAGE_DISPLAY_DEFAULTS_SETTINGS_KEY
from pyathina.experiment import SAVED_ROI_VIEW_METADATA_KEY
from pyathina.lineslice import LineSliceWindow
from pyathina.measurement_marks import MEASUREMENT_METADATA_KEY
from pyathina.models import ImageStack
from pyathina.theme import widget_role
from pyathina.ui_features import FlowLayout
from pyathina.viewer import HistogramLevelControls
from pyathina.workspace import RegionStatisticsDialog
from pyathina.xmcd import InteractiveXMCDWindow
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose
from tests.settled import settle


def _pixel_aspect(display) -> float:
    """Screen length of one x unit relative to that of one y unit."""
    plot = display.viewer.plot.vb.sceneBoundingRect()
    (x0, x1), (y0, y1) = display.viewer.plot.vb.viewRange()
    return (plot.width() / (x1 - x0)) / (plot.height() / (y1 - y0))



class ImageWindowTests(MainWindowTestCase):
    """Image windows: aspect and tight fit, contrast and the histogram, the
    marquee and ROIs, saved and linked views, measurements and the scale
    bar, export, and layers."""

    def test_image_measurement_handles_clamp_to_visible_edge_without_moving(self) -> None:
        stack = ImageStack(
            np.zeros((1, 101, 101)),
            name="edge-measure",
        ).with_linear_axis_ranges(
            x_range=(0.0, 100.0),
            y_range=(0.0, 100.0),
        )
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.start_measurement("distance")
        display.viewer.measurement_targets[0].setPos(80.0, 80.0)
        display.viewer.plot.setXRange(0.0, 10.0, padding=0.0)
        display.viewer.plot.setYRange(0.0, 10.0, padding=0.0)
        self.app.processEvents()

        self.assertEqual(display.viewer.measurement_points()[0], (80.0, 80.0))
        target = display.viewer.measurement_targets[0]
        self.assertLessEqual(float(target.pos().x()), 10.0)
        self.assertLessEqual(float(target.pos().y()), 10.0)
        self.assertGreaterEqual(float(target.pos().x()), 0.0)
        self.assertGreaterEqual(float(target.pos().y()), 0.0)

    def test_graph_linked_window_geometry_avoids_source_display(self) -> None:
        available = QRect(0, 0, 1000, 700)
        window_size = QSize(260, 240)

        display = QRect(100, 80, 420, 300)
        rect = self.window._sidecar_rect_for_frame(
            display_frame=display,
            available=available,
            window_size=window_size,
        )
        self.assertGreaterEqual(rect.left(), display.right() + 10)
        self.assertFalse(rect.intersects(display))

        display = QRect(720, 80, 260, 300)
        rect = self.window._sidecar_rect_for_frame(
            display_frame=display,
            available=available,
            window_size=window_size,
        )
        self.assertLessEqual(rect.right(), display.left() - 10)
        self.assertFalse(rect.intersects(display))

        display = QRect(120, 40, 760, 300)
        rect = self.window._sidecar_rect_for_frame(
            display_frame=display,
            available=available,
            window_size=window_size,
        )
        self.assertGreaterEqual(rect.top(), display.bottom() + 10)
        self.assertFalse(rect.intersects(display))

    def test_displayed_image_window_starts_on_known_screen(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 12, 14)), name="placed-display")
        )

        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.app.processEvents()

        screen = display.screen() or QApplication.primaryScreen()
        self.assertIsNotNone(screen)
        available = screen.availableGeometry().adjusted(12, 12, -12, -12)
        frame = display.frameGeometry()
        self.assertGreaterEqual(frame.left(), available.left())
        self.assertGreaterEqual(frame.top(), available.top())
        self.assertLessEqual(frame.right(), available.right())
        self.assertLessEqual(frame.bottom(), available.bottom())

    def test_measurement_window_saves_angle_undo_and_clear(self) -> None:
        from PyQt6.QtWidgets import QMessageBox

        stack = ImageStack(np.zeros((1, 11, 11)), name="marked").with_linear_axis_ranges(
            x_range=(0.0, 10.0),
            y_range=(0.0, 10.0),
            axis_units={"x": "um", "y": "um"},
        )
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        self.window.start_active_measurement("distance")
        report = display.measurement_report
        self.assertTrue(report.btn_save.isEnabled())
        self.assertFalse(report.btn_undo.isEnabled())
        first, second, corner = display.viewer.measurement_targets
        first.setPos(1.0, 2.0)
        second.setPos(4.0, 6.0)

        report.btn_save.click()
        records = self.window.experiment.get(item_id).metadata[MEASUREMENT_METADATA_KEY]
        self.assertEqual([record["type"] for record in records], ["distance"])
        self.assertIn("5", records[0]["label"])
        self.assertTrue(report.btn_undo.isEnabled())

        # Angle: a toggle that adds the corner cursor; Save stores the angle.
        report.btn_angle.click()
        self.assertTrue(report.btn_angle.isChecked())
        self.assertTrue(corner.isVisible())
        self.assertTrue(self.window.processing.btn_measure_angle.isChecked())
        corner.setPos(1.0, 6.0)
        report.btn_save.click()
        records = self.window.experiment.get(item_id).metadata[MEASUREMENT_METADATA_KEY]
        self.assertEqual([record["type"] for record in records], ["distance", "angle"])
        self.assertIn("90°", records[1]["label"])
        report.btn_angle.click()
        self.assertFalse(corner.isVisible())
        self.assertTrue(self.window.processing.btn_measure_distance.isChecked())

        report.btn_undo.click()
        records = self.window.experiment.get(item_id).metadata[MEASUREMENT_METADATA_KEY]
        self.assertEqual([record["type"] for record in records], ["distance"])

        with patch.object(
            QMessageBox, "question", return_value=QMessageBox.StandardButton.Cancel
        ):
            report.btn_clear.click()
        self.assertEqual(len(display.measurement_marks()), 1)
        with patch.object(
            QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes
        ):
            report.btn_clear.click()
        self.assertEqual(display.measurement_marks(), [])
        self.assertEqual(
            self.window.experiment.get(item_id).metadata[MEASUREMENT_METADATA_KEY], []
        )
        self.assertFalse(report.btn_clear.isEnabled())
        report.close()

    def test_distance_label_follows_the_line_on_screen(self) -> None:
        stack = ImageStack(np.zeros((1, 11, 21)), name="tilted").with_linear_axis_ranges(
            x_range=(0.0, 20.0), y_range=(0.0, 10.0)
        )
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        from pyathina.measurement_marks import mark_to_drawing

        display.viewer.drawing_layer.add_record(mark_to_drawing(
            {"id": "a", "type": "distance", "points": [[2.0, 2.0], [12.0, 8.0]]}
        ))
        QApplication.processEvents()
        mark = display.viewer.drawing_layer.item("a")
        view = display.viewer.plot.vb
        start = view.mapViewToScene(QPointF(2.0, 2.0))
        end = view.mapViewToScene(QPointF(12.0, 8.0))
        import math

        expected = math.degrees(math.atan2(end.y() - start.y(), end.x() - start.x()))
        if abs(expected) > 90:
            expected -= math.copysign(180, expected)
        self.assertAlmostEqual(mark.label_angle(), expected, delta=0.5)
        self.assertLess(abs(mark.label_angle()), 90)  # upright text
        self.assertEqual(mark.label_text(), "D = 11.6619 px")

    def test_image_measurements_scale_reciprocal_angle_and_persist(
        self,
    ) -> None:
        stack = ImageStack(
            np.zeros((1, 11, 11)),
            name="measured",
        ).with_linear_axis_ranges(
            x_range=(0.0, 10.0),
            y_range=(0.0, 10.0),
            axis_units={"x": "um", "y": "um"},
        )
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)

        self.assertFalse(self.window.processing.btn_mark_distance.isEnabled())
        self.window.processing.btn_measure_distance.click()
        self.assertTrue(
            self.window.processing.btn_measure_distance.isChecked()
        )
        self.assertTrue(
            self.window.processing.btn_mark_angle.isEnabled()
        )
        self.assertTrue(self.window.processing.btn_mark_distance.isEnabled())
        report_pos = QPoint(123, 157)
        display.measurement_report.move(report_pos)
        self.window.start_active_measurement("distance")
        self.assertTrue(
            self.window.processing.btn_measure_distance.isChecked()
        )
        self.assertEqual(display.measurement_report.pos(), report_pos)
        first, second, corner = display.viewer.measurement_targets
        first.setPos(1.0, 2.0)
        second.setPos(4.0, 6.0)
        position_report = display.measurement_report.lbl_positions.text()
        self.assertIn("Cursor 1", position_report)
        self.assertIn("x=1", position_report)
        self.assertIn("y=2", position_report)
        self.assertIn("#d32f2f", position_report)
        self.assertIn("Cursor 2", position_report)
        self.assertIn("x=4", position_report)
        self.assertIn("y=6", position_report)
        self.assertIn("#1976d2", position_report)
        values = display.measurement_values()
        self.assertEqual(values["raw_dx"], 3.0)
        self.assertEqual(values["raw_dy"], 4.0)
        self.assertEqual(values["raw_distance"], 5.0)
        report_text = display.measurement_report.lbl_values.text()
        self.assertLess(
            report_text.index("distance = 5"),
            report_text.index("Δx = 3"),
        )
        display.measurement_report.close()
        self.assertFalse(first.isVisible())
        self.assertFalse(second.isVisible())
        self.window.processing.btn_measure_distance.click()
        self.assertTrue(
            self.window.processing.btn_measure_distance.isChecked()
        )
        self.window.processing.btn_measure_distance.click()
        self.assertFalse(
            self.window.processing.btn_measure_distance.isChecked()
        )
        self.assertFalse(first.isVisible())
        self.window.start_active_measurement("distance")
        self.assertTrue(
            self.window.processing.btn_measure_distance.isChecked()
        )
        first.setPos(1.0, 2.0)
        second.setPos(4.0, 6.0)
        with patch.object(
            QApplication,
            "keyboardModifiers",
            return_value=Qt.KeyboardModifier.ShiftModifier,
        ):
            first.setPos(2.0, 3.0)
        self.assertEqual(tuple(second.pos()), (5.0, 7.0))
        first.setPos(1.0, 2.0)
        second.setPos(4.0, 6.0)

        display.set_measurement_scale(10.0)
        values = display.measurement_values()
        self.assertEqual(values["scaled_distance"], 10.0)
        # 5 um that were set to 10: of what is not said, so not "10 um".
        report = display.measurement_report.lbl_values.text()
        self.assertIn("distance = 5 um\n", report)
        self.assertIn("D distance = 10\n", report)
        self.assertEqual(display.measurement_label("distance"), "D = 10")
        display.set_measurement_reciprocal(True, two_pi=False)
        self.assertAlmostEqual(
            display.measurement_values()["reciprocal_distance"],
            0.1,
        )
        display.set_measurement_reciprocal(True, two_pi=True)
        self.assertAlmostEqual(
            display.measurement_values()["reciprocal_distance"],
            2.0 * np.pi / 10.0,
        )

        self.window.processing.btn_measure_angle.click()
        first.setPos(2.0, 1.0)
        second.setPos(1.0, 2.0)
        corner.setPos(1.0, 1.0)
        self.assertAlmostEqual(
            display.measurement_values()["angle_degrees"],
            90.0,
        )
        self.window.processing.btn_mark_angle.click()

        records = self.window.experiment.get(
            item_id
        ).stack.data_array.attrs[MEASUREMENT_METADATA_KEY]
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["type"], "angle")
        self.assertEqual(records[0]["note"], "")
        self.assertIn("90", records[0]["label"])
        layer = display.viewer.drawing_layer
        mark = layer.item(records[0]["id"])
        self.assertIsNotNone(mark)
        # Without the drawing tools a click on the mark is the image's.
        click_event = MagicMock()
        mark.mouseClickEvent(click_event)
        click_event.ignore.assert_called_once()
        # Edit opens the drawing tools: marks select and relabel there.
        self.window.processing.btn_edit_measurement_markings.click()
        self.assertTrue(layer.is_active())
        self.assertEqual(layer.tool(), "select")
        with patch.object(
            QInputDialog,
            "getText",
            return_value=("A", True),
        ):
            layer.edit_object(records[0]["id"])
        records = self.window.experiment.get(
            item_id
        ).stack.data_array.attrs[MEASUREMENT_METADATA_KEY]
        self.assertEqual(records[0]["name"], "A")
        self.assertEqual(records[0]["note"], "")
        self.assertTrue(records[0]["label"].startswith("A ="))
        self.window.processing.btn_edit_measurement_markings.click()
        self.assertFalse(layer.is_active())

        display.close()
        self.app.processEvents()
        self.window.display_experiment_item(item_id)
        reopened = self.window.stack_display_windows[item_id]
        layer = reopened.viewer.drawing_layer
        self.assertIsNotNone(layer.item(records[0]["id"]))
        self.assertEqual(
            layer.item(records[0]["id"]).label_text(), records[0]["label"]
        )
        layer.select([records[0]["id"]])
        self.assertTrue(layer.delete_selected())
        self.assertEqual(
            self.window.experiment.get(item_id).stack.data_array.attrs[
                MEASUREMENT_METADATA_KEY
            ],
            [],
        )

    def test_scale_bar_tracks_view_and_persists(self) -> None:
        from pyathina.drawing import DRAWING_METADATA_KEY

        stack = ImageStack(
            np.zeros((1, 11, 11)),
            name="calibrated",
        ).with_linear_axis_ranges(
            x_range=(0.0, 10.0),
            y_range=(0.0, 10.0),
            axis_units={"x": "um", "y": "um"},
        )
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        self.window.run_command("drawing_tools")
        layer = display.viewer.drawing_layer

        with patch.object(
            QInputDialog,
            "getDouble",
            return_value=(2.0, True),
        ):
            self.window.drawing_palette.btn_add_scale_bar.click()

        [record] = layer.records()
        item = layer.item(record["id"])
        self.assertEqual(item.label(), "2 um")

        def length_in_data() -> float:
            vb = display.viewer.plot.vb
            left, right = (vb.mapToView(point) for point in item.handle_points())
            self.assertAlmostEqual(float(left.y()), float(right.y()))
            return float(right.x() - left.x())

        self.assertAlmostEqual(length_in_data(), 2.0)
        [saved] = self.window.experiment.get(
            item_id
        ).stack.data_array.attrs[DRAWING_METADATA_KEY]
        self.assertEqual((saved["kind"], saved["length"]), ("scalebar", 2.0))

        # Zooming: the same length in data, the same place in the window.
        right = item.handle_points()[1]
        display.viewer.plot.vb.setRange(
            xRange=(2.0, 6.0),
            yRange=(1.0, 5.0),
            padding=0.0,
        )
        self.app.processEvents()
        self.assertAlmostEqual(length_in_data(), 2.0)
        self.assertAlmostEqual(item.handle_points()[1].x(), right.x(), delta=1.0)

        # Reopened, the dataset shows it again.
        display.close()
        self.app.processEvents()
        self.window.display_experiment_item(item_id)
        reopened = self.window.stack_display_windows[item_id]
        [record] = reopened.viewer.drawing_layer.records()
        self.assertEqual((record["kind"], record["length"]), ("scalebar", 2.0))

    def test_image_wheel_changes_layer_and_shift_reserves_zoom(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((4, 8, 9)), name="wheel-stack")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.set_frame(1)

        layer_event = MagicMock()
        layer_event.type.return_value = QEvent.Type.Wheel
        layer_event.modifiers.return_value = Qt.KeyboardModifier.NoModifier
        layer_event.angleDelta.return_value = QPoint(0, 120)
        layer_event.pixelDelta.return_value = QPoint()

        consumed = display.viewer.eventFilter(
            display.viewer.viewport(),
            layer_event,
        )

        self.assertTrue(consumed)
        self.assertEqual(display.current_index, 2)
        self.assertEqual(display.slider.value(), 2)
        layer_event.accept.assert_called_once()

        zoom_event = MagicMock()
        zoom_event.type.return_value = QEvent.Type.Wheel
        zoom_event.modifiers.return_value = (
            Qt.KeyboardModifier.ShiftModifier
        )

        consumed = display.viewer.eventFilter(
            display.viewer.viewport(),
            zoom_event,
        )

        self.assertFalse(consumed)
        self.assertEqual(display.current_index, 2)
        zoom_event.accept.assert_not_called()

    def test_same_dataset_can_open_in_multiple_independent_graphs(
        self,
    ) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((3, 10, 12)), name="multiple-graphs")
        )
        self.window.display_experiment_item(item_id)
        first = self.window.stack_display_windows[item_id]
        first.set_frame(1)
        self.window.display_experiment_item(item_id)
        second = next(
            window
            for window in self.window.additional_stack_display_windows.values()
            if window.item_id == item_id
        )
        second.set_frame(2)

        self.assertIsNot(first, second)
        self.assertEqual(first.current_index, 1)
        self.assertEqual(second.current_index, 2)
        self.window._set_active_window(item_id, first)
        self.assertIs(
            self.window._active_context()[1],
            first,
        )
        self.window._set_active_window(item_id, second)
        self.assertIs(
            self.window._active_context()[1],
            second,
        )

        first.close()
        self.app.processEvents()
        self.assertIs(
            self.window.stack_display_windows[item_id],
            second,
        )
        self.assertEqual(len(self.window._stack_displays_for_item(item_id)), 1)

    def _two_windows_of_a_stack(self, name: str):
        """A stack whose layers are 10, 20, 30 and 40 throughout, in two
        windows: the first on layer 0, the second, in front, on layer 2."""
        data = np.ones((4, 10, 10)) * np.arange(10.0, 50.0, 10.0)[:, None, None]
        item_id = self.window.add_stack_to_experiment(ImageStack(data, name=name))
        first = self.window.display_experiment_item(item_id)
        second = self.window.display_experiment_item(item_id)
        second.set_frame(2)
        self.window._set_active_window(item_id, second)
        return item_id, first, second

    def test_the_menus_of_a_window_work_on_that_window(self) -> None:
        # With two windows of a stack those of the second took the layer, the
        # ROI and the view of the first (2026-12-13). On the Mac a right-click
        # does not bring a window to the front: here the first one is.
        item_id, first, second = self._two_windows_of_a_stack("two-windows")
        self.window._set_active_window(item_id, first)
        marquee = second.viewer.marquee

        marquee.set_marquee(QRectF(1.0, 1.0, 5.0, 4.0))
        with patch("pyathina.app_regions.RegionStatisticsDialog") as dialog:
            self._trigger(marquee.build_menu(), "ROI stats")
        text, parent = dialog.call_args[0]
        self.assertIn("layer = 2", text)
        self.assertRegex(text, r"V_avg\s+= 30\n")
        self.assertIs(parent, second)

        marquee.set_marquee(QRectF(1.0, 1.0, 5.0, 4.0))
        self._trigger(marquee.build_menu(), "Save ROI")
        self.assertTrue(second.viewer.has_roi())
        self.assertFalse(first.viewer.has_roi())
        self._trigger(second.viewer.build_roi_menu(), "Z-profile")
        np.testing.assert_array_equal(
            self.window.z_profile_window._y, [10.0, 20.0, 30.0, 40.0]
        )
        self.assertIs(self.window._active_context()[1], second)

        self.window._set_active_window(item_id, second)
        self._trigger(first.viewer.plot.vb.menu, "Apply saved ROI")
        np.testing.assert_allclose(
            first.viewer.get_roi_bounds(), [1.0, 1.0, 5.0, 4.0], atol=1e-6
        )

        first.viewer.plot.vb.setRange(xRange=(6.0, 9.0), yRange=(6.0, 9.0), padding=0.0)
        second.viewer.plot.vb.setRange(xRange=(1.0, 4.0), yRange=(2.0, 5.0), padding=0.0)
        self.window._set_active_window(item_id, first)
        self._trigger(second.viewer.plot.vb.menu, "Save current view")
        view = next(
            item for item in self.window.experiment.items()
            if item.name == "two-windows_view"
        )
        self.assertEqual(view.stack.y_coords[0], 2.0)
        self.assertLess(view.stack.x_coords[-1], 6.0)

    def test_tools_open_at_the_layer_of_the_window_in_front(self) -> None:
        item_id, first, second = self._two_windows_of_a_stack("front-layer")
        item = self.window.experiment.get(item_id)
        second.viewer.set_rectangle_roi(QRectF(2.0, 2.0, 3.0, 3.0))
        self.window._set_active_window(item_id, second)

        with patch("pyathina.app_export.DatasetImageExportDialog") as dialog:
            self.window.export_image_dialog()
        self.assertEqual(dialog.call_args.kwargs["current_index"], 2)
        self.window.open_fft_filter()
        self.assertEqual(self.window.fft_filter_windows[0].current_layer, 2)
        for opened in ("ParticleAnalysisWindow", "PCABackgroundWindow"):
            command = {
                "ParticleAnalysisWindow": self.window.open_particle_analysis,
                "PCABackgroundWindow": self.window.open_pca_background,
            }[opened]
            with patch(f"pyathina.app_image_tools.{opened}") as window, patch(
                "pyathina.app_image_tools.place_beside"
            ):
                window.return_value.is_running = False
                command()
            self.assertEqual(window.call_args.kwargs["initial_layer"], 2, opened)
        self.window.open_spectral_pca()
        np.testing.assert_array_equal(
            self.window.spectral_pca_windows[0].mask, second.viewer.selection_mask()
        )
        self.assertEqual(self.window._rgb_composite_layer(item), 2)
        self.window.show_data_editor(item_id)
        self.assertEqual(self.window._data_editors[item_id].layer, 2)
        # The drift panel's reference frame follows the layer in front.
        self.window.backup_experiment_item(item_id)
        self.assertEqual(self.window.processing.spin_reference.value(), 2)
        self.window.restore_experiment_backup(item_id)
        self.assertEqual(self.window.processing.spin_reference.value(), 2)

    def test_a_saved_profile_shows_in_every_window_of_its_image(self) -> None:
        item_id, first, second = self._two_windows_of_a_stack("profile-button")
        self.assertTrue(second.btn_show_profiles.isHidden())
        second.viewer._set_line_roi_points(QPointF(1.0, 4.0), QPointF(8.0, 4.0))
        second.viewer.set_line_profile_defined(True)
        second.viewer.line_roi.show()
        self.window.plot_line_profile()
        self.window.save_line_profile()
        self.assertFalse(first.btn_show_profiles.isHidden())
        self.assertFalse(second.btn_show_profiles.isHidden())

    def test_image_activation_does_not_reset_browser_model(self) -> None:
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 3, 4)), name="first-image")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 3, 4)), name="second-image")
        )
        first_tree_item = self.window.workspace._browser_items[first_id]
        self.window.workspace.data_tree.setCurrentItem(first_tree_item)

        with patch.object(
            self.window.workspace,
            "refresh_experiment",
            wraps=self.window.workspace.refresh_experiment,
        ) as refresh:
            self.window.display_experiment_item(first_id)
            self.window.display_experiment_item(second_id)
            self.app.processEvents()

        refresh.assert_not_called()
        first_item = self.window.workspace._browser_items[first_id]
        second_item = self.window.workspace._browser_items[second_id]
        self.assertEqual(first_item.text(0), "first-image")
        self.assertFalse(first_item.font(0).bold())
        self.assertEqual(second_item.text(0), "second-image")
        self.assertTrue(second_item.font(0).bold())
        self.assertIs(
            self.window.workspace.data_tree.currentItem(),
            first_tree_item,
        )

    def test_display_window_copies_rendered_view(self) -> None:
        # Copy: the window as on screen, at least 1600 px wide, with where
        # it comes from. Export graphics: tests/test_figure_export.py.
        item_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.arange(2 * 8 * 10, dtype=np.float64).reshape(
                    2, 8, 10
                ),
                name="rendered view",
                source_path="/data/rendered.h5",
            ).with_linear_axis_ranges(
                x_range=(0.0, 9.0),
                y_range=(0.0, 7.0),
                axis_units={"x": "um", "y": "um"},
            )
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.set_frame(1)
        display.viewer.set_roi(2.0, 2.0, 4.0, 3.0)
        display.viewer.show_roi(True)

        image = display._render_displayed_image(1200)
        self.assertEqual(image.width(), 1200)
        self.assertGreater(image.height(), 0)
        self.assertEqual(image.text("Software"), "athina")
        self.assertEqual(image.text("ItemId"), item_id)
        self.assertEqual(image.text("DisplayedLayer"), "1")
        self.assertEqual(image.text("SourcePath"), "/data/rendered.h5")

        self.assertTrue(display.copy_displayed_image_to_clipboard())
        clipboard_image = QApplication.clipboard().image()
        self.assertFalse(clipboard_image.isNull())
        self.assertGreaterEqual(clipboard_image.width(), 1600)

    def test_image_menu_removes_the_backup(self) -> None:
        experiment = self.window.experiment
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 3, 4)), name="scan")
        )
        _display, menu = self._image_menu(item_id)
        actions = menu.actions()
        entries = ["----" if a.isSeparator() else a.text() for a in actions]
        start = entries.index("Drawing tools")
        self.assertEqual(
            entries[start + 1 : start + 9],
            [
                "Show source data",
                "Slice viewer",
                "Export graphics…",
                "Extract to dataset…",
                "Remove phase ramp…",
                "----",
                "Remove backup",
                "Close and remove dataset…",
            ],
        )
        # Extract and Remove phase ramp are for complex data: hidden here.
        self.assertFalse(actions[start + 4].isVisible())
        self.assertFalse(actions[start + 5].isVisible())
        # The Slice viewer is for stacks: hidden for this single image.
        self.assertFalse(actions[start + 2].isVisible())
        remove_backup, close_remove = actions[start + 7], actions[start + 8]
        self.assertFalse(remove_backup.isEnabled())  # no backup yet
        self.assertEqual(close_remove.shortcut().toString(), "Ctrl+Backspace")

        backup = experiment.create_backup(item_id)
        menu.aboutToShow.emit()
        self.assertTrue(remove_backup.isEnabled())
        self.assertEqual(remove_backup.text(), "Remove backup (scan_undo, 96 B)")

        remove_backup.trigger()  # no question: only the backup goes

        self.assertIsNone(experiment.get(backup.item_id))
        self.assertIsNotNone(experiment.get(item_id))
        self.assertIn(item_id, self.window.stack_display_windows)
        self.assertEqual(
            self.window.statusBar().currentMessage(),
            "Removed backup scan_undo (96 B).",
        )
        menu.aboutToShow.emit()
        self.assertFalse(remove_backup.isEnabled())

    def _show_source_data(self, display) -> None:
        """Right-click the image > Show source data, with the Data Browser's
        raise_ and activateWindow checked."""
        menu = display.viewer.marquee.view_box.menu
        menu.aboutToShow.emit()
        with patch.object(
            self.window, "raise_", wraps=self.window.raise_
        ) as raised, patch.object(
            self.window, "activateWindow", wraps=self.window.activateWindow
        ) as activated:
            self._trigger(menu, "Show source data")
        self.app.processEvents()
        raised.assert_called()
        activated.assert_called()

    def test_show_source_data_opens_the_folders_and_selects_the_dataset(self) -> None:
        experiment = self.window.experiment
        workspace = self.window.workspace
        tree = workspace.data_tree
        outer = experiment.create_folder("outer")
        inner = experiment.create_folder("inner", parent_id=outer.folder_id)
        other_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 3, 4)), name="other")
        )
        # Rows before it, so the tree has to scroll to show it.
        for index in range(60):
            experiment.add_stack(
                ImageStack(np.zeros((1, 2, 2)), name=f"a{index:02d}"),
                parent_id=inner.folder_id,
            )
        item = experiment.add_stack(
            ImageStack(np.zeros((1, 3, 4)), name="deep"),
            parent_id=inner.folder_id,
        )
        self.window._refresh_browser(select_id=other_id)
        first = self.window.display_experiment_item(item.item_id)
        second = self.window.display_experiment_item(item.item_id)
        self.assertIsNot(first, second)
        outer_row = workspace._browser_nodes[("folder", outer.folder_id)]
        inner_row = workspace._browser_nodes[("folder", inner.folder_id)]
        inner_row.setExpanded(False)
        outer_row.setExpanded(False)
        tree.setCurrentItem(workspace._browser_items[other_id])
        # The Data Browser minimized, behind the image windows.
        self.window.showMinimized()
        self.app.processEvents()
        self.assertTrue(self.window.isMinimized())

        self._show_source_data(second)  # from the second window

        row = workspace._browser_items[item.item_id]
        self.assertTrue(outer_row.isExpanded())
        self.assertTrue(inner_row.isExpanded())
        self.assertIs(tree.currentItem(), row)
        self.assertEqual(tree.selectedItems(), [row])
        self.assertEqual(workspace.selected_item_ids(), [item.item_id])
        self.assertTrue(tree.viewport().rect().contains(tree.visualItemRect(row)))
        self.assertTrue(self.window.isVisible())
        self.assertFalse(self.window.isMinimized())
        self.assertEqual(
            self.window.statusBar().currentMessage(),
            f"Selected {experiment.item_path(item.item_id)} in the Data Browser.",
        )

    def test_show_source_data_of_a_4d_dataset_hidden_by_the_name_filter(self) -> None:
        from tests.test_4d import hyper_stack

        experiment = self.window.experiment
        workspace = self.window.workspace
        tree = workspace.data_tree
        folder = experiment.create_folder("maps")
        self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 3, 4)), name="other")
        )
        item = experiment.add_stack(hyper_stack(name="hs"), parent_id=folder.folder_id)
        self.assertTrue(item.is_4d)
        self.window._refresh_browser()
        display = self.window.display_experiment_item(item.item_id)
        self.window.set_item_chunk(item.item_id, 2)
        folder_row = workspace._browser_nodes[("folder", folder.folder_id)]
        folder_row.setExpanded(False)
        workspace.show_tree_filter()
        workspace.edit_tree_filter.setText("other")
        row = workspace._browser_items[item.item_id]
        self.assertTrue(row.isHidden())

        self._show_source_data(display)

        self.assertEqual(workspace.edit_tree_filter.text(), "")
        self.assertTrue(workspace.edit_tree_filter.isHidden())
        self.assertFalse(row.isHidden())
        self.assertTrue(folder_row.isExpanded())
        self.assertIs(tree.currentItem(), row)
        self.assertEqual(tree.selectedItems(), [row])
        self.assertTrue(self.window.isVisible())

    def test_cmd_backspace_in_an_image_window_asks_to_remove_it(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 8, 8)), name="scan")
        )
        display, _menu = self._image_menu(item_id)
        for _attempt in range(3):
            display.raise_()
            display.activateWindow()
            QTest.qWait(50)
        if QApplication.activeWindow() is not display:
            self.skipTest("This platform cannot bring the image window to front.")
        display.viewer.setFocus()

        with patch.object(
            self.window, "_confirm_removal", return_value=False
        ) as confirm, patch.object(
            self.window.workspace, "remove_selected"
        ) as browser_remove:
            QTest.keyClick(
                display.viewer,
                Qt.Key.Key_Backspace,
                Qt.KeyboardModifier.ControlModifier,
            )
            # Plain Delete stays with the image (measurement marks).
            QTest.keyClick(display.viewer, Qt.Key.Key_Delete)

        confirm.assert_called_once()
        browser_remove.assert_not_called()
        self.assertIsNotNone(self.window.experiment.get(item_id))

    def test_square_pixels_are_not_painted_without_end(self) -> None:
        """With 1:1 the plot's width decides the range beside it. At some
        window sizes narrow numbers made the plot wider, whose range had wide
        numbers, which made it narrower again, hundreds of times a second."""
        item_id = self.window.add_stack_to_experiment(ImageStack(np.zeros((1, 5, 5)), name="small"))
        display = self.window.display_experiment_item(item_id)
        display.chk_lock_aspect.setChecked(True)
        paints = [0]

        def run(milliseconds: int) -> None:
            clock = QElapsedTimer()
            clock.start()
            while clock.elapsed() < milliseconds:
                self.app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 5)

        plain = pg.GraphicsView.paintEvent

        def paint(view, event) -> None:
            paints[0] += 1
            plain(view, event)

        left = display.viewer.plot.getAxis("left")
        with patch.object(pg.GraphicsView, "paintEvent", paint):
            for tight in (True, False):
                display.chk_tight_area.setChecked(tight)
                for width in range(420, 476, 3):
                    display.resize(width, 469)
                    run(40)
                    paints[0] = 0
                    run(40)
                    with self.subTest(tight=tight, width=width):
                        self.assertLess(paints[0], 8)
        # The numbers still take and give back room as they get wide and
        # narrow: zoomed in, and the whole image again, each time.
        display.resize(700, 600)
        run(60)
        widths = []
        for _round in range(2):
            display.viewer.plot.setRange(xRange=(1.0, 1.0004), yRange=(1.0, 1.0004), padding=0)
            run(60)
            widths.append(left.width())
            display.viewer.fit_image_tight()
            run(60)
            widths.append(left.width())
        self.assertGreater(widths[0], widths[1] + 15)
        self.assertEqual(widths[2:], widths[:2])

    def test_image_display_starts_without_aspect_or_tight_and_restores_fit(
        self,
    ) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.zeros((2, 20, 40)),
                name="tight",
            ).with_linear_axis_ranges(
                x_range=(0.0, 10.0),
                y_range=(0.0, 5.0),
            )
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.app.processEvents()

        self.assertFalse(display.chk_lock_aspect.isChecked())
        self.assertFalse(display.chk_tight_area.isChecked())
        self.assertEqual(display.chk_lock_levels.text(), "Lock")
        for button, name in (
            (display.chk_lock_aspect, "1:1"),
            (display.chk_tight_area, "Tight"),
        ):
            # Icon toggles: a square for 1:1, a filled square for Tight.
            self.assertTrue(button.isCheckable())
            self.assertFalse(button.icon().isNull())
            self.assertEqual(button.accessibleName(), name)
            self.assertIn(name, button.toolTip())
        self.assertIn("Lock contrast", display.chk_lock_levels.toolTip())
        self.assertIn("Resize", display.chk_tight_area.toolTip())
        self.assertFalse(display.viewer.plot.vb.state["aspectLocked"])
        self.assertGreaterEqual(
            display.chk_lock_levels.minimumWidth(),
            display.chk_lock_levels.sizeHint().width(),
        )
        # Auto and µ±3σ sit in the histogram row, shown while Hist is on.
        display.show()
        self.app.processEvents()
        # The toolbar: Hist, 1:1, Tight, then Copy, all of the same height.
        buttons = (
            display.btn_hist,
            display.chk_lock_aspect,
            display.chk_tight_area,
            display.btn_copy_display,
        )
        corners = [button.mapTo(display, button.rect().topLeft()) for button in buttons]
        self.assertEqual([c.x() for c in corners], sorted(c.x() for c in corners))
        self.assertEqual(len({c.y() for c in corners}), 1)
        for button in buttons[1:]:
            self.assertEqual(button.height(), display.btn_hist.height())
        for button in (display.btn_auto_contrast, display.btn_hist_mean_sigma):
            self.assertIs(button.parentWidget(), display.histogram_row)
            self.assertFalse(button.isVisible())
        display.btn_hist.click()
        self.assertTrue(display.btn_auto_contrast.isVisible())
        self.assertTrue(display.btn_hist_mean_sigma.isVisible())
        display.btn_hist.click()
        self.assertTrue(display.histogram_row.isHidden())
        rect = display.viewer._image_rect()
        expected_x = [rect.left(), rect.right()]
        expected_y = [rect.top(), rect.bottom()]
        view_x, view_y = display.viewer.plot.vb.viewRange()
        self.assertLessEqual(view_x[0], expected_x[0])
        self.assertGreaterEqual(view_x[1], expected_x[1])
        self.assertLessEqual(view_y[0], expected_y[0])
        self.assertGreaterEqual(view_y[1], expected_y[1])
        display.viewer.plot.vb.setRange(
            xRange=(-10.0, 20.0),
            yRange=(-10.0, 20.0),
            padding=0.0,
        )
        display.viewer.fit_image_tight()
        self.app.processEvents()

        view_x, view_y = display.viewer.plot.vb.viewRange()
        self.assertLessEqual(view_x[0], expected_x[0])
        self.assertGreaterEqual(view_x[1], expected_x[1])
        self.assertLessEqual(view_y[0], expected_y[0])
        self.assertGreaterEqual(view_y[1], expected_y[1])
        self.assertLess(view_x[1] - view_x[0], 30.0)
        self.assertLess(view_y[1] - view_y[0], 30.0)

    def test_image_aspect_lock_can_be_disabled(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 20, 40)), name="aspect")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]

        display.chk_lock_aspect.setChecked(False)
        self.app.processEvents()

        self.assertFalse(display.viewer.plot.vb.state["aspectLocked"])
        rect = display.viewer._image_rect()
        view_x, view_y = display.viewer.plot.vb.viewRange()
        np.testing.assert_allclose(
            view_x,
            [rect.left(), rect.right()],
        )
        np.testing.assert_allclose(
            view_y,
            [rect.top(), rect.bottom()],
        )

    def test_aspect_toggle_keeps_a_zoomed_view(self) -> None:
        # 1:1 makes the pixels square around what is shown; it went back to
        # the whole image (as if autoscaled), and so did turning it off.
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 80, 120)), name="zoomed")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.app.processEvents()
        box = display.viewer.plot.vb
        display.chk_lock_aspect.setChecked(False)
        box.setRange(xRange=(10.0, 40.0), yRange=(10.0, 30.0), padding=0.0)
        self.app.processEvents()

        display.chk_lock_aspect.click()
        self.app.processEvents()
        self.assertTrue(box.state["aspectLocked"])
        (x0, x1), (y0, y1) = box.viewRange()
        # The zoomed area is still in view, and no more than one axis widens.
        self.assertLessEqual(x0, 10.0 + 1e-6)
        self.assertGreaterEqual(x1, 40.0 - 1e-6)
        self.assertLessEqual(y0, 10.0 + 1e-6)
        self.assertGreaterEqual(y1, 30.0 - 1e-6)
        self.assertTrue(
            np.allclose((x0, x1), (10.0, 40.0)) or np.allclose((y0, y1), (10.0, 30.0))
        )
        self.assertAlmostEqual(0.5 * (x0 + x1), 25.0, places=6)
        self.assertAlmostEqual(0.5 * (y0 + y1), 20.0, places=6)
        # Square pixels: as many data units per screen pixel on both axes.
        width, height = box.width(), box.height()
        self.assertAlmostEqual((x1 - x0) / width, (y1 - y0) / height, places=6)

        display.chk_lock_aspect.click()
        self.app.processEvents()
        self.assertFalse(box.state["aspectLocked"])
        np.testing.assert_allclose(box.viewRange(), [[10.0, 40.0], [10.0, 30.0]], atol=1e-6)

    def test_tight_keeps_a_zoomed_view(self) -> None:
        # Tight fits the window to the area zoomed to (it went back to the
        # whole image, as if autoscaled); not zoomed, to the whole image.
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 80, 120)), name="tight-zoom")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self._wait_until(lambda: display._tight_resize_ready)
        box = display.viewer.plot.vb
        box.setRange(xRange=(10.0, 50.0), yRange=(10.0, 30.0), padding=0.0)  # 2:1
        self.app.processEvents()

        def plot_ratio() -> float:
            rect = box.sceneBoundingRect()
            return float(rect.width()) / float(rect.height())

        display.chk_tight_area.click()
        self.assertTrue(display.chk_lock_aspect.isChecked())
        self.assertTrue(self._wait_until(lambda: abs(plot_ratio() / 2.0 - 1.0) <= 0.035))
        QTest.qWait(50)
        (x0, x1), (y0, y1) = box.viewRange()
        # The area fills the graph: in view, and little more than it.
        self.assertLessEqual(x0, 10.0 + 1e-6)
        self.assertGreaterEqual(x1, 50.0 - 1e-6)
        self.assertLessEqual(y0, 10.0 + 1e-6)
        self.assertGreaterEqual(y1, 30.0 - 1e-6)
        self.assertLess((x1 - x0) * (y1 - y0), 1.08 * 40.0 * 20.0)

        # Back to the whole image: Tight fits the window to it again.
        display.chk_tight_area.click()
        display.viewer.fit_image_tight()
        self.app.processEvents()
        display.chk_tight_area.click()
        self.assertTrue(self._wait_until(lambda: abs(plot_ratio() / 1.5 - 1.0) <= 0.035))
        QTest.qWait(50)
        rect = display.viewer._image_rect()
        (x0, x1), (y0, y1) = box.viewRange()
        self.assertLessEqual(x0, rect.left() + 1e-6)
        self.assertGreaterEqual(x1, rect.right() - 1e-6)
        self.assertLessEqual(y0, rect.top() + 1e-6)
        self.assertGreaterEqual(y1, rect.bottom() - 1e-6)

    def test_a_whole_view_follows_an_image_that_changes_its_size(self) -> None:
        # Rotate axes (and the like) changes the image in its window: a view
        # of the whole image fits the new one, so Tight and 1:1 show all of
        # it; they kept the old view's part of it as a zoom.
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 50, 120)), name="rotated")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.app.processEvents()
        viewer = display.viewer
        display.set_stack(ImageStack(np.zeros((2, 120, 50)), name="rotated"))
        self.app.processEvents()
        self.assertIsNone(viewer.zoomed_area())
        viewer.fit_tight()
        rect = viewer._image_rect()
        target = viewer.plot.vb.targetRect()
        for got, wanted in zip(
            (target.left(), target.right(), target.top(), target.bottom()),
            (rect.left(), rect.right(), rect.top(), rect.bottom()),
        ):
            self.assertAlmostEqual(got, wanted, places=6)

        # A zoomed view stays where it was.
        viewer.plot.vb.setRange(xRange=(5.0, 20.0), yRange=(10.0, 40.0), padding=0.0)
        self.app.processEvents()
        display.set_stack(ImageStack(np.zeros((2, 100, 60)), name="rotated"))
        self.app.processEvents()
        np.testing.assert_allclose(
            viewer.plot.vb.viewRange(), [[5.0, 20.0], [10.0, 40.0]], atol=1e-6
        )

    def test_tight_area_tracks_image_aspect_when_window_resizes(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.zeros((1, 20, 40)),
                name="tight-resize",
            ).with_linear_axis_ranges(
                x_range=(0.0, 10.0),
                y_range=(0.0, 5.0),
            )
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.show()
        QTest.qWait(340)
        display.chk_tight_area.setChecked(True)

        display.resize(700, 700)
        for _ in range(14):
            QTest.qWait(20)

        plot_rect = display.viewer.plot.vb.sceneBoundingRect()
        plot_ratio = plot_rect.width() / plot_rect.height()
        image_rect = display.viewer._image_rect()
        image_ratio = image_rect.width() / image_rect.height()
        self.assertLess(abs(plot_ratio / image_ratio - 1.0), 0.12)

        display.chk_tight_area.setChecked(False)
        size = display.size()
        display.resize(size.width(), size.height() + 120)
        QTest.qWait(40)
        self.assertEqual(display.height(), size.height() + 120)

    def test_new_windows_fit_their_image_inside_a_stored_canvas(self) -> None:
        # A canvas kept by an older Grab default (Grab keeps no size now;
        # tests/test_grab_settings.py), with contrast defaults as the
        # Preferences keep them.
        self.window.settings.setValue(
            IMAGE_DISPLAY_DEFAULTS_SETTINGS_KEY,
            json.dumps(
                {
                    "viewer_width": 600,
                    "viewer_height": 520,
                    "lock_contrast": True,
                    "contrast_mode": "auto",
                }
            ),
        )
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((4, 20, 30)), name="defaults-new-stack")
        )
        self.window.display_experiment_item(item_id)
        QTest.qWait(20)
        display = self.window.stack_display_windows[item_id]

        # Square pixels inside the stored canvas.
        self.assertEqual(display.viewer.width(), 600)
        self.assertLessEqual(display.viewer.height(), 520)
        self.assertAlmostEqual(_pixel_aspect(display), 1.0, delta=0.02)
        self.assertTrue(display.chk_lock_levels.isChecked())
        self.assertFalse(display.chk_lock_aspect.isChecked())
        self.assertFalse(display.chk_tight_area.isChecked())
        self.assertEqual(display._contrast_mode, "auto")

    def test_autoscale_button_is_top_left_and_works_like_cmd_a(self) -> None:
        self.window.show()
        display = self._open_image("button", (40, 40), (0.0, 10.0), (0.0, 10.0))
        plot = display.viewer.plot
        rect = display.viewer._image_rect()

        self.assertEqual((plot.autoBtn.pos().x(), plot.autoBtn.pos().y()), (0.0, 0.0))
        plot.vb.setRange(xRange=(2.0, 4.0), yRange=(2.0, 4.0), padding=0.0)
        plot.autoBtn.clicked.emit(plot.autoBtn)
        self.app.processEvents()

        view_x, view_y = plot.vb.viewRange()
        np.testing.assert_allclose(view_x, (rect.left(), rect.right()))
        np.testing.assert_allclose(view_y, (rect.top(), rect.bottom()))
        self.assertEqual(plot.vb.autoRangeEnabled(), [False, False])
        self.assertTrue(display.viewer.marquee.previous_view())  # ⌘Z
        np.testing.assert_allclose(plot.vb.viewRange()[0], (2.0, 4.0))

    def test_analysis_tags_drop_the_source_name(self) -> None:
        self.assertEqual(analysis_tag("scan_lprof_0", ["scan"]), "lprof_0")
        self.assertEqual(analysis_tag("scan_zprof", ["renamed", "scan"]), "zprof")
        self.assertEqual(analysis_tag("scan_norm_lprof", ["scan"]), "norm_lprof")
        self.assertEqual(analysis_tag("domain wall", ["scan"]), "domain wall")
        self.assertEqual(analysis_tag("scan_", ["scan"]), "scan_")
        self.assertEqual(analysis_tag("scan", ["", "scan"]), "scan")

    def test_image_views_have_the_x_axis_on_top(self) -> None:
        display = self._open_image("axis", (20, 30), (0.0, 3.0), (0.0, 2.0))
        plot = display.viewer.plot

        def check(label: str) -> None:
            self.assertTrue(plot.getAxis("top").isVisible())
            self.assertFalse(plot.getAxis("bottom").isVisible())
            self.assertIn(label, plot.getAxis("top").labelText)

        check("µm")
        display.viewer.set_image(np.zeros((4, 5)), axis_labels={"x": "kx"})
        check("kx")
        display.viewer.clear_image()
        check("x")

    def test_the_buttons_of_the_wrapping_rows_have_athina_s_style(self) -> None:
        # The Mac's own buttons are taller than these rows, which cut them
        # off: Show saved profiles, and Auto and µ±3σ of a plane profile
        # (2026-12-13).
        images = [ImageStack(np.ones((1, 8, 9)), name=name) for name in ("w1", "w2")]
        windows = [
            self._open_image("rows", (20, 30), (0.0, 3.0), (0.0, 2.0)),
            LineSliceWindow(),
            InteractiveXMCDWindow(*images, w1_name="w1", w2_name="w2"),
        ]
        self.addCleanup(windows[2].close)
        self.addCleanup(windows[1].close)
        found = 0
        for window in windows:
            for row in window.findChildren(QWidget):
                if isinstance(row.layout(), FlowLayout):
                    for index in range(row.layout().count()):
                        button = row.layout().itemAt(index).widget()
                        if isinstance(button, QPushButton):
                            found += 1
                            self.assertTrue(widget_role(button), f"{type(window).__name__}: {button.text()}")
        self.assertGreaterEqual(found, 12)

    def test_levels_set_right_after_a_tight_resize_stay(self) -> None:
        # The levels from before the resize came back 80 ms later, also over
        # ones typed and locked meanwhile (seen on Windows, 2026-12-13).
        display = self._open_image("levels", (30, 90), (0.0, 30.0), (0.0, 10.0))
        display.resize(700, 600)
        display.chk_tight_area.setChecked(True)
        display._tight_resize_timer.stop()
        before = display.size()
        display._apply_tight_area_resize()
        self.assertNotEqual(display.size(), before)
        display.edit_hist_low.setText("0.2")
        display.edit_hist_high.setText("0.7")
        display._apply_histogram_level_fields()
        display.chk_lock_levels.setChecked(True)
        display._update_contrast_after_view_change()
        np.testing.assert_allclose(display.viewer.hist.getLevels(), (0.2, 0.7))
        # Without Lock too, while the same pixels are in view.
        display.chk_lock_levels.setChecked(False)
        display._update_contrast_after_view_change()
        self.assertTrue(self._wait_until(lambda: not display._contrast_update_timer.isActive()))
        np.testing.assert_allclose(display.viewer.hist.getLevels(), (0.2, 0.7))

    def test_tight_on_a_zoomed_image_leaves_the_contrast_of_the_pixels_in_view(self) -> None:
        # 1:1 showed the bright particle beside the area for a moment: its
        # contrast stayed, and the area was one gray (2026-12-28).
        data = np.random.default_rng(0).normal(100.0, 2.0, (2, 100, 100))
        data[:, 64:68, 45:55] = 1000.0
        data[1] *= 3.0
        stack = ImageStack(data, name="particle").with_linear_axis_ranges(x_range=(0.0, 9.9), y_range=(0.0, 9.9))
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        viewer = display.viewer
        display.resize(560, 700)
        self.app.processEvents()
        viewer.plot.vb.setRange(xRange=(2.0, 8.0), yRange=(3.0, 6.0), padding=0.0)

        def rest() -> None:
            settle()
            self.assertTrue(
                self._wait_until(
                    lambda: not display._tight_resize_timer.isActive()
                    and not display._contrast_update_timer.isActive()
                    and not display._suspend_contrast_updates
                )
            )

        rest()
        display.chk_tight_area.setChecked(True)
        self.assertGreater(viewer.visible_image_data().max(), 900.0)  # for the moment
        rest()
        self.assertLess(viewer.visible_image_data().max(), 200.0)
        seen = np.asarray(viewer.visible_image_data(), dtype=np.float64)
        np.testing.assert_allclose(viewer.hist.getLevels(), display._contrast_levels(seen))
        self.assertLess(viewer.hist.getLevels()[1], 200.0)

        # Settings given to the zoomed window hold, also without Lock.
        settings = display.grab_display_settings()
        settings.update(levels=[90.0, 120.0], tight=True, aspect_1_to_1=True, lock_levels=False)
        display.chk_lock_aspect.setChecked(False)  # and Tight
        display.resize(560, 700)
        viewer.plot.vb.setRange(xRange=(2.0, 8.0), yRange=(3.0, 6.0), padding=0.0)
        rest()
        display.apply_grabbed_display_settings(settings)
        rest()
        self.assertLess(viewer.visible_image_data().max(), 200.0)
        np.testing.assert_allclose(viewer.hist.getLevels(), (90.0, 120.0))

        # Another layer shown before Tight has fitted the window has its own.
        display.chk_lock_aspect.setChecked(False)
        display.resize(560, 700)
        viewer.plot.vb.setRange(xRange=(2.0, 8.0), yRange=(3.0, 6.0), padding=0.0)
        rest()
        interval = display._tight_resize_timer.interval()
        display._tight_resize_timer.setInterval(60_000)  # not before the layer, on a slow computer too
        display.apply_grabbed_display_settings(settings)
        settle()
        display.set_frame(1)
        display._tight_resize_timer.setInterval(interval)
        rest()
        seen = np.asarray(viewer.visible_image_data(), dtype=np.float64)
        self.assertGreater(seen.min(), 200.0)
        np.testing.assert_allclose(viewer.hist.getLevels(), display._contrast_levels(seen))

    def test_new_image_windows_open_square_and_tight_but_unticked(self) -> None:
        self.window.show()
        for name, shape, x_range, y_range in (
            ("square", (40, 40), (0.0, 10.0), (0.0, 10.0)),
            ("wide", (30, 90), (0.0, 30.0), (0.0, 10.0)),
            # Narrow enough for the toolbar to wrap onto a second row.
            ("tall", (90, 36), (0.0, 4.0), (0.0, 10.0)),
            ("narrow", (90, 32), (0.0, 3.5), (0.0, 10.0)),
        ):
            with self.subTest(name):
                display = self._open_image(name, shape, x_range, y_range)

                self.assertFalse(display.chk_lock_aspect.isChecked())
                self.assertFalse(display.chk_tight_area.isChecked())
                self.assertFalse(display.viewer.plot.vb.state["aspectLocked"])
                self.assertAlmostEqual(_pixel_aspect(display), 1.0, delta=0.02)
                # Tight: the view is the image, without margins.
                rect = display.viewer._image_rect()
                view_x, view_y = display.viewer.plot.vb.viewRange()
                self.assertAlmostEqual(view_x[1] - view_x[0], rect.width(), delta=0.02 * rect.width())
                self.assertAlmostEqual(view_y[1] - view_y[0], rect.height(), delta=0.02 * rect.height())
                # Not locked: the window resizes freely afterwards.
                size = display.size()
                display.resize(size.width() + 60, size.height())
                QTest.qWait(250)
                self.assertEqual(display.width(), size.width() + 60)
                self.assertEqual(display.height(), size.height())

    def test_new_image_windows_fill_the_window_when_square_pixels_do_not_fit(
        self,
    ) -> None:
        self.window.show()
        for name, x_range, units in (
            ("mixed units", (0.0, 30.0), ("eV", "µm")),
            ("very elongated", (0.0, 100.0), ("µm", "µm")),
        ):
            with self.subTest(name):
                display = self._open_image(name, (30, 90), x_range, (0.0, 10.0), units)

                self.assertGreater(display.height(), 600)
                rect = display.viewer._image_rect()
                view_x, view_y = display.viewer.plot.vb.viewRange()
                self.assertAlmostEqual(view_x[1] - view_x[0], rect.width())
                self.assertAlmostEqual(view_y[1] - view_y[0], rect.height())

    def test_restored_window_geometry_wins_over_saved_window_settings(self) -> None:
        self.window.settings.setValue(
            IMAGE_DISPLAY_DEFAULTS_SETTINGS_KEY,
            json.dumps({"viewer_width": 600, "viewer_height": 500}),
        )
        display = self._open_image("restore", (40, 40), (0.0, 10.0), (0.0, 10.0))
        item_id = display.item_id
        display.resize(520, 430)
        geometry = bytes(display.saveGeometry().toHex()).decode()
        display.close()
        QTest.qWait(20)

        self.window._restore_stack_display_layouts(
            {"windows": {item_id: {"geometry": geometry}}}
        )
        QTest.qWait(60)

        restored = self.window.stack_display_windows[item_id]
        self.assertEqual((restored.width(), restored.height()), (520, 430))

    def test_old_saved_settings_cannot_enable_aspect_or_tight_by_default(
        self,
    ) -> None:
        self.window.settings.setValue(
            IMAGE_DISPLAY_DEFAULTS_SETTINGS_KEY,
            json.dumps(
                {
                    "width": 1080,
                    "height": 720,
                    "viewer_width": 1040,
                    "viewer_height": 560,
                    "lock_contrast": False,
                    "aspect_1_to_1": True,
                    "tight_area": True,
                    "contrast_mode": "mean_sigma",
                }
            ),
        )
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 100, 100)), name="tight-saved-size")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        QTest.qWait(220)

        self.assertFalse(display.chk_lock_aspect.isChecked())
        self.assertFalse(display.chk_tight_area.isChecked())
        self.assertFalse(display.viewer.plot.vb.state["aspectLocked"])

    def test_histogram_mean_three_sigma_button_sets_levels(self) -> None:
        image = np.tile(
            np.array([0.0, 1.0, 2.0, 3.0, 100.0, 101.0, 102.0, 103.0]),
            (4, 1),
        )
        item_id = self.window.add_stack_to_experiment(
            ImageStack(image[np.newaxis, ...], name="contrast")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.chk_lock_aspect.setChecked(False)
        display.viewer.plot.vb.setRange(
            xRange=(-0.5, 3.5),
            yRange=(-0.5, 3.5),
            padding=0.0,
        )
        QTest.qWait(60)

        display.btn_hist_mean_sigma.click()

        visible = image[:, :4]
        mean = float(np.mean(visible))
        sigma = float(np.std(visible))
        np.testing.assert_allclose(
            display.viewer.hist.getLevels(),
            [mean - 3.0 * sigma, mean + 3.0 * sigma],
        )
        np.testing.assert_array_equal(
            display.viewer.image_item._histogram_image,
            visible,
        )

    def test_histogram_level_inputs_are_bidirectional(self) -> None:
        image = np.arange(25, dtype=np.float64).reshape(5, 5)
        item_id = self.window.add_stack_to_experiment(
            ImageStack(image[np.newaxis, ...], name="hist-inputs")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]

        display.edit_hist_low.setText("2.5")
        display.edit_hist_high.setText("18")
        display.edit_hist_high.setModified(True)  # as typed
        display.edit_hist_low.editingFinished.emit()
        np.testing.assert_allclose(display.viewer.hist.getLevels(), [2.5, 18])
        self.assertFalse(display.chk_lock_levels.isChecked())

        display.viewer.hist.setLevels(1.25, 20.5)
        self.assertEqual(display.edit_hist_low.text(), "1.25")
        self.assertEqual(display.edit_hist_high.text(), "20.5")

        display.viewer.hist.setLevels(5.0255132, 143.742001)
        self.assertEqual(display.edit_hist_low.text(), "5.02551")
        self.assertEqual(display.edit_hist_high.text(), "143.742")
        self.assertEqual(display.edit_hist_low.cursorPosition(), 0)
        self.assertEqual(display.edit_hist_high.cursorPosition(), 0)

    def _wait_for_view_contrast(self, display) -> None:
        # The contrast follows the view 30 ms after it changes. Wait for
        # that timer, not a fixed time: a slow event due before it (a
        # collection of the GUI-thread garbage collector) could end a fixed
        # wait before the timer fired.
        self.assertTrue(
            self._wait_until(
                lambda: not display._contrast_update_timer.isActive()
            )
        )

    def test_contrast_ignores_the_roi(self) -> None:
        image = np.tile(
            np.array([0.0, 1.0, 2.0, 3.0, 100.0, 101.0, 102.0, 103.0]),
            (4, 1),
        )
        item_id = self.window.add_stack_to_experiment(
            ImageStack(image[np.newaxis, ...], name="roi-contrast")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.btn_hist.setChecked(False)
        display.show_roi(True)
        display.viewer.set_roi(-0.5, -0.5, 4.0, 4.0)
        QTest.qWait(60)
        display.btn_auto_contrast.click()
        # The whole visible image is used, not the ROI's left half.
        np.testing.assert_allclose(display.viewer.hist.getLevels(), [0.0, 103.0])
        levels = tuple(display.viewer.hist.getLevels())
        display.viewer.set_roi(3.5, -0.5, 4.0, 4.0)
        QTest.qWait(60)
        self.assertEqual(tuple(display.viewer.hist.getLevels()), levels)

        # Zooming recalculates Auto from the visible area even with an ROI.
        display.viewer.plot.vb.setRange(
            xRange=(3.5, 7.5), yRange=(-0.5, 3.5), padding=0.0
        )
        self._wait_for_view_contrast(display)
        np.testing.assert_allclose(display.viewer.hist.getLevels(), [100.0, 103.0])
        self.assertNotIn(
            "Auto contrast",
            [a.text() for a in display.viewer.build_roi_menu().actions()],
        )

    def test_levels_typed_one_after_the_other(self) -> None:
        # 100 to 200 on an image shown from 0 to 50: 100 alone makes no range
        # and vanished from its field; then 200 gave 0 to 200.
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.linspace(0.0, 50.0, 30).reshape(1, 5, 6), name="s")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        plane = LineSliceWindow()
        self.addCleanup(dispose, plane)
        hist = pg.HistogramLUTItem()
        controls = HistogramLevelControls(hist)
        for name, levels, low, high in (
            ("image", display.viewer.hist, display.edit_hist_low, display.edit_hist_high),
            ("plane profile", plane.hist, plane.edit_hist_low, plane.edit_hist_high),
            ("XMCD and slices", hist, controls.edit_low, controls.edit_high),
        ):
            def enter(edit, text):
                edit.setText(text)
                edit.setModified(True)  # as typed
                QTest.keyClick(edit, Qt.Key.Key_Return)
                return tuple(levels.getLevels()), low.text(), high.text()

            with self.subTest(window=name):
                levels.setLevels(0.0, 50.0)
                self.assertEqual(enter(low, "100"), ((0.0, 50.0), "100", "50"))
                self.assertEqual(enter(high, "200"), ((100.0, 200.0), "100", "200"))
                self.assertEqual(enter(high, "20,5"), ((100.0, 200.0), "100", "20,5"))
                self.assertEqual(enter(low, "-1,5"), ((-1.5, 20.5), "-1.5", "20.5"))
                # No number: the level again, and a level typed before stays.
                self.assertEqual(enter(high, "abc"), ((-1.5, 20.5), "-1.5", "20.5"))
                self.assertEqual(enter(low, "60"), ((-1.5, 20.5), "60", "20.5"))
                self.assertEqual(enter(high, ""), ((-1.5, 20.5), "60", "20.5"))
                # Left with nothing typed: the levels keep all their digits.
                levels.setLevels(0.123456789, 9.87654321)
                for edit in (low, high):
                    QTest.keyClick(edit, Qt.Key.Key_Return)
                self.assertEqual(tuple(levels.getLevels()), (0.123456789, 9.87654321))
                # New levels by any other way show in both fields.
                levels.setLevels(1.0, 9.0)
                self.assertEqual((low.text(), high.text()), ("1", "9"))
        display.edit_hist_low.setText("100")
        display.edit_hist_low.setModified(True)
        QTest.keyClick(display.edit_hist_low, Qt.Key.Key_Return)
        display.auto_contrast()
        self.assertEqual(display.edit_hist_low.text(), "0")

    def test_aspect_toggle_keeps_typed_levels_when_the_view_shows_the_same_pixels(
        self,
    ) -> None:
        image = np.linspace(-200.0, 200.0, 20 * 40).reshape(1, 20, 40)
        item_id = self.window.add_stack_to_experiment(
            ImageStack(image, name="typed-levels")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.btn_hist.setChecked(True)
        display.chk_lock_aspect.setChecked(False)
        QTest.qWait(80)
        self.assertFalse(display.chk_lock_levels.isChecked())
        display.edit_hist_low.setText("-90")
        display.edit_hist_high.setText("90")
        display.edit_hist_high.setModified(True)  # as typed
        display.edit_hist_low.editingFinished.emit()
        np.testing.assert_allclose(display.viewer.hist.getLevels(), [-90, 90])

        display.chk_lock_aspect.setChecked(True)
        QTest.qWait(80)
        display.chk_lock_aspect.setChecked(False)
        QTest.qWait(80)

        # The whole image stayed in view, so the typed levels stay.
        np.testing.assert_allclose(display.viewer.hist.getLevels(), [-90, 90])
        # Showing other pixels still takes new levels.
        display.viewer.plot.vb.setRange(
            xRange=(-0.5, 9.5), yRange=(-0.5, 4.5), padding=0.0
        )
        self._wait_for_view_contrast(display)
        self.assertFalse(
            np.allclose(display.viewer.hist.getLevels(), [-90, 90])
        )

    def test_a_polygon_ends_with_the_corner_double_clicked_once(self) -> None:
        """The corner was there twice: dragged, it left one behind."""
        _item_id, display = self._marquee_test_display("polygon-roi")
        viewer = display.viewer
        viewport = viewer.viewport()
        left, none = Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier

        def point(x: float, y: float) -> QPoint:
            return viewer.mapFromScene(viewer.plot.vb.mapViewToScene(QPointF(x, y)))

        def double_click(at: QPoint) -> None:
            # Press, release, double click, release, as the system sends them;
            # the hand may move a pixel between the two.
            QTest.mouseClick(viewport, left, none, at)
            QTest.mouseDClick(viewport, left, none, at + QPoint(1, 0))

        viewer.start_drawing("polygon")
        QTest.mouseClick(viewport, left, none, point(1.0, 1.0))
        double_click(point(8.0, 2.0))  # two corners: no polygon yet
        self.assertIsNone(viewer.active_selection_type())
        self.assertEqual(viewer.drawing_mode(), "polygon")
        double_click(point(3.0, 7.0))
        corners = viewer.selection_geometry()["points"]
        self.assertEqual(len(corners), 3)
        np.testing.assert_allclose(corners, [[1.0, 1.0], [8.0, 2.0], [3.0, 7.0]], atol=0.1)
        # Saved with the repeat, it comes back without.
        repeated = {"type": "polygon", "points": [*corners, corners[-1]]}
        viewer.set_selection_geometry(repeated)
        np.testing.assert_allclose(viewer.selection_geometry()["points"], corners)

    def test_shift_drag_on_an_angle_cursor_moves_it_and_draws_no_roi(self) -> None:
        _item_id, display = self._marquee_test_display("shift-angle")
        viewer = display.viewer
        viewport = viewer.viewport()
        left, shift = Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ShiftModifier
        self.addCleanup(QTest.keyRelease, viewport, Qt.Key.Key_Shift)

        def point(x: float, y: float) -> QPoint:
            return viewer.mapFromScene(viewer.plot.vb.mapViewToScene(QPointF(x, y)))

        self.window.processing.btn_measure_angle.setChecked(True)
        self.app.processEvents()
        # pyqtgraph skips moves that come fast after one another.
        limit = pg.getConfigOption("mouseRateLimit")
        self.addCleanup(pg.setConfigOption, "mouseRateLimit", limit)
        pg.setConfigOption("mouseRateLimit", 0)

        def shift_drag(start: QPoint, end: QPoint) -> None:
            QTest.mouseMove(viewport, start)
            self.app.processEvents()
            QTest.mousePress(viewport, left, shift, start)
            for step in range(1, 6):
                QTest.mouseMove(viewport, start + (end - start) * step / 5)
                self.app.processEvents()
            QTest.mouseRelease(viewport, left, shift, end)
            self.app.processEvents()

        x, y = viewer.measurement_points()[2]  # the third cursor, the corner
        shift_drag(point(x, y), point(x + 1.0, y + 1.5))
        self.assertFalse(viewer.has_roi())
        np.testing.assert_allclose(viewer.measurement_points()[2], [x + 1.0, y + 1.5], atol=0.15)
        # Beside the cursors an ROI is drawn, on this image of 10 × 10 too.
        shift_drag(point(0.5, 0.5), point(2.0, 3.0))
        np.testing.assert_allclose(viewer.get_roi_bounds(), [0.5, 0.5, 1.5, 2.5], atol=0.1)

    def test_shift_drag_draws_roi_and_shift_click_outside_removes_any_roi(
        self,
    ) -> None:
        _item_id, display = self._marquee_test_display("shift-roi")
        viewer = display.viewer
        viewport = viewer.viewport()
        shift = Qt.KeyboardModifier.ShiftModifier
        # QTest leaves the last event's Shift as the keyboard state, so a
        # later test's Data Browser selection extended instead of replaced.
        self.addCleanup(QTest.keyRelease, viewport, Qt.Key.Key_Shift)

        def point(x: float, y: float):
            return viewer.mapFromScene(viewer.plot.vb.mapViewToScene(QPointF(x, y)))

        def shift_drag(start, end):
            QTest.mousePress(viewport, Qt.MouseButton.LeftButton, shift, start)
            for step in range(1, 6):
                QTest.mouseMove(viewport, start + (end - start) * step / 5, delay=10)
            QTest.mouseRelease(viewport, Qt.MouseButton.LeftButton, shift, end)
            self.app.processEvents()

        def shift_click(at):
            QTest.mouseClick(viewport, Qt.MouseButton.LeftButton, shift, at)
            self.app.processEvents()

        view_before = viewer.plot.vb.viewRange()
        shift_drag(point(1.0, 1.0), point(6.0, 5.0))
        self.assertTrue(viewer.has_roi())
        self.assertIsNone(viewer.marquee.marquee())
        np.testing.assert_allclose(viewer.plot.vb.viewRange(), view_before)
        np.testing.assert_allclose(viewer.get_roi_bounds(), [1.0, 1.0, 5.0, 4.0], atol=0.2)
        self.assertTrue(self.window.processing.chk_profile_roi.isChecked())

        shift_click(point(3.0, 3.0))  # inside: kept
        self.assertTrue(viewer.has_roi())
        shift_click(point(8.5, 8.5))  # outside: removed
        self.assertFalse(viewer.has_roi())
        self.assertFalse(self.window.processing.chk_profile_roi.isChecked())

        # Any shape: an ellipse goes the same way.
        viewer.start_drawing("ellipse")
        viewer._set_area_selection_from_points("ellipse", QPointF(2.0, 2.0), QPointF(7.0, 7.0))
        viewer._draw_mode = None
        self.assertTrue(viewer.ellipse_roi.isVisible())
        shift_click(point(4.5, 4.5))
        self.assertTrue(viewer.ellipse_roi.isVisible())
        shift_click(point(0.5, 8.5))
        self.assertFalse(viewer.ellipse_roi.isVisible())
        self.assertFalse(viewer.has_area_selection())

    def test_marquee_partition_stats_and_save_current_view(self) -> None:
        item_id, display = self._marquee_test_display("igor-marquee")
        source = self.window.experiment.get(item_id)
        marquee = display.viewer.marquee

        marquee.set_marquee(QRectF(1.0, 1.0, 5.0, 4.0))
        self._trigger(marquee.build_menu(), "Partition region")
        part = next(i for i in self.window.experiment.items() if i.name == "igor-marquee_PART")
        self.assertEqual(part.stack.n_images, 3)
        self.assertEqual([n % 2 for n in part.stack.data.shape[1:]], [0, 0])
        self.assertFalse(display.viewer.has_roi())  # no side effect on the ROI

        marquee.set_marquee(QRectF(1.0, 1.0, 5.0, 4.0))
        self._trigger(marquee.build_menu(), "Partition square region")
        square = next(i for i in self.window.experiment.items() if i.name == "igor-marquee_PART_0")
        self.assertEqual(square.stack.data.shape[1], square.stack.data.shape[2])

        marquee.set_marquee(QRectF(1.0, 1.0, 5.0, 4.0))
        with patch("pyathina.app_regions.RegionStatisticsDialog") as dialog:
            self._trigger(marquee.build_menu(), "ROI stats")
        text = dialog.call_args[0][0]
        self.assertIn("Statistics of igor-marquee", text)
        self.assertIn("V_avg", text)

        display.viewer.plot.vb.setRange(xRange=(2.0, 6.0), yRange=(3.0, 7.0), padding=0.0)
        marquee.set_marquee(QRectF(1.0, 1.0, 2.0, 2.0))
        # Save current view is in the right-click menu, not the marquee's.
        context_menu = display.viewer.plot.vb.menu
        texts = self._menu_texts(context_menu)
        self.assertEqual(
            texts[: texts.index("Apply saved ROI") + 1],
            ["Autoscale", "Previous view", "Save current view", "Apply saved ROI"],
        )
        self._trigger(context_menu, "Save current view")
        view = next(i for i in self.window.experiment.items() if i.name == "igor-marquee_view")
        self.assertEqual(view.stack.n_images, source.stack.n_images)
        self.assertLess(view.stack.data.shape[2], source.stack.data.shape[2])
        self.assertIsNotNone(marquee.marquee())  # the marquee is left alone

    def test_roi_stats_works_again_after_closing_its_window(self) -> None:
        item_id, display = self._marquee_test_display("stats-twice")
        marquee = display.viewer.marquee
        for _ in range(2):
            marquee.set_marquee(QRectF(1.0, 1.0, 5.0, 4.0))
            self._trigger(marquee.build_menu(), "ROI stats")
            dialogs = [
                widget
                for widget in display.findChildren(RegionStatisticsDialog)
                if widget.isVisible()
            ]
            self.assertEqual(len(dialogs), 1)
            dialogs[0].close()
            QTest.qWait(30)

    def test_save_roi_and_apply_it_to_another_image(self) -> None:
        from pyathina.experiment import SAVED_RECT_ROI_METADATA_KEY

        _first_id, first = self._marquee_test_display("roi-source")
        apply_enabled = lambda: next(
            a for a in first.viewer.marquee.build_menu().actions()
            if a.text() == "Apply saved ROI"
        ).isEnabled()
        first.viewer.marquee.set_marquee(QRectF(2.0, 3.0, 4.0, 2.0))
        self.assertFalse(apply_enabled())
        self._trigger(first.viewer.marquee.build_menu(), "Save ROI")
        self.assertTrue(first.viewer.has_roi())
        saved = self.window.experiment.metadata[SAVED_RECT_ROI_METADATA_KEY]
        np.testing.assert_allclose(saved["region"], [2.0, 3.0, 4.0, 2.0])

        _second_id, second = self._marquee_test_display("roi-target")
        self.assertFalse(second.viewer.has_roi())
        second.viewer.marquee.set_marquee(QRectF(0.0, 0.0, 1.0, 1.0))
        self.assertTrue(apply_enabled())
        self._trigger(second.viewer.marquee.build_menu(), "Apply saved ROI")
        np.testing.assert_allclose(
            second.viewer.get_roi_bounds(), [2.0, 3.0, 4.0, 2.0], atol=1e-6
        )
        self.assertIsNone(second.viewer.marquee.marquee())
        actions = second.viewer.plot.vb.menu.actions()
        texts = [a.text() for a in actions]
        # Our commands first, then one line, then pyqtgraph's items.
        self.assertEqual(
            texts[:4],
            ["Autoscale", "Previous view", "Save current view", "Apply saved ROI"],
        )
        # The drawing tools, Show source data and Export graphics, then the
        # remove items, between lines of their own.
        self.assertTrue(actions[4].isSeparator())
        self.assertEqual(
            texts[5:11],
            [
                "Drawing tools", "Show source data", "Slice viewer", "Export graphics…",
                "Extract to dataset…", "Remove phase ramp…",
            ],
        )
        self.assertTrue(actions[11].isSeparator())
        self.assertEqual(
            texts[12:14], ["Remove backup", "Close and remove dataset…"]
        )
        self.assertTrue(actions[14].isSeparator())
        self.assertEqual(texts[15], "View All")

    def test_partition_buttons_prefer_the_marquee(self) -> None:
        item_id, display = self._marquee_test_display("button-part")
        display.viewer.set_rectangle_roi(QRectF(0.0, 0.0, 8.0, 8.0))
        display.viewer.marquee.set_marquee(QRectF(1.0, 1.0, 3.0, 3.0))
        display.slider.setValue(2)
        self.assertEqual(self.window.processing.btn_partition_stack.text(), "Partition wave")
        self.assertEqual(self.window.processing.btn_partition_image.text(), "Partition layer")
        self.window.processing.btn_partition_stack.click()
        self.window.processing.btn_partition_image.click()
        names = {i.name: i for i in self.window.experiment.items()}
        wave = names["button-part_PART"]
        layer = names["button-part_PART_L2"]
        self.assertLessEqual(wave.stack.data.shape[2], 4)  # marquee, not ROI
        self.assertEqual(layer.stack.n_images, 1)
        np.testing.assert_array_equal(layer.stack.data[0], wave.stack.data[2])

    def test_roi_menu_offers_region_actions_and_remove(self) -> None:
        _item_id, display = self._marquee_test_display("roi-menu")
        display.viewer.set_rectangle_roi(QRectF(2.0, 2.0, 4.0, 4.0))
        self.assertTrue(display.viewer.has_roi())
        menu = display.viewer.build_roi_menu()
        self.assertEqual(
            self._menu_texts(menu),
            [
                "Z-profile",
                "Save ROI",
                "ROI stats",
                "Partition region",
                "Partition square region",
                "Remove ROI",
            ],
        )
        self._trigger(menu, "Remove ROI")
        self.app.processEvents()
        self.assertFalse(display.viewer.has_roi())
        self.assertFalse(self.window.processing.chk_profile_roi.isChecked())
        self.assertFalse(self.window.processing.chk_operations_roi.isChecked())

    def test_hist_on_auto_and_mean_sigma_use_the_marquee(self) -> None:
        _item_id, display = self._marquee_test_display("hist-marquee")
        image = display.viewer.current_image
        display.viewer.marquee.set_marquee(QRectF(2.0, 3.0, 3.0, 2.0))
        region = display.viewer.image_data_in_rect(2.0, 3.0, 3.0, 2.0)
        self.assertLess(region.size, image.size)

        # Hist off: the marquee is ignored.
        display.btn_hist.setChecked(False)
        display.btn_auto_contrast.click()
        low, high = display.viewer.hist.getLevels()
        self.assertAlmostEqual(low, float(image.min()))
        self.assertAlmostEqual(high, float(image.max()))

        display.btn_hist.setChecked(True)
        display.btn_auto_contrast.click()
        low, high = display.viewer.hist.getLevels()
        self.assertAlmostEqual(low, float(region.min()))
        self.assertAlmostEqual(high, float(region.max()))

        display.btn_hist_mean_sigma.click()
        low, high = display.viewer.hist.getLevels()
        mean, sigma = float(region.mean()), float(region.std())
        self.assertAlmostEqual(low, mean - 3 * sigma)
        self.assertAlmostEqual(high, mean + 3 * sigma)
        # Levels apply to the whole image; the marquee stays.
        self.assertIsNotNone(display.viewer.marquee.marquee())

        # Without a marquee, Hist on falls back to the visible image.
        display.viewer.marquee.clear_marquee()
        display.btn_auto_contrast.click()
        low, high = display.viewer.hist.getLevels()
        self.assertAlmostEqual(low, float(image.min()))
        display.btn_hist.setChecked(False)

    def test_auto_contrast_here_uses_marquee_pixels_and_locks(self) -> None:
        _item_id, display = self._marquee_test_display("contrast-here")
        display.viewer.marquee.set_marquee(QRectF(2.0, 3.0, 2.0, 2.0))
        menu = display.viewer.marquee.build_menu()
        self._trigger(menu, "Auto contrast here")
        image = display.viewer.current_image
        region = display.viewer.image_data_in_rect(2.0, 3.0, 2.0, 2.0)
        low, high = display.viewer.hist.getLevels()
        self.assertAlmostEqual(low, float(region.min()))
        self.assertAlmostEqual(high, float(region.max()))
        self.assertLess(region.size, image.size)
        self.assertTrue(display.chk_lock_levels.isChecked())
        self.assertFalse(display.viewer.has_roi())

    def test_saved_view_applies_visible_ranges_to_another_stack(
        self,
    ) -> None:
        source_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.zeros((1, 12, 16)),
                name="roi-source",
            ).with_linear_axis_ranges(
                x_range=(0.0, 30.0),
                y_range=(10.0, 32.0),
                axis_units={"x": "um", "y": "um"},
            )
        )
        self.window.display_experiment_item(source_id)
        source_display = self.window.stack_display_windows[source_id]
        self.window._set_active_window(source_id)
        source_display.chk_tight_area.setChecked(False)
        source_display.chk_lock_aspect.setChecked(False)
        source_display.viewer.plot.vb.setRange(
            xRange=(4.0, 13.0),
            yRange=(14.0, 21.0),
            padding=0.0,
            disableAutoRange=True,
        )
        self.assertFalse(source_display.viewer.has_roi())

        self.assertEqual(widget_role(self.window.processing.btn_save_roi_view), "neutral")
        self.window.processing.btn_save_roi_view.click()

        saved = self.window.experiment.metadata[
            SAVED_ROI_VIEW_METADATA_KEY
        ]
        np.testing.assert_allclose(saved["x_range"], [4.0, 13.0])
        np.testing.assert_allclose(saved["y_range"], [14.0, 21.0])
        self.assertEqual(saved["axis_units"], {"x": "um", "y": "um"})
        self.assertEqual(widget_role(self.window.processing.btn_save_roi_view), "on")

        target_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.ones((3, 20, 24)),
                name="roi-target",
            ).with_linear_axis_ranges(
                x_range=(-20.0, 50.0),
                y_range=(-10.0, 45.0),
                axis_units={"x": "um", "y": "um"},
            )
        )
        self.window.display_experiment_item(target_id)
        target_display = self.window.stack_display_windows[target_id]
        self.window._set_active_window(target_id)
        target_display.viewer.hist.setLevels(0.2, 0.8)
        self.assertTrue(
            self.window.processing.btn_apply_roi_view.isEnabled()
        )

        self.window.processing.btn_apply_roi_view.click()
        QTest.qWait(60)

        self.assertFalse(target_display.viewer.has_roi())
        view_x, view_y = target_display.viewer.plot.vb.viewRange()
        np.testing.assert_allclose(view_x, [4.0, 13.0])
        np.testing.assert_allclose(view_y, [14.0, 21.0])
        np.testing.assert_allclose(
            target_display.viewer.hist.getLevels(),
            [0.2, 0.8],
        )
        self.assertFalse(
            self.window.processing.chk_operations_roi.isChecked()
        )
        self.assertFalse(
            self.window.processing.chk_profile_roi.isChecked()
        )

        target_display.viewer.plot.vb.setRange(
            xRange=(6.0, 8.0),
            yRange=(16.0, 19.0),
            padding=0.0,
            disableAutoRange=True,
        )
        self.window.processing.btn_save_roi_view.click()
        replacement = self.window.experiment.metadata[
            SAVED_ROI_VIEW_METADATA_KEY
        ]
        np.testing.assert_allclose(replacement["x_range"], [6.0, 8.0])
        np.testing.assert_allclose(replacement["y_range"], [16.0, 19.0])

    def test_saved_roi_view_rejects_different_axis_units(self) -> None:
        source_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.zeros((1, 8, 9)),
                name="physical-roi",
            ).with_linear_axis_ranges(
                axis_units={"x": "um", "y": "um"},
            )
        )
        self.window.display_experiment_item(source_id)
        source_display = self.window.stack_display_windows[source_id]
        self.window._set_active_window(source_id)
        source_display.viewer.plot.vb.setRange(
            xRange=(1.0, 4.0),
            yRange=(2.0, 6.0),
            padding=0.0,
            disableAutoRange=True,
        )
        self.window.processing.btn_save_roi_view.click()

        target_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.zeros((1, 8, 9)),
                name="pixel-roi",
            ).with_linear_axis_ranges(
                axis_units={"x": "px", "y": "px"},
            )
        )
        self.window.display_experiment_item(target_id)
        target_display = self.window.stack_display_windows[target_id]
        self.window._set_active_window(target_id)

        with patch.object(QMessageBox, "warning") as warning:
            self.window.processing.btn_apply_roi_view.click()

        warning.assert_called_once()
        self.assertFalse(target_display.viewer.has_roi())

    def test_shift_apply_view_updates_compatible_visible_windows_only(
        self,
    ) -> None:
        source_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.zeros((1, 8, 9)),
                name="view-source",
            ).with_linear_axis_ranges(
                axis_units={"x": "um", "y": "um"},
            )
        )
        self.window.display_experiment_item(source_id)
        source_display = self.window.stack_display_windows[source_id]
        source_display.chk_tight_area.setChecked(False)
        source_display.chk_lock_aspect.setChecked(False)
        source_display.viewer.plot.vb.setRange(
            xRange=(1.0, 4.0),
            yRange=(2.0, 6.0),
            padding=0.0,
            disableAutoRange=True,
        )
        self.window.processing.btn_save_roi_view.click()

        compatible_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.ones((1, 12, 14)),
                name="view-compatible",
            ).with_linear_axis_ranges(
                axis_units={"x": "um", "y": "um"},
            )
        )
        incompatible_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.ones((1, 12, 14)),
                name="view-incompatible",
            ).with_linear_axis_ranges(
                axis_units={"x": "px", "y": "px"},
            )
        )
        hidden_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.ones((1, 12, 14)),
                name="view-hidden-compatible",
            ).with_linear_axis_ranges(
                axis_units={"x": "um", "y": "um"},
            )
        )
        self.window.display_experiment_item(compatible_id)
        self.window.display_experiment_item(incompatible_id)
        self.window.display_experiment_item(hidden_id)
        compatible_display = self.window.stack_display_windows[compatible_id]
        incompatible_display = self.window.stack_display_windows[
            incompatible_id
        ]
        hidden_display = self.window.stack_display_windows[hidden_id]
        for display in (source_display, compatible_display):
            display.viewer.plot.vb.setRange(
                xRange=(5.0, 7.0),
                yRange=(7.0, 9.0),
                padding=0.0,
                disableAutoRange=True,
            )
        incompatible_display.chk_tight_area.setChecked(False)
        incompatible_display.chk_lock_aspect.setChecked(False)
        for display in (incompatible_display, hidden_display):
            display.chk_tight_area.setChecked(False)
            display.chk_lock_aspect.setChecked(False)
        incompatible_display.viewer.plot.vb.setRange(
            xRange=(3.0, 5.0),
            yRange=(4.0, 8.0),
            padding=0.0,
            disableAutoRange=True,
        )
        hidden_display.viewer.plot.vb.setRange(
            xRange=(8.0, 9.0),
            yRange=(10.0, 11.0),
            padding=0.0,
            disableAutoRange=True,
        )
        state = self.window._workplace_spaces_state()
        state["spaces"] = [{"name": "Main"}, {"name": "Other"}]
        state["active_index"] = 0
        state["mode"] = "space"
        state["assignments"] = {
            f"image:{source_id}": "Main",
            f"image:{compatible_id}": "Main",
            f"image:{incompatible_id}": "Main",
            f"image:{hidden_id}": "Other",
        }
        self.window._apply_workplace_space_visibility()
        self.assertFalse(hidden_display.isVisible())

        self.assertTrue(
            self.window.processing.btn_apply_roi_view.isEnabled()
        )
        with patch.object(
            QApplication,
            "keyboardModifiers",
            return_value=Qt.KeyboardModifier.ShiftModifier,
        ):
            self.window.processing.btn_apply_roi_view.click()

        for display in (source_display, compatible_display):
            view_x, view_y = display.viewer.plot.vb.viewRange()
            np.testing.assert_allclose(view_x, [1.0, 4.0])
            np.testing.assert_allclose(view_y, [2.0, 6.0])
            self.assertFalse(display.viewer.has_roi())
        incompatible_x, incompatible_y = (
            incompatible_display.viewer.plot.vb.viewRange()
        )
        np.testing.assert_allclose(incompatible_x, [3.0, 5.0])
        np.testing.assert_allclose(incompatible_y, [4.0, 8.0])
        hidden_x, hidden_y = hidden_display.viewer.plot.vb.viewRange()
        np.testing.assert_allclose(hidden_x, [8.0, 9.0])
        np.testing.assert_allclose(hidden_y, [10.0, 11.0])
        self.assertIn(
            "Applied saved view to 2 visible window(s).",
            self.window.statusBar().currentMessage(),
        )
        self.assertIn(
            "Skipped 1 with incompatible axis units.",
            self.window.statusBar().currentMessage(),
        )

    def test_linked_view_synchronizes_physical_ranges_both_ways(
        self,
    ) -> None:
        first_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.zeros((3, 10, 12)),
                name="linked-first",
            ).with_linear_axis_ranges(
                x_range=(0.0, 11.0),
                y_range=(10.0, 19.0),
                axis_units={"x": "um", "y": "um"},
            )
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.ones((4, 20, 24)),
                name="linked-second",
            ).with_linear_axis_ranges(
                x_range=(-5.0, 18.0),
                y_range=(0.0, 29.0),
                axis_units={"x": "um", "y": "um"},
            )
        )
        self.window.display_experiment_item(first_id)
        self.window.display_experiment_item(second_id)
        first = self.window.stack_display_windows[first_id]
        second = self.window.stack_display_windows[second_id]

        self.window._link_views(first_id, second_id)
        first.viewer.plot.vb.setRange(
            xRange=(2.0, 7.0),
            yRange=(12.0, 17.0),
            padding=0.0,
            disableAutoRange=True,
        )
        self.app.processEvents()
        second_x, second_y = second.viewer.plot.vb.viewRange()
        np.testing.assert_allclose(second_x, [2.0, 7.0])
        np.testing.assert_allclose(second_y, [12.0, 17.0])

        second.viewer.plot.vb.setRange(
            xRange=(-1.0, 4.0),
            yRange=(5.0, 11.0),
            padding=0.0,
            disableAutoRange=True,
        )
        self.app.processEvents()
        first_x, first_y = first.viewer.plot.vb.viewRange()
        np.testing.assert_allclose(first_x, [-1.0, 4.0])
        np.testing.assert_allclose(first_y, [5.0, 11.0])

        first.slider.setValue(2)
        self.app.processEvents()
        self.assertEqual(second.current_index, 2)
        second.slider.setValue(1)
        self.app.processEvents()
        self.assertEqual(first.current_index, 1)

    def test_linked_windows_say_so_in_their_badge(self) -> None:
        # The user: "When two windows are linked add when active "Active/L"
        # and to the linked inactive "L" on the right side".
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((3, 10, 12)), name="badge-first")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((3, 10, 12)), name="badge-second")
        )
        self.window.display_experiment_item(first_id)
        first = self.window.stack_display_windows[first_id]
        self.window.display_experiment_item(second_id)
        second = self.window.stack_display_windows[second_id]
        self.window.display_experiment_item(first_id)  # a third, unlinked
        third = next(iter(self.window.additional_stack_display_windows.values()))
        self.app.processEvents()

        def badges() -> list[str]:
            return [
                window.lbl_active.text() if not window.lbl_active.isHidden() else ""
                for window in (first, second, third)
            ]

        self.window._set_active_window(first_id, first)
        self.assertEqual(badges(), ["Active", "", ""])
        self.window._link_views(first.display_id, second.display_id)
        self.assertEqual(badges(), ["Active/L", "L", ""])
        self.assertIn("Linked view with badge-first", second.lbl_active.toolTip())
        self.assertIn("act on this window", first.lbl_active.toolTip())
        self.assertIn("Linked view with badge-second", first.lbl_active.toolTip())
        # The layers go together as well, by their number, and it says so.
        first.set_frame(2)
        self.assertEqual(second.current_index, 2)
        self.assertIn("layer", first.lbl_active.toolTip())
        self.assertIn("layers", self.window.processing.btn_linked_view.toolTip())
        # Clicking the other window of the pair swaps the badges; an unlinked
        # window active leaves both with "L".
        self.window._set_active_window(second_id, second)
        self.assertEqual(badges(), ["L", "Active/L", ""])
        self.window._set_active_window(first_id, third)
        self.assertEqual(badges(), ["L", "L", "Active"])
        # A rename reaches the partner's tooltip.
        self.window.rename_experiment_item(second_id, "badge-renamed")
        self.assertIn("badge-renamed", first.lbl_active.toolTip())
        # Unlinked, the badges are as before; closing a linked window too.
        self.window._unlink_view(first.display_id)
        self.assertEqual(badges(), ["", "", "Active"])
        self.window._link_views(first.display_id, second.display_id)
        self.assertEqual(badges(), ["L", "L", "Active"])
        second.close()
        self.app.processEvents()
        self.assertTrue(first.lbl_active.isHidden())

    def test_a_linked_image_in_other_units_is_unlinked(self) -> None:
        def shown(name: str):
            stack = ImageStack(np.zeros((1, 40, 50)), name=name).with_linear_axis_ranges(
                x_range=(0.0, 4.9), y_range=(0.0, 3.9), axis_units={"x": "µm", "y": "µm"}
            )
            item_id = self.window.add_stack_to_experiment(stack)
            self.window.display_experiment_item(item_id)
            return item_id, self.window.stack_display_windows[item_id]

        def rescale(item_id: str, factor: float, units: str) -> None:
            dialog = MagicMock()
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.scaling.return_value = (
                {"x": (0.0, 4.9 * factor), "y": (0.0, 3.9 * factor), "z": None},
                {"x": "x", "y": "y", "z": "layer"},
                {"x": units, "y": units, "z": ""},
            )
            with patch("pyathina.app_scaling.DatasetScalingDialog", return_value=dialog):
                self.window.set_item_scaling(item_id)

        def view(display) -> list[float]:
            return [end for ends in display.viewer.plot.vb.viewRange() for end in ends]

        first_id, first = shown("first")
        second_id, second = shown("second")
        self.window._link_views(first.display_id, second.display_id)
        first.viewer.plot.vb.setRange(xRange=(2.0, 4.0), yRange=(1.0, 3.0), padding=0)
        self.app.processEvents()
        np.testing.assert_allclose(view(second), [2.0, 4.0, 1.0, 3.0])
        rescale(first_id, 1.0, "µm")
        self.assertIn(first.display_id, self.window._linked_views)

        rescale(first_id, 1000.0, "nm")
        np.testing.assert_allclose(view(first), [2000.0, 4000.0, 1000.0, 3000.0])
        np.testing.assert_allclose(view(second), [2.0, 4.0, 1.0, 3.0])
        self.assertEqual(self.window._linked_views, {})
        self.assertTrue(
            self._wait_until(lambda: "Unlinked the views of first and second" in self.window.statusBar().currentMessage())
        )

        # Two windows of one image get the new units together: still linked.
        self.window.display_experiment_item(second_id)
        [other] = self.window.additional_stack_display_windows.values()
        self.window._link_views(second.display_id, other.display_id)
        rescale(second_id, 1000.0, "nm")
        self.assertIn(second.display_id, self.window._linked_views)
        np.testing.assert_allclose(view(other), view(second))
        np.testing.assert_allclose(view(second), [2000.0, 4000.0, 1000.0, 3000.0])

    def test_the_linked_badge_never_widens_the_window(self) -> None:
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((3, 10, 12)), name="narrow-first")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((3, 10, 12)), name="narrow-second")
        )
        self.window.display_experiment_item(first_id)
        first = self.window.stack_display_windows[first_id]
        self.window.display_experiment_item(second_id)
        second = self.window.stack_display_windows[second_id]
        self.app.processEvents()
        narrowest = first.minimumSizeHint().width()
        first.resize(narrowest, first.height())
        self.app.processEvents()
        self.window._set_active_window(first_id, first)
        self.window._link_views(first.display_id, second.display_id)
        self.app.processEvents()
        self.assertEqual(first.lbl_active.text(), "Active/L")
        self.assertEqual(first.minimumSizeHint().width(), narrowest)
        self.assertEqual(first.width(), narrowest)
        self.assertEqual(
            first.lbl_active.geometry().right(), first.toolbar.width() - 1
        )
        self.assertFalse(
            first.lbl_active.geometry().intersects(first.btn_save_graph.geometry())
        )

    def test_linked_view_uses_the_active_display_instance(self) -> None:
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((3, 10, 12)), name="linked-duplicate")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((3, 10, 12)), name="linked-target")
        )
        self.window.display_experiment_item(first_id)
        primary = self.window.stack_display_windows[first_id]
        self.window.display_experiment_item(first_id)
        duplicate = next(
            window
            for window in self.window.additional_stack_display_windows.values()
            if window.item_id == first_id
        )
        self.window.display_experiment_item(second_id)
        target = self.window.stack_display_windows[second_id]

        duplicate_key = duplicate.display_id
        self.window._set_active_window(first_id, duplicate)
        self.window._link_views(duplicate_key, second_id)

        self.assertIn(duplicate_key, self.window._linked_views)
        self.assertNotIn(first_id, self.window._linked_views)
        duplicate.viewer.plot.vb.setRange(
            xRange=(2.0, 7.0),
            yRange=(1.0, 6.0),
            padding=0.0,
            disableAutoRange=True,
        )
        self.app.processEvents()
        target_x, target_y = target.viewer.plot.vb.viewRange()
        np.testing.assert_allclose(target_x, [2.0, 7.0])
        np.testing.assert_allclose(target_y, [1.0, 6.0])

        duplicate.slider.setValue(2)
        self.app.processEvents()
        self.assertEqual(target.current_index, 2)
        self.assertEqual(primary.current_index, 0)
        target.slider.setValue(1)
        self.app.processEvents()
        self.assertEqual(duplicate.current_index, 1)
        self.assertEqual(primary.current_index, 0)

        primary.viewer.plot.vb.setRange(
            xRange=(-5.0, -1.0),
            yRange=(-4.0, -2.0),
            padding=0.0,
            disableAutoRange=True,
        )
        self.app.processEvents()
        target_x, target_y = target.viewer.plot.vb.viewRange()
        np.testing.assert_allclose(target_x, [2.0, 7.0])
        np.testing.assert_allclose(target_y, [1.0, 6.0])

    def test_linked_cursor_uses_axis_position_and_unlink_clears_marker(
        self,
    ) -> None:
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 5, 6)), name="cursor-first")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 8, 9)), name="cursor-second")
        )
        self.window.display_experiment_item(first_id)
        self.window.display_experiment_item(second_id)
        first = self.window.stack_display_windows[first_id]
        second = self.window.stack_display_windows[second_id]
        self.window._link_views(first_id, second_id)

        first.signals.linked_cursor_moved.emit(2.25, 3.75)

        self.assertTrue(second.viewer.linked_view_marker.isVisible())
        marker_x, marker_y = second.viewer.linked_view_marker.getData()
        np.testing.assert_allclose(marker_x, [2.25])
        np.testing.assert_allclose(marker_y, [3.75])

        second.signals.linked_cursor_moved.emit(1.5, 2.75)

        self.assertTrue(first.viewer.linked_view_marker.isVisible())
        parent_x, parent_y = first.viewer.linked_view_marker.getData()
        np.testing.assert_allclose(parent_x, [1.5])
        np.testing.assert_allclose(parent_y, [2.75])
        self.window._unlink_view(first_id)
        self.assertFalse(first.viewer.linked_view_marker.isVisible())
        self.assertFalse(second.viewer.linked_view_marker.isVisible())
        self.assertNotIn(first_id, self.window._linked_views)
        self.assertNotIn(second_id, self.window._linked_views)

    def test_shift_mouse_move_emits_linked_axis_coordinates(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 5, 6)), name="shift-cursor")
        )
        self.window.display_experiment_item(item_id)
        viewer = self.window.stack_display_windows[item_id].viewer
        callback = MagicMock()
        viewer.signals.linked_cursor_moved.connect(callback)
        scene_position = viewer.plot.vb.mapViewToScene(QPointF(2.5, 3.5))

        with patch.object(
            QApplication,
            "keyboardModifiers",
            return_value=Qt.KeyboardModifier.ShiftModifier,
        ):
            viewer._mouse_moved((scene_position,))

        callback.assert_called_once()
        x, y = callback.call_args.args
        self.assertAlmostEqual(x, 2.5)
        self.assertAlmostEqual(y, 3.5)

    def test_releasing_shift_clears_both_linked_markers(self) -> None:
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 5, 6)), name="release-first")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 5, 6)), name="release-second")
        )
        self.window.display_experiment_item(first_id)
        self.window.display_experiment_item(second_id)
        first = self.window.stack_display_windows[first_id]
        second = self.window.stack_display_windows[second_id]
        self.window._link_views(first_id, second_id)
        first.viewer.set_linked_view_marker(1.0, 2.0)
        second.viewer.set_linked_view_marker(1.0, 2.0)
        first.viewer._shift_mouse_active = True

        QTest.keyRelease(first.viewer.viewport(), Qt.Key.Key_Shift)
        self.app.processEvents()

        self.assertFalse(first.viewer.linked_view_marker.isVisible())
        self.assertFalse(second.viewer.linked_view_marker.isVisible())

    def test_linked_view_button_prompts_for_compatible_display(self) -> None:
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((3, 5, 6)), name="link-source")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((3, 5, 6)), name="link-target")
        )
        self.window.display_experiment_item(first_id)
        self.window.display_experiment_item(second_id)
        self.window._set_active_window(first_id)
        first = self.window.stack_display_windows[first_id]
        second = self.window.stack_display_windows[second_id]

        with patch.object(
            QInputDialog,
            "getItem",
            return_value=("link-target  [root/link-target]", True),
        ):
            self.window.processing.btn_linked_view.click()

        self.assertEqual(self.window._linked_views[first_id], second_id)
        self.assertEqual(self.window._linked_views[second_id], first_id)
        self.assertEqual(
            self.window.processing.btn_linked_view.text(),
            "Unlink view",
        )
        self.assertEqual(widget_role(self.window.processing.btn_linked_view), "on")
        second.slider.setValue(2)
        self.app.processEvents()
        self.assertEqual(first.current_index, 2)
        first.slider.setValue(1)
        self.app.processEvents()
        self.assertEqual(second.current_index, 1)

    def test_histogram_gradient_ticks_have_dark_outlines(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 4, 5)), name="gradient-handles")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]

        self.assertEqual(len(display.viewer.hist.gradient.ticks), 2)
        for tick in display.viewer.hist.gradient.ticks:
            self.assertEqual(tick.pen.color().name(), "#202020")
            self.assertGreaterEqual(tick.pen.widthF(), 1.5)

    def test_display_defaults_to_unlocked_mean_three_sigma_contrast(self) -> None:
        image = np.arange(20, dtype=np.float64).reshape(4, 5)
        item_id = self.window.add_stack_to_experiment(
            ImageStack(image[np.newaxis, ...], name="default-contrast")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]

        self.assertFalse(display.chk_lock_levels.isChecked())
        self.assertEqual(display._contrast_mode, "mean_sigma")
        mean = float(np.mean(image))
        sigma = float(np.std(image))
        np.testing.assert_allclose(
            display.viewer.hist.getLevels(),
            [mean - 3.0 * sigma, mean + 3.0 * sigma],
        )

    def test_auto_contrast_follows_visible_image_range(self) -> None:
        image = np.tile(
            np.array([0.0, 1.0, 2.0, 3.0, 100.0, 101.0, 102.0, 103.0]),
            (4, 1),
        )
        item_id = self.window.add_stack_to_experiment(
            ImageStack(image[np.newaxis, ...], name="auto-contrast")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.chk_lock_aspect.setChecked(False)
        display.btn_auto_contrast.click()
        display.viewer.plot.vb.setRange(
            xRange=(-0.5, 3.5),
            yRange=(-0.5, 3.5),
            padding=0.0,
        )
        self._wait_for_view_contrast(display)

        np.testing.assert_allclose(
            display.viewer.hist.getLevels(),
            [0.0, 3.0],
        )
        np.testing.assert_array_equal(
            display.viewer.image_item._histogram_image,
            image[:, :4],
        )

    def test_locked_contrast_preserves_levels_while_histogram_updates(self) -> None:
        image = np.tile(
            np.array([0.0, 1.0, 2.0, 3.0, 100.0, 101.0, 102.0, 103.0]),
            (4, 1),
        )
        item_id = self.window.add_stack_to_experiment(
            ImageStack(image[np.newaxis, ...], name="locked-contrast")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.chk_lock_aspect.setChecked(False)
        display.viewer.plot.vb.setRange(
            xRange=(-0.5, 3.5),
            yRange=(-0.5, 3.5),
            padding=0.0,
        )
        QTest.qWait(60)
        display.btn_hist_mean_sigma.click()
        locked_levels = display.viewer.hist.getLevels()
        display.chk_lock_levels.setChecked(True)

        display.viewer.plot.vb.setRange(
            xRange=(3.5, 7.5),
            yRange=(-0.5, 3.5),
            padding=0.0,
        )
        self._wait_for_view_contrast(display)

        np.testing.assert_allclose(
            display.viewer.hist.getLevels(),
            locked_levels,
        )
        np.testing.assert_array_equal(
            display.viewer.image_item._histogram_image,
            image[:, 4:],
        )

    def test_unlocking_contrast_keeps_current_histogram_levels(self) -> None:
        image = np.arange(25, dtype=np.float64).reshape(5, 5)
        item_id = self.window.add_stack_to_experiment(
            ImageStack(image[np.newaxis, ...], name="unlock-contrast")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]

        display.viewer.hist.setLevels(2.5, 18.0)
        display.chk_lock_levels.setChecked(True)
        display.chk_lock_levels.setChecked(False)

        np.testing.assert_allclose(
            display.viewer.hist.getLevels(),
            [2.5, 18.0],
        )

    def test_image_window_can_shrink_horizontally(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 20, 40)), name="resizable")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.app.processEvents()

        self.assertLess(display.minimumSizeHint().width(), 400)
        display.chk_tight_area.setChecked(False)
        display.resize(320, 500)
        self.app.processEvents()

        self.assertLessEqual(display.width(), 340)

    def test_image_histogram_is_hidden_and_toggled_by_hist_button(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 8, 9)), name="hist-toggle")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]

        self.assertFalse(display.btn_hist.isChecked())
        self.assertFalse(display.viewer.hist.isVisible())
        self.assertFalse(display.lbl_hist_low.isVisible())
        self.assertFalse(display.edit_hist_low.isVisible())
        self.assertFalse(display.chk_lock_levels.isVisible())
        self.assertFalse(display.lbl_hist_high.isVisible())
        self.assertFalse(display.edit_hist_high.isVisible())
        self.assertIn("sub", display.lbl_hist_low.text())
        self.assertIn("low/high", display.btn_hist.toolTip())
        self.assertEqual(widget_role(display.btn_hist), "toggle")
        visible_texts = [
            label.text()
            for label in display.findChildren(QLabel)
            if label.isVisible()
        ]
        self.assertFalse(
            any("Auto contrast and Hist" in text for text in visible_texts)
        )

        display.btn_hist.click()
        self.assertTrue(display.btn_hist.isChecked())
        self.assertTrue(display.viewer.hist.isVisible())
        self.assertTrue(display.lbl_hist_low.isVisible())
        self.assertTrue(display.edit_hist_low.isVisible())
        self.assertTrue(display.chk_lock_levels.isVisible())
        self.assertTrue(display.lbl_hist_high.isVisible())
        self.assertTrue(display.edit_hist_high.isVisible())
        self.assertEqual(widget_role(display.btn_hist), "toggle")

        display.btn_hist.click()
        self.assertFalse(display.viewer.hist.isVisible())
        self.assertFalse(display.lbl_hist_low.isVisible())
        self.assertFalse(display.edit_hist_low.isVisible())
        self.assertFalse(display.chk_lock_levels.isVisible())
        self.assertFalse(display.lbl_hist_high.isVisible())
        self.assertFalse(display.edit_hist_high.isVisible())

        display.chk_tight_area.setChecked(True)
        with patch.object(
            display,
            "_schedule_tight_area_resize",
        ) as schedule:
            display.btn_hist.click()
            self.app.processEvents()
        schedule.assert_called_with("width")

    def test_last_activated_image_is_operation_target(self) -> None:
        first_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 8, 9)), name="first")
        )
        second_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((3, 8, 9)), name="second")
        )
        self.window.display_experiment_item(first_id)
        self.window.display_experiment_item(second_id)

        self.window._set_active_window(first_id)
        self.assertEqual(self.window.active_window_id, first_id)
        self.assertEqual(
            self.window.processing.lbl_profile_target.text(),
            "Target: first",
        )

        self.window._set_active_window(second_id)
        self.assertEqual(self.window.active_window_id, second_id)
        self.assertEqual(
            self.window.processing.lbl_drift_target.text(),
            "Target: second",
        )
        self.assertEqual(self.window.processing.spin_reference.maximum(), 2)

    def test_stack_layer_number_control_is_zero_based_and_synchronized(
        self,
    ) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(
                np.zeros((4, 8, 9)),
                name="numbered",
            ).with_linear_axis_ranges(z_range=(0.0, 0.25))
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]

        self.assertFalse(display.layer_controls.isHidden())
        # The layer slider sits under the toolbar, above the image.
        self.assertLess(
            display.layer_controls.mapTo(display, display.layer_controls.rect().topLeft()).y(),
            display.viewer.mapTo(display, display.viewer.rect().topLeft()).y(),
        )
        self.assertEqual(display.spin_layer.minimum(), 0)
        self.assertEqual(display.spin_layer.maximum(), 3)
        self.assertEqual(display.spin_layer.value(), 0)
        display.spin_layer.setValue(3)
        self.assertEqual(display.current_index, 3)
        self.assertEqual(display.slider.value(), 3)
        self.assertEqual(display.spin_layer.text(), "3/3")  # last of 4 layers
        self.assertEqual(display.lbl_layer_info.text(), "0.25")
        display.slider.setValue(1)
        self.assertEqual(display.current_index, 1)
        self.assertEqual(display.spin_layer.value(), 1)
        self.assertEqual(display.spin_layer.text(), "1/3")
        self.assertEqual(display.lbl_layer_info.text(), "0.0833333")

    def test_single_image_hides_layer_controls(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 8, 9)), name="single-image")
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]

        self.assertTrue(display.layer_controls.isHidden())
        self.assertTrue(display.lbl_frame.isHidden())


if __name__ == "__main__":
    unittest.main()
