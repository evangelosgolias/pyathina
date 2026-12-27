"""Image windows and complex data (eleventh hunt, EC): areas, views and
what they read on axes that fall, are uneven or have one point, by real
mouse events."""

from __future__ import annotations

import os
import sys
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QEvent, QPointF, QRectF, Qt
from PyQt6.QtGui import QMouseEvent
from PyQt6.QtWidgets import QApplication, QDialog, QMenu

from pyathina import app_scaling
from pyathina.complex_dialogs import CombineComplexDialog
from pyathina.experiment import Experiment
from pyathina.models import ImageStack
from pyathina.viewer import FiniteLevelsImageItem
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose

PLAIN = Qt.KeyboardModifier.NoModifier
SHIFT = Qt.KeyboardModifier.ShiftModifier
ALT = Qt.KeyboardModifier.AltModifier


def image_stack(values, x, y, *, units=("µm", "µm"), name="image") -> ImageStack:
    """``values`` (layers, rows, columns) with these x and y."""
    stack = ImageStack(np.asarray(values), name=name)
    for axis, coords, unit in (("x", x, units[0]), ("y", y, units[1])):
        stack.data_array = stack.data_array.assign_coords(
            {axis: (axis, np.asarray(coords, dtype=float), {"units": unit})}
        )
    return ImageStack.from_xarray(stack.data_array, name=name)


class ImageWindowCase(MainWindowTestCase):
    """An image window, and the mouse on it at places on its axes."""

    def open(self, stack: ImageStack):
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.app.processEvents()
        self.window._set_active_window(item_id)
        return display

    @staticmethod
    def place(display, x: float, y: float) -> QPointF:
        """Where a point of the image is in the window, in its pixels."""
        scene = display.viewer.plot.vb.mapViewToScene(QPointF(x, y))
        return QPointF(display.viewer.mapFromScene(scene))

    def mouse(self, display, kind: QEvent.Type, place: QPointF, modifiers=PLAIN) -> None:
        left, none = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
        viewport = display.viewer.viewport()
        QApplication.sendEvent(viewport, QMouseEvent(
            kind,
            place,
            QPointF(viewport.mapToGlobal(place.toPoint())),
            none if kind == QEvent.Type.MouseMove else left,
            none if kind == QEvent.Type.MouseButtonRelease else left,
            modifiers,
        ))

    def drag_from(self, display, start: QPointF, end: QPointF, modifiers=PLAIN) -> None:
        """A drag between two places of the window."""
        self.mouse(display, QEvent.Type.MouseButtonPress, start, modifiers)
        for step in (0.25, 0.5, 0.75, 1.0):
            time.sleep(0.012)  # pyqtgraph passes over moves in quicker succession
            self.mouse(display, QEvent.Type.MouseMove, start + (end - start) * step, modifiers)
        self.mouse(display, QEvent.Type.MouseButtonRelease, end, modifiers)
        self.app.processEvents()

    def drag(self, display, start, end, modifiers=PLAIN) -> None:
        """A drag between two points of the image."""
        self.drag_from(display, self.place(display, *start), self.place(display, *end), modifiers)

    def click(self, display, x: float, y: float, *, double: bool = False) -> None:
        place = self.place(display, x, y)
        kinds = [QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease]
        if double:
            kinds += [QEvent.Type.MouseButtonDblClick, QEvent.Type.MouseButtonRelease]
        for kind in kinds:
            self.mouse(display, kind, place)
        self.app.processEvents()


class AreaTests(ImageWindowCase):
    def test_the_rectangle_of_use_roi_can_be_resized_where_an_axis_falls(self) -> None:
        up, down = np.arange(40) * 0.1, np.arange(39, -1, -1) * 0.1
        for x, y in ((up, down), (down, up)):
            display = self.open(image_stack(np.zeros((1, 40, 40)), x, y))
            self.window.show_active_roi(True)
            left, top, width, height = display.viewer.get_roi_bounds()
            np.testing.assert_allclose((left, top, width, height), (0.95, 0.95, 2.0, 2.0))
            corner = (left + width, top + height)
            self.drag(display, corner, (corner[0] + 0.5, corner[1] + 0.5))
            np.testing.assert_allclose(
                display.viewer.get_roi_bounds(), (left, top, 2.5, 2.5), atol=0.02
            )

    def test_a_polygon_around_the_whole_image_takes_all_of_it(self) -> None:
        for x, y in (
            (np.arange(20.0), np.arange(16.0)),
            (np.arange(20) * 0.1, np.arange(15, -1, -1) * 0.1),
            (100.3 + np.arange(20) * 0.07, 55.1 + np.arange(16) * 0.07),
        ):
            display = self.open(image_stack(np.zeros((1, 16, 20)), x, y))
            left, right = sorted((x[0], x[-1]))
            top, bottom = sorted((y[0], y[-1]))
            # Outside the image, as someone does who wants all of it.
            out = 0.7 * abs(x[1] - x[0])
            display.viewer.plot.vb.setRange(
                xRange=(left - 3 * out, right + 3 * out), yRange=(top - 3 * out, bottom + 3 * out),
                padding=0.0,
            )
            self.app.processEvents()
            self.window.start_active_drawing("polygon")
            self.click(display, left - out, top - out)
            self.click(display, right + out, top - out)
            self.click(display, right + out, bottom + out)
            self.click(display, left - out, bottom + out, double=True)
            self.assertEqual(display.viewer.selection_mask().sum(), 16 * 20)

    def test_a_rectangle_is_drawn_on_an_image_of_one_row(self) -> None:
        up = np.arange(50) * 0.1
        for shape, x, y in (((1, 1, 50), up, [3.0]), ((1, 50, 1), [3.0], up)):
            display = self.open(image_stack(np.zeros(shape), x, y))
            across = display.viewer._image_rect()
            start = across.topLeft() + QPointF(0.2 * across.width(), 0.2 * across.height())
            end = across.topLeft() + QPointF(0.6 * across.width(), 0.8 * across.height())
            self.drag(display, (start.x(), start.y()), (end.x(), end.y()), SHIFT)
            self.assertEqual(display.viewer.active_selection_type(), "rectangle")
            # Pixels 9.5 or 10 to 29.5 of the 50 along the row are touched, a
            # mouse pixel more or less.
            self.assertIn(display.viewer.selection_mask().sum(), range(20, 32))

    def test_a_line_that_was_cleared_does_not_come_back_with_the_next_profile(self) -> None:
        display = self.open(image_stack(np.zeros((2, 40, 40)), np.arange(40.0), np.arange(40.0)))
        shapes = self.window.processing.draw_shape_buttons
        shapes["line"].click()
        self.drag(display, (5.0, 5.0), (30.0, 20.0))
        self.assertTrue(display.viewer.has_line_profile_roi())
        shapes["clear"].click()
        self.window.launch_line_profile_shortcut()  # L: "Draw a line ROI in the active image window."
        self.assertFalse(display.viewer.has_line_profile_roi())
        self.drag(display, (5.0, 30.0), (30.0, 30.0))
        (x0, y0), (x1, y1) = display.viewer.get_line_profile_points()
        np.testing.assert_allclose((x0, y0, x1, y1), (5.0, 30.0, 30.0, 30.0), atol=0.2)
        self.assertGreater(len(self.window.line_profile_window._y), 20)

    def test_the_menu_of_the_rectangle_is_about_the_rectangle_beside_a_circle(self) -> None:
        values = np.zeros((2, 40, 40))
        values[:, 10:30, 10:30] = np.array([100.0, 200.0])[:, None, None]
        display = self.open(image_stack(values, np.arange(40.0), np.arange(40.0)))
        viewer = display.viewer
        viewer.set_selection_geometry({"type": "circle", "bounds": [1.0, 1.0, 6.0, 6.0]})
        self.window.processing.chk_alignment_roi.setChecked(True)  # Use ROI: the middle of the image
        chosen = []

        def choose(menu, *_args) -> None:
            entries = {action.text(): action for action in menu.actions() if action.text()}
            chosen.append(entries["Save ROI"].isEnabled())
            entries["Z-profile"].trigger()

        with patch.object(QMenu, "exec", choose):
            self.click(display, 20.0, 20.0)
        self.assertEqual(chosen, [True])
        self.assertEqual(viewer.selection_geometry()["bounds"], [9.5, 9.5, 20.0, 20.0])
        np.testing.assert_allclose(self.window.z_profile_window._y, [100.0, 200.0])
        self.assertTrue(self.window.processing.chk_alignment_roi.isChecked())


class ViewTests(ImageWindowCase):
    def view(self, display) -> list:
        return [list(span) for span in display.viewer.plot.vb.viewRange()]

    def zoom(self, display, x_range, y_range) -> None:
        display.viewer.marquee.push_history()
        display.viewer.plot.vb.setRange(xRange=x_range, yRange=y_range, padding=0.0)
        self.app.processEvents()

    def test_a_window_shows_its_image_when_the_part_zoomed_to_is_cropped_away(self) -> None:
        display = self.open(image_stack(np.zeros((1, 30, 60)), np.arange(60) * 0.1, np.arange(30) * 0.1))
        cropped = image_stack(np.zeros((1, 30, 20)), np.arange(20) * 0.1, np.arange(30) * 0.1)
        self.zoom(display, (0.5, 1.5), (1.0, 2.0))
        display.set_stack(cropped)  # what is zoomed to is still there
        np.testing.assert_allclose(self.view(display), [[0.5, 1.5], [1.0, 2.0]])
        display.set_stack(image_stack(np.zeros((1, 30, 60)), np.arange(60) * 0.1, np.arange(30) * 0.1))
        self.zoom(display, (4.0, 5.0), (1.0, 2.0))
        display.set_stack(cropped)
        np.testing.assert_allclose(self.view(display), [[-0.05, 1.95], [-0.05, 2.95]])

    def scale(self, display, x_range, y_range, unit: str) -> None:
        """Data > Set Scaling… of the window's image: first and last x and y."""
        class Dialog:
            def __init__(self, *_args) -> None: ...

            def exec(self):
                return QDialog.DialogCode.Accepted

            def deleteLater(self) -> None: ...  # noqa: N802 (Qt API)

            def scaling(self):
                names = {axis: axis for axis in "xyz"}
                return {"x": x_range, "y": y_range, "z": None}, names, {"x": unit, "y": unit, "z": ""}

        with patch.object(app_scaling, "DatasetScalingDialog", Dialog):
            self.window.set_item_scaling(display.item_id)
        self.app.processEvents()

    def test_previous_view_and_the_marquee_stay_on_their_pixels_when_the_image_is_scaled(self) -> None:
        display = self.open(
            image_stack(np.zeros((1, 100, 100)), np.arange(100.0), np.arange(100.0), units=("px", "px"))
        )
        marquee = display.viewer.marquee
        self.zoom(display, (20.0, 60.0), (30.0, 70.0))
        marquee.set_marquee(QRectF(25.0, 35.0, 10.0, 20.0))
        # 10 nm a pixel, y from the bottom up: y = 990 − 10·row.
        self.scale(display, (0.0, 990.0), (990.0, 0.0), "nm")
        np.testing.assert_allclose(self.view(display), [[200.0, 600.0], [290.0, 690.0]])
        shown = marquee.marquee()
        np.testing.assert_allclose(
            (shown.left(), shown.right(), shown.top(), shown.bottom()), (250.0, 350.0, 440.0, 640.0)
        )
        self.assertTrue(marquee.previous_view())  # the whole image, as before the zoom
        np.testing.assert_allclose(self.view(display), [[-5.0, 995.0], [-5.0, 995.0]])

    def test_a_turned_line_and_polygon_stay_on_their_pixels_when_the_image_is_scaled(self) -> None:
        display = self.open(
            image_stack(np.zeros((1, 100, 100)), np.arange(100.0), np.arange(100.0), units=("px", "px"))
        )
        viewer = display.viewer
        viewer.set_selection_geometry(
            {"type": "polygon", "points": [[60.0, 60.0], [80.0, 60.0], [80.0, 85.0]]}
        )
        viewer._set_line_roi_points(QPointF(20.0, 20.0), QPointF(50.0, 20.0))
        viewer.set_line_profile_defined()
        self.app.processEvents()
        for x, y, roi in ((35.0, 20.0, viewer.line_roi), (75.0, 65.0, viewer.polygon_roi)):
            grip = self.place(display, x, y)
            self.drag_from(display, grip, grip + QPointF(60.0, 0.0), ALT)
            self.assertGreater(abs(roi.angle()), 10.0)
        line = np.array(viewer.get_line_profile_points())
        polygon = np.array(viewer.selection_geometry()["points"])
        self.scale(display, (0.0, 990.0), (0.0, 990.0), "nm")  # 10 nm a pixel
        np.testing.assert_allclose(viewer.get_line_profile_points(), 10.0 * line, atol=1e-6)
        np.testing.assert_allclose(
            viewer.selection_geometry()["points"], 10.0 * polygon, atol=1e-6
        )

    def test_every_row_is_drawn_where_energies_were_measured_twice(self) -> None:
        # Circular plus and minus at 706, 708 and 720 eV: six rows, one value each.
        energies = np.repeat([706.0, 708.0, 720.0], 2)
        rows = np.repeat(np.arange(6.0)[:, None], 4, axis=1)
        display = self.open(image_stack(rows[None], np.arange(4.0), energies, units=("µm", "eV")))
        area = display.viewer._image_rect()
        self.assertEqual((area.top(), area.bottom()), (705.0, 726.0))
        item = display.viewer.image_item
        item.render()
        greys = [item.qimage.pixelColor(1, row).red() for row in range(item.qimage.height())]
        self.assertEqual(len(set(greys)), 6)
        self.assertEqual(greys, sorted(greys))

    def test_a_manual_drift_goes_on_after_the_image_is_scaled(self) -> None:
        """The anchor and the crosshair stay on their pixels."""
        values = np.zeros((2, 64, 64))
        values[0, 20, 30] = values[1, 23, 34] = 1.0
        display = self.open(image_stack(values, np.arange(64.0), np.arange(64.0), units=("px", "px")))
        self.window.set_manual_drift_enabled(True)
        display.viewer.set_crosshair_position(30.0, 20.0)
        self.window.set_manual_drift_anchor()
        self.scale(display, (0.0, 6.3), (6.3, 0.0), "µm")  # y = 6.3 − 0.1·row
        np.testing.assert_allclose(display.viewer.get_crosshair_position(), (3.0, 4.3))
        display.set_frame(1)
        display.viewer.set_crosshair_position(3.4, 4.0)
        self.window.drift_current_image_manually()
        moved = display.stack.data[1]
        self.assertEqual(np.unravel_index(np.nanargmax(moved), moved.shape), (20, 30))
        self.assertAlmostEqual(float(np.nanmax(moved)), 1.0, places=5)

    def test_a_circle_of_one_click_is_painted_after_the_image_is_scaled(self) -> None:
        """Of size 0 it raised an error at every paint."""
        display = self.open(image_stack(np.zeros((1, 40, 40)), np.arange(40.0), np.arange(40.0)))
        self.window.start_active_drawing("circle")
        self.click(display, 20.0, 10.0)
        self.scale(display, (100.0, 178.0), (100.0, 178.0), "nm")
        viewer = display.viewer
        with patch.object(sys, "excepthook") as raised:
            viewer.grab()
        raised.assert_not_called()
        x, y, width, height = viewer.selection_geometry()["bounds"]
        np.testing.assert_allclose((x, y), (140.0, 120.0), atol=0.5)
        self.assertGreater(min(width, height), 0.0)
        viewer.set_selection_geometry({"type": "ellipse", "bounds": [120.0, 120.0, 0.0, 0.0]})
        with patch.object(sys, "excepthook") as raised:
            viewer.grab()
        raised.assert_not_called()


class LevelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_automatic_levels_leave_infinite_pixels_out_in_every_precision(self) -> None:
        for number_type in (np.float16, np.float32, np.float64):
            values = np.arange(12, dtype=number_type).reshape(3, 4)
            values[1, 1], values[2, 0] = np.inf, -np.inf
            item = FiniteLevelsImageItem(axisOrder="row-major")
            item.setImage(values)
            self.assertEqual(tuple(item.levels), (0.0, 11.0), number_type.__name__)


class ComplexDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_combine_reads_every_spelling_of_degrees(self) -> None:
        """NeXus files write "degree"; it was taken for radians."""
        experiment = Experiment()
        for unit, degrees in (
            ("°", True), ("deg", True), ("degree", True), ("degrees", True), ("Degrees ", True),
            ("rad", False), ("", False),
        ):
            items = []
            for name in ("obj_magnitude", "obj_phase"):
                stack = ImageStack(np.ones((1, 2, 2)), name=name)
                if name == "obj_phase":
                    stack.data_array.attrs["units"] = unit
                items.append(experiment.add_stack(stack, name=name))
            dialog = CombineComplexDialog(items)
            self.addCleanup(dispose, dialog)
            self.assertEqual(dialog.mode(), "magnitude_phase")
            self.assertEqual(dialog.degrees(), degrees, unit)


if __name__ == "__main__":
    unittest.main()
