"""Real mouse events on images: what a press beside the image, on a crosshair
or in the histogram does while a tool waits for the image."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import pyqtgraph as pg
import xarray as xr
from PyQt6.QtCore import QEvent, QPointF, Qt
from PyQt6.QtGui import QMouseEvent
from PyQt6.QtWidgets import QApplication

from pyathina.lineslice import LineSliceWindow
from pyathina.models import ImageStack
from tests.main_window_case import MainWindowTestCase, set_scaling
from tests.qt_cleanup import dispose
from tests.settled import settle

NONE, LEFT = Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton
MOVE, PRESS = QEvent.Type.MouseMove, QEvent.Type.MouseButtonPress
RELEASE, DOUBLE = QEvent.Type.MouseButtonRelease, QEvent.Type.MouseButtonDblClick


def send(port, kind, place, button, buttons) -> None:
    place = QPointF(place)
    QApplication.sendEvent(port, QMouseEvent(
        kind, place, port.mapToGlobal(place), button, buttons, Qt.KeyboardModifier.NoModifier,
    ))
    QApplication.processEvents()


def click(port, place) -> None:
    send(port, MOVE, place, NONE, NONE)
    send(port, PRESS, place, LEFT, LEFT)
    send(port, RELEASE, place, LEFT, NONE)


def double_click(port, place) -> None:
    click(port, place)
    send(port, DOUBLE, place, LEFT, LEFT)
    send(port, RELEASE, place, LEFT, NONE)


def drag(port, start, end) -> None:
    send(port, MOVE, start, NONE, NONE)
    send(port, PRESS, start, LEFT, LEFT)
    for part in (0.25, 0.5, 0.75, 1.0):
        send(port, MOVE, start + (end - start) * part, NONE, LEFT)
    send(port, RELEASE, end, LEFT, NONE)


def every_move(test: unittest.TestCase) -> None:
    """pyqtgraph leaves out moves that come faster than a mouse sends them."""
    test.addCleanup(pg.setConfigOption, "mouseRateLimit", pg.getConfigOption("mouseRateLimit"))
    pg.setConfigOption("mouseRateLimit", 0)


def seen_at(graphics, box, x: float, y: float) -> QPointF:
    return QPointF(graphics.mapFromScene(box.mapViewToScene(QPointF(x, y))))


def upper_level(graphics, histogram) -> tuple[QPointF, QPointF]:
    """The upper level line of a histogram, and a place 25 pixels lower."""
    line = histogram.vb.mapViewToScene(QPointF(0.0, histogram.getLevels()[1])).y()
    place = QPointF(graphics.mapFromScene(QPointF(histogram.vb.sceneBoundingRect().center().x(), line)))
    return place, place + QPointF(0.0, 25.0)


class ImageMouseTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        every_move(self)

    def open_image(self, stack: ImageStack, histogram: bool = False):
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        display.btn_hist.setChecked(histogram)
        settle()
        return item_id, display.viewer

    def test_the_contrast_is_set_while_a_tool_waits_for_the_image(self) -> None:
        data = np.where(np.arange(60)[None, :, None] > 30, 200.0, 100.0) * np.ones((3, 60, 60))
        data += np.linspace(0.0, 1e-6, 60)  # (a histogram needs two values)
        _item_id, viewer = self.open_image(ImageStack(data, name="Fe"), histogram=True)
        for tool in ("rectangle", "line"):
            with self.subTest(tool):
                self.window.start_active_drawing(tool)
                before, drawn = viewer.hist.getLevels(), viewer.selection_geometry()
                drag(viewer.viewport(), *upper_level(viewer, viewer.hist))
                self.assertLess(viewer.hist.getLevels()[1], before[1])
                self.assertEqual(viewer.selection_geometry(), drawn)
                # The tool goes on waiting, also for a press on the axis: so an
                # area can start at the very edge.
                start = seen_at(viewer, viewer.plot.vb, -0.5, 30.0) - QPointF(6.0, 0.0)
                drag(viewer.viewport(), start, seen_at(viewer, viewer.plot.vb, 20.0, 50.0))
                self.assertEqual(viewer.selection_geometry()["type"], tool)
                if tool == "rectangle":
                    self.assertAlmostEqual(viewer.selection_geometry()["bounds"][0], -0.5)
        self.window.start_active_drawing("polygon")
        corners = ((10, 40), (10, 55), (40, 55), (40, 40))
        for number, corner in enumerate(corners):
            if number == 2:
                drag(viewer.viewport(), *upper_level(viewer, viewer.hist))
                double_click(viewer.viewport(), upper_level(viewer, viewer.hist)[1])
            place = seen_at(viewer, viewer.plot.vb, *corner)
            (click if number < 3 else double_click)(viewer.viewport(), place)
        np.testing.assert_allclose(viewer.selection_geometry()["points"], corners, atol=0.5)
        self.window.plot_z_profile()
        np.testing.assert_allclose(self.window.z_profile_window._y, 200.0, atol=1e-3)

    def test_a_click_beside_a_zoomed_image_drifts_nothing(self) -> None:
        data = np.random.default_rng(0).normal(100.0, 5.0, (4, 80, 80))
        data[:, 40:43, 40:43] = 500.0
        item_id, viewer = self.open_image(ImageStack(data, name="Fe"), histogram=True)
        viewer.plot.vb.setRange(xRange=(30, 50), yRange=(30, 50), padding=0)
        settle()
        display = self.window.stack_display_windows[item_id]
        self.window.set_manual_drift_enabled(True)
        viewer.set_crosshair_position(41.0, 41.0)
        self.window.set_manual_drift_anchor()
        self.window.set_click_to_drift(True)
        display.set_frame(1)
        for item in (viewer.plot.getAxis("left"), viewer.hist.vb):
            click(viewer.viewport(), QPointF(viewer.mapFromScene(item.sceneBoundingRect().center())))
            self.assertEqual(display.current_index, 1)
            np.testing.assert_array_equal(self.window.experiment.get(item_id).stack.data[1], data[1])
        # On the feature it goes on to the next layer.
        click(viewer.viewport(), seen_at(viewer, viewer.plot.vb, 41.0, 41.0))
        self.assertEqual(display.current_index, 2)

    def test_the_first_drag_after_plot_xps_profile_moves_a_crosshair(self) -> None:
        _item_id, viewer = self.open_image(ImageStack(np.random.default_rng(0).random((2, 60, 60)), name="Fe"))
        self.window.launch_xps_profile()
        settle()
        for number, place in enumerate(((12.0, 14.0), (45.0, 20.0))):
            start = viewer.get_xps_scale_points()[number]
            drag(viewer.viewport(), *(seen_at(viewer, viewer.plot.vb, *one) for one in (start, place)))
            np.testing.assert_allclose(viewer.get_xps_scale_points()[number], place, atol=0.5)
            self.assertFalse(viewer.has_line_profile_roi())
        # Elsewhere a drag draws the line, that the tool still waits for: also
        # right beside a crosshair, between its arms.
        start = seen_at(viewer, viewer.plot.vb, *place) + QPointF(9.0, 9.0)
        drag(viewer.viewport(), start, seen_at(viewer, viewer.plot.vb, 10.0, 42.0))
        self.assertIsNone(viewer.marquee.marquee())
        np.testing.assert_allclose(viewer.get_xps_scale_points()[1], place, atol=0.5)
        ends = [viewer.plot.vb.mapSceneToView(viewer.mapToScene(start.toPoint())), QPointF(10.0, 42.0)]
        np.testing.assert_allclose(
            viewer.get_line_profile_points(), [(end.x(), end.y()) for end in ends], atol=0.5
        )

    def test_set_scaling_with_a_polygon_and_its_t_profile(self) -> None:
        data = np.random.default_rng(1).normal(50.0, 10.0, (3, 4, 40, 40))
        stack = ImageStack.from_xarray(xr.DataArray(data, dims=("t", "z", "y", "x")), name="Fe")
        item_id, viewer = self.open_image(stack)
        self.window.start_active_drawing("polygon")
        for corner in ((8, 8), (30, 10), (28, 30)):
            click(viewer.viewport(), seen_at(viewer, viewer.plot.vb, *corner))
        double_click(viewer.viewport(), seen_at(viewer, viewer.plot.vb, 10, 28))
        corners = np.array(viewer.selection_geometry()["points"])
        self.window.plot_t_profile()
        before = np.array(self.window.t_profile_window._y)
        with patch("sys.excepthook") as uncaught:
            set_scaling(self.window, self.window.experiment.get(item_id), (0.0, 3.9), (0.0, 3.9))
            QApplication.processEvents()
        uncaught.assert_not_called()
        np.testing.assert_allclose(viewer.selection_geometry()["points"], corners / 10.0)
        np.testing.assert_allclose(self.window.t_profile_window._y, before)
        # Its corners can be dragged as before.
        corner = viewer.selection_geometry()["points"][2]
        drag(viewer.viewport(), *(seen_at(viewer, viewer.plot.vb, *one) for one in (corner, (3.4, 3.4))))
        np.testing.assert_allclose(viewer.selection_geometry()["points"][2], (3.4, 3.4), atol=0.05)


class PlaneProfileMouseTests(unittest.TestCase):
    def test_the_contrast_is_set_while_the_line_tool_waits(self) -> None:
        app = QApplication.instance() or QApplication([])
        every_move(self)
        window = LineSliceWindow()
        self.addCleanup(dispose, window)
        window.resize(900, 600)
        window.show()
        distance, energy = np.linspace(0.0, 4.0, 41), np.linspace(700.0, 710.0, 11)
        window.set_slice(
            distance, energy, np.add.outer(energy, distance), "Fe", ((0, 0), (4, 0)), 1,
            x_label="distance (µm)", y_label="Photon energy (eV)",
        )
        window.hist.show()
        app.processEvents()
        settle()
        window.start_line_profile_drawing()
        before, port = window.hist.getLevels(), window.graphics.viewport()
        drag(port, *upper_level(window.graphics, window.hist))
        self.assertLess(window.hist.getLevels()[1], before[1])
        self.assertFalse(window.line_roi.isVisible())
        ends = ((1.0, 702.0), (3.0, 708.0))
        drag(port, *(seen_at(window.graphics, window.plot.vb, *one) for one in ends))
        self.assertTrue(window.line_roi.isVisible())


if __name__ == "__main__":
    unittest.main()
