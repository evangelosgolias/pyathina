"""The Slice viewer's drawing tools and bands, by the real mouse and keys:
what Average and Line width take, Draw line, Draw path and Draw area."""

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
from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt6.QtGui import QMouseEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMenu

from pyathina.models import ImageStack
from pyathina.shortcut_cheatsheet import native_shortcut_text
from tests.main_window_case import MainWindowTestCase

LEFT, NONE = Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier


class SliceDrawingCase(MainWindowTestCase):
    CLEAR_SETTINGS = ("slice_viewer",)

    def setUp(self) -> None:
        super().setUp()
        # pyqtgraph passes over moves that follow each other fast.
        rate = pg.getConfigOption("mouseRateLimit")
        pg.setConfigOption("mouseRateLimit", -1)
        self.addCleanup(pg.setConfigOption, "mouseRateLimit", rate)
        values = np.random.default_rng(3).normal(100.0, 10.0, (20, 30, 40))
        self.viewer = self.view(ImageStack(values, name="map"))

    def view(self, stack: ImageStack):
        item = self.window.experiment.add_stack(stack, name=stack.name)
        self.window._refresh_browser()
        self.window.open_slice_viewer([item.item_id])
        viewer = self.window.slice_viewer_windows[item.item_id]
        viewer.resize(1200, 560)
        return viewer

    def press(self, button) -> None:
        QTest.mouseClick(button, LEFT, NONE, button.rect().center())

    def at(self, place, axis="z") -> QPoint:
        """Where ``place`` (across, up) is on the view, once it is laid out."""
        view, sizes = self.viewer.views[axis], []

        def laid_out() -> bool:  # the column opens beside the views, and they give way
            sizes.append(view.box.sceneBoundingRect())
            return len(sizes) > 3 and sizes[-1].width() > 50 and sizes[-3:] == sizes[-1:] * 3

        self.assertTrue(self._wait_until(laid_out))
        return view.graphics.mapFromScene(view.box.mapViewToScene(QPointF(*place)))

    def click(self, place, axis="z") -> None:
        point = self.at(place, axis)
        viewport = self.viewer.views[axis].graphics.viewport()
        QTest.mouseMove(viewport, point)
        QTest.mouseClick(viewport, LEFT, NONE, point)

    def double_click(self, place, axis="z") -> None:
        """As a mouse does it: the click, then a double-click for the second
        press (QTest.mouseDClick sends two presses before)."""
        self.click(place, axis)
        viewport, point = self.viewer.views[axis].graphics.viewport(), self.at(place, axis)
        QApplication.sendEvent(viewport, QMouseEvent(
            QEvent.Type.MouseButtonDblClick, QPointF(point), QPointF(viewport.mapToGlobal(point)), LEFT, LEFT, NONE,
        ))
        QTest.mouseRelease(viewport, LEFT, NONE, point)

    def drag(self, start, end, axis="z") -> None:
        first, last = self.at(start, axis), self.at(end, axis)
        viewport = self.viewer.views[axis].graphics.viewport()
        QTest.mouseMove(viewport, first)
        QTest.mousePress(viewport, LEFT, NONE, first)
        for step in (1, 2, 3, 4):
            QTest.mouseMove(viewport, first + (last - first) * step / 4)
        QTest.mouseRelease(viewport, LEFT, NONE, last)

    def key(self, key, axis="z") -> None:
        QTest.keyClick(self.viewer.views[axis].graphics, key)

    def points(self):
        return [] if self.viewer.line_roi is None else self.viewer.line_points()

    def assert_points(self, *places) -> None:
        self.assertEqual(len(self.points()), len(places))
        np.testing.assert_allclose(self.points(), places, atol=0.3)


class BandTests(SliceDrawingCase):
    def shown(self, kind: str) -> dict:
        """(view, line): the range its band has, of those that show."""
        return {
            (view.cut.axis, axis): tuple(band.getRegion())
            for view in self.viewer.views.values()
            for axis, band in getattr(view, kind).items() if band.isVisible()
        }

    def test_average_shows_around_every_line_as_wide_as_the_slices_it_takes(self) -> None:
        self.assertEqual(self.shown("average_bands"), {})
        values = np.zeros((7, 9, 12))
        uneven = np.r_[np.arange(4.0), 5.0, 9.0, 10.0]
        stack = ImageStack.from_xarray(xr.DataArray(
            values, dims=("z", "y", "x"), coords={"z": uneven, "y": -np.arange(9.0), "x": np.arange(12.0)},
        ), name="uneven")
        self.viewer = self.view(stack)
        for average, places in ((1, (3, 4, 5)), (3, (3, 4, 5)), (4, (0, 8, 11)), (99, (3, 4, 5))):
            self.viewer.spin_average.setValue(average)
            for axis, index in zip("zyx", places):
                self.viewer.set_index(axis, index)
            expected = {}
            for axis, index, size in zip("zyx", places, values.shape):
                # The slices averaged, counted out here, and their outer edges.
                first = index - (average - 1) // 2
                taken = [i for i in range(first, first + average) if 0 <= i < size]
                edges = stack.axis_edges(axis)[[taken[0], taken[-1] + 1]]
                for view in "zyx":
                    if view != axis and average > 1:
                        expected[view, axis] = tuple(sorted(edges))
            with self.subTest(average=average):
                shown = self.shown("average_bands")
                self.assertEqual(shown.keys(), expected.keys())
                for key, edges in expected.items():
                    np.testing.assert_allclose(shown[key], edges)
        # Without a profile there is nothing that Line width averages.
        self.viewer.spin_line_width.setValue(3)
        self.assertEqual(self.shown("width_bands"), {})

    def test_average_and_line_width_on_one_line_look_different(self) -> None:
        self.viewer.spin_average.setValue(3)
        self.viewer.spin_line_width.setValue(7)
        self.press(self.viewer.btn_profiles)  # the crossing curves: Line width around every line
        average, width = self.shown("average_bands"), self.shown("width_bands")
        self.assertEqual((len(average), average.keys()), (6, width.keys()))
        edges = self.viewer.stack.axis_edges("x")
        index = self.viewer.indices["x"]
        np.testing.assert_allclose(average["z", "x"], edges[[index - 1, index + 2]])
        np.testing.assert_allclose(width["z", "x"], edges[[index - 3, index + 4]])
        view = self.viewer.views["z"]
        self.assertEqual(view.average_bands["x"].brush.style(), Qt.BrushStyle.SolidPattern)
        self.assertEqual(view.average_bands["x"].lines[0].pen.style(), Qt.PenStyle.NoPen)
        self.assertEqual(view.width_bands["x"].brush.style(), Qt.BrushStyle.NoBrush)
        self.assertEqual(view.width_bands["x"].lines[0].pen.dashPattern(), [4.0, 4.0])
        # A line dragged from inside its band still moves the cut.
        self.press(self.viewer.btn_profiles)
        self.drag((index, 4.0), (8.0, 4.0))
        self.assertEqual(self.viewer.indices["x"], 8)


class DrawTests(SliceDrawingCase):
    def test_draw_line_is_one_drag(self) -> None:
        self.press(self.viewer.btn_line)
        self.drag((5.0, 5.0), (30.0, 20.0))
        self.assertFalse(self.viewer.btn_line.isChecked())
        self.assert_points((5.0, 5.0), (30.0, 20.0))

    def test_draw_path_takes_clicks_only(self) -> None:
        cuts = dict(self.viewer.indices)
        self.press(self.viewer.btn_path)
        self.drag((5.0, 5.0), (30.0, 20.0))  # draws nothing
        self.assertEqual(self.points(), [])
        self.assertTrue(self.viewer.btn_path.isChecked())
        self.click((5.0, 5.0))
        self.assertIsNotNone(self.viewer._first_point)  # no line yet: a square
        self.click((20.0, 8.0))
        self.assertIsNone(self.viewer._first_point)
        self.drag((20.0, 8.0), (33.0, 25.0))  # neither ends it nor moves a point
        self.assert_points((5.0, 5.0), (20.0, 8.0))
        self.assertTrue(self.viewer.btn_path.isChecked())
        self.double_click((30.0, 20.0))
        self.assertFalse(self.viewer.btn_path.isChecked())
        self.assert_points((5.0, 5.0), (20.0, 8.0), (30.0, 20.0))
        self.assertEqual(self.viewer.indices, cuts)
        # Done: now a point can be dragged.
        self.drag((20.0, 8.0), (20.0, 15.0))
        self.assert_points((5.0, 5.0), (20.0, 15.0), (30.0, 20.0))

    def test_a_slow_click_that_shook_is_a_point(self) -> None:
        self.press(self.viewer.btn_path)
        viewport = self.viewer.views["z"].graphics.viewport()
        place = self.at((10.0, 10.0))
        scene = self.viewer.views["z"].graphics.scene()
        with patch.object(scene, "minDragTime", -1.0):  # as if held for long
            QTest.mousePress(viewport, LEFT, NONE, place)
            QTest.mouseMove(viewport, place + QPoint(2, 1))
            QTest.mouseRelease(viewport, LEFT, NONE, place + QPoint(2, 1))
        self.assertEqual(len(self.viewer._pending), 1)

    def test_backspace_takes_the_last_point_back(self) -> None:
        self.viewer.draw_area("z", (2.0, 2.0), (6.0, 6.0))
        self.press(self.viewer.btn_path)
        places = ((5.0, 5.0), (20.0, 8.0), (30.0, 20.0))
        for place in places:
            self.click(place)
        self.key(Qt.Key.Key_Backspace)
        self.assert_points(*places[:2])
        self.assertEqual(self.viewer.panel.line.curve.getData()[0].size, self.viewer.line_result()[3].size)
        self.key(Qt.Key.Key_Backspace)
        self.assertEqual((self.points(), len(self.viewer._pending)), ([], 1))
        for _ in range(3):  # no point left: nothing else goes
            self.key(Qt.Key.Key_Backspace)
        self.assertIsNone(self.viewer._first_point)
        self.assertIsNotNone(self.viewer.area_roi)
        self.assertTrue(self.viewer.btn_path.isChecked())
        self.click((3.0, 25.0))
        self.click((12.0, 25.0))
        self.key(Qt.Key.Key_Return)
        self.assertFalse(self.viewer.btn_path.isChecked())
        self.assert_points((3.0, 25.0), (12.0, 25.0))

    def test_a_click_on_the_path_before_changes_nothing_of_it(self) -> None:
        self.viewer.draw_path("z", [(5.0, 5.0), (25.0, 5.0), (30.0, 20.0)])
        self.press(self.viewer.btn_path)
        self.click((15.0, 5.0))  # on its first segment: it got a point there
        self.assertEqual((len(self.points()), len(self.viewer._pending)), (3, 1))
        # Nor does a drag on it in the other tools move it.
        self.press(self.viewer.btn_area)
        self.drag((15.0, 5.0), (20.0, 12.0))
        self.assertIsNotNone(self.viewer.area_roi)
        self.key(Qt.Key.Key_Escape)
        self.assert_points((5.0, 5.0), (25.0, 5.0), (30.0, 20.0))

    def test_a_line_drawn_after_a_path_was_turned(self) -> None:
        self.viewer.draw_path("z", [(5.0, 5.0), (30.0, 5.0), (30.0, 25.0)])
        self.viewer.line_roi.setAngle(15.0)  # as Option-drag does
        self.press(self.viewer.btn_line)
        self.drag((35.0, 3.0), (38.0, 27.0))
        self.assert_points((35.0, 3.0), (38.0, 27.0))

    def test_points_clicked_go_with_the_axes_of_their_own_view(self) -> None:
        self.viewer.draw_line("z", (5.0, 5.0), (30.0, 20.0))
        self.press(self.viewer.btn_path)
        self.click((10.0, 6.0), "y")
        stack = self.viewer.dataset
        for axis, left in (("y", 1), ("z", 0)):
            dims = {"y": 30, "z": 20}
            array = stack.data_array.assign_coords({axis: 700.0 + np.arange(dims[axis])})
            self.viewer._take_stack(ImageStack.from_xarray(array, name="map"), "map")
            self.assertEqual(len(self.viewer._pending), left, axis)

    def test_the_bottom_line_says_what_to_do(self) -> None:
        viewer, back = self.viewer, native_shortcut_text("Backspace")
        readout = viewer.readout.text()
        self.assertTrue(readout.startswith("Where the lines cross"))
        path = f"Draw path: click its points, double-click or Return ends it, {back} takes the last point back, Esc leaves."
        for button, text in (
            (viewer.btn_line, "Draw line: drag in a view from end to end. Esc leaves."),
            (viewer.btn_path, path),
            (viewer.btn_area, "Draw area: drag in a view from corner to corner. Esc leaves."),
        ):
            with self.subTest(button=button.text()):
                self.press(button)
                self.assertEqual(viewer.readout.text(), text)
                QTest.mouseMove(viewer.views["z"].graphics.viewport(), self.at((7.0, 7.0)))
                self.assertEqual(viewer.readout.text(), text)
                self.key(Qt.Key.Key_Escape)
                self.assertEqual(viewer.readout.text(), readout)
        self.press(viewer.btn_path)
        self.click((5.0, 5.0))
        self.click((20.0, 8.0))
        self.assertEqual(viewer.readout.text(), path)
        self.double_click((30.0, 20.0))
        QTest.mouseMove(viewer.views["z"].graphics.viewport(), self.at((7.0, 7.0)))
        self.assertIn("value", viewer.readout.text())
        # With something drawn: what becomes of it.
        self.press(viewer.btn_path)
        self.assertIn("Esc keeps the path that is there, the button again removes it.", viewer.readout.text())
        self.press(viewer.btn_area)
        self.assertTrue(viewer.readout.text().endswith("Esc leaves."))

    def test_the_button_again_removes_what_was_drawn_and_esc_keeps_it(self) -> None:
        viewer = self.viewer
        for button, kind, roi in (
            (viewer.btn_line, "line", "line_roi"), (viewer.btn_path, "line", "line_roi"), (viewer.btn_area, "area", "area_roi"),
        ):
            with self.subTest(button=button.text()):
                self.press(button)
                if button is viewer.btn_path:
                    self.click((5.0, 5.0))
                    self.click((20.0, 8.0))
                    self.double_click((30.0, 20.0))
                else:
                    self.drag((5.0, 5.0), (30.0, 20.0))
                self.assertFalse(button.isChecked())
                drawn = getattr(viewer, roi)
                self.assertIsNotNone(drawn)
                self.press(button)
                self.key(Qt.Key.Key_Escape)
                self.assertIs(getattr(viewer, roi), drawn)
                # Another tool instead: it stays as well.
                self.press(button)
                self.press(viewer.btn_area if kind == "line" else viewer.btn_line)
                self.key(Qt.Key.Key_Escape)
                self.assertIs(getattr(viewer, roi), drawn)
                self.press(button)
                self.press(button)
                self.assertIsNone(getattr(viewer, roi))
                self.assertFalse(button.isChecked())
                self.assertIsNone(drawn.scene())

    def test_the_button_ends_a_path_and_keeps_its_points(self) -> None:
        self.press(self.viewer.btn_path)
        self.click((5.0, 5.0))
        self.click((20.0, 8.0))
        self.press(self.viewer.btn_path)
        self.assert_points((5.0, 5.0), (20.0, 8.0))

    def test_what_is_drawn_shows_while_the_column_does(self) -> None:
        viewer = self.viewer
        viewer.spin_line_width.setValue(3)
        viewer.draw_path("z", [(5.0, 5.0), (20.0, 8.0), (30.0, 20.0)])
        viewer.draw_area("y", (5.0, 5.0), (10.0, 8.0))
        points, bounds = self.points(), viewer.area_bounds()

        def shown() -> list[bool]:
            return [viewer.line_roi.isVisible(), viewer.line_band.isVisible(), bool(viewer._path_labels), viewer.area_roi.isVisible()]

        self.assertEqual(shown(), [True] * 4)
        self.press(viewer.btn_profiles)
        self.assertEqual(shown(), [False] * 4)
        self.assertEqual(viewer.profile_entries(), [])
        self.key(Qt.Key.Key_Backspace)  # never what is not seen
        self.press(viewer.btn_profiles)
        self.assertEqual(shown(), [True] * 4)
        self.assertEqual((self.points(), viewer.area_bounds()), (points, bounds))
        # Profiles off in the middle of a path: drawing ends, its points stay.
        self.press(viewer.btn_path)
        self.click((3.0, 3.0))
        self.click((9.0, 3.0))
        self.press(viewer.btn_profiles)
        self.assertIsNone(viewer.views["z"].drawing)
        self.assertTrue(viewer.readout.text().startswith("Where the lines cross"))
        self.assertFalse(viewer.line_roi.isVisible())
        self.press(viewer.btn_profiles)
        self.assert_points((3.0, 3.0), (9.0, 3.0))

    def test_the_menu_has_line_path_and_area(self) -> None:
        viewer = self.viewer
        menus = []
        with patch.object(QMenu, "exec", lambda menu, *_args: menus.append(menu)):
            viewer._view_menu(viewer.views["z"], QPoint(0, 0))
            actions = {action.text(): action for action in menus[-1].actions()}
            for text, tool in (("Draw line", "line"), ("Draw path", "path"), ("Draw area", "area")):
                actions[text].trigger()
                self.assertEqual(viewer.views["x"].drawing, tool)
            self.key(Qt.Key.Key_Escape)
            viewer.draw_line("z", (5.0, 5.0), (20.0, 8.0))
            viewer._view_menu(viewer.views["z"], QPoint(0, 0))
            actions = {action.text(): action for action in menus[-1].actions()}
            actions["Remove the line"].trigger()
        self.assertIsNone(viewer.line_roi)


if __name__ == "__main__":
    unittest.main()
