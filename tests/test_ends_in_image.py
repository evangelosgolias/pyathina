"""Lines, paths and the middle of areas stay on their image: drawn and dragged
by the mouse, and brought there from elsewhere."""

from __future__ import annotations

import os
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt6.QtGui import QMouseEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from pyathina.models import ImageStack, line_in_image, place_on_image
from pyathina.processing import line_profile_from_image
from pyathina.profile_sampling import sample_line_profile_from_points
from tests.main_window_case import MainWindowTestCase

ROWS, COLUMNS = 30, 40
PLAIN = Qt.KeyboardModifier.NoModifier


def picture(x=None, y=None, *, layers: int = 3, name: str = "scan_014") -> ImageStack:
    """Every pixel has a value of its own: 1000 row + column + 1, and 100000
    for each layer."""
    x = np.arange(COLUMNS) if x is None else np.asarray(x)
    y = np.arange(ROWS) if y is None else np.asarray(y)
    values = 1e5 * np.arange(layers)[:, None, None] + 1e3 * np.arange(y.size)[:, None] + np.arange(x.size) + 1.0
    array = ImageStack(values, name=name).data_array.assign_coords(
        x=("x", x.astype(float), {"units": "um"}),
        y=("y", y.astype(float), {"units": "um"}),
        z=("z", 700.0 + np.arange(layers), {"units": "eV"}),
    )
    return ImageStack.from_xarray(array, name=name)


class LineInImageTests(unittest.TestCase):
    """The one rule, without a window."""

    AXES = {
        "even": (np.arange(40.0), np.arange(30.0)),
        "falling": (3.0 - 0.1 * np.arange(40), 0.25 * np.arange(30)),
        "uneven": (np.r_[0:10.0, 10:70:2.0], np.arange(30.0)[::-1]),
        "one row": (np.arange(40.0), np.array([7.0])),
    }

    def test_a_line_on_the_image_is_not_touched(self) -> None:
        rng = np.random.default_rng(1)
        for name, (x, y) in self.AXES.items():
            for _ in range(200):
                ends = tuple((float(rng.uniform(x.min(), x.max())), float(rng.uniform(y.min(), y.max()))) for _ in "ab")
                self.assertEqual(line_in_image(x, y, *ends), ends, name)
        # Also one from edge to edge, half a pixel beyond the outer centres.
        ends = ((-0.5, 2.0), (39.5, 2.0))
        self.assertEqual(line_in_image(*self.AXES["even"], *ends), ends)

    def test_a_cut_line_keeps_the_samples_that_had_a_value(self) -> None:
        rng = np.random.default_rng(2)
        for name, (x, y) in self.AXES.items():
            stack, cuts = picture(x, y), 0
            (left, right), (low, high) = (sorted((c[0], c[-1])) for c in (x, y))
            for _ in range(150):
                width, height = right - left, max(high - low, 1.0)
                start, end = (
                    (float(rng.uniform(left - width, right + width)), float(rng.uniform(low - height, high + height)))
                    for _ in "ab"
                )
                whole = sample_line_profile_from_points(stack, 0, start, end, width_px=1).profile
                there = np.flatnonzero(np.isfinite(whole))
                part = line_in_image(x, y, start, end)
                if part is None:
                    self.assertLess(there.size, 2, (name, start, end))
                    continue
                cuts += part != (start, end)
                profile = sample_line_profile_from_points(stack, 0, *part, width_px=1).profile
                np.testing.assert_allclose(profile, whole[there[0]:there[-1] + 1], rtol=1e-7, atol=1e-3)
            self.assertGreater(cuts, 5, name)

    def test_where_a_dragged_end_stops(self) -> None:
        for x, y in self.AXES.values():
            far = place_on_image(x, y, 1e6, -1e6)
            self.assertEqual(far, (x.max(), y.min()))
            inside = (float(x[3]), float(y[0]))
            self.assertEqual(place_on_image(x, y, *inside), inside)

    def test_an_even_width_has_a_value_at_a_corner(self) -> None:
        image = picture(layers=1).data[0]
        # (A line that is cut can end on the outer half of a corner's pixel.)
        for ends in (
            ((-0.4, -0.4), (20, 15)), ((39.4, 29.4), (10, 4)), ((-0.4, 29.4), (20, 14)), ((39.4, -0.4), (19, 15)),
        ):
            for width in (1, 2, 3, 4, 8):
                _, profile = line_profile_from_image(image, *ends, width_px=width)
                self.assertTrue(np.isfinite(profile).all(), (ends, width))

    def test_a_band_over_the_edge_is_the_mean_of_the_pixels_there_are(self) -> None:
        image = picture(layers=1).data[0]
        _, profile = line_profile_from_image(image, (5.0, 1.0), (30.0, 1.0), width_px=9)
        np.testing.assert_allclose(profile, image[:6, 5:31].mean(axis=0))


class MouseCase(MainWindowTestCase):
    CLEAR_SETTINGS = ("slice_viewer",)

    def setUp(self) -> None:
        super().setUp()
        # pyqtgraph passes over moves that follow each other fast.
        rate = pg.getConfigOption("mouseRateLimit")
        pg.setConfigOption("mouseRateLimit", -1)
        self.addCleanup(pg.setConfigOption, "mouseRateLimit", rate)

    def open(self, stack: ImageStack):
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id, display)
        self.zoom_out(display.viewer.plot.vb, stack)
        return display

    def zoom_out(self, box, stack: ImageStack) -> None:
        """Room for the mouse around the image."""
        self.app.processEvents()
        ranges = []
        for coords in (stack.x_coords, stack.y_coords):
            low, high = sorted((float(coords[0]), float(coords[-1])))
            room = max(high - low, 10.0)
            ranges.append((low - room, high + room))
        box.setRange(xRange=ranges[0], yRange=ranges[1], padding=0)
        self.app.processEvents()

    def drag_in(self, graphics, box, start, end, modifiers=PLAIN) -> None:
        """A drag between two points, given on the axes."""
        with warnings.catch_warnings(record=True) as told:  # pyqtgraph only warns of an error in it
            warnings.simplefilter("always")
            self._drag_in(graphics, box, start, end, modifiers)
        self.assertEqual([str(one.message) for one in told if "Error sending" in str(one.message)], [])

    def _drag_in(self, graphics, box, start, end, modifiers) -> None:
        viewport, left = graphics.viewport(), Qt.MouseButton.LeftButton
        first, last = (graphics.mapFromScene(box.mapViewToScene(QPointF(*point))) for point in (start, end))
        for before in (30, 2, 0):  # it comes from beside: pyqtgraph leaves one item, then enters the next
            QTest.mouseMove(viewport, first + QPoint(before, before))
        QTest.mousePress(viewport, left, modifiers, first)
        for step in (1, 2, 3, 4):  # (QTest.mouseMove has no modifier keys)
            place = QPointF(first + (last - first) * step / 4)
            QApplication.sendEvent(viewport, QMouseEvent(
                QEvent.Type.MouseMove, place, QPointF(viewport.mapToGlobal(place.toPoint())),
                Qt.MouseButton.NoButton, left, modifiers,
            ))
        QTest.mouseRelease(viewport, left, modifiers, last)
        self.app.processEvents()

    def drag(self, display, start, end, modifiers=PLAIN) -> None:
        self.drag_in(display.viewer, display.viewer.plot.vb, start, end, modifiers)

    def draw_line(self, display, start, end):
        """A line drawn by the mouse, and the window of its profile."""
        display.viewer.start_line_profile_drawing()
        self.drag(display, start, end)
        self.window.launch_line_profile_shortcut()
        return self.window.line_profile_window

    def put_line(self, display, start, end):
        """A line of before, which could go out of the image."""
        display.viewer.start_line_profile_drawing()
        self.drag(display, (5, 5), (10, 10))
        self.window._put_profile_line(display, (start, end), 1)

    def assert_line(self, window, start, end, atol=0.8) -> None:
        np.testing.assert_allclose(window._line_points, (start, end), atol=atol)

    def crop(self, display, columns: slice) -> None:
        item = self.window.experiment.get(display.item_id)
        part = ImageStack.from_xarray(item.stack.data_array.isel(x=columns), name=item.name)
        self.window._replace_active_processed_stack(item, display, part)
        self.app.processEvents()

    def said(self) -> str:
        return self.window.statusBar().currentMessage()


class DrawnLineTests(MouseCase):
    def test_a_line_drawn_out_of_the_image_ends_at_its_outer_pixels(self) -> None:
        uneven = np.r_[0:10.0, 10:70:2.0][::-1]
        for x, y in ((None, None), (np.arange(40)[::-1], np.arange(30)[::-1]), (uneven, None)):
            stack = picture(x, y)
            display = self.open(stack)
            right, top = float(stack.x_coords.max()), float(stack.y_coords.max())
            window = self.draw_line(display, (10, 10), (right + 20, 10))
            self.assert_line(window, (10, 10), (right, 10), atol=1.5)
            self.assertAlmostEqual(window._line_points[1][0], right)
            self.assertTrue(np.isfinite(window._y).all())
            window = self.draw_line(display, (right + 15, top + 9), (-15, -9))
            np.testing.assert_allclose(window._line_points, [(right, top), (0.0, 0.0)], atol=1e-9)
            self.assertTrue(np.isfinite(window._y).all())
            # The pixels of the two corners, and nothing halfway.
            image, rows, columns = stack.data[0], np.argsort(stack.y_coords), np.argsort(stack.x_coords)
            np.testing.assert_allclose(
                window._y[[0, -1]], (image[rows[-1], columns[-1]], image[rows[0], columns[0]])
            )

    def test_on_an_image_of_one_row_the_line_lies_on_the_row(self) -> None:
        display = self.open(picture(y=[7.0]))
        window = self.draw_line(display, (5, 3), (60, 15))
        np.testing.assert_allclose([point[1] for point in window._line_points], 7.0)
        self.assertTrue(np.isfinite(window._y).all())

    def test_an_end_that_is_dragged_out_stops(self) -> None:
        display = self.open(picture())
        window = self.draw_line(display, (5, 10), (30, 20))
        self.drag(display, (30, 20), (60, 24))
        self.assert_line(window, (5, 10), (39, 24))
        self.assertAlmostEqual(window._line_points[1][0], 39.0)
        self.assertTrue(np.isfinite(window._y).all())
        # And it follows the mouse back.
        self.drag(display, window._line_points[1], (25, 18))
        self.assert_line(window, (5, 10), (25, 18), atol=1.5)

    def test_a_whole_line_that_is_dragged_keeps_length_and_direction(self) -> None:
        for x, y, by in ((None, None, (40, 3)), (np.arange(40)[::-1], None, (-40, 30)), (None, np.arange(30)[::-1], (5, -40))):
            display = self.open(picture(x, y))
            window = self.draw_line(display, (10, 10), (30, 20))
            before = np.array(window._line_points)
            self.drag(display, (20, 15), (20 + by[0], 15 + by[1]))
            after = np.array(window._line_points)
            np.testing.assert_allclose(after[1] - after[0], before[1] - before[0], atol=1e-9)
            size = np.array([39.0, 29.0])
            self.assertTrue((after >= -1e-9).all() and (after <= size + 1e-9).all(), after)
            # It stops where an end meets the edge, and goes on along it.
            moved, room = after[0] - before[0], np.where(np.array(by) > 0, size - before.max(axis=0), -before.min(axis=0))
            wanted = np.where(np.abs(by) > np.abs(room), room, by)
            np.testing.assert_allclose(moved, wanted, atol=0.6)
            self.assertTrue(np.isfinite(window._y).all())
            self.assertEqual(window._y.size, np.ceil(np.hypot(*(before[1] - before[0]))) + 1)

    def test_a_line_that_is_turned_stays_on_the_image(self) -> None:
        display = self.open(picture())
        window = self.draw_line(display, (3, 2), (36, 2))
        before = np.array(window._line_points)
        self.drag(display, (28, 2), (39, 2), Qt.KeyboardModifier.AltModifier)
        ends = np.array(window._line_points)
        self.assertGreater(np.abs(ends - before).max(), 1.0)
        np.testing.assert_allclose(np.hypot(*(ends[1] - ends[0])), np.hypot(*(before[1] - before[0])))
        self.assertTrue((ends >= -1e-9).all() and (ends <= (39 + 1e-9, 29 + 1e-9)).all(), ends)
        self.assertTrue(np.isfinite(window._y).all())

    def test_xps_profile_and_plane_profile(self) -> None:
        display = self.open(picture())
        self.draw_line(display, (10, 10), (30, 20))
        self.window.plot_line_slice(source_display=display)
        plane = self.window.line_slice_window
        self.drag(display, (20, 15), (70, 15))
        self.assertTrue(np.isfinite(plane._slice_image).all())
        self.window.launch_xps_profile()
        self.drag(display, (29, 15), (-30, 15))
        xps = self.window.xps_profile_windows[display.item_id]
        self.assertAlmostEqual(min(point[0] for point in display.viewer.get_line_profile_points()), 0.0)
        self.assertTrue(np.isfinite(xps._y).all())

    def test_a_line_on_a_plane_profile(self) -> None:
        display = self.open(picture(layers=6))
        self.draw_line(display, (5, 10), (35, 10))
        self.window.plot_line_slice(source_display=display)
        plane = self.window.line_slice_window
        self.app.processEvents()
        distance, z = plane._distance, plane._z_values
        plane.plot.vb.setRange(xRange=(-30, 60), yRange=(690, 715), padding=0)
        self.app.processEvents()
        plane.start_line_profile_drawing()
        self.drag_in(plane.graphics, plane.plot.vb, (10, 701), (50, 712))
        end = plane.get_line_profile_points()[1]
        np.testing.assert_allclose(end, (distance[-1], z[-1]))
        self.window.plot_line_profile(source_display=plane)
        self.assertTrue(np.isfinite(self.window.line_profile_window._y).all())


class AreaMiddleTests(MouseCase):
    def middle(self, display) -> tuple[float, float]:
        geometry = display.viewer.selection_geometry()
        if geometry["type"] == "point":
            return tuple(geometry["point"])
        if geometry["type"] == "polygon":
            points = np.array(geometry["points"])
            return tuple(0.5 * (points.min(axis=0) + points.max(axis=0)))
        left, top, width, height = geometry["bounds"]
        return left + width / 2, top + height / 2

    def test_an_area_that_is_dragged_out_stops_with_its_middle(self) -> None:
        display = self.open(picture())
        for geometry, grip in (
            ({"type": "rectangle", "bounds": [26.0, 10.0, 8.0, 8.0]}, (30, 14)),
            ({"type": "ellipse", "bounds": [26.0, 10.0, 8.0, 8.0]}, (30, 14)),
            ({"type": "point", "point": [30.0, 14.0]}, (30, 14)),
            ({"type": "polygon", "points": [[20.0, 4.5], [40.0, 4.5], [40.0, 23.5], [20.0, 23.5]]}, (30, 14)),
        ):
            with self.subTest(geometry["type"]):
                display.viewer.set_selection_geometry(geometry)
                self.window.plot_z_profile(source_display=display)
                self.drag(display, grip, (grip[0] + 35, grip[1]))
                np.testing.assert_allclose(self.middle(display), (39.0, 14.0), atol=0.5)
                self.assertAlmostEqual(self.middle(display)[0], 39.0, places=6)
                curve = self.window.z_profile_window._y
                self.assertTrue(np.isfinite(curve).all())
                # Only the pixels there are, those of the last columns, count.
                self.assertTrue(33.0 <= (curve[0] - 1) % 1000 <= 39.0, curve[0])

    def test_a_corner_that_is_dragged_out_stops_with_the_middle(self) -> None:
        display = self.open(picture())
        display.viewer.set_selection_geometry({"type": "rectangle", "bounds": [26.0, 10.0, 8.0, 8.0]})
        self.drag(display, (34, 18), (75, 18))
        left, top, width, height = display.viewer.selection_geometry()["bounds"]
        np.testing.assert_allclose((left, top, height), (26.0, 10.0, 8.0), atol=0.5)
        self.assertAlmostEqual(left + width / 2, 39.0, places=6)

    def test_a_corner_that_is_dragged_with_option(self) -> None:
        """Option keeps the shape: the corner goes elsewhere than the mouse."""
        display = self.open(picture())
        display.viewer.set_selection_geometry({"type": "rectangle", "bounds": [10.0, 12.0, 10.0, 16.0]})
        for end in ((60, 20), (75, 35), (30, 50), (18, 24)):
            left, top, width, height = display.viewer.selection_geometry()["bounds"]
            self.drag(display, (left + width, top + height), end, Qt.KeyboardModifier.AltModifier)
            middle = self.middle(display)
            self.assertLessEqual(middle[0], 39.0 + 1e-9)
            self.assertLessEqual(middle[1], 29.0 + 1e-9)
        left, top, width, height = display.viewer.selection_geometry()["bounds"]
        self.assertGreater(abs(height - 16.0), 1.0)
        self.assertAlmostEqual(width / height, 10.0 / 16.0, places=6)

    def test_a_circle_drawn_over_the_edge(self) -> None:
        display = self.open(picture())
        display.viewer.start_drawing("circle")
        self.drag(display, (30, 10), (70, 50))
        left, _top, width, height = display.viewer.selection_geometry()["bounds"]
        self.assertAlmostEqual(width, height, places=6)
        self.assertLessEqual(left + width / 2, 39.0 + 1e-9)


class SliceViewerTests(MouseCase):
    def setUp(self) -> None:
        super().setUp()
        self.stack = picture(layers=4)
        item = self.window.experiment.add_stack(self.stack, name="map")
        self.window._refresh_browser()
        self.window.open_slice_viewer([item.item_id])
        self.viewer = self.window.slice_viewer_windows[item.item_id]
        self.viewer.resize(1200, 560)

    def drag(self, start, end) -> None:
        view = self.viewer.views["z"]
        sizes: list = []

        def laid_out() -> bool:  # the column opens beside the views, and they give way
            sizes.append(view.box.sceneBoundingRect())
            return len(sizes) > 3 and sizes[-1].width() > 100 and sizes[-3:] == sizes[-1:] * 3

        self.assertTrue(self._wait_until(laid_out))
        self.zoom_out(view.box, self.stack)
        self.drag_in(view.graphics, view.box, start, end)

    def test_a_line(self) -> None:
        self.viewer.btn_line.setChecked(True)
        self.drag((5, 5), (70, 20))
        ends = np.array(self.viewer.line_points())
        np.testing.assert_allclose(ends, [(5, 5), (39, 20)], atol=3.0)  # (the view is narrow)
        self.assertAlmostEqual(ends[1][0], 39.0)
        self.assertTrue(np.isfinite(self.viewer.line_result()[4]).all())
        # So does an end that is dragged.
        self.drag(tuple(ends[0]), (-25, -20))
        np.testing.assert_allclose(self.viewer.line_points()[0], (0.0, 0.0), atol=1e-9)
        self.assertTrue(np.isfinite(self.viewer.line_result()[4]).all())

    def test_an_area(self) -> None:
        self.viewer.btn_area.setChecked(True)
        self.drag((20, 5), (70, 20))
        left, top, width, height = self.viewer.area_bounds()
        self.assertAlmostEqual(left + width, 39.5)
        self.drag((left + width / 2 + 2, top + height / 2), (left + width / 2 + 42, top + height / 2))
        left, _top, width, _height = self.viewer.area_bounds()
        self.assertAlmostEqual(left + width / 2, 39.0)
        self.assertTrue(np.isfinite(self.viewer.area_result()[2]).all())


class LineFromElsewhereTests(MouseCase):
    def test_saved_parameters_on_a_smaller_image(self) -> None:
        wide = self.open(picture())
        self.draw_line(wide, (5, 10), (30, 20))
        self.window.save_line_profile_parameters()
        narrow = self.open(picture(np.arange(20), name="narrow"))
        self.window.restore_line_profile_parameters()
        window = self.window.line_profile_window
        ends = np.array(window._line_points)
        self.assertTrue(18.0 < ends[1][0] <= 19.5, ends)
        slope = (ends[1] - ends[0]) @ np.array([[0.0, 1.0], [-1.0, 0.0]]) @ np.array([25.0, 10.0])
        self.assertLess(abs(slope), 15.0)  # the same line, not a bent one
        self.assertTrue(np.isfinite(window._y).all())
        self.assertIn("ends at its edge", self.said())
        np.testing.assert_allclose(narrow.viewer.get_line_profile_points(), ends)

    def test_saved_parameters_beside_a_small_image(self) -> None:
        wide = self.open(picture())
        window = self.draw_line(wide, (20, 10), (30, 20))
        before = window._y.copy()
        self.window.save_line_profile_parameters()
        small = self.open(picture(np.arange(4), name="small"))
        self.window.restore_line_profile_parameters()
        self.assertEqual(self.said(), "Saved parameters not restored on small: their line is off this image.")
        self.assertFalse(small.viewer.line_profile_is_defined())
        np.testing.assert_array_equal(window._y, before)

    def test_a_crop_under_the_line(self) -> None:
        display = self.open(picture())
        window = self.draw_line(display, (5, 10), (30, 20))
        self.window.plot_line_slice(source_display=display)
        plane = self.window.line_slice_window
        self.crop(display, slice(10, 20))
        self.assertTrue(np.isfinite(window._y).all())
        self.assertTrue(np.isfinite(plane._slice_image).all())
        self.assertEqual(self.said(), "The line went out of scan_014: it ends at the edge now.")
        self.assertEqual(window._line_points, plane._line_points)
        # Nothing of the line is left: no curve, and a sentence that stays.
        self.crop(display, slice(8, 10))
        self.crop(display, slice(0, 1))
        for shown in (window._y, plane._slice_image):
            self.assertFalse(shown.size and np.isnan(shown).all())

    def test_new_numbers_on_the_axes_do_not_cut_the_line(self) -> None:
        """Change Scaling: the image has its new axes a moment before the line
        and the profiles are moved there."""
        for hidden in (False, True):
            with self.subTest(hidden=hidden):
                display = self.open(picture())
                window = self.draw_line(display, (5, 10), (35, 20))
                self.window.plot_line_slice(source_display=display)
                plane = self.window.line_slice_window
                before, values = np.array(window._line_points), window._y.copy()
                if hidden:
                    display.viewer.start_drawing("line")
                item = self.window.experiment.get(display.item_id)
                old = (item.stack.x_coords, item.stack.y_coords)
                new = (old[0] * 0.1, old[1] * 0.1 + 100.0)
                item.stack = picture(*new)
                self.window._windows_to_new_axes(item, old, new)
                np.testing.assert_allclose(window._line_points, before * 0.1 + (0.0, 100.0))
                np.testing.assert_allclose(window._line_points, plane._line_points)
                self.assertNotIn("ends at the edge", self.said())
                self.window._replot_live_profiles({item.item_id})
                np.testing.assert_allclose(window._y, values)
                self.assertTrue(np.isfinite(plane._slice_image).all())

    def test_nothing_of_the_line_is_left(self) -> None:
        display = self.open(picture())
        window = self.draw_line(display, (5, 10), (30, 20))
        self.window.plot_line_slice(source_display=display)
        self.crop(display, slice(35, 39))
        text = "The line is off scan_014: no profile."
        self.assertEqual(self.said(), text)
        for profile in (window, self.window.line_slice_window):
            self.assertEqual(profile.info_label.text(), text)
        self.assertEqual(window._y.size, 0)
        self.assertEqual(self.window.line_slice_window._slice_image.size, 0)
        # A new line, and the profiles are back.
        self.zoom_out(display.viewer.plot.vb, self.window.experiment.get(display.item_id).stack)
        self.draw_line(display, (35, 10), (38, 20))
        self.assertTrue(window._y.size and np.isfinite(window._y).all())

    def test_compare_on_a_smaller_image_says_that_a_part_is_missing(self) -> None:
        display = self.open(picture())
        window = self.draw_line(display, (5, 10), (30, 20))
        other = self.window.add_stack_to_experiment(picture(np.arange(20), name="narrow"))
        compared = self.window.experiment.get(other)
        with (
            patch.object(self.window, "_compared_item", return_value=compared),
            patch.object(window, "comparison_enabled", return_value=True),
            patch.object(self.window, "_compare_says") as says,
        ):
            self.window.update_line_profile_comparison()
        self.assertIn("part of the line is off this image", says.call_args.args[1])
        # Its points stay at the distances of the curve beside it.
        there = np.isfinite(window._comparison_y)
        np.testing.assert_allclose(window._comparison_y[there], window._y[there])

    def test_an_experiment_of_before_opens_as_it_was_saved(self) -> None:
        display = self.open(picture())
        self.put_line(display, (5.0, 10.0), (60.0, 20.0))
        # As until 1.81.7, which did not cut it.
        with patch("pyathina.app_profiles.line_in_image", lambda _x, _y, start, end: (start, end)):
            self.window.launch_line_profile_shortcut()
            self.window.plot_line_slice(source_display=display)
        values = self.window.line_profile_window._y.copy()
        plane = self.window.line_slice_window._slice_image.copy()
        self.assertTrue(np.isnan(values).any())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fe.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertTrue(self.window.open_experiment_file(path, confirm_unsaved=False))
            self.app.processEvents()
            window = self.window.line_profile_window
            np.testing.assert_array_equal(window._y, values)
            np.testing.assert_array_equal(self.window.line_slice_window._slice_image, plane)
            # Measured again, the line ends at the edge.
            [display] = self.window.stack_display_windows.values()
            display.set_frame(1)
            self.app.processEvents()
            self.assertIn("ends at the edge now", self.said())
            self.assertTrue(np.isfinite(window._y).all())
            self.assertTrue(np.isfinite(self.window.line_slice_window._slice_image).all())


if __name__ == "__main__":
    unittest.main()
