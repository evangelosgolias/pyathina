"""The ends of a line and the middle of an area, typed over the graph of their
profile: the same as when they are dragged there."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtTest import QTest

from pyathina.chunks import combine_stacks
from pyathina.formatting import parse_finite
from pyathina.image_operations import NO_LINE_LENGTH
from pyathina.models import ImageStack
from pyathina.place_fields import PlaceRow, place_text
from pyathina.profile_sampling import sample_line_profile_from_points
from pyathina.ui_features import ToastLabel
from tests.main_window_case import give_scaling
from tests.test_ends_in_image import COLUMNS, ROWS, MouseCase, picture

AXES = {
    "square": (np.arange(30), None),
    "not square": (None, None),
    "falling": (3.0 - 0.1 * np.arange(COLUMNS), 0.25 * np.arange(ROWS)[::-1]),
    "uneven": (np.r_[0:10.0, 10:70:2.0], np.arange(ROWS)[::-1] ** 1.5),
    "far from 0": (700.0 + 1e-4 * np.arange(COLUMNS), 1e-9 * np.arange(ROWS)),
}


class TypingCase(MouseCase):
    def type_in(self, window, *texts, key=Qt.Key.Key_Return) -> None:
        """Type into the fields, from the first on; None: pass over one."""
        # The click below does this on a real screen.
        self.assertTrue(self._wait_until(lambda: window.isActiveWindow() or window.activateWindow()))
        for field, text in zip(window.places.fields, texts):
            if text is None:
                continue
            QTest.mouseClick(field, Qt.MouseButton.LeftButton)
            field.selectAll()
            QTest.keyClick(field, Qt.Key.Key_Delete)
            QTest.keyClicks(field, str(text))
            QTest.keyClick(field, key)
            self.app.processEvents()

    def shown(self, window) -> list[str]:
        return [field.text() for field in window.places.fields]

    def told(self, window) -> str:
        label = window.findChild(ToastLabel)
        return "" if label is None else label.accessibleDescription()

    def line(self, display, start=(5, 10), end=(30, 20)):
        """A line drawn on the image, and the window of its profile."""
        display.viewer._set_line_roi_points(QPointF(*start), QPointF(*end))
        display.viewer.set_line_profile_defined(True)
        self.window.plot_line_profile(source_display=display)
        self.app.processEvents()
        return self.window.line_profile_window

    def plane(self, display):
        self.window.plot_line_slice(source_display=display)
        self.app.processEvents()
        return self.window.line_slice_window

    def area(self, display, geometry):
        display.viewer.set_selection_geometry(geometry)
        self.window.plot_z_profile(source_display=display)
        self.app.processEvents()
        return self.window.z_profile_window


class TypedLineTests(TypingCase):
    def places_on(self, stack) -> list[tuple[float, float]]:
        """Two places between the pixels, as an image's own numbers."""
        return [
            tuple(float(np.interp(pixel, np.arange(len(coords)), coords)) for pixel, coords in zip(place, (stack.x_coords, stack.y_coords)))
            for place in ((4.3, 6.1), (22.7, 25.4))
        ]

    def test_a_typed_line_is_the_line_that_is_put_there(self) -> None:
        for name, axes in AXES.items():
            with self.subTest(name):
                stack = picture(*axes)
                display = self.open(stack)
                window = self.line(display, *self.places_on(stack)[::-1])
                start, end = self.places_on(stack)
                self.type_in(window, *(repr(number) for number in (*start, *end)))
                self.assertEqual(window._line_points, (start, end))  # to the last digit
                self.assertEqual(display.viewer.get_line_profile_points(), (start, end))
                typed = window._x.copy(), window._y.copy()
                # Read from the data, without a window; and dragged there.
                direct = sample_line_profile_from_points(stack, 0, start, end, width_px=1)
                np.testing.assert_array_equal(typed[0], direct.distance)
                np.testing.assert_array_equal(typed[1], direct.profile)
                self.assertAlmostEqual(
                    typed[0][-1] / np.hypot(end[0] - start[0], end[1] - start[1]), 1.0, places=6
                )
                self.line(display, end, start)
                self.assertFalse(np.allclose(window._y, typed[1]))
                self.line(display, start, end)  # (read from the screen: a millionth of a pixel)
                np.testing.assert_allclose(window._y, typed[1], rtol=1e-6)

    def test_a_level_line_has_the_pixels_of_its_row(self) -> None:
        for name, axes in AXES.items():
            stack = picture(*axes)
            display = self.open(stack)
            window = self.line(display, *self.places_on(stack))
            x, y = stack.x_coords, stack.y_coords
            self.type_in(window, *map(repr, map(float, (x[3], y[8], x[9], y[8]))))  # (even steps, also on the uneven axis)
            wanted = stack.data[0][8, 3:10]
            np.testing.assert_allclose(window._y, wanted, rtol=1e-9, err_msg=name)
            np.testing.assert_allclose(window._x, np.abs(x[3:10] - x[3]), rtol=1e-6, atol=1e-12, err_msg=name)

    def test_what_a_dragged_line_shows_gives_the_same_line(self) -> None:
        for name, axes in AXES.items():
            with self.subTest(name):
                stack = picture(*axes)
                display = self.open(stack)
                window = self.line(display, *self.places_on(stack))
                self.drag(display, self.places_on(stack)[1], self.places_on(stack)[0])
                start, end = (np.array(place) for place in self.places_on(stack))
                self.drag(display, window._line_points[1], start + 0.77 * (end - start))
                dragged, values, texts = np.array(window._line_points), window._y.copy(), self.shown(window)
                self.assertGreater(window._y.size, 5)
                self.line(display, *self.places_on(stack))
                self.type_in(window, *texts)
                self.assertEqual(self.shown(window), texts)
                pixel = [np.abs(np.diff(coords)).min() for coords in (stack.x_coords, stack.y_coords)]
                self.assertLess(np.max(np.abs(np.array(window._line_points) - dragged) / pixel), 1e-4)
                np.testing.assert_allclose(window._y, values, atol=0.3)  # (a pixel up is 1000 more)

    def test_a_field_that_is_only_looked_at_changes_nothing(self) -> None:
        display = self.open(picture())
        window = self.line(display, (1 / 3, 2 / 3), (20 / 7, 50 / 3))
        before, shown = window._line_points, self.shown(window)
        with patch.object(self.window, "plot_line_profile") as plotted:
            for key in (Qt.Key.Key_Tab, Qt.Key.Key_Return):
                self.type_in(window, *shown, key=key)
                for field in window.places.fields:
                    QTest.mouseClick(field, Qt.MouseButton.LeftButton)
                    QTest.keyClick(field, key)
            self.type_in(window, f"{shown[0]}00")  # the same number
        plotted.assert_not_called()
        self.assertEqual(window._line_points, before)
        self.assertEqual(self.shown(window), shown)
        # One number typed: the three others keep the digits that do not show.
        self.type_in(window, None, 4)
        np.testing.assert_allclose(window._line_points, ((1 / 3, 4.0), (20 / 7, 50 / 3)), rtol=1e-13)

    def test_dragging_updates_the_fields(self) -> None:
        display = self.open(picture())
        window = self.line(display)
        self.assertEqual(self.shown(window), ["5", "10", "30", "20"])
        self.drag(display, (30, 20), (22, 15))
        for field, number in zip(window.places.fields, np.ravel(window._line_points)):
            self.assertAlmostEqual(float(field.text()), number, places=4)
        self.assertNotEqual(self.shown(window)[2:], ["30", "20"])
        window.btn_reverse_line.click()
        for field, number in zip(window.places.fields, np.ravel(window._line_points)):
            self.assertAlmostEqual(float(field.text()), number, places=4)
        self.assertEqual(self.shown(window)[2:], ["5", "10"])

    def test_tab_takes_the_number_and_goes_on(self) -> None:
        window = self.line(self.open(picture()))
        self.assertTrue(self._wait_until(lambda: window.isActiveWindow() or window.activateWindow()))
        first, second = window.places.fields[:2]
        QTest.mouseClick(first, Qt.MouseButton.LeftButton)
        first.selectAll()
        QTest.keyClicks(first, "7.5")
        QTest.keyClick(first, Qt.Key.Key_Tab)
        self.assertAlmostEqual(window._line_points[0][0], 7.5)
        self.assertTrue(second.hasFocus())
        QTest.keyClicks(second, "1e1")
        QTest.keyClick(second, Qt.Key.Key_Escape)
        self.assertEqual(second.text(), "10")
        QTest.keyClicks(second, "99")
        window.plot_widget.setFocus()  # a click elsewhere
        self.assertAlmostEqual(window._line_points[0][1], 29.0)

    def test_outside_the_image_is_its_edge(self) -> None:
        display = self.open(picture())
        window = self.line(display)
        self.type_in(window, None, None, 60)
        np.testing.assert_allclose(window._line_points, ((5, 10), (39, 20)))
        self.assertEqual(self.told(window), "x = 60 is outside the image (0 to 39): the line ends at 39.")
        self.assertEqual(self.shown(window), ["5", "10", "39", "20"])
        self.assertTrue(np.isfinite(window._y).all())
        # Half a pixel beyond the last centre, as an end that is dragged there.
        self.type_in(window, None, -0.4)
        self.assertEqual(self.told(window), "y = -0.4 is outside the image (0 to 29): the line ends at 0.")
        np.testing.assert_allclose(window._line_points, ((5, 0), (39, 20)), atol=1e-12)
        # An end that began there stays when the other number is typed.
        window = self.line(display, (-0.4, 10), (30, 20))
        self.type_in(window, None, 12)
        np.testing.assert_allclose(window._line_points, ((-0.4, 12), (30, 20)))

    def test_what_is_no_number_stays_and_is_said(self) -> None:
        display = self.open(picture())
        window = self.line(display)
        before, values = window._line_points, window._y.copy()
        for text in ("2,x", "", "nan", "inf"):
            self.type_in(window, text, key=Qt.Key.Key_Tab)
            self.assertEqual(window.places.fields[0].text(), text)
            self.assertEqual(self.told(window), "x needs a number: the line stays.")
            self.assertEqual(window._line_points, before)
        display.slider.setValue(1)
        self.app.processEvents()
        self.assertEqual(window.places.fields[0].text(), "inf")
        self.assertEqual(self.shown(window)[1:], ["10", "30", "20"])
        np.testing.assert_allclose(window._y, values + 1e5)
        # Corrected, with what was typed beside it meanwhile.
        self.type_in(window, None, 11)
        np.testing.assert_allclose(window._line_points, before)
        self.type_in(window, 6)
        np.testing.assert_allclose(window._line_points, ((6, 11), (30, 20)))
        # The line dragged: every field is of it again.
        self.type_in(window, "a", key=Qt.Key.Key_Tab)
        self.drag(display, (30, 20), (20, 20))
        self.assertEqual(self.shown(window)[0], "6")

    def test_a_line_without_length_is_refused(self) -> None:
        window = self.line(self.open(picture()), (5, 10), (30, 10))
        before = window._line_points
        self.type_in(window, None, None, 5)
        self.assertEqual(self.told(window), NO_LINE_LENGTH)
        self.assertEqual(window._line_points, before)
        self.assertEqual(self.shown(window), ["5", "10", "5", "10"])  # the y may be typed next
        self.type_in(window, None, None, None, 25)
        np.testing.assert_allclose(window._line_points, ((5, 10), (5, 25)))

    def test_a_number_that_was_typed_counts_before_a_button(self) -> None:
        window = self.line(self.open(picture()))
        field = window.places.fields[0]
        QTest.mouseClick(field, Qt.MouseButton.LeftButton)
        field.selectAll()
        QTest.keyClicks(field, "8")  # no Return; on the Mac a button takes no focus
        window.btn_save_profile.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        QTest.mouseClick(window.btn_save_profile, Qt.MouseButton.LeftButton)
        saved = [item for item in self.window.experiment.items() if item.kind == "line profile"]
        self.assertEqual(len(saved), 1)
        geometry = window._analysis_metadata["geometry"]
        np.testing.assert_allclose(geometry["start_physical"], (8, 10))
        np.testing.assert_allclose(saved[0].profile.values.ravel(), window._y)

    def test_everything_along_the_line_follows(self) -> None:
        display = self.open(picture(layers=4))
        window = self.line(display)
        plane = self.plane(display)
        self.window.launch_xps_profile()
        xps = self.window.xps_profile_windows[display.item_id]
        xps.spin_stv.setValue(100.0)
        xps.spin_hv.setValue(150.0)
        self.window.set_xps_scale_from_markers()
        self.app.processEvents()
        self.assertTrue(xps.places.isHidden())
        self.type_in(window, 7.5, 3, 33, 24)
        ends = ((7.5, 3), (33, 24))
        for one in (window, plane):
            np.testing.assert_allclose(one._line_points, ends)
            self.assertEqual(self.shown(one), ["7.5", "3", "33", "24"])
        np.testing.assert_allclose(sorted(xps._line_points), ends)
        np.testing.assert_allclose(plane._slice_image[0], window._y)
        # The same from the plane profile, by the mouse, and along its own lines.
        self.type_in(plane, 9)
        np.testing.assert_allclose(window._line_points, ((9, 3), (33, 24)))
        self.drag(display, (33, 24), (30, 20))
        self.assertEqual(self.shown(window), self.shown(plane))

    def test_typing_takes_its_own_image(self) -> None:
        first = self.open(picture())
        window = self.line(first)
        second = self.open(picture(name="scan_015"))
        second.viewer._set_line_roi_points(QPointF(1, 1), QPointF(2, 2))
        self.assertNotEqual(self.window.active_window_id, first.item_id)
        self.type_in(window, 12)
        np.testing.assert_allclose(first.viewer.get_line_profile_points(), ((12, 10), (30, 20)))
        np.testing.assert_allclose(window._line_points, ((12, 10), (30, 20)))
        self.assertFalse(second.viewer.has_line_profile_roi())

    def test_a_line_that_an_area_tool_hid(self) -> None:
        display = self.open(picture())
        window = self.line(display)
        display.viewer.start_drawing("circle")
        self.type_in(window, 12)
        np.testing.assert_allclose(window._line_points, ((12, 10), (30, 20)))
        self.assertFalse(display.viewer.has_line_profile_roi())
        display.viewer.start_drawing("select")
        self.window.launch_line_profile_shortcut()
        np.testing.assert_allclose(window._line_points, ((12, 10), (30, 20)))

    def test_a_line_on_a_plane_profile(self) -> None:
        display = self.open(picture(layers=6))
        self.line(display, (5, 10), (35, 10))
        plane = self.plane(display)
        plane.start_line_profile_drawing()
        plane._line_draw_mode = False
        plane._set_line_roi_points(QPointF(4, 701), QPointF(20, 703))
        plane.set_line_profile_defined(True)
        self.window.plot_line_profile(source_display=plane)
        window = self.window.line_profile_window
        self.assertEqual(self.shown(window), ["4", "701", "20", "703"])
        self.assertEqual(window.places.lbl_unit.text(), "(um, eV)")
        self.type_in(window, 3, 704, 12, 704)
        np.testing.assert_allclose(window._line_points, ((3, 704), (12, 704)))
        np.testing.assert_allclose(window._y, plane._slice_image[4, 3:13])
        self.type_in(window, None, None, None, 800)
        self.assertEqual(self.told(window), "y = 800 is outside the image (700 to 705): the line ends at 705.")

    def test_the_numbers_are_those_of_the_axes(self) -> None:
        display = self.open(picture())
        window = self.line(display, (0, 10), (30, 10))
        window.scale_to_line_length(3.0, "mm")
        self.assertEqual(self.shown(window), ["0", "10", "30", "10"])
        self.assertEqual(window.places.lbl_unit.text(), "um")
        self.type_in(window, None, None, 20)
        np.testing.assert_allclose(window._line_points, ((0, 10), (20, 10)), atol=1e-12)
        pixels = self.open(ImageStack(np.zeros((1, ROWS, COLUMNS)), name="scan_016"))
        self.assertEqual(self.line(pixels).places.lbl_unit.text(), "px")
        # Change Scaling: the line stays on its pixels, with their new numbers.
        window = self.line(display, (0, 10), (30, 10))
        give_scaling(self.window, display.item_id, ({"x": (0.0, 78.0), "y": (100.0, 129.0)}, {}, {"x": "nm", "y": "nm"}))
        self.app.processEvents()
        self.assertEqual(self.shown(window), ["0", "110", "60", "110"])
        self.assertEqual(window.places.lbl_unit.text(), "nm")

    def test_short_names_of_the_axes(self) -> None:
        array = picture().data_array
        array["x"].attrs.update(long_name="kx", units="1/Å")
        array["y"].attrs.update(long_name="E", units="eV")
        window = self.line(self.open(ImageStack.from_xarray(array, name="scan_014")))
        self.assertEqual([label.text() for label in window.places._labels], ["kx", "E", "kx", "E"])
        self.assertEqual(window.places.lbl_unit.text(), "(1/Å, eV)")

    def test_without_a_line_there_is_nothing_to_type(self) -> None:
        display = self.open(picture())
        self.window.launch_line_profile_shortcut()
        window = self.window.line_profile_window
        self.assertFalse(any(field.isEnabled() for field in window.places.fields))
        window = self.line(display)
        self.assertTrue(all(field.isEnabled() for field in window.places.fields))
        self.crop(display, slice(33, None))  # nothing of the line is left
        self.assertEqual(self.shown(window), [""] * 4)
        self.assertFalse(any(field.isEnabled() for field in window.places.fields))

    def test_saved_parameters_bring_the_typed_line_back(self) -> None:
        display = self.open(picture())
        window = self.line(display)
        self.type_in(window, 2.25, 3.5, 17.75, 8)
        typed, values = np.array(window._line_points), window._y.copy()
        self.window.save_line_profile_parameters()
        self.type_in(window, 10, 10)
        self.window.restore_line_profile_parameters()
        np.testing.assert_allclose(window._line_points, typed)
        np.testing.assert_allclose(window._y, values)
        self.assertEqual(self.shown(window), ["2.25", "3.5", "17.75", "8"])

    def test_an_experiment_brings_the_typed_line_back(self) -> None:
        display = self.open(picture())
        window = self.line(display)
        plane = self.plane(display)
        self.type_in(window, 2.25, 3.5, 17.75, 8)
        values, rows, texts = window._y.copy(), plane._slice_image.copy(), self.shown(window)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fe.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertTrue(self.window.open_experiment_file(path, confirm_unsaved=False))
            self.app.processEvents()
        window, plane = self.window.line_profile_window, self.window.line_slice_window
        np.testing.assert_allclose(window._y, values)
        np.testing.assert_allclose(plane._slice_image, rows)
        self.assertEqual(self.shown(window), texts)
        self.assertEqual(self.shown(plane), texts)
        self.type_in(window, 5)
        np.testing.assert_allclose(plane._line_points, ((5, 3.5), (17.75, 8)))

    def test_the_second_window_of_an_image(self) -> None:
        first = self.open(picture())
        second = self.window.display_experiment_item(first.item_id)
        self.app.processEvents()
        self.assertIsNot(first, second)
        window = self.line(second)
        self.type_in(window, 12)
        np.testing.assert_allclose(window._line_points, ((12, 10), (30, 20)))
        np.testing.assert_allclose(second.viewer.get_line_profile_points(), ((12, 10), (30, 20)))
        self.assertFalse(first.viewer.has_line_profile_roi())

    def test_an_interactive_xmcd(self) -> None:
        sources = tuple(
            self.window.experiment.get(self.window.add_stack_to_experiment(picture(layers=1, name=name)))
            for name in ("plus", "minus")
        )
        with patch.object(self.window, "_select_xmcd_sources", return_value=sources):
            self.window.open_interactive_xmcd()
        [(item_id, live)] = self.window._interactive_xmcd_windows.items()
        self.window._set_active_window(item_id, live)
        window = self.line(live)
        self.assertEqual(self.shown(window), ["5", "10", "30", "20"])
        self.type_in(window, 12)
        np.testing.assert_allclose(window._line_points, ((12, 10), (30, 20)))
        np.testing.assert_allclose(live.viewer.get_line_profile_points(), ((12, 10), (30, 20)))

    def test_any_sequence(self) -> None:
        """Typed, dragged, other layers, cropped, other scaling: the fields, the
        line on the image, the curve and the data always agree."""
        rng = np.random.default_rng(5)
        display = self.open(picture(layers=3))
        window = self.line(display)
        plane = self.plane(display)
        for step in range(80):
            stack = self.window.experiment.get(display.item_id).stack
            x, y = stack.x_coords, stack.y_coords
            does = rng.choice(["type", "type", "type", "drag", "layer", "crop", "scale", "close", "reverse"])
            if does == "type":
                index, coords = int(rng.integers(4)), None
                coords = (x, y)[index % 2]
                room = float(np.ptp(coords))
                number = float(rng.uniform(coords.min() - 0.2 * room, coords.max() + 0.2 * room))
                one = window if rng.random() < 0.7 else plane
                self.type_in(one, *[None] * index, f"{number:.6g}", key=(Qt.Key.Key_Return, Qt.Key.Key_Tab)[int(rng.integers(2))])
                self.assertAlmostEqual(
                    np.ravel(one._line_points)[index], np.clip(float(f"{number:.6g}"), coords.min(), coords.max()),
                    delta=1e-9 * max(room, 1.0),
                )
            elif does == "drag":
                self.zoom_out(display.viewer.plot.vb, stack)
                self.drag(
                    display, window._line_points[int(rng.integers(2))],
                    (float(rng.uniform(x.min(), x.max())), float(rng.uniform(y.min(), y.max()))),
                )
            elif does == "layer":
                display.slider.setValue(int(rng.integers(3)))
            elif does == "crop" and x.size > 30:
                self.crop(display, slice(1, None))
            elif does == "scale":
                first = float(rng.uniform(-5, 5))
                give_scaling(self.window, display.item_id, ({"x": (first, first + 0.3 * (x.size - 1))}, {}, {}))
            elif does == "close":
                window.close()
                self.window.plot_line_profile(source_display=display)
            elif does == "reverse":
                window.btn_reverse_line.click()
            self.app.processEvents()
            with self.subTest(step=step, does=str(does)):
                if window._line_points is None or np.ptp(window._line_points, axis=0).max() < 1e-9:
                    window = self.line(display, *self.places_on(self.window.experiment.get(display.item_id).stack))
                stack = self.window.experiment.get(display.item_id).stack
                line = window._line_points
                np.testing.assert_allclose(display.viewer.get_line_profile_points(), line, atol=1e-9)
                np.testing.assert_allclose(plane._line_points, line, atol=1e-9)
                for one in (window, plane):
                    np.testing.assert_allclose([float(text) for text in self.shown(one)], np.ravel(line), atol=1e-4)
                direct = sample_line_profile_from_points(stack, display.current_index, *line, width_px=1)
                np.testing.assert_allclose(window._y, direct.profile, rtol=1e-9)
                np.testing.assert_allclose(plane._slice_image[display.current_index], direct.profile, rtol=1e-9)
                self.assertTrue(np.isfinite(window._y).all())


class TypedMiddleTests(TypingCase):
    AREAS = (
        ({"type": "rectangle", "bounds": [5.0, 6.0, 7.0, 5.0]}, (8.5, 8.5)),
        ({"type": "ellipse", "bounds": [5.0, 6.0, 8.0, 5.0]}, (9.0, 8.5)),
        ({"type": "circle", "bounds": [5.0, 6.0, 6.0, 6.0]}, (8.0, 9.0)),
        ({"type": "polygon", "points": [[5.0, 5.0], [15.0, 5.0], [6.0, 12.0]]}, (10.0, 8.5)),
        ({"type": "point", "point": [7.0, 9.0]}, (7.0, 9.0)),
    )

    def test_a_typed_middle_moves_the_area(self) -> None:
        display = self.open(picture())
        for geometry, middle in self.AREAS:
            with self.subTest(geometry["type"]):
                window = self.area(display, geometry)
                self.assertEqual(self.shown(window), [f"{number:g}" for number in middle])
                self.assertEqual(window.places.lbl_unit.text(), "um")
                self.type_in(window, 21.25, 17.5)
                by = np.array((21.25, 17.5)) - middle
                moved = display.viewer.selection_geometry()
                self.assertEqual(moved["type"], geometry["type"])
                if geometry["type"] == "polygon":
                    wanted = np.array(geometry["points"]) + by
                    np.testing.assert_allclose(moved["points"], wanted)
                elif geometry["type"] == "point":
                    np.testing.assert_allclose(moved["point"], (21.25, 17.5))
                else:
                    np.testing.assert_allclose(moved["bounds"], [*(np.array(geometry["bounds"][:2]) + by), *geometry["bounds"][2:]])
                # The mean of the pixels, as of the same area put there.
                typed = window._y.copy()
                np.testing.assert_allclose(typed, [layer[display.viewer.selection_mask()].mean() for layer in display.stack.data])
                self.area(display, geometry)
                self.assertFalse(np.allclose(window._y, typed))
                self.area(display, moved)
                np.testing.assert_allclose(window._y, typed)

    def test_dragging_and_the_edge(self) -> None:
        display = self.open(picture())
        for geometry, middle in self.AREAS[:3]:
            with self.subTest(geometry["type"]):
                window = self.area(display, geometry)
                self.drag(display, (8.3, 8.6), (20.3, 15.6))
                x, y = (float(text) for text in self.shown(window))
                np.testing.assert_allclose((x - middle[0], y - middle[1]), (12, 7), atol=1.0)
                self.type_in(window, 100, 12)
                self.assertEqual(self.shown(window), ["39", "12"])
                self.type_in(window, None, -3)
                self.assertEqual(self.told(window), "y = -3 is outside the image (0 to 29): the middle is at 0.")
                self.assertEqual(self.shown(window), ["39", "0"])
                self.assertTrue(np.isfinite(window._y).all())
                before = display.viewer.selection_geometry()
                self.type_in(window, "x")
                self.assertEqual(self.told(window), "x needs a number: the area stays.")
                self.assertEqual(display.viewer.selection_geometry(), before)

    def test_falling_and_uneven_axes(self) -> None:
        for name, axes in AXES.items():
            with self.subTest(name):
                stack = picture(*axes)
                display = self.open(stack)
                x, y = stack.x_coords, stack.y_coords
                window = self.area(display, {"type": "point", "point": [float(x[2]), float(y[2])]})
                self.type_in(window, repr(float(x[20])), repr(float(y[11])))
                np.testing.assert_allclose(window._y, stack.data[:, 11, 20])

    def test_an_area_that_a_line_took_off_the_image(self) -> None:
        display = self.open(picture())
        window = self.area(display, self.AREAS[0][0])
        display.viewer.start_line_profile_drawing()
        self.drag(display, (20, 20), (30, 25))
        self.assertFalse(display.viewer.has_area_selection())
        self.type_in(window, 21, 17)
        self.assertEqual(self.shown(window), ["21", "17"])
        typed = window._y.copy()
        self.area(display, window.selection_geometry())
        np.testing.assert_allclose(window._y, typed)

    def test_the_t_profile_follows(self) -> None:
        chunks = [picture(name=f"scan_{number}") for number in (1, 2)]
        display = self.open(combine_stacks(chunks, name="scans"))
        window = self.area(display, self.AREAS[0][0])
        self.window.plot_t_profile(source_display=display)
        t_window = self.window.t_profile_window
        self.assertTrue(t_window.places.isHidden())
        self.type_in(window, 21, 17)
        self.assertEqual(t_window.selection_geometry(), window.selection_geometry())


class RowTests(unittest.TestCase):
    def test_the_digits_that_are_shown(self) -> None:
        pixels = np.arange(100)
        self.assertEqual(place_text(2.1, pixels), "2.1")
        self.assertEqual(place_text(12.3456789, pixels), "12.34568")
        self.assertEqual(place_text(3.6e-15, pixels), "0")
        self.assertEqual(place_text(1.5e-6, 1e-6 * pixels), "1.5e-6")
        for coords in (700 + 1e-4 * pixels, 1e6 + pixels, -3e-9 * pixels, [5.0]):
            number = float(np.mean(coords)) + np.ptp(coords) / 777
            step = np.ptp(coords) / 99 or 1.0
            self.assertLess(abs(parse_finite(place_text(number, coords)) - number), 1e-4 * step)


class NarrowWindowTests(TypingCase):
    def test_the_fields_never_widen_a_window(self) -> None:
        display = self.open(picture(700.0 + 1e-4 * np.arange(COLUMNS), 1e-9 * np.arange(ROWS)))
        line = self.line(display, (700.0001234567, 1.234567e-9), (700.0021, 2.1e-8))
        plane = self.plane(display)
        area = self.area(display, {"type": "point", "point": [700.0001234567, 1.234567e-9]})
        for window in (line, plane, area):
            for width in (900, 320, 900):
                window.resize(width, 600)
                self.app.processEvents()
                self.app.processEvents()
                self.assertEqual(window.width(), width)
                row = window.places
                for field in row.fields:
                    place = field.geometry()
                    self.assertTrue(row.rect().contains(place), (width, place, row.rect()))
                    # All of the number can be read.
                    room = field.fontMetrics().horizontalAdvance(field.text())
                    self.assertGreaterEqual(field.width(), room + 4)
                rows = {field.y() for field in row.fields}
                self.assertEqual(len(rows), 2 if width == 320 and window is not area else 1)

    def test_a_row_alone(self) -> None:
        row = PlaceRow(("From", "to"), "line")
        row.take_typed()  # nothing to move
        row.show_places([(1, 2), (3, 4)])
        self.assertEqual([field.text() for field in row.fields], ["1", "2", "3", "4"])
        row.show_places([])
        self.assertEqual([field.text() for field in row.fields], [""] * 4)
        row.deleteLater()


if __name__ == "__main__":
    unittest.main()
