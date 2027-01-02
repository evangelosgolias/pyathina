"""Cursors A to D of an image window (⌘I): strip, pairs, look, mouse."""

from __future__ import annotations

import math
import os
import random
import time
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import app_settings, use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtGui import QColor
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QColorDialog, QMenu, QMessageBox

from pyathina import image_cursors
from pyathina.info_cursor import PixelReading, Quantity, info_cursor_for
from pyathina.models import ImageStack
from tests.cursor_hands import LEFT, NO_KEY, SHIFT, CursorHands
from tests.main_window_case import MainWindowTestCase, set_scaling


def stack_of(data, x, y, units=("nm", "nm"), value_unit="") -> ImageStack:
    data = np.asarray(data)
    data = data[None] if data.ndim == 2 else data
    array = xr.DataArray(
        data, dims=("z", "y", "x"),
        coords={"z": np.arange(len(data), dtype=float), "y": np.asarray(y, float), "x": np.asarray(x, float)},
    )
    for axis, unit in zip("xy", units):
        if unit:
            array.coords[axis].attrs["units"] = unit
    if value_unit:
        array.attrs["units"] = value_unit
    return ImageStack(data, name="Fe", data_array=array)


class ImageCursorsCase(CursorHands, MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        app_settings().remove(image_cursors.LOOK_KEY)
        self.addCleanup(app_settings().remove, image_cursors.LOOK_KEY)

    def open(self, stack: ImageStack, size=(640, 600)):
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        self.display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id)
        self.display.resize(*size)
        self.settle()
        self.window.toggle_info_cursor()
        self.settle()
        self.cursors = info_cursor_for(self.display).cursors
        self.viewer = self.display.viewer
        # In front once the panels that open beside it are there.
        end = time.monotonic() + 10.0
        while QApplication.activeWindow() is not self.display and time.monotonic() < end:
            QTest.qWait(10)
            self.display.activateWindow()
        return item_id

    def open_plain(self, layers: int = 3, **kwargs):
        """50 x 40 pixels, each with a value of its own."""
        data = np.arange(layers * 40 * 50, dtype=float).reshape(layers, 40, 50)
        self.data = data
        return self.open(stack_of(data, np.arange(50) * 0.5, np.arange(40) * 0.5), **kwargs)

    def pixel(self, letter: str) -> tuple[int, int]:
        cursor = self.cursors.cursors[letter]
        return cursor.column, cursor.row


class PlacingTests(ImageCursorsCase):
    def test_command_i_shows_a_and_the_other_letters_wait_in_the_strip(self) -> None:
        self.open_plain()
        strip = self.cursors.strip
        self.assertEqual(self.cursors.placed(), "A")
        self.assertTrue(strip.isVisible())
        self.assertEqual([letter for letter, row in strip.rows.items() if row.isVisible()], ["A"])
        self.assertEqual([letter for letter, badge in strip.letters.items() if badge.isVisible()], ["B", "C", "D"])
        self.assertEqual(strip.rows["A"].lbl_pair.text(), "")

    def test_a_click_puts_a_letter_in_the_middle_of_what_is_shown(self) -> None:
        self.open_plain()
        self.viewer.plot.vb.setRange(xRange=(2.0, 6.0), yRange=(10.0, 14.0), padding=0.0)
        self.settle()
        QTest.mouseClick(self.cursors.strip.letters["B"], LEFT)
        self.settle()
        self.assertEqual(self.cursors.placed(), "AB")
        self.assertEqual(self.pixel("B"), (8, 24))
        # Removed and clicked again after a zoom: in the new middle.
        self.cursors.remove("B")
        self.viewer.plot.vb.setRange(xRange=(0.0, 24.0), yRange=(0.0, 19.0), padding=0.0)
        self.settle()
        QTest.mouseClick(self.cursors.strip.letters["B"], LEFT)
        self.assertEqual(self.pixel("B"), (24, 19))

    def test_letters_are_dragged_from_the_strip(self) -> None:
        self.open_plain()
        self.drag_letter("C", self.at(4.1, 15.2))
        self.assertEqual(self.cursors.placed(), "AC")
        self.assertEqual(self.pixel("C"), (8, 30))
        self.assertIn(f"{self.data[0, 30, 8]:g}", self.cursors.strip.rows["C"].shown_text())
        # Dropped beside the image: still a letter of the strip.
        self.drag_letter("D", QPoint(3, 3))
        self.assertEqual(self.cursors.placed(), "AC")
        self.assertTrue(self.cursors.strip.letters["D"].isVisible())

    def test_dragged_on_the_image_and_off_it(self) -> None:
        self.open_plain()
        cursor = self.cursors.cursors["A"]
        self.drag(self.at(*cursor.target.pos()), self.at(5.1, 7.4))
        self.assertEqual(self.pixel("A"), (10, 15))
        # By its letter: the cursor keeps its distance to the mouse.
        start = self.at(5.0, 7.5) + QPoint(12, -14)
        self.drag(start, start + (self.at(8.0, 3.0) - self.at(5.0, 7.5)))
        self.assertEqual(self.pixel("A"), (16, 6))
        # A little beyond the edge: on the outermost pixel.
        self.drag(self.at(8.0, 3.0), self.at(-0.25, 3.0) - QPoint(5, 0))
        self.assertEqual(self.pixel("A"), (0, 6))
        self.assertEqual(self.cursors.placed(), "A")
        removed = []
        cursor.hidden.connect(lambda: removed.append(True))
        self.drag(self.at(0.0, 3.0), self.at(-0.25, 3.0) - QPoint(20, 0))
        self.assertEqual((self.cursors.placed(), removed), ("", [True]))
        self.assertTrue(self.cursors.strip.isVisible())  # and its letter is back there
        self.assertTrue(self.cursors.strip.letters["A"].isVisible())
        self.assertFalse(cursor.target.isVisible())
        self.assertEqual(cursor.target.opacity(), 1.0)

    def test_off_what_is_seen_of_a_zoomed_image(self) -> None:
        self.open_plain()
        self.viewer.plot.vb.setRange(xRange=(8.0, 12.0), yRange=(8.0, 11.0), padding=0.0)
        self.settle()
        self.cursors.cursors["A"].move_to(10.0, 9.0)
        edge = self.viewer.mapFromScene(self.viewer.plot.vb.sceneBoundingRect().bottomRight())
        self.drag(self.at(10.0, 9.0), QPoint(self.at(10.0, 9.0).x(), edge.y() + 15))
        self.assertEqual(self.cursors.placed(), "")

    def test_the_close_button_and_command_i(self) -> None:
        self.open_plain()
        QTest.mouseClick(self.cursors.strip.letters["B"], LEFT)
        QTest.mouseClick(self.cursors.strip.btn_close, LEFT)
        self.assertEqual(self.cursors.placed(), "")
        self.assertFalse(self.cursors.strip.isVisible())
        self.window.toggle_info_cursor()
        self.assertEqual(self.cursors.placed(), "A")  # the others wait again
        self.cursors.cursors["B"].put_in_middle()
        self.cursors.remove("A")
        self.window.toggle_info_cursor()  # the strip is there: all goes
        self.assertEqual(self.cursors.placed(), "")
        self.assertFalse(self.cursors.strip.isVisible())

    def test_the_image_has_the_keys_again_after_a_field_goes(self) -> None:
        self.open_plain()
        field = self.cursors.strip.rows["A"].fields["x"]
        QTest.mouseClick(field, LEFT)
        self.assertTrue(field.hasFocus())
        QTest.mouseClick(self.cursors.strip.btn_close, LEFT)
        self.assertIs(QApplication.focusWidget(), self.viewer)

    def test_keys_move_the_cursor_used_last(self) -> None:
        self.open_plain()
        QTest.mouseClick(self.cursors.strip.letters["B"], LEFT)
        before = self.pixel("A")
        self.viewer.setFocus()
        alt = Qt.KeyboardModifier.AltModifier
        QTest.keyClick(self.viewer, Qt.Key.Key_Right, alt)
        self.assertEqual((self.pixel("A"), self.pixel("B")), (before, (before[0] + 1, before[1])))
        self.cursors.cursors["A"].target.setPos(3.0, 3.0)  # used: the keys are its own now
        QTest.keyClick(self.viewer, Qt.Key.Key_Down, alt | Qt.KeyboardModifier.ShiftModifier)
        self.assertEqual(self.pixel("A"), (6, 16))
        self.cursors.remove("A")
        QTest.keyClick(self.viewer, Qt.Key.Key_Left, alt)
        self.assertEqual(self.pixel("B"), before)


class PairDragTests(ImageCursorsCase):
    """⇧-drag: both cursors of a pair."""

    def put(self, **pixels) -> None:
        for letter, (column, row) in pixels.items():
            cursor = self.cursors.cursors[letter]
            cursor.show()
            cursor.column, cursor.row = column, row
        self.cursors.refresh()
        self.settle()

    def places(self, letters: str) -> list[tuple[int, int]]:
        return [self.pixel(letter) for letter in letters]

    def mark(self, letter: str) -> QPoint:
        place = self.cursors.cursors[letter].target.pos()
        return self.at(place.x(), place.y())

    def test_both_go_the_same_way_and_stop_at_the_edge(self) -> None:
        self.open_plain()
        self.put(A=(10, 10), B=(20, 30), C=(5, 5))
        self.drag(self.at(5.0, 5.0), self.at(9.0, 3.0), self.at(2.0, 9.0), self.at(8.0, 4.0), keys=SHIFT)
        self.assertEqual(self.places("ABC"), [(16, 8), (26, 28), (5, 5)])
        # C alone of its pair: an ordinary drag.
        self.drag(self.mark("C"), self.at(10.0, 10.0), keys=SHIFT)
        self.assertEqual(self.places("ABC"), [(16, 8), (26, 28), (20, 20)])
        # Far off the image: both stop where B is in the corner, nothing is removed.
        self.drag(self.mark("A"), self.at(40.0, 40.0), keys=SHIFT)
        self.assertEqual(self.places("AB"), [(39, 19), (49, 39)])
        self.drag(self.mark("B"), self.at(-9.0, -9.0), keys=SHIFT)
        self.assertEqual(self.places("AB"), [(0, 0), (10, 20)])
        self.assertEqual(self.cursors.placed(), "ABC")
        self.assertFalse(self.viewer.has_roi())

    def test_shift_counts_as_the_button_goes_down(self) -> None:
        self.open_plain()
        self.put(A=(10, 10), B=(20, 20))
        self.drag(self.at(5.0, 5.0), self.at(7.0, 5.0), then=SHIFT)
        self.assertEqual(self.places("AB"), [(14, 10), (20, 20)])
        self.drag(self.at(7.0, 5.0), self.at(8.0, 5.0), keys=SHIFT, then=NO_KEY)
        self.assertEqual(self.places("AB"), [(16, 10), (22, 20)])
        self.drag(self.at(8.0, 5.0), self.at(5.0, 5.0))
        self.assertEqual(self.places("AB"), [(10, 10), (22, 20)])

    def test_zoomed_turned_and_uneven_axes(self) -> None:
        x = np.cumsum(np.linspace(0.2, 1.0, 50))[::-1]  # falling and uneven
        self.open(stack_of(np.arange(2000.0).reshape(40, 50), x, np.arange(40) * 0.5))
        box = self.cursors.view_box
        for turned in (False, True):
            box.invertX(turned)
            box.setRange(xRange=(x[35], x[5]), yRange=(2.0, 15.0), padding=0.0)
            self.settle()
            self.put(A=(12, 12), B=(25, 20))
            start = self.mark("A")
            goal = self.at(float(x[18]), 8.0)
            self.drag(start, goal, keys=SHIFT)
            self.assertEqual(self.places("AB"), [(18, 16), (31, 24)])
            self.drag(self.mark("A"), start + QPoint(60, 9), start, keys=SHIFT)
            self.assertEqual(self.places("AB"), [(12, 12), (25, 20)])

    def test_beside_a_cursor_and_on_its_line_shift_draws_the_area(self) -> None:
        self.open_plain()
        self.put(A=(10, 10), B=(20, 20))
        self.choose("AB", "Crosshair")
        self.drag(self.at(12.0, 5.0), self.at(16.0, 9.0), keys=SHIFT)
        self.assertTrue(self.viewer.has_roi())
        self.assertEqual(self.places("AB"), [(10, 10), (20, 20)])


class TypingTests(ImageCursorsCase):
    def test_typed_places_go_to_the_nearest_pixel(self) -> None:
        self.open_plain()
        self.type_in("A", "x", "7.3")
        self.type_in("A", "y", "2")
        self.assertEqual(self.pixel("A"), (15, 4))
        fields = self.cursors.strip.rows["A"].fields
        self.assertEqual([fields[axis].text() for axis in "xy"], ["7.5", "2"])
        self.assertEqual(tuple(self.cursors.cursors["A"].target.pos()), (7.5, 2.0))
        self.assertEqual(self.said(), "")
        # In the outer half of the last pixel: still on the image.
        self.type_in("A", "x", "24.7")
        self.assertEqual((self.pixel("A")[0], self.said()), (49, ""))

    def test_outside_the_image_is_its_edge_and_is_said(self) -> None:
        self.open_plain()
        self.type_in("A", "x", "30")
        self.assertEqual(self.pixel("A")[0], 49)
        self.assertEqual(self.said(), "x = 30 nm is outside the image: cursor A is at its edge, x = 24.5 nm.")
        self.type_in("A", "y", "-4")
        self.assertEqual(self.pixel("A")[1], 0)
        self.assertIn("y = -4 nm is outside", self.said())

    def test_no_number_and_escape_leave_it_where_it_is(self) -> None:
        self.open_plain()
        before = self.pixel("A")
        field = self.cursors.strip.rows["A"].fields["x"]
        shown = field.text()
        for text in ("here", "", "nan", "inf"):
            field.setFocus()
            field.selectAll()
            QTest.keyClick(field, Qt.Key.Key_Delete)
            QTest.keyClicks(field, text)
            QTest.keyClick(field, Qt.Key.Key_Return)
            self.assertEqual((self.pixel("A"), field.text()), (before, shown), text)
            self.assertEqual(self.said(), "Cursor A stays: x needs a number.")
        QTest.keyClicks(field, "3")
        QTest.keyClick(field, Qt.Key.Key_Escape)
        QTest.keyClick(field, Qt.Key.Key_Return)
        self.assertEqual((self.pixel("A"), field.text()), (before, shown))

    def test_typing_goes_on_while_the_layer_changes(self) -> None:
        self.open_plain()
        field = self.cursors.strip.rows["A"].fields["x"]
        QTest.mouseClick(field, LEFT)
        field.selectAll()
        QTest.keyClicks(field, "1.")
        QTest.keyClick(field, Qt.Key.Key_Left)  # the keys belong to the field
        self.assertEqual(self.display.current_index, 0)
        QTest.keyClick(field, Qt.Key.Key_End)
        self.display.set_frame(1)
        self.settle()
        self.assertEqual(field.text(), "1.")
        QTest.keyClicks(field, "5")
        QTest.keyClick(field, Qt.Key.Key_Tab)  # Tab takes it too
        self.assertEqual(self.pixel("A")[0], 3)
        row = self.pixel("A")[1]
        self.assertIn(f"{self.data[1, row, 3]:g}", self.cursors.strip.rows["A"].shown_text())


class ReadingTests(ImageCursorsCase):
    """Against numbers taken from the data and the axes directly."""

    def check_pair(self, first, second, shown, x, y, units, *, distance: bool) -> None:
        places = dict(zip("AB", (first, second)))
        for letter, (column, row) in places.items():
            cursor = self.cursors.cursors[letter]
            if not cursor.is_shown():
                cursor.show()
            self.type_in(letter, "x", repr(float(x[column])))
            self.type_in(letter, "y", repr(float(y[row])))
            self.assertEqual(self.pixel(letter), (column, row))
            line = self.cursors.strip.rows[letter].text()
            self.assertIn(f"p {column}, q {row}", line)
            value = self.cursors.cursors[letter].reading.value.value
            self.assertEqual(float(value), float(shown[row, column]))
            # Where the picture has this pixel.
            self.assertEqual(
                self.viewer.image_item.image[row, column]
                if self.viewer.image_item.axisOrder == "row-major"
                else self.viewer.image_item.image[column, row],
                shown[row, column],
            )
        readings = [self.cursors.cursors[letter].reading for letter in "AB"]
        (dx, dy), distances = image_cursors.difference(*readings)
        dx_right, dy_right = x[second[0]] - x[first[0]], y[second[1]] - y[first[1]]
        self.assertAlmostEqual(dx.value, dx_right, places=9)
        self.assertAlmostEqual(dy.value, dy_right, places=9)
        self.assertEqual((dx.unit, dy.unit), tuple(unit or "px" for unit in units))
        pixels = math.hypot(second[0] - first[0], second[1] - first[1])
        self.assertAlmostEqual(distances[-1].value, pixels)
        self.assertEqual(distances[-1].unit, "pixels")
        self.assertEqual(len(distances), 2 if distance else 1)
        if distance:
            self.assertAlmostEqual(distances[0].value, math.hypot(dx_right, dy_right), places=9)
            self.assertEqual(distances[0].unit, units[0])  # none of a scale without one

    def test_axes_of_all_kinds(self) -> None:
        rng = np.random.default_rng(3)
        uneven = np.cumsum(np.linspace(0.05, 0.4, 24)) + 700.0
        cases = {
            "square": (np.linspace(0, 5, 30), np.linspace(0, 5, 30), ("µm", "µm"), True),
            "not square": (np.linspace(-3, 9, 41), np.linspace(1, 2, 17), ("µm", "µm"), True),
            "two spellings": (np.linspace(0, 5, 20), np.linspace(0, 4, 16), ("um", "µm"), True),
            "falling": (np.linspace(9, -3, 31), np.linspace(4, 0, 23), ("nm", "nm"), True),
            "uneven": (np.linspace(-15, 15, 33), uneven, ("°", "eV"), False),
            "uneven and falling": (uneven[::-1], np.linspace(0, 1, 12), ("eV", "eV"), True),
            "µm against nm": (np.linspace(0, 5, 20), np.linspace(0, 5000, 20), ("µm", "nm"), False),
            "one unit missing": (np.linspace(0, 5, 20), np.linspace(0, 3, 20), ("µm", ""), False),
            "scaled without a unit": (np.linspace(0, 5, 20), np.linspace(0, 3, 20), ("", ""), True),
            "pixels only": (np.arange(25.0), np.arange(18.0), ("", ""), False),
        }
        for name, (x, y, units, distance) in cases.items():
            with self.subTest(name):
                data = rng.normal(100.0, 20.0, (len(y), len(x)))
                self.open(stack_of(data, x, y, units))
                last = (len(x) - 1, len(y) - 1)
                self.check_pair((2, 3), (len(x) - 4, len(y) // 2), data, x, y, units, distance=distance)
                self.check_pair(last, (0, 0), data, x, y, units, distance=distance)
                self.display.close()
                self.settle()

    def test_what_the_strip_writes(self) -> None:
        data = np.round(np.random.default_rng(4).normal(100, 20, (81, 101)))
        self.open(stack_of(data, np.linspace(0, 10, 101), np.linspace(0, 8, 81), ("µm", "µm"), "counts"), (1100, 700))
        self.cursors.cursors["A"].move_to(2.1, 2.2)
        self.cursors.cursors["B"].show()
        self.cursors.cursors["B"].move_to(6.8, 5.1)
        self.settle()
        a, b = (self.cursors.strip.rows[letter] for letter in "AB")
        self.assertEqual(a.lbl_values.text(), f"{data[22, 21]:g} counts  ·  p 21, q 22")
        self.assertEqual(a.lbl_pair.text(), "Δx 4.7 µm   Δy 2.9 µm")
        self.assertEqual(b.lbl_pair.text(), "Distance 5.5227 µm   55.227 pixels")
        self.assertEqual(
            b.lbl_pair.whole(),
            "Δx = 4.7 µm  ·  Δy = 2.9 µm  ·  Distance = 5.522681 µm  ·  Distance = 55.22681 pixels",
        )
        self.assertEqual(a.text(), f"p 21, q 22  ·  x = 2.1 µm  ·  y = 2.2 µm  ·  value = {data[22, 21]:g} counts")
        # The second pair has nothing to do with the first; one cursor alone
        # has no differences.
        self.cursors.cursors["C"].show()
        self.cursors.remove("B")
        self.settle()
        for letter in "AC":
            self.assertEqual(self.cursors.strip.rows[letter].lbl_pair.whole(), "")

    def test_complex_images_and_maps_of_angles(self) -> None:
        rng = np.random.default_rng(5)
        x, y = np.linspace(0, 3, 24), np.linspace(0, 2, 16)
        data = rng.normal(size=(2, 16, 24)) + 1j * rng.normal(size=(2, 16, 24))
        self.open(stack_of(data, x, y), (900, 600))
        self.display.set_frame(1)
        for view, shown, name in (
            ("magnitude", np.abs(data[1]), "|z|"), ("real", data[1].real, "Re"),
            ("imaginary", data[1].imag, "Im"), ("phase", np.angle(data[1]), "φ"),
        ):
            with self.subTest(view):
                self.display.set_complex_view(view)
                self.settle()
                self.cursors.cursors["A"].move_to(x[7], y[9])
                reading = self.cursors.cursors["A"].reading
                wanted = shown[9, 7]
                if reading.value.unit == "°":
                    wanted = np.degrees(wanted)
                self.assertAlmostEqual(float(reading.value.value), wanted)
                self.assertIn(f"{name} = ", self.cursors.strip.rows["A"].shown_text())
        angles = rng.uniform(-180, 180, (16, 24))
        self.open(stack_of(angles, x, y, value_unit="°"), (900, 600))
        self.check_pair((3, 4), (20, 11), angles, x, y, ("nm", "nm"), distance=True)
        self.assertEqual(self.cursors.cursors["A"].reading.value.unit, "°")

    def test_all_four_follow_the_layer_and_new_data(self) -> None:
        item_id = self.open_plain()
        for letter, place in zip("ABCD", ((1, 1), (20, 2), (3, 18), (22, 17))):
            self.cursors.cursors[letter].show()
            self.cursors.cursors[letter].move_to(*place)
        pixels = {letter: self.pixel(letter) for letter in "ABCD"}
        self.display.set_frame(2)
        self.settle()
        for letter, (column, row) in pixels.items():
            self.assertEqual(self.cursors.cursors[letter].reading.value.value, self.data[2, row, column])
        # A smaller image: p and q stay as far as it has them, as for A alone.
        small = self.data[:, :20, :30] + 0.5
        self.window.experiment.get(item_id).stack = stack_of(small, np.arange(30) * 2.0, np.arange(20) * 2.0, ("µm", "µm"))
        self.display.set_stack(self.window.experiment.get(item_id).stack)
        self.settle()
        for letter, (column, row) in pixels.items():
            column, row = min(column, 29), min(row, 19)
            reading = self.cursors.cursors[letter].reading
            self.assertEqual((reading.column, reading.row), (column, row))
            self.assertEqual(reading.value.value, small[self.display.current_index, row, column])
            self.assertEqual((reading.x.value, reading.x.unit), (2.0 * column, "µm"))

    def test_the_strip_calls_the_axes_as_the_image_does(self) -> None:
        for (x_name, y_name), wanted in (
            (("y", "x"), ("y", "x")), (("kx", "E"), ("kx", "E")), (("Kinetic energy", "x"), ("x", "y")),
        ):
            stack = stack_of(np.ones((6, 8)), np.arange(8.0), np.arange(6.0), ("nm", "nm"))
            stack.data_array.coords["x"].attrs["long_name"] = x_name
            stack.data_array.coords["y"].attrs["long_name"] = y_name
            self.open(stack)
            self.cursors.cursors["A"].move_to(1, 1)
            self.cursors.cursors["B"].show()
            self.cursors.cursors["B"].move_to(3, 2)
            row = self.cursors.strip.rows["A"]
            self.assertEqual(tuple(label.text() for label in row.names.values()), wanted)
            self.assertEqual(row.lbl_pair.whole().split("  ·  ")[:2], [f"Δ{wanted[0]} = 2 nm", f"Δ{wanted[1]} = 1 nm"])
            self.assertIn(f"{x_name} = 1 nm", row.text())

    def test_no_distance_is_written_twice_for_pixels(self) -> None:
        def reading(column, row, step, unit=""):
            return PixelReading(
                column, row, Quantity("x", column * step, unit), Quantity("y", row * step, unit),
                Quantity("value", 1.0), [], [],
            )

        for step, unit, count in ((1.0, "", 1), (2.0, "", 2), (1.0, "nm", 2)):
            distances = image_cursors.difference(reading(0, 0, step, unit), reading(3, 4, step, unit))[1]
            self.assertEqual([one.value for one in distances], [5.0 * step, 5.0][-count:])


class LookTests(ImageCursorsCase):
    def test_the_menu_opens_on_a_cursor_only(self) -> None:
        self.open_plain()
        self.cursors.cursors["A"].move_to(6.0, 6.0)
        self.settle()
        entries = [
            "Cross", "Crosshair", "", "Size", "Show letters", "Color of A", "Color of B", "", "Remove A and B",
        ]
        middle = self.at(6.0, 6.0)
        for name, offset in (
            ("middle", (0, 0)), ("arm", (14, 0)), ("beside an arm", (3, 15)), ("letter", (13, -14)),
        ):
            with self.subTest(name):
                self.assertEqual(self.right_click(middle + QPoint(*offset)), entries)
        box_menu = self.viewer.plot.vb.menu
        for name, offset in (("beside", (-14, -14)), ("far", (120, 90))):
            with self.subTest(name):
                self.assertIsNone(self.right_click(middle + QPoint(*offset)))
                self.assertTrue(box_menu.isVisible())
                box_menu.close()
        # Without letters their place is the image's again.
        self.choose("AB", "Show letters")
        self.assertIsNone(self.right_click(middle + QPoint(13, -14)))
        box_menu.close()
        # The lines of a crosshair, all along; not those of a cross.
        place = QPoint(middle.x() + 110, middle.y() + 2)
        self.assertIsNone(self.right_click(place))
        box_menu.close()
        self.choose("AB", "Crosshair")
        self.assertEqual(self.right_click(place), entries)
        self.assertEqual(self.right_click(QPoint(middle.x() - 2, middle.y() + 120)), entries)
        self.assertIsNone(self.right_click(QPoint(middle.x() + 20, middle.y() + 120)))
        box_menu.close()

    def test_the_menu_of_the_letter_in_the_strip(self) -> None:
        self.open_plain()
        self.cursors.cursors["C"].show()
        opened = []
        with patch.object(QMenu, "exec", lambda menu, *_args: opened.append(menu.actions()[-1].text())):
            for letter in "AC":
                badge = self.cursors.strip.rows[letter].badge
                badge.customContextMenuRequested.emit(badge.rect().center())
        self.assertEqual(opened, ["Remove A and B", "Remove C and D"])

    def test_a_marquee_starts_on_a_line_of_a_crosshair(self) -> None:
        self.open_plain()
        self.cursors.cursors["A"].move_to(6.0, 6.0)
        self.choose("AB", "Crosshair")
        self.drag(self.at(6.0, 14.0), self.at(14.0, 18.0))
        self.assertEqual(self.pixel("A"), (12, 12))  # the line gives the drag to the image

    def test_shape_and_size_count_for_the_pair_and_new_windows(self) -> None:
        self.open_plain()
        first = self.cursors
        for letter in "BCD":
            first.cursors[letter].show()
        self.open_plain()
        second = self.cursors
        for letter in "BCD":
            second.cursors[letter].show()
        self.choose("CD", "Crosshair")
        self.choose("CD", "Size", "Large")
        self.choose("CD", "Show letters")
        self.choose("AB", "Color of B", "Cyan")
        for letter, cursor in second.cursors.items():
            self.assertEqual(cursor.vline.isVisible(), letter in "CD")
            self.assertEqual(cursor.hline.isVisible(), letter in "CD")
        self.assertEqual(second.look["CD"], {"shape": "crosshair", "size": "large", "letters": False})
        self.assertEqual(second.look["AB"], {"shape": "cross", "size": "medium", "letters": True})
        self.assertEqual(second.cursors["B"].target.pen.color(), QColor("#22d3ee"))
        self.assertIn("#22d3ee", second.strip.rows["B"].badge.styleSheet())
        self.assertEqual(first.look, image_cursors.usual_look())  # an open window keeps its own
        self.assertFalse(first.cursors["C"].vline.isVisible())
        self.open_plain()
        self.assertEqual(self.cursors.look, second.look)
        menu = self.cursors.menu("CD")
        ticked = {action.text() for action in menu.actions() if action.isChecked()}
        self.assertEqual(ticked, {"Crosshair"})
        # In the first window, something else: the rest of what was chosen stays.
        self.cursors = first
        self.choose("AB", "Size", "Small")
        stored = image_cursors.stored_look()
        self.assertEqual(stored["AB"]["size"], "small")
        self.assertEqual((stored["CD"], stored["B"]), (second.look["CD"], "#22d3ee"))

    def test_other_colors(self) -> None:
        self.open_plain()
        with patch.object(QColorDialog, "getColor", return_value=QColor("#123456")):
            self.choose("AB", "Color of A", "Other…")
        self.assertEqual(self.cursors.look["A"], "#123456")
        colors = next(action for action in self.cursors.menu("AB").actions() if action.text() == "Color of A").menu()
        self.assertEqual([action.text() for action in colors.actions() if action.isChecked()], ["Other…"])
        with patch.object(QColorDialog, "getColor", return_value=QColor()):  # cancelled
            self.choose("AB", "Color of A", "Other…")
        self.assertEqual(self.cursors.look["A"], "#123456")

    def test_remove_the_pair(self) -> None:
        self.open_plain()
        self.cursors.cursors["B"].show()
        self.cursors.cursors["D"].show()
        self.choose("AB", "Remove A and B")
        self.assertEqual(self.cursors.placed(), "D")
        self.assertTrue(self.cursors.strip.isVisible())

    def test_settings_nobody_can_read_give_the_usual_look(self) -> None:
        usual = image_cursors.usual_look()
        for text in ("{", "[1]", "7", '{"AB": 3, "A": 5}', '{"AB": {"shape": "star", "size": null}, "A": "no color"}'):
            app_settings().setValue(image_cursors.LOOK_KEY, text)
            self.assertEqual(image_cursors.stored_look(), usual, text)
        app_settings().setValue(image_cursors.LOOK_KEY, '{"CD": {"shape": "crosshair"}, "D": "#ffffff"}')
        look = image_cursors.stored_look()
        self.assertEqual((look["CD"]["shape"], look["CD"]["size"], look["D"]), ("crosshair", "medium", "#ffffff"))

    def test_letters_stay_on_the_graph_at_its_edges(self) -> None:
        self.open_plain()
        cursor = self.cursors.cursors["A"]
        graph = self.viewer.plot.vb.sceneBoundingRect()
        for x, y in ((0, 0), (24.5, 0), (24.5, 19.5), (0, 19.5)):
            cursor.move_to(x, y)
            self.settle()
            _cross, letter, _area = cursor.target._paths()
            self.assertTrue(graph.contains(cursor.target.mapToScene(letter.boundingRect()).boundingRect()), (x, y))


class WindowTests(ImageCursorsCase):
    def test_small_places_keep_their_exponent(self) -> None:
        places = np.arange(50) * 1.234567e-8 + 1.1e-6
        self.open(stack_of(np.ones((40, 50)), places, places[:40], units=("m", "m")))
        row, cursor = self.cursors.strip.rows["A"], self.cursors.cursors["A"]
        for width in (640, 420, 320, 640):
            self.display.resize(width, 560)
            self.settle()
            for axis, index in (("x", cursor.column), ("y", cursor.row)):
                field = row.fields[axis]
                self.assertIn("e-", field.text())
                self.assertLessEqual(field.fontMetrics().horizontalAdvance(field.text()), field.width() - 10)
                self.assertAlmostEqual(float(field.number()) / places[index], 1.0, places=6)
                # The keys go in and out again: the cursor stays.
                at = self.pixel("A")
                QTest.mouseClick(field, Qt.MouseButton.LeftButton)
                self.assertEqual(field.text(), field.number())
                QTest.keyClick(field, Qt.Key.Key_Return)
                self.settle()
                self.assertEqual(self.pixel("A"), at)

    def test_four_lines_never_widen_a_narrow_window(self) -> None:
        self.open_plain(size=(300, 560))
        width = self.display.width()
        least = self.display.minimumSizeHint().width()
        for letter in "BCD":
            self.cursors.cursors[letter].show()
        self.cursors.cursors["B"].move_to(0, 0)
        self.settle()
        self.assertEqual(self.display.width(), width)
        self.assertLessEqual(self.display.minimumSizeHint().width(), max(width, least))
        for row in self.cursors.strip.rows.values():
            for field in row.fields.values():
                self.assertGreaterEqual(field.width(), 44)
            for line in (row.lbl_values, row.lbl_pair):
                if line.isVisible():
                    self.assertLessEqual(
                        line.fontMetrics().horizontalAdvance(line.text()), line.contentsRect().width()
                    )
            self.assertIn("p ", row.text())  # all of it to copy
            # The differences have no room: they are copied with the value.
            self.assertFalse(row.lbl_pair.isVisible())
            self.assertIn("Δx = ", row.text())
            self.assertIn("Δx = ", row.lbl_values.toolTip())
        self.type_in("C", "x", "2")
        self.assertEqual(self.pixel("C")[0], 4)
        self.display.resize(900, 700)
        self.settle()
        self.assertTrue(row.lbl_pair.isVisible())
        self.assertNotIn("Δx", row.text())

    def test_exported_pictures_have_the_cursors(self) -> None:
        from pyathina.figure_clipboard import displayed_picture

        self.open_plain()
        self.cursors.cursors["A"].move_to(6.0, 6.0)
        self.choose("AB", "Crosshair")
        self.choose("AB", "Color of A", "Red")
        picture = displayed_picture(self.viewer, 2 * self.viewer.width())
        scale = picture.width() / self.viewer.width()
        place = self.at(12.0, 6.0)
        red = any(
            picture.pixelColor(int(place.x() * scale), int(place.y() * scale) + step) == QColor("#dc2626")
            for step in range(-4, 5)
        )
        self.assertTrue(red)

    def test_closing_while_cursors_are_out(self) -> None:
        self.open_plain()
        self.cursors.cursors["B"].show()
        self.cursors.schedule_refresh()
        self.display.close()
        self.settle()

    def test_all_four_follow_what_the_program_does_to_the_image(self) -> None:
        """Each keeps its p and q, and reads the image there is now."""
        item_id = self.open_plain()
        places = {"A": (45, 30), "B": (3, 38), "C": (20, 5), "D": (49, 39)}
        for letter, (column, row) in places.items():
            cursor = self.cursors.cursors[letter]
            cursor.show()
            cursor.move_to(column * 0.5, row * 0.5)
        window, item = self.window, self.window.experiment.get(item_id)

        def check(step: str) -> None:
            self.settle()
            stack = window.experiment.get(item_id).stack
            image = stack.data[self.display.current_index]
            rows, columns = image.shape
            for letter, (column, row) in places.items():
                with self.subTest(step=step, letter=letter):
                    column, row = min(column, columns - 1), min(row, rows - 1)
                    self.assertEqual(self.pixel(letter), (column, row))
                    values = self.cursors.cursors[letter].values()
                    self.assertEqual(values["value"], image[row, column])
                    self.assertAlmostEqual(values["x"], stack.x_coords[column])
                    self.assertAlmostEqual(values["y"], stack.y_coords[row])
                places[letter] = (column, row)  # a smaller image keeps them at its edge
            first, second = (self.cursors.cursors[letter].values() for letter in "AB")
            dx, dy = second["x"] - first["x"], second["y"] - first["y"]
            told = self.cursors.strip.rows["A"].lbl_pair.whole()
            self.assertTrue(
                told.startswith("  ·  ".join(
                    Quantity(f"Δ{axis}", number, stack.axis_units("x")).text()
                    for axis, number in (("x", dx), ("y", dy))
                )), told,
            )

        check("start")
        self.display.set_frame(2)
        check("layer")
        self.assertTrue(window._ensure_processing_backup(item, self.display))
        set_scaling(window, item, (5.0, 0.0), (1.0, 9.0))
        check("scaling")
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            window.restore_experiment_backup(item_id)
        check("restored")
        item = window.experiment.get(item_id)
        part = ImageStack.from_xarray(item.stack.data_array.isel(x=slice(4, 40), y=slice(0, 25)), name="Fe")
        window._refresh_views_of_item(window.experiment.update_stack(item_id, part, update_name=False))
        check("cropped")

    def test_whatever_is_done_the_strip_says_what_the_image_has(self) -> None:
        item_id = self.open_plain()
        chance = random.Random(11)
        item = self.window.experiment.get(item_id)

        def any_place() -> QPoint:
            return QPoint(chance.randrange(self.viewer.width()), chance.randrange(self.viewer.height()))

        def drag_one() -> None:
            letters = self.cursors.placed()
            if letters:
                letter = chance.choice(letters)
                self.drag(self.at(*self.cursors.cursors[letter].target.pos()), any_place())

        def put_one() -> None:
            waiting = [letter for letter, badge in self.cursors.strip.letters.items() if badge.isVisible()]
            if waiting:
                letter = chance.choice(waiting)
                if chance.random() < 0.5:
                    QTest.mouseClick(self.cursors.strip.letters[letter], LEFT)
                else:
                    self.drag_letter(letter, any_place())

        def type_one() -> None:
            letters = self.cursors.placed()
            if letters:
                self.type_in(chance.choice(letters), chance.choice("xy"), f"{chance.uniform(-5, 30):.3f}")

        def zoom() -> None:
            x, y = chance.uniform(0, 15), chance.uniform(0, 12)
            self.viewer.plot.vb.setRange(xRange=(x, x + 8), yRange=(y, y + 6), padding=0.0)

        steps = [
            drag_one, drag_one, put_one, put_one, type_one, zoom,
            self.viewer.plot.vb.autoRange,
            lambda: self.display.set_frame(chance.randrange(3)),
            self.window.toggle_info_cursor,
            lambda: self.choose(chance.choice(["AB", "CD"]), chance.choice(["Cross", "Crosshair", "Show letters"])),
            lambda: self.display.resize(chance.randrange(300, 900), 560),
        ]
        for number in range(150):
            chance.choice(steps)()
            self.settle()
            placed = self.cursors.placed()
            strip = self.cursors.strip
            shown = self.viewer.current_image
            self.assertTrue(strip.isVisible() or not placed, number)
            for letter, cursor in self.cursors.cursors.items():
                self.assertEqual(cursor.target.isVisible(), letter in placed, number)
                if letter not in placed:
                    self.assertFalse(cursor.vline.isVisible() or cursor.hline.isVisible(), number)
                    continue
                self.assertTrue(strip.rows[letter].isVisible(), number)
                column, row = self.pixel(letter)
                self.assertEqual(cursor.reading.value.value, shown[row, column], number)
                self.assertEqual(
                    tuple(cursor.target.pos()), (item.stack.x_coords[column], item.stack.y_coords[row]), number
                )
                self.assertEqual(
                    [strip.rows[letter].fields[axis].text() for axis in "xy"],
                    [f"{item.stack.x_coords[column]:g}", f"{item.stack.y_coords[row]:g}"], number,
                )
            for pair in image_cursors.PAIRS:
                both = all(letter in placed for letter in pair)
                self.assertEqual(bool(strip.rows[pair[0]].lbl_pair.whole()), both, number)
