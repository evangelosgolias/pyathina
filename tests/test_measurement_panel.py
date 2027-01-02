"""The panel Image measurements: known distances in pixels, along the axes and by
a scale, real or reciprocal, with real clicks, drags and typing."""

import math
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QColor
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QLabel, QLineEdit

from pyathina.measurement_marks import (
    MEASUREMENT_METADATA_KEY, mark_units, mark_values, only_pixels, report_table, scale_factor_of,
)
from pyathina.models import ImageStack
from pyathina.theme import apply_appearance, tokens, widget_role
from tests.main_window_case import MainWindowTestCase, give_scaling, measured, set_scaling

LEFT = Qt.MouseButton.LeftButton


def with_axes(data, x=None, y=None, x_unit="", y_unit="", name="scan_014") -> ImageStack:
    stack = ImageStack(np.asarray(data, dtype=np.float64), name=name)
    for axis, values, unit in (("x", x, x_unit), ("y", y, y_unit)):
        if values is not None:
            stack.data_array = stack.data_array.assign_coords({axis: (axis, np.asarray(values, dtype=np.float64), {"units": unit})})
    return stack


class TableTests(unittest.TestCase):
    """The numbers, without a window."""

    def table(self, first, second, units="", **options) -> dict:
        two_pi = options.pop("two_pi", False)
        factor = options.pop("factor", None)
        reciprocal = options.pop("reciprocal", False)
        values = mark_values([first, second], factor or 1.0, two_pi, units)
        return dict(report_table(values, units, factor is not None, reciprocal, two_pi, **options))

    def test_only_the_columns_that_say_something(self) -> None:
        points, units = ((0.0, 0.0), (3.0, 4.0)), mark_units("µm", "µm")
        self.assertEqual(list(self.table(*points, units, pixels=(3, 4), axes=False)), ["Pixels"])
        self.assertEqual(list(self.table(*points, units, pixels=(6, 8))), ["Pixels", "Axes (µm)"])
        self.assertEqual(
            list(self.table(*points, units, pixels=(6, 8), reciprocal=True)), ["Pixels", "Axes (µm)", "1/distance (µm⁻¹)"]
        )
        self.assertEqual(list(self.table(*points, units, reciprocal=True, two_pi=True))[-1], "2π/distance (µm⁻¹)")
        self.assertEqual(list(self.table(*points, units, factor=2.0))[-1], "Scaled (Real)")
        self.assertEqual(list(self.table(*points, units, factor=2.0, reciprocal=True))[-1], "Scaled (Rec)")

    def test_a_scale_in_proportion_and_in_inverse_proportion(self) -> None:
        rng = np.random.default_rng(14)
        for _ in range(200):
            value, reference, distance = 10.0 ** rng.uniform(-9, 9, 3)
            angle = rng.uniform(0.1, 1.4)
            dx, dy = distance * math.cos(angle), -distance * math.sin(angle)
            for reciprocal in (False, True):
                factor = scale_factor_of(value, reference, reciprocal)
                [*_others, (head, numbers)] = self.table((0.0, 0.0), (dx, dy), factor=factor, reciprocal=reciprocal).items()
                for (number, unit), length in zip(numbers, (distance, dx, dy)):
                    wanted = value * reference / abs(length) if reciprocal else value * length / reference
                    self.assertEqual(unit, "")
                    self.assertAlmostEqual(number / wanted, 1.0, places=12)

    def test_an_axis_that_counts_the_pixels(self) -> None:
        for coords, unit, counts in (
            (np.arange(5), "", True), (np.arange(5), "px", True), (np.arange(5), "index", True), (np.arange(5) + 10, "", True),
            ([7.0], "", True), (np.arange(5), "µm", False), (np.arange(5) * 2, "", False), (np.arange(5)[::-1], "", False),
            ([0, 1, 2, 4], "", False),
        ):
            self.assertIs(only_pixels(np.asarray(coords, dtype=float), unit), counts, (coords, unit))


class PanelCase(MainWindowTestCase):
    def shown(self, stack: ImageStack):
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id, display)
        QTest.mouseClick(self.window.processing.btn_measure_distance, LEFT)
        self.app.processEvents()
        return display, display.measurement_panel

    def click(self, button) -> None:
        self.assertTrue(button.isEnabled() and button.isVisible(), button.text())
        QTest.mouseClick(button, LEFT)

    def type(self, edit: QLineEdit, text: str, *, enter: bool = True) -> None:
        edit.window().activateWindow()
        edit.setFocus()
        self.app.processEvents()
        # Without the focus, a letter is a shortcut of the main window.
        self.assertIs(QApplication.focusWidget(), edit)
        edit.selectAll()
        QTest.keyClicks(edit, text)
        if enter:
            QTest.keyClick(edit, Qt.Key.Key_Return)

    def place(self, panel, *points) -> None:
        for pair, point in zip(panel.edits, points):
            for edit, number in zip(pair, point):
                self.type(edit, repr(float(number)))

    def numbers(self, panel) -> dict[str, list[float]]:
        """The table with all digits, as it is copied."""
        return {
            head.text(): [float(cells[column].full) if cells[column].full else math.nan for cells in panel.cells]
            for column, head in enumerate(panel.heads) if head.text()
        }

    def set_scale(self, panel, value) -> None:
        self.type(panel.edit_scale, str(value), enter=False)
        self.click(panel.btn_set_scale)


class KnownDistancesTests(PanelCase):
    def test_an_image_in_pixels(self) -> None:
        _display, panel = self.shown(ImageStack(np.zeros((1, 40, 60)), name="scan_014"))
        self.place(panel, (10, 10), (13, 14))
        self.assertEqual(measured(panel), {"Pixels": ["5", "3", "4"]})
        self.set_scale(panel, 2)
        self.assertEqual(measured(panel), {"Pixels": ["5", "3", "4"], "Scaled (Real)": ["2", "1.2", "1.6"]})
        self.assertEqual(panel.lbl_scale.text(), "5 pixels = 2")
        self.place(panel, (10, 10), (22, 26))
        self.assertEqual(measured(panel)["Scaled (Real)"], ["8", "4.8", "6.4"])

    def test_axes_with_pixels_of_other_sizes_falling_and_uneven(self) -> None:
        zeros = np.zeros((1, 41, 61))
        uneven = np.concatenate([np.arange(31) * 0.5, 15.0 + np.arange(1, 31) * 0.1])
        for name, x, y, first, second, pixels, axes in (
            # (20 px · 0.5, 15 px · 0.5) is 12.5 long
            ("square", np.arange(61) * 0.5, np.arange(41) * 0.5, (5, 5), (15, 12.5), (25, 20, 15), (12.5, 10, 7.5)),
            # The pixels are twice as wide as high: 30 µm and 40 µm are 60 and 160 of them
            ("not square", np.arange(61) * 0.5, np.arange(41) * 0.25, (0, 0), (3, 4), (17.088007490635, 6, 16), (5, 3, 4)),
            ("falling", np.arange(61) * 0.5, 20 - np.arange(41) * 0.5, (5, 15), (15, 7.5), (25, 20, 15), (12.5, 10, -7.5)),
            # From 14 over the border at 15 to 15.5: 2 wide pixels and 5 narrow ones
            ("uneven", uneven, np.arange(41) * 0.5, (14, 0), (15.5, 2), (math.hypot(7, 4), 7, 4), (2.5, 1.5, 2)),
        ):
            with self.subTest(name):
                _display, panel = self.shown(with_axes(zeros, x, y, "µm", "µm", name))
                self.place(panel, first, second)
                table = self.numbers(panel)
                np.testing.assert_allclose(table["Pixels"], pixels, rtol=1e-12)
                np.testing.assert_allclose(table["Axes (µm)"], axes, rtol=1e-12)
                # A scale goes by the distance along the axes: pixels may have two sizes.
                self.set_scale(panel, 10)
                np.testing.assert_allclose(self.numbers(panel)["Scaled (Real)"], np.multiply(axes, 10 / axes[0]), rtol=1e-12)

    def test_an_fft_reads_the_spacing_of_the_lattice(self) -> None:
        # Rows 8 pixels of 0.5 nm apart: 4 nm.
        place = np.arange(128) * 0.5
        lattice = np.cos(2 * np.pi * place / 4.0)[None, :] * np.ones((128, 1))
        display, _panel = self.shown(with_axes(lattice[None], place, place, "nm", "nm"))
        self.window.fft_active_stack()
        transform = next(item for item in self.window.experiment.items() if item.name == "scan_014_fft")
        self.window.display_experiment_item(transform.item_id)
        display = self.window.stack_display_windows[transform.item_id]
        self.window._set_active_window(transform.item_id, display)
        QTest.mouseClick(self.window.processing.btn_measure_distance, LEFT)
        panel = display.measurement_panel
        image = np.array(display.stack.data[0])
        x, y = display.stack.x_coords, display.stack.y_coords
        image[np.argmin(np.abs(y)), np.argmin(np.abs(x))] = 0.0  # its mean
        row, column = np.unravel_index(np.argmax(image), image.shape)
        self.place(panel, (0, 0), (x[column], y[row]))
        self.click(panel.btn_reciprocal)
        self.assertEqual(measured(panel)["1/distance (nm)"], ["4", "4", "–"])
        self.click(panel.chk_two_pi)
        np.testing.assert_allclose(self.numbers(panel)["2π/distance (nm)"][0], 8 * np.pi, rtol=1e-9)
        self.click(panel.btn_mark_distance)
        self.assertEqual(display.measurement_marks()[0]["label"], "R = 25.13274 nm")

    def test_x_and_y_in_units_that_do_not_convert(self) -> None:
        _display, panel = self.shown(with_axes(np.zeros((1, 11, 11)), np.arange(11), np.arange(11), "deg", "eV"))
        self.place(panel, (1, 2), (4, 6))
        self.assertEqual(measured(panel), {"Pixels": ["5", "3", "4"], "Axes": ["undefined", "3 deg", "4 eV"]})
        self.set_scale(panel, 7)
        self.assertIn("different units", panel.lbl_message.text())
        self.assertNotIn("Scaled (Real)", measured(panel))


class ScaleTests(PanelCase):
    def setUp(self) -> None:
        super().setUp()
        ramp = np.arange(60.0) + 100.0 * np.arange(40.0)[:, None]
        self.display, self.panel = self.shown(ImageStack(np.stack([ramp, -ramp]), name="scan_014"))

    def blue(self) -> list[str]:
        return [button.text() for button in (self.panel.btn_real, self.panel.btn_reciprocal) if widget_role(button) == "primary"]

    def test_the_reciprocal_scale_of_a_diffraction_pattern(self) -> None:
        panel = self.panel
        self.place(panel, (10, 10), (30, 10))
        self.click(panel.btn_reciprocal)
        self.assertEqual(measured(panel)["1/distance (px⁻¹)"], ["0.05", "0.05", "–"])
        self.set_scale(panel, "2,72")  # a comma is a decimal point
        # What was typed shows where it was typed; others go as 20/d.
        self.assertEqual(measured(panel)["Scaled (Rec)"], ["2.72", "2.72", "–"])
        self.place(panel, (10, 10), (20, 10))
        self.assertEqual(measured(panel)["Scaled (Rec)"], ["5.44", "5.44", "–"])
        self.place(panel, (10, 10), (34, 42))  # 24, 32, 40
        np.testing.assert_allclose(
            self.numbers(panel)["Scaled (Rec)"], [2.72 * 20 / 40, 2.72 * 20 / 24, 2.72 * 20 / 32], rtol=1e-12
        )
        self.assertEqual((panel.lbl_kind.text(), panel.lbl_scale.text()), ("Rec", "20 pixels = 2.72"))
        self.click(panel.btn_mark_distance)
        [mark] = self.display.measurement_marks()
        self.assertEqual(mark["label"], "R = 1.36")
        self.assertTrue(mark["calibrated"])
        self.assertFalse(mark["inverse_two_pi"])

    def test_the_kind_of_a_scale_stays_until_it_is_removed(self) -> None:
        panel = self.panel
        self.place(panel, (10, 10), (30, 10))
        self.set_scale(panel, 5)
        before = measured(panel)
        self.click(panel.btn_reciprocal)
        self.assertEqual(panel.lbl_message.text(), "The scale set is real. Remove it to set another kind.")
        self.assertEqual((measured(panel), self.blue()), (before, ["Real"]))
        self.click(panel.btn_remove_scale)
        self.assertEqual((panel.lbl_message.text(), panel.lbl_scale.text()), ("", "none set"))
        self.assertEqual(measured(panel), {"Pixels": ["20", "20", "0"]})
        self.click(panel.btn_reciprocal)
        self.assertEqual(self.blue(), ["Reciprocal"])
        self.set_scale(panel, 5)
        self.click(panel.btn_real)
        self.assertEqual(panel.lbl_message.text(), "The scale set is reciprocal. Remove it to set another kind.")
        self.assertEqual(self.blue(), ["Reciprocal"])

    def test_the_chosen_kind_is_filled_blue(self) -> None:
        self.addCleanup(apply_appearance, "system", app=self.app)
        for appearance in ("light", "dark"):
            apply_appearance(appearance, app=self.app)
            for button, other in ((self.panel.btn_real, self.panel.btn_reciprocal), (self.panel.btn_reciprocal, self.panel.btn_real)):
                self.click(button)
                self.app.processEvents()
                colors = []
                for one in (button, other):
                    picture = one.grab().toImage()
                    colors.append(picture.pixelColor(picture.width() // 2, 4))  # above its text
                accent = {QColor(tokens().accent).name(), QColor(tokens().accent_hover).name()}
                self.assertIn(colors[0].name(), accent)
                self.assertNotIn(colors[1].name(), accent)

    def test_two_pi_is_for_one_over_the_distance_only(self) -> None:
        panel = self.panel
        self.place(panel, (10, 10), (30, 10))
        self.assertFalse(panel.chk_two_pi.isEnabled())
        self.click(panel.btn_reciprocal)
        self.click(panel.chk_two_pi)
        self.assertAlmostEqual(self.numbers(panel)["2π/distance (px⁻¹)"][0], 2 * math.pi / 20, places=12)
        self.set_scale(panel, 3)
        self.assertFalse(panel.chk_two_pi.isEnabled() or panel.chk_two_pi.isChecked())
        self.assertEqual(measured(panel)["Scaled (Rec)"][0], "3")
        self.click(panel.btn_remove_scale)
        self.assertTrue(panel.chk_two_pi.isEnabled() and panel.chk_two_pi.isChecked())

    def test_what_is_no_scale(self) -> None:
        panel = self.panel
        self.place(panel, (10, 10), (30, 10))
        for text in ("", "0", "-3", "abc", "inf"):
            self.set_scale(panel, text)
            self.assertEqual(panel.lbl_message.text(), "Type a number greater than 0.", text)
        self.place(panel, (10, 10), (10, 10))
        self.set_scale(panel, 4)
        self.assertEqual(panel.lbl_message.text(), "Place the cursors apart first.")
        self.assertEqual(self.display.measurement_scale_kind(), "")
        self.type(panel.edit_scale, "5")  # the message goes, and Return sets it
        self.assertEqual(panel.lbl_message.text(), "Place the cursors apart first.")
        self.place(panel, (10, 10), (14, 13))
        self.type(panel.edit_scale, "1")
        self.assertEqual(panel.lbl_scale.text(), "5 pixels = 1")

    def test_show_scale_draws_where_it_was_set(self) -> None:
        panel, line = self.panel, self.display.scale_line
        self.assertFalse(panel.btn_show_scale.isEnabled())
        self.place(panel, (10, 10), (30, 10))
        self.click(panel.btn_reciprocal)
        self.set_scale(panel, 2.72)
        self.assertTrue(panel.btn_show_scale.isChecked() and line.line.isVisible())
        self.assertEqual(line.label.toPlainText(), "Rec 2.72")
        self.place(panel, (10, 10), (20, 25))  # the cursors go, the scale stays
        x, y = line.line.getData()
        np.testing.assert_allclose(x, [10, 30], atol=1e-9)
        self.assertTrue(np.ptp(y) < 1e-9 and 10 < abs(y[0]) < 15)
        self.click(panel.btn_mark_distance)
        with patch("pyathina.measurement_panel.QMessageBox.question", return_value=MagicMock()):
            self.click(panel.btn_clear)  # of the marks, and not confirmed
        self.click(panel.btn_undo)
        self.assertTrue(line.line.isVisible())
        self.click(panel.btn_show_scale)
        self.assertFalse(line.line.isVisible() or line.label.isVisible())
        self.assertEqual(panel.lbl_kind.text(), "Rec")
        self.click(panel.btn_show_scale)
        self.assertTrue(line.line.isVisible())
        panel.close()
        self.assertFalse(line.line.isVisible())
        QTest.mouseClick(self.window.processing.btn_measure_distance, LEFT)
        self.assertTrue(line.line.isVisible())  # the scale is the window's until it is removed
        self.click(panel.btn_remove_scale)
        self.assertFalse(line.line.isVisible())

    def test_a_cursor_dragged_on_the_image(self) -> None:
        display, panel = self.display, self.panel
        viewer = display.viewer
        limit = pg.getConfigOption("mouseRateLimit")
        self.addCleanup(pg.setConfigOption, "mouseRateLimit", limit)
        pg.setConfigOption("mouseRateLimit", 0)
        self.place(panel, (10, 10), (30, 10))
        self.set_scale(panel, 40)
        self.type(panel.edits[1][0], "12", enter=False)  # typed, and left without Return
        self.app.processEvents()

        def at(x, y):
            return viewer.mapFromScene(viewer.plot.vb.mapViewToScene(QPointF(x, y)))

        viewport, start, end = viewer.viewport(), at(30, 10), at(40, 25)
        QTest.mouseMove(viewport, start)
        QTest.mousePress(viewport, LEFT, pos=start)
        for step in range(1, 6):
            QTest.mouseMove(viewport, start + (end - start) * step / 5, delay=10)
        QTest.mouseRelease(viewport, LEFT, pos=end)
        self.app.processEvents()
        (x, y) = display.measurement_points()[1]
        np.testing.assert_allclose((x, y), (40, 25), atol=0.5)
        self.assertEqual([float(edit.text()) for edit in panel.edits[1]], [float(f"{x:.7g}"), float(f"{y:.7g}")])
        distance = math.hypot(x - 10, y - 10)
        self.assertAlmostEqual(self.numbers(panel)["Pixels"][0], distance)
        self.assertAlmostEqual(self.numbers(panel)["Scaled (Real)"][0], 2 * distance)

    def test_a_place_typed_is_taken_before_a_button_acts(self) -> None:
        # On the Mac a click on a button leaves the field its focus.
        panel = self.panel
        self.place(panel, (10, 10), (13, 14))
        self.type(panel.edits[1][0], "22", enter=False)
        self.type(panel.edits[1][1], "26", enter=False)
        self.click(panel.btn_mark_distance)
        self.assertEqual(self.display.measurement_marks()[0]["label"], "D = 20 px")
        self.type(panel.edits[0][0], "ten", enter=False)
        self.click(panel.btn_mark_distance)
        self.assertEqual(panel.lbl_message.text(), "Type a number for the place of a cursor.")
        self.assertEqual((len(self.display.measurement_marks()), panel.edits[0][0].text()), (1, "ten"))
        # Nor does a button that stays down show what is not so.
        self.click(panel.btn_angle)
        self.assertTrue(panel.btn_distance.isChecked() and not panel.btn_angle.isChecked())
        self.assertEqual(self.display.measurement_mode(), "distance")
        self.assertEqual(panel.lbl_message.text(), "Type a number for the place of a cursor.")
        self.type(panel.edits[0][0], "10", enter=False)
        self.click(panel.btn_mark_distance)
        self.assertEqual(panel.lbl_message.text(), "")
        self.assertEqual([mark["label"] for mark in self.display.measurement_marks()], ["D = 20 px"] * 2)

    def test_typing_one_coordinate_keeps_the_digits_of_the_other(self) -> None:
        third = 10.0 + 1.0 / 3.0
        self.display.viewer.move_measurement_point(0, third, third)
        self.type(self.panel.edits[0][0], "4")
        self.assertEqual(self.display.measurement_points()[0], (4.0, third))

    def test_the_values_under_the_cursors(self) -> None:
        panel = self.panel
        self.place(panel, (10.4, 9.6), (13, 14))
        self.assertEqual([label.text() for label in panel.lbl_pixels[:2]], ["value 1010", "value 1413"])
        self.assertEqual(panel.lbl_difference.text(), "403")
        self.display.set_frame(1)
        self.assertEqual(panel.lbl_difference.text(), "-403")
        self.place(panel, (100, 10))  # beside the image
        self.assertEqual((panel.lbl_pixels[0].text(), panel.lbl_difference.text()), ("value –", "–"))

    def test_a_pixel_that_is_infinite(self) -> None:
        image = np.zeros((1, 41, 61))
        image[0, 10, 10] = np.inf
        _display, panel = self.shown(ImageStack(image, name="inf"))
        self.place(panel, (10, 10), (20, 10))
        self.assertEqual([label.text() for label in panel.lbl_pixels[:2]], ["value inf", "value 0"])

    def test_what_was_typed_wrong_is_forgotten_with_the_panel(self) -> None:
        self.type(self.panel.edits[0][0], "abc")
        self.assertIn("Type a number", self.panel.lbl_message.text())
        self.panel.close()
        QTest.mouseClick(self.window.processing.btn_measure_distance, LEFT)
        self.assertEqual(self.panel.lbl_message.text(), "")

    def test_the_angle_and_its_mark(self) -> None:
        panel = self.panel
        self.assertFalse(panel.btn_mark_angle.isEnabled())
        self.assertFalse(panel.edits[2][0].isVisible())
        self.click(panel.btn_angle)
        self.place(panel, (20, 10), (10, 20), (10, 10))
        self.assertEqual(panel.lbl_angle.text(), "90°")
        self.click(panel.btn_mark_angle)
        self.place(panel, (20, 20))
        self.assertEqual(panel.lbl_angle.text(), "45°")
        self.click(panel.btn_mark_distance)
        self.assertEqual(panel.lbl_marks.text(), "On the image: 90°, D = 10 px")
        self.click(panel.btn_undo)
        self.assertEqual(panel.lbl_marks.text(), "On the image: 90°")
        self.click(panel.btn_distance)
        self.assertEqual((panel.lbl_angle.text(), panel.edits[2][0].isVisible()), ("", False))

    def test_copied_with_all_digits(self) -> None:
        panel = self.panel
        self.place(panel, (10, 10), (11, 11))
        self.set_scale(panel, 1)
        clipboard = MagicMock()
        with patch.object(QApplication, "clipboard", return_value=clipboard):
            panel.copy_all()
        lines = [line.split("\t") for line in clipboard.setText.call_args.args[0].splitlines()]
        self.assertEqual(lines[1], ["Cursor 1", "10.0", "10.0", "1010"])
        self.assertEqual(lines[3], ["", "Pixels", "Scaled (Real)"])
        self.assertEqual(float(lines[4][1]), math.sqrt(2.0))
        self.assertEqual(panel.cells[0][0].text(), "1.414214")
        self.assertEqual([line[0] for line in lines[4:]], ["Distance", "Δx", "Δy", "Δ value"])

    def test_the_panel_does_not_grow_with_what_it_shows(self) -> None:
        panel = self.panel
        width, least = panel.width(), panel.minimumSizeHint().width()
        self.place(panel, (1 / 3, 1 / 7), (-1.2345678e-9, 9.87654321e12))
        self.set_scale(panel, 1.23456789e-7)
        self.click(panel.btn_reciprocal)
        for _ in range(12):
            self.click(panel.btn_mark_distance)
        self.display.setWindowTitle("a long name " * 20)
        self.app.processEvents()
        self.assertEqual((panel.width(), panel.minimumSizeHint().width()), (width, least))

    def test_escape_ends_it(self) -> None:
        QTest.keyClick(self.panel, Qt.Key.Key_Escape)
        self.assertFalse(self.panel.isVisible())
        self.assertFalse(self.display.measuring())


class KeptTests(PanelCase):
    def test_marks_in_an_experiment_keep_their_numbers(self) -> None:
        display, panel = self.shown(with_axes(np.zeros((1, 40, 60)), np.arange(60) * 0.5, np.arange(40) * 0.5, "µm", "µm"))
        self.place(panel, (5, 5), (15, 5))
        self.click(panel.btn_mark_distance)
        self.click(panel.btn_reciprocal)
        self.click(panel.btn_mark_distance)
        self.set_scale(panel, 2.72)
        self.place(panel, (5, 5), (25, 5))
        self.click(panel.btn_mark_distance)
        # As an older athina kept them: a scale (10 µm set to 4) read as 1/(d·4/10),
        # and 2π beside it. They stay what they were.
        item = self.window.experiment.get(display.item_id)
        old = [
            {"id": "old", "type": "distance", "points": [[5, 5], [25, 5]], "space": "reciprocal", "scale_factor": 0.4, "layer": 0},
            {"id": "old2", "type": "distance", "points": [[5, 5], [25, 5]], "space": "reciprocal", "scale_factor": 0.4,
             "calibrated": True, "inverse_two_pi": True, "layer": 0},
        ]
        attrs = item.stack.data_array.attrs
        attrs[MEASUREMENT_METADATA_KEY] = [*attrs[MEASUREMENT_METADATA_KEY], *old]
        display.load_drawing()
        labels = ["D = 10 µm", "R = 0.1 µm⁻¹", "R = 1.36", "R = 0.125", "R = 0.7853982"]
        self.assertEqual([mark["label"] for mark in display.measurement_marks()], labels)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "kept.nxs"
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertTrue(self.window.open_experiment_file(path, confirm_unsaved=False))
            item = next(item for item in self.window.experiment.items() if item.name == "scan_014")
            self.window.display_experiment_item(item.item_id)
            display = self.window.stack_display_windows[item.item_id]
            self.assertEqual([mark["label"] for mark in display.measurement_marks()], labels)

    def test_a_scale_on_an_image_that_gets_other_axes(self) -> None:
        for reciprocal in (False, True):
            with self.subTest(reciprocal=reciprocal):
                display, panel = self.shown(ImageStack(np.zeros((1, 41, 61)), name=f"scan_{reciprocal}"))
                self.place(panel, (10, 10), (30, 10))
                if reciprocal:
                    self.click(panel.btn_reciprocal)
                self.set_scale(panel, 2.72)
                set_scaling(self.window, self.window.experiment.get(display.item_id), (0.0, 30.0), (0.0, 20.0))
                # The same pixels, the same value.
                head = "Scaled (Rec)" if reciprocal else "Scaled (Real)"
                self.assertEqual(measured(panel), {"Pixels": ["20", "20", "0"], "Axes (µm)": ["10", "10", "0"], head: ["2.72", "2.72", "–" if reciprocal else "0"]})
                self.assertEqual(panel.lbl_scale.text(), "20 pixels = 10 µm = 2.72")
                np.testing.assert_allclose(display.scale_line.line.getData()[0], [5, 15], atol=1e-9)

    def test_the_cursors_moved_on_before_the_image_gets_other_axes(self) -> None:
        wide = ((0.0, 120.0), (0.0, 40.0))  # x twice as far, y as before
        for name, now in (("along y", ((5, 5), (5, 20))), ("slanted", ((5, 5), (15, 20))), ("one place", ((5, 5), (5, 5)))):
            with self.subTest(name):
                display, panel = self.shown(ImageStack(np.zeros((1, 41, 61)), name=name))
                self.place(panel, (10, 10), (20, 10))
                self.set_scale(panel, 5)
                self.click(panel.btn_mark_distance)
                self.place(panel, *now)
                set_scaling(self.window, self.window.experiment.get(display.item_id), *wide)
                self.assertEqual(panel.lbl_scale.text(), "10 pixels = 20 µm = 5")
                self.assertEqual(display.measurement_marks()[0]["label"], "D = 5")
                self.place(panel, (20, 10), (40, 10))  # the pixels it was set on
                self.assertAlmostEqual(self.numbers(panel)["Scaled (Real)"][0], 5.0)

    def test_a_scale_that_no_longer_has_a_distance_is_removed(self) -> None:
        display, panel = self.shown(with_axes(np.zeros((1, 41, 61)), np.arange(61.0), np.arange(41.0), "µm", "µm"))
        self.place(panel, (10, 10), (20, 20))
        self.set_scale(panel, 5)
        item = self.window.experiment.get(display.item_id)
        give_scaling(self.window, item.item_id, (
            {"x": (0, 30), "y": (700, 720), "z": None}, {"x": "x", "y": "y", "z": "z"}, {"x": "deg", "y": "eV", "z": ""},
        ))
        self.assertEqual(panel.lbl_scale.text(), "none set")
        self.assertIn("scale is removed", display.findChild(QLabel, "window_message").text())


if __name__ == "__main__":
    unittest.main()
