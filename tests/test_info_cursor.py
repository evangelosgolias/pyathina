"""Cursor A (⌘I): Igor-style readout of an image or a graph."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QKeyEvent
from PyQt6.QtCore import QEvent, QPoint
from PyQt6.QtWidgets import QApplication, QMenu

from pyathina import graph_dialogs
from pyathina.info_cursor import (
    InfoBar,
    Quantity,
    info_cursor_for,
    info_lines,
    label_parts,
)
from pyathina.lineprofile import LineProfileWindow
from pyathina.lineslice import LineSliceWindow
from pyathina.models import ImageStack
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose


def command_i() -> QKeyEvent:
    return QKeyEvent(
        QEvent.Type.KeyPress, Qt.Key.Key_I, Qt.KeyboardModifier.ControlModifier, "i"
    )


class LabelTests(unittest.TestCase):
    def test_label_parts(self) -> None:
        self.assertEqual(label_parts("distance (nm)"), ("distance", "nm"))
        self.assertEqual(label_parts("Signal"), ("Signal", ""))
        self.assertEqual(
            label_parts("<b>Photon energy</b> (eV)"), ("Photon energy", "eV")
        )


class InfoLineTests(unittest.TestCase):
    def test_shorter_forms_leave_out_the_layer_the_index_then_the_names(self) -> None:
        lines = info_lines(
            "p 342, q 338",
            [Quantity("x", 8.27292, "nm"), Quantity("y", 8.17616, "nm")],
            Quantity("value", 8.043109e-12),
            ["layer 3 (706 eV)"],
        )
        self.assertEqual(
            lines,
            [
                "p 342, q 338  ·  x = 8.27292 nm  ·  y = 8.17616 nm"
                "  ·  value = 8.043109e-12  ·  layer 3 (706 eV)",
                "p 342, q 338  ·  x = 8.27292 nm  ·  y = 8.17616 nm"
                "  ·  value = 8.043109e-12",
                "x = 8.27292 nm  ·  y = 8.17616 nm  ·  value = 8.043109e-12",
                "8.27292, 8.17616 nm  ·  8.043109e-12",  # one unit for both
            ],
        )

    def test_graphs_and_other_units(self) -> None:
        self.assertEqual(
            info_lines("point 5", [Quantity("distance", 1.5, "nm"), Quantity("Signal", 0.25)]),
            [
                "point 5  ·  distance = 1.5 nm  ·  Signal = 0.25",
                "distance = 1.5 nm  ·  Signal = 0.25",
                "1.5 nm, 0.25",
            ],
        )
        lines = info_lines(
            "p 1, q 2",
            [Quantity("distance", 1.0, "µm"), Quantity("Photon energy", 704.0, "eV")],
            Quantity("value", 705.0),
        )
        self.assertEqual(lines[-1], "1 µm, 704 eV  ·  705")


class InfoBarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_a_longer_form_comes_back_only_with_room_to_spare(self) -> None:
        bar = InfoBar()
        bar.show()
        label = bar.lbl_values
        metrics = label.fontMetrics()
        long, short = "x = 1.234567 nm  ·  y = 7.654321 nm", "1.234567, 7.654321 nm"

        def set_width(pixels: int) -> None:
            label.setFixedWidth(pixels)
            self.app.processEvents()

        set_width(metrics.horizontalAdvance(long) + 2)
        bar.set_lines([long, short])
        self.assertEqual(bar.shown_text(), long)
        bar.set_lines([long + "8", short])  # a digit more: no room
        self.assertEqual(bar.shown_text(), short)
        self.assertEqual(bar.text(), long + "8")
        self.assertIn(long + "8", label.toolTip())
        # It would fit again, but only just: no jumping back and forth while
        # the cursor moves over numbers of other lengths.
        bar.set_lines([long, short])
        self.assertEqual(bar.shown_text(), short)
        set_width(metrics.horizontalAdvance(long) + 4)  # a new width chooses anew
        self.assertEqual(bar.shown_text(), long)
        set_width(metrics.horizontalAdvance(short) // 2)  # nothing fits: cut
        self.assertTrue(bar.shown_text().endswith("…"))
        bar.copy_line()
        self.assertEqual(QApplication.clipboard().text(), long)
        dispose(bar)


class ImageCursorTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        data = np.arange(3 * 40 * 50, dtype=float).reshape(3, 40, 50)
        stack = ImageStack(data, name="img").with_linear_axis_ranges(
            x_range=(0.0, 49.0), y_range=(0.0, 39.0),
            axis_units={"x": "nm", "y": "nm"},
        )
        self.item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(self.item_id)
        self.display = self.window.stack_display_windows[self.item_id]
        self.window._set_active_window(self.item_id)
        self.display.resize(700, 600)
        self.app.processEvents()

    def test_command_i_shows_the_cursor_in_the_middle_of_the_view(self) -> None:
        self.assertTrue(
            self.window._handle_command_shortcut(self.display, command_i())
        )
        cursor = info_cursor_for(self.display)
        self.assertTrue(cursor.is_shown())
        self.assertTrue(cursor.bar.isVisibleTo(self.display))
        values = cursor.values()
        self.assertEqual((values["column"], values["row"]), (24, 19))
        self.assertEqual(values["value"], 19 * 50 + 24)
        self.assertIn("p 24, q 19", cursor.bar.text())
        self.assertIn("x = 24 nm", cursor.bar.text())
        self.assertIn("layer 0", cursor.bar.text())
        self.window._handle_command_shortcut(self.display, command_i())
        self.assertFalse(cursor.is_shown())
        self.assertFalse(cursor.target.isVisible())

    def test_command_i_in_the_data_browser_shows_metadata(self) -> None:
        with patch.object(
            self.window.workspace, "data_tree_has_focus", return_value=True
        ), patch.object(self.window, "run_command") as run:
            self.assertTrue(
                self.window._handle_command_shortcut(self.window, command_i())
            )
        run.assert_called_once_with("browser_info")
        self.assertIsNone(getattr(self.display, "_info_cursor", None))

    def test_values_follow_the_pixel_the_layer_and_the_keys(self) -> None:
        self.window.toggle_info_cursor()
        cursor = info_cursor_for(self.display)
        cursor.move_to(10.2, 5.7)  # snaps to the pixel centre
        self.assertEqual(cursor.values()["x"], 10.0)
        self.assertEqual(cursor.values()["y"], 6.0)
        self.assertEqual(cursor.values()["value"], 6 * 50 + 10)
        # Y runs down the image: down on screen is the next row.
        cursor.step(right=1, down=1)
        self.assertEqual((cursor.column, cursor.row), (11, 7))
        self.display.set_frame(2)
        self.app.processEvents()
        self.assertEqual(cursor.values()["value"], 2 * 2000 + 7 * 50 + 11)
        self.assertIn("layer 2", cursor.bar.text())
        # Dragging the cursor snaps it to a pixel.
        cursor.target.setPos(30.4, 20.6)
        self.assertEqual((cursor.column, cursor.row), (30, 21))
        self.assertEqual(tuple(cursor.target.pos()), (30.0, 21.0))
        # ⌥ + arrows move it (←/→ alone keep stepping the layers).
        keys = {s.key().toString(): s for s in cursor.cursors.shortcuts}
        self.assertIn("Alt+Right", keys)
        self.assertNotIn("Right", keys)
        self.assertTrue(keys["Alt+Shift+Right"].isEnabled())
        keys["Alt+Shift+Right"].activated.emit()
        self.assertEqual(cursor.column, 40)
        cursor.cursors.strip.btn_close.click()
        self.assertFalse(cursor.is_shown())
        self.assertFalse(keys["Alt+Right"].isEnabled())

    def test_keys_follow_the_screen_where_coordinates_turn_back(self) -> None:
        data = np.arange(2 * 7 * 8, dtype=float).reshape(2, 7, 8)
        array = xr.DataArray(
            data, dims=("z", "y", "x"),
            coords={
                "z": [0.0, 1.0],
                "y": [0.0, 1.0, 2.0, 1.5, 4.0, 5.0, 6.0],  # one step back
                "x": [7.0, 6.0, 5.0, 4.0, 4.5, 2.0, 1.0, 0.0],
            },
        )
        item_id = self.window.add_stack_to_experiment(
            ImageStack(data, name="uneven", data_array=array)
        )
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.resize(700, 600)
        self.app.processEvents()
        cursor = info_cursor_for(display)
        cursor.show()
        view_box = display.viewer.plot.vb
        for column, row in ((3, 2), (4, 3), (2, 2), (3, 3)):
            for right, down in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                cursor.column, cursor.row = column, row
                cursor.refresh()
                before = view_box.mapViewToScene(cursor.target.pos())
                cursor.step(right, down)
                after = view_box.mapViewToScene(cursor.target.pos())
                if right:
                    self.assertGreater((after.x() - before.x()) * right, 0.0)
                else:
                    self.assertGreater((after.y() - before.y()) * down, 0.0)
        cursor.hide()

    def test_the_line_never_widens_a_narrow_window(self) -> None:
        self.display.show()
        self.display.resize(300, 500)
        self.app.processEvents()
        width = self.display.width()
        self.window.toggle_info_cursor()
        self.app.processEvents()
        cursor = info_cursor_for(self.display)
        bar, label = cursor.bar, cursor.bar.lbl_values
        self.assertEqual(self.display.width(), width)
        self.assertIn("p 24, q 19", bar.text())  # the whole line
        self.assertIn("layer 0", bar.text())
        shown = bar.shown_text()
        self.assertNotEqual(shown, bar.text())
        self.assertIn(shown, label._lines)  # a shorter form, not cut
        self.assertIn("974", shown)  # the value stays
        self.assertLessEqual(
            label.fontMetrics().horizontalAdvance(shown), label.contentsRect().width()
        )
        self.assertIn(bar.text(), label.toolTip())
        bar.copy_line()
        self.assertEqual(QApplication.clipboard().text(), bar.text())
        cursor.step(right=1)  # moving keeps the window's width
        self.app.processEvents()
        self.assertEqual(self.display.width(), width)
        self.display.resize(1400, 500)  # room for all of it
        self.app.processEvents()
        # x and y stand in their fields, the rest beside them.
        self.assertEqual(bar.shown_text(), "975  ·  p 25, q 19  ·  layer 0")
        self.assertEqual([field.text() for field in bar.fields.values()], ["25", "19"])

    def test_edges_and_new_images(self) -> None:
        self.window.toggle_info_cursor()
        cursor = info_cursor_for(self.display)
        cursor.move_to(-100.0, -100.0)
        self.assertEqual((cursor.column, cursor.row), (0, 0))
        cursor.step(right=-5, down=-5)
        self.assertEqual((cursor.column, cursor.row), (0, 0))
        # The readout knows where the image is drawn.
        readout = self.display._info_cursor_readout()
        self.assertEqual(readout.rect, self.display.viewer._image_rect())

    def test_the_menu_of_the_line_goes_when_closed(self) -> None:
        self.window.toggle_info_cursor()
        line = info_cursor_for(self.display).bar.lbl_values
        with patch.object(QMenu, "exec", return_value=None):
            for _ in range(3):
                line._show_menu(QPoint(2, 2))
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
        self.assertEqual(line.findChildren(QMenu), [])


class GraphCursorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.window = LineProfileWindow()
        self.window.resize(900, 560)
        self.window.show()
        self.x = np.linspace(0.0, 7.0, 301)
        self.window.set_profile(
            self.x, np.sin(self.x), 0.0, "img", ((0, 0), (5, 5)), 1,
            x_label="distance (nm)", source_name="w2023",
        )
        self.app.processEvents()
        self.cursor = info_cursor_for(self.window)
        self.cursor.show()

    def tearDown(self) -> None:
        self.cursor.hide()
        dispose(self.window)

    def listed(self) -> list[str]:
        box = self.cursor.bar.cmb_trace
        return [box.itemText(index) for index in range(box.count())]

    def choose(self, entry: str) -> None:
        box = self.cursor.bar.cmb_trace
        box.activated.emit(box.findText(entry))

    def test_reads_a_point_of_the_profile(self) -> None:
        values = self.cursor.values()
        self.assertEqual(values["x"], self.x[values["point"]])
        self.assertAlmostEqual(values["y"], np.sin(values["x"]))
        text = self.cursor.bar.text()
        self.assertIn(f"point {values['point']}", text)
        self.assertIn("distance = ", text)
        self.assertIn(" nm", text)
        self.assertIn("Signal = ", text)
        self.assertFalse(self.cursor.hline.isVisible())  # graphs: one hair

    def test_reads_a_scaled_profile_as_its_axis_shows_it(self) -> None:
        # Scale: the line of 7 nm is 14 µm long.
        self.cursor.move_to(3.5)
        self.window.scale_to_line_length(14.0, "µm")
        self.app.processEvents()
        self.assertIn("calibrated distance = 7 µm", self.cursor.bar.text())
        self.assertAlmostEqual(self.cursor.values()["x"], 7.0)
        self.assertAlmostEqual(self.cursor.target.pos().x(), 3.5)  # in the view
        self.window.reset_scale()
        self.app.processEvents()
        self.assertIn("distance = 3.5 nm", self.cursor.bar.text())

    def test_drag_follows_the_mouse_along_x_and_keys_step_points(self) -> None:
        self.cursor.target.setPos(3.0, 0.9)  # far above the trace
        self.assertEqual(self.cursor.point, int(np.argmin(abs(self.x - 3.0))))
        point = self.cursor.point
        self.cursor.step(right=1)
        self.assertEqual(self.cursor.point, point + 1)
        keys = {s.key().toString(): s for s in self.cursor.cursors.shortcuts}
        keys["Shift+Left"].activated.emit()
        self.assertEqual(self.cursor.point, point - 9)

    def test_follows_new_data_and_picks_a_trace(self) -> None:
        self.cursor.move_to(2.0)
        point = self.cursor.point
        self.window.set_profile(
            self.x, 2.0 * np.sin(self.x), 0.0, "img", ((0, 0), (5, 5)), 1,
            x_label="distance (nm)", source_name="w2023",
        )
        self.app.processEvents()
        self.assertEqual(self.cursor.point, point)
        self.assertAlmostEqual(self.cursor.values()["y"], 2.0 * np.sin(self.x[point]))
        self.assertEqual(self.listed(), ["w2023", "", "Free"])
        self.window.add_dropped_profile("other-id", "other", self.x, np.cos(self.x))
        self.assertEqual([curve.name for curve in self.window._info_cursor_curves()], ["w2023", "other"])
        self.cursor.refresh()
        self.assertEqual(self.listed(), ["w2023", "other", "", "Free"])
        self.choose("other")
        self.assertEqual(self.cursor.point, point)  # the same x
        self.assertAlmostEqual(self.cursor.values()["y"], np.cos(self.x[point]))

    def test_a_trace_that_goes_takes_the_cursor_along(self) -> None:
        coarse = self.x[::3] + 0.01  # other points: other numbers
        self.window.add_dropped_profile("other-id", "other", coarse, np.cos(coarse))
        self.app.processEvents()
        self.choose("other")
        self.cursor.move_to(6.0)
        x = self.cursor.values()["x"]
        self.assertAlmostEqual(x, coarse[int(np.argmin(abs(coarse - 6.0)))])
        self.window.remove_dropped_profile(0)
        self.app.processEvents()
        self.assertFalse(self.cursor.is_shown())
        self.assertTrue(self.cursor.cursors.strip.isVisible())
        self.cursor.show()
        self.assertEqual(self.cursor.bar.cmb_trace.currentText(), "w2023")

    def test_short_profiles_and_hidden_appended_ones(self) -> None:
        # A profile of two points (two layers) is read too; so is an
        # appended one of one point, until it is hidden.
        self.window.set_profile(
            np.array([0.0, 1.0]), np.array([3.0, 4.0]), 0.0, "img",
            ((0, 0), (1, 1)), 1, x_label="distance (nm)", source_name="w2023",
        )
        self.app.processEvents()
        self.cursor.move_to(1.0)
        self.assertEqual(self.cursor.values()["y"], 4.0)
        self.window.add_dropped_profile("one-id", "one", [0.5], [7.0])
        self.assertEqual([curve.name for curve in self.window._info_cursor_curves()], ["w2023", "one"])
        self.app.processEvents()  # the cursor reads the list again
        self.assertEqual(self.listed(), ["w2023", "one", "", "Free"])
        self.choose("one")
        self.assertEqual(self.cursor.values()["y"], 7.0)
        self.window._set_dropped_profile_visible(0, False)
        self.app.processEvents()
        # Hidden, it stays on its curve, without a mark, and is back with it.
        self.assertEqual((self.cursor.bar.text(), self.cursor.values()), ("Curve hidden", {}))
        self.assertFalse(self.cursor.target.isVisible())
        self.window._set_dropped_profile_visible(0, True)
        self.app.processEvents()
        self.assertEqual(self.cursor.values()["y"], 7.0)

    def test_log_axes(self) -> None:
        x = np.linspace(1.0, 8.0, 301)
        self.window.set_profile(
            x, np.exp(x), 0.0, "img", ((0, 0), (5, 5)), 1,
            x_label="distance (nm)", source_name="w2023",
        )
        self.window.plot_widget.getPlotItem().setLogMode(x=True, y=True)
        self.app.processEvents()
        self.cursor.move_to(3.0)
        point = self.cursor.point
        self.assertEqual(point, int(np.argmin(abs(x - 3.0))))
        self.assertAlmostEqual(self.cursor.values()["x"], x[point])  # the values
        target = self.cursor.target.pos()  # where the view has them
        self.assertAlmostEqual(target.x(), np.log10(x[point]))
        self.assertAlmostEqual(target.y(), np.log10(np.exp(x[point])))
        self.assertTrue(self.cursor.target.isVisible())
        # Dragged to log10(5) on screen: the point at x = 5.
        self.cursor.target.setPos(np.log10(5.0), 0.0)
        self.assertEqual(self.cursor.point, int(np.argmin(abs(x - 5.0))))

    def test_sits_on_the_curve_as_plot_options_draw_it(self) -> None:
        graph_dialogs.install()  # as the main window does
        ctrl, curve = self.window.plot_widget.getPlotItem().ctrl, self.window.curve
        y = np.sin(self.x)
        slope = np.diff(y) / np.diff(self.x)
        frequencies = np.fft.rfftfreq(self.x.size, self.x[1])
        for box, point, x, value, words in (
            (ctrl.derivativeCheck, 120, self.x[120] + self.x[1] / 2, slope[120],
             ("distance = 2.811667 nm", "d(Signal)/d(distance) = ")),
            (ctrl.subtractMeanCheck, 120, self.x[120], y[120] - y.mean(), ("distance = 2.8 nm", "Signal − mean = ")),
            (ctrl.fftCheck, 3, frequencies[3], None, ("Frequency = ", " 1/nm", "FFT magnitude of Signal = ")),
            (ctrl.phasemapCheck, 120, y[120:122].mean(), slope[120], ("Signal = ", "d(Signal)/d(distance) = ")),
        ):
            with self.subTest(words=words):
                box.setChecked(True)
                self.app.processEvents()  # it follows by itself
                for word in words:
                    self.assertIn(word.split(' = ')[0], self.cursor.bar.text())
                drawn = np.column_stack(curve.getData())
                self.cursor.target.setPos(*drawn[point])
                self.assertEqual(self.cursor.point, point)
                np.testing.assert_allclose(tuple(self.cursor.target.pos()), drawn[point])
                values = self.cursor.values()
                self.assertAlmostEqual(values["x"], x)
                self.assertAlmostEqual(values["y"], drawn[point][1] if value is None else value)
                for word in words:
                    self.assertIn(word, self.cursor.bar.text())
                box.setChecked(False)
        self.cursor.move_to(2.8)
        self.assertAlmostEqual(self.cursor.values()["y"], np.sin(2.8))
        # Without a unit along x the slope has none.
        self.window.set_profile(self.x, y, 0.0, "img", ((0, 0), (5, 5)), 1, x_label="z", source_name="w2023")
        ctrl.derivativeCheck.setChecked(True)
        self.app.processEvents()
        self.assertRegex(self.cursor.bar.text(), r"d\(Signal\)/d\(z\) = [-0-9.e]+$")
        # Without them the names are the axis's, whatever brackets they have.
        ctrl.derivativeCheck.setChecked(False)
        axis = self.window.plot_widget.getAxis("bottom")
        for title, unit, words in (("Angle (deg (sample))", None, "Angle (deg (sample)) = "), ("", "eV", "x = ")):
            axis.setLabel(title, units=unit)
            self.cursor.refresh()
            self.assertIn(words, self.cursor.bar.text())

    def test_follows_a_profile_that_starts_empty(self) -> None:
        window = LineProfileWindow()
        window.resize(900, 560)
        window.show()
        self.app.processEvents()
        cursor = info_cursor_for(window)
        cursor.show()
        self.assertNotIn("point", cursor.bar.text())
        window.set_profile(
            self.x, np.cos(self.x), 0.0, "img", ((0, 0), (5, 5)), 1,
            x_label="distance (nm)", source_name="w2024",
        )
        self.app.processEvents()
        self.assertIn("point", cursor.bar.text())
        self.assertAlmostEqual(
            cursor.values()["y"], np.cos(self.x[cursor.values()["point"]])
        )
        # It starts in the middle of the view, as on a profile with data.
        (x0, x1), _ = window.plot_widget.getViewBox().viewRange()
        self.assertAlmostEqual(cursor.values()["x"], 0.5 * (x0 + x1), delta=0.05)
        cursor.hide()
        dispose(window)

    def test_long_trace_names_do_not_widen_the_window(self) -> None:
        self.window.resize(420, 560)
        self.app.processEvents()
        width = self.window.width()
        name = "a very long trace name " * 12
        self.window.add_dropped_profile("long-id", name, self.x, np.cos(self.x))
        self.cursor.refresh()
        self.choose(name)
        self.app.processEvents()
        combo = self.cursor.bar.cmb_trace
        self.assertTrue(combo.isVisibleTo(self.window))
        self.assertEqual(combo.currentText(), name)
        self.assertIn(name, combo.toolTip())
        self.assertEqual(self.window.width(), width)


class PlaneProfileCursorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_reads_the_slice(self) -> None:
        window = LineSliceWindow()
        window.resize(900, 600)
        window.show()
        distance = np.linspace(0.0, 4.0, 41)
        energy = np.linspace(700.0, 710.0, 11)
        image = np.add.outer(energy, distance)
        window.set_slice(
            distance, energy, image, "img", ((0, 0), (4, 0)), 1,
            x_label="distance (µm)", y_label="Photon energy (eV)",
        )
        self.app.processEvents()
        cursor = info_cursor_for(window)
        cursor.show()
        cursor.move_to(1.0, 704.0)
        values = cursor.values()
        self.assertEqual(values["x"], 1.0)
        self.assertEqual(values["y"], 704.0)
        self.assertEqual(values["value"], 705.0)
        self.assertIn("Photon energy = 704 eV", cursor.bar.text())
        cursor.hide()
        dispose(window)

    def test_uneven_energies_put_the_cursor_on_the_drawn_row(self) -> None:
        # Each row is drawn around its energy: 705 eV from 703.5 to 707.5 eV.
        window = LineSliceWindow()
        window.resize(900, 600)
        window.show()
        distance = np.linspace(0.0, 4.0, 41)
        energy = np.array([700.0, 701.0, 702.0, 705.0, 710.0])
        image = np.add.outer(energy, distance)
        window.set_slice(
            distance, energy, image, "img", ((0, 0), (4, 0)), 1,
            x_label="distance (µm)", y_label="Photon energy (eV)",
        )
        self.app.processEvents()
        cursor = info_cursor_for(window)
        cursor.show()
        cursor.move_to(1.0, 705.0)
        self.assertEqual(cursor.row, 3)
        self.assertEqual(cursor.values()["y"], 705.0)
        self.assertAlmostEqual(cursor.target.pos().y(), 705.0)
        self.assertAlmostEqual(cursor.hline.value(), 705.0)
        cursor.target.setPos(1.0, 707.0)
        self.assertEqual(cursor.row, 3)
        self.assertEqual(cursor.values()["value"], 706.0)
        cursor.target.setPos(1.0, 708.0)
        self.assertEqual(cursor.values()["y"], 710.0)
        cursor.step(down=1)  # energies rise upwards
        self.assertEqual(cursor.values()["y"], 705.0)
        cursor.hide()
        dispose(window)

    def test_falling_energies_fill_the_view(self) -> None:
        window = LineSliceWindow()
        window.resize(900, 600)
        window.show()
        distance = np.linspace(0.0, 4.0, 41)
        energy = np.linspace(710.0, 700.0, 11)  # a scan downwards
        image = np.add.outer(energy, distance)
        window.set_slice(
            distance, energy, image, "img", ((0, 0), (4, 0)), 1,
            x_label="distance (µm)", y_label="Photon energy (eV)",
        )
        window.autorange()
        self.app.processEvents()
        (x0, x1), (y0, y1) = window.plot.vb.viewRange()
        self.assertAlmostEqual(x0, -0.05)
        self.assertAlmostEqual(x1, 4.05)
        self.assertAlmostEqual(y0, 699.5)
        self.assertAlmostEqual(y1, 710.5)
        dispose(window)


if __name__ == "__main__":
    unittest.main()
