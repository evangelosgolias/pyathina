"""Cursor A (⌘I): Igor-style readout of an image or a graph."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QKeyEvent
from PyQt6.QtCore import QEvent
from PyQt6.QtWidgets import QApplication

from pyathina.app import MainWindow
from pyathina.info_cursor import info_cursor_for, label_parts
from pyathina.lineprofile import LineProfileWindow
from pyathina.lineslice import LineSliceWindow
from pyathina.models import ImageStack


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


class ImageCursorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.window = MainWindow()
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

    def tearDown(self) -> None:
        self.window._suppress_close_save_prompt = True
        self.window.close()
        self.window.deleteLater()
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
        keys = {s.key().toString(): s for s in cursor._shortcuts}
        self.assertIn("Alt+Right", keys)
        self.assertNotIn("Right", keys)
        self.assertTrue(keys["Alt+Shift+Right"].isEnabled())
        keys["Alt+Shift+Right"].activated.emit()
        self.assertEqual(cursor.column, 40)
        cursor.bar.btn_close.click()
        self.assertFalse(cursor.is_shown())
        self.assertFalse(keys["Alt+Right"].isEnabled())

    def test_edges_and_new_images(self) -> None:
        self.window.toggle_info_cursor()
        cursor = info_cursor_for(self.display)
        cursor.move_to(-100.0, -100.0)
        self.assertEqual((cursor.column, cursor.row), (0, 0))
        cursor.step(right=-5, down=-5)
        self.assertEqual((cursor.column, cursor.row), (0, 0))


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
        self.window.close()
        self.window.deleteLater()
        self.app.processEvents()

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

    def test_drag_follows_the_mouse_along_x_and_keys_step_points(self) -> None:
        self.cursor.target.setPos(3.0, 0.9)  # far above the trace
        self.assertEqual(self.cursor.point, int(np.argmin(abs(self.x - 3.0))))
        point = self.cursor.point
        self.cursor.step(right=1)
        self.assertEqual(self.cursor.point, point + 1)
        keys = {s.key().toString(): s for s in self.cursor._shortcuts}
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
        self.assertFalse(self.cursor.bar.cmb_trace.isVisibleTo(self.window))
        self.window.add_dropped_profile("other-id", "other", self.x, np.cos(self.x))
        traces = self.window._info_cursor_traces()
        self.assertEqual([name for name, _item in traces], ["w2023", "other"])
        self.cursor.refresh()
        self.assertTrue(self.cursor.bar.cmb_trace.isVisibleTo(self.window))
        self.cursor.bar.trace_chosen.emit(1)
        self.assertEqual(self.cursor.point, point)  # the same x
        self.assertAlmostEqual(self.cursor.values()["y"], np.cos(self.x[point]))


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
        window.close()
        window.deleteLater()
        self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
