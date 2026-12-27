"""Analysis > Magnetism > Magnetization Map…: the window (pyathina.magnetization_window)
with the mouse and the keys, on XMCD images whose magnetization is known, and
its part of the main window (pyathina.app_magnetization)."""

from __future__ import annotations

import os
import threading
import time
import unittest
from functools import lru_cache
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QLineEdit, QMessageBox

from pyathina import magnetization_map as mm, magnetization_window as mw
from pyathina.direction_maps import directions_on_image
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY
from tests.magnetic_sample import apart, film, quarters, stack_of, xmcd_images
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose
from tests.test_magnetization_map import OLD_RECORD

FIVE = (0.0, 72.0, 144.0, 216.0, 288.0)
SIZE = 96


@lru_cache(maxsize=None)
def images() -> np.ndarray:
    return xmcd_images(FIVE, film(quarters(), out=0.2))


def wait_for(condition, seconds: float = 60.0) -> bool:
    end = time.monotonic() + seconds
    while not condition() and time.monotonic() < end:
        QTest.qWait(10)
    return bool(condition())


def ready(window: mw.MagnetizationWindow) -> bool:
    """Whether what is shown is what the settings ask for."""
    return window.calculator.thread_at_work is None and (window._is_ready() or bool(window._refusal))


def click_save(box: QMessageBox) -> None:
    next(button for button in box.buttons() if "Save" in button.text()).click()


class WindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def open(self, settings=None, values=None, *, wait: bool = True, axes=None, **more) -> mw.MagnetizationWindow:
        self.now = stack_of(images() if values is None else values, **(axes or {}))  # the dataset in the experiment
        self.saved, self.lines = [], []
        context = mw.MagnetizationContext(
            source=lambda: self.now, name=lambda: "Co_xmcd", save=lambda result: self.saved.append(result) or "Saved.",
            to_console=self.lines.append,
        )
        window = mw.MagnetizationWindow(self.now.copy(deep=True), settings or mm.Settings(FIVE), context, **more)
        self.addCleanup(dispose, window)
        window.show()
        self.app.processEvents()
        if wait:
            self.settle(window)
        return window

    def settle(self, window) -> None:
        self.assertTrue(wait_for(lambda: ready(window)), "the map did not come")
        self.app.processEvents()

    def click(self, window, row: int, column: int, *, box: bool = False, double: bool = False) -> None:
        rect = window.table.visualItemRect(window.table.item(row, column))
        at = QPoint(rect.left() + 11, rect.center().y()) if box else rect.center()
        QTest.mouseClick(window.table.viewport(), Qt.MouseButton.LeftButton, pos=at)
        if double:
            QTest.mouseDClick(window.table.viewport(), Qt.MouseButton.LeftButton, pos=at)
        self.app.processEvents()

    def type_direction(self, window, row: int, text: str) -> None:
        self.click(window, row, mw.LIGHT, double=True)
        field = window.table.findChild(QLineEdit)
        field.setText(text)
        QTest.keyClick(field, Qt.Key.Key_Return)
        self.app.processEvents()

    def column(self, window, column: int) -> list[str]:
        return [window.table.item(row, column).text() for row in range(window.table.rowCount())]

    def test_it_starts_by_itself_and_shows_what_was_calculated(self) -> None:
        # It is held until the empty window was seen: these small images can be done before.
        go_on, noise_of = threading.Event(), mw.noise_of
        self.addCleanup(go_on.set)
        with patch.object(mw, "noise_of", lambda layer: go_on.wait(60) and noise_of(layer)):
            window = self.open(wait=False)
            self.assertFalse(window.btn_save.isEnabled())
            self.assertEqual(self.column(window, mw.CONTRAST), ["…"] * 5)
            go_on.set()
            self.settle(window)
        wanted = mm.magnetization_map(self.now, mm.Settings(FIVE))
        self.assertEqual(window.windowTitle(), "Magnetization Map: Co_xmcd")
        self.assertEqual([box.answer for box in window.answers], list(wanted.answers))
        np.testing.assert_array_equal(window._result.angle, wanted.angle)
        self.assertEqual(self.column(window, mw.LIGHT), ["0", "72", "144", "216", "288"])
        self.assertEqual(self.column(window, mw.CONTRAST), [f"{one:.2f}" for one in wanted.contrast])
        self.assertTrue(window.btn_save.isEnabled())
        self.assertEqual(window.lbl_said.text(), mm.AS_GIVEN)

    def test_the_pictures_are_what_is_saved(self) -> None:
        down = 0.01 * np.arange(SIZE)[::-1]
        for axes in ({}, {"x": down, "y": down}):
            window = self.open(axes=axes)
            maps = mm.saved_maps(window._result, window.xmcd, {})
            for shown, key in ((mw.DIRECTION, "angle"), (mw.IN_PLANE, "inplane"), (mw.OUT, "out")):
                window.cmb_show.setCurrentText(shown)
                np.testing.assert_array_equal(window.viewer.current_image, maps[key].data[0])
                np.testing.assert_array_equal(window.viewer.x_coords, maps[key].x_coords)
            self.assertIn("A constant added to all XMCD images looks the same", window.lbl_hint.text())
            window.cmb_show.setCurrentText(mw.DIRECTION)
            (wheel,) = window.viewer.drawing_layer.records()
            self.assertEqual((wheel["first"], wheel["last"], wheel.get("rotation", 0.0)), (-180.0, 180.0, 0.0))

    def test_the_arrow_is_the_light_on_the_layer_shown(self) -> None:
        for axes in ({}, {"x": 0.01 * np.arange(SIZE)[::-1], "y": 0.01 * np.arange(SIZE)[::-1]}):
            window = self.open(axes=axes)
            for row, direction in enumerate(FIVE):
                window.step(1 if row else 0)
                self.assertEqual(window.layer, row)
                np.testing.assert_array_equal(window.viewer.current_image, images()[row])
                (x0, x1), (y0, y1) = window.arrow.line.getData()
                scene = window.viewer.plot.vb.mapViewToScene
                tail, tip = (scene(mw.pg.Point(x, y)) for x, y in ((x0, y0), (x1, y1)))  # as it is painted: y goes down
                painted = np.degrees(np.arctan2(tail.y() - tip.y(), tip.x() - tail.x()))
                self.assertLess(abs(apart(painted, direction)), 0.5)
            self.assertTrue(window.arrow.line.isVisible())
            window.cmb_show.setCurrentText(mw.IN_PLANE)
            self.assertFalse(window.arrow.line.isVisible())

    def test_the_keys_step_through_the_layers(self) -> None:
        window = self.open()
        QTest.keyClick(window.viewer, Qt.Key.Key_Down)
        QTest.keyClick(window.viewer, Qt.Key.Key_Down)
        QTest.keyClick(window.viewer, Qt.Key.Key_Up)
        self.assertEqual(window.lbl_shown.text(), "layer 2 of 5")

    def test_first_direction_and_step(self) -> None:
        window = self.open()
        self.assertEqual((window.spin_first.value(), window.spin_step.value()), (0.0, 72.0))
        self.assertFalse(window.chk_list.isChecked())
        self.assertFalse(window.edit_list.isEnabled())
        window.spin_first.setValue(30.0)
        window.spin_step.setValue(-72.0)
        self.assertEqual(window.settings().directions, (30.0, -42.0, -114.0, -186.0, -258.0))
        self.assertEqual(self.column(window, mw.LIGHT), ["30", "−42", "−114", "−186", "−258"])
        self.assertEqual(window.edit_list.text(), "30, -42, -114, -186, -258")
        self.settle(window)
        self.assertEqual(window._result.settings.directions[1], -42.0)

    def test_a_list_of_directions(self) -> None:
        window = self.open(mm.Settings((0.0, 72.0, 144.0, 216.0, 290.0)))
        self.assertTrue(window.chk_list.isChecked())  # as they are not evenly spaced
        window.edit_list.setText("0, 72, 144, 216")
        self.assertIn("5 needed, 4 given", window.lbl_said.text())
        self.assertFalse(window.btn_save.isEnabled() or window.btn_console.isEnabled())
        window.edit_list.setText("0 72 144 216 288.5")
        self.settle(window)
        self.assertEqual(window._result.settings.directions, (0.0, 72.0, 144.0, 216.0, 288.5))
        self.assertTrue(window.btn_save.isEnabled())
        window.chk_list.setChecked(False)  # back to first and step
        steps = window.spin_first.value() + window.spin_step.value() * np.arange(5)
        self.assertEqual(window.settings().directions, tuple(steps))

    def test_a_direction_typed_in_the_table(self) -> None:
        window = self.open()
        self.type_direction(window, 4, "−71.5")
        self.assertEqual(window.settings().directions, (0.0, 72.0, 144.0, 216.0, -71.5))
        self.assertTrue(window.chk_list.isChecked())
        self.assertEqual(window.edit_list.text(), "0, 72, 144, 216, -71.5")
        self.type_direction(window, 1, "nonsense")  # it stays what it was
        self.assertEqual(self.column(window, mw.LIGHT)[1], "72")
        self.type_direction(window, 1, "170")
        self.settle(window)
        self.assertEqual(window._result.odd, 1)
        self.assertTrue(window.table.item(1, mw.CONTRAST).font().bold())
        self.assertEqual(window.answers[1].answer.state, "orange")

    def test_without_directions_it_asks_for_them(self) -> None:
        window = self.open(mm.Settings((None,) * 5))
        self.assertTrue(window.lbl_said.text().startswith("Give the direction of the light in each layer"))
        self.assertFalse(window.btn_save.isEnabled())
        self.assertEqual(self.column(window, mw.LIGHT), [""] * 5)
        self.type_direction(window, 0, "0")
        self.settle(window)
        self.assertIn("layer 2, 3, 4, 5", window.lbl_said.text())
        window.chk_list.setChecked(False)
        window.spin_step.setValue(72.0)
        self.settle(window)
        self.assertTrue(window._result.good)

    def test_a_tick_leaves_a_layer_out(self) -> None:
        window = self.open()
        self.click(window, 2, mw.LAYER, box=True)
        self.settle(window)
        self.assertEqual(window._result.used, [0, 1, 3, 4])
        self.assertEqual(self.column(window, mw.CONTRAST)[2], "–")
        window.table.setCurrentCell(2, mw.LIGHT)
        self.assertEqual(window.lbl_shown.text(), "layer 3 of 5, not used")
        self.click(window, 1, mw.LAYER, box=True)
        self.click(window, 0, mw.LAYER, box=True)
        self.settle(window)
        self.assertTrue(window.lbl_said.text().startswith("Three different directions of the light at least"))
        self.assertFalse(window.btn_save.isEnabled())

    def test_the_light_and_the_limit(self) -> None:
        window = self.open()
        before = window._result
        window.radio_against.setChecked(True)
        window.spin_grazing.setValue(30.0)
        window.spin_worst.setValue(4.0)
        self.settle(window)
        result = window._result
        self.assertLess(np.nanmax(np.abs(apart(result.angle, before.angle + 180.0))), 0.01)
        flatter = np.cos(np.radians(16.0)) / np.cos(np.radians(30.0))
        np.testing.assert_allclose(result.in_plane, before.in_plane * flatter, rtol=1e-5)
        np.testing.assert_allclose(result.out, -before.out * np.sin(np.radians(16.0)) / 0.5, rtol=1e-4)
        self.assertLess(np.nanmax(result.angle_error[np.isfinite(result.angle)]), 4.0)

    def test_what_is_typed_counts_when_it_is_saved(self) -> None:
        window = self.open()
        window.spin_grazing.lineEdit().setText("25")  # neither Enter nor another field
        self.assertFalse(window.save_maps())  # the map of 25° is not there yet
        self.settle(window)
        self.assertTrue(window.save_maps())
        self.assertEqual(self.saved[0].settings.grazing, 25.0)
        window.btn_console.click()
        self.assertEqual(self.lines, [window.settings()])

    def test_saving_with_an_orange_answer_asks_once(self) -> None:
        values = images().copy()
        values[3] *= -1.0
        window = self.open(values=values)
        with patch.object(QMessageBox, "exec", lambda box: box.button(QMessageBox.StandardButton.Cancel).click()):
            self.assertFalse(window.save_maps())
        asked = []
        with patch.object(QMessageBox, "exec", lambda box: (asked.append(box.text()), click_save(box))):
            self.assertTrue(window.save_maps())
        self.assertIn("Does the wave fit? layer 4: contrast −", asked[0])
        self.assertEqual(len(self.saved), 1)

    def test_only_the_newest_settings_count(self) -> None:
        window = self.open(wait=False)
        for value in range(20, 40):
            window.spin_grazing.setValue(value)
        self.settle(window)
        self.assertEqual(window._result.settings.grazing, 39.0)

    def test_closing_ends_the_work(self) -> None:
        window = self.open(wait=False)
        thread, gone = window.calculator.thread_at_work, []
        window.closed.connect(gone.append)
        window.close()
        if thread is not None:
            thread.join(10.0)
            self.assertFalse(thread.is_alive())
        QTest.qWait(50)  # what it had told before it ended reaches nobody
        self.assertEqual(len(gone), 1)

    def test_an_error_nobody_expected_is_told(self) -> None:
        with patch.object(mw, "magnetization_map", side_effect=MemoryError()), \
                self.assertLogs("pyathina.magnetization_window", "ERROR"):
            window = self.open(wait=False)
            self.assertTrue(wait_for(lambda: window._refusal))
        self.assertEqual(window.lbl_said.text(), "The map could not be made: MemoryError")

    def test_no_text_makes_it_wider(self) -> None:
        window = self.open(remark="Of a dataset " + "with_a_long_name" * 9)
        for size in ((960, 700), (780, 620)):
            window.resize(*size)
            self.app.processEvents()
            for shown in range(window.cmb_show.count()):
                window.cmb_show.setCurrentIndex(shown)
                long = mm.Answer("?", mm.ORANGE, "a very long answer " * 9, ("and a note " * 30, "and more"))
                window.answers[0].say(long)
                self.app.processEvents()
                self.assertEqual((window.width(), window.height()), size)


class MainWindowTests(MainWindowTestCase):
    CLEAR_SETTINGS = ("magnetization_map",)

    def add(self, name="Co_xmcd", values=None, z=FIVE, unit="deg") -> str:
        values = images() if values is None else values
        return self.window.add_stack_to_experiment(stack_of(values, name, z=z, unit=unit))

    def open(self, *ids):
        """The menu's command; what a message box said is in ``self.said``."""
        self.said = []
        tell = lambda _parent, _title, text: self.said.append(text)
        with patch.object(self.window.workspace, "selected_item_ids", return_value=list(ids)), \
                patch.object(QMessageBox, "information", tell), patch.object(QMessageBox, "warning", tell):
            self.window.run_command("magnetization_map")
        return self.window.magnetization_windows[-1] if self.window.magnetization_windows else None

    def settled(self, window):
        self.assertTrue(wait_for(lambda: ready(window)))
        self.app.processEvents()
        return window

    def items(self) -> dict:
        return {item.name: item for item in self.window.experiment.items()}

    def test_from_the_menu_to_the_saved_maps_and_back(self) -> None:
        item_id = self.add()
        window = self.settled(self.open(item_id))
        self.assertEqual(window.settings(), mm.Settings(FIVE))  # from the z axis
        QTest.mouseClick(window.btn_save, Qt.MouseButton.LeftButton)
        items = self.items()
        names = [f"Co_xmcd_m_{key}" for key in ("angle", "inplane", "out", "angle_error")]
        self.assertEqual(list(items)[1:], names)
        (folder,) = {items[name].parent_id for name in names}
        self.assertEqual(self.window.experiment.folder_path(folder), "root/Co_xmcd_magnetization")
        angle = items["Co_xmcd_m_angle"].stack
        self.assertLess(abs(np.nanmean(apart(angle.data[0], quarters()))), 0.5)
        self.assertEqual(directions_on_image(angle), (True, 0.0))
        record = angle.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        source = record["sources"]["xmcd"]
        self.assertEqual((source["item_id"], source["name"]), (item_id, "Co_xmcd"))
        window.close()
        self.app.processEvents()
        self.assertEqual(self.window.magnetization_windows, [])
        # A saved map opens the window again, with its settings: the same map.
        window = self.open(item_id)
        window.spin_worst.setValue(6.0)
        self.type_in_table(window, 4, "289")
        self.settled(window)
        self.assertTrue(window.save_maps())
        given = window.settings()
        window.close()
        (second,) = [
            item for item in self.window.experiment.items()
            if item.name.startswith("Co_xmcd_m_out") and item.parent_id != folder
        ]
        again = self.settled(self.open(second.item_id))
        self.assertEqual(again.settings(), given)
        np.testing.assert_array_equal(again._result.out, second.stack.data[0])
        self.assertEqual(again.lbl_said.text(), mm.AS_GIVEN)

    def type_in_table(self, window, row: int, text: str) -> None:
        window.table.item(row, mw.LIGHT).setText(text)

    def test_the_light_is_remembered_with_the_maps_that_were_saved(self) -> None:
        item_id = self.add()
        for save in (False, True):
            window = self.open(item_id)
            self.assertEqual((window.settings().grazing, window.settings().along), (16.0, True))  # nothing was saved
            window.spin_grazing.setValue(20.0)
            window.radio_against.setChecked(True)
            self.settled(window)
            if save:
                self.assertTrue(window.save_maps())
            window.close()
        given = self.open(item_id).settings()
        self.assertEqual((given.grazing, given.along), (20.0, False))
        # Settings that somebody has edited do no harm.
        self.window.settings.setValue("magnetization_map/grazing", "steep")
        self.assertEqual(self.window._first_magnetization_settings(FIVE), mm.Settings(FIVE))

    def test_a_stack_whose_z_axis_has_no_angles(self) -> None:
        window = self.settled(self.open(self.add(z=None, unit="index")))
        self.assertTrue(window.lbl_said.text().startswith("Give the direction of the light"))

    def test_a_dataset_that_changes_while_it_is_open(self) -> None:
        item_id = self.add()
        window = self.settled(self.open(item_id))
        self.assertIs(self.open(item_id), window)  # one window for it
        self.window.experiment.rename_item(item_id, "Fe_xmcd")
        self.window._refresh_browser()
        self.assertEqual(window.windowTitle(), "Magnetization Map: Fe_xmcd")
        self.assertTrue(window.btn_save.isEnabled())
        self.window._console_window().console.push("Fe_xmcd[0] = Fe_xmcd[0] * 1.5")
        self.assertTrue(wait_for(lambda: not window.btn_save.isEnabled(), 5))
        self.assertTrue(window.lbl_said.text().startswith("The stack was changed meanwhile."), window.lbl_said.text())
        self.assertIsNot(self.open(item_id), window)  # opened again: for what it is now
        self.window._remove_items_now([self.window.experiment.get(item_id)])
        self.assertEqual(window.lbl_said.text(), "The stack was removed: these maps cannot be saved.")
        self.assertFalse(window.save_maps())

    def test_another_experiment_closes_it(self) -> None:
        self.open(self.add())
        self.window._close_data_windows()
        self.assertEqual(self.window.magnetization_windows, [])

    def test_what_cannot_be_made_is_told(self) -> None:
        first, two = self.add(), self.add("two", images()[:2], z=(0, 90))
        one = "Select one stack"
        for ids, wanted in (((), one), ((first, two), one), ((two,), "The map needs one stack of XMCD images")):
            self.assertIsNone(self.open(*ids))
            self.assertEqual(len(self.said), 1)
            self.assertTrue(self.said[0].startswith(wanted), self.said)

    def test_saved_maps_whose_stack_is_gone_or_changed(self) -> None:
        item_id = self.add()
        window = self.settled(self.open(item_id))
        self.assertTrue(window.save_maps())
        window.close()
        saved = self.items()["Co_xmcd_m_inplane"].item_id
        self.window._console_window().console.push("Co_xmcd[1] = Co_xmcd[1] * 1.01")
        again = self.settled(self.open(saved))
        self.assertTrue(again.lbl_said.text().startswith("Co_xmcd changed since Co_xmcd_m_inplane was saved."))
        again.close()
        self.window._remove_items_now([self.window.experiment.get(item_id)])
        self.assertIsNone(self.open(saved))
        self.assertIn("no longer in this experiment: Co_xmcd.", self.said[0])

    def test_a_map_of_an_older_athina_says_so(self) -> None:
        old = stack_of(np.zeros((1, 40, 40)), "Co_plus_m_angle", **{IMAGE_OPERATIONS_METADATA_KEY: [OLD_RECORD]})
        item_id = self.window.add_stack_to_experiment(old)
        self.assertIsNone(self.open(item_id))
        self.assertEqual(self.said, [mm.FROM_TWO_STACKS])

    def test_to_console_writes_the_line_that_makes_the_same_maps(self) -> None:
        window = self.settled(self.open(self.add("Co xmcd")))
        with patch.object(self.window._console_window(), "put_python_command") as put:
            QTest.mouseClick(window.btn_console, Qt.MouseButton.LeftButton)
        line = put.call_args.args[0]
        self.assertEqual(line, "MagnetizationMap(W('Co xmcd'), [0, 72, 144, 216, 288], grazing=16)")
        self.window._console_window().console.push(line)
        self.assertTrue(wait_for(lambda: "Co xmcd_m_angle" in self.items(), 30))
        np.testing.assert_array_equal(self.items()["Co xmcd_m_angle"].stack.data[0], window._result.angle)

    def test_the_button_of_the_panel(self) -> None:
        with patch.object(QMessageBox, "information") as told:
            self.window.processing.btn_magnetization_map.click()
        self.assertTrue(told.called)


if __name__ == "__main__":
    unittest.main()
