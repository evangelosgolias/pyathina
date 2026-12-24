"""Magnetism > Magnetization Map…: the window (pyathina.magnetization_window)
with the mouse and the keys, on made-up series whose truth is known, and its
part of the main window (pyathina.app_magnetization)."""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from textwrap import dedent
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6 import sip
from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt, QTimer
from PyQt6.QtGui import QKeyEvent, QMouseEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialog, QLineEdit, QMessageBox

from pyathina import magnetization_map as mm, magnetization_window as mw
from pyathina.direction_maps import directions_on_image
from pyathina.experiment import DRAWING_METADATA_KEY
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY
from pyathina.operation_dialogs import XMCDSourceDialog
from tests.magnetic_sample import Sample, apart, series, stack_of
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose
from tests.test_elmitec import _file_header, _image_header

FOUR = (0.0, 90.0, 180.0, 270.0)
SIZE = 160
SHIFT, NONE = Qt.KeyboardModifier.ShiftModifier, Qt.KeyboardModifier.NoModifier


@lru_cache(maxsize=None)
def made(azimuths=FOUR, **more):
    return series(Sample(1, SIZE, domains=80), azimuths, light=0.0, **more)


@lru_cache(maxsize=None)
def usual() -> tuple[mm.Settings, mm.MagnetizationMap]:
    settings = mm.Settings(FOUR, fov_rotation=25.0, zero=made().rectangles(1))
    return settings, mm.magnetization_map(stack_of(made().w1), stack_of(made().w2, "w2"), settings)


def wait_for(condition, seconds: float = 60.0) -> bool:
    end = time.monotonic() + seconds
    while not condition() and time.monotonic() < end:
        QTest.qWait(10)
    return bool(condition())


def ready(window: mw.MagnetizationWindow) -> bool:
    """Whether what is shown is what the settings ask for."""
    settled = window._result is not None and window._result.settings == window.settings() or window._refusal
    return window.calculator.thread_at_work is None and bool(settled)


def mouse(widget, kind: QEvent.Type, at: QPointF, modifiers=NONE) -> None:
    held = Qt.MouseButton.NoButton if kind == QEvent.Type.MouseButtonRelease else Qt.MouseButton.LeftButton
    button = Qt.MouseButton.NoButton if kind == QEvent.Type.MouseMove else Qt.MouseButton.LeftButton
    QApplication.sendEvent(widget, QMouseEvent(kind, at, QPointF(widget.mapToGlobal(at.toPoint())), button, held, modifiers))
    QApplication.processEvents()


def drag(window: mw.MagnetizationWindow, start, end, modifiers=NONE) -> None:
    """The mouse from one place of the picture to another one (on its axes)."""
    view, viewport = window.viewer, window.viewer.viewport()
    seen = lambda point: QPointF(view.mapFromScene(view.plot.vb.mapViewToScene(QPointF(*point))))
    first, last = seen(start), seen(end)
    QTest.mouseMove(viewport, first.toPoint())
    mouse(viewport, QEvent.Type.MouseButtonPress, first, modifiers)
    for step in range(1, 9):
        mouse(viewport, QEvent.Type.MouseMove, first + (last - first) * step / 8, modifiers)
        QTest.qWait(8)
    mouse(viewport, QEvent.Type.MouseButtonRelease, last, modifiers)


class WindowCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def open(self, settings: mm.Settings | None = None, images=None, *, wait: bool = True, axes=None, **more) -> mw.MagnetizationWindow:
        images = images or made()
        w1, w2 = (stack_of(one, name, **(axes or {})) for one, name in ((images.w1, "Co_plus"), (images.w2, "Co_minus")))
        self.now = [w1, w2]  # the datasets in the experiment
        self.saved, self.lines = [], []
        context = mw.MagnetizationContext(
            sources=lambda: tuple(self.now), names=lambda: ("Co_plus", "Co_minus"),
            save=lambda result: self.saved.append(result) or "Saved.", to_console=self.lines.append,
        )
        window = mw.MagnetizationWindow(w1.copy(deep=True), w2.copy(deep=True), settings or usual()[0], context, **more)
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
        QTest.mouseClick(window.table.viewport(), Qt.MouseButton.LeftButton, NONE, at)
        if double:
            QTest.mouseDClick(window.table.viewport(), Qt.MouseButton.LeftButton, NONE, at)
        self.app.processEvents()

    def type_azimuth(self, window, row: int, text: str) -> None:
        self.click(window, row, mw.AZIMUTH, double=True)
        field = window.table.findChild(QLineEdit)
        field.selectAll()
        if text:
            QTest.keyClicks(field, text)
        else:
            QTest.keyClick(field, Qt.Key.Key_Delete)
        QTest.keyClick(field, Qt.Key.Key_Return)
        self.app.processEvents()

    def texts(self, window, row: int) -> list[str]:
        return [window.table.item(row, column).text() for column in range(5)]


class WindowTests(WindowCase):
    def test_it_starts_by_itself_and_shows_what_was_calculated(self) -> None:
        window = self.open(wait=False)
        self.assertFalse(window.btn_save.isEnabled())
        self.assertEqual(self.texts(window, 1)[1:], ["90", "…", "…", "…"])
        self.assertTrue(window.lbl_said.text().startswith("Laying the images on each other… "))
        self.assertTrue(wait_for(lambda: window._roughly is not None))
        self.app.processEvents()
        self.assertEqual(self.texts(window, 0)[2], "first")
        self.assertNotIn("…", self.texts(window, 2)[2])  # the table fills before the map is there
        self.settle(window)
        settings, map_ = usual()
        self.assertEqual(window.windowTitle(), "Magnetization Map: Co_plus (w1), Co_minus (w2)")
        self.assertEqual([box.answer for box in window.answers], list(map_.answers))
        self.assertTrue(map_.good)
        for row, image in enumerate(map_.images):
            self.assertEqual(self.texts(window, row)[3:], [f"{image.apart:.1f}", f"{image.contrast:.2f}"])
            self.assertEqual(window.table.item(row, mw.IMAGE).checkState(), Qt.CheckState.Checked)
        self.assertTrue(window.btn_save.isEnabled())
        self.assertTrue(window.lbl_said.text().startswith("Taken from you, no image can check it: light to 0°, 16° above the surface"))
        np.testing.assert_array_equal(window._result.angle, map_.angle)

    def test_the_pictures_are_what_is_saved(self) -> None:
        down = 0.01 * np.arange(SIZE)[::-1]
        for axes in ({}, {"x": down, "y": down}):
            settings = mm.Settings(FOUR, fov_rotation=25.0, zero=made().rectangles(1))
            window = self.open(settings, axes=axes)
            maps = mm.saved_maps(window._result, window.w1, {"w1": {}, "w2": {}})
            for shown, key in ((mw.DIRECTION, "angle"), (mw.IN_PLANE, "inplane"), (mw.OUT, "out")):
                window.cmb_show.setCurrentText(shown)
                np.testing.assert_array_equal(window.viewer.current_image, maps[key].data[0])
                np.testing.assert_array_equal(window.viewer.x_coords, maps[key].x_coords)
            wheels = [one for one in window.viewer.drawing_layer.records() if one["kind"] == "colorwheel"]
            self.assertEqual(wheels, [])
            window.cmb_show.setCurrentText(mw.DIRECTION)
            (wheel,) = window.viewer.drawing_layer.records()
            self.assertEqual((wheel["first"], wheel["last"], wheel["rotation"]), (-180.0, 180.0, -25.0))
            self.assertEqual(directions_on_image(maps["angle"]), (True, -25.0))
            for shown, key in ((mw.SUM, "sum"), (mw.XMCD, "xmcd")):
                window.cmb_show.setCurrentText(shown)
                for row in range(4):
                    window.table.setCurrentCell(row, 1)
                    np.testing.assert_array_equal(window.viewer.current_image, maps[key].data[row])
                    # The arrow on the picture is the one that is drawn on the saved image.
                    drawn = [one for one in maps["sum"].data_array.attrs[DRAWING_METADATA_KEY] if one["layer"] == row and one["kind"] == "line"]
                    (x0, y0), (x1, y1) = drawn[0]["points"]
                    tail, tip = window.arrow.ends()
                    way = lambda dx, dy: np.degrees(np.arctan2(-dy, dx))
                    self.assertLess(abs(apart(way(*(tip - tail)), way(x1 - x0, y1 - y0))), 0.01)
            self.assertEqual(window.viewer.drawing_layer.records(), [])

    def test_the_arrow_keys_and_the_wheel_step_through_the_images(self) -> None:
        window = self.open()
        window.activateWindow()
        window.table.setFocus()
        QTest.keyClick(window.table, Qt.Key.Key_Down)
        self.assertEqual(window.image, 1)
        self.assertTrue(window.lbl_shown.text().startswith("image 2 of 4, turned back by 89.3°"), window.lbl_shown.text())
        np.testing.assert_array_equal(window.viewer.current_image, (window._result.laid.w1 + window._result.laid.w2)[1])
        QTest.keyClick(window.viewer, Qt.Key.Key_Down)
        QTest.keyClick(window.viewer, Qt.Key.Key_Down)
        QTest.keyClick(window.viewer, Qt.Key.Key_Down)
        self.assertEqual(window.image, 3)
        QTest.keyClick(window.viewer, Qt.Key.Key_Up)
        self.assertEqual(window.image, 2)

    def test_the_arrow_is_dragged_along_a_shadow(self) -> None:
        window = self.open()
        before = window._result
        window.table.setCurrentCell(1, 1)  # this image was turned back by about 90°
        tail, tip = window.arrow.ends()
        drag(window, (tail + tip) / 2, (0.8, 0.8))  # by its line: it keeps its direction
        self.assertEqual(window.spin_light.value(), 0.0)
        np.testing.assert_allclose(sum(window.arrow.ends()) / 2, (0.8, 0.8), atol=0.03)
        for degrees in (30.0, -100.0):
            tail, tip = window.arrow.ends()
            way = np.array([np.cos(np.radians(degrees)), -np.sin(np.radians(degrees))])
            drag(window, tip, tail + 0.3 * way)
            tail, tip = window.arrow.ends()
            light = apart(degrees + 25.0 + before.images[1].place.turn, 0.0)
            self.assertLess(abs(apart(window.spin_light.value(), light)), 2.0)
            self.assertEqual(window.spin_light.value(), round(window.spin_light.value()))
            # It lies where the number says once it is let go.
            seen = np.degrees(np.arctan2(tail[1] - tip[1], tip[0] - tail[0]))
            self.assertLess(abs(apart(seen, window.spin_light.value() - 25.0 - before.images[1].place.turn)), 0.01)
        # Dragged off the picture it comes back, and can be taken again.
        drag(window, sum(window.arrow.ends()) / 2, (1.59, 0.05))
        for end in window.arrow.ends():
            self.assertTrue(np.all(end >= -0.006) and np.all(end <= 0.01 * SIZE), end)
        self.settle(window)
        # The whole map has turned with the light, and no image was laid again.
        self.assertIs(window._result.laid, before.laid)
        turned = apart(window._result.angle, before.angle)
        self.assertLess(np.nanmax(np.abs(apart(turned, window.spin_light.value()))), 0.01)

    def test_a_rectangle_is_drawn_moved_and_taken_away(self) -> None:
        settings = replace(usual()[0], zero=())
        window = self.open(settings)
        self.assertIsNone(window._result.out)
        window.cmb_show.setCurrentText(mw.OUT)
        self.assertEqual(window.lbl_shown.text(), "needs a rectangle on a place without magnetism")
        wanted = made().rectangles(1)[0]
        x, y, width, height = window._bounds(wanted)
        self.app.processEvents()
        drag(window, (x, y), (x + width, y + height), SHIFT)
        (given,) = window.settings().zero
        self.assertLessEqual(max(abs(a - b) for a, b in zip(given, wanted)), 1)
        self.assertFalse(window.viewer.has_roi())  # it became a rectangle of the window
        self.settle(window)
        self.assertIsNotNone(window._result.out)
        self.assertEqual(window.lbl_zero.text(), "in 1 rectangle")
        # A second one beside it, which is moved: over whole pixels, in w1 as it is stored.
        drag(window, (0.3, 0.3), (0.42, 0.4), SHIFT)
        self.assertEqual(len(window.settings().zero), 2)
        first, second = window.settings().zero
        drag(window, (0.36, 0.35), (0.46, 0.40))
        moved = window.settings().zero[1]
        self.assertEqual(window.settings().zero[0], first)
        self.assertLessEqual(max(abs(moved[0] - second[0] - 10), abs(second[1] - moved[1] - 5)), 1)  # (flipped: down is up)
        self.assertEqual(moved[2:], second[2:])
        # ⌫ takes away the one that was moved, whatever has the keys, and then the other one.
        self.settle(window)
        QTest.keyClick(window.viewer, Qt.Key.Key_Backspace)
        self.assertEqual(window.settings().zero, (first,))
        window.table.setCurrentCell(1, mw.AZIMUTH)
        window.table.setFocus()
        for key, text in ((Qt.Key.Key_Backspace, "\b"), (Qt.Key.Key_Delete, "\x7f")):  # with the text that a keyboard gives them
            QApplication.sendEvent(window.table, QKeyEvent(QEvent.Type.KeyPress, key, NONE, text))
            self.assertEqual(window.settings().zero, ())
        self.assertEqual(window.settings().azimuths, FOUR)
        self.assertIsNone(window.table.findChild(QLineEdit))
        QTest.keyClick(window.table, Qt.Key.Key_Delete)
        self.settle(window)
        self.assertIsNone(window._result.out)

    def test_a_mistyped_azimuth_and_other_text(self) -> None:
        window = self.open()
        good = window._result
        self.type_azimuth(window, 2, "150")
        self.assertEqual(window.settings().azimuths, (0.0, 90.0, 150.0, 270.0))
        self.assertFalse(window.btn_save.isEnabled())  # the map that is shown is none of these azimuths
        self.assertEqual([box.answer for box in window.answers], [None] * 4)
        self.settle(window)
        self.assertEqual(window.answers[1].answer.state, mm.ORANGE)
        self.assertTrue(window.answers[1].value.text().startswith("! image 3: 179°, not 150°"), window.answers[1].value.text())
        self.assertTrue(window.table.item(2, mw.FOUND).font().bold())
        self.assertLess(abs(np.nanmean(apart(window._result.angle, good.angle))), 0.5)  # it takes the angle found
        self.type_azimuth(window, 2, "abc")
        self.assertEqual(self.texts(window, 2)[1], "150")
        self.type_azimuth(window, 2, "")
        self.assertEqual(window.settings().azimuths, (0.0, 90.0, None, 270.0))
        self.type_azimuth(window, 2, "180°")
        self.assertEqual(window.settings().azimuths, FOUR)
        self.settle(window)
        self.assertTrue(window._result.good)

    def test_a_tick_leaves_an_image_out(self) -> None:
        window = self.open()
        self.click(window, 3, mw.IMAGE, box=True)
        self.assertEqual(window.settings().used, (True, True, True, False))
        self.settle(window)
        self.assertEqual(window._result.fitted.used, [0, 1, 2])
        self.assertEqual(window.answers[2].value.text(), "– no check")
        window.cmb_show.setCurrentText(mw.MISFIT)
        self.assertEqual(window.lbl_shown.text(), "none: three images always fit")
        window.cmb_show.setCurrentText(mw.XMCD)
        window.table.setCurrentCell(3, 1)
        self.assertIn("not used", window.lbl_shown.text())
        self.click(window, 2, mw.IMAGE, box=True)
        self.settle(window)
        self.assertIn("Three different azimuths at least", window.lbl_said.text())
        self.assertFalse(window.btn_save.isEnabled())
        self.assertEqual([box.value.text() for box in window.answers], ["–"] * 4)
        self.click(window, 2, mw.IMAGE, box=True)
        self.click(window, 3, mw.IMAGE, box=True)
        self.settle(window)
        self.assertEqual(window.settings().used, ())
        self.assertTrue(window.btn_save.isEnabled())

    def test_exchanged_helicities_are_put_right_by_the_link(self) -> None:
        images = made((0.0, 72.0, 144.0, 216.0, 288.0), exchanged=(2,))
        window = self.open(mm.Settings((0.0, 72.0, 144.0, 216.0, 288.0), fov_rotation=25.0, zero=images.rectangles(1)), images)
        box = window.answers[2]
        self.assertEqual((box.answer.state, box.answer.link, box.answer.layer), (mm.ORANGE, mm.EXCHANGE, 2))
        self.assertTrue(window.table.item(2, mw.CONTRAST).font().bold())
        QTest.mouseClick(box.link, Qt.MouseButton.LeftButton, NONE, QPoint(box.link.width() - 15, box.link.height() // 2))
        self.assertEqual(window.settings().exchanged, (False, False, True, False, False))
        self.assertEqual(self.texts(window, 2)[0], "3 ⇄")
        self.settle(window)
        self.assertTrue(window._result.good, [str(one) for one in window._result.answers])
        self.assertLess(abs(np.nanmean(apart(window._result.angle, images.direction))), 1.0)
        # The menu of the image takes it back.
        menu = window._menu(2)
        self.addCleanup(dispose, menu)
        self.assertTrue(menu.actions()[0].isChecked())
        menu.actions()[0].trigger()
        self.assertEqual(window.settings().exchanged, ())

    def test_with_quarter_turns_the_other_image_is_exchanged_instead(self) -> None:
        window = self.open(mm.Settings(FOUR, fov_rotation=25.0, zero=made().rectangles(1)), made(exchanged=(1,)))
        layer = window.answers[2].answer.layer
        window.answers[2].link.linkActivated.emit("#")
        self.settle(window)
        answer = window.answers[2].answer
        self.assertEqual((answer.link, {layer, answer.layer}), (mm.EXCHANGE, {1, 3}))
        window.answers[2].link.linkActivated.emit("#")
        self.assertEqual([k for k, one in enumerate(window._exchanged) if one], [answer.layer])

    def test_an_image_is_laid_by_hand(self) -> None:
        window = self.open()
        before = window._result
        texts = lambda row: [action.text() for action in self.menu_of(window, row).actions()]
        self.assertEqual(texts(0), ["Exchange w1 and w2 in This Image"])
        self.menu_of(window, 2).actions()[1].trigger()
        warp = window._by_hand_now.warp
        self.assertEqual(warp.windowTitle(), "Warp: reference on image 1")
        self.assertFalse(warp.btn_apply.isEnabled())
        np.testing.assert_allclose(warp.viewer.current_image, window._raw(0))
        first = [(-40.0, -30.0), (45.0, -20.0), (5.0, 40.0)]  # from the middle of the picture
        shape = window.w1.shape2d
        for target, place in zip(warp.targets, first):
            target.setPos(*window.on_axes(window._view().pixels([place], shape))[0])
        QTest.mouseClick(warp.btn_reference, Qt.MouseButton.LeftButton)
        self.assertEqual(warp.windowTitle(), "Warp: image 3")
        np.testing.assert_allclose(warp.viewer.current_image, window._raw(2))
        # They stand where the image has these places already: moved by 3 px, athina must find them again.
        place = before.images[2].place
        expected = np.asarray(first) @ place.linear.T + place.shift
        for target, one in zip(warp.targets, expected):
            self.assertLess(np.abs(window.on_axes(window._view().pixels([one], shape))[0] - [target.pos().x(), target.pos().y()]).max(), 0.001)
            target.setPos(target.pos().x() + 0.03, target.pos().y())
        QTest.mouseClick(warp.btn_apply, Qt.MouseButton.LeftButton)
        self.assertIsNotNone(window.settings().by_hand[2])
        self.settle(window)
        self.assertTrue(window._result.images[2].by_hand)
        self.assertLess(np.abs(window._result.images[2].place.shift - place.shift).max(), 0.3)
        self.assertEqual(texts(2)[2:], ["Forget the Places Laid by Hand"])
        self.menu_of(window, 2).actions()[2].trigger()
        self.assertEqual(window.settings().by_hand, ())

    def test_flip_y_axis_while_an_image_is_laid_by_hand(self) -> None:
        window = self.open(replace(usual()[0], flip_y=False))
        window.lay_by_hand(2)
        warp = window._by_hand_now.warp
        QTest.mouseClick(warp.btn_reference, Qt.MouseButton.LeftButton)
        window.chk_flip.click()
        # From the start again, on the images as the window has them now: a cursor and the mark under it belong together.
        self.assertEqual(warp.windowTitle(), "Warp: reference on image 1")
        np.testing.assert_array_equal(warp.viewer.current_image, window._raw(0))
        QTest.mouseClick(warp.btn_reference, Qt.MouseButton.LeftButton)
        np.testing.assert_array_equal(warp.viewer.current_image, window._raw(2))

    def menu_of(self, window, row: int):
        menu = window._menu(row)
        self.addCleanup(dispose, menu)
        return menu

    def test_places_that_are_no_triangle_are_not_taken(self) -> None:
        window = self.open()
        window.lay_by_hand(1)
        warp = window._by_hand_now.warp
        QTest.mouseClick(warp.btn_reference, Qt.MouseButton.LeftButton)
        warp.targets[0].setPos(warp.targets[1].pos())
        QTest.mouseClick(warp.btn_apply, Qt.MouseButton.LeftButton)
        self.assertTrue(warp.lbl_stage.text().startswith("Image 2: the three places"))
        self.assertTrue(warp.isVisible())
        self.assertEqual(window.settings().by_hand, ())
        window.close()  # and the warp window goes with it
        self.app.processEvents()
        self.assertTrue(sip.isdeleted(warp) or not warp.isVisible())

    def test_light_from_above_is_refused_and_the_last_map_stays(self) -> None:
        window = self.open()
        window.cmb_show.setCurrentText(mw.DIRECTION)
        shown = window.viewer.current_image.copy()
        window.spin_grazing.setValue(85.0)
        self.settle(window)
        self.assertTrue(window.lbl_said.text().startswith("With the light 85° above the surface every azimuth gives the same image"))
        self.assertFalse(window.btn_save.isEnabled())
        np.testing.assert_array_equal(window.viewer.current_image, shown)
        window.spin_grazing.setValue(30.0)
        self.settle(window)
        self.assertTrue(window.btn_save.isEnabled())
        self.assertIn("30° above the surface", window.lbl_said.text())

    def test_what_is_no_longer_wanted_is_not_waited_for(self) -> None:
        laid = []
        real = mw.lay_stacks

        def lay(w1, w2, settings, progress, roughly):
            def slowly(done, total):
                progress(done, total)
                time.sleep(0.02)

            laid.append(settings.azimuths[1])
            result = real(w1, w2, settings, slowly, roughly)
            laid.append("done")
            return result

        with patch.object(mw, "lay_stacks", lay):
            window = self.open(wait=False)
            self.assertTrue(wait_for(lambda: window._percent > 5))
            window.spin_light.setValue(40.0)  # moves no image: it goes on
            QTest.qWait(60)
            self.assertEqual(laid, [90.0])
            self.type_azimuth(window, 1, "91")
            asked = time.monotonic()
            self.assertTrue(wait_for(lambda: len(laid) > 1))
            self.assertLess(time.monotonic() - asked, 1.0)
            self.assertEqual(laid[:2], [90.0, 91.0])  # the first one never came to its end
            self.settle(window)
        self.assertEqual(laid, [90.0, 91.0, "done"])
        self.assertEqual((window._result.settings.light, window._result.settings.azimuths[1]), (40.0, 91.0))

    def test_closing_ends_the_work(self) -> None:
        window = self.open(wait=False)
        self.assertTrue(wait_for(lambda: window._percent > 3))
        thread = window.calculator.thread_at_work
        gone = []
        window.closed.connect(gone.append)
        window.close()
        thread.join(3.0)
        self.assertFalse(thread.is_alive())
        QTest.qWait(50)  # what it had told before it ended reaches nobody
        self.assertEqual(len(gone), 1)
        self.assertEqual(self.saved, [])

    def test_an_error_nobody_expected_is_told(self) -> None:
        with patch.object(mw, "solve", side_effect=MemoryError()), self.assertLogs("pyathina.magnetization_window", "ERROR"):
            window = self.open(wait=False)
            self.assertTrue(wait_for(lambda: window._refusal))
        self.assertEqual(window.lbl_said.text(), "The map could not be made: MemoryError")

    def test_no_text_makes_it_wider(self) -> None:
        window = self.open(remark="Of a dataset " + "with_a_long_name" * 9, fov_note="long " * 60, fov_warning=True)
        for size in ((1000, 720), (813, 640)):
            window.resize(*size)
            self.app.processEvents()
            for shown in range(window.cmb_show.count()):
                window.cmb_show.setCurrentIndex(shown)
                window.answers[0].say(mm.Answer("?", mm.ORANGE, "a very long answer " * 9, ("and a note " * 30, "and more"), "Exchange", 1))
                self.app.processEvents()
                self.assertEqual((window.width(), window.height()), size)
        self.assertLessEqual(window.minimumSizeHint().width(), 813)

    def test_the_picture_stays_where_it_is_when_the_last_line_changes(self) -> None:
        # A few pixels less in the middle of a drag, and the arrow or the rectangle is not where the mouse is.
        window = self.open(replace(usual()[0], fov_rotation=0.0, lab=False))
        self.assertIn("w1 the same helicity in images 2, 4 as in the others, nothing is magnetic in the one", window.lbl_said.text())
        for size in ((1000, 720), (813, 640)):
            window.resize(*size)
            places = set()
            for percent in (100, 3, 100):
                with patch.object(window, "_must_lay", return_value=percent < 100):
                    window._say()
                self.assertEqual(window.lbl_said.text().startswith("Laying"), percent < 100)
                for _ in range(3):
                    self.app.processEvents()
                self.assertLessEqual(window.lbl_said.heightForWidth(window.lbl_said.width()), window.lbl_said.height())
                places.add((window.viewer.width(), window.viewer.height()))
            for sides in zip(*places):  # (the fonts of Windows: a pixel)
                self.assertLessEqual(max(sides) - min(sides), 1, places)

    def test_saving_asks_once_when_an_answer_is_orange(self) -> None:
        window = self.open()
        asked = []

        def answer(name: str):
            def press() -> None:
                box = next(one for one in self.app.topLevelWidgets() if isinstance(one, QMessageBox) and one.isVisible())
                asked.append((box.text(), box.defaultButton().text().replace("&", "")))
                next(button for button in box.buttons() if button.text().replace("&", "") == name).click()

            QTimer.singleShot(50, press)

        QTest.mouseClick(window.btn_save, Qt.MouseButton.LeftButton)
        self.assertEqual((self.saved, asked), ([window._result], []))
        self.type_azimuth(window, 1, "100")
        self.settle(window)
        answer("Cancel")
        QTest.mouseClick(window.btn_save, Qt.MouseButton.LeftButton)
        self.assertEqual(len(self.saved), 1)
        answer("Save")
        QTest.mouseClick(window.btn_save, Qt.MouseButton.LeftButton)
        self.assertEqual(self.saved[1:], [window._result])
        self.assertEqual(len(asked), 2)
        self.assertIn("image 2: 89°, not 100°", asked[0][0])
        self.assertTrue(asked[0][0].endswith("Save the maps all the same?"))
        self.assertEqual(asked[0][1], "Cancel")

    def test_a_dataset_that_changed_cannot_be_saved(self) -> None:
        window = self.open()
        kept = self.now[0]
        self.now[0] = stack_of(np.where(np.arange(SIZE) == 3, 7.0, made().w1), "Co_plus")
        window.sources_changed()
        self.assertFalse(window.btn_save.isEnabled())
        self.assertTrue(window.lbl_said.text().startswith("w1 was changed meanwhile."))
        self.now[0] = None
        window.save_maps()  # it looks once more
        self.assertEqual(window.lbl_said.text(), "w1 was removed: these maps cannot be saved.")
        self.assertEqual(self.saved, [])
        self.now[0] = kept
        window.sources_changed()
        self.assertTrue(window.btn_save.isEnabled())

    def test_no_fov_rotation_known_until_it_is_given(self) -> None:
        window = self.open(replace(usual()[0], fov_rotation=0.0, lab=False), fov_note="Not in the metadata.", fov_warning=True)
        self.assertIn("directions count on image 1 as it lies", window.lbl_said.text())
        self.assertTrue(window.lbl_fov.isVisible())
        field = window.spin_fov.lineEdit()
        window.spin_fov.setFocus()
        field.selectAll()
        QTest.keyClicks(field, "0")  # 0 is an answer, too
        QTest.keyClick(field, Qt.Key.Key_Return)
        self.assertTrue(window.settings().lab)
        self.assertFalse(window.lbl_fov.isVisible())
        self.settle(window)
        self.assertNotIn("as it lies", window.lbl_said.text())


class MainWindowTests(MainWindowTestCase):
    CLEAR_SETTINGS = ("magnetization_map",)

    def add(self, images=None, names=("Co_plus", "Co_minus"), z=FOUR, unit="deg") -> list[str]:
        images = images or made()
        ids = []
        for name, one in zip(names, (images.w1, images.w2)):
            stack = stack_of(one, name, z=z, unit=unit, FoVRot=25.0, source_filepath=f"/data/{name}.tif")
            ids.append(self.window.add_stack_to_experiment(stack))
        return ids

    def open(self, ids, *, swapped: bool = False):
        """The menu's command, and OK in the dialog that asks which is w1."""
        def accept(dialog) -> int:
            if swapped:
                dialog.cmb_w1.setCurrentIndex(1)
                dialog.cmb_w2.setCurrentIndex(0)
            return QDialog.DialogCode.Accepted

        with patch.object(self.window.workspace, "selected_item_ids", return_value=list(ids)), patch.object(XMCDSourceDialog, "exec", accept):
            self.window.run_command("magnetization_map")
        return self.window.magnetization_windows[-1] if self.window.magnetization_windows else None

    def settled(self, window):
        self.assertTrue(wait_for(lambda: ready(window)))
        self.app.processEvents()
        return window

    def items(self) -> dict:
        return {item.name: item for item in self.window.experiment.items()}

    def test_from_the_menu_to_the_saved_maps_and_back(self) -> None:
        ids = self.add()
        window = self.settled(self.open(ids))
        given = window.settings()
        self.assertEqual((given.azimuths, given.fov_rotation, given.flip_y, given.lab), (FOUR, 25.0, True, True))
        self.assertFalse(window.lbl_fov.isVisible())
        rectangle = made().rectangles(1)[0]
        window._zero_drawn(*window._bounds(rectangle))
        window.spin_light.setValue(0.0)
        self.settled(window)
        QTest.mouseClick(window.btn_save, Qt.MouseButton.LeftButton)
        items = self.items()
        names = [f"Co_plus_m_{key}" for key in ("angle", "inplane", "out", "angle_error", "xmcd", "sum")]
        self.assertEqual(list(items)[2:], names)
        folder = {items[name].parent_id for name in names}
        self.assertEqual(self.window.experiment.folder_path(folder.pop()), "root/Co_plus_magnetization")
        self.assertEqual(folder, set())
        angle = items["Co_plus_m_angle"].stack
        self.assertLess(abs(np.nanmean(apart(angle.data[0], made().direction))), 1.0)
        self.assertEqual([items[name].stack.data_array.attrs["units"] for name in names], ["deg", "", "", "± deg", "", ""])
        record = angle.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual((record["sources"]["w1"]["item_id"], record["sources"]["w2"]["name"]), (ids[0], "Co_minus"))
        # The sum in its image window: the light's arrow of each layer.
        self.window.display_experiment_item(items["Co_plus_m_sum"].item_id)
        layer = self.window.stack_display_windows[items["Co_plus_m_sum"].item_id].viewer.drawing_layer
        self.assertEqual([one.record["layer"] for one in layer.shown_items()], [0, 0])
        # A saved map opens the window again, with its settings: the same map.
        given = window.settings()
        window.close()
        self.app.processEvents()
        self.assertEqual(self.window.magnetization_windows, [])
        for name in ("Co_plus_m_angle", "Co_plus_m_sum"):
            again = self.settled(self.open([items[name].item_id]))
            self.assertEqual(replace(again.settings(), way_before=0), replace(given, way_before=0))
            np.testing.assert_array_equal(again._result.laid.view.stored(again._result.angle), angle.data[0])
            self.assertNotIn("changed since", again.lbl_said.text())
            again.close()

    def test_the_light_is_remembered_with_the_maps_that_were_saved(self) -> None:
        ids = self.add()
        window = self.open(ids)
        window.spin_light.setValue(30.0)
        window.spin_grazing.setValue(20.0)
        window.radio_against.setChecked(True)
        window.close()
        window = self.open(ids)
        self.assertEqual(window.settings().light, 0.0)  # nothing was saved
        window.spin_light.setValue(30.0)
        window.spin_grazing.setValue(20.0)
        window.radio_against.setChecked(True)
        self.settled(window)
        with patch.object(QMessageBox, "exec", lambda box: next(b for b in box.buttons() if "Save" in b.text()).click()):
            self.assertTrue(window.save_maps())
        sense = window._result.laid.laying.sense
        window.close()
        given = self.open(ids).settings()
        self.assertEqual((given.light, given.grazing, given.along, given.way_before), (30.0, 20.0, False, sense))
        # Settings that somebody has edited do no harm.
        self.window.settings.setValue("magnetization_map/grazing", "steep")
        self.assertEqual(self.window._magnetization_memory(), mm.Settings())

    def test_one_window_for_the_same_datasets_and_which_is_w1(self) -> None:
        ids = self.add()
        window = self.open(ids)
        self.assertIs(self.open(ids), window)
        self.assertEqual(len(self.window.magnetization_windows), 1)
        other = self.open(ids, swapped=True)
        self.assertIsNot(other, window)
        self.assertEqual(other.windowTitle(), "Magnetization Map: Co_minus (w1), Co_plus (w2)")

    def test_datasets_that_change_while_it_is_open(self) -> None:
        ids = self.add()
        window = self.settled(self.open(ids))
        self.window.experiment.rename_item(ids[0], "Fe_plus")
        self.window._refresh_browser()
        self.assertEqual(window.windowTitle(), "Magnetization Map: Fe_plus (w1), Co_minus (w2)")
        self.assertTrue(window.btn_save.isEnabled())
        console = self.window._console_window().console
        console.push("Co_minus[0] = Co_minus[0] * 1.5")
        self.assertTrue(wait_for(lambda: not window.btn_save.isEnabled(), 5))
        self.assertTrue(window.lbl_said.text().startswith("w2 was changed meanwhile."), window.lbl_said.text())
        self.assertIsNot(self.open(ids), window)  # opened again: for what they are now
        self.window._remove_items_now([self.window.experiment.get(ids[0])])
        self.assertEqual(window.lbl_said.text(), "w1 was removed: these maps cannot be saved.")
        self.assertFalse(window.save_maps())

    def test_another_experiment_closes_it_and_ends_the_work(self) -> None:
        window = self.open(self.add())
        thread = window.calculator.thread_at_work
        self.window._close_data_windows()
        self.assertEqual(self.window.magnetization_windows, [])
        thread.join(3.0)
        self.assertFalse(thread.is_alive())

    def test_what_cannot_be_made_is_told(self) -> None:
        said = []
        with patch.object(QMessageBox, "information", lambda _parent, _title, text: said.append(text)), patch.object(
            QMessageBox, "warning", lambda _parent, _title, text: said.append(text)
        ):
            self.open([])
            ids = self.add()
            self.open(ids[:1])
            two = [
                self.window.add_stack_to_experiment(stack_of(one[:2], name, FoVRot=25.0))
                for one, name in ((made().w1, "two"), (made().w2, "other"))
            ]
            self.open(two)
            self.open([ids[0], two[0]])
        self.assertEqual(self.window.magnetization_windows, [])
        for text, wanted in zip(said, ("Select two stacks", "Select two stacks", "Three different azimuths", "w1 has 4 images and w2 has 2")):
            self.assertTrue(text.startswith(wanted), text)
        self.assertEqual(len(said), 4)

    def test_a_saved_map_whose_stacks_are_gone_or_changed(self) -> None:
        ids = self.add()
        window = self.settled(self.open(ids))
        with patch.object(QMessageBox, "exec", lambda box: next(b for b in box.buttons() if "Save" in b.text()).click()):
            window.save_maps()
        window.close()
        item = self.items()["Co_plus_m_inplane"]
        self.window._console_window().console.push("Co_plus[1] = Co_plus[1] * 1.01")
        again = self.settled(self.open([item.item_id]))
        self.assertTrue(again.lbl_said.text().startswith("Co_plus changed since Co_plus_m_inplane was saved: look at the rectangles."))
        again.close()
        self.window._remove_items_now([self.window.experiment.get(ids[1])])
        with patch.object(QMessageBox, "information") as told:
            self.open([item.item_id])
        self.assertIn("no longer in this experiment: Co_minus.", told.call_args.args[2])

    def test_to_console_writes_the_line_that_makes_the_same_maps(self) -> None:
        window = self.settled(self.open(self.add(names=("Co_plus", "Co minus"))))
        window._zero_drawn(*window._bounds(made().rectangles(1)[0]))
        self.settled(window)
        with patch.object(self.window._console_window(), "put_python_command") as put:
            QTest.mouseClick(window.btn_console, Qt.MouseButton.LeftButton)
        line = put.call_args.args[0]
        self.assertTrue(line.startswith("MagnetizationMap(Co_plus, W('Co minus'), azimuths=[0, 90, 180, 270], light=0, grazing=16, zero=("), line)
        console = self.window._console_window().console
        console.push(line)
        self.assertTrue(wait_for(lambda: "Co_plus_m_angle" in self.items(), 30))
        np.testing.assert_array_equal(
            self.items()["Co_plus_m_angle"].stack.data[0], window._result.laid.view.stored(window._result.angle)
        )

    def test_from_the_raw_files_with_the_macro_of_the_manual(self) -> None:
        """The very text of the page: two files for each azimuth, three frames
        in each, to the two stacks, and these to the right map."""
        page = (Path(__file__).parents[1] / "docs" / "how_to_magnetization_map.rst").read_text(encoding="utf-8")
        block = page.partition("   def azimuth_series(")[2].partition("\n\nFor each file")[0]
        self.window.macro_file.write(dedent("   def azimuth_series(" + block) + "\n")
        azimuths = (0.0, 120.0, 240.0)
        images = made(azimuths, electrons=15000.0)
        with tempfile.TemporaryDirectory() as folder:
            files = {}
            for name, stack in (("plus", images.w1), ("minus", images.w2)):
                files[name] = [str(Path(folder) / f"{name}_{k}.dat") for k in range(3)]
                for path, image in zip(files[name], stack):
                    raw = _file_header(width=SIZE, height=SIZE, images=3)  # (the lowest row comes first in such a file)
                    for frame in range(3):
                        noise = np.random.default_rng(frame).normal(0, 30, image.shape)
                        raw += _image_header(start_voltage=2.0) + np.clip(image + noise, 1, 65535)[::-1].astype("<u2").tobytes()
                    Path(path).write_bytes(raw)
            console = self.window._console_window().console
            console.push(f"Run('azimuth_series', {files['plus']}, {files['minus']}, '0, 120, 240')")
            self.assertTrue(wait_for(lambda: len(self.items()) == 2, 30), list(self.items()))
        plus, minus = sorted(self.items().values(), key=lambda item: "minus" in item.name)
        self.assertEqual((plus.stack.data.shape, plus.stack.axis_units("z")), ((3, SIZE, SIZE), "deg"))
        np.testing.assert_array_equal(minus.stack.z_coords, azimuths)
        window = self.open([plus.item_id, minus.item_id])
        given = window.settings()
        # What a macro did to the images athina does not know: it offers the FoVRot of the files and the flip, and says so.
        self.assertEqual(window.lbl_fov.text(), "How the images lie is not known: check the turn.")
        self.assertTrue(window.lbl_fov.isVisible())
        self.assertEqual((given.azimuths, given.fov_rotation, given.flip_y, given.lab), (azimuths, 17.5, True, True))
        window.spin_fov.setValue(25.0)  # that of the made-up camera
        window._zero_drawn(*window._bounds(images.rectangles(1)[0]))
        self.settled(window)
        off = apart(window._result.angle, images.direction)
        self.assertLess(abs(np.nanmean(off)), 1.0)
        self.assertLess(np.sqrt(np.nanmean(off**2)), 7.0)

    def test_the_button_of_the_panel(self) -> None:
        with patch.object(QMessageBox, "information") as told:
            self.window.processing.btn_magnetization_map.click()
        self.assertTrue(told.called)


if __name__ == "__main__":
    unittest.main()
