"""The mouse held on a curve: it moves, and its data do not."""

from __future__ import annotations

import os
import time
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt6.QtGui import QMouseEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from pyathina.curve_drag import moved, stretched
from pyathina.graph_dialogs import _curves_of
from pyathina.info_cursor import info_cursor_for
from pyathina.plot_options import curve_on_axes
from pyathina.profile_style import AS_IT_IS, CurvePlace
from tests.settled import settle
from tests.test_axis_dialog import CO, ENERGY, FE, graph_menu, on_screen
from tests.test_curves_dialog import CurvesCase, drawn_at, styled

LEFT = Qt.MouseButton.LeftButton
NO_KEY, SHIFT, ALT = Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.ShiftModifier, Qt.KeyboardModifier.AltModifier


class HoldCase(CurvesCase):
    def opened(self, logs=(False, False)):
        window = self.saved()
        ctrl = window.plot_widget.getPlotItem().ctrl
        ctrl.logXCheck.setChecked(logs[0])
        ctrl.logYCheck.setChecked(logs[1])
        window.autoscale()
        settle(20)
        return window

    def send(self, window, kind, at: QPoint, button, buttons, keys=NO_KEY) -> None:
        port = window.plot_widget.viewport()
        QApplication.sendEvent(port, QMouseEvent(kind, QPointF(at), QPointF(port.mapToGlobal(at)), button, buttons, keys))

    def move_to(self, window, at: QPoint, keys=NO_KEY) -> None:
        self.send(window, QEvent.Type.MouseMove, at, Qt.MouseButton.NoButton, LEFT, keys)

    def hold(self, window, target: str, x: float, y: float, taken: bool = True) -> QPoint:
        """Press on the curve at numbers of the axes until it is taken."""
        at = on_screen(window.graph_look, drawn_at(window, target, x, y))
        self.send(window, QEvent.Type.MouseMove, at, Qt.MouseButton.NoButton, Qt.MouseButton.NoButton)
        self.send(window, QEvent.Type.MouseButtonPress, at, LEFT, LEFT)
        end = time.monotonic() + (5.0 if taken else 0.9)
        while not window.curve_drag.is_moving() and time.monotonic() < end:
            QTest.qWait(10)
        self.assertEqual(window.curve_drag.is_moving(), taken)
        return at

    def release(self, window, at: QPoint, keys=NO_KEY) -> None:
        self.send(window, QEvent.Type.MouseButtonRelease, at, LEFT, Qt.MouseButton.NoButton, keys)
        settle(10)

    def of_view(self, window, way: QPoint) -> QPointF:
        """A way of the mouse in the units of the view."""
        view = window.plot_widget.getViewBox()
        return view.mapSceneToView(QPointF(way)) - view.mapSceneToView(QPointF(0.0, 0.0))


class HoldTests(HoldCase):
    def test_the_curve_goes_with_the_mouse(self) -> None:
        window = self.opened()
        text, before = window.profile_values_text(), _curves_of(window.plot_widget.getPlotItem())
        ranges = window.plot_widget.getViewBox().viewRange()
        at = self.hold(window, "dropped:0", ENERGY[90], CO[90])
        self.assertTrue(window.curve_drag.readout.isVisible())
        way = QPoint(37, -52)
        self.move_to(window, at + way / 2)
        self.move_to(window, at + way)
        view, place = self.of_view(window, way), window.place_of_curve("dropped:0")
        self.assertAlmostEqual(place.x_offset, view.x())
        self.assertAlmostEqual(place.y_offset, view.y())
        self.assertEqual((place.x_multiplier, place.y_multiplier), (1.0, 1.0))
        self.assertEqual(window.place_of_curve("main"), AS_IT_IS)
        self.release(window, at + way)
        self.assertFalse(window.curve_drag.is_moving() or window.curve_drag.readout.isVisible())
        self.assertIn("Co_plus is drawn moved up by", window.place_note.text())
        # The data, the view and the marquee are as they were.
        self.assertEqual(window.profile_values_text(), text)
        for one, other in zip(_curves_of(window.plot_widget.getPlotItem()), before):
            np.testing.assert_array_equal(one[2], other[2])
        np.testing.assert_allclose(window.plot_widget.getViewBox().viewRange(), ranges)
        self.assertIsNone(window.plot_widget.marquee.marquee())
        # The next drag and the next click are as always.
        QTest.mouseClick(window.plot_widget.viewport(), LEFT, pos=at)
        settle(10)
        self.assertFalse(window.curve_drag.is_moving())

    def test_undo_and_remove_offset(self) -> None:
        window = self.opened()
        at = self.hold(window, "main", ENERGY[40], FE[40])
        self.move_to(window, at + QPoint(0, -40))
        self.release(window, at + QPoint(0, -40))
        placed = window.place_of_curve("main")
        self.assertNotEqual(placed, AS_IT_IS)
        window.activateWindow()
        window.plot_widget.setFocus()
        QTest.keyClick(window.plot_widget, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
        self.assertEqual(window.place_of_curve("main"), AS_IT_IS)
        styled(window, "main", place=placed)
        settle(10)
        look, entry = window.graph_look, None
        for on_curve in (False, True):
            if on_curve:
                spot = on_screen(look, drawn_at(window, "main", ENERGY[40] + placed.x_offset, FE[40] + placed.y_offset))
                QTest.mouseClick(window.plot_widget.viewport(), Qt.MouseButton.RightButton, pos=spot)
                settle(20)
                menu = QApplication.activePopupWidget()
            else:
                menu = graph_menu(look)
            entry = next(action for action in menu.actions() if action.text() == "Remove Offset")
            self.assertEqual(entry.isVisible(), on_curve)
            if not on_curve:
                menu.close()
        QTest.mouseClick(menu, LEFT, pos=menu.actionGeometry(entry).center())
        settle(10)
        self.assertEqual(window.place_of_curve("main"), AS_IT_IS)
        self.assertTrue(window.plot_widget.marquee.previous_view())
        self.assertEqual(window.place_of_curve("main"), placed)

    def test_shift_goes_straight_and_escape_puts_back(self) -> None:
        window = self.opened()
        at = self.hold(window, "main", ENERGY[40], FE[40])
        self.move_to(window, at + QPoint(9, -50), SHIFT)
        place = window.place_of_curve("main")
        self.assertEqual(place.x_offset, 0.0)
        self.assertGreater(place.y_offset, 0.0)
        self.move_to(window, at + QPoint(60, -10), SHIFT)
        place = window.place_of_curve("main")
        self.assertEqual(place.y_offset, 0.0)
        self.assertGreater(place.x_offset, 0.0)
        QTest.keyClick(window.plot_widget.viewport(), Qt.Key.Key_Escape)
        self.assertEqual(window.place_of_curve("main"), AS_IT_IS)
        self.assertFalse(window.curve_drag.is_moving())
        self.move_to(window, at + QPoint(90, -90))  # the button is still down
        self.release(window, at + QPoint(90, -90))
        self.assertEqual(window.place_of_curve("main"), AS_IT_IS)
        self.assertIsNone(window.plot_widget.marquee.marquee())
        self.assertFalse(window.plot_widget.marquee.has_history() and window.plot_widget.marquee.last_step() == "Curve Move")

    def test_option_changes_the_multiplier_about_cursor_a(self) -> None:
        for with_cursor in (False, True):
            window = self.opened()
            fixed = 0.0
            if with_cursor:
                info_cursor_for(window).toggle()
                settle(20)
                cursor = info_cursor_for(window).cursors.cursors["A"]
                cursor.point = 60
                fixed = FE[60]
            at = self.hold(window, "main", ENERGY[30], FE[30])
            height = window.plot_widget.getViewBox().sceneBoundingRect().height()
            self.move_to(window, at + QPoint(0, -30), ALT)
            place = window.place_of_curve("main")
            self.assertAlmostEqual(place.y_multiplier, 2.0 ** (120.0 / height), places=6)
            self.assertAlmostEqual(place.y_multiplier * fixed + place.y_offset, fixed, places=9)
            self.move_to(window, at + QPoint(0, 30), ALT)
            self.assertLess(window.place_of_curve("main").y_multiplier, 1.0)
            self.release(window, at + QPoint(0, 30), ALT)

    def test_on_log_axes_it_is_a_factor_and_keeps_the_shape(self) -> None:
        window = self.opened((True, True))
        styled(window, "main", place=CurvePlace(y_offset=0.5))
        before = window.curve.getData()
        at = self.hold(window, "main", ENERGY[30], FE[30] + 0.5)
        way = QPoint(20, -45)
        self.move_to(window, at + way)
        view = self.of_view(window, way)
        self.release(window, at + way)
        place = window.place_of_curve("main")
        self.assertAlmostEqual(place.y_multiplier, 10.0 ** view.y())
        self.assertAlmostEqual(place.y_offset, 0.5 * 10.0 ** view.y())
        np.testing.assert_allclose(window.curve.getData()[1] - before[1], view.y(), rtol=1e-9)
        np.testing.assert_allclose(window.curve.getData()[0] - before[0], view.x(), rtol=1e-7)
        drawn = curve_on_axes(window.curve)[1]
        np.testing.assert_allclose(drawn, place.y_multiplier * FE + place.y_offset)

    def test_a_short_press_and_an_early_move_are_what_they_were(self) -> None:
        window = self.opened()
        at = on_screen(window.graph_look, drawn_at(window, "main", ENERGY[40], FE[40]))
        # A marquee that begins on the curve.
        self.send(window, QEvent.Type.MouseButtonPress, at, LEFT, LEFT)
        for step in range(1, 9):
            self.move_to(window, at + QPoint(10, 8) * step)
            QTest.qWait(12)
        self.release(window, at + QPoint(80, 64))
        self.assertIsNotNone(window.plot_widget.marquee.marquee())
        window.plot_widget.marquee.clear_marquee()
        # A short click.
        QTest.mouseClick(window.plot_widget.viewport(), LEFT, pos=at)
        QTest.qWait(700)
        self.assertFalse(window.curve_drag.is_moving())
        # A hold beside the curves.
        empty = on_screen(window.graph_look, drawn_at(window, "main", ENERGY[75], 1.85))
        self.send(window, QEvent.Type.MouseMove, empty, Qt.MouseButton.NoButton, Qt.MouseButton.NoButton)
        self.send(window, QEvent.Type.MouseButtonPress, empty, LEFT, LEFT)
        QTest.qWait(700)
        self.assertFalse(window.curve_drag.is_moving())
        self.release(window, empty)
        self.assertEqual(window.place_of_curve("main"), AS_IT_IS)

    def test_a_cursor_and_the_drawing_tools_come_first(self) -> None:
        window = self.opened()
        info_cursor_for(window).toggle()
        settle(20)
        cursor = info_cursor_for(window).cursors.cursors["A"]
        at = cursor.target.pos()
        self.hold(window, "main", at.x(), at.y(), taken=False)
        self.release(window, QPoint(0, 0))
        info_cursor_for(window).toggle()
        window.graph_look.drawing.set_active(True)
        self.hold(window, "main", ENERGY[40], FE[40], taken=False)


class FormulaTests(unittest.TestCase):
    def test_moved_and_stretched(self) -> None:
        rng, data = np.random.default_rng(2), np.linspace(0.5, 7.0, 9)
        for turn in range(50):
            place = CurvePlace(*rng.uniform(0.1, 5.0, 4))
            dx, dy = rng.uniform(-0.5, 0.5, 2)
            logs = bool(turn % 2), bool(turn % 3)
            x, y = place.on_axes(data, data)
            new_x, new_y = moved(place, dx, dy, logs).on_axes(data, data)
            np.testing.assert_allclose(new_x, x * 10.0**dx if logs[0] else x + dx)
            np.testing.assert_allclose(new_y, y * 10.0**dy if logs[1] else y + dy)
            about = float(rng.uniform(-3, 3))
            other = stretched(place, 1.7, about)
            self.assertAlmostEqual(other.y_multiplier, 1.7 * place.y_multiplier)
            self.assertAlmostEqual(float(other.on_axes(0.0, about)[1]), float(place.on_axes(0.0, about)[1]))


if __name__ == "__main__":
    unittest.main()
