"""The right axis of a graph: curves with other values beside those at the
left. Whatever axis a curve is on, its numbers stay those of its data."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt6.QtGui import QMouseEvent, QWheelEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from pyathina.graph_dialogs import _curves_of, _draw_average
from pyathina.info_cursor import info_cursor_for
from pyathina.plot_marquee import WHEEL_HISTORY_GAP_S
from pyathina.profile_style import CurvePlace
from tests.settled import settle
from tests.test_axis_dialog import CO, ENERGY, FE, choose_side, double_click, drawn_numbers, graph_menu, numbers_place, on_screen
from tests.test_axis_dialog import type_in as type_axis
from tests.test_curve_drag import HoldCase
from tests.test_curves_dialog import pick, styled, take, type_in

LEFT, RIGHT = Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton
NO_BUTTON, NO_KEY = Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier
XMCD = 1000.0 * (CO - CO.mean())


def in_scene(window, target: str, x: float, y: float) -> QPointF:
    """Where numbers of the axes of a curve are."""
    log = window._profile_graph_curve_for_target(target).opts["logMode"]
    return window.view_of_curve(target).mapViewToScene(
        QPointF(*(float(np.log10(value)) if on else float(value) for value, on in zip((x, y), log)))
    )


class RightCase(HoldCase):
    def two(self, moved: bool = True):
        """Fe at the left, and a curve a thousand times as high."""
        window = self.saved()
        window.add_dropped_profile("m", "Fe_xmcd", ENERGY, XMCD, unit="eV", y_label="XMCD (arb. units)")
        window.remove_dropped_profile(0)
        window.autoscale()
        if moved:
            window.move_to_axis(["dropped:0"], "right")
        settle(40)
        return window

    def ranges(self, window) -> tuple:
        main, right = window.plot_widget.getViewBox(), window.right_axis.view
        return (*(tuple(ends) for ends in main.viewRange()), tuple(right.viewRange()[1]))

    def menu_entry(self, window, scene_pos, text: str) -> None:
        QTest.mouseClick(window.plot_widget.viewport(), RIGHT, pos=on_screen(window.graph_look, scene_pos))
        settle(30)
        menu = QApplication.activePopupWidget()
        entry = next(action for action in menu.actions() if action.text() == text)
        self.assertTrue(entry.isVisible())
        QTest.mouseClick(menu, LEFT, pos=menu.actionGeometry(entry).center())
        settle(40)

    def drag(self, window, start, end, button=LEFT, keys=NO_KEY) -> None:
        self.send(window, QEvent.Type.MouseMove, start, NO_BUTTON, NO_BUTTON, keys)
        self.send(window, QEvent.Type.MouseButtonPress, start, button, button, keys)
        for part in (0.3, 0.6, 1.0):
            at = QPoint(round(start.x() + part * (end.x() - start.x())), round(start.y() + part * (end.y() - start.y())))
            QTest.qWait(25)
            self.send(window, QEvent.Type.MouseMove, at, NO_BUTTON, button, keys)
        self.send(window, QEvent.Type.MouseButtonRelease, end, button, NO_BUTTON, keys)
        settle(20)

    def wheel(self, window, scene_pos) -> None:
        port = window.plot_widget.viewport()
        at = QPointF(on_screen(window.graph_look, scene_pos))
        QApplication.sendEvent(port, QWheelEvent(
            at, QPointF(port.mapToGlobal(at.toPoint())), QPoint(0, 0), QPoint(0, 240), NO_BUTTON, NO_KEY,
            Qt.ScrollPhase.NoScrollPhase, False,
        ))
        settle(20)


class AxisTests(RightCase):
    def test_a_curve_moves_by_its_menu(self) -> None:
        window = self.two(moved=False)
        plot = window.plot_widget.getPlotItem()
        self.assertEqual(window.graph_look.axis_names(), ["bottom", "left"])
        text = window.profile_values_text()
        menu = graph_menu(window.graph_look)
        self.assertFalse([one for one in menu.actions() if one.text().startswith("Move to")])
        menu.close()
        self.menu_entry(window, in_scene(window, "dropped:0", ENERGY[90], XMCD[90]), "Move to Right Axis")
        self.assertEqual(window.graph_look.axis_names(), ["bottom", "left", "right"])
        self.assertTrue(plot.getAxis("right").isVisible() and plot.getAxis("left").isVisible())
        across, up, right = self.ranges(window)
        # Each axis shows all of its own curves, and the numbers are theirs.
        self.assertTrue(up[0] < FE.min() and FE.max() < up[1] < 2 * FE.max())
        self.assertTrue(right[0] < XMCD.min() and XMCD.max() < right[1] < 2 * XMCD.max())
        self.assertEqual(window.graph_look.usual("right"), "XMCD (arb. units)")
        self.assertEqual(window.graph_look.usual("left"), "Mean value")
        self.assertTrue(drawn_numbers(plot.getAxis("right")))
        self.assertEqual(window.profile_values_text(), text)
        self.assertEqual(window.curves_of_graph()[1].axis, "right")
        # And back: the axis goes with its last curve.
        self.menu_entry(window, in_scene(window, "dropped:0", ENERGY[90], XMCD[90]), "Move to Left Axis")
        self.assertEqual(window.graph_look.axis_names(), ["bottom", "left"])
        self.assertFalse(plot.getAxis("right").isVisible())
        self.assertGreater(self.ranges(window)[1][1], XMCD.max())

    def test_the_row_axis_of_the_curves_window(self) -> None:
        window, dialog = self.open(self.two(moved=False))
        pick(dialog, 1)
        take(dialog.cmb_axis, "right")
        self.assertEqual(window.axis_of("dropped:0"), "right")
        self.assertEqual([dialog.list.item(number).text() for number in range(2)], ["Fe_plus", "Fe_xmcd (right)"])
        self.assertEqual(dialog.cmb_axis.currentText(), "Right")
        type_in(dialog, "y_offset", "20")
        self.assertEqual(window.place_of_curve("dropped:0").y_offset, 20.0)
        pick(dialog, 0)
        self.assertEqual(dialog.cmb_axis.currentText(), "Left")

    def test_the_axis_goes_when_its_curve_is_removed_and_stays_when_hidden(self) -> None:
        window = self.two()
        right = self.ranges(window)[2]
        window.show_curves(["dropped:0"], False)
        self.assertIn("right", window.graph_look.axis_names())
        window.autoscale()
        self.assertEqual(self.ranges(window)[2], right)  # nothing to show there
        window.show_curves(["dropped:0"], True)
        window.remove_dropped_profile(0)
        self.assertEqual(window.graph_look.axis_names(), ["bottom", "left"])

    def test_without_a_curve_at_the_left(self) -> None:
        window = self.two()
        look, plot = window.graph_look, window.plot_widget.getPlotItem()
        look.set("left", "title", "typed")
        look.set("left", "reverse", True)
        look.set("left", "to", 0.0)
        typed = look.typed("left")
        window.move_to_axis(["main"], "right")
        settle(30)
        self.assertEqual(look.axis_names(), ["bottom", "right"])
        self.assertFalse(plot.getAxis("left").isVisible())
        across, up, right = self.ranges(window)
        self.assertEqual(up, right)
        self.assertTrue(right[0] < XMCD.min() and right[1] > XMCD.max())
        self.assertFalse(plot.vb.yInverted())
        self.assertEqual(look.usual("right"), "Mean value")  # of the first one on it
        # A zoom in the plot, and code that sets the range of the graph.
        self.drag(window, *(on_screen(look, in_scene(window, "main", *at)) for at in ((705.0, -50.0), (712.0, 50.0))), RIGHT)
        np.testing.assert_allclose(*self.ranges(window)[1:])
        plot.vb.setYRange(0.0, 7.0, padding=0.0)
        self.assertEqual(self.ranges(window)[2], (0.0, 7.0))
        # A free cursor reads the axis that is there.
        cursors = self.cursors_of(window)
        cursor = cursors.cursors["A"]
        cursor.free = True
        cursor.target.setPos(QPointF(710.0, 3.5))
        cursor.refresh()
        self.assertAlmostEqual(cursor.values()["y"], 3.5, places=3)
        window.move_to_axis(["main"], "left")
        settle(30)
        self.assertEqual(look.axis_names(), ["bottom", "left", "right"])
        self.assertEqual((look.typed("left"), typed["title"], typed["reverse"]), (typed, "typed", True))
        self.assertEqual(self.ranges(window)[1][0], 0.0)
        self.assertTrue(plot.vb.yInverted())
        self.assertFalse(window.right_axis.view.yInverted())

    def cursors_of(self, window):
        cursor = info_cursor_for(window)
        cursor.show()
        settle(20)
        return cursor.cursors


class MouseTests(RightCase):
    def assert_shows(self, window, ranges) -> None:
        """(pyqtgraph's margins know the width of the lines at the zoom before.)"""
        for now, was in zip(self.ranges(window), ranges):
            np.testing.assert_allclose(now, was, atol=0.01 * (was[1] - was[0]))

    def test_the_plot_moves_and_zooms_both_and_an_axis_only_itself(self) -> None:
        window = self.two()
        look, view, right = window.graph_look, window.plot_widget.getViewBox(), window.right_axis.view
        whole = self.ranges(window)
        box = view.sceneBoundingRect()
        places = [(window, "main", 720.0, 1.4), (window, "dropped:0", 720.0, 40.0)]
        before = [in_scene(*place) for place in places]
        start, way = on_screen(look, QPointF(box.left() + 0.8 * box.width(), box.top() + 0.5 * box.height())), QPoint(-30, 44)
        self.drag(window, start, start + way, Qt.MouseButton.MiddleButton)
        for place, was in zip(places, before):
            self.assertLess((in_scene(*place) - was - QPointF(way)).manhattanLength(), 1.5)
        self.assertTrue(window.plot_widget.marquee.previous_view())
        self.assert_shows(window, whole)

        self.wheel(window, box.center())
        zoomed = self.ranges(window)
        self.assertTrue(all(now[1] - now[0] < 0.95 * (was[1] - was[0]) for now, was in zip(zoomed, whole)))
        parts = [
            [(end - low) / (high - low) for end in now] for now, (low, high) in zip(zoomed[1:], whole[1:])
        ]
        np.testing.assert_allclose(*parts, atol=1e-9)  # the same part of both
        window.plot_widget.marquee.autoscale()
        self.assert_shows(window, whole)

        before = self.ranges(window)
        QTest.qWait(round(1100 * WHEEL_HISTORY_GAP_S))  # (turns that follow each other are one step back)
        beside = window.plot_widget.getPlotItem().getAxis("right").sceneBoundingRect()
        self.wheel(window, QPointF(beside.left() + 0.5 * beside.width(), box.center().y()))
        now = self.ranges(window)
        self.assertEqual(now[:2], before[:2])
        self.assertLess(now[2][1] - now[2][0], 0.95 * (whole[2][1] - whole[2][0]))
        self.assertTrue(window.plot_widget.marquee.previous_view())
        self.assert_shows(window, whole)
        beside = window.plot_widget.getPlotItem().getAxis("left").sceneBoundingRect()
        self.wheel(window, QPointF(beside.left() + 0.5 * beside.width(), box.center().y()))
        now = self.ranges(window)
        np.testing.assert_allclose((now[0], now[2]), (before[0], before[2]))
        self.assertLess(now[1][1] - now[1][0], 0.95 * (whole[1][1] - whole[1][0]))
        window.activateWindow()
        window.plot_widget.setFocus()
        QTest.keyClick(window.plot_widget, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
        settle(20)
        self.assert_shows(window, whole)
        self.assertIs(right.parentItem(), view)

    def test_a_marquee_zooms_both(self) -> None:
        window = self.two()
        window.graph_look.set("right", "reverse", True)
        settle(20)
        marquee = window.plot_widget.marquee
        corners = [QPointF(707.0, 1.1), QPointF(717.0, 1.7)]
        view = window.plot_widget.getViewBox()
        ends = [view.mapViewToScene(corner) for corner in corners]
        at_right = sorted(window.right_axis.view.mapSceneToView(end).y() for end in ends)
        self.drag(window, *(on_screen(window.graph_look, end) for end in ends))
        self.assertIsNotNone(marquee.marquee())
        marquee.expand()
        settle(20)
        across, up, right = self.ranges(window)
        np.testing.assert_allclose(up, (1.1, 1.7), atol=0.02)
        np.testing.assert_allclose(right, at_right, atol=0.02 * np.ptp(at_right) * 3)

    def test_the_curve_held_moves_by_its_own_axis(self) -> None:
        window = self.two()
        at = on_screen(window.graph_look, in_scene(window, "dropped:0", ENERGY[90], XMCD[90]))
        self.send(window, QEvent.Type.MouseMove, at, NO_BUTTON, NO_BUTTON)
        self.send(window, QEvent.Type.MouseButtonPress, at, LEFT, LEFT)
        for _ in range(300):
            if window.curve_drag.is_moving():
                break
            QTest.qWait(10)
        height = window.right_axis.view
        wanted = 60.0 * (height.viewRange()[1][1] - height.viewRange()[1][0]) / height.rect().height()
        self.move_to(window, at + QPoint(0, -60))
        self.release(window, at + QPoint(0, -60))
        self.assertAlmostEqual(window.place_of_curve("dropped:0").y_offset / wanted, 1.0, places=2)
        self.assertEqual(window.place_of_curve("main"), CurvePlace())


class AxisDialogTests(RightCase):
    def test_its_own_title_range_log_and_way(self) -> None:
        window = self.two(moved=False)
        look = window.graph_look
        look.open_dialog("left")
        dialog = look.dialog
        listed = lambda: [dialog.cmb_axis.itemText(number) for number in range(dialog.cmb_axis.count())]  # noqa: E731
        self.assertEqual(listed(), ["Bottom", "Left", "All"])
        window.move_to_axis(["dropped:0"], "right")
        settle(30)
        self.assertEqual((listed(), dialog.axis), (["Bottom", "Left", "Right", "All"], "left"))
        left = self.ranges(window)[:2]
        look.open_dialog("right")
        self.assertEqual(dialog.edits["title"].text(), "XMCD (arb. units)")
        self.assertEqual(dialog.units[0].text(), "arb. units")
        type_axis(dialog, "title", "typed")
        type_axis(dialog, "from", "-500")
        type_axis(dialog, "to", "500")
        self.assertEqual(self.ranges(window)[2], (-500.0, 500.0))
        self.assertEqual(self.ranges(window)[:2], left)
        look.set_range("right", -500.0, 500.0, True)
        self.assertTrue(window.right_axis.view.yInverted())
        self.assertFalse(window.plot_widget.getViewBox().yInverted())
        window.autoscale()
        self.assertEqual(self.ranges(window)[2], (-500.0, 500.0))
        self.assertEqual(look.axes["right"].label.toPlainText().strip(), "typed")
        self.assertIn("right title", look.texts())
        # Kept while no curve is there.
        window.move_to_axis(["dropped:0"], "left")
        self.assertEqual(listed(), ["Bottom", "Left", "All"])
        window.move_to_axis(["dropped:0"], "right")
        settle(20)
        self.assertEqual(self.ranges(window)[2], (-500.0, 500.0))
        double_click(look, look.axes["right"].label.sceneBoundingRect().center())
        self.assertIsNotNone(look.editor)
        look.editor.end(keep=False)

    def test_the_window_opens_for_one_that_came_while_it_was_closed(self) -> None:
        """It was opened for Bottom. All is for the axes that were there."""
        window = self.two(moved=False)
        look = window.graph_look
        look.open_dialog("bottom")
        choose_side(look.dialog, "All", look.dialog.cmb_axis)
        type_axis(look.dialog, "decimals", "2")
        look.dialog.close()
        window.move_to_axis(["dropped:0"], "right")
        settle(40)
        look.open_dialog("right")
        self.assertEqual(look.dialog.axis, "right")
        self.assertEqual(look.axes["right"].own, {})

    def test_log_of_one_axis(self) -> None:
        window = self.two()
        window.right_axis.set_log(True)
        settle(40)
        self.assertEqual(window.curve.opts["logMode"][1], False)
        self.assertEqual(window._dropped_profiles[0]["curve"].opts["logMode"][1], True)
        seen = XMCD[XMCD > 0]
        low, high = self.ranges(window)[2]
        self.assertTrue(low < np.log10(seen.min()) and np.log10(seen.max()) < high < np.log10(seen.max()) + 1)
        # Both go along with a log axis of x, and the one at the left stays alone.
        ctrl = window.plot_widget.getPlotItem().ctrl
        ctrl.logXCheck.setChecked(True)
        ctrl.logYCheck.setChecked(True)
        window.right_axis.set_log(False)
        settle(20)
        self.assertEqual(
            [tuple(map(bool, one.opts["logMode"])) for one in (window.curve, window._dropped_profiles[0]["curve"])],
            [(True, True), (True, False)],
        )

    def test_a_double_click_on_its_numbers(self) -> None:
        window = self.two()
        look = window.graph_look
        axis, view = look.axes["right"].sceneBoundingRect(), look.plot.vb.sceneBoundingRect()
        double_click(look, QPointF(view.right() + 14, axis.center().y() + 5))
        self.assertEqual(look.dialog.axis, "right")
        double_click(look, numbers_place(look, "left"))
        self.assertEqual(look.dialog.axis, "left")


class NumbersTests(RightCase):
    def test_drawn_at_its_place_and_read_as_the_data(self) -> None:
        """Made-up curves on both axes, log or not, moved and multiplied:
        each point is drawn at multiplier × data + offset of its own axis, and
        all that gives numbers gives those of the data."""
        rng = np.random.default_rng(5)
        for case in range(12):
            window = self.saved()
            window.clear_dropped_profiles()
            x = np.linspace(700.0, 730.0, 61)[:: rng.choice([1, -1])]
            data = {}
            for number in range(3):
                y = 10.0 ** rng.uniform(-3, 4) * (1.5 + np.sin(x / rng.uniform(1, 5)))
                y[rng.integers(0, 61, 4)] = np.nan
                window.add_dropped_profile(f"c{number}", f"c{number}", x, y, unit="eV")
                data[f"dropped:{number}"] = y
            text, curves = window.profile_values_text(), _curves_of(window.plot_widget.getPlotItem())
            numbers = window._operation_profile_data()
            log = [bool(one) for one in rng.integers(0, 2, 3)]
            ctrl = window.plot_widget.getPlotItem().ctrl
            ctrl.logXCheck.setChecked(log[0])
            ctrl.logYCheck.setChecked(log[1])
            for number, target in enumerate(data):
                scale = np.nanmax(data[target])
                place = CurvePlace(rng.uniform(0, 3), rng.uniform(0, 1) * scale, 1.0, rng.uniform(0.5, 3))
                styled(window, target, axis="right" if number else "left", place=place)
            window.right_axis.set_log(log[2])
            if rng.integers(0, 2):
                window.graph_look.set("right", "reverse", True)
            window.autoscale()
            settle(20)
            box = window.plot_widget.getViewBox().sceneBoundingRect().adjusted(-1, -1, 1, 1)
            for target, y in data.items():
                with self.subTest(case=case, target=target, log=log):
                    place, item = window.place_of_curve(target), window._profile_graph_curve_for_target(target)
                    drawn = np.column_stack(item.getData())
                    for point in (3, 17, 40):
                        if np.isnan(y[point]):
                            continue
                        wanted = in_scene(window, target, x[point] + place.x_offset, place.y_multiplier * y[point] + place.y_offset)
                        self.assertLess((item.mapToScene(QPointF(*drawn[point])) - wanted).manhattanLength(), 0.01)
                        self.assertTrue(box.contains(wanted))
            self.assertEqual(window.profile_values_text(), text)
            for now, was in zip(_curves_of(window.plot_widget.getPlotItem()), curves):
                self.assertEqual(now[0], was[0])
                np.testing.assert_array_equal(now[1:], was[1:])
            for now, was in zip(window._operation_profile_data()[2], numbers[2]):
                np.testing.assert_array_equal(now[2], was[2])
            cursor = info_cursor_for(window)
            cursor.show()
            settle(10)
            for curve in cursor.cursors.curves():
                if curve.name not in ("c0", "c1", "c2"):
                    continue
                cursor._put_on(curve, 17)
                cursor.refresh()
                y = data[f"dropped:{curve.name[1]}"]
                if np.isfinite(y[17]):
                    np.testing.assert_allclose([cursor.values()["x"], cursor.values()["y"]], [x[17], y[17]], rtol=1e-12)
                    self.assertEqual(cursor.point, 17)
                self.assertEqual(curve.view is None, curve.name == "c0")

    def test_show_as_is_for_both_and_the_average_for_one_axis(self) -> None:
        window = self.two()
        window.add_dropped_profile("co", "Co_plus", ENERGY, CO, unit="eV")
        plot = window.plot_widget.getPlotItem()
        plot.ctrl.averageGroup.setChecked(True)
        _draw_average(plot)
        line = plot.avgCurves[()][1]
        np.testing.assert_allclose(line.getOriginalDataset()[1], (FE + CO) / 2)
        plot.ctrl.averageGroup.setChecked(False)
        plot.ctrl.derivativeCheck.setChecked(True)
        settle(20)
        drawn = window._dropped_profiles[0]["curve"].getData()[1]
        np.testing.assert_allclose(drawn, np.diff(XMCD) / np.diff(ENERGY))
        low, high = self.ranges(window)[2]
        self.assertTrue(low <= drawn.min() and drawn.max() <= high < 3 * drawn.max())

    def test_compare_is_a_curve_at_the_right_axis(self) -> None:
        for window in (self.line(), self.z()):
            x, other = np.asarray(window._x), 1000.0 * np.asarray(window._y)
            window.chk_compare_profile.setChecked(True)
            if hasattr(window, "set_current_value"):
                window.set_comparison_profile(other, x, label="Co")
            else:
                window.set_comparison_profile(x, other, label="Co")
            settle(30)
            self.assertEqual(window.graph_look.axis_names(), ["bottom", "left", "right"])
            self.assertEqual(window.graph_look.usual("right"), "Co")
            window.move_to_axis(["comparison"], "left")
            settle(20)
            self.assertEqual(window.graph_look.axis_names(), ["bottom", "left"])
            self.assertGreater(window.plot_widget.viewRange()[1][1], other.max())
            window.move_to_axis(["comparison"], "right")
            window.chk_compare_profile.setChecked(False)
            settle(20)
            self.assertEqual(window.graph_look.axis_names(), ["bottom", "left"])
            self.assertFalse(window.comparison_curve.isVisible())


if __name__ == "__main__":
    unittest.main()
