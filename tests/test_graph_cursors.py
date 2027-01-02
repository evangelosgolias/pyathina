"""Cursors A to D on graphs of curves (⌘I): on a curve, free, in pairs."""

from __future__ import annotations

import math
import os
import random
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import app_settings, use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QPoint, QPointF, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QSpinBox

from pyathina import graph_cursors, graph_dialogs, image_cursors
from pyathina.figure_clipboard import displayed_picture
from pyathina.info_cursor import info_cursor_for
from pyathina.lineprofile import LineProfileWindow
from pyathina.plot_options import curve_drawn
from pyathina.profileviewer import SavedProfileWindow
from pyathina.xpsprofile import XPSProfileWindow
from tests.cursor_hands import LEFT, NO_KEY, SHIFT, CursorHands
from tests.qt_cleanup import dispose
from tests.test_axis_dialog import GraphCase

ENERGY = np.linspace(700.0, 730.0, 301)


def peak(x, height: float, at: float = 708.0) -> np.ndarray:
    return 1000.0 + height / (1.0 + ((np.asarray(x) - at) / 1.5) ** 2)


class GraphCursorsCase(CursorHands, unittest.TestCase):
    def setUp(self) -> None:
        self.app = QApplication.instance() or QApplication([])
        graph_dialogs.install()
        self.windows: list = []
        # An error in a slot of Qt stops no test by itself.
        self.errors: list = []
        hook = patch("sys.excepthook", lambda *error: self.errors.append(error[1]))
        hook.start()
        self.addCleanup(hook.stop)
        for key in (graph_cursors.GraphCursors.look_key, image_cursors.LOOK_KEY):
            app_settings().remove(key)
            self.addCleanup(app_settings().remove, key)

    def tearDown(self) -> None:
        for window in self.windows:
            dispose(window)
        self.assertEqual(self.errors, [])

    def show(self, window, size=(700, 560)) -> None:
        self.windows.append(window)
        self.window = window
        window.resize(*size)
        window.show()
        self.settle()
        end = time.monotonic() + 10.0
        while QApplication.activeWindow() is not window and time.monotonic() < end:
            QTest.qWait(10)
            window.activateWindow()
        cursor = info_cursor_for(window)
        cursor.toggle()
        self.cursors, self.viewer = cursor.cursors, window.plot_widget
        self.settle()

    def open(self, x=ENERGY, y=None, *others, size=(700, 560)) -> None:
        """A saved profile, with more curves (name, x, y)."""
        x = np.asarray(x, dtype=float)
        window = SavedProfileWindow(
            "fe", "Fe", x, peak(x, 3000.0) if y is None else y, x_label="Photon energy (eV)", y_label="Mean (counts)",
            profile_type="z profile", source_name="Fe", x_unit="eV",
        )
        for name, other_x, other_y in others:
            window.add_dropped_profile(name, name, other_x, other_y, unit="eV")
        self.show(window, size)

    def open_two(self, **kwargs) -> None:
        """A high and a low peak."""
        self.low = peak(ENERGY, 800.0, 715.0)
        self.open(ENERGY, None, ("Co", ENERGY, self.low), **kwargs)

    def curve(self, letter: str):
        """The number of the curve a cursor is on; None: free."""
        cursor = self.cursors.cursors[letter]
        items = [one.item for one in self.window._info_cursor_curves() if not one.missing]
        return None if cursor.free else items.index(cursor._trace_item)

    def mark(self, letter: str) -> QPoint:
        """Where a cursor is drawn, in the viewport."""
        place = self.cursors.cursors[letter].target.pos()
        return self.at(place.x(), place.y())

    def take_from_list(self, letter: str, entry: str) -> None:
        """Pick an entry of the list with the keys, as it opens."""
        box = self.cursors.strip.rows[letter].cmb_trace
        box.showPopup()
        view = box.view()
        view.setCurrentIndex(view.model().index(box.findText(entry), 0))
        QTest.keyClick(view, Qt.Key.Key_Return)
        box.hidePopup()
        self.settle()

    def listed(self, letter: str) -> list[str]:
        box = self.cursors.strip.rows[letter].cmb_trace
        return [box.itemText(index) for index in range(box.count())]

    def state_of(self, letter: str) -> tuple:
        cursor = self.cursors.cursors[letter]
        return cursor._trace_item, None if cursor.free else cursor.point, tuple(cursor.values().values())

    def pair_text(self, letter: str) -> str:
        return self.cursors.strip.rows[letter].lbl_pair.text()

    def size_of_plot(self) -> tuple[float, float]:
        area = self.cursors.view_box.rect()
        return area.width(), area.height()

    def part_of_plot(self, letter: str) -> tuple[float, float]:
        """A cursor's place in the plot, from the left and from the top."""
        box, place = self.cursors.view_box, self.cursors.cursors[letter].target.pos()
        area, there = box.mapRectToScene(box.rect()), box.mapViewToScene(place)
        return (there.x() - area.left()) / area.width(), (there.y() - area.top()) / area.height()


class OnACurveTests(GraphCursorsCase):
    def test_the_strip_as_drawn(self) -> None:
        self.open_two()
        strip = self.cursors.strip
        self.assertEqual(self.cursors.placed(), "A")
        self.assertEqual(self.listed("A"), ["Fe", "Co", "", "Free"])
        self.type_in("A", "x", "708")
        row = strip.rows["A"]
        self.assertEqual(row.fields["x"].text(), "708")
        self.assertFalse(row.fields["y"].isVisible())
        self.assertTrue(row.shown_text().startswith("y 4000 counts"), row.shown_text())
        self.assertEqual(row.text(), "point 80  ·  Photon energy = 708 eV  ·  Mean = 4000 counts")
        self.assertFalse(strip.between.isVisible())
        for letter in "BCD":
            QTest.mouseClick(strip.letters[letter], LEFT)
            self.settle()
        self.assertTrue(strip.between.isVisible())  # the line between the pairs
        self.assertFalse(strip.rest.isVisible())
        QTest.mouseClick(strip.btn_close, LEFT)
        self.assertEqual(self.cursors.placed(), "")
        self.assertFalse(strip.isVisible())

    def test_typed_x_goes_to_the_nearest_point_or_the_end(self) -> None:
        self.open()
        self.type_in("A", "x", "712.34")
        self.assertEqual(self.cursors.cursors["A"].point, 123)
        self.assertEqual(self.cursors.strip.rows["A"].fields["x"].text(), "712.3")
        self.assertEqual(self.said(), "")
        self.type_in("A", "x", "800")
        self.assertEqual(self.cursors.cursors["A"].point, 300)
        self.assertEqual(self.said(), "x = 800 eV is outside the curve: cursor A is at its end, x = 730 eV.")
        self.type_in("A", "x", "much")
        self.assertEqual(self.said(), "Cursor A stays: x needs a number.")
        self.assertEqual(self.cursors.strip.rows["A"].fields["x"].text(), "730")
        self.cursors.view_box.setXRange(700.0, 710.0, padding=0.0)
        self.type_in("A", "x", "720")
        self.assertEqual(self.said(), "Cursor A is at x = 720 eV, outside the part of the graph that is shown.")

    def test_the_arrow_keys_move_the_one_used_last(self) -> None:
        self.open()
        self.type_in("A", "x", "705")  # ↵ gives the keys back to the cursors
        for key, held, point in (
            (Qt.Key.Key_Right, NO_KEY, 51), (Qt.Key.Key_Right, SHIFT, 61), (Qt.Key.Key_Left, NO_KEY, 60),
            (Qt.Key.Key_Up, NO_KEY, 60),
        ):
            QTest.keyClick(self.viewer, key, held)
            self.assertEqual(self.cursors.cursors["A"].point, point)
        QTest.mouseClick(self.cursors.strip.letters["B"], LEFT)
        self.settle()
        before = self.cursors.cursors["B"].point
        QTest.keyClick(self.viewer, Qt.Key.Key_Left)
        self.assertEqual((self.cursors.cursors["A"].point, self.cursors.cursors["B"].point), (60, before - 1))

    def test_a_dropped_letter_takes_the_nearest_curve(self) -> None:
        self.open_two()
        self.drag_letter("B", self.at(715.0, 1700.0))
        self.assertEqual((self.curve("B"), self.cursors.cursors["B"].point), (1, 150))
        self.drag_letter("C", self.at(708.0, 3800.0))
        self.assertEqual((self.curve("C"), self.cursors.cursors["C"].point), (0, 80))
        area = self.cursors.view_box.sceneBoundingRect()
        self.drag_letter("D", QPoint(int(area.right()) + 30, int(area.center().y())))  # not on the graph
        self.assertEqual(self.cursors.placed(), "ABC")

    def test_a_drag_stays_on_its_curve_and_takes_another_only_near_that(self) -> None:
        self.open_two()
        self.type_in("A", "x", "725")
        self.assertEqual(self.curve("A"), 0)
        # High above both curves: along its own.
        self.drag(self.mark("A"), self.at(715.0, 3500.0))
        self.assertEqual((self.curve("A"), self.cursors.cursors["A"].point), (0, 150))
        # To the top of the low peak, far from its own curve there.
        self.drag(self.mark("A"), self.at(715.0, 1800.0))
        self.assertEqual((self.curve("A"), self.cursors.cursors["A"].point), (1, 150))
        # Where the curves cross it stays on the one it is on.
        cross = int(np.argmin(np.abs(self.low - peak(ENERGY, 3000.0))[90:150])) + 90
        self.drag(self.mark("A"), self.at(ENERGY[cross], self.low[cross]))
        self.assertEqual((self.curve("A"), self.cursors.cursors["A"].point), (1, cross))

    def test_dragged_off_the_graph_it_goes_back_to_the_strip(self) -> None:
        self.open_two()
        area = self.cursors.view_box.sceneBoundingRect()
        self.drag(self.mark("A"), QPoint(int(area.center().x()), int(area.top()) - 30))
        self.assertEqual(self.cursors.placed(), "")
        self.assertTrue(self.cursors.strip.isVisible())
        self.assertTrue(self.cursors.strip.letters["A"].isVisible())

    def test_the_list_keeps_the_place_and_says_typed_names(self) -> None:
        self.open_two()
        self.type_in("A", "x", "712")
        self.take_from_list("A", "Co")
        self.assertEqual((self.curve("A"), self.cursors.cursors["A"].point), (1, 120))
        self.assertAlmostEqual(self.cursors.cursors["A"].values()["y"], self.low[120])
        look = self.window.graph_look
        key = next(key for curve, key, _usual in look.rows if curve is self.window._dropped_profiles[0]["curve"])
        look.names[key] = "Co L_{3} \\sigma^{-}"
        look.changed.emit()
        self.settle()
        self.assertEqual(self.listed("A"), ["Fe", "Co L3 σ−", "", "Free"])
        self.assertEqual(self.cursors.strip.rows["A"].cmb_trace.currentText(), "Co L3 σ−")

    def test_readings_are_the_numbers_of_the_curves(self) -> None:
        rng = np.random.default_rng(3)
        loop = np.concatenate([np.linspace(-1, 1, 41), np.linspace(1, -1, 41)])
        data = {
            "falling": ENERGY[::-1].copy(),
            "uneven": np.sort(700 + 30 * rng.random(60)),
            "in turns": loop,
            "one point": np.array([705.0]),
        }
        for name, x in data.items():
            y = rng.normal(size=x.size) * 100.0
            if x.size > 20:
                y[7] = np.nan
            with self.subTest(name):
                self.open(x, y)
                cursor = self.cursors.cursors["A"]
                for _ in range(12):
                    point = rng.integers(x.size)
                    self.type_in("A", "x", repr(float(x[point])))
                    values = cursor.values()
                    self.assertEqual(values["x"], x[point])
                    np.testing.assert_equal(values["y"], y[values["point"]])
                    self.assertEqual(x[values["point"]], x[point])
                    self.assertEqual(cursor.target.isVisible(), bool(np.isfinite(values["y"])))
                # The mouse finds the point drawn there, and none that is not.
                for _ in range(8):
                    self.type_in("A", "x", repr(float(x[np.flatnonzero(np.isfinite(y))[0]])))
                    point = int(rng.choice(np.flatnonzero(np.isfinite(y))))
                    self.drag(self.mark("A"), self.at(x[point], y[point]))
                    self.assertTrue(cursor.target.isVisible())
                    off = self.mark("A") - self.at(x[point], y[point])
                    # (Along x, by the mouse's whole pixels; x in turns: on the screen.)
                    self.assertLessEqual(off.manhattanLength() if name == "in turns" else abs(off.x()), 4)

    def test_empty_graph_and_curves_that_go(self) -> None:
        self.open([], [])
        self.assertEqual(self.listed("A"), ["Free"])
        self.assertEqual(self.cursors.strip.rows["A"].text(), "No trace")
        self.choose("AB", "Free A")
        self.type_in("A", "x", "0.25")
        self.assertEqual(self.cursors.cursors["A"].values()["x"], 0.25)
        self.choose("AB", "Free A")
        self.assertEqual(self.cursors.strip.rows["A"].text(), "No trace")
        self.window.set_profile(ENERGY, peak(ENERGY, 3000.0))
        self.settle()
        self.assertEqual(self.curve("A"), 0)
        self.assertAlmostEqual(self.cursors.cursors["A"].values()["x"], 715.0, delta=0.11)
        # Its curve is taken away: the cursor goes along, and that is said.
        self.window.add_dropped_profile("co", "Co", ENERGY[::3] + 0.01, peak(ENERGY[::3], 500.0), unit="eV")
        self.settle()
        self.take_from_list("A", "Co")
        self.type_in("A", "x", "720")
        QTest.mouseClick(self.cursors.strip.letters["B"], LEFT)
        self.settle()
        self.window.remove_dropped_profile(0)
        self.settle()
        self.assertEqual(self.cursors.placed(), "B")
        self.assertEqual(self.said(), "Cursor A went with the curve that was taken out of the graph.")
        self.assertEqual(self.listed("B"), ["Fe", "", "Free"])


class FreeTests(GraphCursorsCase):
    def test_free_reads_the_axes_and_keeps_its_place_in_the_plot(self) -> None:
        self.open_two()
        self.take_from_list("A", "Free")
        row, cursor = self.cursors.strip.rows["A"], self.cursors.cursors["A"]
        self.assertTrue(cursor.free)
        self.assertTrue(row.fields["y"].isVisible())
        self.drag(self.mark("A"), self.at(712.0, 3000.0))
        self.assertAlmostEqual(cursor.values()["x"], 712.0, delta=0.1)
        self.assertAlmostEqual(cursor.values()["y"], 3000.0, delta=10.0)
        self.type_in("A", "x", "708.2")
        self.type_in("A", "y", "2050")
        self.assertEqual([field.text() for field in row.fields.values()], ["708.2", "2050"])
        self.assertIn("the cursor goes there", row.fields["x"].toolTip())
        self.assertEqual(row.shown_text(), "counts")
        self.assertEqual(row.text(), "free  ·  Photon energy = 708.2 eV  ·  Mean = 2050 counts")
        self.assertEqual(cursor.values(), {"x": 708.2, "y": 2050.0})
        place = self.part_of_plot("A")
        for change in (
            lambda: self.cursors.view_box.setRange(xRange=(705.0, 715.0), yRange=(0.0, 9000.0), padding=0.0),
            lambda: self.window.graph_look.set_range("bottom", None, None, True),
            lambda: self.window.resize(520, 480),
            lambda: self.window.autoscale(),
        ):
            change()
            np.testing.assert_allclose(self.part_of_plot("A"), place, atol=1e-6)  # at once
            self.settle()
            np.testing.assert_allclose(self.part_of_plot("A"), place, atol=1e-6)
            (x0, x1), (y0, y1) = self.cursors.view_box.viewRange()
            across = 1.0 - place[0] if self.cursors.view_box.xInverted() else place[0]
            self.assertAlmostEqual(cursor.values()["x"], x0 + across * (x1 - x0), places=5)
            self.assertAlmostEqual(cursor.values()["y"], y1 - place[1] * (y1 - y0), places=3)

    def test_typed_outside_it_stops_at_the_edge_and_says_so(self) -> None:
        self.open()
        self.choose("AB", "Free A")
        self.cursors.view_box.setRange(xRange=(700.0, 720.0), yRange=(0.0, 5000.0), padding=0.0)
        self.type_in("A", "x", "900")
        self.assertEqual(self.cursors.cursors["A"].values()["x"], 720.0)
        self.assertEqual(self.said(), "x = 900 eV is outside the graph: cursor A is at its edge, x = 720 eV.")
        self.type_in("A", "y", "-3")
        self.assertEqual(self.cursors.cursors["A"].values()["y"], 0.0)
        self.assertEqual(self.said(), "y = -3 counts is outside the graph: cursor A is at its edge, y = 0 counts.")

    def test_arrow_keys_by_a_pixel_of_the_screen(self) -> None:
        self.open()
        self.choose("AB", "Free A")
        self.type_in("A", "x", "710")
        start = self.part_of_plot("A")
        width, height = self.size_of_plot()
        for key, held, move in (
            (Qt.Key.Key_Right, NO_KEY, (1, 0)), (Qt.Key.Key_Up, SHIFT, (1, -10)), (Qt.Key.Key_Left, SHIFT, (-9, -10)),
            (Qt.Key.Key_Down, NO_KEY, (-9, -9)),
        ):
            QTest.keyClick(self.viewer, key, held)
            there = self.part_of_plot("A")
            self.assertAlmostEqual((there[0] - start[0]) * width, move[0], places=4)
            self.assertAlmostEqual((there[1] - start[1]) * height, move[1], places=4)

    def test_boxes_of_numbers_keep_up_and_down(self) -> None:
        self.open()
        self.choose("AB", "Free A")
        box = QSpinBox(self.window.centralWidget())
        box.show()
        box.setFocus()
        before = self.part_of_plot("A")
        QTest.keyClick(box, Qt.Key.Key_Up)
        self.assertEqual(box.value(), 1)
        self.assertEqual(self.part_of_plot("A"), before)

    def test_menu_and_list_are_one_choice_and_back_it_takes_the_point_there(self) -> None:
        self.open_two()
        self.assertEqual(
            self.right_click(self.mark("A"))[:6], ["Cross", "Crosshair", "", "Free A", "Free B", ""]
        )
        free_b = next(action for action in self.cursors.menu("AB").actions() if action.text() == "Free B")
        self.assertFalse(free_b.isEnabled())  # B is in the strip
        self.choose("AB", "Free A")
        self.assertEqual(self.cursors.strip.rows["A"].cmb_trace.currentText(), "Free")
        self.type_in("A", "x", "721")
        self.type_in("A", "y", "3000")
        self.choose("AB", "Free A")
        self.assertEqual((self.curve("A"), self.cursors.cursors["A"].point), (0, 210))
        self.take_from_list("A", "Free")
        self.assertTrue(
            next(action for action in self.cursors.menu("AB").actions() if action.text() == "Free A").isChecked()
        )
        self.take_from_list("A", "Co")
        self.assertEqual((self.curve("A"), self.cursors.cursors["A"].point), (1, 210))
        # On the line of one curve, and the other is picked: that one.
        self.take_from_list("A", "Free")
        self.type_in("A", "x", "708")
        self.type_in("A", "y", "4000")
        self.take_from_list("A", "Co")
        self.assertEqual((self.curve("A"), self.cursors.cursors["A"].point), (1, 80))
        # Off and on again: on a curve, as at first.
        self.take_from_list("A", "Free")
        self.cursors.toggle()
        self.cursors.toggle()
        self.assertIsNotNone(self.curve("A"))

    def test_log_axes_scales_and_plot_options(self) -> None:
        x = np.linspace(1.0, 100.0, 200)
        self.open(x, 10.0 * x**2)
        plot = self.window.plot_widget.getPlotItem()
        self.choose("AB", "Free A")
        place = self.part_of_plot("A")
        plot.setLogMode(x=True, y=True)
        self.settle()
        cursor = self.cursors.cursors["A"]
        np.testing.assert_allclose(self.part_of_plot("A"), place, atol=1e-6)
        (x0, x1), _ = self.cursors.view_box.viewRange()
        self.assertAlmostEqual(cursor.values()["x"] / 10 ** (x0 + place[0] * (x1 - x0)), 1.0, places=7)
        self.type_in("A", "x", "20")
        self.assertEqual(cursor.values()["x"], 20.0)
        self.assertAlmostEqual(cursor.target.pos().x(), math.log10(20.0))
        self.type_in("A", "y", "0")
        self.assertEqual(self.said(), "Cursor A stays: y = 0 counts has no place on a log axis.")
        plot.setLogMode(x=False, y=False)
        self.settle()
        # The axes say nm here where the curve is in its own numbers.
        plot.getAxis("bottom").setScale(10.0)
        self.cursors.refresh()
        self.type_in("A", "x", "300")
        self.assertAlmostEqual(cursor.target.pos().x(), 30.0)
        self.assertEqual(cursor.values()["x"], 300.0)
        plot.getAxis("bottom").setScale(1.0)
        plot.ctrl.fftCheck.setChecked(True)
        self.settle()
        self.assertIn("Frequency = ", self.cursors.strip.rows["A"].text())
        self.assertIn(" 1/eV", self.cursors.strip.rows["A"].text())
        self.assertAlmostEqual(cursor.values()["x"], cursor.target.pos().x(), places=6)

    def test_log_axis_with_values_it_cannot_show(self) -> None:
        y = np.linspace(-50.0, 50.0, ENERGY.size)
        self.open(ENERGY, y)
        self.window.plot_widget.getPlotItem().setLogMode(x=False, y=True)
        self.settle()
        cursor = self.cursors.cursors["A"]
        self.type_in("A", "x", "702")
        self.assertFalse(cursor.target.isVisible())  # a negative number has no place
        self.assertEqual(cursor.values()["y"], y[20])
        self.type_in("A", "x", "720")
        self.drag(self.mark("A"), self.at(703.0, 1.0))
        self.assertTrue(cursor.target.isVisible())
        self.assertGreater(cursor.values()["y"], 0.0)


class PairTests(GraphCursorsCase):
    def test_each_pair_has_its_own_differences(self) -> None:
        self.open_two()
        for letter in "BCD":
            QTest.mouseClick(self.cursors.strip.letters[letter], LEFT)
            self.settle()
        self.type_in("A", "x", "708")
        self.type_in("B", "x", "721")
        self.take_from_list("C", "Co")
        self.take_from_list("D", "Co")
        self.type_in("C", "x", "715")
        self.type_in("D", "x", "708")
        high, low = peak(ENERGY, 3000.0), self.low
        for letter, unit, wanted in (
            ("A", "eV", 13.0), ("B", "counts", high[210] - high[80]),
            ("C", "eV", -7.0), ("D", "counts", low[80] - low[150]),
        ):
            name, number, shown_unit = self.pair_text(letter).split()
            self.assertEqual((name, shown_unit), ("Δx" if letter in "AC" else "Δy", unit))
            self.assertAlmostEqual(float(number) / wanted, 1.0, places=3)
            self.assertNotIn("Distance", self.cursors.strip.rows[letter].lbl_pair.whole())
        # Between two curves, and between a curve and a free one.
        self.take_from_list("B", "Co")
        self.assertAlmostEqual(float(self.pair_text("B").split()[1]), low[210] - high[80], delta=0.1)
        self.take_from_list("B", "Free")
        self.type_in("B", "x", "708")
        self.type_in("B", "y", "2050")
        self.assertEqual((self.pair_text("A"), self.pair_text("B")), ("Δx 0 eV", "Δy -1950 counts"))

    def test_shift_drag_keeps_the_step_between_two_on_curves(self) -> None:
        self.open_two()
        QTest.mouseClick(self.cursors.strip.letters["B"], LEFT)
        self.settle()
        self.take_from_list("B", "Co")
        self.type_in("A", "x", "705")
        self.type_in("B", "x", "712")
        a, b = self.cursors.cursors["A"], self.cursors.cursors["B"]
        start = self.mark("A")
        self.drag(start, self.at(711.0, 1500.0), self.at(702.0, 3000.0), self.at(709.0, 1200.0), keys=SHIFT)
        self.assertAlmostEqual(a.values()["x"], 709.0, delta=0.11)
        self.assertEqual(b.point - a.point, 70)
        self.assertEqual((self.curve("A"), self.curve("B")), (0, 1))  # also where the other curve is near
        # B's curve ends: both stop. Far off the graph nothing is removed.
        area = self.cursors.view_box.sceneBoundingRect()
        self.drag(self.mark("A"), QPoint(int(area.right()) + 60, int(area.top()) - 40), keys=SHIFT)
        self.assertEqual((a.point, b.point), (230, 300))
        self.assertEqual(self.cursors.placed(), "AB")
        # ⇧ pressed later than the button, and with B alone: an ordinary drag.
        self.drag(self.mark("A"), self.at(715.0, 3500.0), keys=NO_KEY, then=SHIFT)
        self.assertEqual((a.point, b.point), (150, 300))
        self.drag(self.mark("A"), self.at(710.0, 3500.0), keys=SHIFT, then=NO_KEY)  # let go on the way: still both
        self.assertEqual((a.point, b.point), (100, 250))
        self.cursors.remove("A")
        self.drag(self.mark("B"), self.at(705.0, self.low[50]), keys=SHIFT)
        self.assertEqual(b.point, 50)

    def test_shift_drag_on_uneven_falling_and_turned_axes_comes_back(self) -> None:
        rng = np.random.default_rng(8)
        x = np.sort(700 + 30 * rng.random(50))
        other = np.sort(700 + 30 * rng.random(70))[::-1]
        self.open(x, peak(x, 3000.0), ("Co", other, peak(other, 900.0)))
        self.cursors.cursors["B"].show()
        self.take_from_list("B", "Co")
        for turned in (False, True):
            self.cursors.view_box.invertX(turned)
            self.type_in("A", "x", repr(float(x[20])))
            self.type_in("B", "x", repr(float(other[40])))
            a, b = self.cursors.cursors["A"], self.cursors.cursors["B"]
            points, start = (a.point, b.point), self.mark("A")
            away = start + QPoint(83, 0)
            self.drag(start, away, keys=SHIFT)
            width = self.cursors.view_box.viewPixelSize()[0] * (-83 if turned else 83)
            self.assertEqual(a.point, int(np.argmin(np.abs(x - x[20] - width))))
            self.assertEqual(b.point, int(np.argmin(np.abs(other - other[40] - width))))
            self.cursors.cursors["A"].point, self.cursors.cursors["B"].point = points
            self.cursors.refresh()
            self.drag(start, away, start - QPoint(60, 20), start, keys=SHIFT)
            self.assertEqual((a.point, b.point), points)

    def test_shift_drag_of_free_ones(self) -> None:
        self.open_two()
        self.cursors.cursors["B"].show()
        self.choose("AB", "Free A")
        self.choose("AB", "Free B")
        for letter, x, y in (("A", "705", "2000"), ("B", "712", "3000")):
            self.type_in(letter, "x", x)
            self.type_in(letter, "y", y)
        a, b = self.part_of_plot("A"), self.part_of_plot("B")
        area = self.cursors.view_box.sceneBoundingRect()
        start = self.mark("A")
        self.drag(start, start + QPoint(40, -30), keys=SHIFT)
        for before, letter in ((a, "A"), (b, "B")):
            now = self.part_of_plot(letter)
            self.assertAlmostEqual((now[0] - before[0]) * self.size_of_plot()[0], 40.0, places=3)
            self.assertAlmostEqual((now[1] - before[1]) * self.size_of_plot()[1], -30.0, places=3)
        self.drag(self.mark("A"), QPoint(int(area.right()) + 50, int(area.top()) - 50), keys=SHIFT)
        now = self.part_of_plot("B")
        np.testing.assert_allclose(now, (1.0, 0.0), atol=1e-6)  # B is at the corner
        np.testing.assert_allclose(np.subtract(self.part_of_plot("A"), now), np.subtract(a, b), atol=1e-6)
        # One free and one on a curve: both stop at the end of the curve.
        self.take_from_list("B", "Fe")
        self.type_in("B", "x", "725")
        self.type_in("A", "x", "705")
        x = self.cursors.cursors["A"].values()["x"]
        self.drag(self.mark("A"), self.at(728.0, 2000.0), keys=SHIFT)
        self.assertEqual(self.cursors.cursors["B"].point, 300)
        self.assertAlmostEqual(self.cursors.cursors["A"].values()["x"], x + 5.0, places=5)

    def test_shift_drag_on_a_log_axis_has_one_factor(self) -> None:
        x = np.geomspace(1.0, 1000.0, 301)
        self.open(x, x**0.5)
        self.window.plot_widget.getPlotItem().setLogMode(x=True, y=False)
        self.settle()
        self.cursors.cursors["B"].show()
        self.type_in("A", "x", "10")
        self.type_in("B", "x", "100")
        place = self.cursors.cursors["A"].target.pos()
        self.drag(self.mark("A"), self.at(place.x() + 0.5, place.y()), keys=SHIFT)
        a, b = (self.cursors.cursors[letter].values()["x"] for letter in "AB")
        self.assertAlmostEqual(a, 10 ** 1.5, delta=1.0)
        self.assertAlmostEqual(b / a, 10.0, places=6)


class KeptTests(GraphCursorsCase):
    """What the user chose stays, whatever the graph does meanwhile."""

    def line(self, y, x=None) -> LineProfileWindow:
        x = np.arange(len(y)) * 0.1 if x is None else x
        self.window.set_profile(x, y, 0.0, "Fe", ((0.0, 0.0), (39.0, 0.0)), 1, x_label="distance (µm)")
        self.settle()

    def open_line(self) -> None:
        self.y = 100.0 + np.sin(np.arange(100) * 0.1)
        self.window = LineProfileWindow()
        self.line(self.y)
        self.show(self.window)

    def test_a_hidden_curve_keeps_its_cursor(self) -> None:
        self.open_two()
        QTest.mouseClick(self.cursors.strip.letters["B"], LEFT)
        self.settle()
        self.take_from_list("B", "Co")
        self.type_in("B", "x", "712")
        pair = self.pair_text("A"), self.pair_text("B")
        row, cursor = self.cursors.strip.rows["B"], self.cursors.cursors["B"]
        for _ in range(2):
            self.window._set_dropped_profile_visible(0, False)
            self.settle()
            self.assertEqual((row.shown_text(), row.fields["x"].text()), ("Curve hidden", ""))
            self.assertEqual((row.cmb_trace.currentText(), self.pair_text("A"), cursor.values()), ("Co", "", {}))
            self.assertFalse(cursor.target.isVisible())
            QTest.keyClick(self.viewer, Qt.Key.Key_Right)  # nothing to move
            self.window._set_dropped_profile_visible(0, True)
            self.settle()
            self.assertEqual((self.curve("B"), cursor.point), (1, 120))
            self.assertEqual((self.pair_text("A"), self.pair_text("B")), pair)
            self.assertTrue(cursor.target.isVisible())

    def test_a_live_line_that_is_empty_or_short_for_a_while(self) -> None:
        self.open_line()
        self.window.add_dropped_profile("s", "saved", np.arange(100) * 0.1, np.arange(100.0), unit="µm")
        self.settle()
        self.type_in("A", "x", "8")
        cursor, row = self.cursors.cursors["A"], self.cursors.strip.rows["A"]
        for y, says in (([], "Curve empty"), (self.y[:50], "No point 80: the curve has 50 now")):
            self.line(y)
            self.assertEqual(row.text(), says)
            self.assertFalse(cursor.target.isVisible())
            self.line(self.y * 2.0)  # the line of another layer
            self.assertEqual((self.curve("A"), cursor.point, cursor.values()["y"]), (0, 80, 2.0 * self.y[80]))
        # Picked in the list once more, it goes to the end of the short one.
        self.line(self.y[:50])
        self.take_from_list("A", "Fe")
        self.assertEqual(cursor.point, 49)

    def test_a_place_belongs_to_what_the_axis_shows(self) -> None:
        self.open_line()
        cursor = self.cursors.cursors["A"]
        ctrl = self.window.plot_widget.getPlotItem().ctrl
        self.type_in("A", "x", "8")
        for box, name in ((ctrl.fftCheck, "Frequency"), (ctrl.phasemapCheck, "Signal")):
            box.setChecked(True)
            self.settle()
            self.assertIn(f"{name} = ", self.cursors.strip.rows["A"].text())
            self.assertTrue(cursor.target.isVisible())
            drawn_x, drawn_y = curve_drawn(self.window.curve)
            self.type_in("A", "x", repr(float(drawn_x[7])))
            there = cursor.point
            box.setChecked(False)
            self.settle()
            self.assertEqual((cursor.point, cursor.values()["x"]), (80, 8.0))
            box.setChecked(True)
            self.settle()
            self.assertEqual((cursor.point, cursor.values()["y"]), (there, drawn_y[there]))
            box.setChecked(False)
            self.settle()
        # Another curve is picked while the spectrum shows: 8 µm is on that one then.
        self.window.add_dropped_profile("s", "saved", np.arange(40) * 0.25, np.arange(40.0), unit="µm")
        ctrl.fftCheck.setChecked(True)
        self.settle()
        self.take_from_list("A", "saved")
        ctrl.fftCheck.setChecked(False)
        self.settle()
        self.assertEqual((self.curve("A"), cursor.values()["x"]), (1, 8.0))

    def test_another_curve_is_taken_where_the_point_is_now(self) -> None:
        """Its curve got another scale since the cursor was put there."""
        self.open_line()
        x = np.arange(100) * 0.1
        self.window.add_dropped_profile("s", "saved", x + 2.0, np.arange(100.0), unit="µm")
        cursor = self.cursors.cursors["A"]
        ctrl = self.window.plot_widget.getPlotItem().ctrl

        def start() -> None:
            self.line(self.y, x)
            self.take_from_list("A", "Fe")
            self.type_in("A", "x", "4")

        start()
        self.line(self.y, x + 2.5)
        self.assertEqual(cursor.values()["x"], 6.5)
        self.take_from_list("A", "saved")
        self.assertAlmostEqual(cursor.values()["x"], 6.5)
        # Empty before the other one is picked: where it was seen last.
        start()
        self.line(self.y, x + 2.5)
        self.line([])
        self.take_from_list("A", "saved")
        self.assertAlmostEqual(cursor.values()["x"], 6.5)
        # Scaled and left while the spectrum shows; afterwards its old curve
        # does not pull it along any more.
        start()
        ctrl.fftCheck.setChecked(True)
        self.settle()
        self.line(self.y, x + 2.5)
        self.take_from_list("A", "saved")
        ctrl.fftCheck.setChecked(False)
        self.settle()
        self.assertAlmostEqual(cursor.values()["x"], 6.5)
        self.line(self.y, x + 4.0)
        self.assertAlmostEqual(cursor.values()["x"], 6.5)

    def test_a_scale_changed_on_a_log_axis_moves_no_frequency(self) -> None:
        self.open_line()
        ctrl = self.window.plot_widget.getPlotItem().ctrl
        ctrl.fftCheck.setChecked(True)
        self.settle()
        self.type_in("A", "x", repr(float(curve_drawn(self.window.curve)[0][7])))
        ctrl.logXCheck.setChecked(True)
        self.settle()
        self.line(self.y, np.arange(100) * 0.2)  # half the frequencies
        seventh = float(curve_drawn(self.window.curve)[0][6])
        self.assertEqual(self.cursors.cursors["A"].values()["x"], seventh)
        ctrl.logXCheck.setChecked(False)
        self.settle()
        self.assertEqual(self.cursors.cursors["A"].point, 7)

    def test_a_curve_with_nothing_drawn(self) -> None:
        self.open(ENERGY, None, ("one", ENERGY[:1], np.array([5.0])))
        self.type_in("A", "x", "708")
        self.window.plot_widget.getPlotItem().ctrl.derivativeCheck.setChecked(True)
        self.settle()
        self.take_from_list("A", "one")  # one point has no slope
        cursor = self.cursors.cursors["A"]
        self.assertEqual((cursor.bar.text(), cursor.values()), ("Curve not drawn", {}))
        self.assertFalse(cursor.target.isVisible())
        self.take_from_list("A", "Fe")
        self.assertTrue(cursor.target.isVisible())

    def test_a_log_axis_keeps_the_place_at_frequency_0(self) -> None:
        self.open()
        ctrl = self.window.plot_widget.getPlotItem().ctrl
        ctrl.fftCheck.setChecked(True)
        self.settle()
        self.type_in("A", "x", "0")
        values = self.cursors.cursors["A"].values()
        for log in (True, False):
            ctrl.logXCheck.setChecked(log)
            self.settle()
            self.assertEqual(self.cursors.cursors["A"].values() == values, not log)

    def test_never_on_a_point_without_a_value_by_itself(self) -> None:
        y = peak(ENERGY, 3000.0)
        y[140:161] = np.nan
        self.open(ENERGY, y, ("gap", ENERGY, y))
        QTest.mouseClick(self.cursors.strip.letters["B"], LEFT)
        self.settle()
        self.take_from_list("B", "gap")
        for letter in "AB":
            self.assertTrue(self.cursors.cursors[letter].target.isVisible())
            self.assertIn(self.cursors.cursors[letter].point, (139, 161))

    def test_a_curve_that_goes_while_the_list_is_open(self) -> None:
        for free in (False, True):
            for gone, chosen in ((1, 1), (0, None)):  # Ni goes, or Co itself
                with self.subTest(free=free, gone=gone):
                    self.open(ENERGY, None, ("Co", ENERGY, peak(ENERGY, 800.0)), ("Ni", ENERGY, peak(ENERGY, 500.0)))
                    if free:
                        self.choose("AB", "Free A")
                    was = self.state_of("A")
                    box = self.cursors.strip.rows["A"].cmb_trace
                    box.showPopup()
                    place = box.view().visualRect(box.view().model().index(box.findText("Co"), 0)).center()
                    self.window.remove_dropped_profile(gone)
                    self.settle()
                    QTest.mouseClick(box.view().viewport(), LEFT, pos=place)
                    self.settle()
                    box.hidePopup()
                    self.settle()
                    self.assertEqual(self.listed("A"), ["Fe", "Co" if gone else "Ni", "", "Free"])
                    if chosen is None:
                        self.assertEqual(self.said(), "That curve is not in the graph now.")
                        self.assertEqual(self.state_of("A"), was)
                        self.assertEqual(box.currentText(), "Free" if free else "Fe")
                    else:
                        self.assertEqual((self.curve("A"), box.currentText()), (1, "Co"))


class NumbersTests(GraphCursorsCase):
    def test_the_field_shows_the_whole_number(self) -> None:
        self.open(ENERGY * 1e-9, peak(ENERGY, 3000.0) * 1e-14)
        self.choose("AB", "Free A")
        self.type_in("A", "x", "7.213663e-7")
        self.type_in("A", "y", "1.923456e-11")
        row, cursor = self.cursors.strip.rows["A"], self.cursors.cursors["A"]
        for width in (700, 420, 330, 250, 700):
            self.window.resize(width, 520)
            self.settle()
            kept = cursor.values()
            for axis, field in row.fields.items():
                shown = field.text()
                self.assertLessEqual(field.fontMetrics().horizontalAdvance(shown), field.width() - 10)
                self.assertIn("e-", shown)
                self.assertAlmostEqual(float(shown) / kept[axis], 1.0, delta=0.5 if width < 330 else 0.01)
                # Looked at with the keys in it: the whole number, and nothing moves.
                QTest.mouseClick(field, LEFT)
                self.assertEqual(float(field.text()), float(f"{kept[axis]:.7g}"))
                QTest.keyClick(field, Qt.Key.Key_Return)
                self.settle()
                self.assertEqual(cursor.values(), kept)

    def test_digits_that_tell_points_apart(self) -> None:
        for x in (7112.0 + np.arange(1001) * 1e-4, 1.8e9 + np.arange(1001.0)):
            self.open(x, np.arange(1001.0))
            field = self.cursors.strip.rows["A"].fields["x"]
            seen = set()
            for point in (336, 337, 338):
                self.type_in("A", "x", repr(float(x[point])))
                self.assertEqual(self.cursors.cursors["A"].point, point)
                seen.add(field.text())
            self.assertEqual(len(seen), 3)
            self.type_in("A", "x", repr(float(x[-1] + 50 * (x[1] - x[0]))))
            self.assertIn("is outside the curve", self.said())

    def test_two_of_one_name_have_their_numbers(self) -> None:
        self.open(ENERGY, None, ("Fe", ENERGY, low := peak(ENERGY, 500.0)))
        self.assertEqual(self.listed("A"), ["w1 · Fe", "w2 · Fe", "", "Free"])
        self.take_from_list("A", "w2 · Fe")
        self.type_in("A", "x", "708")
        self.assertEqual(self.cursors.cursors["A"].values()["y"], low[80])

    def test_rounding_gets_no_digits(self) -> None:
        # The way back of a loop has 0.2 as 0.19999999999999996.
        field = np.concatenate([np.linspace(-2, 2, 201), np.linspace(2, -2, 201)])
        self.open(field, np.tanh(field))
        cursor = self.cursors.cursors["A"]
        for cursor.point in range(0, 402, 7):
            self.cursors.refresh()
            self.assertLessEqual(len(cursor.bar.fields["x"].number()), 5)

    def test_a_curve_over_another_unit(self) -> None:
        self.open()
        self.window.add_dropped_profile("l", "Line", np.linspace(0, 50, 101), np.linspace(0, 3000, 101), unit="nm")
        self.cursors.cursors["B"].show()
        self.settle()
        self.take_from_list("A", "Line")
        self.type_in("A", "x", "25")
        self.assertEqual(self.cursors.strip.rows["A"].text(), "point 50  ·  x = 25 nm  ·  Mean = 1500 counts")
        row = self.cursors.strip.rows["A"]
        self.assertEqual(row.lbl_pair.text(), "Δx: other unit")
        self.assertIn("No Δx: the units are nm and eV", row.lbl_pair.toolTip())
        self.take_from_list("B", "Line")
        self.type_in("B", "x", "40")
        self.assertEqual(self.pair_text("A"), "Δx 15 nm")

    def test_compare_has_its_own_axis(self) -> None:
        x = np.arange(0, 10, 0.1)
        other = 5000.0 + 1000.0 * np.cos(x)
        window = LineProfileWindow()
        window.set_profile(x, 100.0 + np.sin(x), 0.0, "Fe", ((0.0, 0.0), (39.0, 0.0)), 1, x_label="distance (µm)")
        window.chk_compare_profile.setChecked(True)
        window.set_comparison_profile(x, other, label="Co image (counts)")
        self.show(window)
        view = window.right_axis.view
        plain = window._x_scale, window._calibration_unit, window._calibration_reference, window._scale_kind

        def on(point: int) -> QPoint:
            return self.viewer.mapFromScene(view.mapViewToScene(QPointF(x[point], other[point])))

        self.assertEqual(self.listed("A"), ["Fe", "Co image (counts)", "", "Free"])
        self.drag_letter("B", on(75))
        a, b = self.cursors.cursors["A"], self.cursors.cursors["B"]
        self.assertEqual((self.curve("B"), b.point, b.values()["y"]), (1, 75, other[75]))
        self.assertLessEqual((self.mark("B") - on(75)).manhattanLength(), 2)
        rows = self.cursors.strip.rows
        self.assertTrue(rows["B"].shown_text().startswith("y (right) 5346.635 counts"), rows["B"].shown_text())
        self.assertTrue(rows["A"].shown_text().startswith("y (left) "))
        self.assertEqual(self.pair_text("B"), "Δy: other axis")
        self.assertAlmostEqual(float(self.pair_text("A").split()[1]), x[75] - a.values()["x"])
        # It follows Show as, as the other curve does.
        window._x_scale, window._calibration_unit = 1000.0, "nm"
        window._calibration_reference, window._scale_kind = (1.0, 1000.0), "real"
        window._update_axis_labels()
        self.settle()
        ctrl = window.plot_widget.getPlotItem().ctrl
        for box, scale, unit in ((ctrl.fftCheck, 1e-3, "1/nm"), (ctrl.phasemapCheck, 1.0, "counts")):
            box.setChecked(True)
            self.settle()
            drawn = np.asarray(curve_drawn(window.comparison_curve)[0]) * scale
            b.point = 30
            b.refresh()
            self.assertAlmostEqual(b.values()["x"], drawn[30])
            self.assertEqual(b.reading.x.unit, unit)
            self.type_in("B", "x", str(drawn[12]))
            self.assertAlmostEqual(b.values()["x"], drawn[12])
            box.setChecked(False)
            self.settle()
        self.assertEqual((b.point, b.values()["x"]), (75, 7500.0))
        window._x_scale, window._calibration_unit, window._calibration_reference, window._scale_kind = plain
        window._update_axis_labels()
        self.settle()
        # The mark stays on its curve while either axis changes, at once.
        for box in (self.cursors.view_box, view):
            low, high = box.viewRange()[1]
            box.setYRange(low - (high - low), high, padding=0.0)
            self.assertLessEqual((self.mark("B") - on(75)).manhattanLength(), 2)
        self.drag(self.mark("B"), on(30))
        self.assertEqual((self.curve("B"), b.point), (1, 30))
        # A free one reads the left axis, and says so.
        self.take_from_list("B", "Free")
        self.assertEqual(rows["B"].names["y"].text(), "y (left)")
        self.assertTrue(self.pair_text("B").startswith("Δy "))
        self.take_from_list("B", "Co image (counts)")
        window.chk_compare_profile.setChecked(False)
        self.settle()
        self.assertEqual(self.cursors.placed(), "A")
        self.assertTrue(rows["A"].shown_text().startswith("y 9") or rows["A"].shown_text().startswith("y 1"))


class TurningTests(GraphCursorsCase):
    """Curves whose x does not only rise or only fall."""

    def jittering(self) -> None:
        self.x = ENERGY + np.random.default_rng(4).uniform(-0.08, 0.08, ENERGY.size)
        self.open(self.x, peak(self.x, 3000.0) + peak(self.x, 1500.0, 721.0))
        self.type_in("A", "x", "708")

    def test_a_pair_keeps_its_distance_on_recorded_energies(self) -> None:
        self.jittering()
        self.cursors.cursors["B"].show()
        self.type_in("B", "x", "721")
        a, b = self.cursors.cursors["A"], self.cursors.cursors["B"]
        points, start = (a.point, b.point), self.mark("A")
        distance = b.values()["x"] - a.values()["x"]
        pixel = self.cursors.view_box.viewPixelSize()[0]
        for dx, dy in ((60, 0), (60, 60), (-40, -40), (0, 50)):
            goal = self.x[points[0]] + dx * pixel
            self.drag(start, start + QPoint(dx, dy), keys=SHIFT, release=False)
            self.assertAlmostEqual(a.values()["x"], goal, delta=0.15)
            self.assertAlmostEqual(b.values()["x"] - a.values()["x"], distance, delta=0.25)
            self.drag_on(self.viewer.viewport(), start + QPoint(dx, dy), start, keys=SHIFT)
            a.point, b.point = points
            self.cursors.refresh()

    def test_a_peak_does_not_hold_the_cursor(self) -> None:
        self.jittering()
        start = self.mark("A")
        self.drag(start, start + QPoint(60, 0))
        goal = 708.0 + 60 * self.cursors.view_box.viewPixelSize()[0]
        self.assertAlmostEqual(self.cursors.cursors["A"].values()["x"], goal, delta=0.2)

    def test_on_a_loop_a_pair_stays_on_its_way_and_the_mouse_can_change_it(self) -> None:
        field = np.concatenate([np.linspace(-1, 1, 101), np.linspace(1, -1, 101)])
        field += np.random.default_rng(1).uniform(-0.002, 0.002, field.size)
        up = np.arange(202) < 101
        self.open(field, np.where(up, np.tanh(8 * (field - 0.2)), np.tanh(8 * (field + 0.2))))
        self.cursors.cursors["B"].show()
        a, b = self.cursors.cursors["A"], self.cursors.cursors["B"]
        a.point, b.point = 60, 151  # 0.2 on the way up, 0 on the way down
        self.cursors.refresh()
        start = self.mark("A")
        for dx, dy in ((30, 0), (60, -150), (-50, -100)):
            a.point, b.point = 60, 151
            self.cursors.refresh()
            self.drag(start, start + QPoint(dx, dy), keys=SHIFT)
            self.assertLess(a.point, 101)
            self.assertGreater(b.point, 100)
            self.assertAlmostEqual(b.values()["x"] - a.values()["x"], field[151] - field[60], delta=0.025)
        a.point = 50
        self.cursors.refresh()
        self.drag(self.mark("A"), self.at(field[151], np.tanh(1.6)))
        self.assertEqual(a.point, 151)

    def test_a_drag_ends_on_the_curve_it_began_on(self) -> None:
        def spectrum(high: float, low: float) -> np.ndarray:
            return peak(ENERGY, high, 708.2) + peak(ENERGY, low, 721.3) + 300.0 / (1 + np.exp(-(ENERGY - 712)))

        plus, minus = spectrum(1700.0, 600.0), spectrum(1150.0, 950.0)
        for size in ((500, 450), (700, 560)):
            self.open(ENERGY, plus, ("minus", ENERGY, minus), size=size)
            self.type_in("A", "x", "708.2")
            seen = []
            self.cursors.cursors["A"].changed.connect(lambda: seen.append(self.curve("A")))
            self.drag(self.mark("A"), self.at(ENERGY[213], minus[213]), self.at(ENERGY[213], plus[213]))
            self.assertEqual(set(seen), {0, 1})
            self.assertEqual(self.curve("A"), 0)
            self.assertAlmostEqual(self.cursors.cursors["A"].point, 213, delta=1)  # (two points can share a pixel)


class WindowTests(GraphCursorsCase):
    def test_every_graph_of_a_profile_has_them(self) -> None:
        make = GraphCase()
        make.setUp()
        try:
            for window in (make.line(), make.z(), make.saved(), make.shown(XPSProfileWindow())):
                cursor = info_cursor_for(window)
                self.assertIsInstance(cursor, graph_cursors.GraphCursor)
                cursor.show()
                self.assertTrue(cursor.cursors.strip.isVisible())
        finally:
            make.tearDown()

    def test_the_strip_never_widens_a_narrow_window(self) -> None:
        self.open_two(size=(360, 480))
        self.cursors.toggle()
        self.settle()
        self.window.resize(self.window.minimumSizeHint().width(), 480)
        self.settle()
        width = self.window.width()
        self.cursors.toggle()
        name = "a very long name of a curve " * 8
        self.window.add_dropped_profile("long", name, ENERGY, peak(ENERGY, 100.0), unit="eV")
        for letter in "BCD":
            self.cursors.cursors[letter].show()
        self.settle()
        self.take_from_list("B", name)
        self.choose("CD", "Free C")
        self.assertEqual(self.window.width(), width)
        self.assertLessEqual(self.window.minimumSizeHint().width(), width)
        for letter in "ABCD":
            row = self.cursors.strip.rows[letter]
            self.assertGreaterEqual(row.fields["x"].width(), 44)
            self.assertEqual(row.cmb_trace.width(), 52)
            self.assertIn("Δx = ", row.text() + row.lbl_pair.whole())

    def test_a_narrow_window_still_says_y(self) -> None:
        self.open_two(size=(330, 520))
        self.type_in("A", "x", "708")
        self.assertIn("4000", self.cursors.strip.rows["A"].shown_text())

    def test_the_differences_stand_under_each_other(self) -> None:
        self.open_two()
        self.cursors.cursors["B"].show()
        self.choose("AB", "Free B")
        for width in (700, 580):
            self.window.resize(width, 500)
            self.settle()
            labels = [self.cursors.strip.rows[letter].lbl_pair for letter in "AB"]
            self.assertTrue(all(label.isVisible() and label.text() for label in labels))
            self.assertEqual(*(label.mapTo(self.window, QPoint(0, 0)).x() for label in labels))

    def test_looks_of_graphs_are_remembered_for_graphs(self) -> None:
        self.open()
        self.choose("AB", "Crosshair")
        self.choose("AB", "Color of B", "Violet")
        cursor = self.cursors.cursors["A"]
        self.assertTrue(cursor.hline.isVisible() and cursor.vline.isVisible())
        self.assertIn("Free A", self.right_click(self.mark("A") + QPoint(90, 1)))  # on its line
        self.open()
        self.assertEqual(self.cursors.look["AB"]["shape"], "crosshair")
        self.assertEqual(self.cursors.look["B"], graph_cursors.COLORS["Violet"])
        self.assertEqual(image_cursors.stored_look(), image_cursors.usual_look())

    def test_pictures_have_the_free_cursor_at_its_place(self) -> None:
        self.open()
        self.choose("AB", "Free A")
        self.choose("AB", "Color of A", "Violet")
        self.type_in("A", "x", "725")
        self.type_in("A", "y", "3500")
        image = displayed_picture(self.window.plot_widget, 1400)
        image = image if hasattr(image, "pixelColor") else image.toImage()
        wanted, place = (147, 51, 234), self.mark("A")
        factor = image.width() / self.window.plot_widget.width()
        found = [
            (x / factor, y / factor) for x in range(image.width()) for y in range(image.height())
            if np.abs(np.subtract(image.pixelColor(x, y).getRgb()[:3], wanted)).max() < 12
        ]
        self.assertGreater(len(found), 30)
        self.assertLess(np.abs(np.median(found, axis=0) - (place.x(), place.y())).max(), 12.0)

    def test_a_curve_that_goes_during_a_pair_drag(self) -> None:
        self.open_two()
        self.cursors.cursors["B"].show()
        for letter in "AB":
            self.take_from_list(letter, "Co")
        self.type_in("A", "x", "710")
        start = self.mark("A")
        self.drag(start, start + QPoint(20, 0), keys=SHIFT, release=False)
        self.window.set_profile([], [])
        self.window._set_dropped_profile_visible(0, False)
        port = self.viewer.viewport()
        self.drag_on(port, start + QPoint(20, 0), start + QPoint(40, 0), keys=SHIFT)
        self.assertEqual(self.cursors.placed(), "AB")
        self.assertEqual(self.cursors.strip.rows["A"].text(), "Curve hidden")

    def test_closing_with_cursors_out(self) -> None:
        self.open_two()
        self.cursors.cursors["B"].show()
        self.choose("AB", "Free B")
        self.window.close()
        self.settle()

    def test_whatever_is_done_it_agrees_with_a_model(self) -> None:
        """Random steps of the mouse, the keys and the program against a few
        lines that know the data and the axes."""
        self.open_two()
        rng = random.Random(5)
        box = self.cursors.view_box
        window, curves = self.window, [(ENERGY, peak(ENERGY, 3000.0)), (ENERGY, self.low)]
        for step in range(160):
            out = self.cursors.placed()
            action = rng.choice((
                "drag", "drag", "pair", "type", "list", "zoom", "letter", "key", "data", "all", "close", "hide",
            ))
            letter = rng.choice(out) if out else None
            if action == "letter":
                waiting = [one for one in "ABCD" if one not in out]
                if waiting and self.cursors.strip.isVisible():
                    QTest.mouseClick(self.cursors.strip.letters[rng.choice(waiting)], LEFT)
            elif action == "zoom":
                low = rng.uniform(700.0, 715.0)
                box.setRange(xRange=(low, low + rng.uniform(5.0, 20.0)), yRange=(rng.uniform(0, 1500), 4500), padding=0)
                box.invertX(rng.random() < 0.3)
            elif action == "all":
                box.invertX(False)
                window.autoscale()
            elif action == "data":
                curves[0] = (ENERGY, peak(ENERGY, rng.uniform(1000.0, 3000.0)))
                window.set_profile(*curves[0])
            elif action == "hide":
                before = {one: self.state_of(one) for one in out}
                for visible in (False, True):
                    window._set_dropped_profile_visible(0, visible)
                    self.settle()
                self.assertEqual({one: self.state_of(one) for one in out}, before)
            elif action == "close" and rng.random() < 0.3:
                self.cursors.toggle()
            elif letter is None:
                continue
            elif action == "type":
                self.type_in(letter, "x", f"{rng.uniform(695.0, 735.0):.3f}")
            elif action == "list":
                self.take_from_list(letter, rng.choice(("Fe", "Co", "Free")))
            elif action == "key":
                key = rng.choice((Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up))
                QTest.keyClick(self.viewer, key, rng.choice((NO_KEY, SHIFT)))
            elif self.cursors.is_on(self.cursors.cursors[letter].target.pos()):
                start = self.mark(letter)
                goal = start + QPoint(rng.randint(-120, 120), rng.randint(-60, 60))
                self.drag(start, goal, keys=SHIFT if action == "pair" else NO_KEY)
            self.settle()
            for one in self.cursors.placed():
                cursor, row = self.cursors.cursors[one], self.cursors.strip.rows[one]
                x, y = float(row.fields["x"].text()), cursor.values()["y"]
                if cursor.free:
                    self.assertEqual(row.cmb_trace.currentText(), "Free")
                    across, down = self.part_of_plot(one)
                    self.assertTrue(-1e-6 <= across <= 1 + 1e-6 and -1e-6 <= down <= 1 + 1e-6)
                    (x0, x1), (y0, y1) = box.viewRange()
                    across = 1.0 - across if box.xInverted() else across
                    self.assertAlmostEqual(x, x0 + across * (x1 - x0), places=3)
                    self.assertAlmostEqual(y, y1 - down * (y1 - y0), places=2)
                else:
                    number = ["Fe", "Co"].index(row.cmb_trace.currentText())
                    xs, ys = curves[number]
                    self.assertAlmostEqual(x, xs[cursor.point], places=4)
                    self.assertEqual(y, ys[cursor.point])
                    np.testing.assert_allclose((cursor.target.pos().x(), cursor.target.pos().y()), (x, y), rtol=1e-6)
            for pair in ("AB", "CD"):
                if set(pair) <= set(self.cursors.placed()):
                    first, second = (self.cursors.cursors[one].values() for one in pair)
                    told = self.cursors.strip.rows[pair[0]].lbl_pair.whole()
                    self.assertAlmostEqual(float(told.split()[2]), second["x"] - first["x"], places=4)


if __name__ == "__main__":
    unittest.main()
