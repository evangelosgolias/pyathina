"""The look of a graph of curves: the Axis dialog, titles and legend names typed
over, the dragged legend, and that all of it changes only what is drawn."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import app_settings, use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QPoint, QPointF, Qt
from PyQt6.QtGui import QImage, QPainter
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QLabel
from pyqtgraph.exporters import CSVExporter, SVGExporter

from pyathina import graph_dialogs
from pyathina.analysis import get_analysis_metadata
from pyathina.figure_clipboard import render_view
from pyathina.figure_panels import Axis
from pyathina.graph_axis import MOST_TICKS, LookAxis
from pyathina.graph_look import DEFAULTS_KEY, GraphLook
from pyathina.graph_text import runs, typed_html
from pyathina.lineprofile import LineProfileWindow
from pyathina.lineslice import LineSliceWindow
from pyathina.models import ImageStack
from pyathina.plot_defaults import set_plot_defaults
from pyathina.preferences import Preferences
from pyathina.profileviewer import SavedProfileWindow
from pyathina.zprofile import ZProfileWindow
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose
from tests.settled import settle

ENERGY = np.linspace(698.0, 736.0, 153)
FE = 1.0 + np.exp(-((ENERGY - 708.0) ** 2) / 4.0)
CO = 1.0 + 0.5 * np.exp(-((ENERGY - 721.0) ** 2) / 4.0)
LEFT = Qt.MouseButton.LeftButton


def on_screen(look: GraphLook, scene_pos) -> QPoint:
    return look.plot.getViewWidget().mapFromScene(scene_pos)


def double_click(look: GraphLook, scene_pos) -> None:
    viewport, at = look.plot.getViewWidget().viewport(), on_screen(look, scene_pos)
    QTest.mouseClick(viewport, LEFT, pos=at)
    QTest.mouseDClick(viewport, LEFT, pos=at)
    QTest.mouseRelease(viewport, LEFT, pos=at)  # (mouseDClick leaves the button down)
    settle(20)


def numbers_place(look: GraphLook, name: str) -> QPointF:
    """Between two numbers of an axis."""
    axis, view = look.axes[name].sceneBoundingRect(), look.plot.vb.sceneBoundingRect()
    if name == "bottom":
        return QPointF(view.center().x() + 11, view.bottom() + 12)
    return QPointF(view.left() - 12, view.center().y() + 5 if axis.isValid() else 0.0)


def type_over(look: GraphLook, text: str, end=Qt.Key.Key_Return) -> None:
    editor = look.editor
    editor.selectAll()
    QTest.keyClick(editor, Qt.Key.Key_Delete)
    QTest.keyClicks(editor, text)
    QTest.keyClick(editor, end)
    settle(20)


def type_in(dialog, key: str, text: str) -> None:
    edit = dialog.edits[key]
    edit.setFocus()
    edit.selectAll()
    QTest.keyClick(edit, Qt.Key.Key_Delete)
    QTest.keyClicks(edit, text)
    settle(5)


def type_size(look, size: str, *texts: str) -> None:
    """In the Text window, for these texts one after the other."""
    look.open_text_dialog()
    dialog = look.text_dialog
    for text in texts:
        dialog.cmb_text.setCurrentIndex(dialog.cmb_text.findData(text))
        edit = dialog.edit_size
        edit.setFocus()
        edit.selectAll()
        QTest.keyClick(edit, Qt.Key.Key_Delete)
        QTest.keyClicks(edit, size)
        settle(5)


def leave(dialog, key: str) -> None:
    QTest.keyClick(dialog.edits[key], Qt.Key.Key_Tab)


def shown(dialog) -> dict[str, tuple[str | bool, bool]]:
    """What each box says, and whether it is gray."""
    boxes = {key: (edit.text(), edit) for key, edit in dialog.edits.items()}
    boxes["ticks"] = dialog.cmb_ticks.currentText(), dialog.cmb_ticks
    boxes["labels"] = dialog.cmb_labels.currentText(), dialog.cmb_labels
    boxes["reverse"] = dialog.chk_reverse.isChecked(), dialog.chk_reverse
    return {key: (text, box.property("pyathina_style") == "automatic") for key, (text, box) in boxes.items()}


def tick_reverse(dialog) -> None:
    """Click its box."""
    box = dialog.chk_reverse
    QTest.mouseClick(box, LEFT, pos=QPoint(8, box.height() // 2))
    settle(20)


def grid_box(dialog) -> tuple[bool, bool]:
    """Whether Grid is ticked, and gray."""
    return dialog.chk_grid.isChecked(), dialog.chk_grid.property("pyathina_style") == "automatic"


def tick_grid(dialog) -> None:
    box = dialog.chk_grid
    QTest.mouseClick(box, LEFT, pos=QPoint(8, box.height() // 2))
    settle(20)


def choose_side(dialog, text: str, box=None) -> None:
    """In the list Ticks point, or that of ``box``, by the keyboard."""
    box = box or dialog.cmb_ticks
    box.setFocus()
    QTest.keyClick(box, Qt.Key.Key_Home if box.currentIndex() else Qt.Key.Key_End)
    while box.currentText() != text:
        QTest.keyClick(box, Qt.Key.Key_Down if box.currentIndex() < box.findText(text) else Qt.Key.Key_Up)
    settle(20)


def graph_menu(look: GraphLook):
    """The menu of a right-click on the graph, beside its curves."""
    viewport, box = look.plot.getViewWidget().viewport(), look.plot.vb.sceneBoundingRect()
    places = (QPointF(box.center().x(), box.top() + share * box.height()) for share in (0.5, 0.25, 0.75, 0.05))
    place = next(place for place in places if not getattr(look.window, "curve_at", lambda _place: "")(place))
    QTest.mouseClick(viewport, Qt.MouseButton.RightButton, pos=on_screen(look, place))
    settle(30)
    return QApplication.activePopupWidget()


def choose_in_menu(look: GraphLook, text: str) -> bool:
    """Click an entry; whether it had a tick before."""
    menu = graph_menu(look)
    action = next(action for action in menu.actions() if action.text() == text)
    ticked = action.isChecked()
    QTest.mouseClick(menu, LEFT, pos=menu.actionGeometry(action).center())
    settle(30)
    return ticked


def choose_of_axis(look, name: str, text: str) -> bool:
    """Click an entry of the right-click menu of an axis; whether it had a
    tick before."""
    viewport = look.plot.getViewWidget().viewport()
    QTest.mouseClick(viewport, Qt.MouseButton.RightButton, pos=on_screen(look, look.plot.mapRectToScene(look.axes[name].geometry()).center()))
    settle(30)
    menu = QApplication.activePopupWidget()
    action = next(action for action in menu.actions() if action.text() == text)
    ticked = action.isChecked()
    QTest.mouseClick(menu, LEFT, pos=menu.actionGeometry(action).center())
    settle(30)
    return ticked


def drawn_numbers(axis: LookAxis) -> list[str]:
    picture = QImage(10, 10, QImage.Format.Format_ARGB32)
    painter = QPainter(picture)
    try:
        return [text for _rect, _flags, text in axis.generateDrawSpecs(painter)[2]]
    finally:
        painter.end()


def ticks(axis: LookAxis) -> list[list[float]]:
    low, high = axis.range
    return [[round(value * axis.scale, 9) for value in values] for _step, values in axis.tickValues(low, high, 500)]


def dress(look: GraphLook) -> None:
    """Every title, name and number typed over."""
    for name in ("bottom", "left"):
        for key, value in (("title", f"typed {name} (nm)"), ("step", 0.3), ("minor", 2), ("ticks", "outside"), ("decimals", 3)):
            look.set(name, key, value)
    look.set("bottom", "from", 0.5)
    look.names = {key: f"typed {key}" for _curve, key, _usual in look.rows}
    look.show_legend(look.rows)
    look.set_frame(True)


class GraphCase(unittest.TestCase):
    def setUp(self) -> None:
        self.app = QApplication.instance() or QApplication([])
        graph_dialogs.install()
        self.windows: list = []

    def tearDown(self) -> None:
        for window in self.windows:
            dispose(window)

    def shown(self, window):
        self.windows.append(window)
        window.resize(700, 560)
        window.show()
        settle(40)
        return window

    def saved(self) -> SavedProfileWindow:
        window = SavedProfileWindow(
            "fe", "Fe_plus", ENERGY, FE, x_label="Photon energy (eV)", y_label="Mean value",
            profile_type="z profile", source_name="Fe", x_unit="eV",
        )
        window.add_dropped_profile("co", "Co_plus", ENERGY, CO, unit="eV")
        window._set_profile_legend_visible(True)
        return self.shown(window)

    def line(self) -> LineProfileWindow:
        window = LineProfileWindow()
        x = np.arange(40.0)
        window.set_profile(x, np.sin(x) + 2, 0.0, "Fe", ((0.0, 0.0), (39.0, 0.0)), 1, x_label="distance (px)")
        return self.shown(window)

    def z(self) -> ZProfileWindow:
        window = ZProfileWindow()
        window.set_profile(FE, ENERGY, (0, 1, 0, 1), "Fe", x_label="energy (eV)", y_label="Mean")
        return self.shown(window)


class MouseTests(GraphCase):
    def test_the_dialog_as_drawn(self) -> None:
        window = self.saved()
        look = window.graph_look
        double_click(look, numbers_place(look, "bottom"))
        dialog = look.dialog
        self.assertTrue(dialog.isVisible())
        self.assertFalse(dialog.isModal())
        self.assertEqual((dialog.cmb_axis.currentText(), dialog.edits["title"].text()), ("Bottom", "Photon energy (eV)"))
        self.assertEqual(shown(dialog), {
            "title": ("Photon energy (eV)", True), "from": ("696.2", True), "to": ("737.8", True), "step": ("5", True),
            "minor": ("4", True), "decimals": ("0", True), "ticks": ("Inside", True),
            "reverse": (False, True), "labels": ("Numbers and title", True),
        })
        self.assertEqual(dialog.hint.text(), "Gray: automatic. Black: set by you.")
        self.assertEqual([label.text() for label in dialog.units], ["eV", "eV"])
        for key, text in (("from", "698"), ("to", "738"), ("step", "10"), ("minor", "4"), ("decimals", "1")):
            type_in(dialog, key, text)
        np.testing.assert_allclose(look.plot.vb.viewRange()[0], [698.0, 738.0])
        axis = look.axes["bottom"]
        major, minor = ticks(axis)
        self.assertEqual(major, [700.0, 710.0, 720.0, 730.0])
        self.assertEqual(minor[:5], [698.0, 702.0, 704.0, 706.0, 708.0])
        settle(20)
        self.assertEqual(drawn_numbers(axis), ["700.0", "710.0", "720.0", "730.0"])
        QTest.mouseClick(dialog.chk_frame, LEFT, pos=QPoint(8, dialog.chk_frame.height() // 2))
        self.assertTrue(look.frame.isVisible())
        # The other axis, by its own numbers: the same dialog.
        double_click(look, numbers_place(look, "left"))
        self.assertIs(look.dialog, dialog)
        self.assertEqual((dialog.cmb_axis.currentText(), dialog.units[0].text()), ("Left", ""))
        self.assertTrue(dialog.chk_frame.isChecked())
        type_in(dialog, "from", "0")
        self.assertAlmostEqual(look.plot.vb.viewRange()[1][0], 0.0)
        self.assertGreater(look.plot.vb.viewRange()[1][1], 2.0)  # that end is automatic
        QTest.mouseClick(dialog.btn_automatic, LEFT)
        self.assertEqual(look.state()["typed"].keys(), {"bottom"})
        self.assertEqual({gray for _text, gray in shown(dialog).values()}, {True})
        self.assertFalse(look.frame.isVisible())
        QTest.mouseClick(dialog.btn_cancel, LEFT)
        self.assertFalse(dialog.isVisible())

    def test_no_number_changes_nothing_and_an_empty_box_is_automatic(self) -> None:
        window = self.saved()
        look = window.graph_look
        before, state = look.plot.vb.viewRange(), look.state()
        look.open_dialog("bottom")
        dialog = look.dialog
        for key, text in (("from", "abc"), ("step", "-2"), ("step", "0"), ("minor", "x1"), ("decimals", "x"), ("to", "-")):
            type_in(dialog, key, text)
            self.assertEqual(look.state(), state, (key, text))
            self.assertEqual(dialog.edits[key].text(), text)
            leave(dialog, key)
            self.assertTrue(shown(dialog)[key][1])
        type_in(dialog, "from", "700,5")  # a comma is the decimal point
        self.assertAlmostEqual(look.plot.vb.viewRange()[0][0], 700.5)
        type_in(dialog, "from", "")
        np.testing.assert_allclose(look.plot.vb.viewRange(), before, atol=0.3)
        type_in(dialog, "from", "738")  # from high to low
        type_in(dialog, "to", "698")
        self.assertTrue(look.plot.vb.xInverted())
        np.testing.assert_allclose(look.plot.vb.viewRange()[0], [698.0, 738.0])
        type_in(dialog, "to", "")
        self.assertFalse(look.plot.vb.xInverted())

    def test_the_program_does_not_freeze_on_a_tiny_step(self) -> None:
        look = self.saved().graph_look
        look.open_dialog("bottom")
        type_in(look.dialog, "step", "1e-9")
        self.assertEqual(ticks(look.axes["bottom"]), [])
        type_in(look.dialog, "step", "1")
        type_in(look.dialog, "minor", str(MOST_TICKS))
        self.assertEqual(len(ticks(look.axes["bottom"])), 1)  # the numbers' own only

    def test_numbers_at_the_ends_of_an_axis(self) -> None:
        window = self.saved()
        look = window.graph_look
        for name, low, high, step in (("bottom", 700.0, 740.0, 10.0), ("left", 0.0, 2.0, 0.5)):
            for key, value in (("from", low), ("to", high), ("step", step)):
                look.set(name, key, value)
        settle(30)
        self.assertEqual(drawn_numbers(look.axes["bottom"]), ["700", "710", "720", "730", "740"])
        self.assertEqual(drawn_numbers(look.axes["left"])[::4], ["0", "2.0"])
        plot = look.plot.vb.sceneBoundingRect()
        self.assertGreater(window.plot_widget.viewport().width() - plot.right(), 18)  # not cut there

    def test_a_typed_title_stands_in_the_middle(self) -> None:
        look = self.saved().graph_look
        for name in ("bottom", "left"):
            axis = look.axes[name]
            for title in ("E", "A long title of this axis (arb. units)", ""):
                double_click(look, axis.label.sceneBoundingRect().center())
                type_over(look, title)
                off = axis.label.sceneBoundingRect().center() - axis.sceneBoundingRect().center()
                self.assertLess(abs(off.x() if name == "bottom" else off.y()), 2.0, (name, title))

    def test_a_zoom_stays_and_new_values_have_the_typed_range(self) -> None:
        for window in (self.z(), self.line(), self.saved()):
            look, view = window.graph_look, window.plot_widget.getViewBox()
            typed = [(0.75 * low + 0.25 * high, 0.25 * low + 0.75 * high) for low, high in view.viewRange()]
            for name, (low, high) in zip(("bottom", "left"), typed):
                look.set(name, "from", low)
                look.set(name, "to", high)
            if isinstance(window, LineProfileWindow):  # (the view of Compare made it wider)
                x = np.arange(40.0)
                window.set_profile(x, np.cos(x) + 2, 0.0, "Fe", ((0.0, 0.0), (39.0, 0.0)), 1, x_label="distance (px)")
            settle(20)
            np.testing.assert_allclose(view.viewRange(), typed)
            view.scaleBy((0.5, 0.5))
            zoomed = view.viewRange()
            window.resize(760, 600)
            settle(40)
            np.testing.assert_allclose(view.viewRange(), zoomed, err_msg=type(window).__name__)
            window.plot_widget.marquee.autoscale()
            np.testing.assert_allclose(view.viewRange(), typed)

    def test_numbers_at_the_ends_over_the_grid(self) -> None:
        look = self.saved().graph_look
        look.plot.showGrid(x=True, y=True)
        for name, low, high in (("bottom", 700.0, 740.0), ("left", 0.0, 2.0)):
            look.set(name, "from", low)
            look.set(name, "to", high)
        settle(30)
        self.assertLessEqual({"700", "740"}, set(drawn_numbers(look.axes["bottom"])))
        self.assertLessEqual({0.0, 2.0}, set(map(float, drawn_numbers(look.axes["left"]))))
        look.set("bottom", "step", 1e30)  # no 0 at 700
        settle(20)
        self.assertEqual(drawn_numbers(look.axes["bottom"]), [])

    def test_ends_beyond_any_graph(self) -> None:
        window = self.saved()
        look = window.graph_look
        look.open_dialog("bottom")
        for low, high, step in (
            ("-1.7e308", "1.7e308", "1"), ("1e99", "1.1e99", "1e98"), ("0", "5e-324", "5e-324"),
            ("1", "1.000000000000001", "1e-16"), ("700", "700", "1"), ("0", "1e-99", "1e-100"),
        ):
            for key, text in (("from", low), ("to", high), ("step", step), ("decimals", "50")):
                type_in(look.dialog, key, text)
            window.grab()
            settle(10)
        look.forget(look.axes["bottom"])
        self.assertAlmostEqual(look.plot.vb.viewRange()[0][0], 698.0, delta=2.0)

    def test_steps_that_need_their_digits(self) -> None:
        look = self.saved().graph_look
        look.set("bottom", "step", 2.5)
        look.set("left", "step", 0.25)
        settle(20)
        self.assertIn("702.5", drawn_numbers(look.axes["bottom"]))
        self.assertIn("1.25", drawn_numbers(look.axes["left"]))

    def test_the_numbers_of_a_scaled_axis(self) -> None:
        # The steps are typed as the axis counts, ten times what is drawn: the
        # numbers were 0, 12, 25, 38 on the page of a figure.
        window = self.line()
        window._scale_kind, window._x_scale, window._calibration_unit = "real", 10.0, "nm"
        window._update_axis_labels()
        look = window.graph_look
        axis = look.axes["bottom"]
        for low, high, typed, numbers in (
            (0.0, 50.0, {"step": 12.5}, ["0", "12.5", "25.0", "37.5", "50.0"]),
            (0.0, 2.0, {"minor": 1}, ["0", "0.5", "1.0", "1.5", "2.0"]),
        ):
            look.forget(axis)
            for key, value in {"from": low, "to": high, **typed}.items():
                look.set("bottom", key, value)
            settle(20)
            self.assertEqual(drawn_numbers(axis), numbers)
            page = Axis(*axis.range, axis).ticks(500.0, upright=False)[1]
            self.assertEqual([text for _place, text in page], numbers)

    def test_ticks_and_the_grid(self) -> None:
        look = self.saved().graph_look
        axis = look.axes["bottom"]
        look.plot.showGrid(x=True, y=True)
        self.assertIsNot(axis.grid, False)
        look.open_dialog("bottom")
        dialog = look.dialog
        self.assertEqual(grid_box(dialog), (True, True))
        self.assertFalse(dialog.cmb_ticks.isEnabled())  # lines in place of ticks
        type_in(dialog, "step", "10")  # grid lines at other places
        self.assertEqual((grid_box(dialog), axis.grid is False), ((True, True), False))
        tick_grid(dialog)
        self.assertEqual((grid_box(dialog), axis.grid), ((False, False), False))
        for side, text, length in (("inside", "Inside", -9), ("outside", "Outside", 9), ("none", "No ticks", 0)):
            choose_side(dialog, text)
            self.assertEqual((axis.own["ticks"], axis.style["tickLength"], axis.grid), (side, length, False))
            self.assertEqual(shown(dialog)["ticks"], (text, False))
        look.plot.showGrid(x=False, y=False)
        tick_grid(dialog)
        self.assertIsNot(axis.grid, False)
        dialog.btn_automatic.click()
        self.assertEqual((shown(dialog)["ticks"], axis.grid), (("Inside", True), False))
        self.assertEqual(axis.style["tickLength"], axis._usual["tickLength"])
        look.plot.showGrid(x=True, y=True)
        self.assertIsNot(axis.grid, False)

    def test_typing_over_a_title(self) -> None:
        look = self.saved().graph_look
        for name, title in (("bottom", "Energy <1> (keV)"), ("left", "Absorption (arb. units)")):
            axis = look.axes[name]
            real = axis.labelText
            double_click(look, axis.label.sceneBoundingRect().center())
            self.assertEqual(look.editor.text(), real)
            type_over(look, title)
            self.assertEqual((axis.label.toPlainText().strip(), axis.labelText), (title, real))
            double_click(look, axis.label.sceneBoundingRect().center())
            type_over(look, "not this", Qt.Key.Key_Escape)
            self.assertEqual(axis.label.toPlainText().strip(), title)
            double_click(look, axis.label.sceneBoundingRect().center())
            type_over(look, "")  # automatic again
            self.assertEqual(axis.label.toPlainText().strip(), real)
        self.assertNotIn("typed", look.state())
        self.assertIsNone(look.dialog)

    def test_the_legend(self) -> None:
        window = self.saved()
        look, legend = window.graph_look, window.legend
        usual = [label.text for _sample, label in legend.items]
        self.assertEqual(usual, ["w1 · Fe_plus", "w2 · Co_plus"])
        double_click(look, legend.items[1][1].sceneBoundingRect().center())
        self.assertEqual(look.editor.text(), "w2 · Co_plus")
        type_over(look, "C-")
        self.assertEqual([label.text for _sample, label in legend.items], ["w1 · Fe_plus", "C-"])
        self.assertEqual(window._dropped_profiles[0]["name"], "Co_plus")
        # Dragged to the right; it stays there, whatever fills it anew.
        viewport = window.plot_widget.viewport()
        start = on_screen(look, legend.items[0][1].sceneBoundingRect().center())
        before = legend.sceneBoundingRect()
        QTest.mousePress(viewport, LEFT, pos=start)
        for step in range(1, 11):
            QTest.mouseMove(viewport, start + QPoint(30 * step, 10 * step))
            settle(5)
        QTest.mouseRelease(viewport, LEFT, pos=start + QPoint(300, 100))
        after = legend.sceneBoundingRect()
        self.assertAlmostEqual(after.left() - before.left(), 300, delta=3)
        self.assertAlmostEqual(after.top() - before.top(), 100, delta=3)
        window.set_profile_name("Fe_other")
        self.assertEqual([label.text for _sample, label in legend.items], ["w1 · Fe_other", "C-"])
        self.assertAlmostEqual(legend.sceneBoundingRect().top(), after.top(), delta=1)
        double_click(look, legend.items[1][1].sceneBoundingRect().center())
        type_over(look, "")
        self.assertEqual(legend.items[1][1].text, "w2 · Co_plus")
        self.assertEqual(look.state().keys(), {"legend", "legend_shown"})

    def test_the_names_of_one_dataset_added_several_times_stay_with_their_curves(self) -> None:
        window = self.saved()
        look, legend = window.graph_look, window.legend
        for _copy in range(2):
            window.add_dropped_profile("co", "Co_plus", ENERGY, CO, unit="eV")
        window.add_dropped_profile("ni", "Ni_plus", ENERGY, CO, unit="eV")
        for row, name in ((1, "red"), (3, "blue"), (4, "nickel")):  # none for the second copy
            double_click(look, legend.items[row][1].sceneBoundingRect().center())
            type_over(look, name)
        names = {id(sample.item): label.text for sample, label in legend.items}
        self.assertEqual([*names.values()], ["w1 · Fe_plus", "red", "w3 · Co_plus (2)", "blue", "nickel"])
        window.remove_dropped_profile(0)
        self.assertEqual([label.text for _sample, label in legend.items], ["w1 · Fe_plus", "w2 · Co_plus (2)", "blue", "nickel"])
        for sample, label in legend.items[2:]:
            self.assertEqual(label.text, names[id(sample.item)])
        window.remove_dropped_profile(0)
        self.assertEqual([label.text for _sample, label in legend.items], ["w1 · Fe_plus", "blue", "nickel"])

    def test_a_double_click_on_a_curve_and_beside_it(self) -> None:
        window = self.saved()
        look, view = window.graph_look, window.plot_widget.getViewBox()
        double_click(look, view.mapViewToScene(QPointF(721.0, 1.5)))
        panel = window.curves_dialog
        self.assertTrue(panel.isVisible())
        self.assertEqual([curve.target for curve in panel.chosen()], ["dropped:0"])
        panel.hide()
        view.setRange(xRange=(700, 730), yRange=(0.9, 2.2), padding=0.0)
        settle(450)
        double_click(look, view.mapViewToScene(QPointF(714.0, 1.9)))  # beside: Autoscale, as before
        self.assertFalse(panel.isVisible())
        self.assertLess(view.viewRange()[0][0], 698.5)

    def test_compare_on_an_axis_turned_round(self) -> None:
        for window in (self.z(), self.line()):
            x = np.asarray(window._x)
            window.chk_compare_profile.setChecked(True)
            values = {"profile": 1.0 + x / x[-1], "x_values" if isinstance(window, ZProfileWindow) else "distance_axis": x}
            window.set_comparison_profile(**values, label="Co_plus")
            look, view, beside = window.graph_look, window.plot_widget.getViewBox(), window.right_axis.view
            for low, high in ((x[0], x[-1]), (x[-1], x[0]), (x[0], x[-1])):
                look.set("bottom", "from", float(low))
                look.set("bottom", "to", float(high))
                settle(20)
                for value in x[[2, -3]]:  # its points are where the axis has them
                    places = [one.mapViewToScene(QPointF(value, 1.0)).x() for one in (view, beside)]
                    self.assertAlmostEqual(*places, delta=0.1)
            # A name typed for Compare's curve is not that of the next one.
            window._set_profile_legend_visible(True)
            look.names[look.rows[1][1]] = "C+"
            window._refresh_profile_legend()
            self.assertEqual(window.legend.items[1][1].text, "C+")
            window.set_comparison_profile(**values, label="Co_minus")
            self.assertEqual(window.legend.items[1][1].text, "w2 · Co_minus")

    def test_autoscale_and_new_values_keep_the_typed_ends(self) -> None:
        window = self.z()
        look = window.graph_look
        look.set("bottom", "from", 700.0)
        look.set("left", "to", 5.0)
        window.plot_widget.getViewBox().setRange(xRange=(705, 710), padding=0)  # a zoom
        window.plot_widget.marquee.autoscale()
        self.assertAlmostEqual(look.plot.vb.viewRange()[0][0], 700.0)
        window.set_profile(2 * FE, ENERGY + 1, (0, 1, 0, 1), "Fe", x_label="energy (eV)", y_label="Mean")
        np.testing.assert_allclose(look.plot.vb.viewRange()[0], [700.0, 737.0])
        self.assertAlmostEqual(look.plot.vb.viewRange()[1][1], 5.0)
        # Its other end is the automatic one of a graph without a look.
        plain = self.z()
        plain.set_profile(2 * FE, ENERGY + 1, (0, 1, 0, 1), "Fe", x_label="energy (eV)", y_label="Mean")
        self.assertAlmostEqual(look.plot.vb.viewRange()[1][0], plain.plot_widget.viewRange()[1][0], places=6)

    def test_log_axes(self) -> None:
        look = self.saved().graph_look
        look.set("left", "from", 0.1)
        look.set("left", "to", 100.0)
        look.set("left", "step", 10.0)
        look.plot.ctrl.logYCheck.setChecked(True)
        settle(20)
        np.testing.assert_allclose(look.plot.vb.viewRange()[1], [-1.0, 2.0])
        self.assertTrue(drawn_numbers(look.axes["left"]))
        look.plot.ctrl.logYCheck.setChecked(False)
        settle(20)
        np.testing.assert_allclose(look.plot.vb.viewRange()[1], [0.1, 100.0])


class ValuesThatAreThereTests(GraphCase):
    def test_opening_the_dialog_sets_nothing(self) -> None:
        for window in (self.saved(), self.z(), self.line()):
            look = window.graph_look
            settle(30)
            picture = lambda: window.plot_widget.grab().toImage().copy(20, 0, 600, 400)  # (without the A of pyqtgraph)
            before, drawn = look.state(), picture()
            double_click(look, numbers_place(look, "left"))
            dialog = look.dialog
            for key in dialog.edits:  # from box to box
                dialog.edits[key].setFocus()
                leave(dialog, key)
            dialog.cmb_axis.setFocus()
            QTest.keyClick(dialog.cmb_axis, Qt.Key.Key_Up)
            self.assertEqual(dialog.axis, "bottom")
            QTest.mouseClick(dialog.btn_cancel, LEFT)
            settle(20)
            self.assertEqual(look.state(), before)
            self.assertEqual(picture(), drawn)

    def test_an_emptied_box_shows_the_automatic_value_when_it_is_left(self) -> None:
        look = self.saved().graph_look
        look.open_dialog("bottom")
        dialog = look.dialog
        automatic = shown(dialog)
        for key, text in (("title", "E (eV)"), ("from", "700"), ("step", "10"), ("minor", "1"), ("decimals", "2")):
            type_in(dialog, key, text)
            self.assertEqual(shown(dialog)[key], (text, False))
            type_in(dialog, key, "")
            self.assertEqual(dialog.edits[key].text(), "")
            leave(dialog, key)
            settle(30)
            found = shown(dialog)
            self.assertEqual({gray for _text, gray in found.values()}, {True}, key)
            self.assertEqual(found[key][0][:4], automatic[key][0][:4])  # (all of it again: 737.7 for 737.8)
            self.assertNotIn("typed", look.state())

    def test_gray_values_follow_and_black_ones_stay(self) -> None:
        look = self.saved().graph_look
        look.open_dialog("bottom")
        type_in(look.dialog, "to", "730")
        look.plot.vb.setRange(xRange=(705.0, 709.0), padding=0.0)
        settle(30)
        found = shown(look.dialog)
        self.assertEqual((found["from"], found["to"], found["step"][1]), (("705", True), ("730", False), True))
        numbers = [float(text) for text in drawn_numbers(look.axes["bottom"])]
        self.assertEqual(float(found["step"][0]), min(np.diff(sorted(numbers))))
        look.plot.ctrl.logYCheck.setChecked(True)
        look.dialog.show_axis("left")
        settle(30)
        found, ends = shown(look.dialog), look.plot.vb.viewRange()[1]
        self.assertAlmostEqual(float(found["to"][0]) / 10.0 ** ends[1], 1.0, delta=0.01)
        self.assertEqual((found["step"][0], found["minor"][0]), ("", ""))

    def test_typed_minor_ticks_leave_the_numbers(self) -> None:
        for window in (self.saved(), self.z(), self.line()):
            for name in ("bottom", "left"):
                look = window.graph_look
                before = {text for text in drawn_numbers(look.axes[name])}
                look.open_dialog(name)
                step = shown(look.dialog)["step"]
                type_in(look.dialog, "minor", "3")
                settle(30)
                self.assertEqual(shown(look.dialog)["step"], step)
                self.assertLessEqual(before, set(drawn_numbers(look.axes[name])))

    def test_the_values_of_an_axis_turned_round_and_scaled(self) -> None:
        look = self.line().graph_look
        look.plot.vb.invertX(True)
        look.axes["bottom"].setScale(10.0)
        look.plot.vb.setRange(xRange=(0.0, 20.0), padding=0.0)
        settle(30)
        look.open_dialog("bottom")
        found = shown(look.dialog)
        self.assertEqual((found["from"], found["to"], found["reverse"]), (("0", True), ("200", True), (True, True)))
        # (How many numbers have room is a matter of the computer's font.)
        numbers = sorted(map(float, drawn_numbers(look.axes["bottom"])))
        self.assertEqual(found["step"], (f"{numbers[1] - numbers[0]:g}", True))

    def test_text_size(self) -> None:
        look = self.saved().graph_look
        look.open_dialog("bottom")
        axis, heights = look.axes["bottom"], []
        for text in ("8", "24"):
            type_size(look, text, "bottom title", "bottom numbers")
            settle(30)
            heights.append((axis.label.boundingRect().height(), axis.size().height()))
            self.assertEqual(axis.style["tickFont"].pointSizeF(), float(text))
            self.assertIn("700", drawn_numbers(axis))
        self.assertTrue(all(small < large for small, large in zip(*heights)))
        type_size(look, "2", "bottom numbers")  # none that can be read
        self.assertNotEqual(axis.own.get("numbers_style"), {"size": 2.0})
        look.dialog.btn_automatic.click()  # not a box of the Axis dialog
        self.assertEqual(set(axis.own), {"title_style"} | axis.own.keys() & {"numbers_style"})
        for text in ("bottom title", "bottom numbers"):
            look.open_text_dialog(text)
            look.text_dialog.btn_automatic.click()
        self.assertEqual(axis.own, {})
        self.assertIsNone(axis.style["tickFont"])
        self.assertIsNone(look.axes["left"].style["tickFont"])


class TypedTextTests(GraphCase):
    def test_runs(self) -> None:
        for text, found in {
            "m_{spin}": (("m", 0), ("spin", -1)),
            "10^{-9} mbar": (("10", 0), ("−9", 1), (" mbar", 0)),
            "Fe L_{2,3}": (("Fe L", 0), ("2,3", -1)),
            r"\mu_{B}, \alpha, \Delta": (("µ", 0), ("B", -1), (", α, Δ", 0)),
            r"\AA^{-1}, \deg, \pm": (("Å", 0), ("−1", 1), (", °, ±", 0)),
            r"\mum \minus 5 \times 2\cdot3": (("µm − 5 × 2·3", 0),),
            "O^{2-} ^{n-type}": (("O", 0), ("2−", 1), (" ", 0), ("n-type", 1)),
            "^{}_{}": (), "": (),
        }.items():
            self.assertEqual(runs(text), tuple((*piece, {}) for piece in found), text)
        for text in ("Fe_plus", "x^2", "<b>", "\\", "a \\ b", "x_{2", "x^2}", "{a}", "\\Fe", "a-b", "x_"):
            self.assertEqual(runs(text), ((text, 0, {}),))
        self.assertEqual(typed_html("<b>_{a&b}"), "&lt;b&gt;<sub>a&amp;b</sub>")

    def test_titles_and_names_in_a_graph(self) -> None:
        window = self.saved()
        look, axis = window.graph_look, window.graph_look.axes["left"]
        double_click(look, axis.label.sceneBoundingRect().center())
        type_over(look, r"m_{spin} (\mu_{B}) <b> Fe_plus")
        self.assertEqual(axis.label.toPlainText().strip(), "mspin (µB) <b> Fe_plus")
        self.assertIn("vertical-align:sub", axis.label.toHtml())
        self.assertEqual((axis.labelText, axis.own["title"]), ("Mean value", r"m_{spin} (\mu_{B}) <b> Fe_plus"))
        double_click(look, window.legend.items[0][1].sceneBoundingRect().center())
        type_over(look, "Fe L_{3}, 10^{-9} mbar")
        label = window.legend.items[0][1]
        self.assertEqual(label.item.toPlainText(), "Fe L3, 10−9 mbar")
        self.assertIn("vertical-align:super", label.item.toHtml())
        double_click(look, label.sceneBoundingRect().center())
        self.assertEqual(look.editor.text(), "Fe L_{3}, 10^{-9} mbar")  # as it was typed
        type_over(look, "", Qt.Key.Key_Escape)
        # A name of the data is no typed one.
        window.set_profile_name("Fe_{3} \\mu")
        look.names.clear()
        window._refresh_profile_legend()
        self.assertEqual(window.legend.items[0][1].item.toPlainText(), "w1 · Fe_{3} \\mu")


class LegendInTheMenuTests(GraphCase):
    def test_a_graph_with_one_curve(self) -> None:
        for window in (self.line(), self.z()):
            look = window.graph_look
            self.assertFalse(window.legend.isVisible())
            self.assertFalse(choose_in_menu(look, "Legend"))
            self.assertTrue(window.legend.isVisible())
            self.assertEqual([label.text for _sample, label in window.legend.items], ["w1 · main line"])
            self.assertTrue(choose_in_menu(look, "Legend"))
            self.assertFalse(window.legend.isVisible())
            self.assertFalse(choose_in_menu(look, "Legend"))
            self.assertTrue(choose_in_menu(look, "Legend"))
            self.assertFalse(window.legend.isVisible())
            self.assertEqual(look.state(), {"legend_shown": False})

    def test_from_two_curves_on_as_before(self) -> None:
        set_plot_defaults(Preferences(plot_legend=True))
        self.addCleanup(set_plot_defaults, Preferences())
        window = SavedProfileWindow(
            "fe", "Fe", ENERGY, FE, x_label="Photon energy (eV)", y_label="", profile_type="z profile", source_name="Fe", x_unit="eV"
        )
        self.shown(window)
        self.assertFalse(window.legend.isVisible())
        window.add_dropped_profile("co", "Co", ENERGY, CO, unit="eV")
        self.assertTrue(window.legend.isVisible())
        self.assertEqual(window.graph_look.state(), {})
        self.assertTrue(choose_in_menu(window.graph_look, "Legend"))
        self.assertFalse(window.legend.isVisible())
        self.assertEqual(window.graph_look.state(), {"legend_shown": False})
        window.remove_dropped_profile(0)
        self.assertFalse(window.legend.isVisible())
        window.add_dropped_profile("co", "Co", ENERGY, CO, unit="eV")
        self.assertTrue(window.legend.isVisible())

    def test_the_legend_of_one_curve_after_another_was_there(self) -> None:
        window = self.line()
        choose_in_menu(window.graph_look, "Legend")
        window.chk_compare_profile.setChecked(True)
        window.set_comparison_profile(np.arange(40.0), np.arange(40.0))
        self.assertEqual(len(window.legend.items), 2)
        window.clear_comparison_profile()
        self.assertEqual(len(window.legend.items), 1)
        self.assertTrue(window.legend.isVisible())

    def test_axis_in_the_menu(self) -> None:
        window = LineSliceWindow()
        window.set_slice(np.arange(20.0), np.arange(9.0), np.ones((9, 20)), "Fe", ((0.0, 0.0), (19.0, 0.0)), 1)
        self.shown(window)
        for look in (self.saved().graph_look, window.graph_look):
            choose_in_menu(look, "Axis…")
            self.assertTrue(look.dialog.isVisible())
            self.assertEqual(look.dialog.axis, "bottom")
            look.dialog.show_axis("left")
            look.dialog.close()
            choose_in_menu(look, "Axis…")
            self.assertEqual(look.dialog.axis, "left")
        self.assertNotIn("Legend", [action.text() for action in window.plot.vb.menu.actions()])


class DefaultTests(GraphCase):
    def setUp(self) -> None:
        super().setUp()
        self.addCleanup(app_settings().remove, DEFAULTS_KEY)

    def test_new_graphs_of_the_kind_begin_with_it(self) -> None:
        window = self.saved()
        look = window.graph_look
        look.open_dialog("left")
        dialog = look.dialog
        for key, text in (("title", "I_{0}"), ("from", "0"), ("step", "0.5"), ("minor", "1"), ("decimals", "2")):
            type_in(dialog, key, text)
        type_size(look, "15", "left title", "left numbers")
        choose_side(dialog, "Outside")
        dialog.chk_frame.click()
        look.legend_place = [1.0, 0.0]
        QTest.mouseClick(dialog.btn_default, LEFT)
        style = {"minor": 1, "ticks": "outside", "decimals": 2, "title_style": {"size": 15.0}, "numbers_style": {"size": 15.0}}
        kept = {"frame": True, "legend_shown": True, "legend": [1.0, 0.0]}
        self.assertEqual(json.loads(app_settings().value(DEFAULTS_KEY)), {"saved": {"typed": {"left": style}, **kept}})
        new = self.saved().graph_look
        self.assertEqual(new.state(), {"typed": {"left": {**style, "of": "Mean value"}}, **kept})
        alone = SavedProfileWindow(
            "fe", "Fe", ENERGY, FE, x_label="E (eV)", y_label="", profile_type="z profile", source_name="Fe", x_unit="eV"
        )
        self.assertTrue(self.shown(alone).legend.isVisible())
        for other in (self.z(), self.line()):
            self.assertEqual(other.graph_look.state(), {})
        # Not what was typed for one graph, when the axis comes to show something else.
        new.set("left", "title", "typed")
        new.plot.ctrl.derivativeCheck.setChecked(True)
        self.assertEqual(new.axes["left"].own, style)
        # Another kind has its own, and all automatic is none.
        z = self.z().graph_look
        z.set("bottom", "ticks", "inside")
        z.save_default()
        self.assertEqual(set(json.loads(app_settings().value(DEFAULTS_KEY))), {"saved", "z"})
        z.open_dialog("bottom")
        z.dialog.btn_automatic.click()
        z.dialog.btn_default.click()
        self.assertEqual(set(json.loads(app_settings().value(DEFAULTS_KEY))), {"saved"})
        self.assertEqual(self.z().graph_look.state(), {})

    def test_a_legend_as_usual_clears_it(self) -> None:
        self.saved().graph_look.save_default()  # with the legend that saved() turns on
        look = self.saved().graph_look
        choose_in_menu(look, "Legend")
        self.assertFalse(look.has_legend())
        look.save_default()
        self.assertIsNone(app_settings().value(DEFAULTS_KEY))

    def test_a_live_window_closed_begins_anew(self) -> None:
        window = self.z()
        look = window.graph_look
        look.set("bottom", "decimals", 1)
        look.save_default()
        look.set("bottom", "decimals", 3)
        look.set("left", "title", "typed")
        window.close()
        settle(20)
        self.assertEqual(look.axes["bottom"].own, {"decimals": 1})
        self.assertEqual(look.axes["left"].own, {})
        window.set_profile(FE, ENERGY, (0, 1, 0, 1), "Fe", x_label="energy (keV)", y_label="Mean")  # another axis
        self.assertEqual(look.axes["bottom"].own, {"decimals": 1})

    def test_a_live_window_closed_keeps_the_legend_of_the_curves_that_stay(self) -> None:
        window = self.z()
        window.add_dropped_profile("co", "Co", ENERGY, CO, unit="eV")
        for shown in (True, False):
            choose_in_menu(window.graph_look, "Legend")
            self.assertEqual(window.legend.isVisible(), shown)
            window.close()
            window.set_profile(FE, ENERGY, (0, 1, 0, 1), "Fe", x_label="Photon energy (eV)", y_label="Mean")
            window.show()
            self.assertEqual(len(window.legend.items), 2)
            self.assertEqual(window.legend.isVisible(), shown)

    def test_damaged_settings(self) -> None:
        many = "1" + "0" * 400
        for kept in (
            "x", "[1]", '{"saved": 3}', '{"saved": {"typed": {"left": 4, "bottom": {"size": "x", "ticks": 1}}, "legend": 1}}',
            '{"saved": {"typed": {"left": {"ticks": ["none"], "size": %s}}, "legend": [%s, 0]}}' % (many, many),
        ):
            app_settings().setValue(DEFAULTS_KEY, kept)
            self.assertEqual(self.saved().graph_look.state(), {"legend_shown": True})


class LogNumbersTests(GraphCase):
    def test_a_log_axis_over_little_has_numbers(self) -> None:
        for low, high, scale in ((1.05, 1.85, 1.0), (12000.0, 19000.0, 1.0), (1.0, 1.9, 1.0), (1.05, 1.85, 2.0)):
            window = self.line()
            x = np.arange(40.0)
            window.set_profile(x, np.linspace(low, high, 40), 0.0, "Fe", ((0.0, 0.0), (39.0, 0.0)), 1, x_label="distance (px)")
            window.plot_widget.getPlotItem().ctrl.logYCheck.setChecked(True)
            axis = window.graph_look.axes["left"]
            axis.setScale(scale)
            settle(20)
            view = axis.range
            (step, places), = axis.tickValues(*view, 300)
            numbers = [float(text) for text in axis.tickStrings(places, scale, step)]
            self.assertGreater(len(numbers), 1)
            np.testing.assert_allclose(numbers, 10.0 ** np.array(places) * scale)
            np.testing.assert_allclose(np.diff(numbers), step)
            upwards = sorted(drawn_numbers(axis))
            self.assertGreater(len(upwards), 1)
            window.plot_widget.getPlotItem().getViewBox().invertY(True)  # from high to low: the same numbers
            settle(20)
            self.assertEqual(sorted(drawn_numbers(axis)), upwards)
            # Over more they are 1, 2, 3 … as before.
            levels = axis.tickValues(-0.1 - np.log10(scale), 1.1 - np.log10(scale), 300)
            shown = {float(f"{10.0**place * scale:.4g}") for _step, level in levels for place in level}
            self.assertLessEqual({1.0, 2.0, 3.0, 9.0, 10.0}, shown)
            self.assertEqual(axis.tickStrings([0.0], 1.0, None), ["1"])


class ForgottenTests(GraphCase):
    def test_a_scale_brings_the_axis_back(self) -> None:
        window = self.line()
        look, plain = window.graph_look, self.line()
        for name in ("bottom", "left"):
            look.set(name, "title", "typed")
            look.set(name, "from", 1.5)
        for one in (window, plain):
            one._scale_kind, one._x_scale, one._calibration_unit = "real", 2.0, "nm"
            one._update_axis_labels()
        self.assertEqual(look.axes["bottom"].label.toPlainText().strip(), "calibrated distance (nm)")
        self.assertEqual(look.state()["typed"], {"left": {"title": "typed", "from": 1.5, "of": "Signal"}})
        np.testing.assert_allclose(look.plot.vb.viewRange()[0], plain.plot_widget.viewRange()[0], atol=0.3)

    def test_plot_options(self) -> None:
        for box, gone in (("fftCheck", {"bottom", "left"}), ("derivativeCheck", {"left"}), ("phasemapCheck", {"bottom", "left"})):
            look = self.saved().graph_look
            for name in ("bottom", "left"):
                look.set(name, "title", "typed")
                look.set(name, "to", 800.0)
            getattr(look.plot.ctrl, box).setChecked(True)
            settle(20)
            self.assertEqual({name for name in look.axis_names() if not look.axes[name].own}, gone, box)
            self.assertNotIn("typed", look.state())  # nor kept, as the option is not
            getattr(look.plot.ctrl, box).setChecked(False)
            self.assertEqual(set(look.state().get("typed", {})), {"bottom", "left"} - gone)  # it does not come back

    def test_a_scale_of_z_and_another_unit(self) -> None:
        window = self.z()
        look = window.graph_look
        look.set("bottom", "title", "typed")
        window.set_z_display_scale(start=0.0, step=1.0)
        self.assertEqual(look.state(), {})
        look.set("bottom", "title", "typed")
        window.set_profile(FE, ENERGY, (0, 1, 0, 1), "Fe", x_label="energy (keV)", y_label="Mean")
        self.assertEqual(look.state(), {})

    def test_closed_the_next_profile_is_another_one(self) -> None:
        window = self.z()
        look = window.graph_look
        dress(look)
        look.open_dialog("left")
        window.close()
        settle(20)
        self.assertEqual(look.state(), {})
        self.assertFalse(look.dialog.isVisible())


class AnotherDatasetTests(GraphCase):
    """A live window that comes to show another dataset: the spectrum of C- had
    the name typed for that of C+."""

    def check(self, window, measure) -> None:
        look = window.graph_look
        measure("Fe_plus", "1")
        window.add_dropped_profile("co", "Co_plus", ENERGY, CO, unit="eV")
        look.set_legend(True)
        settle(20)

        def name(row: int, text: str) -> None:
            double_click(look, look.legend.items[row][1].sceneBoundingRect().center())
            type_over(look, text)

        def names() -> list[str]:
            return [label.text for _sample, label in look.legend.items]

        first, _co = names()
        name(0, "plus")
        name(1, "cobalt")
        look.set("left", "title", "Yield")
        measure("Fe_plus", "1")  # another region of it
        self.assertEqual(names(), ["plus", "cobalt"])
        self.assertIsNone(window.findChild(QLabel, "window_message"))
        measure("Fe_minus", "2")
        self.assertEqual(names(), [first, "cobalt"])
        self.assertEqual(look.names, {"co": "cobalt"})  # what is kept with it, and goes into a figure
        said = window.findChild(QLabel, "window_message")
        self.assertIn("Another dataset. Kept from the one before: titles.", said.accessibleDescription())
        self.assertEqual(look.axes["left"].own, {"title": "Yield"})
        name(0, "minus")
        measure("Fe_plus", "1")
        self.assertEqual(names(), ["plus", "cobalt"])
        measure("Fe_minus_1", "2")  # renamed
        self.assertEqual(names(), ["minus", "cobalt"])

    def test_z_profile(self) -> None:
        window = self.z()
        window.set_profile(FE, ENERGY, (0, 1, 0, 1), "Fe", x_label="energy (eV)", y_label="Mean", analysis_metadata={"source": {"item_id": "1"}})
        self.check(window, lambda name, item_id: window.set_profile(
            FE, ENERGY, (0, 1, 0, 1), name, x_label="energy (eV)", y_label="Mean",
            analysis_metadata={"source": {"item_id": item_id, "name": name}},
        ))

    def test_line_profile(self) -> None:
        window = LineProfileWindow()
        self.shown(window)
        self.check(window, lambda name, item_id: window.set_profile(
            ENERGY, FE, 0.0, name, ((0.0, 0.0), (39.0, 0.0)), 1, x_label="distance (px)",
            analysis_metadata={"source": {"item_id": item_id, "name": name}},
        ))


class OnlyTheLookTests(GraphCase):
    """With everything typed over, each number, name and unit that leaves the
    graph is the same."""

    def compare(self, make, more=lambda window: []) -> None:
        plain, typed = make(), make()
        dress(typed.graph_look)
        settle(30)
        self.assertEqual(typed.graph_look.axes["bottom"].label.toPlainText().strip(), "typed bottom (nm)")
        for what in (self.numbers, more):
            for one, other in zip(what(plain), what(typed), strict=True):
                np.testing.assert_equal(other, one)

    def numbers(self, window) -> list:
        found = [window.profile_values_text(), window._operation_profile_data(), window._shown_x_label(), window._shown_x_unit()]
        exporter = CSVExporter(window.plot_widget.getPlotItem())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "out.csv"
            exporter.export(str(path))
            found.append(path.read_text(encoding="utf-8"))
        found.append([(curve.item.getOriginalDataset(), curve.own_x) for curve in window._info_cursor_curves()])
        cursor = window.make_info_cursor()
        cursor.show()
        cursor.move_to(window._x[30])  # (it starts in the middle of the view)
        found += [cursor.bar.text(), cursor.values()]
        found.append(window._scale_hint())
        bar = getattr(window, "operations_bar", None)
        if bar is not None:
            found += [bar._region_as_shown(1.0, 2.0), bar._over_energies()]
        return found

    def test_saved_profile(self) -> None:
        def more(window) -> list:
            # Another curve in keV goes where the graph's real unit has it.
            window.add_dropped_profile("k", "keV", ENERGY / 1000, CO, unit="keV")
            return [window._dropped_profiles[-1]["x"], [entry["name"] for entry in window._dropped_profiles]]

        self.compare(self.saved, more)

    def test_line_profile_and_its_scale(self) -> None:
        def more(window) -> list:
            window._scale_kind, window._x_scale, window._calibration_unit = "real", 2.0, "nm"
            window._update_axis_labels()
            return [window.profile_values_text(), window.drawn_scales(), window._shown_x_label(), window.scale_state()]

        self.compare(self.line, more)

    def test_z_profile(self) -> None:
        self.compare(self.z)

    def test_pictures_have_the_look(self) -> None:
        plain, window = self.saved(), self.saved()
        dress(window.graph_look)
        settle(30)
        self.assertNotEqual(render_view(plain.plot_widget), render_view(window.plot_widget))
        svg = SVGExporter(window.plot_widget.scene()).export(toBytes=True).decode()
        for text in ("typed bottom (nm)", "typed main", "typed co"):
            self.assertIn(text, svg)
        self.assertNotIn("Photon energy", svg)


class KeptTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True

    def test_with_the_experiment(self) -> None:
        window = self.window
        data = np.arange(5.0)[:, None, None] * np.ones((5, 12, 14)) + np.arange(14.0)
        item_id = window.add_stack_to_experiment(ImageStack(data, name="Fe"))
        display = window.display_experiment_item(item_id)
        window._set_active_window(item_id, display)
        display.viewer.set_selection_geometry({"type": "rectangle", "bounds": (2.0, 2.0, 4.0, 4.0)})
        window.plot_z_profile(source_display=display)
        window.save_z_profile()
        display.viewer.set_selection_geometry({"type": "rectangle", "bounds": (5.0, 2.0, 4.0, 4.0)})
        window.save_z_profile()
        display.viewer._set_line_roi_points(QPointF(1.0, 5.0), QPointF(9.0, 5.0))
        display.viewer.set_line_profile_defined(True)
        window.plot_line_profile(source_display=display)
        window.plot_line_slice(source_display=display)
        one, two = [item for item in window.experiment.items() if item.profile is not None]
        saved = window.display_saved_profile(one)
        window._add_dropped_profiles(saved, [two.item_id])
        saved._set_profile_legend_visible(True)
        window.show_saved_profiles_overview(item_id)
        overview = window.saved_profile_overview_windows[item_id]
        (graph,) = overview.graph_looks
        settle(50)
        window._mark_experiment_clean()
        window._update_modified_marker()
        self.assertFalse(window.isWindowModified())
        for look in (saved.graph_look, overview.graph_looks[graph], window.z_profile_window.graph_look, window.line_profile_window.graph_look):
            dress(look)
            look.legend_place = [0.75, 0.25]
        plane = window.line_slice_window.graph_look
        plane.set("left", "title", "typed")
        plane.set("bottom", "step", 2.0)
        plane.set_frame(True)
        window._update_modified_marker()
        self.assertTrue(window.isWindowModified())
        overview.show_analyses(overview.analyses)  # its graphs are made anew
        kept = [
            saved.graph_look.state(), overview.graph_looks[graph].state(), window.z_profile_window.graph_look.state(),
            window.line_profile_window.graph_look.state(), plane.state(),
        ]
        self.assertTrue(all(kept))
        ranges = saved.plot_widget.viewRange()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "look.h5"
            self.assertTrue(window.save_experiment_file(path))
            self.assertTrue(window.open_experiment_file(path, confirm_unsaved=False))
        settle(50)
        window._update_modified_marker()
        self.assertFalse(window.isWindowModified())
        (_key, saved), = window._all_saved_profile_entries()
        overview = window.saved_profile_overview_windows[item_id]
        self.assertEqual(kept, [
            saved.graph_look.state(), overview.graph_looks[graph].state(), window.z_profile_window.graph_look.state(),
            window.line_profile_window.graph_look.state(), window.line_slice_window.graph_look.state(),
        ])
        np.testing.assert_allclose(saved.plot_widget.viewRange(), ranges)
        self.assertEqual(saved.legend.items[1][1].text, f"typed {two.item_id}")
        self.assertEqual(one.name, saved._profile_name)

    def test_what_is_being_typed_is_saved_and_asked_about(self) -> None:
        window = self.window
        item_id = window.add_stack_to_experiment(ImageStack(np.arange(168.0).reshape(1, 12, 14), name="Fe"))
        display = window.display_experiment_item(item_id)
        window._set_active_window(item_id, display)
        look = display.viewer.look

        def begin(text: str) -> None:
            for _try in range(100):  # (the Operations Panel comes to the front a moment later)
                look.edit_title(look.axes["left"])
                if QApplication.focusWidget() is look.editor:
                    break
                display.activateWindow()
                settle(10)
            look.editor.selectAll()
            QTest.keyClicks(look.editor, text)
            self.assertNotEqual(look.axes["left"].own.get("title"), text)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "look.h5"
            begin("Height (µm)")
            self.assertTrue(window.save_experiment_file(path))
            self.assertFalse(window._experiment_has_unsaved_changes())
            self.assertTrue(window.open_experiment_file(path, confirm_unsaved=False))
        display = window.stack_display_windows[item_id]
        look = display.viewer.look
        self.assertEqual(look.axes["left"].own, {"title": "Height (µm)"})
        window._mark_experiment_clean()
        begin("Width")
        window._suppress_close_save_prompt = False
        with patch.object(window, "_confirm_close_with_unsaved_changes", return_value=False) as asked:
            self.assertFalse(window.close())
        window._suppress_close_save_prompt = True
        asked.assert_called_once()
        self.assertEqual(look.axes["left"].own, {"title": "Width"})

    def test_an_opened_experiment_keeps_its_own_look(self) -> None:
        self.addCleanup(app_settings().remove, DEFAULTS_KEY)
        window = self.window
        data = np.arange(5.0)[:, None, None] * np.ones((5, 12, 14)) + np.arange(14.0)
        item_id = window.add_stack_to_experiment(ImageStack(data, name="Fe"))
        display = window.display_experiment_item(item_id)
        window._set_active_window(item_id, display)
        display.viewer.set_selection_geometry({"type": "rectangle", "bounds": (2.0, 2.0, 4.0, 4.0)})
        window.plot_z_profile(source_display=display)
        window.save_z_profile()
        display.viewer._set_line_roi_points(QPointF(1.0, 5.0), QPointF(9.0, 5.0))
        display.viewer.set_line_profile_defined(True)
        window.plot_line_profile(source_display=display)
        window.line_profile_window.graph_look.set_legend(True)
        (item,) = [item for item in window.experiment.items() if item.profile is not None]
        window.display_saved_profile(item)
        window.show_saved_profiles_overview(item_id)

        def looks() -> list:
            (_key, saved), = window._all_saved_profile_entries()
            (overview,) = window.saved_profile_overview_windows[item_id].graph_looks.values()
            return [look.state() for look in (
                saved.graph_look, overview, window.z_profile_window.graph_look, window.line_profile_window.graph_look
            )]

        self.assertEqual(looks(), [{}, {}, {}, {"legend_shown": True}])
        default = {"frame": True, "typed": {"left": {"ticks": "outside"}}}
        app_settings().setValue(DEFAULTS_KEY, json.dumps(dict.fromkeys(("saved", "z", "line"), default)))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "look.h5"
            self.assertTrue(window.save_experiment_file(path))
            self.assertTrue(window.open_experiment_file(path, confirm_unsaved=False))
        settle(50)
        self.assertEqual(looks(), [{}, {}, {}, {"legend_shown": True}])
        self.assertTrue(window.line_profile_window.legend.isVisible())
        window._update_modified_marker()
        self.assertFalse(window.isWindowModified())
        # A new window begins with it.
        for _key, saved in window._all_saved_profile_entries():
            saved.close()
        settle(30)
        self.assertTrue(window.display_saved_profile(item).graph_look.framed())

    def test_what_is_saved_and_calculated_from_a_graph(self) -> None:
        window = self.window
        data = np.arange(5.0)[:, None, None] * np.ones((5, 12, 14)) + np.arange(14.0)
        item_id = window.add_stack_to_experiment(ImageStack(data, name="Fe"))
        display = window.display_experiment_item(item_id)
        window._set_active_window(item_id, display)
        display.viewer.set_selection_geometry({"type": "rectangle", "bounds": (2.0, 2.0, 4.0, 4.0)})
        window.plot_z_profile(source_display=display)
        display.viewer._set_line_roi_points(QPointF(1.0, 5.0), QPointF(9.0, 5.0))
        display.viewer.set_line_profile_defined(True)
        window.plot_line_profile(source_display=display)
        line, z_profile = window.line_profile_window, window.z_profile_window
        line._scale_kind, line._x_scale, line._calibration_unit = "real", 2.0, "nm"
        line._calibration_reference = (2.0, 1.0)
        line._update_axis_labels()

        def results() -> list:
            known = {item.item_id for item in window.experiment.items()}
            window.save_z_profile()
            window.save_line_profile()
            new = [item for item in window.experiment.items() if item.item_id not in known]
            self.assertEqual(len(new), 2)
            found = []
            for item in new:
                axis = item.profile.dims[0]
                metadata = get_analysis_metadata(item)
                found += [
                    item.profile.values, item.profile.coords[axis].values, dict(item.profile.coords[axis].attrs),
                    item.profile.attrs.get("units"), metadata["result"], metadata["parameters"], item.kind,
                ]
            for target in (line, z_profile):
                found += [
                    window._profile_target_axis_labels(target), window._is_energy_curve(target), window._is_xps_curve(target),
                    window._profile_target_label(target),
                ]
            return found

        plain = results()
        for graph in (line, z_profile):
            dress(graph.graph_look)
            graph.graph_look.set("bottom", "title", "Binding energy (eV)")
        np.testing.assert_equal(results(), plain)

    def test_what_a_file_may_hold(self) -> None:
        window = SavedProfileWindow(
            "fe", "Fe", ENERGY, FE, x_label="energy (eV)", y_label="", profile_type="z profile", source_name="Fe", x_unit="eV"
        )
        self.addCleanup(dispose, window)
        look = window.graph_look
        for state in (None, [], "x", {"typed": 1}, {"typed": {"left": {"from": "a", "step": -1, "ticks": 3, "minor": True, "decimals": 1e9}}},
                      {"typed": {"left": {"ticks": ["none"]}}}, {"typed": {"left": {"ticks": {}, "size": 10**400, "decimals": 10**400}}},
                      {"typed": {"left": {"from": float("nan"), "to": float("inf")}}}, {"legend": [10**400, 0]},
                      {"names": [1], "legend": ["a", 1], "frame": "no"}, {"names": {"main": 3}, "legend": [float("nan"), 0]}):
            look.restore(state)
            self.assertEqual(look.state(), {}, state)


if __name__ == "__main__":
    unittest.main()
