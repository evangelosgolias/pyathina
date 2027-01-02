"""The title above a graph: typed over, taken away and brought back, kept with
the look, and on the page of a figure."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import app_settings, use_isolated_settings

use_isolated_settings()

import numpy as np
import pyqtgraph as pg
import xarray as xr
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QLabel

from pyathina.graph_look import DEFAULTS_KEY, GraphLook
from tests.main_window_case import MainWindowTestCase
from tests.settled import settle
from tests.test_axis_dialog import LEFT, GraphCase, double_click, type_over
from tests.test_figure_axes import PageAxesTestCase


def title_of(look) -> str:
    """As it is read above the graph."""
    label = look.plot.titleLabel
    return label.item.toPlainText() if label.isVisible() else ""


def on_title(look) -> QPointF:
    return look.plot.titleLabel.sceneBoundingRect().center()


def tick_title(look) -> bool:
    """Right-click > Title; whether it was ticked."""
    menu = look.plot.vb.menu
    menu.aboutToShow.emit()
    entry = next(action for action in menu.actions() if action.text() == "Title")
    ticked = entry.isChecked()
    entry.trigger()
    settle(20)
    return ticked


class TitleTests(GraphCase):
    def test_typed_over_and_taken_away(self) -> None:
        for window in (self.saved(), self.line()):
            with self.subTest(type(window).__name__):
                look, plot = window.graph_look, window.plot_widget.getPlotItem()
                usual, state, high = title_of(look), look.state(), plot.vb.height()
                self.assertTrue(usual)
                double_click(look, on_title(look))
                self.assertEqual(look.editor.text(), usual)
                type_over(look, "Not this", Qt.Key.Key_Escape)
                self.assertEqual((title_of(look), look.state()), (usual, state))
                double_click(look, on_title(look))
                type_over(look, "m_{spin} of <Fe> & Co")
                self.assertEqual(title_of(look), "mspin of <Fe> & Co")
                self.assertEqual(look.state()["title"], "m_{spin} of <Fe> & Co")
                double_click(look, on_title(look))
                self.assertEqual(look.editor.text(), "m_{spin} of <Fe> & Co")
                type_over(look, usual)
                self.assertEqual((title_of(look), look.state()), (usual, state))
                # Nothing typed: no title, and its room is the graph's.
                double_click(look, on_title(look))
                type_over(look, " ")
                self.assertEqual(title_of(look), "")
                self.assertAlmostEqual(plot.vb.height(), high + 30.0, delta=1.0)
                plot.setTitle("Another title of the window")
                self.assertEqual(title_of(look), "")
                plot.setTitle(usual)
                self.assertFalse(tick_title(look))
                self.assertEqual((title_of(look), look.state()), (usual, state))
                self.assertEqual(plot.vb.height(), high)

    def test_the_menu_hides_a_typed_title_and_brings_it_back(self) -> None:
        look = self.saved().graph_look
        menu = [action.text() for action in look.plot.vb.menu.actions()]
        self.assertEqual(menu[menu.index("Title") :][:3], ["Title", "Legend", "Axis…"])
        double_click(look, on_title(look))
        type_over(look, "Fe L_{3}")
        look.plot.setTitle("Of the window")  # (a dataset that gets another name)
        self.assertEqual(title_of(look), "Fe L3")
        self.assertTrue(tick_title(look))
        self.assertEqual(title_of(look), "")
        self.assertFalse(tick_title(look))
        self.assertEqual(title_of(look), "Fe L3")

    def test_a_graph_without_a_title_gets_one(self) -> None:
        widget = pg.PlotWidget()
        look = GraphLook(widget, widget.getPlotItem())
        self.shown(widget)
        high = widget.getPlotItem().vb.height()
        self.assertFalse(tick_title(look))
        self.assertIsNotNone(look.editor)
        type_over(look, "Fe")
        self.assertEqual(title_of(look), "Fe")
        self.assertTrue(tick_title(look))
        self.assertEqual(widget.getPlotItem().vb.height(), high)
        tick_title(look)
        double_click(look, on_title(look))
        type_over(look, "")
        self.assertEqual((title_of(look), look.title), ("", None))

    def test_a_long_title_does_not_push_the_graph_out_of_its_window(self) -> None:
        look = self.saved().graph_look
        wide = look.plot.vb.width()
        double_click(look, on_title(look))
        type_over(look, "A very long title of this graph " * 6)
        self.assertEqual(look.plot.vb.width(), wide)

    def test_while_one_draws_the_title_is_left_alone(self) -> None:
        look = self.saved().graph_look
        look.is_drawing = lambda: True
        double_click(look, on_title(look))
        self.assertIsNone(look.editor)

    def test_kept_and_not_kept(self) -> None:
        self.addCleanup(app_settings().remove, DEFAULTS_KEY)
        window = self.z()
        look, usual = window.graph_look, title_of(window.graph_look)
        look.set_title("Typed", shown=False)
        look.save_default()
        kept = look.state()
        self.assertEqual((kept["title"], kept["title_shown"]), ("Typed", False))
        new = self.z().graph_look
        self.assertEqual(title_of(new), usual)  # no title belongs to all graphs
        new.restore(kept)
        self.assertEqual(title_of(new), "")
        tick_title(new)
        self.assertEqual(title_of(new), "Typed")
        for bad in ({"title": 3}, {"title": " "}, {"title": ["x"], "title_shown": "no"}, {}):
            new.restore(bad)
            self.assertEqual(title_of(new), usual, bad)
        # The next live profile is another one.
        look.restore(kept)
        window.close()
        window.show()
        settle(20)
        self.assertEqual(look.state(), {})

    def test_another_dataset_says_what_stays(self) -> None:
        window = self.saved()
        look = window.graph_look
        look.curves_of({"main": "a"})
        look.set_title("Fe")
        look.curves_of({"main": "b"})
        self.assertEqual(title_of(look), "Fe")
        said = window.findChild(QLabel, "window_message")
        self.assertIn("Kept from the one before: the title above it.", said.accessibleDescription())


class KeptTests(MainWindowTestCase):
    def test_duplicate_graph(self) -> None:
        window = self.window
        item = window.experiment.add_profile(xr.DataArray(np.arange(9.0), dims=("x",)), name="scan_014", kind="console")
        window.display_experiment_item(item.item_id)
        graph = window.saved_profile_windows[item.item_id]
        graph.graph_look.set_title("Fe L_{3}")
        graph.activateWindow()
        settle(40)
        other = window.duplicate_graph()
        self.assertIsNot(other, graph)
        self.assertEqual([title_of(one.graph_look) for one in (graph, other)], ["Fe L3"] * 2)


class PageTests(PageAxesTestCase):
    def test_a_typed_title_stands_on_the_page(self) -> None:
        graph = self.graph("C+", "C-")
        figure = self.still(self.figure())
        before = figure.laid.panels[0].drawn.room
        words = self.texts(figure)
        graph.graph_look.set_title("m_{spin} of Fe")
        figure.look_again(at_once=True)
        settle(40)
        one = figure.laid.panels[0]
        self.assertEqual(one.drawn.said["title"], "m_{spin} of Fe")
        self.assertGreater(one.drawn.room[1], before[1] + 10.0)
        self.assertGreater(len(self.texts(figure)), len(words))
        # Typed over on the page, for this panel only.
        place = figure.view._inside(one, one.drawn.words["title"])
        at = figure.view.on_screen(place.center().x(), place.center().y(), 0, 0).topLeft().toPoint()
        QTest.mouseDClick(figure.view, LEFT, pos=at)
        self.assertEqual(figure.view.editor.text(), "m_{spin} of Fe")
        figure.view.editor.selectAll()
        QTest.keyClicks(figure.view.editor, "Fe")
        QTest.keyClick(figure.view.editor, Qt.Key.Key_Return)
        self.assertIn("Fe", self.texts(figure))
        self.assertEqual(graph.graph_look.title, "m_{spin} of Fe")
        figure.undo()
        self.assertEqual(figure.laid.panels[0].panel.words, {})


if __name__ == "__main__":
    unittest.main()
