"""The names in a legend in another order, by dragging them there."""

from __future__ import annotations

import os
import random
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QPoint, QPointF
from PyQt6.QtTest import QTest

from pyathina.lineslice import LineSliceWindow
from tests.qt_cleanup import dispose
from tests.settled import settle
from tests.test_axis_dialog import CO, ENERGY, LEFT, GraphCase, choose_in_menu, double_click, on_screen, type_over
from tests.test_axis_dialog_windows import WINDOWS, WindowCase, drag, pages
from tests.test_figure_axes import PageAxesTestCase
from tests.test_graph_title import on_title, title_of


def names(look) -> list[str]:
    return [label.item.toPlainText() for _sample, label in look.legend.items]


def middle(look, row: int) -> QPoint:
    return on_screen(look, look.legend.items[row][1].sceneBoundingRect().center())


def drag_name(look, row: int, by: QPoint, *, let_go: bool = True) -> None:
    viewport, start = look.plot.getViewWidget().viewport(), middle(look, row)
    QTest.mouseMove(viewport, start)
    settle(15)
    QTest.mousePress(viewport, LEFT, pos=start)
    for step in range(1, 9):
        QTest.mouseMove(viewport, start + by * step / 8)
        settle(15)
    if let_go:
        QTest.mouseRelease(viewport, LEFT, pos=start + by)
        settle(20)


def drag_to(look, row: int, place: int, **how) -> None:
    """Onto the far half of the name that is in that place now."""
    off = 6 if place > row else -6
    drag_name(look, row, middle(look, place) + QPoint(0, off) - middle(look, row), **how)


class LegendOrderTests(GraphCase):
    def four(self):
        window = self.saved()
        window.add_dropped_profile("ni", "Ni_plus", ENERGY, 0.5 * CO, unit="eV")
        window.add_dropped_profile("mn", "Mn_plus", ENERGY, 0.3 * CO, unit="eV")
        settle(30)
        return window, window.graph_look

    def test_dragged_up_and_down(self) -> None:
        window, look = self.four()
        fe, co, ni, mn = names(look)
        curve = {name: sample.item for name, (sample, _label) in zip(names(look), look.legend.items)}
        place = look.legend.sceneBoundingRect()
        painted = [item for item in look.plot.vb.addedItems]
        state = look.state()
        heard = []
        look.changed.connect(lambda: heard.append(1))
        for row, to, wanted in (
            (3, 0, [mn, fe, co, ni]), (0, 2, [fe, co, mn, ni]), (1, 3, [fe, mn, ni, co]), (2, 1, [fe, ni, mn, co]), (0, 1, [ni, fe, mn, co]),
        ):
            drag_to(look, row, to)
            self.assertEqual(names(look), wanted, (row, to))
            for name, (sample, _label) in zip(names(look), look.legend.items):
                self.assertIs(sample.item, curve[name])
        self.assertEqual(len(heard), 5)
        self.assertEqual(look.legend.sceneBoundingRect(), place)
        self.assertEqual(look.plot.vb.addedItems, painted)
        self.assertEqual(look.state(), {**state, "legend_order": ["ni", "main", "mn", "co"]})
        # A name typed for a curve, and a curve that is renamed, keep the place.
        double_click(look, look.legend.items[2][1].sceneBoundingRect().center())
        self.assertEqual(look.editor.text(), mn)
        type_over(look, "manganese")
        self.assertEqual(names(look), [ni, fe, "manganese", co])
        self.assertEqual(look.names, {"mn": "manganese"})
        window.set_profile_name("Fe_other")
        self.assertEqual(names(look), [ni, "w1 · Fe_other", "manganese", co])

    def test_a_line_shows_where(self) -> None:
        _window, look = self.four()
        line, before = look._goes_here, names(look)
        self.assertFalse(line.isVisible())
        drag_to(look, 0, 2, let_go=False)
        self.assertTrue(line.isVisible())
        between = [look.legend.items[row][1].sceneBoundingRect().center().y() for row in (2, 3)]
        self.assertTrue(between[0] < line.sceneBoundingRect().center().y() < between[1])
        self.assertEqual(names(look), before)
        viewport = look.plot.getViewWidget().viewport()
        at = middle(look, 0) + QPoint(0, 7)  # back in its own place
        QTest.mouseMove(viewport, at)
        settle(15)
        self.assertFalse(line.isVisible())
        QTest.mouseRelease(viewport, LEFT, pos=at)
        settle(15)
        self.assertEqual((names(look), look.legend_order), (before, []))

    def test_a_name_dragged_out_takes_the_legend_along(self) -> None:
        _window, look = self.four()
        before, place = names(look), look.legend.sceneBoundingRect()
        drag_name(look, 1, QPoint(240, 120))
        self.assertEqual((names(look), look.legend_order), (before, []))
        after = look.legend.sceneBoundingRect()
        self.assertAlmostEqual(after.left() - place.left(), 240, delta=3)
        self.assertAlmostEqual(after.top() - place.top(), 120, delta=3)
        # By the line beside a name it moves at once.
        sample = look.legend.items[0][0].sceneBoundingRect().center()
        start, viewport = on_screen(look, sample), look.plot.getViewWidget().viewport()
        QTest.mousePress(viewport, LEFT, pos=start)
        for step in range(1, 7):
            QTest.mouseMove(viewport, start + QPoint(0, 5 * step))
            settle(15)
        QTest.mouseRelease(viewport, LEFT, pos=start + QPoint(0, 30))
        self.assertEqual(names(look), before)
        self.assertAlmostEqual(look.legend.sceneBoundingRect().top() - after.top(), 30, delta=3)

    def test_hidden_new_and_removed_curves(self) -> None:
        window, look = self.four()
        fe, co, ni, mn = names(look)
        drag_to(look, 3, 0)
        window._set_dropped_profile_visible(0, False)  # Co
        self.assertEqual(names(look), [mn, fe, ni])
        drag_to(look, 2, 0)
        window.add_dropped_profile("o", "O_plus", ENERGY, CO, unit="eV")
        self.assertEqual(names(look)[:3], [ni, mn, fe])
        self.assertIn("O_plus", names(look)[3])
        window._set_dropped_profile_visible(0, True)
        self.assertEqual(names(look)[:4], [ni, mn, fe, co])
        self.assertIn("O_plus", names(look)[4])

    def test_added_again_it_comes_last(self) -> None:
        window, look = self.four()
        fe, co, ni, mn = names(look)
        drag_to(look, 3, 0)
        window.remove_dropped_profile(2)
        window.add_dropped_profile("mn", "Mn_plus", ENERGY, 0.3 * CO, unit="eV")
        self.assertEqual(names(look), [fe, co, ni, mn])

    def test_a_copy_does_not_take_the_place_of_the_first(self) -> None:
        window, look = self.four()
        drag_to(look, 1, 0)  # Co
        window.add_dropped_profile("co", "Co_plus", ENERGY, CO, unit="eV")
        window.remove_dropped_profile(0)
        keys = [key for _curve, key, _usual in look.rows_in_order()]
        self.assertEqual(keys, ["main", "ni", "mn", "co"])

    def test_a_curve_that_goes_while_its_name_is_dragged(self) -> None:
        window, look = self.four()
        drag_to(look, 3, 0, let_go=False)
        window.remove_dropped_profile(2)
        at, viewport = middle(look, 1), look.plot.getViewWidget().viewport()
        QTest.mouseMove(viewport, at)
        settle(15)
        self.assertFalse(look._goes_here.isVisible())
        QTest.mouseRelease(viewport, LEFT, pos=at)
        self.assertEqual((len(names(look)), look.legend_order), (3, []))

    def test_one_dataset_several_times(self) -> None:
        window = self.saved()
        look = window.graph_look
        for _copy in range(2):
            window.add_dropped_profile("co", "Co_plus", ENERGY, CO, unit="eV")
        for row, name in ((1, "red"), (2, "blue"), (3, "green")):
            double_click(look, look.legend.items[row][1].sceneBoundingRect().center())
            type_over(look, name)
        drag_to(look, 3, 0)
        self.assertEqual(names(look), ["green", "w1 · Fe_plus", "red", "blue"])
        window.remove_dropped_profile(0)  # the red one
        self.assertEqual(names(look), ["green", "w1 · Fe_plus", "blue"])

    def test_kept(self) -> None:
        _window, look = self.four()
        drag_to(look, 3, 1)
        kept, order = look.state(), names(look)
        other = self.four()[1]
        usual = names(other)
        other.restore(kept)
        self.assertEqual(names(other), order)
        for bad in (None, 3, "main", [], [["x"], None, 4], {"main": 1}):
            other.restore({"legend_order": bad})
            self.assertEqual(names(other), usual, bad)

    def test_many_drags(self) -> None:
        _window, look = self.four()
        want, dice = names(look), random.Random(14)
        for _step in range(25):
            row, to = dice.sample(range(4), 2)
            drag_to(look, row, to)
            want.insert(to, want.pop(row))
            self.assertEqual(names(look), want, (row, to))


class WindowTests(WindowCase):
    def test_the_graphs_of_the_tools_and_the_plane(self) -> None:
        """Their titles and the order in their legends."""
        for name in ("plane", *WINDOWS):
            if name == "plane":
                window = self.plane()
                pairs = [(lambda: None, [window.graph_look])]
            else:
                window = self.open(name)
                pairs = pages(window)
            for show, graphs in pairs:
                show()
                settle(60)
                for number, look in enumerate(graphs):
                    with self.subTest(window=name, graph=number):
                        before, size = title_of(look), window.size()
                        double_click(look, on_title(look)) if before else choose_in_menu(look, "Title")
                        type_over(look, "m_{spin}")
                        self.assertEqual(title_of(look), "mspin")
                        self.assertTrue(choose_in_menu(look, "Title"))
                        self.assertEqual(title_of(look), "")
                        look.set_title(None)
                        self.assertEqual((title_of(look), window.size()), (before, size))
                        if look.legend is None or len(look.rows) < 2:
                            continue
                        look.set_legend(True)
                        settle(30)
                        want = names(look)
                        drag_to(look, 1, 0)
                        want.insert(0, want.pop(1))
                        self.assertEqual(names(look), want)

    def test_the_edge_of_a_range_under_the_legend(self) -> None:
        """It can be taken there; the inside of the range gives way."""
        window = self.open("background")
        look, edge = window.looks[0], window.range_region.lines[0]
        look.set_legend(True)
        settle(30)
        area, before = look.legend.sceneBoundingRect(), window.range_region.getRegion()
        start = QPointF(edge.mapToScene(QPointF(0.0, 0.0)).x(), area.center().y())
        self.assertTrue(area.contains(start))
        drag(look, start, (60.0, 0.0))
        self.assertGreater(window.range_region.getRegion()[0], before[0] + 1.0)
        self.assertEqual(look.legend.sceneBoundingRect(), area)

    def plane(self):
        window = LineSliceWindow()
        window.set_slice(np.arange(20.0), np.arange(9.0), np.ones((9, 20)), "Fe", ((0.0, 0.0), (19.0, 0.0)), 1)
        self.addCleanup(dispose, window)
        window.resize(700, 560)
        window.show()
        settle(60)
        return window


class PageTests(PageAxesTestCase):
    def test_the_legend_on_the_page(self) -> None:
        graph = self.graph("C+", "C-", "sum")
        look = graph.graph_look
        figure = self.still(self.figure())
        drawn = lambda: sorted(  # noqa: E731
            (key for key in figure.laid.panels[0].drawn.words if key.startswith("curve:")),
            key=lambda key: figure.laid.panels[0].drawn.words[key].top(),
        )
        curves = lambda: [curve.key for curve in figure.contents[figure.page.panels()[0].key].curves]  # noqa: E731
        usual, painted = drawn(), curves()
        self.assertEqual(usual, painted)
        look.set_legend(True)
        settle(30)
        drag_to(look, 2, 0)
        figure.look_again(at_once=True)
        settle(30)
        self.assertEqual(drawn(), [usual[2], usual[0], usual[1]])
        self.assertEqual(curves(), painted)


if __name__ == "__main__":
    unittest.main()
