"""The look of a graph on the page of a figure: that of its window, what is
typed on the page itself, and the same in every file."""

from __future__ import annotations

import os
import re
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QByteArray, QPoint, QPointF, QSize, Qt
from PyQt6.QtGui import QImage, QPainter
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QMessageBox, QPushButton

from pyathina.figure_clipboard import render_view
from pyathina.figure_files import bitmap, write_page
from pyathina.figure_panels import SMALL, _wrapped, text_width
from pyathina.graph_axis import MOST_TICKS
from pyathina.graph_text import runs
from pyathina.plot_defaults import set_plot_defaults
from pyathina.preferences import Preferences
from pyathina.project_io import load_experiment_hdf5, save_experiment_hdf5
from tests import test_figure_window as figure_window_tests
from tests.test_axis_dialog import choose_side, leave, shown, type_in
from tests.settled import settle

LEFT = Qt.MouseButton.LeftButton
BOTTOM = {"title": "E − E₀ (eV)", "from": 701.0, "to": 729.0, "step": 7.0, "minor": 1, "ticks": "inside", "decimals": 1}


class PageAxesTestCase(figure_window_tests.FigureTestCase):
    USUAL = ["700", "705", "710", "715", "720", "725", "730"]

    def dressed(self, *names):
        """A graph with a look of its own, and a figure with it."""
        graph = self.graph(*(names or ("C+", "C-")))
        look = graph.graph_look
        for key, value in BOTTOM.items():
            look.set("bottom", key, value)
        look.set("left", "from", 0.0)
        look.set_frame(True)
        look.names["main"] = "sigma plus"
        look.legend_place = [1.0, 1.0]
        look.show_legend(look.rows)
        return graph, self.still(self.figure())

    def still(self, figure):
        figure.resize(760, 640)
        figure._timer.stop()
        self.app.processEvents()
        return figure

    @staticmethod
    def numbers(figure, axis="bottom", number=0) -> dict[str, float]:
        """The numbers of an axis and the values at their places."""
        panel = figure.laid.panels[number].panel
        one = figure.contents[panel.key].axes[axis]
        return {text: round(one.start + place / 500.0 * (one.end - one.start), 6) for place, text in one.ticks(500.0, upright=False)[1]}

    texts = staticmethod(figure_window_tests.ChangedDataTests.texts)
    whole_experiment_copied = figure_window_tests.ChangedDataTests.whole_experiment_copied

    def dialog(self, figure, axis="bottom", number=0):
        """The Axis dialog, by a double-click on the numbers."""
        one = figure.laid.panels[number]
        place = figure.view._inside(one, one.drawn.numbers[axis])
        at = figure.view.on_screen(place.center().x(), place.center().y(), 0, 0).topLeft().toPoint()
        QTest.mouseDClick(figure.view, LEFT, pos=at)
        QTest.mouseRelease(figure.view, LEFT, pos=at)
        settle(30)
        self.assertIsNotNone(figure.axis_dialog)
        self.assertTrue(figure.axis_dialog.isVisible())
        return figure.axis_dialog


class FromTheWindowTests(PageAxesTestCase):
    def test_the_panel_has_the_look_of_its_window(self) -> None:
        graph, figure = self.dressed()
        self.assertEqual(self.numbers(figure), {"707.0": 707.0, "714.0": 714.0, "721.0": 721.0, "728.0": 728.0})
        content = figure.contents[figure.page.panels()[0].key]
        self.assertEqual((content.axes["bottom"].start, content.axes["bottom"].end, content.axes["left"].start != 0.0), (701.0, 729.0, True))
        self.assertEqual(content.axes["left"].end, 0.0)  # (its lower end)
        marks = content.axes["bottom"].ticks(280.0, upright=False)[0]
        self.assertEqual([round(701.0 + place / 10.0, 6) for place, level in marks if level == 1], [703.5, 710.5, 717.5, 724.5])
        texts = self.texts(figure)
        self.assertIn("sigma plus", texts)
        self.assertIn("C-", texts)
        self.assertIn("E − E", "".join(texts))
        self.assertNotIn("Photon energy (eV)", texts)
        self.assertEqual(figure.problems(), [])
        drawn = figure.laid.panels[0].drawn
        self.assertAlmostEqual(drawn.legend.left(), drawn.legend_free.right())
        # What the calculations read is as it was.
        self.assertEqual(graph.plot_widget.getPlotItem().getAxis("bottom").labelText, "Photon energy (eV)")
        # It follows, and Undo takes that back.
        graph.graph_look.set("bottom", "step", 10.0)
        figure.look_again(at_once=True)
        self.assertEqual(list(self.numbers(figure)), ["710.0", "720.0"])
        figure.undo()
        self.assertEqual(list(self.numbers(figure)), ["707.0", "714.0", "721.0", "728.0"])
        figure.redo()
        self.assertEqual(list(self.numbers(figure)), ["710.0", "720.0"])

    def test_without_a_typed_look_the_page_is_as_before(self) -> None:
        self.graph("C+", "C-")
        figure = self.still(self.figure())
        self.assertNotIn("graph_look", figure.page.panels()[0].look)
        self.assertEqual(list(self.numbers(figure)), self.USUAL)
        self.assertEqual(figure.page.panels()[0].axes, {})

    def test_a_dataset_in_another_unit_has_the_usual_look(self) -> None:
        graph, figure = self.dressed()
        item, key = self.item_of(graph), figure.page.panels()[0].key
        figure.set_word(key, "left", "TEY")
        dialog = self.dialog(figure, "left")
        type_in(dialog, "step", "1500")
        graph.close()
        figure.look_again(at_once=True)
        profile = item.profile
        profile = profile.assign_coords(x=("x", profile.x.values / 1000.0, {"long_name": "Photon energy", "units": "keV"}))
        item.profile = profile
        figure.refresh()
        panel = figure.page.panels()[0]
        self.assertEqual(set(panel.look["graph_look"]["typed"]), {"left"})
        self.assertIn("Photon energy (keV)", self.texts(figure))
        self.assertTrue(all(0.69 < value < 0.74 for value in self.numbers(figure).values()), self.numbers(figure))
        self.assertEqual(panel.axes["left"]["step"], 1500.0)  # the other axis shows what it did

    def test_a_range_typed_from_high_to_low_turns_no_axis_in_another_unit(self) -> None:
        graph = self.graph("C+")
        for key, value in (("from", 720.0), ("to", 702.0)):
            graph.graph_look.set("bottom", key, value)
        item, figure = self.item_of(graph), self.still(self.figure())
        axis = lambda: figure.contents[figure.page.panels()[0].key].axes["bottom"]
        self.assertEqual((axis().start, axis().end), (720.0, 702.0))
        graph.close()
        figure.look_again(at_once=True)
        profile = item.profile
        item.profile = profile.assign_coords(x=("x", profile.x.values / 1000.0, {"long_name": "Photon energy", "units": "keV"}))
        for _again in range(2):  # (the look is kept without the typed range)
            figure.refresh()
            self.assertLess(axis().start, 0.7)
            self.assertGreater(axis().end, 0.73)
        figure.choose(figure.page.panels()[0].key)
        figure.show_window()
        window = figure.followed(figure.page.panels()[0].key)
        self.assertFalse(window.plot_widget.getViewBox().xInverted())

    def test_a_plot_option_forgets_what_was_typed_on_the_page(self) -> None:
        graph = self.graph("C+")
        figure = self.still(self.figure())
        type_in(self.dialog(figure, "left"), "step", "500")
        type_in(self.dialog(figure, "bottom"), "step", "5")
        graph.plot_widget.getPlotItem().ctrl.derivativeCheck.setChecked(True)
        figure.look_again(at_once=True)
        self.assertEqual(set(figure.page.panels()[0].axes), {"bottom"})
        # What is typed for the derivative is on the page, which keeps the option too.
        graph.graph_look.set("left", "title", "dI/dE")
        figure.look_again(at_once=True)
        self.assertIn("dI/dE", self.texts(figure))

    def test_a_live_line_profile_saved_for_the_page(self) -> None:
        columns = np.mgrid[0:40, 0:60][1]
        source = self.image("Fe", 100 + 50 * np.sin(2 * np.pi * columns / 8.0))
        source.viewer._set_line_roi_points(QPointF(0.5, 1.0), QPointF(5.0, 1.0))
        source.viewer.set_line_profile_defined(True)
        self.window.plot_line_profile(source_display=source)
        live = self.window.line_profile_window
        live.scale_to_line_length(2.0, "µm")
        for key, value in {"title": "d (µm)", "from": 0.5, "to": 1.5, "step": 0.5, "decimals": 2}.items():
            live.graph_look.set("bottom", key, value)
        figure = self.still(self.figure())
        number = next(n for n, panel in enumerate(figure.page.panels()) if panel.kind == "graph")
        self.assertEqual(self.numbers(figure, number=number), {"0.50": 0.5, "1.00": 1.0, "1.50": 1.5})
        self.assertIn("d (µm)", self.texts(figure, number))

    def test_a_live_graph_with_its_own_saved_profile_added(self) -> None:
        image = self.image("Fe", self.rng.random((6, 16, 16)))
        self.window._set_active_window(image.item_id, image)
        image.show_roi(True)
        self.window.plot_z_profile()
        live = self.window.z_profile_window
        self.window.save_z_profile()
        saved = self.window._saved_live_graph(live)
        self.window._add_dropped_profiles(live, [saved.item_id])
        live.graph_look.names[saved.item_id] = "saved"
        figure = self.still(self.figure())
        panel = next(panel for panel in figure.page.panels() if panel.kind == "graph")
        self.assertEqual(panel.item_id, saved.item_id)
        curves = figure.contents[panel.key].curves
        # Each with a key of its own: a name typed on the page is for one of them.
        self.assertEqual([curve.key for curve in curves], [f"curve:{saved.item_id}", f"curve:{saved.item_id}:2"])
        self.assertEqual([curve.name for curve in curves], [saved.name, "saved"])


class TypedOnThePageTests(PageAxesTestCase):
    def test_it_stays_apart_from_the_window(self) -> None:
        graph, figure = self.dressed()
        before = graph.graph_look.state()
        dialog = self.dialog(figure)
        self.assertEqual(shown(dialog), {
            "title": ("E − E₀ (eV)", False), "from": ("701", False), "to": ("729", False), "step": ("7", False),
            "minor": ("1", False), "decimals": ("1", False), "ticks": ("Inside", False), "reverse": (False, True),
            "labels": ("Numbers and title", True),
        })
        self.assertEqual([label.text() for label in dialog.units], ["eV", "eV"])
        self.assertTrue(dialog.chk_frame.isChecked())
        type_in(dialog, "step", "14")
        type_in(dialog, "from", "705")
        self.assertEqual(list(self.numbers(figure)), ["714.0", "728.0"])
        self.assertEqual(figure.contents[figure.page.panels()[0].key].axes["bottom"].start, 705.0)
        self.assertEqual(graph.graph_look.state(), before)
        # The window goes on, and what was typed here stays.
        graph.graph_look.set("bottom", "decimals", 0)
        graph.graph_look.set("bottom", "step", 3.0)
        figure.look_again(at_once=True)
        self.assertEqual(list(self.numbers(figure)), ["714", "728"])
        self.assertEqual(dialog.edits["decimals"].text(), "0")  # the dialog follows
        # An empty box is automatic, whatever the window has.
        type_in(dialog, "step", "")
        self.assertEqual(figure.page.panels()[0].axes["bottom"]["step"], None)
        self.assertNotEqual(list(self.numbers(figure)), ["714", "728"])
        type_in(dialog, "step", "3")  # as the window has it: no choice of the page
        self.assertNotIn("step", figure.page.panels()[0].axes["bottom"])
        dialog.chk_frame.click()
        self.assertIs(figure.page.panels()[0].axes["frame"], False)
        self.assertFalse(figure.contents[figure.page.panels()[0].key].frame)

    def test_a_box_is_one_step_for_undo(self) -> None:
        self.graph("C+")
        figure = self.still(self.figure())
        panel = lambda: figure.page.panels()[0]
        dialog = self.dialog(figure)
        type_in(dialog, "from", "705")
        type_in(dialog, "to", "725")
        type_in(dialog, "title", "Energy (eV)")
        self.assertEqual(panel().axes["bottom"], {"from": 705.0, "to": 725.0, "of": "Photon energy (eV)"})
        self.assertEqual(panel().words, {"bottom": "Energy (eV)"})
        self.assertEqual(len(figure._undo), 3)
        figure.undo()
        self.assertEqual((panel().words, dialog.edits["title"].text()), ({}, "Photon energy (eV)"))
        figure.undo()
        self.assertEqual((panel().axes["bottom"].get("to"), shown(dialog)["to"]), (None, ("731.4", True)))
        figure.redo()
        self.assertEqual((panel().axes["bottom"]["to"], dialog.edits["to"].text()), (725.0, "725"))
        type_in(dialog, "to", "x")  # no number: as it is
        type_in(dialog, "to", "720")
        dialog.btn_automatic.click()
        self.assertEqual((panel().axes, panel().words), ({}, {}))
        figure.undo()
        self.assertEqual(panel().axes["bottom"]["to"], 720.0)
        figure.remove_panel(panel().key)
        self.assertIsNone(figure.axis_dialog)

    def test_all_automatic_over_a_typed_window(self) -> None:
        _graph, figure = self.dressed()
        self.dialog(figure).btn_automatic.click()
        self.assertIn("Photon energy (eV)", self.texts(figure))
        self.assertGreater(len(self.numbers(figure)), 2)
        self.assertNotIn("707.0", self.numbers(figure))
        self.assertEqual(figure.problems(), [])
        self.assertEqual(len(figure._undo), 1)

    def test_too_many_ticks_are_not_drawn(self) -> None:
        self.graph("C+")
        figure = self.still(self.figure())
        dialog = self.dialog(figure)
        type_in(dialog, "step", "0.0001")
        content = figure.contents[figure.page.panels()[0].key]
        self.assertLessEqual(len(content.axes["bottom"].ticks(300.0, upright=False)[0]), MOST_TICKS)
        choose_side(dialog, "No ticks")
        self.assertEqual(figure.page.panels()[0].axes["bottom"]["ticks"], "none")

    def test_a_log_axis_and_one_turned_round(self) -> None:
        graph = self.graph("C+")
        graph.plot_widget.getPlotItem().ctrl.logYCheck.setChecked(True)
        figure = self.still(self.figure())
        dialog = self.dialog(figure, "left")
        type_in(dialog, "from", "100")
        type_in(dialog, "to", "10000")
        axis = figure.contents[figure.page.panels()[0].key].axes["left"]
        self.assertEqual((round(axis.start, 9), round(axis.end, 9)), (4.0, 2.0))
        dialog = self.dialog(figure, "bottom")
        type_in(dialog, "from", "725")
        type_in(dialog, "to", "705")
        axis = figure.contents[figure.page.panels()[0].key].axes["bottom"]
        self.assertEqual((axis.start, axis.end), (725.0, 705.0))

    def test_a_zoom_of_the_window_goes_before_a_typed_range(self) -> None:
        graph = self.graph("C+")
        look, view = graph.graph_look, graph.plot_widget.getViewBox()
        look.set("bottom", "from", 701.0)
        look.set("bottom", "to", 729.0)
        # The left end and the width of the first do not add up to its right end.
        for y in ([1577.6160307743035, 6756.754494078487], [1500.0, 6500.0]):
            view.setRange(xRange=(714.5, 721.5), yRange=y, padding=0.0)
            figure = self.still(self.figure())
            key = figure.page.panels()[0].key
            axes = figure.contents[key].axes
            self.assertEqual([axes["bottom"].start, axes["bottom"].end, axes["left"].end, axes["left"].start], [714.5, 721.5, *y])
            self.assertEqual(figure.page.panel(key).look["view_range"], [[714.5, 721.5], y])
            figure.close()

    def test_other_counts_leave_the_zoom_along_x(self) -> None:
        """The data reach elsewhere along y only: there the typed ends hold."""
        graph = self.graph("C+")
        look, view = graph.graph_look, graph.plot_widget.getViewBox()
        look.set("bottom", "from", 701.0)
        look.set("left", "from", 0.0)
        figure = self.still(self.figure())
        view.setXRange(714.5, 721.5, padding=0.0)
        figure.look_again(at_once=True)
        panel = figure.page.panels()[0]
        graph.close()
        item = self.window.experiment.get(panel.item_id)
        item.profile = item.profile * 3.0
        figure.refresh()
        axes = figure.contents[panel.key].axes
        self.assertEqual((axes["bottom"].start, axes["bottom"].end, axes["left"].end), (714.5, 721.5, 0.0))
        self.assertGreater(axes["left"].start, float(np.nanmax(item.profile)))

    def test_a_double_click_on_the_numbers_of_an_image(self) -> None:
        self.image("Fe")
        figure = self.still(self.figure())
        figure.choose(figure.page.panels()[0].key)
        figure._set_option("scale", "axes")
        one = figure.laid.panels[0]
        place = figure.view._inside(one, one.drawn.numbers["left"]).center()
        at = figure.view.on_screen(place.x(), place.y(), 0, 0).topLeft().toPoint()
        QTest.mouseDClick(figure.view, LEFT, pos=at)
        QTest.mouseRelease(figure.view, LEFT, pos=at)
        self.assertEqual(figure.axis_dialog.axis, "left")
        self.assertIsNone(figure.view.editor)

    def test_the_dialog_opens_with_what_the_panel_shows(self) -> None:
        self.graph("C+")
        figure = self.still(self.figure())
        dialog = self.dialog(figure)
        found = shown(dialog)
        self.assertEqual({gray for _text, gray in found.values()}, {True})
        self.assertEqual([found[key][0] for key in ("title", "ticks", "decimals")], ["Photon energy (eV)", "Inside", "0"])
        numbers = [int(text) for text in self.texts(figure) if re.fullmatch(r"7\d\d", text)]
        self.assertEqual(float(found["step"][0]), min(np.diff(sorted(numbers))))
        self.assertTrue(dialog.findChildren(QPushButton))
        self.assertNotIn("Save default", [button.text() for button in dialog.findChildren(QPushButton) if button.isVisible()])
        type_in(dialog, "minor", "1")  # the numbers stay
        self.assertEqual(shown(dialog)["step"], found["step"])
        figure.undo()
        figure._undo.clear()
        for key in dialog.edits:
            dialog.edits[key].setFocus()
            leave(dialog, key)
        dialog.show_axis("left")
        low, high = figure.contents[figure.page.panels()[0].key].axes["left"].end, figure.contents[figure.page.panels()[0].key].axes["left"].start
        self.assertAlmostEqual(float(shown(dialog)["from"][0]), low, delta=0.01 * (high - low))
        self.assertAlmostEqual(float(shown(dialog)["to"][0]), high, delta=0.01 * (high - low))
        self.assertEqual((figure.page.panels()[0].axes, len(figure._undo)), ({}, 0))

    def test_the_names_stay_with_another_dataset(self) -> None:
        graph = self.graph("C+", "C-")
        added = graph._dropped_profiles[0]["item_id"]
        self.window._add_dropped_profiles(graph, [added])  # the same once more
        look = graph.graph_look
        look.names = {key: name for (_curve, key, _usual), name in zip(look.rows, ("first", "second", "third"))}
        look.show_legend(look.rows)
        figure = self.still(self.figure())
        key = figure.page.panels()[0].key
        names = lambda: [(curve.name, curve.typed) for curve in figure.contents[key].curves]
        self.assertEqual(names(), [("first", True), ("second", True), ("third", True)])
        figure.set_dataset(key, added)
        self.assertEqual(names(), [("first", True), ("second", True), ("third", True)])

    def test_grid_lines_on_the_page(self) -> None:
        graph = self.graph("C+")
        figure = self.still(self.figure())
        drawn = lambda: [step for step in figure.laid.panels[0].drawn.inside.steps if step[0] == "drawLine"]
        self.assertEqual(drawn(), [])  # the grid that every window has stays out, as before
        choose_side(self.dialog(figure), "Grid lines")
        self.assertGreater(len(drawn()), 5)
        self.assertEqual(shown(figure.axis_dialog)["ticks"], ("Grid lines", False))
        choose_side(figure.axis_dialog, "Inside")
        self.assertEqual(drawn(), [])
        graph.graph_look.set("left", "ticks", "grid")
        figure.look_again(at_once=True)
        self.assertGreater(len(drawn()), 5)

    def test_the_legend_of_one_curve(self) -> None:
        graph = self.graph("C+")
        figure = self.still(self.figure())
        figure.choose(figure.page.panels()[0].key)
        self.assertIsNone(figure.laid.panels[0].drawn.legend)
        QTest.mouseClick(figure.chk_legend, LEFT, pos=QPoint(8, figure.chk_legend.height() // 2))
        self.assertIsNotNone(figure.laid.panels[0].drawn.legend)
        self.assertIn("C+", self.texts(figure))
        QTest.mouseClick(figure.chk_legend, LEFT, pos=QPoint(8, figure.chk_legend.height() // 2))
        self.assertIsNone(figure.laid.panels[0].drawn.legend)
        # Chosen in the window, it is on the page while nobody chose there.
        figure.undo()
        figure.undo()
        graph.graph_look.set_legend(True)
        figure.look_again(at_once=True)
        self.assertIsNotNone(figure.laid.panels[0].drawn.legend)
        figure.page.panels()[0].legend = False
        graph.close()
        figure.look_again(at_once=True)
        figure.choose(figure.page.panels()[0].key)
        figure.show_window()
        self.assertFalse(figure.followed(figure.page.panels()[0].key).legend.isVisible())

    def test_a_legend_turned_off_in_the_window(self) -> None:
        graph = self.graph("C+", "C-")
        figure = self.still(self.figure())
        legend = lambda: figure.laid.panels[0].drawn.legend is not None
        self.assertEqual((graph.legend.isVisible(), legend()), (False, True))  # nobody chose: each as usual
        for shown in (True, False):
            graph.graph_look.set_legend(shown)
            figure.look_again(at_once=True)
            self.assertEqual((graph.legend.isVisible(), legend()), (shown, shown))

    def test_a_graph_nobody_touched_opened_again(self) -> None:
        self.graph("C+", "C-")
        self.still(self.figure())
        self.save_and_open()
        (figure,) = self.window.figure_windows.values()
        graph = self.still(figure).followed(figure.page.panels()[0].key)
        graph.graph_look.set("left", "from", 0.0)
        figure.look_again(at_once=True)
        self.assertIsNotNone(figure.laid.panels[0].drawn.legend)

    def opened_with_another_preference(self, before: bool, *, hidden: bool) -> None:
        self.addCleanup(set_plot_defaults, Preferences())
        set_plot_defaults(Preferences(plot_legend=before))
        graph = self.graph("C+", "C-")
        if hidden:
            graph._set_dropped_profile_visible(0, False)
        legends = lambda graph, figure: (graph.legend.isVisible(), figure.laid.panels[0].drawn.legend is not None)
        saved = legends(graph, self.still(self.figure()))
        set_plot_defaults(Preferences(plot_legend=not before))
        self.save_and_open()
        (figure,) = self.window.figure_windows.values()
        graph = self.still(figure).followed(figure.page.panels()[0].key)
        figure.look_again(at_once=True)  # (it has come to rest after Open)
        graph.plot_widget.getViewBox().setRange(xRange=(703.0, 712.0), padding=0.0)  # a zoom only
        figure.look_again(at_once=True)
        self.assertEqual(figure.contents[figure.page.panels()[0].key].axes["bottom"].start, 703.0)
        self.assertEqual(legends(graph, figure), saved)

    def test_another_window_size_after_open_leaves_the_plot_options_of_the_page(self) -> None:
        graph = self.graph("C+")
        graph.plot_widget.getPlotItem().ctrl.derivativeCheck.setChecked(True)
        graph.graph_look.set("bottom", "title", "typed")
        graph.graph_look.drawing.set_records([{"kind": "line", "pin": "window", "points": [[0.2, 0.2], [0.6, 0.6]]}])
        figure = self.still(self.figure())
        top = lambda figure: figure.contents[figure.page.panels()[0].key].curves[0].y.max()
        derivative = top(figure)
        self.save_and_open()
        (figure,) = self.window.figure_windows.values()
        self.still(figure).look_again(at_once=True)  # (it has come to rest after Open)
        panel = figure.page.panels()[0]
        window, before = figure.followed(panel.key), panel.look["plot"]
        window.resize(window.width() + 150, window.height() + 60)
        settle(30)
        figure.look_again(at_once=True)
        self.assertGreater(panel.look["plot"][0], before[0] + 100)  # the line keeps its share of the graph
        self.assertEqual(top(figure), derivative)
        self.assertIn("typed", self.texts(figure))

    def test_a_legend_nobody_chose_opened_with_the_preference_on(self) -> None:
        self.opened_with_another_preference(False, hidden=False)

    def test_a_legend_nobody_chose_opened_with_the_preference_off(self) -> None:
        self.opened_with_another_preference(True, hidden=True)


class TurnedImageTests(PageAxesTestCase):
    """An image is turned in place: on a square one the units and the ends of
    the axes stay the same, but k_x is k_y now."""

    def setUp(self) -> None:
        super().setUp()
        yes = patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes)
        yes.start()
        self.addCleanup(yes.stop)

    def panel(self, figure):
        key = figure.page.panels()[0].key
        figure.look_again(at_once=True)
        one = figure.contents[key]
        return figure.page.panel(key), one, {name: (axis.start, axis.end) for name, axis in one.axes.items()}, " ".join(figure.problems())

    def test_what_was_typed_on_the_page(self) -> None:
        window = self.image("map")
        figure = self.still(self.figure())
        key = figure.page.panels()[0].key
        figure.choose(key)
        figure._set_option("scale", "axes")
        _panel, _one, usual, _said = self.panel(figure)
        self.dialog(figure, "top")
        type_in(figure.axis_dialog, "title", "k_{x}")
        type_in(figure.axis_dialog, "from", "0.5")
        type_in(figure.axis_dialog, "to", "1.5")
        panel, one, axes, said = self.panel(figure)
        self.assertEqual((axes["top"], panel.words, said), ((0.5, 1.5), {"top": "k_{x}"}, ""))
        self.save_and_open()  # the turns are kept with it
        figure = self.window.open_figure(self.window.experiment.figures()[0].figure_id)
        self.still(figure)
        panel, one, axes, said = self.panel(figure)
        self.assertEqual((axes["top"], said), ((0.5, 1.5), ""))
        self.window._overwrite_with_rotation(panel.item_id, 90.0, False)
        panel, one, axes, said = self.panel(figure)
        self.assertEqual(axes, usual)
        self.assertIn("Its axis title was typed before the image was turned or flipped.", said)
        self.dialog(figure, "top")
        type_in(figure.axis_dialog, "title", "k_{y}")
        type_in(figure.axis_dialog, "from", "0.5")
        panel, one, axes, said = self.panel(figure)
        self.assertEqual((axes["top"][0], panel.words, said), (0.5, {"top": "k_{y}"}, ""))

    def test_a_panel_whose_window_was_closed(self) -> None:
        window = self.image("map")
        item_id, look = window.item_id, window.viewer.look
        look.set("top", "title", "k_{x}")
        look.set("top", "from", 0.5)
        layer = window.viewer.drawing_layer
        layer.replace_records([
            {"kind": "text", "text": "K", "pin": "image", "points": [[0.6, 1.2]]},
            {"kind": "scalebar", "length": 0.5, "units": "µm", "pin": "figure", "points": [[0.1, 0.9]]},
        ])
        figure = self.still(self.figure())
        figure.choose(figure.page.panels()[0].key)
        figure._set_option("scale", "axes")
        window.close()
        settle(20)
        panel, one, axes, said = self.panel(figure)
        self.assertEqual((axes["top"][0], [record["kind"] for record in one._records], said), (0.5, ["text", "scalebar"], ""))
        self.window.display_experiment_item(item_id)
        self.window._overwrite_with_rotation(item_id, 90.0, False)
        panel, one, axes, said = self.panel(figure)
        self.assertLess(axes["top"][0], 0.1)
        self.assertNotIn("title", one.axes["top"].own)
        self.assertEqual([record["kind"] for record in one._records], ["scalebar"])
        self.assertIn("The image was turned or flipped since; left out: what was typed for its axes, text and shapes, the place it showed.", said)
        self.dialog(figure, "top")
        type_in(figure.axis_dialog, "from", "0.5")  # as it was in the window once
        self.assertEqual(self.panel(figure)[2]["top"][0], 0.5)
        # As before the turn, all of it is right again.
        backup = next(item for item in self.window.experiment.items() if item.kind == "backup")
        self.window.restore_experiment_backup(backup.item_id)
        panel, one, axes, said = self.panel(figure)
        self.assertEqual([record["kind"] for record in one._records], ["text", "scalebar"])
        self.assertEqual((one.axes["top"].own["title"], said), ("k_{x}", ""))


class NewValuesTests(PageAxesTestCase):
    """The values of a saved profile change in place: what is automatic fits
    them, the typed ends and a zoom stay."""

    def typed(self, ends, log: bool = False):
        graph = self.graph("C+")
        if log:
            graph.plot_widget.getPlotItem().ctrl.logYCheck.setChecked(True)
            graph.plot_widget.marquee.autoscale()
        for one in ends:
            graph.graph_look.set(*one)
        return graph

    def change(self, item, factor: float = 1.0, last: float = 730.0) -> None:
        profile = item.profile
        x = ("x", np.linspace(700.0, last, profile.size), profile.x.attrs)
        item.profile = profile.copy(data=factor * profile.values).assign_coords(x=x)
        self.window._refresh_views_of_item(item)

    def test_a_graph_with_typed_ends_fits_them(self) -> None:
        for ends, log in (
            ((), False),
            ((("left", "from", 2000.0),), False),
            ((("bottom", "from", 702.0), ("bottom", "to", 720.0)), False),
            ((("bottom", "from", 720.0), ("bottom", "to", 702.0)), False),
            ((("left", "from", 4100.0),), False),  # none of the curve is left
            ((("left", "from", 100.0),), True),
        ):
            for change in ({"factor": 2.0}, {"factor": 0.6}, {"last": 760.0}):
                with self.subTest(ends=ends, log=log, **change):
                    graph = self.typed(ends, log)
                    self.change(self.item_of(graph), **change)
                    now = graph.plot_widget.viewRange()
                    graph.plot_widget.marquee.autoscale()
                    for one, whole in zip(now, graph.plot_widget.viewRange()):
                        np.testing.assert_allclose(one, whole, atol=0.01 * (whole[1] - whole[0]))
                    graph.close()

    def test_a_zoom_in_a_graph_with_typed_ends_stays(self) -> None:
        graph = self.typed((("bottom", "from", 702.0), ("bottom", "to", 720.0)))
        for x, y in (((705.0, 712.0), (900.0, 3000.0)), ((702.0, 720.0), (900.0, 3000.0)), ((690.0, 740.0), (500.0, 5000.0))):
            graph.plot_widget.getViewBox().setRange(xRange=x, yRange=y, padding=0.0)
            self.change(self.item_of(graph), 1.1)
            np.testing.assert_allclose(graph.plot_widget.viewRange(), (x, y))

    def page_after(self, graph, **change) -> dict[str, list[float]]:
        """The ends of the axes on a page, whose graph was closed before the
        values changed."""
        item, figure = self.item_of(graph), self.still(self.figure())
        graph.close()
        figure.look_again(at_once=True)
        self.change(item, **change)
        figure.refresh()
        axes = figure.contents[figure.page.panels()[0].key].axes
        found = {name: sorted((axes[name].start, axes[name].end)) for name in ("bottom", "left")}
        figure.close()
        return found

    def test_the_page_of_a_figure(self) -> None:
        found = self.page_after(self.typed((("left", "from", 2000.0),)), factor=2.0)
        self.assertAlmostEqual(found["left"][0], 2000.0)
        self.assertTrue(8000.0 < found["left"][1] < 9000.0, found)
        found = self.page_after(self.typed((("bottom", "from", 705.0),)), last=760.0)
        self.assertAlmostEqual(found["bottom"][0], 705.0)
        self.assertTrue(760.0 < found["bottom"][1] < 765.0, found)
        # The curve is below the typed end now: all of it, as in a graph.
        found = self.page_after(self.typed((("left", "from", 2000.0),)), factor=0.1)
        self.assertTrue(found["left"][0] <= 100.0 and 400.0 <= found["left"][1] < 450.0, found)

    def test_a_zoom_on_the_page_stays(self) -> None:
        graph = self.typed((("bottom", "from", 702.0), ("bottom", "to", 720.0)))
        graph.plot_widget.getViewBox().setXRange(705.0, 712.0, padding=0.0)
        found = self.page_after(graph, factor=2.0)
        np.testing.assert_allclose(found["bottom"], (705.0, 712.0))
        self.assertGreater(found["left"][1], 8000.0)


class SmallLettersTests(PageAxesTestCase):
    def test_typed_in_the_window_and_on_the_page(self) -> None:
        graph = self.graph("Fe_{1}", "Fe_{2}")
        graph.graph_look.names["main"] = "Fe L_{3}, 10^{-9} mbar"
        graph.graph_look.show_legend(graph.graph_look.rows)
        graph.graph_look.set("left", "title", r"m_{spin} (\mu_{B})")
        figure = self.still(self.figure())
        key = figure.page.panels()[0].key
        type_in(self.dialog(figure), "title", r"\Delta E^{2} <b> x^2")
        texts = self.texts(figure)
        for text in ("Fe L", "3", ", 10", "−9", " mbar", "m", "spin", " (µ", "B", ")", "Δ E", "2", " <b> x^2"):
            self.assertIn(text, texts)
        self.assertIn("Fe_{2}", texts)  # as the data are called
        # Typed over on the page; the editor has what was typed.
        one = figure.laid.panels[0]
        word = next(word for word in one.drawn.words if word.startswith("curve:"))
        figure.view.edit_word(one, word)
        self.assertEqual(figure.view.editor.text(), "Fe L_{3}, 10^{-9} mbar")
        figure.view.end_editing(keep=False)
        figure.set_word(key, word, "Co^{+}")
        self.assertIn("+", self.texts(figure))
        self.assertEqual(figure.page.panels()[0].words[word], "Co^{+}")
        # Text stays text in the files.
        svg = write_page(figure.laid, self.folder / "page.svg", "SVG").read_text(encoding="utf-8")
        for text in ("spin", "Δ", ">+<"):
            self.assertIn(text, svg)
        self.assertNotIn("\ue000", svg)

    def test_styles_of_the_window_in_every_file(self) -> None:
        """Color, bold, italic, underline and strikethrough; the page has one
        font and one size."""
        look = self.graph("C+", "C-").graph_look
        plain = self.still(self.figure())
        usual = [(box.box.place, box.drawn.room) for box in plain.laid.panels]
        sizes = {"size": 40.0, "font": "Courier New"}
        look.put_styles({text: sizes for text in look.texts()})
        plain.look_again(at_once=True)
        self.assertEqual([(box.box.place, box.drawn.room) for box in plain.laid.panels], usual)
        colors = {"title": "#aa0000", "bottom title": "#00aa00", "bottom numbers": "#0000aa", "left title": "#aa00aa", "left numbers": "#aaaa00",
                  "name main": "#00aaaa"}
        look.put_styles({text: {**sizes, "color": color, "bold": True} for text, color in colors.items()})
        look.put_words("title", r"Fe \#ff8800,i,u,30{L_{3}}")
        look.put_words("bottom title", r"\s{energy} \#888888{(eV)}")
        figure = self.still(self.figure())
        self.assertEqual(figure.problems(), [])
        svg = write_page(figure.laid, self.folder / "page.svg", "SVG").read_text(encoding="utf-8").lower()
        self.assertNotIn("courier", svg)
        for color in (*colors.values(), "#ff8800", "#888888"):
            self.assertIn(color, svg)
        pictures = [bitmap(figure.laid, 300.0)]
        pictures += [
            QImage(str(write_page(figure.laid, self.folder / f"page.{kind.lower()}", kind, dpi=300.0))) for kind in ("PNG", "TIFF")
        ]
        for picture in pictures:
            picture = picture.convertToFormat(QImage.Format.Format_RGB32)
            pixels = np.frombuffer(picture.constBits().asarray(picture.sizeInBytes()), np.uint8).reshape(-1, 4)[:, 2::-1]
            seen = {"#%02x%02x%02x" % tuple(color) for color in np.unique(pixels, axis=0)}
            self.assertLessEqual({*colors.values(), "#ff8800", "#888888"}, seen)
        self.assertGreater(write_page(figure.laid, self.folder / "page.pdf", "PDF").stat().st_size, 1000)
        # Typed on the page: the codes are read there, too.
        key = figure.page.panels()[0].key
        figure.set_word(key, "left", r"\#123456{Yield}")
        svg = write_page(figure.laid, self.folder / "page.svg", "SVG").read_text(encoding="utf-8").lower()
        self.assertIn("#123456", svg)
        self.assertNotIn("\\#123456", svg)

    def test_widths_and_lines(self) -> None:
        up, down, plain = runs("x^{aa}"), runs("x_{aa}"), text_width("x")
        self.assertAlmostEqual(text_width(up), plain + SMALL * text_width("aa"))
        self.assertAlmostEqual(text_width(down), text_width(up))
        self.assertEqual(text_width(runs("Fe_plus")), text_width("Fe_plus"))
        # A long title in two lines, cut inside the braces.
        long = runs("a^{one two three four} b")
        lines = _wrapped(long, 0.6 * text_width(long))
        self.assertEqual(len(lines), 2)
        self.assertEqual("".join(piece for line in lines for piece, _level, _style in line).replace(" ", ""), "aonetwothreefourb")
        self.assertTrue(all(level == 1 for piece, level, _style in lines[1] if "four" in piece))

    def test_nothing_of_them_is_cut_off(self) -> None:
        self.graph("C+", "C-")
        figure = self.still(self.figure())
        panel = figure.page.panels()[0]
        for key in ("left", "bottom"):
            figure.set_word(panel.key, key, "^{Ag}_{Ag} g^{8}")
        self.assertEqual(figure.problems(), [])
        picture = bitmap(figure.laid, 300.0)
        edges = [picture.pixelColor(x, picture.height() - 1).lightness() for x in range(picture.width())]
        edges += [picture.pixelColor(0, y).lightness() for y in range(picture.height())]
        self.assertGreater(min(edges), 200)


class KeptAndExportedTests(PageAxesTestCase):
    def test_kept_with_the_experiment_and_brought_along(self) -> None:
        graph, figure = self.dressed()
        type_in(self.dialog(figure), "step", "14")
        texts, record = self.texts(figure), self.kept(figure)
        # An older athina leaves what it does not know where it is.
        path = save_experiment_hdf5(self.window.experiment.snapshot(), self.folder / "copy.h5")
        self.assertEqual(load_experiment_hdf5(path).figures()[0].record, record)
        copy = self.whole_experiment_copied()
        self.assertEqual([text.replace("C-_0", "C-") for text in self.texts(copy)], texts)
        copy.close()
        self.save_and_open()
        [figure] = self.window.figure_windows.values()
        self.assertEqual(self.texts(figure), texts)
        self.assertEqual(self.numbers(figure), {"714.0": 714.0, "728.0": 728.0})
        self.assertIsNotNone(figure.followed(figure.page.panels()[0].key))
        # With the window closed, Show Window opens one that looks so.
        figure._timer.stop()
        for window in list(self.window.saved_profile_windows.values()):
            window.close()
        figure.look_again(at_once=True)
        self.assertEqual(self.texts(figure), texts)
        figure.choose(figure.page.panels()[0].key)
        figure.show_window()
        window = figure.followed(figure.page.panels()[0].key)
        self.assertEqual(window.graph_look.axes["bottom"].own, BOTTOM)  # what the page has is not in it
        self.assertEqual(window.graph_look.names, {"main": "sigma plus"})
        self.assertTrue(window.graph_look.framed())
        self.assertIsNotNone(graph)

    def test_damaged_entries_give_the_usual_look(self) -> None:
        self.graph("C+")
        figure = self.still(self.figure())
        panel = figure.page.panels()[0]
        for axes in ({"bottom": 3}, {"bottom": {"of": "Photon energy (eV)", "step": "x", "ticks": 7}}, {"frame": "yes"}):
            panel.axes = axes
            panel.look["graph_look"] = {"typed": [1], "names": 4, "legend": "x"}
            figure.refresh()
            self.assertEqual(list(self.numbers(figure)), self.USUAL)
            self.assertEqual(figure.messages, {})

    def _dark_columns(self, image: QImage, row: float) -> list[float]:
        """The middles of the dark places in a row of pixels."""
        dark = [image.pixelColor(x, round(row)).lightness() < 110 for x in range(image.width())]
        runs = [match.span() for match in re.finditer("1+", "".join("01"[one] for one in dark))]
        return [0.5 * (start + end - 1) for start, end in runs]

    def test_the_ticks_stand_at_their_values_in_every_file(self) -> None:
        _graph, figure = self.dressed("C+")
        laid, dpi = figure.laid, 600.0
        one = laid.panels[0]
        x, y, wide, high = (value / 25.4 * dpi for value in one.box.place)
        expected = [x + (value - 701.0) / 28.0 * wide for value in (701.0, 707.0, 714.0, 721.0, 728.0, 729.0)]
        pictures = {"laid": bitmap(laid, dpi)}
        size = pictures["laid"].size()
        for kind in ("PNG", "TIFF"):
            pictures[kind] = QImage(str(write_page(laid, self.folder / f"page.{kind.lower()}", kind, dpi=dpi)))
        try:
            from PyQt6.QtSvg import QSvgRenderer

            path = write_page(laid, self.folder / "page.svg", "SVG")
            picture = QImage(size, QImage.Format.Format_RGB32)
            picture.fill(Qt.GlobalColor.white)
            painter = QPainter(picture)
            QSvgRenderer(QByteArray(path.read_bytes())).render(painter)
            painter.end()
            pictures["SVG"] = picture
            for text in ("707.0", "728.0"):
                self.assertIn(text, path.read_text(encoding="utf-8"))
        except ImportError:
            pass
        try:
            from PyQt6.QtPdf import QPdfDocument

            path = write_page(laid, self.folder / "page.pdf", "PDF")
            document = QPdfDocument(None)
            document.load(str(path))
            page = document.render(0, QSize(size))
            picture = QImage(size, QImage.Format.Format_RGB32)
            picture.fill(Qt.GlobalColor.white)
            painter = QPainter(picture)
            painter.drawImage(QPointF(0, 0), page)
            painter.end()
            pictures["PDF"] = picture
            self.assertIn("707.0", document.getAllText(0).text())
            document.close()
        except ImportError:
            pass
        unit = laid.unit / 25.4 * dpi
        for kind, picture in pictures.items():
            self.assertEqual(picture.size(), size, kind)
            # Just inside the lower axis and just inside the frame above it.
            for row in (y + high - 3.0 * unit, y + 3.0 * unit):
                found = [column for column in self._dark_columns(picture, row) if x - 5 < column < x + wide + 5]
                self.assertEqual(len(found), len(expected), (kind, found))
                for at, value in zip(found, expected):
                    self.assertAlmostEqual(at, value, delta=2.0, msg=kind)

    def test_the_copy_of_the_window_has_the_same_ticks(self) -> None:
        graph, _figure = self.dressed("C+")
        view = graph.plot_widget
        picture = render_view(view)
        area = view.getPlotItem().vb.sceneBoundingRect()
        scale = picture.width() / view.viewport().width()
        row = (area.bottom() - 4.0) * scale
        inside = (area.left() * scale + 4, area.right() * scale - 4)
        found = [column for column in self._dark_columns(picture, row) if inside[0] < column < inside[1]]
        for value in (707.0, 714.0, 721.0, 728.0):
            at = (area.left() + (value - 701.0) / 28.0 * area.width()) * scale
            self.assertLess(min(abs(column - at) for column in found), 1.5 * scale, value)


if __name__ == "__main__":
    unittest.main()
