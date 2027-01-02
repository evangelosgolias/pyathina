"""Labels in the Axis dialog (numbers and title, the title only, none), as
noLabel of Igor's ModifyGraph, and the entry All, which sets all axes at once."""

from __future__ import annotations

import os
import unittest
from contextlib import redirect_stdout
from io import StringIO

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import app_settings, use_isolated_settings

use_isolated_settings()

import numpy as np

from pyathina.graph_axis import FOR_ALL
from pyathina.graph_look import DEFAULTS_KEY
from pyathina.wave_console import WaveConsole
from tests.main_window_case import MainWindowTestCase
from tests.settled import settle
from tests.test_axis_dialog import GraphCase, choose_side, double_click, drawn_numbers, numbers_place, shown, tick_grid, type_in
from tests.test_axis_dialog_images import ImageAxesCase, dialog_of
from tests.test_figure_axes import PageAxesTestCase

BOTH, TITLE, NONE = "Numbers and title", "Title only", "None"


def dialog_box(dialog, key: str):
    return {"ticks": dialog.cmb_ticks, "labels": dialog.cmb_labels, "reverse": dialog.chk_reverse}.get(key) or dialog.edits[key]


def choose_labels(dialog, text: str) -> None:
    choose_side(dialog, text, dialog.cmb_labels)
    settle(40)


class GraphTests(GraphCase):
    def test_what_is_written_and_the_room_it_takes(self) -> None:
        for window in (self.saved(), self.line(), self.z()):
            look, plot = window.graph_look, window.plot_widget.getPlotItem()
            look.set_frame(True)
            for name in ("bottom", "left"):
                with self.subTest(window=type(window).__name__, axis=name):
                    axis = look.axes[name]
                    size = (lambda: plot.vb.height()) if name == "bottom" else (lambda: plot.vb.width())
                    double_click(look, numbers_place(look, name))
                    settle(40)
                    boxes, before, count = shown(look.dialog), size(), len(axis.drawn[0])
                    self.assertEqual(boxes["labels"], (BOTH, True))
                    choose_labels(look.dialog, TITLE)
                    self.assertEqual((drawn_numbers(axis), axis.label.isVisible()), ([], True))
                    only_title = size()
                    self.assertGreater(only_title, before + 8)
                    found = shown(look.dialog)
                    self.assertEqual(found["labels"], (TITLE, False))
                    self.assertEqual((found["step"][1], found["minor"]), (True, boxes["minor"]))
                    self.assertAlmostEqual(float(found["step"][0]), float(boxes["step"][0]))
                    choose_labels(look.dialog, NONE)
                    self.assertFalse(axis.label.isVisible())
                    self.assertGreater(size(), only_title + 8)
                    self.assertGreater(len(axis.drawn[0]), 0.5 * count)  # its ticks
                    self.assertTrue(look.framed())
                    axis.setLabel("Another title")  # (a window says its titles again and again)
                    look.set(name, "labels", "none")
                    axis.setLabel("Another title")
                    self.assertFalse(axis.label.isVisible())
                    look.dialog.btn_automatic.click()
                    settle(40)
                    self.assertAlmostEqual(size(), before, delta=1.0)
                    self.assertTrue(drawn_numbers(axis) and axis.label.isVisible())
                    look.set_frame(True)
                    look.dialog.btn_apply.click()
                    look.dialog.close()

    def test_typed_numbers_stay_for_later(self) -> None:
        look = self.saved().graph_look
        look.open_dialog("bottom")
        for key, text in (("step", "10"), ("minor", "1"), ("decimals", "1"), ("title", "E")):
            type_in(look.dialog, key, text)
        before = drawn_numbers(look.axes["bottom"])
        choose_labels(look.dialog, NONE)
        found = shown(look.dialog)
        self.assertEqual([found[key] for key in ("step", "minor", "decimals", "title")], [("10", False), ("1", False), ("1", False), ("E", False)])
        choose_labels(look.dialog, BOTH)
        self.assertEqual(drawn_numbers(look.axes["bottom"]), before)

    def test_a_factor_goes_with_its_numbers(self) -> None:
        window = self.line()
        axis, x = window.graph_look.axes["left"], np.arange(40.0)
        window.set_profile(x, 2e-5 * (np.sin(x) + 2), 0.0, "Fe", ((0.0, 0.0), (39.0, 0.0)), 1, x_label="distance (px)")
        settle(40)
        if "(x" in axis.label.toPlainText():
            window.graph_look.set("left", "labels", "title")
            self.assertNotIn("(x", axis.label.toPlainText())
            window.graph_look.set("left", "labels", None)
            self.assertIn("(x", axis.label.toPlainText())

    def test_save_default(self) -> None:
        self.addCleanup(app_settings().remove, DEFAULTS_KEY)
        look = self.saved().graph_look
        look.open_dialog("left")
        choose_labels(look.dialog, TITLE)
        look.dialog.btn_default.click()
        new = self.saved().graph_look
        self.assertEqual(new.axes["left"].own, {"labels": "title"})
        self.assertEqual(new.axes["bottom"].own, {})


class AllTests(GraphCase):
    def choose_all(self, look):
        look.open_dialog("bottom")
        box = look.dialog.cmb_axis
        self.assertEqual([box.itemText(at) for at in range(box.count())], ["Bottom", "Left", "All"])
        choose_side(look.dialog, "All", box)
        settle(40)
        return look.dialog

    def test_all_axes_at_once(self) -> None:
        look = self.saved().graph_look
        both = [look.axes["bottom"], look.axes["left"]]
        for name, typed in (("bottom", {"title": "E", "from": 700.0, "reverse": True, "step": 5.0}), ("left", {"decimals": 3})):
            for key, value in typed.items():
                look.set(name, key, value)
        dialog = self.choose_all(look)
        for key, box in shown(dialog).items():
            self.assertEqual(dialog_box(dialog, key).isEnabled(), key in FOR_ALL, key)
            if key not in FOR_ALL:
                self.assertIn(box[0], ("", False), key)
        self.assertEqual(shown(dialog)["decimals"], ("", False))  # they differ, and one is typed
        self.assertEqual(shown(dialog)["labels"], (BOTH, True))
        self.assertIn("the axes differ", dialog.hint.text())
        before = [dict(axis.own) for axis in both]
        for key, text in (("minor", "1"), ("decimals", "2")):
            type_in(dialog, key, text)
            self.assertEqual([axis.own[key] for axis in both], [int(text)] * 2)
            self.assertEqual(shown(dialog)[key], (text, False))
        choose_side(dialog, "Outside")
        choose_labels(dialog, TITLE)
        self.assertEqual([(axis.own["ticks"], axis.own["labels"]) for axis in both], [("outside", "title")] * 2)
        dialog.chk_frame.click()
        # One axis for itself, and the box is empty.
        choose_side(dialog, "Left", dialog.cmb_axis)
        self.assertTrue(dialog.edits["title"].isEnabled() and dialog.chk_reverse.isEnabled())
        choose_labels(dialog, NONE)
        tick_grid(dialog)
        choose_side(dialog, "All", dialog.cmb_axis)
        found = shown(dialog)
        self.assertEqual((found["labels"], found["ticks"], found["minor"]), (("", False), ("", False), ("1", False)))
        # An emptied box is automatic for all, and so are all boxes that All has.
        type_in(dialog, "minor", "")
        self.assertEqual([axis.own.get("minor") for axis in both], [None, None])
        dialog.btn_automatic.click()
        before[1].pop("decimals")
        self.assertEqual([axis.own for axis in both], before)
        self.assertFalse(look.framed())


class ImageTests(ImageAxesCase):
    def test_all_axes_of_an_image(self) -> None:
        look = self.image().viewer.look
        dialog = dialog_of(look, "top")
        alone = dialog.cmb_ticks.placeholderText()
        choose_side(dialog, "All", dialog.cmb_axis)
        self.assertEqual((dialog.cmb_ticks.currentIndex(), dialog.cmb_ticks.placeholderText()), (-1, alone))
        choose_side(dialog, "No ticks")
        self.assertEqual([axis.own for axis in look.axes.values()], [{"ticks": "none"}] * 2)
        look.set("left", "ticks", None)
        self.assertEqual((dialog.cmb_ticks.currentIndex(), dialog.cmb_ticks.placeholderText()), (-1, " "))

    def test_an_image(self) -> None:
        window = self.image()
        look, view = window.viewer.look, window.viewer.plot.vb
        for name, size in (("top", view.height), ("left", view.width)):
            dialog = dialog_of(look, name)
            before = size()
            choose_labels(dialog, TITLE)
            only_title = size()
            self.assertGreater(only_title, before + 8)
            self.assertEqual(drawn_numbers(look.axes[name]), [])
            choose_labels(dialog, NONE)
            self.assertGreater(size(), only_title + 8)
            dialog.btn_automatic.click()
            settle(40)
            self.assertAlmostEqual(size(), before, delta=1.0)


class ConsoleTests(MainWindowTestCase):
    def run_line(self, line: str) -> str:
        console, stream = WaveConsole(self.window.script_session, mode="igor"), StringIO()
        with redirect_stdout(stream):
            console.push(line)
        return stream.getvalue()

    def test_no_label_of_igor(self) -> None:
        self.assertIn("no graph or image is in front", self.run_line("ModifyGraph noLabel=1"))
        self.run_line("Make/N=(20,20) img = x + y")
        item = next(item for item in self.window.experiment.items() if item.name == "img")
        self.window.display_experiment_item(item.item_id)
        self.app.processEvents()
        look = self.window.stack_display_windows[item.item_id].viewer.look
        labels = lambda: [axis.labels for axis in look.axes.values()]  # x, y
        for line, wanted in (
            ("ModifyGraph noLabel(top)=1", ["title", "both"]), ("ModifyGraph noLabel(left)=2, noLabel(top)=0", ["both", "none"]),
            ("ModifyGraph nolabel=1", ["title", "title"]),
        ):
            self.assertEqual(self.run_line(line), "")
            self.assertEqual(labels(), wanted)
        self.assertIn("its axes are top and left", self.run_line("ModifyGraph noLabel(bottom)=1"))
        self.assertIn("noLabel is 0", self.run_line("ModifyGraph noLabel=3"))
        self.assertEqual(labels(), ["title", "title"])


class PageTests(PageAxesTestCase):
    def test_all_axes_of_a_panel(self) -> None:
        self.graph("C+", "C-")
        figure = self.still(self.figure())
        dialog = self.dialog(figure, "left")
        choose_side(dialog, "All", dialog.cmb_axis)
        type_in(dialog, "minor", "3")
        choose_side(dialog, "Outside")
        panel = figure.laid.panels[0].panel.key
        own = lambda: [{key: value for key, value in figure.page.panel(panel).axes.get(name, {}).items() if key != "of"} for name in ("bottom", "left")]
        self.assertEqual(own(), [{"minor": 3, "ticks": "outside"}] * 2)
        figure.undo()
        self.assertEqual(own(), [{"minor": 3}] * 2)
        figure.redo()
        dialog.btn_automatic.click()
        self.assertEqual(own(), [{}] * 2)
        figure.undo()
        self.assertEqual(own(), [{"minor": 3, "ticks": "outside"}] * 2)

    def test_on_the_page(self) -> None:
        graph = self.graph("C+", "C-")
        graph.graph_look.set("bottom", "labels", "title")
        figure = self.still(self.figure())
        one = figure.laid.panels[0]
        before = one.drawn.room
        self.assertIn("Photon energy (eV)", self.texts(figure))
        self.assertNotIn("720", self.texts(figure))
        self.assertEqual(figure.problems(), [])
        dialog = self.dialog(figure, "left")
        choose_labels(dialog, NONE)
        one = figure.laid.panels[0]
        self.assertLess(one.drawn.room[0], before[0])
        self.assertNotIn("left", one.drawn.words)
        self.assertEqual(figure.problems(), [])
        dialog.btn_apply.click()
        dialog.close()
        dialog = self.dialog(figure, "left")  # just inside the plot
        self.assertEqual((dialog.axis, shown(dialog)["labels"]), ("left", (NONE, False)))
        choose_labels(dialog, BOTH)
        self.assertEqual(figure.laid.panels[0].drawn.room, before)


if __name__ == "__main__":
    unittest.main()
