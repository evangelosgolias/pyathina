"""Graph > Save Graph… for a graph of curves: several saved profiles, from
several images and folders, in one window, kept under a name with all one sees
of them and opened again from Graph > Saved Graphs."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtCore import QPoint, Qt, QTimer
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialogButtonBox, QMessageBox

from pyathina.analysis import ANALYSIS_METADATA_KEY, add_analysis_annotation
from pyathina.figure_clipboard import render_view
from pyathina.models import ImageStack
from pyathina.profileviewer import SavedProfileWindow
from pyathina.saved_graphs import SaveGraphDialog, find_graph, graph_records
from tests.main_window_case import MainWindowTestCase
from tests.settled import differs, settle

RED = {"color": "#c00000", "width": 2.0, "line_style": "dash", "symbol": "o", "symbol_size": 5.0}
BLUE = {"color": "#0000c0", "width": 4.0, "fill_enabled": True, "fill_color": "#00c0c0"}
GREEN = {"color": "#008000", "width": 3.0, "line_style": "dot"}
LEFT = Qt.MouseButton.LeftButton


class CurveGraphCase(MainWindowTestCase):
    maxDiff = None

    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True
        self.said: list[str] = []
        notify = self.window.notify

        def note(text, *args) -> None:
            self.said.append(str(text))
            notify(text, *args)

        said = patch.object(self.window, "notify", side_effect=note)
        said.start()
        self.addCleanup(said.stop)
        for name in ("information", "warning", "critical"):
            asked = patch.object(QMessageBox, name)
            asked.start().side_effect = AssertionError(name)
            self.addCleanup(asked.stop)
        self.app.processEvents()  # the Operations panel opens at the start, in front

    # ............................................................ helpers
    def curve(self, name: str, height: float = 1.0, *, unit: str = "eV", x=None, folder: str | None = None, y=None):
        x = np.linspace(700.0, 730.0, 61) if x is None else np.asarray(x, dtype=float)
        y = height * np.exp(-((x - x.mean()) ** 2) / (0.1 * np.ptp(x)) ** 2) + 0.1 * height if y is None else y
        item = self.window.experiment.add_profile(
            xr.DataArray(
                y, dims=("energy",), name=name, attrs={"units": "counts"},
                coords={"energy": ("energy", x, {"units": unit, "long_name": "Photon energy"})},
            ), name=name, kind="profile",
        )
        if folder is not None:
            self.window.experiment.move_item(item.item_id, self.window.experiment.create_folder(folder).folder_id)
        return item

    def graph(self, *items) -> SavedProfileWindow:
        graph = self.window.display_saved_profile(items[0])
        if len(items) > 1:
            self.window._add_dropped_profiles(graph, [item.item_id for item in items[1:]])
        graph.resize(700, 500)
        settle(20)
        return graph

    def dressed(self):
        """Four curves of three datasets, with everything a user can set."""
        items = self.curve("C+"), self.curve("C-", 0.7, folder="scan_014"), self.curve("sum", 1.6, folder="scan_015")
        graph = self.graph(*items)
        minus = items[1].item_id
        self.window._add_dropped_profiles(graph, [minus], repeats=True)  # once more
        graph.set_profile_curve_style_state("main", RED)
        graph.set_profile_curve_style_state("dropped:0", BLUE)
        graph.set_profile_curve_style_state("dropped:1", GREEN)
        graph._set_dropped_profile_visible(2, False)
        graph.set_own_title("the white line")
        look = graph.graph_look
        look.names |= {"main": "C_{+}", minus: "C_{-}", f"{minus}:2": "once more"}
        look.show_legend(look.rows)
        look.legend_place = [0.9, 0.2]
        look._place_legend()
        look.set_legend(True)
        look.set_frame(True)
        for axis, key, value in (
            ("bottom", "title", "h\\nu (eV)"), ("bottom", "from", 720.0), ("bottom", "to", 704.0), ("bottom", "step", 4.0),
            ("bottom", "ticks", "outside"), ("left", "title", "TEY"), ("left", "decimals", 3),
        ):
            look.set(axis, key, value)
        look.put_styles({
            "left title": {"size": 14.0}, "left numbers": {"size": 14.0, "italic": True}, "title": {"font": "Courier New"},
            "legend": {"bold": True}, f"name {minus}": {"color": "#0000ff", "bold": True},
        })
        look.drawing.set_records([
            {"kind": "text", "text": "Fe L_{3}", "points": [[712.0, 0.9]], "pin": "image"},
            {"kind": "line", "points": [[710.0, 0.2], [716.0, 0.8]], "pin": "image"},
        ])
        graph.plot_widget.getPlotItem().ctrl.logYCheck.setChecked(True)
        graph.plot_widget.getPlotItem().ctrl.xGridCheck.setChecked(True)
        graph.plot_widget.setYRange(-0.9, 0.2, padding=0)
        settle(30)
        return items, graph

    def state(self, graph) -> dict:
        """All that is kept of a window, as the file has it. Painted first: the
        numbers get their room only then, and an automatic range follows it."""
        for _ in range(2):
            graph.plot_widget.grab()
            self.app.processEvents()
        state = json.loads(json.dumps(self.window._graph_window_state(graph)))
        state.pop("geometry")
        state["size"] = [graph.width(), graph.height()]
        return state

    def assert_same(self, now: dict, before: dict) -> None:
        now, before = dict(now), dict(before)
        for key in ("view_range", "extent", "plot"):
            # (An axis keeps the room longer numbers needed, unless it is more
            # than 10 pixels too much: pyqtgraph's AxisItem._updateMaxTextSize.)
            np.testing.assert_allclose(now.pop(key, 0), before.pop(key, 0), rtol=1e-9, atol=11 if key == "plot" else 1e-9)
        self.assertEqual(now, before)

    def in_front(self, window) -> None:
        window.show()
        window.activateWindow()
        self.assertTrue(self._wait_until(lambda: self.app.activeWindow() is window))

    def in_the_dialog(self, name: str, replace: bool | None, seen: list) -> None:
        """Type a name into the dialog that is about to open and click Save.
        ``replace``: the answer to the question about a name in use."""

        def answer() -> None:
            box = self.app.activeModalWidget()
            seen.append(box.text())
            button = QMessageBox.StandardButton.Yes if replace else QMessageBox.StandardButton.Cancel
            QTest.mouseClick(box.button(button), LEFT)

        def fill() -> None:
            dialog = self.app.activeModalWidget()
            self.assertIsInstance(dialog, SaveGraphDialog)
            seen.append(dialog.lbl_what.text())
            QTest.keyClicks(dialog.edit_name, name)  # over the name offered, which is selected
            if replace is not None:
                QTimer.singleShot(0, answer)
            QTest.mouseClick(dialog.btn_save, LEFT)
            if dialog.isVisible():
                QTest.mouseClick(dialog.buttons.button(QDialogButtonBox.StandardButton.Cancel), LEFT)

        QTimer.singleShot(0, fill)

    def save(self, graph, name: str, *, button: bool = False, replace: bool | None = None) -> list[str]:
        """Graph > Save Graph… with ``graph`` in front, or its button."""
        seen: list[str] = []
        self.in_front(graph)
        self.in_the_dialog(name, replace, seen)
        if button:
            QTest.mouseClick(graph.btn_save_graph, LEFT)
        else:
            self.window._refresh_subject_menus()
            action = self.window.subject_actions["save_graph"]
            self.assertTrue(action.isEnabled())
            action.trigger()
        self.app.processEvents()
        return seen

    def entries(self) -> list[str]:
        """Graph > Saved Graphs, with a minus before what is greyed."""
        self.window.subject_menus["Graph"].aboutToShow.emit()
        self.window.saved_graphs_menu.aboutToShow.emit()
        actions = self.window.saved_graphs_menu.actions()
        return [("" if action.isEnabled() else "- ") + action.text() for action in actions if not action.isSeparator()][:-1]

    def open_saved(self, name: str) -> SavedProfileWindow:
        before = [graph for _key, graph in self.window._all_saved_profile_entries()]
        self.entries()
        action, = [one for one in self.window.saved_graphs_menu.actions() if one.text().startswith(f"{name}  (")]
        self.assertTrue(action.isEnabled())
        action.trigger()
        settle(30)
        graph, = [one for _key, one in self.window._all_saved_profile_entries() if one not in before]
        return graph

    def close(self, *graphs) -> None:
        for graph in graphs:
            graph.close()
        self.app.processEvents()

    def through_a_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "graphs.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertTrue(self.window.open_experiment_file(path, confirm_unsaved=False))
        settle(50)


class SaveAndOpenTests(CurveGraphCase):
    def test_closed_and_opened_again_it_is_the_same_to_the_pixel(self) -> None:
        _items, graph = self.dressed()
        state, picture = self.state(graph), graph.plot_widget.grab().toImage()
        names = [label.text for _sample, label in graph.legend.items]
        said = self.save(graph, "Figure 2")
        self.assertEqual(said, ["Keeps the curves, styles, legend, axes, zoom, drawing and window size of the graph of “C+”."])
        self.assertEqual(self.entries(), ["Figure 2  (C+ and 3 more)"])
        self.close(graph)
        again = self.open_saved("Figure 2")
        self.assertEqual(self.said[-1], "Recreated Figure 2.")
        self.assert_same(self.state(again), state)
        self.assertEqual(differs(again.plot_widget, picture), "")
        self.assertEqual(again.windowTitle(), "the white line")
        self.assertEqual(([label.text for _sample, label in again.legend.items], len(names)), (names, 3))
        self.assertTrue(again.plot_widget.getViewBox().xInverted())

    def test_the_button_and_one_curve(self) -> None:
        item = self.curve("Fe_XAS")
        graph = self.graph(item)
        graph.plot_widget.setXRange(705.0, 712.0, padding=0)
        settle(20)
        state = self.state(graph)
        self.save(graph, "One", button=True)
        self.assertEqual(self.entries(), ["One  (Fe_XAS)"])
        self.close(graph)
        again = self.open_saved("One")
        self.assert_same(self.state(again), state)
        self.assertFalse(again._profile_legend_visible)

    def test_with_the_experiment(self) -> None:
        _items, graph = self.dressed()
        state, picture = self.state(graph), graph.plot_widget.grab().toImage()
        self.save(graph, "Figure 2")
        self.close(graph)
        self.through_a_file()
        again = self.open_saved("Figure 2")
        self.assert_same(self.state(again), state)
        self.assertEqual(differs(again.plot_widget, picture), "")

    def test_save_experiment_keeps_as_much_of_an_open_one(self) -> None:
        """An experiment lost the log axes and the grid of the right-click menu,
        and with them the range, and an axis turned there."""
        _items, graph = self.dressed()
        other = self.graph(self.curve("field"), self.curve("back", 2.0))
        other.plot_widget.getViewBox().invertX(True)
        other.plot_widget.getPlotItem().ctrl.derivativeCheck.setChecked(True)
        settle(30)
        states = [self.state(one) for one in (graph, other)]
        picture = graph.plot_widget.grab().toImage()
        self.through_a_file()
        self.assertFalse(self.window.isWindowModified())
        opened = {one._profile_name: one for _key, one in self.window._all_saved_profile_entries()}
        for name, state in zip(("C+", "field"), states):
            self.assert_same(self.state(opened[name]), state)
        self.assertEqual(differs(opened["C+"].plot_widget, picture), "")

    def test_complex_values_show_the_same_part(self) -> None:
        wave = self.curve("wave", y=np.exp(1j * np.linspace(0.0, 6.0, 61)))
        graph = self.graph(wave, self.curve("a"))
        graph.set_curve_view("phase")
        settle(20)
        state = self.state(graph)
        self.save(graph, "G")
        self.close(graph)
        self.assert_same(self.state(self.open_saved("G")), state)
        # The next curve has no such part.
        self.window._remove_items_now([wave])
        self.assertNotIn("curve_view", self.state(self.open_saved("G")))

    def test_a_name_in_use_asks_first(self) -> None:
        one, two = self.graph(self.curve("a"), self.curve("b")), self.graph(self.curve("c"))
        self.save(one, "Mine")
        seen = self.save(two, "mine", replace=False)
        self.assertEqual(seen[1], "A saved graph is named Mine. Replace it with this window?")
        self.assertEqual(self.entries(), ["Mine  (a and 1 more)"])
        self.save(two, "mine", replace=True)
        self.assertEqual(self.entries(), ["mine  (c)"])

    def test_beside_the_graph_of_an_image(self) -> None:
        item_id = self.window.add_stack_to_experiment(ImageStack(np.random.default_rng(1).random((2, 20, 30)), name="Fe"))
        display = self.window.display_experiment_item(item_id)
        graph = self.graph(self.curve("a"), self.curve("b"))
        self.save(graph, "Curves")
        self.in_front(display)
        self.in_the_dialog("Image", None, [])
        self.window._refresh_subject_menus()
        self.window.subject_actions["save_graph"].trigger()
        self.assertEqual(self.entries(), ["Curves  (a and 1 more)", "Image  (Fe)"])
        # From the Data Browser's menu bar it is the window that was in front last.
        for window in (display, graph):
            self.in_front(window)
            self.in_front(self.window)
            self.assertIs(self.window._graph_target(), window)

    def test_the_entry_is_grey_without_an_image_or_a_graph(self) -> None:
        self.window._refresh_subject_menus()
        self.assertFalse(self.window.subject_actions["save_graph"].isEnabled())
        graph = self.graph(self.curve("a"))
        self.in_front(graph)
        self.window._refresh_subject_menus()
        self.assertTrue(self.window.subject_actions["save_graph"].isEnabled())

    def test_deleted_from_the_menu(self) -> None:
        graph = self.graph(self.curve("a"))
        self.save(graph, "Mine")
        self.entries()
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            self.window.saved_graphs_delete_menu.actions()[0].trigger()
        self.assertEqual(graph_records(self.window.experiment.metadata), [])

    def test_the_button_leaves_the_window_its_narrowest_width(self) -> None:
        graph = self.graph(self.curve("a"))
        width = graph.minimumSizeHint().width()
        graph.btn_save_graph.hide()
        self.app.processEvents()
        self.assertEqual(graph.minimumSizeHint().width(), width)


class DatasetsSinceTests(CurveGraphCase):
    """The datasets were changed, renamed, moved or deleted since."""

    def remove(self, *items) -> None:
        self.window._remove_items_now(list(items))
        self.app.processEvents()

    def test_renamed_and_moved(self) -> None:
        items, graph = self.dressed()
        state = self.state(graph)
        self.save(graph, "G")
        self.close(graph)
        folder = self.window.experiment.create_folder("later")
        for item in items:
            self.window.rename_experiment_item(item.item_id, f"{item.name}_new")
            self.window.experiment.move_item(item.item_id, folder.folder_id)
        self.assertEqual(self.entries(), ["G  (C+_new and 3 more)"])
        again = self.open_saved("G")
        self.assert_same(self.state(again), state)
        self.assertEqual(again._dropped_profiles[1]["name"], "sum_new")

    def test_an_added_one_is_gone(self) -> None:
        items, graph = self.dressed()
        state = self.state(graph)
        self.save(graph, "G")
        self.close(graph)
        self.remove(items[1])
        self.assertEqual(self.entries(), ["G  (C+ and 1 more)"])
        again = self.open_saved("G")
        self.assertEqual(self.said[-1], "Recreated G. No longer in this experiment, so left out: C-.")
        now = self.state(again)
        self.assertEqual(now["curves"], [state["curves"][0], state["curves"][2]])
        self.assertEqual(now["graph_look"]["typed"], state["graph_look"]["typed"])
        self.assertEqual(now["graph_look"]["names"]["main"], "C_{+}")
        np.testing.assert_allclose(now["view_range"], state["view_range"])

    def test_the_first_one_is_gone(self) -> None:
        items, graph = self.dressed()
        minus = items[1].item_id
        state = self.state(graph)
        self.save(graph, "G")
        self.close(graph)
        record = json.dumps(find_graph(self.window.experiment.metadata, "G"))
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            self.window.remove_experiment_items([items[0].item_id])
        self.assertIsNone(self.window.experiment.get(items[0].item_id))
        self.assertEqual(self.entries(), ["G  (C- and 2 more)"])
        again = self.open_saved("G")
        self.assertEqual(self.said[-1], "Recreated G. No longer in this experiment, so left out: C+.")
        now = self.state(again)
        self.assertEqual(now["curves"], state["curves"][1:])
        self.assertEqual(now["graph_look"]["names"], {"main": "C_{-}", minus: "once more"})
        for key in ("typed", "drawing", "legend", "frame"):
            self.assertEqual(now["graph_look"][key], state["graph_look"][key], key)
        np.testing.assert_allclose(now["view_range"], state["view_range"])
        # The record is as it was saved: the dataset back, all of it is back.
        self.assertEqual(json.dumps(find_graph(self.window.experiment.metadata, "G")), record)
        # (And one dataset twice, one of them the window's own, is saved with the experiment.)
        self.through_a_file()
        (_key, again), = self.window._all_saved_profile_entries()
        self.assert_same(self.state(again), now)

    def test_the_legend_keeps_its_order_without_the_first_one(self) -> None:
        zero, one, two, three = [self.curve(name, height) for name, height in (("zero", 1.0), ("one", 2.0), ("two", 3.0), ("three", 4.0))]
        graph = self.graph(zero, one, two, three)
        graph.graph_look.legend_order = [three.item_id, one.item_id, two.item_id, "main"]
        graph.refresh_added_curves()
        exported, _left_out = self.window._curves_of_graph(graph)
        self.assertEqual([curve.name for curve in exported], ["three", "one", "two", "zero"])
        self.save(graph, "G")
        self.close(graph)
        self.remove(zero)
        again = self.open_saved("G")
        self.assertEqual(again.item_id, one.item_id)
        self.assertEqual([key for _curve, key, _usual in again.graph_look.rows_in_order()], [three.item_id, "main", two.item_id])

    def test_reverse_goes_with_what_the_axis_showed(self) -> None:
        a = self.curve("a")
        graph = self.graph(a)
        graph.graph_look.set_range("bottom", None, None, True)
        self.save(graph, "G")
        self.close(graph)
        again = self.open_saved("G")
        self.assertTrue(again.plot_widget.getViewBox().xInverted())
        self.close(again)
        x = a.profile["energy"]
        a.profile = a.profile.assign_coords(energy=("energy", x.values / 1000.0, {**x.attrs, "units": "keV"}))
        again = self.open_saved("G")
        self.assertIn("without what was typed for it", self.said[-1])
        self.assertFalse(again.plot_widget.getViewBox().xInverted())

    def test_all_are_gone(self) -> None:
        a, b = self.curve("a"), self.curve("b")
        graph = self.graph(a, b)
        self.save(graph, "G")
        self.remove(a, b)
        self.assertEqual(self.entries(), ["- G  (dataset removed)"])
        with patch.object(QMessageBox, "information") as told:
            self.assertIsNone(self.window.recreate_saved_graph("G"))
        self.assertEqual(told.call_args.args[2], "The dataset of G, a, is no longer in this experiment.")

    def test_a_hidden_curve_does_not_take_the_first_ones_place(self) -> None:
        a, b, c = self.curve("a"), self.curve("b"), self.curve("c")
        graph = self.graph(a, b, c)
        graph._set_dropped_profile_visible(0, False)
        self.save(graph, "G")
        self.remove(a)
        again = self.open_saved("G")
        self.assertEqual(again.item_id, c.item_id)
        self.assertEqual([(one["item_id"], one["visible"]) for one in again._dropped_profiles], [(b.item_id, False)])

    def test_the_next_ones_axis_is_another(self) -> None:
        """Ranges in µm say nothing about an axis in nm."""
        x = np.linspace(0.0, 2.0, 41)
        long, short = self.curve("long", x=x, unit="µm"), self.curve("short", x=x * 1000.0, unit="nm")
        graph = self.graph(long, short)
        graph.graph_look.set("bottom", "title", "along the wall (µm)")
        graph.plot_widget.setXRange(0.5, 1.0, padding=0)
        graph.plot_widget.setYRange(0.2, 0.8, padding=0)
        self.save(graph, "G")
        self.remove(long)
        again = self.open_saved("G")
        self.assertEqual(
            self.said[-1], "Recreated G. No longer in this experiment, so left out: long."
            " Its x axis shows something else now: all of it is shown, without what was typed for it.",
        )
        (low, high), y = again.plot_widget.viewRange()
        self.assertTrue(-200.0 < low <= 0.0 and 2000.0 <= high < 2200.0, (low, high))
        np.testing.assert_allclose(y, (0.2, 0.8))
        self.assertEqual(again.graph_look.typed("bottom"), {})

    def test_other_values_since(self) -> None:
        a, b = self.curve("a"), self.curve("b", 0.5)
        graph = self.graph(a, b)
        self.save(graph, "Whole")
        graph.plot_widget.setYRange(0.4, 0.6, padding=0)
        self.save(graph, "Part")
        self.close(graph)
        for item in (a, b):
            item.profile.values[:] = item.profile.values * 100.0 + 1000.0
        whole, part = self.open_saved("Whole"), self.open_saved("Part")
        np.testing.assert_array_equal(whole.curve.getOriginalDataset()[1], a.profile.values)
        low, high = whole.plot_widget.viewRange()[1]
        self.assertTrue(900.0 < low <= 1005.0 and 1110.0 <= high < 1200.0, (low, high))
        self.assertIn("Nothing of its curves is at the place it showed any more", self.said[-1])
        np.testing.assert_allclose(part.plot_widget.viewRange()[1], (low, high), atol=2.0)

    def test_typed_ends_that_leave_nothing_of_the_curves(self) -> None:
        a = self.curve("a")
        graph = self.graph(a)
        graph.graph_look.set("bottom", "from", 704.0)
        graph.graph_look.set("bottom", "to", 720.0)
        self.save(graph, "G")
        self.close(graph)
        a.profile = a.profile.assign_coords(energy=a.profile["energy"] - 700.0)
        again = self.open_saved("G")
        np.testing.assert_allclose(again.plot_widget.viewRange()[0], (704.0, 720.0))
        self.assertIn("outside the ends typed for its axes", self.said[-1])

    def test_the_marks_of_measure_and_their_scale(self) -> None:
        a, b = self.curve("a"), self.curve("b")
        graph = self.graph(a, b)
        QTest.mouseClick(graph.btn_measure, LEFT)
        graph.calibrate_current_measurement(3.0, 2.0)
        graph.show_scale_annotation()
        graph.mark_distance(axis="x")
        graph.btn_reciprocal_mode.setChecked(True)
        QTest.mouseClick(graph.btn_measure, LEFT)
        settle(20)

        def labels(window) -> list[str]:
            items = [*window._marked_measurement_items, *window._scale_annotation_items]
            return [item.toPlainText() for item in items if hasattr(item, "toPlainText")]

        self.assertEqual(labels(graph), ["Reciprocal Δx = 0.3333", "Scale = 0.333333"])
        picture = graph.plot_widget.grab().toImage()
        self.save(graph, "G")
        self.close(graph)
        again = self.open_saved("G")
        self.assertEqual(labels(again), ["Reciprocal Δx = 0.3333", "Scale = 0.333333"])
        self.assertEqual(differs(again.plot_widget, picture), "")
        self.close(again)
        # A scale holds for the x values it was set on.
        profile = a.profile.assign_coords(energy=("energy", a.profile.energy.values * 2.0, a.profile.energy.attrs))
        self.window.experiment.get(a.item_id).profile = profile
        again = self.open_saved("G")
        self.assertIn("The scale set with Measure was for other x values and is left out.", self.said[-1])
        self.assertNotEqual(labels(again)[0], "Reciprocal Δx = 0.3333")
        self.assertIsNone(again.scale_state())


class ColorsOfAddedCurvesTests(CurveGraphCase):
    def test_the_color_of_a_mark_is_not_one_that_was_chosen(self) -> None:
        a, b = self.curve("a"), self.curve("b", 0.5)
        b.profile.attrs[ANALYSIS_METADATA_KEY] = add_analysis_annotation({}, label="b", color="#1e88e5")
        graph = self.graph(a, b)
        self.save(graph, "G")
        for one in (graph, self.open_saved("G")):
            [entry] = one._dropped_profiles
            self.assertEqual((entry["color"], entry["own_color"]), ("#1e88e5", "#1e88e5"))


class TogetherTests(CurveGraphCase):
    def test_duplicate_of_an_opened_one(self) -> None:
        _items, graph = self.dressed()
        self.save(graph, "G")
        self.close(graph)
        again = self.open_saved("G")
        state = self.state(again)
        self.in_front(again)
        known = {item.item_id: item.name for item in self.window.experiment.items()}
        QTest.keyClick(again, Qt.Key.Key_D, Qt.KeyboardModifier.ShiftModifier)
        settle(30)
        copied = self.app.activeWindow()
        self.assertIsNot(copied, again)
        now = self.state(copied)
        names = {item.item_id: item.name.removesuffix("_0") for item in self.window.experiment.items()}
        text = lambda value: json.dumps(value)
        ids = {item_id: next(new for new, name in names.items() if name == old and new not in known) for item_id, old in known.items()}
        wanted = text(state)
        for old, new in ids.items():
            wanted = wanted.replace(old, new)
        self.assert_same(now, json.loads(wanted))

    def test_copied_and_drawn_on_it_is_as_the_first(self) -> None:
        _items, graph = self.dressed()
        picture = render_view(graph.plot_widget)  # what Copy puts on the clipboard
        self.save(graph, "G")
        self.close(graph)
        again = self.open_saved("G")
        self.assertEqual(render_view(again.plot_widget), picture)
        before, layer = self.state(again), again.graph_look.drawing
        self.assertFalse(layer.can_undo())  # nothing to take back in a new window
        layer.add_record({"kind": "text", "text": "new", "points": [[708.0, 0.5]], "pin": "image"})
        self.assertEqual(len(self.state(again)["graph_look"]["drawing"]), 3)
        layer.undo()
        self.assert_same(self.state(again), before)
        # What was drawn on it since is not in the saved one.
        layer.add_record({"kind": "text", "text": "new", "points": [[708.0, 0.5]], "pin": "image"})
        self.assert_same(self.state(self.open_saved("G")), before)

    def test_in_a_figure_it_is_as_its_window(self) -> None:
        items, graph = self.dressed()
        self.save(graph, "G")
        self.in_front(graph)
        figure = self.window.new_figure()
        self.assertTrue(self._wait_until(lambda: figure.contents))
        by_window, = figure.contents.values()
        self.close(graph)
        figure.close()
        self.window._remove_items_now([items[1]])
        self.assertIn(("G", True), self.window._figure_saved_graphs())
        figure = self.window.new_figure()
        figure.add_graph("G")
        self.assertTrue(self._wait_until(lambda: figure.contents))
        panel, = figure.page.panels()
        content = figure.contents[panel.key]
        self.assertEqual((panel.kind, panel.graph, panel.name), ("graph", "G", "C+"))
        self.assertEqual([one.name for one in content.curves], ["C_{+}", "sum"])
        self.assertEqual([one.style for one in content.curves], [by_window.curves[0].style, by_window.curves[2].style])
        self.assertEqual([one["kind"] for one in panel.look["graph_look"]["drawing"]], ["text", "line"])

    def test_with_all_of_another_experiment(self) -> None:
        _items, graph = self.dressed()
        state = self.state(graph)
        self.save(graph, "G")
        other = self.window.experiment
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "other.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.window.import_experiment_nodes(
                {"source_path": str(path), "nodes": [{"type": "folder", "id": other.root_folder_id}]},
                self.window.experiment.root_folder_id,
            )
        self.close(graph)
        self.assertEqual(len(self.entries()), 2)
        again = self.open_saved("G_0")
        self.assertNotIn(again.item_id, [one["item_id"] for one in state["curves"]])
        now = self.state(again)
        self.assertEqual([one["style"] for one in now["curves"]], [one["style"] for one in state["curves"]])
        self.assertEqual(sorted(now["graph_look"]["names"].values()), sorted(state["graph_look"]["names"].values()))

    def test_any_order_of_steps(self) -> None:
        """Random steps, and after each the saved graph opens as it was saved."""
        self.random_steps(11)

    def random_steps(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        items = [self.curve(name, height) for name, height in (("a", 1.0), ("b", 2.0), ("c", 0.3))]
        graph, kept = self.graph(*items), {}
        boxes = ("logYCheck", "derivativeCheck", "yGridCheck", "subtractMeanCheck")

        def style(one) -> None:
            targets = [target["id"] for target in one._profile_graph_style_targets()]
            one.set_profile_curve_style_state(str(rng.choice(targets)), [RED, BLUE, GREEN][rng.integers(3)])

        def typed(one) -> None:
            one.graph_look.set(str(rng.choice(["bottom", "left"])), "title", f"title {rng.integers(99)}")

        def option(one) -> None:
            box = getattr(one.plot_widget.getPlotItem().ctrl, str(rng.choice(boxes)))
            box.setChecked(not box.isChecked())

        def add(one) -> None:
            self.window._add_dropped_profiles(one, [items[rng.integers(3)].item_id])

        def remove(one) -> None:
            if one._dropped_profiles:
                one.remove_dropped_profile(int(rng.integers(len(one._dropped_profiles))))

        def legend(one) -> None:
            one.graph_look.set_legend([None, True, False][rng.integers(3)])

        def zoom(one) -> None:
            low = 700.0 + 20.0 * rng.random()
            one.plot_widget.setXRange(low, low + 5.0, padding=0)

        def draw(one) -> None:
            drawing = one.graph_look.drawing
            drawing.set_records([*drawing.records(), {"kind": "text", "text": "x", "points": [[700.0 + rng.integers(30), 0.5]], "pin": "image"}])

        steps = (style, typed, option, add, remove, legend, zoom, draw)
        for turn in range(12):
            for _step in range(3):
                steps[rng.integers(len(steps))](graph)
            settle(10)
            name = f"g{rng.integers(3)}"
            kept[name] = self.state(graph), graph.plot_widget.grab().toImage(), graph.plot_widget.getPlotItem().vb.width()
            self.save(graph, name, replace=True if find_graph(self.window.experiment.metadata, name) else None)
            if turn % 5 == 4:
                self.close(graph)
                self.through_a_file()
                items = [self.window.experiment.get(item.item_id) for item in items]
            name = str(rng.choice(list(kept)))
            opened = self.open_saved(name)
            with self.subTest(turn=turn, name=name):
                self.assert_same(self.state(opened), kept[name][0])
                if opened.plot_widget.getPlotItem().vb.width() == kept[name][2]:
                    self.assertEqual(differs(opened.plot_widget, kept[name][1]), "")
            self.close(*(one for _key, one in self.window._all_saved_profile_entries() if one is not opened))
            graph = opened


if __name__ == "__main__":
    unittest.main()
