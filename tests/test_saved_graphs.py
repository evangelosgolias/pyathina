"""Saved graphs: an image window saved under a name, with its colours, zoom
and pan, display range, layer, drawing and size and place, and recreated
from Graph > Saved Graphs, as Igor's window recreation macros. They are kept
with the experiment."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtWidgets import QApplication, QDialog, QMessageBox

from pyathina.drawing import saved_records
from pyathina.models import ImageStack
from pyathina.saved_graphs import (
    SAVED_GRAPHS_METADATA_KEY,
    SaveGraphDialog,
    add_graph,
    existing_name,
    find_graph,
    graph_records,
    name_problem,
    next_graph_name,
    remove_graph,
)
from tests.main_window_case import MainWindowTestCase, set_scaling
from tests.qt_cleanup import dispose

TEXT = {"id": "t1", "kind": "text", "points": [[5.0, 6.0]], "text": "domain A"}
ARROW = {
    "id": "a1",
    "kind": "line",
    "points": [[2.0, 3.0], [9.0, 8.0]],
    "style": {"arrow_end": True, "line_color": "#ffd60a"},
}
NOTE = {"id": "n1", "kind": "text", "points": [[12.0, 4.0]], "text": "added later"}


def ids(records) -> list[str]:
    return [record["id"] for record in records]


class GraphNameTests(unittest.TestCase):
    """Names: Graph, then Graph0, Graph1, …, or any name typed, unique
    ignoring case (as Igor's names)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_default_names_are_graph_then_graph0_graph1(self) -> None:
        self.assertEqual(next_graph_name([]), "Graph")
        self.assertEqual(next_graph_name(["Graph"]), "Graph0")
        self.assertEqual(next_graph_name(["Graph", "Graph0"]), "Graph1")
        self.assertEqual(next_graph_name(["graph", "GRAPH0"]), "Graph1")
        # The first name not taken.
        self.assertEqual(next_graph_name(["Graph", "Graph1"]), "Graph0")
        self.assertEqual(next_graph_name(["Graph0", "Overview"]), "Graph")

    def test_a_name_must_be_given_and_may_be_one_in_use(self) -> None:
        taken = ["Graph", "Overview"]
        self.assertEqual(name_problem("", taken), "Type a name.")
        self.assertEqual(name_problem("   ", taken), "Type a name.")
        # A name in use is no problem: saving replaces that graph.
        self.assertIsNone(name_problem("graph", taken))
        self.assertIsNone(name_problem("Graph0", taken))
        self.assertIsNone(name_problem("Fe & Co", taken))
        self.assertEqual(existing_name("graph", taken), "Graph")
        self.assertEqual(existing_name(" Overview ", taken), "Overview")
        self.assertIsNone(existing_name("Graph0", taken))

    def test_the_dialog_offers_the_next_free_name_and_asks_to_replace(self) -> None:
        dialog = SaveGraphDialog(["Graph", "Graph0"], "Fe_L3")
        self.addCleanup(dispose, dialog)
        self.assertEqual(dialog.edit_name.text(), "Graph1")
        self.assertEqual(dialog.edit_name.selectedText(), "Graph1")
        self.assertIn("Fe_L3", dialog.lbl_what.text())
        self.assertTrue(dialog.btn_save.isEnabled())
        self.assertEqual(dialog.lbl_problem.text().strip(), "")
        # A name in use: Save replaces that graph, after asking.
        dialog.edit_name.setText("GRAPH0")
        self.assertTrue(dialog.btn_save.isEnabled())
        self.assertEqual(
            dialog.lbl_problem.text(), "“Graph0” exists: Save replaces it."
        )
        with patch(
            "pyathina.saved_graphs.ask_replace_graph", return_value=False
        ) as asked:
            dialog.accept()  # No: the dialog stays, for another name
        asked.assert_called_once()
        self.assertEqual(asked.call_args.args[1], "Graph0")
        self.assertNotEqual(dialog.result(), QDialog.DialogCode.Accepted)
        dialog.edit_name.setText("  ")
        self.assertFalse(dialog.btn_save.isEnabled())
        with patch("pyathina.saved_graphs.ask_replace_graph") as asked:
            dialog.accept()  # Return without a name does nothing
        asked.assert_not_called()
        self.assertNotEqual(dialog.result(), QDialog.DialogCode.Accepted)
        dialog.edit_name.setText("  graph0\t")
        self.assertEqual(dialog.name(), "graph0")
        with patch(
            "pyathina.saved_graphs.ask_replace_graph", return_value=True
        ) as asked:
            dialog.accept()
        asked.assert_called_once()
        self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)

    def test_a_new_name_is_saved_without_a_question(self) -> None:
        dialog = SaveGraphDialog(["Graph"], "Fe_L3")
        self.addCleanup(dispose, dialog)
        dialog.edit_name.setText("  Overview\t")
        self.assertTrue(dialog.btn_save.isEnabled())
        self.assertEqual(dialog.lbl_problem.text().strip(), "")
        self.assertEqual(dialog.name(), "Overview")
        with patch("pyathina.saved_graphs.ask_replace_graph") as asked:
            dialog.accept()
        asked.assert_not_called()
        self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)

    def test_the_list_of_saved_graphs_in_the_experiment_metadata(self) -> None:
        metadata: dict = {}
        self.assertEqual(graph_records(metadata), [])
        add_graph(metadata, {"name": "Graph", "item_id": "a"})
        add_graph(metadata, {"name": "Graph0", "item_id": "b"})
        self.assertEqual(
            [record["name"] for record in metadata[SAVED_GRAPHS_METADATA_KEY]],
            ["Graph", "Graph0"],
        )
        with self.assertRaises(ValueError):
            add_graph(metadata, {"name": "graph", "item_id": "c"})
        with self.assertRaises(ValueError):
            add_graph(metadata, {"name": "  ", "item_id": "c"})
        # Replacing keeps the place in the list.
        add_graph(metadata, {"name": "graph", "item_id": "c"}, replace=True)
        self.assertEqual(
            [(r["name"], r["item_id"]) for r in metadata[SAVED_GRAPHS_METADATA_KEY]],
            [("graph", "c"), ("Graph0", "b")],
        )
        add_graph(metadata, {"name": "Graph", "item_id": "a"}, replace=True)
        self.assertEqual(find_graph(metadata, "Graph0")["item_id"], "b")
        self.assertEqual(find_graph(metadata, "GRAPH0")["item_id"], "b")
        self.assertIsNone(find_graph(metadata, "Graph1"))
        # Entries a file could hold that are not saved graphs are left out.
        metadata[SAVED_GRAPHS_METADATA_KEY] += [
            "junk",
            {"name": "", "item_id": "d"},
            {"name": "No dataset"},
            {"name": "graph0", "item_id": "e"},  # the same name again
        ]
        self.assertEqual(
            [record["name"] for record in graph_records(metadata)],
            ["Graph", "Graph0"],
        )
        self.assertTrue(remove_graph(metadata, "graph"))
        self.assertFalse(remove_graph(metadata, "Graph"))
        self.assertEqual(
            [record["name"] for record in graph_records(metadata)], ["Graph0"]
        )


class SavedGraphWindowTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True

    # ------------------------------------------------------------ helpers
    def show_image(self, name: str = "Fe_L3", shape=(6, 40, 50)):
        """Display a stack and make its window the active one."""
        rng = np.random.default_rng(len(name))
        data = (rng.random(shape) * 1000.0).astype(np.float32)
        item_id = self.window.add_stack_to_experiment(ImageStack(data, name=name))
        self.window.display_experiment_item(item_id)
        self.app.processEvents()
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id, display)
        return item_id, display

    def style(self, display, *, layer, view, preset, levels, mode="auto",
              lock=True, hist=True, size=(560, 470)):
        """Change everything a saved graph keeps."""
        display.resize(*size)
        self.app.processEvents()
        display.set_frame(layer)
        display.viewer.hist.gradient.loadPreset(preset)
        display.btn_hist.setChecked(hist)
        if mode == "auto":
            display.auto_contrast()
        else:
            display.histogram_mean_3sigma()
        display.chk_lock_levels.setChecked(lock)
        display.viewer.plot.setXRange(*view[0], padding=0)
        display.viewer.plot.setYRange(*view[1], padding=0)
        self.assertTrue(self._wait_until(
            lambda: not display._contrast_update_timer.isActive()
        ))
        display.viewer.hist.setLevels(*levels)  # as typed in the fields
        self.app.processEvents()

    def save_graph(self, display=None, name="Graph"):
        with patch(
            "pyathina.saved_graphs.ask_graph_name", return_value=name
        ) as ask:
            record = self.window.save_graph(display)
        return record, ask

    def saved_entries(self) -> list[str]:
        """Graph > Saved Graphs as the user sees it: '--' for a line, then
        the entries, '(off)' after greyed-out ones."""
        self.window.subject_menus["Graph"].aboutToShow.emit()
        menu = self.window.saved_graphs_menu
        menu.aboutToShow.emit()
        return [
            "--"
            if action.isSeparator()
            else action.text() + ("" if action.isEnabled() else " (off)")
            for action in menu.actions()
        ]

    def menu_action(self, menu, text: str):
        self.window.subject_menus["Graph"].aboutToShow.emit()
        menu.aboutToShow.emit()
        matches = [action for action in menu.actions() if action.text() == text]
        self.assertEqual(len(matches), 1, [a.text() for a in menu.actions()])
        return matches[0]

    def recreate(self, name: str, choice: str | None = "not asked"):
        """Choose Graph > Saved Graphs > name; ``choice`` answers the
        question about the drawing: "put_back", "keep" or None (Cancel); by
        default it must not be asked. Returns the window it opened, or
        None."""
        before = {id(w) for _key, w in self.window._all_stack_display_entries()}
        record = find_graph(self.window.experiment.metadata, name)
        dataset_name = self.window.experiment.get(record["item_id"]).name
        action = self.menu_action(
            self.window.saved_graphs_menu, f"{name}  ({dataset_name})"
        )
        with patch(
            "pyathina.saved_graphs.ask_drawing_choice",
            return_value=None if choice == "not asked" else choice,
        ) as asked:
            action.trigger()
        self.app.processEvents()
        if choice == "not asked":
            asked.assert_not_called()
        else:
            asked.assert_called_once()
            self.assertEqual(asked.call_args.args[1:], (name, dataset_name))
        new = [
            w for _key, w in self.window._all_stack_display_entries()
            if id(w) not in before
        ]
        self.assertLessEqual(len(new), 1)
        return new[0] if new else None

    def settle(self, display) -> None:
        """Wait for the restore's deferred steps (the levels are applied
        again after the queued geometry changes)."""
        self.assertTrue(
            self._wait_until(lambda: not display._suspend_contrast_updates)
        )
        self.app.processEvents()

    def assert_view(self, display, view) -> None:
        (x0, x1), (y0, y1) = display.viewer.plot.vb.viewRange()
        np.testing.assert_allclose([x0, x1, y0, y1], [*view[0], *view[1]], atol=1e-6)

    # -------------------------------------------------------------- tests
    def test_the_save_button_sits_before_the_active_badge(self) -> None:
        _first_id, first = self.show_image("first")
        _second_id, second = self.show_image("second")  # now the active one
        self.app.processEvents()
        flow = second.toolbar.layout()
        widgets = [flow.itemAt(index).widget() for index in range(flow.count())]
        self.assertEqual(widgets[-2:], [second.btn_save_graph, second.lbl_active])
        button = second.btn_save_graph
        self.assertEqual(button.text(), "")  # an icon, as Copy
        self.assertEqual(button.accessibleName(), "Save graph")
        self.assertIn("Graph > Saved Graphs", button.toolTip())
        self.assertEqual(button.width(), second.btn_copy_display.width())
        # On the toolbar's line, at its right end: the button, then the badge.
        self.assertFalse(second.lbl_active.isHidden())
        self.assertEqual(button.y(), second.btn_hist.y())
        self.assertLess(button.geometry().right(), second.lbl_active.geometry().left())
        self.assertEqual(
            second.lbl_active.geometry().right(), second.toolbar.width() - 1
        )
        # A window that is not the active one: the button at the end.
        self.assertTrue(first.lbl_active.isHidden())
        self.assertFalse(first.btn_save_graph.isHidden())
        self.assertEqual(
            first.btn_save_graph.geometry().right(), first.toolbar.width() - 1
        )

    def test_the_button_and_the_badge_never_widen_the_window(self) -> None:
        first_id, first = self.show_image("first")
        _second_id, second = self.show_image("second")  # now the active one
        self.app.processEvents()
        narrowest = first.minimumSizeHint().width()
        self.assertEqual(second.minimumSizeHint().width(), narrowest)
        # The narrowest window, made the active one: the badge comes on a
        # line of its own with the button, at the right; nothing overlaps
        # and the window keeps its width.
        first.resize(narrowest, first.height())
        self.app.processEvents()
        self.window._set_active_window(first_id, first)
        self.app.processEvents()
        self.assertFalse(first.lbl_active.isHidden())
        self.assertEqual(first.width(), narrowest)
        shown = [
            widget.geometry()
            for widget in (
                first.btn_hist, first.chk_lock_aspect, first.chk_tight_area,
                first.btn_copy_display, first.btn_save_graph, first.lbl_active,
            )
        ]
        for index, box in enumerate(shown):
            for other in shown[index + 1:]:
                self.assertFalse(box.intersects(other), (box, other))
        self.assertGreater(first.btn_save_graph.y(), first.btn_hist.y())
        self.assertEqual(
            first.lbl_active.geometry().right(), first.toolbar.width() - 1
        )
        self.assertLess(
            first.btn_save_graph.geometry().right(),
            first.lbl_active.geometry().left(),
        )

    def test_the_button_saves_its_own_window_not_the_active_one(self) -> None:
        first_id, first = self.show_image("first")
        _second_id, _second = self.show_image("second")  # the active one
        first.set_frame(4)
        with patch(
            "pyathina.saved_graphs.ask_graph_name", return_value="Graph"
        ) as ask:
            first.btn_save_graph.click()
        ask.assert_called_once()
        self.assertEqual(ask.call_args.args[1:], ([], "first"))
        (record,) = graph_records(self.window.experiment.metadata)
        self.assertEqual(record["name"], "Graph")
        self.assertEqual(record["item_id"], first_id)
        self.assertEqual(record["layer"], 4)

    def test_a_cancelled_name_saves_nothing(self) -> None:
        _item_id, display = self.show_image()
        record, ask = self.save_graph(display, name=None)
        ask.assert_called_once()
        self.assertIsNone(record)
        self.assertEqual(graph_records(self.window.experiment.metadata), [])

    def test_saving_keeps_what_the_window_shows(self) -> None:
        item_id, display = self.show_image()
        self.window._save_drawing_state(item_id, [TEXT, ARROW])
        view = ((8.0, 30.0), (5.0, 22.0))
        self.style(display, layer=3, view=view, preset="viridis",
                   levels=(120.5, 870.25), mode="mean_sigma")
        record, ask = self.save_graph(display)
        self.assertEqual(ask.call_args.args[1:], ([], "Fe_L3"))
        self.assertEqual(record["name"], "Graph")
        self.assertEqual(record["item_id"], item_id)
        self.assertEqual(record["dataset_name"], "Fe_L3")
        self.assertEqual(record["layer"], 3)
        np.testing.assert_allclose(
            np.ravel(record["view_range"]), [8.0, 30.0, 5.0, 22.0], atol=1e-6
        )
        state = record["display_state"]
        self.assertEqual(state["levels"], [120.5, 870.25])
        self.assertEqual(state["contrast_mode"], "mean_sigma")
        self.assertTrue(state["lock_contrast"])
        self.assertTrue(state["hist_visible"])
        self.assertEqual(state["gradient"], display.viewer.hist.gradient.saveState())
        self.assertEqual(ids(record["drawing"]), ["t1", "a1"])
        self.assertTrue(record["geometry"])
        self.assertEqual(
            graph_records(self.window.experiment.metadata), [record]
        )
        # The next one is offered Graph0.
        _record, ask = self.save_graph(display, name="Graph0")
        self.assertEqual(ask.call_args.args[1], ["Graph"])

    def test_saving_under_a_name_in_use_replaces_that_graph(self) -> None:
        item_id, display = self.show_image()
        display.set_frame(3)
        self.save_graph(display, "Graph")
        self.save_graph(display, "Graph0")
        display.set_frame(1)
        record, ask = self.save_graph(display, "graph")  # the dialog asked
        self.assertEqual(ask.call_args.args[1], ["Graph", "Graph0"])
        records = graph_records(self.window.experiment.metadata)
        self.assertEqual([r["name"] for r in records], ["graph", "Graph0"])
        self.assertIs(records[0], record)
        self.assertEqual(records[0]["layer"], 1)
        self.assertEqual(records[1]["layer"], 3)
        self.assertEqual(
            self.saved_entries(),
            ["graph  (Fe_L3)", "Graph0  (Fe_L3)", "--", "Delete"],
        )

    def test_plot_saved_graphs_lists_them(self) -> None:
        self.assertEqual(self.saved_entries(), ["None (off)"])
        first_id, first = self.show_image("Fe_L3")
        _second_id, second = self.show_image("Co & Ni")
        self.save_graph(first, "Graph")
        self.save_graph(second, "Graph0")
        self.assertEqual(
            self.saved_entries(),
            ["Graph  (Fe_L3)", "Graph0  (Co && Ni)", "--", "Delete"],
        )
        self.window.rename_experiment_item(first_id, "Fe_L3_XMCD")
        self.assertEqual(self.saved_entries()[0], "Graph  (Fe_L3_XMCD)")
        # The dataset removed: still listed, greyed out, until deleted.
        self.window._remove_items_now([self.window.experiment.get(first_id)])
        self.assertEqual(
            self.saved_entries(),
            ["Graph  (dataset removed) (off)", "Graph0  (Co && Ni)", "--", "Delete"],
        )
        delete_menu = self.window.saved_graphs_delete_menu
        delete_menu.aboutToShow.emit()
        self.assertEqual(
            [action.text() for action in delete_menu.actions()],
            ["Graph…", "Graph0…"],
        )

    def test_choosing_one_recreates_the_window_as_it_was_saved(self) -> None:
        item_id, display = self.show_image()
        self.window._save_drawing_state(item_id, [TEXT, ARROW])
        view = ((8.0, 30.0), (5.0, 22.0))
        self.style(display, layer=3, view=view, preset="viridis",
                   levels=(120.5, 870.25), mode="mean_sigma", size=(560, 470))
        record, _ask = self.save_graph(display)
        # The window changes after it was saved.
        self.style(display, layer=1, view=((0.0, 49.0), (0.0, 39.0)),
                   preset="grey", levels=(10.0, 20.0), mode="auto",
                   lock=False, hist=False, size=(600, 520))
        recreated = self.recreate("Graph")
        self.assertIsNotNone(recreated)
        self.assertIsNot(recreated, display)  # a new window, as Igor's macros
        self.assertEqual(recreated.item_id, item_id)
        self.settle(recreated)
        self.assertEqual(recreated.current_index, 3)
        self.assertEqual(recreated.viewer.hist.gradient.saveState(),
                         record["display_state"]["gradient"])
        self.assertEqual(tuple(recreated.viewer.hist.getLevels()), (120.5, 870.25))
        self.assertEqual(recreated._contrast_mode, "mean_sigma")
        self.assertTrue(recreated.chk_lock_levels.isChecked())
        self.assertTrue(recreated.btn_hist.isChecked())
        self.assertFalse(recreated.chk_lock_aspect.isChecked())
        self.assertFalse(recreated.chk_tight_area.isChecked())
        self.assertEqual((recreated.width(), recreated.height()), (560, 470))
        self.assert_view(recreated, view)
        self.assertEqual(
            [item.object_id for item in recreated.viewer.drawing_layer.items()],
            ["t1", "a1"],
        )
        # The window it was saved from is as it was changed to.
        self.assertEqual(display.current_index, 1)
        self.assertIs(self.window._active_stack_display_window, recreated)

    def test_levels_without_lock_come_back_too(self) -> None:
        _item_id, display = self.show_image()
        view = ((10.0, 40.0), (4.0, 30.0))
        self.style(display, layer=2, view=view, preset="inferno",
                   levels=(300.0, 650.0), lock=False)
        self.save_graph(display)
        recreated = self.recreate("Graph")
        self.settle(recreated)
        self.assertFalse(recreated.chk_lock_levels.isChecked())
        self.assertEqual(tuple(recreated.viewer.hist.getLevels()), (300.0, 650.0))
        self.assert_view(recreated, view)
        # A view change that shows the same pixels keeps them, as in any
        # window (other pixels take new levels while Lock is off).
        recreated._update_contrast_after_view_change()
        self.assertEqual(tuple(recreated.viewer.hist.getLevels()), (300.0, 650.0))

    def test_the_drawing_is_put_back_only_when_asked(self) -> None:
        item_id, display = self.show_image()
        self.window._save_drawing_state(item_id, [TEXT, ARROW])
        self.save_graph(display)
        item = self.window.experiment.get(item_id)

        def shown(window) -> list[str]:
            return [i.object_id for i in window.viewer.drawing_layer.items()]

        def close(window) -> None:
            window.close()
            self.app.processEvents()

        close(display)
        first = self.recreate("Graph")  # unchanged: not asked
        self.assertTrue(first.shows_image_drawing)
        # Changed since it was saved. Beside the image's first window the
        # recreated one draws apart, with the saved drawing as its own: no
        # question, and the image's drawing stays.
        self.window._save_drawing_state(item_id, [TEXT, NOTE])
        beside = self.recreate("Graph")
        self.assertFalse(beside.shows_image_drawing)
        self.assertEqual(shown(beside), ["t1", "a1"])
        self.assertEqual(shown(first), ["t1", "n1"])
        self.assertEqual(ids(saved_records(item.stack.data_array.attrs)), ["t1", "n1"])
        # With no window showing the image's drawing the new window is its
        # first, so athina asks. Cancel opens nothing.
        close(first)
        self.assertIsNone(self.recreate("Graph", choice=None))
        kept = self.recreate("Graph", choice="keep")
        self.assertTrue(kept.shows_image_drawing)
        self.assertEqual(ids(saved_records(item.stack.data_array.attrs)), ["t1", "n1"])
        self.assertEqual(shown(kept), ["t1", "n1"])
        close(kept)
        put_back = self.recreate("Graph", choice="put_back")
        self.assertEqual(ids(saved_records(item.stack.data_array.attrs)), ["t1", "a1"])
        self.assertEqual(shown(put_back), ["t1", "a1"])
        self.assertEqual(shown(beside), ["t1", "a1"])  # its own, as it was
        # One step that ⌘Z (drawing tools open) undoes in the new window.
        self.assertTrue(put_back.viewer.drawing_layer.can_undo())
        put_back.viewer.drawing_layer.undo()
        self.assertEqual(ids(saved_records(item.stack.data_array.attrs)), ["t1", "n1"])
        self.assertEqual(shown(beside), ["t1", "a1"])

    def test_a_graph_of_a_second_window_keeps_its_own_drawing(self) -> None:
        item_id, display = self.show_image()
        self.window._save_drawing_state(item_id, [TEXT])
        second = self.window.display_experiment_item(item_id)
        second.viewer.drawing_layer.add_record(dict(ARROW))
        record, _ask = self.save_graph(second)
        self.assertEqual(ids(record["drawing"]), ["a1"])
        recreated = self.recreate("Graph")  # beside the first: its own again
        self.assertEqual(
            [i.object_id for i in recreated.viewer.drawing_layer.items()], ["a1"]
        )
        item = self.window.experiment.get(item_id)
        self.assertEqual(ids(saved_records(item.stack.data_array.attrs)), ["t1"])

    def test_a_graph_follows_the_calibration_of_its_dataset(self) -> None:
        # The view stayed at 20-45 of an image that ended at 4.9 µm, and Put
        # back put the drawing off the image.
        item_id, display = self.show_image(shape=(1, 40, 50))
        self.window._save_drawing_state(item_id, [TEXT, ARROW])
        display.chk_lock_aspect.setChecked(False)
        display.viewer.plot.setXRange(20.0, 45.0, padding=0)
        display.viewer.plot.setYRange(10.0, 30.0, padding=0)
        self.app.processEvents()
        record, _ask = self.save_graph(display)
        self.assertEqual(record["axes"], {"x": [0.0, 49.0, 50], "y": [0.0, 39.0, 40]})
        display.close()

        def calibrate(x_range, y_range, units) -> None:
            dialog = MagicMock()
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.scaling.return_value = (
                {"x": x_range, "y": y_range, "z": None},
                {"x": "x", "y": "y", "z": "layer"},
                {"x": units, "y": units, "z": ""},
            )
            with patch("pyathina.app_scaling.DatasetScalingDialog", return_value=dialog):
                self.window.set_item_scaling(item_id)

        # 0.1 µm per pixel, y counted from below: y = 4 - 0.1 row.
        calibrate((0.0, 4.9), (4.0, 0.1), "µm")
        recreated = self.recreate("Graph")  # only the scale changed: not asked
        self.settle(recreated)
        self.assert_view(recreated, ((2.0, 4.5), (1.0, 3.0)))
        # A graph of athina 1.42.12 or earlier has no axes: nobody can tell
        # that 20-45 were pixels, and that is not on the image: all of it.
        axes = find_graph(self.window.experiment.metadata, "Graph").pop("axes")
        beside = self.recreate("Graph")
        self.settle(beside)
        self.assert_view(beside, ((-0.05, 4.95), (0.05, 4.05)))
        find_graph(self.window.experiment.metadata, "Graph")["axes"] = axes
        beside.close()
        recreated.close()

        # The saved drawing back on its pixels.
        self.window._save_drawing_state(item_id, [NOTE])
        self.recreate("Graph", choice="put_back").close()
        item = self.window.experiment.get(item_id)
        text, arrow = saved_records(item.stack.data_array.attrs)
        np.testing.assert_allclose(text["points"], [[0.5, 3.4]])
        np.testing.assert_allclose(arrow["points"], [[0.2, 3.7], [0.9, 3.2]])

        # Back in pixels, by way of nm: as it was saved, and not asked.
        calibrate((0.0, 4900.0), (4000.0, 100.0), "nm")
        calibrate((0.0, 49.0), (0.0, 39.0), "")
        recreated = self.recreate("Graph")
        self.settle(recreated)
        self.assert_view(recreated, ((20.0, 45.0), (10.0, 30.0)))

    def test_a_graph_of_a_cropped_dataset_keeps_its_place(self) -> None:
        item_id, display = self.show_image(shape=(1, 40, 50))
        display.chk_lock_aspect.setChecked(False)
        display.viewer.plot.setXRange(20.0, 45.0, padding=0)
        display.viewer.plot.setYRange(10.0, 30.0, padding=0)
        self.save_graph(display)
        display.close()
        item = self.window.experiment.get(item_id)
        cropped = item.stack.data_array.isel(x=slice(15, None))
        self.window.experiment.update_stack(item_id, ImageStack(cropped, name="c"), update_name=False)
        recreated = self.recreate("Graph")
        self.settle(recreated)
        self.assert_view(recreated, ((20.0, 45.0), (10.0, 30.0)))

    def on_the_page(self, name: str, look):
        """What ``look`` reads from the image of a figure's panel made of a
        saved graph whose window is closed."""
        panel = self.window._figure_panel_of_graph(name)
        panel.key = "a"
        hidden = self.window._hidden_image(panel, self.window.experiment.get(panel.item_id))
        try:
            return look(hidden), hidden.figure_notes
        finally:
            hidden.close()
            dispose(hidden)

    def test_a_graph_of_a_layer_or_chunk_after_a_new_scale_and_others_removed(self) -> None:
        # Image 6 (chunk 3) was shown for image 5 (chunk 2), and nothing was
        # said: the new numbers of the axis were compared with the old ones.
        def scale(item_id, axis):
            item = self.window.experiment.get(item_id)
            scaled = item.full_stack.with_linear_axis_ranges(
                **{f"{axis}_range": (700.0, 709.0)}, axis_units={axis: "eV" if axis == "z" else "s"}
            )
            self.window._record_image_operation(scaled, item, "set_dataset_scaling")
            self.window.experiment.update_stack(item_id, scaled, update_name=False, whole=True)

        def shows(window) -> float:
            return float(window.stack.data[window.current_index, 3, 3])

        for axis, shape, kept in (("z", (8, 6, 7), 5), ("t", (4, 2, 6, 7), 2)):
            for number, steps in enumerate((
                ("remove", "scale"), ("scale", "remove"), ("rename", "scale", "remove"), ("scale", "remove", "scale"),
                ("scale", "gone"), ("scale", "turn"), ("turn", "scale"),
            )):
                if axis == "t" and "turn" in steps:
                    continue
                with self.subTest(axis=axis, steps=steps):
                    values = np.zeros(shape, np.float32)
                    values += np.arange(shape[0]).reshape(-1, *[1] * (len(shape) - 1))
                    item_id = self.window.add_stack_to_experiment(ImageStack(values, name=f"{axis}{number}"))
                    display = self.window.display_experiment_item(item_id)
                    if axis == "z":
                        display.set_frame(kept)
                    else:
                        self.window.set_item_chunk(item_id, kept)
                    name = f"G{axis}{number}"
                    self.save_graph(display, name=name)
                    for step in steps:
                        if step == "scale":
                            scale(item_id, axis)
                        elif step == "rename":
                            self.window.rename_experiment_item(item_id, f"other {axis}{number}")
                        elif step == "turn":
                            self.window._set_active_window(item_id, display)
                            self.window.flip_active_stack()
                        else:
                            which = f"{kept}-{kept}" if step == "gone" else "0-0"
                            self.window._set_active_window(item_id, display)
                            with patch("PyQt6.QtWidgets.QInputDialog.getText", return_value=(which, True)):
                                (self.window.remove_active_images if axis == "z" else self.window.remove_active_chunks)()
                    display.close()
                    shown, notes = self.on_the_page(name, shows)
                    recreated = self.window.recreate_saved_graph(name)
                    said = self.window.statusBar().currentMessage()
                    for text in (said, " ".join(notes)):
                        self.assertEqual("is no longer in" in text, "gone" in steps, text)
                    if "gone" not in steps:
                        self.assertEqual((shown, shows(recreated)), (kept, kept))
                    recreated.close()

    def test_a_graph_after_layers_turned_round_or_their_values_typed_backwards(self) -> None:
        # The values of an even axis are kept by its two ends: turned round,
        # they differed by their rounding, which was taken for a new scale.
        for number, (step, width) in enumerate((("turned", 0.05), ("typed", 1.0))):
            with self.subTest(step=step):
                energies = np.arange(24) * width
                stack = ImageStack(np.zeros((24, 6, 7), np.float32) + np.arange(24).reshape(-1, 1, 1), name=f"Fe{number}")
                item_id = self.window.add_stack_to_experiment(ImageStack.from_xarray(
                    stack.data_array.assign_coords(z=("z", energies, {"units": "eV"})), name=stack.name
                ))
                display = self.window.display_experiment_item(item_id)
                display.set_frame(7)
                self.save_graph(display, name=f"Graph{number}")
                self.window.rename_experiment_item(item_id, f"Co{number}")  # the images' names do not tell
                self.window._set_active_window(item_id, display)
                if step == "turned":
                    self.window.flip_active_stack()
                else:
                    item = self.window.experiment.get(item_id)
                    scaled = item.full_stack.with_linear_axis_ranges(z_range=(float(energies[-1]), 0.0))
                    self.window._record_image_operation(scaled, item, "set_dataset_scaling")
                    self.window.experiment.update_stack(item_id, scaled, update_name=False, whole=True)
                    with patch("PyQt6.QtWidgets.QInputDialog.getText", return_value=("0-0", True)):
                        self.window.remove_active_images()
                display.close()
                shown = self.on_the_page(f"Graph{number}", lambda one: float(one.stack.data[one.current_index, 3, 3]))
                self.assertEqual(shown, (7.0, []))

    def test_a_graph_of_exchanged_layers_and_chunks_after_restore(self) -> None:
        # As many layers as chunks: the exchange was taken for a new scale.
        values = np.arange(6).reshape(-1, 1, 1, 1) * 10.0 + np.arange(6).reshape(-1, 1, 1) + np.zeros((6, 6, 5, 7))
        stack = ImageStack(values.astype(np.float32), name="Fe").with_linear_axis_ranges(
            z_range=(700.0, 705.0), t_range=(0.0, 50.0), axis_units={"z": "eV", "t": "s"}
        )
        item_id = self.window.add_stack_to_experiment(stack)
        display = self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id, display)
        self.window.swap_active_layers_and_chunks()
        self.window.set_item_chunk(item_id, 2)
        display.set_frame(4)
        self.assertEqual(display.stack.data[4, 0, 0], 42.0)
        self.save_graph(display)
        self.window.restore_experiment_backup(item_id)
        self.window._set_active_window(item_id, display)
        with patch("PyQt6.QtWidgets.QInputDialog.getText", return_value=("0-0", True)):
            self.window.remove_active_images()
        display.close()
        shown = self.on_the_page("Graph", lambda one: float(one.stack.data[one.current_index, 0, 0]))
        self.assertEqual(shown, (42.0, []))

    def test_a_graph_whose_layer_nothing_tells_says_so(self) -> None:
        # One of 1.80.3, of a stack that was given energies in that version.
        item_id, display = self.show_image(shape=(6, 6, 7))
        display.set_frame(3)
        self.save_graph(display)
        record = find_graph(self.window.experiment.metadata, "Graph")
        record["layers"]["unit"], record["layers"]["names"] = "s", None
        self.window._set_active_window(item_id, display)
        with patch("PyQt6.QtWidgets.QInputDialog.getText", return_value=("0-0", True)):
            self.window.remove_active_images()
        display.close()
        self.window.recreate_saved_graph("Graph")
        self.assertIn("Its layer is no longer in", self.window.statusBar().currentMessage())

    def test_a_graph_follows_a_new_scale_and_a_crop(self) -> None:
        # The rectangle stood in the µm of the old scale, beside its square.
        def places(window):
            rectangle = next(one for one in window.viewer.drawing_layer.records() if one["kind"] == "rectangle")
            coords, values = window.stack.data_array.coords, window.stack.data[0]
            rows, columns = np.nonzero(values > 0.5)
            square = [[coords["x"].values[columns[at]], coords["y"].values[rows[at]]] for at in (0, -1)]
            view = window.viewer.plot.vb.viewRect().normalized()
            return np.array(rectangle["points"]), np.array(square), (view.center().x(), view.center().y())

        def crop(item) -> None:
            size = item.stack.data.shape[-1]
            self.window._crop_to_equal_lateral_dimensions([item], [(size, size), (size - 5, size - 4)], "end", True)

        def restore(item) -> None:
            self.window.restore_experiment_backup(item.item_id)

        def scale(item) -> None:
            rows, columns = item.stack.data.shape[-2:]
            set_scaling(self.window, item, (3.0, 3.0 + 0.05 * (columns - 1)), (0.0, 0.05 * (rows - 1)))

        for number, steps in enumerate(((scale, crop), (crop, scale), (scale, crop, scale), (crop, scale, restore))):
            with self.subTest(steps=[step.__name__ for step in steps]):
                values = np.zeros((1, 40, 40), np.float32)
                values[0, 24:28, 18:22] = 1.0
                item_id = self.window.add_stack_to_experiment(ImageStack(values, name=f"Fe{number}"))
                display = self.window.display_experiment_item(item_id)
                display.viewer.drawing_layer.replace_records(
                    [{"kind": "rectangle", "pin": "image", "points": [[17.5, 23.5], [21.5, 27.5]]}]
                )
                display.viewer.plot.vb.setRange(xRange=(14.5, 24.5), yRange=(20.5, 30.5), padding=0.0)
                self.app.processEvents()
                self.save_graph(display, name=f"Graph{number}")
                display.close()
                for step in steps:
                    step(self.window.experiment.get(item_id))
                item = self.window.experiment.get(item_id)
                pixel = abs(float(np.diff(item.stack.data_array.coords["x"].values[:2])[0]))
                (rectangle, square, centre), notes = self.on_the_page(f"Graph{number}", places)
                self.assertEqual(notes, [])
                with patch("pyathina.saved_graphs.ask_drawing_choice", return_value="put_back"):
                    recreated = self.window.recreate_saved_graph(f"Graph{number}")
                self.settle(recreated)
                again = places(recreated)
                for corners, bright, middle in ((rectangle, square, centre), again):
                    np.testing.assert_allclose(corners, bright + np.array([[-0.5], [0.5]]) * pixel, atol=1e-6)
                    np.testing.assert_allclose(middle, bright.mean(axis=0), atol=1e-6)

    def test_a_graph_of_an_image_that_was_turned(self) -> None:
        """On a square image nothing else tells that k_x is k_y now."""
        item_id, display = self.show_image(shape=(1, 40, 40))
        look = display.viewer.look
        look.set("top", "title", "k_{x}")
        look.set("top", "from", 20.0)
        display.viewer.drawing_layer.replace_records([
            {"kind": "text", "text": "K", "pin": "image", "points": [[25.0, 10.0]]},
            {"kind": "scalebar", "length": 5.0, "units": "px", "pin": "figure", "points": [[0.1, 0.9]]},
        ])
        self.save_graph(display)
        self.assertEqual(self.recreate("Graph").viewer.look.typed("top"), {"title": "k_{x}", "from": 20.0})
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            self.window._overwrite_with_rotation(item_id, 90.0, False)
        turned = self.recreate("Graph")
        self.settle(turned)
        self.assertEqual(turned.viewer.look.typed("top"), {})
        self.assertLess(turned.viewer.plot.vb.viewRange()[0][0], 1.0)
        self.assertEqual([record["kind"] for record in turned.viewer.drawing_layer.records()], ["scalebar"])
        self.assertIn(
            "Its image was turned or flipped since. Left out: what was typed for its axes, text and shapes, the place it showed.",
            self.window.statusBar().currentMessage(),
        )

    def test_the_chunk_of_4d_data_comes_back(self) -> None:
        item_id, display = self.show_image("hs", shape=(3, 4, 20, 24))
        self.window.set_item_chunk(item_id, 2)
        self.save_graph(display)
        self.window.set_item_chunk(item_id, 0)
        recreated = self.recreate("Graph")
        self.assertEqual(self.window.experiment.get(item_id).current_chunk, 2)
        self.assertIs(recreated.stack, self.window.experiment.get(item_id).stack)

    def show_chunks(self, chunks: int, layers: int, units=("s", "eV")):
        """4D data whose every image holds 10 x chunk + layer; chunk 1, layer 0 shown."""
        values = np.zeros((chunks, layers, 6, 7), np.float32)
        values += np.add.outer(10.0 * np.arange(chunks), np.arange(layers))[..., None, None]
        values[..., 0, 0] += 0.5
        stack = ImageStack(values, name="hs").with_linear_axis_ranges(
            t_range=(0.0, chunks - 1.0), z_range=(700.0, 699.0 + layers) if units[1] else (0.0, layers - 1.0),
            axis_units={"t": units[0], "z": units[1]},
        )
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id, display)
        self.window.set_item_chunk(item_id, 1)
        display.set_frame(0)
        return item_id, display

    def remove_chunks(self, item_id: str, which: str) -> None:
        self.window._set_active_window(item_id)
        with patch("PyQt6.QtWidgets.QInputDialog.getText", return_value=(which, True)):
            self.window.remove_active_chunks()

    def test_a_graph_whose_chunk_is_gone_when_one_is_left(self) -> None:
        # "Recreated", and nothing else, over the image of another chunk.
        for removed, there in (("1", False), ("0", True)):
            with self.subTest(removed=removed):
                item_id, display = self.show_chunks(2, 4)
                self.save_graph(display, name=f"G{removed}")
                self.remove_chunks(item_id, removed)
                self.assertFalse(self.window.experiment.get(item_id).is_4d)
                recreated = self.window.recreate_saved_graph(f"G{removed}")
                said = self.window.statusBar().currentMessage()
                self.assertEqual("Its chunk is no longer in hs" in said, not there, said)
                self.assertEqual(recreated.stack.data[recreated.current_index, 3, 3], 10.0 if there else 0.0)

    def test_a_graph_of_chunks_and_layers_that_changed_places(self) -> None:
        # The old numbers were taken: layer 0 of chunk 1 became layer 1 of
        # chunk 0 there, another image, and nothing was said.
        for number, (units, then) in enumerate((
            (("s", "eV"), ""), (("index", "index"), ""), (("s", "eV"), "0"), (("s", "eV"), "1"), (("s", "eV"), "1,2"),
        )):
            with self.subTest(units=units, then=then):
                item_id, display = self.show_chunks(3, 3, units)
                display.viewer.drawing_layer.replace_records(
                    [{"kind": "text", "text": "B", "layer": 0, "points": [[2.0, 2.0]]}]
                )
                record, _ask = self.save_graph(display, name=f"S{number}")
                self.window._set_active_window(item_id)
                self.window.swap_active_layers_and_chunks()
                if then:
                    self.remove_chunks(item_id, then)
                self.window.set_item_chunk(item_id, 0)
                with patch("pyathina.saved_graphs.ask_drawing_choice", return_value="keep"):
                    recreated = self.window.recreate_saved_graph(f"S{number}")
                said = self.window.statusBar().currentMessage()
                gone = "0" in then
                self.assertEqual("Its layer is no longer in hs" in said, gone, said)
                self.assertEqual(recreated.stack.data[recreated.current_index, 3, 3], 11.0 if gone else 10.0)
                # A graph of athina 1.80.0 or earlier did not count the swaps: by its units.
                if units[1] == "eV" and not then:
                    del record["chunks"]["swaps"]
                    self.window.set_item_chunk(item_id, 2)
                    with patch("pyathina.saved_graphs.ask_drawing_choice", return_value="keep"):
                        recreated = self.window.recreate_saved_graph(f"S{number}")
                    self.assertEqual(recreated.stack.data[recreated.current_index, 3, 3], 10.0)

    def test_a_graph_whose_layer_is_gone_when_one_is_left_and_swapped(self) -> None:
        # The layers became chunks, one of which was left: the data were 3D,
        # and nothing was said of another layer shown.
        for number, (layers, removed, then) in enumerate(((2, "0", ""), (2, "1", ""), (3, "0", "0"), (3, "2", "1"))):
            with self.subTest(layers=layers, removed=removed, then=then):
                item_id, display = self.show_chunks(3, layers)
                self.save_graph(display, name=f"L{number}")
                self.window._set_active_window(item_id, display)
                with patch("PyQt6.QtWidgets.QInputDialog.getText", return_value=(f"{removed}-{removed}", True)):
                    self.window.remove_active_images()
                self.window._set_active_window(item_id, self.window.stack_display_windows[item_id])
                self.window.swap_active_layers_and_chunks()
                if then:
                    self.remove_chunks(item_id, then)
                self.assertFalse(self.window.experiment.get(item_id).is_4d)
                with patch("pyathina.saved_graphs.ask_drawing_choice", return_value="keep"):
                    recreated = self.window.recreate_saved_graph(f"L{number}")
                said = self.window.statusBar().currentMessage()
                gone = removed == "0"
                self.assertEqual("Its layer is no longer in hs" in said, gone, said)
                self.assertEqual(
                    recreated.stack.data[recreated.current_index, 3, 3], 10.0 + (layers - 1 if gone else 0)
                )

    def test_a_graph_finds_its_layer_after_swaps_and_new_scales(self) -> None:
        # Layers and chunks exchanged at any time, before the graph was saved
        # too, and new scales were not followed: another image came back, or
        # "no longer in hs" was said of a layer that was there.
        def swap(item_id):
            self.window._set_active_window(item_id, self.window.stack_display_windows[item_id])
            self.window.swap_active_layers_and_chunks()

        def scale(item_id):
            from pyathina.app_scaling import DatasetScalingDialog
            stack = self.window.experiment.get(item_id).full_stack
            with (
                patch.object(DatasetScalingDialog, "exec", return_value=QDialog.DialogCode.Accepted),
                patch.object(DatasetScalingDialog, "scaling", return_value=(
                    {"x": None, "y": None, "z": (0.0, 10.0 * (stack.n_images - 1)), "t": None},
                    {axis: axis for axis in "xyzt"}, {axis: stack.axis_units(axis) for axis in "xyzt"},
                )),
            ):
                self.window.set_item_scaling(item_id)

        def flip(item_id):
            self.window._set_active_window(item_id, self.window.stack_display_windows[item_id])
            self.window.flip_active_stack()

        def without_first(item_id):
            self.window._set_active_window(item_id, self.window.stack_display_windows[item_id])
            with patch("PyQt6.QtWidgets.QInputDialog.getText", return_value=("0-0", True)):
                self.window.remove_active_images()

        for number, (before, since) in enumerate((
            ((), (scale, flip)), ((swap,), (scale, flip)), ((swap,), (scale, without_first)),
            ((), (without_first, scale, swap)), ((swap, scale), (swap, scale, flip)), ((), (scale, swap, scale, flip)),
        )):
            with self.subTest(before=[one.__name__ for one in before], since=[one.__name__ for one in since]):
                item_id, _display = self.show_chunks(4, 5)
                for step in before:
                    step(item_id)
                display = self.window.stack_display_windows[item_id]
                self.window._set_active_window(item_id, display)
                self.window.set_item_chunk(item_id, 2)
                display.set_frame(1)
                shown = float(display.stack.data[1, 3, 3])
                self.save_graph(display, name=f"T{number}")
                for step in since:
                    step(item_id)
                self.window.set_item_chunk(item_id, 0)
                with patch("pyathina.saved_graphs.ask_drawing_choice", return_value="keep"):
                    recreated = self.window.recreate_saved_graph(f"T{number}")
                self.assertNotIn("no longer", self.window.statusBar().currentMessage())
                self.assertEqual(float(recreated.stack.data[recreated.current_index, 3, 3]), shown)

    def test_a_graph_saved_after_a_swap_that_was_taken_back(self) -> None:
        # No swap in the history any more: layer 0 of chunk 1 was shown, which
        # is layer 1 of chunk 0 again.
        item_id, _display = self.show_chunks(3, 3)
        self.window._set_active_window(item_id)
        self.window.swap_active_layers_and_chunks()
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id, display)
        self.window.set_item_chunk(item_id, 1)
        display.set_frame(0)
        self.assertEqual(self.window.experiment.get(item_id).stack.data[0, 3, 3], 1.0)
        self.save_graph(display, name="Back")
        self.window.restore_experiment_backup(item_id)
        with patch("pyathina.saved_graphs.ask_drawing_choice", return_value="keep"):
            recreated = self.window.recreate_saved_graph("Back")
        self.assertEqual(self.window.experiment.get(item_id).current_chunk, 0)
        self.assertEqual(recreated.stack.data[recreated.current_index, 3, 3], 1.0)

    def test_a_graph_of_a_removed_dataset_says_so(self) -> None:
        item_id, display = self.show_image()
        self.save_graph(display)
        self.window._remove_items_now([self.window.experiment.get(item_id)])
        with patch("pyathina.app_saved_graphs.QMessageBox.information") as told:
            self.assertIsNone(self.window.recreate_saved_graph("Graph"))
        told.assert_called_once()
        self.assertIn("Fe_L3", told.call_args.args[2])

    def test_delete_asks_first(self) -> None:
        _item_id, display = self.show_image()
        self.save_graph(display, "Graph")
        self.save_graph(display, "Graph0")
        action = self.menu_action(self.window.saved_graphs_delete_menu, "Graph…")
        with patch(
            "pyathina.app_saved_graphs.QMessageBox.question",
            return_value=QMessageBox.StandardButton.Cancel,
        ) as asked:
            action.trigger()
        asked.assert_called_once()
        self.assertIn("Graph", asked.call_args.args[2])
        self.assertEqual(
            [r["name"] for r in graph_records(self.window.experiment.metadata)],
            ["Graph", "Graph0"],
        )
        action = self.menu_action(self.window.saved_graphs_delete_menu, "Graph…")
        with patch(
            "pyathina.app_saved_graphs.QMessageBox.question",
            return_value=QMessageBox.StandardButton.Yes,
        ):
            action.trigger()
        self.assertEqual(
            [r["name"] for r in graph_records(self.window.experiment.metadata)],
            ["Graph0"],
        )
        self.assertEqual(self.saved_entries(), ["Graph0  (Fe_L3)", "--", "Delete"])
        # Its name is free again.
        _record, ask = self.save_graph(display, "Graph")
        self.assertEqual(ask.call_args.args[1], ["Graph0"])

    def test_plot_save_graph_saves_the_active_window(self) -> None:
        self.window.subject_menus["Graph"].aboutToShow.emit()
        self.assertFalse(self.window.subject_actions["save_graph"].isEnabled())
        _first_id, _first = self.show_image("first")
        second_id, _second = self.show_image("second")  # active
        self.window.subject_menus["Graph"].aboutToShow.emit()
        action = self.window.subject_actions["save_graph"]
        self.assertTrue(action.isEnabled())
        self.assertEqual(self.window._commands["save_graph"].category, "Plot")
        with patch("pyathina.saved_graphs.ask_graph_name", return_value="Graph"):
            action.trigger()
        (record,) = graph_records(self.window.experiment.metadata)
        self.assertEqual(record["item_id"], second_id)

    def test_saved_graphs_are_kept_with_the_experiment(self) -> None:
        item_id, display = self.show_image()
        self.window._save_drawing_state(item_id, [TEXT, ARROW])
        view = ((8.0, 30.0), (5.0, 22.0))
        self.style(display, layer=3, view=view, preset="viridis",
                   levels=(120.5, 870.25), mode="mean_sigma")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "graphs.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertFalse(self.window._experiment_has_unsaved_changes())
            record, _ask = self.save_graph(display)
            self.assertTrue(self.window._experiment_has_unsaved_changes())
            self.assertTrue(self.window.save_experiment_file(path))
            with patch.object(
                self.window,
                "_confirm_replace_experiment_with_unsaved_changes",
                return_value=True,
            ):
                self.window.create_new_experiment()
                self.assertEqual(self.saved_entries(), ["None (off)"])
                self.assertTrue(self.window.open_experiment_file(path))
        self.assertEqual(
            self.saved_entries(), ["Graph  (Fe_L3)", "--", "Delete"]
        )
        self.assertEqual(graph_records(self.window.experiment.metadata), [record])
        recreated = self.recreate("Graph")
        self.settle(recreated)
        self.assertEqual(recreated.current_index, 3)
        self.assertEqual(tuple(recreated.viewer.hist.getLevels()), (120.5, 870.25))
        self.assertEqual(recreated.viewer.hist.gradient.saveState(),
                         record["display_state"]["gradient"])
        self.assert_view(recreated, view)
        self.assertEqual(
            [item.object_id for item in recreated.viewer.drawing_layer.items()],
            ["t1", "a1"],
        )

    def test_a_place_that_is_gone_from_the_image_shows_all_of_it(self) -> None:
        item_id, display = self.show_image()
        display.viewer.plot.setXRange(20.0, 45.0, padding=0)
        display.viewer.plot.setYRange(10.0, 30.0, padding=0)
        self.app.processEvents()
        self.save_graph(display)
        display.close()
        # Given a scale of 0.1 µm per pixel and then cropped: other axes on
        # another number of pixels, and none of the old place.
        values = np.asarray(self.window.experiment.get(item_id).stack.data)[:, :, 10:]
        cropped = ImageStack(values, name="Fe_L3").with_linear_axis_ranges(x_range=(1.0, 4.9), y_range=(0.0, 3.9))
        self.window.experiment.update_stack(item_id, cropped)
        with patch.object(self.window, "notify") as notify:
            again = self.recreate("Graph")
        self.assertIn("all of it is shown", notify.call_args.args[0])
        # Show Window of a figure's panel made from the graph, too.
        panel = self.window._figure_panel_of_graph("Graph")
        for shown in (again, self.window._figure_show_window(panel)):
            self.settle(shown)
            view = shown.viewer.plot.vb.viewRect().normalized()
            image = shown.viewer._image_rect().normalized()
            self.assertTrue(view.adjusted(-1e-6, -1e-6, 1e-6, 1e-6).contains(image), (view, image))
            self.assertLess(view.width() * view.height(), 9.0 * image.width() * image.height())


if __name__ == "__main__":
    unittest.main()
