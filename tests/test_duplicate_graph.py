"""Graph > Duplicate Graph (⇧D): the front graph again, with a copy of its
dataset as Data Browser > Duplicate makes it; and D, the drift panel for the
automatic and the manual way."""

from __future__ import annotations

import copy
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
from PyQt6.QtCore import QRect, QRectF, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QLineEdit, QMainWindow, QMessageBox

from pyathina.models import ImageStack
from pyathina.window_placement import place_over
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose
from tests.settled import settle

SHIFT, NO_KEYS = Qt.KeyboardModifier.ShiftModifier, Qt.KeyboardModifier.NoModifier
DRAWING = [
    {"id": "t1", "kind": "text", "points": [[5.0, 6.0]], "text": "domain A"},
    {"id": "a1", "kind": "line", "points": [[2.0, 3.0], [9.0, 8.0]], "style": {"arrow_end": True, "line_color": "#ffd60a"}},
]
RED = {"color": "#c00000", "width": 2.0, "line_style": "dash", "symbol": "o", "symbol_size": 5.0}
BLUE = {"color": "#0000c0", "width": 6.0, "fill_enabled": True, "fill_color": "#00c0c0"}


def contents(item) -> tuple:
    """All of a dataset: its values bit by bit, axes, attributes, name and place."""
    data = item.full_stack.data_array if item.full_stack is not None else item.profile
    axes = {name: (axis.values.tobytes(), copy.deepcopy(axis.attrs)) for name, axis in data.coords.items()}
    return (
        np.asarray(data.values).tobytes(), data.dims, str(data.dtype), axes, copy.deepcopy(data.attrs),
        item.name, item.kind, item.parent_id, item.current_chunk, item.last_modified_utc,
    )


def look_of(window, state) -> dict:
    """A window's state without its place."""
    return {key: value for key, value in state(window).items() if key != "geometry"}


class DuplicateCase(MainWindowTestCase):
    maxDiff = None

    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True
        for name in ("information", "warning", "critical"):
            asked = patch.object(QMessageBox, name)
            asked.start().side_effect = AssertionError(name)
            self.addCleanup(asked.stop)
        self.app.processEvents()  # the Operations panel opens at the start, in front

    def show_image(self, name: str = "Fe_L3", shape=(6, 40, 50)):
        values = (np.random.default_rng(3).random(shape) * 1000).astype(np.float32)
        item = self.window.experiment.get(self.window.add_stack_to_experiment(ImageStack(values, name=name)))
        display = self.window.display_experiment_item(item.item_id)
        self.app.processEvents()
        return item, display

    def show_profile(self, *names: str):
        """A graph of saved spectra; the first is its own."""
        energy = np.linspace(700.0, 730.0, 61)
        items = [
            self.window.experiment.add_profile(xr.DataArray(
                np.exp(-((energy - 707 - number) ** 2)) + 0.1 * number, dims=("energy",), name=name,
                coords={"energy": ("energy", energy, {"units": "eV", "long_name": "Photon energy"})}, attrs={"units": "counts"},
            ), name=name, kind="profile")
            for number, name in enumerate(names)
        ]
        graph = self.window.display_saved_profile(items[0])
        self.window._add_dropped_profiles(graph, [item.item_id for item in items[1:]])
        self.app.processEvents()
        return items, graph

    def press(self, window, modifiers=SHIFT) -> None:
        """⇧D, or D, with ``window`` in front."""
        window.show()
        window.activateWindow()
        self.assertTrue(self._wait_until(lambda: self.app.activeWindow() is window))
        QTest.keyClick(window, Qt.Key.Key_D, modifiers)

    def duplicate(self, window, count: int = 1):
        """⇧D; the new window and the new datasets."""
        before = {item.item_id for item in self.window.experiment.items()}
        self.press(window)
        settle(20)
        new = [item for item in self.window.experiment.items() if item.item_id not in before]
        self.assertEqual(len(new), count)
        return self.app.activeWindow(), new


class ImageTests(DuplicateCase):
    def test_the_copy_looks_like_its_source_and_the_source_is_as_it_was(self) -> None:
        window = self.window
        folder = window.experiment.create_folder("beamtime")
        item, display = self.show_image()
        window.experiment.move_item(item.item_id, folder.folder_id)
        window._save_drawing_state(item.item_id, DRAWING)
        display.resize(560, 470)
        display.set_frame(3)
        display.viewer.hist.gradient.loadPreset("viridis")
        display.btn_hist.setChecked(True)
        display.chk_lock_levels.setChecked(True)
        display.viewer.plot.setXRange(8.0, 30.0, padding=0)
        display.viewer.plot.setYRange(5.0, 22.0, padding=0)
        display.viewer.look.set("left", "title", "Height")
        display.set_own_title("Fe at 708 eV")
        self.assertTrue(self._wait_until(lambda: not display._contrast_update_timer.isActive()))
        display.viewer.hist.setLevels(120.5, 870.25)
        settle(20)
        before, look = contents(item), look_of(display, window._image_window_state)
        window._mark_experiment_clean()

        copied, [new] = self.duplicate(display)

        self.assertIs(copied, window.stack_display_windows[new.item_id])
        self.assertIs(window._active_stack_display_window, copied)
        self.assertEqual((new.name, new.parent_id, new.kind), ("Fe_L3_0", folder.folder_id, "copy"))
        self.assertEqual(look_of(copied, window._image_window_state), look)
        self.assertEqual((copied.current_index, tuple(copied.viewer.hist.getLevels())), (3, (120.5, 870.25)))
        self.assertEqual(copied.drawing_records(), display.drawing_records())
        self.assertEqual([record["id"] for record in copied.viewer.drawing_layer.records()], ["t1", "a1"])
        self.assertTrue(window._experiment_has_unsaved_changes())
        # A little beside it, of the same size.
        self.assertEqual(copied.size(), display.size())
        self.assertNotEqual(copied.pos(), display.pos())
        self.assertLess((copied.pos() - display.pos()).manhattanLength(), 100)
        # The two are apart: what is done to the copy stays there.
        window._save_drawing_state(new.item_id, [])
        copied.set_frame(1)
        new.stack.data[...] = 0
        self.assertEqual(contents(item), before)
        self.assertEqual(look_of(display, window._image_window_state), look)
        self.assertEqual(len(display.viewer.drawing_layer.records()), 2)

    def test_the_dataset_is_what_duplicate_of_the_data_browser_makes(self) -> None:
        item, display = self.show_image()
        self.window.workspace.select_datasets([item.item_id])
        self.window.workspace.duplicate_selected()
        by_browser = self.window.experiment.items()[-1]
        _copied, [by_key] = self.duplicate(display)
        self.assertEqual((by_browser.name, by_key.name), ("Fe_L3_0", "Fe_L3_1"))
        skip = 5  # from the name on they may differ
        self.assertEqual(contents(by_key)[:skip], contents(by_browser)[:skip])
        self.assertEqual((by_key.kind, by_key.parent_id), (by_browser.kind, by_browser.parent_id))
        self.assertEqual(self.window.workspace.selected_item_id(), by_key.item_id)

    def test_a_window_that_draws_apart_and_a_copy_of_a_copy(self) -> None:
        item, display = self.show_image()
        self.window._save_drawing_state(item.item_id, DRAWING[:1])
        second = self.window.display_experiment_item(item.item_id)
        second.use_own_drawing(DRAWING[1:])
        copied, [new] = self.duplicate(second)
        self.assertEqual([record["id"] for record in copied.drawing_records()], ["a1"])
        self.assertFalse(copied.shows_image_drawing)
        again, [newer] = self.duplicate(copied)
        self.assertEqual(newer.name, "Fe_L3_0_0")
        self.assertEqual([record["id"] for record in again.drawing_records()], ["a1"])
        self.assertEqual([record["id"] for record in display.drawing_records()], ["t1"])

    def test_the_layer_and_the_chunk_of_4d_data(self) -> None:
        item, display = self.show_image(shape=(4, 5, 12, 14))
        self.window.set_item_chunk(item.item_id, 2)
        display.set_frame(3)
        before = contents(item)
        copied, [new] = self.duplicate(display)
        self.assertEqual((new.full_stack.n_chunks, new.current_chunk, copied.current_index), (4, 2, 3))
        np.testing.assert_array_equal(copied.stack.data[3], item.full_stack.data[2, 3])
        self.window.set_item_chunk(new.item_id, 0)
        self.assertEqual(contents(item), before)
        self.assertEqual(display.stack.chunk_info.index, 2)

    def test_the_arrows_are_those_of_the_copy(self) -> None:
        item, display = self.show_image("angle", (1, 32, 40))
        item.stack.data_array.attrs["units"] = "deg"
        self.window.processing.btn_arrow_map.click()
        self.window._arrow_map_dialog_for(display).close()
        self.assertEqual(display.arrow_map_settings["angle_item_id"], item.item_id)
        copied, [new] = self.duplicate(display)
        self.assertEqual(copied.arrow_map_settings, {**display.arrow_map_settings, "angle_item_id": new.item_id})
        self.assertEqual(copied.arrow_count, display.arrow_count)
        self.assertGreater(copied.arrow_count, 0)

    def test_saved_and_opened_again(self) -> None:
        window = self.window
        item, display = self.show_image()
        window._save_drawing_state(item.item_id, DRAWING)
        display.set_frame(4)
        copied, [new] = self.duplicate(display)
        copied.set_frame(2)
        wanted = {
            one.name: (shown.current_index, shown.drawing_records())
            for one, shown in ((item, display), (new, copied))
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "twice.h5"
            self.assertTrue(window.save_experiment_file(path))
            self.assertTrue(window.open_experiment_file(path, confirm_unsaved=False))
        settle(50)
        self.assertEqual({
            window.experiment.get(item_id).name: (shown.current_index, shown.drawing_records())
            for item_id, shown in window.stack_display_windows.items()
        }, wanted)

    def test_with_the_data_browser_or_a_panel_in_front_it_is_the_last_graph(self) -> None:
        item, display = self.show_image()
        self.window.show()
        for front in (self.window, self.window.processing_window):
            front.show()
            front.activateWindow()
            self.app.processEvents()
            self.window._refresh_subject_menus()
            self.assertTrue(self.window.subject_actions["duplicate_graph"].isEnabled())
            self.assertIs(self.window._graph_to_duplicate(), display)


class SourceInFrontTests(DuplicateCase):
    """⇧D leaves the copy selected in the Data Browser. The entries of the
    menus are for the graph in front all the same."""

    def in_front(self, window) -> None:
        window.show()
        window.activateWindow()
        self.assertTrue(self._wait_until(lambda: self.app.activeWindow() is window))

    def entry(self, key: str) -> list:
        """Choose an entry of the menu bar; the new datasets."""
        before = {item.item_id for item in self.window.experiment.items()}
        self.window._refresh_subject_menus()
        action = self.window.subject_actions[key]
        self.assertTrue(action.isEnabled(), key)
        action.trigger()
        settle(20)
        return [item for item in self.window.experiment.items() if item.item_id not in before]

    def halves(self):
        """A stack with an XMC(L)D of (120 - 80) / (120 + 80), and its copy with the opposite one."""
        values = np.repeat(np.float32([120, 80]), 2)[:, None, None] * np.ones((1, 20, 30), np.float32)
        source = self.window.experiment.get(self.window.add_stack_to_experiment(ImageStack(values, name="Fe")))
        display = self.window.display_experiment_item(source.item_id)
        shown, [copied] = self.duplicate(display)
        self.entry("processing.btn_flip_stack")
        self.assertEqual(copied.stack.data[:, 0, 0].tolist(), [80, 80, 120, 120])
        self.window.workspace.select_datasets([copied.item_id])
        return source, display, copied, shown

    def test_xmcd_within_a_stack(self) -> None:
        source, display, copied, shown = self.halves()
        whole = patch("pyathina.app_xmcd.random_sample_xmcd_indices", lambda _count, _size: ([0, 1], [2, 3], 1))
        size = patch("pyathina.app_xmcd.QInputDialog.getInt", lambda *_args: (2, True))
        with whole, size:
            for item, graph, value in ((source, display, 0.2), (copied, shown, -0.2)):
                other = copied if item is source else source
                for button, layer in (("split_stack_xmcd", 0), ("random_sample_xmcd", 0), ("xmcd_combinations", 1)):
                    with self.subTest(button, item=item.name):
                        self.window.workspace.select_datasets([other.item_id])
                        self.in_front(graph)
                        [made] = self.entry(f"processing.btn_{button}")
                        self.assertAlmostEqual(float(made.stack.data[layer, 0, 0]), value, places=6)
            # The selection counts when the Data Browser is in front.
            self.window.workspace.select_datasets([copied.item_id])
            self.in_front(self.window)
            self.window.calculate_split_stack_xmcd()
            self.assertAlmostEqual(float(self.window.experiment.items()[-1].stack.data[0, 0, 0]), -0.2, places=6)

    def test_scaling_and_the_fft_filter(self) -> None:
        source, display, copied, _shown = self.halves()
        with patch("pyathina.app_scaling.run_dialog", return_value=False) as asked:
            [spectrum], graph = self.show_profile("Fe_XAS")
            self.window.workspace.select_datasets([copied.item_id])
            for front, its_dataset in ((display, source), (graph, spectrum), (self.window, spectrum)):
                with self.subTest(front=front.windowTitle()):
                    # The entry takes none by itself; those of the graph in
                    # front, the last one before the Data Browser, are one click away.
                    self.in_front(front)
                    self.entry("processing.waves_buttons.scaling")
                    dialog = asked.call_args.args[0]
                    self.assertEqual(dialog.waves.items(), [])
                    dialog.chk_graph.setChecked(True)
                    self.assertEqual(dialog.waves.list.count(), 1)
                    self.assertEqual(dialog.waves.list.item(0).text(), its_dataset.name)
        for selected in ([copied.item_id], []):
            with self.subTest(selected=len(selected)):
                self.window.workspace.select_datasets(selected)
                self.in_front(display)
                self.entry("fft_filter")
                tool = self.window.fft_filter_windows[-1]
                self.assertEqual(tool.windowTitle(), f"FFT filtering - {source.name}")
                tool.close()


class ProfileGraphTests(DuplicateCase):
    def test_every_curve_is_copied_with_its_look(self) -> None:
        window = self.window
        items, graph = self.show_profile("C+", "C-", "sum")
        plus, minus, _sum = items
        window._add_dropped_profiles(graph, [minus.item_id], repeats=True)  # once more
        graph.resize(700, 480)
        graph.set_profile_curve_style_state("main", RED)
        graph.set_profile_curve_style_state("dropped:0", BLUE)
        graph._set_dropped_profile_visible(1, False)
        look = graph.graph_look
        look.names |= {"main": "C_{+}", minus.item_id: "C_{-}", f"{minus.item_id}:2": "once more"}
        look.set("bottom", "title", "h\\nu (eV)")
        look.drawing.add_record({"kind": "text", "text": "Fe L_{3}", "points": [[707.0, 0.9]], "pin": "image"})
        look.set_legend(True)
        graph.plot_widget.getPlotItem().ctrl.logYCheck.setChecked(True)
        graph.plot_widget.setXRange(703.0, 715.0, padding=0)
        settle(50)
        before, state = [contents(item) for item in items], window._figure_whole_look(graph)

        copied, new = self.duplicate(graph, 3)

        self.assertIsNot(copied, graph)
        self.assertEqual([item.name for item in new], ["C+_0", "C-_0", "sum_0"])
        self.assertEqual(copied.item_id, new[0].item_id)
        self.assertEqual([entry["item_id"] for entry in copied._dropped_profiles], [new[1].item_id, new[2].item_id, new[1].item_id])
        ids = {old.item_id: now.item_id for old, now in zip(items, new)}
        settle(50)
        now = window._figure_whole_look(copied)
        for one in state["curves"]:
            one["item_id"] = ids[one["item_id"]]
        names = state["graph_look"]["names"]
        state["graph_look"]["names"] = {":".join(ids.get(part, part) for part in key.split(":")): name for key, name in names.items()}
        self.assertEqual(now, state)
        self.assertEqual(len(names), 3)
        self.assertEqual(copied._profile_legend_visible, graph._profile_legend_visible)
        self.assertEqual([contents(item) for item in items], before)
        self.assertEqual(copied.size(), graph.size())
        self.assertNotEqual(copied.pos(), graph.pos())
        # What is done to a copy does not reach the graph it was made from.
        copied.set_profile_curve_style_state("main", BLUE)
        self.assertEqual(graph.profile_curve_style_state("main")["color"], "#c00000")
        self.assertEqual(plus.profile.values.tobytes(), before[0][0])

    def test_one_curve_and_a_title_of_its_own(self) -> None:
        items, graph = self.show_profile("C+")
        graph.set_own_title("the white line")
        copied, [new] = self.duplicate(graph)
        self.assertEqual((new.name, copied.own_title), ("C+_0", "the white line"))
        self.assertEqual(copied.plot_widget.viewRange(), graph.plot_widget.viewRange())
        self.assertFalse(copied._profile_legend_visible)

    def test_saved_and_opened_again(self) -> None:
        window = self.window
        _items, graph = self.show_profile("C+", "C-")
        graph.set_profile_curve_style_state("dropped:0", BLUE)
        self.duplicate(graph, 2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "spectra.h5"
            self.assertTrue(window.save_experiment_file(path))
            self.assertTrue(window.open_experiment_file(path, confirm_unsaved=False))
        settle(50)
        shown = {
            window.experiment.get(graph.item_id).name: [
                (entry["name"], graph.profile_curve_style_state("dropped:0")["color"]) for entry in graph._dropped_profiles
            ]
            for _key, graph in window._all_saved_profile_entries()
        }
        self.assertEqual(shown, {"C+": [("C-", "#0000c0")], "C+_0": [("C-_0", "#0000c0")]})


class NoDatasetTests(DuplicateCase):
    """Windows without a dataset: the entry is grey, and the key says what to do."""

    def refused(self, front, words: str) -> None:
        before = len(self.window.experiment.items())
        with patch.object(self.window, "notify") as said:
            self.press(front)
        said.assert_called_once()
        self.assertIn(words, said.call_args.args[0])
        self.window._refresh_subject_menus()
        self.assertFalse(self.window.subject_actions["duplicate_graph"].isEnabled())
        self.assertEqual(len(self.window.experiment.items()), before)

    def test_a_live_profile_until_it_is_saved(self) -> None:
        _item, display = self.show_image()
        display.viewer.set_rectangle_roi(QRectF(4, 4, 9, 7))
        self.window.plot_z_profile()
        self.refused(self.window.z_profile_window, "save the profile first")
        display.viewer.show_line_profile_roi()
        display.viewer.set_line_profile_defined()
        self.window.plot_line_slice()
        self.refused(self.window.line_slice_window, "save the profile first")

    def test_the_entry_of_the_mac_menu_bar_says_it_too(self) -> None:
        # There the key goes to the entry, which may still be on from the image
        # that was in front when the menus were last refreshed.
        _item, display = self.show_image()
        display.viewer.set_rectangle_roi(QRectF(4, 4, 9, 7))
        self.window.plot_z_profile()
        self.window.z_profile_window.activateWindow()
        self.assertTrue(self._wait_until(lambda: self.app.activeWindow() is self.window.z_profile_window))
        with patch.object(self.window, "notify") as said:
            self.window.run_menu_command("duplicate_graph")
        self.assertIn("save the profile first", said.call_args.args[0])
        self.assertEqual(len(self.window.experiment.items()), 1)

    def test_a_backup(self) -> None:
        item, display = self.show_image()
        backup = self.window._create_backup(item.item_id)
        self.refused(self.window.display_experiment_item(backup.item_id), "backup")
        self.press(display)
        self.assertEqual(self.window.experiment.items()[-1].name, "Fe_L3_0")

    def test_a_figure_and_no_window_at_all(self) -> None:
        self.refused(self.window, "an image or the graph of a saved profile")
        self.show_image()
        self.refused(self.window.new_figure(), "an image or the graph of a saved profile")


class KeyTests(DuplicateCase):
    def test_shift_d_in_a_text_field_is_a_letter(self) -> None:
        _item, display = self.show_image()
        field = QLineEdit(display)
        field.show()
        display.activateWindow()
        field.setFocus()
        self.app.processEvents()
        self.assertIs(QApplication.focusWidget(), field)
        QTest.keyClicks(field, "D")
        self.assertEqual((field.text(), len(self.window.experiment.items())), ("D", 1))

    def test_d_is_the_panel_for_both_ways_and_loses_nothing(self) -> None:
        window, processing = self.window, self.window.processing
        item, display = self.show_image()
        window._show_processing_window("drift")  # a tab of the Operations panel
        window.set_manual_drift_enabled(True)
        display.viewer.set_crosshair_position(7.0, 8.0)
        window.set_manual_drift_anchor()
        state = repr(window._manual_drift_state(item.item_id))
        for _time in range(2):  # out of the Operations panel, and open already
            self.press(display, modifiers=NO_KEYS)
            settle(20)
            self.assertTrue(window.individual_processing_windows["drift"].isVisible())
            self.assertTrue(processing.btn_manual_drift.isChecked())
            self.assertEqual(repr(window._manual_drift_state(item.item_id)), state)
            self.assertTrue(display.viewer.crosshair_target.isVisible())
            self.assertEqual(display.viewer.get_crosshair_position(), (7.0, 8.0))
        # And it switches none on.
        window.set_manual_drift_enabled(False)
        self.press(display, modifiers=NO_KEYS)
        self.assertFalse(processing.btn_manual_drift.isChecked())

    def test_the_commands_and_their_keys(self) -> None:
        shortcuts = self.window._effective_command_shortcuts()
        self.assertEqual((shortcuts["auto_drift"], shortcuts["duplicate_graph"]), ("D", "Shift+D"))
        self.assertNotIn("manual_drift", shortcuts)
        # A key the user gave another command stays theirs.
        self.window._command_shortcuts = {"manual_drift": "Shift+D"}
        shortcuts = self.window._effective_command_shortcuts()
        self.assertEqual(shortcuts["manual_drift"], "Shift+D")
        self.assertNotIn("duplicate_graph", shortcuts)


class PlaceTests(MainWindowTestCase):
    def test_beside_its_source_and_on_the_screen(self) -> None:
        available = QApplication.primaryScreen().availableGeometry()
        corners = (available.topLeft(), available.bottomRight() - available.topLeft())
        windows = [QMainWindow() for _number in range(4)]
        for window in windows:
            self.addCleanup(dispose, window)
            window.resize(240, 200)
        for corner in corners:
            source, *copies = windows
            source.move(corner.x() - 260 if corner is corners[1] else corner.x() + 20, max(corner.y() - 260, 20))
            source.show()
            places = [source.frameGeometry()]
            for window in copies:
                place_over(window, source)
                window.show()
                self.app.processEvents()
                places.append(window.frameGeometry())
            self.assertEqual(len({(place.x(), place.y()) for place in places}), 4)
            self.assertTrue(all(available.contains(QRect(place)) for place in places), places)
            for window in windows:
                window.hide()


if __name__ == "__main__":
    unittest.main()
