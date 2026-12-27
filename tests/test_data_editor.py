from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialog, QMenu, QMessageBox

from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY
from pyathina.models import ImageStack
from tests.main_window_case import MainWindowTestCase


class DataEditorTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True
        data = np.arange(3 * 4 * 5, dtype=np.float64).reshape(3, 4, 5)
        stack = ImageStack(data, name="cube").with_linear_axis_ranges(
            x_range=(10.0, 14.0), y_range=(0.0, 3.0), z_range=(700.0, 710.0)
        )
        self.item_id = self.window.add_stack_to_experiment(stack)

    def open_editor(self, item_id=None):
        item_id = item_id or self.item_id
        self.window.show_data_editor(item_id)
        editor = self.window._data_editors[item_id]
        self.addCleanup(self._close_quietly, editor)
        return editor

    @staticmethod
    def _close_quietly(editor) -> None:
        from PyQt6 import sip

        if not sip.isdeleted(editor) and editor.isVisible():
            with patch("pyathina.data_editor.QMessageBox.question",
                       return_value=QMessageBox.StandardButton.Discard):
                editor.close()

    def item(self):
        return self.window.experiment.get(self.item_id)

    def test_right_click_menu_offers_edit_data(self) -> None:
        workspace = self.window.workspace
        tree = workspace.data_tree
        tree_item = workspace._browser_items[self.item_id]
        tree.setCurrentItem(tree_item)
        shown = []
        with patch.object(QMenu, "exec", lambda menu, *a: shown.append(
            {a.text(): a for a in menu.actions()}
        )):
            workspace._show_data_context_menu(tree.visualItemRect(tree_item).center())
        actions = shown[0]
        self.assertIn("Edit data...", actions)
        self.assertTrue(actions["Edit data..."].isEnabled())
        actions["Edit data..."].trigger()
        self.assertIn(self.item_id, self.window._data_editors)
        self.window._data_editors[self.item_id].close()

    def test_numbers_with_their_thousands_apart(self) -> None:
        editor = self.open_editor()
        index = editor.model.index(1, 2)
        for text, value in (("1.234,5", 1234.5), ("1,234.5", 1234.5), ("9 007 199 254 740 991", 9007199254740991), ("-1,5", -1.5)):
            self.assertTrue(editor.model.setData(index, text), text)
            self.assertEqual(editor.value_at((0, 1, 2)), value)
        self.assertFalse(editor.model.setData(index, "1.234.567"))
        self.assertEqual(editor.value_at((0, 1, 2)), -1.5)

    def test_copy_takes_the_whole_value(self) -> None:
        # Qt copied the seven digits shown: 1234567.875 was 1234568.
        values = np.array([[1234567.875, 700.123456789, 1 / 3], [np.nan, -2e-30, 5.0]])
        for dtype, count in ((np.float64, 6), (np.float32, 6), (np.int32, 1)):
            data = np.nan_to_num(values).astype(dtype) if dtype is np.int32 else values.astype(dtype)
            item_id = self.window.add_stack_to_experiment(ImageStack(data[None], name=np.dtype(dtype).name))
            editor = self.open_editor(item_id)
            for _attempt in range(200):  # the Operations Panel comes to the front as well
                editor.activateWindow()
                editor.table.setFocus()
                self.app.processEvents()
                if editor.isActiveWindow() and editor.table.hasFocus():
                    break
                QTest.qWait(5)
            for row, column in list(np.ndindex(2, 3))[:count]:
                QApplication.clipboard().clear()
                editor.table.setCurrentIndex(editor.model.index(row, column))
                QTest.keyClick(editor.table, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier)
                copied = QApplication.clipboard().text()
                with self.subTest(dtype=dtype, row=row, column=column, copied=copied):
                    np.testing.assert_array_equal(np.array(float(copied)).astype(dtype), data[row, column])
                    if (dtype, row, column) == (np.float32, 0, 2):
                        self.assertEqual(copied, "0.33333334")  # no longer than it needs to be

    def test_table_layers_and_headers(self) -> None:
        editor = self.open_editor()
        model = editor.model
        self.assertEqual((model.rowCount(), model.columnCount()), (4, 5))
        self.assertEqual(model.data(model.index(1, 2)), "7")
        self.assertEqual(
            model.headerData(4, Qt.Orientation.Horizontal), "4 (14)"
        )
        self.assertEqual(editor.spin_layer.text(), "Layer 0/2")
        self.assertFalse(editor.btn_previous.isEnabled())
        editor.btn_next.click()
        self.assertEqual(editor.layer, 1)
        self.assertEqual(model.data(model.index(1, 2)), "27")
        editor.btn_next.click()
        self.assertEqual(editor.spin_layer.text(), "Layer 2/2")
        self.assertFalse(editor.btn_next.isEnabled())
        self.assertIn("z = 710", editor.lbl_info.text())

    def test_apply_writes_values_history_and_refreshes(self) -> None:
        self.window.display_experiment_item(self.item_id)
        display = self.window.stack_display_windows[self.item_id]
        editor = self.open_editor()
        editor.set_layer(1)
        model = editor.model
        self.assertTrue(model.setData(model.index(0, 0), "-3.5"))
        self.assertEqual(self.item().stack.data[1, 0, 0], 20)  # not applied yet
        self.assertIn("1 value(s) changed", editor.lbl_changes.text())
        self.assertTrue(editor.apply())
        self.assertEqual(self.item().stack.data[1, 0, 0], -3.5)
        self.assertEqual(display.stack.data[1, 0, 0], -3.5)
        history = self.item().metadata[IMAGE_OPERATIONS_METADATA_KEY]
        self.assertEqual(history[-1]["operation"], "edit_data")
        self.assertEqual(history[-1]["changed_values"], 1)
        self.assertTrue(self.item().modified_utc)
        # Calibration kept.
        np.testing.assert_allclose(self.item().stack.x_coords, [10, 11, 12, 13, 14])
        self.assertFalse(editor.has_changes())

    def test_revert_and_bad_text(self) -> None:
        editor = self.open_editor()
        model = editor.model
        self.assertFalse(model.setData(model.index(0, 0), "abc"))
        model.setData(model.index(0, 1), "99")
        editor.revert()
        self.assertEqual(model.data(model.index(0, 1)), "1")
        self.assertFalse(editor.btn_apply.isEnabled())

    def test_integer_data_becomes_float_for_fractions(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.full((1, 2, 2), 10, dtype=np.uint16), name="counts")
        )
        editor = self.open_editor(item_id)
        editor.model.setData(editor.model.index(0, 0), "2.5")
        editor.apply()
        stored = self.window.experiment.get(item_id).stack.data
        self.assertEqual(stored[0, 0, 0], 2.5)
        self.assertEqual(stored.dtype, np.float64)

    def test_numbers_too_small_or_too_large_for_the_data(self) -> None:
        # 1e-50 became 0 in float32 data, without a word; a whole number of
        # 400 digits was taken, and Apply then failed with every other edit.
        data = np.ones((1, 2, 2), dtype=np.float32)
        item_id = self.window.add_stack_to_experiment(ImageStack(data, name="small"))
        editor = self.open_editor(item_id)
        model = editor.model
        self.assertFalse(model.setData(model.index(0, 0), "1" + 400 * "0"))
        self.assertTrue(model.setData(model.index(0, 1), "0"))
        self.assertEqual(editor.result_dtype(), np.float32)
        self.assertTrue(model.setData(model.index(1, 0), "1e-50"))
        self.assertTrue(editor.apply())
        stored = self.window.experiment.get(item_id).stack.data
        self.assertEqual(stored.dtype, np.float64)
        np.testing.assert_array_equal(stored[0], [[1.0, 0.0], [1e-50, 1.0]])

    def test_profile_values_can_be_edited(self) -> None:
        profile = xr.DataArray(
            np.array([1.0, 2.0, 3.0]), dims=("energy",),
            coords={"energy": [700.0, 701.0, 702.0]},
        )
        item = self.window.experiment.add_profile(profile, name="spectrum", kind="line profile")
        self.window._refresh_browser()
        editor = self.open_editor(item.item_id)
        self.assertEqual((editor.model.rowCount(), editor.model.columnCount()), (3, 1))
        self.assertEqual(editor.model.headerData(2, Qt.Orientation.Vertical), "2 (702)")
        self.assertTrue(editor.btn_previous.isHidden())
        editor.model.setData(editor.model.index(1, 0), "5")
        editor.apply()
        stored = self.window.experiment.get(item.item_id).profile
        np.testing.assert_array_equal(stored.values, [1.0, 5.0, 3.0])
        np.testing.assert_array_equal(stored.coords["energy"].values, [700.0, 701.0, 702.0])

    def test_changed_elsewhere_asks_before_overwriting(self) -> None:
        editor = self.open_editor()
        editor.model.setData(editor.model.index(0, 0), "123")
        # Another tool replaces the dataset meanwhile.
        self.window.experiment.update_stack(
            self.item_id, self.item().stack.copy(deep=True), update_name=False
        )
        with patch("PyQt6.QtWidgets.QMessageBox.question",
                   return_value=QMessageBox.StandardButton.Cancel):
            self.assertFalse(editor.apply())
        self.assertEqual(self.item().stack.data[0, 0, 0], 0)
        with patch("PyQt6.QtWidgets.QMessageBox.question",
                   return_value=QMessageBox.StandardButton.Yes):
            self.assertTrue(editor.apply())
        self.assertEqual(self.item().stack.data[0, 0, 0], 123)

    def test_closing_with_unapplied_edits_asks(self) -> None:
        editor = self.open_editor()
        editor.model.setData(editor.model.index(0, 0), "7")
        with patch("pyathina.data_editor.QMessageBox.question",
                   return_value=QMessageBox.StandardButton.Cancel):
            editor.close()
        self.assertTrue(editor.isVisible())
        with patch("pyathina.data_editor.QMessageBox.question",
                   return_value=QMessageBox.StandardButton.Discard):
            editor.close()
        QTest.qWait(20)
        self.assertEqual(self.item().stack.data[0, 0, 0], 0)
        self.assertNotIn(self.item_id, self.window._data_editors)

    # ---------------------------------------------------- review fixes (1.0)
    def edit_cell(self, editor, row, column, text=None):
        """Open a cell editor like a double-click, optionally typing."""
        editor.show()
        QTest.qWaitForWindowExposed(editor)
        index = editor.model.index(row, column)
        editor.table.setCurrentIndex(index)
        editor.table.edit(index)
        QTest.qWait(10)
        line_edit = editor.table.indexWidget(index)
        self.assertIsNotNone(line_edit)
        if text is not None:
            line_edit.selectAll()
            QTest.keyClicks(line_edit, text)
        return line_edit

    def test_opening_a_cell_keeps_the_exact_value(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.array([[[123.456789012, 0.1]]]), name="precise")
        )
        counts_id = self.window.add_stack_to_experiment(
            ImageStack(np.array([[[123456789]]], dtype=np.uint32), name="counts")
        )
        editor = self.open_editor(item_id)
        line_edit = self.edit_cell(editor, 0, 0)
        self.assertEqual(line_edit.text(), "123.456789012")
        QTest.keyClick(line_edit, Qt.Key.Key_Return)
        QTest.qWait(10)
        self.assertFalse(editor.has_changes())
        counts = self.open_editor(counts_id)
        self.assertEqual(counts.model.data(counts.model.index(0, 0)), "123456789")
        line_edit = self.edit_cell(counts, 0, 0)
        QTest.keyClick(line_edit, Qt.Key.Key_Return)
        QTest.qWait(10)
        self.assertFalse(counts.has_changes())
        # Typing the original value back removes the edit.
        counts.model.setData(counts.model.index(0, 0), "5")
        self.assertTrue(counts.has_changes())
        counts.model.setData(counts.model.index(0, 0), "123456789")
        self.assertFalse(counts.has_changes())

    def test_value_being_typed_is_applied_by_shortcut_and_button(self) -> None:
        from PyQt6.QtGui import QKeySequence, QShortcut

        editor = self.open_editor()
        shortcuts = {
            shortcut.key().toString(QKeySequence.SequenceFormat.PortableText)
            for shortcut in editor.findChildren(QShortcut)
        }
        self.assertIn("Ctrl+Return", shortcuts)  # ⌘↵ on macOS: calls apply()
        self.edit_cell(editor, 0, 0, "42")
        self.assertTrue(editor.apply())  # what ⌘↵ does while typing
        self.assertEqual(self.item().stack.data[0, 0, 0], 42)
        self.edit_cell(editor, 0, 1, "7.5")
        self.assertTrue(editor.btn_apply.isEnabled())  # while a cell is open
        editor.btn_apply.click()
        self.assertEqual(self.item().stack.data[0, 0, 1], 7.5)
        self.assertFalse(editor.has_changes())

    def test_closing_with_a_value_being_typed_asks(self) -> None:
        editor = self.open_editor()
        self.edit_cell(editor, 0, 0, "9")
        with patch("pyathina.data_editor.QMessageBox.question",
                   return_value=QMessageBox.StandardButton.Save) as question:
            editor.close()
        question.assert_called_once()
        self.assertEqual(self.item().stack.data[0, 0, 0], 9)

    def test_editor_keeps_only_the_changed_cells(self) -> None:
        editor = self.open_editor()
        self.assertTrue(np.shares_memory(editor._source, self.item().stack.data))
        editor.model.setData(editor.model.index(0, 0), "5")
        self.assertEqual(editor._edits, {(0, 0, 0): 5})

    def test_quitting_asks_about_unapplied_edits(self) -> None:
        editor = self.open_editor()
        editor.model.setData(editor.model.index(0, 0), "5")
        self.window._suppress_close_save_prompt = False
        with patch("pyathina.data_editor.QMessageBox.question",
                   return_value=QMessageBox.StandardButton.Cancel):
            self.assertFalse(self.window.close())
        self.assertTrue(editor.isVisible())
        self.window._suppress_close_save_prompt = True

    def test_new_experiment_offers_to_apply_edits_first(self) -> None:
        editor = self.open_editor()
        editor.model.setData(editor.model.index(0, 0), "5")
        order = []
        go_ahead = False
        with patch("pyathina.data_editor.QMessageBox.question",
                   side_effect=lambda *a, **k: order.append("editor")
                   or QMessageBox.StandardButton.Save), \
                patch.object(self.window, "_confirm_unsaved_experiment_changes",
                             side_effect=lambda *a: order.append("experiment") or go_ahead):
            self.window.create_new_experiment()
            self.assertEqual(order, ["editor", "experiment"])
            self.assertEqual(self.item().stack.data[0, 0, 0], 5)  # applied first
            # Cancelled at the second question: the table stays open.
            QTest.qWait(20)
            self.assertIs(self.window._data_editors[self.item_id], editor)
            self.assertTrue(editor.isVisible())
            go_ahead = True
            self.window.create_new_experiment()
        QTest.qWait(20)
        self.assertEqual(self.window._data_editors, {})

    def test_replacing_the_experiment_does_not_ask_again(self) -> None:
        editor = self.open_editor()
        editor.model.setData(editor.model.index(0, 0), "5")
        with patch("pyathina.data_editor.QMessageBox.question") as question:
            self.window._close_data_windows()
        question.assert_not_called()
        self.assertEqual(self.window._data_editors, {})

    def test_removing_the_dataset_closes_its_editor_without_asking(self) -> None:
        editor = self.open_editor()
        editor.model.setData(editor.model.index(0, 0), "5")
        with patch("pyathina.data_editor.QMessageBox.question",
                   side_effect=AssertionError("must not ask")):
            self.window._remove_items_now([self.item()])
        QTest.qWait(20)
        self.assertNotIn(self.item_id, self.window._data_editors)

    def test_shape_change_elsewhere_is_explained(self) -> None:
        from pyathina.image_operations import bin_stack

        editor = self.open_editor()
        editor.model.setData(editor.model.index(0, 0), "5")
        self.window.experiment.update_stack(
            self.item_id,
            bin_stack(self.item().stack, (1, 2, 1), source_name="cube"),
            update_name=False,
        )
        with patch("PyQt6.QtWidgets.QMessageBox.question",
                   return_value=QMessageBox.StandardButton.Yes), \
                patch("PyQt6.QtWidgets.QMessageBox.warning") as warning:
            self.assertFalse(editor.apply())
        warning.assert_called_once()
        self.assertIn("open it again", warning.call_args.args[2])

    # ---------------------------------------------- the dataset as it is now
    def headers(self, editor, orientation=Qt.Orientation.Vertical) -> list[str]:
        model = editor.model
        count = model.rowCount() if orientation == Qt.Orientation.Vertical else model.columnCount()
        return [model.headerData(index, orientation) for index in range(count)]

    def test_headers_follow_new_axis_values(self) -> None:
        profile = xr.DataArray(
            np.array([1.0, 2.0, 3.0]), dims=("energy",), coords={"energy": [700.0, 701.0, 702.0]}
        )
        spectrum = self.window.experiment.add_profile(profile, name="spectrum", kind="Igor wave")
        console = self.window._console_window().console
        editor = self.open_editor(spectrum.item_id)
        console.run_igor_line('SetScale/P x,100,2,"eV",spectrum')
        self.assertEqual(self.headers(editor), ["0 (100)", "1 (102)", "2 (104)"])
        # Edit > Scaling, Angles to k > Change Scaling…, and the energy calibration.
        ranges = {"energy": (10.0, 12.0)}
        with patch("pyathina.app_scaling.DatasetScalingDialog") as dialog:
            dialog.return_value.exec.return_value = QDialog.DialogCode.Accepted
            dialog.return_value.scaling.return_value = (ranges, {"energy": "E"}, {"energy": "eV"})
            self.window.set_item_scaling(spectrum.item_id)
        self.assertEqual(self.headers(editor), ["0 (10)", "1 (11)", "2 (12)"])
        self.window._shift_dataset_energies(spectrum, 5.0, {}, undo=False)
        self.assertEqual(self.headers(editor), ["0 (15)", "1 (16)", "2 (17)"])

        cube = self.open_editor()
        self.assertEqual(self.headers(cube)[1], "1 (1)")
        cube.set_layer(2)
        cube.model.setData(cube.model.index(0, 0), "-9")  # waits for Apply
        console.run_igor_line("SetScale/P y,50,10,cube")
        console.run_igor_line("SetScale/P z,300,1,cube")
        self.assertEqual(self.headers(cube), ["0 (50)", "1 (60)", "2 (70)", "3 (80)"])
        self.assertIn("z = 302", cube.lbl_info.text())
        self.assertEqual(cube.model.data(cube.model.index(0, 0)), "-9")

    def test_values_typed_before_the_axes_changed_are_refused(self) -> None:
        # A value typed, the stack flipped, Apply and Overwrite: the layers
        # stood under each other's energies (2026-12-22).
        data = 1000.0 * np.arange(4)[:, None, None] * np.ones((4, 3, 5))
        array = ImageStack(data, name="flip").data_array.assign_coords(z=[700.0, 701.0, 702.0, 703.0])
        item_id = self.window.add_stack_to_experiment(ImageStack.from_xarray(array, name="flip"))
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)

        def layers() -> dict:
            stack = self.window.experiment.get(item_id).stack
            return {float(z): float(layer[1, 1]) for z, layer in zip(stack.z_coords, stack.data)}

        by_energy = {700.0: 0.0, 701.0: 1000.0, 702.0: 2000.0, 703.0: 3000.0}
        editor = self.open_editor(item_id)
        editor.model.setData(editor.model.index(0, 0), "-5")
        self.window.flip_active_stack()
        self.assertEqual(list(layers()), [703.0, 702.0, 701.0, 700.0])
        with patch("PyQt6.QtWidgets.QMessageBox.question",
                   return_value=QMessageBox.StandardButton.Yes), \
                patch("PyQt6.QtWidgets.QMessageBox.warning") as warning:
            self.assertFalse(editor.apply())
        self.assertIn("The z values of flip changed", warning.call_args.args[2])
        self.assertEqual(layers(), by_energy)
        self.assertTrue(editor.has_changes())  # still there to be copied
        # Flipped back they belong where they were typed: asked, then written.
        self.window.flip_active_stack()
        with patch("PyQt6.QtWidgets.QMessageBox.question",
                   return_value=QMessageBox.StandardButton.Yes) as question:
            self.assertTrue(editor.apply())
        question.assert_called_once()
        self.assertEqual(self.window.experiment.get(item_id).stack.data[0, 0, 0], -5.0)
        self.assertEqual(layers(), by_energy)

    def test_revert_shows_the_dataset_as_it_is_now(self) -> None:
        editor = self.open_editor()
        model = editor.model
        model.setData(model.index(0, 0), "5")
        self.window._console_window().console.run_igor_line("cube = -p")
        editor.btn_revert.click()
        shown = [model.data(model.index(0, column)) for column in range(5)]
        self.assertEqual([float(text) for text in shown], [0, -1, -2, -3, -4])
        # The editor has the present data: Apply has nothing to ask.
        model.setData(model.index(0, 1), "8")
        with patch("PyQt6.QtWidgets.QMessageBox.question", side_effect=AssertionError("must not ask")):
            self.assertTrue(editor.apply())
        self.assertEqual(self.item().stack.data[0, 0].tolist(), [0, 8, -2, -3, -4])

    # ------------------------------------------------------------ 4D data
    def add_4d(self, n_layers: int = 2) -> str:
        # Chunk k holds 100 k, 100 k + 1, …
        data = np.arange(n_layers * 4 * 5, dtype=float).reshape(n_layers, 4, 5)
        data = data + 100.0 * np.arange(3)[:, None, None, None]
        item_id = self.window.add_stack_to_experiment(ImageStack(data, name="run"))
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)
        return item_id

    def first_values(self, item_id: str) -> list:
        return self.window.experiment.get(item_id).full_stack.data[..., 0, 0, 0].tolist()

    def remove_chunks(self, text: str) -> None:
        with patch("PyQt6.QtWidgets.QInputDialog.getText", return_value=(text, True)):
            self.window.remove_active_chunks()

    def assert_apply_refused(self, editor) -> None:
        with patch("PyQt6.QtWidgets.QMessageBox.question",
                   return_value=QMessageBox.StandardButton.Yes), \
                patch("PyQt6.QtWidgets.QMessageBox.warning") as warning:
            self.assertFalse(editor.apply())
        warning.assert_called_once()
        self.assertIn("another chunk", warning.call_args.args[2])
        self.assertTrue(editor.has_changes())  # still there to be copied

    def test_edit_data_opens_the_chunk_shown(self) -> None:
        item_id = self.add_4d()
        editor = self.open_editor(item_id)
        self.assertEqual(editor.model.data(editor.model.index(0, 0)), "0")
        self.window.set_item_chunk(item_id, 2)
        editor = self.open_editor(item_id)  # the table of chunk 0 came back
        self.assertEqual(editor.windowTitle(), "Edit data – run (chunk 2)")
        self.assertEqual(editor.model.data(editor.model.index(0, 0)), "200")
        editor.model.setData(editor.model.index(0, 0), "999")
        self.window.set_item_chunk(item_id, 1)
        # Typed values are asked about; Cancel keeps their table.
        with patch("pyathina.data_editor.QMessageBox.question",
                   return_value=QMessageBox.StandardButton.Cancel) as question:
            self.assertIs(self.open_editor(item_id), editor)
        question.assert_called_once()
        self.assertEqual(self.first_values(item_id), [0, 100, 200])
        with patch("pyathina.data_editor.QMessageBox.question",
                   return_value=QMessageBox.StandardButton.Save):
            newer = self.open_editor(item_id)
        self.assertEqual(self.first_values(item_id), [0, 100, 999])
        self.assertEqual(newer.model.data(newer.model.index(0, 0)), "100")
        # The same chunk: the same table, its title with the chunk.
        self.assertIs(self.open_editor(item_id), newer)
        self.window.rename_experiment_item(item_id, "new")
        self.assertEqual(newer.windowTitle(), "Edit data – new (chunk 1)")

    def test_values_typed_for_a_chunk_never_go_into_another(self) -> None:
        for editor_chunk, removed, left in ((2, "2", [0, 100]), (1, "0", [100, 200])):
            item_id = self.add_4d()
            self.window.set_item_chunk(item_id, editor_chunk)
            editor = self.open_editor(item_id)
            editor.model.setData(editor.model.index(0, 0), "-1")
            self.remove_chunks(removed)
            self.assert_apply_refused(editor)
            self.assertEqual(self.first_values(item_id), left)
            # Back as they were: only asked about, as any change elsewhere.
            self.window.restore_experiment_backup(item_id)
            with patch("PyQt6.QtWidgets.QMessageBox.question",
                       return_value=QMessageBox.StandardButton.Yes):
                self.assertTrue(editor.apply())
            expected = [0, 100, 200]
            expected[editor_chunk] = -1
            self.assertEqual(self.first_values(item_id), expected)

    def test_swapped_chunks_of_the_same_size_refuse_typed_values(self) -> None:
        item_id = self.add_4d(n_layers=3)  # 3 x 3: the shape stays
        editor = self.open_editor(item_id)
        editor.model.setData(editor.model.index(0, 0), "-1")
        self.window.swap_active_layers_and_chunks()
        self.assert_apply_refused(editor)
        self.assertEqual(self.first_values(item_id), [0, 20, 40])

    def test_edits_of_a_stack_that_became_4d_are_refused(self) -> None:
        # One chunk left is a stack; Restore makes it 4D again.
        item_id = self.add_4d()
        self.remove_chunks("0,2")
        self.assertFalse(self.window.experiment.get(item_id).is_4d)
        editor = self.open_editor(item_id)
        editor.model.setData(editor.model.index(0, 0), "-1")
        self.window.restore_experiment_backup(item_id)
        self.assert_apply_refused(editor)
        self.assertEqual(self.first_values(item_id), [0, 100, 200])

    def test_an_unchanged_table_follows_the_chunks_that_are_left(self) -> None:
        item_id = self.add_4d()
        self.window.set_item_chunk(item_id, 1)
        editor = self.open_editor(item_id)
        self.remove_chunks("0")
        # Chunk 1 is the former chunk 2 now, and shown as such.
        self.assertEqual(editor.model.data(editor.model.index(0, 0)), "200")
        editor.model.setData(editor.model.index(0, 0), "-1")
        self.assertTrue(editor.apply())
        self.assertEqual(self.first_values(item_id), [100, -1])


if __name__ == "__main__":
    unittest.main()
