from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyAthina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMenu, QMessageBox

from pyAthina.app import MainWindow
from pyAthina.image_operations import IMAGE_OPERATIONS_METADATA_KEY
from pyAthina.models import ImageStack


class DataEditorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.window = MainWindow()
        self.window._suppress_close_save_prompt = True
        self.addCleanup(self.window.close)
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
            with patch("pyAthina.data_editor.QMessageBox.question",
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
        with patch("pyAthina.app.QMessageBox.question",
                   return_value=QMessageBox.StandardButton.Cancel):
            self.assertFalse(editor.apply())
        self.assertEqual(self.item().stack.data[0, 0, 0], 0)
        with patch("pyAthina.app.QMessageBox.question",
                   return_value=QMessageBox.StandardButton.Yes):
            self.assertTrue(editor.apply())
        self.assertEqual(self.item().stack.data[0, 0, 0], 123)

    def test_closing_with_unapplied_edits_asks(self) -> None:
        editor = self.open_editor()
        editor.model.setData(editor.model.index(0, 0), "7")
        with patch("pyAthina.data_editor.QMessageBox.question",
                   return_value=QMessageBox.StandardButton.Cancel):
            editor.close()
        self.assertTrue(editor.isVisible())
        with patch("pyAthina.data_editor.QMessageBox.question",
                   return_value=QMessageBox.StandardButton.Discard):
            editor.close()
        QTest.qWait(20)
        self.assertEqual(self.item().stack.data[0, 0, 0], 0)
        self.assertNotIn(self.item_id, self.window._data_editors)


if __name__ == "__main__":
    unittest.main()
