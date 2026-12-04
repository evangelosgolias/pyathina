from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6 import sip
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialog, QMessageBox

from pyathina.app import MainWindow
from pyathina.models import ImageStack
from pyathina.workspace import CleanupExperimentDialog
from tests.qt_cleanup import dispose

MB = 1_000_000


class CleanupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.window = MainWindow()
        self.window._suppress_close_save_prompt = True
        self.addCleanup(dispose, self.window)
        # float64: 2 x 500 x 500 x 8 B = 4 MB (+ an equal separate original).
        self.shown = self.add("shown big", (2, 500, 500))
        self.hidden = self.add("hidden big", (2, 500, 500))
        self.small = self.add("small", (1, 10, 10))
        self.window.display_experiment_item(self.shown)
        QTest.qWait(30)

    def add(self, name, shape) -> str:
        return self.window.add_stack_to_experiment(ImageStack(np.zeros(shape), name=name))

    def names(self) -> list[str]:
        return [item.name for item in self.window.experiment.items()]

    def run_cleanup(self, *, threshold=1.0, untick=(), force=False, confirm=True):
        seen = {}

        def fake_exec(dialog):
            seen["dialog"] = dialog
            seen["listed"] = [
                dialog.tree.topLevelItem(i).text(0)
                for i in range(dialog.tree.topLevelItemCount())
            ]
            seen["displayed"] = [
                dialog.tree.topLevelItem(i).text(4)
                for i in range(dialog.tree.topLevelItemCount())
            ]
            for i in range(dialog.tree.topLevelItemCount()):
                row = dialog.tree.topLevelItem(i)
                if row.text(0) in untick:
                    row.setCheckState(0, Qt.CheckState.Unchecked)
            dialog.chk_force.setChecked(force)
            return QDialog.DialogCode.Accepted

        answer = QMessageBox.StandardButton.Yes if confirm else QMessageBox.StandardButton.Cancel
        with patch("pyathina.app.QInputDialog.getDouble", return_value=(threshold, True)), \
                patch.object(CleanupExperimentDialog, "exec", fake_exec), \
                patch("pyathina.app.QMessageBox.question", return_value=answer) as question:
            self.window.cleanup_experiment()
        seen["question"] = question
        return seen

    def test_menu_entry_exists(self) -> None:
        texts = [action.text() for action in self.window.operations_menu.actions()]
        self.assertIn("Cleanup experiment...", texts)

    def test_sizes_count_a_separate_original(self) -> None:
        self.assertEqual(self.window.experiment.item_nbytes(self.hidden), 2 * 4 * MB)

    def test_lists_only_large_datasets_all_ticked(self) -> None:
        seen = self.run_cleanup(threshold=5.0, confirm=False)
        self.assertEqual(sorted(seen["listed"]), ["hidden big", "shown big"])
        dialog = seen["dialog"]
        self.assertEqual(len(dialog.checked_ids()), 2)
        displayed = dict(zip(seen["listed"], seen["displayed"]))
        self.assertEqual(displayed["shown big"], "yes")
        self.assertEqual(displayed["hidden big"], "")
        self.assertIn("small", self.names())  # cancelled: nothing deleted
        self.assertEqual(len(self.names()), 3)

    def test_displayed_datasets_are_kept_without_force(self) -> None:
        self.run_cleanup(threshold=5.0)
        self.assertEqual(sorted(self.names()), ["shown big", "small"])
        self.assertTrue(self.window._stack_displays_for_item(self.shown))

    def test_force_closes_the_windows_and_deletes(self) -> None:
        self.run_cleanup(threshold=5.0, force=True)
        QTest.qWait(30)
        self.assertEqual(self.names(), ["small"])
        self.assertEqual(self.window._stack_displays_for_item(self.shown), [])

    def test_unticked_datasets_are_skipped(self) -> None:
        self.run_cleanup(threshold=5.0, untick=("hidden big",), force=True)
        self.assertEqual(sorted(self.names()), ["hidden big", "small"])

    def test_nothing_above_the_threshold(self) -> None:
        with patch("pyathina.app.QInputDialog.getDouble", return_value=(1000.0, True)), \
                patch("pyathina.app.QMessageBox.information") as info, \
                patch.object(CleanupExperimentDialog, "exec") as exec_dialog:
            self.window.cleanup_experiment()
        info.assert_called_once()
        exec_dialog.assert_not_called()

    def test_proceed_needs_at_least_one_tick(self) -> None:
        dialog = CleanupExperimentDialog(
            [{"item_id": "a", "name": "a", "path": "root/a", "size_mb": 5.0,
              "shape": "1×2×2", "displayed": False}],
            1.0,
        )
        self.addCleanup(dispose, dialog)
        self.assertTrue(dialog.btn_proceed.isEnabled())
        dialog.btn_untick_all.click()
        self.assertFalse(dialog.btn_proceed.isEnabled())
        dialog.btn_tick_all.click()
        self.assertEqual(dialog.checked_ids(), ["a"])

    def test_open_tool_windows_count_as_displayed(self) -> None:
        self.window.show_data_editor(self.hidden)
        editor = self.window._data_editors[self.hidden]
        self.addCleanup(lambda: editor.close() if not sip.isdeleted(editor) else None)
        seen = self.run_cleanup(threshold=5.0)
        displayed = dict(zip(seen["listed"], seen["displayed"]))
        self.assertEqual(displayed["hidden big"], "yes")
        self.assertEqual(sorted(self.names()), ["hidden big", "shown big", "small"])

    def test_drift_correction_target_is_reported_separately(self) -> None:
        self.window._alignment_running = True
        self.window._alignment_target_id = self.hidden
        self.addCleanup(setattr, self.window, "_alignment_running", False)
        with patch.object(self.window, "notify") as notify:
            self.run_cleanup(threshold=5.0, force=True)
        message = notify.call_args.args[0]
        self.assertIn("hidden big: drift correction is using it", message)
        self.assertNotIn("displayed", message)
        self.assertEqual(sorted(self.names()), ["hidden big", "small"])


if __name__ == "__main__":
    unittest.main()
