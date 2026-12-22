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
from PyQt6.QtWidgets import QDialog, QLabel, QMessageBox

from pyathina.experiment import Experiment, dataset_nbytes
from pyathina.models import ImageStack
from pyathina.workspace import CleanupExperimentDialog
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose

MB = 1_000_000


class CleanupTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True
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
        with patch("PyQt6.QtWidgets.QInputDialog.getDouble", return_value=(threshold, True)), \
                patch.object(CleanupExperimentDialog, "exec", fake_exec), \
                patch("PyQt6.QtWidgets.QMessageBox.question", return_value=answer) as question:
            self.window.cleanup_experiment()
        seen["question"] = question
        return seen

    def test_menu_entry_exists(self) -> None:
        texts = [action.text() for action in self.window.file_menu.actions()]
        self.assertIn("Clean Up Experiment…", texts)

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

    def test_a_backup_goes_with_its_dataset(self) -> None:
        # A backup below the limit stayed, and could restore nothing
        # (2026-12-13).
        for shared, size in ((True, "8.0 MB"), (False, "12.0 MB")):
            self.window.backup_experiment_item(self.hidden)
            item = self.window.experiment.get(self.hidden)
            if not shared:  # as after opening the experiment again
                item.original_stack = item.original_stack.copy(deep=True)
            with patch.object(self.window, "notify") as notify:
                seen = self.run_cleanup(threshold=5.0, untick=("shown big",))
            self.assertNotIn("hidden big_undo", seen["listed"])
            self.assertIn(
                f"delete 1 dataset(s), with 1 backup(s) ({size})",
                seen["question"].call_args.args[2],
            )
            self.assertEqual(
                notify.call_args.args[0],
                f"Cleanup: deleted 1 dataset(s) with 1 backup(s), {size}.",
            )
            self.assertEqual(sorted(self.names()), ["shown big", "small"])
            self.hidden = self.add("hidden big", (2, 500, 500))

    def test_values_shared_with_a_backup_are_counted_once(self) -> None:
        # The backup (4 MB) is the dataset's original too: 8 MB in all, and
        # listed beside its dataset it made 12.
        self.window.backup_experiment_item(self.hidden)
        backup = self.window.experiment.backup_for(self.hidden)
        hidden = self.window.experiment.get(self.hidden)
        experiment = self.window.experiment
        self.assertEqual(experiment.nbytes_freed([hidden, backup]), 8 * MB)
        self.assertEqual(experiment.nbytes_freed([hidden]), 4 * MB)  # the backup keeps the rest
        self.assertEqual(experiment.nbytes_freed([backup]), 0)
        with patch.object(self.window, "notify") as notify:
            seen = self.run_cleanup(threshold=1.0, untick=("shown big",))
        self.assertEqual(sorted(seen["listed"]), ["hidden big", "hidden big_undo", "shown big"])
        labels = " ".join(label.text() for label in seen["dialog"].findChildren(QLabel))
        self.assertIn("(16.0 MB in all)", labels)
        self.assertIn("delete 2 dataset(s) (8.0 MB)", seen["question"].call_args.args[2])
        self.assertEqual(notify.call_args.args[0], "Cleanup: deleted 2 dataset(s), 8.0 MB.")

    def test_data_read_on_demand_are_counted_once(self) -> None:
        from pyathina import ondemand

        chunk = np.zeros((2, 100, 100), dtype=np.float32)  # 80 kB
        values = ondemand.fill_temporary((3, *chunk.shape), lambda _index: chunk)
        experiment = Experiment()
        item = experiment.add_stack(ImageStack(values, name="series"))
        self.assertTrue(ondemand.is_on_demand(item.full_stack.data))
        self.assertEqual(dataset_nbytes(item), 240_000)
        backup = experiment.create_backup(item.item_id)
        self.assertEqual(experiment.nbytes_freed([item, backup]), 240_000)
        # Another chunk shown: a view of the same values.
        item.chunk_index = 1
        self.assertEqual(experiment.nbytes_freed([item, backup]), 240_000)
        # Processed in memory: the file's values once, the new ones too.
        experiment.update_stack(item.item_id, ImageStack(np.ones(values.shape, np.float32), name="n"), whole=True)
        self.assertEqual(experiment.nbytes_freed([item, backup]), 480_000)

    def test_a_dataset_is_kept_while_its_backup_is_displayed(self) -> None:
        self.window.backup_experiment_item(self.hidden)
        backup = self.window.experiment.backup_for(self.hidden)
        self.window.display_experiment_item(backup.item_id)
        seen = self.run_cleanup(threshold=5.0)
        self.assertEqual(seen["displayed"], ["yes", "yes"])
        self.assertNotIn("backup", seen["question"].call_args.args[2])
        self.assertIn("hidden big", self.names())
        self.assertIn("hidden big_undo", self.names())
        self.run_cleanup(threshold=5.0, force=True)
        self.assertEqual(self.names(), ["small"])
        self.assertEqual(self.window._stack_displays_for_item(backup.item_id), [])

    def test_nothing_above_the_threshold(self) -> None:
        with patch("PyQt6.QtWidgets.QInputDialog.getDouble", return_value=(1000.0, True)), \
                patch("PyQt6.QtWidgets.QMessageBox.information") as info, \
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
