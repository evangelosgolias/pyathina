"""The Data Browser of an empty experiment: a hint under the top folder with
buttons for Open Experiment..., Import... and Open Recent; the File menu's
keys (⌘N, ⌘O, ⌘S) and Import's (⇧⌘I), which no command may take."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtGui import QKeySequence
from PyQt6.QtWidgets import QApplication, QMessageBox

from pyathina.app import IMPORT_SHORTCUT, MainWindow
from pyathina.models import ImageStack
from pyathina.shortcut_cheatsheet import general_entries
from pyathina.ui_features import ShortcutEditorDialog, UserCommand


class EmptyBrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.window = MainWindow()
        self.window._suppress_close_save_prompt = True
        self.window.resize(580, 560)
        self.window.show()
        self.app.processEvents()
        self.tree = self.window.workspace.data_tree
        self.hint = self.tree.empty_hint

    def tearDown(self) -> None:
        self.window.close()
        self.window.deleteLater()
        self.app.processEvents()

    def test_an_empty_experiment_shows_the_hint_under_the_top_folder(self) -> None:
        self.assertFalse(self.hint.isHidden())
        root = self.tree.visualItemRect(self.tree.topLevelItem(0))
        geometry = self.hint.geometry()
        self.assertGreater(geometry.top(), root.bottom())  # under the root row
        self.assertLessEqual(geometry.right(), self.tree.viewport().width())
        self.assertLessEqual(geometry.bottom(), self.tree.viewport().height())
        # Drags go to the Data Browser, which imports dropped files.
        self.assertFalse(self.hint.acceptDrops())
        # It follows the Data Browser's size and never widens it.
        width = self.window.width()
        self.window.resize(300, 560)
        self.app.processEvents()
        self.assertLessEqual(self.hint.geometry().right(), self.tree.viewport().width())
        self.window.resize(width, 560)

    def test_the_first_dataset_or_folder_ends_the_hint(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((1, 8, 8), dtype=np.float32), name="first")
        )
        self.assertTrue(self.hint.isHidden())
        self.window._remove_items_now([self.window.experiment.get(item_id)])
        self.window._refresh_browser()
        self.assertFalse(self.hint.isHidden())  # empty again
        self.window.experiment.create_folder("scans")
        self.window._refresh_browser()
        self.assertTrue(self.hint.isHidden())

    def test_the_buttons_do_what_the_menus_do(self) -> None:
        with patch.object(MainWindow, "open_experiment_dialog") as open_dialog:
            window = MainWindow()  # connections made with the patched method
            window._suppress_close_save_prompt = True
            self.addCleanup(window.deleteLater)
            self.addCleanup(window.close)
            window.workspace.data_tree.empty_hint.btn_open.click()
        open_dialog.assert_called_once()
        self.hint.btn_import.click()
        self.assertTrue(self.window.workspace.import_window.isVisible())
        self.window.workspace.import_window.close()
        # Recent: the File menu's Open Recent entries.
        self.window._recent_experiment_paths = []
        self.hint.recent_menu.aboutToShow.emit()
        texts = [action.text() for action in self.hint.recent_menu.actions()]
        self.assertEqual(texts, ["No recent experiments"])
        self.window._recent_experiment_paths = [__file__]
        self.hint.recent_menu.aboutToShow.emit()
        texts = [action.text() for action in self.hint.recent_menu.actions() if action.text()]
        self.assertTrue(texts[0].startswith("1. test_empty_browser.py"))
        self.assertEqual(texts[-1], "Clear Recent Experiments")


class FileKeyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_the_file_menu_and_import_take_their_keys(self) -> None:
        window = MainWindow()
        window._suppress_close_save_prompt = True
        self.addCleanup(window.deleteLater)
        self.addCleanup(window.close)
        self.assertEqual(
            window.action_new_experiment.shortcut(), QKeySequence(QKeySequence.StandardKey.New)
        )
        self.assertEqual(
            window.action_open_experiment.shortcut(), QKeySequence(QKeySequence.StandardKey.Open)
        )
        self.assertEqual(
            window.action_save_experiment.shortcut(), QKeySequence(QKeySequence.StandardKey.Save)
        )
        self.assertEqual(window.action_show_import.shortcut(), QKeySequence(IMPORT_SHORTCUT))
        # No command has one of these keys by default.
        defaults = set(window._command_default_shortcuts().values())
        for key in ("Ctrl+N", "Ctrl+O", "Ctrl+S", IMPORT_SHORTCUT):
            self.assertNotIn(key, defaults)
        listed = {entry.sequence for entry in general_entries()}
        self.assertTrue({"Ctrl+N", "Ctrl+O", "Ctrl+S", IMPORT_SHORTCUT} <= listed)

    def test_a_command_may_not_take_a_key_the_menus_hold(self) -> None:
        command = UserCommand("zoom", "Zoom in", lambda: None, "View")
        dialog = ShortcutEditorDialog(
            [command], {}, {}, reserved={"Ctrl+S": "Save the experiment"}
        )
        self.addCleanup(dialog.deleteLater)
        dialog._editors["zoom"].setKeySequence(QKeySequence("Ctrl+S"))
        with patch.object(QMessageBox, "warning") as warning:
            dialog._accept_if_valid()
        warning.assert_called_once()
        self.assertIn("Save the experiment", warning.call_args.args[2])
        self.assertNotEqual(dialog.result(), dialog.DialogCode.Accepted)
        dialog._editors["zoom"].setKeySequence(QKeySequence("Ctrl+Shift+Z"))
        with patch.object(QMessageBox, "warning") as warning:
            dialog._accept_if_valid()  # not reserved here
        warning.assert_not_called()
        self.assertEqual(dialog.result(), dialog.DialogCode.Accepted)


if __name__ == "__main__":
    unittest.main()
