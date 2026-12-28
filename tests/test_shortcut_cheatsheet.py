from __future__ import annotations

import ast
import os
import re
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

from PyQt6.QtCore import QEvent, Qt
from PyQt6.QtGui import QKeyEvent
from PyQt6.QtWidgets import QApplication

import pyathina
from pyathina.shortcut_cheatsheet import (
    CheatsheetEntry,
    ShortcutCheatsheet,
    native_shortcut_text,
)
from tests.qt_cleanup import dispose


def _entry(sequence: str, description: str) -> CheatsheetEntry:
    return CheatsheetEntry(
        "Test",
        native_shortcut_text(sequence),
        description,
        sequence=sequence,
    )


class CheatsheetFilterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.panel = ShortcutCheatsheet()
        self.addCleanup(dispose, self.panel)
        self.panel.set_entries(
            [
                _entry("D", "Auto drift correction"),
                _entry("Shift+D", "Manual drift correction"),
                _entry("Ctrl+Shift+N", "New data folder"),
                _entry("Ctrl+N", "New experiment"),
                _entry("Ctrl+R", "Rename selected item"),
                _entry("Return", "Display selected datasets"),
                CheatsheetEntry("Mouse", "Scroll", "Step through layers"),
            ]
        )

    def _shown(self, text: str) -> list[str]:
        self.panel.filter_edit.setText(text)
        return self.panel.visible_descriptions()

    def test_typed_key_combinations(self) -> None:
        self.assertEqual(self._shown("shift+d"), ["Manual drift correction"])
        self.assertEqual(self._shown("Shift D"), ["Manual drift correction"])
        self.assertEqual(self._shown("cmd+n"), ["New experiment"])
        self.assertEqual(self._shown("ctrl n"), ["New experiment"])
        self.assertEqual(self._shown("cmd+shift+n"), ["New data folder"])
        self.assertEqual(self._shown("⇧⌘N"), ["New data folder"])
        self.assertEqual(self._shown("enter"), ["Display selected datasets"])

    def test_modifier_only_query_lists_shortcuts_using_it(self) -> None:
        self.assertEqual(
            sorted(self._shown("shift")),
            ["Manual drift correction", "New data folder"],
        )

    def test_words_and_single_letters_still_search_text(self) -> None:
        self.assertEqual(
            sorted(self._shown("drift")),
            ["Auto drift correction", "Manual drift correction"],
        )
        self.assertIn("Step through layers", self._shown("scroll"))

    def test_single_characters_search_by_key(self) -> None:
        # Lowercase: every shortcut on that key.
        self.assertEqual(
            sorted(self._shown("d")),
            ["Auto drift correction", "Manual drift correction"],
        )
        # Typed with Shift (capital): the shifted shortcuts.
        self.assertEqual(self._shown("D"), ["Manual drift correction"])
        self.assertEqual(self._shown("r"), ["Rename selected item"])

    def test_pressing_a_cmd_combination_searches_for_it(self) -> None:
        for kind in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress):
            event = QKeyEvent(
                kind,
                Qt.Key.Key_R,
                Qt.KeyboardModifier.ControlModifier,
                "r",
            )
            self.panel.eventFilter(self.panel.filter_edit, event)
        self.assertEqual(
            self.panel.filter_edit.text(),
            native_shortcut_text("Ctrl+R"),
        )
        self.assertEqual(
            self.panel.visible_descriptions(),
            ["Rename selected item"],
        )
        # Paste keeps its normal meaning in the filter box.
        paste = QKeyEvent(
            QEvent.Type.KeyPress,
            Qt.Key.Key_V,
            Qt.KeyboardModifier.ControlModifier,
            "v",
        )
        self.assertFalse(self.panel.eventFilter(self.panel.filter_edit, paste))


class CheatsheetRecordTests(CheatsheetFilterTests):
    def _press(self, key, modifiers, text=""):
        for kind in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress):
            self.panel.eventFilter(
                self.panel.filter_edit,
                QKeyEvent(kind, key, modifiers, text),
            )

    def test_press_keys_records_shift_and_plain_keys(self) -> None:
        self.panel.btn_record.setChecked(True)
        self._press(Qt.Key.Key_D, Qt.KeyboardModifier.ShiftModifier, "D")
        self.assertFalse(self.panel.btn_record.isChecked())
        self.assertEqual(
            self.panel.visible_descriptions(),
            ["Manual drift correction"],
        )

        self.panel.btn_record.setChecked(True)
        self._press(Qt.Key.Key_D, Qt.KeyboardModifier.NoModifier, "d")
        self.assertEqual(
            self.panel.visible_descriptions(),
            ["Auto drift correction"],
        )

    def test_escape_leaves_record_mode_without_closing(self) -> None:
        self.panel.show()
        self.panel.btn_record.setChecked(True)
        self._press(Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
        self.assertFalse(self.panel.btn_record.isChecked())
        self.assertTrue(self.panel.isVisible())
        self.panel.close()

    def test_without_record_mode_shift_letters_are_typed(self) -> None:
        event = QKeyEvent(
            QEvent.Type.KeyPress,
            Qt.Key.Key_D,
            Qt.KeyboardModifier.ShiftModifier,
            "D",
        )
        self.assertFalse(self.panel.eventFilter(self.panel.filter_edit, event))


class KeysInTextsTests(unittest.TestCase):
    def test_no_text_names_the_keys_of_the_mac_alone(self) -> None:
        """"⌘Z takes it back" says nothing to a person on Windows: a text gets its
        keys from native_shortcut_text(), which writes Ctrl+Z there."""
        both = {  # they read such signs, or give the keys of both keyboards
            "shortcut_cheatsheet.py", "overlay_window.py", "macro_windows.py", "example_experiment.py",
        }
        package = Path(pyathina.__file__).parent
        found = []
        for path in sorted(package.rglob("*.py")):
            if path.name in both:
                continue
            tree = ast.parse(path.read_text("utf-8"))
            comments = {id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Expr)}
            found += [
                f"{path.name}:{node.lineno} {node.value.strip()[:60]}" for node in ast.walk(tree)
                if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in comments
                and re.search("[⌘⇧⌥⌃⌫↩↵]", node.value)
            ]
        self.assertEqual(found, [])


if __name__ == "__main__":
    unittest.main()
