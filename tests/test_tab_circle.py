"""Tab on the console's command line goes through the suggestions in a circle,
and the text above it helps with the command being typed."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from pyathina import console_hints, console_suggestions
from pyathina.experiment import Experiment
from pyathina.models import ImageStack
from pyathina.scripting import PyAthinaSession
from pyathina.scripting_ui import PythonConsoleWindow
from pyathina.wave_console import WaveConsole
from tests.qt_cleanup import dispose

NAMES = ("w1", "xmcd_fe", "xmcd_co", "source [bin]")


def _session() -> PyAthinaSession:
    experiment = Experiment()
    for name in NAMES:
        experiment.add_stack(ImageStack(np.zeros((3, 20, 30), np.uint8), name=name), name=name)
    experiment.create_folder("raw data")
    return PyAthinaSession(experiment)


class CommandLineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        patcher = patch("pyathina.scripting_ui.ipython_available", return_value=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.window = PythonConsoleWindow(_session())
        self.addCleanup(dispose, self.window)
        self.window.show()

    def press(self, typed: str, *keys: str) -> list[str]:
        """What stands on the line after each key."""
        line = self.window.input
        line.clear()
        QTest.keyClicks(line, typed)
        said = []
        for key in keys:
            QTest.keyClick(line, getattr(Qt.Key, f"Key_{key}"))
            said.append(line.text())
        return said

    def test_it_goes_round(self) -> None:
        for mode in ("python", "igor"):
            with self.subTest(mode):
                self.window.set_mode(mode)
                # First as far as all agree, then one after the other, and again.
                self.assertEqual(
                    self.press("xm", "Tab", "Tab", "Tab", "Tab", "Backtab", "Escape"),
                    ["xmcd_", "xmcd_fe", "xmcd_co", "xmcd_fe", "xmcd_co", "xm"],
                )
                self.assertEqual(self.press("a = xmcd_f", "Tab", "Tab"), ["a = xmcd_fe"] * 2)
                self.assertEqual(self.press("zzz", "Tab"), ["zzz"])

    def test_another_key_goes_on_from_the_suggestion(self) -> None:
        self.assertEqual(self.press("xmcd_", "Tab", "Space", "Tab")[:2], ["xmcd_fe", "xmcd_fe "])
        self.assertFalse(self.window.input.tab._list.isVisible())
        self.assertEqual(self.press("xmcd_", "Tab", "Shift", "Tab")[-1], "xmcd_co")  # (Shift alone is none)

    def test_in_the_middle_of_a_line(self) -> None:
        line = self.window.input
        line.setText("y = xmcd_ + 1")
        line.setCursorPosition(9)
        QTest.keyClick(line, Qt.Key.Key_Tab)
        self.assertEqual((line.text(), line.cursorPosition()), ("y = xmcd_fe + 1", 11))

    def test_python(self) -> None:
        self.window.set_mode("python")
        self.assertEqual(self.press("w1.me", "Tab", "Tab", "Tab"), ["w1.mean", "w1.median", "w1.mean"])
        self.assertEqual(self.press("np.lins", "Tab"), ["np.linspace"])
        self.assertEqual(self.press("W('so", "Tab"), ["W('source [bin]"])
        self.assertEqual(self.press('cd("ra', "Tab"), ['cd("raw data/'])
        self.assertEqual(self.press("w1[0].me", "Tab"), ["w1[0].me"])  # not known: nothing else either

    def test_a_name_with_an_apostrophe_in_igor(self) -> None:
        # It was put in quotes that ended at its apostrophe.
        console = self.window.console
        self.window.set_mode("igor")
        console.push('Make/O/N=3 $"it\'s 5\\" wide" = 7')
        line = "Print mean(it"
        start, names = console_suggestions.igor(console, line)
        self.assertEqual(names[0], '$"it\'s 5\\" wide"')
        line = line[:start] + names[0] + ")"
        stream = StringIO()
        with redirect_stdout(stream):
            console.push(line)
        self.assertEqual(stream.getvalue().strip(), "7")
        self.assertIn("WaveMax", console_suggestions.igor(console, line + " + WaveM")[1])  # and it opens no quoted name
        # Within quotes, or in a path, it cannot be written.
        self.assertEqual(console_suggestions.igor(console, "Print mean('it")[1], [])
        self.assertEqual(console_suggestions.igor(console, "Print mean(root:it")[1], [])

    def test_igor(self) -> None:
        self.window.set_mode("igor")
        self.assertEqual(self.press("dupl", "Tab"), ["Duplicate"])  # in any case
        self.assertEqual(self.press("Make/O a; dupl", "Tab"), ["Make/O a; Duplicate"])
        self.assertEqual(self.press("Print wavem", "Tab", "Tab"), ["Print WaveMax", "Print WaveMin"])
        self.assertEqual(self.press("'sou", "Tab"), ["'source [bin]'"])  # a liberal name
        self.assertEqual(self.press("Print sou", "Tab"), ["Print 'source [bin]'"])
        self.assertEqual(self.press("cd r", "Tab"), ["cd 'raw data':"])
        self.assertEqual(self.press("root:xmcd_f", "Tab"), ["root:xmcd_fe"])
        for nothing in ('Print "xm', "Make/"):
            self.assertEqual(self.press(nothing, "Tab"), [nothing])

    def test_no_data_are_copied(self) -> None:
        console = self.window.console
        with patch.object(type(console), "_wave_for", side_effect=AssertionError("copied")):
            self.assertIn("mean", console_suggestions.python(console, "w1.")[1])
            self.assertEqual(console_hints.python(console, "w1")[0], "w1  3 × 20 × 30  uint8")

    def test_files_on_windows(self) -> None:
        """A \\ stands between folders, and a path with a space goes in quotes:
        Tab found no file at all there."""
        with tempfile.TemporaryDirectory() as folder, patch.object(console_suggestions, "WINDOWS", True):
            for name in ("my data", "My.txt", ".hidden"):
                (Path(folder) / name).mkdir()
            (Path(folder) / "my data" / "a b.txt").write_text("", encoding="utf-8")
            here = f"{folder}{os.sep}"
            start, names = console_suggestions.shell(f"!dir {here}my")
            self.assertEqual((start, sorted(names)), (5, sorted([f'"{here}my data{os.sep}', f"{here}My.txt{os.sep}"])))
            inside = f'"{here}my data{os.sep}'
            self.assertEqual(console_suggestions.shell(f"!dir {inside}a"), (5, [f'{inside}a b.txt"']))
            line = f'!copy {inside}a b.txt" {here}m'
            self.assertEqual(console_suggestions.shell(line)[0], len(line) - len(f"{here}m"))
            self.assertEqual(len(console_suggestions.shell(line)[1]), 2)

    @unittest.skipIf(sys.platform == "win32", "the way of a Unix shell")
    def test_files_after_an_exclamation_mark(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            for name in ("my data", "my.txt", ".hidden"):
                (Path(folder) / name).mkdir()
            start, names = console_suggestions.shell(f"!ls {folder}/my")
            self.assertEqual((start, names), (4, [f"{folder}/my\\ data/", f"{folder}/my.txt/"]))
        self.assertIsNone(console_suggestions.shell("a != b"))

    # -------------------------------------------------------- the help above
    def shown(self, typed: str) -> tuple[str, str] | None:
        self.window.input.setText(typed)
        self.window._show_hint()
        return self.window.intro.hint

    def test_the_text_above_helps_with_the_command(self) -> None:
        window = self.window
        window.resize(700, 500)
        QTest.qWait(20)
        for mode, typed, takes in (
            ("python", "y = Smooth(w1[0], (3", "Smooth(w, size=3"),
            ("python", "np.percentile(w1, ", "np.percentile(a, q, axis=None"),
            ("python", "len(w1) + np.sin(", "np.sin(x"),
            ("igor", "Make/O/N=", "Make [/O"),
            ("igor", "a = 1; Print mean(w1", "mean(waveName"),
            ("igor", "Print WaveMax", "WaveMax("),
            ("igor", "ImageStats/BEAM", "ImageStats [/P"),  # a flag, not the function beam
            ("igor", "y = w1", "w1  3 × 20 × 30"),
        ):
            with self.subTest(typed):
                window.set_mode(mode)
                window.input.clear()
                window._show_hint()
                general, height = window.intro.text(), window.intro.height()
                self.assertIsNone(window.intro.hint)
                hint = self.shown(typed)
                self.assertTrue(hint[0].startswith(takes), hint)
                self.assertTrue(hint[1])
                QTest.qWait(5)
                self.assertEqual(window.intro.height(), height)  # nothing moves
                window.input.clear()
                window._show_hint()
                self.assertEqual(window.intro.text(), general)
        for nothing in ("", "x = ", "(cp - ", "# np.sin(", "'np.sin(", "unknown("):
            window.set_mode("python")
            with self.subTest(nothing):
                self.assertIsNone(self.shown(nothing))

    def test_it_never_widens_the_window(self) -> None:
        self.window.resize(520, 400)
        QTest.qWait(20)
        width, least = self.window.width(), self.window.minimumSizeHint().width()
        self.shown("np.percentile(w1, ")
        QTest.qWait(20)
        self.assertEqual((self.window.width(), self.window.minimumSizeHint().width()), (width, least))

    def test_properties_are_not_asked(self) -> None:
        console = WaveConsole(_session())
        console.push("class Asked:\n    @property\n    def now(self): raise SystemExit('asked')\n")
        console.push("")
        console.push("thing = Asked()")
        self.assertIsNone(console_hints.python(console, "thing.now"))
        self.assertIsNone(console_hints.python(console, "thing.now.more("))


if __name__ == "__main__":
    unittest.main()
