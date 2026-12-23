"""What the manual promises of the console, tried out: Undo() after
session.apply, Esc after Tab, and the text above the console (December 2026)."""

from __future__ import annotations

import os
import re
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtGui import QFontMetrics
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from pyathina import console_hints
from pyathina.experiment import Experiment
from pyathina.hint_label import _lines
from pyathina.models import ImageStack
from pyathina.scripting import PyAthinaSession
from pyathina.scripting_ui import PythonConsoleWindow
from pyathina.tab_circle import CommandLine
from pyathina.wave_console import WaveConsole, WavesByName
from tests.qt_cleanup import dispose
from tests.test_ipython_console import NEEDS, _Console


def experiment() -> Experiment:
    made = Experiment()
    made.add_stack(ImageStack(np.ones((3, 8, 10)), name="w1"), name="w1")
    return made


def names(made: Experiment) -> list[str]:
    return [item.name for item in made.items()]


class UndoTests(unittest.TestCase):
    """What the guide offers, session.apply and session.add, was no step: Undo()
    took back the command before it, and a wave was lost."""

    def setUp(self) -> None:
        self.console = WaveConsole(PyAthinaSession(experiment()))
        self.made = self.console.experiment

    def run_lines(self, *lines: str) -> str:
        said = StringIO()
        with redirect_stdout(said):
            for line in lines:
                self.console.push(line)
        return said.getvalue()

    def test_what_the_session_made_is_the_last_step(self) -> None:
        for line in ('_ = session.apply("bin", "root/w1", name="b", z=1, y=2, x=2)', '_ = session.add(w1 * 2, name="b")',
                     '_ = session.add(np.arange(4.0), name="b")'):
            with self.subTest(line):
                self.run_lines("before = w1 + 1", line)
                self.assertEqual(names(self.made), ["w1", "before", "b"])
                self.run_lines("Undo()")
                self.assertEqual(names(self.made), ["w1", "before"])
                self.run_lines("Undo()")
                self.assertEqual(names(self.made), ["w1"])

    def test_with_other_changes_of_the_same_line(self) -> None:
        self.run_lines('_ = session.add(w1 * 2, name="b"); w1[0] = 9; b *= 3; Rename(b, "c"); Make("m", 3)')
        self.assertEqual(names(self.made), ["w1", "c", "m"])
        self.run_lines("Undo()")
        self.assertEqual(names(self.made), ["w1"])
        self.assertEqual(float(self.made.items()[0].stack.data.max()), 1.0)
        self.run_lines('_ = session.add(w1 * 2, name="b"); Undo()')  # of the same line
        self.assertEqual(names(self.made), ["w1"])

    def test_undo_of_undo_leaves_what_came_back(self) -> None:
        self.run_lines('_ = session.add(w1 * 2, name="b")', "KillWaves(b)", "Undo()")
        self.assertEqual(names(self.made), ["w1", "b"])
        self.run_lines("Undo()")
        self.assertEqual(names(self.made), ["w1"])
        self.assertIn("Nothing to undo", self.run_lines("Undo()"))
        self.assertEqual(self.console.session.made, {})  # nothing is kept between commands

    def test_in_a_notebook(self) -> None:
        cells = WavesByName(self.console)
        run = self.console.locals
        cells.end_cell()  # as a cell begins
        run["Make"]("m", 3)
        cells.end_cell()
        self.console.session.add(np.ones(4), name="b")
        cells.end_cell()
        with redirect_stdout(StringIO()):
            run["Undo"]()
        self.assertEqual(names(self.made), ["w1", "m"])


class CommandLineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        waves = ["w1", "w2", "Smooth"]
        self.line = CommandLine(lambda before: (len(before) - len(word := re.search(r"\w*$", before)[0]), [n for n in waves if n.startswith(word)]))
        self.addCleanup(dispose, self.line)
        self.line.resize(400, 24)
        self.line.show()

    def press(self, key) -> str:
        QTest.keyClick(self.line, key)
        return self.line.text()

    def test_esc_gives_back_what_was_typed_also_of_one_suggestion(self) -> None:
        self.line.setText("y = Smo")
        self.assertEqual(self.press(Qt.Key.Key_Tab), "y = Smooth")
        self.assertEqual(self.press(Qt.Key.Key_Escape), "y = Smo")
        self.assertEqual(self.press(Qt.Key.Key_Escape), "y = Smo")
        self.press(Qt.Key.Key_Tab)
        QTest.keyClicks(self.line, "(")
        self.assertEqual(self.press(Qt.Key.Key_Escape), "y = Smooth(")  # typed on since

    def test_esc_changes_nothing_elsewhere_in_the_line(self) -> None:
        """``Print mean(w``, Tab, a click behind "Pri" and Esc made ``Priw mean(w1``."""
        self.line.setText("Print mean(w")
        self.assertEqual(self.press(Qt.Key.Key_Tab), "Print mean(w1")
        QTest.mouseClick(self.line, Qt.MouseButton.LeftButton, pos=QPoint(24, 12))
        self.assertLess(self.line.cursorPosition(), 8)
        self.assertEqual(self.press(Qt.Key.Key_Escape), "Print mean(w1")
        self.line.setText("Print mean(w")
        self.press(Qt.Key.Key_Tab)
        self.line.setText("another command")  # ↑
        self.assertEqual(self.press(Qt.Key.Key_Escape), "another command")


class TextAboveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        patcher = patch("pyathina.scripting_ui.ipython_available", return_value=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.window = PythonConsoleWindow(PyAthinaSession(experiment()))
        self.addCleanup(dispose, self.window)
        self.addCleanup(self.window.show_guide, False)
        self.window.set_mode("python")
        self.window.show()

    def hint(self, typed: str) -> tuple[str, str]:
        return console_hints.python(self.window.console, typed)

    def test_all_of_it_is_there_beside_the_open_guide(self) -> None:
        self.window.show_guide(True)
        self.window.splitter.setSizes([300, 600])
        intro = self.window.intro
        for _ in range(100):
            QTest.qWait(10)
            if intro.width() < 400 and intro.height() >= intro.heightForWidth(intro.width()):
                break
        self.assertLess(intro.width(), 400)
        self.assertNotIn("…", intro.text())
        self.assertIn("command.", intro.text())

    def test_no_word_is_cut(self) -> None:
        font = self.window.intro.font()
        text = "one, two, three_hundred_and_five, four, five, six_thousand_and_twelve, seven"
        for width in range(60, QFontMetrics(font).horizontalAdvance(text), 7):
            last = _lines(text, font, width, 1)[-1]
            kept = last.removesuffix("…").rstrip()
            if " " in kept:
                self.assertTrue(text[len(kept) :][:1] in {"", " "}, last)

    def test_commands_that_need_ipython_say_so(self) -> None:
        for typed in ("!ls", "files = !ls", "%timeit w1.mean()"):
            with self.subTest(typed):
                self.assertIn("need IPython", self.hint(typed)[1])
        self.assertIsNone(self.hint("a = 5 % 3"))

    def test_keywords_are_written_as_they_are_typed(self) -> None:
        igor = lambda typed: console_hints.igor(self.window.console, typed)[1]
        self.assertTrue(igor("ImageTransform ").startswith("getPlane, getBeam"))
        self.assertTrue(igor("MatrixFilter ").startswith("n×n avg"))
        self.assertTrue(igor("Make ").startswith("New waves"))


@NEEDS
class InIPythonTests(_Console):
    def test_esc_after_the_only_suggestion_leaves_the_cell(self) -> None:
        """It was empty."""
        cell = "total = 0\nfor k in range(3):\n    total += w1[k].mean()\nsmoothed = Smoo"
        self.pane.input_buffer = cell
        QTest.keyClick(self.pane._control, Qt.Key.Key_Tab)
        self.assertEqual(self.pane.input_buffer, cell + "th")
        QTest.keyClick(self.pane._control, Qt.Key.Key_Escape)
        self.assertEqual(self.pane.input_buffer, cell)

    def test_the_keys_of_the_manual(self) -> None:
        """Enter runs a line, Ctrl+Enter goes on in the same cell, Shift+Enter runs it."""
        keys = Qt.KeyboardModifier
        control = keys.MetaModifier if sys.platform == "darwin" else keys.ControlModifier  # (the key Control)
        text, names = self.pane._control, self.window.console.locals
        for last in (keys.NoModifier, keys.ShiftModifier):
            with self.subTest(last):
                QTest.keyClicks(text, "one = 1")
                QTest.keyClick(text, Qt.Key.Key_Return, control)
                QTest.keyClicks(text, "two = one + 1")
                self.assertEqual(self.pane.input_buffer, "one = 1\ntwo = one + 1")
                self.assertNotIn("two", names)
                if last == keys.ShiftModifier:
                    QTest.keyClick(text, Qt.Key.Key_Up)  # wherever the cursor is
                QTest.keyClick(text, Qt.Key.Key_Return, last)
                self.until(lambda: dict.get(names, "two") == 2 and not self.pane._executing and self.text().rstrip().endswith("]:"))
                dict.pop(names, "two")

    def test_every_percent_command_says_what_it_does(self) -> None:
        """Of %history, %time and 14 others there was only ":"."""
        magics = self.pane.shell.magics_manager.magics
        for marks, kind in (("%", "line"), ("%%", "cell")):
            for name in magics[kind]:
                found = console_hints.python(self.window.console, f"{marks}{name} ", magic=self.pane.shell._magic_text)
                if found is not None:
                    with self.subTest(marks + name):
                        self.assertTrue(found[0].startswith(marks + name))
                        self.assertRegex(found[1], r"\w+ \w+")
        takes, does = self.pane.shell.hint("%run ")
        self.assertIn("filename", takes)
        self.assertIn("named file", does)
        self.assertEqual(self.pane.shell.hint("%%bash")[1], "Run the cell with bash.")


if __name__ == "__main__":
    unittest.main()
