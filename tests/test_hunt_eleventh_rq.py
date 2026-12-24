"""IPython in the console, what a review found: Ctrl+S, where the keys go, what
waits for ever, the list of suggestions, and what a closed console keeps."""

from __future__ import annotations

import gc
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PyQt6.QtCore import QPoint, Qt, QTimer
from PyQt6.QtGui import QAction
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMessageBox

from pyathina import console_hints
from pyathina.models import ImageStack
from tests.main_window_case import MainWindowTestCase
from tests.test_ipython_console import NEEDS, _Console

# A cell that lets the windows go on, as plt.pause does.
WAITS = (
    "from PyQt6.QtCore import QEventLoop as _Loop, QTimer as _Timer\n"
    "w1[0] = 5\n_loop = _Loop(); _Timer.singleShot(400, _loop.quit); _loop.exec()\nafter = w1 * 3"
)


@NEEDS
class PaneTests(_Console):
    def test_what_is_typed_goes_into_the_console(self) -> None:
        for show in (lambda: None, lambda: (self.window.close(), self.window.show()), lambda: (self.window.set_mode("igor"), self.window.set_mode("python"))):
            show()
            self.window.activateWindow()
            self.window._focus_line()
            self.until(lambda: QApplication.focusWidget() is self.pane._control)
            self.pane.input_buffer = ""
            QTest.keyClicks(QApplication.focusWidget(), "w1.mean")
            self.assertEqual(self.pane.input_buffer, "w1.mean")

    def test_nothing_waits_for_an_answer(self) -> None:
        kernel, asked = self.pane.kernel_manager.kernel, []
        with patch.object(kernel, "_input_request", lambda prompt, *_a, **_k: asked.append(prompt) or "q"):
            self.assertIn("does not support input", self.run_cell("import getpass; getpass.getpass('x')"))
            self.run_cell("1/0")
            self.run_cell("%debug")
            self.run_cell("import pdb; pdb.set_trace()")
        self.assertEqual(asked, [])

    def test_the_list_goes_when_the_line_is_left(self) -> None:
        control = self.pane._control
        for leave in (
            lambda: control.clearFocus(), lambda: self.window.close(),
            lambda: QTest.mouseClick(control.viewport(), Qt.MouseButton.LeftButton, pos=QPoint(4, 4)),
        ):
            self.window.show()
            self.window.activateWindow()
            control.setFocus()
            self.until(lambda: QApplication.focusWidget() is control)
            self.pane.input_buffer = "w"
            QTest.keyClick(control, Qt.Key.Key_Tab)
            self.assertTrue(self.pane.tab._list.isVisible())
            leave()
            self.assertFalse(self.pane.tab._list.isVisible())

    def test_a_command_waits_for_the_cell(self) -> None:
        said = []
        QTimer.singleShot(100, lambda: said.append(self.window.run_igor_command("Duplicate/O w1, copy")))
        self.run_cell(WAITS)
        self.assertIn("still running", said[0])
        self.assertEqual(self.names(), ["w1", "w2", "after"])
        self.assertEqual(float(np.asarray(self.experiment.items()[0].full_stack.data)[0, 0, 0]), 5.0)
        self.assertEqual(self.window.run_igor_command("Duplicate/O w1, copy"), "")

    def test_help_keeps_no_object_and_takes_any(self) -> None:
        class Table:
            """What it does."""

            __hash__ = None

            def __call__(self, x):
                return x

        table = Table()
        console = SimpleNamespace(locals={"table": table}, find_wave=lambda _name: None, is_taken=lambda _name: False)
        self.assertEqual(console_hints.python(console, "table("), ("table(x)", "What it does."))
        kept = weakref.ref(table)
        console.locals.clear()
        del table
        gc.collect()
        self.assertIsNone(kept())


@NEEDS
class InAthinaTests(MainWindowTestCase):
    def console(self):
        self.window.add_stack_to_experiment(ImageStack(np.ones((3, 20, 30)), name="w1"))
        self.window.show()
        self.window.show_python_console()
        window = self.window.python_console_window
        window.set_mode("python")
        return window

    def until(self, ready) -> None:
        for _ in range(800):
            if ready():
                return
            QTest.qWait(10)
        self.fail("it did not come to that")

    def run_cell(self, window, cell: str) -> None:
        pane = window.ipython
        self.until(lambda: pane._control.toPlainText().rstrip().endswith("]:"))
        number = pane.shell.execution_count
        pane.execute(cell)
        self.until(lambda: not pane._executing and pane.shell.execution_count > number)

    def test_ctrl_s_saves_the_experiment(self) -> None:
        window, saved = self.console(), []
        save = next(action for action in self.window.findChildren(QAction) if action.text() == "Save Experiment")
        save.triggered.connect(lambda: saved.append(1))
        self.window.activateWindow()
        QTest.qWait(20)
        window.activateWindow()
        window._focus_line()
        self.until(lambda: QApplication.focusWidget() is window.ipython._control)
        with patch("PyQt6.QtWidgets.QFileDialog.getSaveFileName", return_value=("", "")):
            QTest.keyClick(QApplication.focusWidget(), Qt.Key.Key_S, Qt.KeyboardModifier.ControlModifier)
        self.assertEqual(saved, [1])
        own = {action.shortcut().toString() for action in window.ipython.actions()} - {""}
        self.assertFalse(own & {a.shortcut().toString() for a in self.window.findChildren(QAction) if a not in window.ipython.actions()})

    def test_a_closed_console_is_freed(self) -> None:
        window = self.console()
        self.run_cell(window, "_big = np.ones((9, 100, 100))\n_big.max()")
        self.run_cell(window, "import matplotlib.pyplot as plt\nplt.plot([1, 2]);")  # (its settings kept the shell)
        kept = [weakref.ref(dict.get(window.console.locals, "_big")), weakref.ref(window.console), weakref.ref(window.ipython.shell)]
        del window
        with patch.object(self.window, "_confirm_replace_experiment_with_unsaved_changes", return_value=True):
            self.window.create_new_experiment()

        def freed() -> bool:
            gc.collect()
            return all(one() is None for one in kept)

        self.until(freed)

    def test_the_experiment_stays_while_a_cell_runs(self) -> None:
        window, said = self.console(), []

        def replace() -> None:
            if not window.ipython._executing:  # on a slow computer the cell comes later
                QTimer.singleShot(20, replace)
                return
            self.window.create_new_experiment()
            said.append((self.window.python_console_window is window, self.window.close()))

        with (
            patch.object(self.window, "_confirm_replace_experiment_with_unsaved_changes", return_value=True),
            patch.object(QMessageBox, "information") as told,
        ):
            QTimer.singleShot(150, replace)
            self.run_cell(window, WAITS)
            self.assertEqual(said, [(True, False)])
            self.assertEqual(told.call_count, 2)
            self.assertEqual([item.name for item in self.window.experiment.items()], ["w1", "after"])
            self.window.create_new_experiment()  # and now it can
        self.assertIsNone(self.window.python_console_window)


if __name__ == "__main__":
    unittest.main()
