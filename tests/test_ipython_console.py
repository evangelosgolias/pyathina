"""The Python mode of the console in the real IPython: its names are athina's
datasets, shell commands cannot stop athina, and nothing of the process or of
the user's own IPython is changed."""

from __future__ import annotations

import builtins
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QTextCursor
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMessageBox, QProgressDialog, QPushButton

from pyathina.experiment import Experiment
from pyathina.models import ImageStack
from pyathina.scripting import PyAthinaSession
from pyathina.scripting_ui import PythonConsoleWindow, ipython_available
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose

ROOT = Path(__file__).resolve().parents[1]
NEEDS = unittest.skipUnless(ipython_available(), 'IPython is not installed: pip install "pyathina[ipython]"')
POSIX = unittest.skipIf(sys.platform == "win32", "commands of a Unix shell")
WINDOWS = unittest.skipUnless(sys.platform == "win32", "commands of Windows")


class _Console(unittest.TestCase):
    """A console with the datasets w1 (3 × 20 × 30, 8 bit) and w2."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])
        cls.process = dict(os.environ), list(sys.path), sys.modules["__main__"], sys.stdin
        cls.home_had_it = (Path.home() / ".ipython").exists()

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(folder.name)
        self.folder = Path(folder.name)
        self.experiment = Experiment()
        values = np.random.default_rng(1).integers(100, 200, (3, 20, 30)).astype(np.uint8)
        for name in ("w1", "w2"):
            self.experiment.add_stack(ImageStack(values.copy(), name=name), name=name)
        self.open_console()

    def open_console(self) -> None:
        self.window = PythonConsoleWindow(PyAthinaSession(self.experiment))
        self.addCleanup(dispose, self.window)
        self.addCleanup(self.window.shut_down)
        self.window.set_mode("python")
        self.window.show()
        self.pane = self.window.ipython
        self.assertIs(self.window.pages.currentWidget(), self.pane)
        self.until(lambda: self.text().endswith("In [1]: "))

    def text(self) -> str:
        return self.pane._control.toPlainText()

    def until(self, ready, seconds: float = 8.0) -> None:
        end = time.monotonic() + seconds
        while not ready():
            self.assertLess(time.monotonic(), end, self.text()[-400:])
            QTest.qWait(10)

    def run_cell(self, cell: str) -> str:
        """What the console wrote under ``cell``."""
        before, number = len(self.text()), self.pane.shell.execution_count
        self.pane.execute(cell)
        self.until(lambda: self.text().rstrip().endswith("]:") and not self.pane._executing and self.pane.shell.execution_count > number)
        lines = self.text()[before:].replace("\u2029", "\n").split("\n")[len(cell.rstrip().split("\n")) - 1 :]
        return "\n".join(line for line in lines[1:] if not re.match(r"root\S* In \[", line)).strip()

    def names(self) -> list[str]:
        return [item.name for item in self.experiment.items()]

    @staticmethod
    def cancel_after(seconds: float) -> list:
        """Press Cancel then; the texts of the windows it was pressed in."""
        seen = []

        def cancel() -> None:
            for window in QApplication.topLevelWidgets():
                if isinstance(window, QProgressDialog) and window.isVisible():
                    seen.append((window.labelText(), window.isModal()))
                    window.findChild(QPushButton).click()

        QTimer.singleShot(int(1000 * seconds), cancel)
        return seen


@NEEDS
class CellsTests(_Console):
    def test_datasets_by_name(self) -> None:
        self.assertEqual(self.run_cell("w1.shape"), "Out[1]: (3, 20, 30)")
        self.run_cell("both = w1 * 1.0 + w2\nhalf = both / 2")
        self.assertEqual(self.names(), ["w1", "w2", "both", "half"])
        both = self.experiment.items()[2]
        np.testing.assert_allclose(both.stack.data, 2.0 * self.experiment.items()[0].stack.data)
        self.assertIn("both", str(both.stack.data_array.attrs))  # the cell is in its history
        self.run_cell("def twice(v):\n    return v * 2\nlist_of = [twice(w1[k]).max() for k in range(3)]")
        self.assertEqual(self.names(), ["w1", "w2", "both", "half"])  # a list is a variable
        self.run_cell("Undo()")  # that cell changed nothing: the one before
        self.assertEqual(self.names(), ["w1", "w2"])
        self.assertIn("NameError", self.run_cell("half"))

    def test_cells_in_place_and_errors(self) -> None:
        said = self.run_cell("w1[0] = 0\nw1[1] = 7\n1/0\nw1[2] = 9")
        self.assertIn("ZeroDivisionError: division by zero", said)
        data = self.experiment.items()[0].stack.data
        self.assertEqual((data[0].max(), data[1].min()), (0, 7))  # what came before the error
        self.assertGreater(data[2].max(), 9)
        self.run_cell("Undo()")
        self.assertGreater(self.experiment.items()[0].stack.data[0].min(), 0)

    def test_what_makes_it_ipython(self) -> None:
        self.assertEqual(self.run_cell("20 + 1"), "Out[1]: 21")
        self.assertEqual(self.run_cell("_ * 2, Out[1]"), "Out[2]: (42, 21)")
        self.assertIn("Wave", self.run_cell("w1?"))
        self.assertIn("per loop", self.run_cell("%timeit -n1 -r1 w1.mean()"))
        self.assertEqual(self.run_cell("import asyncio\nawait asyncio.sleep(0.01)\n5"), "Out[5]: 5")
        self.assertIn("20 + 1", self.run_cell("%history -n 1-2"))
        self.assertIn("root:", self.run_cell("ls"))  # without parentheses too

    def test_a_script_and_a_module_of_the_folder(self) -> None:
        (self.folder / "script.py").write_text("import numpy as np\nmade = np.arange(4.0)\nnumber = 7\n")
        (self.folder / "of_mine.py").write_text("def double(v):\n    return v * 2\n")
        self.run_cell("%run script.py")
        self.assertEqual(self.names(), ["w1", "w2", "made"])
        self.assertEqual(self.run_cell("import of_mine; of_mine.double(number)"), "Out[2]: 14")
        sys.modules.pop("of_mine", None)

    def test_a_dataset_is_never_taken_for_a_command(self) -> None:
        """cp - cm copied a file, or tried to."""
        self.assertIn("name 'cp' is not defined", self.run_cell("cp - w1"))
        self.run_cell("cp = w1 * 1.0")
        self.assertIn("Wave", self.run_cell("cp - w1"))

    def test_a_command_whose_name_a_dataset_has(self) -> None:
        self.run_cell("xmcd = w1 * 1.0")
        self.assertIn("The name XMCD is that of your dataset xmcd here. Rename the dataset", self.run_cell("a = XMCD(w1, w2)"))
        self.assertNotIn("Rename", self.run_cell("a = w1(w2)"))

    def test_reset_leaves_the_commands_and_the_data(self) -> None:
        self.run_cell("number = 5")
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No) as asked:
            self.run_cell("%reset")
        asked.assert_called_once()
        self.assertEqual(self.run_cell("number"), "Out[3]: 5")
        self.run_cell("%reset -f")
        self.assertIn("NameError", self.run_cell("number"))
        self.assertIn("(3, 20, 30)", self.run_cell("Smooth(w1, 3).shape"))
        self.assertEqual(self.names(), ["w1", "w2"])

    def test_out_keeps_no_stacks(self) -> None:
        with patch("pyathina.ipython_shell.KEPT_RESULT_BYTES", 1000):
            self.run_cell("w1 + 1")
            self.run_cell("3")
            self.assertEqual(self.run_cell("list(Out), _"), "Out[3]: ([2], 3)")

    def test_it_waits_for_nobody(self) -> None:
        self.assertIn("cannot be answered", self.run_cell("input('x')"))
        self.assertEqual(self.run_cell("import sys; sys.stdin.read()"), "Out[2]: ''")
        self.run_cell("breakpoint()")

    def pictures(self) -> int:
        block, pictures = self.pane._control.document().begin(), 0
        while block.isValid():
            parts = block.begin()
            while not parts.atEnd():
                pictures += parts.fragment().charFormat().isImageFormat()
                parts += 1
            block = block.next()
        return pictures

    def test_the_users_macros_are_known_by_their_names(self) -> None:
        from pyathina.macros import MacroFile

        console = self.window.console
        file = MacroFile(self.folder / "macros.py", lambda: dict(console.later_commands))
        file.write(
            "print('it ran')\n"
            "def brighter(stack, by=2):\n    'the stack times a number'\n    return stack * by\n\n"
            "def wrong(stack):\n    return Drift(stack, 'magic')\n"
        )
        console.macro_file = file
        self.assertEqual(self.pane.shell.suggest("z = brig"), (4, ["brighter"]))
        self.assertEqual(self.pane.shell.suggest("Norma")[1], ["Normalise", "Normalize"])
        self.pane.input_buffer = "z = brighter(w1, "
        self.pane._control.moveCursor(QTextCursor.MoveOperation.End)
        self.until(lambda: self.window.intro.hint is not None)
        self.assertEqual(self.window.intro.hint, ("brighter(stack, by=2)", "The stack times a number"))
        self.assertNotIn("it ran", self.text())  # not for Tab, nor for the help above
        self.pane.input_buffer = ""
        self.run_cell("z = brighter(w1, 3)")
        self.assertIn("z", self.names())
        said = self.run_cell("wrong(w1)")
        self.assertIn("There is no drift method 'magic'", said)
        self.assertNotIn("drift.py", said)  # its own lines and the command's, not athina's insides
        self.assertIn("DriftTooLarge", self.run_cell("Drift(w1, largest=0.0001)"))

    def test_cancel_ends_the_cell_in_a_line(self) -> None:
        from pyathina.console_steps import Stopped

        def cancelled(_text, _work):
            raise Stopped()

        # (A small wave is done at once, without a window to cancel in.)
        with patch.object(self.window.session, "long_work", cancelled), patch("pyathina.wave_console.DONE_AT_ONCE", 1):
            said = self.run_cell("before = w1 * 2\nsmooth = Smooth(w1, 5)\nafter = w1 * 3")
        self.assertEqual(said, "Cancelled.")
        self.assertEqual(self.names(), ["w1", "w2", "before"])
        self.assertFalse(self.window.busy)
        self.assertEqual(self.run_cell("1 + 1").split(": ")[-1], "2")

    def test_plots_come_into_the_console(self) -> None:
        """Into the next one too (New and Open make another): it had none."""
        plot = "import matplotlib.pyplot as plt\nplt.plot([1, 3, 2]);"
        self.run_cell(plot)
        self.assertEqual(self.pictures(), 1)
        self.window.shut_down()
        self.open_console()
        self.run_cell(plot)
        self.assertEqual(self.pictures(), 1)

    def test_plots_of_a_matplotlib_loaded_elsewhere(self) -> None:
        import matplotlib
        import matplotlib.pyplot as plt

        self.addCleanup(plt.switch_backend, matplotlib.get_backend())
        self.addCleanup(matplotlib.interactive, matplotlib.is_interactive())
        plt.switch_backend("agg")
        matplotlib.interactive(False)
        self.window.shut_down()
        self.open_console()
        self.run_cell("import matplotlib.pyplot as plt\nplt.plot([1, 3, 2]);")
        self.assertEqual(self.pictures(), 1)

    def test_the_last_result_beside_pythons_own(self) -> None:
        """Python's command line leaves its last result in every module."""
        self.addCleanup(builtins.__dict__.pop, "_", None)
        builtins.__dict__["_"] = "of another console"
        self.run_cell("20 + 1")
        self.assertEqual(self.run_cell("_ * 2"), "Out[2]: 42")
        self.assertEqual(builtins.__dict__["_"], "of another console")

    def test_ctrl_c_ends_a_pause_of_matplotlib(self) -> None:
        """``while True: plt.pause(0.1)``: athina does not end while a cell runs."""
        self.pane._control.setFocus()
        done = []

        def press() -> None:
            if self.window.busy and not done:
                done.append(1)
                self.pane.request_interrupt_kernel()  # what the key does

        timer = QTimer()
        timer.timeout.connect(press)
        timer.start(300)
        self.addCleanup(timer.stop)
        said = self.run_cell(
            "from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg\nfrom matplotlib.figure import Figure\n"
            "_c = FigureCanvasQTAgg(Figure())\nfor _ in range(60):\n    _c.start_event_loop(0.1)\nprint('to the end')"
        )
        self.assertIn("KeyboardInterrupt", said)
        self.assertNotIn("\nto the end", said)
        self.assertFalse(self.window.busy)

    def test_the_process_stays_as_it_was(self) -> None:
        self.run_cell("import math")
        environment, path, main, stdin = self.process
        self.assertEqual({k: v for k, v in os.environ.items() if environment.get(k) != v}, {})
        self.assertEqual(sys.path, path)
        self.assertIs(sys.modules["__main__"], main)
        self.assertIs(sys.stdin, stdin)
        self.assertFalse((Path.home() / ".ipython").exists() and not self.home_had_it)

    def test_exit_closes_the_console_only(self) -> None:
        self.pane.execute("exit")
        self.until(lambda: not self.window.isVisible())
        self.window.show()
        self.assertEqual(self.run_cell("w1.ndim").split()[-1], "3")


@NEEDS
@POSIX
class ShellCommandsTests(_Console):
    def test_folders_and_files(self) -> None:
        self.run_cell("!mkdir raw")
        self.run_cell("%mkdir second")
        self.assertEqual(self.run_cell("!ls"), "raw\nsecond")
        self.assertEqual(self.run_cell("files = !ls\nfiles"), "Out[4]: ['raw', 'second']")
        self.run_cell("%cd raw")
        self.assertEqual(Path.cwd().name, "raw")
        self.assertEqual(self.run_cell("name = 'made'\n!echo {name} $name"), "made made")
        self.assertEqual(self.run_cell("%%bash\necho $((1 + 2))"), "3")

    def test_they_have_no_keyboard(self) -> None:
        start = time.monotonic()
        self.assertEqual(self.run_cell("!cat"), "")
        self.assertLess(time.monotonic() - start, 3.0)

    def test_cancel_ends_one_with_all_it_started(self) -> None:
        seen = self.cancel_after(0.7)
        sleep = f"sleep 31.{os.getpid()}"  # (the tests may run twice at the same time)
        said = self.run_cell(f"!echo begun; {sleep}; echo not this\nprint('nor this')")
        self.assertEqual(seen, [(f"Running echo begun; {sleep}; echo not this", True)])
        self.assertIn("begun", said)
        self.assertIn("KeyboardInterrupt", said)
        self.assertNotIn("nor this\n", said.partition("KeyboardInterrupt")[2])
        self.assertEqual(os.popen(f"pgrep -f 'sleep 31[.]{os.getpid()}'").read(), "")

    def test_none_in_the_background(self) -> None:
        self.assertIn("leave out the &", self.run_cell("!sleep 1 &"))


@NEEDS
@WINDOWS
class WindowsCommandsTests(_Console):
    def test_folders_files_and_letters(self) -> None:
        from pyathina.ipython_shell import _decoded

        self.run_cell("!mkdir raw")
        self.assertEqual(self.run_cell("!dir /b"), "raw")
        self.assertEqual(self.run_cell("files = !dir /b\nfiles"), "Out[3]: ['raw']")
        self.assertEqual(self.run_cell("name = 'made'\n!echo {name}"), "made")
        self.assertEqual(_decoded("Größe\r\n".encode("oem")), "Größe\n")

    def test_cancel_ends_one_with_all_it_started(self) -> None:
        seen = self.cancel_after(2.0)
        said = self.run_cell("!echo begun & ping -n 47 127.0.0.1 & echo not this")
        self.assertEqual(len(seen), 1)
        self.assertIn("begun", said)
        self.assertIn("KeyboardInterrupt", said)
        still = subprocess.run(["tasklist", "/FI", "IMAGENAME eq PING.EXE"], capture_output=True, text=True, check=False)
        self.assertNotIn("PING.EXE", still.stdout.upper())


@NEEDS
class TabAndHelpTests(_Console):
    def press(self, typed: str, *keys: str) -> list[str]:
        self.pane.input_buffer = ""
        QTest.keyClicks(self.pane._control, typed)
        said = []
        for key in keys:
            QTest.keyClick(self.pane._control, getattr(Qt.Key, f"Key_{key}"))
            said.append(self.pane.input_buffer)
        return said

    def test_it_goes_round(self) -> None:
        self.assertEqual(self.press("w1.me", "Tab", "Tab", "Tab", "Backtab"), ["w1.mean", "w1.median", "w1.mean", "w1.median"])
        self.assertEqual(self.press("w", "Tab", "Tab", "Tab")[:2], ["w1", "w2"])
        self.assertEqual(self.press("np.lins", "Tab"), ["np.linspace"])
        self.assertEqual(self.press("%timei", "Tab")[0], "%timeit")
        self.assertEqual(self.press("", "Tab"), ["    "])  # indents, as before
        self.assertEqual(self.press("w1.me", "Tab", "Escape"), ["w1.mean", "w1.me"])

    def test_the_help_follows_and_the_general_text_is_back(self) -> None:
        general = self.window.intro.text()
        for typed, takes in (("y = Smooth(w1, ", "Smooth(w, size=3"), ("%timeit", "%timeit [-n"), ("!ls", "! command"), ("w1", "w1  3 × 20 × 30")):
            with self.subTest(typed):
                self.press(typed)
                self.until(lambda: self.window.intro.hint is not None and self.window.intro.hint[0].startswith(takes))
                self.pane.input_buffer = ""
                self.until(lambda: self.window.intro.hint is None)
                self.assertEqual(self.window.intro.text(), general)

    def test_the_guide_puts_commands_on_the_line(self) -> None:
        self.pane.input_buffer = "y = 1 +"
        self.window._insert_command("Smooth(")
        self.assertEqual(self.pane.input_buffer, "y = 1 + Smooth(")


@NEEDS
class EndTests(unittest.TestCase):
    def test_python_ends_with_the_console_open(self) -> None:
        """It crashed (Bus error): IPython's console filters events in Python."""
        code = (
            "from pyathina.settings import use_isolated_settings; use_isolated_settings()\n"
            "import sys\nfrom PyQt6.QtWidgets import QApplication\nfrom PyQt6.QtTest import QTest\n"
            "from pyathina.experiment import Experiment\nfrom pyathina.scripting import PyAthinaSession\n"
            "from pyathina.scripting_ui import PythonConsoleWindow\n"
            "app = QApplication([]); window = PythonConsoleWindow(PyAthinaSession(Experiment())); window.set_mode('python')\n"
            "window.show(); QTest.qWait(200); window.ipython.execute('import matplotlib.pyplot; 1 + 1'); QTest.qWait(200)\n"
            "print('Out[1]' in window.ipython._control.toPlainText()); sys.exit(7)\n"
        )
        ended = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=False)
        self.assertEqual((ended.returncode, ended.stdout.strip()), (7, "True"), ended.stderr[-800:])
        self.assertNotIn("Error", ended.stderr)


class AppTests(unittest.TestCase):
    def test_athinas_app_comes_with_ipython_as_tested(self) -> None:
        """At the versions the tests ran with (standalone/pin_requirements.py)."""
        text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        extra = re.search(r"^ipython = \[(.*?)\]", text, re.DOTALL | re.MULTILINE)[1]
        wanted = re.findall(r'"([\w-]+)', extra)
        self.assertEqual(wanted, ["ipython", "ipykernel", "qtconsole"])
        pins = (ROOT / "standalone" / "constraints.txt").read_text(encoding="utf-8")
        for name in wanted:
            self.assertIn(f"\n{name}==", pins)


class WithoutIPythonTests(unittest.TestCase):
    def test_the_command_line_as_before(self) -> None:
        """IPython is not installed, or does not start."""
        QApplication.instance() or QApplication([])
        for name, how in (
            ("not installed", patch("pyathina.scripting_ui.ipython_available", return_value=False)),
            ("does not start", patch.dict(sys.modules, {"pyathina.ipython_shell": None})),
        ):
            with self.subTest(name), how, patch("pyathina.scripting_ui.logger"):
                window = PythonConsoleWindow(PyAthinaSession(Experiment()))
                self.addCleanup(dispose, window)
                window.set_mode("python")
                window.show()
                self.assertEqual(window.pages.currentIndex(), 0)
                window.input.setText("a = np.arange(3)")
                window.execute_current()
                self.assertIsNone(window.ipython)
                self.assertEqual([item.name for item in window.session.experiment.items()], ["a"])


@NEEDS
class InAthinaTests(MainWindowTestCase):
    def test_igor_and_ipython_share_the_experiment(self) -> None:
        self.window.show()
        self.window.add_stack_to_experiment(ImageStack(np.ones((2, 4, 5)), name="w1"))
        self.window.show_python_console()
        console = self.window.python_console_window
        console.set_mode("python")
        pane = console.ipython
        pane.execute("b = w1 * 3")
        self.assertTrue(self._wait_until(lambda: any(item.name == "b" for item in self.window.experiment.items())))
        console.set_mode("igor")
        self.assertEqual(console.pages.currentIndex(), 0)
        console.input.setText("Duplicate b, c; c += 1")
        console.execute_current()
        self.assertEqual([item.name for item in self.window.experiment.items()], ["w1", "b", "c"])
        console.set_mode("python")
        self.assertIs(console.pages.currentWidget(), pane)
        pane.execute("total = float(c.sum())")
        self.assertTrue(self._wait_until(lambda: dict.get(console.console.locals, "total") == 160.0))
        # Quitting ends its threads.
        thread = pane.kernel_manager.kernel.iopub_thread.thread
        self.assertTrue(thread.is_alive())
        self.window._suppress_close_save_prompt = True
        self.window.close()
        self.assertFalse(thread.is_alive())


if __name__ == "__main__":
    unittest.main()
