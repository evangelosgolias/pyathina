"""The life of IPython's console, what a review found: a cell left where it is,
what keeps a closed console, and whose settings the plots have."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PyQt6.QtTest import QTest

from pyathina.scripting import PyAthinaSession
from pyathina.scripting_ui import JupyterKernelController
from tests.test_ipython_console import NEEDS, ROOT, _Console

# In a Python of its own: matplotlib is first imported in the cell.
CLOSED = """
import gc, sys, weakref
from tests.test_ipython_console import CellsTests
one = CellsTests()
one.setUpClass()
one.setUp()
assert "matplotlib" not in sys.modules
one.run_cell("import logging\\nlogging.basicConfig()\\nimport matplotlib.pyplot as plt\\nplt.plot([1, 2]);")
one.run_cell("_big = np.ones((9, 100, 100))")
one.run_cell("1/0")
kept = [weakref.ref(one.window.console), weakref.ref(one.pane.shell), weakref.ref(dict.get(one.window.console.locals, "_big"))]
one.doCleanups()
one.__dict__.clear()
for _ in range(100):
    QTest = __import__("PyQt6.QtTest").QtTest.QTest
    QTest.qWait(10)
    gc.collect()
    if not any(ref() is not None for ref in kept):
        break
sys.__stdout__.write(f"kept {[ref() is not None for ref in kept]}")
"""


@NEEDS
class LifeTests(_Console):
    def stopped_cell(self, cell: str) -> None:
        """Run a cell whose loop stops (RuntimeError or KeyboardInterrupt went up to Qt)."""
        self.pane.execute(cell)
        self.until(lambda: not self.pane._executing)
        self.until(lambda: self.text().rstrip().endswith("]:"))

    def test_a_cell_whose_loop_stops_ends(self) -> None:
        """It was "still running" for good: no New, no Open, no end of athina."""
        out = sys.stdout
        interrupted = "import _thread, threading\nthreading.Timer(0.2, _thread.interrupt_main).start()\n"
        for before in ("asyncio.get_running_loop().stop()", interrupted):
            self.stopped_cell(f"import asyncio\nw1[0] = 5\n{before}\nawait asyncio.sleep(3)\nw1[1] = 6")
            self.assertFalse(self.window.busy)
            self.assertIs(sys.stdout, out)
            data = self.experiment.items()[0].stack.data
            self.assertEqual((data[0].max(), data[1].max() > 6), (5, True))  # what came before
            self.assertTrue(self.run_cell("1 + 1").endswith(": 2"))
            self.assertEqual(self.run_cell("import asyncio\nawait asyncio.sleep(0.01)\nprint('to the end')"), "to the end")

    def test_a_closed_console_is_freed_where_matplotlib_was_imported_in_it(self) -> None:
        """Its sys.stdout stays in functions of matplotlib and in logging, its
        last error in sys: they held the first experiment."""
        environment = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])}
        ended = subprocess.run(
            [sys.executable, "-c", CLOSED], capture_output=True, text=True, encoding="utf-8", errors="replace",
            env=environment, cwd=ROOT, timeout=120,
        )
        self.assertIn("kept [False, False, False]", ended.stdout, ended.stderr[-2000:])

    def test_python_keeps_its_threads_and_its_garbage_collection(self) -> None:
        import gc
        import threading

        before = threading.Thread.run, threading.Thread.__init__
        self.run_cell("1")
        self.assertEqual((threading.Thread.run.__module__, threading.Thread.__init__.__module__), ("threading", "threading"))
        self.assertEqual((threading.Thread.run, threading.Thread.__init__), before)
        self.window.shut_down()
        kernel = self.pane.kernel_manager.kernel
        self.assertFalse([one for one in gc.callbacks if type(getattr(one, "__self__", None)).__name__ == "_Kernel"], kernel)

    @unittest.skipUnless(JupyterKernelController.available(), "needs ipykernel")
    def test_the_settings_of_plots_are_the_consoles_own(self) -> None:
        """After a plot in a notebook, ``figure_format = 'svg'`` typed in the
        console changed the notebook's plots, and not the console's."""
        from jupyter_client import BlockingKernelClient
        from threading import Thread

        # (Not the folders of whoever runs the tests.)
        own = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(own.cleanup)
        folders = ("JUPYTER_RUNTIME_DIR", "JUPYTER_CONFIG_DIR", "JUPYTER_DATA_DIR", "IPYTHONDIR")
        elsewhere = patch.dict(os.environ, {folder: own.name for folder in folders})
        elsewhere.start()
        self.addCleanup(elsewhere.stop)
        controller = JupyterKernelController(PyAthinaSession(self.experiment))
        self.addCleanup(controller.stop)
        client = BlockingKernelClient(connection_file=str(controller.start()))
        client.load_connection_file()
        client.start_channels()
        self.addCleanup(client.stop_channels)
        client.wait_for_ready(timeout=20)
        plot = "import matplotlib.pyplot as plt\nplt.close('all')\nplt.plot([1, 3, 2]);"

        def notebook() -> set[str]:
            kinds: set[str] = set()
            hook = lambda message: kinds.update(message["content"].get("data", ()))  # noqa: E731
            thread = Thread(target=lambda: client.execute_interactive(plot, timeout=20, output_hook=hook))
            thread.start()
            while thread.is_alive():
                QTest.qWait(10)
            return kinds

        shown: list[str] = []
        self.pane._append_svg = lambda *_args: shown.append("svg")
        self.pane._append_png = lambda *_args, **_options: shown.append("png")
        self.run_cell(plot)
        self.assertIn("image/png", notebook())
        self.run_cell("%config InlineBackend.figure_format = 'svg'")
        self.run_cell(plot)
        self.assertEqual(shown, ["png", "svg"])
        self.assertIn("image/png", notebook())


if __name__ == "__main__":
    unittest.main()
