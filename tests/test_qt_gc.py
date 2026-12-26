from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# A scene item whose boundingRect, called by Qt from C++, makes enough
# cyclic garbage to fill generation 0: the automatic collector would start
# right there, in the middle of QGraphicsScene::itemsBoundingRect.
SCRIPT = textwrap.dedent(
    """
    import gc, os, sys, weakref
    from PyQt6.QtCore import QElapsedTimer, QRectF
    from PyQt6.QtWidgets import QApplication, QGraphicsObject, QGraphicsScene

    app = QApplication([])
    if os.environ.get("PYATHINA_TEST_INSTALL"):
        from pyathina import qt_gc
        qt_gc.install(interval_ms=20)
        qt_gc.install(interval_ms=20)  # once per application
        print("installed", qt_gc.installed(), "automatic", gc.isenabled())

    class Node:
        def __init__(self):
            self.me = self  # a reference cycle: only the collector frees it

    class Churning(QGraphicsObject):
        def boundingRect(self):
            for _ in range(3000):
                Node()
            return QRectF(0.0, 0.0, 1.0, 1.0)

        def paint(self, painter, option, widget=None):
            pass

    inside = []

    def watch(phase, info):
        if phase != "start":
            return
        frame = sys._getframe(1)
        while frame is not None:
            if frame.f_code.co_name == "boundingRect":
                inside.append(info["generation"])
                return
            frame = frame.f_back

    gc.callbacks.append(watch)
    scene = QGraphicsScene()
    items = [Churning() for _ in range(5)]
    for item in items:
        scene.addItem(item)
    for _ in range(5):
        scene.itemsBoundingRect()
    print("inside", len(inside))
    probe = Node()
    reference = weakref.ref(probe)
    del probe
    clock = QElapsedTimer()
    clock.start()
    while reference() is not None and clock.elapsed() < 5000:
        app.processEvents()
    print("collected", reference() is None)
    """
)


# The tests of a single window, which make no MainWindow, as unittest finds
# them by name (tests.test_lineprofile) and by "discover -s tests".
LOADED_TESTS = textwrap.dedent(
    """
    import gc, sys, unittest

    loader = unittest.TestLoader()
    if sys.argv[1] == "name":
        suite = loader.loadTestsFromName("tests.test_lineprofile")
    else:
        suite = loader.discover("tests", pattern="test_lineprofile.py")
    from pyathina import qt_gc
    print("tests", suite.countTestCases() > 1, "errors", loader.errors)
    print("installed", qt_gc.installed(), "automatic", gc.isenabled())
    """
)


def _run(install: bool, script: str = SCRIPT, *arguments: str) -> str:
    environment = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(PROJECT_ROOT), environment.get("PYTHONPATH", "")]
    )
    if install:
        environment["PYATHINA_TEST_INSTALL"] = "1"
    else:
        environment.pop("PYATHINA_TEST_INSTALL", None)
    result = subprocess.run(
        [sys.executable, "-c", script, *arguments],
        capture_output=True,
        text=True,
        timeout=120,
        env=environment,
        cwd=str(PROJECT_ROOT),
    )
    if result.returncode != 0:
        raise AssertionError(result.stderr)
    return result.stdout


class GuiThreadGarbageCollectionTests(unittest.TestCase):
    def test_automatic_collection_starts_inside_qt_graphics_calls(self) -> None:
        """The hazard: without qt_gc, collections start inside Python code
        that Qt calls while it walks a scene's items."""
        out = _run(install=False)
        inside = int(out.split("inside ", 1)[1].split()[0])
        self.assertGreater(inside, 0)

    def test_install_collects_only_from_the_event_loop(self) -> None:
        out = _run(install=True)
        self.assertIn("installed True automatic False", out)
        self.assertIn("inside 0", out)  # never inside boundingRect
        self.assertIn("collected True", out)  # the timer still collects

    def test_tests_without_a_main_window_run_with_it(self) -> None:
        """Closed profile windows, freed while the next test's window was
        painted, crashed the tests run by plain unittest."""
        for way in ("name", "discover"):
            with self.subTest(way):
                out = _run(False, LOADED_TESTS, way)
                self.assertIn("tests True errors []", out)
                self.assertIn("installed True automatic False", out)


if __name__ == "__main__":
    unittest.main()
