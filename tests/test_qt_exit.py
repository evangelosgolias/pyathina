from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyAthina.settings import use_isolated_settings

use_isolated_settings()

from PyQt6.QtCore import QEvent, QObject
from PyQt6.QtWidgets import QApplication, QWidget

from pyAthina import qt_exit

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class _Counter(QObject):
    def __init__(self) -> None:
        super().__init__()
        self.seen = 0

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 (Qt API)
        if event.type() == QEvent.Type.User:
            self.seen += 1
        return False


class QtExitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_filters_are_installed_and_taken_off_at_shutdown(self) -> None:
        counter = _Counter()
        target = QWidget()
        with patch.object(qt_exit, "_registered", False), patch(
            "pyAthina.qt_exit.atexit.register"
        ) as register, patch.object(qt_exit, "_filters", type(qt_exit._filters)()):
            self.assertTrue(qt_exit.install_application_event_filter(counter))
            qt_exit.install_application_event_filter(_Counter())
            register.assert_called_once_with(qt_exit.shutdown)
            QApplication.sendEvent(target, QEvent(QEvent.Type.User))
            self.assertEqual(counter.seen, 1)
            qt_exit.shutdown()
            QApplication.sendEvent(target, QEvent(QEvent.Type.User))
            self.assertEqual(counter.seen, 1)  # no longer called
            self.assertEqual(len(qt_exit._filters), 0)

    def test_no_application_installs_nothing(self) -> None:
        with patch("pyAthina.qt_exit.QCoreApplication.instance", return_value=None):
            self.assertFalse(qt_exit.install_application_event_filter(_Counter()))

    def test_shutdown_runs_before_pyqt_cleans_up_at_exit(self) -> None:
        """In a real interpreter exit: the filter is off and windows kept
        alive by reference cycles are gone before PyQt's own clean-up."""
        script = textwrap.dedent(
            """
            import atexit, gc, os
            from PyQt6.QtCore import QEvent, QObject
            from PyQt6.QtWidgets import QApplication, QMainWindow, QWidget

            events = []

            def probe():  # registered first, so it runs after qt_exit's hook
                target = QWidget()
                QApplication.sendEvent(target, QEvent(QEvent.Type.User))
                mains = [
                    widget for widget in QApplication.topLevelWidgets()
                    if type(widget) is QMainWindow
                ]
                os.write(1, f"filtered after shutdown: {len(events)}\\n".encode())
                os.write(1, f"windows left for PyQt: {len(mains)}\\n".encode())

            atexit.register(probe)
            app = QApplication([])
            from pyAthina.qt_exit import install_application_event_filter

            class Filter(QObject):
                def eventFilter(self, watched, event):
                    if event.type() == QEvent.Type.User:
                        events.append(1)
                    return False

            keep = Filter()
            install_application_event_filter(keep)
            gc.disable()
            window = QMainWindow()
            window.cycle = window  # reachable only through itself
            del window
            """
        )
        environment = dict(os.environ, QT_QPA_PLATFORM="offscreen")
        environment["PYTHONPATH"] = os.pathsep.join(
            [str(PROJECT_ROOT), environment.get("PYTHONPATH", "")]
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=120,
            env=environment,
            cwd=str(PROJECT_ROOT),
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("filtered after shutdown: 0", result.stdout)
        self.assertIn("windows left for PyQt: 0", result.stdout)


if __name__ == "__main__":
    unittest.main()
