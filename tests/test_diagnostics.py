import logging
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina import diagnostics
from pyathina.settings import SETTINGS_FILE_ENV, app_settings, use_isolated_settings

use_isolated_settings()


class LoggingTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.addCleanup(self._remove_file_handler)

    @staticmethod
    def _remove_file_handler():
        root = logging.getLogger()
        for handler in list(root.handlers):
            if getattr(handler, "name", None) == diagnostics._HANDLER_NAME:
                root.removeHandler(handler)
                handler.close()

    def test_configure_logging_writes_file_and_is_idempotent(self):
        path = diagnostics.configure_logging(self.directory.name)
        self.assertEqual(path, Path(self.directory.name) / diagnostics.LOG_FILE_NAME)
        self.assertEqual(diagnostics.configure_logging(self.directory.name), path)
        handlers = [
            handler for handler in logging.getLogger().handlers
            if getattr(handler, "name", None) == diagnostics._HANDLER_NAME
        ]
        self.assertEqual(len(handlers), 1)
        logging.getLogger("pyathina.test").error("written to log")
        handlers[0].flush()
        self.assertIn("written to log", path.read_text(encoding="utf-8"))

    def test_unwritable_directory_does_not_prevent_startup(self):
        blocker = Path(self.directory.name) / "file"
        blocker.write_text("not a directory")
        self.assertIsNone(diagnostics.configure_logging(blocker / "logs"))

    def test_log_directory_override(self):
        with patch.dict(os.environ, {diagnostics.LOG_DIR_ENV: self.directory.name}):
            self.assertEqual(
                diagnostics.default_log_directory(), Path(self.directory.name)
            )

    def test_uncaught_exceptions_are_logged_with_traceback(self):
        path = diagnostics.configure_logging(self.directory.name)
        previous_hook = sys.excepthook
        previous_thread_hook = threading.excepthook
        self.addCleanup(setattr, sys, "excepthook", previous_hook)
        self.addCleanup(setattr, threading, "excepthook", previous_thread_hook)
        with patch.object(sys, "excepthook", lambda *args: None):
            diagnostics.install_exception_hooks(show_dialog=False)
            try:
                raise RuntimeError("boom in slot")
            except RuntimeError:
                sys.excepthook(*sys.exc_info())

        worker = threading.Thread(
            target=lambda: (_ for _ in ()).throw(ValueError("boom in thread")),
            name="test-worker",
        )
        worker.start()
        worker.join()
        for handler in logging.getLogger().handlers:
            handler.flush()
        text = path.read_text(encoding="utf-8")
        self.assertIn("RuntimeError: boom in slot", text)
        self.assertIn("Traceback", text)
        self.assertIn("ValueError: boom in thread", text)
        self.assertIn("test-worker", text)


class SettingsIsolationTests(unittest.TestCase):
    def test_settings_use_isolated_ini_file(self):
        path = os.environ[SETTINGS_FILE_ENV]
        self.assertTrue(path.endswith(".ini"))
        settings = app_settings()
        self.assertEqual(Path(settings.fileName()), Path(path))  # Qt writes C:/ on Windows
        settings.setValue("tests/marker", "isolated")
        settings.sync()
        self.assertEqual(app_settings().value("tests/marker"), "isolated")
        self.assertIn("isolated", Path(path).read_text())

    def test_isolation_is_idempotent(self):
        self.assertEqual(use_isolated_settings(), os.environ[SETTINGS_FILE_ENV])


if __name__ == "__main__":
    unittest.main()
