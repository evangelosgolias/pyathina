from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyAthina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6 import sip
from PyQt6.QtCore import QEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMessageBox

from pyAthina.app import MainWindow
from pyAthina.autosave import autosave_directory, find_recoverable
from pyAthina.models import ImageStack
from pyAthina.preferences import Preferences
from pyAthina.project_io import load_experiment_hdf5


def _dispose(window) -> None:
    """Close and delete a MainWindow now, not whenever Python's garbage
    collector gets to it (a late, random deletion can crash Qt)."""
    if sip.isdeleted(window):
        return
    window.close()
    window.deleteLater()
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    QApplication.processEvents()


def choose(button_text: str):
    """Patch for QMessageBox: pretend the user clicked ``button_text``."""
    return (
        patch.object(QMessageBox, "exec", lambda self: 0),
        patch.object(
            QMessageBox,
            "clickedButton",
            lambda self: next(b for b in self.buttons() if b.text() == button_text),
        ),
    )


class AutosaveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        env = patch.dict(os.environ, {"PYATHINA_AUTOSAVE_DIR": self.dir.name})
        env.start()
        self.addCleanup(env.stop)
        self.window = MainWindow()
        self.window._suppress_close_save_prompt = True
        self.addCleanup(_dispose, self.window)
        self.autosave = self.window.autosave
        QTest.qWait(100)  # let startup windows open (they change the layout)

    def wait_for_write(self) -> None:
        self.autosave.wait()
        QTest.qWait(50)  # deliver the finished signal

    def add_data(self, name: str = "scan") -> str:
        return self.window.add_stack_to_experiment(
            ImageStack(np.arange(2 * 4 * 5, dtype=float).reshape(2, 4, 5), name=name)
        )

    def test_off_by_default_with_ten_minutes(self) -> None:
        preferences = Preferences()
        self.assertFalse(preferences.autosave_enabled)
        self.assertEqual(preferences.autosave_minutes, 10)
        self.assertFalse(self.autosave.enabled)
        self.add_data()
        self.assertFalse(self.autosave.autosave_if_changed())
        self.assertFalse(self.autosave.recovery_path().exists())

    def test_interval_follows_preferences(self) -> None:
        self.window._apply_preferences(
            Preferences(autosave_enabled=True, autosave_minutes=3)
        )
        self.assertTrue(self.autosave._timer.isActive())
        self.assertEqual(self.autosave._timer.interval(), 3 * 60_000)
        self.window._apply_preferences(Preferences(autosave_enabled=False))
        self.assertFalse(self.autosave._timer.isActive())

    def test_writes_recovery_only_when_changed_and_save_removes_it(self) -> None:
        self.autosave.configure(True, 10)
        item_id = self.add_data()
        self.assertTrue(self.autosave.autosave_if_changed())
        self.wait_for_write()
        path = self.autosave.recovery_path()
        self.assertTrue(path.exists())
        self.assertEqual(Path(path).parent, Path(self.dir.name))
        recovered = load_experiment_hdf5(path)
        np.testing.assert_array_equal(
            recovered.get(item_id).stack.data,
            self.window.experiment.get(item_id).stack.data,
        )
        info = json.loads(path.with_suffix(".json").read_text())
        self.assertEqual(info["pid"], os.getpid())
        self.assertIsNone(info["project_path"])

        self.assertFalse(self.autosave.autosave_if_changed())  # nothing new
        self.add_data("second")
        self.assertTrue(self.autosave.autosave_if_changed())
        self.wait_for_write()

        project = Path(self.dir.name) / "project" / "mine.h5"
        self.assertTrue(self.window.save_experiment_file(project))
        self.assertFalse(path.exists())
        self.assertFalse(path.with_suffix(".json").exists())

    def test_waits_while_processing_runs(self) -> None:
        self.autosave.configure(True, 10)
        self.add_data()
        self.window._alignment_running = True
        try:
            self.assertFalse(self.autosave.autosave_if_changed())
        finally:
            self.window._alignment_running = False
        self.assertTrue(self.autosave.autosave_if_changed())
        self.wait_for_write()

    def test_clean_quit_removes_the_recovery_file(self) -> None:
        self.autosave.configure(True, 10)
        self.add_data()
        self.autosave.autosave_if_changed()
        self.wait_for_write()
        path = self.autosave.recovery_path()
        self.assertTrue(path.exists())
        self.window.close()
        self.assertFalse(path.exists())

    def _leftover(self, project_path: str | None) -> Path:
        """A recovery file as left by a session that crashed."""
        self.autosave.configure(True, 10)
        self.add_data("lost work")
        self.autosave.autosave_if_changed()
        self.wait_for_write()
        own = self.autosave.recovery_path()
        crashed = own.with_name("crashedsession.h5")
        os.replace(own, crashed)
        os.replace(own.with_suffix(".json"), crashed.with_suffix(".json"))
        crashed.with_suffix(".json").write_text(
            json.dumps({"pid": 999999, "project_path": project_path,
                        "name": "lost.h5", "saved_utc": "2026-11-28T10:00:00+00:00"})
        )
        return crashed

    def test_startup_offer_recover(self) -> None:
        original = str(Path(self.dir.name) / "lost.h5")
        crashed = self._leftover(original)
        self.assertEqual([entry["path"] for entry in find_recoverable()], [crashed])

        fresh = MainWindow()
        fresh._suppress_close_save_prompt = True
        self.addCleanup(_dispose, fresh)
        exec_patch, click_patch = choose("Recover")
        with exec_patch, click_patch:
            self.assertTrue(fresh.offer_autosave_recovery())
        names = [item.name for item in fresh.experiment.items()]
        self.assertIn("lost work", names)
        self.assertEqual(fresh.project_path, Path(original))  # not the recovery file
        self.assertTrue(fresh._experiment_has_unsaved_changes())
        self.assertFalse(crashed.exists())  # adopted by the new session
        self.assertTrue(fresh.autosave.recovery_path().exists())
        self.assertNotIn(str(crashed), [str(p) for p in fresh._recent_experiment_paths])

    def test_startup_offer_discard_and_later(self) -> None:
        crashed = self._leftover(None)
        exec_patch, click_patch = choose("Later")
        with exec_patch, click_patch:
            self.assertFalse(self.window.offer_autosave_recovery())
        self.assertTrue(crashed.exists())
        exec_patch, click_patch = choose("Discard")
        with exec_patch, click_patch:
            self.assertFalse(self.window.offer_autosave_recovery())
        self.assertFalse(crashed.exists())
        self.assertEqual(find_recoverable(), [])

    def test_files_of_a_running_pyathina_are_not_offered(self) -> None:
        self.autosave.configure(True, 10)
        self.add_data()
        self.autosave.autosave_if_changed()
        self.wait_for_write()
        # Our own session (this pid) is still running.
        self.assertEqual(find_recoverable(), [])

    def test_directory_is_isolated_in_tests(self) -> None:
        self.assertEqual(autosave_directory(), Path(self.dir.name))


if __name__ == "__main__":
    unittest.main()
