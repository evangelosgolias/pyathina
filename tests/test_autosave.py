from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import types
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import h5py
import numpy as np
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QMessageBox

from pyathina.app import MainWindow
from pyathina.autosave import _machine, autosave_directory, find_recoverable
from pyathina.models import ImageStack
from pyathina.preferences import Preferences
from pyathina.project_io import load_experiment_hdf5, save_experiment_hdf5
from tests.main_window_case import MainWindowTestCase
from tests.nexus_rules import broken_rules
from tests.qt_cleanup import dispose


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


class AutosaveTests(MainWindowTestCase):
    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        env = patch.dict(os.environ, {"PYATHINA_AUTOSAVE_DIR": self.dir.name})
        env.start()
        self.addCleanup(env.stop)
        super().setUp()
        self.window._suppress_close_save_prompt = True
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

    def test_folders_and_notes_alone_are_copied_too(self) -> None:
        # Without a dataset autosave made no copy, though athina asked about
        # the changes when it closed; a new experiment needs none.
        self.autosave.configure(True, 10)
        self.assertFalse(self.autosave.autosave_if_changed())
        folder = self.window.experiment.create_folder("Plan")
        self.window.save_folder_note(folder.folder_id, "Fe first, then Co")
        self.assertTrue(self.window._experiment_has_unsaved_changes())
        self.assertTrue(self.autosave.autosave_if_changed())
        self.wait_for_write()
        copy = load_experiment_hdf5(self.autosave.recovery_path())
        self.assertEqual([one.note for one in copy.folders() if one.name == "Plan"], ["Fe first, then Co"])
        self.assertFalse(self.autosave.autosave_if_changed())  # nothing new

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
        with h5py.File(path) as h5:  # for athina only: without the NeXus part
            self.assertNotIn("entry", h5)
        recovered = load_experiment_hdf5(path)
        np.testing.assert_array_equal(
            recovered.get(item_id).stack.data,
            self.window.experiment.get(item_id).stack.data,
        )
        info = json.loads(path.with_suffix(".json").read_text())
        self.assertEqual(info["pid"], os.getpid())
        self.assertIsNone(info["project_path"])
        if os.name != "nt":  # the copy is for nobody else
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)

        self.assertFalse(self.autosave.autosave_if_changed())  # nothing new
        self.add_data("second")
        self.assertTrue(self.autosave.autosave_if_changed())
        self.wait_for_write()

        project = Path(self.dir.name) / "project" / "mine.h5"
        self.assertTrue(self.window.save_experiment_file(project))
        with h5py.File(project) as h5:
            self.assertEqual(broken_rules(h5), [])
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
        self.addCleanup(dispose, fresh)
        exec_patch, click_patch = choose("Recover")
        with exec_patch, click_patch:
            self.assertTrue(fresh.offer_autosave_recovery())
        names = [item.name for item in fresh.experiment.items()]
        self.assertIn("lost work", names)
        self.assertEqual(fresh.project_path, Path(original))  # not the recovery file
        self.assertTrue(fresh._experiment_has_unsaved_changes())
        self.assertFalse(crashed.exists())  # adopted by the new session
        self.assertTrue(fresh.autosave.recovery_path().exists())
        # In use now: another athina started meanwhile was offered it.
        self.assertEqual(find_recoverable(), [])
        info = json.loads(fresh.autosave.recovery_path().with_suffix(".json").read_text())
        self.assertEqual((info["pid"], info["name"]), (os.getpid(), "lost.h5"))
        self.assertNotIn(str(crashed), [str(p) for p in fresh._recent_experiment_paths])

    def _question(self) -> tuple[str, str]:
        """What the offer says, and its default button."""
        asked = []

        def read(box) -> int:
            asked.append((box.text(), box.defaultButton().text()))
            return 0

        with patch.object(QMessageBox, "exec", read), choose("Later")[1]:
            self.assertFalse(self.window.offer_autosave_recovery())
        (question,) = asked
        return question

    def test_an_experiment_saved_after_its_copy_is_newer(self) -> None:
        # Put off with Later, and the experiment saved since, here or on
        # another computer: Recover and Save replaced it by the older copy.
        original = Path(self.dir.name) / "work" / "lost.h5"
        original.parent.mkdir()
        original.write_bytes(b"")
        self._leftover(str(original))  # a copy of 2026-11-28 10:00 UTC
        for hours, newer in ((-1, False), (30, True)):
            saved = datetime(2026, 11, 28, 10, tzinfo=timezone.utc) + timedelta(hours=hours)
            os.utime(original, (saved.timestamp(),) * 2)
            text, default = self._question()
            when = saved.astimezone().strftime("%Y-%m-%d %H:%M")
            self.assertEqual(f"lost.h5 itself was saved after that, on {when}" in text, newer)
            self.assertEqual(default, "Later" if newer else "Recover")

    def test_a_later_date_alone_does_not_make_the_experiment_newer(self) -> None:
        # The clock of a server that is ahead, or a copy that keeps no dates:
        # the copy with the unsaved work was called the older one.
        original = Path(self.dir.name) / "work" / "lost.h5"
        self.add_data("saved")
        self.assertTrue(self.window.save_experiment_file(original))
        seen = self.window._project_version_note()
        note = self._leftover(str(original)).with_suffix(".json")
        info = json.loads(note.read_text(encoding="utf-8"))
        note.write_text(json.dumps({**info, "project_seen": seen}), encoding="utf-8")
        later = datetime(2026, 11, 28, 11, tzinfo=timezone.utc).timestamp()
        os.utime(original, (later, later))
        text, default = self._question()
        self.assertNotIn("older", text)
        self.assertEqual(default, "Recover")
        # Another athina did save it since.
        save_experiment_hdf5(load_experiment_hdf5(original), original)
        os.utime(original, (later, later))
        text, default = self._question()
        self.assertIn("lost.h5 itself was saved after that", text)
        self.assertEqual(default, "Later")

    def test_a_copy_made_on_another_computer(self) -> None:
        # Two computers with one home folder: whether athina still runs on
        # the other can not be seen here.
        crashed = self._leftover(None)
        self.assertNotIn("computer", self._question()[0])
        note = crashed.with_suffix(".json")
        info = json.loads(note.read_text())
        self.assertEqual(self.autosave._owner()["machine"], _machine())
        info.update(self.autosave._owner(), machine="another", computer="beamline-7")
        note.write_text(json.dumps(info))
        text, default = self._question()
        self.assertIn("made on the computer beamline-7", text)
        self.assertEqual(default, "Later")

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

    # ---------------------------------------------------- review fixes (1.0)
    def test_memory_check_counts_separate_original_copies(self) -> None:
        self.autosave.configure(True, 10)
        item_id = self.add_data()
        item = self.window.experiment.get(item_id)
        # Processing leaves the original as a separate copy; a snapshot
        # copies both.
        self.window.experiment.update_stack(
            item_id, item.stack.copy(deep=True), update_name=False
        )
        stack_only = item.stack.data.nbytes
        self.assertEqual(
            self.autosave.snapshot_nbytes(self.window.experiment), 2 * stack_only
        )
        skipped = []
        self.autosave.skipped.connect(skipped.append)
        memory = types.SimpleNamespace(available=3 * stack_only)
        with patch("psutil.virtual_memory", return_value=memory):
            self.assertFalse(self.autosave.autosave_if_changed())
        self.assertIn("memory", skipped[-1])

    def test_low_disk_space_skips_the_copy(self) -> None:
        self.autosave.configure(True, 10)
        self.add_data()
        skipped = []
        self.autosave.skipped.connect(skipped.append)
        usage = types.SimpleNamespace(total=10_000, used=9_000, free=1_000)
        with patch("pyathina.autosave.shutil.disk_usage", return_value=usage):
            self.assertFalse(self.autosave.autosave_if_changed())
        self.assertIn("disk space", skipped[-1])
        self.assertFalse(self.autosave.recovery_path().exists())

    def test_no_memory_for_the_copy_is_told_and_tried_again(self) -> None:
        # Python may give this error without a text: nothing was said, and no
        # copy was made until the next change.
        self.autosave.enabled = True
        self.add_data()
        failed = []
        self.autosave.failed.connect(failed.append)
        with patch("pyathina.autosave.save_experiment_hdf5", side_effect=MemoryError):
            self.assertTrue(self.autosave.autosave_if_changed())
            self.autosave.wait()
            self.assertTrue(self._wait_until(lambda: bool(failed)))
        self.assertEqual(failed, ["Autosave failed: MemoryError"])
        self.assertTrue(self.autosave.autosave_if_changed())
        self.wait_for_write()
        self.assertTrue(self.autosave.recovery_path().exists())

    def test_saving_during_a_write_drops_that_copy_without_waiting(self) -> None:
        from pyathina import autosave as autosave_module

        self.autosave.configure(True, 10)
        self.add_data()
        started, release = threading.Event(), threading.Event()
        real_save = autosave_module.save_experiment_hdf5

        def slow_save(snapshot, path, *, cancelled=None, nexus=True):
            started.set()
            release.wait(10)
            return real_save(snapshot, path, cancelled=cancelled, nexus=nexus)

        with patch.object(autosave_module, "save_experiment_hdf5", slow_save):
            self.assertTrue(self.autosave.autosave_if_changed())
            self.assertTrue(started.wait(10))
            project = Path(self.dir.name) / "project" / "mine.h5"
            begin = time.perf_counter()
            self.assertTrue(self.window.save_experiment_file(project))
            self.assertLess(time.perf_counter() - begin, 5)  # did not wait
            release.set()
            self.wait_for_write()
        leftovers = [p.name for p in Path(self.dir.name).iterdir() if p.is_file()]
        self.assertEqual(leftovers, [])  # no recovery file, no partial files

    def test_cancelled_save_leaves_no_files(self) -> None:
        from pyathina.project_io import save_experiment_hdf5

        self.add_data()
        target = Path(self.dir.name) / "out.h5"
        with self.assertRaises(InterruptedError):
            save_experiment_hdf5(self.window.experiment, target, cancelled=lambda: True)
        self.assertEqual(os.listdir(self.dir.name), [])

    def test_stale_partial_files_are_removed(self) -> None:
        from pyathina.autosave import remove_stale_partial_files

        directory = Path(self.dir.name)
        old = [directory / "abc.h5.partial", directory / ".abc.h5.partial.x1.tmp"]
        fresh = directory / "def.h5.partial"
        for path in (*old, fresh):
            path.write_text("x")
        two_hours_ago = time.time() - 7200
        for path in old:
            os.utime(path, (two_hours_ago, two_hours_ago))
        removed = remove_stale_partial_files(directory)
        self.assertEqual(sorted(p.name for p in removed), sorted(p.name for p in old))
        self.assertTrue(fresh.exists())  # may still be written

    def test_reused_pid_does_not_hide_a_crashed_copy(self) -> None:
        crashed = self._leftover(None)
        info_path = crashed.with_suffix(".json")
        info = json.loads(info_path.read_text())
        # Same pid as this session, but another (earlier) process.
        info.update(pid=os.getpid(), process_started=1.0)
        info_path.write_text(json.dumps(info))
        self.assertEqual([entry["path"] for entry in find_recoverable()], [crashed])

    def test_no_new_copy_after_saving_until_something_changes(self) -> None:
        self.autosave.configure(True, 10)
        self.add_data()
        project = Path(self.dir.name) / "project" / "mine.h5"
        self.assertTrue(self.window.save_experiment_file(project))
        self.assertFalse(self.autosave.autosave_if_changed())
        self.add_data("more")
        self.assertTrue(self.autosave.autosave_if_changed())
        self.wait_for_write()


if __name__ == "__main__":
    unittest.main()
