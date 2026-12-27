"""Parallel compression, saving with progress and the unsaved marker."""

from __future__ import annotations

import errno
import os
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

import cv2
import h5py
import numpy as np
import xarray as xr
from PyQt6.QtCore import QTimer
from PyQt6.QtTest import QTest

from pyathina import app_experiment_files
import pyathina.project_io as project_io
from pyathina import hdf5_parallel
from pyathina.experiment import Experiment
from pyathina.hdf5_writing import HDF5Output
from pyathina.models import ImageStack
from pyathina.processing import align_stack_multi_roi_translation, align_stack_to_reference
from tests.main_window_case import MainWindowTestCase


def _layers(dtype, shape=(3, 1100, 1000), seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    data = rng.integers(0, 1000, shape).astype(dtype)
    if np.issubdtype(data.dtype, np.floating):
        data[0, :10, :10] = np.nan
    return data


@unittest.skipIf(hdf5_parallel.WORKERS < 2, "needs two cores")
class ParallelHdf5Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "data.h5"

    def test_written_data_reads_identically_with_any_hdf5_reader(self) -> None:
        for dtype in (np.uint16, np.float32, np.int8, bool):
            # Above the parallel threshold even at one byte per value.
            data = _layers(dtype, shape=(5, 1100, 1000))
            with h5py.File(self.path, "w") as h5:
                hdf5_parallel.write_compressed(h5, "data", data)
            with h5py.File(self.path, "r") as h5:
                dataset = h5["data"]
                self.assertEqual(dataset.compression, "gzip")
                self.assertTrue(dataset.shuffle)
                np.testing.assert_array_equal(dataset[()], data)  # plain HDF5
                self.assertIsNotNone(hdf5_parallel._parallel_filters(dataset))
                fast = hdf5_parallel.read_array(dataset)
            self.assertEqual(fast.dtype, data.dtype)
            np.testing.assert_array_equal(fast, data)

    def test_files_with_automatic_chunks_read_identically(self) -> None:
        data = _layers(np.uint16, shape=(5, 777, 1031))
        with h5py.File(self.path, "w") as h5:  # as athina <= 1.0 wrote it
            h5.create_dataset(
                "data", data=data, compression="gzip",
                compression_opts=1, shuffle=True,
            )
        with h5py.File(self.path, "r") as h5:
            np.testing.assert_array_equal(hdf5_parallel.read_array(h5["data"]), data)

    def test_cancel_stops_between_chunks(self) -> None:
        calls = []

        def check() -> None:
            calls.append(1)
            raise InterruptedError

        with h5py.File(self.path, "w") as h5:
            with self.assertRaises(InterruptedError):
                hdf5_parallel.write_compressed(
                    h5, "data", _layers(np.float32, shape=(40, 512, 512)), check=check
                )
        self.assertEqual(len(calls), 1)

    def test_progress_reaches_the_total_and_original_is_read_once(self) -> None:
        experiment = Experiment()
        item = experiment.add_stack(ImageStack(_layers(np.float32), name="s"), name="s")
        reports = []
        project_io.save_experiment_hdf5(
            experiment, self.path, progress=lambda done, total: reports.append((done, total))
        )
        done, total = reports[-1]
        self.assertEqual(done, total)
        self.assertGreaterEqual(total, 2 * item.stack.data.nbytes)
        with patch.object(project_io, "read_array", wraps=project_io.read_array) as read:
            loaded = project_io.load_experiment_hdf5(self.path)
        self.assertEqual(read.call_count, 1)  # the original is a copy
        restored = loaded.items()[0]
        np.testing.assert_array_equal(restored.stack.data, item.stack.data)
        np.testing.assert_array_equal(restored.original_stack.data, item.stack.data)
        self.assertFalse(np.shares_memory(restored.stack.data, restored.original_stack.data))


class _FailingFile:
    """A disk that goes away: from the ``last``-th call on, ``calls`` fail."""

    def __init__(self, file, last: int, calls=("write", "readinto", "truncate")) -> None:
        self._file, self._left, self._calls = file, last, calls

    def __getattr__(self, name):
        def call(*args):
            if name in self._calls:
                self._left -= 1
                if self._left <= 0:
                    raise OSError(errno.EIO, "Input/output error")
            return getattr(self._file, name)(*args)

        return call

    def close(self) -> None:
        self._file.close()
        if "close" in self._calls:
            raise OSError(errno.EIO, "Input/output error")


class FailingDiskTests(unittest.TestCase):
    """A drive pulled out, or filled, while an experiment is saved: HDF5
    ended the program (a segmentation fault) when it closed the file."""

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.path = self.folder / "experiment.h5"
        noise = np.random.default_rng(0).normal(size=(12, 1, 64, 64)).astype(np.float32)
        self.experiment = Experiment()
        for index, image in enumerate(noise):
            self.experiment.add_stack(ImageStack(image, name=f"image {index}"))
        project_io.save_experiment_hdf5(self.experiment, self.path)
        self.saved = self.path.read_bytes()

    def test_the_error_is_told_and_the_old_file_stays(self) -> None:
        calls = ("write", "readinto", "truncate")
        for last, failing in ((1, calls), (2, calls), (90, calls), (400, calls), (0, ("close",))):
            with self.subTest(last=last, failing=failing), patch(
                "pyathina.hdf5_writing.open",
                lambda *args, **kwargs: _FailingFile(open(*args, **kwargs), last, failing),
                create=True,
            ):
                with self.assertRaises(OSError) as told:
                    project_io.save_experiment_hdf5(self.experiment, self.path)
                self.assertEqual(told.exception.errno, errno.EIO)
                # It names the experiment, not the temporary file.
                self.assertEqual(told.exception.filename, str(self.path))
                self.assertEqual(self.path.read_bytes(), self.saved)
                self.assertEqual(list(self.folder.iterdir()), [self.path])
        # The drive is back.
        project_io.save_experiment_hdf5(self.experiment, self.path)
        loaded = project_io.load_experiment_hdf5(self.path)
        for item, before in zip(loaded.items(), self.experiment.items(), strict=True):
            np.testing.assert_array_equal(item.stack.data, before.stack.data)

    def test_what_the_disk_did_not_take_is_read_back(self) -> None:
        rng = np.random.default_rng(1)
        for last in (1, 7, 20, 1000):
            output = HDF5Output(self.folder / f"{last}.tmp", self.path)
            output._file = _FailingFile(output._file, last, ("write",))
            model = bytearray(4000)
            for _ in range(60):
                start, size = int(rng.integers(0, 3000)), int(rng.integers(1, 900))
                output.seek(start)
                if rng.random() < 0.6:
                    data = rng.bytes(size)
                    self.assertEqual(output.write(memoryview(data)), size)
                    model[start : start + size] = data
                else:
                    got = bytearray(b"x" * size)
                    output.readinto(got)
                    self.assertEqual(got, model[start : start + size])
            if last > 60:
                output.__exit__()
            else:
                with self.assertRaises(OSError):
                    output.__exit__()

    def test_a_file_that_cannot_be_made_has_the_name_the_user_knows(self) -> None:
        # In a folder without rights the message named a hidden file.
        with self.assertRaises(OSError) as refused:
            HDF5Output(self.folder / "no folder" / ".experiment.h5.5ad0a1c1.tmp", self.path)
        self.assertEqual(refused.exception.filename, str(self.path))

    @unittest.skipIf(os.name == "nt", "Windows has no limit for a file's size")
    def test_athina_outlives_a_disk_that_takes_half_of_the_file(self) -> None:
        """In a process of its own, which HDF5 used to end."""
        code = (
            "import resource, sys; from pathlib import Path\n"
            "from pyathina.project_io import load_experiment_hdf5, save_experiment_hdf5\n"
            "path = Path(sys.argv[1]); experiment = load_experiment_hdf5(path)\n"
            "half = path.stat().st_size // 2\n"
            "resource.setrlimit(resource.RLIMIT_FSIZE, (half, resource.RLIM_INFINITY))\n"
            "try: save_experiment_hdf5(experiment, path)\n"
            "except OSError as error: print(error.filename == str(path), error.strerror)\n"
        )
        run = subprocess.run(
            [sys.executable, "-c", code, str(self.path)],
            capture_output=True, text=True, encoding="utf-8",
        )
        self.assertEqual((run.returncode, run.stdout.split()[:1]), (0, ["True"]), run.stderr[-500:])
        self.assertEqual(self.path.read_bytes(), self.saved)


class FreeSpaceTests(unittest.TestCase):
    """A file that does not fit on its disk is not started."""

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.path = self.folder / "experiment.h5"
        self.experiment = Experiment()
        # 21 MB, and as much again in the original, that compress to 0.1 MB.
        self.item = self.experiment.add_stack(
            ImageStack(np.full((20, 512, 512), 7.0, dtype=np.float32), name="flat")
        )

    def save(self, free: float, *, total: float = 1e12):
        with patch.object(
            project_io.shutil, "disk_usage", return_value=(total, total - free, free)
        ) as asked:
            project_io.save_experiment_hdf5(self.experiment, self.path)
        asked.assert_called_once_with(self.folder)

    def test_a_file_that_does_not_fit_is_not_started(self) -> None:
        self.path.write_bytes(b"the file saved before")
        with self.assertRaises(OSError) as refused:
            self.save(free=40e6)
        self.assertEqual(
            str(refused.exception),
            f"There is not enough free space in {self.folder} to save the "
            # 0.1 MB of data, and 47 MB for what comes with 42 MB of them.
            "experiment: it needs 47 MB, and 40 MB is free.",
        )
        self.assertEqual(self.path.read_bytes(), b"the file saved before")
        self.assertEqual(list(self.folder.iterdir()), [self.path])

    def test_room_for_the_experiment_itself_is_enough(self) -> None:
        # The part for other programs was counted, for the recovery copy too, which has none.
        self.experiment.remove(self.item.item_id)
        for number in range(200):
            self.experiment.add_stack(ImageStack(np.zeros((1, 2, 2), np.float32)), name=f"Fe {number}")
        self.experiment.add_notebook("Log", pictures={"a.png": b"\x89PNG" + bytes(3_000_000)})
        # 5 MB, 25 kB for each dataset and twice the 4 MB of the picture as text.
        with patch.object(project_io.shutil, "disk_usage", return_value=(1e12, 1e12, 19e6)):
            for nexus in (True, False):
                with self.subTest(nexus=nexus):
                    project_io.save_experiment_hdf5(self.experiment, self.path, nexus=nexus)
        with self.assertRaises(OSError):
            self.save(free=9e6)

    def test_a_file_that_fits_once_compressed_is_saved(self) -> None:
        # The data alone, not compressed, take 42 MB, and more with the rest.
        self.save(free=48e6)
        loaded = project_io.load_experiment_hdf5(self.path).items()[0]
        np.testing.assert_array_equal(loaded.stack.data, self.item.stack.data)
        # Values that do not compress: 21 MB, and the original's 0.1 MB.
        noise = np.random.default_rng(0).integers(0, 2**32, (20, 512, 512), dtype=np.uint32)
        self.experiment.update_stack(self.item.item_id, ImageStack(noise, name="flat"))
        with self.assertRaisesRegex(OSError, "needs 71 MB, and 48 MB is free"):
            self.save(free=48e6)

    def test_a_disk_that_does_not_tell_its_free_space(self) -> None:
        self.save(free=0, total=0)
        self.assertTrue(self.path.is_file())


class SaveFeedbackTests(MainWindowTestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        super().setUp()
        self.window._suppress_close_save_prompt = True
        self.window.show()
        self.item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 16, 16)), name="a")
        )

    def path(self, name="experiment.h5") -> Path:
        return Path(self.directory.name) / name

    def test_unsaved_changes_are_marked(self) -> None:
        self.assertTrue(self._wait_until(self.window.isWindowModified))
        self.assertTrue(self.window.save_experiment_file(self.path()))
        QTest.qWait(400)
        self.assertFalse(self.window.isWindowModified())
        self.assertTrue(self.window.windowTitle().endswith("[*]"))
        self.window.open_experiment_file(self.path(), confirm_unsaved=False)
        QTest.qWait(400)
        self.assertFalse(self.window.isWindowModified())
        self.assertTrue(self._wait_until(lambda: not self.window._windows_settle_timer.isActive()))
        self.window.display_experiment_item(self.item_id)
        QTest.qWait(50)
        self.window.stack_display_windows[self.item_id].resize(500, 420)
        self.assertTrue(self._wait_until(self.window.isWindowModified))

    def test_all_chunks_and_the_drift_reference_are_marked(self) -> None:
        # Both are kept in the file; the title bar said that all was saved,
        # and after All chunks quitting did not ask.
        window = self.window
        item_id = window.add_stack_to_experiment(ImageStack(np.zeros((2, 3, 16, 16)), name="Fe"))
        window.display_experiment_item(item_id)
        window._set_active_window(item_id)
        window.set_manual_drift_enabled(True)

        def looked_at() -> bool:
            return not (window._windows_settle_timer.isActive() or window._modified_timer.isActive())

        for name, change in (
            ("All chunks", window.stack_display_windows[item_id].btn_all_chunks.click),
            ("global reference", window.processing.btn_save_global_reference.click),
        ):
            with self.subTest(name):
                self.assertTrue(window.save_experiment_file(self.path()))
                self.assertTrue(self._wait_until(looked_at))
                self.assertFalse(window.isWindowModified())
                change()
                self.assertTrue(self._wait_until(looked_at))
                self.assertTrue(window.isWindowModified())
                self.assertTrue(window._experiment_has_unsaved_changes())

    def test_slow_save_shows_progress_and_holds_quitting(self) -> None:
        real = app_experiment_files.save_experiment_hdf5
        seen = {}

        def slow(snapshot, target, *, progress=None):
            for step in range(8):
                time.sleep(0.1)
                progress(step + 1, 8)
            return real(snapshot, target, progress=progress)

        def look() -> None:
            dialogs = [
                w for w in self.app.topLevelWidgets()
                if type(w).__name__ == "SaveProgressDialog" and w.isVisible()
            ]
            seen["dialog"] = bool(dialogs)
            for dialog in dialogs:
                dialog.reject()
                dialog.close()
                seen["closable"] = not dialog.isVisible()
            seen["quit"] = self.window.close()
            seen["second save"] = self.window.save_experiment_file(self.path("b.h5"))

        QTimer.singleShot(700, look)
        with patch.object(app_experiment_files, "save_experiment_hdf5", slow):
            self.assertTrue(self.window.save_experiment_file(self.path()))
        self.assertEqual(
            seen, {"dialog": True, "closable": False, "quit": False, "second save": False}
        )
        self.assertFalse(self.window._saving)
        self.assertFalse(self.path("b.h5").exists())

    def test_save_as_keeps_a_name_with_a_dot(self) -> None:
        # "Sample 2.1" was saved as "Sample 2.h5", over the file of that name.
        other = self.path("Sample 2.h5")
        other.write_bytes(b"another experiment")
        typed = str(self.path("Sample 2.1"))
        with patch(
            "PyQt6.QtWidgets.QFileDialog.getSaveFileName", return_value=(typed, "")
        ), patch("pyathina.app_experiment_files.ask_replace_file", return_value=False) as asked:
            self.assertTrue(self.window.save_experiment_as_dialog())
            asked.assert_not_called()
            saved = self.path("Sample 2.1.h5")
            self.assertEqual(self.window.project_path, saved.resolve())
            # There now; the dialog asked about "Sample 2.1", if at all.
            before = saved.read_bytes()
            self.window._mark_experiment_dirty("add_stack")
            self.assertFalse(self.window.save_experiment_as_dialog())
            self.assertEqual(asked.call_args.args[1], saved)
            self.assertEqual(saved.read_bytes(), before)
            asked.return_value = True
            self.assertTrue(self.window.save_experiment_as_dialog())
        with patch(  # of a whole name the dialog has asked itself
            "PyQt6.QtWidgets.QFileDialog.getSaveFileName", return_value=(str(saved), "")
        ), patch("pyathina.app_experiment_files.ask_replace_file") as asked:
            self.assertTrue(self.window.save_experiment_as_dialog())
            asked.assert_not_called()
        self.assertEqual(other.read_bytes(), b"another experiment")

    def test_a_full_disk_is_told_before_saving(self) -> None:
        self.window.save_experiment_file(self.path())
        before = self.path().read_bytes()
        self.window._mark_experiment_dirty("add_stack")
        with patch.object(
            project_io.shutil, "disk_usage", return_value=(1e9, 1e9, 1e5)
        ), patch("PyQt6.QtWidgets.QMessageBox.critical") as box:
            self.assertFalse(self.window.save_experiment_file(self.path()))
        self.assertIn("not enough free space", box.call_args.args[2])
        self.assertEqual(self.path().read_bytes(), before)
        self.assertTrue(self.window._experiment_data_dirty)

    def test_a_file_open_in_another_program_on_windows_is_told_so(self) -> None:
        for code, told in ((5, True), (32, True), (None, False)):
            refused = PermissionError("[WinError 5] Access is denied")
            refused.winerror = code
            with self.subTest(code), patch.object(
                app_experiment_files, "save_experiment_hdf5", side_effect=refused
            ), patch("PyQt6.QtWidgets.QMessageBox.critical") as box, self.assertLogs("pyathina", "ERROR"):
                self.assertFalse(self.window.save_experiment_file(self.path()))
            text = box.call_args.args[2]
            self.assertIn("Access is denied", text)
            self.assertEqual("open in another program" in text, told)

    def test_changes_made_while_saving_stay_unsaved(self) -> None:
        real = app_experiment_files.save_experiment_hdf5

        def slow(snapshot, target, *, progress=None):
            time.sleep(0.4)
            return real(snapshot, target, progress=progress)

        QTimer.singleShot(100, lambda: self.window._mark_experiment_dirty("add_stack"))
        with patch.object(app_experiment_files, "save_experiment_hdf5", slow):
            self.assertTrue(self.window.save_experiment_file(self.path()))
        self.assertTrue(self.window._experiment_data_dirty)

    def test_fingerprint_sees_a_single_changed_value(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((40, 512, 512), dtype=np.float32), name="big")
        )
        before = self.window._experiment_fingerprint()
        self.assertEqual(self.window._experiment_fingerprint(), before)
        self.window.experiment.get(item_id).stack.data[39, 511, 511] = 1.0
        self.assertNotEqual(self.window._experiment_fingerprint(), before)

    def test_the_metadata_is_read_through_once_or_twice(self) -> None:
        # Five times at Save and six at Open: with 300 datasets, most of the time.
        window = self.window
        item_id = window.add_stack_to_experiment(ImageStack(np.zeros((2, 4, 5)), name="Fe"))
        read = []

        def counted(value):
            if isinstance(value, tuple) and value and value[0] == item_id:
                read.append(value)
            return project_io._json_value(value)

        with patch("pyathina.app_unsaved_changes._json_value", counted):
            self.assertTrue(window.save_experiment_file(self.path()))
            self.assertEqual(len(read), 2)  # before writing, and whether it is still so
            self.assertFalse(window.isWindowModified())
            self.assertFalse(window.autosave.autosave_if_changed())  # nothing new to copy
            read.clear()
            self.assertTrue(window.open_experiment_file(self.path()))
            self.assertEqual(len(read), 2)  # of the one that goes, and of the one opened
            window._windows_settle_timer.stop()
            window._windows_settle_begun, window._windows_settle_times = time.monotonic(), 1
            read.clear()
            window._windows_have_settled()
            self.assertEqual(len(read), 1)
            self.assertFalse(window.autosave.autosave_if_changed())
        self.assertFalse(window._experiment_has_unsaved_changes())

    def test_every_part_of_a_dataset_counts(self) -> None:
        window = self.window
        stack = ImageStack(np.zeros((2, 4, 5)), name="Fe")
        item = window.experiment.get(window.add_stack_to_experiment(stack))
        window.experiment.add_profile(xr.DataArray(np.zeros(3), dims="x", coords={"x": [0.0, 1.0, 2.0]}), name="Co", kind="line_profile")
        profile = window.experiment.items()[-1].profile
        array = item.stack.data_array

        def put(target, value):
            target[...] = value

        for name, change, in_light in (
            ("metadata", lambda: item.metadata.update(note="a"), True),
            ("All chunks", lambda: setattr(item, "all_chunks", True), True),
            ("attribute", lambda: array.attrs.update(comment="b"), True),
            ("attribute of an axis", lambda: array.coords["x"].attrs.update(note="a"), True),
            ("profile's attribute", lambda: profile.attrs.update(note="a"), True),
            ("values", lambda: put(array.values, 1.0), False),
            ("profile's values", lambda: put(profile.values, 1.0), False),
            ("backup", lambda: setattr(item, "original_stack", ImageStack(np.zeros((2, 4, 5)), name="before")), True),
            ("backup's values", lambda: put(item.original_stack.data, 1.0), False),
            ("axis", lambda: item.stack.data_array.__setitem__("x", ("x", np.arange(5) + 7.0)), None),
        ):
            with self.subTest(name):
                light, whole = window._experiment_light_fingerprint(), window._experiment_fingerprint()
                change()
                self.assertNotEqual(window._experiment_fingerprint(), whole)
                if in_light is not None:
                    self.assertEqual(window._experiment_light_fingerprint() != light, in_light)


class AlignmentThreadSettingTests(unittest.TestCase):
    def test_drift_correction_restores_the_opencv_threads(self) -> None:
        stack = np.random.default_rng(0).random((4, 64, 64)).astype(np.float32)
        previous = cv2.getNumThreads()
        self.addCleanup(cv2.setNumThreads, previous)
        cv2.setNumThreads(3)
        expected = cv2.getNumThreads()
        align_stack_to_reference(stack, num_workers=2)
        self.assertEqual(cv2.getNumThreads(), expected)
        align_stack_multi_roi_translation(stack, [(8, 40, 8, 40)], num_workers=2)
        self.assertEqual(cv2.getNumThreads(), expected)
        align_stack_multi_roi_translation(stack, [(8, 40, 8, 40)], num_workers=1)
        self.assertEqual(cv2.getNumThreads(), expected)


if __name__ == "__main__":
    unittest.main()
