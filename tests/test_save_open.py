"""Parallel compression, saving with progress and the unsaved marker."""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyAthina.settings import use_isolated_settings

use_isolated_settings()

import cv2
import h5py
import numpy as np
from PyQt6 import sip
from PyQt6.QtCore import QEvent, QTimer
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

import pyAthina.app as app_module
import pyAthina.project_io as project_io
from pyAthina import hdf5_parallel
from pyAthina.app import MainWindow
from pyAthina.experiment import Experiment
from pyAthina.models import ImageStack
from pyAthina.processing import align_stack_multi_roi_translation, align_stack_to_reference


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
        with h5py.File(self.path, "w") as h5:  # as pyAthina <= 1.0 wrote it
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
        self.assertEqual(total, 2 * item.stack.data.nbytes)
        with patch.object(project_io, "read_array", wraps=project_io.read_array) as read:
            loaded = project_io.load_experiment_hdf5(self.path)
        self.assertEqual(read.call_count, 1)  # the original is a copy
        restored = loaded.items()[0]
        np.testing.assert_array_equal(restored.stack.data, item.stack.data)
        np.testing.assert_array_equal(restored.original_stack.data, item.stack.data)
        self.assertFalse(np.shares_memory(restored.stack.data, restored.original_stack.data))


class SaveFeedbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.window = MainWindow()
        self.window._suppress_close_save_prompt = True
        self.addCleanup(self._dispose)
        self.window.show()
        self.item_id = self.window.add_stack_to_experiment(
            ImageStack(np.zeros((2, 16, 16)), name="a")
        )

    def _dispose(self) -> None:
        if not sip.isdeleted(self.window):
            self.window.close()
            self.window.deleteLater()
            QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def path(self, name="experiment.h5") -> Path:
        return Path(self.directory.name) / name

    def test_unsaved_changes_are_marked(self) -> None:
        QTest.qWait(400)
        self.assertTrue(self.window.isWindowModified())
        self.assertTrue(self.window.save_experiment_file(self.path()))
        QTest.qWait(400)
        self.assertFalse(self.window.isWindowModified())
        self.assertTrue(self.window.windowTitle().endswith("[*]"))
        self.window.open_experiment_file(self.path(), confirm_unsaved=False)
        QTest.qWait(400)
        self.assertFalse(self.window.isWindowModified())
        self.window.display_experiment_item(self.item_id)
        QTest.qWait(50)
        self.window.stack_display_windows[self.item_id].resize(500, 420)
        QTest.qWait(400)
        self.assertTrue(self.window.isWindowModified())

    def test_slow_save_shows_progress_and_holds_quitting(self) -> None:
        real = app_module.save_experiment_hdf5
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
        with patch.object(app_module, "save_experiment_hdf5", slow):
            self.assertTrue(self.window.save_experiment_file(self.path()))
        self.assertEqual(
            seen, {"dialog": True, "closable": False, "quit": False, "second save": False}
        )
        self.assertFalse(self.window._saving)
        self.assertFalse(self.path("b.h5").exists())

    def test_changes_made_while_saving_stay_unsaved(self) -> None:
        real = app_module.save_experiment_hdf5

        def slow(snapshot, target, *, progress=None):
            time.sleep(0.4)
            return real(snapshot, target, progress=progress)

        QTimer.singleShot(100, lambda: self.window._mark_experiment_dirty("add_stack"))
        with patch.object(app_module, "save_experiment_hdf5", slow):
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
