"""Tests of the experiment as a file, through the main window."""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import h5py
import numpy as np
from PyQt6.QtGui import QCloseEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QMessageBox

from pyathina.experiment import USER_NOTE_METADATA_KEY, Experiment
from pyathina.models import ImageStack
from pyathina.project_io import load_experiment_hdf5, save_experiment_hdf5
from tests.main_window_case import MainWindowTestCase


class ExperimentFileTests(MainWindowTestCase):
    """The experiment as a file: save, open, revert, new, recent
    experiments, and what counts as an unsaved change."""

    def test_recent_experiment_menu_keeps_ten_existing_h5_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = [
                Path(directory) / f"experiment_{index}.h5"
                for index in range(12)
            ]
            for path in paths:
                path.touch()
                self.window._remember_recent_experiment(path)
            self.assertEqual(len(self.window._recent_experiment_paths), 10)
            self.assertEqual(
                self.window._recent_experiment_paths[0],
                str(paths[-1].resolve()),
            )
            self.window._remember_recent_experiment(paths[5])
            self.assertEqual(len(self.window._recent_experiment_paths), 10)
            self.assertEqual(
                self.window._recent_experiment_paths[0],
                str(paths[5].resolve()),
            )
            self.window._rebuild_recent_experiments_menu()
            actions = self.window.recent_experiments_menu.actions()
            self.assertIn("experiment_5.h5", actions[0].text())
            self.assertEqual(actions[0].toolTip(), str(paths[5].resolve()))
            paths[5].unlink()
            self.window._rebuild_recent_experiments_menu()
            self.assertNotIn(
                str(paths[5].resolve()),
                self.window._recent_experiment_paths,
            )

    def test_folder_note_counts_as_an_unsaved_change(self) -> None:
        folder = self.window.experiment.create_folder("Sample A")
        before = self.window._experiment_fingerprint(include_arrays=False)
        self.window.experiment.set_folder_note(folder.folder_id, "annealed")
        self.assertNotEqual(
            before, self.window._experiment_fingerprint(include_arrays=False)
        )

    def test_main_window_saves_and_reopens_experiment(self) -> None:
        folder = self.window.experiment.create_folder("Saved")
        self.window.set_current_data_folder(folder.folder_id)
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((2, 8, 9)), name="stored")
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "project.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.window.experiment.remove(item_id)
            with patch.object(
                self.window,
                "_confirm_replace_experiment_with_unsaved_changes",
                return_value=True,
            ) as confirm:
                self.assertTrue(self.window.open_experiment_file(path))
            confirm.assert_called_once_with("reloading this experiment")

        restored = self.window.experiment.get(item_id)
        self.assertIsNotNone(restored)
        self.assertEqual(restored.parent_id, folder.folder_id)
        np.testing.assert_array_equal(restored.stack.data, 1.0)
        self.assertEqual(self.window.project_path.name, "project.h5")

    def test_open_experiment_cancel_keeps_unsaved_work(self) -> None:
        current_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((1, 3, 4)), name="keep-me")
        )
        target = Experiment()
        target_item = target.add_stack(
            ImageStack(np.zeros((1, 3, 4)), name="target")
        )
        target_id = target_item.item_id

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "target.h5"
            save_experiment_hdf5(target, path)
            with patch.object(
                self.window,
                "_confirm_replace_experiment_with_unsaved_changes",
                return_value=False,
            ) as confirm:
                self.assertFalse(self.window.open_experiment_file(path))

        confirm.assert_called_once_with("opening another experiment")
        self.assertIsNotNone(self.window.experiment.get(current_id))
        self.assertIsNone(self.window.experiment.get(target_id))
        self.assertIsNone(self.window.project_path)

    def test_open_recent_cancel_keeps_recent_entry_and_unsaved_work(
        self,
    ) -> None:
        current_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((1, 3, 4)), name="recent-keep")
        )
        target = Experiment()
        target.add_stack(ImageStack(np.zeros((1, 3, 4)), name="recent-target"))

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "recent.h5"
            save_experiment_hdf5(target, path)
            self.window._remember_recent_experiment(path)
            recent_path = str(path.resolve())
            with (
                patch.object(
                    self.window,
                    "_confirm_replace_experiment_with_unsaved_changes",
                    return_value=False,
                ) as confirm,
                patch.object(
                    self.window,
                    "open_experiment_file",
                    wraps=self.window.open_experiment_file,
                ) as open_file,
            ):
                self.window._open_recent_experiment(str(path))

            confirm.assert_called_once_with("opening another experiment")
            open_file.assert_not_called()
            self.assertIn(recent_path, self.window._recent_experiment_paths)

        self.assertIsNotNone(self.window.experiment.get(current_id))
        self.assertIsNone(self.window.project_path)

    def test_open_recent_same_experiment_cancel_keeps_unsaved_work(
        self,
    ) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((1, 3, 4)), name="saved")
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "same.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            unsaved_id = self.window.add_stack_to_experiment(
                ImageStack(2.0 * np.ones((1, 3, 4)), name="unsaved")
            )
            with (
                patch.object(
                    self.window,
                    "_confirm_replace_experiment_with_unsaved_changes",
                    return_value=False,
                ) as confirm,
                patch.object(
                    self.window,
                    "open_experiment_file",
                    wraps=self.window.open_experiment_file,
                ) as open_file,
            ):
                self.window._open_recent_experiment(str(path))

        confirm.assert_called_once_with("reloading this experiment")
        open_file.assert_not_called()
        self.assertIsNotNone(self.window.experiment.get(item_id))
        self.assertIsNotNone(self.window.experiment.get(unsaved_id))
        self.assertTrue(self.window._experiment_has_unsaved_changes())

    def test_unsaved_experiment_changes_cancel_main_window_close(
        self,
    ) -> None:
        self.assertFalse(self.window._experiment_has_unsaved_changes())
        self.window.add_stack_to_experiment(
            ImageStack(np.ones((1, 3, 4)), name="unsaved")
        )
        self.assertTrue(self.window._experiment_has_unsaved_changes())
        event = QCloseEvent()
        with (
            patch.object(
                self.window,
                "_confirm_close_with_unsaved_changes",
                return_value=False,
            ) as confirm,
            patch.object(self.window, "_close_data_windows") as close_data,
        ):
            self.window.closeEvent(event)

        confirm.assert_called_once()
        close_data.assert_not_called()
        self.assertFalse(event.isAccepted())

    def test_successful_save_resets_unsaved_experiment_state(self) -> None:
        self.window.add_stack_to_experiment(
            ImageStack(np.ones((1, 3, 4)), name="save-state")
        )
        self.assertTrue(self.window._experiment_has_unsaved_changes())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "saved-state.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertFalse(self.window._experiment_has_unsaved_changes())
            self.window.experiment.create_folder("After save")
        self.assertTrue(self.window._experiment_has_unsaved_changes())

    def test_a_typed_note_is_kept_with_the_experiment(self) -> None:
        window = self.window
        item_id = window.add_stack_to_experiment(ImageStack(np.ones((1, 3, 4)), name="scan"))
        folder = window.experiment.create_folder("Sample A")
        window.show_item_metadata(item_id)
        window.show_folder_note(folder.folder_id)
        note = window.metadata_windows[item_id]
        folder_note = window.folder_note_windows[folder.folder_id]

        def stored(experiment) -> tuple[str, str]:
            [item] = experiment.items()
            [_root, other] = experiment.folders()
            return item.metadata.get(USER_NOTE_METADATA_KEY, {}).get("text", ""), other.note

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "notes.h5"
            self.assertTrue(window.save_experiment_file(path))
            self.assertFalse(window._experiment_has_unsaved_changes())
            folder_note.note_edit.setPlainText("  ")  # blank: no note
            self.assertFalse(window._experiment_has_unsaved_changes())

            note.note_edit.setPlainText("spot 3 is dirt")
            self.assertTrue(window._experiment_has_unsaved_changes())
            folder_note.note_edit.setPlainText("annealed at 600 K")
            # New, Open and Quit ask their question; cancelled, all stays.
            with patch.object(window, "_confirm_unsaved_experiment_changes", return_value=False) as asked:
                window.create_new_experiment()
                self.assertFalse(window.open_experiment_file(path))
                event = QCloseEvent()
                window.closeEvent(event)
            self.assertEqual(asked.call_count, 3)
            self.assertFalse(event.isAccepted())
            self.assertEqual(note.note_edit.toPlainText(), "spot 3 is dirt")
            self.assertEqual(stored(window.experiment), ("", ""))

            self.assertTrue(window.save_experiment_file(path))
            self.assertEqual(stored(load_experiment_hdf5(path)), ("spot 3 is dirt", "annealed at 600 K"))
            self.assertFalse(window._experiment_has_unsaved_changes())
            with patch.object(QMessageBox, "question") as asked:  # saved: nothing to ask
                note.reject()
            asked.assert_not_called()

            # Changed in the console while typed here: Save asks, as Save
            # note does, and autosave leaves both texts alone.
            window.experiment.set_folder_note(folder.folder_id, "from the console")
            folder_note.note_edit.setPlainText("typed here")
            cancel = QMessageBox.StandardButton.Cancel
            with patch.object(QMessageBox, "question", return_value=cancel) as asked:
                window._prepare_experiment_for_saving()
                asked.assert_not_called()
                self.assertTrue(window.save_experiment_file(path))
                asked.assert_called_once()
            self.assertEqual(folder.note, "from the console")
            window.show_item_metadata(item_id)
            note = window.metadata_windows[item_id]
            note.note_edit.setPlainText("spot 3 is clean")
            window.experiment.get(item_id).metadata[USER_NOTE_METADATA_KEY] = {"text": "scan 12\rbroken"}
            with patch.object(QMessageBox, "question", return_value=cancel) as asked:
                window._prepare_experiment_for_saving()
                asked.assert_not_called()
                note.btn_save_note.click()
                asked.assert_called_once()
            self.assertEqual(stored(window.experiment)[0], "scan 12\rbroken")
            with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
                note.btn_save_note.click()
            self.assertEqual(stored(window.experiment)[0], "spot 3 is clean")
            self.assertEqual(folder_note.note_edit.toPlainText(), "typed here")
            self.assertTrue(window._experiment_has_unsaved_changes())

    def test_displaying_dataset_counts_as_unsaved_workspace_change(
        self,
    ) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((2, 4, 5)), name="display-dirty")
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "display-dirty.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertFalse(self.window._experiment_has_unsaved_changes())

            self.window.display_experiment_item(item_id)
            self.app.processEvents()
            self.assertTrue(self.window._experiment_has_unsaved_changes())
            with (
                patch.object(
                    self.window,
                    "_confirm_replace_experiment_with_unsaved_changes",
                    return_value=False,
                ) as confirm,
                patch.object(
                    self.window,
                    "open_experiment_file",
                    wraps=self.window.open_experiment_file,
                ) as open_file,
            ):
                self.window._open_recent_experiment(str(path))

        confirm.assert_called_once_with("reloading this experiment")
        open_file.assert_not_called()
        self.assertIn(item_id, self.window.stack_display_windows)

    def test_save_experiment_persists_current_display_workspace(
        self,
    ) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((3, 4, 5)), name="display-save")
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "display-save.h5"
            self.window.display_experiment_item(item_id)
            display = self.window.stack_display_windows[item_id]
            display.set_frame(2)
            display.chk_lock_aspect.setChecked(True)
            display.btn_hist.setChecked(True)
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertFalse(self.window._experiment_has_unsaved_changes())

            display.close()
            self.app.processEvents()
            self.assertNotIn(item_id, self.window.stack_display_windows)
            self.assertTrue(
                self.window.open_experiment_file(
                    path,
                    confirm_unsaved=False,
                )
            )

        restored = self.window.stack_display_windows[item_id]
        self.assertEqual(restored.current_index, 2)
        self.assertTrue(restored.chk_lock_aspect.isChecked())
        self.assertTrue(restored.btn_hist.isChecked())
        self.assertFalse(self.window._experiment_has_unsaved_changes())

    def test_current_experiment_layout_does_not_auto_show_1d_operations_panel(
        self,
    ) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((1, 3, 4)), name="ops-layout")
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ops-layout.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertFalse(self.window._experiment_has_unsaved_changes())

            self.window._show_1d_operations_window()
            self.app.processEvents()
            self.assertTrue(self.window.one_d_operations_window.isVisible())
            self.assertTrue(self.window._experiment_has_unsaved_changes())
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertFalse(self.window._experiment_has_unsaved_changes())

            self.window.one_d_operations_window.hide()
            self.app.processEvents()
            self.assertTrue(
                self.window.open_experiment_file(
                    path,
                    confirm_unsaved=False,
                )
            )

        self.assertFalse(self.window.one_d_operations_window.isVisible())
        self.window.display_experiment_item(item_id)
        self.app.processEvents()
        self.assertFalse(self.window.one_d_operations_window.isVisible())
        self.window._show_1d_operations_window()
        self.app.processEvents()
        self.assertTrue(self.window.one_d_operations_window.isVisible())
        self.assertTrue(self.window._experiment_has_unsaved_changes())
        self.window.one_d_operations_window.close()
        self.app.processEvents()
        self.assertFalse(self.window.one_d_operations_window.isVisible())
        self.window.display_experiment_item(item_id)
        self.app.processEvents()
        self.assertFalse(self.window.one_d_operations_window.isVisible())

    def test_revert_experiment_changes_reloads_saved_state(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((1, 3, 4)), name="saved")
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "revert.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertTrue(
                self.window.action_revert_experiment.isEnabled()
            )
            unsaved_id = self.window.add_stack_to_experiment(
                ImageStack(2.0 * np.ones((1, 3, 4)), name="unsaved")
            )
            with patch(
                "PyQt6.QtWidgets.QMessageBox.question",
                return_value=QMessageBox.StandardButton.Cancel,
            ) as question:
                self.assertFalse(self.window.revert_experiment_changes())
            question.assert_called_once()
            self.assertIsNotNone(self.window.experiment.get(unsaved_id))

            with patch(
                "PyQt6.QtWidgets.QMessageBox.question",
                return_value=QMessageBox.StandardButton.Ok,
            ) as question:
                self.assertTrue(self.window.revert_experiment_changes())

        question.assert_called_once()
        self.assertIsNotNone(self.window.experiment.get(item_id))
        self.assertIsNone(self.window.experiment.get(unsaved_id))
        self.assertFalse(self.window._experiment_has_unsaved_changes())

    def _damage(self, path: Path, name: str, part: str = "current") -> None:
        """A few bytes of the values of one dataset, as a bad disk leaves them."""
        with h5py.File(path, "r") as h5:
            group = next(g for g in h5["datasets"].values() if g.attrs["name"] == name)
            place = group[f"{part}/data"].id.get_chunk_info(0).byte_offset
        content = bytearray(path.read_bytes())
        content[place + 20 : place + 60] = bytes(40)
        path.write_bytes(content)

    def test_what_can_be_read_of_a_damaged_experiment_opens(self) -> None:
        # One damaged dataset, and none of the others could be had.
        errors = patch("PyQt6.QtWidgets.QMessageBox.critical")
        error = errors.start()
        self.addCleanup(errors.stop)
        noise = np.random.default_rng(0).normal(size=(3, 2, 20, 30)).astype(np.float32)
        for name, data in zip("ABC", noise):
            item_id = self.window.add_stack_to_experiment(ImageStack(data, name=name))
            self.window.display_experiment_item(item_id)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "work.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self._damage(path, "B")
            damaged = path.read_bytes()

            # Revert: what is open holds more than that file.
            with patch(
                "PyQt6.QtWidgets.QMessageBox.question", return_value=QMessageBox.StandardButton.Ok
            ):
                self.assertFalse(self.window.revert_experiment_changes())
            error.assert_called_once()
            self.assertEqual(len(self.window.experiment), 3)

            with patch("PyQt6.QtWidgets.QMessageBox.warning") as told:
                self.assertTrue(self.window.open_experiment_file(path, confirm_unsaved=False))
            self.assertIn("Could not be read:\nroot/B: ", told.call_args.args[2])
            items = self.window.experiment.items()
            self.assertEqual([item.name for item in items], ["A", "C"])
            np.testing.assert_array_equal(items[1].stack.data, noise[2])
            self.assertEqual(len(self.window.stack_display_windows), 2)
            # No Save may replace the damaged file by the rest of it.
            self.assertIsNone(self.window.project_path)
            self.assertTrue(self.window._experiment_has_unsaved_changes())
            error.reset_mock()
            with patch(
                "PyQt6.QtWidgets.QFileDialog.getSaveFileName", return_value=(str(path), "")
            ):
                self.assertFalse(self.window.save_experiment())
            error.assert_called_once()
            self.assertEqual(path.read_bytes(), damaged)
            self.assertTrue(self.window.save_experiment_file(path.with_name("rest.h5")))
            with patch("PyQt6.QtWidgets.QMessageBox.warning") as told:
                self.assertTrue(
                    self.window.open_experiment_file(
                        path.with_name("rest.h5"), confirm_unsaved=False
                    )
                )
            told.assert_not_called()

            self.window.browse_experiment_paths([path])
            self.assertIn("1 could not be read: root/B", self.window.statusBar().currentMessage())
            (browser,) = self.window.experiment_browser_windows
            self.assertEqual(len(browser.tree.experiment), 2)
            browser.close()

            # Once the damaged file is deleted, its name is free.
            path.unlink()
            error.reset_mock()
            self.assertTrue(self.window.save_experiment_file(path))
            error.assert_not_called()

    def test_a_damaged_original_leaves_its_dataset(self) -> None:
        noise = np.random.default_rng(0).normal(size=(2, 1, 20, 30)).astype(np.float32)
        experiment = Experiment()
        item = experiment.add_stack(ImageStack(noise[0], name="A"))
        item.original_stack = ImageStack(noise[1], name="A")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "work.h5"
            save_experiment_hdf5(experiment, path)
            self._damage(path, "A", "original")
            with self.assertRaises(OSError):  # not without a word
                load_experiment_hdf5(path)
            unread = []
            (opened,) = load_experiment_hdf5(path, unread=unread).items()
        np.testing.assert_array_equal(opened.stack.data, noise[0])
        np.testing.assert_array_equal(opened.original_stack.data, noise[0])
        self.assertEqual([entry["path"] for entry in unread], ["root/A (its original)"])

    def test_create_new_experiment_resets_project_and_display_state(
        self,
    ) -> None:
        folder = self.window.experiment.create_folder("Old data")
        self.window.experiment.set_current_folder(folder.folder_id)
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.ones((2, 8, 9)), name="old")
        )
        self.window.display_experiment_item(item_id)
        self.window.project_path = Path("/tmp/old-experiment.h5")
        self.window._saved_roi_view = {
            "x_range": (1.0, 2.0),
            "y_range": (3.0, 4.0),
            "axis_units": {"x": "px", "y": "px"},
        }
        self.window.processing.set_roi_view_saved(True)
        self.window._global_drift_reference = {
            "point_physical": (1.0, 2.0),
        }
        self.window._manual_drift_states[item_id] = {"anchor": (1.0, 2.0)}

        file_menu = self.window.menuBar().actions()[0].menu()
        with patch.object(
            self.window,
            "_confirm_replace_experiment_with_unsaved_changes",
            return_value=True,
        ) as confirm:
            file_menu.actions()[0].trigger()
        self.app.processEvents()
        confirm.assert_called_once_with("creating a new experiment")

        self.assertEqual(self.window.experiment.items(), [])
        self.assertEqual(
            [folder.name for folder in self.window.experiment.folders()],
            ["root"],
        )
        self.assertIsNone(self.window.project_path)
        self.assertIsNone(self.window.active_window_id)
        self.assertEqual(self.window.stack_display_windows, {})
        self.assertEqual(self.window._manual_drift_states, {})
        self.assertIsNone(self.window._global_drift_reference)
        self.assertIsNone(self.window._saved_roi_view)
        self.assertFalse(
            self.window.processing.btn_apply_roi_view.isEnabled()
        )
        self.assertEqual(
            self.window.windowTitle(),
            "athina Data Browser[*]",
        )
        self.assertFalse(self.window.isWindowModified())
        self.assertEqual(
            self.window.statusBar().currentMessage(),
            "Created a new experiment.",
        )
        self.assertFalse(self.window.action_revert_experiment.isEnabled())

    def test_experiment_cannot_overwrite_imported_source_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.h5"
            source.write_bytes(b"original source bytes")
            stack = ImageStack(
                np.ones((1, 3, 4)),
                name="source",
                source_path=str(source),
            )
            self.window.add_stack_to_experiment(stack)

            with patch("PyQt6.QtWidgets.QMessageBox.critical") as critical:
                saved = self.window.save_experiment_file(source)

            self.assertFalse(saved)
            self.assertEqual(source.read_bytes(), b"original source bytes")
            critical.assert_called_once()

    def test_experiment_replacement_retains_cancelling_analysis_windows(self) -> None:
        from threading import Event
        from tests.test_spectral_pca import mixture
        from pyathina.spectral_pca_window import SpectralPCAWindow

        gate = Event()
        popup = SpectralPCAWindow("source", mixture(), parent=self.window)
        popup.closed.connect(self.window._remove_spectral_pca_window)
        self.window.spectral_pca_windows.append(popup)
        popup._start_task(lambda cancelled: gate.wait(5), lambda value: None, "Working")
        try:
            with patch.object(self.window, "_confirm_replace_experiment_with_unsaved_changes", return_value=True):
                self.window.create_new_experiment()
            self.assertIn(popup, self.window.spectral_pca_windows)
            self.assertTrue(popup.is_running)
            event = QCloseEvent()
            with patch("PyQt6.QtWidgets.QMessageBox.information"):
                self.window.closeEvent(event)
            self.assertFalse(event.isAccepted())
        finally:
            gate.set()
            deadline = time.monotonic() + 6
            while popup in self.window.spectral_pca_windows and time.monotonic() < deadline:
                QTest.qWait(10)
        self.assertNotIn(popup, self.window.spectral_pca_windows)

    def test_xml_d_blocks_experiment_replacement_while_fitting(self) -> None:
        original = self.window.experiment
        self.window._xmld_fit_thread = object()
        try:
            with patch("PyQt6.QtWidgets.QMessageBox.information") as information:
                self.window.create_new_experiment()
                self.assertFalse(self.window.open_experiment_file("/nonexistent.h5"))
                self.assertFalse(self.window.open_igor_h5xp_file("/nonexistent.h5xp"))
            self.assertEqual(information.call_count, 3)
            self.assertIs(self.window.experiment, original)
        finally:
            self.window._xmld_fit_thread = None

    def test_main_close_waits_for_a_pca(self) -> None:
        # With a robust PCA under way every window but its own closed, and
        # athina went on without any.
        for windows in (self.window.spectral_pca_windows, self.window.pca_background_windows):
            busy = MagicMock()
            busy.is_running = True
            windows.append(busy)
            try:
                event = QCloseEvent()
                with patch("PyQt6.QtWidgets.QMessageBox.information") as information:
                    self.window.closeEvent(event)
                self.assertFalse(event.isAccepted())
                information.assert_called_once()
                busy.close.assert_not_called()
            finally:
                windows.remove(busy)

    def test_a_robust_pca_tells_that_it_runs(self) -> None:
        item_id = self.window.add_stack_to_experiment(
            ImageStack(np.random.default_rng(0).random((4, 12, 14)), name="busy")
        )
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)
        self.window.open_pca_background()
        window = self.window.pca_background_windows[-1]
        self.assertFalse(window.is_running)
        window.update_preview()
        self.assertTrue(window.is_running)
        window.close()  # cancels the run, and closes after it
        deadline = time.monotonic() + 20.0
        while window in self.window.pca_background_windows and time.monotonic() < deadline:
            QTest.qWait(10)
        self.assertNotIn(window, self.window.pca_background_windows)


if __name__ == "__main__":
    unittest.main()
