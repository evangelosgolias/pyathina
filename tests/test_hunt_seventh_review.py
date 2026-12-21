"""The review of the seventh hunt's fixes (21 December 2026): each test
failed with the fixes alone."""

from __future__ import annotations

import os
import unittest
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtWidgets import QApplication, QMessageBox

from pyathina.image_operations import centre_stack_histograms
from pyathina.models import ImageStack
from tests.main_window_case import MainWindowTestCase


class ReviewTests(MainWindowTestCase):
    def add(self, data, name):
        window = self.window
        window._suppress_close_save_prompt = True
        item_id = window.add_stack_to_experiment(ImageStack(data, name=name))
        window.display_experiment_item(item_id)
        window._set_active_window(item_id)
        return item_id

    def start_drift(self):
        with patch("pyathina.app_alignment.AlignmentWorker", return_value=MagicMock()), patch(
            "pyathina.app_alignment.create_alignment_thread", return_value=MagicMock()
        ):
            self.window.run_alignment()

    def test_cancel_keeps_the_backup_of_a_change_made_meanwhile(self) -> None:
        window = self.window
        data = np.random.default_rng(0).normal(size=(3, 40, 50))
        item_id = self.add(data, "img")
        self.start_drift()
        window._console_window().run_igor_command("img = img * 2")

        def exec_(_box):
            window._cleanup_alignment_thread()
            return QMessageBox.StandardButton.Cancel

        transforms = np.repeat(np.eye(3)[None], 3, axis=0)
        with patch.object(QMessageBox, "exec", exec_):
            window._on_alignment_finished(
                data + 1.0, np.array([[0, 0], [1.0, 0], [0, 30.0]]), transforms, ["translation"] * 3
            )
        QApplication.processEvents()
        np.testing.assert_allclose(window.experiment.get(item_id).stack.data, 2 * data)
        backup = window.experiment.backup_for(item_id)
        self.assertIsNotNone(backup)  # the console's change can still be undone
        np.testing.assert_allclose(backup.stack.data, data)

    def test_kill_data_folder_keeps_the_dataset_being_drift_corrected(self) -> None:
        window = self.window
        console = window._console_window()
        console.run_igor_command("NewDataFolder root:sub")
        [sub] = [f for f in window.experiment.folders(window.experiment.root_folder_id) if f.name == "sub"]
        window.experiment.current_folder_id = sub.folder_id
        item_id = self.add(np.random.default_rng(1).normal(size=(3, 20, 20)), "t")
        self.start_drift()
        try:
            said = console.run_igor_command("KillDataFolder root:sub")
        finally:
            window._alignment_running = False
        self.assertIn("drift corrected", str(said))
        self.assertIsNotNone(window.experiment.get(item_id))

    def test_centre_histogram_of_a_complex_4d_part_records_each_chunk_in_its_place(self) -> None:
        window = self.window
        rng = np.random.default_rng(0)
        values = np.stack(
            [rng.normal(10 * c, 1, (2, 32, 32)) + 1j * rng.normal(0, 1, (2, 32, 32)) for c in range(3)]
        ).astype(np.complex64)
        array = xr.DataArray(
            values,
            dims=("t", "z", "y", "x"),
            coords={"t": np.arange(3.0), "z": np.arange(2.0), "y": np.arange(32.0), "x": np.arange(32.0)},
        )
        item_id = window.add_stack_to_experiment(ImageStack.from_xarray(array, name="cz4"))
        window.set_item_chunk(item_id, 2)  # the shown chunk runs first
        window.experiment.get(item_id).all_chunks = True
        window.display_experiment_item(item_id)
        display = window.stack_display_windows[item_id]
        window._set_active_window(item_id, display)
        display.set_complex_view("real")
        window.centre_active_histogram()
        [made] = [item for item in window.experiment.items() if item.name.startswith("cz4_")]
        record = made.full_stack.data_array.attrs["pyathina_image_operations"][-1]
        for chunk in range(3):
            real = ImageStack(np.real(values[chunk]).astype(np.float32), name="re")
            np.testing.assert_allclose(record["shifts"][chunk], centre_stack_histograms(real)[1], rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
