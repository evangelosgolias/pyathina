"""athina with the Data Browser closed, as on the Mac: what the image in front
being the one selected there means for each command."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QInputDialog, QMessageBox

from pyathina.models import ImageStack
from tests.main_window_case import MainWindowTestCase
from tests.test_browser_window import on_the_mac


def stack(name: str, layers: int = 3) -> ImageStack:
    values = np.random.default_rng(len(name)).random((layers, 12, 15)) + 1
    return ImageStack(values, name=name)


class WithoutDataBrowserTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        on_the_mac(self, self.window)
        self.window.show()

    def front(self, name: str, layers: int = 3) -> str:
        """A dataset whose window is in front, the Data Browser closed."""
        item_id = self.window.add_stack_to_experiment(stack(name, layers))
        self.window._set_active_window(item_id, self.window.display_experiment_item(item_id))
        if self.window.isVisible():
            self.window.close()
            QTest.qWait(20)
        return item_id

    def names(self) -> list[str]:
        return [item.name for item in self.window.experiment.items()]

    def test_no_image_is_divided_by_itself(self) -> None:
        # The reference is the dataset selected in the Data Browser: closed,
        # the image in front, and every pixel of the result was 1.
        self.front("single", 1)
        with patch.object(QMessageBox, "information") as told:
            self.window.normalize_active_stack_by_image()
        self.assertIn("Window > Data Browser", told.call_args.args[2])
        self.front("stack")
        with (
            patch.object(QMessageBox, "information") as told,
            patch.object(QInputDialog, "getText", return_value=("", True)),
        ):
            self.window.normalize_active_stack_by_stack()
        self.assertIn("Window > Data Browser", told.call_args.args[2])
        self.assertEqual(self.names(), ["single", "stack"])
        # By one of its own layers it is a real normalisation.
        with patch.object(QInputDialog, "getText", return_value=("0", True)):
            self.window.normalize_active_stack_by_stack()
        self.assertEqual(self.names(), ["single", "stack", "stack_norm_stack"])

    def test_an_import_is_seen_when_no_window_is_open(self) -> None:
        self.front("image")
        self.window.processing_window.hide()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "spectrum.txt"
            path.write_text("".join(f"{x} {x * x}\n" for x in range(12)), encoding="utf-8")
            self.window._load_files_separately([path], self.window.experiment.current_folder_id)
            self.assertFalse(self.window.isVisible())  # the image is there
            self.window.stack_display_windows[self.window.active_window_id].close()
            for widget in QApplication.topLevelWidgets():
                if widget is not self.window:
                    widget.hide()
            self.window._load_files_separately([path], self.window.experiment.current_folder_id)
        self.assertTrue(self.window.isVisible())

    def test_the_saved_profile_in_front_is_exported(self) -> None:
        # File > Export > Export Profiles… was grey for every one of them.
        self.front("image")
        curve = xr.DataArray(np.arange(9.0), dims=("x",), coords={"x": np.arange(9.0)}, name="curve")
        item = self.window.experiment.add_profile(curve, name="curve", kind="profile")
        self.window._refresh_browser()
        self.window.display_experiment_item(item.item_id)
        shown = self.window.saved_profile_windows[item.item_id]
        self.assertFalse(self.window._can_export_profiles())
        with patch.object(self.window, "_front_window", return_value=shown):
            (exported,), _said = self.window._curves_of_graph(self.window._graph_to_export())
            self.assertIs(exported.profile, item.profile)
            self.window._update_export_actions()
            self.assertTrue(self.window.action_export_profiles.isEnabled())


if __name__ == "__main__":
    unittest.main()
