"""Eleventh hunt, FD: STXM spectromicroscopy from the files to the figure."""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtCore import QRectF

from pyathina.models import ImageStack
from pyathina.stxm import OD_KIND, STXM_METADATA_KEY
from tests.main_window_case import MainWindowTestCase

ENERGY = np.arange(700.0, 715.5, 0.5)


def line(center: float, height: float = 1.0, energies=ENERGY) -> np.ndarray:
    """An absorption line on an edge step."""
    energies = np.asarray(energies, dtype=float)
    return height * (0.05 + 0.2 * (energies > center) + np.exp(-0.5 * ((energies - center) / 0.8) ** 2))


class STXMCase(MainWindowTestCase):
    CLEAR_SETTINGS = ("stxm_fit", "stxm", "rgb_composite")

    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True
        self.panel = self.window.processing
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def add(self, data, name: str, *, od: bool = True, energies=ENERGY, units: str = "eV"):
        """A stack of 0.1 µm pixels in the experiment, its window in front."""
        data = np.asarray(data, dtype=np.float32)
        rows, columns = data.shape[-2:]
        stack = ImageStack(data, name=name).with_linear_axis_ranges(
            x_range=(0.0, 0.1 * (columns - 1)), y_range=(0.0, 0.1 * (rows - 1)),
            axis_units={"x": "µm", "y": "µm"},
        )
        stack.data_array = stack.data_array.assign_coords(
            z=("z", np.asarray(energies, dtype=float), {"units": units, "long_name": "Energy"})
        )
        if od:
            stack.data_array.attrs[STXM_METADATA_KEY] = {"kind": OD_KIND}
        item_id = self.window.add_stack_to_experiment(stack)
        self.show(item_id)
        return self.window.experiment.get(item_id)

    def show(self, item_id: str):
        if item_id not in self.window.stack_display_windows:
            self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.app.processEvents()
        self.window._set_active_window(item_id, display)
        return display

    def new_items(self, action) -> list:
        before = {item.item_id for item in self.window.experiment.items()}
        action()
        self.app.processEvents()
        return [item for item in self.window.experiment.items() if item.item_id not in before]

    def fit_window(self):
        self.panel.btn_stxm_fit.click()
        self.app.processEvents()
        return self.window.reference_fit_window

    def console(self, line: str) -> None:
        console = self.window._console_window()
        console.set_mode("igor")
        console.input.setText(line)
        console.execute_current()


class ReferenceFitTests(STXMCase):
    def test_the_saved_spectrum_of_a_thin_film_is_no_od_of_1_nm(self) -> None:
        # A film 2 nm thick, its OD below 0.1: its own spectrum, saved and
        # added From Data Browser, was taken for the OD of 1 nm, and the map
        # said "thickness 1 nm". From ROI, the same spectrum gave an amount.
        self.add(line(707.0, 0.03)[:, None, None] * np.ones((6, 8)), "film_od")
        display = self.window.stack_display_windows[self.window.active_window_id]
        display.viewer.set_rectangle_roi(QRectF(0.05, 0.05, 0.4, 0.3))
        self.panel.btn_stxm_spectrum.click()
        self.app.processEvents()
        (saved,) = self.new_items(self.window.save_z_profile)
        window = self.fit_window()
        self.assertEqual(window.add_dataset(saved.item_id).kind, "od")
        self.assertEqual(window.add_from_roi().kind, "od")
        # Divided by its thickness it is the OD of 1 nm, as its values say.
        self.console(f"Duplicate {saved.name}, film_od1")
        self.console("film_od1 /= 2")
        made = next(item for item in self.window.experiment.items() if item.name == "film_od1")
        self.assertEqual(window.add_dataset(made.item_id).kind, "od1")


if __name__ == "__main__":
    unittest.main()
