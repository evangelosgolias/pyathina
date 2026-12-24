"""Copy values (⇧⌘C) in the profile windows: the numbers as text, to paste
into Igor or a spreadsheet (Copy and ⌘C copy the picture)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtWidgets import QApplication

from pyathina.browser_tree import ExperimentBrowserWindow
from pyathina.experiment import Experiment
from pyathina.lineprofile import LineProfileWindow
from pyathina.models import ImageStack
from pyathina.project_io import save_experiment_hdf5
from pyathina.zprofile import ZProfileWindow
from tests.main_window_case import MainWindowTestCase


class CopyValuesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def rows(self, window) -> list[list[str]]:
        self.assertTrue(window.copy_profile_values())
        text = QApplication.clipboard().text()
        self.assertTrue(text.endswith("\n"))
        return [line.split("\t") for line in text.splitlines()]

    def test_z_profile_with_an_added_curve(self) -> None:
        window = ZProfileWindow()
        self.addCleanup(window.deleteLater)
        self.assertFalse(window.copy_profile_values())  # nothing to copy yet
        energies = np.array([700.0, 700.5, 701.0])
        values = np.array([1.0, 0.1 + 0.2, 3e-12])
        window.set_profile(values, energies, (0, 0, 1, 1), "scan", x_label="Energy (eV)", y_label="counts")
        window.add_dropped_profile("other", "reference", np.array([700.0, 702.0]), np.array([5.0, 6.0]))
        rows = self.rows(window)
        self.assertEqual(rows[0], ["Energy (eV)", "counts", "reference Energy (eV)", "reference"])
        self.assertEqual(len(rows), 4)
        # Every digit: the text gives the numbers back exactly.
        np.testing.assert_array_equal([float(row[0]) for row in rows[1:]], energies)
        np.testing.assert_array_equal([float(row[1]) for row in rows[1:]], values)
        self.assertEqual(rows[2][2:], ["702.0", "6.0"])
        self.assertEqual(rows[3][2:], ["", ""])  # the shorter curve ends

    def test_line_profile(self) -> None:
        window = LineProfileWindow()
        self.addCleanup(window.deleteLater)
        distance = np.linspace(0.0, 2.0, 5)
        window.set_profile(distance, distance**2, 0.0, "image", ((0, 0), (2, 0)), 1, x_label="distance (µm)")
        rows = self.rows(window)
        self.assertEqual(rows[0][0], "distance (µm)")
        np.testing.assert_array_equal([float(row[1]) for row in rows[1:]], distance**2)
        self.assertIn("values as text", window.btn_copy_figure.toolTip())


class CopyComplexValuesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_real_and_imaginary_are_both_copied(self) -> None:
        # Two curves are drawn in that view: the text held the real one only.
        from pyathina.profileviewer import SavedProfileWindow

        window = SavedProfileWindow("id", "wave", np.arange(3.0), np.array([1 + 2j, 3 + 4j, 5 + 6j]), x_label="k", y_label="Signal", profile_type="line", source_name="wave")
        self.addCleanup(window.deleteLater)
        window.set_curve_view("real_imaginary")
        self.assertTrue(window.copy_profile_values())
        rows = [line.split("\t") for line in QApplication.clipboard().text().splitlines()]
        self.assertEqual(rows[0], ["k", "Signal", "Signal (imaginary)"])
        self.assertEqual([[float(v) for v in row] for row in rows[1:]], [[0, 1, 2], [1, 3, 4], [2, 5, 6]])
        window.set_curve_view("magnitude")
        window.copy_profile_values()
        self.assertEqual(QApplication.clipboard().text().splitlines()[0].split("\t"), ["k", "Magnitude"])


class TakeFromBrowseExperimentTests(MainWindowTestCase):
    def test_copy_to_current_folder(self) -> None:
        source = Experiment()
        source.add_stack(ImageStack(np.arange(24, dtype=np.float32).reshape(2, 3, 4), name="map"), name="map", kind="loaded")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "other.h5"
            save_experiment_hdf5(source, path)
            self.window._browse_experiment_path(path)
            browser = self.window.experiment_browser_windows[-1]
            self.assertIsInstance(browser, ExperimentBrowserWindow)
            row = browser.tree.topLevelItem(0).child(0)
            browser.tree.setCurrentItem(row)
            browser.btn_take.click()
        taken = [item for item in self.window.experiment.items() if item.name == "map"]
        self.assertEqual(len(taken), 1)
        self.assertEqual(taken[0].parent_id, self.window.experiment.current_folder_id)
        np.testing.assert_array_equal(taken[0].stack.data, source.items()[0].stack.data)
        self.assertIsNone(QApplication.overrideCursor())  # the wait cursor is gone


if __name__ == "__main__":
    unittest.main()
