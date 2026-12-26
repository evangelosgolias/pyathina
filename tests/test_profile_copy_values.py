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
from pyathina.graph_dialogs import _curves_of
from pyathina.lineprofile import LineProfileWindow
from pyathina.models import ImageStack
from pyathina.project_io import save_experiment_hdf5
from pyathina.zprofile import ZProfileWindow
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose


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

    def test_curves_by_their_numbers_on_a_scaled_axis(self) -> None:
        # x = 3 of a curve in eV, or in no unit, stood at 7.5 of an axis with
        # a scale of 2.5, and was 7.5 in Export's file but 3 in this text.
        window = LineProfileWindow()
        self.addCleanup(dispose, window)
        x = np.arange(4.0)
        window.set_profile(x, x, 0.0, "Fe", ((0.0, 0.0), (3.0, 0.0)), 1, x_label="distance (µm)")
        window.scale_to_line_length(7.5, "nm")
        for unit in ("eV", "", "nm", None):
            window.add_dropped_profile(str(unit), f"in {unit}", x, x, unit=unit, label=f"q ({unit})")
        text = [line.split("\t") for line in window.profile_values_text().splitlines()]
        axis = window.plot_widget.getPlotItem().getAxis("bottom")
        for number, last in enumerate((3.0, 3.0, 3.0, 7.5)):
            entry = window._dropped_profiles[number]
            self.assertAlmostEqual(entry["curve"].xData[-1] * axis.scale, last)
            self.assertAlmostEqual(_curves_of(window.plot_widget.getPlotItem())[number + 1][1][-1], last)
            self.assertAlmostEqual(float(text[4][2 + 2 * number]), last)
        self.assertEqual(text[4][2:5:2], ["3.0", "3.0"])
        # Without the scale they are where they were given.
        window.reset_scale()
        np.testing.assert_allclose(window._dropped_profiles[0]["curve"].xData, x)

    def test_a_curve_without_a_unit_keeps_its_points_when_the_graph_is_scaled(self) -> None:
        # "Taken in the graph's (µm)", it stayed at its numbers when the
        # axis went to nm, and w1 - w2 was one of other points.
        window = LineProfileWindow()
        self.addCleanup(dispose, window)
        x = np.arange(4.0)
        window.set_profile(x, x, 0.0, "Fe", ((0.0, 0.0), (3.0, 0.0)), 1, x_label="distance (µm)")
        window.add_dropped_profile("Co", "Co", x, x, unit="", label="q")
        for length in (7.5, 30.0):
            window.scale_to_line_length(length, "nm")
            _x, _y, ((_name, other_x, _other_y),) = window._operation_profile_data()
            np.testing.assert_array_equal(other_x, x)
            np.testing.assert_array_equal(window._dropped_profiles[0]["curve"].xData, x)
            last = window.profile_values_text().splitlines()[-1].split("\t")
            self.assertEqual([float(last[0]), float(last[2])], [length, length])
        # Its dataset was given a unit since.
        window.update_dropped_profile("Co", "Co", 10.0 * x, x, unit="nm", label="q (nm)")
        np.testing.assert_allclose(window._dropped_profiles[0]["curve"].xData, x)
        window.update_dropped_profile("Co", "Co", x, x, unit="", label="q")
        window.reset_scale()
        np.testing.assert_array_equal(window._dropped_profiles[0]["curve"].xData, x)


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
