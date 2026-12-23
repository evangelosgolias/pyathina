"""Eleventh hunt, what the readers left to decide: each with values worked
out by hand."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import h5py
import numpy as np
from PyQt6.QtWidgets import QMessageBox

from pyathina.baseline import BaselineSubtractionWindow
from pyathina.hdf5_profile_dialog import HDF5ImportProfileDialog
from pyathina.image_operations import average_stack, bin_stack
from pyathina.io import import_remarks, load_stack_from_h5
from pyathina.models import ImageStack
from pyathina.xas_edges import edge_lines, guess_edges
from pyathina.xpsprofile import start_voltage_from_metadata
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose


def layers(values, name: str) -> ImageStack:
    """A stack of even images, one value each."""
    return ImageStack(np.array(values, dtype=float)[:, None, None] * np.ones((1, 4, 5)), name=name)


class RecordedValuesOfAnAverageTests(unittest.TestCase):
    def test_the_average_has_the_mean_of_what_was_recorded_for_its_layers(self) -> None:
        stack = layers([1, 2, 6], "xps")
        stack.data_array.attrs["Start Voltage"] = {"value": [10.0, 12.0, 17.0], "units": "V"}
        stack.data_array.attrs["Photon Energy"] = {"value": 400.0, "units": "eV"}
        average = average_stack(stack)
        self.assertEqual(average.data[0, 0, 0], 3.0)
        # 13 V, as Binning by 3 says; it was the first layer's 10 V.
        self.assertEqual(start_voltage_from_metadata(average.data_array.attrs, (0, 1)), 13.0)
        binned = bin_stack(stack, (3, 1, 1), source_name="xps")
        self.assertEqual(average.data_array.attrs["Start Voltage"], binned.data_array.attrs["Start Voltage"])
        # One value for the whole stack stays as it is, and so does the source.
        self.assertEqual(average.data_array.attrs["Photon Energy"], {"value": 400.0, "units": "eV"})
        self.assertEqual(stack.data_array.attrs["Start Voltage"]["value"], [10.0, 12.0, 17.0])


class AppendToTwoStacksTests(MainWindowTestCase):
    def test_a_stack_given_images_is_not_what_the_next_one_gets(self) -> None:
        window = self.window
        one, two = (window.add_stack_to_experiment(layers([value] * 3, name)) for value, name in ((1, "one"), (2, "two")))
        dark = window.add_stack_to_experiment(layers([9], "dark"))
        for item_id in (one, two):
            window.display_experiment_item(item_id)
        window._refresh_browser(select_id=dark)
        window._set_active_window(one)
        window.append_selected_images()
        self.assertEqual(window.experiment.get(one).stack.data[:, 0, 0].tolist(), [1, 1, 1, 9])

        window._set_active_window(two)
        with patch.object(QMessageBox, "information") as told:
            window.append_selected_images()
        self.assertIn("Select one or more image datasets", told.call_args.args[2])
        self.assertEqual(window.experiment.get(two).stack.data[:, 0, 0].tolist(), [2, 2, 2])

        window._refresh_browser(select_id=dark)
        window.insert_selected_images()
        self.assertEqual(sorted(window.experiment.get(two).stack.data[:, 0, 0].tolist()), [2, 2, 2, 9])


class PanelAndTitleTests(MainWindowTestCase):
    def test_shown_takes_the_layer_of_the_window_in_front_beside_a_typed_reference(self) -> None:
        window = self.window
        item_id = window.add_stack_to_experiment(layers(range(9), "scan"))
        for _ in range(2):  # two windows of one stack
            window.display_experiment_item(item_id)
        first, second = [display for _key, display in window._all_stack_display_entries()]
        window._set_active_window(item_id, first)
        first.set_frame(3)
        window.processing.spin_reference.setValue(5)
        window._set_active_window(item_id, second)
        second.set_frame(7)
        window._set_active_window(item_id, first)
        first.set_frame(2)
        window._set_active_window(item_id, second)
        window.processing.btn_stxm_on_shown.click()
        self.assertEqual((second.current_index, window.processing.spin_stxm_on.value()), (7, 7))  # it put 2

    def test_a_drift_setting_changed_shows_in_the_title_bar(self) -> None:
        window = self.window
        window.add_stack_to_experiment(layers(range(3), "scan"))
        with tempfile.TemporaryDirectory() as folder:
            self.assertTrue(window.save_experiment_file(Path(folder) / "exp.h5"))
            window._modified_timer.stop()
            window._update_modified_marker()
            self.assertFalse(window.isWindowModified())
            window.processing.spin_upsample.setValue(window.processing.spin_upsample.value() + 7)
            window._save_alignment_settings()
            self.assertTrue(window._modified_timer.isActive())
            window._modified_timer.stop()
            window._update_modified_marker()
            self.assertTrue(window.isWindowModified())  # quitting asked, without the mark


class NewImportProfileTests(MainWindowTestCase):
    def test_a_new_profile_does_not_take_the_place_of_the_one_before(self) -> None:
        dialog = HDF5ImportProfileDialog()
        self.addCleanup(dispose, dialog)
        dialog.profile_name.setText("Beamline")
        dialog.data_path.setText("/entry/data")
        self.assertTrue(dialog._save_current_profile())
        self.assertEqual(dialog.profile_combo.currentText(), "Beamline")

        dialog.profile_combo.setCurrentIndex(0)  # New profile
        self.assertEqual(dialog.profile_name.text(), "")
        self.assertEqual(dialog.data_path.text(), "/entry/data")  # to go on from
        dialog.data_path.setText("/entry/other")
        dialog.accept()  # it was saved under the old name, over that profile
        paths = {profile["name"]: profile["data_path"] for profile in dialog._load_profiles()}
        self.assertEqual(paths["Beamline"], "/entry/data")

        # A name typed for the new one stays.
        dialog.profile_combo.setCurrentIndex(1)
        dialog.profile_name.setText("Another")
        dialog.profile_combo.setCurrentIndex(0)
        self.assertEqual(dialog.profile_name.text(), "Another")


class AxisWithGapsTests(MainWindowTestCase):
    def test_positions_a_stopped_scan_did_not_reach_leave_the_axis_numbered(self) -> None:
        axis = lambda name: {"path": f"/entry/{name}", "label": name, "units": "µm"}
        profile = {"data_path": "/entry/data", "axes": {"x": axis("x"), "y": axis("y")}}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "stopped.h5"
            with h5py.File(path, "w") as h5:
                h5["entry/data"] = np.arange(48.0).reshape(6, 8)
                h5["entry/x"] = 0.5 * np.arange(8)
                h5["entry/y"] = [0.0, 0.1, 0.2, 0.3, np.nan, np.nan]
            stack = load_stack_from_h5(path, import_profile=profile)
        self.assertEqual(stack.y_coords.tolist(), [0, 1, 2, 3, 4, 5])
        self.assertEqual((stack.axis_units("y"), stack.axis_units("x")), ("px", "µm"))
        self.assertEqual(stack.x_coords.tolist(), (0.5 * np.arange(8)).tolist())
        self.assertEqual(import_remarks([stack]), "; y axis numbered: /entry/y gives 4 of 6 values")
        # Its window was empty, and could not be opened with the first one missing.
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        self.assertEqual(self.window.stack_display_windows[item_id].viewer._image_rect().height(), 6.0)


class SpectrumStartsTests(MainWindowTestCase):
    def test_nitrogen_k_is_not_taken_for_scandium(self) -> None:
        energy = np.linspace(390.0, 420.0, 301)
        nitrogen = (
            1 / (1 + np.exp(-(energy - 401.0) / 0.4))
            + 1.5 * np.exp(-((energy - 400.0) / 0.5) ** 2)
            + 0.6 * np.exp(-((energy - 406.0) / 2.0) ** 2)
        )
        self.assertEqual(guess_edges(energy, nitrogen).edge_set, "k")
        # Titanium beside it keeps its two edges.
        first, splitting = edge_lines("Ti", "l23")
        titanium = sum(np.exp(-((np.linspace(445.0, 480.0, 351) - e) / 0.8) ** 2) for e in (first, first + splitting))
        self.assertEqual(guess_edges(np.linspace(445.0, 480.0, 351), titanium).edge_set, "l23")

    def test_a_peak_shaped_baseline_is_found_from_where_its_nodes_start(self) -> None:
        x = np.linspace(700.0, 730.0, 151)
        noise = np.random.default_rng(3).normal(0.0, 3.0, x.size)
        shapes = {
            "gauss": 100 + 300 * np.exp(-(((x - 714) / 6) ** 2)),
            "lor": 100 + 300 / (1 + ((x - 714) / 4) ** 2),
        }
        for kind, truth in shapes.items():
            for sign in (1, -1):  # a hill, and a hollow
                with self.subTest(kind=kind, sign=sign):
                    window = BaselineSubtractionWindow(x, sign * truth + noise, source_name="c")
                    self.addCleanup(dispose, window)
                    window.mode_tabs.setCurrentIndex(1)  # Manual
                    window.cmb_manual_type.setCurrentText(kind)
                    window._fit_manual_baseline()  # Fit, no node moved
                    self.assertLess(np.sqrt(np.mean((window._baseline - sign * truth) ** 2)), 1.5)


if __name__ == "__main__":
    unittest.main()
