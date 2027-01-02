"""Moment maps from the XMCD sum rules window: the Maps button (two energy
stacks and a result), the dialog, and the maps made in the background and
saved in a new folder, each pixel as moment_maps.pixel_moments gives it."""

from __future__ import annotations

import math
import os
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import app_settings, use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtWidgets import QApplication, QDialog, QMessageBox

from pyathina import moment_maps as mm
from pyathina import xas_edges as xe
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY
from pyathina.models import ImageStack
from pyathina.moment_maps_dialog import MomentMapOptions, MomentMapsDialog
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose

ENERGIES = np.round(np.arange(698.0, 738.0001, 0.25), 4)
STEPS = xe.EdgeSteps(pre=700.5, edges=(707.0, 720.0), post=735.0, edge_set="l23")


def gauss(x, centre: float, fwhm: float, area: float = 1.0) -> np.ndarray:
    sigma = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    return area * np.exp(-0.5 * ((x - centre) / sigma) ** 2) / (sigma * math.sqrt(2.0 * math.pi))


def fe_stack(sign: float, name: str, shape=(12, 16)) -> ImageStack:
    """Fe L₂,₃: the left half of the image (x < 8) has the XMCD with
    ``sign``, the right half none."""
    x = ENERGIES
    mean = 0.2 + xe.step_sum(x, STEPS) + gauss(x, 708.0, 2.0, 3.0) + gauss(x, 721.0, 2.4, 1.5)
    xmcd = -0.6 * gauss(x, 707.8, 1.8) + 0.3 * gauss(x, 720.6, 2.2)
    left = np.zeros(shape, dtype=bool)
    left[:, :8] = True
    data = np.empty((x.size, *shape), dtype=np.float32)
    for k in range(x.size):
        data[k] = 1000.0 + 300.0 * mean[k] + np.where(left, sign * 150.0 * xmcd[k], 0.0)
    data_array = xr.DataArray(
        data,
        dims=("z", "y", "x"),
        coords={
            "z": xr.DataArray(x, dims=("z",), attrs={"long_name": "Photon energy", "units": "eV"}),
            "y": xr.DataArray(np.arange(float(shape[0])) * 0.5, dims=("y",), attrs={"units": "µm"}),
            "x": xr.DataArray(np.arange(float(shape[1])) * 0.5, dims=("x",), attrs={"units": "µm"}),
        },
    )
    return ImageStack.from_xarray(data_array, name=name)


class DialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        app_settings().remove("moment_maps")

    def tearDown(self) -> None:
        app_settings().remove("moment_maps")

    def test_choices_and_what_they_give(self) -> None:
        dialog = MomentMapsDialog(("Fe_plus", "Fe_minus"), (512, 512), "L₃ | L₂ split (715.7 eV)",
                                  folder="Fe_plus moment maps")
        self.addCleanup(dispose, dialog)
        self.assertEqual(dialog.cmb_binning.currentText(), "2 × 2 (256 × 256)")
        self.assertEqual(
            dialog.options(),
            MomentMapOptions(2, 0.2, ("orbital", "spin", "ratio"), "Fe_plus moment maps", fitted=True, errors=True),
        )
        dialog.box_errors.setChecked(False)
        dialog.map_boxes["pqr"].setChecked(True)
        dialog.map_boxes["ratio"].setChecked(False)
        self.assertEqual(dialog.options().maps, ("orbital", "spin", "p", "q", "r"))
        for box in dialog.map_boxes.values():
            box.setChecked(False)
        self.assertFalse(dialog.btn_make.isEnabled())  # no map
        dialog.map_boxes["jump"].setChecked(True)
        self.assertTrue(dialog.btn_make.isEnabled())
        dialog.edit_folder.setText("  ")
        self.assertFalse(dialog.btn_make.isEnabled())  # no folder
        dialog.edit_folder.setText("maps")
        dialog.spin_leave_out.setValue(35)
        dialog.cmb_binning.setCurrentIndex(dialog.cmb_binning.findData(4))
        dialog._accept()
        self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
        # The next dialog starts from these choices (not the folder).
        again = MomentMapsDialog(("a", "b"), (512, 512), "split", folder="a moment maps")
        self.addCleanup(dispose, again)
        self.assertEqual(again.options(), MomentMapOptions(4, 0.35, ("jump",), "a moment maps", fitted=True))

    def test_binnings_that_leave_too_few_pixels_are_not_offered(self) -> None:
        dialog = MomentMapsDialog(("a", "b"), (12, 16), "split", folder="f")
        self.addCleanup(dispose, dialog)
        offered = [dialog.cmb_binning.itemData(i) for i in range(dialog.cmb_binning.count())]
        self.assertEqual(offered, [1, 2, 3, 4])  # 8 × 8 would leave 1 × 2


class AppTests(MainWindowTestCase):
    CLEAR_SETTINGS = ("sum_rules", "moment_maps")

    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True
        self.plus = self.window.add_stack_to_experiment(fe_stack(1.0, "Fe_plus"))
        self.minus = self.window.add_stack_to_experiment(fe_stack(-1.0, "Fe_minus"))
        self.app.processEvents()

    def tearDown(self) -> None:
        if self.window.sum_rules_window is not None:
            self.window.sum_rules_window.close()
        super().tearDown()

    def open_rules(self):
        self.window.workspace.data_tree.clearSelection()
        self.window.open_sum_rules()
        rules = self.window.sum_rules_window
        rules.cmb_region.setCurrentIndex(rules.cmb_region.findData("image"))
        rules.sources_changed.emit()
        self.app.processEvents()
        return rules

    def make_maps(self, rules, options: MomentMapOptions) -> list:
        before = {folder.folder_id for folder in self.window.experiment.folders("root")}
        with patch.object(MomentMapsDialog, "exec", return_value=QDialog.DialogCode.Accepted), \
                patch.object(MomentMapsDialog, "options", return_value=options):
            rules.btn_maps.click()
        end = time.monotonic() + 20.0
        while time.monotonic() < end:
            self.app.processEvents()
            new = [f for f in self.window.experiment.folders("root") if f.folder_id not in before]
            if new:
                return new
            time.sleep(0.01)
        self.fail("the maps were not saved")

    def test_the_button_needs_two_stacks_and_a_result(self) -> None:
        self.window.open_sum_rules()
        rules = self.window.sum_rules_window
        self.assertFalse(rules.btn_maps.isEnabled())  # no area drawn: no spectra
        rules = self.open_rules()
        self.assertIsNotNone(rules.result)
        self.assertTrue(rules.btn_maps.isEnabled())

    def test_maps_saved_in_a_new_folder_as_pixel_moments_gives_them(self) -> None:
        rules = self.open_rules()
        settings, split = rules.settings.copy(), rules.result.split
        options = MomentMapOptions(1, 0.2, ("orbital", "spin", "ratio", "p"), "Fe_plus moment maps")
        (folder,) = self.make_maps(rules, options)
        self.assertEqual(folder.name, "Fe_plus moment maps")
        saved = {item.name: item for item in self.window.experiment.items(folder.folder_id)}
        self.assertEqual(sorted(saved), ["m_orb", "m_orb_over_m_spin", "m_spin_eff", "p"])
        plus = self.window.experiment.get(self.plus)
        minus = self.window.experiment.get(self.minus)
        expected = mm.pixel_moments(
            ENERGIES, plus.stack.data, minus.stack.data, settings, split=split, leave_out=0.2
        )
        for key, name in (("orbital", "m_orb"), ("spin", "m_spin_eff"), ("p", "p")):
            np.testing.assert_allclose(
                saved[name].stack.data[0], expected.get(key), rtol=1e-12, equal_nan=True
            )
        orbital = saved["m_orb"].stack
        self.assertEqual(orbital.data_array.attrs["units"], "μB/atom")
        np.testing.assert_allclose(orbital.data_array.coords["x"].values, np.arange(16) * 0.5)
        # The left half has the moments, the right half none.
        self.assertLess(np.nanmax(np.abs(orbital.data[0, :, 8:])), 1e-6)
        self.assertGreater(np.nanmin(np.abs(orbital.data[0, :, :8])), 1e-3)
        history = orbital.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual(history["operation"], "xmcd_moment_maps")
        self.assertEqual(history["map"], "orbital")
        self.assertEqual(history["split"], split)
        self.assertEqual(history["source"]["name"], "Fe_plus")
        self.assertEqual(history["w2_source"]["name"], "Fe_minus")
        self.assertEqual(history["settings"]["element"], "Fe")
        rows = self.window.task_center._rows
        self.assertTrue(any("Finished" == bar.format() for _title, bar in rows.values()))

    def test_changing_camera_pixels_are_told_in_the_status_bar(self) -> None:
        stack = self.window.experiment.get(self.plus).stack
        stack.data[40:60, 0, 0] = np.nan  # the rim after a drift correction
        rules = self.open_rules()
        for fitted in (False, True):
            options = MomentMapOptions(2, 0.2, ("spin",), "maps", fitted=fitted)
            with self.subTest(fitted=fitted), patch.object(QMessageBox, "information") as box:
                self.make_maps(rules, options)
                self.app.processEvents()
                said = self.window.statusBar().currentMessage()
                self.assertIn("1 pixel of the maps is not of the same camera pixels at all energies", said)
                self.assertNotIn("camera pixels", str(box.call_args))

    def test_the_dialog_names_the_split_set_just_before(self) -> None:
        rules = self.open_rules()
        rules.set_split(714.0)
        rules.refresh()
        rules.set_split(708.0)
        self.assertEqual(rules.result.split, 714.0)  # (the result follows a moment later)
        said = []

        def refuse(dialog):
            dialog.cmb_each_pixel.setCurrentIndex(1)  # integrated
            said.append(dialog.lbl_about.text())
            return QDialog.DialogCode.Rejected

        with patch.object(MomentMapsDialog, "exec", refuse):
            rules.btn_maps.click()
        self.assertIn("(708 eV)", said[0])

    def test_islands_are_kept_and_the_substrate_left_out(self) -> None:
        # Most of the image has no iron and the light falls: the median edge
        # step was that of the falling light, and all the iron came out empty.
        for item_id in (self.plus, self.minus):
            data = self.window.experiment.get(item_id).stack.data_array
            fall = 1000.0 - 20.0 * np.linspace(0.0, 1.0, ENERGIES.size)
            data.values[:, :, 5:] = fall[:, None, None]
            data.values[:, :, 5:] += np.arange(12.0)[:, None] * 0.1
        rules = self.open_rules()
        for name, fitted in (("integrated", False), ("fitted", True)):
            options = MomentMapOptions(1, 0.2, ("spin",), name, fitted=fitted)
            with patch.object(QMessageBox, "information"):
                (folder,) = self.make_maps(rules, options)
            (saved,) = [item for item in self.window.experiment.items(folder.folder_id) if item.name == "m_spin_eff"]
            kept = np.isfinite(saved.stack.data[0])
            with self.subTest(name):
                self.assertTrue(np.all(kept[:, :5]))
                self.assertFalse(np.any(kept[:, 5:]))

    def test_nothing_saved_when_w2_is_removed_meanwhile(self) -> None:
        rules = self.open_rules()
        before = {folder.folder_id for folder in self.window.experiment.folders("root")}
        options = MomentMapOptions(1, 0.2, ("spin",), "Fe_plus moment maps")
        with patch.object(MomentMapsDialog, "exec", return_value=QDialog.DialogCode.Accepted), \
                patch.object(MomentMapsDialog, "options", return_value=options):
            rules.btn_maps.click()
        self.window.experiment.remove(self.minus)  # before the maps come back
        end = time.monotonic() + 20.0
        while self.window._background_calls and time.monotonic() < end:
            self.app.processEvents()
            time.sleep(0.01)
        self.app.processEvents()
        after = {folder.folder_id for folder in self.window.experiment.folders("root")}
        self.assertEqual(after, before)
        rows = self.window.task_center._rows
        self.assertTrue(any(bar.format() == "Cancelled" for _title, bar in rows.values()))

    def test_binned_maps_and_a_second_folder(self) -> None:
        rules = self.open_rules()
        options = MomentMapOptions(2, 0.2, ("spin",), "Fe_plus moment maps")
        self.make_maps(rules, options)
        (folder,) = self.make_maps(rules, options)
        self.assertEqual(folder.name, "Fe_plus moment maps 2")
        (spin,) = self.window.experiment.items(folder.folder_id)
        self.assertEqual(spin.stack.data.shape, (1, 6, 8))
        np.testing.assert_allclose(spin.stack.data_array.coords["x"].values, np.arange(8) * 1.0 + 0.25)


if __name__ == "__main__":
    unittest.main()
