"""Fit maps from Peak fitting: the dialog (stacks, binnings, what is free,
which maps, the folder, Try 20 pixels), and the maps made in the
background and saved in a new folder, each as fit_maps.fit_maps gives it,
on the energies of the window's spectrum (after Calibrate too)."""

from __future__ import annotations

import os
import time
import unittest
from functools import partial
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import app_settings, use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialog, QMessageBox

from pyathina import fit_maps as fm
from pyathina import peak_fit as pf
from pyathina.app_peak_fit import fit_map_kind, fit_map_name
from pyathina.calibrate_dialog import Calibration
from pyathina.fit_maps_dialog import (
    FitMapsChoice,
    FitMapsDialog,
    StackChoice,
    describe_model,
    duration,
)
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY
from pyathina.models import ImageStack
from pyathina.peak_fit_window import PeakFitWindow
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose

X = np.linspace(4.0, 21.0, 140)


def gaussian(name: str, position: float, height: float) -> pf.Component:
    component = pf.Component(name=name, shape="gaussian")
    component.position.value = position
    component.height.value = height
    component.fwhm_g.value = 1.3
    return component


def two_peaks() -> pf.FitModel:
    model = pf.FitModel(
        components=[gaussian("C1", 10.0, 100.0), gaussian("C2", 14.0, 60.0)],
        background="linear",
        binding_energy=True,
    )
    model.fit_range = (5.0, 20.0)
    model.offset.value = 20.0
    model.slope.value = 0.5
    return model


def stack_data(rows: int = 3, columns: int = 4) -> np.ndarray:
    """Every pixel the two peaks, with heights that change across the image."""
    rng = np.random.default_rng(0)
    data = np.empty((X.size, rows, columns), dtype=np.float64)
    for row in range(rows):
        for column in range(columns):
            pixel = two_peaks()
            pixel.components[0].height.value = 60.0 + 10.0 * column
            pixel.components[1].height.value = 40.0 + 15.0 * row
            data[:, row, column] = pf.evaluate(pixel, X).total + rng.normal(0.0, 0.3, X.size)
    return data


class DialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        app_settings().remove("fit_maps")

    def tearDown(self) -> None:
        app_settings().remove("fit_maps")

    def dialog(self, stacks, **options) -> FitMapsDialog:
        dialog = FitMapsDialog(two_peaks(), stacks, **options)
        self.addCleanup(dispose, dialog)
        return dialog

    def test_choices_and_what_they_give(self) -> None:
        stacks = [StackChoice("a", "Fe2p_stack", (120, 512, 512)), StackChoice("b", "small", (40, 12, 16))]
        dialog = self.dialog(stacks, current="a")
        self.assertEqual(dialog.cmb_stack.currentText(), "Fe2p_stack (120 energies × 512 × 512)")
        # The finest binning with at most 16 384 spectra.
        self.assertEqual(dialog.cmb_binning.currentText(), "4 × 4 (128 × 128 = 16 384 spectra)")
        self.assertEqual(dialog.edit_folder.text(), "Fe2p_stack fit maps")
        self.assertEqual(dialog.options(), fm.FitMapOptions(binning=4, leave_out=0.05))
        self.assertIn("solved together", dialog.lbl_estimate.text())  # heights + line: linear
        self.assertEqual(dialog.maps(), ("area", "area %", "residual"))
        # A position map only with free positions.
        self.assertFalse(dialog.map_boxes["position"].isEnabled())
        dialog.map_boxes["position"].setChecked(True)
        self.assertNotIn("position", dialog.maps())
        dialog.chk_positions.setChecked(True)
        self.assertIn("position", dialog.maps())
        self.assertIn("Try 20 pixels", dialog.lbl_estimate.text())  # each pixel fitted
        # Nothing free, no map or no folder: nothing to fit.
        for box in (dialog.chk_heights, dialog.chk_background, dialog.chk_positions):
            box.setChecked(False)
        self.assertFalse(dialog.btn_fit.isEnabled())
        dialog.chk_heights.setChecked(True)
        self.assertTrue(dialog.btn_fit.isEnabled())
        dialog.edit_folder.setText(" ")
        self.assertFalse(dialog.btn_fit.isEnabled())
        dialog.edit_folder.setText("maps")
        # The folder follows the stack until it is typed.
        dialog.cmb_stack.setCurrentIndex(1)
        self.assertEqual(dialog.edit_folder.text(), "small fit maps")
        offered = [dialog.cmb_binning.itemData(i) for i in range(dialog.cmb_binning.count())]
        self.assertEqual(offered, [1, 2, 3, 4])
        self.assertEqual(dialog.cmb_binning.currentData(), 1)
        dialog.edit_folder.textEdited.emit("mine")
        dialog.edit_folder.setText("mine")
        dialog.cmb_stack.setCurrentIndex(0)
        self.assertEqual(dialog.edit_folder.text(), "mine")
        dialog.spin_leave_out.setValue(10)
        dialog._accept()
        self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
        self.assertEqual(
            dialog.choice(),
            FitMapsChoice("a", fm.FitMapOptions(heights=True, background=False, binning=4, leave_out=0.1),
                          ("area", "area %", "residual"), "mine"),
        )
        # The next dialog starts from these choices.
        again = self.dialog(stacks)
        self.assertEqual(again.options(), fm.FitMapOptions(background=False, binning=4, leave_out=0.1))

    def test_try_pixels_shows_what_the_trial_says(self) -> None:
        asked = []

        def trial(item_id, options):
            asked.append((item_id, options))
            return "Tried 20 pixels in 0.10 s: all 100 take about 1 s."

        dialog = self.dialog([StackChoice("a", "s", (40, 12, 16))], trial=trial)
        dialog.btn_try.click()
        self.assertEqual(asked, [("a", dialog.options())])
        self.assertEqual(dialog.lbl_estimate.text(), "Tried 20 pixels in 0.10 s: all 100 take about 1 s.")
        without = self.dialog([StackChoice("a", "s", (40, 12, 16))])
        self.assertTrue(without.btn_try.isHidden())

    def test_an_energy_axis_in_kev(self) -> None:
        # The ± box was taken as keV (±0.3 keV = 300 eV) and the texts said eV.
        dialog = self.dialog([StackChoice("a", "s", (40, 12, 16))], unit="keV")
        dialog.chk_positions.setChecked(True)
        dialog.spin_window.setValue(0.3)
        self.assertEqual(dialog.spin_window.suffix(), " eV")
        self.assertAlmostEqual(dialog.options().position_window, 0.0003)
        dialog = self.dialog([StackChoice("a", "s", (40, 12, 16))], unit="meV")
        dialog.chk_positions.setChecked(True)
        dialog.spin_window.setValue(0.3)
        self.assertAlmostEqual(dialog.options().position_window, 300.0)
        self.assertTrue(describe_model(two_peaks(), unit="keV").endswith("fit range 5–20 keV."))

    def test_words(self) -> None:
        model = two_peaks()
        model.components[0].doublet = True
        model.components[0].partner = "C1b"
        self.assertEqual(
            describe_model(model),
            "Model: C1 + C1b (doublet) and C2; Linear background; fit range 5–20 eV.",
        )
        self.assertEqual(duration(20), "about 20 s")
        self.assertEqual(duration(400), "about 7 min")
        self.assertEqual(fit_map_kind("Fe 2p3/2 area %"), "area %")
        self.assertEqual(fit_map_kind("Fe 2p3/2 area"), "area")
        self.assertEqual(fit_map_name("Fe 2p3/2 area %"), "Fe_2p3_2_area_pct")


class AppTests(MainWindowTestCase):
    CLEAR_SETTINGS = ("fit_maps",)

    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True
        self.data = stack_data()
        array = xr.DataArray(
            self.data, dims=("z", "y", "x"),
            coords={"z": X, "y": np.arange(3.0) * 0.5, "x": np.arange(4.0) * 0.5},
        )
        array.coords["z"].attrs.update(long_name="Binding energy", units="eV")
        self.item_id = self.window.add_stack_to_experiment(ImageStack.from_xarray(array, name="peaks"))
        self.window.display_experiment_item(self.item_id)
        display = self.window.stack_display_windows[self.item_id]
        self.app.processEvents()
        self.window._set_active_window(self.item_id, display)
        display.show_roi(True)
        display.viewer.set_roi(0.0, 0.0, 1.0, 1.0)
        self.window.plot_z_profile()
        self.window._maybe_set_1d_operations_target(self.window.z_profile_window)
        self.window.open_peak_fit()
        self.fit = self.window.peak_fit_windows[-1]

    def run_fit(self) -> None:
        fit = self.fit
        fit.set_background("linear")
        for position, height in ((10.0, 80.0), (14.0, 50.0)):
            component = fit.add_component("gaussian")
            component.position.value = position
            component.height.value = height
            component.fwhm_g.value = 1.3
        fit.range_region.setRegion((5.0, 20.0))
        fit.run_fit()

    def test_the_stacks_offered_are_in_the_unit_of_the_fit(self) -> None:
        # 5 to 20 meV were offered for a fit from 5 to 20 eV, and complex
        # values, whose imaginary part was dropped.
        self.run_fit()

        def add(name: str, unit: str, scale: float, data=self.data) -> str:
            array = xr.DataArray(
                data, dims=("z", "y", "x"),
                coords={"z": ("z", scale * X, {"units": unit, "long_name": "Binding energy"})},
            )
            return self.window.add_stack_to_experiment(ImageStack.from_xarray(array, name=name))

        same = add("same", "meV", 1000.0)
        others = [add("low", "meV", 1.0), add("high", "keV", 1.0), add("complex", "eV", 1.0, self.data * (1 + 1j))]
        offered = []

        def look() -> None:
            dialog = self.app.activeModalWidget()
            offered.extend(dialog.cmb_stack.itemData(index) for index in range(dialog.cmb_stack.count()))
            dialog.reject()

        QTimer.singleShot(0, look)
        QTest.mouseClick(self.fit.btn_fit_maps, Qt.MouseButton.LeftButton)
        self.assertIn(self.item_id, offered)
        self.assertIn(same, offered)
        self.assertFalse(set(others) & set(offered))

    def make_maps(self, choice: FitMapsChoice) -> list:
        before = {folder.folder_id for folder in self.window.experiment.folders("root")}
        with patch.object(FitMapsDialog, "exec", return_value=QDialog.DialogCode.Accepted), \
                patch.object(FitMapsDialog, "choice", return_value=choice):
            self.fit.btn_fit_maps.click()
        end = time.monotonic() + 30.0
        while time.monotonic() < end:
            self.app.processEvents()
            new = [f for f in self.window.experiment.folders("root") if f.folder_id not in before]
            if new:
                return new
            time.sleep(0.01)
        self.fail("the maps were not saved")

    def test_positions_for_an_axis_without_a_unit_are_in_ev(self) -> None:
        # The fit takes its energies for eV, and so a stack in keV is converted (its numbers were taken as they are).
        stack = xr.DataArray(
            self.data, dims=("z", "y", "x"),
            coords={"z": ("z", X / 1000.0, {"units": "keV", "long_name": "Binding energy"})},
        )
        item_id = self.window.add_stack_to_experiment(ImageStack.from_xarray(stack, name="in_kev"))
        wave = xr.DataArray(
            self.data[:, 0, 0], dims="energy", coords={"energy": ("energy", X, {"long_name": "Binding energy"})}
        )
        curve = self.window.experiment.add_profile(wave, name="Fe", kind="Igor wave")
        self.window.display_experiment_item(curve.item_id)
        self.window.open_peak_fit(self.window.saved_profile_windows[curve.item_id], "saved")
        self.fit = self.window.peak_fit_windows[-1]
        self.run_fit()
        options = fm.FitMapOptions(positions=True, leave_out=0.0)
        offered = self.window._fit_map_stacks(self.fit, self.fit.map_model())
        self.assertIn(item_id, [stack.item_id for stack in offered])
        [folder] = self.make_maps(FitMapsChoice(item_id, options, ("position",), "maps"))
        saved = self.window.experiment.items(folder.folder_id)
        self.assertEqual(len(saved), 2)
        for item, position in zip(saved, (10.0, 14.0)):
            attrs = item.stack.data_array.attrs
            self.assertEqual(attrs["units"], "eV")
            np.testing.assert_allclose(item.stack.data, position, atol=0.02)
            self.assertEqual(attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]["energy_unit"], "eV")

    def test_not_before_a_fit(self) -> None:
        with patch.object(QMessageBox, "information") as information:
            self.fit.btn_fit_maps.click()
        self.assertIn("Run the fit first", information.call_args.args[2])

    def test_maps_saved_as_fit_maps_gives_them(self) -> None:
        self.run_fit()
        model = self.fit.map_model()
        stacks = self.window._fit_map_stacks(self.fit, model)
        self.assertEqual([stack.item_id for stack in stacks], [self.item_id])  # not the maps
        options = fm.FitMapOptions(positions=True, position_window=0.4, leave_out=0.0)
        (folder,) = self.make_maps(FitMapsChoice(self.item_id, options, ("area", "area %", "position"), "maps"))
        self.assertEqual(folder.name, "maps")
        saved = {item.name: item for item in self.window.experiment.items(folder.folder_id)}
        names = {name: fit_map_name(f"{c.name} {kind}") for c in model.components
                 for name, kind in ((f"{c.name} area", "area"), (f"{c.name} area %", "area %"),
                                    (f"{c.name} position", "position"))}
        self.assertEqual(sorted(saved), sorted(names.values()))  # no residual: not chosen
        expected = fm.fit_maps(model, X, self.data, options)
        for key, name in names.items():
            np.testing.assert_allclose(saved[name].stack.data[0], expected.maps[key], rtol=1e-9, equal_nan=True)
        first = model.components[0].name
        area = saved[fit_map_name(f"{first} area")].stack
        self.assertEqual(area.data_array.attrs["quantity"], f"Area of {first}")
        np.testing.assert_allclose(area.data_array.coords["x"].values, np.arange(4.0) * 0.5)
        history = area.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual(history["operation"], "peak_fit_maps")
        self.assertEqual(history["map"], f"{first} area")
        self.assertEqual(history["options"]["position_window"], 0.4)
        self.assertEqual(history["kept_pixels"], 12)
        self.assertEqual(history["source"]["name"], "peaks")
        percent = saved[fit_map_name(f"{first} area %")].stack
        self.assertEqual(percent.data_array.attrs["units"], "%")
        # The heights grow across the image: so do the areas.
        self.assertTrue(np.all(np.diff(area.data[0], axis=1) > 0))
        rows = self.window.task_center._rows
        self.assertTrue(any("Finished" == bar.format() for _title, bar in rows.values()))

    def test_binned_and_a_second_folder(self) -> None:
        self.run_fit()
        options = fm.FitMapOptions(binning=2, leave_out=0.0)
        self.make_maps(FitMapsChoice(self.item_id, options, ("residual",), "maps"))
        (folder,) = self.make_maps(FitMapsChoice(self.item_id, options, ("residual",), "maps"))
        self.assertEqual(folder.name, "maps 2")
        (residual,) = self.window.experiment.items(folder.folder_id)
        self.assertEqual(residual.name, "residual")
        self.assertEqual(residual.stack.data.shape, (1, 1, 2))
        np.testing.assert_allclose(residual.stack.data_array.coords["x"].values, [0.25, 1.25])

    def test_try_pixels(self) -> None:
        self.run_fit()
        model = self.fit.map_model()
        text = self.window._try_fit_maps(self.fit, model, self.item_id, fm.FitMapOptions(leave_out=0.0))
        self.assertTrue(text.startswith("Tried 12 pixels in"), text)
        self.assertIn("solved together", text)
        self.assertIn("Area % there:", text)
        text = self.window._try_fit_maps(
            self.fit, model, self.item_id, fm.FitMapOptions(positions=True, leave_out=0.0)
        )
        self.assertIn("all 12 take about", text)

    def test_try_pixels_of_a_stack_without_signal(self) -> None:
        self.run_fit()
        model = self.fit.map_model()
        item = self.window.experiment.get(self.item_id)
        item.stack.data[...] = np.nan
        text = self.window._try_fit_maps(self.fit, model, self.item_id, fm.FitMapOptions())
        self.assertEqual(text, "The stack has no data in the fit range.")

    def test_the_energies_follow_a_calibration(self) -> None:
        self.run_fit()
        item = self.window.experiment.get(self.item_id)
        self.fit.shift_energies(0.5)  # this spectrum only
        np.testing.assert_allclose(self.window._fit_map_energies(self.fit, item), X + 0.5)
        self.fit.undo()
        # Every spectrum of its dataset: the stack moved too.
        self.window.apply_calibration(
            self.fit, Calibration(0.5, "C1", 10.5, "C1", 10.0, "dataset", True)
        )
        item = self.window.experiment.get(self.item_id)
        np.testing.assert_allclose(item.stack.z_coords, X + 0.5)
        np.testing.assert_allclose(self.window._fit_map_energies(self.fit, item), X + 0.5)

    def test_the_energies_follow_a_calibration_and_flip_stack(self) -> None:
        # In both orders: the first layer was fitted on the last one's energy.
        self.run_fit()
        calibrate = partial(
            self.window.apply_calibration, self.fit, Calibration(0.5, "C1", 10.5, "C1", 10.0, "dataset", True)
        )
        flip = self.window.flip_active_stack
        for steps in ((calibrate, flip), (flip, calibrate)):
            before = self.window._fit_map_energies(self.fit, self.window.experiment.get(self.item_id))
            for step in steps:
                self.window._set_active_window(self.item_id, self.window.stack_display_windows[self.item_id])
                step()
            item = self.window.experiment.get(self.item_id)
            energies = self.window._fit_map_energies(self.fit, item)
            np.testing.assert_allclose(energies, before[::-1] + 0.5)
            np.testing.assert_allclose(energies, item.stack.z_coords)

    def saved_profile(self) -> str:
        """The Z profile saved and shown."""
        before = {item.item_id for item in self.window.experiment.items()}
        self.window.save_z_profile()
        (saved,) = (item.item_id for item in self.window.experiment.items() if item.item_id not in before)
        self.window.display_experiment_item(saved)
        return saved

    def open_fit(self, item_id: str) -> PeakFitWindow:
        self.window.open_peak_fit(self.window.saved_profile_windows[item_id], "saved")
        return self.window.peak_fit_windows[-1]

    def calibrate(self, view, item_id: str, shift: float) -> None:
        self.window.apply_profile_calibration(
            view, Calibration(shift, "C1", 10.0 + shift, "C1", 10.0, "dataset", True), item_id
        )

    def test_the_energies_follow_an_earlier_calibration(self) -> None:
        # Of a saved profile, before Peak fitting was opened on it: the
        # stack was fitted beside its lines (2026-12-13).
        other = self.window.add_stack_to_experiment(
            ImageStack.from_xarray(self.window.experiment.get(self.item_id).stack.data_array.copy(), name="other")
        )

        def energies(fit: PeakFitWindow, item_id: str) -> np.ndarray:
            return self.window._fit_map_energies(fit, self.window.experiment.get(item_id))

        saved = self.saved_profile()
        np.testing.assert_array_equal(energies(self.open_fit(saved), self.item_id), X)
        self.calibrate(self.window.saved_profile_windows[saved], saved, 0.5)
        fit = self.open_fit(saved)
        self.assertEqual(fit.energy_shift(), 0.0)  # the profile's axis has it
        np.testing.assert_allclose(fit._x, X + 0.5)
        for item_id in (self.item_id, other):
            np.testing.assert_allclose(energies(fit, item_id), X + 0.5)
        fit.shift_energies(0.1)  # and this spectrum alone
        np.testing.assert_allclose(energies(fit, self.item_id), X + 0.6)
        fit.undo()
        # The stack's own axis is calibrated as well: not twice.
        self.calibrate(self.window.z_profile_window, self.item_id, 0.2)
        np.testing.assert_allclose(self.window.experiment.get(self.item_id).stack.z_coords, X + 0.2)
        for item_id in (self.item_id, other):
            np.testing.assert_allclose(energies(fit, item_id), X + 0.5)
        # A profile saved from it now has the stack's calibration in its axis.
        self.window.plot_z_profile()
        fit = self.open_fit(self.saved_profile())
        np.testing.assert_allclose(fit._x, X + 0.2)
        for item_id in (self.item_id, other):
            np.testing.assert_allclose(energies(fit, item_id), X + 0.2)

    def test_the_stack_of_a_saved_profile_comes_first(self) -> None:
        # It was the first one in the list (2026-12-13).
        array = self.window.experiment.get(self.item_id).stack.data_array.copy()
        second = self.window.add_stack_to_experiment(ImageStack.from_xarray(array, name="second"))
        self.window.display_experiment_item(second)
        display = self.window.stack_display_windows[second]
        self.window._set_active_window(second, display)
        display.show_roi(True)
        display.viewer.set_roi(0.0, 0.0, 1.0, 1.0)
        self.window.plot_z_profile()
        self.fit = self.open_fit(self.saved_profile())
        self.run_fit()
        seen = []

        def opened(dialog) -> QDialog.DialogCode:
            seen.append((dialog.choice().item_id, dialog.cmb_stack.count()))
            return QDialog.DialogCode.Rejected

        with patch.object(FitMapsDialog, "exec", opened):
            self.fit.btn_fit_maps.click()
        self.assertEqual(seen, [(second, 2)])

    def test_a_normalized_spectrum_with_a_shirley_background_is_refused(self) -> None:
        # The pixels are fitted as measured, where a Shirley background is not
        # the one of the normalized spectrum: areas from −4 % to −100 %, even
        # negative (hunt of 22 Dec).
        x = np.arange(700.0, 740.0, 0.2)
        y = 50.0 + 2.0 * (x - 700.0) + 30.0 * (0.5 + np.arctan((x - 710.0) / 0.5) / np.pi)
        y += pf.gaussian(x, 710.5, 60.0, 1.5)
        fit = PeakFitWindow(x, y, source_name="xas", x_label="Photon energy (eV)")
        self.addCleanup(dispose, fit)
        fit._suppress_close_save_prompt = True
        fit.set_axis_mode("xas")
        fit.set_normalized(True)
        component = fit.add_component("gaussian")
        component.position.value, component.height.value, component.fwhm_g.value = 710.5, 2.0, 1.5
        step = fit.add_component("step_arctan")
        step.position.value, step.height.value, step.fwhm_l.value = 710.0, 1.0, 1.0
        for background, refused in (
            ("shirley", "Shirley"), ("shirley_data", "Shirley (data)"),
            ("tougaard_data", "Tougaard (data)"), ("linear", None),
        ):
            with self.subTest(background=background):
                fit.set_background(background)
                fit.run_fit()
                with patch.object(QMessageBox, "information") as said, patch.object(
                    FitMapsDialog, "exec", return_value=QDialog.DialogCode.Rejected
                ):
                    self.window.open_fit_maps(fit)
                text = said.call_args.args[2]
                if refused:
                    self.assertIn(f"cannot use the {refused} background", text)
                    self.assertIn("Choose Linear", text)
                else:  # on to the stacks: none here has these energies
                    self.assertIn("need an image stack", text)


class ZScaleTests(MainWindowTestCase):
    """Fit maps from a Z profile with a Z scale of its own: the maps were
    fitted on the stack's unscaled energies, with the lines held where the
    window found them on the scaled ones (areas 10 % low for 0.5 eV; a
    stack in layer numbers was refused). Hunt of 19 Dec."""

    def test_the_maps_use_the_energies_the_window_fitted_on(self) -> None:
        energies = np.linspace(700.0, 720.0, 41)
        heights = np.array([[100.0, 200.0], [300.0, 400.0]])
        data = np.empty((41, 2, 2))
        for row in range(2):
            for column in range(2):
                data[:, row, column] = pf.gaussian(energies, 710.0, heights[row, column], 2.0) + 50.0
        # The area of a Gaussian: height × width × √(π / 4 ln 2).
        exact = heights * 2.0 * np.sqrt(np.pi / (4.0 * np.log(2.0)))
        window = self.window
        array = xr.DataArray(data, dims=("z", "y", "x"), coords={"z": np.arange(41.0), "y": np.arange(2.0), "x": np.arange(2.0)})
        item_id = window.add_stack_to_experiment(ImageStack.from_xarray(array, name="scan"))  # layer numbers
        window.display_experiment_item(item_id)
        display = window.stack_display_windows[item_id]
        window._set_active_window(item_id, display)
        display.show_roi(True)
        display.viewer.set_roi(0.0, 0.0, 1.0, 1.0)
        window.plot_z_profile()
        z_profile = window.z_profile_window
        z_profile.set_z_display_scale(start=700.0, step=0.5)  # the true energies
        window._maybe_set_1d_operations_target(z_profile)
        window.open_peak_fit()
        fit = window.peak_fit_windows[-1]
        fit.set_background("constant")
        component = fit.add_component("gaussian")
        component.position.value, component.height.value, component.fwhm_g.value = 710.2, 200.0, 2.2
        fit.range_region.setRegion((702.0, 718.0))
        fit.run_fit()
        self.assertAlmostEqual(fit.result.model.components[0].position.value, 710.0, places=3)
        np.testing.assert_allclose(window._fit_map_energies(fit, window.experiment.get(item_id)), energies)
        choice = FitMapsChoice(item_id, fm.FitMapOptions(leave_out=0.0), ("area", "residual"), "maps")
        before = {folder.folder_id for folder in window.experiment.folders("root")}
        with patch.object(FitMapsDialog, "exec", return_value=QDialog.DialogCode.Accepted), patch.object(
            FitMapsDialog, "choice", return_value=choice
        ), patch.object(QMessageBox, "information") as said:
            fit.btn_fit_maps.click()
        self.assertFalse(said.called, said.call_args)  # it was refused: no energies in the range
        end, new = time.monotonic() + 30.0, []
        while time.monotonic() < end and not new:
            QApplication.processEvents()
            time.sleep(0.01)
            new = [folder for folder in window.experiment.folders("root") if folder.folder_id not in before]
        saved = {item.name: item for item in window.experiment.items(new[0].folder_id)}
        area = next(item for name, item in saved.items() if name.endswith("area")).stack.data[0]
        np.testing.assert_allclose(area, exact, rtol=1e-5)
        np.testing.assert_allclose(saved["residual"].stack.data[0], 0.0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
