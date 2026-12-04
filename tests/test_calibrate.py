"""Calibrate in Peak fitting: the dialog (reference lines from the XPS table,
typed energies, the Fermi edge, the shift, what it applies to), the shift as
a step of the fit window's history, and the main window moving the energy
axis of the spectrum's dataset, noting it in the metadata and taking it back
with Undo."""

from __future__ import annotations

import math
import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import app_settings, use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtWidgets import QApplication, QDialog
from scipy.special import erfc

from pyathina import energy_calibration as ec
from pyathina import peak_fit as pf
from pyathina.app import MainWindow
from pyathina.app_peak_fit import CALIBRATION_METADATA_KEY
from pyathina.calibrate_dialog import FERMI, TYPED, CalibrateDialog, Calibration, signed
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY
from pyathina.models import ImageStack
from pyathina.peak_fit_window import PeakFitWindow

AU = ec.reference_energy("Au", "4f7/2")
OFFSET = 0.32  # the spectra are measured this much too high


def au4f(offset: float = OFFSET) -> tuple[np.ndarray, np.ndarray]:
    x = np.linspace(80.0, 92.0, 241)
    truth = pf.FitModel(background="shirley", binding_energy=True, fit_range=(80.0, 92.0))
    truth.components.append(
        pf.Component(
            name="Au 4f7/2", shape="voigt",
            position=pf.Parameter(AU + offset), height=pf.Parameter(1000.0),
            fwhm_g=pf.Parameter(0.6), fwhm_l=pf.Parameter(0.3),
            doublet=True, partner="Au 4f5/2",
            splitting=pf.Parameter(3.67, True), ratio=pf.Parameter(0.75, True),
        )
    )
    truth.offset.value = 100.0
    truth.shirley.value = 0.08
    return x, pf.evaluate(truth, x).total


def fitted_window(offset: float = OFFSET) -> PeakFitWindow:
    x, y = au4f(offset)
    window = PeakFitWindow(x, y, source_name="Au4f", x_label="Binding energy (eV)")
    window.add_element_line("Au", "4f").splitting.value = 3.67
    window.run_fit()
    return window


def calibration(shift: float, apply_to: str, keep: bool = True) -> Calibration:
    return Calibration(shift, "Au 4f7/2", AU, "Au 4f7/2", AU - shift, apply_to, keep)


class DialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        app_settings().remove("calibrate")

    def tearDown(self) -> None:
        app_settings().remove("calibrate")

    def dialog(self, lines, **options) -> CalibrateDialog:
        dialog = CalibrateDialog("Au4f · ROI 3", lines, **options)
        self.addCleanup(dialog.deleteLater)
        return dialog

    def test_a_line_of_the_fit_and_its_table_energy(self) -> None:
        dialog = self.dialog(
            [("Au 4f7/2", AU + 0.32, 0.003), ("Au 4f (oxide)", 85.6, None)],
            dataset_name="Au4f_stack",
        )
        references = [dialog.cmb_reference.itemText(i) for i in range(dialog.cmb_reference.count())]
        self.assertEqual(references[0], "Au 4f7/2")  # the fit's own line first
        self.assertEqual(references[1:], ["Ag 3d5/2", "Cu 2p3/2", "C 1s"])  # Fermi: none offered
        self.assertAlmostEqual(dialog.spin_reference.value(), AU)
        self.assertEqual(dialog.cmb_line.currentText(), f"Au 4f7/2 (fitted at {AU + 0.32:.2f} eV)")
        self.assertAlmostEqual(dialog.shift(), -0.32)
        self.assertIn("−0.32 eV", dialog.lbl_shift.text())
        # Every spectrum of its dataset to start with, kept in its metadata.
        self.assertTrue(dialog.apply_buttons["dataset"].isChecked())
        self.assertIn("Au4f_stack", dialog.apply_buttons["dataset"].text())
        self.assertFalse(dialog.chk_keep.isEnabled())
        self.assertTrue(dialog.chk_keep.isChecked())
        # The lab's own value.
        dialog.spin_reference.setValue(83.95)
        self.assertAlmostEqual(dialog.shift(), 83.95 - (AU + 0.32))
        dialog.apply_buttons["spectrum"].setChecked(True)
        self.assertTrue(dialog.chk_keep.isEnabled())
        dialog.chk_keep.setChecked(False)
        dialog._accept()
        self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
        chosen = dialog.calibration()
        self.assertEqual((chosen.reference, chosen.line, chosen.apply_to, chosen.keep),
                         ("Au 4f7/2", "Au 4f7/2", "spectrum", False))
        self.assertAlmostEqual(chosen.reference_energy, 83.95)
        self.assertAlmostEqual(chosen.fitted_energy, AU + 0.32)
        # The next dialog remembers what it applied to and keep.
        again = self.dialog([("C 1s", 285.1, None)], dataset_name="C1s")
        self.assertEqual(again.cmb_reference.currentText(), "C 1s")
        self.assertTrue(again.apply_buttons["spectrum"].isChecked())
        self.assertFalse(again.chk_keep.isChecked())

    def test_the_fermi_edge_and_no_dataset(self) -> None:
        edge = ec.FermiEdge(0.12, 0.004, 0.19, np.zeros(3))
        dialog = self.dialog([], fermi=lambda: edge, dataset_note="An XPS profile")
        self.assertEqual(dialog.cmb_reference.currentText(), FERMI)  # no line: the edge
        self.assertFalse(dialog.cmb_line.isEnabled())
        self.assertIn("fitted at 0.120 ± 0.004 eV", dialog.cmb_line.currentText())
        self.assertAlmostEqual(dialog.shift(), -0.12)
        self.assertFalse(dialog.apply_buttons["dataset"].isEnabled())
        self.assertEqual(dialog.apply_buttons["dataset"].toolTip(), "An XPS profile")
        self.assertTrue(dialog.apply_buttons["spectrum"].isChecked())
        self.assertFalse(dialog.chk_keep.isEnabled())  # nothing to keep it in
        self.assertEqual(dialog.calibration().line, FERMI)

        def fails():
            raise ValueError("The Fermi edge needs at least eight points.")

        failing = self.dialog([], fermi=fails)
        self.assertIn("eight points", failing.cmb_line.currentText())
        self.assertIsNone(failing.shift())
        self.assertFalse(failing.btn_shift.isEnabled())

    def test_kinetic_energies_are_typed(self) -> None:
        dialog = self.dialog([("Au 4f7/2", 1402.3, None)], axis="kinetic")
        self.assertEqual(dialog.cmb_reference.currentText(), TYPED)
        self.assertAlmostEqual(dialog.spin_reference.value(), 1402.3)  # no shift yet
        self.assertFalse(dialog.btn_shift.isEnabled())
        dialog.spin_reference.setValue(1402.0)
        self.assertAlmostEqual(dialog.shift(), -0.3)
        self.assertTrue(dialog.btn_shift.isEnabled())

    def test_signed(self) -> None:
        self.assertEqual(signed(-0.32), "−0.32")
        self.assertEqual(signed(0.05), "+0.05")
        self.assertEqual(signed(0.0), "0")


class WindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_a_shift_is_a_step_undo_takes_back(self) -> None:
        window = fitted_window()
        self.addCleanup(window.deleteLater)
        x = window._x.copy()
        fitted = window.model.components[0].position.value
        self.assertAlmostEqual(fitted, AU + OFFSET, places=3)
        area = pf.component_table(window.result.model)[0]["area"]
        steps = []
        window.calibration_stepped.connect(lambda before, after: steps.append((before, after)))
        window.shift_energies(AU - fitted, calibration=7)
        self.assertAlmostEqual(window.energy_shift(), AU - fitted)
        np.testing.assert_allclose(window._x, x + AU - fitted)
        self.assertAlmostEqual(window.model.components[0].position.value, AU)
        self.assertAlmostEqual(window.result.model.components[0].position.value, AU)
        self.assertAlmostEqual(pf.component_table(window.result.model)[0]["area"], area)
        np.testing.assert_allclose(window.model.fit_range, (80.0 + AU - fitted, 92.0 + AU - fitted))
        # Fitting again finds the line where it belongs.
        window.run_fit()
        self.assertAlmostEqual(window.model.components[0].position.value, AU, places=3)
        window.undo()  # the fit
        self.assertEqual(steps, [])
        window.undo()  # the shift
        self.assertEqual(steps, [(7, 0)])
        np.testing.assert_allclose(window._x, x)
        self.assertAlmostEqual(window.model.components[0].position.value, fitted)
        self.assertEqual(window.energy_shift(), 0.0)
        window.redo()
        self.assertEqual(steps, [(7, 0), (0, 7)])
        self.assertAlmostEqual(window.model.components[0].position.value, AU)
        # Saved, the fit keeps the shift.
        payloads = []
        window.result_ready.connect(payloads.append)
        window.save_fit()
        record = payloads[0][0][3][pf.PEAK_FIT_METADATA_KEY]
        self.assertAlmostEqual(record["energy_shift"], AU - fitted)

    def test_the_fermi_edge_of_the_data(self) -> None:
        x = np.linspace(-1.5, 1.5, 241)
        y = 40.0 + 900.0 * 0.5 * erfc(-(x - 0.12) / (math.sqrt(2) * 0.08))
        window = PeakFitWindow(x, y, source_name="Au Fermi edge", x_label="Binding energy (eV)")
        self.addCleanup(window.deleteLater)
        self.assertAlmostEqual(window.fermi_edge().position, 0.12, delta=0.005)
        xas = PeakFitWindow(x + 700.0, y, source_name="XAS", x_label="Photon energy (eV)")
        self.addCleanup(xas.deleteLater)
        with self.assertRaisesRegex(ValueError, "XPS"):
            xas.fermi_edge()


class AppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        app_settings().remove("calibrate")
        self.window = MainWindow()
        self.window._suppress_close_save_prompt = True

    def tearDown(self) -> None:
        self.window.close()
        self.window.deleteLater()
        self.app.processEvents()
        app_settings().remove("calibrate")

    def stack_fit(self) -> tuple[str, PeakFitWindow]:
        """A Peak fitting window on the Z profile of an Au 4f energy stack."""
        x, y = au4f()
        data = np.broadcast_to(y[:, None, None], (x.size, 4, 5)).astype(np.float32)
        stack = xr.DataArray(data, dims=("z", "y", "x"), coords={"z": x, "y": np.arange(4.0), "x": np.arange(5.0)})
        stack.coords["z"].attrs.update(long_name="Binding energy", units="eV")
        item_id = self.window.add_stack_to_experiment(ImageStack.from_xarray(stack, name="Au4f_stack"))
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.app.processEvents()
        self.window._set_active_window(item_id, display)
        display.show_roi(True)
        display.viewer.set_roi(1.0, 1.0, 2.0, 2.0)
        self.window.plot_z_profile()
        self.window._maybe_set_1d_operations_target(self.window.z_profile_window)
        self.window.open_peak_fit()
        fit = self.window.peak_fit_windows[-1]
        fit.add_element_line("Au", "4f").splitting.value = 3.67
        fit.run_fit()
        return item_id, fit

    def calibrate(self, fit: PeakFitWindow, chosen: Calibration) -> None:
        with patch.object(CalibrateDialog, "exec", return_value=QDialog.DialogCode.Accepted), \
                patch.object(CalibrateDialog, "calibration", return_value=chosen):
            fit.btn_calibrate.click()

    def test_every_spectrum_of_its_dataset(self) -> None:
        item_id, fit = self.stack_fit()
        self.assertEqual(fit.dataset_id, item_id)
        z = self.window.experiment.get(item_id).stack.z_coords.copy()
        shift = AU - fit.model.components[0].position.value
        self.calibrate(fit, calibration(shift, "dataset"))
        item = self.window.experiment.get(item_id)
        np.testing.assert_allclose(item.stack.z_coords, z + shift)
        history = item.stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual(history["operation"], "energy_calibration")
        self.assertAlmostEqual(history["shift"], shift)
        notes = item.stack.data_array.attrs[CALIBRATION_METADATA_KEY]
        self.assertEqual([note["applied_to"] for note in notes], ["dataset"])
        self.assertAlmostEqual(notes[0]["shift_ev"], shift)
        self.assertAlmostEqual(fit.energy_shift(), shift)
        self.assertAlmostEqual(fit.model.components[0].position.value, AU, places=3)
        # A new Z profile of the stack is calibrated too.
        self.window.plot_z_profile()
        x, _y, _extra = self.window.z_profile_window._operation_profile_data()
        np.testing.assert_allclose(x, z + shift)
        self.assertIn("Au4f_stack", self.window.statusBar().currentMessage())
        # Undo in the fit window takes the dataset's part back too.
        fit.undo()
        item = self.window.experiment.get(item_id)
        np.testing.assert_allclose(item.stack.z_coords, z)
        self.assertNotIn(CALIBRATION_METADATA_KEY, item.stack.data_array.attrs)
        self.assertTrue(item.stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]["undo"])
        self.assertEqual(fit.energy_shift(), 0.0)
        fit.redo()
        item = self.window.experiment.get(item_id)
        np.testing.assert_allclose(item.stack.z_coords, z + shift)
        self.assertEqual(len(item.stack.data_array.attrs[CALIBRATION_METADATA_KEY]), 1)
        fit.undo()
        fit.undo()  # the fit, not a calibration: the dataset stays
        np.testing.assert_allclose(self.window.experiment.get(item_id).stack.z_coords, z)

    def test_this_spectrum_or_every_open_fit(self) -> None:
        item_id, fit = self.stack_fit()
        second = self.stack_fit()[1]
        z = self.window.experiment.get(item_id).stack.z_coords.copy()
        # This spectrum: the dataset keeps its axis, a note if asked.
        self.calibrate(fit, calibration(-0.3, "spectrum", keep=True))
        self.assertAlmostEqual(fit.energy_shift(), -0.3)
        self.assertEqual(second.energy_shift(), 0.0)
        stack = self.window.experiment.get(item_id).stack
        np.testing.assert_allclose(stack.z_coords, z)
        self.assertEqual([n["applied_to"] for n in stack.data_array.attrs[CALIBRATION_METADATA_KEY]], ["spectrum"])
        fit.undo()
        self.assertNotIn(CALIBRATION_METADATA_KEY, self.window.experiment.get(item_id).stack.data_array.attrs)
        # Every open fit: each window moves, each with its own step.
        self.calibrate(second, calibration(0.2, "open_fits", keep=False))
        self.assertAlmostEqual(fit.energy_shift(), 0.2)
        self.assertAlmostEqual(second.energy_shift(), 0.2)
        self.assertNotIn(CALIBRATION_METADATA_KEY, self.window.experiment.get(item_id).stack.data_array.attrs)
        fit.undo()
        self.assertEqual(fit.energy_shift(), 0.0)
        self.assertAlmostEqual(second.energy_shift(), 0.2)

    def test_a_saved_profile_moves_its_axis(self) -> None:
        x, y = au4f()
        energy = xr.DataArray(x, dims=("energy",), attrs={"units": "eV", "long_name": "Binding energy"})
        wave = xr.DataArray(y, dims=("energy",), coords={"energy": energy}, name="Au4f")
        item = self.window.experiment.add_profile(wave, name="Au4f", kind="Igor wave")
        self.window.display_experiment_item(item.item_id)
        self.app.processEvents()
        viewer = self.window.saved_profile_windows[item.item_id]
        self.window.open_peak_fit(viewer, "saved")
        fit = self.window.peak_fit_windows[-1]
        self.assertEqual(fit.dataset_id, item.item_id)
        self.calibrate(fit, calibration(-0.25, "dataset"))
        profile = self.window.experiment.get(item.item_id).profile
        np.testing.assert_allclose(profile.coords["energy"].values, x - 0.25)
        self.assertEqual(profile.coords["energy"].attrs["units"], "eV")
        self.assertEqual(len(profile.attrs[CALIBRATION_METADATA_KEY]), 1)
        fit.undo()
        profile = self.window.experiment.get(item.item_id).profile
        np.testing.assert_allclose(profile.coords["energy"].values, x)
        self.assertNotIn(CALIBRATION_METADATA_KEY, profile.attrs)


if __name__ == "__main__":
    unittest.main()
