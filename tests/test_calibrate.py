"""Calibrate in Peak fitting: the dialog (reference lines from the XPS table,
typed energies, the Fermi edge, the shift, what it applies to), the shift as
a step of the fit window's history, and the main window moving the energy
axis of the spectrum's dataset, noting it in the metadata and taking it back
with Undo. Process ▾ > Calibrate energy… of a profile window: the lines
found in a curve without a fit, the dialog for them, and the dataset's
axis moved from there and taken back with ⌘Z or Edit > Undo."""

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
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialog, QInputDialog, QLabel, QMessageBox
from scipy.special import erfc

from pyathina import energy_calibration as ec
from pyathina import peak_fit as pf
from pyathina.app import MainWindow
from pyathina.app_peak_fit import CALIBRATION_METADATA_KEY
from pyathina.calibrate_dialog import (
    DATASET_ONLY,
    FERMI,
    TYPED,
    CalibrateDialog,
    Calibration,
    signed,
)
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY
from pyathina.models import ImageStack
from pyathina.operation_dialogs import DatasetScalingDialog
from pyathina.peak_fit_window import PeakFitWindow
from pyathina.shortcut_cheatsheet import native_shortcut_text
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose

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
        self.addCleanup(dispose, dialog)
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

    def test_a_typed_reference_starts_at_no_shift_to_all_digits(self) -> None:
        # The box shows 0.01 eV: 1402.12346 started at a shift of −0.003 eV,
        # with Shift enabled (hunt of 22 Dec).
        edge = ec.FermiEdge(1482.1234, 0.002, 0.2, np.zeros(3))
        dialog = self.dialog([("Au 4f7/2", 1402.12346, 0.0003)], axis="kinetic", fermi=lambda: edge)
        self.assertAlmostEqual(dialog.spin_reference.value(), 1402.12)  # looks as before
        self.assertEqual(dialog.shift(), 0.0)
        self.assertFalse(dialog.btn_shift.isEnabled())
        self.assertEqual(dialog.calibration().reference_energy, 1402.12346)
        dialog.cmb_reference.setCurrentIndex(dialog.cmb_reference.findText(FERMI))
        self.assertEqual(dialog.shift(), 0.0)  # the edge at 1482.1234
        self.assertFalse(dialog.btn_shift.isEnabled())
        dialog.spin_reference.setValue(1482.0)  # typed: the box's value
        self.assertAlmostEqual(dialog.shift(), 1482.0 - 1482.1234, places=9)
        self.assertTrue(dialog.btn_shift.isEnabled())
        self.assertEqual(dialog.calibration().reference_energy, 1482.0)
        dialog.cmb_reference.setCurrentIndex(dialog.cmb_reference.findText(TYPED))
        self.assertEqual(dialog.shift(), 0.0)  # from no shift again

    def test_the_reference_is_the_number_typed(self) -> None:
        # 16.56 is what the box shows of 16.5649: typed, it was left out, and
        # the shift stayed 0. The third decimal of 16.555 could not be typed.
        for text, tried in (("16.56", 16.56), ("16.57", 16.57), ("16.555", 16.555), ("16.565", 16.565)):
            with self.subTest(text=text):
                dialog = self.dialog([("Line", 16.5649, 0.0004)], axis="kinetic")
                self.assertEqual((dialog.spin_reference.text(), dialog.shift()), ("16.56", 0.0))
                dialog.spin_reference.selectAll()
                QTest.keyClicks(dialog.spin_reference, text)
                dialog.spin_reference.interpretText()
                self.assertEqual((dialog.spin_reference.text(), dialog.reference_energy()), (text, tried))
                self.assertAlmostEqual(dialog.shift(), tried - 16.5649, places=9)
                self.assertTrue(dialog.btn_shift.isEnabled())
                self.assertEqual(dialog.calibration().reference_energy, tried)

    def test_a_fermi_edge_whose_error_is_too_small_says_so(self) -> None:
        # Neighbours that share their noise (a spectrum from an image of the
        # dispersive plane), or few points of a counted edge.
        told = {"counted": 0, "spread": 0, "few": 0, "no noise": 0}
        for seed in range(20):
            rng = np.random.default_rng(seed)
            for name, points in (("counted", 101), ("spread", 101), ("few", 25), ("no noise", 101)):
                x = np.linspace(-1.5, 1.0, points)
                y = 50.0 + 500.0 * erfc((0.1 - x) / (np.sqrt(2.0) * 0.12))
                if name != "no noise":
                    y = rng.poisson(y).astype(float)
                if name == "spread":
                    y = np.convolve(np.pad(y, 2, mode="edge"), [0.06, 0.24, 0.4, 0.24, 0.06], mode="valid")
                edge = ec.fermi_edge(x, y)
                told[name] += bool(edge.doubt)
                if name == "few" and edge.doubt:  # (said so that it also holds on a kinetic energy axis)
                    self.assertIn("larger on the occupied side of the edge than in the dark", edge.doubt)
                if name == "spread" and seed == 0:
                    dialog = self.dialog([], fermi=lambda edge=edge: edge)
                    dialog.cmb_reference.setCurrentText(FERMI)
                    self.assertIn("the ± are too small", dialog.lbl_reference_hint.text())
                    self.assertIn("0 eV binding energy", dialog.lbl_reference_hint.text())
        self.assertGreaterEqual(told["spread"], 19)
        self.assertGreater(told["few"], 8)
        self.assertLessEqual(told["counted"], 1)
        self.assertEqual(told["no noise"], 0)

    def test_the_remark_on_a_fermi_edge_is_shown_whole(self) -> None:
        # The dialog, on the screen with a line as its reference, did not
        # grow for the longer hint of the Fermi edge: its end was cut off.
        doubt = "Neighbouring residuals are alike (smoothed data, or something missing in the model): the ± are too small."
        edge = ec.FermiEdge(0.12, 0.004, 0.19, np.zeros(3), doubt)
        dialog = self.dialog([("Au 4f7/2", AU + 0.32, 0.003)], fermi=lambda: edge)
        dialog.show()
        QApplication.processEvents()
        width = dialog.width()
        hint = dialog.lbl_reference_hint
        for reference in (FERMI, "Au 4f7/2", FERMI):
            dialog.cmb_reference.setCurrentText(reference)
            QApplication.processEvents()
            with self.subTest(reference=reference):
                self.assertEqual(doubt in hint.text(), reference == FERMI)
                self.assertGreaterEqual(hint.height(), hint.heightForWidth(hint.width()))
                self.assertEqual(dialog.width(), width)
        # Opened on the edge itself, with letters so large that Qt makes the
        # dialog narrower than it asks to be on a small screen.
        font = QApplication.font()
        self.addCleanup(QApplication.setFont, QApplication.font())
        font.setPointSize(20)
        QApplication.setFont(font)
        dialog = self.dialog([], fermi=lambda: edge)
        dialog.show()
        QApplication.processEvents()
        hint = dialog.lbl_reference_hint
        self.assertIn(doubt, hint.text())
        self.assertGreaterEqual(hint.height(), hint.heightForWidth(hint.width()))

    def test_lines_found_in_a_curve(self) -> None:
        app_settings().setValue("calibrate/apply_to", "open_fits")
        x, y = au4f()
        dialog = self.dialog(
            ec.data_lines(x, y, "binding"),
            dataset_name="Au4f_stack",
            fermi=lambda: ec.FermiEdge(0.1, None, 0.2, np.zeros(3)),
            line_label="Line in the data",
            no_line="No peak found in the curve",
            fermi_where="in the part of the curve shown",
            apply_choices=("dataset",),
        )
        labels = [label.text() for label in dialog.findChildren(QLabel)]
        self.assertIn("Line in the data", labels)
        self.assertNotIn("Line in the fit", labels)
        self.assertEqual(dialog.cmb_reference.currentText(), "Au 4f7/2")
        self.assertEqual(dialog.cmb_line.currentText(), f"Au 4f7/2 (fitted at {AU + OFFSET:.2f} eV)")
        self.assertAlmostEqual(dialog.shift(), -OFFSET, delta=0.002)
        # Only the dataset's axis can move from a profile window.
        self.assertEqual(
            {key: (button.isEnabled(), button.isChecked()) for key, button in dialog.apply_buttons.items()},
            {"spectrum": (False, False), "dataset": (True, True), "open_fits": (False, False)},
        )
        self.assertEqual(dialog.apply_buttons["open_fits"].toolTip(), DATASET_ONLY)
        dialog.cmb_reference.setCurrentText(FERMI)
        self.assertIn("in the part of the curve shown", dialog.lbl_reference_hint.text())
        dialog.cmb_reference.setCurrentText("Au 4f7/2")
        dialog._accept()
        self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
        self.assertEqual(dialog.calibration().apply_to, "dataset")
        # The choice of all three in Peak fitting stays as it was.
        self.assertEqual(app_settings().value("calibrate/apply_to"), "open_fits")
        empty = self.dialog(
            [], dataset_name="Au4f_stack", no_line="No peak found in the curve",
            apply_choices=("dataset",),
        )
        self.assertEqual(empty.cmb_line.currentText(), "No peak found in the curve")
        self.assertFalse(empty.btn_shift.isEnabled())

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
        self.addCleanup(dispose, window)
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

    def test_only_a_fitted_line_is_offered(self) -> None:
        # Before any fit Calibrate said "fitted at" for the value a line
        # started with, and shifted by it (2026-12-13).
        x, y = au4f()
        window = PeakFitWindow(x, y, source_name="Au4f", x_label="Binding energy (eV)")
        self.addCleanup(dispose, window)
        component = window.add_element_line("Au", "4f")
        component.splitting.value = 3.67
        self.assertEqual(window.line_positions(), [])
        window.run_fit()
        (name, position, error), = window.line_positions()
        self.assertEqual(name, "Au 4f7/2")
        self.assertAlmostEqual(position, AU + OFFSET, places=3)
        self.assertIsNotNone(error)
        spin = window.cards[component.uid].rows["position"].spin
        spin.setValue(84.0)  # moved by hand: no fit
        self.assertEqual(window.line_positions(), [])

    def test_the_fermi_edge_of_the_data(self) -> None:
        x = np.linspace(-1.5, 1.5, 241)
        y = 40.0 + 900.0 * 0.5 * erfc(-(x - 0.12) / (math.sqrt(2) * 0.08))
        window = PeakFitWindow(x, y, source_name="Au Fermi edge", x_label="Binding energy (eV)")
        self.addCleanup(dispose, window)
        self.assertAlmostEqual(window.fermi_edge().position, 0.12, delta=0.005)
        xas = PeakFitWindow(x + 700.0, y, source_name="XAS", x_label="Photon energy (eV)")
        self.addCleanup(dispose, xas)
        with self.assertRaisesRegex(ValueError, "XPS"):
            xas.fermi_edge()


class AppTests(MainWindowTestCase):
    CLEAR_SETTINGS = ("calibrate",)

    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True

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

    def test_two_calibrations_undone_in_turn(self) -> None:
        # Undo of the first after Undo of the second left the dataset at the
        # first shift while the window went back (review of the fifth hunt).
        item_id, fit = self.stack_fit()
        z = self.window.experiment.get(item_id).stack.z_coords.copy()
        self.calibrate(fit, calibration(0.3, "dataset"))
        self.calibrate(fit, calibration(0.2, "dataset"))
        fit.undo()
        fit.undo()
        np.testing.assert_allclose(self.window.experiment.get(item_id).stack.z_coords, z)
        self.assertEqual(fit.energy_shift(), 0.0)
        fit.redo()
        fit.redo()
        np.testing.assert_allclose(self.window.experiment.get(item_id).stack.z_coords, z + 0.5)

    def test_the_other_fits_of_the_dataset_after_undo(self) -> None:
        # Each window takes its shift back with its own Undo; the dataset's
        # axis goes with the window it was moved from. Fit maps put the
        # stack's energies on each window's spectrum whatever the order.
        item_id, fit = self.stack_fit()
        self.window.open_peak_fit()  # a second fit of the same Z profile
        second = self.window.peak_fit_windows[-1]
        self.assertEqual(second.dataset_id, item_id)
        z = self.window.experiment.get(item_id).stack.z_coords.copy()

        def map_energies(window: PeakFitWindow) -> np.ndarray:
            item = self.window.experiment.get(item_id)
            return self.window._fit_map_energies(window, item)

        self.calibrate(fit, calibration(0.3, "dataset"))
        self.assertAlmostEqual(second.energy_shift(), 0.3)
        np.testing.assert_allclose(map_energies(second), z + 0.3)
        fit.undo()  # the stack goes back, the second window keeps its shift
        np.testing.assert_allclose(self.window.experiment.get(item_id).stack.z_coords, z)
        self.assertAlmostEqual(second.energy_shift(), 0.3)
        self.assertAlmostEqual(second.spectrum_offset(), 0.3)
        np.testing.assert_allclose(map_energies(second), z + 0.3)
        np.testing.assert_allclose(map_energies(fit), z)
        second.undo()
        self.assertAlmostEqual(second.spectrum_offset(), 0.0)
        np.testing.assert_allclose(map_energies(second), z)
        # Undo in the other window first: the stack keeps the shift.
        fit.redo()
        second.redo()
        np.testing.assert_allclose(self.window.experiment.get(item_id).stack.z_coords, z + 0.3)
        second.undo()
        self.assertAlmostEqual(second.spectrum_offset(), -0.3)
        np.testing.assert_allclose(map_energies(second), z)
        np.testing.assert_allclose(map_energies(fit), z + 0.3)

    def test_fit_maps_of_another_stack_after_restore_from_backup(self) -> None:
        # The shift that Restore had taken away counted on: the lines of the
        # other stack were sought 0.6 eV beside their place, and the areas of
        # the maps were wrong without a word.
        experiment = self.window.experiment
        item_id, fit = self.stack_fit()
        z = experiment.get(item_id).stack.z_coords.copy()
        other = experiment.get(self.window.add_stack_to_experiment(
            ImageStack.from_xarray(experiment.get(item_id).stack.data_array.copy(deep=True), name="Au4f_other")
        ))
        self.window.backup_experiment_item(item_id)
        self.calibrate(fit, calibration(-0.6, "dataset"))
        np.testing.assert_allclose(self.window._fit_map_energies(fit, other), z - 0.6)
        self.window.restore_experiment_backup(item_id)
        np.testing.assert_allclose(experiment.get(item_id).stack.z_coords, z)
        np.testing.assert_allclose(self.window._fit_map_energies(fit, other), z - 0.6)
        # A fit of the restored stack is on the energies measured, and stays
        # there when the first window takes its calibration back.
        self.window.plot_z_profile()
        self.window.open_peak_fit()
        second = self.window.peak_fit_windows[-1]
        fit.undo()
        for window in (fit, second):
            for stack in (other, experiment.get(item_id)):
                np.testing.assert_allclose(self.window._fit_map_energies(window, stack), z)
        # A backup made of the calibrated stack brings its shift back.
        fit.redo()
        self.window.backup_experiment_item(item_id)
        fit.undo()
        self.window.restore_experiment_backup(item_id)
        np.testing.assert_allclose(experiment.get(item_id).stack.z_coords, z - 0.6)
        np.testing.assert_allclose(self.window._fit_map_energies(second, other), z)
        self.assertAlmostEqual(second.spectrum_offset(), 0.6)

    def test_the_shift_of_a_dataset_that_was_removed(self) -> None:
        item_id, fit = self.stack_fit()
        self.calibrate(fit, calibration(-0.6, "dataset"))
        self.assertAlmostEqual(fit.spectrum_offset(), 0.0)
        self.window._remove_items_now([self.window.experiment.get(item_id)])
        self.assertAlmostEqual(fit.spectrum_offset(), 0.0)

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


    def test_every_open_fit_over_energies_from_the_fermi_level(self) -> None:
        # E − E_F runs as kinetic energies do; it moved as binding ones.
        x, y = au4f()
        fits = {}
        for name in ("Binding energy", "Kinetic energy", "E − E_F", "Energy"):
            energy = xr.DataArray(x, dims=("energy",), attrs={"units": "eV", "long_name": name})
            wave = xr.DataArray(y, dims=("energy",), coords={"energy": energy}, name="Au4f")
            item = self.window.experiment.add_profile(wave, name="Au4f", kind="Igor wave")
            self.window.display_experiment_item(item.item_id)
            self.window.open_peak_fit(self.window.saved_profile_windows[item.item_id], "saved")
            fits[name] = self.window.peak_fit_windows[-1]

        def shifts(fitted: str) -> list:
            before = [fit.energy_shift() for fit in fits.values()]
            self.calibrate(fits[fitted], calibration(-0.5, "open_fits", keep=False))
            return [round(fit.energy_shift() - old, 9) for fit, old in zip(fits.values(), before)]

        self.assertEqual(shifts("Binding energy"), [-0.5, 0.5, 0.5, -0.5])
        self.assertIn("kinetic energies and E − E_F by +0.5 eV", self.window.statusBar().currentMessage())
        self.assertEqual(shifts("Kinetic energy"), [0.5, -0.5, -0.5, 0.5])
        self.assertEqual(shifts("E − E_F"), [0.5, -0.5, -0.5, 0.5])
        self.assertIn("(binding energies by +0.5 eV)", self.window.statusBar().currentMessage())


class FermiEdgeTests(unittest.TestCase):
    def test_the_unit_of_the_intensity_does_not_matter(self) -> None:
        # Of 1e9 counts (the sum over an area) it was 19 meV off, in A it
        # stayed where the fit was started (2026-12-13).
        x = np.linspace(-2.0, 2.0, 201)
        noise = np.random.default_rng(3).normal(0.0, 0.005, x.size)
        y = 0.1 + (1.0 + 0.1 * x) * 0.5 * erfc(-(x - 0.123) / (math.sqrt(2) * 0.1)) + noise
        expected = ec.fermi_edge(x, y)
        self.assertAlmostEqual(expected.position, 0.123, delta=3.0 * expected.position_error)
        for unit in (1e-12, 1e-8, 1e4, 1e9, 1e12):
            with self.subTest(unit=unit):
                edge = ec.fermi_edge(x, y * unit)
                self.assertAlmostEqual(edge.position, expected.position, places=7)
                self.assertAlmostEqual(edge.position_error, expected.position_error, places=7)
                self.assertAlmostEqual(edge.fwhm, expected.fwhm, places=6)
                np.testing.assert_allclose(edge.curve / unit, expected.curve, rtol=1e-6)

    def test_energies_measured_twice(self) -> None:
        # Mostly refused: the slope at a repeated energy has no end, and the
        # fit started there (2026-12-26).
        rng = np.random.default_rng(6)
        x = np.linspace(-2.0, 2.0, 81)
        loop = np.concatenate([x, x[::-1]])
        for name, energies in (
            ("one twice, below", np.insert(x, 10, x[10])),
            ("one twice, above", np.insert(x, 70, x[70])),
            ("up and down", loop),
            ("up and down, read back", loop + rng.normal(0.0, 0.02, loop.size)),
        ):
            for binding in (True, False):
                step = erfc((-1.0 if binding else 1.0) * (energies - 0.12) / (math.sqrt(2.0) * 0.17))
                for repeat in range(8):
                    with self.subTest(name=name, binding=binding, repeat=repeat):
                        counts = rng.poisson(100.0 + 1000.0 * step).astype(float)
                        edge = ec.fermi_edge(energies, counts, binding_energy=binding)
                        self.assertAlmostEqual(edge.position, 0.12, delta=0.03)
        with self.assertRaisesRegex(ValueError, "different energies"):
            ec.fermi_edge([1.0, 2.0] * 5, [1.0, 9.0] * 5)


class FindLineTests(unittest.TestCase):
    def test_a_line_near_its_reference(self) -> None:
        x, y = au4f()
        found = ec.find_line(x, y, AU, binding_energy=True)
        self.assertAlmostEqual(found.position, AU + OFFSET, delta=0.002)
        self.assertLess(found.position_error, 0.01)
        self.assertAlmostEqual(found.fwhm, 0.75, delta=0.15)
        noisy = np.random.default_rng(4).poisson(y).astype(float)
        found = ec.find_line(x, noisy, AU, binding_energy=True)
        self.assertAlmostEqual(found.position, AU + OFFSET, delta=0.02)

    def test_the_line_not_its_partner(self) -> None:
        # Au 4f5/2 lies 3.67 eV higher: within ± 3 eV the stronger 4f7/2 wins.
        for offset in (-2.5, -1.0, 1.0, 2.5):
            x, y = au4f(offset)
            found = ec.find_line(x, y, AU, binding_energy=True)
            self.assertAlmostEqual(found.position, AU + offset, delta=0.005, msg=offset)

    def test_a_spectrum_scanned_more_than_once(self) -> None:
        # With each energy twice one line was fitted over both of the doublet:
        # 55 meV too low (2026-12-26).
        x, y = au4f()
        rng = np.random.default_rng(5)
        once = ec.find_line(x, y, AU, binding_energy=True)
        for name, places in (
            ("up and down", np.r_[: x.size, x.size - 1 : -1 : -1]),
            ("three sweeps", np.tile(np.arange(x.size), 3)),
            ("one energy twice", np.r_[: x.size, 40]),
        ):
            with self.subTest(name):
                found = ec.find_line(x[places], y[places], AU, binding_energy=True)
                self.assertAlmostEqual(found.position, once.position, delta=0.002)
                self.assertAlmostEqual(found.fwhm, once.fwhm, places=9)
                counts = rng.poisson(y[places]).astype(float)
                (name, position, error), *_others = ec.data_lines(x[places], counts, "binding")
                self.assertEqual(name, "Au 4f7/2")
                self.assertAlmostEqual(position, AU + OFFSET, delta=0.02)
                self.assertLess(error, 0.01)
        with self.assertRaisesRegex(ValueError, "five points"):
            ec.find_line(np.tile(x[:3], 4), np.tile(y[:3], 4))

    def test_no_peak(self) -> None:
        x, y = au4f()
        with self.assertRaisesRegex(ValueError, "No peak within ± 3 eV of 284.80 eV"):
            ec.find_line(x, y, 284.8)
        flat = np.random.default_rng(3).poisson(np.full(x.size, 200.0)).astype(float)
        with self.assertRaisesRegex(ValueError, "No peak in the curve"):
            ec.find_line(x, flat)
        with self.assertRaisesRegex(ValueError, "five points"):
            ec.find_line(x[:4], y[:4])

    def test_the_lines_of_a_curve(self) -> None:
        x, y = au4f()
        lines = ec.data_lines(x, y, "binding")
        # The strongest peak is that line: listed once.
        self.assertEqual([name for name, _position, _error in lines], ["Au 4f7/2"])
        self.assertAlmostEqual(lines[0][1], AU + OFFSET, delta=0.002)
        # Too far from its table energy: the strongest peak only.
        x, y = au4f(5.0)
        lines = ec.data_lines(x, y, "binding")
        self.assertEqual([name for name, _position, _error in lines], [ec.STRONGEST])
        self.assertAlmostEqual(lines[0][1], AU + 5.0, delta=0.005)
        # Kinetic energies (the Shirley step rises toward low energies).
        x, y = au4f()
        kinetic = 1482.1 - x
        lines = ec.data_lines(kinetic, y, "kinetic")
        self.assertEqual([name for name, _position, _error in lines], [ec.STRONGEST])
        self.assertAlmostEqual(lines[0][1], 1482.1 - AU - OFFSET, delta=0.002)
        # XAS: the strongest peak on a sloping line.
        lines = ec.data_lines(x + 700.0, y, "xas")
        self.assertEqual([name for name, _position, _error in lines], [ec.STRONGEST])
        self.assertAlmostEqual(lines[0][1], 700.0 + AU + OFFSET, delta=0.01)


class ProfileAppTests(MainWindowTestCase):
    """Process ▾ > Calibrate energy… of the profile windows."""

    CLEAR_SETTINGS = ("calibrate",)

    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True

    def tearDown(self) -> None:
        for fit in list(self.window.peak_fit_windows):
            fit.close()
        super().tearDown()

    def z_profile(self):
        """The Z profile of an Au 4f energy stack, measured OFFSET too high."""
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
        return item_id, self.window.z_profile_window

    def calibrate(self, profile_window) -> CalibrateDialog:
        """Process ▾ > Calibrate energy…, and Shift with the dialog's first
        choices."""
        opened = []

        def shift(dialog) -> QDialog.DialogCode:
            opened.append(dialog)
            return QDialog.DialogCode.Accepted

        with patch.object(CalibrateDialog, "exec", shift):
            profile_window.process_actions["calibrate"].trigger()
        self.assertEqual(len(opened), 1)
        return opened[0]

    def energies(self, item_id: str) -> np.ndarray:
        return np.asarray(self.window.experiment.get(item_id).stack.z_coords)

    def front(self, window):
        """Edit > Undo and Redo as if ``window`` were in front."""
        return patch.multiple(
            MainWindow,
            _front_window=lambda _self: window,
            _focused_widget=lambda _self: None,
        )

    def test_the_entry_of_the_energy_curves(self) -> None:
        item_id, z = self.z_profile()
        z.process_menu.aboutToShow.emit()
        action = z.process_actions["calibrate"]
        self.assertEqual(action.text(), "Calibrate energy…")
        self.assertTrue(action.isVisible())
        self.assertTrue(action.isEnabled())
        xps = self.window._ensure_xps_profile_window(item_id)
        xps.process_menu.aboutToShow.emit()
        self.assertTrue(xps.process_actions["calibrate"].isVisible())
        self.assertFalse(xps.process_actions["calibrate"].isEnabled())
        self.assertIn("work function", xps.process_actions["calibrate"].toolTip())
        line = self.window._ensure_line_profile_window()
        line.process_menu.aboutToShow.emit()
        self.assertFalse(line.process_actions["calibrate"].isVisible())

    def test_a_z_profile_moves_its_stack(self) -> None:
        item_id, z = self.z_profile()
        z.process_actions["peak_fit"].trigger()
        fit = self.window.peak_fit_windows[-1]
        energies = self.energies(item_id).copy()
        dialog = self.calibrate(z)
        self.assertEqual(dialog.cmb_line.currentText(), f"Au 4f7/2 (fitted at {AU + OFFSET:.2f} eV)")
        shift = dialog.shift()
        self.assertAlmostEqual(shift, -OFFSET, delta=0.002)
        np.testing.assert_allclose(self.energies(item_id), energies + shift)
        # The window shows the new energies; the open fit of the stack follows.
        np.testing.assert_allclose(z._operation_profile_data()[0], energies + shift)
        self.assertAlmostEqual(fit.energy_shift(), shift)
        attrs = self.window.experiment.get(item_id).stack.data_array.attrs
        note = attrs[CALIBRATION_METADATA_KEY][0]
        self.assertEqual((note["applied_to"], note["line"], note["reference"]), ("dataset", "Au 4f7/2", "Au 4f7/2"))
        self.assertIn("Au4f_stack", note["profile"])
        self.assertEqual(attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]["operation"], "energy_calibration")
        self.assertIn(f"{native_shortcut_text('Ctrl+Z')} takes it back", self.window.statusBar().currentMessage())
        # ⌘Z in the window takes it back, ⇧⌘Z makes it again.
        keys = z.plot_widget.marquee.shortcut_handler
        self.assertTrue(keys("back", True))
        np.testing.assert_allclose(self.energies(item_id), energies)
        np.testing.assert_allclose(z._operation_profile_data()[0], energies)
        self.assertEqual(
            self.window.statusBar().currentMessage(),
            f"Took back the energy calibration of Au4f_stack ({signed(shift)} eV).",
        )
        self.assertNotIn(
            CALIBRATION_METADATA_KEY, self.window.experiment.get(item_id).stack.data_array.attrs
        )
        self.assertFalse(keys("back", False))  # nothing more to take back
        self.assertTrue(keys("redo", True))
        np.testing.assert_allclose(self.energies(item_id), energies + shift)
        # Edit > Undo with the window in front: the same step.
        with self.front(z):
            self.assertEqual(self.window._undo_target().name, "Energy Calibration")
            self.window.edit_undo()
            np.testing.assert_allclose(self.energies(item_id), energies)
            self.window.edit_redo()
        np.testing.assert_allclose(self.energies(item_id), energies + shift)
        # The open fit keeps its own step: with the stack taken back, Fit
        # maps still put the stack's energies on the fit's spectrum.
        self.assertTrue(keys("back", True))
        self.assertAlmostEqual(fit.energy_shift(), shift)
        item = self.window.experiment.get(item_id)
        np.testing.assert_allclose(self.window._fit_map_energies(fit, item), energies + shift)

    def test_a_view_change_comes_first(self) -> None:
        item_id, z = self.z_profile()
        energies = self.energies(item_id).copy()
        self.calibrate(z)
        marquee = z.plot_widget.marquee
        marquee.push_history()  # a zoom after the calibration
        z.plot_widget.getViewBox().setXRange(83.0, 86.0)
        self.assertFalse(marquee.shortcut_handler("back", False))  # ⌘Z: the view
        with self.front(z):
            self.assertEqual(self.window._undo_target().name, "View Change")
        self.assertTrue(marquee.previous_view())
        self.assertTrue(marquee.shortcut_handler("back", True))  # then the calibration
        np.testing.assert_allclose(self.energies(item_id), energies)

    def test_edit_undo_goes_on_through_the_views(self) -> None:
        # Taken back, the calibration is Redo's; Undo goes on through the
        # views, as ⌘Z does (it was greyed out).
        item_id, z = self.z_profile()
        energies = self.energies(item_id).copy()
        marquee = z.plot_widget.marquee
        marquee.push_history()  # a zoom before the calibration
        z.plot_widget.getViewBox().setXRange(83.0, 86.0)
        self.calibrate(z)
        shifted = self.energies(item_id).copy()
        self.assertTrue(marquee.shortcut_handler("back", True))  # the calibration
        np.testing.assert_allclose(self.energies(item_id), energies)
        with self.front(z):
            self.window._show_undo_entries()
            self.assertEqual(self.window.action_undo.text(), "Undo View Change")
            self.assertTrue(self.window.action_undo.isEnabled())
            self.assertEqual(self.window.action_redo.text(), "Redo Energy Calibration")
            self.window.edit_redo()
            np.testing.assert_allclose(self.energies(item_id), shifted)
            self.window.edit_undo()  # the calibration again
            np.testing.assert_allclose(self.energies(item_id), energies)
            self.window.edit_undo()  # then the view
            self.assertFalse(marquee.has_history())
            self.window._show_undo_entries()
            self.assertEqual(self.window.action_undo.text(), "Undo")
            self.assertFalse(self.window.action_undo.isEnabled())

    def test_a_saved_profile_moves_its_axis(self) -> None:
        x, y = au4f()
        energy = xr.DataArray(x, dims=("energy",), attrs={"units": "eV", "long_name": "Binding energy"})
        wave = xr.DataArray(y, dims=("energy",), coords={"energy": energy}, name="Au4f")
        item = self.window.experiment.add_profile(wave, name="Au4f", kind="Igor wave")
        self.window.display_experiment_item(item.item_id)
        self.app.processEvents()
        viewer = self.window.saved_profile_windows[item.item_id]
        shift = self.calibrate(viewer).shift()
        self.assertAlmostEqual(shift, -OFFSET, delta=0.002)
        profile = self.window.experiment.get(item.item_id).profile
        np.testing.assert_allclose(profile.coords["energy"].values, x + shift)
        self.assertEqual(len(profile.attrs[CALIBRATION_METADATA_KEY]), 1)
        np.testing.assert_allclose(viewer._operation_profile_data()[0], x + shift)
        self.assertTrue(viewer.plot_widget.marquee.shortcut_handler("back", True))
        profile = self.window.experiment.get(item.item_id).profile
        np.testing.assert_allclose(profile.coords["energy"].values, x)
        self.assertNotIn(CALIBRATION_METADATA_KEY, profile.attrs)

    def test_undo_after_the_axis_was_given_another_scale(self) -> None:
        # The shift in eV was taken from an axis in keV (0.08 became 0.40),
        # and with the wrong sign from one of kinetic energies.
        for unit, name, scaled in (
            ("keV", "Binding energy", lambda energies: energies / 1000.0),
            ("eV", "Kinetic energy", lambda energies: 1486.6 - energies),
            # (Other numbers alone, too: 80 to 95 eV became 79.7 to 94.7.)
            ("eV", "Binding energy", lambda energies: energies + [0.0, 3.0]),
            ("eV", "Binding energy", lambda energies: energies + 1.0),
        ):
            for undone_first in (False, True):
                with self.subTest(unit=unit, undone_first=undone_first):
                    item_id, z = self.z_profile()
                    self.calibrate(z)
                    keys = z.plot_widget.marquee.shortcut_handler
                    if undone_first:
                        self.assertTrue(keys("back", True))
                    ends = scaled(self.energies(item_id)[[0, -1]])
                    with patch.object(DatasetScalingDialog, "exec", return_value=QDialog.DialogCode.Accepted), \
                            patch.object(DatasetScalingDialog, "scaling", return_value=(
                                {"x": None, "y": None, "z": tuple(ends)}, {"z": name}, {"z": unit},
                            )):
                        self.window.set_item_scaling(item_id)
                    energies = self.energies(item_id).copy()
                    np.testing.assert_allclose(energies[[0, -1]], ends)
                    keys("redo" if undone_first else "back", True)
                    np.testing.assert_array_equal(self.energies(item_id), energies)
                    self.assertIn(
                        " as it is: its energies were given another scale since",
                        self.window.statusBar().currentMessage(),
                    )

    def test_undo_after_a_saved_profile_was_given_other_energies(self) -> None:
        x, y = au4f()
        energy = xr.DataArray(x, dims=("energy",), attrs={"units": "eV", "long_name": "Binding energy"})
        wave = xr.DataArray(y, dims=("energy",), coords={"energy": energy}, name="Au4f")
        item = self.window.experiment.add_profile(wave, name="Au4f", kind="Igor wave")
        self.window.display_experiment_item(item.item_id)
        viewer = self.window.saved_profile_windows[item.item_id]
        self.calibrate(viewer)
        with patch.object(DatasetScalingDialog, "exec", return_value=QDialog.DialogCode.Accepted), \
                patch.object(DatasetScalingDialog, "scaling", return_value=(
                    {"energy": (80.0, 95.0)}, {"energy": "Binding energy"}, {"energy": "eV"},
                )):
            self.window.set_item_scaling(item.item_id)
        self.assertTrue(viewer.plot_widget.marquee.shortcut_handler("back", True))
        profile = self.window.experiment.get(item.item_id).profile
        np.testing.assert_allclose(profile.coords["energy"].values, np.linspace(80.0, 95.0, x.size))
        self.assertIn("given another scale since", self.window.statusBar().currentMessage())

    def test_undo_after_a_layer_was_removed_and_energies_were_typed(self) -> None:
        # With a layer less the energies typed since were not looked at, and moved by the shift.
        for typed_first in (False, True):
            with self.subTest(typed_first=typed_first):
                item_id, z = self.z_profile()
                self.calibrate(z)
                for typing in (typed_first, not typed_first):
                    if typing:
                        ends = tuple(self.energies(item_id)[[0, -1]] + 1.0)
                        with patch.object(DatasetScalingDialog, "exec", return_value=QDialog.DialogCode.Accepted), \
                                patch.object(DatasetScalingDialog, "scaling", return_value=(
                                    {"x": None, "y": None, "z": ends}, {"z": "Binding energy"}, {"z": "eV"},
                                )):
                            self.window.set_item_scaling(item_id)
                    else:
                        self.window._set_active_window(item_id, self.window.stack_display_windows[item_id])
                        with patch("PyQt6.QtWidgets.QInputDialog.getText", return_value=("0-0", True)):
                            self.window.remove_active_images()
                energies = self.energies(item_id).copy()
                z.plot_widget.marquee.shortcut_handler("back", True)
                np.testing.assert_array_equal(self.energies(item_id), energies)
                self.assertIn("given another scale since", self.window.statusBar().currentMessage())

    def test_undo_with_an_energy_that_is_no_number(self) -> None:
        # The energies back from + 0.3217 eV differ in the last digit, past
        # 512 eV. With one that is NaN they were taken for others.
        energies = np.r_[np.nan, np.linspace(500.0, 520.0, 240)]
        axis = xr.DataArray(energies, dims=("energy",), attrs={"units": "eV", "long_name": "Binding energy"})
        wave = xr.DataArray(au4f()[1], dims=("energy",), coords={"energy": axis}, name="Fe")
        item = self.window.experiment.add_profile(wave, name="Fe", kind="Igor wave")
        self.window.display_experiment_item(item.item_id)
        self.window.saved_profile_windows[item.item_id].process_actions["peak_fit"].trigger()
        fit = self.window.peak_fit_windows[-1]
        self.window.apply_calibration(fit, calibration(0.3217, "dataset"))
        for step, shift in ((fit.undo, 0.0), (fit.redo, 0.3217), (fit.undo, 0.0)):
            step()
            np.testing.assert_allclose(
                self.window.experiment.get(item.item_id).profile.coords["energy"].values, energies + shift
            )

    def test_undo_of_the_first_of_two_calibrations_after_other_steps(self) -> None:
        # The energies of a later calibration (of another window), turned
        # round or with a layer less, are no others: each is taken back.
        item_id, z = self.z_profile()
        z.process_actions["peak_fit"].trigger()
        fit = self.window.peak_fit_windows[-1]
        before = self.energies(item_id).copy()
        shift = self.calibrate(z).shift()
        self.window.apply_calibration(fit, calibration(0.7, "dataset"))
        np.testing.assert_allclose(self.energies(item_id), before + shift + 0.7)
        self.window._set_active_window(item_id, self.window.stack_display_windows[item_id])
        self.window.flip_active_stack()
        flipped = self.energies(item_id).copy()
        keys = z.plot_widget.marquee.shortcut_handler
        self.assertTrue(keys("back", True))
        np.testing.assert_allclose(self.energies(item_id), flipped - shift)
        self.window._set_active_window(item_id, self.window.stack_display_windows[item_id])
        with patch("PyQt6.QtWidgets.QInputDialog.getText", return_value=("0-0", True)):
            self.window.remove_active_images()
        fit.undo()
        np.testing.assert_allclose(self.energies(item_id), flipped[1:] - shift - 0.7)

    def test_undo_after_setscale_in_the_console(self) -> None:
        # The same through the console (it was only seen after Change
        # Scaling…), and no "Took back" for a step that was not taken back.
        item_id, z = self.z_profile()
        before = self.energies(item_id).copy()
        self.calibrate(z)
        keys = z.plot_widget.marquee.shortcut_handler
        first, last = (float(value) for value in self.energies(item_id)[[0, -1]])
        console = self.window._console_window()
        console.run_igor_command(f'SetScale/I z {first / 1000.0!r}, {last / 1000.0!r}, "keV", Au4f_stack')
        energies = self.energies(item_id).copy()
        np.testing.assert_allclose(energies[[0, -1]], [first / 1000.0, last / 1000.0])
        for command in ("back", "redo", "back"):
            with self.subTest(command=command):
                self.assertTrue(keys(command, True))
                np.testing.assert_array_equal(self.energies(item_id), energies)
                self.assertIn(
                    " as it is: its energies were given another scale since",
                    self.window.statusBar().currentMessage(),
                )
        # In eV again, the calibration (still made) is taken back from them.
        console.run_igor_command(f'SetScale/I z {first!r}, {last!r}, "eV", Au4f_stack')
        self.assertTrue(keys("redo", True))
        self.assertTrue(keys("back", True))
        np.testing.assert_allclose(self.energies(item_id), before)
        self.assertIn("Took back the energy calibration", self.window.statusBar().currentMessage())

    def test_undo_after_the_energies_became_another_axis(self) -> None:
        # The rows in pixels, the layers after Rotate Axes, were moved by the
        # shift in eV, and the energies along y were not.
        item_id, z = self.z_profile()
        before = self.energies(item_id).copy()
        self.calibrate(z)
        shifted = self.energies(item_id).copy()
        keys = z.plot_widget.marquee.shortcut_handler

        def rotate() -> None:
            with patch.object(QInputDialog, "getItem", lambda *args: (args[3][0], True)):  # XZY
                self.window.rotate_active_axes()

        rotate()
        self.assertTrue(keys("back", True))
        self.assertIn("given another scale since", self.window.statusBar().currentMessage())
        np.testing.assert_array_equal(self.energies(item_id), np.arange(4.0))
        np.testing.assert_allclose(self.window.experiment.get(item_id).stack.y_coords, shifted)
        rotate()  # back: the layers have the energies again
        self.assertTrue(keys("redo", True))
        self.assertTrue(keys("back", True))
        np.testing.assert_allclose(self.energies(item_id), before)

    def test_undo_after_the_axis_was_only_named(self) -> None:
        # Its numbers stay, and the calibration can be taken back from them.
        item_id, z = self.z_profile()
        before = self.energies(item_id).copy()
        self.calibrate(z)
        with patch.object(DatasetScalingDialog, "exec", return_value=QDialog.DialogCode.Accepted), \
                patch.object(DatasetScalingDialog, "scaling", return_value=(
                    {"x": None, "y": None, "z": None}, {"z": "BE"}, {"z": "eV"},
                )):
            self.window.set_item_scaling(item_id)
        self.assertTrue(z.plot_widget.marquee.shortcut_handler("back", True))
        np.testing.assert_allclose(self.energies(item_id), before)

    def test_an_xps_profile_has_no_axis_to_move(self) -> None:
        item_id, _z = self.z_profile()
        energies = self.energies(item_id).copy()
        xps = self.window._ensure_xps_profile_window(item_id)
        with patch.object(QMessageBox, "information") as told:
            self.window.open_profile_calibration(xps)
        self.assertIn("work function", told.call_args.args[2])
        np.testing.assert_allclose(self.energies(item_id), energies)


if __name__ == "__main__":
    unittest.main()
