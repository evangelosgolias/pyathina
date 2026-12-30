"""Calibrate and Peak fitting after a dataset was given another scale, on
curves without an edge, near stronger peaks, and with components called as
the other curves are."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import xarray as xr
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialog

from pyathina.settings import use_isolated_settings

use_isolated_settings()

from pyathina import energy_calibration as ec
from pyathina import peak_fit as pf
from pyathina.app_peak_fit import CALIBRATION_METADATA_KEY
from pyathina.calibrate_dialog import CalibrateDialog, Calibration
from pyathina.models import ImageStack
from pyathina.operation_dialogs import DatasetScalingDialog
from pyathina.peak_fit_window import PeakFitWindow
from pyathina.spectrum_sets import SpectrumSet
from tests import test_calibrate
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose


def calibration(shift: float, apply_to: str) -> Calibration:
    return Calibration(shift, "Au 4f7/2", 84.0, "Au 4f7/2", 84.0 - shift, apply_to, True)


class FlatCurveTests(unittest.TestCase):
    x = np.linspace(-1.0, 1.0, 101)

    def refused(self, y) -> None:
        with self.assertRaisesRegex(ValueError, "no step"):
            ec.fermi_edge(self.x, y)

    def test_there_is_no_edge(self) -> None:
        for y in (np.zeros(101), np.full(101, 5.0), np.full(101, 1e-12), 3.0 - 2.0 * self.x, 1e6 + 0.1 * self.x):
            self.refused(y)

    def test_noise_is_no_edge(self) -> None:
        for seed in range(20):
            self.refused(np.random.default_rng(seed).normal(1000.0, 10.0, 101))

    def test_no_edge_at_an_end_or_wider_than_the_curve(self) -> None:
        # A smooth slope had one, in nearly every curve.
        for seed in range(20):
            counts = np.random.default_rng(seed).poisson(1000.0 * np.exp(-0.5 * (self.x + 1.0)))
            for y in (counts, 1000.0 * np.exp(-1.5 * (self.x + 1.0))):
                for binding in (True, False):
                    try:
                        edge = ec.fermi_edge(self.x, y, binding_energy=binding)
                    except ValueError:
                        continue
                    self.assertLess(abs(edge.position), 0.981)
                    self.assertLessEqual(edge.fwhm, 2.0)

    def test_fine_steps_near_the_end_of_a_coarse_scan(self) -> None:
        x = np.concatenate((np.arange(-0.09, 1.0, 0.01), np.arange(1.0, 10.0, 0.1)))
        y = 0.5 * ec.erfc(-x / (0.02 * np.sqrt(2.0)))
        self.assertAlmostEqual(ec.fermi_edge(x, y).position, 0.0, places=6)

    def test_a_weak_edge_is_one(self) -> None:
        step = 0.5 * ec.erfc(-(self.x - 0.12) / (0.08 * np.sqrt(2.0)))
        for size in (1e-9, 1.0, 1e9):
            self.assertAlmostEqual(ec.fermi_edge(self.x, size * step).position, 0.12, places=6)
            # On a large background, and in the noise of counts.
            self.assertAlmostEqual(ec.fermi_edge(self.x, size * (100.0 + step)).position, 0.12, places=5)
        noisy = step + np.random.default_rng(1).normal(0.0, 0.1, 101)
        self.assertAlmostEqual(ec.fermi_edge(self.x, noisy).position, 0.12, delta=0.05)


class SearchRangeTests(unittest.TestCase):
    def test_a_stronger_peak_just_outside(self) -> None:
        # Its highest point (every 0.5 eV) is on the edge of the range, its centre 0.2 eV beyond.
        for step in (0.5, 0.25, 0.1):
            for side in (1.0, -1.0):
                x = 284.8 + np.arange(-6.0, 6.0 + step / 2.0, step)
                y = pf.gaussian(x, 284.8 - 1.5 * side, 50.0, 1.2) + pf.gaussian(x, 284.8 + 3.2 * side, 100.0, 1.2)
                self.assertAlmostEqual(ec.find_line(x, y, 284.8).position, 284.8 - 1.5 * side, delta=0.02)
                self.assertAlmostEqual(ec.find_line(x, y).position, 284.8 + 3.2 * side, delta=0.02)

    def test_the_highest_point_outside_but_the_centre_inside(self) -> None:
        for step in (0.5, 0.1):
            x = np.arange(-6.0, 6.0 + step / 2.0, step) + 0.1
            y = pf.gaussian(x, 2.9, 100.0, 1.2) + pf.gaussian(x, -1.5, 30.0, 1.2)
            self.assertAlmostEqual(ec.find_line(x, y, 0.0).position, 2.9, delta=0.02)

    def test_a_shoulder_is_no_line_between_the_two(self) -> None:
        # Of 100 at +3.2 and a smaller one near it came a line at +2.5, where none is.
        x = 284.2 + np.arange(-6.0, 6.25, 0.5)
        for height, position in ((50.0, 1.0), (10.0, 0.3), (30.0, 1.5)):
            y = pf.gaussian(x, 287.4, 100.0, 1.2) + pf.gaussian(x, 284.2 + position, height, 1.2)
            for name, found, _error in ec.data_lines(x, y):
                near = min(abs(found - 287.4), abs(found - 284.2 - position))
                self.assertLess(near, 0.3, (height, position, name, found))
            self.assertAlmostEqual(ec.find_line(x, y).position, 287.4, delta=0.1)

    def test_only_one_outside(self) -> None:
        x = np.arange(-6.0, 6.25, 0.5)
        with self.assertRaisesRegex(ValueError, "No peak within"):
            ec.find_line(x, pf.gaussian(x, 3.2, 100.0, 1.2), 0.0)


class CurveNameTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def window(self, *names: str) -> PeakFitWindow:
        x = np.linspace(-4.0, 4.0, 161)
        window = PeakFitWindow(
            x, pf.gaussian(x, 1.0, 100.0, 1.0) + pf.gaussian(x, -1.0, 50.0, 1.0),
            source_name="scan_014", x_label="Binding energy (eV)",
        )
        self.addCleanup(dispose, window)
        window.set_background("none")
        for name, position, height in zip(names, (1.0, -1.0), (100.0, 50.0)):
            component = window.add_component("gaussian")
            component.position.value, component.height.value, component.fwhm_g.value = position, height, 1.0
            component.name = name
        window.run_fit()
        return window

    def test_each_curve_is_saved(self) -> None:
        for name in ("Fe", "data", "normalized", "fit", "background"):
            window = self.window(name, name)
            saved = []
            window.result_ready.connect(saved.extend)
            window.save_fit()
            self.assertEqual([entry[2] for entry in saved][:2], ["fit", "fit_background"])
            names = [entry[2] for entry in saved]
            self.assertEqual((len(names), len(set(names))), (4, 4), names)
            self.assertEqual([entry[3]["curve"] for entry in saved].count("fit"), 1)
            for entry, height in zip(saved, (None, 0.0, 100.0, 50.0)):
                if height is not None:
                    self.assertAlmostEqual(float(np.max(entry[1])), height, places=6)
            # The component keeps its name in the record.
            kept = saved[0][3][pf.PEAK_FIT_METADATA_KEY]["model"]["components"]
            self.assertEqual([component["name"] for component in kept], [name, name])
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "fit.csv"
                window.export_csv(path)
                lines = [line for line in path.read_text(encoding="utf-8").splitlines() if not line.startswith("#")]
            header = next(csv.reader(lines))
            self.assertEqual(len(set(header)), 6, header)

    def test_other_names_stay(self) -> None:
        self.assertEqual([name for name, _x, _y in self.window("Fe", "Co").curves()], ["data", "fit", "background", "Fe", "Co"])


class RescaledTests(MainWindowTestCase):
    stack_fit = test_calibrate.AppTests.stack_fit

    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True

    def stack(self, item_id: str):
        return self.window.experiment.get(item_id).stack

    def rescale(self, item_id: str, kind: str) -> None:
        """Change Scaling of the energies of a dataset."""
        item = self.window.experiment.get(item_id)
        axis = "z" if item.is_image else item.profile.dims[0]
        values = item.stack.z_coords if item.is_image else item.profile[axis].values
        ends = np.array([values[0], values[-1]])
        name, unit = "Binding energy", kind
        if kind == "kinetic":
            ends, name, unit = 1486.6 - ends, "Kinetic energy", "eV"
        elif kind == "renamed kinetic":  # the same numbers
            name, unit = "Kinetic energy", "eV"
        elif kind == "swapped":
            ends, unit = ends[::-1], "eV"
        elif kind == "moved":
            ends, unit = ends + 0.5 * (ends[1] - ends[0]), "eV"
        else:
            ends = ends / {"eV": 1.0, "V": 1.0, "keV": 1000.0, "meV": 0.001, "": 1.0}[kind]
        scaling = {axis: tuple(ends)}, {axis: name}, {axis: unit}
        if item.is_image:
            scaling[0].update(x=None, y=None)
        with patch.object(DatasetScalingDialog, "exec", return_value=QDialog.DialogCode.Accepted), \
                patch.object(DatasetScalingDialog, "scaling", return_value=scaling):
            self.window.set_item_scaling(item_id)
        self.app.processEvents()

    def calibrate(self, open_dialog) -> tuple[bool, float]:
        """Calibrate for the dataset: whether the dialog offers that, and its shift."""
        seen = []

        def choose() -> None:
            dialog = QApplication.activeModalWidget()
            if isinstance(dialog, CalibrateDialog):
                seen.append((dialog.apply_buttons["dataset"].isEnabled(), dialog.shift()))
                dialog.apply_buttons["dataset"].click()
                QTest.mouseClick(dialog.btn_shift, Qt.MouseButton.LeftButton)
                if dialog.isVisible():
                    dialog.reject()

        QTimer.singleShot(0, choose)
        open_dialog()
        self.assertEqual(len(seen), 1)
        return seen[0]

    def test_a_fit_from_before_moves_only_itself(self) -> None:
        for kind in ("keV", "meV", "kinetic", "renamed kinetic", "moved", "swapped"):
            with self.subTest(kind):
                item_id, fit = self.stack_fit()
                self.rescale(item_id, kind)
                before = self.stack(item_id).z_coords.copy()
                offered, shift = self.calibrate(fit.btn_calibrate.click)
                self.assertFalse(offered)
                self.assertAlmostEqual(fit.energy_shift(), shift)
                np.testing.assert_array_equal(self.stack(item_id).z_coords, before)
                fit.close()

    def test_the_same_scale_still_moves(self) -> None:
        for kind in ("eV", "", "V"):  # set to what it is; its unit taken away
            with self.subTest(kind):
                item_id, fit = self.stack_fit()
                self.rescale(item_id, kind)
                before = self.stack(item_id).z_coords.copy()
                offered, shift = self.calibrate(fit.btn_calibrate.click)
                self.assertTrue(offered)
                np.testing.assert_allclose(self.stack(item_id).z_coords, before + shift, rtol=0, atol=1e-9)
                fit.undo()
                np.testing.assert_allclose(self.stack(item_id).z_coords, before, rtol=0, atol=1e-9)
                fit.close()

    def test_fewer_or_more_layers_are_the_same_scale(self) -> None:
        item_id, fit = self.stack_fit()
        whole = self.stack(item_id)
        part = ImageStack.from_xarray(whole.data_array.isel(z=slice(5, -5)), name="part")
        self.window.experiment.update_stack(item_id, part, update_name=False, whole=True)
        self.assertFalse(fit.on_another_scale())
        watch = self.window._scale_watch(item_id)
        self.window.experiment.update_stack(item_id, whole, update_name=False, whole=True)
        self.assertFalse(watch())
        # Turned round with their energies they are the same points, and not without.
        turned = ImageStack.from_xarray(whole.data_array.isel(z=slice(None, None, -1)), name="turned")
        self.window.experiment.update_stack(item_id, turned, update_name=False, whole=True)
        self.assertFalse(watch() or fit.on_another_scale())
        self.window.experiment.update_stack(item_id, whole, update_name=False, whole=True)
        self.rescale(item_id, "swapped")
        self.assertTrue(watch() and fit.on_another_scale())

    def test_points_deleted_at_the_start_move_the_others(self) -> None:
        # As in Igor the start stays: 80 eV is another point then.
        window, ids = self.set_of_two()
        watch = self.window._scale_watch(ids[0])
        self.window._console_window().run_igor_command("DeletePoints 0, 3, Fe")
        self.assertEqual(self.window.experiment.get(ids[0]).profile.size, 158)
        self.assertTrue(watch())
        window.set_bar.show_member(0)
        self.assertFalse(window._fitted)

    def test_the_points_are_known_again(self) -> None:
        """Turned round they are the same, exchanged ends are not: with a dead
        pixel (NaN) in every layer, and with pixels of another type since."""
        item_id, fit = self.stack_fit()
        whole = self.stack(item_id).data_array.copy()
        rng = np.random.default_rng(3)
        counts = rng.poisson(200.0 + np.arange(whole.sizes["z"])[:, None, None], whole.shape)
        for data, later in (
            (np.where(np.arange(whole.sizes["x"]) == 2, np.nan, counts), np.float64),
            (counts.astype(np.uint16), np.float32), (counts.astype(np.float32) / 3.0, np.float64),
            (counts * (1.0 + 2.0j), np.complex128),
        ):
            with self.subTest(dtype=data.dtype):
                def put(array: xr.DataArray) -> None:
                    self.window.experiment.update_stack(
                        item_id, ImageStack.from_xarray(array, name="s"), update_name=False, whole=True
                    )

                stack = whole.copy(data=data)
                put(stack)
                watch = self.window._scale_watch(item_id)
                put(stack.astype(later).isel(z=slice(None, None, -1)))
                self.assertFalse(watch())
                put(stack.astype(later).isel(z=slice(3, None)))
                self.assertFalse(watch())
                put(stack.assign_coords(z=stack.z.copy(data=stack.z.values[::-1])))
                self.assertTrue(watch())
        fit.close()

    def test_undo_after_other_steps(self) -> None:
        # The values changed and layers removed or turned round: the shift still comes off.
        for layers in (slice(4, None), slice(None, None, -1)):
            item_id, fit = self.stack_fit()
            self.window.apply_calibration(fit, calibration(-0.3, "dataset"))
            array = self.stack(item_id).data_array
            changed = (2.0 * array).isel(z=layers).assign_attrs(array.attrs)
            changed.coords["z"].attrs.update(array.coords["z"].attrs)
            self.window.experiment.update_stack(
                item_id, ImageStack.from_xarray(changed, name="s"), update_name=False, whole=True
            )
            fit.undo()
            np.testing.assert_allclose(self.stack(item_id).z_coords, changed.z.values + 0.3, rtol=0, atol=1e-9)
            fit.close()

    def test_a_fit_after_layers_were_removed_moves_along(self) -> None:
        item_id, fit = self.stack_fit()
        whole = self.stack(item_id)
        part = ImageStack.from_xarray(whole.data_array.isel(z=slice(0, -2)), name="part")
        self.window.experiment.update_stack(item_id, part, update_name=False, whole=True)
        self.window.plot_z_profile()
        self.window._maybe_set_1d_operations_target(self.window.z_profile_window)
        self.window.open_peak_fit()
        other = self.window.peak_fit_windows[-1]
        self.assertEqual(other._x.size, fit._x.size - 2)
        other.set_axis_mode("kinetic")
        self.window.apply_calibration(fit, calibration(-0.3, "dataset"))
        self.assertAlmostEqual(fit.energy_shift(), -0.3)
        self.assertAlmostEqual(other.energy_shift(), -0.3)

    def test_two_fits_on_the_old_energies_move_together(self) -> None:
        item_id, fit = self.stack_fit()
        self.window.open_peak_fit()
        other = self.window.peak_fit_windows[-1]
        other.set_axis_mode("kinetic")  # the data are the same, whatever is chosen
        self.rescale(item_id, "keV")
        self.window.open_peak_fit()
        self.window.apply_calibration(fit, calibration(-0.3, "open_fits"))
        self.assertAlmostEqual(fit.energy_shift(), -0.3)
        self.assertAlmostEqual(other.energy_shift(), -0.3)

    def test_the_new_profile_moves_without_the_old_fit(self) -> None:
        for kind, per_unit in (("keV", 1000.0), ("meV", 0.001)):
            with self.subTest(kind):
                item_id, fit = self.stack_fit()
                self.rescale(item_id, kind)
                self.window.open_peak_fit()
                new = self.window.peak_fit_windows[-1]
                self.assertIsNot(new, fit)
                before = self.stack(item_id).z_coords.copy()
                _offered, shift = self.calibrate(self.window.z_profile_window.process_actions["calibrate"].trigger)
                np.testing.assert_allclose((self.stack(item_id).z_coords - before) * per_unit, shift, rtol=1e-6)
                self.assertEqual(fit.energy_shift(), 0.0)
                self.assertAlmostEqual(new.energy_shift() * per_unit, shift, places=6)
                self.assertIn("One open fit of it was not moved", self.window.statusBar().currentMessage())
                new.close()
                fit.close()

    def test_a_calibration_asked_for_it_moves_the_spectrum_only(self) -> None:
        item_id, fit = self.stack_fit()
        self.rescale(item_id, "keV")
        before = self.stack(item_id).z_coords.copy()
        self.window.apply_calibration(fit, calibration(-0.3, "dataset"))
        np.testing.assert_array_equal(self.stack(item_id).z_coords, before)
        self.assertAlmostEqual(fit.energy_shift(), -0.3)
        notes = self.stack(item_id).data_array.attrs[CALIBRATION_METADATA_KEY]
        self.assertEqual([note["applied_to"] for note in notes], ["spectrum"])

    def set_of_two(self) -> tuple[PeakFitWindow, list[str]]:
        x = np.linspace(-4.0, 4.0, 161)
        ids = []
        for name, position in (("Fe", 1.0), ("Co", 0.5)):
            axis = xr.DataArray(x, dims="energy", attrs={"units": "eV", "long_name": "Binding energy"})
            wave = xr.DataArray(pf.gaussian(x, position, 100.0, 1.0), dims="energy", coords={"energy": axis}, name=name)
            ids.append(self.window.experiment.add_profile(wave, name=name, kind="Igor wave").item_id)
        window = PeakFitWindow(x, pf.gaussian(x, 1.0, 100.0, 1.0), source_name="Fe", x_label="Binding energy (eV)")
        self.addCleanup(dispose, window)
        window.spectrum_source = self.window._set_spectrum
        group = SpectrumSet("folder:f", "f", tuple(ids), ("Fe", "Co"), "folder", "f")
        window.set_sets([group])
        window.set_bar.choose(group.key)
        window.set_background("none")
        component = window.add_component("gaussian")
        component.position.value, component.height.value, component.fwhm_g.value = 0.9, 80.0, 1.2
        window.run_fit()
        window.set_bar.show_member(1)
        window.run_fit()
        self.assertEqual(window.member_id, ids[1])
        return window, ids

    def note_of(self, window: PeakFitWindow, item_id: str) -> str:
        return dict(window.set_results()[1])[item_id][-1]

    def test_returning_to_a_spectrum_of_a_set(self) -> None:
        for kind, per_unit in (("keV", 1000.0), ("meV", 0.001), ("swapped", -1.0)):
            with self.subTest(kind):
                window, ids = self.set_of_two()
                self.rescale(ids[0], kind)
                self.assertIn("before the spectrum was changed", self.note_of(window, ids[0]))
                window.set_bar.show_member(0)
                self.assertEqual(window.member_id, ids[0])
                self.assertFalse(window._fitted)
                self.assertIn("other energies or other points after its fit", self.note_of(window, ids[0]))
                saved = []
                window.result_ready.connect(saved.extend)
                window.save_fit()
                self.assertAlmostEqual(float(np.max(saved[0][1])), 100.0, places=3)
                self.assertAlmostEqual(window.model.components[0].position.value * per_unit, 1.0, places=4)
                self.assertNotIn("other energies", self.note_of(window, ids[0]))

    def test_kinetic_energies_with_the_same_numbers(self) -> None:
        window, ids = self.set_of_two()
        self.rescale(ids[0], "renamed kinetic")
        window.set_bar.show_member(0)
        self.assertFalse(window._fitted)
        self.assertEqual(window.axis_mode(), "kinetic")

    def test_fitting_the_set_does_not_take_the_old_shift(self) -> None:
        window, ids = self.set_of_two()
        window.set_bar.show_member(0)
        self.window.apply_calibration(window, calibration(0.2, "spectrum"))
        window.set_bar.show_member(1)
        self.rescale(ids[0], "keV")
        self.assertEqual(window.fit_set(), 2)
        entry = window._set_fits[ids[0]]
        self.assertAlmostEqual(entry.result.model.components[0].position.value, 0.001, places=8)

    def test_a_spectrum_left_alone_comes_back_with_its_fit(self) -> None:
        window, ids = self.set_of_two()
        self.rescale(ids[1], "keV")
        window.set_bar.show_member(0)
        self.assertTrue(window._fitted)
        self.assertAlmostEqual(window.model.components[0].position.value, 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
