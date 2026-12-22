"""Eighth bug hunt (22 December 2026): each test failed before its fix."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from tests.qt_cleanup import dispose


class _Qt(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PyQt6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])


class ElementLineOnAKeVAxisTests(_Qt):
    def test_the_partner_is_13_1_ev_away_not_13_1_kev(self) -> None:
        from pyathina.peak_fit_window import PeakFitWindow

        x = np.linspace(0.700, 0.730, 301)
        window = PeakFitWindow(x, np.ones_like(x), source_name="Fe", x_label="Photon energy (keV)")
        self.addCleanup(dispose, window)
        component = window.add_element_line("Fe", "2p")
        self.assertAlmostEqual(component.splitting.value, 0.0131)
        x = np.linspace(700.0, 730.0, 301)
        in_ev = PeakFitWindow(x, np.ones_like(x), source_name="Fe", x_label="Photon energy (eV)")
        self.addCleanup(dispose, in_ev)
        self.assertAlmostEqual(in_ev.add_element_line("Fe", "2p").splitting.value, 13.1)

    def test_a_binding_axis_in_kev_places_the_line_in_kev(self) -> None:
        from pyathina.peak_fit_window import PeakFitWindow

        x = np.linspace(0.925, 0.960, 351)
        window = PeakFitWindow(x, np.ones_like(x), source_name="Cu", x_label="Binding energy (keV)")
        self.addCleanup(dispose, window)
        component = window.add_element_line("Cu", "2p")
        self.assertAlmostEqual(component.position.value, 0.9327)
        self.assertAlmostEqual(component.splitting.value, 0.0198)


class CalibrateOnAKeVAxisTests(_Qt):
    def test_the_dialog_works_in_ev_and_the_axis_moves_in_kev(self) -> None:
        # +707.394 eV was added to 0.706 keV (Process ▾ > Calibrate energy…).
        self.calibrate("keV", 1000.0)

    def test_an_axis_in_mev(self) -> None:
        self.calibrate("meV", 0.001)

    def calibrate(self, unit: str, per_unit: float) -> None:
        from unittest import mock

        import xarray as xr
        from PyQt6.QtWidgets import QDialog

        from pyathina.app import MainWindow
        from pyathina.calibrate_dialog import CalibrateDialog
        from pyathina.models import ImageStack

        window = MainWindow()
        window._suppress_close_save_prompt = True
        self.addCleanup(window.deleteLater)
        self.addCleanup(window.close)
        energies = np.linspace(695.0, 725.0, 301) / per_unit
        spectrum = 1 + 5 * np.exp(-0.5 * ((energies * per_unit - 706.1) / 0.6) ** 2)
        data = np.broadcast_to(spectrum[:, None, None], (energies.size, 4, 5)).astype(np.float32)
        array = xr.DataArray(data, dims=("z", "y", "x"), coords={"z": energies, "y": np.arange(4.0), "x": np.arange(5.0)})
        array.coords["z"].attrs.update(long_name="Photon energy", units=unit)
        item_id = window.add_stack_to_experiment(ImageStack.from_xarray(array, name="Fe_L3"))
        window.display_experiment_item(item_id)
        display = window.stack_display_windows[item_id]
        window._set_active_window(item_id, display)
        display.show_roi(True)
        display.viewer.set_roi(1.0, 1.0, 2.0, 2.0)
        window.plot_z_profile()
        seen = {}

        def run(dialog):
            seen["line"] = dialog.cmb_line.itemData(0)
            typed = [i for i in range(dialog.cmb_reference.count()) if "Typed" in dialog.cmb_reference.itemText(i)]
            dialog.cmb_reference.setCurrentIndex(typed[0])
            dialog.spin_reference.setValue(708.1)
            seen["shift"] = dialog.shift()
            return QDialog.DialogCode.Accepted

        with mock.patch.object(CalibrateDialog, "exec", run):
            window.open_profile_calibration(window.z_profile_window)
        self.assertAlmostEqual(seen["shift"], 2.0, delta=0.02)  # eV
        z = window.experiment.get(item_id).stack.z_coords
        np.testing.assert_allclose((z - energies) * per_unit, seen["shift"], atol=1e-6)
        note = window.experiment.get(item_id).stack.data_array.attrs["pyathina_energy_calibration"][-1]
        self.assertAlmostEqual(note["shift_axis"], seen["shift"] / per_unit)


class EnergyUnitTests(unittest.TestCase):
    def test_ev_in_one_unit(self) -> None:
        from pyathina.energy_calibration import ev_per_unit
        from pyathina.models import ev_in, unit_scale

        for unit, value in (
            ("eV", 1.0), ("keV", 1000.0), ("KeV", 1000.0), (" meV ", 0.001), ("mev", 0.001),
            ("MeV", 1.0e6), ("nm", None), ("", None),
        ):
            self.assertEqual(ev_in(unit), value, unit)
            self.assertEqual(ev_per_unit(f"Energy ({unit})"), value or 1.0, unit)
        self.assertEqual(ev_per_unit("Energy"), 1.0)
        self.assertEqual((unit_scale("keV", "eV"), unit_scale("eV", "keV")), (1000.0, 0.001))
        self.assertAlmostEqual(unit_scale("eV", "meV"), 1000.0)
        self.assertEqual((unit_scale("nm", "eV"), unit_scale("nm", "nm")), (None, 1.0))


class StackSelectedImagesUnitsTests(unittest.TestCase):
    def test_images_in_other_units_are_refused(self) -> None:
        # A µm and an nm image became one stack in µm without a word.
        import xarray as xr

        from pyathina.experiment import Experiment
        from pyathina.models import ImageStack

        def image(units: str) -> ImageStack:
            array = xr.DataArray(
                np.ones((1, 3, 4)), dims=("z", "y", "x"),
                coords={"z": [0.0], "y": np.arange(3.0), "x": np.arange(4.0)},
            )
            for axis in ("x", "y"):
                array.coords[axis].attrs["units"] = units
            return ImageStack.from_xarray(array, name=units)

        experiment = Experiment()
        first = experiment.add_stack(image("µm"), name="a")
        second = experiment.add_stack(image("nm"), name="b")
        with self.assertRaisesRegex(ValueError, "units"):
            experiment.stack_items([first.item_id, second.item_id])
        third = experiment.add_stack(image("µm"), name="c")
        experiment.stack_items([first.item_id, third.item_id])


class ParticlesOnAnUnevenAxisTests(unittest.TestCase):
    def test_each_particle_has_the_area_of_its_own_pixels(self) -> None:
        # Both 6 × 6 px particles got the mean pixel's area (10.108 µm²).
        from pyathina.particle_analysis import analyze_particles

        steps = np.r_[np.full(20, 0.1), np.full(20, 1.0)]
        x = np.concatenate([[0.0], np.cumsum(steps)])[:40]
        y = np.arange(20) * 0.5
        image = np.zeros((20, 40))
        image[7:13, 5:11] = 1.0   # 0.1 µm steps: 6 × 0.1 by 6 × 0.5
        image[7:13, 27:33] = 1.0  # 1 µm steps: 6 × 1 by 6 × 0.5
        result = analyze_particles(
            image, x_coords=x, y_coords=y, gaussian_sigma=0.0, watershed_enabled=False,
            exclude_border=True, min_area=4, threshold_method="manual", manual_threshold=0.5,
        )
        areas = sorted(m["area"] for m in result.measurements)
        np.testing.assert_allclose(areas, [1.8, 18.0])
        # Even axes as before.
        even = analyze_particles(
            image, x_coords=np.arange(40) * 0.2, y_coords=y, gaussian_sigma=0.0, watershed_enabled=False,
            exclude_border=True, min_area=4, threshold_method="manual", manual_threshold=0.5,
        )
        np.testing.assert_allclose([m["area"] for m in even.measurements], [3.6, 3.6])


class CalibrateEveryOpenFitInMixedUnitsTests(_Qt):
    def test_each_window_moves_by_the_shift_in_its_own_unit(self) -> None:
        # Every open fit, chosen in a keV window, moved an eV window by
        # 0.002 eV for +2 eV (review of the eighth hunt); chosen in an eV
        # window, a keV one by 2 keV.
        from pyathina.app import MainWindow
        from pyathina.calibrate_dialog import Calibration
        from pyathina.peak_fit_window import PeakFitWindow

        window = MainWindow()
        window._suppress_close_save_prompt = True
        self.addCleanup(window.deleteLater)
        self.addCleanup(window.close)
        x_kev = np.linspace(0.700, 0.730, 301)
        x_ev = x_kev * 1000.0
        kev = PeakFitWindow(x_kev, np.ones_like(x_kev), source_name="keV", x_label="Photon energy (keV)")
        ev = PeakFitWindow(x_ev, np.ones_like(x_ev), source_name="eV", x_label="Photon energy (eV)")
        self.addCleanup(dispose, kev)
        x_mev = x_ev * 1000.0
        mev = PeakFitWindow(x_mev, np.ones_like(x_mev), source_name="meV", x_label="Photon energy (meV)")
        self.addCleanup(dispose, ev)
        self.addCleanup(dispose, mev)
        window.peak_fit_windows[:] = [kev, ev, mev]
        self.addCleanup(window.peak_fit_windows.clear)
        window.apply_calibration(kev, Calibration(2.0, "typed", 709.0, "", 707.0, "open_fits", False))
        self.assertAlmostEqual(kev.energy_shift(), 0.002)
        self.assertAlmostEqual(ev.energy_shift(), 2.0)
        self.assertAlmostEqual(mev.energy_shift(), 2000.0)
        window.apply_calibration(ev, Calibration(-1.0, "typed", 708.0, "", 709.0, "open_fits", False))
        self.assertAlmostEqual(kev.energy_shift(), 0.001)
        self.assertAlmostEqual(ev.energy_shift(), 1.0)
        self.assertAlmostEqual(mev.energy_shift(), 1000.0)


if __name__ == "__main__":
    unittest.main()
