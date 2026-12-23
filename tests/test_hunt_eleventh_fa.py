"""The eleventh hunt, FA: XPS in a PEEM, from the DAT file to atomic percent.
The right answers are worked out by hand."""

from __future__ import annotations

import os
import struct
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtCore import QPointF
from PyQt6.QtWidgets import QApplication

from pyathina.image_operations import average_stack, bin_stack, remove_stack_layers, select_stack_layers
from pyathina.io import load_stack_from_dat, load_stacks_from_files
from pyathina.models import ImageStack
from pyathina.xpsprofile import (
    XPSProfileWindow,
    metadata_number,
    photon_energy_from_metadata,
    start_voltage_from_metadata,
)
from tests.main_window_case import MainWindowTestCase
from tests.test_elmitec import _file_header, _fov_field, _standard_field


def write_dat(path: Path, frames, start_voltages, photon_energies=None) -> Path:
    """A DAT file of images with a start voltage each, and a photon energy."""
    frames = np.atleast_3d(np.asarray(frames, dtype="<u2").T).T
    with path.open("wb") as handle:
        handle.write(_file_header(width=frames.shape[2], height=frames.shape[1], images=len(frames)))
        for index, frame in enumerate(frames):
            raw = bytearray(288)
            struct.pack_into("<HH", raw, 0, 288, 7)
            struct.pack_into("<H", raw, 26, 2)
            fields = _standard_field(38, "Start Voltage", "1", start_voltages[index])
            if photon_energies is not None:
                fields += _standard_field(60, "Photon Energy", "0", photon_energies[index])
            fields += _fov_field("25 um") + b"\xff"
            raw[28 : 28 + len(fields)] = fields
            handle.write(raw)
            handle.write(frame.tobytes())
    return path


class EnergiesOfAJoinedStackTests(unittest.TestCase):
    """FA1: in a stack joined from files, the start voltage and photon energy
    in the metadata were the last file's for every layer."""

    def _joined(self, *files) -> dict:
        return dict(load_stacks_from_files([str(path) for path in files]).data_array.attrs)

    def test_each_layer_has_those_of_its_file(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            ones = np.ones((2, 3))
            files = [
                write_dat(Path(folder) / f"s{k}.dat", ones, [108.0 + 2 * k], [198.0 + 2 * k])
                for k in range(3)
            ]
            attrs = self._joined(*files)
            # A file of three images and one of a single image: four layers.
            several = write_dat(Path(folder) / "a.dat", np.ones((3, 2, 3)), [100.0, 101.0, 102.0], [90.0] * 3)
            mixed = self._joined(several, files[0])
        self.assertEqual([start_voltage_from_metadata(attrs, (k, 3)) for k in range(3)], [108.0, 110.0, 112.0])
        self.assertEqual([photon_energy_from_metadata(attrs, (k, 3)) for k in range(3)], [198.0, 200.0, 202.0])
        self.assertEqual(
            [start_voltage_from_metadata(mixed, (k, 4)) for k in range(4)], [100.0, 101.0, 102.0, 108.0]
        )

    def test_an_image_made_of_the_layers(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            stack = load_stacks_from_files([
                write_dat(Path(folder) / f"s{k}.dat", np.ones((2, 3)), [108.0 + 2 * k], [200.0]) for k in range(3)
            ])
        # As recorded, and as a stack joined until 1.51 knows it: in its files' metadata only.
        for joined_before, mean, of_two in ((False, 110.0, 109.0), (True, None, None)):
            if joined_before:
                for name in ("Start Voltage", "Photon Energy"):
                    del stack.data_array.attrs[name]
            for image, expected in (
                (average_stack(stack), mean),
                (bin_stack(stack, (2, 1, 1), source_name="s"), of_two),
                (select_stack_layers(stack, [1], source_name="s"), 110.0),
            ):
                attrs = dict(image.data_array.attrs)
                self.assertEqual(start_voltage_from_metadata(attrs, (0, 1)), expected)
                self.assertEqual(photon_energy_from_metadata(attrs, (0, 1)), 200.0)  # of all three
            left = dict(remove_stack_layers(stack, [0], source_name="s").data_array.attrs)
            self.assertEqual([start_voltage_from_metadata(left, (k, 2)) for k in range(2)], [110.0, 112.0])


class PhotonEnergyOfADatFileTests(unittest.TestCase):
    """FA2: a photon energy recorded in a DAT file was read and dropped."""

    def test_it_is_in_the_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            several = load_stack_from_dat(
                write_dat(Path(folder) / "a.dat", np.ones((3, 2, 3)), [100.0] * 3, [190.0, 200.0, 210.0])
            )
            one = load_stack_from_dat(write_dat(Path(folder) / "b.dat", np.ones((2, 3)), [100.0], [190.0]))
            none = load_stack_from_dat(write_dat(Path(folder) / "c.dat", np.ones((2, 3)), [100.0]))
        self.assertEqual(
            [photon_energy_from_metadata(several.data_array.attrs, (k, 3)) for k in range(3)],
            [190.0, 200.0, 210.0],
        )
        self.assertEqual(photon_energy_from_metadata(one.data_array.attrs), 190.0)
        self.assertNotIn("Photon Energy", none.data_array.attrs)


class UnitsOfRecordedEnergiesTests(unittest.TestCase):
    """FA3: a photon energy recorded in keV was taken for one in eV."""

    def test_they_are_in_ev(self) -> None:
        for units, expected in (("keV", 1200.0), ("eV", 1.2), ("", 1.2), ("meV", 0.0012)):
            attrs = {"Photon Energy": {"value": 1.2, "units": units}}
            self.assertAlmostEqual(photon_energy_from_metadata(attrs), expected)
        self.assertAlmostEqual(start_voltage_from_metadata({"Start Voltage": {"value": 0.11, "units": "kV"}}), 110.0)
        self.assertAlmostEqual(metadata_number({"EPP": {"value": 20.0, "units": "meV/px"}}, ("EPP",)), 0.02)
        attrs = {"hv": {"value": [0.7, 0.71], "units": "keV"}}
        self.assertAlmostEqual(photon_energy_from_metadata(attrs, (1, 2)), 710.0)


class PhotonEnergyOfTheAxisTests(MainWindowTestCase):
    """FA4: over a stack scanned in photon energy, an XPS profile kept the
    photon energy typed for the first layer: binding energies 5 eV off."""

    def test_binding_energies_follow_the_layer(self) -> None:
        columns = np.arange(100.0)
        # A line at 84 eV binding energy: 200 - 84 - 4 = 112 eV at column 50 of
        # the first layer, 5 eV (50 px) further on in each next one.
        image = [np.exp(-0.5 * ((columns - 30.0 - 25.0 * k) / 3.0) ** 2) * np.ones((20, 100)) for k in range(3)]
        for units, scale in (("eV", 1.0), ("keV", 1e-3)):
            array = ImageStack(np.array(image), name="resonant").data_array
            z = array.coords["z"].copy(data=np.array([200.0, 202.5, 205.0]) * scale)
            z.attrs = {"long_name": "Photon energy", "units": units}
            array = array.assign_coords(z=z)
            array.attrs = {"Start Voltage": 112.0, "Energy Per Pixel": 0.1, "Work Function": 4.0}
            item_id = self.window.add_stack_to_experiment(ImageStack.from_xarray(array, name="resonant"))
            self.window.display_experiment_item(item_id)
            display = self.window.stack_display_windows[item_id]
            self.window._set_active_window(item_id, display)
            display.viewer._set_line_roi_points(QPointF(5.0, 10.0), QPointF(95.0, 10.0))
            display.viewer.set_line_profile_defined(True)
            self.window.launch_xps_profile()
            profile = self.window.xps_profile_windows[item_id]
            display.viewer.show_xps_scale_markers((10.0, 10.0), (50.0, 10.0))  # the middle: column 30
            profile.set_scale_markers_visible(True)
            self.window.set_xps_scale_from_markers(profile)
            profile.cmb_energy_mode.setCurrentIndex(profile.cmb_energy_mode.findData("BE"))
            for layer in (0, 1, 2, 1):
                display.set_frame(layer)
                self.assertAlmostEqual(float(profile._x[np.argmax(profile._y)]), 84.0, places=6)
            profile.spin_hv.setValue(300.0)  # typed: for every layer
            display.set_frame(0)
            self.assertAlmostEqual(profile.spin_hv.value(), 300.0)


class UnitOfTheLinesPlacesTests(unittest.TestCase):
    """FA5: the line under an XPS profile's graph gave the places of the line
    on the image in eV."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_it_is_that_of_the_image(self) -> None:
        window = XPSProfileWindow()
        self.addCleanup(window.deleteLater)
        for units, expected in (
            ({"x": "µm", "y": "µm"}, "(1.5, 12) → (23, 12) µm ·"),
            ({"x": "deg", "y": "eV"}, "(1.5, 12) → (23, 12) (deg, eV) ·"),
            ({"x": "", "y": ""}, "(1.5, 12) → (23, 12) ·"),
        ):
            window.set_profile(
                [84.0, 85.0], [1.0, 2.0], 110.0, "disp", ((1.5, 12.0), (23.0, 12.0)), 1,
                x_label="Binding Energy (eV)", analysis_metadata={"geometry": {"axis_units": units}},
            )
            self.assertIn(expected, window.info_label.text())


class OtherEnergiesTests(MainWindowTestCase):
    """FA6, FA7: a model of binding energies was fitted to a curve or a stack
    on kinetic energies, where the two have the same numbers."""

    BINDING = np.arange(94.0, 106.05, 0.1)

    def _spectrum(self) -> np.ndarray:
        return 100.0 + 500.0 * np.exp(-0.5 * ((self.BINDING - 101.0) / 0.4) ** 2)

    def _fit(self, item_id: str):
        self.window.display_experiment_item(item_id)
        viewer = self.window._saved_profile_viewers_for_item(item_id)[0]
        self.window.open_peak_fit(viewer, "saved")
        fit = self.window.peak_fit_windows[-1]
        fit.add_component("gaussian")
        fit.run_fit()
        return fit

    def _curve(self, name: str, energies, axis_name: str) -> str:
        profile = xr.DataArray(
            self._spectrum(), dims=("energy",),
            coords={"energy": ("energy", energies, {"units": "eV", "long_name": axis_name})},
        )
        return self.window.experiment.add_profile(profile, name=name, kind="line profile").item_id

    def test_a_set_with_both(self) -> None:
        binding = self._curve("in_BE", self.BINDING, "binding energy")
        kinetic = self._curve("in_KE", 200.0 - self.BINDING, "kinetic energy")
        self.window._refresh_browser()
        fit = self._fit(binding)
        self.assertAlmostEqual(fit.model.components[0].position.value, 101.0, places=3)
        fit.set_bar.cmb_set.setCurrentIndex(1)
        self.assertEqual(fit.fit_set(), 1)
        rows = dict(fit.set_results()[1])
        self.assertEqual(rows[kinetic][-1], "on kinetic energy, the model on binding energy")
        self.assertEqual(rows[kinetic][1], "")
        fit.set_bar.show_item(kinetic)
        self.assertEqual((fit.axis_mode(), fit.model.binding_energy), ("kinetic", False))
        fit.set_bar.show_item(binding)
        self.assertEqual((fit.axis_mode(), fit.model.binding_energy), ("binding", True))

    def test_the_partner_changes_sides_with_the_axis(self) -> None:
        binding = self._curve("in_BE", self.BINDING, "binding energy")
        kinetic = self._curve("in_KE", 200.0 - self.BINDING, "kinetic energy")
        self.window._refresh_browser()
        fit = self._fit(binding)
        fit.add_element_line("Si", "2p")
        self.assertGreater(fit.model.components[-1].splitting.value, 0.0)
        fit.set_bar.cmb_set.setCurrentIndex(1)
        fit.set_bar.show_item(kinetic)  # shown for the first time, not fitted
        self.assertEqual(fit.axis_mode(), "kinetic")
        self.assertLess(fit.model.components[-1].splitting.value, 0.0)

    def test_fit_maps_offer_a_stack_of_the_same_energies(self) -> None:
        data = self._spectrum()[:, None, None] * np.ones((1, 4, 4))
        array = ImageStack(data, name="Si2p").data_array
        z = array.coords["z"]
        for energies, name, offered in (
            (200.0 - self.BINDING, "Start Voltage", 1),
            (self.BINDING, "Binding energy", 0),
            (200.0 - self.BINDING, "Energy", 1),
        ):
            axis = z.copy(data=energies)
            axis.attrs = {"long_name": name, "units": "eV"}
            item_id = self.window.add_stack_to_experiment(
                ImageStack.from_xarray(array.assign_coords(z=axis), name=name)
            )
            fit = self._fit(self._curve("in_KE", 200.0 - self.BINDING, "kinetic energy"))
            stacks = self.window._fit_map_stacks(fit, fit.map_model())
            self.assertEqual([stack.item_id for stack in stacks], [item_id] * offered)
            fit.close()
            self.window.experiment.remove(item_id)


if __name__ == "__main__":
    unittest.main()
