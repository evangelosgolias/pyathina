"""What the last review of the second round found in the corrections before
it: areas of the sum rules, recorded energies, names of axes. The right
answers are worked out by hand."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QPointF
from PyQt6.QtWidgets import QApplication

from pyathina.analysis import area_mask
from pyathina.elmitec import _canonical_frame_metadata
from pyathina.energy_calibration import energy_axis_kind
from pyathina.experiment import Experiment
from pyathina.image_operations import average_stack, bin_stack, reverse_stack, select_stack_layers
from pyathina.models import ImageStack
from pyathina.profile_operations import ProfileOperationsBar
from pyathina.spectrum_sets import area_geometry
from pyathina.xpsprofile import photon_energy_from_metadata, start_voltage_from_metadata
from tests.main_window_case import MainWindowTestCase, set_scaling
from tests.qt_cleanup import dispose


class AreasOnW2Tests(MainWindowTestCase):
    """An ellipse or a polygon drawn on w2, which is moved by some micrometres
    after: it has as many pixels at the new place, and these were taken."""

    SHAPES = (
        {"type": "rectangle", "bounds": [3.0, 2.0, 2.5, 1.7]},
        {"type": "ellipse", "bounds": [3.0, 2.0, 2.6, 1.9]},
        # (No corner on a pixel's centre: rounding decides whether that one is inside.)
        {"type": "polygon", "points": [[2.95, 1.94], [5.6, 2.3], [5.1, 4.4], [3.4, 3.9]]},
        {"type": "point", "point": [4.0, 3.0]},
    )

    def _stack(self, name: str):
        stack = ImageStack(np.random.default_rng(1).normal(100.0, 1.0, (12, 40, 60)), name=name)
        z = stack.data_array.coords["z"].copy(data=np.arange(700.0, 712.0))
        z.attrs.update(long_name="Photon energy", units="eV")
        stack = ImageStack.from_xarray(stack.data_array.assign_coords(z=z), name=name)
        stack = stack.with_linear_axis_ranges(
            x_range=(0.0, 14.75), y_range=(0.0, 9.75), axis_units={"x": "µm", "y": "µm"}
        )
        return self.window.experiment.get(self.window.add_stack_to_experiment(stack))

    def test_its_pixels_are_those_it_was_drawn_on(self) -> None:
        w1, w2 = self._stack("w1"), self._stack("w2")
        self.window.display_experiment_item(w2.item_id)
        display = self.window.stack_display_windows[w2.item_id]
        self.window._set_active_window(w2.item_id, display)
        areas = []
        for shape in self.SHAPES:
            display.viewer.set_selection_geometry(shape)
            self.window.plot_z_profile()
            self.window.save_z_profile()
            area = list(self.window.experiment.items())[-1]
            areas.append((area, area_mask(area_geometry(area), w2.stack.x_coords, w2.stack.y_coords)))
        moved, smaller = {"x_range": (3.0, 17.75), "y_range": (0.0, 9.75)}, {"x_range": (0.0, 7.375), "y_range": (0.0, 4.875)}
        for item, scale in ((w1, moved), (w1, smaller), (w2, moved), (w2, smaller)):
            set_scaling(self.window, item, **scale)
            for area, right in areas:
                with self.subTest(moved=item.name, **scale, area=area_geometry(area)["type"]):
                    np.testing.assert_array_equal(self.window._sum_rule_area(area.item_id, [w1, w2])[0], right)

    def test_an_area_saved_without_its_pixels(self) -> None:
        # Until 1.51.1 only their number was kept, for all but a rectangle.
        w1, w2 = self._stack("w1"), self._stack("w2")
        self.window.display_experiment_item(w2.item_id)
        display = self.window.stack_display_windows[w2.item_id]
        self.window._set_active_window(w2.item_id, display)
        display.viewer.set_selection_geometry(self.SHAPES[1])
        self.window.plot_z_profile()
        self.window.save_z_profile()
        area = list(self.window.experiment.items())[-1]
        right = area_mask(area_geometry(area), w2.stack.x_coords, w2.stack.y_coords)
        area_geometry(area).pop("pixel", None)
        self.assertNotIn("pixel", area_geometry(area))
        set_scaling(self.window, w2, (3.0, 17.75), (0.0, 9.75))
        np.testing.assert_array_equal(self.window._sum_rule_area(area.item_id, [w1, w2])[0], right)


class EnergiesInTwoUnitsTests(unittest.TestCase):
    """One image in eV, the next in keV: their units were a list that stayed
    behind when the layers moved, 700 eV became 700 keV."""

    def _made(self) -> ImageStack:
        experiment, ids = Experiment(), []
        for energy, unit, voltage, of in ((700.0, "eV", 100.0, "V"), (0.71, "keV", 0.101, "kV"), (720.0, "eV", 102.0, "V")):
            stack = ImageStack(np.ones((1, 6, 8)) * energy, name=f"at {energy:g}")
            stack.data_array.attrs.update({
                "Photon Energy": {"value": energy, "units": unit}, "Start Voltage": {"value": voltage, "units": of},
            })
            ids.append(experiment.add_stack(stack, name=stack.name).item_id)
        return experiment.stack_items(ids).stack

    def _read(self, stack: ImageStack) -> list:
        attrs, count = dict(stack.data_array.attrs), stack.n_images
        return [
            (photon_energy_from_metadata(attrs, (k, count)), start_voltage_from_metadata(attrs, (k, count)))
            for k in range(count)
        ]

    def test_they_go_with_their_layers(self) -> None:
        stack = self._made()
        first, second, third = (700.0, 100.0), (710.0, 101.0), (720.0, 102.0)
        for name, made, right in (
            ("as made", stack, [first, second, third]),
            ("turned round", reverse_stack(stack, source_name="s"), [third, second, first]),
            ("two of them", select_stack_layers(stack, [1, 2], source_name="s"), [second, third]),
            ("the mean", average_stack(stack), [second]),
            ("binned", bin_stack(select_stack_layers(stack, [1, 0], source_name="s"), (2, 1, 1), source_name="s"), [(705.0, 100.5)]),
        ):
            with self.subTest(name):
                np.testing.assert_allclose(self._read(made), right, rtol=1e-9)

    def test_a_list_of_units_of_an_older_file(self) -> None:
        stack = ImageStack(np.ones((3, 6, 8)), name="appended")
        stack.data_array.attrs["Photon Energy"] = {"value": [700.0, 0.71, 720.0], "units": ["eV", "keV", "eV"]}
        read = [energy for energy, _voltage in self._read(select_stack_layers(stack, [1, 0], source_name="s"))]
        np.testing.assert_allclose(read, [710.0, 700.0], rtol=1e-9)

    def test_other_values_stay_as_recorded(self) -> None:
        # Lengths, and a number without a unit, are not put into another one.
        experiment, ids = Experiment(), []
        for value, unit in ((25.0, "µm"), (0.05, "mm"), (3.0, "")):
            stack = ImageStack(np.ones((1, 6, 8)), name=unit or "none")
            stack.data_array.attrs["Field of view"] = {"value": value, "units": unit}
            ids.append(experiment.add_stack(stack, name=stack.name).item_id)
        kept = experiment.stack_items(ids).stack.data_array.attrs["Field of view"]
        self.assertEqual((kept["value"], kept["units"]), ([25.0, 0.05, 3.0], ["µm", "mm", ""]))


class PhotonEnergyOfASavedProfileTests(MainWindowTestCase):
    def test_after_layers_went_or_turned_round(self) -> None:
        """A line profile saved from the image at 720 eV: Peak fitting and
        Quantify went by the number of its layer, another image's by then."""
        for change, take in (("removed", [1, 2, 3]), ("turned round", [3, 2, 1, 0])):
            with self.subTest(change):
                stack = ImageStack(np.random.default_rng(0).normal(100.0, 5.0, (4, 20, 60)), name=change)
                stack.data_array.attrs["Photon Energy"] = {"value": [700.0, 710.0, 720.0, 730.0], "units": "eV"}
                item_id = self.window.add_stack_to_experiment(stack)
                self.window.display_experiment_item(item_id)
                display = self.window.stack_display_windows[item_id]
                self.window._set_active_window(item_id, display)
                display.viewer._set_line_roi_points(QPointF(5.0, 10.0), QPointF(50.0, 10.0))
                display.viewer.set_line_profile_defined(True)
                display.set_frame(2)
                self.window.plot_line_profile()
                self.window.line_profile_window.btn_save_profile.click()
                saved = list(self.window.experiment.items())[-1]
                self.assertIsNotNone(saved.profile)
                item = self.window.experiment.get(item_id)
                item.stack = select_stack_layers(item.stack, take, source_name="s")
                metadata = self.window._photon_energy_in
                from pyathina.app_peak_fit import stored_analysis_metadata

                self.assertAlmostEqual(metadata(stored_analysis_metadata(saved), saved.profile.attrs), 720.0)


class EnergiesOfTheLayersTests(MainWindowTestCase):
    def _over(self, volts, unit: str, spectrum):
        stack = ImageStack(np.asarray(spectrum)[:, None, None] * np.ones((1, 20, 60)), name="scan")
        stack.data_array.coords["z"] = ("z", np.asarray(volts), {"long_name": "Start Voltage", "units": unit})
        item = self.window.experiment.get(self.window.add_stack_to_experiment(stack))
        self.window.display_experiment_item(item.item_id)
        display = self.window.stack_display_windows[item.item_id]
        self.window._set_active_window(item.item_id, display)
        return item, display

    def test_fit_maps_after_the_stack_was_turned_round(self) -> None:
        """Flip stack with the fit window open: the maps were fitted on the
        energies of the layers as they lay before."""
        volts = np.arange(94.0, 106.05, 0.1)
        item, display = self._over(volts, "V", 100.0 + 500.0 * np.exp(-0.5 * ((volts - 99.0) / 0.4) ** 2))
        display.viewer.set_roi(1, 1, 3, 3)
        display.show_roi(True)
        self.window.plot_z_profile(bring_to_front=False)
        self.window.open_peak_fit(self.window.z_profile_window)
        fit = self.window.peak_fit_windows[-1]
        np.testing.assert_allclose(self.window._fit_map_energies(fit, item), volts)
        self.window._set_active_window(item.item_id, display)
        self.window.flip_active_stack()
        item = self.window.experiment.get(item.item_id)
        np.testing.assert_allclose(item.stack.z_coords, volts[::-1])
        np.testing.assert_allclose(self.window._fit_map_energies(fit, item), volts[::-1])

    def test_a_z_axis_with_the_name_of_a_field(self) -> None:
        """photon_energy and start_voltage, as files call them: hν and STV
        of an XPS profile stayed those of the first layer."""
        for name, unit in (("photon_energy", "eV"), ("Photon energy", "eV"), ("start_voltage", "V"), ("STV", "V")):
            with self.subTest(name):
                item, _display = self._over([100.0, 102.0, 104.0], unit, [1.0, 2.0, 3.0])
                item.stack.data_array.coords["z"].attrs["long_name"] = name
                read = self.window._xps_photon_energy if unit == "eV" else self.window._default_xps_start_voltage
                self.assertEqual([read(item, layer) for layer in range(3)], [100.0, 102.0, 104.0])
        self.assertEqual(energy_axis_kind("start_voltage (V)"), "kinetic")
        self.assertEqual(energy_axis_kind("photon_energy (eV)"), "xas")

    def test_an_axis_name_with_a_second_energy(self) -> None:
        for name, kind in (
            ("BE at hv = 1500 eV", "binding"), ("E_B at hν = 1.5 keV", "binding"), ("BE at fixed hv", "binding"),
            ("KE at hv 1500 eV", "kinetic"), ("Ekin (photon energy 1500 eV)", "kinetic"),
            ("hv = 1500 eV: kinetic energy (eV)", "kinetic"), ("Binding energy at hv = 1500 eV", "binding"),
            ("Photon energy at kinetic energy 50 eV", "xas"), ("photon energy at constant binding energy", "xas"),
            ("Photon energy = 1500 eV", "xas"), ("Photon energy 2 (eV)", "xas"), ("Be 1s", None),
        ):
            self.assertEqual(energy_axis_kind(name), kind, name)

    def test_a_start_voltage_axis_in_kilovolts(self) -> None:
        item, _display = self._over([0.1, 0.101, 0.102], "kV", [1.0, 2.0, 3.0])
        read = [self.window._default_xps_start_voltage(item, layer) for layer in range(3)]
        np.testing.assert_allclose(read, [100.0, 101.0, 102.0])


class NamesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_a_photon_energy_beside_the_high_voltage(self) -> None:
        # Without a unit it was dropped when the file has a module "HV" too.
        parameters = {
            "Start Voltage": {"value": 100.0, "units": "V"}, "HV": {"value": 20.0, "units": "kV"},
            "Photon Energy": {"value": 650.0, "units": ""},
        }
        self.assertEqual(photon_energy_from_metadata(_canonical_frame_metadata({"leem_parameters": parameters})), 650.0)

    def test_an_energy_without_its_unit(self) -> None:
        for label, energies in (("Energy", True), ("Energie", True), ("Ενέργεια", True), ("Field", False), ("", False)):
            with self.subTest(label):
                plot = pg.PlotWidget()
                self.addCleanup(dispose, plot)
                plot.setLabel("bottom", label)
                bar = ProfileOperationsBar(plot, lambda: (np.arange(3.0), np.arange(3.0), []))
                self.addCleanup(dispose, bar)
                self.assertEqual(bar._over_energies(), energies)


if __name__ == "__main__":
    unittest.main()
