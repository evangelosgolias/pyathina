"""What the review of the second round's fixes for XPS profiles, series,
baselines and sum rules found in them. The right answers are worked out by
hand."""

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

from pyathina.elmitec import _canonical_frame_metadata
from pyathina.experiment import SAVED_XPS_PROFILE_METADATA_KEY, Experiment
from pyathina.image_frame import image_frame
from pyathina.image_operations import bin_stack, joined_recorded_values, subset_layer_metadata
from pyathina.models import ImageStack
from pyathina.profile_operations import ProfileOperationsBar, repeat_operation, smooth_profile, there_and_back
from pyathina.xmld_angle import lab_start
from pyathina.xpsprofile import photon_energy_from_metadata, start_voltage_from_metadata
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose


def recorded(name: str, values, units: str = "eV") -> ImageStack:
    """Images of 6 x 8 pixels, one a value, with it in the metadata."""
    stack = ImageStack(np.ones((len(values), 6, 8)), name=name)
    stack.data_array.attrs["Photon Energy"] = {"value": list(values), "units": units}
    return stack


class PhotonEnergyOfASpectrumTests(MainWindowTestCase):
    """The photon energy Peak fitting and Quantify take for a spectrum of one
    image of a stack was the first image's."""

    def test_a_line_profile_has_that_of_its_image(self) -> None:
        item_id = self.window.add_stack_to_experiment(recorded("scan", [600.0, 700.0, 800.0]))
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id, display)
        display.viewer._set_line_roi_points(QPointF(1.0, 3.0), QPointF(6.0, 3.0))
        display.viewer.set_line_profile_defined(True)
        for layer, expected in ((0, 600.0), (2, 800.0), (1, 700.0)):
            display.set_frame(layer)
            self.window.plot_line_profile()
            profile = self.window.line_profile_window
            self.assertAlmostEqual(self.window._profile_target_photon_energy(profile), expected)
        # Of all the images: the first one's, as before.
        display.viewer.set_roi(1, 1, 3, 3)
        display.show_roi(True)
        self.window.plot_z_profile(bring_to_front=False)
        self.assertAlmostEqual(self.window._profile_target_photon_energy(self.window.z_profile_window), 600.0)


class TurnedImagesMadeAStackTests(MainWindowTestCase):
    """Make stack took over the FoVRot recorded for its images, as if they lay
    as the camera took them: of images turned to the lab before, Fit XMLD map
    offered to flip and turn them once more after Binning by layers."""

    def test_they_stay_turned(self) -> None:
        for group in ("", "h5_mapped_metadata"):
            ids = []
            for index in range(4):
                stack = ImageStack(np.ones((1, 9, 9)) + index, name=f"image{index}")
                values = {
                    "FOV Rotation": {"value": 12.5, "units": "deg"},
                    "Start Voltage": {"value": 2.0 + index, "units": "V"},
                }
                attrs = stack.data_array.attrs
                attrs.update({group: values, "user_metadata": dict(values)} if group else values)
                item_id = self.window.add_stack_to_experiment(stack)
                self.window.display_experiment_item(item_id)
                self.window._set_active_window(item_id, self.window.stack_display_windows[item_id])
                self.window.rotate_active_image_from_metadata()
                ids.append(item_id)
            made = self.window.experiment.stack_items(ids)
            self.assertTrue(lab_start(made.stack).done)
            self.assertEqual(
                [self.window._default_xps_start_voltage(made, layer) for layer in range(4)], [2.0, 3.0, 4.0, 5.0]
            )
            binned = bin_stack(made.stack, (2, 1, 1), source_name=made.name)
            self.window._record_image_operation(binned, made, "image_binning")
            start = lab_start(binned)
            self.assertTrue(start.done, start.note)
            self.assertEqual(start_voltage_from_metadata(binned.data_array.attrs, (1, 2)), 4.5)

    def test_not_known_stays_not_known(self) -> None:
        # Turned by a command of the console, of an HDF5 file with values of an import profile.
        experiment = Experiment()
        ids = []
        for index in range(2):
            stack = ImageStack(np.ones((1, 9, 9)) + index, name=f"image{index}")
            stack.data_array.attrs.update({
                "user_metadata": {"Exposure": {"value": 1.0 + index, "units": "s"}},
                "pyathina_image_operations": [{"operation": "console", "command": "ImageRotate/A=30/O image"}],
            })
            ids.append(experiment.add_stack(stack, name=stack.name).item_id)
        made = experiment.stack_items(ids)
        self.assertIsNone(image_frame(made.stack))
        binned = bin_stack(made.stack, (2, 1, 1), source_name=made.name)
        self.window._record_image_operation(binned, made, "image_binning")
        self.assertIsNone(image_frame(binned))
        self.assertEqual(binned.data_array.attrs["user_metadata"]["Exposure"]["value"], [1.5])


class RecordedEnergiesOfALayerTests(unittest.TestCase):
    """What an XPS profile reads for a layer of a stack joined from files."""

    @staticmethod
    def _voltage(*values, units: str = "V") -> dict:
        return {"Start Voltage": {"value": list(values) if len(values) > 1 else values[0], "units": units}}

    def test_a_value_of_the_stack_comes_before_those_of_its_files(self) -> None:
        # Put there by the user, after the files' metadata: on an average of
        # the layers the value all files share was taken instead.
        attrs = {"source_metadata": [self._voltage(100.0)] * 3, **self._voltage(98.5)}
        for layer in ((0, 1), (2, 3)):
            self.assertEqual(start_voltage_from_metadata(attrs, layer), 98.5)
        del attrs["Start Voltage"]
        self.assertEqual(start_voltage_from_metadata(attrs, (0, 1)), 100.0)

    def test_every_layer_has_its_own_unit(self) -> None:
        # One image in eV and one in keV: 0.71 keV was read as 0.71 eV.
        stacks = [recorded("a", [700.0]), recorded("b", [0.71], units="keV")]
        experiment = Experiment()
        made = experiment.stack_items([experiment.add_stack(stack, name=stack.name).item_id for stack in stacks])
        attrs = dict(made.stack.data_array.attrs)
        for layer, expected in enumerate((700.0, 710.0)):
            self.assertAlmostEqual(photon_energy_from_metadata(attrs, (layer, 2)), expected)

    def test_images_left_of_files_of_several(self) -> None:
        # Joined by athina until 1.51: the files' metadata only. Two files of
        # three images; which images are left is not recorded.
        files = {"a": self._voltage(10.0, 11.0, 12.0), "b": self._voltage(20.0, 21.0, 22.0)}
        attrs = {
            "source_files": list(files), "source_metadata": list(files.values()),
            "LoadedData": [(layer, name) for layer, name in enumerate("aaabbb")],
        }
        read = [start_voltage_from_metadata(attrs, (layer, 6)) for layer in range(6)]
        self.assertEqual(read, [10.0, 11.0, 12.0, 20.0, 21.0, 22.0])
        left = subset_layer_metadata(attrs, [1, 3, 4, 5], n_images=6, source_name="s")
        read = [start_voltage_from_metadata(left, (layer, 4)) for layer in range(4)]
        self.assertEqual(read, [None, 20.0, 21.0, 22.0])
        # As many layers as files: the first is of b, not of a.
        files["b"] = self._voltage(20.0)
        attrs["source_metadata"][1] = files["b"]
        left = subset_layer_metadata(attrs, [4, 1], n_images=6, source_name="s")
        self.assertEqual([start_voltage_from_metadata(left, (layer, 2)) for layer in range(2)], [20.0, None])

    def test_a_value_not_every_file_records_in_any_order(self) -> None:
        # Was 715 eV for both layers, or none at all with the files turned round.
        def joined(*energies, key="Photon Energy", group=None) -> dict:
            stacks = [ImageStack(np.ones((1, 6, 8)), name="a") for _energy in energies]
            for stack, energy in zip(stacks, energies):
                if energy is not None:
                    entry = {key: {"value": energy, "units": "eV"}}
                    stack.data_array.attrs.update({group: entry} if group else entry)
            return joined_recorded_values(stacks)

        for energies in ((715.0, None), (None, 715.0), (None, 720.0, 715.0), (715.0, None, 720.0)):
            for group in (None, "user_metadata"):
                with self.subTest(energies=energies, group=group):
                    attrs = joined(*energies, group=group)
                    entry = (attrs[group] if group else attrs)["Photon Energy"]
                    self.assertEqual((entry["value"], entry["units"]), (list(energies), "eV"))
                    layers = [(layer, len(energies)) for layer in range(len(energies))]
                    self.assertEqual([photon_energy_from_metadata(attrs, layer) for layer in layers], list(energies))
        self.assertEqual(joined(715.0, 715.0)["Photon Energy"]["value"], 715.0)  # one for both
        # One FoVRot in a stack is taken for that of all its images.
        self.assertNotIn("FOV Rotation", joined(None, 5.0, key="FOV Rotation"))

    def test_a_value_of_three_numbers_in_three_images(self) -> None:
        # The position of the stage, the same for all: it became one number a layer.
        stacks = [ImageStack(np.ones((1, 6, 8)), name=name) for name in "abc"]
        for stack in stacks:
            stack.data_array.attrs["Stage"] = {"value": [1.0, 2.0, 3.0], "units": "mm"}
        attrs = joined_recorded_values(stacks)
        left = subset_layer_metadata(attrs, [1], n_images=3, source_name="s")
        self.assertEqual(left["Stage"]["value"], [[1.0, 2.0, 3.0]])
        self.assertEqual(joined_recorded_values(stacks[:2])["Stage"]["value"], [1.0, 2.0, 3.0])  # one for both


class PhotonEnergyOfADatFileTests(unittest.TestCase):
    def test_the_high_voltage_is_none(self) -> None:
        """A module "HV" (20 kV) was the photon energy, 20000 eV."""
        frame = {"Start Voltage": {"value": 100.0, "units": "V"}}
        for name, entry, expected in (
            ("HV", {"value": 20.0, "units": "kV"}, None), ("HV", {"value": 20000.0, "units": "V"}, None),
            ("HV", {"value": 20.0, "units": ""}, None), ("hv", {"value": 650.0, "units": ""}, 650.0),
            ("hv", {"value": 0.65, "units": "keV"}, 650.0), ("Photon Energy", {"value": 650.0}, 650.0),
        ):
            with self.subTest(name=name, **entry):
                kept = _canonical_frame_metadata({"leem_parameters": {**frame, name: entry}})
                self.assertEqual(photon_energy_from_metadata(kept), expected)


class ScansThatAreNoLoopsTests(unittest.TestCase):
    """Loess took a spectrum scanned in regions that overlap, coarse and then
    fine, or more than once, for a field loop: it smoothed along the way it
    was scanned, over a much wider range of energies."""

    COARSE, FINE = np.arange(700.0, 731.0), np.arange(704.0, 726.0, 0.25)

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_what_is_a_loop(self) -> None:
        down = np.arange(100.0, -101.0, -20.0)
        for name, axis, wanted in (
            ("coarse, then fine", np.r_[self.COARSE, self.FINE], False),
            ("regions that overlap", np.r_[np.arange(700.0, 711.0), np.arange(705.0, 716.0, 0.2), np.arange(710.0, 731.0)], False),
            ("the same sweep twice", np.r_[down, down], False),
            ("four images, +H -H -H +H", [100.0, -100.0, -100.0, 100.0], False),
            ("a loop after its virgin curve", np.r_[np.arange(0.0, 100.0, 20.0), down, down[-2::-1]], True),
            ("a loop from a jump to its field", np.r_[0.0, down, down[-2::-1]], True),
            ("few fields, unevenly", [1000.0, 10.0, -10.0, -1000.0, -10.0, 10.0, 1000.0], True),
        ):
            with self.subTest(name):
                self.assertEqual(there_and_back(axis), wanted)

    def _loess(self, x, y, **settings) -> np.ndarray:
        return smooth_profile(x, y, algorithm="loess", span_percent=12.0, robust_iterations=0, **settings)[0]

    def test_the_order_of_the_energies_does_not_matter(self) -> None:
        for name, x, settings in (
            ("coarse, then fine", np.r_[self.COARSE, self.FINE], {}),
            ("up and down", np.r_[self.FINE, self.FINE[::-1]], {"energies": True}),
        ):
            with self.subTest(name):
                y = np.exp(-0.5 * ((x - 708.0) / 1.5) ** 2) + np.random.default_rng(3).normal(0.0, 0.05, x.size)
                order = np.argsort(x, kind="stable")
                np.testing.assert_allclose(self._loess(x, y, **settings)[order], self._loess(x[order], y[order]), atol=1e-9)

    def test_the_window_knows_energies(self) -> None:
        x = np.r_[self.FINE, self.FINE[::-1]]
        y = np.exp(-0.5 * ((x - 708.0) / 1.5) ** 2) + np.random.default_rng(3).normal(0.0, 0.05, x.size)
        loop, spectrum = self._loess(x, y), self._loess(x, y, energies=True)
        self.assertGreater(np.abs(loop - spectrum).max(), 0.05)
        parameters = {"algorithm": "loess", "span_percent": 12.0, "robust_iterations": 0}
        for label, expected in (
            ("Photon Energy (eV)", spectrum), ("Energy (keV)", spectrum), ("Start Voltage (V)", spectrum),
            ("Field (mT)", loop), ("Voltage (V)", loop),
        ):
            with self.subTest(label):
                plot = pg.PlotWidget()
                plot.setLabel("bottom", label)
                bar = ProfileOperationsBar(plot, lambda: (x, y, []))
                self.addCleanup(dispose, plot)
                self.addCleanup(dispose, bar)
                made = []
                bar.result_ready.connect(lambda _x, values, _name, _details: made.append(values))
                bar.apply_smoothing(parameters)
                np.testing.assert_allclose(made[0], expected, atol=1e-12)
                # Made again on another spectrum of the set.
                np.testing.assert_allclose(repeat_operation(bar.last_operation, x, y)[0], expected, atol=1e-12)


class SavedParametersOfAJoinedStackTests(MainWindowTestCase):
    def test_the_last_files_voltage_was_not_typed(self) -> None:
        """Saved by athina until 1.51 on a stack joined from files, whose every
        layer showed the last file's start voltage: restored, it stayed for
        every layer, as if it had been typed."""
        stack = ImageStack(np.random.default_rng(0).normal(100.0, 5.0, (3, 20, 60)), name="joined")
        stack.data_array.attrs["source_metadata"] = [
            {"Start Voltage": {"value": 100.0 + layer, "units": "V"}} for layer in range(3)
        ]
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id, display)
        display.viewer._set_line_roi_points(QPointF(5.0, 10.0), QPointF(50.0, 10.0))
        display.viewer.set_line_profile_defined(True)
        self.window.launch_xps_profile()
        profile = self.window.xps_profile_windows[item_id]
        display.viewer.show_xps_scale_markers((10.0, 10.0), (40.0, 10.0))
        profile.set_scale_markers_visible(True)
        self.window.set_xps_scale_from_markers(profile)
        for saved, expected in ((102.0, [100.0, 101.0, 102.0]), (95.5, [95.5] * 3)):  # 95.5: typed
            display.set_frame(1)
            self.window.save_xps_profile_parameters()
            for kept in (
                self.window._saved_xps_profile_parameters,
                self.window.experiment.metadata[SAVED_XPS_PROFILE_METADATA_KEY],
            ):
                kept["settings"]["start_voltage"] = saved
                kept.pop("typed")  # not kept then
            self.window.restore_xps_profile_parameters()
            shown = []
            for layer in range(3):
                display.set_frame(layer)
                shown.append(self.window.xps_profile_windows[item_id].spin_stv.value())
            self.assertEqual(shown, expected)


class FitMapsOfTheOwnStackTests(MainWindowTestCase):
    def test_it_is_offered_whatever_its_axis_is_called_since(self) -> None:
        """A Z profile over the start voltage is fitted, and its stack put on
        binding energies meanwhile: Fit maps takes the energies fitted on."""
        voltages = np.arange(94.0, 106.05, 0.1)
        spectrum = 100.0 + 500.0 * np.exp(-0.5 * ((voltages - 99.0) / 0.4) ** 2)

        def over(energies, name: str, unit: str) -> ImageStack:
            stack = ImageStack(spectrum[:, None, None] * np.ones((1, 6, 7)), name="Si2p")
            stack.data_array.coords["z"] = ("z", energies, {"long_name": name, "units": unit})
            return stack

        item = self.window.experiment.add_stack(over(voltages, "Start Voltage", "V"))
        self.window.display_experiment_item(item.item_id)
        display = self.window.stack_display_windows[item.item_id]
        self.window._set_active_window(item.item_id, display)
        display.viewer.set_roi(1, 1, 3, 3)
        display.show_roi(True)
        self.window.plot_z_profile(bring_to_front=False)
        self.window.open_peak_fit(self.window.z_profile_window)
        fit = self.window.peak_fit_windows[-1]
        fit.add_component("gaussian")
        fit.run_fit()
        item.stack = over(200.0 - voltages, "Binding energy", "eV")
        stacks = self.window._fit_map_stacks(fit, fit.map_model())
        self.assertEqual([stack.item_id for stack in stacks], [item.item_id])
        np.testing.assert_allclose(self.window._fit_map_energies(fit, item), voltages)


class MarkerOnAnUnevenLoopTests(MainWindowTestCase):
    """Coarse steps far out and fine ones about 0, as loops are run."""

    HALF = [1000.0, 500.0, 100.0, 20.0, 0.0, -20.0, -100.0, -500.0, -1000.0]
    FIELD = np.array([*HALF, *HALF[-2::-1]])

    def test_the_nearest_layer_of_the_branch(self) -> None:
        # A quarter of the middle step (60 mT) was taken for a tie: the layer
        # lagged behind the marker by up to 40 mT.
        field = self.FIELD
        stack = ImageStack(np.random.default_rng(0).normal(size=(field.size, 6, 7)), name="loop")
        stack.data_array.coords["z"] = ("z", field, {"long_name": "Field", "units": "mT"})
        item = self.window.experiment.add_stack(stack)
        self.window.display_experiment_item(item.item_id)
        display = self.window.stack_display_windows[item.item_id]
        display.viewer.set_roi(1, 1, 3, 3)
        display.show_roi(True)
        self.window.plot_z_profile(bring_to_front=False)
        line = self.window.z_profile_window.current_index_line
        for layer in range(1, field.size):
            for part, expected in ((0.4, layer - 1), (0.6, layer), (1.0, layer)):
                line.setValue(float(field[layer - 1] + part * (field[layer] - field[layer - 1])))
                line.sigDragged.emit(line)
                self.assertEqual(display.current_index, expected, (layer, part))

    def test_the_branch_of_a_point(self) -> None:
        from pyathina.profile_operations import branch_of

        self.assertIsNone(branch_of(self.HALF, 3))  # one way: no loop
        np.testing.assert_array_equal(branch_of(self.FIELD, 3), np.arange(9))
        np.testing.assert_array_equal(branch_of(self.FIELD, 8), np.arange(8, 17))  # where it turns: the later one
        missing = np.array([*self.FIELD[:4], np.nan, *self.FIELD[4:]])
        np.testing.assert_array_equal(branch_of(missing, 5), [0, 1, 2, 3, 5, 6, 7, 8, 9])


if __name__ == "__main__":
    unittest.main()
