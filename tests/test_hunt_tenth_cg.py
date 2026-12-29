"""The tenth hunt, reader CG: numbers that nobody had checked on their own.
The right answers here are worked out by hand, from what a detector shows, or
from the tables the numbers come from, never with athina's own code."""

from __future__ import annotations

import json
import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import app_settings, use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtWidgets import QDialog, QMessageBox

from pyathina import energy_calibration as ec, peak_fit as pf, xpsprofile
from pyathina.analysis import get_analysis_metadata
from pyathina.angle_histogram import direction_colors
from pyathina.arrow_map import ArrowMapSettings, arrows_of, block_field, csv_text
from pyathina.calibrate_dialog import Calibration
from pyathina.experiment import SAVED_XPS_PROFILE_METADATA_KEY
from pyathina.image_operations import (
    angle_period,
    bin_stack,
    crop_stack_to_roi,
    normalize_stack_by_image,
    normalize_stack_by_line,
    normalize_stack_by_stack,
    resample_stack,
    rotate_axes,
    rotate_stack,
)
from pyathina.lineprofile import LineCalibrationDialog, LineProfileWindow
from pyathina.models import ImageStack
from pyathina.peak_fit_window import TEMPLATES_KEY, PeakFitWindow
from pyathina.quantify import atomic_percent, populations_from_model
from pyathina.region_operations import region_statistics
from pyathina.spectral_pca import cluster_pca, fit_spectral_pca
from pyathina.theme import widget_role
from pyathina.xas_edges import EdgeSteps
from pyathina.xmcd import InteractiveXMCDWindow
from pyathina.xps_database import photoionization_cross_section, photoionization_curves, xps_element_map
from tests.qt_cleanup import dispose
from tests.test_hunt_ninth_bc import ProfileWindowCase
from tests.test_hunt_ninth_bh2 import OtherUnitsCase


class XPSCase(ProfileWindowCase):
    """Images of the dispersive plane as a detector gives them: the kinetic
    energy of a column is the start voltage at the middle column, and
    ``per_pixel`` more for every column to the right."""

    def _spectrum(
        self, name: str, lines, *, start_voltage=100.0, photon_energy=190.0, per_pixel=0.01, columns=1000,
        rows=(1.0,) * 8,
    ):
        energy = start_voltage + per_pixel * (np.arange(float(columns)) - columns // 2)
        counts = 10.0 + sum(
            height * np.exp(-0.5 * ((energy - place) / 0.05) ** 2) for place, height in lines
        )
        return self._image(
            np.multiply.outer(rows, counts)[None], name,
            attrs={
                "Start Voltage": {"value": start_voltage, "units": "V"},
                "Photon Energy": {"value": photon_energy, "units": "eV"},
            },
        )

    def _xps(self, item_id, display, per_pixel: float, columns=1000):
        """The XPS profile of row 4, the markers around the middle column."""
        self._draw_line(display, (0.0, 4.0), (columns - 1.0, 4.0))
        self.window._set_active_window(item_id, display)
        self.window.launch_xps_profile()
        xps = self.window.xps_profile_windows[item_id]
        xps.spin_epp.setValue(per_pixel)
        display.viewer.show_xps_scale_markers((0.3 * columns, 4.0), (0.7 * columns, 4.0))
        xps.set_scale_markers_visible(True)
        self.window.set_xps_scale_from_markers(xps)
        return xps

    @staticmethod
    def _tops(energy, counts, between: float) -> tuple[float, float]:
        """Where the spectrum is highest below and above ``between``."""
        energy, counts = np.asarray(energy, dtype=float), np.asarray(counts, dtype=float)
        below = energy < between
        return tuple(float(energy[part][np.nanargmax(counts[part])]) for part in (below, ~below))


class CalibrateAnXPSProfileTests(XPSCase):
    """CG1: Calibrate multiplied the energies of an XPS profile: with a
    doublet's splitting 2 % right, a line at 98 eV read 99.9."""

    def setUp(self) -> None:
        super().setUp()
        # A doublet 3.67 eV apart, on columns 300 and 667: 0.0100 eV/px.
        self.item, self.display = self._spectrum("Au", ((98.00, 750.0), (101.67, 1000.0)))
        self.xps = self._xps(self.item, self.display, 0.0098)
        self.xps.btn_measure.setChecked(True)

    def _calibrate(self, known: float) -> list:
        """Both cursors on the lines, Calibrate, ``known`` typed: what the
        dialog offered."""
        offered = []

        def accept(dialog) -> QDialog.DialogCode:
            offered.append((dialog.distance(), dialog.unit(), dialog.edit_unit.isEnabled()))
            dialog.spin_distance.setValue(known)
            return QDialog.DialogCode.Accepted

        self.xps._measure_points_raw = [(self.xps._x[300], 700.0), (self.xps._x[667], 900.0)]
        with patch.object(LineCalibrationDialog, "exec", accept):
            self.xps.btn_set_scale.click()
        return offered

    def test_it_sets_the_energy_per_pixel(self) -> None:
        xps = self.xps
        np.testing.assert_allclose(self._tops(xps._x, xps._y, 100.0), (98.04, 101.6366))
        xps._measure_points_raw = [(xps._x[300], 700.0), (xps._x[667], 900.0)]
        xps.mark_distance(axis="x")
        (distance, unit, unit_open), = self._calibrate(3.67)
        self.assertAlmostEqual(distance, 0.0098 * 367)
        self.assertEqual((unit, unit_open), ("eV", False))
        self.assertAlmostEqual(xps.spin_epp.value(), 3.67 / 367, 10)
        self.assertEqual(xps.spin_stv.value(), 100.0)

        axis = xps.plot_widget.getAxis("bottom")
        self.assertEqual((axis.scale, axis.labelText), (1.0, "Kinetic Energy (eV)"))
        self.assertNotEqual(widget_role(xps.btn_set_scale), "tool_on")
        self.assertEqual(
            xps.scale_status_label.text(), "Energy per pixel set to 0.01 eV/px from the two cursors."
        )
        # The cursors and the mark stay on the lines.
        np.testing.assert_allclose([x for x, _y in xps._measure_points_raw], (98.00, 101.67))
        self.assertIn("Δx = 3.67", xps.measurement_label.text())
        self.assertEqual(xps._marked_measurement_items[1].toPlainText(), "Δx = 3.67")

        # The graph, Copy values, the 1D tools, Save and the presets agree.
        rows = [row.split("\t") for row in xps.profile_values_text().splitlines()]
        self.assertEqual(rows[0][0], "Kinetic Energy (eV)")
        copied = np.array([[float(cell) for cell in row[:2]] for row in rows[1:]])
        self.window.save_xps_profile(xps)
        saved = self.window.experiment.items()[-1]
        for energy, counts in (
            (xps._x, xps._y), copied.T, xps._operation_profile_data()[:2],
            (saved.profile["distance"].values, saved.profile.values),
        ):
            np.testing.assert_allclose(self._tops(energy, counts, 100.0), (98.00, 101.67))
        self.window.save_xps_profile_parameters(xps)
        for kept in (
            get_analysis_metadata(saved)["parameters"]["xps_scale"],
            self.window.experiment.metadata[SAVED_XPS_PROFILE_METADATA_KEY]["settings"],
        ):
            self.assertAlmostEqual(kept["energy_per_pixel"], 0.01, 10)
            self.assertEqual(kept["start_voltage"], 100.0)

        # Pressed again it asks again: there is no scale to take away.
        self.assertEqual([round(entry[0], 9) for entry in self._calibrate(3.67)], [3.67])
        self.assertAlmostEqual(xps.spin_epp.value(), 0.01, 10)

    def test_in_binding_energy(self) -> None:
        # 190 - 4.27 - 98.00 and - 101.67 eV.
        xps = self.xps
        xps.cmb_energy_mode.setCurrentIndex(xps.cmb_energy_mode.findData("BE"))
        self._calibrate(3.67)
        self.assertAlmostEqual(xps.spin_epp.value(), 0.01, 10)
        np.testing.assert_allclose(self._tops(xps._x, xps._y, 86.0), (84.06, 87.73))
        np.testing.assert_allclose([x for x, _y in xps._measure_points_raw], (87.73, 84.06))
        self.assertEqual(xps.plot_widget.getAxis("bottom").labelText, "Binding Energy (eV)")

    def test_no_distance_and_no_spectrum(self) -> None:
        xps = self.xps
        xps._measure_points_raw = [(98.0, 700.0), (98.0, 900.0)]
        with (
            patch.object(QMessageBox, "information") as information,
            patch.object(LineCalibrationDialog, "exec", return_value=QDialog.DialogCode.Accepted) as asked,
        ):
            xps.btn_set_scale.click()
            information.assert_called_once()
            xps.clear_profile()
            xps.btn_measure.setChecked(False)
            xps.btn_measure.setChecked(True)
            xps.btn_set_scale.click()
        asked.assert_not_called()
        self.assertIn("no spectrum", xps.measurement_label.text())
        self.assertEqual(xps.spin_epp.value(), 0.0098)


class PixelsOfAnotherSizeTests(XPSCase):
    """CG4: the energy per pixel and the width were carried over by their
    numbers to an image with other pixels: on one binned 2 x 2 the lines of a
    spectrum came out half as far apart, and 8 px took in twice the sample."""

    LINES = ((98.80, 1000.0), (101.00, 800.0))

    def _reads_right(self, energy, counts) -> None:
        # The pixels of the binned images are 0.02 eV wide.
        np.testing.assert_allclose(self._tops(energy, counts, 99.9), (98.80, 101.00), atol=0.0101)

    def _binned(self, item_id: str, name: str, *factors: int) -> str:
        stack = bin_stack(self.window.experiment.get(item_id).stack, (1, *factors), source_name="a")
        return self.window.add_stack_to_experiment(ImageStack.from_xarray(stack.data_array, name=name))

    def _shown(self, item_id: str):
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)
        return self.window.stack_display_windows[item_id]

    def test_the_recorded_energy_per_pixel_goes_with_the_pixels(self) -> None:
        array = ImageStack(np.ones((3, 9, 401)), name="a").data_array
        of_an_image = {"EPP": 0.01}
        array.attrs.update({
            "EPP": 0.01, "Lens": {"Energy Per Pixel": {"value": 0.01, "units": "eV/px"}},
            "energy_per_pixel": [0.01, 0.02, 0.03], "pyathina_note": {"EPP": 0.01},
            "Images": [of_an_image] * 3,
        })
        image = ImageStack.from_xarray(array, name="a")

        def along(stack, step, layer=(0, 3), names=("EPP",)) -> float:
            """Read as an XPS profile whose markers are ``step`` pixels apart."""
            attrs = {key: value for key, value in stack.data_array.attrs.items() if key.split()[0] in names}
            return xpsprofile.energy_per_pixel_from_metadata(
                attrs, (10.0, 4.0), (10.0 + step[0], 4.0 + step[1]), layer
            )

        halved = bin_stack(image, (1, 2, 2), source_name="a")
        attrs = halved.data_array.attrs
        self.assertAlmostEqual(attrs["EPP"], 0.02)
        self.assertAlmostEqual(attrs["Lens"]["Energy Per Pixel"]["value"], 0.02)
        self.assertEqual(attrs["Lens"]["Energy Per Pixel"]["units"], "eV/px")
        np.testing.assert_allclose(attrs["energy_per_pixel"], (0.02, 0.04, 0.06))
        np.testing.assert_allclose([entry["EPP"] for entry in attrs["Images"]], 0.02)
        self.assertEqual(attrs["pyathina_note"], {"EPP": 0.01})  # what athina noted down stays
        self.assertEqual(image.data_array.attrs["EPP"], 0.01)
        # Half the steps between the first and the last pixel: twice the energy.
        self.assertAlmostEqual(
            resample_stack(image, (3, 5, 201), source_name="a").data_array.attrs["EPP"], 0.02
        )
        # Of a crop, a turn, layers averaged: the pixels are the same.
        for same in (
            crop_stack_to_roi(image, (5, 1, 100, 6), source_name="a"), rotate_stack(image, 30.0),
            bin_stack(image, (3, 1, 1), source_name="a"), rotate_axes(image, "YXZ"),
        ):
            self.assertEqual(same.data_array.attrs["EPP"], 0.01)

        # Binned along y only, by 4. Along x nothing changed; a step of 3
        # pixels in x and 4 in y was one of 3 and 16.
        strips = bin_stack(image, (1, 4, 1), source_name="a")
        for turned, (right, down) in ((strips, (0, 1)), (rotate_axes(strips, "YXZ"), (1, 0))):
            def step(x, y):
                return (x, y) if right == 0 else (y, x)

            self.assertAlmostEqual(along(turned, step(50.0, 0.0)), 0.01)
            self.assertAlmostEqual(along(turned, step(0.0, 2.0)), 0.04)
            self.assertAlmostEqual(along(turned, step(3.0, 4.0)), 0.01 * np.sqrt(3**2 + 16**2) / 5.0)
        self.assertAlmostEqual(along(strips, (50.0, 0.0), (2, 3), ("energy_per_pixel",)), 0.03)

    def test_a_preset_on_images_with_other_pixels(self) -> None:
        # Seen on rows 0 to 7; the strip of 4 px along row 3.5 takes 2 to 5.
        item, display = self._spectrum("a", self.LINES, columns=400)
        xps = self._xps(item, display, 0.01, columns=400)
        self._draw_line(display, (0.0, 3.5), (399.0, 3.5))
        xps.spin_profile_width.setValue(4)
        self._reads_right(xps._x, xps._y)
        self.window.save_xps_profile_parameters(xps)

        for name, factors, per_pixel, width in (
            ("both", (2, 2), 0.02, 2), ("along_x", (1, 2), 0.02, 4), ("along_y", (2, 1), 0.01, 2),
        ):
            with self.subTest(name):
                binned = self._binned(item, name, *factors)
                made, = self.window.xps_profiles_from_saved_settings([binned])
                profile = self.window.experiment.get(made).profile
                self._reads_right(profile["distance"].values, profile.values)
                record = get_analysis_metadata(profile)
                self.assertAlmostEqual(record["parameters"]["xps_scale"]["energy_per_pixel"], per_pixel)
                self.assertEqual(record["geometry"]["width_px"], width)

                self._shown(binned)
                self.window.restore_xps_profile_parameters()
                restored = self.window.xps_profile_windows[binned]
                self._reads_right(restored._x, restored._y)
                self.assertAlmostEqual(restored.spin_epp.value(), per_pixel)
                self.assertEqual(restored.spin_profile_width.value(), width)
        self.assertIn("along_y: for its pixel size width 2 px (saved: 4)", self.window.statusBar().currentMessage())

        # On the image it was saved on it is as it was.
        made, = self.window.xps_profiles_from_saved_settings([item])
        np.testing.assert_array_equal(self.window.experiment.get(made).profile["distance"].values, xps._x)
        self.assertEqual(self.window.statusBar().currentMessage(), "Made 1 XPS profile(s) from saved settings.")

    def _voltage_stack(self, voltages, photon) -> str:
        """The line at 706 eV in every layer, each at its own start voltage."""
        energy = (np.arange(321) - 160) * 0.02
        rows = [np.exp(-((energy + one - 706.0) / 0.6) ** 2) for one in voltages]
        array = ImageStack(np.repeat(np.array(rows)[:, None, :], 9, axis=1), name="v").data_array
        array.attrs["Start Voltage"] = {"value": list(voltages), "units": "V"}
        array.attrs["Photon Energy"] = {"value": list(photon), "units": "eV"}
        return self.window.add_stack_to_experiment(ImageStack.from_xarray(array, name="v"))

    def _change_layers(self, item_id: str, order, more: float = 0.0) -> None:
        array = self.window.experiment.get(item_id).stack.data_array.isel(z=list(order)).copy(deep=True)
        for name, added in (("Start Voltage", more), ("Photon Energy", 0.0)):
            values = array.attrs[name]["value"]
            array.attrs[name] = {**array.attrs[name], "value": [values[index] + added for index in order]}
        stack = ImageStack.from_xarray(array, name="v")
        self.window.experiment.update_stack(item_id, stack)
        self.window.stack_display_windows[item_id].set_stack(stack)

    def test_only_what_was_typed_comes_back_when_the_layers_changed(self) -> None:
        # Compared with the layer that has the saved number now, a recorded
        # start voltage counted as typed, and was put on every layer.
        voltages, photon = [704.0, 704.8, 705.6, 706.4], [1000.0, 1000.3, 1000.6, 1000.9]
        for name, order, more in (
            ("as saved", (0, 1, 2, 3), 0.0), ("turned round", (3, 2, 1, 0), 0.0),
            ("one removed", (1, 2, 3), 0.0), ("corrected", (0, 1, 2, 3), 2.0),
        ):
            for typed in (False, True):
                with self.subTest(name, typed=typed):
                    item = self._voltage_stack(voltages, photon)
                    display = self._shown(item)
                    xps = self._xps(item, display, 0.02, columns=321)
                    self.assertAlmostEqual(xps.spin_stv.value(), 704.0)
                    if typed:
                        xps.spin_stv.setValue(703.0)
                    self.window.save_xps_profile_parameters(xps)
                    self._change_layers(item, order, more)
                    self.window._set_active_window(item, display)
                    self.window.restore_xps_profile_parameters()
                    xps = self.window.xps_profile_windows[item]
                    for layer, index in enumerate(order):
                        display.set_frame(layer)
                        self.assertAlmostEqual(
                            xps.spin_stv.value(), 703.0 if typed else voltages[index] + more, places=6
                        )
                        self.assertAlmostEqual(xps.spin_hv.value(), photon[index], places=6)

    def test_a_recorded_energy_per_pixel_is_scaled_once(self) -> None:
        item, display = self._spectrum("a", self.LINES, columns=400)
        self.window.experiment.get(item).stack.data_array.attrs["EPP"] = 0.01
        xps = self._xps(item, display, 0.01, columns=400)
        self.window.save_xps_profile_parameters(xps)
        binned = self._binned(item, "b", 2, 2)
        made, = self.window.xps_profiles_from_saved_settings([binned])
        profile = self.window.experiment.get(made).profile
        self._reads_right(profile["distance"].values, profile.values)
        self._shown(binned)
        self.window.restore_xps_profile_parameters()
        self.assertAlmostEqual(self.window.xps_profile_windows[binned].spin_epp.value(), 0.02)

    def test_a_preset_of_an_earlier_version(self) -> None:
        item, display = self._spectrum("a", self.LINES, columns=400)
        self.window.save_xps_profile_parameters(self._xps(item, display, 0.01, columns=400))
        saved = self.window.experiment.metadata[SAVED_XPS_PROFILE_METADATA_KEY]
        for part, key in ((saved, "strip_sides"), (saved["scale"], "marker_distance_px")):
            part.pop(key, None)
        binned = self._binned(item, "b", 2, 2)
        made, = self.window.xps_profiles_from_saved_settings([binned])  # as they lie on "a"
        profile = self.window.experiment.get(made).profile
        self._reads_right(profile["distance"].values, profile.values)

        self.window._remove_items_now([self.window.experiment.get(item)])
        made, = self.window.xps_profiles_from_saved_settings([binned])
        energy = self.window.experiment.get(made).profile["distance"].values
        self.assertAlmostEqual(energy[1] - energy[0], 0.01, 3)
        self.assertIn(
            "b: energy per pixel as saved, since the image of the saved parameters is not known",
            self.window.statusBar().currentMessage(),
        )

    def test_an_image_binned_in_place_under_its_profile(self) -> None:
        item, display = self._spectrum("a", self.LINES, columns=400)
        xps = self._xps(item, display, 0.01, columns=400)
        for command, per_pixel, columns in (
            ("Bin a, 2", 0.02, 200), ("Undo", 0.01, 400), ("Crop a, 20, 0, 370, 8", 0.01, 370), ("Undo", 0.01, 400),
        ):
            with self.subTest(command):
                self._console(command)
                self.assertEqual(self.window.experiment.get(item).stack.shape2d[1], columns)
                self.assertAlmostEqual(xps.spin_epp.value(), per_pixel)
                self._reads_right(xps._x, xps._y)
        # Another number for the same pixels: they keep their energy.
        self._console('SetScale/P x 0, 0.5, "", a')
        self.assertAlmostEqual(xps.spin_epp.value(), 0.01)

    def test_the_width_of_a_line_profile_s_preset(self) -> None:
        # A stripe of 8 px, rows 26 to 33, and a line of its width along it.
        picture = np.full((1, 60, 80), 100.0)
        picture[0, 26:34] = 1000.0
        item, display = self._image(picture, "a")
        self._draw_line(display, (10.0, 29.5), (60.0, 29.5))
        self.window.line_profile_width = 8
        self.window.plot_line_profile(source_display=display)
        window = self.window.line_profile_window
        window.spin_profile_width.setValue(8)
        np.testing.assert_allclose(window._y, 1000.0)
        self.window.save_line_profile_parameters()
        for name, factors, width in (("both", (2, 2), 4), ("along_x", (1, 4), 8)):
            with self.subTest(name):
                self._shown(self._binned(item, name, *factors))
                self.window.restore_line_profile_parameters()
                self.assertEqual(window.spin_profile_width.value(), width)
                np.testing.assert_allclose(window._y, 1000.0)


class CompareWithItsOwnEnergiesTests(XPSCase):
    """CG3: Compare in an XPS profile drew the other image with the start
    voltage, photon energy and energy per pixel of the first."""

    # Kinetic energies, from 98 to 102 eV on the image; with 190 eV photons
    # and a work function of 4.27 eV the binding energies 86.93 and 84.73.
    LINES = ((98.80, 1000.0), (101.00, 800.0))

    def setUp(self) -> None:
        super().setUp()
        self.item, self.display = self._spectrum("a", self.LINES, columns=400)
        self.xps = self._xps(self.item, self.display, 0.01, columns=400)

    def _said(self) -> str:
        return self.window.statusBar().currentMessage()

    def _ask(self, item_id: str) -> None:
        self.window.notify("")
        self._compare(self.xps, item_id)
        self.xps.edit_compare_path.editingFinished.emit()

    def _compared(self, item_id: str) -> tuple[float, float]:
        self._ask(item_id)
        between = 99.9 if self.xps.xps_settings()["mode"] == "KE" else 85.8
        return self._tops(self.xps._comparison_x, self.xps._comparison_y, between)

    def test_another_start_voltage(self) -> None:
        # The same spectrum 20 columns further left at 0.2 eV more.
        other, _display = self._spectrum("b", self.LINES, start_voltage=100.2, columns=400)
        np.testing.assert_allclose(self._compared(other), (98.80, 101.00), atol=1e-6)
        self.assertEqual(self._said(), "Compare: b: drawn with its own start voltage.")
        # w1 / w2 of two equal spectra, w2 taken at the energies of w1.
        energy, counts, extra = self.xps._operation_profile_data()
        both = energy > extra[0][1].min()
        ratio = counts[both] / np.interp(energy[both], extra[0][1], extra[0][2])
        np.testing.assert_allclose(ratio, 1.0, rtol=1e-6)

        # One typed instead holds for both: 1 eV more on "a", 0.8 on "b".
        self.xps.spin_stv.setValue(101.0)
        np.testing.assert_allclose(self._tops(self.xps._x, self.xps._y, 100.9), (99.80, 102.00), atol=1e-6)
        np.testing.assert_allclose(
            self._tops(self.xps._comparison_x, self.xps._comparison_y, 100.7), (99.60, 101.80), atol=1e-6
        )
        self.assertEqual(self._said(), "Compare: b: drawn with the start voltage of this window, not its own.")

        # Without one of its own it takes the window's, as before.
        bare, _display = self._spectrum("c", self.LINES, columns=400)
        self.window.experiment.get(bare).stack.data_array.attrs.clear()
        self.xps.spin_stv.setValue(100.0)
        np.testing.assert_allclose(self._compared(bare), (98.80, 101.00), atol=1e-6)
        self.assertNotIn("Compare", self._said())

    def test_another_photon_energy(self) -> None:
        # The same levels with photons of 0.3 eV more: KE 0.3 eV higher.
        lines = tuple((place + 0.3, height) for place, height in self.LINES)
        other, _display = self._spectrum("b", lines, photon_energy=190.3, columns=400)
        np.testing.assert_allclose(self._compared(other), (99.10, 101.30), atol=1e-6)
        self.assertNotIn("Compare", self._said())  # KE: hv has no part in it
        xps = self.xps
        xps.cmb_energy_mode.setCurrentIndex(xps.cmb_energy_mode.findData("BE"))
        np.testing.assert_allclose(self._tops(xps._x, xps._y, 85.8), (84.73, 86.93), atol=1e-6)
        np.testing.assert_allclose(self._compared(other), (84.73, 86.93), atol=1e-6)
        self.assertEqual(self._said(), "Compare: b: drawn with its own photon energy.")
        # Energies that cannot be are not drawn, and the graph stays as it is.
        wrong, _display = self._spectrum("d", self.LINES, photon_energy=90.0, columns=400)
        self._ask(wrong)
        self.assertEqual(xps._comparison_y.size, 0)
        self.assertIn("no curve of d: at its photon energy, 90 eV", self._said())
        self.assertEqual(xps.xps_settings()["mode"], "BE")

    def test_an_image_with_other_pixels(self) -> None:
        # Rows 2 to 5 are bright, and the strip takes these four.
        self.item, self.display = self._spectrum("a4", self.LINES, columns=400, rows=[0.1] * 2 + [1.0] * 4 + [0.1] * 2)
        self.xps = self._xps(self.item, self.display, 0.01, columns=400)
        self._draw_line(self.display, (0.0, 3.5), (399.0, 3.5))
        self.xps.spin_profile_width.setValue(4)
        self.assertAlmostEqual(np.nanmax(self.xps._y), 1010.0, 0)
        for name, factors in (("both", (2, 2)), ("along_x", (1, 2)), ("along_y", (2, 1))):
            with self.subTest(name):
                stack = bin_stack(self.window.experiment.get(self.item).stack, (1, *factors), source_name="a")
                binned = self.window.add_stack_to_experiment(ImageStack.from_xarray(stack.data_array, name=name))
                np.testing.assert_allclose(self._compared(binned), (98.80, 101.00), atol=0.0101)
                self.assertNotIn("Compare", self._said())
                # A strip of twice the width takes in the dark rows: 0.55.
                self.assertAlmostEqual(np.nanmax(self.xps._comparison_y) / 1010.0, 1.0, delta=0.03)

    def test_the_width_in_a_line_profile_s_compare(self) -> None:
        # A stripe of 8 px, rows 26 to 33, and a line of its width along it.
        picture = np.full((1, 60, 80), 100.0)
        picture[0, 26:34] = 1000.0
        item, display = self._image(picture, "p")
        self._draw_line(display, (10.0, 29.5), (60.0, 29.5))
        self.window.line_profile_width = 8
        self.window.plot_line_profile(source_display=display)
        window = self.window.line_profile_window
        window.spin_profile_width.setValue(8)
        np.testing.assert_allclose(window._y, 1000.0)
        for name, factors in (("p_both", (2, 2)), ("p_along_x", (1, 4))):
            with self.subTest(name):
                stack = bin_stack(self.window.experiment.get(item).stack, (1, *factors), source_name="p")
                self._compare(window, self.window.add_stack_to_experiment(ImageStack.from_xarray(stack.data_array, name=name)))
                self.assertGreater(window._comparison_y.size, 10)
                np.testing.assert_allclose(window._comparison_y, 1000.0)
        self.assertEqual(window.spin_profile_width.value(), 8)


class WheelInTheUnitOfTheMapTests(ProfileWindowCase):
    """CG5: a color wheel looked its directions up in degrees on a map in
    radians too, where all but a few got the color of an end."""

    ANGLES = np.linspace(-90.0, 90.0, 181)

    def _map(self, name: str, unit: str, degree: float):
        """A map of ANGLES in gray, black at -90 and white at 90 degrees."""
        item_id, display = self._image(
            np.broadcast_to(self.ANGLES * degree, (1, 20, 181)), name, attrs={"units": unit} if unit else {}
        )
        display.viewer.hist.setLevels(-90.0 * degree, 90.0 * degree)
        return item_id, display

    @staticmethod
    def _grays(layer, record, directions=(-60, -30, 0, 30, 60)) -> list[int]:
        """The wheel's gray in these directions, at 0.7 of its radius."""
        image = layer.wheel_image(record)
        centre = image.width() / 2.0
        return [
            image.pixelColor(
                int(centre + 0.7 * centre * np.cos(np.radians(angle))),
                int(centre - 0.7 * centre * np.sin(np.radians(angle))),
            ).red()
            for angle in directions
        ]

    def _wheel(self, layer) -> dict:
        return [record for record in layer.records() if record["kind"] == "colorwheel"][-1]

    # (angle + 90) / 180 of 255
    RIGHT = (42.5, 85.0, 127.5, 170.0, 212.5)

    def test_a_new_wheel_has_the_colors_of_the_image(self) -> None:
        for unit, degree in (("deg", 1.0), ("", 1.0), ("rad", np.pi / 180), ("", np.pi / 180), ("mrad", 1000 * np.pi / 180)):
            with self.subTest(unit=unit, degree=degree):
                _id, display = self._map(f"map {unit} {degree:.3g}", unit, degree)
                layer = display.viewer.drawing_layer
                shown = []

                def ask(_parent, first, last, rotation, context):
                    shown.append(context["colors"](np.array([-60.0, 60.0]))[:, 0].tolist())
                    return first, last, rotation

                layer._ask_range = ask
                layer.add_color_wheel()
                np.testing.assert_allclose(self._grays(layer, self._wheel(layer)), self.RIGHT, atol=3.0)
                np.testing.assert_allclose(shown[0], (42.5, 212.5), atol=2.0)  # the dialog's preview

    def test_a_saved_wheel_stays_until_it_is_edited(self) -> None:
        _id, display = self._map("map", "rad", np.pi / 180)
        layer = display.viewer.drawing_layer
        layer.set_records([{
            "id": "old", "kind": "colorwheel", "pin": "window", "points": [[0.9, 0.1]], "first": -90.0, "last": 90.0,
        }])
        self.assertEqual(self._grays(layer, self._wheel(layer))[::4], [0, 255])  # as athina 1.50 drew it
        self.assertNotIn("unit", self._wheel(layer))
        layer._ask_range = lambda _parent, first, last, rotation, _context: (first, last, rotation)
        layer.edit_object("old")
        np.testing.assert_allclose(self._grays(layer, self._wheel(layer)), self.RIGHT, atol=3.0)
        # Kept with the image, and on one in degrees it is right there.
        other = self._map("other", "deg", 1.0)[1].viewer.drawing_layer
        other.set_records(layer.records())
        np.testing.assert_allclose(self._grays(other, self._wheel(other)), self.RIGHT, atol=3.0)

    def test_the_phase_shown_in_radians_and_in_degrees(self) -> None:
        turn = np.exp(1j * np.radians(np.linspace(-180.0, 180.0, 361)))
        item_id = self.window.add_stack_to_experiment(ImageStack(np.broadcast_to(turn, (1, 20, 361)).copy(), name="z"))
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        display.set_complex_view("phase")
        layer = display.viewer.drawing_layer
        layer.add_color_wheel(-180.0, 180.0)
        colors = []
        for in_degrees, half in ((False, np.pi), (True, 180.0)):
            display.set_phase_degrees(in_degrees)
            display.viewer.hist.setLevels(-half, half)
            wheel = layer.wheel_image(self._wheel(layer))
            centre = wheel.width() / 2.0
            colors.append([
                wheel.pixelColor(int(centre + 0.7 * centre * x), int(centre - 0.7 * centre * y)).getRgb()
                for x, y in ((1, 0), (0, 1), (-1, 0.01), (0, -1))
            ])
        self.assertEqual(len(set(colors[0])), 4)  # four directions, four colors
        np.testing.assert_allclose(colors[0], colors[1], atol=4)

    def test_the_histogram_takes_the_wheel_s_colors(self) -> None:
        class Levels:
            def getLevels(self):
                return -0.5, 0.5  # radians: 57 of the 180 degrees

            def getLookupTable(self, n, alpha):
                return np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1)

        colors = direction_colors([0.0, 20.0, 80.0], Levels(), unit="radians", wheel_range=(-90.0, 90.0))
        # 20 degrees are 0.349 of -0.5 to 0.5; 80 lie above it.
        np.testing.assert_allclose(colors[:, 0], (127.5, 255 * 0.849, 255.0), atol=1.5)


class CalibrateBindingAndKineticTests(ProfileWindowCase):
    """CG6: Calibrate for every open fit moved a spectrum on a kinetic-energy
    axis the same way as one on a binding-energy axis: twice as wrong."""

    KE_OF_ZERO = 700.0 - 4.27  # BE = hv - KE - W

    def _fit(self, name: str, energy, label: str, unit: str = "eV"):
        """A Peak fitting window on a saved spectrum with one line, Au 4f7/2
        charged by 0.6 eV: at 84.60 eV binding energy."""
        axis = xr.DataArray(np.asarray(energy), dims=("energy",), attrs={"units": unit, "long_name": label})
        in_ev = axis.values * (1000.0 if unit == "keV" else 1.0)
        binding = in_ev if label.startswith("Binding") else self.KE_OF_ZERO - in_ev
        counts = 50.0 + 1000.0 * np.exp(-0.5 * ((binding - 84.60) / 0.35) ** 2)
        item = self.window.experiment.add_profile(
            xr.DataArray(counts, dims=("energy",), coords={"energy": axis}), name=name, kind="Igor wave"
        )
        self.window.display_experiment_item(item.item_id)
        self.window.open_peak_fit(self.window.saved_profile_windows[item.item_id], "saved")
        window = self.window.peak_fit_windows[-1]
        window.set_axis_mode("binding" if label.startswith("Binding") else "kinetic")
        return item.item_id, window

    @staticmethod
    def _top(window) -> float:
        return float(window._x[np.argmax(window._y)])

    def _notes(self, item_id: str) -> list:
        return self.window.experiment.get(item_id).profile.attrs.get("pyathina_energy_calibration", [])

    def test_every_open_fit(self) -> None:
        binding = np.arange(80.0, 92.0, 0.05)
        be, be_fit = self._fit("be", binding, "Binding energy")
        ke, ke_fit = self._fit("ke", self.KE_OF_ZERO - binding, "Kinetic energy")
        kev, kev_fit = self._fit("kev", (self.KE_OF_ZERO - binding) / 1000.0, "Kinetic energy", "keV")
        windows = (be_fit, ke_fit, kev_fit)
        np.testing.assert_allclose([self._top(fit) for fit in windows], (84.60, 611.13, 0.61113))

        self.window.apply_calibration(be_fit, Calibration(-0.6, "Au 4f7/2", 84.0, "", 84.6, "open_fits", True))
        right = (84.00, 611.73, 0.61173)  # 700 - 4.27 - 84.00
        np.testing.assert_allclose([self._top(fit) for fit in windows], right)
        self.assertIn("by −0.6 eV (kinetic energies by +0.6 eV)", self.window.statusBar().currentMessage())
        noted = [(self._notes(item)[-1]["shift_ev"], self._notes(item)[-1]["shift_axis"]) for item in (be, ke, kev)]
        np.testing.assert_allclose(noted, ((-0.6, -0.6), (0.6, 0.6), (0.6, 0.0006)))
        for fit in windows:
            fit.undo()
        np.testing.assert_allclose([self._top(fit) for fit in windows], (84.60, 611.13, 0.61113))
        self.assertEqual([self._notes(item) for item in (be, ke, kev)], [[], [], []])

        # From the kinetic one, whose line belongs 0.6 eV higher.
        self.window.apply_calibration(ke_fit, Calibration(0.6, "typed", 611.73, "", 611.13, "open_fits", False))
        np.testing.assert_allclose([self._top(fit) for fit in windows], right)

    def test_one_dataset_has_one_axis(self) -> None:
        # Two windows on one dataset, one read as kinetic energy by mistake:
        # they have the same numbers before and after.
        item, first = self._fit("be", np.arange(80.0, 92.0, 0.05), "Binding energy")
        self.window.open_peak_fit(self.window.saved_profile_windows[item], "saved")
        second = self.window.peak_fit_windows[-1]
        second.set_axis_mode("kinetic")
        for apply_to in ("open_fits", "dataset"):
            self.window.apply_calibration(first, Calibration(-0.3, "typed", 84.3, "", 84.6, apply_to, False))
        np.testing.assert_allclose([self._top(first), self._top(second)], (84.0, 84.0))


class TemplateOnAnotherAxisTests(ProfileWindowCase):
    """CG7: a template saved from a spectrum in eV was put on an axis in keV
    by its numbers, its lines at 708 keV, and one of kinetic energies on a
    binding-energy axis."""

    ENERGY = np.arange(700.0, 730.0, 0.1)  # eV

    def _window(self, per_unit: float, label: str, energy=None) -> PeakFitWindow:
        energy = self.ENERGY if energy is None else energy
        line = lambda place, width, height: height * np.exp(-4.0 * np.log(2.0) * ((energy - place) / width) ** 2)
        counts = 100.0 + 3.0 * (energy - energy[0]) + line(708.0, 2.0, 1000.0) + line(721.1, 2.5, 500.0)
        window = PeakFitWindow(energy / per_unit, counts, source_name=label, x_label=label)
        self.addCleanup(dispose, window)
        return window

    def _template(self) -> None:
        """Two lines on a slope, 2.0 and 2.5 eV wide, as put in."""
        window = self._window(1.0, "Photon energy (eV)")
        window.set_background("linear")
        window.model.offset.value, window.model.slope.value = 100.0, 3.0
        for name, place, width, height in (("a", 708.0, 2.0, 1000.0), ("b", 721.1, 2.5, 500.0)):
            window.model.components.append(pf.Component(
                name=name, shape="gaussian", position=pf.Parameter(place), height=pf.Parameter(height),
                fwhm_g=pf.Parameter(width), splitting=pf.Parameter(13.1, True),
            ))
        window.save_template("CG7")
        self.addCleanup(window.delete_template, "CG7")

    def test_the_energies_go_into_the_unit_of_the_spectrum(self) -> None:
        self._template()
        for unit, per_unit in (("keV", 1000.0), ("meV", 0.001), ("eV", 1.0)):
            with self.subTest(unit):
                window = self._window(per_unit, f"Photon energy ({unit})")
                window.apply_template("CG7")
                first, second = window.model.components
                np.testing.assert_allclose(
                    (first.position.value, first.fwhm_g.value, second.position.value, second.fwhm_g.value,
                     second.splitting.value),
                    np.array((708.0, 2.0, 721.1, 2.5, 13.1)) / per_unit,
                )
                self.assertAlmostEqual(window.model.slope.value / (3.0 * per_unit), 1.0)  # counts per unit
                self.assertEqual((first.height.value, window.model.offset.value), (1000.0, 100.0))
                result = window.run_fit()
                self.assertGreater(result.r_squared, 0.999999)
                np.testing.assert_allclose(
                    [component.position.value for component in window.model.components],
                    np.array((708.0, 721.1)) / per_unit,
                )

    def test_edge_steps_and_a_shirley_background(self) -> None:
        model = pf.FitModel(
            background="shirley", shirley=pf.Parameter(0.02), ev_per_unit=1.0, fit_range=(700.0, 730.0),
            edge_steps=EdgeSteps(pre=701.0, edges=(708.0, 721.0), post=728.0, width=1.5, average=0.5, levels=(1.0, 3.0)),
        )
        in_kev = ec.model_in_unit(model, 1000.0)
        self.assertAlmostEqual(in_kev.shirley.value, 20.0)  # of an integral over keV
        np.testing.assert_allclose(in_kev.edge_steps.points(), (0.701, 0.708, 0.721, 0.728))
        np.testing.assert_allclose(
            (in_kev.edge_steps.width, in_kev.edge_steps.average, *in_kev.fit_range), (0.0015, 0.0005, 0.7, 0.73)
        )
        self.assertEqual((in_kev.edge_steps.levels, in_kev.ev_per_unit), ((1.0, 3.0), 1000.0))
        self.assertEqual(model.edge_steps.pre, 701.0)

    def test_a_template_of_an_earlier_version_says_no_unit(self) -> None:
        self._template()
        saved = json.loads(app_settings().value(TEMPLATES_KEY))
        saved["CG7"].pop("ev_per_unit")
        app_settings().setValue(TEMPLATES_KEY, json.dumps(saved))
        window = self._window(1000.0, "Photon energy (keV)")
        window.apply_template("CG7")
        self.assertEqual(window.model.components[0].position.value, 708.0)

    def test_one_of_kinetic_energies_is_not_put_on_binding_energies(self) -> None:
        kinetic = self._window(1.0, "Kinetic energy (eV)")
        kinetic.model.components.append(pf.Component(name="a", position=pf.Parameter(708.0)))
        kinetic.save_template("CG7 KE")
        self.addCleanup(kinetic.delete_template, "CG7 KE")
        window = self._window(1.0, "Binding energy (eV)")
        window.apply_template("CG7 KE")
        self.assertEqual((window.model.components, window.axis_mode(), window._undo), ([], "binding", []))
        self.assertIn(
            "was made on a kinetic energy axis, this spectrum is on a binding energy axis", window.lbl_stats.text()
        )
        window.model.components.append(pf.Component(name="b", position=pf.Parameter(84.0)))
        window.save_template("CG7 BE")
        self.addCleanup(window.delete_template, "CG7 BE")
        kinetic.apply_template("CG7 BE")
        self.assertEqual([component.name for component in kinetic.model.components], ["a"])
        # An axis whose name does not say takes the template's, as before.
        plain = self._window(1.0, "Energy (eV)")
        plain.apply_template("CG7 KE")
        self.assertEqual((plain.axis_mode(), plain.model.components[0].position.value), ("kinetic", 708.0))


class StandardDeviationOfASampleTests(ProfileWindowCase):
    """CG8: Spacing, Stats of Interactive XMC(L)D and the clusters of Spectral
    PCA divided by n where ROI stats divides by n - 1."""

    def test_spacings(self) -> None:
        window = LineProfileWindow()
        self.addCleanup(dispose, window)
        window.set_profile(np.linspace(0.0, 5.0, 51), np.ones(51), 0, "a", ((0.0, 0.0), (5.0, 0.0)), 1)
        window.btn_measure.setChecked(True)
        window.btn_measure_avg.setChecked(True)
        for place in (0.0, 0.9):
            window._add_average_position(place)
        self.assertIn("n=1 | axis average=0.9, distances=0.9", window.measurement_label.text())
        for place in (2.1, 3.0, 4.2):
            window._add_average_position(place)
        # 0.9, 1.2, 0.9, 1.2: four times 0.15 from 1.05, sqrt(4 * 0.0225 / 3).
        self.assertIn(
            "n=4 | axis average=1.05, standard deviation=0.173205, distances=0.9, 1.2, 0.9, 1.2",
            window.measurement_label.text(),
        )
        window.btn_reciprocal_mode.setChecked(True)
        # (1 / 0.9 + 1 / 1.2) / 2, where 1 / 1.05 is 0.952381; 0.138889 from
        # it to either, times sqrt(4 / 3).
        self.assertIn(
            "n=4 | average of the reciprocals=0.972222, standard deviation=0.160375",
            window.measurement_label.text(),
        )

    def test_stats_of_an_xmcd_and_roi_stats_agree(self) -> None:
        # 1, 2, 4 and 9: 3, 2, 0 and 5 from 4, sqrt(38 / 3).
        values = np.array([[1.0, 2.0], [4.0, 9.0]])
        self.assertAlmostEqual(InteractiveXMCDWindow._summary(values)["std"], 3.559026, 6)
        stats = region_statistics(ImageStack(values[None], name="a"), (-0.5, -0.5, 2.0, 2.0), 0)
        self.assertAlmostEqual(stats["sdev"], 3.559026, 6)
        self.assertTrue(np.isnan(InteractiveXMCDWindow._summary(np.array([7.0]))["std"]))  # one pixel, as there

    def test_the_spectra_of_a_cluster(self) -> None:
        # Two materials: three pixels of 10, 20, 30 times one spectrum, and
        # one pixel of another.
        spectra = np.array([[10.0, 0.0, 10.0], [12.0, 0.0, 12.0], [14.0, 0.0, 14.0], [0.0, 90.0, 0.0]])
        stack = ImageStack(spectra.T.reshape(3, 2, 2), name="a")
        clusters = cluster_pca(fit_spectral_pca(stack), 2, 2)
        self.assertEqual(clusters.counts.tolist(), [3, 1])
        np.testing.assert_allclose(clusters.spectra[0], (12.0, 0.0, 12.0), atol=1e-9)
        np.testing.assert_allclose(clusters.standard_deviations, ((2.0, 0.0, 2.0), (np.nan,) * 3), atol=1e-9)
        self.assertEqual(clusters.settings["std_ddof"], 1)


class BindingOnAKineticAxisTests(OtherUnitsCase, XPSCase):
    """CG9a: a curve of binding energies was put on a graph of kinetic ones
    by its numbers, both being in eV, and used in w1 / w2."""

    def _curve(self, name: str, energy, counts, label: str) -> str:
        axis = xr.DataArray(np.asarray(energy), dims=("energy",), attrs={"units": "eV", "long_name": label})
        array = xr.DataArray(np.asarray(counts), dims=("energy",), coords={"energy": axis})
        return self.window.experiment.add_profile(array, name=name, kind="line profile").item_id

    def test_a_saved_curve_added_to_a_graph(self) -> None:
        kinetic = np.arange(90.0, 110.0, 0.05)
        counts = 10.0 + 1000.0 * np.exp(-(((kinetic - 100.4) / 0.4) ** 2))
        curves = {
            "ke": self._curve("ke", kinetic, counts, "kinetic energy"),
            "be": self._curve("be", 195.73 - kinetic, counts, "Binding energy"),
            "ke2": self._curve("ke2", kinetic, 2.0 * counts, "Kinetic energy"),
        }
        for own, other, said in (
            ("ke", "be", "its x axis is in binding energy, the graph's in kinetic energy"),
            ("be", "ke", "its x axis is in kinetic energy, the graph's in binding energy"),
        ):
            with self.subTest(own):
                self.window.display_experiment_item(curves[own])
                graph = self.window.saved_profile_windows[curves[own]]
                self.window._add_dropped_profiles(graph, [curves[other]])
                self.assertIn(f"{other}: {said}; drawn by its numbers", self.window.statusBar().currentMessage())
                result, message = self._calculate(graph)
                self.assertIsNone(result)
                self.assertIn(said, message)
        # Two of a kind as before.
        graph = self.window.saved_profile_windows[curves["ke"]]
        graph.clear_dropped_profiles()
        self.window._add_dropped_profiles(graph, [curves["ke2"]])
        self.assertNotIn("its x axis", self.window.statusBar().currentMessage())
        np.testing.assert_allclose(self._calculate(graph)[0], 0.5)

    def test_an_xps_profile_turned_to_the_other_axis(self) -> None:
        item, display = self._spectrum("a", ((100.0, 1000.0),), columns=200)
        xps = self._xps(item, display, 0.01, columns=200)
        added = self._curve("ke", xps._x, xps._y, "kinetic energy")
        self.window._add_dropped_profiles(xps, [added])
        self.assertIsNone(xps._dropped_profiles[0]["unlike"])
        xps.cmb_energy_mode.setCurrentIndex(xps.cmb_energy_mode.findData("BE"))
        self.assertEqual(xps._dropped_profiles[0]["unlike"], ("kinetic energy", "binding energy"))
        xps.cmb_energy_mode.setCurrentIndex(xps.cmb_energy_mode.findData("KE"))
        self.assertIsNone(xps._dropped_profiles[0]["unlike"])

    def test_compare_in_a_z_profile(self) -> None:
        shown = {}
        for name, label in (("ke", "Kinetic energy"), ("be", "Binding energy")):
            array = ImageStack(np.arange(4.0)[:, None, None] * np.ones((4, 12, 14)) + 1.0, name=name).data_array
            array = array.assign_coords(z=("z", 95.0 + np.arange(4.0), {"units": "eV", "long_name": label}))
            shown[name] = self.window.add_stack_to_experiment(ImageStack.from_xarray(array, name=name))
        self.window.display_experiment_item(shown["ke"])
        z_profile = self._z_profile(shown["ke"], self.window.stack_display_windows[shown["ke"]])
        self._compare(z_profile, shown["be"])
        said = "its x axis is in binding energy, the graph's in kinetic energy"
        self.assertEqual(self.window.statusBar().currentMessage(), f"Compare: be: {said}; drawn by its numbers.")
        result, message = self._calculate(z_profile)
        self.assertIsNone(result)
        self.assertIn(said, message)


class RatiosHaveNoUnitTests(unittest.TestCase):
    """CG9b: an image in A divided by a reference in A was still in A."""

    def test_the_three_normalisations(self) -> None:
        def image(value: float, unit: str, layers: int = 1) -> ImageStack:
            array = ImageStack(np.full((layers, 4, 5), value), name="a").data_array
            array.attrs.update({"units": unit, "long_name": "Current", "FoVRot": 3.0})
            return ImageStack.from_xarray(array, name="a")

        for unit in ("A", "deg"):
            source = image(6.0, unit, 2)
            for ratio in (
                normalize_stack_by_image(source, image(2.0, unit)), normalize_stack_by_line(source, np.array([2.0, 2.0])),
                normalize_stack_by_stack(source, image(2.0, unit, 2)),
            ):
                np.testing.assert_array_equal(ratio.data, 3.0)
                attrs = ratio.data_array.attrs
                self.assertEqual((attrs["units"], attrs["long_name"], attrs["FoVRot"]), ("", "normalised intensity", 3.0))
                self.assertIsNone(angle_period(ratio))  # no map of angles, whose means are circular
            self.assertEqual(source.data_array.attrs["units"], unit)


class AreasOfUnevenPixelsTests(ProfileWindowCase):
    """CG9c: the areas of the overlap classes were counts times a mean
    pixel, on an axis with pixels of different widths too."""

    def test_the_table_of_classes(self) -> None:
        # Ten columns 0.1 µm wide and ten of 1 µm, four rows of 0.5 µm. One
        # element on the narrow half, another on the lower half of all.
        edges = np.concatenate([0.1 * np.arange(11.0), 1.0 + np.arange(1.0, 11.0)])
        x = 0.5 * (edges[:-1] + edges[1:])
        narrow, lower = np.zeros((4, 20)), np.zeros((4, 20))
        narrow[:, :10], lower[2:] = 1.0, 1.0
        ids = []
        for name, picture in (("Fe", narrow), ("Co", lower)):
            array = ImageStack(picture[None], name=name).data_array.assign_coords(
                x=("x", x, {"units": "µm"}), y=("y", 0.5 * np.arange(4.0), {"units": "µm"})
            )
            ids.append(self.window.add_stack_to_experiment(ImageStack.from_xarray(array, name=name)))
        stack = self.window.experiment.get(ids[0]).stack
        widths = np.abs(np.diff(stack.axis_edges("x")))
        self.window.show_rgb_composite(ids)
        composite = self.window.rgb_composite_window
        composite.set_mode("classes")
        composite.refresh()
        areas = [float(composite.table.item(code, 2).text().split()[0]) for code in range(4)]
        # Where a pixel ends lies halfway between two centres: the last
        # narrow and the first wide one meet at 1.225 µm, not at 1.
        self.assertAlmostEqual(float(widths[:10].sum()), 1.225)
        self.assertAlmostEqual(float(widths[10:].sum()), 9.775)
        right = (9.775, 1.225, 9.775, 1.225)  # none, Fe, Co, both: 1 µm high
        np.testing.assert_allclose(areas, right, rtol=1e-3)


class StrayCrossSectionTests(unittest.TestCase):
    """CG9d: the first value of four of Yeh and Lindau's curves is thousands
    of times too high, in their tables too: V 3d had 233 000 Mbarn at 16.7 eV."""

    def test_no_curve_has_a_point_far_above_all_its_others(self) -> None:
        curves = photoionization_curves()
        self.assertEqual(len(curves), 737)
        for name, curve in curves.items():
            self.assertTrue(np.all(np.diff(curve.photon_energy_ev) > 0.0), name)
            second, top = np.sort(curve.cross_section)[-2:]
            # The steepest that is no fault: Al 3p, 2.12 and 0.144 Mbarn.
            self.assertLess(top, 20.0 * second, name)

    def test_the_four_curves_against_the_tables(self) -> None:
        # Elettra's tables of Yeh and Lindau, at energies within the stretch
        # and beyond it (the bundled table has steps of 7 eV: some % less at
        # the top of a curve).
        for element, level, below, table in (
            ("V", "3d", 14.9, {15.0: 4.043, 16.7: 4.598, 20.0: 5.524, 30.0: 6.701, 40.0: 6.019}),
            ("Ru", "4d", 14.9, {15.0: 16.83, 16.7: 19.25, 20.0: 23.92, 30.0: 31.98, 40.0: 21.71}),
            ("Ne", "2p", 21.0, {21.22: 6.514, 26.86: 8.544, 30.0: 8.97, 40.0: 8.979, 60.0: 7.088}),
            ("Tl", "4f", 154.0, {155.0: 0.3852, 160.0: 0.4075, 170.0: 0.3939, 180.0: 0.422, 190.0: 0.529}),
        ):
            with self.subTest(element=element, level=level):
                values = [photoionization_cross_section(element, level, energy) for energy in table]
                np.testing.assert_allclose(values, list(table.values()), rtol=0.065)
                self.assertIsNone(photoionization_cross_section(element, level, below))


class DirectionOfTheArrowsInTheTableTests(unittest.TestCase):
    """CG9e: Export CSV of an arrow map gave the map's angles alone: an arrow
    drawn at 5 degrees, with an offset of -25, stood there as 30."""

    def test_the_direction_drawn(self) -> None:
        # Two blocks, one without values.
        angles = np.full((4, 8), 30.0)
        angles[:, 4:] = np.nan
        for period, offset, anticlockwise, right in (
            (360, -25.0, True, "5"), (360, -25.0, False, "-55"), (360, 170.0, True, "-160"),
            (180, 70.0, True, "-80"), (180, 60.0, True, "90"), (180, 0.0, True, "30"),
        ):
            with self.subTest(period=period, offset=offset, anticlockwise=anticlockwise):
                blocks = block_field(
                    angles, period=period, block=4, x_coords=np.arange(8.0), y_coords=np.arange(4.0)
                )
                settings = ArrowMapSettings(period=period, offset=offset, anticlockwise=anticlockwise)
                rows = [
                    line.split(",")
                    for line in csv_text(blocks, settings, x_units="px", y_units="px").splitlines()
                ]
                self.assertEqual(rows[0][2], "angle (deg)")
                self.assertEqual(rows[0][-2:], ["arrow", "direction drawn (deg)"])
                self.assertAlmostEqual(float(rows[1][2]), 30.0)
                self.assertAlmostEqual(float(rows[1][-1]), float(right))
                self.assertEqual(rows[2][-2:], ["0", ""])
                # As the arrow lies on the screen, where up is minus y.
                arrows = arrows_of(blocks, settings, pixel=1.0)
                turned = np.degrees(np.arctan2(-arrows.uy[0], arrows.ux[0])) - float(right)
                self.assertAlmostEqual(abs((turned + 0.5 * period) % period - 0.5 * period), 0.0)


class BothLinesOfADoubletTests(unittest.TestCase):
    """CG2: the Al Kα table had one line of Ce 4d, Gd 4d, Er 4f and Tm 4f, and
    the whole level counted with that line's factor alone."""

    # Scofield 1976, Table 2, 1487 eV: j = l - 1/2 and l + 1/2.
    ADDED = {"Ce": ("4d", 2.84, 4.09), "Gd": ("4d", 4.26, 6.14), "Er": ("4f", 1.69, 2.13), "Tm": ("4f", 2.05, 2.59)}
    BESIDE = {"Ce": ("La", "Pr"), "Gd": ("Eu", "Tb"), "Er": ("Ho", "Yb"), "Tm": ("Ho", "Yb")}

    @staticmethod
    def _factors(symbol: str, level: str) -> list[float]:
        return [
            line.relative_sensitivity for line in xps_element_map()[symbol].core_lines
            if line.transition.startswith(level)
        ]

    def test_every_p_d_and_f_level_has_both_its_lines(self) -> None:
        for element in xps_element_map().values():
            levels: dict[str, list[str]] = {}
            for line in element.core_lines:
                if line.transition[1] != "s":
                    levels.setdefault(line.transition[:2], []).append(line.transition[2:])
            for level, lines in levels.items():
                with self.subTest(element=element.symbol, level=level):
                    twice_l = 2 * "spdf".index(level[1])
                    self.assertEqual(sorted(lines), [f"{twice_l - 1}/2", f"{twice_l + 1}/2"])

    def test_the_four_factors_go_with_their_neighbours(self) -> None:
        carbon = photoionization_cross_section("C", "1s", 1486.6)

        def against_yeh_lindau(symbol: str, level: str) -> float:
            """Yeh and Lindau's cross section of the level over the factors."""
            cross_section = photoionization_cross_section(symbol, level, 1486.6) / carbon
            return cross_section / sum(self._factors(symbol, level))

        for symbol, (level, low, high) in self.ADDED.items():
            with self.subTest(symbol):
                self.assertEqual(self._factors(symbol, level), [low, high])
                beside = [self._factors(neighbour, level) for neighbour in self.BESIDE[symbol]]
                for index, factor in enumerate((low, high)):
                    self.assertTrue(beside[0][index] < factor < beside[1][index])
                # The ratio of the two lines hardly changes along the row.
                ratio = np.mean([lines[1] / lines[0] for lines in beside])
                self.assertAlmostEqual(high / low / ratio, 1.0, delta=0.005)
                # Yeh and Lindau's 4f is 8 to 9 % above Scofield's in all
                # rare earths, their 4d the same.
                expected = np.mean([against_yeh_lindau(neighbour, level) for neighbour in self.BESIDE[symbol]])
                self.assertAlmostEqual(against_yeh_lindau(symbol, level) / expected, 1.0, delta=0.03)
                if level == "4d":
                    self.assertAlmostEqual(against_yeh_lindau(symbol, level), 1.0, delta=0.03)

    def test_an_alloy_with_as_many_atoms_of_both(self) -> None:
        # Areas as Al Kα gives them for one atom each: Gd 4d 4.26 + 6.14,
        # Fe 2p 5.60 + 10.82 (Scofield). It came out as 62.9 % Gd.
        def line(name: str, position: float, area: float, **doublet) -> pf.Component:
            width = 1.4
            height = area / (width * np.sqrt(np.pi / (4.0 * np.log(2.0))))
            return pf.Component(
                name=name, shape="gaussian", position=pf.Parameter(position),
                height=pf.Parameter(height), fwhm_g=pf.Parameter(width), **doublet,
            )

        fits = []
        for component, fit_range in (
            (line("Gd 4d", 142.6, 10.40), (130.0, 155.0)),
            (
                line(
                    "Fe 2p3/2", 706.8, 10.82, doublet=True, partner="Fe 2p1/2",
                    splitting=pf.Parameter(13.1), ratio=pf.Parameter(5.60 / 10.82),
                ),
                (695.0, 735.0),
            ),
        ):
            model = pf.FitModel(components=[component], background="none", fit_range=fit_range)
            fits += populations_from_model(model, component.name)
        amounts = atomic_percent(fits, source="al_ka")
        self.assertEqual(amounts.warnings, [])
        for symbol in ("Gd", "Fe"):
            self.assertAlmostEqual(amounts.elements[symbol], 50.0, places=3)


if __name__ == "__main__":
    unittest.main()
