"""The angle histogram: pixels per angle of an angle map, as a rose plot."""

from __future__ import annotations

import csv
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6 import sip
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QFileDialog, QMessageBox

from pyathina.angle_histogram import (
    AngleHistogramWindow,
    count_angles,
    crystal_direction_labels,
    direction_colors,
    guess_angle_unit,
    parse_direction,
)
from pyathina.colormaps import twilight_shifted
from pyathina.experiment import Experiment
from pyathina.models import ImageStack
from pyathina.project_io import save_experiment_hdf5
from pyathina.theme import DARK, LIGHT, apply_appearance
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose

BAR = '<span style="text-decoration: overline">{}</span>'


class CountingTests(unittest.TestCase):
    def test_angles_a_period_apart_share_a_bin(self) -> None:
        histogram = count_angles([1.0, 181.0, -179.0, 46.0, -134.0], period=180, bin_width=45)
        np.testing.assert_array_equal(histogram.counts, [3, 2, 0, 0])
        np.testing.assert_allclose(histogram.centers, [22.5, 67.5, 112.5, 157.5])
        self.assertEqual(histogram.total, 5)
        np.testing.assert_allclose(histogram.percent, [60, 40, 0, 0])

    def test_full_turn_and_fourfold_symmetry(self) -> None:
        angles = [10.0, 100.0, 190.0, 280.0]
        np.testing.assert_array_equal(
            count_angles(angles, period=360, bin_width=90).counts, [1, 1, 1, 1]
        )
        np.testing.assert_array_equal(
            count_angles(angles, period=90, bin_width=45).counts, [4, 0]
        )

    def test_nan_pixels_and_the_mask_are_left_out(self) -> None:
        angles = np.array([[10.0, np.nan], [20.0, 30.0]])
        mask = np.array([[True, True], [False, True]])
        histogram = count_angles(angles, period=180, bin_width=90, mask=mask)
        self.assertEqual(histogram.total, 2)
        with self.assertRaises(ValueError):
            count_angles(angles, mask=np.ones((3, 3), dtype=bool))

    def test_radians_and_bin_width_rounding(self) -> None:
        histogram = count_angles(np.radians([10.0, 100.0]), unit="radians", period=180, bin_width=90)
        np.testing.assert_array_equal(histogram.counts, [1, 1])
        histogram = count_angles([0.0], period=180, bin_width=7.0)
        self.assertEqual(histogram.bins, 26)
        self.assertAlmostEqual(histogram.bin_width, 180 / 26)

    def test_a_set_direction_in_radians_is_in_the_bin_that_begins_there(self) -> None:
        # One axis at +-pi/2 filled two wedges, 85-90 and 90-95 (2026-12-26).
        for precision in (np.float32, np.float64):
            for period in (360, 180, 90):
                for width in (1.0, 2.5, 3.0, 5.0, 7.5, 15.0, 22.5, 45.0):
                    with self.subTest(precision=precision, period=period, width=width):
                        borders = np.arange(round(period / width)) * width
                        for turned in (borders, borders - period):
                            angles = np.radians(turned).astype(precision)
                            histogram = count_angles(angles, unit="radians", period=period, bin_width=width)
                            np.testing.assert_array_equal(histogram.counts, 1)
            axis = np.array([np.pi / 2, -np.pi / 2] * 5, dtype=precision)
            self.assertEqual(count_angles(axis, unit="radians", bin_width=5).counts[18], 10)
        # Only within the rounding: 0.001 degrees below is below.
        self.assertEqual(count_angles(np.radians([89.999]), unit="radians", bin_width=5).counts[17], 1)

    def test_values_at_the_top_of_a_period_land_in_the_last_bin(self) -> None:
        histogram = count_angles([179.999, -1e-12], period=180, bin_width=10)
        self.assertEqual(histogram.counts[-1], 2)
        # The number next to 180 is 180 but for rounding: the axis of 0.
        histogram = count_angles([np.nextafter(180.0, 0.0), 0.0, 180.0], period=180, bin_width=10)
        self.assertEqual(histogram.counts[0], 3)

    def test_bad_settings_are_refused(self) -> None:
        with self.assertRaises(ValueError):
            count_angles([1.0], period=120)
        with self.assertRaises(ValueError):
            count_angles([1.0], bin_width=0)

    def test_unit_guess(self) -> None:
        self.assertEqual(guess_angle_unit([0.0, 80.0], "rad"), "radians")
        self.assertEqual(guess_angle_unit([0.0, 1.0], "deg"), "degrees")
        self.assertEqual(guess_angle_unit(np.linspace(-1.5, 1.5, 9)), "radians")
        self.assertEqual(guess_angle_unit(np.linspace(-90, 90, 9)), "degrees")
        self.assertEqual(guess_angle_unit([0.1, 0.2]), "degrees")  # too little spread
        self.assertEqual(guess_angle_unit([np.nan]), "degrees")


class LabelTests(unittest.TestCase):
    def test_directions_parse_in_the_usual_forms(self) -> None:
        self.assertEqual(parse_direction("[1-10]"), (1, -1, 0))
        self.assertEqual(parse_direction("[-1 1 0]"), (-1, 1, 0))
        self.assertEqual(parse_direction("110"), (1, 1, 0))
        self.assertEqual(parse_direction("<10, 0, 1>"), (10, 0, 1))
        for text in ("", "[000]", "[1a0]", "[1]"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_direction(text)

    def test_cubic_labels_as_in_a_figure(self) -> None:
        labels = crystal_direction_labels("[100]", "[010]")
        one_bar = BAR.format(1)
        self.assertEqual(
            labels,
            [
                "[100]", "[110]", "[010]", f"[{one_bar}10]",
                f"[{one_bar}00]", f"[{one_bar}{one_bar}0]", f"[0{one_bar}0]", f"[1{one_bar}0]",
            ],
        )
        rotated = crystal_direction_labels("[110]", "[1-10]")
        self.assertEqual(rotated[1], "[100]")
        self.assertEqual(rotated[3], f"[0{one_bar}0]")

    def test_diagonals_need_equal_perpendicular_directions(self) -> None:
        labels = crystal_direction_labels("[100]", "[011]")
        self.assertEqual(labels[1], "")
        self.assertEqual(labels[2], "[011]")
        with self.assertRaises(ValueError):
            crystal_direction_labels("[10]", "[010]")


class _Levels:
    """A stand-in for an image's histogram: gray from low to high."""

    def __init__(self, low: float, high: float) -> None:
        self.levels = (low, high)

    def getLookupTable(self, n=512, alpha=False):  # noqa: N802 (pyqtgraph API)
        ramp = np.linspace(0, 255, n).astype(np.uint8)
        return np.repeat(ramp[:, None], 3, axis=1)

    def getLevels(self):  # noqa: N802 (pyqtgraph API)
        return self.levels


class ColorTests(unittest.TestCase):
    def test_a_direction_takes_the_color_of_its_value_in_the_levels(self) -> None:
        source = _Levels(-90.0, 90.0)
        # 135° on a −90…90 map is the value −45: a quarter of the way up.
        colors = direction_colors([135.0, 315.0, 45.0], source)
        self.assertEqual(int(colors[0, 0]), int(colors[1, 0]))
        self.assertAlmostEqual(int(colors[0, 0]), 64, delta=2)
        self.assertAlmostEqual(int(colors[2, 0]), 191, delta=2)

    def test_the_color_wheel_range_wins_and_radians_convert(self) -> None:
        source = _Levels(0.0, 360.0)
        # 225° is −135 on a −180…180 wheel: below the levels, the lowest color.
        on_wheel = direction_colors([225.0], source, wheel_range=(-180.0, 180.0))
        on_levels = direction_colors([225.0], source)
        self.assertEqual(int(on_wheel[0, 0]), 0)
        self.assertAlmostEqual(int(on_levels[0, 0]), 159, delta=2)
        radians = direction_colors([45.0], _Levels(-np.pi / 2, np.pi / 2), unit="radians")
        self.assertAlmostEqual(int(radians[0, 0]), 191, delta=2)


class WindowTests(MainWindowTestCase):
    """The angle histogram in the application."""

    CLEAR_SETTINGS = ("angle_histogram",)  # the bin width of the test before

    def setUp(self) -> None:
        super().setUp()
        rng = np.random.default_rng(5)
        layers = []
        for share in (0.25, 0.75):
            angle = np.where(rng.random((30, 40)) < share, -45.0, 45.0)
            angle += rng.normal(0.0, 3.0, angle.shape)
            angle[0, 0] = np.nan
            layers.append(angle)
        self.layers = layers
        coords = {
            "z": xr.DataArray([2.0, 8.0], dims=("z",), attrs={"units": "nm"}),
            "y": xr.DataArray(np.arange(30.0), dims=("y",)),
            "x": xr.DataArray(np.arange(40.0), dims=("x",)),
        }
        data = xr.DataArray(
            np.stack(layers).astype(np.float32), dims=("z", "y", "x"),
            coords=coords, attrs={"units": "deg"}, name="intensity",
        )
        self.item_id = self.window.add_stack_to_experiment(
            ImageStack.from_xarray(data, name="phase")
        )
        self.amplitude = np.tile(np.linspace(0.0, 1.0, 40), (30, 1))
        self.amp_id = self.window.add_stack_to_experiment(
            ImageStack(self.amplitude[np.newaxis], name="amplitude")
        )
        self.window.display_experiment_item(self.item_id)
        self.display = self.window.stack_display_windows[self.item_id]
        self.window._set_active_window(self.item_id, self.display)
        self.viewer = self.display.viewer
        self.viewer.hist.gradient.setColorMap(twilight_shifted())
        self.viewer.hist.setLevels(-90.0, 90.0)
        self.app.processEvents()

    def settle(self) -> None:
        """Let windows settle, then wait for the histogram's pending refresh
        (a 30 ms timer that each change restarts): a fixed wait alone missed
        it on a busy machine."""
        QTest.qWait(60)
        histogram = self.window.angle_histogram_window
        if histogram is not None:
            self.assertTrue(self._wait_until(lambda: not histogram._timer.isActive()))
        self.app.processEvents()

    def open_histogram(self) -> AngleHistogramWindow:
        self.window.run_command("angle_histogram")
        self.settle()
        histogram = self.window.angle_histogram_window
        self.assertTrue(histogram.isVisible())
        return histogram

    def test_one_infinite_pixel_leaves_the_threshold_its_decimals(self) -> None:
        """A limit of 0.000005 became 0, and every pixel counted."""
        histogram = self.open_histogram()
        for extra in (np.inf, -np.inf, np.nan, 1.0):
            values = np.tile([0.0, 4e-6, 5e-6, 6e-6], (30, 10))
            values[0, 0] = extra
            mask = self.window.add_stack_to_experiment(ImageStack(values[None], name="Fe"))
            histogram._fill_only_where()
            histogram.cmb_only.setCurrentIndex(histogram.cmb_only.findData(mask))
            histogram.spin_threshold.setValue(5e-6)
            histogram.refresh()
            self.assertEqual(histogram.spin_threshold.value(), 5e-6)
            self.assertEqual(histogram.histogram.total, 600)

    def phases(self) -> tuple:
        """A complex dataset (22° and 32°) shown as its phase, and the window."""
        phase = np.broadcast_to(np.array([22.0, 32.0])[:, None, None], (2, 12, 16))
        item_id = self.window.add_stack_to_experiment(ImageStack(np.exp(1j * np.deg2rad(phase)), name="Fe"))
        display = self.window.display_experiment_item(item_id) or self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id, display)
        display.set_complex_view("phase")
        histogram = self.open_histogram()
        histogram.set_target(display)
        histogram.refresh()
        return item_id, display, histogram

    @staticmethod
    def peaks(histogram) -> list[float]:
        return [float(one.centers[np.argmax(one.counts)]) for _name, one in histogram.series_windows[-1].entries]

    def test_a_series_waits_for_the_change_before_it(self) -> None:
        """Asked for just after the phase went from radians to degrees, it
        read the degrees as radians."""
        _item_id, display, histogram = self.phases()
        for degrees in (True, False, True):
            display.set_phase_degrees(degrees)
            histogram.show_layer_series()
            np.testing.assert_allclose(self.peaks(histogram), [22.5, 32.5], atol=1.0)

    def test_a_series_of_phases_takes_complex_datasets(self) -> None:
        """They were left out without a word: one rose came for two datasets."""
        item_id, display, histogram = self.phases()
        ids = [item_id]
        for name, phase, is_complex in (("Co", 62.0, True), ("Ni", 102.0, False)):
            values = np.full((1, 12, 16), phase)
            stack = ImageStack(np.exp(1j * np.deg2rad(values)) if is_complex else values, name=name)
            if not is_complex:
                stack.data_array.attrs["units"] = "deg"
            ids.append(self.window.add_stack_to_experiment(stack))
        for degrees in (False, True):
            display.set_phase_degrees(degrees)
            self.window.workspace.select_datasets(ids)
            with patch.object(QMessageBox, "information") as box:
                histogram.show_dataset_series()
            box.assert_not_called()
            np.testing.assert_allclose(self.peaks(histogram), [22.5, 62.5, 102.5], atol=1.0)

    def test_only_where_takes_the_layer_at_the_same_field(self) -> None:
        """An amplitude measured with the field down picked the pixels of the
        first layer with its values at the last field; so did the arrow map's
        weight. A dataset of a series is counted with the layer of its own
        first field."""
        from pyathina.arrow_map import ArrowMapSettings

        def add(values, fields, name, units=""):
            stack = ImageStack(np.asarray(values, dtype=float), name=name)
            stack.data_array.attrs["units"] = units
            z = xr.DataArray(np.asarray(fields, dtype=float), dims="z", attrs={"units": "mT", "long_name": "Field"})
            return self.window.add_stack_to_experiment(
                ImageStack.from_xarray(stack.data_array.assign_coords(z=z), name=name)
            )

        fields = np.array([0.0, 10.0, 20.0, 30.0])
        strong = np.arange(24)[None, None, :] < 4 * np.arange(1, 5)[:, None, None]  # 4 columns more at each field
        strong = np.broadcast_to(strong, (4, 16, 24))
        angle_id = add(np.where(strong, 10.0, 80.0), fields, "angle", "deg")
        up, down = add(strong, fields, "up"), add(strong[::-1], fields[::-1], "down")
        self.window.display_experiment_item(angle_id)
        display = self.window.stack_display_windows[angle_id]
        self.window._set_active_window(angle_id, display)
        histogram = self.open_histogram()
        for weight in (up, down):
            histogram._fill_only_where()
            histogram.cmb_only.setCurrentIndex(histogram.cmb_only.findData(weight))
            histogram.spin_threshold.setValue(0.5)
            settings = ArrowMapSettings(angle_item_id=angle_id, weight_item_id=weight, period=360, block=4)
            for layer in range(4):
                display.set_frame(layer)
                mask = histogram._pixel_mask(display, (16, 24), layer)
                np.testing.assert_array_equal(mask, strong[layer])
                field = self.window._arrow_map_field(display, settings)
                np.testing.assert_array_equal(np.nan_to_num(field.weight[0]), np.arange(6) <= layer)
            self.assertNotIn("paired", histogram.lbl_error.text())
            # Of a series: its own first layer, at 30 mT here.
            other = self.window.experiment.get(down)
            counted = histogram._pixel_mask(display, (16, 24), 0, other)
            np.testing.assert_array_equal(counted, strong[3])
        # T and mT are not converted: by their number, and the window says so.
        tesla = add(strong, fields / 1000, "tesla")
        self.window.experiment.get(tesla).stack.data_array.coords["z"].attrs["units"] = "T"
        histogram._fill_only_where()
        histogram.cmb_only.setCurrentIndex(histogram.cmb_only.findData(tesla))
        histogram.refresh()
        self.assertEqual(
            histogram.lbl_error.text(),
            "⚠ Only where: the layers are in mT in angle and in T in tesla, and are paired by their number.",
        )

    def test_the_domains_button_opens_it_on_the_active_image(self) -> None:
        self.window.processing.btn_angle_histogram.click()
        self.settle()
        histogram = self.window.angle_histogram_window
        self.assertTrue(histogram.isVisible())
        self.assertIs(histogram.target, self.display)
        self.assertEqual(histogram.histogram.total, int(np.isfinite(self.layers[0]).sum()))
        self.assertEqual(histogram.cmb_unit.currentData(), "degrees")
        self.assertIn("layer 0/1", histogram.lbl_target.text())

    def test_it_follows_layers_and_the_roi(self) -> None:
        histogram = self.open_histogram()
        self.display.set_frame(1)
        self.settle()
        self.assertEqual(histogram.histogram.total, int(np.isfinite(self.layers[1]).sum()))
        histogram.cmb_pixels.setCurrentIndex(histogram.cmb_pixels.findData("roi"))
        self.settle()
        self.assertIsNone(histogram.histogram)
        self.assertIn("No ROI", histogram.lbl_error.text())
        self.viewer.show_roi(True)
        self.viewer.set_roi(5.0, 5.0, 10.0, 10.0)
        self.settle()
        expected = int((self.viewer.selection_mask() & np.isfinite(self.layers[1])).sum())
        self.assertGreater(expected, 0)
        self.assertEqual(histogram.histogram.total, expected)
        self.assertFalse(histogram.lbl_error.isVisible())

    def test_a_saved_histogram_keeps_its_area_and_path(self) -> None:
        folder = self.window.experiment.create_folder("maps")
        self.window.experiment.move_item(self.item_id, folder.folder_id)
        histogram = self.open_histogram()
        histogram.cmb_pixels.setCurrentIndex(histogram.cmb_pixels.findData("roi"))
        self.viewer.show_roi(True)
        self.viewer.set_roi(5.0, 5.0, 10.0, 10.0)
        self.settle()
        metadata = histogram.profile_array().attrs["pyathina_analysis"]
        geometry = metadata["geometry"]
        self.assertEqual(geometry["type"], "rectangular_roi")
        self.assertEqual(
            tuple(geometry["physical"]), tuple(self.viewer.get_roi_bounds())
        )
        self.assertEqual(len(geometry["pixel"]), 4)
        self.assertEqual(
            metadata["source"]["data_browser_path"],
            self.window.experiment.item_path(self.item_id),
        )
        self.assertNotEqual(metadata["source"]["data_browser_path"], "phase")

    def test_long_names_never_widen_the_window(self) -> None:
        long = "a_rather_long_dataset_name_from_the_beamline_scan_0042_" * 3
        self.window.experiment.rename_item(self.amp_id, long + "amplitude")
        histogram = self.open_histogram()
        width = histogram.width()
        self.assertLess(width, 700)
        histogram._fill_only_where()
        histogram.cmb_only.setCurrentIndex(histogram.cmb_only.findData(self.amp_id))
        self.window.experiment.rename_item(self.item_id, long + "phase")
        histogram.refresh()
        self.settle()
        self.assertEqual(histogram.width(), width)
        self.assertIn(long, histogram.lbl_target.toolTip())

    def test_4d_datasets_are_not_offered_as_only_where(self) -> None:
        hyper = self.window.add_stack_to_experiment(
            ImageStack(np.ones((2, 2, 30, 40), np.float32), name="hyper")
        )
        histogram = self.open_histogram()
        histogram._fill_only_where()
        self.assertLess(histogram.cmb_only.findData(hyper), 0)

    def test_only_where_another_map_is_high_enough(self) -> None:
        histogram = self.open_histogram()
        histogram._fill_only_where()
        index = histogram.cmb_only.findData(self.amp_id)
        self.assertGreater(index, 0)
        self.assertLess(histogram.cmb_only.findData(self.item_id), 0)
        histogram.cmb_only.setCurrentIndex(index)
        histogram.spin_threshold.setValue(0.5)
        self.settle()
        keep = np.isfinite(self.layers[0]) & (self.amplitude >= 0.5)
        self.assertEqual(histogram.histogram.total, int(keep.sum()))

    def test_only_where_is_kept_while_that_map_is_in_front(self) -> None:
        """A look at the map chosen under Only where, and the rose of the
        angle map counted every pixel again."""
        histogram = self.open_histogram()
        histogram._fill_only_where()
        histogram.cmb_only.setCurrentIndex(histogram.cmb_only.findData(self.amp_id))
        histogram.spin_threshold.setValue(0.5)
        histogram.refresh()
        counted = histogram.histogram.total
        self.window.display_experiment_item(self.amp_id)
        weights = self.window.stack_display_windows[self.amp_id]
        histogram.set_target(weights)
        self.assertEqual(histogram.cmb_only.currentText(), "All pixels")  # not by itself
        histogram.set_target(self.display)
        histogram.refresh()
        self.assertEqual(histogram.cmb_only.currentData(), self.amp_id)
        self.assertEqual(histogram.histogram.total, counted)
        # All pixels, picked while it is shown already, is a choice too.
        histogram.set_target(weights)
        histogram.cmb_only.activated.emit(0)
        histogram.set_target(self.display)
        histogram.refresh()
        self.assertEqual(histogram.cmb_only.currentData(), "")
        self.assertEqual(histogram.histogram.total, int(np.isfinite(self.layers[0]).sum()))

    def test_all_pixels_picked_ends_the_own_significance_too(self) -> None:
        """Picked while the significance of the fit was in front, it was not
        taken: back on the angle map, 99 % was there again."""
        fit = {"pyathina_image_operations": [{"operation": "xmld_map_fit", "fit_id": "f1"}]}
        shown = {}
        for name, values, attrs in (
            ("Fe_significance", np.tile(np.linspace(0.0, 100.0, 40), (30, 1)), {"quantity": "XMLD significance"}),
            ("Fe_angle", self.layers[0], {"units": "deg"}),
        ):
            stack = ImageStack(np.asarray(values, dtype=float)[np.newaxis], name=name)
            stack.data_array.attrs.update({**attrs, **fit})
            item_id = self.window.add_stack_to_experiment(stack)
            self.window.display_experiment_item(item_id)
            shown[name] = item_id, self.window.stack_display_windows[item_id]
        (significance_id, significance), (angle_id, angle) = shown["Fe_significance"], shown["Fe_angle"]
        self.window._set_active_window(angle_id, angle)
        histogram = self.open_histogram()
        histogram.spin_threshold.setValue(0.5)
        histogram._fill_only_where()
        histogram.cmb_only.setCurrentIndex(histogram.cmb_only.findData(significance_id))
        histogram.refresh()
        self.assertEqual(histogram.spin_threshold.value(), 99.0)
        # After a look at the significance itself it is chosen again ...
        histogram.set_target(significance)
        histogram.set_target(angle)
        self.assertEqual(histogram.cmb_only.currentData(), significance_id)
        # ... but not when All pixels was picked there.
        histogram.set_target(significance)
        histogram.cmb_only.activated.emit(0)
        histogram.set_target(angle)
        histogram.refresh()
        self.assertEqual(histogram.cmb_only.currentData(), "")
        self.assertEqual(histogram.spin_threshold.value(), 0.5)  # the number from before the 99 %
        self.assertEqual(histogram.histogram.total, int(np.isfinite(self.layers[0]).sum()))

    def test_a_map_changed_from_radians_to_degrees_is_read_in_degrees(self) -> None:
        stack = ImageStack(np.radians(np.where(np.arange(40) < 20, 32.0, 77.0) * np.ones((1, 30, 1))), name="theta")
        stack.data_array.attrs["units"] = "rad"
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id, self.window.stack_display_windows[item_id])
        histogram = self.open_histogram()
        peaks = lambda: list(histogram.histogram.centers[histogram.histogram.counts > 0])
        self.assertEqual((histogram.unit, peaks()), ("radians", [32.5, 77.5]))
        console = self.window._console_window().console
        console.run_igor_line("theta = theta*180/pi")
        self.settle()
        console.run_igor_line('SetScale d 0,0,"deg", theta')
        self.settle()
        self.assertEqual((histogram.unit, peaks()), ("degrees", [32.5, 77.5]))
        # A unit chosen by hand stays as long as the units do.
        histogram.cmb_unit.setCurrentIndex(histogram.cmb_unit.findData("radians"))
        histogram.refresh()
        self.assertEqual(histogram.unit, "radians")

    def test_only_where_a_map_stored_from_high_to_low_y(self) -> None:
        # The image has 45° above y = 20, where this map is 1; its rows are
        # stored the other way round.
        y = np.arange(30.0)
        angle = np.where(y > 20, 45.0, -45.0)[:, None] * np.ones((1, 40))
        item_id = self.window.add_stack_to_experiment(ImageStack(angle[None], name="two"))
        high = np.where(y > 20, 1.0, 0.0)[:, None] * np.ones((1, 40))
        map_id = self.window.add_stack_to_experiment(
            ImageStack(high[None, ::-1], name="turned").with_linear_axis_ranges(y_range=(29.0, 0.0))
        )
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id, self.window.stack_display_windows[item_id])
        histogram = self.open_histogram()
        histogram._fill_only_where()
        histogram.cmb_only.setCurrentIndex(histogram.cmb_only.findData(map_id))
        histogram.spin_threshold.setValue(0.5)
        histogram.refresh()
        counted = histogram.histogram
        self.assertEqual(counted.total, 9 * 40)
        self.assertEqual(list(counted.centers[counted.counts > 0]), [47.5])

    def test_it_follows_the_active_window_and_waits_when_none_is_left(self) -> None:
        histogram = self.open_histogram()
        self.window.display_experiment_item(self.amp_id)
        other = self.window.stack_display_windows[self.amp_id]
        self.window._set_active_window(self.amp_id, other)
        self.settle()
        self.assertIs(histogram.target, other)
        self.assertIn("amplitude", histogram.lbl_target.text())
        other.close()
        self.display.close()
        self.settle()
        self.assertIsNone(histogram.target)
        self.assertIsNone(histogram.histogram)
        self.assertEqual(histogram.lbl_target.text(), "No image window is active.")
        histogram.close()
        self.window.display_experiment_item(self.item_id)
        display = self.window.stack_display_windows[self.item_id]
        self.window._set_active_window(self.item_id, display)
        self.assertIsNone(histogram.target)  # closed: it follows nothing
        histogram = self.open_histogram()
        self.assertIs(histogram.target, display)

    def test_it_counts_in_an_experiment_opened_after_it(self) -> None:
        # Opening a file replaces the experiment; the window, open since
        # before, must find the images of the file, which the first
        # experiment never had.
        histogram = self.open_histogram()
        other = Experiment()
        maps = other.add_stack(
            ImageStack(np.stack([self.layers[1]]).astype(np.float32), name="xmld_map")
        )
        weights = other.add_stack(
            ImageStack(self.amplitude[np.newaxis], name="xmld_map_amplitude")
        )
        self.assertIsNone(self.window.experiment.get(maps.item_id))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "other.h5"
            save_experiment_hdf5(other, path)
            opened = self.window.open_experiment_file(
                path, confirm_unsaved=False, remember=False
            )
            self.assertTrue(opened)
            self.settle()
            self.window.display_experiment_item(maps.item_id)
            display = self.window.stack_display_windows[maps.item_id]
            self.window._set_active_window(maps.item_id, display)
            self.settle()
            self.assertEqual(histogram.lbl_target.text(), "xmld_map")
            self.assertIsNotNone(histogram.histogram)
            self.assertEqual(
                histogram.histogram.total, int(np.isfinite(self.layers[1]).sum())
            )
            histogram.cmb_only.setCurrentIndex(histogram.cmb_only.findData(weights.item_id))
            histogram.spin_threshold.setValue(0.5)
            self.settle()
            keep = np.isfinite(self.layers[1]) & (self.amplitude >= 0.5)
            self.assertEqual(histogram.histogram.total, int(keep.sum()))
            histogram.save_as_profile()
            self.assertTrue(
                any(item.name == "xmld_map_angles" for item in self.window.experiment.items())
            )

    def test_wedge_colors_follow_the_image(self) -> None:
        histogram = self.open_histogram()
        before = histogram._wedge_colors(histogram.histogram)
        self.viewer.hist.setLevels(0.0, 180.0)
        self.settle()
        self.assertFalse(np.array_equal(before, histogram._wedge_colors(histogram.histogram)))
        self.viewer.drawing_layer.add_color_wheel(-180.0, 180.0)
        self.settle()
        wheel = histogram._wedge_colors(histogram.histogram)
        expected = direction_colors(
            (np.arange(len(wheel)) + 0.5) * histogram.histogram.bin_width,
            self.viewer.hist,
            wheel_range=(-180.0, 180.0),
        )
        np.testing.assert_array_equal(wheel, expected)

    def test_layer_series_on_one_scale(self) -> None:
        histogram = self.open_histogram()
        histogram.show_layer_series()
        self.settle()
        series = histogram.series_windows[-1]
        self.assertEqual([name for name, _ in series.entries], ["2 nm", "8 nm"])
        self.assertEqual(len(series.canvases), 2)
        largest = max(float(np.max(h.percent)) for _, h in series.entries)
        self.assertAlmostEqual(series.scale, largest)
        series.close()
        self.settle()
        self.assertEqual(histogram.series_windows, [])

    def test_the_phase_of_complex_values(self) -> None:
        # Layers of one phase each. Guessed from their values, small phases
        # were read as degrees, and only once, when the window was clicked.
        phases = np.radians([22.0, 62.0, 102.0])
        stack = ImageStack(np.exp(1j * phases)[:, None, None] * np.ones((3, 8, 9)), name="psi")
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id, display)
        histogram = self.open_histogram()
        self.assertIs(histogram.target, display)

        def angles(counted) -> list[float]:
            return list(counted.centers[counted.counts > 0])

        display.set_complex_view("phase")
        histogram.refresh()
        self.assertEqual(histogram.unit, "radians")
        self.assertEqual(angles(histogram.histogram), [22.5])
        display.set_phase_degrees(True)
        display.set_frame(1)
        histogram.refresh()
        self.assertEqual(histogram.unit, "degrees")
        self.assertEqual(angles(histogram.histogram), [62.5])
        # One rose per layer stopped with an error on complex values.
        histogram.show_layer_series()
        series = histogram.series_windows[-1]
        self.assertEqual([angles(counted) for _, counted in series.entries], [[22.5], [62.5], [102.5]])

    def test_a_series_of_complex_datasets(self) -> None:
        """It stopped with an error of its own."""
        items = []
        for angle in (32.0, 122.0):
            stack = ImageStack(np.full((1, 30, 40), np.exp(1j * np.radians(angle))), name=f"psi{angle:.0f}")
            items.append(self.window.experiment.get(self.window.add_stack_to_experiment(stack)))
        self.window.display_experiment_item(items[0].item_id)
        display = self.window.stack_display_windows[items[0].item_id]
        self.window._set_active_window(items[0].item_id, display)
        display.set_complex_view("phase")
        histogram = self.open_histogram()
        for degrees in (False, True):
            display.set_phase_degrees(degrees)
            histogram.refresh()
            with patch.object(histogram, "_selected_items", return_value=items):
                histogram.show_dataset_series()
            entries = histogram.series_windows[-1].entries
            self.assertEqual([list(counted.centers[counted.counts > 0]) for _, counted in entries], [[32.5], [122.5]])
        # With a real map in front no part is shown that could be taken.
        histogram.set_target(self.display)
        histogram.refresh()
        with patch.object(histogram, "_selected_items", return_value=items), patch.object(
            QMessageBox, "information"
        ) as told:
            histogram.show_dataset_series()
        self.assertIn("psi32 holds complex values", told.call_args.args[2])
        self.assertEqual(len(histogram.series_windows), 2)

    def test_the_labels_follow_the_appearance(self) -> None:
        self.addCleanup(apply_appearance, "system")
        apply_appearance("light")
        histogram = self.open_histogram()
        histogram.show_layer_series()
        series = histogram.series_windows[-1]
        size = series.size()
        apply_appearance("dark")
        self.settle()
        for canvas in (histogram.canvas, *series.canvases):
            texts = [text.textItem.toHtml() for text in canvas._texts]
            self.assertTrue(any(DARK.plot_fg.lower() in text for text in texts))
            self.assertFalse(any(f"color:{LIGHT.plot_fg}" in text for text in texts))
        self.assertEqual(series.size(), size)

    def test_layer_series_without_an_image_says_so(self) -> None:
        """The window stays open when its image closes: One rose per layer
        then did nothing, without a word."""
        histogram = self.open_histogram()
        histogram.set_target(None)
        with patch.object(QMessageBox, "information") as told:
            histogram.show_layer_series()
        told.assert_called_once()
        self.assertEqual(histogram.series_windows, [])

    def test_a_series_closes_with_its_experiment(self) -> None:
        """New or Open left the roses of the experiment before."""
        histogram = self.open_histogram()
        histogram.show_layer_series()
        series = histogram.series_windows[-1]
        self.assertTrue(series.isVisible())
        histogram.close()
        self.assertTrue(series.isVisible())  # it holds its own angles
        self.window._close_data_windows()
        self.assertTrue(sip.isdeleted(series) or not series.isVisible())

    def test_dataset_series_needs_two_selected(self) -> None:
        histogram = self.open_histogram()
        with patch.object(
            self.window.workspace, "selected_item_ids", return_value=[self.item_id]
        ), patch.object(QMessageBox, "information") as told:
            histogram.show_dataset_series()
        told.assert_called_once()
        self.assertEqual(histogram.series_windows, [])
        with patch.object(
            self.window.workspace,
            "selected_item_ids",
            return_value=[self.item_id, self.amp_id],
        ):
            histogram.show_dataset_series()
        self.settle()
        series = histogram.series_windows[-1]
        self.assertEqual([name for name, _ in series.entries], ["phase", "amplitude"])
        self.assertEqual(series.windowTitle(), "Angles per dataset")
        # A 4D dataset is left out, and the series and the message say so.
        hyper = self.window.add_stack_to_experiment(
            ImageStack(np.ones((2, 2, 30, 40), np.float32), name="hyper")
        )
        with patch.object(
            self.window.workspace,
            "selected_item_ids",
            return_value=[self.item_id, self.amp_id, hyper],
        ):
            histogram.show_dataset_series()
        self.settle()
        series = histogram.series_windows[-1]
        self.assertEqual([name for name, _ in series.entries], ["phase", "amplitude"])
        self.assertIn("4D datasets left out", series.windowTitle())
        with patch.object(
            self.window.workspace, "selected_item_ids", return_value=[self.item_id, hyper]
        ), patch.object(QMessageBox, "information") as told:
            histogram.show_dataset_series()
        self.assertIn("4D datasets are left out", told.call_args.args[2])

    def test_dataset_series_counts_the_layer_each_window_shows(self) -> None:
        # The first layer of each was counted, and nothing said so.
        def add(name: str, angles) -> str:
            stack = ImageStack(np.stack([np.full((30, 40), angle) for angle in angles]), name=name)
            stack.data_array.attrs["units"] = "deg"
            return self.window.add_stack_to_experiment(stack)

        ids = [add("Fe", (12.0, 42.0, 72.0)), add("Co", (102.0, 132.0, 162.0)), add("closed", (22.0, 52.0))]
        for item_id, layer in zip(ids[:2], (1, 2)):
            self.window.display_experiment_item(item_id)
            display = self.window.stack_display_windows[item_id]
            display.set_frame(layer)
        self.window._set_active_window(ids[1], display)
        histogram = self.open_histogram()
        with patch.object(self.window.workspace, "selected_item_ids", return_value=ids):
            histogram.show_dataset_series()
        entries = histogram.series_windows[-1].entries
        self.assertEqual([list(counted.centers[counted.counts > 0]) for _, counted in entries], [[42.5], [162.5], [22.5]])
        # A map of two layers cannot pick the pixels of the third one.
        weight = self.window.add_stack_to_experiment(ImageStack(np.ones((2, 30, 40)), name="weight"))
        with patch.object(self.window.workspace, "selected_item_ids", return_value=ids), patch.object(
            histogram, "_only_where_item", return_value=self.window.experiment.get(weight)
        ), patch.object(QMessageBox, "information") as told:
            histogram.show_dataset_series()
        self.assertEqual(told.call_args.args[2], "weight has only 2 layers, none for layer 2 of Co.")
        # Nor those of the window's image, when layers of the map were removed since.
        self.window._set_active_window(ids[1], display)
        with patch.object(histogram, "_only_where_item", return_value=self.window.experiment.get(weight)):
            histogram.refresh()
        self.assertEqual(histogram.lbl_error.text(), "weight has only 2 layers, none for layer 2 of this image.")

    def test_the_bin_width_shown_is_the_one_used(self) -> None:
        histogram = self.open_histogram()
        self.addCleanup(histogram.cmb_period.setCurrentIndex, histogram.cmb_period.findData(180))
        self.addCleanup(histogram.spin_bin.setValue, 5.0)
        for period, typed, shown in ((180, 7.0, 6.9), (180, 25.0, 25.7), (90, 20.0, 22.5), (360, 28.0, 27.7), (180, 5.0, 5.0)):
            histogram.cmb_period.setCurrentIndex(histogram.cmb_period.findData(period))
            histogram.spin_bin.setValue(typed)
            histogram.spin_bin.editingFinished.emit()
            self.settle()
            self.assertEqual(histogram.spin_bin.value(), shown)
            self.assertAlmostEqual(histogram.histogram.bin_width, shown, delta=0.051)
        # Another symmetry has other widths.
        histogram.spin_bin.setValue(20.0)
        histogram.spin_bin.editingFinished.emit()
        self.assertEqual(histogram.spin_bin.value(), 20.0)
        histogram.cmb_period.setCurrentIndex(histogram.cmb_period.findData(90))
        self.assertEqual(histogram.spin_bin.value(), 22.5)

    def test_dataset_series_reads_each_map_in_its_own_unit(self) -> None:
        # Three maps that all point to 32°: in degrees, in radians, and in
        # radians without units (read in the window's unit: 0.56°).
        def add(name: str, value: float, units: str) -> str:
            stack = ImageStack(np.full((1, 30, 40), value), name=name)
            stack.data_array.attrs["units"] = units
            return self.window.add_stack_to_experiment(stack)

        ids = [
            add("degrees", 32.0, "deg"),
            add("radians", np.radians(32.0), "Rad"),
            add("bare", np.radians(32.0), ""),
        ]
        histogram = self.open_histogram()

        def bins() -> list[float]:
            with patch.object(self.window.workspace, "selected_item_ids", return_value=ids):
                histogram.show_dataset_series()
            entries = histogram.series_windows[-1].entries
            return [float(counted.centers[np.argmax(counted.counts)]) for _, counted in entries]

        self.assertEqual(histogram.unit, "degrees")  # the image in front: deg
        self.assertEqual(bins(), [32.5, 32.5, 2.5])
        # Angles in, changed by hand, is for the maps labelled as the image:
        # 32 rad = 1833.46° = 10 × 180° + 33.46°.
        histogram.cmb_unit.setCurrentIndex(histogram.cmb_unit.findData("radians"))
        self.assertEqual(bins(), [32.5, 32.5, 32.5])
        # Also when they write the unit in another way.
        # 40 rad = 2291.83° = 12 × 180° + 131.83°.
        ids[0] = add("sign", 40.0, "°")
        self.assertEqual(bins(), [132.5, 32.5, 32.5])

    def test_save_as_profile_and_csv(self) -> None:
        histogram = self.open_histogram()
        histogram.save_as_profile()
        saved = [item for item in self.window.experiment.items() if item.profile is not None]
        self.assertEqual(len(saved), 1)
        profile = saved[0].profile
        self.assertEqual(saved[0].name, "phase_angles")
        self.assertEqual(profile.dims, ("angle",))
        self.assertAlmostEqual(float(profile.sum()), 100.0)
        metadata = profile.attrs["pyathina_analysis"]
        self.assertEqual(metadata["analysis_type"], "angle_histogram")
        self.assertEqual(metadata["result"]["pixels_counted"], histogram.histogram.total)
        self.assertEqual(metadata["parameters"]["symmetry_degrees"], 180)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "angles.csv"
            with patch.object(QFileDialog, "getSaveFileName", return_value=(str(path), "")):
                histogram.save_data()
            with open(path, newline="", encoding="utf-8") as handle:
                rows = list(csv.reader(handle))
        self.assertEqual(rows[0], ["angle_deg", "count", "percent"])
        self.assertEqual(len(rows) - 1, histogram.histogram.bins)
        self.assertEqual(sum(int(row[1]) for row in rows[1:]), histogram.histogram.total)

    def test_a_change_made_just_before_is_saved(self) -> None:
        # Redrawn 30 ms after it: Save as profile stored the histogram from
        # before, with the new setting in its record (2026-12-13).
        histogram = self.open_histogram()
        histogram.spin_bin.setValue(30.0)
        histogram.save_as_profile()
        (saved,) = (item for item in self.window.experiment.items() if item.profile is not None)
        self.assertEqual(saved.profile.size, 6)  # 180° in wedges of 30°
        self.assertEqual(
            saved.profile.attrs["pyathina_analysis"]["parameters"]["bin_width_degrees"], 30.0
        )

    def test_options_are_remembered(self) -> None:
        histogram = self.open_histogram()
        histogram.spin_bin.setValue(10.0)
        histogram.cmb_period.setCurrentIndex(histogram.cmb_period.findData(360))
        histogram.cmb_labels.setCurrentIndex(histogram.cmb_labels.findData("crystal"))
        self.settle()
        self.assertEqual(histogram.histogram.bins, 36)
        again = AngleHistogramWindow(
            None,
            item_for=lambda _id: None,
            image_items=list,
            selected_items=list,
            save_profile=lambda *_args: None,
        )
        try:
            self.assertEqual(again.spin_bin.value(), 10.0)
            self.assertEqual(again.cmb_period.currentData(), 360)
            self.assertEqual(again.cmb_labels.currentData(), "crystal")
        finally:
            histogram.spin_bin.setValue(5.0)
            histogram.cmb_period.setCurrentIndex(histogram.cmb_period.findData(180))
            histogram.cmb_labels.setCurrentIndex(histogram.cmb_labels.findData("degrees"))
            dispose(again)

    def test_bad_crystal_direction_is_reported(self) -> None:
        histogram = self.open_histogram()
        histogram.cmb_labels.setCurrentIndex(histogram.cmb_labels.findData("crystal"))
        histogram.edit_first.setText("[1x0]")
        histogram.edit_first.editingFinished.emit()
        self.settle()
        self.assertIn("not a direction", histogram.lbl_error.text())
        self.assertIsNotNone(histogram.histogram)  # still counted, degree labels
        histogram.edit_first.setText("[100]")
        histogram.cmb_labels.setCurrentIndex(histogram.cmb_labels.findData("degrees"))


if __name__ == "__main__":
    unittest.main()
