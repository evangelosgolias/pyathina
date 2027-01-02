"""Series of images: the significance of the wave and the reference region of
Fit XMLD Map, the number of components Spectral PCA suggests, and the maps of
the standard error of the Reference fit."""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import app_settings, use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtCore import QRectF
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QMessageBox
from scipy import stats
from scipy.ndimage import gaussian_filter

from pyathina import stxm_fit as sf
from pyathina.analysis import ANALYSIS_METADATA_KEY
from pyathina.direction_maps import mark_direction_map, mark_size_map
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY
from pyathina.models import ImageStack
from pyathina.operation_dialogs import ImageFilterDialog, XMLDFitDialog
from pyathina.spectral_pca import fit_spectral_pca, pca_outputs, reconstruct_pca
from pyathina.spectral_pca_window import SpectralPCAWindow
from pyathina.stxm import STXM_METADATA_KEY
from pyathina.xmld import (
    DEFAULT_XMLD_FIT_FUNCTION,
    divided_by_light,
    fit_xmld_map,
    light_in_region,
    wave_significance,
)
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose

LIGHT = np.arange(0.0, 166.0, 15.0)
FIVE = ["XMLD offset", "XMLD amplitude", "XMLD angle", "XMLD fit chi-square", "XMLD fit success"]
SIGNIFICANCE = "XMLD significance"
WAVE = DEFAULT_XMLD_FIT_FUNCTION


def series(size: int = 40, *, fall: float = 0.0, counts: float = 5e4, seed: int = 0) -> np.ndarray:
    """Images at LIGHT: 4 % XMLD at 30° in the right half, none in the left,
    under light that falls by ``fall``."""
    rng = np.random.default_rng(seed)
    amplitude = np.where(np.arange(size) >= size // 2, 0.04, 0.0)
    wave = 1.0 + amplitude * np.cos(2.0 * np.deg2rad(LIGHT[:, None, None] - 30.0))
    signal = counts * wave * np.linspace(1.0, 1.0 - fall, LIGHT.size)[:, None, None] * np.ones((1, size, 1))
    return signal + np.sqrt(signal) * rng.normal(size=signal.shape)


def angle_stack(data: np.ndarray, name: str = "Fe_L3", angles=None, **attrs) -> ImageStack:
    rows, columns = data.shape[1:]
    array = xr.DataArray(
        data, dims=("z", "y", "x"),
        coords={"z": LIGHT[: len(data)] if angles is None else angles,
                "y": 0.05 * np.arange(rows), "x": 0.05 * np.arange(columns)},
        attrs={"units": "counts", **attrs},
    )
    for axis, units in (("z", "deg"), ("y", "µm"), ("x", "µm")):
        array.coords[axis].attrs["units"] = units
    return ImageStack.from_xarray(array, name=name)


class SignificanceTests(unittest.TestCase):
    def test_of_noise_it_is_the_share(self) -> None:
        rng = np.random.default_rng(1)
        for degrees in (LIGHT, np.arange(0.0, 91.0, 10.0), np.array([0.0, 30.0, 60.0, 90.0])):
            angles = np.deg2rad(degrees)
            noise = 1.0 + 0.05 * rng.normal(size=(angles.size, 200, 200))
            result = fit_xmld_map(noise, angles)
            found = wave_significance(noise, angles, result, WAVE)
            with self.subTest(angles=degrees.size):
                self.assertAlmostEqual((found >= 95.0).mean(), 0.05, delta=0.005)
                self.assertAlmostEqual((found >= 99.0).mean(), 0.01, delta=0.0025)
                spare = angles.size - 3
                about_mean = np.sum((noise - noise.mean(axis=0)) ** 2, axis=0)
                ratio = 0.5 * (about_mean - result.chi_square) / (result.chi_square / spare)
                np.testing.assert_allclose(found, 100.0 * (1.0 - stats.f.sf(ratio, 2, spare)), rtol=1e-6)

    def test_pixels_that_are_odd(self) -> None:
        angles = np.deg2rad(LIGHT)
        data = series(20)
        data[:9, 0, 0] = np.nan  # three values left
        data[:8, 0, 1] = np.nan  # four
        data[:, 0, 2] = 7.0  # nothing to fit
        data[:, 0, 3] = 100.0 + np.cos(2.0 * (angles - 0.3))  # no noise
        found = wave_significance(data, angles, fit_xmld_map(data, angles), WAVE)
        self.assertTrue(np.isnan(found[0, [0, 2]]).all())
        self.assertTrue(np.isfinite(found[0, [1, 4]]).all())
        self.assertAlmostEqual(found[0, 3], 100.0, places=6)
        self.assertTrue(((found >= 0.0) & (found <= 100.0))[np.isfinite(found)].all())
        self.assertEqual(np.count_nonzero(~np.isfinite(found)), 2)
        # Not where the fit failed.
        result = fit_xmld_map(data, angles)
        result.success[5, 5] = False
        self.assertTrue(np.isnan(wave_significance(data, angles, result, WAVE)[5, 5]))

    def test_no_map(self) -> None:
        angles, data = np.deg2rad(LIGHT), series(8)
        self.assertIsNone(wave_significance(data[:3], angles[:3], fit_xmld_map(data[:3], angles[:3]), WAVE))
        slope = f"{WAVE} + K3*x"
        self.assertIsNone(wave_significance(data, angles, fit_xmld_map(data, angles, fit_function=slope), slope))

    def test_a_wave_that_is_forced(self) -> None:
        """A limit makes the value too low, never too high; the unit of the
        signal and the way the wave is written change nothing."""
        angles, data = np.deg2rad(LIGHT), series(16, seed=3)
        free = wave_significance(data, angles, fit_xmld_map(data, angles), WAVE)
        limit = "K1 >= 5000\nK2 > -pi/2\nK2 <= pi/2"
        forced = wave_significance(data, angles, fit_xmld_map(data, angles, constraints=limit), WAVE)
        self.assertTrue((forced <= free + 1e-9).all())
        self.assertEqual(forced[:, :8].max(), 0.0)  # worse than no wave at all
        for other, formula in ((data / 3.7, WAVE), (data, "K0 - K1*cos(2*(x - K2))")):
            again = wave_significance(other, angles, fit_xmld_map(other, angles, fit_function=formula), formula)
            np.testing.assert_allclose(again, free, atol=1e-6)


class LightInRegionTests(unittest.TestCase):
    def test_the_means(self) -> None:
        data = np.arange(3 * 6 * 8, dtype=np.uint16).reshape(3, 6, 8) + 1
        light = light_in_region(data, (5, 1, 2, 3))
        np.testing.assert_array_equal(light, data[:, 1:4, 5:7].mean(axis=(1, 2)))
        # The same pixels in every layer, or the mean would jump.
        holes = data.astype(float)
        holes[1, 1, 5] = np.nan
        same = data[:, 1:4, 5:7].reshape(3, 6)[:, 1:].mean(axis=1)
        np.testing.assert_array_equal(light_in_region(holes, (5, 1, 2, 3)), same)

    def test_a_layer_without_values(self) -> None:
        """It was refused, as if the region were at fault."""
        data = series(20, fall=0.05)
        light = light_in_region(data, (2, 3, 6, 5))
        data[4] = np.nan
        found = light_in_region(data, (2, 3, 6, 5))
        self.assertTrue(np.isnan(found[4]))
        np.testing.assert_array_equal(np.delete(found, 4), np.delete(light, 4))
        with self.assertRaisesRegex(ValueError, "almost no pixels with a value"):
            light_in_region(np.full_like(data, np.nan), (2, 3, 6, 5))

    def test_what_is_refused(self) -> None:
        data = np.ones((3, 20, 30))
        for region in ((0, 0, 0, 5), (25, 0, 6, 5), (0, 18, 5, 5), (-1, 0, 5, 5)):
            with self.assertRaisesRegex(ValueError, "is not inside the image of 30 × 20 pixels"):
                light_in_region(data, region)
        empty = data.copy()
        empty[1, :10, :10] = np.nan
        with self.assertRaisesRegex(ValueError, "almost no pixels with a value in every layer"):
            light_in_region(empty, (0, 0, 10, 10))
        for value in (0.0, -2.0):
            dark = data.copy()
            dark[1] = value
            with self.assertRaisesRegex(ValueError, "Layer 1 is zero or negative in the reference region"):
                light_in_region(dark, (0, 0, 10, 10))

    def test_falling_light(self) -> None:
        """5 % less light over the series looks like XMLD everywhere; divided
        by the light in an empty region, only the right half has any."""
        angles, data = np.deg2rad(LIGHT), series(60, fall=0.05)

        def wave(values, part) -> complex:
            offset, amplitude, angle = fit_xmld_map(values, angles).coefficients
            return complex((amplitude * np.exp(2j * angle))[:, part].mean() / offset[:, part].mean())

        left, right = slice(0, 30), slice(30, 60)
        self.assertGreater(abs(wave(data, left)), 0.015)
        divided = divided_by_light(data, light_in_region(data, (0, 0, 30, 60)))
        self.assertLess(abs(wave(divided, left)), 0.0005)
        self.assertAlmostEqual(abs(wave(divided, right)), 0.04, delta=0.0005)
        self.assertAlmostEqual(np.rad2deg(np.angle(wave(divided, right))) / 2.0, 30.0, delta=0.5)
        # Inside a domain it takes the XMLD away there and puts it, the other
        # way round, on the rest: the manual warns of it.
        wrong = divided_by_light(data, light_in_region(data, (30, 0, 30, 60)))
        self.assertLess(abs(wave(wrong, right)), 0.0005)
        self.assertAlmostEqual(np.rad2deg(np.angle(wave(wrong, left))) / 2.0, -60.0, delta=1.0)


class XMLDFitWindowTests(MainWindowTestCase):
    CLEAR_SETTINGS = ("xmld", "angle_histogram")

    def setUp(self) -> None:
        super().setUp()
        self.boxes: list[str] = []
        patcher = patch.object(QMessageBox, "warning", side_effect=lambda _parent, _title, text: self.boxes.append(text))
        patcher.start()
        self.addCleanup(patcher.stop)

    def add(self, data, name="Fe_L3", **attrs) -> str:
        return self.window.add_stack_to_experiment(angle_stack(data, name, **attrs))

    def show(self, item_id):
        self.window.display_experiment_item(item_id)
        display = self.window.stack_display_windows[item_id]
        self.window._set_active_window(item_id, display)
        self.app.processEvents()
        return display

    def draw(self, item_id, rect: QRectF, kind: str = "select"):
        display = self.show(item_id)
        display.viewer.start_drawing(kind)
        if kind == "ellipse":
            display.viewer._set_area_selection_from_points(kind, rect.topLeft(), rect.bottomRight())
        else:
            display.viewer.set_rectangle_roi(rect)
        self.app.processEvents()
        return display

    def fit(self, item_id, change=None, *, flip: bool = False) -> dict:
        """Fit XMLD Map as its dialog opens (``change`` touches it first); the
        new maps by their quantity."""
        before = {item.item_id for item in self.window.experiment.items()}

        def run(dialog) -> int:
            dialog.chk_flip_y.setChecked(flip)
            if change is not None:
                change(dialog)
            self.dialog = dialog
            dialog.accept()
            return dialog.result()

        with patch.object(self.window.workspace, "selected_item_ids", return_value=[item_id]), patch(
            "pyathina.app_xmld.XMLDFitDialog.exec", run
        ):
            self.window.fit_selected_xmld_map()
        end = time.monotonic() + 30.0
        while self.window._xmld_fit_thread is not None and time.monotonic() < end:
            self.app.processEvents()
            time.sleep(0.005)
        self.assertIsNone(self.window._xmld_fit_thread)
        new = [item for item in self.window.experiment.items() if item.item_id not in before]
        return {str(item.stack.data_array.attrs.get("quantity")): item for item in new
                if self.record(item).get("operation") == "xmld_map_fit"}

    @staticmethod
    def record(item) -> dict:
        history = item.stack.data_array.attrs.get(IMAGE_OPERATIONS_METADATA_KEY)
        return history[-1] if history else {}

    def said(self) -> str:
        return self.window.statusBar().currentMessage()

    @staticmethod
    def divide(region: str):
        def change(dialog) -> None:
            dialog.chk_reference.setChecked(True)
            dialog.edit_reference.setText(region)

        return change

    # ---------------------------------------------------------- significance
    def test_six_maps_and_five_without_the_tick(self) -> None:
        item_id = self.add(series())
        maps = self.fit(item_id)
        self.assertEqual(list(maps), [*FIVE, SIGNIFICANCE])
        found = maps[SIGNIFICANCE]
        self.assertEqual((found.name, found.kind), ("Fe_L3_xmld_significance", "xmld fit quality"))
        self.assertEqual(found.stack.data_array.attrs["units"], "%")
        self.assertEqual(self.record(found)["output_quantity"], SIGNIFICANCE)
        values = found.stack.data[0]
        self.assertGreater((values[:, 20:] >= 99.0).mean(), 0.99)
        self.assertLess((values[:, :20] >= 99.0).mean(), 0.03)
        # Unticked, which the next fit remembers: the five of before, the same.
        five = self.fit(item_id, lambda dialog: dialog.chk_significance.setChecked(False))
        self.assertEqual(list(five), FIVE)
        for quantity in FIVE:
            np.testing.assert_array_equal(five[quantity].stack.data, maps[quantity].stack.data)
        self.assertNotIn("reference_light", self.record(five["XMLD angle"]))
        self.assertEqual(list(self.fit(item_id)), FIVE)
        self.assertNotIn("significance", self.said())

    def test_why_there_is_none(self) -> None:
        with patch.object(self.window, "notify") as notify:
            three = self.fit(self.add(series(12)[[0, 4, 8]], angles=LIGHT[[0, 4, 8]]))
        self.assertEqual(list(three), FIVE)
        self.assertIn("no significance with 3 angles", notify.call_args.args[0])
        with patch.object(self.window, "notify") as notify:
            other = self.fit(
                self.add(series(4)), lambda dialog: dialog.edit_fit_function.setText("K0 + K1*cos(x - K2)^4")
            )
        self.assertNotIn(SIGNIFICANCE, other)
        self.assertIn("no significance: the function is no wave", notify.call_args.args[0])

    def test_inspect_does_not_need_it(self) -> None:
        item_id = self.add(series())
        maps = self.fit(item_id)
        self.window.experiment.remove(maps[SIGNIFICANCE].item_id)
        self.window._open_saved_xmld_fit(next(iter(self.window._available_xmld_fits().values())))
        [shown] = self.window.xmld_fit_windows
        shown.show_pixel(5, 30)
        self.assertAlmostEqual(shown.pixel_fit()["coefficients"]["K1"], maps["XMLD amplitude"].stack.data[0, 5, 30])

    def test_only_where_in_the_angle_histogram(self) -> None:
        item_id = self.add(series())
        maps = self.fit(item_id)
        self.fit(item_id)  # another fit of the stack: not to be mixed with it
        self.window.add_stack_to_experiment(ImageStack(np.ones((1, 40, 40)), name="mask"))
        display = self.show(maps["XMLD angle"].item_id)
        self.window.show_angle_histogram()
        histogram = self.window.angle_histogram_window
        self.assertIs(histogram.target, display)
        histogram._fill_only_where()
        only, number = histogram.cmb_only, histogram.spin_threshold
        shown = [only.itemText(index) for index in range(only.count())]
        own = [quantity for quantity in [*FIVE, SIGNIFICANCE] if quantity != "XMLD angle"]
        self.assertEqual(shown[: 1 + len(own)], ["All pixels", *own])
        self.assertIn("mask", shown)
        self.assertEqual([name for name in shown if name.startswith("XMLD ")], own)
        for quantity in own:
            self.assertEqual(only.itemData(only.findText(quantity)), maps[quantity].item_id)

        def choose(name: str) -> None:
            only.setCurrentIndex(only.findText(name))

        # The number typed for one map stays with the others, but not with the
        # significance, which starts at 99.
        choose("XMLD amplitude")
        number.setValue(0.0123)
        choose("XMLD offset")
        self.assertEqual(number.value(), 0.0123)
        choose(SIGNIFICANCE)
        self.assertEqual(number.value(), 99.0)
        histogram.refresh()
        self.assertEqual(histogram.histogram.total, np.count_nonzero(maps[SIGNIFICANCE].stack.data[0] >= 99.0))
        number.setValue(95.0)
        histogram._fill_only_where()  # as the list opens
        self.assertEqual((only.currentText(), number.value()), (SIGNIFICANCE, 95.0))
        choose("XMLD amplitude")
        self.assertEqual(number.value(), 0.0123)
        # The room of the names, but a long number is not cut.
        self.assertLess(number.minimumWidth(), number.sizeHint().width())
        number.setDecimals(12)
        number.setValue(0.000005)
        histogram._update_option_visibility()
        self.assertGreater(number.minimumWidth(), number.fontMetrics().horizontalAdvance(number.text()))

    def test_the_significance_is_that_of_the_map_counted(self) -> None:
        """Two series of one size, the XMLD of the one where the other has
        none: with the significance of the first the second showed noise."""
        cold, warm = series(seed=1), series(seed=2)[:, :, ::-1]
        first, second = self.fit(self.add(cold, "Fe_100K")), self.fit(self.add(warm, "Fe_300K"))
        self.show(first["XMLD angle"].item_id)
        self.window.show_angle_histogram()
        histogram = self.window.angle_histogram_window
        histogram._fill_only_where()
        only, number = histogram.cmb_only, histogram.spin_threshold

        def expected(maps, limit: float) -> int:
            return np.count_nonzero(maps[SIGNIFICANCE].stack.data[0] >= limit)

        only.setCurrentIndex(only.findText(SIGNIFICANCE))
        number.setValue(99.5)
        # A look at the map itself, which cannot pick its own pixels, and back.
        self.show(first[SIGNIFICANCE].item_id)
        self.assertEqual(only.currentText(), "All pixels")
        self.show(first["XMLD angle"].item_id)
        histogram.refresh()
        self.assertEqual((only.currentText(), number.value()), (SIGNIFICANCE, 99.5))
        self.assertEqual(histogram.histogram.total, expected(first, 99.5))
        # The other fit, on the way an image that is no map of a fit.
        self.show(self.window.add_stack_to_experiment(angle_stack(cold, "again")))
        self.show(second["XMLD angle"].item_id)
        histogram.refresh()
        self.assertEqual((only.currentText(), only.currentData()), (SIGNIFICANCE, second[SIGNIFICANCE].item_id))
        self.assertEqual((number.value(), histogram.histogram.total), (99.5, expected(second, 99.5)))
        peak = histogram.histogram.centers[np.argmax(histogram.histogram.counts)]
        self.assertAlmostEqual(peak, 30.0, delta=5.0)
        # One rose per dataset: each by its own.
        angles = [maps["XMLD angle"].item_id for maps in (first, second)]
        with patch.object(self.window.workspace, "selected_item_ids", return_value=angles):
            histogram.show_dataset_series()
        self.assertEqual(
            [one.total for _name, one in histogram.series_windows[-1].entries],
            [expected(first, 99.5), expected(second, 99.5)],
        )
        # Chosen by the name of its dataset it is that one, as any other map.
        other = first[SIGNIFICANCE]
        only.setCurrentIndex(only.findText(other.name))
        for shown in (first, second):
            self.show(shown["XMLD angle"].item_id)
            histogram.refresh()
            self.assertEqual(only.currentData(), other.item_id)
        both = np.isfinite(second["XMLD angle"].stack.data[0]) & (other.stack.data[0] >= number.value())
        self.assertEqual(histogram.histogram.total, np.count_nonzero(both))
        # A map of a fit without one (of athina until 1.63) is not counted by
        # the significance of another.
        only.setCurrentIndex(only.findText(SIGNIFICANCE))
        self.window.experiment.remove(other.item_id)
        with patch.object(self.window.workspace, "selected_item_ids", return_value=angles), patch.object(
            QMessageBox, "information"
        ) as box:
            histogram.show_dataset_series()
        self.assertEqual(len(histogram.series_windows), 1)
        self.assertIn("Fe_100K_xmld_angle has no map of its significance", box.call_args.args[2])
        # Nor is the map shown counted by it: none is chosen, and it says so.
        self.show(angles[0])
        histogram.refresh()
        self.assertEqual((only.currentIndex(), only.currentText()), (-1, ""))
        self.assertIsNone(histogram.histogram)
        self.assertIn("Fe_100K_xmld_angle has no map of its significance", histogram.lbl_error.text())
        only.setCurrentIndex(only.findText("Fe_300K_xmld_significance"))  # by hand it may be
        histogram.refresh()
        self.assertEqual(histogram.histogram.total, expected(second, number.value()))
        # "All pixels" stays when it is chosen, and the window opens with it.
        self.show(angles[1])
        only.setCurrentIndex(0)
        self.show(second["XMLD amplitude"].item_id)
        self.show(angles[1])
        self.assertEqual(only.currentText(), "All pixels")
        only.setCurrentIndex(only.findText(SIGNIFICANCE))
        histogram.close()
        self.window.show_angle_histogram()
        self.assertEqual((histogram.target.item_id, only.currentText()), (angles[1], "All pixels"))

    def test_arrows_are_weighted_by_their_own_fit_only(self) -> None:
        """The amplitude map of another fit was taken for its name when the
        own was gone: every arrow turned towards the other fit's domains."""
        def maps(name, weights):
            size = np.tile(weights, 8)[None, None, :] * np.ones((1, 16, 1))
            angles = np.tile([10.0, 70.0], 8)
            return self.fit(self.add(10.0 + size * np.cos(2.0 * np.deg2rad(LIGHT[:, None, None] - angles)), name))

        first, second = maps("Fe", [4.0, 1.0]), maps("Co", [1.0, 4.0])
        angle, own, other = first["XMLD angle"], first["XMLD amplitude"], second["XMLD amplitude"]
        display = self.show(angle.item_id)

        name = own.name
        self.window.rename_experiment_item(own.item_id, "strength")
        self.window.rename_experiment_item(other.item_id, name)
        choices = self.window._arrow_map_choices(display)
        settings = self.window._default_arrow_map_settings(angle, display, *choices)
        self.assertEqual(settings.weight_item_id, own.item_id)
        self.window.experiment.remove(own.item_id)
        self.window.open_arrow_map_dialog()
        dialog = self.window._arrow_map_dialog_for(display)
        dialog.spin_block.setValue(4)
        settings = dialog.settings()
        self.assertFalse(settings.weight_item_id)
        self.assertAlmostEqual(float(self.window._arrow_map_field(display, settings).angle[0, 0]), 40.0, places=3)
        self.assertIn("No amplitude map of this fit was found: every pixel counts the same.", dialog.status_lines)

    def test_particle_numbers_are_no_sizes(self) -> None:
        """The labels of Save keep the history of the size map they come from,
        and weighted the arrows once that map was gone."""
        def add(name, values, mark) -> ImageStack:
            stack = ImageStack(values[None], name=name)
            mark(stack.data_array.attrs, zero=0.0, map_id="one")
            return self.window.experiment.get(self.window.add_stack_to_experiment(stack))

        sizes, degrees = np.ones((16, 16)), np.zeros((16, 16))
        sizes[2:14, 2:8], degrees[:, 8:] = 4.0, 90.0
        angle, size = add("Fe", degrees, mark_direction_map), add("Fe_size", sizes, mark_size_map)
        angle.stack.data_array.attrs["units"] = "deg"
        self.show(size.item_id)
        self.window.open_particle_analysis()
        particles = self.window.particle_analysis_windows[-1]
        particles.chk_watershed.setChecked(False)
        particles.update_analysis()
        particles.save_particle_map()
        particles.close()
        display = self.show(angle.item_id)

        def weight() -> str | None:
            choices = self.window._arrow_map_choices(display)
            return self.window._default_arrow_map_settings(angle, display, *choices).weight_item_id

        self.assertEqual(weight(), size.item_id)
        self.window.experiment.remove(size.item_id)
        self.assertFalse(weight())

    def python(self, *lines: str) -> None:
        """Lines typed in the console."""
        console = self.window._console_window()
        console.set_mode("python")
        for line in lines:
            with console.around_line():
                console.console.push(line)
        self.app.processEvents()

    def unsharp(self, item) -> None:
        """Filter image on ``item`` in place: its values of before are its backup."""
        self.show(item.item_id)
        with patch(f"{ImageFilterDialog.__module__}.ImageFilterDialog.filter_method", return_value="unsharp"), patch(
            "pyathina.app_image_operations.run_dialog", return_value=True
        ):
            self.window.filter_active_image()
        self.assertIsNotNone(self.window.experiment.backup_for(item.item_id))

    def view(self, item):
        """Save current view of a part of ``item``, as a new dataset."""
        self.show(item.item_id)
        return self.window._partition_region(
            item.item_id, QRectF(0.2, 0.2, 1.5, 1.2), even=False, suffix="_view", operation="save_current_view"
        )

    def test_the_maps_of_a_fit_stay_together(self) -> None:
        """After a filter the backup weighted the arrows and picked the pixels;
        after Save current view, a cut or a factor in the console none did,
        and the rose counted every pixel."""
        def filtered(maps) -> list:
            for quantity in ("XMLD amplitude", SIGNIFICANCE):
                self.unsharp(maps[quantity])
            return maps

        def viewed(maps) -> dict:
            return {quantity: self.view(item) for quantity, item in maps.items()}

        def typed(line):
            def run(maps) -> dict:
                self.window.experiment.set_current_folder(maps["XMLD angle"].parent_id)
                for quantity, item in maps.items():
                    if "*" not in line or quantity != "XMLD angle":
                        self.python(line.format(item.name))
                return maps
            return run

        def both(maps) -> dict:
            return viewed(filtered(maps))

        for name, change in (
            ("filter", filtered), ("view", viewed), ("filter, view", both), ("cut", typed("{0} = {0}[:, 4:24, 4:30]")),
            ("factor", typed("{0} = {0} * 1.0001")), ("reversed", typed("{0} = {0}[:, ::-1]")),
        ):
            with self.subTest(change=name):
                maps = self.fit(self.add(series()))
                maps = {quantity: maps[quantity] for quantity in ("XMLD angle", "XMLD amplitude", SIGNIFICANCE)}
                self.show(maps["XMLD angle"].item_id)
                self.window.show_angle_histogram()
                histogram = self.window.angle_histogram_window
                histogram._fill_only_where()
                histogram.cmb_only.setCurrentIndex(histogram.cmb_only.findData(maps[SIGNIFICANCE].item_id))
                maps = change(maps)
                angle, significance = maps["XMLD angle"], maps[SIGNIFICANCE]
                display = self.show(angle.item_id)
                settings = self.window._default_arrow_map_settings(angle, display, *self.window._arrow_map_choices(display))
                self.assertEqual(settings.weight_item_id, maps["XMLD amplitude"].item_id)
                histogram.refresh()
                self.assertEqual(histogram.cmb_only.currentData(), significance.item_id)
                self.assertEqual(
                    histogram.histogram.total,
                    np.count_nonzero(np.isfinite(angle.stack.data[0]) & (significance.stack.data[0] >= 99.0)),
                )
                self.assertFalse(histogram.lbl_error.text())
                histogram.close()

    def test_why_no_map_of_a_fit_is_chosen(self) -> None:
        """It said that there is none, or counted every pixel without a word."""
        maps = self.fit(self.add(series()))
        angle, amplitude, significance = (maps[name] for name in ("XMLD angle", "XMLD amplitude", SIGNIFICANCE))
        self.show(angle.item_id)
        self.window.show_angle_histogram()
        histogram = self.window.angle_histogram_window
        histogram._fill_only_where()
        histogram.cmb_only.setCurrentIndex(histogram.cmb_only.findData(significance.item_id))

        def said() -> tuple[str, str]:
            histogram.set_target(self.show(angle.item_id))
            histogram.refresh()
            self.assertIsNone(histogram.histogram)
            self.assertEqual(histogram.cmb_only.currentIndex(), -1)
            weight, note = self.window._own_weight(angle)
            self.assertEqual(weight, "")
            return note, histogram.lbl_error.text()

        whole = angle.stack
        cut = self.view(angle).stack
        self.window.experiment.update_stack(angle.item_id, cut, update_name=False, whole=True)
        weight, only = said()
        self.assertIn("The amplitude map of this fit has more or fewer pixels", weight)
        self.assertIn(f"The significance of {angle.name} has more or fewer pixels", only)
        self.window.experiment.update_stack(angle.item_id, whole, update_name=False, whole=True)
        # Two others that were changed, and none as it was calculated.
        for quantity, item in (("XMLD amplitude", amplitude), (SIGNIFICANCE, significance)):
            self.window.experiment.set_current_folder(item.parent_id)
            for name, factor in (("first", 2), ("second", 3)):
                twin = self.window.experiment.add_stack(item.stack.copy(deep=True), name=f"{name}_{factor}", parent_id=item.parent_id)
                self.python(f"{twin.name} *= {factor}")
            self.window.experiment.remove(item.item_id)
        weight, only = said()
        self.assertIn("There is more than one amplitude map of this fit", weight)
        self.assertIn(f"{angle.name} has more than one map of its significance", only)

    def test_another_map_for_only_where_that_does_not_fit_is_said(self) -> None:
        mask = self.window.add_stack_to_experiment(ImageStack(np.ones((1, 40, 40)), name="mask"))
        first = self.window.add_stack_to_experiment(ImageStack(np.ones((1, 40, 40)), name="first"))
        small = self.window.add_stack_to_experiment(ImageStack(np.ones((1, 8, 8)), name="small"))
        self.show(first)
        self.window.show_angle_histogram()
        histogram = self.window.angle_histogram_window
        histogram._fill_only_where()
        histogram.cmb_only.setCurrentIndex(histogram.cmb_only.findData(mask))
        for item_id, total, said in (
            (first, 1600, ""), (small, 64, "mask has other pixels or layers than this image: all pixels count."),
            (mask, 1600, "mask does not pick its own pixels: all count."), (first, 1600, ""),
        ):
            self.show(item_id)
            histogram.refresh()
            self.assertEqual((histogram.histogram.total, histogram.lbl_error.text()), (total, said))
        self.window.experiment.remove(mask)
        histogram._fill_only_where()
        histogram.refresh()
        self.assertIn("no longer in the experiment: all pixels count", histogram.lbl_error.text())

    def test_the_maps_keep_the_unit_of_the_measured_values(self) -> None:
        """The offset and the amplitude had none, but the saved fit of one of
        their pixels had."""
        wave = "K0 + K1*cos(2*(x - K2))"
        for function, region, offset in (
            (wave, None, "counts"), ("K0 - K1*sin(2*(x - K2))", None, "counts"), (wave, "0, 0, 15, 40", ""),
            ("K0*(1 + K1*cos(2*(x - K2)))", None, ""),  # its K1 is a part of K0
        ):
            with self.subTest(function=function, region=region):
                def change(dialog) -> None:
                    dialog.edit_fit_function.setText(function)
                    if region:
                        self.divide(region)(dialog)

                maps = self.fit(self.add(series()[:, :12, 14:26] if not region else series()), change)
                for quantity, unit in (("XMLD offset", offset), ("XMLD amplitude", offset)):
                    self.assertEqual(maps[quantity].stack.data_array.attrs["units"], unit, quantity)
                    self.assertEqual(self.record(maps[quantity])["output_units"], unit)

    def test_the_map_for_only_where_must_lie_as_the_image(self) -> None:
        """The angle map alone turned by 180°, of the same size: the
        significance picked the pixels of the old places, without a word."""
        maps = self.fit(self.add(series()))
        angle, significance = maps["XMLD angle"], maps[SIGNIFICANCE]
        display = self.show(angle.item_id)
        self.window.show_angle_histogram()
        histogram = self.window.angle_histogram_window

        def said() -> str:
            histogram.set_target(self.window.stack_display_windows[angle.item_id])
            histogram.refresh()
            return histogram.lbl_error.text()

        histogram._fill_only_where()
        histogram.cmb_only.setCurrentIndex(histogram.cmb_only.findText(SIGNIFICANCE))
        self.assertIs(histogram.target, display)
        self.assertEqual(said(), "")
        total = histogram.histogram.total

        def turn(item) -> None:
            self.show(item.item_id)
            with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
                self.window._overwrite_with_rotation(item.item_id, 180.0, False)

        turn(angle)
        self.show(angle.item_id)
        self.assertEqual(histogram.cmb_only.currentData(), significance.item_id)
        self.assertIn(f"⚠ {significance.name} lies turned against this image", said())
        # Of a series: each dataset that lies otherwise than the map.
        others = [angle.item_id, maps["XMLD amplitude"].item_id]
        with patch.object(self.window.workspace, "selected_item_ids", return_value=others), patch.object(
            QMessageBox, "information"
        ) as box:
            histogram.show_dataset_series()
        [call] = box.call_args_list
        self.assertIn(f"lies turned against {angle.name}", call.args[2])
        self.assertNotIn(maps["XMLD amplitude"].name, call.args[2])
        self.assertEqual(len(histogram.series_windows), 1)
        # Both turned alike.
        turn(significance)
        self.show(angle.item_id)
        histogram._fill_only_where()  # the map itself, shown to be turned, cannot be its own
        histogram.cmb_only.setCurrentIndex(histogram.cmb_only.findData(significance.item_id))
        self.assertEqual((said(), histogram.histogram.total), ("", total))

    def test_a_copy_of_a_map_has_its_name(self) -> None:
        maps = self.fit(self.add(series()))
        twin = self.window.experiment.add_stack(maps["XMLD amplitude"].stack.copy(deep=True), name="amplitude copy")
        self.show(maps["XMLD angle"].item_id)
        self.window.show_angle_histogram()
        histogram = self.window.angle_histogram_window
        histogram._fill_only_where()
        self.assertEqual(
            histogram.cmb_only.itemText(histogram.cmb_only.findData(twin.item_id)), "amplitude copy"
        )
        self.assertEqual(
            histogram.cmb_only.itemText(histogram.cmb_only.findData(maps["XMLD amplitude"].item_id)),
            "Fe_L3_xmld_amplitude",
        )

    # ------------------------------------------------------ reference region
    def test_divided_by_the_light_in_a_region(self) -> None:
        data = series(fall=0.05)
        item_id = self.add(data)
        maps = self.fit(item_id, self.divide("0, 5, 15, 30"))
        light = light_in_region(data, (0, 5, 15, 30))
        alone = fit_xmld_map(divided_by_light(data, light), np.deg2rad(LIGHT))
        np.testing.assert_array_equal(maps["XMLD amplitude"].stack.data[0], alone.coefficients[1])
        self.assertAlmostEqual(np.median(maps["XMLD amplitude"].stack.data[0, :, 20:]), 0.04, delta=0.002)
        self.assertAlmostEqual(np.median(maps["XMLD offset"].stack.data[0]), 1.0, delta=0.01)
        np.testing.assert_array_equal(
            maps[SIGNIFICANCE].stack.data[0],
            wave_significance(divided_by_light(data, light), np.deg2rad(LIGHT), alone, WAVE),
        )
        record = self.record(maps["XMLD angle"])
        self.assertEqual(record["reference_region_pixel"], [0, 5, 15, 30])
        np.testing.assert_array_equal(record["reference_light"], light)
        self.assertIn("the light in the reference region changed by 5", self.said())
        self.assertIn(" %, divided out", self.said())
        np.testing.assert_array_equal(self.window.experiment.get(item_id).stack.data, data)
        # Not kept for the next fit, and then nothing is divided.
        plain = self.fit(item_id)
        self.assertFalse(self.dialog.chk_reference.isChecked())
        np.testing.assert_array_equal(
            plain["XMLD amplitude"].stack.data[0], fit_xmld_map(data, np.deg2rad(LIGHT)).coefficients[1]
        )

    def test_a_flipped_stack_is_kept_undivided(self) -> None:
        data = series(fall=0.05)
        data[3, 2, 2] = np.nan
        item_id = self.add(data)
        maps = self.fit(item_id, self.divide("0, 0, 15, 30"), flip=True)
        lab = next(item for item in self.window.experiment.items() if item.name == "Fe_L3_lab")
        np.testing.assert_array_equal(lab.stack.data, data[:, ::-1])
        light = light_in_region(data, (0, 0, 15, 30))
        alone = fit_xmld_map(divided_by_light(data, light), np.deg2rad(LIGHT))
        np.testing.assert_allclose(maps["XMLD angle"].stack.data[0, ::-1], np.rad2deg(alone.coefficients[2]))
        # Without the region the same stack is used again.
        self.fit(item_id, flip=True)
        self.assertEqual(len([item for item in self.window.experiment.items() if "_lab" in item.name
                              and "xmld" not in item.name]), 1)
        # Inspect: cursor A on the stack's own window, its points as fitted.
        self.show(lab.item_id)
        self.window._open_saved_xmld_fit(self.window._available_xmld_fits()[self.record(maps["XMLD angle"])["fit_id"]])
        [shown] = self.window.xmld_fit_windows
        self.assertEqual(shown.display.item_id, lab.item_id)
        shown.show_pixel(10, 30)
        fitted = shown.pixel_fit()
        np.testing.assert_array_equal(fitted["signal"], data[:, 29, 30] / light)
        self.assertAlmostEqual(fitted["coefficients"]["K1"], maps["XMLD amplitude"].stack.data[0, 10, 30])
        self.assertAlmostEqual(fitted["chi_square"], maps["XMLD fit chi-square"].stack.data[0, 10, 30])
        np.testing.assert_array_equal(lab.stack.data, data[:, ::-1])  # the dataset itself is not touched
        self.assertEqual(lab.stack.data_array.attrs["units"], "counts")
        # Saved, the points are shares of the light too, and say of which.
        before = {item.item_id for item in self.window.experiment.items()}
        self.window.save_xmld_pixel_fit(shown)
        [points, curve] = [item for item in self.window.experiment.items() if item.item_id not in before]
        np.testing.assert_array_equal(points.profile.values, data[:, 29, 30] / light)
        for saved in (points, curve):
            self.assertEqual(saved.profile.attrs["units"], "")
            kept = saved.profile.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
            self.assertEqual(kept["reference_region_pixel"], [0, 0, 15, 30])
            np.testing.assert_array_equal(kept["reference_light"], light)

    def test_inspect_after_opening_the_experiment_again(self) -> None:
        data = series(16, fall=0.05)
        data[4] = np.nan  # an image that is missing
        maps = self.fit(self.add(data), self.divide("0, 0, 8, 16"))
        self.assertIn("the light in the reference region changed by 5", self.said())
        expected = maps["XMLD amplitude"].stack.data[0, 3, 12]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "series.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.window.open_experiment_file(path, confirm_unsaved=False)
            QTest.qWait(50)
            self.window._open_saved_xmld_fit(next(iter(self.window._available_xmld_fits().values())))
            [shown] = self.window.xmld_fit_windows
            shown.show_pixel(3, 12)
            np.testing.assert_allclose(
                shown.pixel_fit()["signal"], data[:, 3, 12] / light_in_region(data, (0, 0, 8, 16)), rtol=1e-14
            )
            self.assertAlmostEqual(shown.pixel_fit()["coefficients"]["K1"], expected)

    def test_a_magnetic_region_is_hinted_at(self) -> None:
        self.fit(self.add(series()), self.divide("20, 0, 20, 40"))
        self.assertIn("or from a magnetic signal in the reference region", self.said())
        self.assertNotIn("light that changed between the images", self.said())
        # First: the end of the line is cut in a window of normal width.
        self.assertTrue(self.said().startswith("XMLD fit of Fe_L3: all pixels share a wave of 0.0"), self.said())
        self.assertIn("the light in the reference region changed by", self.said())

    def test_what_the_dialog_refuses(self) -> None:
        """Before it closes: what was typed is still there."""
        data = series(20)
        data[2, :5, :5] = -1.0
        dialog = XMLDFitDialog(angle_stack(data), self.window)
        self.addCleanup(dispose, dialog)
        dialog.show()
        dialog.chk_reference.setChecked(True)
        for text, reason in (
            ("", "The reference region is four whole numbers: x, y, width, height in pixels."),
            ("1, 2", "The reference region is four whole numbers"),
            ("1.5, 2, 3, 4", "The reference region is four whole numbers"),
            ("15, 0, 20, 5", "The reference region 15, 0, 20, 5 is not inside the image of 20 × 20 pixels."),
            ("0, 0, 5, 5", "Layer 2 is zero or negative in the reference region"),
        ):
            dialog.edit_reference.setText(text)
            dialog.accept()
            with self.subTest(text=text):
                self.assertTrue(dialog.isVisible())
                self.assertIn(reason, self.boxes.pop())
        dialog.edit_reference.setText("10 10 5 5")
        dialog.accept()
        self.assertFalse(dialog.isVisible())
        self.assertEqual(dialog.settings()["reference_region_pixel"], [10, 10, 5, 5])
        self.assertEqual(self.boxes, [])

    def test_a_rectangle_drawn_on_the_image_is_offered(self) -> None:
        item_id = self.add(series())
        item = self.window.experiment.get(item_id)
        self.assertIsNone(self.window._drawn_region_of(item))  # its image is not open
        display = self.draw(item_id, QRectF(0.10, 0.20, 0.50, 0.25))
        region = self.window._drawn_region_of(item)
        x, y, width, height = region
        mask = np.zeros((40, 40), bool)
        mask[y : y + height, x : x + width] = True
        np.testing.assert_array_equal(display.viewer.selection_mask(), mask)
        self.fit(item_id)
        self.assertEqual(self.dialog.edit_reference.text(), f"{x}, {y}, {width}, {height}")
        self.assertFalse(self.dialog.chk_reference.isChecked())
        self.assertFalse(self.dialog.edit_reference.isEnabled())
        # Partly outside: the part on the image.
        self.draw(item_id, QRectF(1.80, -0.50, 5.0, 1.0))
        x, y, width, height = self.window._drawn_region_of(item)
        self.assertEqual((y, x + width), (0, 40))
        light_in_region(item.stack.data, (x, y, width, height))
        # An ellipse is no rectangle.
        self.draw(item_id, QRectF(0.2, 0.2, 0.5, 0.5), "ellipse")
        self.assertIsNone(self.window._drawn_region_of(item))

    def test_the_chunk_shown_of_4d_data(self) -> None:
        chunks = np.stack([series(16, fall=0.05, seed=1), series(16, fall=0.1, seed=2)])
        item_id = self.window.add_stack_to_experiment(ImageStack.from_xarray(xr.DataArray(
            chunks, dims=("t", "z", "y", "x"), coords={"z": LIGHT}), name="Co_L3"))
        item = self.window.experiment.get(item_id)
        self.assertTrue(item.is_4d)
        item.chunk_index = 1
        maps = self.fit(item_id, self.divide("0, 0, 8, 16"))
        record = self.record(maps["XMLD angle"])
        self.assertEqual(record["chunks"], [1])
        light = light_in_region(chunks[1], (0, 0, 8, 16))
        np.testing.assert_allclose(record["reference_light"], light)
        item.chunk_index = 0
        self.window._open_saved_xmld_fit(next(iter(self.window._available_xmld_fits().values())))
        [shown] = self.window.xmld_fit_windows
        shown.show_pixel(3, 12)
        np.testing.assert_allclose(shown.pixel_fit()["signal"], chunks[1][:, 3, 12] / light)

    def test_the_dialog_at_its_smallest(self) -> None:
        dialog = XMLDFitDialog(angle_stack(series(), FoVRot=-13.0), self.window, region=(5, 5, 31, 23))
        self.addCleanup(dispose, dialog)
        dialog.show()
        self.assertTrue(dialog.chk_significance.isChecked())
        self.assertEqual(dialog.height(), dialog.minimumSizeHint().height())
        dialog.resize(dialog.minimumSizeHint())
        self.app.processEvents()
        for label in (dialog.label_lab, dialog.label_fit_angles):  # one line, shortened: never cut off
            self.assertGreaterEqual(label.height(), label.fontMetrics().height())
            self.assertEqual(label.toolTip(), label.text())
        dialog.chk_angle_list.setChecked(True)
        for typed in ("0, 10, 20", ", ".join(str(4 * index) for index in range(12))):  # too few; uneven
            dialog.edit_angle_list.setText(typed)
            self.assertIn(dialog.label_fit_angles.text(), dialog.label_fit_angles.toolTip())
        for box in (dialog.chk_reference, dialog.chk_significance):
            self.assertGreaterEqual(box.width(), box.sizeHint().width())
        self.assertGreater(
            dialog.edit_reference.width(), dialog.fontMetrics().horizontalAdvance(dialog.edit_reference.text())
        )


class SuggestedComponentsTests(MainWindowTestCase):
    @staticmethod
    def domains(layers: int, contrast: float = 0.03, grain: float = 10.0) -> tuple[ImageStack, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(4)
        pattern = np.where(gaussian_filter(rng.normal(size=(200, 200)), grain) > 0.0, 1.0, -1.0)
        sign = np.where(np.arange(layers) < layers // 2, 1.0, -1.0)
        light = 500.0 * np.linspace(1.0, 0.8, layers)[:, None, None]
        signal = light * (1.0 + contrast * sign[:, None, None] * pattern)
        return ImageStack(signal + np.sqrt(3.2 * signal) * rng.normal(size=signal.shape), name="Co"), pattern, sign

    def test_noise_alone(self) -> None:
        for layers in (3, 6, 20):
            result = fit_spectral_pca(self.domains(layers, 0.0)[0])
            self.assertEqual((result.suggested_components, result.suggested_by_scree), (1, 1), layers)

    def test_domains_of_a_few_per_cent(self) -> None:
        for layers in (3, 6, 10):
            source, pattern, sign = self.domains(layers)
            result = fit_spectral_pca(source)
            with self.subTest(layers=layers):
                self.assertEqual((result.suggested_components, result.suggested_by_scree), (2, 1))
                kept = reconstruct_pca(result, result.suggested_components)[0]
                found = np.tensordot(sign, kept, 1) / kept.sum(axis=0)
                self.assertAlmostEqual(((found - found.mean()) * pattern).mean(), 0.03, delta=0.003)

    def test_never_below_the_scree(self) -> None:
        """Domains of a pixel show no structure five pixels apart."""
        result = fit_spectral_pca(self.domains(20, 0.1, 0.6)[0])
        self.assertEqual(result.structured, [])
        self.assertGreater(result.suggested_by_scree, 1)
        self.assertEqual(result.suggested_components, result.suggested_by_scree)

    def test_the_result_keeps_both(self) -> None:
        result = fit_spectral_pca(self.domains(6)[0])
        kept = pca_outputs(result, 1, source_metadata={})["Eigenvalues"].attrs[ANALYSIS_METADATA_KEY]
        self.assertEqual((kept["result"]["suggested_components"], kept["result"]["suggested_by_scree"]), (2, 1))
        self.assertEqual(kept["parameters"]["retained_components"], 1)

    def test_the_words_of_the_window(self) -> None:
        window = SpectralPCAWindow("source", self.domains(6)[0])
        self.addCleanup(dispose, window)
        window.calculate_pca()
        end = time.monotonic() + 20.0
        while window.is_running and time.monotonic() < end:
            QTest.qWait(10)
        self.assertEqual(window.retained.value(), 2)
        both = "(up to the last eigenimage with structure; before the elbow of the scree: 1); inspect before accepting."
        self.assertTrue(window.status.text().endswith(f"Suggested components: 2 {both}"), window.status.text())
        window.retained.setValue(1)
        self.assertIn("PC2 shows structure in the eigenimage and is left out with 1", window.status.text())
        self.assertIn("Suggested components: 2", window.status.text())
        window.show()
        window.resize(window.minimumSizeHint())
        self.app.processEvents()
        self.assertGreaterEqual(window.i0_label.height(), window.i0_label.fontMetrics().height())  # not cut off
        self.assertIn("two-column coordinate/intensity text file", window.i0_label.toolTip())
        for structured, scree, words in (
            ([2], 2, "2 (up to the last eigenimage with structure);"),
            ([], 1, "1 (before the elbow of the scree);"),
            ([2], 4, "4 (before the elbow of the scree);"),
        ):
            window.result.structured = structured
            with patch("pyathina.spectral_pca.suggest_components", return_value=scree):
                window._retained_changed()
            self.assertIn(f"Suggested components: {words}", window.status.text())


ENERGY = np.linspace(700.0, 722.0, 40)


def spectrum(edge: float, white: float, height: float, energy=ENERGY) -> np.ndarray:
    return height / (1.0 + np.exp(-(energy - edge) / 0.6)) + white * np.exp(-(((energy - edge - 1.0) / 0.8) ** 2)) + 0.2 * height


def references(energy=ENERGY, names=("FeO", "CoO")) -> list[sf.Reference]:
    return [
        sf.Reference(names[0], energy, spectrum(706.0, 0.03, 0.01, energy), kind="od1"),
        sf.Reference(names[1], energy, spectrum(712.0, 0.02, 0.008, energy), kind="od1"),
    ]


def counted(amounts, light: float = 300.0, energy=ENERGY, size=(60, 60), seed: int = 5) -> np.ndarray:
    """The OD of ``light`` counted photons behind ``amounts`` (nm)."""
    rng = np.random.default_rng(seed)
    od = sum(amount * reference.at(energy) for amount, reference in zip(amounts, references(energy)))
    return -np.log(np.maximum(rng.poisson(light * np.exp(-od)[:, None, None] * np.ones((1, *size))), 1) / light)


class ReferenceErrorTests(unittest.TestCase):
    def shown_by_real(self, od, energy=ENERGY, **options) -> np.ndarray:
        """The error shown over the scatter of the amounts, for each."""
        fit = sf.fit_references(od, energy, references(energy), errors=True, **options)
        return fit.errors.mean(axis=(1, 2)) / fit.maps.std(axis=(1, 2))

    def test_the_errors_are_the_scatter(self) -> None:
        for name, amounts, options in (
            ("free", (40.0, 20.0), {"nonnegative": False}),
            ("not negative", (40.0, 20.0), {}),
            ("few counts", (40.0, 20.0), {"nonnegative": False, "light": 30.0}),
            ("thick", (80.0, 20.0), {"nonnegative": False}),
            ("offset", (40.0, 20.0), {"nonnegative": False, "offset": True}),
        ):
            light = options.pop("light", 300.0)
            with self.subTest(name):
                np.testing.assert_allclose(self.shown_by_real(counted(amounts, light), **options), 1.0, atol=0.12)
        # Of a material that is not there the amounts are cut at 0 and scatter
        # less: the error is that of the fit without the limit.
        self.assertGreater(self.shown_by_real(counted((40.0, 0.0)))[1], 1.4)

    def test_nothing_else_changes(self) -> None:
        od = counted((40.0, 20.0), size=(20, 30))
        od[20, 4, 5] = np.nan
        for options in ({}, {"offset": True}, {"nonnegative": False}, {"energy_range": (704.0, 718.0)}):
            plain = sf.fit_references(od, ENERGY, references(), **options)
            fit = sf.fit_references(od, ENERGY, references(), errors=True, **options)
            self.assertIsNone(plain.errors)
            np.testing.assert_array_equal(plain.maps, fit.maps)
            np.testing.assert_array_equal(plain.residual, fit.residual)
            self.assertEqual(fit.errors.shape, (2, 20, 30))
            self.assertTrue(np.isnan(fit.errors[:, 4, 5]).all())
            self.assertEqual(np.count_nonzero(np.isnan(fit.errors)), 2)

    def test_exact_data_and_many_references(self) -> None:
        exact = sum(amount * reference.at(ENERGY) for amount, reference in zip((40.0, 20.0), references()))
        fit = sf.fit_references(exact[:, None, None], ENERGY, references(), errors=True)
        self.assertLess(fit.errors.max(), 1e-10)
        # More than are fitted by trying every set.
        many = [
            sf.Reference(f"R{index}", ENERGY, spectrum(702.0 + 2.0 * index, 0.03, 0.01), kind="od1")
            for index in range(sf.SUBSET_LIMIT + 2)
        ]
        rng = np.random.default_rng(6)
        od = sum(10.0 * reference.at(ENERGY) for reference in many)[:, None, None] + rng.normal(0, 0.01, (40, 6, 6))
        fit = sf.fit_references(od, ENERGY, many, errors=True)
        self.assertTrue((np.isfinite(fit.errors) & (fit.errors > 0.0)).all())

    def test_names_and_records(self) -> None:
        stack = ImageStack.from_xarray(xr.DataArray(
            counted((40.0, 20.0), size=(5, 6)), dims=("z", "y", "x"), coords={"z": ENERGY}), name="film_od")
        two = references(names=("A", "A_error"))
        fit = sf.fit_references(stack.data, ENERGY, two, errors=True, offset=True)
        maps = sf.reference_fit_stacks(stack, fit)
        self.assertEqual(
            [made.name for made in maps], ["A", "A_error", "A_error_2", "A_error_error", "offset", "residual"]
        )
        np.testing.assert_allclose(maps[2].data[0], fit.errors[0], rtol=1e-6)
        attrs = maps[2].data_array.attrs
        self.assertEqual((attrs["units"], attrs["long_name"]), ("nm", "standard error of the thickness"))
        self.assertEqual(attrs[STXM_METADATA_KEY]["map"], "error of A")
        self.assertIs(attrs[STXM_METADATA_KEY]["errors"], True)
        plain = sf.reference_fit_stacks(stack, sf.fit_references(stack.data, ENERGY, two))
        self.assertEqual([made.name for made in plain], ["A", "A_error", "residual"])
        self.assertIs(plain[0].data_array.attrs[STXM_METADATA_KEY]["errors"], False)


class ReferenceErrorWindowTests(MainWindowTestCase):
    CLEAR_SETTINGS = ("stxm_fit",)

    def open(self):
        self.item_id = self.window.add_stack_to_experiment(ImageStack.from_xarray(xr.DataArray(
            counted((40.0, 20.0), size=(12, 16)), dims=("z", "y", "x"),
            coords={"z": xr.DataArray(ENERGY, dims=("z",), attrs={"units": "eV", "long_name": "Photon energy"})},
        ), name="film_od"))
        self.window.display_experiment_item(self.item_id)
        self.window._set_active_window(self.item_id, self.window.stack_display_windows[self.item_id])
        window = self.window.open_reference_fit()
        for reference in references():
            window.add_reference(reference.name, reference.energies, reference.values, kind="od1")
        return window

    def fit_all(self, window) -> dict:
        before = {item.item_id for item in self.window.experiment.items()}
        self.window.run_reference_fit()
        end = time.monotonic() + 30.0
        while window._running and time.monotonic() < end:
            self.app.processEvents()
            time.sleep(0.005)
        return {item.name: item for item in self.window.experiment.items() if item.item_id not in before}

    def test_the_tick(self) -> None:
        window = self.open()
        self.assertFalse(window.chk_errors.isChecked())
        self.assertIn("Only for optical densities", window.chk_errors.toolTip())
        self.assertNotIn("error", window.lbl_maps.text())
        plain = self.fit_all(window)
        self.assertEqual(sorted(plain), ["CoO", "FeO", "residual"])
        self.assertTrue(window.lbl_maps.text().startswith("Saved 3 maps of film_od"))
        window.chk_errors.setChecked(True)
        self.assertTrue(window.lbl_maps.text().startswith(
            "Maps of FeO and CoO (thickness, nm), the error of each and the residual (RMS OD), saved in a new folder."
        ))
        self.assertTrue(app_settings().value("stxm_fit/errors", False, type=bool))
        made = self.fit_all(window)
        self.assertEqual(sorted(made), ["CoO", "CoO_error", "FeO", "FeO_error", "residual"])
        self.assertTrue(window.lbl_maps.text().startswith("Saved 5 maps of film_od"))
        self.assertEqual(self.window.statusBar().currentMessage(), window.lbl_maps.text())
        for name in plain:
            np.testing.assert_array_equal(made[name].stack.data, plain[name].stack.data)
        history = made["CoO_error"].stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual((history["operation"], history["map"]), ("reference_fit", "error of CoO"))

    def test_a_map_brings_the_tick_back(self) -> None:
        window = self.open()
        window.chk_errors.setChecked(True)
        record = self.fit_all(window)["FeO_error"].stack.data_array.attrs[STXM_METADATA_KEY]
        old = {key: value for key, value in record.items() if key != "errors"}
        window.load_fit(old)  # of athina until 1.63
        self.assertFalse(window.chk_errors.isChecked())
        self.assertTrue(app_settings().value("stxm_fit/errors", False, type=bool))  # what the user chose stays
        window.load_fit(record)
        self.assertTrue(window.chk_errors.isChecked())
        window.rows()[1].use = False
        window._update_maps_text()
        self.assertIn("Maps of FeO (thickness, nm), its error and the residual", window.lbl_maps.text())

    def test_the_window_at_its_smallest(self) -> None:
        window = self.open()
        display = self.window.stack_display_windows[self.item_id]
        display.viewer.start_drawing("select")
        display.viewer.set_rectangle_roi(QRectF(2.0, 2.0, 5.0, 5.0))
        window.show()
        window.resize(window.minimumSizeHint())
        window.refresh_try()
        self.app.processEvents()
        self.assertGreaterEqual(window.chk_errors.width(), window.chk_errors.sizeHint().width())
        # The text below the graph no longer lies over it.
        self.assertGreaterEqual(window.lbl_try.geometry().top(), window.plot_widget.geometry().bottom())


if __name__ == "__main__":
    unittest.main()
