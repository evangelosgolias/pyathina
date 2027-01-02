"""Faults found in the eleventh bug hunt in the dichroism and magnetism tools:
the sum rules, the interactive XMC(L)D windows, the XMLD fit's inspector. What
is right is worked out here, by hand or from the synthetic data."""

from __future__ import annotations

import contextlib
import os
import time
import unittest
from dataclasses import replace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import app_settings, use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtWidgets import QApplication, QDialog

from pyathina import sum_rules as sr
from pyathina.app_xmcd import ImageCalculationDialog
from pyathina.experiment import Experiment
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY as HISTORY
from pyathina.image_operations import (
    angle_period,
    bin_stack,
    remove_stack_layers,
    rotate_axes,
    select_stack_layers,
)
from pyathina.models import ImageStack
from pyathina.operation_dialogs import DatasetScalingDialog, ImageFilterDialog
from pyathina.scripting import PyAthinaSession
from pyathina.sum_rules_window import SumRulesWindow
from pyathina.wave_console import WaveConsole
from pyathina.xmcd import (
    XMCD_COMBINATION_PAIRS_METADATA_KEY,
    InteractiveImageCalculationWindow,
    InteractiveXMCDWindow,
    calculate_xmcd_combinations,
)
from pyathina.xmld import fit_xmld_map
from pyathina.xmld_angle import k2_meaning
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose
from tests.test_spectrum_sets import AppTestCase, fe_stack
from tests.test_xmld_angle import _FitWindow


def white_line(x, at, height, width):
    return height / (1.0 + ((x - at) / (0.5 * width)) ** 2)


def iron(before_l3: float = 0.0):
    """Energies (eV) and the two helicity spectra of Fe L2,3: white lines at
    709.6 and 722.9 eV, and one at 706.9 eV of the height ``before_l3``."""
    x = np.arange(695.0, 745.01, 0.1)
    edge = 0.5 + np.arctan(2.0 * (x - 707.8)) / np.pi, 0.5 + np.arctan(2.0 * (x - 720.9)) / np.pi
    xas = 1.0 + (2.0 * edge[0] + edge[1]) / 3.0
    xas += white_line(x, 709.6, 6.0, 1.4) + white_line(x, 722.9, 1.6, 1.6) + white_line(x, 706.9, before_l3, 1.0)
    xmcd = -white_line(x, 709.6, 1.8, 1.2) + white_line(x, 722.9, 0.7, 1.6)
    return x, xas + 0.5 * xmcd, xas - 0.5 * xmcd


class CombinationsTests(unittest.TestCase):
    def test_pairs_that_do_not_fit_in_memory_are_refused(self) -> None:
        # All pairs of 100 images of 1024 x 1024 take 39 GB: they were begun.
        stack = ImageStack(np.arange(1.0, 5.0)[:, None, None] * np.ones((4, 10, 20)), name="series")
        with patch("pyathina.xmcd.physical_memory", return_value=2 * 6 * 200 * 8):
            self.assertEqual(calculate_xmcd_combinations(stack).n_images, 6)
        with (
            patch("pyathina.xmcd.physical_memory", return_value=2 * 6 * 200 * 8 - 1),
            self.assertRaisesRegex(ValueError, "The 6 pairs of the 4 layers would take"),
        ):
            calculate_xmcd_combinations(stack)

    def test_all_chunks_together_must_fit_too(self) -> None:
        # One chunk fitted, and the pairs of all four were begun.
        values = np.arange(1.0, 5.0)[:, None, None] * np.ones((4, 4, 10, 20))
        one_chunk = 6 * 200 * 8
        for memory, fits in ((2 * 4 * one_chunk, True), (2 * 4 * one_chunk - 1, False)):
            with (
                self.subTest(fits=fits),
                patch("pyathina.xmcd.physical_memory", return_value=memory),
                patch("pyathina.models.physical_memory", return_value=memory),
            ):
                stack = ImageStack(values, name="series")
                if fits:
                    self.assertEqual(stack.map_chunks(calculate_xmcd_combinations).data.shape, (4, 6, 10, 20))
                    continue
                with self.assertRaisesRegex(ValueError, "for all 4 chunks would take"):
                    stack.map_chunks(calculate_xmcd_combinations)
                # A result no larger than the data is never refused.
                self.assertEqual(stack.map_chunks(lambda chunk: chunk).data.shape, values.shape)


class SumRulesEnergyUnitTests(unittest.TestCase):
    """The sum rules of one pair of spectra, its energies in eV or in keV."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        app_settings().remove("sum_rules")
        self.addCleanup(app_settings().remove, "sum_rules")

    def window(self) -> SumRulesWindow:
        window = SumRulesWindow()
        self.addCleanup(dispose, window)
        return window

    @staticmethod
    def show(window: SumRulesWindow, unit: str, before_l3: float = 0.0) -> None:
        x, plus, minus = iron(before_l3)
        x = x * {"eV": 1.0, "keV": 1e-3}[unit]
        window.set_spectra(x, plus, minus, x_label=f"Photon energy ({unit})", names=("cp", "cm"))

    def assert_edges(self, window: SumRulesWindow, per_ev: float) -> None:
        """The edge points on the rises before the lines of L3 and L2."""
        first, second = (edge / per_ev for edge in window.settings.steps.edges)
        self.assertTrue(708.5 < first < 709.6, first)
        self.assertTrue(721.5 < second < 722.9, second)

    def test_a_line_before_l3_is_not_taken_for_it_in_kev(self) -> None:
        # 13.1 eV between the edges of Fe, compared with energies in keV: the
        # line at 706.9 eV and L3 came out as L3 and L2, m_spin -0.13 for 0.88.
        moments = {}
        for unit, per_ev in (("eV", 1.0), ("keV", 1e-3)):
            with self.subTest(unit=unit):
                window = self.window()
                self.show(window, unit, before_l3=3.2)
                self.assertEqual(window.settings.element, "Fe")
                self.assert_edges(window, per_ev)
                window.find_inflection_points()
                window.refresh()
                self.assert_edges(window, per_ev)
                moments[unit] = window.result.moments
        for name in ("orbital", "spin", "ratio"):
            self.assertAlmostEqual(moments["keV"][name], moments["eV"][name], places=6)

    def test_spectra_in_another_energy_unit_take_the_settings_along(self) -> None:
        # After spectra in eV those in keV had no result, and Find points did
        # not help; after keV the steps in eV were 0.00125 eV wide.
        for first, second, scale in (("eV", "keV", 1e-3), ("keV", "eV", 1e3)):
            with self.subTest(first=first, second=second):
                window = self.window()
                self.show(window, first)
                window.set_split(None)
                window.set_point(3, window.settings.steps.post - (2.0 if first == "eV" else 0.002))
                window.refresh()
                before, moments = window.settings.copy(), window.result.moments
                self.show(window, second)
                after = window.settings
                np.testing.assert_allclose(after.steps.points(), scale * np.array(before.steps.points()), rtol=1e-9)
                self.assertAlmostEqual(after.steps.width / before.steps.width, scale, places=6)
                self.assertAlmostEqual(after.steps.average / before.steps.average, scale, places=6)
                self.assertIsNone(after.split)
                self.assertAlmostEqual(window.steps_editor.spin_for(3).value(), after.steps.post, places=5)
                for name in ("orbital", "spin"):
                    self.assertAlmostEqual(window.result.moments[name], moments[name], places=6)
                # Undo gives the post-edge point of before, on this axis.
                window.undo()
                expected = scale * (before.steps.post + (2.0 if first == "eV" else 0.002))
                self.assertAlmostEqual(window.settings.steps.post / expected, 1.0, places=6)
                self.assertIsNotNone(window.result)

    def test_a_unit_put_right_leaves_the_points(self) -> None:
        # Energies of 695 to 745 called keV by mistake, then eV: the numbers
        # are the same, and so are the points.
        x, plus, minus = iron()
        window = self.window()
        window.set_spectra(x, plus, minus, x_label="Photon energy (keV)")
        before, moments = window.settings.copy(), window.result.moments
        window.set_spectra(x, plus, minus, x_label="Photon energy (eV)")
        self.assertEqual(window.settings.steps, before.steps)
        self.assertEqual(window.result.moments, moments)

    def test_the_heading_says_which_spectrum_is_subtracted(self) -> None:
        window = self.window()
        self.show(window, "eV")
        self.assertEqual(window.lbl_heading.text(), "cp − cm")
        at_l3 = int(np.argmin(np.abs(window._x - 709.6)))
        self.assertLess(window.result.plus[at_l3], window.result.minus[at_l3])
        window.chk_swap.click()
        window.refresh()
        self.assertGreater(window.result.plus[at_l3], window.result.minus[at_l3])
        self.assertEqual(window.lbl_heading.text(), "cm − cp")
        window.undo()
        self.assertEqual(window.lbl_heading.text(), "cp − cm")

    def test_ytterbium_starts_with_the_one_hole_of_its_magnetic_ion(self) -> None:
        # Yb2+ (4f14) came first: n_h = 0, and every moment 0.000.
        self.assertEqual(sr.hole_presets("Yb"), [("Yb³⁺ (4f¹³): 1", 1.0)])
        for symbols in sr.ELEMENTS.values():
            for symbol in symbols:
                self.assertGreaterEqual(sr.hole_presets(symbol)[0][1], 1.0, symbol)
        window = self.window()
        self.show(window, "eV")
        window.set_edge("m45")
        window.set_element("Yb")
        window.refresh()
        self.assertEqual(window.spin_holes.value(), 1.0)
        self.assertNotEqual(window.tile_orbital.value.text(), "0.000")


class AreasOfAnotherImageTests(AppTestCase):
    """A set of areas for the sum rules saved on another image of the size of
    w1 and w2, which has a scale in µm while they are in pixels."""

    def test_the_pixels_of_the_area_are_averaged(self) -> None:
        # The area's 3 µm were looked up among the pixels of w1: another
        # place was averaged, without a word.
        for y_step in (1, -1):  # w1 and w2 stored from low to high y, or not
            with self.subTest(y_step=y_step):
                w1, w2 = (
                    ImageStack.from_xarray(fe_stack(sign, name).data_array.isel(y=slice(None, None, y_step)), name=name)
                    for sign, name in ((1.0, "plus"), (-1.0, "minus"))
                )
                rows, columns = np.mgrid[0:6, 0:8]
                w1.data[:] += (100.0 * rows + columns)[::y_step]  # tells the pixels apart
                ids = [self.window.add_stack_to_experiment(stack) for stack in (w1, w2)]
                overview = fe_stack(0.0, "overview").with_linear_axis_ranges(
                    x_range=(0.0, 3.5), y_range=(0.0, 2.5), axis_units={"x": "µm", "y": "µm"}
                )
                # Columns 6 and 7 of rows 2 and 3, 0.5 µm each.
                [area] = self.save_areas(self.window.add_stack_to_experiment(overview), [(3.0, 1.0, 0.4, 0.4)])
                stacks = [self.window.experiment.get(item_id) for item_id in ids]
                mask, record, text = self.window._sum_rule_area(area, stacks)
                shown = mask[::y_step]
                self.assertEqual(np.argwhere(shown).tolist(), [[2, 6], [2, 7], [3, 6], [3, 7]])
                self.assertEqual(record["pixel_count"], 4)
                spectra = self.window._sum_rule_spectra(*ids, f"area:{area}")
                plain = fe_stack(1.0, "plain").data[:, 2:4, 6:8].mean(axis=(1, 2))
                np.testing.assert_allclose(spectra["curves"][0][1] - plain, 250.0 + 6.5, rtol=1e-6)


class RenamedDatasetTests(AppTestCase):
    """The magnetism windows go on under a dataset's new name."""

    def until(self, condition, seconds: float = 2.0) -> None:
        deadline = time.monotonic() + seconds
        while not condition() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.002)
        self.assertTrue(condition())

    def test_the_sum_rules_say_and_keep_the_new_name(self) -> None:
        w1, w2 = (
            self.window.add_stack_to_experiment(fe_stack(sign, name)) for sign, name in ((1.0, "scan_7"), (-1.0, "scan_8"))
        )
        self.window.workspace.data_tree.clearSelection()
        self.window.open_sum_rules()
        rules = self.window.sum_rules_window
        rules.cmb_w1.setCurrentIndex(rules.cmb_w1.findData(w1))
        rules.cmb_w2.setCurrentIndex(rules.cmb_w2.findData(w2))
        rules.cmb_region.setCurrentIndex(rules.cmb_region.findData("image"))
        self.window._update_sum_rules_spectra()
        self.assertEqual(rules.lbl_heading.text(), "scan_7 − scan_8")
        moments = rules.result.moments
        self.window.rename_experiment_item(w1, "cp_50K")
        self.until(lambda: rules.lbl_heading.text() == "cp_50K − scan_8")
        self.assertIn(["w1", "cp_50K", "", ""], rules.results_rows())
        source = rules.record()["sources"]["w1"]
        self.assertEqual((source["name"], source["data_browser_path"]), ("cp_50K", self.window.experiment.item_path(w1)))
        self.assertEqual(rules.result.moments, moments)

    def test_the_angle_histogram_says_the_new_name(self) -> None:
        angles = ImageStack(np.linspace(-90.0, 90.0, 64).reshape(1, 8, 8), name="map_1")
        angles.data_array.attrs["units"] = "deg"
        item_id = self.window.add_stack_to_experiment(angles)
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id, self.window.stack_display_windows[item_id])
        self.window.show_angle_histogram()
        histogram = self.window.angle_histogram_window
        # Settled: nothing it was going to do anyway shows the new name.
        self.until(lambda: histogram.lbl_target.text() == "map_1" and not histogram._timer.isActive())
        self.window.rename_experiment_item(item_id, "map at 50 K")
        self.until(lambda: histogram.lbl_target.text() == "map at 50 K")


class InteractiveRecordTests(MainWindowTestCase):
    def test_the_chunk_of_4d_data_is_recorded(self) -> None:
        # Single images over the time: XMC(L)D says which one it took, the
        # interactive windows did not.
        data = np.random.default_rng(1).uniform(1.0, 2.0, (3, 1, 6, 8))
        array = xr.DataArray(data, dims=("t", "z", "y", "x"), coords={"t": [0.0, 1.0, 2.0], "z": [0.0], "y": np.arange(6.0), "x": np.arange(8.0)})
        w1 = self.window.experiment.get(self.window.add_stack_to_experiment(ImageStack.from_xarray(array, name="series")))
        w2 = self.window.experiment.get(self.window.add_stack_to_experiment(ImageStack(data[0], name="single")))
        self.window.set_item_chunk(w1.item_id, 2)
        for start in (self.window.open_interactive_xmcd, self.window.open_interactive_image_calculation):
            with patch.object(self.window, "_select_xmcd_sources", return_value=(w1, w2)):
                start()
            window = self.window.interactive_xmcd_windows[-1]
            window.btn_save.click()
            window.close()
            sources = self.window.experiment.items()[-1].stack.data_array.attrs[HISTORY][0]["sources"]
            self.assertEqual(sources["w1"].get("chunks"), [2])
            self.assertNotIn("chunks", sources["w2"])


def pictures(shift_x: float = 0.0, rows: int = 40, columns: int = 60) -> np.ndarray:
    """A spot at row 12, column 25 + ``shift_x``, on a slope."""
    row, column = np.mgrid[0:rows, 0:columns].astype(float)
    spot = np.exp(-0.5 * (((row - 12.0) / 3.0) ** 2 + ((column - 25.0 - shift_x) / 3.0) ** 2))
    return 100.0 + row + 20.0 * spot


def shown_area(viewer) -> tuple:
    """(left, right, top, bottom) of the image in the graph."""
    area = viewer.image_item.mapRectToParent(viewer.image_item.boundingRect())
    return tuple(round(value, 6) for value in (area.left(), area.right(), area.top(), area.bottom()))


class InteractiveWindowTests(unittest.TestCase):
    """Interactive XMC(L)D and image calculation: Align beside other tools."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def window(self, cls=InteractiveXMCDWindow, shift_x: float = 6.0):
        w1, w2 = (ImageStack(image[None], name=name) for name, image in (("w1", pictures()), ("w2", pictures(shift_x))))
        window = cls(w1, w2, w1_name="w1", w2_name="w2")
        self.addCleanup(dispose, window)
        window.show()
        self.app.processEvents()
        return window

    def test_align_and_the_sum_after_the_result_was_turned_by_itself(self) -> None:
        # Rotate axes (YXZ) on the preview: w1, w2 and their sum, 60 columns
        # wide, were drawn on the turned result's 40, and 6 columns apart
        # counted as 4.
        window = self.window()
        window.set_stack(rotate_axes(window.result_stack(), "YXZ"))
        self.assertEqual(window.stack.shape2d, (60, 40))
        window.chk_show_sum.setChecked(True)
        self.assertEqual(shown_area(window.sum_viewer), (-0.5, 59.5, -0.5, 39.5))
        window.btn_align.setChecked(True)
        for viewer in (window.viewer, window.sum_viewer):
            self.assertEqual(shown_area(viewer), (-0.5, 59.5, -0.5, 39.5))
        # The spot of each, where the panes show it.
        window.viewer.set_crosshair_position(25.0, 12.0)
        window.sum_viewer.set_crosshair_position(31.0, 12.0)
        window.apply_align()
        np.testing.assert_allclose(window.drift_yx, (0.0, -6.0), atol=1e-9)
        w1, w2 = pictures(), pictures(6.0)[:, 6:]
        np.testing.assert_allclose(window.stack.data[0, :, :54], (w1[:, :54] - w2) / (w1[:, :54] + w2), atol=1e-9)

    def test_locked_contrast_is_the_result_s_again_after_align(self) -> None:
        # Lock, then Align: the result came back with the levels of w1 (100
        # to 160 for values of -0.1 to 0.1), all black.
        for cls in (InteractiveXMCDWindow, InteractiveImageCalculationWindow):
            with self.subTest(cls=cls.__name__):
                window = self.window(cls)
                window.viewer.hist.setLevels(-0.05, 0.06)
                window.chk_lock_levels.setChecked(True)
                window.btn_align.setChecked(True)
                self.assertGreater(window.viewer.hist.getLevels()[0], 50.0)  # w1
                window.btn_align.setChecked(False)
                np.testing.assert_allclose(window.viewer.hist.getLevels(), (-0.05, 0.06))
                window.btn_align.setChecked(True)
                window.apply_align()
                np.testing.assert_allclose(window.viewer.hist.getLevels(), (-0.05, 0.06))
                # Not locked they follow the result, as before.
                window.chk_lock_levels.setChecked(False)
                window.btn_align.setChecked(True)
                window.btn_align.setChecked(False)
                values = window.stack.data[0]
                expected = values.mean() - 3.0 * values.std(), values.mean() + 3.0 * values.std()
                np.testing.assert_allclose(window.viewer.hist.getLevels(), expected)

    def test_a_formula_with_complex_values_says_so(self) -> None:
        # w1 + 1j*w2: the histogram failed on it in the background, and the
        # statistics were those of the real part.
        window = self.window(InteractiveImageCalculationWindow)
        window.chk_second_operation.setChecked(True)
        difference = pictures() - pictures(6.0)
        window.edit_expression.setText("w1 + 1j*w2")
        window.edit_second_expression.setText("w1*1j")
        window._expression_changed()
        self.assertFalse(window.calculated())  # what Save asks
        self.assertIn("Formula error: The values are complex: take abs(…)", window.lbl_stats.text())
        self.assertIn("Second formula error: The values are complex", window.lbl_stats.text())
        np.testing.assert_allclose(window.viewer.current_image, difference, atol=1e-9)
        # Its phase is a map of real angles: a direction from two components.
        window.edit_expression.setText("phase(w1 + 1j*w2)")
        window.edit_second_expression.setText("abs(w1 + 1j*w2)")
        window._expression_changed()
        self.assertTrue(window.calculated())
        self.assertEqual(window.lbl_stats.text(), "")
        np.testing.assert_allclose(window.stack.data[0], np.arctan2(pictures(6.0), pictures()), atol=1e-12)
        np.testing.assert_allclose(window.sum_viewer.current_image, np.hypot(pictures(), pictures(6.0)), atol=1e-9)

    def test_align_keeps_the_pane_of_w2(self) -> None:
        # Second operation unticked, or Restore, while aligning: the pane of
        # w2 went, with its crosshair, and Align stayed on.
        for what in ("untick", "restore"):
            with self.subTest(what=what):
                window = self.window(InteractiveImageCalculationWindow)
                window.chk_second_operation.setChecked(True)
                window.btn_align.setChecked(True)
                if what == "untick":
                    window.chk_second_operation.setChecked(False)
                else:
                    window.btn_restore.click()
                self.assertTrue(window.aligning)
                self.assertTrue(window.sum_viewer.isVisible())
                np.testing.assert_allclose(window.sum_viewer.current_image, pictures(6.0))
                window.btn_align.setChecked(False)
                self.assertFalse(window.sum_viewer.isVisible())
                window.chk_second_operation.setChecked(True)
                self.assertTrue(window.sum_viewer.isVisible())
                np.testing.assert_allclose(window.sum_viewer.current_image, pictures() + pictures(6.0))


class FourDomains(_FitWindow):
    """A stack of four domains, 16 x 24 px, taken with FoVRot 25 degrees."""

    def fitted_map(self, name: str = "domains"):
        """The K2 map of the stack, which the fit flipped but did not turn:
        the wheel and the arrows on it make up for the turn."""
        light = np.arange(-90.0, 91.0, 30.0)
        rows, columns = np.mgrid[0:16, 0:24]
        angles = np.where(columns < 12, np.where(rows < 8, 60.0, 20.0), np.where(rows < 8, -75.0, -40.0))
        data = 10.0 + 2.0 * np.cos(2.0 * np.deg2rad(light[:, None, None] - angles))
        stack = ImageStack(data, name=name).with_linear_axis_ranges(z_range=(-90.0, 90.0), axis_units={"z": "deg"})
        stack.data_array.attrs["FoVRot"] = 25.0
        angle = self.fit(self.window.add_stack_to_experiment(stack))
        self.assertEqual(angle.name, f"{name}_flipped_xmld_angle")
        return angle


class InspectFitTests(FourDomains):
    """Inspect XMLD Fit shows the fit of the pixel under cursor A, also when
    the image was given a scale or turned since."""

    def set_scale(self, item_id: str) -> None:
        """Set Dataset Scaling: 0.1 µm for a pixel."""
        labels, units = {"x": "x", "y": "y", "z": ""}, {"x": "µm", "y": "µm", "z": "index"}
        ranges = {"x": (0.0, 2.3), "y": (0.0, 1.5), "z": None}
        with (
            patch.object(DatasetScalingDialog, "exec", return_value=QDialog.DialogCode.Accepted),
            patch.object(DatasetScalingDialog, "scaling", return_value=(ranges, labels, units)),
        ):
            self.window.set_item_scaling(item_id)
        self.app.processEvents()

    def inspect(self, item_id: str):
        with patch.object(self.window.workspace, "selected_item_ids", return_value=[item_id]):
            self.window.inspect_saved_xmld_fit()
        [fit_window] = self.window.xmld_fit_windows
        return fit_window

    def check_pixels(self, fit_window, pixel: float) -> None:
        """The window fits the pixel under the cursor (``pixel`` µm or px wide)."""
        cursor = fit_window.display._info_cursor
        for column, row, angle in ((6, 4, 20.0), (15, 4, -40.0), (6, 11, 60.0), (15, 11, -75.0)):
            cursor.move_to(column * pixel, row * pixel)
            self.app.processEvents()
            self.assertAlmostEqual(cursor.values()["value"], angle, places=6)
            fit = fit_window.pixel_fit()
            self.assertEqual((fit["column"], fit["row"]), (column, row))
            self.assertAlmostEqual(np.degrees(fit["coefficients"]["K2"]), angle, places=6)

    def test_a_scale_set_while_it_is_open(self) -> None:
        # On a map in µm the cursor's 1.5 µm was looked up in the stack's
        # pixels: every place showed the fit of pixel (1, 0).
        angle = self.fitted_map()
        self.show(angle.item_id)
        fit_window = self.inspect(angle.item_id)
        self.check_pixels(fit_window, 1.0)
        self.set_scale(angle.item_id)
        self.assertEqual(self.window.xmld_fit_windows, [fit_window])
        self.check_pixels(fit_window, 0.1)

    def test_a_scale_and_then_a_cut_while_it_is_open(self) -> None:
        # The cut map's µm were looked up in the stack's pixels.
        angle = self.fitted_map()
        self.show(angle.item_id)
        fit_window = self.inspect(angle.item_id)
        self.set_scale(angle.item_id)
        self.window._crop_to_equal_lateral_dimensions([angle], [(24, 16), (20, 12)], "both", False)
        self.app.processEvents()
        self.assertEqual(angle.stack.shape2d, (12, 20))
        cursor = fit_window.display._info_cursor
        for column, row, value in ((4, 2, 20.0), (13, 9, -75.0)):
            cursor.move_to(angle.stack.x_coords[column], angle.stack.y_coords[row])
            self.app.processEvents()
            self.assertAlmostEqual(cursor.values()["value"], value, places=6)
            fit = fit_window.pixel_fit()
            self.assertEqual((fit["column"], fit["row"]), (column + 2, row + 2))
            self.assertAlmostEqual(np.degrees(fit["coefficients"]["K2"]), value, places=6)

    def test_a_copy_of_the_map_on_another_scale_in_front(self) -> None:
        angle = self.fitted_map()
        before = self.names()
        self.window.make_experiment_copies([angle.item_id])
        [name] = self.names() - before
        copy_id = self.item(name).item_id
        self.show(copy_id)
        fit_window = self.inspect(copy_id)  # a copy as it was: on its window
        self.assertEqual(fit_window.display.item_id, copy_id)
        self.check_pixels(fit_window, 1.0)
        fit_window.close()
        self.set_scale(copy_id)
        self.show(copy_id)
        fit_window = self.inspect(copy_id)
        self.assertEqual(fit_window.display.item_id, angle.item_id)
        self.check_pixels(fit_window, 1.0)

    def test_a_renamed_stack_in_the_title(self) -> None:
        angle = self.fitted_map()
        self.show(angle.item_id)
        fit_window = self.inspect(angle.item_id)
        self.assertEqual(fit_window.windowTitle(), "Interactive fit of domains_flipped")
        self.window.rename_experiment_item(fit_window.source_item_id, "domains at 50 K")
        self.check_pixels(fit_window, 1.0)
        self.assertEqual(fit_window.windowTitle(), "Interactive fit of domains at 50 K")

    def test_it_closes_when_its_image_is_turned(self) -> None:
        # Turned by hand by FoVRot, as the manual has it, the map showed one
        # place under the cursor and the window the fit of another.
        angle = self.fitted_map()
        self.show(angle.item_id)
        self.inspect(angle.item_id)
        self.rotate_by_hand(angle.item_id, 90.0)
        self.app.processEvents()
        self.assertEqual(self.window.xmld_fit_windows, [])
        self.assertIn("its image was turned", self.window.statusBar().currentMessage())


class PhaseOfTwoXTests(_FitWindow):
    def test_arrows_take_the_period_of_the_formula(self) -> None:
        # K0 + K1 cos(2x + K2) is largest at -K2/2: at 85 and -85 degrees,
        # 10 apart, K2 is -170 and 170. As axes (180) their mean came out as
        # 0, largest at 0; K2 has a period of 360 there: 180, largest at 90.
        light = np.arange(-90.0, 90.0, 15.0)
        largest = np.tile([85.0, -85.0], (8, 4))
        data = 10.0 + 2.0 * np.cos(2.0 * np.deg2rad(light[:, None, None] - largest))
        stack = ImageStack(data, name="s").with_linear_axis_ranges(z_range=(-90.0, 75.0), axis_units={"z": "deg"})

        def typed(dialog) -> None:
            dialog.chk_flip_y.setChecked(False)
            dialog.edit_fit_function.setText("K0 + K1*cos(2*x + K2)")
            dialog.edit_constraints.setPlainText("K1 >= 0\nK2 > -pi\nK2 <= pi")

        phase = self.fit(self.window.add_stack_to_experiment(stack), typed)
        self.assertEqual(phase.name, "s_xmld_phase")
        np.testing.assert_allclose(phase.stack.data[0, 0, :2], (-170.0, 170.0), atol=1e-6)
        display = self.show(phase.item_id)
        self.window._set_active_window(display.item_id, display)
        self.window.open_arrow_map_dialog()
        dialog = self.window._arrow_map_dialog_for(display)
        settings = dialog.settings()
        self.assertEqual(settings.period, 360)
        blocks = self.window._arrow_map_field(display, replace(settings, block=2))
        np.testing.assert_allclose(np.abs(blocks.angle), 180.0, atol=1e-6)


    def test_means_go_round_with_the_period_of_the_formula(self) -> None:
        # The same two pixels binned: 180 (or -180) for -170 and 170.
        values = np.tile([-170.0, 170.0], (4, 2))[None]
        for formula, period, mean in (("K0 + K1*cos(2*x + K2)", 360.0, 180.0), ("K0 + K1*cos(2*(x - K2))", None, 0.0)):
            with self.subTest(formula=formula):
                stack = ImageStack(values.copy(), name="phase")
                stack.data_array.attrs.update({"units": "deg", "quantity": "XMLD phase", HISTORY: [
                    {"operation": "xmld_map_fit", "fit_function": formula, "output_quantity": "XMLD phase"}]})
                self.assertEqual(angle_period(stack), period)
                binned = bin_stack(stack, (1, 2, 2), source_name="phase")
                np.testing.assert_allclose(np.abs(binned.data), mean, atol=1e-9)


class CombinationLabelTests(unittest.TestCase):
    def test_the_pairs_go_with_their_layers(self) -> None:
        # After layers were taken out or turned over, Pair labels named the
        # pair that had been at the place.
        stack = ImageStack(np.arange(1.0, 5.0)[:, None, None] * np.ones((4, 3, 3)), name="series").with_linear_axis_ranges(z_range=(10.0, 13.0))
        pairs = calculate_xmcd_combinations(stack)
        for made, layers in (
            (remove_stack_layers(pairs, [0], source_name="p"), [1, 2, 3, 4, 5]),
            (select_stack_layers(pairs, [5, 2], source_name="p"), [5, 2]),
        ):
            named = [entry["z_values"] for entry in made.data_array.attrs[XMCD_COMBINATION_PAIRS_METADATA_KEY]]
            all_pairs = [(10.0 + a, 10.0 + b) for a in range(4) for b in range(a + 1, 4)]
            self.assertEqual(named, [all_pairs[layer] for layer in layers])

    def test_a_line_that_gives_layers_the_values_of_others(self) -> None:
        # pairs[:] = pairs[::-1] left the labels of before on the other values.
        for mode, line, known in (
            ("python", "pairs[:] = pairs[::-1]", False),
            ("python", "pairs[0] = pairs[2]", False),
            ("python", "pairs[:] = pairs[[1, 2, 0]]", False),
            ("igor", "pairs = pairs[p][q][2-r]", False),
            ("python", "pairs = Reverse(pairs)", True),
            ("python", "pairs -= 0.01", True),
            ("python", "pairs[pairs > 0.3] = np.nan", True),
            ("python", "pairs[0] = 0", True),
            ("igor", "pairs *= 100", True),
            ("igor", "Variable a = 2; pairs = pairs*a", True),
            ("python", "pairs = np.arcsin(pairs)", True),
            ("python", "pairs = pairs[:, ::-1]", True),
            ("python", "pairs = pairs[:, 1:3, 1:3] * 2", True),
            ("python", "pairs[:, 1:3] = pairs[::-1, 1:3]", False),
            ("python", "pairs = pairs[:, ::-1][::-1]", True),  # (the names go along)
        ):
            with self.subTest(line=line):
                experiment = Experiment()
                stack = ImageStack(np.array([9.0, 6.0, 2.0])[:, None, None] + np.arange(12.0).reshape(3, 4) / 9)
                item = experiment.add_stack(calculate_xmcd_combinations(stack, name="pairs"))
                before = item.stack.data.copy()
                WaveConsole(PyAthinaSession(experiment), mode=mode).push(line)
                self.assertFalse(np.array_equal(item.stack.data, before))
                found = item.stack.data_array.attrs.get(XMCD_COMBINATION_PAIRS_METADATA_KEY)
                self.assertEqual(found is not None, known)
                if "Reverse" in line:
                    self.assertEqual([entry["source_layers"] for entry in found], [(1, 2), (0, 2), (0, 1)])


class FitOfAChunkTests(_FitWindow):
    """Fit XMLD map takes the chunk of 4D data that is shown (a temperature)."""

    def setUp(self) -> None:
        super().setUp()
        light = np.arange(-90.0, 91.0, 30.0)
        self.data = np.stack([
            np.broadcast_to(10.0 + 2.0 * np.cos(2.0 * np.deg2rad(light - angle))[:, None, None], (light.size, 6, 8))
            for angle in (20.0, -50.0)
        ]) + np.arange(48.0).reshape(6, 8)
        array = xr.DataArray(
            self.data, dims=("t", "z", "y", "x"),
            coords={"t": [10.0, 300.0], "z": xr.DataArray(light, dims=("z",), attrs={"units": "deg"}),
                    "y": np.arange(6.0), "x": np.arange(8.0)},
        )
        self.run_id = self.window.add_stack_to_experiment(ImageStack.from_xarray(array, name="run"))
        self.window.set_item_chunk(self.run_id, 1)

    def last_step(self, item) -> dict:
        return item.stack.data_array.attrs[HISTORY][-1]

    def test_the_history_says_the_chunk(self) -> None:
        # Neither the flipped stack nor the maps did: of which temperature?
        self.fit(self.run_id)  # images as the camera took them: flipped first
        self.assertEqual(self.last_step(self.item("run_lab"))["chunks"], [1])

    def test_inspect_while_another_chunk_is_shown(self) -> None:
        angle = self.fit(self.run_id, lambda dialog: dialog.chk_flip_y.setChecked(False))
        self.assertEqual(self.last_step(angle)["chunks"], [1])
        np.testing.assert_allclose(angle.stack.data, -50.0)
        for chunk in (1, 0):  # with 0 it said that the source had changed
            self.window.set_item_chunk(self.run_id, chunk)
            self.show(angle.item_id)
            self.show(self.run_id)  # in front: it shows what was fitted, or not
            with patch.object(self.window.workspace, "selected_item_ids", return_value=[angle.item_id]):
                self.window.inspect_saved_xmld_fit()
            self.assertEqual(self.boxes, [])
            [fit_window] = self.window.xmld_fit_windows
            self.assertEqual(fit_window.display.item_id, self.run_id if chunk == 1 else angle.item_id)
            fit_window.show_pixel(2, 5)
            np.testing.assert_array_equal(fit_window.pixel_fit()["signal"], self.data[1, :, 2, 5])
            fit_window.close()
            self.app.processEvents()


class BoundedWaveFitTests(unittest.TestCase):
    """Fit XMLD map with constraints that leave a wave's exact fit out: the
    best fit they allow, worked out by hand for twelve light angles evenly
    over 180 degrees (the sums of cos^2 2x and sin^2 2x are then 6, of
    cos 2x, sin 2x and cos 2x sin 2x 0)."""

    LIGHT = np.deg2rad(np.arange(-90.0, 90.0, 15.0))

    def fit(self, signal, formula: str, constraints: str):
        result = fit_xmld_map(signal[:, None, None], self.LIGHT, fit_function=formula, constraints=constraints)
        self.assertTrue(result.success.all())
        return result.coefficients[:, 0, 0], float(result.chi_square[0, 0])

    def test_a_negative_k1_and_half_of_the_phases(self) -> None:
        # cos(2x + p) with K1 <= 0: at K2 = -90 or 90 degrees the model is
        # -K1 times -sin 2x or sin 2x, whose share in it is sin |p|. The fit
        # stayed at K1 = 0, a constant.
        for phase, k2 in ((0.5, -0.5 * np.pi), (-0.5, 0.5 * np.pi), (1.2, -0.5 * np.pi)):
            with self.subTest(phase=phase):
                (offset, k1, angle), misfit = self.fit(
                    10.0 + np.cos(2.0 * self.LIGHT + phase),
                    "K0 + K1*cos(2*x + K2)", "K1 <= 0\nK2 > -pi/2\nK2 <= pi/2",
                )
                self.assertAlmostEqual(offset, 10.0, places=5)
                self.assertAlmostEqual(k1, -np.sin(abs(phase)), places=4)
                self.assertAlmostEqual(angle, k2, places=4)
                self.assertAlmostEqual(misfit, 6.0 * np.cos(phase) ** 2, places=5)

    def test_the_sign_of_k1_that_fits_better(self) -> None:
        # 3 K1 cos(x - K2)^2 - K1 is K1/2 plus a wave of the height 3/2 |K1|:
        # with the height a the mean is K0 + a/3, or K0 - a/3 for a negative
        # K1. For 10 + cos 2x and K0 from 9.9 to 10.2 the misfit is
        # 12 (0.2 - a/3)^2 + 6 (a - 1)^2 with K0 = 10.2 and K1 < 0, least at
        # a = 1.02/1.1: 0.174545. From the other sign it came to 0.534545.
        (offset, k1, angle), misfit = self.fit(
            10.0 + np.cos(2.0 * self.LIGHT), "K0 + 3*K1*cos(x - K2)^2 - K1", "K0 >= 9.9\nK0 <= 10.2"
        )
        self.assertAlmostEqual(misfit, 12.0 * (0.2 - 0.34 / 1.1) ** 2 + 6.0 * (0.08 / 1.1) ** 2, places=6)
        self.assertAlmostEqual(offset, 10.2, places=5)
        self.assertAlmostEqual(k1, -0.68 / 1.1, places=4)
        self.assertAlmostEqual(abs(np.cos(angle)), 0.0, places=4)


class SmoothedAngleMapTests(FourDomains):
    """On an angle map whose image was not turned to the lab (the default), a
    new color wheel and new arrows start at -FoVRot: also after steps that
    leave its values angles. After a filter, and on a stack made of such maps,
    they started at 0: 25 degrees off the domains, without a word."""

    def filter(self, item_id: str, method: str) -> None:
        self.show(item_id)
        given = {"filter_method": method, "matrix_size": 3, "pass_count": 1, "sigma": 1.0, "apply_all_layers": True}
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(ImageFilterDialog, "exec", return_value=QDialog.DialogCode.Accepted))
            for name, value in given.items():
                stack.enter_context(patch.object(ImageFilterDialog, name, return_value=value))
            self.window.filter_active_image()

    def starts_at(self, item_id: str) -> tuple[float, float]:
        """(rotation of a new color wheel, offset of new arrows) on a map."""
        display = self.show(item_id)
        display.viewer.drawing_layer.set_records([])
        rotation = self.wheel_dialog(display)["rotation"]
        display.viewer.drawing_layer.set_records([])
        self.window._set_active_window(display.item_id, display)
        self.window.open_arrow_map_dialog()
        settings = self.window._arrow_map_dialog_for(display).settings()
        self.assertEqual((settings.period, settings.anticlockwise), (180, True))
        display.close()
        self.app.processEvents()
        return rotation, settings.offset

    def test_smoothed_by_a_filter(self) -> None:
        angle = self.fitted_map()
        self.assertEqual(self.starts_at(angle.item_id), (-25.0, -25.0))
        for method in ("gaussian", "average", "median"):
            with self.subTest(method=method):
                self.filter(angle.item_id, method)
                self.assertEqual(self.starts_at(angle.item_id), (-25.0, -25.0))
        # Values that are no angles any more: nothing is claimed.
        self.assertEqual(k2_meaning(angle.stack), "angle")
        self.filter(angle.item_id, "unsharp")
        self.assertEqual(k2_meaning(self.window.experiment.get(angle.item_id).stack), "")

    def test_a_stack_made_of_angle_maps(self) -> None:
        # Of two temperatures, say, and then averaged or one layer kept.
        maps = [self.fitted_map(name) for name in ("cold", "warm")]
        self.window.make_stack_from_selected([item.item_id for item in maps])
        stack = self.item("ath_stack")
        self.assertEqual(self.starts_at(stack.item_id), (-25.0, -25.0))
        self.show(stack.item_id)
        self.window.average_active_stack()
        self.assertEqual(self.starts_at(self.item("ath_stack_avg").item_id), (-25.0, -25.0))
        # Amplitudes say nothing of angles, nor does a stack of both.
        amplitude = self.item("cold_flipped_xmld_amplitude")
        self.window.make_stack_from_selected([maps[0].item_id, amplitude.item_id])
        self.assertEqual(k2_meaning(self.item("ath_stack_0").stack), "")

    def test_block_means_saved_from_a_stack_of_angle_maps(self) -> None:
        # "Save as datasets…" kept the history of a single map only: from a
        # stack the block angles were taken for directions (360 degrees), at 0.
        maps = [self.fitted_map(name) for name in ("cold", "warm")]
        self.window.make_stack_from_selected([item.item_id for item in maps])
        display = self.show(self.item("ath_stack").item_id)
        display.set_frame(1)
        self.window._set_active_window(display.item_id, display)
        self.window.open_arrow_map_dialog()
        dialog = self.window._arrow_map_dialog_for(display)
        dialog.spin_block.setValue(4)
        self.window._save_arrow_map_datasets(display)
        blocks = self.item("ath_stack_block4_angle")
        np.testing.assert_allclose(blocks.stack.data[0], maps[1].stack.data[0, ::4, ::4], atol=1e-6)
        self.assertEqual(self.starts_at(blocks.item_id), (-25.0, -25.0))

    def calculate(self, expression: str, *item_ids: str):
        """The dataset Calculate… makes of two."""
        before = {item.item_id for item in self.window.experiment.items()}
        with (
            patch.object(self.window.workspace, "selected_item_ids", return_value=list(item_ids)),
            patch("pyathina.app_xmcd.run_dialog", return_value=True),
            patch.object(ImageCalculationDialog, "expression", return_value=expression),
        ):
            self.window.calculate_selected_image_expression()
        [made] = [item for item in self.window.experiment.items() if item.item_id not in before]
        return made

    def test_masked_where_the_amplitude_is_weak(self) -> None:
        # where(w2 > 1, w1, nan) gave numbers without a unit: a wheel at 0,
        # and plain means, 0 for the axes 89 and -89 degrees.
        angle, amplitude = self.fitted_map(), self.item("domains_flipped_xmld_amplitude")
        amplitude.stack.data[0, :, :6] = 0.1  # weak there
        masked = self.calculate("where(w2 > 1, w1, nan)", angle.item_id, amplitude.item_id)
        self.assertTrue(np.isnan(masked.stack.data[0, :, :6]).all())
        np.testing.assert_array_equal(masked.stack.data[0, :, 6:], angle.stack.data[0, :, 6:])
        self.assertEqual(masked.stack.data_array.attrs["units"], "deg")
        self.assertEqual(angle_period(masked.stack), 180.0)
        self.assertEqual(self.starts_at(masked.item_id), (-25.0, -25.0))
        # Values that were calculated have the unit of neither.
        for expression in ("w1 + w2", "w1 * 2", "where(w2 > 1, w1, 0)", "(w1 - w2)/(w1 + w2)"):
            made = self.calculate(expression, angle.item_id, amplitude.item_id)
            self.assertNotIn("units", made.stack.data_array.attrs, expression)
            self.assertEqual(k2_meaning(made.stack), "", expression)

    def test_a_wheel_turns_with_a_smoothed_map(self) -> None:
        angle = self.fitted_map()
        self.filter(angle.item_id, "gaussian")
        display = self.show(angle.item_id)
        self.assertEqual(self.wheel_dialog(display)["rotation"], -25.0)
        self.rotate_by_hand(angle.item_id, 25.0)  # to the lab
        self.assertEqual(display.viewer.drawing_layer.color_wheel_turn(), (0.0, False))


if __name__ == "__main__":
    unittest.main()
