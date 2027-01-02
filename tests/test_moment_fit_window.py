"""Moment maps by a fit from the XMCD sum rules window (the dialog, the maps
and their record), and Inspect Moment Maps: cursor A on a map, on w1 or on w2
shows the fit of that pixel, also in a saved experiment."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import app_settings, use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialog, QInputDialog, QMessageBox

from pyathina import example_experiment as ex
from pyathina import command_search
from pyathina import moment_fit as mf
from pyathina.command_search import Entry
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY
from pyathina.models import ImageStack
from pyathina.moment_maps_dialog import MomentMapOptions, MomentMapsDialog
from tests.main_window_case import MainWindowTestCase, set_scaling
from tests.qt_cleanup import dispose

SHAPE = (12, 16)
# How much of the full moment each pixel shows: every column another share,
# the last three rows the opposite domain.
SHARE = np.tile(np.linspace(1.0, 0.25, SHAPE[1]), (SHAPE[0], 1))
SHARE[9:] *= -1.0


def iron_stack(sign: float, name: str, *, falling: bool = False, flipped: bool = False, chunks: int = 0) -> ImageStack:
    """Iron with raw counts and a light of w2 that is not even; with
    ``chunks``, 4D data whose first chunk alone holds the iron."""
    x = ex.FE_ENERGY
    data = 1000.0 * (4.0 + ex.iron(sign, SHARE))
    if sign < 0:
        light = 1.0 + 0.05 * np.linspace(-1.0, 1.0, SHAPE[1]) * np.linspace(0.5, 1.5, x.size)[:, None, None]
        data = data * light
    data = data + np.random.default_rng(7 if sign > 0 else 8).normal(0.0, 3.0, data.shape)
    y, columns = np.arange(SHAPE[0]) * 0.5, np.arange(SHAPE[1]) * 0.5
    if falling:
        x, data = x[::-1], data[::-1]
    if flipped:
        columns, data = columns[::-1], data[:, :, ::-1]
    coords = {
        "z": xr.DataArray(x, dims=("z",), attrs={"long_name": "Photon energy", "units": "eV"}),
        "y": xr.DataArray(y, dims=("y",), attrs={"units": "µm"}),
        "x": xr.DataArray(columns, dims=("x",), attrs={"units": "µm"}),
    }
    dims = ("z", "y", "x")
    if chunks:
        data = np.stack([data, *(np.ones_like(data) for _ in range(chunks - 1))])
        coords["t"], dims = np.arange(float(chunks)), ("t", *dims)
    return ImageStack.from_xarray(xr.DataArray(data, dims=dims, coords=coords), name=name)


class DialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        app_settings().remove("moment_maps")
        self.addCleanup(app_settings().remove, "moment_maps")

    def dialog(self, **options) -> MomentMapsDialog:
        dialog = MomentMapsDialog(("Fe_plus", "Fe_minus"), (96, 96), "L₃ | L₂ split", folder="maps", **options)
        self.addCleanup(dispose, dialog)
        dialog.show()
        self.app.processEvents()
        return dialog

    def test_the_rows_of_each_way(self) -> None:
        dialog = self.dialog()
        self.assertTrue(dialog.options().fitted)
        self.assertFalse(dialog.cmb_match.isVisible())
        self.assertTrue(dialog.box_errors.isVisible())
        self.assertIn("one strength for L₃ and one for L₂", dialog.lbl_about.text())
        self.assertIn("inside one domain", dialog.lbl_about.text())
        self.assertEqual(
            dialog.options().all_maps, ("orbital", "spin", "ratio", "orbital_error", "spin_error", "ratio_error")
        )
        dialog.map_boxes["pqr"].setChecked(True)
        self.assertNotIn("r_error", dialog.options().all_maps)
        QTest.keyClick(dialog.cmb_each_pixel, Qt.Key.Key_Down)
        self.app.processEvents()
        self.assertEqual(dialog.cmb_each_pixel.currentText(), "integrated by itself")
        self.assertTrue(dialog.cmb_match.isVisible())
        self.assertFalse(dialog.box_errors.isVisible())
        dialog.cmb_match.setCurrentIndex(1)
        options = dialog.options()
        self.assertEqual((options.fitted, options.errors, options.match_once), (False, False, True))
        self.assertEqual(options.all_maps, options.maps)
        dialog.cmb_each_pixel.setCurrentIndex(0)
        self.assertFalse(dialog.options().match_once)

    def test_small_and_no_wider_for_long_names(self) -> None:
        dialog = self.dialog(edges=("M₅", "M₄"))
        self.assertIn("one strength for M₅ and one for M₄", dialog.lbl_about.text())
        for index in (0, 1, 0):
            dialog.cmb_each_pixel.setCurrentIndex(index)
            self.app.processEvents()
            self.assertEqual(dialog.width(), 420)
            self.assertLess(dialog.height(), 600)
            self.assertGreaterEqual(dialog.height(), dialog.layout().minimumHeightForWidth(dialog.width()))


class WindowTests(MainWindowTestCase):
    CLEAR_SETTINGS = ("sum_rules", "moment_maps")

    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True
        fewer = patch.object(mf, "REFERENCE_RUNS", 10)  # (quicker)
        fewer.start()
        self.addCleanup(fewer.stop)
        self.boxes: list[tuple[str, str]] = []
        for kind in ("information", "warning"):
            said = patch.object(
                QMessageBox, kind, side_effect=lambda _parent, title, text, *_rest: self.boxes.append((title, text))
            )
            said.start()
            self.addCleanup(said.stop)

    def load(self, first: ImageStack | None = None, second: ImageStack | None = None) -> None:
        self.plus = self.window.add_stack_to_experiment(first or iron_stack(1.0, "Fe_plus"))
        self.minus = self.window.add_stack_to_experiment(second or iron_stack(-1.0, "Fe_minus"))
        self.app.processEvents()

    def rules(self, area: QRectF = QRectF(-0.2, -0.2, 7.9, 4.3)):
        """The sum rules window with an area drawn on w1: all columns, the
        rows 0 to 8 of the upper domain."""
        display = self.window.display_experiment_item(self.plus)
        self.window._set_active_window(self.plus, display)
        display.viewer.set_rectangle_roi(area)
        self.window.workspace.data_tree.clearSelection()
        self.window.open_sum_rules()
        self.app.processEvents()
        rules = self.window.sum_rules_window
        rules.settings.steps = ex.FE_STEPS.copy()
        rules.settings.steps.average = 2.0
        rules.refresh()
        self.assertEqual(rules.source_ids(), (self.plus, self.minus))
        return rules

    def make(self, rules, *, binning: int = 1, way: int = 0, maps=("orbital", "spin", "ratio")) -> dict:
        """Maps by the dialog's own boxes and button: the new datasets by name."""
        before = {item.item_id for item in self.window.experiment.items()}

        def filled_in(dialog):
            dialog.show()
            dialog.cmb_each_pixel.setCurrentIndex(way)
            dialog.cmb_binning.setCurrentIndex(dialog.cmb_binning.findData(binning))
            for key, box in dialog.map_boxes.items():
                box.setChecked(key in maps)
            self.app.processEvents()
            QTest.mouseClick(dialog.btn_make, Qt.MouseButton.LeftButton)
            return dialog.result()

        with patch.object(MomentMapsDialog, "exec", filled_in):
            QTest.mouseClick(rules.btn_maps, Qt.MouseButton.LeftButton)
        self.assertTrue(self._wait_until(lambda: not self.window._background_calls, 30.0))
        self.app.processEvents()
        return {item.name: item for item in self.window.experiment.items() if item.item_id not in before}

    def shown_fit(self):
        [fit_window] = self.window.moment_fit_windows
        return fit_window

    def show_in_front(self, item_id: str):
        # (Display again would open a second window of the image.)
        displays = self.window._stack_displays_for_item(item_id)
        display = displays[0] if displays else self.window.display_experiment_item(item_id)
        display.raise_()
        display.activateWindow()
        self.app.processEvents()
        self.window._set_active_window(item_id, display)
        self.window.workspace.data_tree.clearSelection()
        return display

    def inspect_on(self, item_id: str):
        """Inspect Moment Maps from the menu, with this image in front."""
        for fit_window in list(self.window.moment_fit_windows):
            fit_window.close()
        display = self.show_in_front(item_id)
        self.window.subject_actions["inspect_moment_maps"].trigger()
        self.app.processEvents()
        fit_window = self.shown_fit()
        self.assertIs(fit_window.display, display)
        return fit_window

    def move(self, fit_window, row: int, column: int) -> dict:
        """Cursor A to a pixel of the image, by its place on the axes."""
        stack, cursor = fit_window.display.stack, fit_window.display._info_cursor
        cursor.move_to(stack.x_coords[column], stack.y_coords[row])
        self.app.processEvents()
        values = cursor.values()
        self.assertEqual((values["row"], values["column"]), (row, column))
        return values

    def item(self, name: str):
        return next(item for item in self.window.experiment.items() if item.name == name)

    # ------------------------------------------------------------- the maps
    def test_maps_from_the_dialog(self) -> None:
        self.load()
        rules = self.rules()
        settings, split = rules.settings.copy(), rules.result.split
        x, w1, w2 = rules.spectra()
        made = self.make(rules, maps=("orbital", "spin", "pqr"))
        self.assertEqual(self.boxes, [])
        self.assertEqual(
            set(made),
            {"m_orb", "m_spin_eff", "p", "q", "r", "m_orb_error", "m_spin_eff_error", "p_error", "q_error"},
        )
        plus, minus = (self.window.experiment.get(item_id).stack for item_id in (self.plus, self.minus))
        maps = mf.fit_moments(
            plus.z_coords, plus.data, minus.data, mf.Reference(x, w1, w2, settings, split), leave_out=0.2
        )
        for key, name in {**{"orbital": "m_orb", "spin": "m_spin_eff", "p": "p"}, **mf.ERROR_NAMES}.items():
            if name in made:
                np.testing.assert_array_equal(made[name].stack.data[0], maps.get(key))
        np.testing.assert_allclose(made["m_spin_eff"].stack.data[0], ex.Truth.SPIN * SHARE, atol=0.12)
        error = made["m_spin_eff_error"].stack.data_array
        self.assertEqual((error.attrs["quantity"], error.attrs["units"]), ("± of m_spin^eff (μB/atom)", "μB/atom"))
        self.assertEqual(made["p_error"].stack.data_array.attrs["units"], "eV")
        record = error.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual((record["operation"], record["function"]), ("xmcd_moment_maps", "fit_moments"))
        self.assertEqual((record["map"], record["w1"], record["w2"]), ("spin_error", "Fe_plus", "Fe_minus"))
        self.assertEqual(record["each_pixel"], "fitted with the spectra of the reference")
        self.assertEqual(record["reference"]["region"]["geometry"]["pixel"], (0, 0, 16, 9))
        self.assertEqual(len({item.stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]["fit_id"]
                              for item in made.values()}), 1)
        said = self.window.statusBar().currentMessage()
        self.assertIn("Saved 5 moment maps and the ± of each in ", said)
        self.assertIn("(192 of 192 pixels kept)", said)
        self.assertTrue(said.endswith("Inspect shows the fit of each pixel."), said)

    def test_a_region_without_dichroism_is_refused(self) -> None:
        self.load()
        rules = self.rules(QRectF(-0.2, 2.8, 7.9, 3.0))  # three rows of each domain
        self.assertEqual(self.make(rules), {})
        [(title, text)] = self.boxes
        self.assertEqual(title, "Moment maps")
        self.assertIn("no clear dichroism at L₃", text)
        self.assertIn("inside one domain", text)

    def test_what_to_know_about_the_maps_is_said_in_a_box(self) -> None:
        """The status bar cut it: a region over two domains, and light that
        moves the moments of the region."""
        self.load()
        with patch.object(mf.FittedMaps, "remarks", return_value=["One.", "Two."]):
            self.make(self.rules())
        [(title, text)] = self.boxes
        self.assertEqual(title, "Moment maps")
        self.assertTrue(text.startswith("Saved in root/Fe_plus moment maps."), text)
        self.assertTrue(text.endswith("\n\nOne.\n\nTwo."), text)
        said = self.window.statusBar().currentMessage()
        self.assertNotIn("One.", said)
        self.assertTrue(said.endswith("Inspect shows the fit of each pixel."), said)

    # ----------------------------------------------------------- the window
    def test_the_cursor_on_a_map_and_save_and_reopen(self) -> None:
        self.load()
        rules = self.rules()
        made = self.make(rules)
        QTest.mouseClick(rules.btn_inspect, Qt.MouseButton.LeftButton)
        self.app.processEvents()
        fit_window = self.shown_fit()
        self.assertEqual(fit_window.windowTitle(), "Fit of one pixel: Fe_plus / Fe_minus")
        # On a map, though w1 with the region is in front.
        self.assertEqual(fit_window.display.item_id, made["m_spin_eff"].item_id)
        cursor = fit_window.display._info_cursor
        self.assertTrue(cursor.is_shown())
        self.move(fit_window, 5, 3)
        QTest.keyClick(fit_window.display, Qt.Key.Key_Right, Qt.KeyboardModifier.AltModifier)
        QTest.keyClick(fit_window.display, Qt.Key.Key_Down, Qt.KeyboardModifier.AltModifier)
        self.app.processEvents()
        self.assertEqual((fit_window.row, fit_window.column), (6, 4))
        fit = fit_window.fit
        self.assertAlmostEqual(fit.values["spin"], cursor.values()["value"], places=9)
        for name, value in (("m_orb", fit.values["orbital"]), ("m_orb_error", fit.errors["orbital"])):
            self.assertAlmostEqual(value, made[name].stack.data[0, 6, 4], places=12)
        self.assertRegex(
            fit_window.line.text(),
            r"^p 4, q 6 +m_spin \d\.\d+ ± \d\.\d+ +m_orb -?\d\.\d+ ± \d\.\d+ +m_orb/m_spin -?\d\.\d+ ± \d\.\d+$",
        )
        self.assertRegex(
            fit_window.strength_line.text(), r"^L₃ × \d\.\d\d +L₂ × \d\.\d\d +\(1 = as in the region of the reference\)$"
        )
        for curve, values in (
            (fit_window.curve_w1, fit.w1), (fit_window.curve_w2, fit.w2),
            (fit_window.data_curve, fit.difference), (fit_window.fit_curve, fit.fit),
        ):
            np.testing.assert_array_equal(curve.xData, fit.x)
            np.testing.assert_array_equal(curve.yData, values)
        self.assertEqual(fit_window.split_line.value(), fit.split)

        QTest.mouseClick(fit_window.btn_save, Qt.MouseButton.LeftButton)
        points, curve = self.item("Fe_plus_p4_q6_data"), self.item("Fe_plus_p4_q6_fit")
        np.testing.assert_array_equal(points.profile.values, fit.difference)
        np.testing.assert_array_equal(curve.profile.values, fit.fit)
        self.assertEqual(points.profile.coords["z"].attrs["units"], "eV")
        record = points.profile.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual((record["operation"], record["saved"]), ("moment_pixel_fit", "measured difference"))
        self.assertEqual((record["pixel"]["p"], record["pixel"]["q"]), (4, 6))
        self.assertEqual((record["pixel"]["x"], record["pixel"]["y"], record["pixel"]["x_units"]), (2.0, 3.0, "µm"))
        self.assertEqual(record["moments"]["spin"], fit.values["spin"])
        self.assertEqual(len(record["fit_maps"]), 6)

        # The same in the experiment opened again, from what the maps keep.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "moments.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertTrue(self.window.open_experiment_file(path))
        self.assertEqual(self.window.moment_fit_windows, [])
        kept = self.item("Fe_plus_p4_q6_fit").profile.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual(kept["moments"], record["moments"])
        again = self.inspect_on(self.item("m_orb_error").item_id)
        self.move(again, 6, 4)
        self.assertEqual(self.boxes, [])
        self.assertEqual(again.fit.values, fit.values)
        self.assertEqual(again.fit.errors, fit.errors)
        np.testing.assert_array_equal(again.fit.fit, fit.fit)

    def test_closing_goes_both_ways(self) -> None:
        self.load()
        map_id = self.make(self.rules())["m_spin_eff"].item_id
        fit_window = self.inspect_on(map_id)
        display, cursor = fit_window.display, fit_window.display._info_cursor
        self.window.inspect_moment_maps()  # again: the same window
        self.assertIs(self.shown_fit(), fit_window)
        fit_window.close()
        self.app.processEvents()
        self.assertFalse(cursor.is_shown())
        self.assertEqual(self.window.moment_fit_windows, [])
        self.inspect_on(map_id)
        cursor.cursors.strip.btn_close.click()
        self.app.processEvents()
        self.assertEqual(self.window.moment_fit_windows, [])
        self.inspect_on(map_id)
        display.close()
        self.app.processEvents()
        self.assertEqual(self.window.moment_fit_windows, [])
        self.assertEqual(self.boxes, [])

    def test_one_pixel_on_a_binned_map_and_on_w1_and_w2(self) -> None:
        # w2 from high to low energy, and stored with x the other way.
        self.load(second=iron_stack(-1.0, "Fe_minus", falling=True, flipped=True))
        made = self.make(self.rules(), binning=3)
        spin = made["m_spin_eff"]
        self.assertEqual(spin.stack.shape2d, (4, 5))
        np.testing.assert_allclose(spin.stack.data[0, 0], ex.Truth.SPIN * SHARE[0, 1:15:3], atol=0.05)
        on_map = self.inspect_on(spin.item_id)
        value = self.move(on_map, 2, 3)["value"]
        self.assertEqual((on_map.row, on_map.column), (2, 3))
        self.assertAlmostEqual(on_map.fit.values["spin"], value, places=9)
        for item_id, columns in ((self.plus, (9, 10, 11)), (self.minus, (6, 5, 4))):
            on_source = self.inspect_on(item_id)
            for row, column in zip((6, 7, 8), columns):
                self.move(on_source, row, column)
                self.assertEqual((on_source.row, on_source.column), (2, 3))
                self.assertAlmostEqual(on_source.fit.values["spin"], value, places=9)
        # The last column of w1 fills no block of three.
        on_source = self.inspect_on(self.plus)
        self.move(on_source, 0, 15)
        self.assertIsNone(on_source.fit)
        self.assertIn("the binning left this edge", on_source.line.text())
        self.assertFalse(on_source.btn_save.isEnabled())
        self.move(on_source, 0, 14)
        self.assertEqual((on_source.row, on_source.column), (0, 4))
        self.assertTrue(on_source.btn_save.isEnabled())

    def test_a_scale_or_a_turn_while_it_is_open(self) -> None:
        self.load()
        spin = self.make(self.rules())["m_spin_eff"]
        fit_window = self.inspect_on(spin.item_id)
        set_scaling(self.window, spin, (0.0, 1.5), (0.0, 1.1), "nm")
        self.app.processEvents()
        value = self.move(fit_window, 7, 9)["value"]
        self.assertEqual((fit_window.row, fit_window.column), (7, 9))
        self.assertAlmostEqual(fit_window.fit.values["spin"], value, places=9)
        self.window._set_active_window(spin.item_id, fit_window.display)
        with patch("pyathina.app_image_operations.QInputDialog.getItem", return_value=("YXZ", True)):
            self.window.rotate_active_axes()
        self.assertTrue(self._wait_until(lambda: not self.window.moment_fit_windows))
        self.assertIn("its image was turned", self.window.statusBar().currentMessage())

    def cut(self, item_id: str, size: tuple[int, int], *, backup: bool = False) -> None:
        """Set Equal Lateral Dimensions with a smaller image, from the middle."""
        item = self.window.experiment.get(item_id)
        self.window._crop_to_equal_lateral_dimensions(
            [item], [item.stack.shape2d[::-1], size], "both", backup
        )
        self.app.processEvents()

    def test_given_a_scale_and_cut_while_it_is_open(self) -> None:
        """The pixels were looked up on the axes of before: another one's fit."""
        self.load()
        spin = self.make(self.rules())["m_spin_eff"]
        whole = spin.stack.data[0].copy()
        for item_id in (spin.item_id, self.plus):
            item = self.window.experiment.get(item_id)
            fit_window = self.inspect_on(item_id)
            set_scaling(self.window, item, (5.0, 12.5), (5.0, 10.5), "nm")
            self.app.processEvents()
            self.cut(item_id, (10, 8))
            self.assertEqual(item.stack.shape2d, (8, 10))
            self.move(fit_window, 1, 2)
            self.assertEqual((fit_window.row, fit_window.column), (3, 5))
            self.assertAlmostEqual(fit_window.fit.values["spin"], whole[3, 5], places=9)

    def test_a_part_that_becomes_the_whole_image_again(self) -> None:
        self.load()
        spin = self.make(self.rules())["m_spin_eff"]
        self.cut(spin.item_id, (10, 8), backup=True)
        fit_window = self.inspect_on(spin.item_id)
        value = self.move(fit_window, 1, 2)["value"]
        self.assertAlmostEqual(fit_window.fit.values["spin"], value, places=9)
        # Outside the part it showed the fit of the nearest pixel in it.
        self.window.restore_experiment_backup(spin.item_id)
        self.assertTrue(self._wait_until(lambda: not self.window.moment_fit_windows))
        self.assertIn("its image was changed", self.window.statusBar().currentMessage())

    def test_the_console_moves_the_pixels_while_it_is_open(self) -> None:
        self.load()
        spin = self.make(self.rules())["m_spin_eff"]
        fit_window = self.inspect_on(spin.item_id)
        console = self.window._console_window()
        self.window.experiment.set_current_folder(spin.parent_id)
        console.run_igor_command("Reverse/DIM=0 m_spin_eff")  # with its x
        self.app.processEvents()
        self.assertLess(spin.stack.x_coords[-1], spin.stack.x_coords[0])
        value = self.move(fit_window, 4, 3)["value"]
        self.assertEqual((fit_window.row, fit_window.column), (4, 12))
        self.assertAlmostEqual(fit_window.fit.values["spin"], value, places=9)
        # Cut there, it is found by its axes.
        console.set_mode("python")
        with console.around_line():
            console.console.push("m_spin_eff = m_spin_eff[:, 2:9, 1:]")
        self.app.processEvents()
        value = self.move(fit_window, 2, 4)["value"]
        self.assertEqual((fit_window.row, fit_window.column), (4, 10))
        self.assertAlmostEqual(fit_window.fit.values["spin"], value, places=9)
        console.run_igor_command("Rotate 5, m_spin_eff")
        self.assertTrue(self._wait_until(lambda: not self.window.moment_fit_windows))
        self.assertIn("its image was changed", self.window.statusBar().currentMessage())

    def test_a_backup_is_not_the_map_shown(self) -> None:
        self.load()
        made = self.make(self.rules())
        spin = made["m_spin_eff"]
        self.window._create_backup(spin.item_id)
        set_scaling(self.window, spin, (0.0, 15.0), (0.0, 11.0), "nm")
        self.show_in_front(self.plus)
        self.window.inspect_moment_maps_of_window()
        self.assertEqual(self.shown_fit().display.item_id, made["m_orb"].item_id)

    def test_room_for_small_numbers_beside_the_axis(self) -> None:
        self.load()
        fit_window = self.inspect_on(self.make(self.rules())["m_spin_eff"].item_id)
        axis = fit_window.plot_difference.getAxis("left")
        self.assertGreaterEqual(axis.width(), 45 + axis.label.boundingRect().height())

    # ---------------------------------------------------------- the sources
    def test_a_source_renamed_changed_or_gone(self) -> None:
        self.load()
        map_id = self.make(self.rules())["m_spin_eff"].item_id
        fit_window = self.inspect_on(map_id)
        self.window.rename_experiment_item(self.minus, "Fe at 50 K")
        self.move(fit_window, 3, 3)
        self.assertEqual(fit_window.windowTitle(), "Fit of one pixel: Fe_plus / Fe at 50 K")
        fit_window.close()

        minus = self.window.experiment.get(self.minus)
        before = minus.stack
        minus.stack = ImageStack.from_xarray(before.data_array + 1.0, name=before.name)
        self.show_in_front(map_id)
        self.window.inspect_moment_maps()
        [(title, text)] = self.boxes
        self.assertEqual(title, "Cannot inspect moment maps")
        self.assertIn("Fe at 50 K (w2) changed after these maps were made", text)
        minus.stack = before
        self.inspect_on(map_id).close()

        self.window._remove_items_now([minus])
        self.show_in_front(map_id)
        self.window.inspect_moment_maps()
        self.assertIn("w2 of these maps, Fe_minus, is no longer in this experiment", self.boxes[-1][1])
        self.assertEqual(self.window.moment_fit_windows, [])

    def test_a_chunk_of_4d_data(self) -> None:
        self.load()
        rules = self.rules()
        settings, split, spectra = rules.settings.copy(), rules.result.split, rules.spectra()
        items = [
            self.window.experiment.get(self.window.add_stack_to_experiment(iron_stack(sign, name, chunks=2)))
            for sign, name in ((1.0, "run_plus"), (-1.0, "run_minus"))
        ]
        options = MomentMapOptions(1, 0.2, ("spin",), "run maps", fitted=True)
        self.window._run_moment_maps(*items, settings, split, options, spectra=spectra)
        self.assertTrue(self._wait_until(lambda: not self.window._background_calls, 30.0))
        spin = self.item("m_spin_eff")
        record = spin.stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        self.assertEqual((record["chunks"], record["w2_chunks"]), ([0], [0]))
        value = spin.stack.data[0, 4, 5]
        fit_window = self.inspect_on(items[0].item_id)  # w1 shows what was fitted
        self.move(fit_window, 4, 5)
        self.assertAlmostEqual(fit_window.fit.values["spin"], value, places=9)
        self.window.set_item_chunk(items[0].item_id, 1)
        self.assertTrue(self._wait_until(lambda: not self.window.moment_fit_windows))
        self.assertIn("its image shows another chunk", self.window.statusBar().currentMessage())
        # From another chunk in front: on the map, with the chunk of the fit.
        self.show_in_front(items[0].item_id)
        self.window.inspect_moment_maps()
        fit_window = self.shown_fit()
        self.assertEqual(fit_window.display.item_id, spin.item_id)
        self.move(fit_window, 4, 5)
        self.assertAlmostEqual(fit_window.fit.values["spin"], value, places=9)
        self.assertEqual(self.boxes, [])

    # -------------------------------------------------------- which maps
    def test_no_fitted_maps(self) -> None:
        self.load()
        self.window.inspect_moment_maps()
        self.assertIn("no fitted moment maps in this experiment", self.boxes.pop()[1])
        rules = self.rules()
        QTest.mouseClick(rules.btn_inspect, Qt.MouseButton.LeftButton)
        self.assertIn("no fitted moment maps of w1 and w2 yet", self.boxes.pop()[1])
        made = self.make(rules, way=1)
        self.assertEqual(set(made), {"m_orb", "m_spin_eff", "m_orb_over_m_spin"})
        self.show_in_front(made["m_orb"].item_id)
        self.window.inspect_moment_maps()
        self.assertIn("every pixel was integrated by itself", self.boxes.pop()[1])
        # With a folder selected, too, as in an experiment just opened.
        tree = self.window.workspace.data_tree
        tree.setCurrentItem(tree.topLevelItem(0))
        self.assertIsNotNone(self.window.workspace.selected_folder_id())
        self.window.inspect_moment_maps()
        self.assertIn("every pixel was integrated by itself", self.boxes.pop()[1])
        self.assertEqual(self.boxes, [])

    def test_two_runs(self) -> None:
        self.load()
        rules = self.rules()
        self.make(rules, maps=("spin",))
        second = self.make(rules, binning=2, maps=("spin",))["m_spin_eff"]
        # The new folder is the selected one: its maps, without a question.
        with patch.object(QInputDialog, "getItem") as asked:
            QTest.mouseClick(rules.btn_inspect, Qt.MouseButton.LeftButton)
        asked.assert_not_called()
        self.assertEqual(self.shown_fit().display.item_id, second.item_id)
        self.shown_fit().close()
        self.show_in_front(self.plus)
        with patch.object(QInputDialog, "getItem", side_effect=lambda *args: (args[3][1], True)) as asked:
            self.window.inspect_moment_maps()
        self.assertEqual(
            asked.call_args.args[3],
            ["root/Fe_plus moment maps 2  (Fe_plus / Fe_minus, binning 2)",
             "root/Fe_plus moment maps  (Fe_plus / Fe_minus, binning 1)"],
        )
        self.assertEqual(self.shown_fit().stacks.shape, SHAPE)

    def test_in_the_menu_and_the_command_search(self) -> None:
        [menu] = [action.menu() for action in self.window.subject_menus["Analysis"].actions() if action.text() == "Magnetism"]
        entries = [action.text() for action in menu.actions()]
        self.assertEqual(entries.index("Inspect Moment Maps"), entries.index("XMCD Sum Rules…") + 1)
        entries = [command.search or Entry((command.label,)) for command in self.window._commands_to_search()]
        for words in ("fit of one pixel", "inspect moment maps", "pixel spectra"):
            found = sorted(command_search.find(words, entries).fitting, key=lambda one: (one.rank, one.more))[:3]
            names = [name for one in found for name in entries[one.index].names]
            self.assertIn("Inspect Moment Maps", names, words)

    def test_no_wider_for_a_long_name(self) -> None:
        name = "Fe_plus_" + "of_a_wide_overview_" * 12
        self.load(first=iron_stack(1.0, name))
        spin = self.make(self.rules())["m_spin_eff"]
        fit_window = self.inspect_on(spin.item_id)
        self.move(fit_window, 1, 1)
        self.assertLessEqual(fit_window.width(), 680)
        self.assertLess(fit_window.minimumSizeHint().width(), 400)
        self.assertLessEqual(fit_window.height(), 700)


if __name__ == "__main__":
    unittest.main()
