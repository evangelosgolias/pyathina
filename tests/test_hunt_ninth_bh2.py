"""The ninth hunt, reader BH: curves, lines and areas of images whose axes
are in other units, what Compare says of a path that gives nothing, and a
profile whose area is off the image."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtWidgets import QDialog, QMessageBox

from pyathina.analysis import geometry_in_units, points_in_units
from pyathina.experiment import SAVED_XPS_PROFILE_METADATA_KEY
from pyathina.formatting import in_units
from pyathina.models import ImageStack
from pyathina.profile_operations import FormulaDialog, on_same_points
from tests.main_window_case import MainWindowTestCase
from tests.test_hunt_ninth_bc import ProfileWindowCase


class UnitTests(unittest.TestCase):
    def test_units_of_one_quantity_are_converted_by_powers_of_ten(self) -> None:
        for value, unit, wanted, expected in (
            (3500.0, "nm", "µm", 3.5), (3.5, "\u00b5m", "nm", 3500.0),  # both spellings of µ
            (3.5, "\u03bcm", "um", 3.5), (2.0, "mm", "m", 0.002), (12.0, "\u212b", "pm", 1200.0),
            (15.0, "Å", "nm", 1.5), (0.7, "keV", "eV", 700.0), (250.0, "meV", "eV", 0.25),
            (3.0, "ns", "ps", 3000.0), (1.0, "fs", "s", 1e-15), (4.0, "ms", "us", 4000.0),
        ):
            with self.subTest(unit=unit, wanted=wanted):
                self.assertEqual(float(in_units(value, unit, wanted)), expected)

    def test_one_unit_is_left_alone_and_other_quantities_are_not_converted(self) -> None:
        values = np.array([0.1, 0.30000000000000004])
        for unit, wanted in (("µm", "µm"), ("", ""), ("arb.", "arb."), ("deg", "°"), ("px", "pixel")):
            self.assertIs(in_units(values, unit, wanted), values)
        for unit, wanted in (("µm", "eV"), ("px", "µm"), ("eV", ""), ("", "nm"), ("1/Å", "1/nm"), ("s", "m")):
            self.assertIsNone(in_units(values, unit, wanted))

    def test_an_area_goes_to_its_place_on_the_other_axes(self) -> None:
        array = ImageStack(np.zeros((1, 4, 5)), name="a").data_array
        array.coords["x"].attrs["units"] = "nm"
        array.coords["y"].attrs["units"] = "eV"
        stack = ImageStack.from_xarray(array, name="a")
        units = {"x": "µm", "y": "keV"}
        self.assertEqual(points_in_units(((1.0, 2.0), (3.0, 4.0)), units, stack), ((1000.0, 2000.0), (3000.0, 4000.0)))
        area = {"type": "ellipse", "bounds": (1.0, 2.0, 0.5, 0.25)}
        self.assertEqual(geometry_in_units(area, units, stack)["bounds"], (1000.0, 2000.0, 500.0, 250.0))
        self.assertEqual(geometry_in_units(area, None, stack), area)  # its unit was not kept
        self.assertEqual(geometry_in_units({"type": "point", "point": (1.0, 2.0)}, units, stack)["point"], (1000.0, 2000.0))
        with self.assertRaisesRegex(ValueError, "in px, this image in nm"):
            geometry_in_units(area, {"x": "px", "y": "px"}, stack)

    def test_converted_points_fall_on_the_own_ones(self) -> None:
        own = np.array([0.0, 0.1, 0.2, 0.30000000000000004])
        np.testing.assert_array_equal(on_same_points(np.array([0.3, 0.15, 0.0, 0.5]), own), [own[3], 0.15, 0.0, 0.5])


class OtherUnitsCase(ProfileWindowCase):
    """The same picture, a value 10 (column + 1), 0.1 µm per pixel, in µm,
    in nm and in pixels."""

    def _picture(self, name: str, unit: str, *, layers: int = 1, z_unit: str = "eV", z_scale: float = 1.0):
        step = {"µm": 0.1, "nm": 100.0, "px": 1.0}[unit]
        data = np.broadcast_to(10.0 * np.arange(1.0, 21.0), (layers, 12, 20)) + np.arange(layers)[:, None, None]
        array = ImageStack(data, name=name).data_array.assign_coords(
            x=("x", step * np.arange(20.0), {"units": unit, "long_name": "x"}),
            y=("y", step * np.arange(12.0), {"units": unit, "long_name": "y"}),
            z=("z", z_scale * (700.0 + np.arange(layers)), {"units": z_unit, "long_name": "Energy"}),
        )
        item_id = self.window.add_stack_to_experiment(ImageStack.from_xarray(array, name=name))
        self.window.display_experiment_item(item_id)
        return item_id, self.window.stack_display_windows[item_id]

    def _line(self, display, step: float):
        """The line profile of columns 2 to 12 of row 5."""
        self._draw_line(display, (2 * step, 5 * step), (12 * step, 5 * step))
        self.window._set_active_window(display.item_id, display)
        self.window.plot_line_profile(source_display=display)
        return self.window.line_profile_window

    def _saved_line(self, display, step: float):
        self._line(display, step)
        before = set(self._names())
        self.window.save_line_profile()
        return next(item for item in self.window.experiment.items() if item.name not in before)

    def _calculate(self, window, expression: str = ""):
        """The result of w1 / w2, or of ``expression``; None and the message
        when it is refused."""
        self.window._set_1d_operations_target(window)
        bar = self.window.one_d_operations.operations_bar
        before = {item.item_id for item in self.window.experiment.items()}
        with (
            patch.object(FormulaDialog, "exec", return_value=QDialog.DialogCode.Accepted),
            patch.object(QMessageBox, "warning") as warning,
        ):
            if expression:
                bar._show_formula_dialog(expression=expression)
            else:
                bar.normalize_to_profile()
        new = [item for item in self.window.experiment.items() if item.item_id not in before]
        return (new[0].profile.values if new else None), " ".join(str(call.args[2]) for call in warning.call_args_list)


class DroppedCurveTests(OtherUnitsCase):
    """BH2: a curve dropped on a graph kept its raw x numbers."""

    def setUp(self) -> None:
        super().setUp()
        _id, self.nm_display = self._picture("in_nm", "nm")
        self.nm = self._saved_line(self.nm_display, 100.0)
        _id, self.um_display = self._picture("in_um", "µm")

    def test_a_curve_in_nm_is_on_the_axis_in_um(self) -> None:
        live = self._line(self.um_display, 0.1)
        self.window.save_line_profile()
        saved = self.window.display_saved_profile(self.window.experiment.items()[-1])
        for graph in (live, saved):
            self.window._add_dropped_profiles(graph, [self.nm.item_id])
            entry = graph._dropped_profiles[0]
            np.testing.assert_allclose(entry["x"], 0.1 * np.arange(11), atol=1e-12)
            np.testing.assert_array_equal(entry["curve"].getOriginalDataset()[0], entry["x"])
            ratio, _said = self._calculate(graph)
            np.testing.assert_allclose(ratio, np.ones(11))  # no NaN at the ends
        header, *rows = live.profile_values_text().splitlines()
        self.assertEqual(header, f"distance (µm)\tSignal\t{self.nm.name} distance (µm)\t{self.nm.name}")
        self.assertAlmostEqual(float(rows[-1].split("\t")[2]), 1.0)

    def test_it_follows_a_rescaling_of_either_axis(self) -> None:
        um = self._saved_line(self.um_display, 0.1)
        graph = self.window.display_saved_profile(um)
        self.window._add_dropped_profiles(graph, [self.nm.item_id])
        x_of = lambda: graph._dropped_profiles[0]["x"][-1]
        label = lambda: graph.plot_widget.getAxis("bottom").labelText
        self._console(f'SetScale/P x 0,100,"nm", {um.name}')
        self.assertEqual((label(), graph._x[-1]), ("distance (nm)", 1000.0))
        self.assertAlmostEqual(x_of(), 1000.0)
        self._console(f'SetScale/P x 0,0.1,"µm", {um.name}')
        self.assertEqual(label(), "distance (µm)")
        self.assertAlmostEqual(x_of(), 1.0)
        self._console(f'SetScale/P x 0,0.0001,"mm", {self.nm.name}')
        self.assertAlmostEqual(x_of(), 1.0)
        np.testing.assert_allclose(self._calculate(graph)[0], np.ones(11))
        # The live profile of an image that is rescaled: µm to nm.
        live = self._line(self.um_display, 0.1)
        self.window._add_dropped_profiles(live, [self.nm.item_id])
        self._console('SetScale/P x 0,100,"nm", in_um')
        self._console('SetScale/P y 0,100,"nm", in_um')
        self.assertEqual(live.own_x_unit(), "nm")
        self.assertAlmostEqual(live._dropped_profiles[0]["x"][-1], 1000.0)

    def test_set_dataset_scaling_says_when_the_units_are_apart(self) -> None:
        um = self._saved_line(self.um_display, 0.1)
        graph = self.window.display_saved_profile(um)
        self.window._add_dropped_profiles(graph, [self.nm.item_id])

        def set_unit(unit):
            dialog = SimpleNamespace(
                exec=lambda: QDialog.DialogCode.Accepted,
                deleteLater=lambda: None,
                scaling=lambda: ({"distance": None}, {"distance": "distance"}, {"distance": unit}),
            )
            with patch("pyathina.app_scaling.DatasetScalingDialog", return_value=dialog):
                self.window.set_item_scaling(um.item_id)

        set_unit("eV")
        self.assertIn("its x axis is in nm, the graph's in eV", self.window.statusBar().currentMessage())
        np.testing.assert_allclose(graph._dropped_profiles[0]["x"], 100.0 * np.arange(11.0))
        set_unit("mm")  # its numbers stay: 0 to 1, in mm now
        self.assertNotIn("its x axis", self.window.statusBar().currentMessage())
        np.testing.assert_allclose(graph._dropped_profiles[0]["x"], 1e-4 * np.arange(11.0), atol=1e-15)

    def test_a_curve_in_another_quantity_is_named_and_refused(self) -> None:
        _id, px_display = self._picture("in_px", "px")
        px = self._saved_line(px_display, 1.0)
        live = self._line(self.um_display, 0.1)
        self.window._add_dropped_profiles(live, [px.item_id])
        np.testing.assert_allclose(live._dropped_profiles[0]["x"], np.arange(11.0))  # as before
        self.assertIn("its x axis is in px, the graph's in µm", self.window.statusBar().currentMessage())
        for expression in ("", "w1 - w2"):
            result, said = self._calculate(live, expression)
            self.assertIsNone(result)
            self.assertIn("in px, the graph's in µm", said)
        np.testing.assert_allclose(self._calculate(live, "w1 * 2")[0], 20.0 * np.arange(3.0, 14.0))
        self.window._add_dropped_profiles(live, [self.nm.item_id])  # w3 can be used
        np.testing.assert_allclose(self._calculate(live, "w1 / w3")[0], np.ones(11))
        self.assertIn(f"{px.name} x (px)", live.profile_values_text().splitlines()[0])

    def test_a_curve_without_a_unit_is_taken_in_the_graphs(self) -> None:
        # A spectrum from a text file often has none; w1/w2 by the numbers.
        def curve(name, unit, scale=1.0, shift=0.0):
            values = xr.DataArray(
                np.array([1.0, 2.0, 4.0]), dims=("energy",),
                coords={"energy": ("energy", scale * np.array([700.0, 701.0, 702.0]) + shift, {"units": unit})},
            )
            return self.window.experiment.add_profile(values, name=name, kind="spectrum").item_id

        said = lambda: self.window.statusBar().currentMessage()
        for unit in ("", "index"):
            with self.subTest(unit=unit):
                graph = self.window.display_saved_profile(self.window.experiment.get(curve("spectrum", "eV")))
                self.window._add_dropped_profiles(graph, [curve("kilo", "keV", 1e-3)])
                self.assertNotIn("unit", said())
                self.window._add_dropped_profiles(graph, [curve("bare", unit, shift=0.5)])
                self.assertIn("has no unit; taken in the graph's (eV)", said())
                np.testing.assert_allclose(self._calculate(graph)[0], np.ones(3))
                np.testing.assert_array_equal(graph._dropped_profiles[1]["x"], (700.5, 701.5, 702.5))
                # Half way: nothing before 700.5, then 1.5 and 3.
                result, warned = self._calculate(graph, "w1 / w3")
                np.testing.assert_array_equal(result, (np.nan, 2.0 / 1.5, 4.0 / 3.0))
                self.assertEqual(warned, "")
                self.assertNotIn(" x (", graph.profile_values_text().splitlines()[0])  # no column apart
                # The other way round, and none on either.
                graph = self.window.display_saved_profile(self.window.experiment.get(curve("spectrum", unit)))
                self.window._add_dropped_profiles(graph, [curve("volts", "eV")])
                self.assertIn("in eV, the graph's has no unit", said())
                np.testing.assert_array_equal(self._calculate(graph)[0], np.ones(3))
                graph = self.window.display_saved_profile(self.window.experiment.get(curve("spectrum", unit)))
                self.window._add_dropped_profiles(graph, [curve("bare", "")])
                self.assertNotIn("unit", said())
                np.testing.assert_array_equal(self._calculate(graph)[0], np.ones(3))

    def test_a_unit_the_program_does_not_know_goes_only_with_itself(self) -> None:
        def curve(name, unit):
            values = xr.DataArray(np.array([1.0, 2.0]), dims=("k",), coords={"k": ("k", np.arange(2.0), {"units": unit})})
            return self.window.experiment.add_profile(values, name=name, kind="spectrum").item_id

        graph = self.window.display_saved_profile(self.window.experiment.get(curve("first", "1/Å")))
        self.window._add_dropped_profiles(graph, [curve("same", "1/Å"), curve("other", "1/nm")])
        np.testing.assert_array_equal(self._calculate(graph)[0], np.ones(2))
        self.assertIsNone(self._calculate(graph, "w1 / w3")[0])

    def test_a_scale_set_by_hand_takes_curves_in_other_units_of_its_length(self) -> None:
        # Pixels that Scale makes 0.1 µm each; the curve in nm is a real length.
        _id, px_display = self._picture("in_px", "px")
        live = self._line(px_display, 1.0)
        self.window._add_dropped_profiles(live, [self.nm.item_id])
        self.assertIsNotNone(live._dropped_profiles[0]["unlike"])
        live.scale_to_line_length(1.0, "µm")
        np.testing.assert_allclose(live._dropped_profiles[0]["x"], np.arange(11.0))
        np.testing.assert_allclose(self._calculate(live)[0], np.ones(11))
        live.reset_scale()
        np.testing.assert_allclose(live._dropped_profiles[0]["x"], 100.0 * np.arange(11.0))

    def test_after_save_and_open(self) -> None:
        um = self._saved_line(self.um_display, 0.1)
        self.window._add_dropped_profiles(self.window.display_saved_profile(um), [self.nm.item_id])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "units.h5"
            self.window.save_experiment_file(path)
            self.window.open_experiment_file(path)
            self.app.processEvents()
            graph = next(iter(self.window.saved_profile_windows.values()))
            np.testing.assert_allclose(graph._dropped_profiles[0]["x"], 0.1 * np.arange(11), atol=1e-12)
            np.testing.assert_allclose(self._calculate(graph)[0], np.ones(11))


class PlaceInOtherUnitsTests(OtherUnitsCase):
    """BH3: Compare and saved parameters took the place of an area or line in
    µm for one in pixels or nm."""

    AREA = (0.42, 0.22, 0.16, 0.16)  # touches columns 4 to 6: 50, 60, 70 (+ layer)

    def setUp(self) -> None:
        super().setUp()
        _id, self.px_display = self._picture("in_px", "px", layers=3)
        _id, self.nm_display = self._picture("in_nm", "nm", layers=3, z_unit="keV", z_scale=1e-3)
        self.um, self.um_display = self._picture("in_um", "µm", layers=3)

    def test_compare_goes_to_the_same_place_or_says_why_not(self) -> None:
        z_profile = self._z_profile(self.um, self.um_display, self.AREA)
        np.testing.assert_allclose(z_profile._y, (60.0, 61.0, 62.0))
        line = self._line(self.um_display, 0.1)
        for window, expected in ((z_profile, (60.0, 61.0, 62.0)), (line, 10.0 * np.arange(3.0, 14.0))):
            self._compare(window, self.nm_display.item_id)
            np.testing.assert_allclose(window._comparison_y, expected)
            np.testing.assert_allclose(window._comparison_x, window._x)  # keV on eV, nm on µm
            np.testing.assert_allclose(self._calculate(window)[0], np.ones(len(expected)))
            window.edit_compare_path.setText("root/in_px")
            window.edit_compare_path.editingFinished.emit()
            self.assertEqual(window._comparison_y.size, 0)
            self.assertIn("in µm, this image in px", self.window.statusBar().currentMessage())

    def test_compare_of_an_xps_profile(self) -> None:
        # _xps_profile draws in pixels: 0 to 10, 1 eV/px, its middle at STV.
        xps = self._xps_profile(self.px_display.item_id, self.px_display)
        self._compare(xps, self.nm_display.item_id)
        self.assertEqual(xps._comparison_y.size, 0)
        array = self.px_display.stack.data_array.copy(deep=True)
        for axis in "xy":  # µm, 1 per pixel; then the same in nm
            array.coords[axis].attrs["units"] = "µm"
        same = self.window.add_stack_to_experiment(ImageStack.from_xarray(array, name="one_um"))
        self.window.display_experiment_item(same)
        other = array.assign_coords({axis: (axis, 1000.0 * array[axis].values, {"units": "nm"}) for axis in "xy"})
        nm = self.window.add_stack_to_experiment(ImageStack.from_xarray(other, name="thousand_nm"))
        xps = self._xps_profile(same, self.window.stack_display_windows[same])
        scale = xps.xps_scale()
        self._compare(xps, nm)
        np.testing.assert_allclose(xps._comparison_y, xps._y)
        np.testing.assert_allclose(xps._comparison_x, xps._x)
        self.assertEqual(xps.xps_scale(), scale)  # the window's own stays in µm

    def test_compare_of_energies_without_a_unit_or_in_another_quantity(self) -> None:
        z_profile = self._z_profile(self.um, self.um_display, self.AREA)
        bare, _display = self._picture("bare", "µm", layers=3, z_unit="")
        self._compare(z_profile, bare)
        np.testing.assert_allclose(z_profile._comparison_y, (60.0, 61.0, 62.0))
        self.assertIn("has no unit; taken in the graph's (eV)", self.window.statusBar().currentMessage())
        np.testing.assert_allclose(self._calculate(z_profile)[0], np.ones(3))
        seconds, _display = self._picture("seconds", "µm", layers=3, z_unit="s")
        z_profile.edit_compare_path.setText("root/seconds")
        z_profile.edit_compare_path.editingFinished.emit()
        self.assertIn("in s, the graph's in eV", self.window.statusBar().currentMessage())
        self.assertIsNone(self._calculate(z_profile)[0])
        z_profile.set_z_display_scale(start=0.0, step=1.0)  # by hand: layer by layer
        np.testing.assert_allclose(self._calculate(z_profile)[0], np.ones(3))

    def test_restore_saved_parameters(self) -> None:
        z_profile = self._z_profile(self.um, self.um_display, self.AREA)
        self.window.save_z_profile_parameters()
        self._line(self.um_display, 0.1)
        self.window.save_line_profile_parameters()
        self.window._set_active_window(self.nm_display.item_id, self.nm_display)
        self.window.restore_z_profile_parameters()
        np.testing.assert_allclose(self.nm_display.viewer.get_roi_bounds(), 1000.0 * np.array(self.AREA))
        np.testing.assert_allclose(z_profile._y, (60.0, 61.0, 62.0))
        self.window.restore_line_profile_parameters()
        np.testing.assert_allclose(self.window.line_profile_window._y, 10.0 * np.arange(3.0, 14.0))
        self.window._set_active_window(self.px_display.item_id, self.px_display)
        for restore in (self.window.restore_z_profile_parameters, self.window.restore_line_profile_parameters):
            restore()
            self.assertIn("not restored on in_px", self.window.statusBar().currentMessage())
        self.assertFalse(self.px_display.viewer.has_roi())
        self.assertFalse(self.px_display.viewer.has_line_profile_roi())

    def test_xps_profiles_from_saved_settings(self) -> None:
        images = {}
        for unit, step in (("µm", 1.0), ("nm", 1000.0), ("px", 1.0)):
            array = ImageStack(np.broadcast_to(10.0 * np.arange(1.0, 21.0), (1, 12, 20)).copy(), name=unit).data_array
            array = array.assign_coords({axis: (axis, step * np.arange(size), {"units": unit}) for axis, size in (("x", 20.0), ("y", 12.0))})
            images[unit] = self.window.add_stack_to_experiment(ImageStack.from_xarray(array, name={"µm": "m_um", "nm": "m_nm", "px": "m_px"}[unit]))
        self.window.display_experiment_item(images["µm"])
        xps = self._xps_profile(images["µm"], self.window.stack_display_windows[images["µm"]])
        self.window.save_xps_profile_parameters(xps)
        saved = self.window.experiment.metadata[SAVED_XPS_PROFILE_METADATA_KEY]
        self.assertEqual(saved["axis_units"], {"x": "µm", "y": "µm"})
        with patch.object(QMessageBox, "information") as information:
            made = self.window.xps_profiles_from_saved_settings(list(images.values()))
        um, nm = (self.window.experiment.get(item_id).profile for item_id in made)
        np.testing.assert_allclose(um.values, 10.0 * np.arange(1.0, 12.0))  # columns 0 to 10
        np.testing.assert_allclose(nm.values, um.values)
        np.testing.assert_allclose(nm[nm.dims[0]].values, um[um.dims[0]].values)
        self.assertIn("m_px: the line or area is in µm, this image in px", information.call_args.args[2])
        # Restore on the image in nm, and on the one in pixels.
        self.window.display_experiment_item(images["nm"])
        self.window._set_active_window(images["nm"])
        self.window.restore_xps_profile_parameters()
        restored = self.window.xps_profile_windows[images["nm"]]
        self.assertEqual(restored.xps_scale().high_ke_xy, (10000.0, 5000.0))
        np.testing.assert_allclose(restored._y, um.values)
        self.window.display_experiment_item(images["px"])
        self.window._set_active_window(images["px"])
        self.window.restore_xps_profile_parameters()
        self.assertNotIn(images["px"], self.window.xps_profile_windows)
        # An image without a unit takes the line by its numbers, and it is said.
        array = self.window.experiment.get(images["px"]).stack.data_array.copy(deep=True)
        for axis in "xy":
            array.coords[axis].attrs["units"] = ""
        bare = self.window.add_stack_to_experiment(ImageStack.from_xarray(array, name="m_bare"))
        made, = self.window.xps_profiles_from_saved_settings([bare])
        np.testing.assert_array_equal(self.window.experiment.get(made).profile.values, um.values)
        self.assertIn("in µm, this image has no unit", self.window.statusBar().currentMessage())
        self.window.display_experiment_item(bare)
        self.window._set_active_window(bare)
        self.window.restore_xps_profile_parameters()
        np.testing.assert_array_equal(self.window.xps_profile_windows[bare]._y, um.values)
        self.assertIn("this image has no unit", self.window.statusBar().currentMessage())
        self._compare(xps, bare)
        np.testing.assert_array_equal(xps._comparison_y, xps._y)
        self.assertIn("this image has no unit", self.window.statusBar().currentMessage())
        # Kept by an earlier version, without the unit: as they are.
        del saved["axis_units"]
        made, = self.window.xps_profiles_from_saved_settings([images["px"]])
        np.testing.assert_allclose(self.window.experiment.get(made).profile.values, um.values)


class ComparePathTests(ProfileWindowCase):
    """BH10: a wrong path, or a curve's, gave nothing and no word."""

    def test_the_status_bar_says_why_there_is_no_curve(self) -> None:
        item_id, display = self._image(np.ones((3, 12, 14)), "A")
        z_profile = self._z_profile(item_id, display)
        self.window.save_z_profile()
        self.window.notify("")
        self._compare(z_profile, self.window.experiment.items()[-1].item_id)
        self.assertIn("is a curve", self.window.statusBar().currentMessage())
        self._draw_line(display, (1.0, 5.0), (9.0, 5.0))
        self.window.plot_line_profile(source_display=display)
        for window in (z_profile, self.window.line_profile_window, self._xps_profile(item_id, display)):
            self.window.notify("")
            window.edit_compare_path.setText("root/nothing_here")
            window.chk_compare_profile.setChecked(True)
            window.edit_compare_path.editingFinished.emit()
            self.assertIn("there is no dataset root/nothing_here", self.window.statusBar().currentMessage())
        # Not again at every move of the area; at Return it is.
        self.window.notify("")
        display.viewer.set_selection_geometry({"type": "rectangle", "bounds": (3.0, 2.0, 4.0, 4.0)})
        self.assertNotIn("Compare", self.window.statusBar().currentMessage())
        z_profile.edit_compare_path.editingFinished.emit()
        self.assertIn("there is no dataset", self.window.statusBar().currentMessage())


class AreaOffTheImageTests(ProfileWindowCase):
    """A z or t profile whose area was no longer on the image went on showing
    the old curve; a line there has no values."""

    def test_after_rotate_axes(self) -> None:
        layers = np.arange(1.0, 4.0)[:, None, None] * np.ones((3, 12, 14))
        item_id, display = self._image(layers, "A", z=(700.0, 701.0, 702.0))
        z_profile = self._z_profile(item_id, display)
        np.testing.assert_allclose(z_profile._y, (1.0, 2.0, 3.0))
        with patch("PyQt6.QtWidgets.QInputDialog.getItem", return_value=("XZY", True)):
            self.window.rotate_active_axes()
        self.app.processEvents()
        stack = self.window.experiment.get(item_id).stack
        self.assertEqual(z_profile._y.size, stack.n_images)
        self.assertTrue(np.isnan(z_profile._y).all())

    def test_moved_off_and_back(self) -> None:
        item_id, display = self._4d_image("run")
        z_profile = self._z_profile(item_id, display)
        self.window.plot_t_profile(source_display=display)
        t_profile = self.window.t_profile_window
        area = lambda x: display.viewer.set_selection_geometry({"type": "rectangle", "bounds": (x, 2.0, 4.0, 4.0)})
        area(200.0)
        self.assertTrue(np.isnan(z_profile._y).all())
        self.assertTrue(np.isnan(t_profile._y).all())
        self.assertIn("off the image", self.window.statusBar().currentMessage())
        area(3.0)
        np.testing.assert_allclose(z_profile._y, np.arange(4.0))
        np.testing.assert_allclose(t_profile._y, (0.0, 100.0, 200.0))


if __name__ == "__main__":
    unittest.main()
