"""The eleventh search for bugs, the console: its Igor Pro emulation and its
Python mode. Expected values are worked out by hand or with plain numpy."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr

from pyathina.image_operations import SAVED_DRIFT_METADATA_KEY
from pyathina.xpsprofile import start_voltage_from_metadata
from tests.test_wave_console import _ConsoleCase


class _Console(_ConsoleCase):
    def add(self, name: str, values, *, units: dict | None = None, **axes) -> np.ndarray:
        """A dataset of ``values`` (z, y, x; 2D: one image), with its axes."""
        values = np.asarray(values)
        dims = {1: ("x",), 4: ("t", "z", "y", "x")}.get(values.ndim, ("z", "y", "x"))
        if values.ndim == 2:
            values = values[np.newaxis]
        coords = {
            dim: xr.DataArray(
                np.asarray(axes.get(dim, np.arange(size)), dtype=np.float64), dims=(dim,),
                attrs={"units": (units or {}).get(dim, "")},
            )
            for dim, size in zip(dims, values.shape)
        }
        self.session.add(xr.DataArray(values, dims=dims, coords=coords), name=name, kind="test", operation="test")
        return values

    def add_spectra(self, name: str) -> None:
        """Three layers, each with its start voltage and its drift."""
        self.add(name, np.arange(60.0).reshape(3, 4, 5), z=[700, 701, 702])
        attrs = self.item(name).stack.data_array.attrs
        attrs["user_metadata"] = {"STV": {"value": [10.0, 11.0, 12.0], "units": "V"}}
        attrs[SAVED_DRIFT_METADATA_KEY] = {"shifts_yx": [[0, 0], [1, 1], [2, 2]], "source_shape": [3, 4, 5]}

    def of_the_layers(self, name: str) -> tuple[list, list]:
        """(start voltage, drift) of every layer, as the XPS profile and
        Apply saved read them."""
        attrs, count = self.data(name).attrs, self.data(name).sizes["z"]
        voltages = [start_voltage_from_metadata(attrs, (layer, count)) for layer in range(count)]
        return voltages, [shift[0] for shift in attrs[SAVED_DRIFT_METADATA_KEY]["shifts_yx"]]

    def data(self, name: str) -> xr.DataArray:
        item = self.item(name)
        return item.full_stack.data_array if item.full_stack is not None else item.profile


class IgorConsoleTests(_Console):
    mode = "igor"

    def test_an_average_filter_keeps_a_nan_to_its_surroundings(self) -> None:
        image = np.arange(80.0).reshape(8, 10) ** 1.5
        plain = image.copy()
        image[2, 3] = np.nan
        image[6, 8] = np.inf
        self.add("img", image)
        for size in (3, 4, 5):
            before = size // 2
            padded = np.pad(image, (before, size - 1 - before), mode="edge")
            expected = np.array(
                [[padded[y : y + size, x : x + size].mean() for x in range(10)] for y in range(8)]
            )
            self.assertEqual("", self.run_lines(f"Duplicate/O img, res; MatrixFilter/N={size} avg res"))
            np.testing.assert_allclose(self.wave("res")[0], expected, rtol=1e-12)
        # Far from both, as without them.
        self.add("plain", plain)
        self.run_lines("MatrixFilter/N=3 avg plain; Duplicate/O img, res; MatrixFilter/N=3 avg res")
        np.testing.assert_allclose(self.wave("res")[0, :, :2], self.wave("plain")[0, :, :2], rtol=1e-12)
        self.assertEqual(9, np.count_nonzero(np.isnan(self.wave("res"))))


    def test_an_image_transposed_or_transformed_keeps_its_photon_energy(self) -> None:
        image = np.arange(24.0).reshape(4, 6) ** 0.5
        for energy, name in ((707.5, "low"), (720.25, "high")):
            self.add(name, image, z=[energy], x=np.arange(6) * 0.5, units={"z": "eV", "x": "µm", "y": "µm"})
        self.assertEqual("", self.run_lines("MatrixTranspose low; FFT high; IFFT high"))
        for energy, name in ((707.5, "low"), (720.25, "high")):
            z = self.data(name).coords["z"]
            self.assertEqual(([energy], "eV"), (z.values.tolist(), z.attrs["units"]))
        np.testing.assert_allclose(self.wave("low")[0], image.T)
        np.testing.assert_allclose(self.wave("high")[0], image, atol=1e-12)
        # So a stack of them has the energies (of images of one size).
        self.run_lines("MatrixTranspose low; Concatenate/O {low, high}, both")
        self.assertEqual([707.5, 720.25], self.data("both").coords["z"].values.tolist())


    def test_a_part_of_a_stack_has_the_metadata_of_its_layers(self) -> None:
        self.add_spectra("spectra")
        self.assertEqual("", self.run_lines("last = spectra[][][2]; two = spectra[][][1,2]"))
        self.assertEqual(([12.0], [2]), self.of_the_layers("last"))
        self.assertEqual(([11.0, 12.0], [1, 2]), self.of_the_layers("two"))

    def test_concatenated_images_keep_the_values_recorded_with_each(self) -> None:
        for name, voltage in (("one", 10.0), ("two", 11.0)):
            self.add(name, np.zeros((4, 5)), z=[700.0 + voltage], units={"z": "eV"})
            self.item(name).stack.data_array.attrs["user_metadata"] = {
                "STV": {"value": voltage, "units": "V"}, "Aperture": {"value": 40.0, "units": "µm"},
            }
        self.add_spectra("three")

        def voltages(name: str) -> list:
            data = self.data(name)
            count = data.sizes["z"]
            return [start_voltage_from_metadata(data.attrs, (layer, count)) for layer in range(count)]

        self.assertEqual(
            "", self.run_lines("Concatenate {one, two}, pair", "Concatenate {three, one}, four", "Concatenate {two}, four")
        )
        self.assertEqual([10.0, 11.0], voltages("pair"))
        self.assertEqual([10.0, 11.0, 12.0, 10.0, 11.0], voltages("four"))
        # What all have alike stays one value, and the sources keep theirs.
        self.assertEqual({"value": 40.0, "units": "µm"}, self.data("pair").attrs["user_metadata"]["Aperture"])
        self.assertEqual([10.0], voltages("one"))
        # An image without any, first: the others keep theirs.
        self.add("bare", np.zeros((4, 5)))
        self.assertEqual("", self.run_lines("Concatenate {bare, two}, late"))
        self.assertEqual([None, 11.0], voltages("late"))

    def test_levels_and_peaks_of_an_image_are_at_an_x(self) -> None:
        # The image as one dimension, as WaveStats and /R=(x1,x2) take it:
        # point n is at x = 2 + 0.5 n.
        self.add("img", np.arange(40.0).reshape(4, 10), x=2 + 0.5 * np.arange(10))
        self.assertEqual(
            ["5.625", "7.25", "7", "W_FindLevels[0]= {5.625}", "21.5"],
            self.printed(
                "FindLevel/Q/R=(4, 9) img, 7.25; Print V_LevelX",
                "FindLevel/Q/P/R=(4, 9) img, 7.25; Print V_LevelX",
                "FindLevel/Q/R=(9, 4) img, 10; Print V_LevelX",
                "FindLevels/Q img, 7.25; Print W_FindLevels",
                "WaveStats/Q img; Print V_maxloc",
            ),
        )
        # A peak at point 20, as wide as on the same line: in x half as many.
        self.run_lines("img = exp(-((p + 10*q - 20)/4)^2); FindPeak/Q img")
        place, width = (self.console.igor.get_variable(name) for name in ("V_PeakLoc", "V_PeakWidth"))
        self.assertAlmostEqual(12.0, place, places=9)
        self.assertAlmostEqual(np.sqrt(2) * 4 / 2, width, delta=0.1)
        # /T: the second search starts 1.5 in x, three points, beyond the first.
        self.run_lines(
            "Make/O/N=(10,2) steps = 0; SetScale/P x 0, 0.5, steps; steps[5][0] = 1; steps[7,*][0] = 1; steps[][1] = 1",
            "FindLevel/Q/T=1.5 steps, 0.5",
        )
        self.assertAlmostEqual((4.5 + 6.5) / 2 / 2, self.console.igor.get_variable("V_LevelX"))

    def test_a_transform_says_that_the_steps_are_uneven(self) -> None:
        self.add("even", np.arange(8.0) % 3, x=700 + 0.1 * np.arange(8))
        self.add("scan", np.arange(8.0) % 3, x=[0, 1, 2, 3, 3.5, 4, 4.5, 5])
        self.add("stack", np.zeros((4, 3, 2)), z=[700, 701, 703, 704])
        self.assertEqual("", self.run_lines("FFT/DEST=spectrum even"))
        self.assertIn(
            "note: the x steps of 'scan' are uneven (0.5 to 1); FFT takes them all as the first, 1",
            self.run_lines("FFT/DEST=spectrum scan"),
        )
        printed = self.run_lines("FFT/DEST=spectrum stack")
        self.assertIn("the z steps of 'stack' are uneven (1 to 2)", printed)
        self.assertEqual(1, printed.count("note"))

    def test_a_dimension_cut_to_one_point_keeps_its_step(self) -> None:
        self.add("line", np.arange(10.0), x=700 + 0.1 * np.arange(10))
        self.add("img", np.zeros((4, 6)), x=0.05 * np.arange(6), y=2 * np.arange(4))
        self.assertEqual(
            ["700.3  0.1", "700.6", "0.1  700.9", "0.05  2", "0.05", "5"],
            self.printed(
                "Duplicate/R=[3,3] line, one; Print DimOffset(one, 0), DimDelta(one, 0)",
                "Redimension/N=4 one; Print pnt2x(one, 3)",
                "Redimension/N=1 line; Redimension/N=10 line; Print DimDelta(line, 0), pnt2x(line, 9)",
                "Duplicate/R=[2,2][1,1] img, pixel; Print DimDelta(pixel, 0), DimDelta(pixel, 1)",
                "Duplicate/R=[2,2] img, column; MatrixTranspose column; Print DimDelta(column, 1)",
                # The step of when it was cut, not of an earlier time.
                "SetScale/P x 0, 5, one; DeletePoints 1, 3, one; Print DimDelta(one, 0)",
            ),
        )

    def test_a_point_listed_twice_is_changed_twice(self) -> None:
        self.assertEqual(
            [
                "counts[0]= {0,3,0,1}", "whole[0]= {10,13,10,11}", "counts[0]= {8,1,8,4}", "counts[0]= {0,19,0,7}",
                "counts[0]= {0,8,0,7}", "square[0][0]= {0,2}", "square[0][1]= {1,0}", "cz[0]= {(0,0),(0,3)}",
            ],
            self.printed(
                "Make/O counts = {0,0,0,0}, bins = {1,1,3,1}, vals = {5,6,7,8}; counts[bins] += 1; Print counts",
                "Make/O/I whole = {10,10,10,10}; whole[bins] += 1; Print whole",
                "counts = 8; counts[bins] /= 2; Print counts",
                "counts = 0; counts[bins] += {vals}; Print counts",
                "counts[bins] = {vals}; Print counts",
                "Make/O/N=(2,2) square = 0; Make/O where = {{1,0,1},{0,1,0}}; square[where] += 1; Print square",
                "Make/O/C/N=2 cz = 0; Make/O ones = {1,1,1}; cz[ones] += cmplx(0, 1); Print cz",
            ),
        )
        self.assertIn("complex", self.run_lines("counts[bins] += cmplx(1, 1)"))

    def test_print_names_the_points_of_a_part(self) -> None:
        self.add("stack", np.arange(60.0).reshape(3, 4, 5))
        self.assertEqual(
            [
                "w[10]= {100,110,120}", "w[17]= {170,180,190}", "stack[0][2][2]= {50,51}", "stack[0][3][2]= {55,56}",
                "stack[1][3][0]= {16}", "w[0]= {0,10}", "stack[0][0]= {0,1}", "stack[0][1]= {5,6}",
            ],
            self.printed(
                "Make/O/N=20 w = 10*p; Print w[10,12], w[17,*]",
                "Print stack[0,1][2,3][2]",
                "Print stack[1,1][3][0]",
                # Whole waves as before, also those made of a part.
                "Redimension/N=2 w; Print w",
                "small = stack[0,1][0,1][0]; stack = 0; Duplicate/O small, stack; Print stack",
            ),
        )

    def test_a_python_function_gets_a_wave_it_cannot_change(self) -> None:
        self.add("stack", np.arange(24.0).reshape(2, 3, 4))
        self.console.set_mode("python")
        self.run_lines(
            "def centred(w):", "    w[0] = 0", "    for layer in w: layer -= layer.mean()", "    w += 1", "    return w", ""
        )
        self.console.set_mode("igor")
        self.changed.clear()
        # Its result is as in the Python mode, the dataset stays.
        self.assertEqual("", self.run_lines("result = centred(stack)"))
        layer = np.arange(12.0).reshape(3, 4) - 5.5 + 1
        np.testing.assert_allclose(self.wave("result"), [np.ones((3, 4)), layer])
        np.testing.assert_array_equal(self.wave("stack"), np.arange(24.0).reshape(2, 3, 4))
        self.assertEqual(["result"], [item.name for item in self.changed])
        self.assertIn("read-only", self.run_lines("Print stack.values.fill(0)"))
        np.testing.assert_array_equal(self.wave("stack"), np.arange(24.0).reshape(2, 3, 4))
        self.assertEqual(["11.5  2"], self.printed("Print np.mean(stack), stack.shape[0]"))


class PythonConsoleTests(_Console):
    mode = "python"

    def value(self, expression: str):
        """What a line of the console gives."""
        self.console.locals["_value"] = None
        self.assertEqual("", self.run_lines(f"_value = {expression}"))
        return self.console.locals["_value"]

    def test_two_lists_of_numbers_pick_points_as_in_numpy(self) -> None:
        # stack[z, y, x] = 20 z + 5 y + x
        self.add("stack", np.arange(60.0).reshape(3, 4, 5), z=[700, 701, 702])
        np.testing.assert_array_equal(self.value("stack[0, [1, 2], [3, 4]]"), [8, 14])
        np.testing.assert_array_equal(self.value("stack[[0, 1], [2, 3], [4, 0]]"), [14, 35])
        np.testing.assert_array_equal(self.value("stack[:, [0, 1], [2, 3]]"), [[2, 8], [22, 28], [42, 48]])
        np.testing.assert_array_equal(self.value("stack[np.nonzero(stack > 55)]"), [56, 57, 58, 59])
        # What is read is what an assignment changes.
        self.run_lines("ys, xs = np.nonzero(stack[1] > 36)", "before = stack[1, ys, xs]", "stack[1, ys, xs] = 0")
        np.testing.assert_array_equal(self.wave("before"), [37, 38, 39])
        np.testing.assert_array_equal(np.argwhere(self.wave("stack") == 0), [[0, 0, 0], [1, 3, 2], [1, 3, 3], [1, 3, 4]])
        # One list still takes whole rows, with their axes.
        part = self.value("stack[1:, [0, 3]]")
        self.assertEqual((2, 2, 5), part.shape)
        np.testing.assert_array_equal(part.xr.coords["z"], [701, 702])
        np.testing.assert_array_equal(part.xr.coords["y"], [0, 3])

    def test_a_part_of_a_stack_has_the_metadata_of_its_layers(self) -> None:
        self.add_spectra("spectra")
        for line, voltages in {
            "part = spectra[2]": [12.0],
            "part = spectra[1:]": [11.0, 12.0],
            "part = spectra[::-1]": [12.0, 11.0, 10.0],
            "part = spectra[::-1][:2]": [12.0, 11.0],
            "part = spectra[[2, 0], 1:]": [12.0, 10.0],
            "part = spectra[..., 1:3, :]": [10.0, 11.0, 12.0],
            "part = spectra[spectra.mean(axis=(1, 2)) > 20]": [11.0, 12.0],
            "part = np.flip(spectra, axis=0) * 2": [12.0, 11.0, 10.0],
            "part = spectra[1:] - spectra[0]": [11.0, 12.0],
            "part = Smooth(spectra[1:], 3)": [11.0, 12.0],
            "part = spectra[1:].xr": [11.0, 12.0],
            "part = spectra * 1; part = part[1:]": [11.0, 12.0],
        }.items():
            with self.subTest(line):
                self.assertEqual("", self.run_lines(line))
                self.assertEqual((voltages, [voltage - 10 for voltage in voltages]), self.of_the_layers("part"))
        # With its columns turned round, a saved shift would move it the other
        # way: its layers keep the rest, and no drift corrections.
        self.assertEqual("", self.run_lines("part = spectra[[2, 0], 1:, ::-1]"))
        attrs = self.data("part").attrs
        self.assertEqual([12.0, 10.0], [start_voltage_from_metadata(attrs, (layer, 2)) for layer in range(2)])
        self.assertNotIn(SAVED_DRIFT_METADATA_KEY, attrs)
        # In place, and a part changed through its wave.
        self.run_lines("spectra[1][0] = -1", "spectra = spectra[1:]")
        self.assertEqual(([11.0, 12.0], [1, 2]), self.of_the_layers("spectra"))
        self.assertEqual([-1.0] * 5, self.wave("spectra")[0, 0].tolist())

    def test_arithmetic_in_place_on_a_layer_changes_the_stack(self) -> None:
        values = np.arange(12.0).reshape(2, 2, 3)
        centred = np.array([[[-2.5, -1.5, -0.5], [0.5, 1.5, 2.5]]] * 2)
        for kind in (np.float64, np.float32, np.uint8):
            with self.subTest(kind.__name__):
                name = f"stack_{kind.__name__}"
                self.add(name, values.astype(kind))
                self.assertEqual("", self.run_lines(f"for _layer in {name}: _layer -= _layer.mean()", ""))
                np.testing.assert_allclose(self.wave(name), centred)
                # Whole numbers became double, the others stay as they were.
                self.assertEqual(self.wave(name).dtype, np.float64 if kind is np.uint8 else kind)
                self.run_lines("Undo()")
                self.assertEqual((kind, 66.0), (self.wave(name).dtype, self.wave(name).sum()))
                self.run_lines(f"_part = {name}[1, :, 0]; _part += 100; _part += 1")
                self.assertEqual([107.0, 110.0], self.wave(name)[1, :, 0].tolist())
                self.assertEqual(66.0 + 2 * 101, self.wave(name).sum())
                # Not of layers picked with a list: a copy, as in numpy.
                self.run_lines(f"_part = {name}[[0, 1]]; _part *= 0")
                self.assertEqual(66.0 + 2 * 101, self.wave(name).sum())

    def test_picked_whole_numbers_do_not_wrap_around(self) -> None:
        values = np.array([[10, 90, 150], [200, 250, 30]])
        for kind in (np.uint8, np.int16):
            with self.subTest(kind.__name__):
                name = f"counts_{kind.__name__}"
                self.add(name, (values * (100 if kind is np.int16 else 1)).astype(kind))
                unit = 100 if kind is np.int16 else 1
                np.testing.assert_array_equal(
                    self.value(f"{name}[{name} > {100 * unit}] + {200 * unit}"), np.array([350, 400, 450]) * unit
                )
                np.testing.assert_array_equal(self.value(f"{name}[0, [0, 1], [2, 1]] * 3"), np.array([450, 750]) * unit)
                self.run_lines(f"{name}[{name} > {100 * unit}] *= 2")
                np.testing.assert_array_equal(
                    self.wave(name)[0], np.array([[10, 90, 300], [400, 500, 30]]) * unit
                )
                self.assertEqual("", self.run_lines(f"{name}[{name} < {50 * unit}] /= 4"))
                self.assertEqual([2.5 * unit, 7.5 * unit], [self.wave(name)[0, 0, 0], self.wave(name)[0, 1, 2]])
        # Point numbers picked so are still an index.
        self.add("order", np.array([3, 0, 2, 1]))
        self.add("line", np.array([1.0, 2.0, 4.0, 8.0]))
        np.testing.assert_array_equal(self.value("line[order[order > 1]]"), [8, 4])
        np.testing.assert_array_equal(self.value("line[order[np.array([0, 3])]]"), [8, 2])

    def test_what_an_index_reads_is_what_it_sets(self) -> None:
        # A list that a : keeps apart from a number: numpy puts its points
        # first, for reading and for setting.
        stack = np.arange(60.0).reshape(3, 4, 5)
        self.add("stack", stack)
        self.assertEqual("", self.run_lines("stack[0, 0:3, [0, 1, 4]] *= 1", "stack[1, :, [2, 3]] += 0"))
        np.testing.assert_array_equal(self.wave("stack"), stack)
        self.run_lines("stack[0, 0:3, [0, 1, 4]] = stack[1, 0:3, [0, 1, 4]]")
        stack[0, 0:3, [0, 1, 4]] = stack[1, 0:3, [0, 1, 4]]
        np.testing.assert_array_equal(self.wave("stack"), stack)
        for index in ("0, :, [1, 2]", "..., [3, 1]", ":, 1, [0, 2]", "[0, 2], :, 1", "1, ..., [0]", ":, [2, 0]", "-1, [3, 0], ::-1"):
            with self.subTest(index):
                expected = eval(f"stack[{index}]", {"stack": stack})
                np.testing.assert_array_equal(self.value(f"stack[{index}]"), expected)
        # Where numpy and xarray agree the axes stay.
        self.assertEqual(("z", "y"), self.value("stack[:, [2, 0], 1]").dims)

    def test_a_stored_comparison_picks_the_points_where_it_is_true(self) -> None:
        # A comparison is stored as 1 and 0: as numbers they were layers 0 and 1.
        stack = np.arange(1.0, 37).reshape(3, 3, 4)
        self.add("stack", stack)
        self.add("line", stack[0, 0])
        self.run_lines("mask = stack > 20", "corner = stack[0] <= 6", "late = stack[:, 0, 0] > 5", "right = line >= 3")
        self.assertEqual({0.0, 1.0}, set(self.wave("mask").ravel()))
        np.testing.assert_array_equal(self.value("stack[mask]"), np.arange(21, 37))
        np.testing.assert_array_equal(self.value("stack[mask * (stack < 24)]"), [21, 22, 23])
        np.testing.assert_array_equal(self.value("stack[late][:, 0, 0]"), [13, 25])
        np.testing.assert_array_equal(self.value("stack[0, corner[0]]"), np.arange(1, 7))
        np.testing.assert_array_equal(self.value("stack[..., right][1, 2]"), [23, 24])
        np.testing.assert_array_equal(self.value("line[right]"), [3, 4])
        self.assertEqual("", self.run_lines("stack[mask] = 0", "stack[late, 0, 0] = -1", "line[right] += 10"))
        expected = np.where(stack > 20, 0, stack)
        expected[1:, 0, 0] = -1
        np.testing.assert_array_equal(self.wave("stack"), expected)
        np.testing.assert_array_equal(self.wave("line"), [1, 2, 13, 14])
        # Two masks added are no index (2 was a layer number).
        self.assertIn("IndexError", self.run_lines("both = mask + mask", "stack[both] = 5"))
        np.testing.assert_array_equal(self.wave("stack"), expected)
        # Point numbers stay point numbers, also when they are 0 and 1: whole
        # numbers always, worked out ones unless they are as many as the points.
        self.add("table", np.array([5.0, 7.0, 9.0]))
        self.add("which", np.array([1, 0, 0]))
        np.testing.assert_array_equal(self.value("table[which]"), [7, 5, 5])
        np.testing.assert_array_equal(self.value("table[which[:2] * 1]"), [7, 5])
        np.testing.assert_array_equal(self.value("table[which + 1]"), [9, 7, 7])

    def test_what_numpy_masks_is_stored_as_nan(self) -> None:
        stack = np.arange(12.0).reshape(1, 3, 4)
        self.add("stack", stack)
        expected = np.where(stack > 8, np.nan, stack)
        for mode in ("python", "igor"):
            self.console.set_mode(mode)
            self.assertEqual("", self.run_lines(f"kept_{mode} = np.ma.masked_where(stack > 8, stack)"))
            np.testing.assert_array_equal(self.wave(f"kept_{mode}"), expected)
        self.console.set_mode("python")
        self.run_lines(
            "twice = np.ma.masked_greater(stack, 8) * 2", "stack = np.ma.masked_greater(stack, 8)",
            "numbers = np.ma.masked_equal(np.array([1, 2, 3]), 2)", "whole = np.ma.masked_equal(np.array([1, 2, 3]), 9)",
        )
        np.testing.assert_array_equal(self.wave("twice"), 2 * expected)
        np.testing.assert_array_equal(self.wave("stack"), expected)
        np.testing.assert_array_equal(self.wave("numbers"), [1, np.nan, 3])
        self.assertEqual(("i", [1, 2, 3]), (self.wave("whole").dtype.kind, self.wave("whole").tolist()))


if __name__ == "__main__":
    unittest.main()
