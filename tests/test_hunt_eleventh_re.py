"""What a second reader found in the fixes of the eleventh search for bugs:
the console and the profiles. Expected values are worked out by hand or with
plain numpy."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
from PyQt6.QtWidgets import QDialog

from tests.test_hunt_eleventh_eb import _Console
from tests.test_hunt_eleventh_eh import LiveProfileCase


class IgorConsoleTests(_Console):
    mode = "igor"

    def test_a_python_function_that_needs_values_of_its_own_gets_them(self) -> None:
        line = np.array([4.0, 1.0, 7.0])
        self.add("line", line)
        image = np.arange(30.0).reshape(1, 5, 6)
        self.add("img", image)
        self.console.set_mode("python")
        self.run_lines(
            "from skimage.measure import moments_hu", "def one(w): return np.asarray(w)[0]", "",
            "def centred(w): a = np.asarray(w); a -= a.mean(); return a", "",
            "def failing(w): raise ValueError('not this')", "",
        )
        self.console.set_mode("igor")
        # Both were refused: "output array is read-only", "buffer source array …".
        self.assertEqual("", self.run_lines("result = centred(line); invariants = moments_hu(one(img))"))
        np.testing.assert_allclose(self.wave("result"), line - 4)
        self.assertEqual((7,), self.wave("invariants").shape)
        np.testing.assert_array_equal(self.wave("line"), line)
        self.assertIn("failing: not this", self.run_lines("Print failing(line)"))


class PythonConsoleTests(_Console):
    mode = "python"

    def value(self, expression: str):
        """What a line of the console gives."""
        self.console.locals["_value"] = None
        self.assertEqual("", self.run_lines(f"_value = {expression}"))
        return self.console.locals["_value"]

    def test_a_stored_mask_beside_other_lists_is_a_mask(self) -> None:
        stack = np.arange(120.0).reshape(4, 5, 6)
        self.add("stack", stack)
        self.run_lines("late = stack[:, 0, 0] >= 60", "rows = stack[0, :, 0] > 6", "columns = stack[0, 0, :] < 3")
        late, rows, columns = stack[:, 0, 0] >= 60, stack[0, :, 0] > 6, stack[0, 0, :] < 3
        # They were point numbers: layers, rows and columns 0 and 1.
        for index in ("late, [1, 2], [3, 4]", "0, rows, columns", "late, 1:, [0, 5]", "..., rows, columns"):
            with self.subTest(index):
                expected = eval(f"stack[{index}]", {"stack": stack, "late": late, "rows": rows, "columns": columns})
                np.testing.assert_array_equal(self.value(f"stack[{index}]"), expected)
        self.assertEqual("", self.run_lines("stack[0, rows, columns] = -1"))
        expected = stack.copy()
        expected[0, rows, columns] = -1
        np.testing.assert_array_equal(self.wave("stack"), expected)

    def test_an_open_mesh_of_stored_masks_is_refused(self) -> None:
        # np.ix_ takes 1 and 0 for point numbers: the pixels of the corner
        # were read, and set, for those of the masks.
        stack = np.arange(120.0).reshape(4, 5, 6)
        self.add("stack", stack)
        self.run_lines("rows = stack[0, :, 0] > 6", "columns = stack[0, 0, :] < 3")
        self.assertIn("IndexError", self.run_lines("part = stack[0][np.ix_(rows, columns)]"))
        self.assertIn("IndexError", self.run_lines("stack[0][np.ix_(rows, columns)] = 0"))
        np.testing.assert_array_equal(self.wave("stack"), stack)
        rows, columns = stack[0, :, 0] > 6, stack[0, 0, :] < 3
        np.testing.assert_array_equal(
            self.value("stack[0][np.ix_(rows > 0, columns > 0)]"), stack[0][np.ix_(rows, columns)]
        )

    def test_layers_taken_by_their_energy_have_their_own_metadata(self) -> None:
        # As those taken with [ ]: the XPS profile of a layer read the start
        # voltage of the first one.
        self.add_spectra("spectra")  # at 700, 701 and 702, with 10, 11 and 12 V
        for line, voltages in {
            "part = spectra.sel(z=slice(701, 702))": [11.0, 12.0],
            "part = spectra.sel(z=701.2, method='nearest')": [11.0],
            "part = spectra.isel(z=-1)": [12.0],
            "part = spectra.isel(z=[2, 0], x=slice(1, 3))": [12.0, 10.0],
            "part = spectra.isel({'z': 1})": [11.0],
            "part = spectra[1:].isel(z=slice(None, None, -1)) * 2": [12.0, 11.0],
            "part = spectra.sortby('z', ascending=False)": [12.0, 11.0, 10.0],
            "part = spectra.isel(y=2)[1:]": None,
        }.items():
            with self.subTest(line):
                self.assertEqual("", self.run_lines(line))
                self.assertNotIn("pyathina_layer_number", self.data("part").coords)
                if voltages is not None:
                    self.assertEqual((voltages, [voltage - 10 for voltage in voltages]), self.of_the_layers("part"))
        self.assertEqual(30.0, self.value("float(spectra.isel(z=1, y=2, x=0))"))
        np.testing.assert_array_equal(self.value("spectra.isel(z=1, y=2).values"), np.arange(30.0, 35.0))

    def test_labels_picked_with_a_mask_stay_whole_numbers(self) -> None:
        labels = np.zeros((1, 4, 5), dtype=np.int32)
        labels[0, 0, :2], labels[0, 2, 1:], labels[0, 3, 4] = 1, 2, 3
        self.add("labels", labels)
        self.assertEqual([0, 2, 4, 1], self.value("np.bincount(labels[labels > 0])").tolist())
        self.assertEqual([1, 1, 3], self.value("labels[labels != 2] | 1")[-3:].tolist())
        # Those that could wrap around are double.
        self.add("counts", (labels * 5000).astype(np.int16))
        self.assertEqual([20000.0, 30000.0], np.unique(self.value("counts[counts > 5000] * 2")).tolist())

    def _add_on_demand(self, name: str, values: np.ndarray) -> None:
        """A dataset whose values are read from a file: not to be written to."""
        self.add(name, values)
        stack = self.item(name).full_stack
        values = values.copy()
        values.flags.writeable = False
        stack.data_array = stack.data_array.copy(data=values)

    def test_every_part_taken_on_a_line_changes_its_wave(self) -> None:
        # Whole numbers become double at the first change, and values read on
        # demand a copy: parts taken before it did not follow, and the first
        # layer alone was changed.
        values = np.arange(24.0).reshape(2, 3, 4)
        for kind in ("double", "whole", "on demand"):
            for line, change in {
                "_a, _b = w[0], w[1]; _a -= 5; _b -= 7": lambda w: np.stack([w[0] - 5, w[1] - 7]),
                "_a = w[0]; w[1] = 0.5; _a *= 10": lambda w: np.stack([w[0] * 10, np.full((3, 4), 0.5)]),
                "for _row in [_r for _l in w for _r in _l]: _row /= _row.max()": lambda w: w / w.max(axis=2, keepdims=True),
                "w[1][2] /= 4": lambda w: np.where(np.arange(24).reshape(2, 3, 4) >= 20, w / 4, w),
            }.items():
                with self.subTest(kind=kind, line=line):
                    if kind == "on demand":
                        self._add_on_demand("w", values)
                    else:
                        self.add("w", values.astype(np.uint8) if kind == "whole" else values)
                    self.assertEqual("", self.run_lines(line, ""))
                    np.testing.assert_allclose(self.wave("w"), change(values))
                    self.run_lines("Undo()")
                    np.testing.assert_array_equal(self.wave("w"), values)
                    self.run_lines("KillWaves(w)")

    def test_a_part_keeps_its_values_when_the_wave_gets_others(self) -> None:
        # As in 1.51: w += 1 makes new values, and a part taken before it is
        # of the old ones, for what follows on the line and on the next.
        values = np.arange(24.0).reshape(2, 3, 4)
        for kind in (np.float64, np.uint8):
            with self.subTest(kind.__name__):
                self.add("w", values.astype(kind))
                self.assertEqual("", self.run_lines("_first = w[0]; w += 1; _first *= 10; kept = _first"))
                np.testing.assert_array_equal(self.wave("w"), values + 1)
                np.testing.assert_array_equal(self.wave("kept")[0], values[0] * 10)
                self.run_lines("_first = w[0]; w += 1", "_first -= 3; kept = _first")
                np.testing.assert_array_equal(self.wave("w"), values + 2)
                np.testing.assert_array_equal(self.wave("kept")[0], values[0] + 1 - 3)
                self.run_lines("KillWaves(w); KillWaves(kept)")

    def test_a_kept_part_does_not_keep_the_dataset_in_memory(self) -> None:
        self.add("w", np.zeros((50, 40, 30)))
        self.run_lines("_two = w[[0, 1]]")
        self.assertIsNone(self.console.locals["_two"]._part[0])
        # Nor does it read a large file whole for a change of its own.
        self._add_on_demand("large", np.ones((50, 40, 30)))
        self.run_lines("_one = large[0]", "_one -= 3")
        self.assertEqual((1200, -2.0), (self.console.locals["_one"].size, self.console.locals["_one"].values.min()))
        self.assertIsNone(self.console.locals["_one"]._part)
        self.assertEqual(60000.0, self.wave("large").sum())


class ScaledAxesTests(LiveProfileCase):
    """What a scale set by hand becomes when Set scaling changes the axes of
    the image that an open profile is of."""

    def _set_scaling(self, item_id: str, **ranges) -> None:
        """Set dataset scaling with (first, last) of some axes."""
        dialog = patch("pyathina.app_scaling.DatasetScalingDialog").start()
        self.addCleanup(patch.stopall)
        dialog.return_value.exec.return_value = QDialog.DialogCode.Accepted
        dialog.return_value.scaling.return_value = ({"x": None, "y": None, "z": None, **ranges}, {}, {})
        self.window.set_item_scaling(item_id)
        self.app.processEvents()

    def test_a_z_axis_turned_round_leaves_the_layers_on_their_scale(self) -> None:
        # Not Flip stack: the layers stay, only their energies are counted the
        # other way. The profile's own scale was turned with them.
        data = (np.arange(9.0) ** 2)[:, None, None] * np.ones((9, 6, 6))
        item_id, display = self._image("scan", data, z=np.linspace(700.0, 704.0, 9), z_units="eV")
        self._area(display, (1.0, 1.0, 3.0, 3.0))
        self.window.plot_z_profile()
        profile = self.window.z_profile_window
        profile.set_z_display_scale(start=10.0, step=2.0)
        self._set_scaling(item_id, z=(704.0, 700.0))
        np.testing.assert_allclose(profile._raw_x[[0, -1]], [704.0, 700.0])
        np.testing.assert_allclose(profile._y, np.arange(9.0) ** 2)
        np.testing.assert_allclose(profile._x, 10.0 + 2.0 * np.arange(9))
        # Flip stack still takes the scale along.
        self.window._set_active_window(item_id, display)
        self.window.flip_active_stack()
        np.testing.assert_allclose(profile._y, np.arange(9.0)[::-1] ** 2)
        np.testing.assert_allclose(profile._x, 26.0 - 2.0 * np.arange(9))

    def test_the_scale_of_measure_goes_with_the_size_of_the_pixels(self) -> None:
        # 20 pixels were said to be 10 long; with pixels of 0.1 for 0.05 µm
        # the same ones read 20.
        item_id, display = self._image("img", np.ones((2, 40, 60)), xy=0.05, xy_units="µm")
        self._line(display, (0.5, 1.0), (2.5, 1.0))
        self.window.plot_line_profile()
        line = self.window.line_profile_window
        line._measure_points_raw = [(0.25, 0.0), (1.25, 0.0)]
        line.calibrate_current_measurement(10.0, 1.0)
        self.assertAlmostEqual(10.0, line.x_scale())
        self.window._set_active_window(item_id, display)
        self.window.plot_line_slice()
        plane = self.window.line_slice_window
        plane._measurement_scale = 10.0
        self._set_scaling(item_id, z=(0.0, 5.0))  # not the axis of these
        self.assertAlmostEqual(10.0, line.x_scale())
        self.assertEqual(10.0, plane._measurement_scale)
        self._set_scaling(item_id, x=(0.0, 5.9), y=(0.0, 3.9))
        self.assertAlmostEqual(0.1, line._x[1] - line._x[0])
        self.assertEqual((None, 1.0), (line._scale_kind, line.x_scale()))
        self.assertEqual(1.0, plane._measurement_scale)


class KeptPlaneProfileTests(LiveProfileCase):
    def test_the_marker_of_one_kept_by_an_older_athina(self) -> None:
        # Until 1.51 the rows of a field run up and down stood at its values,
        # and an experiment gives them back so: the layer's number, 4, is no
        # place among them.
        field = np.array([-10.0, 0.0, 10.0, 5.0, 1.0, -5.0])
        _item_id, display = self._image("loop", np.ones((6, 8, 9)), z=field, z_units="mT", z_name="Field")
        self._line(display, (1.0, 2.0), (7.0, 2.0))
        self.window.plot_line_slice()
        plane = self.window.line_slice_window
        self.assertEqual("layer (index)", plane._y_label)
        display.set_frame(4)
        self.assertEqual(4.0, plane.current_index_line.value())
        plane.set_slice(
            plane._distance, field, plane._slice_image, plane._stack_name, plane._line_points, 1,
            x_label=plane._x_label, y_label="Field (mT)", analysis_metadata=plane._analysis_metadata,
        )
        display.set_frame(3)
        self.assertEqual(5.0, plane.current_index_line.value())


if __name__ == "__main__":
    unittest.main()
