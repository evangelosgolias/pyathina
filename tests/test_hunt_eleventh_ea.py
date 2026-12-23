"""Faults found by reading the image and stack calculations line by line
(December 2026). The expected values are worked out by hand."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import numpy as np
import xarray as xr
from PyQt6.QtWidgets import QDialog, QMessageBox

from pyathina import chunks
from pyathina import image_operations as ops
from pyathina.models import ImageStack
from pyathina.xpsprofile import start_voltage_from_metadata
from tests.main_window_case import MainWindowTestCase


def _stack(values, x=None, y=None, z=None, *, name="img", **attrs) -> ImageStack:
    values = np.asarray(values)
    if values.ndim == 2:
        values = values[np.newaxis]
    nz, ny, nx = values.shape
    return ImageStack.from_xarray(
        xr.DataArray(
            values,
            dims=("z", "y", "x"),
            coords={
                "z": np.arange(nz, dtype=float) if z is None else z,
                "y": np.arange(ny, dtype=float) if y is None else y,
                "x": np.arange(nx, dtype=float) if x is None else x,
            },
            attrs=attrs,
        ),
        name=name,
    )


class QuarterTurnTests(unittest.TestCase):
    """Rotate image by 90° on axes whose equal steps differ by rounding."""

    # Counter-clockwise, row 0 at the top: the right column becomes the top row.
    image = np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]])
    left = np.array([[4.0, 8.0, 12.0], [3.0, 7.0, 11.0], [2.0, 6.0, 10.0], [1.0, 5.0, 9.0]])

    def test_a_quarter_turn_only_moves_the_pixels(self):
        steps = np.arange(4)
        for case, x, y in (
            ("stage positions", -2431.5 + 0.05 * steps, 1200.3 + 0.05 * steps[:3]),
            (
                "single precision",
                np.float32(35.1) + np.float32(0.0123) * steps.astype(np.float32),
                np.float32(0.0123) * steps[:3].astype(np.float32),
            ),
        ):
            with self.subTest(case):
                stack = _stack(self.image, x=x.astype(float), y=y.astype(float))
                self.assertEqual(ops.rotated_shape(stack, 90.0), (4, 3))
                turned = ops.rotate_stack(stack, 90.0).data[0]
                self.assertEqual(turned.shape, (4, 3))
                np.testing.assert_allclose(turned, self.left, atol=1e-9)
                back = ops.rotate_stack(stack, -90.0).data[0]
                np.testing.assert_allclose(back, self.left[::-1, ::-1], atol=1e-9)

    def test_pixels_twice_as_high_as_wide(self):
        # Turned, the right column 3, 7, 11 is the top row: 0.1 µm between its
        # values and 0.05 µm between the pixels, so every other one is a mean.
        # The three columns, 0.1 µm in all, become two rows: the right and the
        # left column.
        stack = _stack(self.image[:, :3], x=-2431.5 + 0.05 * np.arange(3), y=1200.3 + 0.1 * np.arange(3))
        turned = ops.rotate_stack(stack, 90.0).data[0]
        np.testing.assert_allclose(
            turned, [[3.0, 5.0, 7.0, 9.0, 11.0], [1.0, 3.0, 5.0, 7.0, 9.0]], atol=1e-9
        )


class TurnAcrossUnitsTests(unittest.TestCase):
    """A band map, 0.3 deg by 0.01 eV a pixel: a quarter turn laid its 2 eV
    along an axis in deg, on 8 columns."""

    @staticmethod
    def _map(x_unit, y_unit):
        stack = _stack(np.arange(12.0).reshape(3, 4), x=0.3 * np.arange(4), y=0.01 * np.arange(3))
        for axis, unit in (("x", x_unit), ("y", y_unit)):
            stack.data_array.coords[axis].attrs["units"] = unit
        return stack

    def test_only_a_half_turn_keeps_axes_of_different_units(self):
        band_map = self._map("deg", "eV")
        for angle in (90.0, -90.0, 1.5):
            with self.assertRaisesRegex(ValueError, "x is in deg and y in eV"):
                ops.rotate_stack(band_map, angle)
        half = ops.rotate_stack(band_map, 180.0)
        np.testing.assert_allclose(half.data[0], band_map.data[0][::-1, ::-1], atol=1e-9)
        flipped = ops.rotate_stack(band_map, 0.0, flip_y=True)
        np.testing.assert_allclose(flipped.data[0], band_map.data[0][::-1], atol=1e-9)

    def test_one_unit_in_two_spellings_or_none(self):
        for units in (("µm", "um"), ("", "µm"), ("index", ""), ("nm", "px")):
            self.assertEqual(ops.rotated_shape(self._map(*units), 0.0), (3, 4))
            ops.rotated_shape(self._map(*units), 90.0)


class NoLongerAnglesTests(unittest.TestCase):
    """What is made of a map of angles and holds no angles is averaged as
    numbers: a circular mean of 0, 0, 0, 1 rad is 0.233, not 0.25."""

    phase = np.array([[0.0, 0.0, 0.5, 0.5], [0.0, 0.5, 0.5, 0.5]])

    def test_the_share_of_a_mask(self):
        mask = ops.threshold_image_stack(_stack(self.phase, units="rad"), method="manual", threshold=0.25)
        np.testing.assert_array_equal(mask.data[0], [[0, 0, 1, 1], [0, 1, 1, 1]])
        self.assertEqual(mask.data_array.attrs["units"], "")
        share = ops.bin_stack(mask, (1, 2, 2), source_name="mask").data[0]
        np.testing.assert_allclose(share, [[0.25, 1.0]])
        # Of data in A too: 0 and 1 are no currents.
        self.assertEqual(
            ops.threshold_image_stack(_stack(self.phase, units="A"), method="mean").data_array.attrs["units"], ""
        )

    def test_edges_and_transforms(self):
        for units, kept in (("rad", ""), ("A", "A")):
            stack = _stack(self.phase, units=units)
            for result in (
                ops.detect_image_edges(stack, method="sobel"),
                ops.fft_magnitude_stack(stack, source_name="p"),
            ):
                self.assertEqual(result.data_array.attrs["units"], kept)
        edges = ops.detect_image_edges(_stack(self.phase, units="rad"), method="sobel")
        binned = ops.bin_stack(edges, (1, 2, 2), source_name="e").data[0]
        np.testing.assert_allclose(binned, edges.data[0].reshape(1, 2, 2, 2).mean(axis=(1, 3)))

    def test_values_that_stay_keep_their_unit(self):
        stack = _stack(np.stack([self.phase, self.phase]), units="rad")
        one = ops.threshold_image_stack(
            stack, method="manual", threshold=0.25, apply_all_layers=False, current_index=1
        )
        kept = ops.threshold_image_stack(stack, method="manual", threshold=0.25, output="zero_below")
        for result in (one, kept):
            self.assertEqual(result.data_array.attrs["units"], "rad")


class OneChunkTests(MainWindowTestCase):
    def test_a_mask_of_one_chunk_leaves_the_others_their_unit(self):
        full = ImageStack(np.arange(32.0).reshape(2, 1, 4, 4), name="scan")
        full.data_array.attrs["units"] = "A"
        item_id = self.window.add_stack_to_experiment(full)
        self.window.display_experiment_item(item_id)
        item = self.window.experiment.get(item_id)
        for every, unit in ((False, "A"), (True, "")):
            item.all_chunks = every
            with patch("pyathina.app_image_operations.ThresholdDialog") as dialog_class:
                dialog = dialog_class.return_value
                dialog.exec.return_value = QDialog.DialogCode.Accepted
                dialog.threshold_method.return_value = "mean"
                dialog.threshold_value.return_value = 0.0
                dialog.polarity.return_value = "bright"
                dialog.output_mode.return_value = "binary"
                dialog.apply_all_layers.return_value = True
                self.window._set_active_window(item_id)
                self.window.threshold_active_image()
            self.assertEqual(item.full_stack.data_array.attrs["units"], unit)
        self.assertEqual(set(np.unique(item.full_stack.data)), {0.0, 1.0})


class AxisThatTurnsBackTests(unittest.TestCase):
    """The t-z map of a field run up and down again."""

    def _map(self, field):
        values = np.arange(5.0)[:, None, None, None] * np.ones((5, 2, 3, 3))
        stack = ImageStack.from_xarray(
            xr.DataArray(
                values,
                dims=("t", "z", "y", "x"),
                coords={
                    "t": ("t", field, {"units": "T", "long_name": "field"}),
                    "z": ("z", [710.0, 700.0], {"units": "eV"}),
                },
            ),
            name="loop",
        )
        result = chunks.tz_map(stack, np.ones((3, 3), dtype=bool))
        np.testing.assert_allclose(result.data[0], np.arange(5.0)[:, None] * [1.0, 1.0])
        # One that only falls stays as it is.
        np.testing.assert_array_equal(result.x_coords, [710.0, 700.0])
        self.assertEqual(result.axis_label("x"), "x (eV)")
        return result, result.data_array.attrs["pyathina_chunks"][-1]

    def test_the_chunks_are_counted(self):
        # The rows were drawn from -0.5 to 0.5 T: the one of 2 T at 0 T.
        result, record = self._map([0.0, 1.0, 2.0, 1.0, 0.0])
        np.testing.assert_array_equal(result.y_coords, np.arange(5.0))
        self.assertEqual(result.axis_label("y"), "chunk (index)")
        self.assertEqual((record["t_values"], record["t_units"]), ([0.0, 1.0, 2.0, 1.0, 0.0], "T"))
        self.assertNotIn("z_values", record)

    def test_an_axis_that_runs_one_way_keeps_its_values(self):
        field = [0.0, 0.5, 0.5, 2.0, 3.0]  # 0.5 T twice
        result, record = self._map(field)
        np.testing.assert_array_equal(result.y_coords, field)
        self.assertEqual(result.axis_label("y"), "field (T)")
        self.assertNotIn("t_values", record)


class UnpackUnitTests(MainWindowTestCase):
    def test_the_sources_get_the_unit_of_their_new_values(self):
        def add(value, name, **attrs):
            return self.window.add_stack_to_experiment(_stack(np.full((4, 4), value), name=name, **attrs))

        for units, normalised, wanted in ((("A", "A"), True, ("", "")), (("A", "rad"), False, ("A", "rad"))):
            sources = [add(4.0, "first", units=units[0]), add(6.0, "second", units=units[1])]
            stack = self.window.experiment.stack_items(sources, name="both")
            if normalised:
                stack.stack = ops.normalize_stack_by_image(stack.stack, _stack(np.full((4, 4), 2.0)))
            self.window.display_experiment_item(stack.item_id)
            self.window._set_active_window(stack.item_id)
            with patch("pyathina.app_stack_editing.QMessageBox.question", return_value=QMessageBox.StandardButton.Yes):
                self.window.unpack_active_stack_to_sources()
            items = [self.window.experiment.get(item_id).stack for item_id in sources]
            self.assertEqual([item.data.flat[0] for item in items], [2.0, 3.0] if normalised else [4.0, 6.0])
            self.assertEqual(tuple(item.data_array.attrs["units"] for item in items), wanted)


class NextStackTests(MainWindowTestCase):
    def test_two_stacks_in_a_row_are_divided_by_the_same_reference(self):
        # The second was divided by the first result: 20 / (10 / 2) = 4.
        def add(value, name):
            return self.window.add_stack_to_experiment(_stack(np.full((3, 4, 4), value), name=name))

        stacks, reference = [add(10.0, "one"), add(20.0, "two")], add(2.0, "I0")
        self.window._refresh_browser(select_id=reference)
        for item_id, wanted in zip(stacks, (5.0, 10.0)):
            self.window.display_experiment_item(item_id)
            self.window._set_active_window(item_id)
            before = {item.item_id for item in self.window.experiment.items()}
            with patch("pyathina.app_image_operations.QInputDialog.getText", return_value=("", True)):
                self.window.normalize_active_stack_by_stack()
            made = [item for item in self.window.experiment.items() if item.item_id not in before]
            self.assertEqual([item.stack.data.flat[0] for item in made], [wanted])
            self.assertEqual(self.window.workspace.selected_item_ids(), [reference])


class UnevenFftTests(MainWindowTestCase):
    def test_the_status_bar_says_when_the_steps_are_uneven(self):
        # A wave of 0.5 per eV stood at 0.27 and 0.74 of such an axis.
        ids = {}
        for name, y, note in (
            ("even", [0.0, 1.0, 2.0, 3.0], False),
            ("fine", [0.0, 0.5, 1.0, 3.0], True),
            ("back", [0.0, 1.0, 2.0, 1.0], True),
        ):
            item_id = ids[name] = self.window.add_stack_to_experiment(_stack(np.eye(4), y=y, name=name))
            self.window.display_experiment_item(item_id)
            self.window._set_active_window(item_id)
            self.window.fft_active_stack()
            message = self.window.statusBar().currentMessage()
            self.assertIn(f"FFT of {name} as {name}_fft", message)
            self.assertEqual("the steps of y are uneven: ky by their mean" in message, note, message)
        # Of a marquee on the first three rows of "fine" they are even.
        from PyQt6.QtCore import QRectF

        window = self.window.stack_display_windows[ids["fine"]]
        window.viewer.marquee.set_marquee(QRectF(-0.4, -0.2, 3.8, 1.4))
        self.window._set_active_window(ids["fine"])
        self.window.fft_active_stack()
        self.assertNotIn("uneven", self.window.statusBar().currentMessage())


class RotateAxesOverALoopTests(MainWindowTestCase):
    """Layers over a field run up and down again become the rows of an image."""

    loop = [0.0, 1.0, 2.0, 1.0, 0.0]

    def _rotated(self, field, name):
        stack = _stack(np.arange(5.0)[:, None, None] * np.ones((5, 2, 3)), z=field, name=name)
        stack.data_array.coords["z"].attrs.update(units="T", long_name="field")
        item_id = self.window.add_stack_to_experiment(stack)
        self.window.display_experiment_item(item_id)
        self.window._set_active_window(item_id)
        with patch("pyathina.app_image_operations.QInputDialog.getItem", return_value=("XZY  (…)", True)):
            self.window.rotate_active_axes()
        return self.window.experiment.get(item_id)

    def test_the_rows_count_the_layers_and_a_backup_keeps_the_field(self):
        # The rows were drawn from -0.5 to 0.5 T, the one of 2 T at 0 T.
        item = self._rotated(self.loop, "loop")
        np.testing.assert_array_equal(item.stack.data[0], np.arange(5.0)[:, None] * np.ones(3))
        np.testing.assert_array_equal(item.stack.y_coords, np.arange(5.0))
        self.assertEqual(item.stack.axis_label("y"), "layer (index)")
        self.assertIn("field (T) turns back, so y counts the layers", self.window.statusBar().currentMessage())
        self.window.restore_experiment_backup(item.item_id)
        np.testing.assert_array_equal(self.window.experiment.get(item.item_id).stack.z_coords, self.loop)

    def test_a_field_that_runs_one_way_stays_and_needs_no_backup(self):
        item = self._rotated([2.0, 1.0, 1.0, 0.0, -1.0], "fall")
        np.testing.assert_array_equal(item.stack.y_coords, [2.0, 1.0, 1.0, 0.0, -1.0])
        self.assertEqual(item.stack.axis_label("y"), "field (T)")
        self.assertIsNone(self.window.experiment.backup_for(item.item_id))
        # Along z again, or if z stays z, the values may turn back.
        looped = _stack(np.zeros((5, 2, 3)), z=self.loop)
        np.testing.assert_array_equal(ops.rotate_axes(looped, "YXZ").z_coords, self.loop)


class RecordedValueTests(unittest.TestCase):
    """The start voltage of each layer of a DAT stack (for XPS profiles)."""

    @staticmethod
    def _dat(voltages):
        frames = [{"value": value, "units": "V"} for value in voltages]
        entry = frames[0] if len(frames) == 1 else {"value": list(voltages), "units": "V", "per_frame": frames}
        return _stack(np.ones((len(voltages), 2, 2)), **{"Start Voltage": entry})

    @staticmethod
    def _voltages(stack):
        attrs, count = stack.data_array.attrs, stack.n_images
        return [start_voltage_from_metadata(attrs, (layer, count)) for layer in range(count)]

    def _with_one_more(self, stack):
        count = stack.n_images + 1
        return ops.insert_stack_data(
            stack, [self._dat([20.0])], index=stack.n_images,
            stacked_images=["image"] * count, stacked_sources=[{}] * count,
        )

    def test_layers_binned_and_then_joined(self):
        # 10 and 12 V are 11 V, 14 and 16 V are 15 V. Appending an image to
        # them gave each the voltage of the first layer in it: 10 and 14 V.
        binned = ops.bin_stack(self._dat([10.0, 12.0, 14.0, 16.0]), (2, 1, 1), source_name="d")
        np.testing.assert_allclose(self._voltages(binned), [11.0, 15.0])
        np.testing.assert_allclose(self._voltages(self._with_one_more(binned)), [11.0, 15.0, 20.0])
        np.testing.assert_allclose(self._voltages(ops.bin_stack(binned, (2, 1, 1), source_name="d")), [13.0])

    def test_layers_binned_by_an_older_athina(self):
        # Until 1.51 the entries of a bin stayed a list.
        binned = ops.bin_stack(self._dat([10.0, 12.0, 14.0, 16.0]), (2, 1, 1), source_name="d")
        binned.data_array.attrs["Start Voltage"] = {
            "value": [11.0, 15.0],
            "units": "V",
            "per_frame": [
                [{"value": 10.0, "units": "V"}, {"value": 12.0, "units": "V"}],
                [{"value": 14.0, "units": "V"}, {"value": 16.0, "units": "V"}],
            ],
        }
        joined = self._with_one_more(binned)
        np.testing.assert_allclose(self._voltages(joined), [11.0, 15.0, 20.0])
        self.assertEqual(joined.data_array.attrs["Start Voltage"]["units"], "V")


class ResampleBesideGapsTests(unittest.TestCase):
    def test_a_pixel_beside_an_empty_one_keeps_its_value(self):
        # Seven points for four: every other one is a pixel itself.
        row = _stack([[1.0, np.nan, 3.0, 4.0]])
        result = ops.resample_stack(row, (1, 1, 7), method="linear", source_name="r").data[0, 0]
        np.testing.assert_allclose(result, [1.0, np.nan, np.nan, np.nan, 3.0, 3.5, 4.0])
        layers = _stack(np.array([1.0, 3.0, np.nan])[:, None, None] * np.ones((3, 1, 2)))
        result = ops.resample_stack(layers, (5, 1, 2), method="linear", source_name="r").data[:, 0, 0]
        np.testing.assert_allclose(result, [1.0, 2.0, 3.0, np.nan, np.nan])


if __name__ == "__main__":
    unittest.main()
