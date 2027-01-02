"""Complex values: their parts, colours, Extract and Combine, and the cast
guard (pyathina.complex_data). Expected values are worked out by hand or
with independent code (matplotlib's HSV conversion, plain HDF5 reads)."""

from __future__ import annotations

import gc
import math
import os
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import tifffile
from matplotlib.colors import hsv_to_rgb

from pyathina import complex_data, hdf5_parallel, ondemand
from pyathina.io import load_stack_auto, load_stacks_from_files
from pyathina.models import ImageStack, same_places


class ComponentTests(unittest.TestCase):
    def test_parts_of_known_values(self) -> None:
        values = np.array([3 + 4j, -1 + 0j, -1 - 1e-30j, 0j, -2j], dtype=np.complex128)
        np.testing.assert_allclose(
            complex_data.component(values, "magnitude"), [5.0, 1.0, 1.0, 0.0, 2.0]
        )
        np.testing.assert_allclose(
            complex_data.component(values, "magnitude_squared"), [25.0, 1.0, 1.0, 0.0, 4.0]
        )
        np.testing.assert_array_equal(
            complex_data.component(values, "real"), [3.0, -1.0, -1.0, 0.0, 0.0]
        )
        np.testing.assert_array_equal(
            complex_data.component(values, "imaginary"), [4.0, 0.0, -1e-30, 0.0, -2.0]
        )
        # atan2(im, re): π for −1, −π just below it, −π/2 for −2i.
        np.testing.assert_allclose(
            complex_data.component(values, "phase"),
            [math.atan2(4.0, 3.0), math.pi, -math.pi, 0.0, -math.pi / 2],
        )
        np.testing.assert_allclose(
            complex_data.component(values, "phase", degrees=True),
            [math.degrees(math.atan2(4.0, 3.0)), 180.0, -180.0, 0.0, -90.0],
        )

    def test_part_types_follow_the_complex_type(self) -> None:
        single = np.array([1 + 1j], dtype=np.complex64)
        double = np.array([1 + 1j], dtype=np.complex128)
        for part in complex_data.COMPONENTS:
            self.assertEqual(complex_data.component(single, part).dtype, np.float32)
            self.assertEqual(complex_data.component(double, part).dtype, np.float64)

    def test_real_and_imaginary_parts_are_copies(self) -> None:
        values = np.array([1 + 2j], dtype=np.complex64)
        real = complex_data.component(values, "real")
        real[0] = 99.0
        self.assertEqual(values[0], 1 + 2j)

    def test_real_values_are_refused(self) -> None:
        with self.assertRaises(ValueError):
            complex_data.component(np.ones(3), "magnitude")
        with self.assertRaises(ValueError):
            complex_data.component(np.ones(3, dtype=complex), "modulus")

    def test_unwrap_gives_back_a_smooth_ramp(self) -> None:
        y, x = np.mgrid[0:40, 0:50]
        ramp = 0.31 * x - 0.17 * y  # −6.6 … 15.2 rad: many wraps
        values = np.exp(1j * ramp)
        unwrapped = complex_data.component(values, "phase", unwrap=True)
        # The same ramp up to one multiple of 2π for the whole image.
        offset = unwrapped - ramp
        self.assertAlmostEqual(float(np.ptp(offset)), 0.0, places=9)
        self.assertAlmostEqual(
            float(offset[0, 0] / (2 * math.pi)), round(float(offset[0, 0] / (2 * math.pi))), places=9
        )
        np.testing.assert_allclose(
            complex_data.component(values, "phase", unwrap=True, degrees=True),
            np.degrees(unwrapped),
        )

    def test_unwrap_leaves_missing_pixels_missing(self) -> None:
        y, x = np.mgrid[0:30, 0:30]
        values = np.exp(1j * 0.4 * x).astype(np.complex128)
        values[5, 7] = complex(np.nan, np.nan)
        unwrapped = complex_data.component(values, "phase", unwrap=True)
        self.assertTrue(np.isnan(unwrapped[5, 7]))
        finite = np.isfinite(unwrapped)
        offset = (unwrapped - 0.4 * x)[finite]
        self.assertAlmostEqual(float(np.ptp(offset)), 0.0, places=9)

    def test_unwrap_works_image_by_image(self) -> None:
        y, x = np.mgrid[0:20, 0:20]
        stack = np.stack([np.exp(1j * 0.5 * x), np.exp(-1j * 0.7 * y)])
        unwrapped = complex_data.component(stack, "phase", unwrap=True)
        for layer, ramp in zip(unwrapped, (0.5 * x, -0.7 * y)):
            self.assertAlmostEqual(float(np.ptp(layer - ramp)), 0.0, places=9)

    def test_unwrapped_layers_and_chunks_lie_on_the_same_turns(self) -> None:
        # Each image was unwrapped on turns of its own: a phase that goes up
        # smoothly with the energy jumped by 2π between the layers.
        y, x = np.mgrid[0:16, 0:20]
        true = np.array([[3.0 + 0.4 * z + 0.7 * t for z in range(20)] for t in range(12)])
        phase = true[..., None, None] + 0.5 * x - 0.3 * y
        for degrees, turn in ((False, 2 * np.pi), (True, 360.0)):
            for wanted in (phase[0], phase, phase.transpose(1, 0, 2, 3)):
                with self.subTest(degrees=degrees, shape=wanted.shape):
                    values = np.exp(1j * wanted)
                    values[1] = np.nan  # a layer (chunk) without values does not matter
                    unwrapped = complex_data.component(values, "phase", unwrap=True, degrees=degrees)
                    offset = unwrapped / turn - wanted / (2 * np.pi)
                    offset = offset[np.isfinite(offset)]
                    np.testing.assert_allclose(offset, np.round(offset[0]), atol=1e-6)
                    self.assertTrue(np.isnan(unwrapped[1]).all())

    def test_pixels_of_zero_tell_nothing_of_the_turns(self) -> None:
        # The phase of 0 is that of the signs of two zeros: an empty border made
        # a smooth step of 100° one of -260° in the illuminated part.
        true = np.deg2rad(60.0 + 100.0 * np.arange(6))[:, None, None]
        lit = np.zeros((16, 16))
        lit[5:11, 5:11] = 1.0
        slope = 0.3 * np.arange(16)
        for border in (0.0, complex(-0.0, 0.0), complex(-0.0, -0.0), np.nan):
            for shape in ((6, 1, 16, 16), (1, 6, 16, 16), (6, 16, 16)):
                with self.subTest(border=border, shape=shape):
                    values = np.where(lit, np.exp(1j * (true + slope)), border)
                    unwrapped = complex_data.component(
                        values.reshape(shape), "phase", unwrap=True
                    ).reshape(values.shape)
                    offset = (unwrapped - true - slope)[:, lit > 0] / (2 * np.pi)
                    np.testing.assert_allclose(offset, np.round(offset[0, 0]), atol=1e-9)
                    np.testing.assert_array_equal(unwrapped[:, lit == 0], np.angle(values)[:, lit == 0])

    def test_a_hot_pixel_does_not_choose_the_turns_between_the_layers(self) -> None:
        y, x = np.mgrid[:48, :48] - 23.5
        steps = 100.0 * np.arange(6)
        values = np.exp(1j * np.radians(steps[:, None, None] + 8.0 * x)) * (np.hypot(x, y) < 20)
        few = np.zeros((6, 48, 48), dtype=np.complex128)
        few[:, 20, 20:25] = values[:, 20, 20:25]
        for name, images in (("lit", values), ("five pixels lit", few)):
            hot = images.copy()
            hot[:, 2, 2] = 1e6  # its phase is always 0
            for magnitudes, data in (("even", images), ("hot", hot)):
                with self.subTest(name, magnitudes=magnitudes):
                    phase = complex_data.component(data, "phase", unwrap=True, degrees=True)[:, 20, 22]
                    np.testing.assert_allclose(phase - phase[0], steps, atol=1e-6)

    def test_a_dark_border_tells_little_of_the_turns(self) -> None:
        # The phase of its noise is chance, and its pixels are more than the lit
        # ones: a smooth step of 100° was one of -260°.
        true = np.deg2rad(60.0 + 100.0 * np.arange(6))[:, None, None]
        lit = np.zeros((16, 16), dtype=bool)
        lit[5:11, 5:11] = True
        for level in (1e-6, 1e-3, 1e-2):
            for seed in range(8):
                rng = np.random.default_rng(seed)
                noise = level * (rng.normal(size=(6, 16, 16)) + 1j * rng.normal(size=(6, 16, 16)))
                values = np.where(lit, np.exp(1j * true), noise).astype(np.complex64)
                for shape in ((6, 1, 16, 16), (1, 6, 16, 16), (6, 16, 16)):
                    with self.subTest(level=level, seed=seed, shape=shape):
                        unwrapped = complex_data.component(values.reshape(shape), "phase", unwrap=True)
                        offset = (unwrapped.reshape(values.shape) - true)[:, 7:9, 7:9] / (2 * np.pi)
                        np.testing.assert_allclose(offset, np.round(offset[0, 0, 0]), atol=1e-5)

    def test_the_parts_of_an_image_cut_by_a_dead_line_lie_on_the_same_turns(self) -> None:
        # Each part was on turns of its own: a step of 24° over the line was -336°.
        y, x = np.mgrid[0:24, 0:48]
        cuts = [np.zeros((24, 48), dtype=bool) for _ in range(4)]
        cuts[0][:, 23] = cuts[1][:, 23:25] = cuts[2][11] = cuts[3][:, 30] = cuts[3][5] = True
        for dead in (0.0, complex(-0.0, 0.0), np.nan, complex(np.nan, np.nan)):
            for start, along_x, along_y in ((0, 12, 0), (100, -12, 3), (100, 6, -20), (-50, 25, 10), (170, 0, 0)):
                true = np.deg2rad(start + along_x * x + along_y * y)
                for cut in cuts:
                    with self.subTest(dead=dead, start=start, along_x=along_x, cut=int(cut.sum())):
                        values = np.where(cut, dead, np.exp(1j * (true + 0.9 * np.arange(3)[:, None, None])))
                        unwrapped = complex_data.component(values, "phase", unwrap=True)
                        offset = (unwrapped - true - 0.9 * np.arange(3)[:, None, None])[:, ~cut] / (2 * np.pi)
                        np.testing.assert_allclose(offset, np.round(offset[0, 0]), atol=1e-9)
                        np.testing.assert_array_equal(unwrapped[:, cut], np.angle(values)[:, cut])

    def test_a_missing_image_does_not_put_others_on_another_turn(self) -> None:
        # The first layers of the chunks were compared, whichever these were: one
        # missing image, and layer 1 of a chunk was taken for layer 0.
        y, x = np.mgrid[0:6, 0:7]
        for step_t, step_z in ((100.0, 100.0), (-100.0, -100.0), (170.0, 10.0), (60.0, -150.0)):
            true = step_t * np.arange(4)[:, None] + step_z * np.arange(3)
            for missing in ([], [(1, 0)], [(0, 0)], [(0, 1)], [(2, 1), (1, 0)], [(3, 2)], [(1, 0), (1, 1)]):
                with self.subTest(step_t=step_t, step_z=step_z, missing=missing):
                    values = np.exp(1j * (np.deg2rad(true)[..., None, None] + 0.2 * x - 0.1 * y))
                    for place in missing:
                        values[place] = complex(np.nan, np.nan)
                    unwrapped = complex_data.component(values, "phase", unwrap=True, degrees=True)
                    offset = (unwrapped[:, :, 2, 3] - true - np.degrees(0.6 - 0.2)) / 360.0
                    offset = offset[np.isfinite(offset)]
                    self.assertEqual(offset.size, 12 - len(missing))
                    np.testing.assert_allclose(offset, np.round(offset[0]), atol=1e-9)

    def test_unwrap_takes_values_in_any_memory_order(self) -> None:
        # 4D values with other axes first in memory came back as whatever the
        # memory held.
        y, x = np.mgrid[0:12, 0:15]
        phase = 0.5 * x - 0.3 * y + 0.4 * np.arange(6).reshape(3, 2, 1, 1)
        for order in ((3, 2, 1, 0), (1, 0, 2, 3), (2, 3, 0, 1)):
            stored = np.ascontiguousarray(np.exp(1j * phase).transpose(order))
            values = stored.transpose(np.argsort(order))
            with self.subTest(order=order):
                offset = (complex_data.component(values, "phase", unwrap=True) - phase) / (2 * np.pi)
                np.testing.assert_allclose(offset, np.round(offset.flat[0]), atol=1e-9)

    def test_view_images(self) -> None:
        values = np.array([[3 + 4j, -1j]], dtype=np.complex64)
        np.testing.assert_allclose(complex_data.view_image(values, "colour"), [[5.0, 1.0]])
        np.testing.assert_allclose(
            complex_data.view_image(values, "phase", degrees=True), [[53.130102, -90.0]], rtol=1e-6
        )
        with self.assertRaises(ValueError):
            complex_data.view_image(values, "hue")


class ColourTests(unittest.TestCase):
    def test_hue_matches_hsv_with_phase_zero_cyan(self) -> None:
        phase = np.linspace(-math.pi, math.pi, 721)
        expected = hsv_to_rgb(
            np.stack([np.mod(phase / (2 * math.pi) + 0.5, 1.0), np.ones_like(phase), np.ones_like(phase)], axis=-1)
        )
        np.testing.assert_allclose(complex_data.hue_rgb(phase), expected, atol=1e-6)
        np.testing.assert_allclose(complex_data.hue_rgb(np.array([0.0])), [[0.0, 1.0, 1.0]])
        np.testing.assert_allclose(complex_data.hue_rgb(np.array([math.pi, -math.pi])), [[1, 0, 0], [1, 0, 0]], atol=1e-12)

    def test_missing_phase_is_black(self) -> None:
        np.testing.assert_array_equal(complex_data.hue_rgb(np.array([np.nan])), [[0.0, 0.0, 0.0]])

    def test_colour_image_brightness_follows_the_levels(self) -> None:
        hue = complex_data.hue_rgb(np.zeros(4))  # cyan
        magnitude = np.array([1.0, 2.0, 3.0, np.nan], dtype=np.float32)
        rgba = complex_data.colour_rgba(hue, magnitude, 1.0, 3.0)
        np.testing.assert_array_equal(
            rgba,
            [[0, 0, 0, 255], [0, 128, 128, 255], [0, 255, 255, 255], [0, 0, 0, 0]],
        )
        # Beyond the levels: clipped.
        clipped = complex_data.colour_rgba(hue[:2], np.array([0.0, 9.0]), 1.0, 3.0)
        np.testing.assert_array_equal(clipped[:, :3], [[0, 0, 0], [0, 255, 255]])

    def test_wheel_is_dark_in_the_middle_and_cyan_on_the_right(self) -> None:
        wheel = complex_data.wheel_rgba(101)
        self.assertEqual(wheel.shape, (101, 101, 4))
        np.testing.assert_array_equal(wheel[50, 50, :3], [0, 0, 0])
        right = wheel[50, 99]
        self.assertGreater(right[3], 0)
        self.assertLess(int(right[0]), 10)
        self.assertGreater(int(right[1]), 230)
        self.assertGreater(int(right[2]), 230)
        self.assertEqual(int(wheel[0, 0, 3]), 0)  # outside the disk


class CombineTests(unittest.TestCase):
    def test_real_and_imaginary_parts_are_kept_exactly(self) -> None:
        real = np.array([1.5, -2.25, np.nan], dtype=np.float32)
        imag = np.array([0.1, 7.0, 1.0], dtype=np.float32)
        result = complex_data.combine_values(real, imag, "real_imaginary")
        self.assertEqual(result.dtype, np.complex64)
        np.testing.assert_array_equal(result.real, real)
        np.testing.assert_array_equal(result.imag, imag)

    def test_magnitude_and_phase(self) -> None:
        magnitude = np.array([2.0, 1.0, 3.0])
        phase = np.array([math.pi / 2, math.pi, -math.pi / 4])
        result = complex_data.combine_values(magnitude, phase, "magnitude_phase")
        self.assertEqual(result.dtype, np.complex128)
        np.testing.assert_allclose(
            result,
            [2j, -1.0, 3 * (math.sqrt(0.5) - 1j * math.sqrt(0.5))],
            atol=1e-15,
        )
        degrees = complex_data.combine_values(magnitude, np.degrees(phase), "magnitude_phase", degrees=True)
        np.testing.assert_allclose(degrees, result, atol=1e-15)

    def test_types(self) -> None:
        f32 = np.ones(2, dtype=np.float32)
        self.assertEqual(complex_data.combine_values(f32, f32, "real_imaginary").dtype, np.complex64)
        self.assertEqual(
            complex_data.combine_values(np.ones(2, dtype=np.int16), f32, "real_imaginary").dtype,
            np.complex64,
        )
        self.assertEqual(
            complex_data.combine_values(f32, np.ones(2), "real_imaginary").dtype, np.complex128
        )
        with self.assertRaises(ValueError):
            complex_data.combine_values(f32, f32 * 1j, "real_imaginary")
        with self.assertRaises(ValueError):
            complex_data.combine_values(f32, np.ones(3, dtype=np.float32), "real_imaginary")

    def test_extract_then_combine_gives_the_values_back(self) -> None:
        rng = np.random.default_rng(4)
        values = (rng.normal(size=(2, 6, 5)) + 1j * rng.normal(size=(2, 6, 5))).astype(np.complex128)
        stack = ImageStack(values, name="obj").with_linear_axis_ranges(
            x_range=(0.0, 1.0), y_range=(2.0, 3.0)
        )
        stack.data_array.attrs["units"] = "a.u."
        magnitude = complex_data.extract_stack(stack, "magnitude")
        phase = complex_data.extract_stack(stack, "phase", degrees=True)
        self.assertEqual(magnitude.name, "obj_magnitude")
        self.assertEqual(phase.name, "obj_phase_deg")
        self.assertEqual(magnitude.data_array.attrs["units"], "a.u.")
        self.assertEqual(phase.data_array.attrs["units"], "°")
        np.testing.assert_array_equal(magnitude.x_coords, stack.x_coords)
        polar = complex_data.combine_stacks(magnitude, phase, "magnitude_phase", degrees=True)
        np.testing.assert_allclose(polar.data, values, rtol=0, atol=1e-12)
        self.assertEqual(polar.name, "obj_complex")
        self.assertEqual(polar.data_array.attrs[complex_data.COMPLEX_METADATA_KEY]["mode"], "magnitude_phase")
        real = complex_data.extract_stack(stack, "real")
        imag = complex_data.extract_stack(stack, "imaginary")
        cartesian = complex_data.combine_stacks(real, imag, "real_imaginary")
        np.testing.assert_array_equal(cartesian.data, values)
        squared = complex_data.extract_stack(stack, "magnitude_squared")
        self.assertEqual(squared.data_array.attrs["units"], "a.u.²")
        np.testing.assert_allclose(squared.data, values.real ** 2 + values.imag ** 2)

    def test_combine_checks_size_and_axes(self) -> None:
        first = ImageStack(np.ones((1, 4, 5), dtype=np.float32), name="a")
        with self.assertRaisesRegex(ValueError, "same size"):
            complex_data.combine_stacks(first, ImageStack(np.ones((1, 5, 4)), name="b"), "real_imaginary")
        shifted = ImageStack(np.ones((1, 4, 5)), name="b").with_linear_axis_ranges(
            x_range=(10.0, 14.0), y_range=(0.0, 3.0)
        )
        with self.assertRaisesRegex(ValueError, "x axes"):
            complex_data.combine_stacks(first, shifted, "real_imaginary")
        with self.assertRaisesRegex(ValueError, "complex"):
            complex_data.combine_stacks(
                ImageStack(np.ones((1, 4, 5), dtype=complex), name="c"), first, "real_imaginary"
            )
        with self.assertRaisesRegex(ValueError, "not hold complex"):
            complex_data.extract_stack(first, "phase")

    def test_axes_are_compared_by_their_steps_in_any_unit(self) -> None:
        # In seconds (metres) any two axes below 1e-9 counted as the same.
        def stack(axis, values, name, unit="s"):
            result = ImageStack(np.ones((6, 6, 6)), name=name)
            result.data_array = result.data_array.assign_coords({axis: (axis, values, {"units": unit})})
            return ImageStack.from_xarray(result.data_array, name=name)

        delays = 1e-11 * np.arange(6)
        for axis in "xyz":
            first = stack(axis, delays, "magnitude")
            for other in (delays[::-1], delays + 5e-10, 1.1 * delays):
                with self.subTest(axis, other=other[0]), self.assertRaisesRegex(ValueError, "axes"):
                    complex_data.combine_stacks(first, stack(axis, other, "phase"), "magnitude_phase")
            # Read back in single precision, or a hair beside 0: the same.
            for same in (delays.astype(np.float32), delays - 1e-17):
                complex_data.combine_stacks(first, stack(axis, same, "phase"), "magnitude_phase")
            # The same numbers in another unit are other places; without a unit they are taken as they are.
            with self.assertRaisesRegex(ValueError, "axes"):
                complex_data.combine_stacks(first, stack(axis, delays, "phase", "ps"), "magnitude_phase")
            complex_data.combine_stacks(first, stack(axis, delays, "phase", ""), "magnitude_phase")

    def test_axes_far_from_the_origin_are_compared_by_their_steps(self) -> None:
        # At 1 mm a millionth of the value is more than the whole image of six
        # pixels of 0.1 nm: one stored the other way round was taken.
        def stack(axis, values, name, unit="nm"):
            result = ImageStack(np.ones((6, 6, 6)), name=name)
            result.data_array = result.data_array.assign_coords({axis: (axis, values, {"units": unit})})
            return ImageStack.from_xarray(result.data_array, name=name)

        for origin in (0.0, 1e5, -1e6):
            for axis in "xyz":
                places = origin + 0.1 * np.arange(6)
                first = stack(axis, places, "magnitude")
                for other in (places[::-1], places + 0.1, places - 0.1):
                    with self.subTest(axis, origin=origin, other=other[0]), self.assertRaisesRegex(ValueError, "axes"):
                        complex_data.combine_stacks(first, stack(axis, other, "phase"), "magnitude_phase")
                for same, unit in ((places, "nm"), (places / 1000.0, "µm")):
                    complex_data.combine_stacks(first, stack(axis, same, "phase", unit), "magnitude_phase")

    def test_axes_read_back_from_a_motor_are_the_same_as_written(self) -> None:
        # The smallest step of such an axis is its jitter: what single precision
        # or a text file keeps of it was taken for another axis.
        rng = np.random.default_rng(3)
        jitter = rng.normal(0.0, 2e-4, 24)
        scan = 700.0 + 0.1 * np.arange(24) + jitter
        repeated = 700.0 + 0.5 * np.repeat(np.arange(8), 3) + jitter
        one_energy = 700.0 + jitter
        gap = np.array([0.0, 0.1, 0.2, 1000.0])
        # Steps of 10 fs, then coarse ones up to 1 ns.
        delays = np.concatenate((0.01 * np.arange(41), [0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]))
        read_back = 700.0 + 0.0002 * np.random.default_rng(3).uniform(-1.0, 1.0, 20)
        for name, own, other, same in (
            ("single precision", scan, scan.astype(np.float32), True),
            ("three decimals", scan, np.round(scan, 3), True),
            ("six digits", scan, np.array([float(f"{value:g}") for value in scan]), True),
            ("each energy three times", repeated, repeated.astype(np.float32), True),
            ("each energy three times, three decimals", repeated, np.round(repeated, 3), True),
            ("images at one energy", one_energy, one_energy.astype(np.float32), True),
            ("images at one energy, read back to 0.2 meV", read_back, read_back.astype(np.float32), True),
            ("images at one energy, to three decimals", read_back, np.round(read_back, 3), True),
            ("fine and coarse delays", delays, delays.astype(np.float32), True),
            ("one image", np.array([700.0002]), np.array([700.0]), True),
            ("no value", np.array([np.nan, 1.0, 2.0]), np.array([np.nan, 1.0, 2.0]), True),
            ("a step further", scan, scan + 0.1, False),
            ("half a step further", scan, scan + 0.05, False),
            ("backwards", scan, scan[::-1], False),
            ("a finer scan", 700.0 + 0.001 * np.arange(6), 700.005 + 0.001 * np.arange(6), False),
            ("another length", scan, scan[1:], False),
            ("two exchanged before a large gap", gap, gap[[0, 2, 1, 3]], False),
            ("delays a fine step later", delays, delays + 0.01, False),
            ("delays in seconds, a part of a step later", 1e-12 * delays, 1e-12 * (delays + 0.003), False),
            ("400 fs backwards", 1e-13 * np.arange(5), 1e-13 * np.arange(5)[::-1], False),
        ):
            with self.subTest(name):
                self.assertIs(same_places(own, other), same)
                self.assertIs(same_places(other, own), same)

    def test_a_magnitude_squared_gives_its_square_root(self) -> None:
        z = np.array([[[3 + 4j, -1j], [2.0, 5j]]])
        source = ImageStack(z, name="q")
        for units, squared in (("nm", "nm²"), ("a/b", "(a/b)²"), ("", "")):
            source.data_array.attrs["units"] = units
            parts = [complex_data.extract_stack(source, part) for part in ("magnitude_squared", "phase")]
            self.assertEqual(complex_data.extracted_part(parts[0]), "magnitude_squared")
            self.assertEqual(parts[0].data_array.attrs["units"], squared)
            back = complex_data.combine_stacks(*parts, "magnitude_phase", squared=True)
            np.testing.assert_allclose(back.data, z, atol=1e-12)
            self.assertEqual(back.data_array.attrs["units"], units)
        self.assertEqual(complex_data.extracted_part(source), "")

    def test_combined_name(self) -> None:
        self.assertEqual(complex_data.combined_name("obj_magnitude", "obj_phase"), "obj_complex")
        self.assertEqual(complex_data.combined_name("obj real", "obj imag"), "obj_complex")
        self.assertEqual(complex_data.combined_name("scan [amplitude]", "scan [phase]"), "scan_complex")
        self.assertEqual(complex_data.combined_name("picture", "texture"), "picture_complex")
        self.assertEqual(complex_data.combined_name("a_phase", "b_magnitude"), "a_phase_complex")


class CastGuardTests(unittest.TestCase):
    def test_casting_complex_to_real_raises(self) -> None:
        values = np.array([1 + 2j])
        with warnings.catch_warnings():
            complex_data.install_cast_guard()
            with self.assertRaises(complex_data.ComplexWarning):
                np.asarray(values, dtype=np.float64)
            with self.assertRaises(complex_data.ComplexWarning):
                values.astype(np.float32)
            # Asking for a part is fine.
            np.testing.assert_array_equal(values.real, [1.0])


class ComplexFileTests(unittest.TestCase):
    @unittest.skipIf(hdf5_parallel.WORKERS < 2, "needs two cores")
    def test_parallel_compression_keeps_complex_values(self) -> None:
        rng = np.random.default_rng(2)
        shape = (2, 700, 800)  # above the parallel threshold
        data = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "complex.h5"
            with h5py.File(path, "w") as h5:
                hdf5_parallel.write_compressed(h5, "data", data)
            with h5py.File(path, "r") as h5:
                dataset = h5["data"]
                np.testing.assert_array_equal(dataset[()], data)  # plain HDF5
                self.assertIsNotNone(hdf5_parallel._parallel_filters(dataset))
                fast = hdf5_parallel.read_array(dataset)
                one = hdf5_parallel.read_array(dataset, 1)
        self.assertEqual(fast.dtype, np.complex64)
        np.testing.assert_array_equal(fast, data)
        np.testing.assert_array_equal(one, data[1])

    def test_three_or_four_complex_images_of_a_tiff_are_no_colours(self) -> None:
        # tifffile writes them as RGB: the file could not be opened.
        rng = np.random.default_rng(4)
        with tempfile.TemporaryDirectory() as directory, warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            for layers in (3, 4, 5):
                for stored in (np.complex64, np.complex128):
                    with self.subTest(layers=layers, stored=stored):
                        path = Path(directory) / f"{layers}_{np.dtype(stored)}.tif"
                        values = (rng.normal(size=(layers, 24, 30)) + 1j * rng.normal(size=(layers, 24, 30))).astype(stored)
                        tifffile.imwrite(path, values)
                        stack = load_stack_auto(path)
                        self.assertEqual(stack.data.dtype, np.complex64)
                        np.testing.assert_array_equal(stack.data, values.astype(np.complex64))
                        self.assertNotIn("source_color_mode", stack.data_array.attrs)

    def test_numpy_and_tiff_files_stay_complex(self) -> None:
        # As HDF5 files do. The imaginary parts were refused in the program,
        # and dropped by "pyathina cli import".
        values = np.arange(2 * 3 * 4 * 5).reshape(2, 3, 4, 5) * (1 + 2j)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for stored in (np.complex64, np.complex128):
                np.save(folder / "stack.npy", values[0].astype(stored))
                np.save(folder / "chunks.npy", values.astype(stored))
                tifffile.imwrite(
                    folder / "stack.tif", values[0].astype(stored), photometric="minisblack"
                )
                tifffile.imwrite(
                    folder / "chunks.tif",
                    values.astype(stored),
                    photometric="minisblack",
                    metadata={"axes": "TZYX"},
                )
                for limit in ("", "1"):  # in memory, and 4D read on demand
                    with patch.dict(
                        os.environ,
                        {"PYATHINA_ON_DEMAND_BYTES": limit, "PYATHINA_TEMP_DIR": directory},
                    ):
                        for name in ("stack.npy", "chunks.npy", "stack.tif", "chunks.tif"):
                            with self.subTest(name=name, stored=stored, limit=limit):
                                stack = load_stack_auto(folder / name)
                                self.assertEqual(stack.data.dtype, np.complex64)
                                np.testing.assert_array_equal(
                                    stack.data, values if "chunks" in name else values[0]
                                )
                                self.assertEqual(
                                    ondemand.is_on_demand(stack.data),
                                    "chunks" in name and limit == "1",
                                )
                                del stack
            gc.collect()  # Windows deletes no file that is in use
            both = load_stacks_from_files([folder / "stack.npy", folder / "stack.tif"])
            self.assertEqual(both.data.shape, (6, 4, 5))
            np.testing.assert_array_equal(both.data[3:], values[0])


if __name__ == "__main__":
    unittest.main()
