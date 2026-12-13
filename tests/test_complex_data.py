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
from pyathina.models import ImageStack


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
