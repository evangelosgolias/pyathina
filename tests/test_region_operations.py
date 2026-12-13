from __future__ import annotations

import unittest

import numpy as np
import xarray as xr

from pyathina.analysis import area_mask
from pyathina.models import ImageStack
from pyathina.region_operations import (
    format_region_statistics,
    partition_pixels,
    partition_stack,
    region_pixels,
    region_statistics,
)


def make_stack() -> ImageStack:
    data = np.arange(2 * 10 * 12, dtype=float).reshape(2, 10, 12)
    return ImageStack(data, name="w")


class PartitionTests(unittest.TestCase):
    def test_even_and_square_sizes_follow_igor(self) -> None:
        self.assertEqual(partition_pixels(7, 5), (6, 4))
        self.assertEqual(partition_pixels(7, 5, even=False), (7, 5))
        self.assertEqual(partition_pixels(9, 6, square=True), (6, 6))
        self.assertEqual(partition_pixels(9, 7, square=True), (6, 6))
        with self.assertRaises(ValueError):
            partition_pixels(1, 1)

    def test_partition_keeps_the_top_left_corner_and_coordinates(self) -> None:
        stack = make_stack()
        region = (1.0, 2.0, 5.0, 4.0)
        x0, y0, width, height = region_pixels(stack, region)
        result = partition_stack(stack, region, source_name="w")
        self.assertEqual(result.data.shape, (2, height - height % 2, width - width % 2))
        np.testing.assert_array_equal(
            result.data, stack.data[:, y0:y0 + result.data.shape[1], x0:x0 + result.data.shape[2]]
        )
        np.testing.assert_allclose(result.x_coords, stack.x_coords[x0:x0 + result.data.shape[2]])

    def test_square_and_single_layer(self) -> None:
        stack = make_stack()
        square = partition_stack(stack, (1.0, 2.0, 5.0, 4.0), source_name="w", square=True)
        self.assertEqual(square.data.shape[1], square.data.shape[2])
        layer = partition_stack(stack, (1.0, 2.0, 5.0, 4.0), source_name="w", layer=1)
        self.assertEqual(layer.n_images, 1)
        np.testing.assert_array_equal(layer.data[0], partition_stack(stack, (1.0, 2.0, 5.0, 4.0), source_name="w").data[1])

    def test_region_outside_the_image_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            partition_stack(make_stack(), (100.0, 100.0, 5.0, 5.0), source_name="w")


class WholePixelTests(unittest.TestCase):
    """An area whose borders are pixel borders has those pixels, whatever the
    scale: x + width came out a hair past the border now and then, and one
    more row or column counted (2026-12-13; about 1 area in 100 on a scale of
    0.02 µm a pixel, 4 on an axis from high to low)."""

    def axes(self):
        for spacing, start in ((1.0, 0.0), (0.02, 0.0), (0.0137, 5.0), (-0.02, 3.0), (5 / 1024, 0.0), (25 / 1023, 0.0)):
            coords = start + spacing * np.arange(300)
            yield spacing, coords, ImageStack.from_xarray(xr.DataArray(
                np.zeros((1, 300, 300)), dims=("z", "y", "x"), coords={"z": [0.0], "y": coords, "x": coords}
            ))

    def test_rectangles(self) -> None:
        rng = np.random.default_rng(5)
        for spacing, coords, stack in self.axes():
            for _ in range(500):
                (x0, x1), (y0, y1) = (sorted(rng.choice(301, 2, replace=False)) for _axis in "xy")
                pixels = (int(x0), int(y0), int(x1 - x0), int(y1 - y0))
                # Its borders as someone would type them, and as athina has them.
                typed = tuple(
                    float(v) for v in (
                        coords[0] + spacing * (x0 - 0.5), coords[0] + spacing * (y0 - 0.5),
                        spacing * pixels[2], spacing * pixels[3],
                    )
                )
                for area in (typed, stack.pixel_roi_to_physical(pixels)):
                    with self.subTest(spacing=spacing, pixels=pixels, area=area):
                        self.assertEqual(stack.physical_roi_to_pixel(area), pixels)
                        # The mask of Z-profiles and spectra, code of its own.
                        mask = area_mask({"type": "rectangle", "bounds": area}, coords, coords)
                        self.assertEqual(int(mask.sum()), pixels[2] * pixels[3])
                        self.assertTrue(mask[y0:y1, x0:x1].all())

    def test_a_hundredth_of_a_pixel_still_counts(self) -> None:
        for spacing, coords, stack in self.axes():
            for x0, width in ((10, 5), (200, 99)):
                bounds = (
                    coords[0] + spacing * (x0 - 0.51), coords[0] + spacing * (x0 - 0.5),
                    spacing * (width + 0.02), spacing * width,
                )
                with self.subTest(spacing=spacing, x0=x0):
                    self.assertEqual(stack.physical_roi_to_pixel(bounds), (x0 - 1, x0, width + 2, width))
                    mask = area_mask({"type": "rectangle", "bounds": bounds}, coords, coords)
                    self.assertEqual(int(mask.sum()), (width + 2) * width)

    def test_circles(self) -> None:
        # Their outermost pixels lie exactly on the outline.
        rng = np.random.default_rng(6)
        rows, columns = np.ogrid[:300, :300]
        for spacing, coords, _stack in self.axes():
            for _ in range(60):
                radius = int(rng.integers(2, 30))
                x, y = (int(v) for v in rng.integers(radius + 1, 299 - radius, 2))
                bounds = (
                    coords[x] - spacing * radius, coords[y] - spacing * radius, 2 * spacing * radius, 2 * spacing * radius
                )
                with self.subTest(spacing=spacing, radius=radius, x=x, y=y):
                    np.testing.assert_array_equal(
                        area_mask({"type": "circle", "bounds": bounds}, coords, coords),
                        (columns - x) ** 2 + (rows - y) ** 2 <= radius**2,  # whole numbers
                    )


class StatisticsTests(unittest.TestCase):
    def test_statistics_match_numpy_on_the_chosen_layer(self) -> None:
        stack = make_stack()
        stack.data[1, 3, 2] = np.nan
        region = (1.0, 2.0, 5.0, 4.0)
        x0, y0, width, height = region_pixels(stack, region)
        values = stack.data[1, y0:y0 + height, x0:x0 + width]
        finite = values[np.isfinite(values)]
        stats = region_statistics(stack, region, 1)
        self.assertEqual(stats["npnts"], finite.size)
        self.assertEqual(stats["numNaNs"], 1)
        self.assertAlmostEqual(stats["avg"], float(np.mean(finite)))
        self.assertAlmostEqual(stats["sdev"], float(np.std(finite, ddof=1)))
        self.assertAlmostEqual(stats["sum"], float(np.sum(finite)))
        self.assertEqual(stats["min"], float(np.nanmin(values)))
        self.assertEqual(stats["max"], float(np.nanmax(values)))
        row, col = np.unravel_index(np.nanargmax(values), values.shape)
        self.assertEqual(
            stats["maxloc"], (float(stack.x_coords[x0 + col]), float(stack.y_coords[y0 + row]))
        )
        text = format_region_statistics(stats, "w")
        self.assertIn("V_avg", text)
        self.assertIn("layer = 1", text)


if __name__ == "__main__":
    unittest.main()
