from __future__ import annotations

import unittest

import numpy as np

from pyAthina.models import ImageStack
from pyAthina.region_operations import (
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
