from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import tifffile

from pyathina.image_operations import rgb_stack_to_grayscale
from pyathina.io import load_stack_from_tiff, rgb_to_grayscale
from pyathina.models import ImageStack


class RgbTiffTests(unittest.TestCase):
    def test_rgb_tiff_imports_as_one_luminance_image(self) -> None:
        rgb = np.zeros((5, 7, 3), dtype=np.uint8)
        rgb[..., 0] = 100
        rgb[..., 1] = 50
        rgb[..., 2] = 25
        with TemporaryDirectory() as directory:
            path = Path(directory) / "colour.tiff"
            tifffile.imwrite(path, rgb, photometric="rgb")
            stack = load_stack_from_tiff(path)
        self.assertEqual(stack.data.shape, (1, 5, 7))
        self.assertTrue(
            np.allclose(stack.data[0], 100 * 0.2126 + 50 * 0.7152 + 25 * 0.0722)
        )
        self.assertEqual(stack.data_array.attrs["source_color_mode"], "RGB")

    def test_three_page_scalar_tiff_remains_a_stack(self) -> None:
        images = np.arange(3 * 5 * 7, dtype=np.uint16).reshape(3, 5, 7)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "stack.tiff"
            tifffile.imwrite(path, images, photometric="minisblack")
            stack = load_stack_from_tiff(path)
        self.assertEqual(stack.data.shape, images.shape)
        self.assertNotIn("source_color_mode", stack.data_array.attrs)

    def test_planar_rgb_conversion_and_legacy_operation(self) -> None:
        planar = np.stack(
            [
                np.full((4, 6), 10.0),
                np.full((4, 6), 20.0),
                np.full((4, 6), 30.0),
            ]
        )
        expected = 10 * 0.2126 + 20 * 0.7152 + 30 * 0.0722
        self.assertTrue(np.allclose(rgb_to_grayscale(planar, 0), expected))
        result = rgb_stack_to_grayscale(ImageStack(planar))
        self.assertEqual(result.data.shape, (1, 4, 6))
        self.assertTrue(np.allclose(result.data[0], expected))


if __name__ == "__main__":
    unittest.main()
