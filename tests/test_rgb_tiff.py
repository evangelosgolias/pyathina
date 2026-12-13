from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import tifffile
from PIL import Image

from pyathina.image_operations import rgb_stack_to_grayscale
from pyathina.io import (
    _pillow_tiff_pages,
    import_remarks,
    load_stack_from_tiff,
    rgb_to_grayscale,
    save_stack_tiff,
)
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

    def test_written_layers_are_no_colours(self) -> None:
        # The headless alignment's output: tifffile took a stack of three or
        # four layers for one RGB(A) picture.
        for n_images in (2, 3, 4, 5):
            images = np.arange(n_images * 5 * 7, dtype=np.float32).reshape(n_images, 5, 7)
            with self.subTest(n_images=n_images), TemporaryDirectory() as directory:
                path = Path(directory) / "aligned.tif"
                save_stack_tiff(path, images)
                with tifffile.TiffFile(path) as tiff:
                    kinds = [page.photometric.name for page in tiff.pages]
                self.assertEqual(kinds, ["MINISBLACK"] * n_images)
                np.testing.assert_array_equal(load_stack_from_tiff(path).data, images)

    def test_pages_written_one_by_one_are_layers(self) -> None:
        # tifffile's plain loop: each page is a series, and only the first
        # one came in.
        images = np.arange(5 * 6 * 7, dtype=np.uint16).reshape(5, 6, 7)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "loop.tiff"
            with tifffile.TiffWriter(path) as tiff:
                for image in images:
                    tiff.write(image)
            stack = load_stack_from_tiff(path)
            np.testing.assert_array_equal(stack.data, images)
            self.assertEqual(import_remarks([stack]), "")

            # Two stacks, and images of another size and type between them.
            with tifffile.TiffWriter(path) as tiff:
                tiff.write(images[:2], photometric="minisblack")
                tiff.write(np.zeros((4, 4), dtype=np.uint16))
                tiff.write(images[:3].astype(np.float32), photometric="minisblack")
                tiff.write(images[2:], photometric="minisblack")
            stack = load_stack_from_tiff(path)
            np.testing.assert_array_equal(stack.data, images)
            self.assertEqual(
                import_remarks([stack]),
                "; 4 image(s) of another size, type or series left out",
            )

            # No tifffile metadata, and every other page compressed: two
            # series of every other page.
            with tifffile.TiffWriter(path) as tiff:
                for number, image in enumerate(images):
                    tiff.write(
                        image, metadata=None, compression="zlib" if number % 2 else None
                    )
            np.testing.assert_array_equal(load_stack_from_tiff(path).data, images)

            colours = np.zeros((4, 6, 7, 3), dtype=np.uint8)
            colours[..., 1] = np.arange(4)[:, None, None] * 10  # green only
            with tifffile.TiffWriter(path) as tiff:
                for image in colours:
                    tiff.write(image, photometric="rgb")
            stack = load_stack_from_tiff(path)
            self.assertEqual(stack.data.shape, (4, 6, 7))
            np.testing.assert_allclose(
                stack.data[:, 0, 0], np.arange(4) * 10 * 0.7152, rtol=1e-6
            )

    def test_imagej_channels_are_layers(self) -> None:
        # Three or four were mixed into one gray image, the fourth dropped.
        for count in (2, 3, 4, 5):
            images = np.arange(count * 6 * 7, dtype=np.uint16).reshape(count, 6, 7)
            with self.subTest(count=count), TemporaryDirectory() as directory:
                path = Path(directory) / "channels.tif"
                tifffile.imwrite(path, images, imagej=True, metadata={"axes": "CYX"})
                stack = load_stack_from_tiff(path)
                np.testing.assert_array_equal(stack.data, images)
                self.assertNotIn("source_color_mode", stack.data_array.attrs)

    def test_gray_with_transparency_and_more_samples(self) -> None:
        # Each row came as a layer of 7 x 2 pixels (2026-12-13).
        gray = np.arange(6 * 7, dtype=np.uint8).reshape(6, 7)
        alpha = Image.new("L", (7, 6), 255)
        picture = Image.merge("LA", (Image.fromarray(gray), alpha))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "gray.tif"
            for options in ({}, {"compression": "tiff_lzw"}):
                picture.save(path, **options)
                np.testing.assert_array_equal(load_stack_from_tiff(path).data, gray[None])
            pages = [Image.merge("LA", (Image.fromarray(gray + k), alpha)) for k in (1, 2)]
            picture.save(path, save_all=True, append_images=pages)
            stack = load_stack_from_tiff(path)
            np.testing.assert_array_equal(stack.data, [gray, gray + 1, gray + 2])
            self.assertNotIn("source_color_mode", stack.data_array.attrs)
            # A detector's samples, in each pixel or one image after another.
            for count in (2, 5):
                images = np.arange(count * 6 * 7, dtype=np.uint16).reshape(count, 6, 7)
                for planar, data in (("contig", np.moveaxis(images, 0, -1)), ("separate", images)):
                    with self.subTest(count=count, planar=planar):
                        tifffile.imwrite(path, data, photometric="minisblack", planarconfig=planar)
                        np.testing.assert_array_equal(load_stack_from_tiff(path).data, images)

    def test_lzw_pages(self) -> None:
        # tifffile needs the imagecodecs package for them.
        values = np.arange(3 * 60 * 70).reshape(3, 60, 70)
        for dtype in (np.uint8, np.uint16, np.int32, np.float32):
            images = (values * 37 % 251 * (1 if dtype is np.uint8 else 200)).astype(dtype)
            if dtype is np.float32:
                images /= 7
            with self.subTest(dtype=dtype), TemporaryDirectory() as directory:
                path = Path(directory) / "lzw.tif"
                first, *others = (Image.fromarray(image) for image in images)
                first.save(
                    path, compression="tiff_lzw", save_all=True, append_images=others
                )
                with tifffile.TiffFile(path) as tiff:
                    self.assertEqual(tiff.pages[0].compression.name, "LZW")
                stack = load_stack_from_tiff(path, dtype=images.dtype)
                np.testing.assert_array_equal(stack.data, images)
        colours = np.full((6, 7, 3), (100, 50, 25), dtype=np.uint8)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "colour.tif"
            Image.fromarray(colours).save(path, compression="tiff_lzw")
            stack = load_stack_from_tiff(path)
            self.assertEqual(stack.data.shape, (1, 6, 7))
            np.testing.assert_allclose(
                stack.data, 100 * 0.2126 + 50 * 0.7152 + 25 * 0.0722, rtol=1e-6
            )
            self.assertEqual(stack.data_array.attrs["source_color_mode"], "RGB")

    def test_pillow_is_not_asked_for_pages_it_would_change(self) -> None:
        gray = np.arange(6 * 7, dtype=np.uint8).reshape(6, 7)
        colour = np.arange(6 * 7 * 4).reshape(6, 7, 4)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "page.tif"
            for changed, image, options in (
                ("", gray, {}),
                ("", (gray * 1000.0).astype(np.uint16), {"byteorder": ">"}),
                ("inverted", gray, {"photometric": "miniswhite"}),
                ("turned", gray, {"extratags": [(274, 3, 1, 6, True)]}),
                ("bytes swapped when compressed", gray.astype(np.float32), {"byteorder": ">"}),
                ("as float32", gray.astype(np.float64), {}),
                ("at 8 bits", colour[..., :3].astype(np.uint16), {"photometric": "rgb"}),
                (
                    "divided by alpha",
                    colour.astype(np.uint8),
                    {"photometric": "rgb", "extrasamples": ["assocalpha"]},
                ),
            ):
                options = {"photometric": "minisblack", **options}
                tifffile.imwrite(path, image, **options)
                with self.subTest(changed=changed), tifffile.TiffFile(path) as tiff:
                    read = _pillow_tiff_pages(path, list(tiff.series[0].pages))
                    if changed:
                        self.assertIsNone(read)
                    else:
                        np.testing.assert_array_equal(read, image[np.newaxis])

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
