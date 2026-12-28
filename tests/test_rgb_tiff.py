from __future__ import annotations

from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
import warnings

import numpy as np
import tifffile
from PIL import Image

from pyathina.experiment import Experiment
from pyathina.image_operations import rgb_stack_to_grayscale
from pyathina.io import (
    _pillow_tiff_pages,
    import_remarks,
    load_stack_from_tiff,
    load_stacks_from_files,
    rgb_to_grayscale,
    save_stack_tiff,
)
from pyathina.models import ImageStack
from pyathina.tiff_export import export_image_item_tiff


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

    def test_the_whole_images_of_a_cut_off_file(self) -> None:
        # The first image alone came in, as if it were all there is.
        images = np.random.default_rng(0).integers(0, 60000, (6, 20, 30), dtype=np.uint16)

        def one_by_one(path) -> None:
            with tifffile.TiffWriter(path) as tiff:
                for image in images:
                    tiff.write(image, contiguous=False)

        def lzw(path) -> None:
            pages = [Image.fromarray(image) for image in images]
            pages[0].save(path, save_all=True, append_images=pages[1:], compression="tiff_lzw")

        writers = {
            "ImageJ": lambda path: tifffile.imwrite(path, images, imagej=True),
            "ImageJ, big-endian": lambda path: tifffile.imwrite(
                path, images, imagej=True, byteorder=">"
            ),
            "tifffile": lambda path: tifffile.imwrite(path, images, photometric="minisblack"),
            "Deflate": lambda path: tifffile.imwrite(
                path, images, photometric="minisblack", compression="zlib"
            ),
            "one by one": one_by_one,
            "LZW": lzw,
        }
        with TemporaryDirectory() as directory:
            path = Path(directory) / "run.tif"
            for name, write in writers.items():
                write(path)
                self.assertEqual(import_remarks([load_stack_from_tiff(path)]), "")
                with tifffile.TiffFile(path) as tiff:
                    first = tiff.pages[0]
                    if name.startswith("ImageJ") or name == "tifffile":  # in a row
                        place = first.dataoffsets[0] + 4 * 20 * 30 * 2
                    else:
                        place = tiff.pages[4].dataoffsets[0]
                path.write_bytes(path.read_bytes()[: place + 100])  # a bit of image 5
                with self.subTest(name):
                    stack = load_stack_from_tiff(path)
                    np.testing.assert_array_equal(stack.data, images[:4])
                    said = (
                        "the file is cut off after 4 image(s)"
                        if name in {"one by one", "LZW"}  # which do not say how many
                        else "4 of 6 images are in the file (it is cut off)"
                    )
                    self.assertEqual(import_remarks([stack]), f"; run.tif: {said}")

            # The images after the missing ones would move up in a stack.
            whole = Path(directory) / "whole.tif"
            tifffile.imwrite(whole, images[0])
            with self.assertRaisesRegex(ValueError, "^run.tif: .*Open it on its own"):
                load_stacks_from_files([path, whole])

            path.write_bytes(path.read_bytes()[: first.dataoffsets[0] + 5])
            with self.assertRaisesRegex(ValueError, "cut off"):
                load_stack_from_tiff(path)

    def test_whole_files_that_are_odd_are_not_cut_off(self) -> None:
        images = np.random.default_rng(1).integers(0, 60000, (3, 8, 9), dtype=np.uint16)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "odd.tif"

            def loads(expected) -> None:
                stack = load_stack_from_tiff(path)
                np.testing.assert_array_equal(stack.data, expected)
                self.assertNotIn("cut off", import_remarks([stack]))

            with self.subTest("some images of an ImageJ stack, with its description"):
                # Small ones: the page headers between them were read as images.
                pages = [Image.fromarray(image) for image in images]
                pages[0].save(
                    path, save_all=True, append_images=pages[1:],
                    tiffinfo={270: "ImageJ=1.53t\nimages=40\nslices=40\n"},
                )
                loads(images)

            tifffile.imwrite(path, images[0], metadata=None)
            data = bytearray(path.read_bytes())
            with tifffile.TiffFile(path) as tiff:
                page = tiff.pages[0]
                length, header, tags = page.tags["StripByteCounts"], page.offset, len(page.tags)
            with self.subTest("more bytes given than there are"):
                form = "<I" if length.dtype == 4 else "<H"
                struct.pack_into(form, data, length.valueoffset, images[0].nbytes + 512)
                path.write_bytes(data)
                loads(images[:1])
            with self.subTest("the last strip as long as the others"):
                # Of 8 rows in strips of 3 the last one holds 2.
                tifffile.imwrite(path, images[0], metadata=None, rowsperstrip=3)
                strips = bytearray(path.read_bytes())
                with tifffile.TiffFile(path) as tiff:
                    counts = tiff.pages[0].tags["StripByteCounts"]
                    self.assertEqual(sum(tiff.pages[0].dataoffsets[-1:]) + counts.value[-1], len(strips))
                size = struct.calcsize("<I" if counts.dtype == 4 else "<H")
                struct.pack_into("<I" if size == 4 else "<H", strips, counts.valueoffset + 2 * size, counts.value[0])
                path.write_bytes(strips)
                loads(images[:1])
                self.assertEqual(load_stacks_from_files([path, path]).n_images, 2)
                path.write_bytes(strips[:-1])
                with self.assertRaisesRegex(ValueError, "cut off"):
                    load_stack_from_tiff(path)
            with self.subTest("a last page without an image"):
                struct.pack_into(form, data, length.valueoffset, images[0].nbytes)
                struct.pack_into("<I", data, header + 2 + 12 * tags, len(data))
                note = b"a note of the program\0"
                data += struct.pack("<HHHIII", 1, 270, 2, len(note), len(data) + 18, 0) + note
                path.write_bytes(data)
                loads(images[:1])

    def test_an_end_that_is_marked_wrongly(self) -> None:
        # A camera program that writes nonsense where a 0 ends the pages: its
        # files are whole, and make a stack as in athina 1.50.
        image = np.random.default_rng(2).integers(1, 60000, (64, 80), dtype=np.uint16)
        with TemporaryDirectory() as directory:
            paths = [Path(directory) / f"camera_{number}.tif" for number in (1, 2)]

            def write(places) -> None:
                for path, place in zip(paths, places):
                    tifffile.imwrite(path, image, metadata=None)
                    with tifffile.TiffFile(path) as tiff:
                        end = tiff.pages[0].offset + 2 + 12 * len(tiff.pages[0].tags)
                    data = bytearray(path.read_bytes())
                    struct.pack_into("<I", data, end, len(data) if place is None else place)
                    if place and place < len(data):
                        struct.pack_into("<H", data, place, 0xFFFF)  # no number of tags
                    path.write_bytes(data)

            for places, seems in (
                ((0x7FFFFFF0, 600), "seems to be"),  # far behind the end; in the image
                ((None, None), "is"),  # where the next page would come: in every file
            ):
                write(places)
                joined = load_stacks_from_files(paths)
                self.assertEqual(joined.data.shape, (2, 64, 80))
                said = import_remarks([joined])
                for path in paths:
                    self.assertIn(f"; {path.name}: the file {seems} cut off after 1 image(s)", said)
            write((None, 0))  # in one of them: its pages were to go on
            with self.assertRaisesRegex(ValueError, "^camera_1.tif: .*Open it on its own"):
                load_stacks_from_files(paths)

    def test_the_file_that_lacks_an_image_is_named(self) -> None:
        # Of a program that ends all its files oddly: the first one was named,
        # and without it the next, though both are whole.
        images = np.random.default_rng(3).integers(1, 60000, (3, 32, 40), dtype=np.uint16)
        with TemporaryDirectory() as directory:
            paths = [Path(directory) / f"run_{number}.tif" for number in (1, 2, 3)]
            for path in paths:
                with tifffile.TiffWriter(path) as writer:
                    for image in images:
                        writer.write(image, contiguous=False, metadata=None)
                with tifffile.TiffFile(path) as tiff:
                    end = tiff.pages[-1].offset + 2 + 12 * len(tiff.pages[-1].tags)
                data = bytearray(path.read_bytes())
                struct.pack_into("<I", data, end, len(data))
                path.write_bytes(data)
            self.assertEqual(load_stacks_from_files(paths).n_images, 9)
            paths[1].write_bytes(paths[1].read_bytes()[:-50])
            with self.assertRaisesRegex(ValueError, "^run_2.tif: .*Open it on its own"):
                load_stacks_from_files(paths)

    def test_the_whole_time_frames_of_a_cut_off_file(self) -> None:
        images = np.arange(3 * 4 * 20 * 30, dtype=np.float32).reshape(3, 4, 20, 30)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "movie.tif"
            tifffile.imwrite(path, images, imagej=True, metadata={"axes": "TZYX"})
            with tifffile.TiffFile(path) as tiff:
                start = tiff.pages[0].dataoffsets[0]
            whole = path.read_bytes()
            path.write_bytes(whole[: start + 9 * 20 * 30 * 4 + 7])
            stack = load_stack_from_tiff(path)
            np.testing.assert_array_equal(stack.data, images[:2])
            self.assertEqual(
                import_remarks([stack]),
                "; movie.tif: 9 of 12 images are in the file (it is cut off); the first 8 are loaded",
            )
            path.write_bytes(whole[: start + 3 * 20 * 30 * 4])  # not one time frame
            np.testing.assert_array_equal(load_stack_from_tiff(path).data, images[0, :3])

    def test_a_cut_off_export_of_athina_keeps_its_energies(self) -> None:
        images = np.arange(5 * 20 * 30, dtype=np.float32).reshape(5, 20, 30)
        stack = ImageStack(images, name="scan")
        stack.data_array.coords["z"] = ("z", [700.0, 701.0, 703.0, 706.0, 710.0], {"units": "eV"})
        item = Experiment().add_stack(stack)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "scan.tif"
            export_image_item_tiff(item, path)
            with tifffile.TiffFile(path) as tiff:
                start = tiff.pages[0].dataoffsets[0]
            path.write_bytes(path.read_bytes()[: start + 3 * 20 * 30 * 4 + 9])
            cut = load_stack_from_tiff(path)
            np.testing.assert_array_equal(cut.data, images[:3])
            np.testing.assert_array_equal(cut.z_coords, [700.0, 701.0, 703.0])
            self.assertEqual(cut.axis_units("z"), "eV")
            # Exported in its turn, it is a whole file.
            export_image_item_tiff(Experiment().add_stack(cut), path)
            again = load_stack_from_tiff(path)
            np.testing.assert_array_equal(again.data, images[:3])
            self.assertEqual(import_remarks([again]), "")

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

    def test_images_a_script_saved_are_layers(self) -> None:
        # tifffile marks three or four of them as red, green and blue; they
        # were added up to one image, the fourth dropped (2026-12-28).
        with TemporaryDirectory() as directory, warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            path = Path(directory) / "energies.tif"
            for count in (2, 3, 4, 5):
                for dtype in (np.uint8, np.uint16, np.float32, np.float64):
                    images = np.arange(count * 6 * 7).reshape(count, 6, 7).astype(dtype)
                    with self.subTest(count=count, dtype=dtype.__name__):
                        tifffile.imwrite(path, images)
                        stack = load_stack_from_tiff(path)
                        np.testing.assert_array_equal(stack.data, images)
                        self.assertNotIn("source_color_mode", stack.data_array.attrs)
            # A color picture of another program stays one, also in planes.
            colors = np.stack([np.full((6, 7), value, np.uint8) for value in (100, 50, 25)])
            gray = 100 * 0.2126 + 50 * 0.7152 + 25 * 0.0722
            tifffile.imwrite(path, colors, photometric="rgb", planarconfig="separate", software="Camera")
            stack = load_stack_from_tiff(path)
            np.testing.assert_allclose(stack.data, np.full((1, 6, 7), gray), rtol=1e-6)
            self.assertEqual(stack.data_array.attrs["source_color_mode"], "RGB")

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
            # Three or four were mixed into one image, as red, green and blue.
            for count in (2, 3, 4, 5):
                images = np.arange(count * 6 * 7, dtype=np.uint16).reshape(count, 6, 7)
                for planar, data in (("contig", np.moveaxis(images, 0, -1)), ("separate", images)):
                    with self.subTest(count=count, planar=planar):
                        tifffile.imwrite(path, data, photometric="minisblack", planarconfig=planar)
                        stack = load_stack_from_tiff(path)
                        np.testing.assert_array_equal(stack.data, images)
                        self.assertNotIn("source_color_mode", stack.data_array.attrs)

    def test_cmyk_becomes_the_gray_of_its_colours(self) -> None:
        # The inks were weighted as red, green and blue: bright came dark.
        rng = np.random.default_rng(4)
        picture = Image.fromarray(rng.integers(0, 256, (6, 7, 3), dtype=np.uint8)).convert("CMYK")
        inks = rng.integers(0, 256, (6, 7, 4), dtype=np.uint8)
        expected = np.asarray(picture.convert("RGB")) @ np.array([0.2126, 0.7152, 0.0722])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "inks.tif"
            for options in ({}, {"compression": "tiff_adobe_deflate"}):
                with self.subTest(options=options):
                    picture.save(path, **options)
                    stack = load_stack_from_tiff(path)
                    np.testing.assert_allclose(stack.data[0], expected, atol=0.6)
                    self.assertEqual(stack.data_array.attrs["source_color_mode"], "CMYK")
            # Black is ink too, at 16 bits as at 8, and in planes of their own.
            light = np.prod(255.0 - inks[..., [[0, 3], [1, 3], [2, 3]]], axis=-1) / 255
            expected = light @ np.array([0.2126, 0.7152, 0.0722])
            for planar, data, scale in (
                ("contig", inks, 1),
                ("contig", inks * np.uint16(257), 257),
                ("separate", np.moveaxis(inks, -1, 0), 1),
            ):
                with self.subTest(planar=planar, scale=scale):
                    tifffile.imwrite(path, data, photometric="separated", planarconfig=planar)
                    stack = load_stack_from_tiff(path)
                    self.assertEqual(stack.data.shape, (1, 6, 7))
                    np.testing.assert_allclose(stack.data[0] / scale, expected, rtol=1e-5)
            # Four inks of another kind (InkSet 2) are images of their own.
            tifffile.imwrite(path, inks, photometric="separated", planarconfig="contig", extratags=[(332, 3, 1, 2, True)])
            np.testing.assert_array_equal(load_stack_from_tiff(path).data, np.moveaxis(inks, -1, 0))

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
