from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import struct
import unittest
import warnings
import zlib

import cv2
import numpy as np
from PIL import Image, ImageOps

from pyathina.io import (
    MATCHABLE_IMAGE_SUFFIXES,
    PICTURE_FILE_EXTENSIONS,
    load_stack_auto,
    load_stacks_from_files,
)

LUMINANCE = np.asarray([0.2126, 0.7152, 0.0722])


def write_png(path: Path, samples: np.ndarray, colour_type: int) -> None:
    """A 16-bit PNG file of (rows, columns, channels) samples, written by
    hand (Pillow and OpenCV write no 16-bit gray with alpha)."""
    rows, columns = samples.shape[:2]

    def chunk(kind: bytes, body: bytes) -> bytes:
        return (
            struct.pack(">I", len(body)) + kind + body
            + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)
        )

    raw = b"".join(
        b"\x00" + samples[row].astype(">u2").tobytes() for row in range(rows)
    )
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", columns, rows, 16, colour_type, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


class PictureImportTests(unittest.TestCase):
    def setUp(self) -> None:
        self._directory = TemporaryDirectory()
        self.folder = Path(self._directory.name)

    def tearDown(self) -> None:
        self._directory.cleanup()

    def test_gray_png_keeps_its_values(self) -> None:
        image = np.arange(35, dtype=np.uint8).reshape(5, 7) * 7
        path = self.folder / "gray.png"
        Image.fromarray(image, "L").save(path)
        stack = load_stack_auto(path)
        self.assertEqual(stack.data.shape, (1, 5, 7))
        np.testing.assert_array_equal(stack.data[0], image)
        self.assertEqual(stack.name, "gray.png")
        self.assertEqual(stack.data_array.attrs["source_format"], "png")
        self.assertNotIn("source_color_mode", stack.data_array.attrs)

    def test_16_bit_gray_png_keeps_all_16_bits(self) -> None:
        image = (np.arange(35, dtype=np.uint16) * 1871).reshape(5, 7)
        path = self.folder / "gray16.png"
        self.assertTrue(cv2.imwrite(str(path), image))
        stack = load_stack_auto(path)
        np.testing.assert_array_equal(stack.data[0], image)

    def test_colour_png_becomes_luminance(self) -> None:
        rgb = np.zeros((5, 7, 3), dtype=np.uint8)
        rgb[..., 0], rgb[..., 1], rgb[..., 2] = 100, 50, 25
        path = self.folder / "colour.png"
        Image.fromarray(rgb, "RGB").save(path)
        stack = load_stack_auto(path)
        np.testing.assert_allclose(stack.data[0], rgb[0, 0] @ LUMINANCE, rtol=1e-6)
        self.assertEqual(stack.data_array.attrs["source_color_mode"], "RGB")
        self.assertEqual(
            stack.data_array.attrs["color_conversion"], "Rec. 709 luminance"
        )

    def test_gray_saved_in_colour_keeps_its_values(self) -> None:
        gray = np.arange(35, dtype=np.uint8).reshape(5, 7) * 7
        path = self.folder / "gray-rgba.png"
        alpha = np.full_like(gray, 128)
        Image.fromarray(np.dstack([gray, gray, gray, alpha]), "RGBA").save(path)
        stack = load_stack_auto(path)
        np.testing.assert_array_equal(stack.data[0], gray)
        self.assertNotIn("source_color_mode", stack.data_array.attrs)

    def test_16_bit_colour_png_keeps_all_16_bits(self) -> None:
        rgb = np.random.default_rng(1).integers(0, 65535, (5, 7, 3), dtype=np.uint16)
        path = self.folder / "colour16.png"
        self.assertTrue(cv2.imwrite(str(path), rgb[..., ::-1]))  # OpenCV: BGR
        stack = load_stack_auto(path)
        np.testing.assert_allclose(stack.data[0], rgb @ LUMINANCE, rtol=1e-6)
        self.assertEqual(stack.data_array.attrs["source_color_mode"], "RGB")

    def test_16_bit_gray_with_alpha_keeps_all_16_bits(self) -> None:
        gray = (np.arange(35, dtype=np.uint16) * 1871).reshape(5, 7)
        alpha = np.full_like(gray, 40000)
        path = self.folder / "gray-alpha16.png"
        write_png(path, np.dstack([gray, alpha]), colour_type=4)
        stack = load_stack_auto(path)
        np.testing.assert_array_equal(stack.data[0], gray)
        self.assertNotIn("source_color_mode", stack.data_array.attrs)

    def test_bilevel_and_palette_pngs(self) -> None:
        bilevel = self.folder / "mask.png"
        Image.fromarray(np.eye(5, 7, dtype=bool)).save(bilevel)
        np.testing.assert_array_equal(load_stack_auto(bilevel).data[0], np.eye(5, 7))

        rgb = np.zeros((5, 7, 3), dtype=np.uint8)
        rgb[:, :3] = (200, 100, 50)
        palette = Image.fromarray(rgb, "RGB").convert("P", palette=Image.Palette.ADAPTIVE)
        path = self.folder / "palette.png"
        palette.save(path, transparency=bytes([0, 255]))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            stack = load_stack_auto(path)
        np.testing.assert_allclose(stack.data[0], rgb @ LUMINANCE, rtol=1e-6)
        self.assertEqual(stack.data_array.attrs["source_color_mode"], "palette")

    def test_jpeg_files(self) -> None:
        gray = self.folder / "gray.jpg"
        Image.new("L", (7, 5), 120).save(gray, quality=95)
        stack = load_stack_auto(gray)
        self.assertEqual(stack.data.shape, (1, 5, 7))
        np.testing.assert_array_equal(stack.data[0], 120)
        self.assertEqual(stack.data_array.attrs["source_format"], "jpeg")

        colour = self.folder / "PHOTO.JPEG"
        Image.new("RGB", (7, 5), (200, 100, 50)).save(colour, quality=95)
        stack = load_stack_auto(colour)
        np.testing.assert_allclose(stack.data[0], 200 * 0.2126 + 100 * 0.7152 + 50 * 0.0722, atol=2)
        self.assertEqual(stack.data_array.attrs["source_color_mode"], "RGB")

    def test_second_jpeg_frame_is_not_a_layer(self) -> None:
        # Cameras store a preview or the other half of a stereo pair (MPO).
        path = self.folder / "stereo.jpg"
        first, second = Image.new("L", (7, 5), 40), Image.new("L", (7, 5), 220)
        first.save(path, format="MPO", save_all=True, append_images=[second])
        with Image.open(path) as picture:
            self.assertEqual(picture.n_frames, 2)
        stack = load_stack_auto(path)
        self.assertEqual(stack.data.shape, (1, 5, 7))
        np.testing.assert_allclose(stack.data[0], 40, atol=2)
        self.assertEqual(stack.data_array.attrs["source_format"], "jpeg")

    def test_exif_orientation_turns_the_picture_as_viewers_show_it(self) -> None:
        image = Image.fromarray(np.arange(12, dtype=np.uint8).reshape(3, 4) * 20, "L")
        for orientation in range(1, 9):
            with self.subTest(orientation=orientation):
                exif = Image.Exif()
                exif[0x0112] = orientation
                path = self.folder / f"turned{orientation}.png"
                image.save(path, exif=exif)
                with Image.open(path) as picture:
                    shown = np.asarray(ImageOps.exif_transpose(picture))
                np.testing.assert_array_equal(load_stack_auto(path).data[0], shown)

    def test_gif_frames_become_layers(self) -> None:
        frames = [
            np.full((5, 7), value, dtype=np.uint8) + np.arange(7, dtype=np.uint8)
            for value in (10, 90, 170)
        ]
        path = self.folder / "movie.gif"
        pictures = [Image.fromarray(frame, "L") for frame in frames]
        pictures[0].save(path, save_all=True, append_images=pictures[1:], duration=100)
        stack = load_stack_auto(path)
        np.testing.assert_array_equal(stack.data, np.stack(frames))
        self.assertEqual(stack.data_array.attrs["source_format"], "gif")
        self.assertNotIn("source_color_mode", stack.data_array.attrs)

    def test_colour_gif_frames_become_luminance_layers(self) -> None:
        colours = [(200, 100, 50), (20, 180, 90), (60, 60, 240)]
        path = self.folder / "colour.gif"
        pictures = [Image.new("RGB", (7, 5), colour) for colour in colours]
        pictures[0].save(path, save_all=True, append_images=pictures[1:], duration=100)
        stack = load_stack_auto(path)
        self.assertEqual(stack.data.shape, (3, 5, 7))
        for layer, colour in zip(stack.data, colours):
            np.testing.assert_allclose(layer, np.asarray(colour) @ LUMINANCE, rtol=1e-6)
        self.assertEqual(stack.data_array.attrs["source_color_mode"], "palette")

    def test_animated_png_frames_become_layers(self) -> None:
        frames = [np.full((5, 7), value, dtype=np.uint8) for value in (5, 50, 250)]
        path = self.folder / "movie.png"
        pictures = [Image.fromarray(frame, "L") for frame in frames]
        pictures[0].save(path, save_all=True, append_images=pictures[1:], duration=100)
        np.testing.assert_array_equal(load_stack_auto(path).data, np.stack(frames))

    def test_a_damaged_png_is_refused(self) -> None:
        """Its missing rows were 0, and nothing was said."""
        rng = np.random.default_rng(1)
        gray = rng.integers(1000, 60000, (60, 70), dtype=np.uint16)
        color = rng.integers(1000, 60000, (60, 70, 3), dtype=np.uint16)
        small = (gray >> 8).astype(np.uint8)
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            Image.fromarray(gray).save(folder / "gray16.png")
            Image.fromarray(small).save(folder / "gray8.png")
            Image.fromarray((color >> 8).astype(np.uint8)).save(folder / "color8.png")
            cv2.imwrite(str(folder / "color16.png"), color)
            frames = [Image.fromarray(np.roll(small, step, 0)) for step in range(3)]
            frames[0].save(folder / "frames.png", save_all=True, append_images=frames[1:])
            for path in sorted(folder.glob("*.png")):
                whole = path.read_bytes()
                load_stack_auto(path)
                for part in (0.2, 0.5, 0.9):
                    at = int(part * len(whole))
                    other = bytes(value ^ 255 for value in whole[at : at + 4])
                    for kind, damaged in (("changed", whole[:at] + other + whole[at + 4 :]), ("cut", whole[:at])):
                        with self.subTest(path.name, part=part, kind=kind):
                            path.write_bytes(damaged)
                            with self.assertRaises((OSError, SyntaxError, ValueError)):
                                load_stack_auto(path)

    def test_several_pictures_load_as_one_stack(self) -> None:
        paths = []
        for number in (10, 2, 1):
            path = self.folder / f"frame_{number}.png"
            Image.new("L", (7, 5), number).save(path)
            paths.append(path)
        gif = self.folder / "frame_20.gif"
        moving = [Image.new("L", (7, 5), value) for value in (30, 40)]
        moving[0].save(gif, save_all=True, append_images=moving[1:], duration=100)
        stack = load_stacks_from_files([*paths, gif])
        self.assertEqual(
            [float(layer.mean()) for layer in stack.data], [1, 2, 10, 30, 40]
        )

    def test_picture_suffixes_are_offered(self) -> None:
        self.assertEqual(PICTURE_FILE_EXTENSIONS, {".png", ".jpg", ".jpeg", ".gif"})
        self.assertTrue(PICTURE_FILE_EXTENSIONS <= MATCHABLE_IMAGE_SUFFIXES)
        from pyathina.workspace import IMPORTABLE_SUFFIXES

        self.assertTrue(PICTURE_FILE_EXTENSIONS <= IMPORTABLE_SUFFIXES)


if __name__ == "__main__":
    unittest.main()
