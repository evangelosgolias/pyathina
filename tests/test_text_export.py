from __future__ import annotations

import errno
import os
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile
import xarray as xr
from PIL import Image

from pyathina.experiment import Experiment
from pyathina.figure_export import write_whole
from pyathina.image_export import export_image_item
from pyathina.io import load_stack_auto, load_stack_from_tiff
from pyathina.models import ImageStack
from pyathina.text_export import export_profile_item_txt
from pyathina.text_spectra import load_text_spectra
from pyathina.tiff_export import export_image_item_tiff


class TextExportTests(unittest.TestCase):
    def test_a_write_protected_export_is_not_replaced(self) -> None:
        # Written beside it and put in its place, a new picture passed over
        # the protection; and an error named the hidden file beside it.
        item = Experiment().add_stack(ImageStack(np.ones((2, 20, 30), np.float32), name="a"))
        with tempfile.TemporaryDirectory() as directory:
            for name, format_name in (("export.tif", "TIFF"), ("export.png", "PNG")):
                path = Path(directory) / name
                path.write_bytes(b"the final figure")
                path.chmod(0o444)
                try:
                    if os.access(path, os.W_OK):
                        self.skipTest("this user may write every file")
                    with self.subTest(name), self.assertRaises(PermissionError) as raised:
                        export_image_item(item, path, format_name=format_name, scope="image")
                    self.assertEqual(Path(raised.exception.filename), path)
                    self.assertEqual(path.read_bytes(), b"the final figure")
                finally:
                    path.chmod(0o644)  # (Windows deletes no read-only file)
            missing = Path(directory) / "no folder" / "a.tif"
            with self.assertRaises(FileNotFoundError) as raised:
                export_image_item_tiff(item, missing)
            self.assertEqual(Path(raised.exception.filename), missing)

    def test_an_export_in_a_folder_that_takes_no_new_file(self) -> None:
        # A share where files may be changed but none made: 1.50 wrote over
        # its own export there.
        item = Experiment().add_stack(ImageStack(np.ones((2, 20, 30), np.float32), name="a"))
        allowed = os.access
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            earlier = [folder / name for name in ("export.tif", "figure.png")]
            for path in earlier:
                path.write_bytes(b"earlier")
            folder.chmod(0o555)  # (Windows, and root, make files there all the same)
            try:
                # Windows says yes for every folder.
                with patch("os.access", lambda path, mode: os.path.isdir(path) or allowed(path, mode)):
                    export_image_item_tiff(item, earlier[0])
                    write_whole(earlier[1], b"a new figure")
            finally:
                folder.chmod(0o755)
            np.testing.assert_array_equal(tifffile.imread(earlier[0]), item.stack.data)
            self.assertEqual(earlier[1].read_bytes(), b"a new figure")
            self.assertEqual(sorted(folder.iterdir()), earlier)

    def test_a_disk_that_fills_up_leaves_the_earlier_export(self) -> None:
        # The file was written straight over the earlier one, which was gone.
        item = Experiment().add_stack(ImageStack(np.ones((2, 20, 30), np.float32), name="a"))

        def half(*args, **_kwargs) -> None:
            next(arg for arg in args if isinstance(arg, Path)).write_bytes(b"half of it")
            raise OSError(errno.ENOSPC, "No space left on device")

        with tempfile.TemporaryDirectory() as directory:
            for name, format_name, writer in (
                ("export.tif", "TIFF", "pyathina.tiff_export.tifffile.imwrite"),
                ("export.png", "PNG", "PIL.Image.Image.save"),
            ):
                path = Path(directory) / name
                path.write_bytes(b"the earlier export")
                kwargs = {"format_name": format_name, "scope": "image", "frame_index": 0, "dpi": 100}
                before = set(Path(directory).iterdir())
                with patch(writer, half), self.assertRaises(OSError):
                    export_image_item(item, path, **kwargs)
                self.assertEqual(path.read_bytes(), b"the earlier export")
                self.assertEqual(set(Path(directory).iterdir()), before)
                export_image_item(item, path, **kwargs)
                self.assertEqual(load_stack_auto(path).data.shape, (1, 20, 30))
                self.assertFalse([left for left in Path(directory).iterdir() if left.name[0] == "."])

    def test_exports_current_image_as_png_with_dpi_and_metadata(self) -> None:
        experiment = Experiment()
        item = experiment.add_stack(
            ImageStack(
                np.arange(3 * 4 * 5, dtype=float).reshape(3, 4, 5),
                name="png source",
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "image.png"
            export_image_item(
                item,
                path,
                format_name="PNG",
                scope="image",
                frame_index=2,
                dpi=450,
            )
            with Image.open(path) as image:
                self.assertEqual(image.size, (5, 4))
                self.assertAlmostEqual(image.info["dpi"][0], 450, delta=1)
            sidecar = json.loads(
                path.with_suffix(".png.metadata.json").read_text(
                    encoding="utf-8"
                )
            )
        self.assertEqual(sidecar["scope"], "image")
        self.assertEqual(sidecar["frame_index"], 2)
        self.assertEqual(sidecar["resolution_dpi"], 450)

    def test_exports_stack_as_multipage_pdf_and_animated_gif(self) -> None:
        experiment = Experiment()
        item = experiment.add_stack(
            ImageStack(
                np.arange(3 * 4 * 5, dtype=float).reshape(3, 4, 5),
                name="stack source",
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            pdf_path = Path(directory) / "stack.pdf"
            gif_path = Path(directory) / "stack.gif"
            export_image_item(
                item,
                pdf_path,
                format_name="PDF",
                scope="stack",
                dpi=300,
            )
            export_image_item(
                item,
                gif_path,
                format_name="GIF",
                scope="stack",
                dpi=300,
            )
            pdf_data = pdf_path.read_bytes()
            self.assertTrue(pdf_data.startswith(b"%PDF"))
            self.assertEqual(
                len(re.findall(rb"/Type\s*/Page\b", pdf_data)),
                3,
            )
            with Image.open(gif_path) as gif:
                self.assertEqual(gif.n_frames, 3)

    def test_pictures_show_axes_from_high_to_low_as_the_window(self) -> None:
        # Stored first: y = 2 and x = 3, which the window shows at the
        # bottom right: the brightest pixel last, half as bright beside it.
        values = np.zeros((2, 3, 4))
        values[:, 0, :2] = [10.0, 5.0]
        stack = ImageStack(values, name="turned")
        stack.data_array.coords["y"] = [2.0, 1.0, 0.0]
        stack.data_array.coords["x"] = [3.0, 2.0, 1.0, 0.0]
        shown = np.zeros((3, 4))
        shown[2, 2:] = [128.0, 255.0]  # 5 of 10 is 127.5, rounded to even
        item = Experiment().add_stack(stack)
        with tempfile.TemporaryDirectory() as directory:
            for name in ("PNG", "JPEG", "GIF", "WEBP", "PDF"):
                path = Path(directory) / f"turned.{name.lower()}"
                export_image_item(item, path, format_name=name, scope="stack")
                sidecar = json.loads(Path(f"{path}.metadata.json").read_text(encoding="utf-8"))
                self.assertEqual(sidecar["coordinates"]["y"]["values"], [0.0, 1.0, 2.0])
                self.assertEqual(sidecar["coordinates"]["x"]["values"], [0.0, 1.0, 2.0, 3.0])
                if name == "PDF":  # Pillow writes PDF files and reads none
                    continue
                with Image.open(path) as image:
                    for frame in range(getattr(image, "n_frames", 1)):
                        image.seek(frame)
                        pixels = np.asarray(image.convert("L"), dtype=float)
                        # JPEG and WebP are not exact.
                        tolerance = 0.0 if name in {"PNG", "GIF"} else 40.0
                        np.testing.assert_allclose(pixels, shown, atol=tolerance, err_msg=name)
            tiff = Path(directory) / "turned.tiff"
            export_image_item(item, tiff, format_name="TIFF", scope="stack")
            np.testing.assert_array_equal(tifffile.imread(tiff), values)

    def test_exports_lossless_tiff_stack_with_metadata(self) -> None:
        original = np.arange(
            2 * 2 * 3,
            dtype=np.uint16,
        ).reshape(2, 2, 3)
        data_array = xr.DataArray(
            original,
            dims=("z", "y", "x"),
            coords={
                "z": xr.DataArray(
                    [10.0, 20.0],
                    dims=("z",),
                    attrs={"long_name": "energy", "units": "eV"},
                ),
                "y": xr.DataArray(
                    [1.0, 2.0],
                    dims=("y",),
                    attrs={"long_name": "height", "units": "um"},
                ),
                "x": xr.DataArray(
                    [-1.0, 0.0, 1.0],
                    dims=("x",),
                    attrs={"long_name": "position", "units": "um"},
                ),
            },
            attrs={"calibration": np.array([1.5, 2.5])},
            name="intensity",
        )
        experiment = Experiment()
        item = experiment.add_stack(
            ImageStack.from_xarray(
                data_array,
                name="scan",
                source_path="/source/scan.dat",
            )
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scan.tiff"
            export_image_item_tiff(item, path)
            restored = tifffile.imread(path)
            with tifffile.TiffFile(path) as tiff:
                self.assertEqual(len(tiff.pages), 2)
                metadata = json.loads(tiff.pages[0].description)

        np.testing.assert_array_equal(restored, original)
        self.assertEqual(restored.dtype, original.dtype)
        self.assertEqual(metadata["axes"], "ZYX")
        self.assertEqual(metadata["source_path"], "/source/scan.dat")
        self.assertEqual(metadata["attrs"]["calibration"], [1.5, 2.5])
        self.assertEqual(
            metadata["coordinates"]["x"]["values"],
            [-1.0, 0.0, 1.0],
        )

    def test_tiff_export_loads_back_with_its_coordinates_and_metadata(self) -> None:
        original = np.arange(3 * 4 * 5, dtype=np.uint16).reshape(3, 4, 5) * 1000
        data_array = xr.DataArray(
            original,
            dims=("z", "y", "x"),
            coords={
                "z": xr.DataArray([705.0, 707.5, 710.0], dims=("z",), attrs={"units": "eV"}),
                # y runs downward: row 0 is drawn at the bottom
                "y": xr.DataArray([3.0, 2.0, 1.0, 0.0], dims=("y",), attrs={"units": "µm"}),
                "x": xr.DataArray(
                    [10.0, 10.1, 10.2, 10.3, 10.4],
                    dims=("x",),
                    attrs={"long_name": "position", "units": "µm"},
                ),
            },
            attrs={
                "units": "cts",
                "note": "Fe L3",
                "alignment_shifts": [[0.0, 0.0], [1.0, 2.0], [3.0, 4.0]],
            },
            name="intensity",
        )
        experiment = Experiment()
        item = experiment.add_stack(ImageStack.from_xarray(data_array, name="Fe_L3"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "Fe_L3.tiff"
            export_image_item_tiff(item, path)
            back = load_stack_from_tiff(path).data_array
            frame_path = Path(directory) / "Fe_L3_frame.tiff"
            export_image_item_tiff(item, frame_path, frame_index=2)
            frame = load_stack_from_tiff(frame_path).data_array

        np.testing.assert_array_equal(back.values, original)
        for axis, values in (
            ("z", [705.0, 707.5, 710.0]),
            ("y", [3.0, 2.0, 1.0, 0.0]),
            ("x", [10.0, 10.1, 10.2, 10.3, 10.4]),
        ):
            np.testing.assert_array_equal(back[axis].values, values)
            self.assertEqual(dict(back[axis].attrs), dict(data_array[axis].attrs))
        self.assertEqual((back.attrs["units"], back.attrs["note"]), ("cts", "Fe L3"))
        self.assertEqual(back.attrs["source_format"], "tiff")
        # One frame: the third layer's energy.
        np.testing.assert_array_equal(frame.values, original[2:3])
        np.testing.assert_array_equal(frame.z.values, [710.0])
        np.testing.assert_array_equal(frame.y.values, [3.0, 2.0, 1.0, 0.0])
        # What belongs to each layer: the third layer's only.
        self.assertEqual(frame.attrs["alignment_shifts"], [[3.0, 4.0]])
        self.assertEqual(back.attrs["alignment_shifts"], [[0.0, 0.0], [1.0, 2.0], [3.0, 4.0]])

    def test_exports_profile_as_axis_value_columns(self) -> None:
        profile = xr.DataArray(
            [4.0, 5.0, 6.0],
            dims=("distance",),
            coords={
                "distance": xr.DataArray(
                    [0.0, 0.5, 1.0],
                    dims=("distance",),
                    attrs={"long_name": "distance", "units": "um"},
                )
            },
            attrs={"analysis_type": "line_profile"},
            name="signal",
        )
        experiment = Experiment()
        item = experiment.add_profile(
            profile,
            name="scan_lprof",
            kind="line profile",
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.txt"
            export_profile_item_txt(item, path)
            text = path.read_text(encoding="utf-8")

        self.assertIn('# data_type: "profile"', text)
        self.assertIn('# name: "scan_lprof"', text)
        self.assertIn("distance (um)\tsignal", text)
        self.assertIn("0.5\t5", text)

    def test_profile_text_keeps_the_data_units_on_load(self) -> None:
        energy = xr.DataArray(
            [705.0, 710.0, 715.0],
            dims=("energy",),
            attrs={"long_name": "Photon energy", "units": "eV"},
        )
        profile = xr.DataArray(
            [1.5, 2.5, 4.0],
            dims=("energy",),
            coords={"energy": energy},
            attrs={"units": "cts"},
            name="TEY",
        )
        complex_profile = xr.DataArray(
            [1 + 2j, 3 - 4j, 5j],
            dims=("energy",),
            coords={"energy": energy},
            attrs={"units": "cts"},
            name="cw",
        )
        experiment = Experiment()
        item = experiment.add_profile(profile, name="TEY", kind="z profile")
        complex_item = experiment.add_profile(complex_profile, name="cw", kind="z profile")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "TEY.txt"
            export_profile_item_txt(item, path)
            text = path.read_text(encoding="utf-8")
            (back,) = load_text_spectra(path)
            complex_path = Path(directory) / "cw.txt"
            export_profile_item_txt(complex_item, complex_path)
            complex_text = complex_path.read_text(encoding="utf-8")
            real, imag = load_text_spectra(complex_path)

        self.assertIn("Photon energy (eV)\tTEY (cts)\n", text)
        self.assertEqual(back.attrs["units"], "cts")
        self.assertEqual(back.attrs["long_name"], "TEY")
        self.assertEqual(back.x.attrs["units"], "eV")
        np.testing.assert_array_equal(back.values, [1.5, 2.5, 4.0])
        self.assertIn("Photon energy (eV)\tcw.real (cts)\tcw.imag (cts)\n", complex_text)
        self.assertEqual(
            [(real.attrs["long_name"], real.attrs["units"]), (imag.attrs["long_name"], imag.attrs["units"])],
            [("cw.real", "cts"), ("cw.imag", "cts")],
        )
        np.testing.assert_array_equal(imag.values, [2.0, -4.0, 5.0])

    def test_a_source_file_whose_name_is_no_utf8(self) -> None:
        curve = xr.DataArray(np.arange(3.0), dims=("x",), attrs={"file": "/data/prov_\udce5.txt"})
        item = Experiment().add_profile(curve, name="prov_\udce5", kind="Text spectrum")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "p.txt"
            export_profile_item_txt(item, path)
            self.assertIn("/data/prov_\ufffd.txt", path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
