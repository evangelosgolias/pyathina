from __future__ import annotations

from math import gcd
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from pyathina.elmitec import build_elmitec_axis_info, infer_elmitec_z_axis, read_elmitec_dat
from pyathina.image_operations import layer_labels
from pyathina.io import (
    import_remarks,
    list_dat_files_in_folder,
    load_dat_folder,
    load_stack_auto,
    load_stacks_from_files,
)


def _standard_field(source: int, name: str, unit_code: str, value: float) -> bytes:
    return (
        bytes([source])
        + f"{name}{unit_code}".encode("cp1252")
        + b"\x00"
        + struct.pack("<f", value)
    )


def _fov_field(text: str, calibration: float = 1.0) -> bytes:
    return bytes([110]) + text.encode("cp1252") + b"\x00" + struct.pack("<f", calibration)


def _exposure_field(
    exposure_seconds: float,
    averaging_control: int,
    averaged_image_count: int,
) -> bytes:
    return (
        bytes([104])
        + struct.pack("<f", exposure_seconds)
        + bytes([averaging_control, averaged_image_count])
    )


def _micrometers_field(x_value: float, y_value: float) -> bytes:
    return bytes([100]) + struct.pack("<ff", x_value, y_value)


def _fov_rotation_field(value: float) -> bytes:
    return bytes([113]) + struct.pack("<f", value)


def _file_header(
    *,
    width: int,
    height: int,
    images: int,
    version: int = 8,
    embedded_version6_recipe: bytes | None = None,
    binning: tuple[int, int] | None = None,
) -> bytes:
    raw = bytearray(104)
    raw[:20] = b"UKSOFT2001".ljust(20, b"\x00")
    struct.pack_into("<H", raw, 20, 104)
    struct.pack_into("<H", raw, 22, version)
    struct.pack_into("<H", raw, 24, 16)
    struct.pack_into("<H", raw, 26, 14)
    struct.pack_into("<H", raw, 28, 1000)
    # These small images cover a square of the camera, unless a test says not.
    raw[30], raw[31] = binning or (height // gcd(width, height), width // gcd(width, height))
    struct.pack_into("<H", raw, 40, width)
    struct.pack_into("<H", raw, 42, height)
    struct.pack_into("<H", raw, 44, images)
    struct.pack_into("<H", raw, 46, 0)
    if version == 6 and embedded_version6_recipe is not None:
        raw[48:104] = embedded_version6_recipe[:56].ljust(56, b"\x00")
    return bytes(raw)


def _image_header(
    *,
    start_voltage: float,
    include_unknown_tag: bool = False,
    include_skip_marker: bool = False,
    fov_text: str | list[str] | None = "5 um",
) -> bytes:
    raw = bytearray(288)
    struct.pack_into("<H", raw, 0, 288)
    struct.pack_into("<H", raw, 2, 7)
    struct.pack_into("<h", raw, 4, 10)
    struct.pack_into("<h", raw, 6, 4000)
    struct.pack_into("<Q", raw, 8, 132537600000000000)
    struct.pack_into("<H", raw, 22, 0)
    struct.pack_into("<h", raw, 24, 1)
    struct.pack_into("<H", raw, 26, 2)

    metadata = (
        _standard_field(38, "Start Voltage", "1", start_voltage)
        + (b"\xff" if include_skip_marker else b"")
        + _standard_field(39, "Focus", "B", 2.5)
        + _standard_field(40, "Objective", "1", 12.0)
        + _standard_field(41, "Obj.Stigm. A", "6", 1.25)
        + _standard_field(42, "Obj.Stigm. B", "6", -0.75)
        + _micrometers_field(1.5, 2.5)
        + _exposure_field(0.25, 0xFF, 8)
        + _fov_rotation_field(17.5)
    )
    fov_values = (
        fov_text
        if isinstance(fov_text, list)
        else ([] if fov_text is None else [fov_text])
    )
    for value in fov_values:
        metadata += _fov_field(value)
    if include_unknown_tag:
        metadata += bytes([117, 1, 2, 3, 4])
    metadata += b"\xff"
    raw[28 : 28 + len(metadata)] = metadata

    raw[268] = 0b00010010
    struct.pack_into("<H", raw, 270, 12)
    raw[272] = 0
    raw[273] = 25
    struct.pack_into("<h", raw, 280, -3)
    struct.pack_into("<H", raw, 284, 2)
    struct.pack_into("<H", raw, 286, 3)
    return bytes(raw)


def _image_header_version4(*, start_voltage: float) -> bytes:
    raw = bytearray(288)
    struct.pack_into("<H", raw, 0, 288)
    struct.pack_into("<H", raw, 2, 4)
    struct.pack_into("<Q", raw, 8, 132537600000000000)
    raw[16:24] = b"\x11\x22\x33\x44\x55\x66\x77\x88"
    struct.pack_into("<h", raw, 24, 1)
    metadata = _standard_field(38, "Start Voltage", "1", start_voltage) + b"\xff"
    raw[28 : 28 + len(metadata)] = metadata
    return bytes(raw)


def _write_fixture(
    path: Path,
    *,
    include_unknown_tag: bool = False,
) -> None:
    frames = (
        np.array([[1, 2, 3], [4, 5, 6]], dtype="<u2"),
        np.array([[11, 12, 13], [14, 15, 16]], dtype="<u2"),
    )
    with path.open("wb") as handle:
        handle.write(_file_header(width=3, height=2, images=2))
        for index, frame in enumerate(frames):
            handle.write(
                _image_header(
                    start_voltage=700.0 + index,
                    include_unknown_tag=include_unknown_tag and index == 0,
                )
            )
            handle.write(frame.tobytes())


def _write_single_frame(
    path: Path,
    *,
    start_voltage: float,
    values: np.ndarray,
) -> None:
    frame = np.asarray(values, dtype="<u2")
    height, width = frame.shape
    with path.open("wb") as handle:
        handle.write(_file_header(width=width, height=height, images=1))
        handle.write(_image_header(start_voltage=start_voltage))
        handle.write(frame.tobytes())


class ElmitecReaderTests(unittest.TestCase):
    def test_a_scatter_is_none_in_any_unit(self) -> None:
        # A start voltage of 3 V read back within 5 mV, beside a scan of the
        # photon energy: in mV it became the axis, and in keV the scan was none.
        energies = np.linspace(700.0, 715.0, 31)
        voltages = 3.0 + 0.002 * np.sin(5.0 * np.arange(31.0))
        for volt, per_volt in (("V", 1.0), ("mV", 1e3), ("kV", 1e-3)):
            for unit, per_ev in (("eV", 1.0), ("keV", 1e-3), ("", 1.0)):
                with self.subTest(voltage=volt, energy=unit):
                    images = [
                        {"leem_parameters": {
                            "Start Voltage": {"value": float(voltage * per_volt), "units": volt},
                            "Photon Energy": {"value": float(energy * per_ev), "units": unit},
                        }}
                        for voltage, energy in zip(voltages, energies)
                    ]
                    values, label, units = infer_elmitec_z_axis(images)
                    self.assertEqual((label, units), ("Photon Energy", unit))
                    np.testing.assert_allclose(values, energies * per_ev)

    def test_reads_stack_metadata_units_orientation_and_axes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.dat"
            _write_fixture(path)

            parsed = read_elmitec_dat(path)
            self.assertEqual(parsed.data.shape, (2, 2, 3))
            np.testing.assert_array_equal(
                parsed.data[0],
                np.array([[4, 5, 6], [1, 2, 3]], dtype=np.uint16),
            )
            self.assertEqual(parsed.file_header["id"], "UKSOFT2001")
            self.assertEqual(
                parsed.image_metadata[0]["leem_parameters"]["Focus"]["units"],
                "um",
            )
            self.assertEqual(
                parsed.image_metadata[0]["desired_rotation_degrees"],
                -3.25,
            )
            exposure = parsed.image_metadata[0]["leem_parameters"][
                "Camera Exposure"
            ]
            self.assertEqual(exposure["averaging_state"], "sliding")
            self.assertEqual(exposure["averaged_image_count"], 8)

            axes = build_elmitec_axis_info(parsed)
            np.testing.assert_allclose(axes["z"]["values"], [700.0, 701.0])
            self.assertEqual(axes["z"]["label"], "Start Voltage")
            self.assertEqual(axes["z"]["units"], "V")
            np.testing.assert_allclose(
                axes["x"]["values"],
                [0.0, 2.5, 5.0],
            )
            np.testing.assert_allclose(axes["y"]["values"], [0.0, 5.0])
            self.assertEqual(axes["x"]["units"], "µm")
            self.assertEqual(axes["y"]["units"], "µm")

            stack = load_stack_auto(path, dtype=np.uint16)
            self.assertEqual(stack.data_array.dims, ("z", "y", "x"))
            self.assertNotIn("elmitec_file_header", stack.data_array.attrs)
            self.assertNotIn("elmitec_image_metadata", stack.data_array.attrs)
            self.assertNotIn("elmitec_parser_warnings", stack.data_array.attrs)
            self.assertNotIn("elmitec_recipe_hex", stack.data_array.attrs)
            np.testing.assert_allclose(stack.z_coords, [700.0, 701.0])
            np.testing.assert_allclose(stack.x_coords, [0.0, 2.5, 5.0])
            np.testing.assert_allclose(stack.y_coords, [0.0, 5.0])
            self.assertEqual(stack.axis_label("x"), "x (µm)")

    def test_fov_is_converted_to_micrometers(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fov_nm.dat"
            frame = np.array([[1, 2, 3], [4, 5, 6]], dtype="<u2")
            with path.open("wb") as handle:
                handle.write(_file_header(width=3, height=2, images=1))
                handle.write(
                    _image_header(
                        start_voltage=700.0,
                        fov_text="2500 nm",
                    )
                )
                handle.write(frame.tobytes())

            stack = load_stack_auto(path, dtype=np.uint16)

            np.testing.assert_allclose(stack.x_coords, [0.0, 1.25, 2.5])
            np.testing.assert_allclose(stack.y_coords, [0.0, 2.5])
            self.assertEqual(stack.axis_units("x"), "µm")
            self.assertEqual(stack.axis_units("y"), "µm")

    def test_single_dat_exposes_canonical_metadata_with_units(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "single_metadata.dat"
            frame = np.array([[1, 2, 3], [4, 5, 6]], dtype="<u2")
            _write_single_frame(
                path,
                start_voltage=700.0,
                values=frame,
            )

            stack = load_stack_auto(path, dtype=np.uint16)
            attrs = stack.data_array.attrs

            self.assertEqual(stack.name, "single_metadata")
            self.assertEqual(attrs["source_filepath"], str(path))
            self.assertEqual(
                set(attrs),
                {
                    "source_filepath",
                    "Start Voltage",
                    "timestamp",
                    "vertical_flip_applied",
                    "Camera Exposure",
                    "Micrometers X",
                    "Micrometers Y",
                    "Objective",
                    "Obj.Stigm. A",
                    "Obj.Stigm. B",
                    "FOV",
                    "FOV Rotation",
                },
            )
            expected = {
                "Start Voltage": (700.0, "V"),
                "Camera Exposure": (0.25, "s"),
                "Micrometers X": (1.5, "mm"),
                "Micrometers Y": (2.5, "mm"),
                "Objective": (12.0, "V"),
                "Obj.Stigm. A": (1.25, "mV"),
                "Obj.Stigm. B": (-0.75, "mV"),
                "FOV": (5.0, "um"),
                "FOV Rotation": (17.5, "degree"),
            }
            for name, (value, units) in expected.items():
                self.assertAlmostEqual(attrs[name]["value"], value)
                self.assertEqual(attrs[name]["units"], units)

            self.assertTrue(attrs["timestamp"]["value"])
            self.assertEqual(attrs["timestamp"]["units"], "")
            self.assertEqual(attrs["timestamp"]["format"], "ISO 8601")
            self.assertIs(
                attrs["vertical_flip_applied"]["value"],
                True,
            )
            self.assertEqual(
                attrs["vertical_flip_applied"]["units"],
                "",
            )
            self.assertEqual(stack.x_coords[0], 0.0)
            self.assertEqual(stack.x_coords[-1], 5.0)
            self.assertEqual(stack.y_coords[0], 0.0)
            self.assertEqual(stack.y_coords[-1], 5.0)
            self.assertEqual(stack.axis_units("x"), "µm")
            self.assertEqual(stack.axis_units("y"), "µm")

    def test_last_fov_metadata_entry_controls_scaling(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "repeated_fov.dat"
            frame = np.array([[1, 2, 3], [4, 5, 6]], dtype="<u2")
            with path.open("wb") as handle:
                handle.write(_file_header(width=3, height=2, images=1))
                handle.write(
                    _image_header(
                        start_voltage=700.0,
                        fov_text=["2 um", "8 um"],
                    )
                )
                handle.write(frame.tobytes())

            stack = load_stack_auto(path, dtype=np.uint16)

            np.testing.assert_allclose(stack.x_coords, [0.0, 4.0, 8.0])
            np.testing.assert_allclose(stack.y_coords, [0.0, 8.0])

    def test_missing_fov_uses_pixel_numbers(self) -> None:
        # The axes are the pixel numbers 0, 1, 2, … (they ran from 0 to the
        # size: [0, 1.5, 3] for three pixels).
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "no_fov.dat"
            frame = np.array([[1, 2, 3], [4, 5, 6]], dtype="<u2")
            with path.open("wb") as handle:
                handle.write(_file_header(width=3, height=2, images=1))
                handle.write(
                    _image_header(
                        start_voltage=700.0,
                        fov_text=None,
                    )
                )
                handle.write(frame.tobytes())

            stack = load_stack_auto(path, dtype=np.uint16)

            np.testing.assert_allclose(stack.x_coords, [0.0, 1.0, 2.0])
            np.testing.assert_allclose(stack.y_coords, [0.0, 1.0])
            self.assertEqual(stack.axis_units("x"), "px")
            self.assertEqual(stack.axis_units("y"), "px")

    def test_unknown_variable_length_tag_is_retained_without_crashing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "unknown_tag.dat"
            _write_fixture(path, include_unknown_tag=True)

            parsed = read_elmitec_dat(path)
            self.assertEqual(parsed.data.shape, (2, 2, 3))
            self.assertTrue(parsed.warnings)
            self.assertIn("source 117", parsed.warnings[0])
            self.assertIn(
                "unparsed_leem_data_hex",
                parsed.image_metadata[0],
            )

    def test_skip_marker_does_not_discard_following_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "skip_marker.dat"
            frame = np.array([[1, 2, 3], [4, 5, 6]], dtype="<u2")
            with path.open("wb") as handle:
                handle.write(_file_header(width=3, height=2, images=1))
                handle.write(
                    _image_header(
                        start_voltage=700.0,
                        include_skip_marker=True,
                    )
                )
                handle.write(frame.tobytes())

            parsed = read_elmitec_dat(path)
            parameters = parsed.image_metadata[0]["leem_parameters"]
            self.assertIn("Start Voltage", parameters)
            self.assertIn("Focus", parameters)

    def test_version_9_uses_fixed_first_image_offset(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "version9.dat"
            frame = np.array([[1, 2, 3], [4, 5, 6]], dtype="<u2")
            with path.open("wb") as handle:
                handle.write(_file_header(width=3, height=2, images=1, version=9))
                handle.write(_image_header(start_voltage=700.0))
                handle.seek(16384)
                handle.write(frame.tobytes())

            parsed = read_elmitec_dat(path)
            np.testing.assert_array_equal(
                parsed.data[0],
                np.array([[4, 5, 6], [1, 2, 3]], dtype=np.uint16),
            )
            self.assertEqual(
                parsed.image_metadata[0]["pixel_data_offset"],
                16384,
            )

    def test_image_header_version_4_uses_obsolete_layout(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "image_header_v4.dat"
            frame = np.array([[1, 2, 3], [4, 5, 6]], dtype="<u2")
            with path.open("wb") as handle:
                handle.write(_file_header(width=3, height=2, images=1, version=5))
                handle.write(_image_header_version4(start_voltage=12.5))
                handle.write(frame.tobytes())

            parsed = read_elmitec_dat(path)
            metadata = parsed.image_metadata[0]
            self.assertEqual(metadata["version"], 4)
            self.assertEqual(metadata["attached_markup_size_raw"], 0)
            self.assertEqual(
                metadata["leem_parameters"]["Start Voltage"]["value"],
                12.5,
            )
            np.testing.assert_array_equal(
                parsed.data[0],
                np.array([[4, 5, 6], [1, 2, 3]], dtype=np.uint16),
            )

    def test_file_header_version_6_uses_embedded_recipe(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "file_header_v6.dat"
            frames = (
                np.array([[1, 2, 3], [4, 5, 6]], dtype="<u2"),
                np.array([[11, 12, 13], [14, 15, 16]], dtype="<u2"),
            )
            recipe = bytes(range(56))
            with path.open("wb") as handle:
                handle.write(
                    _file_header(
                        width=3,
                        height=2,
                        images=2,
                        version=6,
                        embedded_version6_recipe=recipe,
                    )
                )
                for index, frame in enumerate(frames):
                    handle.write(_image_header(start_voltage=700.0 + index))
                    handle.write(frame.tobytes())

            parsed = read_elmitec_dat(path)
            self.assertEqual(parsed.recipe, recipe)
            self.assertFalse(parsed.warnings)
            self.assertEqual(parsed.data.shape, (2, 2, 3))

    @staticmethod
    def _write_images(path: Path, *images: tuple[float, float | None, str]) -> None:
        """Images of (start voltage, photon energy, field of view)."""
        content = _file_header(width=3, height=2, images=len(images))
        for voltage, energy, fov in images:
            header = bytearray(_image_header(start_voltage=voltage, fov_text=fov))
            if energy is not None:
                end = 28 + header[28:268].rstrip(b"\x00").rfind(b"\xff")
                field = _standard_field(43, "Photon Energy", "0", energy) + b"\xff"
                header[end : end + len(field)] = field
            content += bytes(header) + np.arange(6, dtype="<u2").tobytes()
        path.write_bytes(content)

    def test_images_that_are_not_square_have_no_scale(self) -> None:
        # The field of view was that of x and of y: a round particle was
        # higher than wide by width / height.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cropped.dat"
            said = (
                "; cropped.dat: images of 6 × 4 pixels, the file does not say along which "
                "side its field of view (5 µm) is, x and y are in pixels"
            )
            for width, height, binning, square in (
                (6, 4, (2, 2), False),
                (6, 4, (0, 0), False),
                (6, 4, (2, 3), True),  # 12 x 12 pixels of the camera
                (16, 5, (1, 3), True),  # 16 x 16, of which the last row fills no pixel
                (5, 5, (2, 2), True),
            ):
                pixels = np.zeros(width * height, dtype="<u2").tobytes()
                header = _file_header(width=width, height=height, images=1, binning=binning)
                path.write_bytes(header + _image_header(start_voltage=1.0) + pixels)
                with self.subTest(width=width, height=height, binning=binning):
                    stack = load_stack_auto(path)
                    ends = (5.0, 5.0, "x (µm)", "y (µm)") if square else (5.0, 3.0, "x (px)", "y (px)")
                    self.assertEqual(
                        (stack.x_coords[-1], stack.y_coords[-1], stack.axis_label("x"), stack.axis_label("y")), ends
                    )
                    self.assertEqual(import_remarks([stack]), "" if square else said)
                    self.assertEqual(stack.data_array.attrs["FOV"]["value"], 5.0)

    def test_files_of_different_fields_of_view_are_not_joined(self) -> None:
        # Their scales told them apart; images that are not square have none.
        header = _file_header(width=6, height=4, images=1, binning=(2, 2))
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for name, field in (("a", "5 um"), ("b", "10 um"), ("c", "5000 nm"), ("d", None)):
                image = _image_header(start_voltage=1.0, fov_text=field) + bytes(48)
                (folder / f"{name}.dat").write_bytes(header + image)
            with self.assertRaisesRegex(ValueError, r"different fields of view: a \(5 µm\) and b \(10 µm\)"):
                load_stacks_from_files([folder / "a.dat", folder / "b.dat"])
            for other in "cd":  # the same one, and one that is not known
                stack = load_stacks_from_files([folder / "a.dat", folder / f"{other}.dat"])
                self.assertEqual((stack.data.shape, stack.axis_label("x")), ((2, 4, 6), "x (px)"))

    def test_images_of_different_fields_of_view_have_no_scale(self) -> None:
        # All had that of the first: a length on the second was half of it.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "zoom.dat"
            self._write_images(path, (1.0, None, "10 um"), (2.0, None, "20 um"))
            stack = load_stack_auto(path)
            self.assertEqual([stack.axis_label("x"), stack.axis_label("y")], ["x (px)", "y (px)"])
            self.assertEqual(stack.x_coords.tolist(), [0.0, 1.0, 2.0])
            self.assertEqual(
                import_remarks([stack]),
                "; zoom.dat: images of different fields of view (10, 20 µm), x and y are in pixels",
            )
            self.assertEqual(stack.data_array.attrs["FOV"]["value"], [10.0, 20.0])
            self._write_images(path, (1.0, None, "10 um"), (2.0, None, "10000 nm"))
            stack = load_stack_auto(path)
            self.assertEqual((stack.x_coords[-1], stack.axis_label("x")), (10.0, "x (µm)"))
            self.assertEqual(import_remarks([stack]), "")

    def test_a_scan_of_the_photon_energy_at_one_start_voltage(self) -> None:
        # Its layers were numbered: the start voltage, looked at first, is
        # recorded too, and the same for all.
        energies = [706.0, 707.0, 708.0]
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            self._write_images(folder / "scan.dat", *((1.5, energy, "5 um") for energy in energies))
            paths = [folder / f"single_{index}.dat" for index in range(3)]
            for path, energy in zip(paths, energies):
                self._write_images(path, (1.5, energy, "5 um"))
            for stack in (load_stack_auto(folder / "scan.dat"), load_stacks_from_files(paths)):
                self.assertEqual(stack.z_coords.tolist(), energies)
                self.assertTrue(stack.axis_label("z").startswith("Photon Energy"), stack.axis_label("z"))
            # Two images at each energy, read back a little different.
            energies = [706.0, 706.002, 707.001, 707.0, 708.0, 708.001]
            self._write_images(folder / "scan.dat", *((1.5, energy, "5 um") for energy in energies))
            np.testing.assert_allclose(load_stack_auto(folder / "scan.dat").z_coords, energies, atol=1e-4)
            # A scan of the start voltage as before; and nothing scanned: numbers.
            for images, z in (
                (((1.0, 706.0, "5 um"), (2.0, 707.0, "5 um")), [1.0, 2.0]),
                (((1.5, 706.0, "5 um"), (1.5, 706.0, "5 um")), [0.0, 1.0]),
            ):
                self._write_images(folder / "scan.dat", *images)
                for path, one in zip(paths, images):
                    self._write_images(path, one)
                for stack in (load_stack_auto(folder / "scan.dat"), load_stacks_from_files(paths[:2])):
                    self.assertEqual(stack.z_coords.tolist(), z)

    def test_images_at_one_photon_energy_stay_numbered(self) -> None:
        # The energy is read back a little different for each image: a Z
        # profile over time was a knot of lines within 0.01 eV.
        images = [(1.5, 707.0 + error, "5 um") for error in (0.001, 0.0024, 0.001, -0.004)]
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            self._write_images(folder / "series.dat", *images)
            paths = [folder / f"single_{index}.dat" for index in range(4)]
            for path, image in zip(paths, images):
                self._write_images(path, image)
            for stack in (load_stack_auto(folder / "series.dat"), load_stacks_from_files(paths)):
                self.assertEqual(stack.z_coords.tolist(), [0.0, 1.0, 2.0, 3.0])
                self.assertEqual(stack.axis_label("z"), "layer (index)")

    def test_a_start_voltage_that_is_read_back_a_little_different(self) -> None:
        # The first value recorded was the z axis as soon as two of them
        # differed: a spectrum was a knot of lines between 1.499 and 1.501 V.
        def loaded(*images) -> list:
            with tempfile.TemporaryDirectory() as directory:
                folder = Path(directory)
                self._write_images(folder / "scan.dat", *images)
                paths = [folder / f"single_{index}.dat" for index in range(len(images))]
                for path, image in zip(paths, images):
                    self._write_images(path, image)
                return [load_stack_auto(folder / "scan.dat"), load_stacks_from_files(paths)]

        readings = (1.501, 1.499, 1.5, 1.5015)
        for stack in loaded(*((voltage, 706.0 + index, "5 um") for index, voltage in enumerate(readings))):
            self.assertEqual(stack.z_coords.tolist(), [706.0, 707.0, 708.0, 709.0])
            self.assertTrue(stack.axis_label("z").startswith("Photon Energy"), stack.axis_label("z"))
        # Also when they happen to rise.
        for stack in loaded(*((voltage, 706.0 + index, "5 um") for index, voltage in enumerate(sorted(readings)))):
            self.assertEqual(stack.z_coords.tolist(), [706.0, 707.0, 708.0, 709.0])
        # Nothing scanned: the layers are numbered.
        for energies in ([707.0] * 4, [707.001, 707.0, 707.002, 707.0]):
            for stack in loaded(*((voltage, energy, "5 um") for voltage, energy in zip(readings, energies))):
                self.assertEqual((stack.z_coords.tolist(), stack.axis_label("z")), ([0.0, 1.0, 2.0, 3.0], "layer (index)"))
        # Voltages that were set stay the axis, there and back as well.
        for voltages in ([1.0, 1.1, 1.2, 1.3], [1.0, 3.0, 2.0, 1.0]):
            for stack in loaded(*((voltage, 707.0, "5 um") for voltage in voltages)):
                np.testing.assert_allclose(stack.z_coords, voltages, atol=1e-6)
                self.assertEqual(stack.axis_label("z"), "Start Voltage (V)")

    def test_dat_folder_loads_naturally_sorted_files_as_one_stack(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            frame_2 = np.array([[2, 3, 4], [5, 6, 7]], dtype=np.uint16)
            frame_10 = np.array([[10, 11, 12], [13, 14, 15]], dtype=np.uint16)
            _write_single_frame(
                folder / "scan_10.DAT",
                start_voltage=710.0,
                values=frame_10,
            )
            _write_single_frame(
                folder / "scan_2.dat",
                start_voltage=702.0,
                values=frame_2,
            )
            (folder / "notes.txt").write_text("ignored", encoding="utf-8")

            files = list_dat_files_in_folder(folder)
            self.assertEqual(
                [path.name for path in files],
                ["scan_2.dat", "scan_10.DAT"],
            )

            stack = load_dat_folder(folder, dtype=np.uint16)
            self.assertEqual(stack.name, folder.name)
            self.assertEqual(stack.data.shape, (2, 2, 3))
            np.testing.assert_array_equal(stack.data[0], np.flipud(frame_2))
            np.testing.assert_array_equal(stack.data[1], np.flipud(frame_10))
            np.testing.assert_allclose(stack.z_coords, [702.0, 710.0])
            self.assertEqual(stack.axis_label("z"), "Start Voltage (V)")
            self.assertEqual(
                [Path(path).name for path in stack.data_array.attrs["source_files"]],
                ["scan_2.dat", "scan_10.DAT"],
            )
            self.assertEqual(
                stack.data_array.attrs["LoadedData"],
                [
                    (0, str(folder / "scan_2.dat")),
                    (1, str(folder / "scan_10.DAT")),
                ],
            )

    def test_dat_folder_names_the_file_of_every_layer(self) -> None:
        # One name a file was kept: with several images in one, the layers
        # were called scan[0], scan[1]…
        def write(path: Path, *voltages: float) -> None:
            content = _file_header(width=3, height=2, images=len(voltages))
            for voltage in voltages:
                content += _image_header(start_voltage=voltage) + np.full(6, voltage, "<u2").tobytes()
            path.write_bytes(content)

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "scan"
            folder.mkdir()
            write(folder / "a.dat", 1.0, 2.0, 3.0)
            alone = load_dat_folder(folder)
            write(folder / "b.dat", 4.0)
            both = load_dat_folder(folder)
        for stack, names in ((alone, ["a.dat"] * 3), (both, ["a.dat", "a.dat", "a.dat", "b.dat"])):
            np.testing.assert_array_equal(stack.data[:, 0, 0], [1.0, 2.0, 3.0, 4.0][:len(names)])
            self.assertEqual([Path(label).name for label in layer_labels(stack, source_name="scan")], names)

    def test_multi_file_stack_rejects_different_image_dimensions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            first = folder / "first.npy"
            second = folder / "second.npy"
            np.save(first, np.zeros((2, 3), dtype=np.float32))
            np.save(second, np.zeros((2, 4), dtype=np.float32))

            with self.assertRaisesRegex(
                ValueError,
                "do not have the same image dimensions",
            ):
                load_stacks_from_files([second, first])

    def test_many_files_tell_how_far_the_reading_is(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            files = [Path(directory) / f"image_{number}.dat" for number in (2, 0, 1)]
            for number, path in enumerate(files):
                _write_single_frame(path, start_voltage=1.0 + number, values=np.full((2, 3), number))
            told = []
            stack = load_stacks_from_files(files, keep_order=True, progress=lambda *how_far: told.append(how_far))
            self.assertEqual(told, [(0, 3), (1, 3), (2, 3)])
            self.assertEqual(stack.data[:, 0, 0].tolist(), [0, 1, 2])

            class Enough(Exception):
                pass

            def stop(done: int, _total: int) -> None:
                if done == 1:
                    raise Enough

            with self.assertRaises(Enough):  # as it is, not as an error of a file
                load_stacks_from_files(files, progress=stop)

    def test_single_selected_file_keeps_its_filename(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "single.npy"
            np.save(path, np.zeros((2, 3), dtype=np.float32))

            stack = load_stacks_from_files([path])

            self.assertEqual(stack.name, "single.npy")
            self.assertEqual(stack.data.shape, (1, 2, 3))


if __name__ == "__main__":
    unittest.main()
