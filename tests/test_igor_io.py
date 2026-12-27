from __future__ import annotations

import base64
import gc
import os
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

from pyathina import igor_io, ondemand
from pyathina.igor_io import (
    IGOR_SKIPPED_WAVES_KEY,
    IGOR_SOURCE_FORMAT_KEY,
    IGOR_WAVE_METADATA_KEY,
    load_browsable_experiment,
    load_h5xp_experiment,
    load_h5xp_packed_data_experiment,
    load_ibw,
    load_ibw_profile,
    load_ibw_stack,
    load_pxp_experiment,
    skipped_waves_summary,
)
from pyathina.io import load_all_from_h5, load_stack_auto


def _igor_c_string(value: str, size: int) -> bytes:
    encoded = value.encode("utf-8")[: max(0, size - 1)]
    return encoded + b"\0" * (size - len(encoded))


def _igor_unit(value: str) -> bytes:
    return _igor_c_string(value, 4)


_IBW_TYPE_CODES = {
    np.dtype("float32"): 2,
    np.dtype("float64"): 4,
    np.dtype("complex64"): 3,
    np.dtype("complex128"): 5,
    np.dtype("int16"): 0x10,
    np.dtype("uint16"): 0x50,  # 0x40: unsigned
    np.dtype("int32"): 0x20,
    # Complex 16-bit integers: igor2 reads them as pairs of fields.
    np.dtype([("real", "<i2"), ("imag", "<i2")]): 0x11,
}


def _ibw_type_code(data: np.ndarray) -> int:
    dtype = np.dtype(data.dtype)
    if dtype.kind in {"S", "U"}:
        return 0  # text wave
    if dtype not in _IBW_TYPE_CODES:
        raise TypeError(f"Unsupported test dtype: {dtype}")
    return _IBW_TYPE_CODES[dtype]


def _test_ibw_bytes(
    data,
    *,
    name: str = "wave",
    version: int = 5,
    long_name: str = "",
    sf_a=(),
    sf_b=(),
    dim_units=(),
    dim_labels=(),
    data_units: str = "",
    note: str = "",
    byte_order: str = "<",
) -> bytes:
    """A version 5 Igor binary wave, or version 7 with ``long_name``."""
    array = np.asarray(data)
    if array.ndim > 4:
        raise ValueError("Igor waves support up to four dimensions.")
    if array.dtype.kind in {"S", "U"}:
        # Text: the strings back to back, then the end offset of each.
        strings = [str(value).encode("utf-8") for value in array.ravel(order="F")]
        wave_data = b"".join(strings)
        string_indices = struct.pack(
            f"{byte_order}{len(strings)}l",
            *np.cumsum([len(value) for value in strings]).tolist(),
        )
    else:
        wave_data = array.astype(array.dtype.newbyteorder(byte_order)).tobytes(
            order="F"
        )
        string_indices = b""
    note_data = note.encode("utf-8")
    long_name_data = long_name.encode("utf-8") if version == 7 else b""
    labels = list(dim_labels) + [""] * (4 - len(dim_labels))
    label_data = [_igor_c_string(label, 32) if label else b"" for label in labels]
    n_dim = list(array.shape) + [0] * (4 - array.ndim)
    deltas = list(sf_a) + [1.0] * (4 - len(sf_a))
    starts = list(sf_b) + [0.0] * (4 - len(sf_b))
    dim_units = list(dim_units) + [""] * (4 - len(dim_units))
    bin_header = struct.pack(
        f"{byte_order}2h15l",
        version,
        0,  # checksum
        320 + len(wave_data),  # wfmSize
        0,  # formulaSize
        len(note_data),
        0,  # dataEUnitsSize
        0,  # dimEUnitsSize[4]
        0,
        0,
        0,
        *(len(label) for label in label_data),  # dimLabelsSize[4]
        len(string_indices),  # sIndicesSize
        len(long_name_data),  # optionsSize1: the long name in version 7
        0,
    )
    wave_header = bytearray(320)
    struct.pack_into(f"{byte_order}l", wave_header, 12, int(array.size))
    struct.pack_into(f"{byte_order}h", wave_header, 16, _ibw_type_code(array))
    struct.pack_into(f"{byte_order}h", wave_header, 26, 1)
    wave_header[28:60] = _igor_c_string(name, 32)
    struct.pack_into(f"{byte_order}4l", wave_header, 68, *n_dim)
    struct.pack_into(f"{byte_order}4d", wave_header, 84, *deltas[:4])
    struct.pack_into(f"{byte_order}4d", wave_header, 116, *starts[:4])
    wave_header[148:152] = _igor_unit(data_units)
    for index, unit in enumerate(dim_units[:4]):
        start = 152 + index * 4
        wave_header[start:start + 4] = _igor_unit(unit)
    return (
        bin_header
        + bytes(wave_header)
        + wave_data
        + note_data
        + b"".join(label_data)
        + string_indices
        + long_name_data
    )


def _write_test_ibw(path: Path, data, **kwargs) -> None:
    path.write_bytes(_test_ibw_bytes(data, **kwargs))


def _test_ibw_v2_bytes(
    data,
    *,
    name: str,
    hs_a: float = 1.0,
    hs_b: float = 0.0,
    x_units: str = "",
    byte_order: str = "<",
) -> bytes:
    """A version 2 Igor binary wave: 1D float32, as Igor 2 to 6 saved them."""
    array = np.asarray(data, dtype=np.float32)
    wave_data = array.astype(array.dtype.newbyteorder(byte_order)).tobytes()
    wave_header = bytearray(110)  # WaveHeader2
    struct.pack_into(f"{byte_order}h", wave_header, 0, 2)  # type: float32
    wave_header[6:26] = _igor_c_string(name, 20)  # bname
    wave_header[38:42] = _igor_unit(x_units)  # xUnits
    struct.pack_into(f"{byte_order}l", wave_header, 42, int(array.size))
    struct.pack_into(f"{byte_order}2d", wave_header, 48, hs_a, hs_b)
    # version, wfmSize (header, data, 16 bytes of padding), noteSize,
    # pictSize, checksum.
    bin_header = struct.pack(
        f"{byte_order}h3lh", 2, 110 + len(wave_data) + 16, 0, 0, 0
    )
    return bin_header + bytes(wave_header) + wave_data + b"\0" * 16


# Packed experiment record types (Igor Technical Note PTN003).
_PXP_VARIABLES = 1
_PXP_HISTORY = 2
_PXP_WAVE = 3
_PXP_FOLDER_START = 9
_PXP_FOLDER_END = 10
_PXP_SUPERSEDED = 0x8000


def _write_test_pxp(path: Path, records, *, byte_order: str = "<") -> None:
    """A packed experiment of ``(record type, data)`` records; a wave
    record's data is a binary wave, a folder start record's the name."""
    path.write_bytes(
        b"".join(
            struct.pack(f"{byte_order}Hhl", record_type, 0, len(data)) + data
            for record_type, data in records
        )
    )


# Header records of Igor 9's large waves, as Igor 9.05 wrote them
# (2026-12-18, SaveData of a data folder): "big" (1999 × 71 × 117 doubles,
# scaled, units "energy (eV)", "gap (mm)", "phase (mm)" and "ph/s", note "a
# note for the test", labels EnergyDim (x) and gapthree (y, index 3)),
# "withformula" (formula root:athinaV6test:short*2) and a long name (wave
# version 8). The tests shrink their sizes; everything else is Igor's.
_IGOR9_BIG_HEADER = base64.b64decode(
    "BgApiP6wfgCAuC8AlXRL55Z0S+f9Yf0AAAAAAAQAAAAAAAAAYmlnAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAADPBwAAAAAAAEcAAAAAAAAAdQAAAAAAAAAAAAAAAAAAAAAAAAAAAOA/AAAAAAAA"
    "4D8AAAAAAADQPwAAAAAAAPA/AAAAAAAA8D8AAAAAAAAuQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEwAAAAQAAAAL"
    "AAAACAAAAAoAAAAAAAAAIAAAAKAAAAAAAAAAAAAAAAAAAAAAAAAAYSBub3RlIGZvciB0aGUgdGVz"
    "dHBoL3NlbmVyZ3kgKGVWKWdhcCAobW0pcGhhc2UgKG1tKUVuZXJneURpbQAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAABnYXB0aHJlZQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=="
)
_IGOR9_FORMULA_HEADER = base64.b64decode(
    "BgBUfICWmAB22i8AAnVL5wN1S+cALTEBAAAAAAQAAAAAAAAAd2l0aGZvcm11bGEAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAADQBwAAAAAAANAHAAAAAAAABQAAAAAAAAAAAAAAAAAAAAAAAAAAAPA/AAAAAAAA"
    "8D8AAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAaAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAcm9vdDphdGhpbmFWNnRlc3Q6"
    "c2hvcnQqMgA="
)
_IGOR9_LONG_NAME_HEADER = base64.b64decode(
    "CACq44CWmAAYwQsAJ3VL5yd1S+cALTEBAAAAAAQAAAAAAAAAOndhdmUgbmFtZSB0b28gbG9uZzoA"
    "AAAAAAAAAAAAAADQBwAAAAAAANAHAAAAAAAABQAAAAAAAAAAAAAAAAAAAAAAAAAAAPA/AAAAAAAA"
    "8D8AAAAAAADwPwAAAAAAAPA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAADQAAAAAAAAAYV92ZXJ5X2xvbmdfd2F2ZV9u"
    "YW1lX3RoYXRfaXNfbG9uZ2VyX3RoYW5fdGhpcnR5X29uZQ=="
)
_PXP_WAVE9_HEADER = 43
_PXP_WAVE9_DATA = 44


def _igor9_wave(header: bytes, igor_values: np.ndarray, *, blocks=(), wave_type: int | None = None):
    """The records of one of Igor 9's large waves: ``header`` with the
    shape (and number type) of ``igor_values`` (Igor's order, rows first),
    then its values in blocks of the sizes ``blocks`` (the rest in one)."""
    header = bytearray(header)
    shape = list(igor_values.shape) + [0] * (4 - igor_values.ndim)
    struct.pack_into("<q", header, 20, igor_values.size)
    struct.pack_into("<4q", header, 68, *shape)
    if wave_type is not None:
        struct.pack_into("<i", header, 28, wave_type)
    wave_id = struct.unpack_from("<i", header, 8)[0]
    flat = np.ravel(igor_values, order="F")
    records, first = [(_PXP_WAVE9_HEADER, bytes(header))], 0
    for count in [*blocks, flat.size - sum(blocks)]:
        data = flat[first : first + count].tobytes()
        records.append((_PXP_WAVE9_DATA, struct.pack("<iqqi", wave_id, first, count, len(data)) + data))
        first += count
    return records


class IgorIOTests(unittest.TestCase):
    def test_ibw_imports_1d_wave_as_profile(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "line.ibw"
            wave = np.array([2.0, 3.5, 7.0, 11.0], dtype=np.float32)
            _write_test_ibw(
                path,
                wave,
                name="xps_line",
                sf_a=[0.2],
                sf_b=[40.0],
                dim_units=["eV"],
                data_units="ct",
                note="line profile",
            )

            profile = load_ibw_profile(path)

            self.assertEqual(profile.name, "xps_line")
            self.assertEqual(profile.dims, ("x",))
            np.testing.assert_allclose(profile.values, wave)
            np.testing.assert_allclose(
                profile.coords["x"].values,
                [40.0, 40.2, 40.4, 40.6],
            )
            self.assertEqual(profile.coords["x"].attrs["units"], "eV")
            self.assertEqual(profile.attrs["units"], "ct")
            metadata = profile.attrs[IGOR_WAVE_METADATA_KEY]
            self.assertEqual(metadata["wave_name"], "xps_line")
            self.assertEqual(metadata["data_units"], "ct")
            self.assertEqual(metadata["note"], "line profile")

    def test_browsable_ibw_experiment_accepts_1d_profile(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "line.ibw"
            wave = np.array([1.0, 4.0, 9.0], dtype=np.float32)
            _write_test_ibw(
                path,
                wave,
                name="profile_wave",
                sf_a=[1.5],
                sf_b=[2.0],
            )

            experiment = load_browsable_experiment(path)

            items = experiment.items()
            self.assertEqual(len(items), 1)
            self.assertIsNone(items[0].stack)
            self.assertIsNotNone(items[0].profile)
            self.assertEqual(items[0].name, "profile_wave")
            np.testing.assert_allclose(
                items[0].profile.coords["x"].values,
                [2.0, 3.5, 5.0],
            )

    def test_ibw_imports_2d_wave_with_scaling_units_and_note(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "image.ibw"
            wave = np.arange(3 * 4, dtype=np.float32).reshape(3, 4)
            _write_test_ibw(
                path,
                wave,
                name="image_wave",
                sf_a=[0.5, 2.0],
                sf_b=[10.0, -4.0],
                dim_units=["um", "um"],
                data_units="ct",
                note="energy=42\rmode=LEEM",
            )

            stack = load_ibw_stack(path)

            self.assertEqual(stack.name, "image_wave")
            np.testing.assert_array_equal(stack.data[0], wave.T)
            np.testing.assert_allclose(stack.x_coords, [10.0, 10.5, 11.0])
            np.testing.assert_allclose(stack.y_coords, [-4.0, -2.0, 0.0, 2.0])
            self.assertEqual(stack.axis_units("x"), "um")
            self.assertEqual(stack.axis_units("y"), "um")
            metadata = stack.data_array.attrs[IGOR_WAVE_METADATA_KEY]
            self.assertEqual(metadata["version"], 5)
            self.assertEqual(metadata["wave_name"], "image_wave")
            self.assertEqual(metadata["data_units"], "ct")
            self.assertEqual(metadata["note"], "energy=42\rmode=LEEM")
            self.assertEqual(
                metadata["axis_scaling"][0],
                {
                    "start": 10.0,
                    "delta": 0.5,
                    "end": 11.0,
                    "size": 3,
                    "label": "",
                    "units": "um",
                },
            )

    def test_a_wave_larger_than_its_file_is_refused_at_once(self) -> None:
        # Of one damaged byte in the sizes of its texts, igor2 made room for
        # gigabytes; of a file cut off, "buffer is too small for requested array".
        image = np.arange(20 * 30, dtype=np.float32).reshape(20, 30)
        whole = {
            "version 5": _test_ibw_bytes(image, name="a", note="n"),
            "big-endian": _test_ibw_bytes(image, name="a", note="n", byte_order=">"),
            "version 7": _test_ibw_bytes(image, name="a", version=7, long_name="a" * 40),
            "version 2": _test_ibw_v2_bytes(np.arange(50.0), name="a"),
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "wave.ibw"
            for name, raw in whole.items():
                order = ">" if name == "big-endian" else "<"
                note_size = 6 if name == "version 2" else 12
                huge = bytearray(raw)
                struct.pack_into(f"{order}l", huge, note_size, 2_000_000)
                negative = bytearray(raw)
                struct.pack_into(f"{order}l", negative, note_size, -5)
                path.write_bytes(raw)
                igor_io.load_ibw(path)
                for damaged in (huge, negative, raw[: len(raw) // 2], raw[:90]):
                    path.write_bytes(damaged)
                    with self.subTest(name, size=len(damaged)), self.assertRaisesRegex(
                        ValueError, "larger than its file"
                    ):
                        igor_io.load_ibw(path)

    def test_units_beyond_ascii(self) -> None:
        # "µm" is three bytes in UTF-8 (Igor 7 and later), so it lies in the
        # header's field of four, whose bytes were read one by one ("��m").
        # Igor 6 wrote one byte for µ, 0xB5 on Windows and on the Mac.
        wave = np.arange(3 * 4, dtype=np.float32).reshape(3, 4)
        utf8 = _test_ibw_bytes(wave, dim_units=["µm", "nm"], data_units="°C")
        igor6 = bytearray(utf8)
        # dataUnits and dimUnits[0], in the wave header after 64 bytes.
        igor6[64 + 148 : 64 + 156] = b"\xb0C\0\0" + b"\xb5m\0\0"
        # A unit of more than three bytes stands after the data instead;
        # dimEUnitsSize[0] is its length.
        longer = bytearray(_test_ibw_bytes(wave, dim_units=["", "nm"], data_units="°C"))
        struct.pack_into("<l", longer, 20, 6)
        longer += b"\xb5meter"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "units.ibw"
            for case, raw, x_units in (
                ("utf-8", utf8, "µm"),
                ("Igor 6", igor6, "µm"),
                ("longer", longer, "µmeter"),
            ):
                with self.subTest(case):
                    path.write_bytes(bytes(raw))
                    stack = load_ibw_stack(path)
                    self.assertEqual(stack.axis_units("x"), x_units)
                    self.assertEqual(stack.axis_units("y"), "nm")
                    metadata = stack.data_array.attrs[IGOR_WAVE_METADATA_KEY]
                    self.assertEqual(metadata["data_units"], "°C")

    def test_texts_from_before_igor_7_on_a_mac(self) -> None:
        # Mac OS Roman, read as Windows' encoding: "°" came in as "¡", "Å" as
        # the sign for a lost one.
        def wave_bytes(wave, encoding: str, byte_order: str = "<", platform: int = 0) -> bytes:
            raw = bytearray(_test_ibw_bytes(wave, byte_order=byte_order, note="NOTE", name="NAME"))
            for at, text in ((64 + 148, "°"), (64 + 152, "Å"), (64 + 28, "Ω1")):  # data units, x units, name
                raw[at : at + 4] = text.encode(encoding, "replace").ljust(4, b"\0")
            raw[64 + 228] = platform
            return bytes(raw).replace(b"NOTE", "°±".encode(encoding).ljust(4))

        curve, image = np.arange(4, dtype=np.float32), np.ones((3, 4), np.float32)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fe.ibw"
            for case, encoding, byte_order, platform in (
                ("PowerPC Mac", "mac_roman", ">", 0),
                ("PowerPC Mac, the computer said", "mac_roman", ">", 1),
                ("Intel Mac", "mac_roman", "<", 1),
                ("UTF-8 on a Mac", "utf-8", "<", 1),
                ("Windows", "cp1252", "<", 0),
                ("Windows, the computer said", "cp1252", "<", 2),
            ):
                for wave in (curve, image):
                    with self.subTest(case, ndim=wave.ndim):
                        path.write_bytes(wave_bytes(wave, encoding, byte_order, platform))
                        loaded = igor_io.load_ibw(path)
                        data = loaded if wave.ndim == 1 else loaded.data_array
                        self.assertEqual(data.attrs["units"], "°")
                        self.assertEqual(data.coords["x"].attrs["units"], "Å")
                        metadata = data.attrs[IGOR_WAVE_METADATA_KEY]
                        self.assertEqual(metadata["note"].strip(), "°±")
                        self.assertEqual(metadata["wave_name"], "?1" if encoding == "cp1252" else "Ω1")

            packed = Path(directory) / "fe.pxp"
            _write_test_pxp(packed, [
                (_PXP_FOLDER_START, "5 Å".encode("mac_roman")),
                (_PXP_WAVE, wave_bytes(image, "mac_roman", ">")),
                (_PXP_FOLDER_END, b""),
            ], byte_order=">")
            experiment = igor_io.load_pxp_experiment(packed)
            [item] = experiment.items()
            self.assertEqual(experiment.item_path(item.item_id), "root/5 Å/Ω1")

    def test_a_wave_saved_by_igor_7_to_9_on_a_mac_is_not_an_old_mac_one(self) -> None:
        # Such a Mac writes "Mac" into the wave as an old one did, also where
        # the texts came from Windows: "°" then came in as "∞", "Å" as "≈".
        # The wave says the encodings of its texts itself (1 UTF-8, 2 Mac OS
        # Roman, 3 Windows), in bytes that are zero in an old wave.
        def wave_bytes(encoding: str, said: int, platform: int) -> bytes:
            raw = bytearray(_test_ibw_bytes(np.ones((3, 4), np.float32), name="NAME"))
            for at, text in ((64 + 148, "°"), (64 + 152, "Å")):  # data units, x units
                raw[at : at + 4] = text.encode(encoding).ljust(4, b"\0")
            raw[64 + 228] = platform
            for at in (64 + 23, 64 + 24, 64 + 25, 64 + 230, 64 + 231):
                raw[at] = said
            return bytes(raw)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "co.ibw"
            for case, encoding, said, platform in (
                ("made by Igor 7 to 9 on a Mac", "cp1252", 1, 1),
                ("from Windows, saved on a Mac", "cp1252", 3, 1),
                ("from an old Mac, saved on a Mac", "mac_roman", 2, 1),
                ("an old Mac", "mac_roman", 0, 1),
                ("made by Igor 7 to 9 on Windows", "cp1252", 1, 2),
                ("from an old Mac, saved on Windows: as before", "cp1252", 2, 2),
                ("UTF-8", "utf-8", 1, 1),
            ):
                with self.subTest(case):
                    path.write_bytes(wave_bytes(encoding, said, platform))
                    data = igor_io.load_ibw(path).data_array
                    self.assertEqual(data.attrs["units"], "°")
                    self.assertEqual(data.coords["x"].attrs["units"], "Å")

        # A wave that Igor saved on a Mac in 2023: the table of cross sections.
        table = Path(igor_io.__file__).parent / "xps_sources" / "ATH_PhCrossSectionTable.ibw"
        with table.open("rb") as handle:
            head = handle.read(384)
        self.assertEqual(head[64 + 228], 1)
        self.assertEqual(igor_io._old_encoding(head), "cp1252")

    def test_ibw_load_stack_auto_imports_3d_wave(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "volume.ibw"
            wave = np.arange(3 * 4 * 2, dtype=np.float64).reshape(3, 4, 2)
            _write_test_ibw(
                path,
                wave,
                name="volume",
                sf_a=[0.25, 1.0, 5.0],
                sf_b=[1.0, -2.0, 100.0],
                dim_units=["um", "um", "eV"],
            )

            stack = load_stack_auto(path)

            np.testing.assert_array_equal(
                stack.data,
                wave.transpose(2, 1, 0).astype(np.float32),
            )
            np.testing.assert_allclose(stack.x_coords, [1.0, 1.25, 1.5])
            np.testing.assert_allclose(stack.y_coords, [-2.0, -1.0, 0.0, 1.0])
            np.testing.assert_allclose(stack.z_coords, [100.0, 105.0])
            self.assertEqual(stack.axis_units("z"), "eV")

    def test_ibw_load_returns_profile_or_stack_by_dimensions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            line = Path(directory) / "line.ibw"
            image = Path(directory) / "image.ibw"
            text = Path(directory) / "text.ibw"
            _write_test_ibw(line, np.array([1.0, 2.0], np.float32), name="line")
            _write_test_ibw(image, np.ones((2, 3), np.float32), name="image")
            _write_test_ibw(text, np.array(["a", "b"]), name="text")

            profile = load_ibw(line)
            stack = load_ibw(image)

            self.assertEqual(profile.name, "line")
            self.assertEqual(profile.dims, ("x",))
            self.assertEqual(stack.name, "image")
            self.assertEqual(stack.axes, ("z", "y", "x"))
            self.assertEqual(stack.data.shape, (1, 3, 2))
            # The reason a wave can not be loaded is kept.
            with self.assertRaisesRegex(ValueError, "Text Igor binary waves"):
                load_ibw(text)

    def test_ibw_of_64_bit_integers_is_not_called_text(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "counts.ibw"
            for shape, load in (((6,), load_ibw), ((3, 2), load_ibw), ((3, 2), load_stack_auto)):
                raw = bytearray(_test_ibw_bytes(np.zeros(shape), name="counts"))
                struct.pack_into("<h", raw, 64 + 16, 0x80)  # as many bytes as float64
                path.write_bytes(raw)
                with self.assertRaisesRegex(ValueError, "64-bit integers.*Redimension/D"):
                    load(path)

    def test_ibw_imports_version7_long_wave_name(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "long.ibw"
            long_name = "very_long_igor_wave_name_for_pyathina"
            wave = np.arange(2 * 3, dtype=np.float32).reshape(2, 3)
            _write_test_ibw(
                path,
                wave,
                version=7,
                name="short",
                long_name=long_name,
                sf_a=[1.0, 1.0],
                sf_b=[0.0, 0.0],
            )

            stack = load_ibw_stack(path)

            self.assertEqual(stack.name, long_name)
            self.assertEqual(
                stack.data_array.attrs[IGOR_WAVE_METADATA_KEY]["version"],
                7,
            )

    def test_h5xp_imports_nested_2d_and_3d_waves_with_scaling(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "igor.h5xp"
            wave_2d = np.arange(3 * 4, dtype=np.float32).reshape(3, 4)
            wave_3d = np.arange(3 * 4 * 2, dtype=np.float64).reshape(
                3, 4, 2
            )
            with h5py.File(path, "w") as h5:
                h5.attrs["experiment_title"] = "Igor export"
                folder = h5.create_group("Analysis")
                image = folder.create_dataset("image", data=wave_2d)
                image.attrs["sfA"] = [0.5, 2.0]
                image.attrs["sfB"] = [10.0, -4.0]
                image.attrs["dimUnits"] = ["um", "um"]
                image.attrs["dimLabels"] = ["sample x", "sample y"]
                image.attrs["IGORWaveNote"] = "energy=42\rmode=LEEM"
                volume = h5.create_dataset("volume", data=wave_3d)
                volume.attrs["IGORWaveScaling"] = [
                    [0.0, 0.0],
                    [0.25, 1.0],
                    [0.5, 2.0],
                    [5.0, 100.0],
                ]
                volume.attrs["IGORWaveUnits"] = ["", "um", "um", "eV"]

            experiment = load_h5xp_experiment(path)

            analysis = experiment.folders(
                experiment.root_folder_id
            )[0]
            image_item = experiment.items(analysis.folder_id)[0]
            volume_item = experiment.items(
                experiment.root_folder_id
            )[0]
            np.testing.assert_array_equal(
                image_item.stack.data[0],
                wave_2d.T,
            )
            np.testing.assert_allclose(
                image_item.stack.x_coords,
                [10.0, 10.5, 11.0],
            )
            np.testing.assert_allclose(
                image_item.stack.y_coords,
                [-4.0, -2.0, 0.0, 2.0],
            )
            self.assertEqual(image_item.stack.axis_units("x"), "um")
            self.assertEqual(
                image_item.stack.data_array.attrs[
                    IGOR_WAVE_METADATA_KEY
                ]["note"],
                "energy=42\rmode=LEEM",
            )
            np.testing.assert_array_equal(
                volume_item.stack.data,
                wave_3d.transpose(2, 1, 0),
            )
            np.testing.assert_allclose(
                volume_item.stack.z_coords,
                [100.0, 105.0],
            )
            self.assertEqual(volume_item.stack.axis_units("z"), "eV")
            scaling = volume_item.stack.data_array.attrs[
                IGOR_WAVE_METADATA_KEY
            ]["axis_scaling"]
            self.assertEqual(
                scaling[0],
                {
                    "start": 1.0,
                    "delta": 0.25,
                    "end": 1.5,
                    "size": 3,
                    "label": "",
                    "units": "um",
                },
            )

    def test_h5xp_attributes_as_igor_writes_them(self) -> None:
        # docs.wavemetrics.com/igorpro/commands/hdf5savedata.md, /IGOR:
        # "The wave units attribute is an N+1 row array of C strings where N
        # is the number of dimensions in the wave. Row 0 contains the data
        # units for the wave. Row i+1 contains the dimension units for
        # dimension i of the wave."
        # "Write wave dimension labels attribute named
        # "IGORWaveDimensionLabels". … an N+1 row by M array of C strings. M
        # is the number of dimensions. … Row 0 contains the overall label for
        # the dimension. Row i contains the dimension label for element i-1."
        text = h5py.string_dtype("utf-8")
        stack = np.arange(3 * 4 * 2, dtype=np.float32).reshape(3, 4, 2)
        spectrum = np.array([1, 5, 2], dtype=np.int16)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "xas.h5xp"
            with h5py.File(path, "w") as h5:
                packed = h5.create_group("Packed Data")
                wave = packed.create_dataset("stack", data=stack)
                wave.attrs["IGORWaveType"] = 2
                wave.attrs["IGORWaveScaling"] = [[0, 0], [0.5, 0], [0.5, 1], [0.2, 706.0]]
                wave.attrs.create("IGORWaveUnits", ["counts", "µm", "nm", "eV"], dtype=text)
                wave.attrs.create(
                    "IGORWaveDimensionLabels",
                    [["", "height", "photon energy"], ["first row", "", ""]],
                    dtype=text,
                )
                line = packed.create_dataset("spectrum", data=spectrum)
                line.attrs["IGORWaveType"] = 0x10
                line.attrs["IGORWaveScaling"] = [[0, 0], [0.1, 706.0]]
                line.attrs.create("IGORWaveUnits", ["nA", "eV"], dtype=text)
                line.attrs.create("IGORWaveDimensionLabels", [["energy"]], dtype=text)
                # Complex: "as if its number of rows were doubled".
                curve = packed.create_dataset("curve", data=[1.0, -1.0, 2.0, -2.0])
                curve.attrs["IGORWaveType"] = 5
                curve.attrs["IGORComplexWave"] = 1
                # Left out, and said so: waves of text, of references and
                # without points. A variable or a setting is no wave.
                names = packed.create_dataset("names", data=["a", "b"], dtype=text)
                names.attrs["IGORWaveType"] = 0
                references = packed.create_dataset("references", data=[7, 8])
                references.attrs["IGORWaveType"] = 16384
                empty = packed.create_dataset("empty", data=np.zeros(0))
                empty.attrs["IGORWaveType"] = 4
                packed.create_dataset("variable", data=3.0).attrs["IGORVariable"] = 4
                h5.create_dataset("Miscellaneous/Dash Settings", data=np.zeros(9, np.uint8))

            for load in (load_h5xp_experiment, load_h5xp_packed_data_experiment):
                with self.subTest(load.__name__):
                    experiment = load(path)
                    items = {item.name: item for item in experiment.items()}
                    self.assertEqual(sorted(items), ["curve", "spectrum", "stack"])
                    self.assertEqual(
                        skipped_waves_summary(experiment),
                        "not imported: 1 empty wave, 1 text wave, 1 unsupported wave",
                    )
                    image = items["stack"].stack
                    np.testing.assert_array_equal(image.data, stack.transpose(2, 1, 0))
                    self.assertEqual(
                        [image.axis_label(axis) for axis in "xyz"],
                        ["x (µm)", "height (nm)", "photon energy (eV)"],
                    )
                    np.testing.assert_allclose(image.z_coords, [706.0, 706.2])
                    profile = items["spectrum"].profile
                    np.testing.assert_array_equal(profile.values, spectrum)
                    self.assertEqual(profile.attrs["units"], "nA")
                    self.assertEqual(
                        profile.attrs[IGOR_WAVE_METADATA_KEY]["file"], str(path.resolve())
                    )
                    np.testing.assert_allclose(profile.coords["x"], [706.0, 706.1, 706.2])
                    self.assertEqual(
                        profile.coords["x"].attrs, {"long_name": "energy", "units": "eV"}
                    )
                    np.testing.assert_array_equal(
                        items["curve"].profile.values, [1 - 1j, 2 - 2j]
                    )

    def test_a_damaged_image_leaves_the_others(self) -> None:
        # In an .h5xp file, and in the HDF5 file of a beamline.
        noise = np.random.default_rng(0).normal(size=(3, 20, 30)).astype(np.float32)
        with tempfile.TemporaryDirectory() as directory:
            for path, group in (
                (Path(directory) / "waves.h5xp", "Packed Data"),
                (Path(directory) / "scan.h5", "entry"),
            ):
                with h5py.File(path, "w") as h5:
                    for name, image in zip("abc", noise):
                        h5.create_dataset(
                            f"{group}/{name}", data=image, chunks=(20, 30), compression="gzip"
                        )
                    place = h5[f"{group}/b"].id.get_chunk_info(0).byte_offset
                content = bytearray(path.read_bytes())
                content[place + 20 : place + 60] = bytes(40)
                path.write_bytes(content)
                with self.subTest(path.name):
                    browsed = igor_io.load_browsable_experiment(path)
                    self.assertEqual([item.name for item in browsed.items()], ["a", "c"])
                    if path.suffix == ".h5xp":
                        self.assertEqual(
                            igor_io.skipped_waves_summary(browsed),
                            "not imported: 1 unreadable wave",
                        )
                        continue
                    self.assertEqual(
                        igor_io.unread_datasets_text(browsed.metadata["unread_datasets"]),
                        "1 could not be read: /entry/b",
                    )
                    with self.assertRaises(OSError):  # not without a word
                        load_all_from_h5(path)
                    unread = []
                    loaded = load_all_from_h5(path, unread=unread)
                    self.assertEqual(
                        [stack.name for stack in loaded], ["scan.h5:/entry/a", "scan.h5:/entry/c"]
                    )
                    self.assertRegex(unread[0], r"^scan.h5:/entry/b \(")

    def test_h5xp_start_delta_produces_nonzero_end(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "large-wave.h5xp"
            with h5py.File(path, "w") as h5:
                wave = h5.create_dataset(
                    "wave",
                    data=np.ones((1332, 4), dtype=np.float32),
                )
                wave.attrs["IGORWaveScaling"] = [
                    [0.0, 0.0],
                    [0.0125, 0.0],
                    [1.0, -2.0],
                ]

            item = load_h5xp_experiment(path).items()[0]

            self.assertEqual(item.stack.x_coords[0], 0.0)
            self.assertAlmostEqual(
                item.stack.x_coords[-1],
                (1332 - 1) * 0.0125,
            )
            self.assertEqual(item.stack.y_coords[0], -2.0)
            self.assertEqual(item.stack.y_coords[-1], 1.0)
            scaling = item.stack.data_array.attrs[
                IGOR_WAVE_METADATA_KEY
            ]["axis_scaling"]
            self.assertAlmostEqual(scaling[0]["end"], 16.6375)
            self.assertEqual(scaling[1]["end"], 1.0)

    def test_h5xp_uses_attached_dimension_scales(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scaled.h5xp"
            with h5py.File(path, "w") as h5:
                x = h5.create_dataset("x_coordinate", data=[1.0, 2.0, 4.0])
                y = h5.create_dataset("y_coordinate", data=[10.0, 20.0])
                x.make_scale("x")
                y.make_scale("y")
                wave = h5.create_dataset(
                    "wave",
                    data=np.ones((3, 2), dtype=np.float32),
                )
                wave.dims[0].attach_scale(x)
                wave.dims[1].attach_scale(y)

            experiment = load_h5xp_experiment(path)
            item = experiment.items()[0]

            np.testing.assert_allclose(item.stack.x_coords, [1.0, 2.0, 4.0])
            np.testing.assert_allclose(item.stack.y_coords, [10.0, 20.0])
            self.assertEqual([item.name for item in experiment.items()], ["wave"])

    def test_h5xp_omits_empty_groups(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty-groups.h5xp"
            with h5py.File(path, "w") as h5:
                empty = h5.create_group("Empty")
                empty.create_dataset("note", data=np.array([b"text"]))
                nested = h5.create_group("Nested")
                nested.create_group("Also Empty")
                nested.create_dataset(
                    "wave",
                    data=np.ones((2, 3), dtype=np.float32),
                )

            experiment = load_h5xp_experiment(path)

            self.assertEqual(
                [folder.name for folder in experiment.folders()],
                ["root", "Nested"],
            )
            self.assertEqual([item.name for item in experiment.items()], ["wave"])

    def test_h5xp_packed_data_import_only_reads_packed_data(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "packed.h5xp"
            outside = np.full((2, 3), 9.0, dtype=np.float32)
            inside = np.arange(2 * 3, dtype=np.float32).reshape(2, 3)
            with h5py.File(path, "w") as h5:
                h5.create_dataset("outside_wave", data=outside)
                packed = h5.create_group("Packed Data")
                packed.create_dataset("inside_wave", data=inside)
                packages = packed.create_group("Packages")
                packages.create_dataset("ignored_wave", data=outside)

            experiment = load_h5xp_packed_data_experiment(path)

            items = experiment.items()
            self.assertEqual([item.name for item in items], ["inside_wave"])
            np.testing.assert_array_equal(items[0].stack.data[0], inside.T)


class IgorComplexWaveTests(unittest.TestCase):
    """Complex waves load as they are (stage 3 of complex data)."""

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def test_ibw_complex_curve(self) -> None:
        path = self.directory / "fft.ibw"
        wave = np.array([1 + 2j, -0.5j, 3, -1 - 1j], dtype=np.complex64)
        _write_test_ibw(path, wave, name="fft", sf_a=[0.25], sf_b=[-0.5], data_units="V")
        profile = load_ibw(path)
        self.assertEqual(profile.dtype, np.complex128)  # profiles: double
        np.testing.assert_array_equal(profile.values, wave)
        np.testing.assert_allclose(profile.coords["x"].values, [-0.5, -0.25, 0.0, 0.25])
        self.assertEqual(profile.attrs["units"], "V")

    def test_ibw_complex_image_and_stack(self) -> None:
        rows, columns = np.indices((3, 4))
        wave = (rows - 1j * columns).astype(np.complex128)
        path = self.directory / "image.ibw"
        _write_test_ibw(path, wave, name="image", sf_a=[0.5, 2.0], sf_b=[10.0, -4.0])
        stack = load_ibw_stack(path)
        self.assertEqual(stack.data.dtype, np.complex64)  # images: single
        np.testing.assert_array_equal(stack.data[0], wave.T)
        np.testing.assert_allclose(stack.x_coords, [10.0, 10.5, 11.0])
        volume = (np.arange(3 * 4 * 2).reshape(3, 4, 2) * (1 + 1j)).astype(np.complex64)
        path = self.directory / "volume.ibw"
        _write_test_ibw(path, volume, name="volume")
        stack = load_ibw(path)
        np.testing.assert_array_equal(stack.data, volume.transpose(2, 1, 0))

    def test_ibw_complex_integer_wave(self) -> None:
        pairs = np.zeros((2, 3), dtype=[("real", "<i2"), ("imag", "<i2")])
        pairs["real"] = [[1, 2, 3], [4, 5, 6]]
        pairs["imag"] = [[-1, 0, 7], [300, -300, 2]]
        path = self.directory / "ints.ibw"
        _write_test_ibw(path, pairs, name="ints")
        stack = load_ibw_stack(path)
        self.assertEqual(stack.data.dtype, np.complex64)
        expected = pairs["real"] + 1j * pairs["imag"]
        np.testing.assert_array_equal(stack.data[0], expected.T)

    def test_pxp_complex_image(self) -> None:
        rows, columns = np.indices((2, 3))
        wave = (rows + 1j * (columns + 1)).astype(np.complex64)
        path = self.directory / "experiment.pxp"
        _write_test_pxp(path, [(_PXP_WAVE, _test_ibw_bytes(wave, name="obj"))])
        (item,) = load_pxp_experiment(path).items()
        self.assertEqual(item.stack.data.dtype, np.complex64)
        np.testing.assert_array_equal(item.stack.data[0], wave.T)

    def test_h5xp_complex_wave_has_twice_the_rows(self) -> None:
        # Igor's HDF5 guide: HDF5SaveData writes a complex wave "as if its
        # number of rows were doubled" and marks it IGORComplexWave.
        rows, columns = np.indices((3, 4))
        wave = (rows + 0.5 - 1j * (columns + 2 * rows)).astype(np.complex64)
        doubled = np.empty((6, 4), dtype=np.float32)
        doubled[0::2] = wave.real
        doubled[1::2] = wave.imag
        path = self.directory / "igor.h5xp"
        with h5py.File(path, "w") as h5:
            image = h5.create_dataset("obj", data=doubled)
            image.attrs["IGORComplexWave"] = 1
            image.attrs["IGORWaveType"] = 3  # NT_CMPLX | NT_FP32
            image.attrs["IGORWaveScaling"] = [[0.0, 0.0], [0.5, 1.0], [2.0, -4.0]]
            typed = h5.create_dataset("typed", data=doubled.astype(np.float64))
            typed.attrs["IGORWaveType"] = 5  # NT_CMPLX | NT_FP64, no marker
            plain = h5.create_dataset("plain", data=doubled)
            plain.attrs["IGORWaveType"] = 2
        items = {item.name: item for item in load_h5xp_experiment(path).items()}
        stack = items["obj"].stack
        self.assertEqual(stack.data.dtype, np.complex64)
        np.testing.assert_array_equal(stack.data[0], wave.T)
        np.testing.assert_allclose(stack.x_coords, [1.0, 1.5, 2.0])  # 3 rows
        np.testing.assert_allclose(stack.y_coords, [-4.0, -2.0, 0.0, 2.0])
        typed = items["typed"].stack
        self.assertEqual(typed.data.dtype, np.complex128)
        np.testing.assert_array_equal(typed.data[0], wave.astype(np.complex128).T)
        self.assertFalse(np.iscomplexobj(items["plain"].stack.data))
        self.assertEqual(items["plain"].stack.data.shape, (1, 4, 6))

    def test_h5xp_integer_images_load_as_those_of_an_ibw(self) -> None:
        # As unsigned integers, a difference stopped at 0 without a word.
        plus = np.array([[1000, 500, 40000], [60000, 3, 7]], dtype=np.uint16)
        pairs = np.array([[4, 500], [1, 2]], dtype=np.int16)
        path = self.directory / "igor.h5xp"
        with h5py.File(path, "w") as h5:
            h5.create_dataset("plus", data=plus).attrs["IGORWaveType"] = 0x50
            h5.create_dataset("pairs", data=pairs).attrs["IGORWaveType"] = 0x11
        items = {item.name: item.stack for item in load_h5xp_experiment(path).items()}
        _write_test_ibw(self.directory / "plus.ibw", plus, name="plus")
        for stack in (items["plus"], load_ibw(self.directory / "plus.ibw")):
            self.assertEqual(stack.data.dtype, np.float32)
            np.testing.assert_array_equal(stack.data[0], plus.T)
        self.assertEqual(items["pairs"].data.dtype, np.complex64)
        np.testing.assert_array_equal(items["pairs"].data[0], [[4 + 1j], [500 + 2j]])

    def test_h5xp_odd_rows_are_refused(self) -> None:
        with self.assertRaises(ValueError):
            igor_io._h5_complex_values(np.zeros((3, 2), dtype=np.float32))


class IgorPackedExperimentTests(unittest.TestCase):
    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        self.directory = Path(self._directory.name)

    def tearDown(self) -> None:
        self._directory.cleanup()

    def test_a_packed_experiment_that_ends_in_zeros(self) -> None:
        # A copy that made room for the whole file and did not finish: eight
        # zeros read as an empty record, so the waves behind were missing
        # without a word.
        path = self.directory / "experiment.pxp"
        waves = [(_PXP_WAVE, _test_ibw_bytes(np.arange(9.0) + k, name=f"w{k}")) for k in range(3)]
        _write_test_pxp(path, waves)
        self.assertNotIn("import_note", load_pxp_experiment(path).metadata)
        content = path.read_bytes()
        second = len(content) // 3
        path.write_bytes(content[:second].ljust(len(content) // 8 * 8 + second % 8, b"\0"))
        experiment = load_pxp_experiment(path)
        self.assertEqual([item.name for item in experiment.items()], ["w0"])
        self.assertIn("ends early", experiment.metadata["import_note"])
        path.write_bytes(bytes(4000))
        with self.assertRaisesRegex(ValueError, "not an Igor packed experiment"):
            load_pxp_experiment(path)

    def test_pxp_imports_folders_profiles_and_calibrated_waves(self) -> None:
        path = self.directory / "experiment.pxp"
        spectrum = np.array([2.0, 3.5, 7.0, 11.0], dtype=np.float32)
        volume = np.arange(3 * 4 * 2, dtype=np.float64).reshape(3, 4, 2)  # x, y, z
        hyper = np.arange(3 * 4 * 2 * 5, dtype=np.float32).reshape(3, 4, 2, 5)
        _write_test_pxp(
            path,
            [
                # Records other than waves and data folders are not read.
                (_PXP_VARIABLES, b"variables igor2 can not parse"),
                (_PXP_HISTORY, b"Make/N=4 spectrum"),
                (
                    _PXP_WAVE,
                    _test_ibw_bytes(
                        spectrum,
                        name="spectrum",
                        sf_a=[0.2],
                        sf_b=[40.0],
                        dim_units=["eV"],
                        data_units="ct",
                        note="XPS line",
                    ),
                ),
                (_PXP_FOLDER_START, b"Sample A\0"),
                (
                    _PXP_WAVE,
                    _test_ibw_bytes(
                        volume,
                        name="volume",
                        sf_a=[0.25, 1.0, 5.0],
                        sf_b=[1.0, -2.0, 100.0],
                        dim_units=["um", "um", "eV"],
                        dim_labels=["", "", "energy"],
                        note="energy=42\rmode=XPEEM",
                    ),
                ),
                (_PXP_FOLDER_START, b"Maps"),
                (
                    _PXP_WAVE,
                    _test_ibw_bytes(
                        hyper,
                        name="hyper",
                        sf_a=[0.5, 1.0, 10.0, 2.0],
                        sf_b=[0.0, 0.0, 700.0, 100.0],
                        dim_units=["um", "um", "eV", "s"],
                    ),
                ),
                (_PXP_FOLDER_END, b""),
                (_PXP_FOLDER_END, b""),
                # A folder of text waves only is left out.
                (_PXP_FOLDER_START, b"Lists"),
                (_PXP_WAVE, _test_ibw_bytes(np.array(["a", "bc"]), name="names")),
                (_PXP_FOLDER_END, b""),
            ],
        )

        experiment = load_pxp_experiment(path)

        root_id = experiment.root_folder_id
        self.assertEqual(
            [folder.name for folder in experiment.folders()],
            ["root", "Sample A", "Maps"],
        )
        sample = experiment.folders(root_id)[0]
        maps = experiment.folders(sample.folder_id)[0]

        spectrum_item = experiment.items(root_id)[0]
        self.assertEqual(spectrum_item.name, "spectrum")
        self.assertEqual(spectrum_item.kind, "Igor wave")
        profile = spectrum_item.profile
        np.testing.assert_allclose(profile.values, spectrum)
        np.testing.assert_allclose(profile.coords["x"].values, [40.0, 40.2, 40.4, 40.6])
        self.assertEqual(profile.coords["x"].attrs["units"], "eV")
        self.assertEqual(profile.attrs["units"], "ct")
        self.assertEqual(profile.attrs[IGOR_WAVE_METADATA_KEY]["note"], "XPS line")
        self.assertEqual(profile.attrs[IGOR_WAVE_METADATA_KEY]["path"], "root:spectrum")

        volume_item = experiment.items(sample.folder_id)[0]
        self.assertEqual(volume_item.name, "volume")
        stack = volume_item.stack
        np.testing.assert_array_equal(stack.data, volume.transpose(2, 1, 0))
        np.testing.assert_allclose(stack.x_coords, [1.0, 1.25, 1.5])
        np.testing.assert_allclose(stack.y_coords, [-2.0, -1.0, 0.0, 1.0])
        np.testing.assert_allclose(stack.z_coords, [100.0, 105.0])
        self.assertEqual(stack.axis_units("x"), "um")
        self.assertEqual(stack.axis_label("z"), "energy (eV)")
        self.assertEqual(stack.source_path, str(path.resolve()))
        attrs = stack.data_array.attrs
        self.assertEqual(attrs[IGOR_SOURCE_FORMAT_KEY], "igor_pxp")
        wave_metadata = attrs[IGOR_WAVE_METADATA_KEY]
        self.assertEqual(wave_metadata["path"], "root:'Sample A':volume")
        self.assertEqual(wave_metadata["file"], str(path.resolve()))
        self.assertEqual(wave_metadata["note"], "energy=42\rmode=XPEEM")
        self.assertEqual(
            wave_metadata["axis_scaling"][2],
            {
                "start": 100.0,
                "delta": 5.0,
                "end": 105.0,
                "size": 2,
                "label": "energy",
                "units": "eV",
            },
        )

        hyper_item = experiment.items(maps.folder_id)[0]
        self.assertTrue(hyper_item.is_4d)
        hyper_stack = hyper_item.full_stack
        self.assertEqual(hyper_stack.axes, ("t", "z", "y", "x"))
        np.testing.assert_array_equal(hyper_stack.data, hyper.transpose(3, 2, 1, 0))
        np.testing.assert_allclose(hyper_stack.t_coords, [100.0, 102.0, 104.0, 106.0, 108.0])
        np.testing.assert_allclose(hyper_stack.z_coords, [700.0, 710.0])
        self.assertEqual(hyper_stack.axis_units("t"), "s")

        self.assertEqual(
            experiment.metadata[IGOR_SKIPPED_WAVES_KEY],
            [{"path": "root:Lists:names", "reason": "text wave"}],
        )
        self.assertEqual(
            skipped_waves_summary(experiment), "not imported: 1 text wave"
        )

    def test_pxp_long_names_and_waves_left_out(self) -> None:
        path = self.directory / "igor8.pxp"
        image = np.arange(2 * 3, dtype=np.float32).reshape(2, 3)
        long_name = "PES P2p hv=180 SV=45 CA30 SAA100"
        _write_test_pxp(
            path,
            [
                # Igor 8 and later write long wave names as version 7.
                (
                    _PXP_WAVE,
                    _test_ibw_bytes(
                        image,
                        version=7,
                        name=":wave name too long:",
                        long_name=long_name,
                    ),
                ),
                # A superseded record is an old copy of a later one.
                (
                    _PXP_WAVE | _PXP_SUPERSEDED,
                    _test_ibw_bytes(image + 1, name="image"),
                ),
                (_PXP_WAVE, _test_ibw_bytes(image + 2, name="image")),
                (_PXP_WAVE, _test_ibw_bytes(np.array([1 + 2j, -3j, 4], np.complex64), name="fft")),
                (_PXP_WAVE, _test_ibw_bytes(np.zeros(0, np.float32), name="empty")),
                (_PXP_WAVE, _test_ibw_bytes(np.array(["x"]), name="labels")),
            ],
        )

        experiment = load_pxp_experiment(path)

        items = experiment.items()
        self.assertEqual([item.name for item in items], [long_name, "image", "fft"])
        np.testing.assert_array_equal(items[0].stack.data[0], image.T)
        np.testing.assert_array_equal(items[1].stack.data[0], (image + 2).T)
        self.assertEqual(
            items[0].stack.data_array.attrs[IGOR_WAVE_METADATA_KEY]["path"],
            f"root:'{long_name}'",
        )
        # A complex wave stays complex (a complex curve here).
        self.assertEqual(items[2].profile.dtype, np.complex128)
        np.testing.assert_array_equal(items[2].profile.values, [1 + 2j, -3j, 4])
        self.assertEqual(
            experiment.metadata[IGOR_SKIPPED_WAVES_KEY],
            [
                {"path": "root:empty", "reason": "empty wave"},
                {"path": "root:labels", "reason": "text wave"},
            ],
        )
        self.assertEqual(
            skipped_waves_summary(experiment),
            "not imported: 1 empty wave, 1 text wave",
        )

    def test_pxp_big_endian_file_and_version_2_wave(self) -> None:
        # Igor on PowerPC Macs wrote big-endian files; Igor 2 to 6 saved 1D
        # waves as version 2, with the x scaling in hsA and hsB.
        path = self.directory / "powerpc.pxp"
        trace = np.array([1.0, 4.0, 9.0], dtype=np.float32)
        image = np.arange(2 * 3, dtype=np.float32).reshape(2, 3)
        _write_test_pxp(
            path,
            [
                (_PXP_FOLDER_START, b"old"),
                (
                    _PXP_WAVE,
                    _test_ibw_v2_bytes(
                        trace,
                        name="trace",
                        hs_a=0.5,
                        hs_b=-1.0,
                        x_units="s",
                        byte_order=">",
                    ),
                ),
                (
                    _PXP_WAVE,
                    _test_ibw_bytes(
                        image,
                        name="image",
                        sf_a=[2.0, 3.0],
                        sf_b=[10.0, 20.0],
                        byte_order=">",
                    ),
                ),
                (_PXP_FOLDER_END, b""),
            ],
            byte_order=">",
        )

        experiment = load_pxp_experiment(path)

        folder = experiment.folders(experiment.root_folder_id)[0]
        self.assertEqual(folder.name, "old")
        trace_item, image_item = experiment.items(folder.folder_id)
        np.testing.assert_allclose(trace_item.profile.values, trace)
        np.testing.assert_allclose(
            trace_item.profile.coords["x"].values, [-1.0, -0.5, 0.0]
        )
        self.assertEqual(trace_item.profile.coords["x"].attrs["units"], "s")
        np.testing.assert_array_equal(image_item.stack.data[0], image.T)
        np.testing.assert_allclose(image_item.stack.x_coords, [10.0, 12.0])
        np.testing.assert_allclose(image_item.stack.y_coords, [20.0, 23.0, 26.0])

    def test_browsable_experiment_opens_pxp(self) -> None:
        path = self.directory / "browse.pxp"
        image = np.ones((2, 3), dtype=np.float32)
        _write_test_pxp(
            path,
            [
                (_PXP_FOLDER_START, b"data"),
                (_PXP_WAVE, _test_ibw_bytes(image, name="image")),
                (_PXP_FOLDER_END, b""),
            ],
        )

        experiment = load_browsable_experiment(path)

        self.assertEqual(
            [experiment.item_path(item.item_id) for item in experiment.items()],
            ["root/data/image"],
        )

    def test_pxp_without_numeric_waves_or_records_is_an_error(self) -> None:
        text_only = self.directory / "text.pxp"
        _write_test_pxp(
            text_only,
            [(_PXP_WAVE, _test_ibw_bytes(np.array(["a"]), name="names"))],
        )
        with self.assertRaisesRegex(ValueError, r"not imported: 1 text wave"):
            load_pxp_experiment(text_only)

        not_packed = self.directory / "notes.pxp"
        not_packed.write_bytes(b"These are notes, not an Igor experiment.\n")
        with self.assertRaisesRegex(ValueError, "not an Igor packed experiment"):
            load_pxp_experiment(not_packed)

        truncated = self.directory / "truncated.pxp"
        whole = _test_ibw_bytes(np.ones((2, 3), np.float32), name="image")
        _write_test_pxp(truncated, [(_PXP_WAVE, whole)])
        truncated.write_bytes(truncated.read_bytes()[:-10])
        with self.assertRaisesRegex(ValueError, "or it is damaged"):
            load_pxp_experiment(truncated)

    def test_large_4d_ibw_is_read_chunk_by_chunk(self) -> None:
        """The wave never goes into memory whole: igor2 unpacks the headers,
        notes and labels, and the data are copied chunk by chunk; the result
        equals a normal read."""
        hyper = (np.arange(3 * 4 * 2 * 5) % 251).astype(np.int16).reshape(3, 4, 2, 5)
        environment = {"PYATHINA_TEMP_DIR": str(self.directory)}
        for byte_order in "<>":
            for version, long_name in ((5, ""), (7, "a long wave name")):
                if byte_order == ">" and version == 7:
                    continue  # Igor 8 and later write little-endian files only
                with self.subTest(byte_order=byte_order, version=version):
                    path = self.directory / f"hyper{version}{byte_order == '<'}.ibw"
                    _write_test_ibw(
                        path,
                        hyper,
                        name="hyper",
                        version=version,
                        long_name=long_name,
                        sf_a=[0.5, 2.0, 1.5, 3.0],
                        sf_b=[1.0, 2.0, 700.0, 10.0],
                        dim_units=["um", "um", "eV", "s"],
                        dim_labels=["", "", "energy", "time"],
                        note="a note",
                        byte_order=byte_order,
                    )
                    with patch.dict(os.environ, environment):
                        expected = load_ibw_stack(path)
                    with patch.dict(
                        os.environ, {**environment, "PYATHINA_ON_DEMAND_BYTES": "1"}
                    ), patch.object(
                        igor_io,
                        "_parse_binary_wave",
                        side_effect=AssertionError("read whole"),
                    ):
                        stack = load_ibw_stack(path)
                    self.assertTrue(ondemand.is_on_demand(stack.data))
                    self.assertEqual(stack.name, long_name or "hyper")
                    np.testing.assert_array_equal(stack.data, expected.data)
                    np.testing.assert_array_equal(stack.data, hyper.transpose(3, 2, 1, 0))
                    for axis in stack.axes:
                        np.testing.assert_allclose(
                            stack.data_array.coords[axis].values,
                            expected.data_array.coords[axis].values,
                        )
                    self.assertEqual(stack.data_array.attrs, expected.data_array.attrs)
        # The temporary copies are deleted already; on Windows, which keeps a
        # file that is in use, with their data.
        if os.name == "nt":
            del stack
            gc.collect()
        self.assertFalse(list(self.directory.glob("pyathina-4d-*")))

    def test_pxp_large_4d_wave_is_never_read_whole(self) -> None:
        path = self.directory / "mixed.pxp"
        hyper = np.arange(3 * 4 * 2 * 5, dtype=np.float32).reshape(3, 4, 2, 5)
        _write_test_pxp(
            path,
            [
                (_PXP_WAVE, _test_ibw_bytes(hyper, name="hyper", version=7, long_name="long hyper")),
                (_PXP_WAVE, _test_ibw_bytes(np.arange(6.0, dtype=np.float32), name="line")),
                (_PXP_WAVE, _test_ibw_bytes(np.array(["a", "b"]), name="labels")),
            ],
        )
        parse = igor_io._parse_binary_wave
        sizes = []

        def parse_small_waves(data):
            sizes.append(len(data))
            return parse(data)

        environment = {
            "PYATHINA_ON_DEMAND_BYTES": "1",
            "PYATHINA_TEMP_DIR": str(self.directory),
        }
        with patch.dict(os.environ, environment), patch.object(
            igor_io, "_parse_binary_wave", side_effect=parse_small_waves
        ):
            experiment = load_pxp_experiment(path)
        self.assertEqual(len(sizes), 2)  # the 1D and the text wave only
        stack = next(item for item in experiment.items() if item.name == "long hyper")
        self.assertTrue(ondemand.is_on_demand(stack.full_stack.data))
        np.testing.assert_array_equal(stack.full_stack.data, hyper.transpose(3, 2, 1, 0))
        self.assertEqual(
            [entry["reason"] for entry in experiment.metadata[IGOR_SKIPPED_WAVES_KEY]],
            ["text wave"],
        )

    def test_pxp_large_4d_wave_is_read_on_demand(self) -> None:
        path = self.directory / "hyper.pxp"
        hyper = np.arange(3 * 4 * 2 * 5, dtype=np.float32).reshape(3, 4, 2, 5)
        _write_test_pxp(path, [(_PXP_WAVE, _test_ibw_bytes(hyper, name="hyper"))])
        environment = {
            "PYATHINA_ON_DEMAND_BYTES": "1",
            "PYATHINA_TEMP_DIR": str(self.directory),
        }
        with patch.dict(os.environ, environment):
            experiment = load_pxp_experiment(path)

        values = experiment.items()[0].full_stack.data
        self.assertTrue(ondemand.is_on_demand(values))
        np.testing.assert_array_equal(values, hyper.transpose(3, 2, 1, 0))


class IgorLargeWaveTests(unittest.TestCase):
    """Igor 9 keeps waves from about 100 MB in records of its own: those
    waves were missing from imported .pxp files (the user, 2026-12-18)."""

    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        self.directory = Path(self._directory.name)

    def tearDown(self) -> None:
        self._directory.cleanup()

    def load(self, records):
        path = self.directory / "igor9.pxp"
        _write_test_pxp(path, records)
        return load_pxp_experiment(path)

    @staticmethod
    def igor_grid(shape):
        return np.meshgrid(*(np.arange(n, dtype=np.float64) for n in shape), indexing="ij")

    def test_a_large_wave_with_its_scaling_units_note_and_labels(self) -> None:
        p, q, r = self.igor_grid((5, 4, 3))
        values = p + 10 * q + 100 * r
        small = np.arange(6, dtype=np.float32).reshape(2, 3)
        experiment = self.load(
            [
                (_PXP_FOLDER_START, b"maps"),
                *_igor9_wave(_IGOR9_BIG_HEADER, values, blocks=(37,)),
                (_PXP_WAVE, _test_ibw_bytes(small, name="small")),
                (_PXP_FOLDER_END, b""),
            ]
        )
        waves = {item.name: item for item in experiment.items()}
        self.assertEqual(set(waves), {"big", "small"})
        big = waves["big"].stack
        self.assertEqual(experiment.folder_path(waves["big"].parent_id), "root/maps")
        np.testing.assert_array_equal(big.data, values.transpose(2, 1, 0))
        np.testing.assert_allclose(big.x_coords, 1.0 + 0.5 * np.arange(5))
        np.testing.assert_allclose(big.y_coords, 15.0 + 0.5 * np.arange(4))
        np.testing.assert_allclose(big.z_coords, 0.25 * np.arange(3))
        self.assertEqual([big.axis_units(axis) for axis in "xyz"], ["energy (eV)", "gap (mm)", "phase (mm)"])
        self.assertEqual(big.data_array.coords["x"].attrs["long_name"], "EnergyDim")
        record = big.data_array.attrs[IGOR_WAVE_METADATA_KEY]
        self.assertEqual((record["note"], record["data_units"], record["version"]), ("a note for the test", "ph/s", 6))
        self.assertEqual(record["path"], "root:maps:big")
        self.assertNotIn(IGOR_SKIPPED_WAVES_KEY, experiment.metadata)

    def test_formula_long_name_one_and_four_dimensions(self) -> None:
        line = np.arange(9, dtype=np.float64) * 0.5
        p, q, r, s = self.igor_grid((3, 2, 2, 2))
        hyper = p + 10 * q + 100 * r + 1000 * s
        experiment = self.load(
            [
                *_igor9_wave(_IGOR9_FORMULA_HEADER, line, blocks=(4,)),
                *_igor9_wave(_IGOR9_LONG_NAME_HEADER, hyper, blocks=(5, 7)),
            ]
        )
        waves = {item.name: item for item in experiment.items()}
        self.assertEqual(set(waves), {"withformula", "a_very_long_wave_name_that_is_longer_than_thirty_one"})
        profile = waves["withformula"].profile
        np.testing.assert_array_equal(profile.values, line)
        self.assertEqual(profile.attrs[IGOR_WAVE_METADATA_KEY]["formula"], "root:athinaV6test:short*2")
        hyper_item = waves["a_very_long_wave_name_that_is_longer_than_thirty_one"]
        np.testing.assert_array_equal(hyper_item.full_stack.data, hyper.transpose(3, 2, 1, 0))

    def test_large_4d_wave_is_read_on_demand(self) -> None:
        p, q, r, s = self.igor_grid((3, 2, 2, 2))
        hyper = (p + 10 * q + 100 * r + 1000 * s).astype(np.float32)
        environment = {"PYATHINA_ON_DEMAND_BYTES": "1", "PYATHINA_TEMP_DIR": str(self.directory)}
        with patch.dict(os.environ, environment):
            experiment = self.load(_igor9_wave(_IGOR9_BIG_HEADER, hyper, blocks=(10,), wave_type=2))
        values = experiment.items()[0].full_stack.data
        self.assertTrue(ondemand.is_on_demand(values))
        np.testing.assert_array_equal(values, hyper.transpose(3, 2, 1, 0))

    def test_complex_and_integer_values(self) -> None:
        p, q = self.igor_grid((4, 3))
        complex_values = (p + 1j * q).astype(np.complex64)
        words = (p * 3 - q).astype(np.int16)
        experiment = self.load(
            [
                *_igor9_wave(_IGOR9_BIG_HEADER, complex_values, blocks=(5,), wave_type=3),
                *_igor9_wave(_IGOR9_FORMULA_HEADER, words, wave_type=16),
            ]
        )
        waves = {item.name: item.stack for item in experiment.items()}
        np.testing.assert_array_equal(waves["big"].data[0], complex_values.T)
        np.testing.assert_array_equal(waves["withformula"].data[0], words.T.astype(np.float32))

    def test_values_missing_or_cut_short_are_listed(self) -> None:
        p, q = self.igor_grid((4, 3))
        records = _igor9_wave(_IGOR9_BIG_HEADER, p + q, blocks=(5,))
        small = np.arange(4, dtype=np.float32)
        experiment = self.load([*records[:2], (_PXP_WAVE, _test_ibw_bytes(small, name="kept"))])
        self.assertEqual([item.name for item in experiment.items()], ["kept"])
        skipped = experiment.metadata[IGOR_SKIPPED_WAVES_KEY]
        self.assertEqual((skipped[0]["path"], skipped[0]["reason"]), ("root:big", "unreadable wave"))
        self.assertIn("incomplete", skipped[0]["detail"])


if __name__ == "__main__":
    unittest.main()
