from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from pyAthina.igor_io import (
    IGOR_WAVE_METADATA_KEY,
    load_browsable_experiment,
    load_h5xp_experiment,
    load_h5xp_packed_data_experiment,
    load_ibw_profile,
    load_ibw_stack,
)
from pyAthina.io import load_stack_auto


def _igor_c_string(value: str, size: int) -> bytes:
    encoded = value.encode("utf-8")[: max(0, size - 1)]
    return encoded + b"\0" * (size - len(encoded))


def _igor_unit(value: str) -> bytes:
    return _igor_c_string(value, 4)


def _ibw_type_code(data: np.ndarray) -> int:
    dtype = np.dtype(data.dtype)
    if dtype == np.dtype("float32"):
        return 2
    if dtype == np.dtype("float64"):
        return 4
    raise TypeError(f"Unsupported test dtype: {dtype}")


def _write_test_ibw(
    path: Path,
    data,
    *,
    name: str = "wave",
    version: int = 5,
    long_name: str = "",
    sf_a=(),
    sf_b=(),
    dim_units=(),
    data_units: str = "",
    note: str = "",
) -> None:
    array = np.asarray(data)
    if array.ndim > 4:
        raise ValueError("Igor waves support up to four dimensions.")
    wave_data = array.tobytes(order="F")
    note_data = note.encode("utf-8")
    long_name_data = long_name.encode("utf-8") if version == 7 else b""
    n_dim = list(array.shape) + [0] * (4 - array.ndim)
    deltas = list(sf_a) + [1.0] * (4 - len(sf_a))
    starts = list(sf_b) + [0.0] * (4 - len(sf_b))
    dim_units = list(dim_units) + [""] * (4 - len(dim_units))
    options_size1 = len(long_name_data) if version == 7 else 0
    bin_header = struct.pack(
        "<2h15l",
        version,
        0,
        320 + len(wave_data),
        0,
        len(note_data),
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        options_size1,
        0,
    )
    wave_header = bytearray(320)
    struct.pack_into("<l", wave_header, 12, int(array.size))
    struct.pack_into("<h", wave_header, 16, _ibw_type_code(array))
    struct.pack_into("<h", wave_header, 26, 1)
    wave_header[28:60] = _igor_c_string(name, 32)
    struct.pack_into("<4l", wave_header, 68, *n_dim)
    struct.pack_into("<4d", wave_header, 84, *deltas[:4])
    struct.pack_into("<4d", wave_header, 116, *starts[:4])
    wave_header[148:152] = _igor_unit(data_units)
    for index, unit in enumerate(dim_units[:4]):
        start = 152 + index * 4
        wave_header[start:start + 4] = _igor_unit(unit)
    path.write_bytes(bin_header + wave_header + wave_data + note_data + long_name_data)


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
                volume.attrs["IGORWaveUnits"] = ["um", "um", "eV"]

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

if __name__ == "__main__":
    unittest.main()
