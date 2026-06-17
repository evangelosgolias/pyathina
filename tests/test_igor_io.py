from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from pyAthina.igor_io import (
    IGOR_WAVE_METADATA_KEY,
    load_h5xp_experiment,
    load_h5xp_packed_data_experiment,
)


class IgorIOTests(unittest.TestCase):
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
