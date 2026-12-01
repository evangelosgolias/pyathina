from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np

from pyathina.io import load_stack_from_h5, load_stacks_from_files


def _write_custom_hdf5(path: Path, offset: float = 0.0) -> None:
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 4) + offset
    with h5py.File(path, "w") as h5:
        h5.create_dataset("/scan/detector/images", data=data)
        h5.create_dataset("/scan/axes/energy", data=[705.0, 706.0])
        h5.create_dataset("/scan/axes/y", data=[0.0, 2.0, 4.0])
        h5.create_dataset("/scan/axes/x", data=[10.0, 11.0, 12.0, 13.0])
        h5.create_dataset("/scan/metadata/temperature", data=83.5)
        h5.create_dataset("/scan/metadata/polarization", data=b"left")


def _profile() -> dict[str, object]:
    return {
        "name": "test beamline",
        "data_path": "/scan/detector/images",
        "axes": {
            "z": {"path": "/scan/axes/energy", "label": "Energy", "units": "eV"},
            "y": {"path": "/scan/axes/y", "label": "Y", "units": "um"},
            "x": {"path": "/scan/axes/x", "label": "X", "units": "um"},
        },
        "metadata": [
            {
                "path": "/scan/metadata/temperature",
                "label": "Temperature",
                "units": "K",
            },
            {
                "path": "/scan/metadata/polarization",
                "label": "Polarization",
                "units": "",
            },
        ],
    }


class HDF5ImportProfileTests(unittest.TestCase):
    def test_loads_custom_hdf5_paths_axes_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "custom.h5"
            _write_custom_hdf5(path)

            stack = load_stack_from_h5(path, import_profile=_profile())

            self.assertEqual(stack.data.shape, (2, 3, 4))
            np.testing.assert_allclose(stack.z_coords, [705.0, 706.0])
            np.testing.assert_allclose(stack.y_coords, [0.0, 2.0, 4.0])
            np.testing.assert_allclose(stack.x_coords, [10.0, 11.0, 12.0, 13.0])
            self.assertEqual(stack.axis_units("z"), "eV")
            self.assertEqual(stack.axis_units("y"), "um")
            metadata = stack.data_array.attrs["h5_mapped_metadata"]
            self.assertEqual(metadata["Temperature"]["value"], 83.5)
            self.assertEqual(metadata["Temperature"]["units"], "K")
            self.assertEqual(metadata["Polarization"]["value"], "left")

    def test_loads_hdf5_folder_files_with_shared_profile(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "frame-1.h5"
            second = Path(directory) / "frame-2.h5"
            _write_custom_hdf5(first, offset=0.0)
            _write_custom_hdf5(second, offset=100.0)

            stack = load_stacks_from_files(
                [second, first],
                h5_import_profile=_profile(),
                name="folder",
            )

            self.assertEqual(stack.name, "folder")
            self.assertEqual(stack.data.shape, (4, 3, 4))
            np.testing.assert_allclose(stack.data[0], np.arange(12).reshape(3, 4))
            np.testing.assert_allclose(
                stack.data[-1],
                np.arange(12, 24).reshape(3, 4) + 100.0,
            )
            self.assertEqual(len(stack.data_array.attrs["source_files"]), 2)


if __name__ == "__main__":
    unittest.main()
