from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np

from pyathina.igor_io import load_browsable_experiment
from pyathina.io import (
    HDF5_FILE_EXTENSIONS,
    load_all_stacks_from_h5,
    load_stack_auto,
    load_stack_from_h5,
)
from pyathina.project_io import load_experiment_hdf5, save_experiment_hdf5
from pyathina.settings import use_isolated_settings


PSIZE = 5e-9
OBJ_ORIGIN = (-1.5e-6, -1.0e-6)


def _object_data() -> np.ndarray:
    y, x = np.mgrid[0:6, 0:8]
    amplitude = 1.0 + 0.1 * x + 0.01 * y
    phase = 0.2 * x - 0.1 * y
    return (amplitude * np.exp(1j * phase))[np.newaxis].astype(np.complex64)


def _probe_data() -> np.ndarray:
    # Larger than the object, as with multi-mode PtyPy probes.
    rng = np.random.default_rng(1)
    shape = (3, 10, 10)
    values = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    return values.astype(np.complex64)


def _write_storage(group: h5py.Group, data: np.ndarray, origin) -> None:
    group.attrs["type"] = "dict"
    dataset = group.create_dataset(
        "data",
        data=data,
        chunks=(1, *data.shape[1:]),
        compression="gzip",
    )
    dataset.attrs["type"] = "array"
    group.create_dataset("_psize", data=[PSIZE, PSIZE])
    group.create_dataset("_origin", data=list(origin))
    group.create_dataset("_center", data=[data.shape[1] / 2, data.shape[2] / 2])
    group.create_dataset("_energy", data=0.64)
    group.create_dataset("fill_value", data=np.complex64(-0.8 + 0.6j))
    group.create_dataset("nlayers", data=data.shape[0])
    group.create_dataset("layermap", data=np.arange(data.shape[0]))
    group.create_dataset("padding", data=2)
    group.create_dataset("ID", data=b"Sscan00G00")
    group.create_dataset(
        "_record",
        data=np.array((b"Sscan00G",), dtype=[("ID", "S8")]),
    )
    group.create_group("_pool").attrs["type"] = "dict"
    group.create_group("_recs").attrs["type"] = "dict"


def write_ptypy_file(path: Path) -> None:
    with h5py.File(path, "w") as h5:
        header = h5.create_group("header")
        header.create_dataset("description", data=b"Ptypy .h5 compatible storage format")
        header.create_dataset("kind", data=b"minimal")
        _write_storage(h5.create_group("content/obj/Sscan00G00"), _object_data(), OBJ_ORIGIN)
        _write_storage(
            h5.create_group("content/probe/Sscan00G00"),
            _probe_data(),
            (-2.5e-8, -2.5e-8),
        )
        pars = h5.create_group("content/pars")
        pars.create_dataset("data_type", data=b"single")
        runtime = h5.create_group("content/runtime/iter_info/00000")
        runtime.create_dataset("error", data=[6.0, 4.4, 0.09])
        runtime.create_dataset("engine", data=b"DM_cupy")


class PtyPyImportTests(unittest.TestCase):
    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        self.addCleanup(self._directory.cleanup)
        self.directory = Path(self._directory.name)
        self.path = self.directory / "rec_scan_000001.ptyr"
        write_ptypy_file(self.path)

    def test_ptyr_extension_is_recognised_as_hdf5(self) -> None:
        self.assertIn(".ptyr", HDF5_FILE_EXTENSIONS)
        stack = load_stack_auto(self.path)
        self.assertIn("/content/obj/Sscan00G00/data", stack.name)

    def test_auto_load_prefers_object_and_returns_amplitude(self) -> None:
        stack = load_stack_auto(self.path)

        self.assertEqual(stack.data.shape, (1, 6, 8))
        self.assertEqual(stack.data.dtype, np.float32)
        np.testing.assert_allclose(stack.data, np.abs(_object_data()), rtol=1e-6)
        self.assertEqual(stack.data_array.attrs["complex_component"], "amplitude")

    def test_object_phase_and_pixel_size_calibration(self) -> None:
        stack = load_stack_from_h5(
            self.path,
            dataset_path="/content/obj/Sscan00G00/data",
            complex_component="phase",
        )

        np.testing.assert_allclose(stack.data, np.angle(_object_data()), atol=1e-6)
        self.assertEqual(stack.axis_units("x"), "µm")
        self.assertEqual(stack.axis_units("y"), "µm")
        np.testing.assert_allclose(
            stack.y_coords,
            (OBJ_ORIGIN[0] + np.arange(6) * PSIZE) * 1e6,
        )
        np.testing.assert_allclose(
            stack.x_coords,
            (OBJ_ORIGIN[1] + np.arange(8) * PSIZE) * 1e6,
        )

    def test_load_all_gives_amplitude_and_phase_for_object_and_probe(self) -> None:
        stacks = load_all_stacks_from_h5(self.path)

        names = [stack.name for stack in stacks]
        self.assertEqual(len(stacks), 4)
        self.assertTrue(names[0].endswith("/content/obj/Sscan00G00/data [amplitude]"))
        self.assertTrue(names[1].endswith("/content/obj/Sscan00G00/data [phase]"))
        self.assertTrue(names[2].endswith("/content/probe/Sscan00G00/data [amplitude]"))
        self.assertTrue(names[3].endswith("/content/probe/Sscan00G00/data [phase]"))
        probe = stacks[2]
        self.assertEqual(probe.data.shape, (3, 10, 10))
        self.assertEqual(probe.data_array.coords["z"].attrs["long_name"], "mode")
        np.testing.assert_allclose(probe.data, np.abs(_probe_data()), rtol=1e-6)

    def test_complex_and_compound_metadata_is_json_friendly(self) -> None:
        stack = load_stack_auto(self.path)
        items = stack.data_array.attrs["h5_scalar_and_string_items"]

        fill_value = items["/content/obj/Sscan00G00/fill_value"]
        np.testing.assert_allclose(fill_value, [-0.8, 0.6], rtol=1e-6)
        self.assertEqual(items["/content/obj/Sscan00G00/_record"], {"ID": "Sscan00G"})
        self.assertEqual(items["/header/description"], "Ptypy .h5 compatible storage format")

    def test_browsable_experiment_keeps_group_tree(self) -> None:
        experiment = load_browsable_experiment(self.path)

        names = sorted(item.name for item in experiment.items())
        self.assertEqual(
            names,
            ["data amplitude", "data amplitude", "data phase", "data phase"],
        )
        folder_names = {folder.name for folder in experiment.folders()}
        self.assertTrue({"content", "obj", "probe", "Sscan00G00"} <= folder_names)
        # Groups without image datasets are not kept as empty folders.
        self.assertNotIn("runtime", folder_names)
        self.assertNotIn("_pool", folder_names)

    def test_loaded_ptypy_stack_saves_in_project(self) -> None:
        use_isolated_settings()
        from pyathina.experiment import Experiment

        experiment = Experiment()
        for stack in load_all_stacks_from_h5(self.path):
            experiment.add_stack(stack)
        destination = save_experiment_hdf5(experiment, self.directory / "project.h5")

        reloaded = load_experiment_hdf5(destination)
        self.assertEqual(len(reloaded.items()), 4)

    def test_generic_complex_hdf5_dataset_loads(self) -> None:
        path = self.directory / "complex.h5"
        data = (np.arange(12).reshape(3, 4) * (1 + 1j)).astype(np.complex128)
        with h5py.File(path, "w") as h5:
            h5.create_dataset("/a/b/field", data=data)

        stacks = load_all_stacks_from_h5(path)

        self.assertEqual(len(stacks), 2)
        np.testing.assert_allclose(stacks[0].data[0], np.abs(data), rtol=1e-6)
        np.testing.assert_allclose(stacks[1].data[0], np.angle(data), atol=1e-6)
        self.assertEqual(stacks[0].axis_units("x"), "px")


if __name__ == "__main__":
    unittest.main()
