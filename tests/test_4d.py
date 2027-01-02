"""4D datasets: the chunk axis t in the model, files, console and tools."""

from __future__ import annotations

import gc
import os
import struct
import tempfile
import time
import unittest
import warnings
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import h5py
import numpy as np
import tifffile
from PyQt6.QtCore import QPointF, QRectF
from PyQt6.QtWidgets import QDialog, QInputDialog, QMessageBox

from pyathina import chunks, ondemand
from pyathina.chunks import ChunkRunCancelled
from pyathina.experiment import Experiment
from pyathina.hdf5_parallel import read_array, write_compressed
from pyathina.image_operations import (
    IMAGE_OPERATIONS_METADATA_KEY,
    bin_stack,
    layer_images,
    layer_labels,
    reverse_stack,
)
from pyathina.io import _file_holds_4d, choose_h5_dataset, load_stack_auto, load_stacks_from_files
from pyathina.models import ImageStack
from pyathina.processing import translation_transform_from_shift
from pyathina.operation_dialogs import CombineChunksDialog
from pyathina.project_io import (
    PROJECT_VERSION,
    PROJECT_VERSION_4D,
    load_experiment_hdf5,
    save_experiment_hdf5,
)
from pyathina.scripting import PyAthinaSession
from pyathina.tiff_export import export_image_item_tiff
from pyathina.wave_console import WaveConsole
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose


def hyper(nt=3, nz=4, ny=5, nx=6, dtype=np.float32) -> np.ndarray:
    """Values t*1000 + z*100 + y*10 + x: each point says where it is."""
    t, z, y, x = np.meshgrid(
        np.arange(nt), np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij"
    )
    return (t * 1000 + z * 100 + y * 10 + x).astype(dtype)


def hyper_stack(name="hs", **sizes) -> ImageStack:
    return ImageStack(hyper(**sizes), name=name).with_linear_axis_ranges(
        t_range=(0.0, 1.0 * (sizes.get("nt", 3) - 1)),
        axis_labels={"t": "time"},
        axis_units={"t": "s"},
    )


class ModelTests(unittest.TestCase):
    def test_axes_sizes_and_chunk_views(self) -> None:
        stack = hyper_stack()
        self.assertTrue(stack.is_4d)
        self.assertEqual(stack.axes, ("t", "z", "y", "x"))
        self.assertEqual((stack.n_chunks, stack.n_images, stack.shape2d), (3, 4, (5, 6)))
        view = stack.chunk(2)
        self.assertFalse(view.is_4d)
        np.testing.assert_array_equal(view.data, hyper()[2])
        self.assertTrue(np.shares_memory(view.data, stack.data))
        self.assertIs(view.data_array.attrs, stack.data_array.attrs)
        self.assertEqual(view.chunk_info.index, 2)
        self.assertEqual(view.chunk_info.value_text(), "2 s")
        view.data_array.attrs["note"] = "shared"
        self.assertEqual(stack.data_array.attrs["note"], "shared")
        with self.assertRaises(IndexError):
            stack.chunk(3)

    def test_with_chunk_copies_and_widens(self) -> None:
        stack = ImageStack(hyper(dtype=np.uint16), name="ints")
        new = ImageStack(np.full((4, 5, 6), 0.5))
        result = stack.with_chunk(1, new)
        self.assertEqual(result.data.dtype, np.float64)
        np.testing.assert_array_equal(result.data[1], 0.5)
        np.testing.assert_array_equal(result.data[0], hyper()[0])
        np.testing.assert_array_equal(stack.data[1], hyper()[1])  # unchanged
        with self.assertRaisesRegex(ValueError, "all chunks"):
            stack.with_chunk(0, ImageStack(np.zeros((4, 5, 5))))

    def test_map_chunks_runs_primary_first_and_checks_sizes(self) -> None:
        stack = hyper_stack()
        order = []

        def double(chunk):
            order.append(chunk.chunk_info.index)
            return ImageStack(np.asarray(chunk.data)[:, :2] * 2)

        result = stack.map_chunks(double, primary=1)
        self.assertEqual(order, [1, 0, 2])
        np.testing.assert_array_equal(result.data, hyper()[:, :, :2] * 2)
        np.testing.assert_array_equal(result.t_coords, [0, 1, 2])
        self.assertEqual(result.axis_units("t"), "s")
        with self.assertRaisesRegex(ValueError, "one size"):
            stack.map_chunks(lambda c: ImageStack(np.zeros((1, 1, c.chunk_info.index + 1))))

    def test_single_chunk_is_3d_and_from_chunks(self) -> None:
        self.assertEqual(ImageStack(np.zeros((1, 2, 3, 4))).axes, ("z", "y", "x"))
        stack = hyper_stack()
        joined = ImageStack.from_chunks(
            [stack.chunk(2), stack.chunk(0)], t_values=[5.0, 7.0], t_units="K"
        )
        np.testing.assert_array_equal(joined.data, hyper()[[2, 0]])
        np.testing.assert_array_equal(joined.t_coords, [5.0, 7.0])
        self.assertEqual(joined.axis_units("t"), "K")

    def test_owned_copy_shares_only_read_only_values(self) -> None:
        values = hyper()
        self.assertFalse(np.shares_memory(ImageStack(values).owned_copy().data, values))
        values.flags.writeable = False
        copy = ImageStack(values).owned_copy()
        self.assertTrue(np.shares_memory(copy.data, values))
        copy.data_array.attrs["x"] = 1
        self.assertNotIn("x", ImageStack(values).data_array.attrs)


class ExperimentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.experiment = Experiment()
        self.item = self.experiment.add_stack(hyper_stack())

    def test_stack_is_the_current_chunk(self) -> None:
        item = self.item
        self.assertTrue(item.is_4d)
        self.assertEqual(item.stack.data.shape, (4, 5, 6))
        self.assertIs(item.stack, item.stack)
        item.chunk_index = 2
        np.testing.assert_array_equal(item.stack.data, hyper()[2])
        item.chunk_index = 9
        self.assertEqual(item.current_chunk, 2)

    def test_three_d_results_replace_the_current_chunk(self) -> None:
        item = self.item
        item.chunk_index = 1
        signature = item.change_signature()
        item.chunk_index = 0
        self.assertEqual(signature, item.change_signature())  # moving is no change
        item.chunk_index = 1
        self.experiment.update_stack(item.item_id, ImageStack(np.zeros((4, 5, 6))), update_name=False)
        np.testing.assert_array_equal(item.full_stack.data[1], 0)
        np.testing.assert_array_equal(item.full_stack.data[2], hyper()[2])
        np.testing.assert_array_equal(item.original_stack.data, hyper())
        self.assertNotEqual(signature, item.change_signature())
        with self.assertRaises(ValueError):
            item.stack = ImageStack(np.zeros((4, 5, 5)))
        self.experiment.update_stack(item.item_id, ImageStack(np.ones((2, 2, 2))), update_name=False, whole=True)
        self.assertFalse(item.is_4d)

    def test_copies_backups_snapshots_and_names_keep_all_chunks(self) -> None:
        item = self.item
        item.chunk_index = 2
        item.all_chunks = True
        self.experiment.rename_item(item.item_id, "renamed")
        self.assertEqual((item.full_stack.name, item.stack.name), ("renamed", "renamed"))
        self.assertTrue(self.experiment.make_copy(item.item_id).is_4d)
        self.assertTrue(self.experiment.create_backup(item.item_id).full_stack.is_4d)
        snapshot = self.experiment.snapshot().get(item.item_id)
        self.assertEqual(snapshot.full_stack.data.shape, (3, 4, 5, 6))
        self.assertEqual(snapshot.chunk_index, 2)
        self.assertTrue(snapshot.all_chunks)


class FileTests(unittest.TestCase):
    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        self.directory = Path(self._directory.name)
        self._environment = dict(os.environ)
        os.environ["PYATHINA_TEMP_DIR"] = str(self.directory)

    def tearDown(self) -> None:
        os.environ.clear()
        os.environ.update(self._environment)
        gc.collect()  # Windows deletes no file that is in use
        self._directory.cleanup()

    def test_hdf5_in_memory_and_on_demand(self) -> None:
        values = hyper()
        path = self.directory / "data.h5"
        with h5py.File(path, "w") as h5:
            h5["plain"] = values
            h5.create_dataset("packed", data=values, compression="gzip", chunks=(1, 4, 5, 6))
            h5["counts"] = values.astype(np.uint16)
        stack = load_stack_auto(path, dataset_path="/plain")
        self.assertEqual(stack.axes, ("t", "z", "y", "x"))
        self.assertFalse(ondemand.is_on_demand(stack.data))
        os.environ["PYATHINA_ON_DEMAND_BYTES"] = "1"
        for name in ("plain", "packed", "counts"):
            with self.subTest(name):
                stack = load_stack_auto(path, dataset_path=f"/{name}")
                self.assertTrue(ondemand.is_on_demand(stack.data))
                self.assertFalse(stack.data.flags.writeable)
                self.assertEqual(stack.data.dtype, np.float32)
                np.testing.assert_array_equal(stack.data, values)
        # Converted copies are temporary files: deleted at once, or with
        # their data on Windows, which keeps a file that is in use.
        if os.name == "nt":
            del stack
            gc.collect()
        self.assertEqual(sorted(p.name for p in self.directory.iterdir()), ["data.h5"])

    def test_files_a_crash_left_are_deleted_at_the_next_start(self) -> None:
        # On Windows (2026-12-13): over a gigabyte each, they stayed.
        old, new, other = (self.directory / name for name in (
            "pyathina-4d-old.bin", "pyathina-4d-new.bin", "other-4d-old.bin"
        ))
        for path in (old, new, other):
            path.write_bytes(b"values")
        for path in (old, other):
            os.utime(path, (time.time() - 2 * 86400,) * 2)
        self.assertEqual(ondemand.remove_left_behind(), 1)
        self.assertEqual(sorted(p.name for p in self.directory.iterdir()), ["other-4d-old.bin", "pyathina-4d-new.bin"])

    def test_on_demand_data_are_shared_not_copied(self) -> None:
        path = self.directory / "data.npy"
        np.save(path, hyper())
        os.environ["PYATHINA_ON_DEMAND_BYTES"] = "1"
        experiment = Experiment()
        item = experiment.add_stack(load_stack_auto(path))
        self.assertTrue(ondemand.is_on_demand(item.full_stack.data))
        self.assertTrue(np.shares_memory(item.full_stack.data, item.original_stack.data))
        snapshot = experiment.snapshot().get(item.item_id)
        self.assertTrue(np.shares_memory(snapshot.full_stack.data, item.full_stack.data))
        item.stack = ImageStack(np.zeros((4, 5, 6), np.float32))  # a tool result
        self.assertFalse(ondemand.is_on_demand(item.full_stack.data))
        np.testing.assert_array_equal(item.original_stack.data, hyper())

    def test_a_saved_original_keeps_its_own_scale(self) -> None:
        # With its values shared, as data read on demand have them, a saved
        # original took the scale and metadata of its dataset (2026-12-13).
        path = self.directory / "data.npy"
        np.save(path, hyper())
        for limit in ("1", None):  # on demand; in memory
            if limit is None:
                os.environ.pop("PYATHINA_ON_DEMAND_BYTES", None)
            else:
                os.environ["PYATHINA_ON_DEMAND_BYTES"] = limit
            with self.subTest(on_demand=limit is not None):
                experiment = Experiment()
                item = experiment.add_stack(load_stack_auto(path))
                values = item.full_stack.data
                scaled = item.full_stack.data_array.assign_coords(x=np.arange(6) * 0.5)
                scaled.attrs["note"] = "scaled"
                item.full_stack = ImageStack.from_xarray(scaled, name="scaled")
                item.original_stack = ImageStack.from_xarray(
                    item.original_stack.data_array.copy(deep=False, data=values), name="original"
                )
                saved = save_experiment_hdf5(experiment, self.directory / "saved.h5")
                for copy in (
                    experiment.snapshot().get(item.item_id),
                    experiment.snapshot(copy_arrays=False).get(item.item_id),
                    load_experiment_hdf5(saved).get(item.item_id),
                ):
                    np.testing.assert_array_equal(copy.full_stack.x_coords, np.arange(6) * 0.5)
                    np.testing.assert_array_equal(copy.original_stack.x_coords, np.arange(6))
                    self.assertEqual(copy.full_stack.data_array.attrs.get("note"), "scaled")
                    self.assertNotIn("note", copy.original_stack.data_array.attrs)
                    np.testing.assert_array_equal(copy.original_stack.data, hyper())
                # One copy of the values for both.
                copy = experiment.snapshot().get(item.item_id)
                self.assertTrue(np.shares_memory(copy.full_stack.data, copy.original_stack.data))
                self.assertEqual(
                    np.shares_memory(copy.full_stack.data, values), limit is not None
                )
                del item, values, scaled, copy, experiment

    def test_small_numpy_files_are_copied(self) -> None:
        path = self.directory / "small.npy"
        np.save(path, hyper())
        stack = load_stack_auto(path)
        self.assertTrue(stack.data.flags.writeable)
        self.assertFalse(ondemand.is_on_demand(stack.data))

    def test_numpy_files_are_never_memory_mapped(self) -> None:
        values = hyper().astype(">f8")  # another byte order and type
        path = self.directory / "big.npy"
        np.save(path, values)
        os.environ["PYATHINA_ON_DEMAND_BYTES"] = "1"
        real_load, real_map = np.load, ondemand.map_file
        mapped = []

        def load_without_mapping(*args, **kwargs):
            self.assertIsNone(kwargs.get("mmap_mode"))
            return real_load(*args, **kwargs)

        def map_file(file_path, *args, **kwargs):
            mapped.append(Path(file_path).name)
            return real_map(file_path, *args, **kwargs)

        with patch("numpy.load", side_effect=load_without_mapping), patch.object(
            ondemand, "map_file", side_effect=map_file
        ):
            stack = load_stack_auto(path)
        self.assertTrue(ondemand.is_on_demand(stack.data))
        np.testing.assert_array_equal(stack.data, values.astype(np.float32))
        self.assertEqual(len(mapped), 1)  # the temporary copy only
        self.assertNotEqual(mapped[0], "big.npy")
        fortran = self.directory / "fortran.npy"
        np.save(fortran, np.asfortranarray(hyper()))
        stack = load_stack_auto(fortran)  # read in memory instead
        self.assertFalse(ondemand.is_on_demand(stack.data))
        np.testing.assert_array_equal(stack.data, hyper())
        truncated = self.directory / "truncated.npy"
        truncated.write_bytes(path.read_bytes()[:-8])
        with self.assertRaises(ValueError):
            load_stack_auto(truncated)
        self.assertEqual(
            sorted(p.name for p in self.directory.iterdir()),
            ["big.npy", "fortran.npy", "truncated.npy"],
        )

    def test_tiff_hyperstacks_and_export(self) -> None:
        values = hyper()
        imagej = self.directory / "imagej.tif"
        tifffile.imwrite(imagej, values, imagej=True, metadata={"axes": "TZYX"})
        np.testing.assert_array_equal(load_stack_auto(imagej).data, values)
        os.environ["PYATHINA_ON_DEMAND_BYTES"] = "1"
        stack = load_stack_auto(imagej)
        self.assertTrue(ondemand.is_on_demand(stack.data))
        np.testing.assert_array_equal(stack.data, values)
        del os.environ["PYATHINA_ON_DEMAND_BYTES"]
        experiment = Experiment()
        item = experiment.add_stack(hyper_stack())
        item.chunk_index = 1
        exported = export_image_item_tiff(item, self.directory / "all.tif")
        with tifffile.TiffFile(exported) as tiff:
            self.assertEqual(tiff.series[0].axes, "TZYX")
        loaded = load_stack_auto(exported)
        np.testing.assert_array_equal(loaded.data, values)
        # The times the export kept, not chunk numbers.
        np.testing.assert_array_equal(loaded.t_coords, [0.0, 1.0, 2.0])
        self.assertEqual(loaded.axis_units("t"), "s")
        frame = export_image_item_tiff(item, self.directory / "one.tif", frame_index=2)
        np.testing.assert_array_equal(tifffile.imread(frame), values[1, 2])

    def test_igor_binary_wave_with_chunks(self) -> None:
        wave = np.arange(3 * 4 * 2 * 5, dtype=np.float32).reshape(3, 4, 2, 5)  # x, y, z, t
        path = self.directory / "hyper.ibw"
        _write_ibw(path, wave, sf_a=[0.5, 1, 10, 2], sf_b=[0, 0, 700, 100], units=["um", "um", "eV", "s"])
        stack = load_stack_auto(path)
        np.testing.assert_array_equal(stack.data, wave.transpose(3, 2, 1, 0))
        np.testing.assert_allclose(stack.t_coords, [100, 102, 104, 106, 108])
        self.assertEqual(stack.axis_units("t"), "s")

    def test_igor_hdf5_experiment_wave_with_chunks(self) -> None:
        from pyathina.igor_io import load_h5xp_experiment

        wave = np.arange(3 * 4 * 2 * 5, dtype=np.float32).reshape(3, 4, 2, 5)  # x, y, z, t
        path = self.directory / "igor.h5xp"
        with h5py.File(path, "w") as h5:
            dataset = h5.create_dataset("hyper", data=wave)
            dataset.attrs["IGORWaveScaling"] = [
                [0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [10.0, 700.0], [0.5, 2.0],
            ]
            # The data units first (see test_igor_io).
            dataset.attrs["IGORWaveUnits"] = ["ct", "um", "um", "eV", "s"]
        item = load_h5xp_experiment(path).items()[0]
        np.testing.assert_array_equal(item.full_stack.data, wave.transpose(3, 2, 1, 0))
        np.testing.assert_allclose(item.full_stack.t_coords, [2.0, 2.5, 3.0, 3.5, 4.0])
        self.assertEqual(item.full_stack.axis_units("t"), "s")

    def test_four_d_files_are_not_joined_with_others(self) -> None:
        first = self.directory / "a.npy"
        second = self.directory / "b.npy"
        np.save(first, hyper())
        np.save(second, hyper())
        # Refused from the file headers, before anything is loaded.
        with patch("pyathina.io.load_stack_auto", side_effect=AssertionError("loaded")):
            with self.assertRaisesRegex(ValueError, "a.npy holds 4D data"):
                load_stacks_from_files([first, second])

    def test_file_headers_tell_4d_data(self) -> None:
        npy3, npy4, single = (self.directory / name for name in ("s.npy", "h.npy", "one.npy"))
        np.save(npy3, hyper()[0])
        np.save(npy4, hyper())
        np.save(single, hyper()[:1])  # one chunk: an ordinary stack
        tiff = self.directory / "h.tif"
        tifffile.imwrite(tiff, hyper(), imagej=True, metadata={"axes": "TZYX"})
        ibw = self.directory / "h.ibw"
        _write_ibw(ibw, hyper().transpose(3, 2, 1, 0), sf_a=(1, 1, 1, 1), sf_b=(0, 0, 0, 0), units=("", "", "", ""))
        h5 = self.directory / "h.h5"
        with h5py.File(h5, "w") as handle:
            handle["data"] = hyper()
        for path, expected in ((npy3, False), (npy4, True), (single, False), (tiff, True), (ibw, True), (h5, True)):
            with self.subTest(path=path.name):
                self.assertEqual(_file_holds_4d(path), expected)
                self.assertEqual(load_stack_auto(path).is_4d, expected)

    def test_hdf5_default_dataset_prefers_a_stack(self) -> None:
        path = self.directory / "mixed.h5"
        with h5py.File(path, "w") as h5:
            h5["image"] = np.zeros((50, 50))
            h5["stack"] = np.zeros((2, 5, 6))
            h5["cube"] = hyper()  # the largest
        self.assertEqual(choose_h5_dataset(path), "/stack")  # as before 4D support
        with h5py.File(path, "a") as h5:
            del h5["stack"]
        self.assertEqual(choose_h5_dataset(path), "/cube")  # 4D before an image

    def test_tiff_with_four_axes_but_no_time_is_refused(self) -> None:
        path = self.directory / "channels.tif"
        # Three channels were taken for colours, and mixed into gray images.
        for channels, axes in ((2, "ZCYX"), (3, "ZCYX"), (3, "TCYX")):
            tifffile.imwrite(
                path, hyper(nt=4, nz=channels), imagej=True, metadata={"axes": axes}
            )
            with self.assertRaisesRegex(ValueError, f"axes {axes}.* no time axis with slices"):
                load_stack_auto(path)
        # A time series of colour stacks is 4D once the colours are gray.
        colour = self.directory / "colour.tif"
        rgb = np.random.default_rng(1).integers(0, 255, (3, 2, 5, 6, 3), dtype=np.uint8)
        tifffile.imwrite(colour, rgb, imagej=True, metadata={"axes": "TZYXS"})
        stack = load_stack_auto(colour)
        self.assertEqual(stack.data.shape, (3, 2, 5, 6))
        self.assertEqual(stack.data_array.attrs["source_color_mode"], "RGB")

    def test_read_array_reads_one_entry_of_the_first_axis(self) -> None:
        big = np.random.default_rng(0).random((3, 4, 300, 300)).astype(np.float32)  # > 4 MB: parallel
        path = self.directory / "chunks.h5"
        with h5py.File(path, "w") as h5:
            write_compressed(h5, "parallel", big)
            h5.create_dataset("paired", data=big, chunks=(2, 1, 300, 300), compression="gzip", shuffle=True)
            h5["small"] = hyper()
        with h5py.File(path, "r") as h5:
            for name in ("parallel", "paired", "small"):
                dataset = h5[name]
                for index in range(dataset.shape[0]):
                    with self.subTest(name=name, index=index):
                        np.testing.assert_array_equal(read_array(dataset, index), dataset[index])
                np.testing.assert_array_equal(read_array(dataset), dataset[()])
            with self.assertRaises(IndexError):
                read_array(h5["paired"], 3)

    def test_large_4d_projects_reopen_on_demand(self) -> None:
        experiment = Experiment()
        item = experiment.add_stack(hyper_stack())
        changed = experiment.add_stack(hyper_stack(name="changed"))
        changed.stack = ImageStack(np.full((4, 5, 6), -1.0, np.float32))  # chunk 0 changed
        path = self.directory / "big.h5"
        save_experiment_hdf5(experiment, path)
        os.environ["PYATHINA_ON_DEMAND_BYTES"] = "1"
        restored = load_experiment_hdf5(path)
        same = restored.get(item.item_id)
        self.assertTrue(ondemand.is_on_demand(same.full_stack.data))
        np.testing.assert_array_equal(same.full_stack.data, hyper())
        self.assertTrue(np.shares_memory(same.full_stack.data, same.original_stack.data))
        other = restored.get(changed.item_id)
        self.assertTrue(ondemand.is_on_demand(other.original_stack.data))
        np.testing.assert_array_equal(other.full_stack.data[0], -1.0)
        np.testing.assert_array_equal(other.original_stack.data, hyper())
        # No room for the temporary copy: read into memory, as before.
        with patch("pyathina.ondemand.fill_temporary", side_effect=OSError("disk full")):
            fallback = load_experiment_hdf5(path).get(item.item_id)
        self.assertFalse(ondemand.is_on_demand(fallback.full_stack.data))
        np.testing.assert_array_equal(fallback.full_stack.data, hyper())

    def test_project_round_trip_and_version(self) -> None:
        experiment = Experiment()
        plain = experiment.add_stack(ImageStack(np.zeros((2, 3, 4)), name="plain"))
        path = self.directory / "three.h5"
        save_experiment_hdf5(experiment, path)
        with h5py.File(path, "r") as h5:
            self.assertEqual(int(h5.attrs["format_version"]), PROJECT_VERSION)
        item = experiment.add_stack(hyper_stack())
        item.chunk_index = 2
        # The "All chunks" switch was not saved: processing went back to the
        # chunk shown after the experiment was opened again.
        item.all_chunks = True
        path = self.directory / "four.h5"
        save_experiment_hdf5(experiment, path)
        with h5py.File(path, "r") as h5:
            self.assertEqual(int(h5.attrs["format_version"]), PROJECT_VERSION_4D)
        restored = load_experiment_hdf5(path).get(item.item_id)
        np.testing.assert_array_equal(restored.full_stack.data, hyper())
        np.testing.assert_array_equal(restored.full_stack.t_coords, [0, 1, 2])
        self.assertEqual(restored.full_stack.axis_units("t"), "s")
        self.assertEqual(restored.chunk_index, 2)
        self.assertTrue(restored.all_chunks)
        self.assertFalse(load_experiment_hdf5(path).get(plain.item_id).all_chunks)
        # Unchanged 4D data are held once, read-only.
        self.assertTrue(np.shares_memory(restored.full_stack.data, restored.original_stack.data))
        self.assertFalse(restored.full_stack.data.flags.writeable)
        self.assertEqual(load_experiment_hdf5(path).get(plain.item_id).full_stack.data.shape, (2, 3, 4))


class ChunkOperationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.stack = hyper_stack()
        self.mask = np.zeros((5, 6), bool)
        self.mask[1:3, 2:4] = True

    def test_extract_split_remove(self) -> None:
        one = chunks.extract_chunks(self.stack, [1])
        self.assertFalse(one.is_4d)
        np.testing.assert_array_equal(one.data, hyper()[1])
        two = chunks.extract_chunks(self.stack, [0, 2])
        np.testing.assert_array_equal(two.t_coords, [0, 2])
        self.assertEqual([s.name for s in chunks.split_chunks(self.stack)], ["hs_t000", "hs_t001", "hs_t002"])
        left = chunks.remove_chunks(self.stack, [0])
        np.testing.assert_array_equal(left.data, hyper()[1:])
        self.assertEqual(left.data_array.attrs[chunks.CHUNKS_METADATA_KEY][-1]["removed_chunks"], [0])
        with self.assertRaises(ValueError):
            chunks.remove_chunks(self.stack, [0, 1, 2])

    def test_swap_and_reduce(self) -> None:
        swapped = chunks.swap_z_and_t(self.stack)
        self.assertEqual(swapped.data.shape, (4, 3, 5, 6))
        np.testing.assert_array_equal(swapped.data[3, 1], hyper()[1, 3])
        self.assertEqual(swapped.axis_units("z"), "s")
        np.testing.assert_array_equal(chunks.swap_z_and_t(swapped).data, hyper())
        mean = chunks.reduce_chunks(self.stack, "mean")
        np.testing.assert_allclose(mean.data, hyper().mean(axis=0))
        total = chunks.reduce_chunks(self.stack, "sum", [0, 2])
        np.testing.assert_allclose(total.data, hyper()[[0, 2]].sum(axis=0))
        one_layer = ImageStack(hyper(nz=1)[:, :1])
        self.assertEqual(chunks.swap_z_and_t(ImageStack(hyper()[:, :1])).axes, ("z", "y", "x"))
        del one_layer

    def test_a_sum_of_angles_is_plain_numbers(self) -> None:
        # It kept its degrees: binning 10 and 340 gave -5 (355), the sum over a region 175.
        angles = np.broadcast_to(np.array([5.0, 170.0])[:, None, None], (2, 2, 2, 2))
        region = np.array([[True, True], [False, False]])
        for units, scale, kept in (
            ("deg", 1.0, False), ("rad", np.pi / 180, False), ("°", 1.0, False), ("counts", 1.0, True), ("", 1.0, True),
        ):
            with self.subTest(units=units):
                stack = ImageStack(scale * angles)
                stack.data_array.attrs.update(units=units, quantity="XMLD angle", long_name="XMLD angle")
                total = chunks.reduce_chunks(stack, "sum")
                np.testing.assert_allclose(total.data[:, 0, 0], [10.0 * scale, 340.0 * scale])
                attrs = total.data_array.attrs
                self.assertEqual(attrs["units"], units if kept else "")
                self.assertEqual(attrs.get("quantity"), "XMLD angle" if kept else None)
                self.assertEqual(attrs["long_name"], "XMLD angle" if kept else "sum")
                of_region = chunks.tz_map(stack, region, "sum")
                np.testing.assert_allclose(bin_stack(total, (2, 1, 1), source_name="Fe").data, 175.0 * scale)
                np.testing.assert_allclose(bin_stack(of_region, (1, 1, 2), source_name="Fe").data, 175.0 * scale)
                # The mean is still one of directions, and the dataset as it was.
                self.assertEqual(chunks.reduce_chunks(stack, "mean").data_array.attrs["units"], units)
                self.assertEqual(stack.data_array.attrs["units"], units)

    def test_no_layer_of_4d_data_has_another_stacks_names(self) -> None:
        # The metadata of 4D data is that of the first stack combined: every
        # chunk, and all that was made of one, had its names.
        def pair(letter: str) -> ImageStack:
            stack = ImageStack(np.ones((2, 3, 4)), name=f"stack_{letter}")
            stack.data_array.attrs["StackedImages"] = [f"{letter}1", f"{letter}2"]
            return stack

        def names(stack: ImageStack) -> list[str]:
            return [name for name, _path in layer_images(stack, source_name="s")]

        self.assertEqual(names(pair("a")), ["a1", "a2"])
        four = chunks.combine_stacks([pair("a"), pair("b"), pair("c")], name="four")
        for made in (
            four.chunk(0), four.chunk(1), chunks.extract_chunks(four, [1]), chunks.extract_chunks(four, [2, 0]),
            chunks.remove_chunks(four, [0]), chunks.swap_z_and_t(chunks.remove_chunks(four, [2])),
            chunks.reduce_chunks(four, "mean"), reverse_stack(four.chunk(1), source_name="s"),
            chunks.combine_stacks([chunks.extract_chunks(four, [1]), pair("a")], name="again").chunk(0),
        ):
            self.assertEqual(names(made), ["s[0]", "s[1]"])
            self.assertEqual(layer_labels(made, source_name="s"), ["s[0]", "s[1]"])  # what the history names
        # A chunk of 4D data saved as 3D data, whose history says so.
        one = pair("a")
        one.data_array.attrs["pyathina_image_operations"] = [{"operation": "extract_images", "chunks": [1]}]
        self.assertEqual(names(one), ["s[0]", "s[1]"])

    def test_region_statistics_ignore_nan_chunk_by_chunk(self) -> None:
        values = hyper()
        values[1, :, 0, 0] = np.nan  # one pixel of chunk 1
        values[2] = np.nan  # all of chunk 2
        stack = ImageStack(values)
        mask = np.zeros((5, 6), bool)
        mask[0, :2] = True
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # no 'mean of empty slice'
            profile = chunks.t_profile(stack, mask, layer=1)
            image = chunks.tz_map(stack, mask, statistic="sum")
        np.testing.assert_allclose(profile[:2], [100.5, 1101.0])  # y 0, x 0-1, layer 1
        self.assertTrue(np.isnan(profile[2]))
        np.testing.assert_allclose(image.data[0, :2], np.nansum(values[:2][:, :, mask], axis=2))
        # A sum of nothing is NaN, as the mean (it was 0: a chunk with no
        # value in the region looked like one without signal).
        self.assertTrue(np.isnan(image.data[0, 2]).all())

    def test_the_region_mean_of_angles_is_circular(self) -> None:
        """179° and -179° average to 180°; the plain mean said 0°."""
        values = np.empty((3, 2, 5, 6))
        for t, turned in enumerate((0.0, 90.0, -90.0)):
            values[t, 0], values[t, 1] = turned, turned + 180.0  # layer 1 points the other way
        values[..., ::2] -= 1.0
        values[..., 1::2] += 1.0
        values = (values + 180.0) % 360.0 - 180.0
        values[2, 1, 0, 0] = np.nan
        stack = ImageStack(values, name="angles")
        stack.data_array.attrs["units"] = "deg"
        mask = np.zeros((5, 6), dtype=bool)
        mask[1:4, 1:5] = True  # as many of the ones as of the others

        def off(found, wanted) -> np.ndarray:
            return (np.asarray(found) - wanted + 180.0) % 360.0 - 180.0

        np.testing.assert_allclose(off(chunks.t_profile(stack, mask, 1), [180.0, -90.0, 90.0]), 0.0, atol=1e-9)
        image = chunks.tz_map(stack, mask)
        np.testing.assert_allclose(off(image.data[0], [[0.0, 180.0], [90.0, -90.0], [-90.0, 90.0]]), 0.0, atol=1e-4)
        self.assertEqual(image.data_array.attrs[chunks.CHUNKS_METADATA_KEY][-1]["mean"], "circular")
        # A sum stays a sum.
        np.testing.assert_allclose(chunks.t_profile(stack, mask, 1, "sum"), values[:, 1][:, mask].sum(axis=1))

    def test_t_profile_and_tz_map(self) -> None:
        profile = chunks.t_profile(self.stack, self.mask, layer=2)
        np.testing.assert_allclose(profile, hyper()[:, 2][:, self.mask].mean(axis=1))
        image = chunks.tz_map(self.stack, self.mask)
        self.assertEqual(image.data.shape, (1, 3, 4))
        np.testing.assert_allclose(image.data[0], hyper()[:, :, self.mask].mean(axis=2))
        np.testing.assert_array_equal(image.y_coords, [0, 1, 2])

    def test_a_layer_of_files_loaded_together_names_its_own(self) -> None:
        # Two files of two pages each: "source_files" lists two, as many as
        # the layers left when two go, and both are of the first file.
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / name for name in ("T100K.tif", "T300K.tif")]
            for path in paths:
                tifffile.imwrite(path, np.zeros((2, 5, 6), dtype=np.float32), photometric="minisblack")
            stack = load_stacks_from_files(paths)
        names = [name for name, _path in layer_images(stack, source_name="s")]
        self.assertEqual(names, ["T100K.tif", "T100K.tif", "T300K.tif", "T300K.tif"])
        experiment = Experiment()
        item = experiment.add_stack(stack, name="pages")
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            WaveConsole(PyAthinaSession(experiment), mode="igor").push("DeletePoints/M=2 2, 2, pages")
        names = [name for name, _path in layer_images(experiment.get(item.item_id).stack, source_name="s")]
        self.assertEqual(names, ["T100K.tif", "T100K.tif"])

    def test_combine_stacks(self) -> None:
        a, b = self.stack.chunk(0), self.stack.chunk(2)
        joined = chunks.combine_stacks([a, b], name="joined", t_values=[1.0, 3.0], t_units="s")
        np.testing.assert_array_equal(joined.data, hyper()[[0, 2]])
        with self.assertRaisesRegex(ValueError, "one size"):
            chunks.combine_stacks([a, ImageStack(np.zeros((4, 5, 5)))], name="bad")
        # B in nm took A's µm, and 0.85 keV became 700 eV.
        for axis, unit in (("x", "nm"), ("y", "nm"), ("z", "keV")):
            first = a.with_linear_axis_ranges(axis_units={"z": "eV"})
            other = first.with_linear_axis_ranges(axis_units={axis: unit})
            with self.assertRaisesRegex(ValueError, f"same {axis}-axis units"):
                chunks.combine_stacks([first, other], name="bad")
        numbered = [b.with_linear_axis_ranges(axis_units={"z": unit}) for unit in ("index", "eV")]
        self.assertEqual(chunks.combine_stacks(numbered, name="both").n_chunks, 2)
        self.assertEqual(chunks.parse_chunk_selection("0, 2-3", 4), [0, 2, 3])


class ConsoleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.experiment = Experiment()
        self.session = PyAthinaSession(self.experiment)
        self.console = WaveConsole(self.session, mode="igor")

    def run_lines(self, *lines: str) -> list[str]:
        stream = StringIO()
        with redirect_stdout(stream), redirect_stderr(stream):
            for line in lines:
                self.console.push(line)
        return [line.strip() for line in stream.getvalue().splitlines()]

    def item(self, name):
        return next(item for item in self.experiment.items() if item.name == name)

    def test_igor_four_d_waves(self) -> None:
        out = self.run_lines(
            "Make/N=(6,5,4,3) hs",
            "hs = p + 10*q + 100*r + 1000*s",
            "Print WaveDims(hs), DimSize(hs,3), numpnts(hs), hs[1][2][3][2]",
            'SetScale/P t 10, 2, "s", hs',
            "Print DimOffset(hs,3), DimDelta(hs,3), WaveUnits(hs,3)",
        )
        self.assertEqual(out, ["4  3  360  2321", "10  2  s"])
        np.testing.assert_array_equal(self.item("hs").full_stack.data, hyper())
        out = self.run_lines("hs = t", "Print hs[0][0][0][2], hs(0)(0)(0)(12)")
        self.assertEqual(out, ["14  12"])

    def test_igor_chunk_operations(self) -> None:
        self.run_lines("Make/N=(2,2,2,3) m4 = s")
        out = self.run_lines(
            "ImageTransform/CHIX=2 getChunk m4",
            "Print WaveDims(M_Chunk), M_Chunk[0][0][0]",
            "M_Chunk = -1",
            "ImageTransform/CHIX=0/D=M_Chunk setChunk m4",
            "ImageTransform/CHIX=1/D=M_Chunk insertChunk m4",
            "Print DimSize(m4,3), m4[0][0][0][0], m4[0][0][0][1], m4[0][0][0][2]",
            "MatrixOp/O c1 = chunk(m4, 3)",
            "MatrixOp/O ls = layerStack(m4, 0)",
            "Print c1[0][0][0], DimSize(ls,2)",
            "WaveStats/Q m4",
            "Print V_maxChunkLoc",
        )
        self.assertEqual(out, ["3  2", "4  -1  -1  1", "2  4", "3"])
        out = self.run_lines(
            "Make/O/N=(2,2,2) a=1, b=2",
            "Concatenate/O {a, b}, ab",
            "Print WaveDims(ab), DimSize(ab,3)",
            "InsertPoints/M=3 0, 2, ab",
            "DeletePoints/M=3 0, 3, ab",
            "Print WaveDims(ab)",
            "Make/O/N=(2,2,2,1) one",
            "Print WaveDims(one)",
        )
        self.assertEqual(out, ["4  2", "3", "3"])

    def test_matrixop_beam_and_sumbeams_of_4d_waves(self) -> None:
        self.run_lines("Make/N=(6,5,4,3) hs", "hs = p + 10*q + 100*r + 1000*s")
        out = self.run_lines(
            "MatrixOp/O b0 = beam(hs, 2, 3)",
            "MatrixOp/O b2 = beam(hs, 2, 3, 2)",
            "Print DimSize(b0,0), b0[1], b2[1]",
            "MatrixOp/O sb = sumBeams(hs)",
            "Print WaveDims(sb), DimSize(sb,3), sb[0][0][0][1]",
            "Make/O/N=(6,5,4) h3 = p + 10*q + 100*r",
            "MatrixOp/O b3 = beam(h3, 2, 3)",
            "Print b3[1]",
        )
        # beam: every layer at row 2, column 3; of a 4D wave a layers×chunks
        # matrix, as in Igor (b0[1] is layer 1 of chunk 0), or one chunk's.
        self.assertEqual(out[0], "4  132  2132")
        # sumBeams: the layers of each chunk summed.
        self.assertEqual(out[1], "4  3  " + str(sum(100 * r + 1000 for r in range(4))))
        self.assertEqual(out[2], "132")
        self.assertTrue(any("chunk needs a 4D wave" in line for line in self.run_lines("MatrixOp/O x = beam(h3, 2, 3, 1)")))

    def test_python_four_d_waves(self) -> None:
        self.console.set_mode("python")
        self.experiment.add_stack(hyper_stack())
        self.run_lines("b = Bin(hs, x=2, y=1)", "Make('z4', (2, 3, 4, 4), 1.0)")
        self.assertEqual(self.item("b").full_stack.data.shape, (3, 4, 5, 3))
        self.assertEqual(self.item("z4").full_stack.data.shape, (2, 3, 4, 4))
        self.run_lines("hs = hs * 2")
        np.testing.assert_array_equal(self.item("hs").full_stack.data, hyper() * 2)
        self.run_lines("Undo()")
        np.testing.assert_array_equal(self.item("hs").full_stack.data, hyper())

    def test_read_only_waves_copy_on_change(self) -> None:
        self.console.set_mode("python")
        values = hyper()
        values.flags.writeable = False
        self.experiment.add_stack(ImageStack(values, name="ro"))
        self.run_lines("w = W('ro')", "w[0, 0, 0, 0] = -1", "ro = w")
        stored = self.item("ro").full_stack.data
        self.assertEqual(stored[0, 0, 0, 0], -1)
        self.assertEqual(values[0, 0, 0, 0], 0)


class AppTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.item_id = self.window.add_stack_to_experiment(hyper_stack(name="hs"))
        self.window.display_experiment_item(self.item_id)
        self.window._set_active_window(self.item_id)
        self.item = self.window.experiment.get(self.item_id)

    def tearDown(self) -> None:
        for _key, display in list(self.window._all_stack_display_entries()):
            display.close()
        super().tearDown()

    def test_tools_use_the_current_chunk_or_all_chunks(self) -> None:
        reverse = lambda stack: ImageStack(np.asarray(stack.data)[::-1])  # noqa: E731
        self.window.set_item_chunk(self.item_id, 2)
        np.testing.assert_array_equal(self.window._per_chunk(self.item, reverse).data, hyper()[2][::-1])
        self.item.all_chunks = True
        result = self.window._per_chunk(self.item, reverse)
        np.testing.assert_array_equal(result.data, hyper()[:, ::-1])
        self.item.all_chunks = False
        # A smaller result cannot replace one chunk: every chunk is cut.
        result = self.window._per_chunk(
            self.item, lambda stack: ImageStack(np.asarray(stack.data)[:2]), in_place=True
        )
        np.testing.assert_array_equal(result.data, hyper()[:, :2])

    def test_a_mask_of_one_chunk_does_not_rename_the_others(self) -> None:
        from pyathina.image_operations import threshold_image_stack

        names = {"units": "A", "long_name": "current", "quantity": "I0"}
        self.item.stack.data_array.attrs.update(names)
        for every, name in ((False, "current"), (True, "mask")):
            self.item.all_chunks = every
            made = self.window._per_chunk(
                self.item, lambda stack: threshold_image_stack(stack, method="mean"), in_place=True
            ).data_array.attrs
            self.assertEqual(made["long_name"], name)
            self.assertEqual(made.get("quantity"), None if every else "I0")
            self.item.full_stack.data_array.attrs.update(names)
        # The maps of fits have a quantity and no name: "mask" is not made
        # theirs either.
        for stack in (self.item.stack, self.item.full_stack):
            stack.data_array.attrs.pop("long_name", None)
        self.item.all_chunks = False
        made = self.window._per_chunk(
            self.item, lambda stack: threshold_image_stack(stack, method="mean"), in_place=True
        ).data_array.attrs
        self.assertEqual((made.get("long_name"), made["quantity"], made["units"]), (None, "I0", "A"))

    def test_the_export_of_an_image_offers_all_chunks_and_says_when_it_takes_one(self) -> None:
        one_layer = self.window.add_stack_to_experiment(hyper_stack(name="one", nz=1))
        self.window.display_experiment_item(one_layer)
        seen = {}

        def press_save(dialog):
            seen["offered"] = [dialog.cmb_scope.itemText(row) for row in range(dialog.cmb_scope.count())]
            seen["note"] = dialog.note.text()
            dialog.cmb_format.setCurrentText(name)
            dialog.edit_path.setText(str(path))
            dialog.accept()
            return dialog.result()

        with tempfile.TemporaryDirectory() as directory:
            for item_id, name, images, said in (
                (one_layer, "TIFF", 3, ""), (one_layer, "PDF", 1, "chunk 1 alone"),
                (self.item_id, "TIFF", 12, ""), (self.item_id, "PDF", 4, "chunk 1 alone"),
            ):
                path = Path(directory) / f"{item_id}{'.tiff' if name == 'TIFF' else '.pdf'}"
                self.window._set_active_window(item_id)
                self.window.set_item_chunk(item_id, 1)
                item = self.window.experiment.get(item_id)
                with patch("pyathina.app_export.DatasetImageExportDialog.exec", press_save), patch.object(
                    self.window, "_image_export_item", return_value=item
                ):
                    self.assertTrue(self.window.export_image_dialog())
                layers = "1 image" if item_id == one_layer else "4 images"
                self.assertEqual(seen["offered"][0], f"Entire dataset (3 chunks of {layers})")
                self.assertIn("Only TIFF holds all 3 chunks", seen["note"])
                if name == "TIFF":
                    self.assertEqual(tifffile.imread(path).reshape(-1, 5, 6).shape[0], images)
                else:
                    self.assertEqual(path.read_bytes().count(b"/Type /Page\n"), images)
                message = self.window.statusBar().currentMessage()
                self.assertEqual("alone" in message, bool(said), message)
                self.assertIn(said, message)

    def test_save_layer_takes_the_chunk_shown_or_every_chunk(self) -> None:
        self.window.set_item_chunk(self.item_id, 1)
        self.window.stack_display_windows[self.item_id].set_frame(2)
        for all_chunks, values in ((False, hyper()[1, 2:3]), (True, hyper()[:, 2:3])):
            with self.subTest(all_chunks=all_chunks):
                self.item.all_chunks = all_chunks
                known = {item.item_id for item in self.window.experiment.items()}
                self.window._set_active_window(self.item_id)
                self.window.save_active_layer()
                [saved] = [item for item in self.window.experiment.items() if item.item_id not in known]
                self.assertEqual(saved.kind, "saved layer")
                np.testing.assert_array_equal(saved.full_stack.data, values)
                np.testing.assert_array_equal(saved.stack.z_coords, self.item.stack.z_coords[2:3])
                record = saved.full_stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
                self.assertEqual(record["chunks"], "all" if all_chunks else [1])

    def test_extract_to_folder_takes_the_chunk_shown_or_every_chunk(self) -> None:
        # All chunks on gave the chunk shown only.
        self.window.set_item_chunk(self.item_id, 1)

        def extract() -> list:
            known = {item.item_id for item in self.window.experiment.items()}
            self.window._set_active_window(self.item_id)
            with patch("PyQt6.QtWidgets.QInputDialog.getText", return_value=("2,0", True)):
                self.window.extract_active_images_to_folder()
            return [item for item in self.window.experiment.items() if item.item_id not in known]

        count = self.item.full_stack.n_chunks
        for all_chunks, expected in (
            (False, {"hs_extract_2": (1, 2), "hs_extract_0": (1, 0)}),
            (True, {f"hs_t{chunk:03d}_extract_{layer}": (chunk, layer) for chunk in range(count) for layer in (2, 0)}),
        ):
            with self.subTest(all_chunks=all_chunks):
                self.item.all_chunks = all_chunks
                made = extract()
                self.assertEqual([item.name for item in made], list(expected))
                for item, (chunk, layer) in zip(made, expected.values()):
                    np.testing.assert_array_equal(item.full_stack.data, hyper()[chunk, layer : layer + 1])
                    np.testing.assert_array_equal(item.stack.z_coords, self.item.stack.z_coords[layer : layer + 1])
                    record = item.stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
                    self.assertEqual((record["chunks"], record["source_layers"]), ([chunk], [layer]))
        folders = [folder.name for folder in self.window.experiment.folders()]
        stopped = ChunkRunCancelled("Cancelled after 1 of 3 chunks; hs is unchanged.")
        with (
            patch.object(self.window, "_map_chunks_with_progress", side_effect=stopped),
            patch.object(QMessageBox, "warning") as warning,
        ):
            self.assertEqual(extract(), [])
        self.assertEqual(warning.call_args.args[2], str(stopped))
        self.assertEqual([folder.name for folder in self.window.experiment.folders()], folders)

    def _add(self, values, name, chunk=0, all_chunks=False):
        item = self.window.experiment.get(
            self.window.add_stack_to_experiment(ImageStack(np.asarray(values, dtype=float), name=name))
        )
        if item.is_4d:
            self.window.set_item_chunk(item.item_id, chunk)
            self.window.set_item_all_chunks(item.item_id, all_chunks)
        return item

    def _made(self, command):
        """The dataset a command makes, and the last step of its history."""
        before = {item.item_id for item in self.window.experiment.items()}
        command()
        [made] = [item for item in self.window.experiment.items() if item.item_id not in before]
        return made.full_stack.data, made.full_stack.data_array.attrs["pyathina_image_operations"][-1]

    def _of_two(self, first, second, command, dialog):
        with (
            patch.object(self.window.workspace, "selected_item_ids", return_value=[first.item_id, second.item_id]),
            patch(f"pyathina.app_xmcd.{dialog}") as made,
        ):
            made.return_value.exec.return_value = QDialog.DialogCode.Accepted
            made.return_value.source_ids.return_value = (first.item_id, second.item_id)
            made.return_value.expression.return_value = "w1/w2"
            return self._made(command)

    def _normalised(self, item, reference, command):
        self.window.display_experiment_item(item.item_id)
        self.window._set_active_window(item.item_id)
        with (
            patch.object(self.window, "_selected_single_reference_item", return_value=reference),
            patch("PyQt6.QtWidgets.QInputDialog.getText", return_value=("", True)),
        ):
            return self._made(command)

    def test_robust_pca_records_the_chunk_it_analysed(self) -> None:
        # Opened on chunk 2, saved after stepping to chunk 0: recorded [0].
        self.window.set_item_chunk(self.item_id, 2)
        self.window.open_pca_background()
        rpca = self.window.pca_background_windows[-1]
        self.addCleanup(rpca.close)
        rpca.spin_iterations.setValue(5)
        rpca.update_preview_synchronously()
        self.window.set_item_chunk(self.item_id, 0)
        data, record = self._made(lambda: rpca.save_result("background"))
        self.assertEqual(record["chunks"], [2])
        # Chunk 2's values are 2000 and more, chunk 0's below 1000.
        self.assertGreater(float(np.nanmedian(data)), 1500.0)

    def test_spectral_pca_records_the_chunk_it_analysed(self) -> None:
        from pyathina.analysis import ANALYSIS_METADATA_KEY

        self.window.set_item_chunk(self.item_id, 1)
        self.window.open_spectral_pca()
        pca = self.window.spectral_pca_windows[-1]
        self.addCleanup(pca.close)
        pca.calculate_pca()
        self.assertTrue(self._wait_until(lambda: not pca.is_running))
        pca.save_results()
        self.assertTrue(self._wait_until(lambda: not pca.is_running))
        [eigenvalues] = [item for item in self.window.experiment.items() if item.name == "Eigenvalues"]
        source = eigenvalues.profile.attrs[ANALYSIS_METADATA_KEY]["source"]
        self.assertEqual(source["chunks"], [1])

    def test_od_of_every_chunk_records_each_chunks_i0(self) -> None:
        from pyathina.stxm import STXM_METADATA_KEY

        # Chunk 1 recorded with three times the flux; the corner is empty.
        i0 = np.array([[1000.0, 1100.0, 1200.0, 1300.0], [3000.0, 3300.0, 3600.0, 3900.0]])
        thickness = np.ones((5, 6))
        thickness[:3, :3] = 0.0
        data = i0[:, :, None, None] * np.exp(-thickness)
        item = self._add(data, "flux", chunk=1, all_chunks=True)
        self.window.display_experiment_item(item.item_id)
        self.window._set_active_window(item.item_id)
        display = self.window.stack_display_windows[item.item_id]
        display.viewer.set_rectangle_roi(QRectF(0.0, 0.0, 2.0, 2.0))
        panel = self.window.processing
        panel.cmb_stxm_i0.setCurrentIndex(panel.cmb_stxm_i0.findData("roi"))
        saved = self.window.stxm_optical_density(show_errors=False)
        np.testing.assert_allclose(saved.full_stack.data, np.broadcast_to(thickness, data.shape), atol=1e-6)
        record = saved.full_stack.data_array.attrs[STXM_METADATA_KEY]
        # Only the shown chunk's I₀ was recorded, as if every chunk's.
        np.testing.assert_allclose(record["i0"]["values"], i0)
        self.assertEqual(record["pixels_without_value"], 0)

    def test_a_4d_reference_gives_each_chunk_its_own(self) -> None:
        # Every chunk was divided by the chunk the reference showed.
        signal = hyper().astype(float) + 1.0
        factor = np.arange(2.0, 5.0)[:, None, None, None]  # 2, 3 and 4 in the chunks
        by_stack = self.window.normalize_active_stack_by_stack
        run = self._add(signal, "run", chunk=2, all_chunks=True)
        data, record = self._normalised(run, self._add(signal / factor, "i0", chunk=1), by_stack)
        np.testing.assert_allclose(data, factor * np.ones_like(signal))
        self.assertEqual((record["chunks"], record["reference"]["chunks"]), ("all", "all"))
        # By one layer of its own, each chunk takes its own layer.
        with patch("pyathina.app_image_operations.parse_reference_layers", return_value=0):
            data, _record = self._normalised(run, run, by_stack)
        np.testing.assert_allclose(data, signal / signal[:, :1])
        images = self._add(np.broadcast_to(factor, (3, 1, 5, 6)), "flat", chunk=1)
        data, record = self._normalised(run, images, self.window.normalize_active_stack_by_image)
        np.testing.assert_allclose(data, signal / factor)
        self.assertEqual(record["reference"]["chunks"], "all")
        # Another number of chunks: the chunk shown serves all. One chunk: so too.
        two = self._add(signal[:2] / factor[:2], "two", chunk=1)
        data, record = self._normalised(run, two, by_stack)
        np.testing.assert_allclose(data, signal / (signal[1] / 3.0))
        self.assertEqual((record["chunks"], record["reference"]["chunks"]), ("all", [1]))
        self.window.set_item_all_chunks(run.item_id, False)
        data, record = self._normalised(run, two, by_stack)
        np.testing.assert_allclose(data, signal[2] / (signal[1] / 3.0))
        self.assertEqual((record["chunks"], record["reference"]["chunks"]), ([2], [1]))

    def test_xmcd_and_calculate_chunk_by_chunk(self) -> None:
        # They took the chunks shown only, whatever All chunks said.
        signal = hyper().astype(float) + 1.0
        factor = np.arange(2.0, 5.0)[:, None, None, None] * np.ones_like(signal)
        plus = self._add(signal, "plus", chunk=2, all_chunks=True)
        minus = self._add(signal / factor, "minus", chunk=1)

        def xmcd(first, second):
            return self._of_two(first, second, self.window.calculate_selected_xmcd, "XMCDSourceDialog")

        def ratio(first, second):
            return self._of_two(
                first, second, self.window.calculate_selected_image_expression, "ImageCalculationDialog"
            )

        data, record = xmcd(plus, minus)
        np.testing.assert_allclose(data, (factor - 1) / (factor + 1))
        self.assertEqual([record["sources"][name]["chunks"] for name in ("w1", "w2")], ["all", "all"])
        np.testing.assert_allclose(ratio(plus, minus)[0], factor)
        # All chunks on for w2, or a w1 without chunks, which serves all.
        np.testing.assert_allclose(ratio(minus, plus)[0], 1 / factor)
        one = self._add(signal[0], "one")
        np.testing.assert_allclose(ratio(one, plus)[0], signal[0] / signal)
        data, record = ratio(plus, one)
        np.testing.assert_allclose(data, signal / signal[0])
        self.assertNotIn("chunks", record["sources"]["w2"])
        # All chunks off: the two chunks shown, as the record says.
        self.window.set_item_all_chunks(plus.item_id, False)
        data, record = ratio(plus, minus)
        np.testing.assert_allclose(data, signal[2] / (signal[1] / 3.0))
        self.assertEqual([record["sources"][name]["chunks"] for name in ("w1", "w2")], [[2], [1]])

    def test_saved_and_manual_drift_of_all_chunks(self) -> None:
        # Both moved the layers of the chunk shown only.
        def moved(stack):  # layer 1 one row down, two columns to the right
            result = np.array(stack)
            result[..., 1, 1:, 2:] = stack[..., 1, :-1, :-2]
            return result[..., 1:, 2:]

        source = self._add(np.zeros((4, 5, 6)), "corrections")
        shifts = [(0.0, 0.0), (1.0, 2.0), (0.0, 0.0), (0.0, 0.0)]
        source.stack.data_array.attrs["pyathina_saved_drift_corrections"] = {
            "version": 2, "method": "correlation", "source_shape": [4, 5, 6], "models": ["translation"] * 4,
            "shifts_yx": shifts, "transforms": [translation_transform_from_shift(shift).tolist() for shift in shifts],
        }

        def apply_saved(item, display):
            with patch.object(self.window, "_selected_saved_drift_source", return_value=source):
                self.window.apply_selected_saved_drift()

        def move_by_hand(item, display):
            self.window._apply_manual_drift_shifts(
                item, display, {1: (1.0, 2.0)}, operation="manual_drift", details={}, crosshair_target=(1.0, 1.0)
            )

        values = hyper().astype(float)
        for command in (apply_saved, move_by_hand):
            for whole in (False, True):
                for every in (True, False):
                    with self.subTest(command=command.__name__, whole=whole, every=every):
                        self.window.processing.chk_whole_pixels.setChecked(whole)
                        item = self._add(values, "run", chunk=2, all_chunks=every)
                        self.window.display_experiment_item(item.item_id)
                        self.window._set_active_window(item.item_id)
                        display = self.window.stack_display_windows[item.item_id]
                        stopped = ChunkRunCancelled("Cancelled after 1 of 3 chunks; run is unchanged.")
                        if every:
                            with patch.object(self.window, "_map_chunks_with_progress", side_effect=stopped):
                                command(item, display)
                            np.testing.assert_array_equal(item.full_stack.data, values)
                            self.assertIsNone(self.window.experiment.backup_for(item.item_id))
                            self.assertIn("run is unchanged", self.window.statusBar().currentMessage())
                        command(item, display)
                        for chunk in range(3):
                            expected = moved(values[chunk]) if every or chunk == 2 else values[chunk][..., 1:, 2:]
                            np.testing.assert_allclose(item.full_stack.data[chunk][..., 1:, 2:], expected)
                        record = item.full_stack.data_array.attrs["pyathina_image_operations"][-1]
                        self.assertEqual(record["chunks"], "all" if every else [2])
                        self.assertIsNotNone(self.window.experiment.backup_for(item.item_id))

    def test_chunk_switch_updates_windows(self) -> None:
        display = self.window.stack_display_windows[self.item_id]
        display.set_frame(3)
        self.window.set_item_chunk(self.item_id, 1)
        self.assertEqual(self.item.current_chunk, 1)
        np.testing.assert_array_equal(display.stack.data, hyper()[1])
        self.assertEqual(display.current_index, 3)

    def test_drawings_stay_with_the_4d_dataset(self) -> None:
        from pyathina.drawing import DRAWING_METADATA_KEY

        display = self.window.stack_display_windows[self.item_id]
        record = {"id": "t", "kind": "text", "points": [[1, 1]], "text": "a"}
        self.window._save_drawing_state(self.item_id, [record])
        stored = self.item.full_stack.data_array.attrs[DRAWING_METADATA_KEY]
        self.assertEqual([value["id"] for value in stored], ["t"])
        # Another chunk is another view of the same dataset: the drawing
        # stays, and it is saved with the dataset.
        self.window.set_item_chunk(self.item_id, 1)
        layer = display.viewer.drawing_layer
        self.assertEqual([item.object_id for item in layer.items()], ["t"])
        self.assertIs(
            self.item.stack.data_array.attrs, self.item.full_stack.data_array.attrs
        )

    def test_remove_images_from_every_chunk(self) -> None:
        with (
            patch.object(QInputDialog, "getText", return_value=("1,2", True)),
            patch("PyQt6.QtWidgets.QMessageBox.warning", side_effect=AssertionError),
        ):
            self.window.remove_active_images()
        full = self.item.full_stack
        np.testing.assert_array_equal(full.data, hyper()[:, [0, 3]])
        record = full.data_array.attrs["pyathina_image_operations"][-1]
        self.assertEqual(record["chunks"], "all")

    def _run_alignment(self):
        worker = MagicMock()
        thread = MagicMock()
        return (
            patch("pyathina.app_alignment.AlignmentWorker", return_value=worker),
            patch("pyathina.app_alignment.create_alignment_thread", return_value=thread),
        )

    def test_drift_correction_returns_to_its_chunk(self) -> None:
        self.window.set_item_chunk(self.item_id, 1)
        first, second = self._run_alignment()
        with first, second:
            self.window.run_alignment()
        self.window.set_item_chunk(self.item_id, 2)  # moving on meanwhile
        aligned = hyper()[1] + 0.5
        self.window._on_alignment_finished(
            aligned, np.zeros((4, 2)), np.repeat(np.eye(3)[None], 4, axis=0), ["translation"] * 4
        )
        full = self.item.full_stack
        np.testing.assert_array_equal(full.data[1], aligned)
        np.testing.assert_array_equal(full.data[2], hyper()[2])
        record = full.data_array.attrs["pyathina_image_operations"][-1]
        self.assertEqual(record["chunks"], [1])

    def test_fft_of_the_chunk_shown_or_every_chunk(self) -> None:
        self.window.fft_active_stack()
        shown = next(item for item in self.window.experiment.items() if item.name == "hs_fft")
        self.assertFalse(shown.is_4d)  # the chunk shown
        np.testing.assert_allclose(
            shown.full_stack.data[1],
            np.abs(np.fft.fftshift(np.fft.fft2(hyper()[0, 1].astype(np.float64)))),
            rtol=1e-5,
        )
        self.window.set_item_all_chunks(self.item_id, True)
        self.window._set_active_window(self.item_id)  # the FFT window was in front
        self.window.fft_active_stack()
        every = next(
            item
            for item in self.window.experiment.items()
            if item.name.startswith("hs_fft") and item.is_4d
        )
        self.assertEqual(every.full_stack.data.shape, hyper().shape)
        np.testing.assert_array_equal(every.full_stack.t_coords, [0, 1, 2])
        np.testing.assert_allclose(
            every.full_stack.data[2, 3],
            np.abs(np.fft.fftshift(np.fft.fft2(hyper()[2, 3].astype(np.float64)))),
            rtol=1e-5,
        )

    def test_centre_histogram_of_every_chunk_keeps_chunk_order(self) -> None:
        from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY

        self.window.set_item_chunk(self.item_id, 2)  # runs first
        self.window.set_item_all_chunks(self.item_id, True)
        self.window._set_active_window(self.item_id)
        self.window.centre_active_histogram()
        item = self.window.experiment.get(self.item_id)
        record = item.full_stack.data_array.attrs[IMAGE_OPERATIONS_METADATA_KEY][-1]
        shifts = np.asarray(record["shifts"])
        self.assertEqual(shifts.shape, (3, 4))  # chunk, layer
        offsets = 1000.0 * np.arange(3)[:, None] + 100.0 * np.arange(4)[None, :]
        # Each layer's values run from its offset to offset + 45.
        self.assertTrue(np.all(shifts >= offsets) and np.all(shifts <= offsets + 45))
        np.testing.assert_allclose(
            item.full_stack.data,
            hyper() - shifts[:, :, None, None],
            rtol=1e-5,
            atol=1e-3,
        )

    def test_drift_memory_check_counts_the_whole_4d_result(self) -> None:
        from pyathina.preferences import Preferences

        window = self.window
        plain_id = window.add_stack_to_experiment(ImageStack(np.zeros((4, 5, 6), np.float32), name="plain"))
        plain = window.experiment.get(plain_id)  # one chunk's size, 3D
        current = window._experiment_image_storage_bytes()
        chunk = int(self.item.stack.data.nbytes)
        frame = int(self.item.stack.data[0].nbytes)
        percent = Preferences.load(window.settings).memory_percent
        # Room for one chunk's result and the workers, not for all chunks.
        budget = current + chunk + 3 * frame + 16
        total = int(budget * 100 / percent) + 1
        with patch.object(type(window), "_total_physical_memory_bytes", staticmethod(lambda: total)):
            window._bounded_alignment_workers(plain, 4)  # fits
            with self.assertRaises(MemoryError):
                window._bounded_alignment_workers(self.item, 4)

    def test_drift_correction_of_all_chunks(self) -> None:
        self.window.set_item_all_chunks(self.item_id, True)
        first, second = self._run_alignment()
        with first as worker_class, second:
            self.window.run_alignment()
            for step in range(3):
                data = worker_class.call_args.kwargs["stack"]
                self.window._on_alignment_finished(
                    np.asarray(data) + 0.25,
                    np.full((4, 2), float(step)),
                    np.repeat(np.eye(3)[None], 4, axis=0),
                    ["translation"] * 4,
                )
                # The worker's second notice: the next chunk begins with it.
                self.assertEqual(worker_class.call_count, step + 1)
                self.window._cleanup_alignment_thread()
                self.app.processEvents()
        self.assertEqual(worker_class.call_count, 3)
        full = self.item.full_stack
        np.testing.assert_allclose(full.data, hyper() + 0.25)
        self.assertEqual(full.data_array.attrs["alignment_shifts"].shape, (3, 4, 2))
        self.assertEqual(full.data_array.attrs["pyathina_image_operations"][-1]["unaligned_layers"], [])
        self.assertFalse(self.window._alignment_running)

    def test_drift_correction_of_all_chunks_names_chunk_and_layers(self) -> None:
        # It gave the number of the chunk as that of the layer.
        self.window.set_item_chunk(self.item_id, 2)  # corrected first
        self.window.set_item_all_chunks(self.item_id, True)
        blank = "translation [identity fallback]"
        first, second = self._run_alignment()
        with first as worker_class, second:
            self.window.run_alignment()
            for models in (["translation"] * 3 + [blank], ["translation"] * 4, ["translation", blank, blank, "translation"]):
                self.window._on_alignment_finished(
                    np.asarray(worker_class.call_args.kwargs["stack"]), np.zeros((4, 2)),
                    np.repeat(np.eye(3)[None], 4, axis=0), models,
                )
                self.window._cleanup_alignment_thread()
                self.app.processEvents()
        record = self.item.full_stack.data_array.attrs["pyathina_image_operations"][-1]
        self.assertEqual(record["unaligned_layers"], [[], [1, 2], [3]])
        self.assertIn(
            "3 layer(s) could not be aligned and were left unshifted: chunk 1: 1, 2; chunk 2: 3.",
            self.window.statusBar().currentMessage(),
        )


class AppUITests(MainWindowTestCase):
    """The image window's chunk row and the 4D data processing panel."""

    def setUp(self) -> None:
        super().setUp()
        self.item_id = self.window.add_stack_to_experiment(hyper_stack(name="hs"))
        self.window.display_experiment_item(self.item_id)
        self.window._set_active_window(self.item_id)
        self.item = self.window.experiment.get(self.item_id)
        self.display = self.window.stack_display_windows[self.item_id]
        self.warnings = patch("PyQt6.QtWidgets.QMessageBox.warning", side_effect=AssertionError)
        self.warnings.start()

    def tearDown(self) -> None:
        self.warnings.stop()
        for popup in (self.window.t_profile_window, self.window.z_profile_window):
            if popup is not None:
                popup.close()
        for _key, display in list(self.window._all_stack_display_entries()):
            display.close()
        super().tearDown()

    def items_named(self, name):
        return [item for item in self.window.experiment.items() if item.name == name]

    def test_chunk_row_shows_and_moves_the_chunk(self) -> None:
        display = self.display
        self.assertFalse(display.chunk_controls.isHidden())
        self.assertFalse(display.lbl_layer_caption.isHidden())
        self.assertEqual(display.spin_chunk.suffix(), "/2")
        self.assertEqual(display.lbl_chunk_info.text(), "0 s")
        display.set_frame(2)
        display.chunk_slider.setValue(2)
        self.assertEqual(self.item.current_chunk, 2)
        np.testing.assert_array_equal(display.stack.data, hyper()[2])
        self.assertEqual(display.current_index, 2)
        self.assertEqual(display.lbl_chunk_info.text(), "2 s")
        display.step_chunk(-1)
        self.assertEqual(self.item.current_chunk, 1)
        self.assertEqual(display.spin_chunk.value(), 1)
        plain_id = self.window.add_stack_to_experiment(ImageStack(np.zeros((2, 3, 4)), name="plain"))
        self.window.display_experiment_item(plain_id)
        plain = self.window.stack_display_windows[plain_id]
        self.assertTrue(plain.chunk_controls.isHidden())
        self.assertTrue(plain.lbl_layer_caption.isHidden())

    def test_chunk_arrow_keys_only_for_4d_windows(self) -> None:
        self.assertTrue(all(shortcut.isEnabled() for shortcut in self.display._chunk_shortcuts))
        plain_id = self.window.add_stack_to_experiment(ImageStack(np.zeros((2, 3, 4)), name="plain"))
        self.window.display_experiment_item(plain_id)
        plain = self.window.stack_display_windows[plain_id]
        self.assertFalse(any(shortcut.isEnabled() for shortcut in plain._chunk_shortcuts))

    def test_all_chunks_switch(self) -> None:
        self.display.btn_all_chunks.click()
        self.assertTrue(self.item.all_chunks)
        self.window.set_item_all_chunks(self.item_id, False)
        self.assertFalse(self.display.btn_all_chunks.isChecked())

    def test_four_d_panel_is_its_own_window(self) -> None:
        window = self.window
        processing = window.processing
        texts = [action.text() for action in window.panels_menu.actions()]
        self.assertEqual(texts[texts.index("1D Data Processing") + 1], "4D Data Processing")
        self.assertNotIn("4D data processing", processing.tab_pages)
        self.assertNotIn("four_d", processing.tab_pages)
        page = processing.four_d_page
        processing_page, _title = processing.tab_pages["image_processing"]
        for button in (*processing.chunk_buttons, processing.btn_combine_chunks):
            self.assertTrue(page.isAncestorOf(button), button.text())
            self.assertFalse(processing_page.isAncestorOf(button), button.text())
        panel = window.four_d_processing_window
        self.assertFalse(panel.isVisible())
        window.action_show_4d_processing.trigger()
        self.assertTrue(panel.isVisible())
        self.assertIs(panel.centralWidget(), page)
        self.assertEqual(panel.windowTitle(), "athina 4D data processing Panel")
        self.assertEqual(processing.lbl_four_d_target.text(), "Target: hs, chunk 0/2 (time = 0 s)")
        window.set_item_chunk(self.item_id, 2)
        self.assertEqual(processing.lbl_four_d_target.text(), "Target: hs, chunk 2/2 (time = 2 s)")
        self.assertTrue(window._current_workspace_layout_state()["four_d_processing_visible"])
        self.assertIn("four_d_processing", dict(window._space_window_entries()))
        panel.close()  # hides; the panel stays for the next time
        self.assertFalse(panel.isVisible())
        self.assertFalse(window._current_workspace_layout_state()["four_d_processing_visible"])
        window.action_show_4d_processing.trigger()
        self.assertTrue(panel.isVisible())
        emitted = MagicMock()
        processing.extract_chunks_requested.connect(emitted)
        with patch.object(QInputDialog, "getText", return_value=("", False)) as ask:
            processing.btn_extract_chunks.click()
        emitted.assert_called_once()
        ask.assert_called_once()  # the app's Extract chunk asked, then was cancelled
        plain_id = window.add_stack_to_experiment(ImageStack(np.zeros((2, 3, 4)), name="plain"))
        window.display_experiment_item(plain_id)
        window._set_active_window(plain_id)
        self.assertEqual(processing.lbl_four_d_target.text(), "Target: plain (not 4D data)")

    def test_chunk_buttons_follow_the_active_dataset(self) -> None:
        panel = self.window.processing
        self.assertTrue(all(button.isEnabled() for button in panel.chunk_buttons))
        plain_id = self.window.add_stack_to_experiment(ImageStack(np.zeros((2, 3, 4)), name="plain"))
        self.window.display_experiment_item(plain_id)
        self.window._set_active_window(plain_id)
        self.assertFalse(any(button.isEnabled() for button in panel.chunk_buttons))
        self.assertTrue(panel.btn_combine_chunks.isEnabled())

    def test_extract_split_and_reduce(self) -> None:
        with patch.object(QInputDialog, "getText", return_value=("0, 2", True)):
            self.window.extract_active_chunks()
        (extracted,) = self.items_named("hs_chunks")
        np.testing.assert_array_equal(extracted.full_stack.data, hyper()[[0, 2]])
        self.window.split_active_chunks_to_folder()
        folder = next(f for f in self.window.experiment.folders() if f.name == "hs_chunks")
        self.assertEqual(
            [item.name for item in self.window.experiment.items(folder.folder_id)],
            ["hs_t000", "hs_t001", "hs_t002"],
        )
        self.window.reduce_active_chunks("mean")
        (mean,) = self.items_named("hs_tavg")
        np.testing.assert_allclose(mean.full_stack.data, hyper().mean(axis=0))
        self.window.reduce_active_chunks("sum")
        np.testing.assert_allclose(self.items_named("hs_tsum")[0].full_stack.data, hyper().sum(axis=0))

    def test_split_without_the_memory_leaves_no_folder(self) -> None:
        real, calls = chunks.extract_chunks, []

        def second(*args, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                raise MemoryError("Unable to allocate 1 GiB")
            return real(*args, **kwargs)

        with patch("pyathina.chunks.extract_chunks", second), self.assertRaises(MemoryError):
            self.window.split_active_chunks_to_folder()
        names = lambda: [folder.name for folder in self.window.experiment.folders()]
        self.assertNotIn("hs_chunks", names())
        self.window.split_active_chunks_to_folder()
        self.assertEqual([name for name in names() if name.startswith("hs_chunks")], ["hs_chunks"])

    def test_remove_and_swap_in_place_with_backup(self) -> None:
        self.window.set_item_chunk(self.item_id, 2)
        with patch.object(QInputDialog, "getText", return_value=("0", True)):
            self.window.remove_active_chunks()
        np.testing.assert_array_equal(self.item.full_stack.data, hyper()[1:])
        self.assertEqual(self.item.current_chunk, 1)  # still the same chunk
        np.testing.assert_array_equal(self.display.stack.data, hyper()[2])
        self.assertIsNotNone(self.window.experiment.backup_for(self.item_id))
        self.display.set_frame(3)
        self.window.swap_active_layers_and_chunks()
        np.testing.assert_array_equal(self.item.full_stack.data, np.swapaxes(hyper()[1:], 0, 1))
        # The same image is still shown: chunk 1 layer 3 → chunk 3 layer 1.
        np.testing.assert_array_equal(self.display.stack.data[self.display.current_index], hyper()[2, 3])

    def test_swap_takes_the_marks_of_one_layer_off(self) -> None:
        # A mark on layer 2 (of every chunk) showed on layer 2 after it, which
        # was chunk 2; one on layer 3 of three chunks stayed on no layer.
        second = self.window.display_experiment_item(self.item_id)
        ends = [[1.0, 1.0], [4.0, 1.0]]
        for display in (self.display, second):
            for layer in (2, 3):
                display.viewer.drawing_layer.add_record({"kind": "distance", "points": ends, "layer": layer})
            display.viewer.drawing_layer.add_record({"kind": "text", "points": [[2.0, 2.0]], "text": "all"})
        self.window.swap_active_layers_and_chunks()
        self.assertEqual(self.item.full_stack.data.shape[:2], (4, 3))
        for display in (self.display, second):
            self.assertEqual([record["kind"] for record in display.drawing_records()], ["text"])
        self.assertIn("without the marks on one layer", self.window.statusBar().currentMessage())
        with patch("PyQt6.QtWidgets.QMessageBox.question", return_value=QMessageBox.StandardButton.Yes):
            self.window.restore_experiment_backup(self.item_id)
        for display in (self.display, second):
            layers = [record.get("layer") for record in display.drawing_records()]
            self.assertCountEqual(layers, [2, 3, None])

    def test_t_profile_and_tz_map_of_the_region(self) -> None:
        self.display.viewer.set_roi(1.0, 1.0, 2.0, 2.0)
        self.display.show_roi(True)
        self.display.set_frame(2)
        self.window.plot_t_profile(bring_to_front=False)
        window = self.window.t_profile_window
        mask = self.display.viewer.selection_mask()
        np.testing.assert_allclose(window._y, chunks.t_profile(self.item.full_stack, mask, 2))
        np.testing.assert_array_equal(window._x, [0, 1, 2])
        window.layer_change_requested.emit(2)  # dragging the marker
        self.assertEqual(self.item.current_chunk, 2)
        self.window.save_t_profile()
        (saved,) = self.items_named("hs_tprof")
        self.assertEqual(saved.profile.dims, ("t",))
        # What Process makes of it, live or saved, keeps its axis (it was a
        # z or a line profile, without the unit).
        for target in (window, self.window.display_saved_profile(saved)):
            result = self.window._save_1d_profile_operation(
                target, "z", window._x, 2.0 * window._y, "twice", {}, display=False
            )
            self.assertEqual((result.kind, result.profile.dims), ("t profile", ("t",)))
            self.assertEqual(
                dict(result.profile.coords["t"].attrs), {"long_name": "time", "units": "s"}
            )
            self.assertTrue(result.name.endswith("_twice_tprof"), result.name)
        self.window.make_active_tz_map()
        (image,) = self.items_named("hs_tz")
        self.assertEqual(image.full_stack.data.shape, (1, 3, 4))

    def test_the_t_profile_comes_back_after_open(self) -> None:
        # The z profile did, the t profile was gone without a word.
        self.display.viewer.set_roi(1.0, 1.0, 2.0, 2.0)
        self.display.show_roi(True)
        self.window.set_item_chunk(self.item_id, 1)
        self.display.set_frame(2)
        statistic = self.window.processing.cmb_zprofile_stat
        statistic.setCurrentIndex(statistic.findData("sum"))
        self.window.plot_z_profile()
        self.window.plot_t_profile()
        was = {name: getattr(self.window, name)._y.copy() for name in ("z_profile_window", "t_profile_window")}
        title = self.window.t_profile_window._title
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "t.h5"
            self.assertTrue(self.window.save_experiment_file(path))
            self.assertTrue(self.window.open_experiment_file(path, confirm_unsaved=False))
            self.app.processEvents()
            for name, values in was.items():
                window = getattr(self.window, name)
                self.assertTrue(window.isVisible(), name)
                np.testing.assert_allclose(window._y, values)
            window = self.window.t_profile_window
            self.assertEqual((window._title, window.current_index_line.value()), (title, 1.0))
            np.testing.assert_array_equal(window._x, [0, 1, 2])
            # It follows its image again.
            display = self.window.stack_display_windows[self.item_id]
            mask = display.viewer.selection_mask()
            display.set_frame(3)
            expected = chunks.t_profile(self.window.experiment.get(self.item_id).full_stack, mask, 3, "sum")
            self.window.plot_t_profile(show_errors=False, source_display=display)
            np.testing.assert_allclose(window._y, expected)

    def test_profiles_follow_the_chunk_of_their_own_dataset(self) -> None:
        # The chunk of the dataset in front moved the t-profile's mark and
        # took the plane profile; behind it, theirs left them as they were.
        other_id = self.window.add_stack_to_experiment(hyper_stack(name="other"))
        self.window.display_experiment_item(other_id)
        other = self.window.stack_display_windows[other_id]
        for display in (self.display, other):
            display.viewer._set_line_roi_points(QPointF(0.0, 2.0), QPointF(5.0, 2.0))
            display.viewer.set_line_profile_defined(True)
        self.display.viewer.set_rectangle_roi(QRectF(0.5, 0.5, 2.0, 2.0))
        self.window.plot_z_profile(source_display=self.display)
        self.window.plot_line_slice(source_display=self.display)
        self.window.plot_t_profile(source_display=self.display)
        self.window._set_active_window(other_id, other)

        def shown(chunk) -> None:
            layers = chunk * 1000 + 100 * np.arange(4.0)
            np.testing.assert_allclose(self.window.z_profile_window._y, layers + 16.5)
            plane = self.window.line_slice_window._slice_image
            np.testing.assert_allclose(plane[:, 0], layers + 20.0)  # row 2, column 0
            self.assertEqual(self.window.t_profile_window._stack_name, "hs")
            self.assertEqual(self.window.t_profile_window.current_index_line.value(), chunk)

        shown(0)
        self.window.set_item_chunk(other_id, 2)
        shown(0)
        self.window.set_item_chunk(self.item_id, 1)
        shown(1)

    def test_profiles_record_their_chunk(self) -> None:
        # hs_zprof and hs_zprof_0 of two chunks could not be told apart.
        self.window.set_item_chunk(self.item_id, 2)
        self.display.viewer._set_line_roi_points(QPointF(0.0, 2.0), QPointF(5.0, 2.0))
        self.display.viewer.set_line_profile_defined(True)
        self.display.show_roi(True)
        self.window.plot_z_profile()
        self.window.plot_line_profile(source_display=self.display)
        self.window.plot_line_slice(source_display=self.display)
        plane = self.window.line_slice_window
        plane._set_line_roi_points(QPointF(1.0, 0.0), QPointF(4.0, 3.0))
        plane.set_line_profile_defined(True)
        records = [
            window._analysis_metadata["parameters"]
            for window in (self.window.z_profile_window, self.window.line_profile_window, plane)
        ]
        self.window.plot_line_profile(source_display=plane)
        records.append(self.window.line_profile_window._analysis_metadata["parameters"])
        for record in records:
            self.assertEqual((record["chunk"], record["chunk_value"]), (2, 2.0))

    def test_profiles_follow_a_dataset_shown_in_two_windows(self) -> None:
        # With the second window in front, the t profile met its old image
        # when the first had the new one, of another size: an error nobody
        # caught. And the z profile's cursor went to the other window's layer
        # (2026-12-13).
        second = self.window.display_experiment_item(self.item_id)
        self.window._set_active_window(self.item_id, second)
        second.viewer.set_rectangle_roi(QRectF(0.5, 0.5, 2.0, 2.0))
        second.set_frame(2)
        self.window.plot_t_profile()
        self.window.plot_z_profile()
        self.app.processEvents()
        self.window._set_active_window(self.item_id, second)
        errors = []

        def shown(mean) -> None:
            self.assertEqual(errors, [])
            np.testing.assert_allclose(
                self.window.t_profile_window._y, [mean, 1000 + mean, 2000 + mean]
            )
            self.assertEqual(self.window.z_profile_window._current_frame_index, 2)
            self.assertEqual((self.display.current_index, second.current_index), (0, 2))

        before = 200 + 10 * 1.5 + 1.5  # layer 2, rows and columns 1 and 2
        shown(before)
        with (
            patch("sys.excepthook", lambda *error: errors.append(error)),
            patch("PyQt6.QtWidgets.QMessageBox.question", return_value=QMessageBox.StandardButton.Yes),
        ):
            self.window._overwrite_with_rotation(self.item_id, 90.0, False)
            # Turned about its centre the image has x = 0.5 … 4.5 and
            # y = -0.5 … 4.5: the region holds what was rows 0-2, columns 2-4.
            shown(200 + 10 * 1 + 3)
            self.window.restore_experiment_backup(self.item_id)
            shown(before)

    def test_restore_shows_the_image_shown_before_remove_chunks_or_swap(self) -> None:
        # Values t*1000 + z*100 + …: chunk 2, layer 1 starts at 2100.
        yes = patch("PyQt6.QtWidgets.QMessageBox.question", return_value=QMessageBox.StandardButton.Yes)
        for name, operation in {
            "remove": self.window.remove_active_chunks,
            "swap": self.window.swap_active_layers_and_chunks,
        }.items():
            with self.subTest(name), yes, patch("PyQt6.QtWidgets.QInputDialog.getText", return_value=("0", True)):
                self.window.set_item_chunk(self.item_id, 2)
                self.display.set_frame(1)
                self.assertEqual(self.display.stack.data[1, 0, 0], 2100)
                operation()
                self.assertEqual(self.display.stack.data[self.display.current_index, 0, 0], 2100)
                self.window.restore_experiment_backup(self.item_id)
                self.app.processEvents()
                self.assertEqual((self.item.current_chunk, self.display.current_index), (2, 1))
                self.assertEqual(self.display.stack.data[1, 0, 0], 2100)
                self.assertEqual(self.display.spin_chunk.value(), 2)

    def test_restore_after_values_only_keeps_the_chunk_shown(self) -> None:
        with patch("PyQt6.QtWidgets.QMessageBox.question", return_value=QMessageBox.StandardButton.Yes):
            self.window.centre_active_histogram()
        self.window.set_item_chunk(self.item_id, 1)
        self.display.set_frame(3)
        self.window.restore_experiment_backup(self.item_id)
        self.assertEqual((self.item.current_chunk, self.display.current_index), (1, 3))

    def test_combine_takes_a_small_step(self) -> None:
        # 200 ns in s: typed in full it was 0, one t for all chunks; 2e-7 was shown as 0.000000.
        dialog = CombineChunksDialog(["a", "b"])
        self.addCleanup(dispose, dialog)
        self.assertEqual((dialog.spin_start.text(), dialog.spin_step.text()), ("0.000000", "1.000000"))
        for typed in ("0.0000002", "2e-7", "200000", "-0.05"):
            for spin, key in ((dialog.spin_start, "start"), (dialog.spin_step, "step")):
                with self.subTest(typed=typed, box=key):
                    spin.lineEdit().setText(typed)
                    spin.interpretText()
                    self.assertEqual(dialog.settings()[key], float(typed))
                    self.assertEqual(float(spin.text()), float(typed))

    def test_combine_selected_stacks(self) -> None:
        first = self.window.add_stack_to_experiment(ImageStack(hyper()[0], name="a"))
        second = self.window.add_stack_to_experiment(ImageStack(hyper()[1], name="b"))
        dialog = MagicMock()
        dialog.exec.return_value = 1
        dialog.settings.return_value = {
            "name": "ab", "label": "time", "units": "s", "start": 10.0, "step": 5.0,
        }
        with patch("pyathina.app_chunks.CombineChunksDialog", return_value=dialog):
            self.window.combine_stacks_to_4d([first, second])
        (combined,) = self.items_named("ab")
        np.testing.assert_array_equal(combined.full_stack.data, hyper()[:2])
        np.testing.assert_array_equal(combined.full_stack.t_coords, [10.0, 15.0])
        self.assertEqual(combined.full_stack.axis_label("t"), "time (s)")
        message = self.window.statusBar().currentMessage()
        self.assertEqual(message, "Combined 2 stacks into the 4D dataset ab.")
        # Another energy per layer, same unit: said, not refused.
        moved = ImageStack(hyper()[1], name="c").with_linear_axis_ranges(z_range=(5.0, 8.0))
        third = self.window.add_stack_to_experiment(moved)
        with patch("pyathina.app_chunks.CombineChunksDialog", return_value=dialog):
            self.window.combine_stacks_to_4d([first, third])
        self.assertIn("with the z values of a.", self.window.statusBar().currentMessage())

    def test_a_tool_opened_on_a_chunk_does_not_go_on_with_another(self) -> None:
        # It kept the number alone: with chunk 0 removed, it took the images of
        # the next chunk, and could save them as this one's.
        window = self.window
        for tool, windows, use in (
            ("open_particle_analysis", "particle_analysis_windows", lambda tool: tool.update_analysis()),
            ("open_fft_filter", "fft_filter_windows", lambda tool: tool.apply_filtering()),
            ("open_pca_background", "pca_background_windows", lambda tool: tool.save_result("background")),
        ):
            for change in ("remove", "swap"):
                with self.subTest(tool=tool, change=change):
                    item_id = window.add_stack_to_experiment(hyper_stack(name="four", nt=4, nz=4, ny=9, nx=10))
                    window.display_experiment_item(item_id)
                    window.set_item_chunk(item_id, 1)
                    window._set_active_window(item_id)
                    window._refresh_browser(select_id=item_id)
                    getattr(window, tool)()
                    opened = getattr(window, windows)[-1]
                    shown = opened.stack.data.copy()
                    self.assertEqual(shown[0, 0, 0], 1000)
                    if change == "remove":
                        with patch.object(QInputDialog, "getText", return_value=("0", True)):
                            window.remove_active_chunks()
                    else:
                        window.swap_active_layers_and_chunks()
                    if tool == "open_pca_background":
                        opened._background = opened._corrected = opened.stack.data
                    with patch("PyQt6.QtWidgets.QMessageBox.warning"):
                        use(opened)
                    self.assertIn(" changed since this window was opened on chunk 1", opened.status.text())
                    np.testing.assert_array_equal(opened.stack.data, shown)
                    # Restored, they are the ones it was opened on.
                    window._set_active_window(item_id)
                    window.restore_experiment_backup(item_id)
                    use(opened)
                    self.assertNotIn("changed since", opened.status.text())
                    np.testing.assert_array_equal(opened.stack.data, shown)
                    opened.close()


def _write_ibw(path: Path, data: np.ndarray, *, sf_a, sf_b, units) -> None:
    """A minimal version-5 Igor binary wave (as in test_igor_io)."""
    array = np.asarray(data, dtype=np.float32)
    wave_data = array.tobytes(order="F")
    n_dim = list(array.shape) + [0] * (4 - array.ndim)
    bin_header = struct.pack("<2h15l", 5, 0, 320 + len(wave_data), *([0] * 14))
    header = bytearray(320)
    struct.pack_into("<l", header, 12, int(array.size))
    struct.pack_into("<h", header, 16, 2)  # float32
    struct.pack_into("<h", header, 26, 1)
    header[28:33] = b"wave\0"
    struct.pack_into("<4l", header, 68, *n_dim)
    struct.pack_into("<4d", header, 84, *sf_a)
    struct.pack_into("<4d", header, 116, *sf_b)
    for index, unit in enumerate(units):
        encoded = unit.encode()[:3]
        header[152 + index * 4 : 152 + index * 4 + len(encoded)] = encoded
    path.write_bytes(bin_header + header + wave_data)


if __name__ == "__main__":
    unittest.main()
