from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import os
import tempfile
import unittest

import h5py
import numpy as np

from pyathina.igor_io import load_browsable_experiment
from pyathina.io import (
    choose_h5_dataset,
    import_remarks,
    list_h5_datasets,
    load_all_from_h5,
    load_stack_from_h5,
    load_stacks_from_files,
)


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

    def test_the_unit_of_the_file_where_the_profile_names_none(self) -> None:
        # Positions of 0 to 6 mm were 0 to 6 px, and energies "layer (index)".
        profile = {
            "axes": {axis: {"path": f"/scan/axes/{name}"} for axis, name in (("z", "energy"), ("y", "y"), ("x", "x"))},
            "metadata": [{"path": "/scan/metadata/temperature", "label": "Temperature"}],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "custom.h5"
            _write_custom_hdf5(path)
            with h5py.File(path, "a") as h5:
                h5["/scan/axes/energy"].attrs["units"] = "eV"
                h5["/scan/axes/x"].attrs["unit"] = np.bytes_("mm")
                h5["/scan/metadata/temperature"].attrs["units"] = "K"
            stack = load_stack_from_h5(path, import_profile=profile)
            self.assertEqual(stack.x_coords.tolist(), [10.0, 11.0, 12.0, 13.0])
            # y names no unit: none, and not px.
            self.assertEqual([stack.axis_units(axis) for axis in "zyx"], ["eV", "", "mm"])
            self.assertEqual(stack.axis_label("z"), "energy (eV)")
            self.assertEqual(stack.data_array.attrs["h5_mapped_metadata"]["Temperature"]["units"], "K")
            # The profile's own come first; without a path the axis is numbered.
            profile["axes"] = {"z": {"path": "/scan/axes/energy", "label": "hv", "units": "keV"}}
            stack = load_stack_from_h5(path, import_profile=profile)
            self.assertEqual([stack.axis_label(axis) for axis in "zyx"], ["hv (keV)", "y (px)", "x (px)"])
            # A units attribute without a value names none: it was "Empty(dtype=…)".
            with h5py.File(path, "a") as h5:
                h5["/scan/axes/energy"].attrs["units"] = h5py.Empty("S1")
                h5["/scan/metadata/temperature"].attrs["units"] = h5py.Empty("S1")
            profile["axes"] = {"z": {"path": "/scan/axes/energy"}}
            stack = load_stack_from_h5(path, import_profile=profile)
            self.assertEqual((stack.axis_units("z"), stack.axis_label("z")), ("", "energy"))
            self.assertEqual(stack.data_array.attrs["h5_mapped_metadata"]["Temperature"]["units"], "")

    def test_axes_that_do_not_fit_the_images(self) -> None:
        # Two layers. Numbers that are no energies must not be called eV.
        numbered = ([0.0, 1.0], "layer (index)")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "custom.h5"
            for energies, (z, label), problem in (
                # A scan stopped after two of four energies.
                ([705.0, 706.0, 707.0, 708.0], ([705.0, 706.0], "Energy (eV)"), ""),
                # A column or a row of a table, as MATLAB writes vectors.
                ([[705.0], [706.0]], ([705.0, 706.0], "Energy (eV)"), ""),
                ([[705.0, 706.0]], ([705.0, 706.0], "Energy (eV)"), ""),
                ([705.0], numbered, "/scan/axes/energy does not give 2 values"),
                ([[1.0, 2.0], [3.0, 4.0]], numbered, "/scan/axes/energy does not give 2 values"),
                ([b"low", b"high"], numbered, "/scan/axes/energy does not give 2 values"),
                (None, numbered, "/scan/axes/energy not found"),
            ):
                _write_custom_hdf5(path)
                with h5py.File(path, "a") as h5:
                    del h5["/scan/axes/energy"]
                    if energies is not None:
                        h5["/scan/axes/energy"] = energies
                with self.subTest(energies=energies):
                    stack = load_stack_from_h5(path, import_profile=_profile())
                    self.assertEqual(stack.z_coords.tolist(), z)
                    self.assertEqual(stack.axis_label("z"), label)
                    self.assertEqual(
                        import_remarks([stack]),
                        f"; z axis numbered: {problem}" if problem else "",
                    )
                    self.assertEqual(stack.axis_label("y"), "Y (um)")

    def test_images_that_were_never_written(self) -> None:
        """A scan that was stopped, or still runs, in a file made for all its
        images: HDF5 gave zeros for the others."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scan.h5"
            with h5py.File(path, "w") as h5:
                scan = h5.create_dataset("scan/images", (10, 3, 4), "u2", chunks=(1, 3, 4))
                for layer in (0, 1, 3):
                    scan[layer] = 100 + layer
                h5["scan/energy"] = 700.0 + np.arange(10)
                runs = h5.create_dataset("runs", (4, 3, 5, 6), "f4", chunks=(1, 1, 5, 6))
                runs[0] = 1.0
                runs[1, 0] = 2.0
                h5.create_dataset("reserved", (7, 3, 4), "f4", chunks=(2, 3, 4))
                h5["whole"] = np.zeros((2, 3, 4))  # zeros that were measured
            profile = {"data_path": "/scan/images", "axes": {"z": {"path": "/scan/energy", "units": "eV"}}}
            stack = load_stack_from_h5(path, import_profile=profile)
            np.testing.assert_array_equal(stack.data[:, 0, 0], [100, 101, 0, 103])
            np.testing.assert_array_equal(stack.z_coords, [700, 701, 702, 703])
            self.assertEqual(
                import_remarks([stack]),
                "; scan.h5: 3 of 10 images are in the file (the others were never "
                "written); 1 of the 4 loaded are zeros",
            )
            four = load_stack_from_h5(path, "runs")
            np.testing.assert_array_equal(four.data[..., 0, 0], [[1, 1, 1], [2, 0, 0]])
            self.assertIn("4 of 12 images are in the file", import_remarks([four]))
            self.assertEqual(load_stack_from_h5(path, "reserved").data.shape, (0, 3, 4))
            whole = load_stack_from_h5(path, "whole")
            self.assertEqual((whole.data.shape, import_remarks([whole])), ((2, 3, 4), ""))
            # Browse Experiment leaves out what holds no image.
            browsed = load_browsable_experiment(path)
            self.assertEqual({item.name for item in browsed.items()}, {"images", "runs", "whole"})
            self.assertIn("3 of 10 images", browsed.metadata["import_note"])

    def test_images_in_files_that_are_not_there(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            layout = h5py.VirtualLayout((3, 3, 4), "u2")
            for number in range(3):
                with h5py.File(folder / f"raw_{number}.h5", "w") as raw:
                    raw["image"] = np.full((3, 4), 10 + number, dtype="u2")
                layout[number] = h5py.VirtualSource(f"raw_{number}.h5", "image", (3, 4))
            with h5py.File(folder / "master.h5", "w") as h5:
                h5.create_virtual_dataset("scan", layout)
            with h5py.File(folder / "links.h5", "w") as h5:
                for number in range(3):
                    h5[f"image_{number}"] = h5py.ExternalLink(f"raw_{number}.h5", "/image")
            self.assertEqual(import_remarks(load_all_from_h5(folder / "master.h5")), "")
            self.assertEqual(import_remarks(load_all_from_h5(folder / "links.h5")), "")

            (folder / "raw_1.h5").unlink()
            (stack,) = load_all_from_h5(folder / "master.h5")
            np.testing.assert_array_equal(stack.data[:, 0, 0], [10, 0, 12])
            self.assertEqual(
                import_remarks([stack]),
                "; master.h5: 1 of 3 images are zeros, whole or in part: raw_1.h5 is "
                "not there or cannot be read",
            )
            stacks = load_all_from_h5(folder / "links.h5")
            self.assertEqual([stack.data[0, 0, 0] for stack in stacks], [10, 12])
            self.assertEqual(
                import_remarks(stacks),
                "; links.h5: raw_1.h5, to which it links, is not there or cannot be read",
            )
            with self.assertRaisesRegex(ValueError, "/image_1: raw_1.h5 is not there"):
                load_stack_from_h5(folder / "links.h5", "image_1")

    def test_images_of_which_no_file_is_there(self) -> None:
        # Only zeros came, 35 GB of them in one case, from a file called ".".
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            with h5py.File(folder / "left.h5", "w") as raw:
                raw["images"] = np.ones((3, 4, 5), "u2")
            for name, sources in (("through a link", ["."]), ("half", ["left.h5", "right.h5"]), ("named", ["raw.h5", "raw_2.h5"])):
                layout = h5py.VirtualLayout((3, 4, 10), "u2")
                for number, source in enumerate(sources):
                    layout[:, :, 5 * number:5 * number + 5] = h5py.VirtualSource(source, "images", (3, 4, 5))
                with h5py.File(folder / f"{name}.h5", "w") as h5:
                    h5["images"] = h5py.ExternalLink("raw.h5", "/images")
                    h5.create_virtual_dataset("all", layout)
            for name, said in (("through a link", "^raw.h5 is not there"), ("named", "^raw.h5 and 1 more are not there")):
                with self.assertRaisesRegex(ValueError, said):
                    load_stack_from_h5(folder / f"{name}.h5", "all")
            half = load_stack_from_h5(folder / "half.h5", "all")  # one half of the detector
            self.assertEqual(half.data[0, 0].tolist(), [1] * 5 + [0] * 5)
            self.assertIn("right.h5 is not there", import_remarks([half]))

    def test_images_that_hdf5_finds_in_its_own_ways_load(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory).resolve()
            (folder / "real").mkdir()
            with h5py.File(folder / "real" / "raw.h5", "w") as raw:
                for number in range(3):
                    raw[f"image_{number}"] = np.full((1, 4, 5), 1 + number, "u2")
            with h5py.File(folder / "real" / "master.h5", "w") as h5:
                layout = h5py.VirtualLayout((1, 4, 5), "u2")
                layout[:] = h5py.VirtualSource("raw.h5", "image_2", (1, 4, 5))
                h5.create_virtual_dataset("one", layout)
                # Image n of the stack is "image_n": a pattern in the name of the dataset only.
                endless = h5py.h5s.UNLIMITED
                here, there = h5py.h5s.create_simple((3, 4, 5), (endless, 4, 5)), h5py.h5s.create_simple((1, 4, 5))
                here.select_hyperslab((0, 0, 0), (endless, 1, 1), (1, 1, 1), (1, 4, 5))
                plist = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
                plist.set_virtual(here, b"raw.h5", b"image_%b", there)
                space = h5py.h5s.create_simple((3, 4, 5), (endless, 4, 5))
                h5py.h5d.create(h5.id, b"numbered", h5py.h5t.NATIVE_UINT16, space, plist)
            stack = load_stack_from_h5(folder / "real" / "master.h5", "numbered")
            self.assertEqual((stack.data[:, 0, 0].tolist(), import_remarks([stack])), ([1, 2, 3], ""))
            if os.name == "posix":  # (Windows lets only some users make a link)
                (folder / "elsewhere").mkdir()
                os.symlink(folder / "real" / "master.h5", folder / "elsewhere" / "master.h5")
                stack = load_stack_from_h5(folder / "elsewhere" / "master.h5", "one")
                self.assertEqual((stack.data[0, 0, 0], import_remarks([stack])), (3, ""))

    def test_the_missing_images_of_files_that_take_turns_are_counted(self) -> None:
        # Four files, each of every fourth image: all between the first and
        # the last image of the missing one were called zeros.
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            layout = h5py.VirtualLayout((12, 3, 4), "u2")
            for number in range(4):
                with h5py.File(folder / f"raw_{number}.h5", "w") as raw:
                    raw["images"] = np.full((3, 3, 4), 1 + number, dtype="u2")
                layout[number::4] = h5py.VirtualSource(f"raw_{number}.h5", "images", (3, 3, 4))
            with h5py.File(folder / "master.h5", "w") as h5:
                h5.create_virtual_dataset("scan", layout)
            (folder / "raw_2.h5").unlink()
            stack = load_stack_from_h5(folder / "master.h5")
            self.assertEqual(stack.data[:, 0, 0].tolist(), [1, 2, 0, 4] * 3)
            self.assertIn("3 of 12 images are zeros", import_remarks([stack]))

    def test_images_after_missing_ones_do_not_move_up(self) -> None:
        # Three scans of five images, the second stopped after three.
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / f"run_{number}.h5" for number in (1, 2, 3)]
            for path, written in zip(paths, (5, 3, 5)):
                with h5py.File(path, "w") as h5:
                    images = h5.create_dataset("data", (5, 3, 4), "u2", chunks=(1, 3, 4))
                    images[:written] = 7
                    h5["energy"] = np.arange(700.0, 705.0)
            numbered = {"data_path": "/data", "axes": {}}
            with self.assertRaisesRegex(ValueError, "^run_2.h5: 3 of 5 images .* on its own"):
                load_stacks_from_files(paths, h5_import_profile=numbered)
            last = load_stacks_from_files(paths[:2], h5_import_profile=numbered)
            self.assertEqual(last.data.shape, (8, 3, 4))
            energies = {**numbered, "axes": {"z": {"path": "/energy", "units": "eV"}}}
            joined = load_stacks_from_files(paths, h5_import_profile=energies)
            self.assertEqual(joined.z_coords[7:9].tolist(), [702.0, 700.0])

    def test_files_of_one_stack_without_their_energies(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / f"frame-{number}.h5" for number in (1, 2)]
            for path in paths:
                _write_custom_hdf5(path)
            with h5py.File(paths[1], "a") as h5:
                del h5["/scan/axes/energy"]
            stack = load_stacks_from_files(paths, h5_import_profile=_profile())
        self.assertEqual(stack.z_coords.tolist(), [0.0, 1.0, 2.0, 3.0])
        self.assertEqual(stack.axis_label("z"), "layer (index)")
        self.assertEqual(
            import_remarks([stack]), "; z axis numbered: /scan/axes/energy not found"
        )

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


class HDF5LinkTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "scan_master.h5"
        self.frames = np.arange(2 * 3 * 4, dtype=np.uint16).reshape(2, 3, 4)

    def browsed(self) -> dict:
        experiment = load_browsable_experiment(self.path)
        return {
            experiment.item_path(item.item_id): item.stack for item in experiment.items()
        }

    def test_attached_axes_as_netcdf_files_have_them(self) -> None:
        # Their attributes hold references to the axes' datasets, which can
        # not be copied: nothing was loaded.
        with h5py.File(self.path, "w") as h5:
            h5["energy"] = [705.0, 706.0]
            h5["images"] = self.frames
            h5["energy"].make_scale("energy")
            h5["images"].dims[0].attach_scale(h5["energy"])
        [stack] = load_all_from_h5(self.path)
        np.testing.assert_array_equal(stack.data, self.frames)
        attrs = deepcopy(stack.data_array.attrs)["h5_dataset_attrs"]
        self.assertEqual(attrs["DIMENSION_LIST"][0], ["<HDF5 object reference>"])
        self.assertEqual(list(self.browsed()), ["root/images"])

    def test_images_in_another_file(self) -> None:
        with h5py.File(self.path.with_name("scan_data.h5"), "w") as h5:
            h5["raw/frames"] = self.frames
            h5["raw/dark"] = self.frames[0]
            h5["raw/master"] = h5py.ExternalLink(self.path.name, "/")  # and back
        with h5py.File(self.path, "w") as h5:
            h5["entry/mask"] = np.ones((3, 4), dtype=np.uint8)
            h5["entry/data"] = h5py.ExternalLink("scan_data.h5", "/raw/frames")
            h5["entry/more"] = h5py.ExternalLink("scan_data.h5", "/raw")
            h5["entry/lost"] = h5py.ExternalLink("not_there.h5", "/raw/frames")
            # The same images by another way, as NeXus files have them.
            h5["default"] = h5py.SoftLink("/entry/data")
        # Each once, its own first; the links that lead nowhere are skipped.
        self.assertEqual(
            list_h5_datasets(self.path),
            ["/entry/mask", "/default", "/entry/more/dark"],
        )
        self.assertEqual(choose_h5_dataset(self.path), "/default")  # the stack
        stacks = load_all_from_h5(self.path)
        np.testing.assert_array_equal(stacks[1].data, self.frames)
        np.testing.assert_array_equal(stacks[2].data[0], self.frames[0])
        browsed = self.browsed()  # a tree, which shows every place
        self.assertEqual(
            sorted(browsed),
            [
                "root/default",
                "root/entry/data",
                "root/entry/mask",
                "root/entry/more/dark",
                "root/entry/more/frames",
            ],
        )
        np.testing.assert_array_equal(browsed["root/entry/data"].data, self.frames)

    def test_browsed_groups_whose_names_athina_takes_for_the_same(self) -> None:
        # Nothing of the file could be browsed.
        with h5py.File(self.path, "w") as h5:
            h5["Run/image"] = self.frames[0]
            h5["run/image"] = self.frames[1]
            h5[" /image"] = self.frames[0]
        browsed = self.browsed()
        self.assertEqual(
            sorted(browsed), ["root/Run/image", "root/Untitled/image", "root/run_0/image"]
        )
        np.testing.assert_array_equal(browsed["root/run_0/image"].data[0], self.frames[1])

    def test_a_scan_stopped_before_its_first_image(self) -> None:
        with h5py.File(self.path, "w") as h5:
            h5["entry/data"] = np.zeros((0, 64, 64), dtype=np.uint16)
            h5["entry/dark"] = np.ones((3, 4), dtype=np.uint16)
        self.assertEqual(list(self.browsed()), ["root/entry/dark"])
        # Beside others of a stack it adds no layer, as before; alone, it
        # is no stack.
        other = self.path.with_name("a.h5")
        with h5py.File(other, "w") as h5:
            h5["entry/data"] = np.ones((2, 64, 64), dtype=np.uint16)
        profile = {"data_path": "/entry/data"}
        stack = load_stacks_from_files([self.path, other], h5_import_profile=profile)
        self.assertEqual(stack.data.shape, (2, 64, 64))
        with self.assertRaisesRegex(ValueError, "No image in scan_master.h5"):
            load_stacks_from_files([self.path], h5_import_profile=profile)

    def test_links_within_a_file_give_each_image_once(self) -> None:
        with h5py.File(self.path, "w") as h5:
            h5["entry/detector/frames"] = self.frames
            h5["entry/data/hard"] = h5["entry/detector/frames"]
            h5["a_shortcut"] = h5py.SoftLink("/entry/detector/frames")
            h5["entry/up"] = h5py.SoftLink("/")
        self.assertEqual(list_h5_datasets(self.path), ["/entry/data/hard"])
        self.assertEqual(
            list(self.browsed()),
            ["root/a_shortcut", "root/entry/data/hard", "root/entry/detector/frames"],
        )


if __name__ == "__main__":
    unittest.main()
