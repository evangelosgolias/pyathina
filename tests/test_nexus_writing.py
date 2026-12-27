"""The NeXus part of an experiment file, ``/entry``: it keeps the rules of
the NeXus manual (tests/nexus_rules.py), shows other programs the data athina
has, and is never needed by athina itself."""

from __future__ import annotations

import errno
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import xarray as xr

from pyathina import __version__, nexus_writing, project_io
from pyathina.analysis import ANALYSIS_METADATA_KEY, PROFILE_OPERATION_METADATA_KEY
from pyathina.example_experiment import fill
from pyathina.experiment import DRAWING_METADATA_KEY, USER_NOTE_METADATA_KEY, Experiment
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY, LIST_OF_OPERATIONS_METADATA_KEY
from pyathina.models import ImageStack
from pyathina.project_io import load_experiment_hdf5, save_experiment_hdf5
from pyathina.scans import holds_image
from pyathina.scripting import PyAthinaSession
from tests.nexus_rules import NAME, broken_rules, children, default_data, text_of

PNG = b"\x89PNG\r\n\x1a\n made-up picture \x00\x01"


def stack(shape=(3, 4, 5), *, z=None, unit="eV", dtype=np.float32, **attrs) -> ImageStack:
    axes = ("t", "z", "y", "x")[-len(shape):]
    coords = {axis: xr.DataArray(np.arange(size) * 0.5, dims=axis, attrs={"long_name": axis, "units": "µm"})
              for axis, size in zip(axes, shape)}
    coords["z"] = xr.DataArray(
        np.arange(shape[-3]) + 700.0 if z is None else z, dims="z", attrs={"long_name": "Photon energy", "units": unit}
    )
    values = np.random.default_rng(0).normal(size=shape).astype(dtype)
    return ImageStack.from_xarray(xr.DataArray(values, dims=axes, coords=coords, attrs=attrs), name="image")


def curve(dim="energy", values=(1.0, 3.0, 2.0), **attrs) -> xr.DataArray:
    axis = xr.DataArray(np.arange(len(values))[::-1] + 50.0, dims=dim, attrs={"long_name": "Binding energy", "units": "eV"})
    return xr.DataArray(np.array(values), dims=(dim,), coords={dim: axis}, attrs=attrs)


class NexusCase(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "Fe on Co.h5"
        self.experiment = Experiment()
        self.shown: h5py.File | None = None

    def saved(self, experiment: Experiment | None = None) -> h5py.File:
        """The file of the experiment, open until it is saved again; it keeps the rules of NeXus."""
        if self.shown is not None:
            self.shown.close()  # Windows replaces no file that is open
        save_experiment_hdf5(experiment or self.experiment, self.path)
        self.shown = h5 = h5py.File(self.path, "r")
        self.addCleanup(h5.close)
        self.assertEqual(broken_rules(h5), [])
        return h5

    def assert_shows(self, group: h5py.Group, array: xr.DataArray) -> None:
        """A NXdata has the values and axes of the dataset in athina."""
        np.testing.assert_array_equal(group[group.attrs["signal"]][()], array.values)
        for axis, dim in zip(group.attrs["axes"], array.dims, strict=True):
            np.testing.assert_array_equal(group[axis][()], array.coords[dim].values)


class WhatOtherProgramsSeeTests(NexusCase):
    def test_the_example_experiment(self) -> None:
        fill(self.experiment)
        h5 = self.saved()
        entry = h5["entry"]
        self.assertEqual(text_of(entry["title"][()]), "Fe on Co")
        self.assertEqual(entry["program_name"].attrs["version"], __version__)
        self.assertNotIn("definition", entry)  # athina does not know what one asks for
        self.assertNotIn("start_time", entry)  # nor when made-up data were measured
        self.assertEqual(default_data(h5).name, "/entry/1_XMCD_image/CL_raw")
        opened = load_experiment_hdf5(self.path)
        groups = [folder for folder in children(entry, "NXcollection").values() if folder.name != "/entry/notebooks"]
        shown = {text_of(group["title"][()]): group for folder in groups for group in children(folder, "NXdata").values()}
        self.assertEqual(set(shown), {item.name for item in opened.items()})
        for item in opened.items():
            array = item.profile if item.profile is not None else item.full_stack.data_array
            self.assert_shows(shown[item.name], array)
        energy = entry["2_Sum_rules/Fe_plus/z"]
        self.assertEqual((energy.attrs["units"], energy.attrs["long_name"]), ("eV", "Photon energy (eV)"))
        self.assertEqual(entry["4_XPS/Au_4f/data"].attrs["interpretation"], "spectrum")

    def test_every_kind_of_dataset(self) -> None:
        uneven = np.array([720.0, 710.0, 707.0])
        four = self.experiment.add_stack(stack((2, 3, 4, 5)), name="4D")
        four.chunk_index = 1
        items = [
            four,
            self.experiment.add_stack(stack((1, 4, 5)), name="one image"),
            self.experiment.add_stack(stack(z=uneven), name="falling and uneven"),
            self.experiment.add_stack(stack(dtype=np.complex64), name="complex"),
            self.experiment.add_stack(stack(dtype=np.uint16, units="counts", long_name="Intensity"), name="counts"),
            self.experiment.add_stack(ImageStack(np.zeros((2, 3, 3))), name="without units"),
            self.experiment.add_profile(curve(), name="curve", kind="Text spectrum"),
            self.experiment.add_profile(curve("data"), name="axis called data", kind="Text spectrum"),
        ]
        entry = self.saved()["entry"]
        for item in items:
            with self.subTest(item.name):
                array = item.profile if item.profile is not None else item.full_stack.data_array
                self.assert_shows(entry[item.name.replace(" ", "_")], array)
        self.assertEqual(list(entry["4D"].attrs["default_slice"]), ["1", "0", ".", "."])
        self.assertEqual(entry["counts/data"].attrs["long_name"], "Intensity (counts)")
        self.assertEqual(entry["counts/x"].attrs["units"], "um")
        self.assertNotIn("units", entry["without_units/z"].attrs)
        self.assertEqual(list(entry["axis_called_data"].attrs["axes"]), ["data_2"])

    def test_more_known_of_the_points_of_a_curve(self) -> None:
        temperature = xr.DataArray([10.0, 20.0, 30.0], dims="energy", attrs={"units": "K"})
        self.experiment.add_profile(curve().assign_coords(temperature=temperature, angle=30.0), name="c", kind="x")
        known = self.saved()["entry/c/coordinates"]
        np.testing.assert_array_equal(known["temperature"][()], temperature.values)
        self.assertEqual((known["temperature"].attrs["units"], known["angle"][()]), ("K", 30.0))

    def test_nothing_is_stored_twice(self) -> None:
        item = self.experiment.add_stack(stack((4, 128, 128)), name="Fe")
        h5 = self.saved()
        shown, own = h5["entry/Fe"], h5["datasets"][item.item_id]["current"]
        self.assertEqual(shown["data"], own["data"])
        self.assertEqual(shown["data"].attrs["target"], own["data"].name)
        self.assertEqual(shown["z"], own["coords/z/values"])
        # A search of the whole file, as import windows make it, finds athina's own.
        found = []
        h5.visititems(lambda name, one: found.append(name) if isinstance(one, h5py.Dataset) and one.ndim > 1 else None)
        self.assertEqual(found, [own["data"].name.strip("/")])
        without = self.path.with_name("without.h5")
        save_experiment_hdf5(self.experiment, without, nexus=False)
        self.assertLess(self.path.stat().st_size - without.stat().st_size, 40_000)

    def test_a_dataset_copied_alone_keeps_its_values(self) -> None:
        item = self.experiment.add_stack(stack(), name="Fe")
        h5 = self.saved()
        with h5py.File(self.path.with_name("part.h5"), "w") as part:
            h5.copy(h5["entry/Fe"], part, "Fe")
            self.assert_shows(part["Fe"], item.full_stack.data_array)

    def test_the_original_only_where_it_differs(self) -> None:
        self.experiment.add_stack(stack(), name="as loaded")
        item = self.experiment.add_stack(stack(), name="changed")
        before = item.original_stack.data_array.copy(deep=True)
        self.experiment.update_stack(item.item_id, stack((2, 2, 2)), update_name=False)
        entry = self.saved()["entry"]
        self.assertNotIn("original", entry["as_loaded"])
        self.assert_shows(entry["changed/original"], before)

    def test_names(self) -> None:
        folder = self.experiment.create_folder("definition")
        inner = self.experiment.create_folder("title", parent_id=folder.folder_id)
        self.experiment.create_folder("notebooks")
        names = ["Fe plus", "Fe_plus", "Co µm °", "鉄", "x" * 200, "x" * 200 + "y", "../a/b", "notes", "1.5 nm."]
        for name in names:
            self.experiment.add_profile(curve(), name=name, kind="x")
        self.experiment.add_profile(curve(), name="title", kind="x", parent_id=inner.folder_id)
        self.experiment.add_notebook("Fe")
        entry = self.saved()["entry"]
        titles = {name: text_of(group["title"][()]) for name, group in children(entry, "NXdata").items()}
        self.assertEqual(sorted(titles.values()), sorted(names))
        self.assertEqual((titles["Fe_plus"], titles["Fe_plus_2"], titles["Co_um"]), ("Fe_plus", "Fe plus", "Co µm °"))
        self.assertEqual((titles["unnamed"], titles["1.5_nm"], titles["notes_2"]), ("鉄", "1.5 nm.", "notes"))
        self.assertEqual(text_of(entry["definition_2/title_2/title_2/title"][()]), "title")
        self.assertEqual(entry["notebooks"].keys(), {"Fe"})
        self.assertEqual(default_data(entry.file).name, "/entry/Fe_plus_2")  # the first dataset
        self.assertTrue(all(NAME.fullmatch(nexus_writing.valid_name(name, set())) for name in ("", "...", "_a_")))

    def test_a_name_that_is_right_already_is_kept(self) -> None:
        inner = self.experiment.create_folder("Fe 2")
        names = ["Fe", "Fe.", "Fe_2", "_dark", "dark", "x" * 63]
        for folder in (None, inner.folder_id):
            for name in names:
                self.experiment.add_profile(curve(), name=name, kind="x", parent_id=folder)
        entry = self.saved()["entry"]
        for group in (entry, entry["Fe_2_2"]):
            titles = {name: text_of(one["title"][()]) for name, one in children(group, "NXdata").items()}
            for name in ("Fe", "Fe_2", "dark", "x" * 63):
                self.assertEqual(titles[name], name)
            self.assertEqual(sorted(titles.values()), sorted(names))
            self.assertEqual(titles["dark_2"], "_dark")

    def test_of_a_folder_and_a_dataset_with_one_name_the_folder_has_it(self) -> None:
        for name in ("Fe", "title"):
            self.experiment.add_profile(curve(), name=name, kind="x")
        self.experiment.create_folder("Fe")
        entry = self.saved()["entry"]
        self.assertEqual(children(entry, "NXcollection").keys(), {"Fe"})
        self.assertEqual(children(entry, "NXdata").keys(), {"Fe_2", "title_2"})

    def test_so_is_one_of_the_metadata_an_axis_a_notebook_and_a_picture(self) -> None:
        known = {"Start Voltage": 20.0, "Start_Voltage": 15.0, "Temp.": 300.0, "Temp": 4.2}
        points = {"Field ": ("a b", [1.0, 2.0]), "Field": ("a b", [3.0, 4.0]), "a b": [5.0, 6.0], "a_b": [7.0, 8.0, 9.0]}
        data = xr.DataArray(np.zeros((2, 3)), dims=("a b", "a_b"), coords=points)
        file = h5py.File(self.path, "w")
        self.addCleanup(file.close)
        for dim in data.dims:
            file[f"stored/coords/{dim}/values"] = data[dim].values
        file["stored/data"] = data.values
        group = nexus_writing._data(file, "Fe", "Fe", data, file["stored"])
        self.assertEqual(list(group.attrs["axes"]), ["a_b_2", "a_b"])
        self.assertEqual((group["a_b"].shape, group["a_b"].attrs["long_name"]), ((3,), "a_b"))
        self.assertEqual(group["coordinates/Field"][()].tolist(), [3.0, 4.0])
        file.close()

        record = {"operation": "crop", "x 0": 1, "x_0": 2}
        self.experiment.add_stack(stack(**known, **{IMAGE_OPERATIONS_METADATA_KEY: [record]}), name="Fe")
        self.experiment.add_notebook("Day 1", "first")
        text = "![a](fig 1.png) ![b](fig_1.png)"
        self.experiment.add_notebook("Day_1", text, {"fig 1.png": PNG, "fig_1.png": PNG + b"2"})
        entry = self.saved()["entry"]
        metadata = entry["Fe/metadata"]
        for key, value in known.items():
            name = {"Start Voltage": "Start_Voltage_2", "Temp.": "Temp_2"}.get(key, key)
            self.assertEqual((metadata[name][()], metadata[name].attrs.get("long_name", key)), (value, key))
        parameters = entry["Fe/history/1_crop/parameters"]
        self.assertEqual((parameters["x_0"][()], parameters["x_0_2"][()]), (2, 1))
        self.assertEqual(text_of(entry["notebooks/Day_1/description"][()]), "Day_1")
        self.assertEqual(text_of(entry["notebooks/Day_1_2/description"][()]), "Day 1")
        self.assertEqual(entry["notebooks/Day_1/fig_1.png/data"][()].tobytes(), PNG + b"2")

    def test_signs_and_numbers_stay_in_a_name(self) -> None:
        for text, name in {
            "Fe+": "Fe_plus", "Fe-": "Fe_minus", "Fe\u207a": "Fe_plus", "Fe\u2212": "Fe_minus", "C- 710 eV": "C_minus_710_eV",
            "-5 V": "minus_5_V", "Fe, -0.5 T": "Fe_minus_0.5_T", "+5 V": "plus_5_V", "CL+CR": "CL_plus_CR",
            # Between two words it is no sign.
            "Fe-Co": "Fe_Co", "2020-01-02": "2020_01_02", "Fe - 2": "Fe_2", "a--5": "a_5",
        }.items():
            with self.subTest(text):
                self.assertEqual(nexus_writing.valid_name(text, set()), name)
        used: set[str] = set()
        long = "Fe_L3_edge_circular_plus_region_A_after_annealing_at_600_K_and_cooling_"
        found = [nexus_writing.valid_name(f"{long}{number}", used) for number in ("0012", "0007", "0007")]
        self.assertTrue(found[0].endswith("_0012") and found[1].endswith("_0007") and found[2].endswith("_0007_2"))
        self.assertTrue(all(NAME.fullmatch(name) for name in found), found)

    def test_metadata(self) -> None:
        self.experiment.add_stack(stack(
            timestamp={"value": ["2020-01-02T03:04:07+00:00", None, "2020-01-02T03:04:05+00:00"], "units": ""},
            **{
                "Start Voltage": {"value": [1.5, None, 2.5], "units": "V", "per_frame": [{}, {}, {}]},
                "Micrometers X": {"value": 12, "units": "µm"}, "FOV": {"value": None, "units": ""},
                "units differ": {"value": [1.0, 2.0], "units": ["V", "kV"]},
                "polarization": "C+", "flipped": True, "shift": np.array([[1.0, 2.0]]), "huge": 2**70,
                "operations": ["average", "drift"], "files": ["Fe_001.dat"] * 5000, "none": None, "nested": {(1, 2): [np.float32(3.5), None]},
                "long": "x" * 200_000, "map": np.zeros((400, 400)), "maps": {"labels": np.zeros((400, 400))},
                "NUL": "a\0b", DRAWING_METADATA_KEY: [{"kind": "text"}],
            },
        ), name="Fe")
        entry = self.saved()["entry"]
        known = entry["Fe/metadata"]
        np.testing.assert_array_equal(known["Start_Voltage"][()], [1.5, np.nan, 2.5])
        self.assertEqual(known["Start_Voltage"].attrs["units"], "V")
        self.assertEqual(known["Start_Voltage"].attrs["long_name"], "Start Voltage")
        self.assertEqual((known["Micrometers_X"][()], known["Micrometers_X"].attrs["units"]), (12, "um"))
        self.assertIn('"kV"', text_of(known["units_differ"][()]))
        self.assertEqual(text_of(known["polarization"][()]), "C+")
        self.assertIs(bool(known["flipped"][()]), True)
        np.testing.assert_array_equal(known["shift"][()], [[1.0, 2.0]])
        self.assertEqual(text_of(known["huge"][()]), str(2**70))
        self.assertEqual([text_of(one) for one in known["operations"][()]], ["average", "drift"])
        self.assertEqual(known["files"].shape, (5000,))  # more than HDF5 puts beside a name
        self.assertEqual(text_of(known["nested"][()]), '{"(1, 2)": [3.5, null]}')
        self.assertEqual(text_of(known["maps"][()]), '{"labels": "array of 400 x 400"}')
        self.assertEqual(text_of(known["NUL"][()]), "ab")
        for name in ("FOV", "none", "long", "map", DRAWING_METADATA_KEY):
            self.assertNotIn(name, known)
        self.assertEqual(text_of(entry["start_time"][()]), "2020-01-02T03:04:05+00:00")
        self.assertNotIn("end_time", entry)  # when the last image was taken, or its scan began, is no end

    def test_a_table_in_any_order_in_memory(self) -> None:
        """Transposed, sliced, reversed: HDF5 itself takes only rows without gaps."""
        table = np.arange(12.0).reshape(3, 4)
        tables = {
            "transposed": table.T, "by_columns": np.asfortranarray(table), "sliced": table[::2, ::2],
            "reversed": table[::-1], "yes_or_no": (table > 5).T, "whole": table.astype(np.uint16).T,
            "repeated": np.broadcast_to(1.5, (3, 2)), "one": np.array(2.5),
        }
        # Set after the copy that add_stack takes, which closes the gaps.
        item = self.experiment.add_stack(stack(), name="Fe")
        item.metadata.update(tables, shifts={"value": table.T, "units": "px"})
        self.experiment.add_stack(stack(), name="Co")
        entry = self.saved()["entry"]
        self.assertLessEqual({"Fe", "Co"}, set(entry))
        known = entry["Fe/metadata"]
        for name, values in {**tables, "shifts": table.T}.items():
            with self.subTest(name):
                self.assertEqual((known[name].shape, known[name].dtype), (values.shape, values.dtype))
                np.testing.assert_array_equal(known[name][()], values)

    def test_a_time_without_its_zone_is_given_none(self) -> None:
        self.experiment.add_stack(stack(timestamp="2020-01-02T03:04:04"), name="Fe")
        self.experiment.add_stack(stack(timestamp="2020-01-02T03:04:05+00:00"), name="Co")
        self.experiment.add_stack(stack(timestamp="yesterday"), name="Ni")
        entry = self.saved()["entry"]
        self.assertEqual(text_of(entry["start_time"][()]), "2020-01-02T03:04:04")

    def test_the_steps_of_a_dataset(self) -> None:
        session = PyAthinaSession(self.experiment)
        self.experiment.add_stack(stack((2, 4, 4)), name="Fe")
        binned = session.apply("bin", "Fe", y=2, x=2)
        session.apply("average", binned, name="mean")
        steps = self.saved()["entry/mean/history"]
        self.assertEqual(list(steps), ["1_bin", "2_average"])
        first = steps["1_bin"]
        self.assertEqual((text_of(first["program"][()]), text_of(first["version"][()])), ("athina", __version__))
        self.assertIn("date", first)
        self.assertIn('"y": 2', text_of(first["parameters/parameters"][()]))

    def test_what_a_step_does_not_say_is_not_written(self) -> None:
        self.experiment.add_stack(stack(pyathina_image_operations=[{"operation": "flip", "axis": "y"}]), name="Fe")
        self.experiment.add_profile(curve(
            pyathina_image_operations=[{"operation": "smoothing", "points": 5}],
            **{ANALYSIS_METADATA_KEY: {"analysis_type": "line_profile", "created_utc": "2020-01-02T03:04:05+00:00"}},
        ), name="line", kind="line profile")
        entry = self.saved()["entry"]
        step = entry["Fe/history/1_flip"]
        self.assertEqual(set(step), {"program", "sequence_index", "parameters"})
        self.assertEqual(text_of(step["parameters/axis"][()]), "y")
        self.assertEqual(list(entry["line/history"]), ["1_line_profile", "2_smoothing"])
        self.assertEqual(entry["line/history/2_smoothing/parameters/points"][()], 5)

    def test_the_operation_of_the_1d_panel_is_a_step(self) -> None:
        normalize = {"operation": "normalize", "mode": "maximum"}
        lines = [{"operation": "console", "command": f"w = {number}"} for number in (1, 2)]
        measured = {"analysis_type": "z_profile", "parameters": {"profile_operation": {**normalize, "console_steps_before": 1}}}
        for name, attrs, steps in (
            ("loaded", {PROFILE_OPERATION_METADATA_KEY: normalize}, ["1_normalize"]),
            ("between lines", {
                PROFILE_OPERATION_METADATA_KEY: {**normalize, "console_steps_before": 1}, IMAGE_OPERATIONS_METADATA_KEY: lines,
            }, ["1_console", "2_normalize", "3_console"]),
            ("measured", {ANALYSIS_METADATA_KEY: measured, IMAGE_OPERATIONS_METADATA_KEY: lines[:1]},
             ["1_z_profile", "2_normalize", "3_console"]),
        ):
            with self.subTest(name):
                self.experiment.add_profile(curve(**attrs), name=name, kind="x")
                group = self.saved()["entry"][name.replace(" ", "_")]
                self.assertEqual(list(group["history"]), steps)
                self.assertNotIn("metadata", group)

    def test_steps_of_a_curve_that_are_kept_by_name_alone(self) -> None:
        line = {"operation": "console", "command": "w = 1"}
        normalize = {"operation": "normalize", "mode": "maximum"}
        measured = {"analysis_type": "z_profile", "parameters": {"profile_operation": normalize}}
        for name, attrs, steps in (
            ("names", {LIST_OF_OPERATIONS_METADATA_KEY: ["set_dataset_scaling", "edit_data"]},
             ["1_set_dataset_scaling", "2_edit_data"]),
            ("one between lines", {
                LIST_OF_OPERATIONS_METADATA_KEY: ["console", "energy_calibration", "normalize", "console"],
                IMAGE_OPERATIONS_METADATA_KEY: [line, line], PROFILE_OPERATION_METADATA_KEY: normalize,
            }, ["1_console", "2_energy_calibration", "3_normalize", "4_console"]),
            ("the first line is known by name", {
                LIST_OF_OPERATIONS_METADATA_KEY: ["console", "normalize", "console"],
                IMAGE_OPERATIONS_METADATA_KEY: [line], ANALYSIS_METADATA_KEY: measured,
            }, ["1_z_profile", "2_console", "3_normalize", "4_console"]),
            ("a step without a name", {
                LIST_OF_OPERATIONS_METADATA_KEY: ["edit_data", "console"],
                IMAGE_OPERATIONS_METADATA_KEY: [{"operation": "smoothing"}, line],
            }, ["1_edit_data", "2_smoothing", "3_console"]),
        ):
            with self.subTest(name):
                self.experiment.add_profile(curve(**attrs), name=name, kind="x")
                history = self.saved()["entry"][name.replace(" ", "_")]["history"]
                self.assertEqual(list(history), steps)
                if "command" in str(attrs):  # the settings are those of the last line
                    self.assertIn("command", history[steps[-1]]["parameters"])
        self.assertNotIn("command", history.parent.parent["the_first_line_is_known_by_name/history/2_console/parameters"])

    def test_an_operation_from_an_older_file_comes_after_what_made_the_curve(self) -> None:
        self.experiment.add_profile(curve(**{
            PROFILE_OPERATION_METADATA_KEY: {"operation": "normalize", "console_steps_before": 1},
            IMAGE_OPERATIONS_METADATA_KEY: [{"operation": name} for name in ("spectrum", "console", "console")],
        }), name="Fe", kind="x")
        self.assertEqual(
            list(self.saved()["entry/Fe/history"]), ["1_spectrum", "2_console", "3_normalize", "4_console"]
        )

    def test_a_count_of_lines_that_is_no_number_costs_no_history(self) -> None:
        # (As in a file that was changed by hand: the History tab and /entry need the same list.)
        for count in ("one", -3, None):
            with self.subTest(count):
                item = self.experiment.add_profile(curve(**{
                    PROFILE_OPERATION_METADATA_KEY: {"operation": "normalize", "console_steps_before": count},
                    IMAGE_OPERATIONS_METADATA_KEY: [{"operation": "console"}],
                }), name="Co", kind="x")
                self.assertEqual(list(self.saved()["entry/Co/history"]), ["1_normalize", "2_console"])
                self.experiment.remove(item.item_id)

    def test_steps_and_datasets_are_listed_in_their_order(self) -> None:
        steps = [{"operation": "console", "command": f"m = {number}"} for number in range(1, 13)]
        folder = self.experiment.create_folder("Co")
        for name in ("z", "a"):
            self.experiment.add_stack(
                stack((2, 3, 4, 5), pyathina_image_operations=steps), name=name, parent_id=folder.folder_id
            )
        entry = self.saved()["entry"]
        self.assertEqual(list(entry["Co/z/history"]), [f"{number}_console" for number in range(1, 13)])
        self.assertEqual([name for name in entry["Co"] if name != "title"], ["z", "a"])

    def test_a_bracket_in_the_name_of_an_axis_is_a_unit_when_it_is_one(self) -> None:
        for name, unit in (
            ("Energy (binding)", None), ("Field (up, then down)", None), ("Energy (eV)", "eV"), ("d (µm)", "um"),
            ("Temperature (K)", "K"), ("k (1/Å)", "1/angstrom"),
            # what athina itself reads as a unit, in any of its spellings
            ("Angle (radians)", "radians"), ("Energy (ev)", "ev"),
        ):
            with self.subTest(name):
                data = curve()
                data.energy.attrs = {"long_name": name, "units": ""}
                item = self.experiment.add_profile(data, name="Fe", kind="x")
                axis = self.saved()["entry/Fe/energy"]
                self.assertEqual((axis.attrs.get("units"), axis.attrs["long_name"]), (unit, name))
                self.experiment.remove(item.item_id)

    def test_notebooks_and_notes(self) -> None:
        folder = self.experiment.create_folder("Fe")
        self.experiment.set_folder_note(folder.folder_id, "first\nsecond\r\nthird")
        note = {"text": "good\n", "created_utc": "2020-01-02T03:04:05+00:00"}
        self.experiment.add_stack(stack(**{USER_NOTE_METADATA_KEY: note}), name="Co")
        self.experiment.add_notebook("Log book", "# Fe\n![P](picture-1.png)", {"picture-1.png": PNG, "gone.png": PNG})
        self.experiment.add_notebook("Plain", "*as typed*", markdown=False)
        entry = self.saved()["entry"]
        self.assertEqual(text_of(entry["Fe/note/data"][()]), "first\r\nsecond\r\nthird")
        self.assertEqual(text_of(entry["Co/note/data"][()]), "good\r\n")
        self.assertEqual(text_of(entry["Co/note/date"][()]), note["created_utc"])
        book = entry["notebooks/Log_book"]
        self.assertEqual(text_of(book["type"][()]), "text/markdown")
        self.assertEqual(text_of(book["description"][()]), "Log book")
        self.assertEqual(list(children(book, "NXnote")), ["picture_1.png"])
        self.assertEqual(book["picture_1.png/data"][()].tobytes(), PNG)
        self.assertEqual(text_of(book["picture_1.png/type"][()]), "image/png")
        self.assertEqual(text_of(book["picture_1.png/file_name"][()]), "picture-1.png")
        self.assertEqual(text_of(entry["notebooks/Plain/type"][()]), "text/plain")

    def test_an_empty_experiment_and_an_empty_folder(self) -> None:
        self.assertNotIn("default", self.saved()["entry"].attrs)
        self.experiment.create_folder("empty")
        h5 = self.saved()
        self.assertIn("empty", h5["entry"])
        self.assertIsNone(default_data(h5))


class TheRulesTests(NexusCase):
    def test_they_find_what_is_wrong(self) -> None:
        self.experiment.add_stack(stack(), name="Fe")
        self.experiment.add_notebook("Log", "one\ntwo")
        save_experiment_hdf5(self.experiment, self.path)

        def change(entry: h5py.Group, name: str, value) -> None:
            del entry[name]
            entry[name] = value

        for what, spoil in {
            "@axes": lambda entry: entry["Fe"].attrs.__setitem__("axes", "z,y,x"),
            "no signal": lambda entry: entry["Fe"].attrs.__delitem__("signal"),
            "z_indices": lambda entry: entry["Fe"].attrs.__setitem__("z_indices", 1),
            "the length of y": lambda entry: change(entry, "Fe/y", np.zeros(9)),
            "@default": lambda entry: entry.attrs.__setitem__("default", "Co"),
            "the name": lambda entry: entry.create_group("Fe plus"),
            "no NX_class": lambda entry: entry.create_group("Ni"),
            "CR LF": lambda entry: change(entry, "notebooks/Log/data", "one\ntwo"),
            "ISO 8601": lambda entry: change(entry, "notebooks/Log/date", "yesterday"),
            "not its target": lambda entry: entry["Fe/x"].attrs.__setitem__("target", "/datasets"),
        }.items():
            spoilt = shutil.copy(self.path, self.path.with_name("spoilt.h5"))
            with self.subTest(what), h5py.File(spoilt, "r+") as h5:
                spoil(h5["entry"])
                self.assertTrue(any(what in one for one in broken_rules(h5)), broken_rules(h5))


class TheExperimentStaysTests(NexusCase):
    """athina's own part of the file is the same with and without the entry."""

    def setUp(self) -> None:
        super().setUp()
        for name in ("Fe", "Co"):
            self.experiment.add_stack(stack(), name=name)

    def assert_complete(self) -> None:
        opened = load_experiment_hdf5(self.path)
        for before, after in zip(self.experiment.items(), opened.items(), strict=True):
            self.assertEqual(before.name, after.name)
            xr.testing.assert_identical(before.full_stack.data_array, after.full_stack.data_array)

    def test_a_fault_loses_nothing_but_the_entry(self) -> None:
        real, calls = nexus_writing._history, []

        def second_fails(*args) -> None:
            calls.append(args)
            if len(calls) == 2:
                raise ValueError("made-up fault")
            real(*args)

        with patch.object(nexus_writing, "_history", second_fails), self.assertLogs(nexus_writing.LOGGER) as log:
            save_experiment_hdf5(self.experiment, self.path)
        self.assertEqual(len(log.output), 1)
        self.assertIn("Fe on Co.h5 is saved without its NeXus part: ValueError: made-up fault", log.output[0])
        self.assert_complete()
        with h5py.File(self.path) as h5:
            self.assertNotIn("entry", h5)
            self.assertNotIn("default", h5.attrs)

    def test_cancel_in_the_entry_stops_the_save(self) -> None:
        save_experiment_hdf5(self.experiment, self.path)
        before, stop = self.path.read_bytes(), []
        with patch.object(nexus_writing, "_history", lambda *args: stop.append(True)), self.assertNoLogs(
            nexus_writing.LOGGER
        ), self.assertRaises(InterruptedError):
            save_experiment_hdf5(self.experiment, self.path, cancelled=lambda: bool(stop))
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_a_disk_that_fails_in_the_entry_is_told(self) -> None:
        save_experiment_hdf5(self.experiment, self.path)
        before, outputs, real = self.path.read_bytes(), [], project_io.HDF5Output

        def output(*args):
            outputs.append(real(*args))
            return outputs[-1]

        def fails(*_args) -> None:
            outputs[-1]._error = OSError(5, "Input/output error")

        with patch.object(project_io, "HDF5Output", output), patch.object(nexus_writing, "_history", fails):
            with self.assertRaisesRegex(OSError, "Input/output error"):
                save_experiment_hdf5(self.experiment, self.path)
        self.assertEqual(self.path.read_bytes(), before)

    def save_on_a_disk_with(self, room: int, **options) -> None:
        """Save on a drive that does not tell its free space, and is full
        after ``room`` bytes."""
        real = project_io.HDF5Output

        class Disk:
            def __init__(self, file) -> None:
                self.file = file

            def __getattr__(self, name: str):
                return getattr(self.file, name)

            def write(self, data) -> int:
                if self.file.tell() + len(data) > room:
                    raise OSError(errno.ENOSPC, "No space left on device")
                return self.file.write(data)

        def output(*args):
            made = real(*args)
            made._file = Disk(made._file)
            return made

        with patch.object(project_io, "HDF5Output", output), patch.object(
            project_io.shutil, "disk_usage", return_value=(0, 0, 0)
        ):
            save_experiment_hdf5(self.experiment, self.path, **options)

    def test_a_disk_that_is_full_in_the_entry_has_the_experiment(self) -> None:
        for number in range(30):
            self.experiment.add_stack(stack(**{f"value {one}": one for one in range(20)}), name=f"image {number}")
        save_experiment_hdf5(self.experiment, self.path, nexus=False)
        own = self.path.stat().st_size
        save_experiment_hdf5(self.experiment, self.path)
        whole, before = self.path.stat().st_size, self.path.read_bytes()
        reports = []
        # Full in the entry, and only when HDF5 closes the file.
        for room in ((own + whole) // 2, whole - 1):
            with self.subTest(room=room), self.assertLogs(project_io.LOGGER) as log:
                self.save_on_a_disk_with(room, progress=lambda done, total: reports.append((done, total)))
                self.assertIn("saved without its NeXus part", log.output[0])
                self.assertEqual(reports[-1][0], reports[-1][1])
                self.assert_complete()
                with h5py.File(self.path) as h5:
                    self.assertNotIn("entry", h5)
                    self.assertNotIn("default", h5.attrs)
                self.assertEqual(list(self.path.parent.iterdir()), [self.path])
        # No room for the experiment itself: the file from before stays.
        self.path.write_bytes(before)
        with self.assertRaisesRegex(OSError, "No space left"):
            self.save_on_a_disk_with(own // 2)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_the_progress_counts_the_entry(self) -> None:
        # The bar of the Saving window was full when a third of the time was over.
        texts = curve(values=["a", "b", "c"]).astype(h5py.string_dtype())
        self.experiment.add_profile(curve(), name="texts", kind="x").profile = texts  # it has no place in the entry
        reports, at_the_entry, real = [], [], project_io.write_entry

        def entry(*args) -> None:
            at_the_entry.append(reports[-1])
            real(*args)

        with patch.object(project_io, "write_entry", entry):
            save_experiment_hdf5(
                self.experiment, self.path, progress=lambda done, total: reports.append((done, total))
            )
        self.assertLess(at_the_entry[0][0], 0.7 * at_the_entry[0][1])
        self.assertEqual(reports[-1][0], reports[-1][1])
        save_experiment_hdf5(
            self.experiment, self.path, progress=lambda done, total: reports.append((done, total)), nexus=False
        )
        self.assertEqual(reports[-1][0], reports[-1][1])

    def test_athina_never_reads_the_entry(self) -> None:
        save_experiment_hdf5(self.experiment, self.path)
        for change in ("spoilt", "gone"):
            with self.subTest(change), h5py.File(self.path, "r+") as h5:
                del h5["entry"]
                if change == "spoilt":
                    h5["entry"] = "not a group"
            self.assert_complete()

    def test_the_part_of_athina_is_the_same_as_without_the_entry(self) -> None:
        without = self.path.with_name("without.h5")
        save_experiment_hdf5(self.experiment, self.path)
        save_experiment_hdf5(self.experiment, without, nexus=False)

        def content(path: Path) -> dict:
            found = {}
            with h5py.File(path) as h5:
                h5.visititems(lambda name, one: found.setdefault(
                    name, one[()].tobytes() if isinstance(one, h5py.Dataset) and one.dtype.kind != "O"
                    else one[()] if isinstance(one, h5py.Dataset) else dict(one.attrs)
                ))
                found["/"] = {key: h5.attrs[key] for key in ("pyathina_format", "format_version", "current_folder_id")}
            return {name: one for name, one in found.items() if name.split("/")[0] != "entry"}

        self.assertEqual(content(self.path), content(without))

    def test_saving_again_leaves_no_trace_of_what_changed(self) -> None:
        save_experiment_hdf5(self.experiment, self.path)
        opened = load_experiment_hdf5(self.path)
        fe, co = opened.items()
        opened.rename_item(fe.item_id, "Fe 2")
        opened.remove(co.item_id)
        h5 = self.saved(opened)
        self.assertEqual(set(children(h5["entry"], "NXdata")), {"Fe_2"})
        self.assertEqual(default_data(h5).name, "/entry/Fe_2")
        h5.close()
        # Save As: the title is that of the new file.
        copy = save_experiment_hdf5(opened, self.path.with_name("copy.h5"))
        with h5py.File(copy) as h5:
            self.assertEqual(broken_rules(h5), [])
            self.assertEqual(text_of(h5["entry/title"][()]), "copy")

    def test_the_scan_list_still_knows_an_experiment(self) -> None:
        # By the first bytes of its file: more than eight attributes on the root moved its name to the end.
        for count in (0, 40):
            for number in range(count):
                self.experiment.add_stack(stack(), name=f"image {number}")
            save_experiment_hdf5(self.experiment, self.path)
            self.assertFalse(holds_image(str(self.path)))
            # Another program may add its own.
            with h5py.File(self.path, "r+") as h5:
                h5.attrs["comment"] = "calibrated"
            self.assertNotIn(b"pyathina_format", self.path.read_bytes()[:4096])
            self.assertFalse(holds_image(str(self.path)))


if __name__ == "__main__":
    unittest.main()
