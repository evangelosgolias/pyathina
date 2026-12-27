from __future__ import annotations

import os
import stat
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import xarray as xr

from pyathina import browser_items, formatting, hdf5_reading, text_export, tiff_export
from pyathina.experiment import (
    SAVED_ROI_VIEW_METADATA_KEY,
    USER_NOTE_METADATA_KEY,
    Experiment,
)
from pyathina.io import load_stack_auto
from pyathina.models import ImageStack
from pyathina.project_io import (
    PROJECT_FORMAT,
    _keep_permissions,
    load_experiment_hdf5,
    save_experiment_hdf5,
)


class ProjectIOTests(unittest.TestCase):
    def test_object_and_structured_metadata_arrays_round_trip(self):
        experiment = Experiment()
        objects = np.empty((2, 2), dtype=object)
        objects[0] = ["sample A", {"energy": np.array([1., 2.])}]
        objects[1] = [None, (1, "value")]
        structured = np.array([(1., 2)], dtype=[("energy", "f8"), ("layer", "i4")])
        experiment.metadata.update(objects=objects, structured=structured)
        item = experiment.add_stack(ImageStack(np.zeros((1, 2, 2))))
        item.metadata["objects"] = objects
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metadata.h5"
            save_experiment_hdf5(experiment, path)
            restored = load_experiment_hdf5(path)
        actual = restored.metadata["objects"]
        self.assertEqual(actual.shape, objects.shape)
        self.assertEqual(actual[0, 0], "sample A")
        np.testing.assert_array_equal(actual[0, 1]["energy"], [1., 2.])
        self.assertEqual(actual[1, 1], (1, "value"))
        np.testing.assert_array_equal(restored.metadata["structured"], structured)
        self.assertEqual(restored.metadata["structured"].dtype, structured.dtype)
        self.assertEqual(restored.get(item.item_id).metadata["objects"][0, 0], "sample A")

    def test_a_long_double_in_the_metadata(self) -> None:
        # It is itself again as a plain number: writing it never came to an end.
        experiment = Experiment()
        item = experiment.add_stack(ImageStack(np.zeros((1, 2, 2))))
        item.metadata.update(mean=np.longdouble(1.5), field=np.clongdouble(1 + 2j))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metadata.h5"
            save_experiment_hdf5(experiment, path)
            restored = load_experiment_hdf5(path).get(item.item_id).metadata
        self.assertEqual((restored["mean"], restored["field"]), (1.5, 1 + 2j))
        for shown in (
            formatting.compact_metadata_value, browser_items._summarize_metadata_value, hdf5_reading.decode_h5_value,
            text_export._json_compatible, tiff_export._metadata_value,
        ):  # the tooltip and Details, an imported file, the exports
            with self.subTest(shown=shown.__name__):
                self.assertEqual(float(shown(np.longdouble(1.5))), 1.5)

    def test_all_coordinates_of_a_curve_are_kept(self) -> None:
        # Only its axis was written: the others were gone after Open.
        curve = xr.DataArray(
            [1.0, 2.0, 3.0],
            dims=("field",),
            coords={
                "field": [-1.0, 0.0, 1.0],
                "temperature": ("field", [300.0, 290.0, 280.0], {"units": "K"}),
                "sample": ("field", ["Fe", "Fe", "Co"]),
                "angle": 16.0,
                "start": np.datetime64("2026-01-01T10:00", "ns"),
            },
        )
        experiment = Experiment()
        item = experiment.add_profile(curve, name="loop", kind="scripted")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "loop.h5"
            save_experiment_hdf5(experiment, path)
            restored = load_experiment_hdf5(path).get(item.item_id).profile
        xr.testing.assert_identical(restored, curve)

    def test_a_dataset_that_cannot_be_written_is_named(self) -> None:
        experiment = Experiment()
        for name in ("Fe", "Co"):
            item = experiment.add_profile(xr.DataArray(np.zeros(2), dims=("x",)), name=name, kind="scripted")
        item.profile = xr.DataArray(np.array(["a", "b"]), dims=("x",))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "exp.h5"
            with self.assertRaisesRegex(TypeError, "The dataset 'Co' cannot be saved"):
                save_experiment_hdf5(experiment, path)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_metadata_keys_that_are_numbers_stay_numbers(self) -> None:
        # Domain segmentation counts pixels per label, keyed by the label;
        # JSON objects take text keys only, so the keys came back as text.
        from pyathina.xmcd import segment_domains

        yy, xx = np.mgrid[0:16, 0:16]
        source = ImageStack((np.sign(np.sin(xx / 3.0)) + 0.01 * yy)[None])
        domains = segment_domains(source, mode="bright")
        experiment = Experiment()
        item = experiment.add_stack(domains)
        experiment.metadata["by layer"] = {0: "first", 2: {(1, 2): [3.5]}, "name": "text"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "keys.h5"
            save_experiment_hdf5(experiment, path)
            restored = load_experiment_hdf5(path)
        saved = item.stack.data_array.attrs["DomainSegmentation"]
        loaded = restored.get(item.item_id).stack.data_array.attrs["DomainSegmentation"]
        self.assertEqual(loaded["layers"][0]["labels"], {0: "background", 1: "bright domain"})
        self.assertEqual(loaded["layers"][0]["pixel_counts"], saved["layers"][0]["pixel_counts"])
        self.assertTrue(all(isinstance(key, int) for key in loaded["layers"][0]["pixel_counts"]))
        self.assertEqual(restored.metadata["by layer"], {0: "first", 2: {(1, 2): [3.5]}, "name": "text"})

    @unittest.skipIf(os.name == "nt", "Windows has no such permissions")
    def test_saving_keeps_who_may_open_the_file(self) -> None:
        # Every save made it the owner's alone, on a shared drive too.
        experiment = Experiment()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "experiment.h5"
            plain = Path(directory) / "plain.txt"
            plain.touch()

            def may() -> tuple[int, int]:
                status = path.stat()
                return stat.S_IMODE(status.st_mode), status.st_gid

            save_experiment_hdf5(experiment, path)
            self.assertEqual(may()[0], stat.S_IMODE(plain.stat().st_mode))
            for group in {path.stat().st_gid, *os.getgroups()[:2]}:
                os.chown(path, -1, group)
                for mode in (0o664, 0o600, 0o640):
                    path.chmod(mode)
                    with self.subTest(mode=oct(mode), group=group):
                        save_experiment_hdf5(experiment, path)
                        self.assertEqual(may(), (mode, group))
            # Not for another group, when the file can not be given to its own.
            path.chmod(0o660)
            with patch("pyathina.project_io.os.chown", side_effect=PermissionError), patch(
                "pyathina.project_io.Path.stat",
                side_effect=[
                    os.stat_result((0o100660, 0, 0, 1, 0, group, 0, 0, 0, 0))
                    for group in (1, 2)
                ],
            ):
                _keep_permissions(path, path)
            self.assertEqual(may()[0], 0o600)

    def test_what_saves_that_were_cut_off_left_is_removed(self) -> None:
        # Hidden files as large as the experiment stayed beside it for good.
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            old, new = time.time() - 90000, time.time() - 80000
            files = {
                ".run+1.h5.0123abcd.tmp": old,  # goes
                ".run+1.h5.0123abce.tmp": new,  # another athina may write it
                ".run+1.h5.backup.tmp": old,  # the user's own
                ".runn1.h5.0123abcd.tmp": old,  # of another experiment
                "run+1.h5.0123abcd.tmp": old,
            }
            for name, changed in files.items():
                (folder / name).write_bytes(b"x")
                os.utime(folder / name, (changed, changed))
            save_experiment_hdf5(Experiment(), folder / "run+1.h5")
            self.assertEqual(
                {path.name for path in folder.iterdir()},
                {"run+1.h5", *files} - {".run+1.h5.0123abcd.tmp"},
            )

    def test_nul_characters_do_not_stop_the_file(self) -> None:
        # One of them, pasted from a log file, and no save worked any more.
        experiment = Experiment()
        folder = experiment.create_folder("Fe\0 film")
        experiment.set_folder_note(folder.folder_id, "grown\0 at 300 K")
        item = experiment.add_stack(
            ImageStack(np.ones((1, 2, 2)), name="xmcd\0"), parent_id=folder.folder_id
        )
        item.metadata["note"] = "in the metadata\0"
        experiment.add_notebook("Log\0", "T = 300 K\0 B = 0.1 T")
        with tempfile.TemporaryDirectory() as directory:
            path = save_experiment_hdf5(experiment, Path(directory) / "nul.h5")
            restored = load_experiment_hdf5(path)
        [restored_item] = restored.items()
        self.assertEqual(restored.item_path(item.item_id), "root/Fe film/xmcd")
        self.assertEqual(restored_item.stack.name, "xmcd")
        self.assertEqual(restored_item.metadata["note"], "in the metadata\0")
        self.assertEqual(restored.get_folder(folder.folder_id).note, "grown at 300 K")
        [notebook] = restored.notebooks()
        self.assertEqual((notebook.title, notebook.text), ("Log", "T = 300 K B = 0.1 T"))

    def test_a_file_name_that_is_no_utf8_does_not_stop_saving(self) -> None:
        # Linux: prov_å_1.dat of an old disk; nothing could be saved any more.
        name = "prov_\udce5_1"  # as Python reads the byte E5
        experiment = Experiment()
        folder = experiment.create_folder(name)
        experiment.set_folder_note(folder.folder_id, f"from {name}")
        stack = ImageStack(np.ones((1, 2, 2)), name=name, source_path=f"/data/{name}.dat")
        item = experiment.add_stack(stack, parent_id=folder.folder_id)
        item.metadata["file"] = f"/data/{name}.dat"
        self.assertEqual(experiment.item_path(item.item_id), "root/prov_\ufffd_1/prov_\ufffd_1")
        with tempfile.TemporaryDirectory() as directory:
            path = save_experiment_hdf5(experiment, Path(directory) / "old_disk.h5")
            restored = load_experiment_hdf5(path)
            save_experiment_hdf5(restored, path)  # and again
            restored = load_experiment_hdf5(path)
        [restored_item] = restored.items()
        self.assertEqual(restored.item_path(item.item_id), "root/prov_\ufffd_1/prov_\ufffd_1")
        self.assertEqual(restored.get_folder(folder.folder_id).note, "from prov_\ufffd_1")
        # The file is found again by its own name.
        self.assertEqual(restored_item.stack.source_path, f"/data/{name}.dat")
        self.assertEqual(restored_item.metadata["file"], f"/data/{name}.dat")

    def test_processing_experiment_copy_does_not_modify_source_file(self) -> None:
        original = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.npy"
            project = Path(directory) / "experiment.h5"
            np.save(source, original)

            experiment = Experiment()
            item = experiment.add_stack(load_stack_auto(source))
            item.stack.data[:] = -5.0
            experiment.rename_item(item.item_id, "processed alias")
            save_experiment_hdf5(experiment, project)

            np.testing.assert_array_equal(np.load(source), original)
            restored = load_experiment_hdf5(project).get(item.item_id)
            np.testing.assert_array_equal(restored.stack.data, -5.0)
            self.assertEqual(restored.name, "processed alias")
            self.assertEqual(restored.stack.source_path, str(source))

    def test_folder_notes_round_trip(self) -> None:
        experiment = Experiment()
        sample = experiment.create_folder("Sample A")
        empty = experiment.create_folder("Empty")
        experiment.set_folder_note(
            sample.folder_id, "Fe/Ni bilayer\r\nannealed at 300 °C"
        )
        experiment.set_folder_note(experiment.root_folder_id, "Beamtime 2026")
        experiment.set_folder_note(empty.folder_id, "  \n ")
        self.assertEqual(sample.note, "Fe/Ni bilayer\nannealed at 300 °C")
        self.assertEqual(empty.note, "")  # blank text is no note
        # Saving works on a snapshot: it must keep the notes.
        self.assertEqual(
            experiment.snapshot().get_folder(sample.folder_id).note,
            sample.note,
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "notes.h5"
            save_experiment_hdf5(experiment, path)
            with h5py.File(path, "r") as h5:
                folders = h5["folders"]
                self.assertEqual(
                    folders[sample.folder_id].attrs["note"], sample.note
                )
                # No attribute without a note: such files stay as before,
                # and older files load with no notes.
                self.assertNotIn("note", folders[empty.folder_id].attrs)
            loaded = load_experiment_hdf5(path)

        self.assertEqual(loaded.get_folder(sample.folder_id).note, sample.note)
        self.assertEqual(loaded.root_folder().note, "Beamtime 2026")
        self.assertEqual(loaded.get_folder(empty.folder_id).note, "")

    def test_blank_folder_note_in_a_file_is_no_note(self) -> None:
        experiment = Experiment()
        folder = experiment.create_folder("Sample")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "blank.h5"
            save_experiment_hdf5(experiment, path)
            # As another tool might write it.
            with h5py.File(path, "a") as h5:
                h5["folders"][folder.folder_id].attrs["note"] = "  \n "
            loaded = load_experiment_hdf5(path)
        self.assertEqual(loaded.get_folder(folder.folder_id).note, "")

    def test_round_trip_preserves_tree_stacks_and_metadata(self) -> None:
        experiment = Experiment()
        notebook = experiment.add_notebook(
            "Beamtime analysis",
            "The contrast changes after normalization.",
        )
        experiment.metadata["GlobalDriftReference"] = {
            "point_physical": (1.25, 2.5),
            "axis_units": {"x": "um", "y": "um"},
        }
        experiment.metadata[SAVED_ROI_VIEW_METADATA_KEY] = {
            "x_range": (2.0, 4.0),
            "y_range": (5.0, 8.0),
            "axis_units": {"x": "um", "y": "um"},
        }
        analysis = experiment.create_folder("Analysis")
        aligned = experiment.create_folder(
            "Aligned",
            parent_id=analysis.folder_id,
        )
        experiment.set_current_folder(aligned.folder_id)

        raw_data = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
        raw_array = xr.DataArray(
            raw_data,
            dims=("z", "y", "x"),
            coords={
                "z": xr.DataArray(
                    [10.0, 20.0],
                    dims=("z",),
                    attrs={"long_name": "energy", "units": "eV"},
                ),
                "y": xr.DataArray(
                    [1.0, 2.0, 3.0],
                    dims=("y",),
                    attrs={"long_name": "height", "units": "um"},
                ),
                "x": xr.DataArray(
                    [-2.0, -1.0, 0.0, 1.0],
                    dims=("x",),
                    attrs={"long_name": "position", "units": "um"},
                ),
            },
            attrs={
                "LoadedData": [
                    (0, "/data/run/frame_0.dat"),
                    (1, "/data/run/frame_1.dat"),
                ],
                "raw_bytes": b"\x01\x02\x03",
                "calibration": np.array([1.5, 2.5], dtype=np.float64),
            },
            name="intensity",
        )
        item = experiment.add_stack(
            ImageStack.from_xarray(
                raw_array,
                name="run",
                source_path="/data/run",
            )
        )
        item.metadata[USER_NOTE_METADATA_KEY] = {
            "text": "Check the bright feature near the edge.",
            "created_utc": "2026-06-15T08:00:00+00:00",
            "modified_utc": "2026-06-15T08:05:00+00:00",
        }
        item.added_utc = "2026-01-02T03:04:05+00:00"

        processed_array = raw_array.copy(deep=True)
        processed_array.data = raw_data + 100.0
        processed_array.attrs["alignment_shifts"] = np.array(
            [[0.0, 0.0], [1.25, -0.5]],
            dtype=np.float64,
        )
        processed = ImageStack.from_xarray(
            processed_array,
            name="run [aligned]",
            source_path="/data/run",
        )
        experiment.update_stack(item.item_id, processed)
        experiment.rename_item(item.item_id, "renamed run")
        item.kind = "processed"

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "session.h5"
            save_experiment_hdf5(experiment, path)
            restored = load_experiment_hdf5(path)

            with h5py.File(path, "r") as h5:
                self.assertEqual(h5.attrs["pyathina_format"], PROJECT_FORMAT)
                self.assertIn("folders", h5)
                self.assertIn("datasets", h5)
                self.assertIn("Notebooks", h5)
                self.assertIn(notebook.notebook_id, h5["Notebooks"])

        self.assertEqual(restored.current_folder_id, aligned.folder_id)
        self.assertEqual(
            restored.metadata["GlobalDriftReference"],
            {
                "point_physical": (1.25, 2.5),
                "axis_units": {"x": "um", "y": "um"},
            },
        )
        self.assertEqual(
            restored.metadata[SAVED_ROI_VIEW_METADATA_KEY],
            {
                "x_range": (2.0, 4.0),
                "y_range": (5.0, 8.0),
                "axis_units": {"x": "um", "y": "um"},
            },
        )
        restored_item = restored.get(item.item_id)
        self.assertIsNotNone(restored_item)
        self.assertEqual(restored_item.parent_id, aligned.folder_id)
        self.assertEqual(restored_item.name, "renamed run")
        self.assertEqual(restored_item.kind, "processed")
        self.assertEqual(
            restored_item.metadata[USER_NOTE_METADATA_KEY]["text"],
            "Check the bright feature near the edge.",
        )
        restored_notebook = restored.get_notebook(notebook.notebook_id)
        self.assertIsNotNone(restored_notebook)
        self.assertEqual(restored_notebook.title, "Beamtime analysis")
        self.assertEqual(
            restored_notebook.text,
            "The contrast changes after normalization.",
        )
        self.assertEqual(
            restored_item.added_utc,
            "2026-01-02T03:04:05+00:00",
        )
        np.testing.assert_array_equal(restored_item.stack.data, raw_data + 100.0)
        np.testing.assert_array_equal(restored_item.original_stack.data, raw_data)
        np.testing.assert_allclose(restored_item.stack.z_coords, [10.0, 20.0])
        self.assertEqual(restored_item.stack.axis_label("z"), "energy (eV)")
        self.assertEqual(
            restored_item.stack.data_array.attrs["LoadedData"],
            [
                (0, "/data/run/frame_0.dat"),
                (1, "/data/run/frame_1.dat"),
            ],
        )
        self.assertEqual(
            restored_item.stack.data_array.attrs["raw_bytes"],
            b"\x01\x02\x03",
        )
        np.testing.assert_allclose(
            restored_item.stack.data_array.attrs["calibration"],
            [1.5, 2.5],
        )
        np.testing.assert_allclose(
            restored_item.stack.data_array.attrs["alignment_shifts"],
            [[0.0, 0.0], [1.25, -0.5]],
        )
        self.assertEqual(restored_item.stack.source_path, "/data/run")

    def test_backup_and_copy_round_trip_without_touching_source(self) -> None:
        original = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        with tempfile.TemporaryDirectory() as directory:
            source_path = Path(directory) / "source.npy"
            project_path = Path(directory) / "backup_project.h5"
            np.save(source_path, original)

            experiment = Experiment()
            source = experiment.add_stack(load_stack_auto(source_path))
            backup = experiment.create_backup(source.item_id)
            copied = experiment.make_copy(source.item_id)
            source.stack.data[:] = -3.0
            save_experiment_hdf5(experiment, project_path)

            restored = load_experiment_hdf5(project_path)
            restored_source = restored.get(source.item_id)
            restored_backup = restored.get(backup.item_id)
            restored_copy = restored.get(copied.item_id)

            self.assertIs(
                restored.backup_for(restored_source.item_id),
                restored_backup,
            )
            restored.restore_from_backup(restored_source.item_id)
            np.testing.assert_array_equal(restored_source.stack.data, original)
            np.testing.assert_array_equal(restored_copy.stack.data, original)
            self.assertIsNone(restored.get(restored_backup.item_id))
            self.assertIsNone(restored.backup_for(restored_source.item_id))
            np.testing.assert_array_equal(np.load(source_path), original)


if __name__ == "__main__":
    unittest.main()
