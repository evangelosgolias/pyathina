"""Faults found in the eleventh search for bugs (23 December 2026), hunter EJ:
data files and experiment files."""

from __future__ import annotations

import os
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import h5py
import numpy as np
import tifffile
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest

from pyathina import io as pyathina_io
from pyathina.experiment import BACKUP_METADATA_KEY, Experiment
from pyathina.experiment_dialogs import CleanupExperimentDialog
from pyathina.hdf5_profile_dialog import HDF5ImportProfileDialog
from pyathina.igor_io import load_browsable_experiment, load_ibw
from pyathina.io import IMPORT_NOTE_KEY, find_files_matching, load_stack_from_dat, load_stack_from_h5
from pyathina.models import ImageStack
from pyathina.project_io import load_experiment_hdf5, save_experiment_hdf5
from pyathina.text_spectra import read_text_spectra
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose
from tests.test_elmitec import _file_header, _image_header


class FolderCase(unittest.TestCase):
    """A folder of its own for each test."""

    def setUp(self) -> None:
        super().setUp()
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.folder = Path(holder.name)


def with_backup(raw: np.ndarray) -> tuple[Experiment, str, str]:
    """A dataset A, twice as bright as its backup A_undo, and both ids."""
    experiment = Experiment()
    item = experiment.add_stack(ImageStack(raw, name="A"), name="A")
    backup = experiment.create_backup(item.item_id)
    experiment.update_stack(item.item_id, ImageStack(raw * 2, name="A"), update_name=False)
    return experiment, item.item_id, backup.item_id


class LoneBackupTests(FolderCase, MainWindowTestCase):
    """A backup without its dataset could be neither renamed, copied,
    processed nor restored."""

    RAW = np.random.default_rng(1).normal(size=(2, 40, 50)).astype(np.float32)

    def test_a_backup_copied_alone_from_another_experiment(self) -> None:
        other, _item, backup = with_backup(self.RAW)
        path = save_experiment_hdf5(other, self.folder / "other.h5")
        here = self.window.experiment
        self.window.import_experiment_nodes(
            {"source_path": str(path), "nodes": [{"type": "dataset", "id": backup, "path": "root/A_undo"}]},
            here.root_folder_id,
        )
        [copied] = here.items()
        self.assertEqual((copied.name, copied.kind), ("A_undo", "loaded"))
        self.assertNotIn(BACKUP_METADATA_KEY, copied.metadata)
        self.assertNotIn(BACKUP_METADATA_KEY, copied.original_stack.data_array.attrs)
        self.assertEqual(here.rename_item(copied.item_id, "raw").name, "raw")
        np.testing.assert_array_equal(copied.stack.data, self.RAW)

    def test_a_backup_copied_with_its_dataset_stays_one(self) -> None:
        other, item, backup = with_backup(self.RAW)
        path = save_experiment_hdf5(other, self.folder / "other.h5")
        here = self.window.experiment
        self.window.import_experiment_nodes(
            {"source_path": str(path), "nodes": [{"type": "dataset", "id": one} for one in (item, backup)]},
            here.root_folder_id,
        )
        copied = next(one for one in here.items() if one.name == "A")
        self.assertEqual(here.backup_for(copied.item_id).name, "A_undo")

    def test_backups_of_datasets_that_get_each_others_names(self) -> None:
        # scan and scan_0, both processed, copied to where a scan is: they
        # become scan_0 and scan_0_0, and the first one lost its backup.
        other = Experiment()
        for number, name in enumerate(("scan", "scan_0"), start=1):
            item = other.add_stack(ImageStack(self.RAW + number, name=name), name=name)
            other.create_backup(item.item_id)
            other.update_stack(item.item_id, ImageStack(self.RAW * 0, name=name), update_name=False)
        path = save_experiment_hdf5(other, self.folder / "other.h5")
        here = self.window.experiment
        here.add_stack(ImageStack(self.RAW, name="scan"), name="scan")
        self.window.import_experiment_nodes(
            {"source_path": str(path), "nodes": [{"type": "folder", "id": other.root_folder_id}]},
            here.root_folder_id,
        )
        for number, name in enumerate(("scan_0", "scan_0_0"), start=1):
            copied = next(item for item in here.items() if item.name == name)
            backup = here.backup_for(copied.item_id)
            self.assertIsNotNone(backup, name)
            np.testing.assert_array_equal(backup.stack.data, self.RAW + number)

    def test_the_backup_of_a_dataset_that_is_damaged(self) -> None:
        experiment, item, _backup = with_backup(self.RAW)
        path = save_experiment_hdf5(experiment, self.folder / "work.h5")
        with h5py.File(path) as h5:
            place = h5[f"datasets/{item}/current/data"].id.get_chunk_info(0)
        with open(path, "r+b") as handle:
            handle.seek(place.byte_offset + place.size // 2)
            handle.write(b"\xff" * 64)
        unread: list[dict[str, str]] = []
        read = load_experiment_hdf5(path, unread=unread)
        self.assertEqual([entry["path"] for entry in unread], ["root/A"])
        [left] = read.items()
        self.assertEqual((left.name, left.kind), ("A_undo", "loaded"))
        self.assertTrue(read.make_copy(left.item_id).is_image)


class TextFileTests(FolderCase):
    def read(self, text: str):
        """(x, its name and unit) and the other columns of a text file."""
        path = self.folder / "scan.csv"
        path.write_text(text, encoding="utf-8")
        spectra = read_text_spectra(path)
        return (
            (spectra.x.tolist(), spectra.x_name, spectra.x_units),
            [(name, unit, values.tolist()) for name, unit, values in spectra.columns],
        )

    def test_micrometres_and_microseconds_after_a_slash(self) -> None:
        # As typed on a keyboard (µ), and a Greek μ.
        for micro in "\u00b5\u03bc":
            x, columns = self.read(f"d/{micro}m\tt/{micro}s\n1\t2\n3\t4\n")
            self.assertEqual(x, ([1.0, 3.0], "d", f"{micro}m"))
            self.assertEqual(columns, [("t", f"{micro}s", [2.0, 4.0])])

    def test_a_sheet_whose_first_column_is_empty(self) -> None:
        energies = ([700.0, 700.5], "Energy", "eV")
        for text in (
            "\tEnergy (eV)\tTEY\n\t700.0\t1.5\n\t700.5\t1.6\n",
            ",Energy (eV),TEY\n,700.0,1.5\n,700.5,1.6\n",
            "no,Energy (eV),TEY,\n,700.0,1.5,\n,700.5,1.6,\n",
        ):
            self.assertEqual(self.read(text), (energies, [("TEY", "", [1.5, 1.6])]))

    def test_the_names_beside_a_channel_without_values(self) -> None:
        self.assertEqual(
            self.read("Energy (eV),TEY,FY\n700.0,1.5,\n700.5,1.6,\n"),
            (([700.0, 700.5], "Energy", "eV"), [("TEY", "", [1.5, 1.6])]),
        )


class ExperimentFileTests(FolderCase):
    def saved_and_opened(self, experiment: Experiment) -> Experiment:
        return load_experiment_hdf5(save_experiment_hdf5(experiment, self.folder / "work.h5"))

    def test_metadata_with_a_key_that_the_file_uses_itself(self) -> None:
        # An HDF5 file's attribute "__type__": the experiment did not open.
        experiment = Experiment()
        stack = ImageStack(np.ones((1, 3, 4), dtype=np.float32), name="img")
        kept = {"__type__": "tuple", "value": 5, "inner": {"__type__": "ndarray"}}
        stack.data_array.attrs["h5_dataset_attrs"] = dict(kept)
        experiment.add_stack(stack, name="img")
        [item] = self.saved_and_opened(experiment).items()
        self.assertEqual(item.metadata["h5_dataset_attrs"], kept)


def old_igor_wave(version: int, values: list[float], order: str, picture: int) -> bytes:
    """An Igor binary wave of version 2 or 3, after Igor Technical Note 003:
    700, 700.5, … eV, volts. ``picture`` goes into the field pictSize
    ("Reserved. Write zero. Ignore on read")."""
    note = b"a note"
    wave = bytearray(110)  # WaveHeader2, the values and 16 bytes of padding
    struct.pack_into(f"{order}h", wave, 0, 2)  # NT_FP32
    wave[6:9], wave[34:35], wave[38:40] = b"old", b"V", b"eV"
    struct.pack_into(f"{order}l", wave, 42, len(values))
    struct.pack_into(f"{order}2d", wave, 48, 0.5, 700.0)
    wave += np.asarray(values, dtype=f"{order}f4").tobytes() + bytes(16)
    sizes = [len(wave), len(note), picture] if version == 2 else [len(wave), len(note), 0, picture]
    raw = bytearray(struct.pack(f"{order}h{len(sizes)}lh", version, *sizes, 0) + wave)
    first = 2 + 4 * len(sizes)  # where the checksum of both headers goes
    total = int(np.frombuffer(bytes(raw[: first + 2 + 110]), dtype=f"{order}i2").sum(dtype=np.int64))
    struct.pack_into(f"{order}H", raw, first, -total % 65536)
    return bytes(raw) + note


class WrongDataPathTests(FolderCase):
    def test_the_error_says_what_is_there(self) -> None:
        # They were "'Group' object has no attribute 'ndim'" and the like.
        path = self.folder / "scan.h5"
        with h5py.File(path, "w") as h5:
            h5["entry/data/images"] = np.ones((3, 4, 5), dtype=np.uint16)
            h5["entry/data/mask"] = np.eye(4, dtype=bool)
            h5["entry/data/energy"] = np.arange(3.0)
            h5["entry/title"] = "a title"
            h5["entry/nothing"] = h5py.Empty("f4")
        for wrong, said in {
            "/entry/data": "is a group, not a dataset",
            "/entry/data/energy": r"holds no images \(shape \(3,\), float64\)",
            "/entry/title": r"holds no images \(shape \(\), object\)",
            "/entry/nothing": r"holds no images \(shape None, float32\)",
        }.items():
            with self.assertRaisesRegex(ValueError, f"^{wrong} {said}"):
                load_stack_from_h5(path, import_profile={"data_path": wrong})
        mask = load_stack_from_h5(path, "/entry/data/mask")
        np.testing.assert_array_equal(mask.data[0], np.eye(4))


class GrowingVirtualDatasetTests(FolderCase):
    """A scan that can go on: its images are in files of their own, one for
    each detector, and the dataset over them has no end."""

    def scan(self, places: dict[str, tuple[int, int]]) -> Path:
        """For each file the place of its first image and the step to its
        next one; four images each, of 1 in the first file, 2 in the second."""
        def endless(shape, start, step):
            space = h5py.h5s.create_simple(shape, (h5py.h5s.UNLIMITED, 3, 5))
            space.select_hyperslab((start, 0, 0), (h5py.h5s.UNLIMITED, 1, 1), (step, 1, 1), (1, 3, 5))
            return space

        layout = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        for value, (name, (start, step)) in enumerate(places.items(), start=1):
            with h5py.File(self.folder / name, "w") as h5:
                h5.create_dataset("data", data=np.full((4, 3, 5), value, "f4"), maxshape=(None, 3, 5))
            layout.set_virtual(
                endless((8, 3, 5), start, step), name.encode(), b"data", endless((4, 3, 5), 0, 1)
            )
        path = self.folder / "scan.h5"
        with h5py.File(path, "w", libver="latest") as h5:
            h5py.h5d.create(
                h5.id, b"images", h5py.h5t.NATIVE_FLOAT,
                h5py.h5s.create_simple((8, 3, 5), (h5py.h5s.UNLIMITED, 3, 5)), layout,
            )
        return path

    def test_a_file_that_is_not_there(self) -> None:
        path = self.scan({"even.h5": (0, 2), "odd.h5": (1, 2)})
        whole = load_stack_from_h5(path)
        self.assertEqual(whole.data[:, 0, 0].tolist(), [1, 2] * 4)
        self.assertNotIn(IMPORT_NOTE_KEY, whole.data_array.attrs)
        (self.folder / "odd.h5").unlink()
        # (It was an error: "Unspecified error in H5Sget_select_npoints".)
        rest = load_stack_from_h5(path)
        self.assertEqual(rest.data[:, 0, 0].tolist(), [1, 0, 1, 0, 1, 0, 1])
        self.assertEqual(
            rest.data_array.attrs[IMPORT_NOTE_KEY],
            "scan.h5: 3 of 7 images are zeros, whole or in part: odd.h5 is not there or cannot be read",
        )

    def test_a_file_whose_images_would_come_last(self) -> None:
        endless = h5py.h5s.UNLIMITED
        with h5py.File(self.folder / "first.h5", "w") as h5:
            h5["data"] = np.ones((4, 3, 5), dtype=np.float32)
        layout = h5py.VirtualLayout(shape=(8, 3, 5), maxshape=(None, 3, 5), dtype="f4")
        layout[0:4] = h5py.VirtualSource("first.h5", "data", shape=(4, 3, 5))
        second = h5py.VirtualSource("second.h5", "data", shape=(4, 3, 5), maxshape=(None, 3, 5))
        layout[4:endless] = second[0:endless]
        with h5py.File(self.folder / "scan.h5", "w", libver="latest") as h5:
            h5.create_virtual_dataset("images", layout)
        rest = load_stack_from_h5(self.folder / "scan.h5")
        self.assertEqual(rest.data[:, 0, 0].tolist(), [1.0] * 4)
        self.assertEqual(
            rest.data_array.attrs[IMPORT_NOTE_KEY],
            "scan.h5: second.h5 is not there or cannot be read",
        )


class ExperimentBesideRawDataTests(FolderCase, MainWindowTestCase):
    """An athina experiment called after the run whose images it stands
    beside: its largest dataset became the last layers of their stack."""

    def setUp(self) -> None:
        super().setUp()
        for number in (1, 2, 3):
            image = np.full((8, 9), number, dtype=np.uint16)
            tifffile.imwrite(self.folder / f"Fe-0042-{number}.tif", image, photometric="minisblack")
        experiment = Experiment()
        experiment.add_stack(ImageStack(np.full((2, 8, 9), 99, dtype=np.float32), name="result"))
        save_experiment_hdf5(experiment, self.folder / "Fe-0042-result.h5")
        self.window.workspace.root_edit.setText(str(self.folder))

    def layers(self) -> list[float]:
        [item] = self.window.experiment.items()
        return item.stack.data[:, 0, 0].tolist()

    def test_load_files_by_name(self) -> None:
        self.window.load_pattern_stack_from_root("*-0042-*")
        self.assertEqual(self.layers(), [1.0, 2.0, 3.0])

    def test_load_id(self) -> None:
        with patch("pyathina.app_loading.QInputDialog.getText", return_value=("0042", True)):
            self.window.load_id_stack_from_root()
        self.assertEqual(self.layers(), [1.0, 2.0, 3.0])

    def test_other_hdf5_files_match(self) -> None:
        with h5py.File(self.folder / "Fe-0042-raw.h5", "w") as h5:
            h5["data"] = np.ones((8, 9), dtype=np.float32)
        self.assertEqual(
            [path.name for path in find_files_matching(self.folder, "0042")],
            ["Fe-0042-1.tif", "Fe-0042-2.tif", "Fe-0042-3.tif", "Fe-0042-raw.h5"],
        )


class NotImportedTests(FolderCase, MainWindowTestCase):
    def test_how_many_files_were_not_imported(self) -> None:
        # Five files of notes: two were named, and nothing said of the others.
        paths = [self.folder / f"notes_{number}.txt" for number in range(5)]
        for path in paths:
            path.write_text("only words\n", encoding="utf-8")
        self.window.load_workspace_paths([str(path) for path in paths])
        self.assertTrue(self.window.statusBar().currentMessage().endswith("; and 3 more"))
        image = self.folder / "image.tif"
        tifffile.imwrite(image, np.ones((8, 9), dtype=np.uint16), photometric="minisblack")
        self.window.load_workspace_paths([str(path) for path in (*paths, image)])
        said = self.window.statusBar().currentMessage()
        self.assertTrue(said.startswith("Added 1 dataset(s)") and said.endswith("; and 3 more"), said)
        self.window.load_workspace_paths([str(path) for path in (*paths[:2], image)])
        self.assertTrue(self.window.statusBar().currentMessage().endswith("numbers in columns"))


class ElmitecFileTests(FolderCase):
    def axes(self, fov: str) -> tuple[float, str]:
        """Where the x axis of an 11 × 11 image ends, for a field of view
        with this name."""
        path = self.folder / "image.dat"
        path.write_bytes(
            _file_header(width=11, height=11, images=1)
            + _image_header(start_voltage=10.0, fov_text=fov)
            + bytes(2 * 11 * 11)
        )
        stack = load_stack_from_dat(path)
        return float(stack.x_coords[-1]), stack.axis_units("x")

    def test_a_field_of_view_with_a_decimal_comma(self) -> None:
        for fov, end in {"2,5 \u00b5m": 2.5, "7,5um": 7.5, "0,5 mm": 500.0, "2.5 um": 2.5, "50 \u00b5m": 50.0}.items():
            value, unit = self.axes(fov)
            self.assertAlmostEqual(value, end, msg=fov)
            self.assertEqual(unit, "\u00b5m")
        # 1 nm or 1000 nm: not known.
        self.assertEqual(self.axes("1,000 nm"), (10.0, "px"))


class IgorFileTests(FolderCase):
    def test_an_old_wave_whose_picture_size_is_not_zero(self) -> None:
        path = self.folder / "old.ibw"
        for version in (2, 3):
            for order in "<>":
                path.write_bytes(old_igor_wave(version, [1.5, 2.5, 3.5], order, 4711))
                wave = load_ibw(path)
                self.assertEqual(wave.values.tolist(), [1.5, 2.5, 3.5])
                self.assertEqual(wave.x.values.tolist(), [700.0, 700.5, 701.0])
                self.assertEqual((wave.x.attrs["units"], wave.attrs["units"]), ("eV", "V"))
                # One that is cut off is still refused, by its note's size.
                path.write_bytes(old_igor_wave(version, [1.5] * 9, order, 0)[:-20])
                with self.assertRaisesRegex(ValueError, "larger than its file"):
                    load_ibw(path)

    def in_folders(self) -> tuple[Path, str, dict[str, float]]:
        """An experiment with the folders a and a/b and four images; a's id,
        and each image's value by its name."""
        experiment = Experiment()
        outer = experiment.create_folder("a")
        inner = experiment.create_folder("b", parent_id=outer.folder_id)
        values = {}
        for value, (name, folder) in enumerate(
            (("top", None), ("in a", outer), ("too in a", outer), ("in b", inner)), start=1
        ):
            stack = ImageStack(np.full((1, 3, 4), value, dtype=np.float32), name=name)
            experiment.add_stack(stack, name=name, parent_id=folder.folder_id if folder else None)
            values[name] = float(value)
        return save_experiment_hdf5(experiment, self.folder / "work.h5"), outer.folder_id, values

    def test_a_damaged_folder_takes_no_dataset_along(self) -> None:
        def no_name(h5, folder_id) -> None:
            del h5["folders"][folder_id].attrs["name"]

        def gone(h5, folder_id) -> None:
            del h5["folders"][folder_id]

        for damage in (no_name, gone):
            path, folder_id, values = self.in_folders()
            with h5py.File(path, "r+") as h5:
                damage(h5, folder_id)
            with self.assertRaises((KeyError, ValueError)):
                load_experiment_hdf5(path)  # (for Revert: all or nothing)
            unread: list[dict[str, str]] = []
            read = load_experiment_hdf5(path, unread=unread)
            self.assertEqual(len(unread), 1)
            self.assertEqual({item.name: float(item.stack.data.max()) for item in read.items()}, values)
            self.assertEqual(
                [read.item_path(item.item_id) for item in read.items()],
                ["root/top", "root/unread folder/in a", "root/unread folder/too in a", "root/unread folder/b/in b"],
            )

    def test_all_folders_lost(self) -> None:
        path, _folder_id, values = self.in_folders()
        with h5py.File(path, "r+") as h5:
            del h5["folders"]
        unread: list[dict[str, str]] = []
        read = load_experiment_hdf5(path, unread=unread)
        self.assertEqual([entry["path"] for entry in unread], ["the folders"])
        self.assertEqual({item.name: float(item.stack.data.max()) for item in read.items()}, values)
        self.assertEqual(
            [read.item_path(item.item_id) for item in read.items()],
            ["root/top", "root/unread folder/in a", "root/unread folder/too in a", "root/unread folder_1/in b"],
        )


class CleanUpDialogTests(MainWindowTestCase):
    def test_the_folder_of_a_dataset_with_slashes_in_its_name(self) -> None:
        # As every image from an HDF5 file is called.
        experiment = Experiment()
        folder = experiment.create_folder("Fe")
        entries = []
        for name, parent in (("scan.h5:/entry/data", folder.folder_id), ("plain", folder.folder_id), ("a/b", None)):
            item = experiment.add_stack(ImageStack(np.ones((1, 2, 2)), name=name), name=name, parent_id=parent)
            entries.append(
                {
                    "item_id": item.item_id, "name": item.name, "path": experiment.item_path(item.item_id),
                    "size_mb": 1.0, "shape": "1×2×2", "displayed": False,
                }
            )
        dialog = CleanupExperimentDialog(entries, 0.5)
        self.addCleanup(dispose, dialog)
        rows = [dialog.tree.topLevelItem(row) for row in range(3)]
        self.assertEqual(
            [(row.text(0), row.text(1)) for row in rows],
            [("scan.h5:/entry/data", "root/Fe"), ("plain", "root/Fe"), ("a/b", "root")],
        )


class ProfileDialogTests(FolderCase, MainWindowTestCase):
    def test_images_are_no_metadata(self) -> None:
        # A double-click on them in the file's tree, with the cursor in no
        # path field, puts them into the metadata table; as lists of numbers
        # a stack of 100 images took more memory than there is.
        sample = self.folder / "sample.h5"
        with h5py.File(sample, "w") as h5:
            h5["images"] = np.ones((3, 20, 30), dtype=np.uint16)
            h5["energy"] = np.array([700.0, 701.0, 702.0])
        dialog = HDF5ImportProfileDialog()
        self.addCleanup(dispose, dialog)
        dialog.load_sample_file(sample, guess=False)
        dialog.data_path.setText("/images")
        for row, path in enumerate(("/images", "/energy")):
            if row:
                dialog._add_metadata_row()
            dialog.metadata_table.item(row, 0).setText(path)
        with (
            patch("pyathina.io.METADATA_VALUES_MAX", 1000),
            patch("pyathina.hdf5_profile_dialog.METADATA_VALUES_MAX", 1000),
        ):
            dialog._update_preview()
            stack = load_stack_from_h5(sample, import_profile=dialog.profile())
        preview = dialog.preview.toPlainText().splitlines()
        self.assertIn("images: 1800 values are too many for metadata: left out", preview)
        mapped = stack.data_array.attrs["h5_mapped_metadata"]
        self.assertEqual({name: entry["value"] for name, entry in mapped.items()}, {"energy": [700.0, 701.0, 702.0]})

    def test_images_named_as_an_axis_are_not_read_for_it(self) -> None:
        sample = self.folder / "sample.h5"
        with h5py.File(sample, "w") as h5:
            h5["images"] = np.ones((3, 20, 30), dtype=np.uint16)
        profile = {"data_path": "/images", "axes": {"z": {"path": "/images", "units": "eV"}}}
        read = []
        real = pyathina_io._decode_h5_value
        with patch("pyathina.io._decode_h5_value", lambda value: read.append(np.size(value)) or real(value)):
            stack = load_stack_from_h5(sample, import_profile=profile)
        self.assertLess(max(read, default=0), 1800)
        self.assertEqual(stack.axis_units("z"), "index")
        self.assertEqual(
            stack.data_array.attrs["h5_axis_info"]["z"]["problem"], "/images does not give 3 values"
        )

    def test_a_preset_chosen_again_comes_back(self) -> None:
        # Open HDF5 file... fills the form with a guess, under the preset's
        # name; choosing the preset again changed nothing.
        sample = self.folder / "sample.h5"
        with h5py.File(sample, "w") as h5:
            h5["other/images"] = np.zeros((3, 8, 9), dtype=np.float32)
        dialog = HDF5ImportProfileDialog()
        self.addCleanup(dispose, dialog)
        dialog.profile_name.setText("Beamline")
        dialog.data_path.setText("/entry/data")
        dialog._save_current_profile()
        dialog.show()
        dialog.load_sample_file(sample)
        self.assertEqual(dialog.data_path.text(), "/other/images")
        presets = dialog.profile_combo
        self.assertEqual(presets.currentText(), "Beamline")
        presets.showPopup()
        QTest.keyClick(presets.view(), Qt.Key.Key_Return)
        self.app.processEvents()
        self.assertEqual(dialog.data_path.text(), "/entry/data")


class LinkedFileTests(FolderCase):
    """A beamline's master file links to files that were not copied along."""

    SAID = "master.h5: raw_2.h5, to which it links, is not there or cannot be read"

    def master(self, *there: str) -> Path:
        for name in there:
            with h5py.File(self.folder / name, "w") as h5:
                h5["data"] = np.ones((3, 4, 5), dtype=np.float32)
        path = self.folder / "master.h5"
        with h5py.File(path, "w") as h5:
            for name in ("raw_1.h5", "raw_2.h5"):
                h5[f"entry/{name[:-3]}"] = h5py.ExternalLink(name, "/data")
        return path

    def test_browse_names_the_file_that_is_not_there(self) -> None:
        browsed = load_browsable_experiment(self.master("raw_1.h5"))
        self.assertEqual([item.name for item in browsed.items()], ["raw_1"])
        self.assertEqual(browsed.metadata[IMPORT_NOTE_KEY], self.SAID)

    def test_so_does_a_load_that_chooses_the_images_itself(self) -> None:
        stack = load_stack_from_h5(self.master("raw_1.h5"))
        self.assertEqual(stack.data_array.attrs[IMPORT_NOTE_KEY], self.SAID)

    def test_with_all_files_there_nothing_is_said(self) -> None:
        path = self.master("raw_1.h5", "raw_2.h5")
        self.assertNotIn(IMPORT_NOTE_KEY, load_browsable_experiment(path).metadata)
        self.assertNotIn(IMPORT_NOTE_KEY, load_stack_from_h5(path).data_array.attrs)

    def test_with_none_of_them_the_error_says_why(self) -> None:
        path = self.master()
        for load in (load_browsable_experiment, load_stack_from_h5):
            with self.assertRaisesRegex(ValueError, "raw_1.h5 and 1 more, to which it links, are not there"):
                load(path)


if __name__ == "__main__":
    unittest.main()
