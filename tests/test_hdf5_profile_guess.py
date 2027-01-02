from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import h5py
import numpy as np
from PyQt6.QtWidgets import QApplication

from pyathina.hdf5_profile_guess import guess_import_profile
from pyathina.io import load_stack_from_h5
from tests.qt_cleanup import dispose


def _write_nexus(path: Path) -> None:
    with h5py.File(path, "w") as h5:
        data = h5.create_group("entry/data")
        data.attrs["NX_class"] = "NXdata"
        data.attrs["signal"] = "counts"
        data.attrs["axes"] = ["energy", "y", "x"]
        data.create_dataset("counts", data=np.zeros((4, 5, 6)))
        data.create_dataset("energy", data=np.linspace(700, 710, 4)).attrs["units"] = "eV"
        data.create_dataset("y", data=np.arange(5.0)).attrs["units"] = "um"
        data.create_dataset("x", data=np.arange(6.0)).attrs["units"] = "um"
        h5.create_dataset("entry/instrument/temperature", data=80.0).attrs["units"] = "K"
        h5.create_dataset("entry/title", data=b"scan 12")


def _write_plain(path: Path) -> None:
    with h5py.File(path, "w") as h5:
        h5.create_dataset("/scan/detector/images", data=np.zeros((3, 8, 10)))
        h5.create_dataset("/scan/axes/photon_energy", data=[705.0, 706.0, 707.0]).attrs[
            "units"
        ] = "eV"
        h5.create_dataset("/scan/axes/sample_y", data=np.arange(8.0))
        h5.create_dataset("/scan/axes/sample_x", data=np.arange(10.0)).attrs["units"] = "mm"
        h5.create_dataset("/scan/meta/polarization", data=b"C+")
        h5.create_dataset("/scan/meta/exposure", data=0.5).attrs["units"] = "s"
        h5.create_dataset("/scan/meta/long_array", data=np.arange(100.0))


class GuessTests(unittest.TestCase):
    def setUp(self) -> None:
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self.dir = Path(self._dir.name)

    def test_nexus_signal_and_axes(self) -> None:
        path = self.dir / "nexus.h5"
        _write_nexus(path)
        guessed = guess_import_profile(path)
        self.assertEqual(guessed["data_path"], "/entry/data/counts")
        self.assertEqual(guessed["data_shape"], [4, 5, 6])
        self.assertEqual(guessed["axes"]["z"]["path"], "/entry/data/energy")
        self.assertEqual(guessed["axes"]["z"]["units"], "eV")
        self.assertEqual(guessed["axes"]["x"]["units"], "um")
        self.assertEqual(
            [entry["path"] for entry in guessed["metadata"]],
            ["/entry/instrument/temperature", "/entry/title"],
        )
        self.assertEqual(guessed["metadata"][0]["units"], "K")

    def test_nexus_axes_keep_their_dimensions(self) -> None:
        # "." is a dimension without an axis. Left out of the list, it gave
        # y the values of x, and z those of y in a cube.
        path = self.dir / "nexus.h5"
        for axes, expected in (
            ([".", "across", "along"], ("", "/entry/across", "/entry/along")),
            (["missing", "across", "along"], ("", "/entry/across", "/entry/along")),
            (["along", "across", "."], ("/entry/along", "/entry/across", "")),
        ):
            with h5py.File(path, "w") as h5:
                data = h5.create_group("entry")
                data.attrs.update({"NX_class": "NXdata", "signal": "counts", "axes": axes})
                data["counts"] = np.zeros((4, 4, 4))
                data["across"] = np.arange(4.0)
                data["along"] = np.arange(4.0) + 100
            with self.subTest(axes=axes):
                guessed = guess_import_profile(path)["axes"]
                self.assertEqual(
                    tuple(guessed[axis]["path"] for axis in ("z", "y", "x")), expected
                )

    def test_an_axis_that_a_profile_cannot_give_stays_empty(self) -> None:
        """Not a ring current of the right length in its place."""
        path = self.dir / "nexus.h5"
        for energies, scale, why in (
            (np.arange(5.0), None, "holds 5 values, the data 4 along z"),  # the edges of the bins
            (np.arange(4.0), 0.5, "has an offset or a factor"),
            (np.arange(4.0), 1.0, ""),
        ):
            with h5py.File(path, "w") as h5:
                data = h5.create_group("entry")
                data.attrs.update({"NX_class": "NXdata", "signal": "counts", "axes": ["energy", ".", "."]})
                data["counts"] = np.zeros((4, 5, 6))
                data["energy"] = energies
                data["ring_current"] = [300.1, 300.0, 299.8, 299.7]
                if scale is not None:
                    data["energy_scaling_factor"] = scale
                    data["counts_scaling_factor"] = scale
            with self.subTest(why=why):
                guessed = guess_import_profile(path)
                self.assertEqual(guessed["axes"]["z"]["path"], "" if why else "/entry/energy")
                self.assertIn(why, guessed["left_empty"].get("z", ""))
                self.assertEqual("data" in guessed["left_empty"], scale == 0.5)

    def test_nexus_group_of_the_images_not_of_a_counter(self) -> None:
        path = self.dir / "nexus.h5"
        _write_nexus(path)
        with h5py.File(path, "a") as h5:
            for name, signal in (("a_counter", np.arange(4.0)), ("a_total", 12.0)):
                group = h5.create_group(f"entry/{name}")
                group.attrs.update({"NX_class": "NXdata", "signal": "counts"})
                group["counts"] = signal
            group = h5.create_group("entry/a_lost")
            group.attrs.update({"NX_class": "NXdata", "signal": "counts"})
            group["counts"] = h5py.SoftLink("/nowhere")
        guessed = guess_import_profile(path)
        self.assertEqual(guessed["data_path"], "/entry/data/counts")
        self.assertEqual(guessed["axes"]["z"]["path"], "/entry/data/energy")

    def test_plain_file_uses_names_and_sizes(self) -> None:
        path = self.dir / "plain.h5"
        _write_plain(path)
        guessed = guess_import_profile(path)
        self.assertEqual(guessed["data_path"], "/scan/detector/images")
        self.assertEqual(guessed["axes"]["z"]["path"], "/scan/axes/photon_energy")
        self.assertEqual(guessed["axes"]["y"]["path"], "/scan/axes/sample_y")
        self.assertEqual(guessed["axes"]["x"]["path"], "/scan/axes/sample_x")
        self.assertEqual(guessed["axes"]["x"]["units"], "mm")
        metadata_paths = [entry["path"] for entry in guessed["metadata"]]
        self.assertIn("/scan/meta/polarization", metadata_paths)
        self.assertIn("/scan/meta/exposure", metadata_paths)
        # Long arrays are data, not metadata.
        self.assertNotIn("/scan/meta/long_array", metadata_paths)

    def test_ambiguous_unnamed_axes_are_left_empty(self) -> None:
        path = self.dir / "square.h5"
        with h5py.File(path, "w") as h5:
            h5.create_dataset("/data", data=np.zeros((6, 6)))
            h5.create_dataset("/a", data=np.arange(6.0))
            h5.create_dataset("/b", data=np.arange(6.0))
        guessed = guess_import_profile(path)
        self.assertEqual(guessed["axes"]["x"]["path"], "")
        self.assertEqual(guessed["axes"]["y"]["path"], "")

    def _guessed(self, shape: tuple[int, ...], **lists: int) -> dict[str, str]:
        path = self.dir / "lists.h5"
        with h5py.File(path, "w") as h5:
            h5["data"] = np.zeros(shape)
            for name, size in lists.items():
                h5[name] = np.arange(float(size))
        return {axis: found["path"] for axis, found in guess_import_profile(path)["axes"].items()}

    def test_a_list_that_names_an_axis_goes_to_no_other(self) -> None:
        # Of square images, y took the list "x": it was the first asked for.
        for lists, y, x in (
            ({"x": 6}, "", "/x"),
            ({"motor_x": 6}, "", "/motor_x"),
            ({"y": 6}, "/y", ""),
            ({"x": 6, "sample_x": 6}, "", "/x"),
            ({"samx": 6, "samy": 6}, "/samy", "/samx"),
            # Which of the two these belong to is not known.
            ({"histogram": 6}, "", ""),
            ({"intensity": 6}, "", ""),
            ({"exposure": 6, "energy_axis": 6}, "", ""),
        ):
            with self.subTest(lists=lists):
                self.assertEqual(
                    self._guessed((3, 6, 6), energy=3, **lists), {"z": "/energy", "y": y, "x": x}
                )
        # Of other images the size tells, as before.
        self.assertEqual(
            self._guessed((3, 5, 6), mono=3, samy=5, temperature=5, across=6),
            {"z": "/mono", "y": "/samy", "x": "/across"},
        )
        self.assertEqual(self._guessed((5, 6), energy=5, angle=6), {"z": "", "y": "/energy", "x": "/angle"})

    def test_the_axes_of_4d_data(self) -> None:
        # Nothing was guessed, though the file names all four.
        path = self.dir / "nexus4d.h5"
        with h5py.File(path, "w") as h5:
            data = h5.create_group("entry")
            data.attrs.update({"NX_class": "NXdata", "signal": "counts"})
            data.attrs["axes"] = ["delay", "energy", "y", "x"]
            data["counts"] = np.zeros((2, 3, 4, 5))
            data["delay"] = [10.0, 20.0]
            data["energy"] = [700.0, 701.0, 703.0]
            data["y"], data["x"] = np.arange(4) * 0.5, np.arange(5) * 0.5
            for name, unit in (("delay", "ps"), ("energy", "eV"), ("y", "um"), ("x", "um")):
                data[name].attrs["units"] = unit
        guessed = guess_import_profile(path)
        self.assertEqual(
            {axis: found["path"] for axis, found in guessed["axes"].items()},
            {"t": "/entry/delay", "z": "/entry/energy", "y": "/entry/y", "x": "/entry/x"},
        )
        stack = load_stack_from_h5(path, import_profile=guessed)
        self.assertEqual(
            [stack.axis_label(axis) for axis in ("t", "z", "y", "x")],
            ["delay (ps)", "energy (eV)", "y (um)", "x (um)"],
        )
        self.assertEqual(stack.data_array.t.values.tolist(), [10.0, 20.0])
        self.assertEqual(stack.z_coords.tolist(), [700.0, 701.0, 703.0])
        # And without NeXus, by their names.
        self.assertEqual(
            self._guessed((3, 3, 4, 5), time=3, energy=3, y=4, x=5),
            {"t": "/time", "z": "/energy", "y": "/y", "x": "/x"},
        )


class DialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_the_preview_says_which_axis_the_guess_left_empty(self) -> None:
        from pyathina.hdf5_profile_dialog import HDF5ImportProfileDialog

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "edges.nxs"
            with h5py.File(path, "w") as h5:
                data = h5.create_group("entry")
                data.attrs.update({"NX_class": "NXdata", "signal": "counts", "axes": ["energy", ".", "."]})
                data["counts"], data["energy"] = np.zeros((4, 5, 6)), np.arange(5.0)
            dialog = HDF5ImportProfileDialog()
            self.addCleanup(dispose, dialog)
            dialog.load_sample_file(path)
            self.assertEqual(dialog.axis_fields["z"][0].text(), "")
            said = "z axis: left empty, so numbered: /entry/energy holds 5 values, the data 4 along z"
            self.assertIn(said, dialog.preview.toPlainText())
            self.assertNotIn("left_empty", dialog.profile())
            dialog.axis_fields["z"][0].setText("/entry/energy")
            dialog._update_preview()
            self.assertNotIn(said, dialog.preview.toPlainText())
            dialog._apply_profile({"name": "of mine"})
            dialog._update_preview()
            self.assertNotIn("Without a profile", dialog.preview.toPlainText())

    def test_open_hdf5_file_fills_the_form_and_metadata(self) -> None:
        from pyathina.hdf5_profile_dialog import HDF5ImportProfileDialog

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plain.h5"
            _write_plain(path)
            dialog = HDF5ImportProfileDialog()
            self.addCleanup(dispose, dialog)
            with patch(
                "pyathina.hdf5_profile_dialog.QFileDialog.getOpenFileName",
                return_value=(str(path), ""),
            ):
                dialog.btn_open_sample.click()

            self.assertEqual(dialog.data_path.text(), "/scan/detector/images")
            self.assertEqual(dialog.profile_name.text(), "plain")
            z_path, z_label, z_units = dialog.axis_fields["z"]
            self.assertEqual(z_path.text(), "/scan/axes/photon_energy")
            self.assertEqual(z_units.text(), "eV")
            rows = [
                dialog._table_text(row, 0)
                for row in range(dialog.metadata_table.rowCount())
            ]
            self.assertIn("/scan/meta/exposure", rows)
            self.assertEqual(dialog.tree.topLevelItem(0).text(0), "/")
            # Everything stays editable and ends up in the saved profile.
            dialog.metadata_table.item(rows.index("/scan/meta/exposure"), 1).setText(
                "Exposure"
            )
            profile = dialog.profile()
            self.assertEqual(profile["data_path"], "/scan/detector/images")
            self.assertIn(
                {"path": "/scan/meta/exposure", "label": "Exposure", "units": "s"},
                profile["metadata"],
            )


    def test_an_empty_units_field_shows_the_unit_of_the_file(self) -> None:
        from pyathina.hdf5_profile_dialog import HDF5ImportProfileDialog

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plain.h5"
            _write_plain(path)
            dialog = HDF5ImportProfileDialog(path)
            self.addCleanup(dispose, dialog)
            dialog.data_path.setText("/scan/detector/images")
            for axis, name in (("z", "photon_energy"), ("x", "sample_x")):
                dialog.axis_fields[axis][0].setText(f"/scan/axes/{name}")
                dialog.axis_fields[axis][2].clear()
            dialog.axis_fields["y"][0].clear()
            dialog._update_preview()
            shown = {axis: fields[2].placeholderText() for axis, fields in dialog.axis_fields.items()}
            self.assertEqual(shown, {"t": "index", "z": "eV", "y": "px", "x": "mm"})
            stack = load_stack_from_h5(path, import_profile=dialog.profile())
            self.assertEqual([stack.axis_units(axis) for axis in "zyx"], ["eV", "px", "mm"])

    def test_linked_datasets_are_named_by_their_path_in_this_file(self) -> None:
        from pyathina.hdf5_profile_dialog import HDF5ImportProfileDialog

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "master.h5"
            with h5py.File(Path(directory) / "data.h5", "w") as h5:
                h5["raw/frames"] = np.zeros((3, 4, 5))
                h5["raw/mono"] = [700.0, 701.0, 702.0]
            with h5py.File(path, "w") as h5:
                data = h5.create_group("entry")
                data.attrs.update({"NX_class": "NXdata", "signal": "images"})
                data.attrs["axes"] = ["energy"]
                data["images"] = h5py.ExternalLink("data.h5", "/raw/frames")
                data["energy"] = h5py.ExternalLink("data.h5", "/raw/mono")
                data["up"] = h5py.SoftLink("/")
            profile = guess_import_profile(path)
            self.assertEqual(profile["data_path"], "/entry/images")
            self.assertEqual(profile["axes"]["z"]["path"], "/entry/energy")
            stack = load_stack_from_h5(path, import_profile=profile)
            self.assertEqual(stack.z_coords.tolist(), [700.0, 701.0, 702.0])

            dialog = HDF5ImportProfileDialog(path)
            self.addCleanup(dispose, dialog)
            entry = dialog.tree.topLevelItem(0).child(0)
            paths = [entry.child(row).text(3) for row in range(entry.childCount())]
            self.assertEqual(paths, ["/entry/energy", "/entry/images", "/entry/up"])

    def test_a_value_that_was_never_written_is_not_shown_as_zero(self) -> None:
        from pyathina.hdf5_profile_dialog import HDF5ImportProfileDialog

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scan_014.h5"
            with h5py.File(path, "w") as h5:
                h5["entry/images"] = np.ones((3, 4, 5))
                h5.create_dataset("entry/temperature", (), "f8").attrs["units"] = "K"
                h5["entry/zero"] = 0.0
            dialog = HDF5ImportProfileDialog(path)
            self.addCleanup(dispose, dialog)
            entry = dialog.tree.topLevelItem(0).child(0)
            rows = [[entry.child(row).text(column) for column in range(4)] for row in range(entry.childCount())]
            self.assertIn("never written", " ".join(rows[1]))
            self.assertNotIn("never written", " ".join(rows[2]))
            row = dialog.metadata_table.rowCount()
            dialog._add_metadata_row("/entry/temperature", "Temperature", "K")
            self.assertEqual(dialog.metadata_table.rowCount(), row + 1)
            dialog._update_preview()
            self.assertIn("Temperature: never written\n", dialog.preview.toPlainText() + "\n")

    def test_reopening_with_an_active_profile_fills_the_form(self) -> None:
        from pyathina.hdf5_profile_dialog import HDF5ImportProfileDialog

        first = HDF5ImportProfileDialog()
        self.addCleanup(dispose, first)
        first.profile_name.setText("Beamline A")
        first.data_path.setText("/entry/data/counts")
        first._set_current_profile_active()

        # Opening the dialog again used to fail with an AttributeError.
        again = HDF5ImportProfileDialog()
        self.addCleanup(dispose, again)
        self.assertEqual(again.profile_combo.currentText(), "Beamline A")
        self.assertEqual(again.profile_name.text(), "Beamline A")
        self.assertEqual(again.data_path.text(), "/entry/data/counts")
        again._clear_active_profile()


    def test_ok_keeps_a_saved_profile_that_a_guess_would_replace(self) -> None:
        # Another beamline's file opened with a profile active: OK saved
        # the guess under the name in the form, the active profile's.
        from PyQt6.QtWidgets import QDialog, QMessageBox

        from pyathina.hdf5_profile_dialog import HDF5ImportProfileDialog

        def stored(name: str) -> dict:
            profiles = {profile["name"]: profile for profile in dialog._load_profiles()}
            return profiles.get(name, {})

        dialog = HDF5ImportProfileDialog()
        self.addCleanup(dispose, dialog)
        dialog.profile_name.setText("MAXPEEM")
        dialog.data_path.setText("/entry/tvips/data")
        dialog._set_current_profile_active()
        self.addCleanup(dialog._clear_active_profile)
        mine = stored("MAXPEEM")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "other.h5"
            _write_plain(path)
            dialog.load_sample_file(path)
            self.assertEqual(dialog.profile_name.text(), "MAXPEEM")
            with patch.object(
                QMessageBox, "question", return_value=QMessageBox.StandardButton.Cancel
            ) as question:
                dialog.accept()
                self.assertIn("MAXPEEM", question.call_args.args[2])
                self.assertIn("other.h5", question.call_args.args[2])
                self.assertNotEqual(dialog.result(), QDialog.DialogCode.Accepted)
                self.assertEqual(stored("MAXPEEM"), mine)

                question.reset_mock()
                dialog.profile_name.setText("Other beamline")  # no question
                dialog.accept()
                question.assert_not_called()
            self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
            self.assertEqual(stored("MAXPEEM"), mine)
            self.assertEqual(stored("Other beamline")["data_path"], "/scan/detector/images")

            # A profile changed by hand is saved as before, and a guess
            # when the user says so.
            dialog.profile_combo.setCurrentText("MAXPEEM")
            dialog.data_path.setText("/entry/tvips/images")
            with patch.object(QMessageBox, "question") as question:
                dialog.accept()
                question.assert_not_called()
            self.assertEqual(stored("MAXPEEM")["data_path"], "/entry/tvips/images")
            dialog.load_sample_file(path)
            with patch.object(
                QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes
            ):
                dialog.accept()
            self.assertEqual(stored("MAXPEEM")["data_path"], "/scan/detector/images")

    def test_set_active_uses_what_the_form_shows(self) -> None:
        # Import went on with the profile stored under the name before.
        from PyQt6.QtWidgets import QMessageBox

        from pyathina.hdf5_profile_dialog import HDF5ImportProfileDialog

        dialog = HDF5ImportProfileDialog()
        self.addCleanup(dispose, dialog)
        dialog.profile_name.setText("Beam A")
        dialog.data_path.setText("/entry/raw")
        dialog._save_current_profile()
        dialog.data_path.setText("/entry/data")
        dialog.axis_fields["z"][0].setText("/entry/energy")
        dialog._set_current_profile_active()
        self.addCleanup(dialog._clear_active_profile)
        dialog.reject()
        active = HDF5ImportProfileDialog.active_profile()
        self.assertEqual(active["data_path"], "/entry/data")
        self.assertEqual(active["axes"]["z"]["path"], "/entry/energy")
        # A guess that the user does not let replace it is not made active.
        dialog._clear_active_profile()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "other.h5"
            _write_plain(path)
            dialog.load_sample_file(path)
        with patch.object(
            QMessageBox, "question", return_value=QMessageBox.StandardButton.Cancel
        ):
            dialog._set_current_profile_active()
        self.assertEqual(HDF5ImportProfileDialog.active_profile_name(), "")
        self.assertEqual(dialog.active_label.text(), "Active profile: none")

    def test_a_profile_maps_the_chunk_axis(self) -> None:
        from pyathina.hdf5_profile_dialog import HDF5ImportProfileDialog

        axes = {
            "t": {"path": "/delays", "label": "delay", "units": "ps"},
            "z": {"path": "/mono", "label": "energy", "units": "eV"},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "movie.h5"
            with h5py.File(path, "w") as h5:
                h5["movie"] = np.zeros((3, 2, 4, 5))
                h5["delays"] = [-1.5, 0.0, 7.5]
                h5["mono"] = [706.0, 707.0]
            profile_file = Path(directory) / "profile.json"
            profile_file.write_text(
                json.dumps({"name": "Pump probe", "data_path": "/movie", "axes": axes}),
                encoding="utf-8",
            )
            dialog = HDF5ImportProfileDialog()
            self.addCleanup(dispose, dialog)
            with patch(
                "pyathina.hdf5_profile_dialog.QFileDialog.getOpenFileName",
                return_value=(str(profile_file), ""),
            ):
                dialog.btn_load_profile.click()
            self.assertEqual(
                [edit.text() for edit in dialog.axis_fields["t"]], ["/delays", "delay", "ps"]
            )
            stack = load_stack_from_h5(path, import_profile=dialog.profile())
            self.assertEqual(stack.t_coords.tolist(), [-1.5, 0.0, 7.5])
            self.assertEqual(stack.axis_label("t"), "delay (ps)")
            self.assertEqual(stack.z_coords.tolist(), [706.0, 707.0])

    def test_delete_profile_asks_first_and_clears_active(self) -> None:
        from PyQt6.QtWidgets import QMessageBox

        from pyathina.hdf5_profile_dialog import HDF5ImportProfileDialog

        dialog = HDF5ImportProfileDialog()
        self.addCleanup(dispose, dialog)
        dialog.profile_name.setText("To delete")
        dialog._set_current_profile_active()
        self.assertEqual(dialog.profile_combo.currentText(), "To delete")

        with patch.object(
            QMessageBox, "question", return_value=QMessageBox.StandardButton.Cancel
        ):
            dialog.btn_delete_profile.click()
        self.assertNotEqual(dialog.profile_combo.findText("To delete"), -1)

        with patch.object(
            QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes
        ) as question:
            dialog.btn_delete_profile.click()
        question.assert_called_once()
        self.assertEqual(dialog.profile_combo.findText("To delete"), -1)
        self.assertEqual(dialog.profile_combo.currentText(), "New profile")
        self.assertEqual(HDF5ImportProfileDialog.active_profile_name(), "")
        self.assertEqual(dialog.active_label.text(), "Active profile: none")
        self.assertFalse(hasattr(dialog, "preview_button"))
        # OK saves the form under its name: it brought the profile back.
        dialog.accept()
        self.assertNotIn("To delete", [profile["name"] for profile in dialog._load_profiles()])

    def test_a_profile_named_anew_outlives_the_one_deleted(self) -> None:
        from PyQt6.QtWidgets import QMessageBox

        from pyathina.hdf5_profile_dialog import HDF5ImportProfileDialog

        dialog = HDF5ImportProfileDialog()
        self.addCleanup(dispose, dialog)
        dialog.profile_name.setText("Old")
        dialog._save_current_profile()
        dialog.profile_name.setText("New")
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            dialog.btn_delete_profile.click()
        dialog.accept()
        names = [profile["name"] for profile in dialog._load_profiles()]
        self.assertIn("New", names)
        self.assertNotIn("Old", names)

    def test_a_double_click_fills_the_path_field_with_the_cursor(self) -> None:
        from PyQt6.QtCore import Qt
        from PyQt6.QtTest import QTest

        from pyathina.hdf5_profile_dialog import HDF5ImportProfileDialog

        def double_click(name: str) -> None:
            entry = dialog.tree.findItems(name, Qt.MatchFlag.MatchRecursive)[0]
            dialog.tree.scrollToItem(entry)
            position = dialog.tree.visualItemRect(entry).center()
            for press in (QTest.mouseClick, QTest.mouseDClick):
                press(dialog.tree.viewport(), Qt.MouseButton.LeftButton, pos=position)

        def click(widget) -> None:
            QTest.mouseClick(widget, Qt.MouseButton.LeftButton)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scan.h5"
            with h5py.File(path, "w") as h5:
                h5["images"] = np.zeros((3, 4, 5))
                h5["energy"] = np.arange(3.0)
                h5["current"] = np.arange(3.0)
            dialog = HDF5ImportProfileDialog(path)
            self.addCleanup(dispose, dialog)
            dialog.show()
            QTest.qWaitForWindowExposed(dialog)
            z_path, _label, z_units = dialog.axis_fields["z"]
            click(z_path)
            double_click("current")
            self.assertEqual(z_path.text(), "/current")
            double_click("energy")  # another one, in the same field
            self.assertEqual(z_path.text(), "/energy")
            click(dialog.data_path)
            double_click("images")
            self.assertEqual((dialog.data_path.text(), z_path.text()), ("/images", "/energy"))
            self.assertEqual(dialog.profile()["metadata"], [])
            # With the cursor elsewhere it is metadata, as before.
            click(z_units)
            double_click("current")
            self.assertEqual(z_units.text(), "")
            self.assertEqual([entry["path"] for entry in dialog.profile()["metadata"]], ["/current"])

    def test_the_preview_says_which_axes_load_numbers(self) -> None:
        # Positions for every pixel, or written as text, counted as enough
        # values in the preview; Load numbered the axis (2026-12-22).
        from pyathina.hdf5_profile_dialog import HDF5ImportProfileDialog

        x = 5.0 + 0.5 * np.arange(6)
        axes = {
            "list": (x, True), "column": (x[:, None], True), "longer": (np.append(x, 9.0), True),
            "short": (x[:4], False), "map": (np.broadcast_to(x, (4, 6)), False),
            "text": (np.array([f"{value} um" for value in x], dtype="S8"), False),
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scan.h5"
            with h5py.File(path, "w") as h5:
                h5["images"] = np.zeros((3, 4, 6))
                for name, (values, _used) in axes.items():
                    h5[name] = values
            dialog = HDF5ImportProfileDialog(path)
            self.addCleanup(dispose, dialog)
            dialog.profile_name.setText("scan")
            dialog.data_path.setText("/images")
            for name, (_values, used) in axes.items():
                with self.subTest(name):
                    dialog.axis_fields["x"][0].setText(f"/{name}")
                    dialog._update_preview()
                    line, = (
                        line for line in dialog.preview.toPlainText().splitlines() if line.startswith("x axis")
                    )
                    self.assertEqual("numbered instead" not in line, used, line)
                    loaded = load_stack_from_h5(path, import_profile=dialog.profile())
                    np.testing.assert_allclose(loaded.x_coords, x if used else np.arange(6.0))

    def test_clear_active_resets_preset_and_preview_follows_edits(self) -> None:
        from PyQt6.QtTest import QTest

        from pyathina.hdf5_profile_dialog import HDF5ImportProfileDialog

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plain.h5"
            _write_plain(path)
            dialog = HDF5ImportProfileDialog()
            self.addCleanup(dispose, dialog)
            dialog.load_sample_file(path)
            dialog.profile_name.setText("Live")
            dialog._set_current_profile_active()

            dialog._clear_active_profile()
            self.assertEqual(dialog.profile_combo.currentText(), "New profile")
            self.assertEqual(dialog.profile_name.text(), "Live")  # form kept

            dialog.data_path.setText("/missing/path")
            QTest.qWait(300)
            self.assertIn("Data path not found", dialog.preview.toPlainText())
            dialog.data_path.setText("/scan/detector/images")
            QTest.qWait(300)
            self.assertIn("shape=(3, 8, 10)", dialog.preview.toPlainText())


if __name__ == "__main__":
    unittest.main()
