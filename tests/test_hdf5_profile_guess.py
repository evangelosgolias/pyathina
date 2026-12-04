from __future__ import annotations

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


class DialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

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
