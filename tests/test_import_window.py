"""Tests of the Import window, through the main window."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import h5py
import numpy as np
import tifffile
import xarray as xr
from PyQt6.QtCore import QItemSelectionModel, QMimeData, QModelIndex, QPointF, Qt, QTimer
from PyQt6.QtGui import QDropEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialog, QMessageBox, QProgressDialog, QPushButton

from pyathina.experiment import (
    COPY_METADATA_KEY,
    STACKED_IMAGE_SOURCES_METADATA_KEY,
    Experiment,
)
from pyathina.hdf5_profile_dialog import HDF5ImportProfileDialog
from pyathina.io import load_stacks_from_files, reading_error
from pyathina.models import ImageStack
from pyathina.project_io import save_experiment_hdf5
from pyathina.settings import app_settings
from pyathina.workspace import ExperimentSourceTree
from tests.main_window_case import MainWindowTestCase


class ImportWindowTests(MainWindowTestCase):
    """The Import window: the file list, loading files, stacks and patterns,
    HDF5 import profiles, Igor files, files a cloud drive keeps online only,
    and browsing and importing other experiments."""

    def test_loader_help_is_tooltip_not_large_visible_text(self) -> None:
        workspace = self.window.workspace

        self.assertFalse(workspace.loader_help_text.isVisible())
        self.assertIn("Load:", workspace.loader_page.toolTip())
        self.assertIn("Load as stack:", workspace.file_tree.toolTip())
        self.assertEqual(workspace.btn_load_selected.text(), "Load")
        self.assertEqual(workspace.btn_load_stack.text(), "Load as stack")
        self.assertEqual(workspace.btn_load_id_stack.text(), "Load ID…")
        self.assertEqual(workspace.btn_browse_experiment.text(), "Browse…")
        self.assertFalse(workspace.btn_loader_back.icon().isNull())
        self.assertFalse(workspace.btn_loader_forward.icon().isNull())
        self.assertEqual(workspace.btn_loader_back.accessibleName(), "Go back")
        self.assertIn("Set root:", workspace.loader_page.toolTip())
        # One root button: "Set root" took over "Use as root".
        self.assertEqual(workspace.btn_set_root.text(), "Set root")
        root_buttons = [
            button.text()
            for button in workspace.loader_page.findChildren(QPushButton)
            if "root" in button.text().casefold()
        ]
        self.assertEqual(root_buttons, ["Set root"])

    def test_load_id_finds_the_id_at_the_end_of_a_name(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            for number, name in enumerate(("a-0123-1.tif", "b-0123.tif", "c-01234.tif", "d-0123x.tif", "e_0123.tif")):
                tifffile.imwrite(Path(directory).resolve() / name, np.full((6, 7), number, dtype=np.float32))
            self.window.workspace.set_root_path(Path(directory).resolve())
            with patch("PyQt6.QtWidgets.QInputDialog.getText", return_value=("0123", True)):
                self.window.load_id_stack_from_root()
            self.assertTrue(self._wait_until(lambda: "w0123" in [item.name for item in self.window.experiment.items()]))
        (item,) = [item for item in self.window.experiment.items() if item.name == "w0123"]
        np.testing.assert_array_equal(item.stack.data[:, 0, 0], [0, 1])

    def test_import_browse_uses_selected_file_without_file_dialog(self) -> None:
        workspace = self.window.workspace
        with tempfile.TemporaryDirectory() as directory:
            experiment_file = Path(directory).resolve() / "other.h5"
            experiment_file.write_bytes(b"")
            igor_file = Path(directory).resolve() / "igor.h5xp"
            igor_file.write_bytes(b"")
            image_file = Path(directory).resolve() / "image.npy"
            np.save(image_file, np.zeros((2, 2)))
            browsed = []
            workspace.browse_paths_requested.disconnect()
            workspace.browse_paths_requested.connect(browsed.append)
            loaded = []
            workspace.load_paths_requested.disconnect()
            workspace.load_paths_requested.connect(loaded.append)

            with patch(
                "PyQt6.QtWidgets.QFileDialog.getOpenFileNames"
            ) as file_dialog:
                with patch.object(
                    workspace, "_selected_paths", return_value=[str(image_file)]
                ):
                    workspace._update_loader_selection_actions()
                    self.assertFalse(workspace.btn_browse_experiment.isEnabled())
                with patch.object(
                    workspace,
                    "_selected_paths",
                    return_value=[str(experiment_file)],
                ):
                    workspace._update_loader_selection_actions()
                    self.assertTrue(workspace.btn_browse_experiment.isEnabled())
                    workspace.btn_browse_experiment.click()
                # Load with an Igor .h5xp selected browses it instead.
                with patch.object(
                    workspace,
                    "_selected_paths",
                    return_value=[str(igor_file), str(image_file)],
                ):
                    workspace.btn_load_selected.click()
            file_dialog.assert_not_called()
            self.assertEqual(
                browsed,
                [[str(experiment_file)], [str(igor_file)]],
            )
            self.assertEqual(loaded, [[str(image_file)]])
            self.assertIn("*.h5xp", workspace.file_model.nameFilters())

    def test_file_import_menu_holds_every_way_in(self) -> None:
        from PyQt6.QtGui import QKeySequence

        from pyathina.app import IMPORT_SHORTCUT
        from pyathina.app_window_menus import SUPPORTED_FILES_URL
        from pyathina.shortcut_cheatsheet import general_entries

        entries = [
            "-" if action.isSeparator() else action.text()
            for action in self.window.import_menu.actions()
        ]
        self.assertEqual(
            entries,
            [
                "Import Window…", "Browse Experiment…", "Table…", "-",
                "All Datasets of HDF5 Files…", "HDF5 Import Profile…", "-",
                "Supported Files…",
            ],
        )
        self.assertEqual(self.window.action_show_import.shortcut(), QKeySequence(IMPORT_SHORTCUT))
        self.assertNotIn(
            "Operations", [menu.title() for menu in self.window.menu_bar_menus()]
        )
        # Save As takes ⇧⌘S, which no command can take.
        self.assertEqual(
            self.window.action_save_experiment_as.shortcut(),
            QKeySequence(QKeySequence.StandardKey.SaveAs),
        )
        self.assertIn("Ctrl+Shift+S", [entry.sequence for entry in general_entries()])
        with patch.object(self.window, "_open_url") as open_url:
            self.window.action_supported_files.trigger()
        open_url.assert_called_once_with(SUPPORTED_FILES_URL)

    def test_open_experiment_opens_igor_experiments(self) -> None:
        igor = Experiment()
        igor.add_stack(ImageStack(np.zeros((1, 2, 3)), name="from_pxp"))
        with (
            patch(
                "PyQt6.QtWidgets.QFileDialog.getOpenFileName",
                return_value=("/data/run.pxp", ""),
            ) as dialog,
            patch("pyathina.app_experiment_files.load_pxp_experiment", return_value=igor) as load_pxp,
        ):
            self.window.action_open_experiment.trigger()
        self.assertIn("Igor experiment (*.pxp *.h5xp)", dialog.call_args.args[3])
        load_pxp.assert_called_once()
        self.assertIs(self.window.experiment, igor)
        self.assertIsNone(self.window.project_path)  # saved as .h5, never over the .pxp
        with (
            patch(
                "PyQt6.QtWidgets.QFileDialog.getOpenFileName",
                return_value=("/data/mine.h5", ""),
            ),
            patch.object(self.window, "open_experiment_file") as open_file,
        ):
            self.window.action_open_experiment.trigger()
        open_file.assert_called_once_with("/data/mine.h5")

    def test_the_note_explains_the_selected_file(self) -> None:
        from pyathina.app_window_menus import SUPPORTED_FILES_URL

        workspace = self.window.workspace
        note = workspace.loader_help_text
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            for name in ("scan.hdr", "scan_a000.xim", "report.docx", "a.dat", "b.dat"):
                (root / name).write_bytes(b"\0" * 16)
            workspace.set_root_path(root)
            self.app.processEvents()
            self.assertTrue(note.isVisibleTo(workspace.import_window))
            self.assertIn("Select a file", note.text())

            def select(*names):
                selection = workspace.file_tree.selectionModel()
                selection.clearSelection()
                for name in names:
                    selection.select(
                        workspace.file_model.index(str(root / name)),
                        QItemSelectionModel.SelectionFlag.Select
                        | QItemSelectionModel.SelectionFlag.Rows,
                    )
                self.app.processEvents()

            select("scan.hdr")
            self.assertIn("<b>scan.hdr</b> — STXM scan", note.text())
            self.assertIn("a folder of them is one stack", note.text())
            select("a.dat", "b.dat")
            self.assertIn("<b>2 selected</b>", note.text())
            # Pointing at a greyed file says why it is greyed.
            workspace._on_loader_item_entered(workspace.file_model.index(str(root / "report.docx")))
            self.assertIn("athina does not read .docx files", note.text())
            workspace._on_loader_item_entered(workspace.file_model.index(str(root / "scan_a000.xim")))
            self.assertIn("read with its STXM scan: load the .hdr file", note.text())
            workspace._show_loader_note()  # off the list: the selection's again
            self.assertIn("<b>2 selected</b>", note.text())
            # All formats: the manual's table of supported files.
            with patch.object(self.window, "_open_url") as open_url:
                note.linkActivated.emit("formats")
            open_url.assert_called_once_with(SUPPORTED_FILES_URL)
            # Three lines high whatever it says: the window never grows.
            self.assertEqual(note.minimumHeight(), note.maximumHeight())

    def test_the_note_of_a_folder_says_what_is_made_of_it(self) -> None:
        # It said that Load, too, makes one stack (2026-12-13).
        from tests.test_elmitec import _write_single_frame

        workspace = self.window.workspace
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory).resolve() / "run"
            folder.mkdir()
            for index in (1, 2):
                _write_single_frame(
                    folder / f"image{index}.dat",
                    values=np.full((4, 6), index, dtype=np.uint16),
                    start_voltage=float(index),
                )
            workspace.set_root_path(directory)
            self.app.processEvents()
            workspace.file_tree.setCurrentIndex(workspace.file_model.index(str(folder)))
            self.app.processEvents()
            note = workspace.loader_help_text.text()
            self.assertIn("<b>run</b> — a folder: Load makes a dataset of each of its DAT files", note)
            self.assertIn("Load as stack makes them one stack", note)

            self.window.load_workspace_paths([str(folder)])
            self.window.load_workspace_stack_paths([str(folder)])
        layers = [item.stack.n_images for item in self.window.experiment.items()]
        self.assertEqual(layers, [1, 1, 2])

    def test_text_spectra_load_as_datasets(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            csv = root / "xas.csv"
            csv.write_text("Energy (eV),TEY,FY\n700,1,5\n701,2,6\n702,3,7\n")
            dat = root / "edge.dat"  # a text .dat: no Elmitec header
            dat.write_text("# energy mu\n7100 0.1\n7101 0.2\n")
            regions = root / "regions.txt"
            regions.write_text("A\n1 2\n3 4\n5 6\nB\n7 8\n9 10\n")
            self.window.load_workspace_paths([str(csv), str(dat), str(regions)])
            self.app.processEvents()
            items = {item.name: item for item in self.window.experiment.items()}
            self.assertEqual(items["xas_TEY"].kind, "Text spectrum")
            np.testing.assert_array_equal(items["xas_FY"].profile.values, [5.0, 6.0, 7.0])
            np.testing.assert_array_equal(items["xas_FY"].profile["x"].values, [700.0, 701.0, 702.0])
            self.assertEqual(items["xas_FY"].profile["x"].attrs["units"], "eV")
            np.testing.assert_array_equal(items["edge"].profile.values, [0.1, 0.2])
            np.testing.assert_array_equal(items["regions"].profile.values, [2.0, 4.0, 6.0])
            self.assertIn(
                "1 other block(s) of numbers left out",
                self.window.statusBar().currentMessage(),
            )
            # A spectrum opens in a graph, as an Igor wave's does.
            self.window.display_experiment_item(items["xas_TEY"].item_id)
            self.app.processEvents()

            # Spectra are no layers of a stack: Load as stack loads each as a
            # dataset of its own, and says so.
            count = len(self.window.experiment.items())
            self.window.load_workspace_stack_paths([str(csv)])
            self.app.processEvents()
            self.assertEqual(len(self.window.experiment.items()), count + 2)
            self.assertIn("cannot be the layers of a stack", self.window.statusBar().currentMessage())
            count += 2

            # A text file that holds no spectrum is named; the rest loads.
            notes = root / "notes.txt"
            notes.write_text("Beamtime notes\nall fine\n")
            self.window.load_workspace_paths([str(notes), str(dat)])
            self.app.processEvents()
            self.assertEqual(len(self.window.experiment.items()), count + 1)
            self.assertIn("not imported: notes.txt holds no spectrum", self.window.statusBar().currentMessage())
            count += 1

            # Dropped spectra load one by one, without asking about a stack.
            with patch.object(
                self.window, "_choose_drop_action", side_effect=AssertionError("asked")
            ):
                self.window.import_dropped_files(
                    [str(csv), str(regions)], self.window.experiment.current_folder_id
                )
            self.app.processEvents()
            self.assertEqual(len(self.window.experiment.items()), count + 3)

    def test_import_window_opens_from_db_button_and_window_menu(self) -> None:
        workspace = self.window.workspace
        self.assertFalse(workspace.import_window.isVisible())
        workspace.btn_import.click()
        self.assertTrue(workspace.import_window.isVisible())
        workspace.import_window.close()
        self.assertFalse(workspace.import_window.isVisible())
        self.window.action_show_import.trigger()
        self.assertTrue(workspace.import_window.isVisible())
        workspace.import_window.close()
        # Import sits beside the keyboard-shortcut icon in the DB.
        row = workspace.btn_shortcuts.parentWidget().layout()
        # Order: Import, console, Spaces (layout icon), keyboard shortcuts.
        self.assertEqual(
            [
                row.indexOf(workspace.btn_import),
                row.indexOf(workspace.btn_console),
                row.indexOf(workspace.btn_spaces),
            ],
            [
                row.indexOf(workspace.btn_shortcuts) - 3,
                row.indexOf(workspace.btn_shortcuts) - 2,
                row.indexOf(workspace.btn_shortcuts) - 1,
            ],
        )

    def test_double_clicking_loader_folder_does_not_request_load(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            dat_folder = root / "run_01"
            dat_folder.mkdir()
            self.window.workspace.set_root_path(root)
            self.app.processEvents()
            index = self.window.workspace.file_model.index(str(dat_folder))
            self.assertTrue(index.isValid())
            requested = []
            self.window.workspace.load_paths_requested.disconnect(
                self.window.load_workspace_paths
            )
            self.window.workspace.load_paths_requested.connect(
                lambda paths: requested.extend(paths)
            )

            self.window.workspace.file_tree.doubleClicked.emit(index)

            self.assertEqual(requested, [])
            self.assertTrue(
                self.window.workspace.file_tree.expandsOnDoubleClick()
            )

    def test_double_clicking_loader_file_requests_single_file_load(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            image_file = root / "frame.dat"
            image_file.write_bytes(b"test")
            self.window.workspace.set_root_path(root)
            self.app.processEvents()
            index = self.window.workspace.file_model.index(str(image_file))
            self.assertTrue(index.isValid())
            requested = []
            self.window.workspace.load_paths_requested.disconnect(
                self.window.load_workspace_paths
            )
            self.window.workspace.load_paths_requested.connect(
                lambda paths: requested.append(paths)
            )

            self.window.workspace.file_tree.doubleClicked.emit(index)

            # The file tree writes C:/ and whole names on Windows.
            self.assertEqual([[Path(path).resolve() for path in paths] for paths in requested], [[image_file.resolve()]])

    def test_loader_back_forward_and_up_navigate_directories(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            child = root / "child"
            child.mkdir()

            self.window.workspace.set_root_path(root)
            self.window.workspace.set_root_path(child)
            self.assertEqual(
                Path(self.window.workspace.root_edit.text()),
                child.resolve(),
            )
            self.assertTrue(self.window.workspace.btn_loader_back.isEnabled())

            self.window.workspace.btn_loader_back.click()
            self.assertEqual(
                Path(self.window.workspace.root_edit.text()),
                root.resolve(),
            )
            self.assertTrue(
                self.window.workspace.btn_loader_forward.isEnabled()
            )

            self.window.workspace.btn_loader_forward.click()
            self.assertEqual(
                Path(self.window.workspace.root_edit.text()),
                child.resolve(),
            )

            self.window.workspace.btn_loader_up.click()
            self.assertEqual(
                Path(self.window.workspace.root_edit.text()),
                root.resolve(),
            )

    def test_loader_set_root_button_uses_selected_folder_without_dialog(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            selected = root / "selected"
            selected.mkdir()
            self.window.workspace.set_root_path(root)
            self.app.processEvents()
            index = self.window.workspace.file_model.index(str(selected))
            self.assertTrue(index.isValid())
            self.window.workspace.file_tree.selectionModel().select(
                index,
                QItemSelectionModel.SelectionFlag.ClearAndSelect
                | QItemSelectionModel.SelectionFlag.Rows,
            )
            self.app.processEvents()
            self.assertTrue(self.window.workspace.btn_set_root.isEnabled())

            with patch(
                "pyathina.workspace.QFileDialog.getExistingDirectory",
            ) as choose_directory:
                self.window.workspace.btn_set_root.click()

            choose_directory.assert_not_called()
            self.assertEqual(
                Path(self.window.workspace.root_edit.text()),
                selected.resolve(),
            )

    def test_set_root_without_selected_folder_asks_for_a_folder(self) -> None:
        workspace = self.window.workspace
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve() / "root"
            chosen = Path(directory).resolve() / "chosen"
            root.mkdir()
            chosen.mkdir()
            data_file = root / "image.npy"
            np.save(data_file, np.zeros((3, 4), dtype=np.float32))
            workspace.set_root_path(root)
            self.app.processEvents()
            selection = workspace.file_tree.selectionModel()

            # Nothing selected: the dialog opens at the current root.
            selection.clearSelection()
            with patch(
                "pyathina.workspace.QFileDialog.getExistingDirectory",
                return_value=str(chosen),
            ) as choose_directory:
                workspace.btn_set_root.click()
            choose_directory.assert_called_once()
            self.assertEqual(
                Path(choose_directory.call_args.args[2]), root.resolve()
            )
            self.assertEqual(Path(workspace.root_edit.text()), chosen.resolve())

            # A file selected, not a folder: the dialog too; Cancel keeps
            # the root.
            workspace.set_root_path(root)
            self.app.processEvents()
            index = workspace.file_model.index(str(data_file))
            self.assertTrue(index.isValid())
            selection.select(
                index,
                QItemSelectionModel.SelectionFlag.ClearAndSelect
                | QItemSelectionModel.SelectionFlag.Rows,
            )
            with patch(
                "pyathina.workspace.QFileDialog.getExistingDirectory",
                return_value="",
            ) as choose_directory:
                workspace.btn_set_root.click()
            choose_directory.assert_called_once()
            self.assertEqual(Path(workspace.root_edit.text()), root.resolve())

    def test_import_list_shows_other_files_greyed_and_unloadable(self) -> None:
        workspace = self.window.workspace
        model = workspace.file_model
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            data = root / "scan.npy"
            np.save(data, np.zeros((3, 4), dtype=np.float32))
            other = root / "MAXIV_R1_ID.json"
            other.write_text("{}")
            workspace.set_root_path(root)
            root_index = model.index(str(root))
            self.assertTrue(self._wait_until(lambda: model.rowCount(root_index) == 2))
            other_index = model.index(str(other))
            data_index = model.index(str(data))

            # Listed, not hidden, but greyed: a folder never looks empty.
            self.assertTrue(other_index.isValid())
            self.assertFalse(model.flags(other_index) & Qt.ItemFlag.ItemIsEnabled)
            self.assertTrue(model.flags(data_index) & Qt.ItemFlag.ItemIsEnabled)
            kind = model.index(other_index.row(), 2, other_index.parent())
            self.assertTrue(self._wait_until(lambda: model.data(kind) == "JSON file"))

            # Neither Select all nor a double-click loads it.
            workspace.file_tree.selectAll()
            self.assertEqual([Path(path) for path in workspace._selected_paths()], [data])
            requested: list = []
            workspace.load_paths_requested.connect(requested.append)
            workspace._load_double_clicked_file(other_index)
            self.assertEqual(requested, [])
            workspace._load_double_clicked_file(data_index)
            self.assertEqual([[Path(path) for path in paths] for paths in requested], [[data]])

    def test_only_files_that_show_stay_selected(self) -> None:
        # Qt keeps a selection that no longer shows: after a change of folder,
        # or with the folder closed in the list, Load brought those files.
        workspace, model = self.window.workspace, self.window.workspace.file_model
        tree = workspace.file_tree
        rows = QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            for name in ("monday", "tuesday"):
                (root / name / "more").mkdir(parents=True)
                for file in ("Fe.npy", "more/Co.npy"):
                    np.save(root / name / file, np.zeros((3, 4), dtype=np.float32))

            def index_of(path: str):
                folder = model.index(str((root / path).parent))
                if model.canFetchMore(folder):
                    model.fetchMore(folder)
                self.assertTrue(self._wait_until(lambda: model.rowCount(folder) > 0))
                return model.index(str(root / path))

            def selected() -> list[str]:
                return [Path(path).relative_to(root).as_posix() for path in workspace._selected_paths()]

            workspace.set_root_path(root / "monday")
            tree.selectionModel().select(index_of("monday/Fe.npy"), rows)
            self.assertEqual(selected(), ["monday/Fe.npy"])
            workspace.set_root_path(root / "tuesday")
            self.assertEqual(selected(), [])

            # Set root on a selected folder: that folder itself stayed selected.
            workspace.set_root_path(root)
            tree.selectionModel().select(index_of("monday"), rows)
            workspace._set_root()
            self.assertEqual(selected(), [])
            with patch.object(workspace, "_choose_root") as ask:
                workspace._set_root()
            ask.assert_called_once_with()

            # Nor what is in a folder closed in the list, at any depth; open
            # again, it shows selected and counts.
            workspace.set_root_path(root)
            for path in ("monday/Fe.npy", "monday/more/Co.npy", "tuesday/Fe.npy"):
                tree.setExpanded(index_of(path).parent().parent(), True)
                tree.setExpanded(index_of(path).parent(), True)
                tree.selectionModel().select(index_of(path), rows)
            self.assertEqual(len(selected()), 3)
            tree.collapse(model.index(str(root / "monday")))
            self.assertEqual(selected(), ["tuesday/Fe.npy"])
            tree.expand(model.index(str(root / "monday")))
            self.assertEqual(len(selected()), 3)

    def test_the_list_stays_with_a_folder_that_was_only_just_made(self) -> None:
        # Qt was listing the folder above when this one was made: it dropped
        # it, and the list showed the computer's top level, "/".
        workspace = self.window.workspace
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / "scan.png").write_bytes(b"")
            workspace.set_root_path(root)
            workspace.file_tree.setRootIndex(QModelIndex())
            workspace.file_model.directoryLoaded.emit(str(root.parent))
            shown = workspace.file_tree.rootIndex()
            self.assertEqual(Path(workspace.file_model.filePath(shown)), root)
            self.assertTrue(self._wait_until(lambda: workspace.file_model.rowCount(shown) == 1))

    def test_import_list_offers_pictures_in_any_letter_case(self) -> None:
        workspace = self.window.workspace
        model = workspace.file_model
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            names = {"PHOTO.JPG": "JPEG", "scan.png": "PNG", "movie.gif": "GIF"}
            for name in names:
                (root / name).write_bytes(b"")
            workspace.set_root_path(root)
            root_index = model.index(str(root))
            self.assertTrue(self._wait_until(lambda: model.rowCount(root_index) == 3))
            for name, kind_name in names.items():
                index = model.index(str(root / name))
                self.assertTrue(model.flags(index) & Qt.ItemFlag.ItemIsEnabled, name)
                kind = model.index(index.row(), 2, index.parent())
                self.assertTrue(
                    self._wait_until(lambda: model.data(kind) == kind_name), name
                )

    def _simulate_online_only(self, *names: str) -> threading.Event:
        """Treat the files with these names as kept online only; their
        download waits until the returned event is set."""
        release = threading.Event()

        def online_only(paths):
            return [Path(path) for path in paths if Path(path).name in names]

        def held_download(paths, *, progress=None, cancelled=None, download=None):
            files = [Path(path) for path in paths]
            if progress is not None:
                progress(0, len(files), files[0])
            release.wait(5)
            if progress is not None:
                progress(len(files), len(files), None)
            return True

        for target, fake in (
            ("pyathina.app_loading.online_only_files", online_only),
            ("pyathina.cloud_files.download_files", held_download),
        ):
            patcher = patch(target, side_effect=fake)
            patcher.start()
            self.addCleanup(patcher.stop)
        return release

    def test_online_only_file_loads_after_a_background_download(self) -> None:
        experiment = self.window.experiment
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / "cloud.npy"
            np.save(path, np.ones((3, 4), dtype=np.float32))
            release = self._simulate_online_only("cloud.npy")

            self.window.load_workspace_paths([str(path)])  # double-click, Load

            # Back at once: athina stays usable while the file downloads.
            self.assertEqual(experiment.items(), [])
            self.assertEqual(
                self.window.statusBar().currentMessage(),
                "Downloading cloud.npy from the cloud (176 B)…",
            )
            release.set()
            self.assertTrue(self._wait_until(lambda: experiment.items()))
            self.assertEqual(experiment.items()[0].name, "cloud.npy")
            self.assertEqual(self.window._downloads, [])
            titles = [title.text() for title, _bar in self.window.task_center._rows.values()]
            self.assertIn("Downloading cloud.npy from the cloud · finished", titles)

    def test_dropped_online_only_files_land_in_the_drop_folder(self) -> None:
        experiment = self.window.experiment
        folder = experiment.create_folder("Drops")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / "cloud.npy"
            np.save(path, np.ones((3, 4), dtype=np.float32))
            release = self._simulate_online_only("cloud.npy")
            release.set()

            self.window.import_dropped_files([str(path)], folder.folder_id)

            self.assertTrue(self._wait_until(lambda: experiment.items()))
            self.assertEqual(experiment.items()[0].parent_id, folder.folder_id)

    def test_dropped_files_keep_their_names_in_the_drop_folder(self) -> None:
        # Loaded into the current folder first, they got a number when that
        # had the name.
        experiment = self.window.experiment
        current = experiment.create_folder("A")
        target = experiment.create_folder("B")
        experiment.set_current_folder(current.folder_id)

        def dropped(answer: str = "") -> list[str]:
            before = {item.item_id for item in experiment.items()}
            with patch.object(self.window, "_choose_drop_action", return_value=answer):
                self.window.import_dropped_files(paths, target.folder_id)
            return [
                experiment.item_path(item.item_id)
                for item in experiment.items()
                if item.item_id not in before
            ]

        with tempfile.TemporaryDirectory() as directory:
            paths = [str(Path(directory).resolve() / name) for name in ("a.npy", "xas.txt")]
            np.save(paths[0], np.ones((3, 4)))
            Path(paths[1]).write_text("700 1\n701 2\n", encoding="utf-8")
            self.window.load_workspace_paths(paths)
            self.assertEqual(
                [experiment.item_path(item.item_id) for item in experiment.items()],
                ["root/A/a.npy", "root/A/xas"],
            )
            answer = "Import as separate datasets"
            self.assertEqual(dropped(answer), ["root/B/a.npy", "root/B/xas"])
            self.assertEqual(dropped(answer), ["root/B/a.npy_0", "root/B/xas_0"])
            # As one stack; spectra beside its images load on their own.
            np.save(Path(directory).resolve() / "b.npy", np.ones((3, 4)))
            paths.append(str(Path(directory).resolve() / "b.npy"))
            self.window.load_workspace_stack_paths([paths[0], paths[2]])
            [name] = [
                item.name
                for item in experiment.items()
                if item.is_image and item.stack.n_images == 2
            ]
            self.assertEqual(
                sorted(dropped("Import as one stack")), [f"root/B/{name}", "root/B/xas_1"]
            )
            self.assertEqual(experiment.current_folder_id, current.folder_id)

    def test_open_experiment_downloads_first_and_recent_keeps_it(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / "cloud.h5"
            source = Experiment()
            source.add_stack(ImageStack(np.ones((1, 3, 4)), name="saved"))
            save_experiment_hdf5(source, path)
            release = self._simulate_online_only("cloud.h5")
            release.set()

            self.assertTrue(
                self.window.open_experiment_file(path, confirm_unsaved=False)
            )
            self.assertEqual(
                [item.name for item in self.window.experiment.items()], ["saved"]
            )

            # A failed download is not a broken file: Open Recent keeps it.
            self.window._remember_recent_experiment(path)
            with patch(
                "pyathina.cloud_files.download_files",
                side_effect=OSError("The network went away"),
            ), patch("PyQt6.QtWidgets.QMessageBox.critical") as critical, patch.object(
                self.window,
                "_confirm_replace_experiment_with_unsaved_changes",
                return_value=True,
            ):
                self.window._open_recent_experiment(str(path))
            critical.assert_called_once()
            self.assertIn("The network went away", critical.call_args.args[2])
            self.assertTrue(self.window._last_open_refused)
            self.assertIn(
                str(path.resolve()),
                [str(Path(p).resolve()) for p in self.window._recent_experiment_paths],
            )

    def test_an_igor_experiment_downloads_before_it_is_read(self) -> None:
        release = self._simulate_online_only("cloud.pxp")
        opened = Experiment()
        opened.add_stack(ImageStack(np.ones((1, 3, 4)), name="wave"))

        def read(_path, **_options):
            self.assertTrue(release.is_set())  # local by now
            self.assertIn("Opening cloud.pxp", self.window.statusBar().currentMessage())
            return opened

        def meanwhile() -> None:
            """While it downloads: athina's own window with Cancel is up."""
            [dialog] = [
                box
                for box in self.window.findChildren(QProgressDialog)
                if box.windowTitle() == "Open experiment"
            ]
            load.assert_not_called()
            if cancel:
                dialog.canceled.emit()  # its Cancel button
            else:
                release.set()

        before = self.window.experiment
        with (
            patch("pyathina.app_experiment_files.load_pxp_experiment", side_effect=read) as load,
            patch("PyQt6.QtWidgets.QMessageBox.critical") as critical,
        ):
            for cancel in (True, False):
                QTimer.singleShot(0, meanwhile)
                self.assertIs(
                    self.window.open_igor_experiment_file("/nowhere/cloud.pxp"), not cancel
                )
                self.assertIs(self.window.experiment, before if cancel else opened)
            load.side_effect = ValueError("broken")
            self.window._mark_experiment_clean()
            critical.assert_not_called()
            self.assertFalse(self.window.open_igor_experiment_file("/nowhere/cloud.pxp"))
            critical.assert_called_once()
        self.assertIsNone(QApplication.overrideCursor())
        self.assertEqual(self.window.statusBar().currentMessage(), "")

    def test_download_for_a_replaced_experiment_is_not_loaded(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / "cloud.npy"
            np.save(path, np.ones((3, 4), dtype=np.float32))
            release = self._simulate_online_only("cloud.npy")
            self.window.load_workspace_paths([str(path)])

            # Another experiment opens while the file downloads.
            with patch.object(
                self.window,
                "_confirm_replace_experiment_with_unsaved_changes",
                return_value=True,
            ):
                self.window.create_new_experiment()
            opened = self.window.experiment
            release.set()

            self.assertTrue(self._wait_until(lambda: not self.window._downloads))
            self.assertEqual(opened.items(), [])
            self.assertIn(
                "another experiment is open now",
                self.window.statusBar().currentMessage(),
            )
            # Background tasks says so too, rather than "finished".
            titles = [
                title.text()
                for title, _bar in self.window.task_center._rows.values()
            ]
            self.assertIn(
                "Downloading cloud.npy from the cloud: not loaded, another "
                "experiment is open · cancelled",
                titles,
            )

    def test_subfolder_search_for_a_replaced_experiment_loads_nothing(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / "sub").mkdir()
            np.save(root / "sub" / "img-0042-001.npy", np.ones((3, 4), np.float32))
            self.window.workspace.set_root_path(root)
            from pyathina.io import find_files_matching as search

            release = threading.Event()

            def held_search(*args, **kwargs):
                release.wait(5)
                return search(*args, **kwargs)

            with patch("pyathina.app_loading.find_files_matching", side_effect=held_search):
                self.assertIsNone(
                    self.window.load_pattern_stack_from_root(
                        "*-0042-*", include_subfolders=True
                    )
                )
                with patch.object(
                    self.window,
                    "_confirm_replace_experiment_with_unsaved_changes",
                    return_value=True,
                ):
                    self.window.create_new_experiment()
                opened = self.window.experiment
                release.set()
                self.assertTrue(
                    self._wait_until(lambda: not self.window._background_calls)
                )
            self.assertEqual(opened.items(), [])
            titles = [
                title.text()
                for title, _bar in self.window.task_center._rows.values()
            ]
            self.assertTrue(
                any(
                    "not loaded, another experiment is open · cancelled" in text
                    for text in titles
                ),
                titles,
            )

    def test_open_recent_keeps_an_experiment_it_could_not_open_yet(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / "kept.h5"
            save_experiment_hdf5(Experiment(), path)
            self.window._remember_recent_experiment(path)

            def recent() -> list[str]:
                return [
                    str(Path(p).resolve())
                    for p in self.window._recent_experiment_paths
                ]

            # Busy with an XMLD fit: refused, and the file stays listed.
            self.window._xmld_fit_thread = object()
            try:
                with patch("PyQt6.QtWidgets.QMessageBox.information") as information:
                    self.window._open_recent_experiment(str(path))
            finally:
                self.window._xmld_fit_thread = None
            information.assert_called_once()
            self.assertIn(str(path.resolve()), recent())

            # A file that cannot be read does leave the list.
            path.write_bytes(b"not an experiment")
            with patch.object(
                self.window,
                "_confirm_replace_experiment_with_unsaved_changes",
                return_value=True,
            ), patch("PyQt6.QtWidgets.QMessageBox.critical") as critical:
                self.window._open_recent_experiment(str(path))
            critical.assert_called_once()
            self.assertNotIn(str(path.resolve()), recent())

    def test_load_selected_imports_files_individually_and_stays_on_loader(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory).resolve() / "first.npy"
            second = Path(directory).resolve() / "second.npy"
            np.save(first, np.zeros((3, 4), dtype=np.float32))
            np.save(second, np.ones((3, 4), dtype=np.float32))
            self.window.workspace.show_import_window()

            self.window.load_workspace_paths([str(first), str(second)])

            items = self.window.experiment.items()
            self.assertEqual(len(items), 2)
            self.assertEqual(
                [item.stack.n_images for item in items],
                [1, 1],
            )
            # The Import window stays open for further loading.
            self.assertTrue(self.window.workspace.import_window.isVisible())
            self.window.workspace.import_window.close()

    def test_load_igor_binary_waves_adds_profile_and_image(self) -> None:
        from tests.test_igor_io import _write_test_ibw

        with tempfile.TemporaryDirectory() as directory:
            line = Path(directory).resolve() / "line.ibw"
            image = Path(directory).resolve() / "image.ibw"
            image_data = np.arange(6, dtype=np.float32).reshape(2, 3)
            _write_test_ibw(
                line,
                np.array([1.0, 4.0, 9.0], np.float32),
                name="line",
                sf_a=[0.5],
                sf_b=[2.0],
                dim_units=["eV"],
            )
            _write_test_ibw(image, image_data, name="image")

            with patch("PyQt6.QtWidgets.QMessageBox.critical") as error:
                self.window.load_workspace_paths([str(line), str(image)])

            error.assert_not_called()
            profile_item, image_item = self.window.experiment.items()
            self.assertEqual(profile_item.name, "line")
            self.assertEqual(profile_item.kind, "Igor wave")
            np.testing.assert_allclose(profile_item.profile.values, [1.0, 4.0, 9.0])
            np.testing.assert_allclose(
                profile_item.profile.coords["x"].values, [2.0, 2.5, 3.0]
            )
            self.assertEqual(image_item.name, "image")
            np.testing.assert_array_equal(image_item.stack.data[0], image_data.T)
            self.assertEqual(
                self.window.statusBar().currentMessage(),
                "Added 1 dataset(s) and 1 profile(s) separately",
            )

    def test_load_selected_hdf5_without_active_profile_imports_whole_file(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / "multi.h5"
            with h5py.File(path, "w") as h5:
                h5.create_dataset("first", data=np.zeros((2, 3, 4)))
                h5.create_dataset("nested/second", data=np.ones((3, 4)))
                h5.create_dataset("metadata/temperature", data=83.5)

            self.window.load_workspace_paths([str(path)])

            items = self.window.experiment.items()
            self.assertEqual(len(items), 2)
            self.assertEqual(
                [item.stack.data.shape for item in items],
                [(2, 3, 4), (1, 3, 4)],
            )
            self.assertEqual(
                [item.stack.data_array.attrs["h5_dataset_path"] for item in items],
                ["/first", "/nested/second"],
            )

    def test_load_selected_hdf5_uses_active_profile(self) -> None:
        settings = app_settings()
        profile = {
            "name": "Only nested",
            "data_path": "/nested/second",
            "axes": {"z": {"path": "/mono", "label": "Energy", "units": "eV"}},
            "metadata": [],
        }
        settings.setValue(
            HDF5ImportProfileDialog.SETTINGS_KEY,
            json.dumps([profile]),
        )
        settings.setValue(
            HDF5ImportProfileDialog.ACTIVE_PROFILE_KEY,
            "Only nested",
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / "multi.h5"
            with h5py.File(path, "w") as h5:
                h5.create_dataset("first", data=np.zeros((2, 3, 4)))
                h5.create_dataset("nested/second", data=np.ones((3, 4)))

            self.window.load_workspace_paths([str(path)])

            items = self.window.experiment.items()
            self.assertEqual(len(items), 1)
            self.assertEqual(
                items[0].stack.data_array.attrs["h5_dataset_path"],
                "/nested/second",
            )
            self.assertEqual(items[0].stack.data.shape, (1, 3, 4))
            numbered = "z axis numbered: /mono not found"
            self.assertIn(numbered, self.window.statusBar().currentMessage())
            self.window.load_workspace_stack_paths([str(path)])
            self.assertIn(numbered, self.window.statusBar().currentMessage())

    def test_full_hdf5_import_folder_ignores_active_profile(self) -> None:
        settings = app_settings()
        profile = {
            "name": "Only first",
            "data_path": "/first",
            "axes": {},
            "metadata": [],
        }
        settings.setValue(
            HDF5ImportProfileDialog.SETTINGS_KEY,
            json.dumps([profile]),
        )
        settings.setValue(
            HDF5ImportProfileDialog.ACTIVE_PROFILE_KEY,
            "Only first",
        )
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory).resolve()
            first_file = folder / "first-file.h5"
            second_file = folder / "second-file.h5"
            with h5py.File(first_file, "w") as h5:
                h5.create_dataset("first", data=np.zeros((2, 3, 4)))
                h5.create_dataset("nested/second", data=np.ones((3, 4)))
            with h5py.File(second_file, "w") as h5:
                h5.create_dataset("third", data=np.full((3, 4), 2.0))

            self.window._load_hdf5_folder(folder)

            items = self.window.experiment.items()
            self.assertEqual(len(items), 3)
            self.assertEqual(
                [item.name for item in items],
                ["first-file.h5", "first-file.h5_0", "second-file.h5"],
            )
            self.assertEqual(
                [item.stack.data_array.attrs["h5_dataset_path"] for item in items],
                ["/first", "/nested/second", "/third"],
            )

    def test_full_hdf5_import_dialog_selects_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / "full.h5"
            with h5py.File(path, "w") as h5:
                h5.create_dataset("first", data=np.zeros((2, 3, 4)))

            with patch(
                "PyQt6.QtWidgets.QFileDialog.getOpenFileNames",
                return_value=([str(path)], "All files (*)"),
            ) as get_files:
                self.window.load_hdf5_folder_dialog()

            get_files.assert_called_once()
            args, _kwargs = get_files.call_args
            self.assertEqual(args[1], "Select HDF5 files for full import")
            self.assertTrue(str(args[3]).startswith("All files"))
            items = self.window.experiment.items()
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0].name, "full.h5")
            self.assertEqual(
                items[0].stack.data_array.attrs["h5_dataset_path"],
                "/first",
            )

    def test_hdf5_profile_dialog_sets_active_profile(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / "profile.h5"
            with h5py.File(path, "w") as h5:
                h5.create_dataset("entry/data", data=np.zeros((2, 3, 4)))

            dialog = HDF5ImportProfileDialog(path, self.window)
            try:
                dialog.profile_name.setText("Beamline A")
                dialog.data_path.setText("/entry/data")
                dialog._save_current_profile()
                dialog._set_current_profile_active()

                self.assertEqual(
                    HDF5ImportProfileDialog.active_profile_name(),
                    "Beamline A",
                )
                self.assertEqual(
                    HDF5ImportProfileDialog.active_profile()["data_path"],
                    "/entry/data",
                )
            finally:
                dialog.close()

    def test_hdf5_profile_dialog_loads_json_profile_specification(self) -> None:
        profile = {
            "name": "Imported beamline",
            "data_path": "/entry/detector/data",
            "axes": {
                "z": {"path": "/entry/z", "label": "Energy", "units": "eV"},
                "y": {"path": "/entry/y", "label": "Y", "units": "um"},
                "x": {"path": "/entry/x", "label": "X", "units": "um"},
            },
            "metadata": [
                {
                    "path": "/entry/temperature",
                    "label": "Temperature",
                    "units": "K",
                }
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / "beamline-profile.json"
            path.write_text(json.dumps(profile), encoding="utf-8")
            dialog = HDF5ImportProfileDialog(parent=self.window)
            try:
                with patch(
                    "pyathina.hdf5_profile_dialog.QFileDialog.getOpenFileName",
                    return_value=(str(path), "HDF import profiles (*.json)"),
                ):
                    dialog.btn_load_profile.click()
                self.assertEqual(dialog.profile_name.text(), "Imported beamline")
                self.assertEqual(
                    dialog.data_path.text(),
                    "/entry/detector/data",
                )
                self.assertEqual(
                    dialog.axis_fields["z"][2].text(),
                    "eV",
                )
                self.assertEqual(
                    dialog._table_text(0, 1),
                    "Temperature",
                )
                self.assertEqual(dialog._profiles, [])
            finally:
                dialog.close()

    def test_set_hdf_import_profile_does_not_open_file_picker(self) -> None:
        with (
            patch("PyQt6.QtWidgets.QFileDialog.getOpenFileName") as open_file,
            patch.object(HDF5ImportProfileDialog, "exec", return_value=QDialog.DialogCode.Accepted),
        ):
            self.window.set_hdf_import_profile_dialog()

        open_file.assert_not_called()

    def test_load_stack_combines_selected_files_and_stays_on_loader(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory).resolve() / "first.npy"
            second = Path(directory).resolve() / "second.npy"
            np.save(first, np.zeros((3, 4), dtype=np.float32))
            np.save(second, np.ones((3, 4), dtype=np.float32))
            self.window.workspace.show_import_window()

            self.window.load_workspace_stack_paths(
                [str(first), str(second)]
            )

            items = self.window.experiment.items()
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0].stack.n_images, 2)
            # The Import window stays open for further loading.
            self.assertTrue(self.window.workspace.import_window.isVisible())
            self.window.workspace.import_window.close()

    def test_load_id_to_stack_searches_only_current_root(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            nested = root / "nested"
            nested.mkdir()
            later = root / "image-7206-10.npy"
            earlier = root / "image-7206-2.npy"
            unrelated = root / "image-9999-1.npy"
            nested_match = nested / "image-7206-1.npy"
            np.save(later, np.full((3, 4), 10.0, dtype=np.float32))
            np.save(earlier, np.full((3, 4), 2.0, dtype=np.float32))
            np.save(unrelated, np.full((3, 4), 99.0, dtype=np.float32))
            np.save(nested_match, np.full((3, 4), 1.0, dtype=np.float32))
            self.window.workspace.set_root_path(root)

            with patch(
                "PyQt6.QtWidgets.QInputDialog.getText",
                return_value=("7206", True),
            ):
                self.window.workspace.btn_load_id_stack.click()

            items = self.window.experiment.items()
            self.assertEqual(len(items), 1)
            stack = items[0].stack
            self.assertEqual(stack.name, "w7206")
            self.assertEqual(stack.n_images, 2)
            np.testing.assert_array_equal(stack.data[:, 0, 0], [2.0, 10.0])
            self.assertEqual(
                [
                    str(Path(path).resolve())
                    for path in stack.data_array.attrs["source_files"]
                ],
                [str(earlier.resolve()), str(later.resolve())],
            )
            self.assertEqual(stack.data_array.attrs["load_id"], "7206")
            self.assertEqual(
                stack.data_array.attrs["load_id_search_scope"],
                "root_only",
            )

    def test_load_files_matching_a_pattern_from_the_import_section(self) -> None:
        workspace = self.window.workspace
        self.assertEqual(workspace.pattern_group.title(), "Load files by name")
        self.assertEqual(workspace.btn_load_pattern_stack.text(), "Load matching")
        self.assertIn("Load matching:", workspace.loader_page.toolTip())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / "sub").mkdir()
            for name, value in (
                ("img-0042-10.npy", 10.0),
                ("img-0042-2.npy", 2.0),
                ("img-0043-1.npy", 99.0),
                ("sub/img-0042-1.npy", 1.0),
            ):
                np.save(root / name, np.full((3, 4), value, dtype=np.float32))
            workspace.set_root_path(root)
            workspace.pattern_edit.setText("*-0042-*")
            workspace.btn_load_pattern_stack.click()
            items = self.window.experiment.items()
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0].name, "w0042")
            stack = items[0].stack
            np.testing.assert_array_equal(stack.data[:, 0, 0], [2.0, 10.0])
            attrs = stack.data_array.attrs
            self.assertEqual(attrs["load_pattern"], "*-0042-*")
            self.assertEqual(attrs["load_pattern_search_scope"], "root_only")
            self.assertEqual(
                attrs["load_pattern_search_root"], str(root.resolve())
            )

            # Subfolders too; Return in the field loads. Walking the folders
            # runs in the background, with athina usable meanwhile.
            workspace.chk_pattern_subfolders.setChecked(True)
            QTest.keyClick(workspace.pattern_edit, Qt.Key.Key_Return)
            self.assertTrue(
                self._wait_until(lambda: len(self.window.experiment.items()) == 2)
            )
            self.assertEqual(self.window._background_calls, [])
            deep = [
                item for item in self.window.experiment.items()
                if item.stack.data_array.attrs.get("load_pattern_search_scope")
                == "subfolders"
            ]
            self.assertEqual(len(deep), 1)
            np.testing.assert_array_equal(
                deep[0].stack.data[:, 0, 0], [1.0, 2.0, 10.0]
            )

            with patch("PyQt6.QtWidgets.QMessageBox.information") as information:
                workspace.pattern_edit.setText("*-9999-*")
                workspace.btn_load_pattern_stack.click()
                self.assertTrue(self._wait_until(lambda: information.called))
            information.assert_called_once()
            self.assertEqual(len(self.window.experiment.items()), 2)

        # The command opens the Import window at the pattern.
        self.window.run_command("load_matching_files")
        self.assertTrue(workspace.import_window.isVisible())
        workspace.import_window.close()

    def test_loader_folder_expansion_uses_natural_dat_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory).resolve()
            later = folder / "frame10.dat"
            earlier = folder / "frame2.dat"
            later.write_bytes(b"")
            earlier.write_bytes(b"")

            expanded = self.window._files_to_load([folder]).paths()

            self.assertEqual(
                [path.name for path in expanded],
                ["frame2.dat", "frame10.dat"],
            )

    def test_imported_and_browsed_folders_show_their_notes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / "source.h5"
            source = Experiment()
            sample = source.create_folder("Sample A")
            source.set_folder_note(sample.folder_id, "Fe/Ni bilayer")
            source.add_stack(
                ImageStack(np.ones((1, 3, 4)), name="scan"),
                parent_id=sample.folder_id,
            )
            save_experiment_hdf5(source, path)

            with patch.object(
                self.window.workspace,
                "_selected_paths",
                return_value=[str(path)],
            ):
                self.window.workspace._update_loader_selection_actions()
                self.window.workspace.btn_browse_experiment.click()
            browser = self.window.experiment_browser_windows[0]
            browsed = browser.tree.topLevelItem(0).child(0)
            self.assertEqual(browsed.text(0), "Sample A")
            self.assertIn("Fe/Ni bilayer", browsed.toolTip(0))

            self.window.import_experiment_nodes(
                {
                    "source_path": str(path),
                    "nodes": [{"type": "folder", "id": sample.folder_id}],
                },
                self.window.experiment.root_folder_id,
            )

        imported = next(
            folder
            for folder in self.window.experiment.folders()
            if folder.name == "Sample A"
        )
        self.assertEqual(imported.note, "Fe/Ni bilayer")

    def test_a_stack_imported_with_its_images_unpacks_into_them(self) -> None:
        # An earlier save of an experiment holds the same ids: the stack
        # dragged from it wrote into today's images (2026-12-13).
        experiment = self.window.experiment
        ids = [
            self.window.add_stack_to_experiment(
                ImageStack(np.full((1, 3, 4), value), name=name)
            )
            for name, value in (("a", 1.0), ("b", 2.0), ("c", 3.0))
        ]
        stacked = experiment.stack_items(ids, name="stack")
        dragged = [*ids[:2], stacked.item_id]  # all but c
        folder = experiment.create_folder("yesterday")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / "yesterday.h5"
            save_experiment_hdf5(experiment, path)
            self.window.import_experiment_nodes(
                {
                    "source_path": str(path),
                    "nodes": [{"type": "dataset", "id": item_id} for item_id in dragged],
                },
                folder.folder_id,
            )
        imported = {item.name: item for item in experiment.items(folder.folder_id)}
        into = [imported["a"].item_id, imported["b"].item_id, ids[2]]
        for stack in (imported["stack"].full_stack, imported["stack"].original_stack):
            sources = stack.data_array.attrs[STACKED_IMAGE_SOURCES_METADATA_KEY]
            self.assertEqual([source["source_item_id"] for source in sources], into)
        sources = stacked.stack.data_array.attrs[STACKED_IMAGE_SOURCES_METADATA_KEY]
        self.assertEqual([source["source_item_id"] for source in sources], ids)

        imported["stack"].stack.data[:] = 50.0
        self.window.display_experiment_item(imported["stack"].item_id)
        self.window._set_active_window(imported["stack"].item_id)
        with patch(
            "PyQt6.QtWidgets.QMessageBox.question",
            return_value=QMessageBox.StandardButton.Yes,
        ) as question:
            self.window.unpack_active_stack_to_sources()

        self.assertIn(
            "\n\nroot/yesterday/a\nroot/yesterday/b\nroot/c\n\n", question.call_args[0][2]
        )
        values = [float(experiment.get(item_id).stack.data.max()) for item_id in (*into, *ids)]
        self.assertEqual(values, [50.0, 50.0, 50.0, 1.0, 2.0, 50.0])

    def test_browse_experiment_opens_separate_source_window(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / "source.h5"
            source = Experiment()
            source.add_stack(
                ImageStack(np.ones((1, 3, 4)), name="browsed")
            )
            save_experiment_hdf5(source, path)

            with patch.object(
                self.window.workspace,
                "_selected_paths",
                return_value=[str(path)],
            ):
                self.window.workspace._update_loader_selection_actions()
                self.window.workspace.btn_browse_experiment.click()

            self.assertEqual(self.window.experiment.items(), [])
            self.assertEqual(
                len(self.window.experiment_browser_windows),
                1,
            )
            browser = self.window.experiment_browser_windows[0]
            self.assertEqual(browser.source_path, path.resolve())
            root = browser.tree.topLevelItem(0)
            self.assertEqual(root.text(0), "root")
            self.assertEqual(root.child(0).text(0), "browsed")

    def test_one_file_that_cannot_be_read_is_named_and_the_others_load(self) -> None:
        # One of the files of a run is still being written: nothing loaded,
        # and the message did not say which it was.
        with tempfile.TemporaryDirectory() as directory, patch(
            "PyQt6.QtWidgets.QMessageBox.critical"
        ) as error:
            paths = [Path(directory).resolve() / f"run_{number}.npy" for number in range(4)]
            for number, path in enumerate(paths):
                np.save(path, np.full((20, 30), number, dtype=np.float32))
            paths[2].write_bytes(paths[2].read_bytes()[:1000])
            self.window.load_workspace_paths([str(path) for path in paths])
            self.assertEqual(
                [item.name for item in self.window.experiment.items()],
                ["run_0.npy", "run_1.npy", "run_3.npy"],
            )
            said = self.window.statusBar().currentMessage()
            self.assertIn("Added 3 dataset(s) separately; not imported: run_2.npy: ", said)
            error.assert_not_called()

            # One stack is made of all of them, or not at all.
            self.window.load_workspace_stack_paths([str(path) for path in paths])
            self.assertEqual(len(self.window.experiment), 3)
            self.assertRegex(error.call_args.args[2], "^run_2.npy: ")

            other = Path(directory).resolve() / "other.npy"
            other.write_bytes(b"no array")
            self.window.load_workspace_paths([str(other), str(paths[2])])
            first, second = error.call_args.args[2].splitlines()
            self.assertEqual(first, "other.npy is not a NumPy array file (.npy), or it is damaged.")
            self.assertRegex(second, "^run_2.npy: ")

    def test_an_hdf5_file_without_a_readable_root_is_named(self) -> None:
        # Whether it is an experiment was asked first, and the error of that
        # was an "Unexpected error".
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / "scan.nxs"
            with h5py.File(path, "w", libver="latest") as h5:
                h5["image"] = np.ones((4, 5))
            content = bytearray(path.read_bytes())
            content[content.find(b"OHDR") + 20] ^= 1
            path.write_bytes(content)
            with patch("PyQt6.QtWidgets.QMessageBox.critical") as error:
                self.window.load_workspace_paths([str(path)])
            self.assertRegex(error.call_args.args[2], "^scan.nxs: ")

    def test_a_scan_that_still_runs_is_named_in_plain_words(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / "scan.h5"
            with h5py.File(path, "w", libver="latest") as running:
                running["image"] = np.ones((4, 5))
                running.flush()
                locked = OSError("Unable to synchronously open file (unable to lock file, errno = 35)")
                self.assertEqual(
                    reading_error(path, locked), "scan.h5: another program is writing it"
                )
            path.write_bytes(path.read_bytes()[:-50])
            with self.assertRaisesRegex(ValueError, "^scan.h5: the file is cut off$"):
                load_stacks_from_files([path])

    def test_a_scan_without_an_image_is_named_and_the_others_load(self) -> None:
        # It came in as a dataset that no window could show.
        def loaded() -> list[str]:
            return [item.name for item in self.window.experiment.items()]

        with tempfile.TemporaryDirectory() as directory:
            stopped, good = (Path(directory).resolve() / name for name in ("stopped.h5", "good.npy"))
            with h5py.File(stopped, "w") as h5:
                h5["data"] = np.zeros((0, 3, 4))
            np.save(good, np.ones((1, 3, 4)))
            self.window.load_workspace_paths([str(stopped)])
            self.assertEqual(loaded(), [])
            self.window.load_workspace_paths([str(stopped), str(good)])
            self.assertEqual(loaded(), ["good.npy"])
            self.assertEqual(
                self.window.statusBar().currentMessage(),
                "Added 1 dataset(s) separately; not imported: no image in stopped.h5:/data",
            )
            with h5py.File(stopped, "a") as h5:
                h5["dark"] = np.ones((3, 4))
            self.window._full_hdf5_import([stopped])
            self.assertEqual(loaded(), ["good.npy", "stopped.h5"])
            self.assertIn(
                "; no image in stopped.h5:/data", self.window.statusBar().currentMessage()
            )

    def test_load_browses_an_athina_experiment(self) -> None:
        # Read as a plain HDF5 file it gave each dataset twice, as
        # "…/current/data" and "…/original/data", without its axes.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / "beamtime.h5"
            source = Experiment()
            source.add_stack(ImageStack(np.ones((2, 3, 4)), name="xas"))
            save_experiment_hdf5(source, path)
            np.save(Path(directory).resolve() / "other.npy", np.zeros((3, 4)))

            self.window.load_workspace_paths([str(path)])

            self.assertEqual(self.window.experiment.items(), [])
            [browser] = self.window.experiment_browser_windows
            self.assertEqual(browser.tree.topLevelItem(0).child(0).text(0), "xas")
            line = "Browsing athina experiment(s) beamtime.h5: drag datasets from there"
            self.assertEqual(self.window.statusBar().currentMessage(), line)

            # With an import profile too, and the other files load.
            with patch.object(
                self.window, "_active_hdf5_import_profile", return_value={"data_path": "/x"}
            ):
                self.window.load_workspace_paths(
                    [str(path), str(Path(directory).resolve() / "other.npy")]
                )
            self.assertEqual(
                [item.name for item in self.window.experiment.items()], ["other.npy"]
            )
            self.assertEqual(
                self.window.statusBar().currentMessage(),
                f"Added 1 dataset(s) separately. {line}",
            )

    def test_browse_h5xp_and_drop_igor_wave_into_data_browser(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / "igor.h5xp"
            source_data = np.arange(3 * 4, dtype=np.float32).reshape(3, 4)
            with h5py.File(path, "w") as h5:
                folder = h5.create_group("Igor folder")
                wave = folder.create_dataset("wave", data=source_data)
                wave.attrs["sfA"] = [0.5, 2.0]
                wave.attrs["sfB"] = [10.0, -4.0]
                wave.attrs["dimUnits"] = ["um", "um"]

            with patch.object(
                self.window.workspace,
                "_selected_paths",
                return_value=[str(path)],
            ):
                self.window.workspace._update_loader_selection_actions()
                self.window.workspace.btn_browse_experiment.click()

            self.assertEqual(self.window.experiment.items(), [])
            browser = self.window.experiment_browser_windows[0]
            root = browser.tree.topLevelItem(0)
            source_folder = root.child(0)
            source_wave = source_folder.child(0)
            node = source_wave.data(0, Qt.ItemDataRole.UserRole)
            self.window.import_experiment_nodes(
                {
                    "source_path": str(path),
                    "nodes": [node],
                },
                self.window.experiment.root_folder_id,
            )

            imported = self.window.experiment.items()[0]
            np.testing.assert_array_equal(
                imported.stack.data[0],
                source_data.T,
            )
            np.testing.assert_allclose(
                imported.stack.x_coords,
                [10.0, 10.5, 11.0],
            )
            self.assertEqual(imported.stack.source_path, str(path.resolve()))
            self.assertNotIn("ParentExperiment", imported.metadata)

    def test_load_pxp_browses_it_and_drops_igor_wave_into_data_browser(
        self,
    ) -> None:
        from tests.test_igor_io import (
            _PXP_FOLDER_END,
            _PXP_FOLDER_START,
            _PXP_WAVE,
            _test_ibw_bytes,
            _write_test_pxp,
        )

        workspace = self.window.workspace
        self.assertIn("*.pxp", workspace.file_model.nameFilters())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / "igor.pxp"
            source_data = np.arange(3 * 4, dtype=np.float32).reshape(3, 4)
            _write_test_pxp(
                path,
                [
                    (_PXP_FOLDER_START, b"Igor folder"),
                    (
                        _PXP_WAVE,
                        _test_ibw_bytes(
                            source_data,
                            name="wave",
                            sf_a=[0.5, 2.0],
                            sf_b=[10.0, -4.0],
                            dim_units=["um", "um"],
                        ),
                    ),
                    (_PXP_WAVE, _test_ibw_bytes(np.array(["a"]), name="names")),
                    (_PXP_FOLDER_END, b""),
                ],
            )

            # Load, like a double-click, browses an Igor experiment.
            with patch.object(
                workspace, "_selected_paths", return_value=[str(path)]
            ):
                workspace._update_loader_selection_actions()
                self.assertTrue(workspace.btn_browse_experiment.isEnabled())
                workspace.btn_load_selected.click()

            self.assertEqual(self.window.experiment.items(), [])
            self.assertEqual(
                self.window.statusBar().currentMessage(),
                "Browsing experiment igor.pxp (not imported: 1 text wave)",
            )
            browser = self.window.experiment_browser_windows[0]
            root = browser.tree.topLevelItem(0)
            source_folder = root.child(0)
            self.assertEqual(source_folder.text(0), "Igor folder")
            source_wave = source_folder.child(0)
            node = source_wave.data(0, Qt.ItemDataRole.UserRole)
            self.window.import_experiment_nodes(
                {"source_path": str(path), "nodes": [node]},
                self.window.experiment.root_folder_id,
            )

            imported = self.window.experiment.items()[0]
            self.assertEqual(imported.name, "wave")
            np.testing.assert_array_equal(imported.stack.data[0], source_data.T)
            np.testing.assert_allclose(imported.stack.x_coords, [10.0, 10.5, 11.0])
            self.assertEqual(imported.stack.axis_units("y"), "um")
            self.assertEqual(imported.stack.source_path, str(path.resolve()))

    def test_a_wave_with_a_slash_in_its_name_is_not_taken_for_another(self) -> None:
        # The wave "I/I0" in root and the wave "I0" in the folder "I" have one
        # path: the first of them came in, whichever was dragged.
        from tests.test_igor_io import (
            _PXP_FOLDER_END,
            _PXP_FOLDER_START,
            _PXP_WAVE,
            _test_ibw_bytes,
            _write_test_pxp,
        )

        def wave(value: float, name: str) -> tuple[int, bytes]:
            return _PXP_WAVE, _test_ibw_bytes(np.full((4, 5), value, np.float32), name=name)

        def rows(item) -> list:
            return [row for i in range(item.childCount()) for row in (item.child(i), *rows(item.child(i)))]

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / "igor.pxp"
            _write_test_pxp(path, [
                wave(1.0, "I/I0"),
                (_PXP_FOLDER_START, b"I"), wave(2.0, "I0"),
                (_PXP_FOLDER_START, b"a"), (_PXP_FOLDER_START, b"b"), wave(3.0, "Fe"),
                (_PXP_FOLDER_END, b""), (_PXP_FOLDER_END, b""),
                (_PXP_FOLDER_START, b"a/b"), wave(4.0, "Fe"), (_PXP_FOLDER_END, b""),
                (_PXP_FOLDER_END, b""),
            ])
            self.window.browse_experiment_paths([str(path)])
            tree = self.window.experiment_browser_windows[0].tree
            for name, parent, value in (
                ("I/I0", "root", 1.0), ("I0", "I", 2.0), ("b", "a", 3.0), ("a/b", "I", 4.0),
            ):
                with self.subTest(name=name):
                    [row] = [
                        row for row in rows(tree.topLevelItem(0))
                        if row.text(0) == name and (parent == "root" or row.parent().text(0) == parent)
                    ]
                    before = {item.item_id for item in self.window.experiment.items()}
                    # The row selected, and the button: what the user does.
                    tree.clearSelection()
                    row.setSelected(True)
                    self.window.experiment_browser_windows[0].btn_take.click()
                    [new] = [item for item in self.window.experiment.items() if item.item_id not in before]
                    self.assertEqual(float(new.stack.data.flat[0]), value)

    def test_a_dragged_4d_dataset_keeps_its_chunk_and_all_chunks(self) -> None:
        # It came in with chunk 0 and the tools on that chunk alone.
        source = Experiment()
        chunks = [ImageStack(np.full((3, 4, 5), value, np.float32)) for value in (1.0, 2.0)]
        item = source.add_stack(ImageStack.from_chunks(chunks), name="four")
        item.chunk_index, item.all_chunks = 1, True
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / "four.athina.h5"
            save_experiment_hdf5(source, path)
            self.window.import_experiment_nodes(
                {"source_path": str(path), "nodes": [{"type": "dataset", "id": item.item_id}]},
                self.window.experiment.root_folder_id,
            )
        [new] = self.window.experiment.items()
        self.assertEqual((new.current_chunk, new.all_chunks), (1, True))
        self.assertEqual(float(new.stack.data.flat[0]), 2.0)

    def test_browse_hdf5_file_and_import_selected_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / "generic.h5"
            source_data = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
            with h5py.File(path, "w") as h5:
                entry = h5.create_group("entry")
                entry.create_dataset("data", data=source_data)
                entry.create_dataset("temperature", data=83.5)

            with patch.object(
                self.window.workspace,
                "_selected_paths",
                return_value=[str(path)],
            ):
                self.window.workspace._update_loader_selection_actions()
                self.window.workspace.btn_browse_experiment.click()

            self.assertEqual(self.window.experiment.items(), [])
            browser = self.window.experiment_browser_windows[0]
            root = browser.tree.topLevelItem(0)
            entry_item = root.child(0)
            dataset_item = entry_item.child(0)
            self.assertEqual(entry_item.text(0), "entry")
            self.assertEqual(dataset_item.text(0), "data")
            node = dataset_item.data(0, Qt.ItemDataRole.UserRole)

            self.window.import_experiment_nodes(
                {
                    "source_path": str(path),
                    "nodes": [node],
                },
                self.window.experiment.root_folder_id,
            )

            imported = self.window.experiment.items()[0]
            self.assertEqual(imported.name, "data")
            self.assertEqual(imported.kind, "HDF5 dataset")
            np.testing.assert_array_equal(imported.stack.data, source_data)
            self.assertEqual(
                imported.stack.data_array.attrs["h5_dataset_path"],
                "/entry/data",
            )

    def test_open_igor_h5xp_imports_packed_data_without_project_path(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / "igor.h5xp"
            outside = np.full((3, 4), 7.0, dtype=np.float32)
            source_data = np.arange(3 * 4, dtype=np.float32).reshape(3, 4)
            with h5py.File(path, "w") as h5:
                h5.create_dataset("outside_wave", data=outside)
                packed = h5.create_group("Packed Data")
                wave = packed.create_dataset("packed_wave", data=source_data)
                wave.attrs["sfA"] = [0.5, 2.0]
                wave.attrs["sfB"] = [10.0, -4.0]
                names = packed.create_dataset("names", data=["a", "b"])
                names.attrs["IGORWaveType"] = 0  # a text wave
                packages = packed.create_group("Packages")
                packages.create_dataset("ignored_wave", data=outside)

            # File > Open Experiment… takes Igor experiments too.
            with patch(
                "PyQt6.QtWidgets.QFileDialog.getOpenFileName",
                return_value=(str(path), "Igor experiment (*.pxp *.h5xp)"),
            ):
                self.window.action_open_experiment.trigger()

            self.assertIsNone(self.window.project_path)
            self.assertTrue(self.window._experiment_has_unsaved_changes())
            self.assertEqual(
                [item.name for item in self.window.experiment.items()],
                ["packed_wave"],
            )
            self.assertEqual(
                self.window.statusBar().currentMessage(),
                "Imported /Packed Data from igor.h5xp (not imported: 1 text wave); "
                "save as .h5.",
            )
            imported = self.window.experiment.items()[0]
            np.testing.assert_array_equal(
                imported.stack.data[0],
                source_data.T,
            )
            self.assertEqual(imported.stack.source_path, str(path.resolve()))
            self.assertIn(path.resolve(), self.window._source_data_paths())

    def test_import_experiment_preserves_tree_and_resolves_conflicts(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / "parent.h5"
            source = Experiment()
            source_root_item = source.add_stack(
                ImageStack(np.zeros((1, 3, 4)), name="scan")
            )
            processed = source_root_item.stack.copy(deep=True)
            processed.data[:] = 5.0
            source.update_stack(source_root_item.item_id, processed)
            analysis = source.create_folder("Analysis")
            source.add_stack(
                ImageStack(np.ones((1, 3, 4)), name="scan"),
                parent_id=analysis.folder_id,
            )
            profile = xr.DataArray(
                [1.0, 2.0],
                dims=("distance",),
                coords={"distance": [0.0, 1.0]},
                attrs={"existing": "metadata"},
            )
            source.add_profile(
                profile,
                name="profile",
                kind="line profile",
                parent_id=analysis.folder_id,
            )
            save_experiment_hdf5(source, path)

            destination = self.window.experiment.create_folder("Destination")
            self.window.experiment.set_current_folder(destination.folder_id)
            self.window.experiment.add_stack(
                ImageStack(np.full((1, 3, 4), 9.0), name="scan")
            )
            self.window.experiment.create_folder(
                "Analysis",
                parent_id=destination.folder_id,
            )

            payload = {
                "source_path": str(path),
                "nodes": [
                    {"type": "folder", "id": source.root_folder_id}
                ],
            }
            self.window.import_experiment_nodes(
                payload,
                destination.folder_id,
            )
            self.window.import_experiment_nodes(
                payload,
                destination.folder_id,
            )

            root_items = self.window.experiment.items(destination.folder_id)
            self.assertEqual(
                [item.name for item in root_items],
                ["scan", "scan_0", "scan_1"],
            )
            imported_root = root_items[1]
            np.testing.assert_array_equal(imported_root.stack.data, 5.0)
            np.testing.assert_array_equal(
                imported_root.original_stack.data,
                0.0,
            )
            self.assertNotIn(
                "ParentExperiment",
                imported_root.stack.data_array.attrs,
            )
            self.assertNotIn(
                "ParentExperiment",
                imported_root.original_stack.data_array.attrs,
            )

            child_folders = self.window.experiment.folders(
                destination.folder_id
            )
            self.assertEqual(
                [folder.name for folder in child_folders],
                ["Analysis", "Analysis_0", "Analysis_1"],
            )
            first_import_folder = child_folders[1]
            imported_children = self.window.experiment.items(
                first_import_folder.folder_id
            )
            self.assertEqual(
                [item.name for item in imported_children],
                ["scan", "profile"],
            )
            imported_profile = imported_children[1]
            self.assertEqual(
                imported_profile.profile.attrs["existing"],
                "metadata",
            )
            self.assertNotIn(
                "ParentExperiment",
                imported_profile.profile.attrs,
            )

    def test_dropping_source_folder_into_data_browser_imports_subtree(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / "dropped.hdf5"
            source = Experiment()
            source.add_stack(
                ImageStack(np.zeros((1, 3, 4)), name="not-dropped")
            )
            source_folder = source.create_folder("Imported folder")
            source.add_stack(
                ImageStack(np.ones((1, 3, 4)), name="dropped"),
                parent_id=source_folder.folder_id,
            )
            save_experiment_hdf5(source, path)

            destination = self.window.experiment.create_folder("Destination")
            self.window._refresh_browser(select_id=destination.folder_id)
            tree = self.window.workspace.data_tree
            target = self.window.workspace._browser_nodes[
                ("folder", destination.folder_id)
            ]
            self.window.show()
            self.app.processEvents()
            mime_data = QMimeData()
            mime_data.setData(
                ExperimentSourceTree.MIME_TYPE,
                json.dumps(
                    {
                        "source_path": str(path),
                        "nodes": [
                            {
                                "type": "folder",
                                "id": source_folder.folder_id,
                            }
                        ],
                    }
                ).encode("utf-8"),
            )
            event = QDropEvent(
                QPointF(tree.visualItemRect(target).center()),
                Qt.DropAction.CopyAction,
                mime_data,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
            tree.dropEvent(event)
            self.app.processEvents()

            self.assertTrue(event.isAccepted())
            self.assertEqual(
                self.window.experiment.items(destination.folder_id),
                [],
            )
            imported_folder = self.window.experiment.folders(
                destination.folder_id
            )[0]
            self.assertEqual(imported_folder.name, "Imported folder")
            self.assertEqual(
                [
                    item.name
                    for item in self.window.experiment.items(
                        imported_folder.folder_id
                    )
                ],
                ["dropped"],
            )

    def test_import_experiment_remaps_copy_source_id(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / "copy-source.h5"
            source = Experiment()
            original = source.add_stack(
                ImageStack(np.ones((1, 3, 4)), name="source")
            )
            source.make_copy(original.item_id)
            save_experiment_hdf5(source, path)

            self.window.import_experiment_nodes(
                {
                    "source_path": str(path),
                    "nodes": [
                        {"type": "folder", "id": source.root_folder_id}
                    ],
                },
                self.window.experiment.root_folder_id,
            )

            imported_source, imported_copy = self.window.experiment.items()
            self.assertEqual(
                imported_copy.stack.data_array.attrs[COPY_METADATA_KEY][
                    "source_item_id"
                ],
                imported_source.item_id,
            )

    def _import_all(self, source: Experiment) -> dict:
        """Save ``source``, drag its top folder in; the new items by name."""
        before = {item.item_id for item in self.window.experiment.items()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / "other.h5"
            save_experiment_hdf5(source, path)
            self.window.import_experiment_nodes(
                {
                    "source_path": str(path),
                    "nodes": [{"type": "folder", "id": source.root_folder_id}],
                },
                self.window.experiment.root_folder_id,
            )
        return {
            item.name: item
            for item in self.window.experiment.items()
            if item.item_id not in before
        }

    def test_import_experiment_keeps_every_chunk(self) -> None:
        # Only the chunk shown came along, without a word.
        data = np.arange(3 * 2 * 4 * 5, dtype=np.float32).reshape(3, 2, 4, 5)
        source = Experiment()
        source.add_stack(
            ImageStack(data, name="pump probe").with_linear_axis_ranges(
                t_range=(-1.0, 3.0), axis_units={"t": "ps"}
            )
        )
        imported = self._import_all(source)["pump probe"]
        np.testing.assert_array_equal(imported.full_stack.data, data)
        self.assertEqual(imported.full_stack.t_coords.tolist(), [-1.0, 1.0, 3.0])
        self.assertEqual(imported.full_stack.axis_units("t"), "ps")
        np.testing.assert_array_equal(imported.original_stack.data, data)

    def test_import_experiment_keeps_links_between_datasets(self) -> None:
        # A saved profile finds its image by its id, which is another here.
        source = Experiment()
        images = [
            source.add_stack(ImageStack(np.full((1, 3, 4), value), name=name))
            for name, value in (("cp", 1.0), ("cm", 2.0))
        ]
        source.stack_items([item.item_id for item in images], name="both")
        line = xr.DataArray([1.0, 2.0], dims=("x",), coords={"x": [0.0, 1.0]})
        line.attrs["pyathina_analysis"] = {
            "source": {"item_id": images[1].item_id, "name": "cm"},
            "elsewhere": {"item_id": "an id of another experiment"},
        }
        source.add_profile(line, name="cm_zprof", kind="z profile")
        imported = self._import_all(source)
        ids = {name: item.item_id for name, item in imported.items()}
        self.assertNotEqual(ids["cm"], images[1].item_id)
        self.assertEqual(
            imported["cm_zprof"].metadata["pyathina_analysis"],
            {
                "source": {"item_id": ids["cm"], "name": "cm"},
                "elsewhere": {"item_id": "an id of another experiment"},
            },
        )
        self.assertEqual(
            [
                entry["source_item_id"]
                for entry in imported["both"].metadata["StackedImageSources"]
            ],
            [ids["cp"], ids["cm"]],
        )

    def test_import_experiment_keeps_a_renamed_dataset_with_its_backup(self) -> None:
        source = Experiment()
        item = source.add_stack(ImageStack(np.full((1, 3, 4), 5.0), name="xmcd"))
        source.create_backup(item.item_id)
        source.update_stack(
            item.item_id, ImageStack(np.full((1, 3, 4), 9.0), name="xmcd")
        )
        self.window.add_stack_to_experiment(ImageStack(np.zeros((1, 3, 4)), name="xmcd"))
        imported = self._import_all(source)
        # The name was taken; Restore finds a backup by its source's name.
        self.assertEqual(sorted(imported), ["xmcd_0", "xmcd_0_undo"])
        renamed = imported["xmcd_0"]
        self.window.restore_experiment_backup(renamed.item_id)
        np.testing.assert_array_equal(renamed.stack.data, np.full((1, 3, 4), 5.0))
        self.assertEqual(
            [item.name for item in self.window.experiment.items()], ["xmcd", "xmcd_0"]
        )

    def test_dropping_source_dataset_imports_into_current_folder(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / "single-item.h5"
            source = Experiment()
            source_folder = source.create_folder("Source folder")
            source_item = source.add_stack(
                ImageStack(np.ones((1, 3, 4)), name="single"),
                parent_id=source_folder.folder_id,
            )
            save_experiment_hdf5(source, path)

            destination = self.window.experiment.create_folder("Destination")
            self.window.set_current_data_folder(destination.folder_id)
            tree = self.window.workspace.data_tree
            self.window.show()
            self.app.processEvents()
            mime_data = QMimeData()
            mime_data.setData(
                ExperimentSourceTree.MIME_TYPE,
                json.dumps(
                    {
                        "source_path": str(path),
                        "nodes": [
                            {
                                "type": "dataset",
                                "id": source_item.item_id,
                            }
                        ],
                    }
                ).encode("utf-8"),
            )
            event = QDropEvent(
                QPointF(5.0, float(tree.viewport().height() - 2)),
                Qt.DropAction.CopyAction,
                mime_data,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )

            tree.dropEvent(event)
            self.app.processEvents()

            self.assertTrue(event.isAccepted())
            imported = self.window.experiment.items(destination.folder_id)
            self.assertEqual([item.name for item in imported], ["single"])
            self.assertNotIn("ParentExperiment", imported[0].metadata)


class BrowseExperimentSortingTests(unittest.TestCase):
    """The Browse experiment window sorts by a column's title (the user,
    2026-12-18: "Pressing size, or any other tag does not work")."""

    def test_columns_sort_and_folders_stay_on_top(self) -> None:
        from PyQt6.QtWidgets import QApplication

        from pyathina.browser_tree import ExperimentBrowserWindow
        from pyathina.experiment import Experiment

        self.app = QApplication.instance() or QApplication([])
        experiment = Experiment()
        experiment.create_folder("zfolder", parent_id=experiment.root_folder_id)
        for name, shape in (("wave10", (1, 10, 10)), ("wave2", (3, 20, 20)), ("Alpha", (1, 5, 5))):
            stack = ImageStack(np.zeros(shape, np.float32), name=name)
            experiment.add_stack(stack, name=name, kind="Igor wave", parent_id=experiment.root_folder_id)
        experiment.add_profile(
            xr.DataArray(np.zeros(7), dims=("x",)), name="prof", kind="Igor wave", parent_id=experiment.root_folder_id
        )
        window = ExperimentBrowserWindow(experiment, "/tmp/browse.pxp")
        self.addCleanup(window.deleteLater)
        tree = window.tree
        root = tree.topLevelItem(0)

        def names():
            return [root.child(index).text(0) for index in range(root.childCount())]

        self.assertEqual(names(), ["zfolder", "wave10", "wave2", "Alpha", "prof"])  # the file's order
        header = tree.header()
        window.show()
        QTest.qWait(20)

        def click(column):
            position = header.sectionViewportPosition(column) + header.sectionSize(column) // 2
            QTest.mouseClick(header.viewport(), Qt.MouseButton.LeftButton, pos=QPointF(position, header.height() / 2).toPoint())

        click(0)
        self.assertEqual(names(), ["zfolder", "Alpha", "prof", "wave2", "wave10"])  # wave2 before wave10
        click(0)
        self.assertEqual(names(), ["zfolder", "wave10", "wave2", "prof", "Alpha"])
        click(2)  # size: 56 B, 100 B, 400 B, 4.8 kB
        self.assertEqual(names(), ["zfolder", "prof", "Alpha", "wave10", "wave2"])
        tree.sortByColumn(2, Qt.SortOrder.DescendingOrder)
        self.assertEqual(names(), ["zfolder", "wave2", "wave10", "Alpha", "prof"])
        # Digits that are no numbers ("10²" raised ValueError in the sort).
        from pyathina.browser_tree import _natural_key

        self.assertLess(_natural_key("fit_2²"), _natural_key("fit_10²"))
        self.assertLess(_natural_key("x①"), _natural_key("x②"))
        tree.sortByColumn(1, Qt.SortOrder.AscendingOrder)  # by points: 7, 25, 100, 1200
        self.assertEqual(names(), ["zfolder", "prof", "Alpha", "wave10", "wave2"])

        # Without dragging: the button, Return or a double-click take the
        # selected rows; the filter shows the names that hold its text.
        taken = []
        window.take_requested.connect(taken.append)
        self.assertFalse(window.btn_take.isEnabled())
        wave2 = next(root.child(i) for i in range(root.childCount()) if root.child(i).text(0) == "wave2")
        tree.setCurrentItem(wave2)
        self.assertTrue(window.btn_take.isEnabled())
        window.btn_take.click()
        QTest.keyClick(tree, Qt.Key.Key_Return)  # the key itself: on the Mac Qt activates nothing for it
        self.assertEqual(len(taken), 2)
        self.assertEqual(taken[0]["nodes"][0]["type"], "dataset")
        self.assertEqual(taken[0]["source_path"], tree.source_path)
        tree.itemDoubleClicked.emit(wave2, 0)
        self.assertEqual(len(taken), 3)
        tree.itemDoubleClicked.emit(root.child(0), 0)  # a folder only opens
        self.assertEqual(len(taken), 3)
        tree.setCurrentItem(root.child(0))  # Return takes a folder too, as the window says
        QTest.keyClick(tree, Qt.Key.Key_Enter)
        self.assertEqual(taken[-1]["nodes"][0]["type"], "folder")
        tree.setCurrentItem(wave2)
        window.filter_edit.setText("WAVE")
        shown = [root.child(i).text(0) for i in range(root.childCount()) if not root.child(i).isHidden()]
        self.assertEqual(sorted(shown), ["wave10", "wave2"])
        # With the filter on, a folder (or Select All) stands for what shows.
        inner = experiment.create_folder("scans", parent_id=experiment.root_folder_id)
        for name in ("Fe_L3", "Fe_L2", "Co_L3"):
            experiment.add_stack(ImageStack(np.zeros((1, 2, 2), np.float32), name=name), name=name, kind="Igor wave", parent_id=inner.folder_id)
        filtered = ExperimentBrowserWindow(experiment, "/tmp/browse.pxp")
        self.addCleanup(filtered.deleteLater)
        filtered.filter_edit.setText("Fe_L3")
        filtered.tree.selectAll()
        nodes = filtered.tree.selected_nodes()
        self.assertEqual([(node["type"], node["path"].split("/")[-1]) for node in nodes], [("dataset", "Fe_L3")])
        filtered.filter_edit.clear()
        filtered.tree.clearSelection()
        scans = next(item for item in filtered.tree.findItems("scans", Qt.MatchFlag.MatchRecursive) if item.folder)
        scans.setSelected(True)
        self.assertEqual([node["type"] for node in filtered.tree.selected_nodes()], ["folder"])  # whole, nothing hidden
        window.filter_edit.clear()
        self.assertFalse(any(root.child(i).isHidden() for i in range(root.childCount())))
        # Every column shows whole: the type was cut off.
        self.assertLessEqual(sum(header.sectionSize(c) for c in range(4)), tree.viewport().width() + 2)


if __name__ == "__main__":
    unittest.main()
