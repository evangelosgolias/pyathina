"""Faults found in the tenth search for bugs (22 December 2026), hunter CK:
folders out of reach, raw files, saving where the file changed or is
protected, and everything that leaves athina as a file."""

from __future__ import annotations

import errno
import io
import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from stat import UF_IMMUTABLE
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

import h5py
import numpy as np
import tifffile
import unittest
from PyQt6.QtCore import QPointF
from PyQt6.QtWidgets import QWidget

from pyathina import batch_align, cli, file_checks
from pyathina import peak_fit as pf
from pyathina.analysis import source_metadata
from pyathina.angle_histogram import AngleSeriesWindow, count_angles
from pyathina.app import MainWindow
from pyathina.autosave import find_recoverable
from pyathina.domain_polar import DomainPolarPlotWindow, build_domain_polar_profile
from pyathina.experiment import Experiment
from pyathina.export_dialogs import csv_destination, export_folder, file_name, save_csv
from pyathina.figure_export import FIGURE_FORMATS, FigureSettings
from pyathina.io import find_files_matching, load_stack_auto, load_stacks_from_files
from pyathina.lineslice import LineSliceWindow
from pyathina.models import ImageStack
from pyathina.peak_fit_window import PeakFitWindow
from pyathina.project_io import load_experiment_hdf5, save_experiment_hdf5
from pyathina.quantify_window import QuantifyWindow
from pyathina.set_bar import SetResultsWindow
from pyathina.source_files import is_source_file, remember_raw_files
from pyathina.sum_rules_window import SumRulesWindow
from tests.cloud_drive import CloudDrive
from tests.full_disk import full_disk
from tests.main_window_case import MainWindowTestCase
from tests.qt_cleanup import dispose
from tests.test_sum_rules import fe_spectra


def stack(name: str = "scan", value: float = 1.0, shape=(2, 4, 5)) -> ImageStack:
    return ImageStack(np.full(shape, value, dtype=np.float32), name=name)


@contextmanager
def out_of_reach(folder: Path, error: int = errno.EACCES):
    """Nobody may look at ``folder`` (which is not really there) nor at what
    is in it: so answers a beamtime folder whose access has ended, and with
    other errors a server without a network."""
    real = os.stat

    def stat(path, *args, **options):
        if isinstance(path, (str, os.PathLike)) and Path(path).is_relative_to(folder):
            raise OSError(error, os.strerror(error), str(path))
        return real(path, *args, **options)

    with patch("os.stat", stat):
        yield


class TenthHuntCase(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.window._suppress_close_save_prompt = True
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name).resolve()
        for key in ("export/last_directory", "loader/root_path", "experiment/last_directory"):
            self.keep_setting(key)
        # What the message boxes say; one with buttons of its own that a test
        # does not expect fails it (it would wait for ever).
        self.said: list[str] = []
        for kind in ("information", "warning", "critical", "question"):
            self.replace(f"PyQt6.QtWidgets.QMessageBox.{kind}", lambda *box: self.said.append(box[2]))
        self.replace("PyQt6.QtWidgets.QMessageBox.exec", lambda box: self.fail(box.text()))

    def replace(self, target: str, function) -> None:
        patcher = patch(target, function)
        patcher.start()
        self.addCleanup(patcher.stop)

    def keep_setting(self, key: str) -> None:
        settings = self.window.settings
        before = settings.value(key, None)
        self.addCleanup(
            lambda: settings.remove(key) if before is None else settings.setValue(key, before)
        )

    def add(self, name: str = "scan", **options):
        """A dataset in an image window that is in front: (item, window)."""
        item = self.window.experiment.add_stack(stack(name, **options))
        self.window._refresh_browser(select_id=item.item_id)
        self.window.display_experiment_item(item.item_id)
        return item, self.window.stack_display_windows[item.item_id]


class FoldersOutOfReach(TenthHuntCase):
    def test_athina_starts_without_the_last_import_folder(self) -> None:
        # It ended with "Unexpected error" at every start.
        away = self.folder / "proposal" / "raw"
        self.window.settings.setValue("loader/root_path", str(away))
        for error in (errno.EACCES, errno.EINVAL, errno.ETIMEDOUT):
            with self.subTest(error=os.strerror(error)), out_of_reach(away, error):
                again = MainWindow()
                try:
                    self.assertEqual(again.workspace.root_edit.text(), str(Path.home().resolve()))
                finally:
                    again._suppress_close_save_prompt = True
                    dispose(again)
        # Not used this time, but not forgotten.
        self.assertEqual(self.window.settings.value("loader/root_path"), str(away))

    def test_exports_start_elsewhere_while_the_last_folder_is_away(self) -> None:
        # Export… showed an error and no dialog.
        away = self.folder / "proposal"
        _item, display = self.add()
        self.window.settings.setValue("export/last_directory", str(away))
        self.window.project_path = self.folder / "my.h5"
        offered = []
        with out_of_reach(away), patch(
            "pyathina.app_export.DatasetImageExportDialog",
            side_effect=lambda path, **_options: offered.append(path) or _Cancelled(),
        ), patch(
            "pyathina.stack_display.ExportGraphicsDialog",
            side_effect=lambda path, **_options: offered.append(path) or _Cancelled(),
        ):
            self.window.export_image_dialog()
            display.export_graphics()
        self.assertEqual(offered, [self.folder / "scan.tiff", Path.home() / "scan"])
        self.assertEqual(self.window.settings.value("export/last_directory"), str(away))

    def test_open_recent_lists_what_can_be_reached_and_forgets_only_deleted_files(self) -> None:
        window, away = self.window, self.folder / "server"
        paths = [self.folder / "here.h5", self.folder / "deleted.h5", away / "there.h5"]
        paths[0].write_bytes(b"x")
        window._recent_experiment_paths = [str(path) for path in paths]
        listed = lambda: [  # noqa: E731
            action.toolTip() for action in window.recent_experiments_menu.actions()
            if action.text()[:1].isdigit()
        ]
        with out_of_reach(away):
            window._rebuild_recent_experiments_menu()
        self.assertEqual(listed(), [str(paths[0])])
        self.assertEqual(window._recent_experiment_paths, [str(paths[0]), str(paths[2])])
        # Its disk is not plugged in: gone with its folder.
        window._rebuild_recent_experiments_menu()
        self.assertEqual(listed(), [str(paths[0])])
        away.mkdir()
        paths[2].write_bytes(b"x")
        window._rebuild_recent_experiments_menu()
        self.assertEqual(listed(), [str(paths[0]), str(paths[2])])

    def test_a_recent_experiment_that_is_away_is_not_forgotten_by_a_click(self) -> None:
        window, away = self.window, self.folder / "server" / "there.h5"
        gone = self.folder / "deleted.h5"
        window._recent_experiment_paths = [str(gone), str(away)]
        window._open_recent_experiment(str(away))
        self.assertIn("cannot be reached now", self.said.pop())
        window._open_recent_experiment(str(gone))
        self.assertIn("no longer exists", self.said.pop())
        self.assertEqual(window._recent_experiment_paths, [str(away)])

    def test_raw_data_on_a_server_that_is_away_do_not_stop_save_as(self) -> None:
        # On Windows Path.resolve() raises for a server without a network.
        away = self.folder / "server"
        item, _display = self.add()
        item.stack.source_path = item.original_stack.source_path = str(away / "scan.tif")
        real = Path.resolve

        def resolve(path, strict=False):
            if Path(path).is_relative_to(away):
                raise OSError(errno.EINVAL, "The network location cannot be reached")
            return real(path, strict)

        with patch.object(Path, "resolve", resolve):
            self.assertEqual(self.window._source_data_paths(), {away / "scan.tif"})
            self.assertTrue(self.window.save_experiment_file(self.folder / "copy.h5"))
            self.assertTrue(is_source_file(away / "scan.tif", {away / "scan.tif"}))
            self.assertFalse(is_source_file(self.folder / "scan.tif", {away / "scan.tif"}))


class RawFiles(TenthHuntCase):
    """No export writes onto a file the data came from."""

    def setUp(self) -> None:
        super().setUp()
        self.raw = self.folder / "scan.tiff"
        tifffile.imwrite(
            self.raw, np.arange(5 * 12 * 14, dtype=np.uint16).reshape(5, 12, 14), photometric="minisblack"
        )
        self.contents = self.raw.read_bytes()

    def picked(self, path: Path):
        """The Save dialog, in which the user picks ``path``."""
        return patch("PyQt6.QtWidgets.QFileDialog.getSaveFileName", return_value=(str(path), ""))

    def load(self, path: Path):
        self.window.load_workspace_paths([str(path)])
        return self.window.experiment.items()[-1]

    def in_folder(self, folder: Path) -> None:
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(folder)

    def test_the_command_line_notes_the_whole_path(self) -> None:
        # It kept "scan.tiff": Export > Image/stack offered the raw file.
        self.in_folder(self.folder)
        with patch("sys.stdout"):
            self.assertEqual(cli.main(["new", "e.h5"]), 0)
            self.assertEqual(cli.main(["import", "e.h5", "scan.tiff"]), 0)
        os.chdir(self.folder.anchor)
        self.assertTrue(self.window.open_experiment_file(self.folder / "e.h5", confirm_unsaved=False))
        item = self.window.experiment.items()[0]
        self.assertEqual(item.stack.source_path, str(self.raw))
        self.window._refresh_browser(select_id=item.item_id)
        self.window.settings.setValue("export/last_directory", str(self.folder))
        offered = []

        def press_save(dialog) -> int:
            offered.append(Path(dialog.edit_path.text()).name)
            dialog.accept()
            return dialog.result()

        with patch("pyathina.export_dialogs.DatasetImageExportDialog.exec", press_save):
            self.assertTrue(self.window.export_image_dialog())
        self.assertEqual(offered, ["scan_export.tiff"])
        self.assertEqual(self.raw.read_bytes(), self.contents)

    @unittest.skipIf(os.name == "nt", "Windows may not allow links")
    def test_the_command_line_imports_a_link_by_its_own_name(self) -> None:
        # It was named after the file it leads to, and not read at all when
        # that has no ending, as in a store of files by their checksums.
        self.in_folder(self.folder)
        stored = self.folder / "8c7dd922ad47"
        self.raw.rename(stored)
        self.raw.symlink_to(stored)
        with patch("sys.stdout"):
            self.assertEqual(cli.main(["new", "e.h5"]), 0)
            self.assertEqual(cli.main(["import", "e.h5", "scan.tiff"]), 0)
        self.assertTrue(self.window.open_experiment_file(self.folder / "e.h5", confirm_unsaved=False))
        (item,) = self.window.experiment.items()
        self.assertEqual(item.name, "scan.tiff")
        self.assertIn(stored, self.window._source_data_paths())

    def test_scripts_note_the_whole_path_too(self) -> None:
        self.in_folder(self.folder)
        np.save("other.npy", np.zeros((1, 12, 14)))
        self.assertEqual(load_stack_auto("scan.tiff").source_path, str(self.raw))
        joined = load_stacks_from_files(["scan.tiff", "other.npy"])
        files = [str(self.folder / "other.npy"), str(self.raw)]
        self.assertEqual(joined.data_array.attrs["source_files"], files)
        self.assertEqual(joined.source_path, str(self.folder))

    def test_the_picture_of_a_plane_profile(self) -> None:
        item = self.load(self.raw)
        self.window.display_experiment_item(item.item_id)
        display = self.window.stack_display_windows[item.item_id]
        display.viewer._set_line_roi_points(QPointF(2.0, 5.0), QPointF(11.0, 5.0))
        display.viewer.set_line_profile_defined(True)
        self.window.plot_line_slice(source_display=display)
        plane = self.window.line_slice_window
        with self.picked(self.raw):
            self.assertFalse(plane.save_displayed_image())
        self.assertIn("were loaded from scan.tiff", self.said.pop())
        self.assertEqual(self.raw.read_bytes(), self.contents)
        with patch(
            "PyQt6.QtWidgets.QFileDialog.getSaveFileName",
            return_value=(str(self.folder / "Co_778.9eV"), "TIFF Images (*.tif *.tiff)"),
        ):
            self.assertTrue(plane.save_displayed_image())
            self.assertEqual(tifffile.imread(self.folder / "Co_778.9eV.tif").dtype, np.uint8)
            # The dialog asked about another name, if at all.
            with patch("pyathina.export_dialogs.ask_replace_file", return_value=False) as asked:
                self.assertFalse(plane.save_displayed_image())
            self.assertEqual(asked.call_args.args[1].name, "Co_778.9eV.tif")
        # A full disk leaves the earlier picture.
        earlier = (self.folder / "Co_778.9eV.tif").read_bytes()
        with (
            self.picked(self.folder / "Co_778.9eV.tif"),
            full_disk(),
            self.assertLogs("pyathina.lineslice", "ERROR"),
        ):
            self.assertFalse(plane.save_displayed_image())
        self.assertIn(os.strerror(errno.ENOSPC), self.said.pop())
        self.assertEqual((self.folder / "Co_778.9eV.tif").read_bytes(), earlier)

    def test_a_dot_in_the_name_of_a_picture_is_no_ending(self) -> None:
        # Linux adds none itself: "Co_778.9eV", as TIFF, was a PNG file.
        for typed, kind, name, expected in (
            ("Co_778.9eV", "TIFF Images (*.tif *.tiff)", "Co_778.9eV.tif", "TIFF"),
            ("Co_778.9eV", "JPEG Images (*.jpg *.jpeg)", "Co_778.9eV.jpg", "JPEG"),
            ("Co_778.9eV", "PNG Images (*.png)", "Co_778.9eV.png", "PNG"),
            ("plane", "TIFF Images (*.tif *.tiff)", "plane.tif", "TIFF"),
            ("two.TIFF", "PNG Images (*.png)", "two.TIFF", "TIFF"),
            ("two.png", "TIFF Images (*.tif *.tiff)", "two.png", "PNG"),
        ):
            self.assertEqual(
                LineSliceWindow._image_save_format(self.folder / typed, kind),
                (self.folder / name, expected),
            )

    def test_a_table_never_replaces_the_spectra_it_came_from(self) -> None:
        spectrum = self.folder / "xas.csv"
        spectrum.write_text("Energy (eV),TEY\n700,1\n701,2\n702,3\n", encoding="utf-8")
        self.load(spectrum)
        window = self.window
        above = QWidget(window)  # a window of the main window's, and one of its own
        below = QWidget(above)
        for parent in (window, above, below):
            self.assertIsNone(csv_destination(parent, spectrum))
            self.assertIn("were loaded from xas.csv", self.said.pop())
            self.assertIsNone(csv_destination(parent, self.folder / "xas"))
            self.assertIn("were loaded from xas.csv", self.said.pop())
            self.assertEqual(
                csv_destination(parent, self.folder / "xas_fit"), self.folder / "xas_fit.csv"
            )
        self.assertEqual(self.said, [])

    def test_the_headless_alignment_keeps_its_input(self) -> None:
        self.in_folder(self.folder)
        for options in (["scan.tiff"], ["out.tif", "--save-shifts", str(self.raw)]):
            with patch("sys.stderr") as errors, self.assertRaises(SystemExit):
                batch_align.main(["scan.tiff", *options])
            self.assertIn("is the input", "".join(str(call.args[0]) for call in errors.write.call_args_list))
        self.assertEqual(self.raw.read_bytes(), self.contents)
        self.assertFalse((self.folder / "out.tif").exists())


class SavingWhereTheFolderWent(TenthHuntCase):
    def setUp(self) -> None:
        super().setUp()
        (self.folder / "run1").mkdir()
        self.old = self.folder / "run1" / "exp.h5"
        self.renamed = self.folder / "run1_Fe3O4" / "exp.h5"
        self.add("morning")
        self.assertTrue(self.window.save_experiment_file(self.old))
        self.old.parent.rename(self.renamed.parent)  # in the Finder
        self.window.experiment.add_stack(stack("afternoon"))
        self.window._mark_experiment_dirty("add_stack")

    @staticmethod
    def names(path: Path) -> list[str]:
        return [item.name for item in load_experiment_hdf5(path).items()]

    def save_as(self, path):
        """The Save As dialog, where the user picks ``path`` ("": Cancel)."""
        return patch("PyQt6.QtWidgets.QFileDialog.getSaveFileName", return_value=(str(path), ""))

    def test_save_says_so_and_asks_where(self) -> None:
        # The old folder was made again, and the renamed one kept the
        # experiment without the afternoon's work.
        with self.save_as("") as dialog:
            self.assertFalse(self.window.save_experiment())
        self.assertIn(f"{self.old.parent} is no longer there", self.said.pop())
        # Beside the renamed folder, under the experiment's own name.
        self.assertEqual(dialog.call_args.args[2], str(self.folder / "exp.h5"))
        self.assertEqual([path.name for path in self.folder.iterdir()], ["run1_Fe3O4"])
        self.assertEqual(self.names(self.renamed), ["morning"])
        self.assertTrue(self.window._experiment_data_dirty)
        with self.save_as(self.renamed):
            self.assertTrue(self.window.save_experiment())
        self.said.clear()
        self.assertEqual(self.names(self.renamed), ["morning", "afternoon"])
        self.assertEqual(self.window.project_path, self.renamed)
        self.assertFalse(self.old.parent.exists())
        self.assertTrue(self.window.save_experiment())  # as ever now
        self.assertEqual(self.said, [])

    def test_closing_with_save_takes_the_same_way(self) -> None:
        window = self.window
        window.show()
        window._suppress_close_save_prompt = False

        def press_save(box) -> int:
            next(button for button in box.buttons() if button.text() == "Save").click()
            return 0

        with patch("PyQt6.QtWidgets.QMessageBox.exec", press_save):
            with self.save_as(""):
                self.assertFalse(window.close())
            self.assertTrue(window.isVisible())
            self.assertEqual(len(self.said), 1)
            with self.save_as(self.folder / "kept.h5"):
                self.assertTrue(window.close())
        self.assertEqual(self.names(self.folder / "kept.h5"), ["morning", "afternoon"])
        self.assertFalse(self.old.parent.exists())

    def test_a_script_is_told_that_the_folder_is_gone(self) -> None:
        # session.save() made the old folder again, without a word.
        with self.assertRaisesRegex(FileNotFoundError, "no longer there"):
            self.window.script_session.save()
        self.assertFalse(self.old.parent.exists())
        self.window.script_session.save(self.renamed)
        self.assertEqual(self.names(self.renamed), ["morning", "afternoon"])

    def test_scripts_still_make_the_folder_they_name(self) -> None:
        path = self.folder / "new" / "folder" / "exp.h5"
        self.assertEqual(self.window.script_session.save(path), path)


class TwoAthinas(TenthHuntCase):
    """One experiment open in two athinas: two computers with a cloud drive,
    or a colleague and a share."""

    def setUp(self) -> None:
        super().setUp()
        self.path = self.folder / "exp.h5"
        self.window.experiment.add_stack(stack("start"))
        self.assertTrue(self.window.save_experiment_file(self.path))
        self.other = MainWindow()
        self.other._suppress_close_save_prompt = True
        self.addCleanup(dispose, self.other)
        self.assertTrue(self.other.open_experiment_file(self.path, confirm_unsaved=False))
        self.asked: list[str] = []
        self.default = None

    def answers(self, *texts: str):
        """Message boxes with buttons of their own: ``texts`` are pressed in
        turn; any more box is a failure."""
        left = list(texts)

        def press(box) -> int:
            self.asked.append(box.text())
            self.default = box.defaultButton().text()
            wanted = left.pop(0)
            next(button for button in box.buttons() if button.text() == wanted).click()
            return 0

        return patch("PyQt6.QtWidgets.QMessageBox.exec", press)

    def work(self, window, name: str) -> None:
        window.experiment.add_stack(stack(name))
        window._mark_experiment_dirty("add_stack")

    def names(self, path: Path | None = None) -> list[str]:
        return [item.name for item in load_experiment_hdf5(path or self.path).items()]

    def test_the_second_save_asks_before_it_replaces_the_first(self) -> None:
        # The file held only the second one's work, without a word.
        with self.answers():
            self.work(self.other, "theirs")
            self.assertTrue(self.other.save_experiment())
            self.work(self.other, "theirs too")
            self.assertTrue(self.other.save_experiment())
        self.work(self.window, "mine")
        with self.answers("Cancel"):
            self.assertFalse(self.window.save_experiment())
        self.assertEqual(self.asked, [
            "exp.h5 has been saved by another athina since you opened it here. "
            "Saving now replaces that version."
        ])
        self.assertEqual(self.default, "Save As…")
        self.assertEqual(self.names(), ["start", "theirs", "theirs too"])
        self.assertTrue(self.window._experiment_data_dirty)
        with self.answers("Replace"):
            self.assertTrue(self.window.save_experiment())
        self.assertEqual(self.names(), ["start", "mine"])
        with self.answers():  # its own version now
            self.assertTrue(self.window.save_experiment())
        copy = self.folder / "theirs.h5"
        with self.answers("Save As…"), patch(
            "PyQt6.QtWidgets.QFileDialog.getSaveFileName", return_value=(str(copy), "")
        ):
            self.assertTrue(self.other.save_experiment())
        self.assertEqual(self.names(), ["start", "mine"])
        self.assertEqual(self.names(copy), ["start", "theirs", "theirs too"])
        self.assertEqual(self.other.project_path, copy)
        # Back onto the first file, which this athina had open before.
        with self.answers("Cancel"), patch(
            "PyQt6.QtWidgets.QFileDialog.getSaveFileName", return_value=(str(self.path), "")
        ):
            self.assertFalse(self.other.save_experiment_as_dialog())
        self.assertEqual(self.names(), ["start", "mine"])
        # Read again, by Revert or Open, it is the version last seen.
        with self.answers():
            self.assertTrue(self.window.save_experiment())
            self.assertTrue(self.other.open_experiment_file(self.path, confirm_unsaved=False))
            self.assertTrue(self.other.save_experiment())

    def test_closing_with_save_asks_too(self) -> None:
        self.assertTrue(self.other.save_experiment())
        window = self.window
        window.show()
        window._suppress_close_save_prompt = False
        self.work(window, "mine")
        with self.answers("Save", "Cancel"):
            self.assertFalse(window.close())
        self.assertTrue(window.isVisible())
        self.assertEqual(self.names(), ["start"])
        with self.answers("Save", "Replace"):
            self.assertTrue(window.close())
        self.assertEqual(self.names(), ["start", "mine"])

    def test_the_id_decides_not_the_dates(self) -> None:
        # A cloud drive, or a copy put in its place, changes the dates only.
        copy = self.folder / "copy.h5"
        shutil.copyfile(self.path, copy)
        os.replace(copy, self.path)
        os.utime(self.path, (1_700_000_000, 1_700_000_000))
        with self.answers():
            self.assertTrue(self.window.save_experiment())

    def test_a_copy_is_an_experiment_of_its_own(self) -> None:
        copy = self.folder / "copy.h5"
        shutil.copyfile(self.path, copy)
        with self.answers():
            self.assertTrue(self.other.open_experiment_file(copy, confirm_unsaved=False))
            for window in (self.window, self.other, self.window, self.other):
                self.work(window, "work")
                self.assertTrue(window.save_experiment())

    def test_a_file_restored_from_a_backup_is_another_version(self) -> None:
        backup = self.folder / "backup.h5"
        shutil.copy2(self.path, backup)
        self.work(self.window, "mine")
        with self.answers():
            self.assertTrue(self.window.save_experiment())
        shutil.copy2(backup, self.path)
        with self.answers("Cancel"):
            self.assertFalse(self.window.save_experiment())
        self.assertEqual(len(self.asked), 1)

    def without_id(self, path: Path) -> None:
        """As athina 1.50 and earlier write it."""
        with h5py.File(path, "r+") as h5:
            del h5.attrs["save_id"]

    def test_files_of_older_athinas_go_by_their_size(self) -> None:
        self.without_id(self.path)
        self.assertTrue(self.other.open_experiment_file(self.path, confirm_unsaved=False))
        os.utime(self.path, (1_700_000_000, 1_700_000_000))
        with self.answers():
            self.assertTrue(self.other.save_experiment())
        # An older athina saves it: the id is gone.
        larger = Experiment()
        larger.add_stack(stack("much more", shape=(3, 60, 50)))
        save_experiment_hdf5(larger, self.path)
        self.without_id(self.path)
        with self.answers("Cancel", "Cancel"):
            self.assertFalse(self.other.save_experiment())
            self.assertFalse(self.window.save_experiment())
        self.assertEqual(len(self.asked), 2)

    def test_a_file_that_cannot_be_read(self) -> None:
        size = self.path.stat().st_size
        self.path.write_bytes(b"\0" * size)
        with self.answers():  # nothing to keep, as before
            self.assertTrue(self.window.save_experiment())
        self.path.write_bytes(b"\0" * (2 * size))
        with self.answers("Cancel"):
            self.assertFalse(self.window.save_experiment())
        self.path.unlink()
        with self.answers():
            self.assertTrue(self.window.save_experiment())

    def test_a_file_that_is_online_only_is_not_read(self) -> None:
        drive = CloudDrive(self, self.path)
        with self.answers():
            self.assertTrue(self.window.save_experiment())  # as last seen
        drive.add(self.path)
        os.utime(self.path, (1_700_000_000, 1_700_000_000))
        with self.answers("Cancel"):
            self.assertFalse(self.window.save_experiment())
        self.assertEqual(len(self.asked), 1)
        self.assertEqual((drive.read_early, drive.downloads), ([], []))

    def test_the_console_does_not_replace_what_the_other_saved(self) -> None:
        # session.save() wrote over it without a word.
        self.work(self.other, "theirs")
        self.assertTrue(self.other.save_experiment())
        for path in (None, self.path):
            with self.assertRaisesRegex(ValueError, "saved by another athina"):
                self.window.script_session.save(path)
        self.assertEqual(self.names(), ["start", "theirs"])
        self.window.script_session.save(self.folder / "mine.h5")
        self.assertEqual(self.names(self.folder / "mine.h5"), ["start"])

    def test_the_console_saves_what_is_typed_in_open_windows(self) -> None:
        # As File > Save does: text of an open notebook was not in the file.
        notebook = self.window.experiment.add_notebook("Log", "first line")
        self.window.show_notebook(notebook.notebook_id)
        self.window.notebook_windows[notebook.notebook_id].text_edit.setPlainText("first line, and more")
        self.window.script_session.save()
        self.assertEqual([one.text for one in load_experiment_hdf5(self.path).notebooks()], ["first line, and more"])

    def test_what_the_console_saves_is_this_athinas_own(self) -> None:
        self.work(self.window, "mine")
        self.window.script_session.save()
        with self.answers():
            self.assertTrue(self.window.save_experiment())

    def test_a_recovered_experiment_knows_what_its_session_saw(self) -> None:
        def recovered():
            """A new session, with the copy the window's session left."""
            window = self.window
            window.autosave.configure(True, 10)
            self.work(window, "lost")
            self.assertTrue(window.autosave.autosave_if_changed())
            window.autosave.wait()
            with patch("pyathina.autosave._process_alive", return_value=False):
                entry = next(
                    entry for entry in find_recoverable()
                    if entry["path"] == window.autosave.recovery_path()
                )
            fresh = MainWindow()
            fresh._suppress_close_save_prompt = True
            self.addCleanup(dispose, fresh)
            self.assertTrue(fresh._recover_autosave(entry))
            self.assertEqual(fresh.project_path, self.path)
            return fresh

        with self.answers():
            self.assertTrue(recovered().save_experiment())
            self.assertTrue(self.window.open_experiment_file(self.path, confirm_unsaved=False))
        fresh = recovered()
        with self.answers():
            self.assertTrue(self.other.open_experiment_file(self.path, confirm_unsaved=False))
            self.assertTrue(self.other.save_experiment())
        with self.answers("Cancel"):
            self.assertFalse(fresh.save_experiment())
        self.assertEqual(len(self.asked), 1)


class ProtectedExperiments(TenthHuntCase):
    def setUp(self) -> None:
        super().setUp()
        self.path = self.folder / "final.h5"
        self.window.experiment.add_stack(stack("start"))
        self.assertTrue(self.window.save_experiment_file(self.path))
        self.contents = self.path.read_bytes()
        self.window.experiment.add_stack(stack("more"))
        self.window._mark_experiment_dirty("add_stack")

    def protections(self):
        """(name, protect, take off) of this system."""
        yield "read-only", lambda: os.chmod(self.path, 0o444), lambda: os.chmod(self.path, 0o644)
        if hasattr(os, "chflags"):  # Locked, in the Finder
            yield (
                "locked", lambda: os.chflags(self.path, UF_IMMUTABLE), lambda: os.chflags(self.path, 0)
            )

    def test_save_leaves_them_alone_and_offers_another_name(self) -> None:
        # Replaced without a word where the folder allows it; on Windows each
        # try left a copy of the whole experiment beside the file.
        copy = self.folder / "final 2.h5"
        said = []

        def press(box) -> int:
            said.append(box.text())
            next(button for button in box.buttons() if button.text() == self.answer).click()
            return 0

        for name, protect, take_off in self.protections():
            with self.subTest(name), patch(
                "PyQt6.QtWidgets.QMessageBox.exec", press
            ), patch("PyQt6.QtWidgets.QFileDialog.getSaveFileName", return_value=(str(copy), "")):
                protect()
                try:
                    self.answer = "Cancel"
                    self.assertFalse(self.window.save_experiment())
                    self.assertIn("final.h5 is write-protected", said.pop())
                    self.assertEqual([path.name for path in self.folder.iterdir()], ["final.h5"])
                    self.answer = "Save As…"
                    self.assertTrue(self.window.save_experiment())
                    self.assertEqual(self.window.project_path, copy)
                    self.assertEqual(self.path.read_bytes(), self.contents)
                finally:
                    take_off()
                self.window.project_path = self.path
                copy.unlink()

    def test_scripts_are_told_so(self) -> None:
        os.chmod(self.path, 0o444)
        self.addCleanup(os.chmod, self.path, 0o644)
        with self.assertRaisesRegex(PermissionError, "final.h5 is write-protected"):
            save_experiment_hdf5(self.window.experiment, self.path)
        self.assertEqual([path.name for path in self.folder.iterdir()], ["final.h5"])

    def test_a_save_that_fails_leaves_no_read_only_copy(self) -> None:
        # Protected while it was written: Windows deletes no read-only file.
        unlink = Path.unlink

        def as_windows(path, missing_ok=False):
            if path.exists() and not path.stat().st_mode & 0o200:
                raise PermissionError(errno.EACCES, "Access is denied", str(path))
            unlink(path, missing_ok=missing_ok)

        def refuse(temporary, _destination):
            os.chmod(temporary, 0o444)
            raise PermissionError(errno.EACCES, "Access is denied")

        with patch.object(Path, "unlink", as_windows), patch(
            "pyathina.project_io.os.replace", refuse
        ), self.assertRaisesRegex(PermissionError, "Access is denied"):
            save_experiment_hdf5(self.window.experiment, self.path)
        self.assertEqual([path.name for path in self.folder.iterdir()], ["final.h5"])


class FiguresOnAFullDisk(TenthHuntCase):
    OLD = b"the figure of last week"

    def full_disk(self):
        """Half of what is written fits."""

        class File:
            def __init__(self, path, mode) -> None:
                self.file = open(path, mode)

            def __enter__(self):
                return self

            def __exit__(self, *_error) -> None:
                self.file.close()

            def write(self, data) -> None:
                self.file.write(bytes(data)[: len(data) // 2])
                raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

        return patch("pyathina.figure_export.open", File, create=True)

    def test_the_older_figure_stays_and_the_reason_is_told(self) -> None:
        # A PDF or SVG file was cut off, with "Exported figure.pdf".
        _item, display = self.add()
        for name, suffix in FIGURE_FORMATS.items():
            path = self.folder / f"figure{suffix}"
            path.write_bytes(self.OLD)
            settings = FigureSettings(format=name, width_pt=200.0, dpi=72.0)
            with self.subTest(name), self.full_disk(), self.assertRaisesRegex(
                ValueError, f"could not write the {name} file .*: {os.strerror(errno.ENOSPC)}"
            ):
                display.write_figure(path, settings)
            self.assertEqual(path.read_bytes(), self.OLD)
            self.assertEqual([file.name for file in self.folder.iterdir()], [path.name])
            display.write_figure(path, settings)
            self.assertGreater(path.stat().st_size, 1000)
            path.unlink()

    def test_the_picture_of_the_slice_viewer(self) -> None:
        item, _display = self.add()
        self.window.open_slice_viewer([item.item_id])
        viewer = self.window.slice_viewer_windows[item.item_id]
        path = self.folder / "slices.png"
        path.write_bytes(self.OLD)
        with patch("PyQt6.QtWidgets.QFileDialog.getSaveFileName", return_value=(str(path), "")):
            with self.full_disk():
                self.assertFalse(viewer.export_graphics())
            self.assertIn(os.strerror(errno.ENOSPC), self.said.pop())
            self.assertEqual(path.read_bytes(), self.OLD)
            self.assertTrue(viewer.export_graphics())
        self.assertTrue(path.read_bytes().startswith(b"\x89PNG"))

    def test_a_figure_that_is_protected_stays(self) -> None:
        _item, display = self.add()
        path = self.folder / "figure.png"
        path.write_bytes(self.OLD)
        with patch("pyathina.figure_export.os.access", return_value=False), self.assertRaisesRegex(
            ValueError, "could not write the PNG file"
        ):
            display.write_figure(path, FigureSettings(width_pt=200.0, dpi=72.0))
        self.assertEqual(path.read_bytes(), self.OLD)

    @unittest.skipIf(os.name == "nt", "links and permissions of the Mac and Linux")
    def test_a_link_and_the_permissions_stay(self) -> None:
        _item, display = self.add()
        path, link = self.folder / "figure.png", self.folder / "link.png"
        path.write_bytes(self.OLD)
        path.chmod(0o640)
        link.symlink_to(path)
        display.write_figure(link, FigureSettings(width_pt=200.0, dpi=72.0))
        self.assertTrue(link.is_symlink())
        self.assertTrue(path.read_bytes().startswith(b"\x89PNG"))
        self.assertEqual(path.stat().st_mode & 0o777, 0o640)


class ANameTypedAlone(TenthHuntCase):
    def setUp(self) -> None:
        super().setUp()
        self.offered, self.started_in = self.folder / "figures", self.folder / "started here"
        for folder in (self.offered, self.started_in):
            folder.mkdir()
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.started_in)
        self.window.settings.setValue("export/last_directory", str(self.offered))
        _item, self.display = self.add()

    def typed(self, text: str):
        """Both export dialogs, in whose path field the user types ``text``."""

        def press_save(dialog) -> int:
            dialog.edit_path.setText(text)
            dialog.accept()
            return dialog.result()

        return patch("pyathina.export_dialogs.QDialog.exec", press_save)

    def test_it_goes_to_the_folder_offered(self) -> None:
        # It went to where athina was started, "Exported scan to fig1.tiff".
        with self.typed("fig1"):
            self.assertTrue(self.window.export_image_dialog())
            self.assertEqual(self.window.statusBar().currentMessage(), "Exported scan to fig1.tiff")
            self.assertTrue(self.display.export_graphics())
            self.assertTrue(self.display.findChild(QWidget, "window_message").accessibleDescription().startswith("Exported fig1.png ("))
        self.assertEqual({path.name for path in self.offered.iterdir()}, {"fig1.tiff", "fig1.png"})
        self.assertEqual(list(self.started_in.iterdir()), [])
        self.assertEqual(self.window.settings.value("export/last_directory"), str(self.offered))

    def test_a_folder_that_is_typed_stays_and_is_told(self) -> None:
        elsewhere = self.folder / "elsewhere"
        elsewhere.mkdir()
        with self.typed(str(elsewhere / "fig1")):
            self.assertTrue(self.window.export_image_dialog())
            self.assertEqual(
                self.window.statusBar().currentMessage(), f"Exported scan to fig1.tiff in {elsewhere}"
            )
            self.window.settings.setValue("export/last_directory", str(self.offered))
            self.assertTrue(self.display.export_graphics())
            self.assertIn(f"Exported fig1.png in {elsewhere} (", self.display.findChild(QWidget, "window_message").accessibleDescription())
        self.assertEqual({path.name for path in elsewhere.iterdir()}, {"fig1.tiff", "fig1.png"})

    def test_a_remembered_folder_without_its_path_is_not_used(self) -> None:
        # What such an export left behind: the next ones went there too.
        self.window.settings.setValue("export/last_directory", ".")
        self.assertEqual(export_folder(self.offered), self.offered)
        self.assertEqual(export_folder(), Path.home())


class Tables(TenthHuntCase):
    """The CSV exports, each through its button."""

    NAME = "scan_0042.h5:/entry/data"  # as athina names what it loads from HDF5
    SAFE = "scan_0042.h5__entry_data"

    def exports(self):
        """(the name offered, the action), with a window of each kind."""
        window = self.window
        rows, columns = np.indices((12, 14))
        angles = np.where(columns < 7, 60.0, -30.0) + 0.0 * rows
        item = window.experiment.add_stack(ImageStack(angles[None], name=self.NAME))
        window._refresh_browser(select_id=item.item_id)
        window.display_experiment_item(item.item_id)
        display = window.stack_display_windows[item.item_id]
        window._set_active_window(item.item_id, display)
        window.open_particle_analysis()
        yield f"{self.SAFE}_particles", window.particle_analysis_windows[-1].export_csv
        window.show_angle_histogram()
        window.angle_histogram_window.refresh()
        yield f"{self.SAFE}_angles", window.angle_histogram_window.save_data
        series = AngleSeriesWindow(
            [("a", count_angles(angles))], colors=None, radius="percent", area_true=False,
            labels=[], title="Angles", parent=window,
        )
        yield "angle_histograms", series._save_data
        window.open_arrow_map_dialog()
        yield f"{self.SAFE}_arrows", lambda: window._export_arrow_map_csv(display)
        polar = DomainPolarPlotWindow(
            build_domain_polar_profile(angles, np.ones_like(angles)),
            {"title": "polar", "periodicity": 180, "statistic": "mean", "direction": "ccw",
             "zero_location": "E", "color": "#1565c0", "fill": True, "show_points": False},
            "angle", "radius", window,
        )
        yield "domain_polar", polar._save_data
        x = np.linspace(80.0, 92.0, 121)
        fit = PeakFitWindow(
            x, 100.0 + pf.gaussian(x, 84.0, 1000.0, 1.0), parent=window, x_label="Binding energy (eV)",
            source_name=f"Z profile (mean ROI intensity) | {self.NAME}",
        )
        yield f"{self.SAFE}_fit", fit._export_clicked
        energies, plus, minus = fe_spectra()
        rules = SumRulesWindow(parent=window)
        rules.set_spectra(energies, plus, minus, names=(self.NAME, "minus"))
        yield f"{self.SAFE}_sum_rules", rules._export_clicked
        quantify = QuantifyWindow(lambda: [], parent=window)
        quantify.refresh_fits()
        yield "atomic_percent", quantify._export_clicked
        results = SetResultsWindow(
            "Fits of the set", lambda _exact: (["Spectrum"], [("1", ["first"])]),
            file_name="set_fits.csv", parent=fit,
        )
        yield "set_fits", results._export_clicked

    def test_every_table_is_offered_a_name_that_can_be_one(self) -> None:
        # Peak fitting offered "Z profile (…) | XAS_fit.csv", which Windows
        # refuses, and five of them a folder that is not there for HDF5 data.
        self.window.settings.setValue("export/last_directory", str(self.folder))
        for name, export in self.exports():
            path = self.folder / f"{name}.csv"
            with self.subTest(name), patch(
                "PyQt6.QtWidgets.QFileDialog.getSaveFileName", return_value=(str(path), "")
            ) as dialog:
                export()
                self.assertEqual(dialog.call_args.args[2], str(path))
                self.assertGreater(path.stat().st_size, 10)
        self.assertEqual(self.said, [])

    def test_a_table_that_cannot_be_written_is_told(self) -> None:
        # "Unexpected error", with the path of a log file.
        def in_use(path, *_args, **_options):
            raise PermissionError(errno.EACCES, "Permission denied", str(path))

        for name, export in self.exports():
            gone = self.folder / "renamed" / "table.csv"
            with self.subTest(name), patch(
                "PyQt6.QtWidgets.QFileDialog.getSaveFileName", return_value=(str(gone), "")
            ):
                export()
                self.assertIn(f"table.csv could not be written in {gone.parent}: ", self.said.pop())
                self.assertEqual(self.said, [])
        with patch("PyQt6.QtWidgets.QFileDialog.getSaveFileName", return_value=(str(gone), "")):
            self.assertIsNone(save_csv(self.window, "Export", "table", in_use))
        self.assertIn("Is it open in another program, such as Excel?", self.said.pop())

    def test_the_next_export_starts_where_the_table_went(self) -> None:
        path = self.folder / "table.csv"
        with patch("PyQt6.QtWidgets.QFileDialog.getSaveFileName", return_value=(str(path), "")):
            self.assertEqual(save_csv(None, "Export", "table", lambda path: path.write_text("a")), path)
        self.assertEqual(export_folder(), self.folder)

    def test_file_names(self) -> None:
        for name, expected in (
            ("XAS 700.5 eV", "XAS 700.5 eV"), ("µ±σ (Å⁻¹)", "µ±σ (Å⁻¹)"),
            ("a:b/c\\d*e?f\"g<h>i|j\nk", "a_b_c_d_e_f_g_h_i_j_k"), ("  ", "dataset"),
        ):
            self.assertEqual(file_name(name), expected)
        self.assertEqual(file_name("", "image"), "image")


class FilesOfAnotherComputer(TenthHuntCase):
    """An experiment made on Windows and opened on a Mac, or the other way
    round: its data came from files that are not here."""

    THERE = "/Users/me/data/scan.tif" if os.name == "nt" else r"C:\data\2026-12\scan.tif"

    def test_new_results_name_the_file_as_it_stands(self) -> None:
        # The folder athina was started from stood before it.
        item, _display = self.add()
        other = self.window.experiment.add_stack(stack("other"))
        item.stack.source_path = item.original_stack.source_path = self.THERE
        here = self.folder / "here.tif"
        other.stack.source_path = other.original_stack.source_path = str(here)
        self.assertEqual(source_metadata(item)["system_path"], self.THERE)
        self.assertEqual(source_metadata(other)["system_path"], str(here))
        joined = stack("joined")
        remember_raw_files(joined, [item, other])
        self.assertEqual(
            joined.data_array.attrs["pyathina_raw_files"], sorted([self.THERE, str(here)])
        )
        files = self.window._source_data_paths()
        self.assertEqual(files, {Path(self.THERE), here})
        self.assertFalse(is_source_file(self.folder / "scan.tif", files))
        self.assertTrue(is_source_file(here, files))

    def test_paths_of_both_systems(self) -> None:
        for path in (r"C:\data\a.tif", "C:/data/a.tif", r"\\server\share\a.tif", "//server/share/a.tif"):
            self.assertEqual(file_checks.is_foreign(path), os.name != "nt", path)
            if os.name != "nt":  # Qt gives a share's files with two slashes
                self.assertEqual(file_checks.path_note(path), path)
        self.assertEqual(file_checks.is_foreign("/Users/me/a.tif"), os.name == "nt")
        for path in ("a.tif", "data/a.tif", self.folder / "a.tif"):
            self.assertFalse(file_checks.is_foreign(path), path)
        self.assertEqual(file_checks.path_note("a.tif"), str(Path.cwd().resolve() / "a.tif"))


class CommandLineOnWindows(unittest.TestCase):
    def test_a_name_that_the_code_page_does_not_have(self) -> None:
        # "pyathina cli import … > log.txt" said "error: 'charmap' codec can't
        # encode character" after it had saved the import.
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            np.save(folder / "Δφ µ.npy", np.ones((3, 4)))
            path = folder / "e.h5"
            for command, code_page in (
                (["new", path], "cp1252"),
                (["import", path, folder / "Δφ µ.npy"], "cp1252"),
                (["list", path], "cp1252"),
                (["list", path], "utf-8"),
            ):
                written = io.BytesIO()
                output = io.TextIOWrapper(written, encoding=code_page)
                with patch("sys.stdout", output), patch("sys.stderr", io.StringIO()) as errors:
                    self.assertEqual(cli.main([str(word) for word in command]), 0, errors.getvalue())
                    output.flush()
                text = written.getvalue().decode(code_page)
                if command[0] != "new":
                    name = "Δφ µ.npy" if code_page == "utf-8" else r"\u0394\u03c6 µ.npy"
                    self.assertIn(name, text)
            self.assertEqual([item.name for item in load_experiment_hdf5(path).items()], ["Δφ µ.npy"])


class _Cancelled:
    """A dialog the user cancels."""

    def exec(self) -> int:
        return 0

    def deleteLater(self) -> None:  # noqa: N802 (Qt API)
        pass


class FileChecks(unittest.TestCase):
    def test_a_whole_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory).resolve()
            self.assertEqual(file_checks.whole_path(folder / "a" / ".." / "b.h5"), folder / "b.h5")
        self.assertEqual(file_checks.whole_path("~"), Path.home().resolve())
        self.assertEqual(file_checks.whole_path("scan.tif"), Path.cwd().resolve() / "scan.tif")
        # Path.expanduser raises for a user that does not exist.
        self.assertEqual(file_checks.whole_path("~nobody such/x").name, "x")

    @unittest.skipIf(os.name == "nt", "Windows looks at files past the stand-in")
    def test_one_file_nobody_may_look_at_does_not_hide_the_others(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory).resolve()
            for name in ("a_1.tif", "a_2.tif", "a_3.tif"):
                (folder / name).write_bytes(b"x")
            with out_of_reach(folder / "a_2.tif"):
                found = find_files_matching(folder, "a_*")
            self.assertEqual([path.name for path in found], ["a_1.tif", "a_3.tif"])


if __name__ == "__main__":
    unittest.main()
