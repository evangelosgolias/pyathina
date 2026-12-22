"""Loading files that a cloud drive (OneDrive, iCloud Drive) keeps online
only: none is read before it is downloaded in the background, since a read on
the GUI thread froze athina until the drive had fetched it, and what loads is
what would load if the files were on this computer."""

from __future__ import annotations

import os
import shutil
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
from PIL import Image
from PyQt6.QtCore import QPoint, QTimer
from PyQt6.QtWidgets import QMessageBox, QProgressDialog

from pyathina.experiment import Experiment
from pyathina.hdf5_profile_dialog import HDF5ImportProfileDialog
from pyathina.io import find_files_matching, list_folder_stack_files, load_dat_folder
from pyathina.models import ImageStack
from pyathina.project_io import save_experiment_hdf5
from tests.cloud_drive import CloudDrive
from tests.main_window_case import MainWindowTestCase
from tests.test_elmitec import _write_fixture as write_dat
from tests.test_softimax_files import write_stxm_header, write_xim

SEPARATE, STACK = "Import as separate datasets", "Import as one stack"
OPEN, BROWSE = "Open this experiment", "Browse its datasets…"


def write_scan(folder: Path, name: str, energy: float = 700.0) -> None:
    """An STXM scan of one image: its header and its counts."""
    write_stxm_header(
        folder / f"{name}.hdr", x=np.linspace(0, 1, 5), y=np.linspace(0, 1, 4),
        energies=[energy],
    )
    write_xim(folder / f"{name}_a.xim", np.arange(20).reshape(4, 5))


def write_text(path: Path) -> None:
    path.write_text("700 1\n701 2\n702 5\n", encoding="utf-8")


class CloudLoadingTests(MainWindowTestCase):
    def setUp(self) -> None:
        super().setUp()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name).resolve()
        # What the message boxes said (a real one would wait for an answer).
        self.errors: list[tuple[str, str]] = []
        self.said: list[str] = []

        def error(_parent, title, text) -> None:
            self.errors.append((title, text))

        box = "PyQt6.QtWidgets.QMessageBox."
        for patcher in (
            patch(box + "critical", side_effect=error),
            patch(box + "warning", side_effect=error),
            patch(
                box + "information",
                side_effect=lambda _parent, _title, text: self.said.append(text),
            ),
            patch("pyathina.app_loading.logger"),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def start_anew(self) -> None:
        self.window._mark_experiment_clean()
        self.window.create_new_experiment()
        self.errors.clear()
        self.said.clear()

    def names(self) -> list[str]:
        return sorted(item.name for item in self.window.experiment.items())

    def finish(self) -> None:
        """Wait until every download and search is done."""
        window = self.window
        self.assertTrue(
            self._wait_until(lambda: not window._downloads and not window._background_calls)
        )

    def files(self) -> list[Path]:
        return sorted(self.folder.iterdir())

    def test_quitting_asks_while_files_are_downloaded(self) -> None:
        # athina quit without a word, and the files were not loaded.
        window = self.window
        np.save(self.folder / "image.npy", np.ones((3, 4)))
        drive = CloudDrive(self, *self.files())
        drive.hold()
        self.addCleanup(drive.let_go)
        window.import_dropped_files([str(self.folder / "image.npy")], "")
        window._suppress_close_save_prompt = False
        self.addCleanup(setattr, window, "_suppress_close_save_prompt", True)

        def close() -> tuple[int, int]:
            """Asked about the work still running, asked whether to save."""
            with patch(
                "PyQt6.QtWidgets.QMessageBox.question",
                return_value=QMessageBox.StandardButton.Cancel,
            ) as work, patch.object(
                window, "_experiment_has_unsaved_changes", return_value=True
            ), patch.object(
                window, "_confirm_close_with_unsaved_changes", return_value=False
            ) as save:
                self.assertFalse(window.close())
            if work.called:
                self.assertIn("1 task(s) still running", work.call_args.args[2])
            return work.call_count, save.call_count

        self.assertEqual(close(), (1, 0))
        self.start_anew()  # they were for the experiment before
        self.assertEqual(close(), (0, 1))
        drive.let_go()
        self.finish()
        self.assertEqual(self.names(), [])

    # ----------------------------------------------------- one dropped file
    def test_a_dropped_file_is_downloaded_before_it_is_read(self) -> None:
        # Whether it was an athina experiment was looked up in the file first.
        np.save(self.folder / "image.npy", np.ones((3, 4)))
        write_text(self.folder / "xas.txt")
        write_dat(self.folder / "leem.dat")
        write_scan(self.folder, "scan")
        drops = self.window.experiment.create_folder("Drops")
        drive = CloudDrive(self, *self.files())
        for name, needed in (
            ("image.npy", ["image.npy"]), ("xas.txt", ["xas.txt"]),
            ("leem.dat", ["leem.dat"]), ("scan.hdr", ["scan.hdr", "scan_a.xim"]),
        ):
            with self.subTest(name):
                before = {item.item_id for item in self.window.experiment.items()}
                drive.hold()
                with patch.object(self.window, "_choose_drop_action") as asked:
                    self.window.import_dropped_files(
                        [str(self.folder / name)], drops.folder_id
                    )
                    self.assertIn("Downloading", self.window.statusBar().currentMessage())
                    drive.let_go()
                    self.finish()
                asked.assert_not_called()
                self.assertEqual((drive.read_early, self.errors), ([], []))
                self.assertEqual(drive.downloads.pop(), needed)
                self.assertEqual(drive.downloads, [])  # once
                [added] = [
                    item for item in self.window.experiment.items() if item.item_id not in before
                ]
                self.assertEqual(added.parent_id, drops.folder_id)

    def _drop_hdf5(self, path: Path, drive: CloudDrive, press: str = "") -> list:
        """Drop one file that may be an athina experiment: a window with
        Cancel downloads it (``press``: that button). What was asked."""
        asked = []

        def meanwhile() -> None:
            [progress] = [
                window for window in self.window.findChildren(QProgressDialog)
                if window.isVisible()
            ]
            self.assertEqual(progress.windowTitle(), "Import")
            self.assertIn(path.name, progress.labelText())
            self.assertEqual((asked, drive.read_early), ([], []))
            progress.canceled.emit() if press == "Cancel" else drive.let_go()

        def answer(options, position):
            asked.append((options, position))
            return press if press in options else None

        drive.hold()
        QTimer.singleShot(0, meanwhile)
        with patch.object(self.window, "_choose_drop_action", side_effect=answer):
            self.window.import_dropped_files(
                [str(path)], self.window.experiment.root_folder_id, QPoint(30, 40)
            )
            drive.let_go()
            self.finish()
        self.assertEqual(drive.read_early, [])
        return asked

    def test_a_dropped_experiment_is_asked_about_when_it_is_here(self) -> None:
        # The question is part of the drop: one that came by itself, after a
        # download in the background, took the keys typed in Edit data.
        path = self.folder / "saved.h5"
        source = Experiment()
        source.add_stack(ImageStack(np.ones((1, 3, 4)), name="of the experiment"))
        save_experiment_hdf5(source, path)
        before = self.window.experiment
        question = [([OPEN, BROWSE], QPoint(30, 40))]
        self.assertEqual(self._drop_hdf5(path, CloudDrive(self, path), "Cancel"), [])
        self.assertEqual(self.window.statusBar().currentMessage(), "Download cancelled.")
        self.assertEqual(self._drop_hdf5(path, CloudDrive(self, path)), question)
        self.assertEqual((before.items(), self.window.experiment_browser_windows), ([], []))
        self.assertEqual(self._drop_hdf5(path, CloudDrive(self, path), BROWSE), question)
        [browser] = self.window.experiment_browser_windows
        browser.close()
        self.assertIs(self.window.experiment, before)
        # Also where the drive goes on calling it online only.
        drive = CloudDrive(self, path, forgets=True)
        self.assertEqual(self._drop_hdf5(path, drive), question)
        self.assertEqual(drive.downloads, [["saved.h5"]])
        self.assertEqual(self._drop_hdf5(path, CloudDrive(self, path), OPEN), question)
        self.assertEqual(self.names(), ["of the experiment"])

    def test_a_dropped_hdf5_file_of_data_loads(self) -> None:
        path = self.folder / "data.h5"
        with h5py.File(path, "w") as handle:
            handle["entry/data"] = np.ones((3, 8, 9))
        drive = CloudDrive(self, path)
        self.assertEqual(self._drop_hdf5(path, drive), [])
        self.assertEqual(drive.downloads, [["data.h5"]])
        self.assertEqual(self.names(), ["data.h5:/entry/data"])
        # A download that fails says so, and nothing is read.
        drive = CloudDrive(self, path)
        with patch(
            "pyathina.cloud_files.download_files", side_effect=OSError("no network")
        ), patch("pyathina.cloud_files.LOGGER"):
            self.window.import_dropped_files([str(path)], "")
        [(title, text)] = self.errors
        self.assertEqual(title, "Download error")
        self.assertIn("no network", text)
        self.assertEqual((drive.read_early, len(self.names())), ([], 1))

    def test_a_local_drop_downloads_nothing(self) -> None:
        path = self.folder / "saved.h5"
        save_experiment_hdf5(Experiment(), path)
        drive = CloudDrive(self)
        with patch.object(
            self.window, "_choose_drop_action", return_value=None
        ) as asked, patch.object(self.window, "_download") as download:
            self.window.import_dropped_files([str(path)], "", QPoint(1, 2))
        asked.assert_called_once_with([OPEN, BROWSE], QPoint(1, 2))
        download.assert_not_called()
        self.assertEqual(drive.downloads, [])

    # -------------------------------------------------------------- folders
    def _load_folder(self, choice: str) -> list[str]:
        window = self.window
        self.start_anew()
        drops = window.experiment.create_folder("Drops")
        with patch.object(window, "_choose_drop_action", return_value=choice):
            window.import_dropped_files([str(self.folder)], drops.folder_id)
            self.finish()
        for item in window.experiment.items():
            self.assertEqual(item.parent_id, drops.folder_id)
        return self.names() + [text for _title, text in self.errors]

    def test_a_folder_loads_the_same_from_the_cloud(self) -> None:
        # The headers of STXM scans were read before the download. And what
        # only a file's contents tell was never looked at after it: a text
        # file came along, or alone, without the scans beside it.
        def scans() -> None:
            write_scan(self.folder, "scan1")
            write_scan(self.folder, "scan2", 701.0)

        def other_header() -> None:
            (self.folder / "cube.hdr").write_text("ENVI\nsamples = 3\n", encoding="utf-8")

        def images() -> None:
            write_dat(self.folder / "im1.dat")
            write_dat(self.folder / "im2.dat")

        def text() -> None:
            write_text(self.folder / "xas.dat")

        for contents in (
            (scans,), (scans, other_header), (other_header,), (text, scans),
            (images,), (images, text), (text,), (images, scans),
        ):
            for path in self.files():
                path.unlink()
            for write in contents:
                write()
            for choice in (SEPARATE, STACK):
                with self.subTest([write.__name__ for write in contents], choice=choice):
                    here = self._load_folder(choice)
                    self.assertNotEqual(here, [])
                    drive = CloudDrive(self, *self.files())
                    self.assertEqual(self._load_folder(choice), here)
                    self.assertEqual(drive.read_early, [])
                    self.assertTrue(drive.downloads)

    def test_folders_are_sorted_out_each_on_its_own(self) -> None:
        # Of two folders the second gave nothing: its scans show only when
        # its .dat file has turned out to be text.
        for name in ("a", "b"):
            (self.folder / name).mkdir()
            write_scan(self.folder / name, f"scan {name}")
        write_text(self.folder / "b" / "xas.dat")
        paths = [str(self.folder / "a"), str(self.folder / "b")]
        for load, expected in (
            (self.window.load_workspace_paths, ["scan a", "scan b"]),
            (self.window.load_workspace_stack_paths, ["2 files"]),
        ):
            with self.subTest(load.__name__):
                self.start_anew()
                files = [path for path in self.folder.rglob("*") if path.is_file()]
                drive = CloudDrive(self, *files)
                # With its own file named too: loaded once.
                load([*paths, str(self.folder / "a" / "scan a.hdr")])
                self.finish()
                self.assertEqual(self.names(), expected)
                self.assertEqual(self.window.experiment.items()[-1].stack.n_images,
                                 3 - len(expected))
                self.assertEqual(drive.read_early, [])
                self.assertEqual(sorted(sum(drive.downloads, [])), sorted(p.name for p in files))

    def test_scripts_read_a_header_wherever_it_is(self) -> None:
        # Nothing waits for a download there: one read is the download.
        write_scan(self.folder, "scan")
        (self.folder / "cube.hdr").write_text("ENVI\n", encoding="utf-8")
        drive = CloudDrive(self, *self.files())
        self.assertEqual(
            [
                path.name
                for path in list_folder_stack_files(self.folder, unread=drive.is_online_only)
            ],
            ["cube.hdr", "scan.hdr"],
        )
        self.assertEqual(drive.read_early, [])
        self.assertEqual(
            [path.name for path in list_folder_stack_files(self.folder)], ["scan.hdr"]
        )
        self.assertEqual(load_dat_folder(self.folder).data.shape, (1, 4, 5))

    # --------------------------------------------- while it is downloading
    def _loads(self) -> dict:
        window, folder = self.window, str(self.folder)
        window.workspace.root_edit.setText(folder)

        def by_id() -> None:
            with patch("PyQt6.QtWidgets.QInputDialog.getText", return_value=("1", True)):
                window.load_id_stack_from_root()

        return {
            "each file": lambda: window.load_workspace_paths([folder]),
            "one stack": lambda: window.load_workspace_stack_paths([folder]),
            "ID": by_id,
            "pattern": lambda: window.load_pattern_stack_from_root("im-*"),
            "with subfolders": lambda: window.load_pattern_stack_from_root(
                "im-*", include_subfolders=True
            ),
        }

    def _layers(self) -> int:
        return sum(item.stack.n_images for item in self.window.experiment.items())

    def test_what_arrives_during_a_download_waits_for_the_next_load(self) -> None:
        # A measurement still being synced: each new file meant another
        # download, and nothing loaded before the last.
        for name, load in self._loads().items():
            with self.subTest(name):
                self.start_anew()
                for path in self.files():
                    path.unlink()
                write_dat(self.folder / "im-1-0.dat")
                write_text(self.folder / "im-1-text.dat")
                drive = CloudDrive(self, *self.files())
                count = iter(range(1, 9))

                def arrive() -> None:
                    path = self.folder / f"im-1-{next(count)}.dat"
                    write_dat(path)
                    drive.add(path)

                drive.during = arrive
                load()
                self.finish()
                self.assertEqual((self._layers(), self.errors), (2, []))  # of im-1-0.dat
                self.assertEqual(len(drive.downloads), 1)
                self.assertEqual(drive.read_early, [])

    def test_a_dat_file_that_arrives_does_not_push_scans_aside(self) -> None:
        # A folder loads its .dat files and leaves scans beside them; those
        # listed when the load began load all the same.
        write_scan(self.folder, "scan")
        new = self.folder / "new.dat"
        for name, write in (
            ("an image", lambda: write_dat(new)), ("empty", lambda: new.write_bytes(b"")),
            ("binary", lambda: new.write_bytes(bytes(range(256)))),
            ("text", lambda: write_text(new)),
        ):
            for load in ("each file", "one stack"):
                with self.subTest(name, load=load):
                    new.unlink(missing_ok=True)
                    self.start_anew()
                    drive = CloudDrive(self, *self.files())
                    drive.during = write
                    self._loads()[load]()
                    self.finish()
                    self.assertEqual((self.names(), self.errors), (["scan"], []))

    def test_a_scan_that_is_being_measured_loads(self) -> None:
        for online in (["scan_a.xim"], ["scan.hdr", "scan_a.xim"]):
            with self.subTest(online):
                for path in self.files():
                    path.unlink()
                write_scan(self.folder, "scan")
                drive = CloudDrive(self, *(self.folder / name for name in online))
                count = iter(range(1, 9))

                def arrive() -> None:
                    path = self.folder / f"scan_a{next(count):03d}.xim"
                    write_xim(path, np.arange(20).reshape(4, 5))
                    drive.add(path)

                drive.during = arrive
                self.window.load_workspace_paths([str(self.folder / "scan.hdr")])
                self.finish()
                self.assertEqual((drive.downloads, self.errors), ([online], []))

    def test_a_file_that_goes_back_to_the_cloud_is_fetched_again(self) -> None:
        # A drive makes room while it downloads: the file was left out.
        for name, load in self._loads().items():
            with self.subTest(name):
                self.start_anew()
                for number in (1, 2, 3):
                    write_dat(self.folder / f"im-1-{number}.dat")
                drive = CloudDrive(self, self.folder / "im-1-3.dat")

                def go_back() -> None:
                    drive.add(self.folder / "im-1-1.dat")
                    drive.during = lambda: None

                drive.during = go_back
                load()
                self.finish()
                self.assertEqual((self._layers(), self.errors), (6, []))
                self.assertEqual(drive.downloads, [["im-1-3.dat"], ["im-1-1.dat"]])
                self.assertEqual(drive.read_early, [])

    def test_a_drive_that_forgets_a_download(self) -> None:
        # Files that stay "online only" are downloaded once, not for ever,
        # and looked at like others then.
        write_dat(self.folder / "im1.dat")
        write_text(self.folder / "xas.dat")
        scans = self.folder / "scans"
        scans.mkdir()
        write_scan(scans, "scan")
        (scans / "cube.hdr").write_text("ENVI\n", encoding="utf-8")
        both = self.folder / "both"
        both.mkdir()
        write_scan(both, "other scan")
        write_text(both / "xas.dat")
        for folder, expected in (
            (self.folder, "im1"), (scans, "scan"), (both, "other scan"),
        ):
            with self.subTest(expected):
                self.start_anew()
                files = sorted(path for path in folder.iterdir() if path.is_file())
                drive = CloudDrive(self, *files, forgets=True)
                self.window.load_workspace_paths([str(folder)])
                self.finish()
                self.assertEqual((self.names(), self.errors), ([expected], []))
                self.assertEqual(
                    sorted(sum(drive.downloads, [])), [path.name for path in files]
                )
        for path in self.folder.glob("*.dat"):
            path.unlink()
        write_dat(self.folder / "im-1-0.dat")
        write_text(self.folder / "im-1-text.dat")
        for name, load in self._loads().items():
            with self.subTest(name):
                self.start_anew()
                CloudDrive(self, *self.folder.glob("*.dat"), forgets=True)
                load()
                self.finish()
                self.assertEqual((self._layers(), self.errors), (2, []))

    def test_a_folder_that_goes_during_a_download(self) -> None:
        gone = self.folder / "gone"
        for name, title in (
            ("each file", "Load error"), ("one stack", "Load error"),
            ("ID", "Load ID to stack"), ("pattern", "Load files matching a pattern"),
        ):
            with self.subTest(name):
                gone.mkdir()
                write_text(gone / "im-1-text.dat")
                drive = CloudDrive(self, gone / "im-1-text.dat")
                drive.during = lambda: shutil.rmtree(gone)
                outer, self.folder = self.folder, gone
                load = self._loads()[name]
                self.folder = outer
                self.errors.clear()
                load()
                self.finish()
                self.assertEqual([said for said, _text in self.errors], [title])
                self.assertEqual(self.names(), [])
                # "Downloading…" does not stay when nothing follows it.
                self.assertEqual(self.window.statusBar().currentMessage(), "")

    # ------------------------------------------------- an ID or a pattern
    def test_text_files_from_the_cloud_do_not_stop_a_stack(self) -> None:
        window = self.window
        window.workspace.root_edit.setText(str(self.folder))
        loads = {
            "ID": window.load_id_stack_from_root,
            "pattern": lambda: window.load_pattern_stack_from_root("*0042*"),
            "with subfolders": lambda: window.load_pattern_stack_from_root(
                "*0042*", include_subfolders=True
            ),
        }

        def loaded(load) -> list:
            self.start_anew()
            with patch(
                "PyQt6.QtWidgets.QInputDialog.getText", return_value=("0042", True)
            ):
                load()
                self.finish()
            self.assertEqual(self.errors, [])
            return [
                (item.name, item.full_stack.data.shape) for item in window.experiment.items()
            ] + self.said

        # The text file alone: the pictures beside it are the images then.
        for images, expected in (
            (True, [("w0042", (4, 2, 3))]), (False, [("w0042", (1, 6, 7))]), (None, None),
        ):
            for path in self.files():
                path.unlink()
            write_text(self.folder / "a-0042-0.dat")
            if images:
                write_dat(self.folder / "b-0042-1.dat")
                write_dat(self.folder / "b-0042-2.dat")
            if images is not None:
                Image.new("L", (7, 6), 9).save(self.folder / "c-0042-3.png")
            for name, load in loads.items():
                with self.subTest(name, images=images):
                    here = loaded(load)
                    if expected is not None:
                        self.assertEqual(here, expected)
                    else:
                        self.assertIn("were found", here[0])
                    drive = CloudDrive(self, *self.files())
                    self.assertEqual(loaded(load), here)
                    self.assertEqual(drive.read_early, [])

    def test_subfolders_are_searched_again_in_the_background(self) -> None:
        # Every match was text, which showed after the download: the pictures
        # that gave way to them load. Walking the folders can take long.
        window = self.window
        inner = self.folder / "inner"
        inner.mkdir()
        write_text(self.folder / "a-0042-0.dat")
        Image.new("L", (7, 6), 9).save(inner / "c-0042-1.png")
        window.workspace.root_edit.setText(str(self.folder))
        threads = []

        def find(*args, **options):
            threads.append(threading.current_thread() is threading.main_thread())
            return find_files_matching(*args, **options)

        drive = CloudDrive(self, self.folder / "a-0042-0.dat", inner / "c-0042-1.png")
        with patch("pyathina.app_loading.find_files_matching", find):
            window.load_pattern_stack_from_root("*0042*", include_subfolders=True)
            self.finish()
            self.finish()
        self.assertEqual(threads, [False, False])
        self.assertEqual(self._layers(), 1)
        self.assertEqual(drive.downloads, [["a-0042-0.dat"], ["c-0042-1.png"]])
        self.assertEqual((drive.read_early, self.errors, self.said), ([], [], []))
        # Text files only: said once, on a drive that forgets a download too.
        (inner / "c-0042-1.png").unlink()
        for forgets in (False, True):
            with self.subTest(forgets=forgets):
                self.start_anew()
                CloudDrive(self, self.folder / "a-0042-0.dat", forgets=forgets)
                window.load_pattern_stack_from_root("*0042*", include_subfolders=True)
                self.finish()
                self.finish()
                self.assertEqual((self.names(), self.errors, len(self.said)), ([], [], 1))

    # -------------------------------------------------------- a sample file
    def test_a_sample_file_downloads_before_it_is_read(self) -> None:
        path = self.folder / "sample.h5"
        with h5py.File(path, "w") as handle:
            handle["entry/images"] = np.ones((3, 8, 9))
        detector = self.folder / "sample_eiger.h5"  # read along with it
        with h5py.File(detector, "w") as handle:
            handle["frames"] = np.ones((3, 8, 9))
        shown = []

        def choose(dialog) -> int:
            """The user presses Open sample HDF5 file… in the dialog."""
            shown.append(dialog)

            def meanwhile() -> None:
                [progress] = dialog.findChildren(QProgressDialog)
                self.assertEqual(progress.windowTitle(), "Open sample HDF5 file")
                self.assertIsNone(dialog.h5_path)
                progress.canceled.emit() if cancel else drive.let_go()

            QTimer.singleShot(0, meanwhile)
            with patch(
                "PyQt6.QtWidgets.QFileDialog.getOpenFileName", return_value=(str(path), "")
            ):
                dialog._open_sample_file()
            return 0

        for cancel in (True, False):
            with self.subTest(cancel=cancel), patch.object(
                HDF5ImportProfileDialog, "exec", choose
            ):
                drive = CloudDrive(self, path, detector)
                drive.hold()
                self.window.set_hdf_import_profile_dialog()
                if not cancel:
                    self.assertEqual(drive.downloads, [["sample.h5", "sample_eiger.h5"]])
                self.assertEqual(drive.read_early, [])
                dialog = shown.pop()
                self.assertEqual(dialog.h5_path, None if cancel else path)
                self.assertEqual(dialog.data_path.text(), "" if cancel else "/entry/images")
                drive.let_go()
                dialog.close()


if __name__ == "__main__":
    unittest.main()
