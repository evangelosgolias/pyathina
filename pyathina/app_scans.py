"""File > Scan List…: the scans in a data folder, with notes and their images
(:mod:`pyathina.scans`, :mod:`pyathina.scan_window`); and what is done with a
scan that is chosen there: importing it as a stack, giving its files to one of
the user's macros, and exporting the rows of the list
(:mod:`pyathina.scan_export`). MainWindow takes these methods from
:class:`ScansMixin`.
"""

from __future__ import annotations

import errno
import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from PyQt6.QtCore import QLocale
from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox

from pyathina import file_formats
from pyathina.app_loading import _FilesToLoad
from pyathina.background_run import WorkProgressDialog, run_with_progress
from pyathina.console_steps import Stopped
from pyathina.cursors import wait_cursor
from pyathina.experiment import USER_NOTE_METADATA_KEY
from pyathina.export_dialogs import EXPORT_FOLDER_KEY, export_folder, file_name, in_folder, may_export_to
from pyathina.file_checks import name_of, whole_path
from pyathina.io import import_remarks, load_stack_auto, load_stacks_from_files, reading_error
from pyathina.macros import Macro, beside_the_data, file_arguments
from pyathina.models import ImageStack
from pyathina.preferences import Preferences
from pyathina.scan_export import pictures_of, summary_of, table_of
from pyathina.scan_window import Row, ScanContext, ScanWindow
from pyathina.scans import (
    NOTES_NAME,
    LocalNotes,
    Scan,
    Unreachable,
    holds_image,
    local_notes_path,
    scan_now,
    some_of,
    why_not,
)
from pyathina.source_files import source_data_paths
from pyathina.tiff_export import replaced_when_whole
from pyathina.window_placement import show_remembered

# The main window's log, not one of this file's own.
logger = logging.getLogger("pyathina.app")
TITLE = "Scan List"
SHOWN = 6  # scans that were not imported, in one message


@dataclass
class _Import:
    """What is imported together: behind one window with Cancel, and told in one
    line. (Without that window what had to be downloaded first: it comes by
    itself, while the user is somewhere else.)"""

    dialog: WorkProgressDialog | None = None
    made: list[str] = field(default_factory=list)  # ids of the new datasets
    done: list[str] = field(default_factory=list)  # what became of each scan
    remarks: list[str] = field(default_factory=list)  # and what must not be missed
    failed: list[tuple[str, str]] = field(default_factory=list)  # which scan was not imported, and why
    cancelled: bool = False

    def text(self) -> str:
        """(Of many scans only how many, and the remarks.)"""
        done = self.done if len(self.done) <= 3 else [f"{len(self.done)} datasets imported."]
        failed = [f"{name} was not imported." for name, _why in self.failed]
        return " ".join([*done, *(failed if len(failed) <= 3 else [f"{len(failed)} were not imported."]), *self.remarks])

    def why_failed(self) -> str:
        """For one message, however many there are."""
        if len(self.failed) == 1:
            return "{} was not imported.\n{}".format(*self.failed[0])
        said = [f"{name}: {why}" for name, why in self.failed[:SHOWN]]
        if len(self.failed) > SHOWN:
            said.append(f"… and {len(self.failed) - SHOWN} more")
        return "\n".join([f"{len(self.failed)} were not imported.", "", *said])


class ScansMixin:
    """The scan list, and what it does in the experiment."""

    def _init_scans(self) -> None:
        self.scan_window: ScanWindow | None = None

    def show_scan_list(self) -> None:
        if self.scan_window is None:
            preferences = Preferences.load(self.settings)
            self.scan_window = ScanWindow(
                ScanContext(
                    import_scans=self.import_scans,
                    macros=self._macros_for_scans,
                    run_macro=self._run_macro_for_scans,
                    show_macros=self.show_macros_window,
                    choose_folder=lambda parent, start: QFileDialog.getExistingDirectory(
                        parent, "Folder with your data", start
                    ),
                    sources=lambda: source_data_paths(self.experiment),
                    profile=self._active_hdf5_import_profile,
                    local_notes=LocalNotes(local_notes_path()),
                    notes_are=self._follow_scan_notes,
                    export=self._export_scans,
                ),
                preferences.scan_look_seconds,
                self,
                rules=preferences.scan_rules,
            )
        show_remembered(self.scan_window, "scan_list", self, activate=True)

    def _scans_experiment_changed(self) -> None:
        """The scan list says which scans are in the experiment."""
        if self.scan_window is not None:
            self.scan_window.experiment_changed()

    # ............................................................ importing
    def import_scans(self, chosen: list[tuple[Scan, str]]) -> None:
        """Each scan, with the note on it, as one dataset of the current folder:
        its files in the order of time, those that are there by now."""
        with self._reading_scans() as together, self.one_browser_refresh():
            for number, (scan, note) in enumerate(chosen, start=1):
                self._say_reading(together, scan, number, len(chosen))
                self._import_scan(scan, note, together)
        self._scans_imported(together)

    @contextmanager
    def _reading_scans(self) -> Iterator[_Import]:
        """Behind one window with Cancel, which ends it wherever it is."""
        dialog = WorkProgressDialog("", 0, self._scans_parent(), stopping_text="Stopping…")
        dialog.setWindowTitle(TITLE)
        together = _Import(dialog)
        self._chunk_runs += 1  # autosave and closing athina wait, as for All chunks
        if self.scan_window is not None:  # the drive is for the import now
            self.scan_window.preview.set_reading(False)
        try:
            yield together
        except Stopped:
            together.cancelled = True
            together.remarks.append("The rest was cancelled." if together.done else "Cancelled: nothing was imported.")
        finally:
            self._chunk_runs -= 1
            dialog.finish()
            if self.scan_window is not None:
                self.scan_window.preview.set_reading(self.scan_window.isVisible())

    @staticmethod
    def _say_reading(together: _Import, scan: Scan, number: int, count: int) -> None:
        place = f" ({number} of {count})" if count > 1 else ""
        together.dialog.setLabelText(f"Reading {_name(scan)[:60]}{place}…")
        together.dialog.setMaximum(0)  # how many files there are is not known yet

    def _scans_parent(self):
        window = self.scan_window
        return window if window is not None and window.isVisible() else QApplication.activeWindow() or self

    def _scans_imported(self, together: _Import) -> None:
        if together.made and self.scan_window is not None:
            self.scan_window.tell_notes(typed=True)
        if together.made:
            self._show_browser_if_alone()
            self.workspace.select_datasets(together.made)
        text = together.text()
        if text:  # (else the loader has said it)
            self.statusBar().showMessage(text)
        if self.scan_window is not None:
            self.scan_window.tell(text)
        if together.failed:
            QMessageBox.critical(self._scans_parent(), TITLE, together.why_failed())

    @staticmethod
    def _scan_failed(scan: Scan, error: Exception, together: _Import) -> None:
        logger.warning("%s cannot be read", _name(scan), exc_info=error)
        together.failed.append((_name(scan), why_not(error, "folder" if scan.is_scan else "file")))

    def _import_scan(self, scan: Scan, note: str, together: _Import) -> None:
        """What is there of it by now: at once, or by itself when those files
        that are online only have been downloaded."""
        try:
            scan, files, pending = self._read_scans(together, lambda _progress: _as_it_is_now(scan))
        except (OSError, ValueError) as error:
            self._scan_failed(scan, error, together)
            return
        if pending:
            together.remarks.append(f"{_name(scan)} comes when it has been downloaded ({len(pending)} files).")
            together = _Import()

        def here(found: list[Path]) -> None:
            names = {path.name for path in found}
            gone = [file.name for file in scan.files if file.name not in names]
            if not found:
                self._scan_failed(scan, Unreachable("Its files are no longer there."), together)
            else:
                (self._import_stack if scan.is_scan else self._import_image)(scan, found, note, together)
                if gone and together.made:
                    together.remarks.append(f"Gone meanwhile, or no image, so left out: {some_of(gone)}.")
            if pending:
                self._scans_imported(together)

        def failed(error: Exception) -> None:
            self._scan_failed(scan, error, together)
            self._scans_imported(together)

        self._load_when_local(files, here, failed, pending)

    def _import_stack(self, scan: Scan, files: list[Path], note: str, together: _Import) -> None:
        """As Load ID… reads the files of an ID, and with the same marks."""
        profile = self._active_hdf5_import_profile()
        try:
            stack, left_out = self._read_scans(
                together, lambda progress: _stack_of(files, _name(scan), profile, progress)
            )
        except Exception as error:
            self._scan_failed(scan, error, together)
            return
        attrs = stack.data_array.attrs
        attrs["load_id"] = scan.scan_id
        if scan.session and not scan.is_text:
            attrs["load_id_pattern"] = f"*-{scan.session}-{scan.scan_id}*"
        attrs["load_id_search_root"] = str(whole_path(scan.folder))
        attrs["load_id_search_scope"] = "root_only"
        self._put_note(attrs, note)
        item = self.experiment.get(self.add_stack_to_experiment(stack, self._drop_folder(None)))
        together.made.append(item.item_id)
        count = f"{stack.n_images} image{'' if stack.n_images == 1 else 's'}"
        together.done.append(f"{item.name} imported: {count}{import_remarks([stack])}.")
        together.remarks += _remarks(scan, left_out)

    def _import_image(self, scan: Scan, files: list[Path], note: str, together: _Import) -> None:
        """As Load in the Import window reads a file."""

        def run(read):
            def work(progress):
                _see_that_they_answer(files, progress)
                return read()

            return self._read_scans(together, work)

        made = self._load_files_separately(
            files, run=run, failed=lambda reasons: self._scan_failed(scan, ValueError("\n".join(reasons)), together)
        )
        for item_id in made:
            item = self.experiment.get(item_id)
            self._put_note(item.metadata, note)
            together.made.append(item_id)
            data = item.stack if item.stack is not None else item.profile
            together.done.append(f"{item.name} imported{'' if data is None else import_remarks([data])}.")

    def _read_scans(self, together: _Import, work):
        """``work(progress)``, which only reads files: in a thread, behind the
        window with Cancel."""
        if together.dialog is not None:
            return run_with_progress(work, together.dialog, lambda _done, _total: Stopped(), only_reads=True)
        QApplication.setOverrideCursor(wait_cursor())
        try:
            return work(lambda _done, _total: None)
        finally:
            QApplication.restoreOverrideCursor()

    @staticmethod
    def _put_note(metadata: dict, note: str) -> None:
        if note:
            now = datetime.now(timezone.utc).isoformat()
            metadata[USER_NOTE_METADATA_KEY] = {"text": note, "created_utc": now, "modified_utc": now}

    # ............................................................... macros
    def _macros_for_scans(self, count: int) -> list[tuple[str, str]]:
        """The macros that take the files of ``count`` scans: (name, what it
        does)."""
        return [
            (macro.name, macro.text) for macro in self.macro_file.macros() if _shared_out(macro, count)
        ]

    def _run_macro_for_scans(self, name: str, scans: list[Scan]) -> None:
        macro = next((one for one in self.macro_file.macros() if one.name == name), None)
        arguments = _shared_out(macro, len(scans)) if macro is not None else []
        if not arguments:
            return  # the file has changed since the menu was made
        profile, paths = self._active_hdf5_import_profile(), []
        with self._reading_scans() as together:
            for number, scan in enumerate(scans, start=1):
                self._say_reading(together, scan, number, len(scans))
                try:
                    scan, files, left_out = self._read_scans(together, lambda _progress: _for_a_macro(scan, profile))
                except (OSError, ValueError) as error:
                    self._scan_failed(scan, error, together)
                    break
                paths.append(files)
                if scan.is_scan:
                    together.remarks += _remarks(scan, left_out)
        if together.cancelled:
            self.scan_window.tell(f"{name} did not run: cancelled.")
            return
        if together.failed:
            [(which, why)] = together.failed
            self.scan_window.tell(f"{name} did not run: {which} cannot be read.")
            QMessageBox.critical(self._scans_parent(), TITLE, f"{name} did not run.\n{which}: {why}")
            return
        if len(arguments) == 1:
            paths = [[path for own in paths for path in own]]
        said = " ".join(together.remarks)
        self.scan_window.tell(said)
        self.run_macro(name, given=dict(zip(arguments, paths)))
        self.scan_window.tell(said)  # (it may have taken long)


    # ............................................................... export
    def _export_scans(self, kind: str, folder: str, rows: list[Row], of: int) -> None:
        """These rows of the scan list as a PDF or as a table."""
        name, suffix, offered = name_of(folder), f".{kind.lower()}", export_folder()
        chosen, _filter = QFileDialog.getSaveFileName(
            self.scan_window, f"Export scan list as {kind}", str(offered / f"{file_name(f'{name} scans')}{suffix}"),
            f"{kind} files (*{suffix})",
        )
        if not chosen:
            return
        asked = path = Path(chosen).expanduser()
        if path.suffix.lower() != suffix:
            path = path.with_name(path.name + suffix)
        if path.name.casefold() == NOTES_NAME.casefold():
            QMessageBox.warning(
                self.scan_window, TITLE, f"athina keeps your notes in {NOTES_NAME}. Choose another name."
            )
            return
        if not may_export_to(self.scan_window, path, source_data_paths(self.experiment), asked=asked):
            return
        try:
            data = self._scans_exported(kind, name, rows, of)
            if data is None:
                self.scan_window.tell("Cancelled: nothing was exported.")
                return
            with replaced_when_whole(path) as beside:
                beside.write_bytes(data)
        except Exception as error:
            logger.exception("Export of the scan list failed")
            why = getattr(error, "strerror", None) or error
            QMessageBox.warning(self.scan_window, TITLE, f"{path.name} could not be written in {path.parent}: {why}.")
            return
        self.settings.setValue(EXPORT_FOLDER_KEY, str(path.parent))
        count = f"{len(rows)} row{'' if len(rows) == 1 else 's'}"
        self.scan_window.tell(f"Exported {path.name}{in_folder(path, offered)}: {count}.")

    def _scans_exported(self, kind: str, name: str, rows: list[Row], of: int) -> bytes | None:
        """What the file holds, None after Cancel."""
        if kind == "CSV":  # (Excel wants a semicolon where the comma is the decimal sign.)
            return table_of(rows, ";" if QLocale.system().decimalPoint() == "," else ",")
        profile = self._active_hdf5_import_profile()
        with self._reading_scans() as together:
            together.dialog.setLabelText("Reading the images…")
            together.dialog.setMaximum(len(rows))
            pictures = self._read_scans(together, lambda progress: pictures_of(rows, profile, progress))
        return None if together.cancelled else summary_of(name, rows, pictures, of)


def _name(scan: Scan) -> str:
    """As it is called in athina: w0390, or as its ScanID where that is a word."""
    if not scan.is_scan:
        return scan.name
    return f"w{scan.scan_id}" if scan.scan_id[0].isdecimal() else scan.scan_id


def _as_it_is_now(scan: Scan) -> tuple[Scan, _FilesToLoad, list[Path]]:
    """The scan with the files that are there by now, and which of them must be
    downloaded first. (In a thread: it asks the drive about each file.)"""
    if scan.is_scan:
        scan = scan_now(scan)
    else:
        os.stat(scan.paths[0])
    files = _FilesToLoad([(
        [Path(path) for path in scan.paths],
        # (What it is could not be seen before the download.)
        lambda path, unread: path.is_file() and (not scan.is_scan or unread(path) or holds_image(str(path))),
        lambda _unread: [],
    )])
    return scan, files, files.to_download()


def _for_a_macro(scan: Scan, profile) -> tuple[Scan, list[Path], Path | None]:
    """The files that an import of the scan would take now, and the newest where
    it is left out. (What must be downloaded first the macro sees to.)"""
    scan, files, pending = _as_it_is_now(scan)
    paths = files.paths()
    if scan.is_scan and paths[-1] not in pending:
        return scan, *_without_half(paths, profile)
    return scan, paths, None


def _remarks(scan: Scan, left_out: Path | None) -> list[str]:
    """What must not be missed when the files of a scan are taken."""
    found = []
    if scan.finished is not True:
        runs = "may still be running" if scan.finished is None else "is still running"
        found.append(f"Scan {scan.scan_id} {runs}: these are its images so far.")
    last = scan.files[-1].order
    coming = [file.name for file in scan.empty if file.order > last and scan.finished is not True]
    if left_out is not None:
        coming.insert(0, left_out.name)
    if coming:
        found.append(f"Not whole{'' if scan.finished else ' yet'}, so left out: {some_of(coming)}.")
    if empty := [file.name for file in scan.empty if file.name not in coming]:
        found.append(f"Empty, so left out: {some_of(empty)}.")
    if scan.no_image:
        found.append(f"No image, or damaged, so left out: {some_of([file.name for file in scan.no_image])}.")
    if scan.other_kind:
        found.append(f"Of another kind than the others, so left out: {some_of([file.name for file in scan.other_kind])}.")
    if scan.gone:
        found.append(f"No longer there, so not in it: {some_of([file.name for file in scan.gone])}.")
    if scan.missing:
        found.append(f"Scan {scan.scan_id} has no file with the number {some_of(scan.missing)}.")
    return found


def _see_that_they_answer(files: list[Path], progress) -> None:
    """While HDF5 opens a file nothing else in athina goes on, not even Cancel.
    Python waits for a drive without that: so it asks first."""
    for path in files:
        if path.suffix.casefold() in file_formats.HDF5_SUFFIXES:
            progress(0, len(files))
            try:
                with open(path, "rb") as handle:
                    handle.read(1)
            except PermissionError:
                if os.name != "nt" or path != files[-1] or len(files) < 2:
                    raise  # (else the instrument has it open: see _without_half)


def _can_be_read(path: Path) -> bool:
    try:
        with open(path, "rb") as handle:
            handle.read(1)
    except OSError:
        return False
    return True


def _without_half(files: list[Path], profile) -> tuple[list[Path], Path | None]:
    """The files, and the newest of them when it was left out: the instrument may
    still be writing it."""
    if len(files) < 2:
        return files, None
    last = files[-1]
    try:
        cut = load_stack_auto(last, import_profile=profile).data_array.attrs.get("tiff_cut_off")
        # (Something odd at the end of every file is a habit of their program.)
        if not cut or cut != "images" and load_stack_auto(files[-2]).data_array.attrs.get("tiff_cut_off"):
            return files, None
        why = "it is cut off"
    except MemoryError:
        raise
    except Exception as error:
        why = reading_error(last, error if not getattr(error, "strerror", None) else ValueError(error.strerror))
        if not _is_written(error, files[-2]):
            raise ValueError(why) from error
    logger.info("Left out: %s: %s", last, why)
    return files[:-1], last


def _is_written(error: Exception, before: Path) -> bool:
    """Whether a file could not be read because of what is in it, or because the
    instrument is at it; not because of the drive or a permission. (Windows
    says "permission denied" of a file that another program has open: that is
    it when the file ``before`` can be read.)"""
    if not isinstance(error, OSError) or not error.errno:
        return True
    if os.name == "nt" and error.errno == errno.EACCES:
        return _can_be_read(before)
    return error.errno in (errno.EAGAIN, errno.EWOULDBLOCK) or getattr(error, "winerror", None) in (32, 33)


def _stack_of(files: list[Path], name: str, profile, progress) -> tuple[ImageStack, Path | None]:
    """The stack of a scan's files, and the newest of them when it was left out."""
    _see_that_they_answer(files, progress)
    files, left_out = _without_half(files, profile)
    stack = load_stacks_from_files(files, name=name, h5_import_profile=profile, keep_order=True, progress=progress)
    return stack, left_out


def _shared_out(macro: Macro, count: int) -> list[str]:
    """Which arguments of a macro get the files of ``count`` scans: as many lists
    of files as there are scans, one for each. A macro without any gets them in
    its first argument for one file, with a run for each. None where it cannot
    take them. The dark image and the flat field of a macro of From History are
    left for the user: by their age the scans came into the wrong places."""
    beside = beside_the_data(macro)
    arguments = [one for one in file_arguments(macro) if one[0] not in beside]
    lists = [name for name, kind in arguments if kind == "files"]
    if lists:
        return lists[:count] if len(lists) >= count else []
    return [name for name, _kind in arguments[:1]]
