"""Loading data files: the load dialogs, a run by its ID or a name pattern,
folders, HDF5 import, files dropped on the Data Browser; and the download in
the background (``_when_local``) of files that a cloud drive keeps online
only. MainWindow takes these methods from :class:`LoadingMixin`.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import xarray as xr
from PyQt6.QtCore import QEventLoop, QTimer, Qt
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import (
    QApplication,
    QFileDialog,
    QInputDialog,
    QMenu,
    QMessageBox,
    QProgressDialog,
)

from pyathina import file_formats
from pyathina.browser_items import BROWSE_ONLY_SUFFIXES, IMPORTABLE_SUFFIXES
from pyathina.browser_tree import DataBrowserTree
from pyathina.cloud_files import (
    BackgroundDownload,
    cloud_name,
    is_online_only,
    online_only_files,
    total_size,
)
from pyathina.cursors import wait_cursor
from pyathina.experiment import format_size
from pyathina.file_checks import is_file, is_folder, whole_path
from pyathina.file_formats import SPECTRUM_FILE_SUFFIXES
from pyathina.formatting import composed
from pyathina.hdf5_profile_dialog import HDF5ImportProfileDialog
from pyathina.igor_io import ibw_is_profile, load_ibw
from pyathina.io import (
    HDF5_FILE_EXTENSIONS,
    MATCHABLE_IMAGE_SUFFIXES,
    _athina_experiment,
    _stxm_header,
    _text_dat,
    find_files_matching,
    import_remarks,
    list_folder_stack_files,
    load_all_from_h5,
    load_dat_folder,
    load_stack_auto,
    load_stacks_from_files,
    prefer_data_files,
    reading_error,
    stack_name_from_pattern,
    with_files_read_along,
)
from pyathina.models import ImageStack
from pyathina.project_io import is_experiment_file
from pyathina.source_files import without_repeats
from pyathina.table_dialog import TableImportDialog
from pyathina.table_import import Reading, Wanted, made_of, open_table, read_table
from pyathina.text_spectra import TEXT_SPECTRUM_KEY, is_elmitec_dat, load_text_spectra
from pyathina.ui_features import defer_call, keys_wait, run_dialog
from pyathina.workers import BackgroundCall

# The main window's log, not one of this file's own.
logger = logging.getLogger("pyathina.app")


class _FilesToLoad:
    """The files one load reads, while some of them are being downloaded.

    What a file holds can decide whether it loads (a ``.dat`` file of text
    does not, nor a ``.hdr`` that is no STXM scan), and one that a cloud drive
    keeps online only is not read to see it, which would download it while
    athina waits: it counts in until it is here, and is sorted out then.

    ``sources``, for each chosen file or folder, ID or pattern: its files, a
    function that says whether one of them loads, and one that lists the
    source anew, for when none of them does: then others load (the scans in a
    folder whose ``.dat`` files are text, the pictures beside such files).
    Both functions are told, by a function, which files not to read yet."""

    def __init__(self, sources) -> None:
        self._sources = [(loads, list_anew) for _files, loads, list_anew in sources]
        self._listed = [self._with_needed(files) for files, _loads, _anew in sources]
        self._downloaded: set[Path] = set()

    @staticmethod
    def _with_needed(files) -> dict[Path, list[Path]]:
        """Each file with all that is read for it (the images of a scan), as
        of now. What arrives during a download is not waited for: a folder
        being filled, or a scan being measured, would never load."""
        return {path: with_files_read_along([path]) for path in files}

    def _unread(self, path: Path) -> bool:
        return path not in self._downloaded and is_online_only(path)

    def to_download(self) -> list[Path]:
        """Those that are online only. Each is downloaded once: a drive may
        go on calling it that."""
        needed = (
            path for listed in self._listed for files in listed.values() for path in files
        )
        return [path for path in online_only_files(needed) if path not in self._downloaded]

    def look_again(self, downloaded: list[Path]) -> None:
        """Sort the files out, now that ``downloaded`` are here."""
        self._downloaded.update(downloaded)
        for index, (loads, list_anew) in enumerate(self._sources):
            self._listed[index] = {
                path: needed for path, needed in self._listed[index].items()
                if loads(path, self._unread)
            } or self._with_needed(list_anew(self._unread))

    def paths(self) -> list[Path]:
        return [path for listed in self._listed for path in listed]


def _some_of(reasons: list[str], shown: int) -> str:
    """The first ``shown`` of the files that were not imported, each with its
    reason, and how many more there are."""
    said = [reason.removesuffix(".") for reason in reasons[:shown]]
    if len(reasons) > shown:
        said.append(f"and {len(reasons) - shown} more")
    return "; ".join(said)


class LoadingMixin:
    """Files into the experiment: dialogs, patterns, drag and drop, downloads."""

    # While a load goes on after its download or search: the current folder
    # and the HDF5 import profile of when it was started. The user may have
    # chosen others since, for the next one.
    _load_started_with: tuple[str, dict[str, object] | None] | None = None

    def _load_settings(self) -> tuple[str, dict[str, object] | None]:
        return self._load_started_with or (
            self.experiment.current_folder_id,
            HDF5ImportProfileDialog.active_profile(self.settings),
        )

    @contextmanager
    def _load_goes_on(self, started_with):
        before, self._load_started_with = self._load_started_with, started_with
        try:
            yield
        finally:
            self._load_started_with = before

    # -------------------------------------------------- the load dialogs
    def load_stack_files_dialog(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select image files to load as one stack",
            "",
            file_formats.import_dialog_filter(),
        )
        if paths:
            self._load_files(paths)

    def load_dat_folder_dialog(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self,
            "Select folder containing DAT files",
            "",
        )
        if folder:
            self._load_dat_folder(folder)

    def load_hdf5_folder_dialog(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select HDF5 files for full import",
            "",
            file_formats.hdf5_dialog_filter(all_files="first"),
        )
        if paths:
            self._full_hdf5_import(paths)

    def import_table_dialog(self) -> None:
        """File > Import > Table…: files of columns, where the user says what
        is what."""
        dialog = TableImportDialog(self)
        dialog.make_local = lambda path: bool(self._download_with_dialog([path], "Import Table", dialog))
        if run_dialog(dialog):
            files, chosen = dialog.files, (dialog.reading(), dialog.wanted(), dialog.wanted_table())
            self._when_local(files, lambda: self._import_tables(files, *chosen))

    def set_hdf_import_profile_dialog(self) -> None:
        dialog = HDF5ImportProfileDialog(parent=self)
        dialog.make_local = lambda path: bool(
            self._download_with_dialog(
                with_files_read_along([path]), "Open sample HDF5 file", dialog
            )
        )
        run_dialog(dialog)

    # ------------------------------------------- files kept in the cloud
    @staticmethod
    def _download_text(pending: list[Path]) -> tuple[str, str]:
        """("Downloading X from OneDrive", "12 MB") for messages."""
        what = pending[0].name if len(pending) == 1 else f"{len(pending)} files"
        return (
            f"Downloading {what} from {cloud_name(pending[0])}",
            format_size(total_size(pending)),
        )

    def _when_local(self, paths, action, *, same_experiment: bool = True) -> bool:
        """Run ``action`` once the files are on this computer.

        A file a cloud drive keeps online only (OneDrive, iCloud Drive…)
        downloads on its first read, and a read on the GUI thread froze
        athina until it had. Such files are downloaded first, on a
        background thread, with athina usable meanwhile; then ``action``
        runs. With every file local it runs now. True when it ran now.

        With ``same_experiment`` (loads), ``action`` is skipped when
        another experiment was opened during the download: the data were
        meant for the one open when the load started.
        """
        # With the files a load reads along (an STXM header's images, a
        # ptychography scan's detector file), so none downloads mid-load.
        pending = online_only_files(with_files_read_along(paths))
        if not pending:
            action()
            return True
        self._download(pending, action, same_experiment=same_experiment)
        return False

    def _download(
        self, pending: list[Path], action, *, same_experiment: bool = True
    ) -> None:
        """Download online-only files in the background, then run ``action``
        (see :meth:`_when_local`)."""
        experiment, started_with = self.experiment, self._load_settings()
        label, size = self._download_text(pending)
        self._download_count += 1
        task_id = f"download_{self._download_count}"
        total = len(pending)
        self.task_center.update_task(task_id, label, 0, total)
        message = f"{label} ({size})…"
        self.statusBar().showMessage(message)

        def progress(done: int, count: int, _name: str) -> None:
            self.task_center.update_task(task_id, label, done, count)

        @keys_wait()
        def finished(error: str) -> None:
            if self._saving:
                # Change nothing while the experiment is being written.
                QTimer.singleShot(250, lambda: finished(error))
                return
            if job in self._downloads:
                self._downloads.remove(job)
            job.deleteLater()
            if self.statusBar().currentMessage() == message:
                self.statusBar().clearMessage()
            if error == "cancelled":
                self.task_center.update_task(
                    task_id, label, 0, total, state="cancelled"
                )
                return
            if error:
                self.task_center.update_task(
                    task_id, label, 0, total, state="failed"
                )
                QMessageBox.critical(
                    self,
                    "Download error",
                    f"Could not download from {cloud_name(pending[0])}:\n{error}",
                )
                return
            if same_experiment and self.experiment is not experiment:
                self.task_center.update_task(
                    task_id,
                    f"{label}: not loaded, another experiment is open",
                    total,
                    total,
                    state="cancelled",
                )
                self.statusBar().showMessage(
                    f"{label}: done, but another experiment is open now, so "
                    "nothing was loaded. Load it again here if you want it."
                )
                return
            self.task_center.update_task(
                task_id, label, total, total, state="finished"
            )
            with self._load_goes_on(started_with):
                action()

        job = BackgroundDownload(
            pending, on_progress=progress, on_done=finished, parent=self
        )
        # What it is for: quitting asks as long as something will be loaded.
        job.experiment = experiment if same_experiment else None
        self._downloads.append(job)
        job.start()

    def _load_when_local(
        self, files: _FilesToLoad, load, failed, pending: list[Path] | None = None
    ) -> None:
        """``load(paths)`` once the files are on this computer; those that
        are online only are downloaded first, in the background.
        ``failed(error)`` when they cannot be listed again after that.
        ``pending``: ``files.to_download()``, where it has been asked in a
        thread, for the drive can be slow."""
        if pending is None:
            pending = files.to_download()
        if not pending:
            load(files.paths())
            return

        def downloaded() -> None:
            try:
                files.look_again(pending)
            except Exception as exc:
                failed(exc)
                return
            self._load_when_local(files, load, failed)

        self._download(pending, downloaded)

    def _download_with_dialog(self, paths, title: str, parent=None) -> bool | None:
        """Download online-only files before work that has to finish now
        (opening an experiment): a progress window with Cancel, over
        ``parent`` (the main window), while athina keeps drawing. True when
        every file is local, None when cancelled, False when the download
        failed."""
        pending = online_only_files(paths)
        if not pending:
            return True
        label, size = self._download_text(pending)
        dialog = QProgressDialog(f"{label} ({size})…", "Cancel", 0, 0, parent or self)
        dialog.setWindowTitle(title)
        dialog.setWindowModality(Qt.WindowModality.ApplicationModal)
        dialog.setMinimumDuration(0)
        dialog.setAutoClose(False)
        dialog.setAutoReset(False)
        state: dict[str, str] = {}
        loop = QEventLoop()

        def finished(error: str) -> None:
            state.setdefault("error", error)
            loop.quit()

        job = BackgroundDownload(pending, on_done=finished, parent=self)
        dialog.canceled.connect(loop.quit)
        job.start()
        dialog.show()
        loop.exec()
        dialog.close()
        dialog.deleteLater()
        if "error" not in state:
            # The file being read finishes in the background.
            job.cancel()
            self.statusBar().showMessage("Download cancelled.")
            return None
        if state["error"]:
            QMessageBox.critical(
                parent or self,
                "Download error",
                f"Could not download from {cloud_name(pending[0])}:\n"
                f"{state['error']}",
            )
            return False
        return True

    # ------------------------------------ loading each file, or a folder
    def load_workspace_paths(
        self, paths: list[str], *, folder_id: str | None = None
    ) -> None:
        """Load each file as its own dataset (Import: Load, double-click),
        into the current folder, or the one it was dropped on.

        Online-only files are downloaded first, in the background
        (:meth:`_load_when_local`)."""
        self._load_paths(
            paths,
            lambda files: self._load_files_separately(without_repeats(files), folder_id),
        )

    def _load_paths(self, paths, load) -> None:
        """``load(files)`` with the files that ``paths``, files and folders,
        load from, once they are on this computer."""

        def failed(error: Exception) -> None:
            logger.error("Load failed", exc_info=error)
            QMessageBox.critical(self, "Load error", str(error))

        try:
            files = self._files_to_load(paths)
        except Exception as exc:
            failed(exc)
            return
        self._load_when_local(files, load, failed)

    @staticmethod
    def _files_of(path: Path, unread) -> list[Path]:
        """What a chosen file or folder loads from."""
        if path.is_dir():
            return list_folder_stack_files(path, unread=unread)
        if path.is_file():
            return [path]
        raise ValueError(f"Selected path does not exist: {path}")

    def _files_to_load(self, paths) -> _FilesToLoad:
        chosen = [Path(path) for path in paths]
        if not chosen:
            raise ValueError("No image files were selected.")

        def of_a_folder(path: Path, unread) -> bool:
            return path.is_file() and (
                _stxm_header(path, unread)
                if path.suffix.casefold() != ".dat" else not _text_dat(path, unread)
            )

        return _FilesToLoad([
            (
                self._files_of(path, is_online_only),
                of_a_folder if path.is_dir() else lambda file, _unread: file.is_file(),
                partial(self._files_of, path),
            )
            for path in chosen
        ])

    def _drop_folder(self, folder_id: str | None) -> str:
        """The folder a load goes to: the one the files were dropped on, else
        the current one of when the load was started."""
        return self._folder_of_start(folder_id or self._load_settings()[0])

    @classmethod
    def _read_separately(cls, files: list[Path], profile) -> tuple[list, list[str], list[str], list[Path]]:
        """What the files hold, for :meth:`_load_files_separately`: the images
        and spectra, why files could not be read, what else was not imported,
        and the athina experiments among them. Touches no window."""
        # Text files that hold no spectrum (notes beside the data, say),
        # files without an image, and those that cannot be read (one still
        # being written, say) are named in the status bar; the other files
        # load all the same.
        not_imported: list[str] = []
        failures: list[str] = []
        # athina experiments are browsed, and their datasets dragged from
        # there: read as plain HDF5 files, they give each dataset twice and
        # without its axes and name.
        experiments = [
            path for path in files
            if cls._is_hdf5_path(path) and is_experiment_file(path)
        ]
        loaded_items: list[tuple[str, ImageStack | xr.DataArray]] = []
        for path in files:
            if path in experiments:
                continue
            try:
                if cls._is_hdf5_path(path) and profile is None:
                    loaded_items.extend(
                        ("hdf5", data)
                        for data in load_all_from_h5(path, unread=not_imported, everything=False)
                    )
                elif cls._is_igor_binary_wave_path(path):
                    loaded_items.append(("ibw", load_ibw(path)))
                elif cls._is_text_spectrum_path(path):
                    # Each column after x: a spectrum of its own.
                    try:
                        spectra = load_text_spectra(path)
                    except ValueError as exc:
                        not_imported.append(str(exc))
                        continue
                    loaded_items.extend(("text", spectrum) for spectrum in spectra)
                else:
                    loaded_items.append(
                        (
                            "stack",
                            load_stack_auto(
                                path,
                                import_profile=(
                                    profile if cls._is_hdf5_path(path) else None
                                ),
                            ),
                        )
                    )
            except Exception as exc:
                logger.exception("Load failed")
                failures.append(reading_error(path, exc))
        not_imported += [
            f"no image in {data.name}"
            for _kind, data in loaded_items
            if cls._holds_no_image(data)
        ]
        loaded_items = [
            (kind, data) for kind, data in loaded_items if not cls._holds_no_image(data)
        ]
        return loaded_items, failures, not_imported, experiments

    def _load_files_separately(
        self, files: list[Path], folder_id: str | None = None, *, run=None, failed=None
    ) -> list[str]:
        """Each file as datasets of its own; returns their ids. ``run(work)``
        reads the files, in a thread say; ``failed(reasons)`` is told, in place
        of the user, when nothing could be loaded."""
        read = partial(self._read_separately, files, self._active_hdf5_import_profile())
        loaded_items, failures, not_imported, experiments = run(read) if run else read()
        browsing = ""
        if experiments:
            self.browse_experiment_paths(experiments)
            browsing = "Browsing athina experiment(s) " + ", ".join(
                path.name for path in experiments[:3]
            ) + ": drag datasets from there"
        not_imported = failures + not_imported
        if failures and (loaded_items or browsing):
            self._notify_not_imported(failures)
        elif failed is not None and not_imported and not (loaded_items or browsing):
            failed(not_imported)
            return []
        elif failures:
            more = f"\n… and {len(not_imported) - 10} more" if len(not_imported) > 10 else ""
            QMessageBox.critical(self, "Load error", "\n".join(not_imported[:10]) + more)
            return []
        if not loaded_items:
            if browsing:
                self.statusBar().showMessage(browsing)
            if not_imported:
                self.notify("Not imported: " + _some_of(not_imported, 2), 8000)
            return []

        added: list[str] = []
        parent_id = self._drop_folder(folder_id)
        last_item_id = None
        stack_count = 0
        profile_count = 0
        # Runs of numbers a text file held besides the one read, by file.
        left_out: dict[str, int] = {}
        for kind, data in loaded_items:
            if isinstance(data, ImageStack):
                item = self.experiment.add_stack(data, parent_id=parent_id)
                stack_count += 1
            else:
                item = self.experiment.add_profile(
                    data,
                    name=str(data.name or "profile"),
                    kind={"text": "Text spectrum", "hdf5": "HDF5 dataset"}.get(kind, "Igor wave"),
                    parent_id=parent_id,
                )
                profile_count += 1
                record = data.attrs.get(TEXT_SPECTRUM_KEY)
                if isinstance(record, dict):
                    left_out[str(record.get("file", ""))] = int(
                        record.get("other_blocks", 0) or 0
                    )
            last_item_id = item.item_id
            added.append(item.item_id)
        self._mark_experiment_dirty("load")
        self._refresh_browser(select_id=last_item_id)
        self._show_browser_if_alone()  # else nothing of it is seen
        pieces = []
        if stack_count:
            pieces.append(f"{stack_count} dataset(s)")
        if profile_count:
            pieces.append(f"{profile_count} profile(s)")
        message = f"Added {' and '.join(pieces)} separately"
        if sum(left_out.values()):
            message += (
                f"; {sum(left_out.values())} other block(s) of numbers left out "
                "(each file's longest was read)"
            )
        message += import_remarks(data for _kind, data in loaded_items)
        if not_imported:
            message += "; not imported: " + _some_of(not_imported, 2)
        if browsing:
            message += f". {browsing}"
        self.statusBar().showMessage(message)
        return added

    def _import_tables(self, files: list[Path], how: Reading, wanted: Wanted, table: str) -> list[str]:
        """The tables of these files, all read alike, as datasets in the
        current folder; returns their ids."""
        loaded: list = []
        not_imported: list[str] = []
        QApplication.setOverrideCursor(wait_cursor())
        try:
            for path in without_repeats(files):
                try:
                    file = open_table(path)
                    loaded += made_of(file, read_table(file, how, table), wanted)
                except Exception as exc:
                    logger.exception("Import of a table failed")
                    not_imported.append(reading_error(path, exc))
        finally:
            QApplication.restoreOverrideCursor()
        if not loaded:
            more = f"\n… and {len(not_imported) - 10} more" if len(not_imported) > 10 else ""
            QMessageBox.critical(self, "Import Table", "\n".join(not_imported[:10]) + more)
            return []
        parent_id = self._drop_folder(None)
        added = [
            self.experiment.add_stack(data, parent_id=parent_id) if isinstance(data, ImageStack)
            else self.experiment.add_profile(data, name=str(data.name), kind="Text spectrum", parent_id=parent_id)
            for data in loaded
        ]
        ids = [item.item_id for item in added]
        self._mark_experiment_dirty("load")
        self._refresh_browser(select_id=ids[-1])
        self._show_browser_if_alone()
        if not self.workspace.naming_a_row_of(self.experiment):
            self.workspace.select_datasets(ids)
        if not_imported:
            self._notify_not_imported(not_imported)
        read = len(files) - len(not_imported)
        self.statusBar().showMessage(
            f"Added {len(ids)} dataset(s) from {files[0].name if len(files) == 1 else f'{read} files'}"
            + import_remarks(loaded)
            + (f"; not imported: {_some_of(not_imported, 2)}" if not_imported else "")
        )
        return ids

    def _notify_not_imported(self, failures: list[str]) -> None:
        """Files that could not be read, while others were loaded."""
        self.notify("Not imported: " + _some_of(failures, 3), 12000)

    # --------------------------------- files dropped on the Data Browser
    def dragEnterEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self._accept_file_drag(event)

    def dragMoveEvent(self, event) -> None:  # noqa: N802
        self._accept_file_drag(event)

    def _accept_file_drag(self, event) -> None:
        if DataBrowserTree.local_paths(event.mimeData()):
            # Copy, never move: the files stay where they are.
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()
        else:
            event.ignore()

    def dropEvent(self, event) -> None:  # noqa: N802
        paths = DataBrowserTree.local_paths(event.mimeData())
        if not paths:
            event.ignore()
            return
        event.setDropAction(Qt.DropAction.CopyAction)
        event.accept()
        position = self.mapToGlobal(event.position().toPoint())
        defer_call(
            self,
            lambda: self.import_dropped_files(
                paths, self.experiment.current_folder_id, position
            ),
            0,
        )

    def import_dropped_files(self, paths, folder_id: str, position=None) -> None:
        """Files and folders dragged from the file manager onto the Data
        Browser, imported into ``folder_id``."""
        if self._saving:
            return
        candidates = [Path(path) for path in paths]
        supported = [
            path for path in candidates
            if path.is_dir()
            or (path.is_file() and path.suffix.casefold() in IMPORTABLE_SUFFIXES)
        ]
        skipped = [path.name for path in candidates if path not in supported]
        if skipped:
            self.notify(
                "Not imported (unsupported): " + ", ".join(skipped[:3])
                + ("…" if len(skipped) > 3 else ""),
                6000,
            )
        if not supported:
            return
        if len(supported) == 1 and supported[0].is_file():
            path = supported[0]
            # Only the file itself tells an athina experiment from data, and
            # what to do with one is asked here. So a file that may be one
            # is downloaded now, in a window with Cancel, as Open does: a
            # question that came by itself later would take the keys typed
            # somewhere else.
            may_be_one = path.suffix.casefold() in file_formats.ATHINA_EXPERIMENT.extensions
            if may_be_one and not self._download_with_dialog([path], "Import"):
                return
            if (may_be_one or not is_online_only(path)) and is_experiment_file(path):
                choice = self._choose_drop_action(
                    ["Open this experiment", "Browse its datasets…"], position
                )
                if choice == "Open this experiment":
                    self.open_experiment_file(path)
                elif choice == "Browse its datasets…":
                    self.browse_experiment_paths([str(path)])
                return
        browse = [p for p in supported if p.suffix.casefold() in BROWSE_ONLY_SUFFIXES]
        load = [p for p in supported if p not in browse]
        if browse:
            self.browse_experiment_paths([str(path) for path in browse])
        if not load:
            return
        as_stack = False
        only_spectra = all(
            path.is_file() and path.suffix.casefold() in SPECTRUM_FILE_SUFFIXES
            for path in load
        )
        if (len(load) > 1 or load[0].is_dir()) and not only_spectra:
            choice = self._choose_drop_action(
                ["Import as separate datasets", "Import as one stack"], position
            )
            if choice is None:
                return
            as_stack = choice == "Import as one stack"
        if as_stack:
            self.load_workspace_stack_paths(
                [str(path) for path in load], folder_id=folder_id
            )
        else:
            self.load_workspace_paths([str(path) for path in load], folder_id=folder_id)

    def _choose_drop_action(self, options: list[str], position=None) -> str | None:
        menu = QMenu(self)
        actions = {menu.addAction(text): text for text in options}
        menu.addSeparator()
        menu.addAction("Cancel")
        chosen = menu.exec(position if position is not None else QCursor.pos())
        menu.deleteLater()
        return actions.get(chosen)

    # ------------------------------ one stack; run IDs and name patterns
    def load_workspace_stack_paths(
        self, paths: list[str], *, folder_id: str | None = None
    ) -> None:
        """Load the files as one stack (Import: Load as stack), into the
        current folder, or the one they were dropped on; online-only files
        are downloaded first."""
        selected = [Path(path) for path in paths]
        if len(selected) == 1 and selected[0].is_dir():
            self._load_dat_folder(selected[0], folder_id)
            return
        self._load_paths(
            paths,
            lambda files: self._load_stack_files(without_repeats(files), folder_id),
        )

    def _load_stack_files(self, files: list[Path], folder_id: str | None) -> None:
        # Spectra are no layers: each becomes a dataset of its own, and the
        # images, if any, make the stack.
        # By content too: a .dat file of text spectra (not an Elmitec
        # image) or a 1D Igor wave stopped the whole stack.
        spectra = [
            path for path in files
            if self._is_text_spectrum_path(path)
            or (self._is_igor_binary_wave_path(path) and ibw_is_profile(path))
        ]
        images = [path for path in files if path not in spectra]
        if spectra:
            self.load_workspace_paths(
                [str(path) for path in spectra], folder_id=folder_id
            )
            if not images:
                self.notify(
                    "Spectra cannot be the layers of a stack: each was loaded "
                    "as a dataset of its own.",
                    6000,
                )
                return
        self._load_files(images, folder_id)

    def load_id_stack_from_root(self) -> None:
        """Load root-level files named ``*-ID-*`` or ``*-ID.*`` into a named
        stack."""
        identifier, accepted = QInputDialog.getText(
            self,
            "Load ID to stack",
            "File ID:",
        )
        identifier = str(identifier).strip()
        if not accepted or not identifier:
            return
        root = Path(self.workspace.root_edit.text()).expanduser()
        if not is_folder(root):
            QMessageBox.warning(
                self,
                "Load ID to stack",
                "The current loader root directory is not available.",
            )
            return
        marker = composed(f"-{identifier}-")

        def matching(unread) -> list[Path]:
            return prefer_data_files(
                path
                for path in root.iterdir()
                if (
                    is_file(path)
                    and not path.name.startswith(".")  # a Mac's "._" files
                    and marker in composed(path.stem) + "-"  # the ID can end the name
                    and path.suffix.casefold() in MATCHABLE_IMAGE_SUFFIXES
                    # Not read while online only (it would download now).
                    and (unread(path) or not self._is_text_spectrum_path(path))
                    and not _athina_experiment(path, unread)
                )
            )

        def load(matches: list[Path]) -> None:
            if not matches:
                QMessageBox.information(
                    self,
                    "Load ID to stack",
                    f"No supported files named *-{identifier}-* or *-{identifier}.* were found "
                    f"directly in {root}.",
                )
                return
            try:
                stack = load_stacks_from_files(
                    matches,
                    name=f"w{identifier}",
                    h5_import_profile=self._active_hdf5_import_profile(),
                )
            except Exception as exc:
                failed(exc)
                return
            stack.data_array.attrs["load_id"] = identifier
            stack.data_array.attrs["load_id_pattern"] = f"*-{identifier}[-.]*"
            stack.data_array.attrs["load_id_search_root"] = str(whole_path(root))
            stack.data_array.attrs["load_id_search_scope"] = "root_only"
            self.add_stack_to_experiment(stack, self._drop_folder(None))
            self.statusBar().showMessage(
                f"Added {stack.name} from {len(matches)} matching file(s)"
                + import_remarks([stack])
            )

        def failed(error: Exception) -> None:
            logger.error("Load ID to stack failed", exc_info=error)
            QMessageBox.critical(self, "Load ID to stack", str(error))

        def loads(path: Path, unread) -> bool:
            return (
                path.is_file()
                and (unread(path) or not self._is_text_spectrum_path(path))
                and not _athina_experiment(path, unread)
            )

        self._load_when_local(
            _FilesToLoad([(matching(is_online_only), loads, matching)]), load, failed
        )

    def show_pattern_loader(self) -> None:
        """Open the Import window at its "Load files by name" pattern."""
        self.workspace.show_import_window()
        self.workspace.pattern_edit.setFocus(Qt.FocusReason.OtherFocusReason)
        self.workspace.pattern_edit.selectAll()

    def load_pattern_stack_from_root(
        self,
        pattern: str,
        *,
        include_subfolders: bool = False,
    ) -> str | None:
        """Load the image files in the loader root whose names match a
        pattern into one stack (Igor athina "Filename pattern matching to
        stack"): ``*`` is any text, ``?`` one character; a pattern without
        wildcards matches names that contain it."""
        title = "Load files matching a pattern"
        pattern = str(pattern).strip()
        if not pattern:
            QMessageBox.information(
                self, title, "Enter a filename pattern, such as *-0042-*."
            )
            return None
        root = Path(self.workspace.root_edit.text()).expanduser()
        if not is_folder(root):
            QMessageBox.warning(
                self, title, "The current loader root directory is not available."
            )
            return None
        return self._find_and_load_matching(pattern, root, include_subfolders)

    def _find_and_load_matching(
        self, pattern: str, root: Path, include_subfolders: bool, *, again: bool = False
    ) -> str | None:
        """``again``: a second time, since the files found first were all text."""
        if include_subfolders:
            self._search_matching_files_in_background(pattern, root, again=again)
            return None
        try:
            matches = find_files_matching(root, pattern, include_subfolders=False)
        except ValueError as exc:
            QMessageBox.warning(self, "Load files matching a pattern", str(exc))
            return None
        return self._load_matching_files(
            pattern, root, matches, include_subfolders=False, again=again
        )

    def _search_matching_files_in_background(
        self, pattern: str, root: Path, *, again: bool = False
    ) -> None:
        """Load matching with Subfolders: walking every folder below the
        root can take long (a cloud drive lists folders over the network),
        so the search runs on a thread, with athina usable; then the files
        load (:meth:`_load_matching_files`)."""
        title = "Load files matching a pattern"
        experiment, started_with = self.experiment, self._load_settings()
        self._download_count += 1
        task_id = f"search_{self._download_count}"
        label = f"Searching for {pattern} in and below {root.name or root}"
        self.task_center.update_task(task_id, label, 0, 1)
        self.statusBar().showMessage(f"{label}…")

        @keys_wait()
        def found(matches, error) -> None:
            if self._saving:
                # Change nothing while the experiment is being written.
                QTimer.singleShot(250, lambda: found(matches, error))
                return
            if job in self._background_calls:
                self._background_calls.remove(job)
            job.deleteLater()
            if error is not None:
                self.task_center.update_task(task_id, label, 0, 1, state="failed")
                if isinstance(error, ValueError):
                    QMessageBox.warning(self, title, str(error))
                else:
                    QMessageBox.critical(
                        self, title, f"Searching {root} failed:\n{error}"
                    )
                return
            if self.experiment is not experiment:
                self.task_center.update_task(
                    task_id,
                    f"{label}: not loaded, another experiment is open",
                    1,
                    1,
                    state="cancelled",
                )
                self.statusBar().showMessage(
                    f"{label}: done, but another experiment is open now, so "
                    "nothing was loaded."
                )
                return
            self.task_center.update_task(task_id, label, 1, 1, state="finished")
            with self._load_goes_on(started_with):
                self._load_matching_files(
                    pattern, root, matches, include_subfolders=True, again=again
                )

        job = BackgroundCall(
            lambda: find_files_matching(root, pattern, include_subfolders=True),
            on_done=found,
            parent=self,
        )
        self._background_calls.append(job)
        job.start()

    def _load_matching_files(
        self,
        pattern: str,
        root: Path,
        matches: list[Path],
        *,
        include_subfolders: bool,
        again: bool = False,
    ) -> str | None:
        title = "Load files matching a pattern"
        where = "in and below" if include_subfolders else "directly in"
        added: list[str] = []

        def loads(path: Path, unread) -> bool:
            return (
                path.is_file()
                and not _text_dat(path, unread)
                and not _athina_experiment(path, unread)
            )

        def failed(error: Exception) -> None:
            logger.error("Load files matching a pattern failed", exc_info=error)
            QMessageBox.critical(self, title, str(error))

        def load(files: list[Path]) -> None:
            if matches and not files and not again:
                # All text, which showed only now: search again, for pictures
                # that gave way to them.
                self._find_and_load_matching(
                    pattern, root, include_subfolders, again=True
                )
                return
            if not files:
                QMessageBox.information(
                    self,
                    title,
                    f"No image files matching {pattern} were found {where} {root}.",
                )
                return
            QApplication.setOverrideCursor(wait_cursor())
            try:
                stack = load_stacks_from_files(
                    files,
                    name=stack_name_from_pattern(pattern, root.name),
                    # As Load as stack: the profile says which dataset of an
                    # HDF5 file is the image (each file's largest was taken).
                    h5_import_profile=self._active_hdf5_import_profile(),
                )
            except Exception as exc:
                QApplication.restoreOverrideCursor()
                failed(exc)
                return
            QApplication.restoreOverrideCursor()
            stack.data_array.attrs["load_pattern"] = pattern
            stack.data_array.attrs["load_pattern_search_root"] = str(whole_path(root))
            stack.data_array.attrs["load_pattern_search_scope"] = (
                "subfolders" if include_subfolders else "root_only"
            )
            item_id = self.add_stack_to_experiment(stack, self._drop_folder(None))
            item = self.experiment.get(item_id)
            name = item.name if item is not None else stack.name
            self.statusBar().showMessage(
                f"Added {name} from {len(files)} file(s) matching {pattern}"
                + import_remarks([stack])
            )
            added.append(item_id)

        # Online-only files download first: then None is returned now.
        self._load_when_local(
            _FilesToLoad([(matches, loads, lambda _unread: [])]), load, failed
        )
        return added[0] if added else None

    @staticmethod
    def _holds_no_image(data) -> bool:
        """What a scan stopped before its first image leaves: no window can
        show it."""
        return isinstance(data, ImageStack) and not data.data.size

    @staticmethod
    def _is_hdf5_path(path: str | Path) -> bool:
        return Path(path).suffix.lower() in HDF5_FILE_EXTENSIONS

    @staticmethod
    def _is_igor_binary_wave_path(path: str | Path) -> bool:
        return Path(path).suffix.lower() == ".ibw"

    @staticmethod
    def _is_text_spectrum_path(path: str | Path) -> bool:
        """A text file of spectra: by its name, or a ``.dat`` file that is
        not an Elmitec image (no UKSOFT2001 header)."""
        suffix = Path(path).suffix.casefold()
        if suffix in SPECTRUM_FILE_SUFFIXES:
            return True
        return suffix == ".dat" and not is_elmitec_dat(path)

    # ------------------------------------------------- reading the files
    @staticmethod
    def _list_hdf5_files_in_folder(folder: str | Path) -> list[Path]:
        path = Path(folder)
        if not path.is_dir():
            raise ValueError(f"Not a folder: {path}")
        files = [
            child
            for child in path.iterdir()
            if is_file(child)
            and not child.name.startswith(".")
            and child.suffix.lower() in HDF5_FILE_EXTENSIONS
        ]
        files.sort(key=lambda item: composed(item.name).casefold())
        if not files:
            raise ValueError(f"No HDF5 files were found in folder: {path}")
        return files

    def _active_hdf5_import_profile(self) -> dict[str, object] | None:
        return self._load_settings()[1]

    def _load_files(self, paths, folder_id: str | None = None) -> None:
        """Load files as one stack once they are local (online-only ones
        are downloaded first, in the background)."""
        files = [Path(path) for path in paths]
        self._when_local(files, lambda: self._load_files_now(files, folder_id))

    def _load_files_now(
        self, files: list[Path], folder_id: str | None = None
    ) -> str | None:
        try:
            profile = self._active_hdf5_import_profile()
            if profile is None and any(self._is_hdf5_path(path) for path in files):
                raise ValueError(
                    "Loading HDF5 files as one stack requires an active HDF "
                    "import profile. Use File > Import > HDF5 Import Profile…, "
                    "or use Load selected to import the whole HDF5 file."
                )
            stack = load_stacks_from_files(
                files,
                h5_import_profile=profile,
            )
        except Exception as exc:
            logger.exception("Load failed")
            QMessageBox.critical(self, "Load error", str(exc))
            return None
        item_id = self.add_stack_to_experiment(stack, self._drop_folder(folder_id))
        self.statusBar().showMessage(
            f"Added {stack.name} ({stack.n_images} frame(s))"
            + import_remarks([stack])
        )
        return item_id

    def _load_hdf5_folder(self, folder) -> None:
        self._full_hdf5_import([folder])

    def _full_hdf5_import(self, paths: list[str | Path]) -> None:
        try:
            files: list[Path] = []
            seen: set[str] = set()
            for value in paths:
                path = Path(value)
                if path.is_dir():
                    candidates = self._list_hdf5_files_in_folder(path)
                elif path.is_file() and self._is_hdf5_path(path):
                    candidates = [path]
                elif path.is_file():
                    raise ValueError(f"Not an HDF5 file: {path}")
                else:
                    raise ValueError(f"Selected path does not exist: {path}")
                for candidate in candidates:
                    key = str(whole_path(candidate))
                    if key not in seen:
                        seen.add(key)
                        files.append(candidate)
            if not files:
                raise ValueError("No HDF5 files were selected.")
        except Exception as exc:
            logger.exception("Full HDF5 import failed")
            QMessageBox.critical(self, "Full HDF5 import", str(exc))
            return
        self._when_local(files, lambda: self._full_hdf5_import_now(files))

    def _full_hdf5_import_now(self, files: list[Path]) -> None:
        # athina experiments are browsed, as Load does: read as plain HDF5
        # files their stored arrays came in twice, without axes or names.
        experiments = [path for path in files if is_experiment_file(path)]
        if experiments:
            self.browse_experiment_paths(experiments)
            files = [path for path in files if path not in experiments]
            if not files:
                return
        try:
            imported = []
            empty = []
            unread: list[str] = []
            for file_path in files:
                try:
                    datasets = load_all_from_h5(file_path, unread=unread)
                except Exception as exc:
                    logger.exception("Full HDF5 import failed")
                    unread.append(reading_error(file_path, exc))
                    continue
                for data in datasets:
                    if self._holds_no_image(data):
                        empty.append(data.name)
                        continue
                    # (What a NeXus file calls its data has a name.)
                    if data.name.startswith(f"{file_path.name}:"):
                        data.name = file_path.name
                    imported.append(data)
            if unread and not imported and not empty:
                raise ValueError("\n".join(unread[:10]))
        except Exception as exc:
            logger.exception("Full HDF5 import failed")
            QMessageBox.critical(self, "Full HDF5 import", str(exc))
            return
        last_item_id = None
        parent_id = self._drop_folder(None)
        for data in imported:
            if isinstance(data, ImageStack):
                item = self.experiment.add_stack(data, parent_id=parent_id)
            else:
                item = self.experiment.add_profile(
                    data, name=str(data.name), kind="HDF5 dataset", parent_id=parent_id
                )
            last_item_id = item.item_id
        self._mark_experiment_dirty("full_hdf5_import")
        self._refresh_browser(select_id=last_item_id)
        self._show_browser_if_alone()
        if unread:
            self._notify_not_imported(unread)
        self.statusBar().showMessage(
            f"Added {len(imported)} dataset(s) from {len(files)} HDF5 file(s)"
            + (f"; no image in {', '.join(empty[:2])}" if empty else "")
            + import_remarks(imported)
            + (f"; not imported: {_some_of(unread, 2)}" if unread else "")
        )

    def _load_dat_folder(self, folder, folder_id: str | None = None) -> None:
        """Load a folder's DAT files as one stack once they are local."""
        self._load_paths(
            [folder], lambda files: self._load_dat_folder_now(folder, files, folder_id)
        )

    def _load_dat_folder_now(
        self, folder, files: list[Path], folder_id: str | None = None
    ) -> str | None:
        try:
            stack = load_dat_folder(folder, files=files)
        except Exception as exc:
            logger.exception("Load failed")
            QMessageBox.critical(self, "Load error", str(exc))
            return None
        item_id = self.add_stack_to_experiment(stack, self._drop_folder(folder_id))
        self.statusBar().showMessage(
            f"Added {stack.name} ({stack.n_images} frame(s))"
            + import_remarks([stack])
        )
        return item_id

    def add_stack_to_experiment(
        self, stack: ImageStack, folder_id: str | None = None
    ) -> str:
        item = self.experiment.add_stack(stack, parent_id=folder_id)
        self._mark_experiment_dirty("add_stack")
        self._refresh_browser(select_id=item.item_id)
        self._show_browser_if_alone()
        return item.item_id
