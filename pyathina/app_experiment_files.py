"""Experiment files: New, Open (athina's and Igor's), Open Recent, Browse
Experiment and copying from it, Revert, Save and Save As, autosave and its
recovery, and closing what shows the old experiment before another replaces
it. MainWindow takes these methods from :class:`ExperimentFilesMixin`.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from PyQt6 import sip
from PyQt6.QtCore import QEventLoop, Qt
from PyQt6.QtWidgets import QApplication, QColorDialog, QFileDialog, QMessageBox

from pyathina import example_experiment, file_formats, saved_graphs
from pyathina.app_alignment import ALIGNMENT_EXPERIMENT_METADATA_KEY
from pyathina.app_scan_notes import add_scan_notes, kept_scan_notes
from pyathina.autosave import AutosaveManager, delete_recovery, find_recoverable
from pyathina.browser_tree import ExperimentBrowserWindow
from pyathina.cursors import wait_cursor
from pyathina.experiment import (
    BACKUP_METADATA_KEY,
    BACKUP_SUFFIX,
    GLOBAL_DRIFT_REFERENCE_METADATA_KEY,
    SAVED_ROI_VIEW_METADATA_KEY,
    Experiment,
    with_new_ids,
)
from pyathina.experiment_dialogs import SaveProgressDialog
from pyathina.experiment_versions import FileVersion, file_version, is_another_version
from pyathina.export_dialogs import ask_replace_file
from pyathina.file_checks import is_file, is_folder, whole_path, write_protected
from pyathina.igor_io import (
    H5_ID_PREFIX,
    UNREAD_DATASETS_KEY,
    load_browsable_experiment,
    load_h5xp_packed_data_experiment,
    load_pxp_experiment,
    skipped_waves_summary,
    unread_datasets_text,
)
from pyathina.io import IMPORT_NOTE_KEY
from pyathina.preferences import Preferences
from pyathina.project_io import load_experiment_hdf5, save_experiment_hdf5
from pyathina.source_files import is_source_file
from pyathina.tool_windows import (
    STAY_LISTED,
    forget_windows,
    kinds_closing_with_experiment,
    windows_of,
)
from pyathina.ui_features import add_menu_entry, run_dialog
from pyathina.window_placement import place_beside

RECENT_EXPERIMENTS_SETTINGS_KEY = "experiment/recent_h5_files"
# Saves slower than this show a progress window.
SAVE_PROGRESS_DELAY_S = 0.5
# The main window's log, not one of this file's own.
logger = logging.getLogger("pyathina.app")


class ExperimentFilesMixin:
    """New, Open, Browse, Revert and Save of experiments."""

    # ------------------------------------------------------------ autosave
    def _install_autosave(self) -> None:
        self.autosave = AutosaveManager(
            prepare=self._prepare_experiment_for_saving,
            experiment=lambda: self.experiment,
            project_path=lambda: self.project_path,
            busy=self._long_processing_running,
            state_key=lambda: (
                self._autosave_generation,
                self._experiment_light_fingerprint(),
            ),
            project_seen=self._project_version_note,
            nothing_to_save=self._nothing_to_save,
            parent=self,
        )
        self.autosave.saved.connect(
            lambda _path: self.statusBar().show_here(
                "Autosaved a recovery copy of the experiment.", 4000
            )
        )
        self.autosave.failed.connect(lambda message: self.notify(message, 8000))
        self.autosave.skipped.connect(
            lambda message: self.statusBar().showMessage(message, 6000)
        )
        preferences = Preferences.load(self.settings)
        self.autosave.configure(
            preferences.autosave_enabled, preferences.autosave_minutes
        )

    def _prepare_experiment_for_saving(self) -> None:
        """Put pending edits into the experiment (Save and autosave)."""
        self._commit_open_notebooks()
        self._commit_open_notes(ask=False)
        if QApplication.mouseButtons() == Qt.MouseButton.NoButton:
            for window in list(self.figure_windows.values()):
                window.look_again(at_once=True)
        self._store_current_workspace_layout()
        self.experiment.metadata[ALIGNMENT_EXPERIMENT_METADATA_KEY] = (
            self._alignment_settings_payload()
        )

    def _long_processing_running(self) -> bool:
        return bool(
            self._saving
            or self._chunk_runs
            or self._alignment_running
            or self._xmld_fit_thread is not None
            or any(window.is_running for window in self.spectral_pca_windows)
        )

    def offer_autosave_recovery(self) -> bool:
        """At startup: offer recovery files left by a session that did not
        close normally. Returns True if one was recovered."""
        for entry in find_recoverable():
            when = entry["saved_utc"]
            try:
                when = datetime.fromisoformat(when).astimezone().strftime(
                    "%Y-%m-%d %H:%M"
                )
            except ValueError:
                pass
            prompt = QMessageBox(self)
            prompt.setIcon(QMessageBox.Icon.Warning)
            prompt.setWindowTitle("Recover experiment")
            doubts = []
            if entry["newer"]:
                doubts.append(
                    f"{entry['name']} itself was saved after that, on "
                    f"{entry['newer']:%Y-%m-%d %H:%M}: the copy is older."
                )
            if entry["computer"]:
                doubts.append(
                    f"The copy was made on the computer {entry['computer']}, "
                    "where athina may still be running."
                )
            prompt.setText(
                " ".join(
                    [
                        "athina did not close normally. An autosaved copy of "
                        f"{entry['name']} from {when} was found.",
                        *doubts,
                    ]
                )
            )
            prompt.setInformativeText(
                "Recover opens the copy; save it to keep it. Discard deletes "
                "the copy. Later keeps it and asks again at the next start."
                + (
                    f"\n\nExperiment file: {entry['project_path']}"
                    if entry["project_path"]
                    else ""
                )
            )
            recover = prompt.addButton("Recover", QMessageBox.ButtonRole.AcceptRole)
            discard = prompt.addButton("Discard", QMessageBox.ButtonRole.DestructiveRole)
            later = prompt.addButton("Later", QMessageBox.ButtonRole.RejectRole)
            prompt.setDefaultButton(later if doubts else recover)
            run_dialog(prompt)
            clicked = prompt.clickedButton()
            if clicked is discard:
                delete_recovery(entry["path"])
                continue
            if clicked is recover:
                return self._recover_autosave(entry)
        return False

    def _recover_autosave(self, entry: dict) -> bool:
        path = Path(entry["path"])
        if not self.open_experiment_file(path, confirm_unsaved=False, remember=False):
            return False
        # Back to the user's file (or untitled); unsaved until they save. Of
        # a damaged copy only a part is open: that keeps no file.
        if self.project_path is not None:
            self.project_path = entry["project_path"]
        if self.project_path is not None:
            # As the session before saw it: another athina may have saved it
            # since. (Older recovery copies do not say.)
            self._note_experiment_version(
                self.project_path, FileVersion.from_note(entry.get("project_seen"))
            )
        self._rebind_script_session()
        self._update_project_title()
        self.autosave.adopt(path)
        self._mark_experiment_dirty("recovered_autosave")
        self.notify(
            f"Recovered {entry['name']}. Save the experiment to keep it."
        )
        return True

    # ----------------------------------------- New, Open and Open Recent
    def open_example(self) -> None:
        """File > Open Example Experiment: a made-up experiment to learn athina with, and
        its notebook, which says what to do and what should come out."""
        before = self.experiment
        self._start_new_experiment("opening the example")
        if self.experiment is before:
            return  # what is open stays: not saved, or a calculation runs
        QApplication.setOverrideCursor(wait_cursor())
        try:
            notebook = example_experiment.fill(self.experiment)
        finally:
            QApplication.restoreOverrideCursor()
        self._refresh_browser(select_id=self.experiment.folders(self.experiment.root_folder_id)[0].folder_id)
        self.workspace.data_tree.expandAll()
        self.show_notebook(notebook.notebook_id)
        self.notebook_windows[notebook.notebook_id].set_reading(True)
        page = self.notebook_windows[notebook.notebook_id].centralWidget()
        page.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        page.setFocus()  # no cursor in its title: an A typed as it says went there
        # Nothing of the user's is in it yet: untouched, it asks nothing when
        # it goes. (As after Open, where the windows come to rest is no change.)
        self._windows_put_back = True
        self._mark_space_windows_known()
        self._mark_experiment_clean()
        self._drop_recovery_copy()
        self.statusBar().showMessage("This is the example. The notebook says what to try.")

    def create_new_experiment(self) -> None:
        self._start_new_experiment("creating a new experiment")

    def _start_new_experiment(self, before_what: str) -> None:
        if self._console_is_busy():
            return
        if self._alignment_running or self._xmld_fit_thread is not None:
            QMessageBox.information(
                self,
                "Processing running",
                f"Wait for drift correction or XMLD fitting to finish before {before_what}.",
            )
            return
        if not self._confirm_replace_experiment_with_unsaved_changes(before_what):
            return
        self._close_data_windows()
        self.experiment = Experiment()
        self._move_undo = None  # a move of the experiment before
        self._mark_space_windows_known()
        self._refresh_spaces_panel()
        self.project_path = None
        self._rebind_script_session()
        self.active_window_id = None
        self._manual_drift_states.clear()
        self._global_drift_reference = None
        self._global_reference_visible = False
        self._saved_roi_view = None
        self._transient_auto_delete_pending.clear()
        self._pending_background_removal = None
        self.processing.set_roi_view_saved(False)
        self.processing.set_active_target(None, None)
        self._sync_manual_drift_controls(None, None)
        self._refresh_browser(
            select_id=self.experiment.current_folder_id
        )
        self._mark_experiment_clean()
        self._update_project_title()
        self._drop_recovery_copy()
        self._reopen_data_browser()
        self.statusBar().showMessage("Created a new experiment.")

    def open_experiment_dialog(self) -> None:
        initial = str(
            self.settings.value(
                "experiment/last_directory",
                str(Path.home()),
            )
        )
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open experiment",
            initial,
            file_formats.open_experiment_dialog_filter(),
        )
        if path:
            if Path(path).suffix.casefold() in file_formats.IGOR_EXPERIMENT_SUFFIXES:
                self.open_igor_experiment_file(path)
            else:
                self.open_experiment_file(path)

    def _remember_recent_experiment(self, path: str | Path) -> None:
        resolved = whole_path(path)
        if resolved.suffix.lower() not in {".h5", ".hdf5"}:
            return
        normalized = str(resolved)
        self._recent_experiment_paths = [
            normalized,
            *[
                existing
                for existing in self._recent_experiment_paths
                if str(existing) != normalized
            ],
        ][:10]
        self.settings.setValue(
            RECENT_EXPERIMENTS_SETTINGS_KEY,
            self._recent_experiment_paths,
        )

    def _forget_recent_experiment(self, path: str | Path) -> None:
        normalized = str(whole_path(path))
        self._recent_experiment_paths = [
            existing
            for existing in self._recent_experiment_paths
            if str(existing) != normalized
        ]
        self.settings.setValue(
            RECENT_EXPERIMENTS_SETTINGS_KEY,
            self._recent_experiment_paths,
        )

    def _experiment_replace_action_for_path(self, path: str | Path) -> str:
        if (
            self.project_path is not None
            and whole_path(path) == whole_path(self.project_path)
        ):
            return "reloading this experiment"
        return "opening another experiment"

    def _open_recent_experiment(self, path: str) -> None:
        candidate = Path(path).expanduser()
        if not is_file(candidate):
            if is_folder(candidate.parent):
                self._forget_recent_experiment(candidate)
                said = "The experiment file no longer exists"
            else:
                said = "The folder of the experiment cannot be reached now"
            QMessageBox.information(
                self,
                "Recent experiment unavailable",
                f"{said}:\n{candidate}",
            )
            return
        if self._alignment_running:
            QMessageBox.information(
                self,
                "Alignment running",
                "Wait for drift correction to finish before opening a project.",
            )
            return
        if not self._confirm_replace_experiment_with_unsaved_changes(
            self._experiment_replace_action_for_path(candidate)
        ):
            return
        if (
            not self.open_experiment_file(candidate, confirm_unsaved=False)
            and not self._last_open_refused
            and is_file(candidate)
        ):
            # Only a file that could not be read leaves the list.
            self._forget_recent_experiment(candidate)

    def _rebuild_recent_experiments_menu(self, menu=None) -> None:
        """File > Open Recent, or another menu of the same entries (the
        empty Data Browser's Recent button)."""
        menu = self.recent_experiments_menu if menu is None else menu
        menu.clear()
        existing_paths, remembered = [], []
        for path in self._recent_experiment_paths[:10]:
            path = str(whole_path(path))
            if is_file(path):
                existing_paths.append(path)
                remembered.append(path)
            elif not is_folder(Path(path).parent):
                # A disk not plugged in, a server out of reach: not shown now,
                # but not forgotten either.
                remembered.append(path)
        if remembered != self._recent_experiment_paths:
            self._recent_experiment_paths = remembered
            self.settings.setValue(
                RECENT_EXPERIMENTS_SETTINGS_KEY,
                remembered,
            )
        if not existing_paths:
            empty_action = menu.addAction(
                "No recent experiments"
            )
            empty_action.setEnabled(False)
            return
        for index, path_text in enumerate(existing_paths, start=1):
            path = Path(path_text)
            label = f"{index}. {path.name} — {path.parent}"
            action = add_menu_entry(menu, label)
            action.setToolTip(path_text)
            action.triggered.connect(
                lambda _checked=False, value=path_text: (
                    self._open_recent_experiment(value)
                )
            )
        menu.addSeparator()
        clear_action = menu.addAction(
            "Clear Recent Experiments"
        )
        clear_action.triggered.connect(self._clear_recent_experiments)

    def _clear_recent_experiments(self) -> None:
        self._recent_experiment_paths.clear()
        self.settings.remove(RECENT_EXPERIMENTS_SETTINGS_KEY)

    def open_igor_h5xp_file(self, path: str | Path) -> bool:
        return self.open_igor_experiment_file(path)

    def open_igor_experiment_file(self, path: str | Path) -> bool:
        """An Igor experiment as the experiment (File > Open Experiment):
        an ``.h5xp`` file's /Packed Data, or a ``.pxp`` file's data
        folders. It is saved as an athina experiment."""
        if self._console_is_busy():
            return False
        if self._alignment_running or self._xmld_fit_thread is not None:
            QMessageBox.information(
                self,
                "Processing running",
                "Wait for drift correction or XMLD fitting to finish before opening a project.",
            )
            return False
        if not self._confirm_replace_experiment_with_unsaved_changes(
            "opening an Igor Pro experiment"
        ):
            return False
        source_path = Path(path).expanduser().resolve()
        # As open_experiment_file: an online-only file downloads first.
        if not self._download_with_dialog([source_path], "Open experiment"):
            return False
        is_pxp = source_path.suffix.casefold() == ".pxp"
        self.statusBar().showMessage(f"Opening {source_path.name}…")
        QApplication.setOverrideCursor(wait_cursor())
        QApplication.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
        try:
            experiment = (
                load_pxp_experiment(source_path, skip_packages=True) if is_pxp
                else load_h5xp_packed_data_experiment(source_path)
            )
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            self.statusBar().clearMessage()
            logger.exception("Open Igor Pro experiment failed")
            QMessageBox.critical(self, "Open Igor Pro experiment", str(exc) or type(exc).__name__)
            return False
        QApplication.restoreOverrideCursor()
        self._close_data_windows()
        self.experiment = experiment
        self._move_undo = None  # a move of the experiment before
        self._mark_space_windows_known()
        self._refresh_spaces_panel()
        self._manual_drift_states.clear()
        self._global_drift_reference = None
        self._global_reference_visible = False
        self._saved_roi_view = None
        self._transient_auto_delete_pending.clear()
        self._pending_background_removal = None
        self.processing.set_roi_view_saved(False)
        self.project_path = None
        self._rebind_script_session()
        self.active_window_id = None
        self.processing.set_active_target(None, None)
        self._sync_manual_drift_controls(None, None)
        self.settings.setValue(
            "experiment/import_last_directory",
            str(source_path.parent),
        )
        self._refresh_browser(select_id=self.experiment.current_folder_id)
        self._saved_experiment_fingerprint = ""
        self._saved_experiment_light_fingerprint = ""
        self._mark_experiment_dirty("imported_igor")
        self._update_project_title()
        self._reopen_data_browser()
        what = source_path.name if is_pxp else f"/Packed Data from {source_path.name}"
        skipped = skipped_waves_summary(experiment)
        note = experiment.metadata.get(IMPORT_NOTE_KEY)  # what the file lacks
        self.statusBar().showMessage(
            f"Imported {what}{f' ({skipped})' if skipped else ''}; save as .h5."
            + (f" {note}." if note else "")
        )
        return True

    # ------------------------------------------------- Browse Experiment
    def browse_experiment_dialog(self) -> None:
        initial = str(
            self.settings.value(
                "experiment/import_last_directory",
                self.workspace.root_edit.text() or str(Path.home()),
            )
        )
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Browse experiments",
            initial,
            file_formats.browse_dialog_filter(all_files="first"),
        )
        self.browse_experiment_paths(paths)

    def browse_experiment_paths(self, paths) -> None:
        """Open experiment files in read-only experiment browsers; an
        online-only file is downloaded first, in the background."""
        for value in paths:
            path = Path(value).expanduser().resolve()
            # A browser window does not belong to the open experiment.
            self._when_local(
                [path],
                lambda path=path: self._browse_experiment_path(path),
                same_experiment=False,
            )

    def _browse_experiment_path(self, path: Path) -> None:
        self.statusBar().showMessage(f"Reading {path.name}…")
        QApplication.setOverrideCursor(wait_cursor())
        QApplication.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
        try:
            imported = load_browsable_experiment(path)
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            self.statusBar().clearMessage()
            logger.exception("Browse experiment failed")
            QMessageBox.critical(
                self,
                "Browse experiment error",
                f"{path.name}: {exc}",
            )
            return
        QApplication.restoreOverrideCursor()
        window = ExperimentBrowserWindow(imported, path, self)
        window.take_requested.connect(self._take_browsed_nodes)
        window.closed.connect(
            lambda closed: self.experiment_browser_windows.remove(closed)
            if closed in self.experiment_browser_windows
            else None
        )
        self.experiment_browser_windows.append(window)
        place_beside(window, self._browse_anchor())
        window.show()
        window.raise_()
        self.settings.setValue(
            "experiment/import_last_directory",
            str(path.parent),
        )
        skipped = skipped_waves_summary(imported)
        note = imported.metadata.get(IMPORT_NOTE_KEY)  # of a plain HDF5 file
        unread = unread_datasets_text(imported.metadata.get(UNREAD_DATASETS_KEY, []))
        self.statusBar().showMessage(
            f"Browsing experiment {path.name}"
            + (f" ({skipped})" if skipped else "")
            + (f"; {note}" if note else "")
            + (f"; {unread}" if unread else "")
        )

    def _take_browsed_nodes(self, payload: dict) -> None:
        """Copy to Current Folder (or Return, a double-click) in a Browse
        experiment window: as dragging the rows into the current folder."""
        self.import_experiment_nodes(payload, self.experiment.current_folder_id)

    def import_experiment_nodes(
        self,
        payload: object,
        target_folder_id: str,
    ) -> None:
        if not isinstance(payload, dict):
            return
        source_path = Path(
            str(payload.get("source_path", ""))
        ).expanduser()
        nodes = payload.get("nodes")
        if not is_file(source_path) or not isinstance(nodes, list):
            QMessageBox.warning(
                self,
                "Import experiment error",
                "The dragged experiment data is no longer available.",
            )
            return
        def written() -> dict[str, int]:
            return {
                "notebook": len(self.experiment.notebooks()), "figure": len(self.experiment.figures()),
                "saved graph": len(saved_graphs.graph_records(self.experiment.metadata)),
            }

        before = written()
        try:
            imported = load_browsable_experiment(source_path)
            gone = sum(isinstance(node, dict) and not self._resolve_import_node(imported, node)[1] for node in nodes)
            added_ids = self._merge_imported_experiment_nodes(
                imported,
                source_path=source_path,
                target_folder_id=target_folder_id,
                nodes=nodes,
            )
        except Exception as exc:
            logger.exception("Import experiment failed")
            QMessageBox.critical(
                self,
                "Import experiment error",
                str(exc) or type(exc).__name__,
            )
            return
        brought = [f"{len(added_ids)} dataset(s)"]
        for what, count in ((what, count - before[what]) for what, count in written().items()):
            brought += [f"{count} {what}{'' if count == 1 else 's'}"] if count else []
        self._refresh_browser(
            select_id=added_ids[-1] if added_ids else target_folder_id
        )
        self._show_browser_if_alone()
        self.statusBar().showMessage(
            f"Imported {', '.join(brought)} from {source_path.name}."
            + (f" The file has changed: {gone} of the {len(nodes)} selected are no longer in it. Browse it again."
               if gone else "")
        )

    def _merge_imported_experiment_nodes(
        self,
        imported: Experiment,
        *,
        source_path: Path,
        target_folder_id: str,
        nodes: list,
    ) -> list[str]:
        resolved_nodes = [
            self._resolve_import_node(imported, node)
            for node in nodes
            if isinstance(node, dict)
        ]
        selected_folders = {
            node_id
            for node_type, node_id in resolved_nodes
            if node_type == "folder"
            and imported.get_folder(node_id) is not None
        }
        selected_items = {
            node_id
            for node_type, node_id in resolved_nodes
            if node_type == "dataset"
            and imported.get(node_id) is not None
        }
        if not selected_folders and not selected_items:
            return []

        def has_selected_ancestor(folder_id: str) -> bool:
            folder = imported.get_folder(folder_id)
            while folder is not None and folder.parent_id is not None:
                if folder.parent_id in selected_folders:
                    return True
                folder = imported.get_folder(folder.parent_id)
            return False

        top_folders = {
            folder_id
            for folder_id in selected_folders
            if not has_selected_ancestor(folder_id)
        }
        included_folders: set[str] = set()
        for folder_id in top_folders:
            included_folders.add(folder_id)
            included_folders.update(
                imported._descendant_folder_ids(folder_id)
            )
        selected_items = {
            item_id
            for item_id in selected_items
            if imported.get(item_id).parent_id not in included_folders
        }

        folder_map: dict[str, str] = {}
        if imported.root_folder_id in top_folders:
            folder_map[imported.root_folder_id] = str(target_folder_id)
        pending = [
            folder
            for folder in imported.folders()
            if folder.folder_id in included_folders
            and folder.folder_id != imported.root_folder_id
        ]
        while pending:
            progressed = False
            for folder in list(pending):
                parent_id = (
                    str(target_folder_id)
                    if folder.folder_id in top_folders
                    else folder_map.get(str(folder.parent_id))
                )
                if parent_id is None:
                    continue
                created = self.experiment.create_folder(
                    self._unique_import_folder_name(
                        folder.name,
                        parent_id=parent_id,
                    ),
                    parent_id=parent_id,
                )
                self.experiment.set_folder_note(created.folder_id, folder.note)
                folder_map[folder.folder_id] = created.folder_id
                pending.remove(folder)
                progressed = True
            if not progressed:
                raise ValueError(
                    "Imported experiment has an invalid folder tree."
                )

        added_ids: list[str] = []
        item_map: dict[str, str] = {}
        source_items = [
            item
            for item in imported.items()
            if item.item_id in selected_items
            or item.parent_id in included_folders
            or imported.root_folder_id in top_folders
            and item.parent_id == imported.root_folder_id
        ]
        for source_item in source_items:
            parent_id = folder_map.get(
                source_item.parent_id,
                str(target_folder_id),
            )
            if source_item.profile is not None:
                profile = source_item.profile.copy(deep=True)
                item = self.experiment.add_profile(
                    profile,
                    name=source_item.name,
                    kind=source_item.kind,
                    parent_id=parent_id,
                )
            else:
                assert source_item.full_stack is not None
                assert source_item.original_stack is not None
                # All chunks of 4D data, not the one shown.
                item = self.experiment.add_stack(
                    source_item.full_stack,
                    name=source_item.name,
                    kind=source_item.kind,
                    parent_id=parent_id,
                )
                original = source_item.original_stack.owned_copy()
                original.name = item.name
                item.original_stack = original
                item.chunk_index, item.all_chunks = source_item.chunk_index, source_item.all_chunks
            added_ids.append(item.item_id)
            item_map[source_item.item_id] = item.item_id

        backups = []
        for item_id in added_ids:
            item = self.experiment.get(item_id)
            for array in (
                [item.profile]
                if item.profile is not None
                else [stack.data_array for stack in (item.full_stack, item.original_stack)]
            ):
                array.attrs.update(with_new_ids(array.attrs, item_map))
            backup = item.metadata.get(BACKUP_METADATA_KEY)
            if item.kind == "backup" and isinstance(backup, dict):
                source_id = str(backup.get("source_item_id", ""))
                if source_id in added_ids:
                    backups.append((item, self.experiment.get(source_id)))
                    # Its name can be the one another backup gets below (scan
                    # and scan_0, copied to where a scan is, are scan_0 and
                    # scan_0_0): that one was given a number, and Restore did
                    # not find it.
                    item.name = item.item_id
        for item, source in backups:
            # Restore finds a backup by its source's name, which may be
            # another now.
            item.name = self.experiment._unique_name(
                f"{source.name}{BACKUP_SUFFIX}",
                parent_id=item.parent_id,
                exclude_id=item.item_id,
            )
            item.full_stack.name = item.original_stack.name = item.name
            self._take_backup_scales(imported, item_map, item.item_id, source.item_id)
        self.experiment.release_lone_backups(added_ids)
        if imported.root_folder_id in top_folders:  # all of it: with what was written
            note, target = imported.get_folder(imported.root_folder_id).note, self.experiment.get_folder(str(target_folder_id))
            if note.strip() and target is not None and note not in target.note:
                self.experiment.set_folder_note(target.folder_id, f"{target.note}\n\n{note}" if target.note.strip() else note)
            for notebook in imported.notebooks():
                own = self.experiment.add_notebook(
                    notebook.title, notebook.text, notebook.pictures, markdown=notebook.markdown
                )
                own.created_utc, own.modified_utc = notebook.created_utc, notebook.modified_utc
            for folder, notes in kept_scan_notes(imported).items():
                add_scan_notes(self.experiment, folder, notes)
            named = {}
            for graph in saved_graphs.graph_records(imported.metadata):
                taken = [one["name"] for one in saved_graphs.graph_records(self.experiment.metadata)]
                name, number = graph["name"], 0
                while saved_graphs.existing_name(name, taken) is not None:
                    name, number = f"{graph['name']}_{number}", number + 1
                named[saved_graphs.name_key(graph["name"])] = name
                saved_graphs.add_graph(self.experiment.metadata, {**with_new_ids(graph, item_map), "name": name})
            for figure in imported.figures():  # its panels are of the datasets that came along
                self._bring_figure(figure, imported, item_map, named)
        if added_ids or folder_map:
            self._mark_experiment_dirty("imported_experiment_nodes")
        return added_ids

    @staticmethod
    def _resolve_import_node(
        experiment: Experiment,
        node: dict,
    ) -> tuple[str, str]:
        node_type = str(node.get("type", ""))
        node_id = str(node.get("id", ""))
        if node_type == "folder" and experiment.get_folder(node_id) is not None:
            return node_type, node_id
        if node_type == "dataset" and experiment.get(node_id) is not None:
            return node_type, node_id
        if node_id.startswith(H5_ID_PREFIX):
            return node_type, ""  # no longer in the file: its name may be that of others now
        # Igor waves have new ids at each reading. By their names one by one:
        # a wave "I/I0" and a wave "I0" in a folder "I" have the same path.
        path, names = str(node.get("path", "")), node.get("names")
        if node_type == "folder":
            for folder in experiment.folders():
                own = experiment.folder_names(folder.folder_id)
                if own == names if names else "/".join(own) == path:
                    return node_type, folder.folder_id
        elif node_type == "dataset":
            for item in experiment.items():
                own = [*experiment.folder_names(item.parent_id), item.name]
                if own == names if names else "/".join(own) == path:
                    return node_type, item.item_id
        return node_type, ""

    def _unique_import_folder_name(
        self,
        proposed: str,
        *,
        parent_id: str,
    ) -> str:
        base = str(proposed).strip() or "Untitled"
        used = {
            folder.name.casefold()
            for folder in self.experiment.folders(parent_id)
        }
        if base.casefold() not in used:
            return base
        number = 0
        while f"{base}_{number}".casefold() in used:
            number += 1
        return f"{base}_{number}"

    # --------------------------------------------- Open, Revert and Save
    def open_experiment_file(
        self,
        path: str | Path,
        *,
        confirm_unsaved: bool = True,
        remember: bool = True,
        in_part: bool = True,
    ) -> bool:
        """``in_part``: of a damaged file, open what can be read (as a new
        experiment without a file, so that no Save replaces the damaged one)."""
        # Every return before the file is read says nothing about the file.
        self._last_open_refused = True
        if self._console_is_busy():
            return False
        if self._alignment_running or self._xmld_fit_thread is not None:
            QMessageBox.information(
                self,
                "Processing running",
                "Wait for drift correction or XMLD fitting to finish before opening a project.",
            )
            return False
        if (
            confirm_unsaved
            and not self._confirm_replace_experiment_with_unsaved_changes(
                self._experiment_replace_action_for_path(path)
            )
        ):
            return False
        # An online-only file downloads first (a window with Cancel).
        if not self._download_with_dialog([path], "Open experiment"):
            return False
        self._last_open_refused = False
        # A large experiment takes seconds: say that athina is at work.
        self.statusBar().showMessage(f"Opening {Path(path).name}…")
        QApplication.setOverrideCursor(wait_cursor())
        QApplication.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
        # Taken first: a version saved while this one is read is another one.
        version = file_version(path)
        unread: list[dict[str, str]] = []
        try:
            experiment = load_experiment_hdf5(path, unread=unread if in_part else None)
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            self.statusBar().clearMessage()  # it went on saying "Opening …"
            logger.exception("Open experiment failed")
            QMessageBox.critical(self, "Open experiment error", str(exc) or type(exc).__name__)
            return False
        QApplication.restoreOverrideCursor()
        self._close_data_windows()
        experiment.metadata.pop(example_experiment.METADATA_KEY, None)  # a file of the user's now
        self.experiment = experiment
        self._move_undo = None  # a move of the experiment before
        self._mark_space_windows_known()
        self._refresh_spaces_panel()
        self._manual_drift_states.clear()
        saved_reference = self.experiment.metadata.get(
            GLOBAL_DRIFT_REFERENCE_METADATA_KEY
        )
        self._global_drift_reference = (
            dict(saved_reference)
            if isinstance(saved_reference, dict)
            else None
        )
        saved_roi_view = self.experiment.metadata.get(
            SAVED_ROI_VIEW_METADATA_KEY
        )
        self._saved_roi_view = (
            dict(saved_roi_view)
            if isinstance(saved_roi_view, dict)
            else None
        )
        self.processing.set_roi_view_saved(
            self._saved_roi_view is not None
        )
        self._restore_alignment_settings(from_experiment=True)
        self._global_reference_visible = False
        source_path = whole_path(path)
        reverted = source_path == self.project_path
        self.project_path = None if unread else source_path
        if self.project_path is not None:
            self._note_experiment_version(self.project_path, version)
        self._rebind_script_session()
        if remember:
            self.settings.setValue(
                "experiment/last_directory",
                str(source_path.parent),
            )
        self.active_window_id = None
        self.processing.set_active_target(None, None)
        self._refresh_browser(select_id=self.experiment.current_folder_id)
        composite = self.rgb_composite_window
        if composite is not None:
            # Revert gives the same ids and names other values: draw again
            # (a closed one keeps its maps until it is opened again).
            composite.data_changed(composite.channel_ids())
        if not reverted:
            self._reopen_data_browser()  # its image windows come in front
        if Preferences.load(self.settings).restore_layout:
            self._restore_current_workspace_layout()
        self._show_browser_if_alone()  # Revert, to a file saved without windows
        # Restored windows keep the spaces saved with the experiment (they
        # are not "opened by the user").
        self._mark_space_windows_known()
        if self.spaces_panel.isVisible():
            if self._workplace_spaces_state()["mode"] == "space":
                self._adopt_visible_orphans()
            self._refresh_spaces_panel()
            if self._workplace_spaces_state()["mode"] != "all":
                self._apply_workplace_space_visibility()
        self._mark_experiment_clean()
        self._update_project_title()
        self._drop_recovery_copy()
        self.statusBar().showMessage(
            f"Opened experiment {source_path.name}"
        )
        if remember:
            self._remember_recent_experiment(source_path)
        if unread:
            self.experiment.metadata[UNREAD_DATASETS_KEY] = [
                {**entry, "file": str(source_path)} for entry in unread
            ]
            self._mark_experiment_dirty("opened_in_part")
            lines = [f"{entry['path']}: {entry['reason']}" for entry in unread[:12]]
            if len(unread) > 12:
                lines.append(f"… and {len(unread) - 12} more")
            QMessageBox.warning(
                self,
                "Open experiment",
                f"{source_path.name} is damaged. What can be read of it is open "
                "as a new experiment: save it under another name.\n\n"
                "Could not be read:\n" + "\n".join(lines),
            )
        return True

    def revert_experiment_changes(self) -> bool:
        if self.project_path is None:
            QMessageBox.information(
                self,
                "No saved experiment",
                "Save the experiment before using Revert Changes.",
            )
            return False
        answer = QMessageBox.question(
            self,
            "Revert changes",
            (
                f"Reload {self.project_path.name} from disk and discard "
                "unsaved changes?"
            ),
            (
                QMessageBox.StandardButton.Ok
                | QMessageBox.StandardButton.Cancel
            ),
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Ok:
            return False
        if not self._confirm_leaving_a_cell("reloading this experiment"):
            return False
        # Not in part: what is open holds more than a damaged file.
        return self.open_experiment_file(
            self.project_path,
            confirm_unsaved=False,
            in_part=False,
        )

    def save_experiment(self) -> bool:
        if self.project_path is None:
            return self.save_experiment_as_dialog()
        folder = self.project_path.parent
        if not is_folder(folder):
            # Renamed or moved meanwhile: it was made again for the file, and
            # the renamed one kept the experiment as it was before.
            QMessageBox.information(
                self,
                "Save experiment",
                f"The folder {folder} is no longer there, or cannot be reached: "
                f"choose where to save {self.project_path.name}.",
            )
            return self.save_experiment_as_dialog()
        return self.save_experiment_file(self.project_path)

    def save_experiment_as_dialog(self) -> bool:
        initial = (
            self.project_path
            if self.project_path is not None
            else Path(
                str(
                    self.settings.value(
                        "experiment/last_directory",
                        str(Path.home()),
                    )
                )
            )
            / ("example.h5" if self.experiment.metadata.get(example_experiment.METADATA_KEY) else "experiment.h5")
        )
        if not is_folder(initial.parent):
            # Where a renamed folder is seen under its new name.
            above = initial.parent.parent
            initial = (above if is_folder(above) else Path.home()) / initial.name
        if self.project_path is None:  # not the name of another experiment
            stem, number = initial.stem, 2
            while is_file(initial):
                initial = initial.with_name(f"{stem} {number}.h5")
                number += 1
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save athina experiment",
            str(initial),
            file_formats.save_experiment_dialog_filter(),
        )
        if not path:
            return False
        destination = Path(path)
        if destination.suffix.lower() not in {".h5", ".hdf5"}:
            # Another file than the dialog asked about.
            destination = destination.with_name(f"{destination.name}.h5")
            if os.path.exists(destination) and not ask_replace_file(self, destination):
                return False
        return self.save_experiment_file(destination)

    def save_experiment_file(self, path: str | Path) -> bool:
        if self._saving:
            return False
        self._commit_open_notebooks()
        self._commit_open_notes()
        self._settle_figures()
        self._store_current_workspace_layout()
        self.experiment.metadata[ALIGNMENT_EXPERIMENT_METADATA_KEY] = (
            self._alignment_settings_payload()
        )
        destination_path = whole_path(path)
        if (
            destination_path != self.project_path
            and is_source_file(destination_path, self._source_data_paths())
        ):
            QMessageBox.critical(
                self,
                "Source data is read-only",
                (
                    "The experiment cannot be saved over an imported source "
                    "data file. Choose a different .h5 filename."
                ),
            )
            return False
        if write_protected(destination_path):
            answer = self._ask_before_saving(
                f"{destination_path.name} is write-protected: nothing was saved. "
                "Take the protection off, or save the experiment under another name."
            )
            return answer == "Save As…" and self.save_experiment_as_dialog()
        seen = self._versions_seen.get(destination_path)
        if seen is not None and is_another_version(destination_path, seen):
            answer = self._ask_before_saving(
                f"{destination_path.name} has been saved by another athina since you "
                "opened it here. Saving now replaces that version.",
                "Replace",
            )
            if answer == "Save As…":
                return self.save_experiment_as_dialog()
            if answer != "Replace":
                return False
        generation, written = self._data_generation, self._data_fingerprint()
        try:
            destination = self._write_experiment_with_progress(destination_path)
        except Exception as exc:
            logger.exception("Save experiment failed")
            why = str(exc) or type(exc).__name__  # (no memory may have no text)
            if getattr(exc, "winerror", None) in (5, 32):  # access denied, in use
                why = (
                    f"{destination_path.name} could not be saved. Is it open in another program, such as silx? "
                    f"Close it there and save again, or save the experiment under another name.\n\n{why}"
                )
            QMessageBox.critical(self, "Save experiment error", why)
            return False
        self.project_path = whole_path(destination)
        self._note_experiment_version(self.project_path)
        self.script_session.project_path = self.project_path
        self.settings.setValue(
            "experiment/last_directory",
            str(self.project_path.parent),
        )
        self._update_project_title()
        self.statusBar().showMessage(
            f"Saved experiment to {self.project_path.name}"
        )
        self._remember_recent_experiment(self.project_path)
        # (Not every change is marked: a drift correction that ended meanwhile
        # was taken as saved, and lost.)
        datasets = self._digest_datasets()
        if self._data_generation == generation and self._data_fingerprint(datasets) == written:
            self._mark_experiment_clean(datasets)
            # Saved for real: the recovery copy is no longer needed.
            self._drop_recovery_copy()
        else:
            self.notify("Saved; changes made while saving are not saved yet.", 8000)
        return True

    def _prepare_script_save(self, destination: Path, named: bool) -> None:
        """Before session.save() writes (the console, a notebook, a macro): as
        File > Save Experiment, with an error where that asks. It replaced what another
        athina had saved, made a renamed folder again, and left out what was
        typed in open notebooks."""
        if not named and not is_folder(destination.parent):
            raise FileNotFoundError(
                f"The folder {destination.parent} is no longer there, or cannot be reached: "
                "nothing was saved. Name a file: session.save('…')."
            )
        seen = self._versions_seen.get(destination)
        if seen is not None and is_another_version(destination, seen):
            raise ValueError(
                f"{destination.name} has been saved by another athina since you opened it "
                "here: nothing was saved. Save under another name, session.save('…'), or "
                "with File > Save Experiment, which asks before it replaces that version."
            )
        self._commit_open_notebooks()
        self._commit_open_notes(ask=False)
        self._settle_figures()
        # The windows, what is drawn in them and what goes with a backup: the
        # file had those of the last File > Save Experiment, or none.
        self._store_current_workspace_layout()
        self.experiment.metadata[ALIGNMENT_EXPERIMENT_METADATA_KEY] = (
            self._alignment_settings_payload()
        )

    def _ask_before_saving(self, text: str, *others: str) -> str:
        """A question before a save that should not go to its file as it is:
        Save As… (the default), ``others`` or Cancel; the answer."""
        prompt = QMessageBox(self)
        prompt.setIcon(QMessageBox.Icon.Warning)
        prompt.setWindowTitle("Save experiment")
        prompt.setText(text)
        buttons = {"Save As…": prompt.addButton("Save As…", QMessageBox.ButtonRole.AcceptRole)}
        for other in others:
            buttons[other] = prompt.addButton(other, QMessageBox.ButtonRole.DestructiveRole)
        buttons["Cancel"] = prompt.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        prompt.setDefaultButton(buttons["Save As…"])
        prompt.setEscapeButton(buttons["Cancel"])
        try:
            prompt.exec()
            clicked = prompt.clickedButton()
            return next((name for name, button in buttons.items() if button is clicked), "Cancel")
        finally:
            prompt.deleteLater()

    def _note_experiment_version(self, path, version: FileVersion | None = None) -> None:
        """The version of an experiment file that was read or saved here (as
        it is now, unless given): saving over it needs no question."""
        version = version or file_version(path)
        if version is not None:
            self._versions_seen[whole_path(path)] = version

    def _project_version_note(self) -> dict | None:
        """The version last seen of the open experiment's file, for the note
        beside a recovery copy."""
        seen = self._versions_seen.get(self.project_path)
        return None if seen is None else asdict(seen)

    def _write_experiment_with_progress(self, path: Path) -> Path:
        """Write the experiment on a worker thread, with a progress window
        when it takes a while.

        User input waits until the file is written, and the writer gets a
        snapshot, so nothing that happens meanwhile changes the file.
        """
        snapshot = self.experiment.snapshot(copy_arrays=False)
        result: dict = {}
        progress = [0, 0]

        def report(done: int, total: int) -> None:
            progress[0], progress[1] = done, total

        def write() -> None:
            try:
                result["path"] = save_experiment_hdf5(snapshot, path, progress=report)
            except BaseException as exc:  # re-raised on the GUI thread
                result["error"] = exc

        thread = threading.Thread(target=write, name="pyathina-save")
        dialog = None
        self._saving = True
        QApplication.setOverrideCursor(wait_cursor())
        try:
            thread.start()
            started = time.monotonic()
            while thread.is_alive():
                thread.join(0.02)
                if not thread.is_alive():
                    break
                if dialog is None and time.monotonic() - started >= SAVE_PROGRESS_DELAY_S:
                    dialog = SaveProgressDialog(path.name, self)
                    dialog.show()
                if dialog is not None:
                    dialog.set_progress(*progress)
                QApplication.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
        finally:
            if thread.is_alive():  # (not when it could not be started)
                thread.join()
            self._saving = False
            QApplication.restoreOverrideCursor()
            if dialog is not None:
                dialog.finish()
        if "error" in result:
            raise result["error"]
        return result["path"]

    # ------------------------------- the title; closing what is replaced
    def _update_project_title(self) -> None:
        title = "athina Data Browser"
        if self.project_path is not None:
            title += f" - {self.project_path.name}"
        # "[*]" is where Qt shows unsaved changes (on macOS, a dot in the
        # window's close button).
        self.setWindowTitle(title + "[*]")
        if hasattr(self, "action_revert_experiment"):
            self.action_revert_experiment.setEnabled(
                self.project_path is not None
            )

    def _settle_data_editors(self) -> bool:
        """Ask each Edit data window with unapplied changes to apply or drop
        them; False when the user wants neither. The windows stay open: the
        question whether to save comes next, and can be cancelled."""
        return all(
            editor.settle_changes()
            for editor in list(self._data_editors.values())
            if not sip.isdeleted(editor)
        )

    def _close_data_editors(self) -> None:
        """Close every Edit data window; unapplied changes are dropped (the
        experiment is being replaced, or athina quits)."""
        for editor in list(self._data_editors.values()):
            if not sip.isdeleted(editor):
                editor.discard_changes()
                editor.close()

    def _close_data_windows(self) -> None:
        """Close the windows that show this experiment's data, before
        another experiment replaces it or athina quits: the kinds that
        TOOL_WINDOWS marks, in its order, and forget them."""
        self._close_data_editors()
        # The color dialog of a histogram's handle stands alone (pyqtgraph):
        # athina went on running with nothing else.
        for dialog in QApplication.topLevelWidgets():
            if (
                isinstance(dialog, QColorDialog)
                and dialog.isVisible()
                and dialog.parentWidget() is None
            ):
                dialog.reject()
        self._clear_all_linked_views()
        own_code = {
            "stack_display_windows": self._close_stack_display_windows,
            "interactive_xmcd_windows": self._close_interactive_xmcd_windows,
            "saved_profile_windows": self._close_saved_profile_windows,
            "metadata_windows": self._close_metadata_windows,
        }
        for kind in kinds_closing_with_experiment():
            if kind in own_code:
                own_code[kind]()
                continue
            windows = windows_of(getattr(self, kind))
            if kind == "xps_profile_window":
                # Also one drawn on an Interactive XMC(L)D preview, which no
                # image window took along.
                windows = self._iter_xps_profile_windows()
                self.xps_profile_windows.clear()
            for window in windows:
                closed = window.close()
                if closed and not window.testAttribute(Qt.WidgetAttribute.WA_DeleteOnClose):
                    # Forgotten below and not shown again: a console, the
                    # notebooks and the profile windows stayed, hidden, one
                    # set for every experiment, until athina quit.
                    window.deleteLater()
                if kind == "python_console_window":
                    window.shut_down()  # the threads of IPython
            if kind not in STAY_LISTED:
                forget_windows(self, kind)
        self.macro_file.forget()  # its functions know the console, which knows the experiment
        for dialog in self._scan_notes_dialogs.values():
            dialog.close()
            dialog.deleteLater()
        self._scan_notes_dialogs.clear()
        self._scan_notes_let_go.clear()
        # What the windows that stay made of the data.
        if self.angle_histogram_window is not None:
            self.angle_histogram_window.close_series()
        if self.sum_rules_window is not None:
            self.sum_rules_window.close_set_results()
        self._set_1d_operations_target(None)

    def _close_stack_display_windows(self) -> None:
        # Both kinds at once: closing a primary display moves an
        # additional one of its dataset into its place.
        for _item_id, window in list(self._all_stack_display_entries()):
            window.close()
        self.stack_display_windows.clear()
        self.additional_stack_display_windows.clear()
        self._active_stack_display_window = None

    def _close_interactive_xmcd_windows(self) -> None:
        for window in list(self.interactive_xmcd_windows):
            window.close()
        self.interactive_xmcd_windows.clear()
        self._interactive_xmcd_items.clear()
        self._interactive_xmcd_windows.clear()

    def _close_metadata_windows(self) -> None:
        windows = list(self.metadata_windows.values())
        windows.extend(self.folder_note_windows.values())
        self.metadata_windows.clear()
        self.folder_note_windows.clear()
        for window in windows:
            try:
                getattr(window, "close_without_asking", window.close)()
            except RuntimeError:
                # The native Qt dialog may already have been deleted after
                # QDialog.reject(), before its Python wrapper is collected.
                pass
