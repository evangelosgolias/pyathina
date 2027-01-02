"""Datasets and folders as the Data Browser handles them: making, renaming,
moving (and Undo Move), duplicating and removing them, with the windows that
show them following; and File > Clean Up Experiment. MainWindow takes these
methods from :class:`DataBrowserMixin`.
"""

from __future__ import annotations

from PyQt6 import sip
from PyQt6.QtWidgets import QApplication, QInputDialog, QMessageBox

from pyathina.analysis import ANALYSIS_ANNOTATION_KEY, get_analysis_metadata
from pyathina.data_editor import DataEditorWindow
from pyathina.experiment import ExperimentItem, arrays_in_memory, arrays_nbytes
from pyathina.experiment_dialogs import CleanupExperimentDialog
from pyathina.ui_features import run_dialog


class DataBrowserMixin:
    """What the Data Browser does with datasets and folders."""

    def set_shortcut_current_data_folder(self) -> None:
        """Make the selected folder, or the selected item's folder, current."""
        folder_id = self.workspace.selected_parent_folder_id()
        if folder_id is None:
            self.statusBar().showMessage(
                "Select a folder or dataset in the Data Browser to set the "
                "current data folder.",
                4000,
            )
            return
        self.set_current_data_folder(folder_id)

    def create_data_folder(self, parent_id: str) -> None:
        parent = self.experiment.get_folder(parent_id)
        if parent is None:
            return
        name, accepted = QInputDialog.getText(
            self,
            "New data folder",
            f"Folder name in {self.experiment.folder_path(parent.folder_id)}:",
        )
        if not accepted:
            return
        name = name.strip()
        if not name:
            QMessageBox.warning(
                self,
                "Folder name required",
                "Enter a name for the new data folder.",
            )
            return
        try:
            folder = self.experiment.create_folder(
                name,
                parent_id=parent.folder_id,
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Folder name already used", str(exc))
            return
        self._mark_experiment_dirty("create_folder")
        self._refresh_browser(select_id=folder.folder_id)
        self.statusBar().showMessage(
            f"Created data folder {self.experiment.folder_path(folder.folder_id)}"
        )

    def rename_experiment_item(
        self,
        item_id: str,
        requested_name: str | None = None,
    ) -> None:
        item = self.experiment.get(item_id)
        if item is None:
            if requested_name is not None:  # typed in its row meanwhile
                self.statusBar().showMessage(
                    "Not renamed: the dataset is no longer in the experiment."
                )
            return
        previous_name = item.name
        if requested_name is None:
            name, accepted = QInputDialog.getText(
                self,
                "Rename dataset",
                "Dataset name:",
                text=item.name,
            )
            if not accepted:
                return
        else:
            name = str(requested_name)
        try:
            item = self.experiment.rename_item(item.item_id, name)
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot rename dataset", str(exc))
            self._refresh_browser(select_id=item.item_id)
            return
        self._mark_experiment_dirty("rename_item")
        if (
            item.item_id in self._transient_auto_delete_pending
            and self._is_transient_generated_name(previous_name)
            and not self._is_transient_generated_name(item.name)
        ):
            self._transient_auto_delete_pending.discard(item.item_id)
        self._show_new_name(item)
        backup = self.experiment.backup_for(item.item_id)
        if backup is not None:  # renamed along
            self._show_new_name(backup)
        self._refresh_browser(select_id=item.item_id)
        self.statusBar().showMessage(
            f"Renamed dataset to {item.name}. Source metadata is unchanged."
        )

    def _show_new_name(self, item: ExperimentItem) -> None:
        """A dataset renamed, or moved to a folder that holds its name: its
        windows, its open profiles, the mark of a saved profile and the panel
        say the new one."""
        analysis_metadata_value = get_analysis_metadata(item)
        if isinstance(analysis_metadata_value, dict):
            annotation = analysis_metadata_value.get(
                ANALYSIS_ANNOTATION_KEY
            )
            if isinstance(annotation, dict):
                annotation["label"] = item.name
                self._store_analysis_metadata(item, analysis_metadata_value)
                source = analysis_metadata_value.get("source", {})
                self._refresh_source_annotations(
                    str(source.get("item_id", ""))
                    if isinstance(source, dict)
                    else ""
                )
        for display in self._stack_displays_for_item(item.item_id):
            display.setWindowTitle(item.name)
        if self._linked_views:
            self._refresh_linked_badges()  # their tooltips name the partner
        for profile_viewer in self._saved_profile_viewers_for_item(
            item.item_id
        ):
            profile_viewer.set_profile_name(item.name)
            if profile_viewer is self._one_d_operations_target:
                self.one_d_operations.set_target_label(self._profile_target_label(profile_viewer))
        self._refresh_added_curves(item)  # under its name on other graphs
        # Tool windows work on the dataset by its id: only the name they
        # show was the old one.
        for window in [
            *self._tool_windows_for_item(item.item_id),
            *(w for w in self.fft_filter_windows if w.item_id == item.item_id),
        ]:
            if not sip.isdeleted(window) and hasattr(window, "set_dataset_name"):
                window.set_dataset_name(item.name)
        metadata_window = self.metadata_windows.get(item.item_id)
        if metadata_window is not None and not sip.isdeleted(metadata_window):
            metadata_window.update_item(item)
        self.processing.refresh_stxm_datasets()
        if self.active_window_id == item.item_id:
            # Greyed still while a drift correction runs.
            self._sync_processing_target()
        # Its open profiles say the name, and save it.
        self._replot_live_profiles({item.item_id})
        self._retarget_angle_histogram()  # it names the image it counts

    def rename_experiment_folder(
        self,
        folder_id: str,
        requested_name: str | None = None,
    ) -> None:
        folder = self.experiment.get_folder(folder_id)
        if folder is None and requested_name is not None:  # typed in its row
            self.statusBar().showMessage(
                "Not renamed: the folder is no longer in the experiment."
            )
        if (
            folder is None
            or folder.folder_id == self.experiment.root_folder_id
        ):
            return
        if requested_name is None:
            name, accepted = QInputDialog.getText(
                self,
                "Rename data folder",
                "Folder name:",
                text=folder.name,
            )
            if not accepted:
                return
        else:
            name = str(requested_name)
        try:
            folder = self.experiment.rename_folder(folder.folder_id, name)
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot rename folder", str(exc))
            self._refresh_browser(select_id=folder.folder_id)
            return
        self._mark_experiment_dirty("rename_folder")
        self._refresh_browser(select_id=folder.folder_id)
        self.statusBar().showMessage(
            f"Renamed data folder to "
            f"{self.experiment.folder_path(folder.folder_id)}"
        )

    def set_current_data_folder(self, folder_id: str) -> None:
        folder = self.experiment.get_folder(folder_id)
        if folder is None:
            return
        self.experiment.set_current_folder(folder.folder_id)
        self._refresh_browser(select_id=folder.folder_id)
        self.statusBar().showMessage(
            f"Current data folder: {self.experiment.folder_path(folder.folder_id)}"
        )

    def move_experiment_item(self, item_id: str, folder_id: str) -> None:
        item = self.experiment.get(item_id)
        folder = self.experiment.get_folder(folder_id)
        if item is None or folder is None:
            return
        previous_parent = item.parent_id
        previous_name = item.name
        try:
            item = self.experiment.move_item(
                item.item_id,
                folder.folder_id,
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot move dataset", str(exc))
            return
        if item.parent_id == previous_parent:
            return
        self._move_undo = {
            "type": "datasets",
            "items": [(item.item_id, previous_parent, previous_name, item.name)],
        }
        if item.name != previous_name:
            self._show_new_name(item)
        # As for several: when only the row moved, the sets of spectra kept
        # one dragged out of their folder, and Apply to all took it.
        self._refresh_browser(select_id=item.item_id)
        rename_text = (
            f" and renamed it to {item.name}"
            if item.name != previous_name
            else ""
        )
        self.statusBar().showMessage(
            f"Moved {previous_name} to "
            f"{self.experiment.folder_path(folder.folder_id)}{rename_text}"
        )

    def move_experiment_items(
        self,
        item_ids: list[str],
        folder_id: str,
    ) -> None:
        ordered_ids = list(dict.fromkeys(str(value) for value in item_ids))
        if len(ordered_ids) == 1:
            self.move_experiment_item(ordered_ids[0], folder_id)
            return
        folder = self.experiment.get_folder(folder_id)
        if folder is None:
            return
        moved: list[tuple[ExperimentItem, str]] = []
        previous_locations: list[tuple[str, str, str, str]] = []
        for item_id in ordered_ids:
            item = self.experiment.get(item_id)
            if item is None:
                continue
            previous_parent = item.parent_id
            previous_name = item.name
            try:
                item = self.experiment.move_item(
                    item.item_id,
                    folder.folder_id,
                )
            except ValueError as exc:
                QMessageBox.warning(self, "Cannot move dataset", str(exc))
                continue
            if item.parent_id == previous_parent:
                continue
            previous_locations.append(
                (item.item_id, previous_parent, previous_name, item.name)
            )
            if item.name != previous_name:
                self._show_new_name(item)
            moved.append((item, previous_name))
        if not moved:
            return
        self._move_undo = {
            "type": "datasets",
            "items": previous_locations,
        }
        self._refresh_browser(select_id=moved[-1][0].item_id)
        renamed = sum(
            item.name != previous_name for item, previous_name in moved
        )
        suffix = (
            f"; {renamed} renamed to keep names unique"
            if renamed
            else ""
        )
        self.statusBar().showMessage(
            f"Moved {len(moved)} dataset(s) to "
            f"{self.experiment.folder_path(folder.folder_id)}{suffix}"
        )

    def move_experiment_folder(
        self,
        folder_id: str,
        parent_id: str,
    ) -> None:
        folder = self.experiment.get_folder(folder_id)
        target = self.experiment.get_folder(parent_id)
        if folder is None or target is None:
            return
        previous_parent = folder.parent_id
        try:
            folder = self.experiment.move_folder(
                folder.folder_id,
                target.folder_id,
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot move folder", str(exc))
            return
        if folder.parent_id == previous_parent:
            return
        self._move_undo = {
            "type": "folder",
            "folder_id": folder.folder_id,
            "parent_id": previous_parent,
        }
        self._refresh_browser(select_id=folder.folder_id)
        self.statusBar().showMessage(
            f"Moved data folder to "
            f"{self.experiment.folder_path(folder.folder_id)}"
        )

    def undo_last_move(self) -> None:
        move = self._move_undo
        self._move_undo = None
        if not isinstance(move, dict):
            return
        if move.get("type") == "datasets":
            restored = 0
            # A dataset that may not move now (it got a backup since) stays,
            # and so does its undo, while the others go back.
            refused: list = []
            reasons: list[str] = []
            for entry in move.get("items", []):
                item_id, parent_id, name, moved_name = entry
                item = self.experiment.get(item_id)
                if (
                    item is not None
                    and self.experiment.get_folder(parent_id) is not None
                ):
                    # A number the move gave it goes; a new name stays.
                    shown_name = item.name
                    try:
                        self.experiment.move_item(
                            item_id,
                            parent_id,
                            name=name if shown_name == moved_name else None,
                        )
                    except ValueError as exc:
                        refused.append(entry)
                        reasons.append(f"{item.name} stays: {exc}")
                        continue
                    if item.name != shown_name:
                        self._show_new_name(item)
                    restored += 1
            if refused:
                self._move_undo = {"type": "datasets", "items": refused}
            self._refresh_browser(
                select_id=(
                    move.get("items", [[""]])[-1][0]
                    if move.get("items")
                    else None
                )
            )
            message = f"Restored {restored} dataset move(s)."
            if reasons:
                message += " " + " ".join(reasons)
            self.notify(message)
        elif move.get("type") == "folder":
            folder_id = str(move.get("folder_id", ""))
            parent_id = str(move.get("parent_id", ""))
            if (
                self.experiment.get_folder(folder_id) is None
                or self.experiment.get_folder(parent_id) is None
            ):
                self.notify("The folder move can no longer be undone.")
                return
            try:
                self.experiment.move_folder(folder_id, parent_id)
            except ValueError as exc:
                self._move_undo = move
                QMessageBox.warning(self, "Cannot undo move", str(exc))
                return
            self._refresh_browser(select_id=folder_id)
            self.notify("Restored the folder move.")

    def make_experiment_copy(self, item_id: str) -> None:
        self.make_experiment_copies([item_id])

    def make_experiment_copies(self, item_ids: list[str]) -> dict[str, ExperimentItem]:
        """Data Browser > Duplicate (⌘D) or Make a copy: an independent copy
        of each dataset, beside it; the copies are selected after. Backups
        are left out (a backup can only restore its source). The copies, by
        the id of what they are of."""
        found: dict[str, ExperimentItem] = {}
        refused: list[str] = []
        for item_id in item_ids:
            try:
                copied = self.experiment.make_copy(str(item_id))
            except (KeyError, ValueError) as exc:
                refused.append(str(exc))
                continue
            # A copy of a saved profile does not mark the image a second
            # time over the original's mark: its On image starts off.
            resolved = self._analysis_annotation(copied)
            if resolved is not None and resolved[1].get("shown", False):
                metadata, annotation = resolved
                annotation["shown"] = False
                self._store_analysis_metadata(copied, metadata)
            found[str(item_id)] = copied
        copies = list(found.values())
        if not copies:
            if refused:
                QMessageBox.warning(self, "Cannot make copy", refused[0])
            return found
        self._mark_experiment_dirty("make_copy")
        self._refresh_browser(select_id=copies[-1].item_id)
        self.workspace.select_datasets([copied.item_id for copied in copies])
        message = (
            f"Created independent copy {copies[0].name}."
            if len(copies) == 1
            else f"Created {len(copies)} independent copies."
        )
        if refused:
            message = message[:-1] + f"; {len(refused)} left out: {refused[0]}"
        self.statusBar().showMessage(message)
        return found

    # ------------------------------------------------- removing datasets
    def remove_experiment_item(self, item_id: str) -> None:
        self.remove_experiment_items([item_id])

    def remove_experiment_items(self, item_ids: list[str]) -> None:
        ordered_ids = list(dict.fromkeys(str(item_id) for item_id in item_ids))
        items = [
            item
            for item_id in ordered_ids
            if (item := self.experiment.get(item_id)) is not None
        ]
        if not items:
            return
        selected_ids = {item.item_id for item in items}
        if (
            self._alignment_running
            and self._alignment_target_id in selected_ids
        ):
            QMessageBox.information(
                self,
                "Alignment running",
                "Wait for drift correction to finish before removing the "
                "selected data.",
            )
            return
        # A backup can only restore its source, so it goes with it.
        backups: list[ExperimentItem] = []
        for item in items:
            backup = self.experiment.backup_for(item.item_id)
            if (
                backup is not None
                and backup.item_id not in selected_ids
                and all(other.item_id != backup.item_id for other in backups)
            ):
                backups.append(backup)
        if len(items) == 1:
            prompt = f"Remove '{items[0].name}' from this experiment?"
            if backups:
                prompt += f" Its backup '{backups[0].name}' is removed too."
        else:
            with_backups = (
                f", with {len(backups)} backup(s)" if backups else ""
            )
            prompt = (
                f"You are about to remove {len(items)} datasets from this "
                f"experiment{with_backups}. Do you want to proceed?"
            )
        answer = QMessageBox.question(
            self,
            "Remove selected datasets",
            prompt,
            QMessageBox.StandardButton.Yes
            | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self._remove_items_now(items + backups)

    def _remove_items_now(self, items: list[ExperimentItem]) -> None:
        """Remove datasets and close every window that shows them."""
        selected_ids = {item.item_id for item in items}
        affected_profile_sources = {
            str(source.get("item_id", ""))
            for item in items
            if isinstance((metadata := get_analysis_metadata(item)), dict)
            and isinstance((source := metadata.get("source")), dict)
            and source.get("item_id")
        }
        windows = [
            window
            for item in items
            for window in self._stack_displays_for_item(item.item_id)
        ]
        profile_viewers = [
            viewer
            for item in items
            for viewer in self._saved_profile_viewers_for_item(item.item_id)
        ]
        self._remove_added_curves(selected_ids)  # at once: each time makes a new legend
        for item in items:
            self._transient_auto_delete_pending.discard(item.item_id)
            self._close_tool_windows_for_item(item.item_id)
            self.experiment.remove(item.item_id)
        for window in windows:
            window.close()
        for viewer in profile_viewers:
            if viewer is not None:
                viewer.close()
        if self.active_window_id in selected_ids:
            self.active_window_id = None
            self.processing.set_active_target(None, None)
        else:
            self._sync_processing_target()
        for source_id in affected_profile_sources:
            self._refresh_saved_profiles_for_source(source_id)
        self._refresh_browser()
        self._free_memory_timer.start()
        self._mark_experiment_dirty("remove_items")
        self.statusBar().showMessage(
            f"Removed {len(items)} dataset(s) from the experiment."
        )

    def _tool_windows_for_item(self, item_id: str) -> list:
        """Edit data and analysis windows working on a dataset (they hold
        its data, so deleting it frees nothing while they are open)."""
        item_id = str(item_id)
        windows = []
        editor = self._data_editors.get(item_id)
        if editor is not None and not sip.isdeleted(editor):
            windows.append(editor)
        rotation = self.image_rotation_windows.get(item_id)
        if rotation is not None and not sip.isdeleted(rotation):
            windows.append(rotation)
        slices = self.slice_viewer_windows.get(item_id)
        if slices is not None and not sip.isdeleted(slices):
            windows.append(slices)
        for collection, attribute in (
            (self.fft_filter_windows, "item_id"),
            (self.particle_analysis_windows, "item_id"),
            (self.pca_background_windows, "item_id"),
            (self.spectral_pca_windows, "source_id"),
        ):
            windows.extend(
                window
                for window in collection
                if str(getattr(window, attribute, "")) == item_id
                and not sip.isdeleted(window)
            )
        return windows

    def _close_tool_windows_for_item(self, item_id: str) -> None:
        for window in self._tool_windows_for_item(item_id):
            if isinstance(window, DataEditorWindow):
                window.discard_changes()  # the dataset is being removed
            window.close()
        self._remove_added_curves({str(item_id)})

    def _remove_added_curves(self, item_ids: set[str]) -> None:
        """Curves of datasets being removed, added to other graphs, go."""
        for window in QApplication.topLevelWidgets():
            entries = getattr(window, "_dropped_profiles", None)
            if not entries:
                continue
            indices = [
                index for index, entry in enumerate(entries)
                if entry.get("item_id") in item_ids
            ]
            for index in reversed(indices):
                window.remove_dropped_profile(index, legend=False)
            if indices:
                window.refresh_added_curves()
                self._refresh_1d_operations_target(window)

    # ---------------------------------------- File > Clean Up Experiment
    def _dataset_displayed(self, item_id: str) -> bool:
        """In a window, or its backup is, which is deleted with it."""
        backup = self.experiment.backup_for(item_id)
        return bool(
            self._stack_displays_for_item(item_id)
            or self._saved_profile_viewers_for_item(item_id)
            or self._tool_windows_for_item(item_id)
            or any(window.isVisible() and item_id in window.errors_from() for window in self._graphs_of_curves())
            or any(
                item_id in self._figure_ids(panel)
                for window in self.figure_windows.values() for panel in window.page.panels()
            )
            or (backup is not None and self._dataset_displayed(backup.item_id))
        )

    def cleanup_experiment(self) -> None:
        """File > Clean Up Experiment…: list large datasets and delete the
        ticked ones; displayed ones are kept unless forced."""
        last = self.settings.value("cleanup/threshold_mb", 100.0)
        try:
            last = float(last)
        except (TypeError, ValueError):
            last = 100.0
        threshold, accepted = QInputDialog.getDouble(
            self,
            "Cleanup experiment",
            "List datasets using more than this much memory (MB):",
            last,
            0.0,
            1e9,
            1,
        )
        if not accepted:
            return
        self.settings.setValue("cleanup/threshold_mb", float(threshold))
        candidates = [
            {
                "item_id": item.item_id,
                "name": item.name,
                "path": self.experiment.item_path(item.item_id),
                "size_mb": self.experiment.item_nbytes(item.item_id) / 1e6,
                "shape": "×".join(
                    str(n)
                    for n in (
                        item.full_stack.data.shape  # 4D: every chunk, as the memory
                        if item.full_stack is not None
                        else item.profile.shape
                    )
                ),
                "displayed": self._dataset_displayed(item.item_id),
            }
            for item in self.experiment.items()
            if self.experiment.item_nbytes(item.item_id) / 1e6 > threshold
        ]
        if not candidates:
            QMessageBox.information(
                self,
                "Cleanup experiment",
                f"No datasets are larger than {threshold:g} MB.",
            )
            return
        candidates.sort(key=lambda entry: entry["size_mb"], reverse=True)
        listed = [self.experiment.get(entry["item_id"]) for entry in candidates]
        total_mb = arrays_nbytes(map(arrays_in_memory, listed)) / 1e6
        dialog = CleanupExperimentDialog(candidates, threshold, self, total_mb=total_mb)
        if not run_dialog(dialog):
            return
        self._delete_cleanup_selection(dialog.checked_ids(), dialog.force_delete_displayed())

    def _delete_cleanup_selection(self, item_ids: list[str], force: bool) -> None:
        items = [
            item for item_id in item_ids
            if (item := self.experiment.get(item_id)) is not None
        ]
        if not items:
            return
        displayed = [item for item in items if self._dataset_displayed(item.item_id)]

        def backups_of(going: list) -> list:
            """The backups of these datasets, which can restore nothing else
            and go with them."""
            ids = {item.item_id for item in going}
            backups = [self.experiment.backup_for(item.item_id) for item in going]
            return [b for b in backups if b is not None and b.item_id not in ids]

        backups = backups_of(items if force else [item for item in items if item not in displayed])
        with_backups = f", with {len(backups)} backup(s)" if backups else ""
        total_mb = self.experiment.nbytes_freed(items + backups) / 1e6
        details = (
            f"{len(displayed)} of them are displayed: their windows will be "
            "closed and they will be deleted."
            if force
            else f"{len(displayed)} of them are displayed and will be kept."
        ) if displayed else ""
        answer = QMessageBox.question(
            self,
            "Delete datasets",
            f"Are you sure you want to delete {len(items)} dataset(s){with_backups} "
            f"({total_mb:.1f} MB) from the experiment?\n\n{details}".rstrip()
            + "\n\nThe removal becomes permanent when you save the experiment.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        kept_displayed = []
        kept_busy = []
        to_delete = []
        for item in items:
            if self._alignment_running and item.item_id == self._alignment_target_id:
                kept_busy.append(item)  # drift correction is using it
            elif item in displayed and not force:
                kept_displayed.append(item)
            else:
                to_delete.append(item)
        backups = backups_of(to_delete)
        freed_mb = self.experiment.nbytes_freed(to_delete + backups) / 1e6
        if to_delete:
            self._remove_items_now(to_delete + backups)

        def names(kept: list) -> str:
            return ", ".join(self.experiment.list_names(kept)[:5]) + ("…" if len(kept) > 5 else "")

        with_backups = f" with {len(backups)} backup(s)" if backups else ""
        message = f"Cleanup: deleted {len(to_delete)} dataset(s){with_backups}, {freed_mb:.1f} MB."
        if kept_displayed:
            message += f" Kept {len(kept_displayed)} displayed: {names(kept_displayed)}."
        if kept_busy:
            message += f" Kept {names(kept_busy)}: drift correction is using it."
        self.notify(message, 8000)

    # ------------------------------------------------- removing a folder
    def remove_experiment_folder(self, folder_id: str) -> None:
        folder = self.experiment.get_folder(folder_id)
        if folder is None or folder.folder_id == self.experiment.root_folder_id:
            return
        item_ids = self.experiment.descendant_item_ids(folder.folder_id)
        if self._alignment_running and self._alignment_target_id in item_ids:
            QMessageBox.information(
                self,
                "Alignment running",
                "Wait for drift correction to finish before removing this folder.",
            )
            return
        if self.experiment.folder_has_contents(folder.folder_id):
            answer = QMessageBox.question(
                self,
                "Remove data folder",
                (
                    f"Remove '{folder.name}' and all of its contents from this "
                    "experiment?"
                ),
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        removed_folders, removed_items = self.experiment.remove_folder(
            folder.folder_id
        )
        self._remove_added_curves({item.item_id for item in removed_items})  # at once, as above
        affected_profile_sources = {
            str(source.get("item_id", ""))
            for item in removed_items
            if isinstance((metadata := get_analysis_metadata(item)), dict)
            and isinstance((source := metadata.get("source")), dict)
            and source.get("item_id")
        }
        for item in removed_items:
            self._transient_auto_delete_pending.discard(item.item_id)
            self._close_tool_windows_for_item(item.item_id)
            for window in self._stack_displays_for_item(item.item_id):
                window.close()
            for profile_viewer in self._saved_profile_viewers_for_item(
                item.item_id
            ):
                profile_viewer.close()
        removed_ids = {item.item_id for item in removed_items}
        if self.active_window_id in removed_ids:
            self.active_window_id = None
            self.processing.set_active_target(None, None)
        else:
            self._sync_processing_target()
        for source_id in affected_profile_sources:
            self._refresh_saved_profiles_for_source(source_id)
        self._refresh_browser(select_id=self.experiment.current_folder_id)
        self._free_memory_timer.start()
        self._mark_experiment_dirty("remove_folder")
        self.statusBar().showMessage(
            f"Removed {len(removed_folders)} folder(s) and {len(removed_items)} dataset(s)."
        )

    # -------------------------------------------------- Show source data
    def show_source_data(self, item_id: str) -> None:
        """Igor's Show source data: the Data Browser comes to the front
        (shown again if minimized) with the image's dataset selected, the
        folders on the way to it expanded and its row scrolled into view."""
        item = self.experiment.get(str(item_id))
        if item is None:
            self.statusBar().showMessage(
                "This image's dataset is no longer in the experiment."
            )
            return
        self.show_data_browser()
        if not self.workspace.show_dataset(item.item_id):
            self._refresh_browser()  # no row yet: build the tree again
            if not self.workspace.show_dataset(item.item_id):
                return
        self.statusBar().showMessage(
            f"Selected {self.experiment.item_path(item.item_id)} in the "
            "Data Browser."
        )

    # -------------------------------- Close and remove, and asking first
    def _confirm_removal(self, title: str, text: str, details: str) -> bool:
        box = QMessageBox(QMessageBox.Icon.Warning, title, text, parent=self)
        box.setInformativeText(details)
        remove = box.addButton("Remove", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(QMessageBox.StandardButton.Cancel)
        run_dialog(box)
        return box.clickedButton() is remove

    def close_and_remove_dataset(self, item_id: str) -> None:
        """Close the dataset's image windows and remove it, with its backup,
        from the experiment (Igor athina's Close and delete). Asks first."""
        item = self.experiment.get(item_id)
        if item is None:
            return
        if self._alignment_running and self._alignment_target_id == item.item_id:
            QMessageBox.information(
                self,
                "Alignment running",
                "Wait for drift correction to finish before removing this "
                "dataset.",
            )
            return
        backup = self.experiment.backup_for(item.item_id)
        if backup is None:
            details = "This cannot be undone."
        else:
            details = (
                f"Its backup '{backup.name}' ({self._backup_size_text(backup)}) "
                "is removed too: it can only restore this dataset. This "
                "cannot be undone."
            )
        if not self._confirm_removal(
            "Close and remove dataset",
            f"Remove '{item.name}' from this experiment and close its window?",
            details,
        ):
            return
        name = item.name
        self._remove_items_now([item] if backup is None else [item, backup])
        self.statusBar().showMessage(
            f"Removed {name}" + ("" if backup is None else " and its backup")
            + " from the experiment."
        )
