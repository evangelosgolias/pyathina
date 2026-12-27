"""Backups: the copy ``<name>_undo`` of a dataset, made by hand or before most
operations that change a dataset in place; Restore from backup, which keeps
what was drawn since if the image still has the size and axes of then; and
Remove backup. MainWindow takes these methods from :class:`BackupsMixin`.
"""

from __future__ import annotations

import json
from functools import partial

import numpy as np
from PyQt6.QtWidgets import QMessageBox

from pyathina.analysis import moves_of, moves_undone
from pyathina.app_sum_rules import on_other_axes
from pyathina.experiment import (
    Experiment,
    ExperimentItem,
    format_size,
    joined_scales,
    moved_in_console,
    pixels_stayed,
    rescaled_since,
)
from pyathina.repeat_processing import history as operation_history
from pyathina.scripting import image_axes_change
from pyathina.stack_display import StackDisplayWindow

# In the metadata of a saved experiment, by backup id: _backup_window_state.
BACKUP_STATE_METADATA_KEY = "pyathina_backup_state"


def _axis_as_text(values) -> list | dict:
    """The values of an axis for the file; of an even one, its ends."""
    values = np.asarray(values, dtype=np.float64)
    first, last, size = float(values[0]), float(values[-1]), int(values.size)
    if np.array_equal(np.linspace(first, last, size), values):
        return {"from": first, "to": last, "points": size}
    return values.tolist()


def _axis_from_text(record) -> np.ndarray:
    if isinstance(record, dict):
        return np.linspace(float(record["from"]), float(record["to"]), int(record["points"]))
    return np.asarray(record, dtype=np.float64)


class BackupsMixin:
    """The backup of a dataset before processing, and Restore from backup."""

    def _create_backup(self, item_id: str) -> ExperimentItem:
        """The ``_undo`` backup of a dataset, with the drawing of each of its
        windows that draws apart (by display id): the backup's data keep
        only the image's own, and Restore gives both back when the pixels
        moved since."""
        backup = self.experiment.create_backup(item_id)
        self._backup_window_state[backup.item_id] = {
            "drawings": {
                self._display_key_for_window(window): window.drawing_records()
                for window in self._stack_displays_for_item(item_id)
                if window.own_drawing is not None
            },
            # What the saved profiles have followed before the backup.
            "scales_from": len(self.experiment.scales_followed.get(item_id, ())),
        }
        return backup

    def _scales_since_backup(self, backup: ExperimentItem, source: ExperimentItem) -> list[tuple] | None:
        """The changes of its axes that the saved profiles of ``source``
        followed since its backup; None when not known (a file of athina
        1.71.0 or older)."""
        start = self._backup_window_state.get(backup.item_id, {}).get("scales_from")
        return None if start is None else self.experiment.scales_followed.get(source.item_id, [])[start:]

    def _store_backup_state(self) -> None:
        """Save, autosave: what Restore gives back beside the backup's data."""
        states = {}
        for backup_id, state in self._backup_window_state.items():
            backup = self.experiment.get(backup_id)
            source = self.experiment.source_for_backup(backup_id) if backup is not None else None
            if source is None:
                continue
            scales = self._scales_since_backup(backup, source)
            states[backup_id] = {key: state[key] for key in ("drawings", "view") if key in state}
            if scales is not None:
                states[backup_id]["scales"] = [
                    [[_axis_as_text(values) for values in axes] for axes in change] for change in joined_scales(scales)
                ]
        if states:
            self.experiment.metadata[BACKUP_STATE_METADATA_KEY] = states
        else:
            self.experiment.metadata.pop(BACKUP_STATE_METADATA_KEY, None)

    def _take_backup_state(self) -> None:
        """Another experiment is open, or the saved one again (Revert): its
        backups have what was saved with them, none that of before."""
        self._backup_window_state.clear()
        states = self.experiment.metadata.get(BACKUP_STATE_METADATA_KEY)
        for backup_id, state in states.items() if isinstance(states, dict) else ():
            source = self.experiment.source_for_backup(backup_id) if self.experiment.get(backup_id) else None
            if source is None or not isinstance(state, dict):
                continue
            self._backup_window_state[backup_id] = {
                key: state[key] for key in ("drawings", "view") if key in state
            }
            self._take_backup_scales(self.experiment, {}, backup_id, source.item_id)

    def _take_backup_scales(self, saved: Experiment, new_ids: dict, backup_id: str, source_id: str) -> None:
        """What the saved profiles of an image have followed since its
        backup, as the file of ``saved`` has it (there under other ids:
        ``new_ids``, imported)."""
        states = saved.metadata.get(BACKUP_STATE_METADATA_KEY)
        for old_id, state in states.items() if isinstance(states, dict) else ():
            if new_ids.get(old_id, old_id) == backup_id and isinstance(state, dict) and "scales" in state:
                self.experiment.scales_followed[source_id] = [
                    tuple(tuple(map(_axis_from_text, axes)) for axes in change) for change in state["scales"]
                ]
                self._backup_window_state.setdefault(backup_id, {})["scales_from"] = 0

    def _keep_view_for_restore(self, item: ExperimentItem) -> None:
        """Remove chunks and Swap z ↔ t show the same image at another chunk
        and layer: Restore from backup shows the chunk and layers shown
        before the first of them since the backup."""
        backup = self.experiment.backup_for(item.item_id)
        if backup is None:
            return
        self._backup_window_state.setdefault(backup.item_id, {}).setdefault(
            "view",
            (
                item.current_chunk,
                {
                    self._display_key_for_window(window): window.current_index
                    for window in self._stack_displays_for_item(item.item_id)
                },
            ),
        )

    def backup_experiment_item(self, item_id: str) -> None:
        item = self.experiment.get(item_id)
        if item is None:
            return
        if self._alignment_running and item_id == self._alignment_target_id:
            QMessageBox.information(
                self,
                "Alignment running",
                "Wait for drift correction to finish before backing up this data.",
            )
            return
        try:
            backup = self._create_backup(item.item_id)
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot create backup", str(exc))
            return
        self._refresh_browser(select_id=backup.item_id)
        if self.active_window_id == item.item_id:
            _item, display = self._target_for_id(item.item_id)
            self.processing.set_active_target(
                item,
                display.current_index if display is not None else None,
                backup_available=True,
            )
        self.statusBar().showMessage(
            f"Backed up {item.name} as {backup.name}."
        )

    def restore_experiment_backup(self, item_id: str) -> None:
        selected = self.experiment.get(item_id)
        if selected is None:
            return
        if selected.kind == "backup":
            source = self.experiment.source_for_backup(selected.item_id)
            backup = selected
        else:
            source = selected
            backup = self.experiment.backup_for(selected.item_id)
        if source is None or backup is None:
            QMessageBox.warning(
                self,
                "No backup",
                "No matching exact-name _undo backup exists.",
            )
            return
        if self._alignment_running and source.item_id == self._alignment_target_id:
            QMessageBox.information(
                self,
                "Alignment running",
                "Wait for drift correction to finish before restoring this data.",
            )
            return
        # Set scaling since the backup, or SetScale in the console, and
        # nothing else that moved pixels: what is placed on the image goes
        # back to the old axes, as the console's Undo of SetScale does.
        before, shown = source.full_stack, source.stack
        rescaled_only = (
            # (a = b of another size in Python says nothing of its pixels.)
            before.data.shape[-2:] == backup.full_stack.data.shape[-2:]
            and pixels_stayed(before, backup.full_stack, rescaled=True)
        )
        scales = self._scales_since_backup(backup, source)
        try:
            source, backup = self.experiment.restore_from_backup(
                selected.item_id
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot restore backup", str(exc))
            return
        moves_undone(
            self.experiment, source.item_id, before.data_array.attrs, source.full_stack.data_array.attrs
        )
        # (An axis given the other way round is no Reverse here, whatever
        # became of the values.)
        axes = [self._stack_xy_values(stack) for stack in (before, source.full_stack)]
        # (A drift correction too: the same rows and columns, by the scales.)
        joined = joined_scales(scales or [])
        followed = len(joined) == 1 and all(
            np.array_equal(old, new)
            for one, other in zip(joined[0], reversed(axes)) for old, new in zip(one, other)
        )
        axes = axes if rescaled_only or followed else ()
        change = tuple(axes) if any(not np.array_equal(old, new) for old, new in zip(*axes)) else None
        if scales is not None:
            self._saved_geometry_back(source, scales)
        elif not rescaled_only and rescaled_since(before, source.full_stack):
            # Set scaling (or SetScale in the console) and a step that moved
            # the values (drift correction): the areas and lines of saved profiles are in the numbers of the
            # scale of now, and go back to the backup's, on the same pixels.
            moved = image_axes_change(before, source.full_stack)
            if moved is not None and moved[1] is not None:
                stack = source.full_stack
                self._rescale_saved_geometry(
                    source.item_id, *moved, {"x": stack.axis_units("x"), "y": stack.axis_units("y")},
                    stays=partial(on_other_axes, image=shown, restored=source.stack),
                )
        kept = self._backup_window_state.pop(backup.item_id, {})
        drawing_kept = getattr(self.experiment, "restored_drawing_kept", True)
        if not drawing_kept:
            # The image's own drawing is the backup's; a window that draws
            # apart kept what was drawn on the moved pixels.
            self._drawing_lost_its_place(
                source.item_id,
                None,
                # (After a drift correction the axes are the same ones. A
                # line of the console may have exchanged them unmarked.)
                other_axes=moves_of(before.data_array.attrs) != moves_of(source.full_stack.data_array.attrs)
                or moved_in_console(before, source.full_stack),
            )
        # Every window of the backup, which is gone: a second one stayed open.
        self._close_tool_windows_for_item(backup.item_id)
        backup_windows = self._stack_displays_for_item(backup.item_id)
        for backup_window in backup_windows:
            backup_window.close()
        if "view" in kept and source.is_4d:
            # The chunk and layers shown before Remove chunks or Swap z ↔ t
            # moved them to keep the image on screen.
            chunk, layers = kept["view"]
            if chunk < source.full_stack.n_chunks:
                source.chunk_index = chunk
            for window in self._stack_displays_for_item(source.item_id):
                layer = layers.get(self._display_key_for_window(window))
                if layer is not None and layer < source.stack.n_images:
                    window.current_index = layer
        if change is not None:
            old_xy, new_xy = change
            if scales is None:
                stack = source.full_stack
                self._rescale_saved_geometry(
                    source.item_id,
                    old_xy,
                    new_xy,
                    {"x": stack.axis_units("x"), "y": stack.axis_units("y")},
                    stays=partial(on_other_axes, image=shown, restored=source.stack),
                )
            self._windows_to_new_axes(source, old_xy, new_xy)
        else:
            self._show_stack_in_windows(source)
            if backup_windows:
                # As they closed, the profiles were measured with the new data
                # and the windows of the old: turned since, they had other
                # pixels, and a Z profile kept, and saved, the old values.
                self._on_datasets_changed([source.item_id])
        if not drawing_kept:
            # A window that drew apart at the backup gets its drawing of
            # then back, as the image does (on the backup's axes already).
            drawings = kept.get("drawings", {})
            for window in self._stack_displays_for_item(source.item_id):
                records = drawings.get(self._display_key_for_window(window))
                if records is not None and window.own_drawing is not None:
                    window.use_own_drawing(records)
        for display in self._stack_displays_for_item(source.item_id):
            display.set_frame(display.current_index)
            # Locked levels stay, as after the operation it undoes.
            display._update_visible_contrast()
            display.viewer.show_crosshair(False, reset_position=False)
            display.viewer.set_anchor_marker(None)
            display.viewer.set_linear_reference(None)
        _item, display = self._target_for_id(source.item_id)
        self._manual_drift_states.pop(source.item_id, None)
        self._refresh_browser(select_id=source.item_id)
        if self.active_window_id == source.item_id and display is not None:
            self.processing.set_active_target(
                source,
                display.current_index,
                backup_available=False,
            )
            # "Undo rotation" stayed on the button, which then turned again.
            self.processing.set_metadata_rotation_applied(False)
            self._sync_manual_drift_controls(source, display)
        else:
            self._sync_processing_target()
        self.processing.progress_align.setValue(0)
        self.processing.progress_align.setFormat("Restored")
        self._mark_experiment_dirty("restore_backup")
        self.statusBar().showMessage(
            f"Restored {source.name} from {backup.name} and deleted the backup."
        )

    def _ensure_processing_backup(
        self,
        item: ExperimentItem,
        display: StackDisplayWindow,
    ) -> bool:
        if item.item_id in self._interactive_xmcd_items:
            self.processing.set_active_target(
                item,
                display.current_index,
                interactive_preview=True,
            )
            return True
        backup = self.experiment.backup_for(item.item_id)
        if backup is None:
            try:
                self._create_backup(item.item_id)
            except ValueError as exc:
                QMessageBox.warning(
                    self,
                    "Cannot create processing backup",
                    str(exc),
                )
                return False
            self._refresh_browser(select_id=item.item_id)
        self.processing.set_active_target(
            item,
            display.current_index,
            backup_available=True,
        )
        return True

    def _backup_note(self, item: ExperimentItem) -> str:
        """The end of a message about processing ``item`` in place: an
        interactive window's preview has no backup."""
        return "; backup retained" if self.experiment.backup_for(item.item_id) else ""

    def _metadata_rotation_can_undo(self, item: ExperimentItem) -> bool:
        """Whether restoring the backup undoes Rotate by FoVRot and nothing
        else: the backup, from before the first change, has all the steps of
        the dataset but the rotation, its last one."""
        backup = self.experiment.backup_for(item.item_id)
        if item.stack is None or backup is None:
            return False
        steps = operation_history(item.stack)
        if not steps or steps[-1].get("operation") != "rotate_image_from_metadata":
            return False
        # As text: a NaN or an array in a record is not equal to its copy.
        return json.dumps(steps[:-1], default=str) == json.dumps(
            operation_history(backup.stack), default=str
        )

    @staticmethod
    def _backup_size_text(backup: ExperimentItem) -> str:
        # From shape and type: a backup read on demand stays on disk.
        stack = backup.full_stack
        return format_size(int(stack.data_array.nbytes)) if stack else "0 B"

    def _update_remove_backup_action(self, action, item_id: str) -> None:
        backup = self.experiment.backup_for(item_id)
        if backup is None:
            action.setText("Remove backup")
            action.setEnabled(False)
            return
        action.setText(
            f"Remove backup ({backup.name}, {self._backup_size_text(backup)})"
        )
        action.setEnabled(True)

    def remove_backup_of(self, item_id: str) -> None:
        """Remove a dataset's backup (its _undo copy); the dataset and its
        windows stay. Like Igor athina's Delete backup wave, it does not ask."""
        backup = self.experiment.backup_for(item_id)
        if backup is None:
            self.statusBar().showMessage("This dataset has no backup.")
            return
        size = self._backup_size_text(backup)
        name = backup.name
        self._remove_items_now([backup])
        self.statusBar().showMessage(f"Removed backup {name} ({size}).")

    def restore_original_stack(self) -> None:
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, _ = context
        self.restore_experiment_backup(item.item_id)
