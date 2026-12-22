"""Whether the experiment differs from what was last saved: a digest of all it
holds (the arrays in blocks, on several threads), a light one without the data
for the mark in the title bar, and the question before New, Open and Quit.
MainWindow takes these methods from :class:`UnsavedChangesMixin`.
"""

from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np
from PyQt6.QtWidgets import QMessageBox

from pyathina.app_layout import CURRENT_WORKSPACE_LAYOUT_METADATA_KEY
from pyathina.app_spaces import SPACE_UTILITY_WINDOW_KEYS, WORKPLACE_SPACES_METADATA_KEY
from pyathina.project_io import _json_value

FINGERPRINT_BLOCK_BYTES = 32 * 1024 * 1024
FINGERPRINT_WORKERS = max(1, min(8, os.cpu_count() or 1))


def _block_digest(block: np.ndarray) -> bytes:
    return hashlib.sha256(block).digest()


class UnsavedChangesMixin:
    """Whether the experiment has unsaved changes."""

    def _mark_window_layout_dirty(self, window) -> None:
        key = self._space_key_for_window(window)
        if key is not None and key not in SPACE_UTILITY_WINDOW_KEYS:
            self._mark_experiment_layout_dirty("layout_window_event")

    @staticmethod
    def _fingerprint_array(
        parts: list,
        value,
        *,
        include_values: bool = True,
        pool: ThreadPoolExecutor | None = None,
    ) -> None:
        """Add one NumPy-compatible array to an experiment digest.

        Values are hashed in place, block by block; large blocks go to
        ``pool`` (hashlib releases the GIL), so nothing is copied and big
        experiments are checked on several cores.
        """
        array = np.asarray(value)
        parts.append(str(array.dtype).encode("utf-8"))
        parts.append(repr(tuple(array.shape)).encode("ascii"))
        if not include_values:
            return
        if array.dtype.hasobject:
            parts.append(
                json.dumps(
                    _json_value(array),
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            )
            return
        flat = np.ascontiguousarray(array).reshape(-1).view(np.uint8)
        for start in range(0, flat.size, FINGERPRINT_BLOCK_BYTES):
            block = flat[start : start + FINGERPRINT_BLOCK_BYTES]
            if pool is not None and block.size >= 1 << 20:
                parts.append(pool.submit(_block_digest, block))
            else:
                parts.append(_block_digest(block))

    def _experiment_fingerprint(self, *, include_arrays: bool = True) -> str:
        """Return a deterministic digest of all persistable experiment data."""
        if not include_arrays:
            return self._digest_experiment(include_arrays=False, pool=None)
        with ThreadPoolExecutor(
            FINGERPRINT_WORKERS, thread_name_prefix="pyathina-hash"
        ) as pool:
            return self._digest_experiment(include_arrays=True, pool=pool)

    def _digest_experiment(
        self,
        *,
        include_arrays: bool,
        pool: ThreadPoolExecutor | None,
        layout: bool = True,
    ) -> str:
        # Bytes, or futures of array block digests, in a fixed order.
        parts: list = []

        def add_json(value) -> None:
            parts.append(
                json.dumps(
                    _json_value(value),
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            )

        metadata = dict(self.experiment.metadata)
        if layout:
            state = self._current_workspace_layout_state()
            for profile in state["live_profiles"].values():
                # An open profile is measured anew when its image comes to
                # the front: the time of that is nothing to save.
                record = dict(profile["analysis_metadata"] or {})
                record.pop("created_utc", None)
                profile["analysis_metadata"] = record
            metadata[CURRENT_WORKSPACE_LAYOUT_METADATA_KEY] = state
        else:
            metadata.pop(CURRENT_WORKSPACE_LAYOUT_METADATA_KEY, None)
            # Of the spaces only their names: not which window is in which.
            spaces = metadata.pop(WORKPLACE_SPACES_METADATA_KEY, None) or {}
            add_json(spaces.get("spaces") or [{"name": "Main"}])
        add_json(metadata)
        add_json(self.experiment.current_folder_id)
        for folder in self.experiment.folders():
            add_json(
                (folder.folder_id, folder.name, folder.parent_id, folder.note)
            )
        open_notebooks = {
            notebook_id: window.editor_values()
            for notebook_id, window in self.notebook_windows.items()
        }
        for notebook in self.experiment.notebooks():
            title, text = open_notebooks.get(
                notebook.notebook_id,
                (notebook.title, notebook.text),
            )
            add_json(
                (
                    notebook.notebook_id,
                    title,
                    text,
                    notebook.created_utc,
                    notebook.modified_utc,
                )
            )
        for owner, _window, text in self._typed_notes():
            add_json(("typed note", owner.name, text))
        for item in self.experiment.items():
            add_json(
                (
                    item.item_id,
                    item.name,
                    item.parent_id,
                    item.kind,
                    item.added_utc,
                    item.metadata,
                )
            )
            for stack in (item.full_stack, item.original_stack):
                if stack is None:
                    add_json(None)
                    continue
                data_array = stack.data_array
                add_json(
                    (
                        stack.name,
                        stack.source_path,
                        data_array.name,
                        data_array.dims,
                        data_array.attrs,
                    )
                )
                self._fingerprint_array(
                    parts,
                    data_array.data,
                    include_values=include_arrays,
                    pool=pool,
                )
                for axis in data_array.dims:
                    coordinate = data_array.coords[axis]
                    add_json((axis, coordinate.attrs))
                    self._fingerprint_array(
                        parts,
                        coordinate.values,
                        include_values=include_arrays,
                    )
            if item.profile is not None:
                profile = item.profile
                add_json((profile.name, profile.dims, profile.attrs))
                self._fingerprint_array(
                    parts,
                    profile.values,
                    include_values=include_arrays,
                    pool=pool,
                )
                for axis in profile.dims:
                    coordinate = profile.coords[axis]
                    add_json((axis, coordinate.attrs))
                    self._fingerprint_array(
                        parts,
                        coordinate.values,
                        include_values=include_arrays,
                    )
        digest = hashlib.sha256()
        for part in parts:
            digest.update(part.result() if isinstance(part, Future) else part)
        return digest.hexdigest()

    def _experiment_light_fingerprint(self) -> str:
        """Return a layout/metadata digest that skips bulk array payloads."""
        return self._experiment_fingerprint(include_arrays=False)

    def _data_fingerprint(self) -> str:
        """As the light one, without the windows: of the datasets, their
        metadata, folders, notes and notebooks."""
        return self._digest_experiment(include_arrays=False, pool=None, layout=False)

    def _empty_experiment_fingerprint(self) -> str | None:
        """What a new experiment without datasets holds besides its windows
        (folders, notes, notebooks, spaces, settings); None for another."""
        if self.project_path is not None or self.experiment.items():
            return None
        return self._data_fingerprint()

    def _nothing_to_save(self) -> bool:
        """A new experiment nothing was done in: athina's panels opened (the
        Operations Panel does at the start) or moved are no reason to ask."""
        return (
            not self._experiment_data_dirty
            and self._new_experiment_fingerprint is not None
            and self._empty_experiment_fingerprint() == self._new_experiment_fingerprint
        )

    def _experiment_has_unsaved_changes(self) -> bool:
        """Return whether current persistable state differs from last save."""
        if self._nothing_to_save():
            return False
        if (
            self._experiment_dirty
            or self._experiment_data_dirty
            or self._experiment_layout_dirty
            or self._typed_notes()
        ):
            return True
        if (
            self._experiment_light_fingerprint()
            != self._saved_experiment_light_fingerprint
        ):
            return True
        return self._experiment_fingerprint() != self._saved_experiment_fingerprint

    def _mark_experiment_dirty(self, reason: str | None = None) -> None:
        """Mark persistable state dirty without immediately rehashing arrays."""
        self._experiment_dirty = True
        self._autosave_generation += 1
        reason_text = str(reason or "")
        if reason_text.startswith("layout"):
            self._experiment_layout_dirty = True
        else:
            self._experiment_data_dirty = True
            self._data_generation += 1
        self._schedule_modified_marker()

    def _mark_experiment_layout_dirty(
        self,
        reason: str | None = None,
    ) -> None:
        self._experiment_dirty = True
        self._autosave_generation += 1
        self._experiment_layout_dirty = True
        self._schedule_modified_marker()

    def _schedule_modified_marker(self) -> None:
        if not self._modified_timer.isActive():
            self._modified_timer.start()

    def _window_view_changed(self, *_args) -> None:
        """A layer, zoom, levels or colors of an image window, or the text
        of a notebook: once the title bar shows a change, the steps of a
        slider that follow cost nothing."""
        if not self.isWindowModified():
            self._schedule_modified_marker()

    def _update_modified_marker(self) -> None:
        """Show whether the experiment has unsaved changes (cheap: flags,
        else a comparison without the data values)."""
        saved = getattr(self, "_saved_experiment_light_fingerprint", None)
        modified = not self._nothing_to_save() and bool(
            self._experiment_dirty
            or self._experiment_data_dirty
            or self._experiment_layout_dirty
            or (saved is not None and self._experiment_light_fingerprint() != saved)
        )
        self.setWindowModified(modified)

    def _mark_experiment_clean(self) -> None:
        """Record the current persistable state as saved."""
        self._saved_experiment_fingerprint = self._experiment_fingerprint()
        self._saved_experiment_light_fingerprint = (
            self._experiment_light_fingerprint()
        )
        self._new_experiment_fingerprint = self._empty_experiment_fingerprint()
        self._experiment_dirty = False
        self._experiment_data_dirty = False
        self._experiment_layout_dirty = False
        self._modified_timer.stop()
        self.setWindowModified(False)

    def _confirm_replace_experiment_with_unsaved_changes(
        self,
        action: str,
    ) -> bool:
        """Return whether the current experiment can be replaced."""
        if not self._confirm_leaving_a_cell(action):
            return False
        # Unapplied Edit data changes first: applying them changes the
        # experiment that the next prompt offers to save.
        if not self._settle_data_editors():
            return False
        if not self._experiment_has_unsaved_changes():
            return True
        return self._confirm_unsaved_experiment_changes(action)

    def _confirm_leaving_a_cell(self, action: str) -> bool:
        """Whether to replace the experiment although a notebook cell works
        on it: the session goes to the next one, and so does the rest."""
        if not self.jupyter_kernel.busy:
            return True
        answer = QMessageBox.question(
            self,
            "Notebook cell still running",
            "A cell is still running in the Jupyter kernel. What it adds or "
            "changes from now on goes into the experiment that is open then, "
            f"not into this one. Go on with {action}?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        return answer == QMessageBox.StandardButton.Yes

    def _confirm_unsaved_experiment_changes(self, action: str) -> bool:
        """Prompt to save dirty experiment state before a destructive action."""
        project_name = (
            self.project_path.name
            if self.project_path is not None
            else "this new experiment"
        )
        prompt = QMessageBox(self)
        prompt.setIcon(QMessageBox.Icon.Warning)
        prompt.setWindowTitle("Unsaved experiment changes")
        prompt.setText(f"Save changes to {project_name} before {action}?")
        prompt.setInformativeText(
            "Unsaved datasets, processing, metadata, notes, notebooks, "
            "and Spaces changes will be lost if you discard them."
        )
        save_button = prompt.addButton(
            "Save",
            QMessageBox.ButtonRole.AcceptRole,
        )
        discard_button = prompt.addButton(
            "Discard",
            QMessageBox.ButtonRole.DestructiveRole,
        )
        cancel_button = prompt.addButton(
            "Cancel",
            QMessageBox.ButtonRole.RejectRole,
        )
        prompt.setDefaultButton(save_button)
        prompt.exec()
        clicked = prompt.clickedButton()
        if clicked is save_button:
            return self.save_experiment()
        return clicked is discard_button and clicked is not cancel_button

    def _confirm_close_with_unsaved_changes(self) -> bool:
        """Prompt to save dirty experiment state before application exit."""
        return self._confirm_unsaved_experiment_changes("closing")
