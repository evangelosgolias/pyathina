"""Whether the experiment differs from what was last saved: a digest of all it
holds (the arrays in blocks, on several threads), a light one without the data
for the mark in the title bar, and the question before New, Open and Quit.
MainWindow takes these methods from :class:`UnsavedChangesMixin`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from concurrent.futures import Future, ThreadPoolExecutor
from time import monotonic

import numpy as np
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QMessageBox

from pyathina.app_alignment import ALIGNMENT_EXPERIMENT_METADATA_KEY
from pyathina.app_backups import BACKUP_STATE_METADATA_KEY
from pyathina.app_layout import CURRENT_WORKSPACE_LAYOUT_METADATA_KEY
from pyathina.app_spaces import WORKPLACE_SPACES_METADATA_KEY
from pyathina.experiment import named_pictures
from pyathina.profileoverview import SavedProfilesOverviewWindow
from pyathina.profileviewer import SavedProfileWindow
from pyathina.project_io import _json_value
from pyathina.stack_display import StackDisplayWindow
from pyathina.ui_features import run_dialog

FINGERPRINT_BLOCK_BYTES = 32 * 1024 * 1024
FINGERPRINT_WORKERS = max(1, min(8, os.cpu_count() or 1))
# Of the window layout saved, what is no change: which image is in front (a
# click on another one is nothing to save), a list that nothing reads, and
# whether a notebook is seen under Write or Read.
LAYOUT_WITHOUT_CHANGES = ("active_item_id", "space_window_keys", "notebooks")
# After Open, until the windows put back are where they stay: twice so long.
WINDOWS_SETTLE_MS = 250


def _block_digest(block: np.ndarray) -> bytes:
    return hashlib.sha256(block).digest()


def _curve_digest(values: list):
    """The numbers of an open profile in short: written out as text, those of
    a plane profile of 600 layers took half a second at every look."""
    array = np.array(values)
    if array.dtype.kind not in "fiu":
        return values
    if array.dtype.kind == "f":
        array[np.isnan(array)] = np.nan  # one NaN is as good as another
    return f"{array.dtype} {array.shape} {hashlib.sha256(array).hexdigest()}"


def _seen_range(ends) -> list[float]:
    """The range of a graph's axis as far as one can see it, to a millionth of
    its length: put back, it differs in the last digits."""
    low, high = (float(end) for end in ends)
    length = float(f"{abs(high - low):.9g}")
    if not 0.0 < length < math.inf:
        return [low, high]
    digits = 6 - math.floor(math.log10(length))
    return [round(low, digits), round(high, digits)]


class UnsavedChangesMixin:
    """Whether the experiment has unsaved changes."""

    def _init_windows_settle(self) -> None:
        self._windows_put_back = False  # those of an experiment being opened
        self._windows_settle_begun, self._windows_settle_times = 0.0, 0
        self._saved_settling_fingerprint = ""
        self._windows_settle_timer = QTimer(self)
        self._windows_settle_timer.setSingleShot(True)
        self._windows_settle_timer.setInterval(WINDOWS_SETTLE_MS)
        self._windows_settle_timer.timeout.connect(self._windows_have_settled)

    def _mark_window_layout_dirty(self, window) -> None:
        """A window was shown, hidden, moved or resized, by the user, by athina
        or by the system: look whether the layout is another one, once it has
        come to rest (not again and again while it is dragged)."""
        # (An image or a saved graph that closed has left the lists already.)
        if not self.isWindowModified() and (
            isinstance(window, (StackDisplayWindow, SavedProfileWindow, SavedProfilesOverviewWindow))
            or self._space_key_for_window(window) is not None
        ):
            self._modified_timer.start()

    def _begin_windows_settle(self, times: int = 0) -> None:
        self._windows_settle_begun, self._windows_settle_times = monotonic(), times
        self._windows_settle_timer.start()

    def _windows_have_settled(self) -> None:
        """A moment after Open: the windows put back have moved onto the screen
        and got their frames, which is no change of the user's (the experiment
        just opened was marked as changed, and athina asked to save it).
        Anything else that differs by now is one."""
        late = monotonic() - self._windows_settle_begun - 1e-3 * self._windows_settle_timer.interval() > 0.1
        if late or not self._windows_settle_times:
            # (Late: athina was busy until now, with many windows say, and has
            # not heard yet what the system did with them.)
            self._begin_windows_settle(0 if late else 1)
            return
        datasets = self._digest_datasets()
        if (
            not (self._experiment_dirty or self._experiment_data_dirty or self._experiment_layout_dirty)
            and self._settling_fingerprint(datasets) == self._saved_settling_fingerprint
        ):
            self._saved_experiment_light_fingerprint = self._experiment_light_fingerprint(datasets)
            self._drop_recovery_copy()  # and no recovery copy of what nobody changed
        self._update_modified_marker(datasets)

    def _drop_recovery_copy(self) -> None:
        """No longer needed: the experiment is as it was just marked as saved
        (the state that autosave notes was worked out for that)."""
        self.autosave.discard((self._autosave_generation, self._saved_experiment_light_fingerprint))

    def _settling_fingerprint(self, datasets: bytes | None = None) -> str:
        """The light one, without the windows' places."""
        return self._digest_experiment(include_arrays=False, pool=None, places=False, datasets=datasets)

    def _layout_to_compare(self, places: bool) -> dict:
        """The windows as they would be saved, without what is no change;
        ``places`` False: also without where they are, how large, and what
        follows from that (the part in view, its contrast; an open profile,
        which is measured anew as its image comes to the front)."""
        state = self._current_workspace_layout_state()
        for key in LAYOUT_WITHOUT_CHANGES:
            state.pop(key, None)
        live_profiles = state["live_profiles"]
        if not places:
            live_profiles = state["live_profiles"] = {name: {} for name in live_profiles}
        for profile in live_profiles.values():
            # An open profile is measured anew when its image comes to
            # the front: the time of that is nothing to save.
            record = dict(profile.get("analysis_metadata") or {})
            record.pop("created_utc", None)
            profile["analysis_metadata"] = record
            for key, value in profile.items():
                if isinstance(value, list) and len(value) > 8:
                    profile[key] = _curve_digest(value)
        graphs = [window["graph"] for window in state["profile_windows"].values()]
        for graph in graphs:  # both follow from the rest
            graph.pop("plot", None)
            graph.pop("extent", None)
        for window in (
            *graphs, *state["windows"].values(), *state["more_windows"],
            *state["profile_windows"].values(), *live_profiles.values(),
            *state["profile_overviews"].values(),
            *state["figures"].values(),
            *state["individual_processing_panels"].values(),
        ):
            if not places:
                for key in ("geometry", "view_range"):
                    window.pop(key, None)
                window.get("display_state", {}).pop("levels", None)
            elif "view_range" in window:
                window["view_range"] = [_seen_range(ends) for ends in window["view_range"]]
        return state

    @staticmethod
    def _add_json(parts: list, value) -> None:
        parts.append(
            json.dumps(
                _json_value(value),
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        )

    def _fingerprint_array(self, parts: list, value, pool: ThreadPoolExecutor | None) -> None:
        """Add the values of one NumPy-compatible array to an experiment digest.

        Values are hashed in place, block by block; large blocks go to
        ``pool`` (hashlib releases the GIL), so nothing is copied and big
        experiments are checked on several cores.
        """
        array = np.asarray(value)
        if array.dtype.hasobject:
            self._add_json(parts, array)
            return
        flat = np.ascontiguousarray(array).reshape(-1).view(np.uint8)
        for start in range(0, flat.size, FINGERPRINT_BLOCK_BYTES):
            block = flat[start : start + FINGERPRINT_BLOCK_BYTES]
            if pool is not None and block.size >= 1 << 20:
                parts.append(pool.submit(_block_digest, block))
            else:
                parts.append(_block_digest(block))

    @staticmethod
    def _arrays_of(item) -> list:
        """Each array of a dataset, as a DataArray; None for a stack it has not."""
        arrays = [stack if stack is None else stack.data_array for stack in (item.full_stack, item.original_stack)]
        return arrays if item.profile is None else [*arrays, item.profile]

    def _digest_datasets(self) -> bytes:
        """The datasets without their values: names, metadata, sizes. It is the
        long part of the light digests with hundreds of datasets; what looks at
        several of them in a row works it out once and hands it on."""
        parts: list = []
        for item in self.experiment.items():
            self._add_json(
                parts,
                (
                    item.item_id,
                    item.name,
                    item.parent_id,
                    item.kind,
                    item.added_utc,
                    item.metadata,
                    item.all_chunks,
                ),
            )
            self._add_json(
                parts,
                [
                    stack if stack is None else (stack.name, stack.source_path)
                    for stack in (item.full_stack, item.original_stack)
                ],
            )
            for data_array in self._arrays_of(item):
                if data_array is None:
                    continue
                self._add_json(parts, (data_array.name, data_array.dims, data_array.attrs))
                parts.append(f"{data_array.dtype} {tuple(data_array.shape)}".encode())
                # (Also what is no axis, a temperature: a save writes it.)
                for name, coordinate in sorted(data_array.coords.items(), key=lambda one: str(one[0])):
                    self._add_json(parts, (name, coordinate.dims, coordinate.attrs))
                    parts.append(f"{coordinate.dtype} {tuple(coordinate.shape)}".encode())
        digest = hashlib.sha256()
        for part in parts:
            digest.update(part)
        return digest.digest()

    def _experiment_fingerprint(self, *, include_arrays: bool = True, datasets: bytes | None = None) -> str:
        """Return a deterministic digest of all persistable experiment data:
        with the arrays, or with the windows' layout in their place."""
        if not include_arrays:
            return self._digest_experiment(include_arrays=False, pool=None, datasets=datasets)
        with ThreadPoolExecutor(
            FINGERPRINT_WORKERS, thread_name_prefix="pyathina-hash"
        ) as pool:
            return self._digest_experiment(include_arrays=True, pool=pool, layout=False, datasets=datasets)

    def _digest_experiment(
        self,
        *,
        include_arrays: bool,
        pool: ThreadPoolExecutor | None,
        layout: bool = True,
        places: bool = True,
        datasets: bytes | None = None,
    ) -> str:
        """``datasets``: what :meth:`_digest_datasets` gave a moment ago."""
        # Bytes, or futures of array block digests, in a fixed order.
        parts: list = []

        def add_json(value) -> None:
            self._add_json(parts, value)

        metadata = dict(self.experiment.metadata)
        metadata.pop(BACKUP_STATE_METADATA_KEY, None)  # follows from the rest
        if layout:
            metadata[CURRENT_WORKSPACE_LAYOUT_METADATA_KEY] = self._layout_to_compare(places)
            # As every save writes them. An experiment of a script or an older
            # athina has none, or not all: a save given up, and each autosave,
            # put them in, and athina asked to save on quitting.
            metadata[ALIGNMENT_EXPERIMENT_METADATA_KEY] = self._alignment_settings_payload()
        else:
            metadata.pop(CURRENT_WORKSPACE_LAYOUT_METADATA_KEY, None)
            metadata.pop(ALIGNMENT_EXPERIMENT_METADATA_KEY, None)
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
                    window.markdown if (window := self.notebook_windows.get(notebook.notebook_id)) else notebook.markdown,
                )
            )
            pictures = named_pictures(notebook.pictures, text)
            if pictures:  # (what is kept under a name stays the same picture)
                add_json({name: len(data) for name, data in pictures.items()})
        for owner, _window, text in self._typed_notes():
            add_json(("typed note", owner.name, text))
        parts.append(self._digest_datasets() if datasets is None else datasets)
        if include_arrays:
            for item in self.experiment.items():
                for data_array in self._arrays_of(item):
                    if data_array is None:
                        continue
                    self._fingerprint_array(parts, data_array.data, pool)
                    for _name, coordinate in sorted(data_array.coords.items(), key=lambda one: str(one[0])):
                        self._fingerprint_array(parts, coordinate.values, None)
        digest = hashlib.sha256()
        for part in parts:
            digest.update(part.result() if isinstance(part, Future) else part)
        return digest.hexdigest()

    def _experiment_light_fingerprint(self, datasets: bytes | None = None) -> str:
        """Return a layout/metadata digest that skips bulk array payloads."""
        return self._experiment_fingerprint(include_arrays=False, datasets=datasets)

    def _data_fingerprint(self, datasets: bytes | None = None) -> str:
        """As the light one, without the windows: of the datasets, their
        metadata, folders, notes and notebooks."""
        return self._digest_experiment(include_arrays=False, pool=None, layout=False, datasets=datasets)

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
        datasets = self._digest_datasets()
        if self._windows_settle_timer.isActive():  # where the windows are is no change yet
            if self._settling_fingerprint(datasets) != self._saved_settling_fingerprint:
                return True
        elif (
            self._experiment_light_fingerprint(datasets)
            != self._saved_experiment_light_fingerprint
        ):
            return True
        return self._experiment_fingerprint(datasets=datasets) != self._saved_experiment_fingerprint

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

    def _update_modified_marker(self, datasets: bytes | None = None) -> None:
        """Show whether the experiment has unsaved changes (cheap: flags,
        else a comparison without the data values)."""
        if self._windows_settle_timer.isActive():
            return  # looked at when it ends
        saved = getattr(self, "_saved_experiment_light_fingerprint", None)
        modified = not self._nothing_to_save() and bool(
            self._experiment_dirty
            or self._experiment_data_dirty
            or self._experiment_layout_dirty
            or (saved is not None and self._experiment_light_fingerprint(datasets) != saved)
        )
        self.setWindowModified(modified)

    def _mark_experiment_clean(self, datasets: bytes | None = None) -> None:
        """Record the current persistable state as saved."""
        if datasets is None:
            datasets = self._digest_datasets()
        self._saved_experiment_fingerprint = self._experiment_fingerprint(datasets=datasets)
        self._saved_experiment_light_fingerprint = self._experiment_light_fingerprint(datasets)
        if self._windows_put_back or self._windows_settle_timer.isActive():  # (saved so soon after Open)
            self._windows_put_back = False
            self._saved_settling_fingerprint = self._settling_fingerprint(datasets)
            self._begin_windows_settle()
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
        self._settle_figures()
        if self.scan_window is not None and not self.scan_window.settle():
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
            "Unsaved datasets, processing, metadata, notes, notebooks, figures, "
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
        run_dialog(prompt)
        clicked = prompt.clickedButton()
        if clicked is save_button:
            return self.save_experiment()
        return clicked is discard_button and clicked is not cancel_button

    def _confirm_close_with_unsaved_changes(self) -> bool:
        """Prompt to save dirty experiment state before application exit."""
        return self._confirm_unsaved_experiment_changes("closing")
