"""Edit data: the table windows, following their dataset (or one chunk of it)
when it changes elsewhere, and writing what was typed. MainWindow takes these
methods from :class:`DataEditorMixin`.
"""

from __future__ import annotations

import numpy as np
from PyQt6 import sip
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QMessageBox

from pyathina import chunks as chunk_ops
from pyathina.data_editor import DataEditorWindow
from pyathina.experiment import ExperimentItem
from pyathina.image_operations import append_operation_name
from pyathina.models import ImageStack, holds_each
from pyathina.number_boxes import after_typing
from pyathina.window_placement import place_beside


class DataEditorMixin:
    """Edit data: the table of a dataset's values."""

    def _has_unapplied_edits(self, item: ExperimentItem) -> bool:
        """Whether Edit data holds values for it that are not applied, one
        still being typed among them."""
        editor = self._data_editors.get(item.item_id)
        if editor is None or sip.isdeleted(editor):
            return False
        editor.commit_pending_edit()
        return editor.has_changes()

    def _drop_transient_edits(self, item: ExperimentItem) -> bool:
        """Before a transient stack goes with its last window: True when
        Edit data holds no unapplied values for it, or the user lets them
        go; False keeps the stack."""
        if not self._has_unapplied_edits(item):
            return True
        answer = QMessageBox.question(
            self,
            "Delete transient stack",
            f"Edit data holds changes to '{item.name}' that are not "
            "applied. Delete the transient stack and drop them?",
            QMessageBox.StandardButton.Yes
            | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        return answer == QMessageBox.StandardButton.Yes

    def _refresh_data_editor(self, item: ExperimentItem) -> None:
        """Edit data of a dataset that changed elsewhere shows the new
        axes, and the new numbers while nothing typed in it waits to be
        applied (then Apply asks, as before, or Revert shows them)."""
        editor = self._data_editors.get(item.item_id)
        if editor is None:
            return
        try:
            stack = item.stack
            if stack is not None:
                chunk = getattr(editor, "chunk", None)
                if chunk is not None:
                    if not item.is_4d or chunk >= item.full_stack.n_chunks:
                        return
                    stack = item.full_stack.chunk(chunk)
                values = np.asarray(stack.data)
            elif item.profile is not None:
                values = np.asarray(item.profile.values)
            else:
                return
            if np.iscomplexobj(values):
                return
            axes = self._data_editor_axes(item, stack)
            # Of another size (binned, cropped) the axes come with the values:
            # what waits to be applied stands in the old rows and columns.
            resized = tuple(values.shape) != editor.shape
            if not resized:
                editor.show_axes(axes)
            if editor._edits or after_typing(
                editor.table, lambda: self._refresh_data_editor(item)
            ):
                return
            editor.show_values(values)
            if resized:
                editor.show_axes(axes)
            editor.signature_box[:] = [
                item.change_signature(), chunk_ops.chunk_layout(item.full_stack), axes
            ]
        except RuntimeError:  # closed meanwhile
            self._data_editors.pop(item.item_id, None)

    @staticmethod
    def _data_editor_axes(item: ExperimentItem, stack: ImageStack | None) -> dict[str, np.ndarray]:
        """The axis values in Edit data's headers: of ``stack`` (one chunk of
        a 4D dataset), or of the profile."""
        if stack is not None:
            return {
                axis: np.asarray(stack.data_array.coords[axis].values)
                for axis in ("z", "y", "x")
            }
        return {"x": np.asarray(item.profile[item.profile.dims[0]].values)}

    def show_data_editor(self, item_id: str) -> None:
        """Data Browser > Edit data...: a table of the dataset's values."""
        item = self.experiment.get(str(item_id))
        if item is None or (item.stack is None and item.profile is None):
            return
        if item.stack is not None and item.stack.is_empty:
            # A wave without points (made in the console): its table raised
            # at every repaint.
            QMessageBox.information(self, "Edit data", f"{item.name} has no points to edit.")
            return
        existing = self._data_editors.get(item.item_id)
        chunk = item.current_chunk if item.is_4d else None
        layout = chunk_ops.chunk_layout(item.full_stack)
        if existing is not None:
            try:
                # 4D data: a table of another chunk gives way to the chunk
                # shown; closing it asks about values typed there.
                same = existing.chunk == chunk and existing.signature_box[1] == layout
                if same or not existing.close():
                    existing.show()
                    existing.raise_()
                    existing.activateWindow()
                    return
            except RuntimeError:
                self._data_editors.pop(item.item_id, None)
        if item.stack is not None:
            values = np.asarray(item.stack.data)
            _item, display = self._target_for_id(item.item_id)
            start_layer = int(display.current_index) if display is not None else 0
        else:
            values = np.asarray(item.profile.values)
            start_layer = 0
        if np.iscomplexobj(values):
            QMessageBox.information(
                self,
                "Edit data",
                f"{item.name} holds complex values, which Edit data cannot show.",
            )
            return
        # What the values shown were taken from; Apply compares it.
        signature_box = [item.change_signature(), layout, self._data_editor_axes(item, item.stack)]
        # 4D data: the editor shows (and Apply writes) the current chunk.
        title = item.name if chunk is None else f"{item.name} (chunk {chunk})"
        editor = DataEditorWindow(
            title,
            values,
            self._data_editor_axes(item, item.stack),
            lambda edited, changed, key=item.item_id, box=signature_box, chunk=chunk: (
                self._apply_data_edits(key, edited, changed, box, chunk=chunk)
            ),
            start_layer=start_layer,
            parent=self,
        )
        editor.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        editor.signature_box, editor.chunk = signature_box, chunk
        # A bound method on "closed" (not a lambda on "destroyed", which
        # could run during teardown after self is gone).
        editor.closed.connect(self._forget_data_editor)
        editor.reverted.connect(self._show_present_data_in_editor)
        self._data_editors[item.item_id] = editor
        place_beside(editor, self)
        editor.show()

    def _forget_data_editor(self, editor) -> None:
        for item_id, value in list(self._data_editors.items()):
            if value is editor:
                self._data_editors.pop(item_id, None)

    def _show_present_data_in_editor(self, editor) -> None:
        """Revert: the dataset may have changed while something was typed."""
        for item_id, value in list(self._data_editors.items()):
            item = self.experiment.get(item_id) if value is editor else None
            if item is not None:
                self._refresh_data_editor(item)

    def _apply_data_edits(
        self,
        item_id: str,
        values: np.ndarray,
        changed: int,
        signature_box: list,
        *,
        chunk: int | None = None,
    ) -> bool:
        """Write the editor's values to the dataset (Apply).

        ``values`` is a new array made by the editor; it becomes the
        dataset's data without another copy."""
        item = self.experiment.get(item_id)
        if item is None:
            QMessageBox.warning(
                self, "Edit data", "This dataset is no longer in the experiment."
            )
            return False
        if self._alignment_running and self._alignment_target_id == item_id:
            QMessageBox.information(
                self, "Edit data", "Wait for drift correction to finish."
            )
            return False
        layout = chunk_ops.chunk_layout(item.full_stack)
        if layout != signature_box[1] or (chunk is None) != (layout is None):
            # The values would go over another chunk.
            QMessageBox.warning(
                self,
                "Edit data",
                f"The chunks of {item.name} changed since the editor opened: "
                "its values may belong to another chunk now. Close Edit data "
                "and open it again to edit the new data.",
            )
            return False
        stack = item.stack if chunk is None else item.full_stack.chunk(chunk)
        moved = [
            axis
            for axis, values_now in self._data_editor_axes(item, stack).items()
            if (then := signature_box[2].get(axis)) is not None
            and len(then) == len(values_now)  # else the shape changed: see below
            and not np.all((values_now == then) | ((values_now != values_now) & (then != then)))
        ]
        if moved:
            # Flip Stack: the old layers went under each other's energies.
            QMessageBox.warning(
                self,
                "Edit data",
                f"The {' and '.join(moved)} values of {item.name} changed since the editor "
                "opened: what was typed may belong to another place now. Close Edit data and "
                "open it again to edit the new data.",
            )
            return False
        if item.change_signature() != signature_box[0]:
            answer = QMessageBox.question(
                self,
                "Edit data",
                f"{item.name} was changed elsewhere since the editor opened. "
                "Overwrite it with the values in the editor?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return False
        target_stack = item.stack
        if chunk is not None:
            target_stack = item.full_stack.chunk(chunk)
        current_shape = (
            target_stack.data.shape if target_stack is not None else item.profile.shape
        )
        if tuple(values.shape) != tuple(current_shape):
            QMessageBox.warning(
                self,
                "Edit data",
                f"{item.name} is now "
                + "×".join(str(n) for n in current_shape)
                + ", the editor shows "
                + "×".join(str(n) for n in values.shape)
                + ". Close Edit data and open it again to edit the new data.",
            )
            return False
        whole = np.atleast_2d(np.asarray(item.full_stack.data if item.full_stack is not None else item.profile))
        if whole.dtype.kind in "iu" and values.dtype.kind == "f" and not holds_each(whole, values.dtype):
            answer = QMessageBox.question(
                self,
                "Edit data",
                f"{item.name} has whole numbers above 2^53 (9 × 10¹⁵). With what was typed the dataset "
                "becomes decimal numbers (float64), which cannot hold each of them: values you did not "
                "edit change by some counts too. Apply?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return False
        changed = int(changed)
        if target_stack is not None:
            result = ImageStack.from_xarray(
                target_stack.data_array.copy(deep=True, data=values),
                name=item.name,
                source_path=target_stack.source_path,
            )
            self._record_image_operation(
                result,
                item,
                "edit_data",
                function_name="edit_data",
                changed_values=changed,
                **({"chunks": [int(chunk)]} if target_stack.chunk_info is not None else {}),
            )
            if target_stack.chunk_info is not None:
                self.experiment.update_stack(
                    item.item_id,
                    item.full_stack.with_chunk(target_stack.chunk_info.index, result),
                    update_name=False,
                    whole=True,
                )
            else:
                self.experiment.update_stack(item.item_id, result, update_name=False)
        else:
            edited = item.profile.copy(deep=True, data=values)
            edited.attrs = append_operation_name(dict(edited.attrs), "edit_data")
            item.profile = edited
            self.experiment.touch(item.item_id)
        signature_box[0] = item.change_signature()
        self._refresh_views_of_item(item)
        self._refresh_browser(select_id=item.item_id)
        self._mark_experiment_dirty("edit_data")
        self.statusBar().showMessage(f"Edited {changed} value(s) in {item.name}.")
        return True
