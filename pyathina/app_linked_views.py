"""Linked view: two image windows that keep the same zoom and show each other's
cursor and layer, until they are unlinked, one closes or their axes no longer
have the same units. MainWindow takes these methods from
:class:`LinkedViewsMixin`.
"""

from __future__ import annotations

from PyQt6.QtWidgets import QInputDialog, QMessageBox

from pyathina.formatting import same_unit, same_units
from pyathina.ui_features import defer_call


class LinkedViewsMixin:
    """Linked view: two image windows with one zoom and one cursor."""

    def _active_view_is_linked(self) -> bool:
        if self._active_stack_display_window is None:
            return False
        return (
            self._display_key_for_window(self._active_stack_display_window)
            in self._linked_views
        )

    def toggle_linked_view(self) -> None:
        source_window = self._active_stack_display_window
        source_id = self._display_key_for_window(source_window)
        source_item = (
            self.experiment.get(str(source_window.item_id))
            if source_window is not None
            else None
        )
        if source_window is None or source_item is None:
            QMessageBox.information(
                self,
                "No active image",
                "Activate a displayed image window first.",
            )
            return
        if source_id in self._linked_views:
            linked_id = self._linked_views[source_id]
            linked_window = self._stack_display_for_key(linked_id)
            linked_item = (
                self.experiment.get(str(linked_window.item_id))
                if linked_window is not None
                else self.experiment.get(linked_id)
            )
            self._unlink_view(source_id)
            self.processing.set_linked_view_active(False)
            self.statusBar().showMessage(
                "Unlinked view from "
                f"{linked_item.name if linked_item is not None else linked_id}."
            )
            return

        source_units = {
            "x": source_item.stack.axis_units("x"),
            "y": source_item.stack.axis_units("y"),
        }
        candidates = []
        for item_id, window in self._all_stack_display_entries():
            if item_id == source_id or item_id in self._linked_views:
                continue
            item = self.experiment.get(str(window.item_id))
            if item is None or item.stack is None:
                continue
            units = {
                "x": item.stack.axis_units("x"),
                "y": item.stack.axis_units("y"),
            }
            if same_units(units, source_units):
                candidates.append(
                    (
                        f"{window.own_title or item.name}  "
                        f"[{self.experiment.item_path(window.item_id)}]",
                        item_id,
                    )
                )
        if not candidates:
            QMessageBox.information(
                self,
                "No compatible window",
                "Display another unlinked image with matching X and Y axis "
                "units first.",
            )
            return
        labels = [label for label, _item_id in candidates]
        # Two windows of one image: one text for both linked the last.
        labels = [
            f"{label}  (window {labels[:index + 1].count(label)})" if labels.count(label) > 1 else label
            for index, label in enumerate(labels)
        ]
        selected, accepted = QInputDialog.getItem(
            self,
            "Linked view",
            f"Link {source_item.name} to:",
            labels,
            0,
            False,
        )
        if not accepted:
            return
        target_id = candidates[labels.index(selected)][1]
        self._link_views(source_id, target_id)

    def _link_views(self, first_id: str, second_id: str) -> None:
        self._unlink_view(first_id)
        self._unlink_view(second_id)
        for item_id in (first_id, second_id):
            window = self._stack_display_for_key(item_id)
            if window is not None:
                window.chk_tight_area.setChecked(False)
                window.chk_lock_aspect.setChecked(False)
        self._linked_views[first_id] = second_id
        self._linked_views[second_id] = first_id
        self.processing.set_linked_view_active(
            self._display_key_for_window(
                self._active_stack_display_window
            )
            in self._linked_views
        )
        self._refresh_linked_badges()
        self._on_linked_view_range_changed(first_id)
        first_window = self._stack_display_for_key(first_id)
        second_window = self._stack_display_for_key(second_id)
        first = (
            self.experiment.get(str(first_window.item_id))
            if first_window is not None
            else None
        )
        second = (
            self.experiment.get(str(second_window.item_id))
            if second_window is not None
            else None
        )
        self.statusBar().showMessage(
            "Linked views: "
            f"{first.name if first is not None else first_id} and "
            f"{second.name if second is not None else second_id}. "
            "Hold Shift while moving the mouse to compare positions."
        )

    def _unlink_view(self, item_id: str) -> None:
        source_id = str(item_id)
        linked_ids = {source_id}
        target_id = self._linked_views.get(source_id)
        if target_id is not None:
            linked_ids.add(str(target_id))
        changed = False
        while True:
            pass_changed = False
            for current_id, linked_id in list(self._linked_views.items()):
                current_id = str(current_id)
                linked_id = str(linked_id)
                if current_id in linked_ids or linked_id in linked_ids:
                    linked_ids.add(current_id)
                    linked_ids.add(linked_id)
                    self._linked_views.pop(current_id, None)
                    changed = True
                    pass_changed = True
            if not pass_changed:
                break
        if not changed:
            return
        for linked_id in linked_ids:
            window = self._stack_display_for_key(linked_id)
            if window is not None:
                window.viewer.hide_linked_view_marker()
        self.processing.set_linked_view_active(
            self._display_key_for_window(
                self._active_stack_display_window
            )
            in self._linked_views
        )
        self._refresh_linked_badges()

    def _unlink_other_units(self, key: str) -> None:
        """Only images with the same x and y units can be linked: when one
        gets others (Set scaling, SetScale), the link ends, or the other
        window went to places its image does not have."""
        pair = []
        for linked_key in (key, self._linked_views.get(key, "")):
            window = self._stack_display_for_key(linked_key)
            item = self.experiment.get(str(window.item_id)) if window is not None else None
            if item is None or item.stack is None:
                return
            pair.append(item)
        first, second = pair
        if all(same_unit(first.stack.axis_units(axis), second.stack.axis_units(axis)) for axis in ("x", "y")):
            return
        self._unlink_view(key)
        message = f"Unlinked the views of {first.name} and {second.name}: their axes are in different units now."
        # After the message of what changed the units.
        defer_call(self, lambda: self.notify(message, 8000), 0)

    def _remap_linked_view_key(self, old_key: str, new_key: str) -> None:
        old_id = str(old_key)
        new_id = str(new_key)
        if old_id == new_id or old_id not in self._linked_views:
            return
        target_id = self._linked_views.pop(old_id)
        self._linked_views[new_id] = target_id
        if self._linked_views.get(target_id) == old_id:
            self._linked_views[target_id] = new_id
        self.processing.set_linked_view_active(
            self._display_key_for_window(
                self._active_stack_display_window
            )
            in self._linked_views
        )
        self._refresh_linked_badges()

    def _clear_all_linked_views(self) -> None:
        for item_id in list(self._linked_views):
            self._unlink_view(item_id)
        self._linked_views.clear()
        self.processing.set_linked_view_active(False)

    def _refresh_linked_badges(self) -> None:
        """Each image window's badge says whether its view is linked:
        "Active/L" on the active window, "L" on the others."""
        for key, window in self._all_stack_display_entries():
            partner = self._stack_display_for_key(self._linked_views.get(str(key), ""))
            item = (
                self.experiment.get(str(partner.item_id))
                if partner is not None
                else None
            )
            window.set_linked_indicator(item.name if item is not None else None)

    def _on_linked_view_range_changed(self, source_id: str) -> None:
        if self._syncing_linked_view:
            return
        target_id = self._linked_views.get(str(source_id))
        source = self._stack_display_for_key(str(source_id))
        target = self._stack_display_for_key(str(target_id or ""))
        if source is None or target is None:
            return
        if getattr(source, "is_exporting_figure", False):
            return  # laid out at an export size for a moment
        x_range, y_range = source.viewer.plot.vb.viewRange()
        self._syncing_linked_view = True
        try:
            target.apply_roi_view(
                tuple(float(value) for value in x_range),
                tuple(float(value) for value in y_range),
            )
        finally:
            self._syncing_linked_view = False

    def _on_linked_cursor_moved(
        self,
        source_id: str,
        x: float,
        y: float,
    ) -> None:
        target_id = self._linked_views.get(str(source_id))
        target = self._stack_display_for_key(str(target_id or ""))
        if target is not None:
            target.viewer.set_linked_view_marker(float(x), float(y))

    def _sync_linked_frame(
        self,
        source_id: str,
        index: int,
    ) -> None:
        if self._syncing_linked_frame:
            return
        target_id = self._linked_views.get(str(source_id))
        target = self._stack_display_for_key(str(target_id or ""))
        if target is None:
            return
        target_index = max(0, min(int(index), target.stack.n_images - 1))
        if target.current_index == target_index:
            return
        self._syncing_linked_frame = True
        try:
            target.set_frame(target_index)
        finally:
            self._syncing_linked_frame = False

    def _on_linked_cursor_cleared(self, source_id: str) -> None:
        target_id = self._linked_views.get(str(source_id))
        for item_id in (str(source_id), str(target_id or "")):
            window = self._stack_display_for_key(item_id)
            if window is not None:
                window.viewer.hide_linked_view_marker()
