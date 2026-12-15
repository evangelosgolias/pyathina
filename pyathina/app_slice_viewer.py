"""The Slice Viewer's side of the Data Browser: View > Slice Viewer opens
:class:`pyathina.slice_viewer.SliceViewerWindow` on the image in front, and
its slices are saved as datasets of their own."""

from __future__ import annotations

import logging

from PyQt6.QtWidgets import QMessageBox

from pyathina.image_operations import circular_mean_record
from pyathina.slice_viewer import SliceViewerWindow, slice_record, slice_stack
from pyathina.window_placement import place_beside

logger = logging.getLogger("pyathina")


class SliceViewerMixin:
    """MainWindow's Slice Viewer windows, one for each dataset."""

    def _init_slice_viewers(self) -> None:
        self.slice_viewer_windows: dict[str, SliceViewerWindow] = {}

    def can_view_slices(self) -> bool:
        """Whether the image in front is a stack (more than one layer)."""
        context = self._active_context(show_message=False, complex_ok=True)
        if context is None:
            return False
        item = context[0]
        return (
            self.experiment.get(item.item_id) is not None
            and item.stack is not None
            and item.stack.n_images > 1
        )

    def open_slice_viewer(self) -> None:
        """View > Slice Viewer: the stack in front along its rows, columns
        and layers, beside each other."""
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, display = context
        if not self.can_view_slices():
            QMessageBox.information(
                self,
                "Slice viewer",
                f"{item.name} is no stack of the experiment with two layers or more.",
            )
            return
        window = self.slice_viewer_windows.get(item.item_id)
        if window is None:
            colormap = None
            try:
                colormap = display.viewer.hist.gradient.colorMap()
            except Exception:  # the views keep their own grey
                logger.debug("Slice viewer without the window's colours", exc_info=True)
            window = SliceViewerWindow(
                item.item_id,
                item.stack,
                name=item.name,
                layer=display.current_index,
                colormap=colormap,
                mean_sigma=getattr(display, "_contrast_mode", "") != "auto",
                source=lambda item_id=item.item_id: self._slice_viewer_source(item_id),
                parent=self,
            )
            window.save_requested.connect(self._save_slices)
            window.closed.connect(self._forget_slice_viewer)
            self.slice_viewer_windows[item.item_id] = window
            place_beside(window, display)
        window.refresh_source()
        window.show()
        window.raise_()
        window.activateWindow()

    def _slice_viewer_source(self, item_id: str):
        item = self.experiment.get(str(item_id))
        return None if item is None else (item.name, item.stack)

    def _forget_slice_viewer(self, window) -> None:
        for key, value in list(self.slice_viewer_windows.items()):
            if value is window:
                del self.slice_viewer_windows[key]

    def _refresh_slice_viewers(self, item_ids=None) -> None:
        """Datasets replaced or renamed: their viewers show them as they are."""
        for item_id, window in list(self.slice_viewer_windows.items()):
            if item_ids is None or item_id in item_ids:
                window.refresh_source()

    def _save_slices(self, item_id: str, cuts: list, width: int) -> None:
        item = self.experiment.get(str(item_id))
        if item is None or item.stack is None:
            self._say_dataset_gone("Slice viewer")
            return
        saved = []
        for axis, index in cuts:
            result = slice_stack(item.stack, axis, index, width)
            record = slice_record(item.stack, axis, index, width)
            self._record_image_operation(
                result,
                item,
                "slice",
                function_name="slice_stack",
                **record,
                **(circular_mean_record(item.stack) if record["slices_averaged"] > 1 else {}),
                source_shape=list(item.stack.data.shape),
                result_shape=list(result.data.shape),
            )
            saved.append(
                self._save_derived_image(result, name=f"{item.name}_{axis}{int(index)}", kind="slice")
            )
        self._mark_experiment_dirty("save_slice")
        self.statusBar().showMessage("Saved " + ", ".join(entry.name for entry in saved) + ".")
