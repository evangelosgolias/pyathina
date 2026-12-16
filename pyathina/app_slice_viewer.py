"""The Slice Viewer's side of the Data Browser: View > Slice Viewer opens
:class:`pyathina.slice_viewer.SliceViewerWindow` on the stack selected in the
Data Browser, or on the image in front, and its slices are saved as datasets
of their own."""

from __future__ import annotations

import logging

import pyqtgraph as pg
from PyQt6.QtWidgets import QMessageBox

from pyathina.colormaps import twilight_shifted
from pyathina.image_operations import circular_mean_record
from pyathina.slice_viewer import SliceViewerWindow, slice_record, slice_stack
from pyathina.stack_display import StackDisplayWindow
from pyathina.window_placement import place_beside

logger = logging.getLogger("pyathina")


class SliceViewerMixin:
    """MainWindow's Slice Viewer windows, one for each dataset."""

    def _init_slice_viewers(self) -> None:
        self.slice_viewer_windows: dict[str, SliceViewerWindow] = {}

    def _slice_viewer_items(self) -> list:
        """The stacks the Slice Viewer opens: those selected in the Data
        Browser (the user's preferred way, 2026-12-16), or, when its image
        window is in front or nothing is selected, the active image."""

        stacks = self.workspace.stacks_among
        active = [self.active_window_id] if self.active_window_id else []
        if isinstance(self._front_window(), StackDisplayWindow) and stacks(active):
            return stacks(active)
        return stacks(self.workspace.selected_item_ids() or active)

    def can_view_slices(self) -> bool:
        """Whether a stack (more than one layer) is selected, or in front."""
        return bool(self._slice_viewer_items())

    def open_slice_viewer(self, item_ids=None) -> None:
        """The stacks selected in the Data Browser (View > Slice Viewer, or
        ``item_ids`` of its right-click menu), each along its rows, columns
        and layers. No image window need be open."""
        if isinstance(item_ids, (list, tuple)):
            items = [item for item in map(self.experiment.get, item_ids) if item is not None and item.stack is not None]
        else:  # a menu or command
            items = self._slice_viewer_items()
        if not items:
            QMessageBox.information(
                self,
                "Slice viewer",
                "Select a stack of two layers or more in the Data Browser.",
            )
            return
        for item in items:
            self._show_slice_viewer(item)

    def _show_slice_viewer(self, item) -> None:
        window = self.slice_viewer_windows.get(item.item_id)
        if window is None:
            _item, display = self._target_for_id(item.item_id)
            layer, colormap, contrast = self._slice_viewer_look(item, display)
            window = SliceViewerWindow(
                item.item_id,
                item.stack,
                name=item.name,
                layer=layer,
                colormap=colormap,
                mean_sigma=contrast != "auto",
                source=lambda item_id=item.item_id: self._slice_viewer_source(item_id),
                parent=self,
            )
            window.save_requested.connect(self._save_slices)
            window.closed.connect(self._forget_slice_viewer)
            self.slice_viewer_windows[item.item_id] = window
            place_beside(window, display if display is not None else self)
        window.refresh_source()
        window.show()
        window.raise_()
        window.activateWindow()

    def _slice_viewer_look(self, item, display) -> tuple:
        """(layer, colour map, contrast) a viewer starts with: those of the
        dataset's image window, or without one the middle layer and what new
        image windows start with."""
        try:
            if display is not None:
                return (
                    int(display.current_index),
                    display.viewer.hist.gradient.colorMap(),
                    getattr(display, "_contrast_mode", ""),
                )
        except RuntimeError:  # closed meanwhile
            pass
        defaults = self._image_display_defaults()
        name, colormap = str(defaults.get("colormap") or ""), None
        if name == "twilight_shifted":
            colormap = twilight_shifted()
        elif name:
            try:
                gradient = pg.GradientEditorItem()
                gradient.loadPreset(name)
                colormap = gradient.colorMap()
            except KeyError:  # the views keep their own grey
                logger.warning("Unknown default colormap: %s", name)
        return item.stack.n_images // 2, colormap, str(defaults.get("contrast_mode", ""))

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
