"""The Overlay window's side of the Data Browser: Graph > Overlay opens
:class:`pyathina.overlay_window.OverlayWindow` on the two images selected, or
on the image in front, and Save Moved keeps the second one, moved, as a
dataset of its own."""

from __future__ import annotations

import numpy as np

from pyathina import complex_data, drift
from pyathina.image_operations import moved_by_nearest_pixels
from pyathina.overlay_window import OverlayWindow
from pyathina.preferences import Preferences
from pyathina.stack_display import StackDisplayWindow
from pyathina.window_placement import place_beside


class OverlayMixin:
    """MainWindow's Overlay windows, one for each pair of images."""

    def _init_overlays(self) -> None:
        self.overlay_windows: list[OverlayWindow] = []

    def _overlay_images(self) -> list:
        return [item for item in self.experiment.items() if item.is_image and item.stack is not None]

    def _overlay_item(self, item_id: str):
        item = self.experiment.get(str(item_id or ""))
        return item if item is not None and item.is_image and item.stack is not None else None

    def _overlay_ids(self) -> list[str]:
        """The first two images selected in the Data Browser; with fewer, the
        image in front, or the one selected."""
        selected = [item_id for item_id in self.workspace.selected_item_ids() if self._overlay_item(item_id)]
        if len(selected) >= 2:
            return selected[:2]
        active = [self.active_window_id] if self._overlay_item(self.active_window_id) else []
        if isinstance(self._front_window(), StackDisplayWindow):
            return active or selected
        return selected or active

    def show_overlay(self) -> None:
        """Two images on each other (Graph > Overlay). The same two again: the
        window they are in; others: a window of their own."""
        first, second = (*self._overlay_ids(), "", "")[:2]
        window = next((one for one in self.overlay_windows if one.item_ids() == (first, second)), None)
        if window is None:
            window = OverlayWindow(
                self,
                # Opening a file replaces self.experiment: look it up each time.
                image_items=self._overlay_images,
                item_for=self._overlay_item,
                list_names=lambda items: self.experiment.list_names(items),
                layer_for=self._rgb_composite_layer,
                levels_for=self._overlay_levels,
                run=lambda work, title: self._layers_with_progress(
                    self._overlay_item(window.item_ids()[1]).stack, lambda _stack, progress: work(progress), title,
                    "Nothing was moved.",
                ),
                save_moved=self._save_overlay_moved,
            )
            window.closed.connect(self._forget_overlay)
            window.set_images(first, second)
            self.overlay_windows.append(window)
            _item, display = self._target_for_id(first)
            place_beside(window, display if display is not None else self)
        window.show()
        window.raise_()
        window.activateWindow()

    def _forget_overlay(self, window) -> None:
        self.overlay_windows = [one for one in self.overlay_windows if one is not window]

    def _refresh_overlays(self, item_ids=None) -> None:
        """Datasets came, went or have other names; or (``item_ids``) these
        have other values."""
        for window in list(self.overlay_windows):
            if item_ids is None:
                window.experiment_changed()
            else:
                window.data_changed(item_ids)

    def _overlay_levels(self, item, layer: int) -> tuple[tuple[float, float] | None, bool]:
        """The contrast of the dataset's window while it shows this layer, or
        None; and whether an automatic contrast is µ ± 3σ."""
        _item, window = self._target_for_id(item.item_id)
        try:
            if isinstance(window, StackDisplayWindow) and not complex_data.is_complex(item.stack):
                locked = window.chk_lock_levels.isChecked()
                levels = window.viewer.hist.getLevels()
                if levels is not None and (locked or int(window.current_index) == layer):
                    return (float(levels[0]), float(levels[1])), True
                return None, window._contrast_mode != "auto"
        except RuntimeError:  # closed meanwhile
            pass
        return None, str(self._image_display_defaults().get("contrast_mode", "")) != "auto"

    def _save_overlay_moved(self, item_id: str, shift_yx: tuple[float, float]) -> str:
        """The dataset with every layer moved by (dy, dx) pixels, as a new one
        beside it; the step is the one that Shift records in the console."""
        item = self._overlay_item(item_id)
        stack = item.full_stack
        shifts = np.tile(np.asarray(shift_yx, dtype=np.float64), (stack.n_images, 1))
        whole = bool(np.all(shifts == np.round(shifts)))
        # (Whole pixels are copied; a mean of two angles, or of two numbers of things, can be wrong.)
        order = 0 if whole or moved_by_nearest_pixels(stack) else Preferences.load(self.settings).interpolation_order
        moved = self._layers_with_progress(
            stack,
            lambda source, progress: drift.shifted(source, shifts, interpolation_order=order, progress=progress),
            "Save Moved",
            "Nothing was saved.",
        )
        self._record_image_operation(
            moved, item, "shift_layers", function_name="apply_shift", shifts_yx=shifts.tolist(),
            interpolation_order=order, boundary_mode="nearest",
        )
        saved = self._save_derived_image(moved, name=f"{item.name}_moved", kind="moved", parent_id=item.parent_id)
        self._mark_experiment_dirty("save_moved")
        self.statusBar().showMessage(f"Saved {saved.name}.")
        return saved.name
