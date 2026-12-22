"""What one image window shows, given to others: Save view and Apply view (the
visible area), Grab default and Apply settings (levels, colormap, 1:1, Tight),
and the display settings new windows open with. MainWindow takes these methods
from :class:`ImageViewsMixin`.
"""

from __future__ import annotations

import json

from PyQt6.QtWidgets import QMessageBox

from pyathina.experiment import SAVED_ROI_VIEW_METADATA_KEY
from pyathina.formatting import same_units
from pyathina.stack_display import StackDisplayWindow

IMAGE_DISPLAY_DEFAULTS_SETTINGS_KEY = "display/image_window_defaults"
# What Grab default keeps for Apply settings: an image window's display
# range with its Lock tick, colormap, 1:1 and Tight. New windows do not take
# it; they open with the defaults above (the Preferences).
GRABBED_DISPLAY_SETTINGS_KEY = "display/grabbed_image_settings"


class ImageViewsMixin:
    """Saved views and display settings carried from image to image."""

    def save_active_roi_view(self) -> None:
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, display = context
        visible_x, visible_y = display.viewer.plot.vb.viewRange()
        x_range = tuple(sorted(float(value) for value in visible_x))
        y_range = tuple(sorted(float(value) for value in visible_y))
        if x_range[0] == x_range[1] or y_range[0] == y_range[1]:
            QMessageBox.warning(
                self,
                "Invalid view",
                "The saved view must have non-zero width and height.",
            )
            return
        self._saved_roi_view = {
            "x_range": x_range,
            "y_range": y_range,
            "axis_units": {
                "x": item.stack.axis_units("x"),
                "y": item.stack.axis_units("y"),
            },
            "source_item_id": item.item_id,
            "source_name": item.name,
        }
        self.experiment.metadata[
            SAVED_ROI_VIEW_METADATA_KEY
        ] = dict(self._saved_roi_view)
        self._schedule_modified_marker()
        self.processing.set_roi_view_saved(True)
        self.statusBar().showMessage(
            f"Saved view from {item.name}: "
            f"x={x_range}, y={y_range}."
        )

    def _json_setting(self, key: str) -> dict:
        """A dictionary kept as JSON in the settings ({} when missing or
        unreadable)."""
        value = self.settings.value(key, "")
        if isinstance(value, dict):
            return dict(value)
        if not isinstance(value, str) or not value:
            return {}
        try:
            decoded = json.loads(value)
        except (TypeError, ValueError):
            return {}
        return dict(decoded) if isinstance(decoded, dict) else {}

    def _image_display_defaults(self) -> dict:
        """Load the persisted image-window display preferences."""
        return self._json_setting(IMAGE_DISPLAY_DEFAULTS_SETTINGS_KEY)

    def _grabbed_display_settings(self) -> dict:
        """What Grab default kept for Apply settings ({} before any grab)."""
        return self._json_setting(GRABBED_DISPLAY_SETTINGS_KEY)

    def grab_active_display_settings(self) -> None:
        """Grab default: keep the active image window's display range
        (H_low, H_high) with its Lock tick, its colormap, 1:1 and Tight, for
        Apply settings. New windows are not changed by it."""
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, display = context
        if not isinstance(display, StackDisplayWindow):
            QMessageBox.information(
                self,
                "Image window required",
                "Activate a regular displayed image window first.",
            )
            return
        grabbed = display.grab_display_settings()
        name = item.name if item is not None else "the active image"
        grabbed["source_name"] = name
        self.settings.setValue(
            GRABBED_DISPLAY_SETTINGS_KEY,
            json.dumps(grabbed, sort_keys=True),
        )
        self.settings.sync()
        self.processing.set_image_display_defaults_available(True)
        self.notify(f"Grabbed the range, Lock, colormap, 1:1 and Tight of {name}.")

    def _visible_stack_display_windows(self) -> list[StackDisplayWindow]:
        displays = []
        for _display_id, window in self._all_stack_display_entries():
            try:
                if window.isVisible():
                    displays.append(window)
            except RuntimeError:
                continue
        return displays

    def apply_grabbed_display_settings(self, all_visible: bool = False) -> None:
        """Apply settings (⇧C): give the active image window, whatever image
        it shows, what Grab default kept. ``all_visible`` (Shift-click on the
        button): every visible image window."""
        grabbed = self._grabbed_display_settings()
        if not grabbed:
            QMessageBox.information(
                self,
                "No grabbed settings",
                "Grab the settings of an image window (Grab default) "
                "before applying them.",
            )
            return
        if all_visible:
            displays = self._visible_stack_display_windows()
            if not displays:
                QMessageBox.information(
                    self,
                    "No visible image windows",
                    "There are no visible image windows to update.",
                )
                return
        else:
            context = self._active_context(complex_ok=True)
            if context is None:
                return
            _item, display = context
            if not isinstance(display, StackDisplayWindow):
                QMessageBox.information(
                    self,
                    "Image window required",
                    "Activate a regular displayed image window first.",
                )
                return
            displays = [display]

        for display in displays:
            display.apply_grabbed_display_settings(grabbed)
        if all_visible:
            self.notify(
                f"Applied the grabbed settings to {len(displays)} visible "
                "image window(s)."
            )
        else:
            item = self.experiment.get(str(displays[0].item_id))
            self.notify(
                "Applied the grabbed settings to "
                f"{item.name if item is not None else 'the active image'}."
            )

    def _validated_saved_roi_view(
        self,
    ) -> tuple[
        tuple[float, float],
        tuple[float, float],
        dict,
    ] | None:
        roi_view = self._saved_roi_view
        if roi_view is None:
            QMessageBox.information(
                self,
                "No saved view",
                "Save a view before applying it.",
            )
            self.processing.set_roi_view_saved(False)
            return None
        try:
            x_range = tuple(float(value) for value in roi_view["x_range"])
            y_range = tuple(float(value) for value in roi_view["y_range"])
            expected_units = dict(roi_view["axis_units"])
        except (KeyError, TypeError, ValueError):
            QMessageBox.warning(
                self,
                "Invalid saved view",
                "The saved view metadata is incomplete.",
            )
            return None
        if len(x_range) != 2 or len(y_range) != 2:
            QMessageBox.warning(
                self,
                "Invalid saved view",
                "The saved view metadata is incomplete.",
            )
            return None
        return x_range, y_range, expected_units

    def apply_saved_roi_view(self, visible_only: bool = False) -> None:
        saved_view = self._validated_saved_roi_view()
        if saved_view is None:
            return
        x_range, y_range, expected_units = saved_view
        if visible_only:
            self._apply_saved_roi_view_to_visible(
                x_range,
                y_range,
                expected_units,
            )
            return
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, display = context
        actual_units = {
            "x": item.stack.axis_units("x"),
            "y": item.stack.axis_units("y"),
        }
        if not same_units(actual_units, expected_units):
            QMessageBox.warning(
                self,
                "Incompatible view units",
                "The target axes use different units from the saved "
                f"view ({actual_units!r} instead of {expected_units!r}).",
            )
            return
        display.apply_roi_view(x_range, y_range)
        self.statusBar().showMessage(
            f"Applied saved view to {item.name}."
        )

    def _apply_saved_roi_view_to_visible(
        self,
        x_range: tuple[float, float],
        y_range: tuple[float, float],
        expected_units: dict,
    ) -> None:
        applied = 0
        skipped = 0
        interactive = [
            window for window in self.interactive_xmcd_windows if window.isVisible()
        ]
        for display in [*self._visible_stack_display_windows(), *interactive]:
            item = self.experiment.get(str(display.item_id)) or self._interactive_xmcd_items.get(
                str(display.item_id)
            )
            if item is None or item.stack is None:
                continue
            actual_units = {
                "x": item.stack.axis_units("x"),
                "y": item.stack.axis_units("y"),
            }
            if not same_units(actual_units, expected_units):
                skipped += 1
                continue
            display.apply_roi_view(x_range, y_range)
            applied += 1

        message = f"Applied saved view to {applied} visible window(s)."
        if skipped:
            message += f" Skipped {skipped} with incompatible axis units."
        self.statusBar().showMessage(message)
