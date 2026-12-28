"""Measure: the distance and angle cursors of the window in front, its scale, its
reports and marks; and cursor A with its info bar (Show Info). MainWindow
takes these methods from :class:`MeasurementMixin`.
"""

from __future__ import annotations

import math

from PyQt6.QtWidgets import QInputDialog, QMessageBox

from pyathina.drawing import length_decimals
from pyathina.info_cursor import info_cursor_for
from pyathina.measurement_marks import NO_DISTANCE
from pyathina.shortcut_cheatsheet import native_shortcut_text
from pyathina.stack_display import StackDisplayWindow


class MeasurementMixin:
    """Measure on images and plane profiles, and cursor A."""

    def _active_measurement_window(self) -> StackDisplayWindow | None:
        context = self._active_context(complex_ok=True)
        if context is None:
            return None
        _item, display = context
        if not isinstance(display, StackDisplayWindow):
            QMessageBox.information(
                self,
                "Measurement unavailable",
                "Measurements currently require a regular image window.",
            )
            return None
        return display

    def _measure_on_plane(self) -> bool:
        """Whether the Measure controls are the plane profile's (it was used
        after the images), not the front image window's."""
        return (
            self._last_measurement_surface == "plane"
            and self.line_slice_window is not None
            and self.line_slice_window.isVisible()
        )

    def _sync_measurement_panel(self) -> None:
        """Each window keeps its Measure cursors and settings; the panel
        shows those of the one in front."""
        mode = None
        if self._measure_on_plane():
            window = self.line_slice_window
            if window.distance_measurement_active():
                mode = "distance"
        else:
            _item, window = self._target_for_id(self.active_window_id)
            if not isinstance(window, StackDisplayWindow):
                self.processing.show_measurement_state(None, False, False)
                return
            if window.viewer.measurement_targets[0].isVisible():
                mode = window._measurement_mode
        self.processing.show_measurement_state(
            mode, window._measurement_reciprocal, window._measurement_two_pi
        )

    def start_active_measurement(self, mode: str) -> None:
        display = self._active_measurement_window()
        if display is None:
            self._sync_measurement_panel()  # the button is not on after all
            return
        report = display.measurement_report
        if str(mode).casefold() == "distance" and self._measure_on_plane():
            # The plane profile's values are shown in the image's report.
            if self._plane_measurement_report is not report:
                self._stop_plane_measurement()
            display.stop_measurement()
            self._plane_measurement_report = report
            self.line_slice_window.start_distance_measurement()
            if not report.isVisible():
                report.show()
                report.raise_()
        else:
            if self._plane_measurement_report is report:
                self._stop_plane_measurement(hide_report=False)
            display.start_measurement(mode)
            self._last_measurement_surface = "image"
        self._sync_measurement_panel()

    def _stop_plane_measurement(self, *, hide_report: bool = True) -> None:
        report, self._plane_measurement_report = self._plane_measurement_report, None
        if self.line_slice_window is not None:
            self.line_slice_window.stop_distance_measurement()
        if report is not None and hide_report:
            report.hide()

    def stop_active_measurement(self) -> None:
        display = self._active_stack_display_window
        if self._measure_on_plane():
            self._stop_plane_measurement()
        elif display is not None:
            display.stop_measurement()
            if display.measurement_report is not self._plane_measurement_report:
                display.measurement_report.hide()
        self._sync_measurement_panel()

    def _measurement_report_closed(self, window: StackDisplayWindow) -> None:
        if window.measurement_report is self._plane_measurement_report:
            self._stop_plane_measurement(hide_report=False)
        self._sync_measurement_panel()

    def _ask_measurement_distance(self, between: str, current: float) -> float | None:
        """Set scale…: the distance between two cursors (None: cancelled),
        with the decimals a small one needs (axes in m)."""
        current = max(float(current), 1e-12)
        value, accepted = QInputDialog.getDouble(
            self,
            "Set measurement scale",
            f"Distance between the two main {between}:",
            current,
            1e-12,
            1e300,
            length_decimals(current),
        )
        return float(value) if accepted else None

    def set_active_measurement_scale(self) -> None:
        if self._measure_on_plane():
            window, between = self.line_slice_window, "cursors"
            current = window.distance_measurement_values()["raw_distance"]
        else:
            window, between = self._active_measurement_window(), "crosshairs"
            if window is None:
                return
            window.start_measurement(window._measurement_mode)
            current = window.measurement_values()["raw_distance"]
        if math.isnan(current):
            QMessageBox.warning(self, "Cannot set scale", NO_DISTANCE)
            return
        value = self._ask_measurement_distance(between, current)
        if value is None:
            return
        try:
            window.set_measurement_scale(value)
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot set scale", str(exc))

    def set_active_measurement_reciprocal(self, enabled: bool) -> None:
        self._set_active_measurement_space(enabled, self.processing.chk_inverse_two_pi.isChecked())

    def set_active_measurement_two_pi(self, enabled: bool) -> None:
        self._set_active_measurement_space(
            self.processing.chk_reciprocal_measurement.isChecked(), enabled
        )

    def _set_active_measurement_space(self, reciprocal: bool, two_pi: bool) -> None:
        window = (
            self.line_slice_window
            if self._measure_on_plane()
            else self._active_measurement_window()
        )
        if window is not None:
            window.set_measurement_reciprocal(reciprocal, two_pi=two_pi)

    def mark_active_measurement(self, mode: str) -> None:
        if self._measure_on_plane():
            self.notify("Marks are kept on images, not on a plane profile.")
            return
        display = self._active_measurement_window()
        if display is None:
            return
        # Only what its cursors show: hidden ones stand anywhere.
        first, _second, corner = display.viewer.measurement_targets
        angle = str(mode).casefold() == "angle"
        if not first.isVisible() or (angle and not corner.isVisible()):
            what, button = ("angle", "Angle") if angle else ("distance", "Distance")
            self.notify(f"No {what} is measured on this image: press {button} first.")
            return
        display.save_measurement_mark(mode)

    def clear_active_measurement_markings(self) -> None:
        display = self._active_measurement_window()
        if display is None:
            return
        if not display.measurement_marks():
            return
        answer = QMessageBox.question(
            self,
            "Clear markings",
            "Remove all saved measurement markings from this image?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer == QMessageBox.StandardButton.Yes:
            display.clear_measurement_annotations()

    def _save_image_measurement(self, item_id: str, record, window=None) -> None:
        """A mark was made (the drawing already saved it: with the image,
        or with a window that draws apart)."""
        item = self.experiment.get(str(item_id))
        if item is None or not isinstance(record, dict):
            return
        kind = record.get("type", "measurement")
        if window is not None and not window.shows_image_drawing:
            self.statusBar().showMessage(
                f"Saved {kind} marking in this window's own drawing of {item.name}."
            )
            return
        self.statusBar().showMessage(f"Saved {kind} marking in {item.name} metadata.")

    def _info_cursor_window(self):
        """The window ⌘I works on: the front window when it has an image or
        a graph to read, else the active image window."""
        active = self._front_window()
        if active is not None and hasattr(active, "make_info_cursor"):
            return active
        window = self._active_stack_display_window
        try:
            if window is not None and window.isVisible():
                return window
        except RuntimeError:  # closed meanwhile
            pass
        return None

    def toggle_info_cursor(self) -> None:
        """⌘I: show or hide cursor A and its info bar (Igor's Show Info)
        on the front image or graph window."""
        cursor = info_cursor_for(self._info_cursor_window())
        if cursor is None:
            self.statusBar().showMessage(
                f"Show info ({native_shortcut_text('Ctrl+I')}) works on an image or graph window."
            )
            return
        cursor.toggle()
