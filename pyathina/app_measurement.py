"""Measure: the cursors of the window in front and their panel (pyathina.measurement_panel);
and cursor A with its info bar (Show Info). MainWindow takes these methods
from :class:`MeasurementMixin`.
"""

from __future__ import annotations

from PyQt6.QtWidgets import QMessageBox

from pyathina.info_cursor import info_cursor_for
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
        """Whether the plane profile is measured (it was used
        after the images), not the front image window's."""
        return (
            self._last_measurement_surface == "plane"
            and self.line_slice_window is not None
            and self.line_slice_window.isVisible()
        )

    def start_active_measurement(self, mode: str = "distance") -> None:
        """Measure distances: the image in front, or the plane profile, with
        the panel Image measurements of the image."""
        display = self._active_measurement_window()
        if display is None:
            return
        panel = display.measurement_panel
        if str(mode).casefold() == "distance" and self._measure_on_plane():
            plane = self.line_slice_window
            if plane.measurement_panel is not panel:
                self._stop_plane_measurement()
            display.stop_measurement()
            plane.measurement_panel = panel
            plane.start_distance_measurement()
            panel.measure(plane)
        else:
            if self._plane_measured_in(panel):
                self._stop_plane_measurement(hide_panel=False)
            display.start_measurement(mode)
            self._last_measurement_surface = "image"

    def _plane_measured_in(self, panel) -> bool:
        plane = self.line_slice_window
        return plane is not None and plane.measurement_panel is panel

    def _stop_plane_measurement(self, *, hide_panel: bool = True) -> None:
        plane = self.line_slice_window
        if plane is None:
            return
        plane.stop_distance_measurement()
        panel, plane.measurement_panel = plane.measurement_panel, None
        if panel is not None and hide_panel:
            panel.hide()

    def _measurement_panel_closed(self, window: StackDisplayWindow) -> None:
        if self._plane_measured_in(window.measurement_panel):
            self._stop_plane_measurement(hide_panel=False)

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
