"""Areas and lines on images: showing and drawing the ROI and the line, what
follows when one changes, the menu of the marquee and the ROI (Partition,
Print ROI stats, Save ROI) and the record of an area in a saved result.
MainWindow takes these methods from :class:`RegionsMixin`.
"""

from __future__ import annotations

import numpy as np
from PyQt6.QtCore import QRectF
from PyQt6.QtWidgets import QMessageBox

from pyathina.analysis import mask_pixel_bounds, rectangular_roi_metadata
from pyathina.data_browser_menu import show_shortcut_hint
from pyathina.experiment import SAVED_RECT_ROI_METADATA_KEY, ExperimentItem, place_of_the_pixels
from pyathina.formatting import same_units
from pyathina.qt_signals import signals_blocked
from pyathina.region_operations import (
    format_region_statistics,
    partition_stack,
    region_pixels,
    region_statistics,
)
from pyathina.stack_display import (
    CLOSE_AND_REMOVE_SHORTCUT,
    RegionStatisticsDialog,
    StackDisplayWindow,
)
from pyathina.xpsprofile import XPSProfileWindow


class RegionsMixin:
    """Areas and lines drawn on images, and the marquee's menu."""

    # -------------------------------- the ROI, the line and drawing them
    def show_active_roi(self, visible: bool) -> None:
        context = self._active_context(show_message=visible, complex_ok=True)
        if context is None:
            if visible:
                with signals_blocked(self.processing.chk_profile_roi):
                    self.processing.chk_profile_roi.setChecked(False)
                with signals_blocked(self.processing.chk_operations_roi):
                    self.processing.chk_operations_roi.setChecked(False)
            return
        _, window = context
        window.show_roi(visible)
        for checkbox in (
            self.processing.chk_profile_roi,
            self.processing.chk_operations_roi,
        ):
            with signals_blocked(checkbox):
                checkbox.setChecked(visible)
        if not visible and self.processing.chk_alignment_roi.isChecked():
            with signals_blocked(self.processing.chk_alignment_roi):
                self.processing.chk_alignment_roi.setChecked(False)
        elif visible and not self.processing.chk_alignment_roi.isChecked():
            with signals_blocked(self.processing.chk_alignment_roi):
                self.processing.chk_alignment_roi.setChecked(True)

    def show_active_line_roi(self, visible: bool) -> None:
        context = self._active_line_profile_source(show_message=visible)
        if context is None:
            if visible:
                with signals_blocked(self.processing.chk_line_roi):
                    self.processing.chk_line_roi.setChecked(False)
            return
        _, display = context
        if not visible:
            display.viewer.hide_line_profile_roi()
            return
        display.set_line_width(self.line_profile_width)
        if display.viewer.line_profile_is_defined():
            display.viewer.show_line_profile_roi()
            return
        display.start_line_roi(self.line_profile_width)
        self.statusBar().showMessage(
            "Press and drag in the active image window to draw a line ROI."
        )

    def _connect_point_trace(self, window) -> None:
        """Draw a profile graph's Point trace dots on its source image."""
        window.point_trace.changed.connect(
            lambda dots, w=window: self._show_point_trace(w, dots)
        )

    def _show_point_trace(self, window, dots) -> None:
        """Point trace: show the dots of the profile graph ``window`` on
        the image (or plane profile) its line is drawn on, and take them
        off the one it was drawn on before."""
        display = self._display_for_profile_window(window) if dots else None
        viewer = getattr(display, "viewer", None)
        if not callable(getattr(viewer, "set_point_trace", None)):
            viewer = None
        previous = getattr(window, "_point_trace_viewer", None)
        if previous is not None and previous is not viewer:
            try:
                previous.set_point_trace(window, [])
            except RuntimeError:  # closed
                pass
        window._point_trace_viewer = viewer if dots else None
        if viewer is not None:
            if isinstance(window, XPSProfileWindow):
                dots = self._xps_point_trace_dots(display, window, dots)
            viewer.set_point_trace(window, dots)

    def _drawing_target_for_mode(self, mode: str, *, show_message: bool):
        mode_key = str(mode).strip().lower()
        if mode_key in {"line", "clear", "select"}:
            plane_window = self._active_plane_profile_window()
            if plane_window is not None:
                return plane_window
        context = self._active_context(show_message=show_message, complex_ok=True)
        if context is None:
            return None
        return context[1]

    def start_active_drawing(self, mode: str) -> None:
        display = self._drawing_target_for_mode(
            mode,
            show_message=mode != "clear",
        )
        if display is None:
            return
        if str(mode).strip().lower() != "line":  # another tool, or none
            self._give_up_waiting_background(display.item_id)
        display.viewer.start_drawing(mode)
        instructions = {
            "point": "Click in the image to place a point.",
            "line": "Drag in the image to draw a line.",
            "rectangle": "Drag in the image to draw a rectangle.",
            "circle": "Drag in the image to draw a circle.",
            "ellipse": "Drag in the image to draw an ellipse.",
            "polygon": "Click vertices; double-click to close the polygon.",
            "select": "Selection drawing stopped; existing geometry is movable.",
            "clear": "Drawing selection cleared.",
        }
        self.statusBar().showMessage(
            instructions.get(str(mode), "Drawing tool ready.")
        )

    def _give_up_waiting_background(self, item_id) -> None:
        """A Drawn profile background of this image that waits for its line
        is off: the next line drawn there, for a profile, subtracted it."""
        if (self._pending_background_removal or {}).get("item_id") == item_id:
            self._pending_background_removal = None

    def _on_display_drawing_stopped(self, item_id: str) -> None:
        """An ROI or line drawing was stopped unfinished (the drawing tools
        took the mouse): the profile, OD or background removal that was to
        follow it is off, so a later ROI or line does not start it, and the
        panel's draw button goes off."""
        item_id = str(item_id)
        self._pending_profile_after_draw.pop(item_id, None)
        self._give_up_waiting_background(item_id)
        self._clear_profile_draw_selection_if_idle(
            self.stack_display_windows.get(item_id)
        )

    # ------------------------------- the menu of the marquee and the ROI
    def _install_region_menus(self, window, item_id: str) -> None:
        """Igor athina marquee items for one image window.

        Marquee menu: Z-profile, Save ROI, Apply saved ROI, ROI stats,
        Partition region, Partition square region (then the window's Auto
        contrast here). The ROI menu repeats the region items for the
        rectangle ROI. The right-click menu has Save current view, which
        needs no marquee, and Apply saved ROI.
        """
        viewer = window.viewer
        # Registered last-to-first so they sit before the window's items.
        for text, square in (
            ("Partition square region", True),
            ("Partition region", False),
        ):
            viewer.add_rect_action(
                text,
                lambda rect, i=item_id, sq=square: self._partition_region(
                    i, rect, square=sq
                ),
                first=True,
            )
        viewer.add_rect_action(
            "ROI stats",
            lambda rect, i=item_id, t=window: self._show_region_statistics(i, rect, t),
            first=True,
        )
        viewer.marquee.add_action(
            "Apply saved ROI",
            lambda _rect, i=item_id, t=window: self._apply_saved_rect_roi(i, t),
            first=True,
            enabled=self._has_saved_rect_roi,
        )
        viewer.add_rect_action(
            "Save ROI",
            lambda rect, i=item_id, t=window: self._save_rect_roi(i, rect, t),
            first=True,
        )
        viewer.add_region_action(
            "Z-profile",
            lambda i=item_id, t=window: self._z_profile_for_window(i, t),
            first=True,
        )
        viewer.add_context_action(
            "Save current view",
            lambda i=item_id, t=window: self._save_current_view(i, t),
        )
        viewer.add_context_action(
            "Apply saved ROI",
            lambda i=item_id, t=window: self._apply_saved_rect_roi(i, t),
            enabled=self._has_saved_rect_roi,
        )
        viewer.add_context_separator()
        viewer.add_context_action(
            "Drawing tools",
            lambda target=window: self.toggle_drawing_tools(target),
            update=lambda action, target=window: (
                self._update_drawing_tools_action(action, target)
            ),
        )
        viewer.add_context_action(
            "Clear drawings",
            lambda target=window: self.clear_drawings(target),
            update=lambda action, target=window: self._update_clear_drawings_action(action, target),
        )
        # Igor's Show source data: the dataset, selected in the Data Browser.
        viewer.add_context_action(
            "Show source data",
            lambda i=item_id: self.show_source_data(i),
        )
        viewer.add_context_action(
            "Slice viewer",
            lambda i=item_id: self.open_slice_viewer([i]),
            update=lambda action, i=item_id: action.setVisible(
                bool(self.workspace.stacks_among([i]))
            ),
        )
        # Igor's Export Graphics, in place of pyqtgraph's Export…, which
        # exported at the window's size in screen pixels.
        viewer.add_context_action(
            "Export graphics…",
            lambda target=window: self.export_graphics(target),
            update=lambda action: show_shortcut_hint(
                action,
                self._effective_command_shortcuts().get("export_graphics", ""),
            ),
        )
        # Complex data only (hidden for real images): Show as ▸ Extract to
        # dataset… of this window.
        viewer.add_context_action(
            "Extract to dataset…",
            lambda target=window: self.extract_complex_parts(target),
            update=lambda action, target=window: action.setVisible(
                bool(getattr(target, "is_complex", False))
            ),
        )
        viewer.add_context_action(
            "Remove phase ramp…",
            lambda target=window: self.remove_phase_ramp(target),
            update=lambda action, target=window: action.setVisible(
                bool(getattr(target, "is_complex", False))
            ),
        )
        viewer.scene().contextMenu = []
        # Igor athina's "Delete backup wave" and "Close and delete".
        viewer.add_context_separator()
        viewer.add_context_action(
            "Remove backup",
            lambda i=item_id: self.remove_backup_of(i),
            update=lambda action, i=item_id: self._update_remove_backup_action(
                action, i
            ),
        )
        viewer.add_context_action(
            "Close and remove dataset…",
            lambda i=item_id: self.close_and_remove_dataset(i),
            # The window's own ⌘⌫ (StackDisplayWindow).
            update=lambda action: show_shortcut_hint(
                action, CLOSE_AND_REMOVE_SHORTCUT
            ),
        )

    def _region_target(self, item_id: str, window=None):
        """The dataset and its image window: ``window``, the one whose menu
        asks, else the active one when it shows the dataset, or its first."""
        item = self.experiment.get(str(item_id))
        display = window if window is not None else self._target_for_id(item_id)[1]
        if item is None or item.stack is None or display is None:
            return None
        return item, display

    @staticmethod
    def _rect_tuple(rect) -> tuple[float, float, float, float]:
        rect = rect.normalized()
        return float(rect.x()), float(rect.y()), float(rect.width()), float(rect.height())

    def _has_saved_rect_roi(self) -> bool:
        return isinstance(
            self.experiment.metadata.get(SAVED_RECT_ROI_METADATA_KEY), dict
        )

    def _save_rect_roi(self, item_id: str, rect, window=None) -> None:
        """Make the rectangle this image's ROI and remember it app-wide."""
        target = self._region_target(item_id, window)
        if target is None:
            return
        item, display = target
        region = self._rect_tuple(rect)
        display.viewer.set_rectangle_roi(rect)
        self.experiment.metadata[SAVED_RECT_ROI_METADATA_KEY] = {
            "region": list(region),
            "axis_units": {
                "x": item.stack.axis_units("x"),
                "y": item.stack.axis_units("y"),
            },
            "source_item_id": item.item_id,
            "source_name": item.name,
        }
        self._mark_experiment_dirty("save_rect_roi")
        x, y, width, height = region
        self.statusBar().showMessage(
            f"Saved ROI from {item.name}: x={x:.6g}…{x + width:.6g}, "
            f"y={y:.6g}…{y + height:.6g}."
        )

    def _apply_saved_rect_roi(self, item_id: str, window=None) -> None:
        saved = self.experiment.metadata.get(SAVED_RECT_ROI_METADATA_KEY)
        target = self._region_target(item_id, window)
        if not isinstance(saved, dict) or target is None:
            return
        item, display = target
        units = {"x": item.stack.axis_units("x"), "y": item.stack.axis_units("y")}
        expected = dict(saved.get("axis_units", {}))
        if expected and not same_units(units, expected):
            QMessageBox.warning(
                self,
                "Incompatible ROI units",
                "This image uses different axis units from the saved ROI "
                f"({units!r} instead of {expected!r}).",
            )
            return
        x, y, width, height = (float(v) for v in saved["region"])
        display.viewer.marquee.clear_marquee()
        display.viewer.set_rectangle_roi(QRectF(x, y, width, height))
        self.statusBar().showMessage(
            f"Applied the ROI saved from {saved.get('source_name', 'an image')} "
            f"to {item.name}."
        )

    def _show_region_statistics(self, item_id: str, rect, window=None) -> None:
        """Igor's Print ROI stats: WaveStats of the region on the shown layer."""
        target = self._region_target(item_id, window)
        if target is None or rect is None:
            return
        item, display = target
        try:
            # Complex data: of the part the window shows (named so).
            stats = region_statistics(
                self._values_stack(item, display),
                self._rect_tuple(rect),
                int(display.current_index),
            )
        except ValueError as exc:
            QMessageBox.warning(self, "ROI stats", str(exc))
            return
        text = format_region_statistics(stats, self._part_name(item, display))
        # Parented to the image window, which keeps it alive; it deletes
        # itself when closed, so no Python list of open dialogs is kept.
        dialog = RegionStatisticsDialog(text, display)
        dialog.show()

    def _partition_region(
        self,
        item_id: str,
        rect,
        *,
        square: bool = False,
        layer: int | None = None,
        even: bool = True,
        suffix: str = "_PART",
        operation: str = "partition_region",
    ):
        """Igor's Partition region: crop to the rectangle into a new image
        (all layers, or one ``layer``), trimmed to even sizes or a square."""
        target = self._region_target(item_id)
        if target is None or rect is None:
            return None
        item, _display = target
        region = self._rect_tuple(rect)
        try:
            result = self._per_chunk(
                item,
                lambda stack: partition_stack(
                    stack,
                    region,
                    source_name=item.name,
                    even=even,
                    square=square,
                    layer=layer,
                ),
            )
            region_pixel = region_pixels(item.stack, region)
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot partition", str(exc))
            return None
        details = {
            "roi": rectangular_roi_metadata(item, region, region_pixel),
            "even": bool(even),
            "square": bool(square),
            # The pixels kept, after the trim to even sizes or a square (the
            # region drawn alone did not say which).
            "kept_pixels": {
                axis: [
                    int(np.argmin(np.abs(np.asarray(getattr(item.stack, f"{axis}_coords")) - value)))
                    for value in (float(getattr(result, f"{axis}_coords")[0]), float(getattr(result, f"{axis}_coords")[-1]))
                ]
                for axis in ("x", "y")
            },
        }
        if layer is not None:
            details["source_layer"] = int(layer)
        self._record_image_operation(
            result,
            item,
            operation,
            function_name="partition_stack",
            **details,
        )
        saved = self._save_derived_image(
            result,
            name=f"{item.name}{suffix}",
            kind="partition",
        )
        self._mark_experiment_dirty(operation)
        self.statusBar().showMessage(
            f"Saved {saved.name} ({'×'.join(str(n) for n in result.data.shape)})."
        )
        return saved

    def _save_current_view(self, item_id: str, window=None):
        """Save the visible part of the image (all layers) as a new image."""
        target = self._region_target(item_id, window)
        if target is None:
            return None
        _item, display = target
        (x0, x1), (y0, y1) = display.viewer.plot.vb.viewRange()
        rect = QRectF(min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0))
        return self._partition_region(
            item_id,
            rect,
            even=False,
            suffix="_view",
            operation="save_current_view",
        )

    # -------------------------------- the area in the record of a result
    @staticmethod
    def _selection_metadata(
        item: ExperimentItem,
        geometry: dict,
        mask,
    ) -> tuple[dict, tuple[float, float, float, float]]:
        """The record of the area selected in an image window, as saved
        with a z-profile, and its bounds (x, y, width, height)."""
        if geometry["type"] == "rectangle":
            roi_phys = tuple(float(v) for v in geometry["bounds"])
            # The pixels the analysis takes: those whose centres lie in the
            # rectangle (the record named every pixel the rectangle touches).
            roi_px = mask_pixel_bounds(mask) or item.stack.physical_roi_to_pixel(roi_phys)
            return rectangular_roi_metadata(item, roi_phys, roi_px), roi_phys
        if "bounds" in geometry:
            roi_phys = tuple(float(v) for v in geometry["bounds"])
        elif "point" in geometry:
            x, y = geometry["point"]
            roi_phys = (float(x), float(y), 0.0, 0.0)
        else:
            vertices = np.asarray(geometry["points"], dtype=float)
            x0, y0 = np.min(vertices, axis=0)
            x1, y1 = np.max(vertices, axis=0)
            roi_phys = (float(x0), float(y0), float(x1 - x0), float(y1 - y0))
        metadata = {
            **geometry,
            "coordinate_space": "physical",
            "pixel_count": int(np.count_nonzero(mask)),
            **({"pixel": bounds} if (bounds := mask_pixel_bounds(mask)) else {}),
            "axis_units": {
                "x": item.stack.axis_units("x"),
                "y": item.stack.axis_units("y"),
            },
        }
        return metadata, roi_phys

    # --------------------------------------- an area or line has changed
    def _sync_roi_ticks(self, item_id: str) -> None:
        """The panel's ROI ticks say whether the active image shows the
        rectangle, also when a line that is begun takes it away: "Use ROI"
        stayed ticked, and Drift took the whole image."""
        if item_id != self.active_window_id:
            return
        _item, display = self._target_for_id(item_id)
        if display is None:
            return
        for checkbox in (
            self.processing.chk_profile_roi,
            self.processing.chk_operations_roi,
            self.processing.chk_alignment_roi,
        ):
            with signals_blocked(checkbox):
                checkbox.setChecked(display.viewer.has_roi())

    def _on_display_roi_changed(self, item_id: str) -> None:
        item_key = str(item_id)
        self._schedule_sum_rules_update(item_key)
        self._reference_fit_roi_changed(item_key)
        if item_id == self.active_window_id:
            _, display = self._target_for_id(item_id)
            if display is not None:
                self._sync_roi_ticks(item_id)
                pending = self._pending_profile_after_draw.get(item_key)
                if (
                    pending in {"z", "stxm_od", "stxm_fit"}
                    and not bool(getattr(display.viewer, "_draw_drag_active", False))
                    and display.viewer.drawing_mode() is None
                ):
                    self._pending_profile_after_draw.pop(item_key, None)
                    if pending == "stxm_fit":
                        # The Reference fit window follows the ROI itself.
                        return
                    if pending == "stxm_od":
                        # The I₀ area is drawn: calculate the OD now.
                        self.stxm_optical_density(show_errors=False)
                        return
                    self.plot_z_profile(
                        show_errors=False,
                        bring_to_front=True,
                    )
                    return
        if (
            item_id == self.active_window_id
            and self.z_profile_window is not None
            and self.z_profile_window.isVisible()
        ):
            self.plot_z_profile(
                show_errors=False,
                bring_to_front=False,
            )
        if (
            item_id == self.active_window_id
            and self.t_profile_window is not None
            and self.t_profile_window.isVisible()
        ):
            self.plot_t_profile(show_errors=False, bring_to_front=False)

    def _on_display_line_changed(self, item_id: str) -> None:
        _item, display = self._target_for_id(str(item_id))
        if display is None:
            return
        if (
            item_id == self.active_window_id
            and self.line_profile_window is not None
            and self.line_profile_window.isVisible()
        ):
            self.plot_line_profile(
                show_errors=False,
                bring_to_front=False,
                source_display=display,
            )
        xps_window = self._xps_profile_window_for_source(str(item_id))
        if (
            xps_window is not None
            and xps_window.isVisible()
            and isinstance(display, StackDisplayWindow)
            and not display.viewer.xps_scale_markers_visible()
        ):
            self.plot_xps_profile(
                window=xps_window,
                show_errors=False,
                bring_to_front=False,
                source_display=display,
            )
        if item_id == self.active_window_id:
            if (
                self.line_slice_window is not None
                and self.line_slice_window.isVisible()
            ):
                self.plot_line_slice(
                    show_errors=False,
                    bring_to_front=False,
                    source_display=display,
                )

    def _on_display_line_finished(
        self,
        item_id: str,
        drawn_in: StackDisplayWindow | None = None,
    ) -> None:
        """A line is drawn in an image window (``drawn_in``, where it can be
        one of several of the image).

        The window is given, not asked of ``self.sender()``: PyQt keeps the
        sender of a slot in one place for all threads, and a calculation
        that ended meanwhile left an older one there, of a dialog that was
        deleted since: Python crashed (found 2026-12-14)."""
        item_key = str(item_id)
        if item_id == self.active_window_id:
            self.statusBar().show_here("Line ROI ready.")  # at every move of the line
            pending = self._pending_profile_after_draw.pop(item_key, None)
            if pending == "line":
                self.plot_line_profile(show_errors=False)
            elif pending == "plane":
                self.plot_line_slice(show_errors=False)
            elif pending == "xps":
                self.plot_xps_profile(show_errors=False)
            else:
                self._on_display_line_changed(item_id)
        pending = self._pending_background_removal
        if pending is None or pending.get("item_id") != item_id:
            return
        self._pending_background_removal = None
        item, display = self._target_for_id(item_id)
        if drawn_in is not None and drawn_in.item_id == item_id:
            display = drawn_in  # of two windows of the image, the one with the line
        if item is None or display is None or item.kind == "backup":
            return
        if pending.get("roi_drawn_on") not in (None, place_of_the_pixels(item.stack)):
            # Turned, cropped or given other axes: the rectangle is elsewhere.
            self.statusBar().showMessage(
                f"No background removed: {item.name} was turned, cropped or rescaled after its rectangle was chosen. "
                "Set the rectangle and press Background again."
            )
            return
        self._apply_background_removal(
            item,
            display,
            method="drawn_profile",
            order=int(pending["order"]),
            apply_all=bool(pending["apply_all"]),
            fit_roi_physical=pending.get("fit_roi_physical"),
            fit_roi_pixel=pending.get("fit_roi_pixel"),
        )
