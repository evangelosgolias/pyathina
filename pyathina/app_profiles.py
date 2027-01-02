"""The live profile windows of the image windows: line, plane (line slice),
Z and T profiles. They are opened and kept current from the image they were
made from (its line, area or frame), saved as datasets, their settings saved
and restored, and their line or area cleared from the image when they close.
XPS profiles (a line profile on an energy scale):
:mod:`pyathina.app_xps_profiles`; other curves on a graph and Compare:
:mod:`pyathina.app_profile_curves`; what the 1D operations make of a profile:
:mod:`pyathina.app_profile_results`. Profiles saved before are shown by
:mod:`pyathina.app_saved_profiles`. MainWindow takes these methods from
:class:`LiveProfilesMixin`.
"""

from __future__ import annotations

import json
import logging
import weakref
from copy import deepcopy
from functools import partial

import numpy as np
import xarray as xr
from PyQt6 import sip
from PyQt6.QtCore import QPointF, QRect
from PyQt6.QtWidgets import QMessageBox

from pyathina import chunks as chunk_ops
from pyathina.analysis import (
    analysis_metadata,
    ANALYSIS_METADATA_KEY,
    area_mask,
    area_middle,
    area_profile,
    pixels_of_layers,
    uneven_sum_note,
    geometry_in_units,
    line_profile_data_array,
    line_roi_metadata,
    missing_place_unit,
    moved_area,
    plane_profile_stack,
    points_in_units,
    z_profile_data_array,
)
from pyathina.direction_maps import whole_turn_levels, without_place
from pyathina.experiment import ExperimentItem
from pyathina.graph_look import look_state
from pyathina.image_operations import NO_LINE_LENGTH, angle_period, period_record, shared_value_attrs
from pyathina.info_cursor import label_parts
from pyathina.lineprofile import LineProfileWindow
from pyathina.lineslice import LineSliceWindow, rows_are_values
from pyathina.models import format_axis_value, image_reach, line_in_image, place_on_image
from pyathina.operands import kept_history
from pyathina.place_fields import place_text, short_names, unit_of_places
from pyathina.plot_options import range_to_keep
from pyathina.processing import (
    line_slice_from_stack,
)
from pyathina.profile_operations import x_as_shown
from pyathina.profile_sampling import (
    sample_line_profile_from_surface,
    sampled_angle_period,
    sampling_record,
    strip_width_px,
)
from pyathina.project_io import _json_value
from pyathina.qt_signals import signals_blocked
from pyathina.ui_features import defer_call
from pyathina.window_titles import restore_title, title_state
from pyathina.workspace import StackDisplayWindow
from pyathina.xmcd import InteractiveXMCDWindow
from pyathina.xpsprofile import XPSProfileWindow
from pyathina.zprofile import TProfileWindow, ZProfileWindow
from pyathina.plot_defaults import plot_defaults
logger = logging.getLogger(__name__)


def _shows_already(window, name: str, values, x_values, record: dict) -> bool:
    """Whether an open profile window shows just this. Its image measures it
    anew when it comes to the front: that took the zoom of the graph away,
    and athina wanted to save the experiment after a click."""

    def content(metadata) -> str:
        metadata = {**(metadata or {}), "created_utc": None}
        # Set scale's is the window's own, not of what its image measures.
        parameters = {**(metadata.get("parameters") or {}), "display_z_scale": None}
        return json.dumps(_json_value({**metadata, "parameters": parameters}), sort_keys=True)

    return (
        window._stack_name == name
        and np.array_equal(window._y, values, equal_nan=True)
        and np.array_equal(window._raw_x, x_values)
        and content(window._analysis_metadata) == content(record)
    )


class LiveProfilesMixin:
    """The live profile methods of MainWindow (``self`` is the main
    window)."""

    # The image window that Line Profile last asked for a line (a weak reference).
    _line_asked_in = None

    def _set_zprofile_statistic(self, statistic: str) -> None:
        """What z-profiles take of their ROI (the Profilers panel), as
        Preferences > Plots says."""
        combo = self.processing.cmb_zprofile_stat
        index = combo.findData(str(statistic))
        if index >= 0:
            combo.setCurrentIndex(index)

    def _redraw_area_profiles(self) -> None:
        """Mean value or Summed ROI intensity was chosen: the open z and t
        profiles are drawn again with it, Compare too. They took it when the
        area moved next."""
        target = self._one_d_operations_target
        for window, plot in (
            (self.z_profile_window, self.plot_z_profile),
            (self.t_profile_window, self.plot_t_profile),
        ):
            if window is None or not self._keep_in_layout(window):
                continue
            display = self._display_for_profile_window(window)
            if display is not None:
                plot(show_errors=False, bring_to_front=False, source_display=display)
        if target is not self._one_d_operations_target:
            self._set_1d_operations_target(target)

    def _active_plane_profile_window(self) -> LineSliceWindow | None:
        active_window = self._front_window()
        focus = self._focused_widget()
        focus_window = focus.window() if focus is not None else None
        window = self.line_slice_window
        if (
            window is not None
            and window.isVisible()
            and window._slice_image.size > 0
            and (
                active_window is window
                or focus_window is window
                or focus is window
                or (focus is not None and window.isAncestorOf(focus))
                or window.isActiveWindow()
                or self._last_measurement_surface == "plane"
            )
        ):
            return window
        return None

    def _active_line_profile_source(
        self,
        *,
        show_message: bool = True,
    ):
        plane_window = self._active_plane_profile_window()
        if plane_window is not None:
            return None, plane_window
        return self._active_context(show_message=show_message, complex_ok=True)

    def launch_line_profile_shortcut(self) -> None:
        context = self._active_line_profile_source()
        if context is None:
            return
        _item, display = context
        self._give_up_waiting_background(display.item_id)  # the line is for this
        profile_window = self._ensure_line_profile_window()
        viewer = display.viewer
        viewer.set_line_endpoint_labels_visible(True)
        if viewer.line_profile_is_defined() and not viewer.has_line_profile_roi():
            # One that Draw > Circle hid, say, comes back, with its profile:
            # only the line came, beside the profile of another one.
            viewer.show_line_profile_roi()
            with signals_blocked(self.processing.chk_line_roi):
                self.processing.chk_line_roi.setChecked(True)
        if viewer.has_line_profile_roi():
            self.plot_line_profile(
                show_errors=False,
                source_display=display,
            )
            return
        # The profile shown goes on with its own image until the new line is
        # drawn: it kept, and saved, the layer and the values of then.
        measured_in = None
        if not self._keep_in_layout(profile_window):
            profile_window.forget_curve()
        elif profile_window._y.size:
            measured_in = self._display_for_profile_window(profile_window)
        self._show_graph_linked_window(profile_window, display)
        if measured_in is not None:
            self._link_graph_window(profile_window, measured_in)
        self._line_asked_in = weakref.ref(display)
        display.set_line_width(self.line_profile_width)
        if self.processing.chk_line_roi.isChecked():
            self.show_active_line_roi(True)
        else:
            self.processing.chk_line_roi.setChecked(True)
        display.raise_()
        display.activateWindow()
        self.notify("Draw a line ROI in the active image window.")

    def _live_profile_layout_state(self) -> dict:
        result = {}
        for name, z_window in (("z_profile", self.z_profile_window), ("t_profile", self.t_profile_window)):
            if z_window is None or not self._keep_in_layout(z_window) or not z_window._y.size:
                continue
            result[name] = {
                "geometry": self._geometry_text(z_window),
                **title_state(z_window),
                "raw_x": z_window._raw_x.tolist(),
                "x": z_window._x.tolist(),
                "y": z_window._y.tolist(),
                "stack_name": z_window._stack_name,
                "roi": z_window._roi,
                "x_label": z_window._x_label,
                "y_label": z_window._y_label,
                "title": z_window._title,
                "export_column_name": z_window._export_column_name,
                "source_name": z_window._source_name,
                "analysis_metadata": z_window._analysis_metadata,
                "annotation_color": z_window._annotation_color,
                "curve_style": z_window.profile_curve_style_state("main"),
                "view_range": range_to_keep(z_window.plot_widget.plotItem),
                **look_state(z_window.graph_look),
                "current_value": float(z_window.current_index_line.value()),
                "current_frame_index": z_window._current_frame_index,
                "current_raw_value": z_window._current_raw_value,
                "z_display_scale": z_window.z_display_scale_state(),
                # The area on the image, put back at Open so that the
                # profile follows its dataset again.
                "selection_geometry": z_window.selection_geometry(),
                # The window it is on (a second window of the image, perhaps).
                "source_display_id": str(getattr(z_window, "_source_display_id", "") or ""),
            }
        line_window = self.line_profile_window
        if (
            line_window is not None
            and self._keep_in_layout(line_window)
            and line_window._y.size
        ):
            result["line_profile"] = {
                "geometry": self._geometry_text(line_window),
                **title_state(line_window),
                "x": line_window._x.tolist(),
                "y": line_window._y.tolist(),
                "stack_name": line_window._stack_name,
                "frame_value": float(line_window._frame_value),
                "profile_width": int(line_window._profile_width),
                "line_points": line_window._line_points,
                "x_label": line_window._x_label,
                "scale": line_window.scale_state(),
                "source_display_id": str(getattr(line_window, "_source_display_id", "") or ""),
                "source_name": line_window._source_name,
                "analysis_metadata": line_window._analysis_metadata,
                "curve_style": line_window.profile_curve_style_state("main"),
                "view_range": range_to_keep(line_window.plot_widget.plotItem),
                **look_state(line_window.graph_look),
            }
        slice_window = self.line_slice_window
        if (
            slice_window is not None
            and self._keep_in_layout(slice_window)
            and slice_window._slice_image.size
        ):
            result["line_slice"] = {
                "geometry": self._geometry_text(slice_window),
                **title_state(slice_window),
                "distance": slice_window._distance.tolist(),
                "z_values": slice_window._z_values.tolist(),
                "image": slice_window._slice_image.tolist(),
                "stack_name": slice_window._stack_name,
                "profile_width": int(slice_window._profile_width),
                "line_points": slice_window._line_points,
                "x_label": slice_window._x_label,
                "y_label": slice_window._y_label,
                "source_display_id": str(getattr(slice_window, "_source_display_id", "") or ""),
                "source_name": slice_window._source_name,
                "analysis_metadata": slice_window._analysis_metadata,
                "view_range": slice_window.plot.vb.viewRange(),
                **look_state(slice_window.graph_look),
                "current_value": float(
                    slice_window.current_index_line.value()
                ),
            }
        return result

    @staticmethod
    def _put_profile_line(display, line_points, width) -> None:
        """Draw the line of a profile that was kept, as wide as it was."""
        display.set_line_width(int(width))
        start_xy, end_xy = line_points
        display.viewer._set_line_roi_points(
            QPointF(float(start_xy[0]), float(start_xy[1])),
            QPointF(float(end_xy[0]), float(end_xy[1])),
        )
        display.viewer.set_line_profile_defined(True)

    def _display_of_kept_profile(self, state: dict) -> StackDisplayWindow | None:
        """The image window a kept profile was measured in, a second one of
        its image perhaps; the image's first where the experiment does not
        say it (older ones do for the Z-profile only)."""
        source = (state.get("analysis_metadata") or {}).get("source") or {}
        source_id = str(source.get("item_id", ""))
        display = self._stack_display_for_key(str(state.get("source_display_id") or ""))
        if display is None or str(display.item_id) != source_id:
            display = self.stack_display_windows.get(source_id)
        return display

    def _restore_area_profile(self, state: dict, ensure_window) -> None:
        """The window of a kept z- or t-profile."""
        geometry = state.get("selection_geometry")
        window = ensure_window()
        parameters = (state.get("analysis_metadata") or {}).get("parameters") or {}
        # Or its image, coming to the front, made a sum the mean that the
        # panel starts with.
        self._set_zprofile_statistic(parameters.get("statistic"))
        window.set_profile(
            state.get("y", []),
            state.get("raw_x", state.get("x", [])),
            state.get("roi", (0.0, 0.0, 0.0, 0.0)),
            state.get("stack_name", ""),
            x_label=state.get("x_label", "z"),
            y_label=state.get("y_label", "Value"),
            title=state.get("title", ""),
            statistic_text=str(parameters.get("statistic_label") or "value"),
            export_column_name=state.get(
                "export_column_name",
                "value",
            ),
            source_name=state.get("source_name", ""),
            analysis_metadata=state.get("analysis_metadata"),
        )
        window._selection_geometry = geometry if isinstance(geometry, dict) else None
        window.set_annotation_color(
            state.get("annotation_color", "#000000")
        )
        curve_style = state.get("curve_style")
        if not isinstance(curve_style, dict):
            curve_style = {
                "color": state.get("annotation_color", "#000000"),
                "width": int(state.get("line_width", 2)),
            }
        window.set_profile_curve_style_state(
            "main",
            curve_style,
            default_color=state.get("annotation_color", "#000000"),
        )
        z_display_scale = state.get("z_display_scale")
        if isinstance(z_display_scale, dict):
            window.set_z_display_scale(
                start=float(z_display_scale.get("start", 0.0)),
                step=float(z_display_scale.get("step", 1.0)),
                end=float(z_display_scale.get("end", 0.0)),
                calculated=str(
                    z_display_scale.get("calculated", "end")
                ),
                autoscale=False,
            )
        if state.get("current_frame_index") is not None:
            window.set_current_frame(
                int(state.get("current_frame_index", 0)),
                raw_value=state.get("current_raw_value"),
            )
        else:
            window.set_current_value(float(state.get("current_value", 0.0)))
        restore_title(window, state)
        self._restore_geometry_text(window, state.get("geometry"))
        window.graph_look.restore(state.get("graph_look"))
        self._restore_plot_range(window.plot_widget, state)
        window.show()
        window.raise_()

    def _restore_live_profile_layouts(self, states) -> None:
        if not isinstance(states, dict):
            return
        # First, while no profile window would plot it: the line on the image.
        # Without it a profile did not follow the layers any more.
        for name in ("line_slice", "line_profile"):
            state = states.get(name)
            if not isinstance(state, dict) or not state.get("line_points"):
                continue
            display = self._display_of_kept_profile(state)
            if display is not None:
                self._put_profile_line(
                    display, state["line_points"], state.get("profile_width", 1)
                )
        area_profiles = [
            (states[name], ensure_window)
            for name, ensure_window in (
                ("z_profile", self._ensure_z_profile_window), ("t_profile", self._ensure_t_profile_window)
            )
            if isinstance(states.get(name), dict)
        ]
        for state, _ensure_window in area_profiles:  # their areas on the images
            geometry = state.get("selection_geometry")
            display = self._display_of_kept_profile(state) if isinstance(geometry, dict) else None
            if display is not None:
                display.viewer.set_selection_geometry(geometry)
        for state, ensure_window in area_profiles:
            self._restore_area_profile(state, ensure_window)
        state = states.get("line_profile")
        if isinstance(state, dict):
            window = self._ensure_line_profile_window()
            window.set_profile(
                state.get("x", []),
                state.get("y", []),
                state.get("frame_value", 0.0),
                state.get("stack_name", ""),
                state.get("line_points", ((0.0, 0.0), (0.0, 0.0))),
                state.get("profile_width", 1),
                x_label=state.get("x_label", "distance"),
                source_name=state.get("source_name", ""),
                analysis_metadata=state.get("analysis_metadata"),
            )
            window.restore_scale_state(state.get("scale"))
            if isinstance(state.get("curve_style"), dict):
                window.set_profile_curve_style_state("main", state["curve_style"])
            restore_title(window, state)
            self._restore_geometry_text(window, state.get("geometry"))
            window.graph_look.restore(state.get("graph_look"))
            self._restore_plot_range(window.plot_widget, state)
            window.show()
            window.raise_()
        state = states.get("line_slice")
        if isinstance(state, dict):
            window = self._ensure_line_slice_window()
            window.set_slice(
                state.get("distance", []),
                state.get("z_values", []),
                state.get("image", []),
                state.get("stack_name", ""),
                state.get("line_points", ((0.0, 0.0), (0.0, 0.0))),
                state.get("profile_width", 1),
                x_label=state.get("x_label", "distance"),
                y_label=state.get("y_label", "z"),
                source_name=state.get("source_name", ""),
                analysis_metadata=state.get("analysis_metadata"),
            )
            window.set_current_value(float(state.get("current_value", 0.0)))
            restore_title(window, state)
            self._restore_geometry_text(window, state.get("geometry"))
            window.graph_look.restore(state.get("graph_look"))
            self._restore_plot_range(window.plot, state)
            window.show()
            window.raise_()
        # They belong to the window they were measured in again.
        for name, window in (
            ("z_profile", self.z_profile_window),
            ("line_profile", self.line_profile_window),
            ("line_slice", self.line_slice_window),
        ):
            state = states.get(name)
            display = self._display_of_kept_profile(state) if isinstance(state, dict) else None
            if display is not None:
                self._link_graph_window(window, display)
        # A line profile of a line on the plane profile: its line goes back
        # on the plane window, so that it follows the plane profile again.
        state = states.get("line_profile")
        plane = self.line_slice_window
        if (
            isinstance(state, dict)
            and state.get("line_points")
            and plane is not None
            and plane._slice_image.size
            and self.line_profile_window is not None
            and str(((state.get("analysis_metadata") or {}).get("source") or {}).get("item_id", ""))
            == plane.item_id
        ):
            self._put_profile_line(plane, state["line_points"], state.get("profile_width", 1))
            self._link_graph_window(self.line_profile_window, plane)
        self._measure_restored_profiles(states)

    def _measure_restored_profiles(self, states: dict) -> None:
        """The profiles just put back show their images as they are now. One
        that a space hid when the experiment was saved had not followed its
        image any more: it came back with the values of before, and Save
        stored those. Only one whose line goes out of its image, as lines
        could until 1.81.7, stays as it was saved: measured now it would be cut
        (_line_on_image)."""
        for name, window, plot in (
            ("z_profile", self.z_profile_window, self.plot_z_profile),
            ("line_slice", self.line_slice_window, self.plot_line_slice),
            ("line_profile", self.line_profile_window, self.plot_line_profile),
        ):
            state = states.get(name)
            display = self._display_for_profile_window(window) if isinstance(state, dict) else None
            if display is None:
                continue
            if window is not self.z_profile_window:
                item = (
                    self._plane_profile_item_for_window(display) if display is self.line_slice_window
                    else self._target_for_id(display.item_id)[0]
                )
                part = line_in_image(item.stack.x_coords, item.stack.y_coords, *window._line_points)
                if part is None or not np.array_equal(part, window._line_points):
                    continue
            plane = window is self.line_slice_window
            kept = np.asarray(window._slice_image if plane else window._y)
            plot(show_errors=False, bring_to_front=False, source_display=display)
            now = np.asarray(window._slice_image if plane else window._y)
            if kept.shape == now.shape and np.allclose(kept, now, equal_nan=True):
                # Zoomed as it was: plotting shows the whole profile.
                self._restore_plot_range(window.plot if plane else window.plot_widget, state)

    def _plane_profile_used(self) -> None:
        self._last_measurement_surface = "plane"

    def _plane_profile_hidden(self) -> None:
        self._stop_plane_measurement()

    def _display_for_profile_window(
        self,
        window,
    ) -> StackDisplayWindow | InteractiveXMCDWindow | LineSliceWindow | None:
        display_id = str(getattr(window, "_source_display_id", "") or "")
        if display_id:
            if (
                self.line_slice_window is not None
                and display_id == self.line_slice_window.display_id
            ):
                return self.line_slice_window
            for candidate_id, candidate in self._all_stack_display_entries():
                if str(candidate_id) == display_id:
                    return candidate
            interactive = self._interactive_xmcd_windows.get(display_id)
            if interactive is not None:
                return interactive
        metadata = getattr(window, "_analysis_metadata", None)
        source_id = ""
        if isinstance(metadata, dict):
            source = metadata.get("source", {})
            if isinstance(source, dict):
                source_id = str(source.get("item_id", ""))
        if not source_id:
            source_id = str(
                getattr(window, "_source_display_item_id", "") or ""
            )
        if (
            source_id
            and self._active_stack_display_window is not None
            and self._active_stack_display_window.item_id == source_id
        ):
            return self._active_stack_display_window
        if source_id:
            display = self.stack_display_windows.get(source_id)
            if display is not None:
                return display
            for (
                _display_id,
                candidate,
            ) in self.additional_stack_display_windows.items():
                if candidate.item_id == source_id:
                    return candidate
            _item, interactive = self._target_for_id(source_id)
            if isinstance(interactive, InteractiveXMCDWindow):
                return interactive
        if (
            self.line_slice_window is not None
            and source_id == self.line_slice_window.item_id
        ):
            return self.line_slice_window
        return None

    @staticmethod
    def _profile_window_source_id(window) -> str:
        if window is None:
            return ""
        metadata = getattr(window, "_analysis_metadata", None)
        if isinstance(metadata, dict):
            source = metadata.get("source", {})
            if isinstance(source, dict):
                source_id = str(source.get("item_id", "") or "")
                if source_id:
                    return source_id
        return str(getattr(window, "_source_display_item_id", "") or "")

    def _close_live_profiles_for_closed_source(self, source_item_id: str) -> None:
        source_id = str(source_item_id)
        assignments = self._workplace_spaces_state()["assignments"]

        def close_window(key: str, window) -> None:
            if window is None:
                return
            if self._profile_window_source_id(window) != source_id:
                return
            assignments.pop(key, None)
            if window.isVisible():
                window.close()
            # Closed, also when a space hid it: the layout keeps it no more,
            # and the 1D operations let go of it.
            setattr(window, "_hidden_by_spaces_view", False)
            self._clear_1d_operations_target_if(window)
            window.set_own_title("")  # also when Spaces hides the window
            setattr(window, "_source_display_item_id", "")
            setattr(window, "_source_display_id", "")

        close_window("live_profile:z", self.z_profile_window)
        close_window("live_profile:t", self.t_profile_window)
        close_window("live_profile:line", self.line_profile_window)
        close_window("live_profile:plane", self.line_slice_window)

    def _line_used_by_another_profile(self, display, window) -> bool:
        """Whether a profile window other than ``window`` is still open
        (on screen, minimized or hidden by Spaces) on the line of
        ``display``: the line, plane and XPS profiles share an image's
        line."""
        others = [self.line_profile_window, self.line_slice_window]
        others.extend(self._iter_xps_profile_windows())
        for other in others:
            if other is None or other is window:
                continue
            try:
                still_open = self._keep_in_layout(other)
            except RuntimeError:  # deleted
                continue
            if still_open and self._display_for_profile_window(other) is display:
                return True
        return False

    def _clear_line_profile_overlay(self, window=None) -> None:
        profile_window = window or self.line_profile_window
        if profile_window is None:
            return
        display = self._display_for_profile_window(profile_window)
        if profile_window is self.line_profile_window and self._line_asked_in is not None:
            asked, self._line_asked_in = self._line_asked_in(), None
            if (
                asked is not None and asked is not display and not sip.isdeleted(asked)
                and asked.viewer.drawing_mode() == "line"
                and asked.item_id not in self._pending_profile_after_draw  # for another profile
            ):
                asked.viewer.clear_line_profile_roi()  # none is waited for now
        if display is None:
            return
        if self._line_used_by_another_profile(display, profile_window):
            # Another profile of this line is still open: the line stays.
            return
        display.viewer.clear_line_profile_roi()
        if display.item_id == self.active_window_id:
            with signals_blocked(self.processing.chk_line_roi):
                self.processing.chk_line_roi.setChecked(False)

    def _clear_z_profile_overlay(self) -> None:
        profile_window = self.z_profile_window
        if profile_window is None:
            return
        display = self._display_for_profile_window(profile_window)
        if display is None:
            return
        display.viewer.clear_area_selection()
        if display.item_id == self.active_window_id:
            for checkbox in (
                self.processing.chk_profile_roi,
                self.processing.chk_operations_roi,
                self.processing.chk_alignment_roi,
            ):
                with signals_blocked(checkbox):
                    checkbox.setChecked(False)

    def _set_z_profile_source_frame(self, index: int) -> None:
        profile_window = self.z_profile_window
        if profile_window is None:
            return
        display = self._display_for_profile_window(profile_window)
        if display is None or not isinstance(display, StackDisplayWindow):
            return
        frame_index = max(0, min(int(index), display.stack.n_images - 1))
        display.set_frame(frame_index)

    def _arm_profile_drawing(
        self,
        display,
        mode: str,
        pending_kind: str,
        message: str,
    ) -> None:
        mode_key = str(mode).strip().lower()
        self._give_up_waiting_background(display.item_id)
        self._pending_profile_after_draw[str(display.item_id)] = str(
            pending_kind
        )
        self.processing.select_draw_mode(mode_key, emit=False)
        display.viewer.start_drawing(mode_key)
        if mode_key == "line":
            display.set_line_width(self.line_profile_width)
            display.viewer.set_line_endpoint_labels_visible(True)
        display.raise_()
        display.activateWindow()
        self._focus_display_viewport(display)
        self.notify(message)

    @staticmethod
    def _focus_display_viewport(display) -> None:
        viewer = getattr(display, "viewer", None)
        viewport_getter = getattr(viewer, "viewport", None)
        if callable(viewport_getter):
            viewport_getter().setFocus()
            return
        graphics = getattr(display, "graphics", None)
        graphics_viewport = getattr(graphics, "viewport", None)
        if callable(graphics_viewport):
            graphics_viewport().setFocus()
            return
        if viewer is not None:
            viewer.setFocus()

    def _clear_profile_draw_selection_if_idle(self, display=None) -> None:
        viewer = getattr(display, "viewer", None)
        if viewer is not None and (
            bool(getattr(viewer, "_draw_drag_active", False))
            or bool(getattr(viewer, "_line_drag_active", False))
            or bool(getattr(viewer, "_line_draw_mode", False))
            or viewer.drawing_mode() is not None
        ):
            return
        self.processing.select_draw_mode("", emit=False)

    def _ensure_z_profile_window(self) -> ZProfileWindow:
        if self.z_profile_window is None:
            self.z_profile_window = ZProfileWindow(self)
            self.z_profile_window.find_errors_in(lambda: self.experiment)
            self._connect_process_menu(self.z_profile_window)
            self.z_profile_window.save_requested.connect(
                self.save_z_profile
            )
            self.z_profile_window.comparison_requested.connect(
                lambda: self._compare_asked(self.z_profile_window, self.update_z_profile_comparison)
            )
            self.z_profile_window.save_parameters_requested.connect(
                self.save_z_profile_parameters
            )
            self.z_profile_window.restore_parameters_requested.connect(
                self.restore_z_profile_parameters
            )
            self.z_profile_window.operation_result_requested.connect(
                lambda x, y, name, details: self._save_profile_operation(
                    self.z_profile_window,
                    "z",
                    x,
                    y,
                    name,
                    details,
                )
            )
            self.z_profile_window.profiles_dropped.connect(
                lambda item_ids: self._add_dropped_profiles(
                    self.z_profile_window,
                    item_ids,
                )
            )
            self.z_profile_window.hidden.connect(
                self._clear_z_profile_overlay
            )
            self.z_profile_window.hidden.connect(
                lambda: self._clear_1d_operations_target_if(
                    self.z_profile_window
                )
            )
            self.z_profile_window.layer_change_requested.connect(
                self._set_z_profile_source_frame
            )
            self._place_window_on_available_screen(
                self.z_profile_window,
                force=True,
            )
        return self.z_profile_window

    def _ensure_line_profile_window(self) -> LineProfileWindow:
        if self.line_profile_window is None:
            self.line_profile_window = LineProfileWindow(self)
            self.line_profile_window.find_errors_in(lambda: self.experiment)
            self._connect_point_trace(self.line_profile_window)
            self._connect_process_menu(self.line_profile_window)
            self.line_profile_window.profile_width_changed.connect(
                lambda width: self._on_line_profile_width_changed(
                    width,
                    profile_window=self.line_profile_window,
                )
            )
            self.line_profile_window.save_requested.connect(
                self.save_line_profile
            )
            self.line_profile_window.comparison_requested.connect(
                lambda: self._compare_asked(self.line_profile_window, self.update_line_profile_comparison)
            )
            self.line_profile_window.save_parameters_requested.connect(
                self.save_line_profile_parameters
            )
            self.line_profile_window.restore_parameters_requested.connect(
                self.restore_line_profile_parameters
            )
            self.line_profile_window.reverse_requested.connect(
                lambda: self.reverse_line_profile_direction(
                    self.line_profile_window
                )
            )
            self.line_profile_window.operation_result_requested.connect(
                lambda x, y, name, details: self._save_profile_operation(
                    self.line_profile_window,
                    "line",
                    x,
                    y,
                    name,
                    details,
                )
            )
            self.line_profile_window.profiles_dropped.connect(
                lambda item_ids: self._add_dropped_profiles(
                    self.line_profile_window,
                    item_ids,
                )
            )
            self.line_profile_window.hidden.connect(
                lambda: self._clear_line_profile_overlay(
                    self.line_profile_window
                )
            )
            self.line_profile_window.hidden.connect(
                lambda: self._clear_1d_operations_target_if(
                    self.line_profile_window
                )
            )
            self._place_window_on_available_screen(
                self.line_profile_window,
                force=True,
            )
        return self.line_profile_window

    def _ensure_line_slice_window(self) -> LineSliceWindow:
        if self.line_slice_window is None:
            self.line_slice_window = LineSliceWindow(self)
            self._connect_point_trace(self.line_slice_window)
            self.line_slice_window.set_histogram_shortcut(
                self._effective_command_shortcuts().get("range_panel", "R")
            )
            self.line_slice_window.profile_width_changed.connect(
                lambda width: self._on_line_profile_width_changed(
                    width,
                    profile_window=self.line_slice_window,
                )
            )
            self.line_slice_window.save_requested.connect(
                self.save_plane_profile
            )
            self.line_slice_window.activated.connect(self._plane_profile_used)
            self.line_slice_window.reverse_requested.connect(
                lambda: self.reverse_line_profile_direction(
                    self.line_slice_window
                )
            )
            self.line_slice_window.line_roi_changed.connect(
                self._on_plane_profile_line_changed
            )
            self.line_slice_window.line_roi_finished.connect(
                self._on_plane_profile_line_finished
            )
            self.line_slice_window.hidden.connect(
                lambda: self._clear_line_profile_overlay(
                    self.line_slice_window
                )
            )
            self.line_slice_window.hidden.connect(self._plane_profile_hidden)
            self._place_window_on_available_screen(
                self.line_slice_window,
                force=True,
            )
        return self.line_slice_window

    def save_z_profile_parameters(self) -> None:
        window = self.z_profile_window
        display = self._display_for_profile_window(window) if window is not None else None
        if display is None or window._roi is None:
            return
        self._saved_z_profile_parameters = {
            "source_id": display.item_id,
            # The area as drawn: a circle came back as its bounding rectangle.
            "geometry": deepcopy(window.selection_geometry())
            or {"type": "rectangle", "bounds": tuple(float(value) for value in window._roi)},
            "axis_units": self._place_units(window),
            "statistic": str(
                self.processing.cmb_zprofile_stat.currentData() or "mean"
            ),
            "frame_index": int(display.current_index),
        }
        self.statusBar().showMessage("Saved z-profile parameters.")

    def _active_display_for_presets(self, params: dict | None):
        """The active image window, for Presets > Restore saved parameters
        (None without one, or when nothing was saved); on the image they were
        saved from, with the layer it showed."""
        context = (
            self._active_context(show_message=True, complex_ok=True) if params else None
        )
        if context is None:
            return None
        item, display = context
        if item.item_id == params["source_id"] and isinstance(display, StackDisplayWindow):
            display.slider.setValue(int(params["frame_index"]))
        return display

    def _preset_place(self, convert, place, params: dict, display):
        """A saved area or line (``convert``: geometry_in_units or
        points_in_units) on the image of ``display``; None, said in the
        status bar, where its units cannot be converted into the image's."""
        item, _window = self._target_for_id(display.item_id)
        try:
            return convert(place, params.get("axis_units"), item.stack)
        except ValueError as exc:
            self.notify(f"Saved parameters not restored on {item.name}: {exc}.")
            return None

    def _say_restored(self, text: str, params: dict, display, *more: str) -> None:
        item, _window = self._target_for_id(display.item_id)
        notes = [note for note in (missing_place_unit(params.get("axis_units"), item.stack), *more) if note]
        self.statusBar().showMessage(f"{text} {item.name}: {'; '.join(notes)}." if notes else text)

    def restore_z_profile_parameters(self) -> None:
        params = self._saved_z_profile_parameters
        display = self._active_display_for_presets(params)
        if display is None:
            return
        geometry = self._preset_place(geometry_in_units, params["geometry"], params, display)
        if geometry is None:
            return
        item, _window = self._target_for_id(display.item_id)
        if not area_mask(geometry, item.stack.x_coords, item.stack.y_coords).any():
            self.notify(f"Saved parameters not restored on {item.name}: their area is off this image.")
            return
        display.viewer.set_selection_geometry(geometry)
        index = self.processing.cmb_zprofile_stat.findData(
            params.get("statistic", "mean")
        )
        if index >= 0:
            self.processing.cmb_zprofile_stat.setCurrentIndex(index)
        self.plot_z_profile(show_errors=False)
        self._say_restored("Restored z-profile parameters.", params, display)

    def save_line_profile_parameters(self) -> None:
        window = self.line_profile_window
        display = self._display_for_profile_window(window) if window is not None else None
        if display is None or window._line_points is None:
            return
        if isinstance(display, LineSliceWindow):
            self.notify("Presets keep lines on an image: this one is on a plane profile.")
            return
        start_xy, end_xy = window._line_points
        self._saved_line_profile_parameters = {
            "source_id": display.item_id,
            "line_points": (
                tuple(float(value) for value in start_xy),
                tuple(float(value) for value in end_xy),
            ),
            "axis_units": self._place_units(window),
            "profile_width": int(window._profile_width),
            # Its width on an image with other pixels.
            "strip_sides": self._strip_sides_of(window),
            "frame_index": int(display.current_index),
        }
        self.statusBar().showMessage("Saved line-profile parameters.")

    def restore_line_profile_parameters(self) -> None:
        params = self._saved_line_profile_parameters
        display = self._active_display_for_presets(params)
        if display is None:
            return
        points = self._preset_place(
            points_in_units, [*params["line_points"], *params["strip_sides"]], params, display
        )
        if points is None:
            return
        line_points, sides = points[:2], points[2:]
        placed = self._preset_line(line_points, display)
        if placed is None:
            return
        line_on_image, note = placed
        width = saved_width = int(params["profile_width"])
        if sides:
            item, _window = self._target_for_id(display.item_id)
            width = strip_width_px(item.stack, line_points, sides)
        self.line_profile_width = width
        self._put_profile_line(display, line_on_image, self.line_profile_width)
        # The plane profile along the line of the image too: it stayed on the
        # line before when that was hidden (Draw > Circle).
        self._replot_live_profiles({display.item_id})
        self.plot_line_profile(show_errors=False, source_display=display)
        self._say_restored(
            "Restored line-profile parameters.", params, display, note,
            f"for its pixel size width {width} px (saved: {saved_width})" if width != saved_width else "",
        )

    def _z_profile_for_window(self, item_id: str, window=None) -> None:
        """Z-profile of the selection in one image window (region menus)."""
        if self.experiment.get(item_id) is None:
            return
        if self.active_window_id != item_id or (
            window is not None and window is not self._active_stack_display_window
        ):
            self._set_active_window(item_id, window)
        self.plot_z_profile()

    def _profile_line(self, display, window, item, *, follows: bool):
        """The line (start, end) a profile is measured along: the one on the
        image or, for an open profile that ``follows`` its image, the one that
        Draw > Circle hid there, else the one it was measured along (another
        line begun takes the image's away: the profile kept the layer and the
        values of then). None without any."""
        viewer = display.viewer
        hidden = follows and viewer is not display and viewer.line_profile_is_defined()
        if viewer.has_line_profile_roi() or hidden:  # a plane profile is its own viewer
            return viewer.get_line_profile_points()
        return window._line_points if follows and self._follows(window, item) else None

    # Whether an image has its new axes, and its line not yet
    # (_windows_to_new_axes: profiles measured then are measured again).
    _lines_to_follow = False

    def _line_on_image(self, display, window, line, item: ExperimentItem):
        """The part of ``line`` on the image it is measured on: of one drawn
        on another image, or before a crop, the rest had points without a
        value. The line drawn becomes that part. None where nothing of it is
        on the image; ``window``, the profile along it, shows no curve then."""
        if self._lines_to_follow:
            return line
        part = line_in_image(item.stack.x_coords, item.stack.y_coords, *line)
        if part is None:
            self._no_profile(window, item, f"The line is off {item.name}: no profile.")
            return None
        if np.array_equal(part, line):
            return line
        viewer = display.viewer
        if viewer.line_profile_is_defined():
            with signals_blocked(viewer.line_roi):
                viewer._set_line_roi_points(*(QPointF(*end) for end in part))
            viewer.line_roi.isMoving = False  # a drag would go on from where the line was
            self._on_display_line_changed(display.item_id)  # the other profiles along it
        self.statusBar().showMessage(f"The line went out of {item.name}: it ends at the edge now.")
        return part

    def _no_profile(self, window, item: ExperimentItem, text: str) -> None:
        """There is no profile of ``item`` along its line, for the reason
        ``text``: ``window`` does not go on showing the one of before."""
        follows = self._follows(window, item)
        if follows and window.info_label.text() == text:
            return  # once, not at every layer
        self.statusBar().showMessage(text)
        if not follows:
            return
        if window is self.line_slice_window:
            along = self.line_profile_window
            if along is not None and self._display_for_profile_window(along) is window:
                self._no_profile(along, self._plane_profile_item_for_window(window), text)
            window.clear_profile()
        else:
            window.forget_curve()
            if isinstance(window, XPSProfileWindow):
                self.update_xps_profile_comparison(window)
            else:
                self.update_line_profile_comparison()
            self._refresh_1d_operations_target(window)
        window.info_label.setText(text)

    def _preset_line(self, line_points, display):
        """The line of saved parameters on the image of ``display``, and a
        word where it is cut there; None, said, where it is off the image."""
        item, _window = self._target_for_id(display.item_id)
        part = line_in_image(item.stack.x_coords, item.stack.y_coords, *line_points)
        if part is None:
            self.notify(f"Saved parameters not restored on {item.name}: their line is off this image.")
            return None
        return part, "" if np.array_equal(part, line_points) else "the line went out of this image and ends at its edge"

    @staticmethod
    def _profile_area(display, window, item: ExperimentItem):
        """The area of a z or t profile and its pixels: the one on the image
        or, for ``window``, an open profile that follows its image, the one
        it was measured on (a line drawn takes the area off the image: the
        profile kept the values of then, and saved them). (None, None)
        without any."""
        viewer = display.viewer
        if viewer.active_selection_type() in {"point", "rectangle", "circle", "ellipse", "polygon"}:
            return viewer.selection_geometry(), viewer.selection_mask()
        geometry = window.selection_geometry() if window is not None else None
        if geometry is None:
            return None, None
        return geometry, area_mask(geometry, item.stack.x_coords, item.stack.y_coords)

    @staticmethod
    def _chunk_details(item: ExperimentItem) -> dict:
        """Which chunk of 4D data a profile is of, for its record."""
        if not item.is_4d:
            return {}
        chunk = item.current_chunk
        return {"chunk": chunk, "chunk_value": item.full_stack.t_value(chunk)}

    def _live_profiles_follow_layer(self, item_id: str) -> None:
        """An image window of ``item_id`` shows another layer: the profiles
        made from it follow, in front or not (it may be linked to the window
        stepped), and those of other images stay. The Z and the plane profile
        mark the layer; the others are of it. All are of the part of complex
        data that the window shows (Show as)."""
        self._profiles_follow_layer = True
        try:
            self._step_live_profiles(item_id)
        finally:
            self._profiles_follow_layer = False
        item = self.experiment.get(item_id)
        if item is not None and item.stack is not None and np.iscomplexobj(item.stack.data):
            # Compared with a real image's profile, it is of the part shown too.
            self._refresh_profile_comparisons({item_id})

    def _profile_drawn(self, window) -> None:
        """The 1D tools take the curve just drawn; one that only followed the
        layer does not take the place of the curve they are on."""
        if self._profiles_follow_layer and self._one_d_operations_target is not None:
            self._refresh_1d_operations_target(window)
        else:
            self._set_1d_operations_target(window)

    def _step_live_profiles(self, item_id: str) -> None:
        for window in (
            self.z_profile_window,
            self.line_slice_window,
            self.t_profile_window,
            self.line_profile_window,
            self._xps_profile_window_for_source(item_id),
        ):
            if window is None or not window.isVisible():
                continue
            display = self._display_for_profile_window(window)
            if display is None or display.item_id != item_id:
                continue  # a line on the plane profile crosses the layers
            index = int(display.current_index)
            quietly = dict(show_errors=False, bring_to_front=False, source_display=display)
            if window in (self.z_profile_window, self.line_slice_window):
                measured = ((window._analysis_metadata or {}).get("parameters") or {}).get("complex_part")
                part = self._part_details(self.experiment.get(item_id), display).get("complex_part")
                if measured != part:  # they stayed of the part shown before
                    plot = self.plot_z_profile if window is self.z_profile_window else self.plot_line_slice
                    plot(**quietly)
            if window is self.z_profile_window:
                window.set_current_frame(index, raw_value=display.stack.z_value(index))
            elif window is self.line_slice_window:
                window.set_current_layer(index)
            elif window is self.t_profile_window:
                self.plot_t_profile(**quietly)
            elif window is self.line_profile_window:
                self.plot_line_profile(**quietly)
            else:
                self._xps_energies_follow_layer(window, self.experiment.get(item_id), index)
                self.plot_xps_profile(window=window, **quietly)

    def _replot_live_profiles(self, item_ids: set[str]) -> None:
        """The open profiles of datasets whose values, axes or name changed
        in place (processing, Restore from backup, Set scaling, Rename, the
        console): they kept the old ones, and Save stored those. So do the
        Compare curves and the saved profiles' overviews of such datasets."""
        target = self._one_d_operations_target
        for window, plot in (
            (self.z_profile_window, self.plot_z_profile),
            (self.t_profile_window, self.plot_t_profile),
            (self.line_profile_window, self.plot_line_profile),
            (self.line_slice_window, self.plot_line_slice),
            *(
                (xps, partial(self.plot_xps_profile, window=xps))
                for xps in self._iter_xps_profile_windows()
            ),
        ):
            if (
                window is not None
                and window.isVisible()
                and self._profile_window_source_id(window) in item_ids
            ):
                display = self._display_for_profile_window(window)
                item = self.experiment.get(self._profile_window_source_id(window))
                source = (window._analysis_metadata or {}).get("source") or {}
                if item is not None:
                    source["name"] = item.name  # a dataset renamed keeps its scale
                    window._source_name = item.original_stack.name  # for Save
                if display is not None:
                    plot(show_errors=False, bring_to_front=False, source_display=display)
        if target is not self._one_d_operations_target:
            self._set_1d_operations_target(target)
        elif isinstance(target, XPSProfileWindow) and not target._y.size:
            self._refresh_1d_operations_target()  # not plotted yet: its name
        self._refresh_profile_comparisons(item_ids)
        self._refresh_profile_overviews(item_ids)

    def _follows(self, window, item: ExperimentItem) -> bool:
        """Whether an open profile is of ``item``. When the area of a z or t
        profile goes off the image (moved there, or by Rotate axes) it gets
        no values, NaN, as the profile of a line there: it showed, and saved,
        the old curve."""
        return (
            window is not None
            and self._keep_in_layout(window)
            and self._profile_window_source_id(window) == item.item_id
        )

    def _say_area_off_image(self, window, name: str) -> None:
        if np.isfinite(window._y).any():  # once, not at every move
            self.statusBar().showMessage(f"The area of the {name} is off the image.")

    def plot_z_profile(
        self,
        *,
        show_errors: bool = True,
        bring_to_front: bool = True,
        source_display: StackDisplayWindow | InteractiveXMCDWindow | None = None,
    ) -> None:
        if source_display is None:
            # Complex data: the part the window shows (its name says which).
            context = self._active_context(show_message=show_errors, complex_ok=True)
            if context is None:
                return
            item, display = context
        else:
            display = source_display
            item = (
                self.experiment.get(display.item_id)
                or self._interactive_xmcd_items.get(display.item_id)
            )
            if item is None or item.stack is None:
                return
        follower = self.z_profile_window
        if show_errors or not self._follows(follower, item):
            follower = None
        geometry, mask = self._profile_area(display, follower, item)
        if geometry is None:
            if show_errors:
                self._arm_profile_drawing(
                    display,
                    "rectangle",
                    "z",
                    "Draw a rectangle in the active image window, then "
                    "the z-profile will be plotted.",
                )
            return
        try:
            if not (np.any(mask) or follower is not None):
                raise ValueError("The active selection contains no pixels.")
            if not np.any(mask):
                self._say_area_off_image(self.z_profile_window, "z-profile")
            shown = self._values_stack(item, display)
            mode = str(
                self.processing.cmb_zprofile_stat.currentData() or "mean"
            )
            period = angle_period(shown) if mode == "mean" else None
            if mode == "mean":
                profile = area_profile(shown.data, mask, "mean", period=period)
                y_label = "Mean value"
                title = "Mean value vs z"
                statistic = "mean value"
                export_name = "mean_value"
            else:
                profile = area_profile(shown.data, mask, "sum")
                y_label = "Summed ROI intensity"
                title = "Summed ROI intensity vs z"
                statistic = "summed intensity"
                note = uneven_sum_note(pixels_of_layers(shown.data, mask))
                if note:
                    statistic += f" ({note})"
                export_name = "summed_roi_intensity"
            geometry_metadata, roi_phys = self._selection_metadata(item, geometry, mask)
        except Exception as exc:
            logger.log(logging.ERROR if show_errors else logging.DEBUG, "Z profile failed", exc_info=True)
            if show_errors:
                QMessageBox.critical(self, "Z profile error", str(exc))
            return
        profile_window = self._ensure_z_profile_window()
        metadata = analysis_metadata(
            "z_profile",
            item,
            geometry_metadata,
            data_browser_path=self.experiment.item_path(item.item_id),
            parameters={
                "statistic": mode,
                "statistic_label": statistic,
                **period_record(period),
                **self._chunk_details(item),
                **self._part_details(item, display),
            },
            result={
                "x_label": item.stack.axis_label("z"),
                "y_label": y_label,
                "data_name": export_name,
                "z_axis_attrs": dict(
                    item.stack.data_array.coords["z"].attrs
                ),
            },
        )
        name = self._part_name(item, display)
        shown = follower is not None and _shows_already(
            follower, name, profile, item.stack.z_coords, metadata
        )
        if not shown:
            profile_window.set_profile(
                profile,
                item.stack.z_coords,
                roi_phys,
                name,
                x_label=item.stack.axis_label("z"),
                y_label=y_label,
                title=title,
                statistic_text=statistic,
                export_column_name=export_name,
                source_name=item.original_stack.name,
                analysis_metadata=metadata,
            )
        profile_window.set_current_frame(
            display.current_index,
            raw_value=item.stack.z_value(display.current_index),
        )
        profile_window._selection_geometry = geometry
        # First: Compare takes the part of complex data that this image shows
        # (it took that of the image the window was on before).
        self._link_graph_window(profile_window, display)
        self.update_z_profile_comparison()
        if not shown or self._one_d_operations_target is None:
            # (Shown already, at a click on its image: the 1D tools stay on
            # the curve they are on.)
            self._profile_drawn(profile_window)
        if bring_to_front:
            self._show_graph_linked_window(profile_window, display)
        else:
            self._link_graph_window(profile_window, display)
        self._clear_profile_draw_selection_if_idle(display)

    @staticmethod
    def _window_profile_width(window) -> int:
        """The profile width set in one profile window (no window yet: the
        one a new window starts with)."""
        if window is None:
            return plot_defaults().line_profile_width
        spin = getattr(window, "spin_profile_width", None)
        try:
            return max(1, int(spin.value())) if spin is not None else 1
        except RuntimeError:  # window already deleted
            return 1

    @staticmethod
    def _set_window_profile_width(window, width: int) -> None:
        spin = getattr(window, "spin_profile_width", None) if window else None
        if spin is None:
            return
        with signals_blocked(spin):
            # That of saved settings on an image with more pixels can be wider
            # than what is typed.
            spin.setMaximum(max(spin.maximum(), int(width)))
            spin.setValue(max(1, int(width)))

    def _set_new_profile_width(self, width: int) -> None:
        """Preferences > Plots > Line profile width, for the next line, plane
        and XPS profiles. A closed window is kept and shows the next one; an
        open one keeps its width until it is closed."""
        self._pending_line_profile_width = width
        for window in (
            self.line_profile_window,
            self.line_slice_window,
            *self._iter_xps_profile_windows(),
        ):
            if window is None:
                continue
            if window.isVisible() or getattr(window, "_hidden_by_spaces_view", False):
                window.width_when_closed = width
            else:
                self._set_window_profile_width(window, width)

    @property
    def line_profile_width(self) -> int:
        """Width of the line-profile window; not shared with other windows."""
        window = getattr(self, "line_profile_window", None)
        if window is not None:
            return self._window_profile_width(window)
        return int(getattr(self, "_pending_line_profile_width", 1))

    @line_profile_width.setter
    def line_profile_width(self, width: int) -> None:
        width = max(1, int(width))
        window = getattr(self, "line_profile_window", None)
        if window is not None:
            self._set_window_profile_width(window, width)
        else:
            self._pending_line_profile_width = width

    def _on_line_profile_width_changed(
        self,
        width: int,
        *,
        profile_window=None,
    ) -> None:
        """Apply a profile-width change to that profile window only.

        Each profile window (line, XPS, plane) keeps its own width; it is
        not shared with other windows or used as a default for new ones.
        """
        width = max(1, int(width))
        display = (
            self._display_for_profile_window(profile_window)
            if profile_window is not None
            else None
        )
        if display is None:
            context = self._active_context(show_message=False, complex_ok=True)
            if context is None:
                return
            _, display = context
        display.set_line_width(width)
        if isinstance(profile_window, XPSProfileWindow):
            if profile_window.isVisible():
                self.plot_xps_profile(
                    window=profile_window,
                    show_errors=False,
                    bring_to_front=False,
                    source_display=display,
                )
            return
        if (
            profile_window is not None
            and profile_window is self.line_slice_window
        ):
            if self.line_slice_window.isVisible():
                slice_geometry = QRect(self.line_slice_window.geometry())
                self.plot_line_slice(
                    show_errors=False,
                    bring_to_front=False,
                    source_display=display,
                    restore_geometry=slice_geometry,
                )
            return
        if (
            self.line_profile_window is not None
            and self.line_profile_window.isVisible()
        ):
            line_geometry = (
                QRect(self.line_profile_window.geometry())
                if profile_window is self.line_profile_window
                else None
            )
            self.plot_line_profile(
                show_errors=False,
                bring_to_front=profile_window is not self.line_profile_window
                and not isinstance(display, LineSliceWindow),
                source_display=display,
                restore_geometry=line_geometry,
            )

    def reverse_line_profile_direction(self, window=None) -> None:
        display = (
            self._display_for_profile_window(window)
            if window is not None
            else None
        )
        if display is None:
            context = self._active_context(show_message=False, complex_ok=True)
            display = context[1] if context is not None else None
        line = None if display is None else self._profile_line(display, window, display, follows=True)
        if line is None:
            return
        restore_geometry = None
        if window is not None and callable(
            getattr(window, "take_quiet_action_geometry", None)
        ):
            restore_geometry = window.take_quiet_action_geometry()
        elif window is not None and window.isVisible():
            restore_geometry = QRect(window.geometry())
        start_xy, end_xy = line
        self._move_profile_line(display, window, (end_xy, start_xy), restore_geometry)

    def _move_profile_line(
        self, display, window, line, restore_geometry: QRect | None = None, *, typed: bool = False
    ) -> None:
        """Put the line of a profile elsewhere on its image (Reverse, or its
        ends typed): the profiles along it follow, as when it is dragged."""
        if not isinstance(display, LineSliceWindow):
            # First: the other profiles along the line follow the active image.
            self._set_active_window(display.item_id, display)
        viewer = display.viewer
        shown = viewer.has_line_profile_roi()
        if shown or viewer.line_profile_is_defined():
            viewer._set_line_roi_points(*(QPointF(*end) for end in line), typed=typed)
        if shown:
            viewer.set_line_profile_defined(True)
        else:  # hidden (Draw > Circle), it tells nobody; given up, it is the profile's own
            window._line_points = tuple(line)
            self._on_display_line_changed(display.item_id)
        if isinstance(window, XPSProfileWindow):
            self.plot_xps_profile(
                window=window,
                show_errors=False,
                bring_to_front=False,
                source_display=display,
            )
        elif window is self.line_slice_window:
            self.plot_line_slice(
                show_errors=False,
                bring_to_front=False,
                source_display=display,
                restore_geometry=restore_geometry,
            )
        else:
            self.plot_line_profile(
                show_errors=False,
                bring_to_front=False,
                source_display=display,
                restore_geometry=restore_geometry,
            )

    def _show_places(self, window, display) -> None:
        """The ends of the line, or the middle of the area, of a profile in
        the fields over its graph, in the numbers of the image's axes."""
        row = getattr(window, "places", None)
        if row is None:
            return
        if isinstance(window, ZProfileWindow):
            area = window.selection_geometry()
            places = [] if area is None else [area_middle(area)]
        else:
            places = window._line_points or []
        if isinstance(display, LineSliceWindow):
            names, units = zip(*map(label_parts, (display._x_label, display._y_label)))
        else:
            item = self.experiment.get(display.item_id) or self._interactive_xmcd_items.get(display.item_id)
            if item is None or item.stack is None:
                return
            names = [label_parts(item.stack.axis_label(axis))[0] for axis in "xy"]
            units = [item.stack.axis_units(axis) for axis in "xy"]
        row.move_to = partial(self._move_to_typed, window)
        row.show_places(places, display.viewer._axes(), short_names(*names), unit_of_places(*units))

    def _move_to_typed(self, window, places) -> bool:
        """The line or area of a profile goes where it was typed, as if it was
        dragged there: a number outside the image becomes that of the edge,
        and this is said. False: it stays, and why is said."""
        display = self._display_for_profile_window(window)
        if display is None:
            return False
        row, axes = window.places, display.viewer._axes()
        ends_at = "the line ends at" if row.of == "line" else "the middle is at"
        said, inside = [], []
        for place, before in zip(places, row.places):
            kept = place_on_image(*axes, *place)
            # (A number that was not typed stays: a line may begin half a pixel farther out.)
            inside.append(tuple(now if typed != old else old for now, typed, old in zip(kept, place, before)))
            for name, coords, typed, now in zip(row.names, axes, place, inside[-1]):
                typed, now, low, high = (place_text(value, coords) for value in (typed, now, *image_reach(coords)))
                if typed != now:
                    said.append(f"{name} = {typed} is outside the image ({low} to {high}): {ends_at} {now}.")
        if row.of == "line":
            start, end = (tuple(map(place_text, place, axes)) for place in inside)
            if start == end:
                row.say(NO_LINE_LENGTH)
                return False
            self._move_profile_line(display, window, tuple(inside), typed=True)
        else:
            self._move_profile_area(display, window, inside[0])
        if said:
            row.say(" ".join(said))
        return True

    def _move_profile_area(self, display, window, middle) -> None:
        self._set_active_window(display.item_id, display)  # the profiles of an area follow the active image
        viewer = display.viewer
        shown = viewer.has_area_selection()
        area = viewer.selection_geometry() if shown else window.selection_geometry()
        by = [new - old for new, old in zip(middle, area_middle(area))]
        if shown:
            viewer.move_area_selection(*by)
        else:  # a line that was drawn took it off the image: it is the profile's own
            window._selection_geometry = moved_area(area, *by)
        self.plot_z_profile(show_errors=False, bring_to_front=False, source_display=display)

    def _plane_profile_item_for_window(
        self,
        window: LineSliceWindow,
    ) -> ExperimentItem:
        metadata = (
            deepcopy(window._analysis_metadata)
            if isinstance(window._analysis_metadata, dict)
            else {}
        )
        result = metadata.get("result", {}) if isinstance(metadata, dict) else {}
        source = metadata.get("source", {}) if isinstance(metadata, dict) else {}
        if not isinstance(result, dict):
            result = {}
        if not isinstance(source, dict):
            source = {}
        distance_attrs = dict(
            result.get("distance_axis_attrs") or {"long_name": "distance"}
        )
        z_attrs = dict(result.get("z_axis_attrs") or {"long_name": "z"})
        source_name = (
            window._source_name
            or window._stack_name
            or source.get("name")
            or "plane_profile"
        )
        stack = plane_profile_stack(
            window._distance,
            window._z_values,
            window._slice_image,
            name=f"{source_name}_plane",
            source_path=source.get("system_path") or source.get("source_path"),
            metadata=metadata,
            distance_attrs=distance_attrs,
            z_attrs=z_attrs,
        )
        return ExperimentItem(
            item_id=window.item_id,
            name=f"{source_name} plane profile",
            stack=stack,
            original_stack=stack.copy(deep=True),
            kind="plane profile preview",
        )

    @staticmethod
    def _distance_axis_attrs(item: ExperimentItem, start_xy=None, end_xy=None) -> dict:
        return {"long_name": "distance", "units": item.stack.distance_units(start_xy, end_xy)}

    def _plot_line_profile_from_plane_profile(
        self,
        display: LineSliceWindow,
        *,
        show_errors: bool = True,
        bring_to_front: bool = True,
        restore_geometry: QRect | None = None,
    ) -> None:
        if display._slice_image.size == 0:
            if show_errors:
                QMessageBox.information(
                    self,
                    "No plane profile",
                    "Create a plane profile before drawing a line profile in it.",
                )
            return
        line = self._profile_line(display, self.line_profile_window, display, follows=not show_errors)
        if line is None:
            if show_errors:
                self._arm_profile_drawing(
                    display,
                    "line",
                    "line",
                    "Draw a line ROI in the active plane profile, then "
                    "the line profile will be plotted.",
                )
            return
        width = int(self.line_profile_width)
        display.set_line_width(width)
        display.viewer.set_line_endpoint_labels_visible(True)
        try:
            item = self._plane_profile_item_for_window(display)
            line = self._line_on_image(display, self.line_profile_window, line, item)
            if line is None:
                return
            sample = sample_line_profile_from_surface(
                item.stack,
                display,
                width_px=width,
                line=line,
            )
        except Exception as exc:
            logger.log(logging.ERROR if show_errors else logging.DEBUG, "Line profile failed", exc_info=True)
            if show_errors:
                QMessageBox.critical(self, "Line profile error", str(exc))
            return
        source_metadata_value = (
            display._analysis_metadata.get("source", {})
            if isinstance(display._analysis_metadata, dict)
            else {}
        )
        parent_path = (
            str(source_metadata_value.get("data_browser_path", ""))
            if isinstance(source_metadata_value, dict)
            else ""
        )
        plane_parameters = (display._analysis_metadata or {}).get("parameters") or {}
        metadata = analysis_metadata(
            "line_profile",
            item,
            line_roi_metadata(
                item,
                sample.start_xy,
                sample.end_xy,
                sample.start_px,
                sample.end_px,
                width,
            ),
            data_browser_path=(
                f"{parent_path} / live plane profile"
                if parent_path
                else display.usual_title
            ),
            parameters={
                "frame_index": 0,
                "frame_value": item.stack.z_value(0),
                **{
                    key: plane_parameters[key]
                    for key in ("chunk", "chunk_value")
                    if key in plane_parameters
                },
                **sampling_record(sample.angle_period),
                "source_analysis": "plane_profile",
            },
            result={
                "x_label": item.stack.distance_label(sample.start_xy, sample.end_xy),
                "y_label": "Signal",
                "distance_axis_attrs": self._distance_axis_attrs(item, sample.start_xy, sample.end_xy),
                "frame_axis_attrs": dict(
                    item.stack.data_array.coords["z"].attrs
                ),
            },
        )
        profile_window = self._ensure_line_profile_window()
        quiet_update = (
            not bring_to_front
            or bool(display._line_draw_mode)
            or bool(display._line_drag_active)
        )
        preserve_geometry = (
            quiet_update
            and profile_window.isVisible()
            and not bool(display._line_draw_mode)
            and not bool(display._line_drag_active)
        )
        previous_geometry = (
            QRect(restore_geometry)
            if restore_geometry is not None
            else QRect(profile_window.geometry())
            if preserve_geometry
            else None
        )
        profile_window.set_profile(
            sample.distance,
            sample.profile,
            frame_value=item.stack.z_value(0),
            stack_name=item.name,
            line_points=(sample.start_xy, sample.end_xy),
            profile_width=width,
            x_label=item.stack.distance_label(sample.start_xy, sample.end_xy),
            source_name=display._source_name or display.usual_title,
            analysis_metadata=metadata,
        )
        self._link_graph_window(profile_window, display)  # first, as for the z profile
        self.update_line_profile_comparison()
        self._profile_drawn(profile_window)
        refocus_source = bool(display._line_draw_mode) or bool(
            display._line_drag_active
        )
        self._show_graph_linked_window(
            profile_window,
            display,
            raise_window=not quiet_update,
            place=not (quiet_update and profile_window.isVisible()),
        )
        if refocus_source and display.isVisible():
            display.raise_()
            display.activateWindow()
            display.graphics.viewport().setFocus()
        elif previous_geometry is not None:
            profile_window.setGeometry(previous_geometry)
            defer_call(profile_window, lambda w=profile_window, g=QRect(previous_geometry): (
                    w.setGeometry(g) if w.isVisible() else None
                ), 0)
        self._clear_profile_draw_selection_if_idle(display)

    def plot_line_profile(
        self,
        *,
        show_errors: bool = True,
        bring_to_front: bool = True,
        source_display: (
            StackDisplayWindow | InteractiveXMCDWindow | LineSliceWindow | None
        ) = None,
        restore_geometry: QRect | None = None,
    ) -> None:
        if source_display is None:
            plane_window = self._active_plane_profile_window()
            if plane_window is not None:
                self._plot_line_profile_from_plane_profile(
                    plane_window,
                    show_errors=show_errors,
                    bring_to_front=bring_to_front,
                    restore_geometry=restore_geometry,
                )
                return
            # Complex data: the part the window shows (its name says which).
            context = self._active_context(show_message=show_errors, complex_ok=True)
            if context is None:
                return
            item, display = context
        else:
            display = source_display
            if isinstance(display, LineSliceWindow):
                self._plot_line_profile_from_plane_profile(
                    display,
                    show_errors=show_errors,
                    bring_to_front=bring_to_front,
                    restore_geometry=restore_geometry,
                )
                return
            item = (
                self.experiment.get(display.item_id)
                or self._interactive_xmcd_items.get(display.item_id)
            )
            if item is None or item.stack is None:
                return
        line = self._profile_line(
            display, self.line_profile_window, item, follows=source_display is not None and not show_errors
        )
        if line is None:
            if show_errors:
                self._arm_profile_drawing(
                    display,
                    "line",
                    "line",
                    "Draw a line ROI in the active image window, then "
                    "the line profile will be plotted.",
                )
            return
        line = self._line_on_image(display, self.line_profile_window, line, item)
        if line is None:
            return
        width = int(self.line_profile_width)
        display.set_line_width(width)
        display.viewer.set_line_endpoint_labels_visible(True)
        try:
            sample = sample_line_profile_from_surface(
                self._values_stack(item, display),
                display,
                width_px=width,
                line=line,
            )
        except Exception as exc:
            logger.log(logging.ERROR if show_errors else logging.DEBUG, "Line profile failed", exc_info=True)
            if show_errors:
                QMessageBox.critical(self, "Line profile error", str(exc))
            return
        profile_window = self._ensure_line_profile_window()
        metadata = analysis_metadata(
            "line_profile",
            item,
            line_roi_metadata(
                item,
                sample.start_xy,
                sample.end_xy,
                sample.start_px,
                sample.end_px,
                width,
            ),
            data_browser_path=(
                self.experiment.item_path(item.item_id) or item.name
            ),
            parameters={
                "frame_index": int(display.current_index),
                "frame_value": item.stack.z_value(display.current_index),
                **self._photon_energy_kept(item, display.current_index),
                **self._chunk_details(item),
                **sampling_record(sample.angle_period),
                **self._part_details(item, display),
            },
            result={
                "x_label": item.stack.distance_label(sample.start_xy, sample.end_xy),
                "y_label": "Signal",
                "distance_axis_attrs": self._distance_axis_attrs(item, sample.start_xy, sample.end_xy),
                "frame_axis_attrs": dict(
                    item.stack.data_array.coords["z"].attrs
                ),
            },
        )
        preserve_geometry = not bring_to_front and profile_window.isVisible()
        previous_geometry = (
            QRect(restore_geometry)
            if restore_geometry is not None
            else QRect(profile_window.geometry())
            if preserve_geometry
            else None
        )
        profile_window.set_profile(
            sample.distance,
            sample.profile,
            frame_value=item.stack.z_value(display.current_index),
            stack_name=self._part_name(item, display),
            line_points=(sample.start_xy, sample.end_xy),
            profile_width=width,
            x_label=item.stack.distance_label(sample.start_xy, sample.end_xy),
            source_name=item.original_stack.name,
            analysis_metadata=metadata,
        )
        self._link_graph_window(profile_window, display)  # first, as for the z profile
        self.update_line_profile_comparison()
        self._profile_drawn(profile_window)
        self._show_graph_linked_window(
            profile_window,
            display,
            raise_window=bring_to_front,
            place=not (not bring_to_front and profile_window.isVisible()),
        )
        if previous_geometry is not None:
            profile_window.setGeometry(previous_geometry)
            defer_call(profile_window, lambda w=profile_window, g=QRect(previous_geometry): (
                    w.setGeometry(g) if w.isVisible() else None
                ), 0)
        self._clear_profile_draw_selection_if_idle(display)

    def plot_line_slice(
        self,
        *,
        show_errors: bool = True,
        bring_to_front: bool = True,
        source_display=None,
        restore_geometry: QRect | None = None,
    ) -> None:
        if source_display is None:
            # Complex data: the part the window shows (its name says which).
            context = self._active_context(show_message=show_errors, complex_ok=True)
            if context is None:
                return
            item, display = context
        else:
            display = source_display
            item_id = str(getattr(display, "item_id", ""))
            item = self.experiment.get(item_id) or self._interactive_xmcd_items.get(item_id)
            if item is None or item.stack is None:
                if show_errors:
                    QMessageBox.information(
                        self,
                        "Plane profile source missing",
                        "The source image for this plane profile is no longer available.",
                    )
                return
        line = self._profile_line(
            display, self.line_slice_window, item, follows=source_display is not None and not show_errors
        )
        if line is None:
            if show_errors:
                self._arm_profile_drawing(
                    display,
                    "line",
                    "plane",
                    "Draw a line ROI in the active image window, then "
                    "the plane profile will be plotted.",
                )
            return
        line = self._line_on_image(display, self.line_slice_window, line, item)
        if line is None:
            return
        width = self._window_profile_width(self.line_slice_window)
        display.set_line_width(width)
        try:
            start_xy, end_xy = line
            line_px = item.stack.line_on_pixels(start_xy, end_xy, width)
            start_px, end_px = line_px["start_xy"], line_px["end_xy"]
            values = self._values_stack(item, display)
            period = sampled_angle_period(values, values.data)
            distance_px, slice_image = line_slice_from_stack(
                values.data,
                **line_px,
                period=period,
            )
            distance = item.stack.line_distance_axis(
                start_xy,
                end_xy,
                slice_image.shape[1],
                distance_px,
            )
        except Exception as exc:
            logger.log(logging.ERROR if show_errors else logging.DEBUG, "Z-slice failed", exc_info=True)
            if show_errors:
                QMessageBox.critical(self, "Z-slice error", str(exc))
            return
        z_axis, z_label = item.stack.z_coords, item.stack.axis_label("z")
        z_attrs, by_layer = dict(item.stack.data_array.coords["z"].attrs), {}
        if not rows_are_values(z_axis):
            by_layer = {"layer_values": z_axis.tolist(), "layer_values_label": z_label}
            z_axis, z_label = np.arange(z_axis.size, dtype=np.float64), "layer (index)"
            z_attrs = {"long_name": "layer", "units": "index"}
        slice_window = self._ensure_line_slice_window()
        preserve_geometry = not bring_to_front and slice_window.isVisible()
        previous_geometry = (
            QRect(restore_geometry)
            if restore_geometry is not None
            else QRect(slice_window.geometry())
            if preserve_geometry
            else None
        )
        metadata = analysis_metadata(
            "plane_profile",
            item,
            line_roi_metadata(
                item,
                start_xy,
                end_xy,
                start_px,
                end_px,
                width,
            ),
            data_browser_path=self.experiment.item_path(item.item_id),
            parameters={
                **sampling_record(period),
                "source_frames": int(item.stack.n_images),
                **self._chunk_details(item),
                **self._part_details(item, display),
            },
            result={
                "x_label": item.stack.distance_label(start_xy, end_xy),
                "y_label": z_label,
                "distance_axis_attrs": self._distance_axis_attrs(item, start_xy, end_xy),
                "z_axis_attrs": z_attrs,
                **by_layer,
                **({"value_attrs": unit} if (unit := without_place(shared_value_attrs([values])[0])) else {}),
            },
        )
        slice_window.set_slice(
            distance,
            z_axis,
            slice_image,
            stack_name=self._part_name(item, display),
            line_points=(start_xy, end_xy),
            profile_width=width,
            x_label=item.stack.distance_label(start_xy, end_xy),
            y_label=z_label,
            source_name=item.original_stack.name,
            analysis_metadata=metadata,
            turn=whole_turn_levels(item.stack),
        )
        slice_window.set_current_layer(display.current_index)
        if by_layer and bring_to_front:
            self.notify(
                f"The {by_layer['layer_values_label']} values of {item.name} do not rise or fall "
                "throughout: the rows of its plane profile are its layers."
            )
        self._show_graph_linked_window(
            slice_window,
            display,
            activate=bring_to_front,
            raise_window=bring_to_front,
            place=not (not bring_to_front and slice_window.isVisible()),
        )
        if previous_geometry is not None:
            slice_window.setGeometry(previous_geometry)
            defer_call(slice_window, lambda w=slice_window, g=QRect(previous_geometry): (
                    w.setGeometry(g) if w.isVisible() else None
                ), 0)
        if bring_to_front:  # redrawn, it leaves Measure and L on the image
            self._plane_profile_used()
        self._clear_profile_draw_selection_if_idle(display)
        self._on_plane_profile_line_changed(slice_window.item_id)

    def save_line_profile(self) -> None:
        window = self.line_profile_window
        if (
            window is None
            or window._x.size == 0
            or window._y.size == 0
            or not isinstance(window._analysis_metadata, dict)
        ):
            return
        # Save what the user sees: distances in calibrated units.
        metadata = window.metadata_as_shown()
        profile = line_profile_data_array(
            x_as_shown(window.plot_widget, window._x),
            window._y,
            metadata=metadata,
            distance_attrs=metadata["result"]["distance_axis_attrs"],
        )
        item = self._save_line_analysis(
            profile,
            name=f"{window._source_name}_lprof",
            kind="line profile",
        )
        source_id = str(
            metadata.get("source", {}).get("item_id", "")
            if isinstance(metadata.get("source"), dict)
            else ""
        )
        metadata = self._annotate_saved_analysis(
            item,
            show_on_source=self.experiment.get(source_id) is not None,
        )
        self._refresh_profile_overview_for_metadata(metadata)

    def save_z_profile(self) -> None:
        window = self.z_profile_window
        if (
            window is None
            or window._x.size == 0
            or window._y.size == 0
            or not isinstance(window._analysis_metadata, dict)
        ):
            return
        metadata = dict(window._analysis_metadata)
        source = self.experiment.get(str(metadata["source"].get("item_id", "")))
        if source is not None and source.full_stack is not None:
            # What had been done to the stack: it may be worked on, or removed.
            metadata["source"] = {
                **metadata["source"], **kept_history(source.full_stack.data_array.attrs),
            }
        profile = z_profile_data_array(
            window._x,
            window._y,
            metadata=metadata,
            z_attrs=metadata["result"]["z_axis_attrs"],
        )
        item = self._save_line_analysis(
            profile,
            name=f"{window._source_name}_zprof",
            kind="z profile",
        )
        metadata = self._annotate_saved_analysis(item)
        self._refresh_profile_overview_for_metadata(metadata)

    def save_plane_profile(self) -> None:
        window = self.line_slice_window
        if (
            window is None
            or window._slice_image.size == 0
            or not isinstance(window._analysis_metadata, dict)
        ):
            return
        metadata = window._analysis_metadata
        source = metadata["source"]
        stack = plane_profile_stack(
            window._distance,
            window._z_values,
            window._slice_image,
            name=f"{window._source_name}_pprof",
            source_path=(
                source.get("system_path") or source.get("source_path")
            ),
            metadata=metadata,
            distance_attrs=metadata["result"]["distance_axis_attrs"],
            z_attrs=metadata["result"]["z_axis_attrs"],
        )
        item = self._save_analysis_stack(stack, kind="plane profile")
        metadata = self._annotate_saved_analysis(item)
        self._refresh_profile_overview_for_metadata(metadata)

    def _ensure_t_profile_window(self) -> TProfileWindow:
        if self.t_profile_window is None:
            self.t_profile_window = TProfileWindow(self)
            self._connect_process_menu(self.t_profile_window)
            self.t_profile_window.save_requested.connect(self.save_t_profile)
            self.t_profile_window.layer_change_requested.connect(
                self._set_t_profile_source_chunk
            )
            # Trace calcs, dropped profiles and closing it did nothing here.
            self.t_profile_window.operation_result_requested.connect(
                lambda x, y, name, details: self._save_profile_operation(
                    self.t_profile_window, "t", x, y, name, details
                )
            )
            self.t_profile_window.profiles_dropped.connect(
                lambda item_ids: self._add_dropped_profiles(self.t_profile_window, item_ids)
            )
            self.t_profile_window.hidden.connect(
                lambda: self._clear_1d_operations_target_if(self.t_profile_window)
            )
            self._place_window_on_available_screen(
                self.t_profile_window,
                force=True,
            )
        return self.t_profile_window

    def _set_t_profile_source_chunk(self, index: int) -> None:
        """Dragging the t profile's marker shows that chunk."""
        window = self.t_profile_window
        if window is None:
            return
        display = self._display_for_profile_window(window)
        if display is None or not isinstance(display, StackDisplayWindow):
            display = self._active_stack_display_window
        if display is not None:
            self.set_item_chunk(display.item_id, int(index))

    def _close_t_profile_without_chunks(self, item: ExperimentItem) -> None:
        if self._follows(self.t_profile_window, item) and not item.is_4d:
            self.t_profile_window.close()
            self.notify(f"Closed the t profile: {item.name} has no chunks any more.", 6000)

    def plot_t_profile(
        self,
        *,
        show_errors: bool = True,
        bring_to_front: bool = True,
        source_display: StackDisplayWindow | None = None,
    ) -> None:
        """4D data processing ▸ t profile: the region's mean (or sum) on the
        layer shown, for every chunk (complex data: of the part the window
        shows)."""
        if source_display is None:
            context = self._active_context(show_message=show_errors, complex_ok=True)
            if context is None:
                return
            item, display = context
        else:
            display = source_display
            item = self.experiment.get(display.item_id)
            if item is None:
                return
        if not item.is_4d:
            if show_errors:
                QMessageBox.information(
                    self, "t profile", f"{item.name} has no chunks: a t profile needs 4D data."
                )
            elif self._follows(self.t_profile_window, item):
                # All its chunks but one were removed: it showed, and saved,
                # the values of then. (After what the command does and says.)
                defer_call(self.t_profile_window, lambda: self._close_t_profile_without_chunks(item), 0)
            return
        follower = self.t_profile_window
        if show_errors or not self._follows(follower, item):
            follower = None
        region = self._selection_region(
            item, display, "t profile", quiet=not show_errors, window=follower
        )
        if region is None:
            return
        mask, geometry, geometry_metadata, roi_phys = region
        full = item.full_stack
        layer = int(display.current_index)
        mode = str(self.processing.cmb_zprofile_stat.currentData() or "mean")
        part = self._shown_part(item, display)
        if np.any(mask):
            values = chunk_ops.t_profile(full, mask, layer, statistic=mode, part=part)
        else:
            self._say_area_off_image(self.t_profile_window, "t profile")
            values = np.full(full.n_chunks, np.nan)
        if mode == "mean":
            y_label, statistic, export_name = "Mean value", "mean value", "mean_value"
        else:
            y_label, statistic, export_name = "Summed ROI intensity", "summed intensity", "summed_roi_intensity"
            note = uneven_sum_note(pixels_of_layers(full.data[:, layer], mask), "chunk") if np.any(mask) else ""
            if note:
                statistic += f" ({note})"
        layer_text = format_axis_value(full.z_value(layer), full.axis_units("z"))
        metadata = analysis_metadata(
            "t_profile",
            item,
            geometry_metadata,
            data_browser_path=self.experiment.item_path(item.item_id),
            parameters={
                "statistic": mode,
                "statistic_label": statistic,
                "layer": layer,
                "layer_value": float(full.z_value(layer)),
                **period_record(chunk_ops.region_angle_period(full, mode, part)),
                **self._part_details(item, display),
            },
            result={
                "x_label": full.axis_label("t"),
                "y_label": y_label,
                "data_name": export_name,
                "t_axis_attrs": dict(full.data_array.coords["t"].attrs),
            },
        )
        window = self._ensure_t_profile_window()
        name = self._part_name(item, display)
        if follower is None or not _shows_already(follower, name, values, full.t_coords, metadata):
            window.set_profile(
                values,
                full.t_coords,
                roi_phys,
                name,
                x_label=full.axis_label("t"),
                y_label=y_label,
                title=f"{y_label} vs t (layer {layer}, {layer_text})",
                statistic_text=statistic,
                export_column_name=export_name,
                source_name=item.original_stack.name,
                analysis_metadata=metadata,
            )
        window.set_current_frame(item.current_chunk, raw_value=full.t_value(item.current_chunk))
        window._selection_geometry = geometry
        if bring_to_front:
            self._show_graph_linked_window(window, display)
        else:
            self._link_graph_window(window, display)

    def save_t_profile(self) -> None:
        window = self.t_profile_window
        if (
            window is None
            or window._x.size == 0
            or not isinstance(window._analysis_metadata, dict)
        ):
            return
        metadata = window._analysis_metadata
        profile = xr.DataArray(
            np.asarray(window._y, dtype=np.float64),
            dims=("t",),
            coords={
                "t": xr.DataArray(
                    np.asarray(window._x, dtype=np.float64),
                    dims=("t",),
                    attrs=deepcopy(metadata["result"].get("t_axis_attrs", {})),
                )
            },
            attrs={
                "analysis_type": "t_profile",
                ANALYSIS_METADATA_KEY: deepcopy(metadata),
            },
            name="signal",
        )
        item = self._save_line_analysis(
            profile,
            name=f"{window._source_name}_tprof",
            kind="t profile",
        )
        metadata = self._annotate_saved_analysis(item)
        self._refresh_profile_overview_for_metadata(metadata)

    def _on_plane_profile_line_changed(self, _item_id: str) -> None:
        window = self.line_slice_window
        if window is None:
            return
        if (
            self.line_profile_window is not None
            and self.line_profile_window.isVisible()
            and self._display_for_profile_window(self.line_profile_window)
            is window
        ):
            self.plot_line_profile(
                show_errors=False,
                bring_to_front=False,
                source_display=window,
            )

    def _on_plane_profile_line_finished(self, item_id: str) -> None:
        self.statusBar().show_here("Plane-profile line ROI ready.")
        pending = self._pending_profile_after_draw.pop(str(item_id), None)
        if pending == "line":
            self.plot_line_profile(
                show_errors=False,
                bring_to_front=True,
                source_display=self.line_slice_window,
            )
            return
        self._on_plane_profile_line_changed(item_id)

    def _init_live_profiles(self) -> None:
        """No live profile window yet, and their saved parameters."""
        self.z_profile_window: ZProfileWindow | None = None
        self.t_profile_window: TProfileWindow | None = None
        self.line_profile_window: LineProfileWindow | None = None
        self.xps_profile_window: XPSProfileWindow | None = None
        self.xps_profile_windows: dict[str, XPSProfileWindow] = {}
        self.line_slice_window: LineSliceWindow | None = None
        self._profiles_follow_layer = False  # while they do (_profile_drawn)
        self._last_measurement_surface = "image"
        self._pending_line_profile_width = plot_defaults().line_profile_width
        self._saved_z_profile_parameters: dict | None = None
        self._saved_line_profile_parameters: dict | None = None
        self._saved_xps_profile_parameters: dict | None = None
        self._pending_profile_after_draw: dict[str, str] = {}
