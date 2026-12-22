"""The live profile windows of the image windows: line, plane (line slice),
Z and T profiles, and XPS profiles (a line profile on an energy scale).
They are opened and kept current from the image they were made from (its
line, area or frame), compared with other profiles, saved as datasets (with
the operation that made them), their settings saved and restored, and their
line or area cleared from the image when they close. Profiles saved before
are shown by :mod:`pyathina.app_saved_profiles`. MainWindow takes these
methods from :class:`LiveProfilesMixin`.
"""

from __future__ import annotations

import json
import logging
import math
import re
from copy import deepcopy
from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import numpy as np
import xarray as xr
from PyQt6.QtCore import QPointF, QRect
from PyQt6.QtWidgets import QApplication, QMessageBox

from pyathina import chunks as chunk_ops
from pyathina.analysis import (
    analysis_metadata,
    ANALYSIS_METADATA_KEY,
    area_mask,
    area_statistic,
    geometry_in_units,
    get_analysis_metadata,
    line_profile_data_array,
    line_roi_metadata,
    missing_place_unit,
    plane_profile_stack,
    points_in_units,
    PROFILE_OPERATION_METADATA_KEY,
    z_profile_data_array,
)
from pyathina.baseline import BaselineSubtractionWindow
from pyathina.drawing import coordinate_map
from pyathina.experiment import ExperimentItem, SAVED_XPS_PROFILE_METADATA_KEY
from pyathina.formatting import (
    attrs_unit,
    in_units,
    missing_unit_text,
    no_unit,
    one_unit_missing,
    plain_digits,
    unlike_units_text,
)
from pyathina.lineprofile import LineProfileWindow
from pyathina.lineslice import LineSliceWindow
from pyathina.models import format_axis_value
from pyathina.peak_fit import PEAK_FIT_METADATA_KEY
from pyathina.processing import (
    line_slice_from_stack,
)
from pyathina.profile_operations import on_same_points
from pyathina.profile_sampling import (
    sample_line_profile_from_points,
    sample_line_profile_from_surface,
    sample_xps_profile_from_points,
    sample_xps_profile_from_surface,
    sampled_angle_period,
    sampling_record,
    xps_display_axis,
)
from pyathina.profileoverview import SavedProfilesOverviewWindow
from pyathina.profileviewer import SavedProfileWindow
from pyathina.qt_signals import signals_blocked
from pyathina.ui_features import defer_call
from pyathina.window_placement import place_beside
from pyathina.window_titles import restore_title, title_state
from pyathina.workspace import StackDisplayWindow
from pyathina.xmcd import InteractiveXMCDWindow
from pyathina.xps_background import XPSBackgroundSubtractionWindow
from pyathina.xpsprofile import (
    metadata_number,
    photon_energy_from_metadata,
    start_voltage_from_metadata,
    xps_axis_label,
    XPSProfileWindow,
    XPSScale,
)
from pyathina.zprofile import TProfileWindow, ZProfileWindow
from pyathina.plot_defaults import plot_defaults

XPS_MIN_BINDING_ENERGY_EV = -10.0
logger = logging.getLogger(__name__)


class LiveProfilesMixin:
    """The live profile methods of MainWindow (``self`` is the main
    window)."""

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
        profile_window = self._ensure_line_profile_window()
        display.viewer.set_line_endpoint_labels_visible(True)
        if display.viewer.has_line_profile_roi():
            self.plot_line_profile(
                show_errors=False,
                source_display=display,
            )
            return
        self._show_graph_linked_window(profile_window, display)
        display.set_line_width(self.line_profile_width)
        if self.processing.chk_line_roi.isChecked():
            self.show_active_line_roi(True)
        else:
            self.processing.chk_line_roi.setChecked(True)
        display.raise_()
        display.activateWindow()
        self.notify("Draw a line ROI in the active image window.")

    def _default_xps_start_voltage(
        self,
        item: ExperimentItem,
        frame_index: int,
    ) -> float | None:
        if item.stack is None:
            return None
        # The layer's own: a scan of the start voltage has it as its axis, and
        # its metadata a list of them, whose first one was taken.
        z_coord = item.stack.data_array.coords.get("z")
        label = str(z_coord.attrs.get("long_name", "")).casefold() if z_coord is not None else ""
        if label in {"start voltage", "stv", "stv(v)"}:
            return item.stack.z_value(frame_index)
        return start_voltage_from_metadata(
            dict(item.stack.data_array.attrs), (int(frame_index), item.stack.n_images)
        )

    def _xps_energies_follow_layer(self, window, item: ExperimentItem, frame_index: int) -> None:
        """STV and hv of an XPS profile become the ones recorded for the layer
        shown, while they hold those of the layer before; a value typed
        instead stays for every layer."""
        for key, spin in (
            ("start_voltage", window.spin_stv),
            ("photon_energy", window.spin_hv),
        ):
            recorded = self._xps_parameter_value_for_item(item, frame_index, {}, key, ())
            if recorded is None:
                continue
            # 0: nothing was put in or typed yet.
            before = window.recorded_energies.get(key, 0.0)
            if math.isclose(spin.value(), before, rel_tol=1e-9, abs_tol=1e-9):
                with signals_blocked(spin):
                    spin.setValue(recorded)
            window.recorded_energies[key] = recorded
        window.update_xps_scale_settings()

    def _xps_parameter_value_for_item(
        self,
        item: ExperimentItem,
        frame_index: int,
        settings: dict,
        key: str,
        metadata_names: tuple[str, ...],
    ) -> float | None:
        attrs = dict(item.stack.data_array.attrs)
        layer = (int(frame_index), item.stack.n_images)
        if key == "start_voltage":
            value = self._default_xps_start_voltage(item, frame_index)
        elif key == "photon_energy":
            value = photon_energy_from_metadata(attrs, layer)
        else:
            value = metadata_number(attrs, metadata_names, layer)
        if value is not None:
            return float(value)
        try:
            return float(settings[key])
        except (KeyError, TypeError, ValueError):
            return None

    def launch_xps_profile(self) -> None:
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, display = context
        window = self._ensure_xps_profile_window(item.item_id)
        window.set_layer_count(item.stack.n_images)
        window.set_current_layer(
            display.current_index,
            raw_value=item.stack.z_value(display.current_index),
        )
        self._xps_energies_follow_layer(window, item, display.current_index)
        self._show_graph_linked_window(window, display)
        display.set_line_width(self._window_profile_width(window))
        display.viewer.set_line_endpoint_labels_visible(False)
        scale = window.xps_scale()
        if scale is None:
            if not display.viewer.xps_scale_markers_visible():
                display.viewer.show_xps_scale_markers()
            window.set_scale_markers_visible(True)
        else:
            display.viewer.show_xps_scale_guides(
                scale.low_ke_xy,
                scale.high_ke_xy,
                width_px=self._window_profile_width(window),
            )
        if display.viewer.has_line_profile_roi():
            self.plot_xps_profile(
                window=window,
                show_errors=False,
                bring_to_front=False,
                source_display=display,
            )
        elif self.processing.chk_line_roi.isChecked():
            self.show_active_line_roi(True)
        else:
            self.processing.chk_line_roi.setChecked(True)
        display.raise_()
        display.activateWindow()
        self.notify("Place Low KE and High KE, then press Set XPS scale.")

    def _live_profile_layout_state(self) -> dict:
        result = {}
        z_window = self.z_profile_window
        if (
            z_window is not None
            and self._keep_in_layout(z_window)
            and z_window._y.size
        ):
            result["z_profile"] = {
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
                "view_range": z_window.plot_widget.plotItem.vb.viewRange(),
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
                "source_name": line_window._source_name,
                "analysis_metadata": line_window._analysis_metadata,
                "curve_style": line_window.profile_curve_style_state("main"),
                "view_range": line_window.plot_widget.plotItem.vb.viewRange(),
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
                "source_name": slice_window._source_name,
                "analysis_metadata": slice_window._analysis_metadata,
                "view_range": slice_window.plot.vb.viewRange(),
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

    def _restore_live_profile_layouts(self, states) -> None:
        if not isinstance(states, dict):
            return
        # First, while no profile window would plot it: the line on the image.
        # Without it a profile did not follow the layers any more.
        for name in ("line_slice", "line_profile"):
            state = states.get(name)
            if not isinstance(state, dict) or not state.get("line_points"):
                continue
            source = (state.get("analysis_metadata") or {}).get("source") or {}
            display = self.stack_display_windows.get(str(source.get("item_id", "")))
            if display is not None:
                self._put_profile_line(
                    display, state["line_points"], state.get("profile_width", 1)
                )
        state = states.get("z_profile")
        geometry = state.get("selection_geometry") if isinstance(state, dict) else None
        if isinstance(geometry, dict):
            source = (state.get("analysis_metadata") or {}).get("source") or {}
            source_id = str(source.get("item_id", ""))
            display = self._stack_display_for_key(str(state.get("source_display_id") or ""))
            if display is None or str(display.item_id) != source_id:
                display = self.stack_display_windows.get(source_id)
            if display is not None:
                display.viewer.set_selection_geometry(geometry)
        if isinstance(state, dict):
            window = self._ensure_z_profile_window()
            window.set_profile(
                state.get("y", []),
                state.get("raw_x", state.get("x", [])),
                state.get("roi", (0.0, 0.0, 0.0, 0.0)),
                state.get("stack_name", ""),
                x_label=state.get("x_label", "z"),
                y_label=state.get("y_label", "Value"),
                title=state.get("title", ""),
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
            self._restore_plot_range(window.plot_widget, state)
            window.show()
            window.raise_()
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
            self._restore_plot_range(window.plot, state)
            window.show()
            window.raise_()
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

    def _update_plane_measurement_report(self, first, second) -> None:
        report = self._plane_measurement_report
        if report is None or self.line_slice_window is None:
            return
        values = self.line_slice_window.distance_measurement_values()
        x1, y1 = values["first"]
        x2, y2 = values["second"]
        dx = values["raw_dx"]
        dy = values["raw_dy"]
        distance = values["raw_distance"]
        positions = (
            '<span style="color:#d32f2f"><b>Cursor 1</b>: '
            f"x={x1:.7g}, y={y1:.7g}</span><br>"
            '<span style="color:#1976d2"><b>Cursor 2</b>: '
            f"x={x2:.7g}, y={y2:.7g}</span>"
        )
        lines = [
            "Original axes:",
            f"  distance = {distance:.7g}",
            f"  Δx = {dx:.7g}",
            f"  Δy = {dy:.7g}",
        ]
        if self.line_slice_window._measurement_reciprocal:
            factor = (
                2.0 * np.pi
                if self.line_slice_window._measurement_two_pi
                else 1.0
            )

            def inverse(value: float) -> float:
                # Exactly zero only: 5 nm in metres (5e-9) have an inverse.
                return np.inf if value == 0.0 else factor / abs(value)

            lines.extend(
                [
                    "Reciprocal scale:",
                    f"  R distance = {inverse(values['scaled_distance']):.7g}",
                    f"  R horizontal = {inverse(values['scaled_dx']):.7g}",
                    f"  R vertical = {inverse(values['scaled_dy']):.7g}",
                ]
            )
        else:
            lines.extend(
                [
                    "Scaled direct distance:",
                    f"  D distance = {values['scaled_distance']:.7g}",
                    f"  D horizontal = {values['scaled_dx']:.7g}",
                    f"  D vertical = {values['scaled_dy']:.7g}",
                ]
            )
        report.set_report("distance", "\n".join(lines), positions)
        report.set_markings_available(False)

    def _plane_profile_used(self) -> None:
        self._last_measurement_surface = "plane"
        self._sync_measurement_panel()

    def _plane_profile_hidden(self) -> None:
        if self._plane_measurement_report is not None:
            self._stop_plane_measurement()
        self._sync_measurement_panel()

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
            # Closed, also when a space hid it: the layout keeps it no more.
            setattr(window, "_hidden_by_spaces_view", False)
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
                still_open = bool(
                    other.isVisible()
                    or getattr(other, "_hidden_by_workplace_space", False)
                )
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
        if display is None:
            return
        if self._line_used_by_another_profile(display, profile_window):
            # Another profile of this line is still open: the line stays.
            return
        display.viewer.clear_line_profile_roi()
        if display.item_id == self.active_window_id:
            with signals_blocked(self.processing.chk_line_roi):
                self.processing.chk_line_roi.setChecked(False)

    def _clear_xps_profile_overlay(self, window=None) -> None:
        profile_window = window or self.xps_profile_window
        display = (
            self._display_for_profile_window(profile_window)
            if profile_window is not None
            else None
        )
        has_source = profile_window is not None and bool(
            getattr(profile_window, "_source_display_id", "")
            or self._profile_window_source_id(profile_window)
        )
        if (
            display is None
            and not has_source
            and self._active_stack_display_window is not None
        ):
            # Only a window that never named its image: one whose image
            # was closed must not clear the markers of the image in front.
            display = self._active_stack_display_window
        if display is not None:
            display.viewer.clear_xps_scale_overlay()
            display.viewer.hide_xps_trace_marker()
        self._clear_line_profile_overlay(profile_window)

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

    def _set_xps_profile_source_frame(
        self,
        index: int,
        profile_window: XPSProfileWindow | None = None,
    ) -> None:
        profile_window = profile_window or self.xps_profile_window
        if profile_window is None:
            return
        self.xps_profile_window = profile_window
        display = self._display_for_profile_window(profile_window)
        if display is None:
            display = self._active_stack_display_window
        if display is None or not isinstance(display, StackDisplayWindow):
            return
        frame_index = max(0, min(int(index), display.stack.n_images - 1))
        display.set_frame(frame_index)
        self.plot_xps_profile(
            window=profile_window,
            show_errors=False,
            bring_to_front=False,
            source_display=display,
        )

    def _xps_oriented_line_points(
        self,
        display: StackDisplayWindow,
        window: XPSProfileWindow,
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        start_xy, end_xy = display.viewer.get_line_profile_points()
        scale = window.xps_scale()
        if scale is None:
            return start_xy, end_xy
        item = self.experiment.get(display.item_id)
        if item is None or item.stack is None:
            return start_xy, end_xy
        start_px, end_px = item.stack.physical_line_to_pixel(
            start_xy,
            end_xy,
        )
        low_px, high_px = item.stack.physical_line_to_pixel(
            scale.low_ke_xy,
            scale.high_ke_xy,
        )
        sample_direction = np.asarray(end_px) - np.asarray(start_px)
        energy_direction = np.asarray(high_px) - np.asarray(low_px)
        if float(np.dot(sample_direction, energy_direction)) < 0.0:
            return end_xy, start_xy
        return start_xy, end_xy

    @staticmethod
    def _set_xps_energy_mode(
        window: XPSProfileWindow,
        mode: str,
    ) -> None:
        index = window.cmb_energy_mode.findData(str(mode).upper())
        if index < 0:
            return
        with signals_blocked(window.cmb_energy_mode):
            window.cmb_energy_mode.setCurrentIndex(index)

    def _xps_display_axis(
        self,
        window: XPSProfileWindow,
        scale,
        kinetic: np.ndarray,
    ) -> tuple[np.ndarray, str, object]:
        energy, mode, rejected = xps_display_axis(
            kinetic,
            scale,
            min_binding_energy=XPS_MIN_BINDING_ENERGY_EV,
        )
        if rejected:
            self._set_xps_energy_mode(window, "KE")
            updated = window.update_xps_scale_settings(
                scale.low_ke_xy,
                scale.high_ke_xy,
            )
            self.statusBar().showMessage(
                "Binding energy would go below -10 eV; using KE scale."
            )
            return energy, "KE", updated or window.xps_scale() or scale
        return energy, mode, scale

    def _xps_trace_display(
        self,
        window: XPSProfileWindow | None = None,
    ) -> StackDisplayWindow | None:
        window = window or self.xps_profile_window
        if window is None:
            return None
        display = self._display_for_profile_window(window)
        if display is None:
            display = self._active_stack_display_window
        return display if isinstance(display, StackDisplayWindow) else None

    @staticmethod
    def _line_point_at_fraction(
        start_xy: tuple[float, float],
        end_xy: tuple[float, float],
        fraction: float,
    ) -> tuple[float, float]:
        f = min(max(float(fraction), 0.0), 1.0)
        x0, y0 = (float(value) for value in start_xy)
        x1, y1 = (float(value) for value in end_xy)
        return x0 + f * (x1 - x0), y0 + f * (y1 - y0)

    @staticmethod
    def _line_fraction_for_point(
        point_xy: tuple[float, float],
        start_xy: tuple[float, float],
        end_xy: tuple[float, float],
    ) -> float:
        px, py = (float(value) for value in point_xy)
        x0, y0 = (float(value) for value in start_xy)
        x1, y1 = (float(value) for value in end_xy)
        dx = x1 - x0
        dy = y1 - y0
        denominator = dx * dx + dy * dy
        if denominator <= 1e-24:
            return 0.0
        fraction = ((px - x0) * dx + (py - y0) * dy) / denominator
        return min(max(float(fraction), 0.0), 1.0)

    def _refresh_xps_trace_marker(
        self,
        display: StackDisplayWindow | None = None,
        window: XPSProfileWindow | None = None,
    ) -> None:
        window = window or self.xps_profile_window
        if window is None:
            return
        self.xps_profile_window = window
        display = display or self._xps_trace_display(window)
        if display is None:
            return
        if not window.trace_enabled() or not display.viewer.has_line_profile_roi():
            display.viewer.hide_xps_trace_marker()
            return
        try:
            start_xy, end_xy = self._xps_oriented_line_points(
                display,
                window,
            )
        except ValueError:
            display.viewer.hide_xps_trace_marker()
            return
        fraction = window.trace_fraction()
        if fraction is None:
            fraction = 0.5
            window.set_trace_fraction(fraction)
        x, y = self._line_point_at_fraction(start_xy, end_xy, fraction)
        display.viewer.show_xps_trace_marker(x, y)

    def _on_xps_trace_toggled(
        self,
        enabled: bool,
        window: XPSProfileWindow | None = None,
    ) -> None:
        display = self._xps_trace_display(window)
        if display is None:
            return
        if enabled:
            self._refresh_xps_trace_marker(display, window)
        else:
            display.viewer.hide_xps_trace_marker()

    def _on_xps_trace_fraction_changed(
        self,
        fraction: float,
        window: XPSProfileWindow | None = None,
    ) -> None:
        window = window or self.xps_profile_window
        display = self._xps_trace_display(window)
        if window is None or display is None or not window.trace_enabled():
            return
        try:
            start_xy, end_xy = self._xps_oriented_line_points(
                display,
                window,
            )
        except ValueError:
            display.viewer.hide_xps_trace_marker()
            return
        x, y = self._line_point_at_fraction(start_xy, end_xy, fraction)
        display.viewer.show_xps_trace_marker(x, y)

    def _on_xps_trace_marker_moved(
        self,
        display: StackDisplayWindow,
        x: float,
        y: float,
    ) -> None:
        window = self._xps_profile_window_for_source(display.item_id)
        source_display = self._xps_trace_display(window)
        if (
            window is None
            or source_display is None
            or display is not source_display
            or not window.trace_enabled()
        ):
            return
        self.xps_profile_window = window
        try:
            start_xy, end_xy = self._xps_oriented_line_points(
                display,
                window,
            )
        except ValueError:
            display.viewer.hide_xps_trace_marker()
            return
        fraction = self._line_fraction_for_point((x, y), start_xy, end_xy)
        projected = self._line_point_at_fraction(start_xy, end_xy, fraction)
        window.set_trace_fraction(fraction)
        display.viewer.show_xps_trace_marker(*projected)

    def _arm_profile_drawing(
        self,
        display,
        mode: str,
        pending_kind: str,
        message: str,
    ) -> None:
        mode_key = str(mode).strip().lower()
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

    def _iter_xps_profile_windows(self) -> list[XPSProfileWindow]:
        windows = list(self.xps_profile_windows.values())
        if (
            self.xps_profile_window is not None
            and self.xps_profile_window not in windows
        ):
            windows.append(self.xps_profile_window)
        return windows

    def _xps_profile_window_for_source(
        self,
        source_id: str,
    ) -> XPSProfileWindow | None:
        return self.xps_profile_windows.get(str(source_id))

    def _ensure_xps_profile_window(
        self,
        source_id: str | None = None,
    ) -> XPSProfileWindow:
        key = str(source_id or "")
        if not key:
            context = self._active_context(show_message=False, complex_ok=True)
            if context is not None:
                key = str(context[0].item_id)
        if key:
            window = self.xps_profile_windows.get(key)
            if window is not None:
                self.xps_profile_window = window
                return window
        elif self.xps_profile_window is not None:
            return self.xps_profile_window

        window = XPSProfileWindow(self)
        self._connect_point_trace(window)
        self._connect_process_menu(window)
        if key:
            self.xps_profile_windows[key] = window
        self.xps_profile_window = window
        window.profile_width_changed.connect(
            lambda width, w=window: self._on_line_profile_width_changed(
                width,
                profile_window=w,
            )
        )
        window.save_requested.connect(lambda w=window: self.save_xps_profile(w))
        window.comparison_requested.connect(
            lambda w=window: self._compare_asked(w, partial(self.update_xps_profile_comparison, w))
        )
        window.save_parameters_requested.connect(
            lambda w=window: self.save_xps_profile_parameters(w)
        )
        window.restore_parameters_requested.connect(
            self.restore_xps_profile_parameters
        )
        window.scale_requested.connect(
            lambda w=window: self.set_xps_scale_from_markers(w)
        )
        window.energy_settings_changed.connect(
            lambda w=window: self._on_xps_energy_settings_changed(w)
        )
        window.layer_change_requested.connect(
            lambda index, w=window: self._set_xps_profile_source_frame(
                index,
                w,
            )
        )
        window.trace_toggled.connect(
            lambda enabled, w=window: self._on_xps_trace_toggled(enabled, w)
        )
        window.trace_fraction_changed.connect(
            lambda fraction, w=window: self._on_xps_trace_fraction_changed(
                fraction,
                w,
            )
        )
        window.operation_result_requested.connect(
            lambda x, y, name, details, w=window: self._save_profile_operation(
                w,
                "line",
                x,
                y,
                name,
                details,
            )
        )
        window.profiles_dropped.connect(
            lambda item_ids, w=window: self._add_dropped_profiles(
                w,
                item_ids,
            )
        )
        window.hidden.connect(
            lambda w=window: self._clear_xps_profile_overlay(w)
        )
        window.hidden.connect(
            lambda w=window: self._clear_1d_operations_target_if(w)
        )
        self._place_window_on_available_screen(window, force=True)
        return window

    def _profile_append_graph_targets(self) -> list[tuple[str, object]]:
        targets: list[tuple[str, object]] = []

        def add_target(window, label: str) -> None:
            if window is None or not callable(
                getattr(window, "add_dropped_profile", None)
            ):
                return
            try:
                visible = bool(window.isVisible())
            except RuntimeError:
                return
            if not visible:
                return
            # By the title the user gave it, if any (Window Title…).
            targets.append((window.own_title or label, window))

        add_target(self.line_profile_window, "Line profile")
        add_target(self.z_profile_window, "Z profile")
        for window in self._iter_xps_profile_windows():
            source_name = getattr(window, "_source_name", "") or "XPS profile"
            add_target(window, f"XPS profile - {source_name}")
        for _profile_id, window in self._all_saved_profile_entries():
            name = getattr(window, "_profile_name", "") or window.windowTitle()
            viewers = self._saved_profile_viewers_for_item(window.item_id)
            if len(viewers) > 1:
                index = self.saved_profile_registry.window_index(window)
                name = f"{name} (window {index})"
            add_target(window, f"Saved profile - {name}")
        return targets

    def append_profiles_to_graph(self, item_ids, graph_window) -> None:
        if graph_window is None or not callable(
            getattr(graph_window, "add_dropped_profile", None)
        ):
            QMessageBox.information(
                self,
                "No profile graph",
                "Open a line, XPS, Z, or saved profile graph first.",
            )
            return
        self._add_dropped_profiles(graph_window, item_ids)
        graph_window.show()
        graph_window.raise_()
        graph_window.activateWindow()
        self._set_1d_operations_target(graph_window)

    def _add_dropped_profiles(self, window, item_ids) -> None:
        added = []
        rejected = []
        target_item_id = str(getattr(window, "item_id", "") or "")
        for item_id in dict.fromkeys(str(value) for value in item_ids):
            if target_item_id and item_id == target_item_id:
                continue
            item = self.experiment.get(item_id)
            if item is None or item.profile is None or item.profile.ndim != 1:
                rejected.append(item_id)
                continue
            x, x_unit = self._added_curve_x(item.profile)
            window.add_dropped_profile(
                item.item_id,
                self._profile_part_name(item),
                x,
                self._profile_values(item),
                **x_unit,
            )
            added.append(item.name)
        if added:
            window.autoscale()
            self._refresh_1d_operations_target(window)
            self.statusBar().showMessage(
                "Added profile line" + ("s: " if len(added) > 1 else ": ")
                + ", ".join(added)
                + self._unlike_curves_note(window)
            )
        if rejected:
            QMessageBox.information(
                window,
                "Profiles only",
                "Only saved one-dimensional profiles can be dropped onto "
                "a profile plot.",
            )

    @staticmethod
    def _profile_x_unit(profile: xr.DataArray) -> str:
        axis = profile.dims[0]
        return attrs_unit(profile.coords[axis].attrs) if axis in profile.coords else ""

    def _added_curve_x(self, profile: xr.DataArray) -> tuple[np.ndarray, dict]:
        """A saved profile's x values and, for the graph it is added to, the
        unit they are in and whether that is of a scale set by hand."""
        axis = profile.coords[profile.dims[0]]
        return np.asarray(axis.values), {
            "unit": self._profile_x_unit(profile),
            "calibrated": "calibration_scale" in axis.attrs,
        }

    def _graphs_with_curves_of(self, item_id: str) -> list:
        """The graphs with added curves whose own curve, or one of the added
        ones, is of a dataset."""
        return [
            window
            for window in QApplication.topLevelWidgets()
            if getattr(window, "_dropped_profiles", None)
            and (
                item_id in (str(getattr(window, "item_id", "")), self._profile_window_source_id(window))
                or any(entry["item_id"] == item_id for entry in window._dropped_profiles)
            )
        ]

    def _refresh_added_curves(self, item: ExperimentItem) -> None:
        """Curves of ``item`` added to other graphs take its values as they
        are now: w1 / w2 there divided by those of when it was added, under
        the dataset's name."""
        if item.profile is None or item.profile.ndim != 1:
            return
        for window in self._graphs_with_curves_of(item.item_id):
            if not any(entry.get("item_id") == item.item_id for entry in window._dropped_profiles):
                continue
            x, x_unit = self._added_curve_x(item.profile)
            window.update_dropped_profile(
                item.item_id,
                self._profile_part_name(item),
                x,
                self._profile_values(item),
                **x_unit,
            )
            self._refresh_1d_operations_target(window)

    @staticmethod
    def _unlike_curves_note(window) -> str:
        """For the status bar: the curves added to a graph whose unit cannot
        be converted into that of its axis, or is missing."""
        note = ""
        for entry in window._dropped_profiles:
            units = (entry["unit"], window._shown_x_unit())
            if entry["unlike"]:
                note += f". {entry['name']}: {unlike_units_text(*units)}; drawn by its numbers"
            elif entry["unit"] is not None and entry["x"] is entry["given_x"] and one_unit_missing(*units):
                note += f". {entry['name']}: {missing_unit_text(*units)}"
        return note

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
            self.line_slice_window.distance_measurement_changed.connect(
                self._update_plane_measurement_report
            )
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

    def _compared_item(self, window) -> ExperimentItem | None:
        """The image that Compare of a profile window names. Renamed or moved
        since, it is still that one, and the box takes its new path."""
        path = window.comparison_path()
        known_path, known_id = getattr(window, "_compared", ("", ""))
        item = self.experiment.get(known_id) if path == known_path else None
        if item is None or item.stack is None:
            item = self._comparison_stack_from_path(path)
        else:
            path = self.experiment.item_path(item.item_id)
            window.edit_compare_path.setText(path)
        window._compared = (path, item.item_id if item is not None else "")
        return item

    def _item_for_data_browser_path(self, path: str) -> ExperimentItem | None:
        target = str(path).strip().strip("/")
        if not target:
            return None
        for item in self.experiment.items():
            if self.experiment.item_path(item.item_id) == target:
                return item
        casefolded = target.casefold()
        for item in self.experiment.items():
            if self.experiment.item_path(item.item_id).casefold() == casefolded:
                return item
        return None

    def _comparison_stack_from_path(self, path: str) -> ExperimentItem | None:
        item = self._item_for_data_browser_path(path)
        if item is None or not item.is_image or item.stack is None:
            return None
        return item

    def _compare_asked(self, window, update) -> None:
        window._compare_said = ""  # said again when asked again
        update()

    def _compare_says(self, window, text: str) -> None:
        """Why Compare shows no curve, or not on the graph's axis; once, not
        at every move of the area or line."""
        if text and text != getattr(window, "_compare_said", ""):
            self.notify(f"Compare: {text}.")
        window._compare_said = text

    def _no_comparison(self, window, comparison: ExperimentItem | None) -> None:
        """No Compare curve; the box says of a path why it gives none."""
        window.clear_comparison_profile()
        path = window.comparison_path()
        text = ""
        if comparison is None and path:
            named = self._item_for_data_browser_path(path)
            if named is None:
                text = f"there is no dataset {path}"
            elif named.profile is not None:
                text = f"{path} is a curve; drop it onto the graph instead (Compare takes an image dataset)"
            else:
                text = f"{path} is not an image dataset"
        self._compare_says(window, text)

    @staticmethod
    def _place_units(window) -> dict | None:
        """The x and y units of the image that a profile's line or area was
        read in."""
        geometry = (window._analysis_metadata or {}).get("geometry") or {}
        return geometry.get("axis_units")

    def _set_comparison_curve(self, window, x, unit: str, set_curve, comparison: ExperimentItem) -> None:
        """Show Compare's curve, ``set_curve`` of its x values: in ``unit``,
        they go where the graph's axis has them."""
        name = comparison.name
        own_unit = window.own_x_unit()
        placed = in_units(x, unit, own_unit)
        missing = one_unit_missing(unit, own_unit)
        window._comparison_unlike = (unit, own_unit) if placed is None and not (missing or no_unit(unit)) else None
        if placed is not None and placed is not x:
            placed = on_same_points(placed, getattr(window, "_raw_x", window._x))
        set_curve(x if placed is None else placed)
        unlike = (window._profile_graph_comparison_entry() or {}).get("unlike")
        place = missing_place_unit(self._place_units(window), comparison.stack)
        if unlike:
            text = f"{name}: {unlike_units_text(*unlike)}; drawn by its numbers"
        elif place:
            text = f"{name}: {place}"
        elif missing and getattr(window, "_z_display_scale", None) is None:
            text = f"{name}: {missing_unit_text(unit, own_unit)}"
        else:
            text = ""
        self._compare_says(window, text)

    def _refresh_profile_comparisons(self, item_ids=()) -> None:
        """Compare curves of datasets that changed or were renamed
        (``item_ids``), or are gone: they kept the old values, and w1/w2 was
        worked out with those."""
        front_xps = self.xps_profile_window
        for window, update in (
            (self.z_profile_window, self.update_z_profile_comparison),
            (self.line_profile_window, self.update_line_profile_comparison),
            *(
                (xps, partial(self.update_xps_profile_comparison, xps))
                for xps in self._iter_xps_profile_windows()
            ),
        ):
            if (
                window is None
                or not self._keep_in_layout(window)
                or not window.comparison_enabled()
            ):
                continue
            was = getattr(window, "_compared", ("", ""))[1]
            item = self._compared_item(window)
            now = item.item_id if item is not None else ""
            if now != was or now in item_ids:
                update()
                self._refresh_1d_operations_target(window)
        self.xps_profile_window = front_xps

    def update_z_profile_comparison(self) -> None:
        window = self.z_profile_window
        if window is None:
            return
        if not window.comparison_enabled():
            window.clear_comparison_profile()
            return
        comparison = self._compared_item(window)
        roi = window.profile_roi()
        if comparison is None or roi is None:
            self._no_comparison(window, comparison)
            return
        geometry = window.selection_geometry()
        if not isinstance(geometry, dict):
            geometry = {"type": "rectangle", "bounds": tuple(float(v) for v in roi)}
        # That of the curve shown, also when it could not be drawn again with
        # the panel's (its area is hidden, say).
        parameters = (window._analysis_metadata or {}).get("parameters") or {}
        mode = str(parameters.get("statistic") or "mean")
        try:
            geometry = geometry_in_units(geometry, self._place_units(window), comparison.stack)
        except ValueError as exc:
            window.clear_comparison_profile()
            self._compare_says(window, f"no curve of {comparison.name}: {exc}")
            return
        try:
            # The same pixels as the profile itself (analysis.area_mask: a
            # rectangle's every touched pixel, an ellipse's or polygon's
            # centres inside). Complex data: the part its window shows.
            stack = self._values_stack(comparison)
            mask = area_mask(geometry, stack.x_coords, stack.y_coords)
            if not np.any(mask):
                window.clear_comparison_profile()
                return
            selected = np.asarray(stack.data)[:, mask]
            if mode == "mean":
                profile = area_statistic(selected, "mean")
                label = "Comparison mean"
            else:
                profile = area_statistic(selected, "sum")
                label = "Comparison sum"
        except (IndexError, KeyError, TypeError, ValueError):
            window.clear_comparison_profile()
            return
        except Exception:
            logger.exception("Could not update the Z-profile comparison")
            window.clear_comparison_profile()
            return
        self._set_comparison_curve(
            window,
            comparison.stack.z_coords,
            attrs_unit(comparison.stack.data_array.coords["z"].attrs),
            lambda x: window.set_comparison_profile(profile, x, label=f"{comparison.name} {label}"),
            comparison,
        )

    def update_line_profile_comparison(self) -> None:
        window = self.line_profile_window
        if window is None:
            return
        display = self._display_for_profile_window(window)
        if isinstance(display, LineSliceWindow):
            window.clear_comparison_profile()
            return
        if not window.comparison_enabled():
            window.clear_comparison_profile()
            return
        comparison = self._compared_item(window)
        line_points = window.line_points()
        if comparison is None or line_points is None:
            self._no_comparison(window, comparison)
            return
        try:
            start_xy, end_xy = points_in_units(line_points, self._place_units(window), comparison.stack)
        except ValueError as exc:
            window.clear_comparison_profile()
            self._compare_says(window, f"no curve of {comparison.name}: {exc}")
            return
        # The layer number of the profile itself, whichever image is in front.
        parameters = (window._analysis_metadata or {}).get("parameters") or {}
        frame_index = min(
            max(int(parameters.get("frame_index", 0)), 0), comparison.stack.n_images - 1
        )
        try:
            sample = sample_line_profile_from_points(
                self._values_stack(comparison),
                frame_index,
                start_xy,
                end_xy,
                width_px=window.profile_width(),
            )
        except (IndexError, TypeError, ValueError):
            window.clear_comparison_profile()
            return
        except Exception:
            logger.exception("Could not update the line-profile comparison")
            window.clear_comparison_profile()
            return
        self._set_comparison_curve(
            window,
            sample.distance,
            comparison.stack.distance_units(start_xy, end_xy).strip(),
            lambda x: window.set_comparison_profile(x, sample.profile, label=f"{comparison.name} signal"),
            comparison,
        )

    def update_xps_profile_comparison(
        self,
        window: XPSProfileWindow | None = None,
    ) -> None:
        window = window or self.xps_profile_window
        if window is None:
            return
        self.xps_profile_window = window
        if not window.comparison_enabled():
            window.clear_comparison_profile()
            return
        comparison = self._compared_item(window)
        scale = window.xps_scale()
        line_points = window.line_points()
        if comparison is None or line_points is None or scale is None:
            self._no_comparison(window, comparison)
            return
        try:
            start_xy, end_xy, low_ke_xy, high_ke_xy = points_in_units(
                (*line_points, scale.low_ke_xy, scale.high_ke_xy), self._place_units(window), comparison.stack
            )
        except ValueError as exc:
            window.clear_comparison_profile()
            self._compare_says(window, f"no curve of {comparison.name}: {exc}")
            return
        # The layer number of the profile itself, whichever image is in front.
        parameters = (window._analysis_metadata or {}).get("parameters") or {}
        frame_index = min(
            max(int(parameters.get("frame_index", 0)), 0), comparison.stack.n_images - 1
        )
        try:
            sample = sample_xps_profile_from_points(
                self._values_stack(comparison),
                frame_index,
                start_xy,
                end_xy,
                width_px=window.profile_width(),
                scale=replace(scale, low_ke_xy=low_ke_xy, high_ke_xy=high_ke_xy),
            )
            energy, _mode, scale = self._xps_display_axis(
                window,
                scale,
                sample.kinetic_energy,
            )
        except (IndexError, TypeError, ValueError):
            window.clear_comparison_profile()
            return
        except Exception:
            logger.exception("Could not update the XPS-profile comparison")
            window.clear_comparison_profile()
            return
        window.set_comparison_profile(
            energy,
            sample.profile,
            label=f"{comparison.name} signal",
        )
        place = missing_place_unit(self._place_units(window), comparison.stack)
        self._compare_says(window, f"{comparison.name}: {place}" if place else "")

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

    def _say_restored(self, text: str, params: dict, display) -> None:
        item, _window = self._target_for_id(display.item_id)
        note = missing_place_unit(params.get("axis_units"), item.stack)
        self.statusBar().showMessage(f"{text} {item.name}: {note}." if note else text)

    def restore_z_profile_parameters(self) -> None:
        params = self._saved_z_profile_parameters
        display = self._active_display_for_presets(params)
        if display is None:
            return
        geometry = self._preset_place(geometry_in_units, params["geometry"], params, display)
        if geometry is None:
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
            "frame_index": int(display.current_index),
        }
        self.statusBar().showMessage("Saved line-profile parameters.")

    def restore_line_profile_parameters(self) -> None:
        params = self._saved_line_profile_parameters
        display = self._active_display_for_presets(params)
        if display is None:
            return
        line_points = self._preset_place(points_in_units, params["line_points"], params, display)
        if line_points is None:
            return
        self.line_profile_width = int(params.get("profile_width", 1))
        self._put_profile_line(display, line_points, self.line_profile_width)
        self.plot_line_profile(show_errors=False, source_display=display)
        self._say_restored("Restored line-profile parameters.", params, display)

    def save_xps_profile_parameters(
        self,
        window: XPSProfileWindow | None = None,
    ) -> None:
        window = window or self.xps_profile_window
        scale = window.xps_scale() if window is not None else None
        if window is None or window._line_points is None:
            return
        display = self._display_for_profile_window(window)
        if display is None:
            return
        item = self.experiment.get(display.item_id)
        if item is None:
            return
        self.xps_profile_window = window
        start_xy, end_xy = window._line_points
        self._saved_xps_profile_parameters = {
            "source_id": item.item_id,
            "line_points": (
                tuple(float(value) for value in start_xy),
                tuple(float(value) for value in end_xy),
            ),
            "axis_units": self._place_units(window),
            "profile_width": int(window._profile_width),
            "frame_index": int(display.current_index),
            "settings": window.xps_settings(),
            "scale": None
            if scale is None
            else {
                "low_ke_xy": tuple(float(value) for value in scale.low_ke_xy),
                "high_ke_xy": tuple(float(value) for value in scale.high_ke_xy),
            },
        }
        # Kept with the experiment too, as Igor athina's defaults are, for
        # "XPS profiles from saved settings".
        self.experiment.metadata[SAVED_XPS_PROFILE_METADATA_KEY] = json.loads(
            json.dumps(self._saved_xps_profile_parameters)
        )
        self._mark_experiment_dirty("save_xps_profile_parameters")
        self.statusBar().showMessage("Saved XPS-profile parameters.")

    def _saved_xps_parameters(self) -> dict | None:
        """The XPS-profile parameters saved in this experiment, else the
        ones saved earlier in this session."""
        saved = self.experiment.metadata.get(SAVED_XPS_PROFILE_METADATA_KEY)
        if isinstance(saved, dict) and saved.get("line_points"):
            return saved
        return self._saved_xps_profile_parameters or None

    def restore_xps_profile_parameters(self) -> None:
        params = self._saved_xps_parameters()
        if not params:
            return
        context = self._active_context(show_message=True, complex_ok=True)
        if context is None:
            return
        item, display = context
        if item.stack is None:
            return
        scale = params.get("scale")
        points = list(params["line_points"])
        if isinstance(scale, dict):
            points += [scale.get(key, (0.0, 0.0)) for key in ("low_ke_xy", "high_ke_xy")]
        points = self._preset_place(points_in_units, points, params, display)
        if points is None:
            return
        start_xy, end_xy = points[:2]
        display.viewer._set_line_roi_points(
            QPointF(float(start_xy[0]), float(start_xy[1])),
            QPointF(float(end_xy[0]), float(end_xy[1])),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.set_line_endpoint_labels_visible(False)
        window = self._ensure_xps_profile_window(item.item_id)
        self._set_window_profile_width(
            window,
            int(params.get("profile_width", 1)),
        )
        display.set_line_width(self._window_profile_width(window))
        self._xps_energies_follow_layer(window, item, display.current_index)
        settings = params.get("settings", {})
        if isinstance(settings, dict):

            def value_for(key: str, names: tuple[str, ...]) -> float | None:
                if item.item_id == params.get("source_id") and key in settings:
                    # The image it was saved from: a value typed there, not
                    # the one its layer has recorded, comes back.
                    saved_at = min(int(params.get("frame_index", 0)), item.stack.n_images - 1)
                    recorded = self._xps_parameter_value_for_item(
                        item, saved_at, {}, key, names
                    )
                    saved = float(settings[key])
                    if recorded is None or not math.isclose(
                        saved, recorded, rel_tol=1e-9, abs_tol=1e-9
                    ):
                        return saved
                return self._xps_parameter_value_for_item(
                    item, display.current_index, settings, key, names
                )

            stv = value_for("start_voltage", ())
            epp = value_for(
                "energy_per_pixel",
                (
                    "Energy Per Pixel",
                    "EPP",
                    "energy_per_pixel",
                    "energy per pixel",
                ),
            )
            hv = value_for("photon_energy", ())
            wf = value_for(
                "work_function",
                (
                    "Work Function",
                    "Wf",
                    "WF",
                    "work_function",
                    "work function",
                ),
            )
            widgets = (
                window.spin_stv,
                window.spin_epp,
                window.spin_hv,
                window.spin_wf,
                window.cmb_energy_mode,
            )
            with signals_blocked(*widgets):
                if stv is not None:
                    window.spin_stv.setValue(float(stv))
                if epp is not None:
                    window.spin_epp.setValue(float(epp))
                if hv is not None:
                    window.spin_hv.setValue(float(hv))
                if wf is not None:
                    window.spin_wf.setValue(float(wf))
                index = window.cmb_energy_mode.findData(
                    str(settings.get("mode", "KE"))
                )
                if index >= 0:
                    window.cmb_energy_mode.setCurrentIndex(index)
        if isinstance(scale, dict):
            low_ke_xy, high_ke_xy = points[2:]
            window.set_xps_scale(low_ke_xy, high_ke_xy)
            display.viewer.show_xps_scale_guides(
                low_ke_xy,
                high_ke_xy,
                width_px=self._window_profile_width(window),
            )
        self.plot_xps_profile(
            window=window,
            show_errors=False,
            bring_to_front=False,
            source_display=display,
        )
        self._say_restored("Restored XPS-profile parameters on the active dataset.", params, display)

    def xps_profiles_from_saved_settings(
        self,
        item_ids: list[str] | None = None,
    ) -> list[str]:
        """Igor athina "Extract XPS profile from saved settings": an XPS
        profile ``<name>_xps`` from every image selected in the Data
        Browser, with the line, width and XPS scale saved in an XPS profile
        window (Presets > Save current parameters). Each image's own start
        voltage, photon energy, energy per pixel and work function are used
        when its metadata has them; the saved values otherwise. Returns the
        new profiles' ids."""
        title = "XPS profiles from saved settings"
        params = self._saved_xps_parameters()
        scale_points = params.get("scale") if isinstance(params, dict) else None
        if not isinstance(scale_points, dict):
            QMessageBox.information(
                self,
                title,
                "Save the parameters of an XPS profile first: draw its line, "
                "set the XPS scale, then choose Presets > Save current "
                "parameters in the XPS profile window.",
            )
            return []
        ids = (
            list(item_ids)
            if item_ids is not None
            else self.workspace.selected_item_ids()
        )
        selected = [
            item for item in (self.experiment.get(i) for i in ids)
            if item is not None
        ]
        if self._refuse_complex(selected, title):
            return []
        images = [
            item
            for item in selected
            if item.stack is not None
            and not item.is_4d
            and item.stack.n_images == 1
        ]
        if not images:
            QMessageBox.information(
                self,
                title,
                "Select one or more images (single-layer datasets) in the "
                "Data Browser.",
            )
            return []
        image_ids = {item.item_id for item in images}
        skipped = [
            f"{item.name}: not a single image"
            for item in selected
            if item.item_id not in image_ids
        ]
        saved_ids: list[str] = []
        for item in images:
            try:
                saved_ids.append(
                    self._xps_profile_from_saved_parameters(item, params)
                )
            except ValueError as exc:
                skipped.append(f"{item.name}: {exc}")
        if skipped:
            QMessageBox.information(
                self,
                title,
                f"Made {len(saved_ids)} XPS profile(s). Skipped:\n"
                + "\n".join(skipped),
            )
        notes = [
            f" {item.name}: {note}."
            for item in images
            if (note := missing_place_unit(params.get("axis_units"), item.stack))
        ]
        self.statusBar().showMessage(
            f"Made {len(saved_ids)} XPS profile(s) from saved settings." + "".join(notes)
        )
        return saved_ids

    @staticmethod
    def _pixel_edge_range(coordinates) -> tuple[float, float]:
        """The span an image axis covers: from the outer edge of its first
        pixel to that of its last (pixel centres ± half a step)."""
        values = np.asarray(coordinates, dtype=np.float64)
        low, high = float(np.min(values)), float(np.max(values))
        step = abs(float(values[1] - values[0])) if values.size > 1 else 1.0
        # A hair more, for a point placed exactly on the edge.
        margin = 0.5 * step * (1.0 + 1e-9)
        return low - margin, high + margin

    def _xps_profile_from_saved_parameters(
        self,
        item: ExperimentItem,
        params: dict,
    ) -> str:
        assert item.stack is not None
        settings = params.get("settings") or {}
        values = {
            key: self._xps_parameter_value_for_item(
                item, 0, settings, key, names
            )
            for key, names in (
                ("start_voltage", ()),
                ("energy_per_pixel", (
                    "Energy Per Pixel", "EPP", "energy_per_pixel",
                    "energy per pixel",
                )),
                ("photon_energy", ()),
                ("work_function", (
                    "Work Function", "Wf", "WF", "work_function",
                    "work function",
                )),
            )
        }
        missing = [key.replace("_", " ") for key, value in values.items() if value is None]
        if missing:
            raise ValueError("no " + ", ".join(missing))
        scale_points = params["scale"]
        start_xy, end_xy, low_ke_xy, high_ke_xy = (
            tuple(float(value) for value in point)
            for point in points_in_units(
                (*params["line_points"], scale_points["low_ke_xy"], scale_points["high_ke_xy"]),
                params.get("axis_units"),
                item.stack,
            )
        )
        # The image reaches half a pixel beyond its first and last pixel
        # centres, and so may a line drawn on it.
        x_low, x_high = self._pixel_edge_range(item.stack.x_coords)
        y_low, y_high = self._pixel_edge_range(item.stack.y_coords)
        for x, y in (start_xy, end_xy):
            if not (x_low <= x <= x_high and y_low <= y <= y_high):
                raise ValueError("the saved line lies outside this image")
        scale = XPSScale(
            low_ke_xy=low_ke_xy,
            high_ke_xy=high_ke_xy,
            start_voltage=float(values["start_voltage"]),
            energy_per_pixel=float(values["energy_per_pixel"]),
            photon_energy=float(values["photon_energy"]),
            work_function=float(values["work_function"]),
            mode=str(settings.get("mode", "KE")),
        )
        sample = sample_xps_profile_from_points(
            item.stack,
            0,
            start_xy,
            end_xy,
            width_px=max(1, int(params.get("profile_width", 1))),
            scale=scale,
        )
        energy, mode, rejected = xps_display_axis(
            sample.kinetic_energy,
            scale,
            min_binding_energy=XPS_MIN_BINDING_ENERGY_EV,
        )
        if rejected:
            scale = replace(scale, mode="KE")
        metadata = self._xps_profile_metadata(
            item,
            0,
            sample,
            scale,
            mode,
            saved_settings=True,
        )
        profile = line_profile_data_array(
            energy,
            sample.profile,
            metadata=metadata,
            distance_attrs=metadata["result"]["distance_axis_attrs"],
        )
        saved = self._save_line_analysis(
            profile,
            name=f"{item.name}_xps",
            kind="line profile",
        )
        metadata = self._annotate_saved_analysis(saved, show_on_source=False)
        self._refresh_profile_overview_for_metadata(metadata)
        return saved.item_id

    def _z_profile_for_window(self, item_id: str, window=None) -> None:
        """Z-profile of the selection in one image window (region menus)."""
        if self.experiment.get(item_id) is None:
            return
        if self.active_window_id != item_id or (
            window is not None and window is not self._active_stack_display_window
        ):
            self._set_active_window(item_id, window)
        self.plot_z_profile()

    @staticmethod
    def _has_profile_line(display, *, follows: bool) -> bool:
        """Whether an image has a line to profile. An open profile that
        ``follows`` its image has it also while it is hidden: Draw > Circle
        hides it, and the profile kept the layer and the values of then."""
        viewer = display.viewer
        return viewer.has_line_profile_roi() or (follows and viewer.line_profile_is_defined())

    @staticmethod
    def _chunk_details(item: ExperimentItem) -> dict:
        """Which chunk of 4D data a profile is of, for its record."""
        if not item.is_4d:
            return {}
        chunk = item.current_chunk
        return {"chunk": chunk, "chunk_value": item.full_stack.t_value(chunk)}

    def _rescale_xps_scale(self, item_id: str, old_axes, new_axes) -> None:
        """Set scaling of an image: Low KE and High KE of its XPS profile
        stay on their pixels."""
        window = self._xps_profile_window_for_source(item_id)
        scale = window.xps_scale() if window is not None else None
        map_x = coordinate_map(old_axes[0], new_axes[0])
        map_y = coordinate_map(old_axes[1], new_axes[1])
        if scale is None or map_x is None or map_y is None:
            return
        window.update_xps_scale_settings(*(
            (map_x(x), map_y(y)) for x, y in (scale.low_ke_xy, scale.high_ke_xy)
        ))

    def _live_profiles_follow_layer(self, item_id: str) -> None:
        """An image window of ``item_id`` shows another layer: the profiles
        made from it follow, in front or not (it may be linked to the window
        stepped), and those of other images stay. The Z and the plane profile
        mark the layer; the others are of it."""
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
            if window is self.z_profile_window:
                window.set_current_frame(index, raw_value=display.stack.z_value(index))
            elif window is self.line_slice_window:
                window.set_current_value(display.stack.z_value(index))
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
        self._refresh_profile_comparisons(item_ids)
        self._refresh_profile_overviews(item_ids)

    def _follows(self, window, item: ExperimentItem) -> bool:
        """Whether an open z or t profile is of ``item``. When its area goes
        off the image (moved there, or by Rotate axes) it gets no values, NaN,
        as the profile of a line there: it showed, and saved, the old curve."""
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
        selection_type = display.viewer.active_selection_type()
        if selection_type not in {
            "point", "rectangle", "circle", "ellipse", "polygon"
        }:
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
            geometry = display.viewer.selection_geometry()
            mask = display.viewer.selection_mask()
            if geometry is None or not (
                np.any(mask) or (not show_errors and self._follows(self.z_profile_window, item))
            ):
                raise ValueError("The active selection contains no pixels.")
            if not np.any(mask):
                self._say_area_off_image(self.z_profile_window, "z-profile")
            selected = np.asarray(self._values_stack(item, display).data)[:, mask]
            mode = str(
                self.processing.cmb_zprofile_stat.currentData() or "mean"
            )
            if mode == "mean":
                profile = area_statistic(selected, "mean")
                y_label = "Mean value"
                title = "Mean value vs z"
                statistic = "mean value"
                export_name = "mean_value"
            else:
                profile = area_statistic(selected, "sum")
                y_label = "Summed ROI intensity"
                title = "Summed ROI intensity vs z"
                statistic = "summed intensity"
                export_name = "summed_roi_intensity"
            geometry_metadata, roi_phys = self._selection_metadata(
                item, display, selection_type, geometry, mask
            )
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
        profile_window.set_profile(
            profile,
            item.stack.z_coords,
            roi_phys,
            self._part_name(item, display),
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
        self.update_z_profile_comparison()
        self._set_1d_operations_target(profile_window)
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
        if not display.viewer.has_line_profile_roi():
            return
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
        if display is None or not display.viewer.has_line_profile_roi():
            return
        restore_geometry = None
        if window is not None and callable(
            getattr(window, "take_quiet_action_geometry", None)
        ):
            restore_geometry = window.take_quiet_action_geometry()
        elif window is not None and window.isVisible():
            restore_geometry = QRect(window.geometry())
        try:
            start_xy, end_xy = display.viewer.get_line_profile_points()
        except ValueError:
            return
        display.viewer._set_line_roi_points(
            QPointF(float(end_xy[0]), float(end_xy[1])),
            QPointF(float(start_xy[0]), float(start_xy[1])),
        )
        display.viewer.set_line_profile_defined(True)
        if not isinstance(display, LineSliceWindow):
            self._set_active_window(display.item_id, display)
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
        if not display.viewer.has_line_profile_roi():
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
            sample = sample_line_profile_from_surface(
                item.stack,
                display,
                width_px=width,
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
        self.update_line_profile_comparison()
        self._set_1d_operations_target(profile_window)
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
        if not self._has_profile_line(display, follows=source_display is not None and not show_errors):
            if show_errors:
                self._arm_profile_drawing(
                    display,
                    "line",
                    "line",
                    "Draw a line ROI in the active image window, then "
                    "the line profile will be plotted.",
                )
            return
        width = int(self.line_profile_width)
        display.set_line_width(width)
        display.viewer.set_line_endpoint_labels_visible(True)
        try:
            sample = sample_line_profile_from_surface(
                self._values_stack(item, display),
                display,
                width_px=width,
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
        self.update_line_profile_comparison()
        self._set_1d_operations_target(profile_window)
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

    def set_xps_scale_from_markers(
        self,
        window: XPSProfileWindow | None = None,
    ) -> None:
        window = window or self._ensure_xps_profile_window()
        self.xps_profile_window = window
        display = self._display_for_profile_window(window)
        if display is None:
            context = self._active_context(show_message=True, complex_ok=True)
            if context is None:
                return
            candidate = context[1]
            if not isinstance(candidate, StackDisplayWindow):
                return
            display = candidate
        item = self.experiment.get(display.item_id)
        if item is None or item.stack is None:
            return
        if not display.viewer.xps_scale_markers_visible():
            scale = window.xps_scale()
            if scale is None:
                display.viewer.show_xps_scale_markers()
            else:
                display.viewer.show_xps_scale_markers(
                    scale.low_ke_xy,
                    scale.high_ke_xy,
                )
            window.set_scale_markers_visible(True)
            display.raise_()
            display.activateWindow()
            self.statusBar().showMessage(
                "Move Low KE and High KE, then press Set XPS scale."
            )
            return
        try:
            low_ke_xy, high_ke_xy = display.viewer.get_xps_scale_points()
            low_px, high_px = item.stack.physical_line_to_pixel(
                low_ke_xy,
                high_ke_xy,
            )
            if np.hypot(
                high_px[0] - low_px[0],
                high_px[1] - low_px[1],
            ) <= 1e-12:
                raise ValueError("Low KE and High KE markers must be separated.")
            scale = window.set_xps_scale(low_ke_xy, high_ke_xy)
        except Exception as exc:
            logger.exception("XPS scale failed")
            window.set_scale_markers_visible(True)
            QMessageBox.warning(self, "XPS scale error", str(exc))
            return
        display.viewer.show_xps_scale_guides(
            scale.low_ke_xy,
            scale.high_ke_xy,
            width_px=self._window_profile_width(window),
        )
        self.statusBar().showMessage("XPS energy scale set.")
        if display.viewer.has_line_profile_roi():
            self.plot_xps_profile(
                window=window,
                show_errors=False,
                bring_to_front=False,
                source_display=display,
            )
        else:
            display.set_line_width(self._window_profile_width(window))
            display.viewer.set_line_endpoint_labels_visible(False)
            display.start_line_roi(self._window_profile_width(window))
            with signals_blocked(self.processing.chk_line_roi):
                self.processing.chk_line_roi.setChecked(True)

    def _on_xps_energy_settings_changed(
        self,
        window: XPSProfileWindow | None = None,
    ) -> None:
        window = window or self.xps_profile_window
        if window is None:
            return
        self.xps_profile_window = window
        scale = window.xps_scale()
        if scale is None:
            return
        low_ke_xy = scale.low_ke_xy
        high_ke_xy = scale.high_ke_xy
        display = self._display_for_profile_window(window)
        context = self._active_context(show_message=False, complex_ok=True)
        if display is None and context is not None:
            candidate = context[1]
            display = (
                candidate
                if isinstance(candidate, StackDisplayWindow)
                else None
            )
        if (
            display is not None
            and window._scale_markers_visible
            and display.viewer.xps_scale_markers_visible()
        ):
            try:
                low_ke_xy, high_ke_xy = display.viewer.get_xps_scale_points()
            except ValueError:
                pass
        window.update_xps_scale_settings(low_ke_xy, high_ke_xy)
        self.plot_xps_profile(
            window=window,
            show_errors=False,
            bring_to_front=False,
            source_display=display,
        )

    def _xps_profile_metadata(
        self,
        item: ExperimentItem,
        frame_index: int,
        sample,
        scale: XPSScale,
        mode: str,
        **extra_parameters,
    ) -> dict:
        """Analysis metadata of an XPS profile: line geometry, the energy
        scale it used, and how it was sampled."""
        axis_label = xps_axis_label(mode)
        geometry = line_roi_metadata(
            item,
            sample.start_xy,
            sample.end_xy,
            sample.start_px,
            sample.end_px,
            sample.width_px,
        )
        geometry["xps_scale"] = {
            "low_ke_physical": tuple(
                float(value) for value in scale.low_ke_xy
            ),
            "high_ke_physical": tuple(
                float(value) for value in scale.high_ke_xy
            ),
            "low_ke_pixel": tuple(float(value) for value in sample.low_px),
            "high_ke_pixel": tuple(float(value) for value in sample.high_px),
            "start_voltage": float(scale.start_voltage),
            "energy_per_pixel": float(scale.energy_per_pixel),
            "photon_energy": float(scale.photon_energy),
            "work_function": float(scale.work_function),
            "mode": mode,
        }
        return analysis_metadata(
            "xps_profile",
            item,
            geometry,
            data_browser_path=self.experiment.item_path(item.item_id),
            parameters={
                "frame_index": int(frame_index),
                "frame_value": item.stack.z_value(int(frame_index)),
                **self._chunk_details(item),
                "interpolation_order": 1,
                "averaging": "mean across perpendicular line width",
                "xps_scale": dict(geometry["xps_scale"]),
                **extra_parameters,
            },
            result={
                "x_label": axis_label,
                "y_label": "Signal",
                "distance_axis_attrs": {
                    "long_name": axis_label.replace(" (eV)", "").casefold(),
                    "units": "eV",
                },
                "frame_axis_attrs": dict(
                    item.stack.data_array.coords["z"].attrs
                ),
            },
        )

    def plot_xps_profile(
        self,
        *,
        window: XPSProfileWindow | None = None,
        show_errors: bool = True,
        bring_to_front: bool = True,
        source_display: StackDisplayWindow | None = None,
    ) -> None:
        window = window or self._ensure_xps_profile_window()
        self.xps_profile_window = window
        display = source_display or self._display_for_profile_window(window)
        if display is None:
            # Complex data: the part the window shows (its name says which).
            context = self._active_context(show_message=show_errors, complex_ok=True)
            if context is None:
                return
            candidate = context[1]
            if not isinstance(candidate, StackDisplayWindow):
                return
            display = candidate
        item = self.experiment.get(display.item_id)
        if item is None or item.stack is None:
            return
        window.set_layer_count(item.stack.n_images)
        window.set_current_layer(
            display.current_index,
            raw_value=item.stack.z_value(display.current_index),
        )
        scale = window.xps_scale()
        if scale is None:
            if show_errors:
                self.launch_xps_profile()
            return
        if not self._has_profile_line(display, follows=source_display is not None and not show_errors):
            if show_errors:
                self._arm_profile_drawing(
                    display,
                    "line",
                    "xps",
                    "Draw a line ROI in the active image window, then "
                    "the XPS profile will be plotted.",
                )
            return
        width = int(self._window_profile_width(window))
        display.set_line_width(width)
        display.viewer.set_line_endpoint_labels_visible(False)
        if not display.viewer.xps_scale_markers_visible():
            display.viewer.show_xps_scale_guides(
                scale.low_ke_xy,
                scale.high_ke_xy,
                width_px=width,
            )
        try:
            sample = sample_xps_profile_from_surface(
                self._values_stack(item, display),
                display,
                width_px=width,
                scale=scale,
            )
            energy, mode, scale = self._xps_display_axis(
                window,
                scale,
                sample.kinetic_energy,
            )
        except Exception as exc:
            logger.log(logging.ERROR if show_errors else logging.DEBUG, "XPS profile failed", exc_info=True)
            if show_errors:
                QMessageBox.critical(self, "XPS profile error", str(exc))
            return
        axis_label = xps_axis_label(mode)
        metadata = self._xps_profile_metadata(
            item, int(display.current_index), sample, scale, mode
        )
        window.set_profile(
            energy,
            sample.profile,
            frame_value=item.stack.z_value(display.current_index),
            stack_name=self._part_name(item, display),
            line_points=(sample.start_xy, sample.end_xy),
            profile_width=sample.width_px,
            x_label=axis_label,
            source_name=item.original_stack.name,
            analysis_metadata=metadata,
        )
        self._refresh_xps_trace_marker(display, window)
        self.update_xps_profile_comparison(window)
        self._set_1d_operations_target(window)
        if bring_to_front:
            self._show_graph_linked_window(window, display)
        elif not window.isVisible():
            window.show()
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
            item = self.experiment.get(str(getattr(display, "item_id", "")))
            if item is None or item.stack is None:
                if show_errors:
                    QMessageBox.information(
                        self,
                        "Plane profile source missing",
                        "The source image for this plane profile is no longer available.",
                    )
                return
        if not self._has_profile_line(display, follows=source_display is not None and not show_errors):
            if show_errors:
                self._arm_profile_drawing(
                    display,
                    "line",
                    "plane",
                    "Draw a line ROI in the active image window, then "
                    "the plane profile will be plotted.",
                )
            return
        width = self._window_profile_width(self.line_slice_window)
        display.set_line_width(width)
        try:
            start_xy, end_xy = display.viewer.get_line_profile_points()
            start_px, end_px = item.stack.physical_line_to_pixel(
                start_xy,
                end_xy,
            )
            values = self._values_stack(item, display)
            period = sampled_angle_period(values, values.data)
            distance_px, slice_image = line_slice_from_stack(
                values.data,
                start_px,
                end_px,
                width_px=width,
                samples=item.stack.line_samples_px(start_xy, end_xy),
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
                "y_label": item.stack.axis_label("z"),
                "distance_axis_attrs": self._distance_axis_attrs(item, start_xy, end_xy),
                "z_axis_attrs": dict(
                    item.stack.data_array.coords["z"].attrs
                ),
            },
        )
        slice_window.set_slice(
            distance,
            item.stack.z_coords,
            slice_image,
            stack_name=self._part_name(item, display),
            line_points=(start_xy, end_xy),
            profile_width=width,
            x_label=item.stack.distance_label(start_xy, end_xy),
            y_label=item.stack.axis_label("z"),
            source_name=item.original_stack.name,
            analysis_metadata=metadata,
        )
        slice_window.set_current_value(
            item.stack.z_value(display.current_index)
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
        metadata = window._analysis_metadata
        distance = np.asarray(window._x, dtype=np.float64)
        distance_attrs = dict(metadata["result"]["distance_axis_attrs"])
        if window.is_calibrated():
            # Save what the user sees: distances in calibrated units.
            distance = distance * float(window.x_scale())
            distance_attrs.update(
                {
                    "units": window.calibration_unit(),
                    "long_name": "calibrated distance",
                    "calibration_scale": float(window.x_scale()),
                    "calibration_reference": float(
                        window._calibration_reference[0]
                    ),
                }
            )
            metadata = deepcopy(metadata)
            metadata["result"].update(
                x_label=window.plot_widget.getAxis("bottom").labelText,
                distance_axis_attrs=distance_attrs,
            )
        profile = line_profile_data_array(
            distance,
            window._y,
            metadata=metadata,
            distance_attrs=distance_attrs,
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

    def save_xps_profile(
        self,
        window: XPSProfileWindow | None = None,
    ) -> None:
        window = window or self.xps_profile_window
        if (
            window is None
            or window._x.size == 0
            or window._y.size == 0
            or not isinstance(window._analysis_metadata, dict)
        ):
            return
        self.xps_profile_window = window
        metadata = window._analysis_metadata
        profile = line_profile_data_array(
            window._x,
            window._y,
            metadata=metadata,
            distance_attrs=metadata["result"]["distance_axis_attrs"],
        )
        item = self._save_line_analysis(
            profile,
            name=f"{window._source_name}_xps",
            kind="line profile",
        )
        metadata = self._annotate_saved_analysis(
            item,
            show_on_source=False,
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
        metadata = window._analysis_metadata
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

    def _save_profile_operation(
        self,
        window,
        profile_type: str,
        x_values,
        result_values,
        result_name: str,
        details: dict,
        *,
        display: bool = True,
        show_on_source: bool = True,
    ) -> ExperimentItem | None:
        if window is None or not isinstance(window._analysis_metadata, dict):
            return None
        x = np.asarray(x_values, dtype=np.float64)
        values = np.asarray(result_values, dtype=np.float64)
        if x.ndim != 1 or values.shape != x.shape or x.size == 0:
            QMessageBox.warning(
                self,
                "Cannot save line operation",
                "The calculated profile has an invalid shape.",
            )
            return
        metadata = deepcopy(window._analysis_metadata)
        parameters = dict(metadata.get("parameters", {}))
        operation_details = deepcopy(dict(details))
        if (
            "w2" in operation_details.get("variables", [])
            and window.comparison_enabled()
        ):
            operation_details["comparison_path"] = window.comparison_path()
        parameters["profile_operation"] = operation_details
        metadata["parameters"] = parameters
        result_metadata = dict(metadata.get("result", {}))
        result_metadata["derived_profile_name"] = str(result_name)
        result_metadata["operation_source"] = "live_profile_window"
        metadata["result"] = result_metadata

        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", plain_digits(result_name)).strip("_")
        safe_name = safe_name or "operation"
        if profile_type == "line":
            profile = line_profile_data_array(
                x,
                values,
                metadata=metadata,
                distance_attrs=result_metadata.get(
                    "distance_axis_attrs",
                    {"long_name": "distance"},
                ),
            )
            kind = "line profile"
            suffix = "lprof"
        else:
            axis = "t" if metadata.get("analysis_type") == "t_profile" else "z"
            profile = z_profile_data_array(
                x,
                values,
                metadata=metadata,
                z_attrs=result_metadata.get(
                    f"{axis}_axis_attrs",
                    {"long_name": axis},
                ),
                axis=axis,
            )
            kind = f"{axis} profile"
            suffix = f"{axis}prof"
        item = self._save_line_analysis(
            profile,
            name=f"{window._source_name}_{safe_name}_{suffix}",
            kind=kind,
        )
        annotated = self._annotate_saved_analysis(
            item, show_on_source=show_on_source
        )
        self._refresh_profile_overview_for_metadata(annotated)
        if display:
            self.display_experiment_item(item.item_id)
        return item

    def _save_1d_profile_operation(
        self,
        target,
        profile_type: str,
        x_values,
        result_values,
        result_name: str,
        details: dict,
        *,
        display: bool = True,
        show_on_source: bool = True,
    ) -> ExperimentItem | None:
        """Save the result of a 1D operation next to its profile; returns
        the saved item (None when nothing was saved)."""
        if isinstance(target, SavedProfileWindow):
            return self._save_saved_profile_operation(
                target,
                x_values,
                result_values,
                result_name,
                details,
                display=display,
                show_on_source=show_on_source,
            )
        if isinstance(target, SavedProfilesOverviewWindow):
            payload = target.operation_result_payload(
                x_values,
                result_values,
                result_name,
                details,
            )
            if payload is None:
                return None
            return self._save_overview_profile_operation(
                *payload, display=display, show_on_source=show_on_source
            )
        return self._save_profile_operation(
            target,
            profile_type,
            x_values,
            result_values,
            result_name,
            details,
            display=display,
            show_on_source=show_on_source,
        )

    def _result_saver(self, target, profile_type: str):
        """``_save_1d_profile_operation`` for the curve ``target`` shows now.
        Peak fitting, Baseline and Background stay open while a live profile
        goes on to other areas and images, the overview to other profiles
        and a complex curve to its other parts: what they save belongs to
        the curve they were opened on."""
        if isinstance(target, SavedProfileWindow):
            part = target.shown_part()
            curve = SimpleNamespace(item_id=target.item_id, shown_part=lambda: part)
            return partial(self._save_saved_profile_operation, curve)
        if isinstance(target, SavedProfilesOverviewWindow):
            kind, item_id, *_result, inputs = target.operation_result_payload(
                None, None, "", {}
            )
            return lambda x, y, name, details, **shown: (
                self._save_overview_profile_operation(
                    kind, item_id, x, y, name, {**details, **inputs}, **shown
                )
            )
        curve = SimpleNamespace(
            _analysis_metadata=deepcopy(target._analysis_metadata),
            _source_name=target._source_name,
        )
        return partial(self._save_profile_operation, curve, profile_type)

    def _save_saved_profile_operation(
        self,
        window: SavedProfileWindow,
        x_values,
        result_values,
        result_name: str,
        details: dict,
        *,
        display: bool = True,
        show_on_source: bool = True,
        parent_id: str | None = None,
    ) -> ExperimentItem | None:
        """Save the result of a 1D operation on a saved profile (the
        ``item_id`` of ``window``) in the current folder or ``parent_id``."""
        item = self.experiment.get(window.item_id)
        if item is None:
            self._say_dataset_gone("1D Data Processing")
            return None
        if item.profile is None:
            return None
        part = self._profile_part(item, window)
        if part is not None:
            # Complex values: the tool worked on the part shown, named so.
            details = {**dict(details), "complex_part": part.record()}
            result_name = f"{part.suffix()}_{result_name}"
        x = np.asarray(x_values, dtype=np.float64)
        values = np.asarray(result_values, dtype=np.float64)
        if x.ndim != 1 or values.shape != x.shape or x.size == 0:
            QMessageBox.warning(
                self,
                "Cannot save line operation",
                "The calculated profile has an invalid shape.",
            )
            return None
        metadata = get_analysis_metadata(item)
        if not isinstance(metadata, dict):
            # A profile loaded from a file (an Igor wave, say) has no
            # analysis record: save the result as a profile like it.
            saved = self._save_plain_profile_operation(
                item, x, values, result_name, details, parent_id=parent_id
            )
            if display:
                self.display_experiment_item(saved.item_id)
            return saved
        metadata = deepcopy(metadata)
        parameters = dict(metadata.get("parameters", {}))
        operation_details = deepcopy(dict(details))
        operation_details["input_profiles"] = [
            {
                "variable": "w1",
                "item_id": item.item_id,
                "name": item.name,
            }
        ]
        parameters["profile_operation"] = operation_details
        metadata["parameters"] = parameters
        result_metadata = dict(metadata.get("result", {}))
        result_metadata["derived_profile_name"] = str(result_name)
        result_metadata["operation_source"] = "saved_profile_window"
        metadata["result"] = result_metadata

        axis_name = item.profile.dims[0]
        axis_attrs = dict(item.profile.coords[axis_name].attrs)
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", plain_digits(result_name)).strip("_")
        safe_name = safe_name or "operation"
        analysis_type = str(metadata.get("analysis_type", item.kind))
        if analysis_type in {"z_profile", "t_profile"} or item.kind.casefold().startswith("z"):
            axis = "t" if analysis_type == "t_profile" else "z"
            profile = z_profile_data_array(
                x,
                values,
                metadata=metadata,
                z_attrs=axis_attrs,
                axis=axis,
            )
            kind = f"{axis} profile"
            suffix = f"{axis}prof"
        else:
            profile = line_profile_data_array(
                x,
                values,
                metadata=metadata,
                distance_attrs=axis_attrs,
            )
            kind = "line profile"
            suffix = "lprof"
        saved = self._save_line_analysis(
            profile,
            name=f"{item.name}_{safe_name}_{suffix}",
            kind=kind,
            parent_id=parent_id,
        )
        annotated = self._annotate_saved_analysis(
            saved, show_on_source=show_on_source
        )
        self._refresh_profile_overview_for_metadata(annotated)
        if display:
            self.display_experiment_item(saved.item_id)
        return saved

    def _save_plain_profile_operation(
        self,
        item: ExperimentItem,
        x: np.ndarray,
        values: np.ndarray,
        result_name: str,
        details: dict,
        *,
        inputs: list[dict] | None = None,
        parent_id: str | None = None,
        y_label: str = "",
    ) -> ExperimentItem:
        """The result of a 1D operation on a profile without an analysis
        record: a profile with the source's axis, units and kind, and the
        operation under ``PROFILE_OPERATION_METADATA_KEY`` (with ``inputs``
        as its input profiles, else the source). ``y_label``: what it is,
        when that is not what the source was."""
        source = item.profile
        axis_name = source.dims[0]
        attrs = {
            key: deepcopy(value)
            for key, value in source.attrs.items()
            if key != PROFILE_OPERATION_METADATA_KEY
        }
        part = details.get("complex_part") if isinstance(details, dict) else None
        if isinstance(part, dict) and part.get("part") == "phase":
            attrs["units"] = str(part.get("phase_units", "rad"))
        fit = details.get(PEAK_FIT_METADATA_KEY)
        if details.get("operation") in {"normalize", "xmcd_sum_rules"} or (
            isinstance(fit, dict) and fit.get("normalization")
        ):  # divided by its mean, its maximum or its edge step
            attrs.pop("units", None)
        if y_label:
            attrs["long_name"] = y_label
        operation = deepcopy(dict(details))
        operation["input_profiles"] = deepcopy(inputs) if inputs else [
            {"variable": "w1", "item_id": item.item_id, "name": item.name}
        ]
        attrs[PROFILE_OPERATION_METADATA_KEY] = operation
        profile = xr.DataArray(
            np.asarray(values, dtype=np.float64),
            dims=(axis_name,),
            coords={
                axis_name: xr.DataArray(
                    np.asarray(x, dtype=np.float64),
                    dims=(axis_name,),
                    attrs=dict(source.coords[axis_name].attrs)
                    if axis_name in source.coords
                    else {},
                )
            },
            attrs=attrs,
            name=source.name,
        )
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", plain_digits(result_name)).strip("_")
        return self._save_line_analysis(
            profile,
            name=f"{item.name}_{safe_name or 'operation'}",
            kind=str(item.kind or "profile"),
            parent_id=parent_id,
        )

    def _profile_target_axis_labels(self, target) -> tuple[str, str]:
        if isinstance(target, SavedProfilesOverviewWindow):
            ordered = target._ordered_operation_items()
            if ordered:
                metadata = get_analysis_metadata(ordered[0])
                result = (
                    metadata.get("result", {})
                    if isinstance(metadata, dict)
                    else {}
                )
                axis_name = self._profile_axis_label(ordered[0].profile)
                return (
                    str(result.get("x_label", axis_name)),
                    str(result.get("y_label", "Signal")),
                )
            return ("x", "Signal")
        if isinstance(target, SavedProfileWindow):
            item = self.experiment.get(target.item_id)
            metadata = get_analysis_metadata(item) if item is not None else None
            result = metadata.get("result", {}) if isinstance(metadata, dict) else {}
            if item is not None and item.profile is not None:
                axis_name = self._profile_axis_label(item.profile)
            else:
                axis_name = "x"
            return (
                str(result.get("x_label", axis_name)),
                str(result.get("y_label", "Signal")),
            )
        return (
            str(getattr(target, "_x_label", "x")),
            str(getattr(target, "_y_label", "Signal")),
        )

    def open_profile_baseline_subtraction(
        self,
        target=None,
        profile_type: str = "line",
    ) -> None:
        target = target or self._one_d_operations_target
        if target is None or not callable(
            getattr(target, "_operation_profile_data", None)
        ):
            QMessageBox.information(
                self,
                "No 1D profile",
                "Activate a line, XPS, Z, or saved profile before opening "
                "Baseline Controls.",
            )
            return
        x_values, y_values, _extra = target._operation_profile_data()
        x = np.asarray(x_values, dtype=np.float64)
        y = np.asarray(y_values, dtype=np.float64)
        if x.ndim != 1 or y.shape != x.shape or x.size == 0:
            QMessageBox.information(
                self,
                "No 1D profile",
                "The active profile has no valid data to process.",
            )
            return
        x_label, y_label = self._profile_target_axis_labels(target)
        window = BaselineSubtractionWindow(
            x,
            y,
            source_name=self._profile_target_label(target),
            x_label=x_label,
            y_label=y_label,
            parent=self,
        )
        window.result_ready.connect(self._result_saver(target, profile_type))
        window.closed.connect(self._remove_profile_baseline_window)
        self.profile_baseline_windows.append(window)
        place_beside(window, self._placement_anchor())
        window.show()
        window.raise_()
        window.activateWindow()

    def _remove_profile_baseline_window(
        self,
        window: BaselineSubtractionWindow,
    ) -> None:
        if window in self.profile_baseline_windows:
            self.profile_baseline_windows.remove(window)

    def open_xps_background_subtraction(
        self,
        target=None,
        profile_type: str = "line",
    ) -> None:
        target = target or self._one_d_operations_target
        if target is None or not callable(
            getattr(target, "_operation_profile_data", None)
        ):
            QMessageBox.information(
                self,
                "No 1D profile",
                "Activate a line, XPS, Z, or saved profile before opening "
                "XPS Background Controls.",
            )
            return
        x_values, y_values, _extra = target._operation_profile_data()
        x = np.asarray(x_values, dtype=np.float64)
        y = np.asarray(y_values, dtype=np.float64)
        if x.ndim != 1 or y.shape != x.shape or x.size == 0:
            QMessageBox.information(
                self,
                "No 1D profile",
                "The active profile has no valid data to process.",
            )
            return
        x_label, y_label = self._profile_target_axis_labels(target)
        window = XPSBackgroundSubtractionWindow(
            x,
            y,
            source_name=self._profile_target_label(target),
            x_label=x_label,
            y_label=y_label,
            parent=self,
        )
        window.result_ready.connect(self._result_saver(target, profile_type))
        window.closed.connect(self._remove_xps_background_window)
        self.xps_background_windows.append(window)
        place_beside(window, self._placement_anchor())
        window.show()
        window.raise_()
        window.activateWindow()

    def _remove_xps_background_window(
        self,
        window: XPSBackgroundSubtractionWindow,
    ) -> None:
        if window in self.xps_background_windows:
            self.xps_background_windows.remove(window)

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
            return
        region = self._selection_region(
            item, display, "t profile", quiet=not show_errors,
            off_image=not show_errors and self._follows(self.t_profile_window, item),
        )
        if region is None:
            return
        mask, geometry_metadata, roi_phys = region
        full = item.full_stack
        layer = int(display.current_index)
        mode = str(self.processing.cmb_zprofile_stat.currentData() or "mean")
        if np.any(mask):
            values = chunk_ops.t_profile(
                full, mask, layer, statistic=mode, part=self._shown_part(item, display)
            )
        else:
            self._say_area_off_image(self.t_profile_window, "t profile")
            values = np.full(full.n_chunks, np.nan)
        if mode == "mean":
            y_label, statistic, export_name = "Mean value", "mean value", "mean_value"
        else:
            y_label, statistic, export_name = "Summed ROI intensity", "summed intensity", "summed_roi_intensity"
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
        window.set_profile(
            values,
            full.t_coords,
            roi_phys,
            self._part_name(item, display),
            x_label=full.axis_label("t"),
            y_label=y_label,
            title=f"{y_label} vs t (layer {layer}, {layer_text})",
            statistic_text=statistic,
            export_column_name=export_name,
            source_name=item.original_stack.name,
            analysis_metadata=metadata,
        )
        window.set_current_frame(item.current_chunk, raw_value=full.t_value(item.current_chunk))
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
        self.statusBar().showMessage("Plane-profile line ROI ready.")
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
        self._last_measurement_surface = "image"
        # The image's report window the plane profile's Measure is shown in.
        self._plane_measurement_report = None
        self._pending_line_profile_width = plot_defaults().line_profile_width
        self._saved_z_profile_parameters: dict | None = None
        self._saved_line_profile_parameters: dict | None = None
        self._saved_xps_profile_parameters: dict | None = None
        self._pending_profile_after_draw: dict[str, str] = {}
