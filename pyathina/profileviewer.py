from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QLabel,
    QMainWindow,
    QVBoxLayout,
    QWidget,
)

from pyathina.plot_defaults import show_grid
from pyathina.theme import apply_plot_theme, set_label_role
from pyathina.lineprofile import LineProfileWindow
from pyathina.profile_graph import ProfileGraphMixin
from pyathina.profile_measurement import style_measurement_state
from pyathina.profile_operations import ProfileDropPlotWidget
from pyathina.toolbar import Toolbar, ToolButton


class SavedProfileWindow(ProfileGraphMixin, QMainWindow):
    """Read-only viewer for a profile stored in the experiment."""

    closed = pyqtSignal(str)
    source_geometry_toggled = pyqtSignal(str, bool)
    show_all_requested = pyqtSignal(str)
    profiles_dropped = pyqtSignal(object)

    def __init__(
        self,
        item_id: str,
        name: str,
        x,
        y,
        *,
        x_label: str,
        y_label: str,
        profile_type: str,
        source_name: str,
        annotation_color: str = "#000000",
        annotation_visible: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.item_id = str(item_id)
        self._profile_name = str(name)
        self.profile_type = str(profile_type)  # e.g. "xps profile"
        self._x = np.asarray(x, dtype=np.float64).copy()
        self._y = np.asarray(y, dtype=np.float64).copy()
        self._annotation_color = str(annotation_color)
        self._x_scale = 1.0
        self._y_scale = 1.0
        self._scale_kind: str | None = None
        self._calibration_reference: tuple[float, float] | None = None
        self._measure_points_raw: list[tuple[float, float]] = []
        self._measure_items: list[pg.GraphicsObject] = []
        self._measure_guides: list[pg.PlotDataItem] = []
        self._measure_crosshairs: list[dict] = []
        self._marked_measurements_raw: list[
            tuple[tuple[float, float], tuple[float, float], str]
        ] = []
        self._marked_measurement_items: list[pg.GraphicsObject] = []
        self._average_positions_raw: list[float] = []
        self._average_items: list[pg.GraphicsObject] = []
        self._syncing_measure_buttons = False
        self._scale_annotation_raw: tuple[
            tuple[float, float], tuple[float, float]
        ] | None = None
        self._scale_annotation_items: list[pg.GraphicsObject] = []
        self._init_profile_graph_state()

        self.resize(900, 560)
        self._update_window_title()

        central = QWidget(self)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(8, 8, 8, 8)

        self.info_label = QLabel(
            f"Saved {profile_type} | Source: {source_name} | "
            f"Points: {self._y.size}"
        )
        self.info_label.setWordWrap(True)
        self.chk_show_source = ToolButton(
            "On image", "source", checkable=True,
            tooltip="Show the acquisition geometry on the source image",
        )
        self.chk_show_source.setChecked(bool(annotation_visible))
        self.btn_show_all = ToolButton(
            "All saved", "grid", tooltip="Show all saved profiles"
        )
        self._create_profile_graph_controls()
        self.btn_measure = ToolButton(
            "Measure", "measure", checkable=True,
            tooltip="Measure distances with two cursors",
        )
        self.btn_measure_avg = ToolButton(
            "Spacing", "spacing", checkable=True,
            tooltip="Measure consecutive line spacings and report statistics",
        )
        self.btn_set_scale = ToolButton(
            "Scale", "scale", tooltip="Set the scale from the two cursors"
        )
        self.btn_set_scale.setEnabled(False)
        self.btn_mark_distance = ToolButton(
            "Mark Δ", "mark",
            tooltip="Click to mark Δx. Hold Shift while clicking to mark Δy.",
        )
        self.btn_mark_distance.setEnabled(False)
        self.btn_reciprocal_mode = ToolButton(
            "Reciprocal", "reciprocal", checkable=True,
            tooltip="Report reciprocal (1/x) distances instead of direct ones.",
        )
        self.btn_clear_measurements = ToolButton(
            "Clear", "clear",
            tooltip="Remove every Mark Δ, spacing line and scale label; the "
            "cursors go back into view.",
        )
        self._measurement_detail_buttons = (
            self.btn_measure_avg,
            self.btn_set_scale,
            self.btn_mark_distance,
            self.btn_reciprocal_mode,
            self.btn_clear_measurements,
        )
        for button in self._measurement_detail_buttons:
            button.hide()
        self.toolbar = Toolbar()
        self.toolbar.add_group(self.chk_show_source, self.btn_show_all)
        self.toolbar.add_group(self.btn_measure, self.btn_process)
        self.toolbar.add_group(self.btn_curve_menu, self.btn_style)
        self.toolbar.add_end(self.btn_copy_figure)
        self.measurement_toolbar = Toolbar()
        self.measurement_toolbar.add_group(self.btn_measure_avg)
        self.measurement_toolbar.add_group(
            self.btn_set_scale,
            self.btn_mark_distance,
            self.btn_reciprocal_mode,
            self.btn_clear_measurements,
        )
        self.measurement_toolbar.hide()

        self.measurement_label = QLabel("Measurement off — enable Measure")
        self.measurement_label.setWordWrap(True)
        self.measurement_label.hide()
        self.scale_status_label = QLabel()
        set_label_role(self.scale_status_label, "hint")
        self.scale_status_label.setWordWrap(True)

        self.plot_widget = ProfileDropPlotWidget()
        apply_plot_theme(self.plot_widget)
        self.plot_widget.setLabel("bottom", str(x_label))
        self._refresh_scale_hint()
        self.plot_widget.setLabel("left", str(y_label))
        self.plot_widget.setTitle(self._profile_name)
        show_grid(self.plot_widget)
        self.plot_widget.setMenuEnabled(True)
        self.legend = self.plot_widget.addLegend(offset=(10, 10))
        self.curve = self.plot_widget.plot(
            self._x,
            self._y,
            symbol=None,
            connect="finite",
        )
        self._profile_graph_apply_target_style("main")
        self.legend.hide()
        self.plot_widget.getViewBox().sigRangeChanged.connect(
            self._sync_measurement_edge_handles
        )
        self.plot_widget.autoRange()

        layout.addWidget(self.info_label)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.measurement_toolbar)
        layout.addWidget(self.measurement_label)
        layout.addWidget(self.plot_widget, stretch=1)
        layout.addWidget(self.scale_status_label)
        self.setCentralWidget(central)
        self._update_scale_status()
        self.chk_show_source.toggled.connect(
            lambda visible: self.source_geometry_toggled.emit(
                self.item_id,
                bool(visible),
            )
        )
        self.btn_show_all.clicked.connect(
            lambda: self.show_all_requested.emit(self.item_id)
        )
        self._connect_profile_graph_controls()
        self.btn_measure.toggled.connect(self._measure_toggled)
        self.btn_measure_avg.toggled.connect(self._measure_average_toggled)
        self.btn_set_scale.clicked.connect(self._show_scale_dialog)
        self.btn_mark_distance.clicked.connect(self.mark_distance)
        self.btn_reciprocal_mode.toggled.connect(
            self._reciprocal_mode_toggled
        )
        self.btn_clear_measurements.clicked.connect(self.clear_measurements)
        self.plot_widget.scene().sigMouseClicked.connect(
            self._plot_mouse_clicked
        )
        self.plot_widget.profile_ids_dropped.connect(self.profiles_dropped)

    def set_profile_name(self, name: str) -> None:
        self._profile_name = str(name)
        self._update_window_title()
        self.plot_widget.setTitle(self._profile_name)
        self._refresh_profile_legend()

    def set_profile(self, x, y, *, x_label: str | None = None) -> None:
        self._x = np.asarray(x, dtype=np.float64).copy()
        self._y = np.asarray(y, dtype=np.float64).copy()
        self.curve.setData(self._x, self._y)
        self._profile_graph_apply_target_style("main")
        if x_label is not None:
            self.plot_widget.setLabel("bottom", str(x_label))
            self._refresh_scale_hint()
        self.plot_widget.autoRange()

    def autoscale(self) -> None:
        self.plot_widget.enableAutoRange(x=True, y=True)
        self.plot_widget.autoRange()
        self.plot_widget.enableAutoRange(x=False, y=False)

    def _operation_profile_data(self):
        return self._profile_graph_operation_data(self._x, self._y)

    x_scale = LineProfileWindow.x_scale
    y_scale = LineProfileWindow.y_scale
    _show_scale_dialog = LineProfileWindow._show_scale_dialog
    calibrate_current_measurement = (
        LineProfileWindow.calibrate_current_measurement
    )
    set_axis_scales = LineProfileWindow.set_axis_scales
    _refresh_measurement_outputs = (
        LineProfileWindow._refresh_measurement_outputs
    )
    reset_scale = LineProfileWindow.reset_scale
    _update_scale_status = LineProfileWindow._update_scale_status
    _scale_hint = LineProfileWindow._scale_hint
    _refresh_scale_hint = LineProfileWindow._refresh_scale_hint
    _reciprocal_mode_toggled = LineProfileWindow._reciprocal_mode_toggled
    _measure_log_mode_changed = LineProfileWindow._measure_log_mode_changed
    _reported_distance = LineProfileWindow._reported_distance
    _distance_name = LineProfileWindow._distance_name
    _measure_toggled = LineProfileWindow._measure_toggled
    _measure_average_toggled = LineProfileWindow._measure_average_toggled
    _default_measurement_mode_active = (
        LineProfileWindow._default_measurement_mode_active
    )
    _update_measurement_action_states = (
        LineProfileWindow._update_measurement_action_states
    )
    _update_measurement_controls_visibility = (
        LineProfileWindow._update_measurement_controls_visibility
    )
    _plot_mouse_clicked = LineProfileWindow._plot_mouse_clicked
    _add_measurement_point = LineProfileWindow._add_measurement_point
    _remove_items = LineProfileWindow._remove_items
    _clamped_measurement_point = LineProfileWindow._clamped_measurement_point
    _sync_measurement_edge_handles = (
        LineProfileWindow._sync_measurement_edge_handles
    )
    _redraw_measurement = LineProfileWindow._redraw_measurement
    _update_cursor_measurement_label = (
        LineProfileWindow._update_cursor_measurement_label
    )
    _scaled_measurement_point = LineProfileWindow._scaled_measurement_point
    _crosshair_target_moved = LineProfileWindow._crosshair_target_moved
    _move_crosshair = LineProfileWindow._move_crosshair
    mark_distance = LineProfileWindow.mark_distance
    show_scale_annotation = LineProfileWindow.show_scale_annotation
    _redraw_scale_annotation = LineProfileWindow._redraw_scale_annotation
    _redraw_marked_measurements = (
        LineProfileWindow._redraw_marked_measurements
    )
    _add_average_position = LineProfileWindow._add_average_position
    average_distances = LineProfileWindow.average_distances
    average_axis_distances = LineProfileWindow.average_axis_distances
    _redraw_average_measurements = (
        LineProfileWindow._redraw_average_measurements
    )
    _update_average_statistics = LineProfileWindow._update_average_statistics
    clear_measurements = LineProfileWindow.clear_measurements

    def _update_window_title(self) -> None:
        self.setWindowTitle(f"Saved profile - {self._profile_name}")

    def closeEvent(self, event) -> None:
        self.closed.emit(self.item_id)
        super().closeEvent(event)
