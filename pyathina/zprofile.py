from __future__ import annotations

from copy import deepcopy

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from pyathina.curve_drawing import ProfileCurve
from pyathina.plot_defaults import show_grid
from pyathina.theme import apply_plot_theme, set_label_role
from pyathina.toolbar import Toolbar, ToolButton
from pyathina.formatting import compact_number
from pyathina.info_cursor import LogModeWatcher, log_axes
from pyathina.ui_features import CompactDoubleSpinBox, run_dialog
from pyathina.profile_operations import (
    ProfileDropPlotWidget,
    ProfileOperationsBar,
    branch_of,
)
from pyathina.live_profile import LiveProfileHideMixin, scale_basis
from pyathina.plot_options import curve_on_axes, shows_own_x
from pyathina.models import is_uneven, runs_one_way
from pyathina.profile_graph import ProfileGraphMixin
from pyathina.lineprofile import DISTANCE_DECIMALS, LineProfileWindow, scale_still_holds
from pyathina.place_fields import PlaceRow
from pyathina.plain_text import html_text, plain_label
from pyathina.qt_signals import signals_blocked


class ZProfileScaleDialog(QDialog):
    """Set a linear display scale for the z-profile x-axis."""

    def __init__(
        self,
        *,
        point_count: int,
        start: float,
        step: float,
        end: float,
        calculated: str = "end",
        uneven: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Set z-profile scale")
        self._point_count = max(1, int(point_count))
        self._updating = False
        self._reset_requested = False

        layout = QFormLayout(self)
        note = QLabel(
            "Set two values; the selected third value is calculated by "
            "layer index. The source stack z-axis is unchanged."
            + (" The points are unevenly spaced and stay so: Step is their mean." if uneven else "")
        )
        note.setWordWrap(True)
        layout.addRow(note)

        self.spin_start = CompactDoubleSpinBox()
        self.spin_step = CompactDoubleSpinBox()
        self.spin_end = CompactDoubleSpinBox()
        for spin, value in (
            (self.spin_start, start),
            (self.spin_step, step),
            (self.spin_end, end),
        ):
            spin.setRange(-1.0e15, 1.0e15)
            spin.setDecimals(DISTANCE_DECIMALS)  # steps of 2e-10 s became 0
            spin.setSingleStep(1.0)
            spin.setValue(float(value))
            spin.valueChanged.connect(self._update_calculated_value)

        self.cmb_calculated = QComboBox()
        self.cmb_calculated.addItem("End", "end")
        self.cmb_calculated.addItem("Step", "step")
        self.cmb_calculated.addItem("Start", "start")
        index = self.cmb_calculated.findData(str(calculated))
        self.cmb_calculated.setCurrentIndex(max(0, index))
        self.cmb_calculated.currentIndexChanged.connect(
            self._update_calculated_value
        )

        layout.addRow("Start", self.spin_start)
        layout.addRow("Step", self.spin_step)
        layout.addRow("End", self.spin_end)
        layout.addRow("Calculate", self.cmb_calculated)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        reset_button = buttons.addButton(
            "Use source scale",
            QDialogButtonBox.ButtonRole.ResetRole,
        )
        reset_button.clicked.connect(self._request_reset)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)
        self._update_calculated_value()

    def calculated_field(self) -> str:
        return str(self.cmb_calculated.currentData() or "end")

    def reset_requested(self) -> bool:
        return self._reset_requested

    def scale_values(self) -> dict:
        self._update_calculated_value()
        return {
            "start": float(self.spin_start.value()),
            "step": float(self.spin_step.value()),
            "end": float(self.spin_end.value()),
            "calculated": self.calculated_field(),
        }

    def _request_reset(self) -> None:
        self._reset_requested = True
        self.accept()

    def _set_spin_value(
        self,
        spin: CompactDoubleSpinBox,
        value: float,
    ) -> None:
        with signals_blocked(spin):
            spin.setValue(float(value))

    def _update_calculated_value(self) -> None:
        if self._updating:
            return
        self._updating = True
        try:
            calculated = self.calculated_field()
            interval_count = max(0, self._point_count - 1)
            for name, spin in (
                ("start", self.spin_start),
                ("step", self.spin_step),
                ("end", self.spin_end),
            ):
                spin.setEnabled(name != calculated)
            start = float(self.spin_start.value())
            step = float(self.spin_step.value())
            end = float(self.spin_end.value())
            if calculated == "end":
                self._set_spin_value(
                    self.spin_end,
                    start + step * interval_count,
                )
            elif calculated == "step":
                value = 0.0 if interval_count == 0 else (
                    end - start
                ) / interval_count
                self._set_spin_value(self.spin_step, value)
            elif calculated == "start":
                self._set_spin_value(
                    self.spin_start,
                    end - step * interval_count,
                )
        finally:
            self._updating = False


class ZProfileWindow(ProfileGraphMixin, LiveProfileHideMixin, QMainWindow):
    graph_kind = "z"
    hidden = pyqtSignal()
    save_requested = pyqtSignal()
    comparison_requested = pyqtSignal()
    save_parameters_requested = pyqtSignal()
    restore_parameters_requested = pyqtSignal()
    layer_change_requested = pyqtSignal(int)
    operation_result_requested = pyqtSignal(object, object, str, object)
    profiles_dropped = pyqtSignal(object)

    # The title says what the curve is of the area; None: not known.
    _TITLES = {None: "Z profile", "mean": "Z profile (mean)", "sum": "Z profile (sum)"}

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(self._TITLES[None])
        self.resize(900, 560)

        self._raw_x = np.array([], dtype=np.float64)
        self._x = np.array([], dtype=np.float64)
        self._y = np.array([], dtype=np.float64)
        self._stack_name = ""
        self._roi = None
        self._x_label = "z"
        self._y_label = "Value"
        self._title = ""
        self._export_column_name = "value"
        self._source_name = ""
        self._analysis_metadata = None
        self._annotation_color = "#000000"
        self._comparison_x = np.array([], dtype=np.float64)
        self._comparison_y = np.array([], dtype=np.float64)
        self._comparison_label = "comparison dataset"
        self._x_scale = 1.0
        self._y_scale = 1.0
        self._scale_kind: str | None = None
        self._calibration_reference: tuple[float, float] | None = None
        self._measure_points_raw: list[tuple[float, float]] = []
        self._measure_items = []
        self._measure_guides = []
        self._measure_crosshairs: list[dict] = []
        self._marked_measurements_raw = []
        self._marked_measurement_items = []
        self._average_positions_raw: list[float] = []
        self._average_items = []
        self._syncing_measure_buttons = False
        self._scale_annotation_raw = None
        self._scale_annotation_items = []
        self._init_profile_graph_state()
        self._comparison_raw_x = np.array([], dtype=np.float64)
        self._comparison_by_layer = False  # its axis cannot be matched with the stack's
        self._z_display_scale: dict | None = None
        self._z_scale_calculated = "end"
        self._current_frame_index: int | None = None
        self._current_raw_value: float | None = None
        self._last_requested_frame_index: int | None = None

        central = QWidget(self)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.setSpacing(4)

        self.btn_save_profile = ToolButton(
            "Save", "save", primary=True,
            tooltip="Save this profile to the Data Browser",
        )
        self.btn_save_profile.setEnabled(False)
        self.btn_save_parameters = QPushButton("Save parameters")
        self.btn_restore_parameters = QPushButton("Restore parameters")
        self.btn_parameter_menu = ToolButton(
            "Presets", "presets", tooltip="Save or restore the profile settings"
        )
        parameter_menu = QMenu(self.btn_parameter_menu)
        save_parameters_action = QAction("Save current parameters", parameter_menu)
        restore_parameters_action = QAction("Restore saved parameters", parameter_menu)
        parameter_menu.addAction(save_parameters_action)
        parameter_menu.addAction(restore_parameters_action)
        self.btn_parameter_menu.set_menu(parameter_menu)
        save_parameters_action.triggered.connect(self.btn_save_parameters.click)
        restore_parameters_action.triggered.connect(
            self.btn_restore_parameters.click
        )
        self.btn_set_z_scale = ToolButton(
            "Set scale", "calibrate",
            tooltip="Set the displayed z-profile x-axis scale without changing "
            "the source stack.",
        )
        self.chk_compare_profile = ToolButton(
            "Compare", "compare", checkable=True,
            tooltip="Compare with another dataset",
        )
        self.btn_measure = ToolButton(
            "Measure", "measure", checkable=True,
            tooltip="Measure distances with two cursors",
        )
        self._create_profile_graph_controls()
        self.edit_compare_path = QLineEdit()
        self.edit_compare_path.setPlaceholderText("root/folder/dataset")
        self.edit_compare_path.setEnabled(False)
        self.edit_compare_path.setVisible(False)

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
        self.toolbar.add_group(self.btn_parameter_menu)
        self.toolbar.add_group(
            self.btn_set_z_scale,
            self.btn_measure,
            self.chk_compare_profile,
            self.btn_process,
        )
        self.toolbar.add_group(self.btn_curve_menu, self.btn_style)
        self.toolbar.add_end(self.btn_copy_figure, self.btn_save_profile)
        self.measurement_toolbar = Toolbar()
        self.measurement_toolbar.add_group(self.btn_measure_avg)
        self.measurement_toolbar.add_group(
            self.btn_set_scale,
            self.btn_mark_distance,
            self.btn_reciprocal_mode,
            self.btn_clear_measurements,
        )
        self.measurement_toolbar.hide()

        self.info_label = plain_label("No z profile yet: draw a region on an image stack and plot its z-profile.")
        self.info_label.setWordWrap(True)
        self.z_scale_note = QLabel()
        self.z_scale_note.setWordWrap(True)
        set_label_role(self.z_scale_note, "hint")
        self.measurement_label = QLabel()
        self.measurement_label.setWordWrap(True)
        self.measurement_label.hide()
        self.scale_status_label = QLabel()
        set_label_role(self.scale_status_label, "hint")
        self.scale_status_label.setWordWrap(True)
        self._update_scale_status()
        self._update_z_scale_note()

        self.plot_widget = ProfileDropPlotWidget()
        apply_plot_theme(self.plot_widget)
        self.plot_widget.setLabel("left", self._y_label)
        self.plot_widget.setLabel("bottom", self._x_label)
        self._refresh_scale_hint()
        show_grid(self.plot_widget)
        self.plot_widget.setMenuEnabled(True)
        self.legend = self.plot_widget.addLegend(offset=(10, 10))
        self.curve = ProfileCurve([], [], symbol=None)
        self.plot_widget.addItem(self.curve)
        self._profile_graph_apply_target_style("main")
        self.legend.hide()
        self.current_index_line = pg.InfiniteLine(
            angle=90,
            movable=True,
            pen=pg.mkPen(
                "#d32f2f",
                style=Qt.PenStyle.DashLine,
                width=1.5,
            ),
        )
        self.current_index_line.setToolTip(
            "Drag to change the displayed layer in the source image."
        )
        self.plot_widget.addItem(self.current_index_line, ignoreBounds=True)
        self.current_index_line.hide()
        self.current_value_text = pg.TextItem(
            "",
            color="#d32f2f",
            anchor=(0.0, 0.0),
        )
        self.current_value_text.setZValue(30)
        self.plot_widget.addItem(self.current_value_text, ignoreBounds=True)
        self.current_value_text.hide()
        self.plot_widget.getViewBox().sigRangeChanged.connect(
            lambda *_: self._update_current_value_text_position()
        )
        self.plot_widget.getViewBox().sigRangeChanged.connect(
            self._sync_measurement_edge_handles
        )
        self.current_index_line.sigDragged.connect(
            self._current_marker_dragged
        )
        self.current_index_line.sigPositionChangeFinished.connect(
            self._current_marker_drag_finished
        )
        self._marker_log_watcher = LogModeWatcher(
            self.plot_widget.getPlotItem(), self._update_current_marker
        )
        self.comparison_view = pg.ViewBox()
        self.plot_widget.showAxis("right")
        self.plot_widget.scene().addItem(self.comparison_view)
        self.plot_widget.getAxis("right").linkToView(self.comparison_view)
        self.comparison_view.setXLink(self.plot_widget)
        self.comparison_curve = ProfileCurve(
            [],
            [],
            symbol=None,
            connect="finite",
        )
        self.comparison_view.addItem(self.comparison_curve)
        self._comparison_log_watcher = LogModeWatcher(
            self.plot_widget.getPlotItem(), self._comparison_log_mode_changed
        )
        self._profile_graph_apply_target_style("comparison")
        self.comparison_view.hide()
        self.plot_widget.getAxis("right").setLabel("Comparison")
        self.plot_widget.hideAxis("right")
        self._make_graph_look()
        self.plot_widget.getViewBox().sigResized.connect(
            self._update_comparison_view
        )
        self.operations_bar = ProfileOperationsBar(
            self.plot_widget,
            self._operation_profile_data,
            self,
        )
        self.operations_bar.result_ready.connect(
            self.operation_result_requested
        )
        self.operations_bar.remove_profile_requested.connect(
            self.remove_dropped_profile
        )
        self.plot_widget.profile_ids_dropped.connect(self.profiles_dropped)
        self.operations_bar.hide()

        self.places = PlaceRow(("Centre",), "area")
        self.places.take_before(self.toolbar)
        outer.addWidget(self.toolbar)
        outer.addWidget(self.measurement_toolbar)
        outer.addWidget(self.places)
        outer.addWidget(self.edit_compare_path)
        outer.addWidget(self.measurement_label)
        outer.addWidget(self.info_label)
        outer.addWidget(self.z_scale_note)
        outer.addWidget(self.plot_widget, stretch=1)
        outer.addWidget(self.scale_status_label)
        self.setCentralWidget(central)

        self.btn_save_profile.clicked.connect(self.save_requested)
        self.btn_save_parameters.clicked.connect(
            self.save_parameters_requested
        )
        self.btn_restore_parameters.clicked.connect(
            self.restore_parameters_requested
        )
        self.btn_set_z_scale.clicked.connect(self._show_z_scale_dialog)
        self.btn_measure.toggled.connect(self._measure_toggled)
        self.btn_measure_avg.toggled.connect(self._measure_average_toggled)
        self.btn_set_scale.clicked.connect(self._show_scale_dialog)
        self.btn_mark_distance.clicked.connect(self.mark_distance)
        self.btn_reciprocal_mode.toggled.connect(
            self._reciprocal_mode_toggled
        )
        self.btn_clear_measurements.clicked.connect(self.clear_measurements)
        self._connect_profile_graph_controls()
        self.plot_widget.scene().sigMouseClicked.connect(
            self._plot_mouse_clicked
        )
        self.chk_compare_profile.toggled.connect(
            self._comparison_toggled
        )
        self.edit_compare_path.editingFinished.connect(
            self.comparison_requested
        )
        self.edit_compare_path.returnPressed.connect(
            self.comparison_requested
        )

    def clear_profile(self) -> None:
        self.btn_measure.setChecked(False)
        self.operations_bar.cancel_region_operation()
        self.clear_dropped_profiles()
        self.graph_look.set_legend(None)
        self._raw_x = np.array([], dtype=np.float64)
        self._x = np.array([], dtype=np.float64)
        self._y = np.array([], dtype=np.float64)
        self._stack_name = ""
        self._roi = None
        self.places.show_places([])
        self._x_label = "z"
        self._y_label = "Value"
        self._title = ""
        self._export_column_name = "value"
        self._source_name = ""
        self._analysis_metadata = None
        self._z_display_scale = None
        self._z_scale_calculated = "end"
        self._current_frame_index = None
        self._current_raw_value = None
        self._last_requested_frame_index = None
        self._comparison_raw_x = np.array([], dtype=np.float64)
        self._comparison_x = np.array([], dtype=np.float64)
        self._comparison_y = np.array([], dtype=np.float64)
        self.btn_save_profile.setEnabled(False)
        self.curve.setData([], [])
        self.clear_comparison_profile()
        self.plot_widget.enableAutoRange(x=False, y=False)
        self.current_index_line.hide()
        self.current_value_text.hide()
        self.info_label.setText("No z profile yet: draw a region on an image stack and plot its z-profile.")
        self._update_z_scale_note()
        self.plot_widget.setTitle("")
        self.plot_widget.setLabel("bottom", self._x_label)
        self._refresh_scale_hint()
        self.plot_widget.setLabel("left", self._y_label)
        self.plot_widget.getAxis("right").setLabel("Comparison")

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
    _distance_scales = LineProfileWindow._distance_scales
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
    def _source_z_scale_values(self) -> dict:
        if self._raw_x.size == 0:
            return {
                "start": 0.0,
                "step": 1.0,
                "end": 0.0,
                "calculated": self._z_scale_calculated,
            }
        start = float(self._raw_x[0])
        end = float(self._raw_x[-1])
        step = 0.0 if self._raw_x.size == 1 else (
            end - start
        ) / float(self._raw_x.size - 1)
        return {
            "start": start,
            "step": float(step),
            "end": end,
            "calculated": self._z_scale_calculated,
        }

    def z_display_scale_state(self) -> dict | None:
        return None if self._z_display_scale is None else dict(
            self._z_display_scale
        )

    def _current_z_scale_values(self) -> dict:
        if self._z_display_scale is None:
            return self._source_z_scale_values()
        return dict(self._z_display_scale)

    def _x_values_from_scale(self) -> np.ndarray:
        if self._z_display_scale is None:
            return np.asarray(self._raw_x, dtype=np.float64).copy()
        count = int(self._raw_x.size)
        if count <= 0:
            return np.array([], dtype=np.float64)
        start = float(self._z_display_scale["start"])
        step = float(self._z_display_scale["step"])
        if is_uneven(self._raw_x):
            # Energies with finer steps at the edge keep them: counted layer
            # by layer, a peak there moved by an eV.
            step /= self._source_z_scale_values()["step"]
            return start + step * (self._raw_x - self._raw_x[0])
        return start + step * np.arange(count, dtype=np.float64)

    def _comparison_on_scale(self) -> np.ndarray:
        """The compared curve's x values: on a scale set by hand, where this
        profile's own energies went. Counted layer by layer, the curve of a
        stack scanned the other way was mirrored; that is left for axes that
        cannot be matched (another unit, or none), and a scan there and back."""
        raw, x, compared = self._raw_x, self._x, self._comparison_raw_x
        if self._z_display_scale is None:
            return compared.copy()
        if raw.size and raw[0] > raw[-1]:
            raw, x = raw[::-1], x[::-1]
        one_way = raw.size > 1 and raw[0] < raw[-1] and runs_one_way(raw)
        if self._comparison_by_layer or not one_way:
            return (self._x if compared.size == self._x.size else compared).copy()
        raw = np.maximum.accumulate(raw)  # (energies read back can go back a few meV)
        beyond = np.minimum(compared - raw[0], 0.0) + np.maximum(compared - raw[-1], 0.0)
        return np.interp(compared, raw, x) + beyond * (x[-1] - x[0]) / (raw[-1] - raw[0])

    @staticmethod
    def _format_scale_value(value: float) -> str:
        return f"{float(value):.6g}"

    def _scale_note_text(self) -> str:
        values = self._current_z_scale_values()
        prefix = (
            "Z scale: source"
            if self._z_display_scale is None
            else "Z scale: custom"
        )
        return (
            f"{prefix} | start={self._format_scale_value(values['start'])}, "
            f"step={self._format_scale_value(values['step'])}, "
            f"end={self._format_scale_value(values['end'])}"
        )

    def _update_z_scale_note(self) -> None:
        text = self._scale_note_text()
        self.z_scale_note.setText(text)
        self.btn_set_z_scale.setToolTip(
            text + "\nThe source stack z-axis is unchanged."
        )

    def _update_analysis_metadata_z_scale(self) -> None:
        if not isinstance(self._analysis_metadata, dict):
            return
        metadata = deepcopy(self._analysis_metadata)
        parameters = dict(metadata.get("parameters", {}))
        if self._z_display_scale is None:
            parameters.pop("display_z_scale", None)
        else:
            parameters["display_z_scale"] = {
                **dict(self._z_display_scale),
                "point_count": int(self._raw_x.size),
                "source_z_axis_unchanged": True,
            }
        metadata["parameters"] = parameters
        self._analysis_metadata = metadata

    def _apply_z_display_scale(self, *, autoscale: bool = True) -> None:
        before, self._x = self._x, self._x_values_from_scale()
        if self._scale_kind is not None and not scale_still_holds(self._x, before):
            self.reset_scale()  # Measure's was set on the numbers of before
        self._comparison_x = self._comparison_on_scale()
        self._refresh_curve()
        self._update_z_scale_note()
        self._update_analysis_metadata_z_scale()
        self._update_current_marker()
        if autoscale:
            self.autoscale()

    def set_z_display_scale(
        self,
        *,
        start: float,
        step: float,
        end: float | None = None,
        calculated: str = "end",
        autoscale: bool = True,
    ) -> None:
        count = int(self._raw_x.size)
        interval_count = max(0, count - 1)
        if count <= 1:
            step = 0.0
            end = float(start)
        elif end is None:
            end = float(start) + float(step) * interval_count
        self._z_scale_calculated = str(calculated or "end")
        self._forget_x_look()
        self._z_display_scale = {
            "start": float(start),
            "step": float(step),
            "end": float(end),
            "calculated": self._z_scale_calculated,
        }
        self._apply_z_display_scale(autoscale=autoscale)

    def clear_z_display_scale(self, *, autoscale: bool = True) -> None:
        self._forget_x_look()
        self._z_display_scale = None
        self._apply_z_display_scale(autoscale=autoscale)

    def _forget_x_look(self) -> None:
        self.graph_look.forget(self.graph_look.axes["bottom"])

    def _show_z_scale_dialog(self) -> None:
        values = self._current_z_scale_values()
        dialog = ZProfileScaleDialog(
            point_count=int(max(1, self._raw_x.size)),
            start=float(values["start"]),
            step=float(values["step"]),
            end=float(values["end"]),
            calculated=str(values.get("calculated", "end")),
            uneven=is_uneven(self._raw_x),
            parent=self,
        )
        opened = dialog.scale_values()
        if not run_dialog(dialog):
            return
        if dialog.reset_requested():
            self.clear_z_display_scale()
            return
        scale = dialog.scale_values()
        if all(scale[name] == opened[name] for name in ("start", "step", "end")):
            return  # OK as it opened: every point stays where it is
        self.set_z_display_scale(
            start=scale["start"],
            step=scale["step"],
            end=scale["end"],
            calculated=scale["calculated"],
        )

    def _display_value_for_frame(self, index: int) -> float:
        if self._x.size == 0:
            return float("nan")
        index = max(0, min(int(index), self._x.size - 1))
        return float(self._x[index])

    def _in_view(self, values, axis: int = 0) -> np.ndarray:
        """Where the graph's view has ``values`` of its x axis (``axis`` 1:
        of y): on a log axis at their log10, NaN for 0 and less."""
        values = np.asarray(values, dtype=np.float64)
        if not log_axes(self.plot_widget.getPlotItem())[axis]:
            return values
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(values > 0.0, np.log10(values), np.nan)

    def _x_drawn(self) -> np.ndarray:
        """The x of each layer where its point of the curve is drawn."""
        return self.curve.place.on_axes(self._x, 0.0)[0]

    def _set_current_marker_bounds(self) -> None:
        if self._x.size == 0:
            self.current_index_line.setBounds((None, None))
            return
        x_values = self._in_view(self._x_drawn())
        finite = x_values[np.isfinite(x_values)]
        if finite.size == 0:
            self.current_index_line.setBounds((None, None))
            return
        self.current_index_line.setBounds(
            (float(np.min(finite)), float(np.max(finite)))
        )

    def _frame_index_for_raw_value(self, value: float) -> int | None:
        if self._raw_x.size == 0:
            return None
        raw = np.asarray(self._raw_x, dtype=np.float64)
        finite = np.isfinite(raw)
        if not np.any(finite):
            return None
        distances = np.abs(raw - float(value))
        distances[~finite] = np.inf
        return int(np.argmin(distances))

    def _frame_index_for_display_value(self, value: float) -> int | None:
        """The layer whose place in the view is nearest to ``value``."""
        if self._x.size == 0:
            return None
        x_values = self._in_view(self._x_drawn())
        finite = np.isfinite(x_values)
        if not np.any(finite):
            return None
        distances = np.abs(x_values - float(value))
        distances[~finite] = np.inf
        shown = self._current_frame_index
        if shown is None:
            return int(np.argmin(distances))
        # On the branch of a field loop the layer shown is on, as far as it
        # goes: the second half of a loop could not be reached, and with fields
        # read back the layer jumped between the branches. Where it turns back,
        # the later branch, so a drag follows it.
        branch = branch_of(x_values, shown)
        if branch is not None:
            nearest = int(np.argmin(distances[branch]))
            steps = np.abs(np.diff(x_values[branch]))[max(nearest - 1, 0) : nearest + 1]
            if distances[branch[nearest]] <= 0.5 * steps.max() * (1.0 + 1e-9):
                return int(branch[nearest])
        # Of layers at one value the one nearest to the layer shown.
        layers = np.flatnonzero(distances == np.min(distances))
        return int(min(layers, key=lambda layer: (abs(int(layer) - shown), -int(layer))))

    def _update_current_value_text_position(
        self,
        display_value: float | None = None,
    ) -> None:
        if not self.current_index_line.isVisible():
            return
        if display_value is None:
            display_value = float(self.current_index_line.value())
        _x_range, y_range = self.plot_widget.getViewBox().viewRange()
        y0, y1 = (float(value) for value in y_range)
        y = y1 - 0.10 * (y1 - y0) if np.isfinite(y1 - y0) else 0.0
        self.current_value_text.setPos(float(display_value), float(y))

    def _plot_option_toggled(self, _checked: bool = False) -> None:
        super()._plot_option_toggled()
        self._update_current_marker()

    def _update_current_marker(self) -> None:
        self._set_current_marker_bounds()
        # (A layer has no place among frequencies or along the signal.)
        if self._x.size == 0 or not shows_own_x(self.plot_widget.getPlotItem()):
            self.current_index_line.hide()
            self.current_value_text.hide()
            return
        if self._current_frame_index is None:
            index = (
                self._frame_index_for_raw_value(self._current_raw_value)
                if self._current_raw_value is not None
                else None
            )
        else:
            index = self._current_frame_index
        if index is None:
            self.current_index_line.hide()
            self.current_value_text.hide()
            return
        index = max(0, min(int(index), self._x.size - 1))
        display_value = self._display_value_for_frame(index)
        place = float(self._in_view(self._x_drawn())[index])
        if not np.isfinite(place):  # 0 has no place on a log axis
            self.current_index_line.hide()
            self.current_value_text.hide()
            return
        self.current_index_line.setPos(place)
        self.current_index_line.show()
        self.current_value_text.setText(
            self._format_scale_value(display_value)
        )
        self.current_value_text.show()
        self._update_current_value_text_position(place)

    def _current_marker_dragged(self, *_args) -> None:
        if self._x.size == 0 or not self.current_index_line.isVisible():
            return
        index = self._frame_index_for_display_value(
            float(self.current_index_line.value())
        )
        if index is None:
            return
        index = max(0, min(int(index), self._x.size - 1))
        self._current_frame_index = index
        if self._raw_x.size:
            self._current_raw_value = float(self._raw_x[index])
        display_value = self._display_value_for_frame(index)
        self.current_value_text.setText(
            self._format_scale_value(display_value)
        )
        self.current_value_text.show()
        self._update_current_value_text_position(
            float(self.current_index_line.value())
        )
        if index != self._last_requested_frame_index:
            self._last_requested_frame_index = index
            self.layer_change_requested.emit(index)

    def _current_marker_drag_finished(self, *_args) -> None:
        index = self._frame_index_for_display_value(
            float(self.current_index_line.value())
        )
        if index is None:
            return
        if index != self._last_requested_frame_index:
            self._last_requested_frame_index = index
            self.layer_change_requested.emit(index)
        self.set_current_frame(index)

    def _operation_profile_data(self):
        return self._profile_graph_operation_data(self._x, self._y)

    def profile_roi(self) -> tuple[float, float, float, float] | None:
        """Return the physical rectangular ROI used by the profile."""
        return self._roi

    def selection_geometry(self):
        """Return the profile selection description, when available."""
        return getattr(self, "_selection_geometry", None)

    def set_profile(self, profile, z_values, roi, stack_name, x_label="z", y_label="Value", title="", statistic_text="value", export_column_name="value", source_name=None, analysis_metadata=None) -> None:
        raw_x = np.asarray(z_values, dtype=np.float64)
        # A scale stays while the area moves; it is none for another stack,
        # which took 0 to 5 for its energies when it had as many layers.
        same_basis = scale_basis(analysis_metadata, x_label) == scale_basis(
            self._analysis_metadata, self._x_label
        )
        previous_scale = (
            dict(self._z_display_scale)
            if self._z_display_scale is not None
            and same_basis
            and raw_x.size == self._raw_x.size
            else None
        )
        values = np.asarray(profile, dtype=np.float64)
        layers_stay = np.array_equal(values, self._y, equal_nan=True) and not np.array_equal(
            values, values[::-1], equal_nan=True
        )
        if (
            previous_scale is not None
            and np.array_equal(raw_x, self._raw_x[::-1])
            and not np.array_equal(raw_x, self._raw_x)
            and not layers_stay  # Set scaling turned the axis alone
        ):
            # Flip stack: each layer keeps its value on the scale (the curve
            # was mirrored on it).
            previous_scale.update(
                start=previous_scale["end"], step=-previous_scale["step"], end=previous_scale["start"]
            )
        self._raw_x = raw_x
        self._y = values
        self._stack_name = str(stack_name)
        self._roi = tuple(float(v) for v in roi)
        self._x_label = str(x_label)
        self._y_label = str(y_label)
        self._title = str(title)
        self._export_column_name = str(export_column_name)
        self._source_name = str(source_name or stack_name)
        self._analysis_metadata = analysis_metadata
        self._main_curve_of(analysis_metadata, self._source_name)
        statistic = ((analysis_metadata or {}).get("parameters") or {}).get("statistic")
        self.setWindowTitle(self._TITLES.get(statistic, self._TITLES[None]))
        self.btn_save_profile.setEnabled(self._y.size > 0)
        self.plot_widget.setLabel("bottom", self._x_label)
        self._refresh_scale_hint()
        self.plot_widget.setLabel("left", self._y_label)
        self._place_added_curves()
        self._z_display_scale = previous_scale
        if not same_basis and self._scale_kind is not None:
            self.reset_scale()  # of Measure
        self._apply_z_display_scale(autoscale=False)
        rx, ry, rw, rh = self._roi
        self.info_label.setText(
            f"{self._stack_name} · ROI {rw:.4g} × {rh:.4g} at "
            f"({rx:.4g}, {ry:.4g}) · {statistic_text} · {self._y.size} points"
        )
        self.info_label.setToolTip(
            f"Stack: {self._stack_name}\n"
            f"ROI: x={compact_number(rx)}, y={compact_number(ry)}, "
            f"w={compact_number(rw)}, h={compact_number(rh)}\n"
            f"Statistic: {statistic_text}\nPoints: {self._y.size}"
        )
        self.plot_widget.setTitle(html_text(self._title))
        self.autoscale()

    def set_current_value(self, value: float) -> None:
        self._current_raw_value = float(value)
        self._current_frame_index = self._frame_index_for_raw_value(value)
        self._last_requested_frame_index = self._current_frame_index
        self._update_current_marker()

    def set_current_frame(
        self,
        index: int,
        *,
        raw_value: float | None = None,
    ) -> None:
        self._current_frame_index = max(0, int(index))
        if raw_value is not None:
            self._current_raw_value = float(raw_value)
        elif self._raw_x.size:
            clamped = max(0, min(self._current_frame_index, self._raw_x.size - 1))
            self._current_raw_value = float(self._raw_x[clamped])
        self._last_requested_frame_index = self._current_frame_index
        self._update_current_marker()

    def autoscale(self) -> None:
        self.plot_widget.enableAutoRange(x=True, y=True)
        self.comparison_view.enableAutoRange(x=False, y=True)
        self._show_whole_curves()
        self.comparison_view.autoRange()
        self.plot_widget.enableAutoRange(x=False, y=False)
        self.comparison_view.enableAutoRange(x=False, y=False)
        self._fix_zero_width_ranges()
        self.graph_look.put_ranges()

    def _fix_zero_width_ranges(self) -> None:
        """The x-axis runs exactly from the first to the last value of the
        curves shown (added and compared ones were cut off at the ends of the
        profile, or not to be seen); an axis whose data all share one value
        gets a fixed ±0.5 range.

        pyqtgraph pads a zero-width range from the current view, so each
        autoscale (every ROI move) would otherwise widen it without limit.
        """
        view = self.plot_widget.getViewBox()
        # As drawn: Plot Options can show frequencies along x, or slopes.
        curves = [
            self._profile_graph_curve_for_target(target) for target in self.curve_targets()
            if target != "comparison" and self.curve_shown(target)
        ]
        drawn = [curve_on_axes(curve) for curve in curves]
        x_values, y_values = ([one[axis] for one in drawn if one[axis] is not None] for axis in (0, 1))
        comparison = self._profile_graph_comparison_entry()
        if comparison is not None:  # its y has an axis of its own
            curves.append(self.comparison_curve)
            x_values.append(curve_on_axes(self.comparison_curve)[0])
        for axis, values, setter, tight in (
            (0, x_values, view.setXRange, True),
            (1, y_values, view.setYRange, False),
        ):
            finite = np.concatenate([self._in_view(np.concatenate([[], *values]), axis), *(
                curve.shapes_ends(axis) for curve in (curves if axis == 0 else curves[: len(drawn)])
            )])
            finite = finite[np.isfinite(finite)]
            if not finite.size:
                continue
            low, high = float(finite.min()), float(finite.max())
            if low == high:
                setter(low - 0.5, high + 0.5, padding=0.0)
            elif tight:
                setter(low, high, padding=0.0)

    def _refresh_curve(self) -> None:
        self.curve.setData(
            self._x,
            self._y,
            symbol=None,
            connect="finite",
        )
        self._profile_graph_apply_target_style("main")
        self._refresh_comparison_curve()

    def comparison_path(self) -> str:
        return self.edit_compare_path.text().strip()

    def comparison_enabled(self) -> bool:
        return bool(self.chk_compare_profile.isChecked())

    def _comparison_toggled(self, enabled: bool) -> None:
        self.edit_compare_path.setEnabled(bool(enabled))
        self.edit_compare_path.setVisible(bool(enabled))
        self._update_comparison_visibility()
        self.comparison_requested.emit()
        self._refresh_profile_legend()

    def _update_comparison_visibility(self) -> None:
        visible = self.comparison_enabled() and self._comparison_y.size > 0
        self.comparison_view.setVisible(visible)
        if visible:
            self.plot_widget.showAxis("right")
        else:
            self.plot_widget.hideAxis("right")

    def _update_comparison_view(self) -> None:
        # (sceneBoundingRect() is half a pixel larger: the curve stood two
        # pixels beside its place on an axis turned round.)
        view = self.plot_widget.getViewBox()
        self.comparison_view.setGeometry(view.mapRectToScene(view.rect()))
        self.comparison_view.linkedViewChanged(
            self.plot_widget.getViewBox(),
            self.comparison_view.XAxis,
        )

    def _refresh_comparison_curve(self) -> None:
        self.comparison_curve.setData(
            self._comparison_x,
            self._comparison_y,
            symbol=None,
            connect="finite",
        )
        self._profile_graph_apply_target_style("comparison")
        self._update_comparison_visibility()
        self._update_comparison_view()

    def set_comparison_profile(
        self,
        profile,
        x_values,
        *,
        label: str = "Comparison",
        angle_period: float | None = None,
    ) -> None:
        self._comparison_angle_period = angle_period
        self._comparison_raw_x = np.asarray(x_values, dtype=np.float64)
        self._comparison_x = self._comparison_on_scale()
        self._comparison_y = np.asarray(profile, dtype=np.float64)
        self._comparison_label = str(label)
        self.plot_widget.getAxis("right").setLabel(str(label))
        self._refresh_comparison_curve()
        self._refresh_profile_legend()
        self.autoscale()

    def clear_comparison_profile(self) -> None:
        self._comparison_raw_x = np.array([], dtype=np.float64)
        self._comparison_x = np.array([], dtype=np.float64)
        self._comparison_y = np.array([], dtype=np.float64)
        self._comparison_label = "comparison dataset"
        self.comparison_curve.setData([], [])
        self._update_comparison_visibility()
        self._refresh_profile_legend()

    def set_annotation_color(self, color: str) -> None:
        self._profile_graph_set_target_color("main", str(color))


class TProfileWindow(ZProfileWindow):
    """The z profile's counterpart for 4D data: a region's mean (or sum) on
    the layer shown, for every chunk, so values along the chunk axis t.

    The marker is the chunk shown; dragging it asks for another chunk
    (``layer_change_requested`` carries the chunk number). Comparison and
    presets belong to the z profile and are hidden; Curves shows once a
    profile was dropped on the graph.
    """

    graph_kind = "t"
    _TITLES = {None: "t profile"}

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        for widget in (
            self.btn_parameter_menu,
            self.chk_compare_profile,
            self.btn_curve_menu,
            self.places,
        ):
            widget.hide()
        self.info_label.setText(
            "No t profile yet: draw a region on a 4D image and plot its "
            "t profile."
        )
        self._update_z_scale_note()

    def _update_legend_controls(self) -> None:
        super()._update_legend_controls()
        self.btn_curve_menu.setVisible(bool(self._dropped_profiles))

    def _scale_note_text(self) -> str:
        return super()._scale_note_text().replace("Z scale", "t scale", 1)

    def _update_z_scale_note(self) -> None:
        super()._update_z_scale_note()
        self.btn_set_z_scale.setToolTip(
            self._scale_note_text()
            + "\nThe displayed t axis only; the dataset is unchanged."
        )
