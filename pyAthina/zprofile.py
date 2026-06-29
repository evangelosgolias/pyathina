from __future__ import annotations

from copy import deepcopy

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QPushButton,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from pyAthina.profile_operations import (
    PROFILE_LEGEND_TOGGLE_STYLE,
    ProfileDropPlotWidget,
    ProfileOperationsBar,
    profile_curve_color,
)
from pyAthina.profile_measurement import measurement_button_style
from pyAthina.lineprofile import LineProfileWindow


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
        )
        note.setWordWrap(True)
        layout.addRow(note)

        self.spin_start = QDoubleSpinBox()
        self.spin_step = QDoubleSpinBox()
        self.spin_end = QDoubleSpinBox()
        for spin, value in (
            (self.spin_start, start),
            (self.spin_step, step),
            (self.spin_end, end),
        ):
            spin.setRange(-1.0e15, 1.0e15)
            spin.setDecimals(9)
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

    def _set_spin_value(self, spin: QDoubleSpinBox, value: float) -> None:
        spin.blockSignals(True)
        try:
            spin.setValue(float(value))
        finally:
            spin.blockSignals(False)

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


class ZProfileWindow(QMainWindow):
    hidden = pyqtSignal()
    save_requested = pyqtSignal()
    comparison_requested = pyqtSignal()
    save_parameters_requested = pyqtSignal()
    restore_parameters_requested = pyqtSignal()
    layer_change_requested = pyqtSignal(int)
    operation_result_requested = pyqtSignal(object, object, str, object)
    profiles_dropped = pyqtSignal(object)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Z profile (summed ROI intensity)")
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
        self._scale_annotation_raw = None
        self._scale_annotation_items = []
        self._dropped_profiles: list[dict] = []
        self._profile_color_offset = 0
        self._comparison_raw_x = np.array([], dtype=np.float64)
        self._z_display_scale: dict | None = None
        self._z_scale_calculated = "end"
        self._current_frame_index: int | None = None
        self._current_raw_value: float | None = None
        self._last_requested_frame_index: int | None = None

        central = QWidget(self)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.setSpacing(4)

        controls = QHBoxLayout()
        self.btn_save_profile = QPushButton("Save")
        self.btn_save_profile.setToolTip("Save this profile to the Data Browser")
        self.btn_save_profile.setEnabled(False)
        self.btn_save_parameters = QPushButton("Save parameters")
        self.btn_restore_parameters = QPushButton("Restore parameters")
        self.spin_linewidth = QSpinBox()
        self.spin_linewidth.setRange(1, 10)
        self.spin_linewidth.setValue(2)
        self.spin_linewidth.setSuffix(" px")
        self.spin_linewidth.setToolTip("Thickness of the plotted profile line")
        self.btn_parameter_menu = QToolButton()
        self.btn_parameter_menu.setText("Presets")
        self.btn_parameter_menu.setPopupMode(
            QToolButton.ToolButtonPopupMode.InstantPopup
        )
        parameter_menu = QMenu(self.btn_parameter_menu)
        save_parameters_action = QAction("Save current parameters", parameter_menu)
        restore_parameters_action = QAction("Restore saved parameters", parameter_menu)
        parameter_menu.addAction(save_parameters_action)
        parameter_menu.addAction(restore_parameters_action)
        self.btn_parameter_menu.setMenu(parameter_menu)
        save_parameters_action.triggered.connect(self.btn_save_parameters.click)
        restore_parameters_action.triggered.connect(
            self.btn_restore_parameters.click
        )
        self.btn_set_z_scale = QPushButton("Set Scale")
        self.btn_set_z_scale.setToolTip(
            "Set the displayed z-profile x-axis scale without changing "
            "the source stack."
        )
        controls.addWidget(self.btn_save_profile)
        controls.addWidget(self.btn_parameter_menu)
        controls.addSpacing(6)
        controls.addWidget(QLabel("Line width"))
        controls.addWidget(self.spin_linewidth)
        controls.addSpacing(10)
        self.chk_compare_profile = QCheckBox("Compare dataset")
        self.btn_measure = QPushButton("Measure")
        self.btn_measure.setCheckable(True)
        self.btn_measure.setStyleSheet(measurement_button_style())
        self.btn_legend = QPushButton("Legend")
        self.btn_legend.setCheckable(True)
        self.btn_legend.setFixedWidth(72)
        self.btn_legend.setToolTip("Show or hide labels for plotted profiles")
        self.btn_legend.setStyleSheet(PROFILE_LEGEND_TOGGLE_STYLE)
        self.btn_legend.setEnabled(False)
        self.btn_cycle_colors = QPushButton("Colors")
        self.btn_cycle_colors.setFixedWidth(68)
        self.btn_cycle_colors.setToolTip("Cycle appended profile colors")
        self.btn_cycle_colors.setEnabled(False)
        self.edit_compare_path = QLineEdit()
        self.edit_compare_path.setPlaceholderText("root/folder/dataset")
        self.edit_compare_path.setEnabled(False)
        self.edit_compare_path.setVisible(False)

        measurement_controls = QHBoxLayout()
        self.btn_measure_avg = QPushButton("Spacing")
        self.btn_measure_avg.setCheckable(True)
        self.btn_measure_avg.setToolTip(
            "Measure consecutive line spacings and report statistics"
        )
        self.btn_measure_avg.setStyleSheet(measurement_button_style())
        self.btn_set_scale = QPushButton("Scale…")
        self.btn_mark_distance = QPushButton("Mark Δ")
        self.btn_mark_distance.setEnabled(False)
        self.btn_mark_distance.setToolTip(
            "Click to mark Δx. Hold Shift while clicking to mark Δy."
        )
        self.btn_reciprocal_mode = QPushButton("Direct mode")
        self.btn_reciprocal_mode.setCheckable(True)
        self.btn_reciprocal_mode.setToolTip(
            "Red: real-space distances. Green: reciprocal distances."
        )
        self.btn_reciprocal_mode.setStyleSheet(
            "QPushButton { background-color: #bdbdbd; color: #c62828; "
            "font-weight: bold; }"
            "QPushButton:checked { background-color: #bdbdbd; "
            "color: #2e7d32; font-weight: bold; }"
        )
        self.btn_clear_measurements = QPushButton("Clear")
        self._measurement_detail_buttons = (
            self.btn_measure_avg,
            self.btn_set_scale,
            self.btn_mark_distance,
            self.btn_reciprocal_mode,
            self.btn_clear_measurements,
        )
        for button in self._measurement_detail_buttons:
            button.hide()
        measurement_controls.addWidget(self.btn_measure_avg)
        measurement_controls.addSpacing(12)
        measurement_controls.addWidget(self.btn_set_scale)
        measurement_controls.addWidget(self.btn_mark_distance)
        measurement_controls.addWidget(self.btn_reciprocal_mode)
        measurement_controls.addWidget(self.btn_clear_measurements)
        measurement_controls.addStretch()

        self.info_label = QLabel("No z profile computed")
        self.info_label.setWordWrap(True)
        self.z_scale_note = QLabel()
        self.z_scale_note.setWordWrap(True)
        self.z_scale_note.setStyleSheet("color: #555;")
        self.measurement_label = QLabel()
        self.measurement_label.setWordWrap(True)
        self.measurement_label.hide()
        self.scale_status_label = QLabel()
        self.scale_status_label.setStyleSheet("color: #00796b;")
        self.scale_status_label.setWordWrap(True)
        self._update_scale_status()
        self._update_z_scale_note()

        self.plot_widget = ProfileDropPlotWidget()
        self.plot_widget.setBackground("w")
        self.plot_widget.setLabel("left", self._y_label)
        self.plot_widget.setLabel("bottom", self._x_label)
        self.plot_widget.showGrid(x=True, y=True, alpha=0.25)
        self.plot_widget.setMenuEnabled(True)
        self.legend = self.plot_widget.addLegend(offset=(10, 10))
        self.curve = self.plot_widget.plot(
            [],
            [],
            pen=pg.mkPen("k", width=2),
            symbol=None,
        )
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
        self.current_index_line.sigDragged.connect(
            self._current_marker_dragged
        )
        self.current_index_line.sigPositionChangeFinished.connect(
            self._current_marker_drag_finished
        )
        self.comparison_view = pg.ViewBox()
        self.plot_widget.showAxis("right")
        self.plot_widget.scene().addItem(self.comparison_view)
        self.plot_widget.getAxis("right").linkToView(self.comparison_view)
        self.comparison_view.setXLink(self.plot_widget)
        self.comparison_curve = pg.PlotDataItem(
            [],
            [],
            pen=pg.mkPen("#1976d2", width=2),
            symbol=None,
            connect="finite",
        )
        self.comparison_view.addItem(self.comparison_curve)
        self.comparison_view.hide()
        self.plot_widget.getAxis("right").setLabel("Comparison")
        self.plot_widget.hideAxis("right")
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

        controls.addWidget(self.btn_set_z_scale)
        controls.addWidget(self.btn_measure)
        controls.addWidget(self.btn_legend)
        controls.addWidget(self.btn_cycle_colors)
        controls.addWidget(self.chk_compare_profile)
        controls.addWidget(self.edit_compare_path, stretch=1)
        controls.addStretch()
        for widget in (
            self.btn_save_profile,
            self.btn_parameter_menu,
            self.spin_linewidth,
            self.btn_set_z_scale,
            self.btn_measure,
            self.btn_legend,
            self.btn_cycle_colors,
            self.chk_compare_profile,
            self.edit_compare_path,
        ):
            controls.setAlignment(widget, Qt.AlignmentFlag.AlignVCenter)
        outer.addLayout(controls)
        outer.addLayout(measurement_controls)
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
        self.spin_linewidth.valueChanged.connect(self._refresh_curve)
        self.btn_set_z_scale.clicked.connect(self._show_z_scale_dialog)
        self.btn_measure.toggled.connect(self._measure_toggled)
        self.btn_measure_avg.toggled.connect(self._measure_average_toggled)
        self.btn_set_scale.clicked.connect(self._show_scale_dialog)
        self.btn_mark_distance.clicked.connect(self.mark_distance)
        self.btn_reciprocal_mode.toggled.connect(
            self._reciprocal_mode_toggled
        )
        self.btn_clear_measurements.clicked.connect(self.clear_measurements)
        self.btn_legend.toggled.connect(self._refresh_profile_legend)
        self.btn_cycle_colors.clicked.connect(self._cycle_dropped_profile_colors)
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

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        self.hidden.emit()

    def clear_profile(self) -> None:
        self.btn_measure.setChecked(False)
        self.operations_bar.cancel_region_operation()
        self.clear_dropped_profiles()
        self.btn_legend.setChecked(False)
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
        self.info_label.setText("No z profile computed")
        self._update_z_scale_note()
        self.plot_widget.setTitle("")
        self.plot_widget.setLabel("bottom", self._x_label)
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
    _reciprocal_mode_toggled = LineProfileWindow._reciprocal_mode_toggled
    _reported_distance = LineProfileWindow._reported_distance
    _distance_name = LineProfileWindow._distance_name
    _measure_toggled = LineProfileWindow._measure_toggled
    _measure_average_toggled = LineProfileWindow._measure_average_toggled
    _update_measurement_controls_visibility = (
        LineProfileWindow._update_measurement_controls_visibility
    )
    _plot_mouse_clicked = LineProfileWindow._plot_mouse_clicked
    _add_measurement_point = LineProfileWindow._add_measurement_point
    _remove_items = LineProfileWindow._remove_items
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
    _has_profile_legend_entries = LineProfileWindow._has_profile_legend_entries
    _update_legend_controls = LineProfileWindow._update_legend_controls
    _cycle_dropped_profile_colors = LineProfileWindow._cycle_dropped_profile_colors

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
        return start + step * np.arange(count, dtype=np.float64)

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
        self._x = self._x_values_from_scale()
        if (
            self._comparison_raw_x.size
            and self._comparison_raw_x.size == self._x.size
        ):
            self._comparison_x = (
                self._x.copy()
                if self._z_display_scale is not None
                else self._comparison_raw_x.copy()
            )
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
        self._z_display_scale = {
            "start": float(start),
            "step": float(step),
            "end": float(end),
            "calculated": self._z_scale_calculated,
        }
        self._apply_z_display_scale(autoscale=autoscale)

    def clear_z_display_scale(self, *, autoscale: bool = True) -> None:
        self._z_display_scale = None
        self._apply_z_display_scale(autoscale=autoscale)

    def _show_z_scale_dialog(self) -> None:
        values = self._current_z_scale_values()
        dialog = ZProfileScaleDialog(
            point_count=int(max(1, self._raw_x.size)),
            start=float(values["start"]),
            step=float(values["step"]),
            end=float(values["end"]),
            calculated=str(values.get("calculated", "end")),
            parent=self,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        if dialog.reset_requested():
            self.clear_z_display_scale()
            return
        scale = dialog.scale_values()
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

    def _set_current_marker_bounds(self) -> None:
        if self._x.size == 0:
            self.current_index_line.setBounds(None)
            return
        x_values = np.asarray(self._x, dtype=np.float64)
        finite = x_values[np.isfinite(x_values)]
        if finite.size == 0:
            self.current_index_line.setBounds(None)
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
        if self._x.size == 0:
            return None
        x_values = np.asarray(self._x, dtype=np.float64)
        finite = np.isfinite(x_values)
        if not np.any(finite):
            return None
        distances = np.abs(x_values - float(value))
        distances[~finite] = np.inf
        return int(np.argmin(distances))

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

    def _update_current_marker(self) -> None:
        self._set_current_marker_bounds()
        if self._x.size == 0:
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
        self.current_index_line.setPos(display_value)
        self.current_index_line.show()
        self.current_value_text.setText(
            self._format_scale_value(display_value)
        )
        self.current_value_text.show()
        self._update_current_value_text_position(display_value)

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
        extra_profiles = []
        if self.comparison_enabled() and self._comparison_y.size:
            extra_profiles.append(
                ("comparison dataset", self._comparison_x, self._comparison_y)
            )
        extra_profiles.extend(
            (entry["name"], entry["x"], entry["y"])
            for entry in self._dropped_profiles
        )
        return self._x, self._y, extra_profiles

    def add_dropped_profile(self, item_id: str, name: str, x, y) -> None:
        existing = next(
            (
                entry
                for entry in self._dropped_profiles
                if entry["item_id"] == str(item_id)
            ),
            None,
        )
        x_values = np.asarray(x, dtype=np.float64)
        y_values = np.asarray(y, dtype=np.float64)
        if existing is not None:
            existing["name"] = str(name)
            existing["x"] = x_values
            existing["y"] = y_values
            existing["curve"].setData(x_values, y_values)
            self._refresh_profile_legend()
            self.operations_bar.set_extra_profile_labels(
                [entry["name"] for entry in self._dropped_profiles]
            )
            return
        color = profile_curve_color(
            len(self._dropped_profiles),
            self._profile_color_offset,
        )
        curve = self.plot_widget.plot(
            x_values,
            y_values,
            pen=pg.mkPen(color, width=2),
            connect="finite",
        )
        self._dropped_profiles.append(
            {
                "item_id": str(item_id),
                "name": str(name),
                "x": x_values,
                "y": y_values,
                "curve": curve,
                "color": color,
            }
        )
        self._refresh_profile_legend()
        self.operations_bar.set_extra_profile_labels(
            [entry["name"] for entry in self._dropped_profiles]
        )

    def remove_dropped_profile(self, index: int) -> None:
        if not 0 <= int(index) < len(self._dropped_profiles):
            return
        entry = self._dropped_profiles.pop(int(index))
        self.plot_widget.removeItem(entry["curve"])
        self._refresh_profile_legend()
        self.operations_bar.set_extra_profile_labels(
            [item["name"] for item in self._dropped_profiles]
        )

    def clear_dropped_profiles(self) -> None:
        for entry in self._dropped_profiles:
            self.plot_widget.removeItem(entry["curve"])
        self._dropped_profiles.clear()
        self.operations_bar.set_extra_profile_labels([])
        self._refresh_profile_legend()

    def _refresh_profile_legend(self) -> None:
        self.legend.clear()
        has_entries = self._has_profile_legend_entries()
        if not has_entries:
            self._update_legend_controls(False)
            return
        self.legend.addItem(self.curve, "w1 · main line")
        next_index = 2
        if self.comparison_enabled() and self._comparison_y.size:
            self.legend.addItem(
                self.comparison_curve,
                f"w{next_index} · comparison dataset",
            )
            next_index += 1
        for entry in self._dropped_profiles:
            self.legend.addItem(
                entry["curve"],
                f"w{next_index} · {entry['name']}",
            )
            next_index += 1
        self._update_legend_controls(True)

    def set_profile(self, profile, z_values, roi, stack_name, x_label="z", y_label="Value", title="", statistic_text="value", export_column_name="value", source_name=None, analysis_metadata=None) -> None:
        raw_x = np.asarray(z_values, dtype=np.float64)
        previous_scale = (
            dict(self._z_display_scale)
            if self._z_display_scale is not None
            and raw_x.size == self._raw_x.size
            else None
        )
        self._raw_x = raw_x
        self._y = np.asarray(profile, dtype=np.float64)
        self._stack_name = str(stack_name)
        self._roi = tuple(float(v) for v in roi)
        self._x_label = str(x_label)
        self._y_label = str(y_label)
        self._title = str(title)
        self._export_column_name = str(export_column_name)
        self._source_name = str(source_name or stack_name)
        self._analysis_metadata = analysis_metadata
        self.btn_save_profile.setEnabled(self._y.size > 0)
        self.plot_widget.setLabel("bottom", self._x_label)
        self.plot_widget.setLabel("left", self._y_label)
        self._z_display_scale = previous_scale
        self._apply_z_display_scale(autoscale=False)
        rx, ry, rw, rh = self._roi
        self.info_label.setText(f"Stack: {self._stack_name} | ROI: x={rx:.3f}, y={ry:.3f}, w={rw:.3f}, h={rh:.3f} | Statistic: {statistic_text} | Points: {self._y.size}")
        self.plot_widget.setTitle(self._title)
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
        self.plot_widget.autoRange()
        self.comparison_view.autoRange()
        self.plot_widget.enableAutoRange(x=False, y=False)
        self.comparison_view.enableAutoRange(x=False, y=False)

    def _refresh_curve(self) -> None:
        pen = pg.mkPen(
            self._annotation_color,
            width=int(self.spin_linewidth.value()),
        )
        self.curve.setData(
            self._x,
            self._y,
            pen=pen,
            symbol=None,
            connect="finite",
        )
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
        self.comparison_view.setGeometry(
            self.plot_widget.getViewBox().sceneBoundingRect()
        )
        self.comparison_view.linkedViewChanged(
            self.plot_widget.getViewBox(),
            self.comparison_view.XAxis,
        )

    def _refresh_comparison_curve(self) -> None:
        self.comparison_curve.setData(
            self._comparison_x,
            self._comparison_y,
            pen=pg.mkPen("#1976d2", width=int(self.spin_linewidth.value())),
            symbol=None,
            connect="finite",
        )
        self._update_comparison_visibility()
        self._update_comparison_view()

    def set_comparison_profile(
        self,
        profile,
        x_values,
        *,
        label: str = "Comparison",
    ) -> None:
        self._comparison_raw_x = np.asarray(x_values, dtype=np.float64)
        if (
            self._z_display_scale is not None
            and self._comparison_raw_x.size
            and self._comparison_raw_x.size == self._x.size
        ):
            self._comparison_x = self._x.copy()
        else:
            self._comparison_x = self._comparison_raw_x.copy()
        self._comparison_y = np.asarray(profile, dtype=np.float64)
        self.plot_widget.getAxis("right").setLabel(str(label))
        self._refresh_comparison_curve()
        self._refresh_profile_legend()
        self.autoscale()

    def clear_comparison_profile(self) -> None:
        self._comparison_raw_x = np.array([], dtype=np.float64)
        self._comparison_x = np.array([], dtype=np.float64)
        self._comparison_y = np.array([], dtype=np.float64)
        self.comparison_curve.setData([], [])
        self._update_comparison_visibility()
        self._refresh_profile_legend()

    def set_annotation_color(self, color: str) -> None:
        self._annotation_color = str(color)
        self._refresh_curve()
