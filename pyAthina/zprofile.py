from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import (
    QCheckBox,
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
from pyAthina.profile_operations import ProfileOperationsBar
from pyAthina.profile_operations import ProfileDropPlotWidget
from pyAthina.profile_measurement import measurement_button_style
from pyAthina.lineprofile import LineProfileWindow


class ZProfileWindow(QMainWindow):
    hidden = pyqtSignal()
    save_requested = pyqtSignal()
    comparison_requested = pyqtSignal()
    save_parameters_requested = pyqtSignal()
    restore_parameters_requested = pyqtSignal()
    operation_result_requested = pyqtSignal(object, object, str, object)
    profiles_dropped = pyqtSignal(object)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Z profile (summed ROI intensity)")
        self.resize(900, 560)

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
        self.measurement_label = QLabel()
        self.measurement_label.setWordWrap(True)
        self.measurement_label.hide()
        self.scale_status_label = QLabel()
        self.scale_status_label.setStyleSheet("color: #00796b;")
        self.scale_status_label.setWordWrap(True)
        self._update_scale_status()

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
            movable=False,
            pen=pg.mkPen(
                "k",
                style=Qt.PenStyle.DashLine,
                width=1,
            ),
        )
        self.plot_widget.addItem(self.current_index_line)
        self.current_index_line.hide()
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

        controls.addWidget(self.operations_bar)
        controls.addWidget(self.btn_measure)
        controls.addWidget(self.chk_compare_profile)
        controls.addWidget(self.edit_compare_path, stretch=1)
        controls.addStretch()
        for widget in (
            self.btn_save_profile,
            self.btn_parameter_menu,
            self.spin_linewidth,
            self.operations_bar,
            self.btn_measure,
            self.chk_compare_profile,
            self.edit_compare_path,
        ):
            controls.setAlignment(widget, Qt.AlignmentFlag.AlignVCenter)
        outer.addLayout(controls)
        outer.addLayout(measurement_controls)
        outer.addWidget(self.measurement_label)
        outer.addWidget(self.info_label)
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
        self._comparison_x = np.array([], dtype=np.float64)
        self._comparison_y = np.array([], dtype=np.float64)
        self.btn_save_profile.setEnabled(False)
        self.curve.setData([], [])
        self.clear_comparison_profile()
        self.plot_widget.enableAutoRange(x=False, y=False)
        self.current_index_line.hide()
        self.info_label.setText("No z profile computed")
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
            existing["x"] = x_values
            existing["y"] = y_values
            existing["curve"].setData(x_values, y_values)
            return
        colors = ("#e53935", "#43a047", "#8e24aa", "#fb8c00", "#00acc1")
        color = colors[len(self._dropped_profiles) % len(colors)]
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
        show_legend = bool(self._dropped_profiles) or (
            self.comparison_enabled() and self._comparison_y.size > 0
        )
        self.legend.setVisible(show_legend)
        if not show_legend:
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

    def set_profile(self, profile, z_values, roi, stack_name, x_label="z", y_label="Value", title="", statistic_text="value", export_column_name="value", source_name=None, analysis_metadata=None) -> None:
        self._x = np.asarray(z_values, dtype=np.float64)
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
        self._refresh_curve()
        rx, ry, rw, rh = self._roi
        self.info_label.setText(f"Stack: {self._stack_name} | ROI: x={rx:.3f}, y={ry:.3f}, w={rw:.3f}, h={rh:.3f} | Statistic: {statistic_text} | Points: {self._y.size}")
        self.plot_widget.setTitle(self._title)
        self.autoscale()

    def set_current_value(self, value: float) -> None:
        self.current_index_line.setPos(float(value))
        self.current_index_line.show()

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
        self._comparison_x = np.asarray(x_values, dtype=np.float64)
        self._comparison_y = np.asarray(profile, dtype=np.float64)
        self.plot_widget.getAxis("right").setLabel(str(label))
        self._refresh_comparison_curve()
        self._refresh_profile_legend()
        self.autoscale()

    def clear_comparison_profile(self) -> None:
        self._comparison_x = np.array([], dtype=np.float64)
        self._comparison_y = np.array([], dtype=np.float64)
        self.comparison_curve.setData([], [])
        self._update_comparison_visibility()
        self._refresh_profile_legend()

    def set_annotation_color(self, color: str) -> None:
        self._annotation_color = str(color)
        self._refresh_curve()
