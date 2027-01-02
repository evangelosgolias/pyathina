from __future__ import annotations


import math
from copy import deepcopy

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QRect, Qt, pyqtSignal
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import (
    QMessageBox,
    QApplication,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)
from pyathina import plot_options
from pyathina.curve_drawing import ProfileCurve
from pyathina.plot_defaults import plot_defaults, show_grid
from pyathina.theme import apply_plot_theme, set_label_role
from pyathina.toolbar import Toolbar, ToolButton, captioned
from pyathina.formatting import axis_unit, compact_number, in_units
from pyathina.ui_features import CompactDoubleSpinBox, run_dialog
from pyathina.viewer import LinkedCrosshairLine
from pyathina.profile_operations import (
    ProfileDropPlotWidget,
    ProfileOperationsBar,
)
from pyathina.live_profile import LiveProfileHideMixin, scale_basis
from pyathina.profile_graph import ProfileGraphMixin
from pyathina.profile_measurement import (
    CURSOR_COLORS,
    style_measurement_state,
    measurement_readout_html,
)
from pyathina.info_cursor import LogModeWatcher, from_view, label_parts, log_axes, to_view
from pyathina.place_fields import PlaceRow, unit_of_places
from pyathina.plain_text import plain_label
from pyathina.plot_options import GuideLine
from pyathina.point_trace import PointTrace, point_trace_button
from pyathina.qt_signals import signals_blocked


def _update_point_trace(window) -> None:
    """Work out the window's Point trace dots again. The measurement
    methods are shared with graphs that have none (z-profile, saved
    profiles: see profileviewer)."""
    trace = getattr(window, "point_trace", None)
    if trace is not None:
        trace.update()


def _starting_cursor_points(view_box, log=(False, False)) -> list[tuple[float, float]]:
    """Where Measure puts its two cursors: 35 % and 65 % across the view,
    as values (``log``: the x and y axes are log axes, whose view holds
    log10 of the values)."""
    x_range, y_range = view_box.viewRange()
    return [
        (
            from_view(x_range[0] + fraction * (x_range[1] - x_range[0]), log[0]),
            from_view(y_range[0] + fraction * (y_range[1] - y_range[0]), log[1]),
        )
        for fraction in (0.35, 0.65)
    ]


# The Measure state of a graph (its cursors, marked distances, spacing lines
# and scale label) holds values in the graph's units. Lines and labels are
# placed where the view has them: on a log axis at log10 of the value.
# Curves (PlotDataItem) take the values; pyqtgraph puts them on log axes.
def _plot_log(window) -> tuple[bool, bool]:
    plot = getattr(window, "plot_widget", None)
    return log_axes(plot.getPlotItem()) if plot is not None else (False, False)


def _view_point(window, x: float, y: float) -> tuple[float, float]:
    """A value point where the window's view has it."""
    log_x, log_y = _plot_log(window)
    return to_view(x, log_x), to_view(y, log_y)


def _value_point(window, x: float, y: float) -> tuple[float, float]:
    """A point of the window's view as values."""
    log_x, log_y = _plot_log(window)
    return from_view(x, log_x), from_view(y, log_y)


def _watch_log_mode(window) -> None:
    """Draw the Measure overlays again when log axes go on or off."""
    plot = window.plot_widget.getPlotItem()
    watcher = getattr(window, "_measure_log_watcher", None)
    if watcher is None:
        window._measure_log_watcher = LogModeWatcher(
            plot, window._measure_log_mode_changed
        )
    elif watcher not in plot.items:  # the graph was cleared
        plot.addItem(watcher, ignoreBounds=True)


def scale_still_holds(x, before) -> bool:
    """Whether a scale set from two cursors on the x values ``before`` is one
    for ``x`` too: the same points as far apart (moved together, or mirrored).
    Each within a fiftieth of a step, which single precision and values written
    with few decimals take. How far another number of points was apart is not
    known: it is taken to hold."""
    x, before = np.asarray(x, dtype=np.float64), np.asarray(before, dtype=np.float64)
    if x.size != before.size:
        return True
    there = np.isfinite(before)
    if not np.array_equal(np.isfinite(x), there):
        return False
    if np.count_nonzero(there) < 2:
        return True
    x, before = x[there] - x[there][0], before[there] - before[there][0]
    lengths = [np.sum(np.abs(np.diff(values))) for values in (x, before)]
    off = min(np.max(np.abs(x - before)), np.max(np.abs(x + before)))
    return bool(np.isclose(*lengths, rtol=1e-4, atol=0.0) and off <= 0.02 * lengths[1] / (before.size - 1))


# Decimals of the fields for known distances, whatever their unit: with six, a
# signal of 1e-9 became 1e-6, the smallest value there.
DISTANCE_DECIMALS = 30


def _standard_deviation(distances) -> str:
    """Of a sample (n − 1), as ROI stats: a few spacings came out up to 29 %
    too even. One spacing has none."""
    if len(distances) < 2:
        return ""
    return f"standard deviation={np.std(distances, ddof=1):.6g}, "


class LineCalibrationDialog(QDialog):
    """Ask for the real distance between the two measurement cursors."""

    def __init__(
        self,
        current_distance: float,
        unit: str = "",
        parent=None,
        *,
        title: str = "Calibrate distances",
        explanation: str = (
            "Enter the real distance between the two cursors. The x-axis "
            "and all measurements are then shown in calibrated units."
        ),
        distance_label: str = "Distance between cursors:",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        layout = QFormLayout(self)
        explanation_label = QLabel(explanation)
        explanation_label.setWordWrap(True)
        layout.addRow(explanation_label)
        self.spin_distance = CompactDoubleSpinBox()
        self.spin_distance.setDecimals(DISTANCE_DECIMALS)
        self.spin_distance.setRange(10.0**-DISTANCE_DECIMALS, 1e12)
        self.spin_distance.setValue(float(current_distance))
        layout.addRow(distance_label, self.spin_distance)
        self.edit_unit = QLineEdit(str(unit))
        self.edit_unit.setPlaceholderText("optional, e.g. nm or µm")
        layout.addRow("Unit:", self.edit_unit)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def distance(self) -> float:
        return float(self.spin_distance.value())

    def unit(self) -> str:
        return self.edit_unit.text().strip()


class DistanceCalibrationDialog(QDialog):
    def __init__(
        self,
        current_dx: float,
        current_dy: float,
        can_calibrate: bool = True,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._reset_requested = False
        self._show_scale_requested = False
        self.setWindowTitle("Set measurement scale")
        layout = QFormLayout(self)
        explanation = QLabel(
            "Enter the known distances represented by the current "
            "crosshair positions."
        )
        explanation.setWordWrap(True)
        layout.addRow(explanation)
        self.spin_x_distance = CompactDoubleSpinBox()
        self.spin_y_distance = CompactDoubleSpinBox()
        for spin, value in (
            (self.spin_x_distance, current_dx),
            (self.spin_y_distance, current_dy),
        ):
            spin.setRange(0.0, 1e12)
            spin.setDecimals(DISTANCE_DECIMALS)
            spin.setValue(float(value))
            spin.setSingleStep(0.1)
        if current_dx == 0.0:
            self.spin_x_distance.setEnabled(False)
            self.spin_x_distance.setToolTip(
                "Move the crosshairs apart horizontally to calibrate x."
            )
        else:
            self.spin_x_distance.setMinimum(10.0**-DISTANCE_DECIMALS)
        if current_dy == 0.0:
            self.spin_y_distance.setEnabled(False)
            self.spin_y_distance.setToolTip(
                "Move the crosshairs apart vertically to calibrate y."
            )
        else:
            self.spin_y_distance.setMinimum(10.0**-DISTANCE_DECIMALS)
        layout.addRow("Known Δx:", self.spin_x_distance)
        layout.addRow("Known Δy:", self.spin_y_distance)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        reset_button = buttons.addButton(
            "Reset scale",
            QDialogButtonBox.ButtonRole.ResetRole,
        )
        show_scale_button = buttons.addButton(
            "Show scale",
            QDialogButtonBox.ButtonRole.ActionRole,
        )
        show_scale_button.setEnabled(bool(can_calibrate))
        reset_button.clicked.connect(self._request_reset)
        show_scale_button.clicked.connect(self._request_show_scale)
        ok_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
        ok_button.setEnabled(bool(can_calibrate))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def distances(self) -> tuple[float, float]:
        return (
            float(self.spin_x_distance.value()),
            float(self.spin_y_distance.value()),
        )

    def _request_reset(self) -> None:
        self._reset_requested = True
        self.accept()

    def reset_requested(self) -> bool:
        return self._reset_requested

    def _request_show_scale(self) -> None:
        self._show_scale_requested = True
        self.accept()

    def show_scale_requested(self) -> bool:
        return self._show_scale_requested


class LineProfileWindow(ProfileGraphMixin, LiveProfileHideMixin, QMainWindow):
    graph_kind = "line"
    hidden = pyqtSignal()
    profile_width_changed = pyqtSignal(int)
    save_requested = pyqtSignal()
    comparison_requested = pyqtSignal()
    save_parameters_requested = pyqtSignal()
    restore_parameters_requested = pyqtSignal()
    reverse_requested = pyqtSignal()
    operation_result_requested = pyqtSignal(object, object, str, object)
    profiles_dropped = pyqtSignal(object)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Line profile")
        self.resize(920, 560)

        self._x = np.array([], dtype=np.float64)
        self._y = np.array([], dtype=np.float64)
        self._stack_name = ""
        self._frame_value = np.nan
        self._profile_width = plot_defaults().line_profile_width
        self._line_points = None
        self._x_label = "distance"
        self._source_name = ""
        self._analysis_metadata = None
        self._quiet_action_geometry: QRect | None = None
        self._comparison_x = np.array([], dtype=np.float64)
        self._comparison_y = np.array([], dtype=np.float64)
        self._comparison_label = "comparison dataset"
        self._x_scale = 1.0
        self._y_scale = 1.0
        self._scale_kind: str | None = None
        self._calibration_reference: tuple[float, float] | None = None
        self._calibration_unit = ""
        self._calibration_source = ""  # "cursors" (Calibrate) or "line" (Scale)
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
        self._init_profile_graph_state()
        self._scale_annotation_raw: tuple[
            tuple[float, float], tuple[float, float]
        ] | None = None
        self._scale_annotation_items: list[pg.GraphicsObject] = []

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
        self.spin_profile_width = QSpinBox()
        self.spin_profile_width.setRange(1, 200)
        self.spin_profile_width.setValue(self._profile_width)
        self.spin_profile_width.setSuffix(" px")
        self.spin_profile_width.setToolTip(
            "The strip's full width: this many lines, 1 px apart across the\n"
            "profile line, are averaged (1: the line alone).\n"
            "Igor athina's line profile Sampling w is Width 2w + 1 here."
        )
        self.btn_reverse_line = ToolButton(
            "Reverse", "reverse",
            tooltip="Swap Start and End for the current line profile",
        )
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
        self.chk_compare_profile = ToolButton(
            "Compare", "compare", checkable=True,
            tooltip="Compare with another dataset",
        )
        self.edit_compare_path = QLineEdit()
        self.edit_compare_path.setPlaceholderText("root/folder/dataset")
        self.edit_compare_path.setEnabled(False)
        self.edit_compare_path.setVisible(False)

        self.btn_measure = ToolButton(
            "Measure", "measure", checkable=True,
            tooltip="Measure distances with two cursors",
        )
        self.btn_point_trace = point_trace_button()
        self._create_profile_graph_controls()
        self.btn_measure_avg = ToolButton(
            "Spacing", "spacing", checkable=True,
            tooltip="Measure consecutive line spacings and report statistics",
        )
        # Calibrate (Measure row): real distance between the two cursors of
        # this profile window. Press again for the natural scale.
        self.btn_set_scale = ToolButton(
            "Calibrate", "calibrate",
            tooltip="Calibrate distances from the two cursors in this profile "
            "window. Press again to return to the natural scale.",
        )
        self.btn_set_scale.setEnabled(False)
        self.btn_calibrate = self.btn_set_scale
        # Scale (toolbar): real length of the line drawn on the image.
        self.btn_scale_line = ToolButton(
            "Scale", "scale",
            tooltip="Scale distances from the line drawn on the image: enter the "
            "real length between its start and end points. Press again to "
            "return to the natural scale.",
        )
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
        self.toolbar.add_group(
            self.btn_parameter_menu,
            captioned(self.spin_profile_width, "Width"),
            self.btn_reverse_line,
        )
        self.toolbar.add_group(
            self.btn_point_trace,
            self.btn_measure,
            self.btn_scale_line,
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

        self.measurement_label = QLabel(
            "Measurement off — enable Measure"
        )
        self.measurement_label.setWordWrap(True)
        self.measurement_label.hide()
        self.scale_status_label = QLabel()
        set_label_role(self.scale_status_label, "hint")
        self.scale_status_label.setWordWrap(True)
        self._update_scale_status()

        self.info_label = plain_label("No line profile yet: draw a line on an image window and press L.")
        self.info_label.setWordWrap(True)

        self.plot_widget = ProfileDropPlotWidget()
        apply_plot_theme(self.plot_widget)
        self.plot_widget.setLabel("left", "Signal")
        self.plot_widget.setLabel("bottom", self._x_label)
        self._refresh_scale_hint()
        show_grid(self.plot_widget)
        self.plot_widget.setMenuEnabled(True)
        self.legend = self.plot_widget.addLegend(offset=(10, 10))
        self.curve = ProfileCurve([], [], symbol=None)
        self.plot_widget.addItem(self.curve)
        self._profile_graph_apply_target_style("main")
        self.legend.hide()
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
        self.plot_widget.getViewBox().sigRangeChanged.connect(
            self._sync_measurement_edge_handles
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
        # Point trace: the mouse over the graph (and the Measure cursors)
        # as dots on the image along the line.
        self.point_trace = PointTrace(
            self.plot_widget.getPlotItem(),
            self.plot_widget,
            self,
            samples=lambda: self._x,
            line=self.line_points,
            cursors=self._point_trace_cursors,
            curve=self.curve,
            button=self.btn_point_trace,
        )

        self.places = PlaceRow(("From", "to"), "line")
        self.places.take_before(self.toolbar)
        outer.addWidget(self.toolbar)
        outer.addWidget(self.measurement_toolbar)
        outer.addWidget(self.places)
        outer.addWidget(self.edit_compare_path)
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
        self.spin_profile_width.valueChanged.connect(
            self.profile_width_changed
        )
        self.btn_reverse_line.pressed.connect(
            self._capture_quiet_action_geometry
        )
        self.btn_reverse_line.clicked.connect(self.reverse_requested)
        self.chk_compare_profile.toggled.connect(
            self._comparison_toggled
        )
        self.edit_compare_path.editingFinished.connect(
            self.comparison_requested
        )
        self.edit_compare_path.returnPressed.connect(
            self.comparison_requested
        )
        self.btn_measure.toggled.connect(self._measure_toggled)
        self.btn_measure_avg.toggled.connect(self._measure_average_toggled)
        self.btn_set_scale.clicked.connect(self._calibrate_clicked)
        self.btn_scale_line.clicked.connect(self._scale_line_clicked)
        self.btn_mark_distance.clicked.connect(self.mark_distance)
        self.btn_reciprocal_mode.toggled.connect(
            self._reciprocal_mode_toggled
        )
        self.btn_clear_measurements.clicked.connect(self.clear_measurements)
        self._connect_profile_graph_controls()
        self.plot_widget.scene().sigMouseClicked.connect(
            self._plot_mouse_clicked
        )

    def clear_profile(self) -> None:
        self.operations_bar.cancel_region_operation()
        self.clear_dropped_profiles()
        self.graph_look.set_legend(None)
        self._x = np.array([], dtype=np.float64)
        self._y = np.array([], dtype=np.float64)
        self._stack_name = ""
        self._frame_value = np.nan
        self._profile_width = 1
        self._line_points = None
        self.places.show_places([])
        self._x_label = "distance"
        self._source_name = ""
        self._analysis_metadata = None
        self._comparison_x = np.array([], dtype=np.float64)
        self._comparison_y = np.array([], dtype=np.float64)
        self.btn_save_profile.setEnabled(False)
        self.curve.setData([], [])
        self.clear_comparison_profile()
        self.plot_widget.enableAutoRange(x=False, y=False)
        self.info_label.setText("No line profile yet: draw a line on an image window and press L.")
        self.plot_widget.setTitle("")
        self._update_axis_labels()
        self.clear_measurements()
        self.point_trace.update()

    def forget_curve(self) -> None:
        """Opened again for an image without a line yet: the curve it showed
        when it was closed is of another line. Added curves stay."""
        self._x = self._y = np.array([], dtype=np.float64)
        self._line_points = None
        self.places.show_places([])
        self.btn_save_profile.setEnabled(False)
        self.curve.setData([], [])
        self.info_label.setText("No line profile yet: draw a line on an image window and press L.")
        self.info_label.setToolTip("")
        self.point_trace.update()

    def _operation_profile_data(self):
        return self._profile_graph_operation_data(self._x, self._y)

    def metadata_as_shown(self) -> dict | None:
        if not self.is_calibrated() or self._analysis_metadata is None:
            return self._analysis_metadata
        metadata = deepcopy(self._analysis_metadata)
        metadata["result"].update(
            x_label=self.plot_widget.getAxis("bottom").labelText,
            distance_axis_attrs={
                **metadata["result"]["distance_axis_attrs"],
                "units": self.calibration_unit(),
                "long_name": "calibrated distance",
                "calibration_scale": float(self.x_scale()),
                "calibration_reference": float(self._calibration_reference[0]),
            },
        )
        return metadata

    def _capture_quiet_action_geometry(self) -> None:
        self._quiet_action_geometry = (
            QRect(self.geometry()) if self.isVisible() else None
        )

    def take_quiet_action_geometry(self) -> QRect | None:
        geometry = self._quiet_action_geometry
        self._quiet_action_geometry = None
        return QRect(geometry) if geometry is not None else None

    def line_points(self):
        """Return the physical endpoints of the current profile selection."""
        return self._line_points

    def profile_width(self) -> int:
        """Return the current sampling width in pixels."""
        return int(self._profile_width)

    def set_profile(self, distance_axis, profile, frame_value, stack_name, line_points, profile_width, x_label="distance", width_text=None, source_name=None, analysis_metadata=None) -> None:
        basis = scale_basis(self._analysis_metadata, self._x_label)
        self._x = np.asarray(distance_axis, dtype=np.float64)
        self._y = np.asarray(profile, dtype=np.float64)
        self._frame_value = float(frame_value)
        self._stack_name = str(stack_name)
        self._profile_width = int(profile_width)
        self._line_points = line_points
        self._x_label = str(x_label)
        self._source_name = str(source_name or stack_name)
        self._analysis_metadata = analysis_metadata
        self._main_curve_of(analysis_metadata, self._source_name)
        if self.is_calibrated() and scale_basis(analysis_metadata, self._x_label) != basis:
            self.reset_scale()  # set for the line of another image
        self.btn_save_profile.setEnabled(self._y.size > 0)
        with signals_blocked(self.spin_profile_width):
            self.spin_profile_width.setValue(self._profile_width)
        self._update_axis_labels()
        self._refresh_curve()

        (x1, y1), (x2, y2) = line_points
        width_info = str(width_text) if width_text else f"{self._profile_width} px"
        unit = self._unit_of_places()
        self.info_label.setText(
            " · ".join(
                (
                    self._stack_name,
                    f"z = {compact_number(self._frame_value, 6)}",
                    f"({x1:.4g}, {y1:.4g}) → ({x2:.4g}, {y2:.4g}){unit}",
                    f"width {width_info}",
                    f"{self._y.size} points",
                )
            )
        )
        self.info_label.setToolTip(
            f"Stack: {self._stack_name}\n"
            f"z = {compact_number(self._frame_value)}\n"
            f"Line: ({compact_number(x1)}, {compact_number(y1)}) → "
            f"({compact_number(x2)}, {compact_number(y2)})\n"
            f"Profile width: {width_info}\nPoints: {self._y.size}"
        )
        self.plot_widget.setTitle("Line profile for current frame")
        self.autoscale()
        self.point_trace.update()

    def _unit_of_places(self) -> str:
        """The unit of the line's ends on the image, with a space before it. It
        was that of the graph's axis: an XPS profile's line went from (1.7, 12.5)
        to (23.4, 12.5) eV, and one over deg and eV was in px."""
        geometry = (self._analysis_metadata or {}).get("geometry") or {}
        units = geometry.get("axis_units")
        if not isinstance(units, dict):
            return axis_unit(self._x_label)
        unit = unit_of_places(units.get("x"), units.get("y"))
        return f" {unit}" if unit else ""

    def autoscale(self) -> None:
        self.plot_widget.enableAutoRange(x=True, y=True)
        self.comparison_view.enableAutoRange(x=False, y=True)
        self._show_whole_curves()
        self.comparison_view.autoRange()
        self.plot_widget.enableAutoRange(x=False, y=False)
        self.comparison_view.enableAutoRange(x=False, y=False)
        self.graph_look.put_ranges()  # (the view of Compare moved this one)

    def _refresh_curve(self) -> None:
        self.curve.setData(
            self._x,
            self._y,
            symbol=None,
            connect="finite",
        )
        self._profile_graph_apply_target_style("main")
        self._refresh_comparison_curve()

    def set_annotation_color(self, color: str) -> None:
        self._profile_graph_set_target_color("main", str(color))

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
        distance_axis,
        profile,
        *,
        label: str = "Comparison",
        angle_period: float | None = None,
    ) -> None:
        self._comparison_angle_period = angle_period
        self._comparison_x = np.asarray(distance_axis, dtype=np.float64)
        self._comparison_y = np.asarray(profile, dtype=np.float64)
        self._comparison_label = str(label)
        self.plot_widget.getAxis("right").setLabel(str(label))
        self._refresh_comparison_curve()
        self._refresh_profile_legend()
        self.autoscale()

    def clear_comparison_profile(self) -> None:
        self._comparison_x = np.array([], dtype=np.float64)
        self._comparison_y = np.array([], dtype=np.float64)
        self._comparison_label = "comparison dataset"
        self.comparison_curve.setData([], [])
        self._update_comparison_visibility()
        self._refresh_profile_legend()

    def x_scale(self) -> float:
        return self._x_scale

    def y_scale(self) -> float:
        return self._y_scale

    def _update_axis_labels(self) -> None:
        if self.is_calibrated():
            unit = self._calibration_unit
            name, _natural_unit = label_parts(self._x_label)
            label = f"calibrated {name} ({unit})" if unit else f"calibrated {name}"
        else:
            label = self._x_label
        self._update_axis_scales()
        self.plot_widget.setLabel("bottom", label)
        self.plot_widget.setLabel("left", "Signal")
        self._place_added_curves()
        self._info_cursor_traces_changed()  # it reads this axis
        self._refresh_scale_hint()

    def _update_axis_scales(self) -> None:
        """Curve data stays in natural units; only the axis numbers are shown
        scaled, matching the calibrated measurement read-outs. The right-click
        menu's Plot Options draw other numbers than the data."""
        scale = self.x_scale() if self.is_calibrated() else 1.0
        x_scale, y_scale = plot_options.drawn_scales(self.plot_widget.getPlotItem(), scale)
        for name, drawn, data in (("bottom", x_scale, scale), ("left", y_scale, 1.0)):
            axis = self.plot_widget.getAxis(name)
            axis.data_scale = data
            axis.setScale(drawn)

    def drawn_scales(self) -> tuple[float, float]:
        """What the axes multiply the x and y drawn by."""
        return tuple(float(self.plot_widget.getAxis(name).scale) for name in ("bottom", "left"))

    def _plot_option_toggled(self, _checked: bool = False) -> None:
        if self.is_calibrated():
            self._update_axis_scales()
        super()._plot_option_toggled()

    def is_calibrated(self) -> bool:
        return self._scale_kind is not None

    def calibration_unit(self) -> str:
        return self._calibration_unit

    def _x_on_own_axis(self, x, unit: str, calibrated: bool):
        """A scaled line profile stays in its own units here and its axis'
        numbers are scaled, so distances that are real lengths already, as
        the scale's are, are divided by it."""
        own = super()._x_on_own_axis(x, unit, calibrated)
        if not self.is_calibrated():
            return own
        scaled = in_units(x, unit, self.calibration_unit())
        same_unit = in_units(1.0, self.own_x_unit(), self.calibration_unit()) == 1.0
        if scaled is None or (not calibrated and (own is x or same_unit)):
            return own
        return scaled / self.x_scale()

    def _x_by_numbers(self, x):
        # (x = 3 stood at 6.97 of an axis with a scale of 2.32.)
        return x / self.x_scale() if self.is_calibrated() else x

    def _shown_x_unit(self) -> str:
        return self.calibration_unit() if self.is_calibrated() else self.own_x_unit()

    def _calibrate_clicked(self) -> None:
        """Calibrate from this window's cursors, or reset if it was used."""
        if self._calibration_source == "cursors":
            self.reset_scale()
            return
        if not self._default_measurement_mode_active():
            return
        if len(self._measure_points_raw) != 2:
            self.measurement_label.setText(
                "Place the two cursors on features a known distance apart, "
                "then press Calibrate."
            )
            return
        if not plot_options.shows_own_x(self.plot_widget.getPlotItem()):
            self.measurement_label.setText(plot_options.NOT_OWN_X.format(again="press Calibrate"))
            return
        (x1, _y1), (x2, _y2) = self._measure_points_raw
        raw_dx = abs(x2 - x1)
        if raw_dx <= 0.0:
            QMessageBox.information(
                self,
                "Calibrate distances",
                "Move the two cursors apart along the profile first.",
            )
            return
        dialog = self._calibration_dialog(raw_dx)
        if not run_dialog(dialog):
            return
        self.calibrate_distance(dialog.distance(), dialog.unit())

    def _calibration_dialog(self, raw_dx: float) -> LineCalibrationDialog:
        return LineCalibrationDialog(
            raw_dx * self.x_scale(),
            self._calibration_unit,
            parent=self,
        )

    def _natural_line_length(self) -> float:
        """Length of the image line that defines this profile (axis units)."""
        if self._x.size >= 2:
            return float(abs(self._x[-1] - self._x[0]))
        return 0.0

    def _scale_line_clicked(self) -> None:
        """Scale from the image line length, or reset if Scale was used."""
        if self._calibration_source == "line":
            self.reset_scale()
            return
        length = self._natural_line_length()
        if length <= 0.0:
            QMessageBox.information(
                self,
                "Scale distances",
                "Draw a line on an image and plot its profile first.",
            )
            return
        dialog = LineCalibrationDialog(
            length * (self.x_scale() if self.is_calibrated() else 1.0),
            self._calibration_unit,
            parent=self,
            title="Scale distances",
            explanation=(
                "Enter the real length of the line drawn on the image "
                "(from its start point to its end point). The x-axis and "
                "all measurements are then shown in scaled units."
            ),
            distance_label="Length of the line:",
        )
        if not run_dialog(dialog):
            return
        self.scale_to_line_length(dialog.distance(), dialog.unit())

    def scale_to_line_length(self, known_length: float, unit: str = "") -> None:
        """Scale distances so the whole image line equals ``known_length``."""
        length = self._natural_line_length()
        if length <= 0.0 or known_length <= 0.0:
            raise ValueError("A profile line and a positive length are required.")
        self._apply_distance_scale(
            float(known_length) / length,
            float(known_length),
            unit,
            source="line",
        )

    def calibrate_distance(self, known_distance: float, unit: str = "") -> None:
        """Scale distances so the cursor separation equals ``known_distance``."""
        if len(self._measure_points_raw) != 2:
            raise ValueError("Two cursor positions are required.")
        (x1, _y1), (x2, _y2) = self._measure_points_raw
        raw_dx = abs(x2 - x1)
        if raw_dx <= 0.0 or known_distance <= 0.0:
            raise ValueError("The cursors and the known distance must be apart.")
        self._apply_distance_scale(
            float(known_distance) / raw_dx,
            float(known_distance),
            unit,
            source="cursors",
        )

    def _apply_distance_scale(
        self,
        x_scale: float,
        reference: float,
        unit: str,
        *,
        source: str,
    ) -> None:
        self._calibration_source = source
        self._x_scale = float(x_scale)
        # Calibrate and Scale ask for a real length, also with Reciprocal on.
        self._scale_kind = "real"
        self._calibration_reference = (float(reference), 0.0)
        self._calibration_unit = str(unit or "").strip()
        self._update_scale_status()
        self._refresh_measurement_outputs()

    def _show_scale_dialog(self) -> None:
        if not self._default_measurement_mode_active():
            return
        if not plot_options.shows_own_x(self.plot_widget.getPlotItem()):
            self.measurement_label.setText(plot_options.NOT_OWN_X.format(again="press Scale"))
            return
        can_calibrate = len(self._measure_points_raw) == 2
        if can_calibrate:
            (x1, y1), (x2, y2) = self._measure_points_raw
            current_dx = self._reported_distance(abs(x2 - x1), "x")
            current_dy = self._reported_distance(abs(y2 - y1), "y")
        else:
            current_dx = 0.0
            current_dy = 0.0
        dialog = DistanceCalibrationDialog(
            current_dx,
            current_dy,
            can_calibrate=can_calibrate,
            parent=self,
        )
        if run_dialog(dialog):
            if dialog.reset_requested():
                self.reset_scale()
            else:
                self.calibrate_current_measurement(*dialog.distances())
                if dialog.show_scale_requested():
                    self.show_scale_annotation()

    def calibrate_current_measurement(
        self,
        known_dx: float,
        known_dy: float,
    ) -> None:
        if len(self._measure_points_raw) != 2:
            raise ValueError("Two crosshair positions are required.")
        plot = self.plot_widget.getPlotItem()
        if not plot_options.shows_own_x(plot):
            raise ValueError(plot_options.NOT_OWN_X.format(again="set the scale"))
        (x1, y1), (x2, y2) = self._measure_points_raw
        raw_dx = abs(x2 - x1)
        raw_dy = abs(y2 - y1)
        x_scale = self.x_scale()
        y_scale = self.y_scale()
        if raw_dx > 0.0:
            if known_dx <= 0.0:
                raise ValueError("Known Δx must be positive.")
            x_scale = float(known_dx) / raw_dx
        if raw_dy > 0.0:
            if known_dy <= 0.0:
                raise ValueError("Known Δy must be positive.")
            # With dy/dx on the cursors are apart by a slope.
            y_scale = float(known_dy) / (raw_dy * plot_options.drawn_scales(plot, x_scale)[1])
        self._x_scale = x_scale
        self._y_scale = y_scale
        self._scale_kind = (
            "reciprocal"
            if self.btn_reciprocal_mode.isChecked()
            else "real"
        )
        self._calibration_reference = (float(known_dx), float(known_dy))
        self._update_scale_status()
        self._refresh_measurement_outputs()

    def set_axis_scales(self, x_scale: float, y_scale: float) -> None:
        if x_scale <= 0.0 or y_scale <= 0.0:
            raise ValueError("Axis scales must be positive.")
        self._x_scale = float(x_scale)
        self._y_scale = float(y_scale)
        self._refresh_measurement_outputs()

    def _refresh_measurement_outputs(self) -> None:
        """Redraw measurement overlays once after calibration state changes."""
        if not self.btn_measure_avg.isChecked():  # Spacing hides the cursors
            self._redraw_measurement()
        self._redraw_marked_measurements()
        self._redraw_scale_annotation()
        self._redraw_average_measurements()
        if self._average_positions_raw:
            self._update_average_statistics(
                final=not self.btn_measure_avg.isChecked()
            )

    def reset_scale(self) -> None:
        self._scale_kind = None
        self._calibration_reference = None
        self._calibration_unit = ""
        self._calibration_source = ""
        self._x_scale = 1.0
        self._y_scale = 1.0
        self._scale_annotation_raw = None
        self._update_scale_status()
        self._refresh_measurement_outputs()

    def scale_state(self) -> dict | None:
        """The scale set by hand, for an experiment's window layout."""
        if self._scale_kind is None:
            return None
        return {
            "kind": self._scale_kind,
            "x_scale": self._x_scale,
            "y_scale": self._y_scale,
            "reference": self._calibration_reference,
            "unit": self._calibration_unit,
            "source": self._calibration_source,
        }

    def restore_scale_state(self, state) -> None:
        self.reset_scale()
        if not isinstance(state, dict):
            return
        # Of Calibrate and Scale it is a real length; "reciprocal" was kept
        # with one set while Reciprocal was on.
        self._scale_kind = "real" if state["source"] else str(state["kind"])
        self._x_scale = float(state["x_scale"])
        self._y_scale = float(state["y_scale"])
        self._calibration_reference = tuple(float(value) for value in state["reference"])
        self._calibration_unit = str(state["unit"])
        self._calibration_source = str(state["source"])
        self._update_scale_status()
        self._refresh_measurement_outputs()

    def _scale_hint(self) -> str:
        """Status while no manual scale is set: measurements are in the
        plot axis' own units."""
        plot = getattr(self, "plot_widget", None)
        label = str(plot.getAxis("bottom").labelText or "") if plot is not None else ""
        unit = axis_unit(label).strip()
        units = f"in {unit} (axis units)" if unit else "in axis units"
        return f"Measurements {units}; no manual scale set."

    def _refresh_scale_hint(self) -> None:
        """Follow a new axis label (only while no manual scale is set)."""
        if (
            getattr(self, "_scale_kind", None) is None
            and getattr(self, "scale_status_label", None) is not None
        ):
            self.scale_status_label.setText(self._scale_hint())

    def _update_scale_status(self) -> None:
        update_axis = getattr(self, "_update_axis_labels", None)
        if update_axis is not None and hasattr(self, "plot_widget"):
            update_axis()
        source = getattr(self, "_calibration_source", "")
        scale_line_button = getattr(self, "btn_scale_line", None)
        calibrated = self._scale_kind is not None
        style_measurement_state(
            self.btn_set_scale,
            calibrated and source != "line",
        )
        if scale_line_button is not None:
            style_measurement_state(
                scale_line_button,
                calibrated and source == "line",
            )
        if not calibrated:
            self.scale_status_label.setText(self._scale_hint())
            return
        domain = (
            "Reciprocal-space"
            if self._scale_kind == "reciprocal"
            else "Real-space"
        )
        reference = self._calibration_reference
        if reference is not None and reference[1] == 0.0:
            unit_text = getattr(self, "_calibration_unit", "")
            unit = f" {unit_text}" if unit_text else ""
            if source == "line":
                text = (
                    f"{domain} distances scaled: line length = "
                    f"{reference[0]:.6g}{unit}. Press Scale to reset."
                )
            else:
                text = (
                    f"{domain} distances calibrated: cursor distance = "
                    f"{reference[0]:.6g}{unit}. Press Calibrate to reset."
                )
        elif reference is None:
            text = f"{domain} scale calibrated."
        else:
            text = (
                f"{domain} scale calibrated at Δx={reference[0]:.6g}, "
                f"Δy={reference[1]:.6g}."
            )
        self.scale_status_label.setText(text)

    def _reciprocal_mode_toggled(self, enabled: bool) -> None:
        if not self.btn_measure_avg.isChecked():
            self._redraw_measurement()
        self._redraw_marked_measurements()
        self._redraw_scale_annotation()
        if self._average_positions_raw:
            self._update_average_statistics(
                final=not self.btn_measure_avg.isChecked()
            )

    def _reported_distance(self, axis_distance: float, axis: str) -> float:
        distance = abs(float(axis_distance))
        scale = self._distance_scales()[0 if axis == "x" else 1]
        reciprocal = self.btn_reciprocal_mode.isChecked()
        direct_domain = (
            self._scale_kind == ("reciprocal" if reciprocal else "real")
        )
        if self._scale_kind is None:
            value = distance
        elif direct_domain:
            value = distance * scale
        else:
            value = distance * scale
            value = np.inf if value == 0.0 else 1.0 / value
        if reciprocal and self._scale_kind is None:
            value = np.inf if value == 0.0 else 1.0 / value
        return float(value)

    def _distance_scales(self) -> tuple[float, float]:
        """What distances on the graph are multiplied by, as its Plot Options
        are: those along x and those along y."""
        return plot_options.drawn_scales(self.plot_widget.getPlotItem(), self.x_scale(), self.y_scale())

    def _distance_name(self, axis: str) -> str:
        delta = f"Δ{axis}"
        if self.btn_reciprocal_mode.isChecked():
            return f"Reciprocal {delta}"
        # Calibrate and Scale of a line profile leave y as its axis has it.
        axis_scale = self.plot_widget.getAxis("left").scale
        if self._scale_kind is not None and (axis == "x" or self._distance_scales()[1] != axis_scale):
            return f"Scaled {delta}"
        return delta

    def _measure_toggled(self, enabled: bool) -> None:
        if self._syncing_measure_buttons:
            return
        if enabled:
            self.graph_look.drawing.set_active(False)  # one mouse mode at a time
            self._measure_points_raw = _starting_cursor_points(
                self.plot_widget.getViewBox(), _plot_log(self)
            )
            if not self.btn_measure_avg.isChecked():
                self._redraw_measurement()
        else:
            if self.btn_measure_avg.isChecked():
                self._syncing_measure_buttons = True
                try:
                    self.btn_measure_avg.setChecked(False)
                finally:
                    self._syncing_measure_buttons = False
                self._update_average_statistics(final=True)
            self._measure_points_raw.clear()
            self._redraw_measurement()
            self.btn_mark_distance.setEnabled(False)
            self.measurement_label.setText("Measurement off")
        self._update_measurement_controls_visibility()

    def _measure_average_toggled(self, enabled: bool) -> None:
        if self._syncing_measure_buttons:
            return
        if enabled:
            self.graph_look.drawing.set_active(False)
            if not self.btn_measure.isChecked():
                self._syncing_measure_buttons = True
                try:
                    self.btn_measure.setChecked(True)
                finally:
                    self._syncing_measure_buttons = False
                self._measure_toggled(True)
            self._average_positions_raw.clear()
            self._remove_items(self._measure_items)
            self._measure_guides.clear()
            self._measure_crosshairs.clear()
            self._redraw_average_measurements()
            self.measurement_label.setText(
                "Measure avg active: click consecutive x positions; "
                "disable the button to finish."
            )
        else:
            if self.btn_measure.isChecked():
                self._redraw_measurement()
            if self.average_axis_distances().size:
                self._update_average_statistics(final=True)
        self._update_measurement_controls_visibility()

    def _default_measurement_mode_active(self) -> bool:
        return bool(
            self.btn_measure.isChecked()
            and not self.btn_measure_avg.isChecked()
        )

    def _point_trace_cursors(self) -> list[float]:
        """Where the Measure cursors are on the x axis (Point trace)."""
        if not self._default_measurement_mode_active():
            return []
        return [x for x, _y in self._measure_points_raw]

    def _measure_log_mode_changed(self) -> None:
        """Log axes went on or off: the Measure overlays go where the view
        now has their values."""
        if not self.btn_measure_avg.isChecked():
            self._redraw_measurement()
        self._redraw_marked_measurements()
        self._redraw_scale_annotation()
        self._redraw_average_measurements()

    def _update_measurement_action_states(self) -> None:
        default_mode = self._default_measurement_mode_active()
        self.btn_set_scale.setEnabled(default_mode)
        self.btn_mark_distance.setEnabled(
            default_mode and len(self._measure_points_raw) == 2
        )

    def _update_measurement_controls_visibility(self) -> None:
        visible = (
            self.btn_measure.isChecked()
            or self.btn_measure_avg.isChecked()
        )
        for button in self._measurement_detail_buttons:
            button.setVisible(visible)
        self.measurement_toolbar.setVisible(visible)
        self.measurement_label.setVisible(visible)
        self._update_measurement_action_states()
        _update_point_trace(self)

    def _plot_mouse_clicked(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if not self.btn_measure_avg.isChecked() or self.graph_look.drawing.is_active():
            return
        view_box = self.plot_widget.getViewBox()
        if not view_box.sceneBoundingRect().contains(event.scenePos()):
            return
        point = view_box.mapSceneToView(event.scenePos())
        self._add_average_position(point.x())
        event.accept()

    def _add_measurement_point(self, scaled_x: float, scaled_y: float) -> None:
        raw_point = _value_point(self, float(scaled_x), float(scaled_y))
        if not self._measure_points_raw:
            self._measure_points_raw.append(raw_point)
        elif len(self._measure_points_raw) == 1:
            self._measure_points_raw.append(raw_point)
        else:
            self._measure_points_raw[1] = raw_point
        self._redraw_measurement()

    def _remove_items(self, items: list[pg.GraphicsObject]) -> None:
        for item in items:
            self.plot_widget.removeItem(item)
        items.clear()

    def _clamped_measurement_point(
        self,
        x: float,
        y: float,
    ) -> tuple[float, float]:
        x_range, y_range = self.plot_widget.getViewBox().viewRange()
        x_low, x_high = sorted(float(value) for value in x_range)
        y_low, y_high = sorted(float(value) for value in y_range)
        x_margin = max((x_high - x_low) * 0.015, 0.0)
        y_margin = max((y_high - y_low) * 0.015, 0.0)
        if x_high > x_low:
            x = min(max(float(x), x_low + x_margin), x_high - x_margin)
        if y_high > y_low:
            y = min(max(float(y), y_low + y_margin), y_high - y_margin)
        return float(x), float(y)

    def _sync_measurement_edge_handles(self, *_args) -> None:
        for index, state in enumerate(self._measure_crosshairs):
            if index >= len(self._measure_points_raw):
                continue
            x, y = _view_point(self, *self._measure_points_raw[index])
            if not (math.isfinite(x) and math.isfinite(y)):
                continue
            display_x, display_y = self._clamped_measurement_point(x, y)
            state["syncing"] = True
            try:
                state["target"].setPos(display_x, display_y)
            finally:
                state["syncing"] = False

    def _redraw_measurement(self) -> None:
        self._remove_items(self._measure_items)
        self._measure_guides.clear()
        self._measure_crosshairs.clear()
        self._update_measurement_action_states()
        _update_point_trace(self)
        if not self._measure_points_raw:
            return
        _watch_log_mode(self)
        points = [_view_point(self, x, y) for x, y in self._measure_points_raw]
        if not all(math.isfinite(value) for point in points for value in point):
            # A value a log axis cannot show (zero or below): the cursors
            # start again inside the view.
            self._measure_points_raw = _starting_cursor_points(
                self.plot_widget.getViewBox(), _plot_log(self)
            )[: len(points)]
            _update_point_trace(self)
            points = [_view_point(self, x, y) for x, y in self._measure_points_raw]
        for index, (x, y) in enumerate(points):
            color = CURSOR_COLORS[min(index, 1)]
            pen = pg.mkPen(color, width=1.5)
            hover_pen = pg.mkPen(color, width=3)
            vertical = LinkedCrosshairLine(
                pos=x,
                angle=90,
                movable=True,
                pen=pen,
                hoverPen=hover_pen,
                crosshair_position=lambda point_index=index: (
                    self._scaled_measurement_point(point_index)
                ),
                crosshair_moved=lambda new_x, new_y, point_index=index: (
                    self._move_crosshair(point_index, new_x, new_y)
                ),
            )
            horizontal = LinkedCrosshairLine(
                pos=y,
                angle=0,
                movable=True,
                pen=pen,
                hoverPen=hover_pen,
                crosshair_position=lambda point_index=index: (
                    self._scaled_measurement_point(point_index)
                ),
                crosshair_moved=lambda new_x, new_y, point_index=index: (
                    self._move_crosshair(point_index, new_x, new_y)
                ),
            )
            target = pg.TargetItem(
                pos=self._clamped_measurement_point(x, y),
                size=11,
                symbol="crosshair",
                pen=pg.mkPen(color, width=2.5),
                hoverPen=pg.mkPen("#ffffff", width=3),
                movable=True,
            )
            state = {
                "vertical": vertical,
                "horizontal": horizontal,
                "target": target,
                "syncing": False,
            }
            self._measure_crosshairs.append(state)
            target.sigPositionChanged.connect(
                lambda target_item=target, point_index=index: (
                    self._crosshair_target_moved(point_index, target_item)
                )
            )
            for item in (vertical, horizontal, target):
                self.plot_widget.addItem(item, ignoreBounds=True)
                self._measure_items.append(item)
        if len(points) < 2:
            self.measurement_label.setText(
                "Measure active: click to anchor this crosshair."
            )
            return
        (x1, y1), (x2, y2) = self._measure_points_raw  # values: curves
        pen = pg.mkPen("#d32f2f", width=2, style=Qt.PenStyle.DashLine)
        horizontal = GuideLine([x1, x2], [y1, y1], pen=pen)
        vertical = GuideLine([x2, x2], [y1, y2], pen=pen)
        for item in (horizontal, vertical):
            self.plot_widget.addItem(item, ignoreBounds=True)
            self._measure_items.append(item)
            self._measure_guides.append(item)
        self._update_cursor_measurement_label()

    def _update_cursor_measurement_label(self) -> None:
        if len(self._measure_points_raw) != 2:
            return
        (x1, y1), (x2, y2) = self._measure_points_raw
        self.measurement_label.setText(
            measurement_readout_html(
                LineProfileWindow._displayed_cursor_points(self),
                delta_x=self._reported_distance(abs(x2 - x1), "x"),
                delta_y=self._reported_distance(abs(y2 - y1), "y"),
                delta_x_name=self._distance_name("x"),
                delta_y_name=self._distance_name("y"),
            )
        )

    def _displayed_cursor_points(self) -> list[tuple[float, float]]:
        """Cursor positions as read on the axes (calibrated x when set)."""
        is_calibrated = getattr(self, "is_calibrated", None)
        if is_calibrated is None or not is_calibrated():
            return list(self._measure_points_raw)
        x_scale, y_scale = self.drawn_scales()
        return [(x * x_scale, y * y_scale) for x, y in self._measure_points_raw]

    def _scaled_measurement_point(
        self,
        point_index: int,
    ) -> tuple[float, float]:
        return _view_point(self, *self._measure_points_raw[point_index])

    def _crosshair_target_moved(
        self,
        point_index: int,
        target: pg.TargetItem,
    ) -> None:
        if point_index >= len(self._measure_crosshairs):
            return
        if self._measure_crosshairs[point_index]["syncing"]:
            return
        point = target.pos()
        self._move_crosshair(point_index, point.x(), point.y())

    def _move_crosshair(
        self,
        point_index: int,
        scaled_x: float,
        scaled_y: float,
    ) -> None:
        if point_index >= len(self._measure_points_raw):
            return
        self._measure_points_raw[point_index] = _value_point(
            self, float(scaled_x), float(scaled_y)
        )
        state = self._measure_crosshairs[point_index]
        state["syncing"] = True
        try:
            state["vertical"].setPos(float(scaled_x))
            state["horizontal"].setPos(float(scaled_y))
            state["target"].setPos(
                *self._clamped_measurement_point(scaled_x, scaled_y)
            )
        finally:
            state["syncing"] = False
        _update_point_trace(self)
        if len(self._measure_points_raw) != 2:
            return
        (x1, y1), (x2, y2) = [
            (raw_x, raw_y)
            for raw_x, raw_y in self._measure_points_raw
        ]
        if len(self._measure_guides) == 2:
            self._measure_guides[0].setData([x1, x2], [y1, y1])
            self._measure_guides[1].setData([x2, x2], [y1, y2])
        self._update_cursor_measurement_label()

    def mark_distance(self, checked=False, axis: str | None = None) -> None:
        if not self._default_measurement_mode_active():
            return
        if len(self._measure_points_raw) != 2:
            return
        if axis is None:
            axis = (
                "y"
                if QApplication.keyboardModifiers()
                & Qt.KeyboardModifier.ShiftModifier
                else "x"
            )
        if axis not in {"x", "y"}:
            raise ValueError("Marked distance axis must be x or y.")
        self._marked_measurements_raw.append(
            (
                self._measure_points_raw[0],
                self._measure_points_raw[1],
                axis,
            )
        )
        self._redraw_marked_measurements()

    def show_scale_annotation(self) -> None:
        if self._scale_kind is None or len(self._measure_points_raw) != 2:
            return
        first, second = self._measure_points_raw
        self._scale_annotation_raw = (
            (first[0], first[1]),
            (second[0], first[1]),
        )
        self._redraw_scale_annotation()

    def _redraw_scale_annotation(self) -> None:
        self._remove_items(self._scale_annotation_items)
        if self._scale_annotation_raw is None or self._scale_kind is None:
            return
        (x1, y), (x2, _) = self._scale_annotation_raw
        _watch_log_mode(self)
        color = "#1565c0"
        pen = pg.mkPen(color, width=3)
        line = GuideLine([x1, x2], [y, y], pen=pen)
        label = pg.TextItem(
            f"Scale = {self._reported_distance(abs(x2 - x1), 'x'):.6g}",
            color=color,
            fill=pg.mkBrush(255, 255, 255, 230),
            anchor=(0.5, 1),
        )
        (view_x1, view_y), (view_x2, _) = (
            _view_point(self, x1, y), _view_point(self, x2, y)
        )
        label.setPos((view_x1 + view_x2) / 2.0, view_y)  # midway on screen
        shown = all(math.isfinite(v) for v in (view_x1, view_x2, view_y))
        for item in (line, label) if shown else (line,):
            self.plot_widget.addItem(item, ignoreBounds=True)
            self._scale_annotation_items.append(item)

    def _redraw_marked_measurements(self) -> None:
        self._remove_items(self._marked_measurement_items)
        if self._marked_measurements_raw:
            _watch_log_mode(self)
        pen = pg.mkPen("#6a1b9a", width=2, style=Qt.PenStyle.DashLine)
        for first_raw, second_raw, axis in self._marked_measurements_raw:
            x1, y1 = first_raw
            x2, y2 = second_raw
            if axis == "x":
                marker = GuideLine([x1, x2], [y1, y1], pen=pen)
                label_position = (x2, y1)
                axis_distance = abs(x2 - x1)
            else:
                marker = GuideLine([x1, x1], [y1, y2], pen=pen)
                label_position = (x1, y2)
                axis_distance = abs(y2 - y1)
            label = pg.TextItem(
                f"{self._distance_name(axis)} = "
                f"{self._reported_distance(axis_distance, axis):.4g}",
                color="#4a148c",
                fill=pg.mkBrush(255, 255, 255, 230),
                anchor=(0, 1),
            )
            label_position = _view_point(self, *label_position)
            label.setPos(*label_position)
            shown = all(math.isfinite(value) for value in label_position)
            for item in (marker, label) if shown else (marker,):
                self.plot_widget.addItem(item, ignoreBounds=True)
                self._marked_measurement_items.append(item)

    def _add_average_position(self, scaled_x: float) -> None:
        self._average_positions_raw.append(
            from_view(float(scaled_x), _plot_log(self)[0])
        )
        self._redraw_average_measurements()
        self._update_average_statistics(final=False)

    def average_distances(self) -> np.ndarray:
        return np.asarray(
            [
                self._reported_distance(distance, "x")
                for distance in self.average_axis_distances()
            ],
            dtype=np.float64,
        )

    def average_axis_distances(self) -> np.ndarray:
        positions = np.asarray(self._average_positions_raw, dtype=np.float64)
        if positions.size < 2:
            return np.array([], dtype=np.float64)
        return np.abs(np.diff(positions))

    def _redraw_average_measurements(self) -> None:
        self._remove_items(self._average_items)
        if self._average_positions_raw:
            _watch_log_mode(self)
        log_x = _plot_log(self)[0]
        for index, value in enumerate(self._average_positions_raw, start=1):
            position = to_view(value, log_x)
            if not math.isfinite(position):
                continue
            line = pg.InfiniteLine(
                pos=position,
                angle=90,
                movable=False,
                pen=pg.mkPen("#1565c0", width=2),
                label=str(index),
                labelOpts={"position": 0.95, "color": "#0d47a1"},
            )
            self.plot_widget.addItem(line, ignoreBounds=True)
            self._average_items.append(line)

    def _update_average_statistics(self, *, final: bool) -> None:
        axis_distances = self.average_axis_distances()
        reported_distances = self.average_distances()
        prefix = "Measure avg result" if final else "Measure avg active"
        if axis_distances.size == 0:
            self.measurement_label.setText(
                f"{prefix}: click at least two x positions."
            )
            return
        if self.btn_reciprocal_mode.isChecked():
            self.measurement_label.setText(
                f"{prefix}: n={axis_distances.size} | "
                f"average of the reciprocals={np.mean(reported_distances):.6g}, "
                f"{_standard_deviation(reported_distances)}distances="
                + ", ".join(
                    f"{value:.6g}" for value in reported_distances
                )
            )
            return
        text = (
            f"{prefix}: n={axis_distances.size} | "
            f"axis average={np.mean(axis_distances):.6g}, "
            f"{_standard_deviation(axis_distances)}distances="
            + ", ".join(f"{value:.6g}" for value in axis_distances)
        )
        if self._scale_kind is not None:
            text += (
                f" | scaled average={np.mean(reported_distances):.6g}, "
                f"{_standard_deviation(reported_distances)}distances="
                + ", ".join(
                    f"{value:.6g}" for value in reported_distances
                )
            )
        self.measurement_label.setText(text)

    def clear_measurements(self) -> None:
        """Clear: remove every Mark Δ, spacing line and scale label.

        The two Measure cursors go back to where Measure puts them, inside
        the current view; with Spacing on, clicks start a new series.
        """
        self._marked_measurements_raw.clear()
        self._remove_items(self._marked_measurement_items)
        self._average_positions_raw.clear()
        self._remove_items(self._average_items)
        self._scale_annotation_raw = None
        self._remove_items(self._scale_annotation_items)
        # Spacing switches Measure on too, so test it first.
        if self.btn_measure_avg.isChecked():
            self._measure_points_raw = _starting_cursor_points(
                self.plot_widget.getViewBox(), _plot_log(self)
            )
            text = "Measure avg active: click consecutive x positions."
        elif self.btn_measure.isChecked():
            self._measure_points_raw = _starting_cursor_points(
                self.plot_widget.getViewBox(), _plot_log(self)
            )
            self._redraw_measurement()
            text = self.measurement_label.text()
        else:
            self._measure_points_raw.clear()
            self._redraw_measurement()
            self.btn_mark_distance.setEnabled(False)
            text = "Measurement off — enable Measure or Measure avg"
        self.measurement_label.setText(text)
