from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QLabel,
    QMainWindow,
    QVBoxLayout,
    QWidget,
)

from pyathina import complex_data

from pyathina.curve_drawing import ProfileCurve
from pyathina.plot_defaults import show_grid
from pyathina.theme import apply_plot_theme, set_label_role
from pyathina.info_cursor import label_parts
from pyathina.layer_places import axis_values, saved_axis
from pyathina.lineprofile import LineProfileWindow, scale_still_holds
from pyathina.plain_text import html_text, plain_label
from pyathina.profile_graph import ProfileGraphMixin
from pyathina.profile_operations import ProfileDropPlotWidget
from pyathina.profile_style import apply_profile_curve_style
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
        x_unit: str = "",
        angle_period=None,  # the period of a curve of angles, or what gives it as it is now
        parent=None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.item_id = str(item_id)
        self._profile_name = str(name)
        self.profile_type = str(profile_type)  # e.g. "xps profile"
        self._x = np.asarray(x, dtype=np.float64).copy()
        self._x_unit = str(x_unit)
        self._angle_period = angle_period
        # Complex values (complex_data.CURVE_VIEWS): the window draws the
        # part chosen; tools take that part (the real part when both show).
        self._complex: np.ndarray | None = None
        self.curve_view = complex_data.CURVE_VIEWS[0]
        self.curve_imaginary = None
        self._y = self._take_values(y)
        self._annotation_color = str(annotation_color)
        self._x_scale = 1.0
        self._y_scale = 1.0
        self._scale_kind: str | None = None
        self._calibration_reference: tuple[float, float] | None = None
        self._calibration_unit = self._calibration_source = ""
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

        self._info_text = f"Saved {profile_type} | Source: {source_name} | "
        self.info_label = plain_label("")
        self._update_info()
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
        self.btn_save_graph = ToolButton(
            "Save graph", "save",
            tooltip="Save graph: keep the curves, legend, axes, zoom and drawing of this window under a name. "
            "Graph > Saved Graphs opens it again. Datasets are not copied.",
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
        # Complex values only: what the curve shows (Igor's cmplxMode).
        self.cmb_curve_view = QComboBox()
        for view in complex_data.CURVE_VIEWS:
            self.cmb_curve_view.addItem(complex_data.CURVE_VIEW_TEXT[view], view)
        self.cmb_curve_view.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.cmb_curve_view.setMinimumContentsLength(15)
        self.cmb_curve_view.setToolTip(
            "Show as: what the curve shows of its complex values. Real + "
            "imaginary draws the imaginary part dashed; tools take the part "
            "shown (the real part with both)."
        )
        self.cmb_curve_view.setAccessibleName("Show as")
        self.cmb_curve_view.setVisible(self._complex is not None)
        self.cmb_curve_view.currentIndexChanged.connect(
            lambda _index: self.set_curve_view(self.cmb_curve_view.currentData())
        )
        self.toolbar = Toolbar()
        self.toolbar.add_group(self.cmb_curve_view)
        self.toolbar.add_group(self.chk_show_source, self.btn_show_all)
        self.toolbar.add_group(self.btn_measure, self.btn_process)
        self.toolbar.add_group(self.btn_curve_menu, self.btn_style)
        self.toolbar.add_end(self.btn_copy_figure, self.btn_save_graph)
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
        self._y_label = str(y_label)
        self.plot_widget.setLabel("left", self._shown_y_label())
        self.plot_widget.setTitle(html_text(self._profile_name))
        show_grid(self.plot_widget)
        self.plot_widget.setMenuEnabled(True)
        self.legend = self.plot_widget.addLegend(offset=(10, 10))
        self.curve = ProfileCurve(self._x, self._y, symbol=None, connect="finite")
        self.plot_widget.addItem(self.curve)
        self._profile_graph_apply_target_style("main")
        self.legend.hide()
        self._draw_imaginary()
        self.plot_widget.getViewBox().sigRangeChanged.connect(
            self._sync_measurement_edge_handles
        )
        self._make_graph_look()
        self._show_whole_curves()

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
        self.plot_widget.setTitle(html_text(self._profile_name))
        self._draw_imaginary()
        self._refresh_profile_legend()

    def _update_info(self) -> None:
        self.info_label.setText(
            f"{self._info_text}Points: {self._y.size}"
            + (" | complex" if self._complex is not None else "")
        )

    # ------------------------------------------------------- complex data
    def _take_values(self, y) -> np.ndarray:
        """Keep complex values aside; the real values the curve draws."""
        values = np.asarray(y)
        if np.iscomplexobj(values):
            self._complex = values.copy()
            return self._view_values()
        self._complex = None
        return np.asarray(values, dtype=np.float64).copy()

    def _view_values(self) -> np.ndarray:
        return np.asarray(self.shown_part().values(self._complex), dtype=np.float64)

    @property
    def is_complex(self) -> bool:
        return self._complex is not None

    def shown_part(self) -> complex_data.ShownPart | None:
        """None for real values; for complex values the part the tools take
        (the one shown; the real part when both show)."""
        if self._complex is None:
            return None
        return complex_data.curve_part(self.curve_view)

    def _own_angle_period(self) -> float | None:
        if self._complex is not None:
            return self.shown_part().angle_period()
        return self._angle_period() if callable(self._angle_period) else self._angle_period

    def _shown_y_label(self) -> str:
        """The title of the y axis. One part of complex values has its own:
        a phase of 0 to 3 rad was "Signal (A)"."""
        if self._complex is None or self.curve_view == "real_imaginary":
            return self._y_label
        part = self.shown_part()
        text = part.text()
        unit = "" if part.part == "phase" else label_parts(self._y_label)[1]
        return text[:1].upper() + text[1:] + (f" ({unit})" if unit else "")

    def set_curve_view(self, view: str) -> None:
        """Show complex values as ``view`` (complex_data.CURVE_VIEWS)."""
        if view not in complex_data.CURVE_VIEWS:
            raise ValueError(f"Unknown view {view!r}")
        self.curve_view = view
        index = self.cmb_curve_view.findData(view)
        if index != self.cmb_curve_view.currentIndex():
            self.cmb_curve_view.blockSignals(True)
            self.cmb_curve_view.setCurrentIndex(index)
            self.cmb_curve_view.blockSignals(False)
        if self._complex is None:
            return
        self._y = self._view_values()
        self.plot_widget.setLabel("left", self._shown_y_label())
        self.curve.setData(self._x, self._y)
        self._profile_graph_apply_target_style("main")
        self._draw_imaginary()
        self._update_window_title()
        self._show_whole_curves()

    def _draw_imaginary(self) -> None:
        """The imaginary part, dashed, in the Real + imaginary view."""
        shown = self._complex is not None and self.curve_view == "real_imaginary" and self.curve_shown("main")
        if not shown:
            if self.curve_imaginary is not None:
                self.curve_imaginary.hide()
            return
        imaginary = np.asarray(self._complex.imag, dtype=np.float64)
        if self.curve_imaginary is None:
            self.curve_imaginary = ProfileCurve(self._x, imaginary, symbol=None, connect="finite")
            self.plot_widget.addItem(self.curve_imaginary)
            self._style_imaginary()
        else:
            self.curve_imaginary.setData(self._x, imaginary)
        # Cursor A names the trace (it lists the window's curves by name).
        self.curve_imaginary.opts["name"] = f"{self._profile_name} (imaginary)"
        self.curve_imaginary.show()

    def _style_imaginary(self) -> None:
        """The imaginary part in the curve's style, dashed and unfilled."""
        curve = self.curve_imaginary
        if curve is None:
            return
        apply_profile_curve_style(curve, self._profile_graph_style_for_target("main"))
        pen = pg.mkPen(curve.opts["pen"])
        pen.setStyle(Qt.PenStyle.DashLine)
        curve.setPen(pen)
        curve.setSymbolPen(pen)
        curve.setFillLevel(None)
        curve.setBrush(None)

    def show_curves(self, targets: list[str], shown: bool, *, legend: bool = True) -> None:
        super().show_curves(targets, shown, legend=legend)
        self._draw_imaginary()

    def _profile_graph_apply_target_style(self, target_id: str) -> None:
        super()._profile_graph_apply_target_style(target_id)
        if str(target_id) == "main":
            self._style_imaginary()

    def own_x_unit(self) -> str:
        return self._x_unit

    def set_profile(
        self, x, y, *, x_label: str | None = None, x_unit: str | None = None, y_label: str | None = None
    ) -> None:
        before, self._x = self._x, np.asarray(x, dtype=np.float64).copy()
        if self._scale_kind is not None and (
            x_unit not in (None, self._x_unit) or not scale_still_holds(self._x, before)
        ):
            self.reset_scale()  # Measure's was set on the axis of before
        if x_label is not None:
            self.plot_widget.setLabel("bottom", str(x_label))
        if x_unit is not None:
            self._x_unit = str(x_unit)
            self._place_added_curves()
        if y_label is not None:
            self._y_label = str(y_label)
        self._y = self._take_values(y)
        self.plot_widget.setLabel("left", self._shown_y_label())
        self._update_info()
        self._update_window_title()
        self.cmb_curve_view.setVisible(self._complex is not None)
        self.curve.setData(self._x, self._y)
        self._draw_imaginary()
        self._profile_graph_apply_target_style("main")
        if x_label is not None:
            self._refresh_scale_hint()
        self._show_whole_curves()

    def autoscale(self) -> None:
        self.plot_widget.enableAutoRange(x=True, y=True)
        self._show_whole_curves()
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
    scale_state = LineProfileWindow.scale_state
    restore_scale_state = LineProfileWindow.restore_scale_state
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

    def measure_state(self) -> dict:
        """What Measure left on the graph, if anything: marks, the lines of
        Spacing, and the scale with its label and the x values it was set on."""
        kept = {
            "marks": [[list(first), list(second), axis] for first, second, axis in self._marked_measurements_raw],
            "spacing": list(self._average_positions_raw),
            "reciprocal": self.btn_reciprocal_mode.isChecked(),
            "scale": self.scale_state(),
            "scale_label": [list(point) for point in self._scale_annotation_raw or ()],
        }
        kept = {key: value for key, value in kept.items() if value}
        if "scale" in kept:
            kept["scale"] |= {"x": saved_axis(self._x), "x_unit": self._x_unit}
        return {"measure": kept} if kept else {}

    def restore_measure_state(self, state) -> bool:
        """Put back what :meth:`measure_state` kept. False: without its scale,
        which was set on x values that are no longer these."""
        kept = state if isinstance(state, dict) else {}
        scale = kept.get("scale")
        holds = scale is None or (
            scale["x"] is not None and scale["x_unit"] == self._x_unit and scale_still_holds(self._x, axis_values(scale["x"]))
        )
        self._marked_measurements_raw = [(tuple(first), tuple(second), axis) for first, second, axis in kept.get("marks", ())]
        self._average_positions_raw = list(kept.get("spacing", ()))
        self._scale_annotation_raw = None
        self.btn_reciprocal_mode.setChecked(bool(kept.get("reciprocal")))
        self.restore_scale_state(scale if holds else None)
        if scale is not None and holds and kept.get("scale_label"):
            self._scale_annotation_raw = tuple(tuple(point) for point in kept["scale_label"])
            self._redraw_scale_annotation()
        return holds

    def _update_window_title(self) -> None:
        title = f"Saved profile - {self._profile_name}"
        if self._complex is not None:
            title += f" ({complex_data.CURVE_VIEW_TEXT[self.curve_view].lower()})"
        self.setWindowTitle(title)

    def closeEvent(self, event) -> None:
        self.closed.emit(self.item_id)
        super().closeEvent(event)
