from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QEvent, QPointF, Qt, QRectF, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QKeySequence, QPen, QPolygonF, QShortcut
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFileDialog,
    QGraphicsPolygonItem,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from pyathina.export_dialogs import file_name, may_export_to, source_files_above
from pyathina.figure_clipboard import displayed_picture
from pyathina.figure_export import picture_file, write_whole
from pyathina.formatting import axis_unit, compact_number
from pyathina.measurement_marks import NO_DISTANCE, mark_units, mark_values
from pyathina.graph_look import GraphLook
from pyathina.live_profile import LiveProfileHideMixin, scale_basis
from pyathina.info_cursor import (
    ImageReadout,
    InfoCursor,
    insert_bar_after,
    label_parts,
)
from pyathina.models import pixel_places
from pyathina.plain_text import plain_label
from pyathina.plot_defaults import plot_defaults, show_grid
from pyathina.ui_features import say_in_window
from pyathina.viewer import (
    HISTOGRAM_LEVEL_DIGITS,
    HISTOGRAM_LEVEL_FIELD_WIDTH,
    LookImageAxis,
    VisibleHistogramImageItem,
    _coord_edges,
    build_histogram_row,
    configure_histogram_toggle,
    contrast_levels,
    style_histogram_gradient_ticks,
    style_line_roi_endpoint_handles,
    typed_levels,
    is_on_histogram,
)
from pyathina.profile_measurement import (
    TwoTargetDistanceMeasurement,
)
from pyathina.point_trace import (
    PointTrace,
    point_trace_button,
    point_trace_marks,
)
from pyathina.theme import apply_plot_theme
from pyathina.toolbar import Toolbar, ToolButton, captioned
from pyathina.qt_signals import signals_blocked


LOGGER = logging.getLogger(__name__)


def rows_are_values(z_axis) -> bool:
    """Whether the rows of a plane profile can stand at the layers' values: an
    axis that rises or falls (two layers in a row may share a value). One that
    turns back, as a field run up and down, can be no axis of an image: it
    reached from its first to its last value only, and a loop that closes had
    no height at all, as layers that all have one value."""
    steps = np.diff(np.asarray(z_axis, dtype=np.float64))
    return steps.size == 0 or bool(np.any(steps != 0.0) and (np.all(steps >= 0.0) or np.all(steps <= 0.0)))


class LineSliceWindow(LiveProfileHideMixin, QMainWindow):
    hidden = pyqtSignal()
    activated = pyqtSignal()
    distance_measurement_changed = pyqtSignal(object, object)
    profile_width_changed = pyqtSignal(int)
    save_requested = pyqtSignal()
    reverse_requested = pyqtSignal()
    line_roi_changed = pyqtSignal(str)
    line_roi_finished = pyqtSignal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Plane profile")
        self.resize(980, 620)
        self.item_id = "live-plane-profile"
        self.display_id = "live-plane-profile"
        self.current_index = 0
        self.viewer = self

        self._distance = np.array([], dtype=np.float64)
        self._z_values = np.array([], dtype=np.float64)
        self._slice_image = np.empty((0, 0), dtype=np.float64)
        self._stack_name = ""
        self._profile_width = plot_defaults().line_profile_width
        self._line_points = None
        self._x_label = "distance"
        self._y_label = "z"
        self._source_name = ""
        self._analysis_metadata = None
        self._measurement_scale = 1.0
        self._measurement_reciprocal = False
        self._measurement_two_pi = False
        self._line_draw_mode = False
        self._line_drag_active = False
        self._line_profile_defined = False
        self._line_start = QPointF()
        self._line_profile_width_px = 1
        self._line_endpoint_labels_visible = True
        self._syncing_histogram_fields = False

        central = QWidget(self)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.setSpacing(4)

        self.btn_auto_contrast = QPushButton("Auto")
        self.btn_auto_contrast.setToolTip(
            "Auto contrast from the visible plane profile area."
        )
        self.btn_hist_mean_sigma = QPushButton("µ±3σ")
        self.btn_hist_mean_sigma.setToolTip(
            "Set histogram levels to mean plus or minus three sigma."
        )
        self.btn_hist = ToolButton("Hist", "histogram", checkable=True)
        self.btn_copy_display = ToolButton(
            "Copy", "copy", tooltip="Copy the displayed plane profile with axes"
        )
        for button, width in (
            (self.btn_auto_contrast, 48),
            (self.btn_hist_mean_sigma, 52),
        ):
            button.setFixedWidth(width)
        self.btn_save_profile = ToolButton(
            "Save", "save", primary=True,
            tooltip="Save this plane profile to the Data Browser",
        )
        self.btn_save_profile.setEnabled(False)
        self.btn_auto_contrast.setEnabled(False)
        self.btn_hist_mean_sigma.setEnabled(False)
        self.btn_copy_display.setEnabled(False)
        self.chk_lock_levels = QCheckBox("Lock")
        self.chk_lock_levels.setToolTip(
            "Lock contrast and freeze the histogram levels."
        )
        self.chk_lock_levels.hide()
        self.spin_profile_width = QSpinBox()
        self.spin_profile_width.setRange(1, 200)
        self.spin_profile_width.setValue(self._profile_width)
        self.spin_profile_width.setSuffix(" px")
        self.spin_profile_width.setToolTip(
            "The strip's full width: this many lines, 1 px apart across the\n"
            "line, are averaged in every layer (1: the line alone),\n"
            "as Igor athina's plane profile Width (px)."
        )
        self.btn_reverse_line = ToolButton(
            "Reverse", "reverse",
            tooltip="Swap Start and End for the current plane profile",
        )
        self.edit_hist_low = QLineEdit()
        self.edit_hist_high = QLineEdit()
        for edit, placeholder in (
            (self.edit_hist_low, "low"),
            (self.edit_hist_high, "high"),
        ):
            edit.setPlaceholderText(placeholder)
            edit.setMinimumWidth(0)
            edit.setFixedWidth(HISTOGRAM_LEVEL_FIELD_WIDTH)
            edit.setAlignment(
                Qt.AlignmentFlag.AlignLeft
                | Qt.AlignmentFlag.AlignVCenter
            )
            edit.setToolTip("Set histogram display level")
            edit.hide()
        self.lbl_hist_low = QLabel("H<sub>low</sub>")
        self.lbl_hist_high = QLabel("H<sub>high</sub>")
        for label in (self.lbl_hist_low, self.lbl_hist_high):
            label.setToolTip("Histogram display level")
        self.lbl_hist_low.hide()
        self.lbl_hist_high.hide()
        width_field = captioned(self.spin_profile_width, "Width")
        self.lbl_profile_width = width_field.caption_label
        self.btn_point_trace = point_trace_button()
        self.btn_point_trace.setToolTip(
            "Point trace: the mouse over the slice shows its distance on the "
            "image as a dot on the line; with Measure on, the two cursors "
            "show as red and blue dots"
        )
        self.toolbar = Toolbar()
        self.toolbar.add_group(width_field, self.btn_reverse_line)
        self.toolbar.add_group(self.btn_point_trace)
        self.toolbar.add_group(self.btn_hist)
        self.toolbar.add_end(self.btn_copy_display, self.btn_save_profile)
        self.histogram_row = build_histogram_row(
            buttons=(self.btn_auto_contrast, self.btn_hist_mean_sigma),
            lock=self.chk_lock_levels,
            low=(self.lbl_hist_low, self.edit_hist_low),
            high=(self.lbl_hist_high, self.edit_hist_high),
        )

        self.info_label = plain_label("No z-slice computed")
        self.info_label.setWordWrap(True)

        self.graphics = pg.GraphicsLayoutWidget()
        apply_plot_theme(self.graphics)
        self.plot = self.graphics.addPlot(
            axisItems={side: LookImageAxis(side) for side in ("left", "bottom")}
        )
        self.plot.setLabel("left", self._y_label)
        self.plot.setLabel("bottom", self._x_label)
        self.plot.setMenuEnabled(True)
        show_grid(self.plot)
        self.image_item = VisibleHistogramImageItem()
        self.plot.addItem(self.image_item)
        self.graph_look = GraphLook(self, self.plot, "plane", self.autorange)
        self.graph_look.begin()
        self.current_index_line = pg.InfiniteLine(
            angle=0,
            movable=False,
            pen=pg.mkPen(
                "k",
                style=Qt.PenStyle.DashLine,
                width=1,
            ),
        )
        self.plot.addItem(self.current_index_line)
        self.current_index_line.hide()
        self._distance_measurement = TwoTargetDistanceMeasurement(
            self.plot,
            lambda first, second: self.distance_measurement_changed.emit(
                first, second
            ),
        )
        # Point trace: the distance under the mouse (and the Measure
        # cursors) as dots on the image along the line.
        self.point_trace = PointTrace(
            self.plot,
            self.graphics,
            self,
            samples=lambda: self._distance,
            line=lambda: self._line_points,
            cursors=self._point_trace_cursors,
            button=self.btn_point_trace,
        )
        self.distance_measurement_changed.connect(
            lambda *_points: self.point_trace.update()
        )
        self.line_profile_band = QGraphicsPolygonItem(self.plot.vb.childGroup)
        self.line_profile_band.setBrush(QBrush(QColor(255, 0, 0, 70)))
        self.line_profile_band.setPen(QPen(Qt.PenStyle.NoPen))
        self.line_profile_band.setZValue(15)
        self.line_profile_band.hide()
        self.line_roi = pg.LineSegmentROI(
            [[0.0, 0.0], [1.0, 1.0]],
            pen=pg.mkPen("y", width=2),
            hoverPen=pg.mkPen("c", width=2),
        )
        style_line_roi_endpoint_handles(self.line_roi)
        self.line_roi.setZValue(20)
        self.line_roi.hide()
        self.plot.addItem(self.line_roi)
        self.line_roi.sigRegionChanged.connect(self._on_line_roi_changed)
        if hasattr(self.line_roi, "sigRegionChangeFinished"):
            self.line_roi.sigRegionChangeFinished.connect(
                self._on_line_roi_change_finished
            )
        self.graphics.nextColumn()
        self.hist = pg.HistogramLUTItem()
        self._turn: tuple[float, float] | None = None  # of a map of directions
        self._image_rect: QRectF | None = None
        style_histogram_gradient_ticks(self.hist)
        self.hist.setImageItem(self.image_item)
        # The drawing tools: a scale bar and a color wheel, as on an image.
        drawing = self.graph_look.drawing
        drawing.set_color_source(self.hist)
        drawing.image_rect = lambda: self._image_rect
        drawing.wheel_degree_source = self._wheel_degree
        drawing.wheel_range_source = self._wheel_range
        drawing.active_changed.connect(self._drawing_active_changed)
        self.graphics.addItem(self.hist)
        configure_histogram_toggle(
            self.btn_hist,
            self.hist,
            visible=False,
        )
        self.hist.sigLevelsChanged.connect(
            self._update_histogram_level_fields
        )
        self.btn_hist.toggled.connect(self._set_histogram_field_visibility)
        self.edit_hist_low.editingFinished.connect(self._histogram_fields_left)
        self.edit_hist_high.editingFinished.connect(self._histogram_fields_left)
        self._histogram_shortcut = QShortcut(QKeySequence("R"), self)
        self._histogram_shortcut.setContext(
            Qt.ShortcutContext.WindowShortcut
        )
        self._histogram_shortcut.activated.connect(self.toggle_histogram)

        outer.addWidget(self.toolbar)
        outer.addWidget(self.histogram_row)
        outer.addWidget(self.info_label)
        outer.addWidget(self.graphics, stretch=1)
        self.setCentralWidget(central)

        self.btn_auto_contrast.clicked.connect(self.auto_contrast)
        self.btn_hist_mean_sigma.clicked.connect(
            self.histogram_mean_3sigma
        )
        self.btn_copy_display.clicked.connect(
            self.copy_displayed_image_to_clipboard
        )
        self.btn_save_profile.clicked.connect(self.save_requested)
        self.spin_profile_width.valueChanged.connect(
            self.profile_width_changed
        )
        self.btn_reverse_line.clicked.connect(self.reverse_requested)
        for widget in (
            self,
            central,
            self.graphics,
            self.graphics.viewport(),
            self.chk_lock_levels,
            self.spin_profile_width,
        ):
            widget.installEventFilter(self)

    def _wheel_degree(self) -> float:
        from pyathina.angle_histogram import one_degree

        result = (self._analysis_metadata or {}).get("result") or {}
        return one_degree(self.hist.getLevels(), (result.get("value_attrs") or {}).get("units", ""))

    def _wheel_range(self) -> tuple[float, float]:
        if self._turn is None:
            return -90.0, 90.0
        return tuple(round(end / self._wheel_degree(), 6) for end in self._turn)

    def _drawing_active_changed(self, active: bool) -> None:
        if active:
            self.start_drawing("select")  # not a line for a profile any more

    def set_histogram_shortcut(self, shortcut: str) -> None:
        sequence = QKeySequence(str(shortcut or ""))
        self._histogram_shortcut.setKey(sequence)
        self._histogram_shortcut.setEnabled(not sequence.isEmpty())

    def toggle_histogram(self) -> None:
        self.btn_hist.setChecked(not self.btn_hist.isChecked())

    @staticmethod
    def _shortcut_text_from_event(event) -> str:
        key = int(event.key())
        modifier_keys = {
            int(Qt.Key.Key_Shift),
            int(Qt.Key.Key_Control),
            int(Qt.Key.Key_Alt),
            int(Qt.Key.Key_Meta),
        }
        if key in modifier_keys:
            return ""
        modifiers = event.modifiers() & (
            Qt.KeyboardModifier.ShiftModifier
            | Qt.KeyboardModifier.ControlModifier
            | Qt.KeyboardModifier.AltModifier
            | Qt.KeyboardModifier.MetaModifier
        )
        modifier_value = (
            int(modifiers.value)
            if hasattr(modifiers, "value")
            else int(modifiers)
        )
        return QKeySequence(modifier_value | key).toString(
            QKeySequence.SequenceFormat.PortableText
        )

    def _handle_histogram_shortcut_event(self, event) -> bool:
        shortcut = self._histogram_shortcut.key().toString(
            QKeySequence.SequenceFormat.PortableText
        )
        if (
            shortcut
            and not event.isAutoRepeat()
            and self._shortcut_text_from_event(event) == shortcut
        ):
            self.toggle_histogram()
            event.accept()
            return True
        return False

    def eventFilter(self, watched, event) -> bool:
        if event.type() in {
            QEvent.Type.FocusIn,
            QEvent.Type.MouseButtonPress,
        }:
            self.activated.emit()
        if (
            watched is self.graphics.viewport()
            and self._line_draw_mode
            and self._slice_image.size > 0
        ):
            event_type = event.type()
            if (
                event_type == QEvent.Type.MouseButtonPress
                and event.button() == Qt.MouseButton.LeftButton
            ):
                scene_pos = self.graphics.mapToScene(
                    event.position().toPoint()
                )
                if is_on_histogram(self.hist, scene_pos):
                    return super().eventFilter(watched, event)
                start = self._scene_pos_to_profile_point(
                    scene_pos,
                    clip=False,
                )
                if start is None:
                    return False
                self._line_start = start
                self._line_drag_active = True
                self._set_line_roi_points(start, start)
                self.line_roi.show()
                self._emit_line_profile_changed()
                return True
            if event_type == QEvent.Type.MouseMove and self._line_drag_active:
                scene_pos = self.graphics.mapToScene(
                    event.position().toPoint()
                )
                end = self._scene_pos_to_profile_point(
                    scene_pos,
                    clip=False,
                )
                if end is not None:
                    self._set_line_roi_points(self._line_start, end)
                    self._emit_line_profile_changed()
                return True
            if (
                event_type == QEvent.Type.MouseButtonRelease
                and self._line_drag_active
                and event.button() == Qt.MouseButton.LeftButton
            ):
                scene_pos = self.graphics.mapToScene(
                    event.position().toPoint()
                )
                end = self._scene_pos_to_profile_point(
                    scene_pos,
                    clip=False,
                )
                if end is None:
                    end = self._line_start
                self._set_line_roi_points(self._line_start, end)
                self._line_drag_active = False
                self._line_draw_mode = False
                self._line_profile_defined = True
                self._emit_line_profile_finished()
                return True
        if (
            event.type() == QEvent.Type.KeyPress
            and self._handle_histogram_shortcut_event(event)
        ):
            return True
        return super().eventFilter(watched, event)

    def keyPressEvent(self, event) -> None:
        if self._handle_histogram_shortcut_event(event):
            return
        super().keyPressEvent(event)

    def clear_profile(self) -> None:
        self.stop_distance_measurement()
        self._distance = np.array([], dtype=np.float64)
        self._z_values = np.array([], dtype=np.float64)
        self._slice_image = np.empty((0, 0), dtype=np.float64)
        self._stack_name = ""
        self._profile_width = 1
        self._line_points = None
        self._x_label = "distance"
        self._y_label = "z"
        self._source_name = ""
        self._analysis_metadata = None
        self.clear_line_profile_roi()
        self.btn_save_profile.setEnabled(False)
        self.btn_auto_contrast.setEnabled(False)
        self.btn_hist_mean_sigma.setEnabled(False)
        self.btn_copy_display.setEnabled(False)
        self.image_item.set_histogram_image(None)
        self.image_item.setImage(np.empty((0, 0)), autoLevels=False)
        self.current_index_line.hide()
        self.info_label.setText("No z-slice computed")
        self.plot.setTitle("")
        self.plot.setLabel("left", self._y_label)
        self.plot.setLabel("bottom", self._x_label)
        self.edit_hist_low.clear()
        self.edit_hist_high.clear()
        self.point_trace.update()

    def set_line_width(self, width_px: int) -> None:
        self._line_profile_width_px = max(1, int(width_px))
        self._update_line_profile_band()

    def start_line_roi(self, width_px: int) -> None:
        self.set_line_width(width_px)
        self.start_line_profile_drawing()

    def start_line_profile_drawing(self) -> None:
        self.stop_distance_measurement()
        self.graph_look.drawing.set_active(False)  # one mouse mode at a time
        self._line_draw_mode = True
        self._line_drag_active = False
        self._line_profile_defined = False
        self.line_roi.hide()
        self.line_profile_band.hide()
        self._hide_line_endpoint_labels()

    def start_drawing(self, mode: str) -> None:
        mode_key = str(mode).strip().lower()
        if mode_key == "clear":
            self.clear_line_profile_roi()
            return
        if mode_key == "select":
            self._line_draw_mode = False
            self._line_drag_active = False
            return
        if mode_key != "line":
            raise ValueError(
                "Plane profile windows only support line drawing."
            )
        self.start_line_profile_drawing()

    def drawing_mode(self) -> str | None:
        return "line" if self._line_draw_mode else None

    def has_line_profile_roi(self) -> bool:
        return bool(self.line_roi.isVisible())

    def line_profile_is_defined(self) -> bool:
        return bool(self._line_profile_defined)

    def set_line_profile_defined(self, defined: bool = True) -> None:
        self._line_profile_defined = bool(defined)
        if self._line_profile_defined:
            self.line_roi.show()
            self._update_line_profile_band()
        else:
            self.line_profile_band.hide()
            self._hide_line_endpoint_labels()

    def show_line_profile_roi(self) -> None:
        if self._line_profile_defined:
            self.line_roi.show()
            self._update_line_profile_band()

    def hide_line_profile_roi(self) -> None:
        self._line_draw_mode = False
        self._line_drag_active = False
        self.line_roi.hide()
        self.line_profile_band.hide()
        self._hide_line_endpoint_labels()

    def clear_line_profile_roi(self) -> None:
        self._line_draw_mode = False
        self._line_drag_active = False
        self._line_profile_defined = False
        self.line_roi.hide()
        self.line_profile_band.hide()
        self._hide_line_endpoint_labels()

    def get_line_profile_points(
        self,
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        if not self.line_roi.isVisible():
            raise ValueError("Line ROI is not visible")
        self.plot.vb.updateMatrix()  # as the image windows' viewer
        handles = self.line_roi.getSceneHandlePositions()
        if len(handles) < 2:
            raise ValueError("Line ROI has insufficient handles")
        points = []
        for _handle, scene_pos in handles[:2]:
            view_pos = self.plot.vb.mapSceneToView(scene_pos)
            points.append((float(view_pos.x()), float(view_pos.y())))
        return points[0], points[1]

    def _hide_line_endpoint_labels(self) -> None:
        # Kept as a compatibility hook for callers that suppress the former
        # text labels. Endpoint identity is now encoded by handle color.
        return

    def set_line_endpoint_labels_visible(self, visible: bool) -> None:
        self._line_endpoint_labels_visible = bool(visible)
        if self._line_endpoint_labels_visible:
            self._update_line_endpoint_labels()
        else:
            self._hide_line_endpoint_labels()

    def _update_line_endpoint_labels(self) -> None:
        return

    @staticmethod
    def _coord_to_pixel_float(
        values: np.ndarray,
        value: float,
        *,
        extrapolate: bool = True,
    ) -> float:
        vals = np.asarray(values, dtype=np.float64)
        if vals.size <= 1:
            return 0.0
        descending = bool(vals[0] > vals[-1])
        work = vals[::-1] if descending else vals
        indexes = np.arange(work.size, dtype=np.float64)
        value = float(value)
        if not extrapolate:
            pixel = float(np.interp(value, work, indexes))
        elif value < work[0]:
            denom = work[1] - work[0]
            slope = 1.0 / denom if abs(denom) > 0.0 else 0.0
            pixel = (value - work[0]) * slope
        elif value > work[-1]:
            denom = work[-1] - work[-2]
            slope = 1.0 / denom if abs(denom) > 0.0 else 0.0
            pixel = (work.size - 1) + (value - work[-1]) * slope
        else:
            pixel = float(np.interp(value, work, indexes))
        if descending:
            pixel = (vals.size - 1) - pixel
        return float(pixel)

    @staticmethod
    def _pixel_to_coord_float(values: np.ndarray, pixel_value: float) -> float:
        vals = np.asarray(values, dtype=np.float64)
        if vals.size == 0:
            return 0.0
        if vals.size == 1:
            return float(vals[0])
        coord_edges = _coord_edges(vals)
        pixel_edges = np.arange(vals.size + 1, dtype=np.float64) - 0.5
        pixel_value = float(pixel_value)
        if pixel_value < pixel_edges[0]:
            slope = (coord_edges[1] - coord_edges[0]) / (
                pixel_edges[1] - pixel_edges[0]
            )
            return float(coord_edges[0] + (pixel_value - pixel_edges[0]) * slope)
        if pixel_value > pixel_edges[-1]:
            slope = (coord_edges[-1] - coord_edges[-2]) / (
                pixel_edges[-1] - pixel_edges[-2]
            )
            return float(
                coord_edges[-1] + (pixel_value - pixel_edges[-1]) * slope
            )
        return float(np.interp(pixel_value, pixel_edges, coord_edges))

    def _update_line_profile_band(self) -> None:
        if not self.line_roi.isVisible():
            self.line_profile_band.hide()
            self._hide_line_endpoint_labels()
            return
        self._update_line_endpoint_labels()
        if self._distance.size == 0 or self._z_values.size == 0:
            self.line_profile_band.hide()
            return
        try:
            (x1, y1), (x2, y2) = self.get_line_profile_points()
        except Exception:
            self.line_profile_band.hide()
            self._hide_line_endpoint_labels()
            return
        start_px = np.array(
            [
                self._coord_to_pixel_float(self._distance, x1),
                self._coord_to_pixel_float(self._z_values, y1),
            ],
            dtype=np.float64,
        )
        end_px = np.array(
            [
                self._coord_to_pixel_float(self._distance, x2),
                self._coord_to_pixel_float(self._z_values, y2),
            ],
            dtype=np.float64,
        )
        width_px = max(1, int(self._line_profile_width_px))
        delta = end_px - start_px
        length = float(np.hypot(delta[0], delta[1]))
        half_width = 0.5 * float(width_px)
        if length <= 1e-12:
            cx, cy = start_px
            corners = np.array(
                [
                    [cx - half_width, cy - half_width],
                    [cx + half_width, cy - half_width],
                    [cx + half_width, cy + half_width],
                    [cx - half_width, cy + half_width],
                ],
                dtype=np.float64,
            )
        else:
            perp = np.array([-delta[1], delta[0]], dtype=np.float64) / length
            offset = perp * half_width
            corners = np.array(
                [
                    start_px + offset,
                    end_px + offset,
                    end_px - offset,
                    start_px - offset,
                ],
                dtype=np.float64,
            )
        polygon = QPolygonF(
            [
                QPointF(
                    self._pixel_to_coord_float(self._distance, px),
                    self._pixel_to_coord_float(self._z_values, py),
                )
                for px, py in corners
            ]
        )
        self.line_profile_band.setPolygon(polygon)
        self.line_profile_band.show()

    def _set_line_roi_points(self, start: QPointF, end: QPointF) -> None:
        x1, y1 = float(start.x()), float(start.y())
        x2, y2 = float(end.x()), float(end.y())
        state = self.line_roi.saveState()
        state["pos"] = (0.0, 0.0)
        state["size"] = (1.0, 1.0)
        state["angle"] = 0.0
        state["points"] = [(x1, y1), (x2, y2)]
        self.line_roi.setState(state)
        self.line_roi.setZValue(20)
        self._update_line_profile_band()

    def _scene_pos_to_profile_point(self, scene_pos, *, clip: bool) -> QPointF | None:
        if (
            self._slice_image.size == 0
            or self._distance.size == 0
            or self._z_values.size == 0
        ):
            return None
        view_pos = self.plot.vb.mapSceneToView(scene_pos)
        x = float(view_pos.x())
        y = float(view_pos.y())
        if clip:
            x = min(max(x, float(np.min(self._distance))), float(np.max(self._distance)))
            y = min(max(y, float(np.min(self._z_values))), float(np.max(self._z_values)))
        return QPointF(x, y)

    def _emit_line_profile_changed(self) -> None:
        if not self.line_roi.isVisible():
            return
        self._update_line_profile_band()
        self.line_roi_changed.emit(self.item_id)

    def _emit_line_profile_finished(self) -> None:
        if not self.line_roi.isVisible():
            return
        self._line_drag_active = False
        self._line_draw_mode = False
        self._line_profile_defined = True
        self._update_line_profile_band()
        self.line_roi_finished.emit(self.item_id)

    def _on_line_roi_changed(self) -> None:
        if self.line_roi.isVisible() and not self._line_drag_active:
            self._emit_line_profile_changed()

    def _on_line_roi_change_finished(self) -> None:
        if self.line_roi.isVisible() and not self._line_drag_active:
            self._emit_line_profile_finished()

    def start_distance_measurement(self) -> None:
        self.graph_look.drawing.set_active(False)
        self._distance_measurement.set_enabled(True)

    def stop_distance_measurement(self) -> None:
        self._distance_measurement.set_enabled(False)
        self.point_trace.update()

    def distance_measurement_active(self) -> bool:
        return self._distance_measurement.targets[0].isVisible()

    def set_measurement_reciprocal(self, reciprocal: bool, *, two_pi: bool) -> None:
        self._measurement_reciprocal = bool(reciprocal)
        self._measurement_two_pi = bool(two_pi)
        self.refresh_distance_measurement()

    def _point_trace_cursors(self) -> list[float]:
        """The distances of the Measure cursors shown (Point trace)."""
        if not self.distance_measurement_active():
            return []
        return [x for x, _y in self._distance_measurement.points()]

    def set_point_trace(self, source, dots) -> None:
        """Show the dots of a line profile drawn on this slice (see
        pyathina.point_trace); [] removes ``source``'s dots."""
        point_trace_marks(self, self.plot).set_dots(source, dots)

    def distance_measurement_values(self) -> dict:
        first, second = self._distance_measurement.points()
        return {
            "first": first,
            "second": second,
            **mark_values(
                [first, second], self._measurement_scale, self._measurement_two_pi, self.measurement_units()
            ),
        }

    def measurement_units(self) -> str:
        """The units of distances on the plane (mark_units)."""
        return mark_units(axis_unit(self._x_label), axis_unit(self._y_label))

    def set_measurement_scale(self, known_distance: float) -> None:
        values = self.distance_measurement_values()
        raw_distance = values["raw_distance"]
        if raw_distance <= 0.0:
            raise ValueError("The two cursors must be at different positions.")
        if np.isnan(raw_distance):
            raise ValueError(NO_DISTANCE)
        value = float(known_distance)
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError("Scale distance must be a positive number.")
        self._measurement_scale = value / raw_distance
        self.refresh_distance_measurement()

    def reset_measurement_scale(self) -> None:
        if self._measurement_scale != 1.0:
            self._measurement_scale = 1.0
            if self.distance_measurement_active():
                self.refresh_distance_measurement()  # the report still had it

    def refresh_distance_measurement(self) -> None:
        points = self._distance_measurement.points()
        self.distance_measurement_changed.emit(points[0], points[1])

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if (
            event.type() == QEvent.Type.ActivationChange
            and self.isActiveWindow()
        ):
            self.activated.emit()

    def set_slice(self, distance_axis, z_axis, slice_image, stack_name, line_points, profile_width, x_label="distance", y_label="z", width_text=None, source_name=None, analysis_metadata=None, turn=None) -> None:
        """``turn``: the first and last value of a map of directions (levels of
        one whole turn, in colors that go round); None for other data."""
        other_kind = (turn is None) != (self._turn is None)
        if other_kind:
            self.hist.gradient.loadPreset("grey" if turn is None else "cyclic")
            self.hist.gradient.showTicks(False)
        self._turn = turn
        if scale_basis(analysis_metadata, x_label, y_label) != scale_basis(
            self._analysis_metadata, self._x_label, self._y_label
        ):
            self.reset_measurement_scale()  # Set scale… was for another stack
        self._distance = np.asarray(distance_axis, dtype=np.float64)
        self._z_values = np.asarray(z_axis, dtype=np.float64)
        self._slice_image = np.asarray(slice_image, dtype=np.float64)
        self._stack_name = str(stack_name)
        self._profile_width = int(profile_width)
        self._line_points = line_points
        self._x_label = str(x_label)
        self._y_label = str(y_label)
        self._source_name = str(source_name or stack_name)
        self._analysis_metadata = analysis_metadata
        has_image = self._slice_image.size > 0
        self.btn_save_profile.setEnabled(has_image)
        self.btn_auto_contrast.setEnabled(has_image)
        self.btn_hist_mean_sigma.setEnabled(has_image)
        self.btn_copy_display.setEnabled(has_image)
        with signals_blocked(self.spin_profile_width):
            self.spin_profile_width.setValue(self._profile_width)
        self.plot.setLabel("bottom", self._x_label)
        self.plot.setLabel("left", self._y_label)
        self.graph_look.drawing.x_units = label_parts(self._x_label)[1]

        auto_levels = (
            not self.chk_lock_levels.isChecked()
            or self.image_item.image is None
            or other_kind  # locked levels were of another quantity
        )
        self.image_item.set_histogram_image(None)
        self.image_item.setImage(self._slice_image, autoLevels=auto_levels)
        if turn is not None and auto_levels:
            self.hist.setLevels(*turn)

        if self._slice_image.size > 0 and self._distance.size > 0 and self._z_values.size > 0:
            x_edges = _coord_edges(self._distance)
            y_edges = _coord_edges(self._z_values)
            rect = QRectF(float(x_edges[0]), float(y_edges[0]), float(x_edges[-1] - x_edges[0]), float(y_edges[-1] - y_edges[0]))
            self.image_item.setRect(rect)
            self.image_item.set_axes(self._distance, self._z_values)
            self._image_rect = QRectF(rect)
            self.current_index_line.show()
        else:
            self._image_rect = None
            self.current_index_line.hide()

        (x1, y1), (x2, y2) = line_points
        width_info = str(width_text) if width_text else f"{self._profile_width} px"
        unit = axis_unit(x_label)
        rows, columns = self._slice_image.shape
        self.info_label.setText(
            f"{self._stack_name} · ({x1:.4g}, {y1:.4g}) → "
            f"({x2:.4g}, {y2:.4g}){unit} · width {width_info} · "
            f"{rows} × {columns}"
        )
        self.info_label.setToolTip(
            f"Stack: {self._stack_name}\n"
            f"Line: ({compact_number(x1)}, {compact_number(y1)}) → "
            f"({compact_number(x2)}, {compact_number(y2)})\n"
            f"Profile width: {width_info}\nSlice shape: {self._slice_image.shape}"
        )
        self.plot.setTitle("Plane profile along line ROI")
        self.autorange()
        self.update_histogram_from_visible_image()
        self.point_trace.update()

    def make_info_cursor(self) -> InfoCursor:
        """Cursor A on the plane profile (⌘I): reads a value of the slice
        (see pyathina.info_cursor)."""
        central = self.centralWidget()
        cursor = InfoCursor(
            self.plot,
            image_source=self._info_cursor_readout,
            keys_widget=self,
            bar_parent=central,
        )
        insert_bar_after(central.layout(), self.graphics, cursor.bar)
        self.image_item.sigImageChanged.connect(cursor.schedule_refresh)
        return cursor

    def _info_cursor_readout(self) -> ImageReadout | None:
        image = np.asarray(self._slice_image)
        if image.ndim != 2 or image.size == 0:
            return None
        x_name, x_unit = label_parts(self._x_label)
        y_name, y_unit = label_parts(self._y_label)
        return ImageReadout(
            image=image,
            x=np.asarray(self._distance, dtype=np.float64),
            y=np.asarray(self._z_values, dtype=np.float64),
            x_label=x_name or "distance",
            x_units=x_unit,
            y_label=y_name or "z",
            y_units=y_unit,
            rect=getattr(self, "_image_rect", None),
        )

    def set_current_layer(self, index: int) -> None:
        """Mark the row of layer ``index`` where it is drawn: also in a plane
        profile kept by athina 1.51 or older, whose rows stood at values that
        turn back."""
        if 0 <= index < self._z_values.size:
            self.set_current_value(self._z_values[index], index)

    def set_current_value(self, value: float, index: int | None = None) -> None:
        """The line at the layer shown, on its row: that of layer ``index``
        where several have the one ``value``."""
        if self._slice_image.size == 0:
            self.current_index_line.hide()
            return
        if index is not None and index < self._z_values.size and self._z_values[index] == value:
            value = pixel_places(self._z_values)[index]
        self.current_index_line.setPos(float(value))
        self.current_index_line.show()

    def autorange(self) -> None:
        """Fit the slice image exactly (other plot items, such as hidden
        measurement cursors at 0, must not stretch the axes)."""
        rect = getattr(self, "_image_rect", None)
        if rect is not None and rect.width() and rect.height():
            # Normalized: energies (z) that fall give a rect of negative height.
            self.plot.enableAutoRange(x=False, y=False)
            self.plot.vb.setRange(rect=rect.normalized(), padding=0.0)
        else:
            self.plot.enableAutoRange(x=True, y=True)
            self.plot.autoRange()
            self.plot.enableAutoRange(x=False, y=False)
        self.graph_look.put_ranges()
        self.update_histogram_from_visible_image()

    def _visible_slice_image(self) -> np.ndarray:
        image = np.asarray(self._slice_image, dtype=np.float64)
        if image.size == 0:
            return image
        try:
            x_range, y_range = self.plot.vb.viewRange()
        except Exception:
            return image
        x0, x1 = sorted(float(value) for value in x_range)
        y0, y1 = sorted(float(value) for value in y_range)
        x_mask = (
            (self._distance >= x0)
            & (self._distance <= x1)
            if self._distance.size
            else np.array([], dtype=bool)
        )
        y_mask = (
            (self._z_values >= y0)
            & (self._z_values <= y1)
            if self._z_values.size
            else np.array([], dtype=bool)
        )
        if not np.any(x_mask):
            x_mask = np.ones(self._distance.size, dtype=bool)
        if not np.any(y_mask):
            y_mask = np.ones(self._z_values.size, dtype=bool)
        if image.shape == (self._z_values.size, self._distance.size):
            return image[np.ix_(y_mask, x_mask)]
        if image.shape == (self._distance.size, self._z_values.size):
            return image[np.ix_(x_mask, y_mask)]
        return image

    def update_histogram_from_visible_image(self) -> np.ndarray:
        image = self._visible_slice_image()
        self.image_item.set_histogram_image(image if image.size else None)
        self.hist.imageChanged(autoLevel=False)
        self._update_histogram_level_fields()
        return image

    def _set_levels_from_image(self, image: np.ndarray, mode: str) -> None:
        finite = np.asarray(image, dtype=np.float64)
        finite = finite[np.isfinite(finite)]
        if finite.size == 0:
            return
        low, high = self._turn or contrast_levels(finite, mean_sigma=str(mode) == "mean_sigma")
        self.hist.setLevels(low, high)
        self._update_histogram_level_fields()

    def _set_histogram_field_visibility(self, visible: bool) -> None:
        visible = bool(visible)
        self.histogram_row.setVisible(visible)
        self.lbl_hist_low.setVisible(visible)
        self.lbl_hist_high.setVisible(visible)
        self.edit_hist_low.setVisible(visible)
        self.edit_hist_high.setVisible(visible)
        self.chk_lock_levels.setVisible(visible)
        if not visible:
            self.edit_hist_low.clearFocus()
            self.edit_hist_high.clearFocus()

    def _update_histogram_level_fields(self, *_args) -> None:
        levels = self.hist.getLevels()
        if levels is None or self._syncing_histogram_fields:
            return
        low, high = (float(value) for value in levels)
        self._syncing_histogram_fields = True
        try:
            self.edit_hist_low.setText(
                compact_number(low, HISTOGRAM_LEVEL_DIGITS)
            )
            self.edit_hist_high.setText(
                compact_number(high, HISTOGRAM_LEVEL_DIGITS)
            )
            self.edit_hist_low.setCursorPosition(0)
            self.edit_hist_high.setCursorPosition(0)
        finally:
            self._syncing_histogram_fields = False

    def _histogram_fields_left(self) -> None:
        # Also when only left: levels that were not typed keep the digits
        # the fields do not show.
        if self.edit_hist_low.isModified() or self.edit_hist_high.isModified():
            self._apply_histogram_level_fields()

    def _apply_histogram_level_fields(self) -> None:
        if self._syncing_histogram_fields:
            return
        levels = typed_levels(
            self.edit_hist_low, self.edit_hist_high, self.hist.getLevels()
        )
        if levels is None:
            return
        low, high = levels
        self._syncing_histogram_fields = True
        try:
            self.hist.setLevels(low, high)
        finally:
            self._syncing_histogram_fields = False
        self._update_histogram_level_fields()

    def auto_contrast(self) -> None:
        self._set_levels_from_image(
            self.update_histogram_from_visible_image(),
            "auto",
        )

    def histogram_mean_3sigma(self) -> None:
        self._set_levels_from_image(
            self.update_histogram_from_visible_image(),
            "mean_sigma",
        )

    def _render_displayed_image(self, width: int | None = None):
        image = displayed_picture(self.graphics, self.graphics.width() if width is None else width)
        image.setText("Software", "athina")
        image.setText("Dataset", self.usual_title)
        image.setText("Source", self._source_name)
        image.setText("ProfileWidth", str(self._profile_width))
        return image

    @staticmethod
    def _image_save_format(path: Path, selected_filter: str) -> tuple[Path, str]:
        suffix = path.suffix.lower()
        if suffix not in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
            # No ending, or a dot in the name (Co_778.9eV): the type chosen.
            if "JPEG" in selected_filter:
                suffix = ".jpg"
            elif "TIFF" in selected_filter:
                suffix = ".tif"
            else:
                suffix = ".png"
            path = path.with_name(path.name + suffix)
        if suffix in {".jpg", ".jpeg"}:
            return path, "JPEG"
        if suffix in {".tif", ".tiff"}:
            return path, "TIFF"
        return path, "PNG"

    def save_displayed_image(self) -> bool:
        if self._slice_image.size == 0:
            return False
        safe_name = file_name(self._source_name or self._stack_name, "plane_profile")
        path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Save plane profile image",
            str(Path.home() / f"{safe_name}_pprof.png"),
            "PNG Images (*.png);;TIFF Images (*.tif *.tiff);;JPEG Images (*.jpg *.jpeg)",
        )
        if not path:
            return False
        destination, format_name = self._image_save_format(
            Path(path),
            selected_filter,
        )
        # Never onto a file the data came from (the raw stack was replaced
        # by a picture of the plane).
        if not may_export_to(self, destination, source_files_above(self), asked=Path(path)):
            return False
        try:
            image = self._render_displayed_image(
                max(1600, int(self.graphics.width() * 2))
            )
            write_whole(destination, picture_file(image, format_name))
        except Exception as exc:
            LOGGER.exception("Plane profile image export failed")
            QMessageBox.critical(self, "Image export error", str(exc) or type(exc).__name__)
            return False
        say_in_window(self, f"Saved plane profile image to {destination}")
        return True

    def copy_displayed_image_to_clipboard(self) -> bool:
        if self._slice_image.size == 0:
            return False
        try:
            image = self._render_displayed_image(
                max(1600, int(self.graphics.width() * 2))
            )
            QApplication.clipboard().setImage(image)
        except Exception as exc:
            LOGGER.exception("Plane profile clipboard copy failed")
            QMessageBox.critical(self, "Clipboard error", str(exc))
            return False
        say_in_window(
            self,
            f"Copied plane profile image at {image.width()} x {image.height()} px."
        )
        return True

    def set_annotation_color(self, color: str) -> None:
        self.current_index_line.setPen(
            pg.mkPen(
                str(color),
                style=Qt.PenStyle.DashLine,
                width=2,
            )
        )
