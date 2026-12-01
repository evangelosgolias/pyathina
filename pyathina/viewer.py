from __future__ import annotations

from typing import Tuple

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QEvent, QObject, QPointF, QRectF, Qt
from PyQt6.QtGui import QAction, QBrush, QColor, QFont, QPainter, QPen, QPicture, QPolygonF
from PyQt6.QtWidgets import (
    QApplication,
    QGraphicsPolygonItem,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QWidget,
)

from pyathina.color_wheel import ColorWheelItem
from pyathina.plot_marquee import install_marquee
from pyathina.icons import set_icon
from pyathina.theme import apply_plot_theme, button_style, set_button_role
from pyathina.toolbar import ToolButton
from pyathina.ui_features import FlowLayout
from pyathina.formatting import compact_number

HISTOGRAM_LEVEL_DIGITS = 6
HISTOGRAM_LEVEL_FIELD_WIDTH = 90  # room for e.g. -0.0279693
LINE_START_COLOR = "#1976d2"
LINE_END_COLOR = "#d32f2f"


def style_line_roi_endpoint_handles(line_roi: pg.LineSegmentROI) -> None:
    """Color line ROI handles by sampling direction: start blue, end red."""
    for handle_info, color in zip(
        line_roi.handles[:2],
        (LINE_START_COLOR, LINE_END_COLOR),
    ):
        handle = handle_info["item"]
        handle.pen = pg.mkPen(color, width=3)
        handle.hoverPen = pg.mkPen(color, width=4)
        handle.currentPen = handle.pen
        handle.update()


def style_histogram_gradient_ticks(histogram: pg.HistogramLUTItem) -> None:
    """Keep white gradient handles visible against the white application theme."""
    outline = pg.mkPen("#202020", width=1.5)
    histogram.gradient.tickPen = outline

    def apply_outline(*_args) -> None:
        for tick in histogram.gradient.ticks:
            tick.pen = pg.mkPen(outline)
            tick.currentPen = tick.pen
            tick.update()

    histogram._pyathina_tick_outline = apply_outline
    apply_outline()
    histogram.gradient.sigTicksChanged.connect(apply_outline)


HISTOGRAM_TOGGLE_METRICS = {"radius": 5, "padding": "3px 9px"}
HISTOGRAM_TOGGLE_STYLE = button_style("toggle", **HISTOGRAM_TOGGLE_METRICS)


def configure_histogram_toggle(
    button,
    *histograms: pg.HistogramLUTItem,
    visible: bool = False,
) -> None:
    """Bind a Hist toggle button to one or more histogram widgets."""
    button.setCheckable(True)
    button.setChecked(bool(visible))
    if not isinstance(button, ToolButton):  # toolbar buttons keep their look
        button.setText("Hist")
        set_button_role(button, "toggle", **HISTOGRAM_TOGGLE_METRICS)
    button.setToolTip(
        "Show or hide the image histogram, colour map, and low/high "
        "level fields when available."
    )

    def update(shown: bool) -> None:
        for histogram in histograms:
            histogram.setVisible(bool(shown))

    button.toggled.connect(update)
    update(bool(visible))



def configure_aspect_toggle(button, *, tight: bool) -> None:
    """The toggle buttons for 1:1 ("1:1" in a square) and Tight ("t" in a
    filled square)."""
    button.setCheckable(True)
    # Little padding: the larger icon keeps the height of the Hist button.
    set_button_role(button, "toggle", radius=5, padding="2px 0px")
    set_icon(button, "square-tight" if tight else "square-1to1", size=18)
    button.setFixedWidth(34)
    button.setAccessibleName("Tight" if tight else "1:1")
    button.setToolTip(
        "Tight: Resize the window so the calibrated image fills it without "
        "large white margins."
        if tight
        else "1:1: lock the calibrated X and Y axes to equal screen spacing."
    )


def build_histogram_row(
    *, buttons=(), lock=None, low: tuple, high: tuple
) -> QWidget:
    """The row of histogram controls shown under the toolbar while Hist is
    on: contrast buttons, Lock and the level fields. It wraps when narrow."""
    row = QWidget()
    layout = FlowLayout(row, spacing=4)
    for button in buttons:
        layout.addWidget(button)
    if lock is not None:
        layout.addSpacing(6)
        layout.addWidget(lock)
    for label, edit in (low, high):
        pair = QWidget()
        pair_layout = QHBoxLayout(pair)
        # A gap before each label keeps it apart from Lock and the field
        # to its left.
        pair_layout.setContentsMargins(14, 0, 0, 0)
        pair_layout.setSpacing(6)
        pair_layout.addWidget(label)
        pair_layout.addWidget(edit)
        layout.addWidget(pair)
    row.setVisible(False)
    return row


ANGLE_CURSOR_COLOR = "#ffab00"

class HistogramLevelControls(QObject):
    """Linked low/high text fields for one or more HistogramLUTItems."""

    def __init__(
        self,
        *histograms: pg.HistogramLUTItem,
        parent=None,
        on_apply=None,
        lock_widget=None,
        width: int = HISTOGRAM_LEVEL_FIELD_WIDTH,
    ) -> None:
        super().__init__(parent)
        self.histograms = tuple(histograms)
        self._on_apply = on_apply
        self.lock_widget = lock_widget
        self._syncing = False
        self.lbl_low = QLabel("H<sub>low</sub>")
        self.lbl_high = QLabel("H<sub>high</sub>")
        self.edit_low = QLineEdit()
        self.edit_high = QLineEdit()
        if self.lock_widget is not None:
            self.lock_widget.hide()
        for label in (self.lbl_low, self.lbl_high):
            label.setToolTip("Histogram display level")
            label.hide()
        for edit, tooltip in (
            (self.edit_low, "Set the histogram low display level"),
            (self.edit_high, "Set the histogram high display level"),
        ):
            edit.setMinimumWidth(0)
            edit.setFixedWidth(int(width))
            edit.setAlignment(
                Qt.AlignmentFlag.AlignLeft
                | Qt.AlignmentFlag.AlignVCenter
            )
            edit.setToolTip(tooltip)
            edit.hide()
            edit.editingFinished.connect(self.apply_fields)
        for histogram in self.histograms:
            histogram.sigLevelsChanged.connect(
                lambda *_args, hist=histogram: self.update_fields(hist)
            )

    def widgets(self) -> tuple:
        widgets = [self.lbl_low, self.edit_low, self.lbl_high, self.edit_high]
        if self.lock_widget is not None:
            widgets.insert(0, self.lock_widget)
        return tuple(widgets)

    def set_visible(self, visible: bool) -> None:
        shown = bool(visible)
        for widget in self.widgets():
            widget.setVisible(shown)
        if shown:
            self.update_fields()
        else:
            self.edit_low.clearFocus()
            self.edit_high.clearFocus()

    def _source_histogram(self, histogram=None):
        if histogram is not None:
            return histogram
        for candidate in self.histograms:
            if candidate.isVisible():
                return candidate
        return self.histograms[0] if self.histograms else None

    def update_fields(self, histogram=None) -> None:
        if self._syncing:
            return
        source = self._source_histogram(histogram)
        if source is None:
            return
        levels = source.getLevels()
        if levels is None:
            return
        low, high = (float(value) for value in levels)
        self._syncing = True
        try:
            self.edit_low.setText(
                compact_number(low, HISTOGRAM_LEVEL_DIGITS)
            )
            self.edit_high.setText(
                compact_number(high, HISTOGRAM_LEVEL_DIGITS)
            )
            self.edit_low.setCursorPosition(0)
            self.edit_high.setCursorPosition(0)
        finally:
            self._syncing = False

    def apply_fields(self) -> None:
        if self._syncing:
            return
        try:
            low = float(self.edit_low.text().strip())
            high = float(self.edit_high.text().strip())
        except ValueError:
            self.update_fields()
            return
        if not (np.isfinite(low) and np.isfinite(high)) or high <= low:
            self.update_fields()
            return
        self._syncing = True
        try:
            for histogram in self.histograms:
                histogram.setLevels(low, high)
            if callable(self._on_apply):
                self._on_apply(low, high)
        finally:
            self._syncing = False
        self.update_fields()


def _coord_edges(values: np.ndarray) -> np.ndarray:
    vals = np.asarray(values, dtype=np.float64)
    if vals.size == 1:
        return np.array([vals[0] - 0.5, vals[0] + 0.5], dtype=np.float64)
    mids = 0.5 * (vals[:-1] + vals[1:])
    first = vals[0] - (mids[0] - vals[0])
    last = vals[-1] + (vals[-1] - mids[-1])
    return np.concatenate([[first], mids, [last]]).astype(np.float64)


class LayerWheelFilter(QObject):
    """Map unmodified wheel events to stack layers and reserve Shift for zoom."""

    def __init__(self, step_callback, *, enabled=True, parent=None) -> None:
        super().__init__(parent)
        self.step_callback = step_callback
        self.enabled = enabled

    def eventFilter(self, watched, event) -> bool:
        if event.type() != QEvent.Type.Wheel:
            return False
        if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            return False
        enabled = self.enabled() if callable(self.enabled) else self.enabled
        if enabled:
            delta = event.angleDelta().y()
            if delta == 0:
                delta = event.pixelDelta().y()
            if delta:
                self.step_callback(1 if delta > 0 else -1)
        event.accept()
        return True


def install_layer_wheel_control(widget, step_callback, *, enabled=True):
    """Install the shared wheel-layer policy on a graphics viewport."""
    target = widget.viewport() if hasattr(widget, "viewport") else widget
    wheel_filter = LayerWheelFilter(
        step_callback,
        enabled=enabled,
        parent=target,
    )
    target.installEventFilter(wheel_filter)
    return wheel_filter


class VisibleHistogramImageItem(pg.ImageItem):
    """Display one image while allowing its histogram to use a visible crop."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._histogram_image: np.ndarray | None = None

    def set_histogram_image(self, image: np.ndarray | None) -> None:
        self._histogram_image = (
            None if image is None else np.asarray(image)
        )

    def getHistogram(self, *args, **kwargs):
        if self._histogram_image is None:
            return super().getHistogram(*args, **kwargs)
        displayed_image = self.image
        self.image = self._histogram_image
        try:
            return super().getHistogram(*args, **kwargs)
        finally:
            self.image = displayed_image


class LinkedCrosshairLine(pg.InfiniteLine):
    """An infinite line whose drag moves the full crosshair intersection."""

    def __init__(
        self,
        *args,
        crosshair_position,
        crosshair_moved,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._crosshair_position = crosshair_position
        self._crosshair_moved = crosshair_moved
        self._crosshair_drag_offset = QPointF(0.0, 0.0)

    def mouseDragEvent(self, event) -> None:
        if (
            not self.movable
            or event.button() != Qt.MouseButton.LeftButton
        ):
            return super().mouseDragEvent(event)
        if event.isStart():
            self.moving = True
            mouse = self.mapToParent(event.buttonDownPos())
            x, y = self._crosshair_position()
            self._crosshair_drag_offset = QPointF(
                float(x) - float(mouse.x()),
                float(y) - float(mouse.y()),
            )
            self.startPosition = self.pos()
        event.accept()
        if not self.moving:
            return
        mouse = self.mapToParent(event.pos())
        point = mouse + self._crosshair_drag_offset
        self._crosshair_moved(float(point.x()), float(point.y()))
        self.sigDragged.emit(self)
        if event.isFinish():
            self.moving = False
            self.sigPositionChangeFinished.emit(self)


class EditableMeasurementText(pg.TextItem):
    def __init__(self, annotation_id: str, owner, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.annotation_id = str(annotation_id)
        self.owner = owner

    def mouseClickEvent(self, event) -> None:
        if self.owner.measurement_annotation_editing():
            self.owner.select_measurement_annotation(self.annotation_id)
            event.accept()
            return
        event.ignore()

    def mouseDoubleClickEvent(self, event) -> None:
        if self.owner.measurement_annotation_editing():
            self.owner.edit_measurement_annotation(self.annotation_id)
            event.accept()
            return
        event.ignore()


# Where a profile tag may hang from its point, in order of preference: the
# fraction of its width and height that lies left of and above the point.
_TAG_ANCHORS = (
    (0.0, 1.0), (1.0, 1.0), (0.0, 0.0), (1.0, 0.0),  # beside the point
    (0.0, 2.0), (1.0, 2.0), (0.0, -1.0), (1.0, -1.0),  # one line further
    (0.0, 3.0), (1.0, 3.0), (0.0, -2.0), (1.0, -2.0),
)


def _area(rect: QRectF) -> float:
    return max(0.0, rect.width()) * max(0.0, rect.height())


class _TopAxisItem(pg.AxisItem):
    """The x axis above an image, with less room between label and numbers."""

    LABEL_TIGHTENING = 6

    def _updateHeight(self):
        super()._updateHeight()
        height = self.maximumHeight() - self.LABEL_TIGHTENING
        if self.fixedHeight is None and self.label.isVisible() and height > 0:
            self.setMaximumHeight(height)
            self.setMinimumHeight(height)


class _ImagePlotItem(pg.PlotItem):
    """The plot of an image view. Its autoscale ("A") button sits in the empty
    corner between the two axes and does what ⌘A does."""

    autoscale = None  # set by the view

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.autoBtn is not None:
            self.autoBtn.setPos(0.0, 0.0)

    def autoBtnClicked(self, *_args):
        # pyqtgraph's own autoscale adds margins and keeps re-fitting.
        if self.autoscale is None:
            super().autoBtnClicked()
        else:
            self.autoscale()


def put_x_axis_on_top(plot) -> None:
    """Images have their origin at the top left, so the x axis goes above."""
    plot.showAxis("top")
    plot.hideAxis("bottom")


class PEEMImageView(pg.GraphicsLayoutWidget):
    """Central image viewer with histogram, ROI, crosshair, and line-profile overlays."""

    def __init__(self, signals, parent=None):
        super().__init__(parent)
        self.signals = signals
        apply_plot_theme(self)

        self.plot = _ImagePlotItem(axisItems={"top": _TopAxisItem("top")})
        self.addItem(self.plot)
        self.plot.setAspectLocked(False)
        self.plot.invertY(True)
        put_x_axis_on_top(self.plot)
        self.plot.setLabel("left", "y")
        self.plot.setLabel("top", "x")
        # Slim margins: the image gets the space, with some room below it
        # for the last y label.
        self.ci.layout.setContentsMargins(2, 2, 8, 4)
        self.plot.layout.setContentsMargins(1, 1, 1, 12)

        self.image_item = VisibleHistogramImageItem()
        self.plot.addItem(self.image_item)

        self.hist = pg.HistogramLUTItem()
        style_histogram_gradient_ticks(self.hist)
        self.hist.setImageItem(self.image_item)
        self.addItem(self.hist)
        self.hist.hide()

        self.roi = pg.ROI([0.5, 0.5], [1.0, 1.0], movable=True, resizable=True, rotatable=False)
        self.roi.addScaleHandle([1, 1], [0, 0])
        self.roi.addScaleHandle([0, 0], [1, 1])
        self.plot.addItem(self.roi)
        self.roi.hide()
        self.roi.sigRegionChanged.connect(self._emit_roi_changed)

        crosshair_pen = pg.mkPen("#d32f2f", width=1.5)
        self._syncing_crosshair = False
        self.vline = LinkedCrosshairLine(
            angle=90,
            movable=True,
            pen=crosshair_pen,
            crosshair_position=self.get_crosshair_position,
            crosshair_moved=self.set_crosshair_position,
        )
        self.hline = LinkedCrosshairLine(
            angle=0,
            movable=True,
            pen=crosshair_pen,
            crosshair_position=self.get_crosshair_position,
            crosshair_moved=self.set_crosshair_position,
        )
        self.crosshair_target = pg.TargetItem(
            pos=(0.0, 0.0),
            size=9,
            symbol="crosshair",
            pen=crosshair_pen,
            hoverPen=pg.mkPen("#d32f2f", width=2),
            movable=True,
        )
        self.vline.setZValue(20)
        self.hline.setZValue(20)
        self.crosshair_target.setZValue(22)
        self.plot.addItem(self.vline)
        self.plot.addItem(self.hline)
        self.plot.addItem(self.crosshair_target)
        self.vline.hide()
        self.hline.hide()
        self.crosshair_target.hide()
        self.vline.sigPositionChanged.connect(
            self._crosshair_line_changed
        )
        self.hline.sigPositionChanged.connect(
            self._crosshair_line_changed
        )
        self.crosshair_target.sigPositionChanged.connect(
            self._crosshair_target_changed
        )
        self.anchor_marker = pg.ScatterPlotItem(
            size=8,
            brush=pg.mkBrush("#d32f2f"),
            pen=pg.mkPen("#ffffff", width=1),
        )
        self.anchor_marker.setZValue(30)
        self.plot.addItem(self.anchor_marker)
        self.anchor_marker.hide()
        self.global_reference_marker = pg.ScatterPlotItem(
            size=9,
            brush=pg.mkBrush("#1565c0"),
            pen=pg.mkPen("#ffffff", width=1),
        )
        self.global_reference_marker.setZValue(31)
        self.plot.addItem(self.global_reference_marker)
        self.global_reference_marker.hide()
        self.linked_view_marker = pg.ScatterPlotItem(
            size=16,
            symbol="o",
            brush=pg.mkBrush(0, 0, 0, 0),
            pen=pg.mkPen("#d32f2f", width=2),
        )
        self.linked_view_marker.setZValue(40)
        self.plot.addItem(self.linked_view_marker)
        self.linked_view_marker.hide()
        self.xps_trace_marker = pg.TargetItem(
            pos=(0.0, 0.0),
            size=12,
            symbol="o",
            pen=pg.mkPen("#d32f2f", width=2.5),
            hoverPen=pg.mkPen("#ffffff", width=3),
            movable=True,
        )
        self.xps_trace_marker.setZValue(64)
        self.plot.addItem(self.xps_trace_marker)
        self.xps_trace_marker.hide()
        self._xps_trace_syncing = False
        self._xps_trace_changed_callback = None
        self.xps_trace_marker.sigPositionChanged.connect(
            self._xps_trace_marker_changed
        )
        reference_pen = pg.mkPen(
            "#d32f2f",
            width=1.5,
            style=Qt.PenStyle.DashLine,
        )
        self.linear_reference_vline = pg.InfiniteLine(
            angle=90,
            movable=False,
            pen=reference_pen,
        )
        self.linear_reference_hline = pg.InfiniteLine(
            angle=0,
            movable=False,
            pen=reference_pen,
        )
        self.linear_reference_vline.setZValue(25)
        self.linear_reference_hline.setZValue(25)
        self.plot.addItem(self.linear_reference_vline)
        self.plot.addItem(self.linear_reference_hline)
        self.linear_reference_vline.hide()
        self.linear_reference_hline.hide()

        self.line_profile_width_px = 1

        self.line_profile_band = QGraphicsPolygonItem(self.plot.vb.childGroup)
        self.line_profile_band.setBrush(QBrush(QColor(255, 0, 0, 80)))
        # Keep the band outline disabled. A non-cosmetic pen is interpreted in
        # scene/image coordinates, which becomes visually huge once the axes are
        # expressed in physical units (for example 0→5 instead of pixel indices).
        # The yellow line ROI already marks the center line, so a fill-only band
        # is the clearest overlay here.
        self.line_profile_band.setPen(QPen(Qt.PenStyle.NoPen))
        self.line_profile_band.setZValue(15)
        self.line_profile_band.hide()
        self._line_endpoint_labels_visible = True

        self.line_roi = pg.LineSegmentROI([[0.6, 0.6], [1.8, 1.4]], pen=pg.mkPen("y", width=2), hoverPen=pg.mkPen("c", width=2))
        style_line_roi_endpoint_handles(self.line_roi)
        self.plot.addItem(self.line_roi)
        self.line_roi.hide()
        self.line_roi.sigRegionChanged.connect(self._on_line_roi_changed)
        if hasattr(self.line_roi, "sigRegionChangeFinished"):
            self.line_roi.sigRegionChangeFinished.connect(self._on_line_roi_change_finished)
        self._xps_marker_items: list[pg.GraphicsObject] = []
        self._xps_marker_targets: list[pg.TargetItem] = []
        self._xps_guide_items: list[pg.GraphicsObject] = []

        selection_pen = pg.mkPen("#00acc1", width=2)
        selection_hover_pen = pg.mkPen("#ffffff", width=3)
        self.ellipse_roi = pg.EllipseROI(
            [0.6, 0.6],
            [1.2, 0.8],
            pen=selection_pen,
            hoverPen=selection_hover_pen,
            movable=True,
            rotatable=False,
            resizable=True,
        )
        self.ellipse_roi.addScaleHandle([1, 1], [0, 0])
        self.ellipse_roi.addScaleHandle([0, 0], [1, 1])
        self.ellipse_roi.setZValue(20)
        self.plot.addItem(self.ellipse_roi)
        self.ellipse_roi.hide()
        self.ellipse_roi.sigRegionChanged.connect(
            self._on_area_selection_changed
        )
        self.point_selection = pg.TargetItem(
            pos=(0.0, 0.0),
            size=13,
            symbol="crosshair",
            pen=selection_pen,
            hoverPen=selection_hover_pen,
            movable=True,
        )
        self.point_selection.setZValue(24)
        self.plot.addItem(self.point_selection)
        self.point_selection.hide()
        self.point_selection.sigPositionChanged.connect(
            self._on_area_selection_changed
        )
        self.polygon_roi = None
        self.polygon_preview = pg.PlotDataItem(
            pen=selection_pen,
            symbol="o",
            symbolSize=7,
            symbolBrush=pg.mkBrush("#00acc1"),
        )
        self.polygon_preview.setZValue(20)
        self.plot.addItem(self.polygon_preview)
        self.polygon_preview.hide()

        self.proxy = pg.SignalProxy(self.plot.scene().sigMouseMoved, rateLimit=60, slot=self._mouse_moved)
        self.plot.scene().sigMouseClicked.connect(self._mouse_clicked)
        self.viewport().installEventFilter(self)
        self.installEventFilter(self)

        self.current_image: np.ndarray | None = None
        self.x_coords = np.array([], dtype=np.float64)
        self.y_coords = np.array([], dtype=np.float64)
        self._line_draw_mode = False
        self._line_drag_active = False
        self._line_profile_defined = False
        self._line_start = QPointF(0.0, 0.0)
        self._draw_mode: str | None = None
        self._draw_drag_active = False
        self._draw_start = QPointF(0.0, 0.0)
        self._polygon_points: list[QPointF] = []
        self._selection_type: str | None = None
        self._shift_mouse_active = False
        self._analysis_annotations: dict[str, list] = {}
        self._analysis_tags: dict[str, list] = {}  # their text items
        self._measurement_changed_callback = None
        self._measurement_mode = "distance"
        self._measurement_targets_syncing = False
        self._measurement_raw_positions: list[tuple[float, float]] = []
        self._measurement_last_positions: list[tuple[float, float]] = []
        self.measurement_targets = []
        for index, (color, size, width) in enumerate((
            ("#d32f2f", 13, 2.5),
            ("#1976d2", 13, 2.5),
            # The angle corner stands out: larger, thicker and amber.
            (ANGLE_CURSOR_COLOR, 26, 3.5),
        )):
            target = pg.TargetItem(
                pos=(0.0, 0.0),
                size=size,
                symbol="crosshair",
                pen=pg.mkPen(color, width=width),
                hoverPen=pg.mkPen("#ffffff", width=width + 0.5),
                brush=(
                    pg.mkBrush(255, 171, 0, 70) if index == 2 else None
                ),
                movable=True,
            )
            target.setZValue(55)
            target.hide()
            target.sigPositionChanged.connect(
                lambda _target=None, i=index: (
                    self._measurement_target_changed(i)
                )
            )
            self.plot.addItem(target)
            self.measurement_targets.append(target)
        self.measurement_line = pg.PlotCurveItem(
            pen=pg.mkPen("#6a1b9a", width=2.5)
        )
        self.measurement_angle_lines = pg.PlotCurveItem(
            pen=pg.mkPen(ANGLE_CURSOR_COLOR, width=2.5)
        )
        self.measurement_line.setZValue(52)
        self.measurement_angle_lines.setZValue(52)
        self.measurement_line.hide()
        self.measurement_angle_lines.hide()
        self.plot.addItem(self.measurement_line)
        self.plot.addItem(self.measurement_angle_lines)
        self._measurement_annotations: dict[str, list] = {}
        self._measurement_annotation_records: dict[str, dict] = {}
        self._measurement_annotation_editing = False
        self._selected_measurement_annotation: str | None = None
        self._measurement_annotations_changed_callback = None
        self._scale_bar_value: float | None = None
        self._scale_bar_units = ""
        self._layer_wheel_callback = None
        self._layer_wheel_enabled = False
        self.scale_bar_outline = pg.PlotCurveItem(
            pen=pg.mkPen("#000000", width=9)
        )
        self.scale_bar_foreground = pg.PlotCurveItem(
            pen=pg.mkPen("#ffffff", width=5)
        )
        self.scale_bar_label = pg.TextItem(
            color="#ffffff",
            anchor=(0.5, 1.0),
            fill=pg.mkBrush(0, 0, 0, 190),
            border=pg.mkPen("#000000", width=1),
        )
        for item in (
            self.scale_bar_outline,
            self.scale_bar_foreground,
            self.scale_bar_label,
        ):
            item.setZValue(70)
            item.hide()
            self.plot.addItem(item, ignoreBounds=True)
        self.plot.vb.sigRangeChanged.connect(self._update_scale_bar)
        self.plot.vb.sigRangeChanged.connect(self._place_analysis_tags)
        # Key for maps of angles: drawn in screen pixels over the image.
        self.color_wheel = ColorWheelItem(
            self.plot.vb,
            self.hist,
            image_rect=lambda: (
                self._image_rect() if self.current_image is not None else None
            ),
        )
        self.plot.vb.sigResized.connect(self._place_analysis_tags)
        self.plot.vb.sigRangeChanged.connect(
            self._sync_measurement_edge_handles
        )
        # Igor-style: drag a marquee and click inside it for its menu;
        # double-click or ⌘A fits the image, ⌘Z goes back, Option-drag pans.
        self.marquee = install_marquee(
            self, self.plot.vb, autoscale=self.fit_image_tight
        )
        self.plot.autoscale = self.marquee.autoscale  # the "A" button
        # Region operations: in the marquee menu they first turn the marquee
        # into the rectangle ROI; clicking inside the ROI (or another drawn
        # area) shows them too, with Remove ROI.
        # (text, callback, enabled)
        self._roi_menu_actions: list[tuple] = []
        self._roi_drag_active = False
        self._roi_drag_moved = False
        self._roi_drag_start = QPointF(0.0, 0.0)
        self._roi_drag_scene_pos = QPointF(0.0, 0.0)
        self._roi_drag_press_viewport = QPointF(0.0, 0.0)
        # Optional callable returning a rectangle (data coordinates) whose
        # pixels Auto / µ±3σ should use instead of the ROI or visible area.
        self.contrast_rect_provider = None
        for selection in (self.roi, self.ellipse_roi):
            self._make_selection_clickable(selection)

    def set_layer_wheel_callback(self, callback, *, enabled=True) -> None:
        """Set the callback used by ordinary wheel events over the image."""
        self._layer_wheel_callback = callback
        self._layer_wheel_enabled = enabled

    def set_scale_bar(self, value: float, units: str = "") -> None:
        """Show a bottom-right scale bar with a length in X-axis units."""
        length = float(value)
        if not np.isfinite(length) or length <= 0.0:
            raise ValueError("Scale-bar length must be a positive number.")
        self._scale_bar_value = length
        self._scale_bar_units = str(units).strip()
        self.scale_bar_outline.show()
        self.scale_bar_foreground.show()
        self.scale_bar_label.show()
        self._update_scale_bar()

    def hide_scale_bar(self) -> None:
        """Hide the scale bar while retaining its last configured value."""
        self.scale_bar_outline.hide()
        self.scale_bar_foreground.hide()
        self.scale_bar_label.hide()

    def set_color_wheel(self, first: float, last: float) -> None:
        """Show the color wheel for values ``first``…``last`` (one turn
        of the colormap; see pyathina.color_wheel)."""
        self.color_wheel.set_range(first, last)
        self.color_wheel.show()
        self.color_wheel.place()

    def hide_color_wheel(self) -> None:
        self.color_wheel.hide()

    def color_wheel_state(self) -> dict:
        """Return the serializable state of the color wheel."""
        return {
            "first": self.color_wheel.first,
            "last": self.color_wheel.last,
            "visible": bool(self.color_wheel.isVisible()),
            "position": "top-right",
        }

    def scale_bar_state(self) -> dict:
        """Return the serializable state of the image scale bar."""
        return {
            "value": self._scale_bar_value,
            "units": self._scale_bar_units,
            "visible": bool(self.scale_bar_foreground.isVisible()),
            "position": "bottom-right",
            "style": {
                "foreground": "#ffffff",
                "outline": "#000000",
            },
        }

    def _update_scale_bar(self, *_args) -> None:
        """Keep the calibrated bar anchored inside the visible image view."""
        if (
            self._scale_bar_value is None
            or not self.scale_bar_foreground.isVisible()
        ):
            return
        x_range, y_range = self.plot.vb.viewRange()
        x_low, x_high = sorted(float(value) for value in x_range)
        y_low, y_high = sorted(float(value) for value in y_range)
        visible_width = x_high - x_low
        visible_height = y_high - y_low
        if visible_width <= 0.0 or visible_height <= 0.0:
            return
        right = x_high - 0.05 * visible_width
        left = right - self._scale_bar_value
        bottom = y_high - 0.07 * visible_height
        for item in (
            self.scale_bar_outline,
            self.scale_bar_foreground,
        ):
            item.setData([left, right], [bottom, bottom])
        suffix = f" {self._scale_bar_units}" if self._scale_bar_units else ""
        self.scale_bar_label.setText(f"{self._scale_bar_value:.7g}{suffix}")
        self.scale_bar_label.setPos(
            0.5 * (left + right),
            bottom - 0.025 * visible_height,
        )

    def set_measurement_changed_callback(self, callback) -> None:
        self._measurement_changed_callback = callback

    def show_measurement(self, mode: str) -> None:
        self._measurement_mode = (
            "angle" if str(mode).casefold() == "angle" else "distance"
        )
        if self.current_image is None:
            return
        x0, x1 = float(self.x_coords[0]), float(self.x_coords[-1])
        y0, y1 = float(self.y_coords[0]), float(self.y_coords[-1])
        if not self.measurement_targets[0].isVisible():
            self._measurement_raw_positions = [
                (x0 + 0.3 * (x1 - x0), y0 + 0.5 * (y1 - y0)),
                (x0 + 0.7 * (x1 - x0), y0 + 0.5 * (y1 - y0)),
                (x0 + 0.5 * (x1 - x0), y0 + 0.7 * (y1 - y0)),
            ]
        elif len(self._measurement_raw_positions) != 3:
            self._measurement_raw_positions = self.measurement_points()
        self.measurement_targets[0].show()
        self.measurement_targets[1].show()
        self.measurement_targets[2].setVisible(
            self._measurement_mode == "angle"
        )
        self._measurement_last_positions = self.measurement_points()
        self._update_measurement_visuals()

    def measurement_points(self) -> list[tuple[float, float]]:
        if len(self._measurement_raw_positions) == 3:
            return [tuple(point) for point in self._measurement_raw_positions]
        return [
            (float(target.pos().x()), float(target.pos().y()))
            for target in self.measurement_targets
        ]

    def hide_measurement(self) -> None:
        for target in self.measurement_targets:
            target.hide()
        self.measurement_line.hide()
        self.measurement_angle_lines.hide()

    def _clamped_measurement_point(
        self,
        x: float,
        y: float,
    ) -> tuple[float, float]:
        x_range, y_range = self.plot.vb.viewRange()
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
        if not self.measurement_targets or len(self._measurement_raw_positions) != 3:
            return
        self._measurement_targets_syncing = True
        try:
            for target, (x, y) in zip(
                self.measurement_targets,
                self._measurement_raw_positions,
            ):
                target.setPos(*self._clamped_measurement_point(x, y))
        finally:
            self._measurement_targets_syncing = False

    def _update_measurement_visuals(self, *, notify: bool = True) -> None:
        if not self.measurement_targets[0].isVisible():
            return
        points = self.measurement_points()
        self._sync_measurement_edge_handles()
        first, second, corner = points
        self.measurement_line.setData(
            [first[0], second[0]],
            [first[1], second[1]],
        )
        self.measurement_line.show()
        if self._measurement_mode == "angle":
            self.measurement_angle_lines.setData(
                [first[0], corner[0], second[0]],
                [first[1], corner[1], second[1]],
            )
            self.measurement_angle_lines.show()
        else:
            self.measurement_angle_lines.hide()
        if notify and self._measurement_changed_callback is not None:
            self._measurement_changed_callback()

    def _measurement_target_changed(
        self,
        moved_index: int | None = None,
    ) -> None:
        if not self.measurement_targets[0].isVisible():
            return
        if self._measurement_targets_syncing:
            return
        points = self.measurement_points()
        if moved_index is not None and 0 <= moved_index < 3:
            moved_pos = self.measurement_targets[moved_index].pos()
            if len(self._measurement_raw_positions) != 3:
                self._measurement_raw_positions = points
            self._measurement_raw_positions[moved_index] = (
                float(moved_pos.x()),
                float(moved_pos.y()),
            )
            points = self.measurement_points()
        if (
            moved_index in (0, 1)
            and len(self._measurement_last_positions) == 3
            and QApplication.keyboardModifiers()
            & Qt.KeyboardModifier.ShiftModifier
        ):
            old_x, old_y = self._measurement_last_positions[moved_index]
            new_x, new_y = points[moved_index]
            other_index = 1 - moved_index
            other_x, other_y = self._measurement_last_positions[other_index]
            self._measurement_raw_positions[other_index] = (
                other_x + new_x - old_x,
                other_y + new_y - old_y,
            )
            points = self.measurement_points()
        self._measurement_last_positions = points
        self._update_measurement_visuals()

    def add_measurement_annotation(self, record: dict) -> None:
        annotation_id = str(record.get("id", ""))
        if not annotation_id:
            return
        self.remove_measurement_annotation(annotation_id)
        points = record.get("points", [])
        if not isinstance(points, list) or len(points) < 2:
            return
        points = [
            (float(point[0]), float(point[1]))
            for point in points
        ]
        color = str(record.get("color", "#00838f"))
        mode = str(record.get("type", "distance"))
        label = str(record.get("label", ""))
        pen = pg.mkPen(color, width=3)
        if mode == "angle" and len(points) >= 3:
            first, second, corner = points[:3]
            x_values = [first[0], corner[0], second[0]]
            y_values = [first[1], corner[1], second[1]]
            label_position = corner
        else:
            first, second = points[:2]
            x_values = [first[0], second[0]]
            y_values = [first[1], second[1]]
            label_position = (
                0.5 * (first[0] + second[0]),
                0.5 * (first[1] + second[1]),
            )
        line = pg.PlotCurveItem(x_values, y_values, pen=pen)
        markers = pg.ScatterPlotItem(
            x_values,
            y_values,
            size=8,
            brush=pg.mkBrush(color),
            pen=pg.mkPen("#ffffff", width=1),
        )
        text = EditableMeasurementText(
            annotation_id,
            self,
            text=label,
            color=color,
            # Bottom-centre above the line, with a small gap.
            anchor=(0.5, 1.1 if mode == "angle" else 1.45),
            fill=pg.mkBrush(255, 255, 255, 150),
        )
        font = QFont(QApplication.font())
        font.setPointSizeF(max(7.0, font.pointSizeF() - 2.0))
        text.setFont(font)
        if mode != "angle":
            # Follow the line as drawn on screen (inverted Y, unequal
            # scales), keeping the text upright, so the line sits just
            # below the value.
            text.setAngle(0)
            text.rotateAxis = QPointF(*self._readable_direction(first, second))
            text.updateTransform(force=True)
        text.setPos(*label_position)
        line.setClickable(True, width=10)
        line.sigClicked.connect(
            lambda *_args, target_id=annotation_id: (
                self.select_measurement_annotation(target_id)
            )
        )
        items = [line, markers, text]
        for item in items:
            item.setZValue(50)
            self.plot.addItem(item)
        self._measurement_annotations[annotation_id] = items
        self._measurement_annotation_records[annotation_id] = dict(record)

    def _readable_direction(self, first, second) -> tuple[float, float]:
        """Line direction in data units that reads left to right on screen."""
        dx = float(second[0]) - float(first[0])
        dy = float(second[1]) - float(first[1])
        view = self.plot.vb
        screen_dx = -dx if view.xInverted() else dx
        # Scene y grows downwards; data y grows upwards unless inverted.
        screen_dy = dy if view.yInverted() else -dy
        if screen_dx < 0 or (screen_dx == 0 and screen_dy > 0):
            dx, dy = -dx, -dy
        if dx == 0 and dy == 0:
            dx = 1.0
        return dx, dy

    def measurement_annotation_records(self) -> list[dict]:
        return [
            dict(record)
            for record in self._measurement_annotation_records.values()
        ]

    def undo_last_measurement_annotation(self) -> dict | None:
        """Remove the most recently saved marking; return its record."""
        if not self._measurement_annotation_records:
            return None
        records = list(self._measurement_annotation_records.values())
        latest = max(
            range(len(records)),
            key=lambda index: (str(records[index].get("created_utc", "")), index),
        )
        record = records[latest]
        self.remove_measurement_annotation(str(record.get("id", "")))
        if self._selected_measurement_annotation == record.get("id"):
            self._selected_measurement_annotation = None
        self._notify_measurement_annotations_changed()
        return dict(record)

    def set_measurement_annotations_changed_callback(self, callback) -> None:
        self._measurement_annotations_changed_callback = callback

    def measurement_annotation_editing(self) -> bool:
        return bool(self._measurement_annotation_editing)

    def set_measurement_annotation_editing(self, enabled: bool) -> None:
        self._measurement_annotation_editing = bool(enabled)
        if not enabled:
            self._selected_measurement_annotation = None

    def select_measurement_annotation(self, annotation_id: str) -> None:
        if self._measurement_annotation_editing:
            self._selected_measurement_annotation = str(annotation_id)

    def edit_measurement_annotation(self, annotation_id: str) -> None:
        if not self._measurement_annotation_editing:
            return
        record = self._measurement_annotation_records.get(str(annotation_id))
        if record is None:
            return
        value_label = str(
            record.get("value_label", record.get("label", ""))
        )
        current_prefix, separator, value_text = value_label.partition("=")
        if not separator:
            current_prefix = (
                "R" if str(record.get("space")) == "reciprocal" else "D"
            )
            value_text = value_label
        prefix, accepted = QInputDialog.getText(
            self,
            "Edit marking",
            "Distance label:",
            text=current_prefix.strip(),
        )
        if not accepted:
            return
        prefix = str(prefix).strip()
        if not prefix:
            return
        updated_value_label = f"{prefix} = {value_text.strip()}"
        record["value_label"] = updated_value_label
        record["label"] = updated_value_label
        record["name"] = prefix
        record["note"] = ""
        updated = dict(record)
        self.add_measurement_annotation(updated)
        self._selected_measurement_annotation = str(annotation_id)
        self._notify_measurement_annotations_changed()

    def delete_selected_measurement_annotation(self) -> bool:
        annotation_id = self._selected_measurement_annotation
        if not self._measurement_annotation_editing or annotation_id is None:
            return False
        self.remove_measurement_annotation(annotation_id)
        self._selected_measurement_annotation = None
        self._notify_measurement_annotations_changed()
        return True

    def clear_measurement_annotations(self) -> None:
        for annotation_id in list(self._measurement_annotations):
            self.remove_measurement_annotation(annotation_id)
        self._selected_measurement_annotation = None
        self._notify_measurement_annotations_changed()

    def _notify_measurement_annotations_changed(self) -> None:
        if self._measurement_annotations_changed_callback is not None:
            self._measurement_annotations_changed_callback(
                [
                    dict(record)
                    for record in self._measurement_annotation_records.values()
                ]
            )

    def remove_measurement_annotation(self, annotation_id: str) -> None:
        self._measurement_annotation_records.pop(str(annotation_id), None)
        for item in self._measurement_annotations.pop(
            str(annotation_id),
            [],
        ):
            self.plot.removeItem(item)

    def set_measurement_annotation_layer(self, layer: int) -> None:
        current = int(layer)
        for annotation_id, items in self._measurement_annotations.items():
            record = self._measurement_annotation_records.get(
                annotation_id,
                {},
            )
            record_layer = record.get("layer")
            visible = (
                record_layer is None or int(record_layer) == current
            )
            for item in items:
                item.setVisible(visible)

    def set_analysis_annotation(
        self,
        annotation_id: str,
        geometry: dict,
        *,
        color: str,
        label: str,
        visible: bool = True,
    ) -> None:
        self.remove_analysis_annotation(annotation_id)
        pen = pg.mkPen(str(color), width=3)
        items = []
        geometry_type = str(geometry.get("type", ""))
        tags = []
        if geometry_type == "rectangular_roi":
            x, y, width, height = (
                float(value) for value in geometry["physical"]
            )
            points = [
                (x, y),
                (x + width, y),
                (x + width, y + height),
                (x, y + height),
                (x, y),
            ]
            outline = pg.PlotCurveItem(
                [point[0] for point in points],
                [point[1] for point in points],
                pen=pen,
            )
            label_position = (x, y)
            items.append(outline)
        elif geometry_type in {"circle", "ellipse"}:
            x, y, width, height = (
                float(value) for value in geometry["bounds"]
            )
            angles = np.linspace(0.0, 2.0 * np.pi, 129)
            center_x = x + 0.5 * width
            center_y = y + 0.5 * height
            outline = pg.PlotCurveItem(
                center_x + 0.5 * width * np.cos(angles),
                center_y + 0.5 * height * np.sin(angles),
                pen=pen,
            )
            label_position = (x, y)
            items.append(outline)
        elif geometry_type == "polygon":
            points = [
                (float(point[0]), float(point[1]))
                for point in geometry.get("points", [])
            ]
            if len(points) < 3:
                return
            closed_points = [*points, points[0]]
            outline = pg.PlotCurveItem(
                [point[0] for point in closed_points],
                [point[1] for point in closed_points],
                pen=pen,
            )
            label_position = points[0]
            items.append(outline)
        elif geometry_type == "point":
            point = tuple(float(value) for value in geometry["point"])
            marker = pg.ScatterPlotItem(
                [point[0]],
                [point[1]],
                symbol="x",
                size=16,
                pen=pen,
                brush=pg.mkBrush(color),
            )
            label_position = point
            items.append(marker)
        elif geometry_type == "line_roi":
            start = tuple(
                float(value) for value in geometry["start_physical"]
            )
            end = tuple(
                float(value) for value in geometry["end_physical"]
            )
            xps_scale = geometry.get("xps_scale")
            has_xps_scale = isinstance(xps_scale, dict)
            line = pg.PlotCurveItem(
                [start[0], end[0]],
                [start[1], end[1]],
                pen=pen,
            )
            start_endpoint = pg.ScatterPlotItem(
                [start[0]],
                [start[1]],
                symbol="s",
                size=9,
                brush=pg.mkBrush(LINE_START_COLOR),
                pen=pg.mkPen("#ffffff", width=1),
            )
            end_endpoint = pg.ScatterPlotItem(
                [end[0]],
                [end[1]],
                symbol="s",
                size=9,
                brush=pg.mkBrush(LINE_END_COLOR),
                pen=pg.mkPen("#ffffff", width=1),
            )
            width_px = max(1, int(geometry.get("width_px", 1)))
            start_px = np.array(
                [
                    self._coord_to_pixel_float(
                        self.x_coords,
                        start[0],
                        extrapolate=True,
                    ),
                    self._coord_to_pixel_float(
                        self.y_coords,
                        start[1],
                        extrapolate=True,
                    ),
                ],
                dtype=np.float64,
            )
            end_px = np.array(
                [
                    self._coord_to_pixel_float(
                        self.x_coords,
                        end[0],
                        extrapolate=True,
                    ),
                    self._coord_to_pixel_float(
                        self.y_coords,
                        end[1],
                        extrapolate=True,
                    ),
                ],
                dtype=np.float64,
            )
            delta_px = end_px - start_px
            length_px = float(np.hypot(*delta_px))
            if length_px > 1e-12:
                perpendicular = np.array(
                    [-delta_px[1], delta_px[0]],
                    dtype=np.float64,
                ) / length_px
                offset = perpendicular * (0.5 * width_px)
                corners_px = (
                    start_px + offset,
                    end_px + offset,
                    end_px - offset,
                    start_px - offset,
                )
                polygon = QPolygonF(
                    [
                        QPointF(
                            self._pixel_to_coord_float(
                                self.x_coords,
                                point[0],
                            ),
                            self._pixel_to_coord_float(
                                self.y_coords,
                                point[1],
                            ),
                        )
                        for point in corners_px
                    ]
                )
                band = QGraphicsPolygonItem(
                    polygon,
                    self.plot.vb.childGroup,
                )
                band_color = QColor(str(color))
                band_color.setAlpha(55)
                band.setBrush(QBrush(band_color))
                band.setPen(QPen(Qt.PenStyle.NoPen))
                items.append(band)
            label_position = start
            items.extend((line, start_endpoint, end_endpoint))
            if has_xps_scale:
                try:
                    low_ke = tuple(
                        float(value)
                        for value in xps_scale["low_ke_physical"]
                    )
                    high_ke = tuple(
                        float(value)
                        for value in xps_scale["high_ke_physical"]
                    )
                except (KeyError, TypeError, ValueError):
                    low_ke = high_ke = None
                if low_ke is not None and high_ke is not None:
                    midpoint = (
                        0.5 * (low_ke[0] + high_ke[0]),
                        0.5 * (low_ke[1] + high_ke[1]),
                    )
                    for marker_label, marker_color, marker_point in (
                        ("Low KE", "#1976d2", low_ke),
                        ("STV", "#2e7d32", midpoint),
                        ("High KE", "#d32f2f", high_ke),
                    ):
                        xs, ys = self._xps_reference_segment(
                            marker_point,
                            low_ke,
                            high_ke,
                            width_px=width_px,
                        )
                        marker_line = pg.PlotDataItem(
                            xs,
                            ys,
                            pen=pg.mkPen(marker_color, width=4.0),
                        )
                        marker_text = pg.TextItem(
                            marker_label,
                            color=marker_color,
                            anchor=(0.0, 1.0),
                            fill=pg.mkBrush(255, 255, 255, 210),
                            border=pg.mkPen(marker_color, width=1),
                        )
                        marker_text.setPos(
                            float(marker_point[0]),
                            float(marker_point[1]),
                        )
                        items.extend((marker_line, marker_text))
                        tags.append(marker_text)
        else:
            return
        text = pg.TextItem(
            text=str(label),
            color=str(color),
            anchor=(0.0, 1.0),
            fill=pg.mkBrush(255, 255, 255, 210),
            border=pg.mkPen(str(color), width=1),
        )
        text.setPos(*label_position)
        items.append(text)
        for item in items:
            item.setZValue(40)
            self.plot.addItem(item)
            item.setVisible(bool(visible))
        self._analysis_annotations[str(annotation_id)] = items
        self._analysis_tags[str(annotation_id)] = [text, *tags]
        self._place_analysis_tags()

    def set_analysis_annotation_visible(
        self,
        annotation_id: str,
        visible: bool,
    ) -> None:
        for item in self._analysis_annotations.get(
            str(annotation_id),
            [],
        ):
            item.setVisible(bool(visible))
        self._place_analysis_tags()

    def remove_analysis_annotation(self, annotation_id: str) -> None:
        self._analysis_tags.pop(str(annotation_id), None)
        for item in self._analysis_annotations.pop(
            str(annotation_id),
            [],
        ):
            self.plot.removeItem(item)
        self._place_analysis_tags()

    def _place_analysis_tags(self, *_args) -> None:
        """Hang each tag on the side of its point where it is fully visible
        and clear of the other tags."""
        if not self._analysis_tags:
            return
        view = self.plot.vb
        area = view.sceneBoundingRect()
        if area.isEmpty():
            return
        taken: list[QRectF] = []
        for tags in self._analysis_tags.values():
            for tag in tags:
                if not tag.isVisible():
                    continue
                point = view.mapViewToScene(tag.pos())
                size = tag.textItem.boundingRect().size()
                best = None
                for anchor_x, anchor_y in _TAG_ANCHORS:
                    box = QRectF(
                        point.x() - anchor_x * size.width(),
                        point.y() - anchor_y * size.height(),
                        size.width(),
                        size.height(),
                    )
                    hidden = _area(box) - _area(box.intersected(area)) + sum(
                        _area(box.intersected(other)) for other in taken
                    )
                    if best is None or hidden < best[0] - 0.5:
                        best = (hidden, (anchor_x, anchor_y), box)
                    if hidden < 0.5:
                        break
                tag.setAnchor(best[1])
                taken.append(best[2])

    def analysis_annotation_items(self, annotation_id: str) -> tuple:
        return tuple(self._analysis_annotations.get(str(annotation_id), ()))

    def analysis_annotation_count(self) -> int:
        return len(self._analysis_annotations)

    def set_image(
        self,
        image: np.ndarray,
        x_coords=None,
        y_coords=None,
        axis_labels=None,
        auto_levels: bool = True,
        reset_view: bool | None = None,
    ) -> None:
        first_image = self.current_image is None
        previous_levels = self.hist.getLevels()
        self.current_image = np.asarray(image)
        ny, nx = self.current_image.shape
        self.x_coords = np.asarray(x_coords if x_coords is not None else np.arange(nx), dtype=np.float64)
        self.y_coords = np.asarray(y_coords if y_coords is not None else np.arange(ny), dtype=np.float64)
        self.image_item.set_histogram_image(None)
        self.image_item.setImage(self.current_image, autoLevels=auto_levels)
        if not auto_levels and previous_levels is not None:
            low, high = previous_levels
            if np.isfinite(low) and np.isfinite(high):
                self.hist.setLevels(float(low), float(high))
        rect = self._image_rect()
        self.image_item.setRect(rect)
        labels = axis_labels or {}
        self.plot.setLabel("top", labels.get("x", "x"))
        self.plot.setLabel("left", labels.get("y", "y"))
        self._update_line_profile_band()
        self._update_scale_bar()
        if reset_view is True or (reset_view is None and first_image):
            self.fit_image_tight()

    def fit_image_tight(self) -> None:
        if self.current_image is None:
            return
        rect = self._image_rect()
        self.plot.vb.enableAutoRange(x=False, y=False)
        self.plot.vb.setRange(
            rect=rect,
            padding=0.0,
            update=True,
            disableAutoRange=True,
        )

    def settle_axis_sizes(self) -> None:
        """Give the axes their final size now instead of at the first paint,
        so that the plot area can be measured."""
        picture = QPicture()
        painter = QPainter(picture)
        try:
            for name in ("left", "top"):
                axis = self.plot.getAxis(name)
                if axis.isVisible():
                    axis.generateDrawSpecs(painter)
        finally:
            painter.end()
        self.ci.layout.activate()
        self.plot.layout.activate()

    def set_aspect_locked(self, locked: bool) -> None:
        self.plot.setAspectLocked(bool(locked), ratio=1.0)
        self.fit_image_tight()

    def clear_image(self) -> None:
        self.current_image = None
        self.x_coords = np.array([], dtype=np.float64)
        self.y_coords = np.array([], dtype=np.float64)
        self.image_item.set_histogram_image(None)
        self.image_item.clear()
        self.plot.setLabel("top", "x")
        self.plot.setLabel("left", "y")
        self.line_profile_band.hide()
        self._hide_line_endpoint_labels()
        self.linked_view_marker.hide()
        self.hide_xps_trace_marker()
        self.hide_scale_bar()
        self.hide_color_wheel()

    def cleanup_for_close(self) -> None:
        """Detach interactive graphics items before Qt destroys the scene."""
        self.color_wheel.disconnect_sources()
        self._layer_wheel_callback = None
        self._xps_trace_changed_callback = None
        self._measurement_changed_callback = None
        self._measurement_annotations_changed_callback = None
        try:
            self.proxy.disconnect()
        except (AttributeError, RuntimeError, TypeError):
            pass
        try:
            self.plot.scene().sigMouseClicked.disconnect(self._mouse_clicked)
        except (RuntimeError, TypeError):
            pass
        for signal, slot in (
            (self.plot.vb.sigRangeChanged, self._update_scale_bar),
            (self.plot.vb.sigRangeChanged, self._place_analysis_tags),
            (self.plot.vb.sigResized, self._place_analysis_tags),
        ):
            try:
                signal.disconnect(slot)
            except (RuntimeError, TypeError):
                pass
        for item in list(getattr(self.plot, "items", [])):
            try:
                item.blockSignals(True)
            except (AttributeError, RuntimeError):
                pass
            try:
                self.plot.removeItem(item)
            except (RuntimeError, ValueError):
                pass
        self._xps_marker_items.clear()
        self._xps_marker_targets.clear()
        self._xps_guide_items.clear()
        self._analysis_annotations.clear()
        self._analysis_tags.clear()
        self._measurement_annotations.clear()
        self.current_image = None

    def set_linked_view_marker(self, x: float, y: float) -> None:
        self.linked_view_marker.setData(
            [float(x)],
            [float(y)],
            symbol="o",
            size=16,
            brush=pg.mkBrush(0, 0, 0, 0),
            pen=pg.mkPen("#d32f2f", width=2),
        )
        self.linked_view_marker.show()

    def hide_linked_view_marker(self) -> None:
        self.linked_view_marker.hide()

    def set_xps_trace_changed_callback(self, callback) -> None:
        self._xps_trace_changed_callback = callback

    def show_xps_trace_marker(self, x: float, y: float) -> None:
        self._xps_trace_syncing = True
        try:
            self.xps_trace_marker.setPos(float(x), float(y))
            self.xps_trace_marker.show()
        finally:
            self._xps_trace_syncing = False

    def hide_xps_trace_marker(self) -> None:
        self.xps_trace_marker.hide()

    def xps_trace_marker_position(self) -> tuple[float, float] | None:
        if not self.xps_trace_marker.isVisible():
            return None
        point = self.xps_trace_marker.pos()
        return float(point.x()), float(point.y())

    def _xps_trace_marker_changed(self) -> None:
        if self._xps_trace_syncing:
            return
        point = self.xps_trace_marker.pos()
        if self._xps_trace_changed_callback is not None:
            self._xps_trace_changed_callback(float(point.x()), float(point.y()))

    def _image_rect(self) -> QRectF:
        if self.x_coords.size == 0 or self.y_coords.size == 0:
            return QRectF(0.0, 0.0, 1.0, 1.0)
        x_edges = _coord_edges(self.x_coords)
        y_edges = _coord_edges(self.y_coords)
        return QRectF(float(x_edges[0]), float(y_edges[0]), float(x_edges[-1] - x_edges[0]), float(y_edges[-1] - y_edges[0]))

    def visible_image_data(self) -> np.ndarray:
        if self.current_image is None:
            return np.empty((0, 0), dtype=np.float64)
        x_range, y_range = self.plot.vb.viewRange()
        x_mask = self._visible_axis_mask(self.x_coords, x_range)
        y_mask = self._visible_axis_mask(self.y_coords, y_range)
        x_indices = np.flatnonzero(x_mask)
        y_indices = np.flatnonzero(y_mask)
        if x_indices.size == 0 or y_indices.size == 0:
            return np.empty((0, 0), dtype=self.current_image.dtype)
        return self.current_image[
            y_indices[0]:y_indices[-1] + 1,
            x_indices[0]:x_indices[-1] + 1,
        ]

    def update_histogram_from_visible_image(self) -> np.ndarray:
        image = self.contrast_image_data()
        if image.size == 0 and self.current_image is not None:
            image = self.current_image
        self.image_item.set_histogram_image(image)
        self.hist.imageChanged(autoLevel=False)
        return image

    def contrast_region_key(self) -> tuple | None:
        """Identifies the pixels contrast_image_data() returns: the same
        key means the same pixels of the same image."""
        image = self.contrast_image_data()
        if image.size == 0:
            return None
        return (
            id(self.current_image),
            image.__array_interface__["data"][0],
            image.shape,
        )

    def contrast_image_data(self) -> np.ndarray:
        """Pixels used for Auto / µ±3σ: a region the window asks for (the
        marquee while Hist is on), else the visible area. The ROI is not
        used for contrast."""
        if self.current_image is None:
            return np.empty((0, 0), dtype=np.float64)
        rect = (
            self.contrast_rect_provider()
            if self.contrast_rect_provider is not None
            else None
        )
        if rect is not None:
            rect = rect.normalized()
            region = self.image_data_in_rect(
                rect.x(), rect.y(), rect.width(), rect.height()
            )
            if region.size:
                return region
        return self.visible_image_data()

    def image_data_in_rect(
        self,
        x: float,
        y: float,
        width: float,
        height: float,
    ) -> np.ndarray:
        """Current-layer pixels inside a rectangle in data coordinates."""
        if self.current_image is None:
            return np.empty((0, 0), dtype=np.float64)
        x_indices = np.flatnonzero(
            self._visible_axis_mask(
                self.x_coords,
                (x, x + width),
            )
        )
        y_indices = np.flatnonzero(
            self._visible_axis_mask(
                self.y_coords,
                (y, y + height),
            )
        )
        if x_indices.size == 0 or y_indices.size == 0:
            return np.empty((0, 0), dtype=self.current_image.dtype)
        return self.current_image[
            y_indices[0]:y_indices[-1] + 1,
            x_indices[0]:x_indices[-1] + 1,
        ]

    @staticmethod
    def _visible_axis_mask(
        coordinates: np.ndarray,
        view_range,
    ) -> np.ndarray:
        values = np.asarray(coordinates, dtype=np.float64)
        if values.size == 0:
            return np.zeros(0, dtype=bool)
        low, high = sorted((float(view_range[0]), float(view_range[1])))
        edges = _coord_edges(values)
        pixel_low = np.minimum(edges[:-1], edges[1:])
        pixel_high = np.maximum(edges[:-1], edges[1:])
        return (pixel_high > low) & (pixel_low < high)

    def show_roi(self, visible: bool) -> None:
        changed = self.roi.isVisible() != bool(visible)
        self.roi.setVisible(visible)
        if visible:
            self._selection_type = "rectangle"
            self._emit_roi_changed()
        elif changed:
            x, y, width, height = self.get_roi_bounds()
            self.signals.roi_changed.emit(x, y, width, height)

    def clear_roi(self) -> None:
        self.show_roi(False)

    def set_rectangle_roi(self, rect) -> None:
        """Make the rectangle (data coordinates) the active area selection."""
        rect = rect.normalized()
        self.clear_area_selection()
        self._set_rectangular_roi_from_points(rect.topLeft(), rect.bottomRight())

    def add_region_action(self, text: str, callback, *, first: bool = False) -> None:
        """Add an operation on the selected region.

        From the marquee menu the marquee first becomes the rectangle ROI;
        from the ROI menu the current selection is used as it is.
        ``callback`` takes no arguments.
        """
        def from_marquee(rect, callback=callback) -> None:
            self.set_rectangle_roi(rect)
            callback()

        self.marquee.add_action(text, from_marquee, first=first)
        self.add_roi_action(text, callback, first=first)

    def add_rect_action(self, text: str, callback, *, first: bool = False) -> None:
        """Add an operation on a rectangle, in both menus, without changing
        the ROI: the marquee menu passes the marquee, the ROI menu passes the
        rectangle ROI (greyed out for other shapes)."""
        self.marquee.add_action(text, callback, first=first)
        self.add_roi_action(
            text,
            lambda callback=callback: callback(self.roi_rect()),
            first=first,
            enabled=lambda: self.roi_rect() is not None,
        )

    def add_roi_action(
        self,
        text: str,
        callback,
        *,
        first: bool = False,
        enabled=None,
    ) -> None:
        """Add an item to the menu shown when clicking inside the ROI."""
        entry = (str(text), callback, enabled)
        if first:
            self._roi_menu_actions.insert(0, entry)
        else:
            self._roi_menu_actions.append(entry)

    def add_context_action(
        self, text: str, callback, *, enabled=None, update=None
    ):
        """Add an athina command to the image's right-click menu."""
        return self.marquee.add_context_action(
            text, callback, enabled=enabled, update=update
        )

    def add_context_separator(self) -> None:
        self.marquee.add_context_separator()

    def roi_rect(self):
        """The rectangle ROI as a QRectF, or None (no ROI or another shape)."""
        if self.active_selection_type() != "rectangle" or not self.has_roi():
            return None
        x, y, width, height = self.get_roi_bounds()
        return QRectF(float(x), float(y), float(width), float(height))

    def _area_selection_items(self) -> list:
        items = [self.roi, self.ellipse_roi, self.point_selection]
        if self.polygon_roi is not None:
            items.append(self.polygon_roi)
        return [item for item in items if item.isVisible()]

    def has_area_selection(self) -> bool:
        return bool(self._area_selection_items())

    def _inside_area_selection(self, scene_pos) -> bool:
        """True when the scene point is inside any visible area selection
        (rectangle, circle, ellipse, polygon or the point marker)."""
        for item in self._area_selection_items():
            local = item.mapFromScene(scene_pos)
            if item.shape().contains(local):
                return True
        return False

    def _measurement_target_at_scene_position(self, scene_pos) -> bool:
        """Return True only when the pointer is on a live measure target."""
        for target in self.measurement_targets[:2]:
            if not target.isVisible():
                continue
            local_pos = target.mapFromScene(scene_pos)
            if target.boundingRect().adjusted(-4, -4, 4, 4).contains(local_pos):
                return True
        return False

    def remove_area_selection(self) -> None:
        """Remove the rectangle/ellipse/polygon/point selection."""
        self.clear_area_selection()
        self.signals.roi_changed.emit(0.0, 0.0, 0.0, 0.0)

    def build_roi_menu(self) -> QMenu:
        menu = QMenu(self)
        for text, callback, enabled in self._roi_menu_actions:
            action = QAction(text, menu)
            action.triggered.connect(lambda _checked=False, cb=callback: cb())
            if enabled is not None:
                action.setEnabled(bool(enabled()))
            menu.addAction(action)
        if self._roi_menu_actions:
            menu.addSeparator()
        remove = QAction("Remove ROI", menu)
        remove.triggered.connect(self.remove_area_selection)
        menu.addAction(remove)
        return menu

    def _make_selection_clickable(self, selection) -> None:
        selection.setAcceptedMouseButtons(Qt.MouseButton.LeftButton)
        selection.sigClicked.connect(self._selection_clicked)

    def _selection_clicked(self, _selection, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        marquee = self.marquee
        if marquee.menu_blocked is not None and marquee.menu_blocked():
            return
        point = self.plot.vb.mapSceneToView(event.scenePos())
        rect = marquee.marquee()
        screen = event.screenPos().toPoint()
        if rect is not None and rect.contains(point):
            # A marquee drawn over the ROI keeps its own menu.
            marquee.show_menu(screen)
            return
        marquee.clear_marquee()
        self.build_roi_menu().exec(screen)

    def start_drawing(self, mode: str) -> None:
        mode_key = str(mode).strip().lower()
        if mode_key == "clear":
            self.clear_drawing_selection()
            return
        if mode_key == "select":
            self._draw_mode = None
            self._line_draw_mode = False
            return
        if mode_key not in {
            "point", "line", "rectangle", "circle", "ellipse", "polygon"
        }:
            raise ValueError(f"Unsupported drawing mode: {mode}")
        self._hide_drawing_selections()
        self._draw_mode = mode_key
        self._draw_drag_active = False
        self._polygon_points.clear()
        self.polygon_preview.hide()
        if mode_key == "line":
            self.start_line_profile_drawing()

    def drawing_mode(self) -> str | None:
        return self._draw_mode

    def active_selection_type(self) -> str | None:
        if self.line_roi.isVisible() and self._line_profile_defined:
            return "line"
        if self.point_selection.isVisible():
            return "point"
        if self.ellipse_roi.isVisible():
            return "circle" if self._selection_type == "circle" else "ellipse"
        if self.polygon_roi is not None and self.polygon_roi.isVisible():
            return "polygon"
        if self.roi.isVisible():
            return "rectangle"
        return self._selection_type

    def clear_drawing_selection(self) -> None:
        self._draw_mode = None
        self._line_draw_mode = False
        self._line_drag_active = False
        self._draw_drag_active = False
        self._selection_type = None
        self._hide_drawing_selections()

    def clear_area_selection(self) -> None:
        """Clear point/area selections without disturbing a line ROI."""
        self._draw_mode = None
        self._draw_drag_active = False
        if self._selection_type != "line":
            self._selection_type = None
        self.show_roi(False)
        self.ellipse_roi.hide()
        self.point_selection.hide()
        if self.polygon_roi is not None:
            self.polygon_roi.hide()
        self.polygon_preview.hide()

    def _hide_drawing_selections(self) -> None:
        self.roi.hide()
        self.ellipse_roi.hide()
        self.point_selection.hide()
        if self.polygon_roi is not None:
            self.polygon_roi.hide()
        self.polygon_preview.hide()
        self.line_roi.hide()
        self.line_profile_band.hide()

    def selection_geometry(self) -> dict | None:
        selection_type = self.active_selection_type()
        if selection_type is None:
            return None
        if selection_type == "rectangle":
            x, y, width, height = self.get_roi_bounds()
            return {
                "type": "rectangle",
                "bounds": [x, y, width, height],
            }
        if selection_type in {"circle", "ellipse"}:
            pos = self.ellipse_roi.pos()
            size = self.ellipse_roi.size()
            return {
                "type": selection_type,
                "bounds": [
                    float(pos.x()),
                    float(pos.y()),
                    float(size.x()),
                    float(size.y()),
                ],
            }
        if selection_type == "point":
            point = self.point_selection.pos()
            return {
                "type": "point",
                "point": [float(point.x()), float(point.y())],
            }
        if selection_type == "line":
            start, end = self.get_line_profile_points()
            return {"type": "line", "points": [list(start), list(end)]}
        if selection_type == "polygon" and self.polygon_roi is not None:
            points = []
            for _, scene_position in self.polygon_roi.getSceneHandlePositions():
                view_position = self.plot.vb.mapSceneToView(scene_position)
                points.append(
                    [float(view_position.x()), float(view_position.y())]
                )
            return {"type": "polygon", "points": points}
        return None

    def selection_mask(self) -> np.ndarray:
        if self.current_image is None:
            return np.zeros((0, 0), dtype=bool)
        geometry = self.selection_geometry()
        if geometry is None:
            return np.zeros(self.current_image.shape, dtype=bool)
        yy, xx = np.meshgrid(self.y_coords, self.x_coords, indexing="ij")
        geometry_type = geometry["type"]
        if geometry_type == "point":
            mask = np.zeros(self.current_image.shape, dtype=bool)
            x, y = geometry["point"]
            column = int(np.argmin(np.abs(self.x_coords - x)))
            row = int(np.argmin(np.abs(self.y_coords - y)))
            mask[row, column] = True
            return mask
        if geometry_type in {"rectangle", "circle", "ellipse"}:
            x, y, width, height = geometry["bounds"]
            x0, x1 = sorted((x, x + width))
            y0, y1 = sorted((y, y + height))
            if geometry_type == "rectangle":
                return (xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)
            rx = max((x1 - x0) / 2.0, np.finfo(float).eps)
            ry = max((y1 - y0) / 2.0, np.finfo(float).eps)
            cx = (x0 + x1) / 2.0
            cy = (y0 + y1) / 2.0
            return ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0
        if geometry_type == "polygon":
            vertices = np.asarray(geometry["points"], dtype=np.float64)
            if vertices.shape[0] < 3:
                return np.zeros(self.current_image.shape, dtype=bool)
            inside = np.zeros(xx.shape, dtype=bool)
            x_vertices = vertices[:, 0]
            y_vertices = vertices[:, 1]
            previous = len(vertices) - 1
            for current in range(len(vertices)):
                xi, yi = x_vertices[current], y_vertices[current]
                xj, yj = x_vertices[previous], y_vertices[previous]
                crossing = ((yi > yy) != (yj > yy)) & (
                    xx
                    < (xj - xi) * (yy - yi) / (yj - yi + 1e-300) + xi
                )
                inside ^= crossing
                previous = current
            return inside
        return np.zeros(self.current_image.shape, dtype=bool)

    def _on_area_selection_changed(self, *_args) -> None:
        geometry = self.selection_geometry()
        if geometry is None:
            return
        if geometry["type"] == "rectangle":
            self._emit_roi_changed()
            return
        self.signals.roi_changed.emit(0.0, 0.0, 0.0, 0.0)

    def show_crosshair(
        self,
        visible: bool,
        *,
        reset_position: bool = True,
    ) -> None:
        self.vline.setVisible(visible)
        self.hline.setVisible(visible)
        self.crosshair_target.setVisible(visible)
        if visible and reset_position and self.current_image is not None:
            self.set_crosshair_position(
                float(self.x_coords[len(self.x_coords) // 2]),
                float(self.y_coords[len(self.y_coords) // 2]),
            )

    def set_crosshair_position(
        self,
        x: float,
        y: float,
        *,
        clip: bool = True,
    ) -> None:
        x_value = float(x)
        y_value = float(y)
        if clip and self.x_coords.size and self.y_coords.size:
            x_value = float(
                np.clip(
                    x_value,
                    np.min(self.x_coords),
                    np.max(self.x_coords),
                )
            )
            y_value = float(
                np.clip(
                    y_value,
                    np.min(self.y_coords),
                    np.max(self.y_coords),
                )
            )
        self._set_crosshair_components(x_value, y_value)

    def get_crosshair_position(self) -> tuple[float, float]:
        return float(self.vline.value()), float(self.hline.value())

    def set_anchor_marker(
        self,
        point: tuple[float, float] | None,
    ) -> None:
        if point is None:
            self.anchor_marker.hide()
            return
        x, y = (float(value) for value in point)
        self.anchor_marker.setData([x], [y])
        self.anchor_marker.show()

    def set_global_reference_marker(
        self,
        point: tuple[float, float] | None,
    ) -> None:
        if point is None:
            self.global_reference_marker.hide()
            return
        x, y = (float(value) for value in point)
        self.global_reference_marker.setData([x], [y])
        self.global_reference_marker.show()

    def set_linear_reference(
        self,
        point: tuple[float, float] | None,
    ) -> None:
        if point is None:
            self.linear_reference_vline.hide()
            self.linear_reference_hline.hide()
            return
        x, y = (float(value) for value in point)
        self.linear_reference_vline.setPos(x)
        self.linear_reference_hline.setPos(y)
        self.linear_reference_vline.show()
        self.linear_reference_hline.show()

    def set_roi(self, x: float, y: float, w: float, h: float) -> None:
        self.roi.setPos([float(x), float(y)])
        self.roi.setSize([float(w), float(h)])
        if self.roi.isVisible():
            self._selection_type = "rectangle"
            self._emit_roi_changed()

    def get_roi_bounds(self) -> Tuple[float, float, float, float]:
        pos = self.roi.pos()
        size = self.roi.size()
        return float(pos.x()), float(pos.y()), float(size.x()), float(size.y())

    def has_roi(self) -> bool:
        return bool(self.roi.isVisible())

    def start_line_profile_drawing(self) -> None:
        self._hide_drawing_selections()
        self._draw_mode = "line"
        self._line_draw_mode = True
        self._line_drag_active = False
        self._line_profile_defined = False
        self.line_roi.hide()
        self.line_profile_band.hide()
        self._hide_line_endpoint_labels()

    def has_line_profile_roi(self) -> bool:
        return bool(self.line_roi.isVisible())

    def line_profile_is_defined(self) -> bool:
        return bool(self._line_profile_defined)

    def set_line_profile_defined(self, defined: bool = True) -> None:
        self._line_profile_defined = bool(defined)
        if self._line_profile_defined:
            self._selection_type = "line"
            self.line_roi.show()
            self._update_line_profile_band()
        else:
            if self._selection_type == "line":
                self._selection_type = None
            self.line_profile_band.hide()
            self._hide_line_endpoint_labels()

    def show_line_profile_roi(self) -> None:
        if self._line_profile_defined:
            self._selection_type = "line"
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
        if self._selection_type == "line":
            self._selection_type = None
        self.line_roi.hide()
        self.line_profile_band.hide()
        self._hide_line_endpoint_labels()

    def _remove_plot_items(self, items: list[pg.GraphicsObject]) -> None:
        for item in list(items):
            self.plot.removeItem(item)
        items.clear()

    def _default_xps_scale_points(
        self,
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        if self.x_coords.size and self.y_coords.size:
            x_min, x_max = float(np.min(self.x_coords)), float(np.max(self.x_coords))
            y_min, y_max = float(np.min(self.y_coords)), float(np.max(self.y_coords))
        else:
            x_range, y_range = self.plot.vb.viewRange()
            x_min, x_max = float(x_range[0]), float(x_range[1])
            y_min, y_max = float(y_range[0]), float(y_range[1])
        return (
            (x_min + 0.35 * (x_max - x_min), y_min + 0.5 * (y_max - y_min)),
            (x_min + 0.65 * (x_max - x_min), y_min + 0.5 * (y_max - y_min)),
        )

    def show_xps_scale_markers(
        self,
        low_ke_xy: tuple[float, float] | None = None,
        high_ke_xy: tuple[float, float] | None = None,
    ) -> None:
        self.clear_xps_scale_overlay()
        if low_ke_xy is None or high_ke_xy is None:
            low_ke_xy, high_ke_xy = self._default_xps_scale_points()
        connector = pg.PlotDataItem(
            [],
            [],
            pen=pg.mkPen("#d32f2f", width=1.8, style=Qt.PenStyle.DashLine),
        )
        connector.setZValue(63)
        self.plot.addItem(connector)
        self._xps_marker_items.append(connector)
        specs = (
            ("Low KE", "#1976d2", low_ke_xy),
            ("High KE", "#d32f2f", high_ke_xy),
        )

        def update_connector() -> None:
            if len(self._xps_marker_targets) != 2:
                return
            first, second = self._xps_marker_targets
            p0 = first.pos()
            p1 = second.pos()
            connector.setData(
                [float(p0.x()), float(p1.x())],
                [float(p0.y()), float(p1.y())],
            )

        for label_text, color, point in specs:
            x, y = (float(value) for value in point)
            target = pg.TargetItem(
                pos=(x, y),
                size=15,
                symbol="crosshair",
                pen=pg.mkPen(color, width=2.8),
                hoverPen=pg.mkPen("#ffffff", width=3),
                movable=True,
            )
            target.setZValue(65)
            label = pg.TextItem(
                label_text,
                color=color,
                anchor=(0.0, 1.0),
            )
            label.setZValue(66)
            label.setPos(x, y)
            self.plot.addItem(target)
            self.plot.addItem(label)
            target.sigPositionChanged.connect(
                lambda target_item=target, text_item=label: (
                    text_item.setPos(
                        target_item.pos().x(),
                        target_item.pos().y(),
                    ),
                    update_connector(),
                )
            )
            self._xps_marker_targets.append(target)
            self._xps_marker_items.extend([target, label])
        update_connector()

    def xps_scale_markers_visible(self) -> bool:
        return bool(
            self._xps_marker_targets
            and all(target.isVisible() for target in self._xps_marker_targets)
        )

    def get_xps_scale_points(
        self,
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        if len(self._xps_marker_targets) != 2:
            raise ValueError("Low KE and High KE markers are not visible.")
        points = []
        for target in self._xps_marker_targets:
            point = target.pos()
            points.append((float(point.x()), float(point.y())))
        return points[0], points[1]

    def clear_xps_scale_markers(self) -> None:
        self._remove_plot_items(self._xps_marker_items)
        self._xps_marker_targets.clear()

    def clear_xps_scale_guides(self) -> None:
        self._remove_plot_items(self._xps_guide_items)

    def clear_xps_scale_overlay(self) -> None:
        self.clear_xps_scale_markers()
        self.clear_xps_scale_guides()

    def _xps_reference_segment(
        self,
        point_xy: tuple[float, float],
        low_ke_xy: tuple[float, float],
        high_ke_xy: tuple[float, float],
        *,
        width_px: int | None = None,
    ) -> tuple[list[float], list[float]]:
        if self.x_coords.size == 0 or self.y_coords.size == 0:
            x, y = (float(value) for value in point_xy)
            low = np.asarray(low_ke_xy, dtype=np.float64)
            high = np.asarray(high_ke_xy, dtype=np.float64)
            direction = high - low
            length = float(np.hypot(direction[0], direction[1]))
            if length <= 1e-12:
                direction = np.array([1.0, 0.0], dtype=np.float64)
                length = 1.0
            perpendicular = np.array([-direction[1], direction[0]]) / length
            base_length = max(
                float(width_px or self.line_profile_width_px) * 1.25,
                float(width_px or self.line_profile_width_px) + 6.0,
                8.0,
            )
            half = 0.5 * (base_length * 4.0)
            start = np.array([x, y]) - perpendicular * half
            end = np.array([x, y]) + perpendicular * half
            return (
                [float(start[0]), float(end[0])],
                [float(start[1]), float(end[1])],
            )

        point = np.asarray(
            [
                self._coord_to_pixel_float(
                    self.x_coords,
                    float(point_xy[0]),
                    extrapolate=True,
                ),
                self._coord_to_pixel_float(
                    self.y_coords,
                    float(point_xy[1]),
                    extrapolate=True,
                ),
            ],
            dtype=np.float64,
        )
        low = np.asarray(
            [
                self._coord_to_pixel_float(
                    self.x_coords,
                    float(low_ke_xy[0]),
                    extrapolate=True,
                ),
                self._coord_to_pixel_float(
                    self.y_coords,
                    float(low_ke_xy[1]),
                    extrapolate=True,
                ),
            ],
            dtype=np.float64,
        )
        high = np.asarray(
            [
                self._coord_to_pixel_float(
                    self.x_coords,
                    float(high_ke_xy[0]),
                    extrapolate=True,
                ),
                self._coord_to_pixel_float(
                    self.y_coords,
                    float(high_ke_xy[1]),
                    extrapolate=True,
                ),
            ],
            dtype=np.float64,
        )
        direction = high - low
        length = float(np.hypot(direction[0], direction[1]))
        if length <= 1e-12:
            direction = np.array([1.0, 0.0], dtype=np.float64)
            length = 1.0
        perpendicular = np.array(
            [-direction[1], direction[0]],
            dtype=np.float64,
        ) / length
        requested_width = max(1, int(width_px or self.line_profile_width_px))
        base_tick_length_px = max(
            float(requested_width) * 1.25,
            float(requested_width + 6),
            8.0,
        )
        tick_length_px = base_tick_length_px * 4.0
        half = 0.5 * tick_length_px
        start_px = point - perpendicular * half
        end_px = point + perpendicular * half
        start = (
            self._pixel_to_coord_float(self.x_coords, start_px[0]),
            self._pixel_to_coord_float(self.y_coords, start_px[1]),
        )
        end = (
            self._pixel_to_coord_float(self.x_coords, end_px[0]),
            self._pixel_to_coord_float(self.y_coords, end_px[1]),
        )
        return [float(start[0]), float(end[0])], [float(start[1]), float(end[1])]

    def show_xps_scale_guides(
        self,
        low_ke_xy: tuple[float, float],
        high_ke_xy: tuple[float, float],
        *,
        width_px: int | None = None,
    ) -> None:
        self.clear_xps_scale_overlay()
        low_ke_xy = tuple(float(value) for value in low_ke_xy)
        high_ke_xy = tuple(float(value) for value in high_ke_xy)
        midpoint = (
            0.5 * (low_ke_xy[0] + high_ke_xy[0]),
            0.5 * (low_ke_xy[1] + high_ke_xy[1]),
        )
        specs = (
            ("Low KE", "#1976d2", low_ke_xy),
            ("STV", "#2e7d32", midpoint),
            ("High KE", "#d32f2f", high_ke_xy),
        )
        for label_text, color, point in specs:
            xs, ys = self._xps_reference_segment(
                point,
                low_ke_xy,
                high_ke_xy,
                width_px=width_px,
            )
            line = pg.PlotDataItem(xs, ys, pen=pg.mkPen(color, width=4.0))
            line.setZValue(58)
            label = pg.TextItem(label_text, color=color, anchor=(0.0, 1.0))
            label.setPos(float(point[0]), float(point[1]))
            label.setZValue(59)
            self.plot.addItem(line)
            self.plot.addItem(label)
            self._xps_guide_items.extend([line, label])

    def get_line_profile_points(self) -> tuple[tuple[float, float], tuple[float, float]]:
        if not self.line_roi.isVisible():
            raise ValueError("Line ROI is not visible")
        handles = self.line_roi.getSceneHandlePositions()
        if len(handles) < 2:
            raise ValueError("Line ROI has insufficient handles")
        points = []
        for _, scene_pos in handles[:2]:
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

    def set_line_profile_width(self, width_px: int) -> None:
        self.line_profile_width_px = max(1, int(width_px))
        self._update_line_profile_band()

    def _coord_to_pixel_float(self, axis_vals: np.ndarray, value: float, extrapolate: bool = False) -> float:
        vals = np.asarray(axis_vals, dtype=np.float64)
        if vals.size <= 1:
            return 0.0

        original_descending = bool(vals[0] > vals[-1])
        if original_descending:
            vals_work = vals[::-1]
        else:
            vals_work = vals
        idx_work = np.arange(vals_work.size, dtype=np.float64)
        value = float(value)

        if not extrapolate:
            pix = float(np.interp(value, vals_work, idx_work))
        elif value < vals_work[0]:
            denom = vals_work[1] - vals_work[0]
            slope = 1.0 / denom if abs(denom) > 0.0 else 0.0
            pix = (value - vals_work[0]) * slope
        elif value > vals_work[-1]:
            denom = vals_work[-1] - vals_work[-2]
            slope = 1.0 / denom if abs(denom) > 0.0 else 0.0
            pix = (vals_work.size - 1) + (value - vals_work[-1]) * slope
        else:
            pix = float(np.interp(value, vals_work, idx_work))

        if original_descending:
            pix = (vals.size - 1) - pix
        return float(pix)

    def _pixel_to_coord_float(self, axis_vals: np.ndarray, pixel_value: float) -> float:
        vals = np.asarray(axis_vals, dtype=np.float64)
        if vals.size == 0:
            return 0.0
        if vals.size == 1:
            return float(vals[0])
        coord_edges = _coord_edges(vals)
        pixel_edges = np.arange(vals.size + 1, dtype=np.float64) - 0.5
        pixel_value = float(pixel_value)
        if pixel_value < pixel_edges[0]:
            slope = (coord_edges[1] - coord_edges[0]) / (pixel_edges[1] - pixel_edges[0])
            return float(coord_edges[0] + (pixel_value - pixel_edges[0]) * slope)
        if pixel_value > pixel_edges[-1]:
            slope = (coord_edges[-1] - coord_edges[-2]) / (pixel_edges[-1] - pixel_edges[-2])
            return float(coord_edges[-1] + (pixel_value - pixel_edges[-1]) * slope)
        return float(np.interp(pixel_value, pixel_edges, coord_edges))

    def _update_line_profile_band(self) -> None:
        if not self.line_roi.isVisible():
            self.line_profile_band.hide()
            self._hide_line_endpoint_labels()
            return
        self._update_line_endpoint_labels()
        if self.x_coords.size == 0 or self.y_coords.size == 0:
            self.line_profile_band.hide()
            return
        try:
            (x1, y1), (x2, y2) = self.get_line_profile_points()
        except Exception:
            self.line_profile_band.hide()
            self._hide_line_endpoint_labels()
            return

        # Keep the integration width defined strictly in pixels, matching the
        # sampling done by the line-profile extraction code. The overlay is then
        # converted back to the physical axis units for display.
        start_px = np.array([
            self._coord_to_pixel_float(self.x_coords, x1, extrapolate=True),
            self._coord_to_pixel_float(self.y_coords, y1, extrapolate=True),
        ], dtype=np.float64)
        end_px = np.array([
            self._coord_to_pixel_float(self.x_coords, x2, extrapolate=True),
            self._coord_to_pixel_float(self.y_coords, y2, extrapolate=True),
        ], dtype=np.float64)

        width_px = max(1, int(self.line_profile_width_px))
        delta_px = end_px - start_px
        length_px = float(np.hypot(delta_px[0], delta_px[1]))
        half_width_px = 0.5 * float(width_px)

        if length_px <= 1e-12:
            cx, cy = start_px
            corners_px = np.array([
                [cx - half_width_px, cy - half_width_px],
                [cx + half_width_px, cy - half_width_px],
                [cx + half_width_px, cy + half_width_px],
                [cx - half_width_px, cy + half_width_px],
            ], dtype=np.float64)
        else:
            perp_px = np.array([-delta_px[1], delta_px[0]], dtype=np.float64) / length_px
            offset_px = perp_px * half_width_px
            corners_px = np.array([
                start_px + offset_px,
                end_px + offset_px,
                end_px - offset_px,
                start_px - offset_px,
            ], dtype=np.float64)

        polygon = QPolygonF([
            QPointF(
                self._pixel_to_coord_float(self.x_coords, px),
                self._pixel_to_coord_float(self.y_coords, py),
            )
            for px, py in corners_px
        ])

        self.line_profile_band.setPolygon(polygon)
        self.line_profile_band.show()

    def eventFilter(self, watched, event):
        if watched is self.viewport() and event.type() == QEvent.Type.Wheel:
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                return False
            enabled = (
                self._layer_wheel_enabled()
                if callable(self._layer_wheel_enabled)
                else self._layer_wheel_enabled
            )
            if enabled and self._layer_wheel_callback is not None:
                delta = event.angleDelta().y()
                if delta == 0:
                    delta = event.pixelDelta().y()
                if delta:
                    self._layer_wheel_callback(1 if delta > 0 else -1)
            event.accept()
            return True
        if watched in {self, self.viewport()}:
            etype = event.type()
            if (
                etype == QEvent.Type.KeyPress
                and event.key() in {Qt.Key.Key_Delete, Qt.Key.Key_Backspace}
                and self.delete_selected_measurement_annotation()
            ):
                event.accept()
                return True
            if (
                etype == QEvent.Type.KeyRelease
                and event.key() == Qt.Key.Key_Shift
            ):
                self.clear_linked_cursor()
            elif etype in {QEvent.Type.FocusOut, QEvent.Type.WindowDeactivate}:
                self.clear_linked_cursor()
        if watched is self.viewport() and self.current_image is not None:
            etype = event.type()
            if etype == QEvent.Type.MouseMove:
                self._shift_mouse_active = bool(
                    event.modifiers()
                    & Qt.KeyboardModifier.ShiftModifier
                )
            elif etype in {
                QEvent.Type.Leave,
                QEvent.Type.FocusOut,
            }:
                self.clear_linked_cursor()
            if self._draw_mode in {
                "point", "rectangle", "circle", "ellipse", "polygon"
            }:
                if (
                    etype == QEvent.Type.MouseButtonDblClick
                    and event.button() == Qt.MouseButton.LeftButton
                    and self._draw_mode == "polygon"
                ):
                    scene_pos = self.mapToScene(event.position().toPoint())
                    point = self._scene_pos_to_image_point(scene_pos, clip=True)
                    if point is not None:
                        self._polygon_points.append(point)
                    self._finish_polygon_selection()
                    return True
                if (
                    etype == QEvent.Type.MouseButtonPress
                    and event.button() == Qt.MouseButton.LeftButton
                ):
                    scene_pos = self.mapToScene(event.position().toPoint())
                    point = self._scene_pos_to_image_point(scene_pos, clip=True)
                    if point is None:
                        return False
                    if self._draw_mode == "point":
                        self.point_selection.setPos(point)
                        self.point_selection.show()
                        self._selection_type = "point"
                        self._draw_mode = None
                        self._on_area_selection_changed()
                        return True
                    if self._draw_mode == "polygon":
                        self._polygon_points.append(point)
                        self._update_polygon_preview()
                        return True
                    self._draw_start = point
                    self._draw_drag_active = True
                    self._set_area_selection_from_points(
                        self._draw_mode,
                        point,
                        point,
                    )
                    return True
                if etype == QEvent.Type.MouseMove and self._draw_drag_active:
                    scene_pos = self.mapToScene(event.position().toPoint())
                    point = self._scene_pos_to_image_point(scene_pos, clip=True)
                    if point is not None:
                        self._set_area_selection_from_points(
                            self._draw_mode,
                            self._draw_start,
                            point,
                        )
                    return True
                if (
                    etype == QEvent.Type.MouseButtonRelease
                    and event.button() == Qt.MouseButton.LeftButton
                    and self._draw_drag_active
                ):
                    scene_pos = self.mapToScene(event.position().toPoint())
                    point = self._scene_pos_to_image_point(scene_pos, clip=True)
                    if point is not None:
                        self._set_area_selection_from_points(
                            self._draw_mode,
                            self._draw_start,
                            point,
                        )
                    self._selection_type = self._draw_mode
                    self._draw_drag_active = False
                    self._draw_mode = None
                    self._on_area_selection_changed()
                    return True
            # Shift-drag draws the rectangle ROI; Shift-click outside every
            # area selection removes them. Plain drag stays the marquee.
            if (
                etype == QEvent.Type.MouseButtonPress
                and event.button() == Qt.MouseButton.LeftButton
                and bool(
                    event.modifiers()
                    & Qt.KeyboardModifier.ShiftModifier
                )
            ):
                scene_pos = self.mapToScene(event.position().toPoint())
                if self._measurement_target_at_scene_position(scene_pos):
                    # Let the TargetItem own this drag. The paired-target
                    # handler moves both cursors while Shift is held.
                    return False
                start = self._scene_pos_to_image_point(scene_pos, clip=True)
                if start is None:
                    return False
                self._roi_drag_active = True
                self._roi_drag_moved = False
                self._roi_drag_start = start
                self._roi_drag_scene_pos = scene_pos
                self._roi_drag_press_viewport = QPointF(event.position())
                return True
            if etype == QEvent.Type.MouseMove and self._roi_drag_active:
                delta = QPointF(event.position()) - self._roi_drag_press_viewport
                if (
                    not self._roi_drag_moved
                    and float(np.hypot(delta.x(), delta.y()))
                    >= QApplication.startDragDistance()
                ):
                    self._roi_drag_moved = True
                    self.clear_area_selection()
                if self._roi_drag_moved:
                    scene_pos = self.mapToScene(event.position().toPoint())
                    end = self._scene_pos_to_image_point(scene_pos, clip=True)
                    if end is not None:
                        self._set_rectangular_roi_from_points(
                            self._roi_drag_start, end
                        )
                return True
            if (
                etype == QEvent.Type.MouseButtonRelease
                and self._roi_drag_active
                and event.button() == Qt.MouseButton.LeftButton
            ):
                scene_pos = self.mapToScene(event.position().toPoint())
                end = self._scene_pos_to_image_point(scene_pos, clip=True)
                if self._roi_drag_moved and end is not None:
                    self._set_rectangular_roi_from_points(self._roi_drag_start, end)
                elif not self._roi_drag_moved and not self._inside_area_selection(
                    self._roi_drag_scene_pos
                ):
                    self.remove_area_selection()
                self._roi_drag_active = False
                self._roi_drag_moved = False
                return True
        if watched is self.viewport() and self._line_draw_mode and self.current_image is not None:
            etype = event.type()
            if etype == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
                scene_pos = self.mapToScene(event.position().toPoint())
                start = self._scene_pos_to_image_point(scene_pos, clip=False)
                if start is None:
                    return False
                self._line_start = start
                self._line_drag_active = True
                self._set_line_roi_points(start, start)
                self.line_roi.show()
                self._emit_line_profile_changed()
                return True
            if etype == QEvent.Type.MouseMove and self._line_drag_active:
                scene_pos = self.mapToScene(event.position().toPoint())
                end = self._scene_pos_to_image_point(scene_pos, clip=False)
                if end is None:
                    return True
                self._set_line_roi_points(self._line_start, end)
                self._emit_line_profile_changed()
                return True
            if etype == QEvent.Type.MouseButtonRelease and self._line_drag_active and event.button() == Qt.MouseButton.LeftButton:
                scene_pos = self.mapToScene(event.position().toPoint())
                end = self._scene_pos_to_image_point(scene_pos, clip=False)
                if end is None:
                    end = self._line_start
                self._set_line_roi_points(self._line_start, end)
                self._line_drag_active = False
                self._line_draw_mode = False
                self._draw_mode = None
                self._line_profile_defined = True
                self._selection_type = "line"
                self._emit_line_profile_changed()
                self._emit_line_profile_finished()
                return True
        return super().eventFilter(watched, event)

    def clear_linked_cursor(self) -> None:
        was_active = self._shift_mouse_active
        self._shift_mouse_active = False
        if was_active:
            self.signals.linked_cursor_cleared.emit()

    def _set_rectangular_roi_from_points(
        self,
        start: QPointF,
        end: QPointF,
    ) -> None:
        x0, x1 = sorted((float(start.x()), float(end.x())))
        y0, y1 = sorted((float(start.y()), float(end.y())))
        if x1 <= x0 or y1 <= y0:
            return
        self.roi.setPos([x0, y0])
        self.roi.setSize([x1 - x0, y1 - y0])
        if not self.roi.isVisible():
            self.roi.show()
        self._selection_type = "rectangle"
        self._emit_roi_changed()

    def _set_area_selection_from_points(
        self,
        mode: str,
        start: QPointF,
        end: QPointF,
    ) -> None:
        x0, x1 = sorted((float(start.x()), float(end.x())))
        y0, y1 = sorted((float(start.y()), float(end.y())))
        if mode == "circle":
            side = max(
                abs(float(end.x()) - float(start.x())),
                abs(float(end.y()) - float(start.y())),
            )
            x_end = float(start.x()) + (
                side if float(end.x()) >= float(start.x()) else -side
            )
            y_end = float(start.y()) + (
                side if float(end.y()) >= float(start.y()) else -side
            )
            x0, x1 = sorted((float(start.x()), x_end))
            y0, y1 = sorted((float(start.y()), y_end))
        width = max(x1 - x0, np.finfo(float).eps)
        height = max(y1 - y0, np.finfo(float).eps)
        target = self.roi if mode == "rectangle" else self.ellipse_roi
        target.setPos(x0, y0)
        target.setSize((width, height))
        target.show()

    def _update_polygon_preview(self) -> None:
        if not self._polygon_points:
            self.polygon_preview.hide()
            return
        x = [float(point.x()) for point in self._polygon_points]
        y = [float(point.y()) for point in self._polygon_points]
        self.polygon_preview.setData(x, y)
        self.polygon_preview.show()

    def _finish_polygon_selection(self) -> None:
        if len(self._polygon_points) < 3:
            return
        if self.polygon_roi is not None:
            self.plot.removeItem(self.polygon_roi)
        points = [
            (float(point.x()), float(point.y()))
            for point in self._polygon_points
        ]
        self.polygon_roi = pg.PolyLineROI(
            points,
            closed=True,
            pen=pg.mkPen("#00acc1", width=2),
            hoverPen=pg.mkPen("#ffffff", width=3),
            movable=True,
        )
        self.polygon_roi.setZValue(20)
        self.polygon_roi.sigRegionChanged.connect(
            self._on_area_selection_changed
        )
        self._make_selection_clickable(self.polygon_roi)
        self.plot.addItem(self.polygon_roi)
        self.polygon_preview.hide()
        self._polygon_points.clear()
        self._selection_type = "polygon"
        self._draw_mode = None
        self._on_area_selection_changed()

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

    def _scene_pos_to_image_point(self, scene_pos, clip: bool) -> QPointF | None:
        if self.current_image is None or self.x_coords.size == 0 or self.y_coords.size == 0:
            return None
        view_pos = self.plot.vb.mapSceneToView(scene_pos)
        x = float(view_pos.x())
        y = float(view_pos.y())
        x_min, x_max = float(self.x_coords.min()), float(self.x_coords.max())
        y_min, y_max = float(self.y_coords.min()), float(self.y_coords.max())
        if clip:
            x = min(max(x, x_min), x_max)
            y = min(max(y, y_min), y_max)
        return QPointF(x, y)

    def _coord_to_nearest_index(self, axis_vals: np.ndarray, value: float) -> int:
        return int(np.argmin(np.abs(axis_vals - value)))

    def _emit_roi_changed(self) -> None:
        if not self.roi.isVisible():
            return
        x, y, w, h = self.get_roi_bounds()
        self.signals.roi_changed.emit(x, y, w, h)

    def _set_crosshair_components(self, x: float, y: float) -> None:
        self._syncing_crosshair = True
        try:
            self.vline.setPos(float(x))
            self.hline.setPos(float(y))
            self.crosshair_target.setPos(float(x), float(y))
        finally:
            self._syncing_crosshair = False
        self._crosshair_changed()

    def _crosshair_line_changed(self) -> None:
        if self._syncing_crosshair:
            return
        x = float(self.vline.value())
        y = float(self.hline.value())
        self._syncing_crosshair = True
        try:
            self.crosshair_target.setPos(x, y)
        finally:
            self._syncing_crosshair = False
        self._crosshair_changed()

    def _crosshair_target_changed(self) -> None:
        if self._syncing_crosshair:
            return
        point = self.crosshair_target.pos()
        x = float(point.x())
        y = float(point.y())
        self._syncing_crosshair = True
        try:
            self.vline.setPos(x)
            self.hline.setPos(y)
        finally:
            self._syncing_crosshair = False
        self._crosshair_changed()

    def _crosshair_changed(self) -> None:
        self.signals.crosshair_moved.emit(
            float(self.vline.value()),
            float(self.hline.value()),
        )

    def _emit_line_profile_changed(self) -> None:
        if not self.line_roi.isVisible():
            return
        self._update_line_profile_band()
        (x1, y1), (x2, y2) = self.get_line_profile_points()
        self.signals.line_profile_changed.emit(x1, y1, x2, y2)

    def _emit_line_profile_finished(self) -> None:
        if not self.line_roi.isVisible():
            return
        self._line_profile_defined = True
        self._update_line_profile_band()
        (x1, y1), (x2, y2) = self.get_line_profile_points()
        self.signals.line_profile_finished.emit(x1, y1, x2, y2)

    def _on_line_roi_changed(self) -> None:
        if self.line_roi.isVisible() and not self._line_drag_active:
            self._emit_line_profile_changed()

    def _on_line_roi_change_finished(self) -> None:
        if self.line_roi.isVisible() and not self._line_drag_active:
            self._line_profile_defined = True
            self._emit_line_profile_finished()

    def _mouse_moved(self, evt) -> None:
        pos = evt[0]
        vb = self.plot.vb
        mouse_point = vb.mapSceneToView(pos)
        x = float(mouse_point.x())
        y = float(mouse_point.y())
        value = np.nan
        if self.current_image is not None and self.x_coords.size > 0 and self.y_coords.size > 0:
            iy = self._coord_to_nearest_index(self.y_coords, y)
            ix = self._coord_to_nearest_index(self.x_coords, x)
            if 0 <= iy < self.current_image.shape[0] and 0 <= ix < self.current_image.shape[1]:
                value = float(self.current_image[iy, ix])
        self.signals.mouse_moved.emit(x, y, value)
        if self._shift_mouse_active or (
            QApplication.keyboardModifiers()
            & Qt.KeyboardModifier.ShiftModifier
        ):
            self.signals.linked_cursor_moved.emit(x, y)

    def _mouse_clicked(self, event) -> None:
        pos = self.plot.vb.mapSceneToView(event.scenePos())
        x, y = float(pos.x()), float(pos.y())
        if event.double():
            self.signals.double_clicked.emit(x, y)
        elif event.button() == Qt.MouseButton.LeftButton:
            self.signals.left_clicked.emit(x, y)
        elif event.button() == Qt.MouseButton.RightButton:
            self.signals.right_clicked.emit(x, y)
