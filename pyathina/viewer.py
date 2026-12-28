from __future__ import annotations

from typing import Tuple

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QEvent, QObject, QPointF, QRectF, Qt
from PyQt6.QtGui import QAction, QBrush, QColor, QImage, QPainter, QPen, QPicture, QPolygonF, QTransform
from PyQt6.QtWidgets import (
    QApplication,
    QGraphicsPolygonItem,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QWidget,
)

from pyathina import complex_data
from pyathina.analysis import area_mask
from pyathina.drawing import (
    LINE_END_COLORS,
    PROFILE_KIND,
    TAG_ANCHORS as _TAG_ANCHORS,
    DrawingLayer,
    above_drawing,
    normalize_record,
    rect_area as _area,
)
from pyathina.graph_axis import LookAxis
from pyathina.graph_look import ImageLook
from pyathina.plot_marquee import install_marquee
from pyathina.icons import set_icon
# The edges of the pixels along an axis, one more than there are centres. The
# image windows and most tool windows draw their images with it, and Particle
# analysis measures areas with it.
from pyathina.models import _coord_edges, _rounded_span, even_grid, is_uneven, nearest_pixel
from pyathina.qt_signals import signals_blocked
from pyathina.theme import apply_plot_theme, button_style, set_button_role
from pyathina.toolbar import ToolButton
from pyathina.ui_features import FlowLayout
from pyathina.formatting import compact_number, parse_finite, parse_finite_range

HISTOGRAM_LEVEL_DIGITS = 6
HISTOGRAM_LEVEL_FIELD_WIDTH = 90  # room for e.g. -0.0279693
LINE_START_COLOR, LINE_END_COLOR = LINE_END_COLORS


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


def is_on_histogram(histogram: pg.HistogramLUTItem, scene_pos: QPointF) -> bool:
    """Whether a press there is for the contrast, not for a tool that waits
    for the image. One on the axes is for the tool: it reaches the edge."""
    return (
        histogram.isVisible()
        and histogram.sceneBoundingRect().contains(scene_pos)
    )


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
        "Show or hide the image histogram, color map, and low/high "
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
        # The Mac's own buttons are taller than the row: it cut them off.
        set_button_role(button, "neutral", **HISTOGRAM_TOGGLE_METRICS)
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


def typed_levels(edit_low, edit_high, shown) -> tuple[float, float] | None:
    """The levels typed into the two fields, None while they make no range:
    a low level above the present high one stays in its field until the high
    one is typed too. What is no number gives way to the level ``shown``."""
    edits = (edit_low, edit_high)
    unreadable = [edit for edit in edits if parse_finite(edit.text()) is None]
    if unreadable and shown is not None:
        texts = [compact_number(float(level), HISTOGRAM_LEVEL_DIGITS) for level in shown]
        for edit, text in zip(edits, texts):
            if edit in unreadable:
                edit.setText(text)
                edit.setCursorPosition(0)
        if [edit.text() for edit in edits] == texts:
            return None  # nothing typed is left
    return parse_finite_range(edit_low.text(), edit_high.text())


class HistogramLevelControls(QObject):
    """Linked low/high text fields for one or more HistogramLUTItems: of
    several, for the first one, and for all while ``together()`` is true."""

    def __init__(
        self,
        *histograms: pg.HistogramLUTItem,
        parent=None,
        on_apply=None,
        lock_widget=None,
        width: int = HISTOGRAM_LEVEL_FIELD_WIDTH,
        together=lambda: False,
    ) -> None:
        super().__init__(parent)
        self.histograms = tuple(histograms)
        self._together = together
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
            edit.editingFinished.connect(self._fields_left)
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

    def _addressed(self) -> tuple:
        """The histograms the fields stand for now."""
        return self.histograms if self._together() else self.histograms[:1]

    def _source_histogram(self, histogram=None):
        addressed = self._addressed()
        if histogram is not None:
            return histogram if histogram in addressed else None
        for candidate in addressed:
            if candidate.isVisible():
                return candidate
        return addressed[0] if addressed else None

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

    def _fields_left(self) -> None:
        # Also when only left: levels that were not typed stay as they are,
        # automatic where they were.
        if self.edit_low.isModified() or self.edit_high.isModified():
            self.apply_fields()

    def apply_fields(self) -> None:
        if self._syncing:
            return
        source = self._source_histogram()
        levels = typed_levels(
            self.edit_low, self.edit_high, source.getLevels() if source is not None else None
        )
        if levels is None:
            return
        low, high = levels
        self._syncing = True
        try:
            for histogram in self._addressed():
                histogram.setLevels(low, high)
            if callable(self._on_apply):
                self._on_apply(low, high)
        finally:
            self._syncing = False
        self.update_fields()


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


# Between levels further out no float holds the distance.
LARGEST_LEVEL = float(np.finfo(np.float64).max) / 4.0


def contrast_levels(finite: np.ndarray, *, mean_sigma: bool) -> tuple[float, float]:
    """The low and the high level for these finite values: µ ± 3σ, or the
    lowest and the highest. Finite and apart in any case: with Inf as a level
    the histogram paints itself for ever."""
    low = high = np.nan
    # A 32-bit σ is Inf from values of 1e20 on, a 64-bit one from 1e154 on:
    # files use such numbers for "no value".
    for dtype in (None, np.float64) if mean_sigma else ():
        with np.errstate(over="ignore", invalid="ignore"):
            mean = float(np.mean(finite, dtype=dtype))
            sigma = float(np.std(finite, dtype=dtype))
            low, high = mean - 3.0 * sigma, mean + 3.0 * sigma
        if np.isfinite(low) and np.isfinite(high):
            break
    else:
        low, high = float(np.min(finite)), float(np.max(finite))
    if high <= low:
        center = float(np.mean(finite))
        low, high = center - 0.5, center + 0.5
    low, high = (float(v) for v in np.clip((low, high), -LARGEST_LEVEL, LARGEST_LEVEL))
    if high <= low:  # one large value: ± 0.5 does not change it
        low, high = min(low, 0.0), max(high, 0.0)
    return low, high


class FiniteLevelsImageItem(pg.ImageItem):
    """An image whose automatic levels are those of its finite values. With
    one Inf among them (a division by zero) pyqtgraph took Inf for the upper
    level: the image was black, and its histogram painted itself for ever."""

    def quickMinMax(self, targetSize: int = 1_000_000) -> tuple[float, float]:
        low, high = super().quickMinMax(targetSize)
        # As Python numbers: beside one in single precision (as files load),
        # NumPy takes the largest level for Inf, and Inf passed.
        if abs(float(low)) <= LARGEST_LEVEL and abs(float(high)) <= LARGEST_LEVEL:
            return low, high
        values = np.asarray(self.image)
        values = values[np.isfinite(values)]
        if values.size == 0:
            return np.nan, np.nan
        return tuple(np.clip((values.min(), values.max()), -LARGEST_LEVEL, LARGEST_LEVEL))


def _enlarged(image: QImage, columns: np.ndarray, rows: np.ndarray) -> QImage:
    """The picture of these columns and rows of ``image``, each as often as it
    is named, in the format of ``image``. (QImage.scaled adds up a rounded
    step: along a picture of many dots, above all one with a color table, the
    pixels came to stand beside their place.)"""
    if image.depth() < 8:
        image = image.convertToFormat(QImage.Format.Format_ARGB32)
    size = image.depth() // 8
    bits = image.constBits()
    bits.setsize(image.sizeInBytes())
    lines = np.frombuffer(bits, dtype=np.uint8).reshape(image.height(), image.bytesPerLine())
    pixels = np.ascontiguousarray(lines[:, : image.width() * size]).view(f"V{size}")
    # (Both at once: the rows first would be as wide as the whole picture.)
    pixels = np.ascontiguousarray(pixels[np.ix_(rows, columns)])
    large = QImage(pixels.data, len(columns), len(rows), len(columns) * size, image.format()).copy()
    large.setColorTable(image.colorTable())
    return large


class VisibleHistogramImageItem(FiniteLevelsImageItem):
    """Display one image while allowing its histogram to use a visible crop."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._histogram_image: np.ndarray | None = None
        self._export_pixel_scale: int | None = None
        self._export_painting = None  # see set_export_painting
        # The complex Colour view: each pixel's hue (RGB, 0…1), lit by the
        # image (the magnitude) between the levels; None draws as usual.
        self._hue_rgb: np.ndarray | None = None
        # Which pixels to paint, for an uneven axis (set_axes), and the shape
        # of the image that they belong to.
        self._grid: tuple[np.ndarray, ...] | None = None
        self._grid_shape: tuple[int, ...] = ()

    def set_axes(self, x_coords: np.ndarray, y_coords: np.ndarray) -> None:
        """Paint the image's pixels at their places on these axes. Qt paints
        even rows and columns: with energies in finer steps at an edge, every
        layer of a plane profile stood beside its energy."""
        self._grid = None
        if np.shape(self.image) == (len(y_coords), len(x_coords)) and (
            is_uneven(x_coords) or is_uneven(y_coords)
        ):
            self._grid = np.ix_(even_grid(y_coords), even_grid(x_coords))
            self._grid_shape = np.shape(self.image)
        self._renderRequired = True
        self.update()

    def set_hue(self, hue: np.ndarray | None) -> None:
        """Draw the image in colour: ``hue`` (rows × columns × 3, from
        complex_data.hue_rgb) times the brightness of each value between the
        levels, so the histogram, its levels, Auto and µ±3σ act on the
        brightness. None goes back to the colour table."""
        self._hue_rgb = None if hue is None else np.asarray(hue, dtype=np.float32)
        self._renderRequired = True
        self.update()

    def render(self):  # noqa: D401 (pyqtgraph API)
        grid, hue, image = self._grid, self._hue_rgb, self.image
        if grid is None or np.shape(image) != self._grid_shape:
            # Also an emptied window, or another image before its axes.
            self._render()
            return
        # For the painting only: all others read the pixels themselves.
        self.image = image[grid]
        if hue is not None and hue.shape[:2] == image.shape:
            self._hue_rgb = hue[grid]
        try:
            self._render()
        finally:
            self.image, self._hue_rgb = image, hue

    def _render(self) -> None:
        hue = self._hue_rgb
        image = self.image
        if (
            hue is None
            or image is None
            or np.ndim(image) != 2
            or hue.shape[:2] != np.shape(image)
        ):
            super().render()
            return
        self._unrenderable = True
        levels = self.levels
        try:
            low, high = (float(value) for value in np.asarray(levels).ravel()[:2])
        except (TypeError, ValueError):
            low, high = float(np.nanmin(image)), float(np.nanmax(image))
        rgba = complex_data.colour_rgba(hue, image, low, high)
        if self.axisOrder == "col-major":
            rgba = rgba.swapaxes(0, 1)
        rgba = np.ascontiguousarray(rgba)
        rows, columns = rgba.shape[:2]
        self.qimage = QImage(
            rgba.data, columns, rows, 4 * columns, QImage.Format.Format_RGBA8888
        ).copy()
        self._renderRequired = False
        self._unrenderable = False

    def set_export_pixel_scale(self, scale: int | None) -> None:
        """Paint only the pixels in view, each enlarged ``scale`` times
        without smoothing (a PDF or SVG export: viewers that smooth pictures
        then still show sharp pixels); None paints as usual."""
        self._export_pixel_scale = None if scale is None else max(1, int(scale))
        self.update()

    def set_export_painting(self, paint) -> None:
        """For a figure: ``paint(painter, image, place, area)`` paints the
        pixels (``image``, all of it at ``place``, of which ``area`` is in
        sight); None: as usual."""
        self._export_painting = paint
        self.update()

    def paint(self, painter, *args) -> None:
        if self._export_painting is not None and self.image is not None:
            if self._renderRequired:
                self.render()
            if self._unrenderable or self.qimage is None:
                return
            view = self.getViewBox()
            whole = self.boundingRect()
            seen = whole if view is None else self.mapRectFromView(view.viewRect()).normalized()
            self._export_painting(painter, self.qimage, whole, seen)
            return
        scale = self._export_pixel_scale
        if scale is None or self.image is None or self.autoDownsample:
            super().paint(painter, *args)
            return
        if self._renderRequired:
            self.render()
            if self._unrenderable:
                return
        image = self.qimage
        if image is None or image.isNull():
            return
        area = QRectF(0.0, 0.0, float(image.width()), float(image.height()))
        # Painted points per pixel: 1, or more on an uneven axis (set_axes).
        points = QTransform.fromScale(
            image.width() / self.width(), image.height() / self.height()
        )
        view = self.getViewBox()
        if view is not None:
            area = area.intersected(
                points.mapRect(self.mapRectFromView(view.viewRect()).normalized())
            )
        left = max(0, int(np.floor(area.left())))
        top = max(0, int(np.floor(area.top())))
        right = min(image.width(), int(np.ceil(area.right())))
        bottom = min(image.height(), int(np.ceil(area.bottom())))
        if right <= left or bottom <= top:
            return
        columns, rows = right - left, bottom - top
        # Only what is in view, to the enlarged pixel: SVG files have no
        # clipping, so pixels cut by the edge of the plot would stick out.
        x0 = int(round((area.left() - left) * scale))
        y0 = int(round((area.top() - top) * scale))
        x1 = max(x0 + 1, int(round((area.right() - left) * scale)))
        y1 = max(y0 + 1, int(round((area.bottom() - top) * scale)))
        pixels = _enlarged(
            image,
            left + np.minimum(np.arange(x0, x1) // scale, columns - 1),
            top + np.minimum(np.arange(y0, y1) // scale, rows - 1),
        )
        target = QRectF(
            left + x0 / scale,
            top + y0 / scale,
            (x1 - x0) / scale,
            (y1 - y0) / scale,
        )
        if self.paintMode is not None:
            painter.setCompositionMode(self.paintMode)
        # In the picture's own pixels: macOS's own SVG reader neither stretches
        # a picture nor places one less than a unit high. Of one with an uneven
        # axis (more points a pixel along it) it showed another part.
        place = points.inverted()[0].mapRect(target)
        painter.save()
        painter.translate(place.topLeft())
        painter.scale(place.width() / pixels.width(), place.height() / pixels.height())
        painter.drawImage(0, 0, pixels)
        painter.restore()
        if self.border is not None:
            painter.setPen(self.border)
            painter.drawRect(self.boundingRect())

    def set_histogram_image(self, image: np.ndarray | None) -> None:
        self._histogram_image = (
            None if image is None else np.asarray(image)
        )

    def getHistogram(self, *args, **kwargs):
        displayed_image = self.image
        values = displayed_image if self._histogram_image is None else self._histogram_image
        if values is not None and values.dtype.kind == "f":
            infinite = np.isinf(values)
            if infinite.any():  # the bins reached to Inf: all counts were 0
                values = np.where(infinite, np.nan, values)
        # The image shows without a histogram where no float holds the range,
        # as from -1.8e308 to 1.8e308 (both used for "no value").
        self.image = values
        try:
            bins, counts = super().getHistogram(*args, **kwargs)
        except ValueError:
            return None, None
        finally:
            self.image = displayed_image
        if bins is not None and np.size(bins) and np.max(np.abs(bins)) > LARGEST_LEVEL:
            return None, None
        return bins, counts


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


class ImageAxisItem(pg.AxisItem):
    """An axis of an image plot, its line on the edge of the plot area, as
    in Igor's image plots (no axis standoff): the image reaches the axis.

    pyqtgraph draws the line one screen pixel outside the plot area. Copy
    paints the window 2 to 5 times larger with lines that stay one pixel
    wide, so that pixel became a white strip between the axes and the image.
    On the edge, the line covers it at any scale.
    """

    # What the plot was asked to show and how, and whether the numbers got less
    # room since (_updateMaxTextSize).
    _asked: tuple | None = None
    _narrowed = False

    def _updateMaxTextSize(self, x):
        """The numbers beside an image take the room they need, as in
        pyqtgraph, but get narrower only once for one view and plot size.

        With square pixels the room decides the range the plot shows. At some
        sizes narrow numbers (0 to 4) made the plot wider and its range
        shorter, whose numbers were wide (4.5) and made the plot narrower
        again, and so on: it was painted hundreds of times a second, without
        end. Now the axis stays wide there."""
        view, plot = self.linkedView(), self.parentItem()
        asked = (
            str(view.state["targetRange"]) if view is not None else "",
            (plot.size().width(), plot.size().height()) if plot is not None else None,
            str(self.style["tickFont"] and self.style["tickFont"].toString()),
            str(getattr(self, "own", "")),
        )
        if asked != self._asked:
            self._asked, self._narrowed = asked, False
        room = self.textWidth
        if x < room and self._narrowed:
            return
        super()._updateMaxTextSize(x)
        self._narrowed = self._narrowed or self.textWidth < room

    def generateDrawSpecs(self, p):
        specs = super().generateDrawSpecs(p)
        if specs is None:
            return None
        (pen, _start, _end), ticks, texts = specs
        # From corner to corner of the plot area (pyqtgraph adds a pixel at
        # each end, which would stick out past the other axis).
        bounds = self.mapRectFromParent(self.geometry())
        if self.orientation == "left":
            start, end = bounds.topRight(), bounds.bottomRight()
        elif self.orientation == "right":
            start, end = bounds.topLeft(), bounds.bottomLeft()
        elif self.orientation == "top":
            start, end = bounds.bottomLeft(), bounds.bottomRight()
        else:
            start, end = bounds.topLeft(), bounds.topRight()
        return (pen, pg.Point(start), pg.Point(end)), ticks, texts


class LookImageAxis(LookAxis, ImageAxisItem):
    """One that can have a look of its own (:class:`pyathina.graph_look.ImageLook`)."""

    TICK_INSIDE = 5  # (they lie on the image)


def image_axis_items(*sides: str, **axes) -> dict:
    """Axes for a plot of an image (``axisItems`` of a PlotItem, PlotWidget
    or addPlot): an ImageAxisItem on each side named, and the axes given.
    pyqtgraph shows every axis it is given, so name only those shown."""
    items = {side: ImageAxisItem(side) for side in sides}
    items.update(axes)
    return items


class _TopAxisItem(LookImageAxis):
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

        self.plot = _ImagePlotItem(
            axisItems={"left": LookImageAxis("left"), "top": _TopAxisItem("top")}
        )
        self.addItem(self.plot)
        self.plot.setAspectLocked(False)
        self.plot.invertY(True)
        put_x_axis_on_top(self.plot)
        self.plot.setLabel("left", "y")
        self.plot.setLabel("top", "x")
        self.look: ImageLook | None = None  # of the axes, where the window lets the user set it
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
        self._layer_wheel_callback = None
        self._layer_wheel_enabled = False
        self.plot.vb.sigRangeChanged.connect(self._place_analysis_tags)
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
        # Text, shapes, scale bars and color wheels drawn over the image
        # (pyathina.drawing). They take the mouse and keys only while the
        # drawing tools are open for this window; then ⌘A selects them all,
        # ⌘Z / ⇧⌘Z undo and redo. Color wheels show the image's colormap.
        self.drawing_layer = DrawingLayer(self.plot.vb, parent=self)
        self.drawing_layer.set_color_source(self.hist)
        self.drawing_layer.image_rect = lambda: (
            self._image_rect() if self.current_image is not None else None
        )
        self.drawing_layer.active_changed.connect(self._drawing_active_changed)
        # The measuring targets stay above drawn objects; the ROIs too, but
        # for while the drawing tools are open (see _place_rois).
        for item in (
            *self.measurement_targets,
            self.measurement_line,
            self.measurement_angle_lines,
            self.xps_trace_marker,
        ):
            above_drawing(self.plot.vb, item)
        self._place_rois()
        self.marquee.shortcut_handler = self._drawing_shortcut
        # A change of the drawing made without its tools (replace_drawing):
        # (undo or redo, its step, where the view history stood).
        self._outside_step: tuple[str, list, object] | None = None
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

    # ------------------------------------------------------------ drawing
    def _place_rois(self) -> None:
        """The ROIs and the line show above drawn objects, so a filled shape
        does not hide them; while the drawing tools are open they go under
        the drawn objects, which then have the mouse."""
        items = [self.roi, self.line_roi, self.ellipse_roi, self.point_selection]
        if self.polygon_roi is not None:
            items.append(self.polygon_roi)
        under = self.drawing_layer.is_active()
        for item in items:
            if under:
                if item.parentItem() is not self.plot.vb.childGroup:
                    item.setParentItem(self.plot.vb.childGroup)
            else:
                above_drawing(self.plot.vb, item)

    def _drawing_active_changed(self, active: bool) -> None:
        """One mouse mode at a time: opening the drawing tools stops an
        unfinished ROI or line-profile drawing and the marquee."""
        self._place_rois()
        if not active:
            return
        armed = self._draw_mode is not None or self._line_draw_mode
        self._draw_mode = None
        self._draw_drag_active = False
        self._line_draw_mode = False
        self._line_drag_active = False
        self._roi_drag_active = False
        self._roi_drag_moved = False
        self._polygon_points.clear()
        self.polygon_preview.hide()
        self.marquee.clear_marquee()
        self.clear_linked_cursor()
        if armed:
            self.signals.drawing_stopped.emit()

    def _stop_drawing_layer(self) -> None:
        """An ROI, line-profile or measurement tool takes the mouse."""
        layer = getattr(self, "drawing_layer", None)
        if layer is not None:
            layer.set_active(False)

    def replace_drawing(self, records) -> None:
        """Change the drawing without its tools (Arrow map > Copy to drawing
        layer): while this is the image's last step, ⌘Z takes it back
        without them too."""
        layer = self.drawing_layer
        before = layer.next_step("undo")
        layer.replace_records(records)
        if layer.next_step("undo") is not before:
            self._note_outside_step("undo")

    def _note_outside_step(self, command: str) -> None:
        self._outside_step = (
            command, self.drawing_layer.next_step(command), self.marquee.history_mark()
        )

    def can_step_drawing(self, command: str) -> bool:
        """Whether "undo" or "redo" acts on such a change: nothing was drawn
        and the view did not change since (or went back again)."""
        if self._outside_step is None:
            return False
        kind, step, view = self._outside_step
        return (
            kind == command
            and step is not None
            and self.drawing_layer.next_step(command) is step
            and view == self.marquee.history_mark()
        )

    def step_drawing(self, command: str) -> None:
        if self.can_step_drawing(command):
            getattr(self.drawing_layer, command)()
            self._note_outside_step("redo" if command == "undo" else "undo")

    def _drawing_shortcut(self, command: str, run: bool) -> bool:
        """⌘A, ⌘Z and ⇧⌘Z while the drawing tools are open here; ⌘Z and
        ⇧⌘Z also for a change made without them."""
        layer = self.drawing_layer
        if not layer.is_active():
            step = {"back": "undo", "redo": "redo"}.get(command, "")
            if not self.can_step_drawing(step):
                return False
            if run:
                self.step_drawing(step)
            return True
        if run:
            if command == "autoscale":
                layer.select_all()
            elif command == "back":
                layer.undo()
            elif command == "redo":
                layer.redo()
        return command in {"autoscale", "back", "redo"}

    def set_measurement_changed_callback(self, callback) -> None:
        self._measurement_changed_callback = callback

    def show_measurement(self, mode: str) -> None:
        self._measurement_mode = (
            "angle" if str(mode).casefold() == "angle" else "distance"
        )
        if self.current_image is None:
            return
        self._stop_drawing_layer()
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

    def remap_measurement(self, map_x, map_y) -> None:
        """New x and y coordinates on the same pixels (Set scaling): the
        Measure cursors stay where they were on the image."""
        if len(self._measurement_raw_positions) == 3:
            self._measurement_raw_positions = [
                (map_x(x), map_y(y)) for x, y in self._measurement_raw_positions
            ]
        if len(self._measurement_last_positions) == 3:
            self._measurement_last_positions = [
                (map_x(x), map_y(y)) for x, y in self._measurement_last_positions
            ]
        self._update_measurement_visuals()

    def remap_selections(self, map_x, map_y) -> None:
        """New x and y coordinates on the same pixels (Set scaling): the
        areas, the line, the XPS markers, the crosshair, the marquee and the
        views to go back to stay where they were on the image, hidden ones
        too."""
        self.marquee.remap(map_x, map_y)
        for roi in (self.roi, self.ellipse_roi):
            (x, y), (width, height) = roi.pos(), roi.size()
            x0, x1 = sorted((map_x(x), map_x(x + width)))
            y0, y1 = sorted((map_y(y), map_y(y + height)))
            self._place_area(roi, x0, y0, x1 - x0, y1 - y0)

        def corners(roi) -> list:
            # Where they are seen: Option-drag turns a line or a polygon, and
            # their own points stay as they were.
            places = [roi.mapToParent(handle.pos()) for handle in roi.getHandles()]
            return [(map_x(place.x()), map_y(place.y())) for place in places]

        if self.polygon_roi is not None:
            state = self.polygon_roi.saveState()
            state.update(points=corners(self.polygon_roi), pos=(0.0, 0.0), size=(1.0, 1.0), angle=0.0)
            # It puts its corners one by one and tells of each: the profiles
            # were measured in a polygon of none yet.
            with signals_blocked(self.polygon_roi):
                self.polygon_roi.setState(state)
            self.polygon_roi.sigRegionChanged.emit(self.polygon_roi)
        self._set_line_roi_points(*(QPointF(*point) for point in corners(self.line_roi)[:2]))
        for target in (self.point_selection, *self._xps_marker_targets):
            point = target.pos()
            target.setPos(map_x(point.x()), map_y(point.y()))
        x, y = self.get_crosshair_position()
        self._set_crosshair_components(map_x(x), map_y(y))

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
            # (In this order a level or upright line stays exactly so: it
            # alone has a distance where x and y have unlike units.)
            self._measurement_raw_positions[other_index] = (
                new_x + (other_x - old_x),
                new_y + (other_y - old_y),
            )
            points = self.measurement_points()
        self._measurement_last_positions = points
        self._update_measurement_visuals()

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
            corners = self._line_band_corners(start, end, width_px)
            if corners is not None:
                band = QGraphicsPolygonItem(
                    QPolygonF([QPointF(x, y) for x, y in corners]),
                    self.plot.vb.childGroup,
                )
                band_color = QColor(str(color))
                band_color.setAlpha(55)
                band.setBrush(QBrush(band_color))
                band.setPen(QPen(Qt.PenStyle.NoPen))
                items.append(band)
            label_position = start
            items.extend((line, start_endpoint, end_endpoint))
            for marker in self._xps_markers(xps_scale, width_px):
                (x0, y0), (x1, y1) = marker["segment"]
                marker_line = pg.PlotDataItem(
                    [x0, x1],
                    [y0, y1],
                    pen=pg.mkPen(marker["color"], width=4.0),
                )
                marker_text = pg.TextItem(
                    marker["label"],
                    color=marker["color"],
                    anchor=(0.0, 1.0),
                    fill=pg.mkBrush(255, 255, 255, 210),
                    border=pg.mkPen(marker["color"], width=1),
                )
                marker_text.setPos(*marker["point"])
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

    def _line_band_corners(
        self, start, end, width_px: int
    ) -> list[tuple[float, float]] | None:
        """The corners of the band ``width_px`` image pixels wide along a
        line (data coordinates); None for a line without length."""
        def pixel(point) -> np.ndarray:
            return np.array([
                self._coord_to_pixel_float(
                    self.x_coords, float(point[0]), extrapolate=True
                ),
                self._coord_to_pixel_float(
                    self.y_coords, float(point[1]), extrapolate=True
                ),
            ], dtype=np.float64)

        start_px, end_px = pixel(start), pixel(end)
        delta_px = end_px - start_px
        length_px = float(np.hypot(*delta_px))
        if length_px <= 1e-12:
            return None
        perpendicular = np.array([-delta_px[1], delta_px[0]]) / length_px
        offset = perpendicular * (0.5 * width_px)
        corners = (
            start_px + offset, end_px + offset, end_px - offset, start_px - offset
        )
        return [
            (
                self._pixel_to_coord_float(self.x_coords, corner[0]),
                self._pixel_to_coord_float(self.y_coords, corner[1]),
            )
            for corner in corners
        ]

    def _xps_markers(self, xps_scale, width_px: int) -> list[dict]:
        """Low KE, STV and High KE of an XPS line: label, color, point and
        a short line across (data coordinates)."""
        if not isinstance(xps_scale, dict):
            return []
        try:
            low = tuple(float(v) for v in xps_scale["low_ke_physical"])[:2]
            high = tuple(float(v) for v in xps_scale["high_ke_physical"])[:2]
        except (KeyError, TypeError, ValueError):
            return []
        if len(low) < 2 or len(high) < 2:
            return []
        middle = (0.5 * (low[0] + high[0]), 0.5 * (low[1] + high[1]))
        markers = []
        for label, color, point in (
            ("Low KE", "#1976d2", low),
            ("STV", "#2e7d32", middle),
            ("High KE", "#d32f2f", high),
        ):
            xs, ys = self._xps_reference_segment(
                point, low, high, width_px=width_px
            )
            markers.append({
                "label": label,
                "color": color,
                "point": [float(point[0]), float(point[1])],
                "segment": [[xs[0], ys[0]], [xs[-1], ys[-1]]],
            })
        return markers

    def profile_mark_record(
        self, mark_id: str, geometry: dict, **fields
    ) -> dict | None:
        """A saved profile's mark as a drawing record (kind "profile", see
        pyathina.drawing): its region, point or line where it was measured,
        a line's band and XPS energies worked out on this image. ``fields``
        are the record's source, text, default_text, style and hidden. None
        when the geometry cannot be drawn."""
        if not isinstance(geometry, dict):
            return None
        kind = str(geometry.get("type", ""))
        extra: dict = {}
        try:
            if kind == "rectangular_roi":
                x, y, width, height = (float(v) for v in geometry["physical"])
                shape, points = "rectangle", [[x, y], [x + width, y + height]]
            elif kind in ("circle", "ellipse"):
                x, y, width, height = (float(v) for v in geometry["bounds"])
                shape, points = "ellipse", [[x, y], [x + width, y + height]]
            elif kind == "polygon":
                shape = "polygon"
                points = [
                    [float(p[0]), float(p[1])] for p in geometry.get("points", [])
                ]
            elif kind == "point":
                x, y = (float(v) for v in geometry["point"][:2])
                shape, points = "point", [[x, y]]
            elif kind == "line_roi":
                start = [float(v) for v in geometry["start_physical"][:2]]
                end = [float(v) for v in geometry["end_physical"][:2]]
                shape, points = "line", [start, end]
                width_px = max(1, int(geometry.get("width_px", 1)))
                corners = self._line_band_corners(start, end, width_px)
                if corners is not None:
                    extra["band"] = [list(corner) for corner in corners]
                extra["ends"] = [LINE_START_COLOR, LINE_END_COLOR]
                markers = self._xps_markers(geometry.get("xps_scale"), width_px)
                if markers:
                    extra["xps"] = markers
            else:
                return None
        except (KeyError, TypeError, ValueError, IndexError):
            return None
        return normalize_record({
            **fields,
            **extra,
            "id": str(mark_id),
            "kind": PROFILE_KIND,
            "pin": "image",
            "shape": shape,
            "points": points,
        })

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
        # A view of the whole image follows an image that changes its extent
        # (rotated, cropped, chunks removed); a zoomed view stays, unless
        # none of the image is left in it: the window was empty then.
        previous_rect = None if first_image else self._image_rect()
        showed_whole = not first_image and self.shows_whole()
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
        self.image_item.set_axes(self.x_coords, self.y_coords)
        labels = axis_labels or {}
        self.plot.setLabel("top", labels.get("x", "x"))
        self.plot.setLabel("left", labels.get("y", "y"))
        if self.look is not None:
            self.look.image_changed()
        self._update_line_profile_band()
        if reset_view is True or (reset_view is None and first_image):
            self.fit_image_tight()
        elif rect != previous_rect and (showed_whole or not self.visible_image_data().size):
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
        if self.look is not None:
            self.look.put_ranges()

    def make_look(self, window) -> None:
        """Let the user set how the axes look (the Axis dialog)."""
        self.look = ImageLook(
            window, self.plot, self.fit_image_tight, self._image_rect, is_drawing=self.drawing_layer.is_active
        )
        self.look.begin()

    def shows_whole(self) -> bool:
        """Not zoomed: the whole image, or the typed ranges, are in view."""
        return self.zoomed_area() is None or self.look is not None and self.look.at_home()

    def settle_axis_sizes(self) -> None:
        """Give the axes their final size now instead of at the first paint,
        so that the plot area can be measured."""
        picture = QPicture()
        painter = QPainter(picture)
        try:
            for name in ("left", "top"):
                axis = self.plot.getAxis(name)
                if axis.isVisible():
                    painter.save()  # (each axis may have a text size of its own)
                    axis.generateDrawSpecs(painter)
                    painter.restore()
        finally:
            painter.end()
        self.ci.layout.activate()
        self.plot.layout.activate()

    def set_aspect_locked(self, locked: bool) -> None:
        """1:1 on or off. A zoomed view stays where it is (1:1 widens one
        axis around it, so the pixels come out square); a view of the whole
        image fits the image again."""
        zoomed = not self.shows_whole()
        self.plot.setAspectLocked(bool(locked), ratio=1.0)
        if not zoomed:
            self.fit_image_tight()

    def zoomed_area(self) -> QRectF | None:
        """The part of the image the view was zoomed to: the area the last
        zoom or pan asked for (not the margins 1:1 adds around it), within
        the image; None when that holds all of the image."""
        if self.current_image is None:
            return None
        image = self._image_rect().normalized()
        asked = self.plot.vb.targetRect().normalized()
        slack_x = 1e-6 * max(float(image.width()), 1e-12)
        slack_y = 1e-6 * max(float(image.height()), 1e-12)
        if (
            asked.left() <= image.left() + slack_x
            and asked.right() >= image.right() - slack_x
            and asked.top() <= image.top() + slack_y
            and asked.bottom() >= image.bottom() - slack_y
        ):
            return None
        area = asked.intersected(image)
        if not (area.width() > 0.0 and area.height() > 0.0):
            return None
        return area

    def tight_area(self) -> QRectF:
        """What Tight fits the window to: the area zoomed to, else the
        whole image."""
        area = self.zoomed_area()
        return area if area is not None else self._image_rect()

    def fit_tight(self) -> None:
        """Fit the view to tight_area(): the area zoomed to, or the whole
        image when the view is not zoomed into it."""
        if self.current_image is None:
            return
        area = self.zoomed_area()
        if area is None:
            self.fit_image_tight()
            return
        self.plot.vb.enableAutoRange(x=False, y=False)
        self.plot.vb.setRange(rect=area, padding=0.0, update=True, disableAutoRange=True)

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

    def cleanup_for_close(self) -> None:
        """Detach interactive graphics items before Qt destroys the scene."""
        self.drawing_layer.cleanup()
        self._layer_wheel_callback = None
        self._xps_trace_changed_callback = None
        self._measurement_changed_callback = None
        try:
            self.proxy.disconnect()
        except (AttributeError, RuntimeError, TypeError):
            pass
        try:
            self.plot.scene().sigMouseClicked.disconnect(self._mouse_clicked)
        except (RuntimeError, TypeError):
            pass
        for signal, slot in (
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

    def set_point_trace(self, source, dots) -> None:
        """Show the dots a profile graph's Point trace puts on this image
        (see pyathina.point_trace); [] removes ``source``'s dots."""
        from pyathina.point_trace import point_trace_marks

        point_trace_marks(self, self.plot).set_dots(source, dots)

    def point_trace_dots(self) -> list[tuple[float, float, str]]:
        marks = getattr(self, "_point_trace_marks", None)
        return [] if marks is None else marks.dots()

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
        low, high = _rounded_span(edges, low, high)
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

    @staticmethod
    def _is_on_target(targets, scene_pos) -> bool:
        """Return True only when the pointer is on one of ``targets`` shown."""
        for target in targets:
            if not target.isVisible():
                continue
            # What pyqtgraph lets a drag take: its lines and 2 pixels around
            # them. In the empty corners of a crosshair's box, 30 pixels
            # wide, neither the crosshair nor the tool had the drag.
            near = QRectF(scene_pos.x() - 2.0, scene_pos.y() - 2.0, 4.0, 4.0)
            if target.mapToScene(target.shape()).intersects(near):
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

    def _selection_clicked(self, selection, event) -> None:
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
        beside, kind, chosen = [], self._selection_type, []
        if selection is self.roi:
            # Use ROI put it beside a circle, whose Z-profile this menu gave
            # then: the area clicked is the one meant. The circle goes with a
            # choice only: a click to bring the window to the front took it.
            beside = [area for area in self._area_selection_items() if area is not self.roi]
        for area in beside:
            area.hide()
            self._selection_type = "rectangle"
        menu = self.build_roi_menu()
        menu.triggered.connect(chosen.append)
        menu.exec(screen)
        if beside and chosen:
            self._on_area_selection_changed()
        elif beside:
            for area in beside:
                area.show()
            self._selection_type = kind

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
        self._stop_drawing_layer()
        self._hide_drawing_selections()
        self._draw_mode = mode_key
        self._draw_drag_active = False
        self._polygon_points.clear()
        self.polygon_preview.hide()
        if mode_key == "line":
            self.start_line_profile_drawing()
        else:
            self.signals.drawing_started.emit()

    def drawing_mode(self) -> str | None:
        return self._draw_mode

    def active_selection_type(self) -> str | None:
        # Only the area tools ask: a line on the image hides no area.
        if (
            self.line_roi.isVisible()
            and self._line_profile_defined
            and not self.has_area_selection()
        ):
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
        self._line_profile_defined = False  # or the line comes back with the next profile
        self._draw_drag_active = False
        self._selection_type = None
        self._hide_drawing_selections()
        self.signals.roi_changed.emit(0.0, 0.0, 0.0, 0.0)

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
            if not self.line_roi.isVisible():
                # Hidden (Line ROI unticked, its plane profile closed): kept
                # to be shown again, no selection meanwhile.
                return None
            start, end = self.get_line_profile_points()
            return {"type": "line", "points": [list(start), list(end)]}
        if selection_type == "polygon" and self.polygon_roi is not None:
            self.plot.vb.updateMatrix()  # as get_line_profile_points
            points = []
            for _, scene_position in self.polygon_roi.getSceneHandlePositions():
                view_position = self.plot.vb.mapSceneToView(scene_position)
                points.append(
                    [float(view_position.x()), float(view_position.y())]
                )
            return {"type": "polygon", "points": points}
        return None

    def set_selection_geometry(self, geometry: dict) -> None:
        """Make an area that :meth:`selection_geometry` gave the selection,
        in place of the present one (a line stays)."""
        kind = geometry["type"]
        self.clear_area_selection()
        if kind == "polygon":
            self._polygon_points = [QPointF(x, y) for x, y in geometry["points"]]
            self._finish_polygon_selection()
            return
        if kind == "point":
            area = self.point_selection
            area.setPos(*geometry["point"])
        else:
            area = self.roi if kind == "rectangle" else self.ellipse_roi
            self._place_area(area, *geometry["bounds"])
        self._selection_type = kind
        area.show()
        self._on_area_selection_changed()

    @staticmethod
    def _place_area(area, x: float, y: float, width: float, height: float) -> None:
        # A size of a kept area can be negative: up to 1.51.0 that of Use ROI
        # was, on an axis that falls.
        x, y = min(x, x + width), min(y, y + height)
        # Never of size 0 (a click with the Circle tool, scaled since): an
        # ellipse divides by its size at every paint, an error box each time.
        least = np.finfo(float).eps
        size = (max(abs(width), least), max(abs(height), least))
        area.setState({"pos": (x, y), "size": size, "angle": 0.0})

    def selection_mask(self) -> np.ndarray:
        if self.current_image is None:
            return np.zeros((0, 0), dtype=bool)
        geometry = self.selection_geometry()
        empty = np.zeros(self.current_image.shape, dtype=bool)
        if geometry is None or geometry["type"] == "line":
            return empty
        try:
            mask = area_mask(geometry, self.x_coords, self.y_coords)
        except (KeyError, ValueError):
            return empty
        return mask if mask.shape == empty.shape else empty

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
            # The middle of what the window shows (kept on the image): the
            # image's middle is out of sight when zoomed in elsewhere.
            (x0, x1), (y0, y1) = self.plot.vb.viewRange()
            self.set_crosshair_position(0.5 * (x0 + x1), 0.5 * (y0 + y1))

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
        # A negative size (from the edges of an axis that falls) cannot be
        # changed with the corners: pyqtgraph lets none change its sign.
        self.roi.setPos([min(float(x), float(x + w)), min(float(y), float(y + h))])
        self.roi.setSize([abs(float(w)), abs(float(h))])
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
        self._stop_drawing_layer()
        self._hide_drawing_selections()
        self._draw_mode = "line"
        self._line_draw_mode = True
        self._line_drag_active = False
        self._line_profile_defined = False
        self.line_roi.hide()
        self.line_profile_band.hide()
        self._hide_line_endpoint_labels()
        self.signals.drawing_started.emit()

    def has_line_profile_roi(self) -> bool:
        return bool(self.line_roi.isVisible())

    def line_profile_is_defined(self) -> bool:
        return bool(self._line_profile_defined)

    def set_line_profile_defined(self, defined: bool = True) -> None:
        self._line_profile_defined = bool(defined)
        if self._line_profile_defined:
            if not self.has_area_selection():  # a circle beside it stays one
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
            if not self.has_area_selection():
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
        above_drawing(self.plot.vb, connector)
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
            above_drawing(self.plot.vb, target)
            above_drawing(self.plot.vb, label)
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
        if not (self.line_roi.isVisible() or self._line_profile_defined):
            raise ValueError("Line ROI is not visible")
        # A view changed just now (Set scaling) moves its items later: the
        # first positions read were those of before.
        self.plot.vb.updateMatrix()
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
        layer = getattr(self, "drawing_layer", None)
        if (
            layer is not None
            and layer.is_active()
            and watched in {self, self.viewport()}
        ):
            etype = event.type()
            if etype == QEvent.Type.ShortcutOverride and layer.wants_key(event):
                # The drawing gets the key, not a window shortcut.
                event.accept()
                return True
            if etype == QEvent.Type.KeyPress and layer.handle_key(event):
                event.accept()
                return True
            if watched is self.viewport() and etype in {
                QEvent.Type.MouseButtonPress,
                QEvent.Type.MouseButtonRelease,
                QEvent.Type.MouseButtonDblClick,
                QEvent.Type.MouseMove,
            }:
                # The drawing canvas in the scene takes the mouse; the ROI
                # tools and Shift-drag ROI below stay out of it.
                return super().eventFilter(watched, event)
        if watched in {self, self.viewport()}:
            etype = event.type()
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
            if etype in {
                QEvent.Type.MouseButtonPress,
                QEvent.Type.MouseButtonDblClick,
            } and is_on_histogram(
                self.hist, self.mapToScene(event.position().toPoint())
            ):
                return super().eventFilter(watched, event)
            if self._draw_mode in {
                "point", "rectangle", "circle", "ellipse", "polygon"
            }:
                if (
                    etype == QEvent.Type.MouseButtonDblClick
                    and event.button() == Qt.MouseButton.LeftButton
                    and self._draw_mode == "polygon"
                ):
                    # Its first press added the corner. (A second one there
                    # stayed behind when the corner was dragged.)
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
                if self._is_on_target(self.measurement_targets, scene_pos):
                    # Let the TargetItem own this drag. The paired-target
                    # handler moves both main cursors while Shift is held.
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
                if self._is_on_target(self._xps_marker_targets, scene_pos):
                    # Plot XPS profile shows Low KE and High KE to be dragged,
                    # and waits for the line at the same time. (Elsewhere the
                    # user has chosen the tool: it draws from a crosshair too.)
                    return super().eventFilter(watched, event)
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
        # Without repeats (a second click on the same place).
        self._polygon_points = [
            point for point, before in zip(self._polygon_points, [None, *self._polygon_points])
            if before is None or (point.x(), point.y()) != (before.x(), before.y())
        ]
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
        self._place_rois()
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
        if clip:
            # To the image's edges, not to the centres of its outer pixels:
            # a polygon with its corners there held them or not by rounding,
            # and an image of one row had no room for a rectangle.
            image = self._image_rect().normalized()
            x = min(max(x, image.left()), image.right())
            y = min(max(y, image.top()), image.bottom())
        return QPointF(x, y)

    def _coord_to_nearest_index(self, axis_vals: np.ndarray, value: float) -> int:
        return nearest_pixel(axis_vals, value)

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
        if self.drawing_layer.is_active():
            return  # Shift constrains the drawing there: no linked cursor
        if self._shift_mouse_active or (
            QApplication.keyboardModifiers()
            & Qt.KeyboardModifier.ShiftModifier
        ):
            self.signals.linked_cursor_moved.emit(x, y)

    def _mouse_clicked(self, event) -> None:
        if self.drawing_layer.is_active():
            return  # clicks draw; no click-to-drift or point inspection
        if not self.plot.vb.sceneBoundingRect().contains(event.scenePos()):
            return  # the numbers of an axis, the histogram: no place clicked
        pos = self.plot.vb.mapSceneToView(event.scenePos())
        x, y = float(pos.x()), float(pos.y())
        if event.double():
            self.signals.double_clicked.emit(x, y)
        elif event.button() == Qt.MouseButton.LeftButton:
            self.signals.left_clicked.emit(x, y)
        elif event.button() == Qt.MouseButton.RightButton:
            self.signals.right_clicked.emit(x, y)
