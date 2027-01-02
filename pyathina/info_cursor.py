"""Cursor A (⌘I): read the values of an image or a graph, like Igor's
Graph > Show Info.

⌘I shows cursor A and a one-line info bar under the graph; ⌘I again (or the
bar's ×) hides them. On an image the cursor is on a pixel: the bar reads its
column and row (p and q, from 0, as in Igor), its x and y, and the value
there, and follows the layers as you step through them. On a graph the cursor
sits on a point of a trace as it is drawn (its slope, with dy/dx on in Plot
Options): the bar reads the point number (from 0), x and y; when the graph has
several traces, the bar picks which one.

Image windows and the windows of a profile have four such cursors, A to D: see
pyathina.image_cursors and pyathina.graph_cursors.

The bar never makes its window wider. In a window too narrow for the whole
line it leaves out the layer, then the pixel or point number, then the
names (``x, y unit · value``), and cuts the last of these with "…"; its
tooltip and right-click > Copy line give the whole line.

Drag the cursor: it snaps to the pixels or to the trace's points. The arrow
keys move it by one pixel or point (⇧: ten) while the graph has the keys; on
an image, where ←/→ step through the layers, hold ⌥.

A window offers the cursor with ``make_info_cursor()``, which builds an
``InfoCursor`` for its plot and puts the bar in its layout;
``info_cursor_for(window)`` makes it once and keeps it.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QEvent, QObject, QPoint, QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QGraphicsItem,
    QGraphicsObject,
    QHBoxLayout,
    QLabel,
    QMenu,
    QSizePolicy,
    QToolButton,
    QWidget,
)

from pyathina import plot_options
from pyathina.drawing import above_drawing
from pyathina.formatting import compact_number
from pyathina.models import is_uneven, nearest_pixel, pixel_places
from pyathina.qt_signals import signals_blocked
from pyathina.shortcut_cheatsheet import native_shortcut_text

CURSOR_COLOR = "#00a651"
_DIGITS = 7
_SEPARATOR = "  ·  "
TRACE_NAME_CHARACTERS = 12  # the trace menu's width, in characters


@dataclass
class ImageReadout:
    """What the cursor reads on an image: rows go along y, columns along x."""

    image: np.ndarray
    x: np.ndarray  # pixel centres along x (one per column)
    y: np.ndarray  # pixel centres along y (one per row)
    x_label: str = "x"
    x_units: str = ""
    y_label: str = "y"
    y_units: str = ""
    value_label: str = "value"
    value_units: str = ""
    extra: list[str] = field(default_factory=list)  # e.g. the layer
    # Where the image is drawn: its columns and rows evenly across it (so a
    # pixel's place on screen when its x or y turn back). None: each pixel at
    # its x and y, as an image with an uneven axis is painted.
    rect: QRectF | None = None
    # More readings of the same pixel: (name, image, unit), such as the
    # phase of a complex image shown in colour.
    more_values: list[tuple[str, np.ndarray, str]] = field(default_factory=list)
    # For bars that share a window: the digits of the numbers in all forms of
    # the line but the whole one, and whether the value alone is the last.
    short_digits: int | None = None
    value_alone: bool = False

    def __post_init__(self) -> None:
        if is_uneven(self.x) or is_uneven(self.y):
            self.rect = None


def _pixel_centre(readout: ImageReadout, column: int, row: int) -> tuple[float, float]:
    """Where pixel (column, row) is drawn."""
    rows, columns = np.asarray(readout.image).shape
    rect = readout.rect
    if rect is None or not rect.width() or not rect.height():
        return float(pixel_places(readout.x)[column]), float(pixel_places(readout.y)[row])
    return (
        rect.x() + (column + 0.5) * rect.width() / columns,
        rect.y() + (row + 0.5) * rect.height() / rows,
    )


def pixel_under(readout: ImageReadout, x: float, y: float) -> tuple[int, int]:
    """The pixel (column, row) drawn at (x, y), or the nearest."""
    rows, columns = np.asarray(readout.image).shape
    rect = readout.rect
    if rect is None or not rect.width() or not rect.height():
        return nearest_pixel(readout.x, x), nearest_pixel(readout.y, y)

    def index(value: float, start: float, size: float, count: int) -> int:
        fraction = (float(value) - start) / size
        if not math.isfinite(fraction):
            return 0
        # On the edge between two pixels, the first (as _nearest).
        return int(min(max(math.ceil(fraction * count) - 1, 0), count - 1))

    return (
        index(x, rect.x(), rect.width(), columns),
        index(y, rect.y(), rect.height(), rows),
    )


def log_axes(plot: pg.PlotItem) -> tuple[bool, bool]:
    """Whether a graph shows x and y on log axes (its view then holds the
    log10 of the values)."""
    return (
        bool(getattr(plot.getAxis("bottom"), "logMode", False)),
        bool(getattr(plot.getAxis("left"), "logMode", False)),
    )


def to_view(value: float, log: bool) -> float:
    """A value where a graph's view has it (its log10 on a log axis)."""
    value = float(value)
    if not log:
        return value
    return math.log10(value) if value > 0 else math.nan


def from_view(value: float, log: bool) -> float:
    return 10.0 ** float(value) if log else float(value)


def shown_values(plot: pg.PlotItem) -> list[list[float]]:
    """The x and y ranges a graph shows, as values: its view range is one of
    log10 on log axes. (Until it is painted with new axes, the old view.)"""
    return [
        [from_view(min(float(end), 300.0) if log else end, log) for end in ends]
        for ends, log in zip(plot.vb.viewRange(), log_axes(plot), strict=True)
    ]


class LogModeWatcher(QGraphicsObject):
    """An empty item on a graph that calls ``callback`` soon after the
    graph's log axes are turned on or off. pyqtgraph sends no signal for
    that; it calls setLogMode on every item that has one."""

    def __init__(self, plot: pg.PlotItem, callback: Callable[[], None]) -> None:
        super().__init__()
        self._mode: tuple[bool, bool] | None = None
        # Called once the switch is done (the axes know the new mode then).
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(0)
        self._timer.timeout.connect(callback)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemHasNoContents)
        plot.addItem(self, ignoreBounds=True)  # learns the mode it starts in

    def setLogMode(self, x: bool, y: bool) -> None:  # noqa: N802 (pyqtgraph API)
        mode = (bool(x), bool(y))
        if self._mode is not None and mode != self._mode:
            self._timer.start()
        self._mode = mode

    def boundingRect(self) -> QRectF:  # noqa: N802 (Qt API)
        return QRectF()

    def paint(self, *_args) -> None:
        pass


def label_parts(label: str) -> tuple[str, str]:
    """An axis label as (name, unit): ``"distance (nm)"`` → distance, nm."""
    text = re.sub(r"<[^>]+>", "", str(label or "")).strip()
    match = re.match(r"^(.*?)\s*\(([^()]*)\)\s*$", text)
    if match:
        return match.group(1).strip(), match.group(2).strip()
    return text, ""


def _number(value, digits: int = _DIGITS) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(number):
        return "NaN"
    return compact_number(number, digits)


@dataclass
class Quantity:
    """One reading of the info line: ``name = number unit``."""

    name: str
    value: object
    unit: str = ""
    digits: int = _DIGITS

    def number(self) -> str:
        return _number(self.value, self.digits)

    def text(self) -> str:
        return f"{self.name} = {self.bare()}"

    def bare(self) -> str:
        """The number and unit without the name."""
        return f"{self.number()} {self.unit}" if self.unit else self.number()


def digits_apart(places, index: int) -> int:
    """How many digits tell a place from the ones before and after it: with
    seven, points 0.0001 eV apart at 7112 eV read the same, and all seconds
    since 1970 too. (What twelve do not tell apart is rounding.)"""
    here, *beside = (float(places[at]) for at in (index, index - 1, index + 1) if 0 <= at < len(places))
    beside = [other for other in beside if math.isfinite(other) and not math.isclose(other, here, rel_tol=1e-12)]
    return next(
        (
            digits for digits in range(_DIGITS, 13)
            if all(_number(here, digits) != _number(other, digits) for other in beside)
        ),
        _DIGITS,
    )


def info_lines(
    index: str,
    where: list[Quantity],
    value: Quantity | None = None,
    extra: list[str] | tuple[str, ...] = (),
) -> list[str]:
    """Cursor A's line and its shorter forms, for windows too narrow for
    all of it: everything; without the extras (the layer, which the window
    shows anyway); without the pixel or point number (``index``); then the
    bare numbers, ``x, y unit · value`` (one unit when x and y share it)."""
    readings = [quantity.text() for quantity in where]
    if value is not None:
        readings.append(value.text())
    units = {quantity.unit for quantity in where}
    if len(where) > 1 and len(units) == 1 and where[0].unit:
        place = ", ".join(q.number() for q in where) + f" {where[0].unit}"
    else:
        place = ", ".join(quantity.bare() for quantity in where)
    bare = [place, value.bare() if value is not None else ""]

    def join(parts) -> str:
        return _SEPARATOR.join(part for part in parts if part)

    lines = [
        join([index, *readings, *extra]),
        join([index, *readings]),
        join(readings),
        join(bare),
    ]
    return list(dict.fromkeys(line for line in lines if line))


@dataclass
class PixelReading:
    """What a cursor reads on its pixel (see ImageReadout)."""

    column: int
    row: int
    x: Quantity
    y: Quantity
    value: Quantity
    more: list[str]  # further readings of the pixel, as texts
    extra: list[str]  # the layer
    short_digits: int | None = None
    value_alone: bool = False

    @property
    def index(self) -> str:
        return f"p {self.column}, q {self.row}"

    def lines(self) -> list[str]:
        """The whole line and its shorter forms (:func:`info_lines`)."""
        x, y, value = self.x, self.y, self.value
        lines = info_lines(self.index, [x, y], value, [*self.more, *self.extra])
        if self.short_digits:
            x, y, value = (
                Quantity(one.name, _number(one.value, self.short_digits), one.unit)
                for one in (x, y, value)
            )
            lines = [lines[0], *info_lines(self.index, [x, y], value)]
        if self.value_alone:
            lines.append(value.bare())
        return list(dict.fromkeys(lines))


@dataclass
class PointReading:
    """What a cursor reads on a graph: a point of a curve, or a free place."""

    index: str  # "point 12", or "free"
    x: Quantity
    y: Quantity
    side: str = ""  # of its y axis, "left" or "right", on a graph with both

    def lines(self) -> list[str]:
        """The whole line and its shorter forms (:func:`info_lines`)."""
        return info_lines(self.index, [self.x, self.y])


def _nearest(coords: np.ndarray, value: float) -> int:
    coords = np.asarray(coords, dtype=np.float64)
    if coords.size == 0:
        return 0
    with np.errstate(invalid="ignore"):
        distance = np.abs(coords - float(value))
    if not np.isfinite(distance).any():
        return 0
    return int(np.nanargmin(distance))


def _smallest(distance: np.ndarray, beside: int) -> int:
    """Where the smallest of these (one is finite) is; of two as small, the
    one nearer to ``beside``."""
    near = np.flatnonzero(distance == np.nanmin(distance))
    return int(near[np.argmin(np.abs(near - beside))])


class ReadingLine(QLabel):
    """A line of readings that never makes its window wider: ``set_lines``
    takes the line and its shorter forms, and the first that fits shows (the
    last cut with "…" when none does). The tooltip and right-click > Copy
    line give the whole line.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        # Ignored: the label takes the room there is and asks for none, so
        # its text never sets the window's minimum width.
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._show_menu)
        self._whole = ""
        self._lines: list[str] = [""]
        self._level = 0  # which of the lines shows

    def set_lines(self, lines: list[str], whole: str | None = None) -> None:
        """Show the first of ``lines`` that fits. ``whole``: the line to
        copy, when it is not the first of them."""
        self._lines = [str(line) for line in lines if str(line)] or [""]
        self._whole = self._lines[0] if whole is None else whole
        self._fit(fresh=False)

    def whole(self) -> str:
        """The whole line, however much of it shows."""
        return self._whole

    def copy_line(self) -> None:
        QApplication.clipboard().setText(self._whole)

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().resizeEvent(event)
        self._fit(fresh=True)

    def changeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().changeEvent(event)
        if event.type() == QEvent.Type.FontChange:
            self._fit(fresh=True)

    def _fit(self, *, fresh: bool) -> None:
        """Show the most detailed line that fits. A new width (``fresh``)
        chooses anew; while the cursor moves, a longer form comes back only
        with room to spare, so numbers of other lengths don't make the line
        jump between forms."""
        lines = self._lines
        metrics = self.fontMetrics()
        width = max(0, self.contentsRect().width())

        def fits(index: int, slack: int = 0) -> bool:
            return metrics.horizontalAdvance(lines[index]) + slack <= width

        last = len(lines) - 1
        level = 0 if fresh else min(self._level, last)
        if not fits(level):
            level = next((i for i in range(level + 1, last + 1) if fits(i)), last)
        elif not fresh:
            slack = metrics.horizontalAdvance("000")
            while level > 0 and fits(level - 1, slack):
                level -= 1
        self._level = level
        text = lines[level]
        if not fits(level):
            text = metrics.elidedText(text, Qt.TextElideMode.ElideRight, width)
        if self.text() != text:
            self.setText(text)
        if text == self._whole:
            tip = "Select to copy; right-click > Copy line copies all of it"
        else:
            tip = f"{self._whole}\n\nRight-click > Copy line copies all of it"
        self.setToolTip(tip)

    def _show_menu(self, position: QPoint) -> None:
        menu = QMenu(self)
        if self.hasSelectedText():
            selected = self.selectedText()
            menu.addAction("Copy", lambda: QApplication.clipboard().setText(selected))
        menu.addAction("Copy line", self.copy_line)
        menu.exec(self.mapToGlobal(position))
        menu.deleteLater()


class InfoBar(QFrame):
    """The line under the graph that reads cursor A (see ReadingLine)."""

    close_requested = pyqtSignal()
    trace_chosen = pyqtSignal(int)

    def __init__(self, parent: QWidget | None = None, color: str = CURSOR_COLOR) -> None:
        super().__init__(parent)
        self.setObjectName("infoCursorBar")
        self.setFrameShape(QFrame.Shape.NoFrame)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 1, 2, 1)
        layout.setSpacing(6)
        self.badge = QLabel("A")
        self.badge.setFixedSize(18, 18)
        self.badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.badge.setStyleSheet(
            f"background: {color}; color: white; border-radius: 9px;"
            " font-weight: bold;"
        )
        self.badge.setToolTip(
            "Cursor A: drag it on the graph; the arrow keys move it by a "
            f"point ({native_shortcut_text('Shift')}: ten; on an image hold {native_shortcut_text('Alt')}). {native_shortcut_text('Ctrl+I')} hides it."
        )
        self.cmb_trace = QComboBox()
        self.cmb_trace.setToolTip("The trace cursor A sits on")
        # As wide as a short name, so long trace names don't widen the
        # window either; the list opens wide enough to read them.
        self.cmb_trace.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.cmb_trace.setMinimumContentsLength(TRACE_NAME_CHARACTERS)
        self.cmb_trace.hide()
        self.lbl_values = ReadingLine()
        self.btn_close = QToolButton()
        self.btn_close.setText("×")
        self.btn_close.setAutoRaise(True)
        self.btn_close.setToolTip(f"Hide cursor A ({native_shortcut_text('Ctrl+I')})")
        layout.addWidget(self.badge)
        layout.addWidget(self.cmb_trace)
        layout.addWidget(self.lbl_values, stretch=1)
        layout.addWidget(self.btn_close)
        self.btn_close.clicked.connect(self.close_requested)
        self.cmb_trace.activated.connect(self.trace_chosen)

    def set_lines(self, lines: list[str]) -> None:
        """Show the first of ``lines`` (the whole line, then shorter forms
        of it) that fits the bar."""
        self.lbl_values.set_lines(lines)

    def text(self) -> str:
        """The whole line, however much of it shows."""
        return self.lbl_values.whole()

    def shown_text(self) -> str:
        return self.lbl_values.text()

    def copy_line(self) -> None:
        self.lbl_values.copy_line()

    def set_traces(self, names: list[str], current: int) -> None:
        with signals_blocked(self.cmb_trace):
            if [self.cmb_trace.itemText(i) for i in range(self.cmb_trace.count())] != names:
                self.cmb_trace.clear()
                self.cmb_trace.addItems(names)
            self.cmb_trace.setCurrentIndex(max(0, min(current, len(names) - 1)))
        self.cmb_trace.setVisible(len(names) > 1)
        name = self.cmb_trace.currentText()
        self.cmb_trace.setToolTip(
            f"The trace cursor A sits on: {name}" if name else "The trace cursor A sits on"
        )


def default_traces(plot: pg.PlotItem) -> list[tuple[str, pg.PlotDataItem]]:
    """The traces of a graph: its visible curves with three points or more
    (two-point items are guides and marks)."""
    traces = []
    for index, item in enumerate(plot.listDataItems()):
        if not isinstance(item, pg.PlotDataItem) or not item.isVisible():
            continue
        x, _y = item.getOriginalDataset()
        if x is None or len(x) < 3:
            continue
        traces.append((item.name() or f"trace {index}", item))
    return traces


class InfoCursor(QObject):
    """Cursor A on one plot and its info bar.

    ``image_source`` (a callable returning an ``ImageReadout`` or None)
    makes it an image cursor; otherwise it reads the traces that ``traces``
    returns as ``(name, PlotDataItem)`` (default: ``default_traces``).
    ``keys_widget`` gets the arrow keys while the cursor shows; ``color`` is
    the cursor's and its bar's.
    """

    changed = pyqtSignal()
    # The cursor was removed (⌘I, the bar's ×, or hide()).
    hidden = pyqtSignal()
    point = 0  # graph: the point on the trace

    def __init__(
        self,
        plot: pg.PlotItem,
        *,
        image_source: Callable[[], ImageReadout | None] | None = None,
        traces: Callable[[], list] | None = None,
        keys_widget: QWidget | None = None,
        bar_parent: QWidget | None = None,
        color: str = CURSOR_COLOR,
    ) -> None:
        super().__init__(bar_parent)
        self.plot = plot
        self.view_box = plot.getViewBox()
        self._image_source = image_source
        self._traces = traces or (lambda: default_traces(self.plot))
        self._make_parts(bar_parent, color)
        for item, z in ((self.vline, 68), (self.hline, 68), (self.target, 70)):
            item.setZValue(z)
            item.hide()
            plot.addItem(item, ignoreBounds=True)
            above_drawing(self.view_box, item)  # visible over drawn objects
        self.target.sigPositionChanged.connect(self._dragged)
        self._syncing = False
        self._shown = False
        self._placed = False  # put in the view the first time it shows
        self.column = 0  # image: the pixel
        self.row = 0
        self._last_x: float | None = None  # graph: the x read last
        self._trace_item: pg.PlotDataItem | None = None
        self._watched_trace: pg.PlotDataItem | None = None
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(0)
        self._refresh_timer.timeout.connect(self.refresh)
        self._shortcuts = [] if keys_widget is None else move_shortcuts(
            keys_widget, self.step, **IMAGE_KEYS if self.is_image() else {}
        )
        if image_source is None:  # a graph: it can have log axes
            self._log_watcher = LogModeWatcher(plot, self.schedule_refresh)
            for box in plot_options.boxes(plot).values():
                box.toggled.connect(self.schedule_refresh)

    def _make_parts(self, bar_parent: QWidget | None, color: str) -> None:
        """The info bar, and the mark and its two lines on the plot."""
        self.bar = InfoBar(bar_parent, color)
        self.bar.hide()
        self.bar.close_requested.connect(self.hide)
        self.bar.trace_chosen.connect(self._choose_trace)
        self.target = pg.TargetItem(
            pos=(0.0, 0.0),
            size=13,
            symbol="o",
            pen=pg.mkPen(color, width=2.5),
            hoverPen=pg.mkPen(color, width=4),
            brush=pg.mkBrush(0, 0, 0, 0),
            hoverBrush=pg.mkBrush(0, 0, 0, 0),
            movable=True,
            label="A",
            labelOpts={"color": color, "offset": (9, -9)},
        )
        hair = pg.mkPen(color, width=1, style=Qt.PenStyle.DashLine)
        self.vline = pg.InfiniteLine(angle=90, movable=False, pen=hair)
        self.hline = pg.InfiniteLine(angle=0, movable=False, pen=hair)

    def _show_parts(self, shown: bool) -> None:
        self.target.setVisible(shown)
        self.vline.setVisible(shown)
        self.hline.setVisible(shown and self.is_image())
        self.bar.setVisible(shown)

    # ------------------------------------------------------------ state
    def is_image(self) -> bool:
        return self._image_source is not None

    def is_shown(self) -> bool:
        return self._shown

    def show(self) -> None:
        if self._shown:
            return
        self._shown = True
        self._place_in_view()
        self._show_parts(True)
        for shortcut in self._shortcuts:
            shortcut.setEnabled(True)
        self.refresh()

    def hide(self) -> None:
        if not self._shown:
            return
        self._shown = False
        self._show_parts(False)
        for shortcut in self._shortcuts:
            shortcut.setEnabled(False)
        self._watch_trace(None)
        self.hidden.emit()

    def toggle(self) -> None:
        if self._shown:
            self.hide()
        else:
            self.show()

    def schedule_refresh(self, *_args) -> None:
        """Read the values again soon (the data changed)."""
        if self._shown:
            self._refresh_timer.start()

    # -------------------------------------------------------------- image
    def _readout(self) -> ImageReadout | None:
        readout = self._image_source() if self._image_source else None
        if readout is None:
            return None
        image = np.asarray(readout.image)
        if image.ndim != 2 or image.size == 0:
            return None
        return readout

    def _view_center(self) -> tuple[float, float]:
        (x0, x1), (y0, y1) = self.view_box.viewRange()
        return 0.5 * (x0 + x1), 0.5 * (y0 + y1)

    def _place_in_view(self) -> None:
        """Start in the middle of the view (or keep a place still shown)."""
        x, y = self._view_center()
        if self.is_image():
            readout = self._readout()
            if readout is None:
                return
            (x0, x1), (y0, y1) = self.view_box.viewRange()
            current = self._image_position(readout)
            if (
                self._placed and current is not None
                and min(x0, x1) <= current[0] <= max(x0, x1)
                and min(y0, y1) <= current[1] <= max(y0, y1)
            ):
                return
            self.column, self.row = pixel_under(readout, x, y)
            self._placed = True
            return
        traces = self._current_traces()
        item = self._trace(traces)
        if item is None:
            return
        xs, _ys = plot_options.curve_on_axes(item)
        log_x, _log_y = log_axes(self.plot)
        if self._placed and self._point_position(item) is not None:
            (x0, x1), _ = self.view_box.viewRange()
            if min(x0, x1) <= to_view(xs[min(self.point, len(xs) - 1)], log_x) <= max(x0, x1):
                return
        self.point = _nearest(np.asarray(xs, dtype=np.float64), from_view(x, log_x))
        self._placed = True

    def _image_position(self, readout: ImageReadout) -> tuple[float, float] | None:
        """Where the cursor's pixel is drawn (None: off the image)."""
        rows, columns = np.asarray(readout.image).shape
        if not (0 <= self.column < columns and 0 <= self.row < rows):
            return None
        if self.column >= len(readout.x) or self.row >= len(readout.y):
            return None
        return _pixel_centre(readout, self.column, self.row)

    # -------------------------------------------------------------- graph
    def _current_traces(self) -> list[tuple[str, pg.PlotDataItem]]:
        return list(self._traces())

    def _trace(self, traces) -> pg.PlotDataItem | None:
        items = [item for _name, item in traces]
        if not items:
            self._trace_item = None
            return None
        if self._trace_item not in items:
            lost = self._trace_item is not None
            self._trace_item = items[0]
            if lost and self._last_x is not None:
                # Its trace went (an appended profile removed): stay at the
                # same x on the first one, not at the same point number.
                xs, _ys = plot_options.curve_drawn(self._trace_item)
                if xs is not None and len(xs):
                    self.point = _nearest(np.asarray(xs, dtype=np.float64), self._last_x)
        return self._trace_item

    def _choose_trace(self, index: int) -> None:
        traces = self._current_traces()
        if 0 <= index < len(traces):
            old = self._point_position(self._trace_item) if self._trace_item else None
            self._trace_item = traces[index][1]
            if old is not None:
                xs, _ys = plot_options.curve_drawn(self._trace_item)
                self.point = _nearest(np.asarray(xs, dtype=np.float64), old[0])
            self.refresh()

    def _point_position(self, item) -> tuple[float, float] | None:
        if item is None:
            return None
        xs, ys = plot_options.curve_drawn(item)
        if xs is None or ys is None or len(xs) == 0:
            return None
        index = max(0, min(self.point, len(xs) - 1))
        return float(xs[index]), float(ys[index])

    def _watch_trace(self, item) -> None:
        if item is self._watched_trace:
            return
        if self._watched_trace is not None:
            try:
                self._watched_trace.sigPlotChanged.disconnect(self.schedule_refresh)
            except (RuntimeError, TypeError):
                pass
        self._watched_trace = item
        if item is not None:
            item.sigPlotChanged.connect(self.schedule_refresh)

    # ----------------------------------------------------------- reading
    def refresh(self) -> None:
        """Put the cursor on its pixel or point and read the values."""
        if not self._shown:
            return
        if not self._placed:
            # The data came after the cursor showed (a profile that started
            # empty): start in the middle of the view, once it has the data.
            if getattr(self.view_box, "_autoRangeNeedsUpdate", False):
                self.view_box.updateAutoRange()
            self._place_in_view()
        self._show_reading(self._read_pixel() if self.is_image() else self._read_point())
        self.changed.emit()

    def _show_reading(self, reading: PixelReading | PointReading | None) -> None:
        self.bar.set_lines([self._nothing()] if reading is None else reading.lines())

    def _nothing(self) -> str:
        """What is said where there is no reading."""
        return "No image" if self.is_image() else "No trace" if self._trace_item is None else "No point"

    def _set_target(self, x: float, y: float) -> None:
        self._syncing = True
        try:
            self.target.setPos(float(x), float(y))
            self.vline.setPos(float(x))
            self.hline.setPos(float(y))
        finally:
            self._syncing = False

    def _read_pixel(self) -> PixelReading | None:
        """Put the cursor on its pixel and read it (None: no image)."""
        readout = self._readout()
        if readout is None:
            self.target.hide()
            return None
        image = np.asarray(readout.image)
        rows, columns = image.shape
        self.column = max(0, min(self.column, columns - 1, len(readout.x) - 1))
        self.row = max(0, min(self.row, rows - 1, len(readout.y) - 1))
        x, y = float(readout.x[self.column]), float(readout.y[self.row])
        self._set_target(*_pixel_centre(readout, self.column, self.row))
        self.target.show()
        value = image[self.row, self.column]
        more = [
            Quantity(name, np.asarray(values)[self.row, self.column], unit).text()
            for name, values, unit in readout.more_values
            if np.shape(values) == image.shape
        ]
        return PixelReading(
            self.column,
            self.row,
            Quantity(readout.x_label or "x", x, readout.x_units, digits_apart(readout.x, self.column)),
            Quantity(readout.y_label or "y", y, readout.y_units, digits_apart(readout.y, self.row)),
            Quantity(readout.value_label or "value", value, readout.value_units),
            more,
            list(readout.extra),
            readout.short_digits,
            readout.value_alone,
        )

    def _list_traces(self, traces, item) -> None:
        names = [name for name, _item in traces]
        index = next(
            (i for i, (_name, trace) in enumerate(traces) if trace is item), 0
        )
        self.bar.set_traces(names, index)

    def _read_point(self) -> PointReading | None:
        """Put the cursor on its point and read it (None: no point)."""
        traces = self._current_traces()
        item = self._trace(traces)
        self._watch_trace(item)
        self._list_traces(traces, item)
        position = self._point_position(item)
        if position is None:
            self.target.hide()
            self.vline.hide()
            return None
        x, y = position
        self.point = min(self.point, len(plot_options.curve_drawn(item)[0]) - 1)
        if math.isfinite(x):
            self._last_x = x
        # It sits where the point is drawn, and reads its data.
        view_x, view_y = (float(values[self.point]) for values in self._points_in_view(item))
        self._set_target(
            view_x if math.isfinite(view_x) else 0.0,
            view_y if math.isfinite(view_y) else 0.0,
        )
        self.target.setVisible(math.isfinite(view_x) and math.isfinite(view_y))
        self.vline.setVisible(math.isfinite(view_x))
        x, y = self._axis_values(x, y)
        names = plot_options.names_drawn(
            plot_options.modes_on(self.plot), self._axis_name("bottom"), self._axis_name("left")
        )
        across, up = (Quantity(name or "xy"[at], (x, y)[at], unit) for at, (name, unit) in enumerate(names))
        return PointReading(f"point {self.point}", across, up)

    def _axis_name(self, side: str) -> tuple[str, str]:
        """What an axis is called, and its unit."""
        axis = self.plot.getAxis(side)
        name, unit = label_parts(axis.labelText)
        return name, unit or str(axis.labelUnits or "")

    def values(self) -> dict:
        """The cursor's place and value (image: column, row, x, y, value;
        graph: point, x, y)."""
        if self.is_image():
            readout = self._readout()
            if readout is None:
                return {}
            x, y = float(readout.x[self.column]), float(readout.y[self.row])
            return {
                "column": self.column, "row": self.row, "x": x, "y": y,
                "value": float(np.asarray(readout.image)[self.row, self.column]),
            }
        position = self._point_position(self._trace(self._current_traces()))
        if position is None:
            return {}
        x, y = self._axis_values(*position)
        return {"point": self.point, "x": x, "y": y}

    def _axis_values(self, x: float, y: float) -> tuple[float, float]:
        """A point drawn as the axes count it: the curve of a scaled line
        profile stays in its own units, only the numbers of its axes are
        scaled."""
        return tuple(value * float(self.plot.getAxis(side).scale) for value, side in ((x, "bottom"), (y, "left")))

    # ------------------------------------------------------------- moves
    def _dragged(self, *_args) -> None:
        if self._syncing or not self._shown:
            return
        self._take_place(QPointF(self.target.pos()))
        self.refresh()

    def _take_place(self, position: QPointF) -> None:
        """The pixel or point for a place of the view."""
        if self.is_image():
            readout = self._readout()
            if readout is not None:
                self.column, self.row = pixel_under(readout, position.x(), position.y())
        elif (item := self._trace(self._current_traces())) is not None:
            self.point = self._nearest_point(item, position)

    def _points_in_view(self, item) -> tuple[np.ndarray, np.ndarray]:
        """The points of a trace where the view has them (log axes: their
        log10; NaN: no place)."""
        xs, ys = plot_options.curve_on_axes(item)
        log_x, log_y = log_axes(self.plot)
        with np.errstate(divide="ignore", invalid="ignore"):
            xs = np.asarray(xs, dtype=np.float64)
            ys = np.asarray(ys, dtype=np.float64)
            if log_x:
                xs = np.where(xs > 0, np.log10(np.abs(xs)), np.nan)
            if log_y:
                ys = np.where(ys > 0, np.log10(np.abs(ys)), np.nan)
        return xs, ys

    def _pixel_size(self) -> tuple[float, float]:
        """Of a screen pixel, in the view's numbers."""
        width, height = self.view_box.viewPixelSize()
        return width or 1.0, height or 1.0

    def _nearest_point(self, item, position: QPointF) -> int:
        """The trace's point under ``position`` (in the view: on a log axis
        the log10 of the value): the nearest in x when x only grows or only
        falls (the cursor follows the mouse along the trace), else the
        nearest on screen. Points that are not drawn are left out: the mouse
        would lose the cursor there. Of two as near, the one beside the
        cursor's own."""
        xs, ys = self._points_in_view(item)
        width, height = self._pixel_size()
        steps = np.diff(xs[np.isfinite(xs)])
        with np.errstate(invalid="ignore"):
            if steps.size and (np.all(steps >= 0) or np.all(steps <= 0)):
                distance = np.where(np.isfinite(ys), np.abs(xs - position.x()), np.nan)
            else:
                distance = np.hypot((xs - position.x()) / width, (ys - position.y()) / height)
        if not np.isfinite(distance).any():
            return self.point
        return _smallest(distance, self.point)

    def move_to(self, x: float, y: float | None = None) -> None:
        """Put the cursor at the pixel or point nearest to (x, y)."""
        if self.is_image():
            readout = self._readout()
            if readout is None:
                return
            self.column = nearest_pixel(readout.x, x)
            if y is not None:
                self.row = nearest_pixel(readout.y, y)
        else:
            item = self._trace(self._current_traces())
            if item is None:
                return
            if y is None:
                xs, _ys = plot_options.curve_drawn(item)
                self.point = _nearest(np.asarray(xs, dtype=np.float64), x)
            else:
                log_x, log_y = log_axes(self.plot)
                self.point = self._nearest_point(
                    item, QPointF(to_view(x, log_x), to_view(y, log_y))
                )
        self.refresh()

    def step(self, right: int = 0, down: int = 0) -> None:
        """Move by pixels or points as seen on screen: ``right`` to the
        right, ``down`` downwards (negative: the other way)."""
        if not self._shown:
            return
        if self.is_image():
            readout = self._readout()
            if readout is None:
                return
            rows, columns = np.asarray(readout.image).shape
            # The pixels are drawn evenly across the image's rect, in the
            # order its sides give (see _pixel_centre).
            rect = readout.rect
            drawn = rect is not None and bool(rect.width()) and bool(rect.height())
            if right:
                sign = self._screen_sign(
                    readout.x, self.column, horizontal=True,
                    drawn=rect.width() if drawn else 0.0,
                )
                self.column = max(0, min(columns - 1, self.column + sign * right))
            if down:
                sign = self._screen_sign(
                    readout.y, self.row, horizontal=False,
                    drawn=rect.height() if drawn else 0.0,
                )
                self.row = max(0, min(rows - 1, self.row + sign * down))
        elif right:
            item = self._trace(self._current_traces())
            if item is None:
                return
            xs, _ys = plot_options.curve_drawn(item)
            sign = self._screen_sign(np.asarray(xs, dtype=np.float64), self.point, horizontal=True)
            self.point = max(0, min(len(xs) - 1, self.point + sign * right))
        self.refresh()

    def _screen_sign(
        self, coords, index: int, *, horizontal: bool, drawn: float = 0.0
    ) -> int:
        """+1 when the next index lies right of (below) this one on screen.
        ``drawn``: the width (height) of the rect an image is drawn in, whose
        sign says which way its columns (rows) run; else the coordinates."""
        if drawn and math.isfinite(drawn):
            increasing = drawn > 0
        else:
            coords = np.asarray(coords, dtype=np.float64)
            if coords.size < 2:
                return 1
            low = max(0, min(index, coords.size - 2))
            step = coords[low + 1] - coords[low]
            # Between two of one value: as the whole axis runs.
            increasing = step > 0 if step else coords[-1] >= coords[0]
        if horizontal:
            inverted = self.view_box.xInverted()
            return 1 if increasing != inverted else -1
        # Screen y grows downwards; data y upwards unless inverted.
        inverted = self.view_box.yInverted()
        return 1 if increasing == inverted else -1


_MOVES = {"Left": (-1, 0), "Right": (1, 0), "Up": (0, -1), "Down": (0, 1)}
# On an image ←/→ step through the layers.
IMAGE_KEYS = {"keys": tuple(_MOVES), "held": "Alt+"}


def move_shortcuts(
    widget: QWidget, step: Callable[[int, int], None], *, keys: tuple[str, ...] = ("Left", "Right"), held: str = ""
) -> list[QShortcut]:
    """The arrow keys of ``widget`` that call ``step(right, down)``; off
    until a cursor shows."""
    shortcuts = []
    for key in keys:
        right, down = _MOVES[key]
        for shift, factor in (("", 1), ("Shift+", 10)):
            shortcut = QShortcut(QKeySequence(f"{shift}{held}{key}"), widget)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(
                lambda r=right * factor, d=down * factor: step(r, d)
            )
            shortcut.setEnabled(False)
            shortcuts.append(shortcut)
    return shortcuts


def info_cursor_for(window) -> InfoCursor | None:
    """The window's cursor A, made the first time; None when the window
    has no image or graph to read."""
    if window is None:
        return None
    cursor = getattr(window, "_info_cursor", None)
    if cursor is not None:
        return cursor
    make = getattr(window, "make_info_cursor", None)
    if make is None:
        return None
    cursor = make()
    window._info_cursor = cursor
    return cursor


def insert_bar_after(layout, widget: QWidget, bar: QWidget) -> None:
    """Put the info bar right under ``widget`` in ``layout``."""
    index = layout.indexOf(widget)
    if index < 0:
        layout.addWidget(bar)
    else:
        layout.insertWidget(index + 1, bar)
