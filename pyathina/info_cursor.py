"""Cursor A (⌘I): read the values of an image or a graph, like Igor's
Graph > Show Info.

⌘I shows cursor A and a one-line info bar under the graph; ⌘I again (or the
bar's ×) hides them. On an image the cursor is a crosshair on a pixel: the
bar reads its column and row (p and q, from 0, as in Igor), its x and y, and
the value there, and follows the layers as you step through them. On a graph
the cursor sits on a point of a trace: the bar reads the point number (from
0), x and y; when the graph has several traces, the bar picks which one.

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
from PyQt6.QtCore import QObject, QPointF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QToolButton,
    QWidget,
)

from pyathina.formatting import compact_number

CURSOR_COLOR = "#00a651"
_DIGITS = 7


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


def label_parts(label: str) -> tuple[str, str]:
    """An axis label as (name, unit): ``"distance (nm)"`` → distance, nm."""
    text = re.sub(r"<[^>]+>", "", str(label or "")).strip()
    match = re.match(r"^(.*?)\s*\(([^()]*)\)\s*$", text)
    if match:
        return match.group(1).strip(), match.group(2).strip()
    return text, ""


def _number(value) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(number):
        return "NaN"
    return compact_number(number, _DIGITS)


def _quantity(name: str, value, unit: str = "") -> str:
    text = f"{name} = {_number(value)}"
    return f"{text} {unit}" if unit else text


def _nearest(coords: np.ndarray, value: float) -> int:
    coords = np.asarray(coords, dtype=np.float64)
    if coords.size == 0:
        return 0
    with np.errstate(invalid="ignore"):
        distance = np.abs(coords - float(value))
    if not np.isfinite(distance).any():
        return 0
    return int(np.nanargmin(distance))


class InfoBar(QFrame):
    """The line under the graph that reads cursor A."""

    close_requested = pyqtSignal()
    trace_chosen = pyqtSignal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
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
            f"background: {CURSOR_COLOR}; color: white; border-radius: 9px;"
            " font-weight: bold;"
        )
        self.badge.setToolTip(
            "Cursor A: drag it on the graph; the arrow keys move it by a "
            "point (⇧: ten; on an image hold ⌥). ⌘I hides it."
        )
        self.cmb_trace = QComboBox()
        self.cmb_trace.setToolTip("The trace cursor A sits on")
        self.cmb_trace.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToContents
        )
        self.cmb_trace.hide()
        self.lbl_values = QLabel()
        self.lbl_values.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.lbl_values.setToolTip("Select to copy")
        self.btn_close = QToolButton()
        self.btn_close.setText("×")
        self.btn_close.setAutoRaise(True)
        self.btn_close.setToolTip("Hide cursor A (⌘I)")
        layout.addWidget(self.badge)
        layout.addWidget(self.cmb_trace)
        layout.addWidget(self.lbl_values, stretch=1)
        layout.addWidget(self.btn_close)
        self.btn_close.clicked.connect(self.close_requested)
        self.cmb_trace.activated.connect(self.trace_chosen)

    def set_text(self, text: str) -> None:
        self.lbl_values.setText(text)

    def text(self) -> str:
        return self.lbl_values.text()

    def set_traces(self, names: list[str], current: int) -> None:
        self.cmb_trace.blockSignals(True)
        try:
            if [self.cmb_trace.itemText(i) for i in range(self.cmb_trace.count())] != names:
                self.cmb_trace.clear()
                self.cmb_trace.addItems(names)
            self.cmb_trace.setCurrentIndex(max(0, min(current, len(names) - 1)))
        finally:
            self.cmb_trace.blockSignals(False)
        self.cmb_trace.setVisible(len(names) > 1)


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
    ``keys_widget`` gets the arrow keys while the cursor shows.
    """

    changed = pyqtSignal()

    def __init__(
        self,
        plot: pg.PlotItem,
        *,
        image_source: Callable[[], ImageReadout | None] | None = None,
        traces: Callable[[], list] | None = None,
        keys_widget: QWidget | None = None,
        bar_parent: QWidget | None = None,
    ) -> None:
        super().__init__(bar_parent)
        self.plot = plot
        self.view_box = plot.getViewBox()
        self._image_source = image_source
        self._traces = traces or (lambda: default_traces(self.plot))
        self.bar = InfoBar(bar_parent)
        self.bar.hide()
        self.bar.close_requested.connect(self.hide)
        self.bar.trace_chosen.connect(self._choose_trace)
        pen = pg.mkPen(CURSOR_COLOR, width=2.5)
        self.target = pg.TargetItem(
            pos=(0.0, 0.0),
            size=13,
            symbol="o",
            pen=pen,
            hoverPen=pg.mkPen(CURSOR_COLOR, width=4),
            brush=pg.mkBrush(0, 0, 0, 0),
            hoverBrush=pg.mkBrush(0, 0, 0, 0),
            movable=True,
            label="A",
            labelOpts={"color": CURSOR_COLOR, "offset": (9, -9)},
        )
        hair = pg.mkPen(CURSOR_COLOR, width=1, style=Qt.PenStyle.DashLine)
        self.vline = pg.InfiniteLine(angle=90, movable=False, pen=hair)
        self.hline = pg.InfiniteLine(angle=0, movable=False, pen=hair)
        for item, z in ((self.vline, 68), (self.hline, 68), (self.target, 70)):
            item.setZValue(z)
            item.hide()
            plot.addItem(item, ignoreBounds=True)
        self.target.sigPositionChanged.connect(self._dragged)
        self._syncing = False
        self._shown = False
        self._placed = False  # put in the view the first time it shows
        self.column = 0  # image: the pixel
        self.row = 0
        self.point = 0  # graph: the point on the trace
        self._trace_item: pg.PlotDataItem | None = None
        self._watched_trace: pg.PlotDataItem | None = None
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(0)
        self._refresh_timer.timeout.connect(self.refresh)
        self._shortcuts: list[QShortcut] = []
        if keys_widget is not None:
            self._make_shortcuts(keys_widget)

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
        self.target.show()
        self.vline.show()
        self.hline.setVisible(self.is_image())
        self.bar.show()
        for shortcut in self._shortcuts:
            shortcut.setEnabled(True)
        self.refresh()

    def hide(self) -> None:
        if not self._shown:
            return
        self._shown = False
        for item in (self.target, self.vline, self.hline):
            item.hide()
        self.bar.hide()
        for shortcut in self._shortcuts:
            shortcut.setEnabled(False)
        self._watch_trace(None)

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
            self.column = _nearest(readout.x, x)
            self.row = _nearest(readout.y, y)
            self._placed = True
            return
        traces = self._current_traces()
        item = self._trace(traces)
        if item is None:
            return
        xs, _ys = item.getOriginalDataset()
        position = self._point_position(item)
        if self._placed and position is not None:
            (x0, x1), _ = self.view_box.viewRange()
            if min(x0, x1) <= position[0] <= max(x0, x1):
                return
        self.point = _nearest(np.asarray(xs, dtype=np.float64), x)
        self._placed = True

    def _image_position(self, readout: ImageReadout) -> tuple[float, float] | None:
        rows, columns = np.asarray(readout.image).shape
        if not (0 <= self.column < columns and 0 <= self.row < rows):
            return None
        if self.column >= len(readout.x) or self.row >= len(readout.y):
            return None
        return float(readout.x[self.column]), float(readout.y[self.row])

    # -------------------------------------------------------------- graph
    def _current_traces(self) -> list[tuple[str, pg.PlotDataItem]]:
        return list(self._traces())

    def _trace(self, traces) -> pg.PlotDataItem | None:
        items = [item for _name, item in traces]
        if not items:
            self._trace_item = None
            return None
        if self._trace_item not in items:
            self._trace_item = items[0]
        return self._trace_item

    def _choose_trace(self, index: int) -> None:
        traces = self._current_traces()
        if 0 <= index < len(traces):
            old = self._point_position(self._trace_item) if self._trace_item else None
            self._trace_item = traces[index][1]
            if old is not None:
                xs, _ys = self._trace_item.getOriginalDataset()
                self.point = _nearest(np.asarray(xs, dtype=np.float64), old[0])
            self.refresh()

    def _point_position(self, item) -> tuple[float, float] | None:
        if item is None:
            return None
        xs, ys = item.getOriginalDataset()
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
        text = self._refresh_image() if self.is_image() else self._refresh_graph()
        self.bar.set_text(text)
        self.changed.emit()

    def _set_target(self, x: float, y: float) -> None:
        self._syncing = True
        try:
            self.target.setPos(float(x), float(y))
            self.vline.setPos(float(x))
            self.hline.setPos(float(y))
        finally:
            self._syncing = False

    def _refresh_image(self) -> str:
        readout = self._readout()
        if readout is None:
            self.target.hide()
            return "No image"
        image = np.asarray(readout.image)
        rows, columns = image.shape
        self.column = max(0, min(self.column, columns - 1, len(readout.x) - 1))
        self.row = max(0, min(self.row, rows - 1, len(readout.y) - 1))
        x, y = float(readout.x[self.column]), float(readout.y[self.row])
        self._set_target(x, y)
        self.target.show()
        value = image[self.row, self.column]
        parts = [
            f"p {self.column}, q {self.row}",
            _quantity(readout.x_label or "x", x, readout.x_units),
            _quantity(readout.y_label or "y", y, readout.y_units),
            _quantity(readout.value_label or "value", value, readout.value_units),
            *readout.extra,
        ]
        return "  ·  ".join(parts)

    def _refresh_graph(self) -> str:
        traces = self._current_traces()
        item = self._trace(traces)
        self._watch_trace(item)
        names = [name for name, _item in traces]
        index = next(
            (i for i, (_name, trace) in enumerate(traces) if trace is item), 0
        )
        self.bar.set_traces(names, index)
        if item is None:
            self.target.hide()
            self.vline.hide()
            return "No trace"
        xs, _ys = item.getOriginalDataset()
        self.point = max(0, min(self.point, len(xs) - 1))
        x, y = self._point_position(item)
        self._set_target(x, y if math.isfinite(y) else 0.0)
        self.target.setVisible(math.isfinite(x) and math.isfinite(y))
        self.vline.show()
        x_name, x_unit = label_parts(self.plot.getAxis("bottom").labelText)
        y_name, y_unit = label_parts(self.plot.getAxis("left").labelText)
        x_unit = x_unit or str(self.plot.getAxis("bottom").labelUnits or "")
        y_unit = y_unit or str(self.plot.getAxis("left").labelUnits or "")
        parts = [
            f"point {self.point}",
            _quantity(x_name or "x", x, x_unit),
            _quantity(y_name or "y", y, y_unit),
        ]
        return "  ·  ".join(parts)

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
        return {"point": self.point, "x": position[0], "y": position[1]}

    # ------------------------------------------------------------- moves
    def _dragged(self, *_args) -> None:
        if self._syncing or not self._shown:
            return
        position = self.target.pos()
        if self.is_image():
            readout = self._readout()
            if readout is None:
                return
            self.column = _nearest(readout.x, position.x())
            self.row = _nearest(readout.y, position.y())
        else:
            item = self._trace(self._current_traces())
            if item is None:
                return
            self.point = self._nearest_point(item, position)
        self.refresh()

    def _nearest_point(self, item, position: QPointF) -> int:
        """The trace's point under ``position``: the nearest in x when x
        only grows or only falls (the cursor follows the mouse along the
        trace), else the nearest on screen."""
        xs, ys = item.getOriginalDataset()
        xs = np.asarray(xs, dtype=np.float64)
        ys = np.asarray(ys, dtype=np.float64)
        steps = np.diff(xs[np.isfinite(xs)])
        if steps.size and (np.all(steps >= 0) or np.all(steps <= 0)):
            return _nearest(xs, position.x())
        width, height = self.view_box.viewPixelSize()
        width = width or 1.0
        height = height or 1.0
        with np.errstate(invalid="ignore"):
            distance = np.hypot(
                (xs - position.x()) / width, (ys - position.y()) / height
            )
        if not np.isfinite(distance).any():
            return self.point
        return int(np.nanargmin(distance))

    def move_to(self, x: float, y: float | None = None) -> None:
        """Put the cursor at the pixel or point nearest to (x, y)."""
        if self.is_image():
            readout = self._readout()
            if readout is None:
                return
            self.column = _nearest(readout.x, x)
            if y is not None:
                self.row = _nearest(readout.y, y)
        else:
            item = self._trace(self._current_traces())
            if item is None:
                return
            if y is None:
                xs, _ys = item.getOriginalDataset()
                self.point = _nearest(np.asarray(xs, dtype=np.float64), x)
            else:
                self.point = self._nearest_point(item, QPointF(x, y))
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
            if right:
                sign = self._screen_sign(readout.x, self.column, horizontal=True)
                self.column = max(0, min(columns - 1, self.column + sign * right))
            if down:
                sign = self._screen_sign(readout.y, self.row, horizontal=False)
                self.row = max(0, min(rows - 1, self.row + sign * down))
        elif right:
            item = self._trace(self._current_traces())
            if item is None:
                return
            xs, _ys = item.getOriginalDataset()
            sign = self._screen_sign(np.asarray(xs, dtype=np.float64), self.point, horizontal=True)
            self.point = max(0, min(len(xs) - 1, self.point + sign * right))
        self.refresh()

    def _screen_sign(self, coords, index: int, *, horizontal: bool) -> int:
        """+1 when the next index lies right of (below) this one on screen."""
        coords = np.asarray(coords, dtype=np.float64)
        if coords.size < 2:
            return 1
        low = max(0, min(index, coords.size - 2))
        increasing = coords[low + 1] >= coords[low]
        if horizontal:
            inverted = self.view_box.xInverted()
            return 1 if increasing != inverted else -1
        # Screen y grows downwards; data y upwards unless inverted.
        inverted = self.view_box.yInverted()
        return 1 if increasing == inverted else -1

    def _make_shortcuts(self, widget: QWidget) -> None:
        image = self.is_image()
        base = "Alt+" if image else ""
        moves = [("Left", -1, 0), ("Right", 1, 0)]
        if image:
            moves += [("Up", 0, -1), ("Down", 0, 1)]
        for key, right, down in moves:
            for shift, factor in (("", 1), ("Shift+", 10)):
                shortcut = QShortcut(QKeySequence(f"{shift}{base}{key}"), widget)
                shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
                shortcut.activated.connect(
                    lambda r=right * factor, d=down * factor: self.step(r, d)
                )
                shortcut.setEnabled(False)
                self._shortcuts.append(shortcut)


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
