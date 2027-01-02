"""Point trace: where a profile graph points on its image.

A line, XPS or plane profile samples the image along a line. With **Point
trace** on (the default; Preferences > Plots can change it), the mouse over
the graph shows a dot on the image
at the sample under it: the graph's sample nearest to the mouse, along the
line from its start (or, for XPS, from low to high kinetic energy). With
Measure on, the two cursors show as dots too, in their colors (red cursor 1,
blue cursor 2).

``PointTrace`` sits on the graph: it follows the mouse and the cursors and
sends the dots, in the image's coordinates, with ``changed``. The app hands
them to the image the profile comes from, whose ``set_point_trace`` draws
them with ``PointTraceMarks``; dots from several graphs on one image (a line
and a plane profile of the same line) show together.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QEvent, QObject, QPointF, pyqtSignal
from PyQt6.QtWidgets import QWidget

from pyathina.drawing import above_drawing
from pyathina.info_cursor import from_view, log_axes, to_view
from pyathina.plot_defaults import plot_defaults
from pyathina.plot_options import boxes, curve_in_view, shows_own_x
from pyathina.profile_style import AS_IT_IS
from pyathina.profile_measurement import CURSOR_COLORS
from pyathina.toolbar import ToolButton

HOVER_COLOR = "#e040fb"
# How each kind of dot looks on the image (and the hover dot on the graph).
DOT_STYLES = {
    "hover": {"color": HOVER_COLOR, "size": 12},
    "cursor1": {"color": CURSOR_COLORS[0], "size": 11},
    "cursor2": {"color": CURSOR_COLORS[1], "size": 11},
}
_RING = "#ffffff"


def nearest_sample(samples, value: float) -> int | None:
    """The sample nearest to ``value``; None when there is none or the value
    lies more than half a step beyond the samples' range."""
    xs = np.asarray(samples, dtype=np.float64)
    finite = np.isfinite(xs)
    if xs.size == 0 or not finite.any() or not np.isfinite(value):
        return None
    low, high = float(xs[finite].min()), float(xs[finite].max())
    half_step = 0.5 * (high - low) / max(1, int(finite.sum()) - 1)
    if value < low - half_step or value > high + half_step:
        return None
    with np.errstate(invalid="ignore"):
        distance = np.abs(xs - float(value))
    return int(np.nanargmin(distance))


def sample_fraction(index: int, count: int) -> float:
    """How far sample ``index`` of ``count`` lies along the line, 0 to 1."""
    return float(index) / float(count - 1) if count > 1 else 0.0


def axis_fraction(samples, value: float) -> float | None:
    """How far along the line the graph position ``value`` lies (0 at the
    first sample, 1 at the last), between samples too; None outside them."""
    xs = np.asarray(samples, dtype=np.float64)
    finite = np.isfinite(xs)
    if xs.size == 0 or not finite.any() or not np.isfinite(value):
        return None
    indices = np.flatnonzero(finite).astype(np.float64)
    values = xs[finite]
    if values.size == 1:
        return 0.0 if np.isclose(value, values[0]) else None
    if value < values.min() or value > values.max():
        return None
    steps = np.diff(values)
    if np.all(steps >= 0.0):
        index = float(np.interp(value, values, indices))
    elif np.all(steps <= 0.0):
        index = float(np.interp(value, values[::-1], indices[::-1]))
    else:
        index = float(indices[int(np.argmin(np.abs(values - value)))])
    return index / float(xs.size - 1)


def point_on_line(line, fraction: float) -> tuple[float, float]:
    """The point ``fraction`` of the way from the line's start to its end."""
    (x0, y0), (x1, y1) = line
    f = min(max(float(fraction), 0.0), 1.0)
    return float(x0) + f * (float(x1) - float(x0)), float(y0) + f * (float(y1) - float(y0))


def dot_spot(x: float, y: float, kind: str) -> dict:
    """A ScatterPlotItem spot for a dot: filled, with a white ring."""
    style = DOT_STYLES.get(kind, DOT_STYLES["hover"])
    return {
        "pos": (float(x), float(y)),
        "size": style["size"],
        "symbol": "o",
        "brush": pg.mkBrush(style["color"]),
        "pen": pg.mkPen(_RING, width=1.5),
    }


class PointTraceMarks:
    """The dots that profile graphs put on one image or slice."""

    def __init__(self, plot: pg.PlotItem) -> None:
        self.item = pg.ScatterPlotItem(pxMode=True)
        self.item.setZValue(66)
        self.item.hide()
        plot.addItem(self.item, ignoreBounds=True)
        above_drawing(plot.getViewBox(), self.item)  # over drawn objects
        self._dots: dict[object, list[tuple[float, float, str]]] = {}

    def set_dots(self, source, dots) -> None:
        """Show ``dots`` [(x, y, kind)] for ``source`` (a graph window),
        in place of its earlier ones; [] removes them."""
        dots = [(float(x), float(y), str(kind)) for x, y, kind in dots or []]
        if dots:
            self._dots[source] = dots
        else:
            self._dots.pop(source, None)
        spots = [
            dot_spot(x, y, kind)
            for source_dots in self._dots.values()
            for x, y, kind in source_dots
        ]
        try:
            self.item.setData(spots=spots)
            self.item.setVisible(bool(spots))
        except RuntimeError:  # the image is closing
            pass

    def dots(self) -> list[tuple[float, float, str]]:
        return [dot for dots in self._dots.values() for dot in dots]


def point_trace_marks(owner, plot: pg.PlotItem) -> PointTraceMarks:
    """``owner``'s marks, made the first time."""
    marks = getattr(owner, "_point_trace_marks", None)
    if marks is None:
        marks = PointTraceMarks(plot)
        owner._point_trace_marks = marks
    return marks


def point_trace_button() -> ToolButton:
    """The Point trace button of a profile graph, on or off to start with
    as Preferences > Plots says (on unless changed there)."""
    button = ToolButton(
        "Point trace", "laser", checkable=True,
        tooltip="Point trace: the mouse over the graph shows its point on "
        "the image as a dot; with Measure on, the two cursors show as red "
        "and blue dots",
    )
    button.setChecked(plot_defaults().point_trace)
    return button


class PointTrace(QObject):
    """The Point trace of one profile graph.

    ``samples()`` gives the graph x of each sample along the line (the
    distance, energy, …), in order from the line's start; ``line()`` the
    line's start and end on the image (None without one); ``cursors()`` the
    graph x of the Measure cursors shown (cursor 1 first); ``curve`` the
    traced one, to put the hover dot on it too where it is drawn (None: no dot
    on the graph, as on a plane profile). ``button`` turns it on and off
    (default: a new ``point_trace_button``).
    """

    changed = pyqtSignal(object)  # [(x, y, kind)] on the image; [] none

    def __init__(
        self,
        plot: pg.PlotItem,
        view: QWidget,
        host: QWidget,
        *,
        samples: Callable[[], np.ndarray],
        line: Callable[[], tuple | None],
        cursors: Callable[[], list[float]],
        curve: pg.PlotDataItem | None = None,
        button: ToolButton | None = None,
    ) -> None:
        super().__init__(host)
        self.plot = plot
        self.view_box = plot.getViewBox()
        self._samples = samples
        self._line = line
        self._cursors = cursors
        self._curve = curve
        self._hover_x: float | None = None
        self._last: list = []
        self.button = button or point_trace_button()
        self.button.toggled.connect(self._toggled)
        self.graph_dot = pg.ScatterPlotItem(pxMode=True)
        self.graph_dot.setZValue(60)
        self.graph_dot.not_a_curve = True  # for Export
        self.graph_dot.hide()
        plot.addItem(self.graph_dot, ignoreBounds=True)
        if curve is not None:  # (Transforms change nothing on a plane profile)
            for box in boxes(plot).values():
                box.toggled.connect(self._options_changed)
        plot.scene().sigMouseMoved.connect(self._mouse_moved)
        self._viewport = view.viewport() if hasattr(view, "viewport") else view
        self._viewport.installEventFilter(self)
        self._host = host
        host.installEventFilter(self)

    def is_enabled(self) -> bool:
        return bool(self.button.isChecked())

    def set_enabled(self, enabled: bool) -> None:
        self.button.setChecked(bool(enabled))

    def _toggled(self, _enabled: bool) -> None:
        self._hover_x = None  # the mouse is on the button, not the graph
        self.update()

    def _options_changed(self, _on: bool) -> None:
        self.update()

    # ------------------------------------------------------------- mouse
    def _mouse_moved(self, scene_pos) -> None:
        if not self.is_enabled():
            return
        if self.view_box.sceneBoundingRect().contains(scene_pos):
            # In the graph's units (on a log axis the view holds log10).
            self._hover_x = from_view(
                self.view_box.mapSceneToView(scene_pos).x(), log_axes(self.plot)[0]
            )
        else:
            self._hover_x = None
        self.update()

    def eventFilter(self, watched, event) -> bool:
        kind = event.type()
        if watched is self._viewport and kind == QEvent.Type.Leave:
            self._hover_x = None
            self.update()
        elif watched is self._host and kind == QEvent.Type.Hide:
            self._hover_x = None
            self._emit([])
        elif watched is self._host and kind == QEvent.Type.Show:
            self.update()
        return False

    def _knows_places(self) -> bool:
        """Whether an x of the graph is a place on the line: not a frequency
        of the Fourier transform, nor the signal with Y vs. Y'."""
        return self._curve is None or shows_own_x(self.plot)

    # ------------------------------------------------------------- dots
    def hover_index(self) -> int | None:
        """The sample under the mouse (None when the mouse is away): the
        nearest on screen, so on a log axis the nearest in log10."""
        if self._hover_x is None or not self._knows_places():
            return None
        samples = self._samples_drawn()
        if not log_axes(self.plot)[0]:
            return nearest_sample(samples, self._hover_x)
        with np.errstate(divide="ignore", invalid="ignore"):
            logs = np.where(samples > 0, np.log10(np.abs(samples)), np.nan)
        return nearest_sample(logs, to_view(self._hover_x, True))

    def _samples_drawn(self) -> np.ndarray:
        """The samples where the axis has them: the curve can be moved."""
        samples = np.asarray(self._samples(), dtype=np.float64)
        return getattr(self._curve, "place", AS_IT_IS).on_axes(samples, 0.0)[0]

    def dots(self) -> list[tuple[float, float, str]]:
        """The dots on the image: the hovered sample, then the cursors."""
        if not self.is_enabled() or not self._host.isVisible():
            return []
        line = self._line()
        samples = self._samples_drawn()
        if line is None or samples.size == 0:
            return []
        dots = []
        index = self.hover_index()
        if index is not None:
            dots.append((*point_on_line(line, sample_fraction(index, samples.size)), "hover"))
        for number, x in enumerate(list(self._cursors())[:2] if self._knows_places() else [], start=1):
            fraction = axis_fraction(samples, float(x))
            if fraction is not None:
                dots.append((*point_on_line(line, fraction), f"cursor{number}"))
        return dots

    def update(self) -> None:
        """Work the dots out again (the data, the line or a cursor moved)."""
        self._show_graph_dot()
        self._emit(self.dots())

    def _show_graph_dot(self) -> None:
        index = self.hover_index() if self.is_enabled() else None
        if index is None or self._curve is None:
            self.graph_dot.hide()
            return
        xs, ys = curve_in_view(self._curve)
        if index >= len(xs) or index >= len(ys) or not (np.isfinite(xs[index]) and np.isfinite(ys[index])):
            self.graph_dot.hide()
            return
        x, y = float(xs[index]), float(ys[index])
        if (view := self._curve.getViewBox()) is not None and view is not self.view_box:  # at the right axis
            y = self.view_box.mapSceneToView(view.mapViewToScene(QPointF(0.0, y))).y()
        self.graph_dot.setData(spots=[dot_spot(x, y, "hover")])
        self.graph_dot.show()

    def _emit(self, dots) -> None:
        if dots == self._last:
            return
        self._last = list(dots)
        self.changed.emit(list(dots))
