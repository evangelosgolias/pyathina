"""Cursors A, B, C and D of a graph of curves (⌘I), in the pairs A, B and C, D.

The strip under the graph, the marks and the menu are those of an image window
(pyathina.image_cursors). A cursor sits on a point of a curve, or it is free,
as in Igor's info panel: then it is at a place of the plot, reads there what
the axes say, and keeps the place when the axes change. The list beside its
letter has the curves and "Free".

What the user chose is kept: the curve itself, and the point on it for each
quantity the x axis can show. Everything else is worked out from that each
time. So a curve that is hidden, empty or shorter for a while has no mark and
no reading, and the cursor is back at its place with it.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QPointF, Qt, pyqtSignal
from PyQt6.QtWidgets import QComboBox, QMenu

from pyathina import plot_options
from pyathina.image_cursors import CursorRow, NoStep, StripCursor, StripCursors, steps_between
from pyathina.info_cursor import (
    CURSOR_COLOR,
    PointReading,
    Quantity,
    _nearest,
    _smallest,
    digits_apart,
    from_view,
    log_axes,
    move_shortcuts,
    to_view,
)
from pyathina.qt_signals import signals_blocked

FREE = "free"  # in place of a curve
_NEAR = 15.0  # screen pixels: a drag this near the curve it began on stays there
# Seen on white and on black, unlike some of those for images.
COLORS = {
    "Green": CURSOR_COLOR,
    "Red": "#dc2626",
    "Blue": "#2563eb",
    "Ochre": "#ca8a04",
    "Violet": "#9333ea",
    "Grey": "#7c838c",
}


@dataclass
class GraphCurve:
    """A curve of a graph, as its cursors need it."""

    item: pg.PlotDataItem
    name: str  # as the legend has it
    missing: str = ""  # why it cannot be read now
    view: pg.ViewBox | None = None  # another than the graph's: its y axis is the one on the right
    own_x: tuple[str, str] | None = None  # name and unit of its x, where the axis counts something else


@dataclass
class _Place:
    """The point the user chose, on this curve (``of``)."""

    of: tuple
    point: int
    x: float  # for another curve


def reached(xs: np.ndarray, x: float) -> np.ndarray:
    """The points whose part of the curve, half way to the next ones, has
    ``x``; beyond all of them the nearest. One where x only rises or only
    falls, one for each way on a loop, a few where recorded energies jitter."""
    half = (xs[:-1] + xs[1:]) / 2.0
    before, after = np.append(xs[:1], half), np.append(half, xs[-1:])
    low, high = (pick(xs, pick(before, after)) for pick in (np.minimum, np.maximum))
    found = np.flatnonzero((low <= x) & (x <= high))
    if found.size:
        return found
    away = np.abs(xs - x)
    return np.flatnonzero(away == away.min())


class _CurveBox(QComboBox):
    """A list that can say whether it is open. (The Mac's own one is no widget
    of Qt: showPopup() comes back when it is closed.)"""

    closed = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.is_open = False

    def showPopup(self) -> None:  # noqa: N802 (Qt API)
        self.is_open = True
        super().showPopup()
        if not self.view().isVisible():
            self._has_closed()

    def hidePopup(self) -> None:  # noqa: N802 (Qt API)
        super().hidePopup()
        self._has_closed()

    def _has_closed(self) -> None:
        if self.is_open:
            self.is_open = False
            self.closed.emit()


class GraphCursorRow(CursorRow):
    """The line of a cursor on a graph: with the list of the curves, and with
    y as a field while the cursor is free."""

    where = "graph"
    keys = "The arrow keys move it by a point, a free one by a pixel of the screen"
    trace_chosen = pyqtSignal(object)  # the curve's item, or FREE

    def __init__(self, letter: str) -> None:
        super().__init__(letter)
        self.cmb_trace = _CurveBox()
        self.cmb_trace.setAccessibleName(f"Curve of cursor {letter}")
        self.cmb_trace.activated.connect(self._activated)
        self.layout().insertWidget(1, self.cmb_trace)
        self._names: list[str] | None = None
        self._entries: list = []  # the items, a line, FREE

    def _activated(self, index: int) -> None:
        self.trace_chosen.emit(self._entries[index])

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        """The list takes its part of the line, whatever the names: in a
        narrow window y would have no room beside it. (It opens wide enough.)"""
        super().resizeEvent(event)
        self.cmb_trace.setFixedWidth(min(max(52, round(0.23 * self.width())), 150))

    def set_curves(self, curves: list[GraphCurve], current) -> None:
        """``current``: the item of the cursor's curve, FREE or None."""
        box = self.cmb_trace
        if box.is_open:
            return  # what is clicked is what is read there
        names = [curve.name for curve in curves]
        with signals_blocked(box):
            if names != self._names:
                self._names = names
                box.clear()
                box.addItems(names)
                if names:
                    box.insertSeparator(len(names))
                box.addItem("Free")
                # (Only the Mac opens a list wider than its box.)
                box.view().setMinimumWidth(min(box.view().sizeHintForColumn(0) + 30, 500))
            self._entries = [*(curve.item for curve in curves), *([None] if curves else []), FREE]
            box.setCurrentIndex(-1 if current is None else self._entries.index(current))
        box.setToolTip(f"{box.currentText()}\nThe curve the cursor sits on; Free: anywhere in the graph")

    def set_reading(self, reading: PointReading | None, nothing: str) -> None:
        free = reading is not None and reading.index == "free"
        self.takes = "the cursor goes there" if free else "the cursor goes to the nearest point"
        self.names["y"].setVisible(free)
        self.fields["y"].setVisible(free)
        super().set_reading(reading, nothing)
        if free:
            self.names["y"].setText(self._name_of_y(reading))

    def _name_of_y(self, reading: PointReading) -> str:
        name = self.names["y"].text()
        return f"{name} ({reading.side})" if reading.side else name

    def forms(self, reading: PointReading) -> list[list[str]]:
        y = reading.y
        if reading.index == "free":  # its number is in the field
            return [[y.unit], [""]]
        name = self._name_of_y(reading)
        return [[f"{name} {y.bare()}", reading.index], [f"{name} {y.bare()}"], [y.bare()], [y.number()]]

    def value_of(self, reading: PointReading):
        return "" if reading.index == "free" else reading.y.value


class GraphCursor(StripCursor):
    """One of the cursors A to D of a graph."""

    free = False
    _at = (0.5, 0.5)  # a free one: its place in the plot, from the left and from the top
    _trace_item = None  # the curve the user chose
    _began_on = None  # and the one it was on when a drag began
    _why = ""  # there is no reading

    def _make_parts(self, *args) -> None:
        self._places: dict[str, _Place] = {}  # by what the x axis shows
        super()._make_parts(*args)
        self.bar.trace_chosen.connect(self._choose_trace)
        self.bar.cmb_trace.closed.connect(self.schedule_refresh)

    def show(self) -> None:
        """Where it was when that is still seen, else in the middle, on a
        curve that is there."""
        if not self.is_shown():
            curve = self._curve()
            place = self._place_now() if curve is not None else None
            if place is None or not self.cursors.is_on(place[0]):
                self._placed = False
            if curve is None:
                self._trace_item = None
        super().show()

    def _show_parts(self, shown: bool) -> None:
        if not shown:
            self.free = False  # it comes back on a curve
            self._began_on = None
        super()._show_parts(shown)

    def schedule_refresh(self, *_args) -> None:
        self.cursors.schedule_refresh()

    # ------------------------------------------------- what the user chose
    def _curve(self, curves: list[GraphCurve] | None = None) -> GraphCurve | None:
        """The curve it is on, when that can be read now."""
        curves = self.cursors.curves() if curves is None else curves
        return next((one for one in curves if one.item is self._trace_item and not one.missing), None)

    def _trace(self, _traces):
        curve = self._curve()
        return None if curve is None else curve.item

    def _shows(self, item=None) -> tuple[str, tuple]:
        """What the x axis counts of a curve (its own one), and what a number
        of a point is good for: the curve, whose spectrum has no frequency 0 on
        a log axis. A place on one quantity says nothing of a place on another."""
        item = self._trace_item if item is None else item
        modes = plot_options.curve_modes(item)
        if modes["phasemapMode"]:
            return "signal", (item,)
        if modes["fftMode"]:
            return "frequency", (item, bool(log_axes(self.plot)[0]))
        return "x", (item,)

    @property
    def point(self) -> int:
        """The point chosen on the curve. Of a place chosen on another curve:
        the one with the nearest x."""
        place = None if self._trace_item is None else self._places.get(self._shows()[0])
        if place is None:
            return 0
        if place.of != self._shows()[1] and (curve := self._curve()) is not None:
            return self._drawn_beside(curve, self._x_of(place))
        return place.point

    @point.setter
    def point(self, point: int) -> None:
        if (curve := self._curve()) is not None:
            self._put_on(curve, point)

    def _put_on(self, curve: GraphCurve, point: int) -> None:
        self._trace_item = curve.item
        xs, _ys = plot_options.curve_drawn(curve.item)
        if 0 <= point < len(xs):
            shown, of = self._shows()
            self._places[shown] = _Place(of, int(point), float(xs[point]))

    def _x_of(self, place: _Place) -> float:
        """Where its curve has the point now: the curve can have got another
        scale since. The x it had, when the curve does not show it."""
        item, *log = place.of
        now, (_item, *log_now) = self._shows(item)
        if self._places.get(now) is place:
            xs, _ys = plot_options.curve_drawn(item)
            point = place.point + sum(log) - sum(log_now)  # (a log axis leaves out frequency 0)
            if xs is not None and 0 <= point < len(xs):  # (None: an empty curve)
                return float(xs[point])
        return place.x

    def _keep_place(self, curve: GraphCurve) -> None:
        """After a reading: for when the curve is empty or another is chosen."""
        place = self._places.get(self._shows()[0])
        if place is not None and place.of[0] is curve.item:
            place.x = self._x_of(place)
        else:
            self._put_on(curve, self.point)

    @property
    def _placed(self) -> bool:
        return self.free or self._trace_item is not None and self._shows()[0] in self._places

    @_placed.setter
    def _placed(self, placed: bool) -> None:
        if not placed and self._trace_item is not None:
            self._places.pop(self._shows()[0], None)

    def _place_in_view(self) -> None:
        """In the middle of the view, on a point that is drawn."""
        if self._placed:
            return
        curves = self.cursors.curves()
        if self._trace_item is None:
            curve = next((one for one in curves if not one.missing), None)
        else:
            curve = self._curve(curves)
        if curve is not None:
            middle = from_view(self._view_center()[0], log_axes(self.plot)[0])
            if (place := getattr(curve.item, "place", None)) is not None:
                middle = float(place.data_x(middle))
            self._trace_item = curve.item
            self._put_on(curve, self._drawn_beside(curve, middle))

    # -------------------------------------------------- on a curve, or free
    def _choose_trace(self, chosen) -> None:
        """An entry of the list."""
        self.cursors.set_active(self)
        curve = next((one for one in self.cursors.curves() if one.item is chosen and not one.missing), None)
        if chosen == FREE:
            self.set_free(True)
        elif curve is None:
            self.cursors.say("That curve is not in the graph now.")
        else:
            was_free, place = self.free, QPointF(self.target.pos())
            self.set_free(False)
            if was_free:
                self._put_on(curve, self._under(curve, place))
            else:
                self._trace_item = curve.item
                if self._placed:  # (Its end, when it is shorter now.)
                    x = self._x_of(self._places[self._shows()[0]])
                    self._put_on(curve, self.point if self._has_point(curve) else self._drawn_beside(curve, x))
            self.refresh()
        self.plot.getViewWidget().setFocus()  # the arrow keys are for the cursor again

    def _has_point(self, curve: GraphCurve) -> bool:
        xs, ys = self._points(curve)
        return self.point < len(xs) and math.isfinite(xs[self.point]) and math.isfinite(ys[self.point])

    def set_free(self, free: bool) -> None:
        """Free where it is, or back on its curve at the point there."""
        if free == self.free or not self._shown:
            return
        place = QPointF(self.target.pos())
        if free:
            seen = self.target.isVisible()
            self.free = True
            self._put(place if seen else QPointF(*self._view_center()))
        else:
            self.free = False
            self._take_place(place)
        self.cursors.set_active(self)
        self.cursors.arrange()  # the keys
        self.refresh()

    def _put(self, place: QPointF) -> bool:
        """A free cursor to a place of the view, or to the edge; whether it
        is in the plot."""
        area = self.view_box.rect()
        local = self.view_box.mapFromView(place)
        at = (
            (local.x() - area.left()) / (area.width() or 1.0),
            (local.y() - area.top()) / (area.height() or 1.0),
        )
        self._at = tuple(min(max(part, 0.0), 1.0) for part in at)
        return all(abs(part - kept) < 1e-6 for part, kept in zip(at, self._at))

    def _free_place(self) -> QPointF:
        """Where a free cursor is, in the view."""
        area = self.view_box.rect()
        return self.view_box.mapToView(
            QPointF(area.left() + self._at[0] * area.width(), area.top() + self._at[1] * area.height())
        )

    def _free_values(self, place: QPointF) -> tuple[Quantity, Quantity]:
        """What the axes say at a place of the view, to a millionth of a
        screen pixel: a typed 708.2 comes back from the screen as
        708.2000000000001, and the Δx to a point at 708.2 is 0."""
        found = []
        sides = ("bottom", "left")
        names = plot_options.names_drawn(plot_options.modes_on(self.plot), *map(self._axis_name, sides))
        for letter, side, (name, unit), at, (low, high), log in zip(
            "xy", sides, names, (place.x(), place.y()), self.view_box.viewRange(), log_axes(self.plot)
        ):
            scale = float(self.plot.getAxis(side).scale)
            # (As the axes turn to log the view still has the old range.)
            value = from_view(min(at, 300.0) if log else at, log) * scale
            step = 1e-9 * abs(high - low) * abs(value if log else scale)
            digits = 7
            if math.isfinite(step) and step > 0.0:
                value = round(value, -math.floor(math.log10(step))) + 0.0  # (not -0)
                digits = digits_apart((value - 1e6 * step, value, value + 1e6 * step), 1)
            found.append(Quantity(name or letter, value, unit, digits))
        return tuple(found)

    # ------------------------------------------------------------- reading
    def _read_point(self) -> PointReading | None:
        curves = self.cursors.curves()
        two_axes = any(curve.view is not None and not curve.missing for curve in curves)
        own = next((curve for curve in curves if curve.item is self._trace_item), None)
        self.bar.set_curves(
            [curve for curve in curves if not curve.missing or curve is own],
            FREE if self.free else None if own is None else own.item,
        )
        self._watch_trace(None if own is None else own.item)
        if self.free:
            place = self._free_place()
            self._set_target(place.x(), place.y())
            self.target.show()
            return PointReading("free", *self._free_values(place), "left" if two_axes else "")
        self._why = "No trace" if own is None else own.missing
        values = None if self._why else self._values_at_point(own)
        place = None if values is None else self._place_now()
        if place is not None:
            self._set_target(place[0].x(), place[0].y())
        self.target.setVisible(place is not None)
        if values is None:
            return None
        self._keep_place(own)
        side = "" if not two_axes else "left" if own.view is None else "right"
        return PointReading(f"point {self.point}", *values, side)

    def _nothing(self) -> str:
        return self._why

    def _x_scale(self, item) -> float:
        """What the x drawn of a curve is multiplied by. Plot Options do not
        change the curve of Compare: where the axis counts frequencies or the
        signal, its x still has the scale of the data."""
        axis = self.plot.getAxis("bottom")
        own = self._shows(item)[0] == "x" and not plot_options.shows_own_x(self.plot)
        return float(getattr(axis, "data_scale", axis.scale) if own else axis.scale)

    def _values_at_point(self, curve: GraphCurve) -> tuple[Quantity, Quantity] | None:
        """x and y there as the curve's axes count them."""
        xs, ys = plot_options.curve_drawn(curve.item)
        point = self.point
        if not len(xs):
            self._why = "Curve not drawn"
        elif point >= len(xs):
            self._why = f"No point {point}: the curve has {len(xs)} now"
        if self._why:
            return None
        side = "left" if curve.view is None else "right"
        names = plot_options.names_drawn(
            plot_options.curve_modes(curve.item), curve.own_x or self._axis_name("bottom"), self._axis_name(side)
        )
        across, up = self._x_scale(curve.item), float(self.plot.getAxis(side).scale)
        (x_name, x_unit), (y_name, y_unit) = names
        xs = np.asarray(xs, dtype=np.float64) * across
        return (
            Quantity(x_name or "x", float(xs[point]), x_unit, digits_apart(xs, point)),
            Quantity(y_name or "y", float(ys[point]) * up, y_unit),
        )

    def values(self) -> dict:
        if self.free:
            x, y = self._free_values(self._free_place())
            return {"x": x.value, "y": y.value}
        self._why = ""
        curve = self._curve()
        found = None if curve is None else self._values_at_point(curve)
        return {} if found is None else {"point": self.point, "x": found[0].value, "y": found[1].value}

    # --------------------------------------------------------------- moves
    def _points(self, curve: GraphCurve) -> tuple[np.ndarray, np.ndarray]:
        """Its points where the graph's own view has them (NaN: not drawn).
        Compare's view is as large, with another range of y."""
        xs, ys = self._points_in_view(curve.item)
        if curve.view is not None:
            low, high = curve.view.viewRange()[1]
            start, end = (
                self.view_box.mapSceneToView(curve.view.mapViewToScene(QPointF(0.0, y))).y() for y in (low, high)
            )
            ys = start + (end - start) * ((ys - low) / (high - low))
        return xs, ys

    def _drawn_beside(self, curve: GraphCurve, x: float) -> int:
        """The point nearest to this x, of those that are drawn."""
        xs, _ys = plot_options.curve_drawn(curve.item)
        across, up = self._points_in_view(curve.item)
        drawn = np.isfinite(across) & np.isfinite(up)
        return _nearest(np.where(drawn, xs, np.nan), x) if drawn.any() else 0

    def _reached(self, curve: GraphCurve, x: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The numbers of the drawn points at x of the view, and where those
        are (see :func:`reached`)."""
        xs, ys = self._points(curve)
        drawn = np.flatnonzero(np.isfinite(xs) & np.isfinite(ys))
        found = drawn[reached(xs[drawn], x)] if drawn.size else drawn
        return found, xs[found], ys[found]

    def _under(self, curve: GraphCurve, place: QPointF) -> int:
        """The point for the mouse there: the nearest along x and, of several
        as near, the nearest on the screen. So it chooses the way of a loop,
        and a peak does not hold the cursor."""
        found, xs, ys = self._reached(curve, place.x())
        width, height = self._pixel_size()
        away = np.hypot((xs - place.x()) / width, (ys - place.y()) / height)
        return int(found[np.argmin(away)]) if found.size else self.point

    def _away(self, curve: GraphCurve, place: QPointF) -> float:
        """How far a place of the view is from the line of a curve, in
        screen pixels."""
        xs, ys = self._points(curve)
        width, height = self._pixel_size()
        xs, ys = (xs - place.x()) / width, (ys - place.y()) / height
        across, up = np.diff(xs), np.diff(ys)
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            along = -(xs[:-1] * across + ys[:-1] * up) / (across**2 + up**2)
            along = np.clip(np.nan_to_num(along, nan=0.0), 0.0, 1.0)
            away = np.concatenate([np.hypot(xs, ys), np.hypot(xs[:-1] + along * across, ys[:-1] + along * up)])
        away = away[np.isfinite(away)]
        return float(away.min()) if away.size else math.inf

    def take(self, both: bool) -> None:
        super().take(both)
        self._began_on = self._trace_item

    def drop(self) -> None:
        self._began_on = None
        super().drop()

    def _take_place(self, place: QPointF) -> None:
        """As in Igor: another curve is looked for only where the place is
        not near the cursor's own, the one the drag began on. A letter from
        the strip takes the nearest."""
        if self.free:
            self._put(place)
            return
        curves = [curve for curve in self.cursors.curves() if not curve.missing]
        if not curves:
            return
        began = self._trace_item if self._began_on is None else self._began_on
        own = None if self.cursors.is_placing() else next((one for one in curves if one.item is began), None)
        if own is None or len(curves) > 1 and self._away(own, place) > _NEAR:
            away = [self._away(curve, place) for curve in curves]
            if own is None or min(away) <= _NEAR:
                own = curves[away.index(min(away))]
        self._put_on(own, self._under(own, place))

    def step(self, right: int = 0, down: int = 0) -> None:
        if not (self._shown and self.free):
            if self.reading is not None:
                super().step(right, down)
            return
        area = self.view_box.rect()
        self._put(self.view_box.mapToView(QPointF(
            area.left() + self._at[0] * area.width() + right, area.top() + self._at[1] * area.height() + down
        )))
        self.refresh()

    def _place_now(self):
        """(x and y in the view, the point); None without a place."""
        if self.free:
            return self._free_place(), None
        curve = self._curve()
        if curve is None or not self._placed or not self._has_point(curve):
            return None
        xs, ys = self._points(curve)
        return QPointF(xs[self.point], ys[self.point]), self.point

    def _room(self) -> list[tuple[float, float]]:
        """How far this one can go from its start along x and y of the view:
        to the edge of the plot, or to the ends of its curve."""
        start, _point = self._start
        if self.free:
            ends = self.view_box.viewRange()
        else:
            xs, ys = self._points(self._curve())
            xs = xs[np.isfinite(xs) & np.isfinite(ys)]
            ends = [(xs.min(), xs.max()) if xs.size else (start.x(),) * 2, (-math.inf, math.inf)]
        return [(float(low) - at, float(high) - at) for (low, high), at in zip(ends, (start.x(), start.y()))]

    def _move_together(self, place: QPointF) -> None:
        if any(cursor._place_now() is None for cursor in self._together):
            return  # its curve went meanwhile
        start = self._start[0]
        moves = [place.x() - start.x(), place.y() - start.y()]
        for cursor in self._together:
            moves = [min(max(move, low), high) for move, (low, high) in zip(moves, cursor._room())]
        for cursor in self._together:
            start, point = cursor._start
            there = QPointF(start.x() + moves[0], start.y() + moves[1])
            if cursor.free:
                cursor._put(there)
            else:
                # Along x only. Of several as near the one nearest to its
                # start along the curve: on a loop it stays on its way.
                curve = cursor._curve()
                found, _xs, _ys = cursor._reached(curve, there.x())
                cursor._put_on(curve, int(found[np.argmin(np.abs(found - point))]))

    def _go_to(self, axis: str, value: float, name: str) -> None:
        number = 0 if axis == "x" else 1
        scale = float(self.plot.getAxis(("bottom", "left")[number]).scale)
        unit = (self.reading.x, self.reading.y)[number].unit
        typed = Quantity(name, value, unit, 10).text()
        if self.free:
            drawn = to_view(value / scale, log_axes(self.plot)[number])
            if not math.isfinite(drawn):
                self.bar.fields[axis].put_back()
                self.cursors.say(f"Cursor {self.letter} stays: {typed} has no place on a log axis.")
                return
            place = self._free_place()
            place.setX(drawn) if number == 0 else place.setY(drawn)
            inside = self._put(place)
            self.refresh()
            if not inside:
                edge = replace((self.reading.x, self.reading.y)[number], name=name).text()
                self.cursors.say(f"{typed} is outside the graph: cursor {self.letter} is at its edge, {edge}.")
            return
        curve = self._curve()
        if curve is None:
            return
        xs = np.asarray(plot_options.curve_drawn(curve.item)[0], dtype=np.float64) * self._x_scale(curve.item)
        with np.errstate(invalid="ignore"):
            distance = np.abs(xs - value)
        if not np.isfinite(distance).any():
            self.bar.fields[axis].put_back()
            return
        self.point = _smallest(distance, self.point)
        self.refresh()
        now = replace(self.reading.x, name=name).text()
        as_shown = replace(self.reading.x, value=value).number() == self.reading.x.number()
        if not (as_shown or np.nanmin(xs) <= value <= np.nanmax(xs)):
            self.cursors.say(f"{typed} is outside the curve: cursor {self.letter} is at its end, {now}.")
        elif self.target.isVisible() and not self.cursors.is_on(self.target.pos(), 1.0):
            self.cursors.say(f"Cursor {self.letter} is at {now}, outside the part of the graph that is shown.")


class GraphCursors(StripCursors):
    """Those of the graph of a profile. ``curves`` returns what is in the
    graph, hidden or empty ones too; ``beside`` is the view of a curve with an
    axis of its own."""

    row = GraphCursorRow
    look_key = "graph_cursors/look"
    colors = COLORS

    def __init__(
        self, plot: pg.PlotItem, curves: Callable[[], list[GraphCurve]], beside: pg.ViewBox | None = None, **widgets
    ) -> None:
        self.curves = curves
        # ↑ and ↓ only in the graph itself, and only for a free cursor: the
        # boxes of numbers in the window have them too.
        self._upright: list = []
        super().__init__(plot, **widgets)
        self._upright = move_shortcuts(plot.getViewWidget(), self._step, keys=("Up", "Down"))
        for view in filter(None, (self.view_box, beside)):
            for signal in (view.sigRangeChanged, view.sigStateChanged, view.sigResized):
                signal.connect(self._axes_moved)

    def _make_cursor(self, letter: str) -> GraphCursor:
        cursor = GraphCursor(self, letter)
        # After ↵ the arrow keys are for the cursor.
        for field in cursor.bar.fields.values():
            field.returnPressed.connect(lambda: self.plot.getViewWidget().setFocus(Qt.FocusReason.OtherFocusReason))
        return cursor

    def is_placing(self) -> bool:
        return self._placing

    def _set_keys(self) -> None:
        super()._set_keys()
        for shortcut in self._upright:
            shortcut.setEnabled(bool(self._used) and self._used[-1].free)

    def _axes_moved(self, *_args) -> None:
        """At once, or a free cursor would jump along while the graph is
        zoomed, and one on a curve of the other view beside its curve."""
        for cursor in self.cursors.values():
            if cursor.is_shown() and (cursor.free or (curve := cursor._curve()) is not None and curve.view is not None):
                cursor.refresh()

    def refresh(self) -> None:
        """A curve that was taken out of the graph takes its cursors along,
        as in Igor."""
        there = {id(curve.item) for curve in self.curves()}
        gone = [cursor for cursor in self.cursors.values() if id(cursor._trace_item) not in there]
        sat = [cursor for cursor in gone if cursor._trace_item is not None and cursor.is_shown() and not cursor.free]
        letters = [cursor.letter for cursor in sat]
        for cursor in gone:
            cursor._trace_item = None
        if letters:
            self.remove("".join(letters))
            which = f"Cursor {letters[0]}" if len(letters) == 1 else f"Cursors {', '.join(letters)}"
            self.say(f"{which} went with the curve that was taken out of the graph.")
        super().refresh()

    @staticmethod
    def difference(first: PointReading, second: PointReading) -> tuple[list, list]:
        """Δx and Δy, each only between two of one quantity on one axis: no
        unit is converted here."""
        lines = []
        both = ((first.x, second.x), (first.y, second.y))
        for step, (here, there) in zip(steps_between(first, second), both):
            if here is first.y and first.side != second.side:
                step = NoStep(f"{step.name}: other axis", f"No {step.name}: one is on the left axis, one on the right")
            elif here.unit != there.unit:
                units = " and ".join(quantity.unit or "no unit" for quantity in (here, there))
                step = NoStep(f"{step.name}: other unit", f"No {step.name}: the units are {units}")
            elif here.name != there.name:
                step = NoStep(f"{step.name}: other quantity", f"No {step.name}: one is {here.name}, one {there.name}")
            lines.append([step])
        return tuple(lines)

    def _add_own(self, menu: QMenu, pair: str, add: Callable) -> None:
        for letter in pair:
            cursor = self.cursors[letter]
            add(menu, f"Free {letter}", cursor.free, lambda cursor=cursor: cursor.set_free(not cursor.free)).setEnabled(
                cursor.is_shown()
            )
        menu.addSeparator()
