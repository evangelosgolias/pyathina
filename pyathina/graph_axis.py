"""An axis of a graph or an image with a look of its own: the title, range, ticks
and numbers that the user typed in place of the automatic ones.

Only the look. A typed title is ``LookAxis.own["title"]``; ``labelText`` and
``labelUnits`` stay the real ones, which calculations, conversions and exports
of numbers read. :mod:`pyathina.graph_look` says when an axis takes what was
typed, and what its range is.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QFont, QFontInfo, QFontMetricsF
from PyQt6.QtWidgets import QApplication

from pyathina.formatting import number_texts
from pyathina.graph_text import typed_html
from pyathina.plot_defaults import GRID_ALPHA

if TYPE_CHECKING:
    from pyathina.graph_look import AxesLook

MOST_TICKS = 1000  # more are not drawn
TICK = 9  # pixels
ROOM = 20  # pixels beside the plot for the number at the end of an axis
SIDES = {"grid": "Grid lines", "inside": "Inside", "outside": "Outside", "none": "No ticks"}
KEYS = ("title", "from", "to", "step", "minor", "ticks", "decimals", "size")
GRAPH_AXES = ("bottom", "left")  # x and y, as pyqtgraph numbers them


def taken(key: str, value):
    """What was typed for ``key``, or read from a file; None where it is none."""
    if key == "title":
        return value if isinstance(value, str) and value.strip() else None
    if key == "ticks":
        return value if isinstance(value, str) and value in SIDES else None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if value and not 1e-100 <= abs(value) <= 1e100:  # (also nan)
        return None  # pyqtgraph cannot draw such an axis
    if key == "size":
        return float(value) if 4 <= value <= 72 else None
    if key in ("minor", "decimals"):
        return int(value) if value == int(value) and 0 <= value <= (50 if key == "decimals" else MOST_TICKS) else None
    return float(value) if key != "step" or value > 0 else None


def shown_now(ends, scale: float, log: bool, marks: list[float], numbers: list[tuple], length: float) -> dict:
    """What an axis shows, for the Axis dialog: ``ends`` are its values at its
    start and end, ``marks`` the places of its ticks and ``numbers`` (place,
    text), both along its ``length``."""
    span, now = abs(ends[1] - ends[0]), {}
    values = [(10.0 ** max(-300.0, min(300.0, end)) if log else end) * scale for end in ends]
    apart = abs(values[1] - values[0])
    if apart > 0 and math.isfinite(apart):
        # (To a hundredth of the axis; of a log axis each end by itself. + 0.0: no "-0".)
        now = {
            key: round(value, 2 - math.floor(math.log10(abs(value) if log else apart))) + 0.0
            for key, value in zip(("from", "to"), values)
        }
    if log:
        return now
    places = sorted(place for place, _text in numbers)
    if len(places) > 1:
        gap, start = min((after - before, before) for before, after in zip(places, places[1:]))
        now["step"] = float(f"{gap / length * span * abs(scale):.3g}")
        now["minor"] = sum(start + 0.01 * gap < place < start + 0.99 * gap for place in marks)
    if numbers and all(set(text) <= set("0123456789.-−") for _place, text in numbers):
        now["decimals"] = max(len(text.partition(".")[2]) for _place, text in numbers)
    return now


def usual_size() -> float:
    """Of the text of a graph, in points."""
    return QFontInfo(QApplication.font()).pointSizeF()


def usual_title(axis: pg.AxisItem) -> str:
    """The title athina gives an axis."""
    return f"{axis.labelText} ({axis.labelUnits})" if axis.labelUnits else str(axis.labelText)


class LookAxis(pg.AxisItem):
    """An axis with a look of its own (``own``, see the module)."""

    TICK_INSIDE = TICK  # of an axis nobody changed
    look: AxesLook | None = None
    # Whether it ran from high to low before its range was typed the other way
    # round; None: it was not.
    turned_before: bool | None = None
    _grid_asked: int | float | bool = False
    _step_drawn = 0.0
    width_is_the_least = False  # a fixed width: longer numbers get more
    drawn: tuple = ([], [])  # the places of its ticks, and (place, text) of its numbers

    def __init__(self, *args, **kwargs) -> None:
        self.own: dict = {}
        super().__init__(*args, **kwargs)
        self.setStyle(tickLength=-self.TICK_INSIDE)
        self._usual = {key: self.style[key] for key in ("tickLength", "hideOverlappingLabels")}

    @property
    def level(self) -> bool:
        return self.orientation in ("bottom", "top")

    def setLabel(self, *args, **kwargs) -> None:  # noqa: N802 (pyqtgraph API)
        before = getattr(self, "labelText", ""), getattr(self, "labelUnits", "")
        super().setLabel(*args, **kwargs)
        if self.look is not None and (self.labelText, self.labelUnits) != before:
            self.look.forget(self)

    def setScale(self, scale=1.0) -> None:  # noqa: N802 (pyqtgraph API)
        before = self.scale
        super().setScale(scale)
        if self.look is not None and self.scale != before:
            self.look.forget(self)

    def labelString(self) -> str:  # noqa: N802 (pyqtgraph API)
        kept, title = (self.labelText, self.labelUnits), self.own.get("title")
        if title:
            self.labelText, self.labelUnits = "\0", ""
        try:
            html = super().labelString().replace("\0", typed_html(title or ""))
        finally:
            self.labelText, self.labelUnits = kept
        if "size" not in self.own:
            return html
        # (The size of the numbers: Export graphics sets another for both.)
        return f"<span style='font-size: {self.style['tickFont'].pointSizeF():g}pt'>{html}</span>"

    def _updateLabel(self) -> None:  # noqa: N802 (pyqtgraph API)
        super()._updateLabel()
        if self.own or not getattr(self.look, "on_image", True):
            self.resizeEvent()  # in the middle again: another title stood beside it

    def _more_for_title(self) -> float:
        """pyqtgraph leaves a title 0.8 of its height and puts it 5 pixels
        further out: a large one stood on the numbers."""
        if "size" not in self.own or not self.label.isVisible():
            return 0.0
        return max(0.0, 0.2 * self.label.boundingRect().height() - 5.0)

    def _updateHeight(self) -> None:  # noqa: N802 (pyqtgraph API)
        self._update_room("Height")

    def _updateWidth(self) -> None:  # noqa: N802 (pyqtgraph API)
        self._update_room("Width")

    def _update_room(self, way: str) -> None:
        """A fixed size is the least where something was typed (longer or larger
        numbers stood on the title) and where the graph says so."""
        fixed = getattr(self, f"fixed{way}")
        grows = bool(self.own) or self.width_is_the_least and way == "Width"
        if grows:
            setattr(self, f"fixed{way}", None)
        getattr(super(), f"_update{way}")()
        setattr(self, f"fixed{way}", fixed)
        if grows and self.isVisible():
            room = max(getattr(self, f"maximum{way}")() + self._more_for_title(), fixed or 0.0)
            getattr(self, f"setMaximum{way}")(room)
            getattr(self, f"setMinimum{way}")(room)

    def side(self) -> str:
        """Where its ticks point, as :data:`SIDES`."""
        return self.own.get("ticks") or ("inside" if self._grid_asked is False else "grid")

    @property
    def room(self) -> int:
        """Pixels beside the plot for the number at its end."""
        return round(ROOM * max(1.0, self.own.get("size", 0.0) / usual_size()))

    def typed_numbers(self) -> bool:
        """Whether it may have a number at its very end, which has no room there."""
        return any(key != "title" for key in self.own)

    @property
    def typed_steps(self) -> bool:
        """Whether its ticks stand where the user wants them. (A log axis has
        its own.)"""
        return not self.logMode and ("step" in self.own or "minor" in self.own)

    def setGrid(self, grid) -> None:  # noqa: N802 (pyqtgraph API)
        """pyqtgraph draws grid lines in place of the ticks: what was chosen
        for this axis goes before the box of its menu."""
        self._grid_asked = grid
        lines = round(255 * GRID_ALPHA) if grid is False else grid
        super().setGrid(lines if self.side() == "grid" else False)

    def boundingRect(self) -> QRectF:  # noqa: N802 (pyqtgraph API)
        rect = super().boundingRect()
        if self.grid is False or not self.typed_numbers():
            return rect
        # (Over grid lines pyqtgraph leaves out the numbers at the ends.)
        room = self.room
        return rect.adjusted(-room, 0, room, 0) if self.level else rect.adjusted(0, -room, 0, room)

    def show_own(self) -> None:
        style = dict(self._usual)
        style["tickLength"] = {"inside": -TICK, "outside": TICK, "none": 0}.get(self.own.get("ticks"), style["tickLength"])
        if self.typed_numbers():
            style["hideOverlappingLabels"] = self.room  # pixels it may stand out
        if self.level:  # (2 is pyqtgraph's: 700 ran into the 0 of the left axis)
            style["tickTextOffset"] = 5 if self.typed_numbers() else 2
        size, before = self.own.get("size"), self.style["tickFont"]
        if size != (before and before.pointSizeF()):
            font = None if size is None else QFont(QApplication.font())
            if font is not None:
                font.setPointSizeF(size)
            self.setTickFont(font)
        if size != (before and before.pointSizeF()) or not self.own:
            self.textWidth, self.textHeight = 30, 18  # as pyqtgraph starts: they only grow
        self.setStyle(**style)
        self.setGrid(self._grid_asked)
        self.showLabel(bool(self.own.get("title") or self.labelText or self.labelUnits))
        self._updateLabel()
        self.resizeEvent()

    def tickValues(self, minVal, maxVal, size):  # noqa: N802, N803 (pyqtgraph API)
        own, scale = self.own, float(self.scale)
        if not self.typed_steps:
            return super().tickValues(minVal, maxVal, size)
        first, last = sorted((minVal, maxVal))
        low, high = sorted((first * scale, last * scale))
        step = own.get("step")
        if step is None:
            step = self._step_of_numbers(super().tickValues(minVal, maxVal, size), size)
        self._step_drawn = step / abs(scale)  # (spacings are of what is drawn, before the scale)
        minor = own.get("minor", 3 if f"{step:e}"[0] == "2" else 4)
        levels = []
        for parts in (1, minor + 1) if minor else (1,):
            fine = step / parts
            if (high - low) / fine > MOST_TICKS:
                break
            near = 1e-9 * min(1.0, (high - low) / fine)
            numbers = np.arange(math.ceil(low / fine - near), math.floor(high / fine + near) + 1)
            if parts > 1:
                numbers = numbers[numbers % parts != 0]
            # (One on the end of the axis is on it, not a rounding beyond.)
            levels.append((fine / abs(scale), np.clip(numbers * fine / scale, first, last).tolist()))
        return levels

    def _step_of_numbers(self, levels, size: float) -> float:
        """The step that the numbers have by themselves: as pyqtgraph, those of
        the next finer ticks are written, too, while they have room."""
        metrics = QFontMetricsF(self.style["tickFont"] or QApplication.font())
        step, count, filled = 0.0, 0, 0.0
        for spacing, values in levels[: self.style["maxTextLevel"] + 1]:
            texts = pg.AxisItem.tickStrings(self, values, self.autoSIPrefixScale * self.scale, spacing)
            filled += sum(metrics.horizontalAdvance(text) if self.level else 0.8 * metrics.height() for text in texts)
            if step and any(count >= most and filled / size >= share for most, share in self.style["textFillLimits"]):
                break
            step, count = abs(spacing * self.scale), count + len(values)
        return step

    def tickStrings(self, values, scale, spacing):  # noqa: N802 (pyqtgraph API)
        own = self.own
        if self.logMode:
            return super().tickStrings(values, scale, spacing)
        if self.typed_steps and spacing < 0.999 * self._step_drawn:
            return [None] * len(values)
        shown = [value * scale for value in values]
        if "decimals" in own:
            texts = [f"{value:.{own['decimals']}f}" for value in shown]
            return [text.lstrip("-") if float(text) == 0.0 else text for text in texts]
        if "step" in own:
            return number_texts(shown, abs(spacing * scale))
        return super().tickStrings(values, scale, spacing)

    def generateDrawSpecs(self, p):  # noqa: N802 (pyqtgraph API)
        specs = super().generateDrawSpecs(p)
        if self.look is not None:
            _line, ticks, texts = specs or (None, [], [])
            self.look.axis_painted(self, ticks)
            along = 0 if self.level else 1
            drawn = [start[along] for _pen, start, _end in ticks], [
                (rect.center().y() if along else rect.center().x(), text) for rect, _flags, text in texts
            ]
            if drawn != self.drawn:
                self.drawn = drawn
                self.look.drawn_anew.emit()
        return specs

    def mouseClickEvent(self, event) -> None:  # noqa: N802 (pyqtgraph API)
        if self.look is not None and self.look.is_drawing() and event.button() == Qt.MouseButton.LeftButton:
            event.ignore()  # the mouse is the drawing tools' (and grid lines lie over their canvas)
            return
        if self.look is None or not event.double() or event.button() != Qt.MouseButton.LeftButton:
            super().mouseClickEvent(event)
            return
        event.accept()
        if self.label.sceneBoundingRect().contains(event.scenePos()):
            self.look.edit_title(self)
        else:
            self.look.open_dialog(self.orientation)


def look_axes() -> dict[str, LookAxis]:
    """The ``axisItems`` of a graph that gets a
    :class:`pyathina.graph_look.GraphLook`."""
    return {side: LookAxis(side) for side in GRAPH_AXES}
