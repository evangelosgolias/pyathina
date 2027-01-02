"""What a panel of a figure page shows, at any size: an image or a graph with
its axes, color bar, legend and scale bar (Graph > New Figure).

:class:`ImagePanel` and :class:`GraphPanel` take what a window of athina shows
(the colors its pixels have, the part in view, the curves as they are drawn,
the drawing, the arrows) and keep it without the window. They paint it into a
:class:`Painted`, a record that is played on the screen, in a PDF or SVG file
and in a bitmap alike, so that the preview is the file.

All lengths are in the page's own unit, a twelfth of the size of its text
(:data:`TEXT`). So text has exactly the size the page says, whatever the
screen, and a line of so many points is that many points wide in every file.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetricsF,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
    QTransform,
)
from pyqtgraph.graphicsItems.ScatterPlotItem import Symbols

from pyathina import figure_export
from pyathina.analysis import moves_of
from pyathina.color_wheel import render_wheel, wheel_turn
from pyathina.curve_drawing import bar_ends, paint_boxes, sample_shapes, shading_outlines
from pyathina.drawing import KIND_STYLES, MARK_KINDS, DrawingLayer, FigureLook, nice_length, rect_area
from pyathina.figure_page import Panel
from pyathina.formatting import MOST_DECIMALS, digits_after_the_first, in_units, no_unit, number_texts, power_of_ten
from pyathina.graph_axis import LookAxis, shown_now
from pyathina.graph_text import LOWER, RAISE, Piece, font_families, paint_runs, runs, runs_width, typed_plain, without
from pyathina.journals import Journal
from pyathina.profile_style import LINE_STYLE_QT, ProfileCurveStyle

TEXT = 12.0  # the size of the text, in the page's unit
# The first of these that the computer has. (Apple's Helvetica has a slanted µ;
# Liberation Sans is as wide as Arial.)
FONTS = ("Arial", "Liberation Sans", "Helvetica", "Nimbus Sans", "DejaVu Sans")
BLACK = QColor(0, 0, 0)
HINT = QColor(150, 150, 150)  # what only the preview shows
NUMBER_GAP = 3.6  # between an axis and its numbers
TITLE_GAP = 4.0  # between the numbers and the axis title
TICK = 5.0  # a long tick
BAR_GAP, BAR_WIDE, BAR_TICK = 6.0, 7.0, 3.0  # a color bar
LEGEND_SAMPLE, LEGEND_ROW, LEGEND_MARGIN = 17.0, 15.5, 5.0
USUAL_CURVE = 4.0  # pixels: what a curve of athina's has from the start
BAR_SHARE = 0.25  # of the image's width: a scale bar athina adds
SMALL = 6.0 / 7.0  # an exponent, of the text: 6 pt beside 7 pt, which Elsevier asks for
FAR = 1000.0  # how far beyond the plot a line goes on in a file


@lru_cache(maxsize=1)
def font_family() -> str:
    """The font of all figures here."""
    return next((family for name in FONTS if (family := font_families().get(name.casefold()))), QFont().defaultFamily())


@lru_cache(maxsize=4)
def page_font(bold: bool = False) -> QFont:
    font = QFont(font_family())
    font.setPixelSize(int(TEXT))
    font.setBold(bold)
    # Letters where the font says, not on whole pixels of this size.
    font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    return font


@lru_cache(maxsize=4)
def metrics(bold: bool = False) -> QFontMetricsF:
    return QFontMetricsF(page_font(bold))


_RAISED = dict(zip("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789−+"))
_LOWERED = dict(zip("₀₁₂₃₄₅₆₇₈₉₋₊", "0123456789−+"))
Words = str | tuple[Piece, ...]  # as the data have them, or typed


def _styled(text: Words, style: dict) -> tuple[Piece, ...]:
    """A text in a style of the window. The page has one font and size."""
    return without(((piece, level, {**style, **own}) for piece, level, own in _pieces(text)), "font", "size")


def _word(panel: Panel, key: str, real: str | None, style: dict, *, typed: bool = False) -> tuple[Piece, ...] | None:
    """A title or a name as it is painted. ``real``: as the data have it, or
    as it was typed in the window (``typed``), and its ``style`` there."""
    if key in panel.words:
        real, typed = panel.words[key], True
    return None if real is None else _styled(_own_digits(runs(real)) if typed else real, style)


def _own_digits(pieces: Iterable[Piece]) -> tuple[Piece, ...]:
    """The ready small digits of Unicode are half as high as others, and no font
    has them all: here they are the font's own digits, smaller."""
    found: list[list] = []
    for piece, level, style in pieces:
        for sign in piece:
            how = [level or (1 if sign in _RAISED else -1 if sign in _LOWERED else 0), style]
            sign = _RAISED.get(sign) or _LOWERED.get(sign) or sign
            if found and found[-1][1:] == how:
                found[-1][0] += sign
            else:
                found.append([sign, *how])
    return tuple((piece, level, style) for piece, level, style in found)


@lru_cache(maxsize=2000)
def _pieces_of(text: str) -> tuple[Piece, ...]:
    return _own_digits([(text, 0, {})])


def _pieces(text: Words) -> tuple[Piece, ...]:
    return _pieces_of(text) if isinstance(text, str) else text


def text_width(text: Words, bold: bool = False) -> float:
    return runs_width(_pieces(text), page_font(bold), SMALL)


def _drop(text: Words) -> float:
    """How far a subscript in ``text`` reaches below the other letters."""
    lowered = any(level < 0 for _piece, level, _style in _pieces(text))
    return LOWER * metrics().capHeight() - (1.0 - SMALL) * metrics().descent() if lowered else 0.0


def _rise(text: Words) -> float:
    """How far an exponent in ``text`` reaches above the other digits."""
    raised = any(level > 0 for _piece, level, _style in _pieces(text))
    return (RAISE + SMALL - 1.0) * metrics().capHeight() if raised else 0.0


@dataclass(frozen=True)
class Sizes:
    """What a page prescribes, in its unit."""

    point: float  # one point
    mm: float
    line: float  # no line is thinner
    axis: float  # axes, their ticks, the frame of a color bar
    curve: float  # a curve of the usual width
    scale_bar: float  # at least

    @classmethod
    def of(cls, journal: Journal) -> Sizes:
        point = TEXT / journal.text
        thick = max(1.0, journal.curve)
        return cls(
            point, point * 72.0 / 25.4, journal.least_line * point, 0.75 * thick * point, journal.curve * point,
            1.5 * thick * point,
        )


@dataclass(frozen=True)
class Choices:
    """What a panel shows beside its plot, as the user or athina chose it."""

    scale: str = "none"  # "bar", "axes" or "none"
    color_bar: bool = False
    legend: bool = False


# ------------------------------------------------------------- what is painted
_COPIED = (QPen, QBrush, QFont, QColor, QRectF, QPointF, QPolygonF, QPainterPath, QTransform)


class Painted:
    """Stands in for a QPainter and remembers what it was told to paint, to
    paint it again anywhere. An image of data (:meth:`pixels`) is kept as its
    own pixels: each file wants them another way."""

    def __init__(self) -> None:
        self.steps: list[tuple] = []

    def __getattr__(self, name: str):
        if name.startswith("_") or not hasattr(QPainter, name):
            raise AttributeError(name)

        def remember(*args) -> None:
            self.steps.append((name, *(type(one)(one) if isinstance(one, _COPIED) else one for one in args)))

        return remember

    def pixels(self, image: QImage, place: QRectF, area: QRectF) -> None:
        """The pixels of ``image`` (its own, unscaled) at ``place``, of which
        ``area`` is in sight."""
        self.steps.append(("pixels", image, QRectF(place), QRectF(area)))

    def curve(self, x: np.ndarray, y: np.ndarray, frame: tuple[float, float, float, float]) -> None:
        """The part inside ``frame`` of a line through the points, NaN where
        it has a gap."""
        self.steps.append(("curve", x, y, frame))

    def filled(self, x: np.ndarray, y: np.ndarray) -> None:
        """The area with these corners."""
        self.steps.append(("filled", x, y))

    def boxes(self, left, right, low, high, *, lines: bool) -> None:
        """As :func:`pyathina.curve_drawing.paint_boxes`."""
        self.steps.append(("boxes", left, right, low, high, lines))

    def symbols(self, shape: QPainterPath, x: np.ndarray, y: np.ndarray, opaque: bool) -> None:
        """``shape`` at each of the points."""
        self.steps.append(("symbols", shape, x, y, opaque))

    def text(self, x: float, y: float, text: Words, *, align: float = 0.0, angle: float = 0.0, bold: bool = False,
             color: QColor = BLACK) -> None:  # fmt: skip
        """A line of text on the base line ``y``; ``align``: 0, 0.5 or 1 for
        its left end, middle or right end at ``x``. Turned by ``angle``
        (degrees, clockwise) about that point."""
        if not text:
            return
        self.save()
        self.setFont(page_font(bold))
        self.setPen(QPen(color))
        if angle:
            self.translate(QPointF(x, y))
            self.rotate(float(angle))
            x = y = 0.0
        paint_runs(self, x - align * text_width(text, bold), y, _pieces(text), page_font(bold), SMALL)
        self.restore()

    def line(self, x0: float, y0: float, x1: float, y1: float, width: float, color: QColor = BLACK) -> None:
        pen = QPen(color, width)
        pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        self.setPen(pen)
        self.drawLine(QPointF(x0, y0), QPointF(x1, y1))

    def paint(self, painter: QPainter, pixels, dots: float = 0.0) -> None:
        """Play it. ``pixels(painter, image, place, area)`` paints an image of
        data as the file or the screen wants it. ``dots``: how many dots the
        screen has for each unit; of a long curve only the points are painted
        then that one can see. 0: all of them."""
        painter.save()
        for name, *args in self.steps:
            if name == "pixels":
                pixels(painter, *args)
            elif name == "curve":
                _paint_curve(painter, *args, dots)
            elif name == "filled":
                painter.drawPolygon(_polygon(*seen_points(*args, dots)))
            elif name == "boxes":
                paint_boxes(painter, *args[:-1], lines=args[-1])
            elif name == "symbols":
                shape, x, y, opaque = args
                if dots and opaque and len(x):  # one on each dot
                    places = np.floor(np.column_stack((x, y)) * dots)
                    shown = np.sort(np.unique(places, axis=0, return_index=True)[1])
                    x, y = x[shown], y[shown]
                for place in zip(x.tolist(), y.tolist()):
                    painter.drawPath(shape.translated(*place))
            else:
                getattr(painter, name)(*args)
        painter.restore()


def _polygon(x: np.ndarray, y: np.ndarray) -> QPolygonF:
    return QPolygonF(list(map(QPointF, x.tolist(), y.tolist())))


def _paint_curve(
    painter: QPainter, x: np.ndarray, y: np.ndarray, frame: tuple[float, float, float, float], dots: float
) -> None:
    if dots:
        gap = [np.array([np.nan])]
        parts = [seen_points(x[run.start : run.stop], y[run.start : run.stop], dots) for run in _runs(x, y)]
        x, y = (np.concatenate([one for part in parts for one in (part[axis], *gap)] or gap) for axis in (0, 1))
    x, y = cut_line(x, y, frame)
    # One line, not a piece from point to point: pieces show as beads. But of
    # one of many points a bitmap gets short pieces, each with the last step of
    # the one before (where that does not show): Qt needs seconds for a long
    # one that goes up and down.
    pen = painter.pen()
    in_pieces = (
        len(x) > 1000 and isinstance(painter.device(), QImage)
        and pen.color().alpha() == 255 and pen.style() == Qt.PenStyle.SolidLine
    )
    path, held = QPainterPath(), 0
    for run in _runs(x, y):
        length = 20 if in_pieces else len(run)
        for start in range(run.start, max(run.start + 1, run.stop - 2), length):
            part = slice(start, min(run.stop, start + length + 2))
            path.addPolygon(_polygon(x[part], y[part]))
            held += part.stop - part.start
            if in_pieces and held >= 20:
                painter.drawPath(path)
                path, held = QPainterPath(), 0
    painter.drawPath(path)


def seen_points(x: np.ndarray, y: np.ndarray, dots: float) -> tuple[np.ndarray, np.ndarray]:
    """The points of a line that one can see on a screen with ``dots`` for each
    unit: of those that follow each other within half a dot from left to right
    the first and the last, the lowest and the highest. (200 000 points took
    8 seconds at every step of a drag.)"""
    if not dots or len(x) < 1000:
        return x, y
    column = np.floor(2.0 * dots * x)
    first = np.flatnonzero(np.r_[True, column[1:] != column[:-1]])
    if 4 * len(first) > len(x):
        return x, y
    last = np.r_[first[1:], len(x)] - 1
    order = np.lexsort((y, np.repeat(np.arange(len(first)), last - first + 1)))
    kept = np.unique(np.concatenate((first, order[first], order[last], last)))
    return x[kept], y[kept]


@dataclass
class Drawn:
    """A panel at its size: its plot is ``width`` × ``height`` from (0, 0), and
    all places are counted from there."""

    width: float
    height: float
    inside: Painted = field(default_factory=Painted)  # cut at the plot's edges
    around: Painted = field(default_factory=Painted)
    hints: Painted = field(default_factory=Painted)  # in the preview only
    room: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  # it takes around the plot
    words: dict[str, QRectF] = field(default_factory=dict)  # where each word is
    said: dict[str, str] = field(default_factory=dict)  # each word as the data have it
    numbers: dict[str, QRectF] = field(default_factory=dict)  # of the axis whose title has that name
    bars: list[QRectF] = field(default_factory=list)  # scale bars
    bar_length: float = 0.0  # in the image's unit
    legend: QRectF | None = None
    legend_free: QRectF | None = None  # where the legend's upper left corner may be
    notes: list[str] = field(default_factory=list)  # what is not as it should be


# ------------------------------------------------------------ axes and numbers
def range_texts(low: float, high: float) -> tuple[str, str]:
    """The two ends of a range, with the digits that tell them apart."""
    largest, size = max(abs(low), abs(high)), abs(high - low)
    digits = min(17, max(6, 3 + digits_after_the_first(largest, size))) if math.isfinite(largest) and size else 6
    return f"{low:.{digits}g}", f"{high:.{digits}g}"


class Axis:
    """The ticks and numbers of an axis, at any length, as pyqtgraph chooses
    them for the window. ``start`` and ``end``: the values (log10 of them on a
    log axis) at its left or upper end and at the other."""

    def __init__(self, start: float, end: float, source: pg.AxisItem | None = None) -> None:
        self.start, self.end = float(start), float(end)
        self.on_image = getattr(getattr(source, "look", None), "on_image", False)
        item = LookAxis("bottom" if source is None else source.orientation)
        item.own = dict(getattr(source, "own", {}))  # what was typed for it
        item.setTickFont(page_font())  # (the page has one size of text)
        item.autoSIPrefix = False
        self.words: str | None = ""  # its title; None: nothing says what it is
        self.factor = ""
        if source is None:  # a color bar's
            largest = max(abs(self.start), abs(self.end))
            short = largest < 1e6 or digits_after_the_first(largest, abs(self.end - self.start) / 5.0) <= MOST_DECIMALS
            if largest and math.isfinite(largest) and not 1e-3 <= largest < 1e6 and short:
                exponent = math.floor(math.log10(largest))
                item.autoSIPrefixScale, self.factor = 10.0**-exponent, f"(×{power_of_ten(exponent)})"
        else:
            item.scale, item.logMode = float(source.scale), bool(source.logMode)
            item._tickLevels, item._tickSpacing = source._tickLevels, source._tickSpacing
            item._tickDensity = getattr(source, "_tickDensity", 1.0)
            item.style.update({key: source.style[key] for key in ("maxTickLevel", "maxTextLevel", "textFillLimits") if key in source.style})
            self._take_words(source, item)
        self._item = item

    def _take_words(self, source: pg.AxisItem, item: pg.AxisItem) -> None:
        """Its title, and the power of ten the window writes beside it."""
        named = getattr(source, "named", None)  # (after another curve than the graph's own)
        self.words = str(source.labelText or "") if named is None else named
        scale, units = 1.0, str(source.labelUnits or "") if named is None else ""
        if source.autoSIPrefix and not item.logMode:
            largest = max(abs(self.start * item.scale), abs(self.end * item.scale))
            scale, prefix = pg.siScale(largest) if largest > 0 else (1.0, "")
            if not units:
                scale = 1.0 if prefix in ("", "k", "m") else scale
                if scale != 1.0:
                    self.factor = f"(×{power_of_ten(round(-math.log10(scale)))})"
            else:
                units = f"{prefix}{units}"
        if units:
            self.words = f"{self.words} ({units})".strip()
        item.autoSIPrefixScale = scale

    def ticks(self, length: float, *, upright: bool) -> tuple[list[tuple[float, int]], list[tuple[float, str]]]:
        """(place, level) of the ticks and (place, number) on an axis
        ``length`` long; ``upright``: at the side of the plot."""
        span = self.end - self.start
        if span == 0.0 or not math.isfinite(span) or length <= 0.0:
            return [], []
        item = self._item
        given = item._tickLevels
        if given is not None:
            levels = [(None, [value for value, _text in level]) for level in given]
        else:
            levels = item.tickValues(min(self.start, self.end), max(self.start, self.end), max(1.0, length))
        marks, numbers, sizes = [], [], []
        crowded, exact = False, {}  # the value at each place
        for level, (spacing, values) in enumerate(levels):
            places = [(value - self.start) / span * length for value in values]
            inside = [-1e-6 * length <= place <= (1.0 + 1e-6) * length for place in places]
            marks += [(place, level) for place, here in zip(places, inside) if here]
            if crowded or level > (0 if item.typed_steps else item.style["maxTextLevel"]):
                continue
            if given is not None:
                texts = [str(text).replace("-", "−") for _value, text in given[level]]
            else:
                texts = self._texts(values, spacing)
            new = [(place, text) for place, text, here in zip(places, texts, inside) if here and text]
            if level == 0:
                new = self._apart(new, upright) if not item.logMode else self._apart_on_log(new, upright)
            if level > 0 and given is None and spacing is not None and not item.logMode:
                # All with the digits of the finest: 0.030, 0.025.
                texts = self._texts([exact[place] for place, _text in numbers], spacing)
                before = [(place, text) for (place, _text), text in zip(numbers, texts)]
            else:
                before = numbers
            exact.update(zip(places, values))
            sizes += [_extent(text, upright) for _place, text in new]
            if level > 0:
                # As pyqtgraph: the numbers of the next finer ticks only while
                # there is room, and never one on another.
                ratio = sum(sizes) / length
                limits = item.style["textFillLimits"]
                crowded = any(len(numbers) >= count and ratio >= limit for count, limit in limits)
                if crowded or not _clear_of_each_other(before + new, upright):
                    crowded = True
                    continue
            numbers = before + new
        if item.logMode and given is None and len(numbers) < 2:
            between = self._between_decades(length, upright)
            if len(between) > 1:
                return [(place, 0) for place, _text in between], between
        return marks, sorted(numbers)

    def _between_decades(self, length: float, upright: bool) -> list[tuple[float, str]]:
        """Numbers in equal steps (1200, 1400 …) at their places on a log axis
        that shows less than one to the next of 1, 2, 3 … 10, 20: pyqtgraph has
        none there."""
        scale = self._item.autoSIPrefixScale * self._item.scale
        low, high = sorted((self.start, self.end))
        if high - low > 2.0 or max(abs(low), abs(high)) > 290.0 or not scale > 0.0:
            return []
        low, high = 10.0**low * scale, 10.0**high * scale
        best: list[tuple[float, str]] = []
        largest = math.floor(math.log10(high - low))
        for step in (digit * 10.0**power for power in range(largest, largest - 3, -1) for digit in (5, 2, 1)):
            values = [n * step for n in range(max(1, math.ceil(low / step - 1e-9)), math.floor(high / step + 1e-9) + 1)]
            places = [(math.log10(value / scale) - self.start) / (self.end - self.start) * length for value in values]
            numbers = list(zip(places, number_texts(values, step)))
            if len(numbers) > 7 or not _clear_of_each_other(numbers, upright):
                break
            best = numbers
        return sorted(best)

    @property
    def own(self) -> dict:
        """What was typed for it (:class:`pyathina.graph_axis.LookAxis`)."""
        return self._item.own

    @property
    def log(self) -> bool:
        return bool(self._item.logMode)

    @property
    def labels(self) -> str:
        return self._item.labels

    @property
    def tick(self) -> float:
        """The length of its ticks, inside the plot where negative. Beside an
        image outside: on a dark one nobody saw those inside."""
        if self.on_image:
            return 0.0 if self.own.get("ticks") == "none" else 0.7 * TICK
        return {"outside": TICK, "none": 0.0, "grid": 0.0}.get(self.own.get("ticks"), -TICK)

    def now(self, length: float, *, upright: bool) -> dict:
        """What it shows at this length, for the Axis dialog."""
        marks, numbers = self.ticks(length, upright=upright)
        ends = sorted((self.start, self.end))
        shown = shown_now(ends, self._item.scale, self._item.logMode, [place for place, _level in marks], numbers, length)
        return {**shown, "ticks": self.own.get("ticks", "outside" if self.on_image else "inside"), "labels": self.labels}

    def _texts(self, values: Sequence[float], spacing) -> list[str]:
        item = self._item
        scale = item.autoSIPrefixScale * item.scale
        if "decimals" in item.own and not item.logMode:
            return [text.replace("-", "−") for text in item.tickStrings(list(values), scale, spacing)]
        if item.logMode or spacing is None:
            # (pyqtgraph writes 7·10³, everything else here 7×10³)
            return [str(text).replace("-", "−").replace("·", "×") for text in item.tickStrings(list(values), scale, spacing)]
        return number_texts([value * scale for value in values], abs(spacing * scale))

    @staticmethod
    def _apart_on_log(numbers: list[tuple[float, str]], upright: bool) -> list[tuple[float, str]]:
        """Fewer numbers of a log axis: rather 1, 2 and 5 than 3 and 8."""
        def first_digit(text: str) -> str:
            return "1" if text.startswith("10") else next((sign for sign in text if sign in "123456789"), "")

        for digits in ("123456789", "12357", "125", "15", "13", "1", "25", "2", "5"):
            kept = [(place, text) for place, text in numbers if first_digit(text) in digits]
            if len(kept) > 1 and _clear_of_each_other(kept, upright):
                return kept
        return numbers[:1]

    @staticmethod
    def _apart(numbers: list[tuple[float, str]], upright: bool) -> list[tuple[float, str]]:
        """Every second, fifth or tenth number where all have no room."""
        for step in (1, 2, 5, 10):
            for first in range(step):
                kept = numbers[first::step]
                if any(text == "0" for _place, text in numbers) and not any(text == "0" for _place, text in kept):
                    continue  # one of them is the zero, if there is one
                if _clear_of_each_other(kept, upright):
                    return kept
        return numbers[:1]


def _extent(text: Words, upright: bool) -> float:
    """How much of the axis a number takes."""
    return metrics().capHeight() if upright else text_width(text)


def _clear_of_each_other(numbers: Iterable[tuple[float, str]], upright: bool) -> bool:
    gap = 0.25 * TEXT if upright else 0.4 * TEXT
    end = -math.inf
    for place, text in sorted(numbers):
        half = 0.5 * _extent(text, upright)
        if place - half < end + gap:
            return False
        end = place + half
    return True


@dataclass
class Side:
    """An axis beside a plot. ``out``: how far from the plot it stands;
    ``tick``: the length of a long tick, inside the plot where negative;
    ``words``: its title (None: it has none, and the preview asks for one)."""

    key: str  # "left", "right", "bottom", "top" or "bar" (a color bar, at the right)
    axis: Axis
    words: tuple[Piece, ...] | None
    out: float = 0.0
    tick: float = -TICK

    @property
    def upright(self) -> bool:
        return self.key in ("left", "right", "bar")


def _look_at_title(panel: Panel, key: str, drawn: Drawn, now: str) -> None:
    """Say when a typed title was typed for other numbers than the data have
    ``now``: "Energy (eV)" stood below an axis in keV."""
    before = panel.typed_for.get(key)
    if before is None or before == now or not panel.words.get(key):
        return
    title = "the name of its color bar" if key == "bar" else "its axis title"
    typed = f"was typed for “{before}”" if before else "was typed where the data say nothing"
    drawn.notes.append(f"{title} {typed}, and " + (f"the data say “{now}” now" if now else "nothing says what the data are now"))


def _wrapped(text: Words, room: float) -> list[tuple[Piece, ...]]:
    """A title in one line, or in two where that is too long."""
    pieces = _pieces(text)
    if text_width(pieces) <= room or " " not in "".join(piece for piece, *_how in pieces).strip():
        return [pieces]
    halves = (
        [(*pieces[:n], (piece[:at], *how)), ((piece[at + 1 :], *how), *pieces[n + 1 :])]
        for n, (piece, *how) in enumerate(pieces) for at, sign in enumerate(piece) if sign == " "
    )
    return min(halves, key=lambda lines: max(map(text_width, lines)))


def _line_step(lines: list[tuple[Piece, ...]]) -> float:
    """From one line of a title to the next, clear of small letters."""
    return 1.12 * TEXT + max((_drop(one) + _rise(next_one) for one, next_one in zip(lines, lines[1:])), default=0.0)


def put_axes(drawn: Drawn, sides: Sequence[Side], sizes: Sizes) -> None:
    """Paint the axes around a plot and count the room they take. Titles that
    are longer than their axis go on into the room beside it, and are written
    in two lines before they need more."""
    lengths = {True: drawn.height, False: drawn.width}
    cap = metrics().capHeight()
    room = dict.fromkeys(("left", "top", "right", "bottom"), 0.0)
    laid = []
    for side in sides:
        length = lengths[side.upright]
        marks, numbers = side.axis.ticks(length, upright=side.upright)
        style = side.axis.own.get("numbers_style", {})
        numbers = [(place, _styled(text, style)) for place, text in numbers] if side.axis.labels == "both" else []
        widest = max((text_width(text) for _place, text in numbers), default=0.0)
        depth = side.out + max(0.0, side.tick)
        if numbers:
            depth += NUMBER_GAP + (widest if side.upright else cap)
        laid.append((side, length, marks, numbers, depth))
        if not numbers and side.axis.labels == "both":
            drawn.notes.append("its color bar has no numbers" if side.key == "bar" else "an axis has no numbers: show more of it")
        name = "right" if side.key == "bar" else side.key
        room[name] = max(room[name], depth)
        before, after = ("top", "bottom") if side.upright else ("left", "right")
        for place, text in numbers:
            half = 0.5 * _extent(text, side.upright)
            room[before] = max(room[before], half - place + (_rise(text) if side.upright else 0.0))
            room[after] = max(room[after], place + half - length)
    for side, length, marks, numbers, depth in laid:
        name = "right" if side.key == "bar" else side.key
        sign = -1.0 if side.key in ("left", "top") else 1.0
        zero = 0.0 if side.key in ("left", "top") else (drawn.width if side.upright else drawn.height)
        _paint_axis(drawn.around, side, length, marks, numbers, zero, sign, sizes)
        # (Without numbers a strip inside the plot, for the double-click on them.)
        inside = 0.0 if side.axis.labels == "both" else cap
        numbers_from, numbers_to = zero + sign * (side.out - inside), zero + sign * depth
        low, high = min(numbers_from, numbers_to), max(numbers_from, numbers_to)
        drawn.numbers[side.key] = (
            QRectF(low, 0.0, high - low, length) if side.upright else QRectF(0.0, low, length, high - low)
        )
        words, factor = side.words, side.axis.factor if side.axis.labels == "both" else ""
        if side.axis.labels == "none":
            continue
        if not words and factor:
            words = ()  # the power of ten is said in any case
        elif words == ():
            continue
        text = _pieces("name?") if words is None else _styled(
            (*words, *_pieces(" " if words and factor else ""), *_pieces(factor)), side.axis.own.get("title_style", {})
        )
        # Below the upright axis of a graph, and left of its lower one, there
        # is room already: a title too long goes on there.
        slack = room["bottom"] if side.upright else room["left"]
        lines = _wrapped(text, length + slack)
        line = _line_step(lines)
        longest = max(map(text_width, lines))
        middle = 0.5 * length
        if longest > length and side.upright:
            middle = min(0.5 * longest, length + slack - 0.5 * longest)
        elif longest > length:
            middle = max(length - 0.5 * longest, 0.5 * longest - slack)
        before, after = ("top", "bottom") if side.upright else ("left", "right")
        room[before] = max(room[before], 0.5 * longest - middle)
        room[after] = max(room[after], middle + 0.5 * longest - length)
        if longest > length + 0.5:
            drawn.notes.append("its color bar's name is longer than the bar" if side.key == "bar" else "an axis title is longer than its axis")
        away = depth + TITLE_GAP
        thick = len(lines) * line + (_rise(lines[0]) if sign < 0 else _drop(lines[-1]))
        room[name] = max(room[name], away + thick)
        painted = drawn.hints if words is None else drawn.around
        color = HINT if words is None else BLACK
        for number, one in enumerate(lines):
            # The first line is the upper one, or the one at the left.
            if side.key == "left":
                base = -(away + (len(lines) - 1 - number) * line + metrics().descent())
                painted.text(base, middle, one, align=0.5, angle=-90.0, color=color)
            elif side.key in ("right", "bar"):
                base = drawn.width + away + number * line + metrics().ascent() * 0.86
                painted.text(base, middle, one, align=0.5, angle=-90.0, color=color)
            elif side.key == "bottom":
                painted.text(middle, drawn.height + away + number * line + metrics().ascent() * 0.86, one, align=0.5, color=color)
            else:
                painted.text(middle, -(away + (len(lines) - 1 - number) * line + metrics().descent()), one, align=0.5, color=color)
        start = -away - thick if sign < 0 else (drawn.width if side.upright else drawn.height) + away
        drawn.words[side.key] = (
            QRectF(start, middle - 0.5 * longest, thick, longest) if side.upright
            else QRectF(middle - 0.5 * longest, start, longest, thick)
        )
    drawn.room = tuple(max(have, room[name]) for have, name in zip(drawn.room, ("left", "top", "right", "bottom")))


def _paint_axis(painted: Painted, side: Side, length: float, marks, numbers, zero: float, sign: float, sizes: Sizes) -> None:
    line = zero + sign * side.out
    cap = metrics().capHeight()
    for place, level in sorted(marks, key=lambda mark: -mark[1]) if side.tick else ():
        # Finer ticks shorter and fainter, as in the window; a mix with the
        # white of the page, since not every program takes see-through lines.
        shade = 255 - 255 // (level + 1)
        far = line + sign * side.tick / (1.0 + 0.5 * level)
        ends = (line, place, far, place) if side.upright else (place, line, place, far)
        painted.line(*ends, sizes.axis if level == 0 else sizes.line, QColor(shade, shade, shade))
    if side.key != "bar":  # (a color bar has its frame)
        half = 0.5 * sizes.axis
        ends = (line, -half, line, length + half) if side.upright else (-half, line, length + half, line)
        painted.line(*ends, sizes.axis)
    out = zero + sign * (side.out + max(0.0, side.tick) + NUMBER_GAP)
    for place, text in numbers:
        if side.upright:
            painted.text(out, place + 0.5 * cap, text, align=1.0 if sign < 0 else 0.0)
        else:
            painted.text(place, out if sign < 0 else out + cap, text, align=0.5)


def _paint_grid(painted: Painted, sides: Sequence[Side], width: float, height: float, sizes: Sizes) -> None:
    """Lines across the plot where they were chosen in place of ticks, as
    light as in the window."""
    for side in sides:
        marks = side.axis.ticks(height if side.upright else width, upright=side.upright)[0]
        for place, level in marks if side.axis.own.get("ticks") == "grid" else ():
            shade = 255 - 64 // (level + 1)
            ends = (0.0, place, width, place) if side.upright else (place, 0.0, place, height)
            painted.line(*ends, sizes.line, QColor(shade, shade, shade))


def _paint_frame(drawn: Drawn, sides: Sequence[Side], sizes: Sizes) -> None:
    """The other sides of a graph, with the ticks that point inside."""
    there = [side.key for side in sides]
    for side in sides:
        if side.upright and {"left", "right"} <= set(there):
            continue  # each has an axis
        length, zero, sign = (drawn.height, drawn.width, 1.0) if side.upright else (drawn.width, 0.0, -1.0)
        if side.key == "right":
            zero, sign = 0.0, -1.0
        marks = side.axis.ticks(length, upright=side.upright)[0] if side.tick < 0 else []
        _paint_axis(drawn.around, side, length, marks, [], zero, sign, sizes)


# -------------------------------------------------------------------- an image
def _premultiplied(image: QImage) -> QImage:
    return image.convertToFormat(QImage.Format.Format_ARGB32_Premultiplied)


_LENGTHS = (("m", 1.0), ("mm", 1e-3), ("µm", 1e-6), ("nm", 1e-9), ("pm", 1e-12))


def length_text(length: float, unit: str) -> str:
    """A length with its unit: "200 nm" for 2e-07 m. A number that reads well
    in the image's own unit stays (0.5 µm)."""
    metres = in_units(1.0, unit, "m")
    if metres is not None and length > 0 and not 0.1 <= length < 1000.0:
        metres = float(length) * float(metres)
        shown, one = next(((name, one) for name, one in _LENGTHS if metres >= one * (1.0 - 1e-9)), _LENGTHS[-1])
        return f"{metres / one:.7g} {shown}"
    return f"{float(length):.7g} {unit}".strip()


def _texts_of(item) -> list[tuple[str, QRectF]]:
    """The words that a drawn object writes, and where."""
    if item.kind == "text":
        return [(typed_plain(item.record.get("text", "")), QRectF(item._text_rect))]
    if item.kind == "scalebar":
        return [("the scale bar", item.outline_rect())]
    if item.kind in MARK_KINDS:
        return [(item._label_text, item.label_polygon().boundingRect())]
    return item.tags()


def _on_each_other(items, whole: QRectF) -> list[str]:
    """Which words of a drawing cover each other: beside a small image they
    are larger than in the window."""
    texts = []
    for item in items:
        for text, rect in _texts_of(item):
            # (The letters, not the margins around them.)
            rect = rect.adjusted(0.2 * TEXT, 0.2 * TEXT, -0.2 * TEXT, -0.2 * TEXT) if item.kind != "scalebar" else rect
            if text.strip() and rect.isValid() and rect.intersects(whole):
                texts.append((_shortened(text) if item.kind != "scalebar" else text, rect))
    notes = []
    for (first, one), (second, other) in itertools.combinations(texts, 2):
        both = one.intersected(other)
        if min(both.width(), both.height()) > 1.0:
            notes.append(f"{first} and {second} cover each other")
    return notes


def _shortened(text: Words) -> str:
    text = " ".join("".join(piece for piece, _level, _style in _pieces(text)).split())
    return f"“{text if len(text) < 24 else text[:23] + '…'}”"


@dataclass(frozen=True)
class _ColorKey:
    """The key of complex values: a wheel with 0 at its right, half a turn at
    its left and its name below, on a light ground as in the window."""

    picture: QImage
    half_turn: str
    caption: str
    wheel: float  # across, in the window's pixels
    place: tuple[float, float]  # 0 to 1 of the free room beside it

    def laid(self, width: float, height: float, pixel: float) -> tuple[QRectF, float, list[tuple[Piece, ...]]]:
        """Its box on an image of this size, the wheel's size and the lines of
        its name."""
        side = max(2.2 * TEXT, self.wheel * pixel)
        around = side + 2.0 * text_width(self.half_turn) + 1.2 * TEXT
        lines = _wrapped(self.caption, max(0.5 * width, around))
        wide = max(around, max(map(text_width, lines)) + 0.6 * TEXT)
        high = side + 0.7 * TEXT + 1.12 * TEXT * len(lines)
        return QRectF(self.place[0] * max(0.0, width - wide), self.place[1] * max(0.0, height - high), wide, high), side, lines

    def paint(self, painted: Painted, box: QRectF, side: float, lines: list[tuple[Piece, ...]], sizes: Sizes) -> None:
        painted.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painted.setPen(QPen(Qt.PenStyle.NoPen))
        painted.setBrush(QBrush(QColor(255, 255, 255, 215)))
        painted.drawRoundedRect(box, 0.3 * TEXT, 0.3 * TEXT)
        middle = box.center().x()
        circle = QRectF(middle - 0.5 * side, box.top() + 0.4 * TEXT, side, side)
        painted.drawImage(circle, self.picture)
        painted.setPen(QPen(QColor(90, 90, 90), sizes.line))
        painted.setBrush(QBrush(Qt.BrushStyle.NoBrush))
        painted.drawEllipse(circle)
        line = circle.center().y() + 0.5 * metrics().capHeight()
        painted.text(circle.right() + 0.3 * TEXT, line, "0")
        painted.text(circle.left() - 0.3 * TEXT, line, self.half_turn, align=1.0)
        for number, text in enumerate(lines):
            painted.text(middle, circle.bottom() + (1.0 + 1.12 * number) * TEXT, text, align=0.5)


def _view_on_page(drawn: Drawn, area: QRectF, inverted: Sequence[bool]) -> pg.ViewBox:
    """For a drawing over a plot of the page that shows ``area``."""
    view = pg.ViewBox(enableMenu=False, enableMouse=False)
    view.invertX(inverted[0])
    view.invertY(inverted[1])
    view.setGeometry(QRectF(0.0, 0.0, drawn.width, drawn.height))
    view.setRange(rect=area, padding=0.0, disableAutoRange=True)
    return view


def _around(box: QRectF) -> tuple[np.ndarray, np.ndarray]:
    """The edges of ``box`` as a line, which a legend keeps clear of."""
    left, right, top, bottom = box.left(), box.right(), box.top(), box.bottom()
    return np.array([left, right, right, left, left]), np.array([top, top, bottom, bottom, top])


def _on_page(pixel: float, sizes: Sizes) -> FigureLook:
    return FigureLook(page_font(), pixel, SMALL, sizes.line, sizes.scale_bar)


def _paint_layer(layer: DrawingLayer, drawn: Drawn) -> None:
    whole = QRectF(0.0, 0.0, drawn.width, drawn.height)
    for item in layer.items():
        item.paint(drawn.inside)
        _look_at(item, whole, drawn)
    drawn.notes += _on_each_other(layer.items(), whole)


def _look_at(item, whole: QRectF, drawn: Drawn) -> None:
    """Say what the edge of the plot cuts."""
    slack = whole.adjusted(-0.5, -0.5, 0.5, 0.5)
    if item.kind == "scalebar":
        box = item.outline_rect()
        drawn.bars.append(box)
        drawn.bar_length = float(item.record["length"])
        if not slack.contains(box):
            longer = item._bar_rect().width() > whole.width()
            drawn.notes.append("its scale bar is longer than the image" if longer else "its scale bar is not wholly on the image")
    elif item.kind == "text" and item._text_rect.intersects(whole) and not slack.contains(item._text_rect):
        drawn.notes.append(f"{_shortened(typed_plain(item.record.get('text', '')))} has no room on it")


class _Wheels(DrawingLayer):
    """The drawing of a panel: that of the window, with the colors its wheels
    had there."""

    def __init__(self, view_box: pg.ViewBox, lut: np.ndarray, levels: tuple[float, float], degree: float) -> None:
        super().__init__(view_box)
        self._lut, self._range, self._degree = lut, levels, degree
        self.wheel_pixels = 0.0  # the radius to draw a wheel with, for 1 of its own

    def wheel_image(self, record: dict, *, settled: bool = True) -> QImage:
        rotation, mirrored = wheel_turn(record)
        degree = self._degree if record.get("unit") == "image" else 1.0
        return render_wheel(
            max(24.0, float(record["radius"]) * self.wheel_pixels), float(record["first"]), float(record["last"]),
            lambda values: self._colors(values * degree), rotation, mirrored,
        ).mirrored(*self.reversed())

    def scale_bar_label(self, length: float) -> str:
        return length_text(length, self.x_units)

    def _colors(self, values: np.ndarray) -> np.ndarray:
        low, high = self._range
        fraction = np.clip((values - low) / ((high - low) or 1.0), 0.0, 1.0)
        return self._lut[np.minimum((fraction * len(self._lut)).astype(int), len(self._lut) - 1), :3]


class _WithAxes:
    """What a panel with axes knows of them. ``of``: what each showed when
    something is typed for it on the page."""

    axes: dict[str, Axis]
    real: dict[str, str]  # their titles, whatever was typed in the window
    of: dict
    turned: dict[str, tuple[bool, bool]]  # as GraphLook.turned

    def _take_titles(self) -> None:
        self.real = self.of = {key: axis.words or "" for key, axis in self.axes.items()}
        for axis in self.axes.values():
            axis.words = axis.own.get("title", axis.words)


class ImagePanel(_WithAxes):
    """An image as a window shows it: the part in view, its colors, the
    drawing and the arrows on it."""

    kind = "image"
    frame = False

    def __init__(self, window, look: dict, quantity: str) -> None:
        """``window``: an image window (a StackDisplayWindow) that shows the
        image as ``look`` says; ``quantity``: what its values are, for the
        color bar ("" when nothing says it)."""
        viewer = window.viewer
        view, item = viewer.plot.vb, viewer.image_item
        self.quantity = quantity
        self.layer = int(window.current_index)
        self.chunk: int | None = None  # of 4D data
        self.area = figure_export.figure_area(viewer)  # of the image, in view
        seen = view.viewRect().normalized()
        right_to_left, downwards = bool(view.xInverted()), bool(view.yInverted())
        self._inverted = right_to_left, downwards
        # The part of the window's view that the image fills, from its top left.
        x = (self.area.left() - seen.left()) / seen.width()
        y = (self.area.top() - seen.top()) / seen.height()
        wide, high = self.area.width() / seen.width(), self.area.height() / seen.height()
        self.part = QRectF(1.0 - x - wide if right_to_left else x, y if downwards else 1.0 - y - high, wide, high)
        plot = look.get("plot") if isinstance(look.get("plot"), (list, tuple)) else ()
        plot_wide, plot_high, ratio = (*(float(value) for value in plot), 640.0, 640.0, 1.0)[:3] if len(plot) == 3 else (640.0, 640.0, 1.0)
        # In the window's pixels, and how many of the screen's own each is.
        self._seen_pixels, self._screen_ratio = (wide * plot_wide, high * plot_high), max(1.0, ratio)
        self.square = bool(window._square_figure())
        self.shape = (
            self.area.width() / self.area.height() if self.square else self._seen_pixels[0] / max(1.0, self._seen_pixels[1])
        )
        self._take_pixels(viewer, item)
        histogram = viewer.hist
        self.levels = tuple(float(value) for value in histogram.getLevels())
        self._lut = np.asarray(histogram.getLookupTable(n=512, alpha=False), dtype=np.uint8)[:, :3]
        self.colored = bool((self._lut.max(axis=1).astype(int) - self._lut.min(axis=1)).max() > 6)
        layer = viewer.drawing_layer
        self._records = [record for record in layer.records() if layer.shown(record)]
        self._units = layer.x_units, layer.mark_units
        self._degree = window._wheel_degree()
        arrows = window.arrow_map_item
        self._arrows = arrows.copied() if arrows is not None and window.arrow_count else None
        self._key = self._key_of(window, look)
        units = [window.stack.axis_units(axis) for axis in "xy"]
        # A scale bar needs lengths along both axes; pixels are none.
        self.has_size = all(in_units(1.0, unit, "m") is not None for unit in units) and self.square
        self.in_pixels = all(no_unit(unit) or in_units(1.0, unit, "px") is not None for unit in units)
        x_ends, y_ends = (self.area.left(), self.area.right()), (self.area.top(), self.area.bottom())
        self.axes = {
            "top": Axis(*(x_ends[::-1] if right_to_left else x_ends), viewer.plot.getAxis("top")),
            "left": Axis(*(y_ends if downwards else y_ends[::-1]), viewer.plot.getAxis("left")),
        }
        self._take_titles()
        self.turned = {name: viewer.look.turned(name) for name in self.axes}
        self.moves = moves_of(window.stack.data_array.attrs)
        self.of = {name: [*viewer.look.shows(name), self.moves] for name in self.axes}
        self.notes: list[str] = []  # what the maker of the window has to say
        values = viewer.visible_image_data()
        finite = values[np.isfinite(values)]
        self._no_color = bool(finite.size) and not bool(np.any((finite >= self.levels[0]) & (finite <= self.levels[1])))

    def _take_pixels(self, viewer, item) -> None:
        """The pixels in view, turned as the window shows them, and where they
        lie: ``_pixels`` and ``_place`` (in fractions of the panel's plot)."""
        item.render()
        image = item.qimage
        rect = viewer._image_rect()  # of negative width where x runs from high to low
        columns, rows = image.width(), image.height()
        across = sorted((x - rect.left()) / rect.width() * columns for x in (self.area.left(), self.area.right()))
        down = sorted((y - rect.top()) / rect.height() * rows for y in (self.area.top(), self.area.bottom()))
        left, right = max(0, math.floor(across[0] + 1e-6)), min(columns, math.ceil(across[1] - 1e-6))
        top, bottom = max(0, math.floor(down[0] + 1e-6)), min(rows, math.ceil(down[1] - 1e-6))
        right, bottom = max(right, left + 1), max(bottom, top + 1)
        pixels = _premultiplied(image.copy(left, top, right - left, bottom - top))
        flip_x = (rect.width() < 0) != self._inverted[0]
        flip_y = (rect.height() < 0) == self._inverted[1]
        if flip_x or flip_y:
            pixels = pixels.mirrored(flip_x, flip_y)
        wide, high = across[1] - across[0], down[1] - down[0]
        x = (right - across[1] if flip_x else across[0] - left) / wide
        y = (bottom - down[1] if flip_y else down[0] - top) / high
        self._pixels = pixels
        self._place = QRectF(-x, -y, (right - left) / wide, (bottom - top) / high)

    def _key_of(self, window, look: dict) -> _ColorKey | None:
        """The key of complex values, as near to the edges of the image as in
        the window."""
        key = window.complex_key
        if key.mode is None:
            return None
        wide = key.minimumWidth()
        width, height = self._seen_pixels[0] / self.part.width(), self._seen_pixels[1] / self.part.height()
        place = look.get("key_place")
        if isinstance(place, (list, tuple)) and len(place) == 2:
            left, top = float(place[0]) * width, float(place[1]) * height
        else:  # its corner of a new window
            left, top = width - 10.0 - wide, 10.0
        place = []
        for at, start, seen, size in (
            (left, self.part.x() * width, self._seen_pixels[0], wide),
            (top, self.part.y() * height, self._seen_pixels[1], key.minimumHeight()),
        ):
            free = seen - size
            place.append(min(1.0, max(0.0, (at - start) / free)) if free > 0 else 1.0 if start <= at else 0.0)
        return _ColorKey(key._wheel_image().copy(), key.half_turn_text(), key.caption(), float(key.WHEEL), tuple(place))

    # ............................................................ what it shows
    @property
    def has_wheel(self) -> bool:
        return self._key is not None or any(record["kind"] == "colorwheel" for record in self._records)

    @property
    def has_scale_bar(self) -> bool:
        return any(record["kind"] == "scalebar" for record in self._records)

    @property
    def length_unit(self) -> str:
        return self._units[0]

    @property
    def depends_on_window_size(self) -> bool:
        """Lines, wheels and arrows keep their share of the window's image, and
        so does the shape of a plot without square pixels."""
        return bool(self._records or self._arrows is not None or self._key) or not self.square

    def usual_scale(self) -> str:
        """A scale bar where the axes are lengths (or the user drew one), else
        the axes: of a band map, say. Without a unit there is nothing to say:
        a note tells it."""
        return "bar" if self.has_size or self.has_scale_bar or self.in_pixels else "axes"

    def usual_color_bar(self) -> bool:
        return self.colored and not self.has_wheel

    def bar_name(self, panel: Panel) -> str:
        """The name of its color bar as it is printed."""
        return panel.words.get("bar", self.quantity)

    def same_colors(self, other) -> bool:
        """Whether one color bar does for both, if it has the same name."""
        return (
            isinstance(other, ImagePanel)
            and all(math.isclose(a, b, rel_tol=1e-9, abs_tol=0.0) for a, b in zip(self.levels, other.levels))
            and np.array_equal(self._lut, other._lut)
        )

    def _sides(self, panel: Panel, choices: Choices, drawn: Drawn) -> list[Side]:
        sides = []
        if choices.scale == "axes":
            for key, axis in self.axes.items():
                drawn.said[key] = axis.words
                if panel.words.get(key) and panel.typed_after.get(key, self.moves) != self.moves:
                    drawn.notes.append("its axis title was typed before the image was turned or flipped")
                _look_at_title(panel, key, drawn, self.real[key])
                sides.append(Side(key, axis, _word(panel, key, axis.words, {}, typed="title" in axis.own), tick=axis.tick))
        if choices.color_bar:
            drawn.said["bar"] = self.quantity
            _look_at_title(panel, "bar", drawn, drawn.said["bar"])
            words = _word(panel, "bar", self.quantity or None, {})
            low, high = self.levels
            sides.append(Side("bar", Axis(high, low), words, out=BAR_GAP + BAR_WIDE, tick=BAR_TICK))
        return sides

    def surroundings(self, panel: Panel, width: float, height: float, sizes: Sizes, choices: Choices) -> Drawn:
        """What stands around the plot at this size, and the room it takes."""
        drawn = Drawn(width, height)
        put_axes(drawn, self._sides(panel, choices, drawn), sizes)
        return drawn

    def drawn(self, panel: Panel, width: float, height: float, sizes: Sizes, choices: Choices) -> Drawn:
        drawn = Drawn(width, height)
        whole = QRectF(0.0, 0.0, width, height)
        inside = drawn.inside
        place = QTransform.fromScale(width, height).mapRect(self._place)
        inside.pixels(self._pixels, place, whole)
        share = (width / max(1.0, self._seen_pixels[0]), height / max(1.0, self._seen_pixels[1]))
        pixel = math.sqrt(share[0] * share[1])  # a pixel of the window, on the page
        if self._arrows is not None:
            to_page = QTransform.fromScale(width / self.area.width(), height / self.area.height())
            if self._inverted[0]:
                to_page = QTransform(-to_page.m11(), 0.0, 0.0, to_page.m22(), width, 0.0)
            if not self._inverted[1]:
                to_page = to_page * QTransform(1.0, 0.0, 0.0, -1.0, 0.0, height)
            to_page.translate(-self.area.left(), -self.area.top())
            self._arrows.paint_on_figure(inside, to_page, pixel / self._screen_ratio, sizes.line)
        key = self._key.laid(width, height, pixel) if self._key is not None else None
        self._put_drawing(drawn, panel, pixel, sizes, choices, key and key[0])
        if key is not None:
            self._key.paint(inside, *key, sizes)
            if not whole.contains(key[0]):
                drawn.notes.append("the key of its colors is larger than the image")
        if self._no_color:
            drawn.notes.append("all its values lie outside its color range")
        put_axes(drawn, self._sides(panel, choices, drawn), sizes)
        if choices.color_bar:
            self._put_color_bar(drawn, sizes)
        return drawn

    def _put_color_bar(self, drawn: Drawn, sizes: Sizes) -> None:
        """Every color of the image's table, the highest value on top."""
        rows = np.ascontiguousarray(
            np.dstack([self._lut[::-1, None, 2], self._lut[::-1, None, 1], self._lut[::-1, None, 0], np.full((len(self._lut), 1), 255, np.uint8)])
        )
        strip = QImage(rows.data, 1, len(rows), 4, QImage.Format.Format_ARGB32_Premultiplied).copy()
        bar = QRectF(drawn.width + BAR_GAP, 0.0, BAR_WIDE, drawn.height)
        drawn.around.pixels(strip, bar, bar)
        pen = QPen(BLACK, sizes.axis)
        pen.setJoinStyle(Qt.PenJoinStyle.MiterJoin)
        drawn.around.setPen(pen)
        drawn.around.setBrush(QBrush(Qt.BrushStyle.NoBrush))
        drawn.around.drawRect(bar)
        half = 0.5 * sizes.axis
        drawn.room = (drawn.room[0], max(drawn.room[1], half), drawn.room[2], max(drawn.room[3], half))

    # ............................................................. the drawing
    def _put_drawing(
        self, drawn: Drawn, panel: Panel, pixel: float, sizes: Sizes, choices: Choices, key: QRectF | None = None
    ) -> None:
        """``key``: where the key of the colors will stand."""
        records = [
            dict(record) for record in self._records
            if record["kind"] != "scalebar" or choices.scale == "bar"
        ]
        layer = _Wheels(_view_on_page(drawn, self.area, self._inverted), self._lut, self.levels, self._degree)
        try:
            layer.reversed = lambda: (self.turned["top"][0], self.turned["left"][0])
            layer.x_units, layer.mark_units = self._units
            layer.key_scale = pixel
            layer.figure = _on_page(pixel, sizes)
            # 600 dots an inch where a wheel stands (it is rendered 4 times finer).
            layer.wheel_pixels = pixel / sizes.point / 72.0 * 600.0 / 4.0
            whole = QRectF(0.0, 0.0, drawn.width, drawn.height)
            if choices.scale == "bar" and self.has_size:
                records = self._with_scale_bar(layer, records, panel, whole, [key] if key is not None else [])
            elif choices.scale == "bar" and not self.has_scale_bar:
                drawn.notes.append("its pixels have no size, so it has no scale bar")
            layer.set_records(records)
            layer.set_figure_part(self.part)
            layer.relayout()
            _paint_layer(layer, drawn)
        finally:
            layer.cleanup()

    def _typed_length(self, panel: Panel) -> float | None:
        """The length typed for the scale bar, in the unit the image has now;
        None where none was, or it is no length of this image."""
        length = panel.bar_length
        if length and panel.bar_unit:
            length = in_units(length, panel.bar_unit, self.length_unit)
        return float(length) if length else None

    def _with_scale_bar(self, layer, records: list[dict], panel: Panel, whole: QRectF, taken: list[QRectF]) -> list[dict]:
        """The user's own scale bar, or one of a round length in a corner where
        nothing else is: the lower right one, if it is free."""
        typed = self._typed_length(panel)
        if typed:
            records = [
                {**record, "length": typed} if record["kind"] == "scalebar" else record for record in records
            ]
        if not any(record["kind"] == "scalebar" for record in records):
            length = typed or nice_length(BAR_SHARE * self.area.width())
            margin = 0.45 * TEXT
            part = self.part

            def bar(right: bool, low: bool, high: float = 0.0) -> dict:
                x = 1.0 - margin / whole.width() if right else margin / whole.width()
                y = 1.0 - 1.2 * margin / whole.height() if low else (1.2 * margin + high) / whole.height()
                return {
                    "id": "scale bar of the figure", "kind": "scalebar", "pin": "window", "anchor": [float(right), 0.5],
                    "points": [[part.x() + x * part.width(), part.y() + y * part.height()]],
                    "length": length, "style": dict(KIND_STYLES["scalebar"]),
                }

            def laid(record: dict) -> tuple[QRectF, float]:
                """Where the bar stands, and what it covers of the others."""
                layer.set_records([*records, record])
                layer.set_figure_part(self.part)
                layer.relayout()
                items = {item.object_id: item for item in layer.items()}
                box = items.pop(record["id"]).outline_rect()
                near = QPainterPath()
                near.addRect(box.adjusted(-2.0, -2.0, 2.0, 2.0))
                covered = sum(rect_area(rect.intersected(box)) for rect in taken)
                for item in items.values():
                    if item.shape().intersects(near):
                        covered += max(1.0, sum(rect_area(rect.intersected(box)) for _text, rect in _texts_of(item)))
                return box, covered

            best = bar(True, True)
            box, least = laid(best)
            for right, low in ((False, True), (True, False), (False, False)):
                if not least:
                    break
                other = bar(right, low, box.height())
                _box, covered = laid(other)
                if covered < least:
                    best, least = other, covered
            records.append(best)
        return records


# --------------------------------------------------------------------- a graph
@dataclass
class Curve:
    """A curve as the graph draws it: on a log axis the log10 of its values."""

    key: str
    name: str
    x: np.ndarray
    y: np.ndarray
    style: ProfileCurveStyle
    dashed: bool = False  # the imaginary part of complex values
    typed: bool = False  # its name was typed in the window
    place: int = 0  # in the legend
    name_style: dict = field(default_factory=dict)  # as in the window
    axis: str = "left"
    zero: float | None = None  # where the axis has the zero of its data; None: 0, or the low end of a log axis
    errors: dict[str, tuple] = field(default_factory=dict)  # :func:`pyathina.curve_drawing.error_places`
    layer: tuple[int, ...] = ()  # the higher is painted over the others


def _color(name: str, opacity: float) -> QColor:
    color = QColor(name)
    color.setAlphaF(min(1.0, max(0.0, opacity)))
    return color


class GraphPanel(_WithAxes):
    """The curves of a graph with its axes and its legend."""

    kind = "graph"
    shape = None  # any

    def __init__(
        self, curves: Sequence[Curve], view, axes: dict[str, pg.AxisItem], words: dict[str, str | None], *,
        frame: bool = False, legend: bool | None = None, legend_place: Sequence[float] | None = None,
        drawing: Sequence[dict] = (), plot: Sequence[float] | None = None, title: str = "",
        title_style: dict | None = None, right=None,
    ) -> None:
        """``view``: the graph's view box, ``right``: that of its right axis;
        ``axes``: those of "left", "right" and "bottom" that are there, with
        what was typed for them; ``words``: what the data say an
        axis is called, where they say more than the graph (None: nobody
        knows); ``frame``, ``legend`` (None: nobody chose), ``legend_place``:
        as in the window; ``drawing``: what is drawn over it, and ``plot`` the
        size of the window's plot in its pixels; ``title``: the one typed above
        it (the name of its dataset, which a window shows, is none for a page), in its ``title_style``."""
        self.curves = [curve for curve in curves if len(curve.x)]
        (x0, x1), (y0, y1) = view.viewRange()
        x_ends, y_ends = (x0, x1), (y1, y0)
        if view.xInverted():
            x_ends = x_ends[::-1]
        if view.yInverted():
            y_ends = y_ends[::-1]
        self._x_ends, self._y_ends = x_ends, y_ends
        self._drawing, self._inverted = list(drawing), (view.xInverted(), view.yInverted())
        self._seen_pixels = tuple(plot or (640.0, 480.0))[:2]
        ends = {"left": y_ends, "bottom": x_ends}
        turns = {"left": view.yInverted(), "bottom": view.xInverted()}
        if "right" in axes:
            low, high = right.viewRange()[1]
            turns["right"] = right.yInverted()
            ends["right"] = (low, high) if turns["right"] else (high, low)
        self.axes = {key: Axis(*ends[key], axes[key]) for key in ("left", "right", "bottom") if key in axes}
        for key, text in words.items():
            if text != "":
                self.axes[key].words = text
        self._take_titles()
        self.turned = {}
        for key in self.axes:
            before = getattr(axes[key], "turned_before", None)
            self.turned[key] = turns[key], turns[key] if before is None else before
        self.title, self._title_style = title, title_style or {}
        self.frame, self._legend, self._legend_place = frame, legend, legend_place
        # (Without a left axis the view is as the right one.)
        self._log_axes = tuple(bool(axes[key].logMode) for key in ("bottom", "left" if "left" in axes else "right"))
        self.notes: list[str] = []

    @property
    def depends_on_window_size(self) -> bool:
        """Drawn lines keep their share of the window's plot."""
        return bool(self._drawing)

    def usual_legend(self) -> bool:
        return len(self.curves) > 1 if self._legend is None else self._legend

    def _sides(self, panel: Panel, drawn: Drawn) -> list[Side]:
        sides = []
        for key, axis in self.axes.items():
            drawn.said[key] = axis.words or ""
            _look_at_title(panel, key, drawn, self.real[key])
            words = _word(panel, key, axis.words, {}, typed="title" in axis.own)
            if words is None and axis.labels != "none":
                drawn.notes.append("an axis has no name: double-click “name?”")
            sides.append(Side(key, axis, words, tick=axis.tick))
        return sides

    def surroundings(self, panel: Panel, width: float, height: float, sizes: Sizes, choices: Choices) -> Drawn:
        drawn = Drawn(width, height)
        put_axes(drawn, self._sides(panel, drawn), sizes)
        self._put_title(drawn, panel)
        return drawn

    def _put_title(self, drawn: Drawn, panel: Panel) -> None:
        drawn.said["title"] = self.title
        text = _word(panel, "title", self.title, self._title_style, typed=True)
        if not text:
            return
        lines = _wrapped(text, drawn.width)
        line = _line_step(lines)
        widest = max(map(text_width, lines))
        if widest > drawn.width + 0.5:
            drawn.notes.append("its title is longer than the graph")
        below = TITLE_GAP + _drop(lines[-1])
        for number, one in enumerate(reversed(lines)):
            drawn.around.text(0.5 * drawn.width, -(below + number * line + metrics().descent()), one, align=0.5)
        high = below + len(lines) * line + _rise(lines[0])
        beside = max(0.0, 0.5 * (widest - drawn.width))
        drawn.words["title"] = QRectF(0.5 * (drawn.width - widest), -high, widest, high - TITLE_GAP)
        left, top, right, bottom = drawn.room
        drawn.room = max(left, beside), max(top, high), max(right, beside), bottom

    def _up(self, curve: Curve, y, height: float) -> np.ndarray:
        """Where its axis has these y on the page."""
        axis = self.axes[curve.axis]
        with np.errstate(all="ignore"):
            return (np.asarray(y, dtype=np.float64) - axis.start) / (axis.end - axis.start) * height

    def _across(self, x, width: float) -> np.ndarray:
        x0, x1 = self._x_ends
        with np.errstate(all="ignore"):
            return (np.asarray(x, dtype=np.float64) - x0) / (x1 - x0) * width

    def _placed(self, curve: Curve, width: float, height: float) -> tuple[np.ndarray, np.ndarray]:
        """The curve's points on the page, NaN where there is none."""
        x, y = self._across(curve.x, width), self._up(curve, curve.y, height)
        lost = ~(np.isfinite(x) & np.isfinite(y))
        x[lost] = y[lost] = np.nan
        return x, y

    def drawn(self, panel: Panel, width: float, height: float, sizes: Sizes, choices: Choices) -> Drawn:
        drawn = Drawn(width, height)
        inside = drawn.inside
        sides = self._sides(panel, drawn)
        _paint_grid(inside, sides, width, height, sizes)
        in_sight = []
        for curve in sorted(self.curves, key=lambda one: one.layer):
            x, y = self._placed(curve, width, height)
            in_sight.append(cut_line(x, y, (0.0, 0.0, width, height)))
            self._put_curve(inside, curve, x, y, width, height, sizes)
        if self.curves and not any(len(x) for x, _y in in_sight):
            drawn.notes.append("its curves lie outside its axes")
        put_axes(drawn, sides, sizes)
        self._put_title(drawn, panel)
        if self.frame:
            _paint_frame(drawn, sides, sizes)
        layer = self._drawing_on(drawn, sizes)
        try:
            if choices.legend and self.curves:
                self._put_legend(drawn, panel, in_sight + [_around(item.outline_rect()) for item in layer.items()], sizes)
            _paint_layer(layer, drawn)
        finally:
            layer.cleanup()
        return drawn

    def _drawing_on(self, drawn: Drawn, sizes: Sizes) -> DrawingLayer:
        (x0, x1), (y0, y1) = sorted(self._x_ends), sorted(self._y_ends)
        wide, high = self._seen_pixels
        layer = DrawingLayer(_view_on_page(drawn, QRectF(x0, y0, x1 - x0, y1 - y0), self._inverted))
        layer.log_axes = lambda: self._log_axes
        layer.figure = _on_page(math.sqrt(drawn.width / wide * drawn.height / high), sizes)
        layer.set_records(self._drawing)
        return layer

    def _put_curve(
        self, painted: Painted, curve: Curve, x: np.ndarray, y: np.ndarray, width: float, height: float, sizes: Sizes
    ) -> None:
        style, axis = curve.style, self.axes[curve.axis]
        color = _color(style.color, style.opacity)
        frame = (-FAR, -FAR, width + FAR, height + FAR)
        # A log axis has no zero: to its low end, the upper edge where y runs down.
        endless = curve.zero is None and axis.log
        base = (height if axis.start > axis.end else 0.0) if endless else float(self._up(curve, curve.zero or 0.0, height))
        thick = max(sizes.line, sizes.curve * style.width / USUAL_CURVE)
        pen = QPen(color, thick)
        pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        pen.setStyle(Qt.PenStyle.DashLine if curve.dashed else LINE_STYLE_QT.get(style.line_style, Qt.PenStyle.SolidLine))
        if style.mode in ("sticks", "bars"):
            bars, up, low = style.mode == "bars", np.clip(y, -FAR, height + FAR), np.clip(np.full(len(y), base), -FAR, height + FAR)
            left, right = (np.clip(one, -FAR, width + FAR) for one in (bar_ends(x) if bars else (x, x)))
            if bars and style.fill_enabled and not curve.dashed:
                painted.setPen(QPen(Qt.PenStyle.NoPen))
                painted.setBrush(QBrush(_color(style.fill_color, style.fill_opacity)))
                painted.boxes(left, right, low, up, lines=False)
            painted.setPen(pen)
            painted.setBrush(QBrush(Qt.BrushStyle.NoBrush))
            painted.boxes(left, right, low, up, lines=not bars)
        self._put_errors(painted, curve, width, height, sizes)
        if style.mode in ("sticks", "bars"):
            return
        if style.fill_enabled and not curve.dashed:
            painted.setPen(QPen(Qt.PenStyle.NoPen))
            painted.setBrush(QBrush(_color(style.fill_color, style.fill_opacity)))
            for run in _runs(x, y):
                part = slice(run.start, run.stop)
                corners = cut_area(np.r_[x[run[0]], x[part], x[run[-1]]], np.r_[base, y[part], base], frame)
                if len(corners[0]):
                    painted.filled(*corners)
        painted.setPen(pen)
        painted.setBrush(QBrush(Qt.BrushStyle.NoBrush))
        if style.mode != "markers":
            painted.curve(x, y, frame)
        if style.symbol != "none" and style.symbol in Symbols:
            size = sizes.curve * style.symbol_size / USUAL_CURVE
            pen.setStyle(Qt.PenStyle.SolidLine)
            painted.setPen(pen)
            painted.setBrush(QBrush(color))
            shape = QTransform.fromScale(size, size).map(Symbols[style.symbol])
            with np.errstate(invalid="ignore"):
                near = (x >= -size) & (x <= width + size) & (y >= -size) & (y <= height + size)
            painted.symbols(shape, x[near], y[near], color.alpha() == 255)

    def _put_errors(self, painted: Painted, curve: Curve, width: float, height: float, sizes: Sizes) -> None:
        """Its error bars, or the shading in their place."""
        bars, style = curve.style.error_bars, curve.style
        color = _color(*bars.drawn_color(style.color, style.opacity))
        edges = {"x": (-FAR, width + FAR), "y": (-FAR, height + FAR)}
        cap = 0.5 * sizes.curve * bars.cap_width / USUAL_CURVE

        def pen(thickness: float) -> QPen:
            found = QPen(color, max(sizes.line, sizes.curve * thickness / USUAL_CURVE))
            found.setCapStyle(Qt.PenCapStyle.FlatCap)
            return found

        painted.setBrush(QBrush(Qt.BrushStyle.NoBrush))
        for axis, (across, start, pair) in curve.errors.items():
            def along(values, axis=axis) -> np.ndarray:
                return self._across(values, width) if axis == "x" else self._up(curve, values, height)

            across = self._up(curve, across, height) if axis == "x" else self._across(across, width)
            start, pair = along(start), tuple(None if end is None else along(end) for end in pair)
            if axis == "y" and bars.shading:
                painted.setPen(QPen(Qt.PenStyle.NoPen))
                painted.setBrush(QBrush(color))
                for outline in shading_outlines(across, start, pair):
                    corners = cut_area(*outline.T, (-FAR, -FAR, width + FAR, height + FAR))
                    if len(corners[0]):
                        painted.filled(*corners)
                painted.setBrush(QBrush(Qt.BrushStyle.NoBrush))
                continue
            for end in pair:
                if end is None:
                    continue
                begin, stop = np.clip(start, *edges[axis]), np.clip(end, *edges[axis])
                if bars.bar_thickness:
                    painted.setPen(pen(bars.bar_thickness))
                    painted.boxes(*((begin, stop, across, across) if axis == "x" else (across, across, begin, stop)), lines=True)
                if cap and bars.cap_thickness:
                    painted.setPen(pen(bars.cap_thickness))
                    there = np.where(np.isfinite(start), stop, np.nan)
                    low, high = across - cap, across + cap
                    painted.boxes(*((there, there, low, high) if axis == "x" else (low, high, there, there)), lines=True)

    # .............................................................. the legend
    def _put_legend(self, drawn: Drawn, panel: Panel, points, sizes: Sizes) -> None:
        names = [_word(panel, curve.key, curve.name, curve.name_style, typed=curve.typed) for curve in self.curves]
        rows = sorted(((curve, name) for curve, name in zip(self.curves, names) if name), key=lambda row: row[0].place)
        for curve in self.curves:
            drawn.said[curve.key] = curve.name
        if not rows:
            return
        gap = 0.4 * TEXT
        # In as many columns as it needs to be no higher than the graph; names
        # that still have no room are left out, and the note says which.
        most = max(1, int((drawn.height - 1.6 * LEGEND_MARGIN) / LEGEND_ROW + 1e-6))
        columns, widths = [rows], []
        for count in range(1, len(rows) + 1):
            each = math.ceil(len(rows) / count)
            tried = [rows[start : start + each] for start in range(0, len(rows), each)]
            wide = [LEGEND_SAMPLE + gap + max(text_width(name) for _curve, name in column) for column in tried]
            if count > 1 and sum(wide) + LEGEND_SAMPLE * (len(wide) - 1) > drawn.width - 2 * LEGEND_MARGIN:
                break
            columns, widths = tried, wide
            if each <= most:
                break
        left_out = [name for column in columns for _curve, name in column[most:]] if len(columns[0]) > most else []
        columns = [column[:most] for column in columns]
        size = sum(widths) + LEGEND_SAMPLE * (len(widths) - 1), max(map(len, columns)) * LEGEND_ROW
        free = QRectF(
            LEGEND_MARGIN, 0.6 * LEGEND_MARGIN,
            max(0.0, drawn.width - size[0] - 2 * LEGEND_MARGIN), max(0.0, drawn.height - size[1] - 1.6 * LEGEND_MARGIN),
        )
        place = panel.legend_place or self._legend_place
        if place is not None:
            left, top = free.left() + place[0] * free.width(), free.top() + place[1] * free.height()
        else:
            left, top, covered = _emptiest(free, size, points, drawn.width, drawn.height)
            if covered:
                what = "a curve or the drawing" if self._drawing else "a curve"
                drawn.notes.append(f"its legend covers {what}: drag it, or make the row higher")
        if left_out:
            names = ", ".join(map(_shortened, left_out[:3])) + (f" and {len(left_out) - 3} more" if len(left_out) > 3 else "")
            drawn.notes.append(f"its legend has no room for {names}: make the row higher")
        if size[0] > drawn.width or size[1] > drawn.height:
            drawn.notes.append("its legend is larger than the graph")
        painted, cap = drawn.inside, metrics().capHeight()
        starts = [left + sum(widths[:n]) + LEGEND_SAMPLE * n for n in range(len(widths))]
        for left, number, (curve, name) in (
            (start, number, entry) for start, column in zip(starts, columns) for number, entry in enumerate(column)
        ):
            middle = top + (number + 0.5) * LEGEND_ROW
            style = curve.style
            pen = QPen(_color(style.color, style.opacity), max(sizes.line, sizes.curve * style.width / USUAL_CURVE))
            pen.setCapStyle(Qt.PenCapStyle.FlatCap)
            pen.setStyle(Qt.PenStyle.DashLine if curve.dashed else LINE_STYLE_QT.get(style.line_style, Qt.PenStyle.SolidLine))
            fill, lines = sample_shapes(style.mode, LEGEND_SAMPLE, LEGEND_ROW)
            if style.fill_enabled and style.mode != "sticks" and not curve.dashed:
                painted.fillPath(fill.translated(left, middle - 0.5 * LEGEND_ROW), QBrush(_color(style.fill_color, style.fill_opacity)))
            painted.setPen(pen)
            painted.setBrush(QBrush(Qt.BrushStyle.NoBrush))
            if style.mode in ("sticks", "bars"):
                painted.drawPath(lines.translated(left, middle - 0.5 * LEGEND_ROW))
            elif style.mode != "markers":
                painted.drawLine(QPointF(left, middle), QPointF(left + LEGEND_SAMPLE, middle))
            if style.symbol != "none" and style.symbol in Symbols:
                mark = sizes.curve * style.symbol_size / USUAL_CURVE
                pen.setStyle(Qt.PenStyle.SolidLine)
                painted.setPen(pen)
                painted.setBrush(QBrush(_color(style.color, style.opacity)))
                shape = QTransform.fromScale(mark, mark).map(Symbols[style.symbol])
                painted.drawPath(shape.translated(left + 0.5 * LEGEND_SAMPLE, middle))
                painted.setBrush(QBrush(Qt.BrushStyle.NoBrush))
            x = left + LEGEND_SAMPLE + gap
            painted.text(x, middle + 0.5 * cap, name)
            drawn.words[curve.key] = QRectF(x, middle - 0.5 * LEGEND_ROW, text_width(name), LEGEND_ROW)
        drawn.legend, drawn.legend_free = QRectF(starts[0], top, *size), free


def cut_line(x: np.ndarray, y: np.ndarray, frame: tuple[float, float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    """The part of a line inside ``frame`` (left, top, right, bottom), NaN
    between its pieces. It is cut where it meets the frame, both coordinates
    together: a far point moved nearer gave the line another slope."""
    left, top, right, bottom = frame
    there = np.isfinite(x) & np.isfinite(y)
    with np.errstate(all="ignore"):
        inside = there & (x >= left) & (x <= right) & (y >= top) & (y <= bottom)
        if np.array_equal(inside, there) and there.any():
            return x, y
        x0, y0, dx, dy = x[:-1], y[:-1], np.diff(x), np.diff(y)
        start, end = np.zeros(len(dx)), np.ones(len(dx))
        seen = there[:-1] & there[1:] & np.isfinite(dx) & np.isfinite(dy)
        for step, room in ((-dx, x0 - left), (dx, right - x0), (-dy, y0 - top), (dy, bottom - y0)):
            at = room / step
            start = np.where(step < 0, np.maximum(start, at), start)
            end = np.where(step > 0, np.minimum(end, at), end)
            seen &= (step != 0) | (room >= 0)
        found = np.flatnonzero(seen & (start <= end))
        ends = [
            (np.where(at <= 0, x0, np.where(at >= 1, x[1:], x0 + at * dx)), np.where(at <= 0, y0, np.where(at >= 1, y[1:], y0 + at * dy)))
            for at in (start, end)
        ]
    # A piece goes on where the one before ended at the same point.
    new = np.ones(len(found), dtype=bool)
    new[1:] = (np.diff(found) != 1) | (end[found[:-1]] < 1) | (start[found[1:]] > 0)
    wanted = np.column_stack((new, new, np.ones(len(found), dtype=bool)))
    gap = np.full(len(found), np.nan)
    line = [np.column_stack((gap, ends[0][axis][found], ends[1][axis][found]))[wanted] for axis in (0, 1)]
    # A point between two gaps is no line, but may have a symbol.
    alone = inside & ~np.r_[False, there[:-1]] & ~np.r_[there[1:], False]
    for values, axis in ((x, 0), (y, 1)):
        points = np.column_stack((np.full(int(alone.sum()), np.nan), values[alone])).ravel()
        line[axis] = np.concatenate((line[axis], points))
    return line[0], line[1]


def cut_area(x: np.ndarray, y: np.ndarray, frame: tuple[float, float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    """The part of an area inside ``frame``, by its corners."""
    points = np.column_stack((x, y))
    for axis, limit, sign in ((0, frame[0], 1.0), (0, frame[2], -1.0), (1, frame[1], 1.0), (1, frame[3], -1.0)):
        if not len(points):
            break
        depth = sign * (points[:, axis] - limit)
        before, depth_before = np.roll(points, 1, axis=0), np.roll(depth, 1)
        inside = depth >= 0
        crossing = inside != (depth_before >= 0)
        with np.errstate(all="ignore"):
            share = depth_before / (depth_before - depth)
            meets = before + share[:, None] * (points - before)
        meets[:, axis] = limit
        points = np.stack((meets, points), axis=1)[np.column_stack((crossing, inside))]
    return points[:, 0], points[:, 1]


def _runs(x: np.ndarray, y: np.ndarray) -> list[range]:
    """The points in runs without a gap (NaN)."""
    there = np.isfinite(x) & np.isfinite(y)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], there.view(np.int8), [0]))))
    return [range(int(start), int(end)) for start, end in zip(edges[::2], edges[1::2])]


def _emptiest(free: QRectF, size: tuple[float, float], points, width: float, height: float) -> tuple[float, float, bool]:
    """Where a legend covers none of the curves, or the least of them: of the
    places that do, the one nearest to a corner, first an upper one."""
    dots = []
    for x, y in points:
        for run in _runs(x, y):
            px, py = x[run.start : run.stop], y[run.start : run.stop]
            if len(px) == 1:
                dots.append(np.column_stack((px, py)))
                continue
            # Every unit and a half along the line, that a steep edge counts too.
            length = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(px), np.diff(py)))))
            if not length[-1] > 0.0:
                continue
            along = np.linspace(0.0, length[-1], int(min(4000, max(2, length[-1] / 1.5))))
            dots.append(np.column_stack((np.interp(along, length, px), np.interp(along, length, py))))
    dots = np.concatenate(dots) if dots else np.empty((0, 2))
    near = (dots[:, 0] >= 0) & (dots[:, 0] <= width) & (dots[:, 1] >= 0) & (dots[:, 1] <= height)
    dots = dots[near]
    best, least = (free.left(), free.top()), None
    around = 3.0
    for fx, fy in itertools.product(np.linspace(0.0, 1.0, 25), np.linspace(0.0, 1.0, 17)):
        left, top = free.left() + fx * free.width(), free.top() + fy * free.height()
        inside = (
            (dots[:, 0] > left - around) & (dots[:, 0] < left + size[0] + around)
            & (dots[:, 1] > top - around) & (dots[:, 1] < top + size[1] + around)
        )
        from_corner = min(fx, 1.0 - fx) + min(fy, 1.0 - fy) + 0.05 * fy + 0.001 * (1.0 - fx)
        cost = (int(inside.sum()), from_corner)
        if least is None or cost < least:
            best, least = (left, top), cost
    return float(best[0]), float(best[1]), bool(least and least[0])
