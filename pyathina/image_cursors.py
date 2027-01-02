"""Cursors A, B, C and D of an image window (⌘I), in the pairs A, B and C, D
like those of Igor's info panel.

⌘I shows cursor A and, under the image, a strip with a line for each cursor:
its x and y, to read or to type, and the value of its pixel; for a pair also
Δx, Δy and the distance. The letters that are not on the image stand in the
strip: drag one onto the image, or click it. A cursor dragged off the image
goes back to the strip. Each cursor sits on a pixel, as cursor A does
everywhere (see pyathina.info_cursor).

A right-click on a cursor, or on its letter in the strip, opens the menu of its
look: the shape, the size and the letters count for the pair, the color for
each cursor. New windows begin with what was chosen last. ⇧-drag moves both
cursors of a pair.

The strip, the marks and the menu (``CursorStrip``, ``CursorMark``,
``StripCursor`` and ``StripCursors``) serve the graphs of curves too: see
pyathina.graph_cursors.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import replace
from typing import NamedTuple

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QObject, QPoint, QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QActionGroup, QColor, QFont, QPainterPath, QPolygonF, qGray
from PyQt6.QtWidgets import (
    QApplication,
    QColorDialog,
    QHBoxLayout,
    QLabel,
    QMenu,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from pyathina.drawing_palette import _swatch_icon, rule
from pyathina.formatting import parse_finite, same_unit
from pyathina.info_cursor import (
    CURSOR_COLOR,
    IMAGE_KEYS,
    ImageReadout,
    InfoCursor,
    PixelReading,
    PointReading,
    Quantity,
    ReadingLine,
    _number,
    move_shortcuts,
    pixel_under,
)
from pyathina.models import _coord_edges, nearest_pixel
from pyathina.place_fields import WideField, short_names
from pyathina.plain_text import plain_label
from pyathina.settings import app_settings
from pyathina.shortcut_cheatsheet import native_shortcut_text
from pyathina.theme import tokens
from pyathina.ui_features import say_in_window

LETTERS = "ABCD"
PAIRS = ("AB", "CD")
SHAPES = {"cross": "Cross", "crosshair": "Crosshair"}
SIZES = {"small": "Small", "medium": "Medium", "large": "Large"}
# Of each size, in screen pixels: an arm of the cross, the width of its
# lines, the width of a crosshair's lines.
_MEASURES = {"small": (10.0, 1.5, 1.0), "medium": (17.0, 2.0, 2.0), "large": (30.0, 3.5, 3.0)}
# Seen on grey images.
COLORS = {
    "Green": CURSOR_COLOR,
    "Red": "#dc2626",
    "Blue": "#2563eb",
    "Yellow": "#facc15",
    "Cyan": "#22d3ee",
    "White": "#ffffff",
}
LOOK_KEY = "image_cursors/look"
_LETTER_PIXELS = 17  # the height of a letter on the image
_ROOM = 4.0  # screen pixels around a mark that still count as on it
# How far beyond the image or graph a cursor is dragged before it comes off,
# in screen pixels: one dropped on the outermost pixels stays.
_OFF = 10.0
_PAIR_DIGITS = 5
_BADGE = 18


# ------------------------------------------------------------------ the look
def usual_look(colors: dict[str, str] = COLORS) -> dict:
    """{pair: {"shape", "size", "letters"}, letter: color}."""
    look: dict = {pair: {"shape": "cross", "size": "medium", "letters": True} for pair in PAIRS}
    look.update(zip(LETTERS, colors.values()))
    return look


def stored_look(key: str = LOOK_KEY, colors: dict[str, str] = COLORS) -> dict:
    """What was chosen last; the usual look where nothing (or nothing
    readable) is stored."""
    look = usual_look(colors)
    try:
        stored = json.loads(str(app_settings().value(key, "") or "{}"))
    except ValueError:
        stored = {}
    if not isinstance(stored, dict):
        return look
    for pair in PAIRS:
        kept = stored.get(pair)
        if not isinstance(kept, dict):
            continue
        for part, choices in (("shape", list(SHAPES)), ("size", list(SIZES)), ("letters", [True, False])):
            if kept.get(part) in choices:
                look[pair][part] = kept[part]
    for letter in LETTERS:
        color = stored.get(letter)
        if isinstance(color, str) and QColor(color).isValid():
            look[letter] = color
    return look


def pair_of(letter: str) -> str:
    return next(pair for pair in PAIRS if letter in pair)


def _badge_style(color: str | None) -> str:
    """A letter in the strip: on a disc of its cursor's color, or (None) in
    a ring while it is not on the image."""
    shape = f"border-radius: {_BADGE // 2}px; font-weight: bold;"
    if color is None:
        grey = tokens().muted
        return f"{shape} color: {grey}; border: 1px solid {grey}; background: transparent;"
    text = "#1b1f24" if qGray(QColor(color).rgb()) > 140 else "white"
    return f"{shape} color: {text}; border: 1px solid {QColor(color).darker(125).name()}; background: {color};"


# ------------------------------------------------------- what the image shows
class HairLine(pg.InfiniteLine):
    """A line of a crosshair. It takes right-clicks only."""

    menu_asked = pyqtSignal(QPoint)

    def __init__(self, angle: float) -> None:
        # The hover pen is never drawn (the line does not move by itself); its
        # width is the room beside the line that counts as on it.
        super().__init__(angle=angle, movable=False, hoverPen=pg.mkPen(width=2 * _ROOM))

    def hoverEvent(self, event) -> None:  # noqa: N802 (pyqtgraph API)
        if not event.isExit():
            event.acceptClicks(Qt.MouseButton.RightButton)

    def mouseClickEvent(self, event) -> None:  # noqa: N802 (pyqtgraph API)
        if event.button() == Qt.MouseButton.RightButton:
            event.accept()
            self.menu_asked.emit(event.screenPos().toPoint())


class CursorMark(pg.TargetItem):
    """The cross of a cursor (or the middle of its crosshair) and its letter,
    of one size on the screen. The mouse takes it at both."""

    menu_asked = pyqtSignal(QPoint)
    taken = pyqtSignal(bool)  # a drag begins; True: with ⇧ held
    dragged = pyqtSignal(QPointF)  # to this place of the view
    dropped = pyqtSignal()

    def __init__(self, letter: str) -> None:
        super().__init__(size=1, symbol="+", brush=pg.mkBrush(None), hoverBrush=pg.mkBrush(None))
        self.letter = letter
        self._with_letter = True
        self._crosshair = False
        self._arm = 0.0

    def set_look(self, color: str, *, shape: str, size: str, letters: bool) -> None:
        self._arm, width, _hair = _MEASURES[size]
        self._crosshair = shape == "crosshair"
        self._with_letter = letters
        for set_pen, more in ((self.setPen, 0.0), (self.setHoverPen, 1.5)):
            pen = pg.mkPen(color, width=width + more)
            pen.setCapStyle(Qt.PenCapStyle.FlatCap)
            set_pen(pen)
        self._look_again()

    def setPos(self, *args) -> None:  # noqa: N802 (pyqtgraph API)
        super().setPos(*args)
        self._look_again()  # the letter changes sides near an edge

    def _look_again(self) -> None:
        self.prepareGeometryChange()
        self._shape = None
        self.update()

    def _letter_path(self, middle: QPointF) -> QPainterPath:
        """The letter, right above the middle (a place on the screen); left
        of it or below where the graph ends there. In screen pixels from the
        middle."""
        path = QPainterPath()
        view_box = self.getViewBox()
        if not self._with_letter or view_box is None:
            return path
        font = QFont(QApplication.font())
        font.setPixelSize(_LETTER_PIXELS)
        font.setBold(True)
        path.addText(0.0, 0.0, font, self.letter)
        box, gap = path.boundingRect(), 7.0
        graph = self.getViewWidget().viewportTransform().mapRect(view_box.sceneBoundingRect())
        beside = middle.x() + gap + box.width() <= graph.right()
        above = middle.y() - gap - box.height() >= graph.top()
        path.translate(
            gap - box.left() if beside else -gap - box.right(),
            -gap - box.bottom() if above else gap - box.top(),
        )
        return path

    def _paths(self) -> tuple[QPainterPath, ...] | None:
        """The cross, the letter and the area the mouse takes, in the item's
        own units; None until the graph is on the screen."""
        transform = self.deviceTransform_()
        if transform is None:
            return None
        middle = transform.map(QPointF(0.0, 0.0))
        arm = self._arm
        cross = QPainterPath()
        for dx, dy in ((arm, 0.0), (0.0, arm)):
            cross.moveTo(-dx, -dy)
            cross.lineTo(dx, dy)
        letter = self._letter_path(middle)
        area = QPainterPath()
        area.setFillRule(Qt.FillRule.WindingFill)
        long, narrow = arm + _ROOM, self.hoverPen.widthF() / 2.0 + _ROOM
        area.addRect(QRectF(-long, -narrow, 2.0 * long, 2.0 * narrow))
        area.addRect(QRectF(-narrow, -long, 2.0 * narrow, 2.0 * long))
        if not letter.isEmpty():
            area.addRect(letter.boundingRect().adjusted(-_ROOM, -_ROOM, _ROOM, _ROOM))
        back = pg.functions.invertQTransform(transform)
        return tuple(back.map(path.translated(middle)) for path in (cross, letter, area))

    def generateShape(self) -> QPainterPath | None:  # noqa: N802 (pyqtgraph API)
        paths = self._paths()
        return None if paths is None else paths[2]

    def paint(self, painter, *_args) -> None:
        paths = self._paths()
        if paths is None:
            return
        cross, letter, _area = paths
        painter.setRenderHint(painter.RenderHint.Antialiasing)
        if not self._crosshair or self.mouseHovering:
            painter.setPen(self.currentPen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(cross)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(self.pen.color())
        painter.drawPath(letter)

    def hoverEvent(self, event) -> None:  # noqa: N802 (pyqtgraph API)
        super().hoverEvent(event)
        if not event.isExit():
            event.acceptClicks(Qt.MouseButton.RightButton)

    def mouseDragEvent(self, event) -> None:  # noqa: N802 (pyqtgraph API)
        if event.button() != Qt.MouseButton.LeftButton:
            return
        event.accept()
        if event.isStart():
            self.symbolOffset = self.pos() - self.mapToView(event.buttonDownPos())
            self.moving = True
            # ⇧ as the button went down; the event has the keys of now.
            held = [press.modifiers() for press in self.scene().clickEvents if press.button() == event.button()]
            self.taken.emit(bool(held and held[0] & Qt.KeyboardModifier.ShiftModifier))
        if not self.moving:
            return
        self.dragged.emit(QPointF(self.symbolOffset + self.mapToView(event.pos())))
        if event.isFinish():
            self.moving = False
            self.dropped.emit()

    def mouseClickEvent(self, event) -> None:  # noqa: N802 (pyqtgraph API)
        if event.button() != Qt.MouseButton.RightButton:
            return
        event.accept()
        if self.moving:  # a right-click ends a drag
            self.moving = False
            self.dropped.emit()
            return
        self.menu_asked.emit(event.screenPos().toPoint())


# ------------------------------------------------------------------ the strip
class LetterBadge(QLabel):
    """A letter that is not on the image or graph: dragged onto it, or
    clicked."""

    clicked = pyqtSignal()
    dragged = pyqtSignal(QPoint)  # the mouse, on the screen
    dropped = pyqtSignal()

    def __init__(self, letter: str, where: str) -> None:
        super().__init__(letter)
        self.setFixedSize(_BADGE, _BADGE)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.refresh_look()
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setToolTip(f"Cursor {letter}: drag it onto the {where}, or click to put it in the middle")
        self._pressed: QPoint | None = None
        self._dragging = False

    def refresh_look(self) -> None:
        """The ring in the grey of the light or dark appearance."""
        self.setStyleSheet(_badge_style(None))

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if event.button() == Qt.MouseButton.LeftButton:
            self._pressed = event.globalPosition().toPoint()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if self._pressed is None:
            return
        place = event.globalPosition().toPoint()
        if (place - self._pressed).manhattanLength() >= QApplication.startDragDistance():
            self._dragging = True
        if self._dragging:
            self.dragged.emit(place)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if event.button() != Qt.MouseButton.LeftButton or self._pressed is None:
            return
        dragging, self._pressed, self._dragging = self._dragging, None, False
        if dragging:
            self.dropped.emit()
        elif self.rect().contains(event.position().toPoint()):
            self.clicked.emit()


class _Readings(QWidget):
    """The value of a cursor and, right of it, the line of its pair, in the
    room the fields leave. Both lines of a pair part it alike."""

    _GAP = 14

    def __init__(self) -> None:
        super().__init__()
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.value = ReadingLine(self)
        self.of_pair = ReadingLine(self)
        self.mate = self  # the other cursor's readings
        self.pair_forms = [""]  # of the pair's line
        self.pair_whole = ""
        self.forms = [""]  # of the value's line, the longest first
        self.whole = ""
        self.bare = ""  # the value alone

    def sizeHint(self):  # noqa: N802 (Qt API)
        return self.value.sizeHint()

    def set_pair(self, forms: list[str], whole: str) -> None:
        self.pair_forms, self.pair_whole = forms, whole
        self.of_pair.set_lines(forms, whole)

    def set_value(self, forms: list[str], whole: str, bare: str) -> None:
        self.forms, self.whole, self.bare = forms, whole, bare
        self.part()

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().resizeEvent(event)
        self.part()
        self.mate.part()

    def part(self) -> None:
        """Room for the value alone first, then for the pair, then for what
        else there is to read on the pixel."""
        metrics = self.fontMetrics()

        def longest(*texts: str) -> int:
            return max(metrics.horizontalAdvance(text) for text in texts)

        both = (self, self.mate)
        wanted = longest(*(each.pair_forms[0] for each in both))
        # In steps, so that the line stands still while the numbers change.
        wanted = (wanted // 20 + 1) * 20 if wanted else 0
        # A free cursor on a graph has a field more, and less room.
        room = min(each.width() - longest(each.bare) for each in both) - self._GAP
        # Whole, or not at all: a number without its end is another one.
        pair = min(wanted, room) if longest(*(each.pair_forms[-1] for each in both)) <= room else 0
        self.of_pair.setVisible(pair > 0)
        self.of_pair.setGeometry(self.width() - pair, 0, pair, self.height())
        self.value.setGeometry(0, 0, self.width() - (pair + self._GAP if pair else 0), self.height())
        # Differences without room are still there to copy, and in the tooltip.
        unseen = [] if pair or not self.pair_whole else [self.pair_whole]
        self.value.set_lines(self.forms, "  ·  ".join([self.whole, *unseen]))


class CursorRow(QWidget):
    """The line of a cursor on an image in the strip."""

    where = "image"
    keys = f"{native_shortcut_text('Alt')} with the arrow keys moves it by a pixel"
    takes = "the cursor goes to the nearest pixel"  # a typed number

    def __init__(self, letter: str) -> None:
        super().__init__()
        self.badge = QLabel(letter)
        self.badge.setFixedSize(_BADGE, _BADGE)
        self.badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.badge.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.badge.setToolTip(
            f"Cursor {letter}: drag it on the {self.where}, or off the {self.where} to remove it. "
            f"{native_shortcut_text('Shift')}-drag moves both of a pair. "
            f"{self.keys} ({native_shortcut_text('Shift')}: ten). Right-click: shape, size and color."
        )
        self.fields = {"x": WideField(), "y": WideField()}
        self.readings = _Readings()
        self.lbl_values = self.readings.value
        self.lbl_pair = self.readings.of_pair
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(self.badge)
        self.names = {"x": plain_label("x"), "y": plain_label("y")}
        for axis, field in self.fields.items():
            field.setAccessibleName(f"{axis} of cursor {letter}")
            layout.addWidget(self.names[axis])
            layout.addWidget(field)
        layout.addWidget(self.readings, stretch=1)

    def set_reading(self, reading: PixelReading | PointReading | None, nothing: str) -> None:
        for field in self.fields.values():
            field.setEnabled(reading is not None)
        if reading is None:
            for field in self.fields.values():
                field.set_number("")
            self.readings.set_value([nothing], nothing, nothing)
            return
        for label, name in zip(self.names.values(), axis_names(reading)):
            label.setText(name)
        for field, place in zip(self.fields.values(), (reading.x, reading.y)):
            field.set_number(place.number())
            field.setToolTip(f"{place.text()}\nType a number: {self.takes}")
        forms = ["  ·  ".join(part for part in form if part) for form in self.forms(reading)]
        fewer = [_number(self.value_of(reading), digits) for digits in (5, 3, 2)]
        self.readings.set_value([*forms, *fewer], reading.lines()[0], forms[-2])

    def value_of(self, reading):
        """What the last of :meth:`forms` says."""
        return reading.value.value

    def forms(self, reading) -> list[list[str]]:
        """What stands beside the fields, the longest first; the last is the
        number alone, the one before it has its unit."""
        value = reading.value
        bare = value.bare()
        # A complex image says which part of the value it shows.
        named = bare if value.name == "value" else value.text()
        return [
            [named, *reading.more, reading.index, *reading.extra],
            [named, *reading.more, reading.index],
            [named, *reading.more],
            [named],
            [bare],
            [_number(value.value)],
        ]

    def text(self) -> str:
        """The whole line, however much of it shows."""
        return self.lbl_values.whole()

    def shown_text(self) -> str:
        return self.lbl_values.text()

    def copy_line(self) -> None:
        self.lbl_values.copy_line()


class CursorStrip(QWidget):
    """The strip under the image or graph: a line (``row``) for each cursor
    on it, then the letters that are not, and ×."""

    def __init__(self, parent: QWidget | None, row: type[CursorRow]) -> None:
        super().__init__(parent)
        self.setObjectName("cursorStrip")
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)  # never widens the window
        self.rows = {letter: row(letter) for letter in LETTERS}
        self.letters = {letter: LetterBadge(letter, row.where) for letter in LETTERS}
        for first, second in PAIRS:
            self.rows[first].readings.mate = self.rows[second].readings
            self.rows[second].readings.mate = self.rows[first].readings
        self.rest = QWidget()
        rest = QHBoxLayout(self.rest)
        rest.setContentsMargins(0, 0, 0, 0)
        rest.setSpacing(6)
        rest.addWidget(QLabel(f"Drag onto the {row.where}:"))
        for badge in self.letters.values():
            rest.addWidget(badge)
        rest.addStretch(1)
        lines = QVBoxLayout()
        lines.setContentsMargins(0, 0, 0, 0)
        lines.setSpacing(3)
        self.between = rule()  # the pairs
        for letter, line in self.rows.items():
            if letter == PAIRS[1][0]:
                lines.addWidget(self.between)
            lines.addWidget(line)
        lines.addWidget(self.rest)
        self.btn_close = QToolButton()
        self.btn_close.setText("×")
        self.btn_close.setAutoRaise(True)
        self.btn_close.setToolTip(f"Hide the cursors ({native_shortcut_text('Ctrl+I')})")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 2, 2, 2)
        layout.setSpacing(6)
        layout.addLayout(lines, stretch=1)
        layout.addWidget(self.btn_close, alignment=Qt.AlignmentFlag.AlignBottom)

    def set_placed(self, placed: str) -> None:
        for letter, row in self.rows.items():
            row.setVisible(letter in placed)
            self.letters[letter].setVisible(letter not in placed)
        self.between.setVisible(all(set(pair) & set(placed) for pair in PAIRS))
        self.rest.setVisible(len(placed) < len(LETTERS))

    def set_pairs(self, readings: dict, difference: Callable) -> None:
        """What ``difference`` gives for the first and the second line of
        each pair. (And the same width for the fields of all cursors.)"""
        for axis in "xy":
            fields = [row.fields[axis] for row in self.rows.values()]
            most = max(field.characters for field in fields)
            for field in fields:
                field.set_characters(most)
        for pair in PAIRS:
            first, second = (readings[letter] for letter in pair)
            lines = ([], []) if first is None or second is None else difference(first, second)
            whole = "  ·  ".join(quantity.text() for line in lines for quantity in line)
            rows = [self.rows[letter].readings for letter in pair]
            for row, line in zip(rows, lines):
                row.set_pair([_pair_text(line, digits) for digits in (_PAIR_DIGITS, 3)], whole)
            for row in rows:
                row.part()


def axis_names(reading: PixelReading | PointReading) -> tuple[str, str]:
    """What the strip calls the axes."""
    return short_names(reading.x.name, reading.y.name)


class NoStep(NamedTuple):
    """In place of Δx or Δy between two that cannot be compared."""

    short: str
    why: str

    def text(self) -> str:
        return self.why


def _pair_text(line: list[Quantity | NoStep], digits: int) -> str:
    """Δx 4.7 µm   Δy 2.9 µm, or Distance 5.523 µm   110.5 pixels."""
    texts = []
    for index, quantity in enumerate(line):
        if isinstance(quantity, NoStep):
            texts.append(quantity.short)
            continue
        number = replace(quantity, digits=digits).bare()
        again = index and quantity.name == line[index - 1].name
        texts.append(number if again else f"{quantity.name} {number}")
    return "   ".join(texts)


def steps_between(first, second) -> list[Quantity]:
    """Δx and Δy from one cursor to the other."""
    return [
        Quantity(f"Δ{name}", float(there.value) - float(here.value), here.unit)
        for name, here, there in zip(axis_names(first), (first.x, first.y), (second.x, second.y))
    ]


def difference(first: PixelReading, second: PixelReading) -> tuple[list[Quantity], list[Quantity]]:
    """From one cursor to the other: Δx and Δy; then their distance along
    the axes, when both have one unit, and the distance in pixels."""
    steps = steps_between(first, second)
    x_unit, y_unit = first.x.unit, first.y.unit
    pixels = math.hypot(second.column - first.column, second.row - first.row)
    distances = [Quantity("Distance", pixels, "pixels")]
    if same_unit(x_unit, y_unit):
        distance = math.hypot(*(step.value for step in steps))
        counts_pixels = same_unit(x_unit, "px")  # so does an axis without a unit
        if not (counts_pixels and math.isclose(distance, pixels, rel_tol=1e-9)):
            # A scale without a unit: its numbers are not pixels of the image.
            distances.insert(0, Quantity("Distance", distance, "" if counts_pixels else x_unit))
    return steps, distances


# ---------------------------------------------------------------- the cursors
class StripCursor(InfoCursor):
    """One of the cursors A to D of a window (see StripCursors)."""

    def __init__(self, cursors: StripCursors, letter: str, **source) -> None:
        self.cursors = cursors
        self.letter = letter
        self.reading: PixelReading | PointReading | None = None
        self._crosshair = False
        self._off = False
        self._together: tuple[StripCursor, ...] = ()  # both of the pair, while ⇧ drags them
        self._start = None  # where this one was when that began
        super().__init__(cursors.plot, bar_parent=cursors.strip, **source)

    def _make_parts(self, _bar_parent, _color) -> None:
        self.bar = self.cursors.strip.rows[self.letter]
        for axis, field in self.bar.fields.items():
            field.typed.connect(lambda text, axis=axis: self.type_place(axis, text))
        self.bar.badge.customContextMenuRequested.connect(
            lambda place: self._ask_menu(self.bar.badge.mapToGlobal(place))
        )
        self.target = CursorMark(self.letter)
        self.target.taken.connect(self.take)
        self.target.dragged.connect(self.drag_to)
        self.target.dropped.connect(self.drop)
        self.vline, self.hline = HairLine(90), HairLine(0)
        for item in (self.target, self.vline, self.hline):
            item.menu_asked.connect(self._ask_menu)

    def _ask_menu(self, on_screen: QPoint) -> None:
        self.cursors.open_menu(pair_of(self.letter), on_screen)

    def set_look(self, color: str, look: dict) -> None:
        self.target.set_look(color, **look)
        for line in (self.vline, self.hline):
            line.setPen(pg.mkPen(color, width=_MEASURES[look["size"]][2]))
        self.bar.badge.setStyleSheet(_badge_style(color))
        self._crosshair = look["shape"] == "crosshair"
        self._show_lines()

    def _show_lines(self) -> None:
        shown = self._crosshair and self.target.isVisible()
        self.vline.setVisible(shown)
        self.hline.setVisible(shown)

    def _show_parts(self, shown: bool) -> None:
        self.target.setVisible(shown)
        self._show_lines()
        self._set_off(False)
        self._together = ()
        self.reading = None  # until it is read
        self.cursors.arrange()

    def toggle(self) -> None:
        """⌘I: the strip with cursor A, or all of it away."""
        self.cursors.toggle()

    def _show_reading(self, reading: PixelReading | PointReading | None) -> None:
        self.reading = reading
        self._show_lines()
        self.bar.set_reading(reading, self._nothing())
        self.cursors.read_pairs()

    def put_in_middle(self) -> None:
        self._placed = False  # not where it was the last time
        self.show()

    # ------------------------------------------------------------- moves
    def take(self, both: bool) -> None:
        """A drag begins; ``both``: of the pair's two cursors, when both are
        there."""
        pair = tuple(self.cursors.cursors[letter] for letter in pair_of(self.letter))
        for cursor in pair:
            cursor._start = cursor._place_now() if both and cursor.is_shown() else None
        self._together = pair if all(cursor._start is not None for cursor in pair) else ()

    def drag_to(self, place: QPointF) -> None:
        """To a place of the view. Off the image or graph the cursor turns
        pale, and goes when it is dropped there. (Two together stop at the
        edge: none is removed by accident.)"""
        if self._together:
            self.cursors.set_active(self)
            self._move_together(place)
            for cursor in self._together:
                cursor.refresh()
            return
        self._set_off(not self.cursors.is_on(place, _OFF))
        self.target.setPos(place)

    def _place_now(self):
        """What _move_together counts from; None: no place."""
        raise NotImplementedError

    def _move_together(self, place: QPointF) -> None:
        """Both of the pair as far from where they were at the start of the
        drag as ``place`` is for this one, or as both can go."""
        raise NotImplementedError

    def drop(self) -> None:
        self._together = ()
        if self._off:
            self.cursors.remove(self.letter)

    def _set_off(self, off: bool) -> None:
        self._off = off
        for item in (self.target, self.vline, self.hline):
            item.setOpacity(0.3 if off else 1.0)

    def _dragged(self, *args) -> None:
        if not self._syncing:
            self.cursors.set_active(self)
        super()._dragged(*args)

    def type_place(self, axis: str, text: str) -> None:
        """x or y typed into the strip."""
        value = parse_finite(text)
        name = self.bar.names[axis].text()
        if value is None or self.reading is None:
            self.bar.fields[axis].put_back()
            self.cursors.say(f"Cursor {self.letter} stays: {name} needs a number.")
            return
        self.cursors.set_active(self)
        self._go_to(axis, value, name)

    def _go_to(self, axis: str, value: float, name: str) -> None:
        raise NotImplementedError


class ImageCursor(StripCursor):
    """One of the cursors A to D of an image window."""

    def _place_now(self) -> tuple[int, int]:
        return self.column, self.row

    def _move_together(self, place: QPointF) -> None:
        readout = self._readout()
        if readout is None:
            return
        rows, columns = np.asarray(readout.image).shape
        moves = []
        for index, (to, count) in enumerate(zip(pixel_under(readout, place.x(), place.y()), (columns, rows))):
            starts = [cursor._start[index] for cursor in self._together]
            moves.append(max(-min(starts), min(count - 1 - max(starts), to - self._start[index])))
        for cursor in self._together:
            cursor.column, cursor.row = (start + move for start, move in zip(cursor._start, moves))

    def _go_to(self, axis: str, value: float, name: str) -> None:
        """To the nearest pixel, or the edge."""
        readout = self._readout()
        if readout is None:
            return
        across = axis == "x"
        coords = readout.x if across else readout.y
        index = nearest_pixel(coords, value)
        if across:
            self.column = index
        else:
            self.row = index
        self.refresh()
        edges = _coord_edges(coords)
        if not np.nanmin(edges) <= value <= np.nanmax(edges):
            unit = readout.x_units if across else readout.y_units
            typed, now = (Quantity(name, number, unit).text() for number in (value, coords[index]))
            self.cursors.say(
                f"{typed} is outside the image: cursor {self.letter} is at its edge, {now}."
            )


class StripCursors(QObject):
    """Cursors A to D of one window, their strip and their look. The arrow
    keys in ``keys_widget`` move the cursor used last."""

    row: type[CursorRow]
    look_key: str
    colors: dict[str, str]
    keys: dict = {}  # which of them (see move_shortcuts)

    def __init__(self, plot: pg.PlotItem, *, keys_widget: QWidget, bar_parent: QWidget | None = None) -> None:
        super().__init__(bar_parent)
        self.plot = plot
        self.view_box = plot.getViewBox()
        self._placing = False  # a letter is being dragged from the strip
        self.look = stored_look(self.look_key, self.colors)
        self.strip = CursorStrip(bar_parent, self.row)
        self.strip.hide()
        self.strip.btn_close.clicked.connect(self.close)
        self.cursors = {letter: self._make_cursor(letter) for letter in LETTERS}
        self._used = [self.cursors["A"]]  # those on the image, the one used last at the end
        for letter, badge in self.strip.letters.items():
            badge.clicked.connect(self.cursors[letter].put_in_middle)
            badge.dragged.connect(lambda place, letter=letter: self._drag_letter(letter, place))
            badge.dropped.connect(self._drop_letter)
        self.shortcuts = move_shortcuts(keys_widget, self._step, **self.keys)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(0)
        self._timer.timeout.connect(self.refresh)
        self._show_look()

    def _make_cursor(self, letter: str) -> StripCursor:
        raise NotImplementedError

    def _step(self, right: int, down: int) -> None:
        self._used[-1].step(right, down)

    # ------------------------------------------------------------- state
    def placed(self) -> str:
        """The letters on the image or graph."""
        return "".join(letter for letter, cursor in self.cursors.items() if cursor.is_shown())

    def toggle(self) -> None:
        if self.strip.isHidden():
            self.cursors["A"].show()
        else:
            self.close()

    def close(self) -> None:
        """All cursors and the strip away."""
        self._placing = False
        self._leave_strip()
        for cursor in self.cursors.values():
            cursor.hide()
        self.arrange()

    def remove(self, letters: str) -> None:
        """Cursors back into the strip, which stays."""
        self._leave_strip()
        for letter in letters:
            self.cursors[letter].hide()
        self.arrange(keep_strip=True)

    def _leave_strip(self) -> None:
        """The keys back to the image or graph before the field that has
        them goes: Qt gave them to the next box, the layer's."""
        focus = QApplication.focusWidget()
        if focus is not None and self.strip.isAncestorOf(focus):
            self.plot.getViewWidget().setFocus()

    def arrange(self, *, keep_strip: bool = False) -> None:
        """Lines and letters of the strip for the cursors that are there;
        the strip goes with the last one."""
        shown = [cursor for cursor in self.cursors.values() if cursor.is_shown()]
        self._used = [cursor for cursor in self._used if cursor in shown] + [
            cursor for cursor in shown if cursor not in self._used
        ]
        self._raise_last()
        self._set_keys()
        if self._placing:  # the strip's lines move the image: once the letter is dropped
            return
        self.strip.set_placed(self.placed())
        self.strip.setVisible(bool(shown) or keep_strip)
        self.read_pairs()

    def _set_keys(self) -> None:
        for shortcut in self.shortcuts:
            shortcut.setEnabled(bool(self._used))

    def set_active(self, cursor: StripCursor) -> None:
        """``cursor`` was used last: the keys move it, and it lies on top."""
        if cursor.is_shown() and cursor is not self._used[-1]:
            self._used = [one for one in self._used if one is not cursor] + [cursor]
            self._raise_last()
            self._set_keys()

    def _raise_last(self) -> None:
        for height, cursor in enumerate(self._used):
            cursor.target.setZValue(70 + 0.1 * height)

    # ----------------------------------------------------------- reading
    def schedule_refresh(self, *_args) -> None:
        """Read the values again soon (the image or a curve changed)."""
        if self._used:
            self._timer.start()

    def refresh(self) -> None:
        for cursor in self.cursors.values():
            cursor.refresh()

    def say(self, message: str) -> None:
        """At the lower edge of the image or graph: the strip stays readable."""
        say_in_window(self.plot.getViewWidget(), message)

    def read_pairs(self) -> None:
        self.strip.set_pairs({letter: cursor.reading for letter, cursor in self.cursors.items()}, self.difference)

    def difference(self, first, second) -> tuple[list[Quantity], list[Quantity]]:
        raise NotImplementedError

    def _seen(self) -> QRectF:
        """Where cursors can be, in the scene."""
        return self.view_box.sceneBoundingRect()

    def is_on(self, place: QPointF, beyond: float = 0.0) -> bool:
        """Whether a place of the view is on the part of the image or graph
        that is seen, or not more than ``beyond`` screen pixels from it."""
        seen = self._seen()
        return seen.isValid() and seen.adjusted(-beyond, -beyond, beyond, beyond).contains(
            self.view_box.mapViewToScene(place)
        )

    # ----------------------------------------------- letters of the strip
    def _drag_letter(self, letter: str, on_screen: QPoint) -> None:
        cursor = self.cursors[letter]
        view = self.plot.getViewWidget()
        place = self.view_box.mapSceneToView(view.mapToScene(view.mapFromGlobal(on_screen)))
        self._placing = True
        if self.is_on(place):
            cursor.show()
            cursor.target.setPos(place)
        else:
            cursor.hide()

    def _drop_letter(self) -> None:
        self._placing = False
        self.arrange(keep_strip=True)

    # ---------------------------------------------------------- the look
    def _show_look(self) -> None:
        for letter, cursor in self.cursors.items():
            cursor.set_look(self.look[letter], self.look[pair_of(letter)])

    def _choose(self, of: str, choice) -> None:
        """A choice of the menu, for this window and for new ones: what
        changes in the look ``of`` a pair, or the color of a letter."""
        stored = stored_look(self.look_key, self.colors)
        for look in (self.look, stored):
            look[of] = {**look[of], **choice} if of in PAIRS else choice
        app_settings().setValue(self.look_key, json.dumps(stored))
        self._show_look()

    def _choose_other_color(self, letter: str) -> None:
        color = QColorDialog.getColor(QColor(self.look[letter]), self.strip, f"Color of {letter}")
        if color.isValid():
            self._choose(letter, color.name())

    def menu(self, pair: str) -> QMenu:
        """The menu of a pair's cursors."""
        menu = QMenu(self.strip)
        look = self.look[pair]

        def add(menu: QMenu, text: str, checked: bool, run: Callable[[], None]):
            action = menu.addAction(text)
            action.setCheckable(True)
            action.setChecked(checked)
            action.triggered.connect(lambda *_checked: run())
            return action

        def add_choices(menu: QMenu, key: str, texts: dict) -> None:
            group = QActionGroup(menu)
            for value, text in texts.items():
                group.addAction(
                    add(menu, text, look[key] == value, lambda value=value: self._choose(pair, {key: value}))
                )

        add_choices(menu, "shape", SHAPES)
        menu.addSeparator()
        self._add_own(menu, pair, add)
        add_choices(menu.addMenu("Size"), "size", SIZES)
        add(menu, "Show letters", look["letters"], lambda: self._choose(pair, {"letters": not look["letters"]}))
        for letter in pair:
            colors = menu.addMenu(f"Color of {letter}")
            group = QActionGroup(colors)
            now = self.look[letter].lower()
            for name, color in self.colors.items():
                action = add(
                    colors, name, now == color, lambda color=color, letter=letter: self._choose(letter, color)
                )
                action.setIcon(_swatch_icon(color))
                action.setIconVisibleInMenu(True)
                group.addAction(action)
            group.addAction(
                add(
                    colors, "Other…", now not in self.colors.values(),
                    lambda letter=letter: self._choose_other_color(letter),
                )
            )
        menu.addSeparator()
        menu.addAction(f"Remove {pair[0]} and {pair[1]}", lambda: self.remove(pair))
        return menu

    def _add_own(self, menu: QMenu, pair: str, add: Callable) -> None:
        """More entries."""

    def open_menu(self, pair: str, on_screen: QPoint) -> None:
        menu = self.menu(pair)
        menu.exec(on_screen)
        menu.deleteLater()


class ImageCursors(StripCursors):
    """Those of an image window. ``image_source`` returns the ImageReadout of
    the image shown, or None."""

    row = CursorRow
    look_key = LOOK_KEY
    colors = COLORS
    keys = IMAGE_KEYS
    difference = staticmethod(difference)

    def __init__(self, plot: pg.PlotItem, image_source: Callable[[], ImageReadout | None], **widgets) -> None:
        self._image_source = image_source
        self._held: ImageReadout | None = None  # while all cursors read one image
        super().__init__(plot, **widgets)

    def _make_cursor(self, letter: str) -> ImageCursor:
        return ImageCursor(self, letter, image_source=self.readout)

    def readout(self) -> ImageReadout | None:
        return self._image_source() if self._held is None else self._held

    def refresh(self) -> None:
        self._held = self._image_source()
        try:
            super().refresh()
        finally:
            self._held = None

    def _seen(self) -> QRectF:
        readout = self.readout()
        if readout is None:
            return QRectF()
        rect = readout.rect
        if rect is None:
            x, y = _coord_edges(readout.x), _coord_edges(readout.y)
            rect = QRectF(QPointF(x[0], y[0]), QPointF(x[-1], y[-1]))
        seen = self.view_box.mapViewToScene(QPolygonF(rect.normalized())).boundingRect()
        return seen.intersected(super()._seen())
