"""The window of a figure (Graph > New Figure): a page with panels (a), (b) …
that follow the windows they were made from.

One line of settings for the page, one for the panel clicked, the page, and one
line that says whether it fits the journal. While the window is open a panel
takes every change of its window (colors, zoom, drawings), a moment after it
was made; an undo step brings the look before back, and the panel then stops
following until Show Window. What is seen is what the files hold: both paint
the same page (:mod:`pyathina.figure_files`).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Collection, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic

from PyQt6 import sip
from PyQt6.QtCore import QEvent, QObject, QPoint, QPointF, QRectF, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QImage, QKeySequence, QPainter, QPen, QShortcut
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from pyathina import journals
from pyathina.axis_dialog import AxisDialog
from pyathina.cursors import wait_cursor
from pyathina.experiment import ExperimentFigure
from pyathina.export_dialogs import EXPORT_FOLDER_KEY, ExportFigureDialog, export_folder, file_name, in_folder
from pyathina.figure_export import pixels_on_bitmap, resampled
from pyathina.figure_files import LaidPage, LaidPanel, bitmap, lay_out, page_picture, trial_boxes, write_page
from pyathina.figure_page import (
    Page,
    Panel,
    Row,
    Where,
    appended,
    change_width,
    fits,
    page_from,
    rearranged,
    rows_with,
    rows_without,
    same_rows,
    start_rows,
)
from pyathina.figure_panels import FONTS, ImagePanel, font_family, length_text, range_texts
from pyathina.formatting import in_units, plain_number
from pyathina.graph_axis import FOR_ALL, KEYS, low_to_high, typed_range
from pyathina.info_cursor import label_parts
from pyathina.journals import Journal, Width
from pyathina.plain_text import plain_label
from pyathina.qt_signals import signals_blocked
from pyathina.saved_graphs import clean_name, name_key
from pyathina.settings import app_settings
from pyathina.theme import set_label_role
from pyathina.ui_features import ElidedLabel, RefreshingComboBox, run_dialog, say_in_window, show_tick_boxes, tick_by_row

LOGGER = logging.getLogger(__name__)
LOOK_EVERY_MS = 200  # at the windows the panels follow
SETTLE_S = 1.0  # a window just opened comes to rest: no change of the user's
UNDO_DEPTH = 100
SHARPEN_MS = 120  # after a drag, until large images are painted anew
LARGE_IMAGE = 300_000  # pixels: more take a while to be averaged
MARGIN = 3.0  # mm of white around the page, in the window only
ACCENT = QColor("#2f7de1")
OTHER = "Other…"
HINT = "Click a panel for its options. Drag it to another place. Double-click a word or an axis to change it."
EMPTY = "Choose Panels, and tick open windows or saved graphs."
# Of an image window's look what says nothing about the picture.
_NOT_SEEN = frozenset({
    "plot", "view_range", "key_place", "hist_visible", "lock_contrast", "tight_display", "contrast_mode", "axes",
    "axis_units", "moves", "layers", "chunks", "scales", "shape", "extent", "contrast_mode_before", "gradient_before",
})
_RANGES = frozenset({"area", "levels"})  # of a look: pairs of ends, compared by what lies between them


@dataclass
class OpenWindow:
    """An open window for the Panels list. ``kind``: "image" or "graph"; ""
    when it cannot be a panel."""

    name: str
    window: QWidget
    kind: str
    frame: tuple
    saved: str = ""  # the saved profile with the numbers a live graph shows now


@dataclass
class FigureContext:
    """What the window needs of athina (:mod:`pyathina.app_figures`)."""

    windows: Callable[[], list[OpenWindow]]
    graphs: Callable[[], list[tuple[str, bool]]]  # saved graphs, and whether their dataset is there
    panel_of: Callable[[QWidget], Panel | None]
    panel_of_graph: Callable[[str], Panel | None]
    other_image: Callable[[Panel, str], None]  # by its id, in the place of a panel's
    look_of: Callable[[QWidget], dict | None]  # None: it is closed
    whole_look: Callable[[QWidget], dict | None]
    window_key: Callable[[QWidget], str]
    window_named: Callable[[str], QWidget | None]
    content_of: Callable[[Panel], object]
    stamp_of: Callable[[Panel], tuple]
    datasets_for: Callable[[str], list[tuple[str, str]]]
    name_of: Callable[[str], str | None]
    modified: Callable[[Panel], str]
    about: Callable[[Panel, object], str]  # of a panel and its content
    show_window: Callable[[Panel], QWidget | None]
    bring_to_front: Callable[[QWidget], None]
    keep: Callable[[str, dict], None]
    rename: Callable[[str], str | None]
    source_files: Callable[[], Collection[Path]]


def _alike(one, other) -> bool:
    """The same but for rounding."""
    if isinstance(one, bool) or isinstance(other, bool):
        return one is other
    if isinstance(one, (int, float)) and isinstance(other, (int, float)):
        return math.isclose(one, other, rel_tol=1e-6, abs_tol=1e-12)
    if isinstance(one, dict) and isinstance(other, dict):
        keys = (one.keys() | other.keys()) - _NOT_SEEN
        return all(
            key in one and key in other and (_same_ranges if key in _RANGES else _alike)(one[key], other[key]) for key in keys
        )
    if isinstance(one, (list, tuple)) and isinstance(other, (list, tuple)):
        return len(one) == len(other) and all(_alike(a, b) for a, b in zip(one, other))
    return one == other


def _same_ranges(one, other) -> bool:
    """The same ends, two by two, but for a millionth of what lies between
    them: 1e-13 A and 1e9 s are ranges too."""
    ends, others = _flat(one), _flat(other)
    if len(ends) != len(others) or len(ends) % 2 or not all(type(end) in (int, float) for end in ends + others):
        return _alike(one, other)
    return all(
        math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-6 * abs(ends[n | 1] - ends[n & ~1]))
        for n, (a, b) in enumerate(zip(ends, others))
    )


def same_look(one: dict, other: dict) -> bool:
    """Whether two looks give the same picture, whatever the size of the
    window. (A view put back, or read from a file, differs in its last digits:
    the experiment would count as changed at once.)"""
    ranges = "area" if "area" in one or "area" in other else "view_range"
    if ranges not in one or ranges not in other:
        return False
    return _same_ranges(one[ranges], other[ranges]) and _alike(one, other)


def _same_but_for_the_view(one: dict, other: dict, ranges: tuple[str, ...] = ("area",)) -> bool:
    """What the user changes, not what a window that opens does by itself."""
    return _alike(*({key: value for key, value in look.items() if key not in ranges} for look in (one, other)))


def _flat(value) -> list:
    return [one for part in value for one in _flat(part)] if isinstance(value, (list, tuple)) else [value]


def _same_size(one: dict, other: dict) -> bool:
    """Whether lines and wheels have the same share of the image in both."""
    a, b = one.get("plot"), other.get("plot")
    if not (isinstance(a, list) and isinstance(b, list) and len(a) == len(b)):
        return a == b
    return all(abs(x - y) <= 1.0 for x, y in zip(a, b)) and _alike(
        {"range": one.get("view_range"), "key": one.get("key_place")}, {"range": other.get("view_range"), "key": other.get("key_place")}
    )


def exported_day(utc: str) -> str:
    """The day of an export: "23 Dec"."""
    try:
        when = datetime.fromisoformat(utc).astimezone()
    except ValueError:
        return ""
    return f"{when.day} {when:%b}"


# ------------------------------------------------------------ the page in sight
class PageView(QWidget):
    """The page, as large as the window has room for; panels are clicked,
    dragged and double-clicked here."""

    def __init__(self, figure: FigureWindow) -> None:
        super().__init__(figure)
        self.figure = figure
        self.setMinimumSize(320, 240)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setAccessibleName("Figure page")
        self.line: QRectF | None = None  # where a dragged panel goes, mm
        self.editor: QLineEdit | None = None
        self._pressed: tuple | None = None  # (what, panel or row, where in mm, more)
        self._dragging = False
        self._picture: tuple | None = None  # (the page, dots per mm, QImage, whether it is final)
        # Of each image its pixels as they were last averaged for the screen:
        # (part, columns, rows, QImage) by its key.
        self._averaged: dict[int, tuple] = {}
        self._rough = False  # an image in the picture is another size of that
        self._to_average = 0  # how many large images may be averaged anew now
        self._sharpen_timer = QTimer(self)
        self._sharpen_timer.setSingleShot(True)
        self._sharpen_timer.timeout.connect(self._sharpen)

    # ........................................................... page and screen
    def sheet(self) -> tuple[QRectF, float]:
        """The page with its white margin on the screen, and pixels per mm."""
        laid = self.figure.laid
        wide, high = laid.width + 2 * MARGIN, max(laid.height, 25.0) + 2 * MARGIN
        scale = max(0.1, min((self.width() - 20) / wide, (self.height() - 20) / high))
        size = QSize(round(wide * scale), round(high * scale))
        return QRectF((self.width() - size.width()) // 2, (self.height() - size.height()) // 2, size.width(), size.height()), scale

    def to_mm(self, point) -> QPointF:
        sheet, scale = self.sheet()
        return QPointF((point.x() - sheet.x()) / scale - MARGIN, (point.y() - sheet.y()) / scale - MARGIN)

    def on_screen(self, x: float, y: float, wide: float, high: float) -> QRectF:
        sheet, scale = self.sheet()
        return QRectF(sheet.x() + (x + MARGIN) * scale, sheet.y() + (y + MARGIN) * scale, wide * scale, high * scale)

    def picture(self, *, at_once: bool = False) -> QImage:
        """The page for the screen. ``at_once``: large images may be stretched
        from another size for now (every step of a drag took a second)."""
        laid, (_sheet, scale) = self.figure.laid, self.sheet()
        dots, known = scale * self.devicePixelRatioF(), self._picture
        if known is None or known[0] is not laid or known[1] != dots or not (known[3] or at_once and not self._to_average):
            self._rough, used = False, set()

            def resample(image: QImage, seen: QRectF, columns: int, rows: int) -> QImage:
                used.add(image.cacheKey())
                return self._resampled(image, seen, columns, rows, at_once)

            image = page_picture(
                laid, dots, margin=MARGIN, preview=True,
                pixels=lambda painter, *what: pixels_on_bitmap(painter, *what, resample=resample),
            )
            image.setDevicePixelRatio(self.devicePixelRatioF())
            self._averaged = {key: one for key, one in self._averaged.items() if key in used}
            self._picture = (laid, dots, image, not self._rough)
        return self._picture[2]

    def _resampled(self, image: QImage, seen: QRectF, columns: int, rows: int, at_once: bool) -> QImage:
        if image.width() * image.height() < LARGE_IMAGE:
            return resampled(image, seen, columns, rows)
        known, part = self._averaged.get(image.cacheKey()), tuple(round(value, 6) for value in seen.getRect())
        if known is not None and known[:3] == (part, columns, rows):
            return known[3]
        if at_once and known is not None and known[0] == part:
            if self._to_average <= 0:
                self._rough = True
                return known[3].scaled(
                    columns, rows, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation
                )
            self._to_average -= 1
        picture = resampled(image, seen, columns, rows)
        self._averaged[image.cacheKey()] = (part, columns, rows, picture)
        return picture

    def _sharpen(self) -> None:
        """One more large image in its new size: one at a time, that nobody
        waits for all of them."""
        if not self._dragging:
            self._to_average = 1
            self.update()

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().resizeEvent(event)
        if self._sharpen_timer.isActive():
            self._sharpen_timer.start(SHARPEN_MS)  # once it has come to rest

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt API)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        back = self.palette().color(self.backgroundRole())
        painter.fillRect(self.rect(), back.darker(108) if back.lightnessF() > 0.5 else back.darker(130))
        sheet, _scale = self.sheet()
        painter.fillRect(sheet, QColor("white"))
        laid = self.figure.laid
        if laid.panels:
            sharpening = self._to_average > 0
            painter.drawImage(sheet.topLeft(), self.picture(at_once=True))
            if not self._picture[3] and not self._dragging and (sharpening or not self._sharpen_timer.isActive()):
                self._sharpen_timer.start(0 if sharpening else SHARPEN_MS)
            self._to_average = 0
        else:
            painter.setPen(QColor("#666666"))
            painter.drawText(sheet.adjusted(16, 16, -16, -16), int(Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap), EMPTY)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(0, 0, 0, 60), 1.0))
        painter.drawRect(sheet)
        chosen = laid.of(self.figure.chosen) if self.figure.chosen else None
        if chosen is not None:
            painter.setPen(QPen(ACCENT, 2.0))
            painter.drawRoundedRect(self.on_screen(*self.area(chosen).getRect()).adjusted(-3, -3, 3, 3), 3, 3)
        if self.line is not None:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(ACCENT)
            painter.drawRoundedRect(self.on_screen(*self.line.getRect()), 2, 2)
        painter.end()

    # ................................................................ what is where
    @staticmethod
    def area(one: LaidPanel) -> QRectF:
        return QRectF(*one.box.area)

    def panel_at(self, mm: QPointF) -> LaidPanel | None:
        return next((one for one in self.figure.laid.panels if self.area(one).adjusted(-1, -1, 1, 1).contains(mm)), None)

    def _inside(self, one: LaidPanel, rect: QRectF) -> QRectF:
        """A place that a drawn panel names, on the page in mm."""
        unit, (x, y) = self.figure.laid.unit, one.box.place[:2]
        return QRectF(x + rect.x() * unit, y + rect.y() * unit, rect.width() * unit, rect.height() * unit)

    def _thing_at(self, one: LaidPanel, mm: QPointF) -> tuple[str, str] | None:
        """("word", its key), ("bar", "") or ("numbers", an axis' key) under the
        mouse, with a little room around small things."""
        if one.drawn is None:
            return None
        for kind, places in (
            ("word", one.drawn.words.items()), ("bar", (("", bar) for bar in one.drawn.bars)), ("numbers", one.drawn.numbers.items())
        ):
            for key, rect in places:
                if self._inside(one, rect).adjusted(-0.6, -0.6, 0.6, 0.6).contains(mm):
                    return kind, key
        return None

    def row_edge_at(self, mm: QPointF) -> int | None:
        """The row with a graph whose lower edge is under the mouse."""
        page, laid = self.figure.page, self.figure.laid
        for number, row in enumerate(page.rows):
            if any(panel.kind == "graph" for panel in row.panels()) and -1.0 <= mm.x() <= page.width + 1.0:
                if abs(mm.y() - laid.row_edges(number)[1]) <= 1.2:
                    return number
        return None

    def place_at(self, mm: QPointF, panel: Panel) -> tuple[Where, QRectF] | None:
        """Where a panel let go here would stand, and the line that shows it;
        None where it has no room."""
        found = self._place_at(mm)
        rows = rows_with(self.figure.page.rows, panel, found[0])
        return found if self.figure.has_room(rows) else None

    def _place_at(self, mm: QPointF) -> tuple[Where, QRectF]:
        page, laid, thick = self.figure.page, self.figure.laid, 1.2
        last = len(page.rows) - 1
        for r, row in enumerate(page.rows):
            top, bottom = laid.row_edges(r)
            if mm.y() > bottom and r < last:
                continue
            if mm.y() < top + 2.0:
                return ("row", r), QRectF(0.0, top - 2.0, page.width, thick)
            if mm.y() > bottom - 2.0:
                return ("row", r + 1), QRectF(0.0, bottom + 0.6, page.width, thick)
            for c, cell in enumerate(row.cells):
                areas = [self.area(laid.of(panel.key)) for panel in cell]
                left, right = min(area.left() for area in areas), max(area.right() for area in areas)
                if mm.x() > right and c < len(row.cells) - 1:
                    continue
                k, area = next(((k, area) for k, area in enumerate(areas) if mm.y() <= area.bottom()), (len(areas) - 1, areas[-1]))
                across, down = (mm.x() - left) / max(1e-9, right - left), (mm.y() - area.top()) / max(1e-9, area.height())
                if min(down, 1.0 - down) < 0.25 and 0.2 < across < 0.8:
                    under = down > 0.5
                    edge = area.bottom() if under else area.top() - thick
                    return ("under", r, c, k + under), QRectF(left, edge, right - left, thick)
                after = across > 0.5
                return ("beside", r, c + after), QRectF(right + 0.6 if after else left - thick - 0.6, top, thick, bottom - top)
        return ("row", 0), QRectF(0.0, 0.0, page.width, thick)

    # ................................................................... the mouse
    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if event.button() != Qt.MouseButton.LeftButton:
            return
        self.end_editing()
        self.setFocus()
        mm = self.to_mm(event.position())
        self._dragging = False
        one = self.panel_at(mm)
        legend = one.drawn.legend if one is not None and one.drawn is not None else None
        row = self.row_edge_at(mm)
        if legend is not None and self._inside(one, legend).contains(mm):
            self._pressed = ("legend", one.panel, event.position(), QPointF(legend.topLeft()))
        elif row is not None:
            graph = next(cell for cell in self.figure.page.rows[row].cells if any(panel.kind == "graph" for panel in cell))
            boxes = [self.figure.laid.of(panel.key).box.place for panel in graph]
            self._pressed = ("row", row, event.position(), boxes[-1][1] + boxes[-1][3] - boxes[0][1])
        else:
            self._pressed = ("panel", one.panel, event.position(), None) if one is not None else None
        self.figure.choose(one.panel.key if one is not None else "")

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 (Qt API)
        mm = self.to_mm(event.position())
        if self._pressed is None or not event.buttons() & Qt.MouseButton.LeftButton:
            self.setCursor(Qt.CursorShape.SplitVCursor if self.row_edge_at(mm) is not None else Qt.CursorShape.ArrowCursor)
            return
        what, whose, start, before = self._pressed
        if not self._dragging:
            if (event.position() - start).manhattanLength() < QApplication.startDragDistance():
                return
            self._dragging = True
            self.figure.begin_step()
        moved = (event.position() - start) / self.sheet()[1]  # mm
        if what == "row":
            self.figure.set_row_height(whose, before + moved.y())
        elif what == "legend":
            self.figure.set_legend_place(whose, before + moved / self.figure.laid.unit)
        else:
            found = self.place_at(mm, whose)
            self.line = found[1] if found else None
            self.setCursor(Qt.CursorShape.ClosedHandCursor if found else Qt.CursorShape.ForbiddenCursor)
            self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 (Qt API)
        pressed, dragged = self._pressed, self._dragging
        self._let_go()
        if pressed is None or not dragged:
            return
        if pressed[0] == "panel":
            found = self.place_at(self.to_mm(event.position()), pressed[1])
            if found is not None:
                self.figure.move_panel(pressed[1].key, found[0])
        self.figure.end_step()
        self.update()

    def _let_go(self) -> None:
        self._pressed, self._dragging, self.line = None, False, None
        self.unsetCursor()
        self.update()

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802 (Qt API)
        mm = self.to_mm(event.position())
        one = self.panel_at(mm)
        self._pressed = None
        if one is None:
            return
        thing = self._thing_at(one, mm)
        if thing is None:
            self.figure.show_window()
        elif thing[0] == "bar":
            self.edit_bar(one)
        elif thing[0] == "numbers" and thing[1] != "bar":
            self.figure.open_axis_dialog(one.panel.key, thing[1])
        else:
            self.edit_word(one, thing[1])

    # ................................................................... the words
    def edit_word(self, one: LaidPanel, key: str) -> None:
        """Type over a word where it stands. The data's own word again, or
        nothing changed: no word of the user's."""
        said = one.drawn.said.get(key, "")
        place = self._inside(one, one.drawn.words.get(key) or one.drawn.numbers[key])

        def done(text: str) -> None:
            self.figure.set_word(one.panel.key, key, None if text == said else text)

        self._edit(one.panel.words.get(key, said), place, 200, done, said or "name")

    def edit_bar(self, one: LaidPanel) -> None:
        content = self.figure.contents.get(one.panel.key)
        unit = content.length_unit
        bar = one.drawn.bars[0]
        now = length_text(one.drawn.bar_length, unit)
        shown = now.rpartition(" ")[2] if " " in now else ""

        def done(text: str) -> None:
            if text.strip() == now:
                return
            length = typed_length(text, unit, shown)  # a number alone is in the unit one sees
            if length is None:
                if text.strip():
                    say_in_window(self.figure, f"“{text.strip()}” is no length in {unit}.")
            else:
                self.figure.set_bar_length(one.panel.key, length)

        self._edit(now, self._inside(one, bar), 110, done, f"length in {shown or unit}")

    def _edit(self, text: str, place: QRectF, width: int, done: Callable[[str], None], hint: str) -> None:
        self.end_editing()
        editor = QLineEdit(text, self)
        editor.setPlaceholderText(hint)
        editor.setFixedSize(width, editor.sizeHint().height())
        middle = self.on_screen(*place.getRect()).center()
        editor.move(
            int(min(max(middle.x() - width / 2, 2), max(2, self.width() - width - 2))),
            int(min(max(middle.y() - editor.height() / 2, 2), max(2, self.height() - editor.height() - 2))),
        )
        editor.selectAll()
        editor.done = done
        editor.installEventFilter(self)
        editor.editingFinished.connect(self.end_editing)
        self.editor = editor
        editor.show()
        editor.setFocus()

    def end_editing(self, *, keep: bool = True) -> None:
        """Take what was typed (unless not ``keep``: Escape)."""
        editor, self.editor = self.editor, None
        if editor is None:
            return
        editor.removeEventFilter(self)
        editor.hide()
        editor.deleteLater()
        if keep:
            editor.done(editor.text())
        self.setFocus()

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 (Qt API)
        if watched is self.editor and event.type() == QEvent.Type.KeyPress and event.key() == Qt.Key.Key_Escape:
            self.end_editing(keep=False)
            return True
        return False

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        key = event.key()
        if key == Qt.Key.Key_Escape and self._pressed is not None:  # not where it was dragged to
            self._let_go()
            self.figure.call_off_step()
        elif self._pressed is not None:
            pass  # one thing at a time
        elif key in (Qt.Key.Key_Backspace, Qt.Key.Key_Delete) and self.figure.chosen:
            self.figure.remove_panel(self.figure.chosen)
        elif key == Qt.Key.Key_Escape and self.figure.chosen:
            self.figure.choose("")
        elif key in (Qt.Key.Key_Left, Qt.Key.Key_Right) and self.figure.page.panels():
            keys = [panel.key for panel in self.figure.page.panels()]
            step = 1 if key == Qt.Key.Key_Right else -1
            now = keys.index(self.figure.chosen) + step if self.figure.chosen in keys else (0 if step > 0 else -1)
            self.figure.choose(keys[now % len(keys)])
        else:
            super().keyPressEvent(event)
            return
        event.accept()


class PanelAxes(QObject):
    """The axes of a graph or an image on the page, for the Axis dialog. What
    is typed here stays in the panel (``Panel.axes``, titles in
    ``Panel.words``) and goes before what was typed in its window. None there:
    automatic, whatever the window has. ``of``: what the axis showed that it
    was typed for."""

    changed = pyqtSignal()
    kind = None  # no new graph begins like it
    keys = KEYS
    has_scales = has_autoscale = False  # those of the window

    def __init__(self, figure: FigureWindow, key: str) -> None:
        super().__init__(figure)
        self.window, self.key = figure, key

    @property
    def _panel(self) -> Panel:
        return self.window.page.panel(self.key)

    def _content(self):
        return self.window.contents.get(self.key)

    @property
    def on_image(self) -> bool:
        return self._panel.kind == "image"

    def axis_names(self) -> list[str]:
        return sorted(self._content().axes, key=lambda name: name not in ("bottom", "top"))  # x before y

    def there(self) -> bool:
        return self._panel is not None and self._content() is not None

    def typed(self, name: str) -> dict:
        word, content = self._panel.words.get(name), self._content()
        now, usual = content.turned[name]
        typed = low_to_high(content.axes[name].own, now, self.on_image)
        typed.pop("reverse", None)
        return {**typed, **({} if word is None else {"title": word}), **({} if now == usual else {"reverse": now})}

    def usual(self, name: str) -> str:
        return self._content().real[name]

    def now(self, name: str) -> dict:
        plot, upright = self.window.laid.of(self.key).drawn, name in ("left", "right")
        length = (plot.height if upright else plot.width) if plot is not None else 1.0
        content = self._content()
        return {"title": self.usual(name), "reverse": content.turned[name][0], **content.axes[name].now(length, upright=upright)}

    def unit(self, name: str) -> str:
        return label_parts(self.usual(name))[1]

    def framed(self) -> bool:
        return self._content().frame

    def _of_window(self) -> dict:
        look = self._panel.look
        moves = getattr(self._content(), "moves", None)
        found = look.get("graph_look") or {}
        # (Of an image turned since the panel does not have what was typed.)
        return found if look.get("moves", moves) == moves else {**found, "typed": {}}

    def set(self, name: str, key: str, value) -> None:
        self.window.do(lambda: self._set(name, key, value), typing=f"{self.key} {name} {key}")

    def set_range(self, name: str, low: float | None, high: float | None, reverse: bool, *, box: str = "") -> None:
        typed = typed_range(low, high, reverse, self._content().turned[name][1], self.on_image)

        def change() -> None:
            for key, value in typed.items():
                self._set(name, key, value)

        self.window.do(change, typing=box and f"{self.key} {name} {box}")

    def set_reverse(self, name: str, reverse: bool) -> None:
        typed = self.typed(name)
        self.set_range(name, typed.get("from"), typed.get("to"), reverse)

    def axes_now(self) -> dict:
        """As that of a window."""
        panel = self._panel
        return {
            "axes": deepcopy(panel.axes),
            "words": [
                {name: words[name] for name in self.axis_names() if name in words}
                for words in (panel.words, panel.typed_for, panel.typed_after)
            ],
        }

    def put_axes(self, before: dict, *, ranges: bool) -> None:
        def change() -> None:
            panel = self._panel
            panel.axes = deepcopy(before["axes"])
            for words, kept in zip((panel.words, panel.typed_for, panel.typed_after), before["words"]):
                for name in self.axis_names():
                    words.pop(name, None)
                words.update(kept)

        self.window.do(change)

    def set_grid(self, names: Sequence[str], shown: bool) -> None:
        def change() -> None:
            for name in names:
                self._set(name, "ticks", "grid" if shown else None)

        self.window.do(change)

    def _set(self, name: str, key: str, value) -> None:
        panel, content = self._panel, self._content()
        window = self._of_window().get("typed", {}).get(name, {}).get(key)
        if key == "title":
            value = value or content.real[name]
            self.window.put_word(panel, name, None if value in ("", window or content.real[name]) else value)
            return
        own = panel.axes.setdefault(name, {})
        own[key], own["of"] = value, content.of[name]
        if value == window:
            del own[key]
        if own.keys() == {"of"}:
            del panel.axes[name]

    def _set_frame(self, shown: bool) -> None:
        self._panel.axes["frame"] = shown
        if shown == self._of_window().get("frame", False):
            del self._panel.axes["frame"]

    def set_frame(self, shown: bool) -> None:
        self.window.do(lambda: self._set_frame(shown))

    def set_all(self, key: str, value) -> None:
        def change() -> None:
            for name in self.axis_names():
                self._set(name, key, value)

        self.window.do(change, typing=f"{self.key} all {key}")

    def all_automatic(self) -> None:
        def change() -> None:
            for name in self.axis_names():
                for key in FOR_ALL:
                    self._set(name, key, None)
            self._set_frame(False)

        self.window.do(change)

    def automatic(self, name: str) -> None:
        def change() -> None:
            for key in KEYS:
                self._set(name, key, None)
            self._set_frame(False)

        self.window.do(change)


def typed_length(text: str, unit: str, shown: str = "") -> float | None:
    """A length as typed ("5", "0,5 µm", "500 nm") in ``unit``; None when it is
    none. ``shown``: the unit of a number alone, where it is another one."""
    text = text.strip()
    number = text.rstrip("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZµμÅ ")
    typed_unit = text[len(number):].strip() or shown
    try:
        value = float(plain_number(number))
    except ValueError:
        return None
    if typed_unit:
        value = in_units(value, typed_unit, unit)
    return float(value) if value is not None and math.isfinite(value) and value > 0 else None


# ------------------------------------------------------------------ Panels ▾
class PanelList(QFrame):
    """What is in the figure and what could be, with ticks. It stays open while
    one ticks; a click beside it closes it."""

    WIDTH, ROWS = 300, 14

    def __init__(self, figure: FigureWindow) -> None:
        super().__init__(figure, Qt.WindowType.Popup)
        self.figure = figure
        self.setFrameShape(QFrame.Shape.StyledPanel)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        self.list = QListWidget()
        self.list.setFrameShape(QFrame.Shape.NoFrame)
        self.list.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.setAccessibleName("Panels")
        show_tick_boxes(self.list)
        tick_by_row(self.list)
        layout.addWidget(self.list)
        self.list.itemChanged.connect(self._ticked)
        self._entries: list[tuple] = []  # of each row: ("panel", key), ("window", w), ("graph", name) or ("", None)
        self._refill = QTimer(self)
        self._refill.setSingleShot(True)
        self._refill.timeout.connect(self.refill)

    def open_below(self, button: QWidget) -> None:
        self.refill()
        row = max(self.list.sizeHintForRow(0), self.list.fontMetrics().height() + 4)
        self.setFixedSize(self.WIDTH, min(self.ROWS, max(3, self.list.count())) * row + 14)
        self.move(button.mapToGlobal(QPoint(0, button.height() + 2)))
        self.show()
        self.raise_()

    def refill_soon(self) -> None:
        """When the click that changed the page has ended: until then Qt goes
        on with the row that was clicked."""
        self._refill.start(0)

    def refill(self) -> None:
        figure = self.figure
        panels, letters = figure.page.panels(), figure.page.letters()
        windows = figure.context.windows()
        followed = {id(one.window): panel for one in windows if (panel := figure.panel_of_window(one.window, one.saved)) is not None}
        in_windows = {panel.key for panel in followed.values()}
        of_graphs = {name_key(panel.graph): panel for panel in reversed(panels) if panel.graph and figure.followed(panel.key) is None}
        saved = figure.context.graphs()
        names = {name_key(name) for name, _there in saved}
        rows: list[tuple] = []  # (text, entry, panel or None, can be chosen)

        def section(title: str, entries: list[tuple]) -> None:
            if entries:
                rows.append((title, ("", None), None, False))
                rows.extend(entries)

        section("In the figure", [
            (panel.name, ("panel", panel.key), panel, True) for panel in panels
            if panel.key not in in_windows and not (panel.graph and of_graphs.get(name_key(panel.graph)) is panel and name_key(panel.graph) in names)
        ])
        order = {panel.key: number for number, panel in enumerate(panels)}
        possible = sorted(
            (one for one in windows if one.kind),
            key=lambda one: order[followed[id(one.window)].key] if id(one.window) in followed else len(order),
        )
        section("Open windows", [(one.name, ("window", one.window), followed.get(id(one.window)), True) for one in possible])
        section("Saved graphs", [(name, ("graph", name), of_graphs.get(name_key(name)), there) for name, there in saved])
        section("Not possible as a panel yet", [(one.name, ("", None), None, False) for one in windows if not one.kind])
        if not rows:
            rows = [("Open an image or a graph first.", ("", None), None, False)]
        with signals_blocked(self.list):
            top = self.list.verticalScrollBar().value()
            self.list.clear()
            self._entries = []
            for text, entry, panel, usable in rows:
                letter = letters.get(panel.key, "") if panel is not None else ""
                item = QListWidgetItem(f"{text}   {letter}" if letter else text)
                item.setToolTip(text)
                if entry[0]:
                    item.setFlags(Qt.ItemFlag.ItemIsUserCheckable | (Qt.ItemFlag.ItemIsEnabled if usable or panel else Qt.ItemFlag.NoItemFlags))
                    item.setCheckState(Qt.CheckState.Checked if panel is not None else Qt.CheckState.Unchecked)
                else:
                    item.setFlags(Qt.ItemFlag.NoItemFlags)
                self.list.addItem(item)
                self._entries.append((*entry, panel.key if panel is not None else ""))
            self.list.verticalScrollBar().setValue(top)

    def _ticked(self, item: QListWidgetItem) -> None:
        kind, what, key = self._entries[self.list.row(item)]
        if item.checkState() == Qt.CheckState.Checked:
            if kind == "window":
                self.figure.add_window(what)
            elif kind == "graph":
                self.figure.add_graph(what)
        elif key:
            self.figure.remove_panel(key)
        self.refill_soon()


# --------------------------------------------------------------- small dialogs
class JournalDialog(QDialog):
    """Other…: a journal, or anything else with sizes of its own. An entry of
    the same name is replaced."""

    LETTERS = (("(a)", "(a)"), ("a", "a"), ("A", "A"), ("none", ""))

    def __init__(self, journal: Journal, width: float, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Other journal")
        self.removed = ""
        self._opened_for = journal.name
        form = QFormLayout(self)
        own = journals.is_own(journal.name)
        self.edit_name = QLineEdit(journal.name if own else "")
        self.edit_name.setMinimumWidth(220)
        self.edit_name.setPlaceholderText("Name in the list")
        self.spin_width = self._spin(*journals.WIDTHS_MM, width)
        self.spin_highest = self._spin(0.0, 2000.0, journal.highest(width))
        self.spin_highest.setSpecialValueText("any")
        self.spin_text = self._spin(*journals.TEXTS_PT, journal.text)
        self.cmb_letters = QComboBox()
        for text, letters in self.LETTERS:
            self.cmb_letters.addItem(text, letters)
        self.cmb_letters.setCurrentIndex(self.cmb_letters.findData(journal.letters))
        for label, widget in (
            ("Name", self.edit_name), ("Width (mm)", self.spin_width), ("Greatest height (mm)", self.spin_highest),
            ("Text (pt)", self.spin_text), ("Letters", self.cmb_letters),
        ):
            form.addRow(label, widget)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        self.btn_save = buttons.button(QDialogButtonBox.StandardButton.Save)
        self.btn_remove = buttons.addButton("Remove from List", QDialogButtonBox.ButtonRole.ResetRole)
        self.btn_remove.setVisible(own)
        self.btn_remove.clicked.connect(self._remove)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self.edit_name.textChanged.connect(self._name_typed)
        self._name_typed()

    @staticmethod
    def _spin(low: float, high: float, value: float) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(low, high)
        spin.setDecimals(1)
        spin.setValue(value)
        spin.setMinimumWidth(100)
        return spin

    def _name_typed(self, *_args) -> None:
        name = clean_name(self.edit_name.text())
        self.btn_save.setEnabled(bool(name) and name != OTHER)

    def _remove(self) -> None:
        self.removed = self._opened_for  # whatever stands in the field by now
        self.reject()

    def journal(self) -> Journal:
        name, highest = clean_name(self.edit_name.text()), self.spin_highest.value()
        return Journal(
            name, (Width("", self.spin_width.value(), highest or None),), self.spin_text.value(),
            self.cmb_letters.currentData(), read="",
        )


class FigureNameDialog(QDialog):
    def __init__(self, name: str, taken: Collection[str], parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Figure name")
        self._taken = {name_key(one) for one in taken}
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        row.addWidget(QLabel("Name:"))
        self.edit_name = QLineEdit(name)
        self.edit_name.setMinimumWidth(280)
        row.addWidget(self.edit_name, 1)
        layout.addLayout(row)
        self.lbl_problem = plain_label(" ")
        set_label_role(self.lbl_problem, "warning")
        layout.addWidget(self.lbl_problem)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.btn_ok = buttons.button(QDialogButtonBox.StandardButton.Ok)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.edit_name.textChanged.connect(self._check)
        self.edit_name.selectAll()
        self._check()

    def name(self) -> str:
        return clean_name(self.edit_name.text())

    def _check(self, *_args) -> None:
        taken = name_key(self.name()) in self._taken
        self.lbl_problem.setText("Another figure has this name." if taken else " ")
        self.btn_ok.setEnabled(bool(self.name()) and not taken)


def ask_figure_name(parent, name: str, taken: Collection[str]) -> str | None:
    """A figure's name; None when cancelled."""
    dialog = FigureNameDialog(name, taken, parent)
    return dialog.name() if run_dialog(dialog) else None


# -------------------------------------------------------------------- the window
class FigureWindow(QMainWindow):
    closed = pyqtSignal(str)

    def __init__(self, figure: ExperimentFigure, context: FigureContext, parent=None) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.figure_id, self.context = figure.figure_id, context
        self.page = page_from(figure.record)
        self.contents: dict[str, object] = {}  # an ImagePanel or GraphPanel of each panel
        self.messages: dict[str, str] = {}  # of those whose dataset is gone
        self.laid: LaidPage = lay_out(Page(self.page.journal, self.page.width), {})
        self.chosen = ""
        self._made_of: dict[str, tuple] = {}  # what each content was made of
        self._follows: dict[str, QWidget] = {}
        self._seen: dict[str, dict] = {}  # how its window looked last
        self._new_look: dict[str, dict] = {}  # another one, until it comes to rest
        self._windows: dict[str, QWidget] = {}  # each panel's, also while it is not followed
        self._live: dict[str, QWidget] = {}  # the live graph that a panel's profile was saved from
        self._resting: dict[str, float] = {}  # until then a window's changes are its opening
        self._opened: dict[str, dict] = {}  # the look with which it opened
        self._undo: list[dict] = []
        self._redo: list[dict] = []
        self._step: dict | None = None  # the page before a drag
        self._typing = ""  # the box of the Axis dialog that made the last step
        self.axis_dialog: AxisDialog | None = None
        self._kept = self.page.record()
        self.setWindowTitle(figure.title)
        self._build()
        self._timer = QTimer(self)
        self._timer.setInterval(LOOK_EVERY_MS)
        self._timer.timeout.connect(self.look_again)
        self.resize(720, 640)

    def _build(self) -> None:
        central = QWidget(self)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)
        top = QHBoxLayout()
        top.setSpacing(8)
        self.btn_panels = QPushButton("Panels ▾")
        self.btn_panels.setToolTip("What is in the figure: tick open windows and saved graphs")
        self.panel_list = PanelList(self)
        self.cmb_journal = QComboBox()
        self.cmb_journal.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cmb_journal.setMinimumContentsLength(16)
        self.cmb_journal.setAccessibleName("Journal")
        self.cmb_journal.setToolTip("The journal gives the widths, the size of the text and the letters")
        self.cmb_width = QComboBox()
        self.cmb_width.setEditable(True)
        self.cmb_width.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.cmb_width.setCompleter(None)
        self.cmb_width.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cmb_width.setMinimumContentsLength(15)
        self.cmb_width.setAccessibleName("Width")
        self.cmb_width.setToolTip("Choose a width, or type one in mm")
        self.btn_export = QPushButton("Export…")
        keys = QKeySequence("Ctrl+Shift+E").toString(QKeySequence.SequenceFormat.NativeText)
        self.btn_export.setToolTip(f"Write the page as PDF, SVG, TIFF or PNG ({keys})")
        top.addWidget(self.btn_panels)
        top.addSpacing(6)
        top.addWidget(QLabel("For"))
        top.addWidget(self.cmb_journal, 1)
        top.addWidget(QLabel("Width"))
        top.addWidget(self.cmb_width)
        top.addStretch(1)
        top.addWidget(self.btn_export)
        layout.addLayout(top)

        self.options = QStackedWidget()
        hint = ElidedLabel(HINT)
        hint.setToolTip(HINT)
        set_label_role(hint, "hint")
        self.options.addWidget(hint)
        line = QWidget()
        row = QHBoxLayout(line)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        self.lbl_letter = QLabel()
        bold = QFont(self.lbl_letter.font())
        bold.setBold(True)
        self.lbl_letter.setFont(bold)
        self.lbl_letter.setMinimumWidth(24)
        self.cmb_data = RefreshingComboBox(self._fill_datasets)
        self.cmb_data.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cmb_data.setMinimumContentsLength(12)
        self.cmb_data.setAccessibleName("Dataset")
        self.cmb_data.setToolTip("Another dataset in this place, with the same look and words")
        self.cmb_scale = QComboBox()
        for text, scale in (("Scale bar", "bar"), ("Axes", "axes"), ("No scale", "none")):
            self.cmb_scale.addItem(text, scale)
        self.cmb_scale.setAccessibleName("Scale")
        self.chk_color_bar = QCheckBox("Color bar")
        self.chk_legend = QCheckBox("Legend")
        self.lbl_kept = QLabel("Kept as it was")
        self.lbl_kept.setToolTip(
            "This panel follows no window now. Show Window opens one that looks as the panel does, and the panel follows that one."
        )
        set_label_role(self.lbl_kept, "hint")
        self.btn_window = QPushButton("Show Window")
        self.btn_window.setToolTip(
            "The window this panel follows, or one opened as the panel looks: change colors, zoom and drawings there"
        )
        for widget, stretch in (
            (self.lbl_letter, 0), (self.cmb_data, 1), (self.cmb_scale, 0), (self.chk_color_bar, 0), (self.chk_legend, 0)
        ):
            row.addWidget(widget, stretch)
        row.addStretch(1)
        row.addWidget(self.lbl_kept)
        row.addWidget(self.btn_window)
        self.options.addWidget(line)
        self.options.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        layout.addWidget(self.options)
        self.view = PageView(self)
        layout.addWidget(self.view, 1)
        self.facts = ElidedLabel("")
        set_label_role(self.facts, "hint")
        layout.addWidget(self.facts)
        self.setCentralWidget(central)

        self.btn_panels.clicked.connect(lambda: self.panel_list.open_below(self.btn_panels))
        self.cmb_journal.activated.connect(self._journal_chosen)
        self.cmb_width.activated.connect(self._width_chosen)
        self.cmb_width.lineEdit().editingFinished.connect(self._width_typed)
        self.btn_export.clicked.connect(lambda: self.export_graphics())
        self.cmb_data.activated.connect(lambda _index: self.set_dataset(self.chosen, self.cmb_data.currentData()))
        self.cmb_scale.activated.connect(lambda _index: self._set_option("scale", self.cmb_scale.currentData()))
        self.chk_color_bar.clicked.connect(lambda on: self._set_option("color_bar", on))
        self.chk_legend.clicked.connect(lambda on: self._set_option("legend", on))
        self.btn_window.clicked.connect(lambda: self.show_window())
        # On the Mac the menu has ⌘Z for every window; elsewhere it is the
        # Data Browser's.
        QShortcut(QKeySequence.StandardKey.Undo, self, activated=self.undo)
        QShortcut(QKeySequence.StandardKey.Redo, self, activated=self.redo)
        self._show_journal()

    # ................................................................ opening
    def begin(self, *, settling: bool = False) -> None:
        """Show the page and follow its panels' windows, as far as these look
        as the panels do. ``settling``: with the experiment, whose windows were
        saved together with the page, and come to rest in a moment."""
        self.refresh(changed=False)
        self._kept, before = self.page.record(), [(panel.apart, panel.window) for panel in self.page.panels()]
        for panel in self.page.panels():
            window = self._window_of(panel)
            if window is None:
                continue
            look = self.context.look_of(window)
            if not panel.apart if settling else same_look(panel.look, look):
                self._follow(panel, window, look, settling=settling)
            else:
                panel.apart = True
        if not settling and before != [(panel.apart, panel.window) for panel in self.page.panels()]:
            self.keep()
        self._show_options()
        self._timer.start()

    def settle(self) -> None:
        """Take what is being typed, and what changed in the windows a moment
        ago: the experiment is saved, or closed, now."""
        self.view.end_editing()
        if self.cmb_width.lineEdit().isModified():
            self._width_typed()
        self.look_again(at_once=True)

    def take_windows(self, windows: list[QWidget]) -> None:
        """The first panels of a new figure, arranged as the windows lie on the
        screen."""
        for window in windows:
            panel = self.context.panel_of(window)
            if panel is not None:
                same = next((one for one in self.page.panels() if one.item_id == panel.item_id), None)
                live = getattr(window, "item_id", None) != panel.item_id
                if same is not None and (live or same.key in self._live):
                    if not live:  # the window that a panel can follow
                        self._live.pop(same.key)
                        same.look, same.window = panel.look, panel.window
                        self._follow(same, window)
                    continue
                self.page.rows.append(Row([[panel]]))
                self._follow(panel, window)
        self._arrange()
        self.refresh()
        self._undo.clear()
        self._say_what_was_saved(self.page.panels())

    def _say_what_was_saved(self, panels: list[Panel]) -> None:
        """A live graph is on the page as the profile saved from it."""
        saved = [panel.name for panel in panels if panel.key in self._live]
        if len(saved) == 1:
            say_in_window(self, f"The live graph was saved as {saved[0]}. The figure shows that profile, and does not follow the graph.", 9000)
        elif saved:
            say_in_window(self, f"The live graphs were saved as {', '.join(saved)}. The figure shows those profiles, and does not follow the graphs.", 9000)

    # ............................................................ the page anew
    def refresh(self, *, changed: bool = True) -> None:
        """Paint the page as it is now, and keep it in the experiment."""
        self._make_contents()
        self.laid = lay_out(self.page, self.contents, self.messages)
        if self.chosen and self.page.panel(self.chosen) is None:
            self.chosen = ""
        self._show_options()
        self._say_facts()
        self.view.update()
        if self.panel_list.isVisible():
            self.panel_list.refill_soon()
        if self.axis_dialog is not None:
            if self.axis_dialog.look.there():
                self.axis_dialog.look.changed.emit()
            else:
                self.close_axis_dialog()
        if changed:
            self.keep()

    def keep(self) -> None:
        record = self.page.record()
        if record != self._kept:
            self._kept = record
            self.context.keep(self.figure_id, record)

    def _make_contents(self) -> None:
        there = set()
        for panel in self.page.panels():
            there.add(panel.key)
            made_of = (panel.item_id, self.context.stamp_of(panel))
            before = self._made_of.get(panel.key)
            if before is not None and before[:2] == made_of and before[2] == self._drawn_with(panel):
                continue
            self.contents.pop(panel.key, None)
            self.messages.pop(panel.key, None)
            try:
                self.contents[panel.key] = self.context.content_of(panel)
            except LookupError as error:
                self.messages[panel.key] = str(error.args[0])
            except Exception:
                LOGGER.exception("A panel of a figure cannot be drawn")
                self.messages[panel.key] = f"{panel.name} cannot be drawn here"
            self._made_of[panel.key] = (*made_of, deepcopy(self._drawn_with(panel)))
        for known in (self.contents, self.messages, self._made_of):
            for key in [key for key in known if key not in there]:
                del known[key]

    @staticmethod
    def _drawn_with(panel: Panel) -> dict:
        """What a panel's picture is made with: the look of its window (not
        ``shape``, which comes from the picture), and what was typed here for
        its axes."""
        return {**{key: value for key, value in panel.look.items() if key != "shape"}, "typed on the page": panel.axes}

    def _boxes(self) -> dict:
        self._make_contents()
        return trial_boxes(self.page, self.contents)

    def _highest(self) -> float:
        return self.page.journal.highest(self.page.width)

    def _arrange(self) -> None:
        """The rows as athina makes them."""
        page = self.page
        page.rows = start_rows(page.panels(), self._boxes(), page.width, page.journal.gap, self._highest())
        page.by_hand = False

    def has_room(self, rows: list[Row]) -> bool:
        """Whether the panels are large enough when they stand so."""
        boxes = {one.panel.key: one.box for one in self.laid.panels}
        if any(panel.key not in boxes for row in rows for panel in row.panels()):
            boxes = trial_boxes(replace(self.page, rows=rows), self.contents)
        return fits(rows, boxes, self.page.width, self.page.journal.gap)

    # ................................................................... undo
    def begin_step(self) -> None:
        self._step = self.page.record()

    def end_step(self) -> None:
        """What was done since :meth:`begin_step` is one step for Undo."""
        before, self._step, self._typing = self._step, None, ""
        if before is not None and before != self.page.record():
            self._undo = [*self._undo[-UNDO_DEPTH + 1 :], before]
            self._redo.clear()
        self.keep()

    def call_off_step(self) -> None:
        """Everything as it was at :meth:`begin_step`."""
        before, self._step = self._step, None
        if before is not None and before != self.page.record():
            self.page = page_from(before)
            self.refresh(changed=False)

    def do(self, change: Callable[[], None], *, typing: str = "") -> None:
        """A step for Undo. ``typing``: the box one types in; all that is typed
        there is one step."""
        same = typing and typing == self._typing
        self.begin_step()
        change()
        self.refresh(changed=False)
        if same:
            self._step = None
            self.keep()
        else:
            steps = self._undo
            self.end_step()
            self._typing = typing if self._undo is not steps else ""

    def can_undo(self) -> bool:
        return bool(self._undo)

    def can_redo(self) -> bool:
        return bool(self._redo)

    def undo(self) -> None:
        self.view.end_editing()
        if self._undo:
            self._redo.append(self.page.record())
            self._go_to(self._undo.pop())

    def redo(self) -> None:
        self.view.end_editing()
        if self._redo:
            self._undo.append(self.page.record())
            self._go_to(self._redo.pop())

    def _go_to(self, record: dict) -> None:
        self._typing = ""
        exported = self.page.exported  # a file that was written stays written
        self.page = page_from(record)
        self.page.exported = exported
        self._new_look.clear()
        for panel in self.page.panels():
            window = self._window_of(panel)
            look = self.context.look_of(window) if window is not None else None
            if look is not None and same_look(panel.look, look):
                self._follow(panel, window, look)
            else:
                self._follows.pop(panel.key, None)
                panel.apart = panel.apart or window is not None
        self._show_journal()
        self.refresh()

    # .................................................... following the windows
    def followed(self, key: str) -> QWidget | None:
        """The open window a panel follows."""
        window = self._follows.get(key)
        return None if window is None or sip.isdeleted(window) else window

    def _window_of(self, panel: Panel) -> QWidget | None:
        """The window a panel follows or followed last, while it is open and
        shows the panel's dataset."""
        for window in (self._windows.get(panel.key), self.context.window_named(panel.window)):
            if (
                window is not None and not sip.isdeleted(window)
                and getattr(window, "item_id", None) == panel.item_id and self.context.look_of(window) is not None
            ):
                return window
        return None

    def panel_of_window(self, window: QWidget, saved: str = "") -> Panel | None:
        """The panel that an open window has here: the one that follows it, or
        the profile saved from a live graph (``saved``: the profile with the
        numbers it shows now)."""
        panels = self.page.panels()
        for panel in panels:
            if self.followed(panel.key) is window or self._live.get(panel.key) is window:
                return panel
        return next((panel for panel in panels if saved and panel.item_id == saved), None)

    def _follow(self, panel: Panel, window: QWidget, look: dict | None = None, *, settling: bool = False) -> None:
        look = look or self.context.look_of(window)
        if look is None:
            return
        if getattr(window, "item_id", None) != panel.item_id:
            self._live[panel.key] = window  # saved as a profile of its own
            return
        panel.apart = False
        self._follows[panel.key] = self._windows[panel.key] = window
        self._seen[panel.key] = look
        self._new_look.pop(panel.key, None)
        panel.window = self.context.window_key(window)
        if settling:
            self._resting[panel.key] = monotonic() + SETTLE_S
            self._opened[panel.key] = look

    def look_again(self, *, at_once: bool = False) -> None:
        """Take the new look of the windows, once it has come to rest, and the
        new numbers of the datasets. ``at_once``: now (tests, Export, Save)."""
        if self._step is not None or self.view.editor is not None:
            return
        if not at_once and QApplication.mouseButtons() != Qt.MouseButton.NoButton:
            return  # as soon as one lets go
        taken, resized, renewed, closed = {}, {}, {}, False
        for panel in self.page.panels():
            window = self._follows.get(panel.key)
            look = self.context.look_of(window) if window is not None else None
            if window is not None and look is None:
                del self._follows[panel.key]  # closed: the panel stays as it was
                closed = True
            if look is None:
                if not panel.apart and self._window_of(panel) is not None:
                    # Another one is in the place of its own, which was closed. Opened
                    # again with the experiment, the panel would take the look of that.
                    panel.apart = True
                    self.keep()
                continue
            if at_once and (key := self.context.window_key(window)) != panel.window:
                panel.window = key  # it has that of another window of the image, which was closed
                self.keep()
            seen = self._seen[panel.key]
            if self._data_changed(panel):
                # Layers removed before the one it showed: the window stays at
                # its number, and that is another layer now.
                renewed[panel.key] = look
            elif self._resting.get(panel.key, 0.0) > monotonic() and not at_once:
                self._seen[panel.key] = look
            elif self._resting.pop(panel.key, None) is not None:
                # What the window lost since the experiment was saved, such as log axes, the
                # page has still. Only what changed after Open is a change (a graph without
                # them finds another range by itself).
                opened = _same_but_for_the_view(self._opened[panel.key], look, ("area", "view_range"))
                if not (opened or _same_but_for_the_view(panel.look, look)):
                    taken[panel.key] = look
                self._seen[panel.key] = look
            elif not same_look(seen, look):
                before = self._new_look.get(panel.key)
                if at_once or (before is not None and same_look(before, look)):
                    taken[panel.key] = look
                self._new_look[panel.key] = look
            elif not _same_size(seen, look) and self._shows_size(panel):
                resized[panel.key] = look
        if closed:
            self._show_options()
        # Neither other data nor another window size, which changes only the
        # share of lines and wheels, is a step of its own.
        self._take_looks(renewed)
        self._take_looks(resized, size_only=True)
        if taken:
            self.do(lambda: self._take_looks(taken))
        elif renewed or resized or any(map(self._data_changed, self.page.panels())):
            self.refresh()

    def _data_changed(self, panel: Panel) -> bool:
        """Whether its datasets are others than those it was painted from."""
        return (panel.item_id, self.context.stamp_of(panel)) != self._made_of.get(panel.key, (None, None, None))[:2]

    def _shows_size(self, panel: Panel) -> bool:
        content = self.contents.get(panel.key)
        return content is not None and content.depends_on_window_size

    def _take_looks(self, looks: dict[str, dict], *, size_only: bool = False) -> None:
        for key, look in looks.items():
            panel, window = self.page.panel(key), self._follows[key]
            if size_only and panel.kind == "graph":
                # (Opened with an experiment of athina 1.81.7 or earlier, the
                # window has no Show as; the page has them still.)
                panel.look = {**panel.look, "plot": look.get("plot")}
            else:
                panel.look = self.context.whole_look(window) or panel.look
            panel.graph = ""
            self._seen[key] = look
            self._new_look.pop(key, None)

    def show_window(self) -> None:
        """Bring the window of the panel chosen to the front, or open one that
        looks as the panel does; the panel follows it from now on. (A window
        that looks different by now, or that another panel follows, is not
        this panel's: it would change what one wants to see.)"""
        self.look_again(at_once=True)
        panel = self.page.panel(self.chosen)
        if panel is None:
            return
        window = self.followed(panel.key)
        if window is None and (known := self._window_of(panel)) is not None:
            look = self.context.look_of(known)
            if same_look(panel.look, look) and not any(self.followed(key) is known for key in list(self._follows)):
                window = known
                self._follow(panel, window, look)
        if window is not None:
            self.context.bring_to_front(window)
            self._show_options()
            self.keep()
            return
        for other in self.page.panels():
            # All windows of 4D data show one chunk, soon this panel's.
            if other.item_id == panel.item_id and other.look.get("chunk") != panel.look.get("chunk"):
                other.apart = other.apart or self._follows.pop(other.key, None) is not None
        window = self.context.show_window(panel)
        if window is None:
            say_in_window(self, f"{self.messages.get(panel.key, 'Its dataset is no longer here')}.")
            return
        self._follow(panel, window, settling=True)
        self._show_options()
        self.keep()

    # ............................................................. what is chosen
    def choose(self, key: str) -> None:
        self.chosen = key
        self._show_options()
        self.view.update()

    def _show_options(self) -> None:
        panel = self.page.panel(self.chosen) if self.chosen else None
        self.options.setCurrentIndex(0 if panel is None else 1)
        if panel is None:
            return
        image, one = panel.kind == "image", self.laid.of(panel.key)
        self.lbl_letter.setText(one.letter if one is not None else "")
        self._fill_datasets()
        self.cmb_scale.setVisible(image)
        self.chk_color_bar.setVisible(image)
        self.chk_legend.setVisible(not image)
        self.lbl_kept.setVisible(self.followed(panel.key) is None and panel.key in self.contents)
        if one is not None:
            self.cmb_scale.setCurrentIndex(self.cmb_scale.findData(one.choices.scale))
            self.chk_color_bar.setChecked(one.choices.color_bar)
            self.chk_legend.setChecked(one.choices.legend)

    def _fill_datasets(self) -> None:
        panel = self.page.panel(self.chosen)
        if panel is None:
            return
        with signals_blocked(self.cmb_data):
            self.cmb_data.clear()
            for name, item_id in self.context.datasets_for(panel.kind):
                self.cmb_data.addItem(name, item_id)
            index = self.cmb_data.findData(panel.item_id)
            if index < 0:
                self.cmb_data.insertItem(0, f"{panel.name} (removed)", panel.item_id)
                index = 0
            self.cmb_data.setCurrentIndex(index)

    def _set_option(self, name: str, value) -> None:
        panel = self.page.panel(self.chosen)
        if panel is not None:
            self.do(lambda: setattr(panel, name, value))

    def set_word(self, key: str, word: str, text: str | None) -> None:
        """Another word of a panel; None: the data's own again. The name of a
        color bar is one for all images that it stands beside."""
        panel = self.page.panel(key)
        if panel is not None:
            self.do(lambda: self.put_word(panel, word, text))

    def put_word(self, panel: Panel, word: str, text: str | None) -> None:
        for one in [panel, *(self._sharing_bar(panel) if word == "bar" else ())]:
            one.typed_for.pop(word, None)
            one.typed_after.pop(word, None)
            if text is None:
                one.words.pop(word, None)
                continue
            one.words[word] = " ".join(text.split())
            content = self.contents.get(one.key)
            if word == "bar" and isinstance(content, ImagePanel):
                one.typed_for[word] = content.quantity
            elif content is not None and word in content.real:
                one.typed_for[word] = content.real[word]
                if isinstance(content, ImagePanel):
                    one.typed_after[word] = content.moves

    def open_axis_dialog(self, key: str, name: str) -> None:
        """The Axis dialog of the graph windows, for one on the page."""
        if self.axis_dialog is None or self.axis_dialog.look.key != key:
            self.close_axis_dialog()
            self.axis_dialog = AxisDialog(PanelAxes(self, key))
        self.axis_dialog.open_for(name)

    def close_axis_dialog(self) -> None:
        dialog, self.axis_dialog = self.axis_dialog, None
        if dialog is not None:
            dialog.leave()
            dialog.look.deleteLater()
            dialog.deleteLater()

    def _sharing_bar(self, panel: Panel) -> list[Panel]:
        """The panels before this one that leave the color bar to it."""
        found: list[Panel] = []
        its = self.contents.get(panel.key)
        for other in (other for row in self.page.rows for other in row.panels()):
            if other.key == panel.key:
                break
            content, laid = self.contents.get(other.key), self.laid.of(other.key)
            shares = (
                isinstance(content, ImagePanel) and laid is not None and not laid.choices.color_bar
                and content.same_colors(its) and content.bar_name(other) == its.bar_name(panel)
            )
            found = [*found, other] if shares else []
        return found

    def set_bar_length(self, key: str, length: float) -> None:
        """The length of a panel's scale bar, in the unit its image has now."""
        panel, content = self.page.panel(key), self.contents.get(key)

        def change() -> None:
            panel.bar_length = length
            panel.bar_unit = content.length_unit if isinstance(content, ImagePanel) else ""

        if panel is not None:
            self.do(change)

    def set_dataset(self, key: str, item_id: str) -> None:
        """Another dataset in a panel's place: the look, the place and the
        words stay."""
        panel = self.page.panel(key)
        if panel is None or not item_id or item_id == panel.item_id:
            return

        def change() -> None:
            old, look = panel.item_id, panel.look
            panel.name = self.context.name_of(item_id) or ""
            panel.graph = panel.window = ""
            if panel.kind == "graph":
                panel.item_id = item_id
                for curve in look.get("curves") or []:
                    if curve.get("item_id") == old:
                        curve["item_id"] = item_id
                        break
                panel.words = {word.replace(f"curve:{old}", f"curve:{item_id}"): text for word, text in panel.words.items()}
            else:
                self.context.other_image(panel, item_id)
            panel.apart = False
            self._follows.pop(key, None)
            self._live.pop(key, None)

        self.do(change)

    # ........................................................ panels come and go
    def add_window(self, window: QWidget) -> None:
        if self.panel_of_window(window) is not None:
            return
        self._add(self.context.panel_of(window), window)

    def add_graph(self, name: str) -> None:
        self._add(self.context.panel_of_graph(name))

    def _add(self, panel: Panel | None, window: QWidget | None = None) -> None:
        if panel is None:
            return

        def change() -> None:
            page = self.page
            if page.by_hand:
                self._made_of.pop(panel.key, None)
                page.rows.append(Row([[panel]]))
                self._make_contents()
                page.rows.pop()
                page.rows = appended(page.rows, panel, self.has_room)
            else:
                page.rows.append(Row([[panel]]))
                self._arrange()
            if window is not None:
                self._follow(panel, window)

        self.do(change)
        self._say_what_was_saved([panel])

    def remove_panel(self, key: str) -> None:
        def change() -> None:
            self.page.rows = rows_without(self.page.rows, key)
            self._follows.pop(key, None)
            if not self.page.by_hand and self.page.rows:
                self._arrange()

        if self.page.panel(key) is not None:
            self.do(change)

    def move_panel(self, key: str, where: Where) -> None:
        panel = self.page.panel(key)
        rows = rows_with(self.page.rows, panel, where) if panel is not None else self.page.rows
        if same_rows(rows, self.page.rows) or not self.has_room(rows):
            return

        def change() -> None:
            self.page.rows, self.page.by_hand = rows, True
            for one in self.page.panels():
                one.frame = None  # the user's order from now on, not the screen's

        begun, self._step = self._step, None
        self.do(change)
        self._step = begun and self.page.record()

    def set_row_height(self, number: int, height: float) -> None:
        """While its edge is dragged."""
        row, before = self.page.rows[number], self.page.rows[number].height
        row.height = max(10.0, height)
        if self.has_room(self.page.rows):
            self.page.by_hand = True
            self.refresh(changed=False)
        else:
            row.height = before

    def set_legend_place(self, panel: Panel, corner: QPointF) -> None:
        free = self.laid.of(panel.key).drawn.legend_free
        panel = self.page.panel(panel.key)
        panel.legend_place = tuple(
            min(1.0, max(0.0, (at - start) / size)) if size > 0 else 0.0
            for at, start, size in ((corner.x(), free.left(), free.width()), (corner.y(), free.top(), free.height()))
        )
        self.refresh(changed=False)

    # ........................................................ journal and width
    def _show_journal(self) -> None:
        """The two lists as the page has them (the page's own numbers, also
        when the list has others by now)."""
        journal = self.page.journal
        names = [one.name for one in journals.all_journals()]
        if journal.name not in names:
            names.append(journal.name)
        with signals_blocked(self.cmb_journal), signals_blocked(self.cmb_width):
            self.cmb_journal.clear()
            self.cmb_journal.addItems([*names, OTHER])
            self.cmb_journal.setCurrentIndex(names.index(journal.name))
            self.cmb_width.clear()
            for width in journal.widths:
                self.cmb_width.addItem(width.text(), width.mm)
            index = next((n for n, width in enumerate(journal.widths) if abs(width.mm - self.page.width) < 0.005), -1)
            self.cmb_width.setCurrentIndex(index)
            if index < 0:
                self.cmb_width.setEditText(f"{self.page.width:g} mm")
            self.cmb_width.lineEdit().setCursorPosition(0)

    def _journal_chosen(self, _index: int) -> None:
        name = self.cmb_journal.currentText()
        if name == OTHER:
            journal = self._ask_journal()
        else:
            journal = journals.find_journal(name) or self.page.journal
        if journal is None or journal == self.page.journal:
            self._show_journal()
            return
        self.set_journal(journal)

    def _ask_journal(self) -> Journal | None:
        dialog = JournalDialog(self.page.journal, self.page.width, self)
        if run_dialog(dialog):
            journal = dialog.journal()
            journals.keep_journal(journal)
            return journals.find_journal(journal.name)
        if dialog.removed:
            journals.forget_journal(dialog.removed)
        return None

    def set_journal(self, journal: Journal) -> None:
        """Its text, its letters, and the width in the same place of its list:
        two columns stay two."""
        old = self.page.journal
        place = old.widths.index(old.nearest(self.page.width))
        width = journal.widths[min(place, len(journal.widths) - 1)].mm

        def change() -> None:
            self.page.journal = journal
            self._set_width(width)

        self.do(change)
        self._show_journal()
        journals.remember_choice(journal, width)

    def _width_chosen(self, index: int) -> None:
        self.set_width(float(self.cmb_width.itemData(index)))

    def _width_typed(self) -> None:
        text = self.cmb_width.currentText()
        if text in (self.cmb_width.itemText(n) for n in range(self.cmb_width.count())):
            return  # chosen from the list, which tells it itself
        try:
            width = float(plain_number(text.lower().removesuffix("mm").strip()))
        except ValueError:
            width = 0.0
        if journals.WIDTHS_MM[0] <= width <= journals.WIDTHS_MM[1]:
            self.set_width(width)
        else:
            say_in_window(self, f"Type a width from {journals.WIDTHS_MM[0]:g} to {journals.WIDTHS_MM[1]:g} mm.")
            self._show_journal()

    def set_width(self, width: float) -> None:
        if abs(width - self.page.width) > 1e-6:
            self.do(lambda: self._set_width(width))
        self._show_journal()
        journals.remember_choice(self.page.journal, self.page.width)

    def _set_width(self, width: float) -> None:
        """Rows made for another width do not work at this one: athina makes
        them anew, and puts the user's own back at theirs."""
        kept = change_width(self.page, width)
        if kept:
            self._make_contents()
            self.page.rows = rearranged(kept, self.page.panels(), self.has_room)
            self.page.by_hand = bool(kept.get("by_hand"))
        elif kept is None or not self._fits_here():
            self._arrange()

    def _fits_here(self) -> bool:
        return fits(self.page.rows, self._boxes(), self.page.width, self.page.journal.gap)

    # ........................................................... does it fit
    def problems(self) -> list[str]:
        """What is not as it should be, the worst first."""
        page, laid, journal = self.page, self.laid, self.page.journal

        def of(one: LaidPanel, text: str) -> str:
            return f"{one.letter}: {text}" if one.letter else text[:1].upper() + text[1:]

        found = [of(one, f"{one.message.rstrip('.')}.") for one in laid.panels if one.drawn is None and one.message]
        found += [
            of(one, f"it is very small, {one.box.place[2]:.0f} × {one.box.place[3]:.0f} mm: take a wider page, or fewer panels.")
            for one in laid.panels if one.drawn is not None and not one.box.large_enough()
        ]
        found += [of(one, f"{note}.") for one, note in laid.notes()]
        highest = self._highest()
        if laid.height > highest + 0.5:
            where = f"{journal.said()} ({highest:g} mm with its caption)" if journal.nearest(page.width).highest else f"a page ({highest:g} mm)"
            found.append(f"{laid.height - highest:.0f} mm too high for {where}.")
        widest = max(width.mm for width in journal.widths)
        if page.width > widest + 0.5:
            found.append(f"{page.width - widest:.0f} mm wider than {journal.said()} allows ({widest:g} mm).")
        ranges: dict[str, dict] = {}
        for one in laid.panels:
            content = self.contents.get(one.panel.key)
            if one.drawn is not None and one.choices.color_bar:
                words = one.panel.words.get("bar", content.quantity)
                if words:
                    ranges.setdefault(words, {}).setdefault(range_texts(*content.levels), one.letter)
                elif "bar" not in one.panel.words:
                    found.append(of(one, "its color bar has no name: double-click “name?”."))
        for by_range in ranges.values():
            if len(by_range) > 1:
                found.append(f"{' and '.join(by_range.values())}: the same quantity in different color ranges.")
        changed = self._changed_since_export()
        if changed:
            found.append(f"{' and '.join(changed) or 'Its dataset'} changed since the file of {exported_day(page.exported['utc'])}.")
        return found

    def _changed_since_export(self) -> list[str]:
        exported = self.page.exported or {}
        times = exported.get("modified")
        if not isinstance(times, dict) or not exported_day(str(exported.get("utc"))):
            return []
        return [
            one.letter for one in self.laid.panels
            if one.panel.key in times and one.drawn is not None and self.context.modified(one.panel) > str(times[one.panel.key])
        ]

    def _say_facts(self) -> None:
        page, journal, problems = self.page, self.page.journal, self.problems()
        size = f"{page.width:g} × {self.laid.height:.0f} mm, text {journal.text:g} pt."
        if not self.laid.panels:
            self.facts.setText(f"{page.width:g} mm wide, text {journal.text:g} pt.")
        else:
            self.facts.setText(f"{size} {problems[0] if problems else f'Fits {journal.said()}.'}")
        set_label_role(self.facts, "warning" if problems else "hint")
        lines = [*problems, "" if problems else "Checked: the size, the text, the lines, and that nothing is cut off or missing.\n"]
        if journal.about:
            lines.append(f"{journal.name}: {journal.about}" + (f" Read on {journal.read}." if journal.read else ""))
        lines.append(f"Font: {font_family()}." + ("" if font_family() == FONTS[0] else f" ({FONTS[0]} is not on this computer.)"))
        self.facts.setToolTip("\n".join(line for line in lines if line))

    # ................................................................ the files
    def export_graphics(self) -> bool:
        """Export… (⇧⌘E): the page as a file."""
        self.view.end_editing()
        self.look_again(at_once=True)
        title = self.windowTitle()
        gone = [one for one in self.laid.panels if one.drawn is None]
        if not self.laid.panels or gone:
            text = "There is no panel in this figure yet: choose Panels." if not gone else (
                f"{gone[0].letter} {gone[0].message.rstrip('.')}. Choose another dataset for it, or take the panel out (Delete key).".strip()
            )
            QMessageBox.information(self, "Export figure", text)
            return False
        folder = export_folder()
        dialog = ExportFigureDialog(
            folder / file_name(title, "figure"), title=title, size_mm=(self.laid.width, self.laid.height),
            source_files=self.context.source_files(), parent=self,
        )
        if not run_dialog(dialog):
            return False
        path, kind, dpi = dialog.export_settings()
        QApplication.setOverrideCursor(wait_cursor())
        try:
            path = write_page(self.laid, path, kind, dpi=dpi, title=title, about=self.about())
        except Exception as error:
            LOGGER.exception("Export of a figure failed")
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Export figure", str(error))
            return False
        QApplication.restoreOverrideCursor()
        dialog.remember()
        app_settings().setValue(EXPORT_FOLDER_KEY, str(path.parent))
        self.page.exported = {
            "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "file": path.name,
            "modified": {panel.key: self.context.modified(panel) for panel in self.page.panels()},
        }
        self._say_facts()
        self.keep()
        size = f"{self.laid.width:g} × {self.laid.height:.0f} mm" + (f", {dpi:g} dpi" if kind in ("TIFF", "PNG") else "")
        say_in_window(self, f"Exported {path.name}{in_folder(path, folder)} ({size}).")
        return True

    def about(self) -> str:
        """What the file says of where its panels come from."""
        lines = [f"{one.letter} {self.context.about(one.panel, self.contents.get(one.panel.key))}".strip() for one in self.laid.panels]
        return "\n".join(lines)

    def copy_figure(self, _preferred=None) -> bool:
        """⌘C: the page as a picture, for a slide."""
        if not self.laid.panels:
            return False
        self.look_again(at_once=True)
        dpi = min(600.0, max(300.0, 2000.0 / (self.laid.width / 25.4)))
        image = bitmap(self.laid, dpi)
        image.setText("Software", "athina")
        image.setText("Title", self.windowTitle())
        QApplication.clipboard().setImage(image)
        say_in_window(self, f"Copied the page ({image.width()} × {image.height()} px).")
        return True

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if self._timer.isActive():
            self.settle()
        self.view.end_editing()
        self._timer.stop()
        self.panel_list.close()
        super().closeEvent(event)
        self.closed.emit(self.figure_id)
