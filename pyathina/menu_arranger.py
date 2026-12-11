"""Arrange Menus… (Windows, Linux; the user's pick B of the mockups,
2026-12-11): the menu bar's two rows are covered by rows that show the menus
as tiles, and the Hidden shelf shows under them, with Reset and Done.

Menus do not open while arranging. A tile dragged along a row, to the other
row or onto the shelf lands where a gap opens for it; the place it left
closes. The top row takes a menu only while it fits the Browser; File, Edit,
Window and Help stay where they are (greyed). Done or Esc ends it, and the
main window shows and saves the arrangement (app_menu_arrangement).

Colours come from the palette, so arranging looks right in light and dark.
"""

from __future__ import annotations

from dataclasses import dataclass

from PyQt6.QtCore import QObject, QPoint, QPointF, QRectF, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QKeySequence, QPainter, QPalette, QPen, QShortcut
from PyQt6.QtWidgets import (
    QApplication,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QPushButton,
    QStyle,
    QWidget,
)

from pyathina.menu_arrangement import (
    FIXED_END,
    FIXED_START,
    HIDDEN,
    SECOND,
    TOP,
    MenuArrangement,
    top_row,
)

FIXED, MOVABLE, GAP = "fixed", "movable", "gap"
SHELF_LABEL = "Hidden:"
SHELF_HINT = "drag a menu here to hide it"


def mix(a: QColor, b: QColor, amount: float) -> QColor:
    return QColor(
        round(a.red() + (b.red() - a.red()) * amount),
        round(a.green() + (b.green() - a.green()) * amount),
        round(a.blue() + (b.blue() - a.blue()) * amount),
    )


class Colours:
    """Arranging's colours, from the main window's palette (under the
    subject row's style sheet a palette has other blues): its active
    colours, whether or not the window is in front."""

    def __init__(self, palette: QPalette) -> None:
        active = QPalette.ColorGroup.Active
        window = palette.color(active, QPalette.ColorRole.Window)
        highlight = palette.color(active, QPalette.ColorRole.Highlight)
        base = palette.color(active, QPalette.ColorRole.Base)
        self.text = palette.color(active, QPalette.ColorRole.WindowText)
        self.fixed = palette.color(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText)
        self.row = mix(window, highlight, 0.10)
        self.shelf = mix(window, highlight, 0.05)
        self.tile = base
        self.tile_edge = mix(base, highlight, 0.45)
        self.gap = mix(base, highlight, 0.18)
        self.accent = highlight


def tile_rect(rect: QRectF, metrics) -> QRectF:
    """A tile inside its place in a row: as high as its text and a margin,
    centred, whatever the menu bar's height."""
    height = min(rect.height() - 2, metrics.height() + 8)
    top = rect.top() + (rect.height() - height) / 2
    return QRectF(rect.left() + 1, top, rect.width() - 2, height)


@dataclass
class Drag:
    title: str
    press: QPoint  # where the button went down (global)
    offset: QPoint  # from the tile's top left to the pointer
    started: bool = False
    target: tuple[str, int] | None = None  # (row, index) where it would land


class TileRow(QWidget):
    """A row of tiles: each of the two menu rows, and the shelf's."""

    def __init__(self, arranger: MenuArranger, row: str, parent: QWidget) -> None:
        super().__init__(parent)
        self.arranger = arranger
        self.row = row
        self.setMouseTracking(True)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.PreventContextMenu)

    def start_x(self) -> int:
        return self.arranger.start_x

    def background(self, colours: Colours) -> QColor:
        return colours.row

    def tiles(self, gap: bool = True) -> list[tuple[str, str, QRectF]]:
        """(title, kind, rectangle) of each tile as drawn; without the gap
        when ``gap`` is False (where a dropped tile would go)."""
        x = self.start_x()
        tiles = []
        for title, kind in self.arranger.entries(self.row, gap=gap):
            width = self.arranger.title_width(title)
            tiles.append((title, kind, QRectF(x, 0, width, self.height())))
            x += width + self.arranger.spacing
        return tiles

    def tile_at(self, pos: QPointF) -> tuple[str, QRectF] | None:
        for title, kind, rect in self.tiles():
            if kind == MOVABLE and rect.contains(pos):
                return title, rect
        return None

    def insertion_index(self, x: float) -> int:
        """Where a tile dropped at ``x`` goes among this row's movable
        tiles."""
        return sum(
            1 for _title, kind, rect in self.tiles(gap=False)
            if kind == MOVABLE and rect.center().x() < x
        )

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        colours = Colours(self.arranger.window.palette())
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), self.background(colours))
        self.paint_more(painter, colours)
        for title, kind, rect in self.tiles():
            tile = tile_rect(rect, self.fontMetrics())
            if kind == GAP:
                painter.setPen(QPen(colours.accent, 1.5, Qt.PenStyle.DashLine))
                painter.setBrush(colours.gap)
                painter.drawRoundedRect(tile, 6, 6)
                continue
            if kind == MOVABLE:
                painter.setPen(QPen(colours.tile_edge, 1))
                painter.setBrush(colours.tile)
                painter.drawRoundedRect(tile, 6, 6)
            painter.setPen(colours.text if kind == MOVABLE else colours.fixed)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, title)
        painter.end()

    def paint_more(self, painter: QPainter, colours: Colours) -> None:
        """What a row draws besides its tiles (the shelf's words)."""

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        if event.button() != Qt.MouseButton.LeftButton:
            return
        hit = self.tile_at(event.position())
        if hit is not None:
            title, rect = hit
            offset = (event.position() - rect.topLeft()).toPoint()
            self.arranger.press(title, event.globalPosition().toPoint(), offset)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        if self.arranger.drag is not None:
            self.arranger.move_to(event.globalPosition().toPoint())
            return
        over_tile = self.tile_at(event.position()) is not None
        self.setCursor(
            Qt.CursorShape.OpenHandCursor if over_tile else Qt.CursorShape.ArrowCursor
        )

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        if event.button() == Qt.MouseButton.LeftButton and self.arranger.drag is not None:
            self.arranger.release(event.globalPosition().toPoint())


class MenuRow(TileRow):
    """One of the two menu rows, laid over its menu bar: beside it, not in
    it, so that the bar can be disabled meanwhile (no menu opens from the
    keyboard either) while the row takes the mouse."""

    def __init__(self, arranger: MenuArranger, row: str, bar) -> None:
        super().__init__(arranger, row, bar.parentWidget())
        self.bar = bar
        self.setFont(bar.font())


class ShelfTiles(TileRow):
    """The shelf's tiles: the hidden menus, after "Hidden:"."""

    def start_x(self) -> int:
        return self.arranger.start_x + self.fontMetrics().horizontalAdvance(SHELF_LABEL) + 14

    def background(self, colours: Colours) -> QColor:
        return colours.shelf

    def paint_more(self, painter: QPainter, colours: Colours) -> None:
        painter.setPen(colours.fixed)
        label = QRectF(self.arranger.start_x, 0, self.width(), self.height())
        painter.drawText(label, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, SHELF_LABEL)
        tiles = self.tiles()
        hint_x = (tiles[-1][2].right() + 18) if tiles else self.start_x()
        hint = QRectF(hint_x, 0, max(0.0, self.width() - hint_x), self.height())
        painter.drawText(hint, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, SHELF_HINT)


class HiddenShelf(QWidget):
    """The Hidden shelf, under the menu rows while arranging: the hidden
    menus, then Reset and Done."""

    def __init__(self, arranger: MenuArranger, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("menu_shelf")
        self.setAutoFillBackground(True)
        palette = self.palette()
        palette.setColor(QPalette.ColorRole.Window, Colours(arranger.window.palette()).shelf)
        self.setPalette(palette)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 2, 6, 2)
        layout.setSpacing(6)
        self.tiles = ShelfTiles(arranger, HIDDEN, self)
        self.tiles.setFont(arranger.window.menuBar().font())
        self.reset_button = QPushButton("Reset")
        self.reset_button.setToolTip("The menus as athina comes")
        self.reset_button.clicked.connect(arranger.reset)
        self.done_button = QPushButton("Done")
        self.done_button.setDefault(True)
        self.done_button.clicked.connect(arranger.finish)
        layout.addWidget(self.tiles, 1)
        layout.addWidget(self.reset_button)
        layout.addWidget(self.done_button)
        self.setMinimumHeight(arranger.window.menuBar().height())


class Ghost(QWidget):
    """The tile being dragged, under the pointer."""

    def __init__(self, arranger: MenuArranger, parent: QWidget) -> None:
        super().__init__(parent)
        self.arranger = arranger
        self.title = ""
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setFont(arranger.window.menuBar().font())
        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(14)
        shadow.setOffset(0, 3)
        shadow.setColor(QColor(0, 0, 0, 90))
        self.setGraphicsEffect(shadow)
        self.hide()

    def show_for(self, title: str, size: QSize) -> None:
        self.title = title
        self.resize(size)
        self.show()
        self.raise_()

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        colours = Colours(self.arranger.window.palette())
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        tile = tile_rect(QRectF(self.rect()), self.fontMetrics())
        painter.setPen(QPen(colours.accent, 2))
        painter.setBrush(colours.tile)
        painter.drawRoundedRect(tile, 6, 6)
        painter.setPen(colours.text)
        painter.drawText(QRectF(self.rect()), Qt.AlignmentFlag.AlignCenter, self.title)
        painter.end()


class MenuArranger(QObject):
    """Arranging the menus of a main window: its menu bar (the top row),
    its subject menu row (the second row) and the shelf. ``arrangement`` is
    changed by each drop; ``finished`` is sent by Done and Esc."""

    finished = pyqtSignal()

    def __init__(
        self,
        window,
        arrangement: MenuArrangement,
        default: MenuArrangement,
        handed_on: list[str] | None = None,
    ) -> None:
        super().__init__(window)
        self.window = window
        self.arrangement = arrangement
        self.default = default
        # Top-row menus on the second row only for lack of room (unless
        # the user drags them): they go back up at Done.
        self.handed_on: list[str] = list(handed_on or [])
        self.drag: Drag | None = None
        top_bar = window.menuBar()
        self.start_x = window.menu_bar_start(top_bar)
        self.spacing = top_bar.style().pixelMetric(
            QStyle.PixelMetric.PM_MenuBarItemSpacing, None, top_bar
        )
        self.top_row = MenuRow(self, TOP, top_bar)
        self.second_row = MenuRow(self, SECOND, window.subject_menu_bar)
        # Placed again once the layouts have settled (the shelf, the
        # second row's height).
        self._place_timer = QTimer(self)
        self._place_timer.setSingleShot(True)
        self._place_timer.setInterval(0)
        self._place_timer.timeout.connect(self.relayout)
        self.shelf = HiddenShelf(self, window.workspace)
        self.ghost = Ghost(self, window)
        self.escape = QShortcut(QKeySequence(Qt.Key.Key_Escape), window)
        self.escape.setContext(Qt.ShortcutContext.WindowShortcut)
        self.escape.activated.connect(self.finish)

    # ---------------------------------------------------------- lifetime
    def start(self) -> None:
        window = self.window
        # The second row shows while arranging, empty or not.
        window.subject_menu_bar.setMinimumHeight(window.menuBar().height())
        window.subject_menu_bar.show()
        for bar in (window.menuBar(), window.subject_menu_bar):
            bar.setEnabled(False)
        window.workspace.layout().insertWidget(0, self.shelf)
        self.shelf.show()
        for row in (self.top_row, self.second_row):
            row.show()
        self.relayout()
        self._place_timer.start()

    def relayout(self) -> None:
        """Cover the menu bars again (after a resize), and hand on what no
        longer fits in the top row."""
        while self.arrangement.top and not self.window.top_row_fits(
            top_row(self.arrangement.top)
        ):
            title = self.arrangement.top[-1]
            self.arrangement.move(title, SECOND, 0)
            self.handed_on.insert(0, title)
        for row in (self.top_row, self.second_row):
            row.setGeometry(row.bar.geometry())
            row.raise_()
        self.update_rows()

    def update_rows(self) -> None:
        for row in (self.top_row, self.second_row, self.shelf.tiles):
            row.update()

    def finish(self) -> None:
        self.finished.emit()

    def close(self) -> None:
        if self.drag is not None and self.drag.started:
            QApplication.restoreOverrideCursor()
        self.drag = None
        self.escape.setEnabled(False)
        window = self.window
        window.workspace.layout().removeWidget(self.shelf)
        for widget in (self.top_row, self.second_row, self.shelf, self.ghost):
            widget.hide()
            widget.deleteLater()
        self.escape.deleteLater()
        window.subject_menu_bar.setMinimumHeight(0)
        for bar in (window.menuBar(), window.subject_menu_bar):
            bar.setEnabled(True)
        self.deleteLater()

    def reset(self) -> None:
        self.arrangement = self.default.copy()
        self.handed_on = []
        self.relayout()

    # ------------------------------------------------------------- tiles
    def title_width(self, title: str) -> int:
        return self.window.menu_title_width(title)

    def entries(self, row: str, gap: bool = True) -> list[tuple[str, str]]:
        """(title, kind) of a row: the tile being dragged is lifted out, and
        a gap opens where it would land."""
        drag = self.drag if self.drag is not None and self.drag.started else None
        entries = [
            (title, MOVABLE)
            for title in self.arrangement.row(row)
            if drag is None or title != drag.title
        ]
        if gap and drag is not None and drag.target is not None and drag.target[0] == row:
            entries.insert(drag.target[1], (drag.title, GAP))
        if row == TOP:
            entries = (
                [(title, FIXED) for title in FIXED_START]
                + entries
                + [(title, FIXED) for title in FIXED_END]
            )
        return entries

    # -------------------------------------------------------------- drag
    def press(self, title: str, global_pos: QPoint, offset: QPoint) -> None:
        self.drag = Drag(title, global_pos, offset)

    def move_to(self, global_pos: QPoint) -> None:
        drag = self.drag
        if not drag.started:
            if (global_pos - drag.press).manhattanLength() < QApplication.startDragDistance():
                return
            drag.started = True
            QApplication.setOverrideCursor(Qt.CursorShape.ClosedHandCursor)
            self.ghost.show_for(
                drag.title, QSize(self.title_width(drag.title), self.top_row.height())
            )
        drag.target = self.target_at(global_pos)
        self.ghost.move(self.window.mapFromGlobal(global_pos) - drag.offset)
        self.update_rows()

    def release(self, global_pos: QPoint) -> None:
        drag = self.drag
        target = self.target_at(global_pos) if drag.started else None
        self.drag = None
        if drag.started:
            QApplication.restoreOverrideCursor()
            self.ghost.hide()
            if target is not None:
                self.arrangement.move(drag.title, *target)
                if drag.title in self.handed_on:  # placed by the user now
                    self.handed_on.remove(drag.title)
        self.update_rows()

    def target_at(self, global_pos: QPoint) -> tuple[str, int] | None:
        """(row, index) where the dragged tile would land at
        ``global_pos``: in the row nearest the pointer, at its place among
        that row's tiles; None where the top row has no room for it."""
        title = self.drag.title
        rows = ((TOP, self.top_row), (SECOND, self.second_row), (HIDDEN, self.shelf.tiles))

        def distance(widget: QWidget) -> int:
            top = widget.mapToGlobal(QPoint(0, 0)).y()
            bottom = top + widget.height() - 1
            y = global_pos.y()
            return 0 if top <= y <= bottom else min(abs(y - top), abs(y - bottom))

        row, widget = min(rows, key=lambda item: distance(item[1]))
        index = widget.insertion_index(widget.mapFromGlobal(global_pos).x())
        if row == TOP:
            movable = [name for name in self.arrangement.top if name != title]
            movable.insert(index, title)
            if not self.window.top_row_fits(top_row(movable)):
                return None
        return row, index
