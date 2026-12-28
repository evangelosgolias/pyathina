"""Open windows beside the window they belong to, in free screen space.

Rules used across athina:

* Image windows and tools tied to an image open beside their anchor (the
  Data Browser or the image), in the first free spot that does not cover
  another open athina window; if the screen is full, beside the anchor.
* Parameter dialogs open beside the window that asked for them
  (``DialogPlacementFilter``). Alerts and native file pickers keep their
  normal placement.
* Fixed panels (Import, Spaces, operations panels…) reopen where the user
  last left them, across sessions (``show_remembered``); the first time, or
  when that spot is off-screen, beside their anchor.
"""

from __future__ import annotations

from PyQt6.QtCore import (
    QByteArray,
    QEvent,
    QObject,
    QPoint,
    QRect,
    QSize,
    Qt,
    QTimer,
)
from PyQt6.QtWidgets import (
    QApplication,
    QColorDialog,
    QDialog,
    QFileDialog,
    QFontDialog,
    QMessageBox,
    QProgressDialog,
    QWidget,
)

from pyathina.qt_exit import install_application_event_filter
from pyathina.settings import app_settings

GEOMETRY_SETTINGS_PREFIX = "window_geometry"
GAP = 12
SCREEN_MARGIN = 12
PILE_STEP = 28  # about a title bar
_PLACED_PROPERTY = "_pyathina_placed"


def _alive(widget) -> bool:
    try:
        widget.isVisible()
    except RuntimeError:
        return False
    return True


def visible_window_frames(exclude=()) -> list[QRect]:
    """Frames of visible athina top-level windows (not menus or tips)."""
    excluded = {id(widget) for widget in exclude if widget is not None}
    frames = []
    for widget in QApplication.topLevelWidgets():
        if id(widget) in excluded or not _alive(widget):
            continue
        if not widget.isVisible() or not widget.isWindow():
            continue
        kind = widget.windowType()
        if kind not in {
            Qt.WindowType.Window,
            Qt.WindowType.Dialog,
            Qt.WindowType.Tool,
        }:
            continue
        frame = widget.frameGeometry()
        if frame.width() > 1 and frame.height() > 1:
            frames.append(frame)
    return frames


def _available_for(anchor: QWidget | None, window: QWidget) -> QRect | None:
    screen = None
    if anchor is not None and _alive(anchor):
        screen = anchor.screen()
    screen = screen or window.screen() or QApplication.primaryScreen()
    if screen is None:
        return None
    return screen.availableGeometry().adjusted(
        SCREEN_MARGIN, SCREEN_MARGIN, -SCREEN_MARGIN, -SCREEN_MARGIN
    )


def _frame_size(window: QWidget, anchor: QWidget | None) -> QSize:
    """Expected frame size, including the title bar, before first show."""
    size = window.size()
    if window.isVisible():
        return window.frameGeometry().size()
    decoration = QSize(0, 0)
    if anchor is not None and _alive(anchor) and anchor.isVisible():
        # (Some windows keep the record of an area as their .geometry.)
        decoration = anchor.frameGeometry().size() - QWidget.geometry(anchor).size()
    return QSize(
        size.width() + max(0, decoration.width()),
        size.height() + max(0, decoration.height()),
    )


def _beside(base: QRect, size: QSize) -> list[QRect]:
    """Right, left, below and above ``base`` (top/left aligned)."""
    return [
        QRect(QPoint(base.right() + GAP, base.top()), size),
        QRect(QPoint(base.left() - GAP - size.width(), base.top()), size),
        QRect(QPoint(base.left(), base.bottom() + GAP), size),
        QRect(QPoint(base.left(), base.top() - GAP - size.height()), size),
    ]


def _clamped(rect: QRect, available: QRect) -> QRect:
    width = min(rect.width(), available.width())
    height = min(rect.height(), available.height())
    left = min(max(rect.left(), available.left()), available.right() - width + 1)
    top = min(max(rect.top(), available.top()), available.bottom() - height + 1)
    return QRect(left, top, width, height)


def free_rect_near(
    anchor: QRect,
    size: QSize,
    available: QRect,
    occupied: list[QRect],
) -> QRect:
    """First spot for ``size`` beside ``anchor`` (or beside other windows)
    that fits on screen without covering any occupied frame."""
    blockers = [anchor, *occupied]
    bases = [anchor] + sorted(
        occupied,
        key=lambda frame: (frame.center() - anchor.center()).manhattanLength(),
    )
    for base in bases:
        for candidate in _beside(base, size):
            if not available.contains(candidate):
                continue
            if any(candidate.intersects(frame) for frame in blockers):
                continue
            return candidate
    # The screen is full: stay beside the anchor without covering it.
    for candidate in _beside(anchor, size):
        if available.contains(candidate):
            return candidate
    for candidate in _beside(anchor, size):
        clamped = _clamped(candidate, available)
        if not clamped.intersects(anchor):
            return clamped
    offset = QRect(anchor.topLeft() + QPoint(32, 32), size)
    return _clamped(offset, available)


def _instead_of_a_closed_one(window: QWidget) -> QWidget | None:
    """The anchor in place of one that is closed (the Data Browser, on the
    Mac: every image opened in the middle of the screen, on the one before):
    the window in front, else another open one."""
    open_ones = [
        widget for widget in QApplication.topLevelWidgets()
        if _alive(widget) and widget is not window and widget.isVisible()
        and not widget.isMinimized() and not widget.isModal()
        and widget.windowType() == Qt.WindowType.Window
    ]
    front = QApplication.activeWindow()
    if front in open_ones:
        return front
    return min(open_ones, key=lambda widget: (widget.y(), widget.x()), default=None)


def place_beside(window: QWidget, anchor: QWidget | None) -> None:
    """Move ``window`` into a free spot beside ``anchor`` (before showing)."""
    if anchor is not None and (not _alive(anchor) or not anchor.isVisible()):
        anchor = _instead_of_a_closed_one(window)
    available = _available_for(anchor, window)
    if available is None or available.isEmpty():
        return
    size = _frame_size(window, anchor)
    if size.width() > available.width() or size.height() > available.height():
        decoration = size - window.size()
        window.resize(
            min(window.width(), available.width() - max(0, decoration.width())),
            min(window.height(), available.height() - max(0, decoration.height())),
        )
        size = _frame_size(window, anchor)
    occupied = visible_window_frames(exclude=(window, anchor))
    if anchor is None:
        rect = _clamped(
            QRect(available.center() - QPoint(size.width() // 2, size.height() // 2), size),
            available,
        )
    else:
        rect = free_rect_near(anchor.frameGeometry(), size, available, occupied)
    window.move(rect.topLeft())
    window.setProperty(_PLACED_PROPERTY, True)
    if not window.isVisible():
        _KeepOnScreenAfterShow(window, available)


class _KeepOnScreenAfterShow(QObject):
    """Once shown (title bar known), nudge the frame fully onto the screen."""

    def __init__(self, window: QWidget, available: QRect) -> None:
        super().__init__(window)
        self.window = window
        self.available = QRect(available)
        self.stopped = False
        window.installEventFilter(self)

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 (Qt API)
        if watched is self.window and event.type() == QEvent.Type.Show:
            self.window.removeEventFilter(self)
            # Once now, and again when the title bar size is known.
            self._nudge(final=False)
            QTimer.singleShot(0, self._nudge)
        return False

    def stop(self) -> None:
        self.stopped = True
        self.window.removeEventFilter(self)
        self.deleteLater()

    def _nudge(self, final: bool = True) -> None:
        if self.stopped or not _alive(self.window):
            return
        frame = self.window.frameGeometry()
        target = _clamped(frame, self.available)
        if target.size() != frame.size():
            decoration = frame.size() - self.window.size()
            self.window.resize(target.size() - decoration)
        if target.topLeft() != frame.topLeft():
            self.window.move(target.topLeft())
        if final:
            self.deleteLater()


def place_over(window: QWidget, source: QWidget) -> None:
    """Put a window made from ``source`` a little beside it, as the next sheet
    of a pile, in full on the screen and not right over another one."""
    stays_where_it_is_put(window)
    zoomed = Qt.WindowState.WindowMaximized | Qt.WindowState.WindowFullScreen
    if window.windowState() & zoomed:
        window.setWindowState(window.windowState() & ~zoomed)
    available, size = _available_for(source, window), window.frameGeometry().size()
    start, taken = source.frameGeometry().topLeft(), {frame.topLeft() for frame in visible_window_frames((window,))}
    ways = (QPoint(1, 1), QPoint(-1, 1), QPoint(1, -1), QPoint(-1, -1))
    places = [start + way * step * PILE_STEP for step in range(1, 12) for way in ways]
    free = [place for place in places if place not in taken]
    window.move(next((place for place in free if available is None or available.contains(QRect(place, size))), free[0]))


def stays_where_it_is_put(window: QWidget) -> None:
    """``window`` gets a place of its own now, as an experiment kept it: the
    nudge due after :func:`place_beside` moved it onto the screen of the Data
    Browser, from another monitor too."""
    for keeper in window.findChildren(_KeepOnScreenAfterShow):
        keeper.stop()


def fit_on_screen(window: QWidget) -> None:
    """Once shown, ``window`` is no larger than its screen has room for, and
    all of it on the screen; one that fits stays as it is."""
    screen = window.screen() or QApplication.primaryScreen()
    if screen is not None:
        _KeepOnScreenAfterShow(window, screen.availableGeometry())


# ------------------------------------------------------------- remembered


def _settings_key(key: str) -> str:
    return f"{GEOMETRY_SETTINGS_PREFIX}/{key}"


class _GeometryMemory(QObject):
    """Save a window's geometry whenever it is hidden or closed."""

    def __init__(self, window: QWidget, key: str) -> None:
        super().__init__(window)
        self.window = window
        self.key = key
        window.installEventFilter(self)

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 (Qt API)
        if watched is self.window and event.type() in {
            QEvent.Type.Hide,
            QEvent.Type.Close,
        }:
            save_geometry(self.window, self.key)
        return False


def save_geometry(window: QWidget, key: str) -> None:
    try:
        data = bytes(window.saveGeometry().toHex()).decode("ascii")
    except RuntimeError:
        return
    settings = app_settings()
    settings.setValue(_settings_key(key), data)


def restore_geometry(window: QWidget, key: str) -> bool:
    """Restore a remembered geometry if it is still on a screen."""
    raw = app_settings().value(_settings_key(key), "")
    if not isinstance(raw, str) or not raw:
        return False
    if not window.restoreGeometry(QByteArray.fromHex(raw.encode("ascii", "replace"))):
        return False
    # A panel left zoomed (Window > Zoom, a double-click on its title bar)
    # comes back at its own size: restored zoomed, it covered the screen at
    # every start.
    zoomed = Qt.WindowState.WindowMaximized | Qt.WindowState.WindowFullScreen
    if window.windowState() & zoomed:
        window.setWindowState(window.windowState() & ~zoomed)
    frame = window.frameGeometry()
    return any(
        screen.availableGeometry().intersects(frame)
        for screen in QApplication.screens()
    )


def remember_geometry(window: QWidget, key: str) -> None:
    """Start remembering where the user leaves ``window`` (idempotent)."""
    if window.property("_pyathina_geometry_key") == key:
        return
    window.setProperty("_pyathina_geometry_key", key)
    _GeometryMemory(window, key)


def show_remembered(
    window: QWidget,
    key: str,
    anchor: QWidget | None = None,
    *,
    activate: bool = False,
) -> None:
    """Show a fixed panel where it was last left (else beside ``anchor``)."""
    remember_geometry(window, key)
    if not window.isVisible():
        if not restore_geometry(window, key):
            place_beside(window, anchor)
    window.show()
    window.raise_()
    if activate:
        window.activateWindow()


# ---------------------------------------------------------------- dialogs


class DialogPlacementFilter(QObject):
    """Open parameter dialogs beside the window that asked for them."""

    EXCLUDED = (
        QMessageBox,
        QFileDialog,
        QColorDialog,
        QFontDialog,
        QProgressDialog,
    )

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 (Qt API)
        if (
            event.type() == QEvent.Type.Show
            and isinstance(watched, QDialog)
            and watched.isWindow()
            and not isinstance(watched, self.EXCLUDED)
            and not watched.property(_PLACED_PROPERTY)
            and not watched.property("_pyathina_geometry_key")
        ):
            parent = watched.parentWidget()
            anchor = parent.window() if parent is not None else None
            anchor = anchor or QApplication.activeWindow()
            if anchor is not None and anchor is not watched:
                place_beside(watched, anchor)
            watched.setProperty(_PLACED_PROPERTY, True)
        return False


_dialog_filter: DialogPlacementFilter | None = None


def install_dialog_placement(app: QApplication | None = None) -> None:
    """Install the dialog placement filter once per application."""
    global _dialog_filter
    app = app or QApplication.instance()
    if app is None or _dialog_filter is not None:
        return
    _dialog_filter = DialogPlacementFilter(app)
    install_application_event_filter(_dialog_filter, app)
