"""Igor-style mouse handling for images and graphs.

The marquee is a temporary selection with no side effects; things only
happen when you pick an item from its menu.

* Drag on empty plot space draws the marquee (dashed rectangle). Drag inside
  it to move it; click outside it to remove it.
* Click inside the marquee: Expand / Shrink (also horizontal or vertical
  only), Autoscale, Previous view, and any operations added with
  :meth:`MarqueeController.add_action`.
* Double-click on empty space autoscales; right-click adds Autoscale and
  Previous view at the top of the plot menu.
* Option/Alt-drag (or middle-drag) pans.
* ⌘A autoscales the plot under the mouse (or the last one used in the
  active window); ⌘Z returns to the previous view, or takes back a curve that
  was moved after it (:meth:`MarqueeController.push_step`).

Items that handle the mouse themselves (ROIs, cursors, handles, markings)
keep doing so: the marquee only uses drags and clicks the view box would
otherwise receive. Text fields keep their normal ⌘A / ⌘Z.
"""

from __future__ import annotations

import time
import weakref
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass

import pyqtgraph as pg
from PyQt6.QtCore import QEvent, QObject, QPointF, QRectF, Qt
from PyQt6.QtGui import QAction, QColor, QPen
from PyQt6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QGraphicsRectItem,
    QLineEdit,
    QMenu,
    QPlainTextEdit,
    QTextEdit,
)

from pyathina.qt_exit import install_application_event_filter

HISTORY_DEPTH = 50
# Wheel zooms closer together than this count as one step of history.
WHEEL_HISTORY_GAP_S = 0.8

MarqueeCallback = Callable[[QRectF], None]


@dataclass(frozen=True)
class Step:
    """Of the history, when it is no view: its name in the menus and what takes
    it back."""

    name: str
    undo: Callable[[], None]


def _rect_pen(color: str, dashed: bool) -> QPen:
    pen = QPen(QColor(color))
    pen.setCosmetic(True)
    pen.setWidthF(1.2)
    if dashed:
        pen.setStyle(Qt.PenStyle.CustomDashLine)
        pen.setDashPattern([4.0, 4.0])
    return pen


class MarqueeController(QObject):
    """Marquee, marquee menu, view history and panning for one view box."""

    def __init__(
        self,
        widget,
        view_box: pg.ViewBox,
        *,
        autoscale: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(widget)
        self.widget = widget
        self.view_box = view_box
        self._autoscale = autoscale
        # Views over this one that share its x axis and go along in y
        # (:mod:`pyathina.right_axis`).
        self.beside: list[pg.ViewBox] = []
        self._history: list[tuple[list[float], ...] | Step] = []  # the range of x, and each one of y
        self._last_wheel = 0.0
        self._marquee: QRectF | None = None
        self._drag_mode: str | None = None  # "draw", "move" or "pan"
        self._drag_origin = QPointF()
        self._drag_rect = QRectF()
        # (text, callback, enabled, submenu, keep_marquee)
        self._actions: list[tuple] = []
        self.last_used = 0.0
        # Return True while another click tool owns left clicks (for
        # example click-to-drift): the marquee menu then stays closed.
        self.menu_blocked: Callable[[], bool] | None = None
        # (command, run) -> bool: lets the owner take ⌘A ("autoscale"),
        # ⌘Z ("back") and ⇧⌘Z ("redo") first, for example while the
        # drawing tools are open. Returns whether it takes the command;
        # it runs it only when ``run`` is True.
        self.shortcut_handler: Callable[[str, bool], bool] | None = None

        # White solid under black dashes: visible on dark and light data.
        self._items = [QGraphicsRectItem(), QGraphicsRectItem()]
        self._items[0].setPen(_rect_pen("#ffffff", dashed=False))
        self._items[1].setPen(_rect_pen("#000000", dashed=True))
        for item in self._items:
            item.setZValue(1e6)
            item.hide()
            view_box.addItem(item, ignoreBounds=True)

        self._view_drag = view_box.mouseDragEvent
        self._view_click = view_box.mouseClickEvent
        self._view_wheel = view_box.wheelEvent
        view_box.mouseDragEvent = self._mouse_drag
        view_box.mouseClickEvent = self._mouse_click
        view_box.wheelEvent = self._wheel
        self._extend_plot_menu()
        _dispatcher().register(self)

    # ------------------------------------------------------------ marquee
    def add_action(
        self,
        text: str,
        callback: MarqueeCallback,
        *,
        first: bool = False,
        enabled: Callable[[], bool] | None = None,
        submenu: str | None = None,
        keep_marquee: bool = False,
    ) -> None:
        """Add an operation to the marquee menu (after the zoom items).

        The callback receives the marquee rectangle in data coordinates.
        ``enabled`` greys the item out when it returns False; ``submenu``
        groups items under one sub-menu; ``keep_marquee`` leaves the marquee
        in place after the operation.
        """
        entry = (str(text), callback, enabled, submenu, bool(keep_marquee))
        if first:
            self._actions.insert(0, entry)
        else:
            self._actions.append(entry)

    def action_texts(self) -> list[str]:
        return [entry[0] for entry in self._actions]

    def show_menu(self, screen_pos) -> None:
        self.build_menu().exec(screen_pos)

    def marquee(self) -> QRectF | None:
        return QRectF(self._marquee) if self._marquee is not None else None

    def set_marquee(self, rect: QRectF | None) -> None:
        self._marquee = rect.normalized() if rect is not None else None
        for item in self._items:
            if self._marquee is None:
                item.hide()
            else:
                item.setRect(self._marquee)
                item.show()

    def clear_marquee(self) -> None:
        self.set_marquee(None)

    # -------------------------------------------------------------- views
    def push_history(self) -> None:
        """Remember the current view for Previous view / ⌘Z."""
        ranges = [*self.view_box.viewRange(), *(view.viewRange()[1] for view in self.beside)]
        state = tuple([float(v) for v in one] for one in ranges)
        if self._history and self._history[-1] == state:
            return
        self._history.append(state)
        del self._history[:-HISTORY_DEPTH]

    def push_step(self, name: str, undo: Callable[[], None]) -> None:
        """A change of the graph for Previous view / ⌘Z to take back."""
        self._history.append(Step(name, undo))
        del self._history[:-HISTORY_DEPTH]

    def last_step(self) -> str:
        """What ⌘Z takes back, for the menus."""
        last = self.history_mark()
        return last.name if isinstance(last, Step) else "View Change"

    def has_history(self) -> bool:
        return bool(self._history)

    def history_mark(self):
        """Where the view history stands (the view ⌘Z would go back to):
        an owner compares it later to tell whether the view changed after
        a step of its own."""
        return self._history[-1] if self._history else None

    def remap(self, map_x, map_y) -> None:
        """New x and y coordinates on the same pixels (Set scaling): the
        marquee and the views to go back to stay on theirs."""
        self._history = [
            one if isinstance(one, Step) else tuple(
                sorted(map(map_x if number == 0 else map_y, ends)) for number, ends in enumerate(one)
            )
            for one in self._history
        ]
        rect = self._marquee
        if rect is not None:
            self.set_marquee(QRectF(
                QPointF(map_x(rect.left()), map_y(rect.top())),
                QPointF(map_x(rect.right()), map_y(rect.bottom())),
            ))

    def autoscale(self) -> None:
        self.push_history()
        self.clear_marquee()
        if self._autoscale is not None:
            self._autoscale()
        else:
            self.view_box.enableAutoRange(x=True, y=True)
            self.view_box.autoRange()

    def previous_view(self) -> bool:
        """Go back to the view before the last zoom, pan or autoscale."""
        if not self._history:
            return False
        last = self._history.pop()
        if isinstance(last, Step):
            last.undo()
            return True
        x_range, y_range, *others = last
        self.clear_marquee()
        self.view_box.enableAutoRange(x=False, y=False)
        self.view_box.setRange(xRange=x_range, yRange=y_range, padding=0.0)
        for view, ends in zip(self.beside, others):
            view.enableAutoRange(y=False)
            view.setYRange(*ends, padding=0.0)
        return True

    @contextmanager
    def _taking_along(self):
        """What is done to y meanwhile is done to the other views, too: the
        same part of their height."""
        before, others = self.view_box.viewRange()[1], [view.viewRange()[1] for view in self.beside]
        yield
        after, height = self.view_box.viewRange()[1], before[1] - before[0]
        if after == before or not height:
            return
        low, high = ((end - before[0]) / height for end in after)
        for view, (first, last) in zip(self.beside, others):
            if view.isVisible():
                parts = (1.0 - high, 1.0 - low) if view.yInverted() != self.view_box.yInverted() else (low, high)
                view.enableAutoRange(y=False)
                view.setYRange(*(first + part * (last - first) for part in parts), padding=0.0)

    def expand(self, horizontal: bool = True, vertical: bool = True) -> None:
        """Zoom into the marquee."""
        rect = self._marquee
        if rect is None:
            return
        self.push_history()
        self.view_box.enableAutoRange(x=False, y=False)
        kwargs = {"padding": 0.0}
        if horizontal:
            kwargs["xRange"] = (rect.left(), rect.right())
        if vertical:
            kwargs["yRange"] = (rect.top(), rect.bottom())
        with self._taking_along():
            self.view_box.setRange(**kwargs)
        self.clear_marquee()

    def shrink(self, horizontal: bool = True, vertical: bool = True) -> None:
        """Zoom out so the current view fits into the marquee."""
        rect = self._marquee
        if rect is None or rect.width() <= 0 or rect.height() <= 0:
            return
        self.push_history()
        (x0, x1), (y0, y1) = self.view_box.viewRange()
        kwargs = {"padding": 0.0}
        if horizontal:
            scale = (x1 - x0) / rect.width()
            left = x0 - (rect.left() - x0) * scale
            kwargs["xRange"] = (left, left + (x1 - x0) * scale)
        if vertical:
            scale = (y1 - y0) / rect.height()
            low = y0 - (rect.top() - y0) * scale
            kwargs["yRange"] = (low, low + (y1 - y0) * scale)
        self.view_box.enableAutoRange(x=False, y=False)
        with self._taking_along():
            self.view_box.setRange(**kwargs)
        self.clear_marquee()

    # -------------------------------------------------------------- menus
    def build_menu(self) -> QMenu:
        """The menu shown when clicking inside the marquee."""
        menu = QMenu(self.widget)
        entries = [
            ("Expand", lambda: self.expand()),
            ("Horiz Expand", lambda: self.expand(vertical=False)),
            ("Vert Expand", lambda: self.expand(horizontal=False)),
            ("Shrink", lambda: self.shrink()),
            ("Horiz Shrink", lambda: self.shrink(vertical=False)),
            ("Vert Shrink", lambda: self.shrink(horizontal=False)),
            (None, None),
            ("Autoscale", self.autoscale),
            ("Previous view", self.previous_view),
        ]
        for text, callback in entries:
            if text is None:
                menu.addSeparator()
                continue
            action = QAction(text, menu)
            action.triggered.connect(callback)
            if text == "Previous view":
                self._show_last_step(action)
            menu.addAction(action)
        if self._actions:
            menu.addSeparator()
        submenus: dict[str, QMenu] = {}
        for text, callback, enabled, submenu, keep in self._actions:
            target = menu
            if submenu:
                target = submenus.get(submenu)
                if target is None:
                    target = menu.addMenu(submenu)
                    submenus[submenu] = target
            action = QAction(text, target)
            action.triggered.connect(
                lambda _checked=False, cb=callback, keep=keep: self._run_action(cb, keep)
            )
            if enabled is not None:
                action.setEnabled(bool(enabled()))
            target.addAction(action)
        return menu

    def _run_action(self, callback: MarqueeCallback, keep: bool = False) -> None:
        rect = self.marquee()
        if not keep:
            self.clear_marquee()
        if rect is not None:
            callback(rect)

    def _extend_plot_menu(self) -> None:
        """Put Autoscale and Previous view at the top of the right-click menu."""
        menu = getattr(self.view_box, "menu", None)
        if menu is None:
            return
        first = menu.actions()[0] if menu.actions() else None
        self._menu_autoscale = QAction("Autoscale", menu)
        self._menu_autoscale.triggered.connect(self.autoscale)
        self._menu_previous = QAction("Previous view", menu)
        self._menu_previous.triggered.connect(self.previous_view)
        menu.insertAction(first, self._menu_autoscale)
        menu.insertAction(first, self._menu_previous)
        # One line between our commands and pyqtgraph's built-in items.
        self._menu_separator = menu.insertSeparator(first)
        menu.aboutToShow.connect(lambda: self._show_last_step(self._menu_previous))

    def _show_last_step(self, action: QAction) -> None:
        last = self.history_mark()
        action.setText(f"Undo {last.name}" if isinstance(last, Step) else "Previous view")
        action.setEnabled(last is not None)

    def add_context_action(
        self, text: str, callback, *, enabled=None, update=None
    ) -> QAction | None:
        """Add an athina command to the right-click menu, with the others
        above the line that separates them from pyqtgraph's items.

        ``update(action)`` runs each time the menu opens, to set the
        action's text, shortcut hint or state then.
        """
        menu = getattr(self.view_box, "menu", None)
        if menu is None:
            return None
        action = QAction(str(text), menu)
        action.triggered.connect(lambda _checked=False: callback())
        menu.insertAction(getattr(self, "_menu_separator", None), action)
        if enabled is not None:
            menu.aboutToShow.connect(lambda: action.setEnabled(bool(enabled())))
        if update is not None:
            menu.aboutToShow.connect(lambda: update(action))
        return action

    def add_context_separator(self) -> None:
        """A line between groups of athina commands in the right-click
        menu."""
        menu = getattr(self.view_box, "menu", None)
        if menu is not None:
            menu.insertSeparator(getattr(self, "_menu_separator", None))

    # ------------------------------------------------------- mouse hooks
    def _mark_used(self) -> None:
        self.last_used = time.monotonic()

    def _mouse_drag(self, event, axis=None) -> None:
        self._mark_used()
        button = event.button()
        panning = button == Qt.MouseButton.LeftButton and bool(
            event.modifiers() & Qt.KeyboardModifier.AltModifier
        )
        if axis is not None or button != Qt.MouseButton.LeftButton or panning:
            if event.isStart():
                self.push_history()
            if panning:
                self._pan(event)
                return
            if axis is None:
                with self._taking_along():
                    self._view_drag(event, axis)
            else:
                self._view_drag(event, axis)
            return
        event.accept()
        start = self.view_box.mapToView(event.buttonDownPos())
        current = self.view_box.mapToView(event.pos())
        if event.isStart():
            if self._marquee is not None and self._marquee.contains(start):
                self._drag_mode = "move"
                self._drag_rect = QRectF(self._marquee)
            else:
                self._drag_mode = "draw"
            self._drag_origin = start
        if self._drag_mode == "move":
            self.set_marquee(self._drag_rect.translated(current - self._drag_origin))
        else:
            self.set_marquee(QRectF(start, current))
        if event.isFinish():
            self._drag_mode = None
            if self._marquee is not None and (
                self._marquee.width() == 0 or self._marquee.height() == 0
            ):
                self.clear_marquee()

    def _pan(self, event) -> None:
        event.accept()
        shift = self.view_box.mapToView(event.lastPos()) - self.view_box.mapToView(
            event.pos()
        )
        self.view_box.enableAutoRange(x=False, y=False)
        with self._taking_along():
            self.view_box.translateBy(x=shift.x(), y=shift.y())

    def _mouse_click(self, event) -> None:
        self._mark_used()
        if event.button() == Qt.MouseButton.LeftButton:
            blocked = self.menu_blocked is not None and self.menu_blocked()
            point = self.view_box.mapToView(event.pos())
            inside = self._marquee is not None and self._marquee.contains(point)
            if inside and not blocked:
                event.accept()
                self.show_menu(event.screenPos().toPoint())
                return
            if self._marquee is not None:
                self.clear_marquee()
            elif _is_double(event) and not blocked:
                event.accept()
                self.autoscale()
                return
        self._view_click(event)

    def _wheel(self, event, axis=None) -> None:
        self.wheel_begins()
        if axis is None:
            with self._taking_along():
                self._view_wheel(event, axis)
        else:
            self._view_wheel(event, axis)

    def wheel_begins(self) -> None:
        """Remember the view, once for turns that follow each other."""
        self._mark_used()
        now = time.monotonic()
        if now - self._last_wheel > WHEEL_HISTORY_GAP_S:
            self.push_history()
        self._last_wheel = now


def _is_double(event) -> bool:
    double = getattr(event, "double", None)
    return bool(double()) if callable(double) else False


class _ShortcutDispatcher(QObject):
    """Route ⌘A / ⌘Z to the plot under the mouse in the active window."""

    def __init__(self) -> None:
        super().__init__()
        self._controllers: list[weakref.ref] = []
        install_application_event_filter(self)

    def register(self, controller: MarqueeController) -> None:
        self._controllers.append(weakref.ref(controller))

    def _alive(self) -> list[MarqueeController]:
        alive = []
        for reference in list(self._controllers):
            controller = reference()
            try:
                if controller is None:
                    raise RuntimeError
                controller.widget.isVisible()
            except RuntimeError:
                self._controllers.remove(reference)
                continue
            alive.append(controller)
        return alive

    def controller_for_active_window(self) -> MarqueeController | None:
        return self.controller_for_window(QApplication.activeWindow())

    def controller_for_window(self, window) -> MarqueeController | None:
        """The plot of ``window`` that ⌘A and ⌘Z act on: the one under the
        mouse, else the one used last."""
        if window is None:
            return None
        candidates = [
            controller
            for controller in self._alive()
            if controller.widget.isVisible() and controller.widget.window() is window
        ]
        if not candidates:
            return None
        for controller in candidates:
            if controller.widget.underMouse():
                return controller
        return max(candidates, key=lambda controller: controller.last_used)

    @staticmethod
    def _command(event) -> str | None:
        modifiers = event.modifiers() & (
            Qt.KeyboardModifier.ControlModifier
            | Qt.KeyboardModifier.ShiftModifier
            | Qt.KeyboardModifier.AltModifier
            | Qt.KeyboardModifier.MetaModifier
        )
        key = event.key()
        if modifiers == (
            Qt.KeyboardModifier.ControlModifier
            | Qt.KeyboardModifier.ShiftModifier
        ):
            return "redo" if key == Qt.Key.Key_Z else None
        if modifiers != Qt.KeyboardModifier.ControlModifier:
            return None
        return {Qt.Key.Key_A: "autoscale", Qt.Key.Key_Z: "back"}.get(
            Qt.Key(key)
        )

    @staticmethod
    def _typing() -> bool:
        focus = QApplication.focusWidget()
        if isinstance(focus, QComboBox):
            return focus.isEditable()
        return isinstance(
            focus, (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox)
        )

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 (Qt API)
        if event.type() not in {QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress}:
            return False
        if not watched.isWidgetType():
            return False
        command = self._command(event)
        if command is None or self._typing():
            return False
        controller = self.controller_for_active_window()
        if controller is None:
            return False
        handler = controller.shortcut_handler
        running = event.type() == QEvent.Type.KeyPress
        if handler is not None and handler(command, False):
            if running:
                handler(command, True)
            event.accept()
            return True
        if command == "redo":
            return False  # ⇧⌘Z only means something to an owner's handler
        if event.type() == QEvent.Type.ShortcutOverride:
            # Take the key from any menu shortcut in this window.
            event.accept()
            return True
        if command == "autoscale":
            controller.autoscale()
        else:
            controller.previous_view()
        event.accept()
        return True


_dispatcher_instance: _ShortcutDispatcher | None = None


def _dispatcher() -> _ShortcutDispatcher:
    global _dispatcher_instance
    if _dispatcher_instance is None:
        _dispatcher_instance = _ShortcutDispatcher()
    return _dispatcher_instance


def controller_for_window(window) -> MarqueeController | None:
    """The view history ⌘Z steps back through in ``window``, if it has a
    plot with one (images and graphs)."""
    if _dispatcher_instance is None:
        return None
    return _dispatcher_instance.controller_for_window(window)


def install_marquee(widget, view_box=None, *, autoscale=None) -> MarqueeController:
    """Give a pyqtgraph widget the marquee, its menu, view history and pan."""
    if view_box is None:
        view_box = widget.getViewBox()
    return MarqueeController(widget, view_box, autoscale=autoscale)
