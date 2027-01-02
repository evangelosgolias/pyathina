"""The mouse and the keys on cursors A to D and their strip, on images and on
graphs."""

from __future__ import annotations

from unittest.mock import patch

from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt6.QtGui import QMouseEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMenu

from pyathina.ui_features import ToastLabel

LEFT, RIGHT = Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton
NO_KEY, SHIFT = Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.ShiftModifier


class CursorHands:
    """For a test case with ``app``, ``cursors`` (the group) and ``viewer``
    (the graphics view they are on)."""

    def settle(self) -> None:
        for _ in range(4):
            self.app.processEvents()

    def at(self, x: float, y: float) -> QPoint:
        """Where a place of the axes is in the viewport."""
        return self.viewer.mapFromScene(self.cursors.view_box.mapViewToScene(QPointF(x, y)))

    def move(self, widget, place: QPoint, held=Qt.MouseButton.NoButton, keys=NO_KEY) -> None:
        """(QTest.mouseMove only moves the pointer, which the offscreen screen
        does not have.)"""
        everywhere = QPointF(widget.mapToGlobal(place))
        QApplication.sendEvent(widget, QMouseEvent(
            QEvent.Type.MouseMove, QPointF(place), everywhere, Qt.MouseButton.NoButton, held, keys,
        ))

    def drag_on(self, widget, *places: QPoint, keys=NO_KEY, then=None, release: bool = True) -> None:
        """From the first place over the others to the last, with ``keys``
        held as the button goes down and ``then`` (the same) after it."""
        start = places[0]
        self.move(widget, start, keys=keys)
        QTest.mousePress(widget, LEFT, keys, start)
        keys = keys if then is None else then
        for end in places[1:]:
            for step in range(1, 9):
                self.move(widget, start + (end - start) * step / 8, LEFT, keys)
            start = end
        if release:
            everywhere = QPointF(widget.mapToGlobal(start))
            QApplication.sendEvent(widget, QMouseEvent(
                QEvent.Type.MouseButtonRelease, QPointF(start), everywhere, LEFT, Qt.MouseButton.NoButton, keys,
            ))
        self.settle()

    def drag(self, *places: QPoint, **how) -> None:
        # pyqtgraph leaves out moves that follow each other in a few ms.
        with patch.object(self.viewer.scene(), "_moveEventIsAllowed", return_value=True):
            self.drag_on(self.viewer.viewport(), *places, **how)

    def drag_letter(self, letter: str, end: QPoint) -> None:
        badge = self.cursors.strip.letters[letter]
        goal = badge.mapFromGlobal(self.viewer.viewport().mapToGlobal(end))
        self.drag_on(badge, badge.rect().center(), goal)

    def type_in(self, letter: str, axis: str, text: str) -> None:
        field = self.cursors.strip.rows[letter].fields[axis]
        QTest.mouseClick(field, LEFT)
        field.selectAll()
        QTest.keyClicks(field, text)
        QTest.keyClick(field, Qt.Key.Key_Return)
        self.settle()

    def said(self) -> str:
        toast = self.viewer.findChild(ToastLabel)
        return toast.accessibleDescription() if toast is not None else ""

    def right_click(self, place: QPoint) -> list[str] | None:
        """The entries of the cursors' menu, None when another one opens."""
        opened = []
        with patch.object(
            QMenu, "exec", lambda menu, *_args: opened.append([action.text() for action in menu.actions()])
        ):
            port = self.viewer.viewport()
            self.move(port, place)
            QTest.mouseClick(port, RIGHT, pos=place)
            self.settle()
        return opened[0] if opened else None

    def choose(self, pair: str, *path: str) -> None:
        """An entry of the menu, as a click on it does."""
        menu = self.cursors.menu(pair)
        for text in path[:-1]:
            menu = next(action for action in menu.actions() if action.text() == text).menu()
        next(action for action in menu.actions() if action.text() == path[-1]).trigger()
        self.settle()
