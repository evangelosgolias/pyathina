"""Tab on a command line, as in a shell: what was begun is completed as far as
all suggestions agree; Tab again puts the first of them there, then the next,
and after the last the first again. Shift+Tab goes back, Esc gives back what
was typed, and any other key goes on from the suggestion that stands there.
A small list beside the line shows them meanwhile.
"""

from __future__ import annotations

import html
import os
from collections.abc import Callable

from PyQt6.QtCore import QEvent, QPoint, Qt
from PyQt6.QtWidgets import QApplication, QLabel, QLineEdit, QWidget

from pyathina.theme import tokens

ROWS = 10
SILENT_KEYS = {
    Qt.Key.Key_Shift, Qt.Key.Key_Control, Qt.Key.Key_Alt, Qt.Key.Key_Meta, Qt.Key.Key_CapsLock, Qt.Key.Key_AltGr,
}


class SuggestionList(QLabel):
    """The suggestions around the one that stands on the line."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent, Qt.WindowType.ToolTip | Qt.WindowType.FramelessWindowHint)
        self.setTextFormat(Qt.TextFormat.RichText)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    def show_names(self, names: list[str], chosen: int | None, line: QPoint, height: int) -> None:
        """At ``line``, the place of the word on the screen, whose line is
        ``height`` high: below it, or above where the screen ends."""
        colors = tokens()
        first = 0 if chosen is None else max(0, min(chosen - ROWS // 2, len(names) - ROWS))
        rows = []
        for number, name in enumerate(names[first : first + ROWS], first):
            text = html.escape(name if len(name) <= 48 else f"{name[:47]}…")
            on = f"background:{colors.accent}; color:white;" if number == chosen else ""
            rows.append(f'<tr><td style="padding:1px 8px; white-space:pre; {on}">{text}</td></tr>')
        if len(names) > ROWS:
            at = f"{chosen + 1} of {len(names)}" if chosen is not None else f"{len(names)} names"
            rows.append(f'<tr><td style="padding:2px 8px; color:{colors.muted};">{at}</td></tr>')
        self.setStyleSheet(
            f"QLabel {{ background: {colors.plot_bg}; color: {colors.text}; "
            f"border: 1px solid {colors.border}; }}"
        )
        self.setText(f'<table cellspacing="0" cellpadding="0" width="100%">{"".join(rows)}</table>')
        self.adjustSize()
        screen = QApplication.screenAt(line) or QApplication.primaryScreen()
        area = screen.availableGeometry()
        x = max(area.left(), min(line.x(), area.right() - self.width()))
        y = line.y() + height + 2
        if y + self.height() > area.bottom():
            y = line.y() - self.height() - 2
        self.move(x, y)
        self.show()


class TabCircle:
    """The suggestions one goes through on one command line.

    ``suggest(before)`` gives where the word begun starts in the text before
    the cursor, and the names; ``replace(count, text)`` puts ``text`` in place
    of the ``count`` characters before the cursor; ``place(count)`` is the
    word's place on the screen and the height of the line.
    """

    def __init__(
        self,
        owner: QWidget,
        suggest: Callable[[str], tuple[int, list[str]]],
        replace: Callable[[int, str], None],
        place: Callable[[int], tuple[QPoint, int]],
    ) -> None:
        self._owner, self._suggest, self._replace, self._place = owner, suggest, replace, place
        self._list: SuggestionList | None = None
        self.names: list[str] = []
        self._typed = self._shown = ""
        self._start = 0
        self._chosen: int | None = None
        self._alone = False  # the only suggestion there was has been put there

    def press(self, before: str, step: int) -> bool:
        """Tab (``step`` 1) or Shift+Tab (-1) with ``before`` in front of the
        cursor. False when there is nothing to complete there."""
        if not self.names or before[self._start :] != self._shown or len(before) < self._start:
            if not before.strip():
                return False
            self.end()
            start, names = self._suggest(before)
            if not names:
                return True
            self._start, self._typed, self._shown = start, before[start:], before[start:]
            if len(names) == 1:
                self._put(names[0])
                self._alone = True
                return True
            self.names, self._chosen = list(names), None
            agreed = os.path.commonprefix([name.casefold() for name in names])
            if step > 0 and len(agreed) > len(self._typed) and all(len(name.casefold()) == len(name) for name in names):
                self._put(names[0][: len(agreed)])
                self._tell()
                return True
        if self._chosen is None:
            self._chosen = 0 if step > 0 else len(self.names) - 1
        else:
            self._chosen = (self._chosen + step) % len(self.names)
        self._put(self.names[self._chosen])
        self._tell()
        return True

    def cancel(self, before: str) -> bool:
        """Esc: what was typed again. False when no suggestion stands in front
        of the cursor (``before``: a click or ↑ has put it elsewhere)."""
        if not (self.names or self._alone) or before[self._start :] != self._shown:
            return False
        self._put(self._typed)
        self.end()
        return True

    def end(self) -> None:
        """Another key: the suggestion stays."""
        self.names, self._chosen, self._alone = [], None, False
        if self._list is not None:
            self._list.hide()

    def _put(self, text: str) -> None:
        self._replace(len(self._shown), text)
        self._shown = text

    def _tell(self) -> None:
        if self._list is None:
            self._list = SuggestionList(self._owner)
        self._list.show_names(self.names, self._chosen, *self._place(len(self._shown)))


class CommandLine(QLineEdit):
    """A command line with Tab. ``suggest``: as for :class:`TabCircle`."""

    def __init__(self, suggest: Callable[[str], tuple[int, list[str]]], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.tab = TabCircle(self, suggest, self._replace_before_cursor, self._word_place)

    def _replace_before_cursor(self, count: int, text: str) -> None:
        place = self.cursorPosition()
        self.setSelection(place - count, count)
        self.insert(text)

    def _word_place(self, count: int) -> tuple[QPoint, int]:
        cursor = self.cursorRect()
        word = self.fontMetrics().horizontalAdvance(self.text()[self.cursorPosition() - count : self.cursorPosition()])
        return self.mapToGlobal(QPoint(cursor.center().x() - word, 0)), self.height()

    def event(self, event) -> bool:
        # Here: as a key event Tab would have moved the focus already.
        if event.type() == QEvent.Type.KeyPress and event.key() in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab):
            other = event.modifiers() & ~Qt.KeyboardModifier.ShiftModifier
            step = 1 if event.key() == Qt.Key.Key_Tab else -1
            if not other and not self.hasSelectedText() and self.tab.press(self.text()[: self.cursorPosition()], step):
                return True
        return super().event(event)

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if event.key() == Qt.Key.Key_Escape and self.tab.cancel(self.text()[: self.cursorPosition()]):
            return
        if event.key() not in SILENT_KEYS:
            self.tab.end()
        super().keyPressEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self.tab.end()
        super().mousePressEvent(event)

    def focusOutEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self.tab.end()
        super().focusOutEvent(event)
