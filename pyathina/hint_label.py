"""The text above the console: what the console is for, and while a command is
being typed what that takes and does. It has the room of the first text at any
time, so nothing moves in the window for it: what does not fit ends with "…".
"""

from __future__ import annotations

import html

from PyQt6.QtCore import QSize, Qt
from PyQt6.QtGui import QFont, QFontDatabase, QFontMetrics, QTextLayout, QTextOption
from PyQt6.QtWidgets import QLabel, QSizePolicy, QWidget

from pyathina.theme import tokens


class HintLabel(QLabel):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._general = ""
        self.hint: tuple[str, str] | None = None
        policy = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)  # (Fixed: not above the hint)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)
        self.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)

    def set_general(self, text: str) -> None:
        """What stands there while no command is typed."""
        if text != self._general:
            self._general = text
            self.updateGeometry()
        self._show()

    def set_hint(self, hint: tuple[str, str] | None) -> None:
        """(What a command takes, what it does), or None for the general text."""
        if hint != self.hint:
            self.hint = hint
            self._show()

    # ............................................................ its room
    def hasHeightForWidth(self) -> bool:  # noqa: N802 (Qt API)
        """(QLabel strikes it out of the size policy with every text without
        word wrap: beside the open guide the end of the text was cut off.)"""
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802 (Qt API)
        lines = _lines(self._general, self.font(), max(width, 40))
        return max(2, len(lines)) * QFontMetrics(self.font()).lineSpacing() + 2

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt API)
        return QSize(420, self.heightForWidth(max(self.width(), 420)))

    def minimumSizeHint(self) -> QSize:  # noqa: N802 (Qt API)
        return QSize(120, 2 * QFontMetrics(self.font()).lineSpacing() + 2)

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().resizeEvent(event)
        self._show()

    # ............................................................ its text
    def _show(self) -> None:
        room = max(2, self.height() // QFontMetrics(self.font()).lineSpacing())
        width = max(self.width() - 2, 40)
        if self.hint is None:
            rows = [html.escape(line) for line in _lines(self._general, self.font(), width, room)]
        else:
            title, text = self.hint
            code = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
            code.setPixelSize(max(9, QFontMetrics(self.font()).height() * 3 // 4))
            first = _lines(title, code, width, max(1, room - 1))
            style = f"font-family:'{code.family()}'; font-size:{code.pixelSize()}px; color:{tokens().text};"
            rows = [f'<span style="{style}">{html.escape(line)}</span>' for line in first]
            rows += [html.escape(line) for line in _lines(text, self.font(), width, room - len(first))]
        self.setTextFormat(Qt.TextFormat.RichText)
        self.setText("<br>".join(f'<span style="white-space:pre;">{row}</span>' for row in rows))


def _lines(text: str, font: QFont, width: int, most: int | None = None) -> list[str]:
    """``text`` broken between words into lines of at most ``width`` pixels, at
    most ``most`` of them, the last shortened with "…"."""
    if not text or most is not None and most <= 0:
        return []
    layout = QTextLayout(text, font)
    option = QTextOption()
    option.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
    layout.setTextOption(option)
    layout.beginLayout()
    lines = []
    while (line := layout.createLine()).isValid():
        line.setLineWidth(width)
        lines.append((line.textStart(), line.textLength()))
    layout.endLayout()
    found = [text[start : start + length].rstrip() for start, length in lines]
    if most is not None and len(found) > most:
        rest = text[lines[most - 1][0] :]
        found = [*found[: most - 1], _shortened(rest, font, width)]
    return found


def _shortened(text: str, font: QFont, width: int) -> str:
    """The beginning of ``text`` and "…", not cut inside a word."""
    shown = QFontMetrics(font).elidedText(text, Qt.TextElideMode.ElideRight, width)
    kept = shown.removesuffix("…")
    if kept != shown and " " in kept.strip() and not kept[-1].isspace() and not text[len(kept) : len(kept) + 1].isspace():
        return f"{kept.rpartition(' ')[0].rstrip()} …"
    return shown
