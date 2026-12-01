"""The icon-over-text toolbars of the profile and analysis windows.

Buttons come in groups (set up, analyse, look) separated by thin lines, and
the output actions (copy, save) sit at the right edge. A toolbar wraps onto
further rows when its window is narrow.
"""

from __future__ import annotations

from PyQt6.QtCore import QPoint, QRect, QSize, Qt
from PyQt6.QtWidgets import (
    QFrame,
    QLabel,
    QLayout,
    QMenu,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from pyathina.icons import set_icon
from pyathina.theme import set_button_role, set_themed_style

TOOL_HEIGHT = 46
TOOL_ICON_SIZE = 20


class ToolButton(QToolButton):
    """A button with its icon above its label."""

    def __init__(
        self,
        text: str,
        icon_name: str,
        *,
        checkable: bool = False,
        primary: bool = False,
        tooltip: str = "",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.icon_name = str(icon_name)
        self.setText(text)
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        self.setCheckable(checkable)
        self.setFixedHeight(TOOL_HEIGHT)
        self.setMinimumWidth(TOOL_HEIGHT)
        if tooltip:
            self.setToolTip(tooltip)
        self.set_state("primary" if primary else "plain")

    def set_state(self, state: str) -> None:
        """``"plain"``, ``"on"`` (something is set) or ``"primary"``."""
        roles = {"plain": "tool", "on": "tool_on", "primary": "tool_primary"}
        colours = {"plain": "text", "on": "on_text", "primary": "accent_text"}
        set_button_role(self, roles[state])
        set_icon(self, self.icon_name, size=TOOL_ICON_SIZE, color=colours[state])

    def set_menu(self, menu: QMenu) -> None:
        """Make this a drop-down button; its label gets a ▾."""
        if not self.text().endswith("▾"):
            self.setText(f"{self.text()} ▾")
        self.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.setMenu(menu)


def captioned(field: QWidget, caption: str) -> QWidget:
    """A spin box or list with its name below, as tall as the buttons. The
    returned widget has the name's label as ``caption_label``."""
    box = QWidget()
    layout = QVBoxLayout(box)
    layout.setContentsMargins(2, 0, 2, 0)
    layout.setSpacing(1)
    layout.addWidget(field)
    label = QLabel(caption)
    label.setAlignment(Qt.AlignmentFlag.AlignHCenter)
    set_themed_style(label, "tool_caption")
    layout.addWidget(label)
    box.setFixedHeight(TOOL_HEIGHT)
    box.caption_label = label
    return box


class _Separator(QFrame):
    def __init__(self) -> None:
        super().__init__()
        self.setFixedSize(9, TOOL_HEIGHT - 8)
        set_themed_style(self, "tool_separator")


class _ToolbarLayout(QLayout):
    """Lays groups out left to right, end items at the right edge, and wraps
    onto further rows when narrow (no separator starts or ends a row)."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._entries: list[list] = []  # [layout item, kind]
        self.setContentsMargins(0, 0, 0, 0)
        self.setSpacing(2)

    def addItem(self, item) -> None:  # noqa: N802 (Qt API)
        self._entries.append([item, "item"])

    def add(self, widget: QWidget, kind: str = "item") -> None:
        self.addWidget(widget)
        self._entries[-1][1] = kind

    def count(self) -> int:
        return len(self._entries)

    def itemAt(self, index: int):  # noqa: N802 (Qt API)
        return self._entries[index][0] if 0 <= index < len(self._entries) else None

    def takeAt(self, index: int):  # noqa: N802 (Qt API)
        if 0 <= index < len(self._entries):
            return self._entries.pop(index)[0]
        return None

    def expandingDirections(self):  # noqa: N802 (Qt API)
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802 (Qt API)
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802 (Qt API)
        return self._arrange(QRect(0, 0, width, 0), apply=False)

    def setGeometry(self, rect) -> None:  # noqa: N802 (Qt API)
        super().setGeometry(rect)
        self._arrange(rect, apply=True)

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt API)
        left, end = self._groups()
        items = [item for item, _kind in left] + end
        width = sum(item.sizeHint().width() for item in items)
        width += self.spacing() * max(0, len(items) - 1)
        height = max((item.sizeHint().height() for item in items), default=0)
        return QSize(width, height)

    def minimumSize(self) -> QSize:  # noqa: N802 (Qt API)
        left, end = self._groups()
        widths = [item.sizeHint().width() for item, _kind in left]
        widths.append(self._width(end))
        heights = [item.sizeHint().height() for item, _kind in left]
        heights += [item.sizeHint().height() for item in end]
        return QSize(max(widths, default=0), max(heights, default=0))

    def _width(self, items: list) -> int:
        if not items:
            return 0
        return sum(item.sizeHint().width() for item in items) + self.spacing() * (
            len(items) - 1
        )

    def _groups(self) -> tuple[list, list]:
        """Visible entries: (left items with their kind, end items)."""
        left: list = []
        end: list = []
        for item, kind in self._entries:
            widget = item.widget()
            if widget is not None and widget.isHidden() and kind != "separator":
                continue
            if kind == "end":
                end.append(item)
            elif kind != "separator" or (left and left[-1][1] != "separator"):
                left.append((item, kind))
        while left and left[-1][1] == "separator":
            left.pop()
        return left, end

    def _arrange(self, rect: QRect, *, apply: bool) -> int:
        margins = self.contentsMargins()
        area = rect.adjusted(
            margins.left(), margins.top(), -margins.right(), -margins.bottom()
        )
        left, end = self._groups()
        right = area.x() + area.width()
        lines: list[list] = [[]]  # (item, x, kind)
        x = area.x()
        for item, kind in left:
            width = item.sizeHint().width()
            if lines[-1] and x + width > right:
                lines.append([])
                x = area.x()
                if kind == "separator":
                    continue
            lines[-1].append((item, x, kind))
            x += width + self.spacing()
        if end:
            end_width = self._width(end)
            if lines[-1] and x + end_width > right:
                lines.append([])
            x = max(area.x(), right - end_width)
            for item in end:
                lines[-1].append((item, x, "end"))
                x += item.sizeHint().width() + self.spacing()
        for line in lines:
            while line and line[-1][2] == "separator":
                line.pop()
        y = area.y()
        placed = set()
        for line in lines:
            if not line:
                continue
            height = max(item.sizeHint().height() for item, _x, _kind in line)
            if apply:
                for item, left_edge, _kind in line:
                    hint = item.sizeHint()
                    top = y + (height - hint.height()) // 2
                    item.setGeometry(QRect(QPoint(left_edge, top), hint))
                    placed.add(id(item))
            y += height + self.spacing()
        if apply:
            # Separators that separate nothing on this width go out of sight.
            for item, kind in self._entries:
                if kind == "separator" and id(item) not in placed:
                    item.setGeometry(QRect(QPoint(-100, -100), item.sizeHint()))
        used = y - self.spacing() - area.y() if y > area.y() else 0
        return used + margins.top() + margins.bottom()


class Toolbar(QWidget):
    """Groups of buttons and fields; ``add_end`` ones sit at the right edge."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._layout = _ToolbarLayout(self)
        self.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred
        )

    def add_group(self, *widgets: QWidget) -> None:
        if self._layout.count():
            self._layout.add(_Separator(), "separator")
        for widget in widgets:
            self._layout.add(widget)

    def add_end(self, *widgets: QWidget) -> None:
        for widget in widgets:
            self._layout.add(widget, "end")

    def hasHeightForWidth(self) -> bool:  # noqa: N802 (Qt API)
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802 (Qt API)
        return self._layout.heightForWidth(width)
