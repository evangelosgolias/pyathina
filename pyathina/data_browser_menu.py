from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QAction, QKeySequence
from PyQt6.QtWidgets import QMenu


@dataclass(frozen=True)
class DataBrowserMenuAction:
    label: str
    callback: Callable[[], None] | None = None
    enabled: bool = True
    submenu: QMenu | None = None
    separator_before: bool = False


def populate_menu(
    menu: QMenu,
    entries: Sequence[DataBrowserMenuAction],
    shortcut_hints: Mapping[str, str] | None = None,
    around: Callable[[Callable[[], None]], Callable[[], None]] | None = None,
) -> list[QAction]:
    """Create a QMenu from declarative action entries.

    ``shortcut_hints`` maps an entry label to a key sequence shown at the right
    of the menu item. It is display-only (limited to the menu itself); the
    shortcut is handled by athina's command system. ``around`` makes of each
    entry's callback the one to call.
    """
    hints = dict(shortcut_hints or {})
    actions: list[QAction] = []
    for entry in entries:
        if entry.separator_before:
            menu.addSeparator()
        if entry.submenu is not None:
            entry.submenu.menuAction().setEnabled(bool(entry.enabled))
            action = menu.addMenu(entry.submenu)
        else:
            label = str(entry.label)
            action = QAction(label, menu)
            show_shortcut_hint(action, hints.get(label, ""))
            if entry.callback is not None:
                action.triggered.connect(around(entry.callback) if around else entry.callback)
            action.setEnabled(bool(entry.enabled))
            menu.addAction(action)
        actions.append(action)
    return actions


def show_shortcut_hint(action: QAction, sequence: str) -> None:
    """Display a shortcut next to a menu action without making it global."""
    action.setShortcutContext(Qt.ShortcutContext.WidgetShortcut)
    action.setShortcut(QKeySequence(sequence) if sequence else QKeySequence())
