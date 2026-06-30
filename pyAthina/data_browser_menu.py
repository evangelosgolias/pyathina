from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from PyQt6.QtGui import QAction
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
) -> list[QAction]:
    """Create a QMenu from declarative action entries."""
    actions: list[QAction] = []
    for entry in entries:
        if entry.separator_before:
            menu.addSeparator()
        if entry.submenu is not None:
            entry.submenu.menuAction().setEnabled(bool(entry.enabled))
            action = menu.addMenu(entry.submenu)
        else:
            action = QAction(str(entry.label), menu)
            if entry.callback is not None:
                action.triggered.connect(entry.callback)
            action.setEnabled(bool(entry.enabled))
            menu.addAction(action)
        actions.append(action)
    return actions
