"""Window > Window Title… (⌘Y): a title of the user's own for an image window
or a graph, as Igor's Window Control dialog (⌘Y there too) gives one.

The title is the window's, for display: no dataset is renamed, and what says
where a figure or a profile comes from keeps naming the dataset. An empty
title brings the usual one back, the one athina gives.

The window classes take :class:`OwnTitle`; the command is in
:mod:`pyathina.app_window_menus`. The title is kept with the window: in an
experiment's layout and in a saved graph, until the window closes.
"""

from __future__ import annotations

import sys

from PyQt6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QVBoxLayout,
)

from pyathina.saved_graphs import clean_name
from pyathina.theme import set_label_role

# ⌘Y, as in Igor. On Windows Ctrl+Y is Redo, and many programs on Linux
# take it for that too.
WINDOW_TITLE_SHORTCUT = "Ctrl+Y" if sys.platform == "darwin" else "Ctrl+Shift+Y"
# Where a window's state is kept, its own title ("title" is a graph's).
WINDOW_TITLE_KEY = "window_title"
# The longest title taken: the Window menu is as wide as its longest entry.
MAX_TITLE_LENGTH = 200


class OwnTitle:
    """A window whose title the user can change. List it before the Qt class.

    athina gives a window its usual title, with ``setWindowTitle`` as in any
    other window: its dataset's name, say, again when that is renamed. The
    window shows the user's title instead while it has one."""

    _usual_title = ""
    _own_title = ""

    def setWindowTitle(self, title: str) -> None:  # noqa: N802 (Qt API)
        """Give the window its usual title."""
        self._usual_title = str(title)
        super().setWindowTitle(self._own_title or self._usual_title)

    @property
    def usual_title(self) -> str:
        """The title athina gives, also while the window shows the user's."""
        return self._usual_title

    @property
    def own_title(self) -> str:
        """The user's title, or "" when the window shows its usual one."""
        return self._own_title

    def set_own_title(self, title) -> None:
        """Show the user's ``title``; none, or the usual one, brings the
        usual one back (which then follows its dataset's name again)."""
        own = clean_name(title) if isinstance(title, str) else ""
        self._own_title = "" if own == clean_name(self._usual_title) else own
        super().setWindowTitle(self._own_title or self._usual_title)


def title_state(window) -> dict:
    """What a window's state keeps of its title: the user's, if it has one."""
    return {WINDOW_TITLE_KEY: window.own_title} if window.own_title else {}


def restore_title(window, state: dict) -> None:
    """Give a window the title :func:`title_state` kept."""
    window.set_own_title(state.get(WINDOW_TITLE_KEY))


class WindowTitleDialog(QDialog):
    """Window title: the title the window shows, selected. An empty field
    shows, in grey, the usual title that OK brings back."""

    def __init__(self, window: OwnTitle) -> None:
        super().__init__(window)
        self.setWindowTitle("Window title")
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        row.addWidget(QLabel("Title:"))
        shown = window.own_title or window.usual_title
        self.edit_title = QLineEdit()
        # A usual title may be longer, and OK must not cut it (Qt counts an
        # emoji as two).
        self.edit_title.setMaxLength(max(MAX_TITLE_LENGTH, 2 * len(shown)))
        self.edit_title.setText(shown)
        self.edit_title.setPlaceholderText(window.usual_title)
        self.edit_title.setMinimumWidth(340)
        row.addWidget(self.edit_title, stretch=1)
        layout.addLayout(row)
        hint = QLabel(
            "Only this window's title changes: datasets keep their names. "
            "Leave it empty for the usual title."
        )
        hint.setWordWrap(True)
        set_label_role(hint, "hint")
        layout.addWidget(hint)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.edit_title.selectAll()

    def title(self) -> str:
        """The title typed ("" for the usual one)."""
        return clean_name(self.edit_title.text())


def ask_window_title(window: OwnTitle) -> str | None:
    """Ask for a window's title; None when cancelled."""
    dialog = WindowTitleDialog(window)
    try:
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        return dialog.title()
    finally:
        dialog.deleteLater()
