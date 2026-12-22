"""Independent panel for organising athina windows into work spaces."""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from pyathina.plain_text import plain_label
from pyathina.theme import ROLE_PROPERTY, set_button_role, set_label_role
from pyathina.qt_signals import signals_blocked
from pyathina.ui_features import wrap_without_widening


class SpacesListWidget(QListWidget):
    """List widget that preserves click modifiers reliably on macOS."""

    row_clicked = pyqtSignal(int, object)
    row_double_clicked = pyqtSignal(int)

    def mouseReleaseEvent(self, event) -> None:
        item = self.itemAt(event.position().toPoint())
        super().mouseReleaseEvent(event)
        if item is not None:
            self.row_clicked.emit(self.row(item), event.modifiers())

    def mouseDoubleClickEvent(self, event) -> None:
        item = self.itemAt(event.position().toPoint())
        if item is not None:
            self.row_double_clicked.emit(self.row(item))
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class SpacesPanel(QMainWindow):
    """Display and edit named groups of application windows."""

    new_requested = pyqtSignal()
    delete_requested = pyqtSignal()
    show_all_requested = pyqtSignal()
    show_orphans_requested = pyqtSignal()
    row_clicked = pyqtSignal(int, object)
    rename_requested = pyqtSignal(int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("athina Spaces")
        self.resize(360, 520)
        panel = QWidget()
        layout = QVBoxLayout(panel)
        button_row = QHBoxLayout()
        self.btn_new = QPushButton("New")
        self.btn_delete = QPushButton("Delete")
        self.btn_all = QPushButton("All")
        self.btn_orphans = QPushButton("Orphans")
        self._mode = "space"
        self._orphans = 0
        self._orphans_hidden = 0
        set_button_role(self.btn_new, "primary")
        set_button_role(self.btn_delete, "danger")
        set_button_role(self.btn_all, "neutral")
        set_button_role(self.btn_orphans, "neutral")
        for button in (
            self.btn_new,
            self.btn_delete,
            self.btn_all,
            self.btn_orphans,
        ):
            button_row.addWidget(button)
        self.list_spaces = SpacesListWidget()
        self.list_spaces.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self.lbl_window = wrap_without_widening(plain_label("Top window: none"))
        help_text = QLabel(
            "Click: select space\n"
            "Shift+click: move top window to space\n"
            "Alt+click: pin top window to all spaces\n"
            "Double-click: rename space"
        )
        help_text.setWordWrap(True)
        set_label_role(help_text, "hint")
        layout.addLayout(button_row)
        layout.addWidget(self.list_spaces, stretch=1)
        layout.addWidget(self.lbl_window)
        layout.addWidget(help_text)
        self.setCentralWidget(panel)

        self.btn_new.clicked.connect(self.new_requested)
        self.btn_delete.clicked.connect(self.delete_requested)
        self.btn_all.clicked.connect(self.show_all_requested)
        self.btn_orphans.clicked.connect(self.show_orphans_requested)
        self.list_spaces.row_clicked.connect(self.row_clicked)
        self.list_spaces.row_double_clicked.connect(self.rename_requested)

    def set_spaces(
        self,
        spaces: list[dict],
        active_index: int,
        *,
        mode: str,
    ) -> None:
        """Refresh rows while preserving the selected active space."""
        with signals_blocked(self.list_spaces):
            self.list_spaces.clear()
            for space in spaces:
                self.list_spaces.addItem(str(space.get("name", "")))
            if spaces:
                active_index = max(0, min(int(active_index), len(spaces) - 1))
                self.list_spaces.setCurrentRow(active_index)
        self._mode = str(mode)
        self.btn_all.setText("All ✓" if mode == "all" else "All")
        self._update_orphans_button()

    def set_orphans(self, count: int, hidden: int) -> None:
        """Windows in no space: ``count`` open ones, ``hidden`` of them
        hidden by the current view."""
        self._orphans = max(0, int(count))
        self._orphans_hidden = max(0, min(int(hidden), self._orphans))
        self._update_orphans_button()

    def _update_orphans_button(self) -> None:
        text = "Orphans"
        if self._orphans:
            text += f" ({self._orphans})"
        if self._mode == "orphans":
            text += " ✓"
        self.btn_orphans.setText(text)
        # Stand out while orphan windows are out of sight.
        attention = self._orphans_hidden > 0
        if self.btn_orphans.property(ROLE_PROPERTY) != (
            "attention" if attention else "neutral"
        ):
            set_button_role(
                self.btn_orphans, "attention" if attention else "neutral"
            )
        if attention:
            tip = (
                f"{self._orphans_hidden} window(s) belong to no space and are "
                "hidden in this view. Click to show them; then Shift-click a "
                "space to move the last-used one there."
            )
        elif self._orphans:
            tip = f"{self._orphans} window(s) belong to no space."
        else:
            tip = "Show only the windows that belong to no space."
        self.btn_orphans.setToolTip(tip)

    def set_top_window(self, title: str | None) -> None:
        """Show which window modifier-click actions will affect."""
        self.lbl_window.setText(f"Top window: {title or 'none'}")
        self.lbl_window.setToolTip(title or "")  # a long one may be cut
