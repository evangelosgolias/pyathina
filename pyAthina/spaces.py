"""Independent panel for organising pyAthina windows into work spaces."""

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
        self.setWindowTitle("pyAthina Spaces")
        self.resize(360, 520)
        panel = QWidget()
        layout = QVBoxLayout(panel)
        button_row = QHBoxLayout()
        self.btn_new = QPushButton("New")
        self.btn_delete = QPushButton("Delete")
        self.btn_all = QPushButton("All")
        self.btn_orphans = QPushButton("Orphans")
        self.btn_new.setStyleSheet(
            "QPushButton { background: #2e7d32; color: white; }"
        )
        self.btn_delete.setStyleSheet(
            "QPushButton { background: #c62828; color: white; }"
        )
        self.btn_all.setStyleSheet(
            "QPushButton { background: #1976d2; color: white; }"
        )
        self.btn_orphans.setStyleSheet(
            "QPushButton { background: #fbc02d; color: #222; }"
        )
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
        self.lbl_window = QLabel("Top window: none")
        self.lbl_window.setWordWrap(True)
        help_text = QLabel(
            "Click: select space\n"
            "Shift+click: move top window to space\n"
            "Alt+click: pin top window to all spaces\n"
            "Double-click: rename space"
        )
        help_text.setWordWrap(True)
        help_text.setStyleSheet("color: #666;")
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
        self.list_spaces.blockSignals(True)
        self.list_spaces.clear()
        for space in spaces:
            self.list_spaces.addItem(str(space.get("name", "")))
        if spaces:
            active_index = max(0, min(int(active_index), len(spaces) - 1))
            self.list_spaces.setCurrentRow(active_index)
        self.list_spaces.blockSignals(False)
        self.btn_all.setText("All ✓" if mode == "all" else "All")
        self.btn_orphans.setText(
            "Orphans ✓" if mode == "orphans" else "Orphans"
        )

    def set_top_window(self, title: str | None) -> None:
        """Show which window modifier-click actions will affect."""
        self.lbl_window.setText(f"Top window: {title or 'none'}")
