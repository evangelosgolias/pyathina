from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


@dataclass(frozen=True)
class UserCommand:
    command_id: str
    label: str
    callback: Callable[[], None]
    category: str = "General"
    enabled: Callable[[], bool] | None = None

    def is_enabled(self) -> bool:
        return self.enabled is None or bool(self.enabled())


class CommandPaletteDialog(QDialog):
    command_triggered = pyqtSignal(str)
    favorite_toggled = pyqtSignal(str, bool)

    def __init__(
        self,
        commands: list[UserCommand],
        favorites: set[str],
        recent: list[str],
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Command palette")
        self.resize(540, 460)
        self._commands = {command.command_id: command for command in commands}
        self._favorites = set(favorites)
        self._recent = list(recent)

        layout = QVBoxLayout(self)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Type an operation or command...")
        self.results = QListWidget()
        self.hint = QLabel(
            "Enter runs the selected command. Pin keeps it in Favorites."
        )
        self.hint.setStyleSheet("color: #666;")
        button_row = QHBoxLayout()
        self.btn_pin = QPushButton("Pin")
        self.btn_run = QPushButton("Run")
        button_row.addWidget(self.btn_pin)
        button_row.addStretch()
        button_row.addWidget(self.btn_run)
        layout.addWidget(self.search)
        layout.addWidget(self.results, stretch=1)
        layout.addWidget(self.hint)
        layout.addLayout(button_row)

        self.search.textChanged.connect(self._refill)
        self.results.itemDoubleClicked.connect(lambda *_: self._run())
        self.results.currentItemChanged.connect(self._update_buttons)
        self.btn_run.clicked.connect(self._run)
        self.btn_pin.clicked.connect(self._toggle_pin)
        self.search.returnPressed.connect(self._run)
        self._refill()
        self.search.setFocus()

    def _ordered_commands(self) -> list[UserCommand]:
        recent_rank = {
            command_id: index for index, command_id in enumerate(self._recent)
        }
        return sorted(
            self._commands.values(),
            key=lambda command: (
                0 if command.command_id in self._favorites else 1,
                recent_rank.get(command.command_id, 10_000),
                command.category.casefold(),
                command.label.casefold(),
            ),
        )

    def _refill(self) -> None:
        query = self.search.text().strip().casefold()
        self.results.clear()
        for command in self._ordered_commands():
            haystack = f"{command.label} {command.category}".casefold()
            if query and query not in haystack:
                continue
            prefix = "★ " if command.command_id in self._favorites else ""
            item = QListWidgetItem(
                f"{prefix}{command.label}    [{command.category}]"
            )
            item.setData(Qt.ItemDataRole.UserRole, command.command_id)
            item.setFlags(
                item.flags()
                if command.is_enabled()
                else item.flags() & ~Qt.ItemFlag.ItemIsEnabled
            )
            if not command.is_enabled():
                item.setToolTip("This command is unavailable in the current context.")
            self.results.addItem(item)
        if self.results.count():
            self.results.setCurrentRow(0)
        self._update_buttons()

    def _selected_id(self) -> str | None:
        item = self.results.currentItem()
        if item is None or not bool(item.flags() & Qt.ItemFlag.ItemIsEnabled):
            return None
        return str(item.data(Qt.ItemDataRole.UserRole))

    def _update_buttons(self, *_args) -> None:
        command_id = self._selected_id()
        self.btn_run.setEnabled(command_id is not None)
        self.btn_pin.setEnabled(command_id is not None)
        self.btn_pin.setText(
            "Unpin" if command_id in self._favorites else "Pin"
        )

    def _run(self) -> None:
        command_id = self._selected_id()
        if command_id is None:
            return
        self.command_triggered.emit(command_id)
        self.accept()

    def _toggle_pin(self) -> None:
        command_id = self._selected_id()
        if command_id is None:
            return
        pinned = command_id not in self._favorites
        if pinned:
            self._favorites.add(command_id)
        else:
            self._favorites.discard(command_id)
        self.favorite_toggled.emit(command_id, pinned)
        self._refill()


class TaskCenterWindow(QMainWindow):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Background tasks")
        self.resize(480, 280)
        self._rows: dict[str, tuple[QLabel, QProgressBar]] = {}
        panel = QWidget()
        self.layout = QVBoxLayout(panel)
        self.empty_label = QLabel("No background tasks have run yet.")
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.layout.addWidget(self.empty_label)
        self.layout.addStretch()
        self.setCentralWidget(panel)

    def update_task(
        self,
        task_id: str,
        label: str,
        done: int,
        total: int,
        *,
        state: str = "running",
    ) -> None:
        if task_id not in self._rows:
            self.empty_label.hide()
            title = QLabel()
            progress = QProgressBar()
            progress.setRange(0, 100)
            insert_at = max(0, self.layout.count() - 1)
            self.layout.insertWidget(insert_at, title)
            self.layout.insertWidget(insert_at + 1, progress)
            self._rows[task_id] = (title, progress)
        title, progress = self._rows[task_id]
        percent = int(round(100 * done / total)) if total else 0
        progress.setValue(max(0, min(100, percent)))
        progress.setFormat(
            {
                "finished": "Finished",
                "failed": "Failed",
                "cancelled": "Cancelled",
            }.get(state, f"{done}/{total} (%p%)")
        )
        title.setText(f"{label} · {state}")


class ToastLabel(QLabel):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setStyleSheet(
            "QLabel { background: #263238; color: white; padding: 5px 10px; "
            "border-radius: 4px; }"
        )
        self.hide()
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.hide)

    def show_message(self, message: str, timeout_ms: int = 3500) -> None:
        self.setText(str(message))
        self.adjustSize()
        self.show()
        self.raise_()
        self._timer.start(max(500, int(timeout_ms)))


class OperationPreviewDialog(QDialog):
    def __init__(
        self,
        operation: str,
        summary: str,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Preview operation - {operation}")
        self.resize(470, 300)
        layout = QVBoxLayout(self)
        heading = QLabel(
            "Review the target, parameters, and expected output before running."
        )
        heading.setWordWrap(True)
        details = QPlainTextEdit()
        details.setReadOnly(True)
        details.setPlainText(summary)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Apply
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(heading)
        layout.addWidget(details, stretch=1)
        layout.addWidget(buttons)
