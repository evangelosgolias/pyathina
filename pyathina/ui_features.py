from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import weakref

from PyQt6 import sip
from PyQt6.QtCore import QEvent, QLocale, QPoint, QRect, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QAction, QDoubleValidator, QKeySequence
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QKeySequenceEdit,
    QLayout,
    QVBoxLayout,
    QWidget,
)

from pyathina.formatting import compact_number
from pyathina.theme import set_label_role


class FlowLayout(QLayout):
    """Lay widgets out in a row that wraps onto new lines when narrow.

    Toolbars stay on one line in normal windows and still let the window
    shrink: the minimum width is that of the widest single item. Widgets
    added after :meth:`addStretch` sit together at the right end of the
    last line, or of a line of their own when that line has no room.
    """

    def __init__(self, parent=None, *, spacing: int = 4) -> None:
        super().__init__(parent)
        self._items = []
        self._gaps: dict[int, int] = {}
        self._right_from: int | None = None
        self.setContentsMargins(0, 0, 0, 0)
        self.setSpacing(spacing)

    def addItem(self, item) -> None:  # noqa: N802 (Qt API)
        self._items.append(item)

    def addSpacing(self, size: int) -> None:  # noqa: N802 (Qt API)
        """Add extra space before the next widget, dropped at line starts."""
        self._gaps[len(self._items)] = int(size)

    def addStretch(self) -> None:  # noqa: N802 (Qt API)
        """The widgets added from now on go to the right end of the last
        line (once only)."""
        self._right_from = len(self._items)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int):  # noqa: N802 (Qt API)
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int):  # noqa: N802 (Qt API)
        if 0 <= index < len(self._items):
            return self._items.pop(index)
        return None

    def expandingDirections(self):  # noqa: N802 (Qt API)
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802 (Qt API)
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802 (Qt API)
        return self._do_layout(QRect(0, 0, width, 0), test_only=True)

    def height_for_width(self, width: int, *, shown=()) -> int:
        """:meth:`heightForWidth` with the hidden widgets in ``shown``
        counted as shown."""
        return self._do_layout(
            QRect(0, 0, width, 0), test_only=True, shown=tuple(shown)
        )

    def setGeometry(self, rect) -> None:  # noqa: N802 (Qt API)
        super().setGeometry(rect)
        self._do_layout(rect, test_only=False)

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt API)
        width = 0
        height = 0
        visible = self._visible_items()
        for index, item in enumerate(visible):
            hint = item.sizeHint()
            width += hint.width() + (self.spacing() if index else 0)
            height = max(height, hint.height())
        # The extra space before each shown widget but the first (a hidden
        # widget takes its space with it, as in _do_layout).
        shown = {id(item) for item in visible[1:]}
        width += sum(
            gap
            for index, gap in self._gaps.items()
            if index < len(self._items) and id(self._items[index]) in shown
        )
        margins = self.contentsMargins()
        return QSize(
            width + margins.left() + margins.right(),
            height + margins.top() + margins.bottom(),
        )

    def minimumSize(self) -> QSize:  # noqa: N802 (Qt API)
        size = QSize()
        for item in self._visible_items():
            size = size.expandedTo(item.minimumSize())
        margins = self.contentsMargins()
        return size + QSize(
            margins.left() + margins.right(),
            margins.top() + margins.bottom(),
        )

    def _visible_items(self):
        return [
            item
            for item in self._items
            if item.widget() is None or not item.widget().isHidden()
        ]

    def _do_layout(self, rect, *, test_only: bool, shown=()) -> int:
        margins = self.contentsMargins()
        area = rect.adjusted(
            margins.left(), margins.top(), -margins.right(), -margins.bottom()
        )

        def visible(item) -> bool:
            widget = item.widget()
            return widget is None or not widget.isHidden() or widget in shown

        right_from = len(self._items) if self._right_from is None else self._right_from
        lines: list[list[tuple[object, int]]] = [[]]
        x = area.x()
        for index, item in enumerate(self._items[:right_from]):
            if not visible(item):
                continue
            width = item.sizeHint().width()
            gap = self._gaps.get(index, 0) if lines[-1] else 0
            start = x + gap
            if lines[-1] and start + width > area.right() + 1:
                lines.append([])
                start = area.x()
            lines[-1].append((item, start))
            x = start + width + self.spacing()
        group = [
            item for item in self._items[right_from:] if visible(item)
        ]
        if group:
            widths = [item.sizeHint().width() for item in group]
            start = area.right() + 1 - (
                sum(widths) + self.spacing() * (len(widths) - 1)
            )
            if lines[-1] and start < x:  # no room after the others
                lines.append([])
            if start < area.x():
                # Wider than the row: one widget after the other, wrapping.
                start = area.x()
                for item, width in zip(group, widths):
                    if lines[-1] and start + width > area.right() + 1:
                        lines.append([])
                        start = area.x()
                    lines[-1].append((item, start))
                    start += width + self.spacing()
            else:
                for item, width in zip(group, widths):
                    lines[-1].append((item, start))
                    start += width + self.spacing()
        y = area.y()
        for line in lines:
            if not line:
                continue
            height = max(item.sizeHint().height() for item, _ in line)
            if not test_only:
                for item, start in line:
                    hint = item.sizeHint()
                    top = y + (height - hint.height()) // 2
                    item.setGeometry(QRect(QPoint(start, top), hint))
            y += height + self.spacing()
        return max(0, y - self.spacing() - rect.y()) + margins.bottom()


def defer_call(parent, callback, milliseconds: int = 0):
    """Run later only while the owning QObject is alive."""
    owner = weakref.ref(parent)

    def run():
        target = owner()
        if target is not None and not sip.isdeleted(target):
            callback()

    QTimer.singleShot(milliseconds, run)


def menu_text(name: str) -> str:
    """A name as the text of a menu entry: "&" shows as it is, instead of
    marking the next letter as the entry's mnemonic."""
    return name.replace("&", "&&")


def add_menu_entry(menu, text: str) -> QAction:
    """Add an entry that shows ``text`` as it is (the name of a window,
    file, notebook or command can be anything) and stays in its menu.

    "&" shows as it is. On macOS, Qt moves an entry whose text starts with
    About, Config, Preference, Options, Setting, Setup, Quit or Exit (or
    ends with About) to the application menu, in place of its About,
    Settings or Quit entry, as soon as the entry joins its menu; when the
    entry is deleted (menus rebuilt as they open) or its role changes, that
    entry of the application menu is hidden. So the role is set before the
    entry joins the menu."""
    action = QAction(menu_text(text), menu)
    action.setMenuRole(QAction.MenuRole.NoRole)
    menu.addAction(action)
    return action


class RefreshingComboBox(QComboBox):
    """A list (of datasets, say) that fills itself again when it opens."""

    def __init__(self, refresh: Callable[[], None], parent=None) -> None:
        super().__init__(parent)
        self._refresh = refresh

    def refill(self) -> None:
        """Fill the list again now (a dataset dragged over it, say)."""
        self._refresh()

    def showPopup(self) -> None:  # noqa: N802 (Qt API)
        self._refresh()
        super().showPopup()


def wrap_without_widening(label: QLabel) -> QLabel:
    """Make a label wrap at spaces without ever widening its window: a
    word longer than the room (a long dataset name) is cut at the edge.
    Give it the whole text as a tooltip where that matters."""
    label.setWordWrap(True)
    policy = label.sizePolicy()  # keeps the height-for-width of word wrap
    policy.setHorizontalPolicy(QSizePolicy.Policy.Ignored)
    label.setSizePolicy(policy)
    return label


class FormNoteLabel(QLabel):
    """Plain text in a form row (QFormLayout) that wraps only where the
    form is narrower than the text, and never widens its window.

    A word-wrapped QLabel asks for a narrow, two-line width. On the Mac,
    form fields keep the width they ask for, but the form still gave the
    row the height of one line, so the text was cut off at the top and
    bottom. This label asks for its text's width on one line instead; its
    minimum stays that of wrapped text."""

    def __init__(self, text: str = "", parent=None) -> None:
        super().__init__(text, parent)
        self.setWordWrap(True)

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt API)
        margins = self.contentsMargins()
        width = (
            max(
                (
                    self.fontMetrics().horizontalAdvance(line)
                    for line in self.text().splitlines() or [""]
                ),
                default=0,
            )
            + margins.left()
            + margins.right()
            + 2 * self.margin()
            + 2  # rounding of the text width
        )
        return QSize(width, self.heightForWidth(width))


class ElidedLabel(QLabel):
    """A one-line label shortened (…) when it is narrower than its text, so
    that a long readout never widens its window; ``text()`` is the whole
    text."""

    def __init__(self, text: str = "", parent=None) -> None:
        super().__init__(parent)
        self._full = ""
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(40)
        self.setText(text)

    def setText(self, text: str) -> None:  # noqa: N802 (Qt API)
        self._full = str(text)
        self._fit()

    def text(self) -> str:
        return self._full

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().resizeEvent(event)
        self._fit()

    def changeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            self._fit()

    def _fit(self) -> None:
        shown = self.fontMetrics().elidedText(
            self._full, Qt.TextElideMode.ElideRight, max(1, self.width())
        )
        if QLabel.text(self) != shown:
            QLabel.setText(self, shown)


class CompactDoubleSpinBox(QDoubleSpinBox):
    """Show significant digits without padding values with trailing zeroes."""

    def __init__(self, *args, significant_digits: int = 8, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._significant_digits = max(1, int(significant_digits))

    def textFromValue(self, value: float) -> str:
        return compact_number(value, self._significant_digits)

    def _numeric_text(self, text: str) -> str:
        text = text.strip()
        if self.prefix() and text.startswith(self.prefix()):
            text = text[len(self.prefix()):]
        if self.suffix() and text.endswith(self.suffix()):
            text = text[:-len(self.suffix())]
        return text.strip()

    def validate(self, text: str, position: int):
        validator = QDoubleValidator(self.minimum(), self.maximum(), self.decimals())
        locale = QLocale.c()
        locale.setNumberOptions(QLocale.NumberOption.RejectGroupSeparator)
        validator.setLocale(locale)
        validator.setNotation(QDoubleValidator.Notation.ScientificNotation)
        state, _, _ = validator.validate(self._numeric_text(text), position)
        return state, text, position

    def valueFromText(self, text: str) -> float:
        numeric = self._numeric_text(text)
        # Qt reparses on focus changes and stepping. An unchanged compact
        # representation must not replace the stored full-precision value.
        if numeric == self.textFromValue(self.value()):
            return self.value()
        try:
            return float(numeric)
        except ValueError:
            return self.value()


@dataclass(frozen=True)
class UserCommand:
    command_id: str
    label: str
    callback: Callable[[], None]
    category: str = "General"
    enabled: Callable[[], bool] | None = None
    default_shortcut: str = ""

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
        # Judged now, before the palette takes the keyboard focus: Data
        # Browser commands depend on where the user was.
        self._enabled = {
            command.command_id: command.is_enabled() for command in commands
        }
        self.chosen_command: str | None = None
        self._favorites = set(favorites)
        self._recent = list(recent)

        layout = QVBoxLayout(self)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Type an operation or command...")
        self.results = QListWidget()
        self.hint = QLabel(
            "Enter runs the selected command. Pin keeps it in Favorites."
        )
        set_label_role(self.hint, "hint")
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
            enabled = self._enabled.get(command.command_id, False)
            item.setFlags(
                item.flags()
                if enabled
                else item.flags() & ~Qt.ItemFlag.ItemIsEnabled
            )
            if not enabled:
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
        # The window runs it after the palette closes (see chosen_command).
        self.chosen_command = command_id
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


class ShortcutEditorDialog(QDialog):
    """Edit command keyboard shortcuts backed by persistent settings."""

    def __init__(
        self,
        commands: list[UserCommand],
        shortcuts: dict[str, str],
        defaults: dict[str, str],
        parent=None,
        *,
        reserved: dict[str, str] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Keyboard shortcuts")
        # Keys the menus hold (⌘S: Save Experiment…): no command may take one.
        self._reserved = {
            QKeySequence(str(key)).toString(QKeySequence.SequenceFormat.PortableText): text
            for key, text in (reserved or {}).items()
        }
        self.resize(760, 520)
        self._commands = sorted(
            commands,
            key=lambda command: (
                command.category.casefold(),
                command.label.casefold(),
            ),
        )
        self._defaults = dict(defaults)
        self._editors: dict[str, QKeySequenceEdit] = {}

        layout = QVBoxLayout(self)
        hint = QLabel(
            "Click a shortcut cell, press the new key sequence, then Save."
        )
        set_label_role(hint, "hint")
        self.table = QTableWidget(len(self._commands), 4)
        self.table.setHorizontalHeaderLabels(
            ["Command", "Category", "Shortcut", "Default"]
        )
        self.table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)

        for row, command in enumerate(self._commands):
            self.table.setItem(row, 0, QTableWidgetItem(command.label))
            self.table.setItem(row, 1, QTableWidgetItem(command.category))
            editor = QKeySequenceEdit()
            editor.setKeySequence(
                QKeySequence(str(shortcuts.get(command.command_id, "")))
            )
            self._editors[command.command_id] = editor
            self.table.setCellWidget(row, 2, editor)
            self.table.setItem(
                row,
                3,
                QTableWidgetItem(str(defaults.get(command.command_id, ""))),
            )
            for column in (0, 1, 3):
                self.table.item(row, column).setFlags(
                    self.table.item(row, column).flags()
                    & ~Qt.ItemFlag.ItemIsEditable
                )

        button_row = QHBoxLayout()
        self.btn_clear = QPushButton("Clear selected")
        self.btn_defaults = QPushButton("Restore defaults")
        button_row.addWidget(self.btn_clear)
        button_row.addWidget(self.btn_defaults)
        button_row.addStretch()
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Cancel
        )
        button_row.addWidget(buttons)

        layout.addWidget(hint)
        layout.addWidget(self.table, stretch=1)
        layout.addLayout(button_row)

        self.btn_clear.clicked.connect(self._clear_selected)
        self.btn_defaults.clicked.connect(self._restore_defaults)
        buttons.accepted.connect(self._accept_if_valid)
        buttons.rejected.connect(self.reject)

    def shortcuts(self) -> dict[str, str]:
        result: dict[str, str] = {}
        for command_id, editor in self._editors.items():
            text = editor.keySequence().toString(
                QKeySequence.SequenceFormat.PortableText
            )
            result[command_id] = str(text)
        return result

    def _clear_selected(self) -> None:
        rows = sorted({index.row() for index in self.table.selectedIndexes()})
        for row in rows:
            command = self._commands[row]
            self._editors[command.command_id].setKeySequence(QKeySequence())

    def _restore_defaults(self) -> None:
        for command in self._commands:
            self._editors[command.command_id].setKeySequence(
                QKeySequence(str(self._defaults.get(command.command_id, "")))
            )

    def _accept_if_valid(self) -> None:
        seen: dict[str, UserCommand] = {}
        for command in self._commands:
            text = self._editors[command.command_id].keySequence().toString(
                QKeySequence.SequenceFormat.PortableText
            )
            if not text:
                continue
            if text in self._reserved:
                QMessageBox.warning(
                    self,
                    "Shortcut taken",
                    f"{QKeySequence(text).toString(QKeySequence.SequenceFormat.NativeText)} is kept for "
                    f"{self._reserved[text]}; choose another key for "
                    f"{command.label}.",
                )
                return
            previous = seen.get(text)
            if previous is not None and not self._may_share(previous, command, text):
                QMessageBox.warning(
                    self,
                    "Shortcut conflict",
                    f"{text} is assigned to both {previous.label} and "
                    f"{command.label}.",
                )
                return
            seen.setdefault(text, command)
        self.accept()

    def _may_share(self, first: UserCommand, second: UserCommand, text: str) -> bool:
        """Whether two commands may keep one key: athina gives a few keys to
        two commands that work in different places (⌘I: the metadata in the
        Data Browser, cursor A in an image or graph window)."""
        return (
            self._defaults.get(first.command_id) == text
            and self._defaults.get(second.command_id) == text
        )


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
