"""Floating keyboard-shortcut cheatsheet.

The list is rebuilt each time the panel is shown, from pyathina's command
registry plus a few fixed keys and mouse actions, so shortcuts the user has
changed in the shortcut editor always appear as they currently are.
"""

from __future__ import annotations

from dataclasses import dataclass

from PyQt6.QtCore import QEvent, Qt, pyqtSignal
from PyQt6.QtGui import QAction, QKeySequence
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pyathina.theme import set_button_role, set_label_role, tabular_digits

# Command categories in display order; anything else follows alphabetically.
CATEGORY_ORDER = (
    "Data Browser",
    "Data",
    "Graph",
    "Image processing",
    "Drift correction",
    "Plot",
    "Profilers",
    "Measurements",
    "Magnetism/FE",
    "References",
    "Workspace",
    "Help",
)
GENERAL_CATEGORY = "General"
MOUSE_CATEGORY = "Mouse and other keys"


@dataclass(frozen=True)
class CheatsheetEntry:
    category: str
    keys: str
    description: str
    sequence: str = ""  # portable key sequence, e.g. "Ctrl+Shift+N"


_SHIFT = Qt.KeyboardModifier.ShiftModifier
_CTRL = Qt.KeyboardModifier.ControlModifier  # ⌘ on macOS
_META = Qt.KeyboardModifier.MetaModifier  # ⌃ on macOS
_ALT = Qt.KeyboardModifier.AltModifier  # ⌥ on macOS
_MODIFIER_WORDS = {
    "shift": _SHIFT,
    "⇧": _SHIFT,
    "cmd": _CTRL,
    "command": _CTRL,
    "⌘": _CTRL,
    "ctrl": _CTRL,
    "control": _META,
    "⌃": _META,
    "meta": _META,
    "alt": _ALT,
    "opt": _ALT,
    "option": _ALT,
    "⌥": _ALT,
}
_KEY_WORDS = {
    "enter": "Return",
    "return": "Return",
    "↵": "Return",
    "space": "Space",
    "esc": "Esc",
    "escape": "Esc",
    "delete": "Backspace",
    "backspace": "Backspace",
    "⌫": "Backspace",
    "del": "Del",
}


def _modifier_value(modifiers) -> int:
    return int(modifiers.value) if hasattr(modifiers, "value") else int(modifiers)


def parse_key_query(text: str):
    """Read a typed combination such as "shift+d", "cmd n" or "⇧⌘N".

    Returns (modifiers, key, exact): key may be None for modifiers only.
    ``exact`` False means "at least these modifiers" (a single typed
    character: "e" finds E, ⇧E, ⌘E…, "E" finds the ⇧E shortcuts).
    Returns None when the text is not a key (it is then searched as text).
    """
    raw = str(text).strip()
    if len(raw) == 1 and raw.isprintable() and raw not in "⇧⌘⌃⌥+":
        sequence = QKeySequence.fromString(
            raw.upper() if raw.isalpha() else raw,
            QKeySequence.SequenceFormat.PortableText,
        )
        if not sequence.isEmpty():
            shifted = raw.isalpha() and raw.isupper()
            modifiers = _modifier_value(_SHIFT) if shifted else 0
            return modifiers, int(sequence[0].key()), False
    query = raw.casefold()
    if not query:
        return None
    for symbol in "⇧⌘⌃⌥":
        query = query.replace(symbol, f" {symbol} ")
    tokens = [token for token in query.replace("+", " ").split() if token]
    modifiers = 0
    key_tokens = []
    for token in tokens:
        if token in _MODIFIER_WORDS:
            modifiers |= _modifier_value(_MODIFIER_WORDS[token])
        else:
            key_tokens.append(token)
    if len(key_tokens) > 1:
        return None
    if not key_tokens:
        return (modifiers, None, False) if modifiers else None
    token = key_tokens[0]
    if not modifiers and len(token) > 1 and token not in _KEY_WORDS:
        return None  # an ordinary word such as "drift"
    name = _KEY_WORDS.get(token, token.upper() if len(token) == 1 else token)
    sequence = QKeySequence.fromString(
        name, QKeySequence.SequenceFormat.PortableText
    )
    if sequence.isEmpty():
        return None
    key = int(sequence[0].key())
    return modifiers, key, True


def _sequence_parts(sequence: str) -> tuple[int, int] | None:
    combo = QKeySequence.fromString(
        str(sequence), QKeySequence.SequenceFormat.PortableText
    )
    if combo.isEmpty():
        return None
    first = combo[0]
    return _modifier_value(first.keyboardModifiers()), int(first.key())


def native_shortcut_text(sequence: str) -> str:
    """Show a portable key sequence the way the platform writes it (⌘, ⇧…)."""
    return QKeySequence(str(sequence)).toString(
        QKeySequence.SequenceFormat.NativeText
    )


def _filter_hint() -> str:
    command = native_shortcut_text("Ctrl+A")[:-1].rstrip("+")  # ⌘ or Ctrl
    return f"Filter: type drift or shift+d, or press a {command} shortcut"


def general_entries() -> list[CheatsheetEntry]:
    """Keys and mouse actions that are not editable commands."""
    keys = [
        ("Ctrl+K", "Search and run any command"),
        ("Ctrl+N", "New experiment (File > New Experiment)"),
        ("Ctrl+O", "Open an experiment, athina's or Igor's (File > Open Experiment…)"),
        ("Ctrl+S", "Save the experiment (File > Save Experiment)"),
        ("Ctrl+Shift+S", "Save the experiment under a new name (File > Save Experiment As…)"),
        ("Ctrl+Shift+I", "Import files, stacks and folders (File > Import > Import Window…)"),
        ("Ctrl+C", "Copy the front graph or image, with axes"),
        (
            "Ctrl+A",
            "Autoscale the image or graph under the mouse (drawing tools "
            "open: select all drawn objects)",
        ),
        (
            "Ctrl+Z",
            "Undo in the front window (Edit > Undo): previous view of an "
            "image or graph, the last move in the Data Browser, drawing while "
            "the drawing tools are open, Peak fitting and sum rules steps",
        ),
        ("Ctrl+Shift+Z", "Redo in the front window (Edit > Redo)"),
        (
            "Ctrl+Backspace",
            "In an image window: close it and remove its dataset, with its "
            "backup (asks first)",
        ),
        ("Ctrl+,", "Preferences (appearance, display defaults)"),
    ]
    entries = [
        CheatsheetEntry(
            GENERAL_CATEGORY,
            native_shortcut_text(key),
            text,
            sequence=key,
        )
        for key, text in keys
    ]
    shift = native_shortcut_text("Shift+A")[:-1] or "Shift+"
    option = native_shortcut_text("Alt+A")[:-1] or "Alt+"
    entries.extend(
        [
            CheatsheetEntry(
                MOUSE_CATEGORY,
                "Drag",
                "Draw a marquee on an image or graph",
            ),
            CheatsheetEntry(
                MOUSE_CATEGORY,
                "Click in marquee",
                "Marquee menu: Expand, Shrink, Z-profile, ROI stats, Partition…",
            ),
            CheatsheetEntry(
                MOUSE_CATEGORY,
                "Click in ROI",
                "ROI menu: Z-profile, Save ROI, ROI stats, Remove ROI…",
            ),
            CheatsheetEntry(
                MOUSE_CATEGORY,
                "Click outside marquee",
                "Remove the marquee",
            ),
            CheatsheetEntry(
                MOUSE_CATEGORY,
                "Double-click",
                "Autoscale an image or graph",
            ),
            CheatsheetEntry(
                MOUSE_CATEGORY,
                "Double-click a curve of a profile",
                "The Curves window: color, mode, line, markers, offset and multiplier",
            ),
            CheatsheetEntry(
                MOUSE_CATEGORY,
                "Hold the mouse on a curve of a profile, then drag",
                f"Move the curve ({shift.rstrip('+')}: one direction, {option.rstrip('+')}: its size, Esc: back)",
            ),
            CheatsheetEntry(
                MOUSE_CATEGORY,
                "Double-click an axis of a graph",
                "Title, range, scale, ticks, grid, decimals and frame",
            ),
            CheatsheetEntry(
                MOUSE_CATEGORY,
                f"{shift}Drag",
                "Draw a rectangular ROI on an image",
            ),
            CheatsheetEntry(
                MOUSE_CATEGORY,
                f"{shift}Click outside ROI",
                "Remove the ROI (any shape)",
            ),
            CheatsheetEntry(
                MOUSE_CATEGORY,
                f"{option}Drag",
                "Pan an image or graph",
            ),
            CheatsheetEntry(
                MOUSE_CATEGORY,
                "Scroll",
                "Step through the layers of a stack",
            ),
            CheatsheetEntry(
                MOUSE_CATEGORY,
                f"{shift}Scroll",
                "Zoom an image or graph",
            ),
            CheatsheetEntry(
                MOUSE_CATEGORY,
                native_shortcut_text("Esc"),
                "Cancel the shape being drawn (FFT filtering)",
                sequence="Esc",
            ),
        ]
    )
    return entries


def command_entries(commands, shortcuts: dict[str, str]) -> list[CheatsheetEntry]:
    """Entries for commands that currently have a shortcut."""
    entries = []
    for command in commands:
        sequence = shortcuts.get(command.command_id, "")
        if not sequence:
            continue
        entries.append(
            CheatsheetEntry(
                str(command.category),
                native_shortcut_text(sequence),
                str(command.label),
                sequence=str(sequence),
            )
        )
    return entries


def _category_key(category: str) -> tuple[int, str]:
    if category in CATEGORY_ORDER:
        return (0, f"{CATEGORY_ORDER.index(category):03d}")
    if category == GENERAL_CATEGORY:
        return (2, "")
    if category == MOUSE_CATEGORY:
        return (3, "")
    return (1, category.casefold())


class ShortcutCheatsheet(QWidget):
    """Small floating panel listing shortcuts by area, with a filter."""

    edit_requested = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent, Qt.WindowType.Tool)
        self.setWindowTitle("Keyboard shortcuts")
        self.resize(430, 560)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 10)
        layout.setSpacing(8)

        title = QLabel("Keyboard shortcuts")
        set_label_role(title, "title")
        layout.addWidget(title)

        self.filter_edit = QLineEdit()
        self.filter_edit.setPlaceholderText(
            _filter_hint()
        )
        self.filter_edit.setClearButtonEnabled(True)
        self.filter_edit.textChanged.connect(self._apply_filter)
        self.filter_edit.installEventFilter(self)
        self.btn_record = QPushButton("Press keys")
        self.btn_record.setCheckable(True)
        self.btn_record.setToolTip(
            f"Click, then press a shortcut (e.g. {native_shortcut_text('Shift+D')} or {native_shortcut_text('Alt+N')}) to find it. "
            "Esc cancels."
        )
        set_button_role(self.btn_record, "toggle", padding="3px 10px")
        self.btn_record.toggled.connect(self._record_toggled)
        filter_row = QHBoxLayout()
        filter_row.addWidget(self.filter_edit, stretch=1)
        filter_row.addWidget(self.btn_record)
        layout.addLayout(filter_row)

        self.tree = QTreeWidget()
        self.tree.setColumnCount(2)
        self.tree.setHeaderHidden(True)
        self.tree.setRootIsDecorated(False)
        self.tree.setIndentation(0)
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.tree.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.tree.setAlternatingRowColors(False)
        header = self.tree.header()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        tabular_digits(self.tree)
        layout.addWidget(self.tree, stretch=1)

        footer = QHBoxLayout()
        hint = QLabel(
            "Toggle this panel with " + native_shortcut_text("Ctrl+Shift+H")
        )
        set_label_role(hint, "hint")
        self.hint_label = hint
        self.btn_edit = QPushButton("Edit shortcuts…")
        set_button_role(self.btn_edit, "neutral", padding="3px 10px")
        self.btn_edit.clicked.connect(self.edit_requested)
        footer.addWidget(hint, stretch=1)
        footer.addWidget(self.btn_edit)
        layout.addLayout(footer)

        close_action = QAction(self)
        close_action.setShortcut(QKeySequence(Qt.Key.Key_Escape))
        close_action.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        close_action.triggered.connect(self.close)
        self.addAction(close_action)

        self._entries: list[CheatsheetEntry] = []

    def set_entries(
        self,
        entries: list[CheatsheetEntry],
        *,
        toggle_keys: str = "",
    ) -> None:
        self._entries = list(entries)
        if toggle_keys:
            self.hint_label.setText(f"Toggle this panel with {toggle_keys}")
        self.tree.clear()
        groups: dict[str, list[CheatsheetEntry]] = {}
        for entry in self._entries:
            groups.setdefault(entry.category, []).append(entry)
        for category in sorted(groups, key=_category_key):
            header = QTreeWidgetItem([category, ""])
            font = header.font(0)
            font.setBold(True)
            header.setFont(0, font)
            header.setFirstColumnSpanned(True)
            header.setFlags(Qt.ItemFlag.ItemIsEnabled)
            self.tree.addTopLevelItem(header)
            header.setFirstColumnSpanned(True)
            for entry in groups[category]:
                child = QTreeWidgetItem([entry.keys, entry.description])
                child.setData(0, Qt.ItemDataRole.UserRole, entry.sequence)
                child.setFlags(Qt.ItemFlag.ItemIsEnabled)
                child.setToolTip(1, entry.description)
                header.addChild(child)
            header.setExpanded(True)
        self._apply_filter()

    # Editing keys keep their usual meaning in the filter box.
    _EDITING_KEYS = {Qt.Key.Key_A, Qt.Key.Key_V, Qt.Key.Key_X, Qt.Key.Key_Z}

    def _record_toggled(self, recording: bool) -> None:
        self.filter_edit.setPlaceholderText(
            "Press a shortcut… (Esc cancels)"
            if recording
            else _filter_hint()
        )
        if recording:
            self.filter_edit.clear()
            self.filter_edit.setFocus(Qt.FocusReason.OtherFocusReason)

    def _captured_sequence(self, event) -> str:
        """Portable text for a key combination pressed in the filter.

        Normally only ⌘/⌃ combinations are captured, so ordinary typing
        (including capitals) still searches text. In "Press keys" mode any
        combination is captured, including ⇧ and ⌥ ones.
        """
        key = event.key()
        if key in {
            Qt.Key.Key_Shift,
            Qt.Key.Key_Control,
            Qt.Key.Key_Meta,
            Qt.Key.Key_Alt,
            Qt.Key.Key_unknown,
        }:
            return ""
        modifiers = event.modifiers() & (_SHIFT | _CTRL | _META | _ALT)
        if self.btn_record.isChecked():
            return QKeySequence(_modifier_value(modifiers) | int(key)).toString(
                QKeySequence.SequenceFormat.PortableText
            )
        if not modifiers & (_CTRL | _META):
            return ""
        if (
            key in self._EDITING_KEYS
            and modifiers & (_SHIFT | _META | _ALT) == Qt.KeyboardModifier(0)
        ):
            return ""
        return QKeySequence(_modifier_value(modifiers) | int(key)).toString(
            QKeySequence.SequenceFormat.PortableText
        )

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 (Qt API)
        if watched is self.filter_edit and event.type() in {
            QEvent.Type.ShortcutOverride,
            QEvent.Type.KeyPress,
        }:
            recording = self.btn_record.isChecked()
            if recording and event.key() == Qt.Key.Key_Escape:
                # Esc leaves recording instead of closing the panel.
                if event.type() == QEvent.Type.KeyPress:
                    self.btn_record.setChecked(False)
                event.accept()
                return event.type() == QEvent.Type.KeyPress
            sequence = self._captured_sequence(event)
            if sequence:
                if event.type() == QEvent.Type.KeyPress:
                    self._recorded_sequence = sequence
                    self.filter_edit.setText(native_shortcut_text(sequence))
                    self.btn_record.setChecked(False)
                event.accept()
                return event.type() == QEvent.Type.KeyPress
        return super().eventFilter(watched, event)

    @staticmethod
    def _matches_combo(child: QTreeWidgetItem, combo) -> bool:
        parts = _sequence_parts(child.data(0, Qt.ItemDataRole.UserRole) or "")
        if parts is None:
            return False
        modifiers, key, exact = combo
        entry_modifiers, entry_key = parts
        if key is not None and entry_key != key:
            return False
        if exact and key is not None:
            return entry_modifiers == modifiers
        # Modifiers only ("shift") or a single character: at least these.
        return entry_modifiers & modifiers == modifiers

    def entries(self) -> list[CheatsheetEntry]:
        return list(self._entries)

    def visible_descriptions(self) -> list[str]:
        """Descriptions currently shown (after filtering), for tests."""
        shown = []
        for index in range(self.tree.topLevelItemCount()):
            header = self.tree.topLevelItem(index)
            if header.isHidden():
                continue
            for row in range(header.childCount()):
                child = header.child(row)
                if not child.isHidden():
                    shown.append(child.text(1))
        return shown

    def _apply_filter(self, *_args) -> None:
        raw = self.filter_edit.text().strip()
        text = raw.casefold()
        recorded = getattr(self, "_recorded_sequence", "")
        if recorded and raw == native_shortcut_text(recorded):
            # A pressed key matches exactly, even without modifiers.
            parts = _sequence_parts(recorded)
            combo = None if parts is None else (*parts, True)
        else:
            self._recorded_sequence = ""
            combo = parse_key_query(raw)
        for index in range(self.tree.topLevelItemCount()):
            header = self.tree.topLevelItem(index)
            category_match = (
                combo is None
                and bool(text)
                and text in header.text(0).casefold()
            )
            any_visible = False
            for row in range(header.childCount()):
                child = header.child(row)
                if combo is not None:
                    match = self._matches_combo(child, combo)
                else:
                    match = (
                        not text
                        or category_match
                        or text in child.text(0).casefold()
                        or text in child.text(1).casefold()
                    )
                child.setHidden(not match)
                any_visible = any_visible or match
            header.setHidden(not any_visible)
