"""Edit data: a table of a dataset's values (Data Browser right-click).

Images show one layer at a time (rows = y, columns = x, with ◀ / ▶ to move
through the layers); profiles show their axis and values. Only the changed
cells are kept (next to a reference to the data, never a full copy), so the
table also works for large stacks. **Apply** writes them to the dataset
(with a history entry), **Revert** discards them.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable

import numpy as np
from PyQt6.QtCore import QAbstractTableModel, QModelIndex, Qt, pyqtSignal
from PyQt6.QtGui import QFont, QFontDatabase, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QAbstractItemDelegate,
    QAbstractItemView,
    QApplication,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QStyledItemDelegate,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from pyathina.formatting import plain_number
from pyathina.icons import set_icon
from pyathina.theme import set_button_role, set_label_role
from pyathina.toolbar import ToolButton
from pyathina.qt_signals import signals_blocked

_INTEGER_TEXT = re.compile(r"[+-]?\d+")


def _is_integer_value(value) -> bool:
    return isinstance(value, (bool, np.bool_, int, np.integer))


def _display_text(value) -> str:
    """Short text for the table; the cell editor shows the exact value."""
    if _is_integer_value(value):
        return str(int(value))
    value = float(value)
    if math.isnan(value):
        return "NaN"
    return f"{value:.7g}"


def _exact_text(value) -> str:
    """Text that reads back as exactly the same value."""
    if _is_integer_value(value):
        return str(int(value))
    if not isinstance(value, np.floating):
        value = np.float64(value)
    if np.isnan(value):
        return "NaN"
    # NumPy prints the shortest text that reads back to the same value in
    # the value's own precision (0.1 for float32 0.1, not 0.10000000149).
    return str(value)


def _position_text(coords: np.ndarray, index: int) -> str:
    """The position in a row's or column's title: four digits, to stay short,
    and more where these do not tell it from the next (778 and 778.05 eV both
    read 778)."""
    value = float(coords[index])
    steps = np.abs(np.diff(np.asarray(coords[max(0, index - 1) : index + 2], dtype=np.float64)))
    steps = steps[np.isfinite(steps) & (steps > 0.0)]
    digits = 4
    if steps.size and value != 0.0 and math.isfinite(value):
        places = math.floor(math.log10(abs(value))) - math.floor(math.log10(float(np.min(steps))))
        digits = min(max(4, places + 2), 12)
    return f"{value:.{digits}g}"


def _parse_number(text) -> int | float:
    """A typed number (plain_number): integers stay exact, "NaN" or an empty
    cell is NaN."""
    text = plain_number(text)
    if text.casefold() in {"nan", ""}:
        return float("nan")
    if not _INTEGER_TEXT.fullmatch(text):
        number = float(text)
        # 1e400 is read as infinity, and 1e-400 as 0: neither was typed.
        if math.isinf(number) and "inf" not in text.casefold():
            raise OverflowError(text)
        if number == 0.0 and re.search("[1-9]", re.split("[eE]", text)[0]):
            raise OverflowError(text)
        return number
    number = int(text)
    float(number)  # an OverflowError here, not at Apply: no data can hold it
    return number


def _fits(dtype: np.dtype, number) -> bool:
    """Whether ``number`` can be stored in ``dtype`` without changing it."""
    try:
        if np.issubdtype(dtype, np.bool_):
            return number in (0, 1)
        if np.issubdtype(dtype, np.integer):
            if isinstance(number, float):
                if not math.isfinite(number) or not number.is_integer():
                    return False
                number = int(number)
            info = np.iinfo(dtype)
            return int(info.min) <= int(number) <= int(info.max)
        if np.issubdtype(dtype, np.floating):
            value = float(number)
            # NaN and infinities exist in every floating-point type.
            if not math.isfinite(value):
                return True
            if abs(value) > float(np.finfo(dtype).max):
                return False
            return not value or bool(dtype.type(value))  # one too small became 0
    except (OverflowError, TypeError, ValueError):
        return False
    return False


def _same_number(first, second) -> bool:
    try:
        if first == second:
            return True
        return math.isnan(float(first)) and math.isnan(float(second))
    except (OverflowError, TypeError, ValueError):
        return False


class _ValuesModel(QAbstractTableModel):
    """A 2D (layer) or 1D (profile) view of the data with the edits on top."""

    edited = pyqtSignal()

    def __init__(self, editor: "DataEditorWindow") -> None:
        super().__init__(editor)
        self.editor = editor
        self._edited_font: QFont | None = None

    # shape -----------------------------------------------------------------
    def rowCount(self, parent=QModelIndex()) -> int:  # noqa: N802 (Qt API)
        if parent.isValid():
            return 0
        shape = self.editor.shape
        return int(shape[1] if len(shape) == 3 else shape[0])

    def columnCount(self, parent=QModelIndex()) -> int:  # noqa: N802
        if parent.isValid():
            return 0
        shape = self.editor.shape
        return int(shape[2]) if len(shape) == 3 else 1

    def cell(self, index: QModelIndex) -> tuple:
        if len(self.editor.shape) == 3:
            return (self.editor.layer, index.row(), index.column())
        return (index.row(),)

    # values ----------------------------------------------------------------
    def data(self, index: QModelIndex, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        if role == Qt.ItemDataRole.DisplayRole:
            return _display_text(self.editor.value_at(self.cell(index)))
        if role == Qt.ItemDataRole.EditRole:
            return _exact_text(self.editor.value_at(self.cell(index)))
        if role == Qt.ItemDataRole.TextAlignmentRole:
            return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        if role == Qt.ItemDataRole.FontRole and self.editor.is_edited(self.cell(index)):
            if self._edited_font is None:
                self._edited_font = QFont(self.editor.table.font())
                self._edited_font.setBold(True)
            return self._edited_font
        return None

    def flags(self, index: QModelIndex):
        base = super().flags(index)
        return base | Qt.ItemFlag.ItemIsEditable if index.isValid() else base

    def setData(self, index: QModelIndex, value, role=Qt.ItemDataRole.EditRole) -> bool:  # noqa: N802
        if role != Qt.ItemDataRole.EditRole or not index.isValid():
            return False
        try:
            number = _parse_number(value)
        except OverflowError:
            self.editor.refusal = "Not changed: that number is too large or too small to be stored"
            return False
        except ValueError:
            self.editor.refusal = "Not changed: that is no number"
            return False
        self.editor.refusal = ""
        if self.editor.set_value(self.cell(index), number):
            self.dataChanged.emit(index, index)
            self.edited.emit()
        return True

    def headerData(self, section: int, orientation, role=Qt.ItemDataRole.DisplayRole):  # noqa: N802
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if len(self.editor.shape) == 1:
            if orientation == Qt.Orientation.Horizontal:
                return "Value"
            return self.editor.axis_label("x", section)
        axis = "x" if orientation == Qt.Orientation.Horizontal else "y"
        return self.editor.axis_label(axis, section)

    def refresh(self) -> None:
        self.beginResetModel()
        self.endResetModel()


class _CellDelegate(QStyledItemDelegate):
    """Tells the window when a cell editor opens (a value may be pending)."""

    editor_opened = pyqtSignal()

    def createEditor(self, parent, option, index):  # noqa: N802 (Qt API)
        editor = super().createEditor(parent, option, index)
        self.editor_opened.emit()
        return editor


class DataEditorWindow(QMainWindow):
    """Table editor for one dataset.

    ``apply_callback(values, changed)`` writes ``values`` (a new array the
    caller may keep) to the dataset and returns True when it succeeded;
    ``changed`` is the number of edited values.
    """

    closed = pyqtSignal(object)
    # The typed changes were discarded: the dataset may hold other values by now.
    reverted = pyqtSignal(object)

    def __init__(
        self,
        name: str,
        values: np.ndarray,
        coordinates: dict[str, np.ndarray],
        apply_callback: Callable[[np.ndarray, int], bool],
        *,
        start_layer: int = 0,
        parent=None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.name = str(name)
        self.setWindowTitle(f"Edit data – {self.name}")
        self.resize(760, 560)
        # A reference, not a copy: edits are kept apart in ``_edits``.
        self._source = np.asarray(values)
        self._edits: dict[tuple, int | float] = {}
        self.coordinates = {key: np.asarray(value) for key, value in coordinates.items()}
        self._apply_callback = apply_callback
        self.layer = 0
        self.changed_cells = 0
        self.refusal = ""  # why the last value typed was not taken

        central = QWidget()
        layout = QVBoxLayout(central)
        top = QHBoxLayout()
        self.btn_previous = QPushButton()
        set_icon(self.btn_previous, "chevron-left", size=14)
        self.btn_previous.setToolTip("Previous layer")
        self.spin_layer = QSpinBox()
        self.btn_next = QPushButton()
        set_icon(self.btn_next, "chevron-right", size=14)
        self.btn_next.setToolTip("Next layer")
        self.spin_layer.setPrefix("Layer ")
        for button in (self.btn_previous, self.btn_next):
            button.setFixedWidth(34)
            set_button_role(button, "neutral", padding="2px 6px")
        top.addWidget(self.btn_previous)
        top.addWidget(self.spin_layer)
        top.addWidget(self.btn_next)
        self._fit_layers()
        self.lbl_info = QLabel()
        set_label_role(self.lbl_info, "hint")
        top.addSpacing(12)
        top.addWidget(self.lbl_info, stretch=1)

        self.table = QTableView()
        self.model = _ValuesModel(self)
        self.table.setModel(self.model)
        self._delegate = _CellDelegate(self.table)
        self.table.setItemDelegate(self._delegate)
        self.table.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        copy = QShortcut(QKeySequence(QKeySequence.StandardKey.Copy), self.table)
        copy.setContext(Qt.ShortcutContext.WidgetShortcut)
        copy.activated.connect(self._copy_cell)
        self.table.horizontalHeader().setDefaultSectionSize(84)
        self.table.verticalHeader().setDefaultSectionSize(22)

        bottom = QHBoxLayout()
        self.lbl_changes = QLabel("No changes")
        set_label_role(self.lbl_changes, "hint")
        self.lbl_changes.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.btn_revert = ToolButton(
            "Revert", "restore", tooltip="Discard the changes not applied yet"
        )
        self.btn_apply = ToolButton(
            "Apply", "check", primary=True,
            tooltip="Write the changes to the dataset",
        )
        bottom.addWidget(self.lbl_changes, stretch=1)
        bottom.addWidget(self.btn_revert)
        bottom.addWidget(self.btn_apply)

        layout.addLayout(top)
        layout.addWidget(self.table, stretch=1)
        layout.addLayout(bottom)
        self.setCentralWidget(central)

        self.btn_previous.clicked.connect(lambda: self.set_layer(self.layer - 1))
        self.btn_next.clicked.connect(lambda: self.set_layer(self.layer + 1))
        self.spin_layer.valueChanged.connect(self.set_layer)
        self.btn_apply.clicked.connect(self.apply)
        self.btn_revert.clicked.connect(self.revert)
        self.model.edited.connect(self._update_state)
        # While a cell is being typed, Apply stores and applies it.
        self._delegate.editor_opened.connect(lambda: self.btn_apply.setEnabled(True))
        self._delegate.closeEditor.connect(lambda *_args: self._update_state())
        for keys in ("Ctrl+Return", "Ctrl+Enter"):
            QShortcut(QKeySequence(keys), self).activated.connect(self.apply)

        self.set_layer(start_layer)
        self._update_state()

    # ------------------------------------------------------------- shape
    @property
    def shape(self) -> tuple:
        return tuple(self._source.shape)

    @property
    def dtype(self) -> np.dtype:
        return self._source.dtype

    # ------------------------------------------------------------- layers
    def _fit_layers(self) -> None:
        """The layer box for as many layers as the data have."""
        layers = self.shape[0] if len(self.shape) == 3 else 1
        with signals_blocked(self.spin_layer):
            self.spin_layer.setRange(0, max(0, layers - 1))
        self.spin_layer.setSuffix(f"/{max(0, layers - 1)}")
        for widget in (self.btn_previous, self.spin_layer, self.btn_next):
            widget.setVisible(layers > 1)

    def set_layer(self, layer: int) -> None:
        self.commit_pending_edit()
        if len(self.shape) != 3:
            self.layer = 0
        else:
            self.layer = max(0, min(int(layer), self.shape[0] - 1))
        with signals_blocked(self.spin_layer):
            self.spin_layer.setValue(self.layer)
        self.btn_previous.setEnabled(self.layer > 0)
        self.btn_next.setEnabled(len(self.shape) == 3 and self.layer < self.shape[0] - 1)
        self.model.refresh()
        self._update_info()

    def _update_info(self) -> None:
        z = self.coordinates.get("z")
        info = f"{'×'.join(str(n) for n in self.shape)}  {self.dtype}"
        result = self.result_dtype()
        if result != self.dtype:
            info += f" → {result}"
        if len(self.shape) == 3 and z is not None and len(z) > self.layer:
            info += f"   z = {_display_text(z[self.layer])}"
        self.lbl_info.setText(info)

    def axis_label(self, axis: str, index: int) -> str:
        coords = self.coordinates.get(axis)
        if coords is not None and index < len(coords):
            return f"{index} ({_position_text(coords, index)})"
        return str(index)

    # -------------------------------------------------------------- edits
    def value_at(self, cell: tuple):
        if cell in self._edits:
            return self._edits[cell]
        return self._source[cell]

    def is_edited(self, cell: tuple) -> bool:
        return cell in self._edits

    def _matches_source(self, cell: tuple, number) -> bool:
        if not _fits(self.dtype, number):
            return False
        try:
            stored = self.dtype.type(number)
        except (OverflowError, TypeError, ValueError):
            return False
        return _same_number(stored, self._source[cell])

    def set_value(self, cell: tuple, number) -> bool:
        """Record a typed value; returns True if the cell changed.

        Leaving a cell with its own value (opening it and pressing Return)
        is no change, and typing the original value back removes the edit.
        """
        if cell in self._edits:
            if _same_number(self._edits[cell], number):
                return False
        elif self._matches_source(cell, number):
            return False
        if self._matches_source(cell, number):
            del self._edits[cell]
        else:
            self._edits[cell] = number
        return True

    def result_dtype(self) -> np.dtype:
        """The data type after Apply: the data's own type, or float64 when an
        edit does not fit it (a fraction or NaN in integer data, a value out
        of range, one that would be 0), so nothing is cut off or wrapped."""
        if all(_fits(self.dtype, number) for number in self._edits.values()):
            return self.dtype
        return np.dtype(np.float64)

    def edited_values(self) -> np.ndarray:
        """A new array: the data with the edits applied."""
        result = np.array(self._source, dtype=self.result_dtype(), copy=True)
        for cell, number in self._edits.items():
            result[cell] = number
        return result

    def set_dataset_name(self, name: str) -> None:
        """The dataset was renamed (the window edits it by its id)."""
        chunk = getattr(self, "chunk", None)
        self.name = str(name) if chunk is None else f"{name} (chunk {chunk})"
        self._update_state()

    def has_changes(self) -> bool:
        return bool(self._edits)

    def commit_pending_edit(self) -> None:
        """Store a value that is still being typed in a cell.

        Apply, ⌘↵, changing layer or closing would otherwise miss it (the
        cell only stores its text when it is left)."""
        if self.table.state() != QAbstractItemView.State.EditingState:
            return
        editor = self.table.indexWidget(self.table.currentIndex())
        if editor is None:
            return
        delegate = self.table.itemDelegate()
        delegate.commitData.emit(editor)
        delegate.closeEditor.emit(editor, QAbstractItemDelegate.EndEditHint.NoHint)

    def show_values(self, values) -> None:
        """Other values, with nothing typed waiting: the dataset changed
        elsewhere, its size too maybe (binned, cropped)."""
        self.commit_pending_edit()
        self._source = np.asarray(values)
        self._fit_layers()
        self.set_layer(self.layer)
        self._update_state()

    def show_axes(self, coordinates: dict[str, np.ndarray]) -> None:
        """Other axis values for the headers (SetScale); a cell being typed
        stays open."""
        self.coordinates = {key: np.asarray(value) for key, value in coordinates.items()}
        for orientation, count in (
            (Qt.Orientation.Horizontal, self.model.columnCount()),
            (Qt.Orientation.Vertical, self.model.rowCount()),
        ):
            self.model.headerDataChanged.emit(orientation, 0, count - 1)
        self._update_info()

    def _update_state(self) -> None:
        count = len(self._edits)
        self.changed_cells = count
        changes = f"{count} value(s) changed, not applied yet" if count else "No changes"
        self.lbl_changes.setText(f"{self.refusal}. {changes}" if self.refusal else changes)
        self.btn_apply.setEnabled(bool(count))
        self.btn_revert.setEnabled(bool(count))
        title = f"Edit data – {self.name}"
        self.setWindowTitle(f"{title} *" if count else title)
        self._update_info()

    def _copy_cell(self) -> None:
        """⌘C: the cell's whole value (Qt copied the 7 digits shown)."""
        text = self.table.currentIndex().data(Qt.ItemDataRole.EditRole)
        if text is not None:
            QApplication.clipboard().setText(text)

    def revert(self) -> None:
        self.commit_pending_edit()
        self._edits.clear()
        self.refusal = ""
        self.model.refresh()
        self._update_state()
        self.reverted.emit(self)

    def discard_changes(self) -> None:
        """Forget unapplied edits, including a cell still being typed (before
        closing without asking)."""
        if self.table.state() == QAbstractItemView.State.EditingState:
            editor = self.table.indexWidget(self.table.currentIndex())
            if editor is not None:
                self.table.itemDelegate().closeEditor.emit(
                    editor, QAbstractItemDelegate.EndEditHint.RevertModelCache
                )
        self._edits.clear()
        self.refusal = ""
        self._update_state()

    def apply(self) -> bool:
        self.commit_pending_edit()
        if not self.has_changes():
            return True
        values = self.edited_values()
        if not self._apply_callback(values, len(self._edits)):
            return False
        # The dataset now holds these values; nothing is pending.
        self._source = values
        self._edits.clear()
        self.refusal = ""
        self.model.refresh()
        self._update_state()
        return True

    def settle_changes(self) -> bool:
        """Apply the unapplied changes or drop them, as the user says; False
        when neither happened (Cancel, or they could not be applied)."""
        self.commit_pending_edit()
        if not self.has_changes():
            return True
        answer = QMessageBox.question(
            self,
            "Edit data",
            f"Apply the changes to {self.name} before closing?",
            QMessageBox.StandardButton.Save
            | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Save,
        )
        if answer == QMessageBox.StandardButton.Save:
            return self.apply()
        if answer != QMessageBox.StandardButton.Discard:
            return False
        self.revert()
        return True

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if not self.settle_changes():
            event.ignore()
            return
        self.closed.emit(self)
        super().closeEvent(event)
