"""Edit data: a table of a dataset's values (Data Browser right-click).

Images show one layer at a time (rows = y, columns = x, with ◀ / ▶ to move
through the layers); profiles show their axis and values. Edits change a
working copy; **Apply** writes it to the dataset (with a history entry),
**Revert** discards it.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from PyQt6.QtCore import QAbstractTableModel, QModelIndex, Qt, pyqtSignal
from PyQt6.QtGui import QFontDatabase, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from pyAthina.theme import set_button_role, set_label_role


def _number_text(value) -> str:
    value = float(value)
    if np.isnan(value):
        return "NaN"
    return f"{value:.7g}"


def _parse_number(text) -> float:
    text = str(text).strip()
    if text.casefold() in {"nan", ""}:
        return float("nan")
    return float(text.replace(",", "."))


class _ValuesModel(QAbstractTableModel):
    """A 2D (layer) or 1D (profile) view of the editor's working copy."""

    edited = pyqtSignal()

    def __init__(self, editor: "DataEditorWindow") -> None:
        super().__init__(editor)
        self.editor = editor

    # shape -----------------------------------------------------------------
    def rowCount(self, parent=QModelIndex()) -> int:  # noqa: N802 (Qt API)
        if parent.isValid():
            return 0
        values = self.editor.values
        return int(values.shape[1] if values.ndim == 3 else values.shape[0])

    def columnCount(self, parent=QModelIndex()) -> int:  # noqa: N802
        if parent.isValid():
            return 0
        values = self.editor.values
        return int(values.shape[2]) if values.ndim == 3 else 1

    def _cell(self, index: QModelIndex):
        values = self.editor.values
        if values.ndim == 3:
            return (self.editor.layer, index.row(), index.column())
        return (index.row(),)

    # values ----------------------------------------------------------------
    def data(self, index: QModelIndex, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole):
            return _number_text(self.editor.values[self._cell(index)])
        if role == Qt.ItemDataRole.TextAlignmentRole:
            return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        return None

    def flags(self, index: QModelIndex):
        base = super().flags(index)
        return base | Qt.ItemFlag.ItemIsEditable if index.isValid() else base

    def setData(self, index: QModelIndex, value, role=Qt.ItemDataRole.EditRole) -> bool:  # noqa: N802
        if role != Qt.ItemDataRole.EditRole or not index.isValid():
            return False
        try:
            number = _parse_number(value)
        except ValueError:
            return False
        self.editor.set_value(self._cell(index), number)
        self.dataChanged.emit(index, index)
        self.edited.emit()
        return True

    def headerData(self, section: int, orientation, role=Qt.ItemDataRole.DisplayRole):  # noqa: N802
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        values = self.editor.values
        if values.ndim == 1:
            if orientation == Qt.Orientation.Horizontal:
                return "Value"
            return self.editor.axis_label("x", section)
        axis = "x" if orientation == Qt.Orientation.Horizontal else "y"
        return self.editor.axis_label(axis, section)

    def refresh(self) -> None:
        self.beginResetModel()
        self.endResetModel()


class DataEditorWindow(QMainWindow):
    """Table editor for one dataset.

    ``apply_callback(values)`` writes the edited values to the dataset and
    returns True when it succeeded.
    """

    def __init__(
        self,
        name: str,
        values: np.ndarray,
        coordinates: dict[str, np.ndarray],
        apply_callback: Callable[[np.ndarray], bool],
        *,
        start_layer: int = 0,
        parent=None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.name = str(name)
        self.setWindowTitle(f"Edit data – {self.name}")
        self.resize(760, 560)
        self.values = np.array(values, copy=True)
        self.coordinates = {key: np.asarray(value) for key, value in coordinates.items()}
        self._apply_callback = apply_callback
        self.layer = 0
        self.changed_cells = 0
        self._changed = np.zeros(self.values.shape, dtype=bool)

        central = QWidget()
        layout = QVBoxLayout(central)
        top = QHBoxLayout()
        self.btn_previous = QPushButton("◀")
        self.btn_previous.setToolTip("Previous layer")
        self.spin_layer = QSpinBox()
        self.btn_next = QPushButton("▶")
        self.btn_next.setToolTip("Next layer")
        layers = self.values.shape[0] if self.values.ndim == 3 else 1
        self.spin_layer.setRange(0, max(0, layers - 1))
        self.spin_layer.setSuffix(f"/{max(0, layers - 1)}")
        self.spin_layer.setPrefix("Layer ")
        for button in (self.btn_previous, self.btn_next):
            button.setFixedWidth(34)
            set_button_role(button, "neutral", padding="2px 6px")
        top.addWidget(self.btn_previous)
        top.addWidget(self.spin_layer)
        top.addWidget(self.btn_next)
        for widget in (self.btn_previous, self.spin_layer, self.btn_next):
            widget.setVisible(layers > 1)
        self.lbl_info = QLabel()
        set_label_role(self.lbl_info, "hint")
        top.addSpacing(12)
        top.addWidget(self.lbl_info, stretch=1)

        self.model = _ValuesModel(self)
        self.table = QTableView()
        self.table.setModel(self.model)
        self.table.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.table.horizontalHeader().setDefaultSectionSize(84)
        self.table.verticalHeader().setDefaultSectionSize(22)

        bottom = QHBoxLayout()
        self.lbl_changes = QLabel("No changes")
        set_label_role(self.lbl_changes, "hint")
        self.btn_revert = QPushButton("Revert")
        self.btn_revert.setToolTip("Discard the changes not applied yet")
        set_button_role(self.btn_revert, "neutral", padding="3px 12px")
        self.btn_apply = QPushButton("Apply")
        self.btn_apply.setToolTip("Write the changes to the dataset")
        set_button_role(self.btn_apply, "primary", padding="3px 14px")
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
        QShortcut(QKeySequence("Ctrl+Return"), self).activated.connect(self.apply)

        self._original = np.array(values, copy=True)
        self.set_layer(start_layer)
        self._update_state()

    # ------------------------------------------------------------- layers
    def set_layer(self, layer: int) -> None:
        if self.values.ndim != 3:
            self.layer = 0
        else:
            self.layer = max(0, min(int(layer), self.values.shape[0] - 1))
        self.spin_layer.blockSignals(True)
        self.spin_layer.setValue(self.layer)
        self.spin_layer.blockSignals(False)
        self.btn_previous.setEnabled(self.layer > 0)
        self.btn_next.setEnabled(
            self.values.ndim == 3 and self.layer < self.values.shape[0] - 1
        )
        z = self.coordinates.get("z")
        shape = "×".join(str(n) for n in self.values.shape)
        info = f"{shape}  {self.values.dtype}"
        if self.values.ndim == 3 and z is not None and len(z) > self.layer:
            info += f"   z = {_number_text(z[self.layer])}"
        self.lbl_info.setText(info)
        self.model.refresh()

    def axis_label(self, axis: str, index: int) -> str:
        coords = self.coordinates.get(axis)
        if coords is not None and index < len(coords):
            # Short coordinates keep the column titles readable.
            return f"{index} ({float(coords[index]):.4g})"
        return str(index)

    # -------------------------------------------------------------- edits
    def set_value(self, cell: tuple, number: float) -> None:
        if np.issubdtype(self.values.dtype, np.integer) and not (
            np.isfinite(number)
            and float(number).is_integer()
            and np.iinfo(self.values.dtype).min <= number <= np.iinfo(self.values.dtype).max
        ):
            # Do not truncate or wrap: switch the copy to floating point.
            self.values = self.values.astype(np.float64)
        self.values[cell] = number
        self._changed[cell] = not np.array_equal(
            np.asarray(self.values[cell], dtype=np.float64),
            np.asarray(self._original[cell], dtype=np.float64),
            equal_nan=True,
        )

    def has_changes(self) -> bool:
        return bool(self._changed.any()) or self.values.dtype != self._original.dtype

    def _update_state(self) -> None:
        count = int(self._changed.sum())
        self.changed_cells = count
        self.lbl_changes.setText(
            f"{count} value(s) changed, not applied yet" if count else "No changes"
        )
        self.btn_apply.setEnabled(self.has_changes())
        self.btn_revert.setEnabled(self.has_changes())
        title = f"Edit data – {self.name}"
        self.setWindowTitle(f"{title} *" if count else title)

    def revert(self) -> None:
        self.values = np.array(self._original, copy=True)
        self._changed[...] = False
        self.model.refresh()
        self._update_state()

    def apply(self) -> bool:
        if not self.has_changes():
            return True
        if not self._apply_callback(np.array(self.values, copy=True)):
            return False
        self._original = np.array(self.values, copy=True)
        self._changed[...] = False
        self._update_state()
        return True

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if self.has_changes():
            answer = QMessageBox.question(
                self,
                "Edit data",
                f"Apply the changes to {self.name} before closing?",
                QMessageBox.StandardButton.Save
                | QMessageBox.StandardButton.Discard
                | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Save,
            )
            if answer == QMessageBox.StandardButton.Cancel:
                event.ignore()
                return
            if answer == QMessageBox.StandardButton.Save and not self.apply():
                event.ignore()
                return
        super().closeEvent(event)
