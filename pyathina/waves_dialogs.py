"""The Make/Edit data tab's dialogs: Igor Pro's Data menu (Make, Duplicate,
Redimension, Compose expression…) for athina's datasets.

Each dialog builds the Igor command its settings stand for and shows it as
it would be typed. **Do It** runs that command through athina's Igor
console (pyathina.igor_runtime), so the result is exactly what the command
gives there, and the console keeps it in its history; **To Console** puts it
on the console's command line; **Copy** copies it.

Waves are the datasets of the Data Browser: 1D waves are profiles, 2D
waves images, 3D waves stacks and 4D waves stacks of chunks, with rows,
columns, layers and chunks along x, y, z and t.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from PyQt6.QtCore import QSize, Qt
from PyQt6.QtGui import QAction, QFontDatabase, QGuiApplication
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pyathina.dataset_scaling import (
    AxisNow,
    AxisTyped,
    NUMBERS,
    START_AND_END,
    START_AND_STEP,
    STEP_AND_END,
    Scaling,
    axes_now,
    new_numbers,
    number_text,
    scaling_commands,
    scaling_for,
    value_attrs,
)
from pyathina.experiment import ExperimentItem
from pyathina.formatting import composed, plain_number
from pyathina.igor_runtime import SYMBOLS, _quote_name
from pyathina.plain_text import html_text, plain_label
from pyathina.shortcut_cheatsheet import native_shortcut_text
from pyathina.theme import set_button_role, set_label_role

# Igor's number types, as the dialogs offer them: (text, flags).
NUMBER_TYPES = (
    ("Single float 32 bit", ""),
    ("Double float 64 bit", "/D"),
    ("Signed integer 64 bit", "/L"),
    ("Signed integer 32 bit", "/I"),
    ("Signed integer 16 bit", "/W"),
    ("Signed integer 8 bit", "/B"),
    ("Unsigned integer 64 bit", "/L/U"),
    ("Unsigned integer 32 bit", "/I/U"),
    ("Unsigned integer 16 bit", "/W/U"),
    ("Unsigned integer 8 bit", "/B/U"),
)
_TYPE_OF_DTYPE = {
    "float32": 0, "float64": 1, "int64": 2, "int32": 3, "int16": 4, "int8": 5,
    "uint64": 6, "uint32": 7, "uint16": 8, "uint8": 9,
    "complex64": 0, "complex128": 1,
}
DIMENSION_NAMES = ("Rows", "Columns", "Layers", "Chunks")
DIMENSION_AXES = ("x", "y", "z", "t")


@dataclass
class WavesContext:
    """What the dialogs need from athina."""

    experiment: object
    runtime: object  # IgorRuntime: folder paths, Test, variables
    run: Callable[[str], str | None]  # None when it ran, else the error
    to_console: Callable[[str], None]
    help: Callable[[str], None]
    selected_ids: Callable[[], list[str]] = field(default=lambda: [])


# ------------------------------------------------------------------ waves
def igor_sizes(item: ExperimentItem) -> list[int]:
    """A dataset's size in Igor's order: rows, columns, layers, chunks (as
    many as it has dimensions)."""
    if item.profile is not None:
        return [int(item.profile.size)]
    shape = tuple(int(n) for n in item.full_stack.data.shape)
    if len(shape) == 4:
        return [shape[3], shape[2], shape[1], shape[0]]
    if shape[0] == 1:
        return [shape[2], shape[1]]
    return [shape[2], shape[1], shape[0]]


def item_dtype(item: ExperimentItem) -> np.dtype:
    values = item.profile.values if item.profile is not None else item.full_stack.data
    return np.dtype(values.dtype)


def is_complex(item: ExperimentItem) -> bool:
    return bool(np.issubdtype(item_dtype(item), np.complexfloating))


def wave_ref(runtime, item: ExperimentItem) -> str:
    """The wave as a command names it: its name in the current data folder,
    else its full path (``root:sub:'my wave'``). A name with an apostrophe
    cannot be quoted and is written as a string (``$"John's sample"``); x y z
    t and p q r s alone mean the destination's point, so they are quoted."""
    here = item.parent_id == runtime.current_folder()
    folder = "" if here else runtime.folder_text(item.parent_id)
    if "'" in item.name or (not here and "'" in runtime.experiment.folder_path(item.parent_id)):
        text = (folder + item.name).replace("\\", "\\\\").replace('"', '\\"')
        return f'$"{text}"'
    if item.name.casefold() in SYMBOLS:
        return f"{folder}'{item.name}'"
    return folder + _quote_name(item.name)


def name_text(name: str) -> str:
    """A new wave's name for a command (quoted when Igor needs it)."""
    text = str(name).strip()
    if not text:
        raise ValueError("Give a name.")
    if "'" in text or ":" in text or ";" in text or '"' in text:
        raise ValueError(f"'{text}': names cannot hold ' : ; or \".")
    return _quote_name(text)


def size_text(sizes: list[int]) -> str:
    """/N=n or /N=(rows,columns,…)."""
    if len(sizes) == 1:
        return f"/N={int(sizes[0])}"
    return "/N=(" + ",".join(str(int(n)) for n in sizes) + ")"


def describe(item: ExperimentItem) -> str:
    """'762 × 764, complex64' for a list's tooltip."""
    return " × ".join(str(n) for n in igor_sizes(item)) + f", {item_dtype(item)}"


class WaveList(QWidget):
    """The waves of a data folder, with a filter: Igor's wave lists."""

    def __init__(
        self,
        context: WavesContext,
        *,
        multiple: bool = True,
        accept: Callable[[ExperimentItem], bool] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.context = context
        self.accept = accept or (lambda item: True)
        self.only: list[str] | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self.cmb_folder = QComboBox()
        runtime = context.runtime
        for folder in context.experiment.folders():
            self.cmb_folder.addItem(runtime.folder_text(folder.folder_id), folder.folder_id)
        index = self.cmb_folder.findData(runtime.current_folder())
        self.cmb_folder.setCurrentIndex(max(0, index))
        self.edit_filter = QLineEdit()
        self.edit_filter.setPlaceholderText("Filter")
        self.edit_filter.setClearButtonEnabled(True)
        row.addWidget(QLabel("Data folder"))
        row.addWidget(self.cmb_folder, 2)
        row.addWidget(self.edit_filter, 1)
        layout.addLayout(row)
        self.list = QListWidget()
        self.list.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection
            if multiple
            else QAbstractItemView.SelectionMode.SingleSelection
        )
        self.list.setMinimumHeight(110)
        layout.addWidget(self.list, 1)
        self.cmb_folder.currentIndexChanged.connect(self.refresh)
        self.edit_filter.textChanged.connect(self.refresh)
        self.refresh()
        self.select_ids(context.selected_ids())

    def refresh(self, *_args) -> None:
        chosen = {item.item_id for item in self.items()}
        folder = self.cmb_folder.currentData()
        # Datasets of several folders: those that were asked for.
        only = self.only if self.only is not None else folder if isinstance(folder, list) else None
        self.cmb_folder.setEnabled(self.only is None)
        items = self.context.experiment.items(folder) if only is None else [
            item for item in map(self.context.experiment.get, only) if item is not None
        ]
        apart = len({item.parent_id for item in items}) > 1
        text = composed(self.edit_filter.text()).strip().casefold()
        self.list.blockSignals(True)
        self.list.clear()
        for item in items:
            if item.kind == "backup" or not self.accept(item):
                continue
            if text and text not in item.name.casefold():
                continue
            path = self.context.runtime.folder_text(item.parent_id) + item.name
            entry = QListWidgetItem(path if apart else item.name)
            entry.setData(Qt.ItemDataRole.UserRole, item.item_id)
            entry.setToolTip(describe(item) if only is None else f"{path}\n{describe(item)}")
            self.list.addItem(entry)
            entry.setSelected(item.item_id in chosen)
        self.list.blockSignals(False)
        self.list.itemSelectionChanged.emit()

    def show_only(self, item_ids: list[str] | None) -> None:
        """List these datasets, whatever folder they are in; None: those of
        the data folder chosen, as before."""
        self.only = item_ids
        self.refresh()

    def choose(self, item_ids: list[str]) -> None:
        """Select these datasets, all of them: when they are of several
        folders, the list shows them and no others, until a folder is chosen."""
        folders = {item.parent_id for item in map(self.context.experiment.get, item_ids) if item is not None}
        if len(folders) > 1 and self.only is None:
            if isinstance(self.cmb_folder.itemData(0), list):
                self.cmb_folder.removeItem(0)
            self.cmb_folder.insertItem(0, "Several data folders", list(item_ids))
            self.cmb_folder.setCurrentIndex(0)
        self.select_ids(item_ids)
        if chosen := self.list.selectedItems():
            self.list.scrollToItem(min(chosen, key=self.list.row))

    def select_ids(self, item_ids) -> None:
        wanted = set(item_ids)
        items = [self.context.experiment.get(i) for i in wanted]
        folders = {item.parent_id for item in items if item is not None}
        if len(folders) == 1:
            index = self.cmb_folder.findData(folders.pop())
            if index >= 0 and index != self.cmb_folder.currentIndex():
                self.cmb_folder.setCurrentIndex(index)
        for row in range(self.list.count()):
            entry = self.list.item(row)
            entry.setSelected(entry.data(Qt.ItemDataRole.UserRole) in wanted)
            if self.list.selectionMode() == QAbstractItemView.SelectionMode.SingleSelection and entry.isSelected():
                break

    def items(self) -> list[ExperimentItem]:
        """The chosen waves, in the list's order."""
        rows = sorted(self.list.row(entry) for entry in self.list.selectedItems())
        result = []
        for row in rows:
            item = self.context.experiment.get(self.list.item(row).data(Qt.ItemDataRole.UserRole))
            if item is not None:
                result.append(item)
        return result


# ---------------------------------------------------------------- dialog
class WaveCommandDialog(QDialog):
    """An Igor Data-menu dialog: a form, the command it makes, and Do It,
    To Console, Copy, Help and Cancel."""

    title = "Make/Edit data"
    operation = ""  # the Igor operation, for Help

    def __init__(self, context: WavesContext, parent=None) -> None:
        super().__init__(parent)
        self.context = context
        self.setWindowTitle(self.title)
        layout = QVBoxLayout(self)
        self.form = QWidget()
        self.build(self.form)
        layout.addWidget(self.form, 1)
        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.preview.setFixedHeight(64)
        self.preview.setAccessibleName("Command")
        layout.addWidget(self.preview)
        self.lbl_error = plain_label()
        self.lbl_error.setWordWrap(True)
        set_label_role(self.lbl_error, "warning")
        self.lbl_error.hide()
        layout.addWidget(self.lbl_error)
        buttons = QHBoxLayout()
        self.btn_do = QPushButton("Do It")
        self.btn_console = QPushButton("To Console")
        self.btn_copy = QPushButton("Copy")
        self.btn_help = QPushButton("Help")
        self.btn_cancel = QPushButton("Cancel")
        self.btn_do.setDefault(True)
        for button in (self.btn_do, self.btn_console, self.btn_copy):
            buttons.addWidget(button)
        buttons.addStretch()
        buttons.addWidget(self.btn_help)
        buttons.addWidget(self.btn_cancel)
        layout.addLayout(buttons)
        self.btn_do.setToolTip("Run the command in athina's Igor console")
        self.btn_console.setToolTip("Put the command on the console's command line")
        self.btn_copy.setToolTip("Copy the command")
        self.btn_do.clicked.connect(self.do_it)
        self.btn_console.clicked.connect(self.send_to_console)
        self.btn_copy.clicked.connect(self.copy_command)
        self.btn_help.clicked.connect(lambda: self.context.help(self.operation))
        self.btn_cancel.clicked.connect(self.reject)
        self.refresh()

    # Subclasses: the form and its command.
    def build(self, form: QWidget) -> None:
        raise NotImplementedError

    def command(self) -> str:
        """The Igor command; ValueError says what is missing."""
        raise NotImplementedError

    def watch(self, *widgets) -> None:
        """Make the command again when any of ``widgets`` changes."""
        for widget in widgets:
            for signal in ("textChanged", "currentIndexChanged", "toggled", "valueChanged", "itemSelectionChanged"):
                if hasattr(widget, signal):
                    getattr(widget, signal).connect(self.refresh)
                    break
            if isinstance(widget, WaveList):
                widget.list.itemSelectionChanged.connect(self.refresh)

    def refresh(self, *_args) -> None:
        if not hasattr(self, "preview"):
            return
        self.lbl_error.hide()
        try:
            text = self.command()
        except ValueError as exc:
            self.preview.setPlainText(f"// {exc}")
            ok = False
        else:
            self.preview.setPlainText(text)
            ok = True
        for button in (self.btn_do, self.btn_console, self.btn_copy):
            button.setEnabled(ok)

    def command_text(self) -> str | None:
        try:
            return self.command()
        except ValueError:
            return None

    def do_it(self) -> None:
        text = self.command_text()
        if text is None:
            return
        error = self.context.run(text)
        if error:
            self.lbl_error.setText(error)
            self.lbl_error.show()
            return
        self.accept()

    def send_to_console(self) -> None:
        text = self.command_text()
        if text is not None:
            self.context.to_console(self.console_line(text))
            self.accept()

    def console_line(self, text: str) -> str:
        """The command as the console's command line takes it."""
        return text

    def copy_command(self) -> None:
        text = self.command_text()
        if text is not None:
            QGuiApplication.clipboard().setText(text)


# --------------------------------------------------------- Change Scaling
class _InTheList(QStyledItemDelegate):
    """Names longer than the list is wide are cut in their middle: the number
    at the end tells datasets from each other."""

    def sizeHint(self, option, index) -> QSize:  # noqa: N802 (Qt API)
        return QSize(0, super().sizeHint(option, index).height())


class _AxisRow:
    """Set X, Start, Step, End, Units and Label. What was typed stays when
    other datasets are chosen; the rest shows theirs."""

    def __init__(self, letter: str) -> None:
        self.letter = letter
        self.check = QCheckBox(f"Set {letter.upper()}")
        self.edits = {key: QLineEdit() for key in (*NUMBERS, "units", "label")}
        for key, edit in self.edits.items():
            edit.setAccessibleName(f"{letter.upper()} {key}")
        self.typed: dict[str, str] = {}
        self.theirs: dict[str, str | None] = {}  # None: they have different ones
        self.now: list[tuple[ExperimentItem, AxisNow]] = []

    def text_edited(self, key: str, text: str) -> None:
        if text.strip() or self.theirs.get(key):
            self.typed[key] = text.strip()
        else:
            self.typed.pop(key, None)

    def changed(self, key: str) -> str | None:
        """What was typed where it is not what the datasets have: that stays
        typed, for others chosen later, and changes nothing of these."""
        text = self.typed.get(key)
        return None if text == self.theirs.get(key) else text

    def calculated(self, kind: str) -> str:
        """Of one point there is only its place."""
        return START_AND_STEP if all(now.size < 2 for _item, now in self.now) else kind

    def typed_numbers(self, kind: str) -> AxisTyped:
        """What the row says; ValueError where a field holds no number."""
        given: dict = {}
        for key in NUMBERS:
            text = self.typed.get(key, self.theirs.get(key))
            if key == self.calculated(kind) or text is None:
                continue
            name = f"{self.letter.upper()} {key}"
            if not text:
                raise ValueError(f"Type a number for {name}.")
            try:
                given[key] = float(plain_number(text))
            except ValueError:
                raise ValueError(f"{name} must be a number, not {text}.") from None
            if not math.isfinite(given[key]):
                raise ValueError(f"{name} must be a finite number.")
        numbers = any(self.changed(key) is not None for key in given)
        return AxisTyped(
            **(given if numbers else {}), numbers=numbers, units=self.changed("units"), label=self.changed("label")
        )

    def show(self, items: list, kind: str) -> None:
        """The row for the datasets chosen, with ``kind`` calculated."""
        self.now = [(item, axes[self.letter]) for item, axes in items if self.letter in axes]
        nows = [now for _item, now in self.now]
        several = [now for now in nows if now.size > 1]
        kind = self.calculated(kind)
        self.check.setEnabled(bool(nows))
        if not nows:
            self.check.setChecked(False)
        for key in self.edits:
            shown = (several or nows) if key == "step" else nows
            texts = {getattr(now, key) if key in ("units", "label") else number_text(getattr(now, key)) for now in shown}
            self.theirs[key] = None if len(texts) > 1 else next(iter(texts), "")
        self.typed.pop(kind, None)
        self._show_text(kind, self._result(kind))
        for key, edit in self.edits.items():
            if key != kind:
                self._show_text(key, self.typed.get(key, self.theirs[key]))
            edit.setEnabled(
                self.check.isChecked() and key != kind and (key != "step" or bool(several))
            )

    def _result(self, kind: str) -> str | None:
        """The calculated number; None: another one for each dataset."""
        try:
            typed = self.typed_numbers(kind)
        except ValueError:
            return ""
        if not typed.numbers:
            return self.theirs[kind]
        place = NUMBERS.index(kind)
        texts = {number_text(new_numbers(now, typed, kind)[place]) for _item, now in self.now if kind != "step" or now.size > 1}
        return None if len(texts) > 1 else next(iter(texts), "")

    def _show_text(self, key: str, text: str | None) -> None:
        edit = self.edits[key]
        edit.setPlaceholderText("different" if self.theirs[key] is None and key not in self.typed or text is None else "")
        if edit.text().strip() != (text or ""):
            edit.setText(text or "")
            # A text longer than its field shows its beginning: a step of
            # 2.857142857 read 85714285714.
            edit.setCursorPosition(0)


class ChangeScalingDialog(WaveCommandDialog):
    """Start, step, end, units and labels of the axes of one dataset or of
    several, and the unit of their values."""

    title = "Change Scaling"
    operation = "SetScale"

    def __init__(
        self, context: WavesContext, graph: list[str], scale: Callable[[dict], str], *,
        only_graph: bool = False, note: str = "", parent=None,
    ) -> None:
        """``graph``: the datasets of the graph in front, the only ones listed
        at first with ``only_graph``; ``scale``: gives them their scaling (by
        their id), and says why not."""
        self._graph, self._scale, self._only_graph = list(graph), scale, only_graph
        super().__init__(context, parent)
        self.btn_do.setToolTip("Change the scaling of the datasets selected")
        self.resize(max(860, self.sizeHint().width()), max(460, self.sizeHint().height()))
        if note:
            self.lbl_error.setText(note)
            self.lbl_error.show()

    def build(self, form: QWidget) -> None:
        layout = QHBoxLayout(form)
        left = QVBoxLayout()
        row = QHBoxLayout()
        row.addWidget(QLabel("Type"))
        self.cmb_type = QComboBox()
        for text, calculated in (
            ("Start and step", START_AND_STEP), ("Start and end", START_AND_END), ("Step and end", STEP_AND_END)
        ):
            self.cmb_type.addItem(text, calculated)
        self.cmb_type.setToolTip(
            "Which two are typed; the third is calculated for each dataset from its number of points"
        )
        row.addWidget(self.cmb_type)
        row.addStretch()
        left.addLayout(row)
        grid = QGridLayout()
        for column, text in enumerate(("Start", "Step", "End", "Units", "Label"), 1):
            grid.addWidget(QLabel(text), 0, column)
        self.rows = {letter: _AxisRow(letter) for letter in DIMENSION_AXES}
        digit = self.fontMetrics().horizontalAdvance("0")
        for number, one in enumerate(self.rows.values(), 1):
            grid.addWidget(one.check, number, 0)
            for column, (key, edit) in enumerate(one.edits.items(), 1):
                edit.setMinimumWidth(digit * (14 if key == "label" else 9))
                grid.addWidget(edit, number, column)
                edit.textEdited.connect(lambda text, one=one, key=key: self._typed(one, key, text))
            one.check.toggled.connect(self.refresh)
        grid.setColumnStretch(5, 1)
        left.addLayout(grid)
        left.addSpacing(8)
        row = QHBoxLayout()
        self.chk_values = QCheckBox("Set units of the values")
        self.edit_values = QLineEdit()
        self.edit_values.setAccessibleName("Units of the values")
        self._values_typed: str | None = None
        self._values_theirs: str | None = ""
        self.edit_values.textEdited.connect(self._value_units_typed)
        self.chk_values.toggled.connect(self.refresh)
        row.addWidget(self.chk_values)
        row.addWidget(self.edit_values)
        row.addStretch()
        left.addLayout(row)
        self.lbl_axes = QLabel()
        self.lbl_axes.setWordWrap(True)
        # Room for its three lines: the fields stay where they are.
        self.lbl_axes.setMinimumHeight(3 * self.fontMetrics().lineSpacing())
        self.lbl_axes.setAlignment(Qt.AlignmentFlag.AlignTop)
        left.addWidget(self.lbl_axes)
        left.addStretch()
        layout.addLayout(left, 3)
        right = QVBoxLayout()
        command = native_shortcut_text("Ctrl+A")[:-1].rstrip("+")  # ⌘ or Ctrl
        right.addWidget(QLabel(f"Datasets (several with {command} or {native_shortcut_text('Shift')})"))
        self.waves = WaveList(self.context, accept=lambda item: item.full_stack is not None or item.profile is not None)
        self.waves.list.setItemDelegate(_InTheList(self.waves.list))
        self.waves.list.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        # A folder's long name does not widen the window either.
        self.waves.cmb_folder.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.waves.cmb_folder.setMinimumContentsLength(8)
        right.addWidget(self.waves, 1)
        self.chk_graph = QCheckBox("Only those of the graph in front")
        self.chk_graph.setEnabled(bool(self._graph))
        if self._only_graph:
            self.chk_graph.setChecked(True)
            self._list_graph(True)
        self.chk_graph.toggled.connect(self._list_graph)
        right.addWidget(self.chk_graph)
        self.lbl_count = plain_label()
        right.addWidget(self.lbl_count)
        layout.addLayout(right, 2)
        self.waves.choose(self.context.selected_ids())
        self.cmb_type.currentIndexChanged.connect(self._other_type)
        self.waves.list.itemSelectionChanged.connect(self.refresh)

    def _list_graph(self, only: bool) -> None:
        chosen = [item.item_id for item in self.waves.items()]
        self.waves.show_only(self._graph if only else None)
        if not only and chosen:  # those chosen stay so
            self.waves.choose(chosen)

    def _typed(self, row: _AxisRow, key: str, text: str) -> None:
        row.text_edited(key, text)
        self.refresh()

    def _value_units_typed(self, text: str) -> None:
        self._values_typed = text.strip() if text.strip() or self._values_theirs else None
        self.refresh()

    def _other_type(self, _index: int) -> None:
        """Another of the three is calculated: what the one before showed
        counts as typed now, where it was made of typed numbers."""
        for row in self.rows.values():
            changed = any(row.changed(key) is not None for key in row.typed)
            for key in NUMBERS:
                if changed and key not in row.typed and (text := row.edits[key].text()):
                    row.text_edited(key, text)
        self.refresh()

    def refresh(self, *_args) -> None:
        if not hasattr(self, "preview"):
            return
        kind = self.cmb_type.currentData()
        chosen = self.waves.items()
        self._axes = [(item, axes_now(item)) for item in chosen]
        for row in self.rows.values():
            row.show(self._axes, kind)
        units = {str(value_attrs(item).get("units") or "") for item in chosen}
        self._values_theirs = None if len(units) > 1 else next(iter(units), "")
        text = self._values_typed if self._values_typed is not None else self._values_theirs
        self.chk_values.setEnabled(bool(chosen))
        self.edit_values.setEnabled(bool(chosen) and self.chk_values.isChecked())
        self.edit_values.setPlaceholderText("different" if text is None else "")
        if self.edit_values.text().strip() != (text or ""):
            self.edit_values.setText(text or "")
        self.lbl_axes.setText(self._about_the_axes())
        self.lbl_count.setText(self._count_text(chosen))
        super().refresh()
        if self.btn_do.isEnabled() and not self._lines()[0]:  # labels alone: no command
            self.btn_console.setEnabled(False)
            self.btn_copy.setEnabled(False)

    def _about_the_axes(self) -> str:
        text = "Only ticked axes change."
        if not self._axes:
            return f"Choose the datasets in the list on the right. {text}"
        missing = [letter.upper() for letter, row in self.rows.items() if not row.now]
        if missing:
            names = " and ".join([", ".join(missing[:-1]), missing[-1]] if missing[1:] else missing)
            text += f" {names} {'are' if missing[1:] else 'is'} grey: the selected datasets have no such axis."
        for letter, row in self.rows.items():
            if row.check.isChecked() and len(row.now) < len(self._axes):
                text += f" {letter.upper()} changes in {len(row.now)} of the {len(self._axes)}: the others have none."
        return text

    @staticmethod
    def _count_text(chosen: list[ExperimentItem]) -> str:
        if not chosen:
            return "No dataset selected"
        text = f"{len(chosen)} dataset{'s' * (len(chosen) > 1)} selected"
        sizes = sorted({tuple(igor_sizes(item)) for item in chosen})
        if len(sizes) == 1:
            return f"{text}, {' × '.join(map(str, sizes[0]))} points{' each' * (len(chosen) > 1)}"
        if all(len(size) == 1 for size in sizes):
            return f"{text}, {sizes[0][0]} to {sizes[-1][0]} points"
        return f"{text}, of different sizes"

    def _wanted(self) -> tuple[dict[str, AxisTyped], str | None]:
        """What is typed for the ticked axes, and for the values."""
        kind = self.cmb_type.currentData()
        typed = {letter: row.typed_numbers(kind) for letter, row in self.rows.items() if row.check.isChecked()}
        new = self.chk_values.isChecked() and self._values_typed != self._values_theirs
        return typed, self._values_typed if new else None

    def scalings(self) -> dict[str, Scaling]:
        """What each dataset gets, by its id; ValueError says what is missing."""
        if not self._axes:
            raise ValueError("Choose at least one dataset.")
        typed, value_units = self._wanted()
        made = {item.item_id: scaling_for(item, typed, self.cmb_type.currentData(), value_units) for item, _axes in self._axes}
        made = {item_id: scaling for item_id, scaling in made.items() if scaling is not None}
        if not made:
            ticked = any(row.check.isChecked() for row in self.rows.values()) or self.chk_values.isChecked()
            raise ValueError("Type what is to change." if ticked else "Tick an axis.")
        return made

    def _lines(self) -> tuple[list[str], list[str]]:
        typed, value_units = self._wanted()
        return scaling_commands(
            [item for item, _axes in self._axes], typed, self.cmb_type.currentData(), value_units,
            lambda item: wave_ref(self.context.runtime, item),
        )

    def command(self) -> str:
        self.scalings()
        lines, left_out = self._lines()
        return "\n".join([*lines, *(f"// {text}" for text in left_out)])

    def console_line(self, text: str) -> str:
        lines, left_out = self._lines()
        return "; ".join(lines) + (f" // {'; '.join(left_out)}" if left_out else "")

    def do_it(self) -> None:
        try:
            refused = self._scale(self.scalings())
        except ValueError:
            return  # said in the preview
        if refused:
            self.lbl_error.setText(refused)
            self.lbl_error.show()
            return
        self.accept()


def _type_combo(*, complex_allowed: bool = False) -> QComboBox:
    combo = QComboBox()
    for text, flags in NUMBER_TYPES:
        combo.addItem(text, flags)
    return combo


def _size_spin(value: int = 0, minimum: int = 0, *, compact: bool = False) -> QSpinBox:
    spin = QSpinBox()
    spin.setRange(minimum, 2_000_000_000)
    spin.setValue(int(value))
    spin.setAccelerated(True)
    if compact:  # in a table: as wide as seven digits
        spin.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)
        spin.setFixedWidth(spin.fontMetrics().horizontalAdvance("0000000") + 16)
    return spin


# ------------------------------------------------------------------- Make
class MakeWavesDialog(WaveCommandDialog):
    title = "Make waves"
    operation = "Make"

    def build(self, form: QWidget) -> None:
        layout = QVBoxLayout(form)
        folder = self.context.runtime.folder_text(self.context.runtime.current_folder())
        heading = QLabel(f"<b>Names</b> · in {html_text(folder)} (the current data folder)")
        layout.addWidget(heading)
        grid = QGridLayout()
        self.names = []
        for index in range(8):
            edit = QLineEdit()
            grid.addWidget(edit, index // 4, index % 4)
            self.names.append(edit)
        layout.addLayout(grid)
        row = QHBoxLayout()
        left = QFormLayout()
        self.cmb_type = _type_combo()
        left.addRow("Type", self.cmb_type)
        self.chk_complex = QCheckBox("Complex")
        self.chk_complex.setToolTip("Complex values (single or double precision only)")
        left.addRow("", self.chk_complex)
        self.chk_overwrite = QCheckBox("Overwrite existing waves")
        left.addRow("", self.chk_overwrite)
        right = QFormLayout()
        self.cmb_dims = QComboBox()
        for count, text in ((1, "1 (profile)"), (2, "2 (image)"), (3, "3 (stack)"), (4, "4 (stack of chunks)")):
            self.cmb_dims.addItem(text, count)
        self.cmb_dims.setCurrentIndex(1)
        right.addRow("Dimensions", self.cmb_dims)
        self.sizes = []
        self.size_labels = []
        for index, name in enumerate(DIMENSION_NAMES):
            spin = _size_spin(128 if index < 2 else 1, minimum=1)
            label = QLabel(f"{name} ({DIMENSION_AXES[index]})")
            right.addRow(label, spin)
            self.sizes.append(spin)
            self.size_labels.append(label)
        row.addLayout(left, 1)
        row.addSpacing(16)
        row.addLayout(right, 1)
        layout.addLayout(row)
        values = QFormLayout()
        self.edit_values = QLineEdit()
        self.edit_values.setPlaceholderText("optional, e.g. sin(x)*exp(-y)")
        values.addRow("Values =", self.edit_values)
        hint = QLabel(
            "An expression of p q r s (indices) and x y z t (scaled), as in the console; "
            "empty: zeros."
        )
        hint.setWordWrap(True)
        set_label_role(hint, "hint")
        values.addRow("", hint)
        layout.addLayout(values)
        self.watch(*self.names, self.cmb_type, self.chk_complex, self.chk_overwrite,
                   self.cmb_dims, *self.sizes, self.edit_values)
        self.cmb_dims.currentIndexChanged.connect(self._update_sizes)
        self.cmb_dims.currentIndexChanged.connect(self._update_complex)
        self.cmb_type.currentIndexChanged.connect(self._update_complex)
        self._update_sizes()
        self._update_complex()

    def _update_sizes(self, *_args) -> None:
        count = int(self.cmb_dims.currentData())
        for index, (spin, label) in enumerate(zip(self.sizes, self.size_labels)):
            spin.setVisible(index < count)
            label.setVisible(index < count)

    def _update_complex(self, *_args) -> None:
        # Complex values: single or double precision.
        allowed = self.cmb_type.currentIndex() in (0, 1)
        self.chk_complex.setEnabled(allowed)
        if not allowed:
            self.chk_complex.setChecked(False)

    def command(self) -> str:
        names = [edit.text().strip() for edit in self.names if edit.text().strip()]
        if not names:
            raise ValueError("Give at least one name.")
        count = int(self.cmb_dims.currentData())
        flags = "/O" if self.chk_overwrite.isChecked() else ""
        flags += size_text([spin.value() for spin in self.sizes[:count]])
        flags += str(self.cmb_type.currentData())
        if self.chk_complex.isChecked():
            flags += "/C"
        values = self.edit_values.text().strip()
        targets = [name_text(name) + (f" = {values}" if values else "") for name in names]
        return f"Make{flags} " + ", ".join(targets)


# -------------------------------------------------------------- Duplicate
class DuplicateWavesDialog(WaveCommandDialog):
    title = "Duplicate waves"
    operation = "Duplicate"

    def build(self, form: QWidget) -> None:
        layout = QVBoxLayout(form)
        layout.addWidget(QLabel("<b>Source wave</b>"))
        self.waves = WaveList(self.context, multiple=False)
        layout.addWidget(self.waves, 1)
        row = QFormLayout()
        self.edit_name = QLineEdit()
        row.addRow("New name", self.edit_name)
        self.chk_overwrite = QCheckBox("Overwrite an existing wave")
        row.addRow("", self.chk_overwrite)
        layout.addLayout(row)
        self.watch(self.waves, self.edit_name, self.chk_overwrite)
        self.waves.list.itemSelectionChanged.connect(self._suggest)
        self._suggest()

    def _suggest(self) -> None:
        items = self.waves.items()
        if items and not self.edit_name.isModified():
            self.edit_name.setText(f"{items[0].name}_copy")

    def command(self) -> str:
        items = self.waves.items()
        if not items:
            raise ValueError("Choose the wave to duplicate.")
        flags = "/O" if self.chk_overwrite.isChecked() else ""
        return f"Duplicate{flags} {wave_ref(self.context.runtime, items[0])}, {name_text(self.edit_name.text())}"


# ------------------------------------------------------------ Concatenate
class ConcatenateDialog(WaveCommandDialog):
    title = "Concatenate waves"
    operation = "Concatenate"

    def build(self, form: QWidget) -> None:
        layout = QVBoxLayout(form)
        layout.addWidget(QLabel("<b>Waves to join</b>, in the list's order"))
        self.waves = WaveList(self.context)
        layout.addWidget(self.waves, 1)
        row = QFormLayout()
        self.edit_name = QLineEdit("joined")
        row.addRow("Destination", self.edit_name)
        self.chk_overwrite = QCheckBox("Overwrite the destination (else the waves are added to it)")
        self.chk_promote = QCheckBox("Join along the last dimension (/NP: no new dimension)")
        self.chk_kill = QCheckBox("Kill the sources (/KILL)")
        for box in (self.chk_overwrite, self.chk_promote, self.chk_kill):
            row.addRow("", box)
        self.chk_overwrite.setChecked(True)
        layout.addLayout(row)
        self.watch(self.waves, self.edit_name, self.chk_overwrite, self.chk_promote, self.chk_kill)

    def command(self) -> str:
        items = self.waves.items()
        if len(items) < 1:
            raise ValueError("Choose the waves to join.")
        flags = ("/O" if self.chk_overwrite.isChecked() else "") + ("/NP" if self.chk_promote.isChecked() else "")
        flags += "/KILL" if self.chk_kill.isChecked() else ""
        sources = ", ".join(wave_ref(self.context.runtime, item) for item in items)
        return f"Concatenate{flags} {{{sources}}}, {name_text(self.edit_name.text())}"


# ------------------------------------------------------------------ Split
class SplitWaveDialog(WaveCommandDialog):
    title = "Split wave"
    operation = "SplitWave"

    def build(self, form: QWidget) -> None:
        layout = QVBoxLayout(form)
        layout.addWidget(QLabel("<b>Wave to split</b> (2D or more)"))
        self.waves = WaveList(self.context, multiple=False, accept=lambda item: len(igor_sizes(item)) >= 2)
        layout.addWidget(self.waves, 1)
        row = QFormLayout()
        self.edit_base = QLineEdit()
        row.addRow("Base name", self.edit_base)
        self.cmb_dims = QComboBox()
        row.addRow("New waves", self.cmb_dims)
        self.chk_scaling = QCheckBox("Copy the scaling and units (/SCL=1)")
        self.chk_scaling.setChecked(True)
        self.edit_folder = QLineEdit()
        self.edit_folder.setPlaceholderText("the current data folder")
        self.chk_overwrite = QCheckBox("Overwrite existing waves")
        row.addRow("", self.chk_scaling)
        row.addRow("Into data folder", self.edit_folder)
        row.addRow("", self.chk_overwrite)
        layout.addLayout(row)
        self.watch(self.waves, self.edit_base, self.cmb_dims, self.chk_scaling, self.edit_folder, self.chk_overwrite)
        self._dims_chosen = False
        self.cmb_dims.activated.connect(lambda _index: setattr(self, "_dims_chosen", True))
        self.waves.list.itemSelectionChanged.connect(self._update_choices)
        self._update_choices()

    def _update_choices(self) -> None:
        items = self.waves.items()
        if not items:
            return
        item = items[0]
        count = len(igor_sizes(item))
        if not self.edit_base.isModified():
            self.edit_base.setText(f"{item.name}_")
        # One dimension fewer (Igor's default) unless chosen.
        wanted = self.cmb_dims.currentData() if self._dims_chosen else count - 1
        self.cmb_dims.blockSignals(True)
        self.cmb_dims.clear()
        names = {1: "1D (profiles)", 2: "2D (images)", 3: "3D (stacks)"}
        for dims in range(count - 1, 0, -1):
            self.cmb_dims.addItem(names[dims], dims)
        index = self.cmb_dims.findData(wanted)
        self.cmb_dims.setCurrentIndex(max(0, index))
        self.cmb_dims.blockSignals(False)
        self.refresh()

    def command(self) -> str:
        items = self.waves.items()
        if not items:
            raise ValueError("Choose the wave to split.")
        base = self.edit_base.text().strip()
        if not base:
            raise ValueError("Give a base name.")
        dims = int(self.cmb_dims.currentData() or len(igor_sizes(items[0])) - 1)
        flags = ("/O" if self.chk_overwrite.isChecked() else "") + f"/N={name_text(base)}"
        if dims != len(igor_sizes(items[0])) - 1:
            flags += f"/SDIM={dims}"
        if self.chk_scaling.isChecked():
            flags += "/SCL=1"
        folder = self.edit_folder.text().strip()
        if folder:
            flags += f"/DDF={name_text(folder)}"
        return f"SplitWave{flags} {wave_ref(self.context.runtime, items[0])}"


# ------------------------------------------------------------ Redimension
class RedimensionDialog(WaveCommandDialog):
    title = "Redimension waves"
    operation = "Redimension"
    COLUMNS = ("Wave", "Rows", "Columns", "Layers", "Chunks", "Precision", "Type", "Reshape")

    def build(self, form: QWidget) -> None:
        layout = QVBoxLayout(form)
        middle = QHBoxLayout()
        self.waves = WaveList(self.context)
        middle.addWidget(self.waves, 1)
        side = QVBoxLayout()
        side.addStretch()
        self.btn_add = QPushButton("Add ↓")
        self.btn_add_all = QPushButton("Add all")
        side.addWidget(self.btn_add)
        side.addWidget(self.btn_add_all)
        side.addStretch()
        middle.addLayout(side)
        layout.addLayout(middle, 1)
        self.table = QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setMinimumSectionSize(40)
        # Long names (an HDF5 path) keep their start and end: which scan,
        # which dataset; the tooltip has the whole name.
        self.table.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.table.setWordWrap(False)  # wrapped at "/", a name lost its end
        self.table.verticalHeader().hide()
        self.table.setMinimumHeight(120)
        self.table.setMinimumWidth(680)
        layout.addWidget(self.table, 1)
        row = QHBoxLayout()
        row.addStretch()
        self.btn_all_rows = QPushButton("Set all rows to …")
        self.btn_remove = QPushButton("Remove from list")
        row.addWidget(self.btn_all_rows)
        row.addWidget(self.btn_remove)
        row.addStretch()
        layout.addLayout(row)
        self.rows: list[dict] = []
        self.btn_add.clicked.connect(lambda: self.add(self.waves.items()))
        self.btn_add_all.clicked.connect(self._add_all)
        self.btn_all_rows.clicked.connect(self._set_all_rows)
        self.btn_remove.clicked.connect(self._remove_selected)
        self.add(self.waves.items())

    def _add_all(self) -> None:
        self.waves.list.selectAll()
        self.add(self.waves.items())

    def add(self, items) -> None:
        present = {row["item"].item_id for row in self.rows}
        for item in items:
            if item.item_id in present:
                continue
            sizes = igor_sizes(item)
            index = self.table.rowCount()
            self.table.insertRow(index)
            label = QTableWidgetItem(item.name)
            label.setFlags(label.flags() & ~Qt.ItemFlag.ItemIsEditable)
            label.setToolTip(item.name)
            self.table.setItem(index, 0, label)
            spins = []
            for dim in range(4):
                spin = _size_spin(sizes[dim] if dim < len(sizes) else 0, compact=True)
                self.table.setCellWidget(index, 1 + dim, spin)
                spins.append(spin)
                spin.valueChanged.connect(self.refresh)
            precision = _type_combo()
            precision.setCurrentIndex(_TYPE_OF_DTYPE.get(str(item_dtype(item)), 0))
            self.table.setCellWidget(index, 5, precision)
            kind = QComboBox()
            kind.addItems(["Real", "Complex"])
            kind.setCurrentIndex(1 if is_complex(item) else 0)
            self.table.setCellWidget(index, 6, kind)
            reshape = QCheckBox()
            reshape.setToolTip("Reshape (/E=1): keep the values in their order, in the new shape")
            self.table.setCellWidget(index, 7, reshape)
            for widget in (precision, kind):
                widget.currentIndexChanged.connect(self.refresh)
            reshape.toggled.connect(self.refresh)
            self.rows.append({
                "item": item, "sizes": spins, "precision": precision,
                "type": kind, "reshape": reshape,
                "initial": (sizes, precision.currentIndex(), kind.currentIndex()),
            })
        self._name_rows()
        self._fit_width()
        self.refresh()

    def _name_rows(self) -> None:
        """The waves can be of several folders, and have one name there."""
        names = self.context.experiment.list_names(row["item"] for row in self.rows)
        for index, name in enumerate(names):
            self.table.item(index, 0).setText(name)
            self.table.item(index, 0).setToolTip(name)

    # The Wave column's least width: enough for both ends of a long name,
    # such as "rec_scan_000034_DM…obj/Sscan00G00/data".
    WAVE_COLUMN_WIDTH = 280

    def _fit_width(self) -> None:
        """Room for every column and a readable Wave column. The macOS
        combo boxes are wide; without this the names showed as "re…" and
        the Reshape column was cut off (its scroll bar hidden by macOS)."""
        self.table.resizeColumnsToContents()
        header = self.table.horizontalHeader()
        others = sum(header.sectionSize(column) for column in range(1, self.table.columnCount()))
        frame = 2 * self.table.frameWidth() + self.table.verticalScrollBar().sizeHint().width()
        self.table.setMinimumWidth(max(680, others + self.WAVE_COLUMN_WIDTH + frame))

    def _remove_selected(self) -> None:
        for index in sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True):
            self.table.removeRow(index)
            del self.rows[index]
        self.refresh()

    def refresh(self, *_args) -> None:
        super().refresh()
        if getattr(self, "rows", None):
            self.btn_all_rows.setText(f"Set all rows to {self.rows[0]['sizes'][0].value()}")

    def _set_all_rows(self) -> None:
        if not self.rows:
            return
        value = self.rows[0]["sizes"][0].value()
        for row in self.rows:
            row["sizes"][0].setValue(value)

    def command(self) -> str:
        if not self.rows:
            raise ValueError("Add the waves to change (Add ↓).")
        commands = []
        for row in self.rows:
            initial_sizes, initial_precision, initial_type = row["initial"]
            sizes = [spin.value() for spin in row["sizes"]]
            while len(sizes) > 1 and sizes[-1] == 0:
                sizes.pop()
            flags = ""
            if sizes != list(initial_sizes) or row["reshape"].isChecked():
                if any(n <= 0 for n in sizes):
                    raise ValueError(f"{row['item'].name}: sizes must be 1 or more (0 ends the dimensions).")
                flags += size_text(sizes)
            precision = row["precision"].currentIndex()
            kind = row["type"].currentIndex()
            if precision != initial_precision:
                flags += NUMBER_TYPES[precision][1] or "/S"
            if kind != initial_type:
                flags += "/C" if kind == 1 else "/R"
            if kind == 1 and precision > 1:
                raise ValueError(f"{row['item'].name}: complex waves are single or double precision.")
            if row["reshape"].isChecked():
                flags += "/E=1"
            if flags:
                commands.append(f"Redimension{flags} {wave_ref(self.context.runtime, row['item'])}")
        if not commands:
            raise ValueError("Change a size, the precision or the type.")
        return "; ".join(commands)


# -------------------------------------------------- Insert/Delete points
class _PointsDialog(WaveCommandDialog):
    deleting = False

    def build(self, form: QWidget) -> None:
        layout = QVBoxLayout(form)
        self.waves = WaveList(self.context)
        layout.addWidget(self.waves, 1)
        row = QFormLayout()
        self.cmb_dim = QComboBox()
        for index, name in enumerate(DIMENSION_NAMES):
            self.cmb_dim.addItem(f"{name} ({DIMENSION_AXES[index]})", index)
        row.addRow("Dimension", self.cmb_dim)
        self.spin_first = _size_spin(0)
        row.addRow("First point" if self.deleting else "Before point", self.spin_first)
        self.spin_count = _size_spin(1, minimum=1)
        row.addRow("Number of points", self.spin_count)
        if not self.deleting:
            self.edit_value = QLineEdit()
            self.edit_value.setPlaceholderText("0")
            row.addRow("Value", self.edit_value)
        layout.addLayout(row)
        self.watch(self.waves, self.cmb_dim, self.spin_first, self.spin_count)
        if not self.deleting:
            self.watch(self.edit_value)

    def command(self) -> str:
        items = self.waves.items()
        if not items:
            raise ValueError("Choose the waves.")
        dim = int(self.cmb_dim.currentData())
        flags = f"/M={dim}" if dim else ""
        if not self.deleting:
            value = self.edit_value.text().strip()
            if value:
                flags += f"/V={value}" if _plain_number(value) else f"/V=({value})"
        names = ", ".join(wave_ref(self.context.runtime, item) for item in items)
        operation = "DeletePoints" if self.deleting else "InsertPoints"
        return f"{operation}{flags} {self.spin_first.value()}, {self.spin_count.value()}, {names}"


def _plain_number(text: str) -> bool:
    """Whether a flag takes it as it is; NaN and Inf need parentheses."""
    try:
        return math.isfinite(float(text))
    except ValueError:
        return False


class InsertPointsDialog(_PointsDialog):
    title = "Insert points"
    operation = "InsertPoints"


class DeletePointsDialog(_PointsDialog):
    title = "Delete points"
    operation = "DeletePoints"
    deleting = True


# ----------------------------------------------------------------- Rotate
class RotateWavesDialog(WaveCommandDialog):
    title = "Rotate waves"
    operation = "Rotate"

    def build(self, form: QWidget) -> None:
        layout = QVBoxLayout(form)
        self.waves = WaveList(self.context)
        layout.addWidget(self.waves, 1)
        row = QFormLayout()
        self.spin_points = QSpinBox()
        self.spin_points.setRange(-2_000_000_000, 2_000_000_000)
        self.spin_points.setValue(1)
        row.addRow("Points", self.spin_points)
        hint = QLabel("Shifts the values by this many points, wrapping around (negative: back).")
        set_label_role(hint, "hint")
        hint.setWordWrap(True)
        row.addRow("", hint)
        layout.addLayout(row)
        self.watch(self.waves, self.spin_points)

    def command(self) -> str:
        items = self.waves.items()
        if not items:
            raise ValueError("Choose the waves.")
        names = ", ".join(wave_ref(self.context.runtime, item) for item in items)
        return f"Rotate {self.spin_points.value()}, {names}"


# ----------------------------------------------------------------- Unwrap
class UnwrapWavesDialog(WaveCommandDialog):
    title = "Unwrap waves"
    operation = "Unwrap"

    def build(self, form: QWidget) -> None:
        layout = QVBoxLayout(form)
        layout.addWidget(QLabel("<b>1D waves</b>"))
        self.waves = WaveList(
            self.context, accept=lambda item: item.profile is not None and not is_complex(item)
        )
        layout.addWidget(self.waves, 1)
        row = QFormLayout()
        self.edit_modulus = QLineEdit("2*pi")
        row.addRow("Modulus", self.edit_modulus)
        hint = QLabel(
            "Undoes wave = mod(wave, modulus): a jump of more than half the "
            "modulus moves the rest of the wave by a multiple of it."
        )
        set_label_role(hint, "hint")
        hint.setWordWrap(True)
        row.addRow("", hint)
        layout.addLayout(row)
        self.watch(self.waves, self.edit_modulus)

    def command(self) -> str:
        items = self.waves.items()
        if not items:
            raise ValueError("Choose the waves.")
        modulus = self.edit_modulus.text().strip()
        if not modulus:
            raise ValueError("Give the modulus.")
        names = ", ".join(wave_ref(self.context.runtime, item) for item in items)
        return f"Unwrap {modulus}, {names}"


# ----------------------------------------------------------------- Rename
class RenameWaveDialog(WaveCommandDialog):
    title = "Rename"
    operation = "Rename"

    def build(self, form: QWidget) -> None:
        layout = QVBoxLayout(form)
        self.waves = WaveList(self.context, multiple=False)
        layout.addWidget(self.waves, 1)
        row = QFormLayout()
        self.edit_name = QLineEdit()
        row.addRow("New name", self.edit_name)
        layout.addLayout(row)
        self.watch(self.waves, self.edit_name)
        self.waves.list.itemSelectionChanged.connect(self._suggest)
        self._suggest()

    def _suggest(self) -> None:
        items = self.waves.items()
        if items and not self.edit_name.isModified():
            self.edit_name.setText(items[0].name)

    def command(self) -> str:
        items = self.waves.items()
        if not items:
            raise ValueError("Choose the wave to rename.")
        new = self.edit_name.text().strip()
        if new == items[0].name:
            raise ValueError("Give the new name.")
        return f"Rename {wave_ref(self.context.runtime, items[0])}, {name_text(new)}"


# ------------------------------------------------------------------- Kill
class KillWavesDialog(WaveCommandDialog):
    title = "Kill waves"
    operation = "KillWaves"

    def build(self, form: QWidget) -> None:
        layout = QVBoxLayout(form)
        self.waves = WaveList(self.context)
        layout.addWidget(self.waves, 1)
        hint = QLabel(
            "Removes the waves (datasets) and their windows; typing Undo in "
            "the console brings them back."
        )
        hint.setWordWrap(True)
        set_label_role(hint, "hint")
        layout.addWidget(hint)
        self.watch(self.waves)

    def command(self) -> str:
        items = self.waves.items()
        if not items:
            raise ValueError("Choose the waves to kill.")
        return "KillWaves " + ", ".join(wave_ref(self.context.runtime, item) for item in items)


# ----------------------------------------------------- Compose expression
OPERATORS = ("+", "-", "*", "/", "^", "!", "==", "!=", ">=", ">", "<=", "<", "&&", "||", "? :")
VALUES = (
    ("p", "row (point) index"), ("q", "column index"), ("r", "layer index"), ("s", "chunk index"),
    ("x", "row scaled value"), ("y", "column scaled value"), ("z", "layer scaled value"),
    ("t", "chunk scaled value"), ("pi", "π"), ("NaN", "not a number"), ("Inf", "infinity"),
)
ASSIGNMENTS = (("Assign to", "="), ("Add to", "+="), ("Subtract from", "-="), ("Multiply by", "*="), ("Divide by", "/="))


class ComposeExpressionDialog(WaveCommandDialog):
    title = "Compose expression"
    operation = "Wave assignment"

    def build(self, form: QWidget) -> None:
        layout = QVBoxLayout(form)
        top = QHBoxLayout()
        destination = QGroupBox("Destination")
        inner = QVBoxLayout(destination)
        kinds = QHBoxLayout()
        self.kind_group = QButtonGroup(self)
        self.kind_buttons = {}
        for kind in ("Wave", "Variable", "String"):
            button = QRadioButton(kind)
            self.kind_group.addButton(button)
            self.kind_buttons[kind] = button
            kinds.addWidget(button)
        kinds.addStretch()
        self.kind_buttons["Wave"].setChecked(True)
        inner.addLayout(kinds)
        self.cmb_destination = QComboBox()
        self.cmb_destination.setEditable(True)
        self.cmb_destination.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        # Qt completes what is typed to the first entry that starts with it:
        # the new name w1 became w10, and w10 was overwritten.
        self.cmb_destination.setCompleter(None)
        inner.addWidget(self.cmb_destination)
        top.addWidget(destination, 1)
        assignment = QGroupBox("Assignment")
        grid = QGridLayout(assignment)
        self.op_group = QButtonGroup(self)
        self.op_buttons = {}
        for index, (text, op) in enumerate(ASSIGNMENTS):
            button = QRadioButton(f"{text}  {op}")
            self.op_group.addButton(button)
            self.op_buttons[op] = button
            grid.addWidget(button, index // 2, index % 2)
        self.op_buttons["="].setChecked(True)
        top.addWidget(assignment, 1)
        layout.addLayout(top)
        insert = QHBoxLayout()
        insert.addWidget(QLabel("Insert"))
        self.insert_buttons = {}
        for text in ("Operator", "Function", "Wave", "Variable", "Value"):
            button = QPushButton(text)  # its menu adds the arrow
            set_button_role(button, "neutral")
            menu = QMenu(button)
            menu.aboutToShow.connect(lambda menu=menu, kind=text: self._fill_menu(menu, kind))
            button.setMenu(menu)
            insert.addWidget(button)
            self.insert_buttons[text] = button
        insert.addStretch()
        layout.addLayout(insert)
        layout.addWidget(QLabel("Expression"))
        row = QHBoxLayout()
        self.edit_expression = QLineEdit()
        row.addWidget(self.edit_expression, 1)
        self.btn_test = QPushButton("Test")
        self.btn_test.setToolTip("Calculate the result without storing it")
        row.addWidget(self.btn_test)
        layout.addLayout(row)
        self.lbl_test = plain_label()
        self.lbl_test.setWordWrap(True)
        set_label_role(self.lbl_test, "hint")
        layout.addWidget(self.lbl_test)
        layout.addStretch()
        for button in self.kind_buttons.values():
            button.toggled.connect(self._fill_destinations)
        self.watch(self.cmb_destination.lineEdit(), self.edit_expression, *self.op_buttons.values())
        self.btn_test.clicked.connect(self.test)
        self._fill_destinations()

    def kind(self) -> str:
        return next(kind for kind, button in self.kind_buttons.items() if button.isChecked())

    def _variables(self, strings: bool) -> list[str]:
        result = []
        for name, value in dict(self.context.runtime.variables).items():
            if name.startswith("_") or callable(value):
                continue
            if isinstance(value, str) == strings and (strings or isinstance(value, (int, float, complex, np.number))):
                result.append(name)
        return sorted(result, key=str.casefold)

    def _waves(self) -> list[ExperimentItem]:
        runtime = self.context.runtime
        return [item for item in self.context.experiment.items(runtime.current_folder()) if item.kind != "backup"]

    def _fill_destinations(self, *_args) -> None:
        kind = self.kind()
        current = self.cmb_destination.currentText()
        self.cmb_destination.blockSignals(True)
        self.cmb_destination.clear()
        if kind == "Wave":
            names = [wave_ref(self.context.runtime, item) for item in self._waves()]
        else:
            names = self._variables(strings=kind == "String")
        self.cmb_destination.addItems(names)
        selected = [self.context.experiment.get(i) for i in self.context.selected_ids()]
        preferred = next((wave_ref(self.context.runtime, item) for item in selected if item is not None), None)
        if kind == "Wave" and preferred in names:
            self.cmb_destination.setCurrentText(preferred)
        elif current in names:
            self.cmb_destination.setCurrentText(current)
        self.cmb_destination.blockSignals(False)
        self.refresh()

    def _fill_menu(self, menu: QMenu, kind: str) -> None:
        menu.clear()
        if kind == "Operator":
            for op in OPERATORS:
                self._add_insert(menu, op, f" {op} ")
        elif kind == "Value":
            for value, tip in VALUES:
                action = self._add_insert(menu, value, value)
                action.setToolTip(tip)
        elif kind == "Wave":
            for item in self._waves():
                ref = wave_ref(self.context.runtime, item)
                # $"name" before + would read as a string joined to a number.
                self._add_insert(menu, item.name, f"({ref})" if ref.startswith("$") else ref)
        elif kind == "Variable":
            for name in self._variables(strings=False) + self._variables(strings=True):
                self._add_insert(menu, name, name)
        else:
            from pyathina.console_help import _IGOR_FUNCTION_GROUPS

            known = {name.casefold() for name in self.context.runtime.functions}
            for title, names in _IGOR_FUNCTION_GROUPS:
                sub = menu.addMenu(title.replace("Functions: ", "").capitalize())
                for name in names.split():
                    if name.casefold() in known:
                        self._add_insert(sub, name, f"{name}(")
        if menu.isEmpty():
            menu.addAction("(none)").setEnabled(False)

    def _add_insert(self, menu: QMenu, text: str, insert: str) -> QAction:
        action = menu.addAction(text)
        action.triggered.connect(lambda _checked=False, value=insert: self._insert(value))
        return action

    def _insert(self, text: str) -> None:
        self.edit_expression.insert(text)
        self.edit_expression.setFocus()

    def statement(self) -> str:
        destination = self.cmb_destination.currentText().strip()
        if not destination:
            raise ValueError("Choose or type the destination.")
        expression = self.edit_expression.text().strip()
        if not expression:
            raise ValueError("Write the expression.")
        op = next(op for op, button in self.op_buttons.items() if button.isChecked())
        return f"{destination} {op} {expression}"

    def command(self) -> str:
        statement = self.statement()
        kind = self.kind()
        destination = self.cmb_destination.currentText().strip()
        name = destination.split("[")[0].strip()  # s[0,1] = "text" sets characters of s
        if kind != "Wave" and name not in self._variables(strings=kind == "String"):
            # A new variable: declared as Igor declares it.
            if statement.split()[1] != "=":
                raise ValueError(f"'{destination}' is new: use Assign to (=).")
            return f"{'String' if kind == 'String' else 'Variable'} {statement}"
        return statement

    def test(self) -> None:
        try:
            name, value = self.context.runtime.preview_assignment(self.command())  # what Do It runs
        except Exception as exc:  # the console's own message
            self.lbl_test.setText(f"Test: {exc}")
            return
        self.lbl_test.setText("Test: " + summarize(name, value) + " (not stored)")


def summarize(name: str, value) -> str:
    """What Test found: the size and range of the values, or the value."""
    if isinstance(value, str):
        return f"{name} = \"{value}\""
    values = np.asarray(value)
    if values.ndim == 0:
        return f"{name} = {values.item():.6g}"
    shape = " × ".join(str(n) for n in values.shape[::-1] if n != 1 or values.ndim == 1)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return f"{name}: {shape} values, none finite"
    if np.iscomplexobj(finite):
        size = np.abs(finite)
        return (
            f"{name}: {shape} complex values, |z| from {size.min():.4g} to "
            f"{size.max():.4g}"
        )
    return (
        f"{name}: {shape} values, min {finite.min():.4g}, max {finite.max():.4g}, "
        f"mean {finite.astype(np.float64).mean():.4g}"
    )


DIALOGS = {
    "make": MakeWavesDialog,
    "duplicate": DuplicateWavesDialog,
    "concatenate": ConcatenateDialog,
    "split": SplitWaveDialog,
    "redimension": RedimensionDialog,
    "rotate": RotateWavesDialog,
    "insert_points": InsertPointsDialog,
    "delete_points": DeletePointsDialog,
    "compose": ComposeExpressionDialog,
    "unwrap": UnwrapWavesDialog,
    "rename": RenameWaveDialog,
    "kill": KillWavesDialog,
}
