"""The windows of the user's macros (:mod:`pyathina.macros`): the one that asks
for a macro's arguments, the list of what became of many runs, the progress of
a run, and My Macros, where the file is written.
"""

from __future__ import annotations

import ast
import keyword
import enum
import math
import os
import re
import shutil
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from PyQt6.QtCore import QEvent, QRect, QRegularExpression, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QFontDatabase,
    QFontMetrics,
    QGuiApplication,
    QPainter,
    QSyntaxHighlighter,
    QTextCharFormat,
    QTextCursor,
    QTextDocument,
    QTextFormat,
)
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTextEdit,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pyathina.background_run import WorkProgressDialog
from pyathina.file_checks import without_quotes
from pyathina.history_macro import NothingToWrite, Written
from pyathina.macros import (
    FIRST_TEXT,
    NEW_MACRO,
    REGION,
    REQUIRED,
    Argument,
    Dataset,
    Macro,
    MacroError,
    MacroFile,
    Outcome,
    WHOLE_MOST,
    call_text,
    macros_in,
    many_of,
    names_of_functions,
    natural_order,
    shortened,
    what_it_uses,
)
from pyathina.plain_text import plain_label
from pyathina.theme import is_dark, set_label_role, tokens
from pyathina.ui_features import ElidedLabel, ExactDoubleSpinBox, run_dialog, wrap_without_widening

ROWS_IN_SIGHT = 12  # of arguments; more scroll
LINES_TOLD = 4  # of what a run printed, in the list; all of it in its tooltip
_NUMBERS_BY_NAME = {"nan": math.nan, "inf": math.inf, "+inf": math.inf, "-inf": -math.inf, "pi": math.pi}


@dataclass
class MacroContext:
    """What the windows need of athina."""

    datasets: Callable[[], list[Dataset]]  # of the experiment, the current folder's first
    selected: Callable[[], list[str]]  # ids: selected in the Data Browser, else in the front window
    dataset_named: Callable[[str], Dataset | None]  # as the console finds it
    choose_files: Callable[[QWidget, str], list[str]]
    choose_folder: Callable[[QWidget, str], str]
    to_console: Callable[[str], None]
    text: Callable[[], str] = lambda: ""  # of the whole file
    # The region drawn on the image in front: (name of the image, (x, y, width,
    # height) in pixels), or None.
    region: Callable[[], tuple[str, tuple[int, int, int, int]] | None] = lambda: None


# --------------------------------------------------- a field for each argument
def _is_nothing(value) -> bool:
    return value is None or value is REQUIRED  # (== of an array is an array)


class _Field(QWidget):
    """One argument in the window. ``value()`` raises ValueError when what is
    in it cannot be used."""

    changed = pyqtSignal()

    def __init__(self, argument: Argument, context: MacroContext) -> None:
        super().__init__()
        self.argument, self.context = argument, context
        self.untouched = False  # it shows the default, which nobody has changed
        self.changed.connect(self._touched)
        self.row = QHBoxLayout(self)
        self.row.setContentsMargins(0, 0, 0, 0)

    def _touched(self) -> None:
        self.untouched = False

    def show_default(self) -> None:
        self.set_value(self.argument.default)
        self.untouched = not self.argument.required

    def given(self):
        """What the macro gets: as long as nobody has changed it, the default
        itself, as in Python. (nan became 1e15 in a box for numbers, and None
        a zero, without a word.)"""
        return self.argument.default if self.untouched else self.value()

    def value(self):
        raise NotImplementedError

    def set_value(self, value) -> None:
        raise NotImplementedError


class _FileList(QListWidget):
    """The Delete key (either of them) takes files out."""

    take_out = pyqtSignal()

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.take_out.emit()
        else:
            super().keyPressEvent(event)


class _Files(_Field):
    """Files, one below the other: chosen, dropped from the Finder, and taken
    out with the Delete key."""

    def __init__(self, argument, context) -> None:
        super().__init__(argument, context)
        self.list = _FileList()
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list.setFixedHeight(5 * self.list.fontMetrics().height() + 14)
        self.list.setAccessibleName(argument.name)
        self.setAcceptDrops(True)
        buttons = QVBoxLayout()
        self.btn_browse = QPushButton("Browse…")
        self.btn_clear = QPushButton("Clear")
        for button in (self.btn_browse, self.btn_clear):
            button.setAutoDefault(False)
            buttons.addWidget(button)
        buttons.addStretch()
        self.row.addWidget(self.list, 1)
        self.row.addLayout(buttons)
        self.btn_browse.clicked.connect(self._browse)
        self.btn_clear.clicked.connect(lambda: self.set_value([]))
        self.list.take_out.connect(self._remove)
        self.btn_clear.setEnabled(False)

    def _browse(self) -> None:
        self.add(self.context.choose_files(self.window(), self.argument.name))

    def add(self, paths) -> None:
        """After those that are there; the new ones among themselves in the
        order of their names (lists of files go together by their order)."""
        self.set_value([*self.paths(), *natural_order(paths)])

    def _remove(self) -> None:
        chosen = {self.list.row(one) for one in self.list.selectedItems()}
        self.set_value([path for row, path in enumerate(self.paths()) if row not in chosen])

    def paths(self) -> list[str]:
        return [self.list.item(row).data(Qt.ItemDataRole.UserRole) for row in range(self.list.count())]

    def set_value(self, value) -> None:
        paths = [value] if isinstance(value, (str, Path)) else [] if _is_nothing(value) else list(value)
        self.list.clear()
        for path in dict.fromkeys(str(one) for one in paths):
            entry = QListWidgetItem(Path(path).name)
            entry.setData(Qt.ItemDataRole.UserRole, path)
            entry.setToolTip(path)
            self.list.addItem(entry)
        self.btn_clear.setEnabled(bool(paths))
        self.changed.emit()

    def value(self) -> list[Path]:
        paths = [Path(path) for path in self.paths()]
        if not paths and not self.argument.required:  # (emptied: not the default's files)
            return None if self.argument.default is None else []
        if not paths:
            raise ValueError("choose a file" if self.argument.kind == "file" else "choose the files")
        return paths

    def dragEnterEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if event.mimeData().hasUrls() and any(url.isLocalFile() for url in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self.add([url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()])
        event.acceptProposedAction()


class _Path(_Field):
    """A folder, or one file: a second one beside that which takes many, or
    one that need not be given."""

    def __init__(self, argument, context) -> None:
        super().__init__(argument, context)
        self.edit = QLineEdit()
        self.edit.setAccessibleName(argument.name)
        self.edit.setClearButtonEnabled(True)
        browse = QPushButton("Browse…")
        browse.setAutoDefault(False)
        self.row.addWidget(self.edit, 1)
        self.row.addWidget(browse)
        browse.clicked.connect(self._browse)
        self.edit.textChanged.connect(self.changed)

    def _browse(self) -> None:
        if self.argument.kind == "folder":
            path = self.context.choose_folder(self.window(), self.argument.name)
        else:
            path = next(iter(self.context.choose_files(self.window(), self.argument.name)), "")
        if path:
            self.edit.setText(str(path))

    def set_value(self, value) -> None:
        self.edit.setText("" if _is_nothing(value) else str(value))

    def value(self):
        text = without_quotes(self.edit.text())
        if text:
            return Path(text)
        if self.argument.required:
            raise ValueError("choose a folder" if self.argument.kind == "folder" else "choose a file")
        return None if self.argument.default is None else ""


class _Data(_Field):
    """A dataset out of a list, or a value typed as in Python. Several
    datasets selected in the Data Browser are the first entry of the list."""

    def __init__(self, argument, context) -> None:
        super().__init__(argument, context)
        self.several: list[Dataset] = []
        self.box = QComboBox()
        self.box.setEditable(True)
        self.box.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.box.setMinimumContentsLength(18)
        self.box.setAccessibleName(argument.name)
        self.box.setCompleter(None)  # it made the image "2_CR.tif" of a typed 2
        self._typed = False
        self.box.lineEdit().textEdited.connect(lambda _text: setattr(self, "_typed", True))
        self.box.activated.connect(lambda _index: setattr(self, "_typed", False))
        for dataset in context.datasets():
            self.box.addItem(dataset.name, dataset)
        self.box.setCurrentIndex(-1)
        self.box.lineEdit().setPlaceholderText(
            "a dataset, or a value" if argument.required else "nothing"
        )
        self.row.addWidget(self.box, 1)
        self.box.currentTextChanged.connect(self.changed)

    def offer_several(self, datasets: list[Dataset]) -> None:
        self.several = datasets
        self.box.insertItem(0, f"The {len(datasets)} selected datasets", None)
        self.box.setCurrentIndex(0)

    def set_value(self, value) -> None:
        if isinstance(value, list) and value and all(isinstance(one, Dataset) for one in value):
            # (Under the names that they have now.)
            now = {one.item_id: one for one in self.context.datasets()}
            value = [now[one.item_id] for one in value if one.item_id in now]
            if len(value) > 1:
                self.offer_several(value)
                return
            value = value[0] if value else REQUIRED
        if isinstance(value, Dataset):
            for index in range(self.box.count()):
                one = self.box.itemData(index)
                if isinstance(one, Dataset) and one.item_id == value.item_id:
                    self.box.setCurrentIndex(index)
                    self._typed = False
                    return
            value = REQUIRED  # it is no longer there
        self.box.setCurrentIndex(-1)
        self._typed = True
        self.box.setEditText("" if _is_nothing(value) else repr(float(value)) if isinstance(value, float) else shortened(repr(value), 200))

    def takes_several(self) -> bool:
        return bool(self.several) and self.box.currentIndex() == 0 and self.box.currentText() == self.box.itemText(0)

    def value(self):
        text = self.box.currentText().strip()
        if self.takes_several():
            return list(self.several)
        if not text:
            if self.argument.required:
                raise ValueError("choose a dataset")
            return None
        number = _NUMBERS_BY_NAME.get(text.removeprefix("np.").casefold())
        if number is None:
            try:
                number = ast.literal_eval(text)
            except (ValueError, SyntaxError, MemoryError, RecursionError):
                number = None
        index = self.box.currentIndex()
        picked = index >= 0 and self.box.itemText(index) == self.box.currentText()
        if isinstance(number, (int, float, complex)) and (self._typed or not picked):
            return number  # typed: no dataset that is called 2
        if picked:
            return self.box.itemData(index)
        found = self.context.dataset_named(text)
        if found is not None:
            return found
        if isinstance(number, tuple) and text[:1] != "(":
            raise ValueError(f"write {text.replace(',', '.', 1).replace(' ', '')}, or ({text}) for several numbers")
        if number is None and text != "None":
            raise ValueError(f"there is no dataset {text} (text goes in quotes)")
        return number


class _Choice(_Field):
    def __init__(self, argument, context) -> None:
        super().__init__(argument, context)
        self.box = QComboBox()
        self.box.setAccessibleName(argument.name)
        for choice in argument.choices:
            self.box.addItem(str(getattr(choice, "name", choice)))
        self.row.addWidget(self.box)
        self.row.addStretch()
        self.box.currentIndexChanged.connect(lambda _index: self.changed.emit())

    def set_value(self, value) -> None:
        for index, choice in enumerate(self.argument.choices):
            if type(choice) is type(value) and choice == value:
                self.box.setCurrentIndex(index)

    def value(self):
        return self.argument.choices[self.box.currentIndex()]


class _Whole(_Field):
    def __init__(self, argument, context) -> None:
        super().__init__(argument, context)
        self.box = QSpinBox()
        self.box.setRange(-WHOLE_MOST, WHOLE_MOST)
        self.box.setAccessibleName(argument.name)
        self.box.setMinimumWidth(110)
        self.row.addWidget(self.box)
        self.row.addStretch()
        self.box.valueChanged.connect(lambda _value: self.changed.emit())

    def set_value(self, value) -> None:
        self.box.setValue(0 if _is_nothing(value) else int(value))

    def value(self) -> int:
        return self.box.value()


class _AnyNumber(ExactDoubleSpinBox):
    """A number as it is written in Python: 1.5, 778.1, 1e-12."""

    def textFromValue(self, value: float) -> str:  # noqa: N802 (Qt API)
        return repr(float(value))


class _Number(_Whole):
    def __init__(self, argument, context) -> None:
        _Field.__init__(self, argument, context)
        self.box = _AnyNumber(6)
        self.box.setAccessibleName(argument.name)
        self.box.setMinimumWidth(110)
        self.row.addWidget(self.box)
        self.row.addStretch()
        self.box.valueChanged.connect(lambda _value: self.changed.emit())

    def set_value(self, value) -> None:
        self.box.setValue(0.0 if _is_nothing(value) else float(value))

    def value(self) -> float:
        return float(self.box.value())


class _Yes(_Field):
    def __init__(self, argument, context) -> None:
        super().__init__(argument, context)
        self.box = QCheckBox()
        self.box.setAccessibleName(argument.name)
        self.row.addWidget(self.box)
        self.row.addStretch()
        self.box.toggled.connect(lambda _on: self.changed.emit())

    def set_value(self, value) -> None:
        self.box.setChecked(not _is_nothing(value) and bool(value))

    def value(self) -> bool:
        return self.box.isChecked()


class _Text(_Field):
    def __init__(self, argument, context) -> None:
        super().__init__(argument, context)
        self.edit = QLineEdit()
        self.edit.setAccessibleName(argument.name)
        self.row.addWidget(self.edit, 1)
        self.edit.textChanged.connect(self.changed)

    def set_value(self, value) -> None:
        self.edit.setText("" if _is_nothing(value) else str(value))

    def value(self) -> str:
        return self.edit.text()


def _field(argument: Argument, context: MacroContext, *, many: bool) -> _Field:
    kind = argument.kind
    if kind == "files" or (kind == "file" and many):
        return _Files(argument, context)
    if kind in ("file", "folder"):
        return _Path(argument, context)
    kinds = {"choice": _Choice, "whole": _Whole, "number": _Number, "yes": _Yes, "text": _Text}
    return kinds.get(kind, _Data)(argument, context)


# ----------------------------------------------------------- the arguments
class MacroDialog(QDialog):
    """Asks for the arguments of a macro. :meth:`runs` gives what to run:
    once for each file (or dataset) of the argument that takes many."""

    def __init__(
        self,
        macro: Macro,
        arguments: Sequence[Argument],
        context: MacroContext,
        before: Mapping[str, object] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.macro, self.arguments, self.context = macro, list(arguments), context
        self.sent_to_console = False
        self.many = many_of(self.arguments)
        self.setWindowTitle(macro.name)
        layout = QVBoxLayout(self)
        if macro.text:
            heading = plain_label(macro.text)
            layout.addWidget(wrap_without_widening(heading))
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
        self.fields: dict[str, _Field] = {}
        self._selected_beside = ""  # more is selected than the macro takes
        for argument in self.arguments:
            field = _field(argument, context, many=argument in self.many)
            self.fields[argument.name] = field
            label = plain_label(argument.name)
            label.setToolTip(argument.hint)
            form.addRow(label, field)
            if argument.hint:
                hint = plain_label(argument.hint)
                set_label_role(hint, "hint")
                form.addRow("", wrap_without_widening(hint))
        self.btn_region: QPushButton | None = None
        self._offer_region(form)
        rows = QWidget()
        rows.setLayout(form)
        form.setContentsMargins(0, 6, 0, 0)
        if len(self.arguments) > ROWS_IN_SIGHT:
            area = QScrollArea()
            area.setWidgetResizable(True)
            area.setFrameShape(QScrollArea.Shape.NoFrame)
            area.setWidget(rows)
            layout.addWidget(area, 1)
        else:
            layout.addWidget(rows)
        self.note = plain_label()
        set_label_role(self.note, "hint")
        layout.addWidget(wrap_without_widening(self.note))
        layout.addStretch()
        buttons = QHBoxLayout()
        self.btn_console = QPushButton("To Console")
        self.btn_console.setToolTip("Put the call on the console's command line")
        self.btn_console.setAutoDefault(False)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setAutoDefault(False)
        self.btn_run = QPushButton("Run")
        self.btn_run.setDefault(True)
        buttons.addWidget(self.btn_console)
        buttons.addStretch()
        buttons.addWidget(self.btn_cancel)
        buttons.addWidget(self.btn_run)
        layout.addLayout(buttons)
        self.btn_run.clicked.connect(self.accept)
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_console.clicked.connect(self._send_to_console)
        self._fill(before or {})
        for field in self.fields.values():
            field.changed.connect(self._look)
        self._look()
        self.resize(max(440, self.sizeHint().width()), self.sizeHint().height())

    def _offer_region(self, form: QFormLayout) -> None:
        """x, y, width and height can be taken from the image in front."""
        kinds = {argument.name: argument.kind for argument in self.arguments}
        if not all(kinds.get(name) in ("whole", "number", "value") for name in REGION):
            return
        found = self.context.region()
        self.btn_region = QPushButton("Take the Region of the Image" if found is None else f"Take the Region of {_shortened(found[0], 24)}")
        self.btn_region.setAutoDefault(False)
        self.btn_region.setEnabled(found is not None)
        self.btn_region.setToolTip(
            "Draw a region on the image in front first." if found is None
            else "x, y, width and height: the region drawn on it, in pixels"
        )
        if found is not None:
            self.btn_region.clicked.connect(
                lambda: [self.fields[name].set_value(value) for name, value in zip(REGION, found[1])]
            )
        row = QHBoxLayout()
        row.addWidget(self.btn_region)
        row.addStretch()
        form.addRow("", row)

    def _fill(self, before: Mapping[str, object]) -> None:
        """The defaults, or what was given last time; in dataset fields what
        is selected in the Data Browser, in the order it was clicked."""
        for argument in self.arguments:
            field = self.fields[argument.name]
            field.show_default()
            if argument.name in before:
                try:
                    field.set_value(before[argument.name])
                except (TypeError, ValueError, OverflowError):  # of another kind, last time
                    field.show_default()
        wanted = [one for one in self.arguments if one.kind == "dataset"]
        known = {dataset.item_id: dataset for dataset in self.context.datasets()}
        chosen = [known[item_id] for item_id in self.context.selected() if item_id in known]
        if len(chosen) > 1 and len(wanted) == 1 and self.many == wanted and wanted[0].name not in before:
            self.fields[wanted[0].name].offer_several(chosen)
            return
        for argument, dataset in zip(wanted, chosen):
            if argument.name not in before:
                self.fields[argument.name].set_value(dataset)
        if wanted and len(chosen) > len(wanted) and not any(one.name in before for one in wanted):
            self._selected_beside = f"{len(chosen)} datasets are selected; it takes the first {len(wanted)}." if len(wanted) > 1 else (
                f"{len(chosen)} datasets are selected; it takes the first."
            )

    def _look(self) -> None:
        """What is missing, and for how many it will run."""
        missing = self.missing()
        self.btn_run.setEnabled(not missing)
        self.btn_console.setEnabled(not missing)
        runs = [] if missing else self.runs()
        count = len(runs)
        what = "Datasets" if self.many and self.many[0].kind == "dataset" else "Files" if len(self.many) < 2 else (
            "Pairs" if len(self.many) == 2 else "Sets"
        )
        self.btn_run.setText(f"Run for {count} {what}" if count > 1 else "Run")
        lines = [self._selected_beside] if self._selected_beside else []
        if missing:
            lines.append(missing)
        elif count > 1:
            if len(self.many) < 2:
                lines.append(f"One run for each {what[:-1].lower()}.")
            else:  # which goes with which: the lists are paired in their order
                together = [
                    " with ".join(Path(values[one.name]).name for one in self.many) for _label, values in runs[:2]
                ]
                lines.append(f"{', '.join(together)}{', …' if count > 2 else ''}.")
            if re.search(r"\bDrift\(", what_it_uses(self.context.text(), self.macro.name)):
                lines.append("A drift that looks too large is not applied but listed at the end.")
        self.note.setText(" ".join(lines))
        self.note.setToolTip("" if len(self.many) < 2 else "\n".join(
            " with ".join(Path(values[one.name]).name for one in self.many) for _label, values in runs
        ))

    def missing(self) -> str:
        for name, field in self.fields.items():
            try:
                field.given()
            except ValueError as error:
                return f"{name}: {error}."
        counts = {one.name: len(self.fields[one.name].value()) for one in self.many if one.kind == "file"}
        if len({count for count in counts.values() if count > 1}) > 1:
            said = " and ".join(f"{count} in {name}" for name, count in counts.items())
            return f"They go together one by one: there are {said}."
        return ""

    def values(self) -> dict[str, object]:
        return {name: field.given() for name, field in self.fields.items()}

    def runs(self) -> list[tuple[object, dict[str, object]]]:
        """(what the run is called by, its values) of every run. Lists of
        files go together in their order; of one that has a single file, that
        is for all."""
        values = self.values()
        if not self.many:
            return [(None, values)]
        first = values[self.many[0].name]
        if not isinstance(first, list) or not self._is_a_run_each(self.many[0].name):
            return [(first if isinstance(first, Dataset) else None, values)]
        lists = {one.name: values[one.name] for one in self.many}
        count = max(len(one) for one in lists.values())
        found = []
        for number in range(count):
            own = {name: each[number if len(each) > 1 else 0] for name, each in lists.items()}
            called = next((own[name] for name, each in lists.items() if len(each) > 1), own[self.many[0].name])
            found.append((called, {**values, **own}))
        return found

    def _is_a_run_each(self, name: str) -> bool:
        """Whether the list in this field is a run for each of them: files, or
        the datasets selected; a typed [1, 2, 3] is the value itself."""
        field = self.fields[name]
        return any(one.name == name for one in self.many) and (field.argument.kind == "file" or field.takes_several())

    def _send_to_console(self) -> None:
        self.context.to_console(self.call())
        self.sent_to_console = True
        self.reject()

    def call(self) -> str:
        """The line for the console that does what Run does:
        ``Run("averaged", "/a/w034.tif", method="Phase")``. What nobody has
        changed is left out: the macro has it from its text, and some defaults
        cannot be typed."""
        values = {}
        for name, value in self.values().items():
            if self.fields[name].untouched and not any(one.name == name and one.needed for one in self.arguments):
                continue
            single = isinstance(value, list) and len(value) == 1 and self._is_a_run_each(name)
            values[name] = value[0] if single else value.name if isinstance(value, enum.Enum) else value
        inside = call_text("", self.arguments, values)[1:-1]
        return f"Run({self.macro.name!r}{', ' if inside else ''}{inside})"


# ------------------------------------------------------------ while it runs
class MacroProgress(WorkProgressDialog):
    """One window for a whole run: which file it is at, and its step."""

    def __init__(self, name: str, runs: int, parent=None) -> None:
        super().__init__(name, 0, parent, stopping_text="Stopping after this step…")
        self.setWindowTitle(name)
        self._name, self._runs, self._at = name, runs, ""
        # As wide from the start as it will be: names of all lengths follow.
        self.setMinimumWidth(QFontMetrics(self.font()).averageCharWidth() * 62)

    def begin(self, number: int, label: str) -> None:
        """Run ``number`` (from 0), for the file or dataset ``label``."""
        place = f"{number + 1} of {self._runs}" if self._runs > 1 else ""
        self._at = ": ".join(part for part in (place, label) if part)
        self.step("")

    def step(self, text: str) -> None:
        """What is being done now; how long it takes is not known yet."""
        if self.stop.is_set():
            return
        self.setMaximum(0)
        self.setValue(0)
        lines = [line for line in (self._at or self._name, text) if line]
        self.setLabelText("\n".join(_shortened(line, 58) for line in lines))


def _shortened(text: str, length: int) -> str:
    half = (length - 1) // 2
    return text if len(text) <= length else f"{text[:half]}…{text[-half:]}"


# ---------------------------------------------------- what became of the runs
class MacroResults(QDialog):
    """The list at the end of many runs: what each made, and which were left
    out and why. ``show_dataset(item_id)``, ``show_line(line)`` and
    ``again(outcomes)`` do what a double-click and the button ask for."""

    def __init__(
        self,
        name: str,
        outcomes: Sequence[Outcome],
        *,
        show_dataset: Callable[[str], None],
        show_line: Callable[[int], None],
        again: Callable[[list[Outcome]], bool],
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.outcomes = list(outcomes)
        self._show_dataset, self._show_line = show_dataset, show_line
        self.setWindowTitle(name)
        layout = QVBoxLayout(self)
        layout.addWidget(wrap_without_widening(plain_label(summary(self.outcomes))))
        self.table = QTreeWidget()
        self.table.setRootIsDecorated(False)
        self.table.setUniformRowHeights(False)
        self.table.setWordWrap(True)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setHeaderLabels(["For", "Result", "Notes"])
        warning = QColor(tokens().warning)
        # What needs a look first: the runs that did not end well.
        for outcome in sorted(self.outcomes, key=lambda one: one.done):
            row = QTreeWidgetItem([outcome.label or name, *_told(outcome)])
            row.setData(0, Qt.ItemDataRole.UserRole, outcome)
            for column in range(3):
                row.setTextAlignment(column, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
                row.setToolTip(column, row.text(column) if column < 2 else shortened_lines(
                    f"{outcome.error} {outcome.advice}".strip() or outcome.said or row.text(2), 30
                ))
                if not outcome.done:
                    row.setForeground(column, warning)
            self.table.addTopLevelItem(row)
        header = self.table.header()
        header.setStretchLastSection(True)
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.table.setMinimumSize(560, 180)
        layout.addWidget(self.table, 1)
        hint = plain_label("Double-click a result to show it, an error to see its line in My Macros.")
        set_label_role(hint, "hint")
        layout.addWidget(wrap_without_widening(hint))
        buttons = QHBoxLayout()
        copy = QPushButton("Copy")
        copy.setToolTip("The list as text, for a spreadsheet or a notebook")
        self.left = [outcome for outcome in self.outcomes if not outcome.done]
        self.btn_again = QPushButton(f"Run Again for {len(self.left)}…" if len(self.left) > 1 else "Run Again…")
        self.btn_again.setToolTip("Those that were left out, with other values")
        self.btn_again.setVisible(bool(self.left))
        close = QPushButton("Close")
        for button in (copy, self.btn_again):
            button.setAutoDefault(False)
        close.setDefault(True)
        buttons.addWidget(copy)
        buttons.addStretch()
        buttons.addWidget(self.btn_again)
        buttons.addWidget(close)
        layout.addLayout(buttons)
        copy.clicked.connect(self.copy)
        close.clicked.connect(self.close)
        # (The list goes when they have run, not when the window that asks is
        # cancelled.)
        self.btn_again.clicked.connect(lambda: again(self.left) and self.close())
        self.table.itemDoubleClicked.connect(self._open)
        self.table.setColumnWidth(0, 170)
        self.table.setColumnWidth(1, 200)
        header.sectionResized.connect(lambda column, _old, _new: column == 2 and self._fit_rows())
        self.resize(780, max(self.sizeHint().height(), min(560, 250 + 26 * len(self.outcomes))))

    def _fit_rows(self) -> None:
        """Rows as high as their notes are long, in the width there is for
        them. (A tree keeps to one line and cuts the rest off.)"""
        room = QRect(0, 0, max(60, self.table.columnWidth(2) - 20), 10_000)
        metrics = self.table.fontMetrics()
        for index in range(self.table.topLevelItemCount()):
            row = self.table.topLevelItem(index)
            text = metrics.boundingRect(room, Qt.TextFlag.TextWordWrap, row.text(2) or " ")
            row.setSizeHint(2, QSize(0, text.height() + 5))

    def _open(self, row: QTreeWidgetItem, _column: int) -> None:
        outcome = row.data(0, Qt.ItemDataRole.UserRole)
        if outcome.made:
            for item_id in outcome.made:
                self._show_dataset(item_id)
        elif outcome.line is not None:
            self._show_line(outcome.line)

    def text(self) -> str:
        rows = [("For", "Result", "Notes")]
        for index in range(self.table.topLevelItemCount()):
            row = self.table.topLevelItem(index)
            rows.append(tuple(" ".join(row.text(column).split()) for column in range(3)))
        return "\n".join("\t".join(row) for row in rows)

    def copy(self) -> None:
        QGuiApplication.clipboard().setText(self.text())


def summary(outcomes: Sequence[Outcome]) -> str:
    """"3 of 4 done. 1 not: its drift looks too large." """
    done = sum(outcome.done for outcome in outcomes)
    if done == len(outcomes):
        return f"All {done} done."
    said = [f"{done} of {len(outcomes)} done."]
    refused = sum(outcome.refused for outcome in outcomes)
    cancelled = sum(outcome.cancelled for outcome in outcomes)
    failed = len(outcomes) - done - refused - cancelled
    if refused:
        said.append(f"{refused} not: the drift looks too large.")
    if failed:
        said.append(f"{failed} not: an error.")
    if cancelled:
        said.append(f"{cancelled} not run: cancelled.")
    return " ".join(said)


def made_text(outcome: Outcome) -> str:
    """The new datasets of a run, or those it changed, or its number."""
    if outcome.names:
        return ", ".join(outcome.names)
    if outcome.changed:
        return f"{', '.join(outcome.changed)} changed"
    return outcome.value or "done"


def _told(outcome: Outcome) -> tuple[str, str]:
    if outcome.cancelled:
        return "not run", outcome.error
    # (Drift begins with the name of the stack, which stands in this row.)
    own = (f"{outcome.label}: ", f"{Path(outcome.label).stem}: ")

    def without_name(line: str) -> str:
        return next((line.removeprefix(one) for one in own if line.startswith(one)), line)

    if outcome.error:
        line = f"Line {outcome.line}: " if outcome.line is not None and not outcome.refused else ""
        return "left out", line + without_name(outcome.error)
    result = made_text(outcome)
    said = [without_name(line) for line in outcome.said.splitlines() if line.strip()]
    if outcome.value and outcome.value != result:
        said.insert(0, outcome.value)
    return result, shortened_lines("\n".join(said), LINES_TOLD)


def shortened_lines(text: str, most: int) -> str:
    """The last lines, and how many there were before them."""
    lines = [shortened(line, 200) for line in text.splitlines()]
    if len(lines) <= most:
        return "\n".join(lines)
    return "\n".join([f"… {len(lines) - most + 1} lines before", *lines[-most + 1 :]])


# --------------------------------------------------------------- the editor
# ------------------------------------------------------------- From History
@dataclass
class HistoryContext:
    """What the window From History needs of athina."""

    datasets: list[tuple[str, str]]  # (id, name) of those with steps
    chosen: str  # the id of the one to begin with
    write: Callable[[str, str, bool], Written]  # (id, name of the macro or "", from files); NothingToWrite
    check: Callable[[Written, str], tuple[bool | None, str]]  # run it for that dataset, and compare
    problem: Callable[[str], str]  # why a macro cannot be called so, or ""


class HistoryDialog(QDialog):
    """From History: the macro that athina writes from the steps of a dataset,
    to look at, to check against the dataset, and to add to My Macros."""

    def __init__(self, context: HistoryContext, commands: Sequence[str], parent=None) -> None:
        super().__init__(parent)
        self.context = context
        self.written: Written | None = None
        self.setWindowTitle("From History")
        layout = QVBoxLayout(self)
        heading = plain_label("A macro with the steps of a dataset, to do them again for other data.")
        layout.addWidget(wrap_without_widening(heading))
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.cmb_dataset = QComboBox()
        self.cmb_dataset.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cmb_dataset.setMinimumContentsLength(24)
        for item_id, name in context.datasets:
            self.cmb_dataset.addItem(_shortened(name, 60), item_id)
            self.cmb_dataset.setItemData(self.cmb_dataset.count() - 1, name, Qt.ItemDataRole.ToolTipRole)
        form.addRow("Dataset", self.cmb_dataset)
        self.radio_files = QRadioButton("Files")
        self.radio_files.setToolTip("The macro loads the raw data: choose other files, and it does the same with them")
        self.radio_datasets = QRadioButton("Datasets")
        self.radio_datasets.setToolTip("The macro takes raw datasets that are in the experiment")
        self.radio_files.setChecked(True)
        start = QHBoxLayout()
        start.addWidget(self.radio_files)
        start.addWidget(self.radio_datasets)
        start.addStretch()
        form.addRow("Starts from", start)
        self.edit_name = QLineEdit()
        form.addRow("Name", self.edit_name)
        layout.addLayout(form)
        self.text = CodeEditor()
        self.text.setReadOnly(True)
        self.text.setAccessibleName("The macro")
        self.highlighter = PythonHighlighter(self.text.document(), sorted(commands))
        layout.addWidget(self.text, 1)
        self.note = plain_label()
        self.note.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(wrap_without_widening(self.note))
        self.lbl_check = plain_label()
        layout.addWidget(wrap_without_widening(self.lbl_check))
        buttons = QHBoxLayout()
        self.btn_check = QPushButton("Check")
        self.btn_cancel = QPushButton("Cancel")
        self.btn_add = QPushButton("Add to My Macros")
        for button in (self.btn_check, self.btn_cancel):
            button.setAutoDefault(False)
        self.btn_add.setDefault(True)
        buttons.addWidget(self.btn_check)
        buttons.addStretch()
        buttons.addWidget(self.btn_cancel)
        buttons.addWidget(self.btn_add)
        layout.addLayout(buttons)
        self.cmb_dataset.setCurrentIndex(max(0, self.cmb_dataset.findData(context.chosen)))
        self.cmb_dataset.currentIndexChanged.connect(lambda _index: self._write(named=False))
        self.radio_files.toggled.connect(lambda _on: self._write())
        self.edit_name.textEdited.connect(lambda _text: self._write())
        self.btn_check.clicked.connect(self._check)
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_add.clicked.connect(self._add)
        self._right: bool | None = None  # what Check said of the macro as it is shown
        self._write(named=False)
        self.resize(640, 520)

    def dataset(self) -> str:
        return str(self.cmb_dataset.currentData() or "")

    def _write(self, *, named: bool = True) -> None:
        """The macro anew; ``named``: under the name that is typed."""
        self.written, problem = None, ""
        name = self.edit_name.text().strip() if named else ""
        if named:
            problem = self.context.problem(name)
        try:
            self.written = self.context.write(self.dataset(), "" if problem else name, self.radio_files.isChecked())
        except NothingToWrite as error:
            self.text.setPlainText("")
            problem = str(error)
        else:
            if not named:
                self.edit_name.setText(self.written.name)
            self.text.setPlainText(self.written.text)
        lines = [problem] if problem else []
        for left in self.written.left_out if self.written is not None else ():
            lines.append(f"Not in it: {left}.")
        lines += self.written.unsure if self.written is not None else []
        self.note.setText("\n".join(lines))
        self.note.setVisible(bool(lines))
        set_label_role(self.note, "warning" if lines else "hint")
        missing = next((one.missing for one in self.written.given if one.missing), "") if self.written is not None else ""
        self.btn_check.setEnabled(self.written is not None and not missing)
        self.btn_check.setToolTip(
            f"Not possible here: {missing}." if missing else "Run the macro for this dataset and compare: nothing of it stays"
        )
        self.btn_add.setEnabled(self.written is not None and not problem)
        self._tell(None, f"It cannot be checked here: {missing}." if missing else "")

    def _check(self) -> None:
        if self.written is None:
            return
        self.btn_check.setEnabled(False)
        try:
            same, said = self.context.check(self.written, self.dataset())
        finally:
            self.btn_check.setEnabled(True)
        self._tell(same, said)

    def _add(self) -> None:
        """Checked first, when it was not: a macro that gives other numbers is
        not added without a word. (One with steps left out does, as it says.)"""
        if not self._right and self.btn_check.isEnabled() and self.written is not None and not self.written.left_out:
            self._check()
            if self._cancelled:
                return
            if not self._right:
                box = QMessageBox(self)
                box.setIcon(QMessageBox.Icon.Warning)
                box.setText("The macro does not make this dataset again.")
                box.setInformativeText(f"{self.lbl_check.text().removeprefix('✗ ')}\n\nAdd it all the same, to correct it by hand?")
                anyway = box.addButton("Add Anyway", QMessageBox.ButtonRole.AcceptRole)
                cancel = box.addButton(QMessageBox.StandardButton.Cancel)
                box.setDefaultButton(cancel)
                run_dialog(box)
                if box.clickedButton() is not anyway:
                    return
        self.accept()

    def _tell(self, same: bool | None, said: str) -> None:
        self._right, self._cancelled = same, said == "Cancelled."
        self.lbl_check.setText(("✓ " if same else "✗ " if same is False else "") + said if said else "")
        self.lbl_check.setVisible(bool(said))
        set_label_role(self.lbl_check, "success" if same else "warning" if same is False else "hint")


class PythonHighlighter(QSyntaxHighlighter):
    """Python in the colors of the theme; athina's own commands stand out."""

    def __init__(self, document, commands: Sequence[str]) -> None:
        super().__init__(document)
        words = "|".join(keyword.kwlist)
        own = "|".join(re.escape(name) for name in sorted(commands, key=len, reverse=True)) or "(?!)"
        self._patterns = [
            (QRegularExpression(rf"\b(?:{words})\b"), "keyword"),
            (QRegularExpression(rf"(?<![\w.])(?:{own})(?=\s*\()"), "command"),
            (QRegularExpression(r"(?<![\w.])\d[\d_]*\.?\d*(?:[eE][-+]?\d+)?\b"), "number"),
        ]
        self._tokens = QRegularExpression(
            r"#[^\n]*|\"\"\"|'''|\"(?:\\.|[^\"\\\n])*\"?|'(?:\\.|[^'\\\n])*'?"
        )
        self.recolor()

    def recolor(self) -> None:
        colors = (
            {"keyword": "#C792EA", "command": "#82AAFF", "number": "#F0A35E", "text": "#9CCC7F", "comment": "#8B949E"}
            if is_dark() else
            {"keyword": "#8B2FA8", "command": "#1D4ED8", "number": "#9A5400", "text": "#2E7D32", "comment": "#6B7280"}
        )
        self._formats = {}
        for name, color in colors.items():
            self._formats[name] = form = QTextCharFormat()
            form.setForeground(QColor(color))
        self.rehighlight()

    def highlightBlock(self, text: str) -> None:  # noqa: N802 (Qt API)
        for pattern, name in self._patterns:
            found = pattern.globalMatch(text)
            while found.hasNext():
                match = found.next()
                self.setFormat(match.capturedStart(), match.capturedLength(), self._formats[name])
        # Strings and comments over them; a string in three quotes goes on.
        quotes = {0: "", 1: '"""', 2: "'''"}
        inside = quotes.get(max(self.previousBlockState(), 0), "")
        position = 0
        while position <= len(text):
            if inside:
                end = text.find(inside, position)
                stop = len(text) if end < 0 else end + 3
                self.setFormat(position, stop - position, self._formats["text"])
                if end < 0:
                    self.setCurrentBlockState(1 if inside == '"""' else 2)
                    return
                inside, position = "", stop
                continue
            match = self._tokens.match(text, position)
            if not match.hasMatch():
                break
            start, length, found = match.capturedStart(), match.capturedLength(), match.captured()
            if found in ('"""', "'''"):
                self.setFormat(start, 3, self._formats["text"])
                inside, position = found, start + 3
                continue
            self.setFormat(start, length, self._formats["comment" if found.startswith("#") else "text"])
            position = start + length
        self.setCurrentBlockState(0)


class _Numbers(QWidget):
    """The line numbers beside the editor."""

    def __init__(self, editor: "CodeEditor") -> None:
        super().__init__(editor)
        self.editor = editor

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt API)
        return QSize(self.editor.numbers_width(), 0)

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self.editor.paint_numbers(event)


class CodeEditor(QPlainTextEdit):
    """A small editor for Python: line numbers, Return keeps the indentation,
    Tab and Shift+Tab move lines by four spaces."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        self.setFont(font)
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.setTabStopDistance(4 * QFontMetrics(font).horizontalAdvance(" "))
        self.problem_line: int | None = None
        self.numbers = _Numbers(self)
        self.blockCountChanged.connect(lambda _count: self._make_room())
        self.updateRequest.connect(self._scrolled)
        self._make_room()

    # ........................................................ line numbers
    def numbers_width(self) -> int:
        digits = max(2, len(str(max(1, self.blockCount()))))
        return 14 + self.fontMetrics().horizontalAdvance("9") * digits

    def _make_room(self) -> None:
        self.setViewportMargins(self.numbers_width(), 0, 0, 0)

    def _scrolled(self, area: QRect, dy: int) -> None:
        if dy:
            self.numbers.scroll(0, dy)
        else:
            self.numbers.update(0, area.y(), self.numbers.width(), area.height())

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().resizeEvent(event)
        inside = self.contentsRect()
        self.numbers.setGeometry(QRect(inside.left(), inside.top(), self.numbers_width(), inside.height()))

    def paint_numbers(self, event) -> None:
        painter = QPainter(self.numbers)
        theme = tokens()
        painter.fillRect(event.rect(), QColor(theme.surface_alt))
        painter.setFont(self.font())
        block = self.firstVisibleBlock()
        top = self.blockBoundingGeometry(block).translated(self.contentOffset()).top()
        while block.isValid() and top <= event.rect().bottom():
            height = self.blockBoundingRect(block).height()
            if block.isVisible() and top + height >= event.rect().top():
                number = block.blockNumber() + 1
                painter.setPen(QColor(theme.danger if number == self.problem_line else theme.muted))
                painter.drawText(
                    0, int(top), self.numbers.width() - 7, int(height), Qt.AlignmentFlag.AlignRight, str(number)
                )
            top += height
            block = block.next()

    def mark_problem(self, line: int | None) -> None:
        """The line that is not Python, with a tint."""
        if line != self.problem_line:
            self.problem_line = line
            self.numbers.update()
        marks = []
        if line is not None and 1 <= line <= self.blockCount():
            mark = QTextEdit.ExtraSelection()
            tint = QColor(tokens().danger)
            tint.setAlpha(34)
            mark.format.setBackground(tint)
            mark.format.setProperty(QTextFormat.Property.FullWidthSelection, True)
            mark.cursor = QTextCursor(self.document().findBlockByNumber(line - 1))
            marks.append(mark)
        self.setExtraSelections(marks)

    def go_to(self, line: int) -> None:
        block = self.document().findBlockByNumber(max(0, line - 1))
        if block.isValid():
            self.setTextCursor(QTextCursor(block))
            self.centerCursor()

    # ............................................................ typing
    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        key, held = event.key(), event.modifiers()
        plain = held in (Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.KeypadModifier)
        if key == Qt.Key.Key_Tab and plain:
            self._move_lines(4) if self.textCursor().hasSelection() else self._to_next_stop()
        elif key == Qt.Key.Key_Backtab:
            self._move_lines(-4)
        elif key in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and plain:
            cursor = self.textCursor()
            before = cursor.block().text()[: cursor.positionInBlock()] if not cursor.hasSelection() else ""
            indent = re.match(r"[ \t]*", before)[0]
            if re.sub(r"#.*", "", before).rstrip().endswith(":"):
                indent += "    "
            cursor.insertText("\n" + indent)
            self.setTextCursor(cursor)
            self.ensureCursorVisible()
        else:
            super().keyPressEvent(event)

    def _to_next_stop(self) -> None:
        cursor = self.textCursor()
        cursor.insertText(" " * (4 - cursor.positionInBlock() % 4))
        self.setTextCursor(cursor)

    def _move_lines(self, by: int) -> None:
        cursor = self.textCursor()
        document = self.document()
        first = document.findBlock(cursor.selectionStart())
        last = document.findBlock(max(cursor.selectionStart(), cursor.selectionEnd() - (1 if cursor.hasSelection() else 0)))
        cursor.beginEditBlock()
        block = first
        while block.isValid() and block.blockNumber() <= last.blockNumber():
            line = QTextCursor(block)
            if by > 0:
                if block.text().strip():
                    line.insertText(" " * by)
            else:
                spaces = min(-by, len(block.text()) - len(block.text().lstrip(" ")))
                line.movePosition(QTextCursor.MoveOperation.Right, QTextCursor.MoveMode.KeepAnchor, spaces)
                line.removeSelectedText()
            block = block.next()
        cursor.endEditBlock()


# ---------------------------------------------------------------- My Macros
class MacrosWindow(QMainWindow):
    """My Macros: the user's file, its functions in a list. What is typed is
    saved at once; the file as it was before is kept beside it."""

    SAVE_AFTER_MS = 500

    def __init__(
        self,
        file: MacroFile,
        commands: Sequence[str],
        *,
        run: Callable[[str], None],
        show_file: Callable[[Path], None],
        from_history: Callable[[], None] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.file, self._run, self._commands = file, run, set(commands)
        self._on_disk: str | None = None  # the text of the file, as far as this window knows
        self._shown = ""  # the same as the editor has it
        self._written: str | None = None  # by this window, last
        self.setWindowTitle("My Macros")
        self.resize(820, 560)
        central = QWidget()
        layout = QVBoxLayout(central)
        top = QHBoxLayout()
        home = Path.home()
        shown = f"~/{file.path.relative_to(home)}" if os.name != "nt" and file.path.is_relative_to(home) else str(file.path)
        self.lbl_path = ElidedLabel(f"Saved as you type in {shown}")
        set_label_role(self.lbl_path, "hint")
        self.lbl_path.setToolTip(str(file.path))
        self.btn_show = QPushButton("Show in Finder" if sys.platform == "darwin" else "Show in Folder")
        self.btn_show.setAutoDefault(False)
        top.addWidget(self.lbl_path, 1)
        top.addWidget(self.btn_show)
        layout.addLayout(top)
        self.names = QListWidget()
        self.names.setMinimumWidth(110)
        self.names.setAccessibleName("Macros")
        self.editor = CodeEditor()
        self.editor.setAccessibleName("macros.py")
        self.highlighter = PythonHighlighter(self.editor.document(), sorted(self._commands))
        split = QSplitter()
        split.addWidget(self.names)
        split.addWidget(self.editor)
        split.setStretchFactor(1, 1)
        split.setSizes([170, 650])
        split.setChildrenCollapsible(False)
        layout.addWidget(split, 1)
        bottom = QHBoxLayout()
        self.btn_new = QPushButton("New")
        self.btn_new.setToolTip("A new macro at the end of the file, to be changed")
        self.btn_history = QPushButton("From History…")
        self.btn_history.setToolTip("A macro with the steps that made a dataset")
        self.btn_history.setVisible(from_history is not None)
        self.lbl_state = plain_label()
        set_label_role(self.lbl_state, "hint")
        self.btn_run = QPushButton("Run…")
        self.btn_run.setToolTip("Run the macro the cursor is in")
        bottom.addWidget(self.btn_new)
        bottom.addWidget(self.btn_history)
        bottom.addSpacing(8)
        bottom.addWidget(wrap_without_widening(self.lbl_state), 1)
        bottom.addWidget(self.btn_run)
        layout.addLayout(bottom)
        self.setCentralWidget(central)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(self.SAVE_AFTER_MS)
        self._timer.timeout.connect(self.save)
        self.editor.textChanged.connect(self._typed)
        self.editor.cursorPositionChanged.connect(self._follow_cursor)
        self.names.itemClicked.connect(lambda one: self.go_to(one.data(Qt.ItemDataRole.UserRole)))
        self.names.itemDoubleClicked.connect(lambda one: self._run_named(one.text()))
        self.btn_new.clicked.connect(self.new_macro)
        if from_history is not None:
            self.btn_history.clicked.connect(lambda: self.save() and from_history())
        self.btn_run.clicked.connect(self._run_current)
        self.btn_show.clicked.connect(lambda: (self.save(), show_file(file.path)))
        self.reload()

    # ............................................................ the file
    def reload(self) -> None:
        """Show the file as it is; the first time, with its examples. What was
        typed and is not in the file yet (it could not be written, say) is
        never replaced by it."""
        if not self.file.exists():
            if self.editor.toPlainText().strip():
                # Taken away meanwhile: what stands here is all there is of it.
                self._shown = self._on_disk = ""
                self._look()
                self._say(f"{self.file.path.name} is no longer there. Your next change writes it again.", wrong=True)
                return
            try:
                self.file.write(FIRST_TEXT)
            except OSError as error:
                self._say(f"The file cannot be written: {error}", wrong=True)
        text = self.file.text()
        if self.file.unreadable:
            self._cannot_be_shown()
            return
        self.editor.setReadOnly(False)
        self.btn_new.setEnabled(True)
        if self._has_unsaved_text():
            self.save()
            return
        if text != self._on_disk:
            line = self.editor.textCursor().blockNumber() + 1
            self._put(text)
            self.editor.go_to(line)
        self._timer.stop()
        self._look()

    def _put(self, text: str) -> None:
        """The text of the file in the editor. ⌘Z brings back what stood there."""
        if self.editor.toPlainText():
            cursor = QTextCursor(self.editor.document())
            cursor.select(QTextCursor.SelectionType.Document)
            cursor.insertText(text)
        else:
            self.editor.setPlainText(text)
        self._on_disk = text
        # (As the editor gives it back: it makes spaces of those that do not break.)
        self._shown = self.editor.toPlainText()

    def _has_unsaved_text(self) -> bool:
        return self.editor.toPlainText() != self._shown

    def _cannot_be_shown(self) -> None:
        """A file that is no text, or not for us to read: nothing is written
        over it. (It stood there empty, and one letter replaced it all.)"""
        self._timer.stop()
        self.editor.setReadOnly(True)
        self.btn_new.setEnabled(False)
        self.btn_run.setEnabled(False)
        problem = self.file.problem
        place = f"Line {problem.line}: " if problem.line else ""
        self._say(f"{self.file.path.name} cannot be shown, and is left as it is. {place}{problem}.", wrong=True)

    def _typed(self) -> None:
        self._timer.start()

    def save(self) -> bool:
        """Write what was typed. True when the file is what the editor shows."""
        self._timer.stop()
        text = self.editor.toPlainText()
        if not self._has_unsaved_text():
            self._look()
            return True
        now, there = self.file.text(), self.file.exists()
        if self.file.unreadable:
            self._cannot_be_shown()
            return False
        if there and now not in (self._on_disk, text) and not self._mine_over_theirs():
            try:
                self.file.path.with_suffix(".py.mine").write_text(text, encoding="utf-8", newline="\n")
            except (OSError, ValueError) as error:
                self._say(f"Not loaded: this window's text cannot be kept in {self.file.path.name}.mine: {error}", wrong=True)
                return False
            self._put(now)
            self._timer.stop()
            self._look()
            return True
        try:
            if there and now != self._written:  # not of this window
                shutil.copyfile(self.file.path, self.file.path.with_suffix(".py.bak"))
            self.file.write(text)
        except (OSError, ValueError) as error:  # (ValueError: half a letter, of a paste)
            self._say(f"Not saved: {error}", wrong=True)
            return False
        self._shown = self._on_disk = self._written = text
        self._look()
        return True

    def _mine_over_theirs(self) -> bool:
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setText(f"{self.file.path.name} was changed by another program meanwhile.")
        box.setInformativeText(
            "Keep the text of this window, or load the file as it is now?\n\n"
            f"The other one is not lost: Keep Mine leaves the file in {self.file.path.name}.bak, Load the File leaves "
            f"the text of this window in {self.file.path.name}.mine."
        )
        mine = box.addButton("Keep Mine", QMessageBox.ButtonRole.AcceptRole)
        theirs = box.addButton("Load the File", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(mine)
        box.setEscapeButton(mine)
        run_dialog(box)
        return box.clickedButton() is not theirs

    # ............................................................ its macros
    def _look(self) -> None:
        """The list, and what is wrong with the text."""
        try:
            macros = macros_in(self.editor.toPlainText())
        except MacroError as error:
            self.editor.mark_problem(error.line)
            place = f"Line {error.line}: " if error.line else ""
            self._say(f"{place}{error}. Until it is right, no macro can run.", wrong=True)
            self.btn_run.setEnabled(False)
            return
        self.editor.mark_problem(None)
        self.names.clear()
        for macro in macros:
            entry = QListWidgetItem(macro.name)
            entry.setData(Qt.ItemDataRole.UserRole, macro.line)
            entry.setData(Qt.ItemDataRole.UserRole + 1, macro.last_line)
            entry.setToolTip(macro.text)
            self.names.addItem(entry)
        hidden = [macro.name for macro in macros if macro.name in self._commands]
        if hidden:
            self._say(f"{hidden[0]} is a command of athina: call the macro something else.", wrong=True)
        else:
            count = len(macros)
            self._say(f"{count} {'macro' if count == 1 else 'macros'}, in Window > Scripts and in ⌘K."
                      if sys.platform == "darwin" else
                      f"{count} {'macro' if count == 1 else 'macros'}, in Window > Scripts and in Ctrl+K.")
        self._follow_cursor()

    def _say(self, text: str, *, wrong: bool = False) -> None:
        set_label_role(self.lbl_state, "warning" if wrong else "hint")
        self.lbl_state.setText(text)
        self.lbl_state.setToolTip(text)

    def _follow_cursor(self) -> None:
        line = self.editor.textCursor().blockNumber() + 1
        at = -1
        for row in range(self.names.count()):
            entry = self.names.item(row)
            if entry.data(Qt.ItemDataRole.UserRole) <= line <= entry.data(Qt.ItemDataRole.UserRole + 1):
                at = row
        self.names.setCurrentRow(at)
        self.btn_run.setEnabled(self.names.count() > 0 and self.editor.problem_line is None)

    def current_macro(self) -> str:
        entry = self.names.currentItem() if self.names.currentRow() >= 0 else None
        return entry.text() if entry is not None else ""

    def _run_current(self) -> None:
        if not self.save():  # (first: what was typed just now may be another macro)
            return
        name = self.current_macro()
        if name:
            self._run(name)
        else:
            self._say("Put the cursor into the macro to run, or double-click its name.", wrong=True)

    def go_to(self, line: int) -> None:
        self.editor.go_to(line)
        self.editor.setFocus()

    def new_macro(self) -> None:
        taken = names_of_functions(self.editor.toPlainText())
        name, number = "my_macro", 2
        while name in taken:
            name, number = f"my_macro_{number}", number + 1
        self.add_macro(name, NEW_MACRO.format(name=name))

    def add_macro(self, name: str, source: str) -> None:
        """``source``, the text of the macro ``name``, at the end of the file."""
        cursor = QTextCursor(self.editor.document())
        cursor.movePosition(QTextCursor.MoveOperation.End)
        text, source = self.editor.toPlainText(), source.strip("\n") + "\n"
        begin = cursor.position()
        cursor.insertText(source if not text.strip() else ("" if text.endswith("\n") else "\n") + "\n\n" + source)
        self.save()
        # Its name is selected: it is the first thing to change.
        cursor = self.editor.document().find(f"def {name}(", begin, QTextDocument.FindFlag.FindCaseSensitively)
        if not cursor.isNull():
            self.go_to(cursor.blockNumber() + 1)
        if not cursor.isNull():
            start = cursor.selectionStart() + 4
            cursor.setPosition(start)
            cursor.setPosition(start + len(name), QTextCursor.MoveMode.KeepAnchor)
            self.editor.setTextCursor(cursor)

    def _run_named(self, name: str) -> None:
        if name and self.save():
            self._run(name)

    # ............................................................ the window
    def event(self, event) -> bool:
        # Changed in another program while athina was behind it.
        if event.type() == QEvent.Type.WindowActivate and not self._has_unsaved_text():
            self.reload()
        return super().event(event)

    def changeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if event.type() == QEvent.Type.PaletteChange and hasattr(self, "highlighter"):
            self.highlighter.recolor()
            self.editor.numbers.update()
        super().changeEvent(event)

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if not self.settle():
            event.ignore()
            return
        super().closeEvent(event)

    def settle(self) -> bool:
        """Before the window goes, or athina: False when what was typed
        cannot be saved, and the user wants to stay for it."""
        return self.save() or self._close_unsaved()

    def _close_unsaved(self) -> bool:
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setText(f"{self.file.path.name} could not be saved.")
        box.setInformativeText(f"{self.lbl_state.text()}\nWhat you typed since is lost when this window closes.")
        stay = box.addButton("Keep Open", QMessageBox.ButtonRole.RejectRole)
        away = box.addButton("Close Without Saving", QMessageBox.ButtonRole.DestructiveRole)
        box.setDefaultButton(stay)
        run_dialog(box)
        return box.clickedButton() is away


__all__ = ["MacroContext", "MacroDialog", "MacroProgress", "MacroResults", "MacrosWindow", "QLabel", "summary"]
