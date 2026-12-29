"""File > Import > Table…: the window in which the user says what is what in a
text or JSON file (the reading is :mod:`pyathina.table_import`).

It shows the first lines of the file as they stand, the settings as athina
found them, and what will come. What is not read is grey. The settings hold
for all the files that were chosen; the first one is shown.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
from PyQt6.QtCore import QAbstractTableModel, QModelIndex, QPoint, Qt
from PyQt6.QtGui import QColor, QFont
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QRadioButton,
    QSizePolicy,
    QSpinBox,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from pyathina import file_formats
from pyathina.plain_text import plain_label
from pyathina.qt_signals import signals_blocked
from pyathina.table_import import (
    CURVES,
    IMAGE,
    LINES_SHOWN,
    NO_EXCEL,
    SEPARATORS,
    WAVES,
    Reading,
    Table,
    TableFile,
    Wanted,
    column_names,
    decimal_found,
    found_reading,
    open_table,
    read_table,
    records,
)
from pyathina.text_spectra import _dataset_names, _fields, one_line
from pyathina.theme import set_label_role, tokens
from pyathina.ui_features import FlowLayout, FormNoteLabel

X, Y, OUT = "X", "Y", "Leave out"
_SIGNS = {".": "Point", ",": "Comma"}
_FORMS = (
    (CURVES, "Curves, Y over X"), (WAVES, "Single waves, one for each column"), (IMAGE, "One image of all the numbers"),
)
_HOW = f"Choose text files (.csv, .txt, .tsv, .dat …) or .json files. {NO_EXCEL}"


class _Lines(QAbstractTableModel):
    """The lines of a file in cells, below a row for the lists "Use as"."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.cells: list[list[str]] = []
        self.first_number = 1  # of the first line shown
        self.names_line = -1  # -1: none
        self.headers: list[str] = []
        self.read: np.ndarray = np.zeros((0, 0), dtype=bool)  # the cells whose number is used

    def rowCount(self, parent=QModelIndex()) -> int:  # noqa: N802 (Qt API)
        return 0 if parent.isValid() or not self.cells else len(self.cells) + 1

    def columnCount(self, parent=QModelIndex()) -> int:  # noqa: N802
        return 0 if parent.isValid() else len(self.headers)

    def line_of(self, row: int) -> int:
        """The number of the line that a row of the table shows."""
        return row - 1 + self.first_number

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        row, column = index.row() - 1, index.column()
        if row < 0:
            return None
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole):
            cells = self.cells[row]
            return cells[column] if column < len(cells) else ""
        if role == Qt.ItemDataRole.TextAlignmentRole:
            return Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        names = self.line_of(index.row()) == self.names_line
        if role == Qt.ItemDataRole.FontRole and names:
            font = QFont()
            font.setBold(True)
            return font
        if role == Qt.ItemDataRole.ForegroundRole and not names and not self.read[row, column]:
            return QColor(tokens().muted)
        return None

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):  # noqa: N802
        if role not in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole):
            return None
        if orientation == Qt.Orientation.Vertical:
            if role == Qt.ItemDataRole.DisplayRole:
                return str(self.line_of(section)) if section else "Use as"
            return "Click for the line of the names, or of the first numbers" if section and self.first_number else None
        if section >= len(self.headers):
            return None
        name = self.headers[section]
        return name if role == Qt.ItemDataRole.DisplayRole else f"{name}\nDouble-click to type another name"


class _NameEdit(QLineEdit):
    """A column's name typed over in the header: Return and a click elsewhere
    take it, Esc leaves the old one."""

    def __init__(self, text: str, parent: QWidget, take: Callable[[str], None]) -> None:
        super().__init__(text, parent)
        self._take: Callable[[str], None] | None = take
        self.selectAll()

    def done(self, taken: bool) -> None:
        take, self._take = self._take, None
        if take is None:
            return
        self.hide()
        self.deleteLater()
        if taken:
            take(self.text().strip())

    def keyPressEvent(self, event) -> None:  # noqa: N802
        # (Handed on, Return would press Import and Esc Cancel.)
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Escape):
            event.accept()
            self.done(event.key() != Qt.Key.Key_Escape)
            return
        super().keyPressEvent(event)

    def focusOutEvent(self, event) -> None:  # noqa: N802
        super().focusOutEvent(event)
        if event.reason() != Qt.FocusReason.PopupFocusReason:  # (its own menu, with Paste)
            self.done(True)


class TableImportDialog(QDialog):
    """``files``, ``reading()``, ``wanted()`` and ``wanted_table()`` say what
    was chosen, once it was accepted."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Import Table")
        # Called with the first file before it is read: the main window
        # downloads one that a cloud drive keeps online only.
        self.make_local: Callable[[Path], bool] = lambda path: True
        self.files: list[Path] = []
        self.file: TableFile | None = None
        self._found = Reading()
        self._typed: dict[int, str] = {}  # names, by column
        self._uses: list[str] = []
        self._uses_chosen = False
        self._table: Table | None = None  # of the lines shown
        self._why_not = ""
        self._name_edit: _NameEdit | None = None
        self._build()
        self._show_file()

    # ............................................................ the widgets
    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        self.lbl_file = FormNoteLabel()  # as wide as the name, shortened where there is no room
        self.lbl_file.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)
        font = self.lbl_file.font()
        font.setBold(True)
        self.lbl_file.setFont(font)
        self.lbl_more = plain_label()
        self.edit_name = QLineEdit()
        self.edit_name.setToolTip("The first part of the datasets' names")
        self.edit_name.setMinimumWidth(110)
        self.cmb_table = QComboBox()
        self.cmb_table.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cmb_table.setMinimumContentsLength(12)
        self.lbl_table = QLabel("Table")
        self.btn_files = QPushButton("Choose Files…")
        self.btn_files.setAutoDefault(False)
        top = QHBoxLayout()
        top.addWidget(self.lbl_file)
        top.addWidget(self.lbl_more)
        top.addStretch(1)
        for label, field in ((QLabel("Name"), self.edit_name), (self.lbl_table, self.cmb_table)):
            top.addSpacing(8)
            label.setBuddy(field)
            top.addWidget(label)
            top.addWidget(field, 1)
        top.addSpacing(8)
        top.addWidget(self.btn_files)
        layout.addLayout(top)

        self.cmb_separator, self.cmb_decimal = QComboBox(), QComboBox()
        self.spin_names, self.spin_first = QSpinBox(), QSpinBox()
        self.spin_names.setToolTip("The line with the names of the columns; 0: none")
        self.spin_first.setToolTip("The line of the first numbers, counted from 1 as in an editor")
        for combo in (self.cmb_separator, self.cmb_decimal):
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        for spin in (self.spin_names, self.spin_first):
            spin.setMinimumWidth(spin.fontMetrics().horizontalAdvance("0000000") + 24)
        settings = FlowLayout(spacing=8)
        for text, field in (
            ("Columns apart by", self.cmb_separator), ("Decimal sign", self.cmb_decimal),
            ("Names in line", self.spin_names), ("Numbers from line", self.spin_first),
        ):
            pair = QWidget()  # the two stay together when the row wraps
            row = QHBoxLayout(pair)
            row.setContentsMargins(0, 0, 8, 0)
            label = QLabel(text)
            label.setBuddy(field)
            row.addWidget(label)
            row.addWidget(field)
            settings.addWidget(pair)
        layout.addLayout(settings)

        self.lines = _Lines(self)
        self.view = QTableView()
        self.view.setModel(self.lines)
        self.view.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.view.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.view.setWordWrap(False)
        self.view.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.view.setMinimumHeight(160)
        self.view.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        self.view.verticalHeader().setSectionsClickable(True)
        self.view.horizontalHeader().setSectionsClickable(True)
        self.view.horizontalHeader().setHighlightSections(False)
        layout.addWidget(self.view, 1)

        row = FlowLayout(spacing=12)
        row.addWidget(QLabel("Load as"))
        self.forms = QButtonGroup(self)
        self.form_buttons: dict[str, QRadioButton] = {}
        for form, text in _FORMS:
            self.form_buttons[form] = QRadioButton(text)
            self.forms.addButton(self.form_buttons[form])
            row.addWidget(self.form_buttons[form])
        self.form_buttons[CURVES].setChecked(True)
        layout.addLayout(row)

        self.lbl_comes = plain_label()
        self.lbl_comes.setWordWrap(True)
        self.lbl_comes.setMinimumHeight(2 * self.lbl_comes.fontMetrics().lineSpacing())
        self.lbl_comes.setAlignment(Qt.AlignmentFlag.AlignTop)
        set_label_role(self.lbl_comes, "hint")
        layout.addWidget(self.lbl_comes)

        self.btn_cancel, self.btn_import = QPushButton("Cancel"), QPushButton("Import")
        self.btn_cancel.setAutoDefault(False)
        self.btn_import.setDefault(True)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(self.btn_cancel)
        buttons.addWidget(self.btn_import)
        layout.addLayout(buttons)
        # Wide enough for the settings in one row.
        with signals_blocked(self.cmb_separator, self.cmb_decimal):
            self.cmb_separator.addItem("Semicolon (found)")
            self.cmb_decimal.addItem("Comma (found)")
        margins = layout.contentsMargins()
        wide = sum(settings.itemAt(index).sizeHint().width() + settings.spacing() for index in range(settings.count()))
        self.resize(
            max(860, wide + margins.left() + margins.right() + 8), max(600, 34 * self.fontMetrics().lineSpacing())
        )
        if self.screen() is not None:
            room = self.screen().availableSize()
            self.resize(min(self.width(), room.width() - 40), min(self.height(), room.height() - 60))

        self.btn_files.clicked.connect(self.choose_files)
        self.edit_name.textChanged.connect(self._say_what_comes)
        self.cmb_table.activated.connect(lambda _index: self._start_with_the_found())
        self.cmb_separator.activated.connect(self._separator_chosen)
        self.cmb_decimal.activated.connect(lambda _index: self._read())
        self.spin_names.valueChanged.connect(self._names_line_changed)
        self.spin_first.valueChanged.connect(lambda _value: self._read())
        self.forms.buttonToggled.connect(lambda _button, on: self._show_uses() if on else None)
        self.view.verticalHeader().sectionClicked.connect(self._ask_about_line)
        self.view.horizontalHeader().sectionDoubleClicked.connect(self._type_name)
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_import.clicked.connect(self.accept)

    # .............................................................. the files
    def choose_files(self) -> None:
        endings = sorted({".dat", ".json", *file_formats.SPECTRUM_FILE_SUFFIXES})
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Choose tables", "", file_formats.dialog_filters(file_formats.dialog_filter("Tables", endings)),
        )
        if paths:
            self.open_files(paths)

    def open_files(self, paths) -> None:
        """Show the first of these files. One that cannot be read leaves the
        window as it is, and is told below."""
        paths = [Path(path) for path in paths]
        if not self.make_local(paths[0]):
            return
        try:
            opened = open_table(paths[0])
        except (OSError, ValueError) as error:
            self._tell(str(error), warning=True)
            return
        self.file, self.files = opened, paths
        self._show_file()

    def _show_file(self) -> None:
        """A file as it was found, with nothing chosen yet."""
        file = self.file
        several = len(self.files) > 1
        self.lbl_file.setText(file.path.name if file else "No file")
        self.lbl_file.setToolTip(str(file.path) if file else "")
        self.lbl_more.setText(f"and {len(self.files) - 1} more" if several else "")
        self.lbl_more.setVisible(several)
        self.edit_name.setText(file.path.stem if file and not several else "")
        self.edit_name.setPlaceholderText("each file's own" if several else "")
        self.edit_name.setEnabled(file is not None and not several)
        tables = file.tables if file else []
        self.cmb_table.clear()
        self.cmb_table.addItems([table.path or "/" for table in tables])
        if tables:
            self.cmb_table.setCurrentIndex(tables.index(file.json_table()))
        for widget in (self.lbl_table, self.cmb_table):
            widget.setVisible(len(tables) > 1)
        self._found = found_reading(file.lines)[0] if file and not file.is_json else Reading()
        text_file = file is not None and not file.is_json
        for widget in (self.cmb_separator, self.cmb_decimal, self.spin_names, self.spin_first):
            widget.setEnabled(text_file)
        count = len(file.lines) if text_file else 1
        with signals_blocked(self.spin_names, self.spin_first, self.cmb_separator):
            self.spin_names.setRange(0, count)
            self.spin_first.setRange(1, count)
            self.spin_names.setValue(self._found.names)
            self.spin_first.setValue(self._found.first)
            found = next(name for name, sign in SEPARATORS.items() if sign == self._found.separator)
            self.cmb_separator.clear()
            if text_file:
                self.cmb_separator.addItem(f"{found.capitalize()} (found)", self._found.separator)
            for name in ("tab", "comma", "semicolon", "blanks"):
                self.cmb_separator.addItem(name.capitalize(), SEPARATORS[name])
        self.cmb_decimal.setCurrentIndex(0)
        self._fill_decimals()
        if not text_file:
            for combo in (self.cmb_separator, self.cmb_decimal):
                combo.setCurrentIndex(-1)
        self._start_with_the_found()

    def _fill_decimals(self) -> None:
        """The decimal signs, with the one that the numbers show first. It
        depends on the sign between the columns."""
        chosen = max(0, self.cmb_decimal.currentIndex())
        with signals_blocked(self.cmb_decimal):
            self.cmb_decimal.clear()
            if self.file is not None and not self.file.is_json:
                shown = decimal_found(self.file.lines[: self._shown()], replace(self.reading(), decimal=""))
                self.cmb_decimal.addItem(f"{_SIGNS[shown]} (found)", "")
            for sign, name in _SIGNS.items():
                self.cmb_decimal.addItem(name, sign)
            self.cmb_decimal.setCurrentIndex(chosen)

    def _start_with_the_found(self) -> None:
        self._typed.clear()
        self._uses, self._uses_chosen = [], False
        self._read()

    # .......................................................... what is chosen
    def reading(self) -> Reading:
        """How the text files are to be read."""
        return Reading(
            self.cmb_separator.currentData() or " ", self.cmb_decimal.currentData() or "",
            self.spin_names.value(), self.spin_first.value(),
        )

    def form(self) -> str:
        return next(form for form, button in self.form_buttons.items() if button.isChecked())

    def wanted_table(self) -> str:
        """The place of the table in a JSON file; "" where it has only one."""
        tables = self.file.tables if self.file else []
        return tables[self.cmb_table.currentIndex()].path if len(tables) > 1 else ""

    def wanted(self) -> Wanted:
        form = self.form()
        ys = tuple(index for index, use in enumerate(self._uses) if use == Y or use == X and form != CURVES)
        return Wanted(
            ys, self._uses.index(X) if X in self._uses and form == CURVES else None, form,
            tuple(sorted(self._typed.items())), self.edit_name.text().strip() if len(self.files) == 1 else "",
            seen=len(self._uses),
        )

    # .............................................................. following
    def _shown(self) -> int:
        """How many lines are shown: more where the numbers begin later."""
        return max(LINES_SHOWN, self._found.first + 50)

    def _looked_at(self) -> int:
        """How many lines are read to say what will come."""
        return max(self._shown(), self.spin_first.value() + LINES_SHOWN)

    def _separator_chosen(self) -> None:
        self._uses, self._uses_chosen = [], False  # these are other columns
        self._fill_decimals()
        self._read()

    def _names_line_changed(self) -> None:
        self._end_typing()
        self._typed.clear()
        self._read()

    def _read(self) -> None:
        """Read the lines shown with the settings as they are."""
        self._end_typing()
        file, self._table, self._why_not = self.file, None, ""
        cells: list[list[str]] = []
        if file is not None:
            how = self.reading()
            try:
                lines = [] if file.is_json else records(file.lines, how)[0]
                looked_at = replace(file, lines=lines[: self._looked_at()])
                self._table = read_table(looked_at, how, self.wanted_table()).table
            except ValueError as error:
                self._why_not = str(error)
            if file.is_json:
                cells = file.json_table(self.wanted_table()).cells(LINES_SHOWN)
            else:
                sign = None if how.separator == " " else how.separator
                cells = [[one_line(cell) for cell in _fields(line, sign)] for line in lines[: self._shown()]]
        width = self._table.width if self._table else max(map(len, cells), default=0)
        # (A title of many words has no more cells than the numbers.)
        cells = [row if len(row) <= width else [*row[: width - 1], " ".join(row[width - 1:])] for row in cells]
        holding = self._table.columns_with_numbers() if self._table else []
        if not self._uses_chosen or len(self._uses) != width:
            self._uses_chosen = False
            self._uses = [Y if index in holding else OUT for index in range(width)]
            if len(holding) > 1:
                self._uses[holding[0]] = X
        self._fill_table(cells, width)
        self._show_uses()

    def _fill_table(self, cells: list[list[str]], width: int) -> None:
        lines, same_size = self.lines, (len(cells), width) == (len(self.lines.cells), len(self.lines.headers))
        if not same_size:
            lines.beginResetModel()
        lines.cells, lines.headers = cells, [""] * width
        lines.first_number = 0 if self.file is not None and self.file.is_json else 1
        lines.read = np.zeros((len(cells), width), dtype=bool)
        if not same_size:
            lines.endResetModel()
            self._put_use_lists(width)

    def _put_use_lists(self, width: int) -> None:
        """A list "Use as" above each column."""
        size = None
        for column in range(width):
            combo = QComboBox()
            combo.addItems([X, Y, OUT])
            combo.setAccessibleName(f"Use column {column + 1} as")
            combo.activated.connect(lambda index, column=column: self._use(column, (X, Y, OUT)[index]))
            size = size or combo.sizeHint()
            self.view.setIndexWidget(self.lines.index(0, column), combo)
        if size is not None:
            self.view.setRowHeight(0, size.height() + 6)
            header = self.view.horizontalHeader()
            header.setMinimumSectionSize(size.width() + 6)
            header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)

    def use_list(self, column: int) -> QComboBox:
        return self.view.indexWidget(self.lines.index(0, column))

    def _use(self, column: int, use: str) -> None:
        if use == X:  # there is one at most
            self._uses = [Y if one == X else one for one in self._uses]
        self._uses[column], self._uses_chosen = use, True
        self._show_uses()

    def _show_uses(self) -> None:
        """The lists, the names, what is grey, and what will come."""
        lines, wanted = self.lines, self.wanted()
        lines.names_line = self.spin_names.value() if self.file is not None and not self.file.is_json else -1
        used = set(wanted.ys) | ({wanted.x} if wanted.x is not None else set())
        lines.read[:] = False
        if self._table is not None:
            names = column_names(self._table, wanted.x, wanted.names)
            lines.headers = [f"{name} ({units})" if units else name for name, units in names][: len(lines.headers)]
            lines.headers += [""] * (len(self._uses) - len(lines.headers))
            rows = np.asarray(self._table.lines) - lines.first_number
            here = rows < len(lines.cells)
            for column in used:
                if column < self._table.width:
                    lines.read[rows[here], column] = ~np.isnan(self._table.values[here, column])
        for column, use in enumerate(self._uses):
            self.use_list(column).setCurrentText(use)
        if lines.rowCount():
            lines.dataChanged.emit(lines.index(0, 0), lines.index(lines.rowCount() - 1, lines.columnCount() - 1))
            lines.headerDataChanged.emit(Qt.Orientation.Horizontal, 0, lines.columnCount() - 1)
            lines.headerDataChanged.emit(Qt.Orientation.Vertical, 0, lines.rowCount() - 1)
        self._say_what_comes()

    # ......................................................... what will come
    def _tell(self, text: str, *, warning: bool = False) -> None:
        self.lbl_comes.setText(text)
        set_label_role(self.lbl_comes, "warning" if warning else "hint")

    def _say_what_comes(self) -> None:
        ready, text = self._what_comes()
        self.btn_import.setEnabled(ready)
        self._tell(text, warning=self.file is not None and not ready)

    def _what_comes(self) -> tuple[bool, str]:
        """(whether there is something to import, that in words)."""
        table, wanted, file = self._table, self.wanted(), self.file
        if file is None:
            return False, _HOW
        if table is None:
            return False, f"{self._why_not}. Try another line, or another sign between the columns."
        if not wanted.ys:
            return False, "No column is used as Y."
        names = [name for name, _units in column_names(table, wanted.x, wanted.names)]
        goes_on = not file.is_json and len(file.lines) > self._looked_at()
        used = [*wanted.ys, *([wanted.x] if wanted.x is not None else [])]
        holding = set(table.columns_with_numbers())
        empty = [names[index] for index in used if index not in holding]
        if empty and not goes_on:
            return False, f"{', '.join(empty[:3])}: no numbers in this column. Leave it out."
        points = len(table.lines)
        if wanted.x is not None:
            points = int(np.isfinite(table.values[:, wanted.x]).sum())
        about = ""
        if goes_on:
            points, about = sum(1 for line in file.lines[self.spin_first.value() - 1:] if line.strip()), "up to "
        if points < 2:
            return False, "There are fewer than two lines of numbers."
        called = _dataset_names(wanted.name or file.path.stem, [names[index] for index in wanted.ys])
        if wanted.form == IMAGE:
            what, called = f"1 image of {len(wanted.ys)} × {about}{points} pixels", [wanted.name or file.path.stem]
        else:
            kind = "curve" if wanted.form == CURVES else "wave"
            over = "" if wanted.x is not None or wanted.form == WAVES else " over the point number"
            what = f"{len(called)} {kind}{'s' if len(called) > 1 else ''} of {about}{points} points{over}"
        if len(self.files) > 1:
            what += f" from the first of {len(self.files)} files"
        listed = ", ".join(called[:3]) + (", …" if len(called) > 3 or len(self.files) > 1 else "")
        return True, f"{what}: {listed}"

    # .................................................. the lines and the names
    def _ask_about_line(self, row: int) -> None:
        """A click on the number of a line: is it that of the names, or the
        first with numbers?"""
        if row < 1 or self.file is None or self.file.is_json:
            return
        number = self.lines.line_of(row)
        menu = QMenu(self)
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        menu.addAction("Names in this line").triggered.connect(lambda: self.spin_names.setValue(number))
        menu.addAction("Numbers from this line").triggered.connect(lambda: self.spin_first.setValue(number))
        header = self.view.verticalHeader()
        below = QPoint(header.width() // 2, header.sectionViewportPosition(row) + header.sectionSize(row))
        menu.popup(header.viewport().mapToGlobal(below))
        self.line_menu = menu

    def _type_name(self, column: int) -> None:
        """A double-click on a column's name: type another one."""
        if self._table is None or not 0 <= column < len(self.lines.headers):
            return
        self._end_typing()
        header = self.view.horizontalHeader()

        def take(name: str) -> None:
            if name == self.lines.headers[column]:
                return
            self._typed.pop(column, None)  # emptied: the file's own name again
            if name:
                self._typed[column] = name
            self._show_uses()

        self._name_edit = _NameEdit(self.lines.headers[column], header.viewport(), take)
        self._name_edit.setGeometry(
            header.sectionViewportPosition(column), 0, header.sectionSize(column), header.viewport().height()
        )
        self._name_edit.show()
        self._name_edit.setFocus()

    def _end_typing(self) -> None:
        edit, self._name_edit = self._name_edit, None
        if edit is not None:
            edit.done(True)

    def accept(self) -> None:
        self._end_typing()  # (on the Mac a button does not take the keys)
        if self.btn_import.isEnabled():
            super().accept()
