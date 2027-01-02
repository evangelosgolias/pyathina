"""Export Profiles (1D data): the window of File > Export > Export Profiles…,
which writes one or several 1D datasets as text, in one file or a file each.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Iterable, Sequence
from os.path import commonprefix
from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFontDatabase, QFontMetricsF, QTextOption
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QSizePolicy,
    QVBoxLayout,
)

from pyathina.cursors import wait_cursor
from pyathina.export_dialogs import ask_replace_file, beside_sources, file_name, may_export_to
from pyathina.file_checks import is_there
from pyathina.formatting import composed, no_unit, storable
from pyathina.qt_signals import signals_blocked
from pyathina.text_export import Curve, TextFormat, curve_lines, other_x, write_curves
from pyathina.ui_features import ElidedLabel, show_tick_boxes, tick_by_row, wrap_without_widening

logger = logging.getLogger(__name__)

PREVIEW_ROWS = 5
PREVIEW_WIDTH = 300  # signs of a line: the metadata of a dataset can have thousands
LONGEST_NAME = 200  # bytes: disks take 255, with the ending
# Names that Windows keeps for devices, with any ending.
_DEVICES = {"CON", "PRN", "AUX", "NUL", *(f"{port}{number}" for port in ("COM", "LPT") for number in range(1, 10))}


def made_different(names: Iterable[str]) -> list[str]:
    """``names`` with a number behind those that were there before: Fe, Fe_2."""
    names = list(names)
    found: list[str] = []
    for name in names:
        number, one = 1, name
        while one in found or number > 1 and one in names:
            number += 1
            one = f"{name}_{number}"
        found.append(one)
    return found


def file_stem(name: str) -> str:
    """``name`` as one that files can have on each system."""
    stem = file_name(storable(name))
    if stem.partition(".")[0].rstrip().upper() in _DEVICES:
        stem = f"_{stem}"
    return stem.encode()[:LONGEST_NAME].decode(errors="ignore").rstrip()


def file_paths(names: Iterable[str], folder: Path, suffix: str, source_files: Collection[Path]) -> list[Path]:
    """A file for each of ``names``, no two alike on the Mac and Windows, which
    take a and A for the same, and none that the data came from."""
    paths: list[Path] = []
    taken: set[str] = set()
    for name in names:
        stem, number = file_stem(name), 1
        while True:
            path = beside_sources(folder / f"{stem}{f'_{number}' if number > 1 else ''}{suffix}", source_files)
            key = composed(path.name).casefold()
            if key not in taken:
                break
            number += 1
        taken.add(key)
        paths.append(path)
    return paths


class _DatasetList(QListWidget):
    """The datasets, with tick boxes; they are dragged into another order."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setAccessibleName("Datasets")
        show_tick_boxes(self)
        tick_by_row(self)


class ExportProfilesDialog(QDialog):
    """Writes the files itself when Export is pressed (``written``), so that it
    stays open, as it was set, when they cannot be written."""

    def __init__(
        self,
        curves: Sequence[Curve],
        *,
        folder: Path,
        source_files: Collection[Path] = (),
        left_out: str = "",
        parent=None,
    ) -> None:
        """``left_out``: what is said of curves that cannot be in the list."""
        super().__init__(parent)
        self.folder = Path(folder)
        self.written: list[Path] = []
        self._source_files = source_files
        self._left_out = left_out
        self._named = False  # the user typed the file's name
        self._curves = list(curves)
        self.setWindowTitle("Export Profiles (1D data)")

        self.list = _DatasetList()
        for index, curve in enumerate(self._curves):
            row = QListWidgetItem()
            row.setData(Qt.ItemDataRole.UserRole, index)
            row.setToolTip(curve.name)
            # (Not one to drop on: a dataset dropped there took its place.)
            row.setFlags(
                Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
                | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsDragEnabled
            )
            row.setCheckState(Qt.CheckState.Checked)
            self.list.addItem(row)
        self.rad_one_x = QRadioButton("One file, one x column for all")
        self.rad_pairs = QRadioButton("One file, x and y for each dataset")
        self.rad_files = QRadioButton("A file for each dataset, with its own name")
        self.rad_one_x.setChecked(True)
        group = QButtonGroup(self)
        for button in (self.rad_one_x, self.rad_pairs, self.rad_files):
            group.addButton(button)
        self.chk_csv = QCheckBox("CSV (comma) in place of TXT (tab)")
        self.chk_names = QCheckBox("Names in the first line")
        self.chk_units = QCheckBox("Units with the names")
        self.chk_metadata = QCheckBox("Metadata, in lines with # above")
        self.chk_names.setChecked(True)
        self.chk_units.setChecked(True)

        top = QGridLayout()
        top.setHorizontalSpacing(24)
        top.addWidget(QLabel("Datasets (drag to change the order)"), 0, 0)
        top.addWidget(QLabel("Write"), 0, 1)
        top.addWidget(self.list, 1, 0)
        choices = QVBoxLayout()
        choices.setSpacing(10)
        for button in (self.rad_one_x, self.rad_pairs, self.rad_files):
            choices.addWidget(button)
        choices.addSpacing(8)
        for box in (self.chk_csv, self.chk_names, self.chk_units, self.chk_metadata):
            choices.addWidget(box)
        choices.addStretch(1)
        top.addLayout(choices, 1, 1)
        top.setColumnStretch(0, 1)
        top.setColumnStretch(1, 1)

        self.edit_name = QLineEdit()
        self.edit_name.setMinimumWidth(180)
        self.edit_name.setAccessibleName("File name")
        self.lbl_name = QLabel("File name")
        self.lbl_suffix = QLabel()
        self.lbl_folder = ElidedLabel()
        self.lbl_folder.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.btn_folder = QPushButton("Change…")
        self.btn_folder.setAutoDefault(False)
        where = QHBoxLayout()
        where.addWidget(self.lbl_name)
        where.addWidget(self.edit_name, stretch=2)
        where.addWidget(self.lbl_suffix)
        where.addWidget(self.lbl_folder, stretch=2)
        where.addWidget(self.btn_folder)

        self.lbl_preview = ElidedLabel()
        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.preview.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.GeneralFont))
        self.preview.setAccessibleName("Preview")
        rows = self.preview.fontMetrics().lineSpacing() * (PREVIEW_ROWS + 2)
        self.preview.setMinimumHeight(rows + self.preview.horizontalScrollBar().sizeHint().height() + 14)

        self.lbl_said = wrap_without_widening(QLabel())
        self.lbl_said.setTextFormat(Qt.TextFormat.PlainText)
        self.lbl_said.setMinimumHeight(2 * self.lbl_said.fontMetrics().lineSpacing() + 2)
        self.lbl_said.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.btn_export = buttons.addButton("Export", QDialogButtonBox.ButtonRole.AcceptRole)
        below = QHBoxLayout()
        below.addWidget(self.lbl_said, stretch=1)
        below.addWidget(buttons)

        layout = QVBoxLayout(self)
        layout.addLayout(top, stretch=1)
        layout.addLayout(where)
        layout.addWidget(self.lbl_preview)
        layout.addWidget(self.preview, stretch=1)
        layout.addLayout(below)
        self.btn_export.setDefault(True)
        self.resize(760, 560)

        self.list.itemChanged.connect(lambda _item: self._show())
        self.list.model().rowsMoved.connect(lambda *_args: self._show())
        self.list.model().rowsInserted.connect(lambda *_args: self._show())
        self.list.model().rowsRemoved.connect(lambda *_args: self._show())
        group.buttonClicked.connect(lambda _button: self._show())
        for box in (self.chk_csv, self.chk_names, self.chk_units, self.chk_metadata):
            box.toggled.connect(lambda _checked: self._show())
        self.edit_name.textEdited.connect(self._name_typed)
        self.btn_folder.clicked.connect(self._choose_folder)
        buttons.accepted.connect(self._export)
        buttons.rejected.connect(self.reject)
        self._show()

    # ............................................................ what is set
    def _rows(self) -> list[QListWidgetItem]:
        return [self.list.item(index) for index in range(self.list.count())]

    def _curve(self, row: QListWidgetItem) -> Curve:
        return self._curves[row.data(Qt.ItemDataRole.UserRole)]

    def chosen(self) -> list[Curve]:
        """The curves ticked, in the order of the list."""
        return [self._curve(row) for row in self._rows() if row.checkState() == Qt.CheckState.Checked]

    def text_format(self) -> TextFormat:
        return TextFormat(
            pairs=self.rad_pairs.isChecked(), csv=self.chk_csv.isChecked(), names=self.chk_names.isChecked(),
            units=self.chk_units.isChecked(), metadata=self.chk_metadata.isChecked(),
        )

    def _name_typed(self, _text: str) -> None:
        self._named = True
        self._show()

    def _offered_name(self, curves: Sequence[Curve], suffix: str) -> str:
        """The dataset's name, or what the names of several begin with."""
        if len(curves) == 1:
            name = curves[0].name
        else:
            shared = commonprefix([curve.name for curve in curves]).strip(" _-.([")
            name = f"{shared}_series" if len(shared) > 1 else "profiles"
        return file_paths([name], self.folder, suffix, self._source_files)[0].name.removesuffix(suffix)

    def files(self) -> list[tuple[Path, list[Curve]]]:
        """Each file to write, and the curves in it."""
        curves, suffix = self.chosen(), self.text_format().suffix
        if self.rad_files.isChecked():
            paths = file_paths([curve.name for curve in curves], self.folder, suffix, self._source_files)
            return [(path, [curve]) for path, curve in zip(paths, curves)]
        typed = self.edit_name.text().strip()
        if typed.casefold().endswith(suffix):
            typed = typed[:-len(suffix)]
        return [(self.folder / f"{file_stem(typed)}{suffix}", curves)]

    def _problem(self, curves: Sequence[Curve]) -> str:
        """Why nothing can be written as it is set."""
        if not curves:
            return "Tick at least one dataset."
        if empty := next((curve.name for curve in curves if curve.profile.size == 0), ""):
            return f"{empty} has no points: untick it."
        if self.rad_one_x.isChecked():
            for curve in curves[1:]:
                if why := other_x(curve, curves[0]):
                    return f"{curve.name} {why}: untick it, or write x and y for each dataset."
        if not self.rad_files.isChecked() and not self.edit_name.text().strip():
            return "Type a name for the file."
        return ""

    def _unit_for_all(self, curves: Sequence[Curve]) -> str | None:
        """Said where one column of x is for datasets with and without a unit."""
        without = [curve.name for curve in curves if no_unit(curve.x_units)]
        if not self.rad_one_x.isChecked() or len(without) in (0, len(curves)):
            return None
        more = f" and {len(without) - 1} more have" if len(without) > 1 else " has"
        unit = "none" if no_unit(curves[0].x_units) else curves[0].x_units
        return f"{without[0]}{more} no unit of x: the file gives {unit} for all."

    def _other_names(self, files: Sequence[tuple[Path, Sequence[Curve]]], suffix: str) -> list[str]:
        """Of the names that a file cannot have as they are."""
        if self.rad_files.isChecked():
            names = [curves[0].name for _path, curves in files]
        else:
            names = [self.edit_name.text().strip().removesuffix(suffix)]
        return [
            f"{name} is written as {path.name}"
            for name, (path, _curves) in zip(names, files) if name + suffix != path.name
        ]

    # ............................................................ what is shown
    def _show(self) -> None:
        """Everything that follows from what is set."""
        rows, curves, form = self._rows(), self.chosen(), self.text_format()
        if len(rows) != len(self._curves):
            return  # (in the middle of a drag)
        with signals_blocked(self.list):
            for row in rows:
                curve = self._curve(row)
                points = f"{curve.profile.size} point{'' if curve.profile.size == 1 else 's'}"
                if self.rad_one_x.isChecked() and curves and other_x(curve, curves[0]):
                    points += ", other x values"
                row.setText(f"{curve.name}     {points}")
        each = self.rad_files.isChecked()
        self.chk_units.setEnabled(form.names)
        for widget in (self.lbl_name, self.edit_name, self.lbl_suffix):
            widget.setEnabled(not each)
        if not self._named and curves:
            self.edit_name.setText(self._offered_name(curves, form.suffix))
        self.lbl_suffix.setText(form.suffix)
        self.lbl_folder.setText(f"Folder: {self.folder.name or self.folder}")
        self.lbl_folder.setToolTip(str(self.folder))

        problem, files = self._problem(curves), self.files()
        self.btn_export.setEnabled(not problem)
        self.lbl_preview.setText(f"Preview of {files[0][0].name}" if each and not problem else "Preview")
        self._show_lines([] if problem else self._preview_lines(files[0][1], form))
        others = [] if problem else self._other_names(files, form.suffix)
        if problem:
            said = problem
        else:
            lines = max(curve.profile.size for curve in curves)
            said = f"{len(curves)} dataset{'' if len(curves) == 1 else 's'}, "
            said += (
                f"{len(files)} file{'' if len(files) == 1 else 's'}" if each
                else f"{lines} line{'' if lines == 1 else 's'}"
            )
            more = f", and {len(others) - 1} more with another name" if len(others) > 1 else ""
            said += f". {others[0]}{more}." if others else "." if self._left_out else ""
            if (unit := self._unit_for_all(curves)) is not None:
                said = f"{said.removesuffix('.')}. {unit}"
        said = f"{said} {self._left_out}".strip()
        self.lbl_said.setText(said)
        self.lbl_said.setToolTip("\n".join([said, *others]))

    @staticmethod
    def _preview_lines(curves: Sequence[Curve], form: TextFormat) -> list[str]:
        lines = list(curve_lines(curves, form, PREVIEW_ROWS))
        if max(curve.profile.size for curve in curves) > PREVIEW_ROWS:
            lines.append("…")
        return [line if len(line) <= PREVIEW_WIDTH or not line.startswith("# ") else f"{line[:PREVIEW_WIDTH]}…" for line in lines]

    def _show_lines(self, lines: Sequence[str]) -> None:
        """The lines, the columns between tabs as wide as what is in them."""
        width, place, stops = QFontMetricsF(self.preview.font()).horizontalAdvance, 0.0, []
        for cells in zip(*(line.split("\t") for line in lines if "\t" in line and not line.startswith("# "))):
            place += max(map(width, cells)) + 24.0
            stops.append(QTextOption.Tab(place, QTextOption.TabType.LeftTab))
        option = self.preview.document().defaultTextOption()
        option.setTabs(stops)
        self.preview.document().setDefaultTextOption(option)
        self.preview.setPlainText("\n".join(lines))

    # ............................................................ the files
    def _choose_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Folder for the export", str(self.folder))
        if folder:
            self.folder = Path(folder)
            self._show()

    def _export(self) -> None:
        files = self.files()
        if not self.btn_export.isEnabled():
            return
        paths = [path for path, _curves in files]
        if self.rad_files.isChecked():  # (none is one that the data came from)
            there = [path for path in paths if is_there(path)]
            if there and not ask_replace_file(self, *there):
                return
        elif not may_export_to(self, paths[0], self._source_files, asked=None):
            return
        QApplication.setOverrideCursor(wait_cursor())
        try:
            try:
                write_curves(files, self.text_format())
            finally:
                QApplication.restoreOverrideCursor()
        except (OSError, ValueError) as exc:
            logger.exception("Profile export failed")
            why = f"{exc.strerror or exc}." if isinstance(exc, OSError) else str(exc)
            if isinstance(exc, PermissionError):
                why += " Is it open in another program, such as Excel?"
            name = Path(getattr(exc, "filename", None) or paths[0]).name
            none = " None of the files was written." if len(files) > 1 else ""
            QMessageBox.warning(self, "Export Profiles", f"{name} could not be written in {self.folder}: {why}{none}")
            return
        self.written = paths
        self.accept()
