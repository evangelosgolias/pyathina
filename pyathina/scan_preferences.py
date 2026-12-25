"""Preferences > Scan List: how often to look for new scans, and which file names
are those of a scan (:mod:`pyathina.scan_patterns`), with a guide and a place to
try them."""

from __future__ import annotations

import os
from html import escape

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QAbstractItemDelegate,
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from pyathina.file_checks import without_quotes
from pyathina.qt_signals import signals_blocked
from pyathina.scan_patterns import Rules, ScanLine, ScanName, of_folder, series_in, why_wrong
from pyathina.scans import may_be_image
from pyathina.theme import set_label_role, tokens
from pyathina.ui_features import show_tick_boxes, wrap_without_widening
from pyathina.window_placement import place_beside

NEW_LINE = ScanLine("My scans", "{name}_{number}")
NAME, PATTERN = range(2)

# (What to write, what it stands for) of the guide.
GUIDE_WORDS = (
    ("{scan}", "The ScanID, digits only: 0390"),
    ("{name}", "A ScanID of any text, as long as possible: Co_scan12"),
    ("{number}", "Digits that count the images of a scan: 0001"),
    ("{date} {time}", "When the image was taken: 20260612 and 101530. Use both."),
    ("{session}", "The date of the session: 20260610"),
    ("*", "Any text, or none"),
    ("?", "Exactly one character"),
)
# (A file, the line that fits it.) A click adds the line.
EXAMPLES = (
    ("20260612_101530-20260610-0390.dat", ScanLine("MAXPEEM, single images", "{date}_{time}-{session}-{scan}")),
    ("Co_scan12_0001.tif", ScanLine("Name and number", "{name}_{number}")),
    ("Fe_L3_0012_avg.tif", ScanLine("Name, number, any end", "{name}_{number}_*")),
    ("run7 image 003.tif", ScanLine("Run and image", "run{scan} image {number}")),
)


class PatternGuide(QDialog):
    """What to write in a pattern, and examples to click."""

    chosen = pyqtSignal(int)  # which of EXAMPLES

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("File names of a scan")
        self.page = QTextBrowser()
        self.page.setOpenLinks(False)
        self.page.anchorClicked.connect(lambda url: self.chosen.emit(int(url.path())))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.page)
        self.resize(620, 480)
        self.refresh_look()

    def refresh_look(self) -> None:
        color = tokens().on_text
        words = "".join(
            f"<tr><td><code>{escape(word)}</code></td><td>{escape(means)}</td></tr>" for word, means in GUIDE_WORDS
        )
        examples = "".join(
            f"<tr><td style='white-space: nowrap'>{escape(file)}</td>"
            f"<td><a href='example:{number}' style='color:{color}'><code>{escape(line.pattern)}</code></a></td></tr>"
            for number, (file, line) in enumerate(EXAMPLES)
        )
        self.page.setHtml(
            "<p>Write the name of a file without its ending, with these words in place of what changes:</p>"
            f"<table cellpadding='4' width='100%'>{words}</table>"
            "<p>All the rest must be the same in the name, large and small letters too. <code>{scan}</code> or "
            "<code>{name}</code> is needed; files with the same ScanID in one folder are one scan. "
            "The first ticked line that fits a file counts.</p>"
            "<p><b>You need no line</b> for single images: those that fit none have a row each. Nor for a folder with "
            "one series, scan101.dat, scan102.dat and so on: that is a scan already, with the name of the folder.</p>"
            "<p><b>Examples.</b> A click on a pattern adds it as a line.</p>"
            f"<table cellpadding='4' width='100%'>{examples}</table>"
            "<p><b>Careful with *</b>: what it covers is not looked at, so Co_scan12 and Fe_scan12 in one folder "
            "become one scan with <code>*_scan{scan}</code>.</p>"
        )


class ScanLines(QGroupBox):
    """The table of the lines, tried from the top."""

    changed = pyqtSignal()
    added = pyqtSignal(int)  # an example of the guide

    def __init__(self) -> None:
        super().__init__("File names of a scan")
        self.table = QTableWidget(0, 2)
        show_tick_boxes(self.table)
        self.table.setAccessibleName("File names of a scan")
        self.table.setHorizontalHeaderLabels(["Name", "File name without its ending"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.setTabKeyNavigation(False)
        self.table.setMinimumSize(120, 110)
        header = self.table.horizontalHeader()
        header.setHighlightSections(False)
        header.setStretchLastSection(True)
        header.setSectionResizeMode(NAME, QHeaderView.ResizeMode.Interactive)
        self.table.setColumnWidth(NAME, self.table.fontMetrics().horizontalAdvance("MAXPEEM, single images") + 44)
        self.btn_add, self.btn_remove, self.btn_guide = QPushButton("Add"), QPushButton("Remove"), QPushButton("Guide")
        self.btn_guide.setToolTip("The words and wildcards, with examples")
        buttons = QHBoxLayout()
        for button in (self.btn_add, self.btn_remove, self.btn_guide):
            button.setAutoDefault(False)
            buttons.addWidget(button)
        buttons.addStretch()
        layout = QVBoxLayout(self)
        layout.addWidget(self.table)
        layout.addLayout(buttons)
        self.guide: PatternGuide | None = None
        self.table.itemChanged.connect(lambda _item: self._changed())
        self.table.itemSelectionChanged.connect(self._changed)
        self.btn_add.clicked.connect(self._add_new)
        self.btn_remove.clicked.connect(self._remove)
        self.btn_guide.clicked.connect(self.show_guide)
        self._changed()

    def value(self) -> tuple[ScanLine, ...]:
        self._take_typed()
        return tuple(self.line(row) for row in range(self.table.rowCount()))

    def setValue(self, lines) -> None:  # noqa: N802 (as of a QSpinBox)
        with signals_blocked(self.table):
            self.table.setRowCount(0)
            for line in lines:
                self._append(ScanLine(*line))
        self._changed()

    def line(self, row: int) -> ScanLine:
        name, pattern = self.table.item(row, NAME), self.table.item(row, PATTERN)
        return ScanLine(name.text().strip(), pattern.text().strip(), name.checkState() == Qt.CheckState.Checked)

    def wrong(self) -> tuple[ScanLine, str] | None:
        """A line that is wrong, and why: the selected one, else one that is
        ticked."""
        rows = range(self.table.rowCount())
        for row in [row for row in rows if row == self._selected()] + [row for row in rows if self.line(row).on]:
            if why := why_wrong(self.line(row).pattern):
                return self.line(row), why
        return None

    def add(self, line: ScanLine) -> None:
        """Add a line, or select and tick the one with the same pattern."""
        rows = range(self.table.rowCount())
        row = next((row for row in rows if self.line(row).pattern == line.pattern), None)
        if row is None:
            with signals_blocked(self.table):
                self._append(line)
            row = self.table.rowCount() - 1
        self.table.item(row, NAME).setCheckState(Qt.CheckState.Checked)
        self.table.setCurrentCell(row, PATTERN)
        self._changed()

    def show_guide(self) -> None:
        if self.guide is None:
            self.guide = PatternGuide(self)
            self.guide.chosen.connect(self.added)
            # (Wider than the Preferences: its window was first made centred
            # on them, at the edge of the screen beyond it.)
            place_beside(self.guide, self.window())
        self.guide.refresh_look()
        self.guide.show()
        self.guide.raise_()

    # ............................................................ inside
    def _append(self, line: ScanLine) -> None:
        row = self.table.rowCount()
        self.table.insertRow(row)
        name = QTableWidgetItem(line.name)
        name.setFlags(name.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        name.setCheckState(Qt.CheckState.Checked if line.on else Qt.CheckState.Unchecked)
        self.table.setItem(row, NAME, name)
        self.table.setItem(row, PATTERN, QTableWidgetItem(line.pattern))

    def _selected(self) -> int:
        rows = self.table.selectionModel().selectedRows()
        return rows[0].row() if rows else -1

    def _add_new(self) -> None:
        self._take_typed()
        with signals_blocked(self.table):
            self._append(NEW_LINE)
        self.table.setCurrentCell(self.table.rowCount() - 1, PATTERN)
        self.table.setFocus()
        self.table.editItem(self.table.currentItem())
        self._changed()

    def _remove(self) -> None:
        self.table.removeRow(self._selected())
        self._changed()

    def _take_typed(self) -> None:
        """What is typed in a cell counts as it stands: on the Mac a click on a
        button leaves the keyboard there."""
        for editor in self.table.viewport().findChildren(QLineEdit):
            if editor.isVisible():
                self.table.commitData(editor)
                self.table.closeEditor(editor, QAbstractItemDelegate.EndEditHint.NoHint)

    def _changed(self) -> None:
        with signals_blocked(self.table):
            for row in range(self.table.rowCount()):
                item = self.table.item(row, PATTERN)
                why = why_wrong(item.text().strip())
                item.setToolTip(why or item.text())
                item.setData(Qt.ItemDataRole.ForegroundRole, QColor(tokens().warning) if why else None)
        self.btn_remove.setEnabled(self._selected() >= 0)
        self.changed.emit()


class _FileField(QLineEdit):
    """Return in it tries the name, and is not the OK of the Preferences."""

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().keyPressEvent(event)
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            event.accept()


class ScanListPage(QWidget):
    """The tab."""

    def __init__(self, seconds: tuple[int, int]) -> None:
        super().__init__()
        self.seconds = QSpinBox()
        self.seconds.setRange(*seconds)
        self.seconds.setSuffix(" s")
        self.seconds.setFixedWidth(90)
        self.seconds.setToolTip("In the scan list, while its tick is on. Refresh there looks at once.")
        look = QHBoxLayout()
        label = QLabel("Look for new scans every")
        label.setBuddy(self.seconds)
        look.addWidget(label)
        look.addWidget(self.seconds)
        look.addStretch()

        self.lines = ScanLines()
        self.series = QCheckBox("A folder with a series of images is a scan")
        note = wrap_without_widening(QLabel(
            "When their names fit no line above and differ only in one number: scan101.dat, scan102.dat … "
            "The ScanID is the name of the folder. It has no other folders in it."
        ))
        set_label_role(note, "hint")

        trial = QGroupBox("Try it")
        self.edit_file = _FileField()
        self.edit_file.setAccessibleName("A file of yours")
        self.edit_file.setPlaceholderText(EXAMPLES[1][0])
        self.btn_choose = QPushButton("Choose…")
        self.btn_choose.setAutoDefault(False)
        self.lbl_answer = wrap_without_widening(QLabel())
        self.lbl_answer.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.lbl_answer.setTextFormat(Qt.TextFormat.PlainText)
        # Room for three lines, so that nothing moves as one types.
        self.lbl_answer.setFixedHeight(3 * self.lbl_answer.fontMetrics().lineSpacing() + 2)
        grid = QGridLayout(trial)
        grid.addWidget(QLabel("A file of yours"), 0, 0)
        grid.addWidget(self.edit_file, 0, 1)
        grid.addWidget(self.btn_choose, 0, 2)
        grid.addWidget(self.lbl_answer, 1, 0, 1, 3)

        layout = QVBoxLayout(self)
        layout.addLayout(look)
        layout.addWidget(self.lines, 1)
        layout.addWidget(self.series)
        layout.addWidget(note)
        layout.addWidget(trial)

        self.lines.changed.connect(self._answer)
        self.lines.added.connect(self._add_example)
        self.series.toggled.connect(lambda _on: self._answer())
        self.edit_file.textChanged.connect(lambda _text: self._answer())
        self.btn_choose.clicked.connect(self._choose)
        self._answer()

    def is_right(self) -> bool:
        """Whether no ticked line is wrong; the first that is gets selected."""
        for row, line in enumerate(self.lines.value()):
            if line.on and why_wrong(line.pattern):
                self.lines.table.setCurrentCell(row, PATTERN)
                return False
        return True

    def _add_example(self, number: int) -> None:
        file, line = EXAMPLES[number]
        self.lines.add(line)
        if not self.edit_file.text().strip() or self.edit_file.text() in [example for example, _line in EXAMPLES]:
            self.edit_file.setText(file)

    def _choose(self) -> None:
        path, _filter = QFileDialog.getOpenFileName(self, "A file of a scan", os.path.dirname(self.edit_file.text()))
        if path:  # (nothing is read of it)
            self.edit_file.setText(path)

    def _answer(self) -> None:
        """What the lines make of the file, or what is wrong with one."""
        wrong = self.lines.wrong()
        if wrong is not None:
            line, why = wrong
            self._say(f"{line.name or line.pattern}: {why}", "warning")
            return
        path = without_quotes(self.edit_file.text())
        name = os.path.basename(path)
        if not name:
            self._say("Type the name of a file, and see what athina reads in it.", "hint")
        elif not may_be_image(name):
            self._say(
                "athina imports no images from such a file. Type the name with its ending, .tif for example.", "warning"
            )
        else:
            self._say(*self._what_is_read(name, os.path.dirname(path)))

    def _what_is_read(self, name: str, folder: str) -> tuple[str, str]:
        found = Rules(tuple(self.lines.line(row) for row in range(self.lines.table.rowCount()))).read(name)
        if found is not None:
            line, said = found
            return f"✓ {line.name or line.pattern}: {read_text(said)}", "success"
        if not self.series.isChecked() or not series_in([os.path.splitext(name)[0]]):
            return "No line fits. This image has a row of its own in the scan list.", "warning"
        its_name = of_folder(folder).scan_id if folder else "the name of the folder"
        return f"No line fits. In a folder of its own, a series of such names is a scan. ScanID: {its_name}", "success"

    def _say(self, text: str, role: str) -> None:
        set_label_role(self.lbl_answer, role)
        self.lbl_answer.setText(text)
        self.lbl_answer.setToolTip(text if role != "hint" else "")


def read_text(said: ScanName) -> str:
    """``ScanID 0390, image 1, 2026-06-12 10:15:30, session 20260610``"""
    found = [f"ScanID {said.scan_id}"]
    if said.number >= 0:
        found.append(f"image {said.number}")
    if said.taken is not None:
        found.append(f"{said.taken:%Y-%m-%d %H:%M:%S}")
    if said.session:
        found.append(f"session {said.session}")
    return ", ".join(found)
