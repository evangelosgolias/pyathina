"""The set bar of Peak fitting, the sum rules and the 1D operations: choose
a set of spectra (pyathina.spectrum_sets), step through it (◀ n of N ▶)
and run the tool on all of them; the table of a set's results; and the
progress of a run over a set."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QProgressDialog,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from pyathina.export_dialogs import save_csv
from pyathina.plain_text import plain_label
from pyathina.spectrum_sets import SET_HINT, SpectrumSet
from pyathina.theme import set_button_role, set_label_role, set_themed_style, tabular_digits
from pyathina.ui_features import ElidedLabel, wrap_without_widening
from pyathina.qt_signals import signals_blocked

NO_SET = "No set"
# (header, [(dataset id, cells)]): the results of a set, shown (False) or
# exact (True, for the CSV).
ResultRows = Callable[[bool], tuple[list[str], list[tuple[str, list[str]]]]]


class ShrinkingButton(QPushButton):
    """A button that shows a shorter text when there is no room for its
    own, so that it never widens its window."""

    def __init__(self, text: str, short: str | None = None, parent=None) -> None:
        super().__init__(text, parent)
        self._long = str(text)
        self._short = str(short or text)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)

    def full_text(self) -> str:
        return self._long

    def _hint_for(self, text: str) -> QSize:
        hint = super().sizeHint()
        metrics = self.fontMetrics()
        extra = metrics.horizontalAdvance(text) - metrics.horizontalAdvance(super().text())
        return QSize(hint.width() + extra, hint.height())

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt API)
        return self._hint_for(self._long)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 (Qt API)
        return self._hint_for(self._short)

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().resizeEvent(event)
        shown = self._long if self.width() >= self.sizeHint().width() else self._short
        if super().text() != shown:
            self.setText(shown)


def set_action_button(text: str, tooltip: str = "", *, short: str | None = None) -> QPushButton:
    """A button of the set bar (``short``: its text when there is no room
    for the whole)."""
    button = ShrinkingButton(text, short)
    button.setToolTip(tooltip)
    set_button_role(button, "neutral", radius=6, padding="2px 10px")
    return button


class SetBar(QFrame):
    """Choose a set of spectra, step through it and run the tool on all
    (the buttons the tool adds). One row; ``compact`` puts it on three
    for a narrow panel."""

    set_changed = pyqtSignal(object)  # the SpectrumSet chosen, or None
    member_changed = pyqtSignal(str)  # the dataset to show

    def __init__(self, parent=None, *, compact: bool = False, hint: str = SET_HINT) -> None:
        super().__init__(parent)
        self.setObjectName("setBar")
        set_themed_style(self, "set_bar")
        self._sets: list[SpectrumSet] = []
        self._set: SpectrumSet | None = None
        self._index = -1
        self._hint = hint
        # While the tool runs on the set: sets given meanwhile wait for its end.
        self._busy = False
        self._waiting: list[SpectrumSet] | None = None
        # The dataset the tool shows, or what tells it: a set that has it
        # starts there.
        self.preferred_member: str | Callable[[], str | None] | None = None

        label = QLabel("Set")
        self.cmb_set = QComboBox()
        # As wide as the names when there is room, narrower (shortened)
        # when not: the bar never widens its window.
        self.cmb_set.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.cmb_set.setMinimumWidth(96)
        self.cmb_set.setMaximumWidth(320)
        self.cmb_set.setToolTip(hint)
        self.btn_previous = QToolButton()
        self.btn_previous.setText("◀")
        self.btn_previous.setToolTip("The previous spectrum of the set")
        self.btn_next = QToolButton()
        self.btn_next.setText("▶")
        self.btn_next.setToolTip("The next spectrum of the set")
        self.lbl_position = QLabel("")
        tabular_digits(self.lbl_position)
        # The spectrum shown, or what a set is: shortened, never wider.
        self.lbl_member = ElidedLabel("")
        self._actions: list[QWidget] = []
        self._actions_row = QHBoxLayout()
        self._actions_row.setContentsMargins(0, 0, 0, 0)
        self._actions_row.setSpacing(6)

        stepper = QHBoxLayout()
        stepper.setContentsMargins(0, 0, 0, 0)
        stepper.setSpacing(4)
        stepper.addWidget(self.btn_previous)
        stepper.addWidget(self.lbl_position)
        stepper.addWidget(self.btn_next)
        if compact:
            layout = QVBoxLayout(self)
            layout.setContentsMargins(8, 5, 8, 5)
            layout.setSpacing(4)
            top = QHBoxLayout()
            top.setSpacing(6)
            top.addWidget(label)
            top.addWidget(self.cmb_set, stretch=1)
            layout.addLayout(top)
            middle = QHBoxLayout()
            middle.setSpacing(6)
            middle.addLayout(stepper)
            middle.addWidget(self.lbl_member, stretch=1)
            layout.addLayout(middle)
            layout.addLayout(self._actions_row)
        else:
            layout = QHBoxLayout(self)
            layout.setContentsMargins(10, 4, 10, 4)
            layout.setSpacing(8)
            layout.addWidget(label)
            layout.addWidget(self.cmb_set)
            layout.addLayout(stepper)
            layout.addWidget(self.lbl_member, stretch=1)
            layout.addLayout(self._actions_row)
        self._compact = compact

        self.cmb_set.currentIndexChanged.connect(self._set_chosen)
        self.btn_previous.clicked.connect(lambda: self.step(-1))
        self.btn_next.clicked.connect(lambda: self.step(1))
        self.set_sets([])

    # --------------------------------------------------------------- state
    def sets(self) -> list[SpectrumSet]:
        return list(self._sets)

    def current_set(self) -> SpectrumSet | None:
        return self._set

    def current_member(self) -> str | None:
        if self._set is None or not 0 <= self._index < len(self._set):
            return None
        return self._set.members[self._index]

    def position(self) -> int:
        """The index of the spectrum shown in the set (−1 without a set)."""
        return self._index if self._set is not None else -1

    def add_action(self, widget: QWidget, *, stretch: int = 0) -> None:
        """A button that runs the tool on the set (shown with a set)."""
        self._actions.append(widget)
        self._actions_row.addWidget(widget, stretch)
        widget.setVisible(self._set is not None)

    def set_sets(self, sets: list[SpectrumSet]) -> None:
        """The sets to choose from (the Data Browser changed): the set
        chosen stays with its spectra as they are now; the spectrum shown
        stays, else the one at its place is shown; a set that is gone
        leaves no set chosen. While the tool runs on the set they wait for
        the run to end (the spectrum shown stays until then)."""
        if self._busy:
            self._waiting = list(sets)
            return
        key = self._set.key if self._set is not None else None
        shown = self.current_member()
        self._sets = list(sets)
        with signals_blocked(self.cmb_set):
            self.cmb_set.clear()
            self.cmb_set.addItem(NO_SET, None)
            for spectrum_set in self._sets:
                self.cmb_set.addItem(spectrum_set.name, spectrum_set.key)
            chosen = next((s for s in self._sets if s.key == key), None)
            self.cmb_set.setCurrentIndex(self.cmb_set.findData(key) if chosen is not None else 0)
        if chosen is None:
            had = self._set is not None
            self._set = None
            self._index = -1
            self._update()
            if had:
                self.set_changed.emit(None)
            return
        self._set = chosen
        if shown in chosen.members:
            self._index = chosen.index(shown)
            self._update()
            return
        self._index = min(max(self._index, 0), len(chosen) - 1)
        self._update()
        self.member_changed.emit(chosen.members[self._index])

    def choose(self, key: str | None) -> bool:
        """Choose a set by its key (None: no set); False if there is none."""
        index = self.cmb_set.findData(key) if key is not None else 0
        if index < 0:
            return False
        if index == self.cmb_set.currentIndex():
            return True
        self.cmb_set.setCurrentIndex(index)
        return True

    def show_member(self, index: int) -> None:
        """Show the spectrum at ``index`` of the set."""
        if self._set is None or not len(self._set):
            return
        index = min(max(int(index), 0), len(self._set) - 1)
        if index == self._index:
            return
        self._index = index
        self._update()
        self.member_changed.emit(self._set.members[index])

    def show_item(self, item_id: str) -> bool:
        """Show a dataset of the set; False if it is not in it."""
        index = self._set.index(item_id) if self._set is not None else -1
        if index < 0:
            return False
        self.show_member(index)
        return True

    def step(self, delta: int) -> None:
        if self._set is not None:
            self.show_member(self._index + int(delta))

    def set_busy(self, busy: bool) -> None:
        """Nothing to choose while the tool runs on the set."""
        self._busy = bool(busy)
        for widget in (self.cmb_set, self.btn_previous, self.btn_next, *self._actions):
            widget.setEnabled(not busy)
        if not busy:
            waiting, self._waiting = self._waiting, None
            if waiting is not None:
                self.set_sets(waiting)  # the Data Browser changed meanwhile
            else:
                self._update()

    # -------------------------------------------------------------- views
    def _set_chosen(self, index: int) -> None:
        key = self.cmb_set.itemData(index)
        chosen = next((s for s in self._sets if s.key == key), None)
        self._set = chosen
        if chosen is None:
            self._index = -1
            self._update()
            self.set_changed.emit(None)
            return
        shown = self.preferred_member
        start = chosen.index(shown() if callable(shown) else shown)
        self._index = start if start >= 0 else 0
        self._update()
        self.set_changed.emit(chosen)
        self.member_changed.emit(chosen.members[self._index])

    def _update(self) -> None:
        spectrum_set = self._set
        on = spectrum_set is not None
        for widget in (self.btn_previous, self.btn_next, self.lbl_position, *self._actions):
            widget.setVisible(on)
        if not on:
            self.lbl_member.setText(
                self._hint if self._sets else f"No sets yet. {self._hint}."
            )
            self.lbl_member.setToolTip(self._hint)
            set_label_role(self.lbl_member, "hint")
            return
        count = len(spectrum_set)
        self.lbl_position.setText(f"{self._index + 1} of {count}")
        self.btn_previous.setEnabled(self._index > 0)
        self.btn_next.setEnabled(self._index < count - 1)
        name = spectrum_set.names[self._index]
        self.lbl_member.setText(name)
        self.lbl_member.setToolTip(name)
        set_label_role(self.lbl_member, "heading")


class SetResultsWindow(QMainWindow):
    """The results of a set, one row per spectrum: Copy table and Export;
    a double-click shows that spectrum in the tool."""

    member_requested = pyqtSignal(str)
    closed = pyqtSignal(object)

    def __init__(
        self,
        title: str,
        rows: ResultRows,
        *,
        note: str = "",
        file_name: str = "set_results.csv",
        parent=None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle(title)
        self.resize(820, 420)
        self._rows = rows
        self._ids: list[str] = []
        self._file_name = file_name
        self.current: str | None = None  # the spectrum the tool shows

        self.lbl_heading = wrap_without_widening(plain_label(title))
        set_label_role(self.lbl_heading, "heading")
        self.table = QTableWidget(0, 0)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        self.lbl_note = wrap_without_widening(plain_label(note))
        set_label_role(self.lbl_note, "hint")
        self.btn_copy = QPushButton("Copy table")
        self.btn_copy.setToolTip("The table, tab separated")
        self.btn_export = QPushButton("Export…")
        self.btn_export.setToolTip("Save the table as CSV (full precision)")
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(self.btn_copy)
        buttons.addWidget(self.btn_export)
        central = QWidget(self)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.addWidget(self.lbl_heading)
        layout.addWidget(self.table, stretch=1)
        layout.addWidget(self.lbl_note)
        layout.addLayout(buttons)
        self.setCentralWidget(central)

        self.table.cellDoubleClicked.connect(self._double_clicked)
        self.btn_copy.clicked.connect(self.copy_table)
        self.btn_export.clicked.connect(self._export_clicked)
        self.refresh()

    def set_title(self, title: str) -> None:
        self.setWindowTitle(title)
        self.lbl_heading.setText(title)

    def refresh(self) -> None:
        header, rows = self._rows(False)
        self._ids = [item_id for item_id, _cells in rows]
        self.table.clear()
        self.table.setColumnCount(len(header))
        self.table.setHorizontalHeaderLabels(header)
        self.table.setRowCount(len(rows))
        bold = QFont(self.table.font())
        bold.setBold(True)
        for row, (item_id, cells) in enumerate(rows):
            for column, text in enumerate(cells):
                item = QTableWidgetItem(str(text))
                if column:
                    item.setTextAlignment(
                        int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                    )
                if item_id == self.current:
                    item.setFont(bold)
                self.table.setItem(row, column, item)
        self.btn_copy.setEnabled(bool(rows))
        self.btn_export.setEnabled(bool(rows))

    def set_current(self, item_id: str | None) -> None:
        if item_id != self.current:
            self.current = item_id
            self.refresh()

    def table_rows(self, exact: bool = False) -> list[list[str]]:
        header, rows = self._rows(exact)
        return [list(header)] + [list(cells) for _item_id, cells in rows]

    def copy_table(self) -> None:
        QApplication.clipboard().setText(
            "\n".join("\t".join(row) for row in self.table_rows())
        )

    def export_csv(self, path) -> None:
        with Path(path).open("w", newline="", encoding="utf-8") as handle:
            handle.write(f"# {self.windowTitle()}\n")
            csv.writer(handle).writerows(self.table_rows(exact=True))

    def _export_clicked(self) -> None:
        save_csv(
            self, "Export the results", self._file_name.removesuffix(".csv"), self.export_csv
        )

    def _double_clicked(self, row: int, _column: int) -> None:
        if 0 <= row < len(self._ids):
            self.member_requested.emit(self._ids[row])

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self.closed.emit(self)
        super().closeEvent(event)


def run_over_set(
    parent: QWidget,
    title: str,
    members: list[tuple[str, str]],
    work: Callable[[str], None],
) -> bool:
    """``work(item_id)`` for each (id, name) of a set, with its progress
    (Stop ends it after the spectrum it is on); False when stopped."""
    dialog = QProgressDialog(title, "Stop", 0, len(members), parent)
    dialog.setWindowTitle(title)
    dialog.setWindowModality(Qt.WindowModality.WindowModal)
    dialog.setMinimumDuration(400)
    dialog.setAutoReset(False)
    try:
        for index, (item_id, name) in enumerate(members):
            dialog.setLabelText(f"{name}  ({index + 1} of {len(members)})")
            dialog.setValue(index)
            if dialog.wasCanceled():
                return False
            work(item_id)
        dialog.setValue(len(members))
        return True
    finally:
        dialog.close()
        dialog.deleteLater()
