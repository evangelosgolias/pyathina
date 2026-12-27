"""Image > Geometry > Equal Lateral Dimensions…: the dialog (the user's pick A of
the mockups, 2026-12-11).

It says what size the datasets become, shows in a table what each loses for
the side chosen (Start, End, Both ends; the table follows at once), offers a
backup of each, and warns that the datasets themselves change. Sizes are in
Igor's rows (x) and columns (y), as in Redimension. Cancel is the default
button, so Return does not crop.
"""

from __future__ import annotations

from collections.abc import Sequence

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QRadioButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from pyathina.lateral_size import BOTH, END, START, WHERE, LateralCrop, lateral_crops
from pyathina.plain_text import plain_label
from pyathina.theme import set_label_role

TITLE = "Set Equal Lateral Dimensions"
SIDES = ((START, "Start"), (END, "End"), (BOTH, "Both ends"))
COLUMNS = ("Dataset", "Now (rows × columns)", "Rows removed", "Columns removed", "After")


def removed_text(pair: tuple[int, int]) -> str:
    """Pixels removed at the start + at the end, or – for none."""
    return "–" if sum(pair) == 0 else f"{pair[0]} + {pair[1]}"


class LateralSizeDialog(QDialog):
    """``datasets``: (name, (pixels along x, pixels along y)) of each;
    ``left_out``: datasets of the selection that are not cropped, with why."""

    def __init__(
        self,
        datasets: Sequence[tuple[str, tuple[int, int]]],
        *,
        where: str = BOTH,
        keep_backup: bool = False,
        left_out: Sequence[str] = (),
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(TITLE)
        self.datasets = list(datasets)
        layout = QVBoxLayout(self)

        self.lbl_intro = QLabel()
        self.lbl_intro.setWordWrap(True)
        layout.addWidget(self.lbl_intro)

        self.table = QTableWidget(len(self.datasets), len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.table.verticalHeader().hide()
        self.table.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.table.setWordWrap(False)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for row, (name, _size) in enumerate(self.datasets):
            item = QTableWidgetItem(name)
            item.setToolTip(name)
            self.table.setItem(row, 0, item)
            for column in range(1, len(COLUMNS)):
                cell = QTableWidgetItem()
                cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(row, column, cell)
        shown_rows = min(len(self.datasets), 8)
        self.table.setFixedHeight(
            header.sizeHint().height() + shown_rows * self.table.verticalHeader().defaultSectionSize() + 4
        )
        self.table.setMinimumWidth(600)
        layout.addWidget(self.table)
        self.lbl_removed = QLabel("Removed: at the start + at the end.")
        set_label_role(self.lbl_removed, "hint")
        layout.addWidget(self.lbl_removed)

        sides = QHBoxLayout()
        sides.addWidget(QLabel("Remove rows and columns from:"))
        self.side_group = QButtonGroup(self)
        self.side_buttons: dict[str, QRadioButton] = {}
        for value, text in SIDES:
            button = QRadioButton(text)
            self.side_group.addButton(button)
            self.side_buttons[value] = button
            sides.addWidget(button)
        sides.addStretch()
        layout.addLayout(sides)
        self.side_buttons[where if where in WHERE else BOTH].setChecked(True)
        self.lbl_sides = QLabel(
            "Start: the first rows and columns, those at the smallest x and y,\n"
            "also of a dataset stored from high to low.\n"
            "Both ends: half at each end, an odd one at the end."
        )
        self.lbl_sides.setWordWrap(True)
        set_label_role(self.lbl_sides, "hint")
        layout.addWidget(self.lbl_sides)

        self.chk_backup = QCheckBox(
            "Keep a backup of each dataset (<name>_undo, for Restore from Backup)"
        )
        self.chk_backup.setChecked(bool(keep_backup))
        layout.addWidget(self.chk_backup)

        self.lbl_left_out = plain_label()
        self.lbl_left_out.setWordWrap(True)
        set_label_role(self.lbl_left_out, "hint")
        if left_out:
            self.lbl_left_out.setText("Left out: " + ", ".join(left_out) + ".")
        else:
            self.lbl_left_out.hide()
        layout.addWidget(self.lbl_left_out)

        self.lbl_warning = QLabel(
            "⚠  The datasets themselves are cropped, in place. "
            "The pixels that stay keep their x and y."
        )
        self.lbl_warning.setWordWrap(True)
        set_label_role(self.lbl_warning, "warning")
        layout.addWidget(self.lbl_warning)

        buttons = QHBoxLayout()
        buttons.addStretch()
        self.btn_cancel = QPushButton("Cancel")
        self.btn_crop = QPushButton()
        self.btn_cancel.setDefault(True)
        self.btn_cancel.setAutoDefault(True)
        self.btn_crop.setAutoDefault(False)
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_crop.clicked.connect(self.accept)
        buttons.addWidget(self.btn_cancel)
        buttons.addWidget(self.btn_crop)
        layout.addLayout(buttons)
        # Connected once everything exists: the table follows the side.
        for button in self.side_buttons.values():
            button.toggled.connect(self.refresh)
        self.refresh()

    # ------------------------------------------------------------ choice
    def where(self) -> str:
        for value, button in self.side_buttons.items():
            if button.isChecked():
                return value
        return BOTH

    def keep_backup(self) -> bool:
        return self.chk_backup.isChecked()

    def crops(self) -> tuple[tuple[int, int], list[LateralCrop]]:
        return lateral_crops([size for _name, size in self.datasets], self.where())

    # ------------------------------------------------------------- shown
    def refresh(self, *_args) -> None:
        (nx, ny), crops = self.crops()
        count = len(self.datasets)
        self.lbl_intro.setText(
            f"<b>{count} datasets become {nx} rows (x) × {ny} columns (y)</b>, "
            "the fewest rows and the fewest columns among them. Layers and "
            "chunks are kept."
        )
        for row, ((_name, (sx, sy)), crop) in enumerate(zip(self.datasets, crops)):
            texts = (f"{sx} × {sy}", removed_text(crop.x), removed_text(crop.y), f"{nx} × {ny}")
            for column, text in enumerate(texts, start=1):
                self.table.item(row, column).setText(text)
        changing = sum(1 for crop in crops if crop.removed != (0, 0))
        self.btn_crop.setText(f"Crop {changing} Dataset{'' if changing == 1 else 's'}")
        self.btn_crop.setEnabled(changing > 0)
