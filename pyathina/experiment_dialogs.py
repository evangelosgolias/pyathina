"""Dialogs about the whole experiment: the progress of a slow save, and
File > Clean Up Experiment….
"""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
)

from pyathina.plain_text import plain_label
from pyathina.theme import set_button_role, set_label_role
from pyathina.ui_features import show_tick_boxes


class SaveProgressDialog(QDialog):
    """Shown while a slow save is being written; it cannot be closed."""

    def __init__(self, name: str, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Saving")
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.setMinimumWidth(340)
        self._finished = False
        layout = QVBoxLayout(self)
        self.label = plain_label(f"Saving {name}…")
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        layout.addWidget(self.label)
        layout.addWidget(self.progress)

    def set_progress(self, done: int, total: int) -> None:
        if total > 0:
            self.progress.setValue(min(1000, int(1000 * done / total)))

    def finish(self) -> None:
        self._finished = True
        self.close()
        self.deleteLater()

    def reject(self) -> None:  # Escape does not cancel a save
        if self._finished:
            super().reject()

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if not self._finished:
            event.ignore()
            return
        super().closeEvent(event)


class CleanupExperimentDialog(QDialog):
    """File > Clean Up Experiment…: the large datasets, ticked for deletion."""

    # Memory: the data plus its separate original copy (what deleting frees).
    COLUMNS = ("Dataset", "Folder", "Memory (MB)", "Shape", "Displayed")

    def __init__(
        self,
        candidates: list[dict],
        threshold_mb: float,
        parent=None,
        *,
        total_mb: float | None = None,
    ) -> None:
        """``total_mb``: the memory of all of them, less than their sum when
        some share values (a backup and its dataset)."""
        super().__init__(parent)
        self.setWindowTitle("Cleanup experiment")
        self.resize(720, 460)
        layout = QVBoxLayout(self)
        total = sum(entry["size_mb"] for entry in candidates) if total_mb is None else total_mb
        summary = QLabel(
            f"{len(candidates)} dataset(s) larger than {threshold_mb:g} MB "
            f"({total:.1f} MB in all). Untick the ones to keep."
        )
        summary.setWordWrap(True)
        self.tree = QTreeWidget()
        show_tick_boxes(self.tree)
        self.tree.setColumnCount(len(self.COLUMNS))
        self.tree.setHeaderLabels(list(self.COLUMNS))
        self.tree.setRootIsDecorated(False)
        self.tree.setAlternatingRowColors(True)
        for entry in candidates:
            row = QTreeWidgetItem(
                [
                    entry["name"],
                    # (Not up to the last slash: "scan.h5:/entry/data" is a name.)
                    entry["path"].removesuffix(entry["name"]).removesuffix("/"),
                    f"{entry['size_mb']:.1f}",
                    entry["shape"],
                    "yes" if entry["displayed"] else "",
                ]
            )
            row.setData(0, Qt.ItemDataRole.UserRole, entry["item_id"])
            row.setFlags(row.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            row.setCheckState(0, Qt.CheckState.Checked)
            row.setTextAlignment(2, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.tree.addTopLevelItem(row)
        for column in range(len(self.COLUMNS)):
            self.tree.resizeColumnToContents(column)
        tick_row = QHBoxLayout()
        self.btn_tick_all = QPushButton("Tick all")
        self.btn_untick_all = QPushButton("Untick all")
        for button in (self.btn_tick_all, self.btn_untick_all):
            set_button_role(button, "neutral", padding="3px 12px")
            # Return pressed the first of them: it ticked again what was
            # unticked to be kept.
            button.setAutoDefault(False)
            tick_row.addWidget(button)
        tick_row.addStretch(1)
        self.chk_force = QCheckBox("Force delete displayed datasets")
        self.chk_force.setToolTip(
            "Close the windows that show these datasets and delete them too."
        )
        hint = QLabel(
            "Datasets shown in a window are skipped and kept, unless "
            "“Force delete displayed datasets” is ticked: then their windows "
            "are closed and they are deleted."
        )
        hint.setWordWrap(True)
        set_label_role(hint, "hint")
        buttons = QHBoxLayout()
        self.btn_proceed = QPushButton("Proceed")
        set_button_role(self.btn_proceed, "danger", padding="3px 14px")
        self.btn_cancel = QPushButton("Cancel")
        set_button_role(self.btn_cancel, "neutral", padding="3px 14px")
        buttons.addStretch(1)
        buttons.addWidget(self.btn_cancel)
        buttons.addWidget(self.btn_proceed)
        layout.addWidget(summary)
        layout.addWidget(self.tree, stretch=1)
        layout.addLayout(tick_row)
        layout.addWidget(self.chk_force)
        layout.addWidget(hint)
        layout.addLayout(buttons)
        self.btn_proceed.setDefault(True)  # it asks before it deletes
        self.btn_tick_all.clicked.connect(lambda: self._set_all(Qt.CheckState.Checked))
        self.btn_untick_all.clicked.connect(lambda: self._set_all(Qt.CheckState.Unchecked))
        self.btn_proceed.clicked.connect(self.accept)
        self.btn_cancel.clicked.connect(self.reject)
        self.tree.itemChanged.connect(lambda *_args: self._update_proceed())
        self._update_proceed()

    def _rows(self) -> list:
        return [self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())]

    def _set_all(self, state) -> None:
        for row in self._rows():
            row.setCheckState(0, state)

    def _update_proceed(self) -> None:
        self.btn_proceed.setEnabled(bool(self.checked_ids()))

    def checked_ids(self) -> list[str]:
        return [
            str(row.data(0, Qt.ItemDataRole.UserRole))
            for row in self._rows()
            if row.checkState(0) == Qt.CheckState.Checked
        ]

    def force_delete_displayed(self) -> bool:
        return self.chk_force.isChecked()
