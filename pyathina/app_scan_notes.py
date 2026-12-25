"""The notes on the scans of a data folder, as the experiment keeps them: a
copy that follows ScanNotes.csv in that folder, which is the original. It is a
row of UserData in the Data Browser (:mod:`pyathina.app_user_data`), and can be
read when the data are not at hand.

The copy begins when a note is typed in the scan list, or a scan of the folder
is imported, while this experiment is open: to look through a folder leaves
nothing in it. MainWindow takes these methods from :class:`ScanNotesMixin`.
"""

from __future__ import annotations

import os

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
)

from pyathina.app_user_data import UserDataRow
from pyathina.file_checks import name_of
from pyathina.plain_text import plain_label
from pyathina.scans import NOTES_NAME, YES, key_of
from pyathina.theme import tokens
from pyathina.ui_features import wrap_without_widening
from pyathina.window_placement import place_beside

SCAN_NOTES_METADATA_KEY = "pyathina_scan_notes"
_PARTS = ("path", "session", "scan_id", "started", "files", "text", "marked")  # (marked: "yes", or nothing)


def kept_scan_notes(experiment) -> dict[str, list[dict[str, str]]]:
    """The notes that an experiment keeps, by their data folders."""
    entries = experiment.metadata.get(SCAN_NOTES_METADATA_KEY)
    return {
        str(entry["folder"]): [{part: str(note.get(part) or "") for part in _PARTS} for note in entry["notes"] if isinstance(note, dict)]
        for entry in (entries if isinstance(entries, (list, tuple)) else ())
        if isinstance(entry, dict) and entry.get("folder") and isinstance(entry.get("notes"), (list, tuple))
    }


def keep_scan_notes(experiment, folder: str, notes: list[dict[str, str]]) -> None:
    """These, in place of those kept of the folder; none: it is forgotten."""
    kept = {**kept_scan_notes(experiment), folder: notes}
    entries = [{"folder": one, "notes": own} for one, own in kept.items() if own]
    if entries:
        experiment.metadata[SCAN_NOTES_METADATA_KEY] = entries
    else:
        experiment.metadata.pop(SCAN_NOTES_METADATA_KEY, None)


def add_scan_notes(experiment, folder: str, notes: list[dict[str, str]]) -> None:
    """Those of another experiment; on a scan with a note here that stays, and
    so does each mark."""
    own = kept_scan_notes(experiment).get(folder, [])

    def which(note: dict[str, str]):
        # (Without a session a ScanID can be any text: 0012 and 12 are two.)
        is_text = bool(note["scan_id"]) and not note["session"]
        return key_of(note["path"], note["session"], note["scan_id"], is_text)

    found = {which(note): note for note in own}
    for note in notes:
        here = found.get(which(note), note)
        found[which(note)] = {**here, **{part: here[part] or note[part] for part in ("text", "marked")}}
    now = sorted(found.values(), key=lambda note: (note["started"], note["path"]))
    if now != own:
        keep_scan_notes(experiment, folder, now)


class ScanNotesDialog(QDialog):
    """The copy, to read."""

    def __init__(self, folder: str, notes: list[dict[str, str]], parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Scan notes: {name_of(folder)}")
        layout = QVBoxLayout(self)
        layout.addWidget(wrap_without_widening(plain_label(
            f"The experiment's copy of {NOTES_NAME} in {folder}. Change a note in the scan list."
        )))
        self.table = QTreeWidget()
        self.table.setRootIsDecorated(False)
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(True)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setHeaderLabels(["ScanID", "Started", "Path", "Notes", "Marked"])
        self.table.header().setStretchLastSection(False)
        self.table.header().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        for note in notes:
            row = QTreeWidgetItem([note[part] for part in ("scan_id", "started", "path", "text", "marked")])
            row.setText(1, note["started"][:16])
            for column in range(5):
                row.setTextAlignment(column, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
                if note["marked"]:
                    row.setBackground(column, QColor(tokens().row_marked))
            row.setToolTip(3, note["text"])
            self.table.addTopLevelItem(row)
        for column in (0, 1, 2, 4):
            self.table.resizeColumnToContents(column)
        layout.addWidget(self.table, 1)
        buttons = QHBoxLayout()
        self.btn_list = QPushButton("Open Scan List")
        self.btn_list.setAutoDefault(False)
        self.btn_close = QPushButton("Close")
        self.btn_close.setDefault(True)
        buttons.addWidget(self.btn_list)
        buttons.addStretch()
        buttons.addWidget(self.btn_close)
        layout.addLayout(buttons)
        self.btn_list.clicked.connect(self.accept)
        self.btn_close.clicked.connect(self.reject)
        self.resize(720, 380)


class ScanNotesMixin:
    """The experiment's copy of the scan notes."""

    def _init_scan_notes(self) -> None:
        # Folders whose copy the user has removed: it comes again with the next
        # note, not with the next look.
        self._scan_notes_let_go: set[str] = set()
        self._scan_notes_dialogs: dict[str, ScanNotesDialog] = {}

    def _follow_scan_notes(self, folder: str, notes, typed: bool = False, emptied: bool = False) -> None:
        """What the notes on a data folder are now. ``typed``: one was typed,
        or a scan imported; only then a copy begins."""
        folder = os.path.normpath(folder)
        kept = kept_scan_notes(self.experiment).get(folder)
        if typed:
            self._scan_notes_let_go.discard(folder)
        elif kept is None or folder in self._scan_notes_let_go:
            return
        now = [
            {part: str(getattr(note, part) or "") for part in _PARTS[:-1]} | {"marked": YES if note.marked else ""}
            for note in sorted(notes, key=lambda note: (note.started, note.path)) if note.text or note.marked
        ]
        # (Without any the file is gone, or was emptied: the copy stays.)
        if now == kept or not now and not (emptied and kept):
            return
        keep_scan_notes(self.experiment, folder, now)
        self._mark_experiment_dirty("scan_notes")
        self._user_data_changed()

    def _scan_note_rows(self) -> list[UserDataRow]:
        rows = []
        for folder, notes in kept_scan_notes(self.experiment).items():
            texts, marks = sum(bool(note["text"]) for note in notes), sum(bool(note["marked"]) for note in notes)
            count = f"{texts} scan note{'' if texts == 1 else 's'}" + (f", {marks} marked" if marks else "")
            rows.append(UserDataRow(
                f"scans:{folder}", name_of(folder), "scan notes", "page",
                open=lambda key=folder: self.show_scan_notes(key),
                remove=lambda key=folder: self._forget_scan_notes(key),
                tooltip=f"{count} on the data in {folder}\nDouble-click shows them", counted=count,
            ))
        return rows

    def show_scan_notes(self, folder: str) -> None:
        notes = kept_scan_notes(self.experiment).get(folder)
        if notes is None:
            return
        before = self._scan_notes_dialogs.pop(folder, None)
        if before is not None:
            before.close()
            before.deleteLater()
        dialog = self._scan_notes_dialogs[folder] = ScanNotesDialog(folder, notes, self)

        def list_wanted() -> None:
            self.show_scan_list()
            self.scan_window.set_folder(folder)

        dialog.accepted.connect(list_wanted)
        # (Before it is shown: its window was first made centred on a narrow
        # Data Browser, beyond the screen.)
        place_beside(dialog, self)
        dialog.show()
        dialog.raise_()

    def _forget_scan_notes(self, folder: str) -> None:
        self._scan_notes_let_go.add(folder)
        dialog = self._scan_notes_dialogs.pop(folder, None)
        if dialog is not None:
            dialog.close()
            dialog.deleteLater()
        keep_scan_notes(self.experiment, folder, [])

    def _stays_beside_user_data(self) -> str:
        return f"{NOTES_NAME} in the data folder stays." if kept_scan_notes(self.experiment) else ""
