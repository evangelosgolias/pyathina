"""Saved graphs: an image window kept under a name and recreated later, as
Igor's window recreation macros.

A saved graph is a recipe kept in the experiment's metadata, in the list
under :data:`SAVED_GRAPHS_METADATA_KEY` (in the order saved), so the
experiment file keeps it: the dataset (its id, and its name when saved),
the window's size and place, the layer shown, the chunk of 4D data, the
view (zoom and pan), the display state (colour table, levels, Auto or µ±3σ,
Lock, Hist, 1:1, Tight) and the dataset's drawing. Names are unique
ignoring case, as Igor's names are; the default names are Graph, then
Graph0, Graph1, …

This module holds the names, the list and the two questions (the name, and
what to do with a drawing changed since). The windows' side, Plot > Save
graph…, Plot > Saved graphs and the save button of image windows, is
:mod:`pyathina.app_saved_graphs`.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, MutableMapping

from PyQt6.QtGui import QKeySequence
from PyQt6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QVBoxLayout,
)

from pyathina.theme import set_label_role

SAVED_GRAPHS_METADATA_KEY = "pyathina_saved_graphs"
DEFAULT_GRAPH_NAME = "Graph"
# The version of a saved graph's record.
GRAPH_RECORD_VERSION = 1
# A taken name longer than this is shortened in the dialog's message.
_SHOWN_NAME_LENGTH = 24


def clean_name(text) -> str:
    """A name as typed, without tabs, line breaks or other characters that
    do not print (a space each), nor the spaces around it."""
    return "".join(
        character if character.isprintable() else " "
        for character in str(text if text is not None else "")
    ).strip()


def name_key(name) -> str:
    """What makes two names the same: case is ignored, as in Igor."""
    return clean_name(name).casefold()


def next_graph_name(taken: Iterable[str]) -> str:
    """The first of Graph, Graph0, Graph1, … that is not taken."""
    keys = {name_key(name) for name in taken}
    candidates = itertools.chain(
        [DEFAULT_GRAPH_NAME],
        (f"{DEFAULT_GRAPH_NAME}{number}" for number in itertools.count()),
    )
    return next(name for name in candidates if name.casefold() not in keys)


def name_problem(name, taken: Iterable[str]) -> str | None:
    """Why ``name`` cannot be a saved graph's name, or None when it can."""
    cleaned = clean_name(name)
    if not cleaned:
        return "Type a name."
    if cleaned.casefold() in {name_key(other) for other in taken}:
        shown = (
            cleaned
            if len(cleaned) <= _SHOWN_NAME_LENGTH
            else cleaned[: _SHOWN_NAME_LENGTH - 1] + "…"
        )
        return f"“{shown}” is taken: type another name."
    return None


def _usable(record) -> bool:
    """A saved graph that can be listed: a name and a dataset."""
    return (
        isinstance(record, dict)
        and bool(clean_name(record.get("name")))
        and isinstance(record.get("item_id"), str)
        and bool(record.get("item_id"))
    )


def graph_records(metadata) -> list[dict]:
    """The saved graphs of an experiment (its metadata), in the order they
    were saved: each name once, entries that are not saved graphs left
    out. The records are the ones kept: read them, do not change them."""
    values = metadata.get(SAVED_GRAPHS_METADATA_KEY) if hasattr(metadata, "get") else None
    if not isinstance(values, (list, tuple)):
        return []
    seen: set[str] = set()
    records = []
    for record in values:
        if not _usable(record):
            continue
        key = name_key(record["name"])
        if key in seen:
            continue
        seen.add(key)
        records.append(record)
    return records


def find_graph(metadata, name) -> dict | None:
    """The saved graph of this name (case ignored), or None."""
    key = name_key(name)
    return next(
        (record for record in graph_records(metadata) if name_key(record["name"]) == key),
        None,
    )


def add_graph(metadata: MutableMapping, record: dict) -> None:
    """Keep a saved graph after the others; ValueError when its name is
    empty or taken."""
    taken = [other["name"] for other in graph_records(metadata)]
    problem = name_problem(record.get("name"), taken)
    if problem is not None:
        raise ValueError(problem)
    values = metadata.get(SAVED_GRAPHS_METADATA_KEY)
    if not isinstance(values, list):
        values = list(values) if isinstance(values, tuple) else []
        metadata[SAVED_GRAPHS_METADATA_KEY] = values
    values.append(record)


def remove_graph(metadata: MutableMapping, name) -> bool:
    """Forget the saved graph of this name (case ignored); False when there
    is none."""
    values = metadata.get(SAVED_GRAPHS_METADATA_KEY)
    if not isinstance(values, list):
        return False
    key = name_key(name)
    kept = [
        record
        for record in values
        if not (_usable(record) and name_key(record["name"]) == key)
    ]
    if len(kept) == len(values):
        return False
    values[:] = kept
    return True


class SaveGraphDialog(QDialog):
    """Save graph: the name, with the next free default name selected, and
    Save off while the name is empty or taken."""

    def __init__(self, taken: Iterable[str], dataset_name: str, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Save graph")
        self._taken = [str(name) for name in taken]
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        row.addWidget(QLabel("Name:"))
        self.edit_name = QLineEdit(next_graph_name(self._taken))
        self.edit_name.setMinimumWidth(220)
        row.addWidget(self.edit_name, stretch=1)
        layout.addLayout(row)
        self.lbl_what = QLabel(
            "Keeps the colours, zoom and pan, display range, layer, drawing "
            f"and window size of “{dataset_name}”."
        )
        self.lbl_what.setWordWrap(True)
        set_label_role(self.lbl_what, "hint")
        layout.addWidget(self.lbl_what)
        # Room for the message from the start: the dialog keeps its size.
        self.lbl_problem = QLabel(" ")
        self.lbl_problem.setWordWrap(True)
        self.lbl_problem.setMinimumHeight(2 * self.lbl_problem.fontMetrics().lineSpacing())
        set_label_role(self.lbl_problem, "warning")
        layout.addWidget(self.lbl_problem)
        where = QLabel("Plot > Saved graphs recreates it.")
        set_label_role(where, "hint")
        layout.addWidget(where)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Cancel
        )
        self.btn_save = self.buttons.button(QDialogButtonBox.StandardButton.Save)
        self.btn_save.setDefault(True)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.edit_name.textChanged.connect(self._check_name)
        self.edit_name.selectAll()
        self._check_name()

    def name(self) -> str:
        """The name typed (without spaces around it)."""
        return clean_name(self.edit_name.text())

    def _problem(self) -> str | None:
        return name_problem(self.edit_name.text(), self._taken)

    def _check_name(self, *_args) -> None:
        problem = self._problem()
        self.lbl_problem.setText(problem or " ")
        self.btn_save.setEnabled(problem is None)

    def accept(self) -> None:
        if self._problem() is None:  # Return with a taken name: nothing
            super().accept()


def ask_graph_name(parent, taken: Iterable[str], dataset_name: str) -> str | None:
    """Ask for a new saved graph's name; None when cancelled."""
    dialog = SaveGraphDialog(taken, dataset_name, parent)
    try:
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        return dialog.name()
    finally:
        dialog.deleteLater()


def ask_drawing_choice(parent, graph_name: str, dataset_name: str) -> str | None:
    """The drawing of a saved graph's dataset changed since it was saved:
    "put_back" (the saved drawing), "keep" (the drawing it has now) or None
    (do not recreate the graph)."""
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Question)
    box.setWindowTitle(f"Recreate {graph_name}")
    box.setText(f"The drawing on {dataset_name} changed since {graph_name} was saved.")
    undo_key = QKeySequence(QKeySequence.StandardKey.Undo).toString(
        QKeySequence.SequenceFormat.NativeText
    )
    box.setInformativeText(
        f"A drawing belongs to its dataset: every window of {dataset_name} "
        f"shows it. Put back the drawing saved with {graph_name} ({undo_key} "
        "with the drawing tools open undoes it), or keep the drawing it has "
        "now?"
    )
    put_back = box.addButton("Put back saved drawing", QMessageBox.ButtonRole.AcceptRole)
    keep = box.addButton("Keep current drawing", QMessageBox.ButtonRole.ActionRole)
    cancel = box.addButton(QMessageBox.StandardButton.Cancel)
    box.setDefaultButton(put_back)
    box.setEscapeButton(cancel)
    try:
        box.exec()
        clicked = box.clickedButton()
    finally:
        box.deleteLater()
    if clicked is put_back:
        return "put_back"
    if clicked is keep:
        return "keep"
    return None
