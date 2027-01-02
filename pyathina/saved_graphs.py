"""Saved graphs: an image window or a graph of curves kept under a name and
recreated later, as Igor's window recreation macros.

A saved graph is a recipe kept in the experiment's metadata, in the list
under :data:`SAVED_GRAPHS_METADATA_KEY` (in the order saved), so the
experiment file keeps it: the dataset (its id, and its name when saved),
the window's size and place, the layer shown, the chunk of 4D data, the
view (zoom and pan), the display state (colour table, levels, Auto or µ±3σ,
Lock, Hist, 1:1, Tight), the dataset's drawing and the x and y axes both are
in, so that the graph follows a later calibration. A graph of curves has a
list "curves" instead: each with its dataset and its style, the window's own
first, and beside it the look of the graph. Names are unique
ignoring case, as Igor's names are: saving under a name in use replaces
that graph, after asking (Igor's Replace). The default names are Graph,
then Graph0, Graph1, …

This module holds the names, the list and the questions (the name, whether
to replace a graph, and what to do with a drawing changed since). The
windows' side, Graph > Save Graph…, Graph > Saved Graphs and the save button
of the windows, is :mod:`pyathina.app_saved_graphs`.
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

from pyathina.plain_text import plain_label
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


def name_problem(name, taken: Iterable[str] = ()) -> str | None:
    """Why ``name`` cannot be a saved graph's name, or None when it can (a
    name in use can: saving replaces that graph)."""
    if not clean_name(name):
        return "Type a name."
    return None


def existing_name(name, taken: Iterable[str]) -> str | None:
    """The name in ``taken`` that ``name`` is (case ignored), or None."""
    key = name_key(name)
    if not key:
        return None
    return next((str(other) for other in taken if name_key(other) == key), None)


def _shown(name: str) -> str:
    """A name in a message, shortened when long."""
    return (
        name
        if len(name) <= _SHOWN_NAME_LENGTH
        else name[: _SHOWN_NAME_LENGTH - 1] + "…"
    )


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


def add_graph(metadata: MutableMapping, record: dict, *, replace: bool = False) -> None:
    """Keep a saved graph after the others. A graph of the same name (case
    ignored) is replaced in its place with ``replace``; without it, or
    when the name is empty, ValueError."""
    problem = name_problem(record.get("name"))
    if problem is not None:
        raise ValueError(problem)
    values = metadata.get(SAVED_GRAPHS_METADATA_KEY)
    if not isinstance(values, list):
        values = list(values) if isinstance(values, tuple) else []
        metadata[SAVED_GRAPHS_METADATA_KEY] = values
    old = find_graph(metadata, record.get("name"))
    if old is None:
        values.append(record)
        return
    if not replace:
        raise ValueError(f"A saved graph is named “{_shown(old['name'])}”.")
    # The graph listed under that name (the first, as graph_records reads
    # them): the new one takes its place.
    position = next(index for index, value in enumerate(values) if value is old)
    values[position] = record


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
    """Save graph: the name, with the next free default name selected. Save
    is off while the name is empty; a name in use says that Save replaces
    that graph, and Save asks before it does."""

    def __init__(self, taken: Iterable[str], dataset_name: str, parent=None, *, curves: bool = False) -> None:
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
        self.lbl_what = plain_label(
            "Keeps the curves, styles, legend, axes, zoom, drawing and window "
            f"size of the graph of “{dataset_name}”."
            if curves else
            "Keeps the colors, zoom and pan, display range, layer, drawing "
            f"and window size of “{dataset_name}”."
        )
        self.lbl_what.setWordWrap(True)
        set_label_role(self.lbl_what, "hint")
        layout.addWidget(self.lbl_what)
        # Room for the message from the start: the dialog keeps its size.
        self.lbl_problem = plain_label(" ")
        self.lbl_problem.setWordWrap(True)
        self.lbl_problem.setMinimumHeight(2 * self.lbl_problem.fontMetrics().lineSpacing())
        set_label_role(self.lbl_problem, "warning")
        layout.addWidget(self.lbl_problem)
        where = QLabel("Graph > Saved Graphs recreates it.")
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

    def _check_name(self, *_args) -> None:
        problem = name_problem(self.edit_name.text())
        existing = existing_name(self.edit_name.text(), self._taken)
        if problem is None and existing is not None:
            problem = f"“{_shown(existing)}” exists: Save replaces it."
        self.lbl_problem.setText(problem or " ")
        self.btn_save.setEnabled(name_problem(self.edit_name.text()) is None)

    def accept(self) -> None:
        if name_problem(self.edit_name.text()) is not None:
            return  # Return without a name: nothing
        existing = existing_name(self.edit_name.text(), self._taken)
        if existing is not None and not ask_replace_graph(self, existing):
            return  # stays open, for another name
        super().accept()


def ask_replace_graph(parent, name: str) -> bool:
    """Replace the saved graph ``name``? (Saving under a name in use.)"""
    answer = QMessageBox.question(
        parent,
        "Replace saved graph",
        f"A saved graph is named {name}. Replace it with this window?",
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
        QMessageBox.StandardButton.Cancel,
    )
    return answer == QMessageBox.StandardButton.Yes


def ask_graph_name(parent, taken: Iterable[str], dataset_name: str, *, curves: bool = False) -> str | None:
    """Ask for a saved graph's name; None when cancelled. A name in use
    comes back only when the user agreed to replace that graph."""
    dialog = SaveGraphDialog(taken, dataset_name, parent, curves=curves)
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
