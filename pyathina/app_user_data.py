"""root:UserData in the Data Browser: what the user has written, beside the
data: notebooks, pages with figures (:mod:`pyathina.app_figures`) and the notes
on scans (:mod:`pyathina.app_scan_notes`), as the rows of :meth:`UserDataMixin._user_data_rows`.

It is no folder of datasets: its rows are shown there and kept where they
always were (with the experiment), so nothing that goes through
the datasets of an experiment meets them, and no command of the console or of
a macro can remove them. It stands first, as soon as there is a row for it.
MainWindow takes these methods from :class:`UserDataMixin`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from PyQt6.QtWidgets import QDialog, QHBoxLayout, QLineEdit, QMessageBox, QPushButton, QVBoxLayout

from pyathina.experiment import named_pictures
from pyathina.formatting import composed
from pyathina.plain_text import plain_label
from pyathina.ui_features import run_dialog, wrap_without_widening

USER_DATA = "UserData"


@dataclass(frozen=True)
class UserDataRow:
    """A row in UserData."""

    key: str  # "notebook:<id>"
    name: str
    kind: str  # as the column Type says it
    icon: str
    open: Callable[[], None]
    remove: Callable[[], None]
    rename: Callable[[str], None] | None = None
    created: str = ""  # UTC, as datasets keep it
    modified: str = ""
    tooltip: str = ""
    size: int = 0  # bytes, of the pictures of a notebook
    counted: str = ""  # "12 scan notes", where a row holds several; else "1 notebook"


def counted_text(rows: list[UserDataRow]) -> str:
    """"12 scan notes, 2 notebooks and 1 figure"."""
    kinds: dict[str, int] = {}
    parts = [row.counted for row in rows if row.counted]
    for row in rows:
        if not row.counted:
            kinds[row.kind] = kinds.get(row.kind, 0) + 1
    parts += [f"{count} {kind}{'' if count == 1 else 's'}" for kind, count in kinds.items()]
    return " and ".join(part for part in (", ".join(parts[:-1]), parts[-1] if parts else "") if part)


class RemoveUserDataDialog(QDialog):
    """What would be lost, and the folder's name to type."""

    def __init__(self, held: str, beside: str = "", parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Remove {USER_DATA}")
        layout = QVBoxLayout(self)
        heading = self.heading = plain_label(f"{USER_DATA} holds what you wrote: {held}.")
        font = heading.font()
        font.setBold(True)
        heading.setFont(font)
        layout.addWidget(wrap_without_widening(heading))
        layout.addWidget(wrap_without_widening(plain_label(
            f"It cannot be made again from the data, and there is no undo.{' ' + beside if beside else ''}"
        )))
        layout.addWidget(plain_label(f"To remove it, type its name, {USER_DATA}:"))
        self.edit = QLineEdit()
        self.edit.setAccessibleName(f"Type {USER_DATA}")
        layout.addWidget(self.edit)
        buttons = QHBoxLayout()
        buttons.addStretch()
        self.btn_remove, self.btn_cancel = QPushButton("Remove"), QPushButton("Cancel")
        self.btn_remove.setAutoDefault(False)
        self.btn_remove.setEnabled(False)
        self.btn_cancel.setDefault(True)
        buttons.addWidget(self.btn_remove)
        buttons.addWidget(self.btn_cancel)
        layout.addLayout(buttons)
        self.edit.textChanged.connect(lambda text: self.btn_remove.setEnabled(composed(text).strip() == USER_DATA))
        self.btn_remove.clicked.connect(self.accept)
        self.btn_cancel.clicked.connect(self.reject)
        self.setFixedWidth(440)


class UserDataMixin:
    """The rows of UserData, and what a click on them does."""

    def _init_user_data(self) -> None:
        self.workspace.user_data_rows = self._user_data_rows
        self.workspace.user_data_open_requested.connect(self.open_user_data)
        self.workspace.user_data_remove_requested.connect(self.remove_user_data)
        self.workspace.user_data_rename_requested.connect(self.rename_user_data)
        self.figures_changed.connect(self._user_data_changed)

    def _user_data_rows(self) -> list[UserDataRow]:
        """All of them, in the order in which they stand there."""
        return self._scan_note_rows() + [
            UserDataRow(
                f"notebook:{notebook.notebook_id}", notebook.title, "notebook", "page",
                open=lambda key=notebook.notebook_id: self.show_notebook(key),
                remove=lambda key=notebook.notebook_id: self._remove_notebook(key),
                rename=lambda title, key=notebook.notebook_id: self._rename_notebook(key, title),
                created=notebook.created_utc, modified=notebook.modified_utc,
                size=sum(map(len, named_pictures(notebook.pictures, notebook.text).values())),
            )
            for notebook in self.experiment.notebooks()
        ] + [
            UserDataRow(
                f"figure:{figure.figure_id}", figure.title, "figure", "figure",
                open=lambda key=figure.figure_id: self.open_figure(key),
                remove=lambda key=figure.figure_id: self.delete_figure(key, ask=False),
                rename=lambda title, key=figure.figure_id: self.rename_figure(key, title),
                created=figure.created_utc, modified=figure.modified_utc,
            )
            for figure in self.experiment.figures()
        ]

    def _user_data_changed(self) -> None:
        """A row came, went or has another name."""
        if self.workspace.naming_a_row_of(self.experiment):
            self._refresh_browser()  # once that name is typed
        else:
            self.workspace.refresh_user_data()

    def _user_data_row(self, key: str) -> UserDataRow | None:
        return next((row for row in self._user_data_rows() if row.key == key), None)

    def open_user_data(self, key: str) -> None:
        row = self._user_data_row(key)
        if row is not None:
            row.open()

    def rename_user_data(self, key: str, name: str) -> None:
        row = self._user_data_row(key)
        if row is not None and row.rename is not None:
            row.rename(name)
        self._user_data_changed()

    def remove_user_data(self, key: str) -> None:
        """One row, or several (their keys in lines), after a question; without
        a key all of them, when the folder's name was typed. So also when
        several rows are chosen and they are all there is."""
        rows, keys = self._user_data_rows(), key.splitlines()
        if keys and (len(keys) == 1 or len(keys) < len(rows)):
            rows = [row for row in rows if row.key in keys]
            names = ", ".join(row.name for row in rows[:8]) + (" …" if len(rows) > 8 else "")
            what = f"the {rows[0].kind} '{rows[0].name}'" if len(rows) == 1 else f"{counted_text(rows)}: {names}"
            if not rows or QMessageBox.question(
                self, f"Remove from {USER_DATA}", f"Remove {what}? There is no undo."
                + (f" {self._stays_beside_user_data()}" if any(row.kind == "scan notes" for row in rows) else ""),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Cancel,
            ) != QMessageBox.StandardButton.Yes:
                return
        elif not rows or not run_dialog(RemoveUserDataDialog(counted_text(rows), self._stays_beside_user_data(), self)):
            return
        for row in rows:
            row.remove()
        self._mark_experiment_dirty("remove_user_data")
        self._user_data_changed()

    # ............................................................ notebooks
    def _remove_notebook(self, notebook_id: str) -> None:
        window = self.notebook_windows.pop(notebook_id, None)
        self.experiment.remove_notebook(notebook_id)
        if window is not None:
            window.close()
            window.deleteLater()

    def _rename_notebook(self, notebook_id: str, title: str) -> None:
        window = self.notebook_windows.get(notebook_id)
        notebook = self.experiment.get_notebook(notebook_id)
        if notebook is None:
            return
        # (With the text that is typed in its window.)
        text = window.editor_values()[1] if window is not None else notebook.text
        self.save_notebook(notebook_id, title, text)
