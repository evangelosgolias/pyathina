"""Windows of one dataset or folder: Show metadata, and a folder's note.
(A notebook's is in :mod:`pyathina.notebook_window`.)
"""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal, Qt
from PyQt6.QtWidgets import (
    QMessageBox,
    QDialog,
    QDialogButtonBox,
    QGroupBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
)

from pyathina.browser_items import _metadata_dict
from pyathina.experiment import (
    ExperimentFolder,
    ExperimentItem,
    USER_NOTE_METADATA_KEY,
)
from pyathina.metadata_view import MetadataView
from pyathina.plain_text import plain_label
from pyathina.theme import set_label_role


def stored_note(owner: ExperimentItem | ExperimentFolder) -> str:
    """The note kept with a dataset or a folder ("" for none), its lines
    ended as the editor gives them (a script may write Igor's returns)."""
    if isinstance(owner, ExperimentFolder):
        return owner.note
    note = owner.metadata.get(USER_NOTE_METADATA_KEY, {})
    text = str(note.get("text", "")) if isinstance(note, dict) else str(note or "")
    return text.replace("\r\n", "\n").replace("\r", "\n")


class _AsksBeforeLosingTheNote:
    """Escape, Close or the window's close button with a typed note that was
    not saved asked nothing, and the text was gone."""

    def typed_note(self) -> str | None:
        """The text typed and not saved yet, or None (blank text where no
        note was is none)."""
        text = self.note_edit.toPlainText()
        if text == self.loaded_note or not (text.strip() or self.loaded_note.strip()):
            return None
        return text

    def close_without_asking(self) -> None:
        """Closed by the program (the experiment or the folder went)."""
        self.loaded_note = self.note_edit.toPlainText()
        self.close()

    def reject(self) -> None:
        if self.note_edit.toPlainText() != self.loaded_note:
            answer = QMessageBox.question(
                self,
                "Unsaved note",
                "Save the note before closing?",
                QMessageBox.StandardButton.Save
                | QMessageBox.StandardButton.Discard
                | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Save,
            )
            if answer == QMessageBox.StandardButton.Cancel:
                return
            if answer == QMessageBox.StandardButton.Save:
                self.btn_save_note.click()
                if self.note_edit.toPlainText() != self.loaded_note:
                    return  # not saved (refused, or the dataset is gone)
        super().reject()


class MetadataDialog(_AsksBeforeLosingTheNote, QDialog):
    closed = pyqtSignal(str)
    note_saved = pyqtSignal(str, str)

    def __init__(self, item: ExperimentItem, parent=None) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.item_id = str(item.item_id)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle(f"Metadata - {item.name}")
        self.resize(760, 560)
        layout = QVBoxLayout(self)
        self.metadata_view = MetadataView()
        self.metadata_view.set_metadata(_metadata_dict(item))
        note_text = stored_note(item)
        note_group = QGroupBox("Dataset note")
        note_layout = QVBoxLayout(note_group)
        self.note_edit = QPlainTextEdit()
        self.note_edit.setPlaceholderText(
            "Add observations, interpretation, or analysis context..."
        )
        self.note_edit.setPlainText(note_text)
        self.loaded_note = note_text
        self.btn_save_note = QPushButton("Save note")
        self.btn_save_note.clicked.connect(
            lambda: self.note_saved.emit(
                self.item_id,
                self.note_edit.toPlainText(),
            )
        )
        note_layout.addWidget(self.note_edit)
        note_layout.addWidget(
            self.btn_save_note,
            alignment=Qt.AlignmentFlag.AlignRight,
        )
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        # Return in the search field is the search's: it saved the note.
        for button in (self.btn_save_note, *buttons.buttons()):
            button.setAutoDefault(False)
        self.finished.connect(
            lambda _result: self.closed.emit(self.item_id)
        )
        layout.addWidget(self.metadata_view, stretch=2)
        layout.addWidget(note_group, stretch=1)
        layout.addWidget(buttons)

    def update_item(self, item: ExperimentItem) -> None:
        """Follow a rename, a processing step, a new scale. A note changed
        elsewhere (the console) replaces the text when it has not been edited
        here, as in :meth:`FolderNoteDialog.update_folder`."""
        self.setWindowTitle(f"Metadata - {item.name}")
        metadata = _metadata_dict(item)
        if str(metadata) != str(self.metadata_view._metadata):
            self.metadata_view.set_metadata(metadata)  # else it stays as it was opened up
        text = stored_note(item)
        if text != self.loaded_note and self.note_edit.toPlainText() == self.loaded_note:
            self.note_edit.setPlainText(text)
        if self.note_edit.toPlainText() == text:
            self.loaded_note = text  # also: saved here


class FolderNoteDialog(_AsksBeforeLosingTheNote, QDialog):
    """A Data Browser folder's note, written like a dataset note."""

    closed = pyqtSignal(str)
    note_saved = pyqtSignal(str, str)

    def __init__(
        self,
        folder: ExperimentFolder,
        folder_path: str,
        parent=None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.folder_id = str(folder.folder_id)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.resize(520, 380)
        layout = QVBoxLayout(self)
        self.path_label = plain_label()
        set_label_role(self.path_label, "hint")
        self.path_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        note_group = QGroupBox("Folder note")
        note_layout = QVBoxLayout(note_group)
        self.note_edit = QPlainTextEdit()
        self.note_edit.setPlaceholderText(
            "Sample, conditions, observations: what this folder holds..."
        )
        self.note_edit.setPlainText(folder.note)
        # The note as last loaded or saved here: an edit is one that
        # differs from it, and a note changed elsewhere differs from it.
        self.loaded_note = folder.note
        self.btn_save_note = QPushButton("Save note")
        self.btn_save_note.clicked.connect(
            lambda: self.note_saved.emit(
                self.folder_id,
                self.note_edit.toPlainText(),
            )
        )
        note_layout.addWidget(self.note_edit)
        note_layout.addWidget(
            self.btn_save_note,
            alignment=Qt.AlignmentFlag.AlignRight,
        )
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        self.finished.connect(
            lambda _result: self.closed.emit(self.folder_id)
        )
        layout.addWidget(self.path_label)
        layout.addWidget(note_group, stretch=1)
        layout.addWidget(buttons)
        self.update_folder(folder, folder_path)

    def update_folder(self, folder: ExperimentFolder, folder_path: str) -> None:
        """Follow a rename or move. A note changed elsewhere (the console)
        replaces the text when it has not been edited here; edited text
        stays, and Save note asks before replacing the newer note."""
        self.setWindowTitle(f"Folder note - {folder.name}")
        self.path_label.setText(folder_path)
        if (
            folder.note != self.loaded_note
            and self.note_edit.toPlainText() == self.loaded_note
        ):
            self.note_edit.setPlainText(folder.note)
            self.loaded_note = folder.note
