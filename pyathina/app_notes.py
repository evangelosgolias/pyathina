"""The windows for text: the metadata and note of a dataset, the note of a
folder, and notebooks; what is typed in them is stored by Save and autosave.
MainWindow takes these methods from :class:`NotesMixin`.
"""

from __future__ import annotations

from datetime import datetime, timezone

from PyQt6 import sip
from PyQt6.QtWidgets import QInputDialog, QMessageBox

from pyathina.app_layout import CURRENT_WORKSPACE_LAYOUT_METADATA_KEY
from pyathina.dataset_windows import FolderNoteDialog, MetadataDialog, stored_note
from pyathina.experiment import USER_NOTE_METADATA_KEY, ExperimentItem
from pyathina.notebook_window import NotebookWindow
from pyathina.ui_features import add_menu_entry
from pyathina.window_placement import place_beside


class NotesMixin:
    """Metadata windows, notes of datasets and folders, notebooks."""

    def show_item_metadata(self, item_id: str) -> None:
        item = self.experiment.get(item_id)
        if item is None:
            return
        dialog = self.metadata_windows.get(item.item_id)
        if dialog is None:
            dialog = MetadataDialog(item, self)
            dialog.closed.connect(self._on_metadata_closed)
            dialog.note_saved.connect(self.save_dataset_note)
            dialog.note_edit.textChanged.connect(self._window_view_changed)
            self.metadata_windows[item.item_id] = dialog
        else:
            dialog.update_item(item)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _on_metadata_closed(self, item_id: str) -> None:
        self.metadata_windows.pop(str(item_id), None)

    def _sync_metadata_windows(self) -> None:
        """Open metadata windows show their datasets as they are now: they
        kept the axes, the operations and the note of when they were opened,
        also when Show metadata was asked for again."""
        for item_id, dialog in list(self.metadata_windows.items()):
            item = self.experiment.get(item_id)
            if item is not None and not sip.isdeleted(dialog):
                dialog.update_item(item)

    def _say_dataset_gone(self, title: str) -> None:
        """A window that stayed open is to save for a dataset removed since."""
        self.notify(
            f"{title}: the dataset is no longer in the experiment; nothing was saved.",
            8000,
        )

    def save_dataset_note(self, item_id: str, text: str) -> None:
        item = self.experiment.get(item_id)
        if item is None:
            self._say_dataset_gone("Dataset note")
            return
        dialog = self.metadata_windows.get(item.item_id)
        if not self._may_replace_note(item, dialog):
            return
        existing = item.metadata.get(USER_NOTE_METADATA_KEY, {})
        now = datetime.now(timezone.utc).isoformat()
        created = (
            existing.get("created_utc", now)
            if isinstance(existing, dict)
            else now
        )
        item.metadata[USER_NOTE_METADATA_KEY] = {
            "text": str(text),
            "created_utc": created,
            "modified_utc": now,
        }
        if dialog is not None:
            dialog.update_item(item)
        self._refresh_browser_preview()
        self._schedule_modified_marker()
        self.statusBar().showMessage(f"Saved note for {item.name}")

    def show_folder_note(self, folder_id: str) -> None:
        """Open the note window of a Data Browser folder."""
        folder = self.experiment.get_folder(folder_id)
        if folder is None:
            return
        dialog = self.folder_note_windows.get(folder.folder_id)
        if dialog is None:
            dialog = FolderNoteDialog(
                folder,
                self.experiment.folder_path(folder.folder_id),
                self,
            )
            dialog.closed.connect(self._on_folder_note_closed)
            dialog.note_saved.connect(self.save_folder_note)
            dialog.note_edit.textChanged.connect(self._window_view_changed)
            self.folder_note_windows[folder.folder_id] = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _on_folder_note_closed(self, folder_id: str) -> None:
        self.folder_note_windows.pop(str(folder_id), None)

    def _may_replace_note(self, owner, dialog) -> bool:
        """Asks when the note of ``owner`` (a dataset or a folder) was
        changed elsewhere (the console) while it was edited in ``dialog``."""
        if dialog is None or stored_note(owner) == dialog.loaded_note:
            return True
        answer = QMessageBox.question(
            self,
            "Folder note changed" if dialog in self.folder_note_windows.values() else "Dataset note changed",
            f"The note of {owner.name} was changed elsewhere after you "
            "started editing it. Replace it with your text?",
            QMessageBox.StandardButton.Yes
            | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        return answer == QMessageBox.StandardButton.Yes

    def save_folder_note(self, folder_id: str, text: str) -> None:
        folder = self.experiment.get_folder(folder_id)
        if folder is None:
            return
        dialog = self.folder_note_windows.get(folder.folder_id)
        if not self._may_replace_note(folder, dialog):
            return
        self.experiment.set_folder_note(folder.folder_id, text)
        if dialog is not None:
            dialog.loaded_note = folder.note
        self._mark_experiment_dirty("folder_note")
        self.workspace.update_folder_node(folder)
        self.statusBar().showMessage(f"Saved note for folder {folder.name}")

    def _sync_folder_note_windows(self) -> None:
        """Keep open folder notes on their folders: follow renames and
        moves; close the window of a removed folder."""
        for folder_id, dialog in list(self.folder_note_windows.items()):
            folder = self.experiment.get_folder(folder_id)
            if folder is None:
                self.folder_note_windows.pop(folder_id, None)
                try:
                    getattr(dialog, "close_without_asking", dialog.close)()
                except RuntimeError:
                    pass
                continue
            dialog.update_folder(
                folder, self.experiment.folder_path(folder.folder_id)
            )

    def create_notebook(self) -> None:
        title, accepted = QInputDialog.getText(
            self,
            "New notebook",
            "Notebook title:",
            text="Untitled Notebook",
        )
        if not accepted:
            return
        notebook = self.experiment.add_notebook(title)
        self._mark_experiment_dirty("add_notebook")
        self._user_data_changed()
        self.show_notebook(notebook.notebook_id)

    def show_notebook(self, notebook_id: str) -> None:
        notebook = self.experiment.get_notebook(notebook_id)
        if notebook is None:
            return
        window = self.notebook_windows.get(notebook.notebook_id)
        if window is None:
            read = self._notebook_layout_state().get(notebook.notebook_id, {}).get("mode") == "read"
            window = NotebookWindow(notebook, self, read=read)
            window.save_requested.connect(self.save_notebook)
            window.title_edit.textChanged.connect(self._window_view_changed)
            window.text_edit.textChanged.connect(self._window_view_changed)
            window.chk_markdown.toggled.connect(self._window_view_changed)
            self.notebook_windows[notebook.notebook_id] = window
        place_beside(window, self)
        window.show()
        window.raise_()
        window.activateWindow()

    def save_notebook(
        self,
        notebook_id: str,
        title: str,
        text: str,
    ) -> None:
        window = self.notebook_windows.get(notebook_id)
        notebook = self.experiment.update_notebook(
            notebook_id, title=title, text=text, markdown=None if window is None else window.markdown
        )
        if window is not None:
            window.update_notebook(notebook)
        self._mark_experiment_dirty("save_notebook")
        self._user_data_changed()
        self.statusBar().showMessage(f"Saved notebook {notebook.title}")

    def _notebook_layout_state(self) -> dict:
        """Whether each notebook with a text is seen under Write or Read: as
        its window has it, or as it was left."""
        layout = self.experiment.metadata.get(CURRENT_WORKSPACE_LAYOUT_METADATA_KEY)
        left = layout.get("notebooks") if isinstance(layout, dict) else None
        modes = {}
        for notebook in self.experiment.notebooks():
            window = self.notebook_windows.get(notebook.notebook_id)
            if window is not None:
                modes[notebook.notebook_id] = {"mode": "read" if window.reading else "write"}
            elif isinstance(left, dict) and isinstance(left.get(notebook.notebook_id), dict):
                modes[notebook.notebook_id] = left[notebook.notebook_id]
        return modes

    def _commit_open_notebooks(self) -> None:
        changed = False
        for notebook_id, window in list(self.notebook_windows.items()):
            title, text = window.editor_values()
            notebook = self.experiment.get_notebook(notebook_id)
            if notebook is None:
                continue
            # As it is kept: without spaces at its ends, with a number when
            # another notebook has it. (The title as typed was another one at
            # every autosave, and the experiment saved counted as changed.)
            kept = self.experiment._unique_notebook_title(title, exclude_id=notebook_id)
            if notebook.title != kept or notebook.text != text or notebook.markdown != window.markdown:
                self.experiment.update_notebook(notebook_id, title=title, text=text, markdown=window.markdown)
                self._mark_experiment_dirty("commit_open_notebook")
                changed = True
            if notebook.title != title and not window.title_edit.hasFocus():
                window.update_notebook(notebook)  # not while it is typed
        if changed:
            self._user_data_changed()

    def _typed_notes(self) -> list[tuple]:
        """Dataset and folder notes typed in their windows and not saved
        yet: the dataset or folder, its window and the text."""
        typed = []
        for windows, find in (
            (self.metadata_windows, self.experiment.get),
            (self.folder_note_windows, self.experiment.get_folder),
        ):
            for owner_id, window in windows.items():
                owner = None if sip.isdeleted(window) else find(owner_id)
                text = window.typed_note() if owner is not None else None
                if text is not None:
                    typed.append((owner, window, text))
        return typed

    def _commit_open_notes(self, *, ask: bool = True) -> None:
        """Store the notes typed in open windows, as Save note does. One
        changed elsewhere meanwhile asks before it is replaced, or is left
        alone (``ask`` False: autosave)."""
        for owner, window, text in self._typed_notes():
            if ask or stored_note(owner) == window.loaded_note:
                window.note_saved.emit(
                    owner.item_id if isinstance(owner, ExperimentItem) else owner.folder_id, text
                )

    def _rebuild_notebooks_menu(self) -> None:
        self.notebooks_menu.clear()
        self.action_new_notebook = self.notebooks_menu.addAction(
            "New notebook..."
        )
        self.action_new_notebook.triggered.connect(self.create_notebook)
        notebooks = self.experiment.notebooks()
        if not notebooks:
            return
        self.notebooks_menu.addSeparator()
        for notebook in notebooks:
            action = add_menu_entry(self.notebooks_menu, notebook.title)
            action.triggered.connect(
                lambda _checked=False, notebook_id=notebook.notebook_id: (
                    self.show_notebook(notebook_id)
                )
            )
