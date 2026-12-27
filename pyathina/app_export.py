"""File > Export: images and stacks, graphics and profiles as text; where the
file goes, and that it is none of the files the data came from. MainWindow
takes these methods from :class:`ExportMixin`.
"""

from __future__ import annotations

import logging
from pathlib import Path

from PyQt6.QtWidgets import QFileDialog, QMessageBox

from pyathina.experiment import ExperimentItem
from pyathina.export_dialogs import (
    DatasetImageExportDialog,
    beside_sources,
    export_folder,
    file_name,
    in_folder,
    may_export_to,
)
from pyathina.figure_window import FigureWindow
from pyathina.image_export import export_image_item, joined_layers_text
from pyathina.profileviewer import SavedProfileWindow
from pyathina.source_files import source_data_paths
from pyathina.stack_display import StackDisplayWindow
from pyathina.text_export import export_profile_item_txt
from pyathina.ui_features import run_dialog

# The main window's log, not one of this file's own.
logger = logging.getLogger("pyathina.app")


class ExportMixin:
    """File > Export, and which files nothing may write over."""

    def _selected_experiment_item(self) -> ExperimentItem | None:
        item_id = self.workspace.selected_item_id()
        return self.experiment.get(item_id or "")

    def _image_export_item(self) -> ExperimentItem | None:
        selected = self._selected_experiment_item()
        if selected is not None and selected.is_image:
            return selected
        active = self.experiment.get(self.active_window_id or "")
        return active if active is not None and active.is_image else None

    def _profile_export_item(self) -> ExperimentItem | None:
        selected = self._selected_experiment_item()
        if selected is not None and selected.profile is not None:
            return selected
        front = self._front_window()
        if self._browser_closed and isinstance(front, SavedProfileWindow):
            # Nobody can select it: the image is what counts as selected then.
            return self.experiment.get(front.item_id)
        return None

    def _update_export_actions(self) -> None:
        self.action_export_image.setEnabled(
            self._image_export_item() is not None
        )
        shortcut = self._effective_command_shortcuts().get("export_graphics", "")
        self.action_export_graphics.setText(
            f"Graphics…\t{shortcut}" if shortcut else "Graphics…"
        )
        self.action_export_graphics.setEnabled(self._can_export_graphics())
        self.action_export_profile_txt.setEnabled(
            self._profile_export_item() is not None
        )

    def _export_initial_path(
        self,
        item: ExperimentItem,
        suffix: str,
    ) -> Path:
        directory = export_folder(
            self.project_path.parent if self.project_path is not None else None
        )
        safe_name = file_name(item.name)
        normalized_suffix = (
            suffix if suffix.startswith(".") else f".{suffix}"
        )
        if not safe_name.lower().endswith(normalized_suffix.lower()):
            safe_name += normalized_suffix
        return directory / safe_name

    def _choose_export_path(
        self,
        item: ExperimentItem,
        title: str,
        *,
        suffix: str,
        file_filter: str,
        alternate_suffixes: tuple[str, ...] = (),
    ) -> Path | None:
        source_files = self._source_data_paths()
        path, _ = QFileDialog.getSaveFileName(
            self,
            title,
            str(beside_sources(self._export_initial_path(item, suffix), source_files)),
            file_filter,
        )
        if not path:
            return None
        asked = destination = Path(path).expanduser()
        normalized_suffix = (
            suffix if suffix.startswith(".") else f".{suffix}"
        )
        accepted_suffixes = {
            normalized_suffix.lower(),
            *(
                value.lower()
                if value.startswith(".")
                else f".{value.lower()}"
                for value in alternate_suffixes
            ),
        }
        if destination.suffix.lower() not in accepted_suffixes:
            destination = destination.with_name(destination.name + normalized_suffix)
        if not may_export_to(self, destination, source_files, asked=asked):
            return None
        return destination

    def export_image_dialog(self) -> bool:
        item = self._image_export_item()
        if item is None:
            QMessageBox.information(
                self,
                "No image selected",
                "Select an image dataset or activate an image window first.",
            )
            return False
        assert item.stack is not None
        _item, display = self._target_for_id(item.item_id)
        current_index = display.current_index if display is not None else 0
        # Complex values: TIFF and pictures hold real values, so the part the
        # window shows is exported (the magnitude without a window).
        part = self._shown_part(item, display)
        offered = self._export_initial_path(item, ".tiff")
        dialog = DatasetImageExportDialog(
            offered,
            stack_size=item.stack.n_images,
            current_index=current_index,
            chunks=item.full_stack.n_chunks,
            chunk=item.current_chunk,
            complex_part=part.text() if part is not None else "",
            source_files=self._source_data_paths(),
            parent=self,
        )
        if not run_dialog(dialog):
            return False
        try:
            destination, format_name, scope, dpi = (
                dialog.export_settings()
            )
            export_image_item(
                item,
                destination,
                format_name=format_name,
                scope=scope,
                frame_index=current_index,
                dpi=dpi,
                part=part,
            )
            joined = joined_layers_text(destination, item.stack.n_images if scope == "stack" else 1)
        except Exception as exc:
            logger.exception("Image export failed")
            QMessageBox.critical(self, "Image export error", str(exc))
            return False
        self.settings.setValue(
            "export/last_directory",
            str(destination.parent),
        )
        part_text = f" ({part.text()})" if part is not None else ""
        if item.full_stack.n_chunks > 1 and not (scope == "stack" and format_name == "TIFF"):
            part_text += f", chunk {item.current_chunk} alone,"
        self.statusBar().showMessage(
            f"Exported {item.name}{part_text} to {destination.name}"
            + in_folder(destination, offered.parent)
            + (f"; {joined}" if joined else "")
        )
        return True

    def export_image_tiff_dialog(self) -> bool:
        return self.export_image_dialog()

    def _can_export_graphics(self) -> bool:
        """An image window is active, or the Slice viewer or a figure is in
        front."""
        front = self._front_window()
        return (
            self._graph_target() is not None or isinstance(front, FigureWindow)
            or callable(getattr(front, "rendered", None))
        )

    def export_graphics(self, window: StackDisplayWindow | None = None) -> bool:
        """Export graphics (⇧⌘E, File > Export > Graphics…, right-click an
        image): the active image window, or ``window``, as a figure at the
        size and resolution chosen, as Igor's Save Graphics."""
        if window is None:
            front = self._front_window()
            if isinstance(front, FigureWindow):
                return front.export_graphics()
            if callable(getattr(front, "rendered", None)) and hasattr(front, "export_graphics"):
                return front.export_graphics()  # the Slice viewer in front
            window = self._graph_target()
        if window is None:
            QMessageBox.information(
                self,
                "No active image",
                "Activate a displayed image window first.",
            )
            return False
        return window.export_graphics()

    def export_profile_txt_dialog(self) -> bool:
        item = self._profile_export_item()
        if item is None:
            QMessageBox.information(
                self,
                "No profile selected",
                "Select a saved profile in the Data Browser first.",
            )
            return False
        destination = self._choose_export_path(
            item,
            "Export profile as text",
            suffix=".txt",
            file_filter="Text files (*.txt);;All files (*)",
        )
        if destination is None:
            return False
        try:
            export_profile_item_txt(item, destination)
        except Exception as exc:
            logger.exception("Profile export failed")
            QMessageBox.critical(self, "Profile export error", str(exc))
            return False
        self.settings.setValue(
            "export/last_directory",
            str(destination.parent),
        )
        self.statusBar().showMessage(
            f"Exported {item.name} to {destination.name}"
        )
        return True

    def _source_data_paths(self) -> set[Path]:
        return source_data_paths(self.experiment) | self.script_session.files_loaded
