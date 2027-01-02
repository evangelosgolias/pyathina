"""File > Export: images and stacks, graphics and profiles as text; where the
file goes, and that it is none of the files the data came from. MainWindow
takes these methods from :class:`ExportMixin`.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PyQt6.QtWidgets import QMessageBox

from pyathina.experiment import ExperimentItem
from pyathina.export_dialogs import (
    DatasetImageExportDialog,
    export_folder,
    file_name,
    in_folder,
)
from pyathina.export_profiles import ExportProfilesDialog, made_different
from pyathina.figure_window import FigureWindow
from pyathina.graph_text import typed_plain
from pyathina.image_export import export_image_item, joined_layers_text
from pyathina.profile_graph import ProfileGraphMixin
from pyathina.profileoverview import SavedProfilesOverviewWindow
from pyathina.profileviewer import SavedProfileWindow
from pyathina.source_files import source_data_paths
from pyathina.stack_display import StackDisplayWindow
from pyathina.text_export import Curve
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

    def _graph_to_export(self):
        """The graph in front, when it has curves of datasets."""
        front = self._front_window()
        return front if isinstance(front, (ProfileGraphMixin, SavedProfilesOverviewWindow)) else None

    def _can_export_profiles(self) -> bool:
        return bool(self.workspace.selected_profile_item_ids() or self._curves_of_graph(self._graph_to_export())[0])

    def _curves_of_graph(self, window) -> tuple[list[Curve], str]:
        """The datasets whose curves a graph shows, by their names and in
        the order of its legend, and what is to be said of a curve that is none."""
        look = getattr(window, "graph_look", None)
        if look is None:
            return [], ""
        if isinstance(window, SavedProfilesOverviewWindow):
            drawn = {id(curve): item_id for item_id, curve in window.curve_items[window.current_graph()].items()}
            names = {}
        else:
            drawn = {id(entry["curve"]): entry["item_id"] for entry in window._dropped_profiles}
            names = {id(entry["curve"]): entry["name"] for entry in window._dropped_profiles}
            if isinstance(window, SavedProfileWindow):
                drawn[id(window.curve)] = window.item_id
        curves, missing = [], False
        for curve, key, _usual in look.rows_in_order():
            item = self.experiment.get(drawn.get(id(curve), ""))
            if item is None or item.profile is None:
                missing = True
                continue
            name = names.get(id(curve), item.name)
            if np.iscomplexobj(item.profile):
                name = item.name  # (not "Fe_real", the part drawn: both are written)
            if key in look.names:
                name = typed_plain(look.names[key])
            curves.append(self._curve_to_export(item, name))
        return curves, "Curves that are not saved as datasets are left out." if missing else ""

    @staticmethod
    def _curve_to_export(item: ExperimentItem, name: str) -> Curve:
        return Curve(" ".join(name.split()) or item.name, item.profile, dataset=item.name, kind=item.kind)

    def _update_export_actions(self) -> None:
        self.action_export_image.setEnabled(
            self._image_export_item() is not None
        )
        shortcut = self._effective_command_shortcuts().get("export_graphics", "")
        self.action_export_graphics.setText(
            f"Graphics…\t{shortcut}" if shortcut else "Graphics…"
        )
        self.action_export_graphics.setEnabled(self._can_export_graphics())
        self.action_export_profiles.setEnabled(self._can_export_profiles())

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

    def export_profiles(self, item_ids: Sequence[str] = (), window=None) -> bool:
        """File > Export > Export Profiles…: the datasets ``item_ids``, or the
        curves of ``window``, a graph; without these, the datasets selected in
        the Data Browser, or else the curves of the graph in front."""
        left_out = ""
        if window is None:
            ids = list(item_ids)
            # (In a closed Data Browser the first curve of the graph in front is selected.)
            if not ids and not (self._browser_closed and self._graph_to_export() is not None):
                ids = self.workspace.selected_profile_item_ids()
            curves = [self._curve_to_export(item, item.name) for item in map(self.experiment.get, ids) if item is not None]
        if window is not None or not curves:
            curves, left_out = self._curves_of_graph(window or self._graph_to_export())
        if not curves:
            QMessageBox.information(
                self if window is None else window,
                "No saved profile",
                "Select 1D datasets in the Data Browser first, or open the graph of a saved profile. "
                "A profile that is drawn on an image is one of them after Save.",
            )
            return False
        for curve, name in zip(curves, made_different(curve.name for curve in curves)):
            curve.name = name
        dialog = ExportProfilesDialog(
            curves,
            folder=export_folder(self.project_path.parent if self.project_path is not None else None),
            source_files=self._source_data_paths(),
            left_out=left_out,
            parent=self if window is None else window,
        )
        offered = dialog.folder
        if not run_dialog(dialog):
            return False
        first, *others = dialog.written
        self.settings.setValue("export/last_directory", str(first.parent))
        chosen = dialog.chosen()
        what = chosen[0].name if len(chosen) == 1 else f"{len(chosen)} datasets"
        where = f"{len(others) + 1} files" if others else first.name
        self.statusBar().showMessage(f"Exported {what} to {where}{in_folder(first, offered)}")
        return True

    def _source_data_paths(self) -> set[Path]:
        return source_data_paths(self.experiment) | self.script_session.files_loaded
