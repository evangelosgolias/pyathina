"""4D data (stacks in chunks): the chunk its windows show, whether operations
take all chunks, and the 4D data processing panel: extract, split, remove,
swap, average, t–z map and Combine into 4D. MainWindow takes these methods
from :class:`ChunksMixin`.
"""

from __future__ import annotations

import numpy as np
from PyQt6.QtWidgets import QApplication, QInputDialog, QMessageBox

from pyathina import chunks as chunk_ops, complex_data
from pyathina.analysis import pixels_of_layers, source_metadata, uneven_sum_note
from pyathina.cursors import wait_cursor
from pyathina.drawing import saved_records
from pyathina.experiment import ExperimentItem
from pyathina.image_frame import image_frame_record
from pyathina.image_operations import circular_mean_record, one_turn_note, unlike_values
from pyathina.models import runs_one_way
from pyathina.operation_dialogs import CombineChunksDialog
from pyathina.source_files import remember_raw_files
from pyathina.ui_features import run_dialog


class ChunksMixin:
    """4D datasets: the chunk shown and the 4D data processing."""

    # --------------------------------------------------- the chunk shown
    def set_item_chunk(self, item_id: str, index: int) -> None:
        """Show chunk ``index`` of a 4D dataset in all its windows.

        The 3D tools then work on that chunk (``item.stack``); the layer
        shown stays the same. Profiles of the dataset follow.
        """
        item = self.experiment.get(str(item_id))
        if item is None or not item.is_4d:
            return
        full = item.full_stack
        index = min(max(int(index), 0), full.n_chunks - 1)
        if index == item.current_chunk:
            return
        item.chunk_index = index
        self._show_stack_in_windows(item)
        self.workspace.show_chunk_in_preview(item)
        self._refresh_slice_viewers({item.item_id})
        self._refresh_overlays({item.item_id})
        self._refresh_stitching({item.item_id})
        # Arrows on another map's window that take this one as their angles.
        self._refresh_arrow_maps({item.item_id})
        self._sum_rules_follow_sources()
        self._reference_fit_roi_changed(item.item_id)  # the ROI's spectrum is another one
        if item.item_id == self.active_window_id:
            self._sync_processing_target()
        # Its own profiles follow, whichever image is in front (the others
        # follow the frame changes sent there).
        for window, plot in (
            (self.z_profile_window, self.plot_z_profile),
            (self.line_slice_window, self.plot_line_slice),
        ):
            if (
                window is not None
                and window.isVisible()
                and self._profile_window_source_id(window) == item.item_id
            ):
                display = self._display_for_profile_window(window)
                if display is not None:
                    plot(show_errors=False, bring_to_front=False, source_display=display)
        self._refresh_profile_comparisons({item.item_id})
        self._refresh_profile_overviews({item.item_id})

    # -------------------------------------- the 4D data processing panel
    def _active_4d_context(self, title: str):
        """The active 4D dataset and its window, or None (with a message)."""
        context = self._active_context(complex_ok=True)
        if context is None:
            return None
        item, display = context
        if not item.is_4d:
            QMessageBox.information(
                self,
                title,
                f"{item.name} has no chunks: this needs 4D data.",
            )
            return None
        return item, display

    def _ask_chunks(self, item: ExperimentItem, title: str, prompt: str) -> list[int] | None:
        full = item.full_stack
        value, accepted = QInputDialog.getText(
            self,
            title,
            f"{prompt} (0-based chunks or ranges such as 0,3,5-8; "
            f"0–{full.n_chunks - 1}):",
            text=str(item.current_chunk),
        )
        if not accepted:
            return None
        try:
            return chunk_ops.parse_chunk_selection(value, full.n_chunks)
        except ValueError as exc:
            QMessageBox.warning(self, title, str(exc))
            return None

    def extract_active_chunks(self) -> None:
        """4D data processing ▸ Extract chunk: chunks of a 4D dataset as a
        new dataset."""
        context = self._active_4d_context("Extract chunk")
        if context is None:
            return
        item, _display = context
        indices = self._ask_chunks(item, "Extract chunk", "Chunks to copy")
        if indices is None:
            return
        result = chunk_ops.extract_chunks(item.full_stack, indices)
        self._record_image_operation(
            result,
            item,
            "extract_chunks",
            function_name="extract_chunks",
            chunks=list(indices),
        )
        name = (
            f"{item.name}_chunk{indices[0]}"
            if len(indices) == 1
            else f"{item.name}_chunks"
        )
        saved = self._save_derived_image(result, name=name, kind="extracted chunks")
        self.statusBar().showMessage(
            f"Extracted {len(indices)} chunk(s) of {item.name} as {saved.name}."
        )

    def split_active_chunks_to_folder(self) -> None:
        """4D data processing ▸ Split to folder: every chunk as a 3D stack in
        a folder."""
        context = self._active_4d_context("Split to folder")
        if context is None:
            return
        item, _display = context
        # Copied before there is a folder: without the memory for all of
        # them the experiment stays as it was.
        chunks = chunk_ops.split_chunks(item.full_stack)
        folder = self.experiment.create_folder(
            self._unique_child_folder_name(item.parent_id, f"{item.name}_chunks"),
            parent_id=item.parent_id,
        )
        saved_items = []
        for index, chunk in enumerate(chunks):
            self._record_image_operation(
                chunk,
                item,
                "split_chunks",
                function_name="split_chunks",
                chunks=[index],
                split_folder=folder.name,
            )
            saved_items.append(
                self.experiment.add_stack(
                    chunk,
                    name=chunk.name,
                    kind="extracted chunk",
                    derived=True,
                    parent_id=folder.folder_id,
                )
            )
        self._refresh_browser(select_id=saved_items[0].item_id if saved_items else folder.folder_id)
        self._mark_experiment_dirty("split_chunks")
        self.statusBar().showMessage(
            f"Split {item.name} into {len(saved_items)} stacks in {folder.name}."
        )

    def remove_active_chunks(self) -> None:
        """4D data processing ▸ Remove chunks (in place, with a backup)."""
        context = self._active_4d_context("Remove chunks")
        if context is None:
            return
        item, display = context
        if self._refuse_while_aligning(item, "removing chunks of this data"):
            return
        indices = self._ask_chunks(item, "Remove chunks", "Chunks to remove")
        if indices is None:
            return
        try:
            result = chunk_ops.remove_chunks(item.full_stack, indices)
        except ValueError as exc:
            QMessageBox.warning(self, "Remove chunks", str(exc))
            return
        if not self._ensure_processing_backup(item, display):
            return
        self._record_image_operation(
            result,
            item,
            "remove_chunks",
            function_name="remove_chunks",
            removed_chunks=list(indices),
            chunks="all",
        )
        self._keep_view_for_restore(item)
        if item.current_chunk in indices:
            item.chunk_index = 0
        else:
            item.chunk_index = item.current_chunk - sum(1 for i in indices if i < item.current_chunk)
        self._replace_active_processed_stack(item, display, result, whole=True)
        self.statusBar().showMessage(
            f"Removed {len(indices)} chunk(s) from {item.name}; backup retained."
        )

    def swap_active_layers_and_chunks(self) -> None:
        """4D data processing ▸ Swap z ↔ t (in place, with a backup)."""
        context = self._active_4d_context("Swap z ↔ t")
        if context is None:
            return
        item, display = context
        if self._refuse_while_aligning(item, "swapping z and t of this data"):
            return
        result = chunk_ops.swap_z_and_t(item.full_stack)
        if not self._ensure_processing_backup(item, display):
            return
        self._record_image_operation(
            result,
            item,
            "swap_z_and_t",
            function_name="swap_z_and_t",
            chunks="all",
        )
        self._keep_view_for_restore(item)
        # The same image stays on screen: chunk c, layer l → chunk l, layer c.
        chunk, layer = item.current_chunk, display.current_index
        item.chunk_index = layer
        for window in self._stack_displays_for_item(item.item_id):
            window.current_index = chunk
        drawings = [saved_records(item.full_stack.data_array.attrs)] + [
            window.own_drawing or [] for window in self._stack_displays_for_item(item.item_id)
        ]
        marks = sum(record.get("layer") is not None for records in drawings for record in records)
        # (-1: no layer now holds the images of an old one, whose marks go.)
        self._replace_active_processed_stack(
            item, display, result, whole=True, layers=[-1] * result.n_images
        )
        gone = f", without the mark{'s' * (marks > 1)} on one layer" if marks else ""
        self.statusBar().showMessage(
            f"Swapped layers and chunks of {item.name}{gone}; backup retained."
        )

    def reduce_active_chunks(self, how: str) -> None:
        """4D data processing ▸ Average / Sum chunks: a new 3D stack."""
        title = "Average chunks" if how == "mean" else "Sum chunks"
        context = self._active_4d_context(title)
        if context is None:
            return
        item, _display = context
        QApplication.setOverrideCursor(wait_cursor())
        try:
            result = chunk_ops.reduce_chunks(item.full_stack, how)
        finally:
            QApplication.restoreOverrideCursor()
        self._record_image_operation(
            result,
            item,
            f"{how}_of_chunks",
            function_name="reduce_chunks",
            statistic=how,
            chunks="all",
            **(circular_mean_record(item.full_stack) if how == "mean" else {}),
        )
        suffix = "tavg" if how == "mean" else "tsum"
        saved = self._save_derived_image(
            result, name=f"{item.name}_{suffix}", kind=title.lower()
        )
        angles = self._angles_note(item.full_stack) if how == "mean" else ""
        self.statusBar().showMessage(f"{title} of {item.name} as {saved.name}{angles}.")

    def _selection_region(
        self, item: ExperimentItem, display, title: str, *, quiet: bool = False, window=None
    ):
        """(mask, geometry, its metadata, physical bounds) of the image
        window's selection, or None (with a message unless ``quiet``).
        ``window``: an open profile that follows the image; its own area
        does where the image shows none, also one without pixels."""
        geometry, mask = self._profile_area(display, window, item)
        if geometry is None:
            if not quiet:
                QMessageBox.information(
                    self,
                    title,
                    "Draw a region (or a point) in the image window first.",
                )
            return None
        if not (np.any(mask) or window is not None):
            if not quiet:
                QMessageBox.information(self, title, "The selection contains no pixels.")
            return None
        return mask, geometry, *self._selection_metadata(item, geometry, mask)

    def make_active_tz_map(self) -> None:
        """4D data processing ▸ t–z map: the region's mean (or sum) for every
        layer and chunk, as an image (x: z, y: t)."""
        context = self._active_4d_context("t–z map")
        if context is None:
            return
        item, display = context
        region = self._selection_region(item, display, "t–z map")
        if region is None:
            return
        mask, _geometry, geometry_metadata, _roi = region
        mode = str(self.processing.cmb_zprofile_stat.currentData() or "mean")
        QApplication.setOverrideCursor(wait_cursor())
        # Complex data: of the part the window shows (the name says which).
        part = self._shown_part(item, display)
        try:
            result = chunk_ops.tz_map(item.full_stack, mask, statistic=mode, part=part)
            pixels = (pixels for chunk in item.full_stack.data for pixels in pixels_of_layers(chunk, mask))
            note = uneven_sum_note(pixels, "layer and chunk") if mode == "sum" else ""
        finally:
            QApplication.restoreOverrideCursor()
        self._record_image_operation(
            result,
            item,
            "tz_map",
            function_name="tz_map",
            statistic=mode,
            region=geometry_metadata,
            chunks="all",
            **({"missing_pixels": note} if note else {}),
            **self._part_details(item, display),
        )
        saved = self._save_derived_image(
            result, name=f"{self._part_name(item, display)}_tz", kind="t-z map"
        )
        self.display_experiment_item(saved.item_id)
        # An axis that turns back cannot be the image's (see tz_map).
        numbered = "".join(
            f"; {axis_label} turns back, so {side} counts the {what}"
            for axis_label, coords, side, what in (
                (item.full_stack.axis_label("t"), item.full_stack.t_coords, "y", "chunks"),
                (item.full_stack.axis_label("z"), item.full_stack.z_coords, "x", "layers"),
            )
            if not runs_one_way(coords)
        )
        missing = f"; {note}" if note else ""
        self.statusBar().showMessage(f"t–z map of {item.name} as {saved.name}{numbered}{missing}.")

    def combine_stacks_to_4d(self, item_ids) -> None:
        """Data Browser ▸ Combine into 4D… / 4D data processing ▸ Combine
        stacks → 4D."""
        items = [self.experiment.get(str(item_id)) for item_id in item_ids]
        items = [item for item in items if item is not None and item.is_image]
        if len(items) < 2:
            QMessageBox.information(
                self,
                "Combine into 4D",
                "Select two or more image stacks of one size in the Data Browser.",
            )
            return
        if any(item.is_4d or item.kind == "backup" for item in items):
            QMessageBox.information(
                self,
                "Combine into 4D",
                "Select 3D stacks only (no 4D datasets or backups).",
            )
            return
        dialog = CombineChunksDialog(
            [item.name for item in items], self, shown=self.experiment.list_names(items)
        )
        if not run_dialog(dialog):
            return
        settings = dialog.settings()
        count = len(items)
        try:
            result = chunk_ops.combine_stacks(
                [item.stack for item in items],
                name=settings["name"],
                t_values=[settings["start"] + settings["step"] * i for i in range(count)],
                t_units=settings["units"],
                t_label=settings["label"],
                source_names=[item.name for item in items],
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Combine into 4D", str(exc))
            return
        remember_raw_files(result, items)
        self._record_image_operation(
            result,
            items[0],
            "combine_stacks",
            function_name="combine_stacks",
            # Each with how its images lie, as the chunks' history is the
            # first stack's.
            sources=[
                {
                    **source_metadata(item, data_browser_path=self.experiment.item_path(item.item_id)),
                    **image_frame_record(item.stack),
                }
                for item in items
            ],
            chunks="all",
        )
        result.name = settings["name"]
        saved = self.experiment.add_stack(
            result,
            name=settings["name"],
            kind="4D",
            derived=True,
            parent_id=items[0].parent_id,
        )
        self._refresh_browser(select_id=saved.item_id)
        self._mark_experiment_dirty("combine_stacks")
        self.display_experiment_item(saved.item_id)
        differing = result.data_array.attrs[chunk_ops.CHUNKS_METADATA_KEY][-1]["axes_from_first"]
        axes = f", with the {', '.join(differing)} values of {items[0].name}" if differing else ""
        unlike = unlike_values([item.stack for item in items])
        no_unit = f", without a unit: {unlike}" if unlike else ""
        self.statusBar().showMessage(
            f"Combined {count} stacks into the 4D dataset {saved.name}{axes}{no_unit}"
            f"{one_turn_note([item.stack for item in items])}."
            f"{complex_data.real_among_complex([item.stack for item in items])}"
        )

    # -------------------------------------- All chunks, or the one shown
    def set_item_all_chunks(self, item_id: str, enabled: bool) -> None:
        """Switch whether processing of a 4D dataset applies to every chunk."""
        item = self.experiment.get(str(item_id))
        if item is None:
            return
        item.all_chunks = bool(enabled) and item.is_4d
        for window in self._stack_displays_for_item(item.item_id):
            setter = getattr(window, "set_all_chunks", None)
            if setter is not None:
                setter(item.all_chunks)
        self._schedule_modified_marker()  # it is kept in the file
