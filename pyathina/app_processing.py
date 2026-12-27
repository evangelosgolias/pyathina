"""What every image operation goes through: running it on the chunk shown or on
all chunks of 4D data (in a worker thread, with Cancel), putting the result in
the dataset or in a new one, showing it in every window, and recording it in
the dataset's history; and saving the images and profiles that analyses give
as new datasets. An operation given to ``_per_chunk`` runs in that thread: it
must not read windows, dialogs or datasets, which can change meanwhile
(tests/test_background_run.py checks it). MainWindow takes these methods from
:class:`ProcessingMixin`.
"""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy

import numpy as np
import xarray as xr
from PyQt6.QtWidgets import QApplication

from pyathina.analysis import source_metadata
from pyathina.background_run import WorkProgressDialog, run_with_progress
from pyathina.chunks import ChunkRunCancelled
from pyathina.cursors import wait_cursor
from pyathina.drawing import DRAWING_METADATA_KEY, LEGACY_COLOR_WHEEL_KEY, LEGACY_SCALE_BAR_KEY
from pyathina.experiment import VALUES_ONLY_OPERATIONS, ExperimentItem, operation_names
from pyathina.direction_maps import wheels_follow
from pyathina.image_frame import image_frame_record
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY, append_operation_name, fitted_directions
from pyathina.models import ImageStack
from pyathina.stack_display import StackDisplayWindow
from pyathina.ui_features import defer_call


class ProcessingMixin:
    """How an operation runs on a dataset, and how its result is kept and recorded."""

    # ------------------------------ running an operation, chunk by chunk
    def _per_chunk(
        self,
        item: ExperimentItem,
        operation: Callable[[ImageStack], ImageStack],
        *,
        in_place: bool = False,
        all_chunks: bool | None = None,
        source_goes: bool = False,
        by_layer: str = "",
    ) -> ImageStack:
        """Run a 3D image operation on a dataset.

        3D data go to ``operation`` as they are. For 4D data it gets the
        current chunk, or every chunk (a 4D result) when the dataset's "All
        chunks" switch is on or ``all_chunks`` says so. A result of another
        size cannot replace one chunk in place (all chunks share one size),
        so such an in-place operation runs on every chunk. Cancelling the
        progress dialog raises :class:`ChunkRunCancelled` (a ValueError).
        On every chunk, ``operation`` runs in a worker thread
        (:meth:`_map_chunks_with_progress`): it must not touch Qt, so read
        what it needs from windows and dialogs before (the shown layer, a
        selection), as tests/test_background_run.py checks. A dataset
        changed during such a run (a drift correction that ends) keeps the
        change: a result to replace it (``in_place``), or made before it is
        deleted (``source_goes``), raises a ValueError.

        ``by_layer``: the title of a progress dialog for an operation that
        takes long on a single stack, too. Then all of it runs in a worker
        thread, and ``operation(stack, progress)`` calls ``progress(done,
        total)`` before each layer, where Cancel is heard.
        """
        full = item.full_stack

        def unchanged(result: ImageStack) -> ImageStack:
            if (in_place or source_goes) and item.full_stack is not full:
                raise ValueError(
                    f"{item.name} was changed while it was worked on; "
                    "the result was not applied. Run the command again."
                )
            return result

        def alone(stack: ImageStack) -> ImageStack:
            if not by_layer:
                return operation(stack)
            return unchanged(self._layers_with_progress(
                stack, operation, by_layer, f"{item.name} is unchanged." if in_place else "No dataset was made.",
            ))

        if full is None or not full.is_4d:
            return alone(item.stack)
        every = item.all_chunks if all_chunks is None else bool(all_chunks)
        first = None
        if not every:
            result = alone(item.stack)
            if not in_place:
                return result
            if result.data.shape == item.stack.data.shape:
                # A mask of this chunk has no unit and another name, but the
                # others keep their values, and all chunks share these.
                was = item.stack.data_array.attrs
                for key in ("units", "long_name", "quantity"):
                    if was.get(key):
                        result.data_array.attrs[key] = was[key]
                if not was.get("long_name"):  # (a fit's map has a quantity only)
                    result.data_array.attrs.pop("long_name", None)
                return result
            first = result
        result = self._map_chunks_with_progress(
            full, operation, primary=item.current_chunk, first=first, by_layer=bool(by_layer)
        )
        if (in_place or source_goes) and item.full_stack is not full:
            raise ValueError(
                f"{item.name} was changed while its chunks were processed; "
                "the result was not applied. Run the command again."
            )
        return result

    def _layers_with_progress(
        self,
        stack: ImageStack,
        operation: Callable[[ImageStack, Callable[[int, int], None]], ImageStack],
        title: str,
        cancelled_text: str,
    ) -> ImageStack:
        """``operation(stack, progress)`` in a worker thread, behind a
        progress dialog that can cancel, as :meth:`_map_chunks_with_progress`
        for chunks."""
        # (How many steps the work has it says itself.)
        dialog = WorkProgressDialog(f"{title}: {stack.name}…", 0, self, stopping_text="Stopping after this layer…")
        dialog.setWindowTitle(title)
        QApplication.setOverrideCursor(wait_cursor())
        self._chunk_runs += 1
        try:
            return run_with_progress(
                lambda progress: operation(stack, progress),
                dialog,
                lambda done, total: ChunkRunCancelled(
                    f"Cancelled{f' after {done} of {total} layers' if total else ''}. {cancelled_text}"
                ),
            )
        finally:
            self._chunk_runs -= 1
            QApplication.restoreOverrideCursor()
            dialog.finish()

    @staticmethod
    def _partner_chunks(
        partner: ExperimentItem,
        item: ExperimentItem,
    ) -> tuple[Callable[[ImageStack], ImageStack], bool]:
        """Which stack of ``partner`` goes with each chunk of ``item`` in an
        operation on both (:meth:`_per_chunk`), and whether that is all its
        chunks: with All chunks on, a 4D partner with as many chunks gives
        the one of the same number; else the one it shows serves every
        chunk, as a 3D partner does."""
        full, shown = partner.full_stack, partner.stack
        every = (
            item.is_4d and item.all_chunks
            and partner.is_4d and full.n_chunks == item.full_stack.n_chunks
        )
        if every:
            return lambda chunk: full.chunk(chunk.chunk_info.index), True
        return lambda _chunk: shown, False

    @staticmethod
    def _chunks_used(partner: ExperimentItem, every: bool) -> dict:
        """What a record says of the chunks of a second dataset."""
        if not partner.is_4d:
            return {}
        return {"chunks": "all" if every else [int(partner.current_chunk)]}

    def _map_chunks_with_progress(
        self,
        full: ImageStack,
        operation: Callable[[ImageStack], ImageStack],
        *,
        primary: int = 0,
        first: ImageStack | None = None,
        by_layer: bool = False,
    ) -> ImageStack:
        """``full.map_chunks`` in a worker thread, behind a progress dialog
        that can cancel (:func:`pyathina.background_run.run_with_progress`;
        a run shorter than its GRACE_S shows none): the windows keep
        responding while a chunk is worked on, and none takes clicks or keys
        until the run has ended. ``operation`` must not touch Qt. Autosave
        and closing athina wait meanwhile. ``by_layer``: Cancel is heard
        before each layer, not only after each chunk (:meth:`_per_chunk`)."""
        total = full.n_chunks
        dialog = WorkProgressDialog(
            f"Processing {total} chunks of {full.name}…",
            total,
            self,
            stopping_text=f"Stopping after this {'layer' if by_layer else 'chunk'}…",
        )
        dialog.setWindowTitle("All chunks")

        def work(progress: Callable[[int, int], None]) -> ImageStack:
            finished = 0

            def after_chunk(done: int, count: int) -> None:
                nonlocal finished
                finished = done
                progress(done, count)

            def run(chunk: ImageStack) -> ImageStack:
                if first is not None and chunk.chunk_info is not None and chunk.chunk_info.index == primary:
                    return first
                return operation(chunk, lambda *_layers: progress(finished, total)) if by_layer else operation(chunk)

            return full.map_chunks(run, primary=primary, progress=after_chunk)

        def cancelled(done: int, count: int) -> ChunkRunCancelled:
            return ChunkRunCancelled(
                f"Cancelled after {done} of {count} chunks; "
                f"{full.name} is unchanged."
            )

        QApplication.setOverrideCursor(wait_cursor())
        self._chunk_runs += 1
        try:
            return run_with_progress(
                work,
                dialog,
                cancelled,
            )
        finally:
            self._chunk_runs -= 1
            QApplication.restoreOverrideCursor()
            dialog.finish()

    # -------------------------------- the result: shown, recorded, saved
    def _replace_active_processed_stack(
        self,
        item: ExperimentItem,
        display: StackDisplayWindow,
        result: ImageStack,
        *,
        whole: bool = False,
        layers: list[int] | None = None,
    ) -> None:
        """Store a processing result; ``whole`` replaces a 4D dataset with
        ``result`` (whatever its dimensions) instead of one chunk.
        ``layers``: the old number of each layer the stack has now (-1: a
        new one), when their order or number changed."""
        if layers is not None:
            # The image's own marks went with their layers in the result; a
            # window that draws apart keeps its own.
            for window in self._stack_displays_for_item(item.item_id):
                window.renumber_own_layers(layers)
        names = operation_names(result)
        if layers is not None or (names and names[-1] not in VALUES_ONLY_OPERATIONS):
            self._forget_drawing_undo(item.item_id)
        if item.item_id in self._interactive_xmcd_items:
            item.stack = result
            display.set_stack(result, item.name)
            self.processing.set_active_target(
                item,
                display.current_index,
                interactive_preview=True,
            )
            return
        updated = self.experiment.update_stack(
            item.item_id,
            result,
            update_name=False,
            whole=whole,
        )
        updated.kind = "processed"
        self._show_stack_in_windows(updated)
        self._refresh_browser(select_id=updated.item_id)
        self._sync_processing_target()

    def _show_stack_in_windows(self, item: ExperimentItem) -> None:
        """Give every window of ``item`` its stack; only then the profiles
        follow. They read the window in front, which had the old image still
        when another one reported its frame first. Its own layer comes last:
        the z profile's cursor stays there."""
        windows = self._stack_displays_for_item(item.item_id)
        windows.sort(key=lambda window: window is self._active_stack_display_window)
        for window in windows:  # before one hands its new view to the other
            self._unlink_other_units(self._display_key_for_window(window))
        self._windows_get_new_stack = True
        try:
            for window in windows:
                window.set_stack(item.stack, item.name)
        finally:
            self._windows_get_new_stack = False
        # Told again, not stepped: a linked window keeps its layer (a stack
        # linked to one image went to layer 0 whenever that was processed).
        self._syncing_linked_frame = True
        try:
            for window in windows:
                window.frame_changed.emit(window.item_id, window.current_index)
        finally:
            self._syncing_linked_frame = False
        self._refresh_data_editor(item)

    def _record_image_operation(
        self,
        stack: ImageStack,
        source_item: ExperimentItem,
        operation: str,
        **details,
    ) -> None:
        function_name = str(details.pop("function_name", operation))
        source_record = details.pop("source_record", None)
        if source_record is None:
            source_record = source_metadata(
                source_item,
                data_browser_path=self.experiment.item_path(source_item.item_id),
            )
        images = source_item.stack
        if source_item.is_4d:
            # Which chunks of the 4D source the operation used.
            shown = [int(source_item.current_chunk)]
            if details.setdefault("chunks", "all" if stack.is_4d else shown) != shown:
                images = source_item.full_stack
        attrs = append_operation_name(
            dict(stack.data_array.attrs),
            function_name,
        )
        history = attrs.get(IMAGE_OPERATIONS_METADATA_KEY, [])
        if isinstance(history, dict):
            history = [history]
        elif not isinstance(history, list):
            history = []
        history = list(history)
        history.append(
            {
                "operation": str(operation),
                "function": function_name,
                # With how its images lay, which the result's metadata may
                # not say (pyathina.image_frame).
                "source": {
                    **image_frame_record(images),
                    **deepcopy(source_record),
                },
                **details,
            }
        )
        attrs[IMAGE_OPERATIONS_METADATA_KEY] = history
        lay = fitted_directions(stack)  # before this step
        stack.data_array.attrs = attrs
        wheels_follow(lay, stack)

    def _save_derived_image(
        self,
        stack: ImageStack,
        *,
        name: str,
        kind: str,
        select_id: str | None = None,
        drawn_on: ExperimentItem | None = None,
        parent_id: str | None = None,
    ) -> ExperimentItem:
        """A new dataset of a result, selected in the Data Browser (or the
        dataset ``select_id`` instead), in the current folder (or
        ``parent_id``). ``drawn_on``: the source of a result
        that has none of its metadata (w1 of XMC(L)D); its scale bars and
        color wheels come along when the rows and columns are the same."""
        if drawn_on is not None and drawn_on.stack is not None:
            source = drawn_on.stack.data_array
            if all(
                np.array_equal(stack.data_array.coords[axis].values, source.coords[axis].values)
                for axis in ("y", "x")
            ):
                for key in (DRAWING_METADATA_KEY, LEGACY_SCALE_BAR_KEY, LEGACY_COLOR_WHEEL_KEY):
                    if key in source.attrs:
                        stack.data_array.attrs[key] = deepcopy(source.attrs[key])
        stack.name = name
        item = self.experiment.add_stack(
            stack,
            name=name,
            kind=kind,
            derived=True,
            parent_id=parent_id or self.experiment.current_folder_id,
        )
        self._refresh_browser(select_id=select_id or item.item_id)
        return item

    def _folder_of_start(self, folder_id: str | None) -> str:
        """Where what was made in the background goes: the folder that was
        the current one when the work was started (``folder_id``), whichever
        is current now. The present one, and a word on it, when that folder
        is gone."""
        if folder_id is not None and self.experiment.get_folder(folder_id) is not None:
            return folder_id
        now = self.experiment.current_folder_id
        if folder_id is not None:
            text = (
                "The folder chosen when this was started is gone: the result is in "
                f"{self.experiment.folder_path(now)}."
            )
            # After what the result itself has to say.
            defer_call(self, lambda: self.notify(text, 8000), 0)
        return now

    def _save_analysis_stack(
        self,
        stack: ImageStack,
        *,
        kind: str,
    ) -> ExperimentItem:
        item = self.experiment.add_stack(
            stack,
            name=stack.name,
            kind=kind,
            derived=True,
            parent_id=self.experiment.current_folder_id,
        )
        self._refresh_browser(select_id=item.item_id)
        self._mark_experiment_dirty(f"save_{kind}")
        self.statusBar().showMessage(
            f"Saved {kind} as {item.name} in "
            f"{self.experiment.folder_path(item.parent_id)}"
        )
        return item

    def _save_line_analysis(
        self,
        profile: xr.DataArray,
        *,
        name: str,
        kind: str,
        parent_id: str | None = None,
    ) -> ExperimentItem:
        """Save a profile in the current folder (or ``parent_id``)."""
        item = self.experiment.add_profile(
            profile,
            name=name,
            kind=kind,
            parent_id=parent_id or self.experiment.current_folder_id,
        )
        self._refresh_browser(select_id=item.item_id)
        self._mark_experiment_dirty(f"save_{kind}")
        self.statusBar().showMessage(
            f"Saved {kind} as {item.name} in "
            f"{self.experiment.folder_path(item.parent_id)}"
        )
        return item
