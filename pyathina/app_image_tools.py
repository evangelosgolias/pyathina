"""The analysis windows of images: Spectral PCA, Robust PCA background, Particle
analysis, FFT filter, Rotate image, Angle histogram and RGB composite: opening
each on the right dataset, and saving what it made. MainWindow takes these
methods from :class:`ImageToolsMixin`.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from copy import deepcopy

import numpy as np
from PyQt6.QtWidgets import QMessageBox

from pyathina import chunks as chunk_ops
from pyathina import complex_data
from pyathina.analysis import source_metadata
from pyathina.angle_histogram import AngleHistogramWindow
from pyathina.colormaps import gradient_colormap
from pyathina.experiment import ExperimentItem
from pyathina.fft_filter import FFTFilterWindow
from pyathina.image_frame import image_frame_record
from pyathina.image_operations import interpolation_for, rotate_stack, rotated_shape, turned_note
from pyathina.image_rotation import ImageRotationWindow
from pyathina.models import ImageStack
from pyathina.particle_analysis import PARTICLE_ANALYSIS_METADATA_KEY, ParticleAnalysisWindow
from pyathina.pca_background import PCABackgroundWindow
from pyathina.rgb_composite import CLASS_METADATA_KEY, COMPOSITE_METADATA_KEY, RGBCompositeWindow
from pyathina.spectral_pca_window import SpectralPCAWindow
from pyathina.stack_display import StackDisplayWindow
from pyathina.window_placement import place_beside

# The main window's log, not one of this file's own.
logger = logging.getLogger("pyathina.app")


class ImageToolsMixin:
    """The analysis windows opened on an image, and saving their results."""

    def _analysis_tool_item(self) -> ExperimentItem | None:
        """The dataset an analysis tool opens on: the Data Browser selection
        when the Data Browser is in front, else the front image window's
        dataset; the other one when the first is not an image."""
        selected = self.workspace.selected_item_id()
        active = self.active_window_id
        front = self._front_window()
        order = (
            (selected, active)
            if front is None or front is self
            else (active, selected)
        )
        for item_id in order:
            item = self.experiment.get(item_id or "")
            if item is not None and item.is_image and item.kind != "backup":
                return item
        return None

    def _item_of_image_in_front(self) -> ExperimentItem | None:
        """The dataset of the image window in front, which a menu entry is for
        whatever is selected in the Data Browser (Duplicate Graph leaves its
        copy selected there); None with another window in front."""
        front = self._front_window()
        return self.experiment.get(front.item_id) if isinstance(front, StackDisplayWindow) else None

    def _fft_filter_item(self) -> ExperimentItem | None:
        item = self._item_of_image_in_front() or self.experiment.get(self.workspace.selected_item_id() or "")
        return item if item is not None and item.is_image and item.kind != "backup" else None

    def _present_values(self, item: ExperimentItem, display=None) -> Callable[[], ImageStack | None]:
        """For a tool window that stays open: what it works on (the chunk,
        and of complex data the part, that it is opened on) with the values
        the dataset has when it asks: the same stack until they are others.
        None once the dataset is gone; ValueError when it no longer holds
        anything of the kind, or when its chunks were removed or changed
        places: another one can have the number then."""
        item_id = item.item_id
        chunk = item.current_chunk if item.is_4d else None
        layout = chunk_ops.chunk_layout(item.full_stack)
        part = self._shown_part(item, display)
        made_of, values = item.full_stack, self._values_stack(item, display)

        def present() -> ImageStack | None:
            nonlocal made_of, values
            source = self.experiment.get(item_id)
            stack = source.full_stack if source is not None else None
            if stack is None:
                return None
            if stack is not made_of:
                if (
                    stack.is_empty
                    or stack.is_4d != (chunk is not None)
                    or (stack.is_4d and chunk >= stack.n_chunks)
                    or complex_data.is_complex(stack.data) != (part is not None)
                ):
                    raise ValueError(
                        f"{source.name} is no longer the kind of data this window was opened on "
                        "(pixels, chunks, complex values): open it on the dataset again."
                    )
                if chunk_ops.chunk_layout(stack) != layout:
                    raise ValueError(
                        f"The chunks of {source.name} changed since this window was opened on chunk {chunk}, "
                        "which may be another one now: open it on the dataset again."
                    )
                made_of = stack
                stack = stack if chunk is None else stack.chunk(chunk)
                values = stack if part is None else part.stack(stack)
            return values

        return present

    def open_spectral_pca(self) -> None:
        """Open spectral analysis on a snapshot of the target stack."""
        item = self._analysis_tool_item()
        if item is not None and self._refuse_complex([item], "Spectral PCA"):
            return
        if item is None or item.stack.n_images < 2:
            QMessageBox.information(
                self,
                "Select a spectral stack",
                "Click an image window, or select a dataset in the Data "
                "Browser, holding a stack with at least two layers.",
            )
            return
        _item, display = self._target_for_id(item.item_id)
        mask = geometry = None
        if display is not None:
            geometry = display.viewer.selection_geometry()
            if geometry is not None and geometry.get("type") != "line":
                mask = display.viewer.selection_mask()
        metadata = source_metadata(item, data_browser_path=self.experiment.item_path(item.item_id))
        metadata["snapshot_attrs"] = deepcopy(dict(item.stack.data_array.attrs))
        metadata.update(image_frame_record(item.stack))
        if item.is_4d:
            # The chunk analysed, as every other analysis records it.
            metadata["chunks"] = [int(item.current_chunk)]
        window = SpectralPCAWindow(
            item.item_id, item.stack, source_metadata=metadata,
            selection_mask=mask, selection_geometry=geometry, parent=self,
        )
        window.save_requested.connect(self._save_spectral_pca_results)
        window.closed.connect(self._remove_spectral_pca_window)
        self.spectral_pca_windows.append(window)
        place_beside(window, self._placement_anchor())
        window.show()
        window.raise_()
        window.activateWindow()

    def _remove_spectral_pca_window(self, window) -> None:
        if window in self.spectral_pca_windows:
            self.spectral_pca_windows.remove(window)

    def _save_spectral_pca_results(self, source_id, outputs) -> None:
        source = self.experiment.get(source_id)
        if source is None or not source.is_image:
            QMessageBox.warning(self, "Source unavailable",
                                "The source is no longer in this experiment. Results were not saved.")
            return
        if not outputs:
            return
        name = self._unique_child_folder_name(source.parent_id, f"{source.name} PCA")
        folder = self.experiment.create_folder(name, parent_id=source.parent_id)
        saved = None
        for name, array in outputs.items():
            if array.ndim == 1:
                saved = self.experiment.add_profile(array, name=name, kind="spectral_pca", parent_id=folder.folder_id)
            else:
                saved = self.experiment.add_stack(ImageStack.from_xarray(array, name=name),
                                                   name=name, kind="spectral_pca", parent_id=folder.folder_id,
                                                   derived=True)
        self._refresh_browser(select_id=saved.item_id)
        self._mark_experiment_dirty("spectral_pca")
        self.statusBar().showMessage(f"Saved {len(outputs)} PCA datasets in {folder.name}.")

    def open_pca_background(self) -> None:
        """Open interactive PCA background modelling for the target stack."""
        item = self._analysis_tool_item()
        if item is not None and self._refuse_complex([item], "Robust PCA background"):
            return
        if item is None:
            QMessageBox.information(
                self,
                "Select an image stack",
                "Click an image window, or select an image stack in the Data "
                "Browser, first.",
            )
            return
        _item, display = self._target_for_id(item.item_id)
        initial_layer = display.current_index if display is not None else 0
        present = self._present_values(item, display)
        try:
            window = PCABackgroundWindow(
                item.item_id,
                present(),
                initial_layer=initial_layer,
                stack_provider=present,
                parent=self,
            )
        except (ValueError, np.linalg.LinAlgError) as exc:
            QMessageBox.warning(
                self,
                "Cannot calculate PCA",
                str(exc),
            )
            return
        if item.is_4d:
            # The chunk analysed (the window keeps it), not the one shown at Save.
            chunk = [int(item.current_chunk)]
            window.save_requested.connect(
                lambda source_id, result_type, result, parameters, chunk=chunk: (
                    self._save_pca_background_result(
                        source_id,
                        result_type,
                        result,
                        {**parameters, "chunks": chunk}
                        if isinstance(parameters, dict)
                        else parameters,
                    )
                )
            )
        else:
            window.save_requested.connect(self._save_pca_background_result)
        window.closed.connect(self._remove_pca_background_window)
        self.pca_background_windows.append(window)
        place_beside(window, self._placement_anchor())
        window.show()
        window.raise_()
        window.activateWindow()

    def _remove_pca_background_window(self, window) -> None:
        if window in self.pca_background_windows:
            self.pca_background_windows.remove(window)

    def _save_pca_background_result(
        self,
        source_id: str,
        result_type: str,
        result,
        parameters,
    ) -> None:
        """Save a PCA background or corrected stack with provenance."""
        source = self.experiment.get(str(source_id))
        if source is None:
            self._say_dataset_gone("PCA background")
            return
        if (
            source.stack is None
            or not isinstance(result, ImageStack)
            or not isinstance(parameters, dict)
        ):
            return
        output = (
            "background_model"
            if str(result_type) == "background"
            else "background_corrected"
        )
        self._record_image_operation(
            result,
            source,
            "robust_pca_background_extraction",
            function_name="robust_pca_decompose",
            output=output,
            **parameters,
        )
        if output == "background_model":
            name = f"{source.name}_rpca_background"
            kind = "RPCA low-rank background"
        else:
            name = f"{source.name}_rpca_foreground"
            kind = "RPCA sparse foreground"
        saved = self.experiment.add_stack(
            result,
            name=name,
            kind=kind,
            derived=True,
            parent_id=source.parent_id,
        )
        self._refresh_browser(select_id=saved.item_id)
        self.display_experiment_item(saved.item_id)
        self.statusBar().showMessage(
            f"Saved {kind.lower()} as {saved.name}."
        )

    def open_particle_analysis(self) -> None:
        """Open robust particle analysis for the target image dataset."""
        item = self._analysis_tool_item()
        if item is None:
            QMessageBox.information(
                self,
                "Select an image",
                "Click an image window, or select an image dataset in the "
                "Data Browser, first.",
            )
            return
        _item, display = self._target_for_id(item.item_id)
        initial_layer = display.current_index if display is not None else 0
        # Complex data: the part its window shows.
        present = self._present_values(item, display)
        window = ParticleAnalysisWindow(
            item.item_id,
            present(),
            initial_layer=initial_layer,
            stack_provider=present,
            parent=self,
        )
        # The part of complex data analysed, for the result's name.
        part = self._shown_part(item, display)
        part_details = self._part_details(item, display)
        if item.is_4d:
            # The chunk analysed (the window keeps it): the one shown at
            # Save was recorded.
            part_details = {**(part_details or {}), "chunks": [int(item.current_chunk)]}
        window.save_requested.connect(
            lambda source_id, result, metadata, part=part, details=part_details: (
                self._save_particle_analysis(
                    source_id, result, metadata,
                    part_suffix="" if part is None else f"_{part.suffix()}", details=details,
                )
            )
        )
        window.closed.connect(self._remove_particle_analysis_window)
        self.particle_analysis_windows.append(window)
        place_beside(window, self._placement_anchor())
        window.show()
        window.raise_()
        window.activateWindow()

    def _remove_particle_analysis_window(self, window) -> None:
        if window in self.particle_analysis_windows:
            self.particle_analysis_windows.remove(window)

    def _save_particle_analysis(
        self,
        source_id: str,
        result,
        metadata,
        *,
        part_suffix: str = "",
        details: dict | None = None,
    ) -> None:
        """Save a particle label map and calibrated table with provenance
        (``part_suffix``: the part of complex data analysed, for the
        result's name)."""
        source = self.experiment.get(str(source_id))
        if source is None:
            self._say_dataset_gone("Particle analysis")
            return
        if (
            source.stack is None
            or not isinstance(result, ImageStack)
            or not isinstance(metadata, dict)
        ):
            return
        attrs = dict(result.data_array.attrs)
        attrs[PARTICLE_ANALYSIS_METADATA_KEY] = metadata
        result.data_array.attrs = attrs
        parameters = metadata.get("parameters", {})
        self._record_image_operation(
            result,
            source,
            "particle_analysis",
            function_name="analyze_particles",
            source_layer=int(metadata.get("source_layer", 0)),
            particle_count=len(metadata.get("measurements", [])),
            parameters=parameters,
            axis_units=metadata.get("axis_units", {}),
            **(details or {}),
        )
        saved = self.experiment.add_stack(
            result,
            name=f"{source.name}{part_suffix}_particles",
            kind="particle label map",
            derived=True,
            parent_id=source.parent_id,
        )
        self._refresh_browser(select_id=saved.item_id)
        self.display_experiment_item(saved.item_id)
        self.statusBar().showMessage(
            f"Saved {len(metadata.get('measurements', []))} particle(s) "
            f"as {saved.name}."
        )

    def open_fft_filter(self) -> None:
        """Open the FFT mask editor for the image in front, or the one
        selected in the Data Browser."""
        item = self._fft_filter_item()
        if item is None:
            QMessageBox.information(
                self,
                "Select an image",
                "Click an image window, or select an image in the Data Browser, first.",
            )
            return
        if self._refuse_complex([item], "FFT filtering"):
            return
        _item, display = self._target_for_id(item.item_id)
        initial_layer = display.current_index if display is not None else 0
        present = self._present_values(item, display)
        window = FFTFilterWindow(
            item.item_id,
            present(),
            initial_layer=initial_layer,
            stack_provider=present,
            parent=self,
        )
        if item.is_4d:
            # The chunk filtered (the window keeps it), not the one shown at Save.
            chunk = [int(item.current_chunk)]
            window.save_requested.connect(
                lambda source_id, result, details, chunk=chunk: self._save_fft_filtered_image(
                    source_id, result, {**details, "chunks": chunk} if isinstance(details, dict) else details
                )
            )
        else:
            window.save_requested.connect(self._save_fft_filtered_image)
        window.closed.connect(self._remove_fft_filter_window)
        self.fft_filter_windows.append(window)
        place_beside(window, self._placement_anchor())
        window.show()
        window.raise_()
        window.activateWindow()

    def open_image_rotation(self) -> None:
        """Igor athina "Image rotation": rotate the active image or stack by
        any angle in a window with a live preview."""
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, display = context
        assert item.stack is not None
        if self._refuse_preview(item, "Rotate image"):
            return
        existing = self.image_rotation_windows.get(item.item_id)
        if existing is not None:
            existing.show()
            existing.raise_()
            existing.activateWindow()
            return
        try:
            rotated_shape(item.stack, 0.0)
        except ValueError as exc:  # an axis that is not evenly spaced
            QMessageBox.warning(self, "Cannot rotate image", str(exc))
            return
        levels = colormap = None
        try:
            levels = tuple(float(v) for v in display.viewer.hist.getLevels())
            colormap = gradient_colormap(display.viewer.hist.gradient)
        except Exception:  # the preview falls back to its own contrast
            logger.debug("Rotation preview without the window's colours", exc_info=True)
        window = ImageRotationWindow(
            item.item_id,
            item.stack,
            name=item.name,
            initial_layer=display.current_index,
            levels=levels,
            colormap=colormap,
            stack_provider=lambda item_id=item.item_id: self._current_stack_of(
                item_id
            ),
            parent=self,
        )
        window.save_copy_requested.connect(self._save_rotated_copy)
        window.overwrite_requested.connect(self._overwrite_with_rotation)
        window.closed.connect(self._remove_image_rotation_window)
        self.image_rotation_windows[item.item_id] = window
        place_beside(window, display)
        window.show()
        window.raise_()
        window.activateWindow()

    def _current_stack_of(self, item_id: str) -> ImageStack | None:
        item = self.experiment.get(str(item_id))
        return item.stack if item is not None else None

    def _remove_image_rotation_window(self, window) -> None:
        for key, value in list(self.image_rotation_windows.items()):
            if value is window:
                del self.image_rotation_windows[key]

    def _rotated_stack(
        self,
        item: ExperimentItem,
        angle: float,
        flip_y: bool,
        *,
        in_place: bool,
    ) -> ImageStack | None:
        # A copy of 4D data rotates the chunk shown (or every chunk with
        # "All chunks"); overwriting rotates every chunk, as all chunks
        # share one size.
        try:
            result = self._per_chunk(
                item,
                lambda stack: rotate_stack(stack, angle, flip_y=flip_y),
                in_place=in_place,
                all_chunks=True if in_place else None,
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot rotate image", str(exc))
            return None
        self._record_image_operation(
            result,
            item,
            "rotate_image",
            function_name="rotate_stack",
            turned_as_seen=True,
            angle_degrees_counterclockwise=float(angle),
            vertical_flip=bool(flip_y),
            interpolation=interpolation_for(item.stack),
            outside_value="NaN",
            source_shape=list(item.stack.data.shape),
            result_shape=list(result.data.shape),
        )
        return result

    def _save_rotated_copy(self, item_id: str, angle: float, flip_y: bool) -> None:
        item = self.experiment.get(str(item_id))
        if item is None or item.stack is None:
            QMessageBox.information(
                self, "Rotate image", "The dataset is no longer in the experiment."
            )
            return
        result = self._rotated_stack(item, angle, flip_y, in_place=False)
        if result is None:
            return
        saved = self._save_derived_image(
            result,
            name=f"{item.name}_rot",
            kind="rotated image",
        )
        self.display_experiment_item(saved.item_id)
        flip = ", y flipped" if flip_y else ""
        note = turned_note(item.stack, result)
        self.statusBar().showMessage(
            f"Saved {item.name} rotated by {angle:g}°{flip} as {saved.name}{f' ({note})' if note else ''}."
        )

    def _overwrite_with_rotation(self, item_id: str, angle: float, flip_y: bool) -> None:
        item = self.experiment.get(str(item_id))
        display = self.stack_display_windows.get(str(item_id))
        if item is None or item.stack is None or display is None:
            QMessageBox.information(
                self,
                "Rotate image",
                "Open the dataset's image window to overwrite it; Save copy "
                "works without it.",
            )
            return
        if angle == 0.0 and not flip_y:
            self.statusBar().showMessage("Rotate image: 0° and no flip; nothing changed.")
            return
        answer = QMessageBox.question(
            self,
            "Overwrite with the rotated image?",
            f"Replace {item.name} with the rotated data? Restore from backup "
            "undoes it.",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        result = self._rotated_stack(item, angle, flip_y, in_place=True)
        if result is None or not self._ensure_processing_backup(item, display):
            return
        # Text, shapes and marks were drawn on the image as it lay: they would
        # stay at their old places while their features move (the backup
        # keeps them; color wheels and scale bars turn or stay).
        self._drawing_lost_its_place(item.item_id, result.data_array.attrs)
        note = turned_note(item.stack, result)
        self._replace_active_processed_stack(item, display, result)
        updated = self.experiment.get(item.item_id)
        window = self.image_rotation_windows.get(item.item_id)
        if window is not None and updated is not None and updated.stack is not None:
            window.set_stack(updated.stack, updated.name)
        flip = ", y flipped" if flip_y else ""
        self.statusBar().showMessage(
            f"Rotated {item.name} by {angle:g}°{flip}{f' ({note})' if note else ''}; "
            f"backup retained{self._marks_off_note(item.item_id)}."
        )

    def _remove_fft_filter_window(self, window) -> None:
        if window in self.fft_filter_windows:
            self.fft_filter_windows.remove(window)

    def _save_fft_filtered_image(
        self,
        source_id: str,
        result,
        details,
    ) -> None:
        """Save an FFT reconstruction with source and mask provenance."""
        source = self.experiment.get(str(source_id))
        if source is None:
            self._say_dataset_gone("FFT filter")
            return
        if (
            source.stack is None
            or not isinstance(result, ImageStack)
            or not isinstance(details, dict)
        ):
            return
        self._record_image_operation(
            result,
            source,
            "fft_filtering",
            function_name="fft_filter_image",
            **details,
        )
        result.name = f"{source.name}_fft"
        saved = self.experiment.add_stack(
            result,
            name=result.name,
            kind="FFT filtered image",
            derived=True,
            parent_id=source.parent_id,
        )
        self._refresh_browser(select_id=saved.item_id)
        self.display_experiment_item(saved.item_id)
        self.statusBar().showMessage(
            f"Saved FFT-filtered image as {saved.name}."
        )

    def _angle_histogram_target(self) -> StackDisplayWindow | None:
        """The image window the angle histogram counts: the active one."""
        window = self._active_stack_display_window
        if window is None:
            return None
        try:
            window.isVisible()
        except RuntimeError:  # closed meanwhile
            return None
        item = self.experiment.get(str(window.item_id))
        if item is None or item.stack is None:
            return None
        return window

    def show_angle_histogram(self) -> None:
        """Show the angle histogram: pixels per angle of the active image
        as a rose plot, following the active image window."""
        window = self.angle_histogram_window
        if window is None:
            window = AngleHistogramWindow(
                self,
                # Opening a file replaces self.experiment: look it up each time.
                # The active image, and those of a series, may be complex:
                # the histogram counts what the window shows. Maps for Only
                # where are real images.
                item_for=lambda item_id: self.experiment.get(item_id),
                image_items=lambda: [
                    item for item in self.experiment.items()
                    if self._real_image_item(item.item_id) is not None
                ],
                selected_items=lambda: [
                    item
                    for item in (
                        self.experiment.get(item_id)
                        for item_id in self.workspace.selected_item_ids()
                    )
                    if item is not None and item.is_image
                ],
                save_profile=lambda profile, name: self._save_line_analysis(
                    profile, name=name, kind="angle histogram"
                ),
                item_path=lambda item: self.experiment.item_path(item.item_id),
                list_names=lambda items: self.experiment.list_names(items),
                layer_shown=self._rgb_composite_layer,
            )
            self.angle_histogram_window = window
        target = self._angle_histogram_target()
        window.set_target(target)
        if not window.isVisible():
            place_beside(window, target if target is not None else self)
        window.show()
        window.raise_()

    def _rgb_composite_layer(self, item) -> int:
        """The layer the image window of ``item`` shows (0 if none)."""
        _item, window = self._target_for_id(item.item_id)
        if window is None:
            return 0
        try:
            return int(window.current_index)
        except (RuntimeError, AttributeError):  # closed meanwhile
            return 0

    def show_rgb_composite(self, item_ids=None) -> None:
        """Show the RGB composite window with the maps selected in the Data
        Browser: up to three images, the layers of one stack, or a saved
        composite or class map as it was made."""
        if not isinstance(item_ids, (list, tuple)):  # a button or command
            item_ids = self.workspace.selected_item_ids()
        items = [
            item
            for item in (self.experiment.get(str(item_id)) for item_id in item_ids)
            if item is not None
            and item.is_image
            and item.stack is not None
            and not item.is_4d
        ]
        if self._refuse_complex(items, "RGB composite"):
            return
        window = self.rgb_composite_window
        if window is None:
            window = RGBCompositeWindow(
                self,
                # Opening a file replaces self.experiment: look it up each time.
                image_items=lambda: [
                    item for item in self.experiment.items()
                    if self._real_image_item(item.item_id) is not None
                ],
                item_for=self._real_image_item,
                layer_for=self._rgb_composite_layer,
                save_stack=lambda stack, kind: self._save_analysis_stack(
                    stack, kind=kind
                ),
                item_path=lambda item: self.experiment.item_path(item.item_id),
                list_names=lambda items: self.experiment.list_names(items),
            )
            self.rgb_composite_window = window
        if len(items) == 1:
            item = items[0]
            attrs = item.stack.data_array.attrs
            saved = isinstance(attrs.get(COMPOSITE_METADATA_KEY), dict) or isinstance(
                attrs.get(CLASS_METADATA_KEY), dict
            )
            if saved:
                window.load_composite(item)
            elif 1 < item.stack.n_images <= 3:
                # A stack of two or three maps: its layers are the maps.
                layers = list(range(item.stack.n_images))
                window.set_channels([item.item_id] * len(layers), layers)
            else:
                window.set_channels([item.item_id])
        elif items:
            window.set_channels([item.item_id for item in items[:3]])
        if not window.isVisible():
            window.experiment_changed()  # since it was closed
            anchor = self._angle_histogram_target()  # the active image window
            place_beside(window, anchor if anchor is not None else self)
        window.show()
        window.raise_()
        window.activateWindow()

    def _retarget_angle_histogram(self) -> None:
        """While open, the angle histogram follows the active image window."""
        window = self.angle_histogram_window
        if window is None or not window.isVisible():
            return
        window.set_target(self._angle_histogram_target())
