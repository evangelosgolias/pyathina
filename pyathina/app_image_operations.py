"""The operations on the image in front, from the menus and the Operations Panel:
average, FFT, RGB and false colour, flip, rotate, bin, resample, normalise,
centre the histogram, background, flatten, filter, threshold and edges. How
they run and are recorded: :mod:`pyathina.app_processing`. MainWindow takes
these methods from :class:`ImageOperationsMixin`.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import xarray as xr
from PyQt6.QtWidgets import QApplication, QInputDialog, QMessageBox

from pyathina.analysis import (
    line_roi_metadata,
    rectangular_roi_metadata,
    stored_analysis_metadata,
)
from pyathina.cursors import wait_cursor
from pyathina.experiment import ExperimentItem, place_of_the_pixels
from pyathina.image_frame import NEGLIGIBLE_TURN, image_frame, turn_left, turn_to_lab
from pyathina.image_operations import (
    AVERAGING_IMAGE_FILTERS,
    AXIS_PERMUTATIONS,
    COUNTED_Z_METADATA_KEY,
    LAYER_METADATA_KEYS,
    LINEAR_IMAGE_FILTERS,
    PER_LAYER_METADATA_KEYS,
    EmptyLayers,
    LeftOut,
    angle_period,
    apply_image_filter,
    average_layers,
    bin_stack,
    by_number_note,
    centre_stack_histograms,
    circular_mean_record,
    dark_flat_note,
    dark_surround,
    detect_image_edges,
    fft_magnitude_stack,
    fov_rotation_from_metadata,
    histogram_has_two_peaks,
    interpolation_for,
    is_numbered_map,
    nearest_pixels_note,
    only_counts,
    keep_every_layer_marks,
    layer_labels,
    layers_with_values,
    normalize_stack_by_image,
    normalize_stack_by_line,
    normalize_stack_by_stack,
    parse_reference_layers,
    period_record,
    period_text,
    recorded_layer_values,
    remove_background,
    remove_background_by_flattening,
    resample_stack,
    reverse_stack,
    rgb_stack_to_grayscale,
    rotate_axes,
    rotate_image_from_metadata,
    threshold_image_stack,
    turned_note,
)
from pyathina.models import ImageStack, ev_in, is_uneven, layers_turned_round, runs_one_way, scanned_oppositely, strays_note
from pyathina.operands import operand_metadata
from pyathina.operation_dialogs import (
    BackgroundRemovalDialog,
    BinningDialog,
    EdgeDetectionDialog,
    FlattenBackgroundDialog,
    ImageFilterDialog,
    ResamplingDialog,
    ThresholdDialog,
    ask_choice,
)
from pyathina.qt_signals import signals_blocked
from pyathina.region_operations import partition_pixels, partition_stack, region_pixels
from pyathina.repeat_processing import history
from pyathina.shortcut_cheatsheet import native_shortcut_text
from pyathina.stack_display import StackDisplayWindow
from pyathina.stxm import match_i0_spectrum
from pyathina.ui_features import run_dialog


def _two_peaks_note(two_peaks: list[bool]) -> str:
    """After Centre histogram: an image of two kinds of domains has the larger
    one at zero now, and the other at twice its value."""
    count = sum(two_peaks)
    if not count:
        return ""
    which = "it has" if len(two_peaks) == 1 else f"{count} of them have"
    return f" ({which} two peaks, and the higher one is at zero now)"


class ImageOperationsMixin:
    """The operations on the active image or stack."""

    def average_active_stack(self) -> None:
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, _ = context
        self.average_experiment_item(item.item_id)

    def ask_average_stack(self) -> None:
        """Image > Average Stack…: is the stack kept, as with the key, or
        deleted?"""
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, _ = context
        key = native_shortcut_text(self._effective_command_shortcuts().get("average", ""))
        edits = (
            f"Edit data holds changes to '{item.name}' that are not applied: the average is made "
            "without them, and deleting the stack drops them.\n\n"
            if self._has_unapplied_edits(item)
            else ""
        )
        choice = ask_choice(
            self,
            "Average Stack",
            f"{edits}Save the average of '{item.name}' as a new dataset, and",
            (
                (f"Keep the stack{f' (key {key})' if key else ''}", self._commands["average"].is_enabled()),
                (
                    f"Delete the stack{' and its backup' if self.experiment.backup_for(item.item_id) is not None else ''}",
                    self.processing.btn_average_delete_stack.isEnabled(),
                ),
            ),
        )
        if choice == 0:
            self.run_menu_command("average")
        elif choice == 1:
            self.average_and_delete_active_stack(asked=True)

    def fft_active_stack(self) -> None:
        """Stack/image operations ▸ FFT (⇧F): the magnitude of the Fourier
        transform of the image, or of every layer of a stack, as a new
        dataset ``<name>_fft``, opened in its own window.

        With a marquee on the image, of the marked region only (as Igor
        athina's FFT), cropped to even sizes as Partition region does; the
        marquee stays.
        """
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, display = context
        marquee = getattr(getattr(display, "viewer", None), "marquee", None)
        rect = marquee.marquee() if marquee is not None else None
        region = self._rect_tuple(rect) if rect is not None else None

        empty = EmptyLayers()

        def transform(stack: ImageStack, progress) -> ImageStack:
            if region is not None:
                stack = partition_stack(
                    stack, region, source_name=item.name, even=True
                )
            return fft_magnitude_stack(empty.seen(stack), source_name=item.name, progress=progress)

        try:
            result = self._per_chunk(item, transform, by_layer="FFT")
            region_pixel = (
                region_pixels(item.stack, region) if region is not None else None
            )
        except ValueError as exc:  # also a cancelled All chunks run
            QMessageBox.warning(self, "FFT", str(exc))
            return
        details = {}
        if region is not None:
            details["roi"] = rectangular_roi_metadata(item, region, region_pixel)
            result.data_array.attrs.setdefault("fft", {})["region"] = list(region)
        # The transform goes by the rows and columns: a period is a frequency
        # only where they are evenly spaced.
        x0, y0, width, height = region_pixel or (0, 0, *item.stack.shape2d[::-1])
        if region is not None:  # as trimmed for the transform
            width, height = partition_pixels(width, height, even=True)
        steps = {"x": item.stack.x_coords[x0:x0 + width], "y": item.stack.y_coords[y0:y0 + height]}
        counted = [axis for axis, coords in steps.items() if only_counts(coords)]
        uneven = [
            axis for axis, coords in steps.items()
            if axis not in counted and (is_uneven(coords) or not runs_one_way(coords))
        ]
        if uneven:
            details["mean_step_of_uneven_axes"] = uneven
        self._record_image_operation(
            result,
            item,
            "fft",
            function_name="fft_magnitude_stack",
            output="magnitude, zero frequency in the centre",
            **details,
        )
        saved = self._save_derived_image(
            result,
            name=f"{item.name}_fft",
            kind="FFT",
        )
        self.display_experiment_item(saved.item_id)
        note = (
            f"; the steps of {' and '.join(uneven)} are uneven: "
            f"{' and '.join(f'k{axis}' for axis in uneven)} by their mean "
            "(Resampling to another size first makes them even)"
            if uneven
            else ""
        )
        if counted:
            note += f"; no mean step along {' and '.join(counted)}: {' and '.join(f'k{axis}' for axis in counted)} per pixel"
        self.statusBar().showMessage(f"FFT of {item.name} as {saved.name}{note}{empty.note()}.")

    def average_and_delete_active_stack(self, *, asked: bool = False) -> None:
        """``asked``: in the dialog of Image > Average Stack… already."""
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, display = context
        if item is None or item.stack is None or item.stack.n_images <= 1:
            QMessageBox.warning(
                self,
                "Image stack required",
                "Avg+del stack requires the active top window to be a stack "
                "with at least two layers.",
            )
            return
        if self._alignment_running and item.item_id == self._alignment_target_id:
            QMessageBox.information(
                self,
                "Alignment running",
                "Wait for drift correction to finish before averaging and "
                "deleting this stack.",
            )
            return
        backup = self.experiment.backup_for(item.item_id)
        edits = (
            f"\n\nEdit data holds changes to '{item.name}' that are not applied: "
            "the average is made without them, and they are dropped."
            if self._has_unapplied_edits(item)
            else ""
        )
        answer = QMessageBox.StandardButton.Yes if asked else QMessageBox.question(
            self,
            "Average and delete stack",
            (
                f"Average '{item.name}', save the result in the same folder, "
                "then delete the stack"
                f"{' and its backup' if backup is not None else ''}?{edits}"
            ),
            QMessageBox.StandardButton.Yes
            | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        assert item.stack is not None
        empty = EmptyLayers()
        try:
            result = self._per_chunk(
                item,
                lambda stack: average_layers(stack, empty),
                all_chunks=True,
                source_goes=True,
            )
        except ValueError as exc:  # also a cancelled All chunks run
            QMessageBox.warning(self, "Average and delete stack", str(exc))
            return
        for chunk, average in enumerate(result.data if result.is_4d else [result.data]):
            if not np.isfinite(average).any():  # deleted, its values would be lost
                self.notify(
                    f"{item.name} was not averaged and not deleted: the average"
                    f"{f' of chunk {chunk}' if result.is_4d else ''} would have no values.",
                    6000,
                )
                return
        self._record_image_operation(
            result,
            item,
            "average_delete_stack",
            function_name="average_stack",
            **self._averaged_layers(item, result),
            deleted_source=True,
            deleted_backup=backup is not None,
            **circular_mean_record(item.stack),
        )
        result.name = f"{item.name}_avg"
        # The stack goes: its drawing and its marks of every layer stay with
        # the average (marks of one layer have no place on it).
        keep_every_layer_marks(result.data_array.attrs)
        saved = self.experiment.add_stack(
            result,
            name=result.name,
            kind="average",
            parent_id=item.parent_id,
        )
        removed_ids = {item.item_id}
        if backup is not None:
            removed_ids.add(backup.item_id)
        for source_id in removed_ids:
            self._close_tool_windows_for_item(source_id)
            for window in self._stack_displays_for_item(source_id):
                window.close()
            self.experiment.remove(source_id)
        if display is not None and not display.isHidden():
            display.close()
        if self.active_window_id in removed_ids:
            self.active_window_id = None
            self.processing.set_active_target(None, None)
        else:
            self._sync_processing_target()
        self._refresh_browser(select_id=saved.item_id)
        self._mark_experiment_dirty("average_delete_stack")
        self.statusBar().showMessage(
            f"Averaged {item.name} as {saved.name} and deleted the stack{empty.note()}."
        )

    def convert_active_rgb_to_grayscale(self) -> None:
        """Convert a legacy channel stack into a scalar luminance image."""
        context = self._active_context()
        if context is None:
            return
        item, _display = context
        assert item.stack is not None
        try:
            result = self._per_chunk(
                item,
                lambda stack: rgb_stack_to_grayscale(stack),
            )
        except ValueError as exc:
            QMessageBox.information(self, "RGB to grayscale", str(exc))
            return
        self._record_image_operation(
            result,
            item,
            "rgb_to_grayscale",
            function_name="rgb_stack_to_grayscale",
            weights=[0.2126, 0.7152, 0.0722],
        )
        saved = self._save_derived_image(
            result,
            name=f"{item.name}_grayscale",
            kind="grayscale",
        )
        self.display_experiment_item(saved.item_id)
        self.statusBar().showMessage(
            f"Converted {item.name} to Rec. 709 luminance as {saved.name}."
        )

    def apply_false_color_to_active_image(self) -> None:
        """Apply an RGB false-colour LUT without changing scalar data."""
        context = self._active_context()
        if context is None:
            return
        _item, display = context
        presets = [
            "thermal",
            "flame",
            "yellowy",
            "bipolar",
            "spectrum",
            "cyclic",
            "grey",
        ]
        selected, accepted = QInputDialog.getItem(
            self,
            "Grayscale to RGB false color",
            "Color map (display/export only):",
            presets,
            0,
            False,
        )
        if not accepted:
            return
        try:
            display.viewer.hist.gradient.loadPreset(str(selected))
        except KeyError:
            QMessageBox.warning(
                self,
                "Cannot apply color map",
                f"The color map '{selected}' is not available.",
            )
            return
        display.viewer.hist.gradient.showTicks(False)
        self.statusBar().showMessage(
            f"Applied {selected} false color; numerical data is unchanged."
        )

    def average_experiment_item(self, item_id: str) -> None:
        item = self.experiment.get(item_id)
        if item is None or not item.is_image or item.kind == "backup":
            QMessageBox.warning(
                self,
                "Cannot average dataset",
                "Select a regular image or image stack.",
            )
            return
        assert item.stack is not None
        if item.stack.n_images <= 1:
            return
        empty = EmptyLayers()
        try:
            result = self._per_chunk(
                item,
                lambda stack: average_layers(stack, empty),
            )
        except ValueError as exc:  # also a cancelled All chunks run
            QMessageBox.warning(self, "Average stack", str(exc))
            return
        if not np.isfinite(result.data).any():
            self.notify(f"{item.name} was not averaged: the average would have no values.", 6000)
            return
        layers = self._averaged_layers(item, result)
        self._record_image_operation(
            result,
            item,
            "average_stack",
            **layers,
            **circular_mean_record(item.stack),
        )
        saved = self._save_derived_image(
            result,
            name=f"{item.name}_avg",
            kind="average",
        )
        self.statusBar().showMessage(
            f"Averaged {len(layers['source_layers'])} layer(s) as {saved.name}"
            f"{self._angles_note(item.stack)}{empty.note()}."
        )

    @staticmethod
    def _averaged_layers(item: ExperimentItem, result: ImageStack) -> dict:
        """What the record of an average says of its layers: those with a
        value (of every chunk: all, as others can be empty in each)."""
        layers = list(range(item.stack.n_images))
        if not result.is_4d:
            layers = layers_with_values(np.asarray(item.stack.data), layers)
        labels = layer_labels(item.stack, source_name=item.name)
        return {"source_layers": layers, "source_layer_names": [labels[layer] for layer in layers]}

    @staticmethod
    def _angles_note(stack: ImageStack) -> str:
        """What a status message says of an average of a map of angles."""
        period = period_text(stack)
        return f"; a map of angles: circular means over {period}" if period else ""

    def flip_active_stack(self) -> None:
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, display = context
        assert item.stack is not None
        if item.stack.n_images < 2:
            QMessageBox.information(
                self,
                "Cannot flip stack",
                "The active dataset contains only one image.",
            )
            return
        try:
            # The chunks share one z axis, and the names of the layers: every
            # chunk is turned over, or the others' layers would be mislabelled.
            result = self._per_chunk(
                item,
                lambda stack: reverse_stack(stack, source_name=item.name),
                in_place=True,
                all_chunks=True,
            )
        except ValueError as exc:  # also a cancelled All chunks run
            QMessageBox.warning(self, "Flip stack", str(exc))
            return
        self._record_image_operation(
            result,
            item,
            "flip_stack",
            function_name="reverse_stack",
            source_layers=list(range(item.stack.n_images)),
            result_layers=list(range(item.stack.n_images - 1, -1, -1)),
        )
        self._replace_active_processed_stack(
            item, display, result, layers=list(range(item.stack.n_images - 1, -1, -1))
        )
        self.statusBar().showMessage(
            f"Reversed the layer order of {'every chunk of ' if item.is_4d else ''}{item.name}."
        )

    def rotate_active_axes(self) -> None:
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, display = context
        assert item.stack is not None
        labels = [
            f"{order}  (new X={order[0]}, Y={order[1]}, Z={order[2]})"
            for order in AXIS_PERMUTATIONS
            if order != "XYZ"
        ]
        selected, accepted = QInputDialog.getItem(
            self,
            "Rotate axes",
            "Select which original axis becomes each new axis:",
            labels,
            0,
            False,
        )
        if not accepted:
            return
        permutation = str(selected).split()[0]
        source_axis_metadata = {
            axis: {
                "size": int(item.stack.data_array.sizes[axis]),
                "start": float(item.stack.data_array.coords[axis].values[0]),
                "stop": float(item.stack.data_array.coords[axis].values[-1]),
                "attrs": dict(item.stack.data_array.coords[axis].attrs),
            }
            for axis in ("x", "y", "z")
        }
        # Such a z is counted along the new x or y (image_operations.rotate_axes);
        # the backup and the record keep its values.
        turned_back = permutation[2] != "Z" and not runs_one_way(item.stack.z_coords)
        z_label = item.stack.axis_label("z")
        if turned_back:
            source_axis_metadata["z"]["values"] = item.stack.z_coords.tolist()
        archived_layer_metadata = {
            key: item.stack.data_array.attrs[key]
            for key in (*LAYER_METADATA_KEYS, *PER_LAYER_METADATA_KEYS)
            if key in item.stack.data_array.attrs
        } | recorded_layer_values(item.stack.data_array.attrs, item.stack.n_images)
        try:
            # Every chunk: they share the axes.
            result = self._per_chunk(
                item,
                lambda stack: rotate_axes(stack, permutation),
                in_place=True,
                all_chunks=True,
            )
        except ValueError as exc:  # also a cancelled All chunks run
            QMessageBox.warning(self, "Rotate axes", str(exc))
            return
        z = self._z_counted_by_last_rotation(item.stack, permutation)
        if z is not None and z.size == result.n_images:
            result = ImageStack.from_xarray(
                result.data_array.assign_coords(z=z), name=result.name, source_path=result.source_path
            )
            result.data_array.attrs.pop(COUNTED_Z_METADATA_KEY, None)
        self._record_image_operation(
            result,
            item,
            "rotate_axes",
            function_name="rotate_axes",
            permutation=permutation,
            mapping={
                "new_x": permutation[0].lower(),
                "new_y": permutation[1].lower(),
                "new_z": permutation[2].lower(),
            },
            source_shape=list(item.stack.data.shape),
            result_shape=list(result.data.shape),
            source_axes=source_axis_metadata,
            archived_source_layer_metadata=archived_layer_metadata,
        )
        if turned_back and not self._ensure_processing_backup(item, display):
            return
        # The drawing stays as it is: no backup is made here that would keep
        # it, and the same rotation again puts it back on its features.
        self._forget_axis_looks(item.item_id)
        self._replace_active_processed_stack(item, display, result)
        counted = (
            f"; {z_label} turns back, so {'xy'[permutation.index('Z')]} counts the layers{self._backup_note(item)}"
            if turned_back
            else ""
        )
        self.statusBar().showMessage(
            f"Rotated axes of {item.name} to {permutation}{counted}."
        )

    @staticmethod
    def _z_counted_by_last_rotation(stack: ImageStack, permutation: str) -> xr.DataArray | None:
        """The z axis of the layers that the step before, a rotation of the
        axes too, had to count along x or y (its record has the values), when
        ``permutation`` makes them layers again. None otherwise."""
        last = (history(stack) or [{}])[-1]
        z = (last.get("source_axes") or {}).get("z") or {}
        if last.get("operation") != "rotate_axes" or "values" not in z:
            return None
        if permutation[2] != "XYZ"[str(last["permutation"]).index("Z")]:
            return None
        return xr.DataArray(np.array(z["values"], dtype=np.float64), dims=("z",), attrs=dict(z.get("attrs") or {}))

    def rotate_active_image_from_metadata(self) -> None:
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, display = context
        assert item.stack is not None
        if self._metadata_rotation_can_undo(item):
            self.restore_experiment_backup(item.item_id)
            return
        rotations: list[float] = []

        def rotate(stack: ImageStack) -> ImageStack:
            rotated, angle = rotate_image_from_metadata(stack)
            rotations.append(angle)
            return rotated

        frame = image_frame(item.stack)
        to_lab = False
        try:
            # Nothing to ask without one, or when the chunks of 4D data differ.
            fov_rotation = fov_rotation_from_metadata(item.full_stack)
            # What would be left to the lab after the command: nothing, for
            # an image that lies as the camera took it.
            left = None if frame is None else turn_to_lab(frame.then(fov_rotation, flip_y=True), fov_rotation)
            to_lab = left is not None and not left[1] and abs(left[0]) < NEGLIGIBLE_TURN
            if not to_lab and not self._turn_again(item, left):
                return
            result = self._per_chunk(item, rotate, in_place=True, all_chunks=True)
            applied_rotation = rotations[0]
        except ValueError as exc:
            QMessageBox.warning(
                self,
                "Cannot rotate image from metadata",
                str(exc),
            )
            return
        metadata_rotation = -applied_rotation
        self._record_image_operation(
            result,
            item,
            "rotate_image_from_metadata",
            function_name="rotate_image_from_metadata",
            turned_as_seen=True,
            metadata_key="FoVRot / FOV Rotation",
            metadata_rotation_degrees=metadata_rotation,
            applied_rotation_degrees=applied_rotation,
            vertical_flip=True,
            interpolation=interpolation_for(item.stack),
            source_shape=list(item.stack.data.shape),
            result_shape=list(result.data.shape),
            source_axis_steps={
                "x": float(
                    np.mean(np.diff(item.stack.x_coords))
                    if item.stack.x_coords.size > 1
                    else 1.0
                ),
                "y": float(
                    np.mean(np.diff(item.stack.y_coords))
                    if item.stack.y_coords.size > 1
                    else 1.0
                ),
            },
            result_axis_steps={
                "x": float(
                    np.mean(np.diff(result.x_coords))
                    if result.x_coords.size > 1
                    else 1.0
                ),
                "y": float(
                    np.mean(np.diff(result.y_coords))
                    if result.y_coords.size > 1
                    else 1.0
                ),
            },
        )
        if not self._ensure_processing_backup(item, display):
            return
        # Drawn on the image as it lay (as in app_image_tools.py, Rotate image).
        self._drawing_lost_its_place(item.item_id, result.data_array.attrs)
        note = turned_note(item.stack, result)
        self._replace_active_processed_stack(item, display, result)
        self.statusBar().showMessage(
            f"Turned {item.name} {'to the lab' if to_lab else 'by its FoVRot'}: vertical axis "
            f"flipped, then turned {metadata_rotation:g}° counter-clockwise{f' ({note})' if note else ''}"
            f"{self._marks_off_note(item.item_id)}."
        )

    def _turn_again(self, item: ExperimentItem, left: tuple[float, bool] | None) -> bool:
        """Ask before Rotate by FoVRot turns an image that does not lie as
        the camera took it, so that it would not end in the lab: ``left`` is
        what would be left to it (turn_to_lab), None when the history does
        not say how the image lies."""
        if left is None:
            what, then = f"The history of {item.name} does not say how its images lie.", ""
        elif left[1]:
            # It is on the lab's side now (a stack Fit XMLD map turned, its
            # maps) and would go back to the camera's.
            what, then = f"{item.name} was turned already.", " An image that is in the lab would leave it."
            now = turn_left(item.stack)
            if now is not None and now[0]:  # flipped only
                what = (
                    f"{item.name} was flipped already: only a turn by {round(now[0], 2) + 0.0:g}° is left "
                    "to the lab (Image > Geometry > Rotate Image…)."
                )
                then = " This one would flip it back."
        else:
            missed = f"{round(abs(left[0]), 2) + 0.0:g}"
            what, then = f"{item.name} was rotated before.", f" This one would miss the lab by {missed}°."
        answer = QMessageBox.question(
            self,
            "Turned already",
            f"{what}\n\nRotate by FoVRot is for images as the camera took them."
            f"{then} Turn it anyway?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        return answer == QMessageBox.StandardButton.Yes

    def bin_active_image(self) -> None:
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, _ = context
        assert item.stack is not None
        dialog = BinningDialog(item.stack, self)
        if not run_dialog(dialog):
            return
        factors = dialog.factors()
        try:
            result = self._per_chunk(
                item,
                lambda stack, progress: bin_stack(
                    stack,
                    factors,
                    source_name=item.name,
                    progress=progress,
                ),
                by_layer="Bin image",
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot bin image", str(exc))
            return
        source_shape = tuple(int(value) for value in item.stack.data.shape)
        target_shape = tuple(int(value) for value in result.data.shape)
        period = angle_period(item.stack)  # a map of angles: circular means
        self._record_image_operation(
            result,
            item,
            "image_binning",
            function_name="bin_stack",
            factors={
                "x": factors[2],
                "y": factors[1],
                "z": factors[0],
            },
            source_shape=source_shape,
            target_shape=target_shape,
            # Layers, rows and columns binned (of each chunk: a 4D result
            # has the chunks first).
            trimmed_shape=tuple(
                target_shape[-3:][index] * factors[index]
                for index in range(3)
            ),
            **period_record(period),
        )
        saved = self._save_derived_image(
            result,
            name=f"{item.name}_px",
            kind="binned image",
        )
        angles = (
            f"; a map of angles: circular means over {period_text(item.stack)}"
            if period is not None
            else ""
        )
        numbers = (
            " It is a map of numbers, and the mean of two is that of another thing: bin the image, then make its map."
            if is_numbered_map(item.stack)
            else ""
        )
        self.statusBar().showMessage(
            f"Binned {item.name} as {saved.name} ({target_shape}{angles}).{numbers}"
        )

    def resample_active_image(self) -> None:
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, _ = context
        assert item.stack is not None
        dialog = ResamplingDialog(item.stack, self)
        if not run_dialog(dialog):
            return
        target_shape = dialog.target_shape()
        method = dialog.interpolation_method()
        try:
            result = self._per_chunk(
                item,
                lambda stack, progress: resample_stack(
                    stack,
                    target_shape,
                    method=method,
                    source_name=item.name,
                    progress=progress,
                ),
                by_layer="Resample image",
            )
        except (RuntimeError, ValueError) as exc:
            QMessageBox.warning(self, "Cannot resample image", str(exc))
            return
        self._record_image_operation(
            result,
            item,
            "image_resampling",
            function_name="resample_stack",
            interpolation=interpolation_for(item.stack, method),
            # The method chosen (a map of angles or numbers gets nearest pixels):
            # Repeat Processing repeats it on other datasets.
            requested_interpolation=method,
            source_shape=tuple(
                int(value) for value in item.stack.data.shape
            ),
            target_shape=tuple(int(value) for value in target_shape),
        )
        saved = self._save_derived_image(
            result,
            name=f"{item.name}_resampled",
            kind="resampled image",
        )
        note = nearest_pixels_note(item.stack)
        self.statusBar().showMessage(
            f"Resampled {item.name} as {saved.name} ({target_shape}{f'; {note}' if note else ''})."
        )

    def _selected_single_reference_item(
        self,
        *,
        title: str,
        require_image: bool | None = None,
    ) -> ExperimentItem | None:
        selected = [
            self.experiment.get(item_id)
            for item_id in self.workspace.selected_item_ids()
        ]
        items = [item for item in selected if item is not None]
        if len(items) != 1:
            QMessageBox.information(
                self,
                title,
                "Select exactly one reference dataset in the Data Browser.",
            )
            return None
        item = items[0]
        if require_image is True and item.stack is None:
            QMessageBox.warning(
                self,
                title,
                "The selected reference must be an image dataset.",
            )
            return None
        if require_image is False and item.profile is None and item.stack is None:
            QMessageBox.warning(
                self,
                title,
                "The selected reference must be a line/profile dataset.",
            )
            return None
        return item

    def _divides_by_itself(self, reference: ExperimentItem, item: ExperimentItem, title: str) -> bool:
        """Whether ``item`` would be divided by itself, all ones; says how to
        choose another reference then. (While the Data Browser is closed the
        image in front is the one selected there.)"""
        if reference is not item:
            return False
        QMessageBox.information(
            self,
            title,
            f"{item.name} would be divided by itself. Open the Data Browser "
            "(Window > Data Browser) and select the reference there.",
        )
        return True

    def normalize_active_stack_by_image(self) -> None:
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, _display = context
        reference = self._selected_single_reference_item(
            title="Normalise by image",
            require_image=True,
        )
        if reference is None or self._divides_by_itself(reference, item, "Normalise by image"):
            return
        assert item.stack is not None
        assert reference.stack is not None
        # Read here: the chunks may run in a worker thread.
        reference_for, every_chunk = self._partner_chunks(reference, item)
        percent, left_out = self.processing.leave_out_image.percent(), LeftOut()
        try:
            result = self._per_chunk(
                item,
                lambda stack: normalize_stack_by_image(
                    stack, reference_for(stack), leave_out=percent, left_out=left_out.of(stack)
                ),
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot normalise by image", str(exc))
            return
        self._record_image_operation(
            result,
            item,
            "normalise_by_image",
            function_name="normalize_stack_by_image",
            reference={
                **operand_metadata(
                    reference,
                    data_browser_path=self.experiment.item_path(
                        reference.item_id
                    ),
                ),
                **self._chunks_used(reference, every_chunk),
            },
            **left_out.dark_record(percent),
        )
        saved = self._save_derived_image(
            result,
            name=f"{item.name}_norm_img",
            kind="normalised image stack",
            # With the result selected the next image was divided by it.
            select_id=reference.item_id,
        )
        # (One of the two tells what is dark in the image divided by.)
        dark = left_out.dark_note(percent) or dark_flat_note(reference.stack, reference.name)
        apart = by_number_note(item.stack, reference.stack, (item.name, reference.name), values=True)
        self.statusBar().showMessage(f"Normalised {item.name} by {reference.name} as {saved.name}{dark}.{apart}")

    @staticmethod
    def _values_by_layer(values, axis, reference: ExperimentItem, item: ExperimentItem, what: str) -> np.ndarray:
        """``values`` of a reference curve along ``axis``, one for each layer of
        ``item``: by energy where both have one (match_i0_spectrum). A Z
        profile of this very stack, of an area beside the sample, say, goes by
        layer, though the energies of one of the two were put right since; not
        when the stack was turned round."""
        x, z = np.asarray(axis.values), item.stack.z_coords
        record = stored_analysis_metadata(reference) or {}
        if (
            record.get("analysis_type") == "z_profile"
            and (record.get("source") or {}).get("item_id") == item.item_id
            and np.size(values) == x.size == z.size > 0
            and (x[-1] > x[0]) == (z[-1] > z[0])
        ):
            return np.asarray(values, dtype=np.float64).ravel()
        units, name = (str(axis.attrs.get(key, "")) for key in ("units", "long_name"))
        return match_i0_spectrum(values, x, units, item.stack, what, name=name)

    def _line_normalization_values(
        self,
        reference: ExperimentItem,
        item: ExperimentItem,
    ) -> np.ndarray:
        """The reference's values, one for each layer of ``item``."""
        if reference.profile is not None:
            values = self._profile_values(reference)
            axis = reference.profile.coords.get(reference.profile.dims[0])
        elif reference.stack is not None:
            # Of complex data the part its window shows, as of a curve.
            line = self._values_stack(reference).data_array.squeeze()
            if line.ndim != 1:
                raise ValueError(
                    "Line normalization reference must be a saved profile "
                    "or an image dataset that squeezes to one dimension."
                )
            values = np.asarray(line.values, dtype=np.float64)
            axis = line.coords[line.dims[0]]
        else:
            raise ValueError("The selected reference has no numeric data.")
        if axis is None:
            return values
        units, stack = str(axis.attrs.get("units", "")).strip(), item.stack
        if not ev_in(units):
            # By number: a series over time can begin at another one. A scan of
            # a field or voltage the other way is turned round.
            turned = scanned_oppositely(axis.values, units, stack.z_coords, stack.axis_units("z"))
            return values[layers_turned_round(axis.values, units)] if turned else values
        return self._values_by_layer(values, axis, reference, item, "reference")

    def normalize_active_stack_by_line(self) -> None:
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, _display = context
        reference = self._selected_single_reference_item(
            title="Normalise by line",
            require_image=False,
        )
        if reference is None or self._divides_by_itself(reference, item, "Normalise by line"):
            return
        assert item.stack is not None
        try:
            values = self._line_normalization_values(reference, item)
            result = self._per_chunk(
                item,
                lambda stack: normalize_stack_by_line(stack, values),
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot normalise by line", str(exc))
            return
        reference_metadata = {
            **operand_metadata(reference, data_browser_path=self.experiment.item_path(reference.item_id)),
            "kind": reference.kind,
            "points": int(np.asarray(values).size),
        }
        part = self._shown_part(reference) or self._profile_part(reference)
        if part is not None:
            reference_metadata["complex_part"] = part.record()
        self._record_image_operation(
            result,
            item,
            "normalise_by_line",
            function_name="normalize_stack_by_line",
            reference=reference_metadata,
        )
        saved = self._save_derived_image(
            result,
            name=f"{item.name}_norm_line",
            kind="normalised image stack",
            # As after Normalise by image.
            select_id=reference.item_id,
        )
        self.statusBar().showMessage(
            f"Normalised {item.name} by {reference.name} as {saved.name}."
        )

    def normalize_active_stack_by_stack(self) -> None:
        """Igor athina "Stack with stack": divide the active stack by the
        stack selected in the Data Browser, layer by layer, by one of its
        layers, or by the average of a range of its layers."""
        title = "Normalise by stack"
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, _display = context
        reference = self._selected_single_reference_item(
            title=title,
            require_image=True,
        )
        if reference is None:
            return
        assert item.stack is not None
        assert reference.stack is not None
        text, accepted = QInputDialog.getText(
            self,
            title,
            f"Divide {item.name} by {reference.name} "
            f"({reference.stack.n_images} layer(s)):\n"
            "leave empty for layer by layer,\n"
            "N to use reference layer N,\n"
            "N1-N2 to use the average of layers N1 to N2 (0-based).",
        )
        if not accepted:
            return
        # Read here: the chunks may run in a worker thread.
        reference_for, every_chunk = self._partner_chunks(reference, item)
        empty = EmptyLayers()
        try:
            layers = parse_reference_layers(text, reference.stack.n_images)
            # (By one of its own layers it is a real normalisation.)
            if layers is None and self._divides_by_itself(reference, item, title):
                return
            result = self._per_chunk(
                item,
                lambda stack: normalize_stack_by_stack(
                    stack, reference_for(stack), layers=layers, empty=empty
                ),
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot normalise by stack", str(exc))
            return
        if layers is None:
            used = "layer by layer"
        elif isinstance(layers, tuple):
            used = f"average of layers {layers[0]}-{layers[1]}"
        else:
            used = f"layer {layers}"
        self._record_image_operation(
            result,
            item,
            "normalise_by_stack",
            function_name="normalize_stack_by_stack",
            reference={
                **operand_metadata(
                    reference,
                    data_browser_path=self.experiment.item_path(
                        reference.item_id
                    ),
                ),
                **self._chunks_used(reference, every_chunk),
            },
            reference_layers=(
                None if layers is None
                else list(layers) if isinstance(layers, tuple)
                else int(layers)
            ),
            mode=used,
        )
        saved = self._save_derived_image(
            result,
            name=f"{item.name}_norm_stack",
            kind="normalised image stack",
            # As after Normalise by image.
            select_id=reference.item_id,
        )
        self.statusBar().showMessage(
            f"Normalised {item.name} by {reference.name} ({used}) as "
            f"{saved.name}{empty.note()}{f' in {reference.name}' if empty.note() else ''}."
            f"{by_number_note(item.stack, reference.stack, (item.name, reference.name), layers=layers is None, values=True)}"
        )

    def centre_active_histogram(self) -> None:
        """Igor athina "Center image histogram": subtract from every layer
        the centre of a Gaussian fitted to its histogram, in place (Restore
        from backup undoes it). Useful to make XMCD/XMLD images symmetric
        about zero. Complex data: the part the window shows, into a new
        dataset."""
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, display = context
        assert item.stack is not None
        if self._shown_part(item, display) is not None:
            # The shifts as for real data (none were recorded): filled in
            # while the part runs, recorded after it.
            part_shifts: list = []
            part_unfitted: list = []
            # As below: by chunk index (the shown chunk runs first), one
            # chunk's as a flat list.
            every = item.is_4d and item.all_chunks
            part_by_chunk: dict[int, tuple[list, list]] = {}
            part_two_peaks: list[bool] = []

            def centre_part(stack: ImageStack, progress: Callable[[int, int], None]) -> ImageStack:
                def layer(done: int, total: int) -> None:
                    progress(done, total)
                    part_two_peaks.append(histogram_has_two_peaks(stack.data[done]))

                result, layer_shifts, failed = centre_stack_histograms(stack, progress=layer)
                info = stack.chunk_info
                part_by_chunk[info.index if info is not None else 0] = (
                    list(layer_shifts), list(failed)
                )
                order = sorted(part_by_chunk)
                part_shifts[:] = (
                    [part_by_chunk[i][0] for i in order] if every else list(layer_shifts)
                )
                part_unfitted[:] = (
                    [part_by_chunk[i][1] for i in order] if every else list(failed)
                )
                return result

            self._run_on_shown_part(
                item, display,
                centre_part,
                title="Centre histogram", suffix="centred", kind="processed",
                record="centre_histogram",
                details={
                    "function_name": "centre_stack_histograms",
                    "method": "subtract the centre of a Gaussian fitted to a 256-bin "
                    "histogram of each layer",
                    "shifts": part_shifts,
                    "unfitted_layers": part_unfitted,
                },
                note=lambda: _two_peaks_note(part_two_peaks),
                by_layer=True,
            )
            return
        # Per chunk index: every chunk of 4D data runs the shown one first.
        by_chunk: dict[int, tuple[list[float], list[int]]] = {}
        two_peaks: list[bool] = []
        signed: list[bool] = []  # as an XMC(L)D, not the brightness of an image

        def centre(stack: ImageStack, progress: Callable[[int, int], None]) -> ImageStack:
            def layer(done: int, total: int) -> None:
                progress(done, total)
                two_peaks.append(histogram_has_two_peaks(stack.data[done]))

            result, layer_shifts, failed = centre_stack_histograms(stack, progress=layer)
            info = stack.chunk_info
            by_chunk[info.index if info is not None else 0] = (
                layer_shifts, failed
            )
            signed.append(bool((stack.data < 0).any() and (stack.data > 0).any()))
            return result

        try:
            result = self._per_chunk(item, centre, in_place=True, by_layer="Centre histogram")
        except ValueError as exc:  # also a cancelled run
            QMessageBox.warning(self, "Cannot centre histogram", str(exc))
            return
        shifts = [by_chunk[index][0] for index in sorted(by_chunk)]
        unfitted = [by_chunk[index][1] for index in sorted(by_chunk)]
        single = len(shifts) == 1
        self._record_image_operation(
            result,
            item,
            "centre_histogram",
            function_name="centre_stack_histograms",
            method="subtract the centre of a Gaussian fitted to a 256-bin "
            "histogram of each layer",
            shifts=shifts[0] if single else shifts,
            unfitted_layers=unfitted[0] if single else unfitted,
        )
        if not self._ensure_processing_backup(item, display):
            return
        self._replace_active_processed_stack(item, display, result)
        failed = sum(len(layers) for layers in unfitted)
        if single and len(shifts[0]) == 1:
            message = (
                f"Centred the histogram of {item.name}: subtracted "
                f"{shifts[0][0]:.6g}, the most frequent value{_two_peaks_note(two_peaks)}."
            )
        else:
            message = (
                f"Centred the histograms of {item.name} layer by layer "
                f"(shifts in the History){_two_peaks_note(two_peaks)}."
            )
        if any(signed):
            message += " That need not be zero XMC(L)D."
        if failed:
            message += (
                f" The Gaussian fit failed for {failed} layer(s); those "
                "used their fullest histogram bin (a layer without finite "
                "values stays as it was)."
            )
        self.statusBar().showMessage(message)

    def remove_active_background(self) -> None:
        # Complex data: the part the window shows, into a new dataset.
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, display = context
        assert item.stack is not None
        dialog = BackgroundRemovalDialog(
            self._values_stack(item, display),
            self,
            roi_available=display.viewer.has_roi(),
        )
        if not run_dialog(dialog):
            return

        method = dialog.background_method()
        order = dialog.polynomial_order()
        apply_all = dialog.apply_all_layers()
        use_roi = dialog.use_roi()
        fit_roi_physical = None
        fit_roi_pixel = None
        if use_roi:
            if not display.viewer.has_roi():
                QMessageBox.warning(
                    self,
                    "ROI required",
                    "Draw or enable the rectangular ROI first.",
                )
                return
            fit_roi_physical = display.viewer.get_roi_bounds()
            fit_roi_pixel = item.stack.physical_roi_to_pixel(
                fit_roi_physical
            )
        if (
            method == "drawn_profile"
            and not display.viewer.line_profile_is_defined()
        ):
            self._pending_background_removal = {
                "item_id": item.item_id,
                "order": order,
                "apply_all": apply_all,
                "fit_roi_physical": fit_roi_physical,
                "fit_roi_pixel": fit_roi_pixel,
                "roi_drawn_on": place_of_the_pixels(item.stack) if use_roi else None,
            }
            self.processing.chk_line_roi.setChecked(True)
            display.raise_()
            display.activateWindow()
            QMessageBox.information(
                self,
                "Draw background line",
                "Draw the background line in the active image window. "
                "Background removal will run when the line is finished.",
            )
            return
        self._apply_background_removal(
            item,
            display,
            method=method,
            order=order,
            apply_all=apply_all,
            fit_roi_physical=fit_roi_physical,
            fit_roi_pixel=fit_roi_pixel,
        )

    def _apply_background_removal(
        self,
        item: ExperimentItem,
        display: StackDisplayWindow,
        *,
        method: str,
        order: int,
        apply_all: bool,
        fit_roi_physical=None,
        fit_roi_pixel=None,
    ) -> None:
        assert item.stack is not None
        line_points = None
        line_details = None
        if method == "drawn_profile":
            if not display.viewer.has_line_profile_roi():
                display.viewer.show_line_profile_roi()
            start_physical, end_physical = (
                display.viewer.get_line_profile_points()
            )
            start_pixel, end_pixel = item.stack.physical_line_to_pixel(
                start_physical,
                end_physical,
            )
            line_points = (start_pixel, end_pixel)
            line_details = line_roi_metadata(
                item,
                start_physical,
                end_physical,
                start_pixel,
                end_pixel,
                1,
            )

        layer = display.current_index  # read here: the chunks may run in a worker thread
        # (A line that was drawn, or a rectangle, is where the user wants it.)
        surround = "" if fit_roi_pixel is not None or line_points is not None else self._surround_note(item, display)
        empty = EmptyLayers(item.full_stack.n_chunks if item.all_chunks else 1)

        def run(stack: ImageStack, progress: Callable[[int, int], None]) -> ImageStack:
            return empty.run(
                remove_background,
                stack,
                method=method,
                order=order,
                line_points=line_points,
                apply_all_layers=apply_all,
                current_index=layer,
                fit_roi=fit_roi_pixel,
                progress=progress,
            )

        details = {
            "method": method,
            "polynomial_order": order,
            "apply_to": (
                "all_layers" if apply_all else "current_layer"
            ),
            "current_layer": int(layer),
        }
        if line_details is not None:
            details["line_roi"] = line_details
        if fit_roi_pixel is not None and fit_roi_physical is not None:
            details["fit_roi"] = rectangular_roi_metadata(
                item,
                fit_roi_physical,
                fit_roi_pixel,
            )
        if self._shown_part(item, display) is not None:
            self._run_on_shown_part(
                item, display, run, title="Remove background", suffix="bgr",
                kind="processed", record="remove_background",
                details={"function_name": "remove_background", **details},
                note=lambda: f"{empty.note()}{surround}",
                by_layer=True,
            )
            return
        try:
            result = self._per_chunk(item, run, in_place=True, by_layer="Remove background")
        except ValueError as exc:  # also a cancelled run
            QMessageBox.warning(
                self,
                "Cannot remove background",
                str(exc),
            )
            return
        if not self._ensure_processing_backup(item, display):
            return
        self._record_image_operation(
            result,
            item,
            "remove_background",
            function_name="remove_background",
            **details,
        )
        self._replace_active_processed_stack(item, display, result)
        if method == "drawn_profile":
            display.viewer.clear_line_profile_roi()
            if self._active_stack_display_window is display:
                with signals_blocked(self.processing.chk_line_roi):
                    self.processing.chk_line_roi.setChecked(False)
        self.statusBar().showMessage(
            f"Removed background from {item.name}{empty.note()}{surround}{self._backup_note(item)}."
        )

    def _surround_note(self, item: ExperimentItem, display: StackDisplayWindow) -> str:
        """For the status line of a background taken from the whole image."""
        share = dark_surround(self._values_stack(item, display).data[display.current_index])
        if share < 0.15:
            return ""
        return f"; the dark border ({100 * share:.0f} % of the image) bends it: leave that out if it is outside the field of view"

    def flatten_active_background(self) -> None:
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, display = context
        assert item.stack is not None
        dialog = FlattenBackgroundDialog(self._values_stack(item, display), self)
        if not run_dialog(dialog):
            return
        size = dialog.array_size()
        passes = dialog.pass_count()
        method = dialog.flattening_method()
        kind = dialog.flattening_kind()
        apply_all = dialog.apply_all_layers()

        layer = display.current_index  # read here: it runs in a worker thread
        surround = self._surround_note(item, display)

        def run(stack: ImageStack, progress: Callable[[int, int], None]) -> ImageStack:
            return remove_background_by_flattening(
                stack,
                size=size,
                passes=passes,
                method=method,
                apply_all_layers=apply_all,
                current_index=layer,
                kind=kind,
                progress=progress,
            )

        details = {
            "function_name": "remove_background_by_flattening",
            "method": method,
            "kind": kind,
            "array_size": size,
            "passes": passes,
            "apply_to": "all_layers" if apply_all else "current_layer",
            "current_layer": int(layer),
        }
        if self._shown_part(item, display) is not None:
            self._run_on_shown_part(
                item, display, run, title="Flatten background",
                suffix="flat", kind="processed",
                record="remove_background_by_flattening",
                details=details,
                note=lambda: surround,
                by_layer=True,
            )
            return
        try:
            result = self._per_chunk(item, run, in_place=True, by_layer="Flatten background")
        except ValueError as exc:  # also a cancelled run
            QMessageBox.warning(
                self,
                "Cannot flatten background",
                str(exc),
            )
            return
        if not self._ensure_processing_backup(item, display):
            return
        self._record_image_operation(
            result,
            item,
            "remove_background_by_flattening",
            **details,
        )
        self._replace_active_processed_stack(item, display, result)
        self.statusBar().showMessage(
            f"Flattened background in {item.name}"
            f"{' (divided by it)' if kind == 'multiplicative' else ''}{surround}{self._backup_note(item)}."
        )

    def filter_active_image(self) -> None:
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, display = context
        assert item.stack is not None
        dialog = ImageFilterDialog(self._values_stack(item, display), self)
        if not run_dialog(dialog):
            return
        method = dialog.filter_method()
        size = dialog.matrix_size()
        passes = dialog.pass_count()
        sigma = dialog.sigma()
        apply_all = dialog.apply_all_layers()

        layer = display.current_index  # read here: the chunks may run in a worker thread

        def run(stack: ImageStack, progress: Callable[[int, int], None]) -> ImageStack:
            return apply_image_filter(
                stack,
                method=method,
                size=size,
                passes=passes,
                sigma=sigma,
                apply_all_layers=apply_all,
                current_index=layer,
                progress=progress,
            )

        details = {
            "function_name": "apply_image_filter",
            "method": method,
            "matrix_size": size,
            "passes": passes,
            **({"sigma": sigma} if method in {"bilateral", "unsharp"} else {}),
            "apply_to": "all_layers" if apply_all else "current_layer",
            "current_layer": int(layer),
        }
        if (
            method not in LINEAR_IMAGE_FILTERS
            and self._shown_part(item, display) is not None
        ):
            # Median and bilateral need real values; the linear filters
            # work on complex values (both parts) in place.
            self._run_on_shown_part(
                item, display, run, title=f"{method.capitalize()} filter",
                suffix=method, kind="filtered", record="apply_image_filter",
                details=details,
                by_layer=True,
            )
            return
        try:
            result = self._per_chunk(item, run, in_place=True, by_layer="Filter image")
        except ValueError as exc:  # also a cancelled run
            QMessageBox.warning(self, "Cannot filter image", str(exc))
            return
        if not self._ensure_processing_backup(item, display):
            return
        self._record_image_operation(
            result,
            item,
            "apply_image_filter",
            function_name="apply_image_filter",
            method=method,
            matrix_size=size,
            passes=passes,
            # Only the filters that sigma sets: the Gaussian's width
            # follows from the matrix size.
            **({"sigma": sigma} if method in {"bilateral", "unsharp"} else {}),
            apply_to=(
                "all_layers" if apply_all else "current_layer"
            ),
            current_layer=int(layer),
            **(circular_mean_record(item.stack) if method in AVERAGING_IMAGE_FILTERS else {}),
        )
        angles = self._angles_note(item.stack) if method in AVERAGING_IMAGE_FILTERS else ""
        self._replace_active_processed_stack(item, display, result)
        self.statusBar().showMessage(
            f"Applied {method} filter to {item.name}{angles}{self._backup_note(item)}."
        )

    def threshold_active_image(self) -> None:
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, display = context
        assert item.stack is not None
        dialog = ThresholdDialog(self._values_stack(item, display), self)
        if not run_dialog(dialog):
            return
        method = dialog.threshold_method()
        threshold = dialog.threshold_value()
        polarity = dialog.polarity()
        output = dialog.output_mode()
        apply_all = dialog.apply_all_layers()

        layer = display.current_index  # read here: the chunks may run in a worker thread
        empty = EmptyLayers(item.full_stack.n_chunks if item.all_chunks else 1)
        strays: list[int] = []

        def run(stack: ImageStack, progress: Callable[[int, int], None]) -> ImageStack:
            return empty.run(
                threshold_image_stack,
                stack,
                strays=strays,
                method=method,
                threshold=threshold,
                polarity=polarity,
                output=output,
                apply_all_layers=apply_all,
                current_index=layer,
                progress=progress,
            )

        if self._shown_part(item, display) is not None:
            self._run_on_shown_part(
                item, display, run, title="Threshold", suffix="threshold",
                kind="threshold", record="threshold_image",
                details={
                    "function_name": "threshold_image_stack",
                    "method": method,
                    # The Manual field only for Manual (greyed out, it was
                    # recorded as the threshold of Otsu, Mean, Median).
                    **({"threshold": threshold} if method == "manual" else {}),
                    "polarity": polarity,
                    "output": output,
                    "apply_to": "all_layers" if apply_all else "current_layer",
                    "current_layer": int(layer),
                },
                note=lambda: f"{empty.note()}{strays_note(sum(strays))}",
                by_layer=True,
            )
            return
        try:
            result = self._per_chunk(item, run, in_place=True, by_layer="Threshold image")
        except ValueError as exc:  # also a cancelled run
            QMessageBox.warning(self, "Cannot threshold image", str(exc))
            return
        if not self._ensure_processing_backup(item, display):
            return
        self._record_image_operation(
            result,
            item,
            "threshold_image",
            function_name="threshold_image_stack",
            method=method,
            **({"threshold": threshold} if method == "manual" else {}),
            polarity=polarity,
            output=output,
            apply_to=(
                "all_layers" if apply_all else "current_layer"
            ),
            current_layer=int(layer),
        )
        self._replace_active_processed_stack(item, display, result)
        self.statusBar().showMessage(
            f"Applied {method} threshold to {item.name}{empty.note()}{strays_note(sum(strays))}{self._backup_note(item)}."
        )

    def detect_active_edges(self) -> None:
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, display = context
        assert item.stack is not None
        dialog = EdgeDetectionDialog(self._values_stack(item, display), self)
        if not run_dialog(dialog):
            return
        method = dialog.edge_method()
        size = dialog.matrix_size()
        passes = dialog.pass_count()
        low, high = dialog.thresholds()
        apply_all = dialog.apply_all_layers()

        layer = display.current_index  # read here: the chunks may run in a worker thread

        def run(stack: ImageStack, progress: Callable[[int, int], None]) -> ImageStack:
            return detect_image_edges(
                stack,
                method=method,
                size=size,
                passes=passes,
                threshold_low=low,
                threshold_high=high,
                apply_all_layers=apply_all,
                current_index=layer,
                progress=progress,
            )

        if self._shown_part(item, display) is not None:
            self._run_on_shown_part(
                item, display, run, title="Edge detection", suffix="edges",
                kind="edges", record="detect_image_edges",
                details={
                    "function_name": "detect_image_edges",
                    "method": method,
                    "matrix_size": size,
                    "passes": passes,
                    # Canny's thresholds for Canny only.
                    **({"thresholds": {"low": low, "high": high}} if method == "canny" else {}),
                    "apply_to": "all_layers" if apply_all else "current_layer",
                    "current_layer": int(layer),
                },
                by_layer=True,
            )
            return
        try:
            result = self._per_chunk(item, run, in_place=True, by_layer="Detect edges")
        except ValueError as exc:  # also a cancelled run
            QMessageBox.warning(self, "Cannot detect edges", str(exc))
            return
        if not self._ensure_processing_backup(item, display):
            return
        self._record_image_operation(
            result,
            item,
            "detect_image_edges",
            function_name="detect_image_edges",
            method=method,
            matrix_size=size,
            passes=passes,
            **({"thresholds": {"low": low, "high": high}} if method == "canny" else {}),
            apply_to=(
                "all_layers" if apply_all else "current_layer"
            ),
            current_layer=int(layer),
        )
        self._replace_active_processed_stack(item, display, result)
        self.statusBar().showMessage(
            f"Applied {method} edge detection to {item.name}{self._backup_note(item)}."
        )
