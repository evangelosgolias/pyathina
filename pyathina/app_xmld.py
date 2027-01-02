"""The Data Browser's side of XMLD fitting: turning the selected stack to
the lab and fitting its XMLD map in the background (progress, cancel, the
turned stack and the result saved as maps with how they were made), and
inspecting a saved fit: cursor A on an image of the fit and the Interactive
fit window, which shows the fit of the pixel under the cursor and saves it.
MainWindow takes these methods from :class:`XMLDFitMixin`; the fit itself is
:mod:`pyathina.xmld`, the turn and what the map holds
:mod:`pyathina.xmld_angle`."""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from copy import deepcopy
from dataclasses import replace

import numpy as np
import xarray as xr
from PyQt6.QtWidgets import QInputDialog, QMessageBox, QProgressDialog

from pyathina.analysis import mask_pixel_bounds, source_metadata
from pyathina.angle_histogram import area_selection
from pyathina.experiment import DRAWING_METADATA_KEY, ExperimentItem
from pyathina.formatting import short_number
from pyathina.image_frame import (
    TURN_LEFT_KEY,
    Frame,
    before_turn,
    frame_record,
    image_frame,
    image_frame_record,
    turn_left,
)
from pyathina.image_operations import (
    IMAGE_OPERATIONS_METADATA_KEY,
    XMLD_K2_QUANTITIES,
    append_operation_name,
    interpolation_for,
)
from pyathina.info_cursor import info_cursor_for
from pyathina.models import ImageStack
from pyathina.ui_features import defer_call, keys_wait, run_dialog
from pyathina.window_placement import place_beside
from pyathina.workers import XMLDFitWorker, create_xmld_fit_thread
from pyathina.workspace import XMLDFitDialog
from pyathina.xmld import (
    XMLDFitResult,
    XMLDInteractiveFitWindow,
    compile_fit_function,
    divided_by_light,
    doubts_about_the_waves,
    fixes_a_wave,
    light_in_region,
    parse_constraints,
    wave_significance,
)
from pyathina.xmld_angle import is_wave, signal_at_k2

# The main window's log, not one of this file's own.
logger = logging.getLogger("pyathina.app")


class XMLDFitMixin:
    """The XMLD-fit methods of MainWindow (``self`` is the main window)."""

    def fit_selected_xmld_map(self) -> None:
        if self._xmld_fit_thread is not None:
            QMessageBox.information(
                self,
                "XMLD fit running",
                "Wait for the current XMLD map fit to finish.",
            )
            return
        selected = [
            self.experiment.get(item_id)
            for item_id in self.workspace.selected_item_ids()
        ]
        items = [
            item
            for item in selected
            if item is not None and item.is_image
        ]
        if len(items) != 1:
            QMessageBox.information(
                self,
                "Select one stack",
                "Select exactly one 3D XMLD image stack in the Data Browser.",
            )
            return
        item = items[0]
        assert item.stack is not None
        if self._refuse_complex([item], "XMLD map fit"):
            return
        if item.stack.n_images < 3:
            QMessageBox.warning(
                self,
                "Not enough angles",
                "XMLD map fitting requires at least three stack layers.",
            )
            return
        dialog = XMLDFitDialog(item.stack, self, region=self._drawn_region_of(item))
        if not run_dialog(dialog):
            return
        settings = dialog.settings()
        try:
            _, parameter_names = compile_fit_function(
                settings["fit_function"]
            )
            parse_constraints(settings["constraints"], parameter_names)
        except (SyntaxError, ValueError) as exc:
            QMessageBox.warning(self, "Invalid XMLD fit setup", str(exc))
            return
        if settings.get("angles_degrees") is not None:
            # The dialog's angles: listed one by one, or first and step.
            angles_degrees = np.asarray(
                settings["angles_degrees"], dtype=np.float64
            ).reshape(-1)
        else:
            angles_degrees = (
                settings["first_angle_degrees"]
                + settings["angle_step_degrees"]
                * np.arange(item.stack.n_images, dtype=np.float64)
            )
        if angles_degrees.size != item.stack.n_images or not np.all(
            np.isfinite(angles_degrees)
        ):
            QMessageBox.warning(
                self,
                "Invalid XMLD fit setup",
                f"The fit needs one angle per layer ({item.stack.n_images}).",
            )
            return
        if item.stack.n_images < len(parameter_names):
            QMessageBox.warning(
                self,
                "Too few layers",
                f"This fit function has {len(parameter_names)} parameters and needs as many layers at least: "
                f"{item.name} has {item.stack.n_images}.",
            )
            return
        if is_wave(settings["fit_function"]) and not fixes_a_wave(np.deg2rad(angles_degrees))[0]:
            QMessageBox.warning(
                self,
                "Too few light angles",
                "A direction needs at least three different light angles within "
                "180° (0° and 180° are the same polarization).",
            )
            return
        if settings.get("reference_region_pixel") is not None:
            try:  # on the stack as it is: a turn leaves each layer's light as it was
                settings["reference_light"] = light_in_region(item.stack.data, settings["reference_region_pixel"]).tolist()
            except ValueError as exc:
                QMessageBox.warning(self, "Fit XMLD map", str(exc))
                return
        turn = settings.get("lab_turn")
        self._capture_xmld_fit_source(item, turn)
        self._xmld_fit_settings = {
            **settings,
            "angles_degrees": angles_degrees.tolist(),
            "fit_id": str(uuid.uuid4()),
            "folder_id": self.experiment.current_folder_id,
        }
        # Turned to the lab, or flipped, first: in the background too.
        turn = turn if turn is not None and turn.needed else None
        snapshot = self._xmld_fit_source_snapshot.stack
        self._xmld_fit_worker = XMLDFitWorker(
            snapshot.data,
            np.deg2rad(angles_degrees),
            settings,
            turn=None if turn is None else lambda: turn.apply(snapshot),
        )
        self._xmld_fit_thread = create_xmld_fit_thread(
            self._xmld_fit_worker
        )
        self._xmld_fit_worker.progress.connect(self._on_xmld_fit_progress)
        self._xmld_fit_worker.finished.connect(self._on_xmld_fit_finished)
        self._xmld_fit_worker.failed.connect(self._on_xmld_fit_failed)
        self._xmld_fit_worker.cancelled.connect(self._on_xmld_fit_cancelled)
        self._xmld_fit_worker.finished.connect(self._cleanup_xmld_fit)
        self._xmld_fit_worker.failed.connect(self._cleanup_xmld_fit)
        self._xmld_fit_worker.cancelled.connect(self._cleanup_xmld_fit)
        self._xmld_fit_thread.finished.connect(
            self._xmld_fit_thread.deleteLater
        )
        self._xmld_fit_progress = QProgressDialog(
            "Fitting XMLD map..." if turn is None
            else "Turning the stack to the lab..." if turn.turn_image else "Flipping the stack...",
            "",
            0,
            item.stack.shape2d[0] * item.stack.shape2d[1],
            self,
        )
        self._xmld_fit_progress.setWindowTitle("Fit XMLD Map")
        self._xmld_fit_progress.setCancelButtonText("Abort")
        # Reaching the maximum must not hide the dialog before results arrive.
        self._xmld_fit_progress.setAutoReset(False)
        self._xmld_fit_progress.setAutoClose(False)
        self._xmld_fit_progress.canceled.connect(self.abort_xmld_fit)
        self._xmld_fit_progress.setMinimumDuration(0)
        self._xmld_fit_progress.setValue(0)  # shown, with Abort, during the turn too
        self.processing.btn_fit_xmld.setEnabled(False)
        self._xmld_fit_thread.start()
        self.task_center.update_task(
            "xmld_fit",
            f"XMLD fit: {item.name}",
            0,
            item.stack.shape2d[0] * item.stack.shape2d[1],
        )
        self.statusBar().showMessage(
            f"Fitting XMLD map for {item.name} using "
            f"{settings['num_workers']} worker threads."
        )

    def _drawn_region_of(self, item: ExperimentItem) -> tuple[int, int, int, int] | None:
        """The rectangle drawn on a window of ``item`` (on the one in front
        before the others) as x, y, width and height of its pixels, or None."""
        displays = self._stack_displays_for_item(item.item_id)
        displays.sort(key=lambda display: display is not self._active_stack_display_window)
        for display in displays:
            geometry = area_selection(display.viewer)
            if geometry is None or geometry.get("type") != "rectangle":
                continue
            mask = np.asarray(display.viewer.selection_mask(), dtype=bool)
            if mask.shape == tuple(item.stack.shape2d) and (region := mask_pixel_bounds(mask)) is not None:
                return region
        return None

    def _on_xmld_fit_progress(self, done: int, total: int) -> None:
        source = self.experiment.get(self._xmld_fit_source_id or "")
        self.task_center.update_task(
            "xmld_fit",
            f"XMLD fit: {source.name if source is not None else 'dataset'}",
            done,
            total,
        )
        worker = self._xmld_fit_worker
        if worker is not None and worker.cancel_requested:
            return
        if self._xmld_fit_progress is not None:
            self._xmld_fit_progress.setMaximum(int(total))
            self._xmld_fit_progress.setValue(int(done))
            self._xmld_fit_progress.setLabelText(
                f"Fitting XMLD map: {done}/{total} pixels"
            )

    @staticmethod
    def _xmld_fit_history(item: ExperimentItem) -> list:
        if item.stack is None:
            return []
        history = item.stack.data_array.attrs.get(
            IMAGE_OPERATIONS_METADATA_KEY,
            [],
        )
        if isinstance(history, dict):
            history = [history]
        return list(history) if isinstance(history, (list, tuple)) else []

    @staticmethod
    def _is_xmld_fit_record(operation) -> bool:
        return (
            isinstance(operation, dict)
            and operation.get("operation") == "xmld_map_fit"
            and bool(operation.get("fit_id"))
        )

    @classmethod
    def _xmld_fit_operation(cls, item: ExperimentItem) -> dict | None:
        """The record of the XMLD fit a dataset comes from, else None."""
        for operation in reversed(cls._xmld_fit_history(item)):
            if cls._is_xmld_fit_record(operation):
                return operation
        return None

    @classmethod
    def _is_unchanged_xmld_map(cls, item: ExperimentItem) -> bool:
        """A map as the fit saved it: the fit is its last operation. A
        dataset made from a map (a saved view, a partition) keeps the fit's
        record but adds its own operation after it, and so does a map
        changed since: their values are not the fit's."""
        history = cls._xmld_fit_history(item)
        return bool(history) and cls._is_xmld_fit_record(history[-1])

    def _available_xmld_fits(self) -> dict[str, dict]:
        """The saved fits by fit id: the record, the datasets that come
        from the fit ("items": to tell which fit the user means) and the
        maps as the fit saved them ("maps": where its values are read)."""
        fits: dict[str, dict] = {}
        for item in self.experiment.items():
            operation = self._xmld_fit_operation(item)
            if operation is None:
                continue
            fit_id = str(operation["fit_id"])
            entry = fits.setdefault(
                fit_id,
                {
                    "operation": operation,
                    "items": [],
                    "maps": [],
                },
            )
            entry["items"].append(item)
            if self._is_unchanged_xmld_map(item):
                entry["maps"].append(item)
                # The record as the maps keep it.
                entry["operation"] = operation
        return fits

    def inspect_saved_xmld_fit(self) -> None:
        fits = self._available_xmld_fits()
        if not fits:
            QMessageBox.information(
                self,
                "No XMLD fits",
                "Fit an XMLD map before launching interactive inspection.",
            )
            return
        matching_fit_ids = self._xmld_fits_of(
            fits, set(self.workspace.selected_item_ids())
        )
        active = self._active_stack_display_window
        if not matching_fit_ids and active is not None:
            # Nothing selected of a fit: the image window in front.
            try:
                matching_fit_ids = self._xmld_fits_of(fits, {active.item_id})
            except RuntimeError:  # closed meanwhile
                pass
        if len(matching_fit_ids) == 1:
            fit_id = next(iter(matching_fit_ids))
        else:
            candidate_ids = (
                sorted(matching_fit_ids)
                if matching_fit_ids
                else sorted(fits)
            )
            labels = []
            label_to_fit_id = {}
            sources = [fits[candidate_id]["operation"].get("source") for candidate_id in candidate_ids]
            sources = [source if isinstance(source, dict) else {} for source in sources]
            source_names = self.experiment.list_names(
                (self.experiment.get(str(source.get("item_id", ""))) for source in sources),
                [source.get("name", "XMLD dataset") for source in sources],
            )
            for candidate_id, source_name in zip(candidate_ids, source_names):
                operation = fits[candidate_id]["operation"]
                label = (
                    f"{source_name} | fit {candidate_id[:8]} | "
                    f"{operation.get('fit_function', '')}"
                )
                labels.append(label)
                label_to_fit_id[label] = candidate_id
            selected, accepted = QInputDialog.getItem(
                self,
                "Inspect XMLD fit",
                "Select a fitted XMLD dataset:",
                labels,
                0,
                False,
            )
            if not accepted:
                return
            fit_id = label_to_fit_id[str(selected)]
        try:
            self._open_saved_xmld_fit(fits[fit_id])
        except ValueError as exc:
            QMessageBox.warning(
                self,
                "Cannot inspect XMLD fit",
                str(exc),
            )

    @staticmethod
    def _xmld_fits_of(fits: dict[str, dict], item_ids: set[str]) -> set[str]:
        """The fits whose source (also before it was turned to the lab) or
        maps are among ``item_ids``."""
        matching = set()
        for fit_id, entry in fits.items():
            source_ids = {
                str(source.get("item_id", ""))
                for source in (entry["operation"].get("source"), entry["operation"].get("turned_from"))
                if isinstance(source, dict)
            }
            if source_ids & item_ids or any(
                item.item_id in item_ids for item in entry["items"]
            ):
                matching.add(fit_id)
        return matching

    def _open_saved_xmld_fit(self, fit_entry: dict) -> None:
        operation = fit_entry["operation"]
        source_metadata_value = operation.get("source", {})
        source_id = (
            str(source_metadata_value.get("item_id", ""))
            if isinstance(source_metadata_value, dict)
            else ""
        )
        source = shown = self.experiment.get(source_id)
        chunks = operation.get("chunks")
        if (
            source is not None and source.is_4d and isinstance(chunks, (list, tuple)) and len(chunks) == 1
            and 0 <= int(chunks[0]) < source.full_stack.n_chunks and int(chunks[0]) != source.current_chunk
        ):
            # The chunk that was fitted, whichever is shown now.
            source = replace(source, stack=source.full_stack.chunk(int(chunks[0])), original_stack=None)
        expected = (source_metadata_value.get("snapshot_fingerprint")
                    if isinstance(source_metadata_value, dict) else None)
        if (expected and source is not None and source.stack is not None
                and expected != self._xmld_source_fingerprint(source.stack)):
            raise ValueError("The source data or calibration changed after this fit. Restore the fitted source before inspecting it.")
        if source is None or source.stack is None:
            raise ValueError(
                "The source angular stack is no longer in this experiment."
            )
        parameter_names = tuple(
            str(name) for name in operation.get("parameter_names", [])
        )
        if not parameter_names:
            raise ValueError("The saved fit has no parameter metadata.")
        output_by_quantity = {
            str(
                self._xmld_fit_operation(item).get("output_quantity", "")
            ): item
            for item in fit_entry["maps"]
        }
        k2_item = next(
            (output_by_quantity[name] for name in XMLD_K2_QUANTITIES if name in output_by_quantity),
            None,
        )
        parameter_maps = []
        labels = {
            "K0": "XMLD offset",
            "K1": "XMLD amplitude",
        }
        for parameter_name in parameter_names:
            item = (
                k2_item
                if parameter_name == "K2"
                else output_by_quantity.get(labels.get(parameter_name, parameter_name))
            )
            if item is None or item.stack is None:
                raise ValueError(
                    f"The saved {parameter_name} coefficient map is missing, "
                    "or it was changed after the fit."
                )
            values = np.asarray(item.stack.data[0], dtype=np.float64)
            if parameter_name == "K2":
                values = np.deg2rad(values)
            parameter_maps.append(values)
        chi_square_item = output_by_quantity.get("XMLD fit chi-square")
        success_item = output_by_quantity.get("XMLD fit success")
        if (
            chi_square_item is None
            or chi_square_item.stack is None
            or success_item is None
            or success_item.stack is None
        ):
            raise ValueError(
                "The saved fit quality maps are missing, or they were "
                "changed after the fit."
            )
        success = np.asarray(success_item.stack.data[0]) > 0.5
        result = XMLDFitResult(
            coefficients=np.stack(parameter_maps),
            chi_square=np.asarray(
                chi_square_item.stack.data[0],
                dtype=np.float64,
            ),
            success=success,
            parameter_names=parameter_names,
            # A pixel left out (NaN in the map) is no error.
            error_count=int(np.count_nonzero(np.asarray(success_item.stack.data[0]) <= 0.5)),
        )
        angles = np.deg2rad(
            np.asarray(operation.get("angles_degrees", []), dtype=np.float64)
        )
        if angles.size != source.stack.n_images:
            raise ValueError(
                "The saved angle axis does not match the source stack."
            )
        maps = list(output_by_quantity.values())
        display = self._xmld_fit_display(
            source,
            fit_entry["items"],
            k2_item or maps[0],
            on_source=source is shown,
        )
        light = operation.get("reference_light")
        if light is not None:  # the window shows the points as they were fitted
            array = source.stack.data_array.copy(data=divided_by_light(source.stack.data, light))
            array.attrs["units"] = ""  # a share of the light, no counts
            source = replace(
                source, stack=ImageStack.from_xarray(array, name=source.stack.name), original_stack=None
            )
        self._start_interactive_xmld_fit(
            display, source, result, angles, operation, maps
        )

    def _xmld_fit_display(
        self,
        source: ExperimentItem,
        fit_items: list[ExperimentItem],
        k2_item: ExperimentItem,
        *,
        on_source: bool = True,
    ):
        """The image window cursor A goes on: the active one when it shows
        the fitted stack or a dataset that comes from the fit and lies as
        that does (the cursor finds the pixel by its x and y: on a map
        turned or given another scale since, that of another place), else a
        window of the fit's angle (or phase) map, opened when none is open.
        Not ``on_source``: its window shows another chunk of 4D data."""
        fitted = image_frame(source.stack)

        def lies_the_same_way(item: ExperimentItem) -> bool:
            frame = image_frame(item.stack)
            return self._is_unchanged_xmld_map(item) or (
                frame is not None and fitted is not None and frame.agrees(fitted)
                and self._has_xy_of_fit(item, source.stack)
            )

        fit_ids = {item.item_id for item in fit_items if lies_the_same_way(item)}
        fit_ids |= {source.item_id} if on_source else set()
        active = self._active_stack_display_window
        try:
            if (
                active is not None
                and active.isVisible()
                and active.item_id in fit_ids
            ):
                return active
        except RuntimeError:  # closed meanwhile
            pass
        displays = self._stack_displays_for_item(k2_item.item_id)
        if displays:
            return displays[0]
        return self.display_experiment_item(k2_item.item_id)

    @classmethod
    def _has_xy_of_fit(cls, item: ExperimentItem, fitted: ImageStack, is_record=None) -> bool:
        """Whether the pixels of ``item``, which comes from a fit, still have
        the x and y they had in the ``fitted`` stack: a part of it does, a
        copy given another scale (µm for pixels) does not. ``is_record``: what
        tells the record of the fit (by default of an XMLD fit)."""
        history = cls._xmld_fit_history(item)
        fits = [index for index, step in enumerate(history) if (is_record or cls._is_xmld_fit_record)(step)]
        since = history[fits[-1] + 1 :] if fits else []
        if any(isinstance(step, dict) and step.get("operation") == "set_dataset_scaling" for step in since):
            return False
        for axis in ("x", "y"):
            values, edges = item.stack.data_array.coords[axis].values, fitted.axis_edges(axis)
            if item.stack.axis_units(axis) != fitted.axis_units(axis):
                return False
            if values.min() < edges.min() or values.max() > edges.max():
                return False
        return True

    def _start_interactive_xmld_fit(
        self,
        display,
        source: ExperimentItem,
        result: XMLDFitResult,
        angles: np.ndarray,
        operation: dict,
        map_items: list[ExperimentItem],
    ) -> None:
        """Cursor A on ``display`` and the Interactive fit window, which
        shows the fit of the pixel under the cursor. Closing the window
        removes the cursor; removing the cursor closes the window, and so
        does closing the image window."""
        fit_id = str(operation.get("fit_id", ""))
        for existing in list(self.xmld_fit_windows):
            if existing.display is not display:
                continue
            if existing.fit_id == fit_id:  # already open: to the front
                existing.raise_()
                display.raise_()
                display.activateWindow()
                return
            existing.close()
        cursor = info_cursor_for(display)
        window = XMLDInteractiveFitWindow(
            source.stack,
            result,
            angles,
            str(operation.get("fit_function", "")),
            source_name=source.name,
            parent=self,
        )
        window.display = display
        window.fit_id = fit_id
        window.source_item_id = source.item_id
        window.fit_operation = deepcopy(operation)
        window.map_item_ids = [item.item_id for item in map_items]
        # The image under the cursor: its x and y are the fitted stack's.
        first_shown = checked = display.stack
        places = [np.arange(size) for size in first_shown.shape2d]  # of the image's rows and columns

        def follow() -> None:
            nonlocal checked, places
            values = cursor.values()
            if "x" not in values:
                return
            shown = display.stack
            if shown is not checked:
                if self._was_turned(first_shown, shown):
                    # What is under the cursor lies elsewhere on the stack.
                    self.statusBar().showMessage("Interactive fit closed: its image was turned.")
                    defer_call(window, window.close)
                    return
                # Given another scale or cut meanwhile: which pixels these are.
                now_at = self._places_in_first(first_shown, checked, shown, places)
                if now_at is None:
                    self.statusBar().showMessage("Interactive fit closed: its image was changed.")
                    defer_call(window, window.close)
                    return
                checked, places = shown, now_at
            x = first_shown.x_coords[places[1][int(values["column"])]]
            y = first_shown.y_coords[places[0][int(values["row"])]]
            fitted = self.experiment.get(window.source_item_id)
            if fitted is not None and fitted.name != window.source_name:
                window.set_source_name(fitted.name)
            # In the stack as it was fitted: cropped or rescaled since, it
            # has other pixels there.
            window.show_pixel(
                window.source.coord_to_nearest_index("y", y),
                window.source.coord_to_nearest_index("x", x),
            )

        window.connections = [
            (cursor.changed, cursor.changed.connect(follow)),
            (cursor.hidden, cursor.hidden.connect(window.close)),
            (
                display.closed,
                display.closed.connect(lambda *_args: window.close()),
            ),
        ]
        window.closed.connect(self._xmld_fit_window_closed)
        window.save_requested.connect(self.save_xmld_pixel_fit)
        self.xmld_fit_windows.append(window)
        cursor.show()
        follow()  # a cursor shown before does not refresh on show()
        place_beside(window, display)
        window.show()
        window.raise_()
        # The image keeps the keys: the arrow keys move the cursor.
        display.raise_()
        display.activateWindow()
        self.statusBar().showMessage(
            f"Interactive fit of {source.name}: move cursor A on the image."
        )

    def _xmld_fit_window_closed(self, window) -> None:
        """The Interactive fit window closed."""
        self._stop_following_cursor(window, self.xmld_fit_windows)

    @staticmethod
    def _stop_following_cursor(window, windows: list) -> None:
        """A window with the fit of the pixel under cursor A closed: it stops
        following the cursor, and the cursor goes."""
        for signal, connection in getattr(window, "connections", []):
            try:
                signal.disconnect(connection)
            except (TypeError, RuntimeError):  # gone with its window
                pass
        window.connections = []
        if window in windows:
            windows.remove(window)
        cursor = getattr(window.display, "_info_cursor", None)
        try:
            if cursor is not None and cursor.is_shown():
                cursor.hide()
        except RuntimeError:  # the image window is gone
            pass

    def save_xmld_pixel_fit(self, window) -> None:
        """Interactive fit > Save: the pixel's measured points and the
        fitted curve, as two 1D datasets in the current data folder. Both
        record where the fit comes from (the fitted stack and the fit's
        maps), the fit's settings, the pixel, and its coefficients,
        chi-square and success."""
        if window.row is None:
            return
        fit = window.pixel_fit()
        operation = window.fit_operation
        source = self.experiment.get(window.source_item_id)
        source_record = (
            source_metadata(
                source,
                data_browser_path=self.experiment.item_path(source.item_id),
            )
            if source is not None and source.stack is not None
            else deepcopy(operation.get("source", {}))
        )
        if isinstance(source_record, dict):
            # The fitted stack's own attributes are not needed here.
            source_record.pop("snapshot_attrs", None)
        source_name = source.name if source is not None else window.source_name
        coefficients = dict(fit["coefficients"])
        stack = window.source
        record = {
            "operation": "xmld_pixel_fit",
            "function": "inspect_xmld_fit",
            "source": source_record,
            # Where the fit comes from, as History shows it.
            "fitted_dataset": str(
                source_record.get("data_browser_path", source_name)
                if isinstance(source_record, dict)
                else source_name
            ),
            "fit_id": window.fit_id,
            "fit_maps": [
                self.experiment.item_path(item_id)
                for item_id in window.map_item_ids
                if self.experiment.get(item_id) is not None
            ],
            "fit_function": str(operation.get("fit_function", "")),
            "constraints": str(operation.get("constraints", "")),
            "angles_degrees": [float(value) for value in fit["angles_degrees"]],
            # What the fit's record keeps beside these (the rotation only
            # fits of athina until 1.33, the chunk those of 4D data, the light
            # those divided by the mean of a region).
            **{
                key: operation[key]
                for key in (
                    "signal_at_angle", "fov_rotation_degrees", "chunks",
                    "reference_region_pixel", "reference_light",
                )
                if key in operation
            },
            "pixel": {
                "p": int(fit["column"]),
                "q": int(fit["row"]),
                "x": float(fit["x"]),
                "y": float(fit["y"]),
                "x_units": str(stack.axis_units("x") or ""),
                "y_units": str(stack.axis_units("y") or ""),
            },
            # As the fit function uses them: x and K2 in radians.
            "coefficients": coefficients,
            "chi_square": float(fit["chi_square"]),
            "fit_success": bool(fit["success"]),
            # (without that of an angle that could be any)
            **({"coefficient_errors": known} if (known := {
                name: error for name, error in fit["errors"].items() if np.isfinite(error)
            }) else {}),
        }
        if "K2" in coefficients:
            record["K2_degrees"] = float(np.rad2deg(coefficients["K2"]))
        units = str(stack.data_array.attrs.get("units", "") or "")
        base = f"{source_name}_p{fit['column']}_q{fit['row']}"
        saved = []
        with self.one_browser_refresh():
            for suffix, kind, what, angles_degrees, values in (
                (
                    "data",
                    "xmld pixel data",
                    "measured points",
                    fit["angles_degrees"],
                    fit["signal"],
                ),
                (
                    "fit",
                    "xmld pixel fit",
                    "fitted curve",
                    fit["fit_angles_degrees"],
                    fit["fit_values"],
                ),
            ):
                if not np.isfinite(values).any():
                    continue  # an empty corner, or nothing was fitted there
                attrs = append_operation_name(
                    {"quantity": f"XMLD {what}", "units": units},
                    "inspect_xmld_fit",
                )
                attrs[IMAGE_OPERATIONS_METADATA_KEY] = [
                    {**deepcopy(record), "saved": what}
                ]
                profile = xr.DataArray(
                    np.asarray(values, dtype=np.float64),
                    dims=("angle",),
                    coords={
                        "angle": xr.DataArray(
                            np.asarray(angles_degrees, dtype=np.float64),
                            dims=("angle",),
                            attrs={"long_name": "angle", "units": "deg"},
                        )
                    },
                    attrs=attrs,
                    name="intensity",
                )
                saved.append(
                    self._save_line_analysis(
                        profile, name=f"{base}_{suffix}", kind=kind
                    )
                )
        if not saved:
            self.statusBar().showMessage("Nothing to save: this pixel has no values.")
            return
        folder = self.experiment.folder_path(saved[0].parent_id)
        self.statusBar().showMessage(
            f"Saved {' and '.join(item.name for item in saved)} in {folder}."
        )

    @staticmethod
    def _xmld_source_fingerprint(stack: ImageStack) -> str:
        digest = hashlib.sha256()
        for array in (stack.data, stack.z_coords, stack.y_coords, stack.x_coords):
            values = np.ascontiguousarray(array)
            digest.update(str((values.shape, values.dtype.str)).encode())
            digest.update(values.view(np.uint8))
        for axis in ("z", "y", "x"):
            digest.update(json.dumps(dict(stack.data_array.coords[axis].attrs),
                                     sort_keys=True, default=str).encode())
        return digest.hexdigest()

    def _capture_xmld_fit_source(self, item: ExperimentItem, turn=None, *, copy: bool = True) -> None:
        """Keep the stack being fitted as it is now (``copy``: its values
        too, which may change during the fit). ``turn``: the dialog's."""
        self._xmld_fit_source_id = item.item_id
        self._xmld_fit_experiment = self.experiment
        # Of 4D data the snapshot is one chunk: the records say which.
        self._xmld_fit_chunk = {"chunks": [int(item.current_chunk)]} if item.is_4d else {}
        self._xmld_fit_source_snapshot = replace(
            item, stack=item.stack.copy(deep=True) if copy else item.stack, original_stack=None,
        )
        self._xmld_fit_source_record = source_metadata(
            item, data_browser_path=self.experiment.item_path(item.item_id),
        )
        self._xmld_fit_source_record["snapshot_attrs"] = deepcopy(dict(item.stack.data_array.attrs))
        # The user said in the dialog how the stack gets to the lab, or that
        # it is there: so do the maps lie. Where the stack's history says that
        # it is not, it is not known how they do.
        if turn is not None and turn.left:  # left out: the wheel and arrows make up for it
            frame = before_turn(turn.left)
        else:
            frame = Frame("lab") if turn_left(item.stack) in (None, (0.0, False)) else None
        self._xmld_fit_source_record.update(image_frame_record(item.stack))
        self._xmld_fit_source_record.update(frame_record(frame))
        self._xmld_fit_source_record["snapshot_fingerprint"] = self._xmld_source_fingerprint(self._xmld_fit_source_snapshot.stack)

    @keys_wait()
    def _on_xmld_fit_finished(self, result) -> None:
        try:
            self._save_xmld_fit(result)
        except Exception as exc:  # no memory for a map; the task stayed "running"
            logger.exception("Saving the maps of an XMLD fit failed")
            self._mark_experiment_dirty("xmld_map_fit")  # some of them may be there
            self._refresh_browser()
            self._on_xmld_fit_failed(
                f"Not all maps of the fit could be saved:\n{str(exc) or type(exc).__name__}"
            )

    def _save_xmld_fit(self, result) -> None:
        source = self._xmld_fit_source_snapshot
        if (self.experiment is not self._xmld_fit_experiment
                or self.experiment.get(self._xmld_fit_source_id or "") is None
                or source is None or source.stack is None):
            self._on_xmld_fit_failed(
                "The source XMLD stack was removed before fitting finished."
            )
            return
        settings = dict(self._xmld_fit_settings)
        settings["folder_id"] = self._folder_of_start(settings.get("folder_id"))
        turned = getattr(self._xmld_fit_worker, "turned_stack", None)
        if turned is not None:
            source = self._save_lab_stack(source, turned, settings["lab_turn"], settings["folder_id"])
        # K2 is the light's angle with the largest or the smallest signal
        # when the formula says so; else it is a phase, and named so.
        signal = signal_at_k2(settings["fit_function"], settings["constraints"])
        light, fitted_data = settings.get("reference_light"), source.stack.data
        if light is not None:
            fitted_data = divided_by_light(fitted_data, light)
        doubts = settings["doubts"] = doubts_about_the_waves(
            fitted_data, np.deg2rad(settings["angles_degrees"]), result, settings["fit_function"]
        )
        # The offset and the size of a wave are in the unit of its values; those
        # divided by the light have none, and of another formula only its
        # writer knows them.
        of_values = str(source.stack.data_array.attrs.get("units", "") or "")
        if light is not None or not is_wave(settings["fit_function"]):
            of_values = ""
        output_items = []
        for index, parameter_name in enumerate(result.parameter_names):
            values = np.asarray(result.coefficients[index])
            label = parameter_name
            units = of_values if parameter_name in ("K0", "K1") else ""
            suffix = parameter_name.casefold()
            if parameter_name == "K0":
                label, suffix = "XMLD offset", "xmld_offset"
            elif parameter_name == "K1":
                label, suffix = "XMLD amplitude", "xmld_amplitude"
            elif parameter_name == "K2":
                values = np.rad2deg(values)
                units = "deg"
                label, suffix = (
                    ("XMLD angle", "xmld_angle") if signal else ("XMLD phase", "xmld_phase")
                )
            output_items.append(
                self._save_xmld_fit_map(
                    source,
                    values,
                    name=f"{source.name}_{suffix}",
                    kind="xmld fit map",
                    quantity=label,
                    units=units,
                    result=result,
                    settings=settings,
                    signal=signal,
                )
            )
        output_items.append(
            self._save_xmld_fit_map(
                source,
                result.chi_square,
                name=f"{source.name}_xmld_chisq",
                kind="xmld fit quality",
                quantity="XMLD fit chi-square",
                units="",
                result=result,
                settings=settings,
                signal=signal,
            )
        )
        output_items.append(
            self._save_xmld_fit_map(
                source,
                (
                    result.success.astype(np.float64)
                    if result.left_out is None
                    else np.where(result.left_out, np.nan, result.success)
                ),
                name=f"{source.name}_xmld_success",
                kind="xmld fit quality",
                quantity="XMLD fit success",
                units="boolean",
                result=result,
                settings=settings,
                signal=signal,
            )
        )
        notes = []
        if settings.get("save_significance"):
            significance = wave_significance(
                fitted_data, np.deg2rad(settings["angles_degrees"]), result, settings["fit_function"]
            )
            if significance is None:
                notes.append(
                    "no significance: the function is no wave" if not is_wave(settings["fit_function"])
                    else "no significance with 3 angles" if source.stack.n_images == 3
                    else "no significance: no pixel with a value at 4 angles"
                )
        else:
            significance = None
        if significance is not None:
            output_items.append(
                self._save_xmld_fit_map(
                    source, significance, name=f"{source.name}_xmld_significance", kind="xmld fit quality",
                    quantity="XMLD significance", units="%", result=result, settings=settings, signal=signal,
                )
            )
        self._mark_experiment_dirty("xmld_map_fit")
        self._refresh_browser(select_id=output_items[0].item_id)
        self.task_center.update_task(
            "xmld_fit",
            f"XMLD fit: {source.name}",
            1,
            1,
            state="finished",
        )
        if result.left_out_count:
            notes.append(f"{result.left_out_count} pixels with nothing to fit left out")
        if result.error_count:
            notes.append(f"{result.error_count} pixels could not be fitted")
        self.notify(
            f"XMLD fit finished for {source.name}"
            + (f" ({', '.join(notes)})" if notes else "")
            + ". Use Inspect XMLD fit to explore it."
        )
        said = []
        if shared := doubts.get("shared_wave"):
            said.append(
                f"all pixels share a wave of {short_number(shared['amplitude'])} at {shared['angle_degrees']:.0f}° "
                f"(median amplitude {short_number(shared['median_amplitude'])}), from the sample as a whole"
                + (" or from light that changed between the images" if light is None
                   else " or from a magnetic signal in the reference region")
            )
        if doubts.get("mostly_noise"):
            said.append("half of the pixels show no more than noise, bin the stack before the fit")
        if light is not None:  # after the doubts: the status bar cuts the end of a long line
            change = 100.0 * float((np.nanmax(light) - np.nanmin(light)) / np.nanmean(light))
            change = "less than 0.01" if change < 0.01 else f"{change:.2g}" if change < 99.5 else f"{change:.0f}"
            said.append(f"the light in the reference region changed by {change} %, divided out")
        if said:  # not as a toast: so long a one would widen the window
            self.statusBar().showMessage(f"XMLD fit of {source.name}: {'; '.join([*notes, *said])}.")

    def _save_lab_stack(
        self, source: ExperimentItem, turned: ImageStack, turn, folder_id: str | None = None
    ) -> ExperimentItem:
        """Save the stack turned to the lab for the fit as
        ``<stack>_lab``, or only flipped as ``<stack>_flipped``, which the
        fit's maps then come from: they share its pixels, so Inspect XMLD fit
        finds its points there. The one an earlier fit saved is taken when it
        is the same. Returns it as the fitted source."""
        self._xmld_fit_settings["turned_from"] = {
            "item_id": source.item_id,
            "name": source.name,
        }
        # The color wheel of the camera's image is none of this one's.
        attrs = turned.data_array.attrs
        if isinstance(attrs.get(DRAWING_METADATA_KEY), (list, tuple)):
            attrs[DRAWING_METADATA_KEY] = [
                record for record in attrs[DRAWING_METADATA_KEY]
                if not (isinstance(record, dict) and record.get("kind") == "colorwheel")
            ]
        saved = self._same_lab_stack(source, turned, turn)
        if saved is not None:
            self._capture_xmld_fit_source(saved, turn, copy=False)
            return self._xmld_fit_source_snapshot
        self._record_image_operation(
            turned,
            source,
            "rotate_image",
            function_name="rotate_stack",
            made_for=turn.made_for,
            **turn.record(),
            **self._xmld_fit_chunk,
            # A flip moves whole rows or columns: every value stays itself.
            **({} if turn.left else {"interpolation": interpolation_for(source.stack), "outside_value": "NaN"}),
            source_shape=list(source.stack.data.shape),
            result_shape=list(turned.data.shape),
        )
        saved = self._save_derived_image(
            turned, name=f"{source.name}{turn.suffix}", kind="flipped image" if turn.left else "rotated image",
            parent_id=folder_id,
        )
        self._capture_xmld_fit_source(saved, turn, copy=False)
        return self._xmld_fit_source_snapshot

    def _same_lab_stack(self, source: ExperimentItem, turned: ImageStack, turn) -> ExperimentItem | None:
        """The ``<stack>_lab`` (or ``_flipped``) of an earlier fit that holds
        the very values of ``turned``, as its last operation left them; else
        None."""
        for item in self.experiment.items():
            history = self._xmld_fit_history(item)
            last = history[-1] if history else None
            if (
                not isinstance(last, dict)
                or last.get("made_for") != turn.made_for
                or (last.get("source") or {}).get("item_id") != source.item_id
                or any(last.get(key) != value for key, value in turn.record().items())
                or item.kind == "backup"
            ):
                continue
            if all(
                dict(item.stack.data_array.coords[axis].attrs) == dict(turned.data_array.coords[axis].attrs)
                and np.array_equal(item.stack.data_array.coords[axis], turned.data_array.coords[axis])
                for axis in ("z", "y", "x")
            ) and np.array_equal(item.stack.data, turned.data, equal_nan=True):
                return item
        return None

    def _save_xmld_fit_map(
        self,
        source: ExperimentItem,
        values: np.ndarray,
        *,
        name: str,
        kind: str,
        quantity: str,
        units: str,
        result,
        settings: dict,
        signal: str = "",
    ) -> ExperimentItem:
        assert source.stack is not None
        turn = settings.get("lab_turn")
        data_array = xr.DataArray(
            np.asarray(values, dtype=np.float64)[np.newaxis, :, :],
            dims=("z", "y", "x"),
            coords={
                "z": xr.DataArray(
                    [0.0],
                    dims=("z",),
                    attrs={"long_name": "layer", "units": "index"},
                ),
                "y": source.stack.data_array.coords["y"].copy(deep=True),
                "x": source.stack.data_array.coords["x"].copy(deep=True),
            },
            attrs={
                "quantity": quantity,
                "units": units,
            },
            name=quantity,
        )
        stack = ImageStack.from_xarray(
            data_array,
            name=name,
            source_path=source.stack.source_path,
        )
        self._record_image_operation(
            stack,
            source,
            "xmld_map_fit",
            function_name="fit_xmld_map",
            fit_id=settings["fit_id"],
            fit_function=settings["fit_function"],
            constraints=settings["constraints"],
            **({"signal_at_angle": signal} if signal else {}),
            first_angle_degrees=settings["first_angle_degrees"],
            angle_step_degrees=settings["angle_step_degrees"],
            angles_degrees=settings["angles_degrees"],
            angle_list=bool(settings.get("angle_list", False)),
            num_workers=settings["num_workers"],
            parameter_names=list(result.parameter_names),
            output_quantity=quantity,
            output_units=units,
            fit_error_count=result.error_count,
            left_out_pixel_count=result.left_out_count,
            closed_form_pixel_count=result.closed_form_pixels,
            **settings.get("doubts", {}),
            **({
                "reference_region_pixel": list(settings["reference_region_pixel"]),
                "reference_light": list(settings["reference_light"]),
            } if settings.get("reference_light") is not None else {}),
            source_shape=list(source.stack.data.shape),
            **self._xmld_fit_chunk,
            # The turn the image did not get: the wheel and arrows have it.
            **({TURN_LEFT_KEY: turn.left} if turn is not None and turn.left else {}),
            # The stack turned to the lab, or flipped, for this fit, when it was.
            **(
                {"turned_from": deepcopy(self._xmld_fit_settings["turned_from"])}
                if "turned_from" in self._xmld_fit_settings
                else {}
            ),
            source_record=self._xmld_fit_source_record,
        )
        return self._save_derived_image(
            stack, name=name, kind=kind, parent_id=settings.get("folder_id")
        )

    @keys_wait()
    def _on_xmld_fit_failed(self, message: str) -> None:
        self.task_center.update_task(
            "xmld_fit",
            "XMLD fit",
            0,
            1,
            state="failed",
        )
        QMessageBox.critical(self, "XMLD fit error", str(message))
        self.statusBar().showMessage("XMLD map fitting failed.")

    def abort_xmld_fit(self) -> None:
        """Ask a running XMLD map fit to stop; no maps are saved."""
        worker = self._xmld_fit_worker
        if worker is None or worker.cancel_requested:
            return
        worker.cancel()
        if self._xmld_fit_progress is not None:
            # QProgressDialog hides itself on cancel; keep it visible while
            # the worker winds down.
            self._xmld_fit_progress.show()
            self._xmld_fit_progress.setLabelText("Aborting XMLD fit...")
        self.statusBar().showMessage("Aborting XMLD map fitting...")

    def _on_xmld_fit_cancelled(self) -> None:
        self.task_center.update_task(
            "xmld_fit",
            "XMLD fit aborted",
            0,
            1,
            state="cancelled",
        )
        self.statusBar().showMessage(
            "XMLD map fitting aborted; no maps were created."
        )

    def _cleanup_xmld_fit(self, *_args) -> None:
        # First: a fit that counts as running keeps athina from being quit.
        if self._xmld_fit_thread is not None:
            self._xmld_fit_thread.quit()
            self._xmld_fit_thread.wait()
            self._xmld_fit_thread = None
        if self._xmld_fit_progress is not None:
            # Closing a QProgressDialog emits canceled(); that must not be
            # mistaken for the user pressing Abort.
            self._xmld_fit_progress.canceled.disconnect(self.abort_xmld_fit)
            self._xmld_fit_progress.close()
            self._xmld_fit_progress.deleteLater()
            self._xmld_fit_progress = None
        self.processing.btn_fit_xmld.setEnabled(True)
        self._xmld_fit_worker = None
        self._xmld_fit_source_id = None
        self._xmld_fit_source_snapshot = None
        self._xmld_fit_experiment = None
        self._xmld_fit_source_record = None
        self._xmld_fit_settings = {}

    def _init_xmld_fit(self) -> None:
        """No XMLD fit running and no Interactive fit window."""
        self._xmld_fit_thread = None
        self._xmld_fit_worker = None
        self._xmld_fit_source_id: str | None = None
        self._xmld_fit_source_snapshot = None
        self._xmld_fit_experiment = None
        self._xmld_fit_source_record = None
        self._xmld_fit_settings: dict = {}
        self._xmld_fit_chunk: dict = {}
        self._xmld_fit_progress: QProgressDialog | None = None
        self.xmld_fit_windows: list[XMLDInteractiveFitWindow] = []
