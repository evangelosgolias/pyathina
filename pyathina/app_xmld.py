"""The Data Browser's side of XMLD fitting: fitting the selected stack's
XMLD map in the background (progress, cancel, the result saved as maps with
how they were made), and inspecting a saved fit: cursor A on an image of the
fit and the Interactive fit window, which shows the fit of the pixel under
the cursor and saves it. MainWindow takes these methods from
:class:`XMLDFitMixin`; the fit itself is :mod:`pyathina.xmld`."""

from __future__ import annotations

import hashlib
import json
import uuid
from copy import deepcopy
from dataclasses import replace

import numpy as np
import xarray as xr
from PyQt6.QtWidgets import QDialog, QInputDialog, QMessageBox, QProgressDialog

from pyathina.analysis import source_metadata
from pyathina.experiment import ExperimentItem
from pyathina.image_operations import (
    IMAGE_OPERATIONS_METADATA_KEY,
    append_operation_name,
)
from pyathina.info_cursor import info_cursor_for
from pyathina.models import ImageStack
from pyathina.window_placement import place_beside
from pyathina.workers import XMLDFitWorker, create_xmld_fit_thread
from pyathina.workspace import XMLDFitDialog
from pyathina.xmld import (
    XMLDFitResult,
    XMLDInteractiveFitWindow,
    compile_fit_function,
    parse_constraints,
)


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
        dialog = XMLDFitDialog(item.stack, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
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
                + float(settings.get("fov_rotation_degrees", 0.0))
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
        self._capture_xmld_fit_source(item)
        self._xmld_fit_settings = {
            **settings,
            "angles_degrees": angles_degrees.tolist(),
            "fit_id": str(uuid.uuid4()),
        }
        self._xmld_fit_worker = XMLDFitWorker(
            self._xmld_fit_source_snapshot.stack.data,
            np.deg2rad(angles_degrees),
            settings,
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
            "Fitting XMLD map...",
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
            for candidate_id in candidate_ids:
                operation = fits[candidate_id]["operation"]
                source = operation.get("source", {})
                source_name = (
                    str(source.get("name", "XMLD dataset"))
                    if isinstance(source, dict)
                    else "XMLD dataset"
                )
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
        """The fits whose source or maps are among ``item_ids``."""
        matching = set()
        for fit_id, entry in fits.items():
            source = entry["operation"].get("source", {})
            source_id = (
                str(source.get("item_id", ""))
                if isinstance(source, dict)
                else ""
            )
            if source_id in item_ids or any(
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
        source_item = self.experiment.get(source_id)
        expected = (source_metadata_value.get("snapshot_fingerprint")
                    if isinstance(source_metadata_value, dict) else None)
        if (expected and source_item is not None and source_item.stack is not None
                and expected != self._xmld_source_fingerprint(source_item.stack)):
            raise ValueError("The source data or calibration changed after this fit. Restore the fitted source before inspecting it.")
        source = self.experiment.get(source_id)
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
        parameter_maps = []
        labels = {
            "K0": "XMLD offset",
            "K1": "XMLD amplitude",
            "K2": "XMLD phase",
        }
        for parameter_name in parameter_names:
            item = output_by_quantity.get(
                labels.get(parameter_name, parameter_name)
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
            error_count=int(success.size - np.count_nonzero(success)),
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
            output_by_quantity.get("XMLD phase", maps[0]),
        )
        self._start_interactive_xmld_fit(
            display, source, result, angles, operation, maps
        )

    def _xmld_fit_display(
        self,
        source: ExperimentItem,
        fit_items: list[ExperimentItem],
        phase_item: ExperimentItem,
    ):
        """The image window cursor A goes on: the active one when it shows
        the fitted stack or a dataset that comes from the fit (the cursor
        finds the pixel by its x and y), else a window of the phase map
        (opened when none is open)."""
        fit_ids = {source.item_id, *(item.item_id for item in fit_items)}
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
        displays = self._stack_displays_for_item(phase_item.item_id)
        if displays:
            return displays[0]
        return self.display_experiment_item(phase_item.item_id)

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

        def follow() -> None:
            values = cursor.values()
            if "x" not in values:
                return
            window.show_pixel(
                source.stack.coord_to_nearest_index("y", values["y"]),
                source.stack.coord_to_nearest_index("x", values["x"]),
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
        """The Interactive fit window closed: it stops following the
        cursor, and the cursor goes."""
        for signal, connection in getattr(window, "connections", []):
            try:
                signal.disconnect(connection)
            except (TypeError, RuntimeError):  # gone with its window
                pass
        window.connections = []
        if window in self.xmld_fit_windows:
            self.xmld_fit_windows.remove(window)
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
            "fov_rotation_degrees": float(
                operation.get("fov_rotation_degrees", 0.0)
            ),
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
        folder = self.experiment.folder_path(saved[0].parent_id)
        self.statusBar().showMessage(
            f"Saved {saved[0].name} and {saved[1].name} in {folder}."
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

    def _capture_xmld_fit_source(self, item: ExperimentItem) -> None:
        self._xmld_fit_source_id = item.item_id
        self._xmld_fit_experiment = self.experiment
        self._xmld_fit_source_snapshot = replace(
            item, stack=item.stack.copy(deep=True), original_stack=None,
        )
        self._xmld_fit_source_record = source_metadata(
            item, data_browser_path=self.experiment.item_path(item.item_id),
        )
        self._xmld_fit_source_record["snapshot_attrs"] = deepcopy(dict(item.stack.data_array.attrs))
        self._xmld_fit_source_record["snapshot_fingerprint"] = self._xmld_source_fingerprint(self._xmld_fit_source_snapshot.stack)

    def _on_xmld_fit_finished(self, result) -> None:
        source = self._xmld_fit_source_snapshot
        if (self.experiment is not self._xmld_fit_experiment
                or self.experiment.get(self._xmld_fit_source_id or "") is None
                or source is None or source.stack is None):
            self._on_xmld_fit_failed(
                "The source XMLD stack was removed before fitting finished."
            )
            return
        settings = dict(self._xmld_fit_settings)
        output_items = []
        for index, parameter_name in enumerate(result.parameter_names):
            values = np.asarray(result.coefficients[index])
            label = parameter_name
            units = ""
            suffix = parameter_name.casefold()
            if parameter_name == "K0":
                label, suffix = "XMLD offset", "xmld_offset"
            elif parameter_name == "K1":
                label, suffix = "XMLD amplitude", "xmld_amplitude"
            elif parameter_name == "K2":
                values = np.rad2deg(values)
                label, units, suffix = "XMLD phase", "deg", "xmld_phase"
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
            )
        )
        output_items.append(
            self._save_xmld_fit_map(
                source,
                result.success.astype(np.float64),
                name=f"{source.name}_xmld_success",
                kind="xmld fit quality",
                quantity="XMLD fit success",
                units="boolean",
                result=result,
                settings=settings,
            )
        )
        self._refresh_browser(select_id=output_items[0].item_id)
        self.task_center.update_task(
            "xmld_fit",
            f"XMLD fit: {source.name}",
            1,
            1,
            state="finished",
        )
        self.notify(
            f"XMLD fit finished for {source.name}: "
            f"{result.error_count} pixel fit error(s). "
            "Use Inspect XMLD fit to explore it."
        )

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
    ) -> ExperimentItem:
        assert source.stack is not None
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
            first_angle_degrees=settings["first_angle_degrees"],
            angle_step_degrees=settings["angle_step_degrees"],
            angles_degrees=settings["angles_degrees"],
            angle_list=bool(settings.get("angle_list", False)),
            fov_rotation_degrees=float(settings.get("fov_rotation_degrees", 0.0)),
            num_workers=settings["num_workers"],
            parameter_names=list(result.parameter_names),
            output_quantity=quantity,
            output_units=units,
            fit_error_count=result.error_count,
            closed_form_pixel_count=result.closed_form_pixels,
            source_shape=list(source.stack.data.shape),
            source_record=self._xmld_fit_source_record,
        )
        return self._save_derived_image(stack, name=name, kind=kind)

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
        if self._xmld_fit_progress is not None:
            # Closing a QProgressDialog emits canceled(); that must not be
            # mistaken for the user pressing Abort.
            self._xmld_fit_progress.canceled.disconnect(self.abort_xmld_fit)
            self._xmld_fit_progress.close()
            self._xmld_fit_progress = None
        self.processing.btn_fit_xmld.setEnabled(True)
        if self._xmld_fit_thread is not None:
            self._xmld_fit_thread.quit()
            self._xmld_fit_thread.wait()
            self._xmld_fit_thread = None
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
        self._xmld_fit_progress: QProgressDialog | None = None
        self.xmld_fit_windows: list[XMLDInteractiveFitWindow] = []
