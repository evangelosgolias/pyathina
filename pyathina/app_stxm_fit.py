"""STXM reference fit in the main window (Analysis > STXM >
Reference Fit…): the Reference fit window (:mod:`pyathina.stxm_fit_window`) on the OD
stack in front, the ROI's spectrum and the saved spectra it asks for, and
Fit all, which fits every pixel in the background
(:func:`pyathina.stxm_fit.fit_references`) and saves the maps in a new
folder."""

from __future__ import annotations


import numpy as np
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QMessageBox

from pyathina import stxm_fit as sf
from pyathina.analysis import stored_analysis_metadata
from pyathina.angle_histogram import area_selection
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY
from pyathina.stack_display import StackDisplayWindow
from pyathina.stxm import STXM_METADATA_KEY, stxm_record
from pyathina.stxm_fit_window import ReferenceFitWindow
from pyathina.ui_features import keys_wait
from pyathina.window_placement import place_beside
from pyathina.workers import BackgroundCall, Progress

MAP_KIND = "reference fit map"


class STXMFitMixin:
    """The STXM reference fit of :class:`pyathina.app.MainWindow`."""

    def _init_reference_fit(self) -> None:
        self.reference_fit_window: ReferenceFitWindow | None = None
        self._reference_fit_runs = 0

    def _ensure_reference_fit_window(self) -> ReferenceFitWindow:
        if self.reference_fit_window is None:
            window = ReferenceFitWindow(
                self,
                # Opening a file replaces self.experiment: look it up each time.
                item_for=lambda item_id: self.experiment.get(item_id),
                roi_spectrum=self._reference_fit_roi,
                spectra=self._reference_fit_spectra,
                spectrum_for=self._reference_fit_spectrum,
            )
            window.fit_requested.connect(self.run_reference_fit)
            window.roi_requested.connect(self._reference_fit_draw_roi)
            self.reference_fit_window = window
        return self.reference_fit_window

    def open_reference_fit(self) -> ReferenceFitWindow:
        """Show the Reference fit window on the OD stack in front. A map
        made by a reference fit brings back its references and options,
        on the OD stack it came from."""
        window = self._ensure_reference_fit_window()
        context = self._active_context(show_message=False)
        display = None
        if context is not None:
            item, display = context
            record = stxm_record(item.stack) if item.stack is not None else None
            if record is not None and record.get("kind") == sf.REFERENCE_FIT_KIND:
                source = record.get("source") if isinstance(record.get("source"), dict) else {}
                source_id = str(source.get("item_id") or "")
                found = bool(source_id) and self.experiment.get(source_id) is not None
                if found:
                    # The target first: a new target takes all its energies,
                    # which would undo the fit's energies loaded before it.
                    window.set_target(source_id)
                window.load_fit(record)
                if not found:
                    window.refresh_target()
                    window.show_status(
                        f"{source.get('name') or 'The OD stack'} it was fitted on is no longer "
                        "in the experiment: bring an OD stack to the front and press "
                        "Reference fit… again."
                    )
            elif item.stack is not None and item.stack.n_images >= 2:
                window.set_target(item.item_id)
            else:
                window.refresh_target()
        else:
            window.refresh_target()
        if not window.isVisible():
            place_beside(window, display if display is not None else self)
        window.show()
        window.raise_()
        window.activateWindow()
        return window

    # ------------------------------------------------- what it asks for
    def _reference_fit_roi(self, item_id: str) -> tuple[np.ndarray, dict] | None:
        """The mean OD spectrum of the area ROI on ``item_id``'s window,
        and how many pixels it is the mean of; None without one. A pixel
        with no value at some energy (no light came through) is left out at
        all of them, as Fit all leaves it empty: the others alone made the
        peak too low. With no pixel left, those energies have no value."""
        item, display = self._target_for_id(item_id)
        if item is None or item.stack is None or not isinstance(display, StackDisplayWindow):
            return None
        # The window in front, or else the one of the stack with an area: with
        # a second window in front the spectrum of the ROI went at some time.
        for display in (display, *self._stack_displays_for_item(item.item_id)):
            geometry = area_selection(display.viewer)
            if geometry is not None:
                break
        else:
            return None
        mask = np.asarray(display.viewer.selection_mask(), dtype=bool)
        data = item.stack.data
        if mask.shape != tuple(data.shape[-2:]) or not np.any(mask):
            return None
        selected = np.asarray(data)[:, mask].astype(np.float64)
        known = ~np.isnan(selected)
        # (An energy with no value in the whole ROI leaves no pixel out.)
        whole = np.all(known[np.any(known, axis=1)], axis=0)
        if np.any(whole):
            selected = selected[:, whole]
        return np.mean(selected, axis=1), {"geometry": geometry, "pixels": int(selected.shape[1])}

    def _reference_fit_spectra(self) -> list[tuple[str, str]]:
        """The saved spectra (1D datasets), by their place in the Data
        Browser."""
        return [
            (self.experiment.item_path(item.item_id), item.item_id)
            for item in self.experiment.items()
            if item.profile is not None and item.profile.ndim == 1 and item.profile.size >= 2
        ]

    def _reference_fit_spectrum(
        self, item_id: str
    ) -> tuple[str, np.ndarray, np.ndarray, str, str, str | None]:
        """A saved spectrum: its name, energies, values, energy units, place
        in the Data Browser and kind (None: for its values to say)."""
        item = self.experiment.get(str(item_id))
        if item is None or item.profile is None or item.profile.ndim != 1:
            raise ValueError("Only saved spectra (1D datasets) can be references.")
        profile = item.profile
        axis = profile.dims[0]
        if axis in profile.coords:
            energies = np.asarray(profile.coords[axis].values, dtype=np.float64)
            units = str(profile.coords[axis].attrs.get("units", "") or "")
        else:
            energies = np.arange(profile.size, dtype=np.float64)
            units = ""
        values = self._profile_values(item)
        # The spectrum of an area, saved as measured, is what From ROI takes:
        # of a film a few nm thick (an OD below 0.1) its values looked like
        # the OD of 1 nm, and the map said 1 nm for a film as thick as there.
        # One divided by a thickness since is for its values to say.
        record = stored_analysis_metadata(item)
        as_measured = (
            record is not None
            and "profile_operation" not in (record.get("parameters") or {})
            and not profile.attrs.get(IMAGE_OPERATIONS_METADATA_KEY)
        )
        return (
            self._profile_part_name(item), energies, values, units,
            self.experiment.item_path(item.item_id), "od" if as_measured else None,
        )

    def _reference_fit_draw_roi(self) -> None:
        """Draw an ROI on the target (its window opened if need be): the
        try follows it."""
        window = self.reference_fit_window
        item = window.target_item() if window is not None else None
        if item is None:
            return
        _item, display = self._target_for_id(item.item_id)
        if not isinstance(display, StackDisplayWindow):
            self.display_experiment_item(item.item_id)
            _item, display = self._target_for_id(item.item_id)
        if not isinstance(display, StackDisplayWindow):
            return
        self._arm_profile_drawing(
            display,
            "rectangle",
            "stxm_fit",
            f"Draw a rectangle on {item.name}: the Reference fit window fits its spectrum.",
        )

    def _reference_fit_roi_changed(self, item_id: str) -> None:
        window = self.reference_fit_window
        if window is not None and window.isVisible():
            window.roi_changed(str(item_id))

    def _reference_fit_experiment_changed(self) -> None:
        """The Data Browser changed: the target may be gone or replaced."""
        window = self.reference_fit_window
        if window is not None and window.isVisible():
            window.refresh_target()

    # ----------------------------------------------------------- Fit all
    def run_reference_fit(self) -> None:
        """Fit every pixel of the window's OD stack in the background; the
        maps go to a new folder."""
        window = self.reference_fit_window
        if window is None:
            return
        item = window.target_item()
        if item is None:
            QMessageBox.information(
                window, "Reference fit",
                "Bring an OD stack's window to the front, then press Reference fit… again.",
            )
            return
        stack = item.stack
        energies = np.asarray(stack.z_coords, dtype=np.float64).reshape(-1)
        try:
            references = window.references()
            options = window.fit_options()
            sf.fit_design(  # the reasons it cannot run, before it starts
                energies, references, offset=options["offset"], energy_range=options["energy_range"]
            )
        except ValueError as exc:
            QMessageBox.warning(window, "Reference fit", str(exc))
            return
        self._reference_fit_runs += 1
        task_id = f"reference_fit_{self._reference_fit_runs}"
        label = f"Reference fit of {item.name}"
        experiment = self.experiment
        data = stack.data
        # The chunk fitted: the one shown when the maps are saved was recorded.
        chunks_then = [int(item.current_chunk)] if item.is_4d else None
        folder_name, folder_then = window.folder_name(), self.experiment.current_folder_id
        self.task_center.update_task(task_id, label, 0, 1)
        self.statusBar().showMessage(f"{label}…")
        progress = Progress(
            lambda done, total: self.task_center.update_task(task_id, label, done, total),
            self,
        )
        window.set_running(True)

        def work() -> sf.ReferenceFit:
            return sf.fit_references(
                data, energies, references,
                nonnegative=options["nonnegative"],
                offset=options["offset"],
                energy_range=options["energy_range"],
                energies_chosen=options["energies_chosen"],
                errors=options["errors"],
                progress=lambda done, total: progress.changed.emit(int(done), int(total)),
                # Another experiment opened: stop, nothing will be saved.
                cancelled=lambda: self.experiment is not experiment,
            )

        @keys_wait()
        def done(fit, error) -> None:
            if self._saving:  # change nothing while the experiment is written
                QTimer.singleShot(250, lambda: done(fit, error))
                return
            if job in self._background_calls:
                self._background_calls.remove(job)
            job.deleteLater()
            progress.deleteLater()
            if self.reference_fit_window is not None:
                self.reference_fit_window.set_running(False)
            if (
                isinstance(error, InterruptedError)
                or self.experiment is not experiment
                or self.experiment.get(item.item_id) is None
            ):
                self.task_center.update_task(
                    task_id, f"{label}: not saved, the stack or its experiment is closed",
                    1, 1, state="cancelled",
                )
                return
            if error is not None:
                self.task_center.update_task(task_id, label, 0, 1, state="failed")
                self.statusBar().showMessage(f"{label}: failed.")
                QMessageBox.warning(self, "Reference fit", f"No maps were made:\n{error}")
                return
            try:
                folder = self._save_reference_fit(
                    fit, item, stack, folder_name, chunks=chunks_then,
                    parent_id=self._folder_of_start(folder_then),
                )
            except Exception as exc:  # noqa: BLE001 (said, not left running)
                self.task_center.update_task(task_id, label, 0, 1, state="failed")
                self.statusBar().showMessage(f"{label}: the maps were not saved.")
                QMessageBox.warning(self, "Reference fit", f"The maps were not saved:\n{exc}")
                return
            self.task_center.update_task(task_id, label, 1, 1, state="finished")
            count = len(fit.references) + (1 if fit.offset is not None else 0) + 1
            count += 0 if fit.errors is None else len(fit.references)
            message = f"Saved {count} maps of {item.name} in {self.experiment.folder_path(folder.folder_id)}"
            if fit.pixels_without_value:
                message += (
                    f"; {fit.pixels_without_value} pixels have no value at an energy "
                    "fitted and are left empty"
                )
            for reference in fit.references:
                if said := reference.missing_text(str(stack.axis_units("z") or "")):
                    message += f"; {said.removesuffix('.')}"
            self.statusBar().showMessage(message + ".")
            if self.reference_fit_window is not None:
                self.reference_fit_window.show_saved(message + ".")

        job = BackgroundCall(work, on_done=done, parent=self)
        self._background_calls.append(job)
        job.start()

    def _save_reference_fit(
        self, fit: sf.ReferenceFit, item, stack, folder_name: str, *,
        chunks: list[int] | None = None, parent_id: str | None = None,
    ):
        """The maps as images in a new folder, each with how it was made."""
        folder = self._new_folder(folder_name, parent_id)
        source = {
            "item_id": item.item_id,
            "name": item.name,
            "data_browser_path": self.experiment.item_path(item.item_id),
        }
        for map_stack in sf.reference_fit_stacks(stack, fit, source=source):
            record = map_stack.data_array.attrs[STXM_METADATA_KEY]
            self._record_image_operation(
                map_stack, item, "reference_fit", function_name="fit_references",
                map=record["map"], **({"chunks": chunks} if chunks is not None else {}),
            )
            self.experiment.add_stack(
                map_stack, name=map_stack.name, kind=MAP_KIND, derived=True,
                parent_id=folder.folder_id,
            )
        self._mark_experiment_dirty("reference_fit")
        self._refresh_browser(select_id=folder.folder_id)
        return folder
