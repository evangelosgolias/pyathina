"""The Data Browser's side of Peak fitting: opening a Peak fitting window on
the active 1D profile, saving its curves next to that profile, the Quantify
window, which takes the fits of every open Peak fitting window and every fit
saved in the experiment, and Calibrate, which shifts the energies of the
spectrum, of every spectrum of its dataset (the dataset's energy axis
moves) or of every open fit; Undo in the window it was made from takes a
calibration back, the dataset's part too. MainWindow takes these methods
from :class:`PeakFitMixin`; the windows are :mod:`pyathina.peak_fit_window`,
:mod:`pyathina.quantify_window` and :mod:`pyathina.calibrate_dialog`."""

from __future__ import annotations

import json
from copy import deepcopy
from datetime import datetime, timezone
from uuid import uuid4

import numpy as np
import xarray as xr
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QDialog, QMessageBox

from pyathina import peak_fit as pf
from pyathina.analysis import PROFILE_OPERATION_METADATA_KEY, stored_analysis_metadata
from pyathina.calibrate_dialog import CalibrateDialog, Calibration, signed
from pyathina.experiment import ExperimentItem
from pyathina.image_operations import append_operation_name
from pyathina.peak_fit_window import PeakFitWindow
from pyathina.profileviewer import SavedProfileWindow
from pyathina.quantify_window import FitEntry, QuantifyWindow
from pyathina.window_placement import place_beside
from pyathina.xpsprofile import XPSProfileWindow, photon_energy_from_metadata
from pyathina.zprofile import ZProfileWindow

# The calibrations of a dataset (Calibrate in Peak fitting), oldest first.
CALIBRATION_METADATA_KEY = "pyathina_energy_calibration"
APPLIED_TO = {
    "spectrum": "this spectrum",
    "dataset": "every spectrum of {dataset}",
    "open_fits": "every open fit",
}


def saved_fit_record(item: ExperimentItem) -> dict | None:
    """The record of a fit saved with Save fit, on the fit's own curve (not
    on its background or lines, which carry the same record); None for
    every other dataset."""
    if item.profile is None:
        return None
    metadata = stored_analysis_metadata(item)
    if isinstance(metadata, dict):
        parameters = metadata.get("parameters")
        operation = (
            parameters.get("profile_operation") if isinstance(parameters, dict) else None
        )
    else:
        operation = item.profile.attrs.get(PROFILE_OPERATION_METADATA_KEY)
    if not isinstance(operation, dict) or operation.get("curve") != "fit":
        return None
    record = operation.get(pf.PEAK_FIT_METADATA_KEY)
    if (
        isinstance(record, dict)
        and record.get("kind") == pf.FIT_KIND
        and isinstance(record.get("model"), dict)
    ):
        return record
    return None


def _same(first, second) -> bool:
    """Equal records, also after a save and load (lists for tuples)."""
    return json.dumps(first, sort_keys=True, default=str) == json.dumps(
        second, sort_keys=True, default=str
    )


def _positive(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) and number > 0 else None


class PeakFitMixin:
    """The peak-fitting methods of MainWindow (``self`` is the main window)."""

    def _init_peak_fit(self) -> None:
        self.peak_fit_windows: list[PeakFitWindow] = []
        # One Quantify window, kept when closed (its typed values).
        self.quantify_window: QuantifyWindow | None = None
        # Calibrations by number: what they did to datasets, for Undo.
        self._calibrations: dict[int, dict] = {}
        self._calibration_count = 0

    def open_peak_fit(self, target=None, profile_type: str | None = None) -> None:
        """Peak fitting of the active 1D profile (XPS core levels, XAS
        edges)."""
        target = target or self._one_d_operations_target
        if profile_type is None:
            profile_type = self._one_d_operations_profile_type
        if target is None or not callable(
            getattr(target, "_operation_profile_data", None)
        ):
            QMessageBox.information(
                self,
                "No 1D profile",
                "Activate a line, XPS, Z, or saved profile before opening "
                "Peak fitting.",
            )
            return
        x_values, y_values, _extra = target._operation_profile_data()
        x = np.asarray(x_values, dtype=np.float64)
        y = np.asarray(y_values, dtype=np.float64)
        if x.ndim != 1 or y.shape != x.shape or np.count_nonzero(
            np.isfinite(x) & np.isfinite(y)
        ) < 4:
            QMessageBox.information(
                self,
                "No 1D profile",
                "The active profile has too few points to fit.",
            )
            return
        x_label, y_label = self._profile_target_axis_labels(target)
        window = PeakFitWindow(
            x,
            y,
            source_name=self._profile_target_label(target),
            x_label=x_label,
            y_label=y_label,
            photon_energy=self._profile_target_photon_energy(target),
            parent=self,
        )
        window.result_ready.connect(
            lambda curves, target=target, profile_type=profile_type: (
                self._save_peak_fit_curves(target, profile_type, curves)
            )
        )
        window.dataset_id, window.dataset_note = self._profile_target_dataset(target)
        window.closed.connect(self._remove_peak_fit_window)
        window.fit_changed.connect(self._refresh_quantify)
        window.quantify_requested.connect(self.open_quantify)
        window.calibrate_requested.connect(self.open_calibration)
        window.calibration_stepped.connect(self._calibration_stepped)
        # Closed is gone: its fit, plots and undo steps are freed.
        window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.peak_fit_windows.append(window)
        place_beside(window, self._placement_anchor())
        window.show()
        window.raise_()
        window.activateWindow()

    def _save_peak_fit_curves(self, target, profile_type: str, curves) -> None:
        """Save the curves of a peak fit: the fit is shown, the background
        and the components go to the Data Browser beside it."""
        saved = []
        try:
            for index, (x_values, y_values, name, details) in enumerate(curves):
                # Only the fit opens and marks the image: the background
                # and the lines go to the Data Browser beside it.
                item = self._save_1d_profile_operation(
                    target,
                    profile_type,
                    x_values,
                    y_values,
                    name,
                    details,
                    display=index == 0,
                    show_on_source=index == 0,
                )
                if item is not None:
                    saved.append(item)
        except RuntimeError:  # the profile window was closed meanwhile
            pass
        if not saved:
            QMessageBox.information(
                self,
                "Save fit",
                "Nothing was saved: the profile this fit was made from is no "
                "longer there (closed or removed). Open it again and fit it "
                "from there.",
            )
            return
        self.statusBar().showMessage(
            f"Saved {saved[0].name} and {len(saved) - 1} more curves in "
            f"{self.experiment.folder_path(saved[0].parent_id)}"
        )

    def _remove_peak_fit_window(self, window: PeakFitWindow) -> None:
        if window in self.peak_fit_windows:
            self.peak_fit_windows.remove(window)
            self._refresh_quantify()

    # -------------------------------------------------------- photon energy
    def _profile_target_photon_energy(self, target) -> float | None:
        """The photon energy of the spectrum of a profile window: its XPS
        energy scale, else the metadata of the profile or of its image."""
        scale_of = getattr(target, "xps_scale", None)
        if callable(scale_of):
            scale = scale_of()
            if scale is not None and _positive(scale.photon_energy):
                return float(scale.photon_energy)
        if isinstance(target, SavedProfileWindow):
            item = self.experiment.get(target.item_id)
            if item is None or item.profile is None:
                return None
            return self._photon_energy_in(
                stored_analysis_metadata(item), item.profile.attrs
            )
        metadata = getattr(target, "_analysis_metadata", None)
        return self._photon_energy_in(metadata if isinstance(metadata, dict) else None)

    def _photon_energy_in(self, metadata: dict | None, attrs=None) -> float | None:
        """The photon energy an analysis record (its XPS energy scale, else
        its source image's metadata) or a profile's metadata gives."""
        if isinstance(metadata, dict):
            for holder in (metadata.get("parameters"), metadata.get("geometry")):
                scale = holder.get("xps_scale") if isinstance(holder, dict) else None
                if isinstance(scale, dict) and _positive(scale.get("photon_energy")):
                    return float(scale["photon_energy"])
            source = metadata.get("source")
            item_id = source.get("item_id") if isinstance(source, dict) else None
            item = self.experiment.get(str(item_id)) if item_id else None
            if item is not None and item.stack is not None:
                value = _positive(photon_energy_from_metadata(dict(item.stack.data_array.attrs)))
                if value is not None:
                    return value
        if attrs is not None:
            return _positive(photon_energy_from_metadata(dict(attrs)))
        return None

    # ------------------------------------------------------------- quantify
    def open_quantify(self) -> None:
        """The atomic % of every open or saved fit."""
        window = self.quantify_window
        created = window is None
        if created:
            window = QuantifyWindow(self._quantify_fits, parent=self)
            self.quantify_window = window
        window.refresh_fits()
        if created:
            place_beside(window, self._placement_anchor())
        window.show()
        window.raise_()
        window.activateWindow()

    def _refresh_quantify(self) -> None:
        window = self.quantify_window
        if window is not None and window.isVisible():
            window.refresh_fits()

    def _quantify_fits(self) -> list[FitEntry]:
        """The fit of every open Peak fitting window that has one, then
        every fit saved in the experiment that is not one of them."""
        entries: list[FitEntry] = []
        shown: list[tuple[str, dict]] = []
        for window in list(self.peak_fit_windows):
            result = window.result
            if result is None:
                continue
            entries.append(
                FitEntry(
                    key=f"window:{window.fit_id}",
                    name=window.source_name,
                    model=result.model,
                    photon_energy=window.photon_energy,
                )
            )
            shown.append((window.source_name, pf.model_to_record(result.model)))
        for item in self.experiment.items():
            record = saved_fit_record(item)
            if record is None:
                continue
            if any(
                record.get("source") == source and _same(record["model"], model)
                for source, model in shown
            ):
                continue  # the fit of an open window, saved
            photon_energy = _positive(record.get("photon_energy"))
            if photon_energy is None:
                photon_energy = self._photon_energy_in(
                    stored_analysis_metadata(item), item.profile.attrs
                )
            entries.append(
                FitEntry(
                    key=f"item:{item.item_id}",
                    name=item.name,
                    model=pf.model_from_record(record["model"]),
                    photon_energy=photon_energy,
                )
            )
        return entries

    # ------------------------------------------------------------ calibrate
    def _profile_target_dataset(self, target) -> tuple[str | None, str]:
        """The dataset whose energy axis the spectrum of a profile window
        lies on (a saved profile itself, the image stack of a Z profile),
        or None and why."""
        if isinstance(target, SavedProfileWindow):
            return target.item_id, ""
        if isinstance(target, ZProfileWindow):
            metadata = getattr(target, "_analysis_metadata", None)
            source = metadata.get("source") if isinstance(metadata, dict) else None
            item_id = source.get("item_id") if isinstance(source, dict) else None
            item = self.experiment.get(str(item_id)) if item_id else None
            if item is not None and item.is_image:
                return item.item_id, ""
            return None, "The image this Z profile comes from is no longer there."
        if isinstance(target, XPSProfileWindow):
            return None, (
                "The energies of an XPS profile come from its energy scale: "
                "change the work function there."
            )
        return None, "This spectrum has no dataset with an energy axis to move."

    def open_calibration(self, window: PeakFitWindow) -> None:
        """Calibrate: the shift that puts a fitted line (or the Fermi edge)
        at its reference energy, applied where the dialog says."""
        dataset_id = getattr(window, "dataset_id", None)
        dataset = self.experiment.get(dataset_id) if dataset_id else None
        dialog = CalibrateDialog(
            window.source_name,
            window.line_positions(),
            axis=window.axis_mode(),
            fermi=window.fermi_edge if window.axis_mode() != "xas" else None,
            dataset_name=dataset.name if dataset is not None else None,
            dataset_note=getattr(window, "dataset_note", "")
            or "The dataset of this spectrum is no longer there.",
            parent=window,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self.apply_calibration(window, dialog.calibration())

    def apply_calibration(self, window: PeakFitWindow, calibration: Calibration) -> None:
        """Shift the energies by ``calibration.shift``: of ``window``'s
        spectrum, every open fit, or the dataset's energy axis and every
        open fit of it; ``keep`` notes it in the datasets' metadata."""
        delta = float(calibration.shift)
        if not np.isfinite(delta) or delta == 0.0:
            return
        dataset_id = getattr(window, "dataset_id", None)
        if dataset_id and self.experiment.get(dataset_id) is None:
            dataset_id = None  # removed meanwhile
        apply_to = calibration.apply_to
        if apply_to == "dataset" and dataset_id is None:
            apply_to = "spectrum"
        others = [other for other in self.peak_fit_windows if other is not window]
        if apply_to == "open_fits":
            windows = [window, *others]
        elif apply_to == "dataset":
            windows = [window] + [
                other for other in others if getattr(other, "dataset_id", None) == dataset_id
            ]
        else:
            windows = [window]
        self._calibration_count += 1
        number = self._calibration_count
        record = dict(
            calibration.record(),
            applied_to=apply_to,
            fit=window.source_name,
            id=uuid4().hex,
            created_utc=datetime.now(timezone.utc).isoformat(),
        )
        actions: list[tuple[str, str]] = []
        if apply_to == "dataset":
            actions.append(("axis", dataset_id))
        if calibration.keep or apply_to == "dataset":
            noted = dict.fromkeys(
                getattr(other, "dataset_id", None) for other in windows
            )
            actions += [("note", item_id) for item_id in noted if item_id]
        self._calibrations[number] = {
            "delta": delta, "record": record, "actions": actions, "applied": False,
        }
        self._step_calibration(number, undo=False)
        for other in windows:
            other.shift_energies(delta, calibration=number if other is window else None)
        dataset = self.experiment.get(dataset_id) if dataset_id else None
        what = APPLIED_TO[apply_to].format(dataset=dataset.name if dataset else "")
        self.statusBar().showMessage(f"Shifted the energies of {what} by {signed(delta)} eV.")

    def _calibration_stepped(self, before: int, after: int) -> None:
        """Undo or Redo in the window a calibration was made from: its
        datasets follow."""
        if after < before:
            self._step_calibration(before, undo=True)
        elif after > before:
            self._step_calibration(after, undo=False)

    def _step_calibration(self, number: int, *, undo: bool) -> None:
        entry = self._calibrations.get(number)
        if entry is None or entry["applied"] != undo:
            return
        actions = list(reversed(entry["actions"])) if undo else entry["actions"]
        delta = -entry["delta"] if undo else entry["delta"]
        changed = False
        for kind, item_id in actions:
            item = self.experiment.get(item_id)
            if item is None:
                continue
            if kind == "axis":
                self._shift_dataset_energies(item, delta, entry["record"], undo=undo)
            else:
                self._note_calibration(item, entry["record"], remove=undo)
            changed = True
        entry["applied"] = not undo
        if changed:
            self._mark_experiment_dirty("energy calibration")
            self._refresh_browser()

    def _shift_dataset_energies(
        self, item: ExperimentItem, delta: float, record: dict, *, undo: bool
    ) -> None:
        """Add ``delta`` to the energy axis of a dataset: an image stack's
        z, or a profile's axis."""
        if item.is_image:
            stack = item.full_stack if item.full_stack is not None else item.stack
            shifted = stack.with_shifted_axis("z", delta)
            details = {"axis": "z", "shift": delta, "calibration": deepcopy(record)}
            if undo:
                details["undo"] = True
            self._record_image_operation(
                shifted, item, "energy_calibration",
                function_name="with_shifted_axis", **details,
            )
            item = self.experiment.update_stack(
                item.item_id, shifted, update_name=False, whole=True
            )
            self._refresh_views_of_item(item)
            return
        profile = item.profile
        if profile is None:
            return
        axis = profile.dims[0]
        coord = profile.coords[axis] if axis in profile.coords else None
        values = (
            np.asarray(coord.values, dtype=np.float64)
            if coord is not None
            else np.arange(profile.sizes[axis], dtype=np.float64)
        ) + delta
        profile = profile.assign_coords(
            {
                axis: xr.DataArray(
                    values, dims=(axis,), attrs=dict(coord.attrs) if coord is not None else {}
                )
            }
        )
        profile.attrs = append_operation_name(dict(profile.attrs), "energy_calibration")
        item.profile = profile
        x_label = self._profile_axis_label(profile)
        for viewer in self._saved_profile_viewers_for_item(item.item_id):
            viewer.set_profile(values, profile.values, x_label=x_label)

    def _note_calibration(self, item: ExperimentItem, record: dict, *, remove: bool) -> None:
        """Add (or take back) a calibration in a dataset's metadata."""
        holders = []
        if item.is_image:
            for stack in (item.full_stack, item.stack):
                if stack is not None and all(stack.data_array is not h for h in holders):
                    holders.append(stack.data_array)
        elif item.profile is not None:
            holders.append(item.profile)
        for data_array in holders:
            notes = [
                dict(note)
                for note in data_array.attrs.get(CALIBRATION_METADATA_KEY, []) or []
                if isinstance(note, dict) and note.get("id") != record["id"]
            ]
            if not remove:
                notes.append(deepcopy(record))
            if notes:
                data_array.attrs[CALIBRATION_METADATA_KEY] = notes
            else:
                data_array.attrs.pop(CALIBRATION_METADATA_KEY, None)
