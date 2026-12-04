"""The Data Browser's side of Peak fitting: opening a Peak fitting window on
the active 1D profile, saving its curves next to that profile, and the
Quantify window, which takes the fits of every open Peak fitting window and
every fit saved in the experiment. MainWindow takes these methods from
:class:`PeakFitMixin`; the windows are :mod:`pyathina.peak_fit_window` and
:mod:`pyathina.quantify_window`."""

from __future__ import annotations

import json

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QMessageBox

from pyathina import peak_fit as pf
from pyathina.analysis import PROFILE_OPERATION_METADATA_KEY, stored_analysis_metadata
from pyathina.experiment import ExperimentItem
from pyathina.peak_fit_window import PeakFitWindow
from pyathina.profileviewer import SavedProfileWindow
from pyathina.quantify_window import FitEntry, QuantifyWindow
from pyathina.window_placement import place_beside
from pyathina.xpsprofile import photon_energy_from_metadata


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
        window.closed.connect(self._remove_peak_fit_window)
        window.fit_changed.connect(self._refresh_quantify)
        window.quantify_requested.connect(self.open_quantify)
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
