"""The Data Browser's side of Peak fitting: opening a Peak fitting window on
the active 1D profile, saving its curves next to that profile, the Quantify
window, which takes the fits of every open Peak fitting window and every fit
saved in the experiment, Calibrate, which shifts the energies of the
spectrum, of every spectrum of its dataset (the dataset's energy axis
moves) or of every open fit (Undo in the window it was made from takes a
calibration back, the dataset's part too), and Fit maps, the window's model
fitted in every pixel of an energy stack in the background, the maps saved
in a new folder. A Peak fitting window steps through the sets of spectra
of the Data Browser (:mod:`pyathina.spectrum_sets`): the spectra come from
here, and Save fit saves next to the spectrum shown. MainWindow takes these
methods from :class:`PeakFitMixin`;
the windows are :mod:`pyathina.peak_fit_window`,
:mod:`pyathina.quantify_window`, :mod:`pyathina.calibrate_dialog` and
:mod:`pyathina.fit_maps_dialog`."""

from __future__ import annotations

import dataclasses

import json
import logging
import re
import time
from bisect import bisect_left
from copy import deepcopy
from dataclasses import asdict, replace
from datetime import datetime, timezone
from functools import partial
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import xarray as xr
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import QDialog, QMessageBox

from pyathina import complex_data
from pyathina import energy_calibration as ec
from pyathina import fit_maps as fm
from pyathina import peak_fit as pf
from pyathina.analysis import PROFILE_OPERATION_METADATA_KEY, stored_analysis_metadata
from pyathina.calibrate_dialog import CalibrateDialog, Calibration, CalibrationSteps, signed
from pyathina.energy_calibration import ev_per_unit
from pyathina.experiment import ExperimentItem
from pyathina.fit_maps_dialog import (
    TRIAL_PIXELS,
    FitMapsChoice,
    FitMapsDialog,
    StackChoice,
    duration,
    spaced,
)
from pyathina.formatting import axis_unit, no_unit, plain_digits
from pyathina.image_operations import LIST_OF_OPERATIONS_METADATA_KEY, append_operation_name
from pyathina.info_cursor import shown_values
from pyathina.models import ImageStack, unit_scale, within
from pyathina.moment_maps import bin_stack
from pyathina.peak_fit_window import PeakFitWindow, guess_axis_mode
from pyathina.plot_options import shows_own_x
from pyathina.profile_operations import x_as_shown
from pyathina.profileviewer import SavedProfileWindow
from pyathina.quantify import parse_line
from pyathina.quantify_window import FitEntry, QuantifyWindow
from pyathina.shortcut_cheatsheet import native_shortcut_text
from pyathina.spectrum_sets import SetSpectrum
from pyathina.ui_features import keys_wait, run_dialog
from pyathina.window_placement import place_beside
from pyathina.workers import BackgroundCall, Progress
from pyathina.xpsprofile import XPSProfileWindow, photon_energy_from_metadata
from pyathina.zprofile import TProfileWindow, ZProfileWindow

# The calibrations of a dataset (Calibrate in Peak fitting), oldest first.
CALIBRATION_METADATA_KEY = "pyathina_energy_calibration"
APPLIED_TO = {
    "spectrum": "this spectrum",
    "dataset": "every spectrum of {dataset}",
    "open_fits": "every open fit",
}
# Why a Z profile with a scale set by hand does not calibrate its stack: the
# shift read there, 0.5 eV where the stack needed 2.5, was added to the
# stack's own energies, and the profile stayed where it was.
OWN_SCALE = (
    "The energies shown here were set by hand in the Z profile (Set scale); "
    "the stack has its own, and a shift read from these would be wrong for it. "
    "Take that scale off (Set scale > Use source scale) and open this again, "
    "or give the whole stack another scale, evenly spaced, with Data > Change Scaling…."
)
# The units of each kind of fit map.
FIT_MAP_UNITS = {"area": "", "area %": "%", "position": "eV", "residual": ""}


def fit_map_kind(key: str) -> str:
    """The kind of a map, as FitMapsDialog names them: "Fe 2p3/2 area %"
    → "area %"."""
    if key == "residual":
        return "residual"
    for kind in ("area %", "area", "position"):
        if key.endswith(" " + kind):
            return kind
    return key


def fit_map_name(key: str) -> str:
    """A dataset name for a map: "Fe 2p3/2 area %" → "Fe_2p3_2_area_pct".
    Letters of any alphabet stay (α and β were both saved as "area")."""
    key = plain_digits(key.replace("%", "pct"))
    return re.sub(r"[\W_]+", "_", key).strip("_") or "map"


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


def _converged(record: dict) -> bool:
    """Whether a saved fit converged; True where its record does not say."""
    statistics = record.get("statistics")
    return not isinstance(statistics, dict) or bool(statistics.get("converged", True))


def _same(first, second) -> bool:
    """Equal records, also after a save and load (lists for tuples)."""
    return json.dumps(first, sort_keys=True, default=str) == json.dumps(
        second, sort_keys=True, default=str
    )


def _fitted_again(model: dict, later: dict) -> set[str]:
    """The lines (their uids) of a fit that the ``later`` one, saved from the
    same window, takes the place of (records of the two models). All, when that
    is of the same part of the spectrum and has all of its core levels; those
    in its range when it has some of them: the line of a survey fitted again
    by itself, or without one that is none. The lines of a survey spectrum
    are fitted one after the other in one window, and each of them counts."""
    first, second = (sorted(record.get("fit_range") or (-np.inf, np.inf)) for record in (model, later))
    if first[0] >= second[1] or second[0] >= first[1]:
        return set()
    lines = model.get("components", ())
    levels = [
        {(line[0], line[1][:2]) for part in parts if (line := parse_line(part.get("name", "")))}
        for parts in (lines, later.get("components", ()))
    ]
    if levels[0] <= levels[1]:
        return {str(part.get("uid", "")) for part in lines}
    if not levels[0] & levels[1]:
        return set()
    return {
        str(part.get("uid", "")) for part in lines
        if second[0] <= float((part.get("position") or {}).get("value", np.nan)) <= second[1]
    }


def _positive(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) and number > 0 else None


def _layer_of(parameters, stack) -> int | None:
    """The layer of ``stack`` a profile of one image was taken from, None for
    another profile: the one at its place on the z axis, which goes with it
    when layers are removed or turned round; by its number where none is there
    (energies calibrated since)."""
    layer = parameters.get("frame_index") if isinstance(parameters, dict) else None
    if not isinstance(layer, int):
        return None
    there = np.flatnonzero(np.asarray(stack.z_coords) == parameters.get("frame_value"))
    if there.size and layer not in there:
        layer = int(there[0])
    return layer if 0 <= layer < stack.n_images else None


def _lines_in_ev(lines, per_unit: float) -> list[tuple[str, float, float | None]]:
    """(name, position, error) of lines on an axis in another unit, in eV."""
    return [
        (name, float(position) * per_unit, None if error is None else float(error) * per_unit)
        for name, position, error in lines
    ]


def _fermi_in_ev(fermi, per_unit: float):
    """The Fermi edge of ``fermi()`` in eV."""
    if per_unit == 1.0:
        return fermi

    def in_ev() -> ec.FermiEdge:
        edge = fermi()
        return dataclasses.replace(
            edge,
            position=float(edge.position) * per_unit,
            position_error=None if edge.position_error is None else float(edge.position_error) * per_unit,
            fwhm=float(edge.fwhm) * per_unit,
        )

    return in_ev

class PeakFitMixin:
    """The peak-fitting methods of MainWindow (``self`` is the main window)."""

    def _init_peak_fit(self) -> None:
        self.peak_fit_windows: list[PeakFitWindow] = []
        # One Quantify window, kept when closed (its typed values).
        self.quantify_window: QuantifyWindow | None = None
        # Calibrations by number: what they did to datasets, for Undo.
        self._calibrations: dict[int, dict] = {}
        self._axis_shifts: dict[str, float] = {}  # of the datasets fitted: _dataset_axis_shift
        self._calibration_count = 0
        self._fit_map_runs = 0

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
        x = x_as_shown(target.plot_widget, x_values)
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
        save_curve = self._result_saver(target, profile_type)
        window.result_ready.connect(
            lambda curves, window=window: (
                self._save_peak_fit_curves(save_curve, curves, window)
            )
        )
        window.dataset_id, window.dataset_note = self._profile_target_dataset(target)
        # A Z profile's energies, one for each layer of its stack, as the
        # window shows them (with its Z scale): Fit maps fits on these.
        # With the layers' measured energies: they can be turned round since.
        source = self.experiment.get(str(window.dataset_id or ""))
        window.layer_energies = (
            (window.dataset_id, x.copy(), self._measured_energies(source), source.stack.axis_label("z"))
            if isinstance(target, ZProfileWindow) and source is not None else None
        )
        window.dataset_rescaled = self._scale_watch(window.dataset_id)
        window.follow_dataset_axis(self._dataset_axis_shift)
        window.watch_dataset(
            self._change_watch(self._curve_dataset_id(target), calibrated_along=True)
        )
        window.spectrum_source = self._set_spectrum
        window.set_sets(self._spectrum_sets())
        window.closed.connect(self._remove_peak_fit_window)
        window.fit_changed.connect(self._refresh_quantify)
        window.quantify_requested.connect(self.open_quantify)
        window.calibrate_requested.connect(self.open_calibration)
        window.fit_maps_requested.connect(self.open_fit_maps)
        window.calibration_stepped.connect(self._calibration_stepped)
        # Closed is gone: its fit, plots and undo steps are freed.
        window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.peak_fit_windows.append(window)
        place_beside(window, self._placement_anchor())
        window.show()
        window.raise_()
        window.activateWindow()

    def _save_peak_fit_curves(
        self, save_curve, curves, window: PeakFitWindow | None = None
    ) -> None:
        """Save the curves of a peak fit with ``save_curve`` (_result_saver):
        the fit is shown, the background and the components go to the Data
        Browser beside it. A spectrum of a set (the window shows one):
        beside that dataset."""
        member = getattr(window, "member_id", None) if window is not None else None
        if member is not None and self.experiment.get(member) is not None:
            save_curve = partial(
                self._save_saved_profile_operation, SimpleNamespace(item_id=member)
            )
        saved = []

        def save(index: int, x_values, y_values, name, details) -> None:
            # Only the fit opens and marks the image: the background and
            # the lines go to the Data Browser beside it.
            item = save_curve(
                x_values, y_values, name, details,
                display=index == 0, show_on_source=index == 0,
            )
            if item is not None:
                saved.append(item)

        curves = list(curves)
        try:
            if curves:
                save(0, *curves[0])
            with self.one_browser_refresh():  # the rest: one refresh
                for index, curve in enumerate(curves[1:], start=1):
                    save(index, *curve)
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

    # ----------------------------------------------------------------- sets
    def _set_spectrum(self, item_id: str) -> SetSpectrum:
        """A spectrum of a set, for a tool: its data, labels and photon
        energy. ValueError when it is no longer there."""
        item = self.experiment.get(str(item_id))
        if item is None or not item.is_line_profile:
            raise ValueError("That spectrum is no longer in the Data Browser.")
        profile = item.profile
        axis = profile.dims[0]
        x = np.asarray(
            profile.coords[axis].values if axis in profile.coords else np.arange(profile.size),
            dtype=np.float64,
        )
        metadata = stored_analysis_metadata(item)
        result = metadata.get("result") if isinstance(metadata, dict) else None
        result = result if isinstance(result, dict) else {}
        return SetSpectrum(
            item_id=item.item_id,
            name=self._profile_part_name(item),
            x=x,
            y=self._profile_values(item),
            x_label=str(result.get("x_label") or self._profile_axis_label(profile)),
            y_label=str(result.get("y_label") or "Signal"),
            photon_energy=self._photon_energy_in(metadata, profile.attrs),
            changed=self._change_watch(item.item_id, calibrated_along=True),
            rescaled=self._scale_watch(item.item_id),
        )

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
            parameters = metadata.get("parameters")
            kept = _positive(parameters.get("photon_energy_eV")) if isinstance(parameters, dict) else None
            if kept is not None:
                return kept  # its image's, wherever that lies in the stack now
            source = metadata.get("source")
            item_id = source.get("item_id") if isinstance(source, dict) else None
            item = self.experiment.get(str(item_id)) if item_id else None
            if item is not None and item.stack is not None:
                layer = _layer_of(metadata.get("parameters"), item.stack)
                if layer is not None:
                    # A profile of one image: that image's, not the first one's.
                    value = _positive(self._xps_photon_energy(item, layer))
                else:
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
        every fit saved in the experiment that is not one of them. Not those
        of XAS spectra: the area of a white line is absorption, which no
        photoionisation cross section turns into a number of atoms. A fit
        saved more than once from its window (with another background, say)
        is the one saved last: each of them counted. Fits of other lines, made
        one after the other in one window, all count (_fitted_again)."""
        entries: list[FitEntry] = []
        items: list[ExperimentItem | None] = []  # the dataset of each entry
        shown: list[tuple[str, dict]] = []
        for window in list(self.peak_fit_windows):
            result = window.result
            if result is None or window.axis_mode() == "xas":
                continue
            entries.append(
                FitEntry(
                    key=f"window:{window.fit_key()}",
                    name=window.source_name,
                    model=result.model,
                    photon_energy=window.photon_energy,
                    fit_id=window.fit_key(),
                    converged=result.success,
                )
            )
            items.append(self.experiment.get(str(window.dataset_id or "")))
            shown.append((window.source_name, pf.model_to_record(result.model)))
        saved = [
            (item, record) for item in self.experiment.items()
            if (record := saved_fit_record(item)) is not None
            # (An older record has no axis: its name tells.)
            and (record.get("axis") or guess_axis_mode(self._profile_axis_label(item.profile))) != "xas"
        ]
        # The fits of each window (none named in older records): when each was
        # made, and its model; the one an open window shows is the newest.
        made: dict[str, list[tuple[tuple, dict]]] = {}
        for place, (_item, record) in enumerate(saved):
            when = (0, str(record.get("created_utc") or ""), place)
            made.setdefault(str(record.get("fit_id") or ""), []).append((when, record["model"]))
        for entry, (_source, model) in zip(entries, shown):
            made.setdefault(entry.fit_id, []).append(((1,), model))
        for place, (item, record) in enumerate(saved):
            fit_id = str(record.get("fit_id") or "")
            when = (0, str(record.get("created_utc") or ""), place)
            again = [
                _fitted_again(record["model"], model)
                for later, model in (made[fit_id] if fit_id else ()) if later > when
            ]
            lines = {str(part.get("uid", "")) for part in record["model"].get("components", ())}
            if again and lines <= set().union(*again):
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
            model = pf.model_from_record(record["model"])
            if "ev_per_unit" not in record["model"]:  # an older record
                model.ev_per_unit = ev_per_unit(self._profile_axis_label(item.profile))
            entries.append(
                FitEntry(
                    key=f"item:{item.item_id}",
                    name=item.name,
                    model=model,
                    photon_energy=photon_energy,
                    fit_id=fit_id,
                    fitted_again=frozenset().union(*again),
                    converged=_converged(record),
                )
            )
            items.append(item)
        for entry, name in zip(
            entries, self.experiment.list_names(items, [entry.name for entry in entries])
        ):
            entry.name = name
        return entries

    # ------------------------------------------------------------ calibrate
    def _profile_target_dataset(self, target) -> tuple[str | None, str]:
        """The dataset whose energy axis the spectrum of a profile window
        lies on (a saved profile itself, the image stack of a Z profile),
        or None, and why Calibrate cannot move that axis, if so."""
        if isinstance(target, SavedProfileWindow):
            return target.item_id, ""
        if isinstance(target, TProfileWindow):
            # Its energies are the chunks': the layers' axis was moved.
            return None, (
                "The energies of a t profile are those of the chunks (t): "
                "change them with Data > Change Scaling…."
            )
        if isinstance(target, ZProfileWindow):
            metadata = getattr(target, "_analysis_metadata", None)
            source = metadata.get("source") if isinstance(metadata, dict) else None
            item_id = source.get("item_id") if isinstance(source, dict) else None
            item = self.experiment.get(str(item_id)) if item_id else None
            if item is not None and item.is_image:
                return item.item_id, "" if target.z_display_scale_state() is None else OWN_SCALE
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
        note = getattr(window, "dataset_note", "")
        if dataset is not None and not note and not self._fits_on_axis(window, dataset_id):
            note = (
                f"{dataset.name} was given other energies or other points after this spectrum was taken: "
                "open Peak fitting on it again to move its energies."
            )
        # The dialog's references are in eV: a keV axis is shown in eV, and
        # its shift taken back to keV (it added +707 to 0.706 keV).
        per_unit = window._ev_per_unit()
        dialog = CalibrateDialog(
            window.source_name,
            _lines_in_ev(window.line_positions(), per_unit),
            levels=window.line_levels(),
            axis=window.axis_mode(),
            fermi=_fermi_in_ev(window.fermi_edge, per_unit) if window.axis_mode() != "xas" else None,
            dataset_name=dataset.name if dataset is not None and not note else None,
            dataset_note=note or "The dataset of this spectrum is no longer there.",
            parent=window,
        )
        if not run_dialog(dialog):
            return
        self.apply_calibration(window, dialog.calibration())

    def apply_calibration(self, window: PeakFitWindow, calibration: Calibration) -> None:
        """Shift the energies by ``calibration.shift``: of ``window``'s
        spectrum, every open fit, or the dataset's energy axis and every
        open fit of it; ``keep`` notes it in the datasets' metadata."""
        shift_ev = float(calibration.shift)
        delta = shift_ev / window._ev_per_unit()  # in the axis's unit
        if not np.isfinite(delta) or delta == 0.0:
            return
        dataset_id = getattr(window, "dataset_id", None)
        if dataset_id and self.experiment.get(dataset_id) is None:
            dataset_id = None  # removed meanwhile
        apply_to = calibration.apply_to
        if apply_to == "dataset" and (dataset_id is None or not self._fits_on_axis(window, dataset_id)):
            apply_to = "spectrum"
        others = [other for other in self.peak_fit_windows if other is not window]
        if apply_to == "open_fits":
            windows = [window, *others]
        elif apply_to == "dataset":
            windows = [window] + [other for other in others if self._fits_on_axis(other, dataset_id)]
        else:
            windows = [window]

        def energies_of(other: PeakFitWindow) -> str:
            named = ec.energy_axis_kind(other._x_label) is not None
            fermi = other.axis_mode() == "binding" and not named and ec.from_fermi_level(other._x_label)
            return "E − E_F" if fermi else f"{other.axis_mode()} energies"

        def shift_of(other: PeakFitWindow) -> float:
            """In eV: a line that belongs 0.6 eV lower in binding energy
            belongs 0.6 eV higher in kinetic energy, and in E − E_F. (Not of two
            fits of one dataset on the same energies, whatever Axis says.)"""
            if (
                dataset_id is not None and getattr(other, "dataset_id", None) == dataset_id
                and window.on_the_energies_of(other)
            ):
                return shift_ev
            both = {energies_of(window), energies_of(other)}
            opposite = "binding energies" in both and both & {"kinetic energies", "E − E_F"}
            return -shift_ev if opposite else shift_ev

        # Each in its own axis's unit: Every open fit from a keV window
        # moved an eV one by 0.002 eV for 2 eV (and the other way 2 keV).
        moves = [(other, shift_of(other), shift_of(other) / other._ev_per_unit()) for other in windows]
        record = dict(
            calibration.record(),
            applied_to=apply_to,
            fit=window.source_name,
            id=uuid4().hex,
            created_utc=datetime.now(timezone.utc).isoformat(),
        )
        for other, in_ev, on_axis in moves:
            # A window takes its own shift back, and with it the note of its own
            # dataset (not the one that all were moved from); a dataset's axis
            # goes with the window it was moved from.
            item_id = getattr(other, "dataset_id", None)
            if apply_to == "dataset":
                actions = [("axis", dataset_id), ("note", dataset_id)] if other is window else []
            else:
                actions = [("note", item_id)] if calibration.keep and item_id else []
            number = None
            if actions:
                self._calibration_count += 1
                number = self._calibration_count
                self._calibrations[number] = {
                    "delta": on_axis, "shift_ev": in_ev, "actions": actions, "applied": False,
                    "record": {**record, "shift_ev": in_ev, "shift_axis": on_axis},
                }
                self._step_calibration(number, undo=False)
            other.shift_energies(on_axis, calibration=number)
        dataset = self.experiment.get(dataset_id) if dataset_id else None
        what = APPLIED_TO[apply_to].format(dataset=dataset.name if dataset else "")
        kinds = dict.fromkeys(energies_of(other) for other, in_ev, _on_axis in moves if in_ev != shift_ev)
        opposite = f" ({' and '.join(kinds)} by {signed(-shift_ev)} eV)" if kinds else ""
        self.statusBar().showMessage(
            f"Shifted the energies of {what} by {signed(shift_ev)} eV{opposite}."
            + (self._left_behind(dataset_id) if apply_to == "dataset" else "")
        )

    @staticmethod
    def _fits_on_axis(window: PeakFitWindow, dataset_id: str) -> bool:
        """Whether a fit is on the energies of a dataset, and not on a scale
        set by hand (OWN_SCALE), which does not move with them, or on those
        the dataset had before it was given another one."""
        return (
            getattr(window, "dataset_id", None) == dataset_id
            and not getattr(window, "dataset_note", "")
            and not window.on_another_scale()
        )

    def _left_behind(self, dataset_id: str) -> str:
        """Said after a dataset's energies were moved: the fits of it that
        did not go along."""
        count = sum(
            window.dataset_id == dataset_id and window.on_another_scale() for window in self.peak_fit_windows
        )
        if not count:
            return ""
        fits = "One open fit of it was" if count == 1 else f"{count} open fits of it were"
        return f" {fits} not moved: made before it was given other energies or other points."

    def _calibration_stepped(self, before: int, after: int) -> None:
        """Undo or Redo in the window a calibration was made from: its
        datasets follow."""
        if after < before:
            self._step_calibration(before, undo=True)
        elif after > before:
            self._step_calibration(after, undo=False)

    def _dataset_axis_shift(self, dataset_id: str) -> float:
        """How far calibrations have moved the energy axis a dataset has now,
        in its unit: by its notes, which Undo and Restore from backup take
        along with the axis. Of one that was removed, as last seen: a set
        still shows its fit."""
        item = self.experiment.get(dataset_id)
        if item is not None:
            self._axis_shifts[dataset_id] = self._noted_shift(item)
        return self._axis_shifts.get(dataset_id, 0.0)

    def _step_calibration(self, number: int, *, undo: bool) -> bool:
        """Take back or make a calibration; False when a dataset was left as
        it is, which is said."""
        entry = self._calibrations.get(number)
        if entry is None:
            return True
        # The shift is a number of the energy axis it was made on, in its unit
        # and its direction: an axis given another scale since is left as it is.
        item = self.experiment.get(dict(entry["actions"]).get("axis", ""))
        if item is not None and (item.is_image or item.profile is not None):
            if entry.setdefault("rescaled", self._scale_watch(item.item_id, by_points=False))():
                self.notify(
                    f"{'Undo' if undo else 'Redo'} of the energy calibration left "
                    f"{item.name} as it is: its energies were given another scale since."
                )
                return False
        if entry["applied"] != undo:
            return True
        actions = list(reversed(entry["actions"])) if undo else entry["actions"]
        delta = -entry["delta"] if undo else entry["delta"]
        # A dataset whose energies no longer carry this calibration (Restore
        # from backup took it away: 700 eV became 698 eV), or carry it
        # already, is not shifted: its calibration note says which. A later
        # calibration or any other operation keeps the note.
        record_id = entry["record"]["id"]
        left = []
        for kind, item_id in entry["actions"]:
            item = self.experiment.get(item_id)
            if (
                kind == "axis"
                and item is not None
                and self._carries_calibration(item, record_id) != undo
                and item.name not in left
            ):
                left.append(item.name)
        changed = False
        for kind, item_id in actions:
            item = self.experiment.get(item_id)
            if item is None:
                continue
            if kind == "axis":
                if item.name in left:
                    continue
                self._shift_dataset_energies(item, delta, entry["record"], undo=undo)
            elif any(
                other is not entry and other["applied"] and other["record"]["id"] == record_id
                and (kind, item_id) in other["actions"]
                for other in self._calibrations.values()
            ):
                continue  # another fit of this dataset has the shift: the note is its
            else:
                self._note_calibration(item, entry["record"], remove=undo)
            changed = True
        entry["applied"] = not undo
        if changed:
            self._mark_experiment_dirty("energy calibration")
            self._refresh_browser()
        if left:
            self.notify(
                f"{'Undo' if undo else 'Redo'} of the energy calibration left "
                f"{', '.join(left)} as it is: its energies "
                f"{'no longer' if undo else 'already'} hold it (restored from a backup, say)."
            )
        return not left

    def _scale_watch(self, item_id: str | None, *, by_points: bool = True) -> Callable[[], bool]:
        """A function that tells whether a dataset was given other energies
        since now: another unit (Change Scaling, SetScale; after Rotate Axes the
        layers are rows, in pixels), kinetic for binding energies, or others at
        its points. Values changed, points turned round with their energies,
        removed or restored are no other energies, nor is what Calibrate moved
        them by. ``by_points`` False: the energies alone are compared, not where
        each point has its own. That is enough to take a shift off them again."""

        def unit(label: str) -> str:
            given = axis_unit(label).strip()
            return "eV" if no_unit(given) or given == "V" else given  # as the fits take it

        def held() -> tuple[str, np.ndarray, list] | None:
            item = self.experiment.get(item_id) if item_id else None
            if item is None or not (item.is_image or item.profile is not None):
                return None
            if item.is_image:
                label, energies, array = item.stack.axis_label("z"), item.stack.z_coords, item.stack.data_array
                if "z" not in array.dims:
                    return None
                points = np.asarray(array.transpose("z", ...).data)
                points = points.reshape(len(points), -1)
                # Some pixels are enough to know a layer again.
                points = points[:, :: max(points.shape[1] // 10_000, 1)]
                wide = complex if np.iscomplexobj(points) else float  # the same mean in any type of the pixels
                valued = np.isfinite(points)
                points = np.sum(points, axis=1, dtype=wide, where=valued) / np.maximum(valued.sum(axis=1), 1)
            else:
                axis = item.profile.dims[0]
                label, energies = self._profile_axis_label(item.profile), item.profile[axis].values
                points = np.asarray(item.profile.data)
            energies = np.asarray(energies, dtype=np.float64) - self._noted_shift(item)
            if not by_points:
                return label, energies, [None] * len(energies)
            return label, energies, [None if value != value else value for value in points.tolist()]

        then = held()
        if then is None:
            return lambda: False
        known = then[1][np.isfinite(then[1])]
        slack = 1e-3 * float(np.ptp(known)) / known.size if known.size else 0.0

        def rescaled() -> bool:
            now = held()
            if now is None:
                return False
            if unit_scale(unit(then[0]), unit(now[0])) != 1.0 or ec.unlike_energies(then[0], now[0]):
                return True
            if now[1].shape == then[1].shape and np.allclose(now[1], then[1], rtol=1e-9, atol=slack, equal_nan=True):
                return False
            return not (self._are_among(now[1:], then[1:], slack) or self._are_among(then[1:], now[1:], slack))

        return rescaled

    @staticmethod
    def _are_among(points: tuple[np.ndarray, list], known: tuple[np.ndarray, list], slack: float) -> bool:
        """Whether each of the ``points`` (energies and values) is one of the
        ``known``. (One whose energy is no number says nothing.)"""
        energies_of: dict = {}
        for energy, value in sorted(zip(known[0].tolist(), known[1]), key=lambda point: point[0]):
            if energy == energy:
                energies_of.setdefault(value, []).append(energy)
        for energy, value in zip(points[0].tolist(), points[1]):
            if energy != energy:
                continue
            same = energies_of.get(value, [])
            place = bisect_left(same, energy - slack - 1e-9 * abs(energy))
            if place == len(same) or same[place] > energy + slack + 1e-9 * abs(energy):
                return False
        return True

    @staticmethod
    def _carries_calibration(item: ExperimentItem, record_id: str) -> bool:
        """Whether the dataset's metadata hold the note of a calibration."""
        notes = item.metadata.get(CALIBRATION_METADATA_KEY) or []
        return any(isinstance(note, dict) and note.get("id") == record_id for note in notes)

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
            self._rescale_saved_geometry(
                item.item_id, self._stack_axes_values(stack), self._stack_axes_values(shifted), shifted
            )
            item = self.experiment.update_stack(
                item.item_id, shifted, update_name=False, whole=True
            )
            self._refresh_views_of_item(item)
            z_window = self.z_profile_window
            if (
                item.item_id == self.active_window_id
                and z_window is not None
                and z_window.isVisible()
            ):  # the Z profile of the image shows the new energies
                self.plot_z_profile(show_errors=False, bring_to_front=False)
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
        if undo:
            # The step goes out of the history with its shift (it read
            # "energy_calibration" twice with the axis back as before).
            names = list(profile.attrs.get(LIST_OF_OPERATIONS_METADATA_KEY, []) or [])
            if "energy_calibration" in names:
                del names[len(names) - 1 - names[::-1].index("energy_calibration")]
                profile.attrs = {**profile.attrs, LIST_OF_OPERATIONS_METADATA_KEY: names}
        else:
            profile.attrs = append_operation_name(dict(profile.attrs), "energy_calibration")
        item.profile = profile
        x_label = self._profile_axis_label(profile)
        for viewer in self._saved_profile_viewers_for_item(item.item_id):
            viewer.set_profile(values, profile.values, x_label=x_label)
        self._refresh_added_curves(item)
        self._refresh_data_editor(item)
        self._refresh_profile_overviews({item.item_id})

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

    # ------------------------------------- calibration from a profile window
    def _is_energy_curve(self, target) -> bool:
        """A curve on an energy axis (binding, kinetic or photon energy,
        the start voltage): Process ▾ > Calibrate energy… belongs to these."""
        if self._is_xps_curve(target):
            return True
        labels = [self._profile_target_axis_labels(target)[0]]
        plot_widget = getattr(target, "plot_widget", None)
        if plot_widget is not None:  # the axis name the graph shows
            labels.append(plot_widget.getPlotItem().getAxis("bottom").labelText)
        text = " ".join(ec.without_accents(label) for label in labels)
        return bool(
            re.search(r"energ|ενεργ|photon|\bev\b|\bstv\b|start voltage|hν|\bhv\b", text)
        )

    def open_profile_calibration(self, target) -> None:
        """Process ▾ > Calibrate energy… of a profile window: the Calibrate
        dialog on its curve. Without a fit, the lines are found in the data
        (one peak fitted near each reference line, and the strongest peak)
        and the Fermi edge in the part of the curve shown; the shift moves
        the energy axis of the curve's dataset (the image stack of a Z
        profile, a saved profile) and the open fits of it."""
        dataset_id, note = self._profile_target_dataset(target)
        dataset = self.experiment.get(dataset_id) if dataset_id else None
        if dataset is None or note:
            QMessageBox.information(
                target, "Calibrate energy",
                note or "This spectrum has no dataset with an energy axis to move.",
            )
            return
        x_values, y_values, _extra = target._operation_profile_data()
        x = x_as_shown(target.plot_widget, x_values)
        y = np.asarray(y_values, dtype=np.float64)
        if x.ndim != 1 or y.shape != x.shape or np.count_nonzero(
            np.isfinite(x) & np.isfinite(y)
        ) < 5:
            QMessageBox.information(
                target, "Calibrate energy", "The curve has too few points to calibrate."
            )
            return
        x_label, _y_label = self._profile_target_axis_labels(target)
        axis = guess_axis_mode(x_label)
        # In eV, as the dialog's references (a keV axis took eV shifts).
        per_unit = ev_per_unit(x_label)
        x = x * per_unit
        plot = target.plot_widget.getPlotItem()
        shown = (np.nanmin(x), np.nanmax(x))
        if shows_own_x(plot):  # (not the frequencies of a Fourier transform)
            shown = tuple(per_unit * value for value in shown_values(plot)[0])
        fermi = None
        if axis != "xas":
            # "Energy (eV)" does not say on which side of the edge the
            # electrons are: the data do (here is no Axis to choose).
            named = ec.energy_axis_kind(x_label)

            def fermi() -> ec.FermiEdge:
                return ec.fermi_edge(
                    x, y, binding_energy=named != "kinetic" and not (named is None and ec.from_fermi_level(x_label)),
                    sure=named is not None, fit_range=shown,
                )
        dialog = CalibrateDialog(
            self._profile_target_label(target),
            ec.data_lines(x, y, axis),
            axis=axis,
            fermi=fermi,
            dataset_name=dataset.name,
            line_label="Line in the data",
            no_line="No peak found in the curve",
            fermi_where="in the part of the curve shown",
            apply_choices=("dataset",),
            parent=target,
        )
        if not run_dialog(dialog):
            return
        self.apply_profile_calibration(target, dialog.calibration(), dataset_id, per_unit=per_unit)

    def apply_profile_calibration(
        self, target, calibration: Calibration, dataset_id: str, *, per_unit: float = 1.0
    ) -> None:
        """Move the energy axis of ``dataset_id`` by ``calibration.shift``
        (noted in its metadata), and the open fits of it; one step of
        ``target``'s Undo (⌘Z, Edit > Undo)."""
        shift_ev = float(calibration.shift)
        delta = shift_ev / float(per_unit or 1.0)  # in the axis's unit (eV per unit: 1000 in keV)
        dataset = self.experiment.get(dataset_id)
        if dataset is None or not np.isfinite(delta) or delta == 0.0:
            return
        self._calibration_count += 1
        number = self._calibration_count
        record = dict(
            calibration.record(),
            applied_to="dataset",
            profile=self._profile_target_label(target),
            shift_axis=delta,
            id=uuid4().hex,
            created_utc=datetime.now(timezone.utc).isoformat(),
        )
        self._calibrations[number] = {
            "delta": delta,
            "shift_ev": shift_ev,
            "record": record,
            "actions": [("axis", dataset_id), ("note", dataset_id)],
            "applied": False,
        }
        self._step_calibration(number, undo=False)
        for window in self.peak_fit_windows:
            if self._fits_on_axis(window, dataset_id):
                window.shift_energies(delta)
        self._profile_calibration_steps(target).add(number)
        self.statusBar().showMessage(
            f"Shifted the energies of every spectrum of {dataset.name} by "
            f"{signed(shift_ev)} eV; {native_shortcut_text('Ctrl+Z')} takes it back."
            + self._left_behind(dataset_id)
        )

    def _profile_calibration_steps(self, target) -> CalibrationSteps:
        """The calibrations made from a profile window, for its Undo."""
        steps = getattr(target, "calibration_steps", None)
        if steps is None:
            steps = CalibrationSteps(
                target.plot_widget.marquee,
                lambda number, undo: self._step_profile_calibration(number, undo),
            )
            target.calibration_steps = steps
        return steps

    def _step_profile_calibration(self, number: int, undo: bool) -> None:
        entry = self._calibrations.get(number)
        if entry is None:
            return
        if not self._step_calibration(number, undo=undo):
            return  # said there
        item = self.experiment.get(entry["actions"][0][1])
        of = f" of {item.name}" if item is not None else ""
        self.statusBar().showMessage(
            f"{'Took back' if undo else 'Made again'} the energy calibration{of} "
            f"({signed(entry.get('shift_ev', entry['delta']))} eV)."
        )

    # ------------------------------------------------------------- fit maps
    def _stack_of(self, dataset_id: str | None) -> ExperimentItem | None:
        """The image stack of a spectrum's dataset: itself, or the one a
        saved profile was taken from; None when it is not there."""
        item = self.experiment.get(str(dataset_id or ""))
        if item is not None and item.profile is not None:
            metadata = stored_analysis_metadata(item)
            source = metadata.get("source") if isinstance(metadata, dict) else None
            item = self.experiment.get(str(source.get("item_id"))) if isinstance(source, dict) else None
        return item if item is not None and item.is_image else None

    def _axis_calibration(self, item: ExperimentItem) -> float:
        """How far calibrations have moved the energies of a dataset from
        those measured (eV), by its metadata. A profile of a stack has those
        of the stack as it was then: it is compared with the stack's axis."""
        stack = self._stack_of(item.item_id)
        if item.profile is not None and stack is not None:
            axis = item.profile.dims[0]
            apart = None
            if axis in item.profile.coords and item.profile.sizes[axis] == stack.stack.n_images:
                apart = np.asarray(item.profile.coords[axis], dtype=np.float64) - stack.stack.z_coords
            if apart is not None and np.ptp(apart) <= 1e-6 * np.ptp(stack.stack.z_coords):
                return float(np.mean(apart)) + self._axis_calibration(stack)
        return self._noted_shift(item)

    @staticmethod
    def _noted_shift(item: ExperimentItem) -> float:
        """What the calibration notes of a dataset say its axis was moved by."""
        attrs = item.profile.attrs if item.profile is not None else item.stack.data_array.attrs
        return sum(
            # In the axis's unit (notes before 22 December 2026: eV axes).
            float(note.get("shift_axis", note.get("shift_ev", 0.0)))
            for note in attrs.get(CALIBRATION_METADATA_KEY) or []
            if note.get("applied_to") == "dataset"  # the others left the axis as it was
        )

    def _measured_energies(self, item: ExperimentItem) -> np.ndarray:
        """The energies of a stack's layers without the calibrations made."""
        return np.asarray(item.stack.z_coords, dtype=np.float64) - self._axis_calibration(item)

    def _own_layer_energies(self, window: PeakFitWindow, item: ExperimentItem) -> np.ndarray | None:
        """The energies the window's spectrum was fitted on, one a layer, when
        ``item`` is the stack its Z profile was taken from."""
        taken = getattr(window, "layer_energies", None)
        if (
            taken is not None
            and taken[0] == window.dataset_id == item.item_id
            and taken[1].size == taken[2].size == item.stack.n_images
        ):
            # Compared as measured: a calibration since moved the axis, and
            # layers turned round then kept the energies of the old order.
            # (Kinetic energies put on binding ones can have the numbers of
            # layers turned round, but the layers stayed.)
            before, now = taken[2], self._measured_energies(item)
            alike = partial(np.allclose, now, rtol=0.0, atol=1e-6 * np.ptp(before))
            turned = (
                alike(before[::-1]) and not alike(before)
                and ec.unlike_energies(taken[3], item.stack.axis_label("z")) is None
            )
            return taken[1][::-1] if turned else taken[1]
        return None

    def _fit_map_energies(self, window: PeakFitWindow, item: ExperimentItem) -> np.ndarray:
        """The energies of a stack on the scale of the window's spectrum, in
        its unit (a stack in meV is not one in eV with the same numbers):
        moved by what calibrations moved that by, also those of its dataset
        before the window was opened, less what they moved the stack's own
        axis by."""
        taken = self._own_layer_energies(window, item)
        if taken is not None:
            # A Z scale set in the Z profile window is in them; the stack's own
            # axis knows nothing of it (areas came out 10 % off for 0.5 eV,
            # without a word).
            return taken + window.energy_shift()
        dataset = self.experiment.get(str(window.dataset_id or ""))
        scale = self._to_window_unit(window, item)
        if dataset is None:
            offset = window.energy_shift()
        else:
            offset = (
                window.spectrum_offset()
                + self._axis_calibration(dataset) * self._to_window_unit(window, dataset)
                - self._axis_calibration(item) * scale
            )
        return np.asarray(item.stack.z_coords, dtype=np.float64) * scale + offset

    def _to_window_unit(self, window: PeakFitWindow, item: ExperimentItem) -> float:
        """What the energies of a dataset are multiplied by to be in the unit
        the window's fit is in: eV when its axis names none, as its ΔE and its
        backgrounds take it (1 where the dataset names none)."""
        units = item.stack.axis_units("z") if item.stack is not None else self._profile_x_unit(item.profile)
        return unit_scale(units, window.energy_unit()) or 1.0

    def _fit_map_stacks(self, window: PeakFitWindow, model: pf.FitModel) -> list[StackChoice]:
        """The image stacks with at least three energies in the fit range. Not
        one of other energies by its name: a fit over the start voltage found
        its lines on the stack put on binding energies since, where these have
        the same numbers (Si 2p at 200 eV), and mapped nonsense."""
        low, high = sorted(float(v) for v in model.fit_range)
        fitted_on = ec.energy_axis_kind(window._x_label)
        stacks: list[tuple[ExperimentItem, tuple[int, ...]]] = []
        for item in self.experiment.items():
            if not item.is_image or item.kind == "backup":
                continue
            shape = tuple(int(n) for n in item.stack.data.shape)
            if len(shape) != 3 or shape[0] < 3 or complex_data.is_complex(item.stack.data):
                continue
            if (
                fitted_on
                and ec.energy_axis_kind(item.stack.axis_label("z")) not in (fitted_on, None)
                # (Its own stack, whatever its axis is called since.)
                and self._own_layer_energies(window, item) is None
            ):
                continue
            x = self._fit_map_energies(window, item)
            if np.count_nonzero(within(x, low, high)) < 3:
                continue
            stacks.append((item, shape))
        labels = self.experiment.list_names(item for item, _shape in stacks)
        return [
            StackChoice(item.item_id, item.name, shape, label)
            for (item, shape), label in zip(stacks, labels)
        ]

    def open_fit_maps(self, window: PeakFitWindow) -> None:
        """Fit maps: the window's model in every pixel of an energy stack;
        ask how (the dialog), then fit in the background."""
        title = "Fit maps"
        model = window.map_model()
        if model is None:
            QMessageBox.information(
                window, title, "Run the fit first: every pixel starts from the window's fit."
            )
            return
        if all(component.is_step for component in model.components):
            QMessageBox.information(window, title, "The model has no peak to map.")
            return
        if window._normalization is not None and model.background in (
            "shirley", "shirley_data", "tougaard_data"
        ):
            # The pixels are fitted as measured: this background, made on
            # the measured spectrum, is not the one of the normalized
            # spectrum, and the areas came out wrong (even negative).
            QMessageBox.information(
                window,
                title,
                f"Fit maps of a normalized spectrum cannot use the "
                f"{pf.BACKGROUND_LABELS[model.background]} background: each pixel is "
                "fitted as measured, where that background differs from the one of the "
                "normalized spectrum. Choose Linear, Constant, None or Edge steps, or "
                "untick Normalize, and run the fit again.",
            )
            return
        stacks = self._fit_map_stacks(window, model)
        if not stacks:
            QMessageBox.information(
                window,
                title,
                "Fit maps need an image stack with at least three of its energies "
                "in the fit range.",
            )
            return
        own = self._stack_of(window.dataset_id)
        dialog = FitMapsDialog(
            model,
            stacks,
            current=own.item_id if own is not None else None,
            trial=lambda item_id, options: self._try_fit_maps(window, model, item_id, options),
            unit=window.energy_unit(),
            parent=window,
        )
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        choice = dialog.choice()
        dialog.deleteLater()
        if accepted:
            self._run_fit_maps(window, model, choice)

    def _try_fit_maps(
        self, window: PeakFitWindow, model: pf.FitModel, item_id: str, options: fm.FitMapOptions
    ) -> str:
        """Fit a few of the pixels that would be kept, spread over the
        image; say how long all would take, and their area %."""
        item = self.experiment.get(item_id)
        if item is None or not item.is_image:
            return "The stack is no longer there."
        x = self._fit_map_energies(window, item)
        data = bin_stack(item.stack.data, options.binning)
        _layers, rows, columns = data.shape
        low, high = sorted(float(v) for v in model.fit_range)
        sums = np.zeros((rows, columns))
        counts = np.zeros((rows, columns))
        for layer in np.flatnonzero(np.isfinite(x) & within(x, low, high)):
            values = np.asarray(data[layer], dtype=np.float64)
            good = np.isfinite(values)
            sums += np.where(good, values, 0.0)
            counts += good
        signal = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan).ravel()
        kept = np.flatnonzero(fm.kept_pixels(signal, options.leave_out))
        if not kept.size:
            return "The stack has no data in the fit range."
        picks = np.unique(
            kept[np.linspace(0, kept.size - 1, min(TRIAL_PIXELS, kept.size)).round().astype(int)]
        )
        row_index, column_index = np.unravel_index(picks, (rows, columns))
        sample = np.asarray(data[:, row_index, column_index])[:, np.newaxis, :]
        start = time.perf_counter()
        maps = fm.fit_maps(model, x, sample, replace(options, binning=1, leave_out=0.0))
        elapsed = time.perf_counter() - start
        text = f"Tried {picks.size} pixels in {elapsed:.2f} s"
        said = maps.remarks(window.energy_unit())
        if said:
            text += f" ({', '.join(said)})"
        if maps.linear:
            text += f": all {spaced(kept.size)} are solved together, in seconds."
        else:
            text += f": all {spaced(kept.size)} take {duration(elapsed / picks.size * kept.size)}."
        shares = [
            f"{key[: -len(' area %')]} {np.nanmean(values):.0f} %"
            for key, values in maps.maps.items()
            if key.endswith(" area %") and np.any(np.isfinite(values))
        ]
        if shares:
            text += " Area % there: " + ", ".join(shares) + "."
        return text

    def _run_fit_maps(self, window: PeakFitWindow, model: pf.FitModel, choice: FitMapsChoice) -> None:
        item = self.experiment.get(choice.item_id)
        if item is None or not item.is_image:
            return
        self._fit_map_runs += 1
        task_id = f"fit_maps_{self._fit_map_runs}"
        label = f"Fit maps of {item.name}"
        experiment = self.experiment
        x = self._fit_map_energies(window, item)
        offset = float(x[0] - float(np.asarray(item.stack.z_coords)[0]) * self._to_window_unit(window, item))
        energy_unit = window.energy_unit()
        if energy_unit.casefold() == "index":
            energy_unit = "eV"
        data = item.stack.data
        # The stack and chunk the maps are made of: the user may crop it or
        # step to another chunk meanwhile (the save then failed, or recorded
        # the chunk shown at the end).
        stack_then = item.stack
        chunks_then = [int(item.current_chunk)] if item.is_4d else None
        folder_then = self.experiment.current_folder_id
        source = window.source_name
        self.task_center.update_task(task_id, label, 0, 1)
        self.statusBar().showMessage(f"{label}…")
        progress = Progress(
            lambda done, total: self.task_center.update_task(task_id, label, done, total),
            self,
        )

        def work() -> fm.FitMaps:
            return fm.fit_maps(
                model, x, data, choice.options,
                progress=lambda done, total: progress.changed.emit(int(done), int(total)),
                # Another experiment opened: stop, nothing will be saved.
                cancelled=lambda: self.experiment is not experiment,
            )

        @keys_wait()
        def done(maps, error) -> None:
            if self._saving:  # change nothing while the experiment is written
                QTimer.singleShot(250, lambda: done(maps, error))
                return
            if job in self._background_calls:
                self._background_calls.remove(job)
            job.deleteLater()
            progress.deleteLater()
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
                QMessageBox.warning(self, "Fit maps", f"No maps were made:\n{error}")
                return
            try:
                folder = self._save_fit_maps(
                    maps, item, model, choice, offset, source, energy_unit, stack=stack_then, chunks=chunks_then,
                    parent_id=self._folder_of_start(folder_then),
                )
            except Exception as exc:  # the task must not stay "running"
                logging.getLogger(__name__).exception("Saving fit maps failed")
                self.task_center.update_task(task_id, label, 0, 1, state="failed")
                QMessageBox.warning(self, "Fit maps", f"The maps could not be saved:\n{exc}")
                return
            self.task_center.update_task(task_id, label, 1, 1, state="finished")
            kept = int(np.count_nonzero(maps.kept))
            message = (
                f"Saved fit maps in {self.experiment.folder_path(folder.folder_id)} "
                f"({kept} of {maps.kept.size} pixels fitted"
            )
            said = maps.remarks(energy_unit)
            self.statusBar().showMessage(", ".join([message, *said]) + ")")

        job = BackgroundCall(work, on_done=done, parent=self)
        self._background_calls.append(job)
        job.start()

    def _new_folder(self, name: str, parent_id: str | None = None):
        """A new folder in the current one, or in ``parent_id`` (a number
        added when the name is taken)."""
        parent_id = parent_id or self.experiment.current_folder_id
        taken = {folder.name.casefold() for folder in self.experiment.folders(parent_id)}
        chosen, number = name, 2
        while chosen.casefold() in taken:
            chosen = f"{name} {number}"
            number += 1
        return self.experiment.create_folder(chosen, parent_id=parent_id)

    def _save_fit_maps(
        self,
        maps: fm.FitMaps,
        item: ExperimentItem,
        model: pf.FitModel,
        choice: FitMapsChoice,
        offset: float,
        source: str,
        energy_unit: str,
        *,
        stack: ImageStack | None = None,
        chunks: list[int] | None = None,
        parent_id: str | None = None,
    ):
        """The chosen maps as images in a new folder, on the x and y of
        ``stack`` (the one the maps were made of; the item's by default;
        binned: the mean of each block), each with how it was made.
        ``energy_unit``: that of the fit, and so of the positions."""
        stack = item.stack if stack is None else stack

        def units_of(kind: str) -> str:
            return energy_unit if kind == "position" else FIT_MAP_UNITS.get(kind, "")

        rows, columns = maps.kept.shape
        binning = maps.binning
        coords = stack.data_array.coords
        folder = self._new_folder(choice.folder, parent_id)

        def binned(axis: str, count: int) -> xr.DataArray:
            values = np.asarray(coords[axis].values, dtype=np.float64)
            values = values[: count * binning].reshape(count, binning).mean(axis=1)
            return xr.DataArray(values, dims=(axis,), attrs=dict(coords[axis].attrs))

        y, x = binned("y", rows), binned("x", columns)
        record = {
            "fit": source,
            "model": pf.model_to_record(model),
            "options": asdict(choice.options),
            "linear": bool(maps.linear),
            "binning": int(binning),
            "kept_pixels": int(np.count_nonzero(maps.kept)),
            "pixels": int(maps.kept.size),
            "failed_pixels": int(maps.failed),
            **({"pixels_at_an_end": int(maps.at_end)} if maps.at_end else {}),
            **({"pixels_with_unsure_background": int(maps.unsure_background)} if maps.unsure_background else {}),
            **({"pixels_with_an_undetermined_line": int(maps.undetermined)} if maps.undetermined else {}),
            **({"pixels_with_lines_of_both_signs": int(maps.both_signs)} if maps.both_signs else {}),
            **({"pixels_of_changing_camera_pixels": int(maps.changing)} if maps.changing else {}),
            "energy_offset": float(offset),
            "energy_unit": energy_unit,
        }
        for key, values in maps.maps.items():
            kind = fit_map_kind(key)
            if kind not in choice.maps:
                continue
            name = fit_map_name(key)
            data_array = xr.DataArray(
                np.asarray(values, dtype=np.float64)[np.newaxis],
                dims=("z", "y", "x"),
                coords={
                    "z": xr.DataArray(
                        [0.0], dims=("z",), attrs={"long_name": "layer", "units": "index"}
                    ),
                    "y": y,
                    "x": x,
                },
                attrs={"quantity": maps.labels.get(key, key), "units": units_of(kind)},
                name=name,
            )
            map_stack = ImageStack.from_xarray(data_array, name=name, source_path=stack.source_path)
            self._record_image_operation(
                map_stack, item, "peak_fit_maps", function_name="fit_maps", map=key,
                **({"chunks": chunks} if chunks is not None else {}), **record
            )
            self.experiment.add_stack(
                map_stack, name=name, kind="fit map", derived=True, parent_id=folder.folder_id
            )
        self._refresh_browser(select_id=folder.folder_id)
        return folder
