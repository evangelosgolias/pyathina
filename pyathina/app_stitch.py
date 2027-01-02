"""Stitching overlapping spectra: the layers of a dispersive stack along the
line of its XPS profile window, or spectra selected in the Data Browser, and
saving the result. MainWindow takes these methods from :class:`StitchMixin`; the
window is :mod:`pyathina.stitch_window`, the calculation
:mod:`pyathina.stitch_spectra`.
"""

from __future__ import annotations

import math
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from functools import partial

import numpy as np
import xarray as xr
from PyQt6.QtWidgets import QMessageBox

from pyathina.analysis import (
    ANALYSIS_METADATA_KEY,
    PROFILE_OPERATION_METADATA_KEY,
    get_analysis_metadata,
    line_profile_data_array,
)
from pyathina.app_xps_profiles import XPS_MIN_BINDING_ENERGY_EV
from pyathina.energy_calibration import energy_axis_kind, ev_per_unit, from_fermi_level
from pyathina.experiment import ExperimentItem
from pyathina.formatting import axis_unit, no_unit
from pyathina.layer_places import layer_ids
from pyathina.models import ev_in
from pyathina.profile_sampling import sample_xps_profile_from_points
from pyathina.spectrum_sets import with_step_named
from pyathina.stitch_spectra import MOST_WINDOWS, Stitched, Window
from pyathina.stitch_window import StartVoltagesDialog, StitchSource, StitchWindow, places_before
from pyathina.ui_features import run_dialog
from pyathina.window_placement import place_beside
from pyathina.xpsprofile import XPS_DEFAULTS, XPSProfileWindow, xps_axis_label, xps_binding_energy_axis

TITLE = "Stitch Spectra"
TOO_MANY = f"{{}}. Stitching is for {MOST_WINDOWS} windows or fewer, one for each start voltage."
KINDS = {
    "binding": "binding energies", "kinetic": "kinetic energies", "xas": "photon energies",
    "fermi": "energies from the Fermi level", None: "energies that its axis does not name",
}


class StitchMixin:
    """Several overlapping spectra as one."""

    def _init_stitch(self) -> None:
        self.stitch_windows: list[StitchWindow] = []

    def open_stitch_spectra(self) -> None:
        """The layers of the XPS profile in front, else the spectra selected
        in the Data Browser."""
        front = self._front_window()
        if isinstance(front, XPSProfileWindow):
            self.open_stitch_layers(front)
            return
        items = [self.experiment.get(item_id) for item_id in self.workspace.selected_item_ids()]
        ids = [item.item_id for item in items if item is not None and item.is_line_profile]
        if len(ids) < 2:
            QMessageBox.information(
                self,
                TITLE,
                "Select two or more spectra with overlapping energies in the Data Browser.\n\n"
                "For a stack of dispersive images at several start voltages: open its XPS profile, set the XPS "
                "scale, draw the line, and press Stitch Layers….",
            )
            return
        if len(ids) > MOST_WINDOWS:
            QMessageBox.information(self, TITLE, TOO_MANY.format(f"{len(ids)} spectra are selected"))
            return
        self._show_stitch_window(partial(self._spectra_to_stitch, ids), self._save_stitched_spectra)

    def _show_stitch_window(self, take, save, **options) -> StitchWindow | None:
        try:
            take()
        except ValueError as exc:
            QMessageBox.information(self, TITLE, str(exc))
            return None
        window = StitchWindow(take, save, parent=self, **options)
        window.closed.connect(self._remove_stitch_window)
        self.stitch_windows.append(window)
        place_beside(window, self._placement_anchor())
        window.show()
        window.raise_()
        window.activateWindow()
        return window

    def _remove_stitch_window(self, window: StitchWindow) -> None:
        if window in self.stitch_windows:
            self.stitch_windows.remove(window)

    # ------------------------------------------------- the layers of a stack
    def open_stitch_layers(self, profile: XPSProfileWindow) -> None:
        """Stitch Layers… in an XPS profile window: its line and calibration on
        every layer."""
        item = self.experiment.get(self._profile_window_source_id(profile))
        if item is None or item.stack is None or profile.xps_scale() is None or profile._line_points is None:
            QMessageBox.information(self, TITLE, "Set the XPS scale and draw the line first.")
            return
        if item.stack.n_images < 2:
            QMessageBox.information(
                self,
                TITLE,
                "This image has one layer. Make a stack of the images at all start voltages first, or save an XPS "
                "profile of each and select them in the Data Browser.",
            )
            return
        if item.stack.n_images > MOST_WINDOWS:
            QMessageBox.information(self, TITLE, TOO_MANY.format(f"This stack has {item.stack.n_images} layers"))
            return
        for window in self.stitch_windows:
            if window.property("stitched_profile") is profile:
                window.refresh()
                window.raise_()
                window.activateWindow()
                return
        if self._layer_start_voltages(profile, item) is None and not self._ask_start_voltages(profile):
            return
        window = self._show_stitch_window(
            partial(self._layers_to_stitch, profile),
            self._save_stitched_layers,
            start_voltages=partial(self._ask_start_voltages, profile),
        )
        if window is not None:
            window.setProperty("stitched_profile", profile)

    def _layer_start_voltages(self, profile: XPSProfileWindow, item: ExperimentItem) -> tuple[list[float], str] | None:
        """The start voltage of each layer, and a word on them: those typed for
        the layers, else those recorded; None where a layer has none, or all have
        the same."""
        count = item.stack.n_images
        shown, stv = min(profile.spin_layer.value(), count - 1), profile.xps_scale().start_voltage
        typed = self._typed_start_voltages(profile, item)
        if typed is not None:
            said = "The start voltages were typed."
            if not math.isclose(typed[shown], stv, abs_tol=1e-6):
                said += f" STV in the XPS profile is another one for layer {shown} ({stv:.6g} V): it does not count here."
            return typed, said
        found = [self._default_xps_start_voltage(item, layer) for layer in range(count)]
        if None in found or len(set(found)) < 2:
            return None
        # Another one typed for the layer shown: the energy scale is off by as
        # much, for every layer.
        moved = stv - found[shown]
        if math.isclose(moved, 0.0, abs_tol=1e-6):
            return found, ""
        return [value + moved for value in found], (
            f"STV was typed, {moved:+.4g} V from the recorded one: every layer is moved by that.".replace("-", "−")
        )

    def _typed_start_voltages(self, profile: XPSProfileWindow, item: ExperimentItem) -> list[float] | None:
        """The start voltages typed for the layers as they stand now: each
        goes with its layer. None: not typed, or not for every layer."""
        voltages = profile.typed_start_voltages
        if voltages is None:
            return None
        ids = layer_ids(item.stack)
        # Layers that are alike are told apart by their order only: with
        # fewer or more of them, which one has which voltage is not known.
        now, then = (Counter(values for values, _number in some) for some in (ids, profile.typed_layers))
        if any(now[values] != then[values] > 0 and max(now[values], then[values]) > 1 for values in now):
            return None
        for one, place in zip(ids, places_before(ids, profile.typed_layers)):
            if one not in voltages and place is not None:  # its values were changed
                voltages[one] = voltages[profile.typed_layers[place]]
        if not all(one in voltages for one in ids):
            return None
        profile.typed_layers = ids
        return [voltages[one] for one in ids]

    def _ask_start_voltages(self, profile: XPSProfileWindow) -> bool:
        item = self.experiment.get(self._profile_window_source_id(profile))
        if item is None or item.stack is None:
            return False
        known = self._layer_start_voltages(profile, item)
        dialog = StartVoltagesDialog(
            item.stack.n_images, None if known is None else known[0], self._front_window() or self
        )
        if not run_dialog(dialog):
            return False
        profile.typed_layers = layer_ids(item.stack)
        profile.typed_start_voltages = dict(zip(profile.typed_layers, dialog.voltages()))
        return True

    def _number_of_every_layer(self, profile: XPSProfileWindow, item: ExperimentItem, key: str) -> list[float]:
        """A number of the energy scale for each layer, as the XPS profile has
        it when that layer is shown. Binding energies need the work function."""
        spin, layers = profile.energy_spins[key], range(item.stack.n_images)
        if key in profile.typed_energies:  # stays for every layer
            return [spin.value() for _layer in layers]
        found = [self._xps_number_of_layer(profile, item, layer, key)[0] for layer in layers]
        needed = key in profile.xps_scale().numbers()
        if None in found and needed:
            raise ValueError(
                f"No {key.replace('_', ' ')} is recorded for {self._layers_named(found, None)}, and other layers have "
                "different ones. Type it in the XPS profile: it then holds for all layers."
            )
        return [round(XPS_DEFAULTS[key] if value is None else value, spin.decimals()) for value in found]

    @staticmethod
    def _layers_named(values: list, wanted) -> str:
        layers = [str(layer) for layer, value in enumerate(values) if value == wanted]
        return f"layer{'s' * (len(layers) > 1)} {', '.join(layers)}"

    def _layers_to_stitch(self, profile: XPSProfileWindow) -> StitchSource:
        """The spectra of all layers along the line of an XPS profile window."""
        item = self.experiment.get(self._profile_window_source_id(profile))
        scale = profile.xps_scale()
        if item is None or item.stack is None or scale is None or profile._line_points is None:
            raise ValueError("The XPS profile of these layers is gone.")
        known = self._layer_start_voltages(profile, item)
        if known is None:
            raise ValueError("The start voltages of the layers are not known: press Start Voltages….")
        voltages, note = known
        stack = self._values_stack(item, self._display_for_profile_window(profile))
        count = stack.n_images
        width = self._window_profile_width(profile)
        mode = scale.normalized_mode()
        photon = self._number_of_every_layer(profile, item, "photon_energy")  # 0 where there is none
        per_pixel = self._number_of_every_layer(profile, item, "energy_per_pixel")
        work = self._number_of_every_layer(profile, item, "work_function")
        scales = [
            replace(scale, start_voltage=v, photon_energy=hv, energy_per_pixel=step, work_function=wf)
            for v, hv, step, wf in zip(voltages, photon, per_pixel, work)
        ]
        samples = [
            sample_xps_profile_from_points(stack, layer, *profile._line_points, width_px=width, scale=one)
            for layer, one in enumerate(scales)
        ]
        notes = [note] if note else []
        energies = [sample.kinetic_energy for sample in samples]
        if mode == "BE":
            energies = [
                xps_binding_energy_axis(kinetic, photon_energy=one.photon_energy, work_function=one.work_function)
                for kinetic, one in zip(energies, scales)
            ]
            if min(float(np.min(one)) for one in energies) < XPS_MIN_BINDING_ENERGY_EV:
                energies, mode = [sample.kinetic_energy for sample in samples], "KE"
                why = (
                    f"no photon energy is recorded for {self._layers_named(photon, 0.0)}" if 0.0 in photon
                    else f"binding energies would go below {XPS_MIN_BINDING_ENERGY_EV:g} eV"
                )
                notes.append(f"Kinetic energies: {why}.")
        places = np.linspace(-1.0, 1.0, energies[0].size)
        windows = [
            Window(energy, sample.profile, f"Layer {layer} ({voltage:.6g} V)", places)
            for layer, (energy, sample, voltage) in enumerate(zip(energies, samples, voltages))
        ]
        return StitchSource(
            f"{self._part_name(item, self._display_for_profile_window(profile))} · {count} layers",
            windows, xps_axis_label(mode), photon if mode == "KE" else [], notes,
            {
                "start_voltages_V": [float(value) for value in voltages],
                "photon_energies_eV": [float(value) for value in photon],
                # One number where all layers have the same.
                "energy_per_pixel_eV": per_pixel if len(set(per_pixel)) > 1 else per_pixel[0],
                "work_function_eV": work if len(set(work)) > 1 else work[0],
            },
            (item.item_id, mode, scales, samples, self._part_name(item, self._display_for_profile_window(profile))),
            layer_ids(item.stack),
        )

    def _save_stitched_layers(self, source: StitchSource, result: Stitched, record: dict) -> str:
        item_id, mode, scales, samples, name = source.keep
        item = self.experiment.get(item_id)
        if item is None:
            return "The stack is no longer in the Data Browser."
        layer = result.used[result.fixed]
        metadata = self._xps_profile_metadata(
            item, layer, samples[layer], scales[layer], mode, layers=list(result.used),
            profile_operation=record,
        )
        # As an XPS profile has them: from low to high kinetic energy.
        turn = slice(None, None, -1 if mode == "BE" else 1)
        profile = line_profile_data_array(
            result.energy[turn], result.values[turn], metadata=metadata,
            distance_attrs=metadata["result"]["distance_axis_attrs"],
        )
        saved = self._save_line_analysis(profile, name=f"{name}_stitched", kind="line profile")
        self._refresh_profile_overview_for_metadata(self._annotate_saved_analysis(saved, show_on_source=False))
        self.display_experiment_item(saved.item_id)
        return f"Saved as {saved.name}."

    # ------------------------------------------------------------ the spectra
    def _spectra_to_stitch(self, ids: list[str]) -> StitchSource:
        """Spectra of the Data Browser, all with energies of one kind, in eV."""
        items = [item for item in map(self.experiment.get, ids) if item is not None]
        if len(items) < 2:
            raise ValueError("The spectra are no longer in the Data Browser.")
        spectra = [self._set_spectrum(item.item_id) for item in items]
        names = self.experiment.list_names(items)
        kinds = []
        for name, spectrum in zip(names, spectra):
            label = spectrum.x_label
            unit, kind = axis_unit(label).strip(), energy_axis_kind(label)
            kind = "fermi" if from_fermi_level(label) else kind
            if not (ev_in(unit) or (kind and (no_unit(unit) or unit == "V"))):
                raise ValueError(f"{name} has no energy axis ({label}).")
            kinds.append(kind)
        for name, kind in zip(names, kinds):
            if kind != kinds[0]:
                raise ValueError(
                    f"{names[0]} has {KINDS[kinds[0]]}, {name} has {KINDS[kind]}: these cannot be stitched. "
                    "The name of the axis says which they are (Data > Change Scaling…)."
                )
        windows = [
            Window(spectrum.x * ev_per_unit(spectrum.x_label), spectrum.y, name)
            for name, spectrum in zip(names, spectra)
        ]
        photon = [one.photon_energy for one in spectra] if kinds[0] == "kinetic" else []
        label = {
            "binding": "Binding Energy", "kinetic": "Kinetic Energy", "xas": "Photon Energy", "fermi": "E − E_F",
        }.get(kinds[0], "Energy")
        return StitchSource(
            f"{names[0]} and {len(names) - 1} more" if len(names) > 2 else " and ".join(names),
            windows, f"{label} (eV)", photon, keep=[item.item_id for item in items],
            ids=[item.item_id for item in items],
            units=[str(item.profile.attrs.get("units") or "").strip() for item in items],
        )

    def _save_stitched_spectra(self, source: StitchSource, result: Stitched, record: dict) -> str:
        """A spectrum like the fixed one: its axis with its name and unit, and
        its history with what was done."""
        base_id = source.keep[result.used[result.fixed]]
        base = self.experiment.get(base_id)
        if base is None:
            return "The fixed spectrum is no longer in the Data Browser."
        spectrum = self._set_spectrum(base_id)
        record["input_profiles"] = [
            {"variable": f"w{number}", "item_id": source.keep[index], "name": source.windows[index].name}
            for number, index in enumerate(result.used, start=1)
        ]
        energy, values = result.energy / ev_per_unit(spectrum.x_label), result.values
        if spectrum.x[0] > spectrum.x[-1]:
            energy, values = energy[::-1], values[::-1]
        attrs = deepcopy(dict(base.profile.attrs))
        metadata = get_analysis_metadata(base)
        if isinstance(metadata, dict):
            metadata = deepcopy(metadata)
            metadata["parameters"] = {**metadata.get("parameters", {}), "profile_operation": record}
            attrs[ANALYSIS_METADATA_KEY] = metadata
        else:
            attrs[PROFILE_OPERATION_METADATA_KEY] = record
        axis = base.profile.dims[0]
        profile = xr.DataArray(
            np.array(values), dims=(axis,), attrs=attrs, name=base.profile.name,
            coords={axis: xr.DataArray(
                np.array(energy), dims=(axis,),
                attrs=deepcopy(dict(base.profile.coords[axis].attrs)) if axis in base.profile.coords else {},
            )},
        )
        with_step_named(profile, base, record)
        saved = self._save_line_analysis(profile, name=f"{base.name}_stitched", kind=base.kind)
        if isinstance(metadata, dict):
            self._refresh_profile_overview_for_metadata(self._annotate_saved_analysis(saved, show_on_source=False))
        self.display_experiment_item(saved.item_id)
        return f"Saved as {saved.name}."
