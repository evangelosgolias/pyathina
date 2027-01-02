"""XPS profiles: a line along the dispersion of an image as a spectrum, its
energy scale (two markers for its direction and its middle, the energy per
pixel, the start voltage and photon energy of the layer shown, the work
function), the marker that shows where an energy lies on the image, and XPS
profiles from saved settings. MainWindow takes these methods from
:class:`XPSProfilesMixin`.
"""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import replace
from functools import partial

import numpy as np
from PyQt6.QtCore import QPointF
from PyQt6.QtWidgets import QMessageBox

from pyathina.analysis import (
    IMAGE_OPERATIONS_METADATA_KEY,
    analysis_metadata,
    history_in,
    line_profile_data_array,
    line_roi_metadata,
    missing_place_unit,
    moves_of,
    points_in_units,
)
from pyathina.console_lines import command_of, moves_pixels
from pyathina.drawing import coordinate_map
from pyathina.experiment import SAVED_XPS_PROFILE_METADATA_KEY, ExperimentItem
from pyathina.history_macro import MOVED_LAYERS
from pyathina.image_operations import (
    ENERGY_PER_PIXEL_METADATA_NAMES,
    PHOTON_ENERGY_NAMES,
    START_VOLTAGE_NAMES,
    WORK_FUNCTION_METADATA_NAMES,
    recorded_layer_values,
)
from pyathina.models import ev_in, is_uneven, recorded_ev_in
from pyathina.point_trace import point_on_line
from pyathina.profile_sampling import (
    sample_xps_profile_from_points,
    sample_xps_profile_from_surface,
    strip_sides,
    strip_width_px,
    xps_display_axis,
)
from pyathina.qt_signals import signals_blocked
from pyathina.stack_display import StackDisplayWindow
from pyathina.xpsprofile import (
    XPS_DEFAULTS,
    RecordedNumbers,
    XPSProfileWindow,
    XPSScale,
    energy_per_pixel_from_metadata,
    metadata_number,
    photon_energy_from_metadata,
    pixel_shape_from_metadata,
    start_voltage_from_metadata,
    xps_axis_label,
)

XPS_MIN_BINDING_ENERGY_EV = -10.0
PIXELS_NOT_KNOWN = " as saved, since the image of the saved parameters is not known"
# The numbers of its energy scale, and the names an image can record them under.
XPS_NUMBERS = {
    "start_voltage": START_VOLTAGE_NAMES,
    "energy_per_pixel": ENERGY_PER_PIXEL_METADATA_NAMES,
    "photon_energy": PHOTON_ENERGY_NAMES,
    "work_function": WORK_FUNCTION_METADATA_NAMES,
}
# The live profiles' log, not one of this file's own.
logger = logging.getLogger("pyathina.app_profiles")


def _recorded_numbers(item: ExperimentItem) -> RecordedNumbers:
    attrs, count = item.stack.data_array.attrs, item.stack.n_images
    kept = item.__dict__.get("_recorded_numbers")
    if kept is None or not kept.are_of(attrs, count):
        kept = item.__dict__["_recorded_numbers"] = RecordedNumbers(attrs, count)
    return kept


_NOT_TOLD = ("source", "archived_source", "created_utc", "interface", "pyathina_version")


def _moving_steps(item: ExperimentItem) -> list[str]:
    """The steps that turned or flipped an image, exchanged its axes or shifted
    its pixels, each with what it was told. An energy lies at another x and y
    after them, where Low KE, High KE and the line do not go."""
    return [
        # (Without its images, times and version: the same step done again is the same.)
        json.dumps(
            {key: value for key, value in step.items() if not key.startswith(_NOT_TOLD)}, sort_keys=True, default=str
        )
        for step in history_in(item.stack.data_array.attrs)
        if step.get("operation") in MOVED_LAYERS | {"warp_image"}
        or moves_of({IMAGE_OPERATIONS_METADATA_KEY: [step]})
        or moves_pixels(step)
    ]


def _rotations(steps: list[str]) -> list[dict]:
    """Those of _moving_steps that are Rotate Image, but for half a turn: it
    draws an image anew with the steps that x and y had, so along the energies
    the pixels have another length, which their number does not show."""
    return [
        step for step in map(json.loads, steps)
        if float(step.get("angle_degrees_counterclockwise", 0.0)) % 180.0 != 0.0
        or re.search(r"\bRotateImage\((?!\s*\w+\s*,\s*-?180\b)", command_of(step))
    ]


class XPSProfilesMixin:
    """XPS profiles: a line on a dispersive image as a spectrum."""

    @staticmethod
    def _energy_axis(item: ExperimentItem, names: tuple[str, ...], ev_per_unit) -> float | None:
        """The eV per unit of a z axis of these energies (or voltages), None of
        another. Without a unit its numbers are eV, unless the ones recorded
        for the layers say that they are keV."""
        coord = item.stack.data_array.coords.get("z")
        if coord is None or str(coord.attrs.get("long_name", "")).strip().casefold() not in names:
            return None
        per_unit = ev_per_unit(coord.attrs.get("units"))
        if per_unit:
            return per_unit
        recorded = _recorded_numbers(item).of_layers(names)
        if recorded and np.allclose(
            1000.0 * item.stack.z_coords[list(recorded)], list(recorded.values()), rtol=0.01, atol=0.0
        ):
            return 1000.0
        if str(coord.attrs.get("units") or "").strip() and len(set(recorded.values())) > 1:
            return None  # it counts the layers ("index")
        return 1.0

    def _default_xps_start_voltage(
        self,
        item: ExperimentItem,
        frame_index: int,
    ) -> float | None:
        """The layer's own: a scan of the start voltage has it as its axis, and
        its metadata a list of them, whose first one was taken."""
        if item.stack is None:
            return None
        per_unit = self._energy_axis(item, START_VOLTAGE_NAMES, recorded_ev_in)
        if per_unit is not None:
            return item.stack.z_value(frame_index) * per_unit
        return start_voltage_from_metadata(
            dict(item.stack.data_array.attrs), (int(frame_index), item.stack.n_images)
        )

    @classmethod
    def _photon_energy_axis(cls, item: ExperimentItem) -> float | None:
        """The eV per unit of a z axis of photon energies, None of another."""
        units = item.stack.axis_units("z").strip()
        if units and not ev_in(units):
            return None
        return cls._energy_axis(item, PHOTON_ENERGY_NAMES, ev_in)

    @classmethod
    def _xps_photon_energy(cls, item: ExperimentItem, frame_index: int) -> float | None:
        """The layer's own photon energy: that of an axis of photon energies,
        as the start voltage is, else the one its metadata record. The one typed
        at the first layer stayed for every other of such a scan."""
        per_unit = cls._photon_energy_axis(item)
        if per_unit is not None:
            return item.stack.z_value(frame_index) * per_unit
        return photon_energy_from_metadata(
            dict(item.stack.data_array.attrs), (int(frame_index), item.stack.n_images)
        )

    def _photon_energy_kept(self, item: ExperimentItem, frame_index: int) -> dict:
        """The photon energy recorded for a layer, for the record of a profile
        of it: the layer can be told neither by its number nor by its place on
        the z axis once that was given another scale or layers were removed.
        None of an axis of photon energies: looked up there, it follows a
        calibration."""
        if self._photon_energy_axis(item) is not None:
            return {}
        value = self._xps_photon_energy(item, frame_index)
        return {} if value is None else {"photon_energy_eV": float(value)}

    def _xps_energies_follow_layer(self, window, item: ExperimentItem, frame_index: int) -> None:
        """The numbers of an XPS profile's energy scale become those of the
        layer shown, but for those typed, which stay for every layer. They do
        not depend on the layer shown before."""
        energies, not_recorded, not_known = {}, [], []
        for key in XPS_NUMBERS:
            value, recorded = self._xps_number_of_layer(window, item, frame_index, key)
            if not recorded:
                not_recorded.append(key)
            if value is None:
                not_known.append(key)
                value = XPS_DEFAULTS[key]  # shown, not used
            energies[key] = value
        window.set_layer_energies(energies, not_recorded, not_known)
        window.update_xps_scale_settings()
        self._typed_start_voltages(window, item)  # they go with their layers at every change

    def _xps_number_of_layer(self, window, item: ExperimentItem, layer: int, key: str) -> tuple[float | None, bool]:
        """One of the XPS_NUMBERS of a layer, and whether the image records it.
        Else it is the one of restored settings, or the one shown until now (a
        step may have taken the record from the image); None where the other
        layers have different ones."""
        scale, spin = window.xps_scale(), window.energy_spins[key]
        markers = None if scale is None else (scale.low_ke_xy, scale.high_ke_xy)
        value, different = self._recorded_for_layer(item, layer, key, markers)
        if value is not None and spin.minimum() <= value <= spin.maximum():
            return value, True
        if key in window.saved_energies:
            return window.saved_energies[key], False
        if different:
            return None, False
        return window.layer_energies[key] if key in XPS_DEFAULTS else 0.0, False

    def _recorded_for_layer(
        self, item: ExperimentItem, layer: int, key: str, markers=None
    ) -> tuple[float | None, bool]:
        """What the image records for a layer, None where it records none. An
        energy per pixel or a work function that it records for other layers
        holds for this one as well if they all have the same; else (None,
        True): not known, the others have different ones."""
        value = self._xps_parameter_value_for_item(item, layer, key, markers)
        recorded, names = _recorded_numbers(item), XPS_NUMBERS[key]
        if value is not None or key not in XPS_DEFAULTS or not recorded.anywhere(names):
            return value, False
        along = key == "energy_per_pixel" and markers is not None
        others = list(recorded.of_layers(
            names, item.stack.physical_line_to_pixel(*markers) if along else None
        ).values())
        if others and np.allclose(others, others[0], rtol=1e-9, atol=0.0):
            return float(others[0]), False
        return None, recorded.differ(names)

    def _xps_parameter_value_for_item(
        self, item: ExperimentItem, frame_index: int, key: str, markers=None
    ) -> float | None:
        """The number recorded for a layer itself. ``markers`` (Low KE and
        High KE): the energy per pixel along them. An energy per pixel or a work
        function of 0 is none: not recorded."""
        attrs, names = dict(item.stack.data_array.attrs), XPS_NUMBERS[key]
        layer = (int(frame_index), item.stack.n_images)
        if key == "start_voltage":
            return self._default_xps_start_voltage(item, frame_index)
        if key == "photon_energy":
            return self._xps_photon_energy(item, frame_index)
        if not _recorded_numbers(item).anywhere(names):
            return None
        if key == "energy_per_pixel" and markers is not None:
            value = energy_per_pixel_from_metadata(
                attrs, *item.stack.physical_line_to_pixel(*markers), layer
            )
        else:
            value = metadata_number(attrs, names, layer)
        return float(value) if value is not None and value > 0.0 else None

    @staticmethod
    def _marker_distance_px(stack, low_ke_xy, high_ke_xy) -> float:
        return math.dist(*stack.physical_line_to_pixel(low_ke_xy, high_ke_xy))

    def _with_preset_pixels(self, stack, params: dict) -> dict:
        """XPS parameters set on the image ``stack``, with what their numbers
        in pixels are worth there: for the energy per pixel the distance of
        Low KE and High KE, for the width the sides of the strip."""
        scale = params.get("scale")
        if isinstance(scale, dict):
            markers = [scale.get(key, (0.0, 0.0)) for key in ("low_ke_xy", "high_ke_xy")]
            scale = {**scale, "marker_distance_px": self._marker_distance_px(stack, *markers)}
        sides = strip_sides(stack, params["line_points"], int(params.get("profile_width", 1)))
        return {**params, "scale": scale, "strip_sides": sides}

    def _saved_xps_on_pixels_of(
        self, item: ExperimentItem, params: dict, line, markers, sides
    ) -> tuple[dict, int, str]:
        """The energy scale and the width of saved XPS parameters on the pixels
        of ``item``, where their places are ``line``, ``markers`` (Low KE and
        High KE) and ``sides``, and a word for the user. The energy between the
        markers stays, and the strip on the sample: an image binned 2 × 2 has
        half the pixels there, each of twice the energy."""
        settings = dict(params.get("settings") or {})
        width = saved_width = max(1, int(params.get("profile_width", 1)))
        own_epp = self._recorded_for_layer(item, 0, "energy_per_pixel", markers)[0] is not None
        if not sides:
            as_saved = ["energy per pixel"] * (not own_epp) + ["width"] * (width > 1)
            return settings, width, " and ".join(as_saved) + PIXELS_NOT_KNOWN if as_saved else ""
        notes = []
        epp = float(settings.get("energy_per_pixel") or 0.0)
        saved_px = float(params["scale"]["marker_distance_px"])
        here_px = self._marker_distance_px(item.stack, *markers)
        if min(epp, saved_px, here_px) > 0.0 and not math.isclose(saved_px, here_px, rel_tol=1e-9):
            settings["energy_per_pixel"] = epp * saved_px / here_px
            if not own_epp:
                notes.append(f"{settings['energy_per_pixel']:.6g} eV/px (saved: {epp:.6g})")
        width = strip_width_px(item.stack, line, sides)
        if width != saved_width:
            notes.append(f"width {width} px (saved: {saved_width})")
        return settings, width, "for its pixel size " + ", ".join(notes) if notes else ""

    def _xps_scale_there(
        self, window: XPSProfileWindow, scale: XPSScale, there: ExperimentItem, frame_index: int, markers
    ) -> tuple[XPSScale, str]:
        """The energy scale for Compare's image, where Low KE and High KE are at
        ``markers``: with the numbers recorded for its layer, but for those the
        window does not take from its own image (typed, or calibrated), which
        hold for both. And a word where the two differ. ValueError where a
        number of its layer is not known."""
        scale_there = replace(scale, low_ke_xy=markers[0], high_ke_xy=markers[1])
        here = self.experiment.get(self._profile_window_source_id(window))
        if here is None or here.stack is None:
            return scale_there, ""
        parameters = (window._analysis_metadata or {}).get("parameters") or {}
        layer = min(int(parameters.get("frame_index", 0)), here.stack.n_images - 1)
        own_markers = (scale.low_ke_xy, scale.high_ke_xy)
        own, shared = [], []
        for key in scale.numbers():
            value = shown = getattr(scale, key)
            if key == "energy_per_pixel":
                pixels = self._marker_distance_px(here.stack, *own_markers)
                pixels_there = self._marker_distance_px(there.stack, *markers)
                if min(pixels, pixels_there) > 0.0 and not math.isclose(pixels, pixels_there, rel_tol=1e-9):
                    value = shown * pixels / pixels_there
            recorded_there, different = self._recorded_for_layer(there, frame_index, key, markers)
            if different and key not in window.typed_energies:
                raise ValueError(
                    f"no {key.replace('_', ' ')} is recorded for its layer {frame_index}, "
                    "and those recorded differ"
                )
            if recorded_there is not None and not math.isclose(recorded_there, value, rel_tol=1e-9, abs_tol=1e-9):
                recorded, _different = self._recorded_for_layer(here, layer, key, own_markers)
                if recorded is not None and key not in window.typed_energies:
                    value = recorded_there
                    own.append(key.replace("_", " "))
                else:
                    shared.append(key.replace("_", " "))
            scale_there = replace(scale_there, **{key: value})
        said = []
        if own:
            said.append(f"with its own {' and '.join(own)}")
        if shared:
            said.append(f"with the {' and '.join(shared)} of this window, not its own")
        return scale_there, "drawn " + ", ".join(said) if said else ""

    def _xps_scale_on_its_pixels(
        self, window: XPSProfileWindow, item: ExperimentItem, scale: XPSScale
    ) -> XPSScale:
        """The energy scale of an image whose pixels were made larger or
        smaller in place since its last profile (``Bin`` in the console, and
        Undo): the energy between the markers stays, as with a preset. When only
        the numbers of its axes changed (Set scaling) it keeps its size. An
        image that was turned has other energies at the markers: that is said."""
        steps = _moving_steps(item)
        told, window.moving_steps = window.moving_steps == steps, steps
        shape, before = item.stack.shape2d, window.marked_pixels
        markers = (scale.low_ke_xy, scale.high_ke_xy)
        pixels = self._marker_distance_px(item.stack, *markers)
        x_step, y_step = (abs(c[-1] - c[0]) / max(c.size - 1, 1) for c in (item.stack.x_coords, item.stack.y_coords))
        square = math.isclose(x_step, y_step, rel_tol=1e-6)
        doubted = before is not None and window.epp_in_doubt(before[4])
        resized = (
            before is not None
            and before[0] != shape
            # Else they were moved, or a new energy per pixel was put in.
            and before[1:3] == (markers, scale.energy_per_pixel)
            and min(before[3], pixels) > 0.0
            and not math.isclose(before[3], pixels, rel_tol=1e-9)
            and not window.energies_not_known()
        )
        if resized:
            window.pixels_resized(before[3] / pixels)
            scale = window.update_xps_scale_settings() or scale
        rotated = (
            before is not None and (shape, steps) != (before[0], before[4]) and not window.epp_recorded()
            and _rotations(steps) != _rotations(window.scale_steps)
        )
        if doubted or (resized and steps != before[4] or rotated) and not (square and before[5]):
            # It is for the pixels along another axis, which are not as long.
            right_for = before[4] if steps != before[4] else window.scale_steps
            window.epp_turned = (window.epp_turned[0] if doubted else right_for, window.spin_epp.value())
        elif resized:
            self.notify(f"The pixels of {item.name} have another size: its XPS profile has {window.spin_epp.text()} now.")
        window.marked_pixels = (shape, markers, scale.energy_per_pixel, pixels, steps, square)
        if not told and window.turned_hint():
            self.notify(window.turned_hint())
        return scale

    def launch_xps_profile(self) -> None:
        context = self._active_context(complex_ok=True)
        if context is None:
            return
        item, display = context
        if self.experiment.get(item.item_id) is None:
            # Interactive XMC(L)D: the window opened and never drew anything
            # (the menu's command is greyed there, the panel's button not).
            self.notify("The interactive window shows a preview: save its result, then use the dataset saved.")
            return
        self._give_up_waiting_background(display.item_id)  # the line is for this
        window = self._ensure_xps_profile_window(item.item_id)
        window.set_layer_count(item.stack.n_images)
        window.set_current_layer(
            display.current_index,
            raw_value=item.stack.z_value(display.current_index),
        )
        self._xps_energies_follow_layer(window, item, display.current_index)
        if not window._y.size:
            # Before its profile: the 1D panel said "XPS profile | XPS profile".
            window._source_name = item.original_stack.name
        self._show_graph_linked_window(window, display)
        display.set_line_width(self._window_profile_width(window))
        display.viewer.set_line_endpoint_labels_visible(False)
        scale = window.xps_scale()
        if scale is None:
            if not display.viewer.xps_scale_markers_visible():
                display.viewer.show_xps_scale_markers()
            window.set_scale_markers_visible(True)
        else:
            display.viewer.show_xps_scale_guides(
                scale.low_ke_xy,
                scale.high_ke_xy,
                width_px=self._window_profile_width(window),
            )
        if display.viewer.has_line_profile_roi():
            self.plot_xps_profile(
                window=window,
                show_errors=False,
                bring_to_front=False,
                source_display=display,
            )
        elif self.processing.chk_line_roi.isChecked():
            self.show_active_line_roi(True)
        else:
            self.processing.chk_line_roi.setChecked(True)
        display.raise_()
        display.activateWindow()
        # (The image of a window opened again can have been turned meanwhile.)
        window.moving_steps = _moving_steps(item)
        window._refresh_scale_hint()
        self.notify(window.turned_hint() or "Place Low KE and High KE, then press Set XPS scale.")

    def _clear_xps_profile_overlay(self, window=None) -> None:
        profile_window = window or self.xps_profile_window
        display = (
            self._display_for_profile_window(profile_window)
            if profile_window is not None
            else None
        )
        has_source = profile_window is not None and bool(
            getattr(profile_window, "_source_display_id", "")
            or self._profile_window_source_id(profile_window)
        )
        if (
            display is None
            and not has_source
            and self._active_stack_display_window is not None
        ):
            # Only a window that never named its image: one whose image
            # was closed must not clear the markers of the image in front.
            display = self._active_stack_display_window
        if display is not None:
            # In every window of the image: the line may have been drawn in
            # one and then in another, and each got the scale's marks.
            for shown in (display, *self._stack_displays_for_item(display.item_id)):
                shown.viewer.clear_xps_scale_overlay()
                shown.viewer.hide_xps_trace_marker()
        self._clear_line_profile_overlay(profile_window)

    def _set_xps_profile_source_frame(
        self,
        index: int,
        profile_window: XPSProfileWindow | None = None,
    ) -> None:
        profile_window = profile_window or self.xps_profile_window
        if profile_window is None:
            return
        self.xps_profile_window = profile_window
        display = self._display_for_profile_window(profile_window)
        if display is None:
            display = self._active_stack_display_window
        if display is None or not isinstance(display, StackDisplayWindow):
            return
        frame_index = max(0, min(int(index), display.stack.n_images - 1))
        display.set_frame(frame_index)
        self.plot_xps_profile(
            window=profile_window,
            show_errors=False,
            bring_to_front=False,
            source_display=display,
        )

    def _xps_oriented_line_points(
        self,
        display: StackDisplayWindow,
        window: XPSProfileWindow,
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        start_xy, end_xy = display.viewer.get_line_profile_points()
        scale = window.xps_scale()
        if scale is None:
            return start_xy, end_xy
        item = self.experiment.get(display.item_id)
        if item is None or item.stack is None:
            return start_xy, end_xy
        start_px, end_px = item.stack.physical_line_to_pixel(
            start_xy,
            end_xy,
        )
        low_px, high_px = item.stack.physical_line_to_pixel(
            scale.low_ke_xy,
            scale.high_ke_xy,
        )
        layer = (int(display.current_index), item.stack.n_images)
        shape = np.array((pixel_shape_from_metadata(item.stack.data_array.attrs, layer), 1.0))
        sample_direction = (np.asarray(end_px) - np.asarray(start_px)) * shape
        energy_direction = (np.asarray(high_px) - np.asarray(low_px)) * shape
        if float(np.dot(sample_direction, energy_direction)) < 0.0:
            return end_xy, start_xy
        return start_xy, end_xy

    @staticmethod
    def _set_xps_energy_mode(
        window: XPSProfileWindow,
        mode: str,
    ) -> None:
        index = window.cmb_energy_mode.findData(str(mode).upper())
        if index < 0:
            return
        with signals_blocked(window.cmb_energy_mode):
            window.cmb_energy_mode.setCurrentIndex(index)

    def _xps_display_axis(
        self,
        window: XPSProfileWindow,
        scale,
        kinetic: np.ndarray,
    ) -> tuple[np.ndarray, str, object]:
        energy, mode, rejected = xps_display_axis(
            kinetic,
            scale,
            min_binding_energy=XPS_MIN_BINDING_ENERGY_EV,
        )
        if rejected:
            self._set_xps_energy_mode(window, "KE")
            updated = window.update_xps_scale_settings(
                scale.low_ke_xy,
                scale.high_ke_xy,
            )
            self.statusBar().showMessage(
                "Binding energy would go below -10 eV; using KE scale."
            )
            return energy, "KE", updated or window.xps_scale() or scale
        return energy, mode, scale

    def _xps_trace_display(
        self,
        window: XPSProfileWindow | None = None,
    ) -> StackDisplayWindow | None:
        window = window or self.xps_profile_window
        if window is None:
            return None
        display = self._display_for_profile_window(window)
        if display is None:
            display = self._active_stack_display_window
        return display if isinstance(display, StackDisplayWindow) else None

    def _uneven_stack(self, display):
        """The images of a window when an axis of theirs is uneven, else None.
        A spectrum is sampled evenly in pixels, so there a share of the line
        is one of its pixels, not of its length in the axes' units."""
        item = self.experiment.get(getattr(display, "item_id", None))
        stack = None if item is None else item.stack
        if stack is None or not (is_uneven(stack.x_coords) or is_uneven(stack.y_coords)):
            return None
        return stack

    def _xps_point_at_fraction(self, display, start_xy, end_xy, fraction: float) -> tuple[float, float]:
        """Where the spectrum's sample at this share of its line was taken."""
        stack = self._uneven_stack(display)
        if stack is None:
            return point_on_line((start_xy, end_xy), fraction)
        x, y = point_on_line(stack.physical_line_to_pixel(start_xy, end_xy), fraction)
        return stack.pixel_to_coord_float("x", x), stack.pixel_to_coord_float("y", y)

    def _xps_fraction_for_point(self, display, point_xy, start_xy, end_xy) -> float:
        """The share of the line whose sample lies nearest to a point."""
        stack = self._uneven_stack(display)
        if stack is not None:
            point_xy = stack.physical_line_to_pixel(point_xy, point_xy)[0]
            start_xy, end_xy = stack.physical_line_to_pixel(start_xy, end_xy)
        return self._line_fraction_for_point(point_xy, start_xy, end_xy)

    def _xps_point_trace_dots(self, display, window: XPSProfileWindow, dots) -> list:
        """Point trace's dots, which are at shares of the line's length, on
        the pixels where the spectrum's samples were taken."""
        line = window.line_points()
        if line is None or self._uneven_stack(display) is None:
            return dots
        return [
            (*self._xps_point_at_fraction(display, *line, self._line_fraction_for_point((x, y), *line)), kind)
            for x, y, kind in dots
        ]

    @staticmethod
    def _line_fraction_for_point(
        point_xy: tuple[float, float],
        start_xy: tuple[float, float],
        end_xy: tuple[float, float],
    ) -> float:
        px, py = (float(value) for value in point_xy)
        x0, y0 = (float(value) for value in start_xy)
        x1, y1 = (float(value) for value in end_xy)
        dx = x1 - x0
        dy = y1 - y0
        denominator = dx * dx + dy * dy
        if denominator <= 1e-24:
            return 0.0
        fraction = ((px - x0) * dx + (py - y0) * dy) / denominator
        return min(max(float(fraction), 0.0), 1.0)

    def _refresh_xps_trace_marker(
        self,
        display: StackDisplayWindow | None = None,
        window: XPSProfileWindow | None = None,
    ) -> None:
        window = window or self.xps_profile_window
        if window is None:
            return
        self.xps_profile_window = window
        display = display or self._xps_trace_display(window)
        if display is None:
            return
        for other in self._stack_displays_for_item(display.item_id):
            if other is not display:  # the line was in that window before
                other.viewer.hide_xps_trace_marker()
        if not window.trace_enabled() or not display.viewer.has_line_profile_roi():
            display.viewer.hide_xps_trace_marker()
            return
        try:
            start_xy, end_xy = self._xps_oriented_line_points(
                display,
                window,
            )
        except ValueError:
            display.viewer.hide_xps_trace_marker()
            return
        fraction = window.trace_fraction()
        if fraction is None:
            fraction = 0.5
            window.set_trace_fraction(fraction)
        x, y = self._xps_point_at_fraction(display, start_xy, end_xy, fraction)
        display.viewer.show_xps_trace_marker(x, y)

    def _on_xps_trace_toggled(
        self,
        enabled: bool,
        window: XPSProfileWindow | None = None,
    ) -> None:
        display = self._xps_trace_display(window)
        if display is None:
            return
        if enabled:
            self._refresh_xps_trace_marker(display, window)
        else:
            display.viewer.hide_xps_trace_marker()

    def _on_xps_trace_fraction_changed(
        self,
        fraction: float,
        window: XPSProfileWindow | None = None,
    ) -> None:
        window = window or self.xps_profile_window
        display = self._xps_trace_display(window)
        if window is None or display is None or not window.trace_enabled():
            return
        try:
            start_xy, end_xy = self._xps_oriented_line_points(
                display,
                window,
            )
        except ValueError:
            display.viewer.hide_xps_trace_marker()
            return
        x, y = self._xps_point_at_fraction(display, start_xy, end_xy, fraction)
        display.viewer.show_xps_trace_marker(x, y)

    def _on_xps_trace_marker_moved(
        self,
        display: StackDisplayWindow,
        x: float,
        y: float,
    ) -> None:
        window = self._xps_profile_window_for_source(display.item_id)
        source_display = self._xps_trace_display(window)
        if (
            window is None
            or source_display is None
            or display is not source_display
            or not window.trace_enabled()
        ):
            return
        self.xps_profile_window = window
        try:
            start_xy, end_xy = self._xps_oriented_line_points(
                display,
                window,
            )
        except ValueError:
            display.viewer.hide_xps_trace_marker()
            return
        fraction = self._xps_fraction_for_point(display, (x, y), start_xy, end_xy)
        projected = self._xps_point_at_fraction(display, start_xy, end_xy, fraction)
        window.set_trace_fraction(fraction)
        display.viewer.show_xps_trace_marker(*projected)

    def _iter_xps_profile_windows(self) -> list[XPSProfileWindow]:
        windows = list(self.xps_profile_windows.values())
        if (
            self.xps_profile_window is not None
            and self.xps_profile_window not in windows
        ):
            windows.append(self.xps_profile_window)
        return windows

    def _xps_profile_window_for_source(
        self,
        source_id: str,
    ) -> XPSProfileWindow | None:
        return self.xps_profile_windows.get(str(source_id))

    def _ensure_xps_profile_window(
        self,
        source_id: str | None = None,
    ) -> XPSProfileWindow:
        key = str(source_id or "")
        if not key:
            context = self._active_context(show_message=False, complex_ok=True)
            if context is not None:
                key = str(context[0].item_id)
        if key:
            window = self.xps_profile_windows.get(key)
            if window is not None:
                self.xps_profile_window = window
                return window
        elif self.xps_profile_window is not None:
            return self.xps_profile_window

        window = XPSProfileWindow(self)
        window.find_errors_in(lambda: self.experiment)
        self._connect_point_trace(window)
        self._connect_process_menu(window)
        if key:
            self.xps_profile_windows[key] = window
        self.xps_profile_window = window
        window.profile_width_changed.connect(
            lambda width, w=window: self._on_line_profile_width_changed(
                width,
                profile_window=w,
            )
        )
        window.save_requested.connect(lambda w=window: self.save_xps_profile(w))
        window.comparison_requested.connect(
            lambda w=window: self._compare_asked(w, partial(self.update_xps_profile_comparison, w))
        )
        window.save_parameters_requested.connect(
            lambda w=window: self.save_xps_profile_parameters(w)
        )
        window.restore_parameters_requested.connect(
            self.restore_xps_profile_parameters
        )
        window.scale_requested.connect(
            lambda w=window: self.set_xps_scale_from_markers(w)
        )
        window.stitch_requested.connect(lambda w=window: self.open_stitch_layers(w))
        window.energy_settings_changed.connect(
            lambda w=window: self._on_xps_energy_settings_changed(w)
        )
        window.layer_change_requested.connect(
            lambda index, w=window: self._set_xps_profile_source_frame(
                index,
                w,
            )
        )
        window.trace_toggled.connect(
            lambda enabled, w=window: self._on_xps_trace_toggled(enabled, w)
        )
        window.trace_fraction_changed.connect(
            lambda fraction, w=window: self._on_xps_trace_fraction_changed(
                fraction,
                w,
            )
        )
        window.operation_result_requested.connect(
            lambda x, y, name, details, w=window: self._save_profile_operation(
                w,
                "line",
                x,
                y,
                name,
                details,
            )
        )
        window.profiles_dropped.connect(
            lambda item_ids, w=window: self._add_dropped_profiles(
                w,
                item_ids,
            )
        )
        window.hidden.connect(
            lambda w=window: self._clear_xps_profile_overlay(w)
        )
        window.hidden.connect(
            lambda w=window: self._clear_1d_operations_target_if(w)
        )
        self._place_window_on_available_screen(window, force=True)
        return window

    def save_xps_profile_parameters(
        self,
        window: XPSProfileWindow | None = None,
    ) -> None:
        window = window or self.xps_profile_window
        scale = window.xps_scale() if window is not None else None
        if window is None or window._line_points is None:
            return
        display = self._display_for_profile_window(window)
        if display is None:
            return
        item = self.experiment.get(display.item_id)
        if item is None:
            return
        self.xps_profile_window = window
        start_xy, end_xy = window._line_points
        # Without those that are not known for this layer.
        settings = {key: value for key, value in window.xps_settings().items() if value == value}
        self._saved_xps_profile_parameters = self._with_preset_pixels(item.stack, {
            "source_id": item.item_id,
            "line_points": (
                tuple(float(value) for value in start_xy),
                tuple(float(value) for value in end_xy),
            ),
            "axis_units": self._place_units(window),
            "moving_steps": window.scale_steps,
            "profile_width": int(window._profile_width),
            "frame_index": int(display.current_index),
            "settings": settings,
            # To be told when they are saved: the layers can be turned round,
            # removed or given other start voltages before they come back.
            "typed": [key for key in XPS_NUMBERS if key in window.typed_energies],
            "scale": None
            if scale is None
            else {
                "low_ke_xy": tuple(float(value) for value in scale.low_ke_xy),
                "high_ke_xy": tuple(float(value) for value in scale.high_ke_xy),
            },
        })
        # Kept with the experiment too, as Igor athina's defaults are, for
        # "XPS profiles from saved settings".
        self.experiment.metadata[SAVED_XPS_PROFILE_METADATA_KEY] = json.loads(
            json.dumps(self._saved_xps_profile_parameters)
        )
        self._mark_experiment_dirty("save_xps_profile_parameters")
        self.statusBar().showMessage("Saved XPS-profile parameters.")

    def _saved_xps_parameters(self) -> dict | None:
        """The XPS-profile parameters saved in this experiment, else the
        ones saved earlier in this session."""
        saved = self.experiment.metadata.get(SAVED_XPS_PROFILE_METADATA_KEY)
        if not (isinstance(saved, dict) and saved.get("line_points")):
            return self._saved_xps_profile_parameters or None
        if "strip_sides" not in saved:
            # Of athina 1.50 or before: from the image they were saved on, if
            # it is still there, with its axes. Its window showed the defaults,
            # whatever the image records: nobody typed those.
            saved = {**saved, "untyped": XPS_DEFAULTS}
            source = self.experiment.get(str(saved.get("source_id", "")))
            stack = source.stack if source is not None else None
            if stack is not None and saved.get("axis_units") in (
                None, {axis: stack.axis_units(axis) for axis in "xy"}
            ):
                return self._with_preset_pixels(stack, saved)
        return saved

    def restore_xps_profile_parameters(self) -> None:
        params = self._saved_xps_parameters()
        if not params:
            return
        context = self._active_context(show_message=True, complex_ok=True)
        if context is None:
            return
        item, display = context
        if item.stack is None:
            return
        scale = params.get("scale")
        points = list(params["line_points"])
        if isinstance(scale, dict):
            points += [scale.get(key, (0.0, 0.0)) for key in ("low_ke_xy", "high_ke_xy")]
        points = self._preset_place(
            points_in_units, [*points, *params.get("strip_sides", ())], params, display
        )
        if points is None:
            return
        placed = self._preset_line(points[:2], display)
        if placed is None:
            return
        (start_xy, end_xy), cut = placed
        markers = points[2:4] if isinstance(scale, dict) else None
        display.viewer._set_line_roi_points(
            QPointF(float(start_xy[0]), float(start_xy[1])),
            QPointF(float(end_xy[0]), float(end_xy[1])),
        )
        display.viewer.set_line_profile_defined(True)
        display.viewer.set_line_endpoint_labels_visible(False)
        settings, width, note = params.get("settings", {}), int(params.get("profile_width", 1)), ""
        if markers is not None:
            settings, width, note = self._saved_xps_on_pixels_of(
                item, params, points[:2], markers, points[4:]
            )
        window = self._ensure_xps_profile_window(item.item_id)
        self._set_window_profile_width(window, width)
        display.set_line_width(self._window_profile_width(window))
        if markers is not None:
            window.set_xps_scale(*markers, self._steps_of_saved(item, params))
        if isinstance(settings, dict):
            saved_at = range(item.stack.n_images)
            attrs = item.stack.data_array.attrs
            joined_before = len(attrs.get("source_metadata") or ()) > 1 and not recorded_layer_values(
                attrs, item.stack.n_images
            )
            if "axis_units" in params and not joined_before:
                saved_at = (min(int(params.get("frame_index", 0)), saved_at[-1]),)
            # Without them saved by athina until 1.42.12, which could show the
            # STV and hv of the first layer on every other; on a stack joined
            # from files until 1.51 every layer showed the last file's. A value
            # that any layer has recorded was not typed then.

            def was_recorded(saved: float, key: str) -> bool:
                if "typed" in params:
                    return key not in params["typed"]
                # Saved by athina until 1.71.0: found out from the image as it is now.
                for layer in saved_at:
                    recorded = self._xps_parameter_value_for_item(item, layer, key, markers)
                    if recorded is None:
                        return False
                    if saved == params.get("untyped", {}).get(key):
                        return True
                    if math.isclose(saved, recorded, rel_tol=1e-9, abs_tol=1e-9):
                        return True
                return False

            saved = {key: float(settings[key]) for key in XPS_NUMBERS if key in settings}
            # A value typed on the image it was saved from comes back. Of the
            # others only what this image does not record is taken.
            typed = {
                key: value for key, value in saved.items()
                if item.item_id == params.get("source_id") and not was_recorded(value, key)
            }
            begun_with = {  # the default, nobody's number: not for a layer that the others may tell
                key for key in saved
                if float(params["settings"][key]) == XPS_DEFAULTS.get(key)
                and _recorded_numbers(item).anywhere(XPS_NUMBERS[key])
            }
            window.restore_energies(
                {key: value for key, value in saved.items() if key not in {*typed, *begun_with}}, typed
            )
            self._set_xps_energy_mode(window, settings.get("mode", "KE"))
        self._xps_energies_follow_layer(window, item, display.current_index)
        if markers is not None:
            display.viewer.show_xps_scale_guides(
                *markers,
                width_px=self._window_profile_width(window),
            )
        self.plot_xps_profile(
            window=window,
            show_errors=False,
            bring_to_front=False,
            source_display=display,
        )
        self._replot_live_profiles({item.item_id})  # those along the line of the image
        self._say_restored(
            "Restored XPS-profile parameters on the active dataset.", params, display,
            cut, note, window.turned_hint().rstrip("."),
        )

    @staticmethod
    def _steps_of_saved(item: ExperimentItem, params: dict) -> list[str]:
        """The steps that had moved the pixels of ``item`` when its saved scale
        was set. (Not known for another image, or of athina 1.81.7 or older.)"""
        of_it = params.get("source_id") == item.item_id and "moving_steps" in params
        return list(params["moving_steps"]) if of_it else _moving_steps(item)

    def xps_profiles_from_saved_settings(
        self,
        item_ids: list[str] | None = None,
    ) -> list[str]:
        """Igor athina "Extract XPS profile from saved settings": an XPS
        profile ``<name>_xps`` from every image selected in the Data
        Browser, with the line, width and XPS scale saved in an XPS profile
        window (Presets > Save current parameters). Each image's own start
        voltage, photon energy, energy per pixel and work function are used
        when its metadata has them; the saved values otherwise. Returns the
        new profiles' ids."""
        title = "XPS profiles from saved settings"
        params = self._saved_xps_parameters()
        scale_points = params.get("scale") if isinstance(params, dict) else None
        if not isinstance(scale_points, dict):
            QMessageBox.information(
                self,
                title,
                "Save the parameters of an XPS profile first: draw its line, "
                "set the XPS scale, then choose Presets > Save current "
                "parameters in the XPS profile window.",
            )
            return []
        ids = (
            list(item_ids)
            if item_ids is not None
            else self.workspace.selected_item_ids()
        )
        selected = [
            item for item in (self.experiment.get(i) for i in ids)
            if item is not None
        ]
        if self._refuse_complex(selected, title):
            return []
        images = [
            item
            for item in selected
            if item.stack is not None
            and not item.is_4d
            and item.stack.n_images == 1
        ]
        if not images:
            QMessageBox.information(
                self,
                title,
                "Select one or more images (single-layer datasets) in the "
                "Data Browser.",
            )
            return []
        image_ids = {item.item_id for item in images}
        names = dict(zip((item.item_id for item in selected), self.experiment.list_names(selected)))
        skipped = [
            f"{names[item.item_id]}: not a single image"
            for item in selected
            if item.item_id not in image_ids
        ]
        saved_ids: list[str] = []
        pixel_notes: dict[str, list[str]] = {}
        for item in images:
            try:
                saved_id, note = self._xps_profile_from_saved_parameters(item, params)
            except ValueError as exc:
                skipped.append(f"{names[item.item_id]}: {exc}")
                continue
            saved_ids.append(saved_id)
            if note:
                pixel_notes.setdefault(note, []).append(names[item.item_id])
        if skipped:
            QMessageBox.information(
                self,
                title,
                f"Made {len(saved_ids)} XPS profile(s). Skipped:\n"
                + "\n".join(skipped),
            )
        notes = [
            f" {names[item.item_id]}: {note}."
            for item in images
            if (note := missing_place_unit(params.get("axis_units"), item.stack))
        ]
        notes += [f" {', '.join(names)}: {note}." for note, names in pixel_notes.items()]
        self.statusBar().showMessage(
            f"Made {len(saved_ids)} XPS profile(s) from saved settings." + "".join(notes)
        )
        return saved_ids

    @staticmethod
    def _pixel_edge_range(stack, axis: str) -> tuple[float, float]:
        """The span an image axis covers: from the outer edge of its first
        pixel to that of its last (each half a step of its own beyond it)."""
        edges = stack.axis_edges(axis)
        low, high = float(edges.min()), float(edges.max())
        # A hair more, for a point placed exactly on the edge.
        margin = 1e-9 * (high - low) / (edges.size - 1)
        return low - margin, high + margin

    def _xps_profile_from_saved_parameters(
        self,
        item: ExperimentItem,
        params: dict,
    ) -> tuple[str, str]:
        """The id of the new profile, and a word on its energy per pixel, its
        width and its energy scale, where they are not the saved ones."""
        assert item.stack is not None
        scale_points = params["scale"]
        start_xy, end_xy, low_ke_xy, high_ke_xy, *sides = (
            tuple(float(value) for value in point)
            for point in points_in_units(
                (
                    *params["line_points"], scale_points["low_ke_xy"], scale_points["high_ke_xy"],
                    *params.get("strip_sides", ()),
                ),
                params.get("axis_units"),
                item.stack,
            )
        )
        markers = (low_ke_xy, high_ke_xy)
        settings, width, note = self._saved_xps_on_pixels_of(
            item, params, (start_xy, end_xy), markers, sides
        )
        scale = XPSScale(low_ke_xy, high_ke_xy, 0.0, 0.0, 0.0, 0.0, mode=str(settings.get("mode", "KE")))
        missing, as_saved = [], []
        for key, names in XPS_NUMBERS.items():
            value, _different = self._recorded_for_layer(item, 0, key, markers)
            used, named = key in scale.numbers(), key.replace("_", " ")
            if value is None and key in settings:
                value = float(settings[key])
                if used and _recorded_numbers(item).anywhere(names):  # but not known for this image
                    as_saved.append(named)
            if value is not None:
                scale = replace(scale, **{key: value})
            elif used:
                missing.append(named)
        if missing:
            raise ValueError("no " + ", ".join(missing))
        if as_saved:
            word = f"{' and '.join(as_saved)} as saved"
            note = f"{note}; {word}" if note else word
        if self._steps_of_saved(item, params) != _moving_steps(item):
            word = "the image was turned or its pixels moved since the scale was set, the energies can be wrong"
            note = f"{note}; {word}" if note else word
        # The image reaches half a pixel beyond its first and last pixel
        # centres, and so may a line drawn on it.
        x_low, x_high = self._pixel_edge_range(item.stack, "x")
        y_low, y_high = self._pixel_edge_range(item.stack, "y")
        for x, y in (start_xy, end_xy):
            if not (x_low <= x <= x_high and y_low <= y <= y_high):
                raise ValueError("the saved line lies outside this image")
        sample = sample_xps_profile_from_points(
            item.stack,
            0,
            start_xy,
            end_xy,
            width_px=width,
            scale=scale,
        )
        energy, mode, rejected = xps_display_axis(
            sample.kinetic_energy,
            scale,
            min_binding_energy=XPS_MIN_BINDING_ENERGY_EV,
        )
        if rejected:
            scale = replace(scale, mode="KE")
            kinetic = (
                "on the kinetic energy scale, since binding energies would go "
                f"below {XPS_MIN_BINDING_ENERGY_EV:g} eV"
            )
            note = f"{note}; {kinetic}" if note else kinetic
        metadata = self._xps_profile_metadata(
            item,
            0,
            sample,
            scale,
            mode,
            saved_settings=True,
        )
        profile = line_profile_data_array(
            energy,
            sample.profile,
            metadata=metadata,
            distance_attrs=metadata["result"]["distance_axis_attrs"],
        )
        saved = self._save_line_analysis(
            profile,
            name=f"{item.name}_xps",
            kind="line profile",
        )
        metadata = self._annotate_saved_analysis(saved, show_on_source=False)
        self._refresh_profile_overview_for_metadata(metadata)
        return saved.item_id, note

    def _rescale_xps_scale(self, item_id: str, old_axes, new_axes) -> None:
        """Set scaling of an image: Low KE and High KE of its XPS profile
        stay on their pixels."""
        window = self._xps_profile_window_for_source(item_id)
        scale = window.xps_scale() if window is not None else None
        map_x = coordinate_map(old_axes[0], new_axes[0])
        map_y = coordinate_map(old_axes[1], new_axes[1])
        if scale is None or map_x is None or map_y is None:
            return
        markers = tuple((map_x(x), map_y(y)) for x, y in (scale.low_ke_xy, scale.high_ke_xy))
        window.update_xps_scale_settings(*markers)
        before = window.marked_pixels
        if before is not None and before[1] == (scale.low_ke_xy, scale.high_ke_xy):
            # Not moved on the image: it may have been binned as well (Undo, Restore).
            window.marked_pixels = (before[0], markers, *before[2:])

    def set_xps_scale_from_markers(
        self,
        window: XPSProfileWindow | None = None,
    ) -> None:
        window = window or self._ensure_xps_profile_window()
        self.xps_profile_window = window
        display = self._display_for_profile_window(window)
        if display is None:
            context = self._active_context(show_message=True, complex_ok=True)
            if context is None:
                return
            candidate = context[1]
            if not isinstance(candidate, StackDisplayWindow):
                return
            display = candidate
        item = self.experiment.get(display.item_id)
        if item is None or item.stack is None:
            return
        if not display.viewer.xps_scale_markers_visible():
            scale = window.xps_scale()
            if scale is None:
                display.viewer.show_xps_scale_markers()
            else:
                display.viewer.show_xps_scale_markers(
                    scale.low_ke_xy,
                    scale.high_ke_xy,
                )
            window.set_scale_markers_visible(True)
            display.raise_()
            display.activateWindow()
            self.statusBar().showMessage(
                "Move Low KE and High KE, then press Set XPS scale."
            )
            return
        try:
            low_ke_xy, high_ke_xy = display.viewer.get_xps_scale_points()
            low_px, high_px = item.stack.physical_line_to_pixel(
                low_ke_xy,
                high_ke_xy,
            )
            if np.hypot(
                high_px[0] - low_px[0],
                high_px[1] - low_px[1],
            ) <= 1e-12:
                raise ValueError("Low KE and High KE markers must be separated.")
            window.moving_steps = _moving_steps(item)
            window.set_xps_scale(low_ke_xy, high_ke_xy, window.moving_steps)
            # An energy per pixel recorded for x and y apart is known now.
            self._xps_energies_follow_layer(window, item, display.current_index)
            scale = window.xps_scale()
        except Exception as exc:
            logger.exception("XPS scale failed")
            window.set_scale_markers_visible(True)
            QMessageBox.warning(self, "XPS scale error", str(exc))
            return
        display.viewer.show_xps_scale_guides(
            scale.low_ke_xy,
            scale.high_ke_xy,
            width_px=self._window_profile_width(window),
        )
        self.statusBar().showMessage("XPS energy scale set.")
        if display.viewer.has_line_profile_roi():
            self.plot_xps_profile(
                window=window,
                show_errors=False,
                bring_to_front=False,
                source_display=display,
            )
        else:
            display.set_line_width(self._window_profile_width(window))
            display.viewer.set_line_endpoint_labels_visible(False)
            display.start_line_roi(self._window_profile_width(window))
            with signals_blocked(self.processing.chk_line_roi):
                self.processing.chk_line_roi.setChecked(True)

    def _on_xps_energy_settings_changed(
        self,
        window: XPSProfileWindow | None = None,
    ) -> None:
        window = window or self.xps_profile_window
        if window is None:
            return
        self.xps_profile_window = window
        scale = window.xps_scale()
        if scale is None:
            return
        low_ke_xy = scale.low_ke_xy
        high_ke_xy = scale.high_ke_xy
        display = self._display_for_profile_window(window)
        context = self._active_context(show_message=False, complex_ok=True)
        if display is None and context is not None:
            candidate = context[1]
            display = (
                candidate
                if isinstance(candidate, StackDisplayWindow)
                else None
            )
        if (
            display is not None
            and window._scale_markers_visible
            and display.viewer.xps_scale_markers_visible()
        ):
            try:
                low_ke_xy, high_ke_xy = display.viewer.get_xps_scale_points()
            except ValueError:
                pass
        window.update_xps_scale_settings(low_ke_xy, high_ke_xy)
        self.plot_xps_profile(
            window=window,
            show_errors=False,
            bring_to_front=False,
            source_display=display,
        )

    def _xps_profile_metadata(
        self,
        item: ExperimentItem,
        frame_index: int,
        sample,
        scale: XPSScale,
        mode: str,
        **extra_parameters,
    ) -> dict:
        """Analysis metadata of an XPS profile: line geometry, the energy
        scale it used, and how it was sampled."""
        axis_label = xps_axis_label(mode)
        geometry = line_roi_metadata(
            item,
            sample.start_xy,
            sample.end_xy,
            sample.start_px,
            sample.end_px,
            sample.width_px,
        )
        geometry["xps_scale"] = {
            "low_ke_physical": tuple(
                float(value) for value in scale.low_ke_xy
            ),
            "high_ke_physical": tuple(
                float(value) for value in scale.high_ke_xy
            ),
            "low_ke_pixel": tuple(float(value) for value in sample.low_px),
            "high_ke_pixel": tuple(float(value) for value in sample.high_px),
            "start_voltage": float(scale.start_voltage),
            "energy_per_pixel": float(scale.energy_per_pixel),
            "photon_energy": float(scale.photon_energy),
            "work_function": float(scale.work_function),
            "mode": mode,
        }
        return analysis_metadata(
            "xps_profile",
            item,
            geometry,
            data_browser_path=self.experiment.item_path(item.item_id),
            parameters={
                "frame_index": int(frame_index),
                "frame_value": item.stack.z_value(int(frame_index)),
                **self._chunk_details(item),
                "interpolation_order": 1,
                "averaging": "mean across perpendicular line width",
                "xps_scale": dict(geometry["xps_scale"]),
                **extra_parameters,
            },
            result={
                "x_label": axis_label,
                "y_label": "Signal",
                "distance_axis_attrs": {
                    "long_name": axis_label.replace(" (eV)", "").casefold(),
                    "units": "eV",
                },
                "frame_axis_attrs": dict(
                    item.stack.data_array.coords["z"].attrs
                ),
            },
        )

    def plot_xps_profile(
        self,
        *,
        window: XPSProfileWindow | None = None,
        show_errors: bool = True,
        bring_to_front: bool = True,
        source_display: StackDisplayWindow | None = None,
    ) -> None:
        window = window or self._ensure_xps_profile_window()
        self.xps_profile_window = window
        display = source_display or self._display_for_profile_window(window)
        if display is None:
            # Complex data: the part the window shows (its name says which).
            context = self._active_context(show_message=show_errors, complex_ok=True)
            if context is None:
                return
            candidate = context[1]
            if not isinstance(candidate, StackDisplayWindow):
                return
            display = candidate
        item = self.experiment.get(display.item_id)
        if item is None or item.stack is None:
            return
        window.set_layer_count(item.stack.n_images)
        if window.spin_layer.value() != display.current_index:
            # A second window of the image shows another layer, which has a
            # start voltage of its own.
            self._xps_energies_follow_layer(window, item, display.current_index)
        window.set_current_layer(
            display.current_index,
            raw_value=item.stack.z_value(display.current_index),
        )
        scale = window.xps_scale()
        if scale is None:
            if show_errors:
                self.launch_xps_profile()
            return
        line = self._profile_line(
            display, window, item, follows=source_display is not None and not show_errors
        )
        if line is None:
            if show_errors:
                self._arm_profile_drawing(
                    display,
                    "line",
                    "xps",
                    "Draw a line ROI in the active image window, then "
                    "the XPS profile will be plotted.",
                )
            return
        line = self._line_on_image(display, window, line, item)
        if line is None:
            return
        scale = self._xps_scale_on_its_pixels(window, item, scale)
        width = int(self._window_profile_width(window))
        display.set_line_width(width)
        display.viewer.set_line_endpoint_labels_visible(False)
        if not display.viewer.xps_scale_markers_visible():
            display.viewer.show_xps_scale_guides(
                scale.low_ke_xy,
                scale.high_ke_xy,
                width_px=width,
            )
        if window.energies_not_known():
            window.show_no_spectrum(self._part_name(item, display), line)
            display.viewer.hide_xps_trace_marker()
            if not window.isVisible():
                window.show()
            self._clear_profile_draw_selection_if_idle(display)
            return
        try:
            sample = sample_xps_profile_from_surface(
                self._values_stack(item, display),
                display,
                width_px=width,
                scale=scale,
                line=line,
            )
            energy, mode, scale = self._xps_display_axis(
                window,
                scale,
                sample.kinetic_energy,
            )
        except Exception as exc:
            logger.log(logging.ERROR if show_errors else logging.DEBUG, "XPS profile failed", exc_info=True)
            if show_errors:
                QMessageBox.critical(self, "XPS profile error", str(exc))
            return
        axis_label = xps_axis_label(mode)
        metadata = self._xps_profile_metadata(
            item, int(display.current_index), sample, scale, mode
        )
        window.set_profile(
            energy,
            sample.profile,
            frame_value=item.stack.z_value(display.current_index),
            stack_name=self._part_name(item, display),
            line_points=(sample.start_xy, sample.end_xy),
            profile_width=sample.width_px,
            x_label=axis_label,
            source_name=item.original_stack.name,
            analysis_metadata=metadata,
        )
        # Of the window it was measured in, a second one of the image perhaps:
        # it went back to the layer of the one it was opened from.
        self._link_graph_window(window, display)
        self._refresh_xps_trace_marker(display, window)
        self.update_xps_profile_comparison(window)
        self._profile_drawn(window)
        if bring_to_front:
            self._show_graph_linked_window(window, display)
        elif not window.isVisible():
            window.show()
        self._clear_profile_draw_selection_if_idle(display)

    def save_xps_profile(
        self,
        window: XPSProfileWindow | None = None,
    ) -> None:
        window = window or self.xps_profile_window
        if (
            window is None
            or window._x.size == 0
            or window._y.size == 0
            or not isinstance(window._analysis_metadata, dict)
        ):
            return
        self.xps_profile_window = window
        metadata = window._analysis_metadata
        profile = line_profile_data_array(
            window._x,
            window._y,
            metadata=metadata,
            distance_attrs=metadata["result"]["distance_axis_attrs"],
        )
        item = self._save_line_analysis(
            profile,
            name=f"{window._source_name}_xps",
            kind="line profile",
        )
        metadata = self._annotate_saved_analysis(
            item,
            show_on_source=False,
        )
        self._refresh_profile_overview_for_metadata(metadata)
