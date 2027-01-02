"""The Data Browser's side of the XMCD sum rules: the datasets offered as
w1 and w2, their spectra (a stack's mean over the area drawn in its image
window or over the whole image, or a saved z-profile as it is), following
them as they change, saving the curves, the moment maps (every pixel fitted
with the window's spectra or put through the sum rules by itself, made in the
background and saved in a new folder; the fit of one pixel is shown by
:mod:`pyathina.app_moment_fit`) and the
sets of areas (the saved Z profiles of an image of the size of w1 and w2:
each area averaged in both stacks).
MainWindow takes these methods from :class:`SumRulesMixin`; the window
itself is :mod:`pyathina.sum_rules_window`."""

from __future__ import annotations

import logging
import uuid
import warnings
from collections.abc import Callable
from copy import deepcopy

import numpy as np
import xarray as xr
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QDialog, QMessageBox

from pyathina import complex_data
from pyathina import moment_fit as mf
from pyathina import moment_maps as mm
from pyathina import sum_rules as sr
from pyathina import xas_edges as xe
from pyathina.analysis import (
    analysis_metadata,
    area_mask,
    area_statistic,
    get_analysis_metadata,
    mask_pixel_bounds,
    shape_is_lost,
    source_metadata,
    z_profile_data_array,
)
from pyathina.angle_histogram import area_selection
from pyathina.experiment import ExperimentItem, only_rescaled, rescaled_in_console
from pyathina.formatting import in_units, name_part, no_unit
from pyathina.kept_curve import ValuesThen
from pyathina.models import ImageStack, unit_scale
from pyathina.moment_maps_dialog import MomentMapOptions, MomentMapsDialog
from pyathina.spectrum_sets import (
    SpectrumSet,
    area_geometry,
    area_source_id,
    find_sets,
    stored_analysis_metadata,
    with_step_named,
)
from pyathina.spectrum_sets import area_statistic as spectrum_statistic
from pyathina.sum_rules_window import SumRulesWindow
from pyathina.ui_features import keys_wait
from pyathina.window_placement import place_beside
from pyathina.workers import BackgroundCall, Progress

# The units of each moment map (p, q and r: integrals over the energy,
# divided by the edge step).
MAP_UNITS = {
    "orbital": "μB/atom",
    "spin": "μB/atom",
    "ratio": "",
    "jump": "",
    "p": "eV",
    "q": "eV",
    "r": "eV",
}


def _pixels_in_units(stack: ImageStack, units: dict) -> list | None:
    """The x and the y of the pixels of ``stack`` in the ``units`` ({"x": …,
    "y": …}) an area was drawn in; None where they are none of these (pixels
    and µm: an image can have been given a scale since)."""
    axes = [
        in_units(coords, *("px" if no_unit(unit) else unit for unit in (stack.axis_units(axis), units.get(axis, ""))))
        for axis, coords in (("x", stack.x_coords), ("y", stack.y_coords))
    ]
    return None if any(coords is None for coords in axes) else axes


def _on_its_pixels(geometry: dict, grid: list | None) -> bool:
    """Whether an area has the pixels by these x and y that its record names,
    by their bounds (until 1.51.1, for all but rectangles, by their number)."""
    if grid is None:
        return False
    mask = area_mask(geometry, *grid)
    if "pixel" in geometry:
        return mask_pixel_bounds(mask) == tuple(int(value) for value in geometry["pixel"])
    return int(np.count_nonzero(mask)) == geometry.get("pixel_count")


def _has_its_spectrum(area: ExperimentItem, stack: ImageStack, grid: list | None) -> bool:
    """Whether the saved Z profile of an area is that of the pixels it takes
    in ``stack`` by these x and y (False too once the values were changed)."""
    saved = np.asarray(area.profile.values)
    if grid is None or saved.shape != stack.data.shape[:1]:
        return False
    mask = area_mask(area_geometry(area), *grid)
    if not mask.any():
        return False
    layers = np.unique(np.linspace(0, saved.size - 1, 8).round().astype(int))  # enough, of a large stack
    selected = np.stack([np.asarray(stack.data[layer])[mask] for layer in layers])
    # (Of angles the circular mean, as its record says; until 1.70.3 the plain one.)
    parameters = (stored_analysis_metadata(area) or {}).get("parameters") or {}
    now = area_statistic(selected, spectrum_statistic(area), period=parameters.get("angle_period"))
    return bool(np.allclose(now, saved[layers], rtol=1e-5, atol=0.0, equal_nan=True))


def _left_behind(
    area: ExperimentItem, stack: ImageStack, own: list | None, other: list | None, *, by_record: bool
) -> bool:
    """Whether an area drawn on ``stack`` has its place not by the x and y
    of now (``own``) but by ``other``: until athina 1.42.4 SetScale in the
    console did not take areas along. Its own spectrum tells which pixels it
    had (a point has one pixel anywhere, and an area moved by whole pixels as
    many as before); where the values were changed since, its record
    (``by_record``: only of an image that the console gave another scale)."""
    if other is None or (own is not None and all(map(np.array_equal, own, other))):
        return False
    if _has_its_spectrum(area, stack, own):
        return False
    geometry = area_geometry(area)
    return _has_its_spectrum(area, stack, other) or (
        by_record and only_rescaled(stack) and not _on_its_pixels(geometry, own) and _on_its_pixels(geometry, other)
    )


def _between_its_pixels(geometry: dict, stack: ImageStack) -> bool:
    """Whether a line on ``stack`` ends in the pixels that its record names."""
    for end in ("start", "end"):
        place, pixel = geometry.get(f"{end}_physical"), geometry.get(f"{end}_pixel")
        if place is None or pixel is None:
            return False
        for coords, value, index in zip((stack.x_coords, stack.y_coords), place, pixel):
            there = np.interp(float(index), np.arange(coords.size), coords)
            if abs(float(value) - there) > 1e-3 * abs(coords[-1] - coords[0]) / max(coords.size - 1, 1):
                return False
    return True


def on_other_axes(profile: ExperimentItem, image: ImageStack, restored: ImageStack) -> bool:
    """Whether a saved profile of ``image`` has its place by the axes of its
    backup ``restored`` already (see _left_behind)."""
    geometry = (stored_analysis_metadata(profile) or {}).get("geometry")
    units = geometry.get("axis_units") if isinstance(geometry, dict) else None
    if not isinstance(units, dict):
        return False
    if any(str(units.get(axis, "")) != image.axis_units(axis) for axis in "xy"):
        return True
    if area_geometry(profile) is None:
        return _between_its_pixels(geometry, restored) and not _between_its_pixels(geometry, image)
    grids = [_pixels_in_units(stack, units) for stack in (image, restored)]
    by_record = rescaled_in_console(image)
    return any(_left_behind(profile, stack, *grids, by_record=by_record) for stack in (image, restored))


def paired_stacks(first: ImageStack, second: ImageStack) -> tuple:
    """(x1, data1, data2, x2) for the moments in every pixel of two stacks:
    the energies of the second in the unit of the first (None: the same ones),
    its pixels by position (w2 stored with an axis the other way was paired
    with its mirrored pixels)."""
    x1 = np.asarray(first.z_coords, dtype=np.float64)
    x2 = np.asarray(second.z_coords, dtype=np.float64) * (
        unit_scale(second.axis_units("z"), first.axis_units("z")) or 1.0
    )
    same = x1.shape == x2.shape and np.allclose(x1, x2, rtol=0.0, atol=1e-9)
    return x1, first.data, second.along(first).data, None if same else x2


class SumRulesMixin:
    """The sum-rules methods of MainWindow (``self`` is the main window)."""

    def _init_sum_rules(self) -> None:
        # One sum-rules window, kept when closed (its settings and history).
        self.sum_rules_window: SumRulesWindow | None = None
        self._sum_rules_inputs: dict = {}
        # w1 and w2 as their spectra were made (see _sum_rules_state).
        self._sum_rules_made_from: list = []
        self._sum_rules_timer = QTimer(self)
        self._sum_rules_timer.setSingleShot(True)
        self._sum_rules_timer.setInterval(80)
        self._sum_rules_timer.timeout.connect(self._update_sum_rules_spectra)
        self._moment_map_runs = 0

    SUM_RULE_REGIONS = (
        ("roi", "Area in the image window"),
        ("image", "Whole image"),
    )

    def _sum_rule_sources(self) -> list[tuple[str, str]]:
        """(item id, label) of the datasets that give a spectrum for the
        sum rules: energy stacks and 1D profiles of eight points or more."""
        entries = []
        for item in self.experiment.items():
            if item.profile is not None:
                if item.profile.ndim == 1 and item.profile.size >= 8:
                    entries.append((item, "profile"))
            elif (
                item.is_image
                and item.stack is not None
                and not item.is_4d
                and item.stack.n_images >= 8
                # Complex stacks: a real part first (Extract to dataset…).
                and not complex_data.is_complex(item.stack.data)
            ):
                entries.append((item, f"{item.stack.n_images} energies"))
        names = self.experiment.list_names(item for item, _what in entries)
        return [
            (item.item_id, f"{name}  ({what})") for name, (item, what) in zip(names, entries)
        ]

    def _sum_rule_pair(
        self,
        entries: list[tuple[str, str]],
        current: tuple[str | None, str | None] = (None, None),
    ) -> tuple[str | None, str | None]:
        """w1 and w2: two datasets selected in the Data Browser, else the
        ones chosen before, else the active image and another of the same
        size (the other helicity), of its own folder first, else the first
        two."""
        ids = [item_id for item_id, _label in entries]
        selected = [i for i in self.workspace.selected_item_ids() if i in ids]
        if len(selected) >= 2:
            return selected[0], selected[1]
        if current[0] in ids and current[1] in ids:
            return current
        if self.active_window_id in ids:
            first = self.active_window_id
        elif selected:
            first = selected[0]
        elif ids:
            first = ids[0]
        else:
            return None, None
        item = self.experiment.get(first)

        def same_kind(other: ExperimentItem | None) -> bool:
            if other is None or other.item_id == first:
                return False
            if item.profile is None and other.profile is None:
                return other.stack.data.shape == item.stack.data.shape
            return (item.profile is None) == (other.profile is None)

        partners = [i for i in ids if same_kind(self.experiment.get(i))]
        # Scans in a folder each: the first of the experiment is another
        # scan's (the moments of scan2/cm came out with scan1/cp).
        beside = [i for i in partners if self.experiment.get(i).parent_id == item.parent_id]
        second = next(iter(beside or partners), next((i for i in ids if i != first), None))
        return first, second

    def open_sum_rules(self) -> None:
        """The XMCD sum rules of two helicity spectra: two energy stacks
        (the area drawn in the image window, or the whole image) or two
        saved z-profiles."""
        window = self.sum_rules_window
        created = window is None
        if created:
            window = SumRulesWindow(parent=self)
            window.sources_changed.connect(self._update_sum_rules_spectra)
            window.save_requested.connect(self._save_sum_rule_curves)
            window.maps_requested.connect(self.make_moment_maps)
            window.inspect_requested.connect(self.inspect_moment_maps_of_window)
            window.closed.connect(lambda _window: self._sum_rules_timer.stop())
            # Another set or area of a set: its spectra (later, so that a
            # refresh of the sets does not run into a refresh of spectra).
            window.set_bar.set_changed.connect(lambda _set: self._sum_rules_timer.start())
            window.set_bar.member_changed.connect(lambda _id: self._sum_rules_timer.start())
            window.member_spectra = self._sum_rule_member_spectra
            window.watch_sources = self._watch_sum_rule_sources
            self.sum_rules_window = window
        entries = self._sum_rule_sources()
        w1, w2 = self._sum_rule_pair(
            entries, (None, None) if created else window.source_ids()
        )
        window.set_sources(
            entries, w1, w2, list(self.SUM_RULE_REGIONS),
            "roi" if created else window.region(),
        )
        self._update_sum_rules_spectra()
        if created:
            place_beside(window, self._placement_anchor())
        window.show()
        window.raise_()
        window.activateWindow()

    def _refresh_sum_rule_sources(self) -> None:
        """Keep the sum rules' lists of datasets current while the window
        shows (datasets added, renamed or removed); the spectra are made
        again when w1 or w2 is gone."""
        window = self.sum_rules_window
        if window is None or not window.isVisible():
            return
        entries = self._sum_rule_sources()
        if entries != window.source_entries():
            ids = {item_id for item_id, _label in entries}
            current = window.source_ids()
            w1, w2 = (item_id if item_id in ids else None for item_id in current)
            window.set_sources(
                entries, w1, w2, list(self.SUM_RULE_REGIONS), window.region()
            )
            if (w1, w2) != current:
                self._sum_rules_timer.start()
                return
        self._sum_rules_follow_sources()

    def _sum_rules_state(self, item_ids) -> list:
        """What w1 and w2 are now: their data and metadata objects (which
        processing and edits replace; a drawing on the image does not), the
        chunk a 4D dataset shows, and their names and folders, which the
        window and what it saves and exports say."""
        state = []
        for item_id in item_ids:
            item = self.experiment.get(str(item_id)) if item_id else None
            state.append(
                None if item is None
                else (item.change_signature(), item.current_chunk, self.experiment.item_path(item.item_id))
            )
        return state

    def _sum_rules_follow_sources(self) -> None:
        """Make the spectra again when w1 or w2 changed since they were
        made (processed, edited, another chunk shown, renamed or moved)."""
        window = self.sum_rules_window
        if window is None or not window.isVisible():
            return
        if self._sum_rules_state(window.source_ids()) != self._sum_rules_made_from:
            self._sum_rules_timer.start()

    def _sum_rule_stack(self, item: ExperimentItem | None) -> bool:
        return item is not None and item.profile is None and item.stack is not None

    def _sum_rules_region_owner(self) -> str | None:
        """The stack whose image window gives the area: w1, or w2 when w1
        is a profile."""
        window = self.sum_rules_window
        if window is None:
            return None
        for item_id in window.source_ids():
            if item_id and self._sum_rule_stack(self.experiment.get(item_id)):
                return item_id
        return None

    def _update_sum_rules_spectra(self) -> None:
        """Give the sum-rules window the spectra of its w1 and w2."""
        self._sum_rules_timer.stop()
        window = self.sum_rules_window
        if window is None:
            return
        w1_id, w2_id = window.source_ids()
        window.set_sets(self._sum_rule_sets(w1_id, w2_id))
        self._sum_rules_made_from = self._sum_rules_state((w1_id, w2_id))
        message = ""
        if not w1_id or not w2_id:
            message = (
                "Choose w1 (μ+) and w2 (μ−): two energy stacks or two saved "
                "z-profiles."
            )
        elif w1_id == w2_id:
            message = "w1 and w2 are the same dataset: choose the other helicity for w2."
        spectra = None
        if not message:
            try:
                spectra = self._sum_rule_spectra(w1_id, w2_id, window.region())
            except ValueError as exc:
                message = str(exc)
        owner = self._sum_rules_region_owner()
        window.set_region_enabled(owner is not None)
        if spectra is None:
            self._sum_rules_inputs = {}
            window.clear_spectra(message)
            return
        self._sum_rules_inputs = spectra["inputs"]
        (x1, y1), (x2, y2) = spectra["curves"]
        window.set_spectra(
            x1, y1, y2,
            w2_x=x2,
            paired=spectra["paired"],
            x_label=spectra["x_label"],
            names=spectra["names"],
            region_text=spectra["region_text"],
            sources=spectra["record"],
        )

    def _sum_rule_spectra(self, w1_id: str, w2_id: str, region: str) -> dict:
        """The spectra of w1 and w2: a stack's mean over the area drawn in
        the image window (the same pixels in both stacks) or over the whole
        image; a profile as it is. ValueError with what to do when they
        cannot be made."""
        items = [self.experiment.get(w1_id), self.experiment.get(w2_id)]
        if any(item is None for item in items):
            raise ValueError("w1 or w2 is no longer in the Data Browser.")
        stacks = [item for item in items if self._sum_rule_stack(item)]
        mask = None
        geometry = None
        region_text = ""
        pixels = None
        if stacks:
            owner = stacks[0]
            shape = tuple(owner.stack.data.shape[1:])
            units = {"x": owner.stack.axis_units("x"), "y": owner.stack.axis_units("y")}
            if region.startswith("area:"):
                mask, geometry, region_text = self._sum_rule_area(region[5:], stacks)
            elif region == "roi":
                for other in stacks[1:]:
                    if tuple(other.stack.data.shape[1:]) != shape:
                        raise ValueError(
                            f"{owner.name} and {other.name} have images of different "
                            "sizes: one area needs aligned stacks of one size (or "
                            "choose Whole image)."
                        )
                display = self._sum_rules_display(owner.item_id)
                if display is None:
                    raise ValueError(
                        f"Open {owner.name} in an image window and draw an area "
                        "there, or choose Whole image."
                    )
                selection_type = display.viewer.active_selection_type()
                if selection_type not in {"point", "rectangle", "circle", "ellipse", "polygon"}:
                    raise ValueError(
                        f"Draw an area (rectangle, ellipse, polygon) in the image "
                        f"window of {owner.name}, or choose Whole image."
                    )
                selection = display.viewer.selection_geometry()
                mask = display.viewer.selection_mask()
                if selection is None or mask is None or not np.any(mask):
                    raise ValueError("The area holds no pixels.")
                if tuple(mask.shape) != shape:
                    raise ValueError("The area does not fit the images of w1 and w2.")
                geometry, _bounds = self._selection_metadata(owner, selection, mask)
                count = int(np.count_nonzero(mask))
                region_text = f"{selection_type.capitalize()} in {owner.name}: {count} px"
            else:
                counts = [int(np.prod(item.stack.data.shape[1:])) for item in stacks]
                geometry = {"type": "whole_image", "pixel_count": counts[0], "axis_units": units}
                region_text = (
                    f"Whole image: {counts[0]} px" if len(set(counts)) == 1
                    else f"Whole images: {' and '.join(str(n) for n in counts)} px"
                )
        curves = []
        labels = []
        units = []
        record = {}
        for variable, item in zip(("w1", "w2"), items):
            if self._sum_rule_stack(item):
                # Pixel by position, as the area was drawn on the first stack:
                # a stack stored with y or x the other way gave the spectrum
                # of the mirrored place.
                values = self._layer_means(item.stack.along(stacks[0].stack).data, mask)
                x = np.asarray(item.stack.z_coords, dtype=np.float64)
                labels.append(item.stack.axis_label("z"))
                units.append(item.stack.axis_units("z"))
            else:
                profile = item.profile
                axis = profile.dims[0]
                x = np.asarray(
                    profile.coords[axis].values if axis in profile.coords
                    else np.arange(profile.size),
                    dtype=np.float64,
                )
                values = self._profile_values(item)
                labels.append(self._profile_axis_label(profile))
                units.append(self._profile_x_unit(profile))
            # One in keV beside one in eV: w2 at the energies of w1.
            curves.append((x * (unit_scale(units[-1], units[0]) or 1.0), values))
            record[variable] = {
                "item_id": item.item_id,
                "name": item.name,
                "data_browser_path": self.experiment.item_path(item.item_id),
                "kind": "stack" if self._sum_rule_stack(item) else "profile",
            }
        paired = None
        if len(stacks) == 2 and stacks[0].stack.data.shape[1:] == stacks[1].stack.data.shape[1:]:
            paired = mm.paired_means(curves, [item.stack.along(stacks[0].stack).data for item in stacks], mask)
        if stacks:
            record["region"] = {"mode": region, "geometry": deepcopy(geometry)}
            if paired is not None and paired[2]:
                record["region"]["pixels_with_a_value_in_one_stack_only"] = paired[2]
                region_text += f", {paired[2]} left out where only w1 or w2 has a value"
            pixels = (
                int(np.count_nonzero(mask)) if mask is not None
                else int(np.prod(stacks[0].stack.data.shape[1:]))
            )
        return {
            "curves": curves,
            "paired": None if paired is None else paired[:2],
            "pixels": pixels,
            "names": (items[0].name, items[1].name),
            "x_label": labels[0],
            "region_text": region_text,
            "record": record,
            "inputs": {
                "w1": items[0].item_id,
                "w2": items[1].item_id,
                "region": region if stacks else None,
                "geometry": geometry,
                "x_label": labels[0],
            },
        }

    # ---------------------------------------------------------------- sets
    def _sum_rule_sets(
        self, w1_id: str | None, w2_id: str | None, *, sets: list[SpectrumSet] | None = None
    ) -> list[SpectrumSet]:
        """The sets of areas the sum rules can step through: those on an
        image of the size of w1 and w2 (two stacks); ``sets``: all the sets
        (found again when not given)."""
        items = [self.experiment.get(str(item_id)) if item_id else None for item_id in (w1_id, w2_id)]
        if not all(self._sum_rule_stack(item) for item in items):
            return []
        shape = tuple(items[0].stack.data.shape[1:])
        if tuple(items[1].stack.data.shape[1:]) != shape:
            return []
        chosen = []
        for spectrum_set in find_sets(self.experiment) if sets is None else sets:
            image = self.experiment.get(spectrum_set.source_id)
            if (
                spectrum_set.kind == "areas"
                and image is not None
                and image.stack is not None
                and tuple(image.stack.data.shape[1:]) == shape
            ):
                chosen.append(spectrum_set)
        return chosen

    def _sum_rule_area(
        self, area_id: str, stacks: list[ExperimentItem]
    ) -> tuple[np.ndarray, dict, str]:
        """The pixels of a saved area (a Z profile of a set) in the stacks
        of w1 and w2, its record and the words for it."""
        area = self.experiment.get(str(area_id))
        geometry = area_geometry(area) if area is not None else None
        if geometry is None:
            raise ValueError("The area of the set is no longer in the Data Browser.")
        owner = stacks[0]
        shape = tuple(owner.stack.data.shape[1:])
        for other in stacks[1:]:
            if tuple(other.stack.data.shape[1:]) != shape:
                raise ValueError(
                    f"{owner.name} and {other.name} have images of different sizes: "
                    "the areas of a set need aligned stacks of one size."
                )
        units, image = geometry.get("axis_units") or {}, self.experiment.get(area_source_id(area))
        if image is not None and shape_is_lost(area, image.metadata):
            raise ValueError(
                f"The steps of {image.name} changed unevenly since {area.name} was measured: "
                "its area has no place on the image. Draw it again."
            )
        # Drawn on w2: by its axes, whatever scale w1 has. (An area goes with its
        # image: Set scaling takes it to the new axes, and what is cut or binned
        # keeps its place.) Pixel by pixel w2 lies on w1.
        on_w2 = any(image is other for other in stacks[1:])
        grid = None if on_w2 else _pixels_in_units(owner.stack, units)
        if grid is None and self._sum_rule_stack(image) and tuple(image.stack.data.shape[1:]) == shape:
            # Drawn on an image with another scale (µm, and w1 in pixels): the
            # same pixels, not the same numbers, which are another place.
            grid = _pixels_in_units(image.stack.along(owner.stack), units)
        if on_w2 and grid is not None and _left_behind(
            area,
            image.stack,
            _pixels_in_units(image.stack, units),
            _pixels_in_units(owner.stack.along(image.stack), units),
            by_record=rescaled_in_console(image.stack),
        ):
            grid = _pixels_in_units(owner.stack, units)
        if grid is None and on_w2:
            # w2 has a unit by now that the area's is none of (a backup in pixels, restored
            # after Set scaling and binning): w1 may have it.
            grid = _pixels_in_units(owner.stack, units)
        mask = area_mask(geometry, *(grid or (owner.stack.x_coords, owner.stack.y_coords)))
        count = int(np.count_nonzero(mask))
        if mask.shape != shape or not count:
            raise ValueError(f"The area {area.name} holds no pixels of {owner.name}.")
        record = deepcopy(geometry)
        record["area"] = {"item_id": area.item_id, "name": area.name}
        record["pixel_count"] = count
        return mask, record, f"Area {area.name}: {count} px"

    def _sum_rule_member_spectra(self, area_id: str) -> dict:
        """The spectra of w1 and w2 over one area of a set."""
        window = self.sum_rules_window
        if window is None:
            raise ValueError("The sum rules window is closed.")
        w1_id, w2_id = window.source_ids()
        if not w1_id or not w2_id:
            raise ValueError("Choose w1 and w2 first.")
        return self._sum_rule_spectra(w1_id, w2_id, f"area:{area_id}")

    def _watch_sum_rule_sources(self) -> Callable[[], bool]:
        """A function that tells later whether w1 or w2 holds other values
        or energies than now, or shows another chunk (not one removed)."""

        def held(item_id: str) -> tuple | None:
            item = self.experiment.get(item_id)
            if item is None or (item.profile is None and item.stack is None):
                return None
            if item.profile is None:
                return item.full_stack.data, np.array(item.stack.z_coords), item.current_chunk
            axis = item.profile[item.profile.dims[0]]  # its positions where it has no values
            return item.profile.data, np.array(axis.values), 0

        window = self.sum_rules_window
        then = {}
        for item_id in window.source_ids() if window is not None else ():
            now = held(item_id) if item_id else None
            if now is not None:
                then[item_id] = ValuesThen(now[0]), *now[1:]

        def changed() -> bool:
            for item_id, (values, energies, chunk) in then.items():
                now = held(item_id)
                if now is not None and not (
                    now[2] == chunk and np.array_equal(now[1], energies) and values.are(now[0])
                ):
                    return True
            return False

        return changed

    # ---------------------------------------------------------------- maps
    def make_moment_maps(self) -> None:
        """Maps of the moments in every pixel of w1 and w2 with the sum
        rules of the window: ask how (the dialog), then fit every pixel with
        the window's spectra, or integrate it by itself, in the background and
        save the maps in a new folder."""
        window = self.sum_rules_window
        if window is None or not window.can_make_maps():
            return
        title = "Moment maps"
        items = [self.experiment.get(str(item_id)) for item_id in window.source_ids()]
        if not all(self._sum_rule_stack(item) for item in items):
            QMessageBox.information(
                window, title, "Moment maps need two energy stacks as w1 and w2."
            )
            return
        # The dialog names the split: that of a change made just now, too.
        self._finish_sum_rules()
        if window.result is None:
            QMessageBox.warning(window, title, f"No maps were made:\n{window.error}")
            return
        first, second = items
        shape = tuple(int(n) for n in first.stack.data.shape[1:])
        if tuple(int(n) for n in second.stack.data.shape[1:]) != shape:
            QMessageBox.information(
                window,
                title,
                f"{first.name} and {second.name} have images of different sizes: "
                "moment maps need aligned stacks of one size.",
            )
            return
        names = xe.EDGE_SETS[sr.EDGES[window.settings.edge]["edge_set"]]["names"]
        # In the stacks' energy unit (0.71125 keV read "0.7 eV").
        energy_unit = first.stack.axis_units("z") or "eV"
        split_text = f"{names[0]} | {names[1]} split ({window.result.split:.6g} {energy_unit})"
        dialog = MomentMapsDialog(
            (first.name, second.name),
            shape,
            split_text,
            folder=f"{first.name} moment maps",
            match=window.settings.match,
            edges=names,
            parent=window,
        )
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        options = dialog.options() if accepted else None
        dialog.deleteLater()
        if not accepted:
            return
        self._finish_sum_rules()
        if window.result is None:
            # A number typed last, without Return: its box gave it when the dialog opened.
            QMessageBox.warning(window, title, f"No maps were made:\n{window.error}")
            return
        self._run_moment_maps(
            first, second, deepcopy(window.settings), float(window.result.split), options,
            spectra=window.spectra(), region=window.region_record(), step=float(window.result.jump),
        )

    def _finish_sum_rules(self) -> None:
        """Take in what changed just now: the area, a stack or a setting."""
        if self._sum_rules_timer.isActive():
            self._update_sum_rules_spectra()
        self.sum_rules_window._finish_refresh()

    def _run_moment_maps(
        self,
        first: ExperimentItem,
        second: ExperimentItem,
        settings: sr.SumRuleSettings,
        split: float,
        options: MomentMapOptions,
        *,
        spectra: tuple | None = None,
        region: dict | None = None,
        step: float | None = None,
    ) -> None:
        """``spectra``: the (x, w1, w2) all pixels are fitted with, and the
        ``region`` they come from, for ``options.fitted``. ``step``: their edge
        step, for the pixels without an edge."""
        self._moment_map_runs += 1
        task_id = f"moment_maps_{self._moment_map_runs}"
        label = f"Moment maps of {first.name} / {second.name}"
        experiment = self.experiment
        x1, data1, data2, x2 = paired_stacks(first.stack, second.stack)
        reference = mf.Reference(*spectra, settings, split) if options.fitted else None
        # The stack the maps are made of: cropped meanwhile, the save failed.
        first_then, chunks_then = first.stack, ([int(first.current_chunk)] if first.is_4d else None)
        # What Inspect needs to fit a pixel again: the run, the region of the
        # spectra, and whether w1 and w2 are still what they are now.
        second_then, fit = second.stack, {}
        if options.fitted:
            fit = {"fit_id": uuid.uuid4().hex, "region": deepcopy(region)}
            if second.is_4d:
                fit["w2_chunks"] = [int(second.current_chunk)]
        folder_then = self.experiment.current_folder_id
        self.task_center.update_task(task_id, label, 0, 1)
        self.statusBar().showMessage(f"{label}…")
        progress = Progress(
            lambda done, total: self.task_center.update_task(task_id, label, done, total),
            self,
        )

        def work() -> mm.MomentMaps:
            shared = {
                "x2": x2,
                "binning": options.binning,
                "leave_out": options.leave_out,
                "progress": lambda done, total: progress.changed.emit(int(done), int(total)),
                # Another experiment opened: stop, nothing will be saved.
                "cancelled": lambda: self.experiment is not experiment,
            }
            if reference is None:
                return mm.pixel_moments(
                    x1, data1, data2, settings, split=split, match_once=options.match_once, step=step, **shared
                )
            maps = mf.fit_moments(x1, data1, data2, reference, **shared)
            fit["fingerprints"] = [self._xmld_source_fingerprint(stack) for stack in (first_then, second_then)]
            return maps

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
                or any(self.experiment.get(item.item_id) is None for item in (first, second))
            ):
                self.task_center.update_task(
                    task_id, f"{label}: not saved, w1, w2 or their experiment is closed",
                    1, 1, state="cancelled",
                )
                return
            if error is not None:
                self.task_center.update_task(task_id, label, 0, 1, state="failed")
                self.statusBar().showMessage(f"{label}: failed.")
                QMessageBox.warning(self, "Moment maps", f"No maps were made:\n{error}")
                return
            try:
                folder = self._save_moment_maps(
                    maps, first, second, settings, options, stack=first_then, chunks=chunks_then,
                    parent_id=self._folder_of_start(folder_then), fit=fit,
                )
            except Exception as exc:  # the task must not stay "running"
                logging.getLogger(__name__).exception("Saving moment maps failed")
                self.task_center.update_task(task_id, label, 0, 1, state="failed")
                QMessageBox.warning(self, "Moment maps", f"The maps could not be saved:\n{exc}")
                return
            self.task_center.update_task(task_id, label, 1, 1, state="finished")
            kept = int(np.count_nonzero(maps.kept))
            empty = "".join(
                f"; left out: layer{'s' if len(layers) > 1 else ''} {', '.join(map(str, layers[:5]))}"
                f"{' …' if len(layers) > 5 else ''} of {item.name} (no values)"
                for item, layers in zip((first, second), maps.empty_layers) if layers
            )
            if maps.unpaired:
                empty += f"; {maps.unpaired} camera pixels left out at the energies where only w1 or w2 has a value"
            if maps.changing:
                empty += f"; {maps.changing} pixel{' of the maps is' if maps.changing == 1 else 's of the maps are'} not of the same camera pixels at all energies"
            against = (
                f"; r is negative in {maps.against_the_step} of them, their moments mean nothing "
                "(a falling background?)"
                if maps.against_the_step else ""
            )
            if maps.uneven_light:
                against += (
                    f"; the light of w1 and w2 differs over the image: that alone changes m_orb by about "
                    f"± {maps.uneven_light:.2g}, so match w2 in each pixel"
                )
            count = len(options.maps)
            where = self.experiment.folder_path(folder.folder_id)
            self.statusBar().showMessage(
                f"Saved {count} moment map{'s' if count > 1 else ''}"
                f"{' and the ± of each' if len(options.all_maps) > count else ''} in "
                f"{where} ({kept} of {maps.kept.size} pixels kept{against}){empty}"
                + (". Inspect shows the fit of each pixel." if options.fitted else "")
            )
            # Not in the status bar: it cut them, and is behind the sum rules window.
            if options.fitted and (said := maps.remarks()):
                QMessageBox.information(
                    self, "Moment maps",
                    "\n\n".join([f"Saved in {where}. The reference: the spectra of the sum rules window.", *said]),
                )

        job = BackgroundCall(work, on_done=done, parent=self)
        self._background_calls.append(job)
        job.start()

    def _save_moment_maps(
        self,
        maps: mm.MomentMaps,
        first: ExperimentItem,
        second: ExperimentItem,
        settings: sr.SumRuleSettings,
        options: MomentMapOptions,
        *,
        stack: ImageStack | None = None,
        chunks: list[int] | None = None,
        parent_id: str | None = None,
        fit: dict | None = None,
    ):
        """The maps as images in a new folder (in the current one, or in
        ``parent_id``), on the x
        and y of ``stack`` (the one of w1 they were made of; w1's by
        default), each with how it was made. ``fit``: of fitted maps, what
        Inspect needs (:meth:`_run_moment_maps`)."""
        stack = first.stack if stack is None else stack
        parent_id = parent_id or self.experiment.current_folder_id
        taken = {
            folder.name.casefold() for folder in self.experiment.folders(parent_id)
        }
        name, number = options.folder, 2
        while name.casefold() in taken:
            name = f"{options.folder} {number}"
            number += 1
        folder = self.experiment.create_folder(name, parent_id=parent_id)
        rows, columns = maps.orbital.shape
        binning = maps.binning
        coords = stack.data_array.coords

        def binned(axis: str, count: int) -> xr.DataArray:
            values = np.asarray(coords[axis].values, dtype=np.float64)
            values = values[: count * binning].reshape(count, binning).mean(axis=1)
            return xr.DataArray(values, dims=(axis,), attrs=dict(coords[axis].attrs))

        y, x = binned("y", rows), binned("x", columns)
        w1_source, w2_source = (
            source_metadata(item, data_browser_path=self.experiment.item_path(item.item_id))
            for item in (first, second)
        )
        sources = {
            "w1": first.name,
            "w2": second.name,
            "w1_data_browser_path": w1_source["data_browser_path"],
            "w2_data_browser_path": w2_source["data_browser_path"],
        }
        if options.fitted:
            record = mf.maps_record(maps, sources)
            record["fit_id"] = fit["fit_id"]
            if fit.get("region"):
                record["reference"]["region"] = fit["region"]
            if "w2_chunks" in fit:
                record["w2_chunks"] = fit["w2_chunks"]
            record["reference"] = record.pop("reference")  # last in History, as it is long
            for source, fingerprint in zip((w1_source, w2_source), fit["fingerprints"]):
                source["snapshot_fingerprint"] = fingerprint
        else:
            record = mm.maps_record(maps, settings, sources)
        # p, q and r are integrals over the energy: in the stacks' unit
        # (labelled eV while they held keV).
        energy_unit = stack.axis_units("z") or "eV"
        map_units = {key: energy_unit for key in ("p", "q", "r")}
        names, labels = {**mm.MAP_NAMES, **mf.ERROR_NAMES}, {**mm.MAP_LABELS, **mf.ERROR_LABELS}
        for key in options.all_maps:
            quantity, value = names[key], key.removesuffix("_error")
            data_array = xr.DataArray(
                np.asarray(maps.get(key), dtype=np.float64)[np.newaxis],
                dims=("z", "y", "x"),
                coords={
                    "z": xr.DataArray(
                        [0.0], dims=("z",), attrs={"long_name": "layer", "units": "index"}
                    ),
                    "y": y,
                    "x": x,
                },
                attrs={"quantity": labels[key], "units": map_units.get(value, MAP_UNITS[value])},
                name=quantity,
            )
            map_stack = ImageStack.from_xarray(
                data_array, name=quantity, source_path=stack.source_path
            )
            self._record_image_operation(
                map_stack,
                first,
                "xmcd_moment_maps",
                function_name="fit_moments" if options.fitted else "pixel_moments",
                source_record=w1_source,
                map=key,
                w2_source=w2_source,
                **({"chunks": chunks} if chunks is not None else {}),
                **record,
            )
            self.experiment.add_stack(
                map_stack, name=quantity, kind="moment map", derived=True,
                parent_id=folder.folder_id,
            )
        self._refresh_browser(select_id=folder.folder_id)
        return folder

    def _sum_rules_display(self, item_id: str):
        """The image window of ``item_id`` whose area the sum rules take:
        the active one, else one with an area drawn, else the first."""
        displays = list(self._stack_displays_for_item(str(item_id)))
        active = self._active_stack_display_window
        with_area = [
            display for display in displays
            if area_selection(display.viewer) is not None
            or display.viewer.point_selection.isVisible()
        ]
        if active in with_area:
            return active
        if with_area:
            return with_area[0]
        if active in displays:
            return active
        return self.stack_display_windows.get(str(item_id))

    @staticmethod
    def _layer_means(data, mask) -> np.ndarray:
        """The mean of each layer of a stack over ``mask`` (or all of it),
        pixels without a value left out; one layer at a time, and only the rows and
        columns the mask reaches, so a large stack is not read whole."""
        values = np.empty(int(data.shape[0]), dtype=np.float64)
        rows = columns = slice(None)
        if mask is not None:
            mask = np.asarray(mask, dtype=bool)
            filled_rows = np.flatnonzero(mask.any(axis=1))
            filled_columns = np.flatnonzero(mask.any(axis=0))
            if filled_rows.size and filled_columns.size:
                rows = slice(int(filled_rows[0]), int(filled_rows[-1]) + 1)
                columns = slice(int(filled_columns[0]), int(filled_columns[-1]) + 1)
                mask = mask[rows, columns]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a layer of NaN
            for index in range(values.size):
                layer = mm.without_infinities(np.asarray(data[index, rows, columns]))
                values[index] = np.nanmean(
                    layer[mask] if mask is not None else layer, dtype=np.float64
                )
        return values

    def _schedule_sum_rules_update(self, item_id: str) -> None:
        """The area changed in an image window: update the sum rules when
        their spectra come from it."""
        window = self.sum_rules_window
        if (
            window is None
            or not window.isVisible()
            or window.region() != "roi"
            or self._sum_rules_region_owner() != str(item_id)
        ):
            return
        self._sum_rules_timer.start()

    def _save_sum_rule_curves(self, payload) -> None:
        """Save the XMCD, the XAS and the edge steps of the sum rules (with
        the points, integrals and moments); the XMCD is shown."""
        inputs = dict(self._sum_rules_inputs)
        first = self.experiment.get(str(inputs.get("w1", "")))
        second = self.experiment.get(str(inputs.get("w2", "")))
        if first is None or second is None:
            QMessageBox.information(
                self,
                "Save sum rules",
                "Nothing was saved: w1 or w2 is no longer in the Data Browser.",
            )
            return
        sources = [
            {"variable": "w1", "item_id": first.item_id, "name": first.name},
            {"variable": "w2", "item_id": second.item_id, "name": second.name},
        ]
        y_labels = {
            "xmcd": "XMCD (edge step = 1)",
            "xas": "XAS (edge step = 1)",
            "edge steps": "Edge steps (edge step = 1)",
        }
        saved = []
        with self.one_browser_refresh():  # one refresh for all the curves
            for index, (x_values, y_values, name, details) in enumerate(payload):
                operation = deepcopy(dict(details))
                operation["input_profiles"] = deepcopy(sources)
                y_label = y_labels.get(str(details.get("curve", "")), "Signal")
                saved.append(
                    self._save_sum_rule_curve(
                        first, x_values, y_values, str(name), operation, inputs,
                        y_label, show_on_source=index == 0,
                    )
                )
        if not saved:
            return
        self.display_experiment_item(saved[0].item_id)
        self.statusBar().showMessage(
            f"Saved {saved[0].name} and {len(saved) - 1} more curves in "
            f"{self.experiment.folder_path(saved[0].parent_id)}"
        )

    def _save_sum_rule_curve(
        self,
        source: ExperimentItem,
        x_values,
        y_values,
        name: str,
        operation: dict,
        inputs: dict,
        y_label: str,
        *,
        show_on_source: bool,
    ) -> ExperimentItem:
        x = np.asarray(x_values, dtype=np.float64)
        values = np.asarray(y_values, dtype=np.float64)
        safe_name = name_part(name) or "sum_rules"
        if self._sum_rule_stack(source):
            z_attrs = dict(source.stack.data_array.coords["z"].attrs)
            metadata = analysis_metadata(
                "z_profile",
                source,
                deepcopy(inputs.get("geometry") or {}),
                data_browser_path=self.experiment.item_path(source.item_id),
                parameters={
                    "statistic": "mean",
                    "statistic_label": "mean value",
                    "profile_operation": operation,
                },
                result={
                    "x_label": str(inputs.get("x_label", "")),
                    "y_label": y_label,
                    "data_name": safe_name,
                    "z_axis_attrs": z_attrs,
                    "derived_profile_name": name,
                    "operation_source": "sum_rules_window",
                },
            )
            profile = z_profile_data_array(x, values, metadata=metadata, z_attrs=z_attrs)
            item = self._save_line_analysis(
                profile, name=f"{source.name}_{safe_name}_zprof", kind="z profile"
            )
            annotated = self._annotate_saved_analysis(
                item, show_on_source=show_on_source and inputs.get("region") == "roi"
            )
            self._refresh_profile_overview_for_metadata(annotated)
            return item
        metadata = get_analysis_metadata(source)
        if isinstance(metadata, dict):
            metadata = deepcopy(metadata)
            parameters = dict(metadata.get("parameters", {}))
            parameters["profile_operation"] = operation
            metadata["parameters"] = parameters
            result = dict(metadata.get("result", {}))
            result.update(
                {
                    "y_label": y_label,
                    "derived_profile_name": name,
                    "operation_source": "sum_rules_window",
                }
            )
            metadata["result"] = result
            axis = source.profile.dims[0]
            z_attrs = (
                dict(source.profile.coords[axis].attrs) if axis in source.profile.coords else {}
            )
            profile = z_profile_data_array(x, values, metadata=metadata, z_attrs=z_attrs)
            with_step_named(profile, source, operation)
            item = self._save_line_analysis(
                profile, name=f"{source.name}_{safe_name}_zprof", kind="z profile"
            )
            annotated = self._annotate_saved_analysis(item, show_on_source=False)
            self._refresh_profile_overview_for_metadata(annotated)
            return item
        return self._save_plain_profile_operation(
            source, x, values, name, operation, inputs=operation["input_profiles"],
            y_label=y_label,
        )
