"""Other curves in the profile windows: saved profiles added to a graph, put
where its axis has their unit, and Compare, the same area or line on another
image; both follow their datasets. MainWindow takes these methods from
:class:`ProfileCurvesMixin`.
"""

from __future__ import annotations

import logging
from functools import partial

import numpy as np
import xarray as xr
from PyQt6.QtWidgets import QApplication, QMessageBox

from pyathina.analysis import (
    ANALYSIS_ANNOTATION_KEY,
    area_mask,
    area_profile,
    geometry_in_units,
    missing_place_unit,
    points_in_units,
    stored_analysis_metadata,
)
from pyathina.app_xps_profiles import XPS_MIN_BINDING_ENERGY_EV
from pyathina.energy_calibration import unlike_energies
from pyathina.experiment import ExperimentItem
from pyathina.formatting import (
    attrs_unit,
    composed,
    in_units,
    missing_unit_text,
    no_unit,
    one_unit_missing,
    unlike_units_text,
)
from pyathina.image_operations import angle_period
from pyathina.lineslice import LineSliceWindow
from pyathina.models import format_axis_value, line_in_image
from pyathina.operation_dialogs import ask_choice
from pyathina.profile_graph import ProfileGraphMixin
from pyathina.profile_operations import on_same_points
from pyathina.profile_sampling import (
    sample_line_profile_from_points,
    sample_xps_profile_from_points,
    strip_sides,
    strip_width_px,
    xps_display_axis,
)
from pyathina.xpsprofile import XPSProfileWindow
from pyathina.xy_curves import curve_name, curve_over

# The live profiles' log, not one of this file's own.
logger = logging.getLogger("pyathina.app_profiles")


def _ranges_meet(first, second) -> bool:
    """Whether the values of two axes have a range in common."""
    first, second = (values[np.isfinite(values)] for values in (np.asarray(first), np.asarray(second)))
    return bool(
        first.size and second.size
        and max(first.min(), second.min()) <= min(first.max(), second.max())
    )


# Compare: the line or area is off the other image, or on its missing pixels.
NO_VALUES = "no curve of {}: it has no values there"


class ProfileCurvesMixin:
    """Other curves on a profile's graph: added ones, and Compare."""

    def _profile_append_graph_targets(self) -> list[tuple[str, object]]:
        targets: list[tuple[str, object]] = []

        def add_target(window, label: str) -> None:
            if window is None or not callable(
                getattr(window, "add_dropped_profile", None)
            ):
                return
            try:
                visible = bool(window.isVisible())
            except RuntimeError:
                return
            if not visible:
                return
            # By the title the user gave it, if any (Window Title…).
            targets.append((window.own_title or label, window))

        add_target(self.line_profile_window, "Line profile")
        add_target(self.z_profile_window, "Z profile")
        for window in self._iter_xps_profile_windows():
            source_name = getattr(window, "_source_name", "") or "XPS profile"
            add_target(window, f"XPS profile - {source_name}")
        for _profile_id, window in self._all_saved_profile_entries():
            name = getattr(window, "_profile_name", "") or window.windowTitle()
            viewers = self._saved_profile_viewers_for_item(window.item_id)
            if len(viewers) > 1:
                index = self.saved_profile_registry.window_index(window)
                name = f"{name} (window {index})"
            add_target(window, f"Saved profile - {name}")
        items = (
            self.experiment.get(
                str(getattr(window, "item_id", "") or self._profile_window_source_id(window))
            )
            for _label, window in targets
        )
        labels = self.experiment.list_names(items, [label for label, _window in targets])
        return [(label, window) for label, (_label, window) in zip(labels, targets)]

    def ask_plot_y_vs_x(self) -> None:
        """Graph > Plot Y vs X…: which of the two selected curves is Y?"""
        ids = self.workspace.selected_profile_item_ids()
        if len(ids) != 2:
            return
        first, second = (self.experiment.get(item_id).name for item_id in ids)
        choice = ask_choice(
            self, "Plot Y vs X", "Plot the values of one curve over those of the other:",
            [(f"{first} vs {second}", True), (f"{second} vs {first}", True)],
        )
        if choice is not None:
            self.plot_y_vs_x(*(ids if choice == 0 else ids[::-1]))

    def plot_y_vs_x(self, y_id: str, x_id: str) -> None:
        """A curve of the values of one dataset over those of another (Data
        Browser), saved beside the first and shown."""
        y, x = (self.experiment.get(item_id) for item_id in (y_id, x_id))
        if y is None or x is None:
            return
        try:
            curve, note = curve_over(y, x)
        except ValueError as error:
            QMessageBox.information(self, "Plot Y vs X", f"{error}.")
            return
        saved = self.experiment.add_profile(
            curve, name=curve_name(y.name, x.name), kind="Y vs X", parent_id=y.parent_id
        )
        self._refresh_browser(select_id=saved.item_id)
        self._mark_experiment_dirty("plot_y_vs_x")
        self.display_experiment_item(saved.item_id)
        self.statusBar().showMessage(f"Plotted {y.name} vs {x.name} as {saved.name}{f': {note}' if note else ''}.")

    def display_datasets(self, item_ids) -> None:
        """Display of the Data Browser: each image in a window of its own, the
        1D datasets in one graph, as Igor's Display w1, w2."""
        items = [item for item in map(self.experiment.get, item_ids) if item is not None]
        curves = [item for item in items if item.profile is not None]
        empty = [item.name for item in items if item.stack is not None and item.stack.is_empty]
        for item in items:
            if item.stack is not None and not item.stack.is_empty:
                self.display_experiment_item(item.item_id)
        said = ""
        if curves:
            graph = self.display_saved_profile(curves[0])
            if curves[1:]:
                self.append_profiles_to_graph([item.item_id for item in curves[1:]], graph)
                said = f"{self.statusBar().currentMessage()}. "  # of their units, too
        if empty:
            self.notify(f"{said}No pixels to display: {', '.join(empty)}.")

    def append_profiles_to_graph(self, item_ids, graph_window) -> None:
        if graph_window is None or not callable(
            getattr(graph_window, "add_dropped_profile", None)
        ):
            QMessageBox.information(
                self,
                "No profile graph",
                "Open a line, XPS, Z, or saved profile graph first.",
            )
            return
        self._add_dropped_profiles(graph_window, item_ids)
        graph_window.show()
        graph_window.raise_()
        graph_window.activateWindow()
        self._set_1d_operations_target(graph_window)

    def _add_dropped_profiles(self, window, item_ids, *, repeats: bool = False) -> None:
        """``repeats``: one named twice is added twice (a graph as it was
        saved); selected and dropped, each comes once."""
        added = []
        rejected = []
        target_item_id = str(getattr(window, "item_id", "") or "")
        ids = [str(value) for value in item_ids]
        for item_id in ids if repeats else dict.fromkeys(ids):
            if target_item_id and item_id == target_item_id:
                continue
            item = self.experiment.get(item_id)
            if item is None or item.profile is None or item.profile.ndim != 1:
                rejected.append(item_id)
                continue
            self._add_curve_of(window, item)
            added.append(item.name)
        if added:
            window.refresh_added_curves()
            window.autoscale()
            self._refresh_1d_operations_target(window)
            self.statusBar().showMessage(
                "Added profile line" + ("s: " if len(added) > 1 else ": ")
                + ", ".join(added)
                + self._unlike_curves_note(window)
            )
        if rejected:
            QMessageBox.information(
                window,
                "Profiles only",
                "Only saved one-dimensional profiles can be dropped onto "
                "a profile plot.",
            )

    @staticmethod
    def _profile_x_unit(profile: xr.DataArray) -> str:
        axis = profile.dims[0]
        return attrs_unit(profile.coords[axis].attrs) if axis in profile.coords else ""

    def _added_curve_x(self, profile: xr.DataArray) -> tuple[np.ndarray, dict]:
        """A saved profile's x values and, for the graph it is added to, the
        unit they are in, whether that is of a scale set by hand, and what
        its axis is called."""
        axis = profile.coords[profile.dims[0]]
        return np.asarray(axis.values), {
            "unit": self._profile_x_unit(profile),
            "calibrated": "calibration_scale" in axis.attrs,
            "label": self._profile_axis_label(profile),
        }

    def _graphs_with_curves_of(self, item_id: str) -> list:
        """The graphs with added curves whose own curve, or one of the added
        ones, is of a dataset."""
        return [
            window
            for window in QApplication.topLevelWidgets()
            if getattr(window, "_dropped_profiles", None)
            and (
                item_id in (str(getattr(window, "item_id", "")), self._profile_window_source_id(window))
                or any(entry["item_id"] == item_id for entry in window._dropped_profiles)
            )
        ]

    def _add_curve_of(self, window, item: ExperimentItem) -> None:
        """The curve of a dataset on a graph; the caller refreshes the legend
        after the last one (refresh_added_curves)."""
        x, x_unit = self._added_curve_x(item.profile)
        mark = (stored_analysis_metadata(item) or {}).get(ANALYSIS_ANNOTATION_KEY) or {}
        window.add_dropped_profile(
            item.item_id,
            self._profile_part_name(item),
            x,
            self._profile_values(item),
            **x_unit,
            angle_period=self._profile_angle_period(item),
            mark_color=str(mark.get("color", "")),
            y_label=self._profile_value_label(item.profile, stored_analysis_metadata(item) or {}),
            legend=False,
        )

    def _refresh_added_curves(self, item: ExperimentItem) -> None:
        """Curves of ``item`` added to other graphs take its values as they
        are now: w1 / w2 there divided by those of when it was added, under
        the dataset's name. A graph that showed all its curves still does; one
        that was zoomed stays so."""
        self._refresh_error_bars()
        if item.profile is None or item.profile.ndim != 1:
            return
        for window in self._graphs_with_curves_of(item.item_id):
            if not any(entry.get("item_id") == item.item_id for entry in window._dropped_profiles):
                continue
            x, x_unit = self._added_curve_x(item.profile)
            extent, look = window.extent_shown(), window.graph_look
            whole = all(
                look.shows_whole(name, look.view_of(name).viewRange()[int(name != "bottom")], ends) for name, ends in extent.items()
            )
            window.update_dropped_profile(
                item.item_id,
                self._profile_part_name(item),
                x,
                self._profile_values(item),
                **x_unit,
                angle_period=self._profile_angle_period(item),
                y_label=self._profile_value_label(item.profile, stored_analysis_metadata(item) or {}),
            )
            if whole and window.extent_shown() != extent:
                window._show_whole_curves()
            self._refresh_1d_operations_target(window)

    @staticmethod
    def _unlike_curves_note(window) -> str:
        """For the status bar: the curves added to a graph whose unit cannot
        be converted into that of its axis, or is missing."""
        note = ""
        for entry in window._dropped_profiles:
            as_own = entry.get("taken_as_own", False)
            units = (entry["unit"], window.own_x_unit() if as_own else window._shown_x_unit())
            if entry["unlike"]:
                note += f". {entry['name']}: {unlike_units_text(*entry['unlike'])}; drawn by its numbers"
            elif entry["unit"] is not None and (entry["by_numbers"] or as_own) and one_unit_missing(*units):
                note += f". {entry['name']}: {missing_unit_text(*units)}"
        return note

    def _compared_item(self, window) -> ExperimentItem | None:
        """The image that Compare of a profile window names. Renamed or moved
        since, it is still that one, and the box takes its new path."""
        path = window.comparison_path()
        known_path, known_id = getattr(window, "_compared", ("", ""))
        item = self.experiment.get(known_id) if path == known_path else None
        if item is None or item.stack is None:
            item = self._comparison_stack_from_path(path)
        else:
            path = self.experiment.item_path(item.item_id)
            window.edit_compare_path.setText(path)
        window._compared = (path, item.item_id if item is not None else "")
        return item

    def _item_for_data_browser_path(self, path: str) -> ExperimentItem | None:
        target = composed(path).strip().strip("/")
        if not target:
            return None
        for item in self.experiment.items():
            if self.experiment.item_path(item.item_id) == target:
                return item
        casefolded = target.casefold()
        for item in self.experiment.items():
            if self.experiment.item_path(item.item_id).casefold() == casefolded:
                return item
        return None

    def _comparison_stack_from_path(self, path: str) -> ExperimentItem | None:
        item = self._item_for_data_browser_path(path)
        if item is None or not item.is_image or item.stack is None:
            return None
        return item

    def _compare_asked(self, window, update) -> None:
        window._compare_said = ""  # said again when asked again
        update()

    def _compare_says(self, window, text: str) -> None:
        """Why Compare shows no curve, or not on the graph's axis; once, not
        at every move of the area or line."""
        if text and text != getattr(window, "_compare_said", ""):
            self.notify(f"Compare: {text}.")
        window._compare_said = text

    def _no_comparison(self, window, comparison: ExperimentItem | None) -> None:
        """No Compare curve; the box says of a path why it gives none."""
        window.clear_comparison_profile()
        path = window.comparison_path()
        text = ""
        if comparison is None and path:
            named = self._item_for_data_browser_path(path)
            if named is None:
                text = f"there is no dataset {path}"
            elif named.profile is not None:
                text = f"{path} is a curve; drop it onto the graph instead (Compare takes an image dataset)"
            else:
                text = f"{path} is not an image dataset"
        self._compare_says(window, text)

    @staticmethod
    def _place_units(window) -> dict | None:
        """The x and y units of the image that a profile's line or area was
        read in."""
        geometry = (window._analysis_metadata or {}).get("geometry") or {}
        return geometry.get("axis_units")

    def _strip_sides_of(self, window) -> tuple:
        """The sides of the strip that a profile along a line averages (see
        strip_sides); () where its image is not known."""
        source_id = self._profile_window_source_id(window)
        item = self.experiment.get(source_id) or self._interactive_xmcd_items.get(source_id)
        if item is None or item.stack is None or window.line_points() is None:
            return ()
        return strip_sides(item.stack, window.line_points(), window.profile_width())

    @staticmethod
    def _width_there(window, stack, line, sides) -> int:
        """The width of a profile's strip in pixels of Compare's image."""
        return strip_width_px(stack, line, sides) if sides else window.profile_width()

    def _set_comparison_curve(
        self, window, x, unit: str, set_curve, comparison: ExperimentItem, label: str = "", cut: str = ""
    ) -> None:
        """Show Compare's curve, ``set_curve`` of its x values: in ``unit``,
        they go where the graph's axis has them. ``label``: what they are;
        ``cut``: what is missing of it (_cut_by_the_image)."""
        name = comparison.name
        window._comparison_item_id = str(comparison.item_id)  # whose name in the legend it is
        own_unit = window.own_x_unit()
        placed = in_units(x, unit, own_unit)
        missing = one_unit_missing(unit, own_unit)
        window._comparison_unlike = (
            (unit, own_unit) if placed is None and not (missing or no_unit(unit))
            else unlike_energies(label, window._shown_x_label())
        )
        if placed is not None and placed is not x:
            placed = on_same_points(placed, getattr(window, "_raw_x", window._x))
        raw = getattr(window, "_raw_x", window._x)
        window._comparison_by_layer = (
            missing
            or window._comparison_unlike is not None
            # Neither has a unit, and their numbers nothing in common: layers
            # counted from 0 and energies.
            or no_unit(unit) and no_unit(own_unit) and not _ranges_meet(x, raw)
        )
        set_curve(x if placed is None else placed)
        unlike = (window._profile_graph_comparison_entry() or {}).get("unlike")
        own_scale = getattr(window, "_z_display_scale", None) is not None
        place = "; ".join(filter(None, (cut, missing_place_unit(self._place_units(window), comparison.stack))))
        if not np.any(np.isfinite(window._comparison_y)):
            text = NO_VALUES.format(name)
        elif unlike:
            text = f"{name}: {unlike_units_text(*unlike)}; drawn by its numbers"
        elif place:
            text = f"{name}: {place}"
        elif own_scale and window._comparison_by_layer and window._comparison_x.size == window._x.size:
            text = f"{name}: its x axis cannot be matched with this stack's; drawn layer by layer"
        elif missing:
            text = f"{name}: {missing_unit_text(unit, own_unit)}"
        else:
            text = ""
        self._compare_says(window, text)

    def _profile_window_item(self, window) -> ExperimentItem | None:
        """The image that a profile window's curve was read from."""
        source_id = self._profile_window_source_id(window)
        return self.experiment.get(source_id) or self._interactive_xmcd_items.get(source_id)

    def _part_shown_with(self, window):
        """The image window whose part of complex values Compare takes too,
        that of the profile's image: a magnitude was drawn over a phase. None,
        the part that Compare's own dataset shows, for a real image."""
        display = self._display_for_profile_window(window)
        return None if self._shown_part(self._profile_window_item(window), display) is None else display

    def _parameters_there(self, window, comparison: ExperimentItem) -> dict:
        """The parameters of a line or XPS profile with the number that its
        layer has in Compare's stack: another one where that was scanned the
        other way, since stacks are paired by energy (ImageStack.along)."""
        parameters = dict((window._analysis_metadata or {}).get("parameters") or {})
        own, there = self._profile_window_item(window), comparison.stack
        if own is not None and own.stack is not None and there.scanned_opposite_to(own.stack):
            parameters["frame_index"] = int(there.layers_along(own.stack)[int(parameters.get("frame_index", 0))])
        return parameters

    def _signal_label(self, window, comparison: ExperimentItem, layer: int) -> str:
        """The legend's words for Compare's line; they name its layer where
        that is not the number of the layer the profile was drawn on."""
        own = ((window._analysis_metadata or {}).get("parameters") or {}).get("frame_index", 0)
        stack = comparison.stack
        text = f"{self._part_name(comparison, self._part_shown_with(window))} signal"
        if stack.n_images == 1 or layer == int(own):
            return text
        text += f", layer {layer}"
        unit = stack.axis_units("z")
        return text if no_unit(unit) else f"{text} ({format_axis_value(stack.z_value(layer), unit)})"

    @staticmethod
    def _graphs_of_curves() -> list[ProfileGraphMixin]:
        return [window for window in QApplication.topLevelWidgets() if isinstance(window, ProfileGraphMixin)]

    def _refresh_error_bars(self) -> None:
        """Of graphs with errors from datasets, which changed, came or are
        gone."""
        for window in self._graphs_of_curves():
            window.errors_follow()

    def _refresh_profile_comparisons(self, item_ids=()) -> None:
        """Compare curves of datasets that changed or were renamed
        (``item_ids``), or are gone: they kept the old values, and w1/w2 was
        worked out with those."""
        front_xps = self.xps_profile_window
        for window, update in (
            (self.z_profile_window, self.update_z_profile_comparison),
            (self.line_profile_window, self.update_line_profile_comparison),
            *(
                (xps, partial(self.update_xps_profile_comparison, xps))
                for xps in self._iter_xps_profile_windows()
            ),
        ):
            if (
                window is None
                or not self._keep_in_layout(window)
                or not window.comparison_enabled()
            ):
                continue
            was = getattr(window, "_compared", ("", ""))[1]
            item = self._compared_item(window)
            now = item.item_id if item is not None else ""
            if now != was or now in item_ids:
                update()
                self._refresh_1d_operations_target(window)
        self.xps_profile_window = front_xps

    def update_z_profile_comparison(self) -> None:
        window = self.z_profile_window
        if window is None:
            return
        if not window.comparison_enabled():
            window.clear_comparison_profile()
            return
        comparison = self._compared_item(window)
        roi = window.profile_roi()
        if comparison is None or roi is None:
            self._no_comparison(window, comparison)
            return
        geometry = window.selection_geometry()
        if not isinstance(geometry, dict):
            geometry = {"type": "rectangle", "bounds": tuple(float(v) for v in roi)}
        # That of the curve shown, also when it could not be drawn again with
        # the panel's (its area is hidden, say).
        parameters = (window._analysis_metadata or {}).get("parameters") or {}
        mode = str(parameters.get("statistic") or "mean")
        try:
            geometry = geometry_in_units(geometry, self._place_units(window), comparison.stack)
        except ValueError as exc:
            window.clear_comparison_profile()
            self._compare_says(window, f"no curve of {comparison.name}: {exc}")
            return
        try:
            # The same pixels as the profile itself (analysis.area_mask: a
            # rectangle's every touched pixel, an ellipse's or polygon's
            # centres inside), and the same part of complex values.
            display = self._part_shown_with(window)
            stack = self._values_stack(comparison, display)
            mask = area_mask(geometry, stack.x_coords, stack.y_coords)
            if not np.any(mask):
                window.clear_comparison_profile()
                self._compare_says(window, NO_VALUES.format(comparison.name))
                return
            period = angle_period(stack) if mode == "mean" else None
            if mode == "mean":
                profile = area_profile(stack.data, mask, "mean", period=period)
                label = "Comparison mean"
            else:
                profile = area_profile(stack.data, mask, "sum")
                label = "Comparison sum"
        except (IndexError, KeyError, TypeError, ValueError):
            window.clear_comparison_profile()
            return
        except Exception:
            logger.exception("Could not update the Z-profile comparison")
            window.clear_comparison_profile()
            return
        self._set_comparison_curve(
            window,
            comparison.stack.z_coords,
            attrs_unit(comparison.stack.data_array.coords["z"].attrs),
            lambda x: window.set_comparison_profile(
                profile, x, label=f"{self._part_name(comparison, display)} {label}", angle_period=period
            ),
            comparison,
            str(comparison.stack.data_array.coords["z"].attrs.get("long_name", "")),
        )

    @staticmethod
    def _cut_by_the_image(stack, start_xy, end_xy) -> str:
        """A word where a part of Compare's line is off its image. The curve
        has no values there: it is not cut, since its distances are those of
        the profile beside it."""
        part = line_in_image(stack.x_coords, stack.y_coords, start_xy, end_xy)
        return "" if part is None or np.array_equal(part, (start_xy, end_xy)) else "part of the line is off this image"

    def update_line_profile_comparison(self) -> None:
        window = self.line_profile_window
        if window is None:
            return
        display = self._display_for_profile_window(window)
        if isinstance(display, LineSliceWindow):
            window.clear_comparison_profile()
            return
        if not window.comparison_enabled():
            window.clear_comparison_profile()
            return
        comparison = self._compared_item(window)
        line_points = window.line_points()
        if comparison is None or line_points is None:
            self._no_comparison(window, comparison)
            return
        try:
            start_xy, end_xy, *sides = points_in_units(
                (*line_points, *self._strip_sides_of(window)), self._place_units(window), comparison.stack
            )
        except ValueError as exc:
            window.clear_comparison_profile()
            self._compare_says(window, f"no curve of {comparison.name}: {exc}")
            return
        # The layer of the profile itself, whichever image is in front.
        parameters = self._parameters_there(window, comparison)
        frame_index = min(
            max(int(parameters.get("frame_index", 0)), 0), comparison.stack.n_images - 1
        )
        try:
            sample = sample_line_profile_from_points(
                self._values_stack(comparison, self._part_shown_with(window)),
                frame_index,
                start_xy,
                end_xy,
                width_px=self._width_there(window, comparison.stack, (start_xy, end_xy), sides),
            )
        except (IndexError, TypeError, ValueError):
            window.clear_comparison_profile()
            return
        except Exception:
            logger.exception("Could not update the line-profile comparison")
            window.clear_comparison_profile()
            return
        self._set_comparison_curve(
            window,
            sample.distance,
            comparison.stack.distance_units(start_xy, end_xy).strip(),
            lambda x: window.set_comparison_profile(
                x, sample.profile, label=self._signal_label(window, comparison, frame_index),
                angle_period=sample.angle_period,
            ),
            comparison,
            cut=self._cut_by_the_image(comparison.stack, start_xy, end_xy),
        )

    def update_xps_profile_comparison(
        self,
        window: XPSProfileWindow | None = None,
    ) -> None:
        window = window or self.xps_profile_window
        if window is None:
            return
        self.xps_profile_window = window
        if not window.comparison_enabled():
            window.clear_comparison_profile()
            return
        comparison = self._compared_item(window)
        scale = window.xps_scale()
        line_points = window.line_points()
        if comparison is None or line_points is None or scale is None or window.energies_not_known():
            self._no_comparison(window, comparison)
            return
        try:
            start_xy, end_xy, low_ke_xy, high_ke_xy, *sides = points_in_units(
                (*line_points, scale.low_ke_xy, scale.high_ke_xy, *self._strip_sides_of(window)),
                self._place_units(window),
                comparison.stack,
            )
        except ValueError as exc:
            window.clear_comparison_profile()
            self._compare_says(window, f"no curve of {comparison.name}: {exc}")
            return
        # The layer of the profile itself, whichever image is in front.
        parameters = self._parameters_there(window, comparison)
        frame_index = min(
            max(int(parameters.get("frame_index", 0)), 0), comparison.stack.n_images - 1
        )
        try:
            scale, energies = self._xps_scale_there(
                window, scale, comparison, frame_index, (low_ke_xy, high_ke_xy)
            )
        except ValueError as exc:
            window.clear_comparison_profile()
            self._compare_says(window, f"no curve of {comparison.name}: {exc}")
            return
        try:
            sample = sample_xps_profile_from_points(
                self._values_stack(comparison, self._part_shown_with(window)),
                frame_index,
                start_xy,
                end_xy,
                width_px=self._width_there(window, comparison.stack, (start_xy, end_xy), sides),
                scale=scale,
            )
            # The graph keeps its axis: another photon energy cannot turn it to KE.
            energy, _mode, too_low = xps_display_axis(
                sample.kinetic_energy, scale, min_binding_energy=XPS_MIN_BINDING_ENERGY_EV
            )
        except (IndexError, TypeError, ValueError):
            window.clear_comparison_profile()
            return
        except Exception:
            logger.exception("Could not update the XPS-profile comparison")
            window.clear_comparison_profile()
            return
        if too_low:
            window.clear_comparison_profile()
            self._compare_says(
                window,
                f"no curve of {comparison.name}: at its photon energy, {scale.photon_energy:g} eV, "
                f"binding energies would go below {XPS_MIN_BINDING_ENERGY_EV:g} eV",
            )
            return
        window._comparison_item_id = str(comparison.item_id)
        window.set_comparison_profile(
            on_same_points(energy, window._x),
            sample.profile,
            label=self._signal_label(window, comparison, frame_index),
        )
        place = missing_place_unit(self._place_units(window), comparison.stack)
        cut = self._cut_by_the_image(comparison.stack, start_xy, end_xy)
        said = "; ".join(note for note in (cut, place, energies) if note)
        if not np.any(np.isfinite(window._comparison_y)):
            self._compare_says(window, NO_VALUES.format(comparison.name))
        else:
            self._compare_says(window, f"{comparison.name}: {said}" if said else "")
