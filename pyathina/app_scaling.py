"""Change Scaling, and what lies on an image when its axes change on the
same pixels: the drawing, the marks and saved profiles, the areas and lines in
its windows follow; when the pixels themselves move, what lost its place goes.
MainWindow takes these methods from :class:`ScalingMixin`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

import numpy as np
import xarray as xr

from pyathina.analysis import (
    ANALYSIS_METADATA_KEY, get_analysis_metadata, history_in, mark_lost_its_shape, measured_after, pixels_moved, undone_steps,
)
from pyathina.dataset_scaling import Scaling, names_of
from pyathina.drawing import bends, coordinate_map, rescaled_drawing, rescaled_geometry
from pyathina.experiment import DRAWING_KEY_KINDS, ExperimentItem, joined_scales, keep_drawing_keys
from pyathina.image_frame import reversed_axes
from pyathina.image_operations import append_operation_name
from pyathina.info_cursor import label_parts
from pyathina.layer_places import RESCALED_KEY, axis_values
from pyathina.lineprofile import scale_still_holds
from pyathina.measurement_marks import now_utc, xy_units
from pyathina.models import ImageStack, layer_places
from pyathina.profile_graph import ProfileGraphMixin
from pyathina.profileoverview import SavedProfilesOverviewWindow
from pyathina.profileviewer import SavedProfileWindow
from pyathina.slice_viewer import SliceViewerWindow
from pyathina.stack_display import StackDisplayWindow
from pyathina.ui_features import run_dialog
from pyathina.waves_dialogs import ChangeScalingDialog


def _why_no_backup(backups: list[ExperimentItem]) -> str:
    many = len(backups) > 1
    return f"{names_of(backups)} {'are backups' if many else 'is a backup'}, which {'are' if many else 'is'} only restored or removed."


class ScalingMixin:
    """Change Scaling, and what follows an image to new axes."""

    def open_change_scaling(self, item_ids=(), *, graph=None) -> bool:
        """Change Scaling… with these datasets chosen, or with those of the
        graph ``graph`` (its right-click menu); from the menus with none.
        True when they got another scaling."""
        items = [item for item in map(self.experiment.get, item_ids) if item is not None]
        backups = [item for item in items if item.kind == "backup"]
        dialog = ChangeScalingDialog(
            replace(self._waves_context(), selected_ids=lambda: [item.item_id for item in items if item.kind != "backup"]),
            self._datasets_of_graph(self._graph_to_scale()) if graph is None else list(item_ids),
            self.scale_datasets,
            only_graph=graph is not None,
            note=f"Left out: {_why_no_backup(backups)}" if backups else "",
            parent=self if graph is None else graph,
        )
        return run_dialog(dialog)

    def _graph_to_scale(self):
        """The graph that "Only those of the graph in front" means: the front
        window, or with the Data Browser or a panel before it the last one."""
        front = self._front_window()
        return front if self._datasets_of_graph(front) else self._window_to_title()

    def _datasets_of_graph(self, window, look=None) -> list[str]:
        """The datasets that a graph shows. A live profile is none: only the
        saved profiles added to it are. ``look``: of a window with several
        graphs the one that is meant."""
        ids: list[str] = []
        if isinstance(window, (StackDisplayWindow, SliceViewerWindow)):
            ids = [window.item_id]
        elif isinstance(window, SavedProfilesOverviewWindow):
            ids = [item.item_id for item in window.curves_of(look)]
        elif isinstance(window, ProfileGraphMixin):
            ids = [*([window.item_id] if isinstance(window, SavedProfileWindow) else []),
                   *(entry["item_id"] for entry in window._dropped_profiles)]
        items = [self.experiment.get(str(item_id)) for item_id in dict.fromkeys(ids)]
        return [item.item_id for item in items if item is not None and item.kind != "backup"]

    def _offer_scaling(self, look) -> None:
        """Change Scaling… in the right-click menu of a graph, for what it shows."""
        look.add_to_menu(
            "Change Scaling…",
            lambda: self.open_change_scaling(self._datasets_of_graph(look.window, look), graph=look.window),
            lambda action: action.setEnabled(bool(self._datasets_of_graph(look.window, look))),
        )

    def scale_datasets(self, scalings: Mapping[str, Scaling]) -> str:
        """Give each dataset (by its id) its new axes: "", or why none of them
        was changed. The windows look when all have them: they compare the
        datasets with each other (linked views, the curves of a graph)."""
        items = [(self.experiment.get(item_id), scaling) for item_id, scaling in scalings.items()]
        refused = []
        if any(item is None for item, _scaling in items):
            refused.append("A dataset is not in the experiment any more.")
        items = [(item, scaling) for item, scaling in items if item is not None]
        if backups := [item for item, _scaling in items if item.kind == "backup"]:
            refused.append(_why_no_backup(backups))
        refused += [
            f"Wait for the drift correction of {item.name} to finish before you change its scaling."
            for item, _scaling in items if self._is_aligning(item)
        ]
        if refused:
            return " ".join([*refused, "Nothing was changed."])
        before = [self._scale_dataset(item, scaling) for item, scaling in items]
        with self.one_browser_refresh():
            for (item, _scaling), old_axes in zip(items, before):
                if item.full_stack is None:
                    self._show_scaled_profile(item)
                else:
                    self._windows_to_new_axes(item, old_axes[:2], self._stack_axes_values(item.full_stack)[:2])
                    self._forget_drawing_undo(item.item_id)
                # The open profiles follow when the Data Browser is refreshed.
                self._refresh_browser(select_id=item.item_id if len(items) == 1 else None)
        notes = [(item, "" if item.full_stack is None else self._marks_off_note(item.item_id)) for item, _scaling in items]
        graphs = dict.fromkeys(graph for item, _scaling in items for graph in self._graphs_with_curves_of(item.item_id))
        if len(items) == 1:
            text = items[0][0].name + notes[0][1]
        else:
            text = f"{len(items)} datasets" + "".join(f". {item.name}{note}" for item, note in notes if note)
        self.statusBar().showMessage(f"Updated scaling for {text}{''.join(map(self._unlike_curves_note, graphs))}")
        return ""

    def _scale_dataset(self, item: ExperimentItem, scaling: Scaling) -> tuple | None:
        """Store the dataset with its new axes, and take what is kept with it
        along. An image: the x, y and z values it had."""
        if item.full_stack is None:
            item.profile = self._scaled_profile(item.profile, scaling)
            return None
        before = item.full_stack
        stack = before.with_linear_axis_ranges(
            **{f"{axis}_range": span for axis, span in scaling.ranges.items()},
            axis_labels=dict(scaling.labels),
            axis_units=dict(scaling.units),
        )
        if scaling.ranges or scaling.labels or scaling.units:
            self._record_image_operation(
                stack,
                item,
                "set_dataset_scaling",
                function_name="with_linear_axis_ranges",
                axis_ranges={axis: values for axis, values in scaling.ranges.items() if values is not None},
                axis_labels=dict(scaling.labels),
                axis_units=dict(scaling.units),
                # Those with another unit or name than before, for From History.
                renamed_axes=[
                    axis for axis in before.axes
                    if any(
                        str(stack.data_array.coords[axis].attrs.get(key, "")) != str(before.data_array.coords[axis].attrs.get(key, ""))
                        for key in ("units", "long_name")
                    )
                ],
                # Shown mirrored along these since.
                reversed_axes=reversed_axes(before, stack),
                created_utc=now_utc(),  # (analysis.measured_after)
            )
        if scaling.value_units is not None:
            stack.data_array.attrs["units"] = scaling.value_units
            self._record_image_operation(
                stack, item, "set_value_units", units=scaling.value_units, created_utc=now_utc(),
            )
        # The drawing and the marks stay on their pixels.
        old_axes, new_axes = map(self._stack_axes_values, (before, stack))
        self._drawing_to_new_axes(item.item_id, stack, old_axes, new_axes)
        self.experiment.update_stack(item.item_id, stack, update_name=False, whole=True)
        return old_axes

    def _scaled_profile(self, profile: xr.DataArray, scaling: Scaling) -> xr.DataArray:
        profile = profile.copy(deep=True)
        axis = profile.dims[0]
        attrs, metadata = profile.attrs, get_analysis_metadata(profile)
        result = {} if metadata is None else metadata.setdefault("result", {})
        if axis in {**scaling.ranges, **scaling.labels, **scaling.units}:
            size = int(profile.sizes[axis])
            span = scaling.ranges.get(axis)
            if span is not None:
                # One point: its start.
                values = np.linspace(*span, size, dtype=np.float64)
            else:  # no number typed: its points stay
                values = np.asarray(profile[axis].values)
            coord_attrs = dict(profile.coords[axis].attrs) if axis in profile.coords else {}
            if axis in scaling.labels:
                coord_attrs["long_name"] = scaling.labels[axis].strip()
                if not coord_attrs["long_name"]:
                    del coord_attrs["long_name"]
            if axis in scaling.units:
                coord_attrs["units"] = scaling.units[axis].strip()
            profile = profile.assign_coords({axis: xr.DataArray(values, dims=(axis,), attrs=coord_attrs)})
            attrs = append_operation_name(attrs, "set_dataset_scaling")
            result["x_label"] = self._profile_axis_label(profile)
        if scaling.value_units is not None:
            attrs = {**append_operation_name(attrs, "set_value_units"), "units": scaling.value_units}
            if result.get("y_label"):
                name, units = label_parts(str(result["y_label"]))[0], scaling.value_units
                result["y_label"] = f"{name} ({units})" if units else name
        if metadata is not None:
            attrs[ANALYSIS_METADATA_KEY] = metadata
        profile.attrs = attrs
        return profile

    def _show_scaled_profile(self, item: ExperimentItem) -> None:
        profile, metadata = item.profile, get_analysis_metadata(item) or {}
        for viewer in self._saved_profile_viewers_for_item(item.item_id):
            viewer.set_profile(
                profile.coords[profile.dims[0]].values,
                profile.values,
                x_label=str(metadata.get("result", {}).get("x_label", self._profile_axis_label(profile))),
                x_unit=self._profile_x_unit(profile),
                y_label=self._profile_value_label(profile, metadata),
            )
        self._refresh_added_curves(item)
        self._refresh_data_editor(item)
        self._refresh_profile_overviews({item.item_id})

    def _drawing_to_new_axes(self, item_id: str, stack: ImageStack, old_axes, new_axes) -> None:
        """The x, y and z values of an image change from ``old_axes`` to
        ``new_axes`` (same pixels): the drawing and the marks in ``stack``'s
        metadata, and its saved profiles' geometry, stay on their pixels."""
        moved = rescaled_drawing(
            stack.data_array.attrs,
            old_axes,
            new_axes,
            xy_units(stack),
            xy_units(self.experiment.get(item_id).full_stack),  # (not replaced yet)
        )
        if moved is not None:
            stack.data_array.attrs = moved
        self._rescale_saved_geometry(item_id, old_axes, new_axes, stack)

    def _windows_to_new_axes(self, item: ExperimentItem, old_xy, new_xy) -> None:
        """After _drawing_to_new_axes, with the new stack stored: every
        window of the image shows it, with what it holds on the same pixels."""
        windows = self._stack_displays_for_item(item.item_id)
        units = [xy_units(window.stack) for window in windows]
        zoomed = [None if window.viewer.shows_whole() else window.viewer.zoomed_area() for window in windows]
        # Before the windows ask for the anchor: an axis only turned round
        # looks like rows turned round to them, and they gave it up.
        self._rescale_manual_drift(item.item_id, old_xy, new_xy)
        xps = self._xps_profile_window_for_source(item.item_id)
        mode = xps.cmb_energy_mode.currentData() if xps is not None else None
        # Before the energy per pixel along them is looked up on the new axes.
        self._rescale_xps_scale(item.item_id, old_xy, new_xy)
        # Not off the image, only behind it, until the last window has its
        # line: when one moves, profiles are measured along that of another.
        self._lines_to_follow = True
        try:
            self._refresh_views_of_item(item)  # every window of the image
            self._profiles_to_new_axes(item.item_id, old_xy, new_xy)
            for window, area, old_units in zip(windows, zoomed, units):
                window.rescale_measurement(old_xy, new_xy, old_units)  # Measure too
                window.rescale_own_drawing(old_xy, new_xy, old_units)  # a second window's
                window.rescale_selections(old_xy, new_xy, area)
        finally:
            self._lines_to_follow = False
        if xps is not None and xps.cmb_energy_mode.currentData() != mode:
            # Drawn with its line not yet on the new axes, it had binding
            # energies far below 0 and went over to kinetic energy.
            self._set_xps_energy_mode(xps, mode)
            self._on_xps_energy_settings_changed(xps)

    def _profiles_to_new_axes(self, item_id: str, old_xy, new_xy) -> None:
        """The area or line that an open profile of the image was measured on
        stays on its pixels too: the image may not show it any more."""
        def of_image(*windows) -> list:
            return [
                window for window in windows
                if window is not None and self._profile_window_source_id(window) == item_id
            ]

        for window in of_image(self.z_profile_window, self.t_profile_window):
            area = window.selection_geometry()
            window._selection_geometry = rescaled_geometry(area, old_xy, new_xy) or area
        for window in of_image(
            self.line_profile_window, self.line_slice_window, *self._iter_xps_profile_windows()
        ):
            moved = rescaled_geometry({"points": window._line_points}, old_xy, new_xy)
            if moved is not None and window._line_points is not None:
                window._line_points = tuple(tuple(point) for point in moved["points"])
        if not all(scale_still_holds(new, old) for new, old in zip(new_xy, old_xy)):
            # Measure's Scale was set on the distances of before.
            for window in of_image(self.line_profile_window):
                if window._scale_kind is not None:
                    window.reset_scale()
            for window in of_image(self.line_slice_window):
                window.remove_measurement_scale()

    def _forget_drawing_undo(self, item_id: str) -> None:
        """The pixels or layers of an image moved: no drawing undo step of
        its windows crosses that (it would bring an object back at the old
        place), as when the drawing shown changes."""
        for window in self._stack_displays_for_item(item_id):
            window.viewer.drawing_layer.forget_undo()

    def _forget_axis_looks(self, item_id: str) -> None:
        """What was typed for the axes of an image goes with what they showed:
        on a square image that is turned nothing else would tell."""
        for window in self._stack_displays_for_item(item_id):
            for axis in window.viewer.look.axes.values():
                window.viewer.look.forget(axis)

    def _drawing_lost_its_place(self, item_id: str, attrs: dict | None, *, other_axes: bool = True) -> None:
        """The pixels of an image move (turned, axes swapped, rows taken
        out): text, shapes and marks would stay at their old places while
        their features move. Of the drawing in ``attrs`` (the new image's)
        and of the windows that draw apart, only the scale bars and color
        wheels stay; a backup keeps the rest. The marks of its saved
        profiles have no place on it either. ``other_axes``: False where the
        axes show what they did (values shifted along them, or a scale, of
        which they tell themselves): what is typed for them stays."""
        if attrs is not None:
            keep_drawing_keys(attrs)
            pixels_moved(
                self.experiment, item_id, self.experiment.get(item_id).full_stack.data_array.attrs, attrs
            )
        self._forget_drawing_undo(item_id)
        if other_axes:
            self._forget_axis_looks(item_id)
        for window in self._stack_displays_for_item(item_id):
            if window.own_drawing is not None:
                window.use_own_drawing(
                    [
                        record
                        for record in window.own_drawing
                        if record.get("kind") in DRAWING_KEY_KINDS
                    ]
                )

    def _rescale_saved_geometry(
        self, source_id: str, old_axes, new_axes, stack: ImageStack, *, stays=None, back: bool = False
    ) -> None:
        """Set scaling of an image, now ``stack``: its saved profiles keep
        where they were measured on its pixels (their marks stay with the
        image, or go off it when they would be bent). The axes: x and y, and z
        where it can have changed. ``stays`` tells of a saved profile whether
        it keeps its numbers; ``back``: a scale is undone (then
        :meth:`_bent_marks_off` looks at the marks)."""
        if None in map(coordinate_map, old_axes[:2], new_axes[:2]):
            return  # no profile can follow
        axis_units = {axis: stack.axis_units(axis) for axis in "xy"}
        self.experiment.scales_followed.setdefault(str(source_id), []).append((old_axes, new_axes))
        for other in self.experiment.items():
            metadata = self._stored_analysis_metadata(other)
            source = metadata.get("source") if metadata is not None else None
            if not (
                isinstance(source, dict)
                and str(source.get("item_id", "")) == str(source_id)
            ) or (stays is not None and stays(other)):
                continue
            geometry = rescaled_geometry(
                metadata.get("geometry"), old_axes, new_axes, axis_units
            )
            if geometry is not None:
                self._store_analysis_metadata(other, {**metadata, "geometry": geometry})
                if not back and bends(metadata["geometry"], old_axes, new_axes):
                    mark_lost_its_shape(other, stack.data_array.attrs, back=False)

    def _saved_geometry_back(self, item: ExperimentItem, scales: list[tuple]) -> None:
        """An image is as it was before these ``scales`` (of
        Experiment.scales_followed): the areas and lines of its saved
        profiles go back through them, whatever else was done in between.
        Its x and y values of now and then do not tell: cropped or turned
        too, they are other pixels'."""
        for old_axes, new_axes in reversed(joined_scales(scales)):
            self._rescale_saved_geometry(item.item_id, new_axes, old_axes, item.full_stack, back=True)

    def _bent_marks_off(self, item: ExperimentItem, before: list) -> None:
        """Steps of an image were undone (its history ``before``), and the
        places of its saved profiles went back with its axes. What was measured
        on other x and y values than these may be bent on them: its mark goes
        off, as in :meth:`_rescale_saved_geometry`."""
        attrs = item.full_stack.data_array.attrs
        here = dict(zip("xy", self._stack_xy_values(item.full_stack)))
        undone = [
            (number, before[number - 1][RESCALED_KEY]) for number in undone_steps(before, history_in(attrs))
            if isinstance(before[number - 1].get(RESCALED_KEY), dict)
        ]
        for other in self._saved_analyses_for_source(item.item_id):
            metadata = self._stored_analysis_metadata(other)
            then = dict(here)
            for number, changed in undone:
                if measured_after(metadata, before, number):
                    then.update({axis: axis_values(changed[axis][1]["axis"]) for axis in "xy" if axis in changed})
            if bends(metadata.get("geometry"), tuple(here.values()), tuple(then.values())):
                mark_lost_its_shape(other, attrs, back=True)

    @staticmethod
    def _axes_back(axes, scales: list[tuple]) -> tuple[np.ndarray, np.ndarray]:
        """The x and y values that the pixels of an image with the values
        ``axes`` had before these ``scales``: what is placed in its windows
        goes from the one to the other, whatever else was done in between
        (as :meth:`_saved_geometry_back` does for its saved profiles)."""
        for old_axes, new_axes in reversed(joined_scales(scales)):
            axes = [
                np.array([*map(coordinate_map(new, old), values)])
                for new, old, values in zip(new_axes, old_axes, axes)
            ]
        return tuple(axes)

    @staticmethod
    def _profile_axis_label(profile: xr.DataArray) -> str:
        """A profile's x label: the axis' name with its units (once)."""
        axis = profile.dims[0]
        attrs = profile.coords[axis].attrs if axis in profile.coords else {}
        name = str(attrs.get("long_name") or attrs.get("standard_name") or axis)
        units = str(attrs.get("units") or "").strip()
        return f"{name} ({units})" if units and f"({units})" not in name else name

    @staticmethod
    def _stack_axes_values(stack: ImageStack) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The places of an image's pixels along x, y and z, as its windows
        and its Slice viewer draw them."""
        coords = stack.data_array.coords
        return np.asarray(coords["x"].values), np.asarray(coords["y"].values), layer_places(stack.z_coords)

    @staticmethod
    def _stack_xy_values(stack: ImageStack) -> tuple[np.ndarray, np.ndarray]:
        coords = stack.data_array.coords
        return np.asarray(coords["x"].values), np.asarray(coords["y"].values)
