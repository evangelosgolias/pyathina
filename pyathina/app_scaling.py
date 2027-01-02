"""Set Dataset Scaling, and what lies on an image when its axes change on the
same pixels: the drawing, the marks and saved profiles, the areas and lines in
its windows follow; when the pixels themselves move, what lost its place goes.
MainWindow takes these methods from :class:`ScalingMixin`.
"""

from __future__ import annotations

import numpy as np
import xarray as xr

from pyathina.analysis import (
    ANALYSIS_METADATA_KEY, get_analysis_metadata, history_in, mark_lost_its_shape, measured_after, pixels_moved, undone_steps,
)
from pyathina.drawing import bends, coordinate_map, rescaled_drawing, rescaled_geometry
from pyathina.experiment import DRAWING_KEY_KINDS, ExperimentItem, joined_scales, keep_drawing_keys
from pyathina.image_frame import reversed_axes
from pyathina.image_operations import append_operation_name
from pyathina.layer_places import RESCALED_KEY, axis_values
from pyathina.lineprofile import scale_still_holds
from pyathina.measurement_marks import now_utc, xy_units
from pyathina.models import ImageStack, layer_places
from pyathina.operation_dialogs import DatasetScalingDialog
from pyathina.ui_features import run_dialog


class ScalingMixin:
    """Set Dataset Scaling, and what follows an image to new axes."""

    def set_item_scaling(self, item_id: str) -> None:
        item = self.experiment.get(item_id)
        if item is None or item.kind == "backup":
            return
        if self._refuse_while_aligning(item, "changing its scaling"):
            return
        # 4D data: all four axes (the chunk axis t too).
        dataset = item.full_stack if item.full_stack is not None else item.profile
        if dataset is None:
            return
        dialog = DatasetScalingDialog(dataset, self)
        if not run_dialog(dialog):
            return
        ranges, labels, units = dialog.scaling()
        if item.full_stack is not None:
            scaled_stack = item.full_stack.with_linear_axis_ranges(
                x_range=ranges["x"],
                y_range=ranges["y"],
                z_range=ranges["z"],
                axis_labels=labels,
                axis_units=units,
                t_range=ranges.get("t"),
            )
            self._record_image_operation(
                scaled_stack,
                item,
                "set_dataset_scaling",
                function_name="with_linear_axis_ranges",
                axis_ranges={axis: values for axis, values in ranges.items() if values is not None},
                axis_labels=labels,
                axis_units=units,
                # Those with another unit or name than before, for From History.
                renamed_axes=[
                    axis for axis in item.full_stack.axes
                    if any(
                        str(scaled_stack.data_array.coords[axis].attrs.get(key, "")) != str(item.full_stack.data_array.coords[axis].attrs.get(key, ""))
                        for key in ("units", "long_name")
                    )
                ],
                # Shown mirrored along these since.
                reversed_axes=reversed_axes(item.full_stack, scaled_stack),
                created_utc=now_utc(),  # (analysis.measured_after)
            )
            # The drawing and the marks stay on their pixels.
            old_axes, new_axes = map(self._stack_axes_values, (item.full_stack, scaled_stack))
            self._drawing_to_new_axes(item.item_id, scaled_stack, old_axes, new_axes)
            item = self.experiment.update_stack(
                item.item_id,
                scaled_stack,
                update_name=False,
                whole=True,
            )
            self._windows_to_new_axes(item, old_axes[:2], new_axes[:2])
            self._forget_drawing_undo(item.item_id)
            # The open profiles follow when the Data Browser is refreshed.
        else:
            assert item.profile is not None
            profile = item.profile.copy(deep=True)
            axis = profile.dims[0]
            size = int(profile.sizes[axis])
            if ranges[axis] is None:  # not edited: its points stay
                values = np.asarray(profile[axis].values)
            else:
                # One point: its start.
                values = np.linspace(*ranges[axis], size, dtype=np.float64)
            coord_attrs = (
                dict(profile.coords[axis].attrs)
                if axis in profile.coords
                else {}
            )
            label = labels[axis].strip()
            if label:
                coord_attrs["long_name"] = label
            else:
                coord_attrs.pop("long_name", None)
            coord_attrs["units"] = units[axis].strip()
            profile = profile.assign_coords(
                {
                    axis: xr.DataArray(
                        values,
                        dims=(axis,),
                        attrs=coord_attrs,
                    )
                }
            )
            attrs = append_operation_name(
                dict(profile.attrs),
                "set_dataset_scaling",
            )
            metadata = get_analysis_metadata(profile)
            x_label = self._profile_axis_label(profile)
            if metadata is not None:
                metadata.setdefault("result", {})["x_label"] = x_label
                attrs[ANALYSIS_METADATA_KEY] = metadata
            profile.attrs = attrs
            item.profile = profile
            for viewer in self._saved_profile_viewers_for_item(item.item_id):
                viewer.set_profile(
                    profile.coords[axis].values,
                    profile.values,
                    x_label=x_label,
                    x_unit=self._profile_x_unit(profile),
                )
            self._refresh_added_curves(item)
            self._refresh_data_editor(item)
            self._refresh_profile_overviews({item.item_id})
        self._refresh_browser(select_id=item.item_id)
        notes = "" if item.full_stack is None else self._marks_off_note(item.item_id)
        notes += "".join(map(self._unlike_curves_note, self._graphs_with_curves_of(item.item_id)))
        self.statusBar().showMessage(f"Updated scaling for {item.name}{notes}")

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
        self._refresh_views_of_item(item)  # every window of the image
        self._profiles_to_new_axes(item.item_id, old_xy, new_xy)
        for window, area, old_units in zip(windows, zoomed, units):
            window.rescale_measurement(old_xy, new_xy, old_units)  # Measure too
            window.rescale_own_drawing(old_xy, new_xy, old_units)  # a second window's
            window.rescale_selections(old_xy, new_xy, area)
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
                window.reset_measurement_scale()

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
