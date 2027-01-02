"""The Slice Viewer's side of the Data Browser: Graph > Slice Viewer opens
:class:`pyathina.slice_viewer.SliceViewerWindow` on the stack selected in the
Data Browser, or on the image in front, and its slices are saved as datasets
of their own."""

from __future__ import annotations

import logging

import numpy as np
import pyqtgraph as pg
import xarray as xr
from PyQt6.QtWidgets import QMessageBox

from pyathina.analysis import ANALYSIS_METADATA_KEY, analysis_metadata
from pyathina.colormaps import gradient_colormap, twilight_shifted
from pyathina.direction_maps import is_direction_map, without_place
from pyathina.models import ImageStack
from pyathina.slice_profiles import profile_data_array
from pyathina.image_operations import circular_mean_record, shared_value_attrs
from pyathina.slice_viewer import SliceViewerWindow, slice_record, slice_stack
from pyathina.stack_display import StackDisplayWindow
from pyathina.window_placement import place_beside

logger = logging.getLogger("pyathina")


class SliceViewerMixin:
    """MainWindow's Slice Viewer windows, one for each dataset."""

    def _init_slice_viewers(self) -> None:
        self.slice_viewer_windows: dict[str, SliceViewerWindow] = {}

    def _slice_viewer_items(self) -> list:
        """The stacks the Slice Viewer opens: those selected in the Data
        Browser (the user's preferred way, 2026-12-16), or, when its image
        window is in front or nothing is selected, the active image."""

        stacks = self.workspace.stacks_among
        active = [self.active_window_id] if self.active_window_id else []
        if isinstance(self._front_window(), StackDisplayWindow) and stacks(active):
            return stacks(active)
        return stacks(self.workspace.selected_item_ids() or active)

    def can_view_slices(self) -> bool:
        """Whether a stack (more than one layer) is selected, or in front."""
        return bool(self._slice_viewer_items())

    def open_slice_viewer(self, item_ids=None) -> None:
        """The stacks selected in the Data Browser (Graph > Slice Viewer, or
        ``item_ids`` of its right-click menu), each along its rows, columns
        and layers. No image window need be open."""
        if isinstance(item_ids, (list, tuple)):
            items = [item for item in map(self.experiment.get, item_ids) if item is not None and item.stack is not None]
        else:  # a menu or command
            items = self._slice_viewer_items()
        if not items:
            QMessageBox.information(
                self,
                "Slice viewer",
                "Select a stack of two layers or more in the Data Browser.",
            )
            return
        for item in items:
            self._show_slice_viewer(item)

    def _show_slice_viewer(self, item) -> None:
        window = self.slice_viewer_windows.get(item.item_id)
        if window is None:
            _item, display = self._target_for_id(item.item_id)
            layer, colormap, contrast = self._slice_viewer_look(item, display)
            window = SliceViewerWindow(
                item.item_id,
                item.stack,
                name=item.name,
                layer=layer,
                colormap=colormap,
                mean_sigma=contrast != "auto",
                source=lambda item_id=item.item_id: self._slice_viewer_source(item_id),
                parent=self,
            )
            window.source_files = self._source_data_paths
            window.save_requested.connect(self._save_slices)
            window.profile_save_requested.connect(self._save_slice_profile)
            window.scaling_requested.connect(
                lambda item_id, target=window: self.open_change_scaling([item_id], graph=target)
            )
            window.closed.connect(self._forget_slice_viewer)
            self.slice_viewer_windows[item.item_id] = window
            place_beside(window, display if display is not None else self)
        window.refresh_source()
        window.show()
        window.raise_()
        window.activateWindow()

    def _slice_viewer_look(self, item, display) -> tuple:
        """(layer, colour map, contrast) a viewer starts with: those of the
        dataset's image window, or without one the middle layer and what new
        image windows start with."""
        try:
            if display is not None:
                return (
                    int(display.current_index),
                    gradient_colormap(display.viewer.hist.gradient),
                    getattr(display, "_contrast_mode", ""),
                )
        except RuntimeError:  # closed meanwhile
            pass
        defaults = self._image_display_defaults()
        name, colormap = str(defaults.get("colormap") or ""), None
        if is_direction_map(item.stack) and name != "twilight_shifted":
            name = "cyclic"  # as its image window
        if name == "twilight_shifted":
            colormap = twilight_shifted()
        elif name:
            try:
                gradient = pg.GradientEditorItem()
                gradient.loadPreset(name)
                colormap = gradient_colormap(gradient)
            except KeyError:  # the views keep their own grey
                logger.warning("Unknown default colormap: %s", name)
        return item.stack.n_images // 2, colormap, str(defaults.get("contrast_mode", ""))

    def _slice_viewer_source(self, item_id: str):
        item = self.experiment.get(str(item_id))
        return None if item is None else (item.name, item.stack)

    def _forget_slice_viewer(self, window) -> None:
        for key, value in list(self.slice_viewer_windows.items()):
            if value is window:
                del self.slice_viewer_windows[key]

    def _refresh_slice_viewers(self, item_ids=None) -> None:
        """Datasets replaced or renamed: their viewers show them as they are."""
        for item_id, window in list(self.slice_viewer_windows.items()):
            if item_ids is None or item_id in item_ids:
                window.refresh_source()

    def _save_slices(self, item_id: str, cuts: list, width: int) -> None:
        item = self.experiment.get(str(item_id))
        if item is None or item.stack is None:
            self._say_dataset_gone("Slice viewer")
            return
        saved = []
        for axis, index in cuts:
            result = slice_stack(item.stack, axis, index, width)
            record = slice_record(item.stack, axis, index, width)
            self._record_image_operation(
                result,
                item,
                "slice",
                function_name="slice_stack",
                **record,
                **(circular_mean_record(item.stack) if record["slices_averaged"] > 1 else {}),
                source_shape=list(item.stack.data.shape),
                result_shape=list(result.data.shape),
            )
            saved.append(
                self._save_derived_image(result, name=f"{item.name}_{axis}{int(index)}", kind="slice")
            )
        self._mark_experiment_dirty("save_slice")
        message = "Saved " + ", ".join(entry.name for entry in saved) + "."
        self.statusBar().showMessage(message)
        window = self.slice_viewer_windows.get(str(item_id))
        if window is not None:  # the Data Browser is usually behind it
            window.readout.setText(message)

    def _save_slice_profile(self, item_id: str, key: str) -> None:
        """A profile of the Slice viewer as a dataset of its own: a curve as
        the line and Z profiles are kept, the plane as a plane profile; with
        a record of where in the stack it was taken."""
        item = self.experiment.get(str(item_id))
        window = self.slice_viewer_windows.get(str(item_id))
        if item is None or item.stack is None or window is None:
            self._say_dataset_gone("Slice viewer")
            return
        data = window.profile_data(key)
        metadata = analysis_metadata(
            data["analysis_type"],
            item,
            data["geometry"],
            data_browser_path=f"{self.experiment.item_path(item.item_id) or item.name} / slice viewer",
            parameters={"source_tool": "slice_viewer", **data["parameters"], **self._chunk_details(item)},
            result={
                "x_label": window._label(data["attrs"]),
                "y_label": "value",
                ("distance_axis_attrs" if data["kind"] != "z profile" else "z_axis_attrs"): dict(data["attrs"]),
            },
        )
        if "cut_attrs" in data:  # the plane's vertical axis
            metadata["result"]["z_axis_attrs"] = dict(data["cut_attrs"])
        name = f"{item.name}_{data['suffix']}"
        value_attrs = without_place(shared_value_attrs([item.stack])[0])
        if data["kind"] == "plane profile":
            stack = _plane_stack(data, name, item.stack, metadata, value_attrs)
            saved = self._save_analysis_stack(stack, kind="plane profile")
        else:
            profile = profile_data_array(
                data["dimension"], data["positions"], data["values"], data["attrs"], metadata, value_attrs
            )
            saved = self._save_line_analysis(profile, name=name, kind=data["kind"])
        self.statusBar().showMessage(f"Saved {saved.name}.")
        window.readout.setText(f"Saved {saved.name}.")


def _plane_stack(data: dict, name: str, source: ImageStack, metadata: dict, value_attrs: dict) -> ImageStack:
    """The plane under a line: one image, the line's positions along x and
    the view's cut axis along y. Complex values stay complex."""
    plane = np.asarray(data["values"])
    plane = plane.astype(np.complex128 if np.iscomplexobj(plane) else np.float64)
    data_array = xr.DataArray(
        plane[np.newaxis],
        dims=("z", "y", "x"),
        coords={
            "z": xr.DataArray([0.0], dims=("z",), attrs={"long_name": "plane", "units": "index"}),
            "y": xr.DataArray(np.asarray(data["cut_coords"], dtype=np.float64), dims=("y",), attrs=dict(data["cut_attrs"])),
            "x": xr.DataArray(np.asarray(data["positions"], dtype=np.float64), dims=("x",), attrs=dict(data["attrs"])),
        },
        attrs={**value_attrs, "analysis_type": "plane_profile", ANALYSIS_METADATA_KEY: metadata},
        name="signal",
    )
    return ImageStack.from_xarray(data_array, name=name, source_path=source.source_path)
