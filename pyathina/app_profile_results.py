"""What the 1D operations make of a curve: saving it with the record of how it
was made, for live and saved profiles; and opening Baseline and Background on
the curve. MainWindow takes these methods from :class:`ProfileResultsMixin`.
"""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from functools import partial
from types import SimpleNamespace

import numpy as np
import xarray as xr
from PyQt6.QtWidgets import QMessageBox

from pyathina.analysis import (
    PROFILE_OPERATION_METADATA_KEY,
    get_analysis_metadata,
    line_profile_data_array,
    z_profile_data_array,
)
from pyathina.baseline import BaselineSubtractionWindow
from pyathina.experiment import ExperimentItem
from pyathina.formatting import name_part
from pyathina.kept_curve import ValuesThen
from pyathina.peak_fit import PEAK_FIT_METADATA_KEY
from pyathina.profile_operations import x_as_shown
from pyathina.profileoverview import SavedProfilesOverviewWindow
from pyathina.profileviewer import SavedProfileWindow
from pyathina.spectrum_sets import with_quantity, with_step_named
from pyathina.window_placement import place_beside
from pyathina.xps_background import XPSBackgroundSubtractionWindow


class ProfileResultsMixin:
    """Saving what the 1D operations make of a profile, and their windows."""

    def _save_profile_operation(
        self,
        window,
        profile_type: str,
        x_values,
        result_values,
        result_name: str,
        details: dict,
        *,
        display: bool = True,
        show_on_source: bool = True,
    ) -> ExperimentItem | None:
        if window is None or not isinstance(window.metadata_as_shown(), dict):
            return None
        x = np.asarray(x_values, dtype=np.float64)
        values = np.asarray(result_values, dtype=np.float64)
        if x.ndim != 1 or values.shape != x.shape or x.size == 0:
            QMessageBox.warning(
                self,
                "Cannot save line operation",
                "The calculated profile has an invalid shape.",
            )
            return
        metadata = deepcopy(window.metadata_as_shown())
        parameters = dict(metadata.get("parameters", {}))
        operation_details = deepcopy(dict(details))
        if (
            "w2" in operation_details.get("variables", [])
            and window._profile_graph_comparison_entry() is not None  # else w2 is an added curve
        ):
            operation_details["comparison_path"] = window.comparison_path()
        parameters["profile_operation"] = operation_details
        metadata["parameters"] = parameters
        result_metadata = dict(metadata.get("result", {}))
        result_metadata["derived_profile_name"] = str(result_name)
        result_metadata["operation_source"] = "live_profile_window"
        metadata["result"] = result_metadata

        safe_name = name_part(result_name)
        safe_name = safe_name or "operation"
        if profile_type == "line":
            profile = line_profile_data_array(
                x,
                values,
                metadata=metadata,
                distance_attrs=result_metadata.get(
                    "distance_axis_attrs",
                    {"long_name": "distance"},
                ),
            )
            kind = "line profile"
            suffix = "lprof"
        else:
            axis = "t" if metadata.get("analysis_type") == "t_profile" else "z"
            profile = z_profile_data_array(
                x,
                values,
                metadata=metadata,
                z_attrs=result_metadata.get(
                    f"{axis}_axis_attrs",
                    {"long_name": axis},
                ),
                axis=axis,
            )
            kind = f"{axis} profile"
            suffix = f"{axis}prof"
        item = self._save_line_analysis(
            profile,
            name=f"{window._source_name}_{safe_name}_{suffix}",
            kind=kind,
        )
        annotated = self._annotate_saved_analysis(
            item, show_on_source=show_on_source
        )
        self._refresh_profile_overview_for_metadata(annotated)
        if display:
            self.display_experiment_item(item.item_id)
        return item

    def _save_1d_profile_operation(
        self,
        target,
        profile_type: str,
        x_values,
        result_values,
        result_name: str,
        details: dict,
        *,
        display: bool = True,
        show_on_source: bool = True,
    ) -> ExperimentItem | None:
        """Save the result of a 1D operation in the current data folder;
        returns the saved item (None when nothing was saved)."""
        if isinstance(target, SavedProfileWindow):
            return self._save_saved_profile_operation(
                target,
                x_values,
                result_values,
                result_name,
                details,
                display=display,
                show_on_source=show_on_source,
            )
        if isinstance(target, SavedProfilesOverviewWindow):
            payload = target.operation_result_payload(
                x_values,
                result_values,
                result_name,
                details,
            )
            if payload is None:
                return None
            return self._save_overview_profile_operation(
                *payload, display=display, show_on_source=show_on_source
            )
        return self._save_profile_operation(
            target,
            profile_type,
            x_values,
            result_values,
            result_name,
            details,
            display=display,
            show_on_source=show_on_source,
        )

    def _result_saver(self, target, profile_type: str):
        """``_save_1d_profile_operation`` for the curve ``target`` shows now.
        Peak fitting, Baseline and Background stay open while a live profile
        goes on to other areas and images, the overview to other profiles
        and a complex curve to its other parts: what they save belongs to
        the curve they were opened on."""
        if isinstance(target, SavedProfileWindow):
            part = target.shown_part()
            curve = SimpleNamespace(item_id=target.item_id, shown_part=lambda: part)
            return partial(self._save_saved_profile_operation, curve)
        if isinstance(target, SavedProfilesOverviewWindow):
            kind, item_id, *_result, inputs = target.operation_result_payload(
                None, None, "", {}
            )
            return lambda x, y, name, details, **shown: (
                self._save_overview_profile_operation(
                    kind, item_id, x, y, name, {**details, **inputs}, **shown
                )
            )
        metadata = deepcopy(target.metadata_as_shown())
        curve = SimpleNamespace(
            metadata_as_shown=lambda: metadata,
            _source_name=target._source_name,
        )
        return partial(self._save_profile_operation, curve, profile_type)

    def _curve_dataset_id(self, target) -> str:
        """The dataset the curve of a profile window comes from: a saved
        profile itself, the image of a live one."""
        if isinstance(target, SavedProfilesOverviewWindow):
            payload = target.operation_result_payload(None, None, "", {})
            return str(payload[1]) if payload is not None else ""
        if isinstance(target, SavedProfileWindow):
            return str(target.item_id)
        return self._profile_window_source_id(target)

    def _change_watch(self, item_id: str, *, calibrated_along: bool = False) -> Callable[[], bool]:
        """For a window that keeps the curve it takes from a dataset now: a
        function that tells whether the dataset holds other values by then
        (not one removed: Save says so). ``calibrated_along``: Calibrate
        moves the window's energies with the dataset's."""

        def held() -> tuple[np.ndarray, list[np.ndarray]] | None:
            """Its values and its axes."""
            item = self.experiment.get(item_id)
            if item is None:
                return None
            if item.profile is not None:
                array, values, energies = item.profile, item.profile.data, item.profile.dims[0]
            elif item.full_stack is not None:
                array, values, energies = item.full_stack.data_array, item.full_stack.data, "z"
            else:
                return None
            shift = self._dataset_axis_shift(item_id) if calibrated_along else 0.0
            return values, [
                np.asarray(array[axis].values, dtype=np.float64) - (shift if axis == energies else 0.0)
                for axis in array.dims
            ]

        def same_axis(first: np.ndarray, second: np.ndarray) -> bool:
            # (But for the rounding of a calibration taken back.)
            return first.shape == second.shape and np.allclose(
                first, second, rtol=0.0, atol=1e-12 * float(np.nanmax(np.abs(second), initial=0.0)),
                equal_nan=True,
            )

        then = held()
        if then is None:
            return lambda: False
        values, axes = ValuesThen(then[0]), then[1]
        del then  # an image's pixels would stay in memory

        def changed() -> bool:
            now = held()
            return now is not None and not (
                len(now[1]) == len(axes)
                and all(map(same_axis, now[1], axes))
                and values.are(now[0])
            )

        return changed

    def _check_kept_curves(self) -> None:
        """The windows that keep their curve, or copies of w1 and w2, say
        whether the dataset was changed."""
        for window in (
            *self.peak_fit_windows, *self.profile_baseline_windows, *self.xps_background_windows
        ):
            window.check_dataset()
        for window in self.interactive_xmcd_windows:
            window.check_sources()

    def _save_saved_profile_operation(
        self,
        window: SavedProfileWindow,
        x_values,
        result_values,
        result_name: str,
        details: dict,
        *,
        display: bool = True,
        show_on_source: bool = True,
        parent_id: str | None = None,
    ) -> ExperimentItem | None:
        """Save the result of a 1D operation on a saved profile (the
        ``item_id`` of ``window``) in the current folder or ``parent_id``."""
        item = self.experiment.get(window.item_id)
        if item is None:
            self._say_dataset_gone("1D Data Processing")
            return None
        if item.profile is None:
            return None
        part = self._profile_part(item, window)
        if part is not None:
            # Complex values: the tool worked on the part shown, named so.
            details = {**dict(details), "complex_part": part.record()}
            result_name = f"{part.suffix()}_{result_name}"
        x = np.asarray(x_values, dtype=np.float64)
        values = np.asarray(result_values, dtype=np.float64)
        if x.ndim != 1 or values.shape != x.shape or x.size == 0:
            QMessageBox.warning(
                self,
                "Cannot save line operation",
                "The calculated profile has an invalid shape.",
            )
            return None
        metadata = get_analysis_metadata(item)
        if not isinstance(metadata, dict):
            # A profile loaded from a file (an Igor wave, say) has no
            # analysis record: save the result as a profile like it.
            saved = self._save_plain_profile_operation(
                item, x, values, result_name, details, parent_id=parent_id
            )
            if display:
                self.display_experiment_item(saved.item_id)
            return saved
        metadata = deepcopy(metadata)
        parameters = dict(metadata.get("parameters", {}))
        operation_details = with_quantity(deepcopy(dict(details)), item)
        operation_details["input_profiles"] = [
            {
                "variable": "w1",
                "item_id": item.item_id,
                "name": item.name,
            }
        ]
        parameters["profile_operation"] = operation_details
        metadata["parameters"] = parameters
        result_metadata = dict(metadata.get("result", {}))
        result_metadata["derived_profile_name"] = str(result_name)
        result_metadata["operation_source"] = "saved_profile_window"
        metadata["result"] = result_metadata

        axis_name = item.profile.dims[0]
        axis_attrs = dict(item.profile.coords[axis_name].attrs)
        safe_name = name_part(result_name)
        safe_name = safe_name or "operation"
        analysis_type = str(metadata.get("analysis_type", item.kind))
        if analysis_type in {"z_profile", "t_profile"} or item.kind.casefold().startswith("z"):
            axis = "t" if analysis_type == "t_profile" else "z"
            profile = z_profile_data_array(
                x,
                values,
                metadata=metadata,
                z_attrs=axis_attrs,
                axis=axis,
            )
            kind = f"{axis} profile"
            suffix = f"{axis}prof"
        else:
            profile = line_profile_data_array(
                x,
                values,
                metadata=metadata,
                distance_attrs=axis_attrs,
            )
            kind = "line profile"
            suffix = "lprof"
        with_step_named(profile, item, operation_details)
        saved = self._save_line_analysis(
            profile,
            name=f"{item.name}_{safe_name}_{suffix}",
            kind=kind,
            parent_id=parent_id,
        )
        annotated = self._annotate_saved_analysis(
            saved, show_on_source=show_on_source
        )
        self._refresh_profile_overview_for_metadata(annotated)
        if display:
            self.display_experiment_item(saved.item_id)
        return saved

    def _save_plain_profile_operation(
        self,
        item: ExperimentItem,
        x: np.ndarray,
        values: np.ndarray,
        result_name: str,
        details: dict,
        *,
        inputs: list[dict] | None = None,
        parent_id: str | None = None,
        y_label: str = "",
    ) -> ExperimentItem:
        """The result of a 1D operation on a profile without an analysis
        record: a profile with the source's axis, units and kind, and the
        operation under ``PROFILE_OPERATION_METADATA_KEY`` (with ``inputs``
        as its input profiles, else the source). ``y_label``: what it is,
        when that is not what the source was."""
        source = item.profile
        axis_name = source.dims[0]
        attrs = {
            key: deepcopy(value)
            for key, value in source.attrs.items()
            if key != PROFILE_OPERATION_METADATA_KEY
        }
        part = details.get("complex_part") if isinstance(details, dict) else None
        if isinstance(part, dict) and part.get("part") == "phase":
            attrs["units"] = str(part.get("phase_units", "rad"))
            attrs["long_name"] = "Phase"
        fit = details.get(PEAK_FIT_METADATA_KEY)
        if details.get("operation") in {"normalize", "xmcd_sum_rules"} or (
            isinstance(fit, dict) and fit.get("normalization")
        ):  # divided by its mean, its maximum or its edge step
            attrs.pop("units", None)
        if y_label:
            attrs["long_name"] = y_label
        operation = with_quantity(deepcopy(dict(details)), item)
        operation["input_profiles"] = deepcopy(inputs) if inputs else [
            {"variable": "w1", "item_id": item.item_id, "name": item.name}
        ]
        attrs[PROFILE_OPERATION_METADATA_KEY] = operation
        profile = xr.DataArray(
            np.asarray(values, dtype=np.float64),
            dims=(axis_name,),
            coords={
                axis_name: xr.DataArray(
                    np.asarray(x, dtype=np.float64),
                    dims=(axis_name,),
                    attrs=dict(source.coords[axis_name].attrs)
                    if axis_name in source.coords
                    else {},
                )
            },
            attrs=attrs,
            name=source.name,
        )
        with_step_named(profile, item, operation)
        safe_name = name_part(result_name)
        return self._save_line_analysis(
            profile,
            name=f"{item.name}_{safe_name or 'operation'}",
            kind=str(item.kind or "profile"),
            parent_id=parent_id,
        )

    def _profile_target_axis_labels(self, target) -> tuple[str, str]:
        if isinstance(target, SavedProfilesOverviewWindow):
            ordered = target._ordered_operation_items()
            if ordered:
                metadata = get_analysis_metadata(ordered[0])
                result = (
                    metadata.get("result", {})
                    if isinstance(metadata, dict)
                    else {}
                )
                axis_name = self._profile_axis_label(ordered[0].profile)
                return (
                    str(result.get("x_label", axis_name)),
                    str(result.get("y_label", "Signal")),
                )
            return ("x", "Signal")
        if isinstance(target, SavedProfileWindow):
            item = self.experiment.get(target.item_id)
            metadata = get_analysis_metadata(item) if item is not None else None
            result = metadata.get("result", {}) if isinstance(metadata, dict) else {}
            if item is not None and item.profile is not None:
                axis_name = self._profile_axis_label(item.profile)
            else:
                axis_name = "x"
            return (
                str(result.get("x_label", axis_name)),
                str(result.get("y_label", "Signal")),
            )
        return (
            str(target._shown_x_label()),
            str(getattr(target, "_y_label", "Signal")),
        )

    def open_profile_baseline_subtraction(
        self,
        target=None,
        profile_type: str = "line",
    ) -> None:
        target = target or self._one_d_operations_target
        if target is None or not callable(
            getattr(target, "_operation_profile_data", None)
        ):
            QMessageBox.information(
                self,
                "No 1D profile",
                "Activate a line, XPS, Z, or saved profile before opening "
                "Baseline Controls.",
            )
            return
        x_values, y_values, _extra = target._operation_profile_data()
        x = x_as_shown(target.plot_widget, x_values)
        y = np.asarray(y_values, dtype=np.float64)
        if x.ndim != 1 or y.shape != x.shape or x.size == 0:
            QMessageBox.information(
                self,
                "No 1D profile",
                "The active profile has no valid data to process.",
            )
            return
        x_label, y_label = self._profile_target_axis_labels(target)
        window = BaselineSubtractionWindow(
            x,
            y,
            source_name=self._profile_target_label(target),
            x_label=x_label,
            y_label=y_label,
            parent=self,
        )
        window.result_ready.connect(self._result_saver(target, profile_type))
        window.watch_dataset(self._change_watch(self._curve_dataset_id(target)))
        window.closed.connect(self._remove_profile_baseline_window)
        self.profile_baseline_windows.append(window)
        place_beside(window, self._placement_anchor())
        window.show()
        window.raise_()
        window.activateWindow()

    def _remove_profile_baseline_window(
        self,
        window: BaselineSubtractionWindow,
    ) -> None:
        if window in self.profile_baseline_windows:
            self.profile_baseline_windows.remove(window)

    def open_xps_background_subtraction(
        self,
        target=None,
        profile_type: str = "line",
    ) -> None:
        target = target or self._one_d_operations_target
        if target is None or not callable(
            getattr(target, "_operation_profile_data", None)
        ):
            QMessageBox.information(
                self,
                "No 1D profile",
                "Activate a line, XPS, Z, or saved profile before opening "
                "XPS Background Controls.",
            )
            return
        x_values, y_values, _extra = target._operation_profile_data()
        x = x_as_shown(target.plot_widget, x_values)
        y = np.asarray(y_values, dtype=np.float64)
        if x.ndim != 1 or y.shape != x.shape or x.size == 0:
            QMessageBox.information(
                self,
                "No 1D profile",
                "The active profile has no valid data to process.",
            )
            return
        x_label, y_label = self._profile_target_axis_labels(target)
        window = XPSBackgroundSubtractionWindow(
            x,
            y,
            source_name=self._profile_target_label(target),
            x_label=x_label,
            y_label=y_label,
            parent=self,
        )
        window.result_ready.connect(self._result_saver(target, profile_type))
        window.watch_dataset(self._change_watch(self._curve_dataset_id(target)))
        window.closed.connect(self._remove_xps_background_window)
        self.xps_background_windows.append(window)
        place_beside(window, self._placement_anchor())
        window.show()
        window.raise_()
        window.activateWindow()

    def _remove_xps_background_window(
        self,
        window: XPSBackgroundSubtractionWindow,
    ) -> None:
        if window in self.xps_background_windows:
            self.xps_background_windows.remove(window)
