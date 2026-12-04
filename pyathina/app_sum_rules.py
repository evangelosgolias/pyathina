"""The Data Browser's side of the XMCD sum rules: the datasets offered as
w1 and w2, their spectra (a stack's mean over the area drawn in its image
window or over the whole image, or a saved z-profile as it is), following
them as they change, and saving the curves. MainWindow takes these methods
from :class:`SumRulesMixin`; the window itself is
:mod:`pyathina.sum_rules_window`."""

from __future__ import annotations

import re
import warnings
from copy import deepcopy

import numpy as np
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QMessageBox

from pyathina.analysis import (
    analysis_metadata,
    get_analysis_metadata,
    z_profile_data_array,
)
from pyathina.angle_histogram import area_selection
from pyathina.experiment import ExperimentItem
from pyathina.sum_rules_window import SumRulesWindow
from pyathina.window_placement import place_beside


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
                    entries.append((item.item_id, f"{item.name}  (profile)"))
            elif (
                item.is_image
                and item.stack is not None
                and not item.is_4d
                and item.stack.n_images >= 8
            ):
                entries.append(
                    (item.item_id, f"{item.name}  ({item.stack.n_images} energies)")
                )
        return entries

    def _sum_rule_pair(
        self,
        entries: list[tuple[str, str]],
        current: tuple[str | None, str | None] = (None, None),
    ) -> tuple[str | None, str | None]:
        """w1 and w2: two datasets selected in the Data Browser, else the
        ones chosen before, else the active image and another of the same
        size (the other helicity), else the first two."""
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

        second = next(
            (i for i in ids if same_kind(self.experiment.get(i))),
            next((i for i in ids if i != first), None),
        )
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
            window.closed.connect(lambda _window: self._sum_rules_timer.stop())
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
        processing and edits replace; a drawing on the image does not) and
        the chunk a 4D dataset shows."""
        state = []
        for item_id in item_ids:
            item = self.experiment.get(str(item_id)) if item_id else None
            state.append(
                None if item is None
                else (item.change_signature(), item.current_chunk)
            )
        return state

    def _sum_rules_follow_sources(self) -> None:
        """Make the spectra again when w1 or w2 changed since they were
        made (processed, edited, another chunk shown)."""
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
        if stacks:
            owner = stacks[0]
            shape = tuple(owner.stack.data.shape[1:])
            units = {"x": owner.stack.axis_units("x"), "y": owner.stack.axis_units("y")}
            if region == "roi":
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
                geometry, _bounds = self._selection_metadata(
                    owner, display, selection_type, selection, mask
                )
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
        record = {}
        for variable, item in zip(("w1", "w2"), items):
            if self._sum_rule_stack(item):
                values = self._layer_means(item.stack.data, mask)
                x = np.asarray(item.stack.z_coords, dtype=np.float64)
                labels.append(item.stack.axis_label("z"))
            else:
                profile = item.profile
                axis = profile.dims[0]
                x = np.asarray(
                    profile.coords[axis].values if axis in profile.coords
                    else np.arange(profile.size),
                    dtype=np.float64,
                )
                values = np.asarray(profile.values, dtype=np.float64)
                labels.append(self._profile_axis_label(profile))
            curves.append((x, values))
            record[variable] = {
                "item_id": item.item_id,
                "name": item.name,
                "data_browser_path": self.experiment.item_path(item.item_id),
                "kind": "stack" if self._sum_rule_stack(item) else "profile",
            }
        if stacks:
            record["region"] = {"mode": region, "geometry": deepcopy(geometry)}
        return {
            "curves": curves,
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
        NaN pixels left out; one layer at a time, and only the rows and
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
                layer = np.asarray(data[index, rows, columns])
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
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") or "sum_rules"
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
            item = self._save_line_analysis(
                profile, name=f"{source.name}_{safe_name}_zprof", kind="z profile"
            )
            annotated = self._annotate_saved_analysis(item, show_on_source=False)
            self._refresh_profile_overview_for_metadata(annotated)
            return item
        return self._save_plain_profile_operation(
            source, x, values, name, operation, inputs=operation["input_profiles"]
        )
