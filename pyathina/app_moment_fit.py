"""The Data Browser's side of the fit of one pixel of moment maps: finding the
maps that were fitted, cursor A on one of them (or on w1 or w2) and the window
that shows the pixel under it, and saving that pixel's fit. As Inspect XMLD Fit
(:mod:`pyathina.app_xmld`), from what the maps keep: it works in a saved
experiment, too. MainWindow takes these methods from :class:`MomentFitMixin`;
the fit is :mod:`pyathina.moment_fit`, the window
:mod:`pyathina.moment_fit_window`, and the maps are made in
:mod:`pyathina.app_sum_rules`."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import xarray as xr
from PyQt6.QtWidgets import QInputDialog, QMessageBox

from pyathina import moment_fit as mf
from pyathina.analysis import history_in, source_metadata
from pyathina.app_sum_rules import paired_stacks
from pyathina.complex_data import same_values
from pyathina.console_lines import moves_up, operation_key, step_moves_nothing
from pyathina.experiment import ExperimentItem
from pyathina.history_macro import MOVED_LAYERS
from pyathina.image_frame import image_frame, reversed_axes
from pyathina.image_operations import IMAGE_OPERATIONS_METADATA_KEY, append_operation_name
from pyathina.info_cursor import info_cursor_for
from pyathina.models import ImageStack
from pyathina.moment_fit_window import FittedStacks, MomentPixelWindow
from pyathina.ui_features import defer_call
from pyathina.window_placement import place_beside

TITLE = "Inspect moment maps"
HOW = (
    "In the XMCD Sum Rules window choose Maps, with each pixel \"fitted with the window's spectra\"."
)
# Steps after which another place of the sample is in the pixels of an image.
TURNS = ("rotate_image", "rotate_image_from_metadata", "rotate_axes")


def _is_moment_map(operation) -> bool:
    return isinstance(operation, dict) and operation.get("operation") == "xmcd_moment_maps"


def _is_fitted_map(operation) -> bool:
    return _is_moment_map(operation) and bool(operation.get("fit_id")) and isinstance(operation.get("reference"), dict)


class MomentFitMixin:
    """The Inspect Moment Maps methods of MainWindow (``self`` is the main
    window)."""

    def _init_moment_fit(self) -> None:
        self.moment_fit_windows: list[MomentPixelWindow] = []

    # ------------------------------------------------------- finding the maps
    def _fitted_moment_maps(self) -> dict[str, dict]:
        """The runs of fitted maps by their id, the newest first: the record,
        the datasets that come from the maps ("items") and the maps as they
        were saved ("maps")."""
        runs: dict[str, dict] = {}
        for item in self.experiment.items():
            history = self._xmld_fit_history(item)
            record = next((step for step in reversed(history) if _is_fitted_map(step)), None)
            if record is None:
                continue
            run = runs.setdefault(str(record["fit_id"]), {"record": record, "items": [], "maps": []})
            run["items"].append(item)
            if history[-1] is record and item.kind != "backup":
                run["maps"].append(item)
                run["record"] = record
        return dict(reversed(runs.items()))

    @staticmethod
    def _sources_of_maps(record: dict) -> tuple[str, str]:
        """The item ids of w1 and w2."""
        return tuple(
            str(record[key].get("item_id", "")) if isinstance(record.get(key), dict) else ""
            for key in ("source", "w2_source")
        )

    def inspect_moment_maps_of_window(self) -> None:
        """Inspect in the sum rules window: maps of its w1 and w2."""
        window = self.sum_rules_window
        if window is not None:
            self.inspect_moment_maps(window.source_ids(), parent=window)

    def inspect_moment_maps(self, pair: tuple | None = None, *, parent=None) -> None:
        """Cursor A and the fit of the pixel under it, for the maps selected
        in the Data Browser, else those of the image in front, else the ones
        the user picks. ``pair``: only maps of this w1 and w2."""
        parent = parent or self
        runs = self._fitted_moment_maps()
        if pair is not None:
            runs = {key: run for key, run in runs.items() if self._sources_of_maps(run["record"]) == tuple(pair)}
        selected = {str(item_id) for item_id in self.workspace.selected_item_ids()}
        if (folder_id := self.workspace.selected_folder_id()) is not None:
            selected.add(str(folder_id))  # that of the maps, as just made
        matching = self._runs_of(runs, selected)
        front = set()
        active = self._active_stack_display_window
        if not matching and active is not None:
            try:
                front = {active.item_id} if active.isVisible() else set()
            except RuntimeError:  # closed meanwhile
                pass
            matching = self._runs_of(runs, front)
        if not matching:
            if pair is None and any(self._is_integrated_map(item_id) for item_id in selected | front):
                QMessageBox.information(
                    parent, TITLE,
                    "In this map every pixel was integrated by itself: there is no fit to show.\n" + HOW,
                )
                return
            matching = list(runs)
        if not matching:
            QMessageBox.information(
                parent, TITLE,
                ("There are no fitted moment maps in this experiment.\n" if pair is None
                 else "There are no fitted moment maps of w1 and w2 yet.\n") + HOW,
            )
            return
        fit_id = matching[0]
        if len(matching) > 1:
            labels: dict[str, str] = {}
            for key in matching:
                run = runs[key]
                record, item = run["record"], (run["maps"] or run["items"])[0]
                label = (
                    f"{self.experiment.folder_path(item.parent_id)}  "
                    f"({record.get('w1')} / {record.get('w2')}, binning {record.get('binning')})"
                )
                labels[label if label not in labels else f"{label} {key[:8]}"] = key
            chosen, accepted = QInputDialog.getItem(parent, TITLE, "Select the maps:", list(labels), 0, False)
            if not accepted:
                return
            fit_id = labels[str(chosen)]
        try:
            self._open_moment_fit(runs[fit_id], on_a_map=pair is not None)
        except ValueError as exc:
            QMessageBox.warning(parent, "Cannot inspect moment maps", str(exc))

    def _runs_of(self, runs: dict[str, dict], item_ids: set[str]) -> list[str]:
        """The runs whose maps are among ``item_ids`` (or a dataset made from
        one, or the folder they are in), else those whose w1 or w2 is."""
        of_maps = [
            key for key, run in runs.items()
            if any(item.item_id in item_ids or str(item.parent_id) in item_ids for item in run["items"])
        ]
        return of_maps or [key for key, run in runs.items() if item_ids & set(self._sources_of_maps(run["record"]))]

    def _is_integrated_map(self, item_id: str) -> bool:
        item = self.experiment.get(item_id)
        steps = [] if item is None else [step for step in self._xmld_fit_history(item) if _is_moment_map(step)]
        return bool(steps) and not _is_fitted_map(steps[-1])

    # ------------------------------------------------------------- the window
    def _source_as_fitted(self, record: dict, which: str) -> tuple[ExperimentItem, ImageStack, bool]:
        """w1 or w2 of the maps, its stack as it was fitted, and whether its
        window shows that (of 4D data it can show another chunk). ValueError
        in words when it is gone or was changed since."""
        source, chunks = (
            (record.get("source"), record.get("chunks")) if which == "w1"
            else (record.get("w2_source"), record.get("w2_chunks"))
        )
        source = source if isinstance(source, dict) else {}
        item = self.experiment.get(str(source.get("item_id", "")))
        if item is None or item.stack is None:
            raise ValueError(
                f"{which} of these maps, {source.get('name', 'a stack')}, is no longer in this experiment."
            )
        stack, shown = item.stack, True
        if item.is_4d and isinstance(chunks, (list, tuple)) and len(chunks) == 1:
            chunk = int(chunks[0])
            if chunk != item.current_chunk and 0 <= chunk < item.full_stack.n_chunks:
                # The chunk that was fitted, whichever is shown now.
                stack, shown = item.full_stack.chunk(chunk), False
        if source.get("snapshot_fingerprint") != self._xmld_source_fingerprint(stack):
            raise ValueError(
                f"The data or the scale of {item.name} ({which}) changed after these maps were made. "
                "Restore it, or make the maps again."
            )
        return item, stack, shown

    def _open_moment_fit(self, run: dict, *, on_a_map: bool = False) -> None:
        """``on_a_map``: cursor A goes on a map also with w1 or w2 in front
        (from the sum rules window, they are there for their region)."""
        record = run["record"]
        arguments = mf.from_record(record)
        if arguments is None:
            raise ValueError("The record of these maps is not complete. Make the maps again.")
        first, stack1, shows1 = self._source_as_fitted(record, "w1")
        second, stack2, shows2 = self._source_as_fitted(record, "w2")
        x1, data1, data2, x2 = paired_stacks(stack1, stack2)
        stacks = FittedStacks(x1, data1, data2, x2, arguments)
        on_sources = [item.item_id for item, shows in ((first, shows1), (second, shows2)) if shows]
        if on_a_map and run["maps"]:
            on_sources = []
        display = self._moment_fit_display(run, stack1, on_sources)
        if display is None:
            raise ValueError("The maps were changed since, and w1 and w2 show another chunk.")
        fit_id = str(record["fit_id"])
        for existing in list(self.moment_fit_windows):
            if existing.display is not display:
                continue
            if existing.fit_id == fit_id:  # already open: to the front
                existing.raise_()
                display.raise_()
                display.activateWindow()
                return
            existing.close()
        window = MomentPixelWindow(
            stacks, names=(first.name, second.name), x_label=stack1.axis_label("z"), parent=self
        )
        window.display, window.fit_id = display, fit_id
        window.record = deepcopy(record)
        window.source_item_ids = (first.item_id, second.item_id)
        window.map_item_ids = [item.item_id for item in run["maps"]]
        window.fitted_stacks = (stack1, stack2)
        self._follow_cursor_with(window)

    def _moment_fit_display(self, run: dict, fitted: ImageStack, on_sources: list[str]):
        """The image window cursor A goes on: the active one when it shows w1,
        w2, a map of the run, or what comes from one and lies as it does; else
        a window of its first map, opened when none is."""

        def lies_the_same_way(item: ExperimentItem) -> bool:
            frame, first = image_frame(item.stack), image_frame(fitted)
            return item in run["maps"] or (
                frame is not None and first is not None and frame.agrees(first)
                and self._has_xy_of_fit(item, fitted, _is_fitted_map)
            )

        allowed = {item.item_id for item in run["items"] if lies_the_same_way(item)} | set(on_sources)
        active = self._active_stack_display_window
        try:
            if active is not None and active.isVisible() and active.item_id in allowed:
                return active
        except RuntimeError:  # closed meanwhile
            pass
        maps = sorted(
            run["maps"],
            key=lambda item: ("spin", "orbital").index(which)
            if (which := self._xmld_fit_history(item)[-1].get("map")) in ("spin", "orbital") else 2,
        )
        for item_id in [item.item_id for item in maps] or on_sources:
            displays = self._stack_displays_for_item(item_id)
            return displays[0] if displays else self.display_experiment_item(item_id)
        return None

    def _follow_cursor_with(self, window: MomentPixelWindow) -> None:
        """Cursor A on the window's image; the window shows the pixel under
        it. Closing the window removes the cursor; removing the cursor closes
        the window, and so does closing the image window."""
        display = window.display
        cursor = info_cursor_for(display)
        first_shown = checked = display.stack
        places = [np.arange(size) for size in first_shown.shape2d]  # of the image's rows and columns
        item = self.experiment.get(display.item_id)
        chunk = item.current_chunk if item is not None else 0
        pixel_of = self._pixel_of_maps(window, str(display.item_id), first_shown)

        def close(why: str) -> None:
            self.statusBar().showMessage(f"Fit of one pixel closed: {why}.")
            defer_call(window, window.close)

        def follow() -> None:
            nonlocal checked, places
            values = cursor.values()
            if "x" not in values:
                return
            shown = display.stack
            if shown is not checked:
                now = self.experiment.get(display.item_id)
                if now is not None and now.current_chunk != chunk:
                    close("its image shows another chunk")
                    return
                if self._was_turned(first_shown, shown):
                    close("its image was turned")
                    return
                now_at = self._places_in_first(first_shown, checked, shown, places)
                if now_at is None:
                    close("its image was changed")
                    return
                checked, places = shown, now_at
            row, column = (int(at[int(values[key])]) for at, key in zip(places, ("row", "column")))
            names = tuple(
                source.name if (source := self.experiment.get(item_id)) is not None else name
                for item_id, name in zip(window.source_item_ids, window.names)
            )
            if names != window.names:
                window.set_names(names)
            window.show_pixel(*pixel_of(row, column))

        window.connections = [
            (cursor.changed, cursor.changed.connect(follow)),
            (cursor.hidden, cursor.hidden.connect(window.close)),
            (display.closed, display.closed.connect(lambda *_args: window.close())),
        ]
        window.closed.connect(self._moment_fit_window_closed)
        window.save_requested.connect(self.save_moment_pixel_fit)
        self.moment_fit_windows.append(window)
        cursor.show()
        follow()  # a cursor shown before does not refresh on show()
        place_beside(window, display)
        window.show()
        window.raise_()
        # The image keeps the keys: the arrow keys move the cursor.
        display.raise_()
        display.activateWindow()
        self.statusBar().showMessage(
            f"Fit of one pixel of {window.names[0]} / {window.names[1]}: move cursor A on the image."
        )

    @staticmethod
    def _pixel_of_maps(window: MomentPixelWindow, item_id: str, shown: ImageStack):
        """What gives the (row, column) of the maps for a pixel of the image
        ``shown``: w1, w2 (perhaps stored with an axis the other way), a map,
        or a part of one."""
        first, second = window.fitted_stacks
        binning, shape = window.stacks.arguments["binning"], window.stacks.shape
        if item_id in window.source_item_ids:
            turned = [False, False]
            if item_id != window.source_item_ids[0]:
                turned = [
                    np.ptp(own) > 0 and (own[-1] < own[0]) != (other[-1] < other[0])
                    for own, other in ((second.y_coords, first.y_coords), (second.x_coords, first.x_coords))
                ]
            size = shown.shape2d

            def of_source(row: int, column: int) -> tuple[int, int]:
                row, column = (
                    count - 1 - at if other_way else at
                    for at, count, other_way in zip((row, column), size, turned)
                )
                return row // binning, column // binning

            return of_source
        if item_id in window.map_item_ids:
            return lambda row, column: (row, column)
        centres = [
            np.asarray(coords)[: count * binning].reshape(count, binning).mean(axis=1)
            for coords, count in zip((first.y_coords, first.x_coords), shape)
        ]
        return lambda row, column: tuple(
            int(np.argmin(np.abs(centre - value)))
            for centre, value in zip(centres, (shown.y_coords[row], shown.x_coords[column]))
        )

    @staticmethod
    def _was_turned(before: ImageStack, now: ImageStack) -> bool:
        """Whether an image shows other places in its pixels than ``before``,
        by a turn."""
        then, after = image_frame(before), image_frame(now)
        if then is not None and after is not None and not then.agrees(after):
            return True

        def turns(stack: ImageStack) -> int:
            history = stack.data_array.attrs.get(IMAGE_OPERATIONS_METADATA_KEY, [])
            history = [history] if isinstance(history, dict) else history
            return sum(1 for step in history if isinstance(step, dict) and step.get("operation") in TURNS)

        return turns(before) != turns(now)

    @staticmethod
    def _may_have_moved(before: ImageStack, now: ImageStack) -> bool:
        """Whether a step between the two can have moved the pixels against
        their axes, or taken such a step back: a drift correction, or a line of
        the console that does not say it left them (a cut, Rotate)."""
        if image_frame(before) is not None and image_frame(now) is None:
            return True

        def moves(stack: ImageStack) -> int:
            return sum(
                step.get("operation") in MOVED_LAYERS or not step_moves_nothing(step) or moves_up(step)
                for step in history_in(stack.data_array.attrs)
                if step.get("operation") in MOVED_LAYERS or operation_key(step) == "console"
            )

        return moves(before) != moves(now)

    @classmethod
    def _places_in_first(cls, first: ImageStack, before: ImageStack, now: ImageStack, places: list) -> list | None:
        """The row of the image ``first`` shown for each row of the one shown
        ``now``, and the column for each column. ``places``: the same for the
        one shown ``before`` it. None when ``now`` is no part of that, or its
        pixels were moved: its axes tell where they were (an axis reversed in
        the console goes with them), and the values there whether they do."""

        def found_in(other: ImageStack, one: ImageStack) -> list | None:
            """The rows and columns of ``other`` at those of its part ``one``."""
            found = []
            for axis in "yx":
                values, edges = one.data_array.coords[axis].values, other.axis_edges(axis)
                if (
                    one.axis_units(axis) != other.axis_units(axis)
                    or values.min() < edges.min() or values.max() > edges.max()
                ):
                    return None
                found.append(np.array([other.coord_to_nearest_index(axis, value) for value in values]))
            return found

        part, whole = now, before
        if now.shape2d == before.shape2d:  # the same pixels, perhaps given another scale
            turned = reversed_axes(before, now)
            if turned and same_values(before.data, now.data):
                turned = []  # by another scale: every pixel is where it was
            at = [np.arange(size)[:: -1 if axis in turned else 1] for axis, size in zip("yx", now.shape2d)]
        elif now.shape2d == first.shape2d:  # the whole image again
            part, whole, at = before, now, found_in(now, before)
        else:
            at = found_in(before, now)
            if at is None:
                return None
        if cls._may_have_moved(before, now) and (
            at is None or not same_values(whole.data[:, at[0]][:, :, at[1]], part.data)
        ):
            return None
        if whole is now:
            return [np.arange(size) for size in first.shape2d]
        return [place[index] for place, index in zip(places, at)]

    def _moment_fit_window_closed(self, window) -> None:
        self._stop_following_cursor(window, self.moment_fit_windows)

    # ------------------------------------------------------------------- save
    def save_moment_pixel_fit(self, window: MomentPixelWindow) -> None:
        """Fit of one pixel > Save: the pixel's difference and the fitted
        curve, as two 1D datasets in the current data folder. Both record
        where they come from (w1, w2 and the maps), the pixel, its moments and
        strengths with their errors, the settings and the reference."""
        fit = window.fit
        if fit is None:
            return
        record, first = window.record, window.fitted_stacks[0]
        kept = [self.experiment.get(item_id) for item_id in window.source_item_ids]
        sources = [
            deepcopy(record.get(key)) if item is None or item.stack is None
            else source_metadata(item, data_browser_path=self.experiment.item_path(item.item_id))
            for item, key in zip(kept, ("source", "w2_source"))
        ]
        binning, row, column = window.stacks.arguments["binning"], window.row, window.column
        pixel = {
            name: float(np.mean(coords[at * binning : (at + 1) * binning]))
            for name, coords, at in (("x", first.x_coords, column), ("y", first.y_coords, row))
        }
        details = {
            "operation": "moment_pixel_fit",
            "function": "inspect_moment_maps",
            "source": sources[0],
            "w2_source": sources[1],
            # Where the fit comes from, as History shows it.
            "fitted_datasets": " / ".join(str(source.get("data_browser_path", "")) for source in sources),
            "fit_maps": [
                self.experiment.item_path(item_id)
                for item_id in window.map_item_ids if self.experiment.get(item_id) is not None
            ],
            "fit_id": window.fit_id,
            "pixel": {
                "p": int(column), "q": int(row), **pixel,
                "x_units": str(first.axis_units("x") or ""), "y_units": str(first.axis_units("y") or ""),
            },
            "moments": {key: float(value) for key, value in fit.values.items()},
            "moments_error": {key: float(value) for key, value in fit.errors.items()},
            "strengths": [float(value) for value in fit.strengths],
            "strengths_error": [float(value) for value in fit.strength_errors],
            "another_shape": bool(fit.other_shape),
            "kept_in_maps": bool(fit.kept),
            "light_of_w2": record.get("light_of_w2", ""),
            # What w2 was multiplied by, at the first and the last energy.
            "w2_multiplied_by": [float(fit.light[0]), float(fit.light[-1])],
            **{
                key: deepcopy(record[key])
                for key in ("chunks", "w2_chunks", "binning", "leave_out", "median_edge_step", "split", "settings")
                if key in record
            },
            # The spectra themselves are kept with the maps.
            "reference": {
                key: deepcopy(value)
                for key, value in record["reference"].items() if key not in ("energies", "w1", "w2")
            },
        }
        base = f"{window.names[0]}_p{column}_q{row}"
        z_attrs = dict(first.data_array.coords["z"].attrs)
        saved = []
        with self.one_browser_refresh():
            for suffix, kind, what, values in (
                ("data", "moment pixel data", "measured difference", fit.difference),
                ("fit", "moment pixel fit", "fitted curve", fit.fit),
            ):
                attrs = append_operation_name(
                    {"quantity": "XMCD (edge step = 1)", "units": ""}, "inspect_moment_maps"
                )
                attrs[IMAGE_OPERATIONS_METADATA_KEY] = [{**deepcopy(details), "saved": what}]
                profile = xr.DataArray(
                    np.asarray(values, dtype=np.float64),
                    dims=("z",),
                    coords={"z": xr.DataArray(fit.x.copy(), dims=("z",), attrs=deepcopy(z_attrs))},
                    attrs=attrs,
                    name="xmcd",
                )
                saved.append(self._save_line_analysis(profile, name=f"{base}_{suffix}", kind=kind))
        self.statusBar().showMessage(
            f"Saved {' and '.join(item.name for item in saved)} in {self.experiment.folder_path(saved[0].parent_id)}."
        )
