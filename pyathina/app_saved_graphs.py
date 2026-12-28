"""Saved graphs: Window > Save Graph… and the save button of image windows
keep a window under a name; Window > Saved Graphs recreates it as it was, as
Igor's window recreation macros do; Delete forgets one. The list lives in
the experiment's metadata (:mod:`pyathina.saved_graphs`), so it is saved
with the experiment. Window > Duplicate Graph makes the front graph again, with
a copy of its dataset. Also the state of an image window as an experiment's
layout keeps it. MainWindow takes these methods from
:class:`SavedGraphsMixin`.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import TYPE_CHECKING

import numpy as np
from PyQt6 import sip
from PyQt6.QtCore import QRectF
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import QMenu, QMessageBox

from pyathina import saved_graphs as graphs
from pyathina.analysis import AXES_EXCHANGED, moves_of
from pyathina.arrow_map import ArrowMapSettings
from pyathina.direction_maps import is_direction_map, wheels_along
from pyathina.drawing import (
    PROFILE_KIND,
    coordinate_map,
    normalize_records,
    rescaled_drawing,
    saved_records,
    with_drawing,
)
from pyathina.experiment import DRAWING_KEY_KINDS, with_new_ids
from pyathina.graph_look import look_state
from pyathina.image_operations import fitted_directions
from pyathina.layer_places import (
    axis_values, chunk_taken_out, chunks_record, layers_record, place_now, saved_axis, scales_and_swaps, scales_of,
    swapped_since, swaps_of,
)
from pyathina.lineslice import LineSliceWindow
from pyathina.measurement_marks import mark_units, xy_units
from pyathina.models import _coord_edges
from pyathina.profileviewer import SavedProfileWindow
from pyathina.stack_display import StackDisplayWindow
from pyathina.ui_features import add_menu_entry
from pyathina.window_placement import place_over
from pyathina.window_titles import restore_title, title_state

if TYPE_CHECKING:
    from pyathina.models import ImageStack


def _whole_number(value, default: int) -> int:
    """A layer or chunk read back from a file: a whole number, else the
    default."""
    if isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _saved_axes(stack: ImageStack) -> dict:
    """An image's x and y axes for the record of a graph."""
    axes = {axis: saved_axis(stack.data_array.coords[axis].values) for axis in ("x", "y")}
    return {axis: saved for axis, saved in axes.items() if saved is not None}


def _axes_changed_since(record: dict, stack: ImageStack):
    """``(old, new)``, each (x values, y values), when the dataset of a saved
    graph was given other coordinates on the same pixels since (Set scaling,
    SetScale); None when it was not, or cannot be told: another size, or a
    graph saved by athina 1.42.12 or earlier, without its axes. (Up to 1.51 a
    graph lacks an axis of uneven steps: that one is taken as unchanged.)"""
    saved = record.get("axes")
    if not isinstance(saved, dict) or not saved:
        return None
    old, new = [], []
    for axis in ("x", "y"):
        now = np.asarray(stack.data_array.coords[axis].values, dtype=np.float64)
        try:
            then = axis_values(saved[axis]) if axis in saved else now
        except (KeyError, TypeError, ValueError):
            return None
        if then.shape != now.shape or not (np.isfinite(then).all() and np.isfinite(now).all()):
            return None
        slack = 1e-3 * float(np.abs(np.diff(then)).min()) if then.size > 1 else 0.0
        # Turned around exactly: the data went with their coordinates
        # (Reverse), or not; its places are left as they are.
        if np.all(np.abs(now - then) <= slack) or np.all(np.abs(now[::-1] - then) <= slack):
            then = now
        old.append(then)
        new.append(now)
    if all(then is now for then, now in zip(old, new)):
        return None
    return tuple(old), tuple(new)


def _axis_on(saved, old, new) -> list | dict | None:
    """The values :func:`saved_axis` kept, where the axis values ``old`` of a
    dataset became ``new``; None when these cannot be followed."""
    try:
        to_new = coordinate_map(old, new)
        return None if to_new is None else saved_axis([to_new(value) for value in axis_values(saved)])
    except (KeyError, TypeError, ValueError):
        return None


def _on_scales_since(record: dict, drawing: list[dict], stack: ImageStack) -> tuple[dict, list[dict]]:
    """The record and the drawing of a saved graph (a panel of a figure) taken
    through each change of its dataset's axes since, and back through those
    undone, as open windows follow them: cropped or with a layer less by now,
    the image alone does not tell where its places are. (Graphs of 1.80.3 or
    earlier follow the changes made from then on.)"""
    own, since, same = record.get("scales") or [], scales_and_swaps(stack), 0
    now = [step for step, _swaps in since]
    # z and t of a step are the layers and chunks of the graph, unless these
    # were exchanged an odd number of times in between.
    chunks = record.get("chunks")
    swaps = chunks.get("swaps", 0) if isinstance(chunks, dict) else swaps_of(stack)
    while same < min(len(own), len(now)) and own[same] == now[same]:
        same += 1
    undone = [{axis: ends[::-1] for axis, ends in step.items()} for step in reversed(own[same:])]
    for step, at in [*((step, swaps) for step in undone), *since[same:]]:
        values = {axis: [axis_values(end["axis"]) for end in ends] for axis, ends in step.items()}
        for key, axis in zip(("layers", "chunks"), "zt" if (at - swaps) % 2 == 0 else "tz"):
            kept = record.get(key)
            if axis in step and isinstance(kept, dict) and kept.get("unit") == step[axis][0]["unit"]:
                if (moved := _axis_on(kept.get("axis"), *values[axis])) is not None:
                    record = {**record, key: {**kept, "axis": moved, "unit": step[axis][1]["unit"]}}
        axes = record.get("axes")
        if isinstance(axes, dict) and not {"x", "y"}.isdisjoint(step):
            ends = [values.get(axis, [[0.0, 1.0], [0.0, 1.0]]) for axis in "xy"]
            units = [
                step[axis][1]["unit"] if axis in step else unit
                for axis, unit in zip("xy", record.get("axis_units") or xy_units(stack))
            ]
            record, drawing = SavedGraphsMixin._graph_on_new_axes(record, drawing, units, *zip(*ends))
            axes = {axis: _axis_on(axes.get(axis), *to) if axis in step else axes.get(axis) for axis, to in zip("xy", ends)}
            axes = {axis: saved for axis, saved in axes.items() if saved is not None}
            record = {**record, "axes": axes, "axis_units": units}
    return {**record, "scales": now}, drawing


def _whole_of(axes) -> QRectF | None:
    """The place of a whole image whose axes a look kept."""
    try:
        return _rect_of([[edges[0], edges[-1]] for edges in (_coord_edges(axis_values(axes[axis])) for axis in "xy")])
    except (KeyError, IndexError, TypeError, ValueError):
        return None


def _shows_all(shown: QRectF, whole: QRectF) -> bool:
    x, y = 1e-3 * whole.width(), 1e-3 * whole.height()
    return shown.adjusted(-x, -y, x, y).contains(whole)


def _without_lost_places(record: dict, drawing: list[dict], stack: ImageStack) -> tuple[dict, list[dict], str]:
    """The record and the drawing of a saved graph (a panel of a figure)
    without what lost its place when the image was turned, flipped or had its
    axes exchanged since, as open windows lose it: k_x stood on the axis of
    k_y. And what is left out, in words. (A graph of 1.71.0 or earlier does
    not tell.)"""
    before, now = record.get("moves"), moves_of(stack.data_array.attrs)
    if not isinstance(before, list) or before == now:
        return record, drawing, ""
    lost, whole = [], _whole_of(record.get("axes"))
    look, shown = record.get("graph_look"), _rect_of(record.get("view_range"))
    record = {**record, "moves": now, "axes": _saved_axes(stack)}
    if isinstance(look, dict) and look.get("typed"):
        lost.append("what was typed for its axes")
        record["graph_look"] = {key: value for key, value in look.items() if key != "typed"}
    turns = [[step for step in steps if step[:1] != [AXES_EXCHANGED]] for steps in (before, now)]
    kept = [one for one in drawing if one.get("kind") in DRAWING_KEY_KINDS] if turns[0] != turns[1] else drawing
    if len(kept) < len(drawing):
        lost.append("text and shapes")
    if shown is not None and not (whole is not None and _shows_all(shown, whole)):
        lost.append("the place it showed")
    record["view_range"] = None
    return record, kept, ", ".join(lost)


def _rect_of(view_range) -> QRectF | None:
    try:
        (x0, x1), (y0, y1) = ((float(low), float(high)) for low, high in view_range)
    except (TypeError, ValueError):
        return None
    if not all(map(math.isfinite, (x0, x1, y0, y1))) or x0 == x1 or y0 == y1:
        return None
    return QRectF(min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0))


def _on_image(rect: QRectF, image: QRectF) -> bool:
    shown = rect.intersected(image)
    return shown.width() > 0.0 and shown.height() > 0.0


def _with_all_for_a_lost_place(record: dict, window) -> tuple[dict, bool]:
    """The record of a saved graph with the whole image in view, and True, when
    nothing of the place it showed is on ``window``'s image any more: the
    dataset was given a scale and also cropped or binned, say."""
    place, image = _rect_of(record.get("view_range")), window.viewer._image_rect().normalized()
    if place is None or image.isEmpty() or _on_image(place, image):
        return record, False
    whole = [[image.left(), image.right()], [image.top(), image.bottom()]]
    return {**record, "view_range": whole}, True


def _rounding(stack: ImageStack) -> float:
    """A millionth of a pixel."""
    coords = stack.data_array.coords
    steps = [np.abs(np.diff(coords[axis].values)) for axis in ("x", "y")]
    return 1e-6 * min((float(step.min()) for step in steps if step.size), default=0.0)


def _same_drawing(first, second, slack: float) -> bool:
    """Whether two drawings are the same, but for places that differ by the
    rounding of a change of the axes (``slack``)."""
    if isinstance(first, dict) and isinstance(second, dict):
        return first.keys() == second.keys() and all(
            _same_drawing(value, second[key], slack) for key, value in first.items()
        )
    if isinstance(first, (list, tuple)) and isinstance(second, (list, tuple)):
        return len(first) == len(second) and all(
            _same_drawing(one, other, slack) for one, other in zip(first, second)
        )
    if isinstance(first, float) and isinstance(second, float):
        return math.isclose(first, second, rel_tol=1e-9, abs_tol=slack)
    return first == second


class SavedGraphsMixin:
    """The saved graph methods of MainWindow (``self`` is the main window)."""

    # ------------------------------------------------ an image window's state
    def _image_window_state(self, window: StackDisplayWindow) -> dict:
        """What an experiment's layout and a saved graph keep of an image
        window: its size and place, the title the user gave it, layer, view
        (zoom and pan) and display state (colour table, levels, Auto or µ±3σ,
        Lock, Hist, 1:1, Tight)."""
        return {
            "geometry": self._geometry_text(window),
            **title_state(window),
            "layer": int(window.current_index),
            "view_range": self._view_range_state(
                window.viewer.plot.vb.viewRange()
            ),
            "hist_visible": bool(window.viewer.hist.isVisible()),
            "lock_contrast": bool(window.chk_lock_levels.isChecked()),
            "aspect_locked": bool(window.chk_lock_aspect.isChecked()),
            "tight_display": bool(window.chk_tight_area.isChecked()),
            "display_state": window.display_state(),
            # Arrow map (Magnetism): drawn again from its datasets.
            **(
                {"arrow_map": dict(window.arrow_map_settings)}
                if getattr(window, "arrow_map_settings", None)
                else {}
            ),
            **self._directions_state(window),
            **look_state(window.viewer.look),  # of its axes
        }

    def _directions_state(self, window: StackDisplayWindow) -> dict:
        """How the directions of a map of directions, or of an XMLD fit's
        angles, lay on its image, and those the arrows show on theirs: the map
        may be turned before this state is shown again."""
        state, directions = {}, fitted_directions(window.stack)
        if directions is not None:
            state["directions"] = list(directions)
        if getattr(window, "arrow_map_settings", None):
            settings = ArrowMapSettings.from_dict(window.arrow_map_settings)
            if (lying := self._light_directions(settings)) is not None:
                state["arrow_directions"] = list(lying)
        return state

    def _arrow_settings_now(self, state: dict) -> ArrowMapSettings:
        """The arrow map of a kept state, along its map as it lies now."""
        settings, lay = ArrowMapSettings.from_dict(state.get("arrow_map")), state.get("arrow_directions")
        return self._turned_along(settings, tuple(lay)) if isinstance(lay, (list, tuple)) else settings

    def _restore_image_window_state(
        self, window: StackDisplayWindow, state: dict
    ) -> None:
        """Give an image window the state :meth:`_image_window_state` kept."""
        restore_title(window, state)
        self._restore_geometry_text(window, state.get("geometry"))
        window.set_frame(_whole_number(state.get("layer", 0), 0))
        window.btn_hist.setChecked(bool(state.get("hist_visible", False)))
        window.chk_lock_levels.setChecked(
            bool(state.get("lock_contrast", False))
        )
        window.chk_lock_aspect.setChecked(
            bool(state.get("aspect_locked", False))
        )
        window.chk_tight_area.setChecked(
            bool(state.get("tight_display", False))
        )
        window.viewer.look.restore(state.get("graph_look"))
        self._restore_plot_range(window.viewer.plot, state)
        display_state = state.get("display_state", {})
        window.restore_display_state(
            display_state if isinstance(display_state, dict) else {}
        )
        arrow_map = state.get("arrow_map")
        if isinstance(arrow_map, dict) and hasattr(self, "_apply_arrow_map"):
            self._apply_arrow_map(window, self._arrow_settings_now(state))
        elif getattr(window, "arrow_map_settings", None):
            window.clear_arrow_map()

    # ------------------------------------------------------------ the menu
    def _create_saved_graphs_menu(self, parent_menu) -> None:
        """Window > Saved Graphs: the saved graphs by name, each with its
        dataset, then Delete ▸ (or None)."""
        self.saved_graphs_menu = self._add_submenu(parent_menu, "Saved Graphs")
        self.saved_graphs_delete_menu = QMenu("Delete", self.saved_graphs_menu)
        self.saved_graphs_delete_menu.menuAction().setMenuRole(QAction.MenuRole.NoRole)
        self.saved_graphs_menu.aboutToShow.connect(self._refresh_saved_graphs_menu)
        self._refresh_saved_graphs_menu()

    def _refresh_saved_graphs_menu(self) -> None:
        menu = self.saved_graphs_menu
        menu.clear()
        delete_menu = self.saved_graphs_delete_menu
        delete_menu.clear()
        records = graphs.graph_records(self.experiment.metadata)
        if not records:
            add_menu_entry(menu, "None").setEnabled(False)
            return
        items = [self.experiment.get(str(record["item_id"])) for record in records]
        items = [item if item is not None and item.stack is not None else None for item in items]
        datasets = self.experiment.list_names(
            items, [item.name if item is not None else "dataset removed" for item in items]
        )
        for record, item, dataset in zip(records, items, datasets):
            name = graphs.clean_name(record["name"])
            available = item is not None
            action = add_menu_entry(menu, f"{name}  ({dataset})")
            action.setEnabled(available)
            action.triggered.connect(
                lambda _checked=False, value=name: self.recreate_saved_graph(value)
            )
            delete = add_menu_entry(delete_menu, f"{name}…")
            delete.triggered.connect(
                lambda _checked=False, value=name: self.delete_saved_graph(value)
            )
        menu.addSeparator()
        menu.addMenu(delete_menu)

    # ----------------------------------------------------------- duplicate
    def _graph_to_duplicate(self) -> StackDisplayWindow | SavedProfileWindow | None:
        """The window Window > Duplicate Graph copies: the front one, if it is
        of a dataset (as for Window Title…, behind the Data Browser and the
        panels the last one)."""
        window = self._window_to_title()
        if not isinstance(window, (StackDisplayWindow, SavedProfileWindow)):
            return None
        item = self.experiment.get(window.item_id)
        return window if item is not None and item.kind != "backup" else None

    def _why_no_duplicate_graph(self) -> str:
        window = self._window_to_title()
        if self._is_live_graph(window) or isinstance(window, LineSliceWindow):
            return "This graph has no dataset yet: save the profile first, then duplicate its graph."
        if isinstance(window, StackDisplayWindow):
            return "A backup cannot be duplicated: duplicate the graph of its image."
        return "Duplicate Graph needs an image or the graph of a saved profile in front."

    def duplicate_graph(self) -> StackDisplayWindow | SavedProfileWindow | None:
        """Copy the datasets the front graph shows, as Data Browser > Duplicate
        does, and show the copies in a window that looks as the front one."""
        source = self._graph_to_duplicate()
        if source is None:
            return None
        image, item = isinstance(source, StackDisplayWindow), self.experiment.get(source.item_id)
        if image:
            state, ids = self._layout_window_state(source), [item.item_id]
        else:
            state = {
                **self._figure_whole_look(source), "graph_look": source.graph_look.state(options=True),
                "geometry": self._geometry_text(source), **title_state(source),
            }
            ids = list(dict.fromkeys(one["item_id"] for one in state["curves"]))
        copies = self.make_experiment_copies(ids)
        copy = copies.get(item.item_id)
        if copy is None:
            return None
        state = with_new_ids(state, {item_id: copied.item_id for item_id, copied in copies.items()})
        if image:
            self.set_item_chunk(copy.item_id, item.current_chunk)
            window = self.display_experiment_item(copy.item_id)
            self._restore_image_window_state(window, state)
            self._restore_window_drawing(window, state)
        else:
            window = self.display_saved_profile(copy)
            restore_title(window, state)
            self._restore_geometry_text(window, state["geometry"])
            window._profile_legend_default = source._profile_legend_default
            self._put_graph_look(window, state)
            self._refresh_1d_operations_target(window)
        place_over(window, source)
        self._bring_window_to_front(window)
        self.notify(
            f"Duplicated {item.name} as {copy.name}."
            if len(copies) == 1 else f"Duplicated the graph with copies of its {len(copies)} datasets."
        )
        return window

    # ---------------------------------------------------------------- save
    def _graph_target(self) -> StackDisplayWindow | None:
        """The image window Window > Save Graph… saves: the active one."""
        window = self._active_stack_display_window
        if window is None or sip.isdeleted(window):
            return None
        item = self.experiment.get(str(window.item_id))
        if item is None or item.stack is None:
            return None
        return window

    def save_graph(self, window: StackDisplayWindow | None = None) -> dict | None:
        """Keep an image window (the active one by default) as a saved
        graph: ask for its name, then keep its recipe with the experiment,
        in place of a graph of that name (the dialog asked). The saved
        record, or None when nothing was saved."""
        if window is None:
            window = self._graph_target()
            if window is None:
                QMessageBox.information(
                    self,
                    "No active image",
                    "Activate a displayed image window first.",
                )
                return None
        item = self.experiment.get(str(window.item_id))
        if item is None or item.stack is None:
            return None
        taken = [record["name"] for record in graphs.graph_records(self.experiment.metadata)]
        name = graphs.ask_graph_name(window, taken, item.name)
        if name is None:
            return None
        record = {
            "version": graphs.GRAPH_RECORD_VERSION,
            "name": graphs.clean_name(name),
            "item_id": item.item_id,
            "dataset_name": item.name,
            "saved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **self._image_window_state(window),
            # What the view and the drawing are in, should the dataset be
            # calibrated later.
            "axes": _saved_axes(item.stack),
            "axis_units": xy_units(item.stack),
            "moves": moves_of(item.stack.data_array.attrs),
            # Its layer, should others be removed or inserted.
            "layers": layers_record(item.stack, item.name),
            "scales": scales_of(item.full_stack),
            # The window's drawing: the image's, or the window's own when it
            # draws apart (the saved profiles keep their marks).
            "drawing": window.drawing_records(),
        }
        if item.is_4d:
            record["chunk"] = int(item.current_chunk)
            record["chunks"] = chunks_record(item.full_stack)
        try:
            # A name in use: the dialog asked before replacing that graph.
            graphs.add_graph(self.experiment.metadata, record, replace=True)
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot save graph", str(exc))
            return None
        # (The menus list it when they open next.)
        self._mark_experiment_dirty("saved_graphs")
        self.notify(f"Saved graph {record['name']}: Window > Saved Graphs recreates it.")
        return record

    # ------------------------------------------------------------ recreate
    def recreate_saved_graph(self, name: str) -> StackDisplayWindow | None:
        """Open a new window of the saved graph's dataset as it was saved.
        Beside a window that shows the image's drawing, the new window draws
        apart, with the saved drawing as its own. Otherwise it shows the
        image's drawing, so when that changed since, the user chooses: the
        saved drawing back (one undo step in the new window), the drawing as
        it is, or nothing."""
        record = graphs.find_graph(self.experiment.metadata, name)
        if record is None:
            return None
        name = graphs.clean_name(record["name"])
        item = self.experiment.get(str(record["item_id"]))
        if item is None or item.stack is None:
            QMessageBox.information(
                self,
                "Saved graph",
                f"The dataset of {name}, {record.get('dataset_name', '')}, "
                "is no longer in this experiment.",
            )
            return None
        drawing = [
            existing for existing in normalize_records(record.get("drawing"))
            if existing.get("kind") != PROFILE_KIND
        ]
        record, drawing, gone = self._graph_on_layers_now(record, drawing, item)
        record, drawing, left_out = _without_lost_places(record, drawing, item.stack)
        if left_out:
            gone += f" Its image was turned or flipped since. Left out: {left_out}."
        change = _axes_changed_since(record, item.stack)
        if change is not None:
            record, drawing = self._graph_on_new_axes(record, drawing, xy_units(item.stack), *change)
        apart = any(
            other.shows_image_drawing
            for other in self._stack_displays_for_item(item.item_id)
        )
        put_back = False
        if not apart and not _same_drawing(
            drawing, saved_records(item.stack.data_array.attrs), _rounding(item.stack)
        ):
            choice = graphs.ask_drawing_choice(self, name, item.name)
            if choice is None:
                return None
            put_back = choice == "put_back"
        if item.is_4d and "chunk" in record:
            self.set_item_chunk(
                item.item_id,
                _whole_number(record["chunk"], item.current_chunk),
            )
        window = self.display_experiment_item(item.item_id)
        if window is None:
            return None
        record, lost = _with_all_for_a_lost_place(record, window)
        if lost:
            gone += " The place it showed is not on the image any more, so all of it is shown."
        self._restore_image_window_state(window, record)
        if apart:
            window.use_own_drawing(drawing)
        elif put_back:
            layer = window.viewer.drawing_layer
            marks = [
                existing for existing in layer.records()
                if existing.get("kind") == PROFILE_KIND
            ]
            layer.replace_records(marks + drawing)
        self.notify(f"Recreated {name}.{gone}")
        return window

    @staticmethod
    def _graph_on_layers_now(record: dict, drawing: list[dict], item) -> tuple[dict, list[dict], str]:
        """The record and the drawing of a saved graph with its layer, its
        chunk and the layers of its marks numbered as they are now, and what
        to say when the layer (chunk) it showed is gone: a graph saved at
        708 eV showed 710.5 eV after five layers before it were removed. All
        in the units the dataset has now."""
        gone, stack = "", item.stack
        record, drawing = _on_scales_since(record, drawing, item.full_stack)
        layers, chunks = record.get("layers"), record.get("chunks")
        layer, chunk = _whole_number(record.get("layer"), -1), _whole_number(record.get("chunk"), -1)
        words = {"layer": "layer", "chunk": "chunk"}
        swapped = "chunk" in record and swapped_since(layers, chunks, stack)
        if swapped:
            # Its image is layer c of chunk l now. (Layers get other names then.)
            layer, chunk, words = chunk, layer, {"layer": "chunk", "chunk": "layer"}
            layers, chunks = chunks, {key: value for key, value in layers.items() if key != "names"}
        number, there = place_now(layers, stack, "z", layer)
        if not there:
            gone += f" Its {words['layer']} is no longer in {item.name}: the nearest one is shown."
        record = {**record, "layer": max(number, 0)}
        if "chunk" in record:
            if item.is_4d:
                number, there = place_now(chunks, item.full_stack, "t", chunk)
            else:
                number, there = 0, not chunk_taken_out(chunks, stack, chunk)
            if not there:
                gone += f" Its {words['chunk']} is no longer in {item.name}: the nearest one is shown."
            if number >= 0:
                record["chunk"] = number
        kept = []
        for existing in drawing:
            layer = _whole_number(existing.get("layer"), -1)
            if layer >= 0:
                layer, there = (-1, False) if swapped else place_now(layers, stack, "z", layer)
                if not there:
                    continue  # the mark went with its layer
                existing = {**existing, "layer": layer}
            kept.append(existing)
        lay = record.get("directions")  # of a map that may have been turned since
        if isinstance(lay, (list, tuple)):
            kept = wheels_along(kept, tuple(lay), fitted_directions(stack), whole=is_direction_map(stack))
        return record, kept, gone

    @staticmethod
    def _graph_on_new_axes(record: dict, drawing: list[dict], units, old_xy, new_xy):
        """The record and the drawing of a saved graph with the view and what
        is drawn on the same pixels, as open windows keep them. ``units``: the
        new ones of x and y."""
        kept = record.get("axis_units")
        old_units = [str(unit) for unit in kept] if isinstance(kept, (list, tuple)) and len(kept) == 2 else None
        moved = rescaled_drawing(with_drawing({}, drawing, mark_units(*units)), old_xy, new_xy, units, old_units)
        if moved is not None:
            drawing = saved_records(moved)
        maps = [coordinate_map(old, new) for old, new in zip(old_xy, new_xy)]
        try:
            view = [
                sorted(to_new(float(end)) for end in ends)
                for to_new, ends in zip(maps, record["view_range"], strict=True)
            ]
        except (KeyError, TypeError, ValueError):  # no view, or an axis not followed
            return record, drawing
        return {**record, "view_range": view}, drawing

    # -------------------------------------------------------------- delete
    def delete_saved_graph(self, name: str) -> bool:
        """Forget a saved graph, after asking."""
        record = graphs.find_graph(self.experiment.metadata, name)
        if record is None:
            return False
        name = graphs.clean_name(record["name"])
        answer = QMessageBox.question(
            self,
            "Delete saved graph",
            f"Delete the saved graph {name}? Its windows stay open; Window > "
            "Saved Graphs no longer lists it.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return False
        # Not the menus now: this runs from an entry of the Delete menu,
        # which they would delete. They are rebuilt when they open.
        graphs.remove_graph(self.experiment.metadata, name)
        self._mark_experiment_dirty("saved_graphs")
        self.notify(f"Deleted the saved graph {name}.")
        return True
