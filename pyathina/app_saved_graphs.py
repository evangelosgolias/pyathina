"""Saved graphs: Profiles > Save Graph… and the save button of image windows
keep a window under a name; Profiles > Saved Graphs recreates it as it was, as
Igor's window recreation macros do; Delete forgets one. The list lives in
the experiment's metadata (:mod:`pyathina.saved_graphs`), so it is saved
with the experiment. Also the state of an image window as an experiment's
layout keeps it. MainWindow takes these methods from
:class:`SavedGraphsMixin`.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING

from PyQt6 import sip
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import QMenu, QMessageBox

from pyathina import saved_graphs as graphs
from pyathina.drawing import PROFILE_KIND, normalize_records, saved_records
from pyathina.ui_features import add_menu_entry
from pyathina.window_titles import restore_title, title_state

if TYPE_CHECKING:
    from pyathina.workspace import StackDisplayWindow


def _whole_number(value, default: int) -> int:
    """A layer or chunk read back from a file: a whole number, else the
    default."""
    if isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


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
        }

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
        self._restore_plot_range(window.viewer.plot, state)
        display_state = state.get("display_state", {})
        window.restore_display_state(
            display_state if isinstance(display_state, dict) else {}
        )
        arrow_map = state.get("arrow_map")
        if isinstance(arrow_map, dict) and hasattr(self, "_apply_arrow_map"):
            from pyathina.arrow_map import ArrowMapSettings

            self._apply_arrow_map(window, ArrowMapSettings.from_dict(arrow_map))
        elif getattr(window, "arrow_map_settings", None):
            window.clear_arrow_map()

    # ------------------------------------------------------------ the menu
    def _create_saved_graphs_menu(self, parent_menu) -> None:
        """Profiles > Saved Graphs: the saved graphs by name, each with its
        dataset, then Delete ▸ (or None)."""
        # No role: on the Mac nothing here moves to the application menu.
        self.saved_graphs_menu = QMenu("Saved Graphs", parent_menu)
        self.saved_graphs_menu.menuAction().setMenuRole(QAction.MenuRole.NoRole)
        parent_menu.addMenu(self.saved_graphs_menu)
        self.saved_graphs_delete_menu = QMenu("Delete", self.saved_graphs_menu)
        self.saved_graphs_delete_menu.menuAction().setMenuRole(QAction.MenuRole.NoRole)
        self.saved_graphs_menu.aboutToShow.connect(self._refresh_saved_graphs_menu)
        self._refresh_saved_graphs_menu()

    def _refresh_saved_graphs_menu(self) -> None:
        menu = getattr(self, "saved_graphs_menu", None)
        if menu is None:
            return
        menu.clear()
        delete_menu = self.saved_graphs_delete_menu
        delete_menu.clear()
        records = graphs.graph_records(self.experiment.metadata)
        if not records:
            add_menu_entry(menu, "None").setEnabled(False)
            return
        for record in records:
            name = graphs.clean_name(record["name"])
            item = self.experiment.get(str(record["item_id"]))
            available = item is not None and item.stack is not None
            dataset = item.name if available else "dataset removed"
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

    # ---------------------------------------------------------------- save
    def _graph_target(self) -> StackDisplayWindow | None:
        """The image window Profiles > Save Graph… saves: the active one."""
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
            # The window's drawing: the image's, or the window's own when it
            # draws apart (the saved profiles keep their marks).
            "drawing": window.drawing_records(),
        }
        if item.is_4d:
            record["chunk"] = int(item.current_chunk)
        try:
            # A name in use: the dialog asked before replacing that graph.
            graphs.add_graph(self.experiment.metadata, record, replace=True)
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot save graph", str(exc))
            return None
        # (The menus list it when they open next.)
        self._mark_experiment_dirty("saved_graphs")
        self.notify(f"Saved graph {record['name']}: Profiles > Saved Graphs recreates it.")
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
        apart = any(
            other.shows_image_drawing
            for other in self._stack_displays_for_item(item.item_id)
        )
        put_back = False
        if not apart and drawing != saved_records(item.stack.data_array.attrs):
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
        self.notify(f"Recreated {name}.")
        return window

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
            f"Delete the saved graph {name}? Its windows stay open; Profiles > "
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
