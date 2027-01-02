"""The Data Browser's side of the drawing layer: the floating drawing tools
(⌘T) and the image window or graph they work on, keeping a drawing and its marks in
the dataset's metadata, and the marks of an image's saved profiles. MainWindow
takes these methods from :class:`DrawingMixin`; the layer itself is
:mod:`pyathina.drawing`, the tools :mod:`pyathina.drawing_palette`."""

from __future__ import annotations

import weakref

from PyQt6 import sip
from PyQt6.QtCore import QThread, QTimer
from PyQt6.QtWidgets import QMessageBox

from pyathina.analysis import ANALYSIS_ANNOTATION_KEY, get_analysis_metadata, mark_has_place
from pyathina.data_browser_menu import show_shortcut_hint
from pyathina.drawing import PROFILE_KIND, PROFILE_STYLE, DrawingLayer, normalize_style, with_drawing
from pyathina.drawing_palette import DrawingPalette
from pyathina.experiment import ExperimentItem
from pyathina.graph_look import GraphLook
from pyathina.measurement_marks import mark_units
from pyathina.window_placement import place_beside
from pyathina.shortcut_cheatsheet import native_shortcut_text
from pyathina.stack_display import StackDisplayWindow


class DrawingMixin:
    """The drawing-layer methods of MainWindow (``self`` is the main
    window)."""

    def _init_drawing_tools(self) -> None:
        # One floating drawing-tools panel; it works on the active window.
        self.drawing_palette: DrawingPalette | None = None
        # The graph that came to the front last; None once an image did.
        self._graph_in_front: weakref.ref | None = None

    # ------------------------------------------------------ drawing tools
    def _drawing_layer_of(self, window) -> DrawingLayer | None:
        """What is drawn on in a window: an image, unless it shows a protected
        backup, or a graph (of all saved profiles, the one shown)."""
        if window is None or sip.isdeleted(window):  # closed meanwhile
            return None
        if hasattr(window, "graph_look"):
            look = window.graph_look
            return look.drawing if look is not None else None
        item = self.experiment.get(str(window.item_id))
        if item is None or item.kind == "backup" or item.stack is None:
            return None
        return window.viewer.drawing_layer

    def _drawing_target(self):
        """The window the drawing tools work on: the graph or the image window
        that was in front last."""
        graph = self._graph_in_front() if self._graph_in_front is not None else None
        window = graph if graph is not None else self._active_stack_display_window
        return window if self._drawing_layer_of(window) is not None else None

    # ------------------------------------- Graph > Axes…, Curves…, Text…, Legend
    def _look_in_front(self):
        """How the axes are drawn of the graph or image in front (as for Window
        Title…, behind the Data Browser and the panels the last one); None
        where there is none. In a figure page, and in a tool with graphs of its
        own, a double-click says which of them is meant."""
        window = self._window_to_title()
        return window.viewer.look if isinstance(window, StackDisplayWindow) else getattr(window, "graph_look", None)

    def open_graph_axes(self) -> None:
        look = self._look_in_front()
        if look is not None:
            look.open_dialog()

    def open_graph_curves(self) -> None:
        if hasattr(window := self._window_to_title(), "show_curves_dialog"):
            window.show_curves_dialog()

    def open_graph_text(self) -> None:
        look = self._look_in_front()
        if look is not None:
            look.open_text_dialog()

    def _console_axis_labels(self, axis: str | None, labels: str) -> list[str]:
        """Igor's ModifyGraph noLabel, for the graph or image in front."""
        if QThread.currentThread() is not self.thread():
            raise RuntimeError("The axes of a graph need the athina window's thread.")
        look = self._look_in_front()
        if look is None:
            return []
        for name in look.axes if axis is None else [axis] if axis in look.axes else []:
            look.set(name, "labels", labels)
        return list(look.axes)

    def _has_legend_to_show(self) -> bool:
        """Images and plane profiles have none, nor a graph without names."""
        return bool(getattr(self._look_in_front(), "rows", ()))

    def _legend_is_shown(self) -> bool:
        return self._has_legend_to_show() and self._look_in_front().has_legend()

    def toggle_graph_legend(self) -> None:
        if self._has_legend_to_show():
            look = self._look_in_front()
            look.set_legend(not look.has_legend())

    def _note_drawing_window(self, window) -> None:
        """An image window or a graph came to the front."""
        if hasattr(window, "graph_look"):
            self._graph_in_front = weakref.ref(window)
            self._retarget_drawing_palette()
        elif hasattr(window, "item_id"):  # (an image is active in a moment)
            self._graph_in_front = None

    def _forget_drawing_window(self, window) -> None:
        """A graph was closed, or a space hides it."""
        if self._graph_in_front is not None and self._graph_in_front() is window:
            self._graph_in_front = None
            self._retarget_drawing_palette()

    def _offer_in_graph_menu(self, look) -> None:
        """What the right-click menu of a graph has of the main window."""
        if isinstance(look, GraphLook):  # (not the image of a plane profile)
            look.add_to_menu("Export Profiles…", lambda: self.export_profiles(window=look.window))
        self._offer_scaling(look)
        self._offer_drawing_tools(look)

    def _offer_drawing_tools(self, look) -> None:
        """Drawing tools in the right-click menu of a graph."""
        look.add_to_menu(
            "Drawing tools", lambda: self.toggle_drawing_tools(look.window),
            lambda action: self._update_drawing_tools_action(action, look.window),
        )
        look.add_to_menu(
            "Clear drawings", lambda: self.clear_drawings(look.window),
            lambda action: self._update_clear_drawings_action(action, look.window),
        )

    def _drawing_tools_open_on(self, window) -> bool:
        palette = self.drawing_palette
        return bool(
            palette is not None
            and palette.isVisible()
            and palette.layer is not None
            and palette.layer is self._drawing_layer_of(window)
        )

    def toggle_drawing_tools(self, window=None) -> None:
        """Show or hide the drawing tools (⌘T): text, arrows and shapes on the
        image window or graph in front, scale bars and color wheels on images,
        or on ``window`` (its right-click menu). While open they follow the
        window in front."""
        palette = self.drawing_palette
        if window is None:
            if palette is not None and palette.isVisible():
                palette.close()
                return
            window = self._drawing_target()
        elif self._drawing_tools_open_on(window):
            palette.close()
            return
        elif self._drawing_layer_of(window) is None:
            QMessageBox.information(
                self,
                "Backup is protected",
                "Make a copy of regular data to draw on it.",
            )
            return
        self._open_drawing_tools(window)

    def _open_drawing_tools(self, target) -> None:
        palette = self.drawing_palette
        if palette is None:
            palette = DrawingPalette(self)
            self.drawing_palette = palette
        self._draw_on(target)
        if not palette.isVisible():
            palette.adjustSize()
            place_beside(palette, target if target is not None else self)
        palette.show()
        palette.raise_()
        if target is not None:
            place = "graph" if palette.layer.on_graph else "image"
            self.statusBar().showMessage(
                f"Drawing tools: pick a tool and draw on the {place}. "
                f"Done gives the mouse back to the {place}."
            )

    def _draw_on(self, target) -> None:
        self.drawing_palette.set_layer(
            self._drawing_layer_of(target),
            target.windowTitle() if target is not None else "",
        )

    def _retarget_drawing_palette(self) -> None:
        """While open, the drawing tools follow the window in front."""
        palette = self.drawing_palette
        if palette is not None and palette.isVisible():
            self._draw_on(self._drawing_target())

    def _update_drawing_tools_action(self, action, window) -> None:
        """The Drawing tools item of a window's menu: checked while open there."""
        action.setCheckable(True)
        action.setChecked(self._drawing_tools_open_on(window))
        show_shortcut_hint(
            action,
            self._effective_command_shortcuts().get("drawing_tools", ""),
        )

    def clear_drawings(self, window) -> None:
        """Clear all of the drawing tools, without opening them (the
        right-click menu of an image or a graph)."""
        layer = self._drawing_layer_of(window)
        if layer is not None and layer.clear_all():
            tools = self._effective_command_shortcuts().get("drawing_tools", "")
            self.statusBar().showMessage(
                f"Cleared the drawings on {window.windowTitle()}. To bring them back: "
                f"Drawing tools{f' ({native_shortcut_text(tools)})' if tools else ''}, "
                f"then {native_shortcut_text('Ctrl+Z')}."
            )

    def _update_clear_drawings_action(self, action, window) -> None:
        layer = self._drawing_layer_of(window)
        action.setEnabled(layer is not None and bool(layer.shown_items()))

    def edit_measurement_marks(self, window: StackDisplayWindow) -> None:
        """Edit… (Image measurements): marks are drawing objects, so it opens
        the drawing tools on the image with the selection tool, where marks
        move, relabel (double-click), restyle and delete."""
        self._graph_in_front = None
        self._open_drawing_tools(window)
        self.drawing_palette.layer.set_tool("select")

    @staticmethod
    def _replace_item_attrs(item: ExperimentItem, attrs: dict) -> None:
        """Make ``attrs`` the dataset's metadata, changing its dictionary in
        place: the chunk view of a 4D dataset shares the 4D dataset's own
        (a new dictionary would stay with the view and be lost)."""
        targets = [item.stack.data_array.attrs]
        full = item.full_stack
        if full is not None and full.data_array.attrs is not targets[0]:
            targets.append(full.data_array.attrs)
        for target in targets:
            target.clear()
            target.update(attrs)

    def _save_drawing_state(self, item_id: str, records, window=None) -> None:
        """Keep the drawing in the dataset's metadata: the objects under the
        drawing key, the measurement marks under theirs; the saved profiles'
        marks with the saved profiles. The dataset's other windows show the
        change. A ``window`` that draws apart (a second window of the image)
        keeps its own drawing; only its saved profiles' marks are the
        image's."""
        item = self.experiment.get(str(item_id))
        if item is None or item.stack is None or not isinstance(records, list):
            return
        self._store_profile_marks(item.item_id, records)
        if window is not None and not window.shows_image_drawing:
            for other in self._stack_displays_for_item(item.item_id):
                if other is not window:
                    other.load_drawing()  # the saved profiles' marks
            # Kept with the experiment's layout of its windows.
            self._mark_experiment_layout_dirty("layout:window drawing")
            return
        records = [
            record for record in records
            if not (isinstance(record, dict) and record.get("kind") == PROFILE_KIND)
        ]
        stack = item.stack
        attrs = with_drawing(
            stack.data_array.attrs,
            records,
            mark_units(stack.axis_units("x"), stack.axis_units("y")),
        )
        self._replace_item_attrs(item, attrs)
        self.experiment.touch(item.item_id)
        for window in self._stack_displays_for_item(item.item_id):
            window.load_drawing()
        self._schedule_drawing_preview()
        self._schedule_modified_marker()

    def _schedule_drawing_preview(self) -> None:
        """The Data Browser's preview and metadata, and an open metadata
        window, show a drawing change once the edits pause: a drag or a held
        arrow key sends many, and the browser keeps its selection."""
        timer = getattr(self, "_drawing_preview_timer", None)
        if timer is None:
            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.setInterval(150)
            timer.timeout.connect(self._refresh_browser_preview)
            timer.timeout.connect(self._sync_metadata_windows)
            self._drawing_preview_timer = timer
        timer.start()

    def _stored_mark(
        self, item: ExperimentItem | None, source_item_id: str
    ) -> tuple[dict, dict] | None:
        """A saved profile's metadata and annotation as kept (only read
        them), when it is a saved profile of this image with a mark. A backup
        has none: its copy lay over the mark, and stayed when that was
        hidden."""
        if item is None or item.kind == "backup":
            return None
        metadata = self._stored_analysis_metadata(item)
        if metadata is None:
            return None
        source = metadata.get("source")
        annotation = metadata.get(ANALYSIS_ANNOTATION_KEY)
        if (
            isinstance(source, dict)
            and str(source.get("item_id", "")) == str(source_item_id)
            and isinstance(annotation, dict)
            and isinstance(metadata.get("geometry"), dict)
        ):
            return metadata, annotation
        return None

    def _profile_mark_specs(self, source_item_id: str) -> list[dict]:
        """The marks of an image's saved profiles, for its windows to draw
        (StackDisplayWindow.profile_marks): where each was measured, its
        label, style and whether it shows, as the saved profile keeps them.
        Without those measured before the image's pixels moved."""
        specs = []
        image = self.experiment.get(str(source_item_id))
        for item in self.experiment.items():
            resolved = self._stored_mark(item, source_item_id)
            if resolved is None:
                continue
            metadata, annotation = resolved
            if image is not None and not mark_has_place(annotation, image.metadata):
                continue
            default = self._analysis_tag(
                metadata, str(annotation.get("label", item.name))
            )
            style = annotation.get("style")
            specs.append({
                "mark_id": f"{PROFILE_KIND}-{item.item_id}",
                "geometry": metadata["geometry"],
                "source": item.item_id,
                "text": str(annotation.get("text") or default),
                "default_text": default,
                "style": {
                    **(style if isinstance(style, dict) else {}),
                    "line_color": str(annotation.get("color", "#000000")),
                },
                "hidden": not bool(annotation.get("shown", False)),
            })
        return specs

    def _store_profile_marks(self, source_item_id: str, records: list) -> None:
        """Keep what was done to saved profiles' marks on an image's drawing
        layer with the saved profiles: hidden or shown, color, style and
        label. A saved profile whose mark the window did not have yet is
        left as it is."""
        changed = False
        for record in records:
            if not (isinstance(record, dict) and record.get("kind") == PROFILE_KIND):
                continue
            item = self.experiment.get(str(record.get("source", "")))
            stored = self._stored_mark(item, source_item_id)
            if stored is None:
                continue
            before = stored[1]
            style = normalize_style(record.get("style"), PROFILE_STYLE)
            annotation = {
                key: value for key, value in before.items()
                if key not in ("style", "text")
            }
            annotation["color"] = style["line_color"]
            annotation["shown"] = not bool(record.get("hidden", False))
            changes = {
                key: value for key, value in style.items()
                if key != "line_color" and value != PROFILE_STYLE[key]
            }
            if changes:
                annotation["style"] = changes
            text = str(record.get("text", "")).strip()
            if text and text != str(record.get("default_text", "")):
                annotation["text"] = text
            if annotation == before:
                continue
            changed = True
            metadata = get_analysis_metadata(item)
            metadata[ANALYSIS_ANNOTATION_KEY] = annotation
            self._store_analysis_metadata(item, metadata)
            if annotation["shown"] != bool(before.get("shown", False)):
                self._sync_source_buttons(item.item_id, annotation["shown"])
            if annotation["color"] != before.get("color"):
                self._recolor_saved_profile(item, annotation["color"])
        if changed:
            self._mark_experiment_dirty("profile_marks")
