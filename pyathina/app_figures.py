"""Graph > New Figure and Graph > Figures: pages with panels (a), (b) … for a
paper, which follow the windows they were made from (:mod:`pyathina.figure_window`).

This part reads how a window looks (colors, levels, zoom, drawing, curves), as
plain values that the experiment keeps for each panel; makes the same picture
again from them, also when the window is closed, in a window that is never
shown; and keeps the list of figures (:meth:`pyathina.experiment.Experiment.figures`).
``figures_changed`` of the main window tells whoever lists them.
MainWindow takes these methods from :class:`FiguresMixin`.
"""

from __future__ import annotations

import math
import re
import weakref
from dataclasses import replace
from pathlib import Path

import numpy as np
from PyQt6 import sip
from PyQt6.QtCore import QRectF
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import QMenu, QMessageBox

from pyathina import band_sharpen, command_search, complex_data, journals
from pyathina import saved_graphs as graphs
from pyathina.analysis import get_analysis_metadata, moves_of
from pyathina.app_saved_graphs import (
    _axes_changed_since,
    _on_scales_since,
    _on_image,
    _rect_of,
    _saved_axes,
    _shows_all,
    _whole_number,
    _whole_of,
    _with_all_for_a_lost_place,
    _without_lost_places,
)
from pyathina.arrow_map import ArrowMapSettings
from pyathina.console_lines import calculates_nothing
from pyathina.direction_maps import calculation_of, maps_lie_alike
from pyathina.curve_drawing import error_places
from pyathina.drawing import PROFILE_KIND, normalize_records, saved_records
from pyathina.experiment import Experiment, ExperimentFigure, ExperimentItem, with_new_ids
from pyathina.figure_page import MOST_AT_START, Page, Panel
from pyathina.figure_panels import Curve, GraphPanel, ImagePanel, range_texts
from pyathina.figure_window import FigureContext, FigureWindow, OpenWindow, ask_figure_name
from pyathina.formatting import attrs_unit, in_units, same_unit
from pyathina.graph_axis import taken, usual_title
from pyathina.graph_look import GraphLook, end_typing_over, look_state
from pyathina.layer_places import chunks_record, layers_record, scales_of
from pyathina.info_cursor import log_axes
from pyathina.measurement_marks import xy_units
from pyathina.models import format_axis_value
from pyathina.plot_options import names_of_options
from pyathina.profile_style import ProfileCurveStyle
from pyathina.profileviewer import SavedProfileWindow
from pyathina.repeat_processing import history
from pyathina.source_files import source_data_paths
from pyathina.spectrum_sets import quantity_known
from pyathina.stack_display import StackDisplayWindow
from pyathina.ui_features import UserCommand, add_menu_entry
from pyathina.window_placement import place_beside

GRAPH_FIGURES = "Graph > Figures"
# Log axes, and what Show as makes of the curves of a graph, by pyqtgraph's boxes.
_GRAPH_OPTIONS = (
    "logXCheck", "logYCheck", "fftCheck", "derivativeCheck", "phasemapCheck", "subtractMeanCheck",
    "averageGroup",
)
_ASYMMETRIES = frozenset({
    "xmcd", "interactive_xmcd", "two_layer_xmcd", "split_stack_xmcd", "random_sample_xmcd", "xmcd_combinations",
})
_OPTICAL_DENSITIES = frozenset({"optical_density", "stxm_od"})
# What an image goes through without its values becoming another quantity.
_SAME_QUANTITY = frozenset({
    "remove_background", "remove_background_by_flattening", "robust_pca_background_extraction", "centre_histogram",
    "edit_data", "equal_lateral_dimensions", "partition_region", "partition_layer", "partition_wave", "slice",
    "energy_calibration", "xps_background_subtraction", "split_chunks", "remove_chunks", "swap_z_and_t", "tz_map",
    "mean_of_chunks", "apply_shift", "apply_warp", "sum_of_chunks", "sequential_array_split", "rgb_to_grayscale", "import",
    "average_stack", "average_delete_stack", "apply_image_filter", "fft_filtering", "drift_correction",
    "linear_drift_correction", "global_reference_drift", "manual_drift_image", "manual_click_drift",
    "manual_cascade_drift", "apply_saved_drift_corrections", "rotate_image", "rotate_image_from_metadata",
    "rotate_axes", "flip_stack", "extract_images", "extract_image_to_folder", "remove_images", "save_layer",
    "image_binning", "image_resampling", "save_current_view", "set_dataset_scaling", "set_value_units", "convert_angles_to_k",
    "unpack_to_source", "extract_chunks", "combine_stacks", "make_stack",
    "stitch_images",
})
# These say themselves what they made; any other operation may have left the
# name of what it started from.
_SAYS_WHAT_IT_MADE = frozenset({
    "normalise_by_image", "normalise_by_line", "normalise_by_stack", "element_map", "reference_fit", "peak_fit_maps",
    "xmcd_moment_maps", "moment_pixel_fit", "xmld_map_fit", "xmld_pixel_fit", "domain_segmentation", "stxm_od",
    "stxm_map", "magnetization_map",
})


def plain(value):
    """A look as the experiment file gives it back: numbers, texts, lists."""
    if isinstance(value, dict):
        return {str(key): plain(one) for key, one in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(one) for one in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value.item() if isinstance(value, np.generic) else value


def _named(text: str, unit: str = "") -> str:
    """A quantity as an axis title has it: "Normalised intensity"."""
    text = " ".join(str(text or "").split())
    first = text.partition(" ")[0]
    if len(first) > 2 and first.isalpha() and first.islower():
        text = text[0].upper() + text[1:]
    unit = {"deg": "°", "degree": "°", "degrees": "°", "index": "", "boolean": ""}.get(unit.strip(), unit.strip())
    return f"{text} ({unit})" if text and unit else text


def quantity_of(item: ExperimentItem, stack) -> str:
    """What the values of an image are, for its color bar: what the last
    operation made that gave them another meaning, or else what the data say;
    "" when nothing tells. (The derivative of an intensity still has the name
    "Intensity" in its data.)"""
    for record in reversed(history(stack)):
        operation = str(record.get("operation", ""))
        if operation in _SAME_QUANTITY or operation == "threshold_image" and record.get("output", "binary") != "binary":
            continue
        if operation == "console" and calculates_nothing(record):
            continue
        if record.get("apply_to") == "current_layer" and stack.n_images > 1:
            return ""  # some layers are one thing, some another
        chunks = record.get("chunks", "all")
        if item.is_4d and chunks != "all" and not (
            isinstance(chunks, (list, tuple)) and set(range(item.full_stack.n_chunks)) <= set(chunks)
        ):
            return ""  # and so are the chunks
        if operation in _ASYMMETRIES:
            return "XMLD asymmetry" if re.search("xmld", item.name, re.IGNORECASE) else "XMCD asymmetry"
        if operation in _OPTICAL_DENSITIES:
            return "Optical density"
        if operation == "second_derivative":
            return _named(band_sharpen.quantity(str(record.get("method", ""))))
        if operation in ("threshold_image", "detect_image_edges", "fft"):
            return {"threshold_image": "Mask", "detect_image_edges": "Edges", "fft": "FFT magnitude"}[operation]
        if operation in _SAYS_WHAT_IT_MADE:
            break
        return ""
    attrs = stack.data_array.attrs
    return _named(attrs.get("long_name") or attrs.get("quantity"), str(attrs.get("units") or ""))


class FiguresMixin:
    """The figure methods of MainWindow (``self`` is the main window)."""

    def _init_figures(self) -> None:
        self.figure_windows: dict[str, FigureWindow] = {}
        self._panel_windows_used: list = []  # weakrefs, the one used last at the end

    def _note_window_used(self, window) -> None:
        """Which windows were in front last: a new figure takes these."""
        if self._panel_kind(window):
            self._panel_windows_used = [
                one for one in self._panel_windows_used if one() is not None and one() is not window
            ] + [weakref.ref(window)]

    # ............................................................ the menu
    def _create_figures_menu(self, parent_menu) -> None:
        """Graph > Figures: those kept, by name, then Delete ▸ (or None)."""
        self.figures_menu = QMenu("Figures", parent_menu)
        self.figures_menu.menuAction().setMenuRole(QAction.MenuRole.NoRole)
        parent_menu.addMenu(self.figures_menu)
        self.figures_delete_menu = QMenu("Delete", self.figures_menu)
        self.figures_delete_menu.menuAction().setMenuRole(QAction.MenuRole.NoRole)
        self.figures_menu.aboutToShow.connect(self._refresh_figures_menu)
        self._refresh_figures_menu()

    def _refresh_figures_menu(self) -> None:
        menu, delete_menu = self.figures_menu, self.figures_delete_menu
        menu.clear()
        delete_menu.clear()
        figures = self.experiment.figures()
        if not figures:
            add_menu_entry(menu, "None").setEnabled(False)
            return
        for figure in figures:
            entry = add_menu_entry(menu, figure.title)
            entry.triggered.connect(lambda _on=False, key=figure.figure_id: self.open_figure(key))
            entry = add_menu_entry(delete_menu, f"{figure.title}…")
            entry.triggered.connect(lambda _on=False, key=figure.figure_id: self.delete_figure(key))
        menu.addSeparator()
        menu.addMenu(delete_menu)

    def _figure_commands(self) -> list[UserCommand]:
        """The figures for Search Commands (⌘K)."""
        return [
            UserCommand(
                f"figure:{figure.figure_id}", figure.title, lambda key=figure.figure_id: self.open_figure(key), "Graph",
                place=GRAPH_FIGURES, search=command_search.Entry((figure.title,), GRAPH_FIGURES),
            )
            for figure in self.experiment.figures()
        ]

    # ............................................................ the figures
    def new_figure(self) -> FigureWindow:
        """A page of the open image windows and graphs, at most 8, those used
        last."""
        journal, width = journals.last_choice()
        windows = [one for one in self._figure_open_windows() if one.kind and not one.window.isMinimized()]
        used = [one() for one in self._panel_windows_used]
        order = {id(window): number for number, window in enumerate(used) if window is not None}
        taken = sorted(windows, key=lambda one: -order.get(id(one.window), -1))[:MOST_AT_START]
        chosen = {id(one.window) for one in taken}
        figure = self.experiment.add_figure(record=Page(journal, width).record())
        window = self._show_figure(figure)
        window.take_windows([one.window for one in windows if id(one.window) in chosen])
        self._figures_were_changed("new figure")
        return window

    def open_figure(self, figure_id: str) -> FigureWindow | None:
        """The window of a kept figure, opened or brought to the front."""
        window = self.figure_windows.get(str(figure_id))
        if window is not None:
            window.show()  # (it may be in another Space)
            self._bring_window_to_front(window)
            return window
        figure = self.experiment.get_figure(figure_id)
        return None if figure is None else self._show_figure(figure)

    def _show_figure(self, figure: ExperimentFigure, *, geometry: str = "", settling: bool = False) -> FigureWindow:
        window = FigureWindow(figure, self._figure_context(), self)
        self.figure_windows[figure.figure_id] = window
        window.closed.connect(self._figure_window_closed)
        if geometry:
            self._restore_geometry_text(window, geometry)
        else:
            place_beside(window, self)
        window.show()
        window.raise_()
        window.activateWindow()
        window.begin(settling=settling)
        return window

    def _figure_window_closed(self, figure_id: str) -> None:
        self.figure_windows.pop(str(figure_id), None)

    def _figures_were_changed(self, reason: str) -> None:
        self._mark_experiment_dirty(reason)
        self.figures_changed.emit()

    def _keep_figure(self, figure_id: str, record: dict) -> None:
        """What a figure window shows now is what the experiment has."""
        if self.experiment.get_figure(figure_id) is not None:
            self.experiment.update_figure(figure_id, record=record)
            self._mark_experiment_dirty("figure")

    def _settle_figures(self) -> None:
        """Before saving, and before the question whether to: a graph takes
        the title or name that is being typed on it, the open figures what is
        being typed in them and what changed a moment ago."""
        end_typing_over()
        for window in list(self.figure_windows.values()):
            window.settle()

    def rename_figure(self, figure_id: str, title: str | None = None) -> str | None:
        """Give a figure another name (asked for without ``title``); the name
        it has then, None when nothing was changed."""
        figure = self.experiment.get_figure(figure_id)
        if figure is None:
            return None
        window = self.figure_windows.get(figure.figure_id)
        if title is None:
            taken = [one.title for one in self.experiment.figures() if one.figure_id != figure.figure_id]
            title = ask_figure_name(window or self, figure.title, taken)
        if title is None or not title.strip() or title == figure.title:
            return None
        title = self.experiment.update_figure(figure.figure_id, title=title).title
        if window is not None:
            window.setWindowTitle(title)
        self._figures_were_changed("rename figure")
        return title

    def delete_figure(self, figure_id: str, *, ask: bool = True) -> bool:
        """Forget a figure, after asking. The datasets and the files that were
        exported stay."""
        figure = self.experiment.get_figure(figure_id)
        if figure is None:
            return False
        if ask and QMessageBox.question(
            self,
            "Delete figure",
            f"Delete the figure {figure.title}? Its datasets stay, and so do the files you exported.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        ) != QMessageBox.StandardButton.Yes:
            return False
        window = self.figure_windows.get(figure.figure_id)
        if window is not None:
            window.close()
        self.experiment.remove_figure(figure.figure_id)
        self._figures_were_changed("delete figure")
        self.notify(f"Deleted the figure {figure.title}.")
        return True

    # ............................................. with the experiment's windows
    def _figure_layout_state(self) -> dict:
        return {
            figure_id: {"geometry": self._geometry_text(window)}
            for figure_id, window in self.figure_windows.items()
            if window.isVisible() or getattr(window, "_hidden_by_spaces_view", False)
        }

    def _restore_figure_layouts(self, states) -> None:
        """The figures that were open, after the windows they follow."""
        for figure_id, state in states.items() if isinstance(states, dict) else ():
            figure = self.experiment.get_figure(figure_id)
            if figure is not None and isinstance(state, dict) and figure_id not in self.figure_windows:
                self._show_figure(figure, geometry=str(state.get("geometry") or ""), settling=True)

    # ......................................................... what windows use
    def _figure_context(self) -> FigureContext:
        return FigureContext(
            windows=self._figure_open_windows,
            graphs=self._figure_saved_graphs,
            panel_of=self._figure_panel_of,
            panel_of_graph=self._figure_panel_of_graph,
            other_image=self._figure_other_image,
            look_of=self._figure_look,
            whole_look=self._figure_whole_look,
            window_key=lambda window: self._space_key_for_window(window) or "",
            window_named=lambda key: dict(self._space_window_entries()).get(key) if key else None,
            content_of=self._figure_content,
            stamp_of=self._figure_stamp,
            datasets_for=self._figure_datasets_for,
            name_of=lambda item_id: item.name if (item := self.experiment.get(item_id)) is not None else None,
            modified=self._figure_modified,
            about=self._figure_about,
            show_window=self._figure_show_window,
            bring_to_front=self._bring_window_to_front,
            keep=self._keep_figure,
            rename=self.rename_figure,
            source_files=self._source_data_paths,
        )

    def _panel_kind(self, window) -> str:
        """"image" or "graph" for a window that can be a panel, else ""."""
        if isinstance(window, StackDisplayWindow):
            return "image"
        return "graph" if isinstance(window, SavedProfileWindow) or self._is_live_graph(window) else ""

    def _is_live_graph(self, window) -> bool:
        """A graph drawn from an image as one works (Z, t, line, XPS)."""
        return window is not None and (
            window in (self.z_profile_window, self.t_profile_window, self.line_profile_window)
            or window in self._iter_xps_profile_windows()
        )

    def _figure_open_windows(self) -> list[OpenWindow]:
        """The open windows for the Panels list; those that cannot be panels
        yet are there too, so that nobody searches for them."""
        found: list[tuple] = []
        for _key, window in (*self._all_stack_display_entries(), *self._all_saved_profile_entries()):
            item = self.experiment.get(str(window.item_id))
            if window.isVisible() and item is not None:
                found.append((window, window.own_title or item.name, item, self._panel_kind(window)))
        live = [self.z_profile_window, self.t_profile_window, self.line_profile_window, *self._iter_xps_profile_windows()]
        found += [
            (window, window.windowTitle(), None, "graph") for window in live
            if window is not None and window.isVisible() and window._x.size and window._y.size
        ]
        others = [
            self.line_slice_window, *self.slice_viewer_windows.values(), *self.overlay_windows,
            *self.stitch_images_windows,
            *self.interactive_xmcd_windows,
            *self.peak_fit_windows, self.rgb_composite_window, *self.domain_polar_windows, self.angle_histogram_window,
            *self.saved_profile_overview_windows.values(),
        ]
        found += [
            (window, window.windowTitle(), None, "") for window in others
            if window is not None and not sip.isdeleted(window) and window.isVisible()
        ]
        names = self.experiment.list_names([item for _w, _n, item, _k in found], [name for _w, name, _i, _k in found])
        return [
            OpenWindow(
                name, window, kind, tuple(float(value) for value in window.frameGeometry().getRect()),
                saved.item_id if item is None and kind and (saved := self._saved_live_graph(window)) is not None else "",
            )
            for name, (window, _name, item, kind) in zip(names, found)
        ]

    def _figure_saved_graphs(self) -> list[tuple[str, bool]]:
        """The saved graphs by name, and whether a dataset of them is there."""
        return [
            (graphs.clean_name(record["name"]), self._graph_here(record)[0] is not None)
            for record in graphs.graph_records(self.experiment.metadata)
        ]

    def _figure_datasets_for(self, kind: str) -> list[tuple[str, str]]:
        """(name, id) of what can take the place of an image or of a curve."""
        items = [
            item for item in self.experiment.items()
            if item.kind != "backup" and (
                item.stack is not None and not item.stack.is_empty if kind == "image"
                else item.profile is not None and item.profile.ndim == 1
            )
        ]
        return list(zip(self.experiment.list_names(items), [item.item_id for item in items]))

    # .................................................... how a window looks now
    def _figure_look(self, window) -> dict | None:
        """What of a window the page shows, as plain values; None when it is
        closed. Asked several times a second."""
        if window is None or sip.isdeleted(window) or not self._keep_in_layout(window):
            return None
        return self._image_look(window) if isinstance(window, StackDisplayWindow) else self._graph_look(window)

    def _image_look(self, window: StackDisplayWindow) -> dict:
        state = self._image_window_state(window)
        for key in ("geometry", "window_title"):
            state.pop(key, None)
        view = window.viewer.plot.vb
        plot, seen = view.sceneBoundingRect(), view.viewRect().normalized()
        area = seen.intersected(window.viewer._image_rect().normalized())
        look = {
            **state,
            "drawing": window.viewer.drawing_layer.records(),
            # Lines and color wheels keep their share of the image.
            "plot": [round(plot.width(), 1), round(plot.height(), 1), window.viewer.devicePixelRatioF()],
            "area": [area.left(), area.right(), area.top(), area.bottom()],
        }
        if window.stack.chunk_info is not None:
            look["chunk"] = int(window.stack.chunk_info.index)
        if window.complex_key.mode is not None and plot.width() > 0 and plot.height() > 0:
            place = window.complex_key.pos()
            look["key_place"] = [place.x() / plot.width(), place.y() / plot.height()]
        return plain(look)

    def _graph_look(self, window) -> dict:
        plot = window.plot_widget.getPlotItem()
        view, curves = plot.getViewBox(), []
        for target in window._profile_graph_style_targets():
            if target["id"] == "main":
                item_id, visible = str(getattr(window, "item_id", "") or ""), window.curve_shown("main")
            elif target["id"].startswith("dropped:"):
                entry = window._dropped_profiles[int(target["id"].partition(":")[2])]
                item_id, visible = str(entry["item_id"]), bool(entry.get("visible", True))
            else:
                continue  # Compare's curve is of no dataset
            curves.append({"item_id": item_id, "style": target["style"], "visible": visible})
        look = {
            "view_range": [list(ends) for ends in view.viewRange()],
            "inverted": [bool(view.xInverted()), bool(view.yInverted())],
            **({"right": state} if (state := window.right_axis_state()) is not None else {}),
            "options": [name for name in _GRAPH_OPTIONS if (box := getattr(plot.ctrl, name, None)) is not None and box.isChecked()],
            "curves": curves,
        }
        if getattr(window, "is_complex", False):
            look["curve_view"] = window.curve_view
        typed = window.graph_look.state(options=True)
        if "drawing" in typed:  # its lines keep their share of the graph
            size = view.boundingRect()
            look["plot"] = [round(size.width(), 1), round(size.height(), 1)]
        if typed.get("legend_shown") is (sum(one["visible"] for one in curves) > 1):
            del typed["legend_shown"]  # the page has it so by itself
        return plain({**look, **({"graph_look": typed} if typed else {})})

    def _figure_whole_look(self, window) -> dict | None:
        """The look with what finds its place again when layers are removed, or
        the image gets another scale or size."""
        look = self._figure_look(window)
        if look is None:
            return None
        item = self.experiment.get(str(getattr(window, "item_id", "")))
        if item is None:
            return look
        if item.stack is not None:
            look.update(self._numbering_of(item))
        else:
            look["extent"] = self._extent_shown(window)
        return plain(look)

    def _extent_shown(self, window) -> list | None:
        """Of x, y and a right axis beside the left one."""
        found = [*window.extent_shown().values()]
        return found if len(found) == len(window.graph_look.axis_names()) else None

    @staticmethod
    def _numbering_of(item: ExperimentItem) -> dict:
        found = {
            "axes": _saved_axes(item.stack),
            "axis_units": xy_units(item.stack),
            "moves": moves_of(item.stack.data_array.attrs),
            "layers": layers_record(item.stack, item.name),
            "scales": scales_of(item.full_stack),
        }
        if item.is_4d:
            found["chunks"] = chunks_record(item.full_stack)
        return found

    # ....................................................... a panel of a window
    def _figure_panel_of(self, window) -> Panel | None:
        """A panel for an open window. A graph drawn live from an image is
        saved as a profile first, as its Save button does: every panel has a
        dataset, with its history."""
        frame = tuple(float(value) for value in window.frameGeometry().getRect())
        look = self._figure_whole_look(window)
        if look is None:
            return None
        if not self._is_live_graph(window):
            item = self.experiment.get(str(window.item_id))
            return Panel(self._panel_kind(window), item.item_id, item.name, look, frame=frame) if item is not None else None
        item = self._profile_of_live_graph(window)
        if item is None:
            self.notify("This graph has nothing to save yet, so it is not in the figure.", 6000)
            return None
        look["curves"][0]["item_id"] = item.item_id
        if window is self.line_profile_window and window.is_calibrated():
            # Saved in the unit its axis shows; the view is in the image's.
            # (On a log axis that is the log10, and a scale moves it.)
            scales, logs = window.drawn_scales(), log_axes(window.plot_widget.getPlotItem())
            look["view_range"] = [
                _on_scaled_axis(ends, scale, log) for ends, scale, log in zip(look["view_range"], scales, logs, strict=True)
            ]
            if "right" in look:
                look["right"]["range"] = _on_scaled_axis(look["right"]["range"], scales[1], look["right"]["log"])
            for one in look["curves"]:
                one["style"] = ProfileCurveStyle.from_dict(one["style"]).on_scaled_axes(*scales).to_dict()
            for record in look.get("graph_look", {}).get("drawing", []):
                if record["pin"] == "image":
                    record["points"] = [[value * scale for value, scale in zip(point, scales)] for point in record["points"]]
        look["extent"] = None  # (of the numbers as they are saved: at the next look)
        for typed in look.get("graph_look", {}).get("typed", {}).values():
            typed.pop("of")  # (the saved profile may name its axes otherwise)
        if window._profile_graph_comparison_entry() is not None:
            self.notify("Compare's curve is of no dataset and stays out of the figure.", 6000)
        return Panel("graph", item.item_id, item.name, look, frame=frame)

    def _saved_live_graph(self, window) -> ExperimentItem | None:
        """The saved profile with the numbers a live graph shows now, if there
        is one."""
        scale = window.x_scale() if window is self.line_profile_window and window.is_calibrated() else 1.0
        x, y = np.asarray(window._x, dtype=float) * scale, np.asarray(window._y)
        for item in reversed(self.experiment.items()):
            profile = item.profile
            if profile is not None and profile.ndim == 1 and profile.shape == y.shape and (
                np.array_equal(profile.values, y, equal_nan=True)
                and np.array_equal(np.asarray(profile.coords[profile.dims[0]].values, dtype=float), x, equal_nan=True)
            ):
                return item
        return None

    def _profile_of_live_graph(self, window) -> ExperimentItem | None:
        """The saved profile with a live graph's curve: the one there is, or a
        new one."""
        saved = self._saved_live_graph(window)
        if saved is not None:
            return saved
        before = {item.item_id for item in self.experiment.items()}
        if window is self.z_profile_window:
            self.save_z_profile()
        elif window is self.t_profile_window:
            self.save_t_profile()
        elif window is self.line_profile_window:
            self.save_line_profile()
        else:
            self.save_xps_profile(window)
        return next((item for item in self.experiment.items() if item.item_id not in before and item.profile is not None), None)

    def _figure_panel_of_graph(self, name: str) -> Panel | None:
        """A panel that shows a saved graph (Graph > Saved Graphs)."""
        record = graphs.find_graph(self.experiment.metadata, name)
        record = self._graph_here(record)[0] if record is not None else None
        if record is None:
            return None
        item = self.experiment.get(str(record["item_id"]))
        skipped = (
            "version", "name", "item_id", "dataset_name", "saved_utc", "geometry", "window_title",
            "legend_usual", "plot_options", "shows", "measure",
        )
        look = plain({key: value for key, value in record.items() if key not in skipped})
        if item.stack is None:
            return Panel("graph", item.item_id, item.name, look, graph=graphs.clean_name(record["name"]))
        size = self._size_in_geometry(record.get("geometry"))
        look["plot"] = [*size, 1.0]
        return Panel("image", item.item_id, item.name, look, graph=graphs.clean_name(record["name"]))

    @staticmethod
    def _size_in_geometry(text) -> list[float]:
        """About how large the image was in a window whose geometry was kept:
        its lines had that share of it."""
        from PyQt6.QtCore import QByteArray
        from PyQt6.QtWidgets import QWidget

        probe = QWidget()
        probe.resize(760, 720)
        try:
            probe.restoreGeometry(QByteArray.fromHex(str(text or "").encode("ascii", "ignore")))
            return [float(max(100, probe.width() - 60)), float(max(100, probe.height() - 90))]
        finally:
            probe.deleteLater()

    def _figure_other_image(self, panel: Panel, item_id: str) -> None:
        """Another image in a panel's place. All of it, where all of the old
        one was shown; else the same place, in the units of the new axes (3 µm
        of the old one were 3 nm of the new one: a single pixel)."""
        old, new, old_id = self.experiment.get(panel.item_id), self.experiment.get(item_id), panel.item_id
        panel.item_id, look = item_id, dict(panel.look)
        for name in ("layers", "chunks", "area"):  # they number and measure the old one
            look.pop(name, None)
        axes, units = look.pop("axes", None), look.pop("axis_units", None)
        # Where a profile was measured on the old one stays there.
        drawing = [record for record in normalize_records(look.get("drawing")) if record["kind"] != PROFILE_KIND]
        if new is not None and new.stack is not None and not new.stack.is_empty:
            if old is not None and old.stack is not None and not old.stack.is_empty:
                look, drawing = _on_scales_since({**look, "axes": axes, "axis_units": units}, drawing, old.full_stack)
                look, drawing, _lost = _without_lost_places(look, drawing, old.stack)
                change = _axes_changed_since(look, old.stack)
                if change is not None:
                    look, drawing = self._graph_on_new_axes(look, drawing, xy_units(old.stack), *change)
                axes, units = _saved_axes(old.stack), xy_units(old.stack)
                _typed_on(panel, moves_of(old.stack.data_array.attrs), moves_of(new.stack.data_array.attrs))
            look.update(
                axes=_saved_axes(new.stack), axis_units=xy_units(new.stack), moves=moves_of(new.stack.data_array.attrs),
                scales=scales_of(new.full_stack),
            )
            shown, before, now = _rect_of(look.get("view_range")), _whole_of(axes), _whole_of(look["axes"])
            factors = _factors(units, look["axis_units"])
            if None not in factors:
                if factors != [1.0, 1.0]:
                    look, drawing = self._graph_on_new_axes(
                        look, drawing, look["axis_units"], ([0.0, 1.0], [0.0, 1.0]), tuple([0.0, factor] for factor in factors)
                    )
                    drawing = [
                        {**record, "length": record["length"] * factors[0]} if record["kind"] == "scalebar" else record
                        for record in drawing
                    ]
            else:
                look["view_range"] = []  # nobody knows where that is: _hidden_image says so
                drawing = [record for record in drawing if record["kind"] != "scalebar"]
            if shown is None or before is not None and not _on_image(shown, before):
                look["view_range"] = None  # all of it was shown for want of the place
            elif before is not None and now is not None and _shows_all(shown, before):
                look["view_range"] = _with_same_margins(shown, before, now)
        look["drawing"] = drawing
        if new is not None and new.stack is not None and isinstance(look.get("arrow_map"), dict):
            self._arrows_on_other_image(look, old_id, new)
        panel.look = plain(look)

    def _arrows_on_other_image(self, look: dict, old_id: str, new: ExperimentItem) -> None:
        """The arrows of a panel's ``look`` that belong to the image ``old_id``,
        its own angles or those of its fit, are those of ``new`` in its place,
        with the weight map that belongs to them, as in a window of it; those
        of any other angle map stay."""
        settings = ArrowMapSettings.from_dict(look["arrow_map"])
        angle_ids, weights = self._arrow_map_choices(new)
        weighted = bool(settings.weight_item_id or look["arrow_map"].get("weight_left_out"))
        old, angle = self.experiment.get(old_id), self.experiment.get(settings.angle_item_id)
        if settings.angle_item_id == old_id:
            angle_id = new.item_id
        elif angle is not None and old is not None and self._made_with(old) and self._made_with(angle) == self._made_with(old):
            angle_id = self._usual_angle_map(new, [item_id for item_id, _label in angle_ids]) if angle_ids else ""
            found = self.experiment.get(angle_id)
            if found is None or not self._made_with(new) or self._made_with(found) != self._made_with(new):
                return
        else:
            return
        if angle_id == settings.angle_item_id:
            return
        now = replace(settings, angle_item_id=angle_id)
        start = self._map_settings(new, new, angle_id, weights)
        if self._directions_shown(settings) != self._directions_shown(now):  # axes for directions, or back
            now = replace(now, period=start.period, anticlockwise=start.anticlockwise, offset=start.offset)
            look["arrow_directions"] = self._light_directions(now)
        if weighted:
            now = replace(now, weight_item_id=start.weight_item_id)
        look["arrow_map"] = {**now.to_dict(), **({"weight_left_out": True} if weighted and not now.weight_item_id else {})}

    @staticmethod
    def _made_with(item: ExperimentItem) -> str:
        """What the maps of one XMLD fit, or of one calculation of the
        magnetization, share; "" for other data."""
        return "" if item.stack is None else calculation_of(item.stack)

    def _arrows_note(self, window: StackDisplayWindow, look: dict) -> str:
        """What is to be said of the arrows of a panel's ``look``, or ""."""
        settings = self._arrow_settings_now(look)
        if window.arrow_map_item is None:
            of = "angle map is"
            if settings.weight_item_id:
                try:
                    self._arrow_map_field(window, replace(settings, weight_item_id=""))
                    of = "weight map is"
                except ValueError:
                    pass
            return f"its arrows cannot be drawn: their {of} gone or has other pixels"
        if look["arrow_map"].get("weight_left_out"):
            return "its arrows have no weight map any more: none belongs to its angle map"
        angle, weight = self.experiment.get(settings.angle_item_id), self.experiment.get(settings.weight_item_id)
        if weight is not None and maps_lie_alike(angle.stack, weight.stack) is False:
            return "the angle map of its arrows lies turned against their weight map"
        return ""

    def _bring_figure(
        self, figure: ExperimentFigure, other: Experiment, new_ids: dict[str, str], named: dict[str, str],
    ) -> None:
        """A figure that comes along with all datasets of another experiment,
        which have ``new_ids`` here, and its saved graphs, which are ``named``
        so now."""
        record = with_new_ids(figure.record, new_ids)
        exported = record.get("exported")
        times = exported.get("modified") if isinstance(exported, dict) else None

        def modified(entry: dict, experiment: Experiment) -> str:
            look = entry.get("look")
            panel = Panel("", str(entry.get("item_id") or ""), look=look if isinstance(look, dict) else {})
            return self._figure_modified(panel, experiment)

        for entry, before in zip(_panel_entries(record), _panel_entries(figure.record)):
            entry["graph"] = named.get(graphs.name_key(str(entry.get("graph") or "")), "")
            key = str(entry.get("key") or "")
            if isinstance(times, dict) and key in times and modified(before, other) <= str(times[key]):
                times[key] = modified(entry, self.experiment)  # the copies are new, not changed since the file
        self.experiment.add_figure(
            figure.title, record, created_utc=figure.created_utc, modified_utc=figure.modified_utc
        )

    # ............................................ the picture of a panel again
    @staticmethod
    def _figure_ids(panel: Panel) -> list[str]:
        """The datasets a panel is made of."""
        ids = [panel.item_id]
        arrows = panel.look.get("arrow_map")
        if isinstance(arrows, dict):
            ids += [str(arrows.get("angle_item_id") or ""), str(arrows.get("weight_item_id") or "")]
        for one in panel.look.get("curves") or []:
            if isinstance(one, dict):
                ids.append(str(one.get("item_id") or ""))
                style = ProfileCurveStyle.from_dict(one.get("style"))
                ids += [item_id for errors in style.error_bars.along().values() for item_id in errors.used()]
        return list(dict.fromkeys(ids))

    def _figure_stamp(self, panel: Panel) -> tuple:
        """What a panel's picture depends on besides its look: another stamp,
        and it is made again."""
        stamp = []
        for item_id in self._figure_ids(panel):
            item = self.experiment.get(item_id)
            stamp.append((item_id, None, None) if item is None else (item_id, item.name, item.change_signature()))
        return tuple(stamp)

    def _figure_content(self, panel: Panel) -> ImagePanel | GraphPanel:
        """What the panel shows. LookupError, with the words to say so, when
        its dataset is gone."""
        item = self.experiment.get(panel.item_id)
        there = item is not None and (item.stack if panel.kind == "image" else item.profile) is not None
        if not there or panel.kind == "image" and item.stack.is_empty:
            raise LookupError(f"{panel.name or 'Its dataset'} is no longer here")
        panel.name = item.name
        window = self._hidden_image(panel, item) if panel.kind == "image" else self._hidden_graph(panel, item)
        try:
            notes = window.figure_notes
            if panel.kind == "image":
                look = window.viewer.look
                moves = moves_of(window.stack.data_array.attrs)
                self._put_axes_of_page(panel, look, {name: [*look.shows(name), moves] for name in look.axes})
                quantity = "" if window.is_complex else quantity_of(item, window.stack)
                if window.is_complex:
                    quantity = _named(window.shown_as_text() if window.complex_view == "phase" else complex_data.VIEW_TEXT[window.complex_view])
                content = ImagePanel(window, window.figure_look, quantity)
                content.chunk = window.figure_chunk
            else:
                content = self._graph_panel(window, item, panel)
            content.notes = notes
            panel.look["shape"] = content.shape
            return content
        finally:
            window.close()
            window.deleteLater()

    def _hidden_image(self, panel: Panel, item: ExperimentItem) -> StackDisplayWindow:
        """An image window that is never shown, as the panel's look says: its
        colors, its numbers and its place are the ones a real one has."""
        look, notes = dict(panel.look), []
        drawing = normalize_records(look.get("drawing"))
        marks = [record for record in drawing if record["kind"] == PROFILE_KIND]
        drawing = [record for record in drawing if record["kind"] != PROFILE_KIND]
        look, drawing, gone = self._graph_on_layers_now(look, drawing, item)
        if gone:
            notes.append(gone.strip().rstrip(".").replace("Its ", "its ").replace(": the", ", the"))
        look, drawing, left_out = _without_lost_places(look, drawing, item.stack)
        if left_out:
            notes.append(f"the image was turned or flipped since; left out: {left_out}")
        change = _axes_changed_since(look, item.stack)
        if change is not None:
            look, drawing = self._graph_on_new_axes(look, drawing, xy_units(item.stack), *change)
        stack, chunk = item.stack, None
        if item.is_4d and "chunk" in look:
            # Its own chunk, whichever the open windows show.
            chunk = min(max(0, _whole_number(look["chunk"], 0)), item.full_stack.n_chunks - 1)
            stack = item.full_stack.chunk(chunk)
        window = StackDisplayWindow(item.item_id, stack, item.name, None, own_drawing=[])
        window.display_id = f"figure:{panel.key}"  # none of the windows the tools know
        window.set_frame(_whole_number(look.get("layer"), 0))
        state = look.get("display_state")
        window.restore_display_state(
            {**(state if isinstance(state, dict) else {}), "tight_display": False, "aspect_locked": False, "hist_visible": False}
        )
        window.chk_lock_aspect.setChecked(bool(look.get("aspect_locked")))
        window.viewer.look.restore(look.get("graph_look"))
        view, image = window.viewer.plot.vb, window.viewer._image_rect().normalized()
        view.setAspectLocked(False)
        rect = _rect_of(look.get("view_range"))
        if rect is not None and not _on_image(rect, image):
            rect = None
        if rect is None and look.get("view_range") is not None:
            notes.append("the place it showed is not on the image any more, so all of it is shown")
        view.setRange(rect=rect or image, padding=0.0, disableAutoRange=True)
        if marks and (change is not None or left_out or look["scales"] != (panel.look.get("scales") or [])):
            shown = {record.get("source") for record in marks}
            window.profile_marks = lambda: [spec for spec in self._profile_mark_specs(item.item_id) if spec["source"] in shown]
            window.load_drawing()
            marks = [record for record in window.viewer.drawing_layer.records() if record["kind"] == PROFILE_KIND]
        layer = window.viewer.drawing_layer
        layer.x_units, layer.mark_units = stack.axis_units("x").strip(), window.measurement_units()
        layer.set_records(marks + drawing)
        arrows = look.get("arrow_map")
        if isinstance(arrows, dict):
            self._apply_arrow_map(window, self._arrow_settings_now(look))
            if note := self._arrows_note(window, look):
                notes.append(note)
        window.figure_look, window.figure_notes, window.figure_chunk = look, notes, chunk
        return window

    def _hidden_graph(self, panel: Panel, item: ExperimentItem) -> SavedProfileWindow:
        window = self._make_saved_profile_window(item, None)
        window.figure_look, window.figure_notes = panel.look, self._put_graph_look(window, panel.look)
        if panel.look.pop("graph_look", None):  # without what was typed for other numbers than the data have now
            view = window.plot_widget.getPlotItem().getViewBox()
            panel.look.update(plain({
                **look_state(window.graph_look, options=True), "view_range": view.viewRange(),
                "inverted": [view.xInverted(), view.yInverted()], "extent": self._extent_shown(window),
                "right": window.right_axis_state(),
            }))
        return window

    def _put_graph_look(self, window: SavedProfileWindow, look: dict) -> list[str]:
        """Give a graph the curves, styles and axes of ``look``; what of it is
        no longer there."""
        notes = []
        entries = [one for one in look.get("curves") or [] if isinstance(one, dict)]
        view = look.get("curve_view")
        if window.is_complex and view in complex_data.CURVE_VIEWS:
            window.set_curve_view(view)
        for number, one in enumerate(entries):
            target = "main"
            if number:
                item = self.experiment.get(str(one.get("item_id") or ""))
                if item is None or item.profile is None or item.profile.ndim != 1:
                    notes.append("one of its curves is no longer here")
                    continue
                self._add_curve_of(window, item)
                target = f"dropped:{len(window._dropped_profiles) - 1}"
            if isinstance(one.get("style"), dict):
                window.set_profile_curve_style_state(target, one["style"], legend=False)
            if not one.get("visible", True):
                window.show_curves([target], False, legend=False)
        window.refresh_added_curves()
        plot = window.plot_widget.getPlotItem()
        options = look.get("options") or []
        for name in _GRAPH_OPTIONS:
            box = getattr(plot.ctrl, name, None)
            if box is not None and box.isChecked() != (name in options):
                box.setChecked(name in options)
        right = look.get("right")
        if isinstance(right, dict):
            window.right_axis.set_log(right.get("log") is True)
        forgotten = window.graph_look.restore(look.get("graph_look"))
        box = plot.getViewBox()
        inverted = look.get("inverted") or [False, False]
        turns = {"bottom": (box.invertX, inverted[0]), "left": (box.invertY, inverted[1])}
        if isinstance(right, dict):
            turns["right"] = window.right_axis.view.invertY, right.get("inverted") is True
        for name, (turn, turned) in turns.items():
            if name not in forgotten:  # (its typed range may have turned it)
                turn(bool(turned))
        ranges = _ranges_now(look, self._extent_shown(window), window)
        if ranges is None:
            window._show_whole_curves()
        else:
            for name, ends in ranges.items():
                window.graph_look.view_of(name).setRange(
                    **{"xRange" if name == "bottom" else "yRange": ends}, padding=0.0, disableAutoRange=True
                )
            for name in forgotten:
                window.graph_look.show_all(name)
        return notes

    @staticmethod
    def _put_axes_of_page(panel: Panel, look, shown: dict) -> None:
        """Give the axes what was typed for them on the page; ``shown``: what
        each shows now."""
        for name, of in shown.items():
            own = panel.axes.get(name)
            if isinstance(own, dict) and isinstance(own.get("of"), list) and len(own["of"]) == 3:
                of = of[:3]  # (typed in 1.71.0, which did not look whether the image was turned)
            if not isinstance(own, dict) or own.get("of") != of:
                panel.axes.pop(name, None)  # typed for something else
                continue
            for key in own.keys() - {"of"}:
                look.set(name, key, taken(key, own[key]))

    def _graph_panel(self, window: SavedProfileWindow, item: ExperimentItem, panel: Panel) -> GraphPanel:
        curves, typed = [], window.graph_look
        upper = "right" if window.right_axis.view.zValue() > 0.0 else "left"

        def add(key: str, own: str, name: str, curve, target: str, dashed: bool = False) -> None:
            x, y = curve.getData()
            if x is not None and y is not None and (len(x) != len(y) or not len(x)):
                # (The derivative of a transform, which pyqtgraph draws neither,
                # or the transform of a curve that turns back.)
                window.figure_notes.append(f"{name} has no curve that can be drawn as the graph shows them")
            elif x is not None and y is not None:
                style = ProfileCurveStyle.from_dict(window.profile_curve_style_state(target))
                axis = window.axis_of(target)
                ends = curve.error_ends()
                curves.append(Curve(
                    key, name, np.array(x, dtype=float), np.array(y, dtype=float), style, dashed, own in typed.names, typed.place_of(own),
                    typed.style_of(f"name {own}"), axis, None if curve.zero_is_endless() else curve.zero(),
                    {} if ends is None else error_places(ends, curve.mode, curve.opts["logMode"]),
                    (axis == upper, style.layer),
                ))

        name = typed.names.get("main", item.name)
        if window.curve_shown("main"):
            add(f"curve:{item.item_id}", "main", name, window.curve, "main")
        if window.curve_imaginary is not None and window.curve_imaginary.isVisible():
            add(f"curve:{item.item_id}:imaginary", "main", f"{name} (imaginary)", window.curve_imaginary, "main", True)
        # (On the page also its own curve has the key of its dataset, which can
        # be among the added ones: a live graph saved for the page.)
        keys = zip(window._added_curve_keys(item.item_id), window._added_curve_keys())
        for number, ((key, own), entry) in enumerate(zip(keys, window._dropped_profiles)):
            if entry.get("visible", True):
                add(f"curve:{key}", own, typed.names.get(own, entry["name"]), entry["curve"], f"dropped:{number}")
        window.figure_notes += window.errors_to_tell()
        plot = window.plot_widget.getPlotItem()
        if plot.ctrl.averageGroup.isChecked():
            window.figure_notes.append("its Average line is not drawn here")
        words, own_axis = {}, window.axis_of("main")
        # Of each axis the first curve says what it is.
        first = {
            axis: item if targets[0] == "main" else self.experiment.get(window._dropped_profiles[int(targets[0].partition(":")[2])]["item_id"])
            for axis in ("left", "right") if (targets := window.curves_on(axis))
        }
        for axis, its in first.items():
            result = (get_analysis_metadata(its) or {}).get("result") or {}
            if not str(result.get("y_label") or "").strip() and not np.iscomplexobj(its.profile.values):
                # The window says "Signal (counts)" of data that say "Intensity".
                attrs = its.profile.attrs
                words[axis] = _named(attrs.get("long_name"), attrs_unit({"units": attrs.get("units")}))
        axes = {key: plot.getAxis(key) for key in typed.axis_names()}
        options = {name for name in _GRAPH_OPTIONS if (box := getattr(plot.ctrl, name, None)) is not None and box.isChecked()}
        for name in sorted(axes.keys() - {"bottom"}, key=lambda name: name == own_axis):  # (x is that of its own curve)
            title = axes[name].labelText if axes[name].named is None else axes[name].named
            names = names_of_options(options, str(axes["bottom"].labelText or ""), words.get(name) or str(title or ""))
            words.update({name if key == "left" else key: text for key, text in names.items()})
        for axis, its in first.items():
            if quantity_known(its):
                continue
            words[axis] = None  # the ratio of two spectra had the name of the first
            if "phasemapCheck" in options and axis == own_axis:
                words["bottom"] = None
        self._put_axes_of_page(panel, typed, {
            name: (real or usual_title(axis)) if (real := words.get(name, "")) is not None else "" for name, axis in axes.items()
        })
        return GraphPanel(
            curves, plot.getViewBox(), axes, words,
            frame=panel.axes.get("frame", typed.framed()) is True,
            legend=typed.legend_shown, legend_place=typed.legend_place,
            drawing=typed.drawing.records(), plot=_size_of(panel.look.get("plot")),
            title=(typed.title or "") if typed.title_shown else "", title_style=typed.title_style,
            right=window.right_axis.view,
        )

    # ........................................................... Show Window
    def _figure_show_window(self, panel: Panel):
        """Open the panel's dataset in a window that looks as the panel does."""
        item = self.experiment.get(panel.item_id)
        if item is None:
            return None
        if item.profile is not None:
            window = self.display_saved_profile(item)
            if window is not None:
                self._put_graph_look(window, panel.look)
                if panel.legend is not None:
                    window.graph_look.set_legend(panel.legend)
                elif window.graph_look.legend_shown is None and window._has_profile_legend_entries():
                    window.graph_look.set_legend(True)
            return window
        look, drawing, _gone = self._graph_on_layers_now(
            dict(panel.look),
            [record for record in normalize_records(panel.look.get("drawing")) if record["kind"] != PROFILE_KIND], item,
        )
        look, drawing, _lost = _without_lost_places(look, drawing, item.stack)
        change = _axes_changed_since(look, item.stack)
        if change is not None:
            look, drawing = self._graph_on_new_axes(look, drawing, xy_units(item.stack), *change)
        if item.is_4d and "chunk" in look:
            self.set_item_chunk(item.item_id, _whole_number(look["chunk"], item.current_chunk))
        window = self.display_experiment_item(item.item_id)
        if window is None:
            return None
        plot, wanted = window.viewer.plot.vb.sceneBoundingRect(), look.get("plot")
        if isinstance(wanted, list) and len(wanted) == 3 and plot.width() > 0:
            window._resize_for_viewer_area(
                round(window.viewer.width() + float(wanted[0]) - plot.width()),
                round(window.viewer.height() + float(wanted[1]) - plot.height()),
            )
        geometry = self._geometry_text(window)
        look, _lost = _with_all_for_a_lost_place(look, window)
        self._restore_image_window_state(window, {**look, "geometry": geometry})
        # The dataset's own drawing is left as it is.
        if not window.shows_image_drawing or saved_records(item.stack.data_array.attrs) != drawing:
            window.use_own_drawing(drawing)
        return window

    # ............................................................ for the files
    def _figure_modified(self, panel: Panel, experiment: Experiment | None = None) -> str:
        """When the panel's datasets were last changed."""
        items = map((experiment or self.experiment).get, self._figure_ids(panel))
        times = [item.last_modified_utc for item in items if item is not None]
        return max(times, default="")

    def _figure_about(self, panel: Panel, content: ImagePanel | GraphPanel | None) -> str:
        """What an exported file says of a panel: its datasets, the layer, the
        range of its colors and the names of the files the data came from.
        ``content``: what is painted of it."""
        ids = [str(one.get("item_id") or "") for one in panel.look.get("curves") or [] if isinstance(one, dict)]
        items = [item for item in map(self.experiment.get, ids or [panel.item_id]) if item is not None]
        parts = [", ".join(self.experiment.item_path(item.item_id) for item in items)]
        item = self.experiment.get(panel.item_id)
        if item is not None and item.stack is not None and isinstance(content, ImagePanel):
            # (The layer painted, not the look's number of it: layers may have
            # been removed since.)
            stack, layer = item.stack, min(content.layer, item.stack.n_images - 1)
            if stack.n_images > 1:
                units = stack.axis_units("z")
                value = "" if units in ("", "index") else f" ({format_axis_value(float(stack.z_coords[layer]), units)})"
                parts.append(f"layer {layer}{value}")
            if item.is_4d and content.chunk is not None:
                parts.append(f"chunk {content.chunk}")
            parts.append("colors from {} to {}".format(*range_texts(*content.levels)))
        files = sorted({Path(path).name for path in source_data_paths(items)})
        if files:
            parts.append("from " + ", ".join(files[:6]) + (f" and {len(files) - 6} more" if len(files) > 6 else ""))
        return "; ".join(part for part in parts if part)


def _typed_on(panel: Panel, before: list, now: list) -> None:
    """Another image in a panel: what was typed on the page for the old one as
    it lies (``before``) is typed for the new one as that lies."""
    panel.typed_after = {key: now if moves == before else moves for key, moves in panel.typed_after.items()}
    for own in panel.axes.values():
        if isinstance(own, dict) and isinstance(own.get("of"), list) and own["of"][3:] == [before]:
            own["of"] = [*own["of"][:3], now]


def _size_of(plot) -> tuple[float, float] | None:
    """The size of a window's plot from a look, which may come from a file."""
    sides = [taken("step", side) for side in plot[:2]] if isinstance(plot, (list, tuple)) else []
    return tuple(sides) if len(sides) == 2 and None not in sides else None


def _factors(units, new_units: list[str]) -> list[float | None]:
    """How many new units one old one is, for x and y; None: they measure
    different things. (Units nobody kept count as the same.)"""
    units = units if isinstance(units, (list, tuple)) and len(units) == 2 else new_units
    factors = [1.0 if same_unit(old, new) else in_units(1.0, str(old), new) for old, new in zip(units, new_units)]
    return [None if factor is None else float(factor) for factor in factors]


def _with_same_margins(shown: QRectF, before: QRectF, now: QRectF) -> list[list[float]]:
    """The view of all of an image, for one of another size."""
    x, y = now.width() / before.width(), now.height() / before.height()
    return [
        [now.left() + (shown.left() - before.left()) * x, now.right() + (shown.right() - before.right()) * x],
        [now.top() + (shown.top() - before.top()) * y, now.bottom() + (shown.bottom() - before.bottom()) * y],
    ]


def _panel_entries(record: dict) -> list[dict]:
    """The panels in the record of a figure, from top left to bottom right."""
    def lists(value) -> list:
        return list(value) if isinstance(value, (list, tuple)) else []

    return [
        panel for row in lists(record.get("rows")) if isinstance(row, dict)
        for cell in lists(row.get("cells")) for panel in lists(cell) if isinstance(panel, dict)
    ]


def _on_scaled_axis(ends: list[float], scale: float, log: bool) -> list[float]:
    return [end + math.log10(scale) if log else end * scale for end in ends]


def _ranges_now(look: dict, extent, window) -> dict[str, list[float]] | None:
    """The ranges of a graph's axes: as they were, but with their margins
    around the data, or their typed ends, where they were not zoomed and the
    data reach elsewhere now (a spectrum in other units lay outside its axes)."""
    if _rect_of(look.get("view_range")) is None:
        return None
    # (Not those of the rectangle: its width rounds the last digit.)
    ranges = [sorted(map(float, ends)) for ends in look["view_range"]]
    names, graph_look = window.graph_look.axis_names(), window.graph_look
    ranges = {"bottom": ranges[0], "left": ranges[1], "right": window.right_axis_range(look.get("right")) or ranges[1]}
    ranges = {name: ranges[name] for name in names}
    before = look.get("extent")
    if not (isinstance(before, list) and extent is not None and len(before) == len(extent)):
        return ranges
    for name, (first, last), (start, end) in zip(names, before, extent):
        size, (low, high) = last - first, ranges[name]
        moved = max(abs(start - first), abs(end - last)) > 1e-9 * max(abs(first), abs(last), size)
        if moved and size > 0 and end > start and graph_look.shows_whole(name, (low, high), (first, last)):
            scale = (end - start) / size
            margins = max(0.0, first - low) * scale, max(0.0, high - last) * scale
            ranges[name] = graph_look.with_typed_ends(name, (start - margins[0], end + margins[1]))
    return ranges
