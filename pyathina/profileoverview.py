from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QRectF, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from pyathina import complex_data
from pyathina.figure_clipboard import add_corner_copy_button
from pyathina.analysis import (
    ANALYSIS_ANNOTATION_KEY,
    analysis_tag,
    get_analysis_metadata,
    mark_has_place,
)
from pyathina.dataset_drops import accept_dataset_drops
from pyathina.experiment import ExperimentItem
from pyathina.graph_axis import look_axes
from pyathina.graph_look import GraphLook
from pyathina.models import ImageStack
from pyathina.plain_text import html_text
from pyathina.plot_defaults import show_grid
from pyathina.qt_signals import signals_blocked
from pyathina.signals import PEEMSignals
from pyathina.spectrum_sets import curve_angle_period
from pyathina.viewer import (
    HistogramLevelControls,
    PEEMImageView,
    VisibleHistogramImageItem,
    _coord_edges,
    configure_histogram_toggle,
    image_axis_items,
    style_histogram_gradient_ticks,
)
from pyathina.theme import apply_plot_theme
from pyathina.toolbar import ToolButton
from pyathina.window_titles import OwnTitle


class SavedProfilesOverviewWindow(OwnTitle, QMainWindow):
    closed = pyqtSignal(str)
    operation_target_changed = pyqtSignal()
    look_changed = pyqtSignal()

    def __init__(
        self,
        source: ExperimentItem,
        analyses: list[ExperimentItem],
        parent=None,
        *,
        source_stack: ImageStack | None = None,
        list_names: Callable[[list], list[str]] | None = None,
        graph_made: Callable[[GraphLook], None] = lambda look: None,
    ) -> None:
        """``source_stack`` is what to show of a complex source (the part its
        window shows); without it the source's own values. ``list_names``
        names datasets in a list, their own names else; ``graph_made`` is told
        of each graph."""
        super().__init__(parent, Qt.WindowType.Window)
        if source.stack is None:
            raise ValueError("Saved profile overview requires an image source.")
        self.source_item_id = source.item_id
        self.source_stack = source.stack if source_stack is None else source_stack
        self.analyses = list(analyses)
        self._list_names = list_names or (lambda items: [item.name for item in items])
        self._graph_made = graph_made
        self._names: dict[str, str] = {}  # what the lists show, by dataset id
        self.setWindowTitle(f"Saved profiles - {source.name}")
        self.resize(1450, 780)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)

        central = QWidget(self)
        outer = QVBoxLayout(central)
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Source layer"))
        self.spin_layer = QSpinBox()
        self.spin_layer.setRange(0, max(0, source.stack.n_images - 1))
        controls.addWidget(self.spin_layer)
        self.btn_source_hist = ToolButton("Hist", "histogram", checkable=True)
        controls.addWidget(self.btn_source_hist)
        controls.addStretch()
        outer.addLayout(controls)

        content = QHBoxLayout()
        self.image_viewer = PEEMImageView(PEEMSignals())
        configure_histogram_toggle(
            self.btn_source_hist,
            self.image_viewer.hist,
            visible=False,
        )
        self.source_hist_levels = HistogramLevelControls(
            self.image_viewer.hist,
            parent=self,
        )
        for widget in self.source_hist_levels.widgets():
            controls.addWidget(widget)
        self.btn_source_hist.toggled.connect(
            self.source_hist_levels.set_visible
        )
        self.image_viewer.set_layer_wheel_callback(
            lambda step: self.spin_layer.setValue(
                self.spin_layer.value() + step
            ),
            enabled=lambda: self.source_stack.n_images > 1,
        )
        # ⌘A, ⌘Z and ⇧⌘Z come to the image; they are the drawing's while its
        # tools are open for the graph shown.
        self.image_viewer.marquee.shortcut_handler = lambda command, run: (
            self.graph_look is not None and self.graph_look.drawing_shortcut(command, run)
        )
        content.addWidget(self.image_viewer, stretch=1)
        self.tabs = QTabWidget()
        self.tabs.setUsesScrollButtons(True)  # its titles widen no window
        content.addWidget(self.tabs, stretch=1)
        outer.addLayout(content, stretch=1)
        self.setCentralWidget(central)
        self.image_viewer.setFocus()  # not in the Layer box: ⌘T is typed there

        self._drawn_marks: set[str] = set()
        self._build_tabs()
        self.spin_layer.valueChanged.connect(self.set_source_layer)
        self.tabs.currentChanged.connect(
            lambda _index: self.operation_target_changed.emit()
        )
        self.set_source_layer(0)

    def _build_tabs(self) -> None:
        # By graph: its analysis type, with its x label after it where a type
        # has graphs of several.
        self.curve_types: dict[str, str] = {}
        self.curve_plots: dict[str, pg.PlotWidget] = {}
        self.curve_items: dict[str, dict[str, pg.PlotDataItem]] = {}
        self.curve_sources: dict[str, list[ExperimentItem]] = {}
        self.operation_selectors: dict[str, QComboBox] = {}
        self.graph_looks: dict[str, GraphLook] = {}
        self.curve_pages: dict[str, QWidget] = {}
        self.plane_items: list[ExperimentItem] = []
        self._names = self._listed_names()
        self._build_curve_tabs()
        self._build_plane_tab()

    def _listed_names(self) -> dict[str, str]:
        names = self._list_names(self.analyses)
        return dict(zip((item.item_id for item in self.analyses), names))

    def refresh_names(self) -> None:
        """A saved profile was renamed or moved to another folder, maybe."""
        if self._listed_names() != self._names:
            self.show_analyses(self.analyses)

    def show_source(self, source: ExperimentItem, source_stack: ImageStack) -> None:
        """The source image as it is now (see ``source_stack`` above), on the
        same layer if it still has it."""
        self.source_stack = source_stack
        self.setWindowTitle(f"Saved profiles - {source.name}")
        with signals_blocked(self.spin_layer):
            self.spin_layer.setRange(0, max(0, source_stack.n_images - 1))
        self.set_source_layer(0)  # the levels are those of layer 0
        if self.spin_layer.value():
            self.set_source_layer(self.spin_layer.value())

    def show_analyses(self, analyses: list[ExperimentItem]) -> None:
        """The saved profiles as they are now, one more or one less perhaps:
        the graph shown and the w1 of each graph stay."""
        graph = self.current_graph()
        w1 = {key: selector.currentData() for key, selector in self.operation_selectors.items()}
        plane = self.cmb_plane.currentData() if self.plane_items else None
        contrast = (
            (self.plane_image.image, self.plane_hist.getLevels(), self.plane_hist.gradient.saveState())
            if self.plane_items and self.btn_plane_hist.isChecked() else None
        )
        self.analyses = list(analyses)
        looks = {}
        for key, look in self.graph_looks.items():
            looks[key] = looks[self._shown_in(key)] = look.state()
            look.close_dialog()
        with signals_blocked(self.tabs):
            while self.tabs.count():
                page = self.tabs.widget(0)
                self.tabs.removeTab(0)
                page.deleteLater()
            self._build_tabs()
            # A graph's key changes when its type gets a second; what it shows
            # changes when its profile is scaled.
            for key, look in self.graph_looks.items():
                state = looks.get(self._shown_in(key), looks.get(key))
                if state is not None:
                    look.restore(state)
            shown = self.curve_pages.get(graph)
            for key, selector in self.operation_selectors.items():
                for old_key, item_id in w1.items():
                    index = selector.findData(item_id)
                    if index >= 0:
                        selector.setCurrentIndex(index)
                        if old_key == graph and shown is None:  # under another key
                            shown = self.curve_pages[key]
            if self.plane_items:
                self.cmb_plane.setCurrentIndex(max(0, self.cmb_plane.findData(plane)))
                if contrast is not None:  # Hist was open: what is set in it stays
                    self.btn_plane_hist.setChecked(True)
                    image, levels, colors = contrast
                    if np.array_equal(image, self.plane_image.image, equal_nan=True):
                        self.plane_hist.gradient.restoreState(colors)
                        self.plane_hist.setLevels(*levels)
                if graph is None and plane is not None:
                    shown = self.tabs.widget(self.tabs.count() - 1)
            if shown is not None:
                self.tabs.setCurrentWidget(shown)
        self._draw_marks()
        self.operation_target_changed.emit()

    def _shown_in(self, key: str) -> tuple[str, ...]:
        """What a graph shows: its analysis type and the labels of its axes."""
        look = self.graph_looks[key]
        return self.curve_types[key], *map(look.usual, look.axes)

    def look_state(self) -> dict:
        """How its graphs are drawn, by graph, for an experiment."""
        states = {key: state for key, look in self.graph_looks.items() if (state := look.state())}
        return {"graph_looks": states} if states else {}

    def restore_looks(self, states) -> None:
        for key, state in states.items() if isinstance(states, dict) else ():
            if key in self.graph_looks:
                self.graph_looks[key].restore(state)

    def _build_curve_tabs(self) -> None:
        groups = (
            ("line_profile", "Line profiles"),
            ("xps_profile", "XPS profiles"),
            ("z_profile", "Z profiles"),
            ("t_profile", "t profiles"),
        )
        graphs = []
        for analysis_type, title in groups:
            # Pixels and µm, kinetic and binding energies, or sums and means
            # go on graphs of their own: one axis has one label.
            by_label: dict[tuple[str, str], list[ExperimentItem]] = {}
            for item in self.analyses:
                metadata = get_analysis_metadata(item) or {}
                if item.profile is None or metadata.get("analysis_type") != analysis_type:
                    continue
                result = metadata.get("result", {})
                labels = str(result.get("x_label", item.profile.dims[0])), str(result.get("y_label", "Signal"))
                by_label.setdefault(labels, []).append(item)
            several = [len(set(names)) > 1 for names in zip(*by_label)]
            for labels, items in by_label.items():
                own = ", ".join(label for label, tell in zip(labels, several) if tell)
                key = f"{analysis_type}: {own}" if own else analysis_type
                self.curve_types[key] = analysis_type
                graphs.append((key, f"{title}: {own}" if own else title, labels, items))
        for key, title, labels, items in graphs:
            panel = QWidget()
            panel_layout = QVBoxLayout(panel)
            source_row = QHBoxLayout()
            source_row.addWidget(QLabel("Operation source (w1)"))
            selector = QComboBox()
            for item in items:
                selector.addItem(self._names[item.item_id], item.item_id)
            accept_dataset_drops(selector)
            source_row.addWidget(selector)
            source_row.addStretch()
            panel_layout.addLayout(source_row)

            plot = pg.PlotWidget(axisItems=look_axes())
            for side in ("left", "bottom"):  # 0.5, not 500 (x0.001), as in the other profile windows
                plot.getAxis(side).enableAutoSIPrefix(False)
            apply_plot_theme(plot)
            add_corner_copy_button(plot)
            show_grid(plot)
            plot.setMenuEnabled(True)
            legend = plot.addLegend()
            curves = {}
            for item in items:
                metadata = get_analysis_metadata(item) or {}
                annotation = metadata.get(ANALYSIS_ANNOTATION_KEY, {})
                axis = item.profile.dims[0]
                curve = plot.plot(
                    item.profile.coords[axis].values,
                    complex_data.curve_values(item.profile.values),
                    pen=pg.mkPen(
                        str(annotation.get("color", "#000000")),
                        width=2,
                    ),
                    connect="finite",
                )
                curves[item.item_id] = curve
            plot.setLabel("bottom", labels[0])
            plot.setLabel("left", labels[1])
            plot.autoRange()
            look = GraphLook(self, plot.getPlotItem(), "saved", legend=legend)
            look.begin()
            look.changed.connect(self.look_changed)
            self._graph_made(look)
            selector.currentIndexChanged.connect(
                lambda _index, key=key: self._refresh_curve_legend(key)
            )
            selector.currentIndexChanged.connect(
                lambda _index: self.operation_target_changed.emit()
            )
            panel_layout.addWidget(plot, stretch=1)
            self.curve_plots[key] = plot
            self.curve_items[key] = curves
            self.curve_sources[key] = items
            self.operation_selectors[key] = selector
            self.graph_looks[key] = look
            self.curve_pages[key] = panel
            self._refresh_curve_legend(key)
            self.tabs.addTab(panel, title)

    @property
    def plot_widget(self):
        return self.curve_plots.get(self.current_graph())

    @property
    def graph_look(self) -> GraphLook | None:
        """That of the graph shown."""
        return self.graph_looks.get(self.current_graph())

    def current_graph(self) -> str | None:
        """The key of the graph shown (see curve_types)."""
        current = self.tabs.currentWidget()
        for key, panel in self.curve_pages.items():
            if current is panel:
                return key
        return None

    def curves_of(self, look=None) -> list[ExperimentItem]:
        """The saved profiles in the graph with this look (None: the one shown)."""
        graph = next((key for key, one in self.graph_looks.items() if one is look), self.current_graph())
        return self.curve_sources.get(graph, [])

    def current_operation_analysis_type(self) -> str | None:
        return self.curve_types.get(self.current_graph())

    def _ordered_operation_items(
        self,
        graph: str | None = None,
    ) -> list[ExperimentItem]:
        """The profiles of ``graph`` (the one shown), w1 first."""
        graph = graph or self.current_graph()
        items = self.curve_sources.get(graph, [])
        selector = self.operation_selectors.get(graph)
        if not items or selector is None:
            return []
        selected_id = str(selector.currentData() or "")
        selected = next(
            (item for item in items if item.item_id == selected_id),
            items[0],
        )
        return [selected] + [
            item for item in items if item.item_id != selected.item_id
        ]

    def _operation_profile_data(self, graph: str | None = None):
        ordered = self._ordered_operation_items(graph)
        if not ordered:
            return np.array([]), np.array([]), []
        first = ordered[0]
        axis = first.profile.dims[0]
        extra_profiles = []
        for item in ordered[1:]:
            item_axis = item.profile.dims[0]
            extra_profiles.append(
                (
                    self._names[item.item_id],
                    item.profile.coords[item_axis].values,
                    complex_data.curve_values(item.profile.values),
                )
            )
        return (
            first.profile.coords[axis].values,
            complex_data.curve_values(first.profile.values),
            extra_profiles,
        )

    def _operation_angle_periods(self) -> list[float | None]:
        """As ProfileGraphMixin has it. (Of complex values it shows the real
        part.)"""
        return [
            None if complex_data.is_complex(item.profile) else curve_angle_period(item)
            for item in self._ordered_operation_items()
        ]

    def angle_period_of(self, curve) -> float | None:
        """As ProfileGraphMixin has it."""
        for key, curves in self.curve_items.items():
            for item in self.curve_sources[key]:
                if curves[item.item_id] is curve and not complex_data.is_complex(item.profile):
                    return curve_angle_period(item)
        return None

    def _refresh_curve_legend(self, graph: str) -> None:
        look = self.graph_looks.get(graph)
        curves = self.curve_items.get(graph, {})
        if look is None:
            return
        look.show_legend([
            (curves[item.item_id], item.item_id, f"w{index} · {self._names[item.item_id]}")
            for index, item in enumerate(self._ordered_operation_items(graph), start=1)
        ])

    def operation_result_payload(
        self,
        x,
        y,
        name: str,
        details: dict,
    ) -> tuple[str, str, object, object, str, dict] | None:
        analysis_type = self.current_operation_analysis_type()
        if analysis_type is None:
            return None
        ordered = self._ordered_operation_items()
        if not ordered:
            return None
        operation_details = dict(details)
        operation_details["input_profiles"] = [
            {
                "variable": f"w{index}",
                "item_id": item.item_id,
                "name": item.name,
            }
            for index, item in enumerate(ordered, start=1)
        ]
        return (
            analysis_type,
            ordered[0].item_id,
            x,
            y,
            name,
            operation_details,
        )

    def _build_plane_tab(self) -> None:
        self.plane_items = [
            item
            for item in self.analyses
            if item.stack is not None
            and (get_analysis_metadata(item) or {}).get("analysis_type")
            == "plane_profile"
        ]
        if not self.plane_items:
            return
        panel = QWidget()
        layout = QVBoxLayout(panel)
        selector_row = QHBoxLayout()
        selector_row.addWidget(QLabel("Plane profile"))
        self.cmb_plane = QComboBox()
        for item in self.plane_items:
            self.cmb_plane.addItem(self._names[item.item_id], item.item_id)
        accept_dataset_drops(self.cmb_plane)
        selector_row.addWidget(self.cmb_plane)
        self.btn_plane_hist = ToolButton("Hist", "histogram", checkable=True)
        selector_row.addWidget(self.btn_plane_hist)
        selector_row.addStretch()
        layout.addLayout(selector_row)
        self.plane_graphics = pg.GraphicsLayoutWidget()
        apply_plot_theme(self.plane_graphics)
        self.plane_plot = self.plane_graphics.addPlot(
            axisItems=image_axis_items("left", "bottom")
        )
        self.plane_image = VisibleHistogramImageItem()
        self.plane_plot.addItem(self.plane_image)
        self.plane_graphics.nextColumn()
        self.plane_hist = pg.HistogramLUTItem()
        style_histogram_gradient_ticks(self.plane_hist)
        self.plane_hist.setImageItem(self.plane_image)
        self.plane_graphics.addItem(self.plane_hist)
        configure_histogram_toggle(
            self.btn_plane_hist,
            self.plane_hist,
            visible=False,
        )
        self.plane_hist_levels = HistogramLevelControls(
            self.plane_hist,
            parent=panel,
        )
        for widget in self.plane_hist_levels.widgets():
            selector_row.addWidget(widget)
        self.btn_plane_hist.toggled.connect(
            self.plane_hist_levels.set_visible
        )
        layout.addWidget(self.plane_graphics, stretch=1)
        self.cmb_plane.currentIndexChanged.connect(self._show_plane)
        self.tabs.addTab(panel, "Plane profiles")
        self._show_plane(0)

    def closeEvent(self, event) -> None:
        self.closed.emit(self.source_item_id)
        super().closeEvent(event)

    def set_source_layer(self, index: int) -> None:
        index = max(
            0,
            min(int(index), self.source_stack.n_images - 1),
        )
        self.image_viewer.set_image(
            self.source_stack.data[index],
            x_coords=self.source_stack.x_coords,
            y_coords=self.source_stack.y_coords,
            axis_labels={
                "x": self.source_stack.axis_label("x"),
                "y": self.source_stack.axis_label("y"),
            },
            auto_levels=index == 0,
        )
        self._draw_marks()

    def _draw_marks(self) -> None:
        """Every saved profile's mark on the source image, in its color,
        but for one measured before the image's pixels moved."""
        for mark in self._drawn_marks:  # also of a profile that is gone
            self.image_viewer.remove_analysis_annotation(mark)
        self._drawn_marks.clear()
        for item in self.analyses:
            metadata = get_analysis_metadata(item) or {}
            annotation = metadata.get(ANALYSIS_ANNOTATION_KEY)
            geometry = metadata.get("geometry")
            if not isinstance(annotation, dict) or not isinstance(
                geometry,
                dict,
            ) or not mark_has_place(annotation, self.source_stack.data_array.attrs):
                continue
            source = metadata.get("source", {})
            self._drawn_marks.add(str(annotation["id"]))
            self.image_viewer.set_analysis_annotation(
                str(annotation["id"]),
                geometry,
                color=str(annotation["color"]),
                label=analysis_tag(
                    str(annotation.get("label", item.name)),
                    (
                        self.source_stack.name,
                        source.get("name", "") if isinstance(source, dict) else "",
                    ),
                ),
                visible=True,
            )

    def set_profile_color(self, item_id: str, color: str) -> None:
        """A saved profile's new color: its curve, its mark on the image and
        its plane profile's title."""
        item_id = str(item_id)
        for curves in self.curve_items.values():
            curve = curves.get(item_id)
            if curve is not None:
                curve.setPen(pg.mkPen(str(color), width=2))
        self._draw_marks()
        if self.plane_items:
            index = self.cmb_plane.currentIndex()
            if 0 <= index < len(self.plane_items) and (
                self.plane_items[index].item_id == item_id
            ):
                self._show_plane(index)

    def _show_plane(self, index: int) -> None:
        if not self.plane_items:
            return
        item = self.plane_items[max(0, int(index))]
        assert item.stack is not None
        metadata = get_analysis_metadata(item) or {}
        annotation = metadata.get(ANALYSIS_ANNOTATION_KEY, {})
        image = np.asarray(item.stack.data[0], dtype=np.float64)
        self.plane_image.setImage(image, autoLevels=True)
        x_edges = _coord_edges(item.stack.x_coords)
        y_edges = _coord_edges(item.stack.y_coords)
        self.plane_image.setRect(
            QRectF(
                float(x_edges[0]),
                float(y_edges[0]),
                float(x_edges[-1] - x_edges[0]),
                float(y_edges[-1] - y_edges[0]),
            )
        )
        self.plane_image.set_axes(item.stack.x_coords, item.stack.y_coords)
        color = str(annotation.get("color", "#000000"))
        self.plane_plot.setTitle(
            f"<span style='color:{color}'>{html_text(item.name)}</span>"
        )
        self.plane_plot.setLabel("bottom", item.stack.axis_label("x"))
        self.plane_plot.setLabel("left", item.stack.axis_label("y"))
        self.plane_plot.autoRange()
