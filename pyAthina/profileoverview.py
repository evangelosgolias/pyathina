from __future__ import annotations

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

from pyAthina.analysis import ANALYSIS_ANNOTATION_KEY, get_analysis_metadata
from pyAthina.experiment import ExperimentItem
from pyAthina.models import ImageStack
from pyAthina.signals import PEEMSignals
from pyAthina.viewer import PEEMImageView, style_histogram_gradient_ticks


def _coord_edges(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 1:
        return np.array([values[0] - 0.5, values[0] + 0.5])
    mids = 0.5 * (values[:-1] + values[1:])
    return np.concatenate(
        (
            [values[0] - (mids[0] - values[0])],
            mids,
            [values[-1] + (values[-1] - mids[-1])],
        )
    )


class SavedProfilesOverviewWindow(QMainWindow):
    closed = pyqtSignal(str)

    def __init__(
        self,
        source: ExperimentItem,
        analyses: list[ExperimentItem],
        parent=None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        if source.stack is None:
            raise ValueError("Saved profile overview requires an image source.")
        self.source_item_id = source.item_id
        self.source_stack = source.stack
        self.analyses = list(analyses)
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
        controls.addStretch()
        outer.addLayout(controls)

        content = QHBoxLayout()
        self.image_viewer = PEEMImageView(PEEMSignals())
        self.image_viewer.set_layer_wheel_callback(
            lambda step: self.spin_layer.setValue(
                self.spin_layer.value() + step
            ),
            enabled=lambda: self.source_stack.n_images > 1,
        )
        content.addWidget(self.image_viewer, stretch=1)
        self.tabs = QTabWidget()
        content.addWidget(self.tabs, stretch=1)
        outer.addLayout(content, stretch=1)
        self.setCentralWidget(central)

        self.curve_plots: dict[str, pg.PlotWidget] = {}
        self.plane_items: list[ExperimentItem] = []
        self._build_curve_tabs()
        self._build_plane_tab()
        self.spin_layer.valueChanged.connect(self.set_source_layer)
        self.set_source_layer(0)

    def _build_curve_tabs(self) -> None:
        groups = (
            ("line_profile", "Line profiles"),
            ("z_profile", "Z profiles"),
        )
        for analysis_type, title in groups:
            items = [
                item
                for item in self.analyses
                if item.profile is not None
                and (get_analysis_metadata(item) or {}).get(
                    "analysis_type"
                )
                == analysis_type
            ]
            if not items:
                continue
            plot = pg.PlotWidget()
            plot.setBackground("w")
            plot.showGrid(x=True, y=True, alpha=0.25)
            plot.setMenuEnabled(True)
            plot.addLegend()
            for item in items:
                metadata = get_analysis_metadata(item) or {}
                annotation = metadata.get(ANALYSIS_ANNOTATION_KEY, {})
                axis = item.profile.dims[0]
                plot.plot(
                    item.profile.coords[axis].values,
                    item.profile.values,
                    pen=pg.mkPen(
                        str(annotation.get("color", "#000000")),
                        width=2,
                    ),
                    name=item.name,
                    connect="finite",
                )
                result = metadata.get("result", {})
                plot.setLabel(
                    "bottom",
                    str(result.get("x_label", axis)),
                )
                plot.setLabel(
                    "left",
                    str(result.get("y_label", "Signal")),
                )
            plot.autoRange()
            self.curve_plots[analysis_type] = plot
            self.tabs.addTab(plot, title)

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
            self.cmb_plane.addItem(item.name, item.item_id)
        selector_row.addWidget(self.cmb_plane)
        selector_row.addStretch()
        layout.addLayout(selector_row)
        self.plane_graphics = pg.GraphicsLayoutWidget()
        self.plane_graphics.setBackground("w")
        self.plane_plot = self.plane_graphics.addPlot()
        self.plane_image = pg.ImageItem()
        self.plane_plot.addItem(self.plane_image)
        self.plane_graphics.nextColumn()
        self.plane_hist = pg.HistogramLUTItem()
        style_histogram_gradient_ticks(self.plane_hist)
        self.plane_hist.setImageItem(self.plane_image)
        self.plane_graphics.addItem(self.plane_hist)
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
        for item in self.analyses:
            metadata = get_analysis_metadata(item) or {}
            annotation = metadata.get(ANALYSIS_ANNOTATION_KEY)
            geometry = metadata.get("geometry")
            if not isinstance(annotation, dict) or not isinstance(
                geometry,
                dict,
            ):
                continue
            self.image_viewer.set_analysis_annotation(
                str(annotation["id"]),
                geometry,
                color=str(annotation["color"]),
                label=str(annotation.get("label", item.name)),
                visible=True,
            )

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
        color = str(annotation.get("color", "#000000"))
        self.plane_plot.setTitle(
            f"<span style='color:{color}'>{item.name}</span>"
        )
        self.plane_plot.setLabel("bottom", item.stack.axis_label("x"))
        self.plane_plot.setLabel("left", item.stack.axis_label("y"))
        self.plane_plot.autoRange()
