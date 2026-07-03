"""Interactive Fourier-domain filtering for calibrated pyAthina images."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QEvent, QRectF, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from pyAthina.image_operations import select_stack_layers
from pyAthina.models import ImageStack
from pyAthina.viewer import install_layer_wheel_control


def _coordinate_edges(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 1:
        return np.array([values[0] - 0.5, values[0] + 0.5])
    middle = 0.5 * (values[:-1] + values[1:])
    return np.concatenate(
        (
            [values[0] - (middle[0] - values[0])],
            middle,
            [values[-1] + (values[-1] - middle[-1])],
        )
    )


def _axis_step(values: np.ndarray) -> float:
    differences = np.diff(np.asarray(values, dtype=np.float64))
    differences = differences[np.isfinite(differences)]
    if differences.size == 0:
        return 1.0
    step = float(np.mean(np.abs(differences)))
    return step if step > 0.0 else 1.0


def _conjugate_symmetric_mask(mask: np.ndarray) -> np.ndarray:
    """Return a shifted-frequency mask mirrored across the Fourier origin."""
    unshifted = np.fft.ifftshift(np.asarray(mask, dtype=bool))
    y_indices = (-np.arange(unshifted.shape[0])) % unshifted.shape[0]
    x_indices = (-np.arange(unshifted.shape[1])) % unshifted.shape[1]
    mirrored = unshifted[np.ix_(y_indices, x_indices)]
    return np.fft.fftshift(unshifted | mirrored)


def filtered_image_stack(
    source: ImageStack,
    layer: int,
    image: np.ndarray,
) -> ImageStack:
    """Build a one-layer stack from an FFT-filtered source layer."""
    result = select_stack_layers(
        source,
        [int(layer)],
        source_name=source.name,
    )
    data_array = result.data_array.copy(deep=True)
    data_array.data = np.asarray(image, dtype=np.float64)[np.newaxis, :, :]
    data_array.attrs = deepcopy(dict(data_array.attrs))
    return ImageStack.from_xarray(
        data_array,
        name=source.name,
        source_path=source.source_path,
    )


class FFTFilterWindow(QMainWindow):
    """Edit a conjugate-symmetric frequency mask and reconstruct an image."""

    save_requested = pyqtSignal(str, object, object)
    closed = pyqtSignal(object)

    def __init__(
        self,
        item_id: str,
        stack: ImageStack,
        *,
        initial_layer: int = 0,
        parent=None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.item_id = str(item_id)
        self.stack = stack
        self.current_layer = max(
            0,
            min(int(initial_layer), stack.n_images - 1),
        )
        self._shapes: list[dict] = []
        self._shape_items: list[pg.ROI] = []
        self._drawing = False
        self._drawing_points: list[tuple[float, float]] = []
        self._filtered_image: np.ndarray | None = None
        self._spectrum: np.ndarray | None = None
        self._frequency_x = np.array([], dtype=np.float64)
        self._frequency_y = np.array([], dtype=np.float64)
        self._allowed_mask = np.ones(stack.shape2d, dtype=bool)

        self.setWindowTitle(f"FFT filtering - {stack.name}")
        self.resize(1280, 760)
        panel = QWidget()
        layout = QVBoxLayout(panel)
        controls = QHBoxLayout()
        self.cmb_effect = QComboBox()
        self.cmb_effect.addItem("Remove selected frequencies", "remove")
        self.cmb_effect.addItem("Allow only selected frequencies", "allow")
        self.cmb_tool = QComboBox()
        self.cmb_tool.addItem("Navigate", "navigate")
        self.cmb_tool.addItem("Draw circle", "circle")
        self.cmb_tool.addItem("Draw freehand shape", "freehand")
        self.spin_layer = QSpinBox()
        self.spin_layer.setRange(0, max(0, stack.n_images - 1))
        self.spin_layer.setValue(self.current_layer)
        self.spin_layer.setPrefix("Layer: ")
        self.spin_layer.setVisible(stack.n_images > 1)
        self.btn_undo = QPushButton("Undo shape")
        self.btn_clear = QPushButton("Clear mask")
        self.btn_apply = QPushButton("Apply filtering")
        self.btn_save = QPushButton("Save image")
        self.btn_apply.setStyleSheet(
            "QPushButton { background: #1976d2; color: white; "
            "font-weight: 700; }"
        )
        self.btn_save.setStyleSheet(
            "QPushButton { background: #2e7d32; color: white; "
            "font-weight: 700; }"
        )
        self.btn_save.setEnabled(False)
        for widget in (
            QLabel("Mask:"),
            self.cmb_effect,
            QLabel("Tool:"),
            self.cmb_tool,
            self.spin_layer,
            self.btn_undo,
            self.btn_clear,
            self.btn_apply,
            self.btn_save,
        ):
            controls.addWidget(widget)
        controls.addStretch()

        self.graphics = pg.GraphicsLayoutWidget()
        self.graphics.setBackground("w")
        self.image_plot = self.graphics.addPlot(row=0, col=0, title="Image")
        self.fft_plot = self.graphics.addPlot(
            row=0,
            col=1,
            title="FFT magnitude and mask",
        )
        for plot in (self.image_plot, self.fft_plot):
            plot.invertY(True)
            plot.setAspectLocked(False)
        self.image_item = pg.ImageItem(axisOrder="row-major")
        self.fft_item = pg.ImageItem(axisOrder="row-major")
        self.mask_item = pg.ImageItem(axisOrder="row-major")
        self.image_plot.addItem(self.image_item)
        self.fft_plot.addItem(self.fft_item)
        self.fft_plot.addItem(self.mask_item)
        self.mask_item.setZValue(10)
        self.drawing_curve = pg.PlotCurveItem(
            pen=pg.mkPen("#ff6f00", width=2.5)
        )
        self.drawing_curve.setZValue(20)
        self.fft_plot.addItem(self.drawing_curve)
        self.drawing_curve.hide()
        self.status = QLabel(
            "Choose Circle or Freehand, then drag on the FFT. Frequency "
            "selections are mirrored automatically to preserve a real image."
        )
        self.status.setWordWrap(True)
        self.status.setStyleSheet("color: #555;")
        layout.addLayout(controls)
        layout.addWidget(self.graphics, stretch=1)
        layout.addWidget(self.status)
        self.setCentralWidget(panel)

        self.graphics.viewport().installEventFilter(self)
        self._layer_wheel_filter = install_layer_wheel_control(
            self.graphics,
            lambda step: self.spin_layer.setValue(
                self.spin_layer.value() + step
            ),
            enabled=lambda: self.stack.n_images > 1,
        )
        self.cmb_effect.currentIndexChanged.connect(self.clear_mask)
        self.spin_layer.valueChanged.connect(self.set_layer)
        self.btn_undo.clicked.connect(self.undo_shape)
        self.btn_clear.clicked.connect(self.clear_mask)
        self.btn_apply.clicked.connect(self.apply_filtering)
        self.btn_save.clicked.connect(self.save_image)
        self._load_layer()

    def _load_layer(self) -> None:
        image = np.asarray(
            self.stack.data[self.current_layer],
            dtype=np.float64,
        )
        finite = image[np.isfinite(image)]
        fill_value = float(np.mean(finite)) if finite.size else 0.0
        sanitized = np.nan_to_num(
            image,
            nan=fill_value,
            posinf=fill_value,
            neginf=fill_value,
        )
        self._source_image = sanitized
        self._spectrum = np.fft.fftshift(np.fft.fft2(sanitized))
        self._frequency_x = np.fft.fftshift(
            np.fft.fftfreq(
                sanitized.shape[1],
                d=_axis_step(self.stack.x_coords),
            )
        )
        self._frequency_y = np.fft.fftshift(
            np.fft.fftfreq(
                sanitized.shape[0],
                d=_axis_step(self.stack.y_coords),
            )
        )
        x_edges = _coordinate_edges(self.stack.x_coords)
        y_edges = _coordinate_edges(self.stack.y_coords)
        self.image_item.setImage(sanitized, autoLevels=True)
        self.image_item.setRect(
            QRectF(
                float(x_edges[0]),
                float(y_edges[0]),
                float(x_edges[-1] - x_edges[0]),
                float(y_edges[-1] - y_edges[0]),
            )
        )
        self.image_plot.setLabel("bottom", self.stack.axis_label("x"))
        self.image_plot.setLabel("left", self.stack.axis_label("y"))
        self._shapes.clear()
        self._clear_shape_items()
        self._filtered_image = None
        self.btn_save.setEnabled(False)
        self._update_frequency_display()
        self.image_plot.autoRange()
        self.fft_plot.autoRange()

    def _update_frequency_display(self) -> None:
        self.image_item.setImage(self._source_image, autoLevels=True)
        magnitude = np.log1p(np.abs(self._spectrum))
        fx_edges = _coordinate_edges(self._frequency_x)
        fy_edges = _coordinate_edges(self._frequency_y)
        rect = QRectF(
            float(fx_edges[0]),
            float(fy_edges[0]),
            float(fx_edges[-1] - fx_edges[0]),
            float(fy_edges[-1] - fy_edges[0]),
        )
        self.fft_item.setImage(magnitude, autoLevels=True)
        self.fft_item.setRect(rect)
        self.fft_plot.setLabel(
            "bottom",
            self._frequency_label("x"),
        )
        self.fft_plot.setLabel(
            "left",
            self._frequency_label("y"),
        )
        self._rebuild_mask()
        overlay = np.zeros((*self._allowed_mask.shape, 4), dtype=np.uint8)
        selected = (
            ~self._allowed_mask
            if self.mask_effect() == "remove"
            else self._allowed_mask
        )
        color = (220, 35, 35) if self.mask_effect() == "remove" else (20, 160, 70)
        overlay[selected, :3] = color
        overlay[selected, 3] = 95
        self.mask_item.setImage(overlay, autoLevels=False)
        self.mask_item.setRect(rect)

    def _frequency_label(self, axis: str) -> str:
        units = self.stack.axis_units(axis).strip()
        return f"k{axis} (1/{units})" if units else f"k{axis} (cycles/pixel)"

    def mask_effect(self) -> str:
        return str(self.cmb_effect.currentData())

    def drawing_tool(self) -> str:
        return str(self.cmb_tool.currentData())

    def set_layer(self, layer: int) -> None:
        self.current_layer = int(layer)
        self._load_layer()

    def clear_mask(self, *_args) -> None:
        self._shapes.clear()
        self._clear_shape_items()
        self._filtered_image = None
        self.btn_save.setEnabled(False)
        self._update_frequency_display()

    def undo_shape(self) -> None:
        if self._shapes:
            self._shapes.pop()
            item = self._shape_items.pop() if self._shape_items else None
            if item is not None:
                self.fft_plot.removeItem(item)
            self._filtered_image = None
            self.btn_save.setEnabled(False)
            self._update_frequency_display()

    def _clear_shape_items(self) -> None:
        for item in list(self._shape_items):
            self.fft_plot.removeItem(item)
        self._shape_items.clear()

    def _add_shape(self, shape: dict) -> None:
        self._shapes.append(deepcopy(shape))
        self._add_shape_item(self._shapes[-1])

    def _add_shape_item(self, shape: dict) -> None:
        shape_type = str(shape.get("type", ""))
        pen = pg.mkPen("#ffeb3b", width=2.2)
        hover_pen = pg.mkPen("#fff59d", width=3)
        if shape_type == "circle":
            center_x, center_y = shape["center"]
            radius = float(shape["radius"])
            if radius <= 0.0:
                return
            item = pg.CircleROI(
                [center_x - radius, center_y - radius],
                radius=radius,
                pen=pen,
                hoverPen=hover_pen,
                movable=True,
            )
        else:
            points = np.asarray(shape.get("points", []), dtype=np.float64)
            if points.shape[0] < 3:
                return
            item = pg.PolyLineROI(
                points.tolist(),
                closed=True,
                pen=pen,
                hoverPen=hover_pen,
                movable=True,
            )
        item.setZValue(30)
        item._pyathina_fft_shape_type = shape_type  # type: ignore[attr-defined]
        item.sigRegionChanged.connect(
            lambda *_args, roi=item: self._shape_item_changed(roi)
        )
        item.sigRegionChangeFinished.connect(
            lambda *_args, roi=item: self._shape_item_changed(
                roi,
                immediate=True,
            )
        )
        self._shape_items.append(item)
        self.fft_plot.addItem(item)

    def _shape_item_changed(
        self,
        item: pg.ROI,
        *,
        immediate: bool = False,
    ) -> None:
        try:
            index = self._shape_items.index(item)
        except ValueError:
            return
        if index >= len(self._shapes):
            return
        self._shapes[index] = self._shape_from_item(item)
        self._filtered_image = None
        self.btn_save.setEnabled(False)
        self._refresh_mask_after_shape_edit()

    def _shape_from_item(self, item: pg.ROI) -> dict:
        shape_type = getattr(item, "_pyathina_fft_shape_type", "")
        state = item.getState()
        if shape_type == "circle":
            size = state["size"]
            center_local = pg.Point(
                float(size.x()) / 2.0,
                float(size.y()) / 2.0,
            )
            edge_local = pg.Point(float(size.x()), float(size.y()) / 2.0)
            center = item.mapToParent(center_local)
            edge = item.mapToParent(edge_local)
            radius = float(
                np.hypot(
                    float(edge.x()) - float(center.x()),
                    float(edge.y()) - float(center.y()),
                )
            )
            return {
                "type": "circle",
                "center": [float(center.x()), float(center.y())],
                "radius": radius,
            }
        points = []
        for point in state.get("points", []):
            mapped = item.mapToParent(point)
            points.append([float(mapped.x()), float(mapped.y())])
        return {"type": "freehand", "points": points}

    def _refresh_mask_after_shape_edit(self) -> None:
        self._update_frequency_display()

    def _scene_point_hits_shape(self, scene_point) -> bool:
        for item in self.graphics.scene().items(scene_point):
            current = item
            while current is not None:
                if current in self._shape_items:
                    return True
                current = current.parentItem()
        return False

    def _rebuild_mask(self) -> None:
        selected = np.zeros(self.stack.shape2d, dtype=bool)
        grid_x, grid_y = np.meshgrid(
            self._frequency_x,
            self._frequency_y,
        )
        for shape in self._shapes:
            if shape["type"] == "circle":
                center_x, center_y = shape["center"]
                radius = float(shape["radius"])
                selected |= (
                    (grid_x - center_x) ** 2
                    + (grid_y - center_y) ** 2
                    <= radius**2
                )
            else:
                selected |= self._polygon_mask(shape["points"])
        selected = _conjugate_symmetric_mask(selected)
        self._allowed_mask = (
            ~selected if self.mask_effect() == "remove" else selected
        )

    def _polygon_mask(self, points) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64)
        if points.shape[0] < 3:
            return np.zeros(self.stack.shape2d, dtype=bool)
        x = self._frequency_x
        y = self._frequency_y
        grid_x, grid_y = np.meshgrid(x, y)
        inside = np.zeros(grid_x.shape, dtype=bool)
        x0, y0 = points[-1]
        for x1, y1 in points:
            crossing = (y1 > grid_y) != (y0 > grid_y)
            denominator = y0 - y1
            denominator = denominator if abs(denominator) > 1e-300 else 1e-300
            boundary = (x0 - x1) * (grid_y - y1) / denominator + x1
            inside ^= crossing & (grid_x < boundary)
            x0, y0 = x1, y1
        return inside

    def apply_filtering(self) -> np.ndarray:
        self._rebuild_mask()
        filtered_spectrum = self._spectrum * self._allowed_mask
        reconstructed = np.fft.ifft2(
            np.fft.ifftshift(filtered_spectrum)
        )
        self._filtered_image = np.real(reconstructed)
        self.image_item.setImage(self._filtered_image, autoLevels=True)
        self.btn_save.setEnabled(True)
        retained = 100.0 * float(np.mean(self._allowed_mask))
        self.status.setText(
            f"Filtering preview applied. {retained:.2f}% of Fourier "
            "components are retained."
        )
        return self._filtered_image

    def save_image(self) -> None:
        if self._filtered_image is None:
            self.apply_filtering()
        result = filtered_image_stack(
            self.stack,
            self.current_layer,
            self._filtered_image,
        )
        details = {
            "source_layer": int(self.current_layer),
            "mask_effect": self.mask_effect(),
            "conjugate_symmetric": True,
            "retained_fraction": float(np.mean(self._allowed_mask)),
            "shapes": deepcopy(self._shapes),
            "frequency_units": {
                "x": self._frequency_label("x"),
                "y": self._frequency_label("y"),
            },
        }
        self.save_requested.emit(self.item_id, result, details)
        self.btn_save.setEnabled(False)

    def eventFilter(self, watched, event) -> bool:
        if watched is not self.graphics.viewport():
            return super().eventFilter(watched, event)
        tool = self.drawing_tool()
        if tool == "navigate":
            return super().eventFilter(watched, event)
        if event.type() not in {
            QEvent.Type.MouseButtonPress,
            QEvent.Type.MouseMove,
            QEvent.Type.MouseButtonRelease,
        }:
            return super().eventFilter(watched, event)
        scene_point = self.graphics.mapToScene(event.position().toPoint())
        if (
            event.type() == QEvent.Type.MouseButtonPress
            and event.button() == Qt.MouseButton.LeftButton
        ):
            if not self.fft_plot.sceneBoundingRect().contains(scene_point):
                return super().eventFilter(watched, event)
            if self._scene_point_hits_shape(scene_point):
                return super().eventFilter(watched, event)
            point = self.fft_plot.vb.mapSceneToView(scene_point)
            self._drawing = True
            self._drawing_points = [(float(point.x()), float(point.y()))]
            self.drawing_curve.show()
            event.accept()
            return True
        if not self._drawing:
            return super().eventFilter(watched, event)
        point = self.fft_plot.vb.mapSceneToView(scene_point)
        current = (float(point.x()), float(point.y()))
        if event.type() == QEvent.Type.MouseMove:
            if tool == "freehand":
                self._drawing_points.append(current)
                preview = self._drawing_points
            else:
                preview = self._circle_preview(
                    self._drawing_points[0],
                    current,
                )
            self.drawing_curve.setData(
                [value[0] for value in preview],
                [value[1] for value in preview],
            )
            event.accept()
            return True
        if (
            event.type() == QEvent.Type.MouseButtonRelease
            and event.button() == Qt.MouseButton.LeftButton
        ):
            if tool == "circle":
                start = self._drawing_points[0]
                radius = float(
                    np.hypot(
                        current[0] - start[0],
                        current[1] - start[1],
                    )
                )
                if radius > 0.0:
                    self._add_shape(
                        {
                            "type": "circle",
                            "center": [start[0], start[1]],
                            "radius": radius,
                        }
                    )
            elif len(self._drawing_points) >= 3:
                self._drawing_points.append(current)
                self._add_shape(
                    {
                        "type": "freehand",
                        "points": [
                            [float(x), float(y)]
                            for x, y in self._drawing_points
                        ],
                    }
                )
            self._drawing = False
            self._drawing_points = []
            self.drawing_curve.hide()
            self._filtered_image = None
            self.btn_save.setEnabled(False)
            self._update_frequency_display()
            event.accept()
            return True
        return super().eventFilter(watched, event)

    @staticmethod
    def _circle_preview(
        center: tuple[float, float],
        edge: tuple[float, float],
    ) -> list[tuple[float, float]]:
        radius = float(np.hypot(edge[0] - center[0], edge[1] - center[1]))
        angles = np.linspace(0.0, 2.0 * np.pi, 65)
        return [
            (
                center[0] + radius * float(np.cos(angle)),
                center[1] + radius * float(np.sin(angle)),
            )
            for angle in angles
        ]

    def closeEvent(self, event) -> None:
        try:
            self.graphics.viewport().removeEventFilter(self)
            self.graphics.viewport().removeEventFilter(self._layer_wheel_filter)
        except RuntimeError:
            pass
        self._clear_shape_items()
        self.closed.emit(self)
        super().closeEvent(event)
