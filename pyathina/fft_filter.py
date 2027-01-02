"""Interactive Fourier-domain filtering for calibrated athina images."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QEvent, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QAction, QKeySequence
from PyQt6.QtWidgets import (
    QComboBox,
    QMainWindow,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from pyathina.theme import apply_plot_theme, set_label_role
from pyathina.toolbar import Toolbar, ToolButton, captioned
from pyathina.image_operations import (
    angle_period,
    angles_wrap,
    frequency_axis,
    frequency_units,
    mean_direction,
    period_record,
    select_stack_layers,
)
from pyathina.models import ImageStack, is_uneven
from pyathina.plain_text import plain_label
from pyathina.qt_signals import signals_blocked
from pyathina.viewer import (
    FiniteLevelsImageItem,
    VisibleHistogramImageItem,
    _coord_edges,
    image_axis_items,
    install_layer_wheel_control,
    put_x_axis_on_top,
)


SHAPE_CHOICES = (
    ("Navigate (pan/zoom)", "navigate"),
    ("Circle", "circle"),
    ("Ellipse", "ellipse"),
    ("Rectangle", "rectangle"),
    ("Freehand", "freehand"),
)
_MIRROR_NOTE = (
    " Selections are mirrored through the centre automatically, so the "
    "filtered image stays real."
)
SHAPE_HINTS = {
    "navigate": "Choose a shape to draw on the FFT, or pan and zoom it here."
    + _MIRROR_NOTE,
    "circle": "Circle: press at the centre and drag outwards." + _MIRROR_NOTE,
    "ellipse": "Ellipse: drag from one corner of its bounding box to the "
    "opposite corner." + _MIRROR_NOTE,
    "rectangle": "Rectangle: drag from one corner to the opposite corner."
    + _MIRROR_NOTE,
    "freehand": "Freehand: click to start, move the mouse to trace the "
    "outline, click again to stop. The outline is closed from the last "
    "point back to the first, selecting the whole enclosed area. Esc "
    "cancels." + _MIRROR_NOTE,
}


def _shape_bounds(shape: dict) -> tuple[float, float, float, float]:
    """Return (x0, y0, x1, y1) of an ellipse or rectangle shape."""
    x0, y0, x1, y1 = (float(value) for value in shape["bounds"])
    return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)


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
        stack_provider: Callable[[], ImageStack | None] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.item_id = str(item_id)
        self.stack = stack
        # The dataset's values as they are now: Apply and Save take them.
        self._stack_provider = stack_provider
        self.current_layer = max(
            0,
            min(int(initial_layer), stack.n_images - 1),
        )
        self._shapes: list[dict] = []
        self._shape_items: list[pg.ROI] = []
        self._drawing = False
        self._drawing_points: list[tuple[float, float]] = []
        self._filtered_image: np.ndarray | None = None
        self._applied_text = ""  # what the status line says of a filter
        self._spectrum: np.ndarray | None = None
        self._frequency_x = np.array([], dtype=np.float64)
        self._frequency_y = np.array([], dtype=np.float64)
        self._allowed_mask = np.ones(stack.shape2d, dtype=bool)

        self.setWindowTitle(f"FFT filtering - {stack.name}")
        self.resize(1280, 760)
        panel = QWidget()
        layout = QVBoxLayout(panel)
        self.cmb_effect = QComboBox()
        self.cmb_effect.addItem("Remove selected frequencies", "remove")
        self.cmb_effect.addItem("Allow only selected frequencies", "allow")
        self.cmb_tool = QComboBox()
        for label, value in SHAPE_CHOICES:
            self.cmb_tool.addItem(label, value)
        self.cmb_tool.setToolTip(
            "Shape to draw on the FFT. Navigate pans and zooms instead."
        )
        self.spin_layer = QSpinBox()
        self.spin_layer.setRange(0, max(0, stack.n_images - 1))
        self.spin_layer.setValue(self.current_layer)
        self.btn_undo = ToolButton("Undo shape", "undo")
        self.btn_clear = ToolButton("Clear mask", "clear")
        self.btn_apply = ToolButton("Apply", "check", tooltip="Apply filtering")
        self.btn_save = ToolButton(
            "Save image", "save", primary=True,
            tooltip="Save the filtered image to the Data Browser",
        )
        self.btn_save.setEnabled(False)
        self.layer_field = captioned(self.spin_layer, "Layer")
        self.layer_field.setVisible(stack.n_images > 1)
        self.toolbar = Toolbar()
        self.toolbar.add_group(
            captioned(self.cmb_effect, "Mask"),
            captioned(self.cmb_tool, "Shape"),
            self.layer_field,
        )
        self.toolbar.add_group(self.btn_undo, self.btn_clear)
        self.toolbar.add_end(self.btn_apply, self.btn_save)

        self.graphics = pg.GraphicsLayoutWidget()
        apply_plot_theme(self.graphics)
        self.image_plot = self.graphics.addPlot(
            row=0,
            col=0,
            title="Image",
            axisItems=image_axis_items("left", "top"),
        )
        self.fft_plot = self.graphics.addPlot(
            row=0,
            col=1,
            title="FFT magnitude and mask",
            axisItems=image_axis_items("left", "top"),
        )
        for plot in (self.image_plot, self.fft_plot):
            plot.invertY(True)
            put_x_axis_on_top(plot)
            plot.setAspectLocked(False)
        self.image_item = VisibleHistogramImageItem(axisOrder="row-major")
        self.fft_item = FiniteLevelsImageItem(axisOrder="row-major")
        self.mask_item = FiniteLevelsImageItem(axisOrder="row-major")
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
        self.status = plain_label(SHAPE_HINTS["navigate"])
        self.status.setWordWrap(True)
        set_label_role(self.status, "hint")
        layout.addWidget(self.toolbar)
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
        # Switching between remove/allow keeps the drawn shapes; only
        # "Clear mask" removes them.
        self.cmb_effect.currentIndexChanged.connect(self._mask_effect_changed)
        self.cmb_tool.currentIndexChanged.connect(self._drawing_tool_changed)
        # Freehand outlines follow the mouse without a pressed button.
        self.graphics.viewport().setMouseTracking(True)
        cancel_action = QAction(self)
        cancel_action.setShortcut(QKeySequence(Qt.Key.Key_Escape))
        cancel_action.setShortcutContext(
            Qt.ShortcutContext.WindowShortcut
        )
        cancel_action.triggered.connect(self.cancel_drawing)
        self.addAction(cancel_action)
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
        # Of angles their unit vectors are filtered, as Filter smooths them:
        # 179° and -179° are next to each other, not 358° apart. Where no two
        # neighbours are that far apart (the phase of a thin object), the
        # numbers are amounts, whose background can be taken off.
        # (The jumps are asked of this layer: those of the others change
        # nothing in it. Whether the numbers are directions at all is asked of
        # the dataset: a layer of an unwrapped phase may lie within one turn.)
        layer = select_stack_layers(self.stack, [self.current_layer], source_name=self.stack.name)
        self._period = angle_period(self.stack) if angles_wrap(layer) else None
        if self._period is not None:
            turn = 2.0 * np.pi / self._period
            values = np.asarray(self.stack.data)
            self._positive = not np.any(values[np.isfinite(values)] < 0.0)
            mean = np.mean(np.exp(1j * turn * finite)) if finite.size else 1.0 + 0.0j
            if finite.size:
                filled = mean_direction(mean.real, mean.imag, self._period, positive=self._positive)
                fill_value = float(np.nan_to_num(filled))
        sanitized = np.nan_to_num(
            image,
            nan=fill_value,
            posinf=fill_value,
            neginf=fill_value,
        )
        self._source_image = sanitized
        # Pixels without a value take part as the layer's mean and have no
        # value in the filtered image either.
        self._without_value = ~np.isfinite(image)
        amounts = sanitized
        if self._period is not None:
            amounts = np.where(self._without_value, mean, np.exp(1j * turn * sanitized))
        self._spectrum = np.fft.fftshift(np.fft.fft2(amounts))
        # Along an axis whose coordinates run downward the frequencies run
        # downward too, so the transform is shown as the image is.
        self._frequency_x = frequency_axis(self.stack.x_coords, sanitized.shape[1])
        self._frequency_y = frequency_axis(self.stack.y_coords, sanitized.shape[0])
        x_edges = _coord_edges(self.stack.x_coords)
        y_edges = _coord_edges(self.stack.y_coords)
        self.image_item.setImage(sanitized, autoLevels=True)
        self.image_item.setRect(
            QRectF(
                float(x_edges[0]),
                float(y_edges[0]),
                float(x_edges[-1] - x_edges[0]),
                float(y_edges[-1] - y_edges[0]),
            )
        )
        self.image_item.set_axes(self.stack.x_coords, self.stack.y_coords)
        self.image_plot.setLabel("top", self.stack.axis_label("x"))
        self.image_plot.setLabel("left", self.stack.axis_label("y"))
        self.cancel_drawing()  # an outline begun on another spectrum
        self._shapes.clear()
        self._clear_shape_items()
        self._filtered_image = None
        self.btn_save.setEnabled(False)
        self._update_frequency_display()
        self.image_plot.autoRange()
        self.fft_plot.autoRange()

    def _update_frequency_display(self) -> None:
        if self._applied_text and self.status.text() == self._applied_text:
            # The image is shown unfiltered again.
            self.status.setText(SHAPE_HINTS.get(self.drawing_tool(), ""))
        self.image_item.setImage(self._source_image, autoLevels=True)
        # Of small values (a current in A) the logarithm of 1 + |F| is |F|
        # itself, and only the centre was seen: they are stretched for it.
        magnitude = np.abs(self._spectrum)
        magnitude = np.log1p(magnitude / (min(1.0, 1e-7 * float(magnitude.max())) or 1.0))
        fx_edges = _coord_edges(self._frequency_x)
        fy_edges = _coord_edges(self._frequency_y)
        rect = QRectF(
            float(fx_edges[0]),
            float(fy_edges[0]),
            float(fx_edges[-1] - fx_edges[0]),
            float(fy_edges[-1] - fy_edges[0]),
        )
        self.fft_item.setImage(magnitude, autoLevels=True)
        self.fft_item.setRect(rect)
        self.fft_plot.setLabel(
            "top",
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
        values = self.stack.x_coords if axis == "x" else self.stack.y_coords
        # On an uneven axis a period is no one frequency (a wave of 0.5 per eV
        # lies at two places): the transform goes by the rows and columns.
        steps = ", by the mean step" if is_uneven(values) else ""
        if not units and frequency_units(values, "", axis) == "1/px":
            return f"k{axis} (cycles/pixel{steps})"
        return f"k{axis} ({frequency_units(values, units, axis)}{steps})"

    def mask_effect(self) -> str:
        return str(self.cmb_effect.currentData())

    def drawing_tool(self) -> str:
        return str(self.cmb_tool.currentData())

    def _drawing_tool_changed(self, *_args) -> None:
        self.cancel_drawing()
        self.status.setText(SHAPE_HINTS.get(self.drawing_tool(), ""))

    def cancel_drawing(self) -> None:
        """Discard a shape that is still being drawn."""
        self._drawing = False
        self._drawing_points = []
        # Forget the old outline so it cannot flash up on the next start.
        self.drawing_curve.setData([], [])
        self.drawing_curve.hide()

    def _start_drawing(self, point) -> None:
        self._drawing = True
        self._drawing_points = [point]
        self.drawing_curve.setData([point[0]], [point[1]])
        self.drawing_curve.show()

    def _mask_effect_changed(self, *_args) -> None:
        self._filtered_image = None
        self.btn_save.setEnabled(False)
        self._update_frequency_display()


    def _show_stack(self, stack: ImageStack) -> bool:
        """Go on with the dataset's values as they are now. The mask stays
        with its frequencies; False when these or their units changed: it is
        to be drawn again."""
        shapes = list(self._shapes)
        frequencies = self._frequency_x, self._frequency_y
        labels = [self._frequency_label(axis) for axis in "xy"]
        self.stack = stack
        self.current_layer = min(self.current_layer, stack.n_images - 1)
        with signals_blocked(self.spin_layer):
            self.spin_layer.setRange(0, max(0, stack.n_images - 1))
            self.spin_layer.setValue(self.current_layer)
        self.layer_field.setVisible(stack.n_images > 1)
        self._load_layer()
        if not (
            np.array_equal(frequencies[0], self._frequency_x)
            and np.array_equal(frequencies[1], self._frequency_y)
            and labels == [self._frequency_label(axis) for axis in "xy"]
        ):
            return not shapes
        for shape in shapes:
            self._add_shape(shape)
        self._update_frequency_display()
        return True

    def set_layer(self, layer: int) -> None:
        self.current_layer = int(layer)
        drawn = bool(self._shapes) or self._drawing
        self._load_layer()
        if drawn:
            self.status.setText("This layer is shown unfiltered. Draw the mask again.")

    def clear_mask(self, *_args) -> None:
        self.cancel_drawing()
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
        elif shape_type in {"ellipse", "rectangle"}:
            x0, y0, x1, y1 = _shape_bounds(shape)
            if x1 <= x0 or y1 <= y0:
                return
            roi_type = pg.EllipseROI if shape_type == "ellipse" else pg.RectROI
            item = roi_type(
                [x0, y0],
                [x1 - x0, y1 - y0],
                pen=pen,
                hoverPen=hover_pen,
                movable=True,
                rotatable=False,
            )
            # Masks are axis-aligned: keep resizing, drop rotation.
            for handle in list(item.getHandles()):
                if handle.typ == "r":
                    item.removeHandle(handle)
            if not any(handle.typ == "s" for handle in item.getHandles()):
                item.addScaleHandle([1, 1], [0, 0])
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
        if shape_type in {"ellipse", "rectangle"}:
            pos = state["pos"]
            size = state["size"]
            return {
                "type": shape_type,
                "bounds": [
                    float(pos.x()),
                    float(pos.y()),
                    float(pos.x()) + float(size.x()),
                    float(pos.y()) + float(size.y()),
                ],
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
            elif shape["type"] == "ellipse":
                x0, y0, x1, y1 = _shape_bounds(shape)
                center_x, center_y = (x0 + x1) / 2.0, (y0 + y1) / 2.0
                radius_x, radius_y = (x1 - x0) / 2.0, (y1 - y0) / 2.0
                if radius_x > 0.0 and radius_y > 0.0:
                    selected |= (
                        ((grid_x - center_x) / radius_x) ** 2
                        + ((grid_y - center_y) / radius_y) ** 2
                        <= 1.0
                    )
            elif shape["type"] == "rectangle":
                x0, y0, x1, y1 = _shape_bounds(shape)
                selected |= (
                    (grid_x >= x0)
                    & (grid_x <= x1)
                    & (grid_y >= y0)
                    & (grid_y <= y1)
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

    def apply_filtering(self) -> np.ndarray | None:
        """Filter the layer, with the dataset's values as they are now
        (processed since the window opened, it was filtered as it had been);
        None, and why in the status line, when that cannot be done."""
        try:
            present = self._stack_provider() if self._stack_provider is not None else None
        except ValueError as exc:
            self.status.setText(str(exc))
            return None
        changed = present is not None and present is not self.stack  # None: no longer there
        if changed and not self._show_stack(present):
            self.status.setText(
                "The dataset changed, its size or axes too: its current data are shown. "
                "Draw the mask again."
            )
            return None
        self._rebuild_mask()
        filtered_spectrum = self._spectrum * self._allowed_mask
        reconstructed = np.fft.ifft2(
            np.fft.ifftshift(filtered_spectrum)
        )
        if self._period is None:
            self._filtered_image = np.array(np.real(reconstructed), dtype=np.float64)
        else:
            # The mask is the same at k and -k: it filters the cosines (the
            # real part) and the sines (the imaginary part) each on their own.
            self._filtered_image = np.array(mean_direction(
                reconstructed.real, reconstructed.imag, self._period, positive=self._positive
            ))
        self._filtered_image[self._without_value] = np.nan
        self.image_item.setImage(self._filtered_image, autoLevels=True)
        self.btn_save.setEnabled(True)
        retained = 100.0 * float(np.mean(self._allowed_mask))
        self._applied_text = (
            ("The dataset changed: its current data are filtered. " if changed else "")
            + f"Filtering preview applied. {retained:.2f}% of Fourier "
            "components are retained."
            + (
                " Zero frequency is removed: what is left of the angles is no direction."
                if self._period is not None
                and not self._allowed_mask[tuple(size // 2 for size in self._allowed_mask.shape)]
                else ""
            )
        )
        self.status.setText(self._applied_text)
        return self._filtered_image

    def save_image(self) -> None:
        if self.apply_filtering() is None:  # again: the dataset may have changed since
            return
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
            **period_record(self._period),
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
            QEvent.Type.MouseButtonDblClick,
            QEvent.Type.MouseMove,
            QEvent.Type.MouseButtonRelease,
        }:
            return super().eventFilter(watched, event)
        scene_point = self.graphics.mapToScene(event.position().toPoint())
        point = self.fft_plot.vb.mapSceneToView(scene_point)
        current = (float(point.x()), float(point.y()))
        if tool == "freehand":
            return self._freehand_event(event, scene_point, current) or (
                super().eventFilter(watched, event)
            )
        return self._drag_shape_event(tool, event, scene_point, current) or (
            super().eventFilter(watched, event)
        )

    def _starts_new_shape(self, event, scene_point) -> bool:
        return (
            event.button() == Qt.MouseButton.LeftButton
            and self.fft_plot.sceneBoundingRect().contains(scene_point)
            and not self._scene_point_hits_shape(scene_point)
        )

    def _freehand_event(self, event, scene_point, current) -> bool:
        """Click to start, move to trace, click again to stop.

        Stopping joins the last point to the first, so the whole enclosed
        area is selected.
        """
        kind = event.type()
        if kind in {
            QEvent.Type.MouseButtonPress,
            QEvent.Type.MouseButtonDblClick,
        }:
            if event.button() != Qt.MouseButton.LeftButton:
                return False
            if not self._drawing:
                if not self._starts_new_shape(event, scene_point):
                    return False
                self._start_drawing(current)
            else:
                self._finish_freehand(current)
            event.accept()
            return True
        if not self._drawing:
            return False
        if kind == QEvent.Type.MouseMove:
            self._drawing_points.append(current)
            # Preview the closed outline that will be selected.
            self._show_drawing_preview(
                self._drawing_points + [self._drawing_points[0]]
            )
            event.accept()
            return True
        if kind == QEvent.Type.MouseButtonRelease:
            event.accept()
            return True
        return False

    def _finish_freehand(self, current) -> None:
        points = self._drawing_points + [current]
        self.cancel_drawing()
        # Drop repeated points so tiny jitter does not create empty edges.
        unique = [points[0]]
        for point in points[1:]:
            if point != unique[-1]:
                unique.append(point)
        if len(unique) >= 3:
            self._finish_shape(
                {
                    "type": "freehand",
                    "points": [[float(x), float(y)] for x, y in unique],
                }
            )

    def _drag_shape_event(self, tool, event, scene_point, current) -> bool:
        """Circle: drag from the centre. Ellipse/rectangle: corner to corner."""
        kind = event.type()
        if kind in {
            QEvent.Type.MouseButtonPress,
            QEvent.Type.MouseButtonDblClick,
        }:
            if not self._starts_new_shape(event, scene_point):
                return False
            self._start_drawing(current)
            event.accept()
            return True
        if not self._drawing:
            return False
        start = self._drawing_points[0]
        if kind == QEvent.Type.MouseMove:
            self._show_drawing_preview(self._shape_outline(tool, start, current))
            event.accept()
            return True
        if (
            kind == QEvent.Type.MouseButtonRelease
            and event.button() == Qt.MouseButton.LeftButton
        ):
            self.cancel_drawing()
            if tool == "circle":
                radius = float(
                    np.hypot(current[0] - start[0], current[1] - start[1])
                )
                if radius > 0.0:
                    self._finish_shape(
                        {
                            "type": "circle",
                            "center": [start[0], start[1]],
                            "radius": radius,
                        }
                    )
            else:
                bounds = [
                    min(start[0], current[0]),
                    min(start[1], current[1]),
                    max(start[0], current[0]),
                    max(start[1], current[1]),
                ]
                if bounds[2] > bounds[0] and bounds[3] > bounds[1]:
                    self._finish_shape({"type": tool, "bounds": bounds})
            event.accept()
            return True
        return False

    def _show_drawing_preview(self, points) -> None:
        self.drawing_curve.setData(
            [value[0] for value in points],
            [value[1] for value in points],
        )

    def _finish_shape(self, shape: dict) -> None:
        self._add_shape(shape)
        self._filtered_image = None
        self.btn_save.setEnabled(False)
        self._update_frequency_display()

    @classmethod
    def _shape_outline(cls, tool, start, current):
        if tool == "circle":
            return cls._circle_preview(start, current)
        x0, x1 = sorted((start[0], current[0]))
        y0, y1 = sorted((start[1], current[1]))
        if tool == "ellipse":
            angles = np.linspace(0.0, 2.0 * np.pi, 65)
            return [
                (
                    (x0 + x1) / 2.0 + (x1 - x0) / 2.0 * float(np.cos(angle)),
                    (y0 + y1) / 2.0 + (y1 - y0) / 2.0 * float(np.sin(angle)),
                )
                for angle in angles
            ]
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]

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

    def set_dataset_name(self, name: str) -> None:
        """The dataset was renamed (the window works on it by its id)."""
        self.setWindowTitle(f"FFT filtering - {name}")

    def closeEvent(self, event) -> None:
        try:
            self.graphics.viewport().removeEventFilter(self)
            self.graphics.viewport().removeEventFilter(self._layer_wheel_filter)
        except RuntimeError:
            pass
        self._clear_shape_items()
        self.closed.emit(self)
        super().closeEvent(event)
