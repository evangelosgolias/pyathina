"""Interactive image rotation, as Igor athina's "Image rotation" panel.

An angle slider from -180° to 180° (counter-clockwise as displayed), an
angle box, a "Flip y-axis" switch and a preview of the rotated layer. Save
copy makes ``<name>_rot``; Overwrite replaces the dataset (Restore from
backup undoes it). The rotation itself is
:func:`pyathina.image_operations.rotate_stack`.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QEvent, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QAction, QKeySequence
from PyQt6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QLabel,
    QMainWindow,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from pyathina.image_operations import rotate_stack, rotated_shape, select_stack_layers
from pyathina.models import ImageStack
from pyathina.theme import apply_plot_theme, set_label_role
from pyathina.toolbar import Toolbar, ToolButton, captioned
from pyathina.viewer import (
    image_axis_items,
    install_layer_wheel_control,
    put_x_axis_on_top,
)
from pyathina.ui_features import set_spin_box_width

# The slider moves in tenths of a degree.
SLIDER_STEPS_PER_DEGREE = 10
# Larger results are not shown while the slider moves, unless the image itself
# is that large.
PREVIEW_PIXELS = 64_000_000
PREVIEW_DELAY_MS = 30


def _preview_values(values) -> np.ndarray:
    """What the preview draws: the values, or the magnitude of complex ones."""
    values = np.asarray(values)
    return np.abs(values) if np.iscomplexobj(values) else values


def _coordinate_edges(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 1:
        return np.array([values[0] - 0.5, values[0] + 0.5])
    middle = 0.5 * (values[:-1] + values[1:])
    first = values[0] - (middle[0] - values[0])
    last = values[-1] + (values[-1] - middle[-1])
    return np.concatenate([[first], middle, [last]])


class ImageRotationWindow(QMainWindow):
    """Rotate an image or stack by any angle, with a live preview."""

    save_copy_requested = pyqtSignal(str, float, bool)
    overwrite_requested = pyqtSignal(str, float, bool)
    closed = pyqtSignal(object)

    def __init__(
        self,
        item_id: str,
        stack: ImageStack,
        *,
        name: str = "",
        initial_layer: int = 0,
        levels: tuple[float, float] | None = None,
        colormap: pg.ColorMap | None = None,
        stack_provider: Callable[[], ImageStack | None] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.item_id = str(item_id)
        self.stack = stack
        # The dataset's current data: replaced data (Restore from backup,
        # an in-place operation) are noticed by refresh_source().
        self._stack_provider = stack_provider
        self.name = str(name or stack.name)
        self.current_layer = max(0, min(int(initial_layer), stack.n_images - 1))
        self._levels = levels
        self._syncing = False
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(PREVIEW_DELAY_MS)
        self._preview_timer.timeout.connect(self.update_preview)

        self.setWindowTitle(f"Rotate image - {self.name}")
        self.resize(560, 600)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(
            -180 * SLIDER_STEPS_PER_DEGREE, 180 * SLIDER_STEPS_PER_DEGREE
        )
        self.slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.slider.setTickInterval(45 * SLIDER_STEPS_PER_DEGREE)
        self.slider.setSingleStep(SLIDER_STEPS_PER_DEGREE)
        self.slider.setPageStep(15 * SLIDER_STEPS_PER_DEGREE)
        self.slider.setMinimumWidth(220)
        self.slider.setToolTip(
            "Rotation angle, counter-clockwise; arrow keys move 1°, "
            "Page Up/Down 15°."
        )
        self.spin_angle = QDoubleSpinBox()
        self.spin_angle.setRange(-180.0, 180.0)
        self.spin_angle.setDecimals(2)
        self.spin_angle.setSingleStep(0.5)
        self.spin_angle.setSuffix("°")
        self.spin_angle.setKeyboardTracking(False)
        set_spin_box_width(self.spin_angle, 92)
        self.chk_flip = QCheckBox("Flip y-axis")
        self.chk_flip.setToolTip(
            "Reverse the rows before rotating (Igor athina's Flip y-axis)."
        )
        self.spin_layer = QSpinBox()
        self.spin_layer.setRange(0, max(0, stack.n_images - 1))
        self.spin_layer.setValue(self.current_layer)
        self.spin_layer.setToolTip(
            "Layer shown in the preview; Save copy and Overwrite rotate "
            "every layer."
        )
        self.btn_reset = ToolButton(
            "Reset", "undo", tooltip="Angle 0°, no flip"
        )
        self.btn_save_copy = ToolButton(
            "Save copy", "save", primary=True,
            tooltip=f"Save the rotated data as a new dataset {self.name}_rot",
        )
        self.btn_overwrite = ToolButton(
            "Overwrite", "check",
            tooltip="Replace the dataset with the rotated data; Restore "
            "from backup undoes it",
        )
        self.layer_field = captioned(self.spin_layer, "Layer")
        self.layer_field.setVisible(stack.n_images > 1)
        self.toolbar = Toolbar()
        self.toolbar.add_group(
            captioned(self.slider, "Angle (counter-clockwise)"),
            captioned(self.spin_angle, "Angle"),
        )
        self.toolbar.add_group(self.chk_flip, self.layer_field)
        self.toolbar.add_end(self.btn_reset, self.btn_save_copy, self.btn_overwrite)

        self.graphics = pg.GraphicsLayoutWidget()
        apply_plot_theme(self.graphics)
        self.plot = self.graphics.addPlot(
            row=0,
            col=0,
            axisItems=image_axis_items("left", "top"),
        )
        self.plot.invertY(True)
        put_x_axis_on_top(self.plot)
        self.plot.setAspectLocked(True)
        self.image_item = pg.ImageItem(axisOrder="row-major")
        if colormap is not None:
            self.image_item.setColorMap(colormap)
        self.plot.addItem(self.image_item)
        self.plot.setLabel("top", stack.axis_label("x"))
        self.plot.setLabel("left", stack.axis_label("y"))
        self.status = QLabel("")
        set_label_role(self.status, "hint")
        self.status.setWordWrap(True)

        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.graphics, stretch=1)
        layout.addWidget(self.status)
        self.setCentralWidget(panel)

        close_action = QAction(self)
        close_action.setShortcut(QKeySequence(Qt.Key.Key_Escape))
        close_action.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        close_action.triggered.connect(self.close)
        self.addAction(close_action)
        self._layer_wheel_filter = install_layer_wheel_control(
            self.graphics,
            lambda step: self.spin_layer.setValue(self.spin_layer.value() + step),
            enabled=lambda: self.stack.n_images > 1,
        )

        self.slider.valueChanged.connect(self._slider_changed)
        self.spin_angle.valueChanged.connect(self._spin_changed)
        self.chk_flip.toggled.connect(self._schedule_preview)
        self.spin_layer.valueChanged.connect(self._layer_changed)
        self.btn_reset.clicked.connect(self.reset)
        self.btn_save_copy.clicked.connect(self._request_save_copy)
        self.btn_overwrite.clicked.connect(self._request_overwrite)
        self.update_preview()
        self.plot.autoRange()

    # ------------------------------------------------------------- state
    def angle(self) -> float:
        return float(self.spin_angle.value())

    def flip_y(self) -> bool:
        return bool(self.chk_flip.isChecked())

    def set_angle(self, angle: float) -> None:
        self.spin_angle.setValue(float(angle))

    def reset(self) -> None:
        self._syncing = True
        try:
            self.chk_flip.setChecked(False)
            self.spin_angle.setValue(0.0)
            self.slider.setValue(0)
        finally:
            self._syncing = False
        self.update_preview()
        self.plot.autoRange()

    def set_dataset_name(self, name: str) -> None:
        """The dataset was renamed (the window rotates it by its id)."""
        self.name = str(name)
        self.setWindowTitle(f"Rotate image - {self.name}")

    def set_stack(self, stack: ImageStack, name: str | None = None) -> None:
        """Show new source data (after Overwrite) at angle 0."""
        self.stack = stack
        if name:
            self.name = str(name)
            self.setWindowTitle(f"Rotate image - {self.name}")
        self.spin_layer.setRange(0, max(0, stack.n_images - 1))
        self.current_layer = min(self.current_layer, stack.n_images - 1)
        # The data may have gained or lost layers (Remove images, a restore).
        self.layer_field.setVisible(stack.n_images > 1)
        self._levels = None
        self.reset()

    def refresh_source(self) -> bool:
        """Show the dataset's current data if they were replaced since
        (Restore from backup, an in-place operation). The angle chosen
        referred to the old data, so the new data start from 0°. True when
        the data changed."""
        if self._stack_provider is None:
            return False
        current = self._stack_provider()
        if current is None or current is self.stack:
            return False
        self.set_stack(current)
        self.status.setText(
            "The dataset changed: its current data are shown, from 0°. "
            + self.status.text()
        )
        return True

    def changeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().changeEvent(event)
        if event.type() == QEvent.Type.ActivationChange and self.isActiveWindow():
            self.refresh_source()

    # ----------------------------------------------------------- signals
    def _request_save_copy(self) -> None:
        # Replaced data: show them first, never act on a stale preview.
        if not self.refresh_source():
            self.save_copy_requested.emit(self.item_id, self.angle(), self.flip_y())

    def _request_overwrite(self) -> None:
        if not self.refresh_source():
            self.overwrite_requested.emit(self.item_id, self.angle(), self.flip_y())

    def _slider_changed(self, value: int) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            self.spin_angle.setValue(value / SLIDER_STEPS_PER_DEGREE)
        finally:
            self._syncing = False
        self._schedule_preview()

    def _spin_changed(self, value: float) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            self.slider.setValue(int(round(value * SLIDER_STEPS_PER_DEGREE)))
        finally:
            self._syncing = False
        self._schedule_preview()

    def _layer_changed(self, value: int) -> None:
        self.current_layer = int(value)
        self._levels = None
        self._schedule_preview()

    def _schedule_preview(self, *_args) -> None:
        self._preview_timer.start()

    # ----------------------------------------------------------- preview
    def preview_stack(self) -> ImageStack:
        """The shown layer, rotated as the controls say."""
        layer = select_stack_layers(
            self.stack, [self.current_layer], source_name=self.name
        )
        return rotate_stack(layer, self.angle(), flip_y=self.flip_y())

    def update_preview(self) -> None:
        self._preview_timer.stop()
        try:
            ny, nx = rotated_shape(self.stack, self.angle())
        except ValueError as exc:  # the dataset got an uneven axis meanwhile
            self.image_item.clear()
            self.status.setText(str(exc))
            return
        if ny * nx > max(PREVIEW_PIXELS, 16 * np.prod(self.stack.shape2d, dtype=np.int64)):
            # It froze athina, at every step of the slider.
            self.image_item.clear()
            self.status.setText(
                f"{self.angle():g}°: no preview of {nx:,} × {ny:,} pixels. The image grows so "
                "because its x and y pixels have very different sizes: make them alike first "
                "(Resample, or Set dataset scaling)."
            )
            return
        rotated = self.preview_stack()
        # Complex values: the preview shows their magnitude (the rotation
        # itself turns the real and imaginary parts).
        image = np.asarray(_preview_values(rotated.data[0]), dtype=np.float64)
        if self._levels is None:
            source = np.asarray(
                _preview_values(self.stack.data[self.current_layer]), dtype=np.float64
            )
            finite = source[np.isfinite(source)]
            if finite.size:
                low, high = np.percentile(finite, (0.5, 99.5))
                if high <= low:
                    high = low + 1.0
                self._levels = (float(low), float(high))
            else:
                self._levels = (0.0, 1.0)
        self.image_item.setImage(image, autoLevels=False, levels=self._levels)
        x_edges = _coordinate_edges(rotated.x_coords)
        y_edges = _coordinate_edges(rotated.y_coords)
        self.image_item.setRect(
            QRectF(
                float(x_edges[0]),
                float(y_edges[0]),
                float(x_edges[-1] - x_edges[0]),
                float(y_edges[-1] - y_edges[0]),
            )
        )
        ny, nx = rotated.shape2d
        flip = ", y flipped" if self.flip_y() else ""
        self.status.setText(
            f"{self.angle():g}° counter-clockwise{flip}: {nx} × {ny} pixels "
            "(the image grows to hold the corners; outside is NaN)."
        )

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self._preview_timer.stop()
        self.closed.emit(self)
        super().closeEvent(event)
