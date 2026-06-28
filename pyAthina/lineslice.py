from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QEvent, Qt, QRectF, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from pyAthina.viewer import (
    configure_histogram_toggle,
    style_histogram_gradient_ticks,
)
from pyAthina.profile_measurement import (
    TwoTargetDistanceMeasurement,
)


def _coord_edges(values: np.ndarray) -> np.ndarray:
    vals = np.asarray(values, dtype=np.float64)
    if vals.size == 1:
        return np.array([vals[0] - 0.5, vals[0] + 0.5], dtype=np.float64)
    mids = 0.5 * (vals[:-1] + vals[1:])
    first = vals[0] - (mids[0] - vals[0])
    last = vals[-1] + (vals[-1] - mids[-1])
    return np.concatenate([[first], mids, [last]]).astype(np.float64)


class LineSliceWindow(QMainWindow):
    hidden = pyqtSignal()
    activated = pyqtSignal()
    distance_measurement_changed = pyqtSignal(object, object)
    profile_width_changed = pyqtSignal(int)
    save_requested = pyqtSignal()
    reverse_requested = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Plane profile")
        self.resize(980, 620)

        self._distance = np.array([], dtype=np.float64)
        self._z_values = np.array([], dtype=np.float64)
        self._slice_image = np.empty((0, 0), dtype=np.float64)
        self._stack_name = ""
        self._profile_width = 1
        self._line_points = None
        self._x_label = "distance"
        self._y_label = "z"
        self._source_name = ""
        self._analysis_metadata = None
        self._measurement_scale = 1.0

        central = QWidget(self)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.setSpacing(4)

        controls = QHBoxLayout()
        self.btn_save_profile = QPushButton("Save")
        self.btn_save_profile.setToolTip("Save this z-slice to the Data Browser")
        self.btn_save_profile.setEnabled(False)
        self.btn_hist = QPushButton("Hist")
        self.chk_autolevels = QCheckBox("Auto levels")
        self.chk_autolevels.setChecked(True)
        self.spin_profile_width = QSpinBox()
        self.spin_profile_width.setRange(1, 200)
        self.spin_profile_width.setValue(1)
        self.spin_profile_width.setSuffix(" px")
        self.btn_reverse_line = QPushButton("Reverse")
        self.btn_reverse_line.setToolTip(
            "Swap Start and End for the current plane profile"
        )
        controls.addWidget(self.btn_save_profile)
        controls.addWidget(self.btn_hist)
        controls.addSpacing(6)
        controls.addWidget(self.chk_autolevels)
        controls.addWidget(QLabel("Width"))
        controls.addWidget(self.spin_profile_width)
        controls.addWidget(self.btn_reverse_line)
        controls.addStretch()

        self.info_label = QLabel("No z-slice computed")
        self.info_label.setWordWrap(True)

        self.graphics = pg.GraphicsLayoutWidget()
        self.graphics.setBackground("w")
        self.plot = self.graphics.addPlot()
        self.plot.setLabel("left", self._y_label)
        self.plot.setLabel("bottom", self._x_label)
        self.plot.setMenuEnabled(True)
        self.plot.showGrid(x=True, y=True, alpha=0.25)
        self.image_item = pg.ImageItem()
        self.plot.addItem(self.image_item)
        self.current_index_line = pg.InfiniteLine(
            angle=0,
            movable=False,
            pen=pg.mkPen(
                "k",
                style=Qt.PenStyle.DashLine,
                width=1,
            ),
        )
        self.plot.addItem(self.current_index_line)
        self.current_index_line.hide()
        self._distance_measurement = TwoTargetDistanceMeasurement(
            self.plot,
            lambda first, second: self.distance_measurement_changed.emit(
                first, second
            ),
        )

        self.graphics.nextColumn()
        self.hist = pg.HistogramLUTItem()
        style_histogram_gradient_ticks(self.hist)
        self.hist.setImageItem(self.image_item)
        self.graphics.addItem(self.hist)
        configure_histogram_toggle(
            self.btn_hist,
            self.hist,
            visible=False,
        )

        outer.addLayout(controls)
        outer.addWidget(self.info_label)
        outer.addWidget(self.graphics, stretch=1)
        self.setCentralWidget(central)

        self.btn_save_profile.clicked.connect(self.save_requested)
        self.spin_profile_width.valueChanged.connect(
            self.profile_width_changed
        )
        self.btn_reverse_line.clicked.connect(self.reverse_requested)

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        self.hidden.emit()

    def clear_profile(self) -> None:
        self.stop_distance_measurement()
        self._distance = np.array([], dtype=np.float64)
        self._z_values = np.array([], dtype=np.float64)
        self._slice_image = np.empty((0, 0), dtype=np.float64)
        self._stack_name = ""
        self._profile_width = 1
        self._line_points = None
        self._x_label = "distance"
        self._y_label = "z"
        self._source_name = ""
        self._analysis_metadata = None
        self.btn_save_profile.setEnabled(False)
        self.image_item.setImage(np.empty((0, 0)), autoLevels=False)
        self.current_index_line.hide()
        self.info_label.setText("No z-slice computed")
        self.plot.setTitle("")
        self.plot.setLabel("left", self._y_label)
        self.plot.setLabel("bottom", self._x_label)

    def start_distance_measurement(self) -> None:
        self._distance_measurement.set_enabled(True)

    def stop_distance_measurement(self) -> None:
        self._distance_measurement.set_enabled(False)

    def distance_measurement_values(self) -> dict:
        first, second = self._distance_measurement.points()
        dx = float(second[0] - first[0])
        dy = float(second[1] - first[1])
        distance = float(np.hypot(dx, dy))
        return {
            "first": first,
            "second": second,
            "raw_dx": dx,
            "raw_dy": dy,
            "raw_distance": distance,
            "scaled_dx": dx * self._measurement_scale,
            "scaled_dy": dy * self._measurement_scale,
            "scaled_distance": distance * self._measurement_scale,
        }

    def set_measurement_scale(self, known_distance: float) -> None:
        values = self.distance_measurement_values()
        raw_distance = values["raw_distance"]
        if raw_distance <= 0.0:
            raise ValueError("The two cursors must be at different positions.")
        value = float(known_distance)
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError("Scale distance must be a positive number.")
        self._measurement_scale = value / raw_distance
        self.refresh_distance_measurement()

    def refresh_distance_measurement(self) -> None:
        points = self._distance_measurement.points()
        self.distance_measurement_changed.emit(points[0], points[1])

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if (
            event.type() == QEvent.Type.ActivationChange
            and self.isActiveWindow()
        ):
            self.activated.emit()

    def set_slice(self, distance_axis, z_axis, slice_image, stack_name, line_points, profile_width, x_label="distance", y_label="z", width_text=None, source_name=None, analysis_metadata=None) -> None:
        self._distance = np.asarray(distance_axis, dtype=np.float64)
        self._z_values = np.asarray(z_axis, dtype=np.float64)
        self._slice_image = np.asarray(slice_image, dtype=np.float64)
        self._stack_name = str(stack_name)
        self._profile_width = int(profile_width)
        self._line_points = line_points
        self._x_label = str(x_label)
        self._y_label = str(y_label)
        self._source_name = str(source_name or stack_name)
        self._analysis_metadata = analysis_metadata
        self.btn_save_profile.setEnabled(self._slice_image.size > 0)
        self.spin_profile_width.blockSignals(True)
        self.spin_profile_width.setValue(self._profile_width)
        self.spin_profile_width.blockSignals(False)
        self.plot.setLabel("bottom", self._x_label)
        self.plot.setLabel("left", self._y_label)

        auto_levels = self.chk_autolevels.isChecked() or self.image_item.image is None
        self.image_item.setImage(self._slice_image, autoLevels=auto_levels)

        if self._slice_image.size > 0 and self._distance.size > 0 and self._z_values.size > 0:
            x_edges = _coord_edges(self._distance)
            y_edges = _coord_edges(self._z_values)
            rect = QRectF(float(x_edges[0]), float(y_edges[0]), float(x_edges[-1] - x_edges[0]), float(y_edges[-1] - y_edges[0]))
            self.image_item.setRect(rect)
            self.current_index_line.show()
        else:
            self.current_index_line.hide()

        (x1, y1), (x2, y2) = line_points
        width_info = str(width_text) if width_text else f"{self._profile_width} px"
        self.info_label.setText(
            f"Stack: {self._stack_name} | Line: ({x1:.3f}, {y1:.3f}) → ({x2:.3f}, {y2:.3f}) | "
            f"Profile width: {width_info} | Slice shape: {self._slice_image.shape}"
        )
        self.plot.setTitle("Plane profile along line ROI")
        self.autorange()

    def set_current_value(self, value: float) -> None:
        if self._slice_image.size == 0:
            self.current_index_line.hide()
            return
        self.current_index_line.setPos(float(value))
        self.current_index_line.show()

    def autorange(self) -> None:
        self.plot.enableAutoRange(x=True, y=True)
        self.plot.autoRange()
        self.plot.enableAutoRange(x=False, y=False)

    def set_annotation_color(self, color: str) -> None:
        self.current_index_line.setPen(
            pg.mkPen(
                str(color),
                style=Qt.PenStyle.DashLine,
                width=2,
            )
        )
