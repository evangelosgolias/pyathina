from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, QRectF, pyqtSignal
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

from pyAthina.viewer import style_histogram_gradient_ticks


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
    profile_width_changed = pyqtSignal(int)
    save_requested = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Z-slice from line ROI")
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

        central = QWidget(self)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(8, 8, 8, 8)

        controls = QHBoxLayout()
        self.btn_autorange = QPushButton("Fit view")
        self.btn_save_profile = QPushButton("Save profile")
        self.btn_save_profile.setEnabled(False)
        self.chk_autolevels = QCheckBox("Auto levels on update")
        self.chk_autolevels.setChecked(True)
        self.spin_profile_width = QSpinBox()
        self.spin_profile_width.setRange(1, 200)
        self.spin_profile_width.setValue(1)
        controls.addWidget(self.btn_autorange)
        controls.addWidget(self.btn_save_profile)
        controls.addSpacing(12)
        controls.addWidget(self.chk_autolevels)
        controls.addWidget(QLabel("Line width (px)"))
        controls.addWidget(self.spin_profile_width)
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

        self.graphics.nextColumn()
        self.hist = pg.HistogramLUTItem()
        style_histogram_gradient_ticks(self.hist)
        self.hist.setImageItem(self.image_item)
        self.graphics.addItem(self.hist)

        outer.addLayout(controls)
        outer.addWidget(self.info_label)
        outer.addWidget(self.graphics, stretch=1)
        self.setCentralWidget(central)

        self.btn_autorange.clicked.connect(self.autorange)
        self.btn_save_profile.clicked.connect(self.save_requested)
        self.spin_profile_width.valueChanged.connect(
            self.profile_width_changed
        )

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        self.hidden.emit()

    def clear_profile(self) -> None:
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
        self.plot.setTitle("Z-direction slice from line ROI")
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
