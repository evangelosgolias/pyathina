from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, pyqtSignal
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


class ZProfileWindow(QMainWindow):
    hidden = pyqtSignal()
    save_requested = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Z profile (summed ROI intensity)")
        self.resize(900, 560)

        self._x = np.array([], dtype=np.float64)
        self._y = np.array([], dtype=np.float64)
        self._stack_name = ""
        self._roi = None
        self._x_label = "z"
        self._y_label = "Value"
        self._title = ""
        self._export_column_name = "value"
        self._source_name = ""
        self._analysis_metadata = None
        self._annotation_color = "#000000"

        central = QWidget(self)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(8, 8, 8, 8)

        controls = QHBoxLayout()
        self.btn_autoscale = QPushButton("Autoscale now")
        self.btn_save_profile = QPushButton("Save profile")
        self.btn_save_profile.setEnabled(False)
        self.chk_autoscale = QCheckBox("Autoscale on update")
        self.chk_autoscale.setChecked(True)
        self.spin_linewidth = QSpinBox()
        self.spin_linewidth.setRange(1, 10)
        self.spin_linewidth.setValue(2)
        controls.addWidget(self.btn_autoscale)
        controls.addWidget(self.btn_save_profile)
        controls.addSpacing(12)
        controls.addWidget(self.chk_autoscale)
        controls.addWidget(QLabel("Line width"))
        controls.addWidget(self.spin_linewidth)
        controls.addStretch()

        self.info_label = QLabel("No z profile computed")
        self.info_label.setWordWrap(True)

        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setBackground("w")
        self.plot_widget.setLabel("left", self._y_label)
        self.plot_widget.setLabel("bottom", self._x_label)
        self.plot_widget.showGrid(x=True, y=True, alpha=0.25)
        self.plot_widget.setMenuEnabled(True)
        self.curve = self.plot_widget.plot(
            [],
            [],
            pen=pg.mkPen("k", width=2),
            symbol=None,
        )
        self.current_index_line = pg.InfiniteLine(
            angle=90,
            movable=False,
            pen=pg.mkPen(
                "k",
                style=Qt.PenStyle.DashLine,
                width=1,
            ),
        )
        self.plot_widget.addItem(self.current_index_line)
        self.current_index_line.hide()

        outer.addLayout(controls)
        outer.addWidget(self.info_label)
        outer.addWidget(self.plot_widget, stretch=1)
        self.setCentralWidget(central)

        self.btn_autoscale.clicked.connect(self.autoscale)
        self.btn_save_profile.clicked.connect(self.save_requested)
        self.spin_linewidth.valueChanged.connect(self._refresh_curve)

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        self.hidden.emit()

    def clear_profile(self) -> None:
        self._x = np.array([], dtype=np.float64)
        self._y = np.array([], dtype=np.float64)
        self._stack_name = ""
        self._roi = None
        self._x_label = "z"
        self._y_label = "Value"
        self._title = ""
        self._export_column_name = "value"
        self._source_name = ""
        self._analysis_metadata = None
        self.btn_save_profile.setEnabled(False)
        self.curve.setData([], [])
        self.plot_widget.enableAutoRange(x=False, y=False)
        self.current_index_line.hide()
        self.info_label.setText("No z profile computed")
        self.plot_widget.setTitle("")
        self.plot_widget.setLabel("bottom", self._x_label)
        self.plot_widget.setLabel("left", self._y_label)

    def set_profile(self, profile, z_values, roi, stack_name, x_label="z", y_label="Value", title="", statistic_text="value", export_column_name="value", source_name=None, analysis_metadata=None) -> None:
        old_size = int(self._x.size)
        self._x = np.asarray(z_values, dtype=np.float64)
        self._y = np.asarray(profile, dtype=np.float64)
        self._stack_name = str(stack_name)
        self._roi = tuple(float(v) for v in roi)
        self._x_label = str(x_label)
        self._y_label = str(y_label)
        self._title = str(title)
        self._export_column_name = str(export_column_name)
        self._source_name = str(source_name or stack_name)
        self._analysis_metadata = analysis_metadata
        self.btn_save_profile.setEnabled(self._y.size > 0)
        self.plot_widget.setLabel("bottom", self._x_label)
        self.plot_widget.setLabel("left", self._y_label)
        self._refresh_curve()
        rx, ry, rw, rh = self._roi
        self.info_label.setText(f"Stack: {self._stack_name} | ROI: x={rx:.3f}, y={ry:.3f}, w={rw:.3f}, h={rh:.3f} | Statistic: {statistic_text} | Points: {self._y.size}")
        self.plot_widget.setTitle(self._title)
        if self.chk_autoscale.isChecked() or old_size == 0 or old_size != self._x.size:
            self.autoscale()

    def set_current_value(self, value: float) -> None:
        self.current_index_line.setPos(float(value))
        self.current_index_line.show()

    def autoscale(self) -> None:
        self.plot_widget.enableAutoRange(x=True, y=True)
        self.plot_widget.autoRange()
        self.plot_widget.enableAutoRange(x=False, y=False)

    def _refresh_curve(self) -> None:
        pen = pg.mkPen(
            self._annotation_color,
            width=int(self.spin_linewidth.value()),
        )
        self.curve.setData(
            self._x,
            self._y,
            pen=pen,
            symbol=None,
            connect="finite",
        )

    def set_annotation_color(self, color: str) -> None:
        self._annotation_color = str(color)
        self._refresh_curve()
